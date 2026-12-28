# Training FCLM

[Back to the paper overview](README.md)

FCLM adopts a two-stage training strategy for region-level captioning and pixel-level grounding. The training scripts use Qwen2.5-VL-3B-Instruct and SAM ViT-H on eight GPUs with DeepSpeed ZeRO-2, BF16 and TF32.

## Environment

```bash
git clone https://github.com/yj772881654/FCLM.git
cd FCLM
conda create -n fclm python=3.10 -y
conda activate fclm
```

Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your CUDA version, then install the training dependencies.

```bash
python -m pip install "transformers>=4.51.1,<4.52" accelerate deepspeed \
  open_clip_torch qwen-vl-utils numpy pandas pillow opencv-python \
  pycocotools scikit-image matplotlib tqdm requests packaging ninja
python -m pip install flash-attn --no-build-isolation
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git' --no-build-isolation
python -m pip install 'git+https://github.com/cocodataset/panopticapi.git'
```

## Base models

Download [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), including its tokenizer and processor, and the [SAM ViT-H checkpoint](https://github.com/facebookresearch/segment-anything#model-checkpoints). Arrange the files as follows.

```text
FCLM/
├── FCLM/
├── Qwen2.5-VL-3B-Instruct/
├── checkpoints/
│   └── sam_vit_h_4b8939.pth
├── data/
└── scripts/
```

## Stage 1 · Self-Reconstruction Loss

Stage 1 jointly trains FCLM on region-level captioning, pixel-level grounding and grounded conversation generation. The mask decoder reconstructs the visual prompt mask from the position token `<pos>`. The self-reconstruction loss supervises the spatial representation of the target region.

### Training data

Paths in the tables are relative to `data/` at the repository root. The [Stage 1 configuration](FCLM/configs/fine_grained_task.json) specifies the annotation files and dataset roots.

| Dataset | Annotations | Images and masks |
|:--|:--|:--|
| [Osprey-724K](https://huggingface.co/datasets/AntGroup-MI/Osprey-724K/tree/main) | `Osprey-724K/osprey_short_form.json`, `Osprey-724K/osprey_lvis_positive_negative.json`, `Osprey-724K/osprey_conversation.json`, `Osprey-724K/osprey_detail_description.json` | [COCO](https://cocodataset.org/#download) train2017 and val2017 images together in `coco/imgs/`, with numeric filenames |
| [Visual Genome](https://huggingface.co/datasets/sunshine-lwt/Osprey-TrainingData) | `vg/vg_train_with_mask.json` | Place images from both `VG_100K` and `VG_100K_2` directly in `vg/image/` following [Osprey](https://github.com/CircleRadon/Osprey/blob/main/dataset.md) |
| [PACO and LVIS](https://huggingface.co/datasets/nvidia/describe-anything-dataset) | `DAM_data/PACO/annotations.json` and `DAM_data/LVIS/annotations.json` | Extract the image archives into each subset’s `images/` directory as described in Stage 2 |
| [ReasonSeg](https://github.com/JIA-Lab-research/LISA#training) | `reason_seg/ReasonSeg/train/<id>.json` and `reason_seg/ReasonSeg/explanatory/train.json` | `reason_seg/ReasonSeg/train/<id>.jpg` |
| [RefCOCO, RefCOCO+ and RefCOCOg](https://github.com/JIA-Lab-research/LISA#training) | Each of `refer_seg/refcoco/`, `refer_seg/refcoco+/` and `refer_seg/refcocog/` contains `instances.json`. Use `refs(unc).p` for the first two and `refs(umd).p` for RefCOCOg. | `refer_seg/images/mscoco/images/train2014/` with the original `COCO_train2014_` prefix |
| [Pix2Cap-COCO](https://github.com/geshang777/pix2cap#prepare-datasets) | `pix2cap_data/annotations/pix2cap_coco_train.json` | `pix2cap_data/coco/train2017/` and `pix2cap_data/coco/panoptic_train2017/` |

### Grounded conversation generation

Place the `train/` directory from [GranD-f](https://huggingface.co/datasets/MBZUAI/GranD-f/tree/main/train) under `data/GranDf/annotations/`. The four image directories follow the [GLaMM layout](https://github.com/mbzuai-oryx/groundingLMM/blob/main/docs/datasets.md).

| File in `data/GranDf/annotations/train/` | Image directory under `data/` |
|:--|:--|
| `GranDf_HA_GCG_train.json` | `GranDf_HA_images/train/` |
| `OpenPsgGCG_train.json` | `coco_2017/train2017/` |
| `flickr_mergedGT_GCG_train.json` | `flikcr_30k/train/` |
| `RefCOCOg_GCG_train.json` | `coco_2014/train2014/` |

OpenPSG stores `train2017/` in the `file_name` field, so its image root is `data/coco_2017/`. The Flickr30k directory uses GLaMM’s spelling `flikcr_30k`. The two COCO 2014 paths can point to the same image directory.

For validation, the OpenPSG, Flickr30k and RefCOCOg loaders read `OpenPsgGCG_val.json`, `flickr_mergedGT_GCG_val.json` and `RefCOCOg_GCG_val.json` from the same annotation directory. Pix2Cap-COCO uses `annotations/pix2cap_coco_val.json`, `coco/val2017/` and `coco/panoptic_val2017/` under `pix2cap_data/`.

### Run Stage 1

```bash
bash scripts/FCLM_stage1.sh
```

Stage 1 runs for two epochs with a learning rate of `2e-5` and a per-device batch size of 4. Stage 2 loads the model and tokenizer from `output/FCLM_stage1/` and requires both `SAM.pth` and `projector.pth` in that directory.

## Stage 2 · Latent Loss

Stage 2 fine-tunes only the LLM, including its token embeddings and output head. The visual encoders, Hybrid Region Extractor, projection layers and mask decoder remain frozen.

Stage 2 pairs Detailed Localized Captioning (DLC) with Detailed Localized Referring Expression Segmentation (DL-RES). Each detailed description from the [Describe Anything Dataset](https://github.com/NVlabs/describe-anything) serves as a referring expression for the same region. The latent loss aligns the segmentation token `[SEG]` with the corresponding position token `<pos>` using cosine similarity.

Place the six image subsets from the [Describe Anything Dataset](https://huggingface.co/datasets/nvidia/describe-anything-dataset/tree/main) under `data/DAM_data/` with their original names `COCOStuff`, `LVIS`, `Mapillary`, `OpenImages`, `PACO` and `SAM`. Extract each `images/*.tar` archive into its own subset’s `images/` directory. The [Stage 2 loader](FCLM/datasets/DAM_data.py) matches the keys in `annotations.json` to the extracted JPEG filenames.

```text
data/DAM_data/LVIS/
├── annotations.json
└── images/
    └── <id>.jpg
```

```bash
bash scripts/FCLM_stage2.sh
```

Stage 2 runs for one epoch with a learning rate of `1e-5` and a per-device batch size of 1. The data collator forms a captioning and grounding pair from each sample. Checkpoints are saved to `output/FCLM_stage2/`.

To log either stage to Weights & Biases, install `wandb` and set `REPORT_TO=wandb`.

## Evaluation data

The [Osprey evaluation scripts](https://github.com/CircleRadon/Osprey/blob/main/osprey/eval/README.md) use the same `data/coco/imgs/` directory as Stage 1. Download the three annotation files from [Osprey-ValData](https://huggingface.co/datasets/sunshine-lwt/Osprey-ValData/tree/main) into `FCLM/eval/`. Run the following command from the repository root.

```bash
for file in lvis_val_1k_category.json paco_val_1k_category.json finetune_refcocog_val_with_mask.json; do
  [ -s "FCLM/eval/$file" ] && continue
  curl -fL --retry 3 "https://huggingface.co/datasets/sunshine-lwt/Osprey-ValData/resolve/main/$file" \
    -o "FCLM/eval/$file.part" && mv "FCLM/eval/$file.part" "FCLM/eval/$file"
done
```

| Task | Annotation file in `FCLM/eval/` |
|:--|:--|
| LVIS referring object classification | `lvis_val_1k_category.json` |
| PACO referring object classification | `paco_val_1k_category.json` |
| RefCOCOg region captioning | `finetune_refcocog_val_with_mask.json` |

The classification scripts select LVIS by default. For PACO, pass `--json FCLM/eval/paco_val_1k_category.json`. Use `--img` to specify a different COCO image directory.


## Optional prompt generation

The [prompt builder](FCLM/data_generation/generate_gpt_prompt.py) reuses the RefCOCO, RefCOCO+ and RefCOCOg training splits under `data/refer_seg/`. It also reads `instances_train2017.json` and `captions_train2017.json` from `data/coco/annotations/` and [`detail_23k.json`](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/blob/main/detail_23k.json) from `data/LLaVA-Instruct-150K/`.
