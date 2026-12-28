<h1 align="center">FCLM</h1>

<p align="center">
  <strong>Hugging Visual Prompt and Segmentation Tokens:<br>
  Consistency Learning for Fine-Grained Visual Understanding in MLLMs</strong>
</p>

<p align="center">
  <b>CVPR 2026</b>
</p>

<p align="center">
  Jing Yang<sup>1*</sup>, Sen Yang<sup>2*</sup>, Boqiang Duan<sup>2</sup>, Ming Dai<sup>2</sup>, Wei Zhang<sup>2</sup>,<br>
  Xiao Tan<sup>2</sup>, Kunbin Chen<sup>2</sup>, Wei He<sup>2</sup>, Jingdong Wang<sup>2</sup>, Hanli Wang<sup>1†</sup><br>
  <sub><sup>1</sup> Tongji University &nbsp; <sup>2</sup> Baidu Inc. &nbsp; · &nbsp; * Equal contribution &nbsp; · &nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hugging_Visual_Prompt_and_Segmentation_Tokens_Consistency_Learning_for_Fine-Grained_CVPR_2026_paper.pdf"><b>Paper</b></a> &nbsp; · &nbsp;
  <a href="https://yj772881654.github.io/FCLM/"><b>Project Page</b></a> &nbsp; · &nbsp;
  <a href="#results"><b>Results</b></a> &nbsp; · &nbsp;
  <a href="TRAINING.md"><b>Training guide</b></a> &nbsp; · &nbsp;
  <a href="#citation"><b>BibTeX</b></a>
</p>

**FCLM** is a multimodal large language model for fine-grained visual understanding. It unifies region-level captioning and pixel-level grounding through consistency learning between the visual prompt embedding `<VP>` and the segmentation token `[SEG]` for the same region.

![FCLM describes a masked van and locates it again from a description. The right panel compares models trained on one or both tasks.](docs/static/images/overview.png)

## Method

The **Hybrid Region Extractor** encodes each visual prompt as a mask token `<mask>` and a position token `<pos>`. The mask token captures semantic details, while the position token encodes the spatial geometry of the region.

1. **Stage 1 · Self-Reconstruction Loss.** The mask decoder reconstructs the visual prompt mask from `<pos>`, improving the spatial precision of the visual prompt embedding.
2. **Stage 2 · Latent Loss.** We fine-tune only the LLM, using each detailed region description as a referring expression for grounding. A cosine similarity loss aligns `[SEG]` with `<pos>` for the same region.

![The two stages of FCLM training, with self-reconstruction above and latent alignment below.](docs/static/images/training.png)

## Results

Selected results from Tables 1 and 3 of the [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hugging_Visual_Prompt_and_Segmentation_Tokens_Consistency_Learning_for_Fine-Grained_CVPR_2026_paper.pdf). Higher is better for every column.

| Model | RefCOCO val | RefCOCO+ val | RefCOCOg val (U) | DL-RES | LVIS | PACO |
|:--|--:|--:|--:|--:|--:|--:|
| FCLM 3B | 81.5 | 76.4 | 78.8 | 80.3 | 78.9 | 74.3 |
| FCLM 7B | 82.6 | 77.4 | 79.4 | 82.1 | 80.1 | 76.2 |

We report cumulative IoU (cIoU) for RefCOCO, RefCOCO+, RefCOCOg and DL-RES, and semantic IoU (sIoU) for LVIS and PACO. **Detailed Localized Referring Expression Segmentation (DL-RES)** evaluates how accurately the model segments a target region given a detailed textual description.

![Examples from Figure 5 of the paper including region descriptions, segmentation and grounded conversations.](docs/static/images/examples.png)

## Code and training

The [training guide](TRAINING.md) covers environment setup, dataset layouts, evaluation annotations and two-stage training with **Qwen2.5-VL-3B-Instruct** and **SAM ViT-H**.

| Component | Source |
|:--|:--|
| Hybrid Region Extractor | [`layer.py`](FCLM/model/layer.py) |
| Self-Reconstruction Loss | [Stage 1 model](FCLM/model/language_model/osprey_qwen_stage1.py) · [Config](FCLM/configs/fine_grained_task.json) · [Launcher](scripts/FCLM_stage1.sh) |
| Latent Loss | [Stage 2 model](FCLM/model/language_model/osprey_qwen_stage2.py) · [Config](FCLM/configs/DAM.json) · [Launcher](scripts/FCLM_stage2.sh) |
| Data and evaluation | [Datasets](FCLM/datasets/) · [Evaluation utilities](FCLM/eval/) |

## Citation

```bibtex
@inproceedings{yang2026fclm,
  author    = {Yang, Jing and Yang, Sen and Duan, Boqiang and Dai, Ming and
               Zhang, Wei and Tan, Xiao and Chen, Kunbin and He, Wei and
               Wang, Jingdong and Wang, Hanli},
  title     = {Hugging Visual Prompt and Segmentation Tokens: Consistency
               Learning for Fine-Grained Visual Understanding in {MLLMs}},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision
               and Pattern Recognition (CVPR)},
  pages     = {5175--5186},
  year      = {2026}
}
```

## Acknowledgements

FCLM builds on [Osprey](https://github.com/CircleRadon/Osprey), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Transformers](https://github.com/huggingface/transformers), [Segment Anything](https://github.com/facebookresearch/segment-anything), [GLaMM](https://github.com/mbzuai-oryx/groundingLMM) and [Describe Anything](https://github.com/NVlabs/describe-anything). We thank their authors and the dataset creators.
