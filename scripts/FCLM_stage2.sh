#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FCLM_STAGE=2
deepspeed --master_port=12305 --include localhost:0,1,2,3,4,5,6,7 FCLM/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path ./output/FCLM_stage1 \
    --dataset_config ./FCLM/configs/DAM.json \
    --version qwen \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --bf16 True \
    --output_dir './output/FCLM_stage2' \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1\
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --save_strategy "steps" \
    --save_steps 2000 \
    --save_total_limit 1 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to "${REPORT_TO:-none}" \
    --group_by_modality_length False
