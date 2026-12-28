#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FCLM_STAGE=1
deepspeed --master_port=12307 --include localhost:0,1,2,3,4,5,6,7 FCLM/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path ./Qwen2.5-VL-3B-Instruct \
    --dataset_config ./FCLM/configs/fine_grained_task.json \
    --version qwen \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --bf16 True \
    --output_dir './output/FCLM_stage1' \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4\
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --save_strategy "steps" \
    --save_steps 5000 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to "${REPORT_TO:-none}" \
    --group_by_modality_length False
