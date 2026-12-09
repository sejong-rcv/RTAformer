#!/bin/bash
set -e

GPU_IDS=${GPU_IDS:-0,1,2,3}
BACKBONE=${BACKBONE:-vit_base_patch14_dinov2}
AG_PATH=${AG_PATH:-data/action-genome}
PRETRAINED=${PRETRAINED:-exps/spatial_ViT-B.pth}
NUM_REF=${NUM_REF:-4}
OUTPUT_DIR=${OUTPUT_DIR:-exps/temporal_${BACKBONE}/}
PORT=${PORT:-29501}
NUM_GPUS=$(echo "${GPU_IDS}" | tr ',' '\n' | wc -l)

CUDA_VISIBLE_DEVICES=${GPU_IDS} OMP_NUM_THREADS=2 torchrun --nproc_per_node=${NUM_GPUS} --master_port=${PORT} \
  main.py \
  --stage temporal \
  --backbone ${BACKBONE} \
  --ag_path ${AG_PATH} \
  --pretrained ${PRETRAINED} \
  --num_ref_frames ${NUM_REF} \
  --output_dir ${OUTPUT_DIR} \
  --dec_layers_hopd 6 \
  --dec_layers_interaction 6 \
  --num_queries 100 \
  --epochs 15 \
  --lr 1e-4 \
  --lr_drop 7 \
  --scale_lr \
  --lr_base_batch 32 \
  --batch_size 32 \
  --warmup_ratio 0.03 \
  --step_gamma 0.1 \
  --num_workers 4 \
  "$@"
