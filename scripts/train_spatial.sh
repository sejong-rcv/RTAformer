#!/bin/bash
set -e

GPU_IDS=${GPU_IDS:-0,1,2,3}
BACKBONE=${BACKBONE:-vit_base_patch14_dinov2}
AG_PATH=${AG_PATH:-data/action-genome}
PRETRAINED=${PRETRAINED:-exps/spatial_base.pth}
OUTPUT_DIR=${OUTPUT_DIR:-exps/spatial_${BACKBONE}/}
PORT=${PORT:-29500}
NUM_GPUS=$(echo "${GPU_IDS}" | tr ',' '\n' | wc -l)

CUDA_VISIBLE_DEVICES=${GPU_IDS} OMP_NUM_THREADS=2 torchrun --nproc_per_node=${NUM_GPUS} --master_port=${PORT} \
  main.py \
  --stage spatial \
  --backbone ${BACKBONE} \
  --ag_path ${AG_PATH} \
  --pretrained ${PRETRAINED} \
  --output_dir ${OUTPUT_DIR} \
  --hidden_dim 256 \
  --dec_layers_hopd 6 \
  --dec_layers_interaction 6 \
  --num_queries 100 \
  --epochs 32 \
  --lr 1e-4 \
  --lr_drop 27 35 \
  --scale_lr \
  --lr_base_batch 40 \
  --batch_size 20 \
  --warmup_ratio 0.1 \
  --step_gamma 0.1 \
  --contrastive_loss_coef 0.1 \
  --num_workers 2 \
  "$@"
