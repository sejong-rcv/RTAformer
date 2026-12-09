#!/bin/bash
set -e

GPU_ID=${GPU_ID:-0}
BACKBONE=${BACKBONE:-vit_base_patch14_dinov2}
AG_PATH=${AG_PATH:-data/action-genome}
CKPT=${CKPT:-exps/temporal_ViT-B.pth}
NUM_REF=${NUM_REF:-4}
OUTPUT_DIR=${OUTPUT_DIR:-exps/eval_results}

CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
  --stage temporal \
  --eval \
  --backbone ${BACKBONE} \
  --ag_path ${AG_PATH} \
  --pretrained ${CKPT} \
  --num_ref_frames ${NUM_REF} \
  --use_nms_filter \
  --output_dir ${OUTPUT_DIR} \
  --dec_layers_hopd 6 \
  --dec_layers_interaction 6 \
  --num_queries 100 \
  --batch_size 32 \
  --num_workers 2 \
  "$@"
