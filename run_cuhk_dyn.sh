#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

# CUDA_VISIBLE_DEVICES=4

source ./pc_env.sh

data_root="xxx/CUHK-PEDES"
if [[ ! -d "$data_root" && -d "../CUHK-PEDES" ]]; then
    data_root="../CUHK-PEDES"
fi

exec python train.py \
    --name TAN-cleanDYN \
    --img_aug \
    --MLM \
    --dyn_clean_caption \
    --dyn_objective global_ce_local_ce \
    --dyn_mode attribute \
    --dyn_vocab_size 49408 \
    --dyn_global_weight 0.0 \
    --dyn_local_weight 1.0 \
    --dyn_weight 0.3333 \
    --batch_size 64 \
    --dataset_name CUHK-PEDES \
    --root_dir "$data_root" \
    --val_dataset val \
    --eval_period 1 \
    --loss_names 'itc+cdm+chm+dyn' \
    --num_epoch 60 \
    "$@"
