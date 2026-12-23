#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

# CUDA_VISIBLE_DEVICES=4

source ./pc_env.sh

dyn_filter="${DYN_FILTER:-stop_words}"

data_root="xxx/CUHK-PEDES"
if [[ ! -d "$data_root" && -d "../CUHK-PEDES" ]]; then
    data_root="../CUHK-PEDES"
fi

exec python train.py \
    --name "TAN-${dyn_filter}" \
    --dyn_filter "$dyn_filter" \
    --img_aug \
    --MLM \
    --dyn_objective fusion \
    --dyn_mode legacy \
    --dyn_vocab_size 49408 \
    --dyn_weight 0.333333 \
    --batch_size 64 \
    --dataset_name CUHK-PEDES \
    --root_dir "$data_root" \
    --val_dataset val \
    --eval_period 1 \
    --loss_names 'itc+cdm+chm+dyn' \
    --num_epoch 60 \
    "$@"
