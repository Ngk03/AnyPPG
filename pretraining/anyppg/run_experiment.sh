#!/bin/bash
set -eo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
IFS=, read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
num_gpus="${#gpu_ids[@]}"
num_processes="${NPROC_PER_NODE:-$((num_gpus > 0 ? num_gpus : 1))}"
master_port="${MASTER_PORT:-29506}"

# Example run settings. Pass training arguments to override these defaults.
command=(
    torchrun
    --nproc_per_node "$num_processes"
    --master_port "$master_port"
    "$script_dir/main.py"
    --memo clip
    --datasets pulsedb mcmed hsp cfs mesa
    --epochs 5
    --batch_size 4
    --lr 4e-4
    --weight_decay 1e-2
    --mixed_precision bf16
    --embed_dim 128
    --emb_dropout 0.0
    --log_interval 1
    --save_interval 500
    --wandb_project anyppg
)
if [[ -n "${WANDB_ENTITY:-}" ]]; then
    command+=(--wandb_entity "$WANDB_ENTITY")
fi

exec "${command[@]}" "$@"
