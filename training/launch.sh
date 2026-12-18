#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 5 ]; then
    echo "Usage: bash training/launch.sh BAGEL_ROOT MODEL_DIR PREPARED_DIR RUN_DIR GPUS" >&2
    exit 2
fi
script_dir="$(cd "$(dirname "$0")" && pwd)"
bagel_root="$(cd "$1" && pwd)"
model_dir="$(cd "$2" && pwd)"
export UAVREASON_PREPARED="$(cd "$3" && pwd)"
run_dir="$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$4")"
gpus="$5"
test -s "$model_dir/ema.safetensors"
test -s "$UAVREASON_PREPARED/manifest.json"
mkdir "$run_dir"
export PYTHONPATH="$bagel_root:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline DEPTH_DMAX=120 DEPTH_NEAR_WHITE=1
cd "$bagel_root"
exec torchrun --standalone --nproc_per_node="$gpus" "$script_dir/train_uavreason.py" \
    --dataset_config_file "$UAVREASON_PREPARED/uav_mix_main.yaml" \
    --model_path "$model_dir" --resume_from "$model_dir" --resume_model_only True \
    --finetune_from_ema True --finetune_from_hf True --auto_resume False \
    --copy_init_moe False --layer_module Qwen2MoTDecoderLayer --max_latent_size 64 \
    --visual_gen True --visual_und True --mse_weight 2 --ce_weight 1 \
    --lr 8e-6 --min_lr 1e-7 --warmup_steps 500 --lr_scheduler cosine --total_steps 10000 \
    --expected_num_tokens 7680 --max_num_tokens 8640 --max_num_tokens_per_sample 8640 \
    --save_every 1000 --num_workers 1 --num_shard "$gpus" \
    --results_dir "$run_dir" --checkpoint_dir "$run_dir/checkpoints" --wandb_offline True
