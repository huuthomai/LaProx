#!/usr/bin/env bash
set -euo pipefail

gpu_id="${1:?Usage: bash eval_longBench.sh <gpu_id>}"
# Select models, methods and budgets here; README.md shows the full sweep.
cache_budgets=(128)
kernel_size=7
save_dir="results_long_bench"

models=(
    "meta-llama/Meta-Llama-3.1-8B-Instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
)

methods=(FullKV SnapKV LaProx)

for model_path in "${models[@]}"; do
    for max_capacity_prompts in "${cache_budgets[@]}"; do
        for method in "${methods[@]}"; do
            PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$gpu_id" \
                python3 run_longbench.py \
                    --method "$method" \
                    --model_path "$model_path" \
                    --max_capacity_prompts "$max_capacity_prompts" \
                    --kernel_size "$kernel_size" \
                    --save_dir "$save_dir"
        done
    done
done
