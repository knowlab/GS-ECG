#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ || ! $3 =~ ^[0-9]+$ ]]; then
    echo "Usage: bash scripts/knowledge_step2/run.sh GPU_FOR_2026 GPU_FOR_2027 GPU_FOR_2028" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
project_root=$PWD
python_bin=${SHD_PYTHON:-python}
run_dir="$project_root/runs_v2/knowledge_step2"
mkdir -p -- "$run_dir"
exec 9> "$run_dir/run.lock"
flock -n 9 || { echo "An experiment launcher is already active." >&2; exit 1; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

seeds=(2026 2027 2028)
gpus=("$@")
pids=()
jobs=()
printf '%s\n' "$$" > "$run_dir/launcher.pid"
printf 'model\tseed\tgpu\tpid\n' > "$run_dir/workers.tsv"
trap 'kill "${pids[@]}" 2>/dev/null || true; wait; exit 130' INT TERM

for i in "${!seeds[@]}"; do
    seed=${seeds[$i]}
    gpu=${gpus[$i]}
    for model in S-nodemo S-wave; do
        job="${model}_seed${seed}"
        out="$run_dir/$job"
        mkdir -p -- "$out"
        printf '\nLauncher %s, GPU %s\n' "$$" "$gpu" >> "$out/train.log"
        CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$project_root/scripts/train_predictor_worker.py" \
            --model-type "$model" --seed "$seed" --num-workers 2 --output-dir "$out" \
            >> "$out/train.log" 2>&1 &
        pids+=("$!")
        jobs+=("$job")
        printf '%s\t%s\t%s\t%s\n' "$model" "$seed" "$gpu" "$!" >> "$run_dir/workers.tsv"
    done
done

failed=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        echo "Training failed for ${jobs[$i]}. See $run_dir/${jobs[$i]}/train.log" >&2
        failed=1
    fi
done
if (( failed )); then
    exit 1
fi

CUDA_VISIBLE_DEVICES= "$python_bin" -u "$project_root/scripts/what_waveform_only_control/analyze_waveform_only_validation.py"
