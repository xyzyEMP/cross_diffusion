#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/run_dp_5shot_open_loop_4gpu.sh fft|joint

Runs one independent four-GPU five-shot DP transfer job. FFT resumes from
the recorded epoch-25 checkpoint; joint starts from the official DP EMA.
Set FFT_RESUME_DIR to the isolated resume bundle for fft, and set
CUDA_VISIBLE_DEVICES to the four assigned devices.
EOF
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# == 1 && ( $1 == fft || $1 == joint ) ]] || { usage >&2; exit 2; }

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
method=$1
py=/root/miniconda3/envs/diffusion-planner/bin/python3.9
dp=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints
cache=/tj-share/yue.liang/cross-diffusion/runs/20261208_dp_5shot_seed23_launch/cache.pt
pairs=/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl
manifests=/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs
val_openloop=/tj-share/tartanground/NPZ/val
test_openloop=/tj-share/tartanground/NPZ/test
val_manifest=$val_openloop/manifest.json
test_manifest=$test_openloop/manifest.json
val_tasks=$manifests/val_tasks.jsonl
test_tasks=$manifests/test_tasks.jsonl
runs_root=/tj-share/yue.liang/cross-diffusion/runs
seed=23

run=$(mktemp -d "$runs_root/$(date -u +%Y%m%d)_dp_5shot_open_loop_${method}_XXXXXX")
run_dir=$run
stage=prepare
trap 'rc=$?; mkdir -p "$run_dir/status"; printf "%s\n" "$rc" > "$run_dir/status/exit_code.txt"; printf "%s\n" "$stage" > "$run_dir/status/last_stage.txt"' EXIT
trap 'echo "Failed at line $LINENO: $BASH_COMMAND" >&2' ERR
exec > >(tee "$run_dir/launch.log") 2>&1

[[ -x $py ]] || { echo "Missing fixed Python: $py"; exit 1; }
for file in "$dp/args.json" "$dp/model.pth" "$cache" "$pairs" \
    "$val_manifest" "$test_manifest" "$val_tasks" "$test_tasks"; do
    [[ -r $file ]] || { echo "Missing or unreadable input: $file"; exit 1; }
done
[[ -r $val_openloop && -r $test_openloop ]] || { echo "Unreadable open-loop data directory"; exit 1; }

gpu_count=$("$py" -c 'import torch; print(torch.cuda.device_count())')
[[ $gpu_count == 4 ]] || { echo "Exactly four visible GPUs required; found $gpu_count"; exit 1; }
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} == 4 ]] || { echo "CUDA_VISIBLE_DEVICES must map exactly four assigned GPUs"; exit 1; }

if git_root=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) && [[ $git_root == "$repo" ]]; then
    commit=$(git -C "$repo" rev-parse HEAD)
    git -C "$repo" status --short > "$run_dir/git_status.txt"
else
    : "${CODE_COMMIT:?CODE_COMMIT is required for a deployed source snapshot}"
    : "${CODE_STATUS_FILE:?CODE_STATUS_FILE must record the deployed working tree status}"
    commit=$CODE_COMMIT
    cp -- "$CODE_STATUS_FILE" "$run_dir/git_status.txt"
fi

if [[ $method == fft ]]; then
    : "${FFT_RESUME_DIR:?FFT_RESUME_DIR must identify the isolated FFT resume bundle}"
    fft_resume=$FFT_RESUME_DIR
    [[ -d $fft_resume ]] || { echo "FFT_RESUME_DIR is not a directory: $fft_resume"; exit 1; }
    args=$fft_resume/model_args.json
    checkpoint=$fft_resume/last.pt
    checkpoint_weights=model
else
    args=$dp/args.json
    checkpoint=$dp/model.pth
    checkpoint_weights=ema_state_dict
fi
[[ -r $args && -r $checkpoint ]] || { echo "Missing or unreadable $method initialization"; exit 1; }

mkdir -p "$run_dir/source" "$run_dir/train" "$run_dir/open_loop" "$run_dir/status"
"$py" - "$repo" "$run_dir/source" <<'PY'
from pathlib import Path
import shutil
import sys

root, snapshot = map(Path, sys.argv[1:])
for name in ("models", "engine", "datasets", "evaluation", "scripts", "utils", "configs"):
    source_dir = root / name
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    for source in source_dir.rglob("*.py"):
        if "__pycache__" in source.parts:
            continue
        target = snapshot / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
PY
cp -- "${BASH_SOURCE[0]}" "$run_dir/source/scripts/run_dp_5shot_open_loop_4gpu.sh"
export PYTHONPATH="$run_dir/source${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -m pip freeze > "$run_dir/environment_pip_freeze.txt"
"$py" -c 'import sys, torch; print("Python:", sys.version); print("PyTorch:", torch.__version__); print("CUDA visible:", torch.cuda.device_count())' > "$run_dir/environment.txt"

train_output=$run_dir/train/$method
{
    printf 'method=%s\nrun=%s\ncommit=%s\nCUDA_VISIBLE_DEVICES=%s\n' \
        "$method" "$run_dir" "$commit" "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    printf 'source_snapshot=%s\nseed=%s\nrank_seed_rule=seed+rank\npair_order_seed=%s\n' \
        "$run_dir/source" "$seed" "$seed"
    printf 'args=%s\ncheckpoint=%s\ncheckpoint_weights=%s\nresume=%s\n' \
        "$args" "$checkpoint" "$checkpoint_weights" "$([[ $method == fft ]] && echo true || echo false)"
    printf 'cache=%s\npairs=%s\n' "$cache" "$pairs"
    printf 'target=5_dog_support_samples_from_cache\nsource=reviewed_car_pairs\n'
    printf 'val_data_root=%s\nval_manifest=%s\nval_task_manifest=%s\n' "$val_openloop" "$val_manifest" "$val_tasks"
    printf 'test_data_root=%s\ntest_manifest=%s\ntest_task_manifest=%s\n' "$test_openloop" "$test_manifest" "$test_tasks"
    printf 'sampling=direct\nlearning_rate=1e-4\nmin_learning_rate=5e-6\noptimizer=AdamW\nweight_decay=1e-4\n'
    printf 'max_epochs=100\nmin_epochs=30\nvalidation_every_epochs=5\nearly_stop_patience=8\n'
    printf 'world_size=4\nglobal_dog_batch=4\nupdates_per_epoch=2\nselection=minimum_open_loop_(ADE+FDE)/2\n'
    if [[ $method == fft ]]; then
        printf 'FFT_RESUME_DIR=%s\nloss=dog_target_dp_loss\nresume_epoch=25\nresume_target_updates=50\nresume_optimizer_scheduler=true\nresume_pair_sequence=replay_seed23\nresume_training_rng=reset_seed23\nselection_history_starts_at=25\n' "$fft_resume"
    else
        printf 'loss=dog_target_dp_loss+car_source_dp_loss\ninitialization=official_DP_EMA\n'
    fi
} > "$run_dir/run_record.txt"

cp -- "${BASH_SOURCE[0]}" "$run_dir/run_dp_5shot_open_loop_4gpu.sh"
cd "$run_dir/source"
torchrun=("$py" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --module scripts.train_transfer)
common=(--method "$method" --sampling-mode direct --args "$args" --checkpoint "$checkpoint"
        --checkpoint-weights "$checkpoint_weights" --cache "$cache" --pairs "$pairs" --seed "$seed"
        --validation-mode open_loop --val-data-root "$val_openloop" --val-manifest "$val_manifest"
        --val-task-manifest "$val_tasks" --validation-every-epochs 5 --max-epochs 100 --min-epochs 30
        --early-stop-patience 8 --learning-rate 1e-4 --min-learning-rate 5e-6
        --code-commit "$commit" --output "$train_output")
if [[ $method == fft ]]; then
    common+=(--resume --reset-resume-rng)
fi

set -x
stage=training_$method
"${torchrun[@]}" "${common[@]}" > "$run_dir/status/${method}_train.log" 2>&1
stage=open_loop_test_$method
"$py" -m scripts.evaluate_open_loop --args "$train_output/model_args.json" \
    --checkpoint "$train_output/validation_best.pt" --checkpoint-weights model \
    --data-root "$test_openloop" --manifest "$test_manifest" --test-manifest "$test_tasks" \
    --device cpu --output "$run_dir/open_loop/test" > "$run_dir/status/open_loop_test.log" 2>&1
stage=complete
printf 'complete\n' > "$run_dir/status/state.txt"
printf 'Run completed: %s\n' "$run_dir"
