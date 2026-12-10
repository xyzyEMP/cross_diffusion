#!/usr/bin/env bash
set -Eeuo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'EOF'
Usage: bash scripts/run_dp_5shot_one_step_8gpu.sh

Runs FFT then joint sequentially on the same four GPUs, each with four-GPU DDP.
Set SEED to override the default seed 23. Inputs and the Python environment are fixed.
EOF
    exit 0
fi
[[ $# == 0 ]] || { echo "Usage: bash $0 [--help]" >&2; exit 2; }

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=/root/miniconda3/envs/diffusion-planner/bin/python3.9
dp=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints
cache=/tj-share/yue.liang/cross-diffusion/runs/20261208_dp_5shot_seed23_launch/cache.pt
pairs=/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl
manifests=/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs
scenarios=/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset
map=/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance
openloop=/tj-share/tartanground/NPZ/test
runs_root=/tj-share/yue.liang/cross-diffusion/runs
seed=${SEED:-23}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

[[ -x $py ]] || { echo "Missing executable: $py" >&2; exit 1; }
for file in "$dp/args.json" "$dp/model.pth" "$cache" "$pairs" \
    "$manifests/val_tasks.jsonl" "$manifests/test_tasks.jsonl" \
    "$scenarios/dataset_mapping.pkl" "$map/metadata.json" \
    "$openloop/manifest.json"; do
    [[ -r $file ]] || { echo "Missing or unreadable input: $file" >&2; exit 1; }
done
[[ -r $scenarios && -r $map && -r $openloop ]] || { echo "Unreadable input directory" >&2; exit 1; }

gpu_count=$("$py" -c 'import torch; print(torch.cuda.device_count())')
[[ $gpu_count == 4 ]] || { echo "Exactly four visible GPUs required; found $gpu_count" >&2; exit 1; }
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} == 4 ]] || { echo "CUDA_VISIBLE_DEVICES must map exactly four GPUs" >&2; exit 1; }

mkdir -p "$runs_root"
run=$(mktemp -d "$runs_root/$(date -u +%Y%m%d)_dp_5shot_one_step_XXXXXX")
trap 'rc=$?; printf "%s\n" "$rc" > "$run/exit_code.txt"' EXIT
trap 'echo "Failed at line $LINENO: $BASH_COMMAND" >&2' ERR
exec > >(tee "$run/startup.log") 2>&1
set -x

if git_root=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) && [[ $git_root == "$repo" ]]; then
    commit=$(git -C "$repo" rev-parse HEAD)
    git -C "$repo" status --short > "$run/git_status.txt"
else
    : "${CODE_COMMIT:?CODE_COMMIT is required when the repository has no git metadata}"
    commit=$CODE_COMMIT
    printf 'No git metadata; CODE_COMMIT=%s\n' "$commit" > "$run/git_status.txt"
fi
mkdir -p "$run/source" "$run/train" "$run/eval" "$run/open_loop"
"$py" - "$repo" "$run/source" <<'PY'
from pathlib import Path
import shutil
import sys
root, snapshot = map(Path, sys.argv[1:])
for name in ("models", "engine", "datasets", "evaluation", "scripts", "utils", "configs"):
    folder = root / name
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for source in folder.rglob("*.py"):
        target = snapshot / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
PY
cp "${BASH_SOURCE[0]}" "$run/run_dp_5shot_one_step_8gpu.sh"
cd "$run/source"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$py" -c 'import sys, torch; print("Python:", sys.version); print("torch:", torch.__version__)' > "$run/environment.txt"
{
    printf 'repo=%s\ncommit=%s\nseed=%s\nsource_snapshot=%s\n' "$repo" "$commit" "$seed" "$run/source"
    printf 'DP=%s\ncache=%s\npairs=%s\nval_manifest=%s\ntest_manifest=%s\n' "$dp" "$cache" "$pairs" "$manifests/val_tasks.jsonl" "$manifests/test_tasks.jsonl"
    printf 'scenarios=%s\nmap=%s\nopen_loop_data=%s\nopen_loop_manifest=%s\n' "$scenarios" "$map" "$openloop" "$openloop/manifest.json"
    printf 'loss=existing dp_loss\nsampling=direct\nscheduling=sequential_fft_then_joint\nddp_world_size=4\nglobal_dog_batch=4\nupdates_per_epoch=2\ntraining_torch_seed=seed+rank\nepoch_pair_sampling_seed=common_seed\nFFT GPUs=%s,%s,%s,%s\njoint GPUs=%s,%s,%s,%s\n' "${devices[0]}" "${devices[1]}" "${devices[2]}" "${devices[3]}" "${devices[0]}" "${devices[1]}" "${devices[2]}" "${devices[3]}"
} > "$run/run_record.txt"
printf 'Run=%s\n' "$run"

nav=(--scenario-root "$scenarios" --map-root "$map")
init=(--args "$dp/args.json" --checkpoint "$dp/model.pth" --checkpoint-weights ema_state_dict)
group() { local IFS=,; echo "$*"; }
lane() (
    set -Eeuo pipefail
    set -x
    method=$1
    eval_gpus=$2
    export CUDA_VISIBLE_DEVICES=$eval_gpus DP_EVAL_GPUS=$eval_gpus
    "$py" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --module scripts.dp_5shot_parallel train \
        --method "$method" --sampling-mode direct "${init[@]}" "${nav[@]}" \
        --cache "$cache" --pairs "$pairs" --val-navigation-manifest "$manifests/val_tasks.jsonl" \
        --seed "$seed" --max-epochs 100 --min-epochs 30 --navigation-every-epochs 5 \
        --early-stop-patience 8 --learning-rate 1e-4 --min-learning-rate 5e-6 \
        --code-commit "$commit" --output "$run/train/$method"
    export CUDA_VISIBLE_DEVICES=${eval_gpus%%,*} DP_EVAL_GPUS=$eval_gpus
    "$py" -u -m scripts.dp_5shot_parallel test --args "$run/train/$method/model_args.json" \
        --checkpoint "$run/train/$method/navigation_best.pt" --checkpoint-weights model "${nav[@]}" \
        --test-manifest "$manifests/test_tasks.jsonl" --inference-seed 10000 --output "$run/eval/$method"
    "$py" -u -m scripts.evaluate_open_loop --args "$run/train/$method/model_args.json" \
        --checkpoint "$run/train/$method/navigation_best.pt" --checkpoint-weights model --sampling-mode direct \
        --data-root "$openloop" --manifest "$openloop/manifest.json" --test-manifest "$manifests/test_tasks.jsonl" \
        --device cpu --output "$run/open_loop/$method"
)
fft_status=0
joint_status=0
lane fft "$(group "${devices[@]}")" > "$run/fft.log" 2>&1 & fft_pid=$!
wait "$fft_pid" || fft_status=$?
lane joint "$(group "${devices[@]}")" > "$run/joint.log" 2>&1 & joint_pid=$!
wait "$joint_pid" || joint_status=$?
printf 'fft_exit=%s\njoint_exit=%s\n' "$fft_status" "$joint_status" > "$run/lane_exit_codes.txt"
if (( fft_status != 0 )); then exit "$fft_status"; fi
if (( joint_status != 0 )); then exit "$joint_status"; fi
