#!/usr/bin/env bash
# Run from the staged seed-11 snapshot bundle on an eight-GPU compute job.
set -euo pipefail
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py=/root/miniconda3/envs/diffusion-planner/bin/python3.9
dp=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints
pairs=/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl
manifests=/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs
scenarios=/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset
map=/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mode=${1:-run}
[[ $# == 0 || ( $# == 1 && ( $mode == --check || $mode == --preflight ) ) ]] || {
    echo "Usage: bash $0 [--check|--preflight]" >&2; exit 2;
}
if [[ $mode != --check ]]; then
    suffix=dp_5shot_seed23
    if [[ $mode == --preflight ]]; then suffix+=_preflight; fi
    shared=$(mktemp -d "$(dirname "$bundle")/$(date -u +%Y%m%d_%H%M%S)_${suffix}_XXXXXX")
    run_id=${shared##*/}
    exec > >(tee "$shared/startup.log") 2>&1
    trap 'rc=$?; echo "$rc" > "$shared/exit_code.txt"' EXIT
    trap 'echo "Failed at line $LINENO: $BASH_COMMAND" >&2' ERR
    printf 'Host=%s UTC=%s mode=%s\nRun=%s\nCUDA_VISIBLE_DEVICES=%s\n' \
        "$(hostname)" "$(date -u -Is)" "$mode" "$shared" "${CUDA_VISIBLE_DEVICES-<unset>}"
    if command -v nvidia-smi >/dev/null; then nvidia-smi -L || echo "nvidia-smi failed"; fi
fi
[[ -x $py ]] || { echo "Missing executable: $py" >&2; exit 1; }
cd "$bundle/source"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
nav=(--scenario-root "$scenarios" --map-root "$map")
init=(--args "$dp/args.json" --checkpoint "$dp/model.pth" --checkpoint-weights ema_state_dict)
for file in "$dp/model.pth" "$dp/args.json" "$pairs" "$manifests"/{test,val}_tasks.jsonl "$scenarios/dataset_mapping.pkl" "$map/metadata.json" "$bundle/cache.pt"; do
    test -r "$file" || { echo "Missing input: $file" >&2; exit 1; }
done
if [[ ${1:-} == --check ]]; then
    exec "$py" "$bundle/dp_5shot_parallel.py" check "${nav[@]}" "${init[@]}" --pairs "$pairs" \
        --cache "$bundle/cache.pt" --val-navigation-manifest "$manifests/val_tasks.jsonl"
fi
count=$("$py" -c 'import torch; print(torch.cuda.device_count())')
echo "Python=$py visible_GPU_count=$count"
(( count >= 8 )) || { echo "Eight visible GPUs required; found $count" >&2; exit 1; }
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
# Publish results to the shared drive and expose the standard Tartan run path.
run="/root/cross_workdir/$run_id"
mkdir -p /root/cross_workdir
[[ ! -e "$run" && ! -L "$run" ]]
ln -sT "$shared" "$run"
if [[ $mode == --preflight ]]; then
    "$py" -c 'from scripts import train_transfer, evaluate_transfer; import torch; print([torch.ones(1, device=f"cuda:{i}").item() for i in range(8)])'
    echo "Preflight passed"
    exit 0
fi
cp "$bundle"/{run_dp_5shot_8gpu.sh,dp_5shot_parallel.py,source_record.json} "$run/"
"$py" -m pip freeze > "$run/environment.txt"
printf 'Run: %s\nSnapshot: %s\n' "$shared" "$PWD" | tee "$run/launch.txt"

lane() (
    set -ex
    method=$1
    export DP_EVAL_GPUS=$2 CUDA_VISIBLE_DEVICES=${2%%,*}
    "$py" -u "$run/dp_5shot_parallel.py" train --method "$method" "${init[@]}" "${nav[@]}" \
        --pairs "$pairs" --cache "$bundle/cache.pt" --val-navigation-manifest "$manifests/val_tasks.jsonl" \
        --seed 23 --code-commit 1af1f64bc8da907996c9dd5eec177ad8131c0d3d --output "$run/train/$method"
    "$py" -u "$run/dp_5shot_parallel.py" test --args "$run/train/$method/model_args.json" \
        --checkpoint "$run/train/$method/navigation_best.pt" --checkpoint-weights model "${nav[@]}" \
        --test-manifest "$manifests/test_tasks.jsonl" --inference-seed 10000 --output "$run/eval/$method"
)
group() { local IFS=,; echo "$*"; }
lane fft "$(group "${devices[@]:0:4}")" > "$run/fft.log" 2>&1 & fft_pid=$!
lane joint "$(group "${devices[@]:4:4}")" > "$run/joint.log" 2>&1 & joint_pid=$!
status=0
wait "$fft_pid" || status=1
wait "$joint_pid" || status=1
exit "$status"
