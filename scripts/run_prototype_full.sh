#!/usr/bin/env bash
# Full nuPlan prototype training and the frozen exp4 transfer comparison.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=/root/miniconda3/envs/diffusion-planner/bin/python3.9
DP=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints
CACHE=/root/cross_workdir/20261130_dp_5shot_seed11_141245/data/cache.pt
PAIRS=${REVIEWED_PAIRS:-/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl}
MANIFESTS=/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs
SCENARIOS=/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset
MAP=/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance
NU_RUNS=/tj-share/yue.liang/cross-diffusion/runs
TRANSFER_RUNS=/root/cross_workdir
EXP_ID=${EXP_ID:-$(date +%Y%m%d_%H%M%S)_exp4_full}
[[ "$EXP_ID" =~ ^[0-9]{8}_[a-zA-Z0-9_.-]+$ ]] || { echo "Invalid EXP_ID" >&2; exit 1; }
NU_RUN="$NU_RUNS/$EXP_ID"
TRANSFER="$TRANSFER_RUNS/$EXP_ID"
[[ -d "$NU_RUNS" && -d "$TRANSFER_RUNS" && ! -e "$NU_RUN" && ! -e "$TRANSFER" ]]
for input in "$DP/args.json" "$DP/model.pth" "$CACHE" "$PAIRS" "$MANIFESTS/val_tasks.jsonl" \
             "$MANIFESTS/test_tasks.jsonl" "$SCENARIOS/dataset_mapping.pkl" "$MAP/metadata.json"; do
    [[ -r "$input" ]] || { echo "Missing input: $input" >&2; exit 1; }
done
if [[ -n ${NUPLAN_DIR:-}${NUPLAN_MANIFEST:-}${NUPLAN_PACK_MANIFEST:-}${NUPLAN_SPLIT_RUN:-} ]]; then
    [[ -d ${NUPLAN_DIR:?Set the NPZ or shard root} ]]
    if [[ -n ${NUPLAN_SPLIT_RUN:-} ]]; then
        [[ -d "$NUPLAN_SPLIT_RUN" && -z ${NUPLAN_MANIFEST:-} && -f ${NUPLAN_PACK_MANIFEST:?Set the shard manifest} ]]
    else
        [[ -f ${NUPLAN_MANIFEST:?Set the verified training manifest} ]]
    fi
    [[ -z ${NUPLAN_PACK_MANIFEST:-} || -f "$NUPLAN_PACK_MANIFEST" ]]
fi
CODE_COMMIT=${CODE_COMMIT:-$(git -C "$PROJECT_ROOT" rev-parse HEAD)}
mkdir -- "$NU_RUN" "$TRANSFER"
exec > >(tee "$NU_RUN/launch.log") 2>&1
trap 'echo "$?" > "$NU_RUN/exit_code.txt"' EXIT
mkdir "$NU_RUN/source"
cp -a -- "$PROJECT_ROOT"/{configs,datasets,engine,evaluation,models,scripts,utils,nuplan_train.json} "$NU_RUN/source/"
cd "$NU_RUN/source"
"$PY" -m pip freeze > "$NU_RUN/environment.txt"
set -x
if [[ -z ${NUPLAN_DIR:-} ]]; then
    "$PY" -m scripts.prepare_prototype_nuplan --raw-root /tj-share/nuscenes/nuplan/dataset/nuplan-v1.1/splits/trainval \
        --map-root /tj-share/nuscenes/nuplan/dataset/maps --args "$DP/args.json" --logs nuplan_train.json \
        --dp-source /root/Diffusion-Planner --workers "${PREPROCESS_WORKERS:-4}" --output "$NU_RUN/prepared"
    NUPLAN_MANIFEST="$NU_RUN/prepared/diffusion_planner_training.json"
    NUPLAN_DIR="$NU_RUN/prepared/data"
fi

if [[ -n ${NUPLAN_SPLIT_RUN:-} ]]; then
    SOURCE=(--nuplan-split-run "$NUPLAN_SPLIT_RUN")
else
    SOURCE=(--nuplan-manifest "$NUPLAN_MANIFEST")
fi
if [[ -n ${NUPLAN_PACK_MANIFEST:-} ]]; then
    SOURCE+=(--nuplan-pack-manifest "$NUPLAN_PACK_MANIFEST")
fi
NAV=(--scenario-root "$SCENARIOS" --map-root "$MAP")
TRAIN="$NU_RUN/source_training"
"$PY" -m scripts.train_prototype_source --args "$DP/args.json" --checkpoint "$DP/model.pth" \
    --nuplan-dir "$NUPLAN_DIR" "${SOURCE[@]}" --epochs 500 \
    --support-size 5 --query-size 3 --workers "${SOURCE_WORKERS:-4}" --seed 11 --flow-steps 10 \
    --val-navigation-manifest "$MANIFESTS/val_tasks.jsonl" "${NAV[@]}" --code-commit "$CODE_COMMIT" --output "$TRAIN"

JOINT="$TRANSFER/joint"
"$PY" -m scripts.train_transfer --method joint --args "$TRAIN/model_args.json" \
    --checkpoint "$TRAIN/navigation_best.pt" --checkpoint-weights model --cache "$CACHE" --pairs "$PAIRS" \
    --val-navigation-manifest "$MANIFESTS/val_tasks.jsonl" "${NAV[@]}" --inversion-steps 20 --seed 11 \
    --code-commit "$CODE_COMMIT" --output "$JOINT"
"$PY" -m scripts.adapt_prototype --args "$JOINT/model_args.json" --checkpoint "$JOINT/navigation_best.pt" \
    --cache "$CACHE" --pairs "$PAIRS" --inversion-steps 20 --seed 11 --code-commit "$CODE_COMMIT" \
    --output "$TRANSFER/memory"
PROTO=(--args "$TRAIN/model_args.json" --checkpoint-weights model)
EVAL=("$PY" -m scripts.evaluate_transfer "${NAV[@]}")
# The best prior checkpoint already has a complete three-seed validation from source training.
"${EVAL[@]}" "${PROTO[@]}" --checkpoint "$TRAIN/navigation_best.pt" --prototype-routing prior \
    --test-manifest "$MANIFESTS/test_tasks.jsonl" --output "$TRANSFER/prior_test"
for split in val test; do
    "${EVAL[@]}" "${PROTO[@]}" --checkpoint "$TRANSFER/memory/adapted.pt" --prototype-routing support_memory \
        "--${split}-manifest" "$MANIFESTS/${split}_tasks.jsonl" --output "$TRANSFER/paired_$split"
done
# Record the previously completed DP validation after checking its task/seed population.
DP_VAL=/root/cross_workdir/20261130_dp_5shot_seed11_141245/train/fft/zero_shot.json
if [[ -r "$DP_VAL" ]]; then
    "$PY" - "$DP_VAL" "$MANIFESTS/val_tasks.jsonl" "$TRANSFER/dp_val_reuse.json" <<'PY'
import json
import sys
from pathlib import Path
from scripts.train_transfer import validate_navigation_rows
source, manifest, output = map(Path, sys.argv[1:])
validation = json.loads(source.read_text())
tasks = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
validate_navigation_rows(validation["rollouts"], tasks, [11, 23, 47])
output.write_text(json.dumps({"source": str(source), "manifest": str(manifest),
                              "metrics": validation["metrics"]}, indent=2) + "\n")
PY
else
    "${EVAL[@]}" --args "$DP/args.json" --checkpoint "$DP/model.pth" --checkpoint-weights ema_state_dict \
        --val-manifest "$MANIFESTS/val_tasks.jsonl" --output "$TRANSFER/dp_val"
fi
"${EVAL[@]}" --args "$DP/args.json" --checkpoint "$DP/model.pth" --checkpoint-weights ema_state_dict \
    --test-manifest "$MANIFESTS/test_tasks.jsonl" --output "$TRANSFER/dp_test"
