#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/run_dp_prototype_one_step_4gpu.sh 5.0|5.1|5.2|5.3|5.4|5.5|5.6|5.7 [--template-checkpoint PATH]

Runs one independent four-GPU DP prototype experiment. Set CUDA_VISIBLE_DEVICES
to the four assigned devices. For 5.0 and 5.1, an optional template checkpoint
skips template training and starts the router stage from that checkpoint. The
option is not valid for 5.2 or later. This script does not select devices or launch another run.
EOF
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 1 && ( $1 == 5.0 || $1 == 5.1 || $1 == 5.2 || $1 == 5.3 || $1 == 5.4 || $1 == 5.5 || $1 == 5.6 || $1 == 5.7 ) ]] || { usage >&2; exit 2; }

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
experiment=$1
shift
template_checkpoint=
if [[ $# -gt 0 ]]; then
    [[ $# == 2 && $1 == --template-checkpoint ]] || { usage >&2; exit 2; }
    template_checkpoint=$2
    [[ $experiment == 5.0 || $experiment == 5.1 ]] || { echo "--template-checkpoint is only valid for 5.0 and 5.1" >&2; exit 2; }
    [[ -f $template_checkpoint && -r $template_checkpoint ]] || {
        echo "Template checkpoint must be a readable file: $template_checkpoint" >&2; exit 2;
    }
fi
if [[ $experiment == 5.4 || $experiment == 5.5 || $experiment == 5.6 || $experiment == 5.7 ]]; then
    [[ ${SOURCE_EPOCHS:-1} == 1 ]] || { echo "Experiments 5.4-5.7 require SOURCE_EPOCHS=1" >&2; exit 2; }
    case $experiment in
        5.4) shape_variant=sinkhorn ;;
        5.5) shape_variant=bounded_residual ;;
        5.6) shape_variant=invariant_distillation ;;
        5.7) shape_variant=semantic_preservation ;;
    esac
fi
py=/root/miniconda3/envs/diffusion-planner/bin/python3.9
dp=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints
inputs=/tj-share/yue.liang/cross-diffusion/runs/20261209_exp42_exp43_8gpu_resume/inputs
cache=$inputs/cache.pt
pairs=/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl
manifests=/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs
val_openloop=/tj-share/tartanground/NPZ/val
test_openloop=/tj-share/tartanground/NPZ/test
val_manifest=$val_openloop/manifest.json
test_manifest=$test_openloop/manifest.json
val_tasks=$manifests/val_tasks.jsonl
test_tasks=$manifests/test_tasks.jsonl
runs_root=/tj-share/yue.liang/cross-diffusion/runs
run=$(mktemp -d "$runs_root/$(date -u +%Y%m%d)_exp${experiment//./}_XXXXXX")
run_dir=$run
stage=prepare
set_stage() {
    stage=$1
    printf '%s\n' "$stage" > "$run_dir/status/current_stage.txt"
    printf '[%s] stage=%s\n' "$(date -u +%FT%TZ)" "$stage"
}
trap 'rc=$?; mkdir -p "$run_dir/status"; printf "%s\n" "$rc" > "$run_dir/status/exit_code.txt"; printf "%s\n" "$stage" > "$run_dir/status/last_stage.txt"; if [[ $rc != 0 ]]; then printf "failed\n" > "$run_dir/status/state.txt"; fi; printf "Exit code: %s; last stage: %s; run: %s\n" "$rc" "$stage" "$run_dir"' EXIT
trap 'echo "Failed at line $LINENO: $BASH_COMMAND" >&2' ERR
exec > >(tee "$run_dir/launch.log") 2>&1
mkdir -p "$run_dir/status"
printf 'RUN_DIR=%s\nExperiment=%s\nPython=%s\n' "$run_dir" "$experiment" "$py"
printf 'running\n' > "$run_dir/status/state.txt"
set_stage prepare

[[ -x $py ]] || { echo "Missing fixed Python: $py" >&2; exit 1; }
for file in "$dp/args.json" "$dp/model.pth" "$cache" "$pairs" \
    "$val_manifest" "$test_manifest" "$val_tasks" "$test_tasks"; do
    [[ -r $file ]] || { echo "Missing or unreadable input: $file" >&2; exit 1; }
done
for dir in "$val_openloop" "$test_openloop" "$inputs/nuplan-devkit"; do
    [[ -d $dir ]] || { echo "Missing required directory: $dir" >&2; exit 1; }
done
gpu_count=$("$py" -c 'import torch; print(torch.cuda.device_count())')
printf 'Visible GPUs: %s; required: 4\n' "$gpu_count"
[[ $gpu_count == 4 ]] || { echo "Exactly four visible GPUs required; found $gpu_count" >&2; exit 1; }
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} == 4 ]] || { echo "CUDA_VISIBLE_DEVICES must map exactly four assigned GPUs" >&2; exit 1; }

if git_root=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) && [[ $git_root == "$repo" ]]; then
    commit=$(git -C "$repo" rev-parse HEAD)
    git -C "$repo" status --short > "$run_dir/git_status.txt"
else
    : "${CODE_COMMIT:?CODE_COMMIT is required for a deployed source snapshot}"
    : "${CODE_STATUS_FILE:?CODE_STATUS_FILE must record the deployed working tree status}"
    commit=$CODE_COMMIT
    cp -- "$CODE_STATUS_FILE" "$run_dir/git_status.txt"
fi
mkdir -p "$run_dir/source" "$run_dir/train" "$run_dir/eval" "$run_dir/open_loop" "$run_dir/status"
set_stage source_snapshot
"$py" - "$repo" "$run_dir/source" "$repo/docs/experiments" "$experiment" <<'PY'
from pathlib import Path
import shutil
import sys

root, snapshot, experiment_docs = map(Path, sys.argv[1:4])
experiment = sys.argv[4]
extensions = {".py", ".yaml", ".yml", ".json", ".sh"}
for name in ("models", "engine", "datasets", "evaluation", "scripts", "utils", "configs"):
    source_dir = root / name
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    for source in source_dir.rglob("*"):
        if source.is_file() and source.suffix in extensions and "__pycache__" not in source.parts:
            target = snapshot / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
docs = [root / "docs/07_experiments.md", root / "docs/09_transfer_protocol.md"]
for prefix in ("5.0", "5.1"):
    matches = sorted(experiment_docs.glob(prefix + "*.md"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {prefix} experiment document, found {len(matches)}")
    docs.extend(matches)
if experiment in ("5.2", "5.3", "5.4", "5.5", "5.6", "5.7"):
    matches = sorted(experiment_docs.glob("5.2*.md"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one 5.2 experiment document, found {len(matches)}")
    docs.extend(matches)
if experiment in ("5.3", "5.4", "5.5", "5.6", "5.7"):
    matches = sorted(experiment_docs.glob("5.3*.md"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one 5.3 experiment document, found {len(matches)}")
    docs.extend(matches)
if experiment in ("5.4", "5.5", "5.6", "5.7"):
    matches = sorted(experiment_docs.glob("5.4-5.7*.md"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one 5.4-5.7 experiment document, found {len(matches)}")
    docs.extend(matches)
for source in docs:
    target = snapshot / source.relative_to(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
PY
cp -- "${BASH_SOURCE[0]}" "$run_dir/source/scripts/run_dp_prototype_one_step_4gpu.sh"
export PYTHONPATH="$run_dir/source:$inputs/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
set_stage environment
"$py" -m pip freeze > "$run_dir/environment_pip_freeze.txt"
"$py" -c 'import sys, torch; print("Python:", sys.version); print("PyTorch:", torch.__version__); print("CUDA visible:", torch.cuda.device_count())' > "$run_dir/environment.txt"
if [[ $experiment == 5.3 || $experiment == 5.4 || $experiment == 5.5 || $experiment == 5.6 || $experiment == 5.7 ]]; then
    cd "$run_dir/source"
    set -x
    set_stage shape_dictionary
    shape_dictionary=${SHAPE_PROTOTYPES:-$run_dir/shape_dictionary/prototypes.json}
    if [[ -z ${SHAPE_PROTOTYPES:-} ]]; then
        if [[ -z ${NUPLAN_SHAPE_ROOT:-} && -z ${NUPLAN_SHAPE_MANIFEST:-} && -z ${NUPLAN_PACK_MANIFEST:-} ]]; then
            NUPLAN_SHAPE_MANIFEST=$runs_root/20261211_exp53_nDaCq9/shape_dictionary/source_manifest.json
            NUPLAN_PACK_MANIFEST=/tj-share/nuscenes/nuplan/NPZ/diffusion_planner_npzpack_1m_20261202/manifest.json
        fi
        if [[ -n ${NUPLAN_PACK_MANIFEST:-} ]]; then
            : "${NUPLAN_SHAPE_MANIFEST:?Packed input requires a training sample manifest}"
            NUPLAN_SHAPE_ROOT=${NUPLAN_SHAPE_ROOT:-$(dirname -- "$NUPLAN_PACK_MANIFEST")}
        fi
        shape_args=(--npz-dir "${NUPLAN_SHAPE_ROOT:-/tj-share/nuscenes/nuplan/NPZ/train}" \
                    --output "$run_dir/shape_dictionary" --prototype-count 32 --num-points 80 \
                    --seed 11 --device "${SHAPE_CLUSTER_DEVICE:-cpu}")
        if [[ -n ${NUPLAN_SHAPE_MANIFEST:-} ]]; then
            shape_args+=(--manifest "$NUPLAN_SHAPE_MANIFEST")
        fi
        if [[ -n ${NUPLAN_PACK_MANIFEST:-} ]]; then
            shape_args+=(--nuplan-pack-manifest "$NUPLAN_PACK_MANIFEST")
        fi
        "$py" -u -m scripts.build_shape_prototypes "${shape_args[@]}" 2>&1 | tee "$run_dir/status/shape_dictionary.log"
    elif [[ ! -r $shape_dictionary ]]; then
        echo "SHAPE_PROTOTYPES must name a readable prototypes.json: $shape_dictionary" >&2
        exit 1
    fi
    shape_sources_text=$("$py" - "$shape_dictionary" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    record = json.load(stream)
print(record["source_root"])
print(record["source_manifest"])
PY
)
    mapfile -t shape_sources <<< "$shape_sources_text"
    [[ ${#shape_sources[@]} == 2 && -d ${shape_sources[0]} && -r ${shape_sources[1]} ]] || {
        echo "Shape dictionary source_root/source_manifest are not readable" >&2; exit 1;
    }
    source_output="$run_dir/train/source"
    model_output="$run_dir/train/joint"
    shape_variant_args=()
    if [[ -n ${shape_variant:-} ]]; then
        shape_variant_args=(--shape-variant "$shape_variant")
    fi
    {
        printf 'experiment=%s\nrun=%s\ncommit=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$experiment" "$run_dir" "$commit" "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
        printf 'official_args=%s\nofficial_checkpoint=%s\nshape_prototypes=%s\nsource_root=%s\nsource_manifest=%s\n' \
            "$dp/args.json" "$dp/model.pth" "$shape_dictionary" "${shape_sources[0]}" "${shape_sources[1]}"
        printf 'shape_variant=%s\nseed=11\nprototype_count=32\nnum_points=80\nsource_epochs=%s\nsource_batch_size=%s\n' \
            "${shape_variant:-baseline}" \
            "${SOURCE_EPOCHS:-1}" "${SOURCE_BATCH_SIZE:-8}"
        printf 'world_size=4\nsource_checkpoint=%s\nbest_checkpoint=%s\nopen_loop_output=%s\nclosed_loop_output=%s\n' \
            "$source_output/final.pt" "$model_output/validation_best.pt" \
            "$run_dir/open_loop/tartan_test" "$run_dir/eval/closed_loop_test"
        printf 'joint_epochs=100\njoint_learning_rate=1e-4\npair_alignment_weight=1\nrouter_loss_weight=1\ntrain_dp=true\nsampling_mode=direct\nprototype_mode=paired_shape\n'
        printf 'precision=fp32\nworld_size=4\nopen_loop_device=cpu\nclosed_loop_device=cuda\nclosed_loop_workers=2\nprototype_domain=dog\n'
        printf 'cache=%s\npairs=%s\nval_data_root=%s\nval_manifest=%s\nval_task_manifest=%s\n' \
            "$cache" "$pairs" "$val_openloop" "$val_manifest" "$val_tasks"
        printf 'test_data_root=%s\ntest_manifest=%s\ntest_task_manifest=%s\n' \
            "$test_openloop" "$test_manifest" "$test_tasks"
    } > "$run_dir/run_record.txt"
    cd "$run_dir/source"
    torchrun=("$py" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4)
    set_stage shape_source
    "${torchrun[@]}" -m scripts.train_shape_prototype_source --args "$dp/args.json" \
        "${shape_variant_args[@]}" \
        --checkpoint "$dp/model.pth" --shape-prototypes "$shape_dictionary" \
        --data-root "${shape_sources[0]}" --manifest "${shape_sources[1]}" \
        --output "$source_output" --epochs "${SOURCE_EPOCHS:-1}" \
        --batch-size "${SOURCE_BATCH_SIZE:-8}" --learning-rate 1e-4 --seed 11 \
        --code-commit "$commit" 2>&1 | tee "$run_dir/status/shape_source.log"
    set_stage joint
    "${torchrun[@]}" -m scripts.train_dp_prototype --stage joint --prototype-mode paired_shape \
        "${shape_variant_args[@]}" \
        --args "$dp/args.json" --checkpoint "$dp/model.pth" --train-dp --sampling-mode direct \
        --cache "$cache" --pairs "$pairs" --shape-prototypes "$shape_dictionary" \
        --shape-source-checkpoint "$source_output/final.pt" --seed 11 --prototype-count 32 \
        --pair-error-reduction mean --pair-alignment-weight 1 \
        --router-loss-weight 1 --epochs 100 --learning-rate 1e-4 --code-commit "$commit" \
        --val-data-root "$val_openloop" --val-manifest "$val_manifest" --val-task-manifest "$val_tasks" \
        --validation-every-epochs 5 --min-epochs 30 --early-stop-patience 8 \
        --output "$model_output" 2>&1 | tee "$run_dir/status/joint.log"
    set_stage open_loop_test
    "$py" -m scripts.evaluate_open_loop --args "$model_output/model_args.json" \
        --checkpoint "$model_output/validation_best.pt" --checkpoint-weights model \
        --data-root "$test_openloop" --manifest "$test_manifest" --test-manifest "$test_tasks" \
        --device cpu --prototype-domain dog --output "$run_dir/open_loop/tartan_test" \
        2>&1 | tee "$run_dir/status/open_loop_test.log"
    if [[ -z ${shape_variant:-} ]]; then
        set_stage complete
        printf 'complete\n' > "$run_dir/status/state.txt"
        printf 'Run completed: %s\n' "$run_dir"
        exit 0
    fi
    set_stage closed_loop_test
    "$py" -m scripts.evaluate_transfer --args "$model_output/model_args.json" \
        --checkpoint "$model_output/validation_best.pt" --checkpoint-weights model \
        --test-manifest "$test_tasks" \
        --scenario-root /zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset \
        --map-root /zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance \
        --device cuda --prototype-domain dog --inference-seed 10000 --action-distance-m 0.25 \
        --workers 2 --output "$run_dir/eval/closed_loop_test" \
        2>&1 | tee "$run_dir/status/closed_loop_test.log"
    set_stage verify_evaluations
    "$py" - "$run_dir/open_loop/tartan_test" "$run_dir/eval/closed_loop_test" "$test_tasks" "$run_dir/status/evaluation_coverage.json" <<'PY'
import json
import math
import sys
from pathlib import Path

open_loop, closed_loop, manifest, coverage_path = map(Path, sys.argv[1:])
expected = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
expected_ids = [row["sample_id"] for row in expected]
if len(expected_ids) != 597 or len(set(expected_ids)) != 597:
    raise RuntimeError("Frozen test task manifest must contain 597 unique identities")

run = json.loads((open_loop / "run.json").read_text())
rows = json.loads((open_loop / "per_sample.json").read_text())
summary = json.loads((open_loop / "summary.json").read_text())
if not rows:
    raise RuntimeError("Open-loop test has no evaluated trajectories or ADE/FDE results")
if run.get("status") != "complete" or run.get("requested_task_count") != 597:
    raise RuntimeError("Open-loop evaluator did not complete the requested task manifest")
expected_set = set(expected_ids)
row_ids = [row.get("sample_id") for row in rows]
if len(row_ids) != len(set(row_ids)) or not set(row_ids).issubset(expected_set):
    raise RuntimeError("Open-loop per-sample identities contain duplicates or unexpected tasks")
evaluated_ids = set(row_ids)
missing_ids = expected_set - evaluated_ids
reported_missing = run.get("missing_npz_task_ids")
if (not isinstance(reported_missing, list) or len(reported_missing) != len(missing_ids)
        or set(reported_missing) != missing_ids):
    raise RuntimeError("Open-loop missing task identities are not fully accounted for")
if run.get("npz_window_count") != len(rows):
    raise RuntimeError("Open-loop NPZ window count does not match per-sample rows")
if summary.get("all_valid_horizons", {}).get("count") != len(rows):
    raise RuntimeError("Open-loop summary count does not match evaluated tasks")
if rows and not all(math.isfinite(float(summary["all_valid_horizons"][key]))
                    for key in ("ade_m", "fde_m", "score")):
    raise RuntimeError("Open-loop summary has non-finite ADE/FDE")
for row in rows:
    if not all(math.isfinite(float(row[key])) for key in ("ade_m", "fde_m")):
        raise RuntimeError(f"Open-loop non-finite ADE/FDE: {row.get('sample_id')}")

closed_summary = json.loads((closed_loop / "summary.json").read_text())
closed_rows = json.loads((closed_loop / "per_task.json").read_text())
if (closed_summary.get("status") != "complete"
        or closed_summary.get("metrics_scope") != "full"
        or closed_summary.get("tasks_requested") != 597
        or closed_summary.get("tasks_evaluated") != 597
        or closed_summary.get("rollouts_requested") != 597
        or closed_summary.get("rollouts_evaluated") != 597):
    raise RuntimeError("Closed-loop test summary is incomplete")
if len(closed_rows) != 597 or {row.get("sample_id") for row in closed_rows} != set(expected_ids):
    raise RuntimeError("Closed-loop per-task identities do not match frozen test manifest")
micro = closed_summary.get("micro", {})
if not all(math.isfinite(float(micro[key])) for key in ("spl", "sr", "cr", "goal_progress")):
    raise RuntimeError("Closed-loop summary has non-finite aggregate metrics")
for row in closed_rows:
    if not all(math.isfinite(float(row[key])) for key in ("spl", "success", "collision", "goal_progress")):
        raise RuntimeError(f"Closed-loop non-finite metric: {row.get('sample_id')}")
coverage = {
    "status": "complete" if not missing_ids else "complete_with_incomplete_open_loop_inputs",
    "open_loop": {
        "evaluator_status": run["status"],
        "requested": len(expected_ids),
        "evaluated": len(rows),
        "explicitly_missing": len(missing_ids),
        "missing_sample_ids": sorted(missing_ids),
        "metrics_scope": "full" if not missing_ids else "available_subset",
    },
    "closed_loop": {
        "evaluator_status": closed_summary["status"],
        "requested": closed_summary["tasks_requested"],
        "evaluated": closed_summary["tasks_evaluated"],
        "metrics_scope": closed_summary["metrics_scope"],
    },
}
coverage_path.write_text(json.dumps(coverage, indent=2) + "\n")
print(json.dumps(coverage), flush=True)
PY
    completion_state=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
        "$run_dir/status/evaluation_coverage.json")
    set_stage "$completion_state"
    printf '%s\n' "$completion_state" > "$run_dir/status/state.txt"
    printf 'Run status: %s\nRun directory: %s\n' "$completion_state" "$run_dir"
    exit 0
fi
if [[ $experiment == 5.2 ]]; then
    model_output="$run_dir/train/joint"
    router_template_checkpoint=
    templates_stage=not_applicable
else
    model_output="$run_dir/train/learned_router"
    if [[ -n $template_checkpoint ]]; then
        router_template_checkpoint=$template_checkpoint
        templates_stage=skipped_reused_checkpoint
    else
        router_template_checkpoint="$run_dir/train/templates/final.pt"
        templates_stage=run_20_epochs
    fi
fi
{
    printf 'experiment=%s\nrun=%s\ncommit=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$experiment" "$run_dir" "$commit" "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    printf 'args=%s\ncheckpoint=%s\nweights=ema_state_dict\ncache=%s\npairs=%s\n' "$dp/args.json" "$dp/model.pth" "$cache" "$pairs"
    printf 'val_data_root=%s\nval_manifest=%s\nval_task_manifest=%s\n' \
        "$val_openloop" "$val_manifest" "$val_tasks"
    printf 'test_data_root=%s\ntest_manifest=%s\ntest_task_manifest=%s\n' \
        "$test_openloop" "$test_manifest" "$test_tasks"
    printf 'seed=11\nprototype_count=32\nchunk_size=4\ntemperature=1\npair_error_reduction=mean\nsampling_mode=direct\ntrain_dp=true\n'
    if [[ $experiment == 5.2 ]]; then
        printf 'stage=joint,100 max epochs,lr 1e-4,router_loss_weight=1,max_updates=200\ntemplate_checkpoint=none\ntemplates_stage=not_applicable\n'
    else
        printf 'template_checkpoint=%s\ntemplates_stage=%s\nstage=learned_router,100 max epochs,lr 1e-4\n' \
            "$router_template_checkpoint" "$templates_stage"
        if [[ -z $template_checkpoint ]]; then
            printf 'templates=20 epochs,lr 1e-3\n'
        fi
    fi
    printf 'validation=val open-loop,every 5 epochs,min 30,patience 8\n'
    printf 'precision=fp32\nworld_size=4\nupdates_per_epoch=2\nselection=lowest_mean_ade_fde_then_earliest_epoch\ncheckpoint_weights=model\n'
} > "$run_dir/run_record.txt"

cd "$run_dir/source"
common=(--args "$dp/args.json" --checkpoint "$dp/model.pth" --train-dp --sampling-mode direct
        --cache "$cache" --pairs "$pairs" --seed 11 --prototype-count 32 --chunk-size 4
        --temperature 1 --pair-error-reduction mean --code-commit "$commit")
if [[ $experiment == 5.0 ]]; then
    prototype=(--prototype-mode noise)
else
    prototype=(--prototype-mode deformable --deformation-rank 4 --prototype-basis-size 8)
fi
torchrun=("$py" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4)

set -x
if [[ $experiment == 5.2 ]]; then
    set_stage joint
    "${torchrun[@]}" -m scripts.train_dp_prototype "${common[@]}" "${prototype[@]}" \
        --stage joint --epochs 100 --learning-rate 1e-4 --router-loss-weight 1 \
        --val-data-root "$val_openloop" --val-manifest "$val_manifest" --val-task-manifest "$val_tasks" \
        --validation-every-epochs 5 --min-epochs 30 --early-stop-patience 8 \
        --output "$model_output" > "$run_dir/status/joint.log" 2>&1
else
    if [[ -z $template_checkpoint ]]; then
        set_stage templates
        "${torchrun[@]}" -m scripts.train_dp_prototype "${common[@]}" "${prototype[@]}" \
            --stage templates --epochs 20 --learning-rate 1e-3 --output "$run_dir/train/templates" \
            > "$run_dir/status/templates.log" 2>&1
    else
        printf 'Reusing template checkpoint: %s\n' "$template_checkpoint"
    fi
    set_stage learned_router
    "${torchrun[@]}" -m scripts.train_dp_prototype "${common[@]}" "${prototype[@]}" \
        --stage router --epochs 100 --learning-rate 1e-4 --template-checkpoint "$router_template_checkpoint" \
        --val-data-root "$val_openloop" --val-manifest "$val_manifest" --val-task-manifest "$val_tasks" \
        --validation-every-epochs 5 --min-epochs 30 --early-stop-patience 8 \
        --output "$model_output" > "$run_dir/status/learned_router.log" 2>&1
fi
set_stage open_loop_test
"$py" -m scripts.evaluate_open_loop --args "$model_output/model_args.json" \
    --checkpoint "$model_output/validation_best.pt" --checkpoint-weights model \
    --data-root "$test_openloop" --manifest "$test_manifest" --test-manifest "$test_tasks" \
    --device cpu --output "$run_dir/open_loop/tartan_test" > "$run_dir/status/open_loop_test.log" 2>&1
stage=complete
printf 'complete\n' > "$run_dir/status/state.txt"
printf 'Run completed: %s\n' "$run_dir"
