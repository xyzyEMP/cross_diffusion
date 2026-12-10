#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/tj-share/yue.liang/cross-diffusion/runs/20261209_exp42_exp43_8gpu_resume
PY=/root/miniconda3/envs/diffusion-planner/bin/python3.9
INPUTS="$ROOT/inputs"
DP_ARGS=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/args.json
DP_CKPT=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/model.pth
PAIRS=/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl
MANIFESTS=/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs
SCENARIO_ROOT=/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset
TARTAN_MAP=/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance
NUPLAN_MANIFEST=/tj-share/yue.liang/cross-diffusion/runs/20261208_131127_nuplan_dp_flow_fast8/scenarios.jsonl
NUPLAN_MAP=/tj-share/nuscenes/nuplan/dataset/maps
HDP_ROOT=/tj-share/yue.liang/cross-diffusion/third_party/Hyper-Diffusion-Planner/HDP-nuplan
CODE_COMMIT=1af1f64bc8da907996c9dd5eec177ad8131c0d3d+uncommittedsource+resume_ddp

test -x "$PY"
for input in "$DP_ARGS" "$DP_CKPT" "$PAIRS" "$INPUTS/cache.pt" "$INPUTS/path_map.json" \
             "$MANIFESTS/val_tasks.jsonl" "$MANIFESTS/test_tasks.jsonl" "$NUPLAN_MANIFEST" \
             "$INPUTS/exp42/train/learned_router/last.pt" "$INPUTS/exp43/train/templates/last.pt" \
             "$ROOT/exp42/source/scripts/train_dp_prototype.py" "$ROOT/exp43/source/scripts/train_dp_prototype.py" \
             "$ROOT/open_loop_exp42/after_tests.py"; do
  test -f "$input"
done
for input in "$SCENARIO_ROOT" "$TARTAN_MAP" "$NUPLAN_MAP" "$HDP_ROOT" "$INPUTS/nuplan-devkit"; do
  test -d "$input"
done
"$PY" -c 'import torch; assert torch.cuda.device_count() == 8, "This task requires exactly 8 visible GPUs"'
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
test "${#GPUS[@]}" -eq 8
mkdir "$ROOT/execution"
cp -- "$0" "$ROOT/execution/launch.sh"
"$PY" -m pip freeze > "$ROOT/execution/environment.txt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=HASWELL

pipeline() (
  experiment="$1"
  export CUDA_VISIBLE_DEVICES="$2"
  RUN="$ROOT/$experiment"
  SOURCE="$RUN/source"
  LOG_DIR="$RUN/logs/${experiment}_pipeline"
  mkdir -p "$RUN/train" "$RUN/eval" "$RUN/logs"
  mkdir "$LOG_DIR"
  trap 'rc=$?; trap - EXIT; printf "%s\n" "$rc" > "$LOG_DIR/exit_status.txt"; exit "$rc"' EXIT
  export PYTHONPATH="$SOURCE:$HDP_ROOT:$INPUTS/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
  cd "$SOURCE"
  COMMON=(--train-dp --args "$DP_ARGS" --checkpoint "$DP_CKPT" --cache "$INPUTS/cache.pt"
          --pairs "$PAIRS" --code-commit "$CODE_COMMIT" --seed 11 --prototype-count 32
          --chunk-size 4 --temperature 1)
  ROUTER=(--stage router --epochs 100 --learning-rate 1e-4
          --val-navigation-manifest "$MANIFESTS/val_tasks.jsonl"
          --scenario-root "$SCENARIO_ROOT" --map-root "$TARTAN_MAP"
          --navigation-every-epochs 5 --min-epochs 30 --early-stop-patience 8)
  TRAIN=("$PY" -m torch.distributed.run --rdzv-backend=c10d --rdzv-endpoint=localhost:0
         --rdzv-id="$experiment" --nnodes=1 --nproc_per_node=4
         -m scripts.train_dp_prototype)
  if [[ "$experiment" == exp42 ]]; then
    cp -a "$INPUTS/exp42/train/templates" "$RUN/train/templates"
    TEMPLATE="$INPUTS/exp42/train/templates/final.pt"
    RESUME=(--resume-from "$INPUTS/exp42/train/learned_router" --resume-path-map "$INPUTS/path_map.json")
  else
    COMMON+=(--pair-error-reduction max)
    printf '%s: resume templates from epoch 16\n' "$experiment"
    "${TRAIN[@]}" "${COMMON[@]}" --stage templates --epochs 20 --learning-rate 1e-3 \
      --resume-from "$INPUTS/exp43/train/templates" --resume-path-map "$INPUTS/path_map.json" \
      --output "$RUN/train/templates" > "$LOG_DIR/train_templates.log" 2>&1
    TEMPLATE="$RUN/train/templates/final.pt"
    RESUME=()
  fi
  printf '%s: learned router\n' "$experiment"
  "${TRAIN[@]}" "${COMMON[@]}" "${ROUTER[@]}" "${RESUME[@]}" \
    --template-checkpoint "$TEMPLATE" --output "$RUN/train/learned_router" \
    > "$LOG_DIR/train_learned_router.log" 2>&1
  printf '%s: fixed router\n' "$experiment"
  "${TRAIN[@]}" "${COMMON[@]}" "${ROUTER[@]}" \
    --template-checkpoint "$RUN/train/templates/initial.pt" --output "$RUN/train/fixed_router" \
    > "$LOG_DIR/train_fixed_router.log" 2>&1
  for group in learned_router fixed_router; do
    printf '%s: %s independent tests\n' "$experiment" "$group"
    "$PY" -m scripts.evaluate_transfer \
      --args "$RUN/train/$group/model_args.json" \
      --checkpoint "$RUN/train/$group/navigation_best.pt" --checkpoint-weights model \
      --test-manifest "$MANIFESTS/test_tasks.jsonl" --scenario-root "$SCENARIO_ROOT" --map-root "$TARTAN_MAP" \
      --output "$RUN/eval/${group}_tartan_test" --inference-seed 10000 \
      > "$LOG_DIR/eval_${group}_tartan_test.log" 2>&1
    "$PY" -m scripts.evaluate_nuplan_fast \
      --scenario-manifest "$NUPLAN_MANIFEST" --map-root "$NUPLAN_MAP" \
      --planner-config "$SOURCE/configs/planner/diffusion_planner_dp.yaml" --inference-seed 11 \
      --goal-radius-m 2 --output "$RUN/eval/${group}_nuplan_fast8" \
      "args_file=$RUN/train/$group/model_args.json" "ckpt_path=$RUN/train/$group/navigation_best.pt" \
      checkpoint_weights=model device=cuda > "$LOG_DIR/eval_${group}_nuplan_fast8.log" 2>&1
  done
)

pipeline exp42 "${GPUS[0]},${GPUS[1]},${GPUS[2]},${GPUS[3]}" > "$ROOT/execution/exp42.log" 2>&1 &
pid42=$!
pipeline exp43 "${GPUS[4]},${GPUS[5]},${GPUS[6]},${GPUS[7]}" > "$ROOT/execution/exp43.log" 2>&1 &
pid43=$!
printf '4.2 PID %s; 4.3 PID %s; logs: %s\n' "$pid42" "$pid43" "$ROOT/execution"
status42=0
status43=0
wait "$pid42" || status42=$?
wait "$pid43" || status43=$?
printf '4.2 exit %s; 4.3 exit %s\n' "$status42" "$status43"
if [[ "$status42" -eq 0 ]]; then
  "$PY" "$ROOT/open_loop_exp42/after_tests.py" > "$ROOT/execution/open_loop_exp42.log" 2>&1
fi
test "$status42" -eq 0 && test "$status43" -eq 0
