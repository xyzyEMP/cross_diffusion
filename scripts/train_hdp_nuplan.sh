#!/usr/bin/env bash
set -euo pipefail

# 自定义任务执行：bash /tj-share/yue.liang/cross-diffusion/scripts/train_hdp_nuplan.sh
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-/root/miniconda3/envs/diffusion-planner/bin/python3.9}
HDP_DIR=${HDP_DIR:-"$PROJECT_ROOT/third_party/Hyper-Diffusion-Planner/HDP-nuplan"}
PREPARE_DATA=${PREPARE_DATA:-1} # 首次全量预处理；复用已有缓存时改为 0 并填写下面两项。
PREPROCESS_RESUME_DIR=${PREPROCESS_RESUME_DIR:-} # 未完成预处理的旧 NPZ 目录；完整校验后复制并跳过。
RAW_TRAIN_DIR=${RAW_TRAIN_DIR:-/tj-share/nuscenes/nuplan/dataset/nuplan-v1.1/splits/trainval}
MAP_DIR=${MAP_DIR:-/tj-share/nuscenes/nuplan/dataset/maps}
TRAIN_SET=${TRAIN_SET:-}
TRAIN_SET_LIST=${TRAIN_SET_LIST:-}
DP_CHECKPOINT=${DP_CHECKPOINT:-/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/model.pth}
GPU_IDS=${GPU_IDS:-0,1,2,3}
RUNS_ROOT=${RUNS_ROOT:-/tj-share/yue.liang/cross-diffusion/runs}
EXP_ID=${EXP_ID:-$(date +%Y%m%d_%H%M%S)_hdp_nuplan_dp_init}
BATCH_SIZE=${BATCH_SIZE:-2048} # 官方全局 batch，均分到所有 GPU。
TRAIN_EPOCHS=${TRAIN_EPOCHS:-500}
LEARNING_RATE=${LEARNING_RATE:-5e-4}
SEED=${SEED:-3407}
NUM_WORKERS=${NUM_WORKERS:-4} # 每个 GPU 进程。
PREPROCESS_WORKERS=${PREPROCESS_WORKERS:-4} # 独立 CPU 特征提取进程；1 为串行。
EXPECTED_HDP_COMMIT=f37cb9ffc36986510691155126a1fe7a0ea89c32

[[ "$PREPROCESS_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'PREPROCESS_WORKERS must be positive' >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
case "$PREPARE_DATA" in
    1)
        [[ -d "$RAW_TRAIN_DIR" && -d "$MAP_DIR" ]] || { echo 'Missing raw nuPlan DB/map directory' >&2; exit 1; }
        [[ -z "$TRAIN_SET" && -z "$TRAIN_SET_LIST" ]] || { echo 'Set PREPARE_DATA=0 to reuse an existing cache' >&2; exit 1; }
        [[ -z "$PREPROCESS_RESUME_DIR" || -d "$PREPROCESS_RESUME_DIR" ]] || { echo 'Missing preprocessing resume directory' >&2; exit 1; }
        ;;
    0)
        [[ -z "$PREPROCESS_RESUME_DIR" ]] || { echo 'PREPROCESS_RESUME_DIR requires PREPARE_DATA=1' >&2; exit 1; }
        : "${TRAIN_SET:?Set TRAIN_SET to the preprocessed nuPlan NPZ directory}"
        : "${TRAIN_SET_LIST:?Set TRAIN_SET_LIST to its training filename-list JSON}"
        [[ -d "$TRAIN_SET" && -r "$TRAIN_SET_LIST" ]] || { echo 'Missing preprocessed NPZ directory or training list' >&2; exit 1; }
        ;;
    *) echo 'PREPARE_DATA must be 0 or 1' >&2; exit 1 ;;
esac
for file in "$DP_CHECKPOINT" "$HDP_DIR/train_predictor.py" "$HDP_DIR/data_process.py" "$HDP_DIR/nuplan_train.json" "$HDP_DIR/normalization.json" "$PROJECT_ROOT/datasets/nuplan_parallel.py" "$PROJECT_ROOT/scripts/hdp_parallel_preprocess.patch"; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
[[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'GPU_IDS must be comma-separated GPU indices' >&2; exit 1; }
IFS=',' read -r -a gpu_devices <<< "$GPU_IDS"
NPROC=${#gpu_devices[@]}
[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] && (( BATCH_SIZE % NPROC == 0 )) || {
    echo 'BATCH_SIZE must be positive and divisible by the GPU count' >&2; exit 1;
}
[[ "$EXP_ID" =~ ^[0-9]{8}_[a-zA-Z0-9_.-]+$ ]] || { echo 'EXP_ID must start with YYYYMMDD_ and contain no path separators' >&2; exit 1; }
for command in git patch tee; do command -v "$command" >/dev/null; done
HDP_REPO=$(cd -- "$HDP_DIR/.." && pwd -P)
[[ "$(git --git-dir="$HDP_REPO/.git" --work-tree="$HDP_REPO" rev-parse HEAD)" == "$EXPECTED_HDP_COMMIT" ]] || {
    echo "Expected official HDP commit $EXPECTED_HDP_COMMIT; review a changed version before training" >&2; exit 1;
}
git --git-dir="$HDP_REPO/.git" --work-tree="$HDP_REPO" diff --quiet HEAD -- "$HDP_DIR" || { echo 'Official HDP source has uncommitted edits' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
"$PYTHON" -c 'import sys, torch; assert torch.cuda.is_available() and torch.cuda.device_count() == int(sys.argv[1]), "Run this script inside a task with the configured GPUs allocated"' "$NPROC"

RUN_DIR="$RUNS_ROOT/$EXP_ID"
mkdir -p -- "$RUNS_ROOT"
mkdir -- "$RUN_DIR" # 已有运行目录必须报错，不能覆盖。
exec > >(tee "$RUN_DIR/launch.log") 2>&1
SOURCE="$RUN_DIR/source"
mkdir -- "$SOURCE"
cp -a -- "$HDP_DIR/hdp_nuplan" "$SOURCE/"
cp -- "$HDP_DIR/train_predictor.py" "$HDP_DIR/data_process.py" "$HDP_DIR/nuplan_train.json" "$HDP_DIR/normalization.json" "$SOURCE/"
cp -- "$PROJECT_ROOT/datasets/nuplan_parallel.py" "$SOURCE/hdp_nuplan/data_process/parallel.py"
cp -- "$PROJECT_ROOT/scripts/hdp_parallel_preprocess.patch" "$RUN_DIR/preprocess_parallel.patch"
cp -- "${BASH_SOURCE[0]}" "$RUN_DIR/launch.sh"
printf '%s\n' "$EXPECTED_HDP_COMMIT" > "$RUN_DIR/upstream_commit.txt"
printf 'dp_checkpoint=%s\nnormalization=%s\ntraining_log_list=%s\n' "$DP_CHECKPOINT" "$SOURCE/normalization.json" "$SOURCE/nuplan_train.json" > "$RUN_DIR/input_paths.txt"
"$PYTHON" -m pip freeze > "$RUN_DIR/environment.txt"

# 只修改本次运行的源码快照；先初始化模型，再由官方入口创建 DDP、EMA 和优化器。
cat > "$RUN_DIR/dp_initialization.patch" <<'PATCH'
--- a/train_predictor.py
+++ b/train_predictor.py
@@ -91,6 +91,7 @@
     # decoder
     parser.add_argument('--predicted_neighbor_num', type=int, help='number of neighbor agents to predict [Warning] Neighbor prediction is deprecated in HDP', default=10)
     parser.add_argument('--resume_model_path', type=str, help='path to resume model', default=None)
+    parser.add_argument('--dp_checkpoint', type=str, required=True, help='DP weights for a new HDP training run')
 
     parser.add_argument('--use_wandb', default=False, type=boolean)
     parser.add_argument('--notes', default='', type=str)
@@ -100,6 +101,8 @@
     parser.add_argument('--port', default='22323', type=str, help='port')
 
     args = parser.parse_args()
+    if args.resume_model_path is not None:
+        raise ValueError('DP initialization starts a new run; do not set --resume_model_path')
 
     args.state_normalizer = StateNormalizer.from_json(args)
     args.observation_normalizer = ObservationNormalizer.from_json(args)
@@ -158,6 +161,33 @@
 
     # set up model
     diffusion_planner = Hyper_Diffusion_Planner(args)
+    checkpoint = torch.load(args.dp_checkpoint, map_location='cpu', weights_only=False)
+    source_key = 'ema_state_dict' if 'ema_state_dict' in checkpoint else 'model' if 'model' in checkpoint else None
+    source = checkpoint[source_key] if source_key else checkpoint
+    source = {key.removeprefix('module.'): value for key, value in source.items()}
+    target = diffusion_planner.state_dict()
+    compatible = {key: value for key, value in source.items()
+                  if key in target and value.shape == target[key].shape}
+    if not compatible:
+        raise ValueError('No DP checkpoint parameters match the HDP model')
+    missing, unexpected = diffusion_planner.load_state_dict(compatible, strict=False)
+    assert not unexpected
+    if global_rank == 0:
+        import json
+        report = {
+            'checkpoint': args.dp_checkpoint,
+            'source_key': source_key or 'raw_state_dict',
+            'loaded': list(compatible),
+            'reinitialized': missing,
+            'unused_source': {key: {
+                'source_shape': list(value.shape),
+                'target_shape': list(target[key].shape) if key in target else None,
+            } for key, value in source.items() if key not in compatible},
+        }
+        with open(os.path.join(save_path, 'dp_initialization.json'), 'w') as f:
+            json.dump(report, f, indent=2)
+        print(f'DP initialization: {len(compatible)} tensors loaded, {len(missing)} tensors initialized by HDP', flush=True)
+    del checkpoint, source, target, compatible
     diffusion_planner = diffusion_planner.to(rank if args.device == 'cuda' else args.device)
 
     if args.ddp:
--- a/data_process.py
+++ b/data_process.py
@@ -40,7 +40,7 @@
 
     parser.add_argument('--save_path', default='./cache', type=str, help='path to save processed data')
     parser.add_argument('--scenarios_per_type', type=int, default=None, help='number of scenarios per type')
-    parser.add_argument('--total_scenarios', type=int, default=10, help='limit total number of scenarios')
+    parser.add_argument('--total_scenarios', type=int, default=None, help='limit total number of scenarios; default is all')
     parser.add_argument('--shuffle_scenarios', type=bool, default=True, help='shuffle scenarios')
 
     parser.add_argument('--agent_num', type=int, help='number of agents', default=32)
PATCH
patch --batch --fuzz=0 -d "$SOURCE" -p1 < "$RUN_DIR/dp_initialization.patch"
patch --batch --fuzz=0 -d "$SOURCE" -p1 < "$RUN_DIR/preprocess_parallel.patch"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$SOURCE${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$SOURCE"
"$PYTHON" train_predictor.py --help > "$RUN_DIR/train_cli_help.txt"
if [[ "$PREPARE_DATA" == 1 ]]; then
    "$PYTHON" data_process.py --help > "$RUN_DIR/preprocess_cli_help.txt"
    TRAIN_SET="$RUN_DIR/data/npz"
    TRAIN_SET_LIST="$SOURCE/diffusion_planner_training.json"
    preprocess=("$PYTHON" data_process.py --data_path "$RAW_TRAIN_DIR" --map_path "$MAP_DIR" --save_path "$TRAIN_SET" --preprocess_workers "$PREPROCESS_WORKERS")
    if [[ -n "$PREPROCESS_RESUME_DIR" ]]; then
        preprocess+=(--resume_path "$PREPROCESS_RESUME_DIR")
    fi
    printf 'cd %q\n' "$SOURCE" > "$RUN_DIR/preprocess_command.sh"
    printf 'PYTHONPATH=%q ' "$PYTHONPATH" >> "$RUN_DIR/preprocess_command.sh"
    printf '%q ' "${preprocess[@]}" >> "$RUN_DIR/preprocess_command.sh"
    printf '\n' >> "$RUN_DIR/preprocess_command.sh"
    printf 'Full nuPlan preprocessing: %s -> %s\n' "$RAW_TRAIN_DIR" "$TRAIN_SET"
    "${preprocess[@]}"
fi
printf 'train_set=%s\ntrain_set_list=%s\n' "$TRAIN_SET" "$TRAIN_SET_LIST" >> "$RUN_DIR/input_paths.txt"
"$PYTHON" - "$TRAIN_SET_LIST" "$BATCH_SIZE" <<'PY'
import json
import sys
with open(sys.argv[1]) as file:
    samples = json.load(file)
if not isinstance(samples, list) or len(samples) < int(sys.argv[2]):
    raise ValueError('Training list must contain at least one global batch; inspect preprocessing outputs')
print(f'Training samples: {len(samples)}', flush=True)
PY
command=(
    "$PYTHON" -m torch.distributed.run --nnodes 1 --nproc-per-node "$NPROC" --standalone
    train_predictor.py
    --train_set "$TRAIN_SET" --train_set_list "$TRAIN_SET_LIST"
    --dp_checkpoint "$DP_CHECKPOINT"
    --normalization_file_path "$SOURCE/normalization.json"
    --save_dir "$RUN_DIR" --name "$EXP_ID"
    --diffusion_model_type x_start --diffusion_supervision_type x_start
    --planning_hybrid_loss 0.01
    --batch_size "$BATCH_SIZE" --train_epochs "$TRAIN_EPOCHS"
    --learning_rate "$LEARNING_RATE" --seed "$SEED" --num_workers "$NUM_WORKERS"
    --use_ema true --use_wandb false --ddp true
)
printf 'cd %q\n' "$SOURCE" > "$RUN_DIR/command.sh"
printf 'CUDA_VISIBLE_DEVICES=%q PYTHONPATH=%q ' "$CUDA_VISIBLE_DEVICES" "$PYTHONPATH" >> "$RUN_DIR/command.sh"
printf '%q ' "${command[@]}" >> "$RUN_DIR/command.sh"
printf '\n' >> "$RUN_DIR/command.sh"
printf 'Run: %s\nGPUs: %s\nGlobal batch: %s\n' "$RUN_DIR" "$GPU_IDS" "$BATCH_SIZE"
exec "${command[@]}"
