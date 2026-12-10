# 实验与资源

本页统一说明训练、评估、数据构建和部署使用的固定路径与 CLI。本文约束新运行；既有运行的实际地址只在对应历史实验记录中保留，不追溯修改。当前代码不会自动创建 cache、split、manifest 或建议的输出子目录。

## 固定连接与路径

本次 DP 实验 2/3 使用 `ssh -p 56163 root@220.196.169.30` 登录，已核对两张 NVIDIA L20 可用。此前端口 `56137` 的会话没有可见 GPU，其已有产物继续只读使用。命令从项目根目录或本次运行的代码快照执行；Python 使用 `PY=/root/miniconda3/envs/diffusion-planner/bin/python3.9`。这是服务器上 conda 环境 `diffusion-planner` 的可执行文件，不要自行切换环境。

2026-12-02 用户另行授权 `ssh -p 56137 root@220.196.169.30` 参与 nuPlan NPZ 的日志映射与解包。该机使用同一 Python 路径；已确认两机共享 `/tj-share` 中本次处理目录，双机任务记录见 [NPZ 划分](experiments/nuplan_npz_split.md)。

本次已有 nuPlan NPZ 的划分结果直接存放于 `/tj-share/nuscenes/nuplan/NPZ/train`、`test`、`val`，使用独立 `.npz` 文件。处理脚本、日志和划分清单保存于本次 nuPlan `RUN_DIR`；原始 pack 在解包核验完成后归档到该 run 的 `source_archive/`。

| 变量/路径 | 用途 | 固定位置/规则 |
|---|---|---|
| `CODE_ROOT` | 当前代码部署目录 | `/tj-share/yue.liang/cross-diffusion` |
| `DATA_ROOT` | 原始数据 | `/tj-share/tartanground/ModularNeighborhood` |
| `INPUT_ROOT` | 已有 cache、manifest 等历史输入，只读引用 | `/tj-share/cross_diffusion_workdir` |
| `SOURCE_ROOT` | 已有 source args 和初始化 checkpoint，只读引用 | `/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion`；文件位于 `checkpoints/args.json`、`checkpoints/model.pth` |
| `RUNS_ROOT` | 新实验输出父目录 | TartanGround：`/root/cross_workdir`；本次官方 nuPlan 流程：`/tj-share/yue.liang/cross-diffusion/runs` |
| `EXP_ID` | 每次运行唯一标识 | 以 `YYYYMMDD_` 开头，例如 `20261009_anymal_seed11_run01`；已有目录不可复用 |
| `RUN_DIR` | 本次运行目录 | `$RUNS_ROOT/$EXP_ID` |

`EXP_ID` 对应 `$RUNS_ROOT` 的直接子目录，因此只有该层目录名必须以日期开头。`RUN_DIR` 内的 checkpoint、summary、日志等文件及子目录沿用工具的现有命名，不要求加日期前缀。

2026-12-09 用户授权实验 4.2/4.3 的八卡续跑使用共享盘 `/tj-share/yue.liang/cross-diffusion/runs` 作为本次 `RUNS_ROOT`，以便自定义任务的新容器访问。旧 `/root/cross_workdir` 中的 checkpoint、代码和必要输入复制到本次新日期 run，原件保留；具体复制清单和续跑命令记录在对应实验文档中。

## 文件落点与操作约束

| 类别 | 位置与规则 |
|---|---|
| 原始数据 | 从 `$DATA_ROOT` 读取；不覆盖、迁移或在此生成实验产物 |
| 已有 cache、manifest | 从 `$INPUT_ROOT` 只读引用。历史输入可以继续引用旧工作区或 archive 中的文件，不迁移或重生成输入 |
| source args、初始化权重 | 从 `$SOURCE_ROOT/checkpoints/` 只读引用，不与新训练 checkpoint 混放 |
| 所有新生成产物 | 日志、报告、图表、checkpoint、评估结果、cache、manifest、pair 结果等均保存在所属 `$RUN_DIR` 内 |
| 建议的输出子路径 | 可由执行者在 `$RUN_DIR` 下指定 `data/cache/`、`data/manifests/`、`data/pairs/` 等；这些只是路径建议，不表示现有工具会自动创建它们。运行前按入口要求创建目录 |
| 代码快照 | 记录实际代码位置；不得修改正在运行的代码快照或输入，不得搬动运行目录或由其他任务覆盖产物 |
| 历史产物 | 旧工作区、archive 和已有实验输出继续只读引用；未经确认不得移动、覆盖或删除 |
| 临时文件 | 可使用 `/tmp` 中带任务标识的文件；需要保留的运行证据也保存到所属 `$RUN_DIR` |
| 实验文档 | `docs/experiments/<experiment>.md`；记录 run ID、实际代码/输入/输出地址、参数、完成状态和结果。通用路径规则只维护在本页 |

新实验在创建输出前确认 `$RUN_DIR` 不存在；每次运行使用新的日期前缀 ID，不复用已有目录。执行记录实际启动命令、输入/输出地址，并区分训练、验证和测试数据。路径未规定或不可用时先确认，不选择静默替代位置。新规则不要求改写历史文档；例如 [1_DP 全量微调上限参考](experiments/1_DP全量微调上限参考.md) 保留该次运行的历史地址。

## 官方 HDP 的 nuPlan 训练

入口为 [`scripts/train_hdp_nuplan.sh`](../scripts/train_hdp_nuplan.sh)，使用上述 Python 环境和 GPU `0,1,2,3`。用户已确认本次流程的 `RUNS_ROOT=/tj-share/yue.liang/cross-diffusion/runs`，缓存、日志、源码快照和权重均保存于其新的日期子目录；不使用空间不足的容器根盘。官方源码部署在 `$CODE_ROOT/third_party/Hyper-Diffusion-Planner/HDP-nuplan`，固定 commit `f37cb9ffc36986510691155126a1fe7a0ea89c32`。每次运行复制源码到新 `$RUN_DIR/source`，仅对该快照增加 DP 初始化：筛选同名、同 shape 权重后加载，再由官方入口创建 DDP、EMA 和优化器；不恢复 DP 优化器状态，不覆盖原源码。

原始训练日志位于 `/tj-share/nuscenes/nuplan/dataset/nuplan-v1.1/splits/trainval`，地图位于 `/tj-share/nuscenes/nuplan/dataset/maps`。官方 `nuplan_train.json` 中的 13,180 个日志均已核对存在；这是日志数，不是场景或 NPZ 样本数。训练入口需要官方预处理得到的 NPZ 目录和文件名 JSON，不能直接读取原始 DB。

用户已确认先全量预处理再训练。脚本默认 `PREPARE_DATA=1`，在快照内将官方示例的 `total_scenarios=10` 改为 `None`，保留其余官方场景筛选与 shuffle 行为。NPZ 写到 `$RUN_DIR/data/npz`，列表写到 `$RUN_DIR/source/diffusion_planner_training.json`，之后启动 4 进程训练。默认全局 batch 为 2048（每 GPU 512）、500 epochs、学习率 `5e-4`、训练 seed 3407；这些值可在脚本顶部修改。官方预处理没有固定随机种子，生成列表的实际顺序以保存的 JSON 内容为准。日志为 `$RUN_DIR/launch.log`，模型及加载明细由官方入口写入 `$RUN_DIR/training_log/$EXP_ID/<timestamp>/`。

新运行的特征提取使用 `PREPROCESS_WORKERS=4` 个独立进程，设为 `1` 则走官方串行循环；`NUM_WORKERS` 仍只控制训练 DataLoader。并行计算沿用同一单场景函数，待处理队列最多为进程数的两倍，主进程按输入场景顺序写 NPZ，保持重名输出的覆盖顺序。每个 worker 独立重建 scenario，不继承父进程完整场景列表；完整列表仍由原官方入口构建。修改只对新建的源码快照生效，运行中的任务不会热切换。

GPU 自定义任务的命令为：

```bash
bash /tj-share/yue.liang/cross-diffusion/scripts/train_hdp_nuplan.sh
```

已有完整缓存时，设置 `PREPARE_DATA=0`、`TRAIN_SET` 和 `TRAIN_SET_LIST` 为该缓存及列表的绝对路径，直接复用；不要重新生成。每次训练仍使用新的日期运行目录。脚本保留实际命令、源码快照、输入路径和依赖版本，不执行文件摘要校验。

用户已确认使用新的 `SOURCE_ROOT` 下的 DP 权重。其 SHA256 为 `7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45`；args SHA256 为 `7e62b89a50953f133d55484777e54490f7f24e58feec1efcf696bcc7b91bdf10`，与原实验 args 一致。历史记录没有原 checkpoint 的哈希，不能据此声明两个权重文件完全相同。

此前端口 `56137` 的 SSH 会话未分配可见 GPU；该官方 HDP 流程的实际训练需在 GPU 自定义任务中执行。官方日志模块在离线模式下也需要 `wandb`，该流程已获准在固定环境补装 `wandb==0.25.0` 及缺失依赖。脚本不安装环境或自动申请 GPU。

## 已有输入示例

下列 cache、验证 manifest 和测试 manifest 是已有输入，示例只读引用它们。测试 manifest 的历史位置及其实际记录见 [1_DP 全量微调上限参考](experiments/1_DP全量微调上限参考.md)。新原始数据根 `$DATA_ROOT` 与包含这些已有 cache/manifest 的 `$INPUT_ROOT` 是不同用途，不应混用。manifest 内引用的地图文件也必须可读。

## CLI 参数

参数名与当前脚本 argparse 一致；训练、评估不会构建 cache、split 或 manifest。

| 入口 | 参数 | 输入/输出 |
|---|---|---|
| `scripts/train.py` | `--train-cache`, `--val-cache` | 训练和验证 cache 文件 |
| `scripts/train.py` | `--val-navigation-manifest` | 导航验证 JSONL manifest |
| `scripts/train.py` | `--args`, `--checkpoint` | source args JSON、source checkpoint |
| `scripts/train.py` | `--planner` | `dp`（默认）或 `hdp`；HDP 使用 DP source args 和 checkpoint 初始化 |
| `scripts/train.py` | `--output` | 训练输出目录 |
| `scripts/evaluate.py` | `--method`, `--checkpoint`, `--args` | 方法名、导航 checkpoint、args JSON |
| `scripts/evaluate.py` | `--test-manifest` | 测试 JSONL manifest |
| `scripts/evaluate.py` | `--output` | 评估输出目录 |
| `datasets/pair/run_pair_mining.py` | `--output-dir` | pair 构建输出目录 |

以下示例从项目根目录执行，复用已存在输入，并把新产物归入一个新 run。示例的参数仅展示路径组织，不规定未来实验的超参数或数据划分。

原命令不传 `--planner` 时保持 DP 行为。HDP 训练使用相同的 cache、manifest、source args 和 source checkpoint，在训练命令中加 `--planner hdp`；为本次训练选择一个新的 `$RUN_DIR/train/$HDP_RUN_ID` 输出目录（不要复用已有目录）。训练会在该目录写入 `model_args.json`、`initialization.json` 和带嵌入配置的 checkpoint。评估时 `--args` 必须指向同一输出目录的 `model_args.json`，checkpoint 配置不匹配会报错。DP 历史 checkpoint 没有嵌入配置，继续使用原 DP `checkpoints/args.json`。

```bash
PY=/root/miniconda3/envs/diffusion-planner/bin/python3.9
DATA_ROOT=/tj-share/tartanground/ModularNeighborhood
INPUT_ROOT=/tj-share/cross_diffusion_workdir
SOURCE_ROOT=/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion
RUNS_ROOT=/root/cross_workdir
EXP_ID=20261009_anymal_seed11_run01
RUN_DIR="$RUNS_ROOT/$EXP_ID"

set -e
test ! -e "$RUN_DIR"
mkdir -p "$RUN_DIR/train" "$RUN_DIR/eval"

"$PY" -m scripts.train \
  --train-cache "$INPUT_ROOT/cache/target_train_features_d029_extended.pt" \
  --val-cache "$INPUT_ROOT/cache/target_val_features.pt" \
  --val-navigation-manifest "$INPUT_ROOT/data/navigation/val.jsonl" \
  --args "$SOURCE_ROOT/checkpoints/args.json" \
  --checkpoint "$SOURCE_ROOT/checkpoints/model.pth" \
  --output "$RUN_DIR/train/pretrain_finetune_100pct_seed11" \
  --budget 100 --batch-size 64 --seed 11 --max-epochs 100 --min-epochs 30 \
  --navigation-every-epochs 5 --scheduler-every-epochs 10 \
  --early-stop-patience 8 --inference-seeds 11 23 47 --amp

"$PY" -m scripts.evaluate \
  --method pretrain_finetune \
  --checkpoint "$RUN_DIR/train/pretrain_finetune_100pct_seed11/navigation_best.pt" \
  --args "$RUN_DIR/train/pretrain_finetune_100pct_seed11/model_args.json" \
  --test-manifest "$INPUT_ROOT/archive/experiment1/inputs/navigation_test.jsonl" \
  --output "$RUN_DIR/eval/pretrain_finetune_100pct_seed11" \
  --inference-seed 10000
```

HDP 命令形式如下。先为本次运行设置新的 `EXP_ID`/`RUN_DIR`，再将 `$HDP_RUN_ID` 设为本次实验记录采用的新目录名；命令会在 `HDP_RUN_ID` 未设置时停止：

```bash
: "${HDP_RUN_ID:?set a new HDP_RUN_ID}"

"$PY" -m scripts.train \
  --train-cache "$INPUT_ROOT/cache/target_train_features_d029_extended.pt" \
  --val-cache "$INPUT_ROOT/cache/target_val_features.pt" \
  --val-navigation-manifest "$INPUT_ROOT/data/navigation/val.jsonl" \
  --args "$SOURCE_ROOT/checkpoints/args.json" \
  --checkpoint "$SOURCE_ROOT/checkpoints/model.pth" \
  --planner hdp \
  --output "$RUN_DIR/train/$HDP_RUN_ID" \
  --budget 100 --batch-size 64 --seed 11 --max-epochs 100 --min-epochs 30 \
  --navigation-every-epochs 5 --scheduler-every-epochs 10 \
  --early-stop-patience 8 --inference-seeds 11 23 47 --amp

"$PY" -m scripts.evaluate \
  --method pretrain_finetune \
  --checkpoint "$RUN_DIR/train/$HDP_RUN_ID/navigation_best.pt" \
  --args "$RUN_DIR/train/$HDP_RUN_ID/model_args.json" \
  --test-manifest "$INPUT_ROOT/archive/experiment1/inputs/navigation_test.jsonl" \
  --output "$RUN_DIR/eval/$HDP_RUN_ID" \
  --inference-seed 10000
```

两个入口以 `exist_ok=False` 创建 `--output` 路径，需保证对应路径不存在；上述示例仅检查 `RUN_DIR`。实际运行的参数、输入核验、结果及状态记录在对应的 `docs/experiments/<experiment>.md`。
