# 0_HDP 在 nuPlan 上训练

## 状态

2026-11-30：本路线已按用户要求终止。官方 `HDP-nuplan` 使用结构化状态和地图输入，不符合用户要求的图像与点云输入目标。转换进程组 `826`（含 Python `1122`）已退出，训练未开始，没有本次 checkpoint。以下执行与验证内容保留为停止前的历史记录，不代表任务仍在运行。

已按用户授权删除本次生成的 469 个 NPZ（正式转换 445 个、验证 24 个，共 73,518,909 bytes），四个产物目录均核验为零个 NPZ。原始数据、初始化权重、源码及日志保留。删除清单与结果位于共享代码目录下 `runs/20261130_124403_hdp_npz_cleanup/{deletion_manifest,result}.json`；历史验证记录引用的 NPZ 已删除。

2026-11-30 11:13:54 UTC 核查：官方预处理日志报告共 **54,790,846 个 scenario**，tqdm 进度为 **55/54,790,846**，单项通常约 9–16 秒。该数字是场景处理进度，不是已核验的 NPZ 样本数；最终样本清单尚未生成。进程存活，无退出码，日志尾未见异常，两张 GPU 均为 0% 利用率、0 MiB，尚无 checkpoint。用户随后明确要求任务继续运行，并检查能否使用更多 CPU 加速；不停止任务、不缩小全量范围、不修改正在运行的源码快照或输入。

## 目标与执行位置

- 目标：按官方训练日志清单全量预处理 nuPlan，以已有 Diffusion Planner 兼容权重初始化 HDP，训练并取得实际 checkpoint。
- 服务器：`ssh -p 56163 root@220.196.169.30`。
- GPU：两张 NVIDIA L20，各 46,068 MiB；启动前检查时均空闲。运行使用 `GPU_IDS=0,1`。
- 代码：`/tj-share/yue.liang/cross-diffusion`。
- 入口：`scripts/train_hdp_nuplan.sh`。官方源码位于 `third_party/Hyper-Diffusion-Planner/HDP-nuplan`。
- 官方 commit：`f37cb9ffc36986510691155126a1fe7a0ea89c32`。
- 本地基准 commit：`e1a5047f2d15e4abdd2cfd72fe1374925215fe8e`；工作树包含未提交的 HDP 接入与训练脚本修改。运行将保存实际启动脚本、源码快照与补丁，不能仅用基准 commit 代表运行代码。
- 产物根目录：`/tj-share/yue.liang/cross-diffusion/runs`；实际启动时使用新的日期 run ID，并在下文记录实际路径。

本次服务器端口与双卡配置由用户明确指定；通用路径规则见 [07_experiments.md](../07_experiments.md)。

## 输入

| 输入 | 路径或状态 |
|---|---|
| 原始训练 DB | `/tj-share/nuscenes/nuplan/dataset/nuplan-v1.1/splits/trainval` |
| 地图 | `/tj-share/nuscenes/nuplan/dataset/maps` |
| 官方训练日志清单 | 官方源码中的 `nuplan_train.json`，13,180 个日志；不是训练样本数 |
| DP 初始化权重 | `/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/model.pth` |
| DP 权重 SHA256 | `7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45` |
| 可复用预处理缓存 | 启动准备检查未发现完整缓存及对应样本列表；尚未生成本次缓存 |

原始 DB、地图和 DP 权重只读使用。预处理使用官方场景筛选，将示例的 `total_scenarios=10` 改为 `None`，其余筛选与 shuffle 行为不变。实际 NPZ 数量与样本列表须在预处理完成后补记。

## 执行协议

- 模型：官方 HDP-nuplan 的 `x_start` 预测与 `x_start` 监督；hybrid loss 权重 `0.01`，官方 normalization。
- 初始化：优先选 DP `ema_state_dict`；仅复制同名、同 shape 参数，其余按官方 HDP 默认初始化。加载明细保存为 `dp_initialization.json`。
- 训练：全局 batch `2048`，双卡每卡 `1024`；`500` epochs，学习率 `5e-4`，seed `3407`，每进程 `4` 个 data workers，EMA 开启。
- 不恢复 DP 的 optimizer/scheduler，不擅自改变 batch、数据范围、损失或采样协议。
- 预处理未固定随机种子，实际样本顺序以生成的 JSON 内容为准。
- checkpoint：沿用官方每 20 epochs 保存并更新 `latest.pth` 的机制；取得文件后记录实际 epoch、路径和可加载性检查。
- AMP：官方 `train_epoch.py` 未使用 autocast 或 GradScaler，本次沿用其 FP32 训练流程。

## 实际执行与结果

- 实际 run ID：`20261130_102013_hdp_nuplan_dp_init_gpu2`。
- 运行目录：`/tj-share/yue.liang/cross-diffusion/runs/20261130_102013_hdp_nuplan_dp_init_gpu2`。
- 后台 wrapper PID：`829`；初始预处理 Python PID：`1122`。使用 nohup 启动，SSH 断开不终止任务。
- 环境：已按用户授权原样迁移 `diffusion-planner` 环境及 `/root/nuplan-devkit`、`/root/Diffusion-Planner`。257 个 pip 包逐项比对，缺失、增加、版本变化均为 0；未重装或升级包。Python `3.9.25`、torch `2.0.0+cu118`、timm `1.0.10`、mmengine `0.10.7`、nuplan-devkit `1.2.2`、wandb `0.25.0` 导入通过；CUDA 可见两张 L20。
- 环境迁移证据：`/tj-share/yue.liang/cross-diffusion/runs/20261130_101256_hdp_env_setup/`。归档 7,101,163,520 bytes，SHA256 `5f94e9e6aad4e287df5266a63ab0ce2e7b2c9708cd556f73b6e37074390c7728`；归档和解包退出码均为 0，`validation.log` 保存核验结果。
- 预处理：已进入 `data_process.py`，初始检查时 worker 正在读取原始数据；尚未生成最终样本列表，不报告已完成或样本总数。
- 训练进度、loss、退出状态：未生成。
- checkpoint 路径与 epoch：未生成。
- nuPlan 闭环评估：未执行，本记录不将训练 loss 作为闭环规划结果。

实际启动命令：

```bash
GPU_IDS=0,1 BATCH_SIZE=2048 TRAIN_EPOCHS=500 LEARNING_RATE=5e-4 \
SEED=3407 NUM_WORKERS=4 PREPARE_DATA=1 \
RUNS_ROOT=/tj-share/yue.liang/cross-diffusion/runs \
EXP_ID=20261130_102013_hdp_nuplan_dp_init_gpu2 \
bash /tj-share/yue.liang/cross-diffusion/scripts/train_hdp_nuplan.sh
```

运行目录内的 `launch.log` 为主日志，`submission.txt` 记录提交信息，`exit_code.txt` 将在任务退出后写入；当前尚无退出码。早期启动日志保留在 `/tmp/hdp_20261130_102013_hdp_nuplan_dp_init_gpu2.submit.log`。实际命令、输入哈希、环境快照和源码均由脚本保存在本次运行目录中。

## 并行预处理验证（2026-11-30）

新脚本默认 `PREPROCESS_WORKERS=4`，使用独立 CPU 进程计算、主进程按输入顺序写入；`1` 保留串行入口。场景筛选和单场景特征计算不变，不修改当前运行的源码快照。

验证选取官方清单首个日志 `2021.05.12.19.36.12_veh-35_00005_00204` 的 8 个场景，`shuffle=False`，串并行场景身份及顺序相同。串行、2、4 进程分别耗时 **51.916 / 24.050 / 24.759 秒**；两种并行各生成 8 个 NPZ，104 个数组的键、dtype、shape、值及目录列举顺序均与串行完全一致。样本小且缓存冷热未控制，不能外推全量加速比；4 进程在此次验证中未比 2 进程更快。服务器环境的 4 项调度单元检查通过。

证据：`runs/20261130_hdp_parallel_check_retry/validation_report.json`、`scenario_manifest.json`、`validation.log`，均位于共享代码根目录下；串行产物复用 `runs/20261130_hdp_parallel_check/serial`。首轮验证脚本缺少 spawn 主入口保护，失败证据保留，修正后验证通过。并行全量任务待启动；当前串行任务继续运行，尚无训练 checkpoint。

服务器共享盘拒绝原子覆盖现有启动脚本，因此本地 `scripts/train_hdp_nuplan.sh` 的并行版本发布为服务器 `scripts/train_hdp_nuplan_parallel.sh`，原入口保留。部署记录为 `runs/20261130_115921_hdp_parallel_deploy/deployment.json`；已核对安装内容与暂存文件一致，原 Bash 打开的脚本内容未变。双卡新任务命令如下，尚未执行全量切换：

```bash
GPU_IDS=0,1 PREPROCESS_WORKERS=4 bash /tj-share/yue.liang/cross-diffusion/scripts/train_hdp_nuplan_parallel.sh
```
