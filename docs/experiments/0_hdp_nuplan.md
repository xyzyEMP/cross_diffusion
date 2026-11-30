# 0_HDP 在 nuPlan 上训练

## 状态

2026-11-30：已在新服务器后台启动，当前处于官方 nuPlan 全量预处理阶段，训练尚未开始，尚无本次 checkpoint。实际进程与启动日志已核验；不能将任务启动或数据读取视为训练完成。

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

原始 DB、地图和 DP 权重只读使用。预处理使用官方场景筛选，将示例的 `total_scenarios=10` 改为 `None`，其余筛选与 shuffle 行为不变。实际 NPZ 数量、样本列表与哈希须在预处理完成后补记。

## 执行协议

- 模型：官方 HDP-nuplan 的 `x_start` 预测与 `x_start` 监督；hybrid loss 权重 `0.01`，官方 normalization。
- 初始化：优先选 DP `ema_state_dict`；仅复制同名、同 shape 参数，其余按官方 HDP 默认初始化。加载明细保存为 `dp_initialization.json`。
- 训练：全局 batch `2048`，双卡每卡 `1024`；`500` epochs，学习率 `5e-4`，seed `3407`，每进程 `4` 个 data workers，EMA 开启。
- 不恢复 DP 的 optimizer/scheduler，不擅自改变 batch、数据范围、损失或采样协议。
- 预处理未固定随机种子，实际样本顺序以生成的 JSON 与哈希为准。
- checkpoint：沿用官方每 20 epochs 保存并更新 `latest.pth` 的机制；取得文件后记录实际 epoch、路径及校验值。
- AMP：官方 `train_epoch.py` 未使用 autocast 或 GradScaler，本次沿用其 FP32 训练流程。

## 实际执行与结果

- 实际 run ID：`20261130_102013_hdp_nuplan_dp_init_gpu2`。
- 运行目录：`/tj-share/yue.liang/cross-diffusion/runs/20261130_102013_hdp_nuplan_dp_init_gpu2`。
- 后台 wrapper PID：`829`；初始预处理 Python PID：`1122`。使用 nohup 启动，SSH 断开不终止任务。
- 环境：已按用户授权原样迁移 `diffusion-planner` 环境及 `/root/nuplan-devkit`、`/root/Diffusion-Planner`。257 个 pip 包逐项比对，缺失、增加、版本变化均为 0；未重装或升级包。Python `3.9.25`、torch `2.0.0+cu118`、timm `1.0.10`、mmengine `0.10.7`、nuplan-devkit `1.2.2`、wandb `0.25.0` 导入通过；CUDA 可见两张 L20。
- 环境迁移证据：`/tj-share/yue.liang/cross-diffusion/runs/20261130_101256_hdp_env_setup/`。归档 7,101,163,520 bytes，SHA256 `5f94e9e6aad4e287df5266a63ab0ce2e7b2c9708cd556f73b6e37074390c7728`；归档和解包退出码均为 0，`validation.log` 保存核验结果。
- 预处理：已进入 `data_process.py`，初始检查时 worker 正在读取原始数据；尚未生成最终样本列表，不报告已完成或样本总数。
- 训练进度、loss、退出状态：未生成。
- checkpoint 路径、epoch 与 SHA256：未生成。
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
