# nuPlan test 上的 DP 与原型 flow 轻量闭环

## 目的与协议

检查迁移前 DP 和 nuPlan 原型 flow 在源域场景上的表现。用户确认先跑 8 个不同 test 日志的场景，seed 11，每秒重规划一次，perfect tracking 控制器，非反应式交通回放；距离片段最后一帧专家自车中心不超过 2 米算成功。报告成功率、几何碰撞率和目标进度。

复用 `scripts.evaluate_nuplan_fast` 和 `evaluation.nuplan_navigation`。模拟自车执行预测轨迹，每次重规划按实际模拟历史、原始地图、交通灯和日志回放车辆重新提取输入。该协议的碰撞判断覆盖记录中的 tracked objects，评分范围不包含道路违规、碰撞责任或官方 nuPlan 总分。每个场景推进至其可用帧末尾，提前到达或碰撞则结束。

## 数据与模型

- 冻结 test NPZ 位于 `/tj-share/nuscenes/nuplan/NPZ/test`。日志与 token 由 `/tj-share/yue.liang/cross-diffusion/runs/20261202_044129_nuplan_npz_logsplit_seed11/mapping.sqlite` 只读查询。
- 对排序后的 test 日志列表以 Python `random.Random(11)` 抽 8 个不同日志，再从各日志按 name 排序的 test 样本中用同一 RNG 抽 1 个，核对对应 NPZ 的 token 和 map。结果保存为本次 `scenarios.jsonl`。
- 原始 DB 根目录为 `/tj-share/nuscenes/nuplan/dataset/nuplan-v1.1/splits/trainval`，地图为 `/tj-share/nuscenes/nuplan/dataset/maps`。两模型共用完全相同的场景顺序和协议。
- DP 加载 `/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/model.pth` 的 `ema_state_dict` 及配套 args。
- 原型 flow 加载 `/tj-share/ziyi.yang/cross_diff_runs/20261204_022524_exp4/four_gpu/source_training/navigation_best.pt` 的 `model` 及配套 args，为 epoch 45，使用 prior 路由和模型正常前向选出的首条轨迹。
- flow 的源域训练数据来自 nuPlan，但该 checkpoint 的选模指标来自 Tartan 验证 SPL。本次 test 结果只评价既定权重。

## 实现与运行

`evaluation/nuplan_planner.py` 扩展为按模型配置实例化 DP 或 PrototypeFlow，接受 flow 的 ego-only 输出。两者复用相同的官方 observation adapter、normalizer 调用和局部到全局轨迹变换。

运行目录为 `/tj-share/yue.liang/cross-diffusion/runs/20261208_131127_nuplan_dp_flow_fast8`，服务器 56163，固定 diffusion-planner Python 3.9。源码使用实验 5 的快照，加本次 nuPlan adapter 修改，保存在 `source/`。基准 commit 为 `1af1f64`，实际环境、CPU 检查及部署记录保存在运行目录中。

CPU 接口和轻量闭环测试共 11 项通过。场景预检确认固定子集覆盖 4 张地图、每图 2 个场景，每个场景 150 帧，间隔 0.1 秒。

默认构建器会因缺少 mission goal 排除其中 5 个 token。本协议以片段最后一帧专家位置为目标，模型使用地图和路线，因此将 `remove_invalid_goals=False`，使原先固定的 8 个场景全部构建。诊断证据保存在 `preflight/builder_diagnostic.json` 及 `preflight/diagnostic_include_invalid_goals.json`。

实际并行入口为本次 `run.sh`，DP 与 flow 各设 PyTorch 分配器上限 10%，与实验 4、5 共用 L20，耗时只作运行记录。最终结果需确认两模型完整覆盖同一批 8 个场景，再比较逐场景和平均指标。8 场景用于快速检查，结果存在较大的抽样不确定性。

## 结果

2026-12-08 13:25 北京时间核实两模型退出码均为 0，各完成 8/8 场景。

| 模型 | 成功 | 碰撞 | 平均目标进度 |
|---|---:|---:|---:|
| 官方 DP EMA | 4/8（50%） | 1/8（12.5%） | 0.685258 |
| nuPlan 原型 flow epoch 45 | 1/8（12.5%） | 7/8（87.5%） | 0.300445 |

证据为本 run 的 `dp/summary.json`、`flow/summary.json` 及各自 `per_task.jsonl`。该小样本中 flow 碰撞更多、成功率更低，说明源域闭环表现需要进一步核查。该结论仅覆盖本次固定场景和已定义的轻量协议。

逐场景核验见 `comparison.json`。token `26c573cb996d5170` 的初始目标距离约 0.0001 米，两组都在第 0 帧、零次规划时判为成功；上表包含此场景。其余 7 个需要驾驶的场景中，DP 成功 3 个、碰撞 1 个、超时 3 个，flow 全部发生碰撞。
