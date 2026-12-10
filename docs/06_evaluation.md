# 评估与推理

当前 Tartan 闭环统一使用本页“任务与路径”中的动作、终止和计分规则，不保留旧基线评测版本。[`scripts/evaluate.py`](../scripts/evaluate.py) 适配 occupancy 任务数据，加载 `Diffusion_Planner` checkpoint，并写出 `per_segment.csv` 与 `summary.json`。

所有 nuPlan→Tartan 方法的验证、选模和独立测试共同遵循 [09 统一训练、验证与测试协议](09_transfer_protocol.md)。按任务等权验证 SPL 最高选模；测试只评估选定 checkpoint，不用于调参。任务集合、任务聚合、推理设置和失败处理须一致。

5-shot 迁移评估入口 [`scripts/evaluate_transfer.py`](../scripts/evaluate_transfer.py) 读取冻结的 head-tartan 任务 ID、ScenarioNet 入口位姿和原生 0.1 米地图，复用训练时的导航走廊输入。两个入口保留各自的数据和地图适配，使用相同闭环规则。验证要求全部任务完成；测试保存逐任务输入失败及覆盖率。

真值自检入口为 [`scripts/evaluate_ground_truth.py`](../scripts/evaluate_ground_truth.py)。它分别检查固定的 5 个训练支持任务、222 个验证任务和 597 个测试任务，读取原始 ScenarioNet 轨迹从 `current_step` 到 `end_source_frame` 的完整有效折线，严格核对终点等于固定目标。真值回放只替换 `native_rollout` 的预测来源；动作执行、碰撞、STOP、预算和 SPL 均复用模型闭环。碰撞拒绝时真值游标不推进，不吸附、不跳段、不用 A* 替代真值。该诊断允许读取未来真值，正式模型评测不读取；结果独立记录输入失败、覆盖率及各终止原因。

## 开环测试默认协议

用户说“开环”或“开环测试”时，默认按本节计算 **ADE 和 FDE**。测试使用当前讨论的数据域及冻结 test 划分，对指定 checkpoint 分别评估；用户明确指定其他划分或范围时，按该范围记录结果。

每个窗口从真实入口观测调用模型一次，取该模型正式推理接口输出的 ego XY 轨迹。预测与真值采用同一入口坐标系、米制单位及原始未来时间索引逐帧对齐。评估覆盖窗口内全部有效真值帧，沿用数据集的有效 mask。原始模型与微调模型使用相同窗口、mask、时间索引和推理种子。

设窗口有效帧集合为 `V`，逐帧误差为 `e[t] = ||prediction_xy[t] - target_xy[t]||₂`。

| 指标 | 单个窗口的计算方式 |
|---|---|
| ADE | 有效帧误差的均值，即 `mean(e[t] for t in V)` |
| FDE | 最后一个有效帧的误差，即 `e[max(V)]` |

先计算每个窗口的 ADE/FDE，再对窗口等权平均，单位为米。长短窗口均按各自有效帧参与主结果，补零位置由 mask 排除；混合长度的 FDE 标注为“各窗口最后有效点 FDE”。终点由有效时间索引确定。完整 80 帧子集可以另列名义 8 秒结果，并标注子集数量。预测须覆盖全部有效真值时刻，坐标或时间轴无法对齐时先查证并记录阻塞。

Tartan 默认复用 `/tj-share/tartanground/NPZ/test/manifest.json` 及同目录 NPZ，使用现有 `NuPlanPrototypeDataset` 读取入口输入、真值和 mask。当前为 556 个窗口、39,887 个有效帧，名义采样间隔 0.1 秒，有效长度 62–80 帧，其中 248 个窗口含完整 80 帧。推理 seed 使用 `10000 + 原冻结597项测试清单中的窗口索引 × 100`，保留原清单索引。记录请求范围、实际覆盖、有效长度分布和缺失 ID；当前另有 41 项导航任务缺少这份开环数据集的 NPZ。

结果保存逐窗口 ADE/FDE，以及逐点预测、真值、mask 和样本 ID，供独立复算。运行记录包含实际命令、代码位置、模型配置、checkpoint、数据清单、推理种子、设备和精度。已执行的 Flow-Planner 原始权重与 FFT 对照及可复用评估脚本见[开环评估记录](experiments/flow_planner_open_loop.md)。

## nuPlan 测试名称与默认方式

开发阶段的 nuPlan 模型效果测试默认使用“轻量化简单测试”。用户明确指定以下名称时，按对应范围和协议执行。

| 用户使用的名称 | 测试范围 | 评估方式 |
|---|---|---|
| 轻量化简单测试 | 固定使用 2026-12-08 已核验的同一批 8 个场景 | `scripts/evaluate_nuplan_fast.py` 的轻量目标导航闭环 |
| 近似闭环测试 | 冻结的 `/tj-share/nuscenes/nuplan/NPZ/test` 全部样本起点，目前为 195,102 个样本、来自 2,387 个日志 | 与 8 场景测试使用相同的轻量闭环协议，逐样本覆盖全量 test |
| nuPlan 官方测试 | 使用指定的官方场景集，并记录实际范围 | `scripts/evaluate_nuplan.py` 调用 nuPlan 官方闭环流程，沿用已使用的 `closed_loop_nonreactive_agents` 协议及官方指标 |

轻量化简单测试直接复用 `/tj-share/yue.liang/cross-diffusion/runs/20261208_131127_nuplan_dp_flow_fast8/scenarios.jsonl`，每次测试使用相同 8 个 token。其选择记录和已完成结果见 [DP 与 flow 的轻量闭环记录](experiments/nuplan_dp_flow_fast.md)。

轻量化简单测试与近似闭环测试均使用 seed 11、0.1 秒场景间隔、每 10 帧重规划一次、perfect tracking 控制器和原始交通回放。以场景片段最后一帧专家自车中心为目标，距离不超过 2 米算成功，报告成功率、几何碰撞率和目标进度。保留显式清单中的场景，构建时设置 `remove_invalid_goals=False`，目标按上述片段终点定义计算。

全量近似闭环按每个 test NPZ 对应的 token 和原始日志构建场景，使用原始 DB、地图及逐帧交通信息推进。195,102 是样本起点数，2,387 是日志数；同一日志可以对应多个测试起点。实际结果记录请求数、完成数和失败项，以及固定场景清单、模型权重和运行配置。全量近似闭环目前待运行。

## 任务与路径

每条 manifest 记录对应一个独立任务。评估按当前状态和固定 goal 生成 route features；每个 MOVE 调用模型重规划，并沿预测折线最多执行 0.25 m，保留折线拐点、0.25 m 末点及不足 0.1 m 的短段。动作开始时若现有栅格最短路距离小于 0.2 m，评估器自动 STOP，STOP 占用 500 个动作总预算中的一个动作且不调用模型；预算耗尽为 timeout，因此最后一个 MOVE 到达但无剩余 STOP 预算仍记为 timeout。碰撞会阻止整个 MOVE，位置和朝向不变；碰撞累计记录但不立即终止，任务仍可后续成功。取消连续 3 轮位移不足 0.05 m 的提前 stuck 判定。timeout 表示动作预算耗尽，不表示秒数。该闭环没有实机 dt、速度或加速度约束，也不接入 HabitatSim，不能称为标准 PointNav 或实机可执行评测。通用路径和 CLI 参数见[实验与资源](07_experiments.md)；全量微调复现的测试 manifest 和输入核对见[实验记录](experiments/1_DP全量微调上限参考.md)。

每次运行使用新输出目录，实际命令见[实验与资源](07_experiments.md)。

## 指标边界

`evaluation/metrics_navigation.py` 聚合 SR、CR、SPL、goal progress 等任务指标；DP 迁移验证与测试按任务等权汇总。SPL 为 `success * L_ref / max(L_ref, L_exec)`；`L_ref` 仍为现有栅格几何 A* 距离，`L_exec` 为实际执行路径长度，被碰撞阻止的 MOVE 不计执行长度。CR 表示发生过碰撞的 episode 比例，碰撞后仍可到达，因此 CR 与 SR 可以同时为 1。地图无效任务的分母处理和任务结果以评估实现与输出为准。自动 STOP 与曲线轨迹动作是本闭环的适配差异，不是标准 Habitat PointNav 协议；官方参考：[PointNav Habitat 测试配置](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/config/benchmark/nav/pointnav/pointnav_habitat_test.yaml)、[Habitat 配置](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/config/default_structured_configs.py)、[导航任务实现](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/tasks/nav/nav.py)。几何指标用于该固定目标 benchmark，不是现实机器人导航、安全或动力学能力保证。
