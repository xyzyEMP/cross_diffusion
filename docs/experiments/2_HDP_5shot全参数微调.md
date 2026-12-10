# 2_DP 5-shot 全参数微调（FFT / joint）

## 目的与状态

从固定 nuPlan 预训练 Diffusion Planner（DP）初始化，比较只用 5 个 Tartan 机器狗片段的 FFT 与加入已审核车端监督回放的 joint 全参数微调。seed 11 的 FFT、joint 训练已完成；测试均评估了同一批 556/597 个可用任务，另 41 项为输入失败，因此不是完整测试集成绩。目标域仍严格限定为下表 5 个 shot。

## 训练数据

每个 shot 是从固定入口开始、累计行走约 8 米的轨迹片段。5 个片段来自 3 条采集轨迹，实际使用的帧互不重叠。

| 片段 ID | 来源 | 入口帧—终点帧 | 有效未来点 |
|---|---|---|---:|
| `dog_000431` | P2011 | 740—801 | 61 |
| `dog_000433` | P2011 | 1117—1178 | 61 |
| `dog_000446` | P2000 | 657—737 | 80 |
| `dog_000466` | P2006 | 958—1030 | 72 |
| `dog_000467` | P2006 | 1046—1117 | 71 |
| 合计 | 3 条采集轨迹 | 5 条训练记录 | **345** |

数据目录：`/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs`。`single_tasks.jsonl` 记录样本身份，`cache/dog_*.npz` 保存对应轨迹。现有 DP 输入缓存按这 5 个固定前缀和有效未来 mask 构建，位置见下方命令。

这 5 个目标片段来源于已审核的 86 对车—狗配对。FFT 直接使用 5 个目标片段；joint 使用同一组目标片段，并从 86 对关系覆盖的 68 个车端窗口中回放源域数据。两者的目标域预算均为 5-shot。

## 方法与评估

- 初始化：使用 `/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/args.json` 与 `model.pth`。按 DP 既有规则显式选择 `ema_state_dict`，完整严格加载；不做 HDP 部分加载。CPU 核对已将 EMA 的 276 个 tensor 严格加载到 DP，missing/unexpected 均为 0。
- 微调：更新全部 DP 参数，重新建立 optimizer/scheduler。监督损失采用 `engine.training_utils.dp_loss`：在 state normalizer 后，对 ego 未来轨迹做平方误差，按有效未来点归一化；不使用 HDP hybrid 或 increment loss。
- FFT：`L_target`，只使用 5 条目标记录。
- joint：`L_target + L_source`，每次目标更新从该目标的审核关系中均匀抽取 1 个车端窗口。与实验 3 align 使用相同配对序列。
- epoch、学习率、batch、seed、早停和失败任务处理沿用[统一协议](../09_transfer_protocol.md)中原拟定的共同设置。
- 验证与测试：使用冻结的 222 个验证任务按 SPL 选模，再在 597 个测试任务上评估。完整评估规则及已知输入失败见[统一协议](../09_transfer_protocol.md)。

## 执行记录

| 项目 | 状态 |
|---|---|
| DP 初始化 checkpoint 与权重分支 | 已固定为上述 source `model.pth` 的 `ema_state_dict`；CPU 严格加载核对通过 |
| 5-shot 输入与配对缓存 | 已有并只读复用；73 条记录（5 个 dog、68 个 car）、86 对、345 个有效目标监督点 |
| 本次 DP CPU 回归 | 两轮检查覆盖 26 项并通过；具体失败修复、命令和日志见[实验 3](3_方向分布对齐.md#本次-dp-cpu-检查2026-11-30) |
| DP 训练、222 项导航验证 | FFT 完成 100 epoch / 500 updates；joint 在 65 epoch / 325 updates 按 patience 早停；每轮验证 222 × 3 次 rollout |
| 597 项独立测试 | 两组均记录全部 597 项，556 项有效、41 项输入失败；`status=incomplete_inputs`，指标限定为相同可用子集 |

训练与测试命令见[实验 3](3_方向分布对齐.md)。FFT 和 joint 使用 `--method fft`、`--method joint`，分别写入各自输出目录。此前针对 HDP 的 CPU 检查不作为本次 DP 的训练或评估结果。

本次 run 为 `/root/cross_workdir/20261130_dp_5shot_seed11_141245`，服务器端口 `56163`。FFT 使用 GPU 0、joint 使用 GPU 1，启动时间为 2026-11-30 14:25:12 UTC；两组 `run.json` 已核对固定 5 个 support ID、seed 11、FP32、EMA 初始化和 222 个验证任务。缓存共 73 条记录，其中 68 条是车端源域池；FFT 不计算源监督、不读取车端训练样本。实际命令、源码与输入记录见[实验 3 的本次运行记录](3_方向分布对齐.md#本次-gpu-运行2026-11-30)。本轮开发按用户要求仅使用训练 seed 11，FFT/joint 复用已有结果，当前只继续完成 align。

### 训练 seed 11 与 23 的 Tartan 结果

两次运行分别记录如下。SPL 使用 trajectory-macro 口径，即先在每条轨迹内平均，再对轨迹等权平均。

| 训练 seed | 方法 | 最佳 epoch | 最佳验证 SPL | 独立测试 SPL | 验证与测试执行方式 |
|---|---|---:|---:|---:|---|
| 11 | FFT | 80 | 0.617610 | 0.508051 | 每组单卡逐任务执行 |
| 11 | joint | 20 | 0.499420 | 0.277767 | 每组单卡逐任务执行 |
| 23 | FFT | 25 | 0.790502 | 0.463045 | 每组四卡按任务分片后统一聚合 |
| 23 | joint | 25 | 0.329709 | 0.135737 | 每组四卡按任务分片后统一聚合 |

seed 11 产物位于上文的 `20261130_dp_5shot_seed11_141245`。seed 23 产物位于 `/tj-share/yue.liang/cross-diffusion/runs/20261208_025722_dp_5shot_seed23_SpWzqR/`，两组均在 epoch 65 / 325 updates 早停，整体退出码为 0。每组的 `train/<method>/metrics.json` 和 `eval/<method>/summary.json` 保存选模与测试结果，部署和实际命令见下文 seed 23 运行记录。

两次验证推理种子均为 11、23、47，测试推理种子均为 10000。已逐项核对四组测试的有效任务 ID 与推理种子一致，各为 556/597 项，41 项输入失败。seed 23 的分片保留原始任务索引和逐任务随机种子，合并逐任务记录后计算指标。单卡上已用官方 DP EMA 对 4 个真实验证任务比较串行与双进程分片结果，除推理耗时外完全一致；同一训练后 checkpoint 的全量串行/并行对照尚未执行。跨 seed 比较同时涉及训练随机性和评估执行方式变化，全部成绩差异的归因仍待核实。

### 2026-12-08　DP 5-shot FFT 与 joint 第二个训练种子

在 56163 的 GPU 0 串行运行 joint、FFT，两组训练 seed 均为 23。运行目录为 `/root/cross_workdir/20261208_021210_dp_5shot_seed23`，启动命令为在该目录执行 `nohup bash run.sh >launch.log 2>&1 </dev/null &`。复用 `20261130_dp_5shot_seed11_141245` 的实际源码快照（commit `1af1f64` 加当时工作区修改）和 `data/cache.pt`；两组各自从原 DP EMA 权重初始化。配对、划分、FP32、AdamW、100 epoch 上限、验证选模和早停沿用 seed 11。验证推理种子为 11、23、47，独立测试种子为 10000。

命令与输入路径见新 run 的 `run.sh`，环境见 `environment.txt`。北京时间 10:12 已启动 joint，实际 `train/joint/run.json` 确认 seed 23、222 个验证任务；FFT 排在 joint 测试之后。最终结果待核实，分别见 `eval/joint/summary.json` 和 `eval/fft/summary.json`。

北京时间 10:14 按用户要求停止开发机上的上述运行。已核实 launcher 和 joint 进程退出，FFT 未启动。本次开发机记录以终止状态保留。

seed 23 的计算任务启动包位于共享目录 `/tj-share/yue.liang/cross-diffusion/runs/20261208_dp_5shot_seed23_launch`。在分配 8 张 GPU 的单机任务中执行 `bash /tj-share/yue.liang/cross-diffusion/runs/20261208_dp_5shot_seed23_launch/run_dp_5shot_8gpu.sh`。FFT 与 joint 同时运行，每组单卡保持历史训练更新顺序，验证和测试时 4 卡按原始任务索引并行。脚本在同一共享 runs 根下创建新日期目录，并从计算节点的 `/root/cross_workdir` 链接到它；两组测试结果分别写入 `eval/fft` 和 `eval/joint`。镜像需提供固定 diffusion-planner 环境和实验输入挂载。

已在 56163 单卡 L20 上以 `--check` 读取冻结缓存、审核配对与 DP EMA，比较 4 个真实验证任务的串行与双进程分片评估；除推理耗时外，逐任务结果和汇总完全一致。检查日志在启动包的 `check.log`。八卡计算任务待提交。

2026-12-08 北京时间 10:57，八卡计算任务通过正式入口启动，实际输出为 `/tj-share/yue.liang/cross-diffusion/runs/20261208_025722_dp_5shot_seed23_SpWzqR/`。FFT 分配 GPU 0–3，joint 分配 GPU 4–7。两组 `train/<method>/run.json` 均确认训练 seed 23、5 个支持片段和 222 个验证任务。启动核查时正在进行 epoch 0 导航验证，尚无训练后指标。

2026-12-08 北京时间 12:35 核实八卡运行完成，退出码为 0。FFT 与 joint 均在 epoch 65（325 次更新）因 navigation_patience 早停，最佳 checkpoint 均为 epoch 25。验证 trajectory-macro SPL 分别为 0.790502 和 0.329709；独立测试 trajectory-macro SPL 分别为 0.463045 和 0.135737，micro SPL 分别为 0.473451 和 0.138787。两组各评估 556/597 项，摘要为 incomplete_inputs；逐任务核对有效任务 ID 和测试 seed 与历史 seed 11 的两组完全相同。证据位于上述共享运行目录的 train/{fft,joint}/metrics.json、eval/{fft,joint}/{summary,per_task}.json 和 exit_code.txt。

### 2026-12-08　DP 原始权重、joint 与 FFT 的开环评估

按[开环测试默认协议](../06_evaluation.md#开环测试默认协议)，在相同的 556 个 Tartan test NPZ 窗口上逐帧对齐有效真值，分别计算窗口 ADE 与最后有效点 FDE，再对窗口等权平均。五组使用相同样本、mask 和推理种子，CPU FP32 推理。有效长度为 62–80 帧，共 39,887 个有效帧。

| 权重 | 训练 seed | 所选 epoch | ADE（米） | FDE（米） |
|---|---|---:|---:|---:|
| 原始 DP EMA | — | — | 13.850505 | 24.780484 |
| joint | 11 | 20 | 1.841297 | 2.616446 |
| FFT | 11 | 80 | 1.205199 | 2.401716 |
| joint | 23 | 25 | 1.751763 | 2.434568 |
| FFT | 23 | 25 | 1.271346 | 2.616425 |

运行目录为服务器 56163 的 `/root/cross_workdir/20261208_090329_dp_open_loop/`。原始权重读取既有 `SOURCE_ROOT/checkpoints/model.pth` 的 `ema_state_dict`；四个微调权重读取上述 seed 11、23 运行各自 `train/<method>/navigation_best.pt` 的 `model`。具体绝对路径与各自配置保存在 `run.json`。模型及采样使用历史 seed 11 实际源码快照（commit `1af1f64` 加当时未提交修改），补入现有 NPZ loader，实际副本保存在本 run 的 `source/`。命令与环境见 `command.txt`、`pip_freeze.txt`。

五组推理完成，退出码为 0。独立从保存的预测 NPZ 复算 ADE/FDE，与 `summary.json` 的差异均小于 1e-10；五组样本 ID、真值及 mask 均与 Flow-Planner 开环评估的保存数组逐项相等。预测形状均为 `[556,80,2]`，核验记录在 `verification.json`。各组逐窗口指标和预测数组位于 `<组名>_per_sample.json`、`<组名>_predictions.npz`。原 597 项冻结任务中 41 项缺少本开环数据集的 NPZ，覆盖范围按 556 项报告。

### joint 指定 epoch 的 Tartan 测试

指定 epoch 的补测已取消。原训练仅保留 `last.pt` 和验证时保存的 `navigation_best.pt`，未保留逐 epoch checkpoint。

## nuPlan 官方闭环测试（2026-12-01）

用户已确认使用 `Test14-hard` 固定 272 个 token、`closed_loop_nonreactive_agents`（其他车辆回放真实轨迹）和 seed 11。FFT、joint 分别使用上述 `navigation_best.pt` 的 `model` 权重及同目录 `model_args.json`；不重新训练或更换选模规则。nuPlan 官方评分与 Tartan 目标域导航评估分别记录。

本次 run：`/tj-share/yue.liang/cross-diffusion/runs/20261201_dp_nuplan_test14hard_032000`。源码位于 `source/`，复用的官方观测处理代码位于 `upstream/hdp_nuplan/`，代码版本与未提交状态记录在 `source_record.json`。新增 `evaluation/nuplan_planner.py` 和 `configs/planner/diffusion_planner_dp.yaml`，将 DP 的相对坐标预测直接转换为 nuPlan 官方轨迹；使用原 DP normalizer，不累加位移。CPU 检查覆盖坐标/朝向/时间转换、非法输出、单次归一化及历史采样间隔，四项均通过；证据为 `checks/test_nuplan_planner*.log`，最终测试文件为 `checks/test_nuplan_planner_fixed2.py`。

测试数据库只读来自 `/tj-share/nuscenes/nuplan/dataset/nuplan-v1.1/splits/test`。`data/token_db_mapping.json` 已确认 272 个 token 各自唯一匹配，涉及 160 个数据库，清单为 `data/db_files.json`。该原始目录另有 14 个零字节数据库文件，均不含场景，已记录且保留。地图使用 `data/maps/` 中的文件级引用，锁及派生产物只写入本 run；引用记录为 `data/map_reference.json`。

官方场景构建器已完整返回 272 个唯一场景，token 集合与固定清单完全一致，时间间隔过滤未移除场景；证据为 `checks/actual_scenario_manifest.json` 和 `checks/build_test14hard.log`。官方默认入口按场景构造模型，因此新增 `scripts/evaluate_nuplan.py`，通过官方 `run_simulation(cfg, planners=[planner])` 在顺序 worker 中复用一个 DP 实例；每个场景仍由官方 runner 重新初始化。该入口另存于本 run 的 `entry/evaluate_nuplan.py`，启动脚本为 `launch_official_shared.py`。

运行前检查：两组测试共 7 项 CPU 接口检查通过；实际入口的 Hydra 配置组合通过（`checks/fft_hydra_job.yaml`）。FFT 和 joint 使用固定清单首场景 `003445cf99235331` 分别完成一次真实输入推理，normalizer 和 forward 各调用一次；预测均为有限的 `[1, 11, 80, 4]`，官方轨迹均为 81 个状态、8 秒。官方 history buffer 实际含 22 个状态，DataProcessor 提取 21 帧 DP 特征。完整记录为 `checks/preflight_real_planner_input_v2.json`，命令为同名前缀的 `.command.txt`；首轮记录脚本因 NumPy 布尔值序列化失败，保留原日志后修正记录类型并重跑，未改模型或评估逻辑。

本次官方评估已于 2026-12-01 03:53:33 UTC 启动，launcher PID 5041。实际启动为固定 Python 环境执行本 run 的 `launch_official_shared.py`；完整子命令、环境及 checkpoint 分支写入 `launch_record.json`，启动日志为 `launch_official_shared.log`。GPU 1 先运行 FFT，再自动运行 joint，分别写入 `eval/fft` 和 `eval/joint`；GPU 0 保留给 align seed 11。

截至 2026-12-01 05:14:17 UTC：FFT 已运行约 1 小时 20 分，已有 31/272 个场景的 simulation log 和 metric 产物落盘，runner PID 5046 仍在运行；这不是最终 runner 成功计数，尚无最终 `runner_report.parquet`、aggregator parquet 或 `evaluation_audit.json`。joint 尚未启动，等待 FFT 结束后自动接续；未见运行异常。用户已取消的是另行准备的 joint 重训，这两组 nuPlan 评估继续执行。

正式成绩须同时核验 `runner_report.parquet` 的 272 项覆盖、成功状态，以及官方 aggregator 的场景行和 `final_score`；核验脚本为 `checks/verify_official_result.py`，每组结果核验写入对应 `eval/<method>/evaluation_audit.json`。未完成前不填写驾驶评分。

产物位置遵循[实验与资源](../07_experiments.md)。

### 官方指标恢复与 joint 重新评估

原 FFT 于 2026-12-01 14:30 UTC 完成 272/272 个场景仿真，失败数为 0。原自定义输出路径未包含 `closed_loop_nonreactive_agents`，官方聚合器按 challenge 名筛选路径时过滤了全部 metric parquet，因此首次未生成最终评分。`.pickle.temp` 是 devkit 的逐场景指标格式。

恢复 run 为 `/tj-share/yue.liang/cross-diffusion/runs/20261201_dp_nuplan_completion_145509`。FFT 直接复用原有 16 个完整 metric parquet 和 `runner_report.parquet`，在 `eval/fft/closed_loop_nonreactive_agents/` 调用原官方聚合器；权重与指标定义沿用原 `checks/fft_hydra_job.yaml`。实际命令和退出码见新 run 的 `fft_recovery.command.json`、`fft_recovery.status.jsonl`；恢复脚本为 `restore_fft_metrics.py`。聚合及审计退出码均为 0，`evaluation_audit.json` 状态为 `complete`。

| 方法 | 场景成功数 | 官方 final_score（0–1） | 状态 |
|---|---:|---:|---|
| FFT | 272/272 | 0.000000 | 原数值环境异常，待重评 |
| joint | 272/272 | 0.000000 | 原数值环境异常，待重评 |

FFT 的 272 个逐场景评分均为 0；原始及恢复后的 `drivable_area_compliance` 均为 0，场景身份和指标值直接比较一致。该指标是官方评分的乘性项。其他参与评分的汇总项如下，数值来自官方 aggregator 的 `final_score` 行。

2026-12-02 控制器复核确认原环境 NumPy 1.23.4 的 `pinv`/SVD 数值路径异常。无模型、无地图的 5 m/s 恒速直线，在官方 LQR 拟合中得到 −23,643 至 19,822 m/s；同一满秩矩阵用 NumPy `solve` 或 SciPy 求解得到正确解。NumPy SVD 重建残差约 3.48，SciPy 约 `6e-16`。原始两个场景在 0.1 秒时的车辆加速度约为 −238 和 +473 m/s²，与控制器数值失稳一致。诊断代码、命令和结果位于 `/tj-share/yue.liang/cross-diffusion/runs/20261202_dp_nuplan_controller_check_021341/`。上述两组零分不用于模型性能比较，修复数值环境后重新评估。

| 官方指标 | FFT | joint |
|---|---:|---:|
| `drivable_area_compliance` | 0.000000 | 0.000000 |
| `no_ego_at_fault_collisions` | 0.235294 | 0.259191 |
| `ego_is_making_progress` | 0.367647 | 0.386029 |
| `driving_direction_compliance` | 0.588235 | 0.602941 |
| `ego_progress_along_expert_route` | 0.273300 | 0.299624 |
| `time_to_collision_within_bound` | 0.044118 | 0.047794 |
| `speed_limit_compliance` | 0.164861 | 0.159965 |
| `ego_is_comfortable` | 0.000000 | 0.000000 |

原 joint 在 SSH 中断后进程退出，未产生完成报告。新 run 于 2026-12-01 15:02:07 UTC 重新启动完整 joint 评估，launcher PID 2378，使用 GPU 1；固定 272 个 token、160 个数据库、seed 11、原 joint `navigation_best.pt` 和单 worker。源码复制自原运行快照，基准 commit 为 `1af1f64bc8da907996c9dd5eec177ad8131c0d3d`，复用旧 upstream；代码、输入和路径映射记录在 `preparation_record.json`。输出为 `eval/joint/closed_loop_nonreactive_agents/`，地图锁位于新 run。实际启动命令为固定 Python 执行本 run 的 `launch_joint.py`，完整子命令和环境见 `joint_launch_record.json`。

joint 完成后自动执行 `checks/verify_official_result.py`；只有完整审计通过才生成两组汇总 `official_results.json`。阶段记录为 `joint.events.jsonl`、`joint.status.json`，评估日志为 `joint.log`，审计日志为 `joint_audit.log`。

joint 于 2026-12-02 02:25:47 UTC 完成；`joint.status.json` 记录 `runner_returncode=0`、`audit_returncode=0`。FFT 与 joint 的 audit 均为 `complete`，各自 runner report 为 272 个唯一 token 全部成功，官方聚合 `final_num_scenarios=272` 且各有唯一 final score 行。最终结果见 `/tj-share/yue.liang/cross-diffusion/runs/20261201_dp_nuplan_completion_145509/official_results.json`，joint 审计见 `eval/joint/closed_loop_nonreactive_agents/evaluation_audit.json`。

FFT 耗时核查复用原 `runner_report.parquet` 和 `corners_in_drivable_area.parquet`，按场景、planner、log 一对一匹配 272 项。每场景规划调用数为 149（238 项）或 150（34 项），共 40,562 次。按已保存的单次均值与调用数计算，规划器调用（含输入特征构建）约 2.82 小时，占整体 10:36:26 的 26.58%；runner 内其他阶段约 5.21 小时，runner 计时外约 2.58 小时，后者包含结束回调。现有报告无法进一步拆分数据 I/O、仿真和指标处理各自耗时。

### 修复数值内核后的重评（2026-12-02）

原 NumPy 使用 bundled OpenBLAS 0.3.20 的默认 `Cooperlake` 内核。新进程限定 `OPENBLAS_CORETYPE=Haswell` 后，恒速直线拟合误差低于 `4e-13`，SVD 重建残差低于 `6e-16`，独立复跑一致；依赖版本及官方控制器公式均保持原样。原始轨迹的 CPU 单步重放也恢复正常：首步速度约 5.005 m/s、加速度约 −1.234 m/s²；恒速参考两步保持约 5.129 m/s。证据为上述诊断 run 的 `backend_probe.json` 和 `haswell_replay/result.json`。

重评 run 为 `/tj-share/yue.liang/cross-diffusion/runs/20261202_dp_nuplan_blas_fixed_024921`。使用同一组 272 个 token、160 个数据库、seed 11、原 FFT/joint 权重及模型参数，仍为官方非交互闭环。准备命令与环境分别保存在 `commands.prepared.json`、`environments.prepared.json`；两组均设 `OPENBLAS_CORETYPE=Haswell`，OpenBLAS/OMP/MKL 线程数均为 1。FFT 使用 GPU 0，joint 使用 GPU 1，各自顺序处理固定场景清单。

源码以 `20261201_dp_nuplan_completion_145509/source` 为基线，仅更新评估入口。`scripts/evaluate_nuplan.py` 在实例化 planner 前执行官方 LQR 恒速直线数值自检，异常时立即报错；测试快照位于新 run 的 `checks/`。启动入口为固定 Python 执行 `launch_evaluations.py`，输出分别位于 `eval/fft/closed_loop_nonreactive_agents/` 和 `eval/joint/closed_loop_nonreactive_agents/`，结束后逐组核验全部 272 项覆盖及官方评分。

启动前 4 项入口检查通过，原默认数值环境被自检拦截在 planner 实例化之前。两组 Hydra 配置确认相同的 272 个 token 顺序、160 个数据库及 seed 11；指标路径复核按实际 `challenge_name` 通过，见 `checks/hydra_metric_path_check_v2.json`（初次检查误用了字面 `challenge`）。对应日志和命令位于 `checks/cpu_unittest.*`、`checks/default_preflight.*` 和 `checks/*_fixed_hydra_job.yaml`。

重评于 2026-12-02 03:01:14 UTC 启动，launcher PID 12364；FFT/GPU 0 与 joint/GPU 1 并行。该轮已按用户要求取消，未取得完整重评成绩。

2026-12-02 03:12:20 UTC 首场景启动核验通过：两组 token 均为 `003445cf99235331`，各有完整的 16 项指标及 simulation log；`drivable_area_compliance` 和 `ego_is_comfortable` 均为 1。FFT 的纵向加速度范围为 −1.74473 至 0.01517 m/s²，joint 为 −1.80726 至 0.00799 m/s²。两组进程均使用指定 Haswell 内核和独立 GPU，未触发数值自检错误；首场景记录不构成完整评估成绩。

2026-12-02 04:36:48 UTC 清理完成：已确认无相关评估进程，按用户要求删除 `20261201_dp_nuplan_test14hard_032000`、`20261201_dp_nuplan_completion_145509`、`20261202_dp_nuplan_blas_fixed_024921` 三个 run 目录。上述目录内的评估产物已不再保留；训练权重和 `20261202_dp_nuplan_controller_check_021341` 数值诊断目录保留。

### 2026-12-10　FFT / joint 一次预测重训脚本：待运行

入口为 `scripts/run_dp_5shot_one_step_8gpu.sh`，从当前仓库执行，不依赖旧启动包中的源码。此轮仅准备脚本，没有在服务器启动训练或数据集评估。

保持 FFT 的 `L_target`、joint 的 `L_target + L_source` 和原随机时间去噪训练目标；`--sampling-mode direct` 将 epoch 0 验证、训练期间导航选模及最终开闭环测试统一改为一次 `x_start` 预测，无求解器更新或额外末端去噪。这不是从初始噪声一步重建的新增训练损失。新模式保存在模型参数和 checkpoint 中，并显式传给全部并行验证子进程，避免子进程读取原 DP args 后使用旧采样模式。

默认训练 seed 为 23，与已有八卡运行一致，可通过 `SEED` 显式指定其他种子。每组从官方 DP EMA 重新初始化；固定原 5-shot、审核配对、FP32、AdamW 学习率 `1e-4`、最低学习率 `5e-6`、100 epoch 上限、每 5 epoch 验证、最少 30 epoch 和 patience 8。按用户选择，FFT 分配前四张可见 GPU，joint 分配后四张，两组分别通过独立 `torchrun --standalone` 启动四卡 DDP。

每轮共同生成原来的 5 个目标样本及配对序列，分成 4+1 两批，每个有效 rank 处理一条。尾批空 rank 仅同步零梯度，不重复补齐样本；梯度按有效样本均值聚合。每轮由原 5 次 optimizer 更新改为 2 次，100 epoch 上限对应最多 200 次更新；学习率调度和验证频率仍按 epoch。因此这不是与原单卡相同更新轨迹的续跑。配对抽样使用共同 seed，训练噪声使用 `seed + rank`。仅支持从初始化权重新训练，DDP 恢复训练会明确拒绝。

训练期间由已有 DDP rank 分片执行导航验证，不额外创建 GPU 模型进程；所有 rank 汇总相同逐任务记录与指标，只有 rank 0 保存产物。训练退出后，独立闭环测试使用原四卡进程池，同样保留原始任务索引和种子。

两组均先训练，以一步预测的验证 SPL 选择 `navigation_best.pt`，再执行 Tartan 闭环独立测试和 CPU/FP32 开环测试。验证种子为 11、23、47，闭环测试种子为 10000，开环沿用原冻结窗口的逐任务种子规则。输入只读复用共享启动包 `20261208_dp_5shot_seed23_launch/cache.pt`、原验证/测试任务清单及 `/tj-share/tartanground/NPZ/test/manifest.json`；不重建 cache、split 或 manifest，不增加 nuPlan 测试。

脚本在固定共享 runs 根下新建日期目录，保存当前工作树的可执行源码快照、commit/未提交状态、实际命令、环境和日志。结果分别写入 `train/{fft,joint}`、`eval/{fft,joint}`、`open_loop/{fft,joint}`。脚本使用本次源码中的闭环实现；历史闭环代码版本不同的结果不能直接视为只改变步数的消融。

在已同步本次代码、挂载既有输入并分配八卡的计算任务中执行：

```bash
bash scripts/run_dp_5shot_one_step_8gpu.sh
```

准备检查：Bash 语法及 `--help`、修改文件的 `py_compile` 均通过；5 项本地标准库回归检查验证采样模式传递、分片顺序和完整性。另在本机已有 PyTorch 2.8.0 环境、禁用 GPU 后，通过 1 项真实四进程 CPU/Gloo 测试：生产 `DistributedTransferLoss` 的 4+1 两批梯度与参数更新匹配串行有效样本均值基准，尾批三个空 rank 没有重复调用样本损失。该检查使用确定性 toy loss，未运行八卡 NCCL、真实数据或服务器实验；固定生产环境与输入挂载仍需在计算任务启动时核验。

启动包路径为 `/tj-share/yue.liang/cross-diffusion/runs/20261210_dp_5shot_one_step_launch`，其中 `source/` 保存本次发布的完整代码，`launch.sh` 指定实际发布 commit 后调用源码中的八卡脚本。部署不覆盖共享代码根目录或运行中的快照；具体部署状态见包内 `deployment.json`。在分配八卡的计算任务中执行：

```bash
bash /tj-share/yue.liang/cross-diffusion/runs/20261210_dp_5shot_one_step_launch/launch.sh
```

#### 四卡顺序运行更新

因当前仅四张卡空闲，现有 `scripts/run_dp_5shot_one_step_8gpu.sh` 保留文件名，改为只接受四张可见 GPU。同一组四卡先执行 FFT 的训练、闭环测试和开环测试，结束后再执行 joint；每组仍为四卡 DDP，4+1 批次、seed、学习率、选模和一步预测设置不变。两组分别记录日志和退出码，任一失败最终返回非零。

新的独立启动包为 `/tj-share/yue.liang/cross-diffusion/runs/20261210_dp_5shot_one_step_4gpu_launch`，保留之前的八卡启动包。若任务环境仍能看到八张卡，启动前显式设置 `CUDA_VISIBLE_DEVICES` 为实际空闲的四张卡编号。此轮只更新部署，不启动实验。

```bash
bash /tj-share/yue.liang/cross-diffusion/runs/20261210_dp_5shot_one_step_4gpu_launch/launch.sh
```

首次四卡启动 run `20261210_dp_5shot_one_step_6Fmxwb` 在导入阶段退出，FFT/joint 退出码均为 1，尚未进入训练。根因是运行快照漏拷 `configs` Python 包，`datasets/tartanground/features.py` 导入 `configs.dataset.tartanground` 失败。失败 run 与日志保留。

启动脚本及训练源码记录已补入 `configs/**/*.py`，不改训练和评估语义。修正版启动包使用新的 `/tj-share/yue.liang/cross-diffusion/runs/20261210_dp_5shot_one_step_4gpu_launch_v2`；验证应从脚本实际复制出的运行快照执行入口导入，而非只检查完整部署源码。部署检查状态记录于包内 `deployment.json`，不自动重启。

```bash
bash /tj-share/yue.liang/cross-diffusion/runs/20261210_dp_5shot_one_step_4gpu_launch_v2/launch.sh
```
