# nuPlan→Tartan DP 迁移的统一训练、验证与测试协议

## 适用范围与约束

本页是所有 nuPlan→Tartan 迁移方法共同遵守的协议，包括 FFT、源域回放、配对对齐及后续方法；zero-shot 遵守同一验证/测试规则。它不是 FFT 专属配置。各实验页只记录方法差异、实际配置、命令、产物与结果，不另行定义数据划分、选模或测试规则。

已确认的共同约束是：以固定 nuPlan 预训练 DP 为起点，当前目标域预算为固定 5 个片段，nuPlan 源域全量可用，按目标域验证 SPL 最高选模，ADE 不参与选模或早停。数据身份、配对审核及候选证据见[数据定位记录](experiments/2_HDP_5shot全参数微调.md)。所有方法使用同一版 support、val/test、评价实现与推理设置；新增 shot 预算或变更协议必须先明确修订并记录版本，不能在单个实验中静默改变。

下文标为“拟定”的超参数仍待执行前冻结；冻结后对同一比较组的所有方法统一生效。nuPlan 源域预训练本身不将 Tartan 微调的 epoch 和早停套用到源预训练；已完成的历史实验保留其原协议，不追溯改写。此前 HDP nuPlan 路线已终止且未生成 checkpoint，见[实验 0](experiments/0_hdp_nuplan.md)；本次迁移使用 DP checkpoint。

## 模型初始化与比较对象

源模型来自固定 DP source 文件 `/zeron-vepfs/tjqc/ziyi.yang/cross-diffusion/checkpoints/args.json`、`model.pth`，使用 `ema_state_dict`。在原 DP 模型中严格加载，不能进行 HDP 式部分加载。CPU 核对已将 EMA 的 276 个 tensor 严格加载到 DP，missing/unexpected 均为 0。迁移启动记录 checkpoint 路径、权重分支、模型 args 和 normalizer。各方法从同一份固定权重开始，不根据 Tartan test 选择源 checkpoint。

拟定比较以下设置，目标域监督始终限定为同一组 5 个片段：

| 设置 | 目标域训练 | 源域训练 | 配对约束 | 作用 |
|---|---|---|---|---|
| DP zero-shot | 无 | 仅 nuPlan 预训练权重 | 无 | 测量未经目标域微调的迁移性能 |
| DP FFT-5 | 5 个固定片段，全参数微调 | 微调时不额外回放源域 | 无 | 5-shot 全量微调基线 |
| DP joint-5 | 同一组 5 个片段 | 回放已审核配对的车端 | 无 | 对照额外源域监督本身的收益 |
| DP align-5 | 同一组 5 个片段 | 与 joint-5 相同的车端和采样顺序 | 仅审核通过的因素 | 与 joint-5 比较对齐项的增益 |
| Prototype joint-5（实验 4） | 5 个固定狗端各更新一次，只优化原型中心 `c`；以更新后的中心和源域先验选模 | 每次更新从该狗端的审核配对中取一个车端，按完整有效帧计算 `source_losses` | 86 对审核关系用于采样配对和最终记忆反演 | 检验配对监督与 source replay 更新原型中心的效果 |

nuPlan 源域全量可用，表示源域训练预算不受 5-shot 限制，旧源域 val/test 可以进入本次源域使用范围；不表示每个迁移 epoch 必须遍历全部 nuPlan。本次 DP source checkpoint 的源训练日志和样本清单尚未核验。本页已审核配对只覆盖 68 个车窗口，不能将它们称为全量 nuPlan。迁移回放的实际源域窗口数、日志数、抽样次数和覆盖率另行记录。若扩大回放池，joint-5 与 align-5 必须同步使用相同的源域采样配置。

## 5-shot 的确切数据量

一个 shot 是一个固定入口及其原始 10 Hz 未来轨迹前缀，截止首次累计行走至少 8 米。每个片段只算一次，不按帧数、配对度数或训练重复次数计 shot。

| 目标片段 | 来源轨迹 | 入口帧 | 末帧 | 未来监督点数 | 名义时长 |
|---|---|---:|---:|---:|---:|
| `dog_000431` | P2011 | 740 | 801 | 61 | 6.1 s |
| `dog_000433` | P2011 | 1117 | 1178 | 61 | 6.1 s |
| `dog_000446` | P2000 | 657 | 737 | 80 | 8.0 s |
| `dog_000466` | P2006 | 958 | 1030 | 72 | 7.2 s |
| `dog_000467` | P2006 | 1046 | 1117 | 71 | 7.1 s |
| 合计 | 3 条采集轨迹 | — | — | **345** | **34.5 s** |

345 是未来位姿监督点数；另有 5 个入口位姿，共 350 个入口/未来位姿点。这不是 350 个独立训练样本，也不包含为构造输入所需的历史观测和地图。Tartan 时间为名义 10 Hz，不能解释为已核对的传感器实测时间。两个 P2006 大标注区间有重叠，但以上实际使用的 8 米前缀不重叠。

缓存由 5 条固定训练记录构成，每条包含原入口的输入上下文、未来监督和 `valid_mask`。DP 接口需要 80 个未来位置时，少于 80 的位置仅作为被 mask 的张量占位，不计入监督、对齐或指标；不得延长到片段外取得额外目标域标签，不插值凑满 80 点，不引入移动起点的额外窗口。不得自动加入这 3 条采集轨迹的其他片段、原 17 条 train 轨迹的其他样本，或 `PairWindows` 的额外 singleton/chunk。重复访问这 5 条记录不增加 shot 数。

输入只使用协议允许的入口历史、地图及任务定义中已给定的目标；不得用未来轨迹生成推理时不可获得的路线输入。未来标签只用于训练监督和离线评分。`scripts.prepare_transfer` 按既有确认沿用 head-tartan 的固定目标导航适配：地图走廊转换为 DP lane/route 输入，ego 速度、加速度和转向量，以及邻车、静态对象输入置零；所有方法一致。模型 normalizer 在训练与推理入口应用。

## 训练、验证与测试划分

目标域复用 head-tartan 已冻结的轨迹级划分，不重新切分，不混入实验 1 的 16/3/5 划分、35 个导航验证任务或 63 个测试任务。

| 用途 | 目标域范围 | 数量与使用方式 |
|---|---|---|
| 训练 support | 上表 P2000/P2006/P2011 的 5 个指定前缀 | 5 条训练记录、345 个有效未来监督点；仅这些目标标签参与梯度更新 |
| 验证 | P2013、P2022 | 112 + 110 = **222 个任务**；仅用于选模、早停和固定协议内的验证 |
| 独立测试 | P2007、P2010、P2014、P2016、P2019 | 121 + 121 + 121 + 116 + 118 = **597 个任务**；选定 checkpoint 后测试 |

5 个 support 与 val/test 的实际来源 pose 文件无交集。原 train 划分虽有 17 条轨迹，本协议下的实验并不使用它们的全部目标域训练标签。5-shot 是**目标域训练监督预算**；验证集另有 222 个带标签任务，不能宣称整个模型开发过程只接触了 5 条目标域标注。需在结果中同时披露训练和验证预算。

固定输入位于以下路径：

- 配对审核及 support 来源：`/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs`。`split.json`、`single_tasks.jsonl`、`cache/dog_*.npz`、`pairs.jsonl` 与 `review.json` 保留身份和 provenance。
- 既有 DP support/pair cache：`/root/cross_workdir/20261130_mmd_final_validation_114540/data/cache.pt`，只读复用，包含 73 条记录、86 对关系和 345 个目标监督点。
- val/test manifest：`/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs/val_tasks.jsonl`、`test_tasks.jsonl`。
- ScenarioNet：`/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset`；地图：`/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance`。

训练缓存转换读取固定 support 数据。原生闭环评估读取冻结任务的 `scenario_id`、`current_step` 和 `goal_xy_nwu`，恢复入口位姿并在线生成地图走廊；保留原 `sample_id`。val/test 不进入微调、对齐、normalizer 重估或配对筛选；新增配对的目标端只能是指定 5 个 support。

源域既然允许全量使用，就不再把旧 car val/test 当成本协议下实验的未见源域测试，也不沿用旧 car-train/car-test 的 A/B 泛化结论。目标域 val/test 始终不能进入微调、对齐、normalizer 重估或配对筛选。

## 对齐哪些信息

已审核的 86 对只支持 task-bearing 的两个分量：`[task_bearing_cos, task_bearing_sin]`。mask 固定为 `[true, true, false]`，progress 不对齐。新增 40 对保持待审核状态；逐对审核通过并经用户确认前，不进入 align-5 的配对约束。此处本轮固定使用原 86 对，不在训练中增删。

每端以自己的入口姿态定义任务坐标，以自己的审核 horizon 截取预测前缀，再计算相对于入口前向轴的方向因素。车与机器狗各自首次达到 8 米所需时长不同；不是把两边同一帧编号的 XY 直接相减。保留 nuPlan rear-axle 与 Tartan front-camera 的参考点差异，不擅自转换为相同实体中心。

不根据现有 C/E 标签强制对齐速度、绝对时间、全序列 XY、转弯阶段、全部隐特征或 progress。不能通过截短两边到较小 horizon、插值时间轴或使用未来真值补齐预测来制造一致性。审核依据是原片段及地图语义，不使用模型效果或测试成绩决定新增配对。

DP 目标函数为 `FFT: L_target`、`joint: L_target + L_source`、`align: L_target + L_source + lambda_align * L_bearing`。Prototype joint-5 使用每个狗端一个审核车端，对每个候选原型固定一份车狗共用的扰动，并拟合该配对共用的低维偏移，按 soft 后验加权两端各自按审核 horizon 与有效帧归一化的重建误差，并加权重为 1 的车端完整有效帧 `source_losses`。该方法只优化原型中心 `c`；选定 joint SPL-best 后，使用更新后的模型对全部 86 对重新反演建立部署记忆。DP 监督损失使用 `engine.training_utils.dp_loss`：state normalizer 后的绝对 ego 未来轨迹平方误差，按有效未来点归一化，不使用 HDP hybrid/increment loss。方向 MMD 的采样和参数见[实验 3](experiments/3_方向分布对齐.md)。

## 拟定训练调度与公平比较

以下是供本比较组采用的拟定 5-shot 配置，不是已执行命令，也不是对旧 PLUTO/DP 训练结果的复现声明。

| 项目 | 拟定规则 |
|---|---|
| 微调范围 | 全部 DP 模型参数；不从源训练恢复 optimizer/scheduler |
| optimizer | AdamW，lr `1e-4`，weight decay `1e-4`，梯度范数裁剪 `5` |
| 精度 | FP32；不自动启用 AMP |
| 训练 seed | 本轮开发阶段固定 `11`；按用户要求暂不开展多 seed 重复；验证与测试的推理 seed 保持下文原设置 |
| 目标域 batch | 每次 update 1 个 support；一个 epoch 将 5 个 support 各访问一次，顺序按训练 seed shuffle |
| epoch 定义 | **5 次 optimizer updates / epoch**，按目标 support 定义，不按源域大小或配对条数定义 |
| 源域回放 | joint/align 每次 target update 抽取该目标片段的 1 个已审核车端，两者使用相同配对序列；FFT 无此项 |
| 配对采样 | 先均匀访问 5 个 support，再在该 support 的合格配对中均匀抽取；不让配对较多的片段获得更多目标监督 |
| 最大/最小训练长度 | 最多 `100` epoch（500 updates），达到 `30` epoch 后允许早停；记录实际 updates 和样本访问次数 |
| 学习率调度 | cosine decay，周期 100 epoch，最低 lr `5e-6`；第 1 epoch 使用初始 lr，每个 epoch 的 5 次更新完成后推进一次 scheduler；不按单次 update 推进，不混入旧 DP 的 plateau scheduler |
| 验证频率 | epoch 0 做只读初始评估；训练后每 `5` epoch 验证一次；初始评估不作为微调后的候选 checkpoint |
| 早停 | epoch 30 起累计未改善次数：每次完整验证的 SPL 未严格上升则加 1，上升则清零；连续 `8` 次无改善停止 |
| 保存与选模 | 保存 last 和 target-val-best；验证 SPL 最高者为 best，完全相同时保留更早 epoch；不根据 ADE、test 或对齐 loss 选模 |
| 微调权重评估 | 使用本轮模型权重进行 val/test，不在 model/EMA 之间根据结果切换；源初始化分支在训练前固定 |

每个 epoch 只有 5 次目标域更新，这一预算与旧 PLUTO 每 epoch 遍历约千个 pair item、旧 DP 每 epoch 遍历 2048 行缓存均不同。500 updates 是拟定上限，不表示已经证明收敛。若验证显示预算不足，应先修订并冻结所有比较方法共用的上限，再重新运行；不得通过增加源域 epoch 长度给对齐方法额外目标更新。报告每个方法的实际更新次数与最好 epoch，不能只比较同名 epoch。

`scripts.prepare_transfer` 和 `scripts.train_transfer` 已实现输入适配、固定 support 过滤、配对采样、源回放和可微 DP 方向对齐。运行记录保存 5 个 sample ID、345 个监督点、输入路径、实际代码快照及逐次配对访问记录。

## 如何验证和选择 checkpoint

主指标是**目标域闭环导航验证 SPL，越高越好**。验证使用独立于训练 support 的 P2013/P2022 全部 222 个任务，保留任务 ID、起点、目标和来源轨迹。每个任务执行完整导航 rollout。

每个任务使用固定推理 seeds `11, 23, 47`，每次验证共完成 222 × 3 = 666 次 rollout。先对每个任务的固定 seeds 求均值，再对全部任务等权求均值，以此计算选模用的验证 SPL；同时报告 SR、CR、goal progress 和覆盖率。DP 采样器、步数、normalizer、控制器和地图配置在所有方法、所有 checkpoint 间固定。

SPL 沿用本仓库 `evaluation/metrics_navigation.py`：`success * L_ref / max(L_ref, L_exec)`；`L_exec` 是实际执行 XY 路径长度，碰撞阻止的 MOVE 不计入，`L_ref` 是现有栅格上的几何 A* 参考距离。地图缺失、格式错误或初始参考路径不可达按输入失败处理；原 `input_failure` / `require_complete` 分母机制不变。

每个 MOVE 是一次模型重规划，控制器沿预测折线最多执行 `0.25 m`，保留 `0.25 m` 末点、原折线拐点及不足 `0.1 m` 的短段。动作开始时若现有栅格最短路距离 `<0.2 m`，评估器自动 STOP；STOP 占 500 个动作总预算中的一个动作，不调用模型。预算耗尽即 timeout（动作耗尽，不代表秒数）；若最后一个 MOVE 到达但已无 STOP 预算，任务仍记为 timeout。碰撞阻止整个 MOVE，位置和朝向不变；碰撞累计记录但不立即终止，后续仍可成功。取消连续 3 轮位移 `<0.05 m` 的提前 stuck 判定。CR 是发生过碰撞的 episode 比例，因此碰撞后到达时 SR 与 CR 可以同时为 1。

新迁移入口使用原生 `0.1 m` 地图：标签 `1/2/4` 可通行，`0/3` 阻挡；地图已包含 `0.35 m` 机器人膨胀。坐标沿用 NWU 与地图 NED 的转换。走廊路径沿用 head-tartan 的地形加权 A*；SPL 参考长度另外使用同一 60 米局部规划区域内、单位代价且禁止切角的 A* 几何距离。每次重规划复用相同走廊特征转换，碰撞在原生栅格上沿执行线段检查。闭环没有实机 dt、速度或加速度约束，也不接入 HabitatSim；自动 STOP 与曲线轨迹 MOVE 是协议适配差异，不能称为标准 PointNav 或实机可执行评测。Habitat 参考见[PointNav Habitat 测试配置](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/config/benchmark/nav/pointnav/pointnav_habitat_test.yaml)及[导航任务实现](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/tasks/nav/nav.py)。

验证从任务入口开始，根据 DP 预测和固定控制器更新位姿并重规划，使用执行产生的历史续推。验证数据仅用于评估。未到达等任务失败计入指标，碰撞独立计入 CR；输入失败、程序异常或非有限输出使验证失败并保留错误记录。MMD、diffusion loss 和源域误差用于诊断，checkpoint 选择和早停使用 SPL。

严格提高主 SPL 时替换 best，平局保留更早 checkpoint。early-stop 计数从 epoch 30 开始，比较对象为此前所有完整训练验证中最高的 SPL；epoch 30 计为此阶段的第一个检查点。epoch 0 的 zero-shot 评估单独保存。

`scripts.train_transfer` 已实现 SPL-only 选模、平局保留较早 epoch 和从 epoch 30 开始的 patience 计数。

## 独立测试、失败任务与结果报告

每个训练 seed 使用 target-val-best 进行正式测试；测试推理 seed 固定为 `10000`，各方法使用同一采样器和任务顺序。zero-shot 使用同一 DP source checkpoint。

测试清单保留全部 **597 个任务**。此前评估覆盖 556 个任务，另 41 项输入失败分布于 P2010、P2014、P2019；新动作协议尚未重跑正式评估。逐任务记录中的 `included_in_denominator` 确定指标分母：输入失败保留记录并标记为 `false`，包含碰撞或超时的已执行任务仍标记为 `true` 并计分。摘要保存覆盖率、输入失败状态和任务平均指标。

测试与验证使用同一闭环导航定义，只用执行产生的历史续推，不使用未来真值回填；控制器、碰撞地图、到达阈值和任务终止规则保持一致。主要报告 **SPL**，同时报告 SR、CR、goal progress。先对每个任务的固定推理 seeds 求均值，再对全部任务等权求均值，并保留逐任务记录。测试单 seed 时直接对任务等权平均。新入口的实际导航覆盖率由逐任务评估记录给出。

每次运行记录：源 checkpoint 和权重分支、5 个 support ID/帧范围、训练/验证/测试 manifest 路径与版本、86 对基础审核版本、实际新增审核通过的 pair ID、不同源窗口/log 数、每个 target 的访问次数、训练与推理 seed、精度、实际 epoch/updates、最佳任务等权验证 SPL、测试输入覆盖率、模型失败数与逐任务指标。多 seed 汇总报告均值和标准差，并保留单次记录。

## 执行前尚需完成的事项

- 源 DP checkpoint、`ema_state_dict` 分支和 DP normalizer 已在 CPU 严格加载核对；正式运行保存实际 checkpoint/args 与代码快照。
- 依拟定公共调度运行，方向分布对齐参数采用实验 3 固定设置。
- 固定 support 的 DP 输入转换和 val/test 入口定位已有检查；各次神经网络导航均记录实际覆盖率及输入失败。
- 使用 `scripts.train_transfer` 的 DP strict 权重加载、5-shot 采样和源域回放/对齐入口；实际训练与闭环评估状态见各实验记录。
- 如启用新增 40 对，先完成原标准的片段审核并取得确认，再写入独立的新清单；原 86 对及 split 保持只读。

实现及历史 CPU 检查记录见[实验 3](experiments/3_方向分布对齐.md)。本次 DP GPU 训练、神经网络导航结果与未完成项分别记录在[实验 2](experiments/2_HDP_5shot全参数微调.md)和[实验 3](experiments/3_方向分布对齐.md)，不以进程启动或单任务预检代替完成状态。
