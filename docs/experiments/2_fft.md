# 2_fft：5-shot 数据定位与配对扩展记录

## 状态与范围

2026-11-30 已完成 GitHub 来源和服务器既有产物的只读核对。经用户澄清，当前目标是固定原有 5 个机器狗轨迹片段，保留原 86 对并增加 nuPlan 配对关系；按原审核标准整理候选，经用户确认后加入。目前未加入新数据、未构建训练 cache、未启动训练或评估。

训练、验证和测试共同遵循[nuPlan→Tartan 统一协议](../09_transfer_protocol.md)，适用于所有迁移方法，不是 FFT 专属规则。本页保留数据定位、审核证据与配对候选；公共模型初始化、数据预算、SPL 选模、训练调度及测试规则只在统一协议中维护。

这里的 shot 按不同目标域轨迹片段计数：原 86 对涉及 5 个不同的机器狗片段和 68 个不同的车窗口，因此这批配对覆盖 5-shot 目标域数据。增加同一机器狗片段的车端配对不会增加目标域 shot 数。5 个实际审核片段在同一来源内没有帧重叠，但来自 3 条采集轨迹（P2000、P2006、P2011），不代表 5 次独立采集或空间独立的样本。FFT 如何将这些固定片段转换为训练样本尚未确定。

来源为 [head-tartan](https://github.com/xyzyEMP/head-tartan/tree/1d1fb4e01a8e737abd93483dc3ac02142c32e744)，分支 `codex/initial-import`，commit `1d1fb4e01a8e737abd93483dc3ac02142c32e744`。筛选说明见该版本的 [docs/CAUSAL.md](https://github.com/xyzyEMP/head-tartan/blob/1d1fb4e01a8e737abd93483dc3ac02142c32e744/docs/CAUSAL.md)。本地定位时 commit 为 `e1a5047f2d15e4abdd2cfd72fe1374925215fe8e`，工作树已有未提交修改；本页不是已执行实验的代码快照记录。

## 已定位的筛选产物

以下均为服务器上的历史输入，只读引用。连接和新产物路径规则遵循[实验与资源](../07_experiments.md)。

| 内容 | 路径 |
|---|---|
| 已审核配对目录 | `/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs` |
| 配对清单 | `/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/pairs.jsonl` |
| 原始人工审核记录 | `/tj-share/ziyi.yang/head_tartan_causal/runs/20261118T073517Z_fragment_review/fragment_reviews.json` |
| 随配对数据保存的审核记录 | `/tj-share/ziyi.yang/head_tartan_causal/data/20261118T073517Z_reviewed_pairs/review.json` |
| 审核图和图索引目录 | `/tj-share/ziyi.yang/head_tartan_causal/runs/20261118T073517Z_fragment_review` |

核验结果：

- `pairs.jsonl` 共 2144 条；`consistency_eligible=true` 的 86 条具有唯一 `record_id`，全部属于 train，其中 C 类 51 对、纯 E 类 35 对。
- 这 86 对涉及的机器人窗口为 `dog_000431`、`dog_000433`、`dog_000446`、`dog_000466`、`dog_000467`。
- 审核文件共 179 条，86 对通过、93 对暂缓。配对清单另外 1965 条未审核；不能将这些记录全部视为满足训练筛选条件的候选。
- 两份审核 JSON 的 SHA-256 均为 `7bd70229aa8dd6def47e3b21d4bdb230d921648f6eaf7471507050238d80ef08`。
- `pairs.jsonl` 的 SHA-256 为 `5b478de33b21212d2488d32443869bcaf5880a6d2c1b02af5491222a5b0a8df2`。

源配置另引用配对来源 `/tj-share/tartanground/pair/nuplan_anymal`、转换数据 `/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset` 和地图 `/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance`。这些是来源配置地址；本次未对原始数据做全量扫描或逐文件校验。

## 原审核标准与候选池

片段长度按 `head_tartan/distance.py` 的 `future_window` 定义：从入口位姿开始累加相邻 XY 点之间的距离，取首次累计达到 8 米的原始采样点，不插值，实际长度可能略超 8 米。这不是距起点的直线距离。采样为 10 Hz；80 个未来点对应 0.1–8.0 秒，入口位姿单独计为时间 0。原 86 对的机器人审核片段为 61–80 个未来点（6.1–8.0 秒），车审核片段为 7–44 个未来点（0.7–4.4 秒）；两端独立截取各自的完整 8 米片段，不要求时长相同。

原标准要求 train 中具有直接人工标注的 C / 纯 E 配对，两端的完整首次达到 8 米片段都位于各自原生 80 点窗口内；结合蓝色轨迹片段和实际地图逐对审核。只有两端均为向前通行、没有不对应的修正、转弯、绕障侧或分支选择时，才启用 bearing 的 cos/sin 因子。因子 mask 为 `[true, true, false]`，progress 不启用。完整窗口的 E 标签不能单独证明当前片段含 embodiment 差异；不使用模型预测、MMD 或测试结果筛选。

| 候选组 | 数量 | 当前证据与结论 |
|---|---:|---|
| 已通过的 C / 纯 E | 51 / 35 | 组成当前 86 对，保持不变 |
| 已审核但暂缓的 C / 纯 E | 30 / 63 | 已记录片段修正、转弯阶段或语义不对应等原因；不能直接补入 |
| 尚未审核的训练 C / 纯 E | 388 | 两端完整 8 米片段未同时落在各自原生 80 点窗口内，不满足原长度门槛 |

审核图索引是上述审核目录内的 `fragment_map_atlas_C.json` 和 `fragment_map_atlas_E.json`，分别对应 81 和 98 个候选、17 和 21 张 PNG 联系表；另有 `fragment_map_atlas_sample.png` 与 `source_semantics_cases.png`。179 条审核记录引用的证据文件均已确认存在；本次未重新进行逐图人工判定。

上表描述整个历史审核池，不能将其中所有候选都归到这 5 个目标片段。只取固定 5 个目标片段时，完整清单共有 231 对不同端点组合，其中 C / 纯 E 候选 132 对（106 个不同车窗口）：86 对通过、3 对在训练组被暂缓、43 对被 split 规则排除（其中 3 对还有缓存不可用的问题）。其余 99 对属于 `Unmatched`、`P`、`E_P` 等类别。原始 `20261117T144252Z_manual_pairs` 与已审核版本保留相同的 2144 个 record ID 及端点身份，没有通过物理删除记录来筛选。

| 固定机器狗片段 | C / 纯 E 候选 | 已通过 | 训练组暂缓 | split 排除 |
|---|---:|---:|---:|---:|
| `dog_000431` | 65 | 45 | 0 | 20 |
| `dog_000433` | 26 | 20 | 0 | 6 |
| `dog_000446` | 16 | 10 | 0 | 6 |
| `dog_000466` | 20 | 9 | 1 | 10 |
| `dog_000467` | 5 | 2 | 2 | 1 |

3 对暂缓关系是 `dog_000466–car_000317`、`dog_000467–car_000317`、`dog_000467–car_000347`，原因为两端在选定片段内进入转弯的阶段不同。43 对 split 排除关系的核查结果如下；这些记录不能直接视为通过审核。源域使用范围按用户设定单独记录，窗口长度和片段语义审核条件保持原样。当前计数限于已有清单，不代表全量 nuPlan 所有可能的配对关系。

进一步核对后，43 对的机器狗端均属于 train，排除来自车端：29 对为源域 test，14 对为源域 val。其中 40 对的源数据和缓存可读，任务记录中的两端 horizon 均在 8 秒以内，没有已有审核决定；可作为新增片段审核候选。另 3 对均在源域 val，2 对报 `start_outside_native_lane`，1 对报 `native_lane_graph_disconnected_or_reverse_goal`，暂不纳入候选。

| 可供新增审核的候选 | 原源域 test | 原源域 val | 合计 |
|---|---:|---:|---:|
| C | 21 | 5 | 26 |
| 纯 E | 8 | 6 | 14 |
| 合计 | 29 | 11 | 40 |

按用户“nuPlan 源域全量可用”的设定，优先审核这 40 对与固定 5 个目标片段的关系。它们尚未通过片段语义审核，不能直接将 86 对改为 126 对。若审核通过并纳入训练，应在新实验中明确源域使用范围已不同于旧 log split，不再将相应源域 val/test 作为未见数据报告；目标域划分和这 5 个片段保持不变。原始清单及 split 文件继续只读保留。

40 对候选的具体端点如下，均为待审核状态，涉及 16 个不同的 nuPlan source log。端点组合在上述固定版本 `pairs.jsonl` 中唯一，可定位对应 `record_id`；表中保留旧源域 split，未改写原清单。

| 固定机器狗片段 | 原标签 | 原车端 split | 待审核车端 ID |
|---|---|---|---|
| `dog_000431` | C | val | `car_000030`、`car_000247` |
| `dog_000431` | C | test | `car_000059`、`car_000068`、`car_000069`、`car_000085`、`car_000132`、`car_000166`、`car_000199`、`car_000418` |
| `dog_000431` | E | val | `car_000257`、`car_000271`、`car_000358` |
| `dog_000431` | E | test | `car_000060`、`car_000071`、`car_000220`、`car_000251`、`car_000263`、`car_000383` |
| `dog_000433` | C | val | `car_000188` |
| `dog_000433` | C | test | `car_000085`、`car_000225`、`car_000321`、`car_000386` |
| `dog_000446` | C | test | `car_000061`、`car_000072`、`car_000085`、`car_000125`、`car_000178`、`car_000392` |
| `dog_000466` | C | val | `car_000271`、`car_000370` |
| `dog_000466` | C | test | `car_000060`、`car_000198`、`car_000264` |
| `dog_000466` | E | val | `car_000145`、`car_000275` |
| `dog_000466` | E | test | `car_000059`、`car_000386` |
| `dog_000467` | E | val | `car_000189` |

## FFT 输入与后续执行边界

本仓库的 `datasets/cached_target_dataset.py` 从缓存按 seed 和百分比 membership 选择行；`scripts/train.py` 的 `--budget 100` 表示 100% 预算，不表示 100 对。现有 pair mining 输出与训练 cache 没有直接转换入口，不能把上述 `pairs.jsonl` 直接交给训练脚本。

head-tartan 的 `PairWindows` 加载器也不能直接视为 5-shot 训练协议：它为未通过一致性审核的配对端点保留普通轨迹监督，并补入未被配对覆盖的有效机器狗训练窗口；86 对只限制配对一致性因子。只有将全部目标域训练监督限制到这 5 个固定片段后，才能将完整实验称为 5-shot。源域训练数据量与有效配对数量应单独报告。

新增数据前需形成明确的候选 ID 和逐对审核决定，经用户确认后保存独立的新清单，保留原 86 对及其 provenance。执行前将统一协议中的拟定配置冻结为实际配置，记录命令和新 run ID；所有新产物遵循通用路径规则，不覆盖历史输入。

本次验证限于既有清单计数、身份唯一性、片段帧范围、训练 split、SHA-256、审核证据文件存在性及加载器行为检查。新增配对清单和 FFT 训练结果均尚不存在。
