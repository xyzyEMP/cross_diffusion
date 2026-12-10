# 训练流程

原有目标域训练入口为 [`scripts/train.py`](../scripts/train.py)，读取已有 train/validation cache、导航验证 manifest、source args 与 checkpoint；不会构建 split 或 cache。`--planner dp`（默认值）保留原 DP 训练行为；`--planner hdp` 使用同一 DP checkpoint 做 HDP 目标域初始化训练。

## 协议

DP 训练使用原始 diffusion loss；HDP 使用缓存轨迹的 `valid_mask`，并以 `0.01` hybrid 系数加入 waypoint loss。两者的 scheduler 都依据 validation loss 更新，checkpoint 都依据 navigation validation 选择。

HDP 从 DP source args/checkpoint 初始化：只复制键名、shape 都相同的权重，其余目标模型参数保留官方框架初始化；不 reshape 或映射权重。输出的 `model_args.json` 记录实际模型配置，`initialization.json` 列出 `loaded`、`reinitialized` 和 `unused_source`；checkpoint 也嵌入 `model_args`。评估该 checkpoint 时必须传对应训练输出目录中的 `model_args.json`。HDP 采用官方 commit `f37cb9ffc36986510691155126a1fe7a0ea89c32` 的 `x_start` prediction/supervision 配置；目前不支持 `v`、`noise` 或 `score` 配置。state normalizer 为 mean `[0,0,0,0]`、std `[0.5,0.5,1,1]`，observation normalizer 沿用 DP args 不变。

该迁移是“DP 初始化的 HDP 目标域训练”，不是从 HDP 预训练权重全量微调，也不是完整 nuPlan 实验复现。decoder 对每个 future 时间步生成一个 ego token；推理时累加 XY 增量，并保留现有评估接口的 ego 轴。官方 `detached_integral` 中 `[:, :, :10]` 切片沿 XY 通道轴执行，实际保留完整历史梯度；本实现忠实保留该行为，未作修正。

通用数据和输出路径及 CLI 命令见[实验与资源](07_experiments.md)。实验特有的参数、固定输入核对、历史结果与运行状态记录在[1_全量微调复现记录](experiments/1_DP全量微调上限参考.md)，避免在通用流程页维护特定实验数据。

所有 nuPlan→Tartan 迁移训练共同遵循 [09 统一训练、验证与测试协议](09_transfer_protocol.md)，包括 FFT、源域回放、配对对齐及后续方法。统一使用目标域验证 SPL 选模，ADE 不参与选模或早停；数据预算、划分与拟定调度集中维护在该页。上文描述当前实现，不表示统一协议已全部接入；各实验不得通过独立配置静默改变公共规则。

## 训练与 pair 输入的关系

[`scripts/train_transfer.py`](../scripts/train_transfer.py) 实现固定 5-shot 的 `fft`、`joint`、`align` 三组训练，严格加载 HDP 预训练权重，按验证 SPL 选模。`align` 使用完整 diffusion 采样的方向分布 MMD；配对来自既有审核清单。输入转换入口为 [`scripts/prepare_transfer.py`](../scripts/prepare_transfer.py)，三组使用同一导航走廊适配。运行方式见[实验 3](experiments/3_HDP_5shot方向分布对齐.md)。

`datasets.pair` 仍是独立的候选 pose 窗口工具，生成方式见 [03 数据流程](03_data_pipeline.md#独立-pair-mining)。

训练共享函数位于 [`engine/training_utils.py`](../engine/training_utils.py)，范围限于 checkpoint load/publish、diffusion loss 和 validation。模型结构见 [04 模型](04_model.md)，评估方式见 [06 评估](06_evaluation.md)。
