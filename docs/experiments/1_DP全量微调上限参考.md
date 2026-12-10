# 1_DP 全量微调上限参考

## 目的与状态

使用全部目标域训练数据微调 Diffusion Planner（DP），记录充分目标域监督下的参考性能。训练和独立测试于 2026-10-09 完成。

## 数据与方法

| 数据 | 数量 |
|---|---|
| 训练 | 16 个 episode，2048 个样本，100% 预算 |
| 验证 loss | 3 个 episode，384 个样本 |
| 导航验证 | 35 个任务 |
| 独立测试 | 5 个 episode，63 个任务 |

从 nuPlan DP checkpoint 的 EMA 权重初始化，对全部模型参数使用 diffusion loss 微调。训练 seed 为 11，batch size 为 64，AMP 开启；AdamW 学习率 `1e-4`、weight decay `1e-4`、梯度裁剪 5。

最多训练 100 epoch，最少 30 epoch；每 5 epoch 做导航验证，连续 8 次检查未改善后早停。每 10 epoch 按验证 loss 更新 ReduceLROnPlateau：factor 0.5、patience 2、最低学习率 `5e-6`。checkpoint 按导航验证的 SPL、SR、较低 CR、goal progress 顺序选择，同分取较早 epoch。验证推理 seeds 为 11、23、47，测试推理 seed 为 10000。

## 输入与产物

- 训练缓存：`/tj-share/cross_diffusion_workdir/cache/target_train_features_d029_extended.pt`。
- 验证缓存：`/tj-share/cross_diffusion_workdir/cache/target_val_features.pt`。
- 导航验证：`/tj-share/cross_diffusion_workdir/data/navigation/val.jsonl`。
- 测试清单：`/tj-share/cross_diffusion_workdir/archive/experiment1/inputs/navigation_test.jsonl`。
- 当次初始化配置与权重：`/zeron-vepfs/tjqc/cross-diffusion/checkpoints/args.json`、`model.pth`。
- 结果目录：`/root/cross_workdir/20261009_1_全量微调复现`。

结果目录内的 `code/` 保存执行代码快照，`train/pretrain_finetune_100pct_seed11/` 保存 `metrics.json` 和 `navigation_best.pt`，`eval/pretrain_finetune_100pct_seed11/` 保存 `summary.json` 和 `per_segment.csv`。

## 结果

训练在 epoch 85 停止，共 2720 updates；最佳 checkpoint 为 epoch 45、1440 updates。

| episode-macro 指标 | 验证 | 独立测试 |
|---|---:|---:|
| SPL | 0.650646 | 0.623229 |
| SR | 0.705177 | 0.679783 |
| CR | 0.211490 | 0.158766 |
| goal progress | 0.735767 | 0.686076 |

本页记录该次 DP 全量目标域实验。后续迁移实验遵循[统一训练、验证与测试协议](../09_transfer_protocol.md)。
