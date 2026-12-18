# nuPlan → TartanGround 5-shot 对比协议

与 10 系列比较时，统一目标域数据、选模和测试。模型、损失、优化器、是否使用车端数据及训练方式自选。

## 01 服务器

| 用途 | 路径 |
|---|---|
| ANYmal 5-shot | `/tj-share/tartanground/NPZ/5shot/`，按 `manifest.json` 读取，片段范围见 `support.jsonl` |
| nuPlan 预训练（可选） | `/tj-share/nuscenes/nuplan/NPZ/train/` |
| 车狗配对（可选） | 5-shot 目录的 `pairs.jsonl` 和 `/tj-share/yue.liang/cross-diffusion/runs/20261209_exp42_exp43_8gpu_resume/inputs/cache.pt` |
| 闭环验证 / 测试 | `/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs/` 下的 `val_tasks.jsonl` 和 `test_tasks.jsonl` |
| 入口开环测试 | `/tj-share/tartanground/NPZ/test/manifest.json` |

## 训练和选模

- 只用上述 5 段目标域示范，名义 10 Hz，共 345 个有效未来点。可重复训练、在段内闭环重规划。用 mask 选取有效未来 XY，不能另切起点、加入其他示范或用验证 / 测试数据训练。
- 推理时根据当前位姿、固定目标和地图生成完整走廊，沿走廊前 8 米（不足取全程）等距取 4 个引导点。10 系列使用走廊和这 4 点，未来真值只用于监督和评分。
- 10 系列从官方 DP EMA 初始化，86 对来自 68 个车端窗口和上述 5 段示范。训练 seed 11，每 5 轮验证一次。用全部 222 项闭环验证的平均 SPL 选最高分，同分取早。锁定同一份权重做两项测试。

## 接入和提交

在仓库根目录使用 [protocol.py](protocol.py)，`run_dir` 为本次运行的 `Path`，各输出目录须为新目录。模型接口为 `model(lanes, route)`，接收原始走廊 `[B,70,20,12]` 和四点 XY `[B,4,2]`，输出当前局部坐标系未来 80 帧的 XY 位置 `[B,80,2]`，单位米。评测用带参数的 FP32 PyTorch 模型。

```python
from baselines.protocol import support, evaluate

train_data = list(support())  # 每项为 lanes, route, xy, mask，B=1
val = evaluate(model, "val", run_dir / f"val_{epoch}")
test = evaluate(best_model, "test", run_dir / "test")
```

- **闭环**从真实入口出发，每帧执行一个预测点，每次最多执行两帧，再从实际落点重规划。碰撞时原地停留并立即重规划。剩余栅格最短路小于 0.2 米时自动 STOP，500 个动作含 STOP。测试保留 597 项记录，41 项输入不可用，556 项计分，超时和途中寻路失败计入分母。
- **开环**对同一批 556 个入口各预测一次，按有效帧算平均位置误差 ADE 和最后有效点误差 FDE，再对窗口等权平均。验证和测试的基础 seed 分别为 11 和 10000。
- **提交**测试目录和一行结果，注明预训练来源、是否用配对、训练 seed 和最佳轮次。报告成功数 / 556、成功率 SR、路径效率加权成功率 SPL、碰撞任务比例 CR、目标进度及 ADE / FDE（米）。碰撞后到达可同时计成功和碰撞。
