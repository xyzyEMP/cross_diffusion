# Flow-Planner baseline 原始权重与 FFT 的开环评估

按用户确认，以各测试窗口全部有效轨迹逐帧对齐。ADE 为每个窗口有效 XY 点欧氏距离的均值，FDE 为最后有效点的欧氏距离，最终对窗口等权平均，单位为米。采用现有名义 10 Hz 标签及 mask。另记录完整 80 帧窗口的指标，混合长度窗口的 FDE 对应各自有效末端。

运行目录为服务器 56163 的 `/root/cross_workdir/20261208_071336_flow_planner_open_loop`。入口 `evaluate.py` 复用 Flow-Planner 的 `baseline_adapter.build/predict` 和现有 `NuPlanPrototypeDataset`，使用 CPU、FP32。实际命令、环境及结果保存在该目录。

- 测试标签与输入为 `/tj-share/tartanground/NPZ/test/manifest.json` 对应的 556 个窗口。
- 原始权重为 `/tj-share/ziyi.yang/baseline_runs/Flow-Planner/20261205_201007_deploy_cpu/weights/model.pth`。
- FFT 权重为 `/tj-share/ziyi.yang/baseline_runs/Flow-Planner/20261205_204915_fft5_s11/best_080.pt`，由原闭环验证选出的 epoch 80 权重。
- 每个窗口的推理 seed 为 `10000 + 原597项测试清单中的索引 × 100`，两份权重使用同一索引。
- 产物包含各模型的逐窗口指标、逐点预测、真值及 mask，完成后从保存的数组独立复算。

评估完成，退出码为 0。两组覆盖相同的 556 个窗口、39,887 个有效帧；有效长度为 62–80 帧，其中 248 个窗口包含完整 80 帧。

| 权重 | 全部窗口 ADE（米） | 全部窗口 FDE（米） | 完整 80 帧 ADE（米） | 完整 80 帧 FDE（米） |
|---|---:|---:|---:|---:|
| 原始权重 | 36.733934 | 73.364633 | 41.812351 | 83.630041 |
| FFT best_080.pt | 1.243463 | 2.236369 | 2.145393 | 3.647689 |

从保存的两份预测 NPZ 独立复算，ADE/FDE 与 summary.json 在 1e-10 内一致，预测与有效真值均有限。597 项冻结导航清单中有 41 项缺少该开环数据集的 NPZ，run.json 记录其 ID。主结果取全部有效窗口，FDE 对应每个窗口最后有效时刻。完整 80 帧结果作为补充。

本次采用 CPU FP32 推理；原闭环运行采用 GPU。开环误差与闭环 SPL 衡量不同性质。结果确认 FFT 在本次逐帧真值对齐下误差更小，速度误差、方向误差各自的贡献尚未分解。

实际命令见 command.txt，环境见 pip_freeze.txt，推理日志见 evaluation.log。逐窗口结果为 original_per_sample.json、fft_per_sample.json；逐点预测、真值和 mask 为 original_predictions.npz、fft_predictions.npz。
