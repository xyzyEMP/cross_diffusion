# nuPlan 自划分 val 单场景缓存计时

比较现场建场与从磁盘加载同一份官方场景描述后的单模型闭环耗时。Run 为 `/tj-share/yue.liang/cross-diffusion/runs/20261202_nuplan_val_scene_cache_ab_071227`，在 56163 上使用项目固定的 Python 环境与 GPU 0（L20）。

## 输入与计时

- [自划分 val](nuplan_npz_split.md) 的场景 token 为 `d6382a85be8c5918`，日志为 `2021.09.27.02.14.28_veh-53_01400_01779`，类型为 `traversing_intersection`。两组均使用该日志的原始 trainval DB、相同的场景筛选条件及 `data/maps/` 内的地图引用。
- 模型使用 `/root/cross_workdir/20261130_dp_5shot_seed11_141245/train/fft/navigation_best.pt` 的 `model` 权重和同目录 `model_args.json`。协议为 `closed_loop_nonreactive_agents`，seed 11，单 worker，无 AMP。使用 Haswell OpenBLAS 内核，OpenBLAS、OMP、MKL 各 1 个线程。
- 实际代码快照在 run 的 `source/`，本地基线 commit 为 `1af1f64`，含未提交的入口和 planner。代码状态见 `bench/snapshot_status.txt`，Python、依赖、devkit 和上游版本见 `bench/runtime.txt`。
- 预建命令为 `python3.9 -B bench/launch.py prebuild`。生成的 `data/scene.pkl` 保存官方场景描述，仍需原始数据库和地图。正式计时命令为 `python3.9 -Bu bench/launch.py warmup online1 cache1 cache2 online2`。每轮为独立进程，精确命令和环境见 `trials/<轮次>/command.json`。
- 预热轮排除在对照外。建场或加载耗时只包围场景筛选或读取函数；端到端计时从启动 Python 子进程到其退出，包含模型加载、全部闭环步骤和官方指标输出。运行时同一主机有 NPZ 解压作业。

## 实测结果

预建进程总耗时 21.46 秒，其中首次建场 1.129 秒、写文件 0.044 秒。场景描述保存在 run 的 `data/scene.pkl`，大小为 889 字节。预热轮耗时 261.11 秒。下表为同一进程计时口径下的四轮完整闭环，每轮均重新启动 Python。

| 正式轮次（执行顺序） | 建场或加载（秒） | 官方 runner（秒） | 端到端（秒） |
|---|---:|---:|---:|
| 现场建场 1 | 0.0450 | 96.52 | 145.90 |
| 加载缓存 1 | 0.6604 | 110.09 | 162.08 |
| 加载缓存 2 | 0.0386 | 110.95 | 163.44 |
| 现场建场 2 | 0.0482 | 111.15 | 163.61 |

现场建场与加载缓存的端到端均值分别为 **154.75 秒**和 **162.76 秒**。以未舍入的均值计算，缓存组多用 **8.01 秒（5.17%）**。现场建场平均 0.0466 秒，占完整运行约 0.03%。本次只针对已知数据库和 token 的单场景；每种方式重复两次，时间差不足以单独归因于缓存。

五轮均成功完成同一场景的官方闭环。总分及全部八个评分分项逐轮一致，`final_score=0.6648402817`，`ego_progress_along_expert_route=0.3274889014`，`no_ego_at_fault_collisions=1.0`。核验命令为 `python3.9 -B bench/audit.py .`，结果在 `bench/verified_results.json`。端到端时间见 `process_times.json`，建场或加载时间见各轮 `selection.json`。
