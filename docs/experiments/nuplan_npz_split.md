# nuPlan NPZ 划分（2026-12-02）

将 `/tj-share/nuscenes/nuplan/NPZ` 中的 100 万个样本解包为独立 `.npz`，直接放入 `train/`、`test/`、`val/`。按 nuPlan 日志分组，比例为 70% / 20% / 10%，划分 seed 为 11。

运行目录：`/tj-share/yue.liang/cross-diffusion/runs/20261202_044129_nuplan_npz_logsplit_seed11`。服务器、Python 环境遵循[实验与资源](../07_experiments.md)。

输入为 `NPZ/diffusion_planner_npzpack_1m_20261202` 中的 489 个 pack；索引身份集合与 `NPZ/diffusion_planner_training.json` 的 1,000,000 个文件名一致，payload 共 156,756,405,688 字节。文件名保留原样，解包不变换 NPZ 内容。

从原始 `trainval` 数据库的 `lidar_pc.token` 确定样本所属日志，日志名使用官方 `NuPlanScenario.log_name` 对应的数据库文件 stem。每个样本须唯一匹配一个日志。将排序后的日志列表用 `random.Random(11).shuffle` 打乱，前 `floor(0.7 × 日志数)` 个分配给 train，随后 `floor(0.2 × 日志数)` 个分配给 test，其余分配给 val；同一日志的样本全部进入同一集合。

日志映射在端口 56163 上运行。原 4 进程任务停止时已提交 929 个数据库、53,408 个样本映射；`prepare_split_parallel.py` 从这些记录续跑，使用 16 个读取进程、最多 32 个在途数据库、每 32 个数据库一次事务提交，以及 512 MiB SQLite 写连接缓存，保留 `synchronous=FULL`。启动记录为 `launch_parallel_record.json`，日志为 `launch_parallel.log`；2026-12-02 05:14:35 UTC 启动 PID 5296，首两个批次后为 993 个数据库、56,516 个样本映射。

解包使用端口 56163 和 56137 两机，各 16 个进程；按 manifest 中 pack 的固定索引奇偶分配，分别处理 245 / 244 个 pack。两机共享目录已通过 `shared_probe_56137.json` 的跨机写入和读回核实。完整映射和全局索引预检通过后才写出；两节点全部完成后统一核验、归档原始 pack。

用户随后要求映射也使用双机。切换前已提交 2,657 个数据库、158,155 个样本映射，`db_status` 的命中数与已映射样本数一致；原单机进程已退出。剩余数据库分配给两机各 16 个读取进程，节点分别保存结果，统一合并到 `mapping.sqlite` 后再按原规则划分。输出核验使用有界 16 线程并行 stat，保留相同的身份、数量和尺寸检查。

双机映射入口为 `mapping_cluster.py`：56163 执行 `prepare`，两机分别执行 `node --node node0`、`node --node node1`，两节点成功后仅 56163 执行 `merge`。剩余 11,905 个数据库分为 5,953 / 5,952 项；批次证据及状态分别写入 `results/node0/`、`results/node1/`，扫描期间不写 canonical `mapping.sqlite`。合并检查通过后原子发布 `split_plan.json`，自动接续双机解包。

启动核验：56163 映射流水线 PID 7008、解包等待流水线 PID 6752；56137 对应 PID 6265、6233。四个进程均存活且忽略 SIGHUP；解包启动记录为 `extract_cluster_pipeline_start_sighupfix_node0.json`、`extract_cluster_pipeline_start_sighupfix_node1.json`。核验时两映射节点已分别完成 128 / 160 个数据库的新批次，状态均为 `running`。

验证：映射小型自检覆盖原记录复用、双机互斥任务、32 项加尾批保存、单节点未完成禁止合并、跨节点重复 token 拒绝、合并恢复及 seed 11 分组。双机解包协议在 56163 的合成检查与 56137 的小型复制检查通过，最终核验已使用有界 16 线程。

2026-12-02 06:14:29 UTC 核查：两节点扫描均完成，分别为 5,953 / 5,952 个数据库、423,031 / 418,814 条命中记录；加上原有记录，已扫描全部 14,562 个数据库，命中数合计 1,000,000。合并因 `PermissionError(1, 'Operation not permitted')` 中断，`merge_error.json` 记录位置为第 3,392 个待合并数据库；正在定位并恢复，节点批次保留。

`node0_merge.log` 定位到更新 `merge_status.json` 时的 `os.replace` 失败；该批次的 SQLite 事务已经提交。实际 ledger 为 6,049 个数据库、313,704 条映射，与 `db_status` 的命中数一致。恢复只调整进度记录写法，保留原节点批次和已提交映射，不重读原始数据库。

2026-12-02 06:20:40 UTC 启动 `mapping_cluster_recovery.py merge`，PID 11401，使用 nohup 和独立 session。逐批进度改为追加写入 `merge_recovery_progress.jsonl`；旧脚本、进度和错误记录保留，分组与合并校验逻辑不变。编译检查和追加记录小型检查通过，启动记录为 `merge_recovery_launch.json`，日志为 `merge_recovery.log`。06:21:45 UTC 已合并 6,593 个数据库、365,355 条映射，进度与 SQLite 一致，未出现新的恢复错误。

2026-12-02 06:28:29 UTC 映射核验完成，随后发布 `logs.json` 和 `split_plan.json`。全部 14,562 个数据库已登记，1,000,000 个样本各有唯一 token、日志和 split，缺失与重复均为 0，日志不跨集合。划分如下：

| 集合 | 日志数 | 分配样本数 | 样本占比 |
|---|---:|---:|---:|
| train | 8,355 | 698,570 | 69.857% |
| test | 2,387 | 195,102 | 19.5102% |
| val | 1,195 | 106,328 | 10.6328% |

双机解包已自动进入 node 阶段，56163 子进程 PID 12164、56137 子进程 PID 6378。`cluster_plan.json` 已为 `ready`，489 个 pack 的全局索引预检通过。

用户要求尝试提高解包并发。2026-12-02 06:54:38–06:55:08 UTC 的 30 秒采样中，每台 16 个 worker 持续存活；56163 / 56137 的应用层逻辑写入速率分别为 8.69 / 15.97 MB/s，记录于 `scaleup_baseline_16workers.json`，该指标来自进程 `wchar` 差分。计划每台增加到 32 个 worker，保留原 pack 分配与文件校验规则。已仅向两个 node 父进程发送 SIGINT，让 worker 写完整个在途 pack 后退出；信号记录为 `scaleup_32_stop_node0.jsonl`、`scaleup_32_stop_node1.jsonl`。

升级代码为 `extract_split_cluster_32.py`，启动入口为 `start_cluster_pipeline_32.py node0|node1`。复用现成 `cluster_plan.json` 和节点任务清单，不重新执行 prepare。小型恢复检查已验证从 2 到 4 个 worker 时原字节保持一致、运行参数正确更新，任务身份变化和同尺寸异内容仍被拒绝。两端旧进程排空证明写入 `scaleup_32_drained.json` 后，才允许启动新尝试；新状态记录使用 `extract_cluster_pipeline_32_*` 前缀，旧记录保留。

两端旧 16-worker 任务分别于 07:05:16 / 07:09:31 UTC 排空，证明为 `scaleup_32_drained.json`。随后 32-worker 任务已启动并核验两机各 32 个 worker；尚处于已有文件复用阶段，未取得稳定的新写入速率。

用户随后要求直接尝试总计 256 个进程，执行为两机各 128 个。新快照 `extract_split_cluster_128.py` 同步把初始派发和补充派发的在途上限提高到 worker 数量，启动入口为 `start_cluster_pipeline_128.py node0|node1`，记录前缀为 `extract_cluster_pipeline_128_*`。可变并发恢复、唯一任务分配和字节校验小型检查通过。已仅向当前 32-worker node 父进程 15900 / 9788 发送一次 SIGINT，记录于 `scaleup_128_stop_node0.jsonl`、`scaleup_128_stop_node1.jsonl`；须等新的 `scaleup_128_drained.json` 确认两端排空后才启动 128-worker 版本。原 pack 分配、映射和校验规则不变。

旧 32-worker 任务于 07:16:37 UTC（56137）和 07:20:07 UTC（56163）全部退出，证明为 `scaleup_128_drained.json`。新任务于 07:21:37 / 07:21:42 UTC 分别启动：56137 的 pipeline/node PID 为 9914/9915，56163 为 17876/17877。已核实两台各有 128 个实际 worker，合计 256 个；operation 为 `workers=128`、`in_progress`，未见 fork 错误。新尝试会逐字节核对已有输出后继续写入；复用文件计数不能作为新增写入速率。

07:25:18–07:25:49 UTC 的 30 秒进程树采样中，两台各 128 个 worker 持续存活，`wchar` 差分写入速率分别为 8.51 / 17.09 MB/s，合计 25.60 MB/s；与每台 16 个 worker 时的合计 24.66 MB/s 相近。两台 CPU 使用约 0.082 / 0.182 核，249/256 个 worker 处于 D 状态，主要可见等待点为 `path_openat` 和 `lookup_slow`，指向共享文件系统 I/O 或路径元数据等待。该速率是应用层逻辑写入，采样时段不同，不能据此判定存储服务的带宽上限。进度仅在整包完成后批量更新，不代表目录实时文件数。

07:28:33 UTC 核查已完成包记录：node0 旧尝试已登记 16 包 / 32,768 文件，node1 当前尝试已登记 112 包 / 229,376 文件。两节点任务互斥且已有输出保留，因此累计已登记完成量至少为 262,144 文件（26.2%）；node0 记录未刷新，该数不是实时目录总量。

状态：映射与划分完成，256 个 worker 正在解包。独立 NPZ 的全量输出核验及源 pack 归档尚未完成。执行脚本、命令、逐节点状态和最终核验记录保存于上述运行目录。
