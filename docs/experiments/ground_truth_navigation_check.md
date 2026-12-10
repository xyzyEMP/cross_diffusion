# Ground-truth navigation check

## Run

Purpose: validate native navigation execution against complete source ground-truth tracks on support, validation, and test manifests. This was a CPU diagnostic, not model inference. Run ID: `20261210_022646_ground_truth_navigation_check`; output and source snapshot: `/tj-share/yue.liang/cross-diffusion/runs/20261210_022646_ground_truth_navigation_check/`.

The snapshot includes `configs datasets engine evaluation models scripts utils tests` from `/home/ly/cross_diffusion`, excluding `__pycache__`. It contains the uncommitted worktree at commit `1af1f64bc8da907996c9dd5eec177ad8131c0d3d`; the full `git status --short` at snapshot time is recorded in the run's `run_record.txt`. The GT STOP test fixture was corrected before snapshot: its initial reference distance is mocked to 0.1 m and route access is asserted absent.

## Inputs and command

Args: `/tj-share/yue.liang/cross-diffusion/runs/20261209_exp42_exp43_8gpu_resume/exp43/train/learned_router/model_args.json` (used for navigation feature configuration; no checkpoint was loaded). Scenario root: `/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset`. Map root: `/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance`. Manifests: support `/tj-share/tartanground/NPZ/5shot/support.jsonl`; validation and test `/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs/{val_tasks,test_tasks}.jsonl`.

Executed from the snapshot's `source/` with Python 3.9.25, `CUDA_VISIBLE_DEVICES=` (CPU), `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`:

```bash
python -m scripts.evaluate_ground_truth \
  --args /tj-share/yue.liang/cross-diffusion/runs/20261209_exp42_exp43_8gpu_resume/exp43/train/learned_router/model_args.json \
  --scenario-root /zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset \
  --map-root /zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance \
  --support-manifest /tj-share/tartanground/NPZ/5shot/support.jsonl \
  --val-manifest /tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs/val_tasks.jsonl \
  --test-manifest /tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs/test_tasks.jsonl \
  --output /tj-share/yue.liang/cross-diffusion/runs/20261210_022646_ground_truth_navigation_check/eval
```

## Result

The process completed all requested rows and exited `0`. The combined summary status is `incomplete_inputs` because 41 test manifest tasks had non-traversable or disconnected map endpoints; these rows remain visible as input failures and were not removed from the requested count.

| Split | Requested / evaluated | Input failures | Success / timeout / input failure | SR / CR / SPL |
|---|---:|---:|---:|---:|
| Support | 5 / 5 | 0 | 5 / 0 / 0 | 1.000 / 0.000 / 1.000 |
| Val | 222 / 222 | 0 | 222 / 0 / 0 | 1.000 / 0.000 / 0.9951 |
| Test | 597 / 556 | 41 | 516 / 40 / 41 | 0.9281 / 0.0719 / 0.9127* |

`*` Test navigation metrics are over 556 evaluable tasks. Across all 597 requested test tasks, 516 succeeded (0.8643); 41 input failures were excluded from navigation metrics. Test input failures: 27 `start_not_traversable`, 13 `goal_not_traversable`, 1 `astar_disconnected`. There were no route failures. All 40 evaluated non-successes were 500-action timeouts with collision recorded.

Static inspection of `anymal_P2010_000310` found the replayed GT path enter an inflation-only blocked cell: the first collision sample was at source-path arc length 6.95 m, with raw occupancy free and inflated occupancy blocked; the source frame at 7.03532 m also lies in that inflated cell. A* remained connected from the preceding point to the goal. The fixed GT cursor therefore repeated the rejected MOVE until the 500-action timeout. Diagnostic evidence is in `checks/anymal_P2010_000310_gt_collision_diagnostic.json`. This establishes a GT-reference/current-map traversability disagreement for this case, not which source is incorrect. Other timeout rows were not individually diagnosed.

Regression checks passed: `python -m unittest tests.test_evaluate_transfer tests.test_native_navigation tests.test_ground_truth_navigation` (24 tests); direct calls to the two navigation metric functions and the three non-fixture route checks; `python -m pytest -q tests/test_route_replanning.py` (5 passed); and `python -m py_compile scripts/evaluate_transfer.py scripts/evaluate_ground_truth.py tests/test_ground_truth_navigation.py`.

Full per-task rows, split summaries, command log, environment, and exit code are in the run directory. AMP, inference seed, initialization weights, and checkpoint selection were not applicable because this run did not perform model inference.
