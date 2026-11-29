# BFS 2×2 v1 正式训练启动审计

状态：只改了 `scripts/gpu_queue.py` 的 `PYTHON` 路径，并完成启动审计。**没有启动正式训练，没有启动 GPU 队列，没有新的训练进程。**

仓库：`/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/bfs_2x2_v1`

## 1. Python 路径

解释器存在：

`/data/cuiyuehan/conda/envs/clrs-new/bin/python` → `python3.12`

- Python 3.12.16
- torch 2.6.0+cu124，编译 CUDA 12.4
- `torch.cuda.is_available()` 为真，`device_count` 为 8
- 8 张卡都识别为 NVIDIA A100-SXM4-80GB，capability (8, 0)

可以导入：PyYAML 6.0.3、numpy 1.26.4、lightning 2.5.1、scikit-learn 1.9.1、matplotlib 3.11.2、seaborn 0.13.2、pandas 3.0.6、scipy 1.17.1。

不能导入：

- `jax`：`ModuleNotFoundError`
- `clrs`：`ModuleNotFoundError`

`bfs_2x2_v1` 的训练入口 `scripts/train.py` 不 import `jax` 或 `clrs`。历史 `bfs/clrs_bfs_scale.py` 会 `import clrs`，所以和旧 checkpoint 的等价性测试在这个环境里失败。见第 4 节。本次没有安装这两个包。

唯一代码改动：

```diff
-PYTHON: str = '/data2/cuiyuehan/venvs/clrs-new/bin/python'
+PYTHON: str = '/data/cuiyuehan/conda/envs/clrs-new/bin/python'
```

`MIN_FREE_MIB` 仍是 24000。训练配置、模型、优化器、学习率、污染、步数、loss 和 checkpoint 选择都没有改。历史 checkpoint 和 Phase 1–6 目录没有写入。

## 2. 配置审计

重新运行了 `scripts/config_audit.py`（CPU）。共享契约哈希仍是

`58df03cf26d1fc00232d935cadf021b80118ff8caf73db553fb0c32f9810cd34`

与冻结契约一致。两容量的 pairwise 差异和 effective 行为与改路径前的 `config_audit.json` 相同。源码哈希只有 `scripts/train.py` 不同：审计初稿是 `39bc21c0…`，现在是 `fe990b3d…`。这是此前已经记录的只读监控补丁（逐步 grad norm、parameter norm、GPU peak），不是这次为启动做的改动。`gpu_queue.py` 不在 `source_hashes()` 的文件列表里。

有效行为仍是：

| 组 | one-hot 反馈 | hidden 回传 | 强制污染被应用 | rollout |
|---|---|---|---|---|
| A | 是 | 否 | 否 | free_running |
| B | 是 | 否 | 是 | free_running |
| C | 否 | 是 | 否 | free_running |
| D | 否 | 是 | 是 | free_running |

## 3. CPU 单元测试

用上述解释器、`CUDA_VISIBLE_DEVICES=` 空、`JAX_PLATFORMS=cpu` 运行 `tests/run_all.py`。

**26 passed，5 failed。** 结果写在 `reports/test_results.json`，覆盖了原先的 31 passed 记录。

失败的 5 项都是 `tests/test_equivalence.py` 里对照历史模型的测试：`test_old_A_2L256`、`test_old_AL_4L384`、`test_old_B_4L384`、`test_old_C_2L256`、`test_old_D_phase2_2L256`。失败点都是历史模块 `bfs/clrs_bfs_scale.py` 的 `import clrs`。测试没有写历史 checkpoint。

通过的部分包括契约、数据哈希、离散/连续反馈、B/D 污染一致、A/C 不污染、恢复计划，以及运行时闸门：无 `BFS2X2_GPU_APPROVAL` 时 formal 训练和队列都会 `PermissionError`，并且没有创建 `runs/should_not_exist`。`test_queue_job_lists` 确认 precheck 8 个、formal 24 个。

## 4. formal dry-run

命令是：

```bash
env -u BFS2X2_GPU_APPROVAL /data/cuiyuehan/conda/envs/clrs-new/bin/python scripts/gpu_queue.py --stage formal --dry-run
```

没有设置 `BFS2X2_GPU_APPROVAL`。dry-run 在批准检查之前返回，没有启动子进程。结束后没有 `gpu_queue.py` 或 `train.py` 进程。

输出恰好 **24** 条命令。集合是 4L384 与 2L256 × A/B/C/D × seed 42、1234、2025。没有缺失，没有重复。

每条命令都是：

- 解释器 `/data/cuiyuehan/conda/envs/clrs-new/bin/python`
- `--stage formal --device cuda`
- **没有** `--epochs`、`--train-limit`、`--max-updates`
- 输出在 `bfs_2x2_v1/runs/<容量>_<组>_seed<种子>`

没有 `--epochs` 时，`train.py` 使用契约里的 `optimization.epochs=100`。`50000/32` 每 epoch 是 1563 个 batch，100 epoch 是 **156300** updates，与 `total_updates: 156300` 一致。学习率仍是 0.001，rollout 仍是 free_running。

24 个目标目录现在都不存在。`bfs_2x2_v1/runs/` 是空目录。8 个预检 `DONE` 在 `precheck/`，不在这 24 条命令里，不会被这条队列重跑或覆盖。正式输出也不在 `runs/bfs_paper_aligned_v1/` 或 `runs/bfs_phase2_v1/` 下。

| 容量 | 组 | seeds | epochs | updates | 输出目录 |
|---|---|---|---:|---:|---|
| 4L384 | A | 42, 1234, 2025 | 100 | 156300 | `runs/4L384_A_seed{42,1234,2025}` |
| 4L384 | B | 42, 1234, 2025 | 100 | 156300 | `runs/4L384_B_seed{42,1234,2025}` |
| 4L384 | C | 42, 1234, 2025 | 100 | 156300 | `runs/4L384_C_seed{42,1234,2025}` |
| 4L384 | D | 42, 1234, 2025 | 100 | 156300 | `runs/4L384_D_seed{42,1234,2025}` |
| 2L256 | A | 42, 1234, 2025 | 100 | 156300 | `runs/2L256_A_seed{42,1234,2025}` |
| 2L256 | B | 42, 1234, 2025 | 100 | 156300 | `runs/2L256_B_seed{42,1234,2025}` |
| 2L256 | C | 42, 1234, 2025 | 100 | 156300 | `runs/2L256_C_seed{42,1234,2025}` |
| 2L256 | D | 42, 1234, 2025 | 100 | 156300 | `runs/2L256_D_seed{42,1234,2025}` |

第一条命令的形状：

```text
/data/cuiyuehan/conda/envs/clrs-new/bin/python -u scripts/train.py
  --stage formal --device cuda --capacity 4L384 --group A --seed 42
  --out .../bfs_2x2_v1/runs/4L384_A_seed42
```

## 5. 结论

Python 路径这个已知阻塞已经修好，formal dry-run 正好是 24 个契约任务，不会碰到预检目录或历史 checkpoint。

仍要单独决定的一点：这个 conda 环境没有 `clrs` 和 `jax`。v1 正式训练命令不导入它们，但 5 项历史等价性测试因此失败，31 项全通过的记录不再成立。

正式训练没有启动。等待明确批准后再把 `BFS2X2_GPU_APPROVAL` 设为 `formal`。
