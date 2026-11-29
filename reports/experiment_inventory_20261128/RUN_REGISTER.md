# 模型运行登记

只读快照：2026-11-28 11:04:19 北京时间。checkpoint这里只核对文件存在和大小，没有读取权重、核对epoch或重新评测。DONE缺失统一视为未确认完成，不凭last.pt存在判断成功。

|运行|DONE|FAILED|checkpoint|最新记录|
|---|---|---|---|---|
|`bfs_2x2_v1/runs/2L256_A_seed1234`|True|False|last.pt (25.4 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_A_seed2025`|True|False|last.pt (25.4 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_A_seed42`|True|False|last.pt (25.4 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_B_seed1234`|True|False|last.pt (25.4 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_B_seed2025`|True|False|last.pt (25.4 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_B_seed42`|True|False|last.pt (25.4 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_C_seed1234`|True|False|last.pt (25.9 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_C_seed2025`|True|False|last.pt (25.9 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_C_seed42`|True|False|last.pt (25.9 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_D_seed1234`|True|False|last.pt (25.9 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_D_seed2025`|True|False|last.pt (25.9 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/2L256_D_seed42`|True|False|last.pt (25.9 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_A_seed1234`|True|False|last.pt (99.6 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_A_seed2025`|True|False|last.pt (99.6 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_A_seed42`|True|False|last.pt (99.6 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_B_seed1234`|True|False|last.pt (99.6 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_B_seed2025`|True|False|last.pt (99.6 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_B_seed42`|True|False|last.pt (99.6 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_C_seed1234`|True|False|last.pt (100.8 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_C_seed2025`|True|False|last.pt (100.8 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_C_seed42`|True|False|last.pt (100.8 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_D_seed1234`|True|False|last.pt (100.8 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_D_seed2025`|True|False|last.pt (100.8 MiB)|event=epoch_complete; epoch=100; step=156300|
|`bfs_2x2_v1/runs/4L384_D_seed42`|True|False|last.pt (100.8 MiB)|event=epoch_complete; epoch=100; step=156300|
|`dfs_2x2_v1/runs/2L256_A_seed1234`|False|False|best.pt (9.7 MiB); last.pt (28.5 MiB)|event=step; epoch=2; step=1945|
|`dfs_2x2_v1/runs/2L256_A_seed2025`|False|False|best.pt (9.7 MiB); last.pt (28.5 MiB)|event=step; epoch=2; step=2260|
|`dfs_2x2_v1/runs/2L256_A_seed42`|False|False|best.pt (9.7 MiB); last.pt (28.5 MiB)|event=step; epoch=2; step=2241|
|`dfs_2x2_v1/runs/2L256_B_seed1234`|False|False||event=step; epoch=1; step=1281|
|`dfs_2x2_v1/runs/2L256_B_seed2025`|False|False||event=step; epoch=1; step=824|
|`dfs_2x2_v1/runs/2L256_B_seed42`|False|False|best.pt (9.7 MiB); last.pt (28.5 MiB)|event=step; epoch=2; step=1685|
|`insertion_sort/runs/insertion_sort_v1/A_seed42`|False|False|last.pt (8.2 MiB)|未解析/无metrics.jsonl|

DFS stable批次：目录为空，待运行24，当前运行0。插入排序v2只有_trial目录，不纳入上表正式模型登记。

## 活动队列日志快照
```json
{"time": "2026-11-28T02:51:18Z", "event": "waiting_for_idle_gpu", "pending": 24, "running": {}, "scanned": "all GPUs", "failed": false}
{"time": "2026-11-28T02:56:23Z", "event": "waiting_for_idle_gpu", "pending": 24, "running": {}, "scanned": "all GPUs", "failed": false}
{"time": "2026-11-28T03:01:29Z", "event": "waiting_for_idle_gpu", "pending": 24, "running": {}, "scanned": "all GPUs", "failed": false}
```
