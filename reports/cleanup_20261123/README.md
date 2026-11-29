# 2026-11-23 用户授权的永久清理

服务器：删除37个目标，共173个文件，逻辑文件大小142399786字节（约135.80 MiB）。详细路径、大小、删除前SHA256见manifest.json，验证结果见result.json。

本地删除以下9个旧脚本：check_clrs.py、check_plot.py、inspect2.py、inspect3.py、inspect_insert.py、deep_parent_audit.py、deep_parent_audit_gpu.py、deep_parent_audit_v2.py、summarize_deep.py。

本地同时删除 archive/cleanup_20261122、reports/bfs_analysis_abc/deep_v2、Phase5的progress_snapshot.json及Phase6根目录的B_42_n128_trace.csv临时副本。Phase6正式raw/raw_v2保留。

本地首次批量命令在执行前被自动审批拦截，随后核查绝对路径，以明确LiteralPath分项删除成功。本地未在删除前取得完整大小统计，因此不估算本地释放空间。

保留：正式九个checkpoint、固定数据集、生产依赖、论文原代码、正式报告及可追溯数据、Insertion Sort、Phase2队列与结果。检查时D seed2025正在训练，未停止或干预。服务器正式九个checkpoint与三个测试文件清理前后哈希完全一致。
