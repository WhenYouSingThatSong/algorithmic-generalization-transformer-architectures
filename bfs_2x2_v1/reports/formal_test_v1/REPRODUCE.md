# 复现

环境：`/data/cuiyuehan/conda/envs/clrs-new/bin/python`，Python 3.12.16，torch 2.6.0+cu124，CUDA 12.4。推理在 `model.eval()`、float32、`matmul_precision=medium` 下进行。轨迹 batch size：n=32/64 为 32，n=128 为 16。recovery batch size 为 16。显存上限：轨迹 0.25，recovery 0.15。用的是当时空闲的 1 号和 7 号卡。

正式权重：`bfs_2x2_v1/runs/<capacity>_<group>_seed<seed>/last.pt`，epoch 100，156300 updates。SHA256 在 `audit_runs.json`。

测试数据 SHA256：

- n=32 `3156751791a6b8c8217b565311889d59ce586865229727dc1fd39c331268249e`
- n=64 `01b8d0eb790771b07066878476960184c804c36af4801cf1ce4777aae28a11b5`
- n=128 `2ed8aa87e7be3f99a165fee099fef6c9140c0b92d6f6f6c9d70e1969be3b46d6`

命令（在 `bfs_2x2_v1` 下）：

```bash
python analysis/formal_test_v1/audit_formal.py reports/formal_test_v1/audit_runs.json
python analysis/formal_test_v1/evaluate_one.py --run runs/2L256_A_seed42 --out reports/formal_test_v1/raw/2L256_A_seed42 --device cuda --stages trajectory
python analysis/formal_test_v1/aggregate.py
python analysis/formal_test_v1/evaluate_one.py --run runs/2L256_A_seed42 --out reports/formal_test_v1/raw/2L256_A_seed42 --device cuda --stages recovery
python analysis/formal_test_v1/aggregate_recovery.py
```

指标：Loop 0 为初始状态。Exact 对照 `out` 和 `final_reach`。Semantic 用原图邻接和独立 BFS 距离。Semantic FS 逐图判断。样本标准差用 n−1。因子差值按 seed 配对。没有用测试集挑选 checkpoint。
