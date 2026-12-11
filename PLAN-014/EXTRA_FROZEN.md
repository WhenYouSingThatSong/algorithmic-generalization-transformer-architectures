# PLAN-014 · 五个新增种子的冻结原始数据交接

用户授权 h100-exec 补齐已有权重的冻结评估，回传数据及完整性记录。请在看板回填领取提交、GPU、时间、运行路径、完成组数与回传提交。只执行本单的读取和推理，暂停训练、续训、优化器回放和旧派发器。保留原文件，主文档由用户另行审阅。

## 采集范围

逐个采集 2025、2026、7、7777、2024。每个种子含以下 7 组，统一以 E10 `last.pt` 进行冻结推理。保留原 `val-diagnostics` 的选模信息和文件，单独存放。常规组原诊断对应 `best_id.pt`，显式 TF-only 组原诊断对应 `last.pt`。

| 训练方式 | 组别 | E10 数据范围 |
| --- | --- | --- |
| 常规 | A-cls、C0-cls、C-cls | 八划分与既有分类探针 |
| 全程显式字段 TF-only | A-cls、C-cls | 同上 |
| 常规 | A-reg、C-reg | 沿用回归组 val_id 范围 |

八划分包括 val_id、test_id、depth12、depth16、depth20、width、shift、sparse。保留每图第 1 至 H 轮，test_id、depth20、sparse 另保留逐轮至 H+50。所有种子使用同一宽缓存和划分。两条推理分支分别为自由运行 FR、上轮显式距离与可达位喂真值 TF，隐藏态随各自分支滚动。训练方式与推理分支分列。

## 执行

在协作分支项目根目录使用原环境与一张已分配的空闲 GPU。设置 CUDA_VISIBLE_DEVICES 后运行以下命令。读取 `tmp/plan014-stage1-wide-cache`、`tmp/plan014-wide-full`、`tmp/plan014-extra-tf`。

```bash
set -euo pipefail
export OMP_NUM_THREADS=2
out=PLAN-014/results-extra-frozen-s1
mkdir -p "$out"
git rev-parse HEAD > "$out/source-commit.txt"
python -B -m unittest discover -s PLAN-014 -p 'test_stage1_follow*.py' -v 2>&1 | tee "$out/tests.log"
python -B PLAN-014/stage1_extra_frozen.py --device cuda 2>&1 | tee -a "$out/collect.log"
```

中断时复用相同提交和目录，重新运行采集命令会校验并跳过已完整的组。缺失源文件或校验失败时保留已有数据，回填组名、文件、实际差异和日志。禁止补训、用别组代填或按分数筛选。旧种子的历史表只提供划分、窗口和分母校验。

## 原始数据与索引

回传整个 `PLAN-014/results-extra-frozen-s1/`。仅提交本次产物、看板与协作日志。权重、训练缓存、临时目录留在执行端。保留每组独立目录和原始精度，不写现象判断、排名或配方建议。

- `graphs/<split>.csv` 按图和节点记录源点、底数、H、入邻居、边权、0 至 H 轮距离与合法前驱位掩码。负一表示无邻居或未达。位 k 对应从 0 起的第 k 个入边槽。H 以后沿用 H 真值。
- `<kind>-<cell>-s<seed>/<split>.csv.gz` 为单表 gzip CSV。每行一图一轮，以划分、graph_seed、round 定位，字段按节点编号从 0 起用空格分隔，含源点、全部未达节点与正确节点，去除 padding。fr/tf 的 d 是分类众数或回归取整，reach 是可达位，parent_slot 是前驱头 argmax 入边槽，回归另存未取整 scalar。源点输出需与模型下一轮强制锚定区分。常规指标排除源点。这里记录三头决策，未导出全量 logits 或隐藏向量。
- 原样回传每组 `steps.jsonl`、`training.jsonl`、`val-diagnostics/` 下的 JSON 与五份 CSV。新推理的 `follow-rollout.csv`、`recovery-episodes.csv` 和分组计数独立保存。
- 分类组保留原协议的全部注入个案与逐轮表、未干预参照、预算分层、平移配对、延迟激活、适用的软硬换码与隐藏态探针输出。保留全部方向、幅度、供体可用性、初态标记与观察窗截尾记录。沿用各探针已有的数据粒度。
- 每组 `done.json` 含权重、来源、图轮数与产物哈希。总 `manifest.json` 应覆盖 35 组和 8 份图表。推送前核对 35 份逐步日志各 6,250 条、逐 epoch 日志各 10 条，分类 25 × 8 和回归 10 × 1 共 210 份轨迹表，并确认 Git 收录全部文件。完成后停止并在看板回填。
