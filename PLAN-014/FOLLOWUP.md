# PLAN-014 阶段 1 · 冻结补测通过后运行四组 TF-only

本单接续已完成的 FROZEN.md。用户已确认先验收六组冻结补测，再从头训练四组显式字段 TF-only。请 h100-exec 快进协作分支并回填提交、时间、GPU、运行目录与状态。只用已分配且空闲的 GPU。保留原权重与原始结果。不运行旧派发器、不续训、不做额外种子或配方，不启动阶段 2、B/D、2A 或 PLAN-013，不改 Research Record.md。

## 第一步 · 六组冻结补测

在项目根目录使用此前的环境。沿用原宽缓存 tmp/plan014-stage1-wide-cache 和原训练目录 tmp/plan014-wide-full。默认串行，一张空闲卡即可。将 CUDA_VISIBLE_DEVICES 指向实际空卡。若中断，可在同一目录重跑 freeze，它复核并跳过已完成的组。任一错误都需停止、回填失败组与差异，不允许跳过校验。

```bash
set -euo pipefail
export OMP_NUM_THREADS=2
root=tmp/plan014-followup
mkdir -p "$root"
python -B -m unittest discover -s PLAN-014 -p 'test_stage1_follow*.py' -v 2>&1 | tee "$root/tests.log"
python -B PLAN-014/stage1_followup.py freeze 2>&1 | tee -a "$root/freeze.log"
python -B PLAN-014/stage1_followup.py gate 2>&1 | tee -a "$root/gate.log"
```

- A-cls、C0-cls、C-cls 各 42、1234，统一原 E10 last.pt。检查六个权重 SHA-256、原配置、八划分缓存和历次同窗分母、距离命中、可达位错误、联合及前驱命中。逐条回核原 ±5 注入站点与恢复序列。固定 batch 32、float32 matmul high。若硬件或数值差异导致计数不一致，先保留异常供复核。
- 相同 ±5 站点配对 ±1、±2、±5。test_id 74 个、depth20 170 个，按注入前目标点正确与整图正确分层。保留同轮未干预参照、实际预测、下游新增错误和有向跳数。C 同步换 h 时报告供体可用子集与六档共同供体子集。ID 观察向上取整的 1.5H 轮，depth20 观察 30 轮。
- 八划分自然错误按首次和复发逐段记录。恢复相邻轮按仅预测变、仅真值变、二者都变拆分，未恢复单列。test_id、depth20、sparse 展开至 H+50。
- 延迟激活与换态使用 test_id 原拓扑平移到 b=0，对照 depth20。延迟 4/8 轮后重置显式初态，A/C0 必须逐节点三头 logits 原样复现。C 记录 FR 和显式 TF 的 h 范数、相邻余弦、LN 后到独立 ID 参照质心的 RMS 距离。H 与 H+10、H+50 双向置换，区分全图和单点。只解释为敏感性及可互换性证据。

**通过条件**为专项测试通过、六组完整、脚本 gate 成功生成 frozen-pass.json 和 frozen-report/冻结补测.md。回填第一步状态并先推送第一份报告。通过后已获授权直接运行下面四组，无需再次等待。任何失败均不得手工制造通过文件或放宽门槛。

## 第二步 · 四组 TF-only

```bash
set -euo pipefail
export OMP_NUM_THREADS=2
root=tmp/plan014-followup
python -B PLAN-014/stage1_followup.py train 2>&1 | tee -a "$root/train.log"
python -B PLAN-014/stage1_followup.py evaluate 2>&1 | tee -a "$root/evaluate.log"
python -B PLAN-014/stage1_followup.py report 2>&1 | tee -a "$root/report.log"
```

- 仅 A-cls、C-cls 各 42、1234。新目录 tf-runs，所有训练均检查第一步回执。训练数据只打开 train 与 val_id。保持原宽底数 bands-b、2B、K=144、两层、256 维、4 头、显式反馈 detach、每批 32、20,000 图 × 10 epoch，共 6,250 更新。所有轮间 d/r 都用真值，C 的 h 自由滚动。无退火、无热身复用、无 best_id 选模。每个 epoch 末另记 val_id TF 与 FR 终态，只取 E10 last.pt。逐步记录 loss、裁剪前范数、裁剪阈值、实际 LR、slack、TF 概率与实际替换次数。核对完整 AdamW 和调度器断点。
- 中断时保留不完整组和日志。可通过 --cell 和 --seed 定位未开始的组，禁止覆盖或自行续训。四组都完成后统一评估，包含第一步同口径复测、原测点与幽灵注入、C 的 h 置零等消融、换码和配对平移。训练中的 val_id 与 E10 回读一致方可汇总。旧 E2 的逐步记录仍缺失，新日志不能替代旧日志。
- 两步各将对应的 frozen-report、tf-report 目录内容与 frozen-pass.json、各组 done.json 按原层级放入 PLAN-014/results-followup-s1/。独立中文 Markdown 直接可读，附汇总 CSV 和日志。逐例、逐轮原始表留在服务器原路径并保留哈希，不提交权重、缓存或压缩包。将上述文件和看板回执推到当前研究分支，回填运行目录、开始结束、执行提交与异常。四组评估交付后停止。
