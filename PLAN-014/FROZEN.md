# PLAN-014 阶段 1 ｜ 只读冻结评估

本轮授权仅限使用已经保存的权重和已有日志。请 h100-exec 领取后在看板回填提交号、实际运行目录和启动状态。沿用此前服务器的项目根目录和 Python 环境。禁止训练、续训、优化器回放、重启旧派发器、启动 2A 或 B/D。保留旧权重和历史结果。不要编辑 Research Record.md。

## 执行

确认原运行目录 `tmp/plan014-wide-full/<cell>/seed-<seed>/` 和原宽缓存 `tmp/plan014-stage1-wide-cache/` 在位。使用已分配的可用卡，按下列命令串行执行。若缺断点、配置或摘要不符，请记录异常，勿以其他权重替代。可用 --cell 和 --seed 单独执行未完成的分类组，缺失任一组不能汇总。

```bash
set -euo pipefail
mkdir -p tmp/plan014-frozen
python -B PLAN-014/stage1_frozen.py --device cuda 2>&1 | tee -a tmp/plan014-frozen/eval.log
python -B PLAN-014/stage1_frozen_report.py
```

可选附查只读历史 C-reg 的 best_id.pt 和 val_id。主表交付优先，附查失败不阻塞。完成后重建汇总。

```bash
python -B PLAN-014/stage1_frozen.py --device cuda --cell C-reg
python -B PLAN-014/stage1_frozen_report.py
```

## 评估边界与口径

- 仅 A-cls、C0-cls、C-cls 各 42、1234 的 E10 last.pt（6,250 更新）允许读取测试划分。逐组保留分母与 SHA-256。历史 best_id.pt、warmup.pt 只做 val_id 复核。E1 与 E10 的 C0-cls 1234 对照见 val-comparison.csv。旧最佳不重写。后续正式选模从 TF 结束起，本配方为第 1,563 步及以后，按 epoch 从 E3 起。
- 另查服务器是否已有 625–1,875 步的逐步损失、裁剪前梯度和额外 E2、后期权重。若有，回传现存逐步记录和快照清单，按原身份只在 val_id 复核额外快照，登记来源。若无，明确缺失。严禁通过重新训练重建。warmup 内含的 E2 权重若存在，脚本会自动复核。用 terminal-recheck.csv 核对原 E10 日志，若不符报告差异。val-overlap.csv 按图种子、零基节点号比较距离错点，val-terminal-errors.csv 同时保留可达错误及逐轮轨迹。计数相同不能代替身份相同。
- test_id、width、sparse 的 b 从 0–115 抽取，三档深度固定为 0，shift 与 test_id 同图且 b=100，平移残差用 100−b。终态各图取 H，长展开额外 1–50 轮。距离准确率按真实可达非源节点计算，可达错误和联合正确率独立列示。新达、修正、本轮保持及已达终值的保持子集分列。TF 替换显式字段，C 的 h 随本条轨迹滚动。首次偏离后的自愈、复发与无后续观察分开。
- 低估和高估在 H 同点成对注入，幅度取同图可配对的 1、2、5。两划分终态全可达，幽灵只能单列推进期，供体取同图同轮。C 另同步替换供体 h。观察窗为 ceil(1.5H)，depth20 为 30 轮。整图首次恢复与同轮干净真值比较，额外轮数只对窗内恢复者计算，另报超窗。自环注意力为末层跨头均值。隐藏态线性解码只用 val_id 闭式最小二乘，不更新网络。隐藏态消融、软码硬换码、熵和连续距离与众数之差按原组分别报告。
- 结果不排序，不预设 OOD 收益。HOOK-6 的已有判断仅限宽底数 ID。跑完回传后停止，不派发任何训练。

## 回传

请把 `PLAN-014/results-frozen-s1/evaluation/` 下的报告、全部汇总 CSV、断点摘要、原始文件哈希和 frozen-raw.zip（仅 CSV/JSON）提交到同一研究分支，回填 board.md 与 log.md。压缩包若过大，分卷或按组回传并列校验和。不要提交权重、缓存、主文档或待审草稿。若部分失败，先回填具体组、日志路径和错误，保留已完成结果。
