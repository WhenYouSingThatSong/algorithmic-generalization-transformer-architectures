# Recovery

全量注入评测使用冻结的 `data/recovery_plan_n{32,64,128}.pt`，没有重新抽样。每个图一个目标节点，优先深度至少为 2。parent 条件把该节点的 parent 换成 self，reach 条件把 reach 换成 0，both 两个都换。操作有 swap 和 onehot，static 输入开或关。起点分自然轨迹和 Teacher one-hot。污染之后再跑 8 次更新。post_loop 0 是刚注入的状态，不是一次模型更新；首次恢复时间从 1 计到 8，终点仍未恢复的记为右删失，不填成 8。分母为 0 时比率是空值，不是 0。

Teacher 起点把 parent 和 reach 换成标签的 one-hot，hidden 仍用自然轨迹的 hidden。对连续模型，这个 one-hot 和训练时的 softmax 状态不是同一分布，不能和自然起点合并。主分析用自然起点、swap、static_off 为 false。

局部目标恢复不等于整图 Exact FS 或 Semantic FS。表里两套都有。

## 进度

24 个模型 × 3 个规模还在 1 号和 7 号卡上跑，日志是 `raw/recovery_gpu1.log` 和 `raw/recovery_gpu7.log`。n=32 一格大约 100–130 秒。已完成的第一格只用来核对注入，不作为组间结论：2L256 A seed 42、n=32、自然起点、swap。parent 条件改变了 1024 个目标的 parent、0 个 reach；8 轮后目标恢复率 0.935，删失 67。reach 条件改变的 parent 数是 0。eligible 是 1024，不是空分母。

全部 json 齐了之后运行 `analysis/formal_test_v1/aggregate_recovery.py`，得到 `RECOVERY_RESULTS.csv` 和 `RECOVERY_TIMES.csv`。在那之前不要用这一格去比较 A/B/C/D。
