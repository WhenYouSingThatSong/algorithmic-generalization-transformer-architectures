import json,statistics
from pathlib import Path
rows=[json.loads(x) for x in Path('reports/bfs_analysis_abc/epoch_metrics.jsonl').read_text().splitlines()]
out=Path('reports/bfs_analysis_abc/JOINT_ANALYSIS.md')
with out.open('w',encoding='utf8') as f:
 f.write('# BFS ABC：训练拟合、验证与测试联合分析\n\n')
 f.write('分析基于9个已完成run、每个run 100 epochs/156300 updates。测试采用固定 n=32/64/128 集合和当前深度预算。没有使用测试指标选择 checkpoint；实际训练脚本保存并评测最后一个 epoch。\n\n')
 f.write('## 数据可用性\n\n')
 f.write('已有：每个 epoch 的 total train loss、validation node/reach/graph/joint accuracy；最终 checkpoint 的 test step curve。当前日志没有保存 validation loss、训练集 accuracy、pointer CE/reach BCE 分解、array/intermediate state accuracy，也没有保存“按 validation 选择的 checkpoint”。因此这些项目不补造数值；本分析的 validation best epoch 仅作为事后诊断，不能当作已执行的 checkpoint 选择。详见 `metric_availability.json`。\n\n')
 f.write('## 每个 seed 的拟合与验证\n\n')
 f.write('|组|seed|最终train loss|最终验证node|最终验证reach|最终验证FS|验证FS最佳值/epoch|\n|---|---:|---:|---:|---:|---:|---:|\n')
 for g in 'ABC':
  for s in [42,1234,2025]:
   z=[x for x in rows if x['group']==g and x['seed']==s]; last=z[-1]; best=max(z,key=lambda x:x['val_joint_graph_acc'])
   f.write(f"|{g}|{s}|{last['train_loss']:.6g}|{last['val_node_acc']*100:.2f}%|{last['val_reach_acc']*100:.2f}%|{last['val_joint_graph_acc']*100:.2f}%|{best['val_joint_graph_acc']*100:.2f}% / {best['epoch']}|\n")
 f.write('\n')
 f.write('训练 loss 都已降到约 1e-4–2e-3，说明各组均有较强训练拟合；C seed1234 的最终 loss 反而高于其历史最低值，显示后期有波动。验证 FS 在最后 epoch 可回落到0，而历史最佳验证 FS较高，说明“最后 checkpoint”与“验证最佳 checkpoint”差异很大。当前不能把测试差异直接归因于架构，因为没有按验证选择 checkpoint，也没有验证 loss。\n\n')
 f.write('## 测试联合结论\n\n')
 f.write('|组|n=32 FS均值±std|n=64 FS均值±std|n=128 FS均值±std|n=128 node均值±std|n=128 reach均值±std|\n|---|---:|---:|---:|---:|---:|\n')
 vals={}
 for g in 'ABC':
  vals[g]={}
  for n in [32,64,128]:
   z=[]
   for s in [42,1234,2025]:
    rec=json.loads((Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/runs/bfs_paper_aligned_v1')/f'{g}_seed{s}'/'evaluation.json').read_text())
    x=next(r['depth_budget'] for r in rec if r['n']==n);z.append(x)
   vals[g][n]=z
  fs=[x['joint_graph_acc'] for x in vals[g][32]]; f64=[x['joint_graph_acc'] for x in vals[g][64]];f128=[x['joint_graph_acc'] for x in vals[g][128]];node=[x['node_acc'] for x in vals[g][128]];reach=[x['reach_acc'] for x in vals[g][128]]
  fmt=lambda v:f'{statistics.mean(v)*100:.2f}±{statistics.stdev(v)*100:.2f}'
  f.write(f'|{g}|{fmt(fs)}|{fmt(f64)}|{fmt(f128)}|{fmt(node)}|{fmt(reach)}|\n')
 f.write('\n')
 f.write('## 解释边界\n\n')
 f.write('- 训练拟合：A/B/C 都能把训练 total loss 压低，不能说某组完全没有学会。\n- 验证泛化：验证 FS 跨 seed 和 epoch 波动大，尤其 A42/B/C；最后 epoch 并不等于验证最佳。\n- 测试 OOD：n128 的 C 平均 FS=6.02%高于A/B的0%，且C node/reach更高；这是当前最后 checkpoint的观察结果，不是经过验证选模后的因果结论。\n- B相对A不能只解释为Self-Correction，因为B是4L/384，A是2L/256；容量和污染训练同时变化。\n- C相对A同时改变连续反馈、hidden反馈和Gaussian corruption；C seed间方差很大，不能单独归因于纠错。\n- n128测试下降伴随较低验证FS，说明训练/验证稳定性和OOD泛化都需要改善；现有日志不足以把它分解成过拟合、优化波动或架构因素。\n\n')
 f.write('## 图表\n\n')
 f.write('已生成：`training_loss_vs_epoch.png`、`validation_node_accuracy_vs_epoch.png`、`validation_reach_accuracy_vs_epoch.png`、`validation_fully_solved_vs_epoch.png`、`train_validation_overlay_explicitly_different_scales.png`、`test_fully_solved_vs_graph_size.png`、`test_fully_solved_vs_recurrent_iterations.png`。最后一张训练/验证叠图明确标注为不同量纲，仅用于时间对照，不能当作同尺度 loss 比较。\n\n')
 f.write('要严格满足导师要求，下一轮应在独立目录中补跑或改日志：记录 train/validation 的 pointer CE、reach BCE、总 loss、训练集/验证集状态准确率，并每个 epoch 保存 validation-best checkpoint；不能覆盖本轮结果。\n')
