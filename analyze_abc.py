import json, statistics
from pathlib import Path
import matplotlib.pyplot as plt
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
RUN=ROOT/'runs/bfs_paper_aligned_v1'; OUT=ROOT/'reports/bfs_analysis_abc'; OUT.mkdir(parents=True,exist_ok=True)
rows=[]; test=[]
for g in 'ABC':
 for s in [42,1234,2025]:
  p=RUN/f'{g}_seed{s}'; events=[]
  for line in (p/'console.log').read_text(errors='replace').splitlines():
   try:
    x=json.loads(line)
    if x.get('event')=='epoch_complete': events.append(x)
   except ValueError: pass
  for x in events:
   v=x.get('val',{}); rows.append(dict(group=g,seed=s,epoch=x['epoch'],global_step=x['global_step'],train_loss=x['train_loss'],val_node_acc=v.get('node_acc'),val_reach_acc=v.get('reach_acc'),val_joint_graph_acc=v.get('joint_graph_acc'),val_graph_acc=v.get('graph_acc'),val_loss=None))
  ev=json.loads((p/'evaluation.json').read_text())
  for rec in ev:
   for x in rec['curve']:
    test.append(dict(group=g,seed=s,n=rec['n'],loops=x['loops'],node_acc=x['node_acc'],reach_acc=x['reach_acc'],joint_graph_acc=x['joint_graph_acc'],graph_acc=x['graph_acc']))
for path, data in [(OUT/'epoch_metrics.jsonl',rows),(OUT/'test_curve.jsonl',test)]:
 with path.open('w') as f:
  for x in data:f.write(json.dumps(x)+'\n')
# Write missing-data manifest explicitly.
(OUT/'metric_availability.json').write_text(json.dumps({'available':['epoch train_loss','epoch validation node/reach/graph/joint accuracy','final test curves'], 'missing':['epoch validation loss','epoch training accuracy','pointer loss','reach loss','array state loss','auxiliary loss','training intermediate-state accuracy','validation checkpoint selection metadata'], 'checkpoint_selection':'last epoch; no validation-based selection was performed'},indent=2))
# curves: each group mean across seeds; seed traces are faint.
def plot_metric(field, ylabel, name):
 plt.figure(figsize=(7,4))
 for g,c in zip('ABC',['tab:blue','tab:orange','tab:green']):
  for s in [42,1234,2025]:
   z=[x for x in rows if x['group']==g and x['seed']==s]
   plt.plot([x['epoch'] for x in z],[x[field] for x in z],color=c,alpha=.18)
  z=[x for x in rows if x['group']==g]
  by={e:[x[field] for x in z if x['epoch']==e and x[field] is not None] for e in range(1,101)}
  es=[e for e,v in by.items() if v]; plt.plot(es,[statistics.mean(by[e]) for e in es],label=g,color=c)
 plt.xlabel('Epoch');plt.ylabel(ylabel);plt.legend();plt.tight_layout();plt.savefig(OUT/name,dpi=160);plt.close()
plot_metric('train_loss','Recorded total training loss','training_loss_vs_epoch.png')
for field,y,name in [('val_node_acc','Validation node accuracy','validation_node_accuracy_vs_epoch.png'),('val_reach_acc','Validation reach accuracy','validation_reach_accuracy_vs_epoch.png'),('val_joint_graph_acc','Validation Fully Solved/joint graph accuracy','validation_fully_solved_vs_epoch.png')]:plot_metric(field,y,name)
# Train and validation on one figure: validation loss is intentionally absent; use accuracy panel.
plt.figure(figsize=(8,4));
for g,c in zip('ABC',['tab:blue','tab:orange','tab:green']):
 z=[x for x in rows if x['group']==g]; by={e:[x['train_loss'] for x in z if x['epoch']==e] for e in range(1,101)}; es=[e for e,v in by.items() if v]
 plt.plot(es,[statistics.mean(by[e]) for e in es],color=c,label=g+' train loss')
 z2={e:[x['val_joint_graph_acc'] for x in rows if x['group']==g and x['epoch']==e] for e in range(1,101)}; es2=[e for e,v in z2.items() if v]
 plt.plot(es2,[statistics.mean(z2[e]) for e in es2],color=c,linestyle='--',label=g+' val FS')
plt.xlabel('Epoch');plt.ylabel('Loss / accuracy (different scales; visual only)');plt.legend(ncol=2,fontsize=8);plt.tight_layout();plt.savefig(OUT/'train_validation_overlay_explicitly_different_scales.png',dpi=160);plt.close()
# test FS vs n and FS vs loops
plt.figure(figsize=(7,4))
for g,c in zip('ABC',['tab:blue','tab:orange','tab:green']):
 z=[x for x in test if x['group']==g and x['loops'] in {4,5} and x['loops']==({32:5,64:4,128:4}[x['n']])]
 for s in [42,1234,2025]:
  q=[x for x in z if x['seed']==s];plt.plot([x['n'] for x in q],[x['joint_graph_acc'] for x in q],color=c,alpha=.2)
 q=[x for x in z];
 by={n:[x['joint_graph_acc'] for x in q if x['n']==n] for n in [32,64,128]};plt.plot([n for n in [32,64,128]],[statistics.mean(by[n]) for n in [32,64,128]],'-o',color=c,label=g)
plt.xlabel('Graph size');plt.ylabel('Test Fully Solved');plt.legend();plt.tight_layout();plt.savefig(OUT/'test_fully_solved_vs_graph_size.png',dpi=160);plt.close()
plt.figure(figsize=(8,4))
for g,c in zip('ABC',['tab:blue','tab:orange','tab:green']):
 for n in [32,64,128]:
  z=[x for x in test if x['group']==g and x['n']==n]
  by={t:[x['joint_graph_acc'] for x in z if x['loops']==t] for t in sorted({x['loops'] for x in z})}; ts=sorted(by)
  plt.plot(ts,[statistics.mean(by[t]) for t in ts],color=c,alpha=.75,label=f'{g} n={n}')
plt.xlabel('Recurrent iterations');plt.ylabel('Test Fully Solved');plt.legend(fontsize=7,ncol=3);plt.tight_layout();plt.savefig(OUT/'test_fully_solved_vs_recurrent_iterations.png',dpi=160);plt.close()
print(json.dumps({'epoch_rows':len(rows),'test_rows':len(test),'out':str(OUT)}))
