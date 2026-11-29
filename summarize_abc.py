import json,statistics
from pathlib import Path
r=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/reports/bfs_analysis_abc/epoch_metrics.jsonl')
rows=[json.loads(x) for x in r.read_text().splitlines()]
for g in 'ABC':
 print(g)
 for s in [42,1234,2025]:
  z=[x for x in rows if x['group']==g and x['seed']==s]
  print(s,'final_train',z[-1]['train_loss'],'min_train',min(x['train_loss'] for x in z),'final_val_node',z[-1]['val_node_acc'],'final_val_reach',z[-1]['val_reach_acc'],'final_val_FS',z[-1]['val_joint_graph_acc'],'best_val_FS',max(x['val_joint_graph_acc'] for x in z),'best_epoch',max(z,key=lambda x:x['val_joint_graph_acc'])['epoch'])
