import json,statistics,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');OUT=ROOT/'reports/bfs_analysis_abc/deep_v3'
rows=[json.loads(p.read_text()) for p in sorted(OUT.glob('[ABC]_*.json'))];assert len(rows)==9
lines=['# 额外核查：数值回归、分桶与干预','', '|组/seed|正式t4 FS|重算t4 FS|Parent差(百分点)|Reach差(百分点)|','|---|---:|---:|---:|---:|']
for r in rows:
 reg=r['regression'];lines.append(f"|{r['group']}/{r['seed']}|{reg['expected']['joint_graph_acc']*100:.4f}|{reg['recomputed_FS']*100:.4f}|{100*(reg['recomputed_parent']-reg['expected']['node_acc']):.6f}|{100*(reg['recomputed_reach']-reg['expected']['reach_acc']):.6f}|")
lines+=['','使用原matmul_precision=medium，t=4和batch16；GPU设备/数值内核仍可能有差异，正式主表继续使用原evaluation.json，不以本诊断覆盖。','', '|组/seed|source度<28：均错/图(n)|28–35|>=36|dmax2：均错/图(n)|dmax3|合法父节点且reach全对图（辅助）|','|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
 rec=r['graphs'];vs=[]
 for pred in [lambda x:x['degree']<28,lambda x:28<=x['degree']<36,lambda x:x['degree']>=36,lambda x:x['dmax']==2,lambda x:x['dmax']==3]:
  z=[x['parent_errors'] for x in rec if pred(x)];vs.append(f'{statistics.mean(z):.2f} ({len(z)})' if z else 'NA')
 legal=sum(x['reach_errors']==0 and x['parent_errors']==x['legal_alternative_errors'] for x in rec)
 lines.append(f"|{r['group']}/{r['seed']}|"+'|'.join(vs)+f'|{legal}/1024|')
lines+=['','分桶边界在所有seed/组保持一致；不是新的训练设置。合法父节点图数只解释canonical tie-breaking损失，不替代Exact主指标。','', '## 教师状态离散污染对照（64图）','', '|组/seed|注入时刻|实际受损图|一步恢复%/clean%|四步恢复%/clean%|','|---|---:|---:|---:|---:|']
for r in json.loads((OUT/'teacher_discrete_interventions.json').read_text()):
 d=r['eligible'];fmt=lambda k:f"{r['damaged'][k]/d*100:.2f}/{r['clean'][k]/d*100:.2f}" if d else 'NA'
 lines.append(f"|{r['group']}/{r['seed']}|{r['inject']}|{d}|{fmt(0)}|{fmt(3)}|")
lines+=['','上述从正确教师状态开始，输入污染联合替换parent/reach、候选率.5、标签保持clean；批门控强制开启。它回答给定正确算法状态受损后能否回到正确轨迹，不等同自然模型自己发现错误。A与B容量不同，不据此单独证明污染训练效果。','', '## 自然错误分支继续运行（64图）','', '|组/seed|注入协议|起始错误图数|四步clean正确图|四步damaged正确图|','|---|---|---:|---:|---:|']
for r in rows:
 for key,v in r['recovery'].items():lines.append(f"|{r['group']}/{r['seed']}|{key}|{v['prior_wrong']}|{v['clean_from_wrong'][-1]}|{v['damaged_from_wrong'][-1]}|")
lines+=['','这些是原先就错误的状态继续演化的计数，不是条件恢复率；受损分支变正确可能来自重算，不能直接视作自我检测证据。']
(OUT/'EXTRA_CHECKS.md').write_text('\n'.join(lines),encoding='utf8')
# Verify curves and node-transition partitions.
for r in rows:
 for t,q in r['curves'].items():
  if int(t):assert sum(q['node_transition'].values())==1024*128
 traj=np.load(OUT/f"{r['group']}_{r['seed']}_trajectories.npz")
 assert traj['parent'].shape==(13,1024,128) and traj['reach'].shape==(13,1024,128)
 assert len(r['graphs'])==1024
print('CHECKS_PASS: 9 runs, 1024 graphs each, 13 states, transition partitions')
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
