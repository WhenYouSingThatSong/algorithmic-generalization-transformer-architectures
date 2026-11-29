"""CSV and figure export from validated Phase5 inference; no checkpoint access."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/reports/bfs_phase5')
rows=json.loads((P/'results.json').read_text());reg=json.loads((P/'regression.json').read_text())
assert len(rows)==54 and len(reg)==324 and all(r['pass_exact'] for r in reg)
keys=['model','seed','scale','loops']
exact=['exact_parent','exact_reach','exact_joint_node','exact_fs']
semantic=['semantic_parent','reachable_non_source_parent_validity','source_convention_accuracy','unreachable_parent_convention_accuracy','valid_parent_all_nodes','semantic_reach','semantic_joint_node','semantic_fs','chain_valid_joint_node']
counts=['reachable_non_source_count','source_count','unreachable_count','parent_mismatch_count','legal_alternative_mismatch_count','invalid_parent_count']
def save(name,data,fields):
    with (P/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for r in data:w.writerow({k:('NA' if r.get(k) is None else r[k]) for k in fields})
save('EXACT_RESULTS.csv',rows,keys+exact)
save('SEMANTIC_RESULTS.csv',rows,keys+semantic+counts)
save('NINE_MODELS_COMPARISON.csv',rows,keys+exact+semantic+counts)
stats=[]
for g in 'ABC':
 for n in [32,64,128]:
  for t in [4,12]:
   sel=[r for r in rows if (r['model'],r['scale'],r['loops'])==(g,n,t)]
   assert sorted(x['seed'] for x in sel)==[42,1234,2025]
   for k in exact+semantic:
    vals=[r[k] for r in sel if r[k] is not None]
    stats.append(dict(model=g,scale=n,loops=t,metric=k,seed_count=len(vals),mean_pct=float(np.mean(vals)) if vals else None,sample_std_pp=float(np.std(vals,ddof=1)) if len(vals)>1 else None))
save('SEED_MEAN_STD.csv',stats,['model','scale','loops','metric','seed_count','mean_pct','sample_std_pp'])
trans=json.loads((P/'transitions.json').read_text());pairs=[]
for g in 'ABC':
 for s in [42,1234,2025]:
  for n in [32,64,128]:
   a,b=[next(r for r in rows if (r['model'],r['seed'],r['scale'],r['loops'])==(g,s,n,t)) for t in [4,12]]
   tr=next(x for x in trans if (x['model'],x['seed'],x['scale'],x['definition'])==(g,s,n,'local_semantic'))
   pairs.append(dict(model=g,seed=s,scale=n,exact_fs_4=a['exact_fs'],exact_fs_12=b['exact_fs'],exact_fs_delta_pp=b['exact_fs']-a['exact_fs'],semantic_fs_4=a['semantic_fs'],semantic_fs_12=b['semantic_fs'],semantic_fs_delta_pp=b['semantic_fs']-a['semantic_fs'],**{k:tr[k] for k in ['invalid_to_valid','valid_to_invalid','invalid_to_invalid','valid_to_valid']}))
save('LOOP_COMPARISON.csv',pairs,list(pairs[0]))
def stat(g,n,t,k,field='mean_pct'):return next(x[field] for x in stats if (x['model'],x['scale'],x['loops'],x['metric'])==(g,n,t,k))
for fn,k1,k2,title in [('exact_vs_semantic_fs','exact_fs','semantic_fs','Whole-graph correctness'),('exact_vs_semantic_parent_accuracy','exact_parent','semantic_parent','Parent correctness: exact all nodes; semantic reachable non-source')]:
 fig,axes=plt.subplots(2,3,figsize=(13,7),sharey=True)
 for row,t in enumerate([4,12]):
  for col,n in enumerate([32,64,128]):
   ax=axes[row,col];x=np.arange(3)
   for off,k,label,c in [(-.18,k1,'Exact','#4477AA'),(.18,k2,'Semantic','#228833')]:
    ax.bar(x+off,[stat(g,n,t,k) for g in 'ABC'],.36,yerr=[stat(g,n,t,k,'sample_std_pp') for g in 'ABC'],label=label,color=c,capsize=3)
   ax.set_xticks(x,list('ABC'));ax.set_title(f'n={n}, loops={t}');ax.set_ylim(-10,140);ax.set_ylabel('Percent (mean +/- seed SD)');ax.legend(fontsize=8)
 fig.suptitle(title);fig.tight_layout();fig.savefig(P/f'{fn}.png',dpi=160);plt.close(fig)
names=[f'{g}/{s}' for g in 'ABC' for s in [42,1234,2025]]
fig,axs=plt.subplots(2,1,figsize=(13,7),sharex=True)
for ax,t in zip(axs,[4,12]):
 sel=[r for r in rows if r['scale']==128 and r['loops']==t];x=np.arange(9)
 for off,k,label in [(-.18,'exact_fs','Exact FS'),(.18,'semantic_fs','Semantic FS')]:ax.bar(x+off,[r[k] for r in sel],.36,label=label)
 ax.set_ylim(0,105);ax.set_ylabel('Percent');ax.set_title(f'n128, loops={t}');ax.legend()
axs[-1].set_xticks(np.arange(9),names);fig.tight_layout();fig.savefig(P/'nine_models_n128_comparison.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(15,5),sharey=True)
for ax,n in zip(axs,[32,64,128]):
 for k,mark,label in [('exact_fs','o','Exact FS'),('semantic_fs','s','Semantic FS')]:
  a=[r[k] for r in rows if r['scale']==n and r['loops']==4];b=[r[k] for r in rows if r['scale']==n and r['loops']==12]
  ax.scatter(a,b,marker=mark,label=label)
  for name,u,v in zip(names,a,b):
   if n==128 and name.startswith('C'):ax.annotate(name,(u,v),fontsize=7,xytext=(3,3),textcoords='offset points')
 ax.plot([0,100],[0,100],ls=':',color='gray');ax.set(xlim=(-3,105),ylim=(-3,105),title=f'n={n}',xlabel='4 loops (%)',ylabel='12 loops (%)');ax.legend()
fig.tight_layout();fig.savefig(P/'four_vs_twelve_loops.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
for ax,t in zip(axs,[4,12]):
 for g in 'ABC':
  for k,ls in [('exact_fs','-'),('semantic_fs','--')]:ax.plot([32,64,128],[stat(g,n,t,k,'sample_std_pp') for n in [32,64,128]],ls,marker='o',label=f'{g} {k}')
 ax.set(title=f'loops={t}',xlabel='Graph size',ylabel='Sample SD across 3 seeds (percentage points)');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(P/'seed_variance_comparison.png',dpi=160);plt.close(fig)
lines=['# Parent 有效性逐模型审计','','所有准确率单位为百分数；Valid Parent主指标仅对可达非源节点。不可达节点分母为0时记NA。','', '|模型|Seed|n|Loop|Parent mismatch|合法替代 mismatch|无效Parent|源点正确率|不可达节点数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append('|'+ '|'.join(str(r[k]) for k in ['model','seed','scale','loops','parent_mismatch_count','legal_alternative_mismatch_count','invalid_parent_count','source_convention_accuracy','unreachable_count'])+'|')
lines+=['','合法替代只在满足原图边、可达和距离减1时计数，不能仅凭parent不同就认定合法。Semantic FS逐图取所有节点parent合法且Reach正确；独立预测链检查与该整图判定一致。局部节点合法不保证上游预测链合法，因此另列chain_valid_joint_node用于Phase3口径核对。']
(P/'PARENT_VALIDITY_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
summary=['|组|n|Loop|Exact FS均值±SD|Semantic FS均值±SD|','|---|---:|---:|---:|---:|']
for n in [32,64,128]:
 for t in [4,12]:
  for g in 'ABC':summary.append(f"|{g}|{n}|{t}|{stat(g,n,t,'exact_fs'):.4f} ± {stat(g,n,t,'exact_fs','sample_std_pp'):.4f}|{stat(g,n,t,'semantic_fs'):.4f} ± {stat(g,n,t,'semantic_fs','sample_std_pp'):.4f}|")
(P/'GROUP_SUMMARY.md').write_text('\n'.join(summary),encoding='utf8')
print('\n'.join(summary));print('EXPORT COMPLETE')
