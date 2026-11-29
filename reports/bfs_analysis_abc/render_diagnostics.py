import json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');OUT=ROOT/'reports/bfs_analysis_abc/deep_v3'
rows=[json.loads(p.read_text()) for p in sorted(OUT.glob('[ABC]_*.json'))]
assert len(rows)==9,len(rows)
for r in rows:
 reg=r['regression'];r['regression']['max_abs_diff']=max(abs(reg[k]-reg['expected'][m]) for k,m in [('recomputed_parent','node_acc'),('recomputed_reach','reach_acc'),('recomputed_FS','joint_graph_acc')])
 print(r['group'],r['seed'],r['parent'], 'regression',r['regression']['max_abs_diff'])
fig,axs=plt.subplots(3,3,figsize=(13,10))
for ax,r in zip(axs.flat,rows):
 errors=[x['parent_errors'] for x in r['graphs']];ax.hist(errors,bins=range(0,130,4));ax.set_title(f"{r['group']} seed {r['seed']}");ax.set_xlabel('Parent errors per graph');ax.set_ylabel('Graph count')
fig.tight_layout();fig.savefig(OUT/'parent_error_histograms.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(13,10))
for ax,r in zip(axs.flat,rows):
 for degree in sorted(set(x['degree'] for x in r['graphs'])):
  z=[x['parent_errors'] for x in r['graphs'] if x['degree']==degree];ax.scatter(degree,statistics.mean(z),s=len(z)*1.5,alpha=.6)
 ax.set_title(f"{r['group']} seed {r['seed']}");ax.set_xlabel('Source degree (no self loop)');ax.set_ylabel('Mean parent errors')
fig.tight_layout();fig.savefig(OUT/'source_degree_errors.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(13,10))
for ax,r in zip(axs.flat,rows):
 ts=sorted(map(int,r['curves']))
 for field in ['parent','reach','joint','terminal_FS']:
  v=[r['curves'][str(t)][field] for t in ts];ax.plot(ts,[a/b if b else float('nan') for a,b in v],label=field)
 ax.set_title(f"{r['group']} seed {r['seed']}");ax.set_ylim(0,1.05);ax.set_xlabel('Recurrence');ax.legend(fontsize=6)
fig.tight_layout();fig.savefig(OUT/'state_curves.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(13,10))
for ax,r in zip(axs.flat,rows):
 ts=range(1,13)
 for field in ['WC','CW','WW']:
  ax.plot(list(ts),[r['curves'][str(t)]['node_transition'][field]/(1024*128) for t in ts],label=field)
 ax.set_title(f"{r['group']} seed {r['seed']}");ax.legend(fontsize=7);ax.set_xlabel('Recurrence');ax.set_ylabel('Fraction of all nodes')
fig.tight_layout();fig.savefig(OUT/'transition_curves.png',dpi=150);plt.close(fig)
lines=['# BFS ABC 终态与逐轮诊断（只读）','', '测试：固定test_n128，1024图/seed。主预算固定4轮；额外0–12轮仅诊断，不用于选模。所有节点时刻状态准确率与该时刻hint比较，终态FS始终与最终输出比较。','', '## 各seed parent诊断','', '|组|seed|源parent %|可达非源parent %|第一层parent %|平均错误数/图|零parent错误图|回归最大差|','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
 def rate(k):
  a,b=r['parent'][k];return f'{100*a/b:.3f}' if b else 'NA'
 errs=[x['parent_errors'] for x in r['graphs']]
 lines.append(f"|{r['group']}|{r['seed']}|{rate('source')}|{rate('non_source')}|{rate('depth_1')}|{statistics.mean(errs):.3f}|{errs.count(0)}/1024|{r['regression']['max_abs_diff']:.6g}|")
lines+=['','所有n128测试节点均可达，因此unreachable分母为0，正确率为NA，不能报告100%。第一层parent指d=1节点在正式终态预算t=4的准确率，不是第一轮扩展召回。','', '## 分深度与系统性错误','', '|组/seed|depth0 %|depth1 %|depth2 %|depth3 %|错误中的self数|非边数|合法替代parent数|','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
 vals=[]
 for k in range(4):
  a,b=r['parent'][f'depth_{k}'];vals.append(f'{100*a/b:.3f}' if b else 'NA')
 sums=[sum(x[k] for x in r['graphs']) for k in ['self_errors','nonedge_errors','legal_alternative_errors']]
 lines.append('|'+f"{r['group']}/{r['seed']}|"+'|'.join(vals+list(map(str,sums)))+'|')
lines+=['','上述错误类型未声明互斥，不能简单相加。源度数图显示关联而非因果；数据只有dmax=2/3，不能据此推断深度OOD。逐图记录及完整计数保存在同目录JSON中。','', '## 自由状态干预（探索性64图，不替代全量测试）','', '使用真实自由递归状态，在t=1/2注入；候选是与训练一致的当轮新增访问节点。B及A对照使用同一离散parent/reach替换函数；C使用训练的RMS比例hidden Gaussian噪声sigma=.1。候选抽样率.5对应训练，.1为独立强度对照；为测干预效果，强制启用批污染，不能与训练5%批启用的总体风险等同。C这里改变的是候选率，不是sigma。','', '|组/seed|协议|原本整状态正确且实际受损图数|4步恢复率 %|匹配clean保持率 %|','|---|---|---:|---:|---:|']
for r in rows:
 for k,v in r['recovery'].items():
  den=v['eligible'];a=f"{v['damaged'][-1]/den*100:.2f}" if den else 'NA';b=f"{v['clean'][-1]/den*100:.2f}" if den else 'NA'
  lines.append(f"|{r['group']}/{r['seed']}|{k}|{den}|{a}|{b}|")
lines+=['','分母为0代表没有可用于条件恢复评测的正确且受损图，不是恢复率0。hidden实际变化不保证语义字段即刻变化；两者不可混称。逐轮WC/CW/WW是对各时刻正确轨迹的比较，不是检测模块证据。','', '保持原输入可用的干预不能分离利用状态修复与持续重算。没有做输入移除/状态重置等配对因果干预，不能宣称真正Self-Correction已被证实。']
(OUT/'PARENT_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
