from summarize import *
R=readfile('shared.csv')
cs={(r['split'],r['seed'],r['arm']):{k:int(v) for k,v in list(r.items())[4:]} for r in readfile('counts.csv') if r['subset']=='all'}
for r in R:
 k=r['split'],r['seed'],r['arm'];o=cs[k]
 for a in list(r)[3:]:r[a]=int(r[a])
 assert r['H']==o['H'] and r['long_H100']==o['long_H100'] and r['long_H']==o['long_H'] and r['nodes']==o['n']
 r.update(o)
 assert r['long_H100']==r['long_H']+r['long_gain']-r['long_loss']
 assert 0<=r['unbroken_H']<=r['held_H']<=r['n_shared_right'] and r['same_back_H']<=r['n_same']<=r['n_shared_wrong']
splits=list(dict.fromkeys(r['split'] for r in R))
D=['C','D1','D2','D3']
def rows(s,a):return [r for r in R if r['split']==s and r['arm']==a]
def x(s,a,k,n='n'):
 def ratio(r):return 100*r[k]/r[n] if r[n]>0 else np.nan
 return np.array([ratio(r) for r in rows(s,a)])
def rate(s,a,k,n='n'):
 g=rows(s,a);den=sum(r[n] for r in g);return 100*sum(r[k] for r in g)/den if den else np.nan
def m(s,a,k,n='n'):return mean(x(s,a,k,n))
def change(s,a,k,n='n',b='C'):return x(s,a,k,n)-x(s,b,k,n)
def score(d):return f'{mean(d):+.2f}({(d>0).sum()})'
M=readfile('matched.csv')
rr={(r['split'],r['seed'],r['arm']):r for r in R}
p={}
for z in M:
 k,s,a,t=[z[x] for x in ['split','seed','arm','cohort']]
 v=[int(z[x]) for x in ['n','C','D']]
 n,c,d=v
 assert 0<=c<=n and 0<=d<=n
 p[k,s,a,t]=np.array(v)
 if t in ['four_right','four_wrong','four_same']:
  m0,m1={'four_right':('n_shared_right','unbroken_H'),'four_wrong':('n_shared_wrong','back_H'),'four_same':('n_same','same_back_H')}[t]
  assert n==rr[k,s,a][m0] and c==rr[k,s,'C'][m1] and d==rr[k,s,a][m1]
for k,s,a,t in p:
 if t=='same_wrong':assert (p[k,s,a,t]==p[k,s,a,'same_missed']+p[k,s,a,'same_distance']).all()
def comp(k,a,t):
 mat=np.stack([p[k,str(s),a,t] for s in SEEDS])
 n,c,d=mat.sum(0)
 return f'{n} {100*c/max(n,1):.1f}/{100*d/max(n,1):.1f} ({sum(mat[:,2]>mat[:,1])}/{sum(mat[:,0]>0)})'

assert len(rr)==len(R)==728 and len(p)==len(M)==3276
for k,s,a,t in p:
 if t=='four_right':
  assert p[k,s,a,t][0]==rr[k,s,'C']['n_shared_right']
  assert p[k,s,a,'four_wrong'][0]==rr[k,s,'C']['n_shared_wrong']
  assert p[k,s,a,'four_same'][0]==rr[k,s,'C']['n_same']
  assert np.all(p[k,s,a,'both_right']>=p[k,s,a,t])
  assert np.all(p[k,s,a,'both_wrong']>=p[k,s,a,'same_wrong'])
for s in splits:
 for a in ARMS:
  assert [int(r['seed']) for r in rows(s,a)]==list(SEEDS)
  for r in rows(s,a):
   assert r['graphs_H_win']+r['graphs_H_tie']<=r['graphs']
   assert r['graphs_100_win']+r['graphs_100_tie']<=8
   assert r['unbroken_H']<=r['anchor']-r['lose_to_H']
grid=['# 八类权重逐种子复核','','单位为非源节点准确率（%）。每个划分先列全图 H，再列事先选定的前八图从 H 到 H+100 的变化（百分点）。H 按图确定。最后三列为同种子下 D1、D2、D3 各自减去 C。变化表的最后三列比较两组从 H 到 H+100 的变化量。正数可对应掉分较少或提高较多。','']
for s in splits:
 grid+=['## '+s,'']
 for long in (False,True):
  grid+=['**前八图从 H 到 H+100 的变化**' if long else '**全体图在 H 的准确率**','',
    '| 种子 | '+' | '.join(ARMS)+' | D1−C | D2−C | D3−C |','|---|'+'---:|'*11]
  vs=np.stack([x(s,a,'long_H100','long_n')-x(s,a,'long_H','long_n') if long else x(s,a,'H') for a in ARMS],axis=1)
  table=np.column_stack([vs,vs[:,3:6]-vs[:,[2]]])
  for seed,values in zip([*SEEDS,'均值'],[*table,table.mean(axis=0)]):
   grid.append(f'| {seed} | '+' | '.join(f'{v:+.2f}' if long or j>=8 else f'{v:.2f}' for j,v in enumerate(values))+' |')
  grid+=['']
(ROOT/'逐种子复核.md').write_text('\n'.join(grid),encoding='utf8')
print('OK',len(R),len(p))
