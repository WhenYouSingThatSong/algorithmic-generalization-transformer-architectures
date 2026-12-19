"""Local verification of transferred summaries, seven-seed tables and matched contrasts."""
from measure import *
from statistics import mean,median
from collections import defaultdict
from itertools import product
SEEDS=(7,42,1234,2024,2025,2026,7777)
ARMS='A C0 C D1 D2 D3 TF-A TF-C'.split()
SPLITS='id idb0 depth20 depth32 depth48 depth52 depth64 sparse sparse64 sparse128 sparse256 sparse512 sparse512b0 degree6 degree10 width12 width16 width24 joint32 low high'.split()
def readfile(name):
    with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def parse(rows,keys):
    d={}
    for r in rows:
        k=tuple(r.pop(a) for a in keys.split())
        assert k not in d
        d[k]={a:int(b) for a,b in r.items()}
    return d
def bounds():
    hashes=json.loads((ROOT/'verified.json').read_text())
    assert len(hashes)==56 and len(set(hashes.values()))==56
    for r in readfile('../PLAN-015-隐藏态机制分析/obs01-review/model.csv'):
        assert hashes[r['arm']+'_'+r['seed']]==r['sha']
    for a in ('A','C0','TF-A','TF-C'):
        for sd in SEEDS:
            cell=a.split('-')[-1]+'-cls';tf=a.startswith('TF-')
            q=ROOT.parent/'cross-round-information-contract'/'PLAN-014'
            case=(q/'results-followup-s1'/('tf-eval' if tf else 'frozen')/f'{cell}-s{sd}' if sd in (42,1234)
                else q/'results-extra-frozen-s1'/f'{"tf" if tf else "clean"}-{cell}-s{sd}')
            meta=json.loads((case/'done.json').read_text(encoding='utf-8'))
            assert hashes[f'{a}_{sd}']==meta['checkpoint']['sha256']
    raw=parse(readfile('counts.csv'),'arm seed split subset');assert len(raw)==56*24
    for name in SPLITS:
        for sample in (['all','seen'] if name in ('depth52','sparse128','sparse512') else ['all']):
            expected=Counter()
            for k,s,h,b,v,z,gap,ext in refs(name):
                if sample=='seen' and z.max()>133:continue
                y=np.insert(np.vstack([z,np.tile(z[-1],(ext,1))]),s,b,axis=1)
                expected.update(calc((k,s,h,b,v,z,gap,ext),y.clip(max=143)))
            for a,sd in product(ARMS,SEEDS):
                r=raw[a,str(sd),name,sample]
                for col in 'graphs n dec rev long_n unseen oov gap0 gap1 gap2'.split():
                    assert r[col]==expected[col],(name,col)
                assert r['anchor']+r['gain_to_H']-r['lose_to_H']==r['H']==sum(r['gapok'+k] for k in '012')
                assert r['H12']==r['H']+r['gained']-r['lost']
                assert r['gained']<=r['everback']<=r['n']-r['H']
                assert r['steady']+r['everlost']==r['H'] and r['lost']<=r['everlost']
                assert r['hit']+r['miss']<=r['dec'] and r['dec']-r['hit']>=r['oov']
    return raw
def pct(t,n):return 100*t/n if n else float('nan')
def rates(r):
    d={k:pct(r[k],r['n']) for k in 'first anchor H H1 H5 H12'.split()}
    d.update({k:pct(r[k],r['long_n']) for k in 'long_H long_H12 long_H50 long_H100'.split()})
    for col,f,n in [('cumulative','hit','dec'),('revision','revok','rev'),('kept','kept','pre_hold'),('lost_after_H','lost','H'),('everlost','everlost','H'),('gained_after_H','gained',None),('everback','everback',None),('lost_before_H','lose_to_H','anchor'),('break_after_anchor','start_break','anchor')]+[(f'margin{i}',f'gapok{i}',f'gap{i}') for i in range(3)]:
        d[col]=pct(r[f],r[n] if n else r['n']-r['H'])
    return d
def tabs(raw):
    G={k:rates(v) for k,v in raw.items()}
    sums=[];pairs=[];details=[]
    for split in SPLITS:
        for q in ('all','seen'):
            if ('C','7',split,q) not in G:continue
            for a in ARMS:
                rr=[G[a,str(sd),split,q] for sd in SEEDS];z=dict(arm=a,split=split,subset=q)
                for sd,r in zip(SEEDS,rr):details.append(dict(**z,seed=sd,**r))
                for k in rr[0]:
                    v=[r[k] for r in rr if np.isfinite(r[k])]
                    z[k]=round(mean(v),5) if len(v)==7 else ''
                sums.append(z)
            for a,b in [('D1','C'),('D2','C'),('D3','C'),('D3','D1'),('C','C0'),('C','A'),('TF-C','C'),('TF-A','A')]:
                for metric in ('cumulative','first','anchor','H','H12','long_H100','revision','kept','everlost','lost_before_H'):
                    t=[G[a,str(sd),split,q][metric]-G[b,str(sd),split,q][metric] for sd in SEEDS]
                    if not np.all(np.isfinite(t)):continue
                    pairs.append(dict(split=split,subset=q,contrast=a+'-'+b,metric=metric,mean=round(mean(t),5),median=round(median(t),5),up=sum(x>0 for x in t),tie=t.count(0),down=sum(x<0 for x in t),**{str(sd):round(x,5) for sd,x in zip(SEEDS,t)}))
    write('rates.csv',details);write('means.csv',sums);write('paired_delta.csv',pairs)
    return G
def report(G):
    lines=['# 远距外推 · 全部行为表','', '各格为同一划分上七种子的等权平均正确率（%）。A、C0、C 是离散、软显式和软显式加隐藏态三组常规模型。D1、D2、D3 均保留隐藏态，注错后监督不同。TF-A 和 TF-C 全程显式教师强制训练，此处同样自由运行。','',
        '同一图的源点和填充不计。前八图为额外展开子集。depth64 中间真值越界，整行只作压力测试。low、high 取候选池按事前规则排序的两端。seen 仅取全部真值在 0–133 的图。所有模型复用相同样本。','']
    def table(metric,title):
        lines.extend(['## '+title,'','| 测试集 | '+' | '.join(ARMS)+' |','|---|'+'---:|'*8])
        for k in SPLITS:
            for q in ['all','seen']:
                if ('A','7',k,q) not in G:continue
                row=[mean(G[a,str(sd),k,q][metric] for sd in SEEDS) for a in ARMS]
                lines.append('| '+k+(' (seen)' if q=='seen' else '')+' | '+' | '.join(f'{x:.2f}' for x in row)+' |')
        lines.append('')
    for m,title in [('cumulative','第 1 轮至 H，参考已可达的节点轮次'),('first','节点首次可达'),('anchor','节点参考距离首次达到终值'),('H','全图首次不再变化 H'),('H12','再多算 12 轮'),('long_H','长窗子集在 H'),('long_H12','长窗子集在 H+12'),('long_H50','长窗子集在 H+50'),('long_H100','长窗子集在 H+100')]:table(m,title)
    (ROOT/'全表.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':report(tabs(bounds()))
