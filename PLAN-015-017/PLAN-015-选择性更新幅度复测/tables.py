from check import *
log=[]
def write(s=''):log.append(s)
def pct(n,d):return f'{100*n/d:.1f}%' if d else '—'
def at(mode,scope,kind,split=None,sign=0,seed=0):
    return table(mode,scope,kind,'both hold update second follow keep twoTrue twoMatch' if mode=='pair' else 'correct follow keep two second twoTrue',sign,split,seed)
def basic(rows,metric='both'):
    write('| 绝对差 | 次数 | '+ ' | '.join(arms)+' |')
    write('|---:|---:|---:|---:|---:|---:|---:|')
    for d in sorted(rows):
        r=rows[d]
        write(f"| {d} | {r['C']['N']} | "+' | '.join(str(r[a][metric])+' ('+pct(r[a][metric],r[a]['N'])+')' for a in arms)+' |')
    write()
def paired(scope,kind='edge',split=None,sign=0):
    rows=at('pair',scope,kind,split,sign)
    basic(rows)
    write('| 绝对差 | 模型 | 应保留时正确 | 应更新时正确 | 两题都给旧值 | 两题都给新值 | 第二轮双对 | 精确两步双对 |')
    write('|---:|---|---:|---:|---:|---:|---:|---:|')
    for d in sorted(rows):
        for a in arms:
            q=rows[d][a]
            write(f'| {d} | {a} | '+' | '.join(str(q[k])+'/'+str(q['N']) for k in ('hold','update','keep','follow','second','twoTrue'))+' |')
    write()
def seedtable(split=None):
    write('| 种子 | 每档次数 | C | TF-C | D1 | D2 | D3 |')
    write('|---:|---:|---:|---:|---:|---:|---:|')
    for s in seeds:
        rows=at('pair','match4','edge',split,0,s)
        if not rows:continue
        write(f"| {s} | {rows[1]['C']['N']} | "+' | '.join(' → '.join(str(rows[d][a]['both']) for d in range(1,5)) for a in arms)+' |')
    write()
if __name__=='__main__':
    audit()
    write('# 选择性更新幅度复测 · 分表')
    write()
    write('C 为常规训练，TF-C 在训练时始终接收正确的显式字段。D1、D2、D3 的区别见复测报告。表内均为自由运行，绝对差指上游距离变动的幅度。')
    write()
    write('## 1　局部已稳定，同位置比较')
    write()
    write('只计五组都能在同一张图、同一节点、同一轮、同一方向测全 1 至 4 的配对。每个表头的次数为每档分母，模型列为干预后第一轮双对次数和比例。种子表按 1 → 2 → 3 → 4 列出各档双对次数。跨图汇总按配对计数，包含同图不同方向及种子的重复观测。')
    write()
    for code,name in [(None,'合计'),('test_id','同分布图'),('sparse','随机稀疏图'),('depth20','深度 20 图')]:
        write('### '+name);write()
        paired('match4',split=code);seedtable(code)
    for s,label in [(-1,'建议距离下调'),(1,'建议距离上调')]:
        write('### '+label+'，合并三类图');write()
        paired('match4',sign=s)
    write('## 2　改变样本筛选条件');write()
    write('### 各档独立筛选五组共同合格的位置');write()
    paired('common')
    write('### 同一位置测全 1 至 4，并要求干预前完整两跳内读数都正确');write()
    paired('full4')
    write('### 仅比较 1 至 3，同位置');write()
    basic(at('pair','match3','edge'))
    write('## 3　改接一条入边，单列幅度 5');write()
    write('另选图和位置。两题中上游的最优前驱不同，边权也可能变化。');write()
    paired('common','rewire')
    for code,name in [('test_id','同分布图'),('sparse','随机稀疏图'),('depth20','深度 20 图')]:
        write('### '+name);write();basic(at('pair','common','rewire',code))
    write('## 4　计算中，按原题当轮真值评分');write()
    write('只做单题，供体来自同一张图中另一个节点。每个方向分别筛选。首表固定位置测全五档，次表在各档独立筛选。两类表都要求五组在干预前两跳内及供体读数正确、未干预时下一轮本点答对。');write()
    for kind,n in [('update','下一轮应当下调'),('hold','下一轮保持、再下一轮下调')]:
        for sign,label in [(-1,'上游低报'),(1,'上游高报')]:
            write('### '+n+'，'+label);write()
            for scope,t in [('match5','同位置五档'),('common','各档独立筛选')]:
                rows=at('active',scope,kind,sign=sign)
                write('**'+t+'**');write()
                if not rows:write('无共同样本。');write();continue
                basic(rows,'correct')
                write('| 绝对差 | 精确两步答对原题 | C 吻合一步 | D1 吻合一步 | D2 吻合一步 | D3 吻合一步 |')
                write('|---:|---:|---:|---:|---:|---:|')
                for d in sorted(rows):
                    q=rows[d]
                    assert len({r['twoTrue'] for r in q.values()})==1
                    write(f"| {d} | {q['C']['twoTrue']}/{q['C']['N']} | "+' | '.join(str(q[a]['follow'])+'/'+str(q[a]['N']) for a in ('C','D1','D2','D3'))+' |')
                write()
    (p/'分表.md').write_text('\n'.join(log)+'\n',encoding='utf8')
