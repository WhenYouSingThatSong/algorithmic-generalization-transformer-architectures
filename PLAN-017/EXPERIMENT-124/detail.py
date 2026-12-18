"""Generate 124's tabulated results from the small archive. No torch."""
from archive import check, HERE, ARMS, SEEDS, read
import csv
from collections import Counter


def parse(file):
    with (HERE/file).open() as f:
        for r in csv.DictReader(f):
            yield {k:int(v) if v.isnumeric() else v for k,v in r.items()}


def sum_rows(table,**options):
    g=Counter()
    for row in table:
        if all(row[k]==v for k,v in options.items()):
            g.update({k:v for k,v in row.items() if type(v)==int})
    assert g['n']>0
    return g


def line(*values):
    print('| '+' | '.join(map(str,values))+' |')


def header(*labels):
    print()
    line(*labels)
    line(*['---']*len(labels))


def fraction(n,d):
    return f'{n}/{d}' if d else '—'


def render():
    scores=list(parse('counts.csv'))
    pairs=list(parse('pairs.csv'))
    names=dict(initial='初始',ordinary='普通',hold='保持',semantic='保持加异值')
    for row in scores+pairs:
        row.update(horizon='long' if row['T']==62 else 'short',waiting=row['w']>0)
    print('# 124 · 逐底座配对计数')
    print()
    print('末式与长链按题数计。丢失的分母是预计完成轮 s 已经读对的题数。晚到的分母是 s 还未读对的题数。曾对后丢失从 s 起观察，按区间里至少一次读对的题数计。每行依次列初始、普通、保持、保持加异值。')
    header('种子','训练','实际改变数字 / 计划','注入前错','注入后错','峰值梯度范数','用时秒','旧权重逐张量相同')
    for r in read('archive.json')['trains']:
        line(r['seed'],names[r['arm']],fraction(r['value_changed'],1489),r['before_wrong'],r['after_wrong'],
             round(r['peak_grad'],4),round(r['seconds'],1),{None:'—',True:'是',False:'否'}[r['exact_historical']])
    for split,title in [('new','独立留出题'),('seen','旧题探索')]:
        print('\n## '+title)
        for h in ('short','long'):
            print('\n### '+('10、18、34 轮' if h=='short' else '62 轮，超过历史评估上限'))
            seeds=SEEDS if split=='new' else (2026,)
            for wait in (False,True):
                print('\n**'+('有等待' if wait else '零等待')+'，两版合计**')
                header('种子','模型','题数','末式对','长链对','按时对','取用前对','按时对后丢失','晚到','曾对后丢失')
                for seed in seeds:
                    for arm in ARMS:
                        v=sum_rows(scores,split=split,seed=seed,horizon=h,waiting=wait,model=arm)
                        line(seed,names[arm],v['n'],v['z'],v['long'],v['start'],v['use'],
                             fraction(v['lost'],v['start']) if wait else '—',
                             fraction(v['late'],v['n']-v['start']) if wait else '—',
                             fraction(v['any_lost'],v['ever']) if wait else '—')
            print('\n**有等待，按同题分解**')
            print('\n对比按前者到后者。独对与独错以后一组为准。同对后丢失按 s 时双方都对的子集，长链同对只用取用前两组长链末端都正确的题。最后一列要求两边按时正确且长链同对，统计一边丢失且末式错、另一边没丢且末式对的题。')
            header('种子','对比','末式独对 / 独错','长链独对 / 独错','同对后丢失，前→后 / 分母','长链同对时末式对，前→后 / 分母','少丢且答对 / 反向')
            for seed in seeds:
                for arm,prior in zip(ARMS[1:],ARMS):
                    p=sum_rows(pairs,split=split,seed=seed,horizon=h,waiting=True,model=arm)
                    line(seed,names[prior]+'→'+names[arm],f"{p['z_gain']} / {p['z_cost']}",
                         f"{p['long_gain']} / {p['long_cost']}",
                         f"{p['lost_ref']}→{p['lost_cur']} / {p['start_both']}",
                         f"{p['z_ref']}→{p['z_cur']} / {p['long_both']}",
                         f"{p['rescued']} / {p['harmed']}")
            print('\n**两个题型的末式答对题数**')
            header('种子','版本','等待','题数','初始','普通','保持','保持加异值')
            for seed in seeds:
                for version in ('base','equal'):
                    for w in (False,True):
                        g=[sum_rows(scores,split=split,seed=seed,horizon=h,version=version,waiting=w,model=m) for m in ARMS]
                        line(seed,'原版' if version=='base' else '同值','有' if w else '无',g[0]['n'],*[v['z'] for v in g])


if __name__=='__main__':
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): check(False)
    with (HERE/'逐底座.md').open('x',encoding='utf8',newline='') as f:
        with contextlib.redirect_stdout(f): render()
