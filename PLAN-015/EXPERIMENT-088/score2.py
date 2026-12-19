from base import *
import torch
torch.set_num_threads(5)
torch.set_grad_enabled(False)
def report():
    E=tables['events']
    for keys in ['task seed','task']:
        for g,S in groups(E,keys.split()):
            hit=[r for r in S if r['eligible']]
            vals=dict(task=g['task'],seed=g.get('seed','all'),N=len(S),eligible=len(hit),graphs=len(set(z['gid'] for z in hit)))
            for arm in ['hold','fix','normal','sham','both']:
                # hold: old child is right, changed parent is wrong; fix: opposite.
                if arm not in S[0]:continue
                for subset,label in [(S,'all'),(hit,'eligible')]:
                    z=[r for r in subset if r.get(arm+'_valid',1)]
                    put('arms',task=vals['task'],seed=vals['seed'],arm=arm,subset=label,N=len(z),
                        old=sum(e[arm]==e['old'] for e in z),new=sum(e[arm]==e['new'] for e in z),
                        other=sum(e[arm] not in (e['new'],e['old']) for e in z))
            def classify(r):
                a,b=r['hold'],r['fix'];old,new=r['old'],r['new']
                return {(old,new):'select',(new,old):'reverse',(old,old):'stay',(new,new):'follow'}.get((a,b),'other')
            for label,Z in [('any',hit),('normal_pass',[r for r in hit if r['normal']==r['old'] and r['normal2']==r['new']])]:
                c=Counter(classify(r) for r in Z)
                put('paired',**vals,subset=label,n=len(Z),**{k:c[k] for k in ['select','reverse','stay','follow','other']},
                    changed=sum(e['hold']!=e['fix'] for e in Z),
                    u_correct_both=sum(e['uhold']==e['uold'] and e['ufix']==e['unew'] for e in Z),
                    mean_target_prob_change=np.mean([e['pfix']-e['phold'] for e in Z]) if Z else '')
    flush()
