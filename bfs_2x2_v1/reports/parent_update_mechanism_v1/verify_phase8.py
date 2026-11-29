"""Model-independent audit of saved intervention outcomes and cache semantics."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
def load(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def main():
    rows=[]
    for f in sorted((ROOT/'raw').glob('*_AB.npz'))+sorted((ROOT/'raw').glob('*_C.npz')):
        group,seed,ns,split,exp=f.stem.split('_');d=load(f);data=load(ROOT/'data'/f'{ns}_{split}.npz');meta=json.loads(str(d['metadata']));g=len(data['target']);n=int(ns[1:]);dist=data['distance'];gi=np.arange(g)[:,None];ni=np.arange(n)[None,:];tar=data['target'];by={}
        for i,m in enumerate(meta):
            key=m['condition'] if exp=='AB' and m['condition'] in ['counterfactual','placebo'] else 'adj';a=data[key]
            if exp=='AB' and m['method'] not in ['normal_feedback','hidden_only','hidden_identity_sham']:
                expected=m['condition'] in ['canonical','alternative','placebo'];assert (d['target_parent_valid'][i,:,0]==expected).all();assert (d['target_valid'][i,:,0]==expected).all()
            if exp=='C' and m['condition']!='natural':
                expected=m['condition'] in ['canonical','alternative'];assert (d['target_valid'][i,:,0]==expected).all()
            for k in range(9):
                p=d['parent'][i,:,k];r=d['reach'][i,:,k];pv=np.where(dist>0,a[gi,ni,p]&(dist[gi,p]+1==dist),p==ni);joint=pv&(r==(dist>=0));assert np.array_equal(pv,d['node_parent_valid'][i,:,k]);assert np.array_equal(joint,d['node_valid'][i,:,k]);assert np.array_equal(joint.all(1),d['graph_fs'][i,:,k]);assert np.array_equal(pv[np.arange(g),tar],d['target_parent_valid'][i,:,k])
                # Independently walk each target's saved chain, including Reach at
                # every visited node; this is stricter than local Parent validity.
                walk=tar.copy();chain_ok=np.ones(g,dtype=bool)
                for _ in range(int(dist.max())+1):
                    chain_ok &= joint[np.arange(g),walk]
                    walk=p[np.arange(g),walk]
                chain_ok &= walk==data['source']
                assert np.array_equal(chain_ok,d['target_chain'][i,:,k])
            if exp=='C':
                by[m['condition'],m['policy'],m['scope'],m['mode']]=i
                cache=d['cache_mask'][i];old=d['parent'][i,:,:-1];new=d['parent'][i,:,1:];assert np.array_equal(old[cache],new[cache]),(f.name,m,'cached ID changed')
                if m['policy']=='oracle':assert not (cache&~d['node_parent_valid'][i,:,:-1]).any()
                if m['scope']=='graph':assert (cache==cache[:,:,:1]).all()
                if m['policy']=='cache':assert cache.all()
                if m['policy']=='update':assert not cache.any()
        if exp=='C':
            for cond in ['natural','canonical','alternative','invalid_distance','invalid_nonedge']:
                for mode in ['feedback','readout']:
                    x=by[cond,'cache','node',mode];y=by[cond,'cache','graph',mode];assert np.array_equal(d['parent'][x],d['parent'][y]);assert np.array_equal(d['parent_logits'][x],d['parent_logits'][y])
                base=by[cond,'update','all','normal']
                for m,i in [(m,i) for i,m in enumerate(meta) if m['condition']==cond and m['mode']=='readout']:assert np.array_equal(d['parent_logits'][base],d['parent_logits'][i])
                gate=json.loads((ROOT/'gates'/f'{group}_{seed}_{ns}.json').read_text())
                if gate['threshold']>1:
                    for i,m in enumerate(meta):
                        if m['condition']==cond and m['policy']=='learned':
                            assert not d['cache_mask'][i].any();assert np.array_equal(d['parent'][base],d['parent'][i]);assert np.allclose(d['parent_logits'][base],d['parent_logits'][i],atol=1e-5,rtol=0)
        else:
            lookup={(m['condition'],m['method']):i for i,m in enumerate(meta)}
            for c in ['canonical','alternative','invalid_distance','invalid_nonedge']:
                a=d['hidden_perturb_norm'][lookup[c,'matched_parent_hidden']];b=d['hidden_perturb_norm'][lookup[c,'hidden_equal_norm_random']];assert np.allclose(a,b,rtol=2e-5,atol=1e-6)
        assert np.isfinite(d['parent_logits']).all()
        rows.append(dict(source=f.name,graphs=g,cases=len(meta),independent_semantics=True,cache_scope_and_identity_pass=exp=='C',finite_logits=True))
    (ROOT/'INDEPENDENT_RESULT_AUDIT.json').write_text(json.dumps(rows,indent=2));print('INDEPENDENT_AUDIT_PASSED',len(rows),'cohort files',flush=True)
if __name__=='__main__':main()
