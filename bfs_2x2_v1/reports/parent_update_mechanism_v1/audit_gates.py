import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
rows=[];weights=[];rng=np.random.default_rng(8028)
features=['parent_max_probability','parent_top2_margin','normalized_parent_entropy','node_reach','parent_reach','node_is_source','parent_is_source','parent_is_self','parent_edge_exists','node_degree_fraction','parent_degree_fraction','node_adjacent_to_source','parent_adjacent_to_source','neighbor_mean_reach','previous_parent_changed','loop_fraction']
for f in sorted((ROOT/'gates').glob('*.json')):
    g=json.loads(f.read_text());group,seed,ns=f.stem.split('_');p=ROOT/'raw'/f'{f.stem}_pilot_samples.npz'
    for i,name in enumerate(features):weights.append(dict(group=group,seed=int(seed),n=int(ns[1:]),feature=name,standardized_coefficient=g['coef'][i],fit_mean=g['mean'][i],fit_scale=g['scale'][i],intercept=g['intercept']))
    with np.load(p) as z:x=z['x'];y=z['y'];ids=z['graph_index']
    score=1/(1+np.exp(-np.clip(((x-g['mean'])/g['scale'])@g['coef']+g['intercept'],-50,50)));cache=score>=g['threshold'];inv=~y;clusters=np.unique(ids);counts=np.array([[(cache&inv&(ids==i)).sum(),(inv&(ids==i)).sum()] for i in clusters]);draw=counts[rng.integers(len(clusters),size=(1000,len(clusters)))].sum(1);ratios=draw[:,0]/np.maximum(draw[:,1],1);lo,hi=np.quantile(ratios,[.025,.975])
    rows.append(dict(group=group,seed=int(seed),n=int(ns[1:]),threshold=g['threshold'],fit_rows=g['fit_rows'],fit_positive=g['fit_positive'],pilot_rows=len(y),pilot_invalid=int(inv.sum()),pilot_false_cache=int((cache&inv).sum()),pilot_false_cache_rate=float((cache&inv).sum()/inv.sum()) if inv.any() else np.nan,pilot_cluster_ci_low=lo,pilot_cluster_ci_high=hi,pilot_valid_cache=int((cache&y).sum()),pilot_valid=int(y.sum()),pilot_auc=g['development_auc'],pilot_brier=g['development_brier'],source=p.name,selection_caveat='CI conditional on selected threshold; no formal false-cache guarantee'))
pd.DataFrame(rows).to_csv(ROOT/'LEARNED_GATE_AUDIT.csv',index=False,na_rep='NA');pd.DataFrame(weights).to_csv(ROOT/'LEARNED_GATE_FEATURES.csv',index=False);print('GATES_AUDITED',len(rows),flush=True)
