from analyze_probes import *

def main():
    df=pd.read_csv(ROOT/'ERROR_PROBE_RESULTS.csv');rows=[];selected={};rng=np.random.default_rng(99123)
    base=df[(df.method=='logistic')&(df.feature=='baseline_all')&(df.subset=='all_nonpending')]
    for group in ['C','D']:
        dev=df[(df.group==group)&(df.split=='development')&(df.target=='current_parent_valid')&(df.loop==5)&(df.method=='logistic')&(df.subset=='all_nonpending')]
        scores={}
        for site in ['layer_0','layer_1','layer_2','layer_3','z']:
            a=dev[dev.feature==site+'+baseline'];b=dev[dev.feature=='baseline_all'];m=a.merge(b,on=['group','seed','n','loop'],suffixes=('_hidden','_baseline'));scores[site]=float((m.auroc_hidden-m.auroc_baseline).mean())
        site=max(scores,key=lambda s:scores[s] if np.isfinite(scores[s]) else -999);selected[group]=dict(site=site,loop=5,criterion='mean development incremental AUROC across seeds and sizes',development_scores=scores)
        for seed in [42,1234,2025]:
            for n in [32,128]:
                raw=ROOT/'raw'/f'{group}_{seed}_n{n}_evaluation.npz';pred=ROOT/'probe_parts'/f'{group}_{seed}_n{n}.npz'
                if not raw.exists() or not pred.exists():continue
                d=read(raw);p=read(pred);y,mask=labels(d,0,'current_parent_valid');pa=p[f'0|current_parent_valid|{site}+baseline|logistic|2'];pb=p['0|current_parent_valid|baseline_all|logistic|2'];graphs=np.unique(d['graph_index']);boot=[]
                for _ in range(500):
                    draw=rng.choice(graphs,len(graphs),replace=True);idx=np.concatenate([np.flatnonzero((d['graph_index']==g)&mask) for g in draw])
                    if len(np.unique(y[idx]))==2:boot.append(roc_auc_score(y[idx],pa[idx])-roc_auc_score(y[idx],pb[idx]))
                rows.append(dict(group=group,seed=seed,n=n,site=site,loop=5,baseline_auroc=roc_auc_score(y[mask],pb[mask]),combined_auroc=roc_auc_score(y[mask],pa[mask]),incremental_auroc=roc_auc_score(y[mask],pa[mask])-roc_auc_score(y[mask],pb[mask]),bootstrap_lo=np.quantile(boot,.025),bootstrap_hi=np.quantile(boot,.975),graphs=len(graphs),rows=int(mask.sum()),source=raw.name))
    (ROOT/'DEVELOPMENT_LAYER_SELECTION.json').write_text(json.dumps(selected,indent=2));pd.DataFrame(rows).to_csv(ROOT/'PROBE_INCREMENTAL_AUDIT.csv',index=False,na_rep='NA')
    # Seed means and sample SD; different targets/splits/subsets never share a denominator.
    df.groupby(['group','n','loop','target','feature','method','split','subset']).agg(seed_count=('seed','nunique'),defined_auroc_seed_count=('auroc','count'),auroc_mean=('auroc','mean'),auroc_sample_sd=('auroc','std'),brier_mean=('brier','mean'),brier_sample_sd=('brier','std')).reset_index().to_csv(ROOT/'PROBE_SEED_COMPARISON.csv',index=False,na_rep='NA')
    print('PROBE_SUMMARY_DONE',selected,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
