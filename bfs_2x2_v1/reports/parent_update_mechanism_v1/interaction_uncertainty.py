from analyze_phase8 import *
def main():
    rows=[];rng=np.random.default_rng(882001)
    for f in sorted((ROOT/'raw').glob('*_AB.npz')):
        group,seed,ns,split,_=f.stem.split('_');d=read(f);meta=json.loads(str(d['metadata']));lookup={(m['condition'],m['method']):i for i,m in enumerate(meta)}
        for loop in range(5,13):
            k=loop-4
            for metric in ['parent_changed','target_valid','initial_identity_retention']:
                def values(c,m):
                    i=lookup[c,m]
                    if metric=='target_valid':return d['target_valid'][i,:,k].astype(float)
                    if metric=='parent_changed':return (d['target_parent'][i,:,k]!=d['target_parent'][i,:,k-1]).astype(float)
                    return (d['target_parent'][i,:,k]==d['target_parent'][i,:,0]).astype(float)
                for m in ['parent_read_off','edge_parent_off','all_parent_off','available_feedback_off','matched_parent_hidden']:
                    for clean,dirty in [('canonical','invalid_distance'),('alternative','invalid_distance'),('canonical','invalid_nonedge'),('alternative','invalid_nonedge'),('alternative','counterfactual'),('alternative','placebo')]:
                        a=values(clean,m)-values(clean,'parent_only');b=values(dirty,m)-values(dirty,'parent_only');eff=effects(b,a,np.ones(len(a),bool),rng)
                        rows.append(dict(group=group,seed=int(seed),n=int(ns[1:]),split=split,loop=loop,metric=metric,intervention=m,reference_condition=clean,comparison_condition=dirty,reference_effect=float(a.mean()),comparison_effect=float(b.mean()),interaction=eff['paired_difference'],ci_low=eff['ci_low'],ci_high=eff['ci_high'],graph_denominator=len(a),source=f.name,interpretation='state4 condition contrast; not identified correctness variable'))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'CORRECTNESS_PATH_INTERACTIONS.csv',index=False,na_rep='NA');df.groupby(['group','n','split','loop','metric','intervention','reference_condition','comparison_condition']).agg(seed_count=('seed','nunique'),mean_interaction=('interaction','mean'),sample_sd=('interaction','std')).reset_index().to_csv(ROOT/'INTERACTION_SEED_COMPARISON.csv',index=False,na_rep='NA');print('INTERACTION_INTERVALS',len(df),flush=True)
if __name__=='__main__':main()
