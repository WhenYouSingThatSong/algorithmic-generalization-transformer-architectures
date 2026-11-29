from analyze_results import *
def main():
    rows=[];rng=np.random.default_rng(412)
    for group in ['C','D']:
        for seed in [42,1234,2025]:
            for n in [32,128]:
                p=ROOT/'raw'/f'{group}_{seed}_n{n}_true_first_freeze.npz'
                if not p.exists():continue
                d=read(p);baseline=d['graph_fs'][0];initial=baseline[:,4];end=baseline[:,12]
                for i,delay in enumerate(d['delays']):
                    name='natural_from_initial' if delay<0 else f'oracle_true_first_correct_delay{delay}'
                    for loop in range(5,13):
                        for key in ['graph_fs','target_valid','target_chain']:
                            for stratum,eligible in [('all',np.ones(8,bool)),('unperturbed_graph_valid_at4',initial),('unperturbed_valid4_invalid12',initial&~end)]:
                                v=d[key][i,:,loop].astype(float);bv=d[key][0,:,loop].astype(float)
                                rows.append(dict(group=group,seed=seed,n=n,kind='reuse_true_first_oracle',intervention=name,oracle_assisted=bool(delay>0),stratum=stratum,loop=loop,metric=key,source=p.name,raw_intervention_index=i,**countrow(v,eligible),**paired(v,bv,eligible,rng),baseline_numerator=int(bv[eligible].sum())))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'STATE_REUSE_FIRST_CORRECT.csv',index=False,na_rep='NA')
    main=ROOT/'STATE_REUSE_RESULTS.csv';prior=pd.read_csv(main);prior=prior[prior.kind!='reuse_true_first_oracle'];pd.concat([prior,df],ignore_index=True).to_csv(main,index=False,na_rep='NA')
    print('TRUE_FIRST_ANALYZED',len(df),flush=True)
if __name__=='__main__':main()
