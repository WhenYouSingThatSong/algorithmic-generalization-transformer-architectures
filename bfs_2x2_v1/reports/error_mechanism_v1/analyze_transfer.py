from analyze_probes import *
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

def main():
    rows=[];nuisance=[]
    for group in ['C','D']:
        for seed in [42,1234,2025]:
            for n in [32,128]:
                src=ROOT/'raw'/f'{group}_{seed}_n{n}_fit.npz'
                if not src.exists():continue
                a=read(src)
                dests=[(seed,128)] if n==32 else []
                if seed==42:dests.extend([(1234,n),(2025,n)])
                dests.append((seed,n))
                for ds,dn in dests:
                    dst=ROOT/'raw'/f'{group}_{ds}_n{dn}_evaluation.npz'
                    if not dst.exists():continue
                    b=read(dst)
                    for li in [0,1]:
                        ya,ma=labels(a,li,'current_parent_valid');yb,mb=labels(b,li,'current_parent_valid')
                        for si,site in enumerate(a['sites']):
                            for combined in [False,True]:
                                x=a['activations'][:,li,si];xx=b['activations'][:,li,si]
                                if combined:x=np.concatenate([a['features'][:,li],x],1);xx=np.concatenate([b['features'][:,li],xx],1)
                                pp,_=fit_predict(x[ma],ya[ma],[xx],'logistic');p=pp[0]
                                rows.append(dict(group=group,train_seed=seed,test_seed=ds,train_n=n,test_n=dn,loop=li+5,feature=str(site)+('+baseline' if combined else ''),train_source=src.name,test_source=dst.name,**metrics(yb[mb],p[mb])))
                            if (ds,dn)==(seed,n):
                                for ni,name in [(0,'parent_identity'),(4,'target_degree'),(5,'parent_degree'),(6,'target_depth'),(14,'perturbation_norm')]:
                                    scale=StandardScaler();x=scale.fit_transform(a['activations'][ma,li,si]);xx=scale.transform(b['activations'][mb,li,si]);yy=a['features'][ma,li,ni];model=Ridge(alpha=1.).fit(x,yy);truth=b['features'][mb,li,ni];pred=model.predict(xx)
                                    nuisance.append(dict(group=group,seed=seed,n=n,loop=li+5,site=site,target=name,r2=r2_score(truth,pred) if np.std(truth)>0 else np.nan,count=len(truth),source=dst.name))
    pd.DataFrame(rows).to_csv(ROOT/'PROBE_TRANSFER_RESULTS.csv',index=False,na_rep='NA');pd.DataFrame(nuisance).to_csv(ROOT/'NUISANCE_PROBE_RESULTS.csv',index=False,na_rep='NA')
    print('TRANSFER_DONE',len(rows),len(nuisance),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
