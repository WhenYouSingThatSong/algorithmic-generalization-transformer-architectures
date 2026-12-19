"""Same FR trajectories, training split & ridge, score only erroneous held-out positions. Keep missing reach separate."""
from observe import *
import observe
def fit_wrong(tab,X,U,sm):
    ref=here/'obs01'/out.name
    k=tasks.pop(0)
    check=pd.read_csv(ref/(k+'-probe.csv'))
    with np.load(ref/(k+'-raw.npz')) as f:
        for col in ['p','y','t','g','v','b','f','moved']:
            assert np.array_equal(f[col][f['sample']],tab[col].to_numpy())
    rows=[]
    y=tab.y.to_numpy();p=tab.p.to_numpy()
    G=tab.g.to_numpy();i=G%5!=0;j=~i
    for kind,A in [('fields',X),('h',U),('both',None)]:
        def part(m):
            return (A[m] if A is not None else np.column_stack([X[m],U[m]])).astype(np.float32)
        z=part(i);mu=z.mean(0);std=np.maximum(z.std(0),1e-4)
        z-=mu;z/=std
        b0=float(y[i].mean())
        w=np.linalg.solve((z.T@z).astype(float)+np.eye(z.shape[1])*(len(z)*.001),z.T@(y[i].astype(np.float32)-b0))
        del z
        yhat=(part(j)-mu)@(w/std)+b0
        truth=y[j];pr=p[j];miss=pr<0
        record=check[(check.kind==kind)&(check.label=='truth')].iloc[0]
        assert int(np.sum(np.rint(yhat)==truth))==record.hit and abs(np.mean(np.abs(yhat-truth))-record.mae)<1e-6
        for label,q in [('wrong_dist',(truth!=pr)&~miss),('miss',miss),('correct',truth==pr)]:
            r=dict(kind=kind,subset=label,n=q.sum(),ng=np.unique(G[j][q]).size,hit=(np.rint(yhat[q])==truth[q]).sum(),
               closer=(np.abs(yhat[q]-truth[q])<np.abs(pr[q]-truth[q])).sum() if label!='miss' else None,
               sae=np.abs(yhat[q]-truth[q]).sum(),base_sae=np.abs(pr[q]-truth[q]).sum() if label!='miss' else None)
            rows.append(r)
    return pd.DataFrame(rows)
tasks=tasks.copy()
observe.fit=fit_wrong
run(step,'miss')
