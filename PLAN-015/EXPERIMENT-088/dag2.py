from score2 import *
sys.path.insert(0,'tools/c_hard_graphs')
from recovery_graphs import family
from research_probes import encode,decoded
from runtime import Runtime
for seed in (42,1234):
    spec=json.loads(Path('docs/records/2026-11-20/inline-rebinding/rebinding-identity.json').read_text())['models'][f'C_s{seed}']['model']
    assert spec['family']=='C' and 'epoch=143-' in spec['path']
    spec['path']='tmp/'+spec['path'].split('/tmp/')[1]
    rt=Runtime(spec,'cpu')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(5)
    put('weights',seed=seed,path=spec['path'],sha=spec['sha256'],config=spec['config'])
    for gid in range(12,36):
        graphs,spine=family(gid,32,4)
        x=encode(rt,graphs[:3])
        h=rt.init(x)
        nodes=graphs[0]['nodes']
        pos=[n['pos'] for n in nodes]
        y=np.array([[n['truth'] for n in G['nodes']] for G in graphs[:3]])
        assert (y[0,spine]==y[1,spine]).all() and (y[0,spine]!=y[2,spine]).all()
        assert all([n['pos'] for n in G['nodes']]==pos for G in graphs[:3])
        put('inputs',seed=seed,gid=gid,sha=hashlib.sha256(x.numpy().tobytes()).hexdigest())
        for r in range(1,7):
            h,z,_=rt.forward(h)
            d=decoded(z,pos)
            for j,v in enumerate(spine[1:]):
                if r!=j+1:continue
                u=spine[j]
                parents=nodes[v]['parents']
                assert u in parents and nodes[v]['depth']==r
                valid=(d[0,parents,3].numpy()==y[0,parents]).all()
                put('on_time',seed=seed,gid=gid,v=v,stage=r,parents_ok=int(valid),before=int(d[0,v,3]),truth=y[0,v],
                    after=int(decoded(rt.forward(h)[1],pos)[0,v,3]))
        # t=6 all four spine edges past due. Swap the entire definition hidden, never the decoded integer.
        assert torch.equal(d,rt.decode(h)[:,pos,:4])
        good=((d[:,:,:3]==x[:,pos,:3]).all(2).numpy()&(d[:,:,3].numpy()==y))
        for j,v in enumerate(spine[1:]):
            u=spine[j];par=nodes[v]['parents'];need=sorted(set([u,v]+par+nodes[u]['parents']))
            a=h[0].clone();a[pos[u]]=h[2,pos[u]]
            b=h[2].clone();b[pos[v]]=h[0,pos[v]]
            sh=h[0].clone();sh[pos[u]]=h[1,pos[u]]
            both=a.clone();both[pos[v]]=h[2,pos[v]]
            # C takes no external graph. Re-use identical states under two nominal truths as an impossibility control.
            V=torch.stack([a,b,h[0],h[2],sh,a.clone(),both])
            assert torch.equal(V[0,pos[u]],V[1,pos[u]]) and torch.equal(V[0,pos[v]],V[1,pos[v]])
            z=rt.forward(V)[1]
            ans=decoded(z,pos)[:,:,3].numpy()
            assert torch.equal(z[3][0],z[3][5])
            p=z[3][:,pos[v]].softmax(-1)[:,y[2,v]].numpy()
            put('events',task='DAG',seed=seed,gid=gid,u=u,v=v,stage=j+1,old=y[0,v],new=y[2,v],uold=y[0,u],unew=y[2,u],
                eligible=int(good[[0,2]][:,need].all()),hold=ans[0,v],fix=ans[1,v],normal=ans[2,v],normal2=ans[3,v],
                sham=ans[4,v],sham_valid=int(good[1,u]),both=ans[6,v],uhold=ans[0,u],ufix=ans[1,u],phold=p[0],pfix=p[1])
    print('DAG',seed,flush=True)
report()
