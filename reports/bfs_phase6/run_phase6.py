"""Isolated inference wrapper. Frozen weights; controlled intervention paths only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='1';os.environ['JAX_PLATFORMS']='cpu';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,csv,hashlib,importlib.util
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');OUT=ROOT/'reports/bfs_phase6'
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT)]
from clrs_bfs_aligned import Model,batch
spec=importlib.util.spec_from_file_location('phase5',ROOT/'reports/bfs_phase5/evaluate_phase5.py');p5=importlib.util.module_from_spec(spec);spec.loader.exec_module(p5)

def clone(st):return tuple(x.clone() for x in st)
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def wrapper(m,b,state,mode='normal',donor=None,child=None):
    p,r,h=state;adj,s,pos=b['adj'],b['s'],b['pos'];n=s.shape[-1]
    eye=torch.eye(n,device=s.device)[None].expand(len(s),-1,-1);deg=adj.sum(-1).clamp_min(1)
    ss=torch.zeros_like(s) if mode=='static_off' else s
    dd=torch.zeros_like(deg) if mode=='static_off' else deg/n
    base=m.node(torch.stack((ss,pos,r,dd,p.diagonal(dim1=-2,dim2=-1)),-1))
    graphread=adj@base/deg[...,None]
    if mode=='static_off':graphread=torch.zeros_like(graphread)
    pread=p@base
    if mode=='parent_read_off':pread=torch.zeros_like(pread)
    if mode=='patch_read':pread=donor['pread']
    inp=m.input(torch.cat((base,graphread,pread,r[...,None],ss[...,None]),-1))
    if m.group=='C' and mode!='hidden_off':inp=inp+m.hidden_input(h)
    z=m.enc(inp)
    if mode=='patch_z':
        z=z.clone();z[torch.arange(len(s),device=s.device),child]=donor['z'][torch.arange(len(s),device=s.device),child]
    pl=m.q(z)@m.k(z).transpose(-1,-2)/m.hidden**.5
    edgeadj=torch.zeros_like(adj) if mode=='static_off' else adj
    pl=pl+m.edge_bias(torch.stack((edgeadj,eye,p),-1)).squeeze(-1);rl=m.reach_head(z).squeeze(-1)
    ns=(pl.softmax(-1),rl.sigmoid(),z) if m.group=='C' else (F.one_hot(pl.argmax(-1),n).float(),(rl>0).float(),torch.zeros_like(z))
    return pl,rl,ns,dict(pread=pread,z=z,inp=inp)

def obs(st,a,d,gt,truth):
    p=st[0].argmax(-1).cpu().numpy();r=(st[1]>.5).cpu().numpy()
    valid=p5.validity(p,a,d);reach=r==truth;exact=(p==gt)&reach
    gi=np.arange(len(p))[:,None];cur=p.copy();hit=d[gi,cur]==0
    for _ in range(p.shape[-1]):cur=p[gi,cur];hit|=d[gi,cur]==0
    chain=valid&np.where(d>0,hit,True)
    return dict(p=p,r=r,valid=valid,reach=reach,local=valid&reach,parent_chain=chain,chain=chain&reach,exact=exact,
        exact_fs=exact.all(1),semantic_fs=(valid&reach).all(1))

@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True);raw=OUT/'raw_v2';raw.mkdir(exist_ok=False)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('medium');torch.cuda.set_per_process_memory_fraction(.08)
    source_paths=[ROOT/'experiments/clrs_bfs_aligned.py',ROOT/'experiments/clrs_bfs_v2.py',ROOT/'Simtransformer/simtransformer/model_base.py']
    manifest={'seed':6062026,'selection':{},'hashes':{str(p):p5.sha(p) for p in source_paths},'runs':[]}
    datasets={}
    for n in [32,64,128]:
        path=ROOT/f'runs/bfs_paper_aligned_data/test_n{n}.pt';data=torch.load(path,weights_only=True)['data'];a=data['adj'].numpy()>0;d=p5.distances(a,data['s'].numpy())
        ids=np.flatnonzero((d>=2).any(1))[:32 if n==128 else 16];v=np.array([np.flatnonzero(d[i]>=2)[0] for i in ids]);u=data['out'].numpy()[ids,v]
        assert (d[ids,u]>0).all();manifest['hashes'][str(path)]=p5.sha(path)
        manifest['selection'][n]=dict(graph_ids=ids.tolist(),child=v.tolist(),upstream=u.tolist())
        datasets[n]=(data,ids,u,v)
    (OUT/'manifest_initial.json').write_text(json.dumps(manifest,indent=2))
    for g in 'ABC':
      for seed in [42,1234,2025]:
        path=ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{seed}/last.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['epoch']==100 and ck['config']['group']==g and ck['config']['seed']==seed
        m=Model(g);m.load_state_dict(ck['model'],strict=True);m.eval().cuda();manifest['hashes'][str(path)]=p5.sha(path)
        for n,(data,ids,uu,vv) in datasets.items():
            traces=[];vectors=[];vec_keys=[];checks=[];saved_p=[];saved_r=[]
            historical=np.load(ROOT/f'reports/bfs_phase5/raw/{g}_{seed}_n{n}.npz')
            for start in range(0,len(ids),16):
                chosen=ids[start:start+16];u=uu[start:start+16];v=vv[start:start+16];I=np.arange(len(chosen));ti=torch.arange(len(chosen),device='cuda');tu=torch.tensor(u,device='cuda');tv=torch.tensor(v,device='cuda')
                b=batch(data,torch.tensor(chosen),torch.device('cuda'));a=b['adj'].cpu().numpy()>0;d=p5.distances(a,b['s'].cpu().numpy());gt=b['out'].cpu().numpy();truth=b['final_reach'].cpu().numpy()>.5
                state=m.initial(b)
                for t in range(1,5):
                    pl,rl,nxt=m.step(b,state);wp,wr,ws,_=wrapper(m,b,state)
                    assert torch.equal(pl,wp) and torch.equal(rl,wr) and all(torch.equal(x,y) for x,y in zip(nxt,ws)),'wrapper regression'
                    assert np.array_equal(pl.argmax(-1).cpu(),historical['parent'][t-1,chosen]) and np.array_equal((rl>0).cpu(),historical['reach'][t-1,chosen]),'Phase5 regression'
                    state=nxt
                natural=clone(state)
                def paired(kind):
                    st=list(clone(natural));p,r,h=st
                    for target,bad in [(tu,kind in ['B','D']),(tv,kind in ['C','D','pending'])]:
                        dest=target if bad else b['out'][ti,target]
                        p[ti,target]=F.one_hot(dest,n).float();r[ti,target]=1
                    if kind=='pending':r[ti,tv]=0
                    return tuple(st)
                # Donor trajectories and activations are synchronous; clean patches are identity controls.
                donors={}
                for tag,st in [('natural',natural),('paired',paired('A'))]:
                    states=[clone(st)];acts=[]
                    for k in range(8):
                        pl,rl,st,act=wrapper(m,b,st);states.append(clone(st));acts.append({key:val.clone() for key,val in act.items()})
                    donors[tag]=(states,acts)
                settings=[('natural_clean','natural','normal'),('natural_bad_child','natural_bad','normal')]+[(f'paired_{x}',x,'normal') for x in ['A','B','C','D','pending']]
                for mode in ['static_off','parent_read_off','hidden_off','patch_read','patch_z']:
                    settings += [(f'{mode}_clean','A',mode),(f'{mode}_dirty','D',mode)]
                settings += [('hidden_noise','noise','normal'),('hidden_noise_patch','noise','patch_hidden'),('hidden_patch_clean','natural','patch_hidden'),('restart','restart','normal')]
                for name,initial,mode in settings:
                    st=clone(natural) if initial in ['natural','natural_bad','noise'] else (m.initial(b) if initial=='restart' else paired(initial))
                    if initial=='natural_bad':st[0][ti,tv]=F.one_hot(tv,n).float()
                    if initial=='noise':
                        gen=torch.Generator(device='cuda').manual_seed(6062026+seed+n+start)
                        h=st[2];scale=h.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
                        noise=torch.randn(h.shape,generator=gen,device='cuda')*scale*.1
                        mask=torch.zeros_like(st[1]);mask[ti,tu]=1;mask[ti,tv]=1;h.add_(noise*mask[...,None])
                    initialobs=obs(st,a,d,gt,truth);refobs=obs(natural,a,d,gt,truth)
                    changedp=(st[0]!=natural[0]).any(-1).cpu().numpy();changedr=(st[1]!=natural[1]).cpu().numpy();changedh=(st[2]!=natural[2]).any(-1).cpu().numpy()
                    horizon=12 if initial=='restart' else 8
                    att=[]
                    def hook(module,args,output):
                        ap=output[1]['attn_prob'];att.append(ap[ti,:,tv,tu].mean(1).cpu().numpy())
                    handles=[mod.register_forward_hook(hook) for mod in m.enc.modules() if mod.__class__.__name__=='MultiHeadAttentionDeBERTa']
                    prev=initialobs
                    for k in range(horizon+1):
                        inpst=st;before=prev;patch=False;act=None
                        if k:
                            if mode=='patch_hidden' and k==2:
                                st=list(clone(st));clean=donors['natural'][0][k-1][2];st[2][ti,tu]=clean[ti,tu];st[2][ti,tv]=clean[ti,tv];st=tuple(st);patch=True
                            att.clear();usemode=mode
                            if mode in ['patch_hidden','patch_read','patch_z']:
                                usemode=mode if mode!='patch_hidden' and k==1 else 'normal'
                            pl,rl,st,act=wrapper(m,b,st,usemode,donors['paired'][1][k-1] if k<=8 else None,tv)
                            probs=pl.softmax(-1);top=pl.topk(2,-1).values;entropy=-(probs*probs.clamp_min(1e-30).log()).sum(-1)
                            now=obs(st,a,d,gt,truth)
                            confidence=probs[ti,tv].max(-1).values.cpu().numpy();margin=(top[ti,tv,0]-top[ti,tv,1]).cpu().numpy();ent=entropy[ti,tv].cpu().numpy()
                        else:now=initialobs
                        for i,gid in enumerate(chosen):
                            pnode=int(now['p'][i,v[i]]);oldnode=int(before['p'][i,v[i]])
                            rec=dict(model=g,seed=seed,scale=n,graph_id=int(gid),upstream=int(u[i]),child=int(v[i]),condition=name,step=k,global_loop=(k if initial=='restart' else 4+k),restart=int(initial=='restart'),
                                child_parent=pnode,child_reach=int(now['r'][i,v[i]]),child_parent_valid=int(now['valid'][i,v[i]]),child_reach_valid=int(now['reach'][i,v[i]]),child_local_valid=int(now['local'][i,v[i]]),child_chain_valid=int(now['chain'][i,v[i]]),child_parent_chain_valid=int(now['parent_chain'][i,v[i]]),child_exact=int(now['exact'][i,v[i]]),
                                upstream_local_valid=int(now['local'][i,u[i]]),exact_fs=int(now['exact_fs'][i]),semantic_fs=int(now['semantic_fs'][i]),
                                exact_parent_accuracy=float((now['p'][i]==gt[i]).mean()),semantic_parent_accuracy=float(now['valid'][i,d[i]>0].mean()),reach_accuracy=float(now['reach'][i].mean()),joint_node_accuracy=float(now['exact'][i].mean()),semantic_joint_node_accuracy=float(now['local'][i].mean()),
                                invalid_parent_count=int((~now['valid'][i]).sum()),invalid_reach_count=int((~now['reach'][i]).sum()),invalid_chain_count=int((now['valid'][i]&~now['chain'][i]&now['reach'][i]).sum()),invalid_parent_chain_count=int(((d[i]>0)&~now['parent_chain'][i]).sum()),
                                initial_child_valid=int(initialobs['local'][i,v[i]]),initial_child_chain_valid=int(initialobs['chain'][i,v[i]]),natural_child_valid=int(refobs['local'][i,v[i]]),
                                parent_changed=int(k>0 and pnode!=oldnode),reach_changed=int(k>0 and now['r'][i,v[i]]!=before['r'][i,v[i]]),
                                invalid_to_valid=int(k>0 and not before['local'][i,v[i]] and now['local'][i,v[i]]),valid_to_invalid=int(k>0 and before['local'][i,v[i]] and not now['local'][i,v[i]]),
                                valid_to_valid=int(k>0 and before['local'][i,v[i]] and now['local'][i,v[i]]),invalid_to_invalid=int(k>0 and not before['local'][i,v[i]] and not now['local'][i,v[i]]),
                                actual_parent_fields_changed=int(changedp[i].sum()),actual_reach_fields_changed=int(changedr[i].sum()),actual_hidden_nodes_changed=int(changedh[i].sum()),actual_parent_change_rate=float(changedp[i].mean()),
                                candidate_probability=float(confidence[i]) if k else None,logit_margin=float(margin[i]) if k else None,entropy=float(ent[i]) if k else None,
                                candidate_reach_probability=float(rl.sigmoid()[i,v[i]]) if k else None,read_parent_mass_on_upstream=float(inpst[0][i,v[i],u[i]]),
                                attention_child_to_upstream=float(np.mean([z[i] for z in att])) if k else None,
                                hidden_rms=float(st[2][i,v[i]].square().mean().sqrt()),read_activation_rms=float(act['pread'][i,v[i]].square().mean().sqrt()) if k else None,
                                z_rms=float(act['z'][i,v[i]].square().mean().sqrt()) if k else None,
                                parent_tensor_l1=float((st[0][i,v[i]]-inpst[0][i,v[i]]).abs().sum()) if k else None,
                                hidden_patch_applied=int(patch))
                            traces.append(rec);saved_p.append(now['p'][i].astype(np.int16));saved_r.append(now['r'][i])
                            # Actual activation vectors for four fixed graphs, all models/conditions/loops.
                            if k and start==0 and i<4:
                                vec_keys.append([name,int(gid),k]);vectors.append(torch.stack((act['pread'][i,v[i]],act['z'][i,v[i]],st[2][i,v[i]])).cpu().numpy())
                        prev=now
                    for h in handles:h.remove()
                    # Negative/identity controls and natural trajectory preserve baseline inference.
                    if name=='natural_clean':
                        assert np.array_equal(now['p'],historical['parent'][11,chosen]) and np.array_equal(now['r'],historical['reach'][11,chosen])
                    if name in ['patch_read_clean','patch_z_clean','hidden_patch_clean']:
                        donor=donors['natural' if name=='hidden_patch_clean' else 'paired'][0][-1]
                        assert all(torch.equal(x,y) for x,y in zip(st,donor)),name
                    if g in 'AB' and name in ['hidden_noise','hidden_noise_patch']:
                        assert np.array_equal(now['p'],historical['parent'][11,chosen])
                checks.append(dict(graph_ids=chosen.tolist(),wrapper_exact=True,phase5_decoded_exact=True,identity_patch=True))
            write_csv(raw/f'{g}_{seed}_n{n}_trace.csv',traces)
            np.savez_compressed(raw/f'{g}_{seed}_n{n}_predictions.npz',parent=np.array(saved_p),reach=np.array(saved_r))
            # All previous scalar fields must exactly reproduce the first pass.
            with (OUT/'raw'/f'{g}_{seed}_n{n}_trace.csv').open(encoding='utf-8-sig') as f:previous=list(csv.DictReader(f))
            assert len(previous)==len(traces)
            for old,new in zip(previous,traces):
                for field,value in old.items():assert value==('' if new[field] is None else str(new[field])),(g,seed,n,field)
            np.savez_compressed(raw/f'{g}_{seed}_n{n}_activations.npz',vectors=np.array(vectors),keys=np.array(vec_keys,dtype=str),channels=np.array(['parent_read','encoder_z','hidden_feedback']))
            (raw/f'{g}_{seed}_n{n}_checks.json').write_text(json.dumps(checks,indent=2))
            manifest['runs'].append(dict(model=g,seed=seed,n=n,graphs=len(ids),rows=len(traces)))
            (OUT/'progress.json').write_text(json.dumps(manifest,indent=2));print('DONE',g,seed,n,len(traces),flush=True)
        del m,ck;torch.cuda.empty_cache()
    for p,h in manifest['hashes'].items():assert p5.sha(p)==h,p
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2));print('PHASE6 INFERENCE COMPLETE',flush=True)

if __name__=='__main__':main()
