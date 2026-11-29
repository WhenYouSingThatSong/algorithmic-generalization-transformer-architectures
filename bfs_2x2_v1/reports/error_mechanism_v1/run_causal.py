"""Prespecified site interventions; no fitted or purported correctness subspace."""
from run_experiments import *

@torch.no_grad()
def rollout(m,b,start,d,ids,interventions=None,reuse=None,hist=None,capture_full=False):
    state=clone(start);t=d['target'][ids];g=len(ids);ix=torch.arange(g);tt=torch.tensor(t);hook=Hooks(m,t,True,interventions,capture_full)
    measures=[measure(state,b,d['distance'][ids],t)];logits=[];frozen=None
    first_correct=np.where(measures[0]['target_valid'],4,99);oracle_saved=torch.zeros_like(start[2][ix,tt]);oracle_frozen=np.zeros(g,bool)
    for loop in range(5,13):
        if reuse and reuse.startswith('oracle_delay'):
            delay=int(reuse.replace('oracle_delay',''));due=(first_correct+delay==loop-1)&~oracle_frozen
            oracle_saved[due]=state[2][ix,tt][due];oracle_frozen|=due
            state=clone(state);state[2][ix[oracle_frozen],tt[oracle_frozen]]=oracle_saved[oracle_frozen]
        if reuse=='parent_freeze':
            state=clone(state);state[0][ix,tt]=start[0][ix,tt]
        if reuse=='hidden_freeze':
            state=clone(state);state[2][ix,tt]=start[2][ix,tt]
        if reuse=='hidden_swap2' and loop==5:
            state=clone(state);state[2][ix,tt]=hist[2][2][ix,tt]
        if reuse and reuse.startswith('delay'):
            freeze_loop=int(reuse[5:])
            if loop==freeze_loop+1:frozen=state[2][ix,tt].clone()
            if frozen is not None:
                state=clone(state);state[2][ix,tt]=frozen
        if reuse=='feedback_reset' and loop==5:state=m.initial(b)
        hook.loop=loop;out=m.step(b,state);state=m.feedback(*out)
        logits.append(out[0][ix,tt].numpy().copy());display=clone(state)
        if reuse=='output_cache':display[0][ix,tt]=start[0][ix,tt]
        if reuse=='output_cache_all_parent':display=(start[0].clone(),display[1],display[2])
        measures.append(measure(display,b,d['distance'][ids],t))
        newly=(first_correct==99)&measures[-1]['target_valid'];first_correct[newly]=loop
    hook.close()
    result={k:np.stack([x[k] for x in measures],1) for k in measures[0]};result['parent_logits']=np.stack(logits,1)
    return result,hook.saved

@torch.no_grad()
def causal_pilot(m,group,seed,n):
    path=ROOT/'raw'/f'{group}_{seed}_n{n}_causal.npz'
    if path.exists():return
    d=dataset(n,'evaluation');ids=np.arange(8);b=batch(d,ids);hist,_=natural(m,b);rng=np.random.default_rng(81234+n+seed)
    starts={c:inject(hist[4],d,ids,c) for c in CONDITIONS[:4]};starts['natural']=hist[4]
    results=[];metas=[];captures={}
    def add(kind,name,recipient,ints=None,reuse=None):
        r,s=rollout(m,b,starts[recipient],d,ids,ints,reuse,hist,capture_full=(kind=='baseline'));results.append(r);metas.append(dict(kind=kind,name=name,recipient=recipient,interventions=[{k:v for k,v in i.items() if k!='value'} for i in (ints or [])],reuse=reuse));return s
    for c in starts:captures[c]=add('baseline','no_intervention',c)
    # Identity changes within each validity class are negative controls.
    pairs=[('invalid_distance','canonical'),('canonical','invalid_distance'),('alternative','canonical'),('invalid_distance','invalid_nonedge')]
    for site,loop in [('parent_read',5),('layer_1',5),('layer_1_attention',5),('hidden_feedback',6)]:
        for recipient,donor in pairs:
            val=captures[donor][site,loop];base=captures[recipient][site,loop]
            add('interchange',f'{site}_L{loop}_{donor}_to_{recipient}',recipient,[dict(site=site,loop=loop,mode='patch',value=val)])
            if recipient in ['invalid_distance','canonical']:
                delta=val-base;noise=rng.normal(size=delta.shape);noise*=np.linalg.norm(delta,axis=1,keepdims=True)/np.linalg.norm(noise,axis=1,keepdims=True)
                add('interchange',f'{site}_L{loop}_equal_norm_random_from_{donor}',recipient,[dict(site=site,loop=loop,mode='delta',value=noise)])
                add('interchange',f'{site}_L{loop}_shuffled_donor_from_{donor}',recipient,[dict(site=site,loop=loop,mode='patch',value=np.roll(val,1,axis=0))])
                add('interchange',f'{site}_L{loop}_wrong_node_from_{donor}',recipient,[dict(site=site,loop=loop,mode='patch',value=val,nodes=d['random_node'][ids].tolist())])
    for recipient in ['canonical','alternative','invalid_distance','invalid_nonedge']:
        for site in ['parent_read','all_parent_routes','hidden_feedback']:
            # all_parent_routes removes direct explicit parent inputs globally; hidden may retain history.
            add('path',site+'_off_L5',recipient,[dict(site=site,loop=5,mode='zero')])
        add('path','read_off_then_clean_layer1_restore',recipient,[dict(site='parent_read',loop=5,mode='zero'),dict(site='layer_1',loop=5,mode='patch',value=captures['canonical']['layer_1',5])])
        # Matched recipient-layer restoration isolates parent read effect up to layer1, holding other branches fixed.
        add('path','read_off_then_recipient_layer1_restore',recipient,[dict(site='parent_read',loop=5,mode='zero'),dict(site='layer_1',loop=5,mode='patch',value=captures[recipient]['layer_1',5])])
        add('path','output_cache',recipient,reuse='output_cache')
        add('path','feedback_reset',recipient,reuse='feedback_reset')
        # Two-pass receiver patch: manipulate parent-read at source, then pass only its
        # target layer1 output to an otherwise clean recipient layer1 tensor.
        hh=Hooks(m,d['target'][ids],True,[dict(site='parent_read',loop=5,mode='zero')],True);hh.loop=5;m.step(b,starts[recipient]);hh.close()
        receiver=captures[recipient]['layer_1',5,'full'].copy();receiver[np.arange(len(ids)),d['target'][ids]]=hh.saved['layer_1',5]
        add('path','read_off_effect_via_target_layer1_other_nodes_clamped',recipient,[dict(site='layer_1',loop=5,mode='patch',value=receiver,all_nodes=True)])
        add('path','full_recipient_layer1_identity_control',recipient,[dict(site='layer_1',loop=5,mode='patch',value=captures[recipient]['layer_1',5,'full'],all_nodes=True)])
    for reuse in ['output_cache','output_cache_all_parent','parent_freeze','hidden_freeze','hidden_swap2','delay5','delay6','delay8','oracle_delay1','oracle_delay2','oracle_delay4']:
        add('reuse',reuse,'natural',reuse=reuse)
    arrays={k:np.stack([r[k] for r in results]) for k in results[0]};arrays['metadata']=np.array(json.dumps(metas));arrays['graph_index']=ids;arrays['target']=d['target'][ids]
    np.savez_compressed(path,**arrays);print('CAUSAL_DONE',group,seed,n,len(metas),flush=True)
