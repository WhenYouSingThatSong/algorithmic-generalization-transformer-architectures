"""Independent state-transition audit. Reads frozen snapshot; no model inference."""
import csv,io,json,hashlib,itertools,statistics,zipfile
from collections import deque,defaultdict,Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
F='bfs_2x2_v1/reports/formal_test_v1'
P='reports/bfs_steering_v1'
CAPS=['2L256','4L384'];SEEDS=[42,1234,2025];NS=[32,64,128]
ARCHIVE=None;MANIFEST=None;SOURCE={}

def raw(name):return ARCHIVE.read(name)
def js(name):return json.loads(raw(name))
def arrays(name):
    with np.load(io.BytesIO(raw(name)),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def source(name):return str(Path(MANIFEST['root'])/name).replace('\\','/')
def ratio(a,b):return float(a/b) if b else None
def pct(v):return 'NA' if v is None else f'{100*v:.2f}%'
def fraction(a,b):return f'{a}/{b} = {pct(ratio(a,b))}'
def write(name,rows):
    rows=list(rows)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:'NA' if v is None else v for k,v in r.items()})
def text(name,s):(OUT/name).write_text(s,encoding='utf-8')
def stats(xs):
    xs=[float(x) for x in xs if x is not None]
    return (statistics.mean(xs) if xs else None,statistics.stdev(xs) if len(xs)>1 else None,len(xs))

def counts(a,b):
    a=np.asarray(a,bool);b=np.asarray(b,bool)
    return from_counts(int((~a&b).sum()),int((a&b).sum()),int((a&~b).sum()),int((~a&~b).sum()))
def from_counts(iv,vv,vi,ii):
    n=iv+vv+vi+ii;nv=vv+vi;ni=iv+ii
    r=dict(IV=iv,VV=vv,VI=vi,II=ii,total=n,initial_invalid=ni,initial_valid=nv,
           final_valid=iv+vv,recovery_rate=ratio(iv,ni),retention_rate=ratio(vv,nv),regression_rate=ratio(vi,nv),
           initial_valid_rate=ratio(nv,n),final_valid_rate=ratio(iv+vv,n),net_valid_change=iv-vi,
           net_valid_change_rate=ratio(iv-vi,n))
    for k in ['IV','VV','VI','II']:r[k+'_fraction_total']=ratio(r[k],n)
    for k in ['recovery_rate','retention_rate','regression_rate']:
        r[k.replace('_rate','_percent')]=None if r[k] is None else r[k]*100
    return r

def bfs(adj,s):
    d=np.full(len(adj),-1,dtype=np.int16);d[s]=0;q=deque([int(s)])
    while q:
        u=q.popleft()
        for v in np.flatnonzero(adj[u]):
            if d[v]<0:d[v]=d[u]+1;q.append(int(v))
    return d

def validity(parent,reach,adj,dist):
    g,n=parent.shape;gi=np.arange(g)[:,None];ni=np.arange(n)[None,:]
    bounds=(parent>=0)&(parent<n);safe=np.clip(parent,0,n-1)
    edge=adj[gi,safe,ni];pd=dist[gi,safe]
    local=bounds&edge&(pd>=0)&(pd+1==dist)
    parent_valid=np.where(dist>0,local,bounds&(parent==ni))
    reach_valid=reach==(dist>=0);joint=parent_valid&reach_valid
    # Distances strictly decrease along a locally legal reachable parent edge.
    # Induction validates EVERY ancestor, including source reach/convention.
    chain=np.where(dist<=0,joint,False)
    for depth in range(1,int(dist.max())+1):
        mask=dist==depth;chain[mask]=(joint&chain[gi,safe])[mask]
    error=np.full(parent.shape,'valid',dtype='<U28')
    error[~bounds]='out_of_bounds'
    error[(dist>0)&bounds&~edge]='missing_edge'
    error[(dist>0)&bounds&edge&~((pd>=0)&(pd+1==dist))]='wrong_distance'
    error[(dist==0)&bounds&~parent_valid]='source_convention'
    error[(dist<0)&bounds&~parent_valid]='unreachable_convention'
    return dict(parent=parent_valid,reach=reach_valid,joint=joint,chain=chain,error=error)

def self_test():
    adj=np.zeros((1,5,5),bool);adj[0,0,[1,2]]=1;adj[0,[1,2],3]=1
    d=np.array([[0,1,1,2,-1]]);p=np.array([[0,0,0,2,4]]);r=d>=0
    x=validity(p,r,adj,d);assert x['joint'].all() and x['chain'].all()
    p[0,2]=2;x=validity(p,r,adj,d);assert x['joint'][0,3] and not x['chain'][0,3]
    assert counts([0,1,1,0],[1,1,0,0])['IV']==1
    assert counts([1],[1])['recovery_rate'] is None

def trajectory(v,start=4):
    v=np.asarray(v,bool);x=v[start:];initial=x[0];later=x[1:]
    ever=later.any(0);first=np.where(ever,later.argmax(0)+start+1,-1)
    sustained=np.zeros(initial.shape,bool);relapsed=np.zeros_like(sustained)
    for k in range(start+1,len(v)):
        m=(~initial)&(first==k);sustained[m]=v[k:,m].all(0);relapsed[m]=(~v[k:,m]).any(0)
    flips=(x[1:]!=x[:-1]).sum(0)
    pattern2=(x[2:]==x[:-2]).all(0)&(x[1:]!=x[:-1]).any(0)
    return dict(first_recovery_loop=first,never_recovered=(~initial)&~ever,
                sustained_recovery=(~initial)&sustained,transient_recovery_then_regression=(~initial)&relapsed,
                initially_valid_always_valid=initial&x.all(0),initially_valid_ever_regressed=initial&(~x).any(0),
                final_valid_after_interim_invalid=initial&x[-1]&(~x).any(0),
                recovered_then_regressed_final_invalid=(~initial)&ever&~x[-1],
                recovered_relapsed_then_final_valid=(~initial)&relapsed&x[-1],
                flips=flips,multiple_flips=flips>=2,period2_binary_pattern=pattern2,
                final_valid_but_invalid_at11=x[-1]&~x[-2])

def summarize_history(base,v,start=4):
    t=trajectory(v,start);r=dict(base,window_start=start,window_end=len(v)-1,units=v.shape[1],initial_invalid=int((~v[start]).sum()))
    for k,x in t.items():
        if k=='first_recovery_loop':
            for loop in range(start+1,len(v)):r[f'first_recovery_at_{loop}']=int(((~v[start])&(x==loop)).sum())
        elif k=='flips':r['total_flip_events']=int(x.sum());r['maximum_flips']=int(x.max())
        else:r[k]=int(x.sum())
    assert r['never_recovered']+r['sustained_recovery']+r['transient_recovery_then_regression']==r['initial_invalid']
    return r,t

def main():
    global ARCHIVE,MANIFEST,SOURCE
    self_test();ARCHIVE=zipfile.ZipFile(OUT/'source_snapshot.zip');MANIFEST=js('SOURCE_MANIFEST.json')
    SOURCE={s['archive_path']:s for s in MANIFEST['sources']};assert not MANIFEST['failures']
    (OUT/'figures').mkdir(exist_ok=True);(OUT/'derived_states').mkdir(exist_ok=True)
    for name,s in SOURCE.items():
        if not name.startswith('datasets/'):
            assert hashlib.sha256(raw(name)).hexdigest()==s['sha256'],name
    text('SOURCE_MANIFEST.json',json.dumps(MANIFEST,indent=2))
    data={};distances={};input_rows=[]
    for n in NS:
        d=arrays(f'datasets/n{n}.npz');d['adj']=d['adj']>.5;d['source']=d['s'].argmax(1)
        dist=np.stack([bfs(a,s) for a,s in zip(d['adj'],d['source'])]);distances[n]=dist;data[n]=d
        assert np.array_equal(dist>=0,d['final_reach']>.5)
        assert validity(d['out'].astype(int),d['final_reach']>.5,d['adj'],dist)['joint'].all()
        input_rows.append(dict(kind='test_graphs',n=n,graphs=len(dist),canonical_verified=True,source=SOURCE[f'datasets/n{n}.npz']['path'],sha256=SOURCE[f'datasets/n{n}.npz']['sha256']))
    runs=js(F+'/audit_runs.json')['runs'];assert len(runs)==24
    model_rows=[]
    for r in runs:
        path=f"bfs_2x2_v1/runs/{r['run']}/config.json";cfg=js(path)
        assert cfg['group']==r['group'] and cfg['run']['seed']==r['seed'] and cfg['capacity']==r['capacity']
        digest=hashlib.sha256(raw(path)).hexdigest()
        model_rows.append(dict(run=r['run'],capacity=r['capacity'],group=r['group'],seed=r['seed'],config_sha256=digest,
            recorded_config_sha256=r['config_sha256'],config_hash_matches=digest==r['config_sha256'],
            checkpoint_path=source(f"bfs_2x2_v1/runs/{r['run']}/last.pt"),checkpoint_recorded_sha256=r['checkpoint_sha256'],
            checkpoint_rehashed=False,training_done=raw(f"bfs_2x2_v1/runs/{r['run']}/DONE").decode().strip(),
            evaluation_done=raw(f"{F}/raw/{r['run']}/DONE").decode().strip()))
    write('MODEL_MANIFEST_AUDIT.csv',model_rows)
    nodes=[];graphs=[];chains=[];curves=[];histories=[];graph_details=[];errors=[];strata=[];events=[];crosschecks=[];endstates={};missing=[]
    for cap,group,seed,n in itertools.product(CAPS,'ABCD',SEEDS,NS):
        run=f'{cap}_{group}_seed{seed}';path=f'{F}/raw/{run}/n{n}_graphs.npz';lp=f'{F}/raw/{run}/n{n}_loops.json'
        z=arrays(path);j=js(lp);diag=j['diagnosis'];assert len(diag)==13 and j['graphs']==1024 and j['n']==n
        assert set(z)=={'parent4','reach4','parent12','reach12','semantic_fs','exact_fs'}
        assert z['semantic_fs'].shape==(13,1024)
        base=dict(dataset='formal_natural',run=run,capacity=cap,group=group,seed=seed,n=n,loop_from=4,loop_to=12,source_file=source(path),source_sha256=SOURCE[path]['sha256'])
        d=data[n];dist=distances[n];v={}
        for loop in [4,12]:
            assert z[f'parent{loop}'].shape==(1024,n)
            v[loop]=validity(z[f'parent{loop}'],z[f'reach{loop}'],d['adj'],dist)
            assert np.array_equal(v[loop]['joint'].all(1),z['semantic_fs'][loop].astype(bool))
            assert v[loop]['joint'].sum()==diag[loop]['semantic_joint_node']
            assert v[loop]['parent'].sum()==diag[loop]['semantic_parent_all']
        node=dict(base,unit='node_semantic_joint',**counts(v[4]['joint'],v[12]['joint']));nodes.append(node)
        graph=dict(base,unit='graph_semantic_fs',**counts(z['semantic_fs'][4],z['semantic_fs'][12]));graphs.append(graph)
        chains.append(dict(base,unit='node_strict_parent_chain',**counts(v[4]['chain'],v[12]['chain'])))
        endstates[run,n]=(z,v)
        np.savez_compressed(OUT/'derived_states'/f'{run}_n{n}.npz',node_valid4=v[4]['joint'],node_valid12=v[12]['joint'],chain_valid4=v[4]['chain'],chain_valid12=v[12]['chain'],graph_valid=z['semantic_fs'],distance=dist,degree=d['adj'].sum(-1))
        for k,row in enumerate(diag):
            assert row['loop']==k and row['nodes']==1024*n and row['graphs']==1024
            assert int(z['semantic_fs'][k].sum())==row['semantic_fs']
            if not k:continue
            cc=from_counts(row['joint_recovered_nodes'],row['joint_retained_nodes'],row['joint_regressed_nodes'],row['nodes']-row['joint_previous_valid']-row['joint_recovered_nodes'])
            assert cc['initial_valid']==diag[k-1]['semantic_joint_node'] and cc['final_valid']==row['semantic_joint_node']
            curves.append(dict(base,loop_from=k-1,loop_to=k,unit='node_semantic_joint',**cc,source_file=source(lp),source_sha256=SOURCE[lp]['sha256'],data_kind='saved_per_step_integer_counters'))
            curves.append(dict(base,loop_from=k-1,loop_to=k,unit='graph_semantic_fs',**counts(z['semantic_fs'][k-1],z['semantic_fs'][k]),data_kind='per_graph_binary_trajectory'))
        h,t=summarize_history(dict(base,unit='graph_semantic_fs'),z['semantic_fs'].astype(bool));histories.append(h)
        for gi in range(1024):
            graph_details.append(dict(run=run,capacity=cap,group=group,seed=seed,n=n,graph_index=gi,
                transition=('V' if z['semantic_fs'][4,gi] else 'I')+('V' if z['semantic_fs'][12,gi] else 'I'),
                loop0_to12=''.join(map(str,z['semantic_fs'][:,gi].astype(int))),**{k:int(x[gi]) for k,x in t.items()},source_file=source(path)))
        # Exclusive semantic error causes on recovered/regressed/persistent nodes.
        masks={'all_nodes':np.ones((1024,n),bool),'node_IV':~v[4]['joint']&v[12]['joint'],
               'node_VI':v[4]['joint']&~v[12]['joint'],'node_II':~v[4]['joint']&~v[12]['joint'],
               'graph_VI_nodes':np.broadcast_to((z['semantic_fs'][4].astype(bool)&~z['semantic_fs'][12].astype(bool))[:,None],(1024,n))}
        for subset,mask in masks.items():
            for loop in [4,12]:
                pv=v[loop]['parent'];rv=v[loop]['reach']
                cats={'valid':pv&rv,'parent_only':~pv&rv,'reach_only':pv&~rv,'parent_and_reach':~pv&~rv}
                assert sum(int((m&mask).sum()) for m in cats.values())==int(mask.sum())
                for kind,m in cats.items():errors.append(dict(base,unit='node_semantic_joint',subset=subset,loop=loop,error_family='exclusive_joint_cause',error_type=kind,count=int((mask&m).sum()),denominator=int(mask.sum()),rate=ratio(int((mask&m).sum()),int(mask.sum()))))
                for kind in ['out_of_bounds','missing_edge','wrong_distance','source_convention','unreachable_convention']:
                    m=v[loop]['error']==kind;errors.append(dict(base,unit='node_parent',subset=subset,loop=loop,error_family='exclusive_parent_cause',error_type=kind,count=int((mask&m).sum()),denominator=int(mask.sum()),rate=ratio(int((mask&m).sum()),int(mask.sum()))))
                m=v[loop]['joint']&~v[loop]['chain'];errors.append(dict(base,unit='node_strict_parent_chain',subset=subset,loop=loop,error_family='ancestor_failure',error_type='locally_valid_but_ancestor_chain_invalid',count=int((mask&m).sum()),denominator=int(mask.sum()),rate=ratio(int((mask&m).sum()),int(mask.sum()))))
        # Endpoint stratification uses at-risk denominators within each bin.
        deg=d['adj'].sum(-1)
        bins=[('out_degree',f'{lo}-{hi-1}',(deg>=lo)&(deg<hi)) for lo,hi in zip([0,1,5,9,17,33,65],[1,5,9,17,33,65,1000000])]
        bins += [('bfs_distance',str(k),dist==k) for k in sorted(np.unique(dist))]
        bins += [('chain4','valid',v[4]['chain']),('chain4','invalid',~v[4]['chain'])]
        for kind,label,mask in bins:strata.append(dict(base,unit='node_semantic_joint',stratum=kind,bin=label,**counts(v[4]['joint'][mask],v[12]['joint'][mask])))
        if cap=='4L384' and group=='D':
            for gi,ni in np.argwhere(v[4]['joint']!=v[12]['joint']):
                events.append(dict(run=run,seed=seed,n=n,graph_index=int(gi),node=int(ni),transition='VI' if v[4]['joint'][gi,ni] else 'IV',degree=int(deg[gi,ni]),distance=int(dist[gi,ni]),parent4=int(z['parent4'][gi,ni]),parent12=int(z['parent12'][gi,ni]),reach4=int(z['reach4'][gi,ni]),reach12=int(z['reach12'][gi,ni]),parent_error4=v[4]['error'][gi,ni],parent_error12=v[12]['error'][gi,ni],chain4=int(v[4]['chain'][gi,ni]),chain12=int(v[12]['chain'][gi,ni]),source_file=source(path)))
        crosschecks.append(dict(run=run,n=n,node_endpoint_checks=True,graph_endpoint_checks=True,graph_all_loops_checks=True,node_adjacent_count_checks=True,strict_chain4=int(v[4]['chain'].sum()),legacy_chain4=diag[4]['chain_joint_node'],strict_chain12=int(v[12]['chain'].sum()),legacy_chain12=diag[12]['chain_joint_node']))
    print('FORMAL_ENDPOINTS_AND_CURVES_DONE',len(nodes),flush=True)
    write('NODE_TRANSITIONS.csv',nodes);write('GRAPH_TRANSITIONS.csv',graphs);write('PARENT_CHAIN_TRANSITIONS.csv',chains)
    write('LOOP_TRANSITION_CURVES.csv',curves);write('GRAPH_HISTORY_SUMMARY.csv',histories);write('GRAPH_TRAJECTORY_DETAILS.csv',graph_details)
    write('ERROR_TYPE_BREAKDOWN.csv',errors);write('REGRESSION_STRATA.csv',strata);write('D_NODE_CHANGE_DETAILS.csv',events)
    write('RAW_COUNTER_CROSSCHECKS.csv',crosschecks)
    comparison=[]
    for cap,g,n,u in itertools.product(CAPS,'ABCD',NS,['node_semantic_joint','graph_semantic_fs','node_strict_parent_chain']):
        selected=[r for r in nodes+graphs+chains if (r['capacity'],r['group'],r['n'],r['unit'])==(cap,g,n,u)]
        assert len(selected)==3
        row=dict(capacity=cap,group=g,n=n,unit=u,seeds='42;1234;2025',seed_count=3)
        for k in ['IV','VV','VI','II','initial_invalid','initial_valid','recovery_rate','retention_rate','regression_rate','initial_valid_rate','final_valid_rate','net_valid_change_rate']:
            mean,sd,nn=stats([r[k] for r in selected]);row[k+'_mean']=mean;row[k+'_sample_sd']=sd;row[k+'_defined_seeds']=nn
        comparison.append(row)
    write('CAPACITY_GROUP_SEED_COMPARISON.csv',comparison)
    recovery=recovery_audit()
    pilot,pilot_curves,pilot_history,pilot_audit=pilot_audit_run(data,distances,endstates)
    write('STATE_TRANSITION_COUNTS.csv',nodes+graphs+chains+pilot)
    write('PILOT_TRANSITIONS.csv',pilot);write('PILOT_LOOP_TRANSITIONS.csv',pilot_curves);write('PILOT_HISTORY_SUMMARY.csv',pilot_history)
    write('PILOT_DENOMINATOR_DETAILS.csv',pilot_audit)
    plots(nodes,graphs,curves,comparison,pilot)
    reports(nodes,graphs,curves,histories,errors,strata,comparison,pilot,pilot_audit,recovery,crosschecks)
    write('INPUT_COMPLETENESS.csv',input_rows)
    validation=dict(status='complete_existing_data_audit',formal_models=24,formal_model_size_cases=72,graphs_per_case=1024,
        node_endpoint_transitions_recomputed=True,graph_trajectories_0_to12=True,node_adjacent_transitions_verified=True,
        node_individual_intermediate_trajectories_available=False,strict_parent_chain_endpoints_recomputed=True,
        recovery_files=72,recovery_conditions=len(recovery),pilot_models=4,pilot_evaluation_graphs_per_model=128,
        model_inference_performed=False,weights_modified=False,all_source_snapshot_checksums_verified=True,
        checkpoint_hashes='existing manifest inspected, checkpoint existence/stat verified; weights not re-read or rehashed',
        limits=['No formal per-node identities at loops 0-3 and 5-11','No loop beyond12: future stability unknown','Original Recovery stores aggregated counts, not per-graph trajectories','Pilot pre-injection parent/reach tensors not saved; natural correctness arrays available'])
    text('VALIDATION.json',json.dumps(validation,indent=2))
    print('AUDIT_COMPLETE',json.dumps(validation),flush=True)

def recovery_audit():
    rows=[];curve_rows=[]
    for cap,g,s,n in itertools.product(CAPS,'ABCD',SEEDS,NS):
        run=f'{cap}_{g}_seed{s}';name=f'{F}/raw/{run}/recovery_n{n}.json';j=js(name)
        assert len(j['results'])==24
        for block in j['results']:
            c=block['curve'];assert [x['post_loop'] for x in c]==list(range(9))
            a,b=c[0],c[-1];e=a['eligible'];assert all(x['eligible']==e and x['graphs']==1024 for x in c)
            assert a['target_recovered']==0
            first={f'first_{k}':a.get(f'first_{k}',0) for k in range(1,9)}
            assert sum(first.values())+a.get('censored',0)==e
            assert a.get('sustained',0)+a.get('relapsed',0)+a.get('censored',0)==e
            base=dict(dataset='injected_recovery',run=run,capacity=cap,group=g,seed=s,n=n,start=block['start'],corruption=block['condition'],operation=block['operation'],static_off=block['static_off'],injection_loop=j['injection_loop'],endpoint_loop=j['injection_loop']+8,source_file=source(name),source_sha256=SOURCE[name]['sha256'])
            rows.append(dict(base,graphs=1024,candidate_targets=1024,eligible=e,excluded=1024-e,
                eligibility='target valid before injection AND invalid after injection AND selected by mask',
                exclusions_reason='fails joint eligibility; per-reason counts unavailable',
                recovered12_or_post8=b['target_recovered'],persistent_error=e-b['target_recovered'],recovery_rate=ratio(b['target_recovered'],e),
                initially_valid_other_nodes=a['other_base'],other_retained=b['other_retained'],other_regressed=a['other_base']-b['other_retained'],
                other_retention=ratio(b['other_retained'],a['other_base']),other_nodes_are_clean_trajectory=False,
                graph_fs_count=b['semantic_fs'],graph_fs_denominator=1024,graph_recovery_rate=None,
                graph_recovery_unavailable_reason='no paired per-graph identities; marginals do not identify transitions',
                first_ever_recovered=e-a.get('censored',0),never_recovered=a.get('censored',0),sustained_recovery=a.get('sustained',0),relapsed_after_first_recovery=a.get('relapsed',0),**first))
            for x in c:
                assert x['target_recovered']<=e and x['other_retained']<=x['other_base']
                rate=ratio(x['target_recovered'],e)
                assert rate==x['recovery_rate']
                curve_rows.append(dict(base,post_loop=x['post_loop'],absolute_loop=j['injection_loop']+x['post_loop'],eligible=e,target_recovered=x['target_recovered'],recovery_rate=rate,graph_fs_count=x['semantic_fs'],graph_denominator=1024))
    assert len(rows)==1728
    write('RECOVERY_DENOMINATOR_AUDIT.csv',rows);write('RECOVERY_INJECTED_CURVES.csv',curve_rows)
    return rows

def pilot_audit_run(data,distances,endstates):
    m=js(P+'/STEERING_SPLIT_MANIFEST.json');evaluation=m['evaluation'];G=len(evaluation);assert G==128
    hashes=[x['graph_sha256'] for key in ['fit','selection','evaluation'] for x in m[key]];assert len(hashes)==len(set(hashes))==224
    ids=np.array([x['index'] for x in evaluation]);targets=np.array([x['target'] for x in evaluation]);d=data[128];dist=distances[128]
    for x in evaluation:
        i=x['index'];adj=d['adj'][i];src=int(d['source'][i]);t=x['target'];alt=x['alternative']
        assert hashlib.sha256(np.packbits(adj).tobytes()+src.to_bytes(4,'little')).hexdigest()==x['graph_sha256']
        assert adj[alt,t] and dist[i,alt]+1==dist[i,t] and dist[i,t]>=2
        assert x['canonical']==d['out'][i,t] and alt!=x['canonical']
    # Audit the graph selection process only over the actually scanned prefix.
    used=set(x['graph_sha256'] for key in ['fit','selection'] for x in m[key]);reasons=[];selected=0
    for i in range(int(ids[-1])+1):
        a=d['adj'][i];src=int(d['source'][i]);h=hashlib.sha256(np.packbits(a).tobytes()+src.to_bytes(4,'little')).hexdigest()
        if h in used:reason='duplicate_graph_source'
        else:
            candidates=[t for t in np.flatnonzero(dist[i]>=2) if np.any(a[:,t]&(dist[i]==dist[i,t]-1)&(np.arange(128)!=d['out'][i,t]))]
            reason='selected' if candidates else 'no_depth_ge2_target_with_alternative'
            if candidates:used.add(h);selected+=1
        reasons.append(dict(graph_index=i,reason=reason))
    assert selected==128;write('PILOT_GRAPH_SELECTION_AUDIT.csv',reasons)
    rows=[];curves=[];histories=[];den=[];cross=[]
    conditions=['canonical','alternative','invalid','pending'];controls=['no_steering','positive','negative','random_0','random_1','random_2','shuffled_labels','matched_canonical_patch']
    original_csv=list(csv.DictReader(io.StringIO(raw(P+'/STEERING_RESULTS.csv').decode('utf-8-sig'))))
    original_lookup={(r['model'],r['control'],r['condition'],int(r['loop'])):r for r in original_csv}
    for g in 'DABC':
        run=f'4L384_{g}_seed42';path=f'{P}/{run}/per_graph_metrics.npz';z=arrays(path);selection=js(f'{P}/{run}/FROZEN_SELECTION.json')
        natural=z['natural/target_valid'][0].astype(bool);assert len(natural)==128
        orig,v=endstates[run,128];match=np.array_equal(natural,v[4]['joint'][ids,targets])
        cross.append(dict(run=run,formal_vs_pilot_natural_loop4_target_equal=match,natural_target_valid=int(natural.sum()),formal_target_valid=int(v[4]['joint'][ids,targets].sum()),note='may differ if numerical execution batch/backend differs; source recorded'))
        for control in controls:
            for ci,cond in enumerate(conditions):
                sl=slice(ci*G,(ci+1)*G)
                base=dict(dataset='steering_injected',run=run,capacity='4L384',group=g,seed=42,n=128,condition=cond,control=control,loop_from=4,loop_to=12,source_file=source(path),source_sha256=SOURCE[path]['sha256'])
                target=z[control+'/target_valid'][:,sl].astype(bool)
                graph=z[control+'/graph_semantic_fs'][:,sl].astype(bool)
                node=z[control+'/node_valid'][:,sl].astype(bool)
                assert np.array_equal(node.all(-1),graph)
                assert target.shape==(9,128) and np.array_equal(target[0],np.repeat(ci<2,128))
                assert np.array_equal(target[0],z['no_steering/target_valid'][0,sl])
                assert np.array_equal(graph[0],z['no_steering/graph_semantic_fs'][0,sl])
                for unit,values in [('target_semantic_joint',target),('graph_semantic_fs',graph),('node_semantic_joint',node.reshape(9,-1)),('target_parent_chain',z[control+'/target_chain_valid'][:,sl].astype(bool))]:
                    rows.append(dict(base,unit=unit,**counts(values[0],values[-1])))
                    for k in range(1,9):curves.append(dict(base,unit=unit,loop_from=k+3,loop_to=k+4,**counts(values[k-1],values[k])))
                    # Shift array to use generic history's zero-based loop labels, then map first hits.
                    h,_=summarize_history(dict(base,unit=unit),values,start=0);h['window_start']=4;h['window_end']=12
                    for k in range(8,0,-1):h[f'first_recovery_at_loop{k+4}']=h.pop(f'first_recovery_at_{k}')
                    histories.append(h)
                for k in range(9):
                    row=original_lookup[run,control,cond,k+4]
                    assert int(row['target_valid_count'])==int(target[k].sum())
                    assert abs(float(row['graph_semantic_fs'])-graph[k].mean())<1e-10
                baseline=z['no_steering/target_valid'][1:,sl]
                den.append(dict(base,evaluation_graphs=128,targets_per_condition=128,
                    scanned_graphs=int(ids[-1])+1,selection_excluded=sum(r['reason']!='selected' for r in reasons),not_scanned=1024-int(ids[-1])-1,
                    natural_pre_injection_valid=int(natural.sum()),natural_pre_injection_invalid=int((~natural).sum()),
                    post_injection_valid=int(target[0].sum()),post_injection_invalid=int((~target[0]).sum()),
                    construction_validated_independently=True,eligible_dirty=int((~target[0]).sum()),eligible_clean=int(target[0].sum()),
                    post_injection_exclusions=0,recovered=int((~target[0]&target[-1]).sum()),retained=int((target[0]&target[-1]).sum()),
                    endpoint_valid=int(target[-1].sum()),target_denominator=128,
                    legacy_recovery_eligible_if_natural_correct=int(natural.sum()) if ci>=2 else None,
                    curve_valid_sum=int(target[1:].sum()),curve_denominator=8*128,
                    curve_mean=float(target[1:].mean()),curve_gain=float(target[1:].mean()-baseline.mean()),
                    graph_initial_valid=int(graph[0].sum()),graph_final_valid=int(graph[-1].sum()),graph_denominator=128,
                    alpha=selection['alpha'],policy_alpha=selection['policy_alpha'],selected_site=selection['site'],selected_loop=selection['loop']))
        for unit,key in [('target_semantic_joint','target_valid'),('graph_semantic_fs','graph_semantic_fs'),('node_semantic_joint','node_valid'),('target_parent_chain','target_chain_valid')]:
            a=z['natural/'+key].astype(bool).reshape(9,-1)
            rows.append(dict(dataset='pilot_natural_no_injection',run=run,capacity='4L384',group=g,seed=42,n=128,condition='natural',control='no_injection',unit=unit,loop_from=4,loop_to=12,source_file=source(path),source_sha256=SOURCE[path]['sha256'],**counts(a[0],a[-1])))
    write('PILOT_FORMAL_CROSSCHECK.csv',cross)
    return rows,curves,histories,den

def plots(nodes,graphs,curves,comparison,pilot):
    plt.rcParams.update({'font.size':10,'savefig.dpi':170})
    # Six main requested figures, plus core-case loop and error plots.
    fig,ax=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,n in enumerate([32,128]):
        for j,s in enumerate(SEEDS):
            r=next(x for x in graphs if x['run']==f'4L384_D_seed{s}' and x['n']==n)
            a=np.array([[r['II'],r['IV']],[r['VI'],r['VV']]])
            im=ax[i,j].imshow(a,vmin=0,vmax=1024,cmap='Blues')
            for y,x in itertools.product(range(2),repeat=2):ax[i,j].text(x,y,f'{a[y,x]} / 1024\n{a[y,x]/1024:.1%}',ha='center',va='center',color='white' if a[y,x]>600 else 'black')
            ax[i,j].set(title=f'D, n={n}, seed={s}',xticks=[0,1],xticklabels=['Invalid12','Valid12'],yticks=[0,1],yticklabels=['Invalid4','Valid4'])
    fig.suptitle('Natural graph Semantic FS: Loop4 to Loop12 (integer paired counts)')
    fig.savefig(OUT/'figures/01_transition_matrices.png');plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for i,cap in enumerate(CAPS):
        for j,n in enumerate(NS):
            for offset,metric,color in [(-.18,'recovery_rate','#0072B2'),(.18,'regression_rate','#D55E00')]:
                for k,g in enumerate('ABCD'):
                    r=next(x for x in comparison if (x['capacity'],x['group'],x['n'],x['unit'])==(cap,g,n,'graph_semantic_fs'))
                    val=r[metric+'_mean'];sd=r[metric+'_sample_sd']
                    if val is None:ax[i,j].text(k+offset,.02,'NA',rotation=90,ha='center')
                    else:ax[i,j].bar(k+offset,val,.34,color=color,label=metric if k==0 else None,yerr=sd or 0,capsize=2)
            ax[i,j].set(title=f'{cap}, n={n}',xticks=range(4),xticklabels=list('ABCD'),ylim=(0,1.15),ylabel='Conditional rate')
    ax[0,0].legend(fontsize=8);fig.suptitle('Graph recovery vs regression: seed means and sample SD; separate denominators')
    fig.savefig(OUT/'figures/02_recovery_vs_regression.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for j,n in enumerate(NS):
        for ci,cap in enumerate(CAPS):
            vals=[next(r for r in comparison if (r['capacity'],r['group'],r['n'],r['unit'])==(cap,g,n,'graph_semantic_fs')) for g in 'ABCD']
            ax[j].bar(np.arange(4)+(ci-.5)*.36,[100*r['net_valid_change_rate_mean'] for r in vals],.36,yerr=[100*r['net_valid_change_rate_sample_sd'] for r in vals],capsize=3,label=cap)
        ax[j].axhline(0,color='black',lw=.6);ax[j].set(title=f'n={n}',xticks=range(4),xticklabels=list('ABCD'),ylabel='Graph FS change (percentage points)')
    ax[0].legend();fig.suptitle('Capacity comparison: natural Loop4 to Loop12; three training seeds')
    fig.savefig(OUT/'figures/03_capacity_comparison.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for j,cap in enumerate(CAPS):
        for ni,n in enumerate([32,128]):
            vals=[next(r for r in comparison if (r['capacity'],r['group'],r['n'],r['unit'])==(cap,g,n,'graph_semantic_fs')) for g in 'ABCD']
            ax[j].bar(np.arange(4)+(ni-.5)*.36,[100*r['net_valid_change_rate_mean'] for r in vals],.36,yerr=[100*r['net_valid_change_rate_sample_sd'] for r in vals],capsize=3,label=f'n={n}')
        ax[j].axhline(0,color='black',lw=.6);ax[j].set(title=cap,xticks=range(4),xticklabels=list('ABCD'),ylabel='Graph FS change (percentage points)')
    ax[0].legend();fig.suptitle('Graph size comparison: seed mean and sample SD')
    fig.savefig(OUT/'figures/04_size_comparison.png');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,u in enumerate(['node_semantic_joint','graph_semantic_fs']):
        for j,n in enumerate([32,128]):
            for si,s in enumerate(SEEDS):
                rs=sorted([r for r in curves if r['run']==f'4L384_D_seed{s}' and r['n']==n and r['unit']==u],key=lambda r:r['loop_to'])
                for key,style in [('IV','-'),('VI','--')]:ax[i,j].plot(range(1,13),[r[key] for r in rs],style,color=f'C{si}',label=f'{s} {key}')
            ax[i,j].axvline(4,color='grey',lw=.8);ax[i,j].set(title=f'D n={n}: {u}',xlabel='Destination loop (0→1 through 11→12)',ylabel='Transition count');ax[i,j].grid(alpha=.2)
    ax[0,0].legend(ncol=2,fontsize=8);fig.suptitle('Adjacent-loop recovery and regression: saved integer counts / graph histories')
    fig.savefig(OUT/'figures/05_adjacent_loop_curves.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ci,c in enumerate(['no_steering','positive']):
        recovery=[];fs=[]
        for g in 'DABC':
            sel=[r for r in pilot if r['dataset']=='steering_injected' and r['group']==g and r['control']==c and r['condition'] in ['invalid','pending']]
            tr=[r for r in sel if r['unit']=='target_semantic_joint'];gr=[r for r in sel if r['unit']=='graph_semantic_fs']
            recovery.append(sum(r['IV'] for r in tr)/sum(r['initial_invalid'] for r in tr));fs.append(sum(r['final_valid'] for r in gr)/sum(r['total'] for r in gr))
        for j,vals in enumerate([recovery,fs]):ax[j].bar(np.arange(4)+(ci-.5)*.36,vals,.36,label=c)
    for j,title in enumerate(['Target recovery: 256 injected targets / model','Graph FS: 256 condition-graphs / model']):ax[j].set(title=title,xticks=range(4),xticklabels=list('DABC'),ylim=(0,1.08),ylabel='Rate')
    ax[0].legend();fig.suptitle('Pilot seed42, n=128: target recovery does not imply graph success\nTwo conditions on 128 paired graphs; not 256 independent graphs')
    fig.savefig(OUT/'figures/06_pilot_target_vs_graph.png');plt.close(fig)

def reports(nodes,graphs,curves,histories,errors,strata,comparison,pilot,den,recovery,crosschecks):
    lines=['# BFS Loop4→12 独立状态转移审计','',
        '本次从原始NPZ中的预测Parent/Reach和冻结测试图重新计算端点节点合法性，从逐图二值轨迹重新计算整图转移；未重新训练、未执行新模型推理、未修改历史结果。24模型×3测试规模，共72组，每组1024图。完整来源、SHA256、配置与checkpoint记录见SOURCE_MANIFEST.json和MODEL_MANIFEST_AUDIT.csv。',
        '## 核心结论：额外循环的收益与破坏同时存在','',
        '|4L384 D|Seed|Loop4整图FS|Loop12整图FS|IV|VV|VI|II|条件恢复率|条件退化率|',
        '|---|---:|---|---|---:|---:|---:|---:|---|---|']
    core=[r for r in graphs if r['capacity']=='4L384' and r['group']=='D' and r['n'] in [32,128]]
    for r in sorted(core,key=lambda x:(x['n'],x['seed'])):
        lines.append(f"|n{r['n']}|{r['seed']}|{fraction(r['initial_valid'],1024)}|{fraction(r['final_valid'],1024)}|{r['IV']}|{r['VV']}|{r['VI']}|{r['II']}|{fraction(r['IV'],r['initial_invalid'])}|{fraction(r['VI'],r['initial_valid'])}|")
    for n in [32,128]:
        rs=[r for r in core if r['n']==n];pre,ps,_=stats([r['initial_valid_rate'] for r in rs]);post,ss,_=stats([r['final_valid_rate'] for r in rs]);iv=sum(r['IV'] for r in rs);vi=sum(r['VI'] for r in rs)
        lines += ['',f"n={n}：三Seed等权FS均值 {pct(pre)}（样本SD {pct(ps)}）→{pct(post)}（SD {pct(ss)}）。三个重复实验的计数合计：修复 {iv} 张，退化 {vi} 张，净变化 {iv-vi} 张。这只是描述性合计，统计重复仍为3个Seed，不能把3072图当作训练重复。"]
    lines += ['', 'n128 的净收益是更多原本错误的图恢复；n32 的延长循环会破坏原本正确的图。下面进一步分解是否有被端点净变化隐藏的中途退化。观察到恢复不等于已经证明主动识别错误。',
        '', '## 指标与分母','',
        '- 节点 Semantic Joint：预测Parent满足独立BFS距离/边约束，且Reach符合可达性；分母1024×n。',
        '- Graph Semantic FS：一张图所有节点Joint均合法；分母1024。',
        '- Parent Chain：本次严格检查预测祖先链所有节点的Parent、Reach和source终止约定；不可达节点采用self-parent、reach=0约定。节点局部合法不保证祖先链合法。',
        '- IV/(IV+II) 为恢复率，VV/(VV+VI) 为保持率，VI/(VV+VI) 为退化率；零分母NA。四格占全部样本的比例另列，不混用。',
        '- Seed统计等权计算，样本SD使用ddof=1；未定义率不当零，defined_seeds列保留有效重复数。',
        '', '## 原始数据实际保存了什么','',
        '正式 `n*_graphs.npz`：parent4/reach4/parent12/reach12 [1024,n]，semantic_fs/exact_fs [13,1024]。`n*_loops.json`：13轮诊断及12组节点相邻转移整数计数。所有端点节点计数与JSON、整图逐轮计数与原NPZ交叉核对通过。',
        '中间轮逐节点Parent/Reach未保存，因此可以画节点相邻轮IV/VI曲线，但无法确定相邻轮变动是否来自同一节点；节点首次恢复、持续恢复、反复翻转身份不能恢复。图级完整0–12二值轨迹可计算这些指标。没有用端点相同推断中间从未变化。',
        '旧正式chain计数仅结合局部Parent有效及祖先是否抵达source，未逐祖先验证边/距离/Reach。本次严格链计数单列，差异见RAW_COUNTER_CROSSCHECKS.csv，不覆盖旧指标。',
        '没有Loop13之后轨迹，无法判断Loop12正确能否继续保持；本次报告的“持续”仅指观测窗口至Loop12。有限二值序列的重复模式不能证明动力系统存在稳定周期。',
        '', '## 4L384 D：Parent与Reach错误分解','',
        '|n|Seed|VI节点数|终点仅Parent错|终点仅Reach错|两者都错|',
        '|---:|---:|---:|---:|---:|---:|']
    for n,s in itertools.product([32,128],SEEDS):
        run=f'4L384_D_seed{s}';r=next(r for r in nodes if r['run']==run and r['n']==n)
        es={r['error_type']:r['count'] for r in errors if r['run']==run and r['n']==n and r['subset']=='node_VI' and r['loop']==12 and r['error_family']=='exclusive_joint_cause'}
        lines.append(f"|{n}|{s}|{r['VI']}|{es['parent_only']}|{es['reach_only']}|{es['parent_and_reach']}|")
    lines += ['', '上述是端点VI节点的错误归因，不把合法替代Parent变化算作错误。`ERROR_TYPE_BREAKDOWN.csv`继续区分missing-edge、wrong-distance、source/unreachable约定，并列出局部合法但祖先链非法的节点。`D_NODE_CHANGE_DETAILS.csv`给出具体图号、节点、Parent4/12、Reach4/12、Degree和Distance，便于定位哪些图/节点变化。',
        '', '## 4L384 D：Degree与Distance分层','',
        '以下每Seed列出在险节点数至少20的最高退化率分层（探索性排序；不能据此做因果归因）。完整所有bin含零分母均保留在REGRESSION_STRATA.csv。',
        '', '|n|Seed|分层|最高退化率bin|VI / 初始合法节点|', '|---:|---:|---|---|---|']
    for n,s,kind in itertools.product([32,128],SEEDS,['out_degree','bfs_distance']):
        rs=[r for r in strata if r['run']==f'4L384_D_seed{s}' and r['n']==n and r['stratum']==kind and r['initial_valid']>=20]
        r=max(rs,key=lambda r:r['regression_rate']);lines.append(f"|{n}|{s}|{kind}|{r['bin']}|{fraction(r['VI'],r['initial_valid'])}|")
    lines += ['', '## 逐轮变化、首次恢复与中途退化','',
        '|n|Seed|节点IV最多的额外轮|节点VI最多的额外轮|图IV最多的额外轮|图VI最多的额外轮|',
        '|---:|---:|---|---|---|---|']
    for n,s in itertools.product([32,128],SEEDS):
        vals=[]
        for u,k in itertools.product(['node_semantic_joint','graph_semantic_fs'],['IV','VI']):
            rs=[r for r in curves if r['run']==f'4L384_D_seed{s}' and r['n']==n and r['unit']==u and r['loop_to']>=5];mx=max(r[k] for r in rs)
            vals.append(','.join(f"{r['loop_from']}→{r['loop_to']}" for r in rs if r[k]==mx)+f' ({mx})')
        lines.append('|'+str(n)+'|'+str(s)+'|'+'|'.join(vals)+'|')
    lines += ['', '|n|Seed|Loop4错误且从未恢复|首次恢复后持续正确|恢复后至少再错一次|Loop4正确且始终正确|Loop4正确但中途变错|端点VV但中途变错|多次翻转图|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in histories:
        if r['capacity']=='4L384' and r['group']=='D' and r['n'] in [32,128]:
            lines.append('|'+ '|'.join(str(r[k]) for k in ['n','seed','never_recovered','sustained_recovery','transient_recovery_then_regression','initially_valid_always_valid','initially_valid_ever_regressed','final_valid_after_interim_invalid','multiple_flips'])+'|')
    lines += ['', '首次恢复循环的逐Seed计数、恢复后再次变错及最后又恢复的细分，见GRAPH_HISTORY_SUMMARY.csv；每图13位有效性序列在GRAPH_TRAJECTORY_DETAILS.csv。曲线中IV/VI是事件数，同一图可在多轮出现，不等于独立图数。',
        '', '## A/B/C/D、容量与Seed对照','',
        '|容量|n|组|图恢复率 mean±SD|图退化率 mean±SD|Loop12 FS mean±SD|',
        '|---|---:|---|---|---|---|']
    for r in comparison:
        if r['unit']=='graph_semantic_fs':
            lines.append(f"|{r['capacity']}|{r['n']}|{r['group']}|{pct(r['recovery_rate_mean'])} ± {pct(r['recovery_rate_sample_sd'])} ({r['recovery_rate_defined_seeds']} seeds)|{pct(r['regression_rate_mean'])} ± {pct(r['regression_rate_sample_sd'])}|{pct(r['final_valid_rate_mean'])} ± {pct(r['final_valid_rate_sample_sd'])}|")
    lines += ['', '## 自然转移与注入Recovery不得混合','',
        f"72份Recovery原JSON重审，共{len(recovery)}条件，零eligible条件{sum(r['eligible']==0 for r in recovery)}。Natural/Teacher、Parent/Reach/both、swap/onehot、static_on/off均分列。合格条件是注入前目标合法、注入后非法且在mask内；排除原因只保存了联合筛选结果，无法拆分每一种失败原因。",
        'n32 Recovery 的注入在Loop5、post8终点是Loop13；n64/n128是Loop4→12。不能把72文件统一称为Loop4→12。Teacher只替换显式状态并保留自然hidden，因此与自然状态存在差异。',
        '原Recovery聚合计数可计算合格目标恢复与first/sustained/relapsed；不能从各轮整图FS边际计数反推出同图的四种转移。other_retained是受损轨迹中原本正确的非目标节点，不是独立干净轨迹保持率。',
        '', '## Steering审计与结论边界','',
        '见STEERING_100_PERCENT_AUDIT.md：所有百分比给出实际整数分子/分母。Pilot按注入后错误筛选，包含自然状态本来就错的目标；它与原Recovery要求注入前正确的筛选不同。每模型128图×4条件，不能当512独立图。',
        '未运行新推理：现有数据足以回答端点和图级动态主问题。补全同一节点的首次/持续/短暂恢复，需要冻结模型重新导出每轮parent/reach或node-valid轨迹；Loop12之后的稳定性需要预先固定更长窗口。两者均应新增目录，不能从已有聚合数据臆造。',
        '', '## 图表','',
        *[f'![{name}](figures/{name})' for name in ['01_transition_matrices.png','02_recovery_vs_regression.png','03_capacity_comparison.png','04_size_comparison.png','05_adjacent_loop_curves.png','06_pilot_target_vs_graph.png']],
        '', '所有图均来自本目录CSV；formal原始文件路径、hash及数组索引保留在来源清单、逐图/逐节点变化明细。']
    text('STATE_TRANSITION_ANALYSIS.md','\n'.join(lines)+'\n')
    pilot_report(pilot,den)
    evidence=['# Self-Correction证据分级','',
        '|问题|当前证据|结论边界|','|---|---|---|',
        '|1. 是否存在Invalid→Valid？|原始预测重新验证的节点、图、注入目标转移均有IV，具体计数见CSV。|证明行为恢复，不证明主动检测。|',
        '|2. 是否保持正确？|VV和VI独立计算；4L384 D在n32出现大量退化，在n128修复更多错误。|保持不是普遍性质；端点VV也可能中途变错。|',
        '|3. 是否读取此前状态？|代码路径存在p@base、Reach输入；C/D还有跨轮hidden。Pilot在Parent Read或layer输出施加干预有行为变化。|架构可读与因果敏感不等于识别错误；A/B没有活跃hidden通道。|',
        '|4. 是否按正确/错误选择不同更新？|匹配构造有不同曲线，但非法self-pointer、reach位与语义标签混杂，未控制相同输入信息。|缺少证明错误条件选择性更新的实验。|',
        '|5. 能否排除普通重算？|自然无注入继续计算、正负/随机/打乱/patching对照已保存；部分方向影响恢复速度。|A的打乱方向更强；D打乱方向亦有效。不能排除重算、输入修正、一般扰动及分布偏移。|',
        '', '## 必要的下一步因果对照（本次未执行）','',
        '1. 同图同目标的Clean/Dirty State Patching，加入非self的非法Parent，匹配父节点编号、Degree、Distance、置信度，固定相同原图输入。',
        '2. Parent Read Ablation：在预先固定轮次屏蔽/交换p@base，比较clean与dirty的差分效应，并控制等范数扰动。',
        '3. C/D Hidden Feedback Ablation/Patching；A/B无此通道，不伪造对应干预。注入未改hidden时，从首次受影响计算后开始估计方向。',
        '4. Frozen Previous Answer：冻结/重置显式上轮答案，保持原图信息相同；检验收益是否仍来自图驱动的普通重算。',
        '5. 严格图分离的Steering vs随机/打乱方向、多训练Seed与规模复制；层、强度、轮次均在开发集预先冻结。',
        '6. 对干净与受损状态同样施加干预，不按真实错误标签门控；oracle-assisted patching明确标记。',
        '', '当前最强可支持表述是“模型在额外循环中存在状态恢复，同时可能破坏正确状态”；不能称为已经发现主动Error Detector。Parent/Reach变化的统计归因说明出错在哪里，不说明模型为什么选择该更新。',
        '节点中途轨迹缺失和Loop12之后未观察构成明确证据边界；并非可以用高最终准确率替代的细节。']
    text('SELF_CORRECTION_EVIDENCE.md','\n'.join(evidence)+'\n')

def pilot_report(pilot,den):
    lines=['# Steering Pilot“100%”分母审计','',
        '四个4L384 seed42模型，共用128张n128评价图；每图一个固定目标，各生成Canonical、Alternative、Invalid、Pending四条分支。64图拟合+32图选参+128图评价的224个图/source hash互不重复。',
        '所有构造用独立BFS距离验证：canonical和alternative目标合法；invalid是reachable非源节点self-parent、reach=1；pending是self-parent、reach=0，按最终BFS语义为非法。它不是保证合法的整图中间前缀。隐藏状态不随注入变化。',
        '原始 per_graph_metrics.npz 保存了完整node_valid、graph_semantic_fs、target_valid、target_chain_valid逐轮数组，因而整图结果可计算；不需要从局部目标恢复率推测整图。',
        '', '## 样本选择与注入前状态','',
        '|模型|扫描图数|选择排除|未扫描图数|评价图|每条件目标|自然Loop4有效|自然Loop4无效|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in 'DABC':
        r=next(r for r in den if r['group']==g)
        lines.append('|'+ '|'.join(str(r[k]) for k in ['run','scanned_graphs','selection_excluded','not_scanned','evaluation_graphs','targets_per_condition','natural_pre_injection_valid','natural_pre_injection_invalid'])+'|')
    lines += ['', '选择按文件顺序扫描到凑够128图；“未扫描”不是模型失败导致的排除。选择排除原因逐图见PILOT_GRAPH_SELECTION_AUDIT.csv。选中后每条件128目标，无进一步排除。自然注入前标签来自保存的natural/target_valid[0]；显式注入后四组状态由构造验证并与保存指标一致。',
        '**分母差异：** 原72份Recovery要求“自然目标原本正确且注入后变错”；Pilot要求“注入后状态属于指定条件”，因此dirty分母均为128，包含自然Loop4原本错误目标。不能用Pilot的100%替代原Recovery合格子集或自然错误恢复率。',
        '', '## 无干预与正向：逐条件整数计数','',
        '|模型|条件|控制|注入后有效/128|注入后非法/128|目标恢复 IV/初始非法|目标保持 VV/初始合法|目标VI|整图FS/128|图级恢复 IV/初始错误图|图VI|',
        '|---|---|---|---|---|---|---|---:|---|---|---:|']
    for r in den:
        if r['control'] not in ['no_steering','positive']:continue
        t=next(x for x in pilot if x['dataset']=='steering_injected' and x['run']==r['run'] and x['control']==r['control'] and x['condition']==r['condition'] and x['unit']=='target_semantic_joint')
        g=next(x for x in pilot if x['dataset']=='steering_injected' and x['run']==r['run'] and x['control']==r['control'] and x['condition']==r['condition'] and x['unit']=='graph_semantic_fs')
        lines.append(f"|{r['group']}|{r['condition']}|{r['control']}|{r['post_injection_valid']}/128|{r['post_injection_invalid']}/128|{fraction(t['IV'],t['initial_invalid'])}|{fraction(t['VV'],t['initial_valid'])}|{t['VI']}|{fraction(g['final_valid'],128)}|{fraction(g['IV'],g['initial_invalid'])}|{g['VI']}|")
    lines += ['', '所有八个控制、节点Joint、目标Chain、图FS的IV/VV/VI/II完整保留在PILOT_TRANSITIONS.csv；相邻循环转移在PILOT_LOOP_TRANSITIONS.csv。Dirty与Clean分母逐控制完全相同，已逐数组验证。每模型合并两个dirty条件是256条件目标，来自128张图；不是256个独立图。',
        '', '## Recovery曲线增益的实际计算','',
        '单条件曲线平均 = Loop5…12的有效目标数总和 / (8×128)。合并dirty时再对invalid和pending等权平均，分母8×2×128=2048。gain=正向平均−无干预平均；它衡量观测期恢复速度/保持，不等于Loop12恢复率差。',
        '', '|模型|无干预dirty有效目标-轮/2048|正向dirty有效目标-轮/2048|差值|Loop12 无→正成功/256|开发推荐alpha|',
        '|---|---|---|---|---|---:|']
    for g in 'DABC':
        rr=[r for r in den if r['group']==g and r['condition'] in ['invalid','pending']]
        no=[r for r in rr if r['control']=='no_steering'];pos=[r for r in rr if r['control']=='positive']
        a=sum(r['curve_valid_sum'] for r in no);b=sum(r['curve_valid_sum'] for r in pos)
        lines.append(f"|{g}|{a}/2048|{b}/2048|{100*(b-a)/2048:+.4f} pp|{sum(r['recovered'] for r in no)}/256 → {sum(r['recovered'] for r in pos)}/256|{pos[0]['policy_alpha']}|")
    lines += ['', 'B/C的policy_alpha=0表示开发集不推荐非零干预，正式正向结果属于预先冻结的非零机制诊断，不是推荐策略。Pilot的注入状态可被parent!=self与reach位轻易分类；100% Probe不能证明一般错误检测。',
        '原始标签、图号、目标号和hash见STEERING_SPLIT_MANIFEST.json（来源快照）；注入前自然轨迹与正式同图目标的交叉核对见PILOT_FORMAL_CROSSCHECK.csv。注入前原始Parent/Reach张量未保存在Pilot文件里，不能声称已重建那些原始张量；这里仅核验保存标签及构造本身。']
    text('STEERING_100_PERCENT_AUDIT.md','\n'.join(lines)+'\n')

if __name__=='__main__':main()
