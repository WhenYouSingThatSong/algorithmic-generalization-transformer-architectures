"""EXP124. From repo root: python -B tmp/plan017-exp124-v2/train_pair.py SEED ARM."""
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = Path('tools/c_corruption_pilot').resolve()
sys.path.insert(0, str(PILOT))
import importlib.util
spec = importlib.util.spec_from_file_location('pilot_runner', PILOT/'train.py')
hist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hist)
sys.path[:] = [v for v in sys.path if v != str(PILOT)]
C = hist.C
P = C.P
seeds = {
    2026: P.SOURCE_SHA,
    42: '4a00d6a21a7ed6ec9730daccf27f6077af45d2f2d7ff7376386bf0aa8903a798',
    1234: '0bca3a2b91e82d70d5808859d3a907e0b8a32e0a852ba483c208f955d7d70475',
}
arms = ('ordinary','hold','semantic')


def source(seed):
    root = 'oldC0-newseed-150ep' if seed == 2026 else 'oldC0-resume-150ep'
    ckpt, = (Path('tmp/runs')/root/'checkpoints').glob(f'*-seed-{seed} - */epoch=143-*.ckpt')
    assert P.sha(ckpt)==seeds[seed]
    return ckpt


def digest(seq):
    return hashlib.sha256(json.dumps(seq,sort_keys=True).encode()).hexdigest()


def main(seed, arm):
    assert __debug__ and arm in arms and os.environ['CUDA_VISIBLE_DEVICES']=='6'
    assert Path(hist.__file__).resolve()==PILOT/'train.py'
    ckpt=source(seed)
    old=P.read_json(C.STUDY/'hold/meta.json')
    assert old['seed']==C.SEED==20261117 and C.EPOCHS==3
    assert P.sha(PILOT/'train.py')==old['code_sha256']['train.py']
    assert C.check_plan(C.STUDY/'plan',P.STUDY/'data')==old['plan']
    out=HERE/f'{seed}-{arm}'
    # Reuse the old runner. No new code in the forward, optimizer or batch pipeline.
    # Source guard on the legacy 2026 runner is rebound only after full hash verification.
    P.SOURCE_SHA=seeds[seed]
    if arm=='ordinary':
        P.phase_weights=lambda d, extra: [1/d]*d+[0.0]*d
    base='hold' if arm=='ordinary' else arm
    sys.argv=[hist.__file__,'--arm',base,'--out-dir',str(out),'--ckpt',str(ckpt)]
    import torch
    assert torch.cuda.device_count()==1
    rng=hashlib.sha256()
    original=hist.recurrent_loss
    def observed(*args,**kwargs):
        rng.update(torch.cuda.get_rng_state().numpy().tobytes())
        return original(*args,**kwargs)
    hist.recurrent_loss=observed
    hist.main()
    meta=P.read_json(out/'meta.json')
    for key in ('batch_plan','config_sha256','code_sha256','optimizer','plan','seed','epochs'):
        assert meta[key]==old[key], key
    ref=C.read_cases(C.STUDY/'hold/steps.jsonl')
    log=C.read_cases(out/'steps.jsonl')
    assert len(log)==len(ref)==393
    for row,prev in zip(log,ref):
        for k in ('epoch','batch_id',*old['budget']):
            if k!='injected_events':
                assert row[k]==prev[k], k
        expected=row['solve'] if arm=='ordinary' else (row['solve']+row['hold'])/2
        assert abs(row['loss']-expected)<1e-5*(1+abs(expected))
    events=C.read_cases(out/'injections.jsonl')
    assert len(events)==1489 and log[-1]['injected_events']==1489*(arm=='semantic')
    same=None
    if seed==2026 and arm!='ordinary':
        def state(file):
            return torch.load(file,map_location='cpu',weights_only=False)['state_dict']
        a,b=state(out/'final.ckpt'),state(C.STUDY/arm/'final.ckpt')
        same=a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    details=dict(seed=seed,arm=arm,source_sha=seeds[seed],post_seed=C.SEED,
        engine=base,solve_weight=1.0 if arm=='ordinary' else .5,exact_historical=same,
        script=P.sha(Path(__file__)),checkpoint=meta['checkpoint']['sha256'],
        gpu_rng=rng.hexdigest(),seconds=meta['wall_seconds'],config=meta['config_sha256'],
        train=meta['plan']['data_manifest']['splits']['train']['sha256'],
        batch_order=digest([meta['batch_plan'][r['batch_id']]['ids'] for r in log]),
        event_plan=digest([[r[k] for k in ('step','graph_id','state_round','target','delta')] for r in events]),
        steps_sha=P.sha(out/'steps.jsonl'),optimizer=meta['optimizer'],budget=meta['budget'],
        before_wrong=sum(not r['before_value_correct'] for r in events),
        after_wrong=sum(r['after_value_wrong'] for r in events),
        value_changed=sum(r['before'][3]!=r['after'][3] for r in events),
        peak_grad=max(r['grad_norm'] for r in log),first_solve=log[0]['solve'])
    if arm!='ordinary':
        ordinary=P.read_json(HERE/f'{seed}-ordinary'/'pair.json')
        for key in ('source_sha','gpu_rng','batch_order','event_plan','train','first_solve'):
            assert details[key]==ordinary[key],key
    P.write_json(out/'pair.json',details)
    print('PASS',seed,arm,same,details['value_changed'])


if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2])
