"""Frozen short-hold checkpoint loading. No optimizer."""
from audit import (ROOT, TRAIN, SEEDS, sha, load, LoopModel, ModelConfig, Path, torch, json)
Q = Path(__file__).resolve().parent
HIST = ROOT / 'plan014-frozen-h100-v1'
SPEC = json.loads((HIST/'spec.json').read_text())
PINS = dict(zip(SEEDS, ["34ab17a5693ffbc4b030192934d2844608479c042dfba29feb4b4599562e3dae","6e6be5bfff28099c47b6f51ff1f61609361bc30f4360d17752165d0860ea0a74","fb8833eeba9cbcea3512c3ac13ecf39aa17cee928b56a87bc06f91ed614b334b","db921ecbb082d66c5b166b0cb28c2b583fcbc7331dca077059dcd56e26991b68","cccf03b1ce7ffed6f21fceeedfb244061ac70ae4c3f306f7fd190fff9ce6769d","431b5ff235890894a9f8c020cb25bf32189fa04257b9c8cce43ee52f688ae922","24937bbfccc9ee360ef64633aa48902662c3d1aeb91a3ff8b42b6c67113f63b8"], strict=True))
assert sha(ROOT/'plan016-grad-103/audit.py') == 'a0e228b4f7b2ea85c7d73cde0c66e56d8dbbecbfc30049fa71ad25bfe69dcbc9'
for name, digest in SPEC['code'].items():
    assert sha(Path('PLAN-014')/name) == digest, name


def frozen(sd, arm):
    if arm in ('C','D1'):
        m, digest = load(sd,arm[0])
        assert SPEC['pins'][f'{arm[0]}-{sd}']['weight'] == digest
        return m,digest
    assert arm=='D3'
    path = ROOT / f'plan016-supervision113-v2/runs/D3-short-{sd}'
    d = json.loads((path/'trained.json').read_text())
    assert (d['arm'],d['hold'],d['seed']) == (arm,'short',sd)
    assert sha(path/'last.pt') == d['hashes']['last.pt'] == PINS[sd]
    ck = torch.load(path/'last.pt',weights_only=True,map_location='cpu')
    assert ck['seed']==sd and ck['epoch']==10 and ck['scheduler']['last_epoch']==6250
    assert ck['split_payload_sha256']['train']==TRAIN
    cfg = ModelConfig(**ck['config'])
    assert cfg==ModelConfig('C','scalar_fourier',2,distance_head_type='classification')
    m=LoopModel(cfg)
    m.load_state_dict(ck['model'],strict=True)
    return m.eval(),PINS[sd]
