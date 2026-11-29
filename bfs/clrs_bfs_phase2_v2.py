"""BFS adaptation v2. A/B teacher transitions; C supervised recurrent hidden states.

Uses new/Simtransformer unchanged. This is a task adaptation, not an exact
reproduction of the arithmetic model. See BFS_V2_PROTOCOL.md for differences.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from clrs_bfs_scale import Model as BaseModel, dataset, unpack, loss_fn, clrs


class Model(BaseModel):
    def __init__(self, group, hidden=128):
        super().__init__(group, hidden)
        # Present in every group for a common parameter inventory; only C uses it.
        self.hidden_input = nn.Linear(hidden, hidden, bias=False)

    def initial(self, b):
        p, r = super().initial(b)
        return p, r, torch.zeros(*r.shape, self.hidden, device=r.device)

    def step(self, b, state):
        p, r, h = state
        adj, s, pos = b['adj'], b['s'], b['pos']
        n = s.shape[-1]
        eye = torch.eye(n, device=s.device)[None].expand(s.shape[0], -1, -1)
        deg = adj.sum(-1).clamp_min(1)
        base = self.node(torch.stack((s, pos, r, deg/n, p.diagonal(dim1=-2, dim2=-1)), -1))
        inp = self.input(torch.cat((base, adj @ base / deg[..., None], p @ base,
                                   r[..., None], s[..., None]), -1))
        if self.group in ('C','D'):
            inp = inp + self.hidden_input(h)
        z = self.enc(inp)
        pl = self.q(z) @ self.k(z).transpose(-1, -2) / self.hidden**.5
        pl = pl + self.edge_bias(torch.stack((adj, eye, p), -1)).squeeze(-1)
        rl = self.reach_head(z).squeeze(-1)
        if self.group in ('C','D'):
            nxt = (pl.softmax(-1), rl.sigmoid(), z)
        else:
            nxt = (F.one_hot(pl.argmax(-1), n).float(), (rl > 0).float(), torch.zeros_like(z))
        return pl, rl, nxt


def teacher(b, t):
    idx = torch.arange(b['s'].shape[0], device=b['s'].device)
    t = torch.minimum(torch.full_like(b['lengths'], t), b['lengths']-1)
    return b['pi'][t, idx], b['reach'][t, idx]


def candidates(b, t):
    # BFS counterpart of 'last': nodes newly reached in the current INPUT state.
    _, now = teacher(b, t)
    prev = torch.zeros_like(now) if t == 0 else teacher(b, t-1)[1]
    return (now > .5) & (prev < .5)


def discrete_noise(state, mask):
    p, r, h = state
    n = p.shape[-1]
    # Like original randint VALUE replacement: drawing the old value is allowed.
    values = torch.randint(n, r.shape, device=r.device)
    p = torch.where(mask[..., None], F.one_hot(values, n).float(), p)
    r = torch.where(mask, torch.randint(2, r.shape, device=r.device).float(), r)
    return p, r, h


def continuous_noise(state, mask, sigma):
    p, r, h = state
    # Explicit research extension: noise on the actual recurrent hidden state.
    scale = h.detach().square().mean(-1, keepdim=True).sqrt().clamp_min(.1)
    return p, r, h + mask[..., None] * torch.randn_like(h) * scale * sigma


def train_loss(m, b, batch_prob=.05, field_prob=.5, sigma=.1):
    # Hints include initial state. H-1 transitions reach the final state.
    # Shorter graphs retain terminal targets up to the batch horizon, as in DAG.
    # H=1 graphs have one explicit identity transition (no expansion needed).
    steps = max(1, int(b['lengths'].max())-1)
    corrupt_batch = m.group in ('B','C') and torch.rand((), device=b['s'].device) < batch_prob
    state = m.initial(b)
    total = 0.
    for t in range(steps):
        if m.group in ('A','AL','B'):
            y, r = teacher(b, t)
            state = (F.one_hot(y, b['s'].shape[-1]).float(), r, state[2])
        if corrupt_batch:
            mask = candidates(b, t) & (torch.rand_like(b['s']) < field_prob)
            state = discrete_noise(state, mask) if m.group == 'B' else continuous_noise(state, mask, sigma)
        pl, rl, state = m.step(b, state)
        y, r = teacher(b, t+1)
        total = total + loss_fn(pl, rl, y, r)
    return total / steps


def counts(pl, rl, b):
    eq, re = pl.argmax(-1) == b['out'], (rl > 0) == (b['final_reach'] > .5)
    return [int(eq.sum()), int(eq.all(-1).sum()), int(re.sum()),
            int((eq.all(-1) & re.all(-1)).sum()), eq.numel(), eq.shape[0]]


def row(values):
    node, graph, reach, joint, nodes, graphs = values
    return dict(node_acc=node/nodes, graph_acc=graph/graphs, reach_acc=reach/nodes,
                joint_graph_acc=joint/graphs, graphs=graphs)


@torch.no_grad()
def evaluate(m, data, extra=1, depth_budget=True):
    m.eval()
    n = data[0]['s'].shape[-1]
    # Original DAG default is D+2; its teacher takes D+1 transitions.
    # BFS H hints take H-1 transitions, so equivalent surplus is ONE, not TWO.
    depth = max(max(1, int(b['lengths'].max())-1) for b in data) + extra if depth_budget else None
    fixed = sorted(set([max(1,n//2), n, 2*n]))
    horizon = max(fixed + ([depth] if depth is not None else []))
    totals = {t: [0]*6 for t in range(1, horizon+1)}
    for b in data:
        state = m.initial(b)
        for t in totals:
            pl, rl, state = m.step(b, state)
            vals = counts(pl, rl, b)
            totals[t] = [a+c for a,c in zip(totals[t], vals)]
    curve = [dict(loops=t, **row(v)) for t,v in totals.items()]
    return dict(fixed_budgets=[curve[t-1] for t in fixed],
                depth_budget=dict(uses_oracle_depth=True, **curve[depth-1]) if depth else None,
                curve=curve)


@torch.no_grad()
def recovery(m, data, rate=.3, steps=4):
    """Controlled, matched discrete-field damage at a known correct terminal state.

    C starts from a model hidden state, with semantic fields replaced by the
    correct terminal state. Report as teacher-state recovery, not free recovery.
    """
    success = [0]*steps
    clean_success = [0]*steps
    eligible = 0
    m.eval()
    for b in data:
        state = m.initial(b)
        for _ in range(b['s'].shape[-1]):
            _, _, state = m.step(b, state)
        p = F.one_hot(b['out'], b['s'].shape[-1]).float()
        clean = (p, b['final_reach'], state[2])
        damaged = discrete_noise(clean, torch.rand_like(b['s']) < rate)
        affected = (damaged[0].argmax(-1) != b['out']).any(-1) | (damaged[1] != b['final_reach']).any(-1)
        eligible += int(affected.sum())
        for t in range(steps):
            for label in ('damaged', 'clean'):
                current = damaged if label == 'damaged' else clean
                pl, rl, nxt = m.step(b, current)
                good = (pl.argmax(-1) == b['out']).all(-1) & ((rl>0) == (b['final_reach']>.5)).all(-1)
                (success if label == 'damaged' else clean_success)[t] += int((good & affected).sum())
                if label == 'damaged': damaged = nxt
                else: clean = nxt
    return dict(protocol='teacher_terminal_fields_with_model_hidden', rate=rate, eligible=eligible,
                recovery=[s/eligible if eligible else None for s in success],
                clean_control=[s/eligible if eligible else None for s in clean_success])


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        raise RuntimeError('Refusing to overwrite an existing run; choose a new --out')
    config = vars(a) | dict(version='bfs_v2', hidden=128, layers=2, heads=8, lr=3e-4,
                           training='teacher transitions A/B; continuous hidden rollout C',
                           terminal_extension=0, validation_seed=810002, test_seed=910002)
    (out/'config.json').write_text(json.dumps(config, indent=2))
    m = Model(a.group).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    sampler, _ = clrs.build_sampler('bfs', seed=a.seed, num_samples=a.steps*a.bs, length=a.n)
    val = dataset(a.n, 810002, 64, a.bs, device)
    start = time.time()
    for it in range(1, a.steps+1):
        m.train(); b = unpack(sampler.next(a.bs), device)
        opt.zero_grad(); loss = train_loss(m,b,a.batch_prob,a.field_prob,a.sigma)
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
        if it == 1 or it % 100 == 0 or it == a.steps:
            print(json.dumps(dict(step=it, loss=float(loss.detach()), seconds=time.time()-start,
                                  val=evaluate(m,val))), flush=True)
            tmp=out/'last.tmp'; torch.save(dict(model=m.state_dict(),config=config,step=it),tmp); tmp.replace(out/'last.pt')
    results=[]
    for n in sorted(set(a.test_sizes)):
        data=dataset(n,910002,a.test_count,a.bs,device)
        torch.manual_seed(920002)
        results.append(dict(n=n,group=a.group,seed=a.seed,**evaluate(m,data),recovery=recovery(m,data)))
        (out/'evaluation.json').write_text(json.dumps(results,indent=2))
    (out/'DONE').write_text('training and evaluation completed\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=['A','B','AL','C','D'],default='A')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-prob',type=float,default=.05)
    p.add_argument('--field-prob',type=float,default=.5)
    p.add_argument('--sigma',type=float,default=.1)
    p.add_argument('--test-sizes',nargs='+',type=int,default=[8,16])
    p.add_argument('--test-count',type=int,default=128)
    p.add_argument('--out',required=True)
    main(p.parse_args())

