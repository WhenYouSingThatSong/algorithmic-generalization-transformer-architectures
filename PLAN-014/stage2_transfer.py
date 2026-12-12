"""PLAN-014 S2-D01. One soft-state transplant, all original round losses."""
from collections import defaultdict
from dataclasses import asdict
from random import Random

import numpy as np
import torch

from stage1_model import distance_decision
from stage2_sites import sample, AMPLITUDES


START = 1876
PROBABILITY = .25
PROTOCOL = "plan014-s2-d01-full-clean-v1"


def transplant(state, rows, targets, donors):
    """Read before writing. Detach only the copied vectors, not the donor's own state."""
    result = []
    for x in state:
        y = x.clone()
        y[rows, targets] = x[rows, donors].detach()
        result.append(y)
    return tuple(result)


class Transfers:
    def __init__(self, sites, eligible):
        self.eligible = eligible
        self.groups = defaultdict(list)
        self.samples = []
        self.stats = []
        for row, graph, site in sites:
            self.groups[site.t].append((row,graph,site))

    def observe(self, t, output):
        self.output = output if t in self.groups else None

    def __call__(self, t, distance, reach, hidden):
        if t not in self.groups:
            return None
        group = self.groups[t]
        rows, targets, donors = torch.tensor([(i,s.target,s.donor) for i,_,s in group],
                                             device=reach.device).T
        state = distance, reach, hidden
        with torch.no_grad():
            pred = distance_decision(self.output)
            v, u = (rows, targets), (rows, donors)
            self.stats.append(torch.stack([pred[v],pred[u],reach[v],reach[u],
                                           (distance[u]-distance[v]).norm(dim=-1),
                                           (hidden[u]-hidden[v]).norm(dim=-1)],dim=1))
            self.samples.extend(group)
        self.output = None
        return transplant(state,rows,targets,donors)

    def diagnostics(self):
        if len(self.samples) != sum(map(len,self.groups.values())):
            raise RuntimeError("Missing intervention boundary")
        events = []
        if self.stats:
            for (_,graph,s), (v,u,rv,ru,dcode,dh) in zip(
                    self.samples,torch.cat(self.stats).cpu().tolist(),strict=True):
                v, u = int(v), int(u)
                events.append(dict(graph=graph, **asdict(s), before=v, after=u,
                    before_reach=rv, after_reach=ru, decision_delta=u-v,
                    after_error=u-s.truth if ru >= .5 else None,
                    below_final=ru >= .5 and u < s.final,
                    target_ok=rv >= .5 and v == s.truth,
                    donor_ok=ru >= .5 and u == s.truth+s.delta,
                    changed=(rv >= .5) != (ru >= .5) or (min(rv,ru) >= .5 and u != v),
                    code_l2=dcode, hidden_l2=dh))
        return dict(eligible_graphs=self.eligible, transfers=events)


class Policy:
    def __init__(self, seed):
        self.seed = seed
        self.settings = dict(protocol=PROTOCOL, arm="D-cls", first_step=START,
                             probability=PROBABILITY, amplitudes=list(AMPLITUDES),
                             supervision="all_clean", source="same_graph_same_round",
                             fields=["soft_code","reach_probability","h"])

    def prepare(self, batch, step, slack):
        if step < START:
            return None
        # Independent per-update stream. No consumption of training or teacher RNG.
        rng = Random(f"{PROTOCOL}/{self.seed}/{step}")
        T = int(batch.depth.max()) + slack
        distances = np.where(batch.reached.numpy(),batch.distance.numpy(),-1)
        sources = batch.inputs.source.numpy().argmax(1)
        sizes = batch.inputs.valid.numpy().sum(1)
        eligible = 0
        chosen = []
        for i,H in enumerate(batch.depth.tolist()):
            site = sample(distances[:H+1,i,:sizes[i]],sources[i],T,rng)
            if site is not None:
                eligible += 1
                if rng.random() < self.settings["probability"]:
                    chosen.append((i,int(batch.seeds[i]),site))
        return Transfers(chosen, eligible)
