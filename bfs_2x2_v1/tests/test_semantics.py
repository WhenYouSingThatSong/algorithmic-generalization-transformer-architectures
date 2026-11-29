"""Torch semantic verifier must agree with the Phase5 numpy verifier (extracted via AST, not imported)."""
import ast
from tests.helpers import NEW_ROOT, fixed_test_batch
from collections import deque
import numpy as np
import torch
from core.semantics import distances, node_validity, parent_validity


def phase5_functions() -> dict:
    tree = ast.parse((NEW_ROOT/'reports/bfs_phase5/evaluate_phase5.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('distances', 'validity')]
    namespace = dict(np=np, deque=deque)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'phase5', 'exec'), namespace)
    return namespace


def test_phase5_self_test_cases():
    a = torch.zeros(1, 5, 5)
    a[0, 0, [1, 2]] = 1
    a[0, 1, 3] = 1
    a[0, 2, 3] = 1
    s = torch.tensor([[1., 0, 0, 0, 0]])
    d = distances(a, s)
    assert d.tolist() == [[0, 1, 1, 2, -1]]
    p = torch.tensor([[0, 0, 0, 2, 4]])
    assert parent_validity(p, a, d).all()
    for index, value in [(0, 1), (3, 0), (3, 4), (3, 8), (4, 0), (1, 3)]:
        bad = p.clone()
        bad[0, index] = value
        assert not parent_validity(bad, a, d)[0, index]
    assert distances(a, torch.tensor([[0., 0, 0, 1, 0]])).tolist() == [[-1, -1, -1, 0, -1]]


def test_matches_phase5_on_fixed_test_data():
    ref = phase5_functions()
    generator = torch.Generator().manual_seed(0)
    report = {}
    for n, count in ((32, 256), (128, 32)):
        b = fixed_test_batch(n, count)
        d = distances(b['adj'], b['s'])
        d_ref = ref['distances'](b['adj'].numpy() > .5, b['s'].numpy())
        assert np.array_equal(d.numpy(), d_ref)
        candidates = [b['out'], torch.randint(n, b['out'].shape, generator=generator),
                      torch.where(torch.rand(b['out'].shape, generator=generator) < .2, torch.arange(n)[None], b['out'])]
        for parent in candidates:
            mine = parent_validity(parent, b['adj'], d).numpy()
            theirs = ref['validity'](parent.numpy(), b['adj'].numpy() > .5, d_ref)
            assert np.array_equal(mine, theirs)
        assert node_validity(b['out'], b['final_reach'] > .5, b['adj'], d).all(), 'CLRS labels must be semantically valid'
        report[n] = dict(graphs=count, unreachable_nodes=int((d < 0).sum()))
    return report
