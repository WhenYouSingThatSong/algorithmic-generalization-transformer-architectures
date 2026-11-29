"""Synthetic semantic cases independent of CLRS/model execution."""
import ast
from pathlib import Path
from collections import deque
import numpy as np
tree=ast.parse((Path(__file__).parent/'evaluate_phase5.py').read_text(encoding='utf8'))
env={'np':np,'deque':deque}
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in ['distances','validity','metric','self_test']:
        exec(compile(ast.Module(body=[node],type_ignores=[]),'verifier','exec'),env)
env['self_test']()
a=np.zeros((1,5,5),bool);a[0,0,[1,2]]=True;a[0,1,3]=True;a[0,2,3]=True
s=np.array([[1,0,0,0,0]]);d=env['distances'](a,s);gt=np.array([[0,0,0,1,4]]);r=d>=0
p=gt.copy();p[0,3]=2
m,_,_=env['metric'](p,r,a,d,gt,r)
assert m['semantic_fs']==100 and m['exact_fs']==0 and m['legal_alternative_mismatch_count']==1
bad=r.copy();bad[0,4]=True
assert env['metric'](p,bad,a,d,gt,r)[0]['semantic_fs']==0
p[0,1]=3;p[0,3]=1
m,local,chain=env['metric'](p,r,a,d,gt,r)
assert m['semantic_fs']==0 and local[0,3] and not chain[0,3]
print('PASS: semantic vs canonical, reach, cycle, local vs chain distinctions')
