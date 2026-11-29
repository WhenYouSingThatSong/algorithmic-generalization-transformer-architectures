"""Execute checker definitions only, without importing the remote-data driver."""
import ast
from pathlib import Path
import numpy as np

tree=ast.parse(Path(__file__).with_name('analyze.py').read_text(encoding='utf8'))
functions=ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef)],type_ignores=[])
env={'np':np}
exec(compile(functions,'analyze.py','exec'),env)
# diamond plus one unreachable node; source=0, 3 has valid parents 1 or 2.
adj=np.zeros((1,5,5),bool)
for u,v in [(0,1),(0,2),(1,3),(2,3)]:adj[0,u,v]=adj[0,v,u]=True
env.update(N=5,G=1,gi=np.arange(1)[:,None],vi=np.arange(5)[None,:],adj=adj,
           d=np.array([[0,1,1,2,-1]]),source=np.array([0]))
gt=np.array([[0,0,0,1,4]]);reach=np.array([[1,1,1,1,0]],bool)
check=env['check']
a,c=check(gt,reach,gt,reach,reach);assert a['exact_FS']==a['semantic_FS']==1
p=gt.copy();p[0,3]=2
a,c=check(p,reach,gt,reach,reach);assert a['exact_FS']==0 and a['semantic_FS']==1 and c[0,3]==1
for index,value in [(3,4),(3,3),(0,1),(4,0),(1,99),(1,-1)]:
 p=gt.copy();p[0,index]=value;a,c=check(p,reach,gt,reach,reach);assert a['semantic_FS']==0
p=gt.copy();p[0,1]=3 # 1<->3 cycle, although 3 still has its exact local parent.
a,c=check(p,reach,gt,reach,reach);assert a['locally_exact_but_chain_invalid']>=1 and c[0,3]==0
r=reach.copy();r[0,4]=True
a,c=check(gt,r,gt,reach,reach);assert a['semantic_FS']==0
# Initial partial state is correct relative to its hint, not the final answer.
init=np.arange(5)[None,:];r=np.array([[1,0,0,0,0]],bool)
a,c=check(init,r,init,r,r);assert a['exact_FS']==a['semantic_FS']==1
print('PASS: canonical, alternate parent, source, unreachable, range, cycle, reach, partial hint')
