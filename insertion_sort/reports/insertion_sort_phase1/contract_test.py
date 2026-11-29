"""Independent outer-loop insertion trace checked against actual CLRS probes."""
import numpy as np

def predecessor(order):
 p=np.arange(len(order))
 for k in range(1,len(order)): p[order[k]]=order[k-1]
 return p

def decode(p):
 p=np.asarray(p,dtype=int); n=len(p)
 roots=np.flatnonzero(p==np.arange(n))
 if len(roots)!=1:return None
 order=[int(roots[0])]
 while len(order)<n:
  nxt=[v for v in range(n) if p[v]==order[-1] and v not in order]
  if len(nxt)!=1:return None
  order.append(nxt[0])
 return np.array(order)

def insertion_trace(values):
 if not len(values):raise ValueError('CLRS requires n>=1')
 order=list(range(len(values))); hints=[(predecessor(order),0,0)]
 for j in range(1,len(order)):
  rank=j
  while rank>0 and values[order[rank-1]]>values[j]:rank-=1
  displaced=order[rank]
  order.pop(j);order.insert(rank,j)
  hints.append((predecessor(order),displaced,j))
 return np.asarray(values)[order],hints

def test():
 from clrs._src.algorithms.sorting import insertion_sort
 cases=[[3,1,2],[1],[2,2,1,2],[5,4,3,2,1],[1,3,2,3,1],[2,2,2],[1,2,3],[-2,0,-2]]
 rng=np.random.RandomState(2025)
 cases += [rng.randint(0,5,n).tolist() for n in [2,8,16,32] for _ in range(25)]
 for values in cases:
  actual,probes=insertion_sort(np.asarray(values,dtype=float).copy())
  out,hints=insertion_trace(values); h=probes['hint']['node']
  assert np.array_equal(out,actual)
  for t,(p,i,j) in enumerate(hints):
   assert np.array_equal(p,h['pred_h']['data'][t])
   assert i==np.argmax(h['i']['data'][t]) and j==np.argmax(h['j']['data'][t])
   order=decode(p); assert order is not None
   expected=sorted(range(t+1),key=lambda v:values[v])+list(range(t+1,len(values)))
   assert order.tolist()==expected
  assert np.array_equal(hints[-1][0],np.asarray(probes['output']['node']['pred']['data']).reshape(-1))
 print('CLRS_CONTRACT_PASS',len(cases),'arrays; every hint and stable identity order checked')
if __name__=='__main__':test()
