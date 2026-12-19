from analyze import *
total=0
for split in ("sparse","depth20"):
 for seed in seeds:
  ref=None
  for a in arms:
   p=case(a,split,seed)
   table=[r for r in rows(p/"sites.csv") if r["mode"] in ("fields","fields_h","soft")]
   by=defaultdict(list)
   sites={}
   for r in table:
    key=(r["graph"],r["anchor"])
    by[key].append((r["mode"],r["delta"],r["node"]))
    sites[key+(r["mode"],r["delta"])]=(r["node"],r["donor"])
    if r["mode"]!="soft" and r["before_r"]=="1" and r["target_before"]=="1":
     assert int(r["after"])-int(r["before"])==int(r["delta"])
   assert all(len(b)==6 and len(set(u[2] for u in b))==1 for b in by.values())
   if ref is None:ref=sites
   assert sites==ref
   total+=len(table)
print(total)
