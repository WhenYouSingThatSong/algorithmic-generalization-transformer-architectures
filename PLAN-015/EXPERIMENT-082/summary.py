from check import read
from statistics import median
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
F=read('graph_forecast')
R=read('seq_state')
def rows():
    for split in ('DAG','sparse','depth20'):
        for event in ('P3_wrong','P4_loss','P4_first','P5_return','P5_relapse'):
            g=[r for r in F if r['split']==split and r['event']==event]
            fitted=[r for r in g if r['auc']]
            # Compare paired changes within each seed. Do not treat nodes as independent replicates.
            for score in ('auc','ap','macro'):
                def map_score(name):return {r['seed']:float(r[score]) for r in fitted if r['features']==name and r[score]}
                ref=map_score('output')
                for feat in ['core','h','dh','output+local_move','output+h+dh']:
                    full=map_score(feat)
                    assert full.keys()==ref.keys()
                    if not ref:continue
                    delta=[full[s]-ref[s] for s in ref]
                    yield dict(split=split,event=event,metric=score,alternative=feat,valid=len(ref),
                        base=round(median(ref.values()),5),augmented=round(median(full.values()),5),
                        diff=round(median(delta),5),positive=sum(d>0 for d in delta),low=round(min(delta),5),high=round(max(delta),5))
if __name__=='__main__':
    rows_=list(rows())
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows_[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows_)
