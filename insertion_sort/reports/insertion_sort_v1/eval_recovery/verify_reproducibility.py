import json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
a=json.loads((root/'evaluation_summary.json').read_text())
b=json.loads((root/'repeat/evaluation_summary.json').read_text())
result={'full_repeat':True,'checkpoint_unchanged':a['checkpoint_sha256_before']==a['checkpoint_sha256_after']==b['checkpoint_sha256_before']==b['checkpoint_sha256_after'],'sizes':[]}
assert result['checkpoint_unchanged']
for x,y in zip(a['sizes'],b['sizes']):
    n=x['n'];pa=np.load(root/f'trajectories_n{n}.npz');pb=np.load(root/f'repeat/trajectories_n{n}.npz')
    identical=all(np.array_equal(pa[k],pb[k]) for k in pa.files)
    assert identical and x['primary']==y['primary'] and x['extra_8']==y['extra_8']
    pred=pa['parent'];im=pa['i'];jm=pa['j'];gt=pa['truth']
    frozen=(pred[-9:]==pred[-1:]).all(axis=(0,2))&(im[-9:]==im[-1:]).all(0)&(jm[-9:]==jm[-1:]).all(0)
    wrong=~(pred[-1]==gt).all(1)
    result['sizes'].append({'n':n,'all_inputs_and_trajectories_identical':identical,'primary_metrics_identical':True,'last_9_observed_semantic_states_identical_and_wrong':int((frozen&wrong).sum()),'graphs':len(gt)})
assert (root/'loop_accuracy.csv').read_bytes()==(root/'repeat/loop_accuracy.csv').read_bytes()
assert (root/'error_recovery.csv').read_bytes()==(root/'repeat/error_recovery.csv').read_bytes()
result['csv_byte_identical']=True
(root/'reproducibility.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
