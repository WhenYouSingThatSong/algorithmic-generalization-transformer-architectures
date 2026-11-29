"""Read-only provenance and released checkpoint metadata audit."""
import hashlib
import json
from pathlib import Path
import subprocess
import torch

original=Path('/data/cuiyuehan/project/loop_self_correction/algorithmic-generalization-transformer-architectures')
new=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
tracked=subprocess.check_output(['git','-C',str(original),'ls-files','-z']).decode().split('\0')
differences=[]
for name in filter(None,tracked):
    a,b=original/name,new/name
    if not a.is_file(): continue
    if not b.is_file() or a.read_bytes()!=b.read_bytes(): differences.append(name)
result={'commit':subprocess.check_output(['git','-C',str(original),'rev-parse','HEAD']).decode().strip(),
        'tracked_file_differences_original_vs_new':differences}
path=original/'experiments/model_interp/demo_checkpoint/last.ckpt'
ckpt=torch.load(path,map_location='cpu',weights_only=False)
hp=ckpt.get('hyper_parameters',{})
result['released_checkpoint']={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                              'epoch':ckpt.get('epoch'),'global_step':ckpt.get('global_step'),
                              'hyperparameter_keys':list(hp)}
for key in ['model_config','train_config','data_config']:
    result['released_checkpoint'][key]=hp.get(key)
print(json.dumps(result,indent=2,default=str))
