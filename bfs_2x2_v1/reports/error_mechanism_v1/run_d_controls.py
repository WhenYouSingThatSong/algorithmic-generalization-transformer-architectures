from pathlib import Path
import sys,subprocess,json
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root))
from run_experiments import load_model,validate,digest
controls=[]
for g in 'AB':
 m,c,info=load_model(g,42);controls.append(dict(checkpoint=info,validation=validate(m,g,42)));assert digest(m)==info['weights_sha256']
(root/'raw/AB_HOOK_VALIDATION.json').write_text(json.dumps(controls,indent=2))
subprocess.run(['/data/cuiyuehan/conda/envs/clrs-new/bin/python','-I','-B','-u',str(root/'run_experiments.py'),'--stage','causal','--group','D'],check=True)
