import os,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
while Path('/proc/2331470').exists():time.sleep(20)
assert len(list((root/'raw').glob('*_representation_DONE.json')))==6, 'representation incomplete'
subprocess.run(['/data/cuiyuehan/conda/envs/clrs-new/bin/python','-I','-B','-u',str(root/'run_experiments.py'),'--stage','causal'],check=True)
