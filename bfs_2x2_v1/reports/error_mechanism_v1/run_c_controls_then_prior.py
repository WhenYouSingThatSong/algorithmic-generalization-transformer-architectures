import subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
py='/data/cuiyuehan/conda/envs/clrs-new/bin/python'
subprocess.run([py,'-I','-B','-u',str(root/'run_experiments.py'),'--stage','causal','--group','C'],check=True)
subprocess.run([py,'-I','-B','-u',str(root/'collect_previous_change.py')],check=True)
