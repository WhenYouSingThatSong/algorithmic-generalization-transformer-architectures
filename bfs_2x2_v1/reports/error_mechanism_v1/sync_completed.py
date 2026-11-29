"""Pull only completed immutable stage files; fitting runs locally, not on GPUs."""
import json,subprocess,sys,time,shlex
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REMOTE='/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/bfs_2x2_v1/reports/error_mechanism_v1'
HOST='cuiyuehan@211.81.55.158'
def remote_inventory():
    code="from pathlib import Path;import json;p=Path("+repr(REMOTE+'/raw')+");done=list(p.glob('*_DONE.json'));prefixes=[f.name.replace('_representation_DONE.json','').replace('_causal_DONE.json','') for f in done];print(json.dumps({f.name:f.stat().st_size for f in p.iterdir() if any(f.name.startswith(s+'_') for s in prefixes) and (f.suffix=='.json' or f.stat().st_mtime<__import__('time').time()-20)}))"
    return json.loads(subprocess.check_output(['ssh','-o','ConnectTimeout=15','-p','22',HOST,'python3 -I -c '+shlex.quote(code)],text=True,timeout=60))
def main():
    (ROOT/'raw').mkdir(exist_ok=True)
    while True:
        inv=remote_inventory();changed=False
        for name,size in sorted(inv.items()):
            p=ROOT/'raw'/name
            if p.exists() and p.stat().st_size==size:continue
            tmp=p.with_suffix(p.suffix+'.download')
            subprocess.run(['scp','-P','22',HOST+':'+REMOTE+'/raw/'+name,str(tmp)],check=True,timeout=180)
            assert tmp.stat().st_size==size;tmp.replace(p);changed=True;print('SYNC',name,flush=True)
        if changed:
            subprocess.run([sys.executable,str(ROOT/'analyze_probes.py')],check=True)
        if sum(n.endswith('_causal_DONE.json') for n in inv)==6:
            print('ALL_STAGES_SYNCED',flush=True);break
        time.sleep(45)
if __name__=='__main__':main()
