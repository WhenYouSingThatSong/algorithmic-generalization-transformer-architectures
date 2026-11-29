import subprocess,sys,json,shlex,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REMOTE='/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/bfs_2x2_v1/reports/parent_update_mechanism_v1';HOST='cuiyuehan@211.81.55.158'
def main():
    while True:
        code="from pathlib import Path;import json,time;r=Path("+repr(REMOTE)+");print(json.dumps({str(p.relative_to(r)):p.stat().st_size for folder in ['raw','gates','logs'] for p in (r/folder).glob('*') if p.is_file() and '.tmp.' not in p.name and p.stat().st_mtime<time.time()-5}))"
        inv=json.loads(subprocess.check_output(['ssh','-o','ConnectTimeout=15','-p','22',HOST,'python3 -I -c '+shlex.quote(code)],text=True,timeout=60));changed=[]
        for name,size in sorted(inv.items()):
            p=ROOT/name
            if p.exists() and p.stat().st_size==size:continue
            p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_name(p.name+'.download');subprocess.run(['scp','-P','22',HOST+':'+REMOTE+'/'+name,str(tmp)],check=True,timeout=180)
            if tmp.stat().st_size==size:tmp.replace(p);changed.append(name)
        if changed:print('SYNC',','.join(changed),flush=True)
        if sum(n.endswith('_evaluation_DONE.json') for n in inv)==12:print('FINAL_SYNC_COMPLETE',flush=True);break
        time.sleep(30)
if __name__=='__main__':main()
