"""Serial, one idle H100 at a time. GPU 6 first. From the repository root."""
import json,os,sys,time,hashlib,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
since=time.monotonic()


def idle():
    def query(args):
        return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True)
    rows=query(['--query-gpu=index,name,memory.used,utilization.gpu'])
    available=set()
    for row in rows.splitlines():
        i,name,mem,util=map(str.strip,row.split(','))
        if 'H100' in name and int(mem)<100 and int(util)==0:
            if not query(['-i',i,'--query-compute-apps=pid']).strip():
                available.add(i)
    return available


def choose():
    while time.monotonic()-since<7200:
        candidates=idle()
        if candidates:
            time.sleep(3)
            candidates &= idle()
            if candidates:
                return sorted(candidates,key=lambda x:(x!='6',x))[0]
        print('waiting',time.strftime('%F %T'),flush=True)
        time.sleep(20)
    raise TimeoutError('no idle card')


def adapt(stage):
    src=root/(stage+'_pair.py')
    dst=root/(stage+'_any.py')
    needle="os.environ['CUDA_VISIBLE_DEVICES']=='6'"
    code=src.read_text()
    assert code.count(needle)==1
    code=code.replace(needle,"os.environ['CUDA_VISIBLE_DEVICES']==os.environ['P017_SELECTED_GPU']")
    if dst.exists():
        assert dst.read_text()==code
    else:
        with dst.open('x') as f: f.write(code)
    return dst


def main():
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    for stage in ('train','eval'):
        path=adapt(stage)
        for seed in (2026,42,1234):
            for arm in (('ordinary','hold','semantic') if stage=='train' else ('ordinary','initial','hold','semantic')):
                key=('' if stage=='train' else 'eval-')+str(seed)+'-'+arm
                folder=root/key
                if (folder/('pair.json' if stage=='train' else 'done.json')).exists():
                    print('complete',key);continue
                log=root/(key+'.log')
                assert not folder.exists() and not log.exists()
                gpu=choose()
                print(time.strftime('%F %T'),key,'GPU',gpu,flush=True)
                env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_DEVICE_ORDER='PCI_BUS_ID',
                         P017_SELECTED_GPU=gpu,CUDA_VISIBLE_DEVICES=gpu)
                with log.open('x') as f:
                    subprocess.run([sys.executable,'-Bu',str(path),str(seed),arm],env=env,
                                   check=True,stdout=f,stderr=subprocess.STDOUT)
                print('done',key,log.read_text().splitlines()[-1],flush=True)
                time.sleep(3)
    subprocess.run([sys.executable,'-B',str(root/'ledger.py'),'collect'],check=True)


if __name__=='__main__':
    main()
