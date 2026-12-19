"""Resume after import failure before any evaluation. Do not repeat training seed 42."""
from dispatch110 import P,stage,pair,log,time,json,os,hashlib
if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    assert "PASS 110 cuda" in (P/"pilot.log").read_text()
    assert "ImportError" in (P/"eval-C-42.log").read_text()
    for a in "CD":
        d=P/"runs"/f"{a}-short-42"
        assert not (d/"test_id").exists()
        assert hashlib.sha256((d/"last.pt").read_bytes()).hexdigest()==json.loads((d/"trained.json").read_text())["hashes"]["last.pt"]
    (P/"restart-v2").open("x").write(str(os.getpid()))
    for sd in (42,1234,7,2024,2025,2026,7777):
        if sd!=42:
            for a in "CD":
                time.sleep(4)
                stage(f"train-{a}-{sd}",P/"worker.py","train",a,"short",sd)
        for a in "CD":
            time.sleep(4)
            stage(f"eval-v2-{a}-{sd}",P/"ops/evaluate.py",a,"short",sd)
        pair(sd)
    log("FINISHED")
