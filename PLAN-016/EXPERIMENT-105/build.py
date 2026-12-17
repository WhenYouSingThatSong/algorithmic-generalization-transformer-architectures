"""Build private copies with small, source-checked changes. Run from the repository root."""
from pathlib import Path
import hashlib, json, difflib
P = Path("PLAN-014")
HERE = Path(__file__).resolve().parent
PIN = dict(stage1_train="b07f0b9dafef2da1d05b7bfd79c7f96e5b49c70b0060f03ee15f142e9c0cdce7",
           stage1_data="50735915d78c3ae99aa36cb43a7730cacc3ab2a546230cb7bf40c9f4dfa380e6",
           stage1_model="a569f832ff3a55c18e802ada5e45b486ce5ad62c76c41b228445eaa8754d4d2a",
           stage2_transfer="223c8bf6d0302739979cba3d870eb8e47c66fa84d89d90c88fddbaff47f6aa99",
           stage2_sites="dbfb1056e8f933a6629fd436ceec9cd33f0c2bba9e04c9fd1305ecc76d0d8ba4")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    files = {}
    for name, hash_ in PIN.items():
        path = P/(name+".py")
        if sha(path) != hash_:
            raise ValueError(path)
        files[name] = path.read_text()
    diff = []
    def patch(name, dest, changes):
        old = new = files[name]
        for before, after in changes:
            if new.count(before) != 1:
                raise ValueError(before)
            new = new.replace(before, after)
        compile(new, dest, "exec")
        diff.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True), name, dest))
        (HERE/dest).open("x").write(new)
    patch("stage1_train","fit105.py",[
        ("from dataclasses import asdict","from dataclasses import asdict, replace"),
        ("yield round_loss(out, batch.inputs, batch.target(t))",
         """inputs = batch.inputs
            if slack == 0:
                inputs = replace(inputs, valid=inputs.valid & (batch.depth >= t)[:, None])
            yield round_loss(out, inputs, batch.target(t))"""),
        ("slack = slack_rng.randint(2, 6)", "slack = policy.slack(slack_rng)"),
        ("diagnostics = {}", """diagnostics = dict(H=batch.depth.tolist())""")])
    patch("stage2_transfer","policy105.py",[
        ("def __init__(self, seed):","def __init__(self, seed, arm, hold):"),
        ("        self.seed = seed", """        self.seed = seed
        self.hold, self.arm = hold, arm"""),
        ("    def prepare(self, batch, step, slack):", """        self.settings.update(experiment="PLAN-016/105", arm=arm+"-cls", hold=hold,
                             probability=.25 if arm=="D" else 0.,
                             supervision="through_H" if hold=="none" else "all_clean",
                             phases=("active" if hold=="none" else "active+stable") if arm=="D" else "none")
    def slack(self, rng):
        return 0 if self.hold=="none" else rng.randint(10,20)

    def prepare(self, batch, step, slack):
        if self.arm=="C":
            return None"""),
        ("sources[i],T,rng)", """sources[i],max(T,H+1),rng,
                          phase="active" if self.hold=="none" else None)"""),
        ("                    chosen.append", """                    if not (1 <= site.t < T and (site.t < H or self.hold=="long")):
                        raise ValueError("invalid intervention time")
                    chosen.append""")])
    (HERE/"changes.diff").open("x").writelines(diff)

if __name__ == "__main__":
    build()
