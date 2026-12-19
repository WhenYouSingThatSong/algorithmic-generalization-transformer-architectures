"""Recheck archived sparse interventions. Run beside first_break.py, same cwd."""
from contextlib import ExitStack
import gzip

import first_break as fb
from first_break import np, csv, verify, json, Path, Counter, check, CASES, SEEDS, sys


def compare(seed, examples, signatures, sites):
    totals = {}
    with ExitStack() as stack:
        def archive(m, name):
            key = f"{m}-{seed}-sparse/{name}.npz"
            verify(CASES / key, signatures[key])
            return stack.enter_context(np.load(CASES / key))
        raw = {m: archive(m, "FR") for m in "CD"}
        alt = {m: archive(m, "interventions") for m in "CD"}
        for key, h, s, u, w, d in examples[:100]:
            truth = d[-1]
            ix = np.arange(len(u)) != s
            for anchor in (0, 50):
                t = h + anchor
                good = ix.copy()
                next_good = ix.copy()
                for m in "CD":
                    prev, nxt = raw[m][key][t-1:t+1]
                    check(np.array_equal(nxt, alt[m][f"{key}_{anchor}_identity"][0]), key)
                    good &= (prev[:, 0] == truth) & (prev[:, 1] == 1)
                    next_good &= (nxt[:, 0] == truth) & (nxt[:, 1] == 1)
                good[s] = True
                for delta in (-1, 1):
                    for mode in ("fields", "fields_h", "soft"):
                        k = anchor, delta, mode
                        count = totals.setdefault(k, Counter())
                        pair = [sites[m, seed, key, anchor, mode, delta] for m in "CD"]
                        v = int(pair[0]["node"])
                        check(all(int(r["node"]) == v and int(r["t"]) == t for r in pair), key)
                        check(pair[0]["donor"] == pair[1]["donor"], key)
                        count["graphs"] += 1
                        check(v != s and all(int(r["node"]) == int(r["target"]) for r in pair), key)
                        if not good[v] or not all(int(r["after_r"]) == 1 and
                                  int(r["after"]) == truth[v]+delta for r in pair):
                            continue
                        count["active"] += 1
                        # Only direct children correct now and on both unperturbed next steps.
                        # All their direct parents have correct hard fields before the edit.
                        child = (u == v).any(-1) & good & next_good & ix
                        child &= (good[u] | (u < 0)).all(-1)
                        edited = truth.copy()
                        edited[v] += delta
                        expected = np.where(u >= 0, edited[u]+w, 10000).min(-1)
                        vulnerable = child & (expected == truth+delta)
                        count["children"] += int(child.sum())
                        count["vulnerable"] += int(vulnerable.sum())
                        count["vuln_graphs"] += int(vulnerable.any())
                        count["target_ok"] += int(next_good[v])
                        for m in "CD":
                            post = alt[m][f"{key}_{anchor}_{mode}_{delta}"][0]
                            ok = (post[:, 0] == truth) & (post[:, 1] == 1)
                            if vulnerable.any():
                                count[m+"_graph_loss_sum"] += float((~ok[vulnerable]).mean())
                            count[m+"_lost"] += int((child & ~ok).sum())
                            count[m+"_vuln_lost"] += int((vulnerable & ~ok).sum())
                            count[m+"_vuln_follow"] += int((vulnerable & (post[:, 0] == expected)
                                                              & (post[:, 1] == 1)).sum())
                            count[m+"_target_lost"] += int(next_good[v] and not ok[v])
    for (a, delta, mode), count in totals.items():
        check(count["graphs"] == 100 and count["active"] > 0, count)
        yield dict(seed=seed, anchor=a, delta=delta, mode=mode, **count)


def main():
    manifest = json.loads(Path("manifest.json").read_text())["files"]
    for name in ("sites.csv.gz", "spec.json", "sparse-index.csv", "cases-done.json"):
        verify(Path(name), manifest[name])
    with gzip.open("sites.csv.gz", "rt") as f:
        sites = {(r["case"], int(r["seed"]), r["graph"], int(r["anchor"]),
                  r["mode"], int(r["delta"])): r for r in csv.DictReader(f)
                 if r["split"] == "sparse" and r["case"] in ("C", "D") and
                 r["mode"] in ("fields", "fields_h", "soft")}
    examples = list(fb.graphs("sparse", json.loads(Path("spec.json").read_text())))
    signatures = json.loads(Path("cases-done.json").read_text())["files"]
    output = [row for seed in SEEDS for row in compare(seed, examples, signatures, sites)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
    main()
