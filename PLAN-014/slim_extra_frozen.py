"""Build the repository subset of the extra frozen collection.

Heavy per-graph tables keep a deterministic 20% graph sample (graph_seed % 5 == 0),
all rounds and all splits; every small summary/probe/log file is kept whole and the
step logs are gzipped. The full collection stays on the server, and the manifest
records both the full-file and the sampled-file SHA-256.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil

HEAVY = ("depth12.csv.gz", "depth16.csv.gz", "depth20.csv.gz", "shift.csv.gz",
         "sparse.csv.gz", "test_id.csv.gz")
# Event-level tables: compressed in full, never sampled (rare events must survive).
GZ_ONLY = ("injection-rounds.csv", "recovery-episodes.csv", "injection-cases.csv")
KEEP_DIRS = ("val-diagnostics", "test_id", "depth20", "depth12", "depth16", "shift", "sparse")
SMALL_LIMIT = 1_500_000


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def sample_rows(rows, keep):
    header = rows[0]
    try:
        column = header.index("graph_seed")
    except ValueError:
        return rows
    kept = [header] + [r for r in rows[1:] if int(r[column]) % keep == 0]
    return kept


def read_rows(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            return list(csv.reader(f))
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def write_gz(path, rows):
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        f.write(text.getvalue())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--keep-mod", type=int, default=5)
    a = ap.parse_args()
    if a.repo.exists():
        shutil.rmtree(a.repo)
    a.repo.mkdir(parents=True)
    manifest = {"keep_mod": a.keep_mod, "groups": {}, "full_root": str(a.full.resolve())}
    groups = sorted(p for p in a.full.iterdir() if p.is_dir() and not p.name.startswith("tmp"))
    for group in groups:
        target = a.repo / group.name
        target.mkdir()
        entry = {"files": {}}
        for item in sorted(group.iterdir()):
            name = item.name
            if item.is_dir():
                if name in KEEP_DIRS and not name.endswith(".csv.gz"):
                    shutil.copytree(item, target / name)
                    entry["files"][name] = {"kind": "dir"}
                continue
            if name in GZ_ONLY:
                out = target / (name + ".gz")
                with gzip.open(out, "wb", compresslevel=9) as f:
                    f.write(item.read_bytes())
                entry["files"][name] = {"kind": "gz_full", "out": out.name,
                                        "rows": max(len(read_rows(item)) - 1, 0),
                                        "bytes_full": item.stat().st_size, "sha256_full": sha(item),
                                        "sha256_kept": sha(out)}
            elif name.endswith(".csv.gz") and name in HEAVY:
                rows = read_rows(item)
                kept = sample_rows(rows, a.keep_mod)
                out = target / name.replace(".csv.gz", ".sample.csv.gz")
                write_gz(out, kept)
                entry["files"][name] = {"kind": "sample", "out": out.name, "rows_full": max(len(rows) - 1, 0),
                                        "rows_kept": max(len(kept) - 1, 0), "sha256_full": sha(item),
                                        "sha256_kept": sha(out)}
            elif name in HEAVY:
                rows = read_rows(item)
                kept = sample_rows(rows, a.keep_mod)
                out = target / name.replace(".csv", ".sample.csv.gz")
                write_gz(out, kept)
                entry["files"][name] = {"kind": "sample", "out": out.name, "rows_full": max(len(rows) - 1, 0),
                                        "rows_kept": max(len(kept) - 1, 0), "sha256_full": sha(item),
                                        "sha256_kept": sha(out)}
            elif name == "steps.jsonl":
                out = target / "steps.jsonl.gz"
                with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
                    f.write(item.read_text(encoding="utf-8"))
                entry["files"][name] = {"kind": "gz", "out": out.name, "lines": len(item.read_text().splitlines()),
                                        "sha256_full": sha(item), "sha256_kept": sha(out)}
            elif item.stat().st_size <= SMALL_LIMIT:
                shutil.copyfile(item, target / name)
                entry["files"][name] = {"kind": "copy", "sha256_kept": sha(target / name)}
            else:
                out = target / (name + ".gz")
                with gzip.open(out, "wb", compresslevel=9) as f:
                    f.write(item.read_bytes())
                entry["files"][name] = {"kind": "gz", "out": out.name, "bytes_full": item.stat().st_size,
                                        "sha256_full": sha(item), "sha256_kept": sha(out)}
        manifest["groups"][group.name] = entry
        print(f"slimmed {group.name}", flush=True)
    (a.repo / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
