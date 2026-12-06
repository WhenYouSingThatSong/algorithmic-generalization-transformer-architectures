"""Fetch just the pinned source/data files used by the author baselines."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen
from shutil import copyfileobj

HERE = Path(__file__).resolve().parent
PAL = "https://raw.githubusercontent.com/facebookresearch/pal/ea05442d229ae5ee4e179de6bc0cf770f76ea03f/"
KOHLI = "https://raw.githubusercontent.com/OSU-NLP-Group/Loop-Think-Generalize/bb22b192977b1b136fde985c8e7a2392d172d97a/"
RUN_CSP = "https://raw.githubusercontent.com/toenshoff/RUN-CSP/946a5ac01ce04a718a5502f16ad164a32917be60/data/"
ARCHIVES = {
    "3COL_100_Train": "11af204a81604df9a0f35771c89ebb884b31e6ac",
    "3COL_100_Eval": "179eb8892a84410ec8719a7c4b21cee06c4e646c",
    "3COL_150_Eval": "c7a866bfc25042999d7a42be348a4378e6b1625d",
}
PAL_FILES = {"src/cot/data/data_processing.py": "3c36b49cd0b898adc3561c306643fc383bed3060",
             "src/cot/config.py": "fee5b1cb77d03f1fe69ca5902307c46e34e29edd",
             "LICENSE.md": "784bc7df4b2e3238bb46f7aec248cc127a6f370e"}
KG_FILE = "0423734edaa0c9447e3b824843adc7a16a756af6"


def blob_id(path):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, path, expected):
    if path.is_file() and blob_id(path) == expected:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with urlopen(url, timeout=180) as response, temp.open("wb") as out:
            copyfileobj(response, out)
        if blob_id(temp) != expected:
            raise ValueError(f"Source checksum mismatch: {url}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=["poly", "kg", "coloring"])
    parser.add_argument("--directory", type=Path, default=HERE / "data")
    args = parser.parse_args()
    for task in args.tasks:
        if task == "poly":
            for name, digest in PAL_FILES.items():
                fetch(PAL + name, args.directory / "pal" / name, digest)
        elif task == "kg":
            for name, digest in [("getNhopfact.py", KG_FILE), ("LICENSE", "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64")]:
                fetch(KOHLI + name, args.directory / "kohli" / name, digest)
        else:
            for name, digest in ARCHIVES.items():
                filename = name + ".tar.bz2"
                fetch(RUN_CSP + filename, args.directory / filename, digest)
        print(f"Verified {task} sources in {args.directory}", flush=True)


if __name__ == "__main__":
    main()
