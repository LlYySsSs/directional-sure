"""Fetch the 122 benchmark files from a fixed FFDNet revision."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from argparse import ArgumentParser
import subprocess
import hashlib

REV = "e787f46df2f374ff3591186706229cb9a0591fea"
BASE = "https://raw.githubusercontent.com/cszn/FFDNet/" + REV + "/testsets/"
MANIFEST = Path(__file__).with_name("images.txt")


def list_files(manifest=MANIFEST):
    for line in manifest.read_text().splitlines():
        key, path = line.split()
        yield key, path


def check(p, key):
    if not p.exists():
        return False
    raw = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == key


def fetch(root, key, rel):
    dest = root / rel
    if check(dest, key):
        return
    if dest.exists():
        raise ValueError(f"Unexpected content at {dest}. Choose a new folder.")
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "4",
            "--max-time",
            "100",
            BASE + rel,
            "-o",
            str(part),
        ],
        check=True,
    )
    if not check(part, key):
        raise ValueError(f"Unexpected content at {rel}")
    part.replace(dest)
    print(rel, flush=True)


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--data", type=Path, default=Path("data"))
    root = arg.parse_args().data
    with ThreadPoolExecutor(6) as pool:
        tasks = [
            pool.submit(fetch, root, k, p)
            for m in (MANIFEST, MANIFEST.with_name("holdout.txt"))
            for k, p in list_files(m)
        ]
        for task in tasks:
            task.result()
    print(f"Checked {len(tasks)} files in {root}")
