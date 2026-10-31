"""CIFAR-10 for the compute nodes (no internet): download, verify and extract on a login node.

    python -m experiments.hdit_jupiter.data --out DIR      # leaves DIR/cifar-10-batches-py
"""
from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

BATCHES = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"        # the published checksum of the tarball (torchvision's CIFAR10.tgz_md5)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(out, url: str = URL, checksum: str = MD5) -> Path:
    """The extracted batches folder; refuses a tarball whose MD5 differs or that lacks a batch file."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tarball = out / Path(url).name
    if not tarball.exists():
        urllib.request.urlretrieve(url, tarball.with_name(tarball.name + ".part"))
        tarball.with_name(tarball.name + ".part").rename(tarball)
    if (found := md5(tarball)) != checksum:
        raise ValueError(f"{tarball}: MD5 {found}, expected {checksum}")
    with tarfile.open(tarball) as archive:
        archive.extractall(out, filter="data")
    folder = out / "cifar-10-batches-py"
    if missing := [name for name in BATCHES if not (folder / name).is_file()]:
        raise ValueError(f"{folder} lacks {missing}")
    return folder


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    print(fetch(ap.parse_args().out))
