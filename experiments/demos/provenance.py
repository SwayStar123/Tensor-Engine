"""What a generated result depends on, for `seed_design`: the code key (a hash of each project file the generation
loaded or read), the numerical environment it ran in, and the git revision it came from."""
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile

import mpmath
from mpmath import libmp
import numpy as np
import scipy

OWNED = ("tensor_engine", "experiments")    # the project's source and data; installed packages are not the code key


def owned(root, paths):
    """The sorted paths relative to ``root`` of ``paths`` that are files under its `OWNED` directories (not bytecode)."""
    found = set()
    for path in paths:
        path = Path(path).resolve()
        if path.is_file() and path.suffix != ".pyc" and any(path.is_relative_to(root.resolve() / d) for d in OWNED):
            found.add(path.relative_to(root.resolve()).as_posix())
    return sorted(found)


def fingerprint(root, paths):
    """{path: SHA-256 (line endings normalised) of its file under ``root``}, sorted; a missing file is 'missing'."""
    def digest(path):
        file = root / path
        return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if file.is_file() else "missing"
    return {path: digest(path) for path in sorted(paths)}


def _backends(config):
    return {lib: f"{config[lib]['name']} {config[lib]['version']}; {config[lib].get('openblas configuration')}"
            for lib in ("blas", "lapack")}


def environment():
    """Where numbers are generated: the versions and BLAS / LAPACK backends of numpy and scipy (the SVD of a repeated
    singular value, the RNG) and mpmath's version and backend. Recorded, never part of the code key."""
    return {"numpy": {"version": np.__version__, **_backends(np.show_config(mode="dicts")["Build Dependencies"])},
            "scipy": {"version": scipy.__version__, **_backends(scipy.show_config(mode="dicts")["Build Dependencies"])},
            "mpmath": {"version": mpmath.__version__, "backend": libmp.BACKEND}}


def describe(environment):
    return environment if isinstance(environment, str) else "; ".join(
        f"{lib} {', '.join(f'{k} {v}' for k, v in found.items())}" for lib, found in environment.items())


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def head(root, paths):
    """HEAD's revision, provided the tracked files are unmodified and every one of ``paths`` is tracked: the revision
    then is the code of those files."""
    if _git(root, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked files are modified: commit first, a result is recorded against a revision")
    tracked = set(_git(root, "ls-files", "--", *paths).decode().split("\n"))
    if missing := sorted(set(paths) - tracked):
        raise SystemExit(f"untracked files are read by the generation: {missing}")
    return _git(root, "rev-parse", "HEAD").decode().strip()


def checkout(root, revision, destination):
    """The `OWNED` directories of ``revision`` extracted into ``destination``."""
    archive = _git(root, "archive", "--format=tar", revision, *OWNED)
    tarfile.open(fileobj=io.BytesIO(archive)).extractall(destination, filter="data")
