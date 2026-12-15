"""Run a build under `strace` and write its sidecar (`tests/build_sidecar.py`): what it read and did not write, and the
hash of each file it wrote and left, so a recording of the test files can tell a rebuilt product from a changed one.

    python tools/record_build.py --sidecar PATH -- COMMAND [ARGS...]

Paths are relative to the repository root (`--root`), where the command runs."""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests import build_sidecar, strace_reads  # noqa: E402
from tests.scope import Paths, Scope  # noqa: E402
from tests.strace_calls import WRITE  # noqa: E402


def sidecar_of(scope: Scope, accesses, own: str) -> tuple[dict[str, str], list[str]]:
    """(the inputs {key: fingerprint}, the products) of a build's accesses: the paths it read and did not write, the
    files it wrote and left; ``own`` (the sidecar) is neither."""
    paths = Paths(scope, {own})
    written, reads = set(), []
    for access in accesses:
        if (found := paths.of(access)) is not None:
            if access.kind == WRITE:
                written |= found.identities
            elif not found.leaves:
                reads.append((access.kind[0], found))
    made = written | {identity.rpartition("/")[0] or "." for identity in written}
    keys = {f"{kind}:{path}" for kind, found in reads for path in found.charged if path not in made}
    keys |= {f"a:{step}" for _, found in reads for step in found.steps if step not in made}
    return ({key: scope.fingerprint(key) for key in sorted(keys)},
            sorted(path for path in written if os.path.isfile(scope.absolute(path))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sidecar", required=True, help="where the sidecar goes, relative to the repository root")
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository root (default: this one)")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    scope = Scope(str(root))
    sidecar = scope.absolute(Path(args.sidecar).as_posix())
    Path(sidecar).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        env = {**os.environ, "UV_USE_IO_URING": "0"}     # (libuv would run file operations through io_uring, unseen)
        done = subprocess.run([*strace_reads.COMMAND, "-o", str(trace), *args.command], cwd=root, env=env)
        if done.returncode:
            sys.exit(done.returncode)
        inputs, products = sidecar_of(scope, strace_reads.accesses(trace, str(root)), args.sidecar)
    build_sidecar.write(scope, sidecar, inputs, products)


if __name__ == "__main__":
    main()
