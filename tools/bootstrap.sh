#!/bin/sh
# One-command setup of a fresh Linux cloud VM, idempotent: the package with its dev extra (pytest, xdist), the pinned
# corpus packages (tests/requirements-corpus.txt), full git history (a test reads it), elan with the toolchain of
# formal/lean-toolchain and the verified core (tools/build_core.py; the suite fails without it). With --lean also
# Mathlib's prebuilt modules (`lake exe cache get`, as tools/lean_cache.py; this VM's proxy needed no login for it).
# Ends with a self-check and prints BOOTSTRAP OK; any failure exits non-zero.
#   tools/bootstrap.sh [--lean]
set -eu
cd "$(dirname "$0")/.."

lean=0
for arg in "$@"; do
    case "$arg" in
        --lean) lean=1 ;;
        *)
            echo "usage: tools/bootstrap.sh [--lean]" >&2
            exit 2
            ;;
    esac
done

if [ "$(git rev-parse --is-shallow-repository)" = true ]; then git fetch -q --unshallow; fi
python -m pip install -q -e ".[dev]" -r tests/requirements-corpus.txt

export PATH="$HOME/.elan/bin:$PATH"
if ! command -v elan >/dev/null 2>&1; then
    curl -sSfL -o "${TMPDIR:-/tmp}/elan-init.sh" https://elan.lean-lang.org/elan-init.sh
    sh "${TMPDIR:-/tmp}/elan-init.sh" -y --default-toolchain none
fi
elan toolchain install "$(cat formal/lean-toolchain)"
# the core's runtime build needs cmake and the gmp and libuv headers
if command -v apt-get >/dev/null 2>&1 && ! dpkg -s cmake libgmp-dev libuv1-dev >/dev/null 2>&1; then
    apt-get update -q && apt-get install -y -q cmake libgmp-dev libuv1-dev
fi
python tools/build_core.py
if [ "$lean" = 1 ]; then
    (cd formal && lake exe cache get)
fi

python - <<'PY'
from importlib.metadata import version
from packaging.requirements import Requirement

checked = 0
for line in open("tests/requirements-corpus.txt"):
    spec = line.split("#")[0].strip()
    # PEP 440: torch 2.14.1+cpu meets ==2.14.1
    if "==" in spec:
        requirement = Requirement(spec)
        found = version(requirement.name)
        assert requirement.specifier.contains(found), f"{requirement.name} {found} fails {requirement.specifier}"
        print(f"{requirement.name} {found}")
        checked += 1
assert checked, "no pinned package found in tests/requirements-corpus.txt"
PY

collected=$(python -m pytest --collect-only -q -m 'not slow and not lean' 2>&1) || {
    printf '%s\n' "$collected" | tail -30
    echo "BOOTSTRAP FAILED: fast-tier collection" >&2
    exit 1
}
printf '%s\n' "$collected" | tail -1

if [ "$lean" = 1 ]; then
    (cd formal && lake --version)
fi
echo "BOOTSTRAP OK"
