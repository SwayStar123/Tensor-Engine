"""The release replicas' width conformance (`tests/test_conformance_coverage_replica.py`): each release model that is a
frontier replica (`MODELS`) at its reduced form (`experiments.models.frontier.REDUCED`: every sublayer kind of a block
once), its derivation, and its `module_conformance` measured once per run and shared by its per-parameter coverage
tests (`replica_conformance`)."""
import hashlib
import os
import pickle
import re
from contextlib import contextmanager
from functools import partial
from unittest import mock
from pathlib import Path

import torch

from tensor_engine import ADAM, derive_for, finite_width, parameterize
from tensor_engine.assumptions import FLOOR_ROWS_CHECK, POOL_OUTPUT_CHECK, SINKHORN_RANGE_CHECK
from tensor_engine.frontend import trace
from tensor_engine.validate import UserModule, module_conformance
from tests import cached
from tests.child_process import REPO
from tests import disk_cache
from tests.disk_cache import default_sources, payload
from tests.known_misses import RELEASE_MODELS

DEPTH = {"depth": (2, 4, 8)}     # the stacks held at 2 blocks while width is measured
# the measurement's numerical configuration, set in its build process, checked there and keyed with the CPU
# capability (the package versions are in the source key): thread counts and limits, MKL's code path and threading
# layer, OpenBLAS's core type and oneDNN's instruction set fix its float reductions whichever process or machine builds
# it; every other inherited variable of these libraries (`THREADING`) is unset in the build and keyed as unset
NUMERICS = {"OMP_NUM_THREADS": "4", "OMP_THREAD_LIMIT": "4", "OMP_DYNAMIC": "FALSE", "MKL_NUM_THREADS": "4",
            "MKL_DOMAIN_NUM_THREADS": "MKL_DOMAIN_ALL=4", "MKL_DYNAMIC": "FALSE", "OPENBLAS_NUM_THREADS": "4",
            "MKL_CBWR": "COMPATIBLE", "MKL_THREADING_LAYER": "GNU", "OPENBLAS_CORETYPE": "HASWELL",
            "ONEDNN_MAX_CPU_ISA": "AVX2"}
THREADING = ("OMP_", "GOMP_", "KMP_", "MKL_", "OPENBLAS_", "GOTO_", "ONEDNN_", "DNNL_")


def _replicas() -> dict:
    from experiments.models.frontier import REDUCED
    return REDUCED


MODELS = tuple(model for model in RELEASE_MODELS if model in _replicas())  # the release models the gate measures


def _example_of(model: str):
    return lambda module: (torch.randint(0, 256, (2, _replicas()[model].seq)),)


@cached.cache
def derived(model: str):
    """``model``'s trace, derivation and rules (deterministic: every process derives the same)."""
    replica = _replicas()[model]
    traced = trace(replica.build, _example_of(model), None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


@cached.cache
def declared(model: str):
    """``model``'s derivation with every sign read's P_eff declared (`finite_width.declare`, damping 0: the sign limit)
    from its own counts (`finite_width.counted`: its uses per step at its member's exposure, 1 for a dense read), under
    the routed law's stated premises (`effective_positions.routed`)."""
    _, derivation, _ = derived(model)
    return finite_width.declare(derivation, ADAM, finite_width.counted(derivation), damping=0.0)


# the runner's declared memory in GB (default: the 16 GB train VM), the widest second-sweep ratio it builds, and the GB
# that needs: ratios 4 .. 16 peak at 12.2 GB (DeepSeek-V4.1) and 12.7 GB (Kimi K3); 8 .. 32 ~38 GB (extrapolated)
# plus four coverage workers at 2-3 GB each
MEMORY_GB = "TENSOR_ENGINE_RUNNER_MEMORY_GB"
WIDEST = {16: (16.0, 13), 64: (None, 50)}
# each memory-carrying cgroup hierarchy (`/proc/self/cgroup`'s controllers: "" is v2's) and its limit file
CGROUP_LIMITS = {"": "memory.max", "memory": "memory.limit_in_bytes"}


def _mounts(root: Path) -> list[tuple[str, str, Path]]:
    """Each cgroup mount (`/proc/self/mountinfo`) as (its hierarchy's `CGROUP_LIMITS` key, the hierarchy path it is
    rooted at, its mount point under ``root``)."""
    unescape = partial(re.compile(r"\\([0-7]{3})").sub, lambda m: chr(int(m[1], 8)))
    found = []
    for line in (root / "proc/self/mountinfo").read_text().splitlines():
        fields = line.split(" ")
        fstype, *_, options = fields[fields.index("-") + 1:]
        key = "" if fstype == "cgroup2" else "memory" if fstype == "cgroup" and "memory" in options.split(",") else None
        if key is not None:
            found.append((key, unescape(fields[3]), root / unescape(fields[4]).lstrip("/")))
    return found


def _limits(root: Path, controller: str, path: str) -> list[int]:
    """The limits on cgroup ``path`` of ``controller``'s hierarchy in every mount that shows it, ancestors included as
    far as each shows them. Fails closed, deliberately: a memory group no mount shows, or with no limit readable in any,
    is refused."""
    name, limits, shown, read = CGROUP_LIMITS[controller], [], [], False
    for key, top, point in _mounts(root):
        if key != controller or not (path == top or path.startswith(top.rstrip("/") + "/")):
            continue
        group = point / path[len(top):].lstrip("/")
        if not group.is_dir():
            continue
        shown.append(point)
        files = [f for d in (group, *group.parents) if d.is_relative_to(point) and (f := d / name).is_file()]
        limits += [int(text) for f in files if (text := f.read_text().strip()) != "max"]
        listed = group / "cgroup.controllers"       # a v2 group's: memory absent there, it has no memory.max
        read |= bool(files) or path == "/" or (not controller and listed.is_file()
                                                and "memory" not in listed.read_text().split())
    if not shown:
        raise ValueError(f"cgroup {path} ({controller or 'v2'}) is on no mount that shows it")
    if not read:
        raise ValueError(f"cgroup {path} carries memory but no {name} is readable on its path under {shown}")
    return limits


def memory_gb(root: Path = Path("/")) -> float:
    """The memory this process may use, in GB: the least of physical memory and every cgroup limit on its path
    (`CGROUP_LIMITS`, ancestors included, found through the mounts in ``root``'s `/proc/self/mountinfo`). A limit
    enforced by an invisible ancestor is not seen; the run then fails loudly by OOM, never with a wrong verdict."""
    limits = [os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")]
    membership = root / "proc/self/cgroup"
    lines = [line.split(":", 2) for line in membership.read_text().splitlines()] if membership.exists() else []
    # memory sits in one hierarchy: on v1, the v2 line (listed even when unmounted) carries none
    on_v1 = any("memory" in controllers.split(",") for _, controllers, _ in lines)
    keys = CGROUP_LIMITS.keys() - ({""} if on_v1 else set())
    for _, controllers, path in lines:
        for controller in set(controllers.split(",")) & keys:
            limits += _limits(root, controller, path)
    return min(limits) / 1e9


def past_widest() -> float | None:
    """The widest second-sweep ratio the runner's declared memory (`MEMORY_GB`) builds (`WIDEST`; None: any), refused
    where this process may use less than it needs (`memory_gb`)."""
    declared_gb = float(os.environ.get(MEMORY_GB, "16"))
    if not (fits := [gb for gb in WIDEST if gb <= declared_gb]):
        raise ValueError(f"{MEMORY_GB}={declared_gb:g}: below every runner the replica measurement is sized for "
                         f"({sorted(WIDEST)} GB)")
    widest, needs = WIDEST[max(fits)]
    if (usable := memory_gb()) < needs:
        raise ValueError(f"{MEMORY_GB}={declared_gb:g}: its sweep needs {needs} GB, this process may use {usable:.1f}")
    return widest


def build_conformance(capability: str, model: str, widest: float | None) -> bytes:
    """``model``'s width conformance at 8 seeds on its `declared` derivation, with the run past every meeting its first
    sweep crosses up to ratio ``widest`` (`ModuleConformance.past`, its choice in `.sweeps`), pickled, measured on
    `NUMERICS` and the CPU ``capability`` its entry is keyed on."""
    torch.set_num_interop_threads(1)
    found = (torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(), torch.backends.mkldnn.enabled,
             {name: value for name, value in os.environ.items() if name.startswith(THREADING)})
    if found != (capability, int(NUMERICS["OMP_NUM_THREADS"]), True, NUMERICS):
        raise RuntimeError(f"the build runs on {found}, not on its keyed configuration")
    traced, _, rules = derived(model)
    return pickle.dumps(module_conformance(_replicas()[model].build, _example_of(model), traced, declared(model), rules,
                                           ADAM, ratios=DEPTH, seeds=8, allow_unobservable=True, axes=("width",),
                                           past=True, past_widest=widest))


def _payload(model: str):
    """``model``'s entry, after the previous model's in `MODELS` (one measurement at a time on a machine sharing a cache
    root: two would not fit its memory together; without a root each call builds its own)."""
    if disk_cache.ROOT is not None and (index := MODELS.index(model)):
        _payload(MODELS[index - 1])
    sources = [*default_sources(), *(REPO / "experiments").rglob("*.py")]  # test-select: the builder's key
    inherited = {name: None for name in os.environ if name.startswith(THREADING) and name not in NUMERICS}
    return payload("replica-conformance", "tests.coverage_replica:build_conformance",
                   (torch.backends.cpu.get_cpu_capability(), model, past_widest()), sources, {**NUMERICS, **inherited})


def prebuild() -> None:
    """Build (or read) every model's shared conformance, one at a time (`_payload`): the run's background build
    (`tests.prebuild`)."""
    _payload(MODELS[-1])


DIGEST = "replica_conformance_sha256"   # its JUnit property per model, equal on every machine (`tools/replica_digests`)


def measured(model: str) -> tuple:
    """``model``'s conformance and the sha256 of the one payload it was read from."""
    data = _payload(model)
    return pickle.loads(data), hashlib.sha256(data).hexdigest()


# per premise check, the executed tensor its margin reads (an input of the source's op by index; None: the source as
# its consumers read it) and a factor taking it past the premise: a floored norm's rows 1e-12 of their moment (below
# eps), a Sinkhorn's logits 1e3 (past H*), a pool's output 1e-6 (below its lower base)
REFUTING = {FLOOR_ROWS_CHECK: (0, 1e-6), SINKHORN_RANGE_CHECK: (0, 1e3), POOL_OUTPUT_CHECK: (None, 1e-6)}


@contextmanager
def refuted(check: str, source: str):
    """Every `UserModule`'s executions with the tensor ``check`` reads at ``source`` scaled past its premise
    (`REFUTING`): a planted refutation of that premise there."""
    index, factor = REFUTING[check]
    real = UserModule.executions

    def scaled(op, xs):
        if index is None:
            return tuple(x * factor if t.name == source else x for t, x in zip(op.inputs, xs))
        return (*xs[:index], xs[index] * factor, *xs[index + 1:]) if op.output.name == source else xs

    def executions(self, ops, seed):
        found = real(self, ops, seed)
        return {op: execs if isinstance(execs, str) else [(scaled(op, xs), w, ctx) for xs, w, ctx in execs]
                for op, execs in found.items()}
    with mock.patch.object(UserModule, "executions", executions):
        yield
