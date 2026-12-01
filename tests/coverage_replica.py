"""The release replicas' width conformance (`tests/test_conformance_coverage_replica.py`): each release model that is a
frontier replica (`MODELS`) at its reduced form (`experiments.models.frontier.REDUCED`: every sublayer kind of a block
once), its derivation, and its `module_conformance` measured once per run and shared by its per-parameter coverage
tests (`replica_conformance`)."""
import hashlib
import os
import pickle

import torch

from tensor_engine import ADAM, derive_for, finite_width, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import module_conformance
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
    from its own counts at the measured builds (`counted`), under their laws' stated premises."""
    _, derivation, _ = derived(model)
    return finite_width.declare(derivation, ADAM, counted(model), damping=0.0)


def counted(model: str) -> dict:
    """``model``'s sign reads' P_eff (`finite_width.counted`) at the builds width is measured on: each stack at
    `DEPTH`'s smallest."""
    _, derivation, _ = derived(model)
    return finite_width.counted(derivation, {axis: ratios[0] for axis, ratios in DEPTH.items()})


def build_conformance(capability: str, model: str) -> bytes:
    """``model``'s width conformance at 8 seeds on its `declared` derivation, with the run past every meeting its first
    sweep crosses (`ModuleConformance.past`, its choice in `.sweeps`), pickled, measured on `NUMERICS` and the CPU ``capability`` its entry is keyed
    on."""
    torch.set_num_interop_threads(1)
    found = (torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(), torch.backends.mkldnn.enabled,
             {name: value for name, value in os.environ.items() if name.startswith(THREADING)})
    if found != (capability, int(NUMERICS["OMP_NUM_THREADS"]), True, NUMERICS):
        raise RuntimeError(f"the build runs on {found}, not on its keyed configuration")
    traced, _, rules = derived(model)
    return pickle.dumps(module_conformance(_replicas()[model].build, _example_of(model), traced, declared(model), rules,
                                           ADAM, ratios=DEPTH, seeds=8, allow_unobservable=True, axes=("width",),
                                           past=True))


def _payload(model: str):
    """``model``'s entry, after the previous model's in `MODELS` (one measurement at a time on a machine sharing a cache
    root: two would not fit its memory together; without a root each call builds its own)."""
    if disk_cache.ROOT is not None and (index := MODELS.index(model)):
        _payload(MODELS[index - 1])
    sources = [*default_sources(), *(REPO / "experiments").rglob("*.py")]  # test-select: the builder's key
    inherited = {name: None for name in os.environ if name.startswith(THREADING) and name not in NUMERICS}
    return payload("replica-conformance", "tests.coverage_replica:build_conformance",
                   (torch.backends.cpu.get_cpu_capability(), model), sources, {**NUMERICS, **inherited})


def prebuild() -> None:
    """Build (or read) every model's shared conformance, one at a time (`_payload`): the run's background build
    (`tests.prebuild`)."""
    _payload(MODELS[-1])


def conformance(model: str):
    return pickle.loads(_payload(model))


DIGEST = "replica_conformance_sha256"   # its JUnit property per model, equal on every machine (`tools/replica_digests`)


def digest(model: str) -> str:
    return hashlib.sha256(_payload(model)).hexdigest()
