"""The DeepSeek-V4.1 replica's width conformance (`tests/test_conformance_coverage_replica.py`): its derivation, and
its `module_conformance` measured once per run and shared by the per-parameter coverage tests (`replica_conformance`)."""
import hashlib
import os
import pickle

import torch

from tensor_engine import ADAM, derive_for, finite_width, parameterize
from tensor_engine.effective_positions import ISOTROPIC_COTANGENTS
from tensor_engine.frontend import trace
from tensor_engine.validate import module_conformance
from tests import cached
from tests.child_process import REPO
from tests.disk_cache import default_sources, payload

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


def _example(model):
    from experiments.models.frontier import REPLICAS
    return (torch.randint(0, 256, (2, REPLICAS["deepseek_v41"].seq)),)


@cached.cache
def derived():
    """The replica's trace, derivation and rules (deterministic: every process derives the same)."""
    from experiments.models.frontier import REPLICAS
    replica = REPLICAS["deepseek_v41"]
    traced = trace(replica.build, _example, None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


# the gate's declaration: structure establishes no replica read's cotangent law, so its meetings' upper ends rest on
# it; measured evidence, not a derivation: the dense Llama's past-attention kernel P_eff stays <= T at 64 held-out
# seeds (`test_finite_width_executed`); open in todo O21
COTANGENTS = ISOTROPIC_COTANGENTS


@cached.cache
def declared():
    """The replica's derivation with every sign read's P_eff declared (`finite_width.declare`, damping 0: the sign limit)
    as `finite_width.counted` derives it from its counts and structure (`effective_positions.of_read`), under the
    gate's declared cotangent law (`COTANGENTS`)."""
    _, derivation, _ = derived()
    return finite_width.declare(derivation, ADAM, finite_width.counted(derivation, cotangents=COTANGENTS), damping=0.0)


def build_conformance(capability: str) -> bytes:
    """The replica's width conformance at 8 seeds on its `declared` derivation, with the run past its routed
    down-projections' meeting (`ModuleConformance.past`), pickled, measured on `NUMERICS` and the CPU ``capability`` its entry
    is keyed on."""
    from experiments.models.frontier import REPLICAS
    torch.set_num_interop_threads(1)
    found = (torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(), torch.backends.mkldnn.enabled,
             {name: value for name, value in os.environ.items() if name.startswith(THREADING)})
    if found != (capability, int(NUMERICS["OMP_NUM_THREADS"]), True, NUMERICS):
        raise RuntimeError(f"the build runs on {found}, not on its keyed configuration")
    traced, _, rules = derived()
    return pickle.dumps(module_conformance(REPLICAS["deepseek_v41"].build, _example, traced, declared(), rules, ADAM,
                                           ratios=DEPTH, seeds=8, allow_unobservable=True, axes=("width",), past=True))


def _payload():
    sources = [*default_sources(), *(REPO / "experiments").rglob("*.py")]  # test-select: the builder's key
    inherited = {name: None for name in os.environ if name.startswith(THREADING) and name not in NUMERICS}
    return payload("replica-conformance", "tests.coverage_replica:build_conformance",
                   (torch.backends.cpu.get_cpu_capability(),), sources, {**NUMERICS, **inherited})


def prebuild() -> None:
    """Build (or read) the shared conformance: the run's background build (`tests.prebuild`)."""
    _payload()


def conformance():
    return pickle.loads(_payload())


DIGEST = "replica_conformance_sha256"   # its JUnit property: equal on every machine (`tools/replica_digests.py`)


def digest() -> str:
    return hashlib.sha256(_payload()).hexdigest()
