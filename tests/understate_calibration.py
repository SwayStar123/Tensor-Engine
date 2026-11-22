"""Fresh-interpreter measurements of individual confirmation calibration runs."""
import base64
import inspect
import pickle
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import torch

from experiments.fuzz import gate
from tests import disk_cache


def _freeze(run):
    # Some factories close over local variables. Key and execute the graph they actually produce.
    defaults = inspect.signature(gate.slopes).parameters
    kwargs = {k: defaults[k].default for k in ("looks", "steps")} | run.kwargs
    inputs = (run.kind, run.axis, run.optimizer, run.graph(), gate.OPTIMIZERS[run.optimizer], kwargs,
              sorted(run.expected))
    return base64.b64encode(pickle.dumps(inputs)).decode("ascii")


def build_run(snapshot, settings):
    """Replay the reader's Torch settings before deriving and measuring the frozen run."""
    torch.set_num_threads(settings["threads"])
    if torch.get_num_interop_threads() != settings["interop"]:
        torch.set_num_interop_threads(settings["interop"])
    torch.set_default_dtype(getattr(torch, settings["dtype"]))
    torch.use_deterministic_algorithms(settings["deterministic"], warn_only=settings["warn_only"])
    torch.utils.deterministic.fill_uninitialized_memory = settings["fill"]
    if torch.get_float32_matmul_precision() != settings["precision"]:
        torch.set_float32_matmul_precision(settings["precision"])
    torch.backends.mkldnn.enabled, torch.backends.mkldnn.deterministic = settings["mkldnn"]
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = settings["cudnn"]
    kind, axis, name, graph, optimizer, kwargs, expected = pickle.loads(base64.b64decode(snapshot))
    if gate.OPTIMIZERS[name] != optimizer:
        raise ValueError(f"{kind}/{axis}/{name}: optimizer differs between reader and builder")
    run = gate.Run(kind, axis, name, lambda: graph, kwargs, frozenset(expected))
    return pickle.dumps(run.trusted_slopes())


def measure_runs(runs, cpu_budget, root):
    threads = torch.get_num_threads()
    settings = dict(threads=threads, interop=torch.get_num_interop_threads(),
                    dtype=str(torch.get_default_dtype()).removeprefix("torch."),
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                    fill=torch.utils.deterministic.fill_uninitialized_memory,
                    precision=torch.get_float32_matmul_precision(),
                    mkldnn=(torch.backends.mkldnn.enabled, torch.backends.mkldnn.deterministic),
                    cudnn=(torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark))
    experiments = (disk_cache.REPO / "experiments").rglob("*.py")  # test-select: source key only
    sources = disk_cache.KeyedSources([*disk_cache.default_sources(), *experiments])

    def read(snapshot):
        return pickle.loads(disk_cache.payload("understate-run", "tests.understate_calibration:build_run",
                                               (snapshot, settings), sources=sources, root=root))

    # Each launcher waits for payload's own fresh process. Idle xdist workers can leave during a long run.
    with ThreadPoolExecutor(max_workers=max(1, len(runs))) as pool:
        pending, ordered = set(), []
        for run in runs:
            while len(pending) >= max(1, cpu_budget() // threads):
                done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for finished in done:
                    finished.result()
            future = pool.submit(read, _freeze(run))
            pending.add(future)
            ordered.append(future)
        return [f.result() for f in ordered]
