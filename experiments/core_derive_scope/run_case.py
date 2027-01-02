"""One derivation (+ the golden's parameterize calls) for profiling: python run_case.py {small|hf|kimi} [repeat]."""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402

torch.set_num_threads(1)


def small():
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    return GRAPHS["transformer"](), OPTIMIZERS["adam"]


def hf():
    from experiments.lint_demo import traced
    from tensor_engine import ADAM
    return traced("hf_llama").graph, ADAM


def kimi():
    from experiments.frontier_rules import OPTIMIZERS
    from experiments.models.frontier import REDUCED
    from tensor_engine import trace
    from tensor_engine.objectives import CROSS_ENTROPY
    replica = REDUCED["kimi_k3"]
    torch.manual_seed(0)
    traced = trace(replica.build, lambda m: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
                   axes=replica.trace_axes, objective=CROSS_ENTROPY)
    return traced.graph, OPTIMIZERS["hyperp"]


if __name__ == "__main__":
    from tensor_engine import derive_for, parameterize
    from tensor_engine import core
    from tests.derivation_grid import RULE_SETTINGS
    case = sys.argv[1]
    t0 = time.perf_counter()
    graph, opt = globals()[case]()
    t1 = time.perf_counter()
    d = derive_for(graph, opt)
    t2 = time.perf_counter()
    rules = [parameterize(d, opt, gauge, ts) for gauge, ts in RULE_SETTINGS]
    t3 = time.perf_counter()
    print(f"{case}: core={core.available()} ops={len(graph.ops)} params={len(graph.params)} "
          f"build={t1 - t0:.2f}s derive_for={t2 - t1:.2f}s parameterize={t3 - t2:.2f}s", flush=True)
