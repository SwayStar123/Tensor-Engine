"""Scan shipped derivations for desiderata enforcement outcomes.

This is deliberately a manifest rather than introspection: functions in the model zoo also include
parameterised test fixtures, so a callable is not necessarily a supported model configuration.

    python tools/desiderata_scan.py
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tensor_engine import ADAM, MUON, SGD, derive_for  # noqa: E402
from tensor_engine.geometry import PRESETS  # noqa: E402
from tensor_engine.model_zoo import models as M  # noqa: E402

OPTIMIZERS = {
    "adam": ADAM,
    "muon": MUON,
    "sgd": SGD,
}

# Defaults plus each structurally distinct model-zoo path which is used as a shipped example.
MODEL_ZOO = {
    "attention_heads": lambda: M.attention_block(grow="heads"),
    "attention_head_dim": lambda: M.attention_block(grow="head_dim"),
    "cat_norm": M.cat_norm,
    "completep_transformer": M.completep_transformer,
    "copy_sum": M.copy_sum,
    "deep_transformer": M.deep_transformer,
    "dropout_attention": M.dropout_attention,
    "dropout_mlp": M.dropout_mlp,
    "gated_residual": M.gated_residual,
    "gpt": M.gpt,
    "hdit": M.hdit_graph,
    "lookup_mlp": M.lookup_mlp,
    "mlp": M.mlp,
    "prenorm_mlp_stack": M.prenorm_mlp_stack,
    "slow_stream": lambda: M.slow_stream()[0],
    "tied_roundtrip": M.tied_roundtrip,
    "transformer": M.transformer,
    "two_heads": M.two_heads,
}


def _status(derivation) -> str:
    if derivation.coupled_unmet:
        return "falls back"
    if derivation.enforced:
        return "needs case split"
    return "exact"


@cache
def _frontend_graph(name):
    import torch
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import CNN, GPT, Llama, MLP

    builders = {"cnn": CNN, "gpt": GPT, "llama": Llama, "mlp": MLP}
    examples = {
        "cnn": lambda model: (torch.randn(2, 3, 8, 8),),
        "gpt": lambda model: (torch.randint(0, 64, (2, 32)),),
        "llama": lambda model: (torch.randint(0, 64, (2, 32)),),
        "mlp": lambda model: (torch.randn(2, 32),),
    }
    layouts = {"cnn": {"x": "BCHW"}, "gpt": {"idx": "BT"}, "llama": {"idx": "BT"}, "mlp": {"x": "BF"}}
    return trace(builders[name], examples[name], (32, 64), layouts[name], check=False).graph


def cases(include_frontend: bool = True):
    """Yield ``(stable label, graph, optimizer)`` for every advertised scan case."""
    for model, build in MODEL_ZOO.items():
        graph = build()
        for optimizer, descriptor in OPTIMIZERS.items():
            yield f"model_zoo/{model}/{optimizer}", graph, descriptor

    # A geometry includes its stream and optimizer; the gauge does not alter enforcement.
    for geometry, preset in PRESETS.items():
        yield f"geometry/{geometry}", M.deep_transformer(stream=preset.stream), preset.optimizer

    if include_frontend:
        for model in ("cnn", "gpt", "llama", "mlp"):
            graph = _frontend_graph(model)
            for optimizer, descriptor in OPTIMIZERS.items():
                yield f"frontend/{model}/{optimizer}", graph, descriptor


def _derive_case(case):
    label, graph, optimizer = case
    return label, _status(derive_for(graph, optimizer))


def scan(include_frontend: bool = True, jobs: int = 1) -> dict[str, str]:
    """Return the exact enforcement status of every case, keyed by its stable label."""
    selected = list(cases(include_frontend))
    if jobs == 1:
        return dict(map(_derive_case, selected))
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(pool.map(_derive_case, selected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-frontend", action="store_true", help="omit torch frontend models")
    parser.add_argument("-j", "--jobs", type=int, default=1)
    args = parser.parse_args()
    statuses = scan(not args.no_frontend, args.jobs)
    for label, status in statuses.items():
        print(f"{label}: {status}")
    counts = {status: list(statuses.values()).count(status) for status in ("exact", "needs case split", "falls back")}
    print(f"total: {len(statuses)}; " + "; ".join(f"{name}: {count}" for name, count in counts.items()))


if __name__ == "__main__":
    main()
