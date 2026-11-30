"""Scan shipped derivations for desiderata-enforcement outcomes."""
from __future__ import annotations

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache
from itertools import groupby
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, SGD, Mono, derive_for  # noqa: E402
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
    "attention_norm_unit": lambda: M.attention_block("norm", unit=True),
    "attention_scaled": lambda: M.attention_block("scaled"),
    "cat_norm": M.cat_norm,
    "completep_transformer": M.completep_transformer,
    "copy_sum": M.copy_sum,
    "copy_sum_frozen": lambda: M.copy_sum(trainable=False),
    "copy_sum_growing_slot": lambda: M.copy_sum(grow_slot=True),
    "deep_transformer": M.deep_transformer,
    "deep_transformer_alpha_half": lambda: M.deep_transformer(branch_scale=Mono.of(depth="-1/2")),
    "deep_transformer_biases": lambda: M.deep_transformer(biases=True),
    "deep_transformer_fixed_heads": lambda: M.deep_transformer(scale_heads=False),
    "deep_transformer_gqa": lambda: M.deep_transformer(kv_groups=True),
    "deep_transformer_gqa_fixed_heads": lambda: M.deep_transformer(kv_groups=True, scale_heads=False),
    "deep_transformer_logit_scale": lambda: M.deep_transformer(logit_scale=True),
    "deep_transformer_modern": lambda: M.deep_transformer(modern=True),
    "deep_transformer_normalized": lambda: M.deep_transformer(stream="normalized"),
    "deep_transformer_position_lookup": lambda: M.deep_transformer(pos_embed=True),
    "deep_transformer_tied": lambda: M.deep_transformer(tied=True),
    "deep_transformer_tied_depth": lambda: M.deep_transformer(tied_depth=True),
    "deep_transformer_modern_tied_depth": lambda: M.deep_transformer(modern=True, tied_depth=True),
    "dropout_attention": M.dropout_attention,
    "dropout_attention_example": lambda: M.dropout_attention(per="example"),
    "dropout_attention_fixed_seq": lambda: M.dropout_attention(seq=False),
    "dropout_mlp": M.dropout_mlp,
    "dropout_mlp_example": lambda: M.dropout_mlp(per="example"),
    "dropout_stack_alpha_half": lambda: M.dropout_stack(Fraction(1, 2)),
    "dropout_stack_example": lambda: M.dropout_stack(1, per="example"),
    "gated_residual": M.gated_residual,
    "gated_residual_broadcast": lambda: M.gated_residual(broadcast=True),
    "gpt": M.gpt,
    "hdit": M.hdit_graph,
    "lookup_mlp": M.lookup_mlp,
    "lookup_mlp_fixed_vocab": lambda: M.lookup_mlp(vocab_grows=False),
    "lookup_mlp_positions": lambda: M.lookup_mlp(positions=True),
    "lookup_mlp_tied": lambda: M.lookup_mlp(tied=True),
    "mlp": M.mlp,
    "mlp_tanh_no_bias": lambda: M.mlp(depth=3, act="tanh", biases=False),
    "mlp_unit_bias": lambda: M.mlp(zero_bias=False),
    "multi_stream": M.multi_stream,
    "multi_stream_sigmoid": lambda: M.multi_stream(mixing="sigmoid"),
    "prenorm_mlp_stack": M.prenorm_mlp_stack,
    "prenorm_mlp_stack_gains": lambda: M.prenorm_mlp_stack(gain=True, final_gain=True),
    "prenorm_mlp_stack_normalized": lambda: M.prenorm_mlp_stack(stream="normalized"),
    "prenorm_tanh_stack": lambda: M.prenorm_tanh_stack(Fraction(1, 2)),
    "slow_stream": lambda: M.slow_stream()[0],
    "tied_roundtrip": M.tied_roundtrip,
    "untied_roundtrip": lambda: M.tied_roundtrip(tied=False),
    "transformer": M.transformer,
    "transformer_glu": lambda: M.transformer(glu=True),
    "transformer_heads": lambda: M.transformer(scale_heads=True),
    "transformer_qk_norm": lambda: M.transformer(qk_norm=True),
    "two_heads": M.two_heads,
    "two_heads_detached": lambda: M.two_heads(detach=True),
}


def _outcome(derivation) -> dict:
    return {
        "enforced": dict(derivation.enforced),
        "coupled_unmet": dict(derivation.coupled_unmet),
        "conflicts": {ray: str(conflict) for ray, conflict in derivation.desiderata_conflicts.items()},
        "unresolved": {ray: str(found) for ray, found in derivation.desiderata_unresolved.items()},
    }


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
    return trace(builders[name], examples[name], (32, 64), layouts[name]).graph


def cases(include_frontend: bool):
    """Yield ``(stable label, graph builder, optimizer)`` for every advertised scan case."""
    for model, build in MODEL_ZOO.items():
        build = cache(build)            # one graph for the optimizers
        for optimizer, descriptor in OPTIMIZERS.items():
            yield f"model_zoo/{model}/{optimizer}", build, descriptor

    # A geometry includes its stream and optimizer; the gauge does not alter enforcement.
    for geometry, preset in PRESETS.items():
        yield f"geometry/{geometry}", lambda stream=preset.stream: M.deep_transformer(stream=stream), preset.optimizer

    if include_frontend:
        for model in ("cnn", "gpt", "llama", "mlp"):
            for optimizer, descriptor in OPTIMIZERS.items():
                yield f"frontend/{model}/{optimizer}", lambda model=model: _frontend_graph(model), descriptor


def _derive_case(case):
    label, build, optimizer = case
    return label, _outcome(derive_for(build(), optimizer))


def _derive_labels(labels):
    # Graphs hold closures, so each worker builds the graph once for its batch of optimizers.
    return [_derive_case(case) for case in cases(labels[0].startswith("frontend/")) if case[0] in labels]


def scan(include_frontend: bool = True, jobs: int = 1) -> dict[str, dict]:
    """Return exact enforcement evidence for every case, keyed by its stable label."""
    selected = list(cases(include_frontend))
    if jobs == 1:
        return dict(map(_derive_case, selected))
    labels = (label for label, _, _ in selected)
    batches = [tuple(batch) for _, batch in groupby(labels, lambda label: label.split("/")[:2])]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(result for batch in pool.map(_derive_labels, batches) for result in batch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-frontend", action="store_true", help="omit torch frontend models")
    parser.add_argument("-j", "--jobs", type=int, default=1)
    args = parser.parse_args()
    statuses = scan(not args.no_frontend, args.jobs)
    for label, outcome in statuses.items():
        print(f"{label}: enforced={outcome['enforced']}; coupled_unmet={outcome['coupled_unmet']}; "
              f"conflicts={outcome['conflicts']}; unresolved={outcome['unresolved']}")
    print(f"total: {len(statuses)}")


if __name__ == "__main__":
    main()
