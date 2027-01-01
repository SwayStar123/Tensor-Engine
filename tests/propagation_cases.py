"""The cases that probe how a fixed init weight acts on a change of its input (todo P0.7.1): every graph in which some
linear use has fan_in > fan_out (a contraction: readouts, tied heads, GQA's shared K/V, LoRA's A, routers, MLA down
projections), where a Gaussian W's action on a change is Theta(1) coherent only if the change was built through W^T.

`snapshot` records the engine's exponents at the contractions (the input's and the output's change, the weight's init and
update scales, its gradient), per graph and optimizer (or the derivation's error, if none is stable). `tests/golden/propagation_preregistered.json` freezes what the
engine predicted BEFORE the reading was derived (`Assumptions.delta_propagation`, 'spectral' and 'independent'), with the Tensor
Programs limit's orders and the measured values where they exist; `tests/test_propagation_prereg.py` compares the
derived reading with it. Regenerate with `python tools/propagation_prereg.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from tensor_engine.errors import LimitRefusal
from tensor_engine import ADAM, MUON, SGD, Assumptions, derive_for
from tensor_engine.provenance import contractions
from tensor_engine.solve import DerivationError

from tensor_engine.model_zoo import models as M
from . import tp_models as T

OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "muon": MUON}
TF_BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


@dataclass(frozen=True)
class Case:
    """A graph with the sizes the Tensor Programs limit runs it at (``base``; None: the limit has no rule for some op)."""
    name: str
    build: object                      # () -> Graph
    why: str                           # what the case probes
    base: dict | None = None
    base_depth: dict = field(default_factory=dict)
    assumptions: dict = field(default_factory=dict)       # Assumptions kwargs (other than the propagation reading)


def _lora() -> object:
    return T.lora_block()


CASES: tuple[Case, ...] = (
    # readouts: the layer's whole input change is built through its own transpose (engine finding 7)
    Case("mlp_readout", lambda: M.mlp(2), "readout of an MLP", MLP_BASE),
    Case("mlp_tanh_readout", lambda: M.mlp(3, "tanh"), "readout of a deeper tanh MLP", MLP_BASE),
    Case("mlp_zero_readout", T.mlp_zero_readout, "zero-init readout: hidden changes from step 2", MLP_BASE),
    Case("transformer_unembed", lambda: M.deep_transformer(), "an untied unembedding", TF_BASE, {"stream": 2}),
    Case("transformer_head_dim_unembed", lambda: M.deep_transformer(scale_heads=False),
         "an untied unembedding, width in head_dim", TF_BASE, {"stream": 2}),
    # tied heads and shared QK (todo P0.5): weight reuse
    Case("transformer_tied_head", lambda: M.deep_transformer(tied=True), "tied embedding / unembedding", TF_BASE,
         {"stream": 2}),
    Case("tied_unit_logits", T.unit(lambda: M.deep_transformer(tied=True), "unembed"),
         "tied head with unit logits", TF_BASE, {"stream": 2}),
    Case("tied_through_projection", T.tied_through_projection, "a tied head reading its embedding through a projection"),
    Case("mlp_tied_autoencoder", T.mlp_autoencoder_tied, "W then W^T in sequence", {**MLP_BASE, "code": 16}),
    Case("shared_qk", lambda: T.attention_graph(shared_qk=True), "shared query / key projection, heads grow", TF_BASE),
    Case("shared_qk_head_dim", lambda: T.attention_graph(shared_qk=True, scale_heads=False),
         "shared query / key projection, head_dim grows", TF_BASE),
    # weight reuse across depth (tied blocks, engine finding 8): a looped matrix, and blocks sharing every weight
    Case("mlp_looped", T.mlp_looped, "one hidden matrix applied twice", MLP_BASE),
    Case("transformer_tied_blocks", lambda: M.deep_transformer(tied_depth=True),
         "blocks' propagated changes coherent over depth", TF_BASE, {"stream": 2}),
    # GQA: a shared K / V projection into a fixed number of kv heads (fan_out does not grow)
    Case("gqa_fixed_kv", lambda: M.deep_transformer(kv_groups=True),
         "grouped-query attention, fixed kv heads, growing query heads (the repetition grows)",
         {**TF_BASE, "kv_heads": 1}, {"stream": 2}),
    Case("gqa_head_dim", lambda: M.deep_transformer(kv_groups=True, scale_heads=False),
         "grouped-query attention, width in head_dim", {**TF_BASE, "kv_heads": 1}, {"stream": 2}),
    # two contractions reading one hidden state: one maximal (W_main), one that reads it through a stop-gradient (no
    # part of the change is built through its transpose); and with both attached (each builds a part)
    Case("two_heads", lambda: M.two_heads(), "two readouts of one hidden state", MLP_BASE),
    Case("two_heads_detached", lambda: M.two_heads(detach=True),
         "a readout of a stop-gradient copy of the hidden state: its weight's transpose carries no gradient", MLP_BASE),
    # a rank-r bottleneck
    Case("lora", _lora, "LoRA: A maps width to a fixed rank", {"in": 8, "hidden": 16, "rank": 2, "out": 8}),
)


def moe_granularity():
    from tensor_engine.primitives.route import moe_block
    return moe_block()


# found by the test suite after the rule changed, not pre-registered: its old values were computed afterwards on the
# unchanged engine (commit 558202d's tree) and are recorded as "old_posthoc"
POSTHOC: tuple[Case, ...] = (
    Case("moe_granularity", moe_granularity,
         "fine-grained MoE: gate / up narrow along granularity, beside a shared expert and a router"),
    Case("tied_roundtrip", lambda: M.tied_roundtrip(),
         "W on a stop-gradient W^T c: its input is built through the OTHER orientation of the same weight"),
)


def frontier_graph(model: str, axes: tuple[str, ...] | None = None):
    """A frontier replica's traced graph (routers, MLA's down projections, hyper-connection mixers, indexers)."""
    import torch

    from experiments.models.frontier import REPLICAS
    from tensor_engine.frontend import trace
    rep = REPLICAS[model]
    trace_axes = rep.trace_axes if axes is None else {axis: rep.trace_axes[axis] for axis in axes}
    torch.manual_seed(0)
    # graph only: the graph-equals-model check of these traces runs in `tools/behaviour_dump._replica_dump`
    return trace(lambda **kw: rep.build(**{**rep.defaults, **kw}),
                 lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=trace_axes, check=False).graph


FRONTIER = ("deepseek_v4", "deepseek_v41", "kimi_k3", "kimi_k3_residual")


def text(m) -> str | None:
    if m is None:
        return None
    return str(m)


def snapshot(graph, optimizer, assumptions: Assumptions | None = None, independent_of: tuple = ("depth",)) -> dict:
    """`read_snapshot` of the derivation of ``graph`` under ``optimizer`` (or its error, if no stable parameterization
    exists). ``independent_of``: the axes the init is required to be independent of (the test graphs' depth stack; the
    traced frontier replicas are derived without, as `tests/frontier_replicas_shared.py` does)."""
    try:
        d = derive_for(graph, optimizer, assumptions or Assumptions(), init_independent_of=independent_of)
    except DerivationError as e:             # e.g. a reading under which no stable parameterization exists
        return {"error": str(e)}
    return read_snapshot(d)


def read_snapshot(d) -> dict:
    """The engine's exponents at every contraction of the derivation's graph: for each use, its fans, the change of its
    input and of its output, and its weight's init scale, update scale and gradient scale; and the issues reported."""
    uses = {}
    for op in contractions(d.graph):
        from tensor_engine.primitives.linear import read_fans
        fi, fo = read_fans(op)
        p = d.params[op.param.name]
        uses[op.output.name] = {
            "param": op.param.name, "fan_in": text(fi), "fan_out": text(fo),
            "input": op.inputs[0].name, "input_delta": text(d.delta[op.inputs[0].name]),
            "output_delta": text(d.delta[op.output.name]), "sigma": text(p.sigma), "mu": text(p.mu),
            "grad": text(p.grad)}
    return {"uses": uses, "issues": list(d.issues),
            "params": {name: [text(r.sigma), text(r.mu)] for name, r in d.params.items()}}


def derived_from(graph, optimizer, start, assumptions: Assumptions | None = None, independent_of: tuple = ("depth",)):
    """The derivation with its share iteration started from ``start`` (a `Propagation`): the fixed point it reaches, in
    the memo scopes `derive_for` opens (outside them every reading reruns)."""
    from tensor_engine import rule_memo, solve
    from tensor_engine.provenance import memoized
    with memoized({}), rule_memo.scope(), solve._certifying():
        return solve._derive(graph, solve._for(graph, optimizer, assumptions or Assumptions()), independent_of, None,
                             start)


def tp_rows(case: Case, optimizer_name: str, assumptions: Assumptions | None, *, robust: int, steps: int = 3,
            virtual: int = 128, sample: int = 512, inspect_rows=None) -> list:
    """The Tensor Programs limit's verdicts (`tp.compare`) on the contractions' input and output changes and the
    weights' update sizes: (quantity, name, step, engine, tp, verdict) as strings; ``robust``: full-count replica
    seeds of the particle-noise test (`compare`). ``inspect_rows`` receives the selected and full reports before formatting."""
    from experiments.tp_engine_check import LR, data
    from tensor_engine import parameterize
    from tensor_engine.tp.compare import compare
    graph = case.build()
    opt = OPTIMIZERS[optimizer_name]
    d = derive_for(graph, opt, assumptions or Assumptions(), init_independent_of=("depth",))
    at_init = derive_for(graph, opt, replace(d.assumptions, gradient_scale="init"), init_independent_of=("depth",))
    rules = parameterize(d, opt)
    tokens, targets = data(graph, case.base)
    try:
        rows = compare(graph, d, rules, opt, case.base, tokens, targets, steps, base_depth=case.base_depth,
                       robust=robust, base_lr=LR[optimizer_name], virtual=virtual, sample=sample,
                       init_derivation=at_init)
    except LimitRefusal:      # a declared gap of the limit (e.g. `rank_regime_mismatches`), not a row
        raise
    except RuntimeError as e:        # the limit refuses a parameterization whose logits grow with width
        return [["error", "limit", 0, None, None, str(e)]]
    names = set()
    for op in contractions(graph):
        names |= {op.inputs[0].name, op.output.name, op.param.name}
    keep = [r for r in rows if r.name in names and r.quantity in ("delta", "update", "forward", "forward*", "grad")]
    if inspect_rows is not None:
        inspect_rows(keep, rows)
    return [[r.quantity, r.name, r.step, None if r.engine is None else str(r.engine),
             None if r.tp is None else str(r.tp), r.verdict + (f' [{r.note}]' if r.note else '')] for r in keep] + [
        ["summary", "all", 0, None, None, f"{sum(r.verdict == 'agree' for r in rows)}/{len(rows)} agree"]]
