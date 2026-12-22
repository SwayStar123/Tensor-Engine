"""Shared derivation cases and the projections their golden, claims and mutation checks read."""
import pickle
from dataclasses import replace
from fractions import Fraction
from typing import NamedTuple

from tensor_engine import Assumptions, Graph, Mono, MultiplierFree, Propagation, TrainingScale, UnitInit
from tensor_engine.calculus import ADAM, MUON, SGD, Chain, Kronecker, Orthogonal, Sphere
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.primitives.stream_map import conformance_graph as post_norm_stack
from tests.models_pretrained import pretrained_deep, pretrained_mlp, pretrained_ngpt

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon


GRAPHS = {
    "mlp2_relu": lambda: M.mlp(2),
    "mlp3_tanh_nobias": lambda: M.mlp(3, "tanh", biases=False),
    "mlp2_unitbias": lambda: M.mlp(2, zero_bias=False),
    "transformer": lambda: M.transformer(),
    "transformer_heads_qk_glu": lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True),
    "deep": lambda: M.deep_transformer(),
    "deep_alpha_half": lambda: M.deep_transformer(branch_scale=Mono.of(depth="-1/2")),
    "deep_modern_tied_pos": lambda: M.deep_transformer(
        modern=True, tied=True, positions=Mono.of(positions=1)
    ),
    "deep_normalized_logit": lambda: M.deep_transformer(stream="normalized", logit_scale=True),
    "deep_biases_posembed": lambda: M.deep_transformer(
        biases=True, pos_embed=True, qk_norm=False, scale_heads=False
    ),
    "attn_plain": lambda: M.attention_block(),
    "attn_scaled": lambda: M.attention_block("scaled"),
    "attn_norm_unit": lambda: M.attention_block("norm", unit=True),
    "hdit": lambda: M.hdit_graph(),
    "pretrained_mlp": pretrained_mlp,
    "pretrained_deep": pretrained_deep,
    "pretrained_ngpt": pretrained_ngpt,
    "deep_normalized_alpha_half": lambda: M.deep_transformer(
        stream="normalized", branch_scale=Mono.of(depth="-1/2")
    ),
    "moe": lambda: moe_block(),
    "moe_unnormalized": lambda: moe_block("sqrt_softplus", shared_act="softplus", normalize=False),
    "moe_fixed_top": lambda: moe_block(fixed_top=True),    # the built shares revisit a state: damped
    "hourglass": M.hourglass,
    "readout_stack": lambda: M.readout_into_stack(),
    "readout_stack_final_norm": lambda: M.readout_into_stack(final_norm=True),
    "attnres": attnres_graph,
    "post_norm": lambda: post_norm_stack(weights=True),
}

# each graph's base build (sizes, blocks per stream), data the checks run the shipped model at; the transformers'
# and MLPs' are the execution dump's (`tools/behaviour_dump.py`), the stacks' the piecewise tests'
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
MLP_BASE = {"in": 16, "hidden": 16, "out": 8}
LEVELS_BASE = {"a": 32, "b": 32, "f": 64, "in": 8, "out": 8}
POST_NORM_BASE = {"in": 16, "d_model": 16, "d_ff": 32, "out": 8}
HDIT_BASE = {"patch_pixels": 16, "head_dim": 8, "d_map": 16, "w0": 16, "w1": 16, "w0x4": 64, "heads0": 2,
             "heads1": 2, "ff0": 32, "ff1": 32}
STACK = {"stream": 2}
BASE_BUILDS = {
    "mlp2_relu": (MLP_BASE, {}),
    "mlp3_tanh_nobias": (MLP_BASE, {}),
    "mlp2_unitbias": (MLP_BASE, {}),
    "transformer": (BASE, {}),
    "transformer_heads_qk_glu": (BASE, {}),
    "deep": (BASE, STACK),
    "deep_alpha_half": (BASE, STACK),
    "deep_modern_tied_pos": (BASE, STACK),
    "deep_normalized_logit": (BASE, STACK),
    "deep_biases_posembed": (BASE, STACK),
    "attn_plain": (BASE, {}),
    "attn_scaled": (BASE, {}),
    "attn_norm_unit": (BASE, {}),
    "hdit": (HDIT_BASE, {"enc": 2, "mid": 2, "dec": 2}),
    "pretrained_mlp": (MLP_BASE, {}),
    "pretrained_deep": (BASE, STACK),
    "pretrained_ngpt": (BASE, STACK),
    "deep_normalized_alpha_half": (BASE, STACK),
    "moe": (MOE_BASE, {}),
    "moe_unnormalized": (MOE_BASE, {}),
    "moe_fixed_top": (MOE_BASE, {}),
    "hourglass": (LEVELS_BASE, {}),
    "readout_stack": (LEVELS_BASE, {"mid": 2}),
    "readout_stack_final_norm": (LEVELS_BASE, {"mid": 2}),
    "attnres": (dict(ATTNRES_BASE), {"stack": 2}),
    "post_norm": (POST_NORM_BASE, STACK),
}

OPTIMIZERS = {
    "sgd": SGD,
    "adam": ADAM,
    "muon": MUON,
    "hyperp": Sphere(MUON, edge=ADAM, exclude_input=True),
    "ngpt": Sphere(ADAM, per="row", step="raw"),
}

ASSUMPTIONS = {
    "default": Assumptions(),
    "init_grads": Assumptions(gradient_scale="init", propagation=Propagation(default=None)),
    "indep_act_beta_half": Assumptions(activation_alignment="independent", value_independence="1/2"),
    "depth_half": Assumptions(depth_coherence="1/2"),     # a fractional depth coherence: per-block change L^-3/4
}

FULL_ASSUMPTIONS = {"deep", "transformer", "attn_plain", "mlp2_relu", "moe"}
ASSUMPTION_GRAPHS = {"depth_half": {"deep", "attnres"}}     # a set read only on these (else FULL_ASSUMPTIONS)

TRAINING_SCALES = (       # weak force (noise denominator), its centred fixed-memory statement, and signal denominator
    None, MATCHED_SCALE, replace(MATCHED_SCALE, stationary_response="centred"),
    # on the iso-horizon family: A / sigma_step = 100 (B/D)^1/2 >= 3.1 over the range
    TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                  mean_noise_ratio=100))
RULE_SETTINGS = tuple((gauge, ts) for gauge in (MultiplierFree(), UnitInit()) for ts in TRAINING_SCALES)


def format_derivation_case(label, d, rules_by_setting) -> str:
    """The golden text for one derivation and its rule tables."""
    from tensor_engine import crossover, format_table, verification
    from tensor_engine.primitives.route import coherence_bands

    out = [f"=== {label}"]
    for n, r in d.params.items():
        out.append(f"  param {n}: sigma={r.sigma} mu={r.mu} grad={r.grad} struct={r.structure}")
    for name in ("forward", "delta", "own", "grad"):
        for t, v in getattr(d, name).items():
            out.append(f"  {name} {t}: {v}")
    out.append(f"  issues={d.issues}")
    out.append(f"  stated={sorted(s.name for s in d.stated)}")
    if d.conventions:
        out.append(f"  conventions={[s.name for s in d.conventions]}")
    if d.assumed:
        out.append(f"  assumed={d.assumed}")
    out += [f"  own_fraction {t}: {f}" for t, f in d.own_fractions.items()]
    out += [f"  crossover {c}" for tensor, _ in sorted(d.eps_crossovers()) for c in d.crossovers["forward", tensor]
            if c.tensor == tensor and c.claim == crossover.FLOORED_DIVISOR]
    out += [f"  band {b}" for b in coherence_bands(c for (quantity, tensor), found in d.crossovers.items()
                                                    if quantity == "delta" for c in found if c.tensor == tensor)]
    out.append(f"  factors={dict(d.factors)}")
    out.append(f"  coupled={[v.text() for v in d.coupled.values()]}")
    out.append(f"  joint_optimality_unchecked={[v.text() for v in d.joint_optimality_unchecked]}")
    for i, ((gauge, ts), rules) in enumerate(zip(RULE_SETTINGS, rules_by_setting, strict=True)):
        out.append(f"--- rules {gauge.name} {ts}\n{format_table(rules)}\nverified: {verification.counts(rules)}")
        if i == 0:
            out.append("uncredited: " + ", ".join(
                f"{claim} {n}" for claim, n in verification.uncredited_counts(rules).most_common()))
    return "\n".join(out)


class DefaultCase(NamedTuple):
    text: str
    rules: dict
    computed: frozenset[str]
    carried_terms_dominated: bool
    has_exchange_certificates: bool
    stated: tuple
    unlogged: tuple[str, ...]       # the derived premises it states no row's read logged (`premise_audit.check_unlogged`)


def derived_case(graph: Graph, name: str, optimizer: str) -> DefaultCase:
    """What the readers of grid case (``name``, ``optimizer``, default assumptions) check, derived on ``graph``."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.claims.core import claims_computed
    from tests.premise_audit import check_unlogged

    opt = OPTIMIZERS[optimizer]
    with claims_computed() as computed:
        d = derive_for(graph, opt, ASSUMPTIONS["default"])
        rules = [parameterize(d, opt, gauge, ts) for gauge, ts in RULE_SETTINGS]
    # every gain / lerp input changes by at most its init scale (dx <= x): its grown term cannot bind
    dominated = all(d.delta[t.name] is None or d.forward[t.name].max(d.delta[t.name]) == d.forward[t.name]
                    for op in graph.ops if op.kind in ("gain", "lerp") for t in op.inputs)
    text = format_derivation_case(f"{name} / {optimizer} / default", d, rules)
    return DefaultCase(text, rules[0], frozenset(computed), dominated, bool(d.exchange_certificates), d.stated,
                       tuple(check_unlogged(d)))


def build_default_cases(name: str) -> bytes:
    """Graph ``name``'s case under each optimizer, each on a fresh graph, pickled."""
    return pickle.dumps({optimizer: derived_case(GRAPHS[name](), name, optimizer) for optimizer in OPTIMIZERS})


def default_case(name: str, optimizer: str) -> DefaultCase:
    """A private copy of the case, built once per run with the graph's other optimizers', in a fresh interpreter, for
    the workers that read it."""
    from tests.disk_cache import payload
    return pickle.loads(payload("derivation-grid-default", "tests.derivation_grid:build_default_cases", (name,)))[
        optimizer]


def derivation_cases():
    """(label "graph / optimizer / assumptions", graph factory, optimizer, assumptions, base build) of the derivation
    grid."""
    for gname, make in GRAPHS.items():
        for aname, a in ASSUMPTIONS.items():
            if aname != "default" and gname not in ASSUMPTION_GRAPHS.get(aname, FULL_ASSUMPTIONS):
                continue
            for oname, opt in OPTIMIZERS.items():
                yield f"{gname} / {oname} / {aname}", make, opt, a, BASE_BUILDS[gname]


def _rank_graph(inputs: str, base_uses: int, uses):
    """input (dense 8, or a one-hot vocab of 16 / 256) -> W_in -> W (64 x 64, width) -> head (8), every use counted
    ``base_uses`` at the base, growing like ``uses``."""
    g = Graph(uses=uses)
    d = g.dim("d", width=1, base_size=64)
    if inputs == "dense":
        x = g.input("x", g.dim("in", base_size=8), encoding="dense")
    else:
        x = g.input("tokens", g.dim("vocab", base_size=int(inputs.removeprefix("vocab"))))
    h = g.act(g.linear(x, d, "W_in", base_uses=base_uses), "tanh", name="h0")
    h = g.act(g.linear(h, d, "W", base_uses=base_uses), "tanh", name="h1")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=base_uses))
    return g


def rank_cases():
    """(label "rank auto <case> / optimizer", graph factory, optimizer): rank="auto" (`calculus.read_rank`) at declared
    base counts, for Muon (determined lag lift) and Shampoo (undetermined)."""
    batch, seq, fixed, square = Mono.of(batch=1), Mono.of(seq=1), Mono(), Mono.of(width=2)
    cases = {"dense R=16 (fixed)": ("dense", 16, fixed), "dense R=256 (fixed)": ("dense", 256, fixed),
             "dense R=8 (width^2)": ("dense", 8, square), "dense R=8 (seq)": ("dense", 8, seq),
             "vocab16 R=1024 (batch)": ("vocab16", 1024, batch), "vocab256 R=1024 (batch)": ("vocab256", 1024, batch)}
    for label, case in cases.items():
        for oname, opt in (("muon", Chain(Orthogonal(rank="auto"))), ("shampoo", Chain(Kronecker(rank="auto")))):
            yield f"rank auto {label} / {oname}", (lambda case=case: _rank_graph(*case)), opt
