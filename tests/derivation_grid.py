"""Shared derivation cases used by the behaviour dump and rule differential."""
from dataclasses import replace

from tensor_engine import Assumptions, Graph, Mono, MultiplierFree, Propagation, TrainingScale, UnitInit
from tensor_engine.calculus import ADAM, MUON, SGD, Chain, Kronecker, Orthogonal, Sphere
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.route import moe_block
from tests.models_pretrained import pretrained_deep, pretrained_mlp, pretrained_ngpt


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
    "hourglass": M.hourglass,
    "readout_stack": lambda: M.readout_into_stack(),
    "readout_stack_final_norm": lambda: M.readout_into_stack(final_norm=True),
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
}

FULL_ASSUMPTIONS = {"deep", "transformer", "attn_plain", "mlp2_relu", "moe"}

TRAINING_SCALES = (       # weak force (noise denominator), its centred fixed-memory statement, and signal denominator
    None, TrainingScale.weak_force(), replace(TrainingScale.weak_force(), stationary_response="centred"),
    # on the iso-horizon family: A / sigma_step = 100 (B/D)^1/2 >= 3.1 over the range
    TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                  mean_noise_ratio=100))
RULE_SETTINGS = tuple((gauge, ts) for gauge in (MultiplierFree(), UnitInit()) for ts in TRAINING_SCALES)


def derivation_cases():
    """(label "graph / optimizer / assumptions", graph factory, optimizer, assumptions) of the derivation grid."""
    for gname, make in GRAPHS.items():
        for aname, a in ASSUMPTIONS.items():
            if aname != "default" and gname not in FULL_ASSUMPTIONS:
                continue
            for oname, opt in OPTIMIZERS.items():
                yield f"{gname} / {oname} / {aname}", make, opt, a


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
    batch, seq = Mono.of(batch=1), Mono.of(seq=1)
    cases = {"dense R=16 (batch)": ("dense", 16, batch), "dense R=256 (batch)": ("dense", 256, batch),
             "dense R=8 (seq)": ("dense", 8, seq), "vocab16 R=1024 (batch)": ("vocab16", 1024, batch),
             "vocab256 R=1024 (batch)": ("vocab256", 1024, batch)}
    for label, case in cases.items():
        for oname, opt in (("muon", Chain(Orthogonal(rank="auto"))), ("shampoo", Chain(Kronecker(rank="auto")))):
            yield f"rank auto {label} / {oname}", (lambda case=case: _rank_graph(*case)), opt
