"""Shared derivation cases used by the behaviour dump and rule differential."""
from tensor_engine import Assumptions, Mono, Propagation
from tensor_engine.calculus import ADAM, MUON, SGD, Sphere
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
