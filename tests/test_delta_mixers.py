"""Gated DeltaNet and Kimi Delta Attention mixers in a pre-norm skeleton: derived along width at fixed sequence and
depth, the decay gate's rule read from its structure."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, SGD, derive_for, parameterize, trace
from tensor_engine.primitives.delta_rule import POOLED_GATE_ENERGY
from tensor_engine.activations import bounded_decay
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.torch_ops import delta_rule
from tests import references as ref
from tests.delta_mixer_helpers import coefficients

KERNEL = 4
DECAY_BIAS = -4.0
HEAD_DIM = 8
SEQ = 8
VOCAB = 32
BASE_WIDTHS = (16, 32)


class DeltaMixer(nn.Module):
    """One decay per head (gdn) or per key channel through a fixed rank-head_dim bottleneck (kda). `heads` fixes the
    head count (head_dim = width / heads) and adds the learned per-head decay scale exp(a_log)."""

    def __init__(self, width: int, head_dim: int, mixer: str, heads: int | None = None):
        super().__init__()
        head_dim = width // heads if heads else head_dim
        self.heads, self.head_dim = width // head_dim, head_dim
        inner = self.heads * head_dim
        self.wq, self.wk, self.wv = (nn.Linear(width, inner, bias=False) for _ in range(3))
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(self.heads, head_dim, KERNEL) / KERNEL**0.5)
                                                 for _ in range(3))
        self.b_proj = nn.Linear(width, self.heads, bias=False)
        self.channel = mixer == "kda"
        if self.channel:
            self.f_down, self.f_up = nn.Linear(width, head_dim, bias=False), nn.Linear(head_dim, inner, bias=False)
        else:
            self.a_proj = nn.Linear(width, self.heads, bias=False)
        self.decay_bias = nn.Parameter(torch.full((inner if self.channel else self.heads,), DECAY_BIAS))
        self.a_log = nn.Parameter(torch.zeros(self.heads)) if heads else None
        self.g_proj = nn.Linear(width, inner, bias=False)
        self.wo = nn.Linear(inner, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        shape = (batch, seq, self.heads, self.head_dim)
        q = F.normalize(F.silu(short_conv(self.wq(z).view(shape), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(self.wk(z).view(shape), self.k_conv)), dim=-1)
        v = F.silu(short_conv(self.wv(z).view(shape), self.v_conv))
        beta = torch.sigmoid(self.b_proj(z))
        if self.channel:
            decay = bounded_decay(self.f_up(self.f_down(z)) + self.decay_bias).view(shape)
        else:
            pre = self.a_proj(z) + self.decay_bias
            decay = bounded_decay(pre if self.a_log is None else self.a_log.exp() * pre)
        o = F.rms_norm(delta_rule(q, k, v, decay, beta), (self.head_dim,))
        gate = torch.sigmoid(self.g_proj(z)).view(shape)
        return self.wo((gate * o).reshape(batch, seq, -1))


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 11 * width // 4
        self.w1, self.w3 = nn.Linear(width, hidden, bias=False), nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class Block(nn.Module):
    def __init__(self, width: int, mixer: str, heads: int | None):
        super().__init__()
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width), nn.RMSNorm(width)
        self.mixer, self.mlp = DeltaMixer(width, HEAD_DIM, mixer, heads), SwiGLU(width)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class DeltaLM(nn.Module):
    def __init__(self, width: int, mixer: str, heads: int | None = None):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.block = Block(width, mixer, heads)
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        return self.out(self.norm(self.block(self.tok(idx))))


def example(model):
    return (torch.randint(0, VOCAB, (2, SEQ)),)


def case(mixer: str, optimizer=ADAM, heads: int | None = None):
    build = lambda width: DeltaLM(width, mixer, heads)  # noqa: E731
    traced = trace(build, example, BASE_WIDTHS, {"idx": "BT"})
    derivation = derive_for(traced.graph, optimizer)
    return build, traced, derivation, parameterize(derivation, optimizer)


@pytest.fixture(scope="module")
def gdn():
    return case("gdn")


@pytest.fixture(scope="module")
def kda():
    return case("kda")


def test_mixers_derive_with_nothing_unresolved(gdn, kda):
    assert gdn[2].unresolved == [] and kda[2].unresolved == []


def test_both_mixers_state_their_pooled_gate_energy(gdn, kda):
    """Both gates read a normed token embedding (the decay plus a bias table): no channel law is derived
    (`gate_laws`), so GDN's per-head decay states it as KDA's per-channel one does (`POOLED_GATE_ENERGY`)."""
    assert POOLED_GATE_ENERGY in gdn[2].stated and POOLED_GATE_ENERGY in kda[2].stated


def test_gdn_decay_gate_takes_the_rule_of_a_hidden_linear_growing_in_both_dims(gdn):
    rules = gdn[3]
    assert coefficients(rules["block.mixer.a_proj.weight"]) == coefficients(rules["block.mlp.w1.weight"])


def test_kda_decay_bottleneck_takes_the_rules_of_the_readout_and_the_input_embedding(kda):
    """Every coefficient but eps: the bottleneck's eps sits at its smaller init-scale reading (`solve.size_eps`)."""
    derivation, rules = kda[2], kda[3]
    bare = {name: replace(rule, eps=None) for name, rule in rules.items()}
    assert coefficients(bare["block.mixer.f_down.weight"]) == coefficients(bare["out.weight"])
    assert coefficients(bare["block.mixer.f_up.weight"]) == coefficients(bare["tok.weight"])
    for name in ("block.mixer.f_down.weight", "block.mixer.f_up.weight"):
        r = derivation.params[name]
        assert rules[name].eps == rules[name].multiplier + r.eps_gradient and r.eps_gradient.strictly_below(r.grad)


# The paper's parameters in the fixture's names.
GDN_PAPER_NAMES = {"W_q": "wq.weight", "W_k": "wk.weight", "W_v": "wv.weight", "W_alpha": "a_proj.weight",
                   "W_beta": "b_proj.weight", "a_log": "a_log", "b": "decay_bias"}


@pytest.mark.parametrize("record, optimizer", [("GDN_FEATURE_ADAM", ADAM), ("GDN_FEATURE_SGD", SGD)])
def test_fixed_heads_gdn_against_the_feature_learning_tables(record, optimizer):
    """GDN at a fixed head count. The paper's softplus-exp gate is unresolved in the engine (no contraction gap,
    `defn/scan.py`); `bounded_decay` of the same pre-activation has the same width orders."""
    _, _, derivation, rules = case("gdn", optimizer, heads=2)
    assert derivation.unresolved == []
    for (name, quantity), claimed in getattr(ref, record).items():
        key = (record, name, quantity)
        engine = getattr(rules[f"block.mixer.{GDN_PAPER_NAMES[name]}"], quantity)
        assert (engine != claimed) is (key in ref.KNOWN_DISAGREEMENTS), (key, engine)
        if key in ref.KNOWN_DISAGREEMENTS:
            assert engine == ref.DISAGREEMENT_ENGINE_VALUES[key], key
