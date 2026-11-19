"""Gated DeltaNet and Kimi Delta Attention mixers in a pre-norm skeleton: derived along width at fixed sequence and
depth, the decay gate's rule read from its structure, and module conformance on the user module."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from experiments.release import coord
from experiments.release.coord import SLOPE_TOLERANCE, STEPS, TOLERANCE, criteria, judge_at, measure, n_row_tests
from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.primitives.delta_rule import POOLED_GATE_ENERGY
from tensor_engine.activations import bounded_decay
from tensor_engine import frontend
from tensor_engine.frontend import _symbolic_trace, stack_stream
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.torch_ops import delta_rule
from tensor_engine.validate import (BASE_EPS, _initialised, _node_positions, _structural_position, expected_quantities,
                                    fired, gate, held_reading, measured, module_conformance, n_tests)
from tests.delta_mixer_helpers import coefficients

KERNEL = 4
DECAY_BIAS = -4.0
HEAD_DIM = 8
SEQ = 8
VOCAB = 32
BASE_WIDTHS = (16, 32)


class DeltaMixer(nn.Module):
    """One decay per head (gdn) or per key channel through a fixed rank-head_dim bottleneck (kda)."""

    def __init__(self, width: int, head_dim: int, mixer: str):
        super().__init__()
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
            decay = bounded_decay(self.a_proj(z) + self.decay_bias)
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
    def __init__(self, width: int, mixer: str):
        super().__init__()
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width), nn.RMSNorm(width)
        self.mixer, self.mlp = DeltaMixer(width, HEAD_DIM, mixer), SwiGLU(width)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class DeltaLM(nn.Module):
    def __init__(self, width: int, mixer: str):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.block = Block(width, mixer)
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        return self.out(self.norm(self.block(self.tok(idx))))


def example(model):
    return (torch.randint(0, VOCAB, (2, SEQ)),)


def case(mixer: str):
    build = lambda width: DeltaLM(width, mixer)  # noqa: E731
    traced = trace(build, example, BASE_WIDTHS, {"idx": "BT"})
    derivation = derive_for(traced.graph, ADAM)
    return build, traced, derivation, parameterize(derivation, ADAM)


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


# Seeds powering every check at the release level (`gate` lists none underpowered); widths 16, 32, 64.
SEEDS = 192
F_DOWN = "block.mixer.f_down.weight"


def conformance(case_, rules=None, seeds=SEEDS):
    build, traced, derivation, derived_rules = case_
    return module_conformance(build, example, traced, derivation, rules or derived_rules, ADAM.with_base(eps=BASE_EPS),
                              seeds=seeds)["width"]


@pytest.fixture(scope="module")
def gdn_checks(gdn):
    return conformance(gdn)


@pytest.fixture(scope="module")
def kda_checks(kda):
    return conformance(kda)


def release_level(checks):
    """The group-sequential gate's first look, whose level is the largest and so its margin the tightest."""
    return coord.test_level(n_tests(checks), 0)


@pytest.mark.slow
@pytest.mark.parametrize("mixer", ("gdn", "kda"))
def test_module_conformance_along_width_at_the_release_tolerance(mixer, request):
    """Passes by margin, while KDA's decay chain (f_up, decay_bias, bounded_decay) measures -0.34 to -0.38 below the
    engine at widths 16-64, cause open (docs/findings_log.md, 2026-11-12 KDA entry)."""
    checks, (_, traced, _, _) = request.getfixturevalue(f"{mixer}_checks"), request.getfixturevalue(mixer)
    assert expected_quantities(traced.graph) <= measured(checks)
    assert gate(checks, TOLERANCE, release_level(checks)) == ([], [])


@pytest.mark.slow
def test_forward_detector_fires_on_a_hidden_class_init_of_the_kda_decay_bottleneck(kda, kda_checks):
    """Only that the forward check of f_down (KDA's fixed-rank decay bottleneck) is silent on the derived init and
    fires on the hidden-class one (a mutant); it does not show the derived rule is right."""
    rules = kda[3]
    hidden = {**rules, F_DOWN: replace(rules[F_DOWN], init_std=rules["block.mixer.wq.weight"].init_std)}
    assert rules[F_DOWN].init_std != hidden[F_DOWN].init_std
    forward = lambda checks: [c for c in checks if (c.quantity, c.name) == ("forward", F_DOWN)]  # noqa: E731
    assert fired(forward(kda_checks), SLOPE_TOLERANCE) == []
    assert fired(forward(conformance(kda, hidden, seeds=16)), SLOPE_TOLERANCE) != []


def coord_rows(case_, widths, seeds, monkeypatch):
    """The release's coord reading (`coord.measure`, `coord.criteria`) of a user module: the gated tensors' forward and
    ``STEPS``-step change RMS across ``widths``, judged at the release's slope tolerance. Multiplier values are
    isolated from other tests."""
    build, traced, derivation, rules = case_
    base = ADAM.with_base(betas=(0.9, 0.95), eps=BASE_EPS / SEQ).base      # the release's coord steps
    rules = {name: replace(rule, base=base) if rule.base else rule for name, rule in rules.items()}
    base_model = build(traced.bases["width"])
    base_positions = _node_positions(_symbolic_trace(base_model, example(base_model)), traced.stacks)
    names = [*(stack_stream(prefix) for prefix in traced.stacks), *(t.name for t in traced.graph.loss_inputs)]
    positions = {name: _structural_position(traced, base_positions, name) for name in names}
    monkeypatch.setattr(frontend, "_MULTIPLIERS", {})
    rms = {}
    for width in widths:
        samples = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            model, _ = _initialised(build(width), example, traced, derivation, rules, {"width": width}, "cpu",
                                    "gaussian")
            groups = traced.param_groups(model, rules, {"width": width}, 1e-3)
            tokens = torch.randint(0, VOCAB, (2, SEQ + 1))
            samples.append(measure(model, groups, tokens, STEPS, traced.stacks, positions))
        rms[width] = {key: [sample[key] for sample in samples] for key in samples[0]}
    rows = criteria("engine", held_reading(derivation), widths, rms, STEPS)
    return judge_at(rows, coord.test_level(n_row_tests(rows), 0), coord.pass_level(0))


@pytest.mark.slow
@pytest.mark.parametrize("mixer", ("gdn", "kda"))
def test_coord_readings_along_width(mixer, request, monkeypatch):
    """Gates only the logits (one block, hence no stack axis). A row passes only if its fit's decayed law is excluded
    at the pass level (`judge_at`): GDN's out.weight delta is not at 32 seeds (D2 4.7 < 7.0), it is at 48 and 64."""
    rows = coord_rows(request.getfixturevalue(mixer), (16, 32, 64, 128), 64, monkeypatch)
    assert rows and [(row["quantity"], row["tensor"], row["undetermined"]) for row in rows if not row["passed"]] == []
