"""Area TrainedStack (tensor_engine/claims/trained_stack.py): the trained pre-norm stack under Muon (T1 part C).

The Lean theorems (`prenorm_muon_trained_alpha_one`, `prenorm_muon_trained_alpha_half_sym`) read the optimizer through
the layers' flat operator-norm gains k^2 (1.21 eta)^2 fan_in / fan_out. Validated here (float64, CPU):
  * the engine's own Muon derivation for the stack (`derive_for(..., MUON)`) has exactly the gain exponents the Lean hypothesis
    `PNMuon` asks for (embedding 0, blocks 0 at alpha = 1 and depth^-1 at alpha = 1/2, readout 0 in width and depth);
  * the shipped Muon's executed step has operator norm at most 1.21 times its learning rate (`muonStep_opBound`), measured;
  * the model's channel decomposition of the Muon-trained stack (the Lean definitions, as in tests/test_claims_trained_deep.py)
    keeps the stream's change O(1) as width and depth grow, at alpha = 1 and 1/2.
NOT validated or claimed here: real-training HDEPTH at alpha = 1/2. (Learned gains: tests/test_claims_trained_gain.py; the attention
sublayer: tests/test_claims_trained_substack.py.)
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import torch

from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import ADAM, MUON, Assumptions, derive_for, parameterize
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.newton_schulz import NEWTON_SCHULZ_STEPS, newton_schulz_polynomial, orthogonalise

from tensor_engine.model_zoo.models import prenorm_mlp_stack
from .prenorm_scaffolding import ALPHAS, BETAS, D, EPS0, ETA, PrenormStack, mean_square


pytestmark = pytest.mark.usefixtures("one_thread")


@functools.lru_cache(maxsize=None)
def _rules(alpha: str, opt_name: str):
    scale, iio = ALPHAS[alpha]
    opt = {"adam": ADAM, "muon": MUON}[opt_name]
    d = derive_for(prenorm_mlp_stack(scale), opt, Assumptions(), init_independent_of=iio)
    assert d.unresolved == []
    return parameterize(d, opt)


def test_claims_registered():
    from tensor_engine import claims
    from tensor_engine.claims import trained_stack
    claim = next(c for c in trained_stack.CLAIMS if c.name == "prenorm_muon_trained_nonvacuous")
    assert claim is trained_stack.PRENORM_MUON_TRAINED_NONVACUOUS
    assert "NONZERO Muon history" in claim.statement
    assert "Witness.muonNet ks ε t c).q" in claim.lean_identity
    assert "Witness.Hist.muon ks ε t c a).stA N ≠ 0" in claim.lean_identity
    assert "Rules.TrainedDeep.Witness.witness_one_muon" in trained_stack.EXTRA_THEOREMS
    assert "Rules.TrainedDeep.Witness.hist_muon_nonzero" in trained_stack.EXTRA_THEOREMS

    generated = claims.GENERATED_DIR / "TrainedStack.lean"
    axioms = claims.AXIOMS_DIR / "TrainedStack.lean"
    proof = claims.LEAN_DIR / "Proofs" / "TrainedStack.lean"
    assert generated.read_text(encoding="utf-8") == claims.generated_lean("TrainedStack")
    assert axioms.read_text(encoding="utf-8") == claims.axioms_lean("TrainedStack")
    assert "theorem prenorm_muon_trained_nonvacuous_identity_holds" in proof.read_text(encoding="utf-8")
    assert "#print axioms prenorm_muon_trained_nonvacuous_identity_holds" in axioms.read_text(encoding="utf-8")


@pytest.mark.parametrize("shape, rate", [((2, 5), 1.0), ((5, 2), 0.4), ((1, 16), 0.25),
                                          ((16, 1), 1 / np.sqrt(16)), ((7, 12), 0.125)])
def test_first_muon_step_rank_one_closed_form(shape, rate):
    """Rank-one first-step formula for shipped Muon."""
    momentum = 0.95
    eps = 1.0
    parameter = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float64))
    optimizer = EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "params": [parameter], "lr": rate, "direction": "muon",
                                  "eps": eps}], momentum=momentum)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    singular = (1 + momentum) * np.sqrt(np.prod(shape))
    s0 = singular / (singular + eps)
    direction_entry = newton_schulz_polynomial(s0) / np.sqrt(np.prod(shape))
    expected_step = torch.full_like(parameter, -rate * direction_entry)
    assert NEWTON_SCHULZ_STEPS == 5
    assert torch.allclose(parameter, expected_step, rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(parameter) == parameter.numel()

    assert torch.linalg.matrix_norm(parameter, ord=2) ** 2 <= (1.21 * rate) ** 2

    # Reject zero Newton–Schulz iterations.
    old_step = -rate * orthogonalise((1 + momentum) * parameter.grad, steps=0, eps=eps)
    assert not torch.allclose(parameter, old_step, rtol=1e-6, atol=1e-12)


def _exponent(f):
    """(width, depth) exponent of a positive function of (n, L), by log-differences."""
    w = (np.log(f(4096, 16)) - np.log(f(64, 16))) / np.log(64)
    d = (np.log(f(64, 256)) - np.log(f(64, 4))) / np.log(64)
    return round(float(w), 6), round(float(d), 6)


@pytest.mark.parametrize("alpha, block_depth", [("1", 0.0), ("1/2", -1.0)])
def test_engine_muon_flat_gains_have_the_lean_exponents(alpha, block_depth):
    """The flat gains lr^2 fan_in / fan_out of the engine's Muon learning rates (`PNMuon`): embedding 1, blocks N^uS
    (0 at alpha = 1, depth^-1 at alpha = 1/2), readout 1. Fan-in / fan-out: d0 / n (d0 fixed), n / d_ff (both width), n / d_out."""
    rules = _rules(alpha, "muon")
    val = lambda m, n, L: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})   # noqa: E731
    gain = {"W_e": lambda n, L: val(rules["W_e"].lr, n, L) ** 2 * 4.0 / n,
            "W_a": lambda n, L: val(rules["W_a"].lr, n, L) ** 2,
            "W_b": lambda n, L: val(rules["W_b"].lr, n, L) ** 2,
            "W_out": lambda n, L: val(rules["W_out"].lr, n, L) ** 2 * n}
    assert _exponent(gain["W_e"]) == (0.0, 0.0)
    assert _exponent(gain["W_a"]) == (0.0, block_depth)
    assert _exponent(gain["W_b"]) == (0.0, block_depth)
    assert _exponent(gain["W_out"]) == (0.0, 0.0)


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_muon_and_adam_derivations_agree_on_init_and_branch(alpha):
    """Init scales (and the engine's branch multiplier) are the same for Muon and Adam: the stack's forward rules, hence
    the Lean model's evaluation of `PreNorm.ops` / `opsHalf`, do not depend on the optimizer; only the learning rates
    differ (Muon's in operator-norm units)."""
    ra, rm = _rules(alpha, "adam"), _rules(alpha, "muon")
    for name in ra:
        assert ra[name].init_std == rm[name].init_std, name


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_muon_final_evaluation_equals_the_differentially_checked_adam_one(alpha):
    """The Muon theorems conclude on the Lean model's evaluation of `PreNorm.ops` / `opsHalf`, which `sweep_builtin`
    checks against the Adam derivation only. Tied here: the engine's final evaluation of the stack under the shipped
    Muon (every tensor's forward scale and shared, local and merged change) is Adam's, at alpha = 1 (derived) and
    alpha = 1/2 (imposed)."""
    from tests.rulecheck_differential_shared import final_values
    scale, iio = ALPHAS[alpha]
    adam, muon = (final_values(prenorm_mlp_stack(scale), opt, Assumptions(), iio) for opt in (ADAM, MUON))
    assert adam.keys() == muon.keys() and len(adam) > 5
    assert {k: (adam[k], muon[k]) for k in adam if adam[k] != muon[k]} == {}


class _MuonStack(PrenormStack):
    """`_Stack` trained by the shipped Muon with the engine's Muon learning rates (derived with MUON)."""

    def __init__(self, n, L, alpha, seed, eta=0.3):
        super().__init__(n, L, alpha, seed)
        rules = _rules(alpha, "muon")
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})     # noqa: E731
        self.lr = {k: eta * val(r.lr) for k, r in rules.items()}

    def train(self, steps):
        group = lambda k: k.rstrip("0123456789")                 # noqa: E731
        groups = [{"optimizer": MUON, "betas": BETAS, "params": [self.p[k]], "lr": self.lr[group(k)], "eps": DEFAULT_EPS,
                   "direction": "muon"} for k in self.p]
        opt = EngineOptimizer(groups)
        snaps = [{k: v.detach().clone() for k, v in self.p.items()}]
        for _ in range(steps):
            opt.zero_grad()
            torch.log1p(torch.exp(-self.forward(self.p)[0])).backward()
            opt.step()
            snaps.append({k: v.detach().clone() for k, v in self.p.items()})
        return snaps


def _run(n, L, alpha, seed, steps=3):
    net = _MuonStack(n, L, alpha, seed)
    snaps = net.train(steps)
    dec = net.decomposition(snaps)
    ops = {}
    for key in net.W0:
        dW = snaps[-1][key] - snaps[-2][key]
        ops.setdefault(key.rstrip("0123456789"), []).append(float(torch.linalg.matrix_norm(dW, 2)) / net.lr[key.rstrip("0123456789")])
    return mean_square(dec["sL"]), {g: max(v) for g, v in ops.items()}


@functools.lru_cache(maxsize=None)
def _measure(n, L, alpha, seeds=4):
    out = [_run(n, L, alpha, s) for s in range(seeds)]
    return float(np.mean([o[0] for o in out])), {g: max(o[1][g] for o in out) for g in out[0][1]}


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_muon_step_operator_norm_at_most_1_21_lr(alpha):
    """`muonStep_opBound` (squared operator norm <= (1.21 eta)^2), measured on the shipped optimizer's executed step."""
    for n, L in ((32, 4), (64, 8)):
        for group, ratio in _measure(n, L, alpha)[1].items():
            assert ratio <= 1.21 + 1e-9, (alpha, n, L, group, ratio)


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_muon_trained_stream_change_is_order_one_in_width_and_depth(alpha):
    """The conclusion of the Muon theorems (stream change Theta(1) at the engine's exponents): the model's stream change after
    3 Muon steps stays within a constant factor as width grows 4x (n 32 -> 128) and depth 4x (L 4 -> 16), mean over 4 seeds;
    no trend with depth is asserted beyond that bound (the seed spread is itself a factor ~2)."""
    base = _measure(64, 4, alpha)[0]
    assert base > 0
    for n, L in ((32, 4), (128, 4), (64, 16)):
        ratio = _measure(n, L, alpha)[0] / base
        assert 1 / 4 < ratio < 4, (alpha, n, L, ratio)


# ---- learned norm gains (formalised in `Gain.lean` / `GainThm.lean`; this file keeps the engine's rules and the executed run) ----

@functools.lru_cache(maxsize=None)
def _gain_rules(alpha: str):
    scale, iio = ALPHAS[alpha]
    d = derive_for(prenorm_mlp_stack(scale, gain=True, final_gain=True), ADAM, Assumptions(), init_independent_of=iio)
    assert d.unresolved == []
    return parameterize(d, ADAM)


@pytest.mark.parametrize("alpha, ln_depth", [("1", 0.0), ("1/2", -0.5)])
def test_engine_gain_rules_for_the_stack(alpha, ln_depth):
    """The engine's rules for the learned RMS-norm gains of the stack under Adam: init 1; learning rate width^0 and depth^ln_depth
    (the same as the blocks' depth factor); the final norm's gain width^0 depth^0. The no-gain rules of the other tensors are
    unchanged. (The Lean statements are about the absorbed model, tests/test_claims_trained_gain.py.)"""
    rules, base = _gain_rules(alpha), _rules(alpha, "adam")
    val = lambda m, n, L: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})   # noqa: E731
    for name, depth in (("ln", ln_depth), ("ln_f", 0.0)):
        assert _exponent(lambda n, L: val(rules[name].init_std, n, L)) == (0.0, 0.0)
        assert _exponent(lambda n, L: val(rules[name].lr, n, L)) == (0.0, depth), name
    for name in base:
        assert rules[name].init_std == base[name].init_std and rules[name].lr == base[name].lr, name


class _GainStack(PrenormStack):
    """`_Stack` with a learned gain vector on every norm, trained by Adam with the engine's gain-graph rules."""

    def __init__(self, n, L, alpha, seed):
        super().__init__(n, L, alpha, seed)
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})     # noqa: E731
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps)) for k, r in _gain_rules(alpha).items()}
        for key in [f"ln{l}" for l in range(L)] + ["ln_f"]:
            self.W0[key] = torch.ones(n, dtype=D)
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}

    def stream(self, p):
        x = p["W_e"] @ self.x
        for l in range(self.L):
            u = self.norm(x) * p[f"ln{l}"]
            x = x + self.k * (p[f"W_b{l}"] @ torch.relu(p[f"W_a{l}"] @ u))
        return x

    def forward(self, p):
        return p["W_out"] @ (self.norm(self.stream(p)) * p["ln_f"])

    def train(self, steps):
        group = lambda k: "ln" if k.startswith("ln") and k != "ln_f" else k.rstrip("0123456789")      # noqa: E731
        groups = [{"optimizer": ADAM, "betas": BETAS, "params": [self.p[k]], "lr": self.hp[group(k)][1], "eps": self.hp[group(k)][2],
                   "direction": "adam"} for k in self.p]
        opt = EngineOptimizer(groups)
        for _ in range(steps):
            opt.zero_grad()
            torch.log1p(torch.exp(-self.forward(self.p)[0])).backward()
            opt.step()


@functools.lru_cache(maxsize=None)
def _gain_stream_change(n, L, alpha, seeds=4, steps=5):
    out = []
    for seed in range(seeds):
        net = _GainStack(n, L, alpha, seed)
        with torch.no_grad():
            x0 = net.stream({k: v.detach() for k, v in net.p.items()})
        net.train(steps)
        with torch.no_grad():
            x1 = net.stream({k: v.detach() for k, v in net.p.items()})
        out.append(mean_square(x1 - x0))
    return float(np.mean(out))


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_gain_stack_stream_change_is_order_one(alpha):
    """Learned norm gains under Adam with the engine's gain rules: the EXECUTED stream change (after 5 steps) is Theta(1) over
    width 32 -> 256 and depth 4 -> 32 (measured 5-9.5 at lr const 0.3, mean of 4 seeds; flat to within the seed spread)."""
    vals = [_gain_stream_change(n, L, alpha) for n, L in ((32, 4), (128, 4), (256, 4), (64, 16), (64, 32))]
    assert min(vals) > 0.5 and max(vals) < 3 * min(vals), vals
