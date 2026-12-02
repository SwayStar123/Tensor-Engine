"""Area TrainedAttention (tensor_engine/claims/trained_attention.py): rule-level soundness for the TRAINED pre-norm attention
block (no gradient independence), validated numerically on a real block trained by the shipped Adam.

Network (float64, CPU): tokens (one-hot, V of them, T positions) -> embed (a trained linear layer on the one-hot input) -> RMS
norm with gain -> W_q, W_k, W_v -> per-head scores (`torch_ops.contract`, multiplier kappa) -> `causal_softmax` ->
`attend` -> W_o -> residual add -> RMS norm with gain -> unembed, trained on the cross-entropy of the LAST position's
logits by the shipped `EngineOptimizer` (Adam) with the parameterization `derive_for` finds (the two variants of
`tensor_engine/model_zoo/models.py::attention_block`: heads growing at fixed head_dim, and a fixed number of heads with head_dim growing).
  * `test_claims_registered`, `test_scales_are_the_derived_rules`: the theorems' scales (init, lr, kappa, the forward
    exponents of `Attn.vals` / `AttnHd.vals`) are the engine's derivation;
  * `test_trained_block_has_the_engine_exponents`: the Lean MODEL's channel decomposition of the trained block (hybrid base
    point: matrices at W0, last step dW, grown part G; `lchg` and the ops executed at the moved inputs) has every tensor's
    and change's mean square at most N^(2e) up to a small slope tolerance, e the engine's exponent; and the attention part of
    the head_dim block is far BELOW its bound (engine finding 9: attention learns one step late; the theorems are upper
    bounds and assert no attainment);
  * `test_adam_entries_are_bounded`: the shipped Adam's executed step has entries <= lr adamBound (`Cond.eE`), the init
    matrices have the operator norm^2 <= 64 s^2 (m + n) (`Cond.opE`);
  * `test_deterministic_lemmas`: the Lean lemmas behind the per-op bounds (`softmax_change_sq`, `contract_change_sq`,
    `ms_linear_entry`, `norm_change_le`, `attend_jensen`) on random data;
  * `test_heads_concentration`: the deterministic finding (`oneRow`: a bounded change of the input puts the whole output
    into one head, H times the average share, inside the operator-norm event) and its numerical counterpart: an Adam-trained
    block with H heads of fixed head_dim has a head share that grows only like a logarithm, the per-head score maxima
    grow slowly (polylogarithmically: P43, `test_head_score_tails.py`); with bounded heads the share is at most H;
  * `test_repeated_tokens_break_value_independence`: at init the attention output's scale is ms(v) / T only for DISTINCT tokens
    (the base-point claim `fZ`), Theta(ms v) when tokens repeat (why the witness does not grow `seq`);
  * `test_base_point_claims_at_init`: the scores' / logits' CLT bounds `fS` / `fU` at init.
Rounds 6 and 7 (the Gaussian witness for any shape: T >= 2 distinct tokens, H >= 2 heads; `trained_attention_gaussian_witness`,
`trained_attention_lower_event`):
  * `test_chi_lower_tail`: the chi-square lower tail P(sum Z_i^2 <= n/2) against the proved bound (e^(1/4)/sqrt 2)^n;
  * `test_gaussian_witness_network`: the witness network of `Rules.TrainedAttn.Gw` (T tokens, H heads, six independent
    Gaussian arrays at the engine's scales) simulated in float64 over many draws at several widths: the attention weights are
    nonzero and not uniform, the second moments E[q_i^2], E[S^2], E[lg^2] are below the proved bounds with ratios of order 1;
  * `test_value_independence_is_one_over_T`: Gaussian value-row second moments and the truncated expectation bound with K_Z=8;
  * `test_cross_term_second_moment`, `test_score_event_bound`: the exact second moments behind the probability bound;
  * `test_lower_event_bound_has_proved_mass_at_realistic_widths`: the crossing of `probBound` with 1/2 (N = 201 for T = H = 2,
    the Lean threshold 270; round 6's bound crossed at ~2^24) for several shapes;
  * `test_probability_bound_exceeds_monte_carlo`: the bound against a Monte Carlo estimate of P(E_N^c) (3 seeds).
"""
from __future__ import annotations


from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math
from fractions import Fraction
import re

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Mono, assumptions, derive_for, parameterize, torch_ops
from tensor_engine.assumptions import HEAD_AVERAGED_SCORES, Stated
from tensor_engine.claim_readers import used_by_references
from tensor_engine.exponents import mono_max
from tensor_engine.provenance import across_overlaps
from tensor_engine.solve import MAX_STREAM_ITERATIONS
from tests import bands
from tensor_engine.claims import (CLAIMS, RULE_MODEL_ATTN_HD_ADAM_TRAINED, RULE_MODEL_ATTN_HD_ADAM_TRAINED_NATURAL,
                                  RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED, RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL,
                                  TRAINED_ATTENTION_ADAM_ENTRIES, TRAINED_ATTENTION_CHI_LOWER,
                                  TRAINED_ATTENTION_GAUSSIAN_EVENT, TRAINED_ATTENTION_GAUSSIAN_WITNESS,
                                  TRAINED_ATTENTION_GLIN, TRAINED_ATTENTION_HEADS_FINDING,
                                  TRAINED_ATTENTION_LOWER_EVENT, TRAINED_ATTENTION_NONVACUOUS,
                                  TRAINED_ATTENTION_SCORE_CONSTS)
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import attention_block
from .cached import copied
from .gaussian_blocks import randn_blocks
from .lean_runner import requires_lean
from .prenorm_scaffolding import loglog_slope, mean_square

D64 = torch.float64
ETA, EPS0, BETAS = 0.3, 0.1, (0.9, 0.99)
EPS_NORM = 1e-6
SEQ = 8


pytestmark = pytest.mark.usefixtures("one_thread")


def test_claims_registered():
    claims = (TRAINED_ATTENTION_ADAM_ENTRIES, TRAINED_ATTENTION_SCORE_CONSTS, TRAINED_ATTENTION_HEADS_FINDING,
              RULE_MODEL_ATTN_HD_ADAM_TRAINED, RULE_MODEL_ATTN_HD_ADAM_TRAINED_NATURAL,
              TRAINED_ATTENTION_GAUSSIAN_EVENT, RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED,
              RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL, TRAINED_ATTENTION_NONVACUOUS,
              TRAINED_ATTENTION_CHI_LOWER, TRAINED_ATTENTION_GLIN, TRAINED_ATTENTION_GAUSSIAN_WITNESS,
              TRAINED_ATTENTION_LOWER_EVENT)
    from tensor_engine.claims import trained_attention
    assert set(claims) == set(trained_attention.CLAIMS)           # every registered claim is listed here
    assert len({c.name for c in claims}) == len(claims)
    for c in claims:
        assert c.lean_identity.strip() and len(c.statement) > 200


@copied
def _derived(grow):
    d = derive_for(attention_block(grow=grow), ADAM)
    return d, parameterize(d, ADAM)


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_the_shared_derivation_equals_a_fresh_one_for_its_variant(grow):
    d, rules = _derived(grow)
    fresh = derive_for(attention_block(grow=grow), ADAM)
    assert repr((d.forward, d.delta, d.grad, d.params, d.scales, d.factors)) == repr(
        (fresh.forward, fresh.delta, fresh.grad, fresh.params, fresh.scales, fresh.factors))
    assert repr(rules) == repr(parameterize(fresh, ADAM))
    assert _derived(grow)[0] is not d
    other = _derived("head_dim" if grow == "heads" else "heads")[0]
    assert repr(other.factors) != repr(d.factors)


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_scales_are_the_derived_rules(grow):
    """`Scales` is stated with the engine's derived scales: init std width^-1/2 and lr width^-1 for W_q, W_k, W_v, W_o, the
    embedding / norm gains at init 1 and lr 1, the unembedding at init and lr width^-1; and the forward exponents are those
    of `Attn.vals` (heads) / `AttnHd.vals` (head_dim): the scores width^0 resp. width^-1/2, attention weights seq^-1,
    the attention output, merge and W_o one read (P36, `test_attention_read_is_the_lean_models`) at most the coherent
    end 1 the Lean claims record, logits width^-1/2."""
    d, rules = _derived(grow)
    val = lambda m, n: m.value({"width": float(n), "seq": float(SEQ)})   # noqa: E731
    for name, init, lr in (("embed", 0.0, 0.0), ("ln", 0.0, 0.0), ("ln_f", 0.0, 0.0), ("W_q", -0.5, -1.0),
                           ("W_k", -0.5, -1.0), ("W_v", -0.5, -1.0), ("W_o", -0.5, -1.0), ("unembed", -1.0, -1.0)):
        r = rules[name]
        assert math.isclose(val(r.init_std, 64), 64 ** init) and math.isclose(val(r.lr, 64), 64 ** lr), name
    fwd = {k: str(v) for k, v in d.forward.items()}
    assert fwd["scores"] == ("1" if grow == "heads" else "n^(-1/2)")
    read = d.forward["attn"]
    # P36: the values' common part seq^(-beta/2) or sd(scores) P^1/2 over the lookup's rows (P ~ max(1 / vocab,
    # 1 / d_model)); its fixed vocabulary also floors m at 1 / vocab, even when scores shrink.
    common = Mono()
    assert read == mono_max([common, d.forward["scores"] + dict(across_overlaps(d.graph))["attn"]])
    assert (fwd["probs"], d.forward["merge"], d.forward["W_o"], fwd["unembed"]) == ("seq^-1", read, read, "n^(-1/2)")
    assert read.le(Mono())
    assert str(d.factors["scores"]) == ("1" if grow == "heads" else "n^-1")


def _componentwise(scale) -> Mono:
    """The Lean model's value of a scale (`Exp.max`): exact for a monomial, the componentwise max of a max's terms."""
    if isinstance(scale, Mono):
        return scale
    assert scale.kind == "max", scale
    terms = scale.terms
    return Mono.from_dict({a: max(m.get(a) for m in terms) for t in terms for a in t.axes})


@requires_lean
@pytest.mark.parametrize("grow,name", [("heads", "attn_plain_adam"), ("head_dim", "attn_head_dim_adam")])
def test_attention_read_is_the_lean_models(grow, name):
    """The hand-written Lean models `Attn.ops` / `AttnHd.ops` evaluate (`rulecheck`'s `sweep_builtin`) every tensor's
    forward scale and change to the engine's derivation: equal where it is one power law, its componentwise max where it
    is piecewise (the attention read, P36), which bounds it on every ray."""
    from .lean_runner import build_exe, run_exe
    from .rulecheck_differential_shared import _parse_opt, final_values
    (answer,) = run_exe(build_exe("rulecheck"), [f"sweep_builtin name={name} strict=0 cap={MAX_STREAM_ITERATIONS}"])
    assert answer.startswith("ok "), answer
    fields = dict(tok.split("=", 1) for tok in answer[3:].split(" "))
    lean = [[_parse_opt(v) for v in t.split("~")] for t in fields["vals"].split(";")]
    engine = final_values(attention_block(grow=grow), ADAM)
    assert len(lean) == len(engine)
    for (tensor, ours), theirs in zip(engine.items(), lean):
        assert [None if s is None else _componentwise(s) for s in ours] == theirs, tensor
        assert all(s is None or s.le(t) for s, t in zip(ours, theirs)), tensor
    # The fixed vocabulary floors the mean too, so both head growth choices keep the values' scale.
    assert engine["attn"][0] == Mono()


@requires_lean
@pytest.mark.parametrize("grow,name", [("heads", "attn_plain_adam"), ("head_dim", "attn_head_dim_adam")])
def test_attention_builtin_operation_matches_the_collision_capped_python_read(grow, name):
    """Compare the actual attend operands, structural floor, common count and raw read before taking envelopes."""
    from types import SimpleNamespace

    from tensor_engine import rules
    from tensor_engine.overlap import mean_collision
    from tensor_engine.rulelang.vocabulary import VARS
    from .lean_runner import build_exe, run_exe
    from .rulecheck_differential_shared import _call, _parse_opt

    d, _ = _derived(grow)
    op = d.graph.tensors["attn"].producer
    operands = rules.operands(op)
    xs = [d.forward[t.name] for t in operands]
    (answer,) = run_exe(build_exe("rulecheck"),
                        [f"sweep_builtin name={name} node=7 strict=1 cap={MAX_STREAM_ITERATIONS}"])
    assert answer.startswith("ok "), answer
    fields = dict(tok.split("=", 1) for tok in answer[3:].split())
    tensors = [*(t for t in d.graph.tensors.values() if t.producer is None), *(o.output for o in d.graph.ops)]
    assert [int(i) for i in fields["in"].split(".")] == [tensors.index(t) for t in operands]
    assert [_parse_opt(v) for v in fields["xs"].split(";")] == xs
    assert _parse_opt(fields["mean_collision"]) == mean_collision(op) == Mono()
    env = SimpleNamespace(op=op, a=d.assumptions)
    assert _parse_opt(fields["effective_count"]) == VARS["across_effective_count"](env) == Mono()
    _, expected = _call({"forward": rules.forward}, "forward", op, xs, [], None, None, None, None,
                        d.assumptions, "shared")
    assert expected == ((Mono(),), (), ())
    assert tuple(_parse_opt(v) for v in fields["terms"].split(";")) == expected[0]
    # In particular, shrinking logits cannot erase a fixed table's mean as T grows.
    assert d.forward["attn"] == d.forward["W_v"]


class Block:
    """The trained block of the module docstring; ``decomposition`` is the Lean model's (`TrainedAttn.Inst`)."""

    def __init__(self, grow, n, T=SEQ, V=16, Hfix=2, Dfix=8, seed=0, distinct=True):
        gen = torch.Generator().manual_seed(seed)
        self.grow, self.n, self.T, self.V = grow, n, T, V
        self.H, self.D = (n // Dfix, Dfix) if grow == "heads" else (Hfix, n // Hfix)
        d, rules = _derived(grow)
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "seq": float(T)})   # noqa: E731
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps)) for k, r in rules.items()}
        self.kappa = 1.0 if str(d.factors["scores"]) == "1" else 1.0 / n
        shapes = {"embed": (n, V), "W_q": (n, n), "W_k": (n, n), "W_v": (n, n), "W_o": (n, n), "unembed": (V, n)}
        self.W0 = {k: self.hp[k][0] * torch.randn(*s, generator=gen, dtype=D64) for k, s in shapes.items()}
        self.W0["ln"] = torch.ones(n, dtype=D64)
        self.W0["ln_f"] = torch.ones(n, dtype=D64)
        self.tok = torch.randperm(V, generator=gen)[:T] if distinct else torch.zeros(T, dtype=torch.long)
        self.x = torch.nn.functional.one_hot(self.tok, V).to(D64)
        self.target = int(torch.randint(0, V, (1,), generator=gen))
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}

    def forward(self, p):
        T, H, D, n = self.T, self.H, self.D, self.n
        h = torch_ops.linear(self.x[None], p["embed"], 1, 1)
        xh = torch_ops.norm(h, (-1,), p["ln"], EPS_NORM)
        q, k, v = (torch_ops.linear(xh, p[w], 1, 1).view(1, T, H, D) for w in ("W_q", "W_k", "W_v"))
        probs = causal_softmax(torch_ops.contract(q, k, 1, self.kappa))
        o = torch_ops.linear(attend(probs, v).reshape(1, T, n), p["W_o"], 1, 1)
        y = torch_ops.norm(h + o, (-1,), p["ln_f"], EPS_NORM)
        return torch_ops.linear(y, p["unembed"], 1, 1)[0]

    def train(self, steps):
        groups = [{"optimizer": ADAM, "betas": BETAS, "params": [self.p[k]], "lr": self.hp[k][1], "eps": self.hp[k][2],
                   "direction": "adam"} for k in self.p]
        opt = EngineOptimizer(groups)
        snaps = [{k: v.detach().clone() for k, v in self.p.items()}]
        for _ in range(steps):
            opt.zero_grad()
            lg = self.forward(self.p)[-1]
            torch.nn.functional.cross_entropy(lg[None], torch.tensor([self.target])).backward()
            opt.step()
            snaps.append({k: v.detach().clone() for k, v in self.p.items()})
        return snaps

    def decomposition(self, snaps):
        W0, T, n, H, D, V = self.W0, len(snaps) - 1, self.n, self.H, self.D, self.V
        dW = {k: snaps[T][k] - snaps[T - 1][k] for k in W0}
        G = {k: snaps[T - 1][k] - snaps[0][k] for k in W0}
        Tn = self.T
        z3 = lambda *s: torch.zeros(3, *s, dtype=D64)    # noqa: E731

        def lchg(name, x, dx):
            W, S, Gr = W0[name], dW[name], G[name]
            f = lambda M, u: u @ M.T                      # noqa: E731
            return torch.stack([f(S, x) + f(S, dx[0]) + f(Gr, dx[0]), f(W, dx[1]) + f(Gr, dx[1]) + f(W, dx[0]),
                                f(W, dx[2]) + f(Gr, dx[2])])

        def nchg(gain, dgain, x, dx):
            base = torch_ops.norm(x, (-1,), gain, EPS_NORM)
            return torch.stack([torch_ops.norm(x + dx[c], (-1,), gain + (dgain if c == 0 else 0), EPS_NORM) - base
                                for c in range(3)])

        out = {}
        h = self.x @ W0["embed"].T
        dh = lchg("embed", self.x, z3(Tn, V))
        xh = torch_ops.norm(h, (-1,), W0["ln"], EPS_NORM)
        dxh = nchg(W0["ln"], dW["ln"], h, dh)
        qr = Tn - 1
        q, dq = xh[qr] @ W0["W_q"].T, lchg("W_q", xh[qr], dxh[:, qr])
        k, dk = xh @ W0["W_k"].T, lchg("W_k", xh, dxh)
        v, dv = xh @ W0["W_v"].T, lchg("W_v", xh, dxh)
        qh, kh, vh = q.view(H, D), k.view(Tn, H, D), v.view(Tn, H, D)
        dqh, dkh, dvh = dq.view(3, H, D), dk.view(3, Tn, H, D), dv.view(3, Tn, H, D)
        S = self.kappa * torch.einsum("hd,shd->hs", qh, kh)
        dS = torch.stack([self.kappa * torch.einsum("hd,shd->hs", qh + dqh[c], kh + dkh[c]) - S for c in range(3)])
        P = torch.softmax(S, -1)
        dP = torch.stack([torch.softmax(S + dS[c], -1) - P for c in range(3)])
        Z = torch.einsum("hs,shd->hd", P, vh)
        dZ = torch.stack([torch.einsum("hs,shd->hd", P + dP[c], vh + dvh[c]) - Z for c in range(3)])
        Zf, dZf = Z.reshape(n), dZ.reshape(3, n)
        o, dO = Zf @ W0["W_o"].T, lchg("W_o", Zf, dZf)
        res, dres = h[qr] + o, dh[:, qr] + dO
        y = torch_ops.norm(res, (-1,), W0["ln_f"], EPS_NORM)
        dy = nchg(W0["ln_f"], dW["ln_f"], res, dres)
        lg, dlg = y @ W0["unembed"].T, lchg("unembed", y, dy)
        out.update(h=h, dh=dh, xh=xh, dxh=dxh, q=q, dq=dq, k=k, dk=dk, v=v, dv=dv, S=S, dS=dS, P=P, dP=dP, Z=Zf,
                   dZ=dZf, o=o, dO=dO, res=res, dres=dres, y=y, dy=dy, lg=lg, dlg=dlg)
        return out, dW


# the width exponents e of the engine's evaluation (`Attn.vals` / `AttnHd.vals`): ms <= N^(2 e); every change width^0
FORWARD_E = {"heads": {"S": 0.0, "lg": -0.5}, "head_dim": {"S": -0.5, "lg": -0.5}}


def _measure(grow, widths, steps=3, seeds=2):
    rows = {}
    for n in widths:
        acc = []
        for seed in range(seeds):
            b = Block(grow, n, seed=seed)
            dec, _ = b.decomposition(b.train(steps))
            r = {name: mean_square(dec[name]) for name in ("h", "xh", "q", "k", "v", "S", "P", "Z", "o", "res", "y", "lg")}
            for name in ("dh", "dxh", "dq", "dk", "dv", "dS", "dP", "dZ", "dO", "dres", "dy", "dlg"):
                for c in range(3):
                    r[f"{name}{c}"] = mean_square(dec[name][c])
            acc.append(r)
        rows[n] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
    return rows


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_trained_block_has_the_engine_exponents(grow):
    """Every tensor's mean square and every channel's change of the trained block grows at most like N^(2e) (up to a slope
    tolerance) for the engine's exponent e; the attention part of the head_dim block is far below its bound."""
    widths = (128, 256, 512)
    rows = _measure(grow, widths)
    tol = 0.35
    forward_e = {"S": FORWARD_E[grow]["S"], "lg": -0.5}
    for name in ("h", "xh", "q", "k", "v", "P", "Z", "o", "res", "y"):
        assert loglog_slope(widths, [rows[n][name] for n in widths]) <= tol, name       # width exponent 0
    for name, e in forward_e.items():
        assert loglog_slope(widths, [rows[n][name] for n in widths]) <= 2 * e + tol, name
    for name in ("dh", "dxh", "dq", "dk", "dv", "dS", "dP", "dZ", "dO", "dres", "dy", "dlg"):
        for c in range(3):
            vals = [rows[n][f"{name}{c}"] for n in widths]
            if max(vals) > 0:                                                   # the prop channel of a one-block graph is 0
                assert loglog_slope(widths, vals) <= tol, (name, c)
    if grow == "head_dim":
        # engine finding 9: the attention part is far below the envelope after three steps (no attainment asserted)
        for name in ("dS1", "dP1"):
            assert loglog_slope(widths, [rows[n][name] for n in widths]) < -0.5, name


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_adam_entries_are_bounded(grow):
    """`Cond.eE` ...: the executed Adam step has entries at most lr adamBound(beta1, beta2) whatever the gradients (here: the
    gradients of the real loss); `Cond.opE` ...: the Gaussian init matrices have |W0 v|^2 <= 64 sd^2 (m + n) |v|^2."""
    b1, b2 = BETAS
    bound = (1 - b1) / ((1 - b1 / math.sqrt(b2)) * math.sqrt(1 - b2))
    b = Block(grow, 128)
    snaps = b.train(4)
    for k in b.W0:
        lr = b.hp[k][1]
        for s in range(1, len(snaps)):
            assert float((snaps[s][k] - snaps[s - 1][k]).abs().max()) <= lr * bound * (1 + 1e-9), k
        W = b.W0[k]
        if W.dim() == 2:
            m, n = W.shape
            top = float(torch.linalg.matrix_norm(W, 2)) ** 2
            assert top <= 64 * b.hp[k][0] ** 2 * (m + n), k


def test_deterministic_lemmas():
    """The Lean lemmas behind the per-op bounds, on random data (including adversarial draws)."""
    rng = np.random.default_rng(0)
    sm = lambda a: np.exp(a - a.max()) / np.exp(a - a.max()).sum()      # noqa: E731
    for _ in range(200):
        T = int(rng.integers(2, 12))
        a = rng.normal(size=T) * rng.uniform(0, 3)
        M = rng.uniform(0, 2)
        d = rng.uniform(-M, M, size=T)
        p = sm(a).max()
        # softmax_change_sq: sum_s (P'_s - P_s)^2 <= 4 e^(4M) p^2 sum_s d_s^2
        assert ((sm(a + d) - sm(a)) ** 2).sum() <= 4 * math.exp(4 * M) * p ** 2 * (d ** 2).sum() + 1e-15
        # attend_jensen: (sum_s P_s v_s)^2 <= sum_s P_s v_s^2 ; attend_cs: Cauchy-Schwarz
        v = rng.normal(size=T)
        assert (sm(a) @ v) ** 2 <= sm(a) @ (v ** 2) + 1e-15
        w = rng.normal(size=T)
        assert (w @ v) ** 2 <= (w ** 2).sum() * (v ** 2).sum() + 1e-12
        # contract_change_sq (one head, D coordinates)
        Dn, kap = int(rng.integers(1, 9)), rng.uniform(0.1, 2)
        q, dq, k, dk = (rng.normal(size=Dn) for _ in range(4))
        lhs = (kap * (q + dq) @ (k + dk) - kap * q @ k) ** 2
        rhs = 3 * kap ** 2 * ((dq ** 2).sum() * (k ** 2).sum() + (q ** 2).sum() * (dk ** 2).sum()
                              + (dq ** 2).sum() * (dk ** 2).sum())
        assert lhs <= rhs + 1e-12
        # ms_linear_entry: ms(k W x) <= k^2 a^2 n^2 ms(x) for |W_ij| <= a (worst case: x = sign of a row sum pattern)
        m_, n_, a_, k_ = int(rng.integers(1, 6)), int(rng.integers(1, 9)), rng.uniform(0.1, 1.5), rng.uniform(0.2, 2)
        Wm = a_ * np.sign(rng.normal(size=(m_, n_)))
        x = rng.normal(size=n_)
        for xx in (x, np.sign(Wm[0])):
            assert ((k_ * Wm @ xx) ** 2).mean() <= k_ ** 2 * a_ ** 2 * n_ ** 2 * (xx ** 2).mean() + 1e-12
        # norm_change_le: ms(N_(G+dG)(h+dh) - N_G(h)) <= 2 g^2 min(4 ms(dh)/xl, 4) + 2 a^2 when ms(h) >= xl
        n2 = int(rng.integers(2, 10))
        h = rng.normal(size=n2) + rng.uniform(-1, 1)
        dh = rng.normal(size=n2) * rng.uniform(0, 3)
        G = rng.uniform(-2, 2, size=n2)
        dG = rng.uniform(-0.5, 0.5, size=n2)
        gam, aa, xl = float(np.abs(G).max()), float(np.abs(dG).max()), (h ** 2).mean()
        nrm = lambda u, g: u / math.sqrt((u ** 2).mean() + 1e-6) * g       # noqa: E731
        change = ((nrm(h + dh, G + dG) - nrm(h, G)) ** 2).mean()
        assert change <= 2 * gam ** 2 * min(4 * (dh ** 2).mean() / xl, 4) + 2 * aa ** 2 + 1e-12


def test_heads_concentration():
    """`heads_concentration` and its numerical counterpart. (1) `oneRow`: operator norm^2 <= 64 s^2 (m + n) and a bounded input
    change whose image lies entirely in head 0 (H times the average share). (2) Adam-trained blocks: with a bounded number of
    heads the head share is at most H (deterministic: `headSup_of_heads_le`); with H growing heads of fixed head_dim the
    share of the large change channels grows only like a logarithm (the maxima of heavy-tailed head norms), and the per-head
    score maxima grow slowly: no polynomial concentration, so the engine's rules are not contradicted (the theorem needs the
    per-head conditions as hypotheses all the same)."""
    for H, Dn, s in ((1, 4, 0.7), (3, 5, 0.3), (8, 8, 1.0)):
        n = H * Dn
        W = np.zeros((n, n))
        W[0, :] = s                                               # row (head 0, coordinate 0)
        assert np.linalg.norm(W, 2) ** 2 <= 64 * s ** 2 * (2 * n)
        y = W @ np.ones(n)
        head = (y.reshape(H, Dn) ** 2).sum(1)
        assert head[0] == pytest.approx(H * Dn * (y ** 2).mean()) and head[1:].sum() == 0.0

    def shares(grow, widths):
        out = {}
        for n in widths:
            acc = []
            for seed in range(2):
                b = Block(grow, n, seed=seed)
                dec, _ = b.decomposition(b.train(3))
                H, Dn = b.H, b.D
                r = {}
                for name in ("dq", "dk", "dv"):
                    for c in (0, 1):
                        x = dec[name][c].reshape(-1, H, Dn)
                        hs = (x ** 2).sum(-1)                      # (positions, heads)
                        r[f"{name}{c}"] = float((hs.max(-1).values / hs.mean(-1)).max())
                r["maxS"] = float(dec["S"].abs().max())
                r["maxdS1"] = float(dec["dS"][1].abs().max())
                acc.append(r)
            out[n] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        return out

    bounded = shares("head_dim", (64, 256))
    for n in bounded:
        for k, v in bounded[n].items():
            if k.startswith("d"):
                assert v <= 2.0 + 1e-9, (n, k, v)                 # H = 2 heads: at most H times the average share
    growing = shares("heads", (64, 512))                           # H = 8 and 64 heads
    for k in ("dq1", "dk1", "dv1"):
        assert growing[512][k] <= 8 * growing[64][k], (k, growing)            # linear in H would be 8x
    assert growing[512]["maxdS1"] <= 4 * growing[64]["maxdS1"] and growing[512]["maxS"] <= 4 * growing[64]["maxS"]


def test_repeated_tokens_break_value_independence():
    """The base-point claim `fZ` (E ms(attn) <= K_Z q_v / T): at init ms(Z) / ms(v) ~ 1 / T for DISTINCT tokens, ~ 1 for a
    repeated token (all values equal): with the engine's Theta(1) vocabulary and T -> infinity the tokens repeat, which is why
    the non-vacuity witness does not grow `seq`. (The engine's `value_independence` assumption states this.)"""
    ratios = {True: [], False: []}
    for distinct in (True, False):
        for seed in range(6):
            b = Block("head_dim", 256, seed=seed, distinct=distinct)
            dec, _ = b.decomposition([b.W0, b.W0])
            ratios[distinct].append(mean_square(dec["Z"]) / mean_square(dec["v"][-1]))
    assert np.mean(ratios[True]) < 3.0 / SEQ
    assert np.mean(ratios[False]) > 0.5


def test_base_point_claims_at_init():
    """`fS`, `fU` at initialisation: E ms(S) <= K_S kappa^2 D q_q q_k and E ms(lg) <= K_U ku^2 sU^2 d_model gamma_f^2, with the
    parameters' scales of `Scales` (q_q = q_k = k^2 rho s^2 N^w gamma^2, rho = max(1, P / N^w), P = 64 (n + n^2/m))."""
    for grow in ("heads", "head_dim"):
        for n in (64, 128):
            b = Block(grow, n, seed=3)
            dec, _ = b.decomposition([b.W0, b.W0])
            rho = max(1.0, 64 * (n + n * n / n) / n)
            sq = b.hp["W_q"][0] ** 2
            qq = rho * sq * n * 1.0
            bound_S = b.kappa ** 2 * b.D * qq * qq
            assert float((dec["S"] ** 2).mean()) <= bound_S
            bound_U = b.hp["unembed"][0] ** 2 * n * 1.0
            assert mean_square(dec["lg"]) <= 4 * bound_U                   # K_U of order 1 (CLT: ms(lg) ~ sU^2 n ms(y))


# ---- round 6: the Gaussian witness -----------------------------------------------------------------------------------

def test_chi_lower_tail():
    """`trained_attention_chi_lower`: P(sum_i Z_i^2 <= n/2) <= (e^(1/4)/sqrt 2)^n, e^(1/4)/sqrt 2 = 0.908... < 1."""
    base = math.exp(0.25) / math.sqrt(2.0)
    assert 0.9 < base < 0.92
    rng = np.random.default_rng(0)
    for n in (4, 8, 16, 32, 64):
        z = rng.standard_normal((200000, n))
        freq = float(((z ** 2).sum(axis=1) <= n / 2).mean())
        assert freq <= base ** n * 1.001 + 3e-5, (n, freq, base ** n)
    # the bound is not vacuous growth: it decays geometrically
    assert base ** 64 < 3e-3


class GaussWitness:
    """Python transcription of `Rules.TrainedAttn.Gw.net` (GaussNet.lean) for any shape (T tokens, H heads), batched over
    draws, float64: T >= 2 positions holding the T distinct tokens (token s at position s), H heads, D = ceil(N) + 1,
    d_model = H D, the query row the last position. Stop at scores, value aggregation, or logits. Raw projection
    recordings hold at most the first 100 matrices of each requested projection."""

    def __init__(self, N: float, B: int, seed: int, T: int = 2, H: int = 2, *, through="logits", record_qk=True):
        self.N, self.B, self.T, self.H = N, B, T, H
        self.D = math.ceil(N) + 1
        self.V = T
        self.n = H * self.D
        g = torch.Generator().manual_seed(seed)
        n = self.n

        self.Ze = torch.randn(B, n, self.V, generator=g, dtype=D64)
        self.h = self.Ze.transpose(1, 2).contiguous()                        # (B, T, n): token s at position s, ke = sE = 1
        ms = (self.h ** 2).mean(-1, keepdim=True)
        self.xh = self.h / torch.sqrt(ms + 1.0)                              # RMS norm, gain 1, eps 1
        keep = 100 if record_qk else 0
        q, self.Zq_head = self._project(g, "bij,bj->bi", self.xh[:, T - 1], keep)
        k, self.Zk_head = self._project(g, "bij,bsj->bsi", self.xh, keep)
        self.q, self.k = q, k
        self.kappa = 1.0 / self.D
        qh = q.view(B, H, self.D)
        kh = k.view(B, T, H, self.D)
        self.S = self.kappa * torch.einsum("bhd,bshd->bhs", qh, kh)          # (B, H, T)
        if through == "scores":
            return
        self.P = torch.softmax(self.S, dim=-1)                               # the query row (last) attends all T keys
        self.v, self.Zv_head, self.Z = self._draw_values(g)
        if through == "values":
            return
        self.o, self.Zo_head = self._project(g, "bij,bj->bi", self.Z)
        self.Zu = torch.randn(B, self.V, n, generator=g, dtype=D64)
        self.res = self.h[:, T - 1] + self.o
        self.y = self.res / torch.sqrt((self.res ** 2).mean(-1, keepdim=True) + 1.0)
        self.lg = torch.einsum("bvj,bj->bv", self.Zu / N, self.y)

    def _project(self, gen, spec, x, keep=100):
        """Project one block at a time with the original Gaussian draw order and copy the requested raw prefix."""
        block, out, head = 64, [], []
        sh = 1.0 / math.sqrt(self.N)
        start = 0
        for w in randn_blocks(self.B, (self.n, self.n), block, gen, D64):
            out.append(torch.einsum(spec, w * sh, x[start:start + len(w)]))
            if start < keep:
                head.append(w[:keep - start].clone())
            start += len(w)
            del w
        return torch.cat(out), torch.cat(head) if head else None

    def _draw_values(self, gen, keep=100):
        """Draw values and aggregate them with the fixed embeddings and attention weights."""
        v, head = self._project(gen, "bij,bsj->bsi", self.xh, keep)
        vh = v.view(self.B, self.T, self.H, self.D)
        Z = torch.einsum("bhs,bshd->bhd", self.P, vh).reshape(self.B, self.n)
        return v, head, Z

    def score_event(self):
        return (self.S.abs() <= 1.0).flatten(1).all(-1)

    def event_failures(self):
        """Per draw: the norm-input lower-bound event `LowEv` (ms(embed) >= 1/2 at every position, ms(res) >= 1/16) and the
        score event `ScEv` (every score at most 1 in modulus) as booleans (True = holds)."""
        low = ((self.h ** 2).mean(-1) >= 0.5).all(-1) & ((self.res ** 2).mean(-1) >= 1.0 / 16)
        return low, self.score_event()


def _prob_bound(N, T, H):
    """`Rules.TrainedAttn.Gw.probBound` (GaussProb.lean), as a float."""
    D_ = math.ceil(N) + 1
    n = H * D_
    a = 9 * math.exp(-8)
    chi = math.exp(0.25) / math.sqrt(2.0)
    return (6 * a ** n + T * chi ** n + 1024 * T * n / (49 * N ** 2) + H * T * ((1 / D_) ** 2 * D_ * (n ** 2 / N ** 2)))


def _lean_half_threshold(T, H):
    """`Rules.TrainedAttn.Gw.probBound_le_half`: probBound N <= 1/2 for all N >= (5/2) T H (22 + (5/4) H^2)."""
    return 2.5 * T * H * (22 + 1.25 * H * H)


def _exact_crossing(T, H, level=0.5):
    N = max(T, 2)
    while _prob_bound(N, T, H) > level:
        N += 1
    return N


@pytest.mark.parametrize("T,H", [(2, 2), (4, 2), (2, 3)])
def test_gaussian_witness_network(T, H):
    """The witness network of `Rules.TrainedAttn.Gw` for several shapes: the attention weights are nonzero and not uniform,
    the second moments E[q_i^2], E[S^2], E[lg^2] are below the proved bounds (with the true constants: ratios of order 1,
    the bounds are not vacuous), Jensen's ms(Z) <= sum_s ms(v_s) holds, the operator-norm event holds."""
    ratios = {}
    for N in (16, 32, 64):
        w = GaussWitness(float(N), 1000, seed=N + 10 * T + H, T=T, H=H)
        n, D_, Nf = w.n, w.D, float(N)
        assert float(w.S.abs().mean()) > 0
        assert float((w.P - 1.0 / T).abs().max()) > 0                         # not uniform
        eq = float((w.q ** 2).mean())                                          # E q_i^2 <= n / N
        assert eq <= n / Nf, (N, eq, n / Nf)
        eS = float((w.S ** 2).mean())                                          # E S^2 <= kappa^2 D n^2 / N^2
        bS = w.kappa ** 2 * D_ * n ** 2 / Nf ** 2
        assert eS <= bS, (N, eS, bS)
        elg = float((w.lg ** 2).mean())                                        # E ms(lg) <= n / N^2
        assert elg <= n / Nf ** 2, (N, elg, n / Nf ** 2)
        ratios[N] = (eq / (n / Nf), eS / bS, elg / (n / Nf ** 2))
        msv = (w.v ** 2).mean(-1)                                              # (B, T)
        msZ = (w.Z ** 2).mean(-1)
        assert float((msZ - msv.sum(-1)).max()) <= 1e-9                        # Jensen: ms(Z) <= sum_s ms(v_s)
        for arr in (w.Zq_head[:20], w.Zv_head[:20], w.Zo_head[:20], w.Ze[:20]):             # the operator-norm event
            m, nn_ = arr.shape[1], arr.shape[2]
            assert float((torch.linalg.matrix_norm(arr, ord=2) ** 2).max()) <= 64 * (m + nn_)
    for N, (a, b, c) in ratios.items():
        assert 0.05 < a <= 1 and 0.005 < b <= 1 and 0.05 < c <= 1, (N, a, b, c, T, H)


def test_value_independence_is_one_over_T():
    """The conditional Gaussian row identity and the resulting truncated expectation have no head factor."""
    scaled = {}
    for T, H in ((2, 2), (2, 4), (4, 2), (8, 3)):
        N = 64
        ratios = []
        for seed in range(3):
            w = GaussWitness(float(N), 300, seed=100 * T + seed, T=T, H=H, through="values", record_qk=False)
            msv = (w.v ** 2).mean(-1)[:, -1]
            msZ = (w.Z ** 2).mean(-1)
            ratios.append(float(msZ.mean() / msv.mean()))
            n = w.n
            q5 = max(1.0, 128 * n / N)
            sc = w.score_event()
            assert float((msZ * sc).mean()) <= 8 * q5 / T                     # the theorem is an expectation bound
            # the deterministic chain with measured operator norms (any draw, scores bounded by m)
            opZv = torch.linalg.matrix_norm(w.Zv_head[:100], ord=2) ** 2
            opZe = torch.linalg.matrix_norm(w.Ze[:100], ord=2) ** 2
            m = w.S[:100].abs().flatten(1).max(-1).values
            bound = H * (1.0 / N) * opZv * opZe * torch.exp(2 * m) / T
            assert bool(((w.Z[:100] ** 2).sum(-1) <= bound * (1 + 1e-9)).all())
        scaled[T, H] = float(np.mean(ratios))
    for (T, H), r in scaled.items():
        assert 0.8 / T <= r <= 1.6 / T, (T, r)                                 # ~ 1/T, with T-independent constants
    assert scaled[8, 3] < 0.6 * scaled[2, 2]                                   # and it does decay (not Jensen's constant)


def _assert_conditional_value_moments(rows, expected, z_good):
    indicator = z_good[:, None]
    observed = rows.square().mean(dim=(0, 3)) * indicator
    truncated_expected = expected * indicator
    assert torch.allclose(observed, truncated_expected, rtol=0.1, atol=0.01), (observed, truncated_expected)


def test_gaussian_value_row_identity_is_headwise():
    """With embeddings and attention fixed (checked unchanged after the draws), fresh value matrices obey the truncated
    identity for each draw and head."""
    N, T, H = 16, 2, 4
    w = GaussWitness(float(N), 12, seed=902, T=T, H=H, through="values")
    coeff = torch.einsum("bht,btn->bhn", w.P, w.xh)
    expected = coeff.square().sum(-1) / N
    embedding_op = torch.linalg.matrix_norm(w.Ze, ord=2).square() <= 64 * (w.n + w.V)
    z_good = embedding_op & w.score_event()
    assert 2 <= int(z_good.sum()) < len(z_good)

    trunk = ("Ze", "Zq_head", "Zk_head", "P")
    before = {name: getattr(w, name).clone() for name in trunk}
    samples = []
    for value_seed in range(903, 1159):
        _, _, Z = w._draw_values(torch.Generator().manual_seed(value_seed), keep=0)
        samples.append(Z.reshape(w.B, H, w.D))
    for name in trunk:
        assert torch.equal(getattr(w, name), before[name]), name
    rows = torch.stack(samples)
    assert not torch.equal(rows[0], rows[1])                                 # the draws are fresh
    _assert_conditional_value_moments(rows, expected, z_good)

    heads = rows.clone()
    heads[:, :, 1] = torch.sqrt(heads[:, :, 0].square() + heads[:, :, 1].square())
    heads[:, :, 0] = 0
    with pytest.raises(AssertionError):
        _assert_conditional_value_moments(heads, expected, z_good)

    first, second = z_good.nonzero().flatten()[:2]
    draws = rows.clone()
    draws[:, second] = torch.sqrt(draws[:, first].square() + draws[:, second].square())
    draws[:, first] = 0
    with pytest.raises(AssertionError):
        _assert_conditional_value_moments(draws, expected, z_good)


@pytest.mark.parametrize("T,H", [(2, 2), (4, 2)])
def test_cross_term_second_moment(T, H):
    """`Gw.ho_sq`: E<h, o>^2 = N^-1 E[|h|^2 |Z|^2] <= T d^3 / N^2 (<h, o> = sum_i h_i (res_i - h_i), the residual's cross term).
    The identity over 64 seeds by the bootstrap-t (at eight the t band rejected at 2.9x its level: skewed seeds)."""
    for N in (24, 48):
        lhs, rhs, n = [], [], None
        for seed in range(64):
            w = GaussWitness(float(N), 1500, seed=7 * N + seed + T, T=T, H=H)
            n = w.n
            ho = (w.h[:, T - 1] * w.o).sum(-1)
            lhs.append(float((ho ** 2).mean()))
            rhs.append(float(((w.h[:, T - 1] ** 2).sum(-1) * (w.Z ** 2).sum(-1)).mean()) / N)
        lhs_m, rhs_m = float(np.mean(lhs)), float(np.mean(rhs))
        low, high = bands.ratio_bootstrap(lhs, rhs, 1.0, tests=2)          # the glin identity, seeds as replicates
        assert low <= lhs_m / rhs_m <= high, (N, lhs_m, rhs_m, low, high)
        assert lhs_m <= T * n ** 3 / N ** 2, (N, lhs_m, T * n ** 3 / N ** 2)   # the proved bound
        assert lhs_m >= 0.02 * T * n ** 3 / N ** 2 / T ** 2                    # not vacuous: the bound loses <= ~T^2 (Jensen) and ms(xh) ~ 1/2


@pytest.mark.parametrize("T,H", [(2, 2), (4, 2)])
def test_score_event_bound(T, H):
    """Check `Gw.score_compl` and a sharper finite-sample bound from the conditional Gaussian score tails."""
    for N in (16, 64):
        w = GaussWitness(float(N), 3000, seed=N + T + H, T=T, H=H, through="scores", record_qk=False)
        sc = w.score_event()
        frac = float((~sc).double().mean())
        bound = H * T * (1.0 / w.D) ** 2 * w.D * (w.n ** 2 / N ** 2)
        assert frac <= bound

        # Given q and the embeddings, each score is centered Gaussian; union-bound over heads and positions.
        q_norm = w.q.view(w.B, H, w.D).norm(dim=-1, keepdim=True)
        score_sd = w.kappa * q_norm * w.xh.norm(dim=-1)[:, None, :] / math.sqrt(N)
        tail_bound = float(torch.erfc(1 / (math.sqrt(2) * score_sd)).sum(dim=(1, 2)).clamp(max=1).mean())
        slack = math.sqrt(math.log(1e6) / (2 * w.B))                         # one-sided Hoeffding, independent draws
        assert frac <= tail_bound + slack < 1, (N, T, H, frac, tail_bound)


def test_lower_event_bound_has_proved_mass_at_realistic_widths():
    """`probBound` (trained_attention_lower_event): the event E_N^c has probability at most 6 (9 e^-8)^d + T chi^d +
    1024 T d / (49 N^2) + H T kappa^2 D d^2 / N^2, which is below 1/2 from N = 201 (T = H = 2) and, as a Lean theorem
    (`probBound_le_half`), from N = (5/2) T H (22 + (5/4) H^2) = 270; round 6's bound crossed 1/2 at N ~ 2^24."""
    crossings = {(2, 2): 201, (4, 2): 400, (8, 2): 798, (16, 2): 1595, (2, 3): 360, (2, 4): 592, (4, 4): 1182}
    for (T, H), c in crossings.items():
        assert _prob_bound(c, T, H) <= 0.5 < _prob_bound(c - 1, T, H), (T, H, c)
        assert _exact_crossing(T, H) == c
        # the Lean threshold is an upper bound on the crossing and the bound stays below 1/2 from there on
        thr = _lean_half_threshold(T, H)
        assert thr >= c
        Ns = np.unique(np.geomspace(thr, 1e7, 60).astype(int))
        assert all(_prob_bound(float(N), T, H) <= 0.5 for N in Ns), (T, H)
    assert _lean_half_threshold(2, 2) == 270 and _lean_half_threshold(4, 2) == 540
    assert _lean_half_threshold(16, 2) <= 4096 and _lean_half_threshold(4, 4) <= 4096     # realistic widths
    # round 6: the old bound (2^20 constant from operator-norm bounds) crossed 1/2 only at ~2^24
    old = lambda N: (6 * (9 * math.exp(-8)) ** (2 * (math.ceil(N) + 1)) + 2 * (math.exp(0.25) / math.sqrt(2)) ** (2 * (math.ceil(N) + 1))
                     + 1048576 * (2 + 2 * (math.ceil(N) + 1)) / N ** 2)
    assert old(2 ** 20) > 0.5 > old(2 ** 25)
    assert _prob_bound(2 ** 12, 2, 2) < 0.1 and _prob_bound(2 ** 12, 2, 2) < 1e-3 * old(2 ** 12)
    # the bound tends to 0 and is monotone from the Lean threshold on
    vals = [_prob_bound(float(N), 2, 2) for N in (300, 600, 1200, 2400, 4800, 1e5, 1e7)]
    assert all(x >= y for x, y in zip(vals, vals[1:])) and vals[-1] < 1e-5


@pytest.mark.parametrize("T,H,widths", [(2, 2, (12, 24, 48, 96, 200)), (4, 2, (24, 48, 96, 200)), (2, 3, (24, 48, 96))])
def test_probability_bound_exceeds_monte_carlo(T, H, widths):
    """The proved bound on P(E_N^c) against a Monte Carlo estimate of P(not LowEv or not ScEv) (3 seeds, chunks of draws):
    the bound is valid at every width (it is above the estimate; the failure of the operator-norm event has probability
    < 1e-6 at these sizes and is checked on a few draws), and it is nontrivial (below 1) from N ~ 100-200 on."""
    fails = {}
    for N in widths:
        bad = total = 0
        for seed in range(3):
            for chunk in range(4):
                B = max(20, int(6e6 / (6 * (H * (math.ceil(N) + 1)) ** 2)))
                B = min(B, 400)
                w = GaussWitness(float(N), B, seed=1000 * seed + 17 * chunk + N, T=T, H=H)
                low, sc = w.event_failures()
                bad += int((~(low & sc)).sum())
                total += B
                if chunk == 0 and seed == 0:
                    for arr in (w.Zq_head[:10], w.Zk_head[:10], w.Zv_head[:10], w.Zo_head[:10]):
                        assert float((torch.linalg.matrix_norm(arr, ord=2) ** 2).max()) <= 64 * (arr.shape[1] + arr.shape[2])
        freq = bad / total
        bound = _prob_bound(float(N), T, H)
        # a binomial slack of 4 standard errors keeps the test deterministic-in-spirit for the small widths
        assert freq <= bound + 4 * math.sqrt(max(freq * (1 - freq), 1e-4) / total) + 1e-9, (T, H, N, freq, bound)
        fails[N] = (freq, bound)
    assert fails[widths[-1]][0] <= 0.05
    if (T, H) == (2, 2):
        assert fails[200][1] < 0.6                                              # nontrivial proved mass at N = 200


def _cited_assumptions(text):
    """The stated assumptions a claim's prose cites: `assumptions.NAME` references and backticked stated names."""
    stated = {key: value for key, value in vars(assumptions).items() if isinstance(value, Stated)}
    dotted = {stated[ref.rpartition(".")[2]] for ref in used_by_references(text)
              if ref.startswith("assumptions.") and ref.rpartition(".")[2] in stated}
    named = {value.name: value for value in stated.values()}
    return dotted | {named[name] for name in re.findall(r"`([^`]+)`", text) if name in named}


def test_fixed_head_bounds_are_not_the_head_averaged_premise():
    """A claim taking a per-head bound with an N-independent constant (`HeadSup`, |S| <= M0) does not cite
    `head-averaged scores`, which P43 restricts to head averages; the heads-growing graph, which reaches the rule,
    states the averaged premise."""
    fixed = [claim for claim in CLAIMS.values()
             if "HeadSup" in claim.lean_identity or "S hd s| ≤ M0" in claim.lean_identity]
    assert {RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED, RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL} <= set(fixed)
    for claim in fixed:
        assert HEAD_AVERAGED_SCORES not in _cited_assumptions(claim.used_by + claim.statement), claim.name
    assert HEAD_AVERAGED_SCORES in _derived("heads")[0].stated
