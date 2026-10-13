"""Area TrainedDeep (tensor_engine/claims/trained_deep.py): rule-level soundness of the engine's exponents for a TRAINED
pre-norm residual relu-MLP stack with depth as a growing axis (no gradient independence).

Numerical validation (float64, CPU, one thread) of what the Lean theorems state, on the real stack trained by the shipped
Adam (`EngineOptimizer`) with the engine's derived parameterization (`derive_for` / `parameterize` of
`tests/models.py: prenorm_mlp_stack`), alpha = 1 (derived) and alpha = 1/2 (imposed, init independent of depth):
  * the claims' scales are the engine's rules, and the alpha statement (`rules.depth_coherence`): the coherent prop
    reading gives the same rules at alpha = 1 and none at alpha = 1/2;
  * the model's channel decomposition of the trained network (exactly the Lean definitions `PNNet.state`, `db`, ...:
    base point = init, the last step and the grown part of every block) has the engine's exponents: the stream's change
    and every block change stay O(1) as width and depth grow (the blocks' own changes L^-1/2 per step at alpha = 1/2);
  * the alpha = 1/2 hypothesis (aggregate cross terms of different blocks' PROPAGATED changes small next to their
    diagonal): near 0 for independently initialised blocks, of order L - 1 (coherent) for tied blocks.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, DerivationError, Mono, derive_for, parameterize
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import prenorm_mlp_stack
from .patching import patch_depth_coherence

D = torch.float64
ETA, EPS0, BETAS, EPS_NORM = 0.3, 0.1, (0.9, 0.99), 1e-5


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _ms(x):
    return float((x ** 2).mean())


def test_claims_registered():
    from tensor_engine.claims import trained_deep
    claims = trained_deep.CLAIMS
    assert claims, "the area registers its claims"
    assert len({c.name for c in claims}) == len(claims)
    for c in claims:
        assert c.lean_identity.strip() and len(c.statement) > 200, c.name
    names = {c.name for c in claims}
    assert {"prenorm_prop_alpha", "prenorm_adam_trained_alpha_one", "prenorm_adam_trained_alpha_half",
            "prenorm_stream_uniform_alpha_one", "prenorm_stream_uniform_alpha_half",
            "prenorm_trained_nonvacuous", "prenorm_trained_nonvacuous_history"} <= names, names


ALPHAS = {"1": (None, ()), "1/2": (Mono.of(depth="-1/2"), ("depth",))}


def _derive(alpha: str):
    scale, iio = ALPHAS[alpha]
    d = derive_for(prenorm_mlp_stack(scale), ADAM, init_independent_of=iio)
    assert d.issues == []
    return parameterize(d, ADAM), d


_rules = functools.lru_cache(maxsize=None)(_derive)


def test_claim_scales_are_the_derived_rules():
    """The scales the Lean theorems are stated with (`Rules/PreNormStack.lean`): init W_e 1, W_a / W_b width^-1/2,
    W_out width^-1; Adam lr W_e 1, blocks width^-1 (times depth^-1/2 at alpha = 1/2), W_out width^-1; branch multiplier
    depth^-1 derived at alpha = 1."""
    for alpha, block_lr_depth in (("1", 0), ("1/2", -0.5)):
        rules, d = _rules(alpha)
        val = lambda m, n, L: m.value({"width": float(n), "depth": float(L)})       # noqa: E731
        for name, init_w, lr_w, lr_d in (("W_e", 0, 0, 0), ("W_a", -0.5, -1, block_lr_depth),
                                         ("W_b", -0.5, -1, block_lr_depth), ("W_out", -1, -1, 0)):
            r = rules[name]
            assert np.isclose(val(r.init_std, 64, 16), 64.0 ** init_w), name
            assert np.isclose(val(r.lr, 64, 16), 64.0 ** lr_w * 16.0 ** lr_d), (alpha, name)
        if alpha == "1":
            assert d.factors["res"] == Mono.of(depth=-1)


def test_prop_alignment_alpha_statement(monkeypatch):
    """Python side of `prenorm_prop_alpha`: the coherent prop reading leaves the alpha = 1 rules unchanged and admits no
    stable parameterization at alpha = 1/2 (the Lean model rejects the tied forward bound there)."""
    r2 = {k: (v.lr, v.eps, v.init_std) for k, v in _rules("1")[0].items()}
    patch_depth_coherence(monkeypatch, prop="aligned")
    r1 = {k: (v.lr, v.eps, v.init_std) for k, v in _derive("1")[0].items()}
    assert r1 == r2
    with pytest.raises(DerivationError):
        _derive("1/2")


class _Stack:
    """The derived-gauge stack x -> W_e -> [N -> W_a -> relu -> W_b] x L (multiplier k) -> N -> W_out, the norms
    without gain (eps EPS_NORM). ``tied``: every block shares one W_a and one W_b."""

    def __init__(self, n, L, alpha, seed, d0=4, tied=False):
        gen = torch.Generator().manual_seed(seed)
        rules, _ = _rules(alpha)
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})   # noqa: E731
        self.n, self.L, self.tied = n, L, tied
        self.k = 1.0 / L if alpha == "1" else L ** -0.5
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps)) for k, r in rules.items()}
        sd = {k: v[0] for k, v in self.hp.items()}
        nb = 1 if tied else L
        self.W0 = {"W_e": sd["W_e"] * torch.randn(n, d0, generator=gen, dtype=D),
                   "W_out": sd["W_out"] * torch.randn(1, n, generator=gen, dtype=D)}
        for l in range(nb):
            self.W0[f"W_a{l}"] = sd["W_a"] * torch.randn(n, n, generator=gen, dtype=D)
            self.W0[f"W_b{l}"] = sd["W_b"] * torch.randn(n, n, generator=gen, dtype=D)
        self.x = torch.randn(d0, generator=gen, dtype=D)
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}

    def blk(self, l):
        return 0 if self.tied else l

    @staticmethod
    def norm(x):
        return x / torch.sqrt((x ** 2).mean() + EPS_NORM)

    def forward(self, p):
        x = p["W_e"] @ self.x
        for l in range(self.L):
            j = self.blk(l)
            x = x + self.k * (p[f"W_b{j}"] @ torch.relu(p[f"W_a{j}"] @ self.norm(x)))
        return p["W_out"] @ self.norm(x)

    def train(self, steps):
        group = lambda k: k.rstrip("0123456789")                 # noqa: E731
        groups = [{"params": [self.p[k]], "lr": self.hp[group(k)][1], "eps": self.hp[group(k)][2], "direction": "adam"}
                  for k in self.p]
        opt = EngineOptimizer(groups, betas=BETAS)
        snaps = [{k: v.detach().clone() for k, v in self.p.items()}]
        for _ in range(steps):
            opt.zero_grad()
            torch.log1p(torch.exp(-self.forward(self.p)[0])).backward()
            opt.step()
            snaps.append({k: v.detach().clone() for k, v in self.p.items()})
        return snaps

    def decomposition(self, snaps):
        """The Lean model's channel decomposition (`PNNet.state`, `db`, ...) at the base point W0 with the last step
        dW = W_T - W_(T-1) and the grown part G = W_(T-1) - W_0 of every matrix."""
        W0, T = self.W0, len(snaps) - 1
        dW = {k: snaps[T][k] - snaps[T - 1][k] for k in W0}
        G = {k: snaps[T - 1][k] - snaps[0][k] for k in W0}

        def chg(name, x, dx):          # linChg: shared, local, prop
            W, S, Gr = W0[name], dW[name], G[name]
            return [S @ x + S @ dx[0] + Gr @ dx[0], W @ dx[1] + Gr @ dx[1] + W @ dx[0], W @ dx[2] + Gr @ dx[2]]

        zero = torch.zeros(self.n, dtype=D)
        e = W0["W_e"] @ self.x
        de = chg("W_e", self.x, [torch.zeros_like(self.x)] * 3)
        x, s = e, de[0] + de[1] + de[2]
        out = {"s": [], "db": [], "x": []}
        for l in range(self.L):
            j = self.blk(l)
            u = self.norm(x)
            du = [zero, zero, self.norm(x + s) - u]
            a = W0[f"W_a{j}"] @ u
            da = chg(f"W_a{j}", u, du)
            h = torch.relu(a)
            dh = [torch.relu(a + d) - h for d in da]
            b = W0[f"W_b{j}"] @ h
            db = chg(f"W_b{j}", h, dh)
            out["s"].append(s)
            out["x"].append(x)
            out["db"].append(db)
            x, s = x + self.k * b, s + self.k * (db[0] + db[1] + db[2])
        out["xL"], out["sL"] = x, s
        return out


def _measure(n, L, alpha, seeds=2, steps=3, tied=False):
    rows = []
    for seed in range(seeds):
        net = _Stack(n, L, alpha, seed, tied=tied)
        dec = net.decomposition(net.train(steps))
        P = [db[2] for db in dec["db"]]
        diag = sum(_ms(p) for p in P)
        rows.append({"sL": _ms(dec["sL"]), "s_avg": np.mean([_ms(s) for s in dec["s"]]), "xL": _ms(dec["xL"]),
                     "s_max": max(_ms(s) for s in dec["s"]), "x_max": max(_ms(x) for x in dec["x"]),
                     "db0": np.mean([_ms(db[0]) for db in dec["db"]]), "db1": np.mean([_ms(db[1]) for db in dec["db"]]),
                     "db2": np.mean([_ms(p) for p in P]), "cross": (_ms(sum(P)) - diag) / diag})
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def _slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_trained_stack_has_the_engine_exponents(alpha):
    """The engine's exponents (`PreNorm.vals` / `valsHalf`) for the trained stack: the stream's change (average over the
    blocks and final), the base-point stream and the blocks' prop changes are O(1) in width and in depth; the blocks' own
    (shared, local) changes are O(1) at alpha = 1 and O(L^-1) in mean square at alpha = 1/2."""
    widths, depths = (32, 64, 128), (2, 4, 8, 16)
    by_w = [_measure(n, 4, alpha) for n in widths]
    by_d = [_measure(64, L, alpha) for L in depths]
    for key in ("sL", "s_avg", "xL", "db2", "s_max", "x_max"):
        assert abs(_slope(widths, [r[key] for r in by_w])) < 0.5, (key, by_w)
        assert abs(_slope(depths, [r[key] for r in by_d])) < 0.5, (key, by_d)
    own_depth = -1.0 if alpha == "1/2" else 0.0
    for key in ("db0", "db1"):
        assert abs(_slope(widths, [r[key] for r in by_w])) < 0.5, (key, by_w)
        assert abs(_slope(depths, [r[key] for r in by_d]) - own_depth) < 0.4, (key, by_d)


def test_propagated_change_cross_terms():
    """The alpha = 1/2 hypothesis of `prenorm_adam_trained_alpha_half`: the aggregate cross terms of the blocks'
    propagated changes over their diagonal, (ms(Σ P_l) - Σ ms P_l) / Σ ms P_l, is small for independently initialised
    blocks and of order L - 1 (the coherent reading) for tied blocks."""
    L = 8
    for alpha in ("1", "1/2"):
        indep = _measure(64, L, alpha)["cross"]
        tied = _measure(64, L, alpha, tied=True)["cross"]
        assert abs(indep) < 0.25 * (L - 1), (alpha, indep)
        assert tied > 0.5 * (L - 1), (alpha, tied)
        assert tied > 4 * abs(indep), (alpha, indep, tied)
