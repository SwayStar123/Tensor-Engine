"""Shared pieces of tests/test_claims_adam_{limit,relu,batch}.py: T executed muP Adam steps of an MLP with an n x n
hidden matrix, written as the program of the claims (`Programs.AdamMlp` / `Programs.AdamBatch`).

  * the Adam update of a gradient history (`adam_hist`, `Programs.AdamMlp.adS`), the outer events built from it
    (`uf`, `outer_avg`, `outer_avg_T`: exact averages over the n rows, or over the limit rows of the ideal program),
    the optimizer groups of the muP Adam rules (`groups`);
  * `SingleInputMlp(act)`: the network trained on the single input x0 = (1, 0), for act = tanh or relu: its row
    trajectory (`steps`), program (`prog`), executed program at width n (`run_exec`), forward pass (`net`), the
    shipped optimizer's run (`train`), and the two checks that compare them
    (`check_executed_program_is_the_shipped_run`, `check_engine_rules_are_this_network`);
  * `check_limit`: executed program moments against a Monte Carlo of the ideal program (tests/test_claims_norm_adam.py,
    tests/test_claims_attention_adam.py).
The batch network (tests/test_claims_adam_batch.py) has its own trajectory and program and reuses the first group.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import mlp

from .tp_helpers import _limit_m

D = torch.float64
ETA, EPS0, BETAS, T = 0.5, 0.3, (0.9, 0.99), 2


def adam_hist(hist, lib, eps=EPS0, betas=BETAS):
    """`Programs.AdamMlp.adS`: the shipped update after len(hist) steps from the gradient history."""
    b1, b2 = betas
    t = len(hist)
    m = sum((1 - b1) * b1 ** (t - 1 - r) * g for r, g in enumerate(hist))
    w = sum((1 - b2) * b2 ** (t - 1 - r) * g * g for r, g in enumerate(hist))
    sqrt = torch.sqrt if lib is torch else np.sqrt
    return (m / (1 - b1 ** t)) / (sqrt(w / (1 - b2 ** t)) + eps)


def rank_one_prods(a_hist, b_hist, lib, i0, i1):
    """The gradient history of the entries (rows i0:i1, all columns): a_r (x) b_r."""
    outer = torch.outer if lib is torch else np.outer
    return [outer(a[i0:i1], b) for a, b in zip(a_hist, b_hist)]


def uf(prods, lib):
    """Uf_t as a matrix over (outer row, summed row): sum_(s<t) adS((prods_r)_(r<=s))."""
    return sum(adam_hist(prods[:s + 1], lib) for s in range(len(prods)))


def outer_avg(a_hist, b_hist, x, lib, prods=rank_one_prods, block=1024):
    """y_i = (1/N) sum_j Uf(a_i (.) b_j) x_j, blockwise over i (forward use). ``prods(a_hist, b_hist, lib, i0, i1)``
    is the gradient history of the rows i0:i1 (default: rank one; the batch network passes its batch mean)."""
    if not a_hist:
        return 0.0 * x
    N = x.shape[0]
    parts = [uf(prods(a_hist, b_hist, lib, i0, i0 + block), lib) @ x / N for i0 in range(0, N, block)]
    return torch.cat(parts) if lib is torch else np.concatenate(parts)


def outer_avg_T(a_hist, b_hist, x, lib, prods=rank_one_prods, block=1024):
    """y_j = (1/N) sum_l Uf(a_l (.) b_j) x_l, blockwise over l (transposed use)."""
    if not a_hist:
        return 0.0 * x
    N = x.shape[0]
    acc = 0.0
    for l0 in range(0, N, block):
        acc = acc + uf(prods(a_hist, b_hist, lib, l0, l0 + block), lib).T @ x[l0:l0 + block]
    return acc / N


def groups(n):
    """The muP Adam rules in the network's gauge: (U, W, v) = (lr eta, eps eps0/n), (eta/sqrt(n), eps0/(n sqrt(n))),
    (eta, eps0/n)."""
    return [{"lr": ETA, "eps": EPS0 / n}, {"lr": ETA / math.sqrt(n), "eps": EPS0 / (n * math.sqrt(n))},
            {"lr": ETA, "eps": EPS0 / n}]


def run_program(prog, n, gen, shared=(0,)):
    """The executed program at width n: the G-vars of the uses of the ``shared`` matrices by `torch_ops.linear` (factor
    1/sqrt(n), transposed uses) and those of the other instructions (own matrix, input 1: row sums / sqrt(n) of an
    iid N(0, 1) matrix, i.e. iid N(0, 1)) sampled directly, moments = row averages; returns (G-vars, moments, the
    shared matrices)."""
    mat, tr, sig, inputs, moments = prog
    Ws, g, m = {a: torch.randn(n, n, generator=gen, dtype=D) for a in shared}, [], []
    for k in range(len(mat)):
        val = moments(g, m, k, torch)
        m.append(0.0 if val is None else float(val.mean()))
        if mat[k] in Ws:
            g.append(torch_ops.linear(inputs(g, m, k, n, torch), Ws[mat[k]], 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.randn(n, generator=gen, dtype=D))
    return g, m, [Ws[a] for a in shared]


def mc_limit(make_prog, idx, keys, seeds, samples):
    """The ideal program's limit moments of `keys` (moment index `idx(key)`) by Monte Carlo (`_limit_m`, outer
    functions as averages over the limit samples), averaged over independent seeds; returns (mean, s.e.)."""
    v = np.array([[m[idx(k)] for k in keys]
                  for m in (_limit_m(make_prog(), samples=samples, seed=s)[3] for s in range(seeds))])
    return v.mean(axis=0), v.std(axis=0, ddof=1) / math.sqrt(seeds)


def check_limit(make_prog, make_mutated, idx, keys, zero_keys, samples, seeds_lim, seeds_exec, shared=(0,)):
    """Executed moments at n = 128 and 2048 against the Monte Carlo limit: the RMS gap shrinks with the width, the
    n = 2048 means lie within z = 4 combined standard errors (both measured here) of the limit on the discriminating
    `keys`, and on `zero_keys` (limit exactly 0) both the executed means and the Monte Carlo are within that bound of 0.
    ``make_prog()`` builds a fresh program (its closures may cache per run), ``make_mutated()`` a wrong one whose limit
    the caller must reject. Returns (mean, limit, mutated limit, bound) on `keys`."""
    lim, se = mc_limit(make_prog, idx, keys + zero_keys, seeds_lim, samples)
    mut, _ = mc_limit(make_mutated, idx, keys, max(2, seeds_lim // 2), samples)
    vals = {n: np.array([[m[idx(k)] for k in keys + zero_keys]
                         for m in (run_program(make_prog(), n, torch.Generator().manual_seed(1000 * n + s),
                                               shared=shared)[1] for s in range(reps))])
            for n, reps in ((128, seeds_exec // 2), (2048, seeds_exec))}
    rms = {n: np.sqrt(((v - lim) ** 2).mean(axis=0)) for n, v in vals.items()}
    assert np.all(rms[2048] < rms[128]), rms                          # the gap shrinks with the width
    bound = 4 * np.sqrt(se ** 2 + vals[2048].var(axis=0, ddof=1) / len(vals[2048]))
    mean = vals[2048].mean(axis=0)
    k = len(keys)
    assert np.all(np.abs(lim[:k]) > 2 * bound[:k]), (lim, bound)     # the keys discriminate
    assert np.all(np.abs(mean[:k] - lim[:k]) < bound[:k]), (mean, lim, bound)
    assert np.all(np.abs(mean[k:]) < bound[k:]) and np.all(np.abs(lim[k:]) < bound[k:]), (mean, lim, bound)
    return mean[:k], lim[:k], mut, bound[:k]


def check_concentration(draw, widths, seeds, control):
    """Width concentration of the shipped runs. ``draw(n, seed)`` returns the statistics (outputs) of one run at width n,
    ``control(n, seed)`` one that does not concentrate (a single hidden coordinate). Null: the spread across seeds does
    not depend on the width (log-log slope 0). With s seeds the s.e. of one log std is 1/sqrt(2(s - 1)), so the slope
    over `widths` has s.e. ~ 0.09 at 3 widths a factor 4 apart and 16 seeds; the claim (spread ~ n^(-1/2)) is rejected
    above -0.25 (2.7 s.e. from both the null and -1/2). The control must stay above it."""
    def slopes(fn):
        stds = np.array([np.std([fn(n, s) for s in range(seeds)], axis=0, ddof=1) for n in widths])
        return stds, np.polyfit(np.log(widths), np.log(stds), 1)[0]
    stds, slope = slopes(draw)
    assert np.all(slope < -0.25), (stds, slope)
    stds_c, slope_c = slopes(control)
    assert np.all(slope_c > -0.25), (stds_c, slope_c)
    return stds


def f_instr(t):
    """The instruction of the forward use of W at step t."""
    return 2 + 3 * t


def o_instr(t):
    """The instruction of the output moment at step t."""
    return 3 + 3 * t


def b_instr(t):
    """The instruction of the transposed use of W at step t."""
    return 4 + 3 * t


class SingleInputMlp:
    """x -> <v, act(W act(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0)."""

    def __init__(self, act: str):
        assert act in ("tanh", "relu")
        self.act = act

    def fns(self, lib):
        """(act, act', dloss/df) on `lib` arrays (act'(0) = 0 for relu, torch's convention)."""
        if self.act == "tanh":
            act = torch.tanh if lib is torch else np.tanh
            dact = lambda v: 1 - act(v) ** 2
        else:
            act = torch.relu if lib is torch else (lambda v: np.maximum(v, 0.0))
            dact = lambda v: (v > 0) * 1.0
        return act, dact, (lambda f: -1.0 / (1.0 + math.exp(f)))

    def steps(self, g, m, lib, cache=None):
        """The row trajectory (`h1`, `x1`, `h2`, `vv`, `dd`, `d1`) as far as the available G-vars g and moments m allow,
        the outer events computed as averages over the given rows (the executed program on the n rows; the ideal
        program's limit on the limit samples). ``cache``: one dict per run (an outer event, once computed, depends
        only on earlier G-vars and moments, so a run may reuse it at later instructions)."""
        def cached(key, fn):
            if cache is None:
                return fn()
            if key not in cache:
                cache[key] = fn()
            return cache[key]

        act, dact, dl = self.fns(lib)
        K = len(g)
        st, gu, gv = [], [], []
        h1, vsum, t = g[0], 0.0, 0
        while True:
            s = {"h1": h1, "x1": act(h1)}
            st.append(s)
            if f_instr(t) >= K:
                return st
            s["yF"] = cached(("F", t), lambda: outer_avg([st[r]["dd"] for r in range(t)],
                                                         [st[r]["x1"] for r in range(t)], s["x1"], lib))
            s["h2"] = g[f_instr(t)] - ETA * s["yF"]
            s["v"] = g[1] - ETA * vsum
            if o_instr(t) >= len(m):
                return st
            f = m[o_instr(t)]
            s["dd"] = dl(f) * s["v"] * dact(s["h2"])
            gv.append(dl(f) * act(s["h2"]))
            vsum = vsum + adam_hist(gv, lib)
            if b_instr(t) >= K:
                return st
            s["yB"] = cached(("B", t), lambda: outer_avg_T([st[r]["dd"] for r in range(t)],
                                                           [st[r]["x1"] for r in range(t)], s["dd"], lib))
            s["d1"] = g[b_instr(t)] - ETA * s["yB"]
            gu.append(s["d1"] * dact(h1))
            h1 = h1 - ETA * adam_hist(gu, lib)
            t += 1

    def prog(self):
        """`aMat`, `aTr`, sigma = 1, the inputs phiRow (x1_t at fI t, delta h2_t at bI t, 1 otherwise) and moments
        psiRow (v_t act(h2_t) at oI t). One program per run: its closures share that run's cache of outer events."""
        K = 3 * T + 4
        cache: dict = {}                                   # the outer events of this run
        mat = tuple(0 if (k >= 2 and (k - 2) % 3 != 1) else k + 1 for k in range(K))
        tr = tuple(k >= 2 and (k - 2) % 3 == 2 for k in range(K))

        def inputs(g, m, k, n, lib):
            if k >= 2 and (k - 2) % 3 in (0, 2):
                s = self.steps(g, m, lib, cache)[(k - 2) // 3]
                return s["x1"] if (k - 2) % 3 == 0 else s["dd"]
            return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

        def moments(g, m, b, lib):
            if b >= 2 and (b - 2) % 3 == 1:
                s = self.steps(g, m, lib, cache)[(b - 2) // 3]
                return s["v"] * self.fns(lib)[0](s["h2"])
            return None
        return mat, tr, (1.0,) * K, inputs, moments

    def run_exec(self, n, gen):
        """The executed program at width n: G-vars by `torch_ops.linear` (factor 1/sqrt(n), transposed uses), moments =
        row averages; returns (G-vars, moments, W_0)."""
        mat, tr, sig, inputs, moments = self.prog()
        K = len(mat)
        w, g, m = {}, [], []
        for k in range(K):
            val = moments(g, m, k, torch)
            m.append(0.0 if val is None else float(val.mean()))
            if mat[k] not in w:
                w[mat[k]] = torch.randn(n, n, generator=gen, dtype=D)
            g.append(torch_ops.linear(inputs(g, m, k, n, torch), w[mat[k]], 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        return g, m, w[0]

    def net(self, U, W, v):
        act = torch.tanh if self.act == "tanh" else torch.relu
        n = v.shape[0]
        x0 = torch.tensor([1.0, 0.0], dtype=D)
        h1 = torch_ops.linear(x0, U, 1, 1)
        h2 = torch_ops.linear(act(h1), W, 1, 1, factor=1 / math.sqrt(n))
        f = torch_ops.linear(act(h2), v.reshape(1, n), 1, 1, factor=1 / n)[0]
        return h1, f

    def train(self, U, W, v, group_list):
        """T steps of the shipped optimizer; returns the outputs f_0..f_T, the first layers h1_0..h1_T and v_0..v_T."""
        params = [p.clone().requires_grad_(True) for p in (U, W, v)]
        opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for g, p in zip(group_list, params)])
        fs, h1s, vs = [], [], []
        for t in range(T + 1):
            h1, f = self.net(*params)
            fs.append(float(f.detach()))
            h1s.append(h1.detach().clone())
            vs.append(params[2].detach().clone())
            if t == T:
                break
            opt.zero_grad()
            torch.log1p(torch.exp(-f)).backward()
            opt.step()
        return fs, h1s, vs

    def check_executed_program_is_the_shipped_run(self):
        """The program's moments f_t, rows h1_t and v_t are the shipped optimizer's run."""
        n = 64
        gen = torch.Generator().manual_seed(3)
        g, m, W0 = self.run_exec(n, gen)
        U = torch.stack([g[0], torch.zeros(n, dtype=D)], dim=1)
        fs, h1s, vs = self.train(U, W0, g[1], groups(n))
        st = self.steps(g, m, torch)
        for t in range(T + 1):
            assert abs(fs[t] - m[o_instr(t)]) < 1e-11, (t, fs[t], m[o_instr(t)])
            assert torch.allclose(h1s[t], st[t]["h1"], rtol=1e-10, atol=1e-12)
            assert torch.allclose(vs[t], st[t]["v"], rtol=1e-10, atol=1e-12)
        assert abs(fs[T] - fs[0]) > 0.05                   # the run moves the output by Theta(1)

    def check_engine_rules_are_this_network(self):
        """The engine's muP Adam rules for mlp(depth=2) (W_in: lr Theta(1), eps ~ 1/n; W_h1: init n^-1/2, lr ~ 1/n,
        eps ~ 1/n; W_out: init 1/n, lr ~ 1/n, eps Theta(1)) rendered in their gauge run the same steps."""
        act = torch.tanh if self.act == "tanh" else torch.relu
        d = derive_for(mlp(depth=2, act=self.act, biases=False), ADAM)
        rules = parameterize(d, ADAM)
        val = lambda mono, n: mono.value({"width": float(n)})
        n = 128
        for name, init, lr, eps in (("W_in", 0, 0, -1), ("W_h1", -0.5, -1, -1), ("W_out", -1, -1, 0)):
            r = rules[name]
            assert math.isclose(val(r.init_std, n), n ** init) and math.isclose(val(r.lr, n), n ** lr)
            assert math.isclose(val(r.eps, n), n ** eps)
        gen = torch.Generator().manual_seed(5)
        U = torch.randn(n, 2, generator=gen, dtype=D)
        W = torch.randn(n, n, generator=gen, dtype=D)
        v = torch.randn(n, generator=gen, dtype=D)
        ref, _, _ = self.train(U, W, v, groups(n))
        # the engine's gauge: w_in = U, w_h = W/sqrt(n) (init n^-1/2), w_out = v/n (init 1/n), no multipliers
        params = [U.clone().requires_grad_(True), (W / math.sqrt(n)).requires_grad_(True),
                  (v / n).reshape(1, n).requires_grad_(True)]
        engine_groups = [{"optimizer": ADAM, "params": [params[i]], "lr": ETA * val(rules[name].lr, n),
                          "eps": EPS0 * val(rules[name].eps, n)}
                         for i, name in enumerate(("W_in", "W_h1", "W_out"))]
        opt = EngineOptimizer([dict(g, direction="adam", betas=BETAS) for g in engine_groups])
        x0 = torch.tensor([1.0, 0.0], dtype=D)
        for t in range(T + 1):
            f = torch_ops.linear(act(torch_ops.linear(act(torch_ops.linear(x0, params[0], 1, 1)),
                                                      params[1], 1, 1)), params[2], 1, 1)[0]
            assert abs(float(f.detach()) - ref[t]) < 1e-10, (t, float(f.detach()), ref[t])
            if t == T:
                break
            opt.zero_grad()
            torch.log1p(torch.exp(-f)).backward()
            opt.step()
