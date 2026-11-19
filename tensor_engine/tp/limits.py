"""Each transform's update in the infinite-width limit (`calculus.Transform.limit_rule` returns its rule).

A `LimitRule` says how a parameter trained by one transform changes in `program.LimitModel`: a grown matrix (both
sides grow: `program.GrownMatrix`, updated through its gradient factors) or an explicitly stored one (at most one
growing side: a series of arrays). Momentum enters as the transform's own filter on the gradient sequence
(`Transform.momentum_filter`, a `linear_filter.Filter`), applied to the stored gradient history. Validation tooling:
only the transforms with a rule here (SGD, Adam, Muon) can be run in the limit.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import torch

from ..errors import KernelRefused
from .series import Families, Floor, Scalar, Series, highest, merged, par_merge, sum_origin
from .updates import AdamPairs, AdamRunning, FiniteRank, leading_common, muon_core, step_order

ROUNDING = 1e-12        # a sum within this share of its terms' sizes is a cancellation to float64 rounding


def _filtered(history: list[Series], filt) -> Series:
    """sum_k h_k g_{t-k} over a parameter's gradient history (oldest first)."""
    out = Series()
    t = len(history)
    for s, g in enumerate(history, start=1):
        out = out + g.scale(filt(t - s))
    return out.prune()


def _stored_eps(h) -> Scalar | None:
    """The damping in effective units (the transform sees the stored gradient mult * G)."""
    return None if h.eps is None else Scalar(h.eps.coef / h.mult.coef, h.eps.exp - h.mult.exp)


class LimitRule:
    """A transform's update in the limit. Grown matrices: ``grown_state`` (an extra update term to attach at
    creation, or None), ``grown_step`` (the finite-rank terms update t adds), ``grown_rms`` (the change's RMS at
    update t). Explicit parameters: ``new_state`` and ``explicit_step`` (the change of update t). ``odd``: the update
    is an odd map of the gradient history (negating every gradient negates it)."""
    odd = False

    def grown_state(self, m):
        return None

    def grown_step(self, m, t: int) -> list:
        raise NotImplementedError

    def grown_rms(self, m, t: int):
        """(exponent, RMS coefficient) of the sum of the finite-rank terms update t added."""
        terms = [(u, u.entry_rms()) for u in m.step_updates[t - 1]]
        terms = [(u, rms) for u, rms in terms if rms is not None]
        if not terms:
            return None
        top = max(rms[0] for _, rms in terms)
        us = [u for u, rms in terms if rms[0] == top]
        d = torch.cat([u.d.terms[u.d.lead].coef for u in us], 1)
        x = torch.cat([u.x.terms[u.x.lead].coef for u in us], 1)
        k = torch.block_diag(*[u.k for u in us])
        a, b = d.T @ d / d.shape[0], x.T @ x / x.shape[0]
        return top, torch.trace(k.T @ a @ k @ b).clamp_min(0).item() ** 0.5

    def new_state(self) -> dict:
        return {"grads": []}

    def explicit_step(self, model, key: str, node, g: Series, t: int, h, state: dict) -> Series:
        raise NotImplementedError

    def kernel_gain(self, gradient, h) -> tuple:
        """(coefficient, exponent) of the first step's a at init from its `kernel.Gradient` (`tp.kernel`; its expectations `tp.law`'s), ``h`` its
        `Hyper`; exponent None: exactly zero. Linear in the held-out rows' gradient (`kernel.Gradient.at`)."""
        raise KernelRefused(f"{type(self).__name__}: no exact first-order gain")

    def kernel_scale(self, gradient, h) -> tuple | None:
        """(coefficient, exponent) of the step's scalar factor where a is it times the held-out and step gradients'
        inner product (`_bilinear`: the step is linear in the gradient), else None."""
        return None

    def kernel_atoms(self, gradient, h, fluctuation: Fraction | None) -> str | None:
        """How its first step reads a leading gradient entry that the rows cancel exactly (an atom, `tp.atoms`) while
        the logits fluctuate at r^``fluctuation`` (None: they do not): "sign" where it reads that fluctuation's sign (an
        O(1) change the limit drops), "between" where its damping may or may not dominate the remainder at a given
        width, None where it reads 0 as the limit does at every width."""
        return None

    def kernel_bound(self, gradient, h) -> tuple:
        """(coefficient, exponent) of a bound on |a| over every sign pattern of its step (`kernel_gain` with |psi| <=
        1); refused where none is derived."""
        raise KernelRefused(f"{type(self).__name__}: no bound on its gain over the step's sign patterns")

    def kernel_zeros(self, gradient, h) -> np.ndarray | None:
        """Per gradient entry, whether its leading coefficient is zero within its error on step rows that are not all
        zero (None: the law does not say)."""
        return None

    def undamped_sign(self, h, order: Fraction | None) -> bool:
        """Whether its first step on a gradient of leading exponent ``order`` (None: exactly zero, its order unknown)
        may read, on an entry the rows cancel, the sign of a lower order rather than the limit's 0
        (`program.LimitModel._sign_check`)."""
        return False


def _bilinear(gradient, scale: float, exp: Fraction) -> tuple:
    """scale r^exp times the sum over held-out x step row pairs of the product of the factors' grams: a step linear in
    the gradient (the held-out and step gradients' inner product, factor by factor)."""
    product = None
    for k in range(len(gradient.factors)):
        g, e = gradient.gram(k)
        if e is None:
            return None, None
        product, exp = (g if product is None else product * g), exp + e
    if product is None:
        return None, None
    return gradient.pairs(product) * scale, exp


class Linear(LimitRule):
    """SGD with its momentum filter: a finite-rank sum of the past gradients' outer products."""
    odd = True      # linear

    def grown_step(self, m, t):
        h, added = m.hyper, []
        filt = h.transform.momentum_filter(h.betas)
        for s, pairs in enumerate(m.history, start=1):
            c = -h.lr.coef * h.mult.coef ** 2 * filt(t - s)
            for d, x in pairs:
                if d.is_zero or x.is_zero:      # an undetermined one's refusal reaches the weight (`GrownMatrix.step`)
                    continue
                k = torch.eye(d.terms[d.lead].coef.shape[1], dtype=d.terms[d.lead].coef.dtype) * c
                added.append(FiniteRank(d, x, k, h.lr.exp + 2 * h.mult.exp, m.base_in, m.base_out, m.resolution, m.key,
                                        m.along, m.grow_in, m.grow_out))
        return added

    def explicit_step(self, model, key, node, g, t, h, state):
        state["grads"].append(g)
        u = _filtered(state["grads"], h.transform.momentum_filter(h.betas))
        return u.scale(-h.lr.coef * h.mult.coef ** 2, h.lr.exp + 2 * h.mult.exp)

    def kernel_scale(self, gradient, h):
        """lr mult^2 h_0 (the momentum filter's first tap)."""
        return h.lr.coef * h.mult.coef ** 2 * h.transform.momentum_filter(h.betas)(0), h.lr.exp + 2 * h.mult.exp

    def kernel_gain(self, gradient, h):
        return _bilinear(gradient, *self.kernel_scale(gradient, h))


class Orthogonal(LimitRule):
    """Muon: its filtered gradient, then its orthogonaliser (the Newton-Schulz quintic or the exact polar factor),
    which stays in the span of the factors."""
    odd = True      # the polar factor and the quintic are odd in G (G G^T even)

    def grown_step(self, m, t):
        h = m.hyper
        filt = h.transform.momentum_filter(h.betas)
        m.leads.extend(leading_common(p) for p in m.history[len(m.leads):])     # a past step's factors are fixed
        live = [(s, f) for s, f in enumerate(m.leads, start=1) if f is not None]
        if not live:
            return []
        top = max(f[2] + f[3] for _, f in live)
        live = [(s, f) for s, f in live if f[2] + f[3] == top]
        ds = torch.cat([f[0] for _, f in live], 1)
        xs = torch.cat([f[1] for _, f in live], 1)
        coefs = torch.cat([torch.full((f[0].shape[1],), filt(t - s), dtype=ds.dtype) for s, f in live])
        e_d, e_x = live[0][1][2], live[0][1][3]
        pd, px = live[0][1][4], live[0][1][5]
        dd = Families().union(*(f[6] for _, f in live))
        dx = Families().union(*(f[7] for _, f in live))
        origin = sum_origin(*(f[8] for _, f in live))
        # the gradients' unknown parts, at their orders relative to the products' (`updates.step_order`), on D
        floor = merged(*(Floor(step_order(f[9], top, e_d), par_merge(pd, f[9].parity)) for _, f in live if f[9]))
        if m.members > 1:        # a stack whose members grow in number: each member's matrix is orthogonalised on its own
            return self.per_member(m, h, ds, xs, coefs, e_d, e_x, pd, px, dd, dx, origin, floor)
        cores = muon_core(ds, xs, e_d, e_x, coefs, m.base_in, m.base_out, m.grow_in, m.grow_out, _stored_eps(h),
                          h.transform.orthogonaliser)
        return [FiniteRank(Series.of(ds, e_d, pd, origin, dependencies=dd).floored(floor),
                           Series.of(xs, e_x, px, dependencies=dx),
                           -h.lr.coef * h.mult.coef * k,
                           h.lr.exp + h.mult.exp + shift,
                           m.base_in, m.base_out, m.resolution, m.key, m.along, m.grow_in, m.grow_out)
                for shift, k in cores]

    @staticmethod
    def per_member(m, h, ds, xs, coefs, e_d, e_x, pd, px, dd, dx, origin, floor):
        """Per-member Muon on a stack of ``m.members`` matrices (a growing group, every member reading the same input) with
        a fixed number of rows each and a growing input: member i's gradient is D_i diag(coefs) X^T, so its quintic acts on
        the core through the Gram matrices A_i = D_i^T D_i (a plain sum over its fixed rows) and B = X^T X (a moment over
        the input), and its update is D_i K_i X^T. The members' D_i K_i are stacked into one factor, the core the identity."""
        rows = ds.shape[0] // m.members
        eps = _stored_eps(h)
        blocks = []
        for block in ds.reshape(m.members, rows, -1):
            blocks.append((block, muon_core(block, xs, e_d, e_x, coefs, m.base_in, 1.0, m.grow_in, 0, eps,
                                            h.transform.orthogonaliser)))
        updates = []
        for index, (shift, _) in enumerate(blocks[0][1]):      # every member has the same exponents
            d_new = torch.cat([block @ cores[index][1] for block, cores in blocks], 0)
            eye = torch.eye(d_new.shape[1], dtype=d_new.dtype) * (-h.lr.coef * h.mult.coef)
            updates.append(FiniteRank(Series.of(d_new, e_d, pd, origin, dependencies=dd).floored(floor),
                                      Series.of(xs, e_x, px, dependencies=dx), eye,
                                      h.lr.exp + h.mult.exp + shift,
                                      m.base_in, m.base_out, m.resolution, m.key, m.along, m.grow_in, m.grow_out))
        return updates

    def explicit_step(self, model, key, node, g, t, h, state):
        """On a weight with at most one growing side: the orthogonaliser through the Gram matrix of the fixed side (a
        moment over the growing side)."""
        state["grads"].append(g)
        u = _filtered(state["grads"], h.transform.momentum_filter(h.betas))
        if u.is_zero:       # an undetermined u: a normalised step, at most O(lr mult), unknown
            return Series(floor=None if u.floor is None else Floor(h.lr.exp + h.mult.exp, u.floor.parity))
        e = u.lead      # (u's lower represented orders: the leading-order approximation, `updates` module docstring)
        term = u.terms[e]
        p = model.graph.params[key.rsplit("__", 1)[0]]
        rows = math.prod(model.layout.vsize(d) for d in p.out_dims)
        members = math.prod(model.layout.vsize(d) for d in p.group_dims)      # each member of a stack on its own
        eps = _stored_eps(h)

        def member(mat):
            if any(model.layout.grows(d) for d in p.out_dims):
                _, base_out, _ = model.layout.space(p.out_dims)
                eye = torch.eye(mat.shape[1], dtype=mat.dtype)
                cores = muon_core(mat, eye, e, Fraction(0), torch.ones(mat.shape[1], dtype=mat.dtype),
                                  1.0, base_out, 0, 1, eps, h.transform.orthogonaliser)
                return [(shift, mat @ k) for shift, k in cores]
            if any(model.layout.grows(d) for d in p.in_dims):
                _, base_in, _ = model.layout.space(p.in_dims)
                eye = torch.eye(mat.shape[0], dtype=mat.dtype)
                cores = muon_core(eye, mat.T, Fraction(0), e,
                                  torch.ones(mat.shape[0], dtype=mat.dtype), base_in, 1.0, 1, 0, eps,
                                  h.transform.orthogonaliser)
                return [(shift, k @ mat) for shift, k in cores]
            return [(-e, h.transform.orthogonaliser(mat, eps=0.0 if eps is None else eps.coef))]

        done = [member(mat) for mat in term.coef.reshape(members, rows, -1)]
        out = Series()
        for index, (shift, _) in enumerate(done[0]):      # every member has the same exponents
            orth = torch.stack([cores[index][1] for cores in done])
            out.add_term(h.lr.exp + h.mult.exp + e + shift,
                         orth.reshape(term.coef.shape) * (-h.lr.coef * h.mult.coef), term.parity, term.origin,
                         dependencies=term.dependencies)
        top = h.lr.exp + h.mult.exp + e + max(shift for shift, _ in done[0])
        floor = None if u.floor is None else Floor(step_order(u.floor, e, top), par_merge(term.parity, u.floor.parity))
        return out.floored(floor).prune()

    def kernel_gain(self, gradient, h):
        raise KernelRefused("an orthogonalised first step is not entrywise: its gain reads the gradient's whole "
                            "spectrum, not derived by the kernel")


class AdamEntrywise(LimitRule):
    """Adam: Delta W_ij a function of the gradient history at (i, j) (`updates.AdamPairs`), its EMAs, bias
    correction and damping as executed (`updates.AdamRunning`)."""
    odd = True      # m / (sqrt(v) + eps): m linear, v even

    def grown_state(self, m):
        return AdamPairs(m.c_in, m.c_out, m.base_in, m.base_out, m.hyper, m.sample, m.gen, resolution=m.resolution,
                         name=m.key, along=m.along, grow_in=m.grow_in, grow_out=m.grow_out, leading=m.leading)

    def grown_step(self, m, t):
        m.own.add_step(leading_common(m.history[-1]))
        return []

    def grown_rms(self, m, t):
        return m.own.step_rms()

    def new_state(self):
        return {"adam": None, "par": None, "dependencies": Families(), "origin": None, "top": None, "unknown": None}

    def explicit_step(self, model, key, node, g, t, h, state):
        """The gradients' unknown parts (``unknown``) give the steps a floor (`updates.step_order`)."""
        lead = g.lead
        if state["adam"] is None:
            state["adam"] = AdamRunning(h.betas, _stored_eps(h))
        state["unknown"] = merged(state["unknown"], g.floor)
        if lead is not None:
            term = g.terms[lead]
            if state["top"] is None or lead > state["top"]:
                state["top"] = lead
                state["par"] = term.parity
                state["dependencies"] = term.dependencies
                state["origin"] = term.origin
            elif lead == state["top"]:
                state["par"] = par_merge(state["par"], term.parity)
                state["dependencies"] |= term.dependencies
                state["origin"] = sum_origin(state["origin"], term.origin)
        steps = state["adam"].push(None if lead is None else g.terms[lead].coef, lead)
        out = Series()
        for shift, psi in (steps or {}).items():
            out.add_term(h.lr.exp + h.mult.exp + shift, psi * (-h.lr.coef * h.mult.coef), state["par"] or {},
                         state["origin"], dependencies=state["dependencies"])
        unknown, adam = state["unknown"], state["adam"]
        if unknown is None:
            return out.prune()
        scale = highest(adam.top, None if adam.eps is None else adam.eps.exp)
        parity = unknown.parity if state["par"] is None else par_merge(unknown.parity, state["par"])
        return out.floored(Floor(step_order(unknown, scale, h.lr.exp + h.mult.exp), parity)).prune()

    def undamped_sign(self, h, order):
        """Its damping at or below the gradient's order (`updates.AdamRunning`): a cancelled entry's lower orders reach
        it at some width; on a gradient exactly zero only without damping at all."""
        eps = _stored_eps(h)
        return eps is None or order is not None and eps.exp <= order

    def kernel_gain(self, gradient, h):
        """The first step psi(G) = G / (|G| + eps) entrywise, eps the effective damping at its order (`_stored_eps`;
        `cross_arch_conversion.md` §2): eps above the gradient's order, an SGD step of lr / eps; else, with one factor a
        centred Gaussian independent of the rest, E[X psi(Y) | rest] = C E psi'(sqrt(V) Z): closed with the rest
        deterministic (`_closed`), its sign part from `expectation.sign_gain` with the rest Gaussian (`_sign`); else
        refused (a non-Gaussian law of the rows' dimension)."""
        k = len(gradient.factors)
        if not k:
            return None, None
        linear = self.kernel_scale(gradient, h)
        if linear is not None:
            return _bilinear(gradient, *linear)
        order, _, damp = _regime(gradient, h)
        kinds = [gradient.kind(i) for i in range(k)]
        if kinds.count("gaussian") == 1 and kinds.count("constant") == k - 1:
            value, particles = _closed(gradient, kinds.index("gaussian"), damp)
        elif kinds == ["gaussian", "gaussian"]:
            value, particles = _sign(gradient, damp)
        elif kinds.count("constant") == k:
            value, particles = _explicit(gradient, damp)
        else:
            raise KernelRefused(f"Adam's first step on gradient factors {kinds} (None: neither Gaussian nor "
                                "deterministic): E[X psi(Y)] is over a non-Gaussian law of dimension "
                                f"{gradient.dimension}")
        return value * (h.lr.coef * h.mult.coef), h.lr.exp + h.mult.exp + order + particles

    def kernel_scale(self, gradient, h):
        """eps above the gradient's order: an SGD step of lr / eps."""
        order, eps, _ = _regime(gradient, h)
        if eps is None or eps.exp <= order:
            return None
        return h.lr.coef * h.mult.coef / eps.coef, h.lr.exp + h.mult.exp - eps.exp

    def kernel_atoms(self, gradient, h, fluctuation):
        """Sign where eps sits below the gradient's order plus the logits' fluctuation's (P80 T11.1); from that order to
        the gradient's, "between": the step on an atom is the remainder's sign below eps's crossover width and damped to
        the limit's 0 above it, a width the coefficients set (the executed eps puts it near 1e24 for the derived rule).
        There `tp.kernel` reports the corrected (sign) value, and the bound it adds to the error
        (`ATOM_READING_BOUND`, covering both readings) is what makes that sound. Above the gradient's order the step is
        linear (`kernel_scale`): None."""
        order, eps, _ = _regime(gradient, h)
        if fluctuation is None or eps is not None and eps.exp > order:
            return None
        return "sign" if eps is None or eps.exp < order + fluctuation else "between"

    def kernel_bound(self, gradient, h):
        """|a| <= sum over entries of E|X_H| times lr mult (|psi| <= 1): with one Gaussian factor given the rest
        E|X_H| = sqrt(2 / pi) sqrt(q_H^T Pi q_H); with every factor deterministic |X_H|; with two Gaussian factors on
        independent particles at most sqrt(2 / pi)^2 times the product of their held-out standard deviations' sums."""
        from .law import Num
        k = len(gradient.factors)
        order = sum(gradient.exp(i) for i in range(k))
        kinds = [gradient.kind(i) for i in range(k)]
        mu = math.sqrt(2 / math.pi)
        if kinds.count("gaussian") == 1 and kinds.count("constant") == k - 1:
            g = kinds.index("gaussian")
            pi, base = gradient.cov(g)
            q, b, particles = _deterministic(gradient, skip=g)
            held = np.ones((len(gradient.held), 1)) if q is None else np.abs(q.v)
            held = held * gradient.held[:, None]
            value = mu * np.sqrt(np.clip(np.diagonal(held.T @ (np.abs(pi.v) + pi.e) @ held), 0, None)).sum()
            size, particles = base * b, particles + 1
        elif kinds and kinds.count("constant") == k:
            x, _, size, particles = _sums(gradient)
            value = float((np.abs(x.v) + x.e).sum())
        elif kinds == ["gaussian", "gaussian"]:
            (pi_p, base_p), (pi_q, base_q) = gradient.cov(0), gradient.cov(1)
            sd = [np.sqrt(np.abs(np.diagonal(p.v)) + np.diagonal(p.e))[gradient.held].sum() for p in (pi_p, pi_q)]
            value, size, particles = mu ** 2 * sd[0] * sd[1], base_p * base_q, 2
        else:
            raise KernelRefused(f"Adam's first step on gradient factors {kinds}: no bound over its sign patterns")
        return Num.of(value * size * h.lr.coef * h.mult.coef), h.lr.exp + h.mult.exp + order + particles

    def kernel_zeros(self, gradient, h):
        """Y's variance V given the rest (one Gaussian factor) or Y itself (every factor deterministic) zero (to
        rounding, `_flushed`), on entries whose step rows' deterministic part is not all zero; two Gaussian factors
        never (V = 0 a.s. refuses a, `expectation.sign_gain`)."""
        kinds = [gradient.kind(i) for i in range(len(gradient.factors))]
        if kinds == ["gaussian", "gaussian"]:
            return np.zeros(1, bool)
        if kinds.count("gaussian") == 1 and kinds.count("constant") == len(kinds) - 1:
            g = kinds.index("gaussian")
            _, size, _, _ = _given_rest(gradient, g)
            q = _deterministic(gradient, skip=g)[0]
        elif kinds and kinds.count("constant") == len(kinds):
            size, q = _sums(gradient)[1].map(np.abs), _deterministic(gradient)[0]
        else:
            return None
        live = np.ones(size.v.shape, bool) if q is None else np.abs(q.v[gradient.step]).sum(0) > 0
        return (size.v == 0) & live

def _regime(gradient, h) -> tuple:
    """(the gradient's order, the effective eps, the damping at that order: 0 below it)."""
    order = sum(gradient.exp(i) for i in range(len(gradient.factors)))
    eps = _stored_eps(h)
    return order, eps, eps.coef if eps is not None and eps.exp == order else 0.0


def _deterministic(gradient, skip: int | None = None) -> tuple:
    """The deterministic factors' product per row and entry (rows x entries, their fixed entries' outer product), their
    particles' base sizes' product and count."""
    q, base, particles = None, 1.0, 0
    for i in range(len(gradient.factors)):
        if i == skip:
            continue
        v, b, p = gradient.entries(i)
        q = v if q is None else (q.map(lambda x: x[:, :, None]) * v.map(lambda x: x[:, None, :])).map(
            lambda x: x.reshape(len(x), -1))
        base, particles = base * b, particles + p
    return q, base, particles


def _psi_mean(v, damp: float):
    """E psi'(sqrt(V) Z) per entry with its error (the damped derivative's bracket, and V's to first order: its
    derivative in V is at most mean / V)."""
    from . import expectation
    from .law import TOL, Num
    live = v.v > 0
    safe = np.where(live, v.v, 1.0)
    if damp:
        mean, error = expectation.damped_derivative_mean(safe, damp, TOL)
    else:
        mean, error = math.sqrt(2 / math.pi) / np.sqrt(safe), np.zeros_like(safe)
    mean = np.where(live, mean, 0.0)
    return Num(mean, np.where(live, np.asarray(error) + mean / safe * v.e, 0.0))


def _given_rest(gradient, g: int) -> tuple:
    """One Gaussian factor (covariance Pi over rows), the rest deterministic (q per row and entry): per entry
    C = q_H^T Pi q_S and V = q_S^T Pi q_S (0 where its rows cancel to rounding, `_flushed`), the particles' sizes'
    product and count."""
    from .law import Num
    pi, base = gradient.cov(g)
    q, b, particles = _deterministic(gradient, skip=g)
    if q is None:
        q = Num.of(np.ones((len(gradient.held), 1)))
    held, step = q.map(lambda x: x * gradient.held[:, None]), q.map(lambda x: x * gradient.step[:, None])
    c = (held.T @ pi @ step).map(np.diagonal)
    v = (step.T @ pi @ step).map(np.diagonal)
    return c, _flushed(v, np.diagonal(np.abs(step.v).T @ np.abs(pi.v) @ np.abs(step.v))), base * b, particles + 1


def _flushed(x, scale: np.ndarray):
    """``x`` with the entries within float64 rounding (`ROUNDING`, relative) of a cancellation of terms of total size
    ``scale`` set to exactly 0: the rows cancel there or not, which `tp.atoms` decides. A quadratic form's cancelled
    value keeps its terms' rounding to first order (cross terms with the rounded zero), so the same relative cut."""
    from .law import Num
    return Num(np.where(np.abs(x.v) <= ROUNDING * scale, 0.0, x.v), x.e)


def _closed(gradient, g: int, damp: float) -> tuple:
    """`_given_rest`'s sum over entries of C E psi'(sqrt(V) Z) times the particles' sizes."""
    c, v, size, particles = _given_rest(gradient, g)
    return (c * _psi_mean(v, damp)).map(np.sum) * size, particles


def _sums(gradient) -> tuple:
    """Every factor deterministic: X and Y per entry (the held-out and step rows' sums), the particles' sizes'
    product and count."""
    q, base, particles = _deterministic(gradient)
    y = _flushed(q.map(lambda a: a[gradient.step].sum(0)), np.abs(q.v[gradient.step]).sum(0))
    return q.map(lambda a: a[gradient.held].sum(0)), y, base, particles


def _explicit(gradient, damp: float) -> tuple:
    """Every factor deterministic: sum over entries of X psi(Y)."""
    from .law import Num
    x, y, base, particles = _sums(gradient)
    psi = y.v / (np.abs(y.v) + damp) if damp else np.sign(y.v)
    if damp:
        slope = damp / (np.abs(y.v) + damp) ** 2
    else:       # sign: flat unless Y's error reaches 0
        slope = np.where(np.abs(y.v) > y.e, 0.0, np.where(y.e > 0, np.inf, 0.0))
    return Num(x.v * psi, x.e * np.abs(psi) + np.abs(x.v) * slope * y.e).map(np.sum) * base, particles


def _sign(gradient, damp: float) -> tuple:
    """Two Gaussian factors p, q on independent particles: given q, (X, Y) is Gaussian with C = q^T A q,
    V = q^T B q (A, B from p's covariance), so the sign part is sqrt(2 / pi) E[C V^(-1/2)] (`expectation.sign_gain`;
    B's and Pi_q's errors bound its eigenvalues' band, which decides the rank and enters its error with the
    eigenbasis's rotation; beyond that its inputs' errors are an estimate, not a bound: relative scalings at their
    largest relative entry error, by its homogeneity, degree 1 in A, -1/2 in B, 1/2 in Pi_q). Eps's part, at most
    sqrt(E X^2) (2 eps (2 pi)^(-1/2) E V^(-1/2))^(1/2) (exactly (psi - sign)^2 = eps^2 / (|y| + eps)^2, of integral 2 eps,
    against y's density at most (2 pi V)^(-1/2)), is a model term added to the error."""
    from . import expectation
    from .law import TOL, Num
    (pi_p, base_p), (pi_q, base_q) = gradient.cov(0), gradient.cov(1)
    h, s = np.diag(gradient.held.astype(float)), np.diag(gradient.step.astype(float))
    a_half = h @ pi_p.v @ s
    a, b = (a_half + a_half.T) / 2, Num.of(s) @ pi_p @ Num.of(s)
    b_err = b.e + 2 * len(s) * np.finfo(float).eps * np.abs(s) @ np.abs(pi_p.v) @ np.abs(s)    # its products' rounding
    try:
        value, error = expectation.sign_gain(a, b.v, pi_q.v, b_err, pi_q.e, TOL)
    except KernelRefused as e:
        raise KernelRefused(f"Adam's sign step on two Gaussian gradient factors: {e}") from None
    value *= math.sqrt(2 / math.pi)
    error = math.sqrt(2 / math.pi) * error + abs(value) * sum(
        degree * _relative(x) for degree, x in ((1.0, pi_p), (0.5, pi_p), (0.5, pi_q)))
    if damp:
        second = np.trace(h @ pi_p.v @ h @ pi_q.v)
        inverse, inverse_error = expectation.inverse_sqrt_mean(b.v, pi_q.v, b_err, pi_q.e, TOL)
        error += math.sqrt(max(second, 0.0) * 2 * damp * (inverse + inverse_error) / math.sqrt(2 * math.pi))
    return Num.of(value * base_p * base_q, error * base_p * base_q), 2


def _relative(x) -> float:
    """The largest relative error of a covariance's entries (0 where exact)."""
    scale = np.abs(x.v).max()
    return float(x.e.max() / scale) if scale > 0 else 0.0


LINEAR = Linear()
ORTHOGONAL = Orthogonal()
ADAM_ENTRYWISE = AdamEntrywise()
