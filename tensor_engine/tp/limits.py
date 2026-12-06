"""Each transform's update in the infinite-width limit (`calculus.Transform.limit_rule` returns its rule).

A `LimitRule` says how a parameter trained by one transform changes in `program.LimitModel`: a grown matrix (both
sides grow: `program.GrownMatrix`, updated through its gradient factors) or an explicitly stored one (at most one
growing side: a series of arrays). Momentum enters as the transform's own filter on the gradient sequence
(`Transform.momentum_filter`, a `linear_filter.Filter`), applied to the stored gradient history. Validation tooling:
only the transforms with a rule here (SGD, Adam, Muon) can be run in the limit.
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction

import torch

from .series import Families, Floor, Scalar, Series, floor_of, merged, par_merge, par_mul, sum_origin
from .updates import AdamPairs, AdamRunning, FiniteRank, below_floor, leading_common, muon_core, response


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


def unread(u: Series, read=None) -> Floor | None:
    """What a step reading the orders ``read`` of ``u`` (None: every one) misses: its other orders, its unknown part."""
    return merged(u.floor, None if read is None else floor_of({e: t for e, t in u.terms.items() if e not in read}))


class LimitRule:
    """A transform's update in the limit. Grown matrices: ``grown_state`` (an extra update term to attach at
    creation, or None), ``grown_step`` (the finite-rank terms update t adds), ``grown_rms`` (the change's RMS at
    update t). Explicit parameters: ``new_state`` and ``explicit_step`` (the change of update t). Every step declares
    the part of its input it does not read (`unread`), which `floored` turns into the step's unknown part."""

    degree = 0      # homogeneity in its input: 0 for a normalised step (Adam's, Muon's), 1 for a linear one

    def floor(self, exp, *reads) -> Floor | None:
        """The step's unknown part, from ``reads``: per set of entries reading alike, (the input part they do not read
        (`unread`), the order of the input they read (a normalised step's: its denominator's), its parity (None: no
        order read)); the step is at r^(exp + degree * that order) (`updates.response`)."""
        floors = []
        for missed, scale, parity in reads:
            if missed is not None:
                # a linear map's response is independent of the orders it reads; a nonlinear one's depends on them
                both = missed.parity if parity is None or self.degree == 1 else par_merge(parity, missed.parity)
                floors.append(Floor(response(missed.order, scale, exp, self.degree), both))
        return merged(*floors)

    def floored(self, step: Series, exp, *reads) -> Series:
        return step.floored(self.floor(exp, *reads)).prune()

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


class Linear(LimitRule):
    """SGD with its momentum filter: a finite-rank sum of the past gradients' outer products, every order read."""

    degree = 1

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
        exp = h.lr.exp + 2 * h.mult.exp
        return self.floored(u.scale(-h.lr.coef * h.mult.coef ** 2, exp), exp, (unread(u), None, None))


class Orthogonal(LimitRule):
    """Muon: its filtered gradient, then its orthogonaliser (the Newton-Schulz quintic or the exact polar factor),
    which stays in the span of the factors."""

    def grown_step(self, m, t):
        h = m.hyper
        filt = h.transform.momentum_filter(h.betas)
        m.leads.extend(leading_common(p) for p in m.history[len(m.leads):])     # a past step's factors are fixed
        live = [(s, f) for s, f in enumerate(m.leads, start=1) if f is not None and filt(t - s) != 0]
        if not live:
            return []
        top = max(f[2] + f[3] for _, f in live)
        # it reads the top order alone: a past step of a lower order is unread, as are the read ones' lower orders
        missed = [Floor(f[2] + f[3], par_mul(f[4], f[5])) for _, f in live if f[2] + f[3] < top]
        missed += [merged(f[9], below_floor(f[10])) for _, f in live]
        live = [(s, f) for s, f in live if f[2] + f[3] == top]
        ds = torch.cat([f[0] for _, f in live], 1)
        xs = torch.cat([f[1] for _, f in live], 1)
        coefs = torch.cat([torch.full((f[0].shape[1],), filt(t - s), dtype=ds.dtype) for s, f in live])
        e_d, e_x = live[0][1][2], live[0][1][3]
        pd, px = live[0][1][4], live[0][1][5]
        dd = Families().union(*(f[6] for _, f in live))
        dx = Families().union(*(f[7] for _, f in live))
        origin = sum_origin(*(f[8] for _, f in live))
        floor = self.floor(e_d, (merged(*missed), top, pd))      # on D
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
            return self.floored(Series(), h.lr.exp + h.mult.exp, (unread(u), None, None))
        e = u.lead      # it reads u's lead alone (the leading-order approximation, `updates` module docstring)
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
        return self.floored(out, top, (unread(u, {e}), e, term.parity))


class AdamEntrywise(LimitRule):
    """Adam: Delta W_ij a function of the gradient history at (i, j) (`updates.AdamPairs`), its EMAs, bias
    correction and damping as executed (`updates.AdamRunning`)."""

    def grown_state(self, m):
        return AdamPairs(m.c_in, m.c_out, m.base_in, m.base_out, m.hyper, m.sample, m.gen, resolution=m.resolution,
                         name=m.key, along=m.along, grow_in=m.grow_in, grow_out=m.grow_out, floor=self.floor)

    def grown_step(self, m, t):
        m.own.add_step(leading_common(m.history[-1]))
        return []

    def grown_rms(self, m, t):
        return m.own.step_rms()

    def new_state(self):
        return {"adam": None, "dependencies": {}, "origin": {}}

    def explicit_step(self, model, key, node, g, t, h, state):
        """Each entry reads its own leading order, and the lower ones at first order (`updates.AdamRunning`, which lists
        what its entries' steps miss)."""
        if state["adam"] is None:
            state["adam"] = AdamRunning(h.betas, _stored_eps(h))
        adam, deps, origins = state["adam"], state["dependencies"], state["origin"]
        read = {e: term for e, term in g.terms.items() if g.floor is None or e > g.floor.order}
        for e, term in read.items():
            deps[e] = deps.get(e, Families()) | term.dependencies
            origins[e] = sum_origin(origins[e], term.origin) if e in origins else term.origin
        steps = adam.push({e: term.coef for e, term in read.items()}, unread(g, read),
                          {e: term.parity for e, term in read.items()})
        exp = h.lr.exp + h.mult.exp
        out = Series()
        for shift, psi in (steps or {}).items():
            sources = adam.sources[shift]
            read = {e for source in sources for e in source if e is not None}
            out.add_term(exp + shift, psi * (-h.lr.coef * h.mult.coef),
                         functools.reduce(par_merge, (adam.parity[e] for e in read)), adam.origin(shift, origins),
                         dependencies=Families().union(*(deps[e] for e in read)))
        return self.floored(out, exp, *adam.reads)


LINEAR = Linear()
ORTHOGONAL = Orthogonal()
ADAM_ENTRYWISE = AdamEntrywise()
