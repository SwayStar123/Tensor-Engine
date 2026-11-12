"""Top-k selection in the limit (routing, selected keys).

A top-k is a discontinuous function of its scores, so a limit has to say what it selects. At width n a score is
``sum_e n^e Z_e`` and the selection ranks the sums; as n -> infinity the ranking is the *lexicographic* order of the
coefficient arrays, highest exponent first: the leading order decides, and entries that tie exactly there (a router's
scores at init are all act(0) to leading order, the logits' r^-1/2 fluctuation being what separates them) are ordered by
the next order kept in the series. This is the limit of the executed selection for any series that carries every order
that matters, each exactly. Three approximations remain, stated where they bite:
* an order whose coefficient samples a law-of-large-numbers sum parity cannot prove zero carries Monte Carlo noise
  (falling like V^-1/2) that can outrank the next order: given the sums' standard errors (`tape.Node.noise`),
  `topk_mask` counts the rows where some selected and some excluded entry are not told apart from that noise
  (`nulltest.threshold`), and the model reports them, or reports that the noise is not tracked (`selector_noise`);
* orders more than `series.WINDOW` below the leading one are not kept, so an entry pair tied through every kept order is
  broken by position (the executor's ``topk`` breaks ties by an unspecified order): `topk_mask` counts the rows where
  the k-th and (k+1)-th entries tie in every kept order, and the model reports them (`LimitModel.issue`);
* the selection is held fixed within a forward pass and has no gradient (the executor detaches it), so a step's change
  of the selection is whatever re-ranking the next forward pass finds.
"""
from __future__ import annotations

import torch

from .nulltest import ALPHA, threshold
from .series import ROUNDING, Series
from .tape import Unknown

NOISY_GAP = "the selection's deciding gap is within the Monte Carlo noise of the sums it rests on"     # `topk_mask`
UNTRACKED = "selection noise not tracked through"       # its selector's noise is `tape.Unknown`


def selector_noise(node, issue, name: str) -> Series | None:
    """A selector's noise for `topk_mask`, or None (untested) where it is not tracked, recorded by ``issue``."""
    noise = node.noise()
    if isinstance(noise, Unknown):
        issue(f"{name}: {UNTRACKED} {noise.where}")
        return None
    return noise


def topk_mask(value: Series, k: int, dim: int, shape: tuple, allowed: torch.Tensor | None = None,
              noise: Series | None = None):
    """(mask, ties, unresolved): ``mask`` (bool, ``shape``) marks, along ``dim``, the k largest entries of the series in
    lexicographic order of its coefficient arrays (highest exponent first), among the ``allowed`` entries (default all);
    ``ties``: the number of rows whose k-th and (k+1)-th ranked allowed entries tie (to `ROUNDING` of the larger) in
    every kept order, or whose sort was decided by rounding (an order where they tie but differ exactly, above the
    first they differ in);
    ``unresolved``: of the others, the rows where some selected entry and some excluded one (any pair could cross, not
    only the boundary's) are not told apart by the noise (``noise``, per order; none: not tested): their gap at the first
    order they differ in is within z standard errors of zero, or either has noise at an order above it, where they tie
    (a noisy tie may break either way, and a smooth map's noise bounds only an entry's highest noisy order,
    `Tape._smooth_noise`); z is the threshold of the family of tested pairs. A gap's error is bounded by the sum of the
    two entries' (they may share draws: s and -s have twice s's)."""
    n = shape[dim]
    orders = sorted(value.terms.keys() | (noise.terms.keys() if noise is not None else set()), reverse=True)
    keys = [(value.terms[e].coef.expand(shape) if e in value.terms else torch.zeros(shape, dtype=torch.float64))
            .movedim(dim, -1) for e in orders]
    if not keys:
        keys = [torch.zeros(shape, dtype=torch.float64).movedim(dim, -1)]
    ok = torch.ones(shape, dtype=torch.bool).movedim(dim, -1) if allowed is None else allowed.movedim(dim, -1)
    keys.insert(0, torch.where(ok, 0.0, float("-inf")).to(keys[0].dtype))
    index = torch.arange(n).expand(keys[0].shape)
    for key in reversed(keys):                   # stable sorts from the least significant key up
        order = torch.argsort(key.gather(-1, index), dim=-1, descending=True, stable=True)
        index = index.gather(-1, order)
    k = min(k, n)
    chosen = torch.zeros_like(ok).scatter(-1, index[..., :k], True) & ok
    ties = unresolved = 0
    if 0 < k < n:
        _, first, decided = _compare(keys[1:], index[..., k - 1:k], index[..., k:k + 1])
        both = ok.gather(-1, index[..., k - 1:k]) & ok.gather(-1, index[..., k:k + 1])
        ties = int((~decided & both[..., None]).sum())
        if noise is not None and orders:
            selected, excluded = index[..., :k], index[..., k:]
            gaps, first, decided = _compare(keys[1:], selected, excluded)
            errors = []
            for e in orders:
                t = noise.terms.get(e)
                se = (torch.zeros(shape, dtype=gaps.dtype) if t is None else t.coef.expand(shape)).movedim(dim, -1)
                errors.append(se.gather(-1, selected)[..., :, None] + se.gather(-1, excluded)[..., None, :])
            errors = torch.stack(errors, -1)
            at = first.clamp(max=len(orders) - 1)[..., None]
            gap, error = (x.gather(-1, at).squeeze(-1) for x in (gaps, errors))
            above = (errors * (torch.arange(len(orders)) < first[..., None])).amax(-1) > 0
            tested = ok.gather(-1, selected)[..., :, None] & ok.gather(-1, excluded)[..., None, :] & decided
            z = threshold(max(int(tested.sum()), 1), ALPHA)
            unresolved = int((tested & ((gap.abs() <= z * error) | above)).flatten(-2).any(-1).sum())
    return chosen.movedim(-1, dim), ties, unresolved


def _compare(keys: list, a: torch.Tensor, b: torch.Tensor):
    """(gaps per order, first order the entries differ in (to `ROUNDING`; len(keys) if none), decided) of every pair of
    the entries at indices ``a`` (..., i) and ``b`` (..., j), shaped (..., i, j): decided where they differ in some kept
    order and no exact difference above it was rounding's."""
    pairs = [(key.gather(-1, a)[..., :, None], key.gather(-1, b)[..., None, :]) for key in keys]
    gaps = torch.stack([x - y for x, y in pairs], -1)
    differ = gaps.abs() > ROUNDING * torch.stack([torch.maximum(x.abs(), y.abs()) for x, y in pairs], -1)
    first = torch.where(differ.any(-1), differ.to(torch.int8).argmax(-1), len(keys))
    exact = gaps != 0
    rounded = exact.any(-1) & (exact.to(torch.int8).argmax(-1) < first)
    return gaps, first, differ.any(-1) & ~rounded
