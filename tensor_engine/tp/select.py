"""Top-k selection in the limit (routing, selected keys).

A top-k is a discontinuous function of its scores, so a limit has to say what it selects. At width n a score is
``sum_e n^e Z_e`` and the selection ranks the sums; as n -> infinity the ranking is the *lexicographic* order of the
coefficient arrays, highest exponent first: the leading order decides, and entries that tie exactly there (a router's
scores at init are all act(0) to leading order, the logits' r^-1/2 fluctuation being what separates them) are ordered by
the next order kept in the series. This is exactly the limit of the executed selection for any series that carries
every order that matters. Two approximations remain, stated where they bite:
* orders more than `series.WINDOW` below the leading one are not kept, so an entry pair tied through every kept order is
  broken by position (the executor's ``topk`` breaks ties by an unspecified order): `topk_mask` counts the rows where
  the k-th and (k+1)-th entries tie in every kept order, and the model reports them (`LimitModel.issue`);
* the selection is held fixed within a forward pass and has no gradient (the executor detaches it), so a step's change
  of the selection is whatever re-ranking the next forward pass finds.
"""
from __future__ import annotations

import torch

from .series import Series, Term


def topk_mask(value: Series, k: int, dim: int, shape: tuple, allowed: torch.Tensor | None = None):
    """(mask, ties): ``mask`` (bool, ``shape``) marks, along ``dim``, the k largest entries of the series in
    lexicographic order of its coefficient arrays (highest exponent first), among the ``allowed`` entries (default all);
    ``ties``: the number of rows whose k-th and (k+1)-th ranked allowed entries are equal in every kept order."""
    n = shape[dim]
    keys = [t.coef.expand(shape).movedim(dim, -1) for _, t in sorted(value.terms.items(), reverse=True)]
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
    ties = 0
    if 0 < k < n:
        last, nxt = index[..., k - 1:k], index[..., k:k + 1]
        same = torch.ones(last.shape, dtype=torch.bool)
        for key in keys:
            same &= key.gather(-1, last) == key.gather(-1, nxt)
        ties = int((same & ok.gather(-1, last) & ok.gather(-1, nxt)).sum())
    return chosen.movedim(-1, dim), ties


def topk_reach(model, axes, init: Series, value: Series, k: int, dim: int, shape: tuple,
               allowed: torch.Tensor | None = None) -> float:
    """How far the step takes the init selection (`topk_mask` of ``init``) toward changing: the largest
    `LimitModel.crossing_reach` of the margins s_i - s_j, i selected at init and j not (both ``allowed``), averaged
    only along growing dims other than ``dim``; one i at a time (its rounding scale: every pair's largest margin)."""
    keep = topk_mask(init, k, dim, shape, allowed)[0].movedim(dim, -1)
    ok = torch.ones_like(keep) if allowed is None else allowed.movedim(dim, -1)
    before, after = ({e: t.coef.expand(shape).movedim(dim, -1) for e, t in s.terms.items()} for s in (init, value))
    scale = max(((c.amax(-1) - c.amin(-1)).double().max().item() for c in before.values()), default=0.0)

    def margins(coefs: dict, i: int) -> Series:
        out = Series()
        for e, c in coefs.items():
            out.terms[e] = Term(c[..., i:i + 1] - c, {})
        return out
    rest = tuple(a for i, a in enumerate(axes) if i != dim % len(shape))
    reach = 0.0
    for i in range(keep.shape[-1]):
        pairs = (keep & ok)[..., i:i + 1] & (~keep & ok)
        if pairs.any():
            found = model.crossing_reach(rest + ("j",), pairs.shape, margins(before, i), margins(after, i), scale=scale)
            reach = max(reach, found[pairs].max().item())
    return reach
