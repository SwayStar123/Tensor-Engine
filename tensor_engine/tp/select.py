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

from .series import Series


def lexicographic_order(keys: list[torch.Tensor], allowed: torch.Tensor):
    """Rank the final axis by coefficient keys, preserving storage order on persistent ties."""
    keys = [torch.where(allowed, 0.0, -torch.inf), *keys]
    index = torch.arange(allowed.shape[-1], device=allowed.device).expand(allowed.shape)
    for key in reversed(keys):
        order = torch.argsort(key.gather(-1, index), dim=-1, descending=True, stable=True)
        index = index.gather(-1, order)
    return index


def lexicographic_max(keys: list[torch.Tensor], allowed: torch.Tensor):
    """First maximal coordinate under exact equality of the retained coefficients (a tie through every retained
    order takes the first index, as torch does), whether each key separated still-tied candidates, and the number of
    rows still tied after every key. Such a tie is exact only if the series dropped no order (`Series.prune` keeps no
    record): else a dropped order decides it and the forward value is right to the retained order, not the routing."""
    remaining, used = allowed, []
    for key in keys:
        maximum = key.masked_fill(~remaining, -torch.inf).max(-1, keepdim=True).values
        keep = remaining & (key == maximum)
        used.append(bool((remaining & ~keep).any()))
        remaining = keep
    return remaining.to(torch.int64).argmax(-1, keepdim=True), used, int((remaining.sum(-1) > 1).sum())


def topk_mask(value: Series, k: int, dim: int, shape: tuple, allowed: torch.Tensor | None = None):
    """(mask, ties): ``mask`` (bool, ``shape``) marks, along ``dim``, the k largest entries of the series in
    lexicographic order of its coefficient arrays (highest exponent first), among the ``allowed`` entries (default all);
    ``ties``: the number of rows whose k-th and (k+1)-th ranked allowed entries are equal in every kept order."""
    n = shape[dim]
    keys = [t.coef.expand(shape).movedim(dim, -1) for _, t in sorted(value.terms.items(), reverse=True)]
    if not keys:
        keys = [torch.zeros(shape, dtype=torch.float64).movedim(dim, -1)]
    ok = torch.ones(shape, dtype=torch.bool).movedim(dim, -1) if allowed is None else allowed.movedim(dim, -1)
    index = lexicographic_order(keys, ok)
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
