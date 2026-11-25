"""Post-stratification of a stream's first-step replicas (`tp.kappa` under `DataLaw.stream`): a held position's stratum
is its bigram's count among the step batch's (input, target) pairs and its input id's count among the step inputs,
binned as #466's text strata (`BIGRAMS`, `INPUTS`). Weights are exact under `STREAM_STRATA`'s model (binomial cells
summed over the stream's distinct bigrams); within each stratum the mean stays a replica average."""
from __future__ import annotations

import functools

import numpy as np
import torch
from scipy import stats

from ..assumptions import DataLaw, Stated

BIGRAMS = (0, 1, 2, 4, 8, 16)       # lower edges of the n_bg bins, the last open
INPUTS = (0, 1, 3, 9, 33, 129)      # lower edges of the n_in bins, the last open

STREAM_STRATA = Stated(
    "kappa stream strata",
    "`tp.kappa` under a token stream post-stratifies the held positions on (n_bg, n_in), their bigram's count among "
    "the step's (input, target) pairs and their input id's among the step inputs, with weights exact under a model: "
    "the step positions are i.i.d. draws of the stream's circular bigram law and the held position an independent "
    "one. It ignores that a window's positions are consecutive (its pairs share tokens, a document's are bursty), so "
    "the batches' own strata frequencies differ from the weights; the estimate is the model-weighted sum of the "
    "strata's sampled conditional means")


def collapsed(moved: float) -> Stated:
    """The estimate component of strata with weight but no sampled held position."""
    return Stated("kappa stream strata collapsed",
                  f"strata of model weight {moved:.3g} had no sampled held position: each is read at the nearest "
                  "sampled stratum's mean (same n_bg bin first), an estimate of that component, not its own mean")


def _bin(edges: tuple, count) -> np.ndarray:
    return np.searchsorted(edges, count, side="right") - 1


def _cell(lo, hi, n, p):
    """P(lo <= Bin(n, p) < hi), vectorised (hi None: open)."""
    upper = 1.0 if hi is None else stats.binom.cdf(np.asarray(hi) - 1, n, p)
    return upper - stats.binom.cdf(np.asarray(lo) - 1, n, p)


def weights(data: DataLaw, positions: int) -> np.ndarray:
    """The strata's weights (n_bg bin x n_in bin) under `STREAM_STRATA`'s model at ``positions`` step positions."""
    if data.stream.ids is None:
        raise ValueError("DataLaw.stream: a recorded stream holds only its digest, not the bigrams its strata read")
    return _weights(data, positions)


@functools.lru_cache(maxsize=8)
def _weights(data: DataLaw, positions: int) -> np.ndarray:
    ids, vocab = data.stream.ids, data.vocab
    pairs, counts = np.unique(ids * vocab + np.roll(ids, -1), return_counts=True)
    p = counts / len(ids)
    first = pairs // vocab
    rest = np.clip((np.bincount(first, weights=p, minlength=vocab)[first] - p) / np.maximum(1 - p, 1e-300), 0, 1)
    out = np.zeros((len(BIGRAMS), len(INPUTS)))
    for k in range(positions + 1):
        held = p * stats.binom.pmf(k, positions, p)
        a = _bin(BIGRAMS, k)
        for b, lo in enumerate(INPUTS):
            hi = INPUTS[b + 1] if b + 1 < len(INPUTS) else None
            out[a, b] += (held * _cell(max(lo - k, 0), None if hi is None else max(hi - k, 0), positions - k,
                                       rest)).sum()
    return out


def cells(step_tokens: torch.Tensor, step_targets: torch.Tensor, held_tokens: torch.Tensor,
          held_targets: torch.Tensor, vocab: int) -> torch.Tensor:
    """Each held position's stratum (flat n_bg bin x n_in bin index)."""
    pairs, counts = torch.unique(step_tokens * vocab + step_targets, return_counts=True)
    held = (held_tokens * vocab + held_targets).reshape(-1)
    at = torch.searchsorted(pairs, held).clamp(max=len(pairs) - 1)
    n_bg = torch.where(pairs[at] == held, counts[at], 0)
    n_in = torch.bincount(step_tokens.reshape(-1), minlength=vocab)[held_tokens.reshape(-1)]
    return torch.as_tensor(_bin(BIGRAMS, n_bg.numpy()) * len(INPUTS) + _bin(INPUTS, n_in.numpy()))


def pseudo(rows: list[torch.Tensor], strata: list[torch.Tensor], weight: np.ndarray) -> tuple[torch.Tensor, float]:
    """(per replica the row whose replica mean is the post-stratified estimate sum_s w_s m_s, m_s the pooled mean of
    stratum s over every replica's held positions ``rows`` (positions x columns) labelled ``strata``; the model
    weight collapsed from empty strata, `collapsed`). A row's deviation is its linearised influence (counts fixed)."""
    w = torch.as_tensor(weight.reshape(-1)).clone()
    labels = torch.cat(strata)
    count = torch.bincount(labels, minlength=len(w)).to(torch.float64)
    rows_of, cols = torch.arange(len(w)) // len(INPUTS), torch.arange(len(w)) % len(INPUTS)
    moved = 0.0
    for j in torch.nonzero((count == 0) & (w > 0)).reshape(-1).tolist():
        live = torch.nonzero(count > 0).reshape(-1)
        target = live[torch.argmin((rows_of[live] - rows_of[j]).abs() * len(w) + (cols[live] - cols[j]).abs())]
        w[target] += w[j]
        moved += w[j].item()
        w[j] = 0.0
    scale = torch.where(count > 0, w / count.clamp(min=1), torch.zeros_like(w)) * len(rows)
    return torch.stack([(scale[s][:, None] * x).sum(0) for x, s in zip(rows, strata)]), moved
