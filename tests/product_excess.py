"""The executed product excess E[y^2 z^2] / (E[y^2] E[z^2]) of two tensors over an ensemble of inits."""
from __future__ import annotations

import torch
from scipy import stats

from tensor_engine import ADAM, derive_for, parameterize, validate
from tensor_engine.torch_model import GraphModel


def excess(pair, seeds: int) -> tuple[float, float]:
    """E[y^2 z^2] / (E[y^2] E[z^2]) over ``seeds`` inits, ``pair(seed)`` -> (y, z) at one init: each moment pooled over
    the inits before the ratio, so a dependence drawn once per init (a shared gain) counts; and the half-width of its
    two-sided band at `validate.ERROR_RATE` (jackknife over the inits)."""
    moments = []
    for seed in range(seeds):
        x, z = (t.double().pow(2) for t in pair(seed))
        moments.append(torch.stack([(x * z).mean(), x.mean(), z.mean()]))
    m = torch.stack(moments)

    def ratio(rows):
        xz, x, z = rows.mean(0)
        return (xz / (x * z)).item()
    leave_out = torch.tensor([ratio(torch.cat([m[:i], m[i + 1:]])) for i in range(seeds)], dtype=torch.float64)
    se = ((seeds - 1) * (leave_out - leave_out.mean()).pow(2).mean()).sqrt().item()
    return ratio(m), stats.t.ppf(1 - validate.ERROR_RATE / 2, seeds - 1) * se


def product_excess(graph, left: str, right: str, shape, seeds: int = 32, positions: int = 4096, seq: int = 64,
                   vocab: int | None = None) -> tuple[float, float]:
    """`excess` of the graph's tensors ``left`` and ``right`` executed by `GraphModel` at ``shape``, over ``positions``
    (rows of ``seq``; each its own token, or uniform over ``vocab``; dense inputs N(0, 1))."""
    d = derive_for(graph, ADAM)
    dense = [t for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"]

    def pair(seed):
        torch.manual_seed(seed)
        model = GraphModel(graph, d, parameterize(d, ADAM), shape)
        inputs = {t.name: torch.randn(positions // seq, seq, *(shape.size(graph, dim.name) for dim in t.dims))
                  for t in dense}
        tokens = torch.randperm(positions) if vocab is None else torch.randint(0, vocab, (positions,))
        with torch.no_grad():
            _, rec = model(tokens.view(-1, seq), record=True, inputs=inputs)
        return rec[left][0], rec[right][0]
    return excess(pair, seeds)
