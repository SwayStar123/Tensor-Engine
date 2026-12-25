"""Planted faults of the top-k dispatch recogniser (`tensor_engine.topk_dispatch._Region`): near-miss dispatches."""
from __future__ import annotations

import contextlib
from functools import partial
from unittest import mock

import torch
import torch.nn.functional as F

from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.fx_ops import op_key
from tensor_engine.topk_dispatch import _Region
from tests.plants import Plant
from tests.test_frontend_moe import TOKENS, _MoE, _ParameterBias, _SharedRows, _batched, _trace


class _Body(_MoE):
    """A `_MoE` whose forward after the router's sigmoid scores is ``body(self, h, x, scores)``."""

    def __init__(self, width, body):
        super().__init__(width, gated=False)
        self.body = body

    def forward(self, tokens):
        h = self.embed(tokens)
        x = h.reshape(-1, h.shape[-1])
        return self.body(self, h, x, torch.sigmoid(self.router(x)))


def _body(body):
    return trace(lambda width: _Body(width, body), TOKENS, (8, 16), {"tokens": "BT"})


def _gathered(source=lambda scores: scores, dim=-1):
    """The batched dispatch weighted by ``source(scores)`` gathered along ``dim`` at the selected members."""
    def body(self, h, x, scores):
        members = torch.topk(scores, self.k).indices
        weights = source(scores).gather(dim, members)
        return self.head(h + _batched(self, x, members, weights).view(h.shape))
    return partial(_body, body)


def _dispatch(dispatch, **options):
    return partial(_trace, dispatch=dispatch, gated=False, **options)


def _sorted(self, x, members, weights, tail):
    """``tail`` of the scattered dispatch's (ids, order, tokens, unweighted rows) and its weights in member order."""
    ids = members.reshape(-1)
    order = ids.argsort()
    tokens = order // self.k
    return tail(x, ids, order, tokens, self.evaluate(ids[order], x[tokens]), weights.reshape(-1)[order].unsqueeze(-1))


def _scattered(tail):
    return _dispatch(lambda self, x, members, weights: _sorted(self, x, members, weights, tail))


def _unsorted(self, x, members, weights, source=lambda order: torch.arange(order.size(0))):
    """The rows weighted in member order, back in slot order by a scatter of ``source`` into a fresh tensor."""
    def tail(x, ids, order, tokens, rows, weighted):
        inverse = torch.empty_like(order)
        inverse[order] = source(order)
        return (rows * weighted)[inverse].view(-1, self.k, x.shape[-1]).sum(1)
    return _sorted(self, x, members, weights, tail)


def _rows(rows):
    """The batched dispatch on ``rows(self, ids, repeated rows)``."""
    def dispatch(self, x, members, weights):
        ids = members.reshape(-1)
        return _batched(self, x, members, weights, rows=rows(self, ids, x.repeat_interleave(self.k, dim=0)))
    return _dispatch(dispatch)


def _summed(sink):
    return _dispatch(lambda self, x, members, weights: _batched(self, x, members, weights, sink=sink))


def _gated_rows(self, ids, rows):
    """Rows through the members' up matrices applied from the right."""
    up = self.up[ids]
    return torch.bmm(rows.unsqueeze(1), up).squeeze(1)


def _normalised(eps):
    """The batched dispatch weighted by raw weights over their sum plus ``eps``."""
    def dispatch(self, x, members, weights):
        return _batched(self, x, members, weights / (weights.sum(-1, keepdim=True) + eps))
    return _dispatch(dispatch, normalize=False)


def _scaled_normalised(scale):
    """The batched dispatch weighted by ``scale`` times the weights over their sum plus an eps."""
    def dispatch(self, x, members, weights):
        scaled = weights * scale
        return _batched(self, x, members, scaled / (scaled.sum(-1, keepdim=True) + 1e-20))
    return _dispatch(dispatch, normalize=False)


def _scatter_at_members(self, x, members, weights):
    ids = members.reshape(-1)
    inverse = torch.zeros_like(ids)
    inverse[ids] = torch.arange(ids.size(0))               # a permutation only when the ids are
    return _batched(self, x, members, weights, rows=x.repeat_interleave(self.k, dim=0)[inverse], ids=ids[inverse])


def _offset_target(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    tokens = order // self.k
    y = self.evaluate(ids[order], x[tokens]) * weights.reshape(-1)[order].unsqueeze(-1)
    out = torch.zeros_like(x)
    out.add_(self.offset)
    return out.index_add(0, tokens, y)


def _rows_as_weight(self, x, members, weights):
    h = self.evaluate(members.reshape(-1), x.repeat_interleave(self.k, dim=0))
    g = F.linear(h, h) * weights.reshape(-1).unsqueeze(-1)    # (slots, slots): mixes slots
    return g.view(-1, self.k, g.shape[-1]).sum(1)[:, :x.shape[-1]]


def _ranks_mixed(self, x, members, weights):
    h = self.evaluate(members.reshape(-1), x.repeat_interleave(self.k, dim=0))
    h = (h + h.unsqueeze(-2)).mean(-2)                  # (slots, slots, d): mixes slots
    return (h * weights.reshape(-1).unsqueeze(-1)).view(-1, self.k, x.shape[-1]).sum(1)


def _descending(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort(descending=True)
    y = self.evaluate(ids[order], x[order // self.k]) * weights.reshape(-1)[order].unsqueeze(-1)
    return torch.zeros_like(x).index_add_(0, order // self.k, y)


def _cloned_target(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    inverse = order.clone()
    inverse[order] = torch.arange(order.size(0))
    y = self.evaluate(ids[order], x[order // self.k]) * weights.reshape(-1)[order].unsqueeze(-1)
    return y[inverse].view(-1, self.k, x.shape[-1]).sum(1)


def _rows_of_another_order(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    return _batched(self, x, members, weights, ids=ids[order])


def _weights_of_another_order(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    y = self.evaluate(ids, x.repeat_interleave(self.k, dim=0)) * weights.reshape(-1)[order].unsqueeze(-1)
    return y.view(-1, self.k, x.shape[-1]).sum(1)


def _unrouted(self, x, members, weights):
    y = x.repeat_interleave(self.k, dim=0) * weights.reshape(-1).unsqueeze(-1)
    return y.view(-1, self.k, x.shape[-1]).sum(1) + 0 * self.evaluate(members.reshape(-1), x.repeat_interleave(
        self.k, dim=0)).view(-1, self.k, x.shape[-1]).sum(1)


def _shape_read_outside(self, x, members, weights):
    rows = x.repeat_interleave(self.k, dim=0)
    return _batched(self, x, members, weights, rows=rows).reshape(-1, rows.shape[-1])


def _stopped(method: str, key: str, run):
    """``run`` ended as `_Region.method` returns from its first call on a ``key`` node, so the watched last call is that
    node's (a whole trace's is its last node's)."""
    real = getattr(_Region, method)

    class Stop(Exception):
        pass

    def stopping(self, node, *args):
        out = real(self, node, *args)
        if op_key(node) == key:
            raise Stop
        return out

    def stopped():
        with mock.patch.object(_Region, method, stopping), contextlib.suppress(Stop):
            run()
    return stopped


BATCHED, SCATTERED = _dispatch("batched"), _dispatch("scattered")
CAST = _dispatch(lambda self, x, members, weights: _batched(self, x, members, weights.type_as(x)))
EXITS = [   # (check, clean, its faults): a check has a row per clean case
    ("run", BATCHED, (lambda: trace(_SharedRows, TOKENS, (8, 16), {"tokens": "BT"}),
                      _dispatch(lambda self, x, members, weights: x, normalize=False))),
    ("transfer", BATCHED, (partial(_body, lambda self, h, x, scores: torch.topk(scores, 2).values),)),
    # clean: the trace's row-wise expert activation, the branch before an unknown op's refusal
    ("transfer", _stopped("transfer", "gelu", BATCHED), (
        _dispatch(lambda self, x, members, weights: x * members.cumsum(-1).sum()),)),
    ("transfer", _stopped("transfer", "type_as", CAST), (     # clean: the weights cast to the rows' float type
        _dispatch(lambda self, x, members, weights: _batched(self, x, members, weights).type_as(weights)),
        _dispatch(lambda self, x, members, weights: _batched(self, x, members, (weights * 1000).to(torch.int64))))),
    ("item", BATCHED, (_dispatch("batched", variant="biased_values"),)),
    # the gated expert's chunks are the last items certified
    ("item", partial(_trace, dispatch="batched"), (
        partial(_body, lambda self, h, x, scores: self.head(h) + torch.topk(scores, 2)[-1].sum()),)),
    ("sort", SCATTERED, (_dispatch(_descending),
                         _dispatch(lambda self, x, members, weights: x * members.argsort().sum()))),
    ("sort", _scattered(lambda x, ids, order, tokens, rows, weighted: (rows * weighted)[order.argsort()].view(
        -1, 2, x.shape[-1]).sum(1)), (_scattered(lambda x, ids, order, *_: x * ids[order].argsort().sum()),)),
    ("token_of", SCATTERED, (_dispatch("scattered", variant="stride"),)),
    ("index", BATCHED, (_dispatch(lambda self, x, members, weights: x[members].sum(1)),)),
    ("gathered_weights", _gathered(), (_gathered(dim=0), _gathered(lambda scores: 2 * scores))),
    ("gather", BATCHED, (_dispatch(lambda self, x, members, weights: x * x.index_select(1, members.reshape(-1)).sum()),
                         _dispatch(lambda self, x, members, weights: x * (2 * self.up)[members.reshape(-1)].sum()),
                         _scattered(lambda x, ids, order, *_: x.repeat(2, 1)[order][:x.shape[0]]))),
    ("scatter", _dispatch(_unsorted), (_dispatch(_scatter_at_members), _dispatch(partial(
        _unsorted, source=lambda order: torch.arange(order.size(0)).flip(0))), _dispatch(_cloned_target))),
    ("fresh_target", SCATTERED, (_dispatch(_offset_target),)),
    ("index_add", SCATTERED, (_scattered(lambda x, ids, order, tokens, rows, weighted: torch.zeros_like(
        x).index_add_(0, tokens, rows * weighted, alpha=2)),
                              _scattered(lambda x, ids, order, tokens, rows, weighted: torch.ones_like(x).index_add_(
                                  0, tokens, rows * weighted)))),
    ("sink", BATCHED, (_scattered(lambda x, ids, order, tokens, rows, weighted: torch.zeros_like(x).index_add_(
        0, tokens, rows)), _dispatch("scattered", variant="misordered"), _dispatch(_unrouted))),
    ("bmm", BATCHED, (_dispatch(lambda self, x, members, weights: x * torch.bmm(self.up.repeat(4, 1, 1), x[
        members.reshape(-1).argsort() // self.k].unsqueeze(-1)).sum()),
                      _rows(lambda self, ids, rows: torch.bmm(self.up[ids], self.down[ids])[..., 0]),
                      _dispatch(_rows_of_another_order))),
    ("sum", BATCHED, (_dispatch(lambda self, x, members, weights: x * weights.sum()),
                      _dispatch(lambda self, x, members, weights: x * weights.sum(0).sum()),
                      _summed(lambda y: y.view(-1, 2, y.shape[-1]).sum(1, keepdim=True).squeeze(1)),
                      _summed(lambda y: y.view(-1, 1, 2, y.shape[-1]).sum(2)))),
    # clean cases: each run up to its weights' division, the decision the faults leave past
    ("weight_op", _stopped("weight_op", "truediv", BATCHED), (
        _dispatch(lambda self, x, members, weights: _batched(self, x, members, weights + 1)),)),
    ("weight_op", _stopped("weight_op", "truediv", _dispatch(
        lambda self, x, members, weights: _batched(self, x, members, weights / 2))), (
        _dispatch(lambda self, x, members, weights: _batched(self, x, members, weights / 0)),)),
    ("offset_sum", _normalised(1e-20), (_normalised(-0.5),)),
    ("selection", _dispatch("batched", variant="biased"),
                  (partial(trace, _ParameterBias, TOKENS, (8, 16), {"tokens": "BT"}),)),
    ("weighted", BATCHED, (_dispatch(lambda self, x, members, weights: _batched(
        self, x, members, weights, sink=lambda y: (y * weights.reshape(-1, 1)).view(-1, 2, y.shape[-1]).sum(1))),
                           _dispatch(_weights_of_another_order),
                           _dispatch(lambda self, x, members, weights: x * (self.evaluate(members.reshape(
                               -1), x.repeat_interleave(2, dim=0)) * weights.reshape(-1, 1, 1)).sum()))),
    ("layout", BATCHED, (_dispatch("scattered", variant="unsorted"),)),
    ("row_wise", BATCHED, (_summed(lambda y: F.gelu(y).view(-1, 2, y.shape[-1]).sum(1)),
                           _rows(_gated_rows), _dispatch(_rows_as_weight),
                           _rows(lambda self, ids, rows: rows + ids.reshape(-1, 1).float()),
                           _dispatch(_ranks_mixed),
                           _rows(lambda self, ids, rows: self.evaluate(ids, rows) + rows),
                           _dispatch("scattered", variant="capacity"))),
    ("rewrite", BATCHED, (_dispatch(_shape_read_outside),)),
    # a mask over one group, not two; a positive scale under the eps
    ("selection", _dispatch("batched", variant="grouped"), (_dispatch("batched", variant="grouped", groups=2),)),
    ("weight_op", _stopped("weight_op", "truediv", _scaled_normalised(2.0)), (
        _scaled_normalised(0.0), _scaled_normalised(-1.0))),
]

PLANTS: dict = {}
for check, clean, faults in EXITS:
    key = f"tensor_engine.topk_dispatch:_Region.{check}"
    PLANTS[key] = PLANTS.get(key, ()) + tuple(Plant(fault, clean, raises=FrontendError) for fault in faults)
