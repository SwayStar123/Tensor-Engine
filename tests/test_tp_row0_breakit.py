"""Break-it regressions for the delta rule's position-0 rows (`DeltaRule.degenerate_rows`, `norm._row_verdict`,
`tp.row0`): coincidence denied where position-0 rows really coincide (a position index, or a dense input that never
reaches row 0), and a sign row whose switch lies past the law's support."""
import torch

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.torch_model import GraphModel
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp.kappa import probe
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.row0 import Angle, independent

from .test_tp_kappa import PROBE, _model
from .test_tp_kappa_row0 import BASE, refusals

GATE = "the position-0 gate's coincident gain reads E U^"


def gdn(extra: str) -> Graph:
    """`test_tp_kappa_row0.gdn` on token ids, one more input: ``extra`` "pos" (a learned position embedding added to
    the stream) or "time" (a dense feature read only by the decay, which does not enter position 0)."""
    g = Graph()
    heads, dk, dv, d = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("vocab")), d, "W_in")
    if extra == "pos":
        h = g.add(h, g.linear(g.input("pos", g.dim("maxpos"), encoding="position_index"), d, "W_pos"), "hp")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    gate = g.linear(g.input("t", g.dim("time"), encoding="dense"), (heads,), "W_t") if extra == "time" else h
    decay = g.act(g.linear(gate, (heads,), "W_decay") if extra != "time" else gate, "sigmoid", "decay")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), decay, beta, "o"), "on", gain=False, over=(dv,),
               eps=1e-12)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


def _base(dv: int) -> dict:
    return {**BASE, "dv": dv, "hv": 4 * dv, "maxpos": 4, "time": 4}


def _limit(extra: str, optimizer, dv: int) -> LimitModel:
    base = _base(dv)
    model = _model(gdn(extra), optimizer, base)
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, base, {}, {}, base_lr=1.0,
                       base_eps=DEFAULT_EPS, betas=PROBE["betas"], virtual=4, sample=64, seed=0)
    ids, _, inputs = probe(model.graph, base, 4, 1, PROBE["data"], torch.Generator().manual_seed(0))
    limit.forward(ids, step=0, inputs=inputs)
    return limit


def _rows_coincide(extra: str) -> bool:
    """Executed: two sequences sharing their position-0 token give the same delta-rule output row there."""
    graph = gdn(extra)
    model = _model(graph, SGD, _base(1))
    torch.manual_seed(0)
    net = GraphModel(graph, model.derivation, model.rules, model.shape).double()
    tokens = torch.tensor([[1], [1]])
    inputs = {"t": torch.randn(2, 1, 4, dtype=torch.float64)} if extra == "time" else None
    (o,) = net(tokens, record=True, inputs=inputs)[1]["o"]
    return bool(torch.equal(o[0], o[1])) and o[0].abs().max().item() > 0


def test_a_position_index_or_a_decay_only_feature_does_not_hide_coincident_rows():
    """Break-it: a learned position embedding (every sequence's position 0 reads the same index) or a dense feature
    read only by the decay (absent from o_0) leaves position-0 rows of equal tokens equal, as the executed forward
    shows; `coincident_rows` says so (`first_row_inputs`, `Encoding.identical_across`), and the coincident gate guard
    (d_v = 1: E U^-3/2 = E U^-1 = inf) refuses W_beta under SGD and Adam, as on the token-only graph."""
    for extra in ("pos", "time"):
        assert _rows_coincide(extra), extra
        for optimizer in (SGD, ADAM):
            limit = _limit(extra, optimizer, 1)
            assert limit.coincident_rows("o"), extra
            assert GATE in "; ".join(refusals(limit, "W_beta")), (extra, optimizer)


def test_a_sign_row_whose_switch_lies_past_the_support():
    """Break-it: a K = -b / a below K(beta) puts the switch radius past beta; sign(b + a K) = +1 on all of |s| < beta, so
    E sign = 1 exactly: the quadrature keeps to the support and certifies 1 within 1e-12."""
    value, bound = independent(Angle(8, 1.0), 1e-6, 1.0, 1.0, -1e-7, "sign")
    assert abs(value - 1) <= bound <= 1e-12, (value, bound)


def test_the_law_at_dk_3_integrates():
    """Break-it: `Angle` admits d_k = 3 (a flat density c / beta), where the density's power 0 of an interval reaching 0
    at the edge must stay exactly 1 (`Jet.power`, r = 0): its total mass certifies as 1 within 1e-12."""
    value, bound = independent(Angle(3, 1.0), 1e-6, 1.0, 0.0, 1.0, "id")
    assert abs(value - 1) <= bound <= 1e-12, (value, bound)
