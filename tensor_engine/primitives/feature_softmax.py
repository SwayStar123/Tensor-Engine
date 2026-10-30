"""feature_softmax: a softmax over an explicit trailing feature dim ``over`` of N entries, p = softmax(x) along it (e.g.
router probabilities over N experts, which a `route` then selects from).

Theory: a softmax over n slots (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE, the claims of `pool`'s
weights), read with n = N: each weight is ~1/N under spread logits (`SPREAD_MEMBERS`), and the weights' change from a
logit change and the logits' gradient are dp = p (ds - <p, ds>): v - N. N may grow along any scaling axis but the
width (a dim growing with it is refused: not validated). Unlike `softmax` (attention weights over the implicit key
positions), the normalised entries are a tensor dim, so the op mixes that dim's coordinates and keeps the positions.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import provenance, rulelang
from ..assumptions import Stated
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Require, Var, claim
from .base import Primitive

SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "the logits' scale over the N entries is O(1 / sqrt(log N)): each weight is ~1/N and the derivative's exponent "
    "v - N (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE). At O(1) logits of RMS sigma the rules "
    "omit a factor e^{sigma sqrt(2 ln N)} on the largest weights, an effective exponent +sigma / sqrt(2 ln N) at "
    "practical N (0.5 at N = 8, 0.3 at N = 256 for sigma = 1); a sharp softmax makes them under-estimate")

OVER = Var("over_size")


class FeatureSoftmax(Primitive):
    kind = "feature_softmax"
    layout_preserving = True
    equivariant = True                  # equal logits along any dim give equal weights along it
    first_step_excluded = (
        "the weights' second moments and the backward energy of a softmax over a feature dim depend on the logits' "
        "law over its N entries; no closed form is derived for the step constants")
    assumes = (SPREAD_MEMBERS,)

    builders = ("feature_softmax",)

    @staticmethod
    def feature_softmax(graph: Graph, x: Tensor, over: Dim, name: str) -> Tensor:
        """Softmax of ``x`` along its last dim ``over``, executed along the last axis."""
        if not x.dims or x.dims[-1] != over:
            raise ValueError(f"feature_softmax {name}: {x.name}'s last dim must be {over}, not {x.dims}")
        layout = x.physical_layout
        if layout is not None and layout[-1] != over:
            raise ValueError(f"feature_softmax {name}: {x.name} is executed with {layout[-1]} last, not {over}")
        if over.size.get("width"):
            raise ValueError(f"feature_softmax {name}: a softmax over {over}, which grows with the width, is not "
                             "validated (its weights' change and Tensor Programs limit depart from the rules)")
        return graph._op(FeatureSoftmax.kind, (x,), x.dims, name, over=over)

    # ----- theory --------------------------------------------------------------------------------------------------
    def local_along(self, op, dim, index):
        return True         # along ``over``: up to a leak p_e <p, g> bounded by the supported part (`SPREAD_MEMBERS`)

    rule_set = rulelang.RuleSet(
        "feature_softmax",
        # N weights summing to 1, each within e^{+-2M}/N for a logit range <= 2M (spread: assumed)
        forward=Do(rulelang.Regime(0, "input"), claim("BLOCK_SOFTMAX_WEIGHTS", size=OVER)),
        # dp = p (ds - <p, ds>), and the logits' gradient the same map of the weights' gradient
        delta=If(Absent(DX), NOTHING, Do(Require(DX, BOUNDED_CHANGE), claim("BLOCK_SOFTMAX_DERIVATIVE", v=DX,
                                                                              size=OVER))),
        backward=(claim("BLOCK_SOFTMAX_DERIVATIVE", v=G, size=OVER),))
    claims = rule_set.claims()

    def carried(self, op):
        return ()                           # weights over the entries, not the logits' coordinates

    # ----- structural zeros: weights summing to 1 -------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return False

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz(self, op, xs, weight, ctx):
        # per row of N entries ||dp||_2 <= ||dp||_1 <= max |ds| (softmax's l1 bound) and ||p||_2 <= 1: over a slot's
        # numel / N rows the RMS change is at most max |ds| / sqrt(N) and the RMS at most 1 / sqrt(N)
        n = ctx.size(op.attrs["over"])
        unit = 1 / math.sqrt(n)
        return OpBound(("max",), (const(unit),), const(unit),
                       also={"max": const(1.0), "l1": const(ctx.numel(op.output.dims) / n)})

    # ----- execution -----------------------------------------------------------------------------------------------
    def constants(self, op, step):
        from .dependence import softmax_constants
        return softmax_constants(step.constants[0] != float("-inf"), -1)

    def demand(self, op, step, out):
        from .dependence import softmax_rows
        return [softmax_rows(out, step.constants[0] != float("-inf"), -1)], None

    def run(self, op, xs, w, ctx):
        import torch
        return torch.softmax(xs[0], dim=-1)

    def predict(self, op, xs, ctx):
        (x, rho), n = xs[0], ctx.size(op.attrs["over"])
        same = member_overlap(n, round(x, 3), 1.0)
        return math.sqrt(same / n), member_overlap(n, round(x, 3), round(rho, 3)) / same

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)       # a fixed number of entries

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        from .route import MOE_BASE, MOE_EXPECTED, moe_block
        moe = dict(MOE_EXPECTED)
        shared = (("param", "ln_f"), ("delta", "routed"), ("delta", "W_down"), ("delta", "glu"), ("delta", "W_router"))
        selected = (("forward", "routed"), ("grad", "gate"), ("grad", "glu"),
                    *((q, name) for q in ("grad", "param") for name in ("W_router", "W_gate", "W_up", "W_down")))
        return ConformanceCase(
            graph=lambda: moe_block("softmax", shared_act="softplus", normalize=False), axes=("width", "experts"),
            optimizers=("adam", "muon"), tol=0.25,
            kwargs=(("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", 3),
                    ("gradient_scale", "init")),
            expected=tuple((key, moe[key]) for key in shared) + ((("experts", "delta", "scores"), WEIGHTS_CHANGE),)
            + tuple((("experts", *key), SELECTED_WEIGHTS) for key in selected))


# measured deviations along experts (normalize=False)
SELECTED_WEIGHTS = (
    "the route reads the k = 2 largest of N softmax weights without renormalising: at the measured logit RMS 1.0 their "
    "RMS has slope -0.49 over N = 4..16 for the engine's -1 (`SPREAD_MEMBERS`: e^{sigma E max_N}, below any power of "
    "N; tests/test_feature_softmax.py measures it), and every quantity carrying them shifts by about +0.5 (the routed "
    "output -0.54)")
WEIGHTS_CHANGE = (
    "the weights' change measures -0.52 (Adam) and -0.16 (Muon) for -1, also renormalised; not derived (docs/todo.md, "
    "frontend reach: a softmax over a dim growing with the width shows the same)")


@lru_cache(maxsize=None)
def member_overlap(n: int, logit_rms: float, rho: float, samples: int = 20000) -> float:
    """E sum_e p_e p'_e for the softmax weights p, p' of two rows of n i.i.d. Gaussian logits of RMS ``logit_rms``,
    correlated ``rho`` entry by entry (fixed-seed quadrature; rho = 1: E sum p^2)."""
    if n == 1:
        return 1.0
    if logit_rms < 1e-6:
        return 1.0 / n
    rng = np.random.default_rng(0)
    s = rng.standard_normal((samples, n)) * logit_rms
    t = rho * s + np.sqrt(max(1.0 - rho * rho, 0.0)) * rng.standard_normal((samples, n)) * logit_rms
    p, q = (np.exp(a - a.max(axis=1, keepdims=True)) for a in (s, t))
    return float(((p / p.sum(axis=1, keepdims=True)) * (q / q.sum(axis=1, keepdims=True))).sum(axis=1).mean())
