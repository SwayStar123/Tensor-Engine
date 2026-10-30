"""feature_softmax: a softmax over an explicit trailing feature dim ``over`` of N entries, p = softmax(x) along it (e.g.
router probabilities over N experts, which a `route` then selects from).

Theory: a softmax over n slots (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE, the claims of `pool`'s
weights), read with n = N: each weight is ~1/N under spread logits (`SPREAD_MEMBERS`), and the weights' change from a
logit change and the logits' gradient are dp = p (ds - <p, ds>): v - N. N may grow along any scaling axis on which
the dims its logits are computed from stay fixed (validated along the experts); growing with them is refused (not
validated: `joint_growth`). Unlike `softmax` (attention weights over the implicit key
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
from .softmax import mean_sum_p2, softmax_draws

SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "the logits' scale over the N entries is O(1 / sqrt(log N)): each weight is ~1/N and the derivative's exponent "
    "v - N (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE). At O(1) logits of RMS sigma the rules "
    "omit a factor e^{sigma sqrt(2 ln N)} on the largest weights, an effective exponent +sigma / sqrt(2 ln N) at "
    "practical N (0.5 at N = 8, 0.3 at N = 256 for sigma = 1); a sharp softmax makes them under-estimate. A gradient "
    "on k selected entries leaks p_e <p, g> <= (k / N) p_e max|g| onto the others, at most the supported part's order "
    "while the selected weights are comparable")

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
            raise ValueError(f"feature_softmax {name}: {x.name}'s last dim must be {over}, not "
                             f"{x.dims[-1] if x.dims else 'absent'}")
        layout = x.physical_layout
        if layout is not None and layout[-1] != over:
            raise ValueError(f"feature_softmax {name}: {x.name} is executed with {layout[-1]} last, not {over}")
        joint = joint_growth(x, over)
        if joint:
            raise ValueError(f"feature_softmax {name}: a softmax over {over}, which grows along {joint[0]} with "
                             f"{joint[1]} its logits are computed from, is not validated (its weights' change and "
                             "Tensor Programs limit depart from the rules)")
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
        same = mean_sum_p2(n, round(x, 3))
        return math.sqrt(same / n), member_overlap(n, round(x, 3), round(rho, 3)) / same

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)       # a fixed number of entries

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        from .route import MOE_BASE, MOE_EXPECTED, moe_block
        moe = dict(MOE_EXPECTED)
        predicted = (("forward", "routed"), ("grad", "gate"), ("grad", "glu"), ("grad", "W_router"),
                     *((q, name) for q in ("grad", "param") for name in ("W_gate", "W_up", "W_down")))
        return ConformanceCase(
            graph=lambda: moe_block("softmax", shared_act="softplus", normalize=False), axes=("width", "experts"),
            optimizers=("adam", "muon"), tol=0.25,
            kwargs=(("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", 3),
                    ("gradient_scale", "init")),
            expected=((("width", "param", "ln_f"), moe[("param", "ln_f")]),
                      (("experts", "delta", "routed"), SWITCHING),
                      *((("experts", "delta", name), moe[("delta", name)]) for name in ("glu", "W_down")),
                      (("experts", "delta", "W_router"), MUON_RANK),
                      (("experts", "delta", "scores"), WEIGHTS_CHANGE),
                      (("experts", "param", "W_router"), ROUTER_SUM))
            + tuple((("experts", *key), SELECTED_WEIGHTS) for key in predicted))


# measured deviations of the case (logit RMS 1.0, the route reading the selected weights raw)
SELECTED_WEIGHTS = (
    "`SPREAD_MEMBERS`: at O(1) logits the k selected weights carry e^{sigma sqrt(2 ln N)}; each quantity's slope over "
    "N is predicted from the Gaussian logit law and checked (tests/test_feature_softmax.py, order-statistic tests)")
ROUTER_SUM = (
    "the logit gradient's law summed over positions (tested against the measured logit gradient); measured 0.13 above "
    "the law, not derived")
SWITCHING = (
    "measured -0.16 (Adam) and -0.28 (Muon) for -1: `SPREAD_MEMBERS`' order-statistic factor (about +0.5, as "
    "measured on the routed output) and `route.FIXED_SELECTION`'s switching (positions whose k-th and (k+1)-th scores "
    "cross jump by w (v_e' - v_e)) the remainder, not measured separately (findings 2026-10-30 'Selection switching "
    "dominates the routed change at small logit scale')")
MUON_RANK = (
    "Muon: the logit change dW x grows with N while the orthogonalised step's RMS is flat in N; the gradient's rank is "
    "N - 1 (softmax rows sum to zero), below the positions (+0.29 at 32, +0.26 at 256, so not the positions); not "
    "derived")
WEIGHTS_CHANGE = (
    "the weights' change: Adam -0.52 for -1, matches -1 + sigma / sqrt(2 ln N) = -0.51; not derived. Muon -0.16, no "
    "law for its orthogonalised step's logit change over the members")


def joint_growth(x: Tensor, over: Dim) -> tuple[str, Dim] | None:
    """(an axis, a dim) along which ``over`` grows together with a dim the logits ``x`` are computed from (its other
    dims, its producer's inputs'): N growing with the width it is read from (validated: N growing alone)."""
    sources = [d for d in x.dims[:-1]] + ([d for t in x.producer.inputs for d in t.dims] if x.producer else [])
    for axis, power in over.size.powers:
        for d in sources:
            if power > 0 and d.size.get(axis) > 0:
                return axis, d
    return None


@lru_cache(maxsize=None)
def member_overlap(n: int, logit_rms: float, rho: float, samples: int = 20000) -> float:
    """E sum_e p_e p'_e for the softmax weights p, p' of two rows of n i.i.d. Gaussian logits of RMS ``logit_rms``,
    correlated ``rho`` entry by entry (fixed-seed quadrature on `softmax.softmax_draws`)."""
    if n == 1:
        return 1.0
    if logit_rms < 1e-6:
        return 1.0 / n
    p = softmax_draws(n, logit_rms, samples)
    # the second row's logits rho s + sqrt(1 - rho^2) z: log p is s up to a per-row constant, which a softmax ignores
    z = np.random.default_rng(1).standard_normal(p.shape) * logit_rms
    t = rho * np.log(p) + np.sqrt(max(1.0 - rho * rho, 0.0)) * z
    q = np.exp(t - t.max(axis=1, keepdims=True))
    return float((p * q / q.sum(axis=1, keepdims=True)).sum(axis=1).mean())
