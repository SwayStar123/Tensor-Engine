"""Part 2 (PREREG.md): `Route.invariance` on a normalised route with a nonzero selection bias, and a finite rescale of
the scores through `torch_ops.route`."""
import torch

from tensor_engine import torch_ops
from tensor_engine.frontend import trace
from tensor_engine.primitives import of
from tensor_engine.primitives.base import LOCAL, SCALE
from tests.test_frontend_moe import TOKENS, _MoE

FACTORS = (0.25, 0.5, 2.0, 4.0)


def relative_change(scores, values, bias, factor: float, k: int) -> float:
    base = torch_ops.route(scores, values, k, True, bias=bias)
    moved = torch_ops.route(factor * scores, values, k, True, bias=bias)
    return float((moved - base).norm() / base.norm())


def main() -> None:
    traced = trace(lambda width: _MoE(width, variant="nonzero_bias"), TOKENS, (8, 16), {"tokens": "BT"})
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    print("route attrs:", {k: routed.attrs[k] for k in ("normalize", "eps", "selection_bias", "buffer")})
    for label, out in (("output invariant to nothing", frozenset()), ("output SCALE-invariant", frozenset({SCALE}))):
        kinds = of(routed).invariance(routed, out, [frozenset() for _ in routed.inputs])
        print(f"invariance kinds ({label}): scores {sorted(kinds[0])}, values {sorted(kinds[1])}")
    scores_kinds = of(routed).invariance(routed, frozenset(), [frozenset() for _ in routed.inputs])[0]
    print(f"scores: SCALE {'in' if SCALE in scores_kinds else 'not in'} kinds, "
          f"LOCAL {'in' if LOCAL in scores_kinds else 'not in'} kinds")

    torch.manual_seed(0)
    model = _MoE(8, variant="nonzero_bias").double()
    positions, members, k = 4096, model.members, model.k
    scores = torch.sigmoid(torch.randn(positions, members, dtype=torch.float64))
    values = torch.randn(positions, members, 8, dtype=torch.float64)
    print(f"bias buffer: {model.bias.tolist()}  (positions {positions}, members {members}, k {k})")
    for factor in FACTORS:
        biased = relative_change(scores, values, model.bias, factor, k)
        unbiased = relative_change(scores, values, None, factor, k)
        index = (scores + model.bias).topk(k, dim=-1).indices.sort(-1).values
        moved = (factor * scores + model.bias).topk(k, dim=-1).indices.sort(-1).values
        reselected = float((index != moved).any(-1).double().mean())
        print(f"  scores x {factor:4}: relative output change biased {biased:.3e}, zero bias {unbiased:.3e}, "
              f"positions re-selected {reselected:.3f}")
    # an infinitesimal rescale: the selection holds except at ties, so the invariance is local only
    print(f"  scores x 1+1e-9: biased {relative_change(scores, values, model.bias, 1 + 1e-9, k):.3e}")


if __name__ == "__main__":
    main()
