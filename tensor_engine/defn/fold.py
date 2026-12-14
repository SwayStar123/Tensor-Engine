"""Fold over blocks. Sum changes of the writes, not copies of the incoming stream."""
from ..rulelang import Cat, Change, Do, Expr, Flag, If, Let, Ref, Require, Sub, Sum, SumGains, Term, claim


def grown_response(per_block: Expr, depth: Expr) -> Expr:
    """`GROWN_RESPONSE` for a stream update writing ``per_block`` per block over ``depth`` blocks."""
    return Let("per_block", per_block, Do(
        Require(Sum(Ref("per_block"), depth),
                "per-block grown-map action through {name} must be at most L^-1 relative to its incoming stream change",
                bound=Change(0)),
        Cat(Sum(Change(0), claim("FORCED_RESPONSE_NEAR_IDENTITY", depth=depth,
                                 per_block=Sub(Ref("per_block"), Change(0)))),
            Sum(Ref("per_block"), SumGains(depth, "aligned")))))


def summed_forward(summed: dict) -> Expr:
    """At init L writes are independent, so they add like a random sum (CLT: claims.RESIDUAL_FORWARD); the stream at a
    typical layer must not be dominated by them (claims.RESIDUAL_DEPTH_BOUND: factor + depth/2 + branch - stream <= 0).
    The writes of blocks sharing their weights (near-identical inputs), or built from nothing that differs across
    blocks, are the same vector (`roles.depth_tied_residuals`): a coherent sum (L), not the random one; a write's part
    identical in every block beside a mean-zero rest is read so at that part's scale too (`solve._write_means`)."""
    stream, factor, depth, branch = (summed[k] for k in ("stream", "factor", "depth", "branch"))
    return Let("kept", Term(claim("RESIDUAL_FORWARD", **summed), 0, 2),
               Do(Require(If(Flag("depth_tied"), Sub(Sum(factor, SumGains(depth, "aligned"), branch), stream),
                             claim("RESIDUAL_DEPTH_BOUND", **summed)),
                          "branches of {name} summed over depth stay within the stream's scale at init"),
                  Ref("kept")))
