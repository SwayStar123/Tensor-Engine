"""(c) differential: derive each graph on the eps-free branch (base factor 1) and the floor-bound branch (base factor
1e-4, eps 1e-6: base moment 1e-8 < eps) of the scaled norm; a field whose rendered value differs between the branches
holds only on the branch the base selects, so the derivation that records a crossover must flag it past that
crossover (`Rule.past_crossover`). Prints UNFLAGGED for every differing field the crossover-bearing derivation leaves
unflagged."""
import sys
from fractions import Fraction
from tensor_engine import ADAM, LION, SGD, MUON, derive_for, parameterize
from tensor_engine.exponents import Mono, ONE
from tensor_engine.graph import Graph

FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def mlp(order, bf, kind="rms", clamp=False):
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in")
    h = g.linear(h, n, "W_mid")
    h = g.scale(h, Mono.of(width=Fraction(order)), "scaled", base_factor=bf)
    g.loss(g.linear(g.norm(h, "norm", eps=1e-6, kind=kind, clamp=clamp), d_out, "W_out"))
    return g


def stacked(order, bf):
    """two norms in a row, then a third after a fixed multiplier of the same order"""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in")
    h = g.scale(h, Mono.of(width=Fraction(order)), "scaled", base_factor=bf)
    h = g.norm(h, "norm1", eps=1e-6)
    h = g.scale(h, Mono.of(width=Fraction(order)), "scaled2", base_factor=bf)
    h = g.norm(h, "norm2", eps=1e-6)
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def post_norm_residual(order, bf):
    """tokens -> E -> stream; block: s + norm_post(scale(W2 relu(W1 norm_pre(s)))); final norm; unembed"""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("d", width=1)
    s = g.stream(g.linear(g.input("tokens", vocab), n, "E"), "s", depth=Mono.of(depth=1))
    h = g.linear(g.act(g.linear(g.norm(s, "ln_pre", eps=1e-6), n, "W1"), "relu"), n, "W2")
    h = g.norm(g.scale(h, Mono.of(width=Fraction(order)), "scaled", base_factor=bf), "ln_post", eps=1e-6)
    s = g.residual(s, h, "res")
    g.loss(g.linear(g.norm(s, "ln_f", eps=1e-6), vocab, "U"))
    return g


def tied(order, bf):
    """E used as lookup and (tied) as readout after the scaled norm"""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tokens", vocab), n, "E")
    h = g.linear(e, n, "W")
    h = g.norm(g.scale(h, Mono.of(width=Fraction(order)), "scaled", base_factor=bf), "ln", eps=1e-6)
    g.loss(g.linear(h, vocab, "U", shared="E"))
    return g


def gated(order, bf):
    """norm output multiplies a parallel branch: y = W_o( norm(scale(W_a x)) * W_b x )"""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in)
    a = g.norm(g.scale(g.linear(x, n, "W_a"), Mono.of(width=Fraction(order)), "scaled", base_factor=bf), "norm",
               eps=1e-6)
    b = g.linear(x, n, "W_b")
    g.loss(g.linear(g.mul(a, b, "gate"), d_out, "W_out"))
    return g


GRAPHS = {"mlp": mlp, "stacked": stacked, "post_norm_residual": post_norm_residual, "tied": tied, "gated": gated,
          "mlp_l2_pos": lambda o, bf: mlp(o, bf, kind="l2")}


def rules(build, order, bf, opt):
    d = derive_for(build(order, bf), opt)
    return d, parameterize(d, opt)


def compare(name, build, order, opt, small=1e-4):
    try:
        d1, r1 = rules(build, order, 1.0, opt)
        d2, r2 = rules(build, order, small, opt)
    except Exception as e:      # noqa: BLE001 - report any refusal as such
        print(f"{name} order {order} {opt.name}: REFUSED {type(e).__name__}: {str(e)[:160]}")
        return 0
    bad = 0
    for label, (dx, rx), (dy, ry) in (("eps-free(bf=1)", (d1, r1), (d2, r2)), ("floor-bound(bf=1e-4)", (d2, r2), (d1, r1))):
        if not dx.eps_crossovers():
            continue
        for p, rule in rx.items():
            flagged = {f for pc in rule.past_crossover for f in pc.fields}
            for f in FIELDS:
                a, b = getattr(rule, f, None), getattr(ry[p], f, None)
                if a != b and f not in flagged:
                    bad += 1
                    print(f"  UNFLAGGED {name} order {order} {opt.name} on {label}: {p}.{f} = {a} here, {b} on the "
                          f"other branch; past_crossover flags {sorted(flagged)}")
    diffs = [(p, f) for p in r1 for f in FIELDS if getattr(r1[p], f, None) != getattr(r2[p], f, None)]
    print(f"{name} order {order} {opt.name}: crossovers bf1 {sorted(d1.eps_crossovers())} bf1e-4 "
          f"{sorted(d2.eps_crossovers())}; differing fields {diffs}; unflagged {bad}")
    return bad


if __name__ == "__main__":
    total = 0
    only = sys.argv[1:] or list(GRAPHS)
    for name in only:
        for opt in (ADAM, LION, SGD, MUON):
            for order in (-1, 1):
                total += compare(name, GRAPHS[name], order, opt)
    print("TOTAL UNFLAGGED", total)
