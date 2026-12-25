"""F4: an imposed residual factor below the derived one leaves every block's write vanishing; nothing reports it.

stream + scale * W2 relu(W1 norm(stream)), depth L. Derived: scale = L^-1. Imposed L^-3 n^-1: the L writes sum to at
most L * L^-3 n^-1 * Theta(1) -> 0, so W1 and W2 never move the output (the stack is lazy in depth and width)."""
import warnings

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, Mono, derive_for

warnings.simplefilter("ignore")


def resnet(scale, freeze_start):
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    X = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.act(g.linear(g.norm(X, "ln", gain=False), d, "W1"), "relu")
    out = g.residual(X, g.linear(h, d, "W2"), "res", scale=scale)
    g.loss(g.linear(g.norm(out, "lnf", gain=False), vocab, "head"), CROSS_ENTROPY)
    if freeze_start:
        g.freeze("embed")
    return g


for freeze_start in (False, True):
    for scale in (None, Mono.of(depth=-3, width=-1)):
        try:
            d = derive_for(resnet(scale, freeze_start), ADAM)
        except Exception as error:
            print(f"scale={scale} frozen embed={freeze_start}: refused ({str(error)[:150]})")
            continue
        lazy = [s.name for s in d.stated if "lazy" in s.name and ("res" in s.name or "stream" in s.name)]
        print(f"scale={scale} frozen embed={freeze_start}: got lr W1={d.params['W1'].mu} W2={d.params['W2'].mu} "
              f"delta[res]={d.delta['res']} delta[lnf]={d.delta['lnf']} lazy={d.lazy()} issues={d.issues} "
              f"stream statements={lazy}")
print("expected at the imposed scale: delta[res] = L^-2 n^-1 with a frozen start, and a lazy / unmet report or a "
      "refusal naming W1 and W2 (as `imposed scale cannot be honoured` does for an infeasible one)")
