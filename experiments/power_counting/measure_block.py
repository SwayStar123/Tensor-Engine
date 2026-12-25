"""The transformer block's first-step gradients, measured on an independent torch block at the derived table.

Run with an interpreter that has torch: python measure_block.py [sizes ...]. Per parameter: the calculus's upper and
lower exponent of the first step's gradient (lower: "-" where unproved), beside the exponents of n fitted to the RMS
and to the mean absolute entry (each the median over draws, in three disjoint batches of draws)."""
import math
import sys

import torch

from balance import derive
from calculus import Env, single
from models import CASES, OPTS

KEYS, INPUT, DRAWS = 4, 8, 12


def claims(model, dims, state):
    """Per parameter, the upper and (where proved) lower exponent of the first step's gradient."""
    E = Env(dims, at=state, proving=True)
    grads = E.grad(E.forward(model))
    return {name: (single(g.up[None]).c, None if g.lo is None else g.lo.c) for name, g in grads.items()}


def norm(x, gain):
    """x / rms(x) over the width (the first axis), times a gain."""
    return x / x.pow(2).mean(0, keepdim=True).sqrt() * gain.reshape(-1, *[1] * (x.dim() - 1))


def gradients(n, seed, state, xs, xq):
    """(mean |g|, RMS g) per parameter of ``models.block`` at width n, drawn at the table's init exponents."""
    gen = torch.Generator().manual_seed(seed)
    size = lambda name: float(n) ** float(state[f"init:{name}"])
    draw = lambda name, *shape: (torch.randn(shape, generator=gen) * size(name)).requires_grad_()
    p = {name: draw(name, n, n) for name in ("Wq", "Wk", "Wv", "Wo", "W1", "W2")}
    p |= {"E": draw("E", n, INPUT), "w": draw("w", n)}
    p |= {name: torch.full((n,), size(name), requires_grad=True) for name in ("g1", "g2")}
    x = p["E"] @ xq
    keys = norm(p["E"] @ xs.T, p["g1"])
    logits = (p["Wq"] @ norm(x, p["g1"])) @ (p["Wk"] @ keys) * float(n) ** float(state["scale"])
    x = x + p["Wo"] @ ((p["Wv"] @ keys) @ torch.softmax(logits, 0))
    x = x + p["W2"] @ torch.relu(p["W1"] @ norm(x, p["g2"]))
    ((p["w"] @ x + 1) ** 2).backward()
    return {name: (t.grad.abs().mean().item(), t.grad.pow(2).mean().sqrt().item()) for name, t in p.items()}


def slope(sizes, values):
    """Least-squares exponent of ``values`` against ``sizes``."""
    xs, ys = [math.log(n) for n in sizes], [math.log(v) for v in values]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    sizes = [int(a) for a in sys.argv[1:]] or [128, 256, 512, 1024, 2048]
    model, dims = CASES["block"]
    state, _, _ = derive(model, OPTS["adam"], dims)
    gen = torch.Generator().manual_seed(0)
    xs, xq = torch.randn(KEYS, INPUT, generator=gen).sign(), torch.randn(INPUT, generator=gen).sign()
    runs = {(batch, n): [gradients(n, 100000 * batch + 100 * r + n, state, xs, xq) for r in range(DRAWS)]
            for batch in range(3) for n in sizes}
    median = lambda values: sorted(values)[len(values) // 2]
    fit = lambda name, which, batch: slope(sizes, [median([run[name][which] for run in runs[batch, n]]) for n in sizes])
    print(f"{'':4} {'upper':>6} {'lower':>6}   {'fitted RMS':^22}   {'fitted mean |g|':^22}")
    for name, (up, lo) in claims(model, dims, state).items():
        rms, mean = ("  ".join(f"{fit(name, which, batch):6.2f}" for batch in range(3)) for which in (1, 0))
        print(f"{name:4} {str(up):>6} {'-' if lo is None else str(lo):>6}   {rms}   {mean}")


if __name__ == "__main__":
    main()
