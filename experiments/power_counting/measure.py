"""Every scale the checker claims, measured: the models and optimizers of models.py run on real tensors.

python measure.py [-v] [case,optimizer ...] (needs numpy; default: every case). Per first-step gradient, first step
and site term: the claimed exponent beside two exponents fitted to the measured sizes, of the root mean square over
entries and draws and of the typical (median) draw's statistic a proof is in, each over all draws and in three
batches of them. A batch has its own data, fixed over its draws of the inits: the claims hold with high probability
over the inits. A claim is missed where the first fit over all draws exceeds it or, if it is proved, the second
falls short of it, by more than ``MARGIN`` (about four standard deviations of the second fit for a single Gaussian
number, six of the first). Nothing measured here is read by the calculus."""
import sys
from fractions import Fraction as Q

import numpy as np

from balance import check, derive
from calculus import DERIVATIVE, Env, single
from models import CASES, OPTS, PROGRAMS

FIXED, DRAWS, BATCHES, ENTRIES, STEPS, MARGIN, SMALL = 4, 64, 3, 5e6, 5, 0.15, 1e-3
POWER = {"abs": lambda x, k: np.abs(x) ** k, "odd": lambda x, k: np.sign(x) * np.abs(x) ** k,
         "pos": lambda x, k: (x > 0) * np.abs(x) ** k}
MAPS = {"odd": (np.tanh, lambda x: 1 - np.tanh(x) ** 2), "pos": (np.exp, np.exp)}  # normalised, exp is a softmax


class T:
    """A real tensor with named axes."""

    def __init__(self, axes, x):
        self.axes, self.x = tuple(axes), np.asarray(x, dtype=float)


class Real:
    """The evaluator's interface on real tensors: sizes n^dims, hyperparameters at a state's exponents, the data of
    ``batch`` and its ``draw`` of the inits. ``gain``: each init's base constant; ``replay``: another run's random
    arrays, in place of new ones; ``moved``: a change of the named parameters."""

    def __init__(self, dims, state, n, batch, draw, gain, moved=None, replay=None):
        self.dims, self.state, self.n, self.gain, self.moved = dims, state, n, gain, moved or {}
        self.given, self.rng = np.random.default_rng(batch), np.random.default_rng((n, batch, draw))
        self.params, self.tape, self.made, self.replay = {}, [], [], replay and iter(replay)

    def shape(self, axes):
        return tuple(round(self.n ** float(self.dims[ax])) if self.dims[ax] else FIXED for ax in axes)

    def at(self, name):
        return float(self.n) ** float(self.state[name])

    def fresh(self, make):
        self.made.append(next(self.replay) if self.replay else make())
        return self.made[-1]

    def param(self, name, axes, init=True, trained=True):
        draw = lambda: np.ones(self.shape(axes)) if init == "one" else self.rng.standard_normal(self.shape(axes))
        start = self.fresh(lambda: draw() * (self.at(f"init:{name}") * self.gain.get(name, 1) if init else 0))
        p = T(axes, start + self.moved[name] if name in self.moved else start)
        if trained:
            self.params[name] = p
        return p

    def data(self, axes=(), distinct=()):
        """Bounded entries of order one, of either sign; random slices are linearly independent."""
        shape = self.shape(axes)
        return T(axes, self.fresh(lambda: self.given.choice([-1.0, 1.0], shape) * self.given.uniform(0.5, 1.5, shape)))

    def one(self, axes=(), tag=frozenset(), size=0):
        return T(axes, np.full(self.shape(axes), (-1.0 if tag else 1.0) * float(self.n) ** float(size)))

    def hp(self, name):
        return T((), self.at(name))

    def reduce(self, X, Y, axes):
        """X times Y summed over every axis not in ``axes``, repeated along the axes neither has."""
        letter = {ax: chr(97 + i) for i, ax in enumerate(dict.fromkeys(X.axes + Y.axes))}
        spell = lambda names: "".join(letter[ax] for ax in names if ax in letter)
        x = np.einsum(f"{spell(X.axes)},{spell(Y.axes)}->{spell(axes)}", X.x, Y.x)
        return np.broadcast_to(x.reshape([n if ax in letter else 1 for ax, n in zip(axes, self.shape(axes))]),
                               self.shape(axes))

    def record(self, out, back):
        self.tape.append((out, back))
        return out

    def mul(self, A, B, summed=(), why="mul"):
        if any(ax not in A.axes + B.axes for ax in summed):
            raise ValueError(f"{why}: a sum over an axis neither factor has")
        axes = tuple(dict.fromkeys(ax for ax in A.axes + B.axes if ax not in summed))
        return self.record(T(axes, self.reduce(A, B, axes)),
                           lambda g: [(A, self.reduce(T(axes, g), B, A.axes)), (B, self.reduce(T(axes, g), A, B.axes))])

    def add(self, A, B, why="add"):
        axes, unit = (A if len(A.axes) >= len(B.axes) else B).axes, T((), 1.0)
        return self.record(T(axes, self.reduce(A, unit, axes) + self.reduce(B, unit, axes)),
                           lambda g: [(X, self.reduce(T(axes, g), unit, X.axes)) for X in (A, B)])

    def hom(self, X, k, kind="abs", why="hom"):
        k = float(Q(k))
        slope = lambda: k * POWER[DERIVATIVE[kind]](X.x, k - 1) if k else np.zeros_like(X.x)
        return self.record(T(X.axes, POWER[kind](X.x, k)), lambda g: [(X, g * slope())])

    def trans(self, X, kind="odd", why="trans"):
        f, slope = MAPS[kind]
        return self.record(T(X.axes, f(X.x)), lambda g: [(X, g * slope(X.x))])

    def own(self, X, why):
        return X

    def sum(self, X, axes, why="sum"):
        return self.mul(X, self.one(axes), axes, why)

    def total(self, X):
        return X

    def grad(self, loss):
        """Every parameter's gradient of the scalar ``loss``."""
        cot = {loss: np.ones(())}
        for out, back in reversed(self.tape):
            for inp, g in back(cot[out]) if out in cot else ():
                cot[inp] = cot.get(inp, 0) + g
        return {name: T(p.axes, cot.get(p, np.zeros_like(p.x))) for name, p in self.params.items()}


def claims(model, opt, dims, state):
    """Every claim of ``check`` as (label, claimed exponent, whether proved, where to read it off a run), the sizes
    to run at (doubling, up to the largest at which no draw passes ``ENTRIES`` entries), the axes of each tape
    tensor and, per parameter with an init, the first tape tensor made from it and that tensor's init exponent. A
    key's first entry is the statistic a proof is in: a change is attained in root mean square (0), any other claim
    in mean absolute entry (1)."""
    report, E, P = check(model, opt, dims, state), Env(dims, at=state), Env(dims, at=state, proving=True)
    E.forward(model)
    index, rows, out = {X: i for i, (X, _, _) in enumerate(E.forward_tape)}, iter(report["sites"]), []
    for name, g in P.grad(P.forward(model)).items():
        if None in g.up:
            lower = g.lo is not None and g.lo.c == single(g.up[None]).c
            out.append((f"gradient {name}", single(g.up[None]).c, lower, (1, "gradient", name)))
        out.append((f"step {name}", state[f"d:{name}"], report["onset"][name], (1, "step", name)))
    for why, X, _ in E.sites:
        for term in X.up:
            seen, got, exponent, _, proved = next(rows)
            assert (seen, got) == (why, term or "init"), (seen, got, why, term)
            first = bool(proved) and "signal" not in proved         # a signal is no claim about the first step
            out.append((f"{why}: {got}", exponent, first, (int(term is None), term, index[X])))
    firsts = {}
    for i, (X, inputs, _) in reversed(list(enumerate(E.forward_tape))):
        firsts |= {A.leaf: (i, single(X.up[None]).c) for A in inputs if A.leaf and None in A.up and None in X.up}
    top = 2 ** int(np.log2(ENTRIES) / max(float(E.size(axes)) for axes in E.draws.values()))
    return out, [top >> i for i in reversed(range(STEPS))], [X.axes for X, _, _ in E.forward_tape], firsts


def gains(model, dims, state, n, firsts):
    """Base constants, the same at every size: each init is scaled so that, at size ``n``, the first tensor made
    from it has an init part of prefactor one (root mean square its claimed power of n), under the earlier ones'
    constants. They are the checker's to leave open; these keep a small term small at the sizes measured."""
    gain = {}
    for name, (i, exponent) in sorted(firsts.items(), key=lambda item: item[1][0]):
        squares = []
        for draw in range(DRAWS, 2 * DRAWS):                        # not the draws measured
            R = Real(dims, state, n, draw % BATCHES, draw, gain)
            model(R)
            squares.append(np.mean(np.square(R.tape[i][0].x)))
        gain[name] = float(n) ** float(exponent) / float(np.sqrt(np.mean(squares)))
    return gain


def run(model, opt, dims, state, n, batch, draw, axes, gain):
    """One draw at size n: (root mean square, mean absolute entry) of the first step's gradients and updates, of each
    tape tensor, and of its change by each parameter's first step alone, to first order (a small multiple of the
    step: a proof is of the linearised change)."""
    R = Real(dims, state, n, batch, draw, gain)
    loss = model(R)
    base = [X.x for X, _ in R.tape]
    assert [X.axes for X, _ in R.tape] == axes, "the two evaluators' tapes differ"
    grads = R.grad(loss)
    steps = {name: u.x for name, u in opt(R, grads).items()}
    out = {(1, "gradient", name): g.x for name, g in grads.items()} | {(1, None, i): x for i, x in enumerate(base)}
    out |= {(1, "step", name): u for name, u in steps.items()}
    for name, u in steps.items():
        M = Real(dims, state, n, batch, draw, gain, {name: -SMALL * u}, R.made)
        model(M)
        out |= {(0, name, i): X.x - x for i, ((X, _), x) in enumerate(zip(M.tape, base))}
        M.tape.clear()                                              # a tape's closures hold its run: free it now
    R.tape.clear()
    return {key: (float(np.sqrt(np.mean(np.square(x)))), float(np.mean(np.abs(x)))) for key, x in out.items()}


def fit(ns, values):
    """Least-squares exponent of ``values`` against ``ns``; None where a value is zero."""
    return float(np.polyfit(np.log(ns), np.log(values), 1)[0]) if min(values) > 0 else None


def measure(model, opt, dims, state):
    """Per claim (label, claimed, proved, fitted exponents of the root mean square over entries and draws, fitted
    exponents of the median draw's statistic a proof is in), each fit over all draws and then per batch; and the
    sizes. No draw's zero hides the first from an upper bound; a proof is of the typical draw."""
    rows, ns, axes, firsts = claims(model, opt, dims, state)
    gain = gains(model, dims, state, ns[0], firsts)
    draws = {n: [run(model, opt, dims, state, n, batch, draw, axes, gain) for batch in range(BATCHES)
                 for draw in range(DRAWS)] for n in ns}
    spans = [slice(None), *(slice(b * DRAWS, (b + 1) * DRAWS) for b in range(BATCHES))]
    whole = lambda values: np.sqrt(np.mean(np.square(values)))
    fits = lambda key, which, stat: [fit(ns, [stat([d[key][which] for d in draws[n][span]]) for n in ns])
                                     for span in spans]
    return [(label, claimed, proved, fits(key, 0, whole), fits(key, key[0], np.median))
            for label, claimed, proved, key in rows], ns


def missed(claimed, proved, whole, typical):
    """Whether the fit over all draws exceeds the claim, or the typical draw's falls short of a proved one."""
    return (whole[0] is not None and whole[0] > float(claimed) + MARGIN) or \
        (proved and (typical[0] is None or typical[0] < float(claimed) - MARGIN))


def main():
    verbose = "-v" in sys.argv[1:]
    specs = [a for a in sys.argv[1:] if a != "-v"] or [f"{name},{opt}" for name in CASES for opt in OPTS | PROGRAMS]
    show = lambda fits: " ".join("    -" if f is None else f"{f:5.2f}" for f in fits)
    for spec in specs:
        name, opt = spec.split(",")
        (model, dims), program = CASES[name], (OPTS | PROGRAMS)[opt]
        rows, ns = measure(model, program, dims, derive(model, program, dims)[0])
        misses = [row for row in rows if missed(*row[1:])]
        print(f"{spec}: sizes {ns}; {len(rows)} claims, {sum(row[2] for row in rows)} proved; {len(misses)} missed",
              flush=True)
        for label, claimed, proved, whole, typical in rows if verbose else misses:
            print(f"   {label:28} n^{str(claimed):5} {'proved' if proved else 'upper':6}  rms {show(whole)}  "
                  f"typical {show(typical)}{'  MISSED' if missed(claimed, proved, whole, typical) else ''}")


if __name__ == "__main__":
    main()
