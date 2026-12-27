"""The checker's first-step claims, measured: the models and optimizers of models.py run on real tensors.

python measure.py [-v] [case,optimizer[,init=x ...] ...] (needs numpy; default: every case; exit status 1 on a miss;
``init=x`` scales that init's base constant, which the checker leaves open). Per first-step gradient, first step and
site term: the claimed exponent beside two exponents fitted to the measured sizes, of the root mean square over entries
and draws and of the typical (median) draw's statistic a proof is in, each over all draws and in three batches of them.
A batch has its own data, fixed over its draws of the inits: the claims hold with high probability over the inits. A
claim is missed where a fit of the first kind exceeds it or, if it is proved at the first step, one of the second falls
short of it: by more than ``MARGIN`` over all draws (about four standard deviations of the second fit for a single
Gaussian number, six of the first), by as many standard deviations in a batch; and where a fit is not finite. A
gradient, a site's value or any tensor's change by a parameter that the checker does not list is missed unless it is
exactly zero. A change is the linearised one, pushed along the tape; per case the derivatives are checked against a
finite difference of the model run again.

Not measured: a later step; two parameters' steps at once; the lower half of a proof that rests on a loss signal
(it says nothing of the first step; counted); a bound on a term that is exactly zero at the first step (counted);
the value of a tensor no parameter moves. A fit over five doubling sizes cannot see a larger term whose constant
keeps it small at those sizes, and a proof the checker loses is no miss: the claims left unproved that the first
step attains are counted. Nothing measured here is read by the calculus."""
import sys
from fractions import Fraction as Q

import numpy as np

from balance import check, derive
from calculus import DERIVATIVE, MAPS, Env, single
from models import CASES, OPTS, PROGRAMS, SLOW

KINDS = {False: "upper", True: "proved"}
FIXED, DRAWS, BATCHES, ENTRIES, STEPS, MARGIN = 4, 64, 3, 5e6, 5, 0.15
SMALL, CLOSE, ROUNDING = 1e-6, 1e-4, 1e-7       # a finite difference: its step, its agreement, the loss's rounding
POWER = {"abs": lambda x, k: np.abs(x) ** k, "odd": lambda x, k: np.sign(x) * np.abs(x) ** k,
         "pos": lambda x, k: (x > 0) * np.abs(x) ** k}
REAL = {"tanh": (np.tanh, lambda x: 1 - np.tanh(x) ** 2), "exp": (np.exp, np.exp),
        "softsign": (lambda x: x / (1 + np.abs(x)), lambda x: (1 + np.abs(x)) ** -2),
        "isru": (lambda x: x / np.sqrt(1 + x * x), lambda x: (1 + x * x) ** -1.5),
        "sigmoid": (lambda x: 1 / (1 + np.exp(-x)), lambda x: 1 / (2 + np.exp(x) + np.exp(-x)))}
assert REAL.keys() == MAPS.keys()


class T:
    """A real tensor with named axes."""

    def __init__(self, axes, x):
        self.axes, self.x = tuple(axes), np.asarray(x, dtype=float)


class Real:
    """The evaluator's interface on real tensors: sizes n^dims, hyperparameters at a state's exponents, the data of
    ``batch`` and its ``draw`` of the inits. ``gain``: each init's base constant; ``moved``: a change of the named
    parameters. The tape holds, per tensor, each input with the tensor its change is multiplied by; ``view`` the
    tensors of the calculus's tape, a step of a scan's at every slice."""

    def __init__(self, dims, state, n, batch, draw, gain, moved=None):
        self.dims, self.state, self.n, self.gain, self.moved = dims, state, n, gain, moved or {}
        self.given, self.rng = np.random.default_rng(batch), np.random.default_rng((n, batch, draw))
        self.params, self.tape, self.view, self.position = {}, [], [], {}

    def shape(self, axes):
        return tuple(round(self.n ** float(self.dims[ax])) if self.dims[ax] else FIXED for ax in axes)

    def at(self, name):
        return float(self.n) ** float(self.state[name])

    def param(self, name, axes, init=True, trained=True):
        start = np.ones(self.shape(axes)) if init == "one" else self.rng.standard_normal(self.shape(axes))
        size = self.at(f"init:{name}") * self.gain.get(name, 1) if init else 0
        p = T(axes, start * size + self.moved.get(name, 0))
        if trained:
            self.params[name] = p
        return p

    def data(self, axes=(), distinct=()):
        """Bounded entries of order one, of either sign; random slices are linearly independent."""
        shape = self.shape(axes)
        return T(axes, self.given.choice([-1.0, 1.0], shape) * self.given.uniform(0.5, 1.5, shape))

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

    def clear(self):
        self.tape.clear()
        self.view.clear()

    def record(self, axes, x, partials, seen=True):
        self.tape.append((T(axes, x), partials))
        if seen:
            self.view.append([self.tape[-1][0]])
        return self.tape[-1][0]

    def mul(self, A, B, summed=(), why="mul"):
        if any(ax not in A.axes + B.axes for ax in summed):
            raise ValueError(f"{why}: a sum over an axis neither factor has")
        axes = tuple(dict.fromkeys(ax for ax in A.axes + B.axes if ax not in summed))
        return self.record(axes, self.reduce(A, B, axes), [(A, B), (B, A)])

    def add(self, A, B, why="add"):
        axes, unit = (A if len(A.axes) >= len(B.axes) else B).axes, T((), 1.0)
        return self.record(axes, self.reduce(A, unit, axes) + self.reduce(B, unit, axes), [(A, unit), (B, unit)])

    def hom(self, X, k, kind="abs", why="hom"):
        k = float(Q(k))
        with np.errstate(divide="ignore", invalid="ignore"):        # a slope at zero may be infinite, used or not
            slope = k * POWER[DERIVATIVE[kind]](X.x, k - 1) if k else np.zeros_like(X.x)
        return self.record(X.axes, POWER[kind](X.x, k), [(X, T(X.axes, slope))])

    def trans(self, X, name, why=None):
        f, slope = REAL[name]
        return self.record(X.axes, f(X.x), [(X, T(X.axes, slope(X.x)))])

    def own(self, X, why):
        return X

    def sum(self, X, axes, why="sum"):
        return self.mul(X, self.one(axes), axes, why)

    def rename(self, X, old, new, why="rename"):
        same = np.eye(self.shape((old,))[0])
        return self.record(tuple(new if ax == old else ax for ax in X.axes), X.x, [(X, T((old, new), same))])

    def slice(self, P, axis):
        pick = np.eye(self.shape((axis,))[0])[self.position[axis]]
        x = np.take(P.x, self.position[axis], P.axes.index(axis))
        return self.record(tuple(ax for ax in P.axes if ax != axis), x, [(P, T((axis,), pick))], seen=False)

    def scan(self, x0, step, axis, why="scan"):
        """x0 plus each slice's step in turn; the step's tensors at every slice are one tensor of the view."""
        S, start, unit, count = x0, len(self.view), T((), 1.0), None
        for at in range(self.shape((axis,))[0]):
            self.position[axis] = at
            self.view.append([S])                                   # the stream a step reads
            D = step(self, S)
            count = count or len(self.view) - start                 # the step's tensors at the first slice
            for i, Xs in enumerate(self.view[start + count:]):
                self.view[start + i] += Xs
            del self.view[start + count:]
            S = self.record(S.axes, S.x + self.reduce(D, unit, S.axes), [(S, unit), (D, unit)], seen=False)
        layers = self.record(x0.axes, S.x - x0.x, [(S, unit), (x0, T((), -1.0))])
        return self.add(x0, layers, why)

    def total(self, X):
        return X

    def grad(self, loss):
        """Every parameter's gradient of the scalar ``loss``."""
        cot = {loss: np.ones(())}
        for out, partials in reversed(self.tape):
            for X, other in partials if out in cot else ():
                cot[X] = cot.get(X, 0) + self.reduce(T(out.axes, cot[out]), other, X.axes)
        return {name: T(p.axes, cot[p]) for name, p in self.params.items()}

    def push(self, moved, tape):
        """The change, to first order, of each tensor of ``tape`` that the changes ``moved`` of leaves reach."""
        change = dict(moved)
        for out, partials in tape:
            parts = [self.reduce(T(X.axes, change[X]), other, out.axes) for X, other in partials if X in change]
            if parts:
                change[out] = sum(parts)
        return change


def stacked(arrays):
    """The entries of a tensor of the view: at every slice of a scan's step, or one."""
    return np.concatenate([np.ravel(x) for x in arrays])


def claims(model, opt, dims, state):
    """Every claim of ``check`` as (label, claimed exponent, kind, where to read it off a run), the sizes to run at
    (doubling, up to the largest at which no draw passes ``ENTRIES`` entries), per tape tensor its axes and its
    name if it is a site and, per parameter with an init, the first tape tensor made from it and that tensor's
    init exponent. Kinds: "proved" at the first step, proved on a "signal", or an "upper" bound only. A key's first
    entry is the statistic a proof is in: a change is attained in root mean square (0), any other claim in mean
    absolute entry (1)."""
    report, E, P = check(model, opt, dims, state), Env(dims, at=state), Env(dims, at=state, proving=True)
    E.forward(model)
    index, rows, out = {X: i for i, (X, _, _) in enumerate(E.forward_tape)}, iter(report["sites"]), []
    for name, g in P.grad(P.forward(model)).items():
        if None in g.up:
            lower = g.lo is not None and g.lo.c == single(g.up[None]).c
            out.append((f"gradient {name}", single(g.up[None]).c, KINDS[lower], (1, "gradient", name)))
        out.append((f"step {name}", state[f"d:{name}"], KINDS[report["onset"][name]], (1, "step", name)))
    for why, X, _ in E.sites:
        for term in X.up:
            seen, got, exponent, _, proved = next(rows)
            assert (seen, got) == (why, term or "init"), (seen, got, why, term)
            kind = "signal" if proved and "signal" in proved else KINDS[bool(proved)]   # a signal: no first-step claim
            out.append((f"{why}: {got}", exponent, kind, (int(term is None), term, index[X])))
    assert next(rows, None) is None, "a site of the checker is not measured"
    firsts, sites = {}, {index[X]: why for why, X, _ in E.sites}
    for i, (X, inputs, _) in reversed(list(enumerate(E.forward_tape))):
        firsts |= {E.slices[A.leaf].leaf if A.leaf in E.slices else A.leaf: (i, single(X.up[None]).c) for A in inputs
                   if A.leaf and None in A.up and None in X.up}
    top = 2 ** int(np.log2(ENTRIES) / max(float(E.size(axes)) for axes in E.draws.values()))
    tape = [(X.axes, sites.get(i)) for i, (X, _, _) in enumerate(E.forward_tape)]
    return out, [top >> i for i in reversed(range(STEPS))], tape, firsts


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
            squares.append(np.mean(np.square(stacked(X.x for X in R.view[i]))))
        gain[name] = float(n) ** float(exponent) / float(np.sqrt(np.mean(squares)))
    return gain


def run(model, opt, dims, state, n, batch, draw, axes, gain):
    """One draw at size n: (root mean square, mean absolute entry) of the first step's gradients and updates, of each
    tape tensor, and of its change by each parameter's first step alone, to first order (a proof is of the
    linearised change)."""
    R = Real(dims, state, n, batch, draw, gain)
    loss, view = model(R), R.view[:]
    assert [Xs[0].axes for Xs in view] == axes, "the two evaluators' tapes differ"
    grads = R.grad(loss)
    steps = {name: u.x for name, u in opt(R, grads).items()}
    size = lambda x: (float(np.sqrt(np.mean(np.square(x)))), float(np.mean(np.abs(x))))
    out = {(1, "gradient", name): size(g.x) for name, g in grads.items()}
    out |= {(1, "step", name): size(u) for name, u in steps.items()}
    out |= {(1, None, i): size(stacked(X.x for X in Xs)) for i, Xs in enumerate(view)}
    for name, u in steps.items():
        change = R.push({R.params[name]: -u}, R.tape)
        out |= {(0, name, i): size(stacked(change.get(X, np.zeros_like(X.x)) for X in Xs)) for i, Xs in enumerate(view)}
    return out


def agree(model, opt, dims, state, n, gain):
    """Whether the loss's change by each parameter's step is the same three ways: the gradient's pairing with the
    step, the change pushed along the tape, and a central difference of the model run again. In most of three
    draws: a kink crossed in one of them is no fault."""
    votes = {}
    for batch in range(BATCHES):
        R = Real(dims, state, n, batch, 0, gain)
        loss, tape = model(R), R.tape[:]
        grads = R.grad(loss)
        for name, u in opt(R, grads).items():
            ends = [float(model(Real(dims, state, n, batch, 0, gain, {name: step * u.x})).x)
                    for step in (-SMALL, SMALL)]
            pushed = R.push({R.params[name]: -u.x}, tape).get(loss, 0.0)
            three = [-float(np.sum(grads[name].x * u.x)), float(pushed), (ends[0] - ends[1]) / (2 * SMALL)]
            slack = CLOSE * max(map(abs, three)) + ROUNDING * abs(float(loss.x))
            votes[name] = votes.get(name, 0) + (not max(three) - min(three) > slack)
    return all(2 * count > BATCHES for count in votes.values())


def fit(ns, values):
    """Least-squares exponent of ``values`` against ``ns``; None unless every value is positive and finite."""
    fine = np.all(np.isfinite(values)) and min(values) > 0
    return float(np.polyfit(np.log(ns), np.log(values), 1)[0]) if fine else None


def measure(model, opt, dims, state, scale=()):
    """Per claim (label, claimed, kind, fitted exponents of the root mean square over entries and draws, fitted
    exponents of the median draw's statistic a proof is in, whether every draw is exactly zero), each fit over all
    draws and then per batch; then the same per term no claim lists that is not zero (kind "none"); the sizes; and
    how many terms no claim lists. No draw's zero hides the first fit from an upper bound; a proof is of the
    typical draw. ``scale``: (init, factor) pairs on the base constants."""
    rows, ns, tape, firsts = claims(model, opt, dims, state)
    gain, axes = gains(model, dims, state, ns[0], firsts), [axes for axes, _ in tape]
    gain |= {name: gain[name] * factor for name, factor in scale}
    assert agree(model, opt, dims, state, ns[0], gain), "the derivatives are not the model's finite differences"
    draws = {n: [run(model, opt, dims, state, n, batch, draw, axes, gain) for batch in range(BATCHES)
                 for draw in range(DRAWS)] for n in ns}
    spans = [slice(None), *(slice(b * DRAWS, (b + 1) * DRAWS) for b in range(BATCHES))]
    pooled = lambda values: np.sqrt(np.mean(np.square(values)))
    fits = lambda key, which, stat: [fit(ns, [stat([d[key][which] for d in draws[n][span]]) for n in ns])
                                     for span in spans]
    zero = lambda key: not any(d[key][0] for n in ns for d in draws[n])
    listed = {key for *_, key in rows}
    unlisted = [key for key in draws[ns[0]][0] if key not in listed and (key[1] is not None or tape[key[2]][1])]
    name = lambda key: (f"gradient {key[2]}" if key[1] == "gradient" else
                        f"{tape[key[2]][1] or f'tensor {key[2]}'}: {key[1] or 'init'}")
    rows += [(name(key), None, "none", key) for key in unlisted if not zero(key)]
    return [(label, claimed, kind, fits(key, 0, pooled), fits(key, key[0], np.median), zero(key))
            for label, claimed, kind, key in rows], ns, len(unlisted)


def missed(claimed, kind, whole, typical, zero):
    """Whether a term no claim lists is not zero, a fit of the root mean square exceeds the claim or one of the
    typical draw falls short of a claim proved at the first step (a batch has a third of the draws: its margin is
    wider by sqrt(3)), or such a fit is missing."""
    if kind == "none" or zero:
        return kind in ("none", "proved")
    margins = [MARGIN, *[MARGIN * BATCHES ** 0.5] * BATCHES]
    over = any(w is None or w > float(claimed) + m for w, m in zip(whole, margins))
    return over or kind == "proved" and any(t is None or t < float(claimed) - m for t, m in zip(typical, margins))


def main():
    verbose, failed = "-v" in sys.argv[1:], False
    specs = [a for a in sys.argv[1:] if a != "-v"] or [f"{name},{opt}" for name in CASES for opt in OPTS | PROGRAMS]
    show = lambda fits: " ".join("    -" if f is None else f"{f:5.2f}" for f in fits)
    for spec in specs:
        name, opt, *scale = spec.split(",")
        (model, dims), program = (CASES | SLOW)[name], (OPTS | PROGRAMS)[opt]
        rows, ns, unlisted = measure(model, program, dims, derive(model, program, dims)[0],
                                     [(init, float(x)) for init, x in (flag.split("=") for flag in scale)])
        misses, count = [row for row in rows if missed(*row[1:])], lambda kind: sum(row[2] == kind for row in rows)
        open_ = [(claimed, whole[0], zero) for _, claimed, kind, whole, _, zero in rows if kind in ("upper", "signal")]
        attained = sum(not zero and fitted is not None and fitted > float(claimed) - MARGIN
                       for claimed, fitted, zero in open_)
        print(f"{spec}: sizes {ns}; {len(rows) - count('none')} claims: {count('proved')} proved at the first step; "
              f"of the rest {attained} attained, {sum(zero for *_, zero in open_)} zero at the first step, "
              f"{count('signal')} proved on a signal; {unlisted} unlisted terms, {count('none')} not zero; "
              f"{len(misses)} missed", flush=True)
        for label, claimed, kind, whole, typical, zero in rows if verbose else misses:
            print(f"   {label:28} n^{str(claimed):5} {kind:6}  rms {show(whole)}  typical {show(typical)}"
                  f"{'  MISSED' if missed(claimed, kind, whole, typical, zero) else ''}")
        failed |= bool(misses)
    sys.exit(failed)


if __name__ == "__main__":
    main()
