"""Shuffle everything that could carry an order and require the same derivation and proof; a model also written in
another program order (models.REORDERED) must give the same answer.

python order_test.py 5                    every model under sgd and adam, every program on relu, 5 runs each
python order_test.py 30 relu,adam ...     the given cases
"""
import inspect
import random
import sys
import time

import balance
import calculus
from calculus import Env
from lp import Form
from models import CASES, OPTS, PROGRAMS, REORDERED

PLAIN = (balance.problem, balance.best, balance.maximize, balance.Env, calculus.join)


def restore():
    balance.problem, balance.best, balance.maximize, balance.Env, calculus.join = PLAIN


def perturb(rng, opt):
    """Patch the solver and the evaluator for one run: (optimizer to hand in, parameter -> its random name)."""
    problem, best, maximize, _, join = PLAIN
    names = {}

    def mixed(items):
        items = list(items)
        rng.shuffle(items)
        return items

    def word():
        return "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=8))

    class Shuffled(Env):
        def param(self, name, axes, **how):
            return super().param(names.setdefault(name, word()), axes, **how)

        def mul(self, A, B, summed=(), why="mul"):
            return super().mul(*mixed((A, B)), summed, why)

        def add(self, A, B, why="add"):
            return super().add(*mixed((A, B)), why)

        def gather(self, parts):
            return super().gather(mixed(parts))

        def forward(self, model):
            loss = super().forward(model)
            self.params, self.sites = dict(mixed(self.params.items())), mixed(self.sites)
            return loss

    def alternatives(groups):
        return mixed(mixed(group) for group in groups)

    def shuffled_problem(E):
        rows, wants, ties = problem(E)
        wants = {k: mixed((label, tuple(mixed(loads))) for label, loads in v) for k, v in wants.items()}
        return mixed(rows), wants, alternatives(ties)

    def renumbered(f, rows):
        """The simplex under a random numbering of the variables and order of the constraints."""
        new = {v: word() for v in sorted({v for x in (f, *rows) for v in x.t})}
        swap = lambda x: Form(x.c, {new[v]: a for v, a in x.t.items()})
        got = maximize(swap(f), mixed(map(swap, rows)))
        return got if got is None or got == "unbounded" else (got[0], {v: got[1].get(new[v], 0) for v in new})

    source = inspect.getsource(best)
    assert source.count("stack.pop()") == 1
    space = {**vars(balance), "rng": rng, "maximize": renumbered}
    exec(source.replace("stack.pop()", "stack.pop(rng.randrange(len(stack)))"), space)
    visit = space["best"]
    space["best"] = balance.best = lambda f, rows, ors=(): visit(f, mixed(rows), alternatives(ors))
    balance.problem, balance.maximize, balance.Env = shuffled_problem, renumbered, Shuffled
    calculus.join = lambda *polys: (p := join(*polys)) and tuple(mixed(p))
    return (lambda E, grads: opt(E, dict(mixed(grads.items())))), names


def answer(model, dims, opt, names=None):
    """The state, the free unknowns and the whole report, under the original parameter names."""
    state, _, free = balance.derive(model, opt, dims)
    report = balance.check(model, opt, dims, state)

    def plain(x):
        if isinstance(x, dict):
            return {plain(k): plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, set, frozenset)):
            return sorted(map(plain, x), key=repr)
        for name, new in (names or {}).items():
            x = str(x).replace(new, name)
        return str(x)

    return plain({"state": state, "free": free, **report})


def order_test(model, dims, opt, trials, reordered=None):
    """Mismatching runs: (seed, what differs); seed "program" for the model written in another order."""
    restore()
    want, bad = answer(model, dims, opt), []
    if reordered:
        got = answer(*reordered, opt)
        bad += [("program", {k: (want[k], got[k]) for k in want if want[k] != got[k]})] * (got != want)
    for trial in range(trials):
        wrapped, names = perturb(random.Random(trial), opt)
        try:
            got = answer(model, dims, wrapped, names)
            differs = {k: (want[k], got[k]) for k in want if want[k] != got[k]}
        except ValueError as error:
            differs = {"raised": repr(error)}
        finally:
            restore()
        if differs:
            bad.append((trial, differs))
    return bad


if __name__ == "__main__":
    every = [f"{name},{opt}" for opt in ("sgd", "adam") for name in CASES] + [f"relu,{opt}" for opt in PROGRAMS]
    trials, specs = int(sys.argv[1]), sys.argv[2:] or every
    failed = False
    for spec in specs:
        name, opt = spec.split(",")
        start = time.time()
        bad = order_test(*CASES[name], (OPTS | PROGRAMS)[opt], trials, REORDERED.get(name))
        print(f"{spec:24} perturbations {trials:3}  mismatches {len(bad)}  ({time.time() - start:.0f}s)", flush=True)
        for trial, differs in bad[:2]:
            print(f"   seed {trial}: {str(differs)[:900]}", flush=True)
        failed |= bool(bad)
    sys.exit(failed)
