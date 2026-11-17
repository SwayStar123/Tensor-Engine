"""Random op soups: recipes built from single `Graph` builders applied to random live tensors, with no architecture.

Where `graphs.random_recipe` composes motifs (an MLP, attention, a trunk), a soup applies one builder at a time to a
pool of live tensors whose dims it tracks, so the interactions between ops (a copy axis read by a linear or a bias, a
dim repeated in one tensor, a permuted axis, a mean of an activation of data, a depth-tied product) arise unplanned.
How each builder is called validly is fuzzer data; nothing here is engine knowledge.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from fractions import Fraction

from tensor_engine import Mono
from tensor_engine.exponents import ONE

from .graphs import ACTIVATIONS, DimRef, Recipe, Value, Writer, consumes, replay, replay_steps, tied
from .shrink import kept, signatures

MAX_EXPONENT = 2        # the most width growth a tensor or a weight may carry, so execution stays cheap
MAX_RANK = 4
MAX_LOSSES = 4
KINDS = ("rms", "layer", "l2")


@dataclass(frozen=True)
class _T:
    """A live tensor: its value, dims, and whether its physical layout is (batch, positions, *dims)."""
    v: Value
    dims: tuple
    laid: bool = False


class _Soup:
    def __init__(self, rng: random.Random, widths: tuple[int, ...]):
        self.rng, self.w = rng, Writer(rng)
        self.exps: dict[str, Fraction] = {}
        self.grow, self.fixed, self.exact = [], [], []
        self.merged: dict[str, tuple] = {}      # product dim -> the pair it merges
        self.pool: list[_T] = []
        self.one: DimRef | None = None
        self.tie = self.reduced = False     # a depth-tied stream; a position reduction (it changes the count)
        self.dim("d", rng.choice(widths), 1, self.grow)
        for stem, extra in (("g", 0.6), ("r", 0.25)):
            if self.p(extra):
                self.dim(stem, rng.choice((4, 8, 16)), 1 if stem == "g" else Fraction(1, 2), self.grow)
        for _ in range(self.rng.randint(1, 2)):
            self.dim("f", rng.randint(1, 4), 0, self.fixed)
        if self.p(0.4):
            self.dim("e", rng.randint(2, 4), 0, self.exact, exact=True)

    def p(self, probability: float) -> bool:
        return self.rng.random() < probability

    def dim(self, stem: str, base: int | None, exponent, into: list, exact: bool = False, of: tuple = ()) -> DimRef:
        d = self.w.dim(stem, base, exact=exact, of=of, **({"width": exponent} if exponent else {}))
        self.exps[d.name] = Fraction(exponent)
        into.append(d)
        return d

    def growth(self, dims: tuple) -> Fraction:
        return sum((self.exps[d.name] for d in dims), Fraction(0))

    def fits(self, *dims: tuple) -> bool:
        return all(self.growth(d) <= MAX_EXPONENT and len(d) <= MAX_RANK for d in dims)

    # ----- the pool
    def add(self, v: Value, dims: tuple, laid: bool = False) -> _T:
        t = _T(v, dims, laid)
        self.pool.append(t)
        return t

    def keyed(self, x: _T) -> bool:
        """Whether ``x`` has a key axis (`Tensor.keyed`: a pairwise contraction's scores and what keeps them), read off
        the recipe so far: a softmax reads one, a stream, its update and a contract's operands must have none."""
        return replay_steps(Recipe(tuple(self.w.dims), tuple(self.w.steps)))[1][x.v.index].keyed

    def pick(self, keep=lambda t: True) -> _T | None:
        """A live tensor satisfying ``keep``, the recent ones likelier."""
        options = [(t, i + 1) for i, t in enumerate(self.pool) if keep(t)]
        if not options:
            return None
        return self.rng.choices([t for t, _ in options], [weight for _, weight in options])[0]

    def suffix(self, x: _T, minimum: int = 1) -> tuple:
        return x.dims[len(x.dims) - self.rng.randint(minimum, len(x.dims)):]

    def some_dim(self, x: _T) -> DimRef:
        r = self.rng.random()
        if r < 0.15:
            return self.rng.choice(x.dims)
        if r < 0.6 or not self.fixed:
            return self.rng.choice(self.grow)
        return self.rng.choice(self.fixed + self.exact)

    # ----- helpers: each appends steps for one op on a given tensor and returns its output, or None if inapplicable
    def linear(self, x: _T, out: tuple | None = None, over: tuple | None = None, laid: bool | None = None) -> _T | None:
        out = out or tuple(self.some_dim(x) for _ in range(2 if self.p(0.25) else 1))
        over = over or (x.dims if self.p(0.7) else self.suffix(x))
        result = x.dims[:len(x.dims) - len(over)] + out
        if not self.fits(result, out + over):
            return None
        kw = {"zero_init": True} if self.p(0.05) else {}
        if over != x.dims:
            kw["over"] = over
        laid = self.p(0.7) if laid is None else laid
        if laid:
            kw["layout"] = ("batch", ONE, *result)
        return self.add(self.w("linear", x.v, out, self.w.name("W"), **kw), result, laid)

    def partner(self, x: _T) -> _T | None:
        """A tensor of x's dims: x itself, another, or a fresh map of x."""
        same = [t for t in self.pool if t.dims == x.dims]
        if self.p(0.3):
            return x
        if len(same) > 1 and self.p(0.5):
            return self.rng.choice(same)
        return self.linear(x, x.dims, x.dims)

    def merge(self, a: DimRef, b: DimRef) -> DimRef:
        for m, pair in self.merged.items():
            if pair == (a, b):
                return DimRef(m)
        exponent = self.exps[a.name] + self.exps[b.name]
        m = self.dim("m", None, exponent, self.grow if exponent else self.fixed, of=("prod", a, b))
        self.merged[m.name] = (a, b)
        return m

    def ones(self) -> list[DimRef]:
        return [d for d in self.fixed if self.w.bases[d.name] == 1]

    # ----- builders: each picks its operand from the pool and appends the op
    def b_linear(self) -> _T | None:
        return self.linear(self.pick())

    def b_bias(self, x: _T | None = None) -> _T:
        if x is None:
            wide = self.pick(lambda t: len(t.dims) >= 2) if self.p(0.5) else None
            x = wide or self.pick()
        broadcast = len(x.dims) >= 2 and self.p(0.5)        # along leading axes of its input
        dims = x.dims[self.rng.randint(1, len(x.dims) - 1):] if broadcast else self.suffix(x)
        kw = {"dims": dims} if dims != x.dims else {}
        return self.summed(self.add(self.w("bias", x.v, self.w.name("b"), zero_init=self.p(0.3), **kw), x.dims, x.laid))

    def b_act(self, x: _T | None = None) -> _T:
        x = x or self.pick()
        fn = "relu" if self.p(0.25) else self.rng.choice(ACTIVATIONS)
        return self.summed(self.add(self.w.act(x.v, fn), x.dims, x.laid))

    def b_mul(self) -> _T | None:
        x = self.pick()
        if self.p(0.25):
            return self.add(self.w("mul", x.v, x.v, self.w.name("sq")), x.dims)
        other = self.partner(x)
        if other is not None and self.p(0.4):     # a gate
            other = self.add(self.w.act(other.v, "sigmoid"), other.dims)
        return None if other is None else self.add(self.w("mul", x.v, other.v, self.w.name("mul")), x.dims)

    def b_add(self) -> _T | None:
        x = self.pick()
        other = self.partner(x)
        return None if other is None else self.add(self.w("add", x.v, other.v, self.w.name("add")), x.dims)

    def b_norm(self, x: _T | None = None, over: tuple = ()) -> _T:
        x = x or self.pick()
        over = over or self.suffix(x)
        kw = {"over": over, "kind": self.rng.choice(KINDS), "gain": self.p(0.6)}
        if kw["gain"] and self.p(0.5):
            kw["gain_dims"] = over[len(over) - self.rng.randint(1, len(over)):]
        return self.summed(self.add(self.w("norm", x.v, self.w.name("ln"), **kw), x.dims, x.laid))

    def summed(self, y: _T) -> _T:
        """``y``, sometimes also reduced at once over one of its axes (a growing one likelier), where laid out."""
        if y.laid and self.p(0.3):
            growing = [i for i, d in enumerate(y.dims) if self.exps[d.name]]
            self.reduce(y, self.rng.choice(growing) if growing and self.p(0.7) else self.rng.randrange(len(y.dims)))
        return y

    def b_gain(self) -> _T:
        x = self.pick()
        dims = x.dims[len(x.dims) - self.rng.randint(0, len(x.dims)):]
        return self.add(self.w("gain", x.v, self.w.name("g"), dims), x.dims, x.laid)

    def b_scale(self) -> _T:
        x = self.pick()
        if self.p(0.5):
            y = self.w("scale", x.v, None, self.w.name("s"), free_axes=("width",))
        else:
            y = self.w("scale", x.v, ONE, self.w.name("s"))
        return self.add(y, x.dims, x.laid)

    def b_stop_gradient(self) -> _T:
        x = self.pick()
        return self.add(self.w("stop_gradient", x.v, self.w.name("detached")), x.dims, x.laid)

    def b_reshape(self) -> _T | None:
        kind = self.rng.choice(("merge", "split", "permute", "permute"))
        x = self.pick(lambda t: len(t.dims) >= 2 and (t.laid or kind != "permute"))
        if x is None:
            return None
        if kind == "merge" and all(self.exps[d.name].denominator == 1 for d in x.dims[-2:]):
            dims = x.dims[:-2] + (self.merge(*x.dims[-2:]),)
        elif kind == "split" and (merged := [i for i, d in enumerate(x.dims) if d.name in self.merged]):
            i = self.rng.choice(merged)
            dims = x.dims[:i] + self.merged[x.dims[i].name] + x.dims[i + 1:]
        elif kind == "permute":
            perm = list(range(len(x.dims)))
            self.rng.shuffle(perm)
            dims = tuple(x.dims[i] for i in perm)
            order = (0, 1, *(2 + i for i in perm))
            return self.add(self.w("reshape", x.v, dims, self.w.name("perm"), order=order), dims, True)
        else:
            return None
        if not self.fits(dims):
            return None
        return self.add(self.w("reshape", x.v, dims, self.w.name("reshape")), dims)

    def b_expand(self) -> _T | None:
        x = self.pick()
        ones = [i for i, d in enumerate(x.dims) if d in self.ones()]
        if ones and self.p(0.3):        # an axis repeated to a larger extent
            i = self.rng.choice(ones)
            dims = x.dims[:i] + (self.rng.choice(self.fixed + self.exact),) + x.dims[i + 1:]
            return self.add(self.w("expand", x.v, dims, self.w.name("rep"), new=()), dims)
        at = self.rng.randint(0, len(x.dims))
        copies = self.rng.choice(self.grow + list(x.dims)) if self.p(0.7) else self.rng.choice(self.fixed + self.exact)
        dims = x.dims[:at] + (copies,) + x.dims[at:]
        if not self.fits(dims):
            return None
        y = self.add(self.w("expand", x.v, dims, self.w.name("copies"), new=(at,)), dims)
        if self.exps[copies.name] and self.p(0.6):      # a map of each copy, then a reduction over the copies
            own = dims[at + 1:]         # each copy's own dims; its fixed trailing ones a head
            head = own[len(own) - next((k for k, d in enumerate(reversed(own)) if self.exps[d.name]), len(own)):]
            if head and self.p(0.5):    # a per-head norm of the copies
                y = self.b_norm(y, head)
            elif self.p(0.4):           # another elementwise op of them
                y = getattr(self, "b_" + self.rng.choice(("act", "bias", "norm")))(y)
            mapped = self.linear(y, None, dims[at + 1:] or None, laid=True)
            if mapped is not None and mapped.dims[at:at + 1] == (copies,) and self.p(0.6):
                self.reduce(mapped, at)
        return y

    def b_contract(self) -> _T | None:
        x = self.pick(lambda t: len(t.dims) >= 2)
        if x is None:
            return None
        over = x.dims[len(x.dims) - self.rng.randint(1, len(x.dims) - 1):]
        q = x if self.p(0.4) else self.linear(x, x.dims, x.dims)
        k = x if q is x and self.p(0.5) else self.partner(x) if self.p(0.3) else self.linear(x, x.dims, x.dims)
        if q is None or k is None or self.keyed(q) or self.keyed(k):
            return None
        scale = {"scale": None, "free_axes": ("width",)} if self.p(0.5) else {}
        dims = x.dims[:len(x.dims) - len(over)]
        return self.add(self.w("contract", q.v, k.v, over, self.w.name("scores"), **scale), dims)

    def b_softmax(self) -> _T | None:
        x, mask = self.pick(), self.rng.choice(("causal", "none"))
        if not self.keyed(x):
            return None
        return self.add(self.w("softmax", x.v, self.w.name("probs"), mask=mask), x.dims)

    def b_feature_softmax(self) -> _T | None:
        x = self.pick(lambda t: not self.exps[t.dims[-1].name])     # a softmax over a growing dim is refused
        if x is None:
            return None
        return self.add(self.w("feature_softmax", x.v, x.dims[-1], self.w.name("probs")), x.dims, x.laid)

    def b_feature_reduce(self) -> _T | None:
        x = self.pick(lambda t: t.laid)
        return None if x is None else self.reduce(x, self.rng.randrange(len(x.dims)))

    def reduce(self, x: _T, i: int) -> _T:
        keepdim = len(x.dims) == 1 or self.p(0.5)
        if self.one is None:
            self.one = self.dim("one", 1, 0, self.exact, exact=True)
        dims = x.dims[:i] + ((self.one,) if keepdim else ()) + x.dims[i + 1:]
        how = self.rng.choice(("mean", "sum"))
        y = self.w("feature_reduce", x.v, x.dims[i], dims, self.w.name(how), how, (2 + i,), keepdim)
        return self.add(y, dims)

    def b_position_reduce(self) -> _T | None:
        x = self.pick(lambda t: t.laid)
        if x is None or self.reduced:       # the positions are reduced once: a second reduction has no position axis
            return None
        self.reduced = True
        return self.add(self.w("position_reduce", x.v, self.w.name("mean"), keepdim=True), x.dims, True)

    def b_mix(self) -> _T | None:
        x = self.pick()
        n = self.rng.choice(self.fixed + self.exact + self.grow)
        over = (n, n) if self.p(0.4) else (n,)
        weights = self.linear(x, over + ((self.rng.choice(self.fixed),) if self.p(0.2) else ()), x.dims)
        values = self.linear(x, over + (self.some_dim(x),), x.dims)
        if weights is None or values is None:
            return None
        dims = weights.dims[len(over):] + values.dims[len(over):]
        scale = {"scale": None, "free_axes": ("width",)} if self.p(0.5) else {}
        return self.add(self.w("mix", weights.v, values.v, over, self.w.name("mix"), **scale), dims)

    def b_concat(self) -> _T | None:
        x = self.pick()
        pair = tuple(self.rng.choice([d for d in self.grow if self.exps[d.name] == 1]) for _ in range(2))
        parts = [self.linear(x, (d,), x.dims) for d in pair]
        if None in parts:
            return None
        dims = (self.dim("cat", None, 1, self.grow, of=("sum", *pair)),)
        return self.add(self.w("concat", tuple(t.v for t in parts), dims, self.w.name("cat")), dims)

    def b_stream(self) -> _T | None:
        x = self.pick()
        if self.keyed(x):
            return None
        name = self.w.name("stream")
        h = _T(self.w("stream", x.v, name, Mono.of(depth=1)), x.dims)
        self.w.depth.append((name, 2))
        scale = self.rng.choice((None, Mono.of(depth=-1), Mono.of(depth=Fraction(-1, 2))))
        for _ in range(self.rng.randint(1, 2)):
            outer, self.pool = self.pool, []
            self.stream_read(h)
            branch = self.block_body(h)
            self.pool = outer
            if branch is None:
                return None
            h = _T(self.w("residual", h.v, branch.v, self.w.name("res"), scale=scale, free_axes=("depth",)), x.dims)
        self.tie = self.tie or self.p(0.8)
        return self.add(h.v, h.dims)

    def stream_read(self, h: _T) -> None:
        if self.p(0.7):
            self.add(self.w("norm", h.v, self.w.name("ln"), gain=self.p(0.7), kind=self.rng.choice(KINDS)), h.dims)
        else:
            self.add(h.v, h.dims)

    def block_body(self, h: _T) -> _T | None:
        """A block's branch: a few ops on the stream's read, then a map back to the stream's dims."""
        if self.p(0.5):
            self.contract_read()
        for _ in range(self.rng.randint(1, 3)):
            self.step(STREAMLESS)
        x = self.pick()
        branch = self.linear(x, h.dims, x.dims)
        return None if branch is None or self.keyed(branch) else branch

    def contract_read(self) -> None:
        """Query and key maps of the stream's read, contracted: a product of two reads of the same stream."""
        x = self.pool[0]
        if len(x.dims) >= 2 and (q := self.linear(x, x.dims, x.dims)) and (k := self.linear(x, x.dims, x.dims)):
            self.add(self.w("contract", q.v, k.v, x.dims[-1:], self.w.name("scores")), x.dims[:-1])

    def step(self, table: dict) -> None:
        """Apply a random builder from ``table``; retried a few times if it is not applicable."""
        for _ in range(4):
            if getattr(self, "b_" + self.rng.choices(list(table), list(table.values()))[0])() is not None:
                return


# builder -> weight; the stream is left out of a block's body
STREAMLESS = {"linear": 6, "bias": 4, "act": 3, "mul": 2, "add": 2, "norm": 2, "reshape": 9, "expand": 6, "contract": 3,
              "feature_reduce": 4, "position_reduce": 2, "mix": 3, "concat": 3, "gain": 1, "scale": 1,
              "feature_softmax": 4, "softmax": 3, "stop_gradient": 1}
SOUP = {**STREAMLESS, "stream": 3}


def random_ops_recipe(rng: random.Random, *, steps: tuple[int, int] = (2, 8), widths: tuple[int, ...] = (4, 8, 16),
                      dense: float = 0.6, extra_loss: float = 0.7) -> Recipe:
    """A random small op soup: embeddings of one or two data inputs (dense or one-hot), ``steps`` random builders
    (`SOUP`) on the live tensors, then a loss through a final map to fixed classes on the last unread tensor or, with
    probability ``extra_loss``, on a random subset of the unread ones (up to `MAX_LOSSES`); after a position reduction
    a single loss (losses of different position counts are not measured)."""
    s = _Soup(rng, widths)
    for k in range(rng.randint(1, 2)):
        if rng.random() < dense:
            dims = (s.dim("in", rng.choice(widths), 1, s.grow) if s.p(0.5) else s.dim("in", 8, 0, s.fixed),)
            if s.p(0.3):        # a feature axis beside the first, growing or not
                dims = (s.rng.choice(s.fixed + s.grow),) + dims
            x = s.w("input", f"x{k}", dims, "dense")
            if rng.random() < 0.6:
                s.add(x, dims, True)
        else:
            dims = (s.dim("vocab", 16, 0, s.fixed),)
            x = s.w("input", f"x{k}", dims, "one_hot")
        raw = _T(x, dims, True)
        if s.linear(raw, (s.rng.choice(s.grow),) if s.p(0.8) else None, dims) is None:     # too large a weight
            s.pool.append(raw)
    for _ in range(rng.randint(*steps)):
        s.step(SOUP)
    read = set().union(*(consumes(step) for step in s.w.steps))
    heads = [t for t in s.pool if t.v.index not in read]     # a loss on each unread tensor keeps the soup live
    if s.reduced or (len(heads) > 1 and rng.random() > extra_loss):
        heads = heads[-1:]
    for t in rng.sample(heads, min(len(heads), MAX_LOSSES)):
        classes = s.dim("classes", 8, 0, s.fixed)
        s.w("loss", s.w("linear", t.v, classes, s.w.name("W_out")))
    recipe = live(Recipe(tuple(s.w.dims), tuple(s.w.steps), depth=tuple(s.w.depth)))
    return tied(recipe) if s.tie else recipe


def live(recipe: Recipe) -> Recipe:
    """The recipe without the steps whose outputs reach no loss (a dead parameter has no scales to measure), nor the
    dims and streams they alone use."""
    keep, pending = set(), [i for i, s in enumerate(recipe.steps) if s.builder == "loss"]
    while pending:
        if (i := pending.pop()) not in keep:
            keep.add(i)
            pending.extend(consumes(recipe.steps[i]))
    pruned = kept(recipe, keep, signatures(recipe))
    streams = replay(pruned)[0].tensors
    return replace(pruned, depth=tuple(entry for entry in pruned.depth if entry[0] in streams))
