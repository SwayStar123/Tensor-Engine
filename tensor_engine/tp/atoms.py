"""Sign-descent atoms at a Gaussian readout (`docs/research/cross_arch_conversion.md` §2, *Sign atoms*; P80, P87, P88).

A pure sign step reads only its gradient's leading order. A leading gradient entry that is exactly zero on a batch of
positive probability while its rows are not (an *atom*: the rows cancel in the sum) takes at finite width the sign of
the readout's fluctuation, which the limit drops: E b moves at O(1) (zero vs Gaussian readout: 0.369 vs 0.637).

Detection works on rows, not draws. Each row of a tensor is value-numbered (`Primitive.value_number`) as a rational
combination (`Sig`) of interned atoms: inputs, and each nonlinear map of a canonical argument; linear maps act on the
atoms, sums and products expand, attention key sets are multisets, and the declared activation parities
(`Activation.odd`, `Activation.odd_part_linear`, positive homogeneity) fold their arguments' signs and scales. Equal
signatures are the same computation at every width (`EXACT_TIES`); distinct ones are linearly independent
(`ATOMIC_INDEPENDENCE`). At the *limit* level μP softmax attention is the uniform mean over its visible keys; a relation
among rows found there and not at the finite level is a tie only the limit makes (*limit-only*, P89: refused).

With a uniform r^0 prediction a leading gradient entry is sum_i (1/K - [y_i = k]) J_i over the step rows: with
independent signatures it is zero iff every active signature class holds n_c / K rows labelled k (a readout's class-k
entry), or that for every k (a hidden group's Jacobian rows, the readout input's signatures: equal computations have
equal Jacobians). `Atlas` enumerates the finite data law's sequences (`FINITE_DATA_LAW`) and decides which kinds of
atoms some positive-probability batch makes; `Atlas.batch_atoms` reads one drawn batch.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .. import torch_ops
from ..activations import ACTIVATIONS
from ..errors import KernelRefused
from ..primitives import of

SEQUENCES = 4096        # the finite data law's sequences enumerated at most
STATES = 200_000        # batch residue states searched at most (beyond: undecided)
RANK = 512              # signature classes a rank test takes at most
TOL = 1e-12             # a drawn batch's combination is zero within this share of its terms' sizes
STRATA = 10             # kinked atoms or row classes a drawn batch's stratum search takes at most


class Undecided(KernelRefused):
    """Why the atoms of a graph or data law are not decided."""


def _readout(graph):
    """The loss input's producer where it is a plain linear readout read by nothing else on the way (else None)."""
    from ..primitives.linear import executes_plain_linear
    producer = graph.loss_inputs[0].producer if len(graph.loss_inputs) == 1 else None
    return producer if producer is not None and producer.param is not None and executes_plain_linear(producer) \
        else None


@dataclass(frozen=True)
class Role:
    """How a group's leading gradient meets the readout's fluctuation: ``readout`` it is the readout's weight (else the
    fluctuation reaches it through R, a hidden group); ``pooled`` no growing axis (its tangent at the logits O(r^-1/2)
    at its derived rate: `MAXIMAL_UPDATE_STEP`); ``one_hot`` a one-hot graph input is its input (each column reached by
    the rows reading that token); ``tags`` its weights' tags (`Numbering.weight`), what its Jacobian rows read."""
    readout: bool
    pooled: bool
    one_hot: bool
    tags: frozenset

    @staticmethod
    def of(limit, h: str) -> Role:
        """Refused unless the loss input is a plain linear readout's output (a map after it changes which entries the
        fluctuation reaches and how)."""
        readout = _readout(limit.graph)
        if readout is None:
            raise Undecided("the loss input is not a plain linear readout's output: where the readout's fluctuation "
                            "decides a sign is not derived")
        p = limit.graph.params[h]
        uses = [op for op in limit.graph.ops if op.param is p]
        return Role(readout.param is p, not any(map(limit.layout.grows, (*p.out_dims, *p.in_dims, *p.group_dims))),
                    any(op.inputs[0].producer is None and torch_ops.ENCODINGS[op.inputs[0].encoding].from_ids
                        for op in uses),
                    frozenset(("w", limit._param_key(op, layer)) for op in uses for layer in range(limit._copies(op))))


def fluctuating(limit) -> bool:
    """Whether the logits may fluctuate at init: all but a zero-init plain readout (its logits exactly 0, the gradient
    its leading term)."""
    readout = _readout(limit.graph)
    return readout is None or limit.init[readout.param.name] is not None


# ----- signatures -------------------------------------------------------------------------------------------------------

Sig = tuple     # ((atom id, Fraction), ...) sorted by atom id, no zero coefficient; () is the zero row


def combine(*parts) -> Sig:
    """sum_j c_j s_j of (coefficient, Sig) pairs."""
    acc: dict = {}
    for c, s in parts:
        for a, x in s:
            acc[a] = acc.get(a, 0) + c * x
    return tuple(sorted((a, x) for a, x in acc.items() if x))


class Numbering:
    """Value numbers of every tensor's rows for ``tokens`` (sequences x positions) on ``limit``'s graph (its blocks and
    layers as `tp.law.Recursion` runs them). ``level``: "finite", or "limit" (a softmax in ``uniform``, (op output,
    layer) pairs whose scores vanish at r^0, is the uniform mean; another refuses)."""

    def __init__(self, limit, tokens: np.ndarray, level: str = "finite", uniform: frozenset = frozenset()):
        self.limit, self.tokens, self.level, self.uniform = limit, tokens, level, uniform
        self.atoms: dict = {}
        self.kinked: set[int] = set()       # atoms whose coordinates are exactly zero with positive probability
        self.kinks = False                  # some map's derivative is 0 on an interval: backward zeros per unit
        self.flat: set[int] = set()         # atoms constant across a row's features (phi(0) times the ones)
        self.weights: dict[int, frozenset] = {}     # atom -> the parameter tags (`weight`) it depends on
        self.one = self.atom(("1",))
        self.values: dict = {}

    def atom(self, key: tuple, kinked: bool = False, parts=()) -> int:
        """The atom of ``key`` (``parts``: the atoms it is computed from; a ``weight`` tag at its head is a parameter
        it reads)."""
        a = self.atoms.setdefault(key, len(self.atoms))
        if kinked:
            self.kinked.add(a)
        if a not in self.weights:
            own = {t for t in (key, key[0]) if isinstance(t, tuple) and t[:1] == ("w",)}
            self.weights[a] = frozenset(own).union(*(self.weights[b] for b in parts))
        return a

    def unit(self, key: tuple, kinked: bool = False, parts=()) -> Sig:
        return ((self.atom(key, kinked, parts), Fraction(1)),)

    def reading(self, s: Sig, tags: frozenset) -> Sig:
        """The part of ``s`` whose atoms read a parameter in ``tags``: what the rows' Jacobian in it is computed from
        (rows with equal parts have equal Jacobians)."""
        return tuple((a, c) for a, c in s if self.weights[a] & tags)

    def constant(self, c) -> Sig:
        return ((self.one, Fraction(c)),) if c else ()

    def linear(self, s: Sig, tag: tuple, dense: bool) -> Sig:
        """A fixed linear map ``tag`` applied to the row (the same for every row): each atom to its image; ``dense``:
        it contracts a growing axis, where exact zeros of kinked atoms do not survive."""
        return tuple(sorted((self.atom((tag, a), not dense and a in self.kinked, (a,)), c) for a, c in s))

    def product(self, x: Sig, y: Sig, tag: tuple) -> Sig:
        """The bilinear map ``tag`` (symmetric) of two rows, expanded over their atoms; the constant atom is its unit."""
        parts = []
        for (a, c), (b, d) in itertools.product(x, y):
            atom = b if a == self.one else a if b == self.one else self.atom(
                (tag, min(a, b), max(a, b)), a in self.kinked or b in self.kinked, (a, b))
            parts.append((c * d, ((atom, Fraction(1)),)))
        return combine(*parts)

    def nonlinear(self, tag: tuple, s: Sig, fn: str | None = None, odd: bool = False, scale_free: bool = False) -> Sig:
        """phi(s) for the map ``tag``: activation ``fn``'s declared parities and positive homogeneity (or ``odd``, and
        ``scale_free``: phi(c x) = phi(x) for c > 0) fold the argument's leading coefficient to 1 before it is
        interned."""
        act = ACTIVATIONS[fn] if fn is not None else None
        flat = act.flat if act is not None else ()
        zeros = any(act.flat_value(high if math.isfinite(high) else low) == 0 for low, high in flat)
        self.kinks |= bool(flat)
        kinked = zeros or any(a in self.kinked for a, _ in s)
        if not s:
            if odd or act is not None and act.zero_at_zero:
                return ()
            self.flat.add(self.atom((tag, ()), kinked))
            return self.unit((tag, ()), kinked)
        scale = Fraction(1)
        if scale_free or act is not None and act.scale == "homogeneous":
            scale, s = Fraction(1) if scale_free else abs(s[0][1]), combine((1 / abs(s[0][1]), s))
        parts = [a for a, _ in s]
        out = self.unit((tag, s), kinked, parts)
        flip_odd = odd or act is not None and act.odd
        if s[0][1] < 0 and (flip_odd or act is not None and act.odd_part_linear):
            flipped = self.unit((tag, combine((-1, s))), kinked, parts)
            out = combine((-1, flipped)) if flip_odd else combine((1, flipped), (1, s))     # phi(t) = phi(-t) + t
        return combine((scale, out))

    def run(self) -> dict:
        """Every tensor's rows: (tensor, layer) -> an object array (sequences, positions) of `Sig`, or (sequences,
        queries, keys) for pairwise ones (None: a key the query does not see)."""
        limit = self.limit
        n, positions = self.tokens.shape
        for t in limit.graph.tensors.values():
            if t.producer is not None:
                continue
            if not torch_ops.ENCODINGS[t.encoding].from_ids and t.encoding != "position_index":
                raise Undecided(f"graph input {t.name} is {t.encoding}: its rows' law is not finite")
            rows = np.empty((n, positions), dtype=object)
            for b, p in itertools.product(range(n), range(positions)):
                key = ("tok", t.name, int(self.tokens[b, p])) if t.encoding != "position_index" else ("pos", t.name, p)
                rows[b, p] = self.unit(key)
            self.values[(t.name, 0)] = rows
        done = set()
        for op in limit.graph.ops:
            if op in done:
                continue
            stream = limit.in_block.get(op)
            if stream is None:
                self._run(op, 0, None)
                continue
            for layer in range(limit.blocks_of(stream)):
                for bop in limit.blocks[stream].ops:
                    self._run(bop, layer, stream)
            done.update(limit.blocks[stream].ops)
        return self.values

    def _run(self, op, layer: int, block) -> None:
        xs = [self.values[self.limit._key(t, layer, block)] for t in op.inputs]
        self.values[(op.output.name, layer)] = of(op).value_number(op, self, xs, layer)

    def weight(self, op, layer: int) -> tuple:
        """The tag of ``op``'s parameter at ``layer`` (shared where the limit shares it)."""
        return ("w", self.limit._param_key(op, layer))

    def grows(self, dims) -> bool:
        return any(self.limit.layout.grows(d) for d in dims)


def each(fn, *arrays) -> np.ndarray:
    """``fn`` entrywise over equally shaped object arrays (None where any is None)."""
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise Undecided(f"rows of shapes {[a.shape for a in arrays]} combined entrywise")
    out = np.empty(shape, dtype=object)
    for i in np.ndindex(shape):
        args = [a[i] for a in arrays]
        out[i] = None if any(x is None for x in args) else fn(*args)
    return out


def rows_of(x: np.ndarray, what: str) -> np.ndarray:
    """``x`` if it is a row tensor (sequences, positions), else refused."""
    if x.ndim != 2:
        raise Undecided(f"{what}: not a per-position row tensor")
    return x


def readout_rows(limit, tokens: np.ndarray, level: str = "finite", uniform: frozenset = frozenset()):
    """(the readout input's rows, their `Numbering`) on ``tokens``: the rows whose combination the readout's and every
    upstream group's leading gradient is (equal computations have equal Jacobians)."""
    producer = limit.graph.loss_inputs[0].producer
    if len(limit.graph.loss_inputs) != 1 or producer is None:
        raise Undecided("not one loss input read by an op")
    numbering = Numbering(limit, tokens, level, uniform)
    return rows_of(numbering.run()[limit._key(producer.inputs[0], 0, None)], "the readout's input"), numbering


def batch_cancels(limit, tokens: np.ndarray, residual: np.ndarray, uniform: frozenset, role: Role) -> str | None:
    """Why a drawn batch's leading gradient of a group (`Role`) cancels exactly on some entry (an atom), ``residual``
    its step seed (sequences, positions, classes; 0 on rows it does not step): sum_i residual_ik J_i zero for some class
    k (a hidden group: every k; J_i the rows' signatures, a hidden group's the part reading its weights), at the finite
    level, on a stratum (the readout: its kinked atoms' every subset deleted; a hidden group behind kinks or a one-hot
    input: every subset of its row classes), or at the limit level only; None where it does not. Refused beyond
    `STRATA` strata atoms or classes."""
    finite, numbering = readout_rows(limit, tokens)
    rows = finite if role.readout else each(lambda x: numbering.reading(x, role.tags), finite)
    live = [i for i in np.ndindex(rows.shape) if rows[i] and np.any(residual[i] != 0)]
    if not live:
        return None

    def cancels(values: dict) -> bool:
        def zero(k):
            acc, scale = {}, 0.0
            for i, sig in values.items():
                for a, c in sig:
                    acc[a] = acc.get(a, 0.0) + residual[i][k] * float(c)
                    scale += abs(residual[i][k] * float(c))
            return all(abs(x) <= TOL * scale for x in acc.values())
        found = [zero(k) for k in range(residual.shape[-1])]
        return bool(values) and (any(found) if role.readout else all(found))
    if cancels({i: rows[i] for i in live}):
        return "its rows cancel its leading gradient exactly"
    if role.readout:
        kinked = sorted(numbering.kinked & {a for i in live for a, _ in rows[i]})
        strata = [{i: v for i in live if (v := tuple((a, c) for a, c in rows[i] if a not in dead))}
                  for dead in _subsets(kinked)]
    else:
        classes = list(dict.fromkeys(rows[i] for i in live)) if numbering.kinks or role.one_hot else []
        strata = [{i: rows[i] for i in live if rows[i] in kept} for kept in _subsets(classes)]
    if any(cancels(values) for values in strata):
        return "a stratum's rows cancel its leading gradient exactly (a kink or one-hot column's active rows)"
    level, limit_numbering = readout_rows(limit, tokens, "limit", uniform)
    if not role.readout:
        level = each(lambda x: limit_numbering.reading(x, role.tags), level)
    if cancels({i: level[i] for i in live}):
        return ("its rows cancel its leading gradient at the limit level only (uniform attention): a tie finite width "
                "breaks, whose sign the theory does not give (P89)")
    return None


def _subsets(items: list) -> list:
    """Every nonempty proper-or-whole subset of ``items`` (as sets); refused beyond `STRATA` items."""
    if len(items) > STRATA:
        raise Undecided(f"{len(items)} strata atoms or classes exceed the stratum search's {STRATA}")
    return [set(c) for r in range(1, len(items) + 1) for c in itertools.combinations(items, r)]


# ----- the data law's batches -------------------------------------------------------------------------------------------

def _rank(sigs: list) -> int:
    """The rank over Q of the signatures (exact elimination); refused beyond `RANK` of them."""
    if len(sigs) > RANK:
        raise Undecided(f"{len(sigs)} signature classes exceed the rank test's {RANK}")
    pivots: dict = {}       # pivot atom -> reduced row
    for s in sigs:
        row = dict(s)
        for a, piv in pivots.items():
            c = row.get(a)
            if c:
                for b, x in piv.items():
                    row[b] = row.get(b, 0) - c * x
                    if not row[b]:
                        del row[b]
        if row:
            a = min(row)
            pivots[a] = {b: x / row[a] for b, x in row.items()}
    return len(pivots)


def independent(sigs: list) -> bool:
    """Whether the signatures are nonzero and linearly independent over Q."""
    if any(not s for s in sigs):
        return False
    single = all(len(s) == 1 for s in sigs) and len({s[0][0] for s in sigs}) == len(sigs)
    return single or _rank(sigs) == len(sigs)


@dataclass(frozen=True)
class Kinds:
    """Which atoms some positive-probability batch makes of a group's leading gradient: ``readout`` (a readout class
    entry; ``spread``: one over two or more active signature classes), ``whole`` / ``partial`` (a hidden group's every
    entry / some entry), ``limit_only`` (why a tie only the limit makes is possible; None: not)."""
    readout: bool = False
    spread: bool = False
    whole: bool = False
    partial: bool = False
    limit_only: str | None = None


@dataclass(frozen=True)
class _View:
    """The rows' signature classes for one group (`Atlas._view`): per row its class (-1: zero), the classes'
    signatures, per sequence its classes' counts; whether a kinked atom is present, alone or beside shared parts
    (``shared``); why a limit-only tie is possible (None: not)."""
    cls: np.ndarray
    sigs: list
    counts: list
    kinked: bool
    shared: bool
    limit_only: str | None


class Atlas:
    """The finite data law's sequences (`DataLaw`'s token law, i.i.d. over ``seq_len`` positions, below the id-encoded
    inputs' least size), their rows' signatures at the readout's input at both levels (``uniform``: as `Numbering`'s),
    and the searches over batches of ``batch`` sequences with targets over ``classes`` (labels free within the targets'
    support)."""

    def __init__(self, limit, data, batch: int, seq_len: int, classes: int, uniform: frozenset):
        vocab = min((limit.layout.base[t.dims[0].name] for t in limit.graph.tensors.values()
                     if t.producer is None and torch_ops.ENCODINGS[t.encoding].from_ids), default=1)
        law = data.tokens or (1 / vocab,) * vocab
        support = [v for v in range(vocab) if law[v] > 0]
        if len(support) ** seq_len > SEQUENCES:
            raise Undecided(f"{len(support)}^{seq_len} sequences exceed the enumeration's {SEQUENCES}")
        self.sequences = list(itertools.product(support, repeat=seq_len))
        self.index = {s: i for i, s in enumerate(self.sequences)}
        self.batch, self.classes = batch, classes
        targets = data.targets or (1 / classes,) * classes
        self.labels = sum(p > 0 for p in targets)
        self.token_law, self.target_law, self.seq_len = law, targets, seq_len
        tokens = np.array(self.sequences, dtype=np.int64)
        self.rows, self.finite = readout_rows(limit, tokens)
        self.limit_rows, self.limit_numbering = readout_rows(limit, tokens, "limit", uniform)
        self.views: dict = {}

    def view(self, role: Role) -> _View:
        """The classes of the group's Jacobian rows: the readout input's rows for the readout, their part reading the
        group's weights for a hidden group (equal parts, equal Jacobians)."""
        key = None if role.readout else role.tags
        if key in self.views:
            return self.views[key]
        rows, level = self.rows, self.limit_rows
        if key is not None:
            rows = each(lambda x: self.finite.reading(x, key), rows)
            level = each(lambda x: self.limit_numbering.reading(x, key), level)
        ids: dict = {}
        cls = np.empty(rows.shape, dtype=int)
        images: dict = {}
        for i in np.ndindex(rows.shape):
            cls[i] = ids.setdefault(rows[i], len(ids)) if rows[i] else -1
            if cls[i] >= 0:
                images.setdefault(cls[i], level[i])
        sigs = list(ids)
        atoms = {a for sig in sigs for a, _ in sig}
        kinked = bool(atoms & self.finite.kinked)
        self.views[key] = _View(cls, sigs, [Counter(int(c) for c in cls[s] if c >= 0) for s in range(len(cls))],
                                kinked, kinked and bool(atoms - self.finite.kinked),
                                None if independent(list(images.values())) else (
                                    "the limit level (uniform attention) relates rows the finite level keeps apart: a "
                                    "tie only the limit makes, whose sign the theory does not give (P89)"))
        return self.views[key]

    def _search(self, v: _View, need_two: bool = False) -> bool:
        """Whether some multiset of ``batch`` sequences holds class counts that are all multiples of `classes`, at least
        one (two with ``need_two``) present. Breadth-first over residue states (sequences with one count vector are
        one move); refused beyond `STATES`."""
        k = self.classes
        moves = {tuple(sorted(c.items())) for c in v.counts}
        if self.batch % k == 0 and any(len(m) >= 1 + need_two for m in moves):
            return True     # one sequence repeated: every class count a multiple of K
        layer = {()}
        for _ in range(self.batch):
            nxt = set()
            for state in layer:
                for move in moves:
                    merged = dict(state)
                    for cl, x in move:
                        merged[cl] = (merged.get(cl, 0) + x) % k
                    nxt.add(tuple(sorted(merged.items())))
                if len(nxt) > STATES:
                    raise Undecided(f"the batch search exceeds {STATES} residue states")
            layer = nxt
        return any(len(state) >= 1 + need_two and all(r == 0 for _, r in state) for state in layer)

    def _one_class(self, v: _View) -> bool:
        """Whether some batch holds a positive multiple of `classes` rows of one class (a stratum or one-hot column
        leaving the other classes inactive at a coordinate; with independent classes a balanced subset of classes is
        balanced class by class): the class's achievable counts."""
        for c in range(len(v.sigs)):
            reach = {0}
            values = {cnt.get(c, 0) for cnt in v.counts}
            for _ in range(self.batch):
                reach = {r + x for r in reach for x in values}
            if any(r > 0 and r % self.classes == 0 for r in reach):
                return True
        return False

    def kinds(self, role: Role) -> Kinds:
        """What the data law's batches make of a group's leading gradient (`Role`; no Jacobian rows: none). A readout
        whose kinked atoms sit beside shared parts may cancel on a stratum spanning classes: taken as possible, over two
        or more classes. Refused where the signature classes are not independent."""
        v = self.view(role)
        if not v.sigs or self.labels < (2 if role.readout else self.classes):
            return Kinds(limit_only=v.limit_only)
        if role.readout and v.shared:
            return Kinds(readout=True, spread=True, limit_only=v.limit_only)
        if not independent(v.sigs):
            raise Undecided("rational relations among distinct row signatures: the balance does not decouple by class")
        if role.readout:
            some = self._search(v) or v.kinked and self._one_class(v)
            return Kinds(readout=some, spread=some and (v.kinked or self._search(v, need_two=True)),
                         limit_only=v.limit_only)
        return Kinds(whole=self._search(v), partial=(self.finite.kinks or role.one_hot) and self._one_class(v),
                     limit_only=v.limit_only)

    def batch_atoms(self, tokens: np.ndarray, targets: np.ndarray, role: Role) -> tuple[set, int]:
        """A drawn batch's (sequences x positions, its targets) readout atoms: the classes k whose leading entry its rows
        cancel exactly (every active signature class holds n / K rows labelled k), and its active classes' count."""
        v = self.view(role)
        cls = np.array([v.cls[self.index[tuple(int(x) for x in seq)]] for seq in tokens])
        rows = Counter(int(c) for c in cls.reshape(-1) if c >= 0)
        labelled = Counter((int(c), int(y)) for c, y in zip(cls.reshape(-1), targets.reshape(-1)) if c >= 0)
        atoms = {k for k in range(self.classes)
                 if rows and all(Fraction(n, self.classes) == labelled[(c, k)] for c, n in rows.items())}
        return atoms, len(rows)


    def probability(self, role: Role) -> float | None:
        """An upper bound on the probability that a batch is an atom of the group, where its rows are i.i.d. (each
        row's class a function of its own token: per-token graphs): with p_c the classes' laws and q the targets', a
        readout's class-k atom (every class holds n_c / K rows labelled k; union over k, one k at K = 2 where the two
        balances coincide) and a hidden group's whole tie (every k) by the exact generating function N! [x^N] prod_c
        g_c(x) over the batch's N rows, a hidden group's partial atoms (one class balanced, union over classes) by its
        binomial count; in log space. None where the rows are not i.i.d., kink strata enter or a limit-only tie is
        possible (no bound)."""
        v = self.view(role)
        if v.kinked or v.limit_only or not role.readout and self.finite.kinks:
            return None
        of_token: dict = {}
        for s, seq in enumerate(self.sequences):
            for p, t in enumerate(seq):
                if of_token.setdefault(t, v.cls[s][p]) != v.cls[s][p]:
                    return None
        law: Counter = Counter()
        for t, c in of_token.items():
            law[c] += self.token_law[t]
        n, k, q = self.batch * self.seq_len, self.classes, self.target_law
        if role.readout:
            sides = [j for j in range(k) if q[j] > 0][:1 if k == 2 else None]
            return min(1.0, sum(_every_class(law, n, k, lambda m, j=j: _log_binomial(m, m // k, q[j])) for j in sides))
        whole = _every_class(law, n, k, lambda m: _log_balanced(m, k, q))
        if not (role.one_hot or self.finite.kinks):
            return whole
        return min(1.0, whole + sum(math.exp(_log_binomial(n, m, p) + _log_balanced(m, k, q))
                                    for c, p in law.items() if c >= 0 for m in range(k, n + 1, k)))


def _log(x: float) -> float:
    return math.log(x) if x > 0 else -math.inf


def _log_binomial(n: int, m: int, p: float) -> float:
    """log P(Binomial(n, p) = m)."""
    return math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1) + m * _log(p) + (n - m) * _log(1 - p) \
        if 0 < p < 1 else (0.0 if (p == 0 and m == 0) or (p == 1 and m == n) else -math.inf)


def _log_balanced(m: int, k: int, q) -> float:
    """log P(m rows' i.i.d. labels, law q, hold m / K of every class)."""
    return math.lgamma(m + 1) - k * math.lgamma(m // k + 1) + (m // k) * sum(map(_log, q)) if m else 0.0


def _every_class(law: Counter, n: int, k: int, labels) -> float:
    """P(every nonzero class's count is a multiple of K with ``labels(count)`` its label event's log probability, and
    some row nonzero) over n i.i.d. rows of class law ``law`` (-1: a zero row): N! [x^N] of the product of the classes'
    exponential generating functions, less the all-zero batch; coefficients in log space."""
    poly = np.full(n + 1, -math.inf)
    poly[0] = 0.0
    for c, p in law.items():
        term = np.array([m * _log(p) - math.lgamma(m + 1) + (0.0 if c < 0 else labels(m))
                         if c < 0 or m % k == 0 else -math.inf for m in range(n + 1)])
        poly = np.array([np.logaddexp.reduce(poly[:t + 1] + term[t::-1]) for t in range(n + 1)])
    return max(0.0, math.exp(math.lgamma(n + 1) + poly[n]) - law.get(-1, 0.0) ** n)


def law_atoms(limit, h: str, data, batch: int, seq_len: int) -> tuple[str | None, str | None]:
    """(why some positive-probability batch of ``data`` may move group ``h``'s a: a partial or limit-only tie, or
    atoms not decided; why one moves its b: any atom) on ``limit``'s last forward (`Atlas`), else None each."""
    if not fluctuating(limit):
        return None, None
    classes = limit.layout.base[limit.graph.loss_inputs[0].dims[-1].name]
    try:
        role = Role.of(limit, h)
        if role.pooled and not role.readout:
            return None, None
        kinds = Atlas(limit, data, batch, seq_len, classes, limit.uniform()).kinds(role)
    except Undecided as e:
        why = f"its sign atoms are not decided: {e}"
        return why, why
    if kinds.limit_only or not role.readout and kinds.partial:
        why = kinds.limit_only or "some positive-probability batch cancels its leading gradient on some coordinates"
        return why, why
    if kinds.readout or kinds.whole:
        return None, "some positive-probability batch cancels its leading gradient exactly (a sign atom)"
    return None, None
