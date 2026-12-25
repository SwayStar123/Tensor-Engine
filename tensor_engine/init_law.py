"""Init laws: how a random parameter's entries are drawn at its rule's entry std.

``GAUSSIAN``: i.i.d. N(0, std^2), the law the engine's init claims are proved for.
``UNIFORM``: i.i.d. U(-sqrt(3) std, sqrt(3) std), entry RMS std (PyTorch's default family).
``ORTHOGONAL`` (Modula's Linear / Conv init, `docs/papers/modular_norm.md` 4.6): each member matrix (rows x cols; a
vector is one column) is a Haar semi-orthogonal Q times std sqrt(max(rows, cols)): entry RMS std, operator norm exactly
std sqrt(max(rows, cols)). No derived exponent depends on the law; which constants do: findings 2026-10-23 "Orthogonal
init changes constants, not exponents". ``stated`` says what each law's limits cover.

A traced parameter's base init is read exactly, never estimated: `Recorder` records the law each init call of the
build sets (`torch.nn.init`, a tensor's in-place draws and fills, `torch.randn` / `rand`, scalar arithmetic on them),
`base_law` turns it into the plan's kind; values no recorded call set are kept if two seeded builds agree exactly and
refused otherwise.
"""
from __future__ import annotations

import contextlib
import math
import re
from typing import Callable, NamedTuple

from .assumptions import Choice, Stated
from .errors import DerivationError, FrontendError

DRAWN = ("normal", "uniform", "orthogonal")     # the plan kinds that redraw


class InitLaw(Choice):
    """The law `Traced.init_` draws random entries from (module docstring)."""
    GAUSSIAN = "gaussian"
    UNIFORM = "uniform"
    ORTHOGONAL = "orthogonal"


ENTRY_KURTOSIS = {InitLaw.GAUSSIAN: 3.0, InitLaw.UNIFORM: 1.8}     # E w^4 / (E w^2)^2 of an i.i.d. entry


def matrices(param, numel: Callable, transposed: bool = False) -> tuple[int, int]:
    """A stored parameter as (members, rows): storage flattens `Param.shape` (group + out + in) in order, so a member is
    numel(group) and its rows numel(out); stored transposed (in + out), the rows are its fan-in. ``numel`` sizes
    dims."""
    if not transposed:
        return numel(param.group_dims), numel(param.out_dims)
    if param.group_dims:
        raise DerivationError(f"{param.name}: orthogonal init of a stack of matrices stored transposed")
    return 1, numel(param.in_dims)


def vector_like(graph) -> list[str]:
    """The randomly initialised parameters with a fan that does not grow along any scaling axis (tables, readouts, input
    maps, random biases): the limit depends on their entry law (not universal, Golikov-Yang Principle 2)."""
    from .primitives.base import parameter_law

    return sorted({op.param.name for op in graph.ops
                   if op.param is not None and parameter_law(op) in ("normal", "rescaled")
                   and not (op.param.fan_in.axes and op.param.fan_out.axes)})


def stated(law: InitLaw | str, graph) -> tuple[Stated, ...]:
    """What the infinite-width limits and the computed constants assume of ``law`` on ``graph`` (none for ``GAUSSIAN``,
    the law they are derived for)."""
    law = InitLaw(law)
    if law == InitLaw.GAUSSIAN:
        return ()
    vectors = vector_like(graph)
    if law == InitLaw.UNIFORM:
        cover = ("Square hidden matrices (fan-in = fan-out, one width) have the Gaussian init's limit at tests of "
                 "every degree for any iid law of mean 0 and the rule's variance, in NETSOR⊤-form programs (linear "
                 "maps, pointwise nonlinearities): with transposed uses, smooth nonlinearities with polynomially "
                 "bounded derivatives if every moment is finite (`netsor_general_master_univ`; formalised for tanh "
                 "only, GELU / SiLU / sigmoid / softplus satisfy it on paper) and Lipschitz ones incl. relu if the "
                 "tails are sub-Gaussian (`netsor_general_master_univ_lip`); the forward pass at init for any "
                 "pseudo-Lipschitz nonlinearity if every moment is finite (`netsor_layered_univ`); the executed SGD "
                 "MLP's output law, smooth activation, input map and readout N(0, 1) (`uniform_` draws them uniform: "
                 "not covered) (`netsor_mlp_t_steps_network_law_univ`; a nonzero limit after training is not "
                 "proved); μ must not depend on the width (a low-precision copy of the draw is not covered); not "
                 "covered: rectangular hidden matrices (d -> 4d), softmax / attention / norm ops, relu backward "
                 "passes (relu' is not Lipschitz), Adam / Muon / norm training")
    else:
        cover = ("For square matrices, any pseudo-Lipschitz nonlinearity and tests of every degree the layered forward "
                 "pass at init has the Gaussian init's limit (`netsor_layered_haar`; layered = an acyclic matrix "
                 "read-graph); not covered: rectangular members (incl. stacked per-head d_head x d), softmax / "
                 "attention / norm ops, a matrix reused along a path; with transposed uses (training) the limit can "
                 "differ (a witness); outputs are read as "
                 "Gaussian and the Jacobians' anisotropy follows `haar_inv_width` (Haar moments, tested, not proved)")
    sites = _subgaussian_sites(graph) if law == InitLaw.ORTHOGONAL else []
    if sites:
        cover += ("; not covered either: the listed activations' sub-Gaussian inputs "
                  "(`assumptions.subgaussian_input`), derived for i.i.d. weight entries")
    tail = ("; the listed vector-like parameters are not universal: their limits depend on the entry law, so every "
            "limit read through them, the whole forward pass when they are the input map, holds for the Gaussian init "
            "only" if vectors else "")
    return (Stated("uniform init law" if law == InitLaw.UNIFORM else "orthogonal init law",
                   f"{cover}{tail}; no derived exponent depends on the law.", at=(*vectors, *sites),
                   reasons=(*(f"{name}: vector-like parameter" for name in vectors),
                            *(f"{name}: sub-Gaussian input" for name in sites))), *_uncertified(graph))


def _uncertified(graph) -> tuple[Stated, ...]:
    """The regimes read for Gaussian draws only (`backward_scale`'s backward ones, the propagation split's), restated
    where a random matrix reads."""
    from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, SPLIT_DRAW_LAW, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
    from .primitives import of
    drawn = any(of(op).applies_matrix(op) and not op.param.zero_init for op in graph.ops if op.param is not None)
    regimes = (RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, SPLIT_DRAW_LAW)
    return regimes if drawn else ()


def _subgaussian_sites(graph) -> list[str]:
    """The activations read under `assumptions.subgaussian_input`, whose induction needs i.i.d. weight entries."""
    from .primitives.act import Act, subgaussian_read

    return [op.output.name for op in graph.ops if op.kind == Act.kind and subgaussian_read(op)]


def rms(p) -> float:
    return float(p.detach().double().pow(2).mean().sqrt())


class Law(NamedTuple):
    """A base init (`base_law`): ``kind`` "const" (``value`` fills it), "normal" (a zero-mean draw of std ``value``,
    redrawn) or "rescaled" (the module's tensor is kept, at RMS ``value``), and ``reason``, what it was read from.
    ``masked``: (dim, indices) of the slices of a "normal" that the build zeroes in every build (`Recorder.zeroed`);
    they stay zero, ``value`` is the others' std. ``dtype``: the traced parameter's (a torch dtype's name)."""
    kind: str
    value: float
    reason: str = ""
    masked: tuple | None = None
    dtype: str = ""


QUADRATURE = (64, 32)       # sizes of the two Gauss rules a mapped draw's moments are computed with
AGREEMENT = 1e-6            # how closely the two rules' moments agree where a map is read
SMOOTH = frozenset({"erfinv", "exp", "expm1", "log", "log1p", "pow", "reciprocal", "sigmoid", "softplus", "sqrt",
                    "square", "tanh"})
IDLE = frozenset({"clamp"})     # elementwise maps read only where they leave the rules' nodes as they are
UNWRITTEN = frozenset({"requires_grad_", "detach_", "share_memory_"})       # in-place by name, values untouched
IN_PLACE = re.compile(r"__i(add|sub|mul|truediv|floordiv|mod|pow|matmul|and|or|xor|lshift|rshift)__")


class Draw(NamedTuple):
    """Entries drawn from one law of ``mean`` and ``std`` > 0 (`_draw`), i.i.d. unless ``family`` is "orthogonal".
    Exact, unless the law is a smooth elementwise map of a draw (`_mapped`): then ``nodes`` and ``weights`` are its
    two Gauss rules and the moments are the first's."""
    family: str
    mean: float
    std: float
    nodes: tuple = ()
    weights: tuple = ()


class Fill(NamedTuple):
    value: float


def _draw(family: str, mean: float, std: float, nodes: tuple = (), weights: tuple = ()) -> Draw | Fill:
    """The law of that mean and std: a draw of std 0 is a fill of its mean."""
    return Fill(mean) if std == 0 else Draw(family, mean, std, nodes, weights)


def _affine(law: Draw | Fill, a: float, b: float) -> Draw | Fill:
    """``law`` of a x + b."""
    if isinstance(law, Fill):
        return Fill(a * law.value + b)
    return _draw(law.family, a * law.mean + b, abs(a) * law.std,
                 tuple(tuple(a * x + b for x in rule) for rule in law.nodes), law.weights)


def _rules(law: Draw) -> tuple | None:
    """``law``'s two Gauss rules, each (nodes, weights): its own, a normal's Gauss-Hermite or a uniform's
    Gauss-Legendre ones."""
    import numpy

    if law.nodes:
        return tuple(zip(law.nodes, law.weights))
    if law.family == "normal":
        rules = (numpy.polynomial.hermite_e.hermegauss(n) for n in QUADRATURE)
        return tuple((tuple(law.mean + law.std * x), tuple(w / math.sqrt(2 * math.pi))) for x, w in rules)
    if law.family == "uniform":
        rules = (numpy.polynomial.legendre.leggauss(n) for n in QUADRATURE)
        return tuple((tuple(law.mean + math.sqrt(3) * law.std * x), tuple(w / 2)) for x, w in rules)
    return None


def _mapped(law: Draw | Fill, name: str, f: Callable) -> Draw | Fill | None:
    """The law of f(x), f elementwise (``name`` in `SMOOTH` or `IDLE`), for x of ``law``; None where its moments have
    no rule here: no Gauss rule for the family, f not finite on one, the two rules' moments apart by more than
    `AGREEMENT` (a singularity or a kink inside the law), an `IDLE` f that moves a node."""
    import torch

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64)

    if isinstance(law, Fill):
        return Fill(float(f(tensor(law.value))))
    if (rules := _rules(law)) is None:
        return None
    values = [f(tensor(nodes)) for nodes, _ in rules]
    if name in IDLE:
        return law if all(torch.equal(value, tensor(nodes)) for value, (nodes, _) in zip(values, rules)) else None
    if not all(bool(value.isfinite().all()) for value in values):
        return None
    (mean, square), (coarse_mean, coarse_square) = (
        (float((tensor(weights) * value).sum()), float((tensor(weights) * value.square()).sum()))
        for value, (_, weights) in zip(values, rules))
    if abs(mean - coarse_mean) > AGREEMENT * math.sqrt(square) or abs(square - coarse_square) > AGREEMENT * square:
        return None
    return _draw(f"{name} of {law.family} by quadrature", mean, math.sqrt(max(square - mean ** 2, 0.0)),
                 tuple(tuple(value.tolist()) for value in values), tuple(weights for _, weights in rules))


def _truncated(mean: float, std: float, low: float, high: float) -> Draw:
    """N(mean, std^2) truncated to [low, high]: its closed-form mean and std."""
    def pdf(x):
        return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

    alpha, beta = (low - mean) / std, (high - mean) / std
    mass = (math.erf(beta / math.sqrt(2)) - math.erf(alpha / math.sqrt(2))) / 2
    shift = (pdf(alpha) - pdf(beta)) / mass
    variance = 1 + (alpha * pdf(alpha) - beta * pdf(beta)) / mass - shift ** 2
    return Draw("trunc_normal", mean + std * shift, std * math.sqrt(variance))


def _argument(args, kwargs, position: int, name: str, default):
    return args[position] if len(args) > position else kwargs.get(name, default)


def _normal(args, kwargs) -> Draw | None:
    """The law of a normal draw called with (mean, std), if both are numbers."""
    mean, std = _argument(args, kwargs, 0, "mean", 0.0), _argument(args, kwargs, 1, "std", 1.0)
    return _draw("normal", float(mean), float(std)) if _number(mean) and _number(std) else None


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class _Store:
    """One storage's entries: ``codes`` (which of ``laws`` set each, -1 none) and ``snapshot``, its content then."""

    def __init__(self, size: int):
        import torch

        self.codes, self.laws, self.snapshot = torch.full((size,), -1), [], None


class Recorder:
    """The law every tensor entry was last set by, while `recording` a build: draws and fills in place, the random
    factories (`_factories`), `torch.nn.init`'s truncated normal and orthogonal, and what scalar arithmetic, smooth
    elementwise functions (`SMOOTH`), casts, clones, copies and item assignment make of them. A storage whose content
    is no longer what the last recorded call left (a load, any other write) is unread (`read`)."""

    def __init__(self):
        self._stores: dict[int, _Store] = {}
        self._paused = 0

    @contextlib.contextmanager
    def _pause(self):
        self._paused += 1
        try:
            yield
        finally:
            self._paused -= 1

    @staticmethod
    def _flat(t):
        """``t``'s whole storage as one dimension, or None for a tensor without a dense floating one."""
        import torch

        if t.layout != torch.strided or not t.is_floating_point() or t.is_meta or not t.numel():
            return None
        size = t.untyped_storage().nbytes() // t.element_size()
        return torch.as_strided(t.detach(), (size,), (1,), 0)

    def _valid(self, t) -> _Store | None:
        """``t``'s storage's record, if its content is still what the last recorded call left."""
        import torch

        flat = self._flat(t)
        store = None if flat is None else self._stores.get(t.untyped_storage().data_ptr())
        if store is None or store.snapshot.shape != flat.shape or store.snapshot.dtype != flat.dtype:
            return None
        return store if torch.equal(store.snapshot, flat) else None

    def _codes(self, store: _Store, t):
        import torch

        return torch.as_strided(store.codes, tuple(t.shape), t.stride(), t.storage_offset())

    def _take(self, t) -> _Store | None:
        """`_valid`, dropping the record: a write that then records nothing leaves the storage unread."""
        store = self._valid(t)
        if self._flat(t) is not None:
            self._stores.pop(t.untyped_storage().data_ptr(), None)
        return store

    def _keep(self, store: _Store, t) -> None:
        store.snapshot = self._flat(t).clone()
        self._stores[t.untyped_storage().data_ptr()] = store

    def _set(self, t, law: Draw | Fill, store: _Store | None) -> None:
        """``t``'s entries are ``law``'s; ``store``: its storage's record before the write (`_take`)."""
        if (flat := self._flat(t)) is None:
            return
        store = store or _Store(len(flat))
        store.laws.append(law)
        self._codes(store, t).fill_(len(store.laws) - 1)
        self._keep(store, t)

    def _map(self, t, law: Callable, store: _Store | None) -> None:
        """``t``'s entries were mapped in place, entry by entry: ``law`` maps their laws (None: no law, which leaves
        the storage unread); ``store``: its storage's record before (`_take`)."""
        if store is None:
            return
        codes = self._codes(store, t)
        mapped = {code: law(store.laws[code]) for code in codes.unique().tolist() if code >= 0}
        if any(found is None for found in mapped.values()):
            return
        for code, found in mapped.items():
            store.laws.append(found)
            codes[codes == code] = len(store.laws) - 1
        self._keep(store, t)

    def _derive(self, out, source, law: Callable) -> None:
        """``out`` is a new tensor whose entries are a map of ``source``'s, entry by entry: ``law`` maps their laws
        (None: no law)."""
        store = self._valid(source)
        if store is None or self._flat(out) is None or out.shape != source.shape:
            return
        if out.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
            return
        codes = self._codes(store, source)
        if bool((codes < 0).any()):
            return
        used = set(codes.unique().tolist())
        laws = [law(found) if code in used else None for code, found in enumerate(store.laws)]
        if any(laws[code] is None for code in used):
            return
        new = _Store(len(self._flat(out)))
        new.laws = laws
        self._codes(new, out).copy_(codes)
        self._keep(new, out)

    def _assign(self, target, value, store: _Store | None) -> None:
        """``target``'s entries were set to ``value`` (a number, or a tensor of its shape); ``store``: its record
        before."""
        import torch

        if _number(value):
            self._set(target, Fill(float(value)), store)
            return
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or self._flat(target) is None:
            return
        own = value.untyped_storage().data_ptr() == target.untyped_storage().data_ptr()
        if (source := store if own else self._valid(value)) is None:       # its own storage's record was taken
            return
        codes = self._codes(source, value)
        if bool((codes < 0).any()):
            return
        store = store or _Store(len(self._flat(target)))
        self._codes(store, target).copy_(codes + len(store.laws))
        store.laws.extend(source.laws)
        self._keep(store, target)

    def read(self, t) -> tuple[tuple[Draw | Fill, int], ...] | None:
        """The laws ``t``'s entries were set by, each with its entry count; None where any entry is unread."""
        with self._pause():
            store = self._valid(t)
            if store is None:
                return None
            codes, counts = self._codes(store, t).unique(return_counts=True)
            if codes[0] < 0:
                return None
            return tuple((store.laws[code], count) for code, count in zip(codes.tolist(), counts.tolist()))

    def zeroed(self, t) -> tuple[int, tuple[int, ...]] | None:
        """(dim, indices): the whole slices of ``t`` along one dimension that are exactly its entries filled with 0;
        None where there are none or they are not whole slices."""
        import torch

        with self._pause():
            if (store := self._valid(t)) is None:
                return None
            zero = torch.tensor([code for code, law in enumerate(store.laws) if law == Fill(0.0)])
            mask = torch.isin(self._codes(store, t), zero)
            for dim in range(t.dim() if bool(mask.any()) else 0):
                along = mask.movedim(dim, 0).reshape(mask.shape[dim], -1)
                if bool((along.all(1) == along.any(1)).all()):
                    return dim, tuple(along.all(1).nonzero().flatten().tolist())
            return None

    def clear(self) -> None:
        self._stores.clear()

    def _written(self, original, law: Callable):
        """``original`` (an in-place method) recording ``law(args, kwargs)`` on its tensor."""
        def method(t, *args, **kwargs):
            if self._paused:
                return original(t, *args, **kwargs)
            with self._pause():
                store = self._take(t)
                out = original(t, *args, **kwargs)
                if (found := law(args, kwargs)) is not None:
                    self._set(t, found, store)
            return out
        return method

    def _mapped(self, original, map_: Callable, in_place: bool):
        """``original`` (x -> a x + b for a number operand, ``map_(number) = (a, b)``) recording the mapped laws."""
        def method(t, *args, **kwargs):
            if self._paused:
                return original(t, *args, **kwargs)
            with self._pause():
                store = self._take(t) if in_place else None
                out = original(t, *args, **kwargs)
                if not kwargs and all(_number(x) for x in args) and out is not NotImplemented:
                    if in_place:
                        self._map(t, lambda law: _affine(law, *map_(*args)), store)
                    else:
                        self._derive(out, t, lambda law: _affine(law, *map_(*args)))
            return out
        return method

    def _made(self, original, law: Callable):
        """``original`` (a composite init) recording ``law(out, args, kwargs)`` on its result."""
        def function(*args, **kwargs):
            if self._paused:
                return original(*args, **kwargs)
            with self._pause():
                out = original(*args, **kwargs)
                if (found := law(out, args, kwargs)) is not None:
                    self._set(out, found, None)
            return out
        return function

    def _copy(self, original):
        """``Tensor.copy_`` recording its source's laws."""
        def method(t, source, *args, **kwargs):
            if self._paused:
                return original(t, source, *args, **kwargs)
            with self._pause():
                store = self._take(t)
                out = original(t, source, *args, **kwargs)
                self._assign(t, source, store)
            return out
        return method

    def _setitem(self, original):
        """``Tensor.__setitem__`` recording the assigned law on the indexed view (an index that copies is unread)."""
        def method(t, index, value):
            if self._paused:
                return original(t, index, value)
            with self._pause():
                store = self._take(t)
                original(t, index, value)
                view = t.detach()[index]
                if view.numel() and view.untyped_storage().data_ptr() == t.untyped_storage().data_ptr():
                    self._assign(view, value, store)
        return method

    def _patches(self) -> list[tuple[object, str, Callable]]:
        """(owner, attribute, its recording replacement) of everything recorded."""
        import torch

        arg, normal = _argument, _normal

        def uniform(args, kwargs):
            low, high = arg(args, kwargs, 0, "from", 0.0), arg(args, kwargs, 1, "to", 1.0)
            if not (_number(low) and _number(high)):
                return None
            return _draw("uniform", (low + high) / 2, (high - low) / math.sqrt(12))

        def fill(args, kwargs):
            value = arg(args, kwargs, 0, "value", None)
            scalar = _number(value) or (isinstance(value, torch.Tensor) and value.numel() == 1)
            return Fill(float(value)) if scalar else None

        def truncated(out, args, kwargs):
            mean, std, low, high = (arg(args, kwargs, k, name, None) for k, name in
                                    enumerate(("mean", "std", "a", "b"), start=1))
            return _truncated(mean, std, low, high) if all(map(_number, (mean, std, low, high))) else None

        def orthogonal(out, args, kwargs):
            gain = arg(args, kwargs, 1, "gain", 1)
            rows = out.shape[0]
            return _draw("orthogonal", 0.0, gain / math.sqrt(max(rows, out.numel() // rows))) if _number(gain) else None

        maps = {"mul": lambda c: (c, 0.0), "div": lambda c: (1 / c, 0.0), "add": lambda c: (1.0, c),
                "sub": lambda c: (1.0, -c), "neg": lambda: (-1.0, 0.0), "rsub": lambda c: (-1.0, c)}
        tensor = torch.Tensor
        found = [(tensor, "normal_", self._written(tensor.normal_, normal)),
                 (tensor, "uniform_", self._written(tensor.uniform_, uniform)),
                 (tensor, "fill_", self._written(tensor.fill_, fill)),
                 (tensor, "zero_", self._written(tensor.zero_, lambda args, kwargs: Fill(0.0))),
                 (tensor, "copy_", self._copy(tensor.copy_)),
                 (tensor, "__setitem__", self._setitem(tensor.__setitem__)),
                 (torch.nn.init, "orthogonal_", self._made(torch.nn.init.orthogonal_, orthogonal))]
        if hasattr(torch.nn.init, "_no_grad_trunc_normal_"):
            found.append((torch.nn.init, "_no_grad_trunc_normal_",
                          self._made(torch.nn.init._no_grad_trunc_normal_, truncated)))
        for name, map_ in (("mul", "mul"), ("__mul__", "mul"), ("__rmul__", "mul"), ("div", "div"),
                           ("__truediv__", "div"), ("add", "add"), ("__add__", "add"), ("__radd__", "add"),
                           ("sub", "sub"), ("__sub__", "sub"), ("__rsub__", "rsub"), ("neg", "neg"),
                           ("__neg__", "neg")):
            found.append((tensor, name, self._mapped(getattr(tensor, name), maps[map_], in_place=False)))
        for name, map_ in (("mul_", "mul"), ("__imul__", "mul"), ("div_", "div"), ("__itruediv__", "div"),
                           ("add_", "add"), ("__iadd__", "add"), ("sub_", "sub"), ("__isub__", "sub"),
                           ("neg_", "neg")):
            found.append((tensor, name, self._mapped(getattr(tensor, name), maps[map_], in_place=True)))
        for name in ("clone", "to", "double", "float", "half", "bfloat16", "cpu", "cuda"):
            found.append((tensor, name, self._copied(getattr(tensor, name))))
        return found

    def _copied(self, original):
        """``original`` (a clone or a cast) recording its source's laws on a result with its own storage."""
        def method(t, *args, **kwargs):
            if self._paused:
                return original(t, *args, **kwargs)
            with self._pause():
                out = original(t, *args, **kwargs)
                self._derive(out, t, lambda law: law)
            return out
        return method

    def _factories(self):
        """A mode over every torch function the build calls, however it refers to it (a patched attribute misses a
        reference taken before): the random factories are recorded, the `SMOOTH` and `IDLE` elementwise functions of
        one recorded tensor and numbers are mapped, and any other in-place function leaves its tensor unread."""
        import torch

        unit, flat = Draw("normal", 0.0, 1.0), Draw("uniform", 0.5, 1 / math.sqrt(12))
        laws = {torch.randn: lambda a, k: unit, torch.randn_like: lambda a, k: unit, torch.rand: lambda a, k: flat,
                torch.rand_like: lambda a, k: flat, torch.normal: _normal}
        recorder = self

        class Factories(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, function, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if recorder._paused or getattr(function, "__module__", None) == "torch.nn.init":
                    return function(*args, **kwargs)        # recorded by the patches around or inside it
                name = getattr(function, "__name__", "")
                in_place = (name.endswith("_") and not name.endswith("__") and name not in UNWRITTEN
                            or IN_PLACE.fullmatch(name) is not None)
                written = [t for t in (args[0] if in_place and args else None, kwargs.get("out"))
                           if isinstance(t, torch.Tensor)]
                with recorder._pause():
                    before = [recorder._take(t) for t in written]
                out = function(*args, **kwargs)
                if not isinstance(out, torch.Tensor):
                    return out
                tensors = [a for a in args if isinstance(a, torch.Tensor)]
                stem = name.removesuffix("_")
                with recorder._pause():
                    if function in laws and (law := laws[function](args, kwargs)) is not None:
                        recorder._set(out, law, None)
                    elif (stem in SMOOTH | IDLE and len(tensors) == 1 and "out" not in kwargs
                          and all(_number(a) for a in (*args, *kwargs.values()) if a is not tensors[0])):
                        def mapped(law):
                            return _mapped(law, stem, lambda x: function(*(x if a is tensors[0] else a for a in args),
                                                                         **kwargs))
                        if in_place:
                            recorder._map(out, mapped, before[0])
                        else:
                            recorder._derive(out, tensors[0], mapped)
                return out
        return Factories()

    @contextlib.contextmanager
    def recording(self):
        patches = self._patches()
        own = [(owner, name, vars(owner).get(name)) for owner, name, _ in patches]
        for owner, name, replacement in patches:
            setattr(owner, name, replacement)
        try:
            with self._factories():
                yield
        finally:
            for owner, name, original in own:
                if original is None:
                    delattr(owner, name)        # inherited: the base class's again
                else:
                    setattr(owner, name, original)


def recorded(build: Callable, read: dict, zeroed: dict) -> Callable:
    """``build`` recording its model's init calls: ``read[id(model)]`` is each parameter name's `Recorder.read`,
    ``zeroed[id(model)]`` its `Recorder.zeroed`."""
    recorder = Recorder()

    def call(config):
        with recorder.recording():
            model = build(config)
        read[id(model)] = {name: recorder.read(p) for name, p in model.named_parameters(remove_duplicate=False)}
        zeroed[id(model)] = {name: recorder.zeroed(p) for name, p in model.named_parameters(remove_duplicate=False)}
        recorder.clear()
        return model
    return call


def _read(parts, p, zeroed) -> Law:
    """The law of a parameter whose every entry a recorded call set (`Recorder.read`'s ``parts``)."""
    count = p.numel()
    if len(parts) == 1 and isinstance(parts[0][0], Fill):
        return Law("const", float(p.detach().flatten()[0]), "filled by the build")
    described = ", ".join(f"{n} of {count} entries {law.family}(mean {law.mean:g}, std {law.std:g})"
                          if isinstance(law, Draw) else f"{n} of {count} entries filled with {law.value:g}"
                          for law, n in parts)
    draws = [law for law, _ in parts if isinstance(law, Draw)]
    if len(draws) == 1 and draws[0].mean == 0 and (len(parts) == 1 or zeroed is not None and all(
            law.value == 0 for law, _ in parts if isinstance(law, Fill))):
        return Law("normal", draws[0].std, described, zeroed if len(parts) > 1 else None)
    square = sum(n * (law.value ** 2 if isinstance(law, Fill) else law.mean ** 2 + law.std ** 2) for law, n in parts)
    return Law("rescaled", math.sqrt(square / count), described)


def same_calls(a, b) -> bool:
    """Whether two `Recorder.read`s hold the same laws on the same entry counts (a NaN parameter equal to itself)."""
    if a is None or b is None:
        return a is b
    return len(a) == len(b) and all(
        n == m and type(x) is type(y) and all(u == v or (u != u and v != v) for u, v in zip(x, y))
        for (x, n), (y, m) in zip(a, b))


def base_law(p, r, parts, again, zeroed) -> Law:
    """The law of a base init ``p``: read from the calls that set it (``parts``: `Recorder.read`'s) where every entry
    has one: a fill is "const", one zero-mean draw "normal" at its exact std (``masked`` where the build zeroes whole
    slices of it, ``zeroed``: the same ones in every build, else None), anything else (a mean, entries set by several other calls) "rescaled" at its exact RMS. Entries no recorded call set are the build's own computation: kept if
    ``r``, the same build under another seed (its calls ``again``), holds the same values (a constant or a table).
    Refused: unrecorded values, and recorded calls, that differ between the seeds."""
    dtype = str(p.dtype).removeprefix("torch.")
    if p.numel() == 0:
        return Law("const", 0.0, "no entries", dtype=dtype)
    if not same_calls(parts, again):
        raise FrontendError("its init calls differ between two seeded builds (a random std, mean or fill value): "
                            "their law cannot be read")
    if parts is not None:
        return _read(parts, p, zeroed)._replace(dtype=dtype)
    if not bool(((p == r) | (p.isnan() & r.isnan())).all()):
        raise FrontendError(
            f"a random init of shape {tuple(p.shape)} that no recorded call set (a load, a tensor expression): its "
            "law cannot be read; draw it with torch.nn.init, a tensor's normal_ / uniform_, or torch.randn / rand and "
            "scalar arithmetic on them")
    flat = p.detach().flatten()
    if bool((flat == flat[0]).all()):
        return Law("const", float(flat[0]), "the same constant under both seeds", dtype=dtype)
    return Law("rescaled", rms(p), "the same table under both seeds (computed or loaded by the build)", dtype=dtype)


def plan_stated(plan, traced) -> tuple[Stated, ...]:
    """What an init plan (`frontend.Traced.init_plan`) assumes of the module's own init, per kind of parameter, each
    with ``traced``'s reading of it (`Law.reason`)."""
    def stated(name, statement, kinds):
        names = sorted(name for name, kind, _ in plan if kind in kinds)
        reasons = tuple(f"{name}: {traced.base_init[traced.engine_name(name)].reason}" for name in names)
        return (Stated(name, statement, at=tuple(names), reasons=reasons),) if names else ()

    masked = sorted(name for name, kind, _ in plan if traced.base_init[traced.engine_name(name)].masked)
    return (*((Stated("masked draw", "The build zeroes the same slices of a zero-mean draw at every size (listed): they stay zero and "
                      "the others are redrawn. The init claims read the parameter as the draw, which holds along an "
                      "axis only where the zeroed share of each fan-in stays bounded away from one.", at=tuple(masked)),)
              if masked else ()),
            *stated("module init kept", "The base init is not one zero-mean draw (each parameter's reading is "
                    "listed): the module's own tensor is kept, rescaled as a whole to the rule's RMS; only fixed "
                    "fan-in parameters reach this (the engine's init claims, zero-mean i.i.d. entries, do not cover "
                    "it).", {"rescaled"}),
            *stated("module init redrawn", "Each is one zero-mean draw, its family and exact std read from the "
                    "build's init call (listed); redrawn from the init law at the rule's std, so the family and any "
                    "dependence between the module's entries (torch's orthogonal_) are not kept.", set(DRAWN)))
