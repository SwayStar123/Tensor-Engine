"""The elementwise activations: one registry, read by the IR, the rules, the executor, the unit-scaling
constants and the frontend.


Each `Activation` says, for one activation name (what `Graph.act` records as ``fn``):

* ``scale``: its scale class (`primitives.act`). "homogeneous" activations pass any input scale through
  (relu(c x) = c relu(x)); "bounded_input" ones only behave as intended (neither saturated nor linearised)
  at O(1) inputs, so the derivation requires their input to be O(1).
* ``forward_claim``: the name of the claim (`tensor_engine.claims`) giving its output's scale exponent from
  its input's (None only where the executed map returns its input, ``preserves_values``: the rule then reads no claim).
* ``torch``: the executed function (`torch_ops.act`), a callable or the dotted path of a torch function
  (resolved on use, so that this module, and the IR importing it, do not need torch).
* ``numpy``: the same function on numpy arrays, for the float quadratures (`constants`).
* ``modules`` / ``functions`` / ``methods``: what traces to it in torch code (`frontend`): module classes,
  functions (dotted paths) and tensor-method names, called with exactly the non-default ``options`` (e.g. GELU's
  ``approximate="tanh"``; a module's options are its attributes). ``formulas``: torch functions of one tensor that
  compute it elementwise (e.g. a hand-written GELU); the frontend reads a subgraph equal to one as the activation.
* ``odd`` (the core's parity of ``program``): phi(-x) = -phi(x), so it keeps an input's parity under a sign flip of a
  random source (`provenance`).
* ``monotone`` / ``one_signed``: paired slopes have the same sign / any two values have nonnegative product.
  A trained matrix's own term needs the latter, not oddness (`assumptions.readout_coherence`).
  ``strictly_monotone``: phi has no flat piece, so it keeps (or reverses) its inputs' order (`Act.order_preserving`).
* ``ordered_below``: the input up to which the executed function keeps that order (torch's softplus steps down
  above its threshold); inf: everywhere.
* ``nonnegative``: phi(x) >= 0 at every input (one-signed of that sign), the floor `primitives.base.entry_floor` reads.
* ``zero_at_zero``: phi(0) == 0 for the executed function, which the structural-zero analysis reads (`onset`).
* ``derivative_at_zero``: the derivative selected by the executed torch autograd at its non-smooth points, used for
  constants of a degenerate zero-RMS Gaussian rather than a symmetric finite-difference convention (torch's relu'(0)
  is 0: `onset` reads phi'(0) == 0 from it).
* ``flat``: the pieces between breakpoints (or +-inf) on which phi is constant (`Act.flat_at`, `Act.forward_value`).
* ``homogeneity_claim``: the claim whose statement is phi(c y) = c phi(y) for c >= 0 for the executed function (the
  hypothesis of `claims.MLP_INIT_RATE_HOMOGENEOUS`, read by `min_width`); None where none is proved.
* ``term``: the executed function as a half-line term (`Core/MomentApi.lean`'s prefix syntax: relu, abs, leaky relu
  at the member's slope), whose Gaussian moments the verified core decides exactly (`core.half_line_moments`): the
  unit-scaling constant of a homogeneous activation is exact (`constants.act_rms`).
* ``derivative``: phi' on numpy arrays (the backward constants). ``gaussian``: its closed-form Gaussian expectations
  (`closed_forms`: the pieces of a piecewise polynomial, or exp's, sin's or exact GELU's forms); without it, or for
  what it leaves open, `constants` integrates numerically, checked inside ``program``'s certified enclosure.
* ``lipschitz`` / ``magnitude``: sup |phi'| (rounded up) and (a, b, cap) with |phi(x)| <= min(a + b |x|, cap) (cap None:
  none), what the Lipschitz certificate's rule reads (`lipschitz`; checked on a grid by `tests/test_lipschitz.py`).
* ``on_range``: for an activation Lipschitz and bounded only on a bounded input range (exp), the map from a bound M
  on the input's entries to a bound on |phi| and |phi'| there (a `lipschitz.Bound`), in place of ``lipschitz`` /
  ``magnitude``; the derivation states `assumptions.bounded_input_range` or `assumptions.subgaussian_input` and
  refuses any other input (`primitives.base.entry_tail`; claims in `primitives.act.range_claims`). ``reaches``: the
  map from a magnitude to the input at which |phi| reaches it (exp: log); `Activation.overflow` reads it at the
  execution dtype's largest finite value (exp: 11.09 in float16, 88.72 in float32, 709.78 in float64), which a known
  range M must stay below (`primitives.act.Act.lipschitz`). ``subgaussian_claims``: its forward, change and backward
  claims on a sub-Gaussian input (`assumptions.subgaussian_input`), which its rules cite there; without them such an
  input is refused. ``nonpositive``: (sup |phi|, sup |phi'|) over x <= 0 and its forward, change and backward claims
  there, read on an input the graph keeps nonpositive at every step (`assumptions.nonpositive_input`): exp of a
  nonpositive input lies in (0, 1].
* ``floored``: for an activation Lipschitz and bounded below only on inputs at least a positive m (sqrt), in place of
  ``lipschitz`` / ``magnitude``; the derivation states `assumptions.positive_input_floor` or refuses.
* ``program``: phi as a `gauss_quad.Program`, for the verified core's certified Gaussian expectations; every
  activation has one except a floored one, which is NaN on a Gaussian input's negative half (no moments). Equal to
  the executed function by test, not proof, up to ``program_excess``: sup (program - executed) >= 0, an approximation
  every certified moment states (softplus's program omits torch's threshold: x above 20, log(1 + e^-20) lower).
* ``positive_floor``: "always" when phi is at least a positive constant in every executed float dtype (the decay gate:
  e^g_min, its exp's argument bounded), or "bounded_input" when only on a bounded input (sigmoid(-M); exp, sigmoid and
  softplus underflow to 0 in float32 on a large negative one), read where a capped activation bounds it at every
  step (`primitives.act.capped`).
* ``lipschitz_claim`` / ``backward_claim``: the claims bounding its output's change by its input's and its derivative
  (the act rule's delta and backward); None reads the shared claims ACT_LIPSCHITZ / ACT_BACKWARD, which carry one
  constant and conjunct per activation reading them (a new one adds its own there, or names its own claim).
  The ``lipschitz_claim``'s `Claim.regime` is stated by every act op computing it (`Act.stated`).
* ``parameter``: for a family over one torch option (leaky_relu's ``negative_slope``), the `Parameter`; the registry
  entry is its member at the option's default, ``ACTIVATIONS[key(name, {option: value})]`` the member at ``value``.
* ``readout_bracket``: the executed Lean derivative and proved facts used to instantiate the uniform reflected
  Gaussian derivative bracket for an SGD readout certificate, or None when those facts are unavailable.

`at_zero` evaluates phi(0) == 0 and phi'(0) == 0 on the executed function, for the test that the declared facts
match it.
"""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import cached_property, lru_cache
from typing import Any, Callable

import numpy as np
from scipy.special import ndtr

from .closed_forms import Exp, Gelu, Piecewise, Sin
from .errors import DerivationError


SCALE_CLASSES = ("homogeneous", "bounded_input")


def _identity(x):
    return x


def _erf(x):
    x = np.asarray(x)
    return np.fromiter(map(math.erf, x.flat), dtype=float, count=x.size).reshape(x.shape)


# Kimi K3 Eq. 5: per-step retention is at least e^-5.
DECAY_LOG_FLOOR = -5.0
DECAY_FLOAT32_GAP = 2.0 ** -24


@dataclass(frozen=True)
class Float32Contraction:
    """An executed cap whose non-NaN outputs retain a gap after conversion to float32."""
    gap: float
    consumer_bound: float = field(init=False, repr=False)   # the executed cap: 1 - gap rounded down to float32
    execution_dtype = "float32"

    def __post_init__(self):
        if not 0.0 < self.gap < 1.0:
            raise ValueError(f"float32 contraction gap must be between zero and one, got {self.gap}")
        exact_bound = 1.0 - self.gap
        if exact_bound == 1.0:
            raise ValueError(f"float32 contraction gap is too small to represent, got {self.gap}")
        consumer_bound = np.float32(exact_bound)
        if float(consumer_bound) > exact_bound:
            consumer_bound = np.nextafter(consumer_bound, np.float32(0.0))
        object.__setattr__(self, "consumer_bound", float(consumer_bound))

    def wrap(self, fn):
        """Make the certificate part of execution rather than unchecked activation metadata."""
        if type(self) is not Float32Contraction:
            raise TypeError("Float32Contraction cannot be subclassed when creating an executor")
        return _CertifiedFloat32Contraction(fn, self, _CERTIFICATE_FACTORY_TOKEN)


_CERTIFICATE_FACTORY_TOKEN = object()


def _cap_for_float32(value, consumer_bound_value):
    import torch
    consumer_bound = torch.tensor(consumer_bound_value, dtype=torch.float32, device=value.device)
    source_bound = consumer_bound.to(dtype=value.dtype)
    source_bound = torch.where(source_bound.float() <= consumer_bound, source_bound,
                               torch.nextafter(source_bound, torch.zeros_like(source_bound)))
    return torch.minimum(value, source_bound)


@dataclass(frozen=True)
class _CertifiedFloat32Contraction:
    """Callable whose immutable certificate is inseparable from its executed cap."""
    fn: Callable
    float32_contraction: Float32Contraction
    _factory_token: object

    def __post_init__(self):
        if type(self) is not _CertifiedFloat32Contraction:
            raise TypeError("certified contraction executors cannot be subclassed")
        if self._factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("certified contraction callables must be created by Float32Contraction.wrap")
        if type(self.float32_contraction) is not Float32Contraction:
            raise TypeError("certified contraction executors require an exact Float32Contraction")

    def __call__(self, x):
        return _cap_for_float32(self.fn(x), self.float32_contraction.consumer_bound)


DECAY_CONTRACTION = Float32Contraction(DECAY_FLOAT32_GAP)


def _bounded_decay_core(x):
    import torch
    return torch.exp(DECAY_LOG_FLOOR * torch.sigmoid(x))


_BOUNDED_DECAY_EXECUTOR = DECAY_CONTRACTION.wrap(_bounded_decay_core)


def bounded_decay(x):
    """Retention gate whose conversion to float32 remains below one."""
    return _BOUNDED_DECAY_EXECUTOR(x)


def _bounded_decay_numpy(x):
    decay = np.exp(DECAY_LOG_FLOOR / (1.0 + np.exp(-x)))
    one = np.ones((), dtype=decay.dtype)
    source_predecessor = np.nextafter(one, np.zeros_like(one))
    consumer_bound = np.asarray(1.0 - DECAY_FLOAT32_GAP, dtype=decay.dtype)
    return np.minimum(decay, np.minimum(source_predecessor, consumer_bound))


def gelu_tanh(x):
    """GELU with torch's tanh approximation."""
    import torch.nn.functional as F
    return F.gelu(x, approximate="tanh")


def _gelu_tanh_formula(x):
    """GELU's tanh approximation as models write it by hand (e.g. GPT-2's ``gelu_new``)."""
    import torch
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def _gelu_tanh_numpy(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


SOFTPLUS_THRESHOLD = 20.0                          # F.softplus returns x above it
SOFTPLUS_THRESHOLD_GAP = math.log1p(math.exp(-SOFTPLUS_THRESHOLD))   # the most log(1 + e^x) exceeds x there


def sqrt_softplus(x):
    """sqrt(softplus(x)) = sqrt(log(1 + e^x)): DeepSeek-V4's router score (torch)."""
    import torch.nn.functional as F
    return F.softplus(x).sqrt()


def _softplus(x):
    return np.logaddexp(0.0, x)


def _relu6(x):
    return np.minimum(np.maximum(x, 0.0), 6.0)


def _hardsigmoid(x):
    return np.minimum(np.maximum(x / 6.0 + 0.5, 0.0), 1.0)


def _hardswish(x):
    return x * _hardsigmoid(x)


# phi as straight-line programs (`gauss_quad.Program`) for the verified core's certified Gaussian expectations; each is
# checked against the executed function (`tests/test_gauss_quad.py`).
def _abs_program(b, x):
    return b.abs(x)


def _relu6_program(b, x):
    return b.scaled(F(1, 2), b.add(b.sub(_abs_program(b, x), _abs_program(b, b.add(x, b.rat(-6)))), b.rat(6)))


def _hardsigmoid_program(b, x):
    return b.scaled(F(1, 6), _relu6_program(b, b.add(x, b.rat(3))))


def _sigmoid_program(b, x):
    return b.scaled(F(1, 2), b.add(b.rat(1), b.tanh(b.scaled(F(1, 2), x))))


def _gelu_tanh_program(b, x):
    inner = b.add(x, b.scaled(F(44715, 10 ** 6), b.mul(x, b.sq(x))))
    c = b.sqrt(b.mul(b.rat(2), b.inv(b.pi())))
    return b.mul(b.scaled(F(1, 2), x), b.add(b.rat(1), b.tanh(b.mul(c, inner))))


def _gelu_program(b, x):
    return b.mul(b.scaled(F(1, 2), x), b.add(b.rat(1), b.erf(b.mul(b.sqrt(b.rat(F(1, 2))), x))))


def _bounded_decay_program(b, x):
    """min(e^(g_min sigmoid x), the executed cap), min(a, c) = (a + c - |a - c|) / 2."""
    decay = b.exp(b.scaled(F(DECAY_LOG_FLOOR), _sigmoid_program(b, x)))
    cap = b.rat(F(DECAY_CONTRACTION.consumer_bound))
    return b.scaled(F(1, 2), b.sub(b.add(decay, cap), _abs_program(b, b.sub(decay, cap))))


def _leaky_relu_program(b, x, slope):
    return b.scaled(F(1, 2), b.add(b.scaled(1 + slope, x), b.scaled(1 - slope, _abs_program(b, x))))


def _leaky_relu_numpy(x, slope):
    return np.where(x > 0, x, x * slope)


def _leaky_pieces(slope: float) -> Piecewise:
    return Piecewise(((-math.inf, 0.0, (0.0, slope)), (0.0, math.inf, (0.0, 1.0))))


IDENTITY = Piecewise(((-math.inf, math.inf, (0.0, 1.0)),))
RELU = Piecewise(((0.0, math.inf, (0.0, 1.0)),))
RELU6 = Piecewise(((0.0, 6.0, (0.0, 1.0)), (6.0, math.inf, (6.0,))))
HARDSIGMOID = Piecewise(((-3.0, 3.0, (0.5, 1 / 6)), (3.0, math.inf, (1.0,))))
HARDSWISH = Piecewise(((-3.0, 3.0, (0.0, 0.5, 1 / 6)), (3.0, math.inf, (0.0, 1.0))))
ABS = Piecewise(((-math.inf, 0.0, (0.0, -1.0)), (0.0, math.inf, (0.0, 1.0))))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus_derivative(x):
    """torch's softplus backward: sigmoid, exactly 1 above its threshold 20."""
    return np.where(x > 20.0, 1.0, _sigmoid(x))


def _tanh_derivative(x):
    return 1.0 - np.tanh(x) ** 2


def _gelu_derivative(x):
    return ndtr(x) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _gelu_tanh_derivative(x):
    """In ATen's GeluBackward (tanh) order of operations."""
    k = math.sqrt(2.0 / math.pi)
    t = np.tanh(k * (x + 0.044715 * x * x * x))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3 * 0.044715 * x * x)


def _silu_derivative(x):
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _sigmoid_derivative(x):
    s = _sigmoid(x)
    return s * (1.0 - s)


def _bounded_decay_derivative(x):
    """exp(g sigmoid(x))' = g sigmoid'(x) exp(g sigmoid(x)); 0 where the executed cap holds the value."""
    raw = np.exp(DECAY_LOG_FLOOR * _sigmoid(x))
    capped = raw >= min(np.nextafter(1.0, 0.0), 1.0 - DECAY_FLOAT32_GAP)
    return np.where(capped, 0.0, raw * DECAY_LOG_FLOOR * _sigmoid_derivative(x))


def _sqrt_softplus_derivative(x):
    """Through torch's softplus, which is x itself above its threshold 20."""
    return _softplus_derivative(x) / (2.0 * np.sqrt(np.where(x > 20.0, x, _softplus(x))))


def _with_option(ref: str, option: str, value: float) -> Callable:
    """The torch function ``ref`` with ``option`` set to ``value`` (resolved on use)."""
    def call(x):
        return resolve(ref)(x, **{option: value})
    return call


@dataclass(frozen=True)
class Parameter:
    """The torch option an activation family is parametrised by. The engine runs a member at a value in the open
    interval (low, high); its claims hold on [low, high] (Lean binder ``lean``); an endpoint value is the registry
    activation ``ends`` names (equal as executed, forward and backward), and a value outside is refused."""
    option: str
    default: float
    low: float
    high: float
    lean: str
    ends: tuple[tuple[float, str], ...]
    member: Callable


@dataclass(frozen=True)
class ReadoutBracketFacts:
    """Lean names proving the hypotheses of the generic smooth-readout bracket theorem."""
    derivative: str
    measurable: str
    reflection: str
    nonnegative_halfline: str
    abs_bound: str


@dataclass(frozen=True)
class Activation:
    scale: str
    torch: Callable | str
    numpy: Callable
    modules: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    options: tuple[tuple[str, Any], ...] = ()
    formulas: tuple[Callable, ...] = ()
    monotone: bool = False
    strictly_monotone: bool = False
    ordered_below: float = math.inf
    one_signed: bool = False
    nonnegative: bool = False
    forward_claim: str | None = None
    zero_at_zero: bool = True
    derivative_at_zero: float = 1.0
    taylor: tuple[F, ...] | None = None     # exact Taylor coefficients at 0, degree 0 up (`jets`); None: not stated
    term: str | None = None
    derivative: Callable | None = None       # phi' on numpy arrays
    gaussian: Any = None                     # closed-form Gaussian expectations (`closed_forms`), None: quadrature
    value: float | None = None               # a family member's parameter value
    homogeneity_claim: str | None = None    # the claim proving phi(c y) = c phi(y) for c >= 0 for the executed function
    lipschitz_claim: str | None = None      # None: the shared ACT_LIPSCHITZ
    backward_claim: str | None = None       # None: the shared ACT_BACKWARD
    parameter: Parameter | None = None       # a family over one torch option
    readout_bracket: ReadoutBracketFacts | None = None
    breakpoints: tuple[float, ...] = ()      # non-smooth input locations, for Gaussian quadrature
    flat: tuple[tuple[float, float], ...] = ()   # open pieces between breakpoints (or +-inf) where phi is constant
    preserves_values: bool = False           # the executed activation returns its input unchanged
    strictly_positive: bool = False          # every finite executed output is positive
    gaussian_mean_nonzero: bool | None = None # exact property under a nondegenerate centred Gaussian
    lipschitz: float | None = None           # sup |phi'|, rounded up (required unless on_range)
    magnitude: tuple | None = None           # (a, b, cap): |phi(x)| <= min(a + b |x|, cap) (required unless on_range)
    on_range: Callable | None = None         # M -> sup over |x| <= M of |phi| and |phi'| (exp: e^M)
    floored: bool = False                    # Lipschitz only on inputs bounded below by a positive constant (sqrt)
    reaches: Callable | None = None          # on_range: magnitude -> the input where |phi| reaches it (exp: log)
    subgaussian_claims: tuple[str, str, str] | None = None   # on_range: forward, change, backward on a sub-Gaussian
    nonpositive: tuple[float, float, tuple[str, str, str]] | None = None   # on_range, x <= 0: sup |phi|, |phi'|, claims
    positive_floor: str | None = None        # bounded below by a positive constant: "always", or on a "bounded_input"
    reflection: float | None = None          # f(x) + f(-x) for every x, where constant and the function not odd
    program: Callable | None = None          # (b, x) -> slot: phi in `gauss_quad.Program` (None: floored)
    program_excess: float = 0.0              # sup (program - executed) >= 0 (softplus: torch's threshold)
    _float32_contraction: Float32Contraction | None = field(init=False, repr=False, default=None)

    @property
    def image(self) -> tuple[int, int]:
        """Its flat pieces and breakpoints (`Core/ScalarBounds.lean`'s `Hazard.image`)."""
        return len(self.flat), len(self.breakpoints)

    @cached_property
    def odd(self) -> bool:
        """phi(-x) = -phi(x): the core's parity of `program` (`gauss_quad.parities`, `Core/Parity.lean`'s
        `parity_sound`); False without a program, or without the core (`parities`' `UNKNOWN` fallback; the derivation
        then states `core.UNAVAILABLE`)."""
        from .gauss_quad import ODD, Program, parities
        if self.program is None:
            return False
        b = Program()
        out = self.program(b, b.var())
        return parities(tuple(b.instructions), (out,)) == (ODD,)

    def __post_init__(self):
        if self.scale not in SCALE_CLASSES:
            raise ValueError(f"activation scale {self.scale!r} is not one of {SCALE_CLASSES}")
        # everywhere, on a range, floored
        bounds = (self.lipschitz is not None, self.on_range is not None, self.floored)
        paired = ((self.lipschitz is None) == (self.magnitude is None)
                  and (self.on_range is None) == (self.reaches is None))
        regimes = self.subgaussian_claims is not None or self.nonpositive is not None
        if sum(bounds) != 1 or not paired or regimes and self.on_range is None:
            raise ValueError("an activation states its Lipschitz constant and magnitude bound, or (only) their bound "
                             "on a range with where it reaches a magnitude, or that it is floored")
        if (self.program is None) != self.floored:
            raise ValueError("an activation has a Gaussian-expectation program exactly when it is not floored")
        if self.forward_claim is None and not self.preserves_values:
            raise ValueError("an activation that changes its input names a forward claim")
        if self.positive_floor and not self.nonnegative or self.nonnegative and not self.one_signed:
            raise ValueError("a positive floor makes an activation nonnegative, and a nonnegative one is one-signed")
        contraction = getattr(self.torch, "float32_contraction", None)
        if contraction is not None and type(self.torch) is not _CertifiedFloat32Contraction:
            raise TypeError("activation contraction certificates must be created by Float32Contraction.wrap")
        if type(self.torch) is _CertifiedFloat32Contraction:
            object.__setattr__(self, "_float32_contraction", contraction)

    @property
    def float32_contraction(self) -> Float32Contraction | None:
        return self._float32_contraction

    def derivative_vanishes(self, x, dtype: str) -> bool:
        """Whether phi'(x) == 0 exactly as executed in ``dtype``: at 0 the declared `derivative_at_zero`, inside a
        `flat` piece, or at another breakpoint where torch's executed derivative is 0."""
        if x == 0:
            return self.derivative_at_zero == 0
        if x in self.breakpoints:
            import torch
            t = torch.tensor(float(x), dtype=getattr(torch, dtype), requires_grad=True)
            (dy,) = torch.autograd.grad(resolve(self.torch)(t), t)
            return dy.item() == 0.0
        return any(low < x < high for low, high in self.flat)

    def flat_value(self, x) -> float | None:
        """phi(x) where x lies on a `flat` piece or its ends (phi is continuous there), else None."""
        return float(self.numpy(float(x))) if any(low <= x <= high for low, high in self.flat) else None

    @property
    def zero_pieces(self) -> tuple[tuple[float, float], ...]:
        """The `flat` pieces on which phi is exactly 0."""
        return tuple(p for p in self.flat if self.flat_value(p[1] if math.isfinite(p[1]) else p[0]) == 0.0)

    def overflow(self, dtype) -> float:
        """The input bound past which an on-range phi exceeds ``dtype``'s largest finite value (`reaches`)."""
        import torch
        return self.reaches(float(torch.finfo(dtype).max))


# sup GELU' = GELU'(sqrt 2) = Phi(sqrt 2) + sqrt 2 phi(sqrt 2)
GELU_LIPSCHITZ = 0.5 * (1 + math.erf(1)) + math.exp(-1) / math.sqrt(math.pi)

@lru_cache(maxsize=64)          # one object per slope a model uses (a handful)
def _leaky_relu(slope: float) -> Activation:
    """F.leaky_relu at ``negative_slope`` s in (0, 1): x for x > 0, s x else. Positively homogeneous, monotone,
    1-Lipschitz, |phi| <= |x|, E phi(Z)^2 = (1 + s^2) v / 2 (decided by the core); torch's
    phi'(0) = s. No ``homogeneity_claim``: the Lean rule model's `Rules.actOp` has one function per name, not a
    family."""
    pieces = _leaky_pieces(slope)
    return Activation("homogeneous", _with_option("torch.nn.functional.leaky_relu", "negative_slope", slope),
                      lambda x: _leaky_relu_numpy(x, slope), modules=("torch.nn.LeakyReLU",),
                      functions=("torch.nn.functional.leaky_relu",), monotone=True, strictly_monotone=True,
                      forward_claim="ACT_LEAKY_RELU_FORWARD", term=f"leaky {F(slope).numerator} {F(slope).denominator}",
                      derivative=pieces.derivative(), gaussian=pieces, value=slope,
                      derivative_at_zero=slope, breakpoints=(0.0,), gaussian_mean_nonzero=True, lipschitz=1.0,
                      magnitude=(0.0, 1.0, None),
                      parameter=Parameter("negative_slope", 0.01, 0.0, 1.0, "s", ((0.0, "relu"), (1.0, "identity")),
                                          _leaky_relu),
                      program=lambda b, x: _leaky_relu_program(b, x, F(slope)))


class _Registry(dict):
    """Name -> `Activation`; a key ``"<family>@<value>"`` is that family's member at ``value`` (`key`)."""

    def _selection(self, name: str) -> tuple[Parameter, float] | None:
        family, separator, value = name.partition("@")
        parameter = self[family].parameter if separator and family in self else None
        if parameter is None:
            return None
        v = float(value)
        return (parameter, v) if parameter.low < v < parameter.high else None

    def __missing__(self, name: str) -> Activation:
        choice = self._selection(name)
        if choice is None:
            raise KeyError(name)
        parameter, value = choice
        return parameter.member(value)

    def probe(self, name: str) -> Activation | str | None:
        """The registration, None for a nonmember, or the parse error for a malformed family option."""
        if name in self:
            return self[name]
        try:
            choice = self._selection(name)
        except ValueError as error:  # malformed numeric option
            return f"{name}: {error}"
        if choice is None:
            return None
        parameter, value = choice
        return parameter.member(value)


def _parameter(fn: str, options: dict):
    """``fn``'s family parameter (None: not a family), refusing any other option."""
    parameter = ACTIVATIONS[fn].parameter
    if set(options) - ({parameter.option} if parameter else set()):
        raise ValueError(f"{fn}: options {options} are not its parameter")
    return parameter


def key(fn: str, params: dict) -> str:
    """The registry key of ``fn`` at these parameter values (a family member ``"<fn>@<value>"``; at the default,
    ``fn``)."""
    parameter = _parameter(fn, params)
    value = params.get(parameter.option) if parameter else None
    return fn if value is None or value == parameter.default else f"{fn}@{value!r}"


def member(fn: str, options: dict) -> tuple[str, dict]:
    """(registry name, parameter values) of ``fn`` called with these option values: an endpoint of its family is the
    activation it equals; a value outside the family's range is refused (no claim covers it)."""
    parameter = _parameter(fn, options)
    if parameter is None or parameter.option not in options:
        return fn, {}
    value = float(options[parameter.option])
    ends = dict(parameter.ends)
    if value in ends:
        return ends[value], {}
    if not parameter.low < value < parameter.high:
        raise DerivationError(f"{fn} with {parameter.option}={value}: its claims hold for {parameter.option} in "
                              f"[{parameter.low}, {parameter.high}] only (outside it is not monotone, or not "
                              "1-Lipschitz)")
    return fn, {parameter.option: value}


ACTIVATIONS = _Registry({
    "identity": Activation("homogeneous", _identity, _identity, modules=("torch.nn.Identity",),
                           monotone=True, strictly_monotone=True, preserves_values=True, lipschitz=1.0,
                           derivative=IDENTITY.derivative(), gaussian=IDENTITY,
                           magnitude=(0.0, 1.0, None), taylor=(F(0), F(1), *[F(0)] * 6), program=lambda b, x: x),
    "relu": Activation("homogeneous", "torch.nn.functional.relu", lambda x: np.maximum(x, 0.0),
                       modules=("torch.nn.ReLU",), functions=("torch.nn.functional.relu", "torch.relu"),
                       methods=("relu",), monotone=True, one_signed=True, nonnegative=True,
                       forward_claim="ACT_RELU_FORWARD", derivative_at_zero=0.0,
                       term="relu", derivative=RELU.derivative(), gaussian=RELU,
                       homogeneity_claim="ACT_RELU_FORWARD", lipschitz_claim="ACT_RELU_CHANGE",
                       breakpoints=(0.0,), flat=((-math.inf, 0.0),),
                       gaussian_mean_nonzero=True,
                       lipschitz=1.0, magnitude=(0.0, 1.0, None), program=lambda b, x: _leaky_relu_program(b, x, 0)),
    "relu6": Activation("bounded_input", "torch.nn.functional.relu6", _relu6,
                        modules=("torch.nn.ReLU6",), functions=("torch.nn.functional.relu6",), monotone=True,
                        one_signed=True, nonnegative=True, forward_claim="ACT_BOUNDED_FORWARD",
                        derivative_at_zero=0.0, derivative=RELU6.derivative(), gaussian=RELU6,
                        breakpoints=(0.0, 6.0), flat=((-math.inf, 0.0), (6.0, math.inf)), gaussian_mean_nonzero=True,
                        lipschitz=1.0, magnitude=(0.0, 1.0, 6.0), program=_relu6_program),
    "hardsigmoid": Activation("bounded_input", "torch.nn.functional.hardsigmoid", _hardsigmoid,
                              modules=("torch.nn.Hardsigmoid",), functions=("torch.nn.functional.hardsigmoid",),
                              monotone=True, one_signed=True, nonnegative=True,
                              forward_claim="ACT_HARDSIGMOID_FORWARD", zero_at_zero=False,
                              derivative_at_zero=1 / 6, breakpoints=(-3.0, 3.0), derivative=HARDSIGMOID.derivative(),
                              gaussian=HARDSIGMOID,
                              flat=((-math.inf, -3.0), (3.0, math.inf)), gaussian_mean_nonzero=True, reflection=1.0,
                              lipschitz=1 / 6,
                              magnitude=(0.5, 1 / 6, 1.0), program=_hardsigmoid_program),
    "hardswish": Activation("bounded_input", "torch.nn.functional.hardswish", _hardswish,
                            modules=("torch.nn.Hardswish",), functions=("torch.nn.functional.hardswish",),
                            forward_claim="ACT_BOUNDED_FORWARD", derivative_at_zero=0.5, breakpoints=(-3.0, 3.0),
                            derivative=HARDSWISH.derivative(), gaussian=HARDSWISH,
                            flat=((-math.inf, -3.0),), gaussian_mean_nonzero=True, lipschitz=1.5,
                            magnitude=(0.0, 1.0, None), program=lambda b, x: b.mul(x, _hardsigmoid_program(b, x))),
    "tanh": Activation("bounded_input", "torch.tanh", np.tanh, modules=("torch.nn.Tanh",),
                       functions=("torch.tanh", "torch.nn.functional.tanh"), methods=("tanh",), monotone=True,
                       strictly_monotone=True, taylor=(F(0), F(1), F(0), F(-1, 3), F(0), F(2, 15), F(0), F(-17, 315)),
                       forward_claim="ACT_BOUNDED_FORWARD", lipschitz_claim="ACT_SATURATING_CHANGE",
                       derivative=_tanh_derivative, lipschitz=1.0,
                       magnitude=(0.0, 1.0, 1.0), program=lambda b, x: b.tanh(x)),
    "gelu": Activation("bounded_input", "torch.nn.functional.gelu",
                       lambda x: 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0))),
                       modules=("torch.nn.GELU",), functions=("torch.nn.functional.gelu",),
                       forward_claim="ACT_BOUNDED_FORWARD", derivative_at_zero=0.5,
                       derivative=_gelu_derivative, gaussian=Gelu,
                       readout_bracket=ReadoutBracketFacts(
                           "Ops.geluVjp", "Coefficients.measurable_geluD", "Coefficients.geluD_neg",
                           "Coefficients.geluD_ge_half", "Coefficients.geluD_abs"),
                       gaussian_mean_nonzero=True, lipschitz=GELU_LIPSCHITZ, magnitude=(0.0, 1.0, None), program=_gelu_program),
    # tanh-approximated GELU, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))): within 0.0005 of exact GELU,
    # |gelu_tanh z| <= |z| (claims.ACT_BOUNDED_FORWARD), attained by claims.ACT_GELU_TANH_LOWER.
    # phi'(z) + phi'(-z) = 1, so sup |phi'| = phi'(1.41850...) = 1.1289931 (the root of phi''), rounded up.
    "gelu_tanh": Activation("bounded_input", gelu_tanh, _gelu_tanh_numpy,
                            modules=("torch.nn.GELU",), functions=("torch.nn.functional.gelu",),
                            options=(("approximate", "tanh"),), formulas=(_gelu_tanh_formula,),
                            forward_claim="ACT_BOUNDED_FORWARD",
                            derivative_at_zero=0.5, derivative=_gelu_tanh_derivative, gaussian_mean_nonzero=True,
                            lipschitz=1.12900, magnitude=(0.0, 1.0, None), program=_gelu_tanh_program),
    "silu": Activation("bounded_input", "torch.nn.functional.silu", lambda x: x / (1.0 + np.exp(-x)),
                       modules=("torch.nn.SiLU",), functions=("torch.nn.functional.silu",),
                       forward_claim="ACT_BOUNDED_FORWARD", derivative_at_zero=0.5,
                       derivative=_silu_derivative,
                       taylor=(F(0), F(1, 2), F(1, 4), F(0), F(-1, 48), F(0), F(1, 480), F(0)),
                       readout_bracket=ReadoutBracketFacts(
                           "Ops.siluVjp", "Coefficients.measurable_siluD", "Coefficients.siluD_neg",
                           "Coefficients.siluD_ge_half", "Coefficients.siluD_abs"),
                       gaussian_mean_nonzero=True, lipschitz=1.09984, magnitude=(0.0, 1.0, None), program=lambda b, x: b.mul(x, _sigmoid_program(b, x))),
    "sigmoid": Activation("bounded_input", "torch.sigmoid", lambda x: 1.0 / (1.0 + np.exp(-x)),
                          modules=("torch.nn.Sigmoid",), functions=("torch.sigmoid", "torch.nn.functional.sigmoid"),
                          methods=("sigmoid",), monotone=True, strictly_monotone=True, one_signed=True,
                          nonnegative=True, forward_claim="ACT_SIGMOID_FORWARD",
                          lipschitz_claim="ACT_SATURATING_CHANGE", zero_at_zero=False,
                          derivative_at_zero=0.25, positive_floor="bounded_input", strictly_positive=True,
                          derivative=_sigmoid_derivative,
                          taylor=(F(1, 2), F(1, 4), F(0), F(-1, 48), F(0), F(1, 480), F(0), F(-17, 80640)),
                          gaussian_mean_nonzero=True, reflection=1.0,
                          lipschitz=0.25, magnitude=(0.5, 0.25, 1.0), program=_sigmoid_program),
    # |c z| = c |z| (claims.ACT_ABS_FORWARD): positively homogeneous like relu, E|z|^2 = 1 exactly; even, one-signed and
    # not monotone; torch's abs'(0) = sgn(0) = 0
    "abs": Activation("homogeneous", "torch.abs", np.abs, functions=("torch.abs", "torch.absolute", "operator.abs"),
                      methods=("abs", "absolute"),
                      one_signed=True, nonnegative=True, forward_claim="ACT_ABS_FORWARD",
                      derivative_at_zero=0.0,
                      term="abs", homogeneity_claim="ACT_ABS_FORWARD", breakpoints=(0.0,),
                      derivative=ABS.derivative(), gaussian=ABS,
                      gaussian_mean_nonzero=True, lipschitz=1.0, magnitude=(0.0, 1.0, None), program=_abs_program),
    # exp(0) = 1, positive and monotone: O(1) on an O(1) input like sigmoid, but Lipschitz and bounded only on a bounded
    # input range |x| <= M (e^M; `assumptions.bounded_input_range`, else `subgaussian_input`), hence its own
    # claims
    "exp": Activation("bounded_input", "torch.exp", np.exp, functions=("torch.exp",), methods=("exp",), monotone=True,
                      strictly_monotone=True, one_signed=True, nonnegative=True, forward_claim="ACT_EXP_FORWARD",
                      zero_at_zero=False, taylor=tuple(F(1, math.factorial(k)) for k in range(8)), derivative=np.exp,
                      gaussian=Exp,
                      lipschitz_claim="ACT_EXP_LIPSCHITZ", backward_claim="ACT_EXP_BACKWARD",
                      positive_floor="bounded_input", strictly_positive=True,
                      gaussian_mean_nonzero=True, on_range=lambda m: m.exp(),
                      reaches=math.log, subgaussian_claims=("ACT_EXP_SUBGAUSSIAN_FORWARD", "ACT_EXP_SUBGAUSSIAN_CHANGE",
                                                            "ACT_EXP_SUBGAUSSIAN_BACKWARD"),
                      nonpositive=(1.0, 1.0, ("ACT_EXP_NONPOSITIVE_FORWARD", "ACT_EXP_NONPOSITIVE_CHANGE",
                                              "ACT_EXP_NONPOSITIVE_BACKWARD")),
                      program=lambda b, x: b.exp(x)),
    # |sin z| <= min(|z|, 1), |sin'| <= 1: the bounds the bounded-input rules use for tanh (output ~ input for an O(1)
    # input, 1-Lipschitz, derivative O(1)); for a large input it is not even monotone, hence the O(1)-input requirement.
    # Its forward claim is claims.ACT_BOUNDED_FORWARD; on z ~ N(0, v), E sin(z)^2 = (1 - e^(-2v))/2 is in [v/4, v] for
    # v <= 1 (claims.ACT_SIN_LOWER).
    "sin": Activation("bounded_input", "torch.sin", np.sin, functions=("torch.sin",), methods=("sin",),
                      forward_claim="ACT_BOUNDED_FORWARD",
                      taylor=(F(0), F(1), F(0), F(-1, 6), F(0), F(1, 120), F(0), F(-1, 5040)),
                      derivative=np.cos, gaussian=Sin, lipschitz=1.0, magnitude=(0.0, 1.0, 1.0),
                      program=lambda b, x: b.sin(x)),
    # exp(g_min sigmoid(x)) in [e^g_min, 1] (claims.BOUNDED_DECAY_FORWARD): O(1) whatever its input, like sigmoid
    "bounded_decay": Activation("bounded_input", _BOUNDED_DECAY_EXECUTOR, _bounded_decay_numpy,
                                functions=("tensor_engine.activations.bounded_decay",), monotone=True,
                                strictly_monotone=True, one_signed=True, nonnegative=True,
                                forward_claim="BOUNDED_DECAY_FORWARD", zero_at_zero=False,
                                derivative_at_zero=-1.25 * math.exp(-2.5), derivative=_bounded_decay_derivative,
                                positive_floor="always", gaussian_mean_nonzero=True, lipschitz=0.30197,
                                magnitude=(1.0, 0.0, 1.0), program=_bounded_decay_program),
    # router scores: positive, O(1) for an O(1) input (softplus 0 = log 2), Lipschitz 1 and 1/2 up to the executed
    # threshold's jump; for a large input softplus is linear and for a very negative one exponentially small, hence the
    # O(1)-input requirement. Executed as F.softplus (beta 1; x itself above its threshold 20, jumping by
    # log(1 + e^-20) ~ 2e-9 there: ACT_SOFTPLUS_LIPSCHITZ)
    "softplus": Activation("bounded_input", "torch.nn.functional.softplus", _softplus,
                           functions=("torch.nn.functional.softplus",), monotone=True, strictly_monotone=True,
                           ordered_below=SOFTPLUS_THRESHOLD,
                           one_signed=True, nonnegative=True, forward_claim="ACT_SOFTPLUS_FORWARD",
                           zero_at_zero=False, derivative_at_zero=0.5, derivative=_softplus_derivative,
                           lipschitz_claim="ACT_SOFTPLUS_LIPSCHITZ",
                           backward_claim="ACT_SOFTPLUS_BACKWARD", positive_floor="bounded_input",
                           gaussian_mean_nonzero=True,
                           lipschitz=1.0, magnitude=(math.log(2), 1.0, None), program=lambda b, x: b.softplus(x),
                           program_excess=SOFTPLUS_THRESHOLD_GAP),
    "sqrt_softplus": Activation("bounded_input", sqrt_softplus, lambda x: np.sqrt(_softplus(x)),
                                functions=("tensor_engine.activations.sqrt_softplus",), monotone=True,
                                ordered_below=SOFTPLUS_THRESHOLD,
                                strictly_monotone=True, one_signed=True, nonnegative=True,
                                forward_claim="ACT_SOFTPLUS_FORWARD", zero_at_zero=False,
                                derivative_at_zero=0.25 / math.sqrt(math.log(2)), derivative=_sqrt_softplus_derivative,
                                lipschitz_claim="ACT_SOFTPLUS_LIPSCHITZ", backward_claim="ACT_SOFTPLUS_BACKWARD",
                                positive_floor="bounded_input", gaussian_mean_nonzero=True, lipschitz=0.31909,
                                magnitude=(math.sqrt(math.log(2)), 0.5 / math.sqrt(math.log(2)), None),
                                program=lambda b, x: b.sqrt(b.softplus(x)),
                                program_excess=SOFTPLUS_THRESHOLD_GAP / (2 * math.sqrt(SOFTPLUS_THRESHOLD))),
    "leaky_relu": _leaky_relu(0.01),
    # sqrt' = 1 / (2 sqrt x) blows up at 0: Lipschitz (1 / (2 sqrt m)) and bounded below (sqrt m) only on an input
    # floored at a positive constant m (`assumptions.positive_input_floor`, `primitives.base.entry_floor`); refused
    # elsewhere. ms(sqrt x) = mean(x): O(1) on an O(1) input
    "sqrt": Activation("bounded_input", "torch.sqrt", np.sqrt, functions=("torch.sqrt",), methods=("sqrt",),
                       monotone=True, strictly_monotone=True, one_signed=True, nonnegative=True,
                       forward_claim="ACT_SQRT_FORWARD", derivative=lambda x: 0.5 / np.sqrt(x),
                       lipschitz_claim="ACT_SQRT_LIPSCHITZ", backward_claim="ACT_SQRT_BACKWARD",
                       gaussian_mean_nonzero=True, floored=True),
})


@dataclass(frozen=True)
class Shifted:
    """An elementwise function that is exactly an activation of its input shifted by a constant,
    f(x) = act(x + shift): traced as an offset by ``shift`` (`Graph.offset`) and then the activation, so the
    derivation needs no rule of its own. E.g. cos(x) = sin(x + pi/2): its output is O(1) even for a small input
    (the offset's max(x, 1)), which the bounded-input class alone would get wrong (it says output ~ input)."""
    activation: str
    shift: float
    functions: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()


SHIFTED: dict[str, Shifted] = {
    "cos": Shifted("sin", math.pi / 2, functions=("torch.cos",), methods=("cos",)),
}


def resolve(ref: Callable | str) -> Any:
    """A callable, or the object a dotted path names (e.g. "torch.nn.functional.relu")."""
    if not isinstance(ref, str):
        return ref
    module, _, attr = ref.rpartition(".")
    return getattr(importlib.import_module(module), attr)


@lru_cache(maxsize=None)
def at_zero(fn: str) -> tuple[bool, bool]:
    """(phi(0) == 0, phi'(0) == 0) for an activation, evaluated (value and autograd at 0, float64) on the executed
    function (`torch_functions`): the same functions `GraphModel` runs (e.g. torch's relu'(0) = 0). An activation
    missing from the registry is an error, never a guess."""
    if fn not in ACTIVATIONS:
        raise DerivationError(f"onset: activation {fn!r} is not in activations.ACTIVATIONS")
    import torch                                    # only when a graph has activations at an exact zero
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    y = resolve(ACTIVATIONS[fn].torch)(x)
    (dy,) = torch.autograd.grad(y, x)
    return y.item() == 0.0, dy.item() == 0.0


def torch_functions() -> dict[str, Callable]:
    """Name -> executed torch function (needs torch)."""
    return {name: resolve(a.torch) for name, a in ACTIVATIONS.items()}


def numpy_functions() -> dict[str, Callable]:
    """Name -> numpy function (unit-scaling quadrature)."""
    return {name: a.numpy for name, a in ACTIVATIONS.items()}


def function(table: dict[str, Callable], fn: str, read: Callable[[Activation], Callable]) -> Callable:
    """``fn``'s function in ``table`` (`torch_functions`, `numpy_functions`), or ``read`` off a family member's entry
    (`key`), which no table holds."""
    return table[fn] if fn in table else read(ACTIVATIONS[fn])


def traced_modules() -> dict[type, dict[tuple, str]]:
    """torch module class -> its non-default options -> activation name (needs torch)."""
    out: dict[type, dict[tuple, str]] = {}
    for name, a in ACTIVATIONS.items():
        for m in a.modules:
            out.setdefault(resolve(m), {})[a.options] = name
    return out


def traced_functions() -> dict[Callable, dict[tuple, str]]:
    """torch function -> its non-default options -> activation name (needs torch)."""
    out: dict[Callable, dict[tuple, str]] = {}
    for name, a in ACTIVATIONS.items():
        for f in a.functions:
            out.setdefault(resolve(f), {})[a.options] = name
    return out


def traced_formulas() -> dict[Callable, str]:
    """Hand-written formula (a torch function of one tensor) -> activation name."""
    return {formula: name for name, a in ACTIVATIONS.items() for formula in a.formulas}


def traced_methods() -> dict[str, str]:
    """tensor-method name -> activation name."""
    return {m: name for name, a in ACTIVATIONS.items() for m in a.methods}


def traced_shifted() -> tuple[dict[Callable, Shifted], dict[str, Shifted]]:
    """(torch function -> `Shifted`, tensor-method name -> `Shifted`) (needs torch)."""
    return ({resolve(f): s for s in SHIFTED.values() for f in s.functions},
            {m: s for s in SHIFTED.values() for m in s.methods})
