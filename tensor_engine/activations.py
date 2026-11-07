"""The elementwise activations: one registry, read by the IR, the rules, the executor, the unit-scaling
constants and the frontend.


Each `Activation` says, for one activation name (what `Graph.act` records as ``fn``):

* ``scale``: its scale class (`primitives.act`). "homogeneous" activations pass any input scale through
  (relu(c x) = c relu(x)); "bounded_input" ones only behave as intended (neither saturated nor linearised)
  at O(1) inputs, so the derivation requires their input to be O(1).
* ``forward_claim``: the name of the claim (`tensor_engine.claims`) giving its output's scale exponent from
  its input's (None: output ~ input, as for the identity or sin at an O(1) input).
* ``torch``: the executed function (`torch_ops.act`), a callable or the dotted path of a torch function
  (resolved on use, so that this module, and the IR importing it, do not need torch).
* ``numpy``: the same function on numpy arrays, for the unit-scaling quadrature (`constants.act_rms`).
* ``modules`` / ``functions`` / ``methods``: what traces to it in torch code (`frontend`): module classes,
  functions (dotted paths) and tensor-method names, called with exactly the non-default ``options`` (e.g. GELU's
  ``approximate="tanh"``; a module's options are its attributes). ``formulas``: torch functions of one tensor that
  compute it elementwise (e.g. a hand-written GELU); the frontend reads a subgraph equal to one as the activation.
* ``odd``: phi(-x) = -phi(x), so it keeps an input's parity under a sign flip of a random source (`provenance`).
* ``monotone`` / ``one_signed``: phi is monotone / never changes sign, which keeps a readout's coherence coefficient
  (`assumptions.readout_coherence`) at every base constant when it is also odd or one-signed (`Act.coherence_sign`).
* ``nonnegative``: phi(x) >= 0 at every input (one-signed of that sign), the floor `primitives.base.entry_floor` reads.
* ``zero_at_zero`` / ``flat_at_zero``: phi(0) == 0 / phi'(0) == 0 for the executed function (torch's relu'(0) is
  0), which the structural-zero analysis reads (`onset`).
* ``derivative_at_zero``: the derivative selected by the executed torch autograd at its non-smooth points, used for
  constants of a degenerate zero-RMS Gaussian rather than a symmetric finite-difference convention.
* ``homogeneity_claim``: the claim whose statement is phi(c y) = c phi(y) for c >= 0 for the executed function (the
  hypothesis of `claims.MLP_INIT_RATE_HOMOGENEOUS`, read by `min_width`); None where none is proved.
* ``second_moment_claim``: for a homogeneous activation, the claim whose constant ``second_moment`` is
  E[phi(z)^2] for z ~ N(0, 1), so its unit-scaling constant is exact (`constants.act_rms`; else quadrature).
* ``lipschitz`` / ``magnitude``: sup |phi'| (rounded up) and (a, b, cap) with |phi(x)| <= min(a + b |x|, cap) (cap None:
  none), what the Lipschitz certificate's rule reads (`lipschitz`; checked on a grid by `tests/test_lipschitz.py`).
* ``on_range``: for an activation Lipschitz and bounded only on a bounded input range (exp), the map from a bound M on
  the input's entries to a bound on both |phi| and |phi'| over |x| <= M (a `lipschitz.Bound`, growing at most
  exponentially in M), in place of ``lipschitz`` / ``magnitude``; the derivation then states
  `assumptions.bounded_input_range` where the graph bounds the input's entries, `assumptions.subgaussian_input` where
  it derives them sub-Gaussian at init (`primitives.base.entry_tail`), and refuses any other input. Those premises
  cite its own claims (`range_claims`).
* ``floored``: for an activation Lipschitz and bounded below only on an input floored at a positive constant m
  (sqrt: 1 / (2 sqrt m), sqrt m), in place of ``lipschitz`` / ``magnitude``; the derivation states
  `assumptions.positive_input_floor` where the graph floors its input (`primitives.base.entry_floor`) and refuses any
  other input.
* ``positive_floor``: "always" when phi is at least a positive constant at every input (the decay gate, e^-5), or
  "bounded_input" when it is on a bounded input (sigmoid(-M), e^-M), which the floor `primitives.base.entry_floor`
  reads only where a capped activation bounds the input at every step (`primitives.act._capped`).
* ``lipschitz_claim`` / ``backward_claim``: the claims bounding its output's change by its input's and its derivative
  (the act rule's delta and backward); None reads the shared claims ACT_LIPSCHITZ / ACT_BACKWARD, which cover the first
  activations (relu, tanh, sigmoid, silu, gelu); an activation they do not mention names its own.
* ``lean_vjp``: its executed backward map in Lean (`formal/TensorEngine/Ops/*.lean`, applied as ``<lean_vjp> dy x``),
  differential-tested against torch autograd of ``torch`` (`tests/test_lean_differential_elementwise.py`); the backward
  claim names it.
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
from functools import lru_cache
from typing import Any, Callable

import numpy as np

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
    _consumer_bound: float = field(init=False, repr=False)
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
        object.__setattr__(self, "_consumer_bound", float(consumer_bound))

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
        return _cap_for_float32(self.fn(x), self.float32_contraction._consumer_bound)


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


def _leaky_relu_numpy(x, slope):
    return np.where(x > 0, x, x * slope)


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
    odd: bool = False
    monotone: bool = False
    one_signed: bool = False
    nonnegative: bool = False
    forward_claim: str | None = None
    zero_at_zero: bool = True
    flat_at_zero: bool = False
    derivative_at_zero: float = 1.0
    second_moment_claim: str | None = None
    homogeneity_claim: str | None = None    # the claim proving phi(c y) = c phi(y) for c >= 0 for the executed function
    lipschitz_claim: str | None = None      # None: the shared ACT_LIPSCHITZ
    backward_claim: str | None = None       # None: the shared ACT_BACKWARD
    lean_vjp: str | None = None              # its executed backward map in Lean
    parameter: Parameter | None = None       # a family over one torch option
    readout_bracket: ReadoutBracketFacts | None = None
    breakpoints: tuple[float, ...] = ()      # non-smooth input locations, for Gaussian quadrature
    preserves_values: bool = False           # the executed activation returns its input unchanged
    strictly_positive: bool = False          # every finite executed output is positive
    gaussian_mean_nonzero: bool | None = None # exact property under a nondegenerate centred Gaussian
    lipschitz: float | None = None           # sup |phi'|, rounded up (required unless on_range)
    magnitude: tuple | None = None           # (a, b, cap): |phi(x)| <= min(a + b |x|, cap) (required unless on_range)
    on_range: Callable | None = None         # M -> sup over |x| <= M of |phi| and |phi'| (exp: e^M)
    floored: bool = False                    # Lipschitz only on inputs bounded below by a positive constant (sqrt)
    positive_floor: str | None = None        # bounded below by a positive constant: "always", or on a "bounded_input"
    _float32_contraction: Float32Contraction | None = field(init=False, repr=False, default=None)

    def __post_init__(self):
        if (self.lipschitz is None and self.magnitude is None) == (self.on_range is None and not self.floored) \
                or (self.lipschitz is None) != (self.magnitude is None) or (self.on_range and self.floored):
            raise ValueError("an activation states its Lipschitz constant and magnitude bound, or (only) their bound "
                             "on a range, or that it is floored")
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

    def range_claims(self) -> tuple[str, ...]:
        """The names of its forward, Lipschitz and backward claims, which an on-range or floored activation's input
        premises cite (`assumptions.bounded_input_range`, `subgaussian_input`, `positive_input_floor`)."""
        from . import claims
        return tuple(getattr(claims, c).name for c in (self.forward_claim, self.lipschitz_claim or "ACT_LIPSCHITZ",
                                                       self.backward_claim or "ACT_BACKWARD"))


# sup GELU' = GELU'(sqrt 2) = Phi(sqrt 2) + sqrt 2 phi(sqrt 2)
GELU_LIPSCHITZ = 0.5 * (1 + math.erf(1)) + math.exp(-1) / math.sqrt(math.pi)

@lru_cache(maxsize=None)
def _leaky_relu(slope: float) -> Activation:
    """F.leaky_relu at ``negative_slope`` s in (0, 1): x for x > 0, s x else. Positively homogeneous, monotone,
    1-Lipschitz, |phi| <= |x|, E phi(Z)^2 = (1 + s^2) v / 2 (claims.ACT_LEAKY_RELU_FORWARD, every s in [0, 1]); torch's
    phi'(0) = s. No ``homogeneity_claim``: the Lean rule model's `Rules.actOp` has one function per name, not a
    family."""
    return Activation("homogeneous", _with_option("torch.nn.functional.leaky_relu", "negative_slope", slope),
                      lambda x: _leaky_relu_numpy(x, slope), modules=("torch.nn.LeakyReLU",),
                      functions=("torch.nn.functional.leaky_relu",), monotone=True,
                      forward_claim="ACT_LEAKY_RELU_FORWARD",
                      derivative_at_zero=slope, breakpoints=(0.0,), gaussian_mean_nonzero=True, lipschitz=1.0,
                      magnitude=(0.0, 1.0, None), lean_vjp="Ops.leakyReluVjp s",
                      parameter=Parameter("negative_slope", 0.01, 0.0, 1.0, "s", ((0.0, "relu"), (1.0, "identity")),
                                          _leaky_relu))


class _Registry(dict):
    """Name -> `Activation`; a key ``"<family>@<value>"`` is that family's member at ``value`` (`key`)."""

    def __missing__(self, name: str) -> Activation:
        family, _, value = name.partition("@")
        parameter = self[family].parameter if value and dict.__contains__(self, family) else None
        if parameter is None or not parameter.low < float(value) < parameter.high:
            raise KeyError(name)
        return parameter.member(float(value))


def key(fn: str, params: dict) -> str:
    """The registry key of ``fn`` at these parameter values (a family member ``"<fn>@<value>"``; at the default,
    ``fn``)."""
    parameter = ACTIVATIONS[fn].parameter
    if set(params) - ({parameter.option} if parameter else set()):
        raise ValueError(f"{fn}: options {params} are not its parameter")
    value = params.get(parameter.option) if parameter else None
    return fn if value is None or value == parameter.default else f"{fn}@{value!r}"


def member(fn: str, options: dict) -> tuple[str, dict]:
    """(registry name, parameter values) of ``fn`` called with these option values: an endpoint of its family is the
    activation it equals; a value outside the family's range is refused (no claim covers it)."""
    parameter = ACTIVATIONS[fn].parameter
    if parameter is None or parameter.option not in options:
        return fn, {}
    value = float(options[parameter.option])
    ends = dict(parameter.ends)
    if value in ends:
        return ends[value], {}
    if not parameter.low < value < parameter.high:
        raise ValueError(f"{fn} with {parameter.option}={value}: its claims hold for {parameter.option} in "
                         f"[{parameter.low}, {parameter.high}] only (outside it is not monotone, or not 1-Lipschitz)")
    return fn, {parameter.option: value}


ACTIVATIONS: dict[str, Activation] = _Registry({
    "identity": Activation("homogeneous", _identity, _identity, modules=("torch.nn.Identity",), odd=True,
                           monotone=True, preserves_values=True, lipschitz=1.0, magnitude=(0.0, 1.0, None),
                           lean_vjp="Ops.identityVjp"),
    "relu": Activation("homogeneous", "torch.nn.functional.relu", lambda x: np.maximum(x, 0.0),
                       modules=("torch.nn.ReLU",), functions=("torch.nn.functional.relu", "torch.relu"),
                       methods=("relu",), monotone=True, one_signed=True, nonnegative=True,
                       forward_claim="ACT_RELU_FORWARD", flat_at_zero=True, derivative_at_zero=0.0,
                       second_moment_claim="ACT_RELU_FORWARD",
                       homogeneity_claim="ACT_RELU_FORWARD", breakpoints=(0.0,), gaussian_mean_nonzero=True,
                       lipschitz=1.0, magnitude=(0.0, 1.0, None), lean_vjp="Ops.reluVjp"),
    "relu6": Activation("bounded_input", "torch.nn.functional.relu6", _relu6,
                        modules=("torch.nn.ReLU6",), functions=("torch.nn.functional.relu6",), monotone=True,
                        one_signed=True, nonnegative=True, forward_claim="ACT_BOUNDED_FORWARD", flat_at_zero=True,
                        derivative_at_zero=0.0,
                        breakpoints=(0.0, 6.0), gaussian_mean_nonzero=True, lipschitz=1.0, magnitude=(0.0, 1.0, 6.0),
                        lean_vjp="Ops.relu6Vjp"),
    "hardsigmoid": Activation("bounded_input", "torch.nn.functional.hardsigmoid", _hardsigmoid,
                              modules=("torch.nn.Hardsigmoid",), functions=("torch.nn.functional.hardsigmoid",),
                              monotone=True, one_signed=True, nonnegative=True,
                              forward_claim="ACT_HARDSIGMOID_FORWARD", zero_at_zero=False,
                              derivative_at_zero=1 / 6, breakpoints=(-3.0, 3.0), gaussian_mean_nonzero=True,
                              lipschitz=1 / 6, magnitude=(0.5, 1 / 6, 1.0), lean_vjp="Ops.hardSigmoidVjp"),
    "hardswish": Activation("bounded_input", "torch.nn.functional.hardswish", _hardswish,
                            modules=("torch.nn.Hardswish",), functions=("torch.nn.functional.hardswish",),
                            forward_claim="ACT_BOUNDED_FORWARD", derivative_at_zero=0.5, breakpoints=(-3.0, 3.0),
                            gaussian_mean_nonzero=True, lipschitz=1.5, magnitude=(0.0, 1.0, None),
                            lean_vjp="Ops.hardSwishVjp"),
    "tanh": Activation("bounded_input", "torch.tanh", np.tanh, modules=("torch.nn.Tanh",),
                       functions=("torch.tanh", "torch.nn.functional.tanh"), methods=("tanh",), odd=True, monotone=True,
                       forward_claim="ACT_BOUNDED_FORWARD", lipschitz=1.0, magnitude=(0.0, 1.0, 1.0),
                       lean_vjp="Ops.tanhVjp"),
    "gelu": Activation("bounded_input", "torch.nn.functional.gelu",
                       lambda x: 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0))),
                       modules=("torch.nn.GELU",), functions=("torch.nn.functional.gelu",),
                       forward_claim="ACT_BOUNDED_FORWARD", derivative_at_zero=0.5,
                       readout_bracket=ReadoutBracketFacts(
                           "Ops.geluVjp", "Coefficients.measurable_geluD", "Coefficients.geluD_neg",
                           "Coefficients.geluD_ge_half", "Coefficients.geluD_abs"),
                       gaussian_mean_nonzero=True, lipschitz=GELU_LIPSCHITZ, magnitude=(0.0, 1.0, None),
                       lean_vjp="Ops.geluVjp"),
    # tanh-approximated GELU, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))): within 0.0005 of exact GELU,
    # |gelu_tanh z| <= |z| and the same O(1)-input behaviour; like sin it has no Lean claim of its own (output ~ input).
    # phi'(z) + phi'(-z) = 1, so sup |phi'| = phi'(1.41850...) = 1.1289931 (the root of phi''), rounded up.
    "gelu_tanh": Activation("bounded_input", gelu_tanh, _gelu_tanh_numpy,
                            modules=("torch.nn.GELU",), functions=("torch.nn.functional.gelu",),
                            options=(("approximate", "tanh"),), formulas=(_gelu_tanh_formula,),
                            derivative_at_zero=0.5, gaussian_mean_nonzero=True, lipschitz=1.12900,
                            magnitude=(0.0, 1.0, None), lean_vjp="Ops.geluTanhVjp"),
    "silu": Activation("bounded_input", "torch.nn.functional.silu", lambda x: x / (1.0 + np.exp(-x)),
                       modules=("torch.nn.SiLU",), functions=("torch.nn.functional.silu",),
                       forward_claim="ACT_BOUNDED_FORWARD", derivative_at_zero=0.5,
                       readout_bracket=ReadoutBracketFacts(
                           "Ops.siluVjp", "Coefficients.measurable_siluD", "Coefficients.siluD_neg",
                           "Coefficients.siluD_ge_half", "Coefficients.siluD_abs"),
                       gaussian_mean_nonzero=True, lipschitz=1.09984, magnitude=(0.0, 1.0, None),
                       lean_vjp="Ops.siluVjp"),
    "sigmoid": Activation("bounded_input", "torch.sigmoid", lambda x: 1.0 / (1.0 + np.exp(-x)),
                          modules=("torch.nn.Sigmoid",), functions=("torch.sigmoid", "torch.nn.functional.sigmoid"),
                          methods=("sigmoid",), monotone=True, one_signed=True, nonnegative=True,
                          forward_claim="ACT_SIGMOID_FORWARD", zero_at_zero=False,
                          derivative_at_zero=0.25, positive_floor="bounded_input", strictly_positive=True,
                          gaussian_mean_nonzero=True,
                          lipschitz=0.25, magnitude=(0.5, 0.25, 1.0), lean_vjp="Ops.sigmoidVjp"),
    # |c z| = c |z| (claims.ACT_ABS_FORWARD): positively homogeneous like relu, E|z|^2 = 1 exactly; even, one-signed and
    # not monotone; torch's abs'(0) = sgn(0) = 0
    "abs": Activation("homogeneous", "torch.abs", np.abs, functions=("torch.abs", "torch.absolute", "operator.abs"),
                      methods=("abs", "absolute"),
                      one_signed=True, nonnegative=True, forward_claim="ACT_ABS_FORWARD", flat_at_zero=True,
                      derivative_at_zero=0.0,
                      second_moment_claim="ACT_ABS_FORWARD", homogeneity_claim="ACT_ABS_FORWARD", breakpoints=(0.0,),
                      gaussian_mean_nonzero=True, lipschitz=1.0, magnitude=(0.0, 1.0, None), lean_vjp="Ops.absVjp"),
    # exp(0) = 1, positive and monotone: O(1) on an O(1) input like sigmoid, but Lipschitz and bounded only on a bounded
    # input range |x| <= M (e^M; `assumptions.bounded_input_range`, else `subgaussian_input`), hence its own
    # claims
    "exp": Activation("bounded_input", "torch.exp", np.exp, functions=("torch.exp",), methods=("exp",), monotone=True,
                      one_signed=True, nonnegative=True, forward_claim="ACT_EXP_FORWARD", zero_at_zero=False,
                      lipschitz_claim="ACT_EXP_LIPSCHITZ", backward_claim="ACT_EXP_BACKWARD",
                      positive_floor="bounded_input", strictly_positive=True,
                      gaussian_mean_nonzero=True, on_range=lambda m: m.exp(), lean_vjp="Ops.expVjp"),
    # |sin z| <= min(|z|, 1), |sin'| <= 1: the bounds the bounded-input rules use for tanh (output ~ input for an O(1)
    # input, 1-Lipschitz, derivative O(1)); for a large input it is not even monotone, hence the O(1)-input requirement.
    # No forward claim (output ~ input); E sin(Z)^2 = (1 - e^(-2v)) / 2 (claims.ACT_SIN_MOMENT).
    "sin": Activation("bounded_input", "torch.sin", np.sin, functions=("torch.sin",), methods=("sin",), odd=True,
                      lipschitz=1.0, magnitude=(0.0, 1.0, 1.0), lean_vjp="Ops.sinVjp"),
    # exp(g_min sigmoid(x)) in [e^g_min, 1] (claims.BOUNDED_DECAY_FORWARD): O(1) whatever its input, like sigmoid
    "bounded_decay": Activation("bounded_input", _BOUNDED_DECAY_EXECUTOR, _bounded_decay_numpy,
                                functions=("tensor_engine.activations.bounded_decay",), monotone=True,
                                one_signed=True, nonnegative=True, forward_claim="BOUNDED_DECAY_FORWARD",
                                zero_at_zero=False,
                                derivative_at_zero=-1.25 * math.exp(-2.5),
                                positive_floor="always", gaussian_mean_nonzero=True, lipschitz=0.30197,
                                magnitude=(1.0, 0.0, 1.0),
                                lean_vjp="Ops.boundedDecayVjp"),
    # router scores: positive, O(1) for an O(1) input (softplus 0 = log 2), Lipschitz 1 and 1/2; for a large input
    # softplus is linear and for a very negative one exponentially small, hence the O(1)-input requirement. Executed as
    # F.softplus (beta 1; x itself above its threshold 20, within e^-20 of log(1 + e^x))
    "softplus": Activation("bounded_input", "torch.nn.functional.softplus", _softplus,
                           functions=("torch.nn.functional.softplus",), monotone=True, one_signed=True,
                           nonnegative=True, forward_claim="ACT_SOFTPLUS_FORWARD",
                           zero_at_zero=False, derivative_at_zero=0.5, lipschitz_claim="ACT_SOFTPLUS_LIPSCHITZ",
                           backward_claim="ACT_SOFTPLUS_BACKWARD", positive_floor="bounded_input",
                           gaussian_mean_nonzero=True,
                           lipschitz=1.0, magnitude=(math.log(2), 1.0, None)),
    "sqrt_softplus": Activation("bounded_input", sqrt_softplus, lambda x: np.sqrt(_softplus(x)),
                                functions=("tensor_engine.activations.sqrt_softplus",), monotone=True,
                                one_signed=True, nonnegative=True, forward_claim="ACT_SOFTPLUS_FORWARD",
                                zero_at_zero=False,
                                derivative_at_zero=0.25 / math.sqrt(math.log(2)),
                                lipschitz_claim="ACT_SOFTPLUS_LIPSCHITZ", backward_claim="ACT_SOFTPLUS_BACKWARD",
                                positive_floor="bounded_input", gaussian_mean_nonzero=True, lipschitz=0.31909,
                                magnitude=(math.sqrt(math.log(2)), 0.5 / math.sqrt(math.log(2)), None)),
    "leaky_relu": _leaky_relu(0.01),
    # sqrt' = 1 / (2 sqrt x) blows up at 0: Lipschitz (1 / (2 sqrt m)) and bounded below (sqrt m) only on an input
    # floored at a positive constant m (`assumptions.positive_input_floor`, `primitives.base.entry_floor`); refused
    # elsewhere. ms(sqrt x) = mean(x): O(1) on an O(1) input
    "sqrt": Activation("bounded_input", "torch.sqrt", np.sqrt, functions=("torch.sqrt",), methods=("sqrt",),
                       monotone=True, one_signed=True, nonnegative=True, forward_claim="ACT_SQRT_FORWARD",
                       lipschitz_claim="ACT_SQRT_LIPSCHITZ", backward_claim="ACT_SQRT_BACKWARD", strictly_positive=True,
                       gaussian_mean_nonzero=True, floored=True, lean_vjp="Ops.sqrtVjp"),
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


def of_scale(scale: str) -> set[str]:
    """The activations of one scale class."""
    if scale not in SCALE_CLASSES:
        raise ValueError(f"unknown scale class {scale!r}; one of {SCALE_CLASSES}")
    return {name for name, a in ACTIVATIONS.items() if a.scale == scale}


def resolve(ref: Callable | str) -> Any:
    """A callable, or the object a dotted path names (e.g. "torch.nn.functional.relu")."""
    if not isinstance(ref, str):
        return ref
    module, _, attr = ref.rpartition(".")
    return getattr(importlib.import_module(module), attr)  # test-select: torch, or this module


@lru_cache(maxsize=None)
def at_zero(fn: str) -> tuple[bool, bool]:
    """(phi(0) == 0, phi'(0) == 0) for an activation, evaluated (value and autograd at 0, float64) on the executed
    function (`torch_functions`): the same functions `GraphModel` runs (e.g. torch's relu'(0) = 0). An activation
    missing from the registry is an error, never a guess."""
    if fn not in ACTIVATIONS:
        raise NotImplementedError(f"onset: activation {fn!r} is not in activations.ACTIVATIONS")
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
