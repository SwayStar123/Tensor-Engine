"""Batch and duration exponents derived from training scales and transform data."""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import BATCH_COUPLED_STATISTICS, MOVING_BETA_STEP_BOUND, Choice, Stated
from .calculus import (MemoryClass, MemoryClocks, Optimizer, ResponseScope, Transform, TransformRuleData,
                       transform_rule_data)
from .claims import (SDE_FILTER_PARTIAL_SUM, SDE_FILTERED_NOISE, SDE_FIXED_INTEGRATED_COVARIANCE,
                     SDE_FIXED_MATCHING, SDE_FIXED_MEAN_RESPONSE, SDE_HORIZON_RESPONSE, SDE_MOMENT_CANDIDATE,
                     SDE_STEP_DIFFUSION, SDE_STEP_RMS, SDE_STEPS, SDE_TRANSFORM_RESPONSE)
from .exponents import Mono
from .graph import Graph

if TYPE_CHECKING:
    from .solve import Derivation

B = Mono.of(batch=1)
D = Mono.of(tokens=1)
H = B - D


@dataclass(frozen=True)
class Exposure:
    """A parameter's fraction of the data: an exact reference value and its scaling monomial."""
    scale: Mono = Mono()
    constant: Fraction = Fraction(1)

    def __post_init__(self):
        if isinstance(self.constant, bool) or not isinstance(self.constant, (int, Fraction)):
            raise ValueError("exposure constant must be an exact rational")
        object.__setattr__(self, "constant", Fraction(self.constant))
        if self.constant <= 0:
            raise ValueError("exposure constant must be positive")


def parameter_exposures(graph: Graph) -> dict[str, Exposure]:
    """Per-parameter data factors read by batch/duration clocks from routed supports."""
    uses: dict[str, list[tuple[str, Exposure]]] = {name: [] for name in graph.params}
    for op in graph.ops:
        if op.param is None or op.attrs.get("parameter_detached"):
            continue
        over = op.attrs.get("support_over")
        exposure = Exposure()
        if over is not None:
            exposure = Exposure(op.attrs["exposure_scale"], op.attrs["exposure_constant"])
        uses[op.param.name].append((op.output.name, exposure))
    result = {}
    for name, entries in uses.items():
        distinct = {exposure for _, exposure in entries}
        if len(distinct) > 1:
            details = ", ".join(f"{op}={exposure}" for op, exposure in entries)
            raise ValueError(f"{name}: parameter uses have different data exposures: {details}")
        result[name] = next(iter(distinct), Exposure())
    return result


def parameter_schedules(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale],
                        parameter_scales: Mapping[str, Mono] | None = None) -> dict[str, ScheduleExponents]:
    """Each trainable parameter's `schedule` at its exposure, under ``training`` (one scale, or one per parameter);
    ``parameter_scales``: the stored scales gradient-coupled L2 holds (`schedule`'s ``parameter_scale``); each carries
    `BATCH_COUPLED_STATISTICS` where the derivation states it."""
    exposures = parameter_exposures(d.graph)
    coupled = (BATCH_COUPLED_STATISTICS,) if BATCH_COUPLED_STATISTICS in d.stated else ()
    result = {}
    for name, r in d.params.items():
        if not r.param.trainable:
            continue
        if isinstance(training, Mapping) and name not in training:
            raise ValueError(f"{name}: missing batch/duration assumptions")
        group = training[name] if isinstance(training, Mapping) else training
        data = optimizer.rule_data_for(r.param, r.geometry)
        if data.memory_class is not MemoryClass.FIXED and data.transform.cap is not None:
            raise ValueError(f"{name}: transform {data.transform} counts a rank R under {data.memory_class.value} "
                             "memory: past step one R is lifted by its lag count (`calculus.LAG_LIFT`), which moves "
                             "with the memory clocks along batch and duration, and the schedule does not derive it")
        try:
            scheduled = schedule(data, group, exposure=exposures[name],
                                 parameter_scale=(parameter_scales or {}).get(name))
        except ValueError as error:
            raise ValueError(f"{name}: transform {optimizer.transform_for(r.param, r.geometry)}: {error}") from error
        result[name] = replace(scheduled, assumes=scheduled.assumes + coupled)
    return result


LOG_RATIO_BOUNDARY_TOL = 1e-12

NO_JOINT_DRIFT_DIFFUSION_SCALING = (
    "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
)
NO_ISO_HORIZON_FAMILY = (
    "no iso-horizon family: the mean gradient and the step's gradient noise violate 2 * mean_gradient - "
    "2 * step_noise = batch/tokens, so the run's drift and diffusion do not both stay Theta(1)"
)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states; "
    "relaxation clocks and decay are fixed in normalised time. This needs a family: the mean gradient A, read at the "
    "parameter's own batch and tokens, scales as the step's noise times (B/D)^1/2, and the displacement to travel is "
    "Theta(1); off it (a fixed force, a single step) the loss-optimal lr depends on the displacement and is refused. "
    "The constant decay horizon is a trajectory-matching choice; it is not by itself a claim of final-loss optimality.",
)
FIXED_MEMORY_RESPONSE = Stated(
    "fixed-memory stationary response",
    "At each scale the transform has a stationary averaged response and integrated covariance under its fixed memory recurrence.",
)
DECLARED_RESPONSE = Stated(
    "declared transform response",
    "The stationary mean response and integrated covariance are stated for the declared memory clocks.",
)
COUPLED_L2_BALANCE = Stated(
    "coupled L2 force balance",
    "Gradient-coupled L2 balances the mean force at the parameter scale, taken as the init scale (width only, no batch or duration dependence), so lambda * theta scales as the first-moment scale.",
)
SLOW_MEMORY_RESPONSE = Stated(
    "slow-memory OU limit",
    "The filter relaxation clock scales with the training horizon and its state converges jointly with the parameters.",
)
CENTRED_RESPONSE_SUSCEPTIBILITY = Stated(
    "centred response with nonzero susceptibility",
    "The declared transform response has finite, nonzero linear susceptibility and the stated covariance bound.",
)
CENTRED_RESPONSE_LAW = Stated(
    "centred fixed-memory response law",
    "Stated, not proved: m = A + (q - 1)b, Gamma = 2qb, and matching requires 2m - Gamma = h.",
)
HYBRID_LIMIT = Stated(
    "hybrid two-moment limit",
    "The first-moment filter has fixed memory, the running second moment has a B/D clock, and their joint limit exists.",
)
STEP_DIFFUSION_RESPONSE = Stated(
    "linear step-diffusion response",
    "One step's batch noise moves the parameter, over the rest of the run, by lr times the update's response to it "
    "times its filter's lifetime weight (claim sde_step_diffusion, truncated at the run's end as in _filter_gain). "
    "For an update linear in its first moment (slow or hybrid memory) the response is the batch noise times the "
    "second moment's factor; a bias-corrected EMA counts weight one (its correction adds at most a log factor for steps "
    "inside the first filter memory). A fixed or declared response carries the noise through the square root of "
    "its integrated covariance, whose per-step covariance already sums the filter.",
)
FILTERED_RMS = Stated(
    "filtered step RMS",
    "One step's RMS is lr times the transform output at its states' RMS. The bias-corrected first moment's RMS^2 is "
    "its mean^2 plus independent per-step noise times the EMA's squared-weight sum over the run, constants dropped "
    "(so only a clock that is a power of B/D compares with 1/steps), mean and noise compared at the dominance's base "
    "A/sigma; an uncorrected filter multiplies it by its partial sum (heavy ball: min(steps, 1/(1 - beta))).",
)
FORGETTING_CONDITION = Stated(
    "first-moment forgetting condition",
    "Across a regime change, kappa1 * Delta_s >= 1/2 log D + log(|m0|/sigma).",
)


class StationaryResponse(Choice):
    CENTRED = "centred"
    SKEWED = "skewed"
    UNDETERMINED = "undetermined"


class Innovations(Choice):
    """The law of the iid gradient innovations of a fixed-memory step: Gaussian (the response claims need it; it
    implies the sign symmetry the offset claims need), or sign-symmetric only."""
    GAUSSIAN = "gaussian"
    SIGN_SYMMETRIC = "sign_symmetric"


class SkewBatchRegime(Choice):
    ABOVE = "above_sqrt_duration"
    CRITICAL = "sqrt_duration"
    BELOW = "below_sqrt_duration"


class EpsilonResponse(Choice):
    CO_SCALED = "co_scaled"
    FIXED_DOMINANT = "fixed_dominant"
    UNDETERMINED = "undetermined"


class CorrectorStatus(Choice):
    ZERO = "zero"
    COMPUTED = "computed"
    NOT_CERTIFIED = "not_certified"


class CertificateStatus(Choice):
    PASSED = "passed"
    FAILED = "failed"
    UNCHECKED = "unchecked"


@dataclass(frozen=True)
class TrainingScale:
    """Inputs for batch/duration scaling and its certificates."""
    mean_gradient: Mono = Mono()   # A; `schedule` reads it at each parameter's own batch and tokens (exposure)
    token_noise: Mono = Mono()
    axis_ranges: tuple[tuple[str, float, float], ...] = ()
    regime_change: bool = False
    stationary_response: StationaryResponse | None = None
    stationary_mean_response: Mono | None = None
    integrated_covariance: Mono | None = None
    skew_batch_regime: SkewBatchRegime | None = None
    epsilon_response: EpsilonResponse | None = None
    corrector_status: CorrectorStatus = CorrectorStatus.NOT_CERTIFIED
    eps_bias: float | None = None
    rho3: float | None = None
    mean_noise_ratio: float | None = None   # A / sigma where every scaled axis is 1 (absolute units): a convention
    innovations: Innovations | None = Innovations.GAUSSIAN      # None: no law, every read law stated instead

    @classmethod
    def weak_force(cls, *axes: str) -> "TrainingScale":
        """The execution convention sigma fixed, A ~ sigma D^-1/2 (`schedule` reads D at the parameter's own tokens, so
        this is each parameter's iso-horizon family), with noise dominant at the base point (a convention asserted there,
        not derived) of batch, tokens and ``axes``: the axes a parameter's exposure moves its effective batch along
        (`parameter_exposures`)."""
        return cls(Mono.of(tokens="-1/2"), axis_ranges=tuple((axis, 1, 1) for axis in ("batch", "tokens", *axes)),
                   mean_noise_ratio=0.5)

    def __post_init__(self):
        for name, choice in (("stationary_response", StationaryResponse),
                             ("skew_batch_regime", SkewBatchRegime),
                             ("epsilon_response", EpsilonResponse),
                             ("corrector_status", CorrectorStatus),
                             ("innovations", Innovations)):
            value = getattr(self, name)
            if value is not None:
                try:
                    object.__setattr__(self, name, choice(value))
                except ValueError:
                    raise ValueError(f"unknown {name.replace('_', ' ')}") from None
        seen = set()
        for axis, low, high in self.axis_ranges:
            if axis in seen or low <= 0 or high < low:
                raise ValueError(f"invalid axis range {axis}={low}..{high}")
            seen.add(axis)
        if self.mean_noise_ratio is not None and self.mean_noise_ratio <= 0:
            raise ValueError("mean_noise_ratio must be positive")
        if self.rho3 is not None and self.rho3 < 0:
            raise ValueError("rho3 must be nonnegative")
        if self.eps_bias is not None and self.eps_bias < 0:
            raise ValueError("eps_bias must be nonnegative")
        if self.innovations is not None and (self.rho3 is not None or self.eps_bias is not None
                                             or self.stationary_response is StationaryResponse.SKEWED):
            raise ValueError("innovations are a symmetric law; the skew certificate inputs (rho3, eps_bias) and a "
                             "skewed stationary response describe a skewed one: pass innovations=None")

    def _dominant(self, label: str, noise: Mono) -> tuple[Mono | None, str | None]:
        if self.mean_gradient == noise:
            if self.mean_noise_ratio is None:
                return noise, None
            return self.mean_gradient, None
        if self.mean_noise_ratio is None:
            return None, f"{label}: A/sigma at the base point is not stated"
        ratio = self.mean_gradient - noise
        ranges = dict((axis, (low, high)) for axis, low, high in self.axis_ranges)
        missing = sorted(axis for axis, power in ratio.powers if power and axis not in ranges)
        if missing:
            return None, f"{label}: A and noise have different exponents but no range is stated for {', '.join(missing)}"
        axes = sorted(ranges)
        log_ratios = [math.log(self.mean_noise_ratio) + sum(
            float(power) * math.log(dict(zip(axes, point))[axis]) for axis, power in ratio.powers
        ) for point in itertools.product(*(ranges[a] for a in axes))]
        if any(abs(value) <= LOG_RATIO_BOUNDARY_TOL for value in log_ratios):
            return None, f"{label}: A and noise meet at a boundary of the stated axis ranges"
        if min(log_ratios) < -LOG_RATIO_BOUNDARY_TOL and max(log_ratios) > LOG_RATIO_BOUNDARY_TOL:
            return None, f"{label}: A and noise cross inside the stated axis ranges"
        return (self.mean_gradient if min(log_ratios) > LOG_RATIO_BOUNDARY_TOL else noise), None

    def moments(self, *, batch: Mono = B, tokens: Mono = D,
                require_first: bool = True) -> tuple[Mono | None, Mono | None, Stated, str | None]:
        noise_a = SDE_MOMENT_CANDIDATE.exponent(source=self.token_noise, axis=tokens)[0]
        noise_b = SDE_MOMENT_CANDIDATE.exponent(source=self.token_noise, axis=batch)[0]
        a, error_a = self._dominant("first moment a", noise_a)
        b, error_b = self._dominant("root second moment b", noise_b)
        ranges = ", ".join(f"{n} in [{lo:g},{hi:g}]" for n, lo, hi in self.axis_ranges) or "no axis range"
        relative = "unstated" if self.mean_noise_ratio is None else f"{self.mean_noise_ratio:g}"
        assumption = Stated("two-moment dominance", f"A/sigma = {relative} where every scaled axis equals 1 (absolute "
                            f"units) stays on one side of 1 over the corners of {ranges} (log-space tolerance "
                            f"{LOG_RATIO_BOUNDARY_TOL:g}; near A = sigma neither regime's exponent holds, and the log D "
                            f"forgetting time of a regime change is stated only under regime_change), A scaling as "
                            f"{self.mean_gradient} and one use's gradient noise sigma as {self.token_noise}; the "
                            "step's noise sigma / sqrt(P_noise) is read as sigma B^-1/2, so P_noise / B is fixed along the "
                            "scaled axes (not derived along width and depth).")
        return a, b, assumption, (error_a if require_first else None) or error_b


@dataclass(frozen=True)
class Undetermined:
    reason: str

    def __str__(self):
        return f"undetermined ({self.reason})"


@dataclass(frozen=True)
class ScheduleExponents:
    steps: Mono
    lr: Mono | Undetermined
    update: Mono | Undetermined    # one step's entry RMS (claim SDE_STEP_RMS), not the mean response
    gain: Mono | Undetermined      # the executed first moment over the bias-corrected EMA (`_filter_gain`)
    eps: Mono | Undetermined | None
    weight_decay: Mono | Undetermined
    weight_decay_decoupled: Mono | Undetermined
    weight_decay_gradient_coupled: Mono | Undetermined | None
    one_minus_beta1: Mono
    one_minus_beta2: Mono
    exposure: Exposure
    step_diffusion: Mono | Undetermined   # RMS lifetime displacement of one step's batch noise (SDE_STEP_DIFFUSION)
    assumes: tuple[Stated, ...] = field(repr=False)
    response_source: str = "transform"
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    offset_certificate_status: CertificateStatus = field(default=CertificateStatus.UNCHECKED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)

    @property
    def axes(self) -> frozenset[str]:
        """The axes its exponents move along: batch, tokens and the exposure's."""
        return frozenset({"batch", "tokens"} | self.exposure.scale.axes)


def momentum_filter_tau(transform: Transform | TransformRuleData, betas) -> float:
    """S3/S2^(3/2), S_p = sum_k |h_k|^p, for the filter returned by a transform."""
    filt = transform.momentum_filter(betas)
    return filt.power_sum(3) / filt.power_sum(2) ** 1.5


def _claim_names(claims) -> str:
    return ", ".join(claim.name for claim in claims)


def _has_joint_scaling(m: Mono, gamma: Mono, horizon: Mono) -> bool:
    return SDE_FIXED_MATCHING.exponent(mean_response=m, integrated_covariance=gamma)[0] == horizon


MEMORY_PROBES = ((0.99, 0.9999), (0.999, 0.9999), (0.99, 0.99999))     # base, beta1 moved, beta2 moved


def _beta_power(at_base: float, at_moved: float, index: int) -> int | None:
    """The integer exponent of a positive quantity in 1 - beta_(index + 1), read between ``MEMORY_PROBES``' base and the
    probe moving that beta (None: no integer within 0.02; the shipped forms sit O(1 - beta) <= 0.004 off one)."""
    span = math.log((1 - MEMORY_PROBES[0][index]) / (1 - MEMORY_PROBES[1 + index][index]))
    power = math.log(at_base / at_moved) / span
    return round(power) if abs(power - round(power)) <= 0.02 else None


def _tail_clock(ratios: list[float], clocks: MemoryClocks) -> Mono | None:
    """The clock of a tail decaying at r (memory 1 / (1 - |r|)): 1 - |r| ~ (1 - beta1)^p1 (1 - beta2)^p2 at
    ``MEMORY_PROBES``, so (1 - beta1) / 400 counts as beta1's clock."""
    p1, p2 = (_beta_power(1 - abs(ratios[0]), 1 - abs(ratios[1 + index]), index) for index in (0, 1))
    return None if p1 is None or p2 is None else clocks.first * p1 + clocks.second * p2


def _memory_error(data: TransformRuleData, clocks: MemoryClocks) -> str | None:
    """Why the executed first moment's memory does not move with the declared first clock: every geometric tail of its
    filters must decay on that clock (`_tail_clock`); a filter without a tail has fixed memory."""
    if clocks.first == Mono() and clocks.second == Mono():
        return None         # fixed clocks: betas are held constant, so any executed tail (whatever it reads) is O(1) memory
    name = data.transform.name
    try:
        filters = [[getattr(data, kind)(betas) for betas in MEMORY_PROBES]
                   for kind in ("momentum_filter", "step_scale_filter")]
    except NotImplementedError:
        return f"transform {name} declares no executed momentum filter, so its memory is unchecked"
    for probed in filters:
        if len({(len(f.taps), len(f.tails)) for f in probed}) != 1:
            return f"transform {name}: first-moment filter {probed[0]} changes its taps or tails with the betas"
        tails = [_tail_clock([f.tails[index][1] for f in probed], clocks) for index in range(len(probed[0].tails))]
        if None in tails:
            return f"transform {name}: first-moment filter {probed[0]} decays at no integer power of 1 - beta1, 1 - beta2"
        for clock in tails or [Mono()]:
            if clock != clocks.first:
                return (f"transform {name}: first-moment filter {probed[0]} has memory clock {clock}, not the declared "
                        f"{data.memory_class.value} first-moment clock {clocks.first}")
    return None


def _response_stays_stated(scale: TrainingScale, scope: ResponseScope, betas, eps_response, *,
                           declared_response: bool, fixed: bool) -> str | None:
    """Why a stated innovation law leaves a response with claims stated (None: the law derives it)."""
    if declared_response:
        return "the declared response and covariance win"
    if fixed and scale.stationary_response is StationaryResponse.CENTRED:
        return "the user states the response as centred, which wins (the offset is still certified)"
    if scale.innovations is not Innovations.GAUSSIAN:
        return "the response claims need Gaussian innovations, and only a sign-symmetric law is stated"
    if eps_response is not EpsilonResponse.CO_SCALED:
        return "the response claims are for an eps co-scaled with the noise, not a fixed one"
    if betas is not None and not scope.window_holds(betas):
        return (f"the response claims hold uniformly over the window only when {scope.window} ({scope.window_why}), "
                f"and the betas {betas} violate it")
    return None


def _gaussian_response_assumption(data: TransformRuleData, scope: ResponseScope, betas, joint: str = "") -> Stated:
    """What the transform's response claims prove under iid Gaussian innovations, and what stays assumed (``joint``:
    the memory class's own joint limit, for a class whose exponents the claims do not read)."""
    checked = "betas not given, so not checked" if betas is None else f"checked at betas {betas}"
    return Stated("iid Gaussian innovations, frozen parameter",
                  f"Proved in Lean for the executed step under iid Gaussian innovations: {scope.proved} "
                  f"({_claim_names(data.response_claims)}). Uniform over the window when {scope.window} "
                  f"({checked}): {scope.window_why}. {scope.gaps}{joint}")


def _fixed_offset_assumption(data: TransformRuleData, scale: TrainingScale, betas,
                             exposure: Exposure) -> tuple[Stated, CertificateStatus]:
    if scale.innovations is not None and data.centring_claims:
        return (Stated("independent sign-symmetric innovations",
                       "The gradient innovations are independent across steps and across the entries the step's second "
                       "moment pools, each with a sign-symmetric law and E|xi| < infinity (the laws need not be "
                       "identical: pooled entries may differ in scale or shape), so, for constant betas and a frozen "
                       "parameter, the offset of the fixed-memory step is exactly zero at every batch size, with no B "
                       f"versus sqrt(D) condition ({_claim_names(data.centring_claims)})."),
                CertificateStatus.PASSED)
    base = "Centred limit requires b_B=o(sqrt(h));"
    if not data.entrywise:
        return (Stated("fixed-memory offset condition", base + " control of joint third cumulants is required."),
                CertificateStatus.UNCHECKED)
    if betas is None:
        status = "unchecked because the executed filter is not known"
    elif scale.rho3 is None or scale.eps_bias is None:
        missing = ", ".join(name for name, value in (("rho3", scale.rho3), ("eps_bias", scale.eps_bias))
                            if value is None)
        status = f"unchecked because {missing} is not stated"
    else:
        ranges = dict((axis, (low, high)) for axis, low, high in scale.axis_ranges)
        batch_scale = B + exposure.scale
        token_scale = D + exposure.scale
        required = sorted(batch_scale.axes | token_scale.axes)
        missing = [axis for axis in required if axis not in ranges]
        if missing:
            status = f"unchecked because ranges are not stated for {', '.join(missing)}"
        else:
            lhs = max(
                2 * scale.rho3 * momentum_filter_tau(data, betas)
                * (float(exposure.constant) * token_scale.value(dict(zip(required, point)))) ** 0.5
                / (float(exposure.constant) * batch_scale.value(dict(zip(required, point))))
                for point in itertools.product(*(ranges[axis] for axis in required))
            )
            status = f"{'passes' if lhs <= scale.eps_bias else 'fails'} over the stated ranges ({lhs:.6g} <= {scale.eps_bias:g})"
    certificate = (CertificateStatus.PASSED if status.startswith("passes") else
                   CertificateStatus.FAILED if status.startswith("fails") else CertificateStatus.UNCHECKED)
    return (Stated("fixed-memory offset condition",
                   base + " sufficient scalar condition 2*rho3*tau_w*sqrt(D)/B <= eps_bias " + status + "."),
            certificate)


def _filter_moment_scales(memory: MemoryClass, a: Mono, b: Mono) -> tuple[Mono, Mono]:
    # With fixed memory, the first-moment filter averages O(1) steps (adam_clock_rule.md). This is the drift's linear
    # response under each memory class's law, not the step RMS (`_filter_rms`), so it keeps its own choice.
    return (b, b) if memory is MemoryClass.FIXED else (a, b)


def _averaging(clock: Mono) -> tuple[Mono | None, str | None]:
    """Exponent of max(1 - beta, 1 / steps), 1 / steps = B/D (claim SDE_FILTERED_NOISE). A clock (B/D)^p is the larger
    for p <= 1 (many steps); any other clock is only comparable up to the constants dropped (FILTERED_RMS)."""
    p = clock.get("batch")
    if clock != H * p:
        return None, f"EMA clock {clock} is not a power of B/D, so it is not comparable with 1/steps"
    return (clock if p <= 1 else H), None


def _filter_gain(data: TransformRuleData, clock: Mono) -> tuple[Mono | None, str | None]:
    """Exponent of the executed first moment over the bias-corrected EMA: its filter's partial sum over the run unless
    the transform divides it out. A geometric filter h_0 = a, h_j = c r^j with r = beta1 and a, c > 0 of one exponent
    p in 1 - r sums to Theta(c min(k, 1 / (1 - r))) over k steps (claim SDE_FILTER_PARTIAL_SUM): p = 1 for an EMA
    (gain O(1)), p = 0 for heavy ball and Nesterov (gain 1 / averaging); any filter's gain is O(1) on a fixed clock.
    p is read from the declared filter at two beta1 probes; any other filter is refused."""
    if data.bias_corrected or clock == Mono():
        return Mono(), None
    probes = MEMORY_PROBES[:2]
    try:
        filters = [data.step_scale_filter(betas) for betas in probes]
    except NotImplementedError:
        return None, f"transform {data.transform.name} declares no executed momentum filter"
    geometric = all(len(f.taps) == 1 and len(f.tails) == 1 and math.isclose(f.tails[0][1], beta1)
                    for f, (beta1, _) in zip(filters, probes))
    if not geometric:
        return None, f"transform {data.transform.name}: first-moment filter {filters[0]} is not geometric in beta1"
    coefficients = [(f.taps[0], f.tails[0][0]) for f in filters]
    if not all(a > 0 and c > 0 for a, c in coefficients):
        return None, f"transform {data.transform.name}: first-moment filter {filters[0]} has a coefficient <= 0"
    powers = {_beta_power(base, moved, 0) for base, moved in zip(*coefficients)}
    if len(powers) != 1 or not powers <= {0, 1}:
        return None, (f"transform {data.transform.name}: first-moment filter {filters[0]} has coefficients a, c not "
                      "both Theta(1) or both Theta(1 - beta1)")
    (power,) = powers
    averaging, error = _averaging(clock)
    if error:
        return None, error
    return SDE_FILTER_PARTIAL_SUM.exponent(coefficient=clock * power, averaging=averaging)[0], None


def _filter_rms(scale: TrainingScale, first_clock: Mono, step_noise: Mono,
                gain: Mono) -> tuple[Mono | None, str | None]:
    """RMS scale of the executed first moment, or why it is unresolved: the larger of the mean and the per-step noise
    ``step_noise`` averaged over the EMA's effective count (`_averaging`), times the filter's gain (`_filter_gain`)."""
    averaging, error = _averaging(first_clock)
    if error:
        return None, error
    first, error = scale._dominant("filtered first moment", SDE_FILTERED_NOISE.exponent(noise=step_noise,
                                                                                       averaging=averaging)[0])
    return (None, error) if error else (first + gain, None)


def _rule_data(transform: Transform | TransformRuleData) -> TransformRuleData:
    if isinstance(transform, TransformRuleData):
        return transform
    return transform_rule_data(transform)


def schedule(transform: Transform | TransformRuleData, scale: TrainingScale, *,
             betas: tuple[float, float] | None = None, exposure: Exposure = Exposure(),
             parameter_scale: Mono | None = None) -> ScheduleExponents:
    """Derive one schedule from declared response and memory data.

    A failed offset certificate is reported in ``offset_certificate_status`` but does not discard
    otherwise determined exponents.
    """
    if not isinstance(exposure, Exposure):
        raise ValueError("exposure must be an Exposure")
    data = _rule_data(transform)
    name = data.transform.name         # reasons name it: a repr's fields would churn them
    memory = data.memory_class
    default_clocks = MemoryClocks(H if memory is MemoryClass.SLOW else Mono(),
                                  Mono() if memory is MemoryClass.FIXED else H)
    clocks = data.memory_clocks or default_clocks
    custom_clocks = clocks != default_clocks
    declared_response = scale.stationary_mean_response is not None or scale.integrated_covariance is not None
    for moment, declared, default in (("first", clocks.first, default_clocks.first),
                                      ("second", clocks.second, default_clocks.second)):
        if declared.axes - {"batch", "tokens"}:
            raise ValueError(f"memory_clocks: {moment}-moment clock {declared} may scale only with batch and tokens")
        if (declared == Mono()) != (default == Mono()):
            raise ValueError(f"memory_clocks: {moment}-moment clock {declared} contradicts {memory.value} memory "
                             f"(a fixed clock is exactly O(1), a slow or hybrid one scales)")
    if memory is MemoryClass.HYBRID and not data.second_moment_normalised:
        raise ValueError(f"second_moment_normalised: transform {name} has no running second moment")
    batch = B + exposure.scale
    tokens = D + exposure.scale
    horizon = batch - tokens
    # each clock, and the stated mean gradient, is read at this parameter's effective batch and duration
    beta1, beta2 = (clock + exposure.scale * (clock.get("batch") + clock.get("tokens"))
                    for clock in (clocks.first, clocks.second))
    scale = replace(scale, mean_gradient=scale.mean_gradient + exposure.scale * (
        scale.mean_gradient.get("batch") + scale.mean_gradient.get("tokens")))
    steps = SDE_STEPS.exponent(tokens=tokens, batch=batch)[0]
    step_noise = SDE_MOMENT_CANDIDATE.exponent(source=scale.token_noise, axis=batch)[0]
    a, b, dominance, moment_error = scale.moments(
        batch=batch, tokens=tokens, require_first=memory is not MemoryClass.FIXED)
    assumptions = [ISO_HORIZON, dominance,
                   Stated("optimizer memory class", f"The transform declares {memory.value} memory.")]
    if scale.regime_change:
        assumptions.append(FORGETTING_CONDITION)
    second_moves = beta2 != Mono()
    equal_betas = beta1 == beta2 and betas is not None and betas[0] == betas[1]
    if data.second_moment_normalised and second_moves and not equal_betas:
        assumptions.append(MOVING_BETA_STEP_BOUND)      # the O(1) step with a moving b2 is proved for b1 = b2 only
    eps_response = scale.epsilon_response or EpsilonResponse.CO_SCALED
    scope = data.response_scope
    stays_stated = None         # why a stated law leaves this response with claims stated
    if scale.innovations is not None and scope is not None:
        stays_stated = _response_stays_stated(scale, scope, betas, eps_response, declared_response=declared_response,
                                              fixed=memory is MemoryClass.FIXED)
    if eps_response is EpsilonResponse.UNDETERMINED:
        moment_error = "J/sqrt(Gamma) response ratio is not fixed"
    if custom_clocks and not declared_response and not moment_error:
        moment_error = f"transform {name}: nonstandard memory clocks require a declared response and covariance"
    moment_error = moment_error or _memory_error(data, clocks)
    biased_drift = None
    explicitly_undetermined = (memory is MemoryClass.FIXED and
                               scale.stationary_response is StationaryResponse.UNDETERMINED)
    if explicitly_undetermined:
        moment_error = f"transform {name} fixed-beta stationary response is explicitly undetermined"
    if memory is MemoryClass.FIXED and scale.stationary_response is StationaryResponse.SKEWED:
        if scale.skew_batch_regime is None:
            raise ValueError("fixed-beta skewed response requires the stated B versus sqrt(D) regime")
        if scale.skew_batch_regime is SkewBatchRegime.BELOW:
            moment_error = "skewed response below sqrt(duration) has no scalar transfer rule"
            biased_drift = "diverging skew-induced stationary drift"
        elif scale.skew_batch_regime is SkewBatchRegime.CRITICAL:
            biased_drift = "finite skew-induced stationary drift"
    response_source = "transform"
    offset_certificate_status = CertificateStatus.UNCHECKED

    if moment_error:
        unknown = Undetermined(moment_error)
        return ScheduleExponents(steps=steps, lr=unknown, update=unknown, gain=unknown,
                                 eps=unknown if data.damping_homogeneity else None, weight_decay=unknown,
                                 weight_decay_decoupled=unknown,
                                 weight_decay_gradient_coupled=(unknown if parameter_scale is not None else None),
                                 one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                                 step_diffusion=unknown, assumes=tuple(assumptions),
                                 response_source=("underived" if explicitly_undetermined
                                                  else "moment dominance"),
                                 corrector_status=scale.corrector_status,
                                 offset_certificate_status=offset_certificate_status, biased_drift=biased_drift, augmented_state=
                                 "integrated Ornstein-Uhlenbeck first moment" if memory is MemoryClass.SLOW else None)

    if b is None or (a is None and memory is not MemoryClass.FIXED):
        raise ValueError(f"transform {name}: required moment scale was not resolved")
    output = data.output_homogeneity
    damping = data.damping_homogeneity
    degree = data.stationary_response_degree
    if eps_response is EpsilonResponse.FIXED_DOMINANT:
        output = (output[0] + (damping[0] if damping else 0),
                  output[1] + (damping[1] if damping else 0))
        if degree is not None and damping is not None:
            degree += sum(damping)
    filter_a, filter_b = _filter_moment_scales(memory, a, b)
    # the executed first moment carries its filter's gain (heavy ball's partial sum), which lr and decay must absorb
    gain, gain_error = _filter_gain(data, beta1) if output[0] or (damping and damping[0]) else (Mono(), None)
    if gain_error:
        moment_error = moment_error or f"executed first moment: {gain_error}"
        gain = Mono()
    filter_a = filter_a + gain
    u = SDE_TRANSFORM_RESPONSE.exponent(first_contribution=output[0] * filter_a,
                                        second_contribution=output[1] * filter_b)[0]
    eps = None if damping is None else (Mono() if eps_response is EpsilonResponse.FIXED_DOMINANT
                                        else SDE_TRANSFORM_RESPONSE.exponent(
                                            first_contribution=damping[0] * filter_a,
                                            second_contribution=damping[1] * filter_b)[0])

    if memory is MemoryClass.FIXED or declared_response:
        assumptions.append(FIXED_MEMORY_RESPONSE if memory is MemoryClass.FIXED else DECLARED_RESPONSE)
        if declared_response:
            response_source = "stated"
            m, gamma = scale.stationary_mean_response, scale.integrated_covariance
            assumptions.append(Stated(
                "declared fixed-memory response exponents",
                f"The stationary mean response m={m} and integrated covariance Gamma={gamma} are stated inputs.",
            ))
            if m is None or gamma is None:
                moment_error = (moment_error
                                or "fixed-memory stationary response and integrated covariance are underived")
        elif degree is not None or scale.stationary_response is StationaryResponse.CENTRED:
            if degree is None:
                degree = sum(output)
                assumptions.append(Stated(
                    "transform response degree",
                    f"The executed homogeneity {output} gives centred response degree {degree}.",
                ))
            m = SDE_FIXED_MEAN_RESPONSE.exponent(
                mean_gradient=scale.mean_gradient, response_adjustment=(degree - 1) * b)[0]
            gamma = SDE_FIXED_INTEGRATED_COVARIANCE.exponent(degree_root=degree * b)[0]
            gaussian_response = scope is not None and scale.innovations is not None and stays_stated is None
            if gaussian_response and not _has_joint_scaling(m, gamma, horizon):
                gaussian_response = False       # derived only when the rule is determined
                stays_stated = ("the scalings derived for this scale violate 2 * mean_response - integrated_covariance "
                                "= batch/tokens (no joint drift and diffusion limit), so the proved weak-force class "
                                "does not apply")
            if scale.stationary_response is StationaryResponse.CENTRED:
                response_source = "stated"
                assumptions.append(Stated(
                    "centred stationary response",
                    "The user states that the fixed-memory stationary response is centred.",
                ))
            else:
                response_source = "derived" if gaussian_response else "transform_declared"
            offset_assumption, offset_certificate_status = _fixed_offset_assumption(data, scale, betas, exposure)
            if gaussian_response:
                assumptions.append(_gaussian_response_assumption(data, scope, betas))
            else:
                assumptions.extend((CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY))
            assumptions.append(offset_assumption)
        else:
            m = gamma = None
            response_source = "underived"
            moment_error = moment_error or (f"transform {name} fixed-beta stationary response and integrated "
                                            "covariance are underived")
        if not moment_error and not _has_joint_scaling(m, gamma, horizon):
            moment_error = NO_JOINT_DRIFT_DIFFUSION_SCALING
        lr = SDE_HORIZON_RESPONSE.exponent(horizon=horizon, response=m)[0] if not moment_error else Mono()
        decay = m if not moment_error else Mono()
        response = gamma / 2 if not moment_error else Mono()
    else:
        assumptions.append(SLOW_MEMORY_RESPONSE if memory is MemoryClass.SLOW else HYBRID_LIMIT)
        # the gradient's own drift A and per-step covariance sigma^2/B: every response's 2m - Gamma reduces to it
        if not _has_joint_scaling(scale.mean_gradient, step_noise * 2, horizon):
            moment_error = moment_error or NO_ISO_HORIZON_FAMILY
        if scope is not None and scale.innovations is not None and stays_stated is None:
            assumptions.append(_gaussian_response_assumption(
                data, scope, betas, f" The {memory.value}-memory limit stated above (the joint, moving-parameter "
                                    "limit of its filter state with the parameters) stays assumed."))
        lr = SDE_HORIZON_RESPONSE.exponent(horizon=horizon, response=u)[0]
        decay = u
        response = (output[1] * b + step_noise if output[0] == 1 else
                    Undetermined(f"step diffusion: transform {name} is not linear in its filtered first moment"))
    if moment_error:
        unknown = Undetermined(moment_error)
        lr = decay = unknown
        eps = unknown if damping is not None else None
        decoupled = unknown
        coupled_l2 = unknown if parameter_scale is not None else None
    else:
        decoupled = horizon
        coupled_l2 = None
        if parameter_scale is not None:
            if memory is MemoryClass.FIXED or declared_response:
                coupled_l2 = Undetermined("gradient-coupled L2: the force balance is stated for slow and hybrid "
                                          "memory, not for a fixed or declared response")
            else:
                assumptions.append(COUPLED_L2_BALANCE)
                coupled_l2 = a - parameter_scale
    if isinstance(lr, Undetermined):
        update = step_diffusion = lr
    else:
        first, error = _filter_rms(scale, beta1, step_noise, gain) if output[0] else (Mono(), None)
        if error:
            update = Undetermined(f"step RMS: {error}")
        else:
            if output[0]:
                assumptions.append(FILTERED_RMS)
            update = SDE_STEP_RMS.exponent(lr=lr, first_contribution=output[0] * first,
                                           second_contribution=output[1] * b)[0]
        # the noise passes through the same filter gain lr absorbs; an integrated covariance already sums it
        lifetime = Mono() if memory is MemoryClass.FIXED or declared_response else gain
        if isinstance(response, Undetermined):
            step_diffusion = response
        else:
            assumptions.append(STEP_DIFFUSION_RESPONSE)
            step_diffusion = SDE_STEP_DIFFUSION.exponent(lr=lr, response=response, gain=lifetime)[0]
    if (cap := data.transform.step_cap) is not None and isinstance(lr, Mono):
        rms = update - lr if isinstance(update, Mono) else None
        grows = [] if rms is None else [axis for axis in sorted(rms.axes) if rms.get(axis) > 0]
        # a gradient-free step is bounded: its RMS rises at most to a constant, which the cap meets or not (stated)
        if not data.transform.gradient_free_step and (rms is None or grows):
            why = (f"its step RMS is not derived ({update.reason})" if rms is None else
                   f"its step RMS grows like {rms} along {', '.join(grows)}")
            unknown = Undetermined(f"transform {name}: {why}, so its cap may bind (`{cap.name}`)")
            lr = decay = decoupled = update = step_diffusion = unknown
            eps = unknown if eps is not None else None
            coupled_l2 = unknown if coupled_l2 is not None else None
        else:
            assumptions.append(cap)
    if stays_stated and memory is MemoryClass.FIXED:
        assumptions.append(Stated("Gaussian response not derived",
                                  f"The response claims under iid Gaussian innovations are not used: {stays_stated}."))
    return ScheduleExponents(steps=steps, lr=lr, update=update, gain=lr if isinstance(lr, Undetermined) else gain,
                             eps=eps, weight_decay=decay,
                             weight_decay_decoupled=decoupled, weight_decay_gradient_coupled=coupled_l2,
                             one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                             step_diffusion=step_diffusion,
                             assumes=tuple(assumptions), response_source=response_source,
                             corrector_status=scale.corrector_status,
                             offset_certificate_status=offset_certificate_status, biased_drift=biased_drift,
                             augmented_state="integrated Ornstein-Uhlenbeck first moment"
                             if memory is MemoryClass.SLOW else None)
