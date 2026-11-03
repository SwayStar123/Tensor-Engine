"""Batch and duration exponents derived from training scales and transform data."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

from .assumptions import Choice, Stated
from .calculus import MemoryClass, MemoryClocks, ResponseScope, Transform, TransformRuleData, transform_rule_data
from .claims import (ANYTIME_RULE, SDE_FIXED_INTEGRATED_COVARIANCE, SDE_FIXED_MATCHING,
                     SDE_FIXED_MEAN_RESPONSE, SDE_HORIZON_RESPONSE, SDE_MOMENT_CANDIDATE,
                     SDE_STEPS, SDE_TRANSFORM_RESPONSE)
from .exponents import Mono
from .graph import Graph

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


LOG_RATIO_BOUNDARY_TOL = 1e-12

NO_JOINT_DRIFT_DIFFUSION_SCALING = (
    "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states; "
    "relaxation clocks and decay are fixed in normalised time. The constant decay horizon is a trajectory-matching "
    "choice; it is not by itself a claim of final-loss optimality.",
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
    mean_gradient: Mono = Mono()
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
    mean_noise_ratio: float | None = None
    innovations: Innovations | None = Innovations.GAUSSIAN      # None: no law, every read law stated instead

    @classmethod
    def weak_force(cls, *axes: str) -> "TrainingScale":
        """The execution convention sigma fixed, A ~ sigma D^-1/2, with noise dominant at the base point (a convention
        asserted there, not derived) of batch, tokens and ``axes``: the axes a parameter's exposure moves its effective
        batch along (`parameter_exposures`)."""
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
        assumption = Stated("two-moment dominance", f"A/sigma={relative} at the base point stays on one side of 1 over "
                            f"the corners of {ranges} (log-space tolerance {LOG_RATIO_BOUNDARY_TOL:g}), A scaling as "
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
    eps: Mono | Undetermined | None
    weight_decay: Mono | Undetermined
    weight_decay_decoupled: Mono | Undetermined
    weight_decay_gradient_coupled: Mono | Undetermined | None
    one_minus_beta1: Mono
    one_minus_beta2: Mono
    exposure: Exposure
    assumes: tuple[Stated, ...] = field(repr=False)
    response_source: str = "transform"
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    offset_certificate_status: CertificateStatus = field(default=CertificateStatus.UNCHECKED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)


def momentum_filter_tau(transform: Transform | TransformRuleData, betas) -> float:
    """S3/S2^(3/2), S_p = sum_k |h_k|^p, for the filter returned by a transform."""
    filt = transform.momentum_filter(betas)
    return filt.power_sum(3) / filt.power_sum(2) ** 1.5


def _claim_names(claims) -> str:
    return ", ".join(claim.name for claim in claims)


def _has_joint_scaling(m: Mono, gamma: Mono, horizon: Mono) -> bool:
    return SDE_FIXED_MATCHING.exponent(mean_response=m, integrated_covariance=gamma)[0] == horizon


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
    # With fixed memory, the first-moment filter averages O(1) steps (adam_clock_rule.md).
    return (b, b) if memory is MemoryClass.FIXED else (a, b)


def _rule_data(transform: Transform | TransformRuleData) -> TransformRuleData:
    if isinstance(transform, TransformRuleData):
        return transform
    return transform_rule_data(transform)


def schedule(transform: Transform | TransformRuleData, scale: TrainingScale = TrainingScale(), *,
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
    # each clock is read at this parameter's effective batch and duration
    beta1, beta2 = (clock + exposure.scale * (clock.get("batch") + clock.get("tokens"))
                    for clock in (clocks.first, clocks.second))
    steps = SDE_STEPS.exponent(tokens=tokens, batch=batch)[0]
    a, b, dominance, moment_error = scale.moments(
        batch=batch, tokens=tokens, require_first=memory is not MemoryClass.FIXED)
    assumptions = [ISO_HORIZON, dominance,
                   Stated("optimizer memory class", f"The transform declares {memory.value} memory.")]
    if scale.regime_change:
        assumptions.append(FORGETTING_CONDITION)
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
        return ScheduleExponents(steps=steps, lr=unknown,
                                 eps=unknown if data.damping_homogeneity else None, weight_decay=unknown,
                                 weight_decay_decoupled=unknown,
                                 weight_decay_gradient_coupled=(unknown if parameter_scale is not None else None),
                                 one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                                 assumes=tuple(assumptions),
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
                moment_error = "fixed-memory stationary response and integrated covariance are underived"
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
            moment_error = f"transform {name} fixed-beta stationary response and integrated covariance are underived"
        if not moment_error and not _has_joint_scaling(m, gamma, horizon):
            moment_error = NO_JOINT_DRIFT_DIFFUSION_SCALING
        lr = SDE_HORIZON_RESPONSE.exponent(horizon=horizon, response=m)[0] if not moment_error else Mono()
        decay = m if not moment_error else Mono()
    else:
        assumptions.append(SLOW_MEMORY_RESPONSE if memory is MemoryClass.SLOW else HYBRID_LIMIT)
        if scope is not None and scale.innovations is not None and stays_stated is None:
            assumptions.append(_gaussian_response_assumption(
                data, scope, betas, f" The {memory.value}-memory limit stated above (the joint, moving-parameter "
                                    "limit of its filter state with the parameters) stays assumed."))
        lr = SDE_HORIZON_RESPONSE.exponent(horizon=horizon, response=u)[0]
        decay = u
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
    if stays_stated and memory is MemoryClass.FIXED:
        assumptions.append(Stated("Gaussian response not derived",
                                  f"The response claims under iid Gaussian innovations are not used: {stays_stated}."))
    return ScheduleExponents(steps=steps, lr=lr, eps=eps, weight_decay=decay,
                             weight_decay_decoupled=decoupled, weight_decay_gradient_coupled=coupled_l2,
                             one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                             assumes=tuple(assumptions), response_source=response_source,
                             corrector_status=scale.corrector_status,
                             offset_certificate_status=offset_certificate_status, biased_drift=biased_drift,
                             augmented_state="integrated Ornstein-Uhlenbeck first moment"
                             if memory is MemoryClass.SLOW else None)


def anytime(exps: ScheduleExponents, tokens_seen: float, tokens_at_start: float, *,
            coefficients=("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")):
    unresolved = {name: str(getattr(exps, name)) for name in coefficients
                  if isinstance(getattr(exps, name), Undetermined)}
    if unresolved:
        raise ValueError(f"no anytime factors for an undetermined schedule: {unresolved}")
    ratio = max(tokens_seen, tokens_at_start) / tokens_at_start
    return {name: 1.0 if getattr(exps, name) is None else
            float(ratio ** (ANYTIME_RULE.coef(0, "tokens") * getattr(exps, name).get("tokens")))
            for name in coefficients}
