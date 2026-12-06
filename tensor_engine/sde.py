"""Batch and duration exponents derived from training scales and transform data."""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import (BATCH_COUPLED_STATISTICS, IN_BATCH_SCORES, MOVING_BETA_STEP_BOUND,
                          REPRESENTABLE_SECOND_MOMENT, RUN_WITHIN_STEPS, Choice, Decided, Decision, Stated)
from .calculus import (DECLARED_MOMENTUM_FILTER, SHARED_DAMPING, H, GapOrder, MemoryClass, MemoryClocks, Optimizer,
                       ResponseScope, StepForm, Transform, TransformRuleData, clip_binds, horizon_power,
                       transform_rule_data)
from .claims import (ADAM_CLOCK_BOUND, ADAM_HORIZON_BOUND,
                     SDE_DECAY_DISPLACEMENT, SDE_FILTER_PARTIAL_SUM, SDE_FILTERED_NOISE,
                     SDE_FIXED_INTEGRATED_COVARIANCE, SDE_FIXED_MATCHING, SDE_FIXED_MEAN_RESPONSE, SDE_HORIZON_RESPONSE,
                     SDE_MOMENT_CANDIDATE, SDE_STEP_DIFFUSION, SDE_STEP_RMS, SDE_STEPS, SDE_TRANSFORM_RESPONSE)
from . import certified
from .errors import DerivationError, UnsupportedMeasurementError, reraise_prefixed
from .exponents import Mono, is_mono
from .grades import MARK
from .symbolic_betas import Gaps, Lead, NotEvaluated, VanishingLead, as_gaps, depends_on, lead
from .graph import Graph
from .linear_filter import Filter

if TYPE_CHECKING:
    from .solve import Derivation

B = Mono.of(batch=1)
D = Mono.of(tokens=1)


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


def parameter_exposures(graph: Graph, uses: Iterable[str]) -> dict[str, Exposure]:
    """Per-parameter data factors read by batch/duration clocks from routed supports, over the given parameter
    ``uses`` (op output names): the caller passes those the gradients come from (`Derivation.trained_uses`)."""
    uses = frozenset(uses)
    params = {op.output.name: op.param.name for op in graph.ops if op.param is not None}
    if unknown := sorted(uses - params.keys()):
        raise ValueError(f"exposures asked for names that are not parameter uses of the graph: {unknown}")
    found: dict[str, list[tuple[str, Exposure]]] = {}
    for op in graph.ops:
        if op.output.name not in uses:
            continue
        over = op.attrs.get("support_over")
        exposure = Exposure()
        if over is not None:
            exposure = Exposure(op.attrs["exposure_scale"], op.attrs["exposure_constant"])
        found.setdefault(op.param.name, []).append((op.output.name, exposure))
    result = {}
    for name, entries in found.items():
        distinct = {exposure for _, exposure in entries}
        if len(distinct) > 1:
            details = ", ".join(f"{op}={exposure}" for op, exposure in entries)
            raise DerivationError(f"{name}: parameter uses have different data exposures: {details}")
        result[name] = distinct.pop()
    return result


def parameter_schedules(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale],
                        parameter_scales: Mapping[str, Mono] | None = None,
                        betas: tuple[float, float] | None = None) -> dict[str, ScheduleExponents]:
    """Each stepped parameter's `schedule` at its exposure, under ``training`` (one scale, or one per parameter);
    ``parameter_scales``: the stored scales gradient-coupled L2 holds (`schedule`'s ``parameter_scale``); ``betas``:
    the groups' base betas (`schedule`'s); each carries `BATCH_COUPLED_STATISTICS` where the derivation states it."""
    if IN_BATCH_SCORES in d.stated:
        raise DerivationError("batch and duration rules are not derived, even at the identity TrainingScale (its "
                         f"schedules would read the step as independent examples): {IN_BATCH_SCORES.statement}")
    exposures = parameter_exposures(d.graph, d.trained_uses)
    summed = _objective_batch(d.graph)
    coupled = (BATCH_COUPLED_STATISTICS,) if BATCH_COUPLED_STATISTICS in d.stated else ()
    result = {}
    for name, r in d.params.items():
        if r.mu is None:         # frozen or untrained: no step
            continue
        if isinstance(training, Mapping) and name not in training:
            raise ValueError(f"{name}: missing batch/duration assumptions")
        group = training[name] if isinstance(training, Mapping) else training
        if summed:
            group = _summed(group)
        data = optimizer.rule_data_for(r.param, r.geometry)
        if data.memory_class is not MemoryClass.FIXED and data.transform.cap is not None:
            raise DerivationError(f"{name}: transform {data.transform} counts a rank R under {data.memory_class.value} "
                             "memory: past step one R is lifted by its lag count (`calculus.LAG_LIFT`), which moves "
                             "with the memory clocks along batch and duration, and the schedule does not derive it")
        try:
            scheduled = schedule(data, group, betas=betas, exposure=exposures[name],
                                 parameter_scale=(parameter_scales or {}).get(name), zero_init=r.sigma is None)
        except (ValueError, DerivationError) as error:
            reraise_prefixed(error, f"{name}: transform {optimizer.transform_for(r.param, r.geometry)}: ")
        bound = () if betas is None else (base_betas_record(betas),)
        result[name] = replace(scheduled, assumes=scheduled.assumes + coupled, decided=scheduled.decided + bound)
    return result


NO_JOINT_DRIFT_DIFFUSION_SCALING = (
    "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
)
NO_ISO_HORIZON_FAMILY = (
    "no iso-horizon family: the mean gradient and the step's gradient noise violate 2 * mean_gradient - "
    "2 * step_noise = batch/tokens, so the run's drift and diffusion do not both stay Theta(1); the batch and duration "
    "factors are derived on the family only (`TrainingScale.noise_dominated`)"
)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states, with "
    "relaxation clocks and decay fixed in normalised time, on the family where A, read at the parameter's own batch "
    "and tokens, scales as the step's noise times (B/D)^1/2 (off it no lr keeps both Theta(1): refused); Delta "
    "(`TrainingScale.displacement`, Theta(1) unless stated) scales lr by Delta; a state faster than the run also "
    "needs its coefficients and corrector drift convergent across scales. Proved per class only (findings "
    "2026-11-10). The constant decay horizon is a trajectory-matching choice, not by itself a claim of final-loss "
    "optimality.",
)
UNREAD_DURATION_EXPONENT = (
    "an asserted duration exponent sets a joint drift-diffusion match's tokens power; a declared response or a "
    "mean-dominated drift-only rule takes its D power from its own statement instead (the whole schedule refused)"
)


def _objective_batch(graph) -> bool:
    """Whether the objectives sum over the batch (a mean is the step's); undeclared, or differing between loss
    inputs, raises."""
    reductions = {graph.objectives[t].batch for t in graph.loss_inputs}
    if None in reductions or len(reductions) != 1:
        raise DerivationError(f"batch rules read the objectives' batch reduction, here {sorted(map(str, reductions))}: "
                              "declare one, Graph.loss(t, Objective(batch=...)) or trace(objective=)")
    return reductions == {"sum"}


def _summed(scale: TrainingScale) -> TrainingScale:
    """``scale`` under a batch-sum objective: every gradient, its mean A and its noise alike, times the global B. A
    parameter seeing an exposed batch (an expert) has no iso-horizon family then: `schedule` leaves it undetermined."""
    return replace(scale, mean_gradient=scale.mean_gradient + B, token_noise=scale.token_noise + B)


def asserted_duration_exponent(gamma: Fraction, matched: Fraction) -> Stated:
    """The premise setting a joint drift-diffusion match's tokens power: ``gamma`` asserted, ``matched`` its own."""
    return Stated(
        "asserted duration exponent",
        f"The tuned lr * gain / Delta (the effective step) scales as D^{gamma} at the parameter's own tokens, fixed "
        "batch and schedule shape, over the transfer range: asserted; gamma_D is not graph-determined (P135, refereed). "
        "The batch power is the family's (the (T, tau) reduction, noise dominance at both ends, P135); lr, step RMS "
        "and step diffusion move with gamma_D, decay and coupled L2 against it; eps, betas and per-step decay do not. "
        f"The matched horizon (D / B_simple fixed) is gamma_D = {matched}.",
    )


CO_SCALED_EPS = "co-scaled eps"
DOMINANT_EPS = "dominant eps"


def eps_premise(data: TransformRuleData, dominant: bool) -> Stated:
    """The premise of an emitted eps, read off the step's records: co-scaled, eps's gradient degree is its damped
    quantities'; dominant, the power at which eps enters the step once it replaces them (as ``schedule`` reads it)."""
    if dominant:
        (power,) = data.output.without(data.damping, MARK).powers_of(MARK)
        enters = Mono.of(eps=power)
        return Stated(
            DOMINANT_EPS,
            "eps dominates every damped quantity it is added to over the whole transfer range and run (binding "
            "wherever that quantity is largest over the range; not checked), so it replaces them and enters the step "
            f"as {enters}: an lr rule, where one is derived, fixes only lr * {enters} (a constant eps is a gauge).")
    degrees = sorted({grade.gradient for quantity in data.damping for grade in quantity.grades})
    if len(degrees) == 1:
        exact = "exactly" if data.transform.covariant else "to leading order (the step is not exactly covariant)"
        identity = (f"eps scales as the quantities it is added to (gradient degree {degrees[0]}): rescaling the "
                    f"gradient stream g -> c g with eps -> {Mono.of(c=degrees[0])} eps scales the step by "
                    f"{Mono.of(c=data.output.grade.gradient)}, {exact}")
    else:
        identity = (f"eps is added to quantities of gradient degrees {', '.join(map(str, degrees))}: no rescaling of "
                    "eps keeps the step's form, and it tracks the smallest of their scales")
    return Stated(
        CO_SCALED_EPS,
        f"{identity}. A batch or duration change is not an exact gradient rescaling (a mean gradient A gives an RMS "
        "sqrt(A^2 + sigma^2 / B)): eps at this scale, with this schedule's lr and steps, rests on the response "
        "premises stated with it. The damped quantities are filter averages of the gradient statistics over the "
        "path the run visits, not the current state's values. Assumed, not derived: on a noise-dominated scale and "
        "a fixed problem those path averages carry no D power beyond their filter clocks' (the run stays "
        "noise-dominated and its noise scale does not move with D; false where the noise falls with the loss). "
        "Under that assumption this eps keeps its size relative to them along duration; it is not proved a "
        "final-loss optimum.")


_MATCHED_HORIZON_IS = "the matched horizon is gamma_D = "


def _unasserted_duration(lr: Mono, tokens: Mono) -> str:
    """Why a joint match's duration factors are undetermined: ``lr``, the family's lr * gain / Delta, and ``tokens``,
    the parameter's own."""
    matched = lr.get("tokens")
    own = "D" if tokens == D else f"({tokens})"
    return (f"duration exponent not asserted (`TrainingScale.duration_exponent`): lr * gain / Delta ~ "
            f"{lr - tokens * matched} {own}^gamma_D with gamma_D not graph-determined (P135); in [-1, 0] under a "
            "constant or floored schedule with noise dominance (-1 transport-limited, 0 logarithmic loss); "
            f"{_MATCHED_HORIZON_IS}{matched}")


def matched_horizon(lr: Mono | Undetermined) -> Fraction | None:
    """The matched-horizon gamma_D an unasserted lr names (its family's own), or None for any other lr; read off the
    reason, the form an undetermined coefficient keeps through export (`rules_data`)."""
    if not isinstance(lr, Undetermined) or _MATCHED_HORIZON_IS not in lr.reason:
        return None
    return Fraction(lr.reason.rsplit(_MATCHED_HORIZON_IS, 1)[1])


DISPLACEMENT_READING = Stated(
    "displacement read at the parameter's data",
    "Delta is read at the parameter's own batch and tokens, as A: set by the data the parameter sees (statistical), "
    "not fixed by the loss's geometry.",
)
OPTIMUM_TRANSFER = Stated(
    "uniform terminal-risk transfer",
    "The tuned optimum follows the matched lr eta0(K) = A K^-alpha (K: the parameter's horizon D/B at its exposure's "
    "effective batch and duration) if, at each K, R_K(eta0 z) = c_K + a_K Psi(z) + e_K(z) with a_K > 0, |e_K| <= a_K "
    "eps_K (small only with the losses uniformly integrable along K) on a domain holding the tuned global minimiser, "
    "and Psi(z) - Psi(1) >= m (log z)^2: then |log eta*/eta0| <= sqrt((2 eps_K + delta_K)/m) at tuning tolerance a_K "
    "delta_K (P47 7, on paper; findings 2026-11-10).",
)
FIXED_MEMORY_RESPONSE = Stated(
    "fixed-memory stationary response",
    "At each scale the fixed-memory state has its stationary law (unique under fourth moments, P47 3(a)) with "
    "response J and integrated covariance Gamma; assumed: the moving-parameter limit's Poisson-corrector drift B (not "
    "zero in general, P47 (C); zero only for a step that is a function of the gradient history alone (not "
    "`Transform.weight_relative`), under parameter-independent symmetric innovations: a weight-relative step has "
    "B(w) = 4 w / 3 at beta1 = 1/2) is bounded in normalised time, the corrector regular and summable, and J, Gamma and B "
    "convergent across scales.",
)
DECLARED_RESPONSE = Stated(
    "declared transform response",
    "The stationary mean response and integrated covariance are stated for the declared memory clocks, with an offset "
    "R(0) = O(sqrt(B/D)) that has a limit, the Poisson-corrector drift, coefficients convergent across scales and the "
    "limit's averaging conditions (P47 3).",
)
COUPLED_L2_BALANCE = Stated(
    "coupled L2 force balance",
    "Gradient-coupled L2 balances the mean force at the parameter scale, taken as the init scale (width) times the trained scale along batch and duration, so lambda * theta scales as the first-moment scale.",
)
SLOW_MEMORY_RESPONSE = Stated(
    "slow-memory OU limit",
    "The filter clocks scale with the horizon (1 - beta_i = c_i B/D) and the bias-corrected state converges jointly "
    "with the parameters from its zero init, entrance included (equations: findings 2026-11-10); proved on paper for "
    "Adam with eps co-scaled (fixed e >= 0, 0/0 read as 0) under Lipschitz F, bounded elliptic Lipschitz Sigma^1/2 "
    "and uniform fourth moments (P47 1), for sign with Sigma_ii >= lambda > 0 (external derivation P47 item 1, "
    "refereed); assumed for other readouts (a dominant eps's linear one included).",
)
CENTRED_RESPONSE_SUSCEPTIBILITY = Stated(
    "centred response with nonzero susceptibility",
    "The declared transform response has a finite, positive linear susceptibility J (its drift descends) and the "
    "stated covariance bound. Centring does not give it: a centred three-point law with every moment makes stationary "
    "Adam's J negative (X in {1, 10, -1000}, p ~ (8990, 1001, 19), betas (1/5, 1e-5), eps 1e-3: J < -2/25, P47 5(a)). "
    "Adam (e > 0) has J >= e / (tau + e)^2, tau^2 = E X^2, under sign-symmetric scalar innovations, and J > 0 at "
    "beta1 = beta2 (P47, on paper, not yet formalised).",
)
CENTRED_RESPONSE_LAW = Stated(
    "centred fixed-memory response law",
    "Conditional exponent algebra, assumed: the readout's homogeneity does not imply it (a centred degree-0 readout "
    "can respond cubically, E cos(3 arg(Z + r e1)) = E|Z|^3 r^3 / 48 + O(r^5), P47 4). If its mean response is linear "
    "in the force with nonzero susceptibility at its states' scales, its integrated covariance is nonzero at the scale "
    "below and the limit theorem holds, then a readout of grade p_a in its filtered state f = b + gamma + v/2 (gamma "
    "its filter's DC-gain exponent, v its squared-weight ratio's, `_squared_weight_ratio`) and p_b in states at b has "
    "m = A + gamma + (p_a - 1) f + p_b b and Gamma = 2 (p_a f + p_b b) - v (on a fixed clock m = A + (q - 1) b, "
    "Gamma = 2 q b), and matching requires 2m - Gamma = h.",
    consequence=("sde_fixed_mean_response", "sde_fixed_integrated_covariance"),
)
BETA_CLOCK_KEPT = Stated(
    "beta clock kept",
    "Convention: each 1 - beta transfers by its clock's factor r'/r, keeping heavy ball's gain 1/(1 - beta) exactly "
    "and the memory rate -log beta to within a factor 1/beta (claim sde_beta_clock); beta^(r'/r) (pro answer p15 eq. "
    "4.1, unverified) would keep the rate exactly instead. Neither is proved to give the same nonlinear limit, at any "
    "rate (findings 2026-11-10). The rate follows the clock's exponent while beta stays off 0 (automatic on a moving "
    "clock); at beta = 0 the rate has no clock.",
    consequence=("sde_beta_clock",),
)
HYBRID_LIMIT = Stated(
    "hybrid two-moment limit",
    "The first-moment filter has fixed memory and is read linearly, the bias-corrected running second moment has a "
    "B/D clock, e > 0, and the joint limit is d theta = -c Q (F dt + Sigma^1/2 dW) - l theta dt, dV = c2 (diag Sigma - "
    "V) dt, Q = 1 / (sqrt(V / g2) + e), g2 = 1 - exp(-c2 t): the fixed filter's DC gain 1 adds no correction drift "
    "(P47 2, on paper, not yet formalised). A nonlinear readout of the fixed filter is a fast-state readout instead.",
)
STEP_DIFFUSION_RESPONSE = Stated(
    "linear step-diffusion response",
    "One step's batch noise moves the parameter over the rest of the run by lr times the update's response in law "
    "(not its pathwise derivative) times its filter's lifetime weight, truncated at the run's end (claim "
    "sde_step_diffusion); an update linear in its first moment (slow, hybrid) reads the batch noise times the second "
    "moment's factor and a bias-corrected EMA's weight as one (a log factor for steps inside the first filter "
    "memory); a fixed or declared response reads the root of its integrated covariance, which already sums the filter "
    "(findings 2026-11-10).",
)
FILTERED_RMS = Stated(
    "filtered step RMS",
    "One step's RMS is read (an exponent reading, not an identity: findings 2026-11-10) as lr times the transform "
    "output at its states' RMS; the bias-corrected first moment's RMS^2 as its mean^2 plus independent per-step noise "
    "times the EMA's squared-weight sum over the run, constants dropped (so only a clock that is a power of B/D "
    "compares with 1/steps), mean and noise compared at the dominance's base A/sigma (a fixed filter's on its own "
    "side, `filtered first-moment dominance`); an uncorrected filter times its "
    "partial sum (heavy ball: min(steps, 1/(1 - beta))).",
    consequence=("sde_filtered_noise",))
FAST_STATE_DIFFUSION_LIMIT = Stated(
    "fast-state diffusion limit",
    "A readout of a filter faster than the run (fixed memory, or a clock between fixed and B/D) converges jointly "
    "with the parameters to a diffusion in the parameter alone, with a Poisson-corrector drift and convergent "
    "effective coefficients: proved on paper only in subclasses (P47 4, its moving-variance case for a < 1/4; every a "
    "< 1 in external derivation P47 item 2, refereed), false for general fast Adam (findings 2026-11-10). At finite K "
    "the readout's filtered mean-to-noise ratio, vanishing only as (B/D)^((1 - a)/2) on a clock (B/D)^a, moves the "
    "optimal lr (measured on sign: findings 2026-11-06).",
)
NONDEGENERATE_INNOVATIONS = Stated(
    "nondegenerate Gaussian innovations",
    "The gradient innovations are iid Gaussian with covariance Sigma, lambda_min(Sigma) > 0, and the mean gradient is "
    "Lipschitz in the parameters (pro answer p15 (7.18), unverified): the readout's susceptibility and covariance "
    "certificates read this law. Gaussianity is what they read: positive covariance with every moment finite gives "
    "neither a positive nor a finite nonzero susceptibility (P47 5: a centred three-point law makes Adam's negative, "
    "a lattice law makes sign's vanish or jump).",
)
SIGN_SUSCEPTIBILITY = Stated(
    "sign susceptibility closed form",
    "The readout is the sign, the l-infinity ball's LMO, read under Gaussian innovations only: its response has a "
    "finite positive slope iff the filtered state's law has a positive density at 0 (P47 5(b); findings 2026-11-10). "
    "A Gaussian state of marginal sd s_i has E sign(mu_i + R_i) = 2 Phi(mu_i / s_i) - 1 (stated; claim "
    "post_filter_sign_response proves only its derivative 2 phi(0) / s_i at mu = 0); each entry reads its own state, "
    "so the mean susceptibility diag(2 phi(0) / s_i) is positive definite.",
)
NORM_GRADIENT_SUSCEPTIBILITY = Stated(
    "norm-gradient susceptibility",
    "The readout is its unit ball's LMO, the gradient of the convex dual norm N (a damped line norm: its convex "
    "smoothing), so its mean susceptibility E Hess N(R) is positive definite under a nondegenerate Gaussian R (derived "
    "here, unreviewed: docs/research/optimizer_calculus.md; for the exact polar factor pro answers p9 Theorem 10 and "
    "p16 Lemma 1.1, unverified).",
)
ISOTROPIC_INNOVATIONS = Stated(
    "isotropic Gaussian innovations",
    "The innovations are iid Gaussian with covariance s^2 I over the parameter's entries, so the filtered state R is "
    "N(0, S2 s^2 I). Then J[M] = d/dr E T(R + r M) = E[T(R) <R, M>] / (S2 s^2) (Gaussian integration by parts), a "
    "T equivariant under an absolutely irreducible orthogonal group has J = chi I (Schur), chi = E<T(R), R> / "
    "(S2 s^2 N) > 0 (`assumptions.InvariantDescent`), and a degree-0 T has chi ~ 1 / (its filtered noise scale), as "
    "`CENTRED_RESPONSE_LAW` reads, with constants in S1, S2 that a fixed beta holds between the base and transferred "
    "runs. Derived here, unreviewed. Isotropy is what it reads: under a non-Kronecker covariance the Newton-Schulz "
    "quintic aligns negatively (docs/research/muon_susceptibility.md).",
)
SPECTRAL_MEAN_INSIDE_NOISE = Stated(
    "mean inside the filtered noise spectrum",
    "A spectral step's response to a mean is linear only while the mean's singular values stay inside the filtered "
    "noise's spectrum: per entry, A_f / sigma_f below sqrt(r) (m n)^-1/4 for a mean of rank r << min(m, n) (a "
    "Gaussian matrix's spike threshold), which reaches the entrywise threshold's order (`filtered first-moment "
    "dominance`) only for a mean of full rank with comparable singular values; above it those directions step at "
    "their mean. Assumed below it: the mean's rank and the shape are not read.",
)
BASE_BETAS_READ = Stated(
    "base betas read",
    "A schedule derived with base betas is bound to them: its fixed clocks' filters may have been read there (a "
    "fixed filter's sums and side, its taps' signs).",
)
FIXED_MEAN_DRIFT = Stated(
    "fixed-memory mean-dominated drift",
    "The filtered first moment is mean-dominated along the run (`filtered first-moment dominance`; the step's other "
    "states at their own per-step side). Its O(1) steps move theta by O(lr), so for a step T continuous at its mean "
    "state and descending there (<T(S1 F), F> > 0: assumed) T(R_k) = T(S1 F) + O(sigma_f / A_f), and in normalised "
    "time the run is the ODE d theta / dt = -c T(F(theta)) at lr = h + Delta - u (slow and hybrid memory's drift-only "
    "rule, p15 (4.7)). A finite-range reading, not a limit in K = D / B: on the iso-horizon family sigma_f / A_f grows "
    "like K^1/2, so the step's bias (O((sigma_f / A_f)^2) where every entry or counted singular value of the mean "
    "clears the noise, first order otherwise) stays small only by the dominance's margin at the stated corners. A "
    "spectral readout needs the mean's counted singular directions above the filtered noise's operator norm; a "
    "rank-deficient mean leaves its null directions to the noise (subleading). Derived here, unreviewed.",
)
FILTERED_DOMINANCE = "filtered first-moment dominance"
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
    """`TrainingScale.epsilon_response`: eps co-scaled with what it is added to, fixed and dominant, or open."""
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
    displacement: Mono = Mono()    # Delta, the distance the run moves the parameter, read like A (exposure)
    # each axis's sizes over the transfer, in the units `torch_bridge.param_groups`' ``base_axis_sizes`` are given in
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
    noise_asserted: bool = False    # the noise side asserted for every readout, A/sigma unstated (`noise_dominated`)
    transfer_asserted: bool = False     # a stated A/sigma checks the base point; the transferred run's side is asserted
    innovations: Innovations | None = Innovations.GAUSSIAN      # None: no law, every read law stated instead
    duration_exponent: Fraction | None = None   # gamma_D (`asserted_duration_exponent`); None: not asserted

    @classmethod
    def noise_dominated(cls, *axes: str, duration_exponent: Fraction | None,
                        mean_noise_ratio: float | None = None) -> "TrainingScale":
        """The user's assertion that the base and transferred runs are noise-dominated (B < B_simple) at both ends,
        read on the iso-horizon family: sigma fixed, A ~ sigma D^-1/2 (at each parameter's own tokens), Delta =
        Theta(1), at the base point of batch, tokens and ``axes`` (the axes a parameter's exposure moves its effective
        batch along, `parameter_exposures`). ``mean_noise_ratio`` None: the assertion covers what each readout reads
        (a fixed filter's first moment, `_filtered_side`). Given (below 1), it is A/sigma at the base point, compared
        there (a fixed filter lifting it to its mean's side is refused); the transferred run's side stays asserted
        (``transfer_asserted``: no range is enforced at render).
        ``duration_exponent``: gamma_D, or None to leave the duration factors undetermined."""
        if mean_noise_ratio is not None and mean_noise_ratio >= 1:
            raise ValueError("noise_dominated: mean_noise_ratio must be below 1")
        return cls(Mono.of(tokens="-1/2"), axis_ranges=tuple((axis, 1, 1) for axis in ("batch", "tokens", *axes)),
                   mean_noise_ratio=mean_noise_ratio, noise_asserted=mean_noise_ratio is None,
                   transfer_asserted=mean_noise_ratio is not None, duration_exponent=duration_exponent)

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
        if self.duration_exponent is not None:
            if isinstance(self.duration_exponent, bool) or not isinstance(self.duration_exponent, (int, Fraction)):
                raise ValueError("duration_exponent must be an exact rational")
            object.__setattr__(self, "duration_exponent", Fraction(self.duration_exponent))
        if self.mean_noise_ratio is not None and self.mean_noise_ratio <= 0:
            raise ValueError("mean_noise_ratio must be positive")
        if self.noise_asserted and self.mean_noise_ratio is not None:
            raise ValueError("noise_asserted leaves A/sigma unstated: a stated mean_noise_ratio is compared instead")
        if self.transfer_asserted and (self.mean_noise_ratio is None
                                       or any(low < high for _, low, high in self.axis_ranges)):
            raise ValueError("transfer_asserted checks A/sigma at the base point: a ratio, and ranges of one point")
        if self.noise_asserted and self.regime_change:
            raise ValueError("noise_asserted states the noise side at both ends: no regime change")
        if self.rho3 is not None and self.rho3 < 0:
            raise ValueError("rho3 must be nonnegative")
        if self.eps_bias is not None and self.eps_bias < 0:
            raise ValueError("eps_bias must be nonnegative")
        if self.innovations is not None and (self.rho3 is not None or self.eps_bias is not None
                                             or self.stationary_response is StationaryResponse.SKEWED):
            raise ValueError("innovations are a symmetric law; the skew certificate inputs (rho3, eps_bias) and a "
                             "skewed stationary response describe a skewed one: pass innovations=None")

    def _dominant(self, label: str, noise: Mono, factors=()) -> tuple[Mono | None, str | None]:
        """A or ``noise``, whichever dominates over the corners of the stated ranges, the ratio A/sigma times the exact
        ``factors`` ((value, power) pairs), or why neither does; the noise where it is asserted."""
        if self.noise_asserted:
            return noise, None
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
        signs = []
        for point in itertools.product(*(ranges[a] for a in axes)):
            at = dict(zip(axes, point))
            signs.append(certified.sign_of_log([(Fraction(self.mean_noise_ratio), Fraction(1)), *factors,
                                                *((Fraction(at[axis]), power) for axis, power in ratio.powers)]))
        if 0 in signs:
            return None, f"{label}: A and noise meet at a boundary of the stated axis ranges"
        if min(signs) < 0 < max(signs):
            return None, f"{label}: A and noise cross inside the stated axis ranges"
        return (self.mean_gradient if min(signs) > 0 else noise), None

    def _noises(self, batch: Mono, tokens: Mono) -> tuple[Mono, Mono]:
        """The noise each moment's A is compared with: the run's (a) and one step's (b)."""
        return tuple(SDE_MOMENT_CANDIDATE.exponent(source=self.token_noise, axis=axis)[0] for axis in (tokens, batch))

    def checked_ranges(self, *, batch: Mono = B, tokens: Mono = D,
                       require_first: bool = True) -> tuple[tuple[str, float, float], ...]:
        """The stated ranges the sides `moments` requires are compared over (`_dominant`): those of the axes a stated
        A/sigma moves along against the step's noise and, with ``require_first``, the run's; none where the transferred
        run's side is asserted."""
        if self.mean_noise_ratio is None or self.transfer_asserted:
            return ()
        noises = self._noises(batch, tokens)[0 if require_first else 1:]
        moved = {axis for noise in noises for axis, power in (self.mean_gradient - noise).powers if power}
        return tuple(stated for stated in self.axis_ranges if stated[0] in moved)

    def moments(self, *, batch: Mono = B, tokens: Mono = D,
                require_first: bool = True) -> tuple[Mono | None, Mono | None, Stated, str | None]:
        noise_a, noise_b = self._noises(batch, tokens)
        a, error_a = self._dominant("first moment a", noise_a)
        b, error_b = self._dominant("root second moment b", noise_b)
        ranges = ", ".join(f"{n} in [{lo:g},{hi:g}]" for n, lo, hi in self.axis_ranges) or "no axis range"
        relative = ("unstated (the noise side is asserted, whatever the exponents)" if self.noise_asserted else
                    "unstated" if self.mean_noise_ratio is None else f"{self.mean_noise_ratio:g}")
        if self.noise_asserted:
            ends = "asserted noise-dominated at both ends for every readout, not checked (`noise_dominated`)"
        elif self.mean_gradient == noise_b:
            ends = "not compared (A and the step's noise share an exponent)"
        elif self.mean_noise_ratio is None or not self.axis_ranges:
            ends = "not checked (no ratio or no range stated)"
        elif self.transfer_asserted:
            ends = "the ranges are one point, so only the base is checked and the transferred run's side is asserted"
        elif all(low == high for _, low, high in self.axis_ranges):
            ends = "the ranges are one point: only that build is checked, and rendered"
        else:
            ends = "checked at the corners of the ranges, which suffice under the stated power laws"
        assumption = Stated("two-moment dominance", f"A/sigma = {relative} where every scaled axis equals 1 (absolute "
                            f"units) stays on one side of 1 over the corners of {ranges} (exact; "
                            f"near A = sigma neither regime holds, and a regime change's "
                            f"log D forgetting time is stated only under regime_change), A scaling as "
                            f"{self.mean_gradient} and one use's gradient noise sigma as {self.token_noise}; the "
                            "step's noise sigma / sqrt(P_noise) is read as sigma B^-1/2, so P_noise / B is fixed along the "
                            "scaled axes (not derived along width and depth). In run terms (the root second moment's "
                            "comparison): B on one side of B_simple = Sigma / G^2 per entry (below it: noise dominant) "
                            "on the base and the transferred run alike; "
                            f"{ends}.")
        return a, b, assumption, (error_a if require_first else None) or error_b


@dataclass(frozen=True)
class Undetermined:
    reason: str

    def __str__(self):
        return f"undetermined ({self.reason})"


def sparse_batch_law(name: str, geometry) -> Undetermined | None:
    """Refuse the generic entrywise batch law without primitive-declared full gradient support. A lookup reads the
    columns of the ids its batch holds, so the read share and the gradient on a read column move with B as the batch's
    ids fill the table, which the minibatch-mean law (every entry a mean of B samples) does not describe."""
    if geometry.gradient_support == "full":
        return None
    if not geometry.lookup_only:
        return Undetermined(f"{name}: no primitive-declared full gradient support; its entrywise batch law "
                            "is not derived")
    return Undetermined(f"{name}: a lookup's step reads the columns of the ids its batch holds; how that support and "
                        "the gradient on a read column scale with the batch is not derived")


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
    decided: tuple[Decided, ...] = field(default=(), repr=False)    # obligations decided at this use, under a guard
    # the ranges its sides were compared over (`TrainingScale.checked_ranges`), enforced at render
    checked_ranges: tuple[tuple[str, float, float], ...] = field(default=(), repr=False)
    response_source: str = "transform"
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    offset_certificate_status: CertificateStatus = field(default=CertificateStatus.UNCHECKED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)

    @property
    def axes(self) -> frozenset[str]:
        """The axes its exponents move along: batch, tokens and the exposure's."""
        return frozenset({"batch", "tokens"} | self.exposure.scale.axes)


def _filter_power_sums(transform: Transform | TransformRuleData, betas) -> tuple[Fraction, Fraction] | None:
    """(S3, S2), S_p = sum_k |h_k|^p exactly for the filter returned by a transform; None where not closed form."""
    filt = transform.momentum_filter(betas)
    sums = filt.exact_power_sum(3), filt.exact_power_sum(2)
    return None if None in sums else sums


def momentum_filter_tau(transform: Transform | TransformRuleData, betas) -> float:
    """S3/S2^(3/2), S_p = sum_k |h_k|^p, for the filter returned by a transform."""
    if (sums := _filter_power_sums(transform, betas)) is not None:
        return certified.product([(sums[0], Fraction(1)), (sums[1], Fraction(-3, 2))])
    filt = transform.momentum_filter(betas)
    return filt.power_sum(3) / filt.power_sum(2) ** 1.5  # boundary: float — executed filter statistic


def _claim_names(claims) -> str:
    return ", ".join(claim.name for claim in claims)


def _has_joint_scaling(m: Mono, gamma: Mono, horizon: Mono) -> bool:
    return SDE_FIXED_MATCHING.exponent(mean_response=m, integrated_covariance=gamma)[0] == horizon


def _filter_betas(moving, betas: tuple[float, float] | None) -> tuple[Gaps, ...]:
    """The betas a filter is read at: symbolic, except a fixed clock's given base value (exact), where the filter's
    own form at that value is the one executed (Lion's two taps at beta2 = 0)."""
    symbolic = Gaps.betas()
    if betas is None:
        return symbolic
    return tuple(gap if moves else as_gaps(beta) for moves, beta, gap in zip(moving, betas, symbolic))


def _memory_error(data: TransformRuleData, clocks: MemoryClocks, betas: tuple[float, float] | None) -> str | None:
    """Why the executed first moment's memory does not move with the declared clocks: every geometric tail r of its
    filters at symbolic betas moves iff its exact gap 1 - r vanishes on the clocks (`_tail_moves`), and the
    first moment's class decides whether that is required (slow) or refused (hybrid, fixed: a tail on the moving beta2
    is not hybrid); a filter without a tail has fixed memory."""
    if clocks.first == Mono() and clocks.second == Mono():
        return None         # fixed clocks: betas held constant, so any executed tail (whatever it reads) is O(1) memory
    name = data.transform.name
    moving = [int(clock != Mono()) for clock in (clocks.first, clocks.second)]
    powers, off_path = _clock_powers((clocks.first, clocks.second))
    constants, error = _base_gaps(betas)
    if error:
        return error
    for filter_of in (data.momentum_filter, data.step_scale_filter):
        try:
            filt = filter_of(_filter_betas(moving, betas))
        except UnsupportedMeasurementError:
            return f"transform {name} declares no executed momentum filter, so its memory is unchecked"
        except NotEvaluated as reason:
            return f"transform {name}: its filter is not evaluated at symbolic betas ({reason})"
        tails = [_tail_moves(r, moving, None if off_path else powers, constants) for _, r in filt.tails]
        for moves in tails or [False]:        # a filter without a tail has fixed memory
            if isinstance(moves, str):
                return f"transform {name}: first-moment filter: {moves}"
            if moves == (clocks.first == Mono()):
                memory = "a moving memory clock" if moves else "memory clock 1"
                return (f"transform {name}: a first-moment filter tail has {memory}, but the declared "
                        f"{data.memory_class.value} first-moment clock is {clocks.first}")
    return None


def _tail_moves(r, moving, powers, constants) -> bool | str:
    """Whether a tail's gap 1 - r (in lowest terms) vanishes on the clocks, its numerator's order above its
    denominator's, or why that is not read (r not in (0, 1) near beta = 1): at the clocks' ``powers``, or, where they
    are not powers of B/D (None), at every positive powers of the ``moving`` gaps (`_power_cells`), refused where those
    disagree."""
    try:
        decays = [_tail_decay(r, at, constants)
                  for at in ([powers] if powers is not None else _power_cells(as_gaps(r), moving))]
    except VanishingLead as reason:
        return str(reason)
    reasons = [decay for decay in decays if isinstance(decay, str)]
    if reasons:
        return reasons[0]
    if len({decay > 0 for decay in decays}) > 1:
        return (f"whether a tail gap 1 - {r} vanishes depends on the moving gaps' powers, and the clocks are not "
                "powers of B/D")
    return decays[0] > 0


def _power_cells(r: Gaps, moving) -> list[list[Fraction]]:
    """Powers of the moving gaps, one inside each cell and on each wall of positive powers (up to scale) where no two
    monomials of r and 1 - r tie: the orders of r and 1 - r, and their leading signs, are constant on each."""
    moved = [i for i, m in enumerate(moving) if m]
    if len(moved) < 2:
        return [list(map(Fraction, moving))]      # one moving gap: its power only scales every order
    i, j = moved        # powers (1, s): monomials k, l tie at s = (k_i - l_i) / (l_j - k_j)
    monomials = set(r.num) | set((1 - r).num) | set(r.den)
    walls = sorted({Fraction(k[i] - l[i], l[j] - k[j]) for k, l in itertools.combinations(monomials, 2)
                    if (k[i] - l[i]) * (l[j] - k[j]) > 0})
    ends = [walls[0] / 2, walls[-1] * 2] if walls else [Fraction(1)]
    slopes = walls + ends + [(a + b) / 2 for a, b in zip(walls, walls[1:])]
    return [[Fraction(1) if n == i else s if n == j else Fraction(0) for n in range(len(moving))] for s in slopes]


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


def _gaussian_response_assumption(data: TransformRuleData, scope: ResponseScope, betas, joint: str) -> Stated:
    """What the transform's response claims prove under iid Gaussian innovations at a frozen parameter, and what stays
    assumed (``joint``: the memory class's moving-parameter limit)."""
    checked = "betas not given, so not checked" if betas is None else f"checked at betas {betas}"
    return Stated("iid Gaussian innovations, frozen parameter",
                  f"Proved in Lean for the executed step under iid Gaussian innovations: {scope.proved} "
                  f"({_claim_names(data.response_claims)}). Uniform over the window when {scope.window} "
                  f"({checked}): {scope.window_why}. {scope.gaps}{joint}")


def _fixed_offset_assumption(data: TransformRuleData, scale: TrainingScale,
                             betas, exposure: Exposure) -> tuple[Stated, CertificateStatus]:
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
    certificate = CertificateStatus.UNCHECKED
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
        elif (sums := _filter_power_sums(data, betas)) is None:
            status = "unchecked because the executed filter's power sums are not closed form"
        else:
            half = Fraction(1, 2)
            corners = [[(Fraction(2 * scale.rho3), Fraction(1)), (sums[0], Fraction(1)), (sums[1], -3 * half),
                        (exposure.constant, -half)]
                       + [(Fraction(x), token_scale.get(axis) * half - batch_scale.get(axis))
                          for axis, x in zip(required, point)]
                       for point in itertools.product(*(ranges[axis] for axis in required))]
            eps = Fraction(scale.eps_bias)
            if scale.rho3 == 0:
                lhs, passed = 0.0, True  # boundary: float — the reported left side
            else:
                lhs = max(certified.product(terms) for terms in corners)
                passed = eps > 0 and all(certified.sign_of_log([*terms, (eps, Fraction(-1))]) <= 0 for terms in corners)
            certificate = CertificateStatus.PASSED if passed else CertificateStatus.FAILED
            status = (f"{'passes' if passed else 'fails'} over the stated ranges "
                      f"({lhs:.6g} <= {scale.eps_bias:g})")
    return (Stated("fixed-memory offset condition",
                   base + " sufficient scalar condition 2*rho3*tau_w*sqrt(D)/B <= eps_bias " + status + "."),
            certificate)


def _averaging(clock: Mono) -> tuple[Mono | None, str | None]:
    """Exponent of max(1 - beta, 1 / steps), 1 / steps = B/D (claim SDE_FILTERED_NOISE). A clock (B/D)^p is the larger
    for p <= 1 (many steps); any other clock is only comparable up to the constants dropped (FILTERED_RMS)."""
    p = horizon_power(clock)
    if p is None:
        return None, f"EMA clock {clock} is not a power of B/D, so it is not comparable with 1/steps"
    return (clock if p <= 1 else H), None


def _base_gaps(betas: tuple[float, float] | None) -> tuple[tuple[Fraction, ...] | None, str | None]:
    """The base gaps 1 - beta a leading sign may need (`symbolic_betas.lead`; None: not given), or why they are not
    usable."""
    if betas is None:
        return None, None
    if not all(0 <= beta < 1 for beta in betas):
        return None, f"base betas {betas} are not in [0, 1)"
    return tuple(1 - Fraction(beta) for beta in betas), None


def _filter_gain(data: TransformRuleData, clocks: tuple[Mono, Mono],
                 betas: tuple[float, float] | None) -> tuple[Mono | None, str | None]:
    """Exponent of the executed first moment over the bias-corrected EMA: its step-scale filter's sum over the run
    unless the transform divides it out (a sign set by the base betas read at ``betas``, as `_squared_weight_ratio`
    does); O(1) on fixed clocks."""
    if data.bias_corrected:
        return Mono(), None
    powers, error = _clock_powers(clocks)
    if error or not any(powers):
        return (None, error) if error else (Mono(), None)
    constants, error = _base_gaps(betas)
    if error:
        return None, error
    try:
        filt = data.step_scale_filter(_filter_betas(powers, betas))
    except UnsupportedMeasurementError:
        return None, f"transform {data.transform.name} declares no executed momentum filter"
    except NotEvaluated as reason:
        return None, f"transform {data.transform.name}: its filter is not evaluated at symbolic betas ({reason})"
    parts = _filter_parts(filt, powers, constants)
    if isinstance(parts, str):
        return None, f"transform {data.transform.name}: first-moment filter: {parts}"
    _, head_sum, tails = parts
    total = _leading([head for head in (head_sum,) if head] + [_run_sum(*tail) for tail in tails],
                     "its sum over the run")
    if isinstance(total, Lead) and total.sign != 1:
        total = "its sum over the run is not positive"
    if isinstance(total, str):
        return None, f"transform {data.transform.name}: first-moment filter: {total}"
    return H * total.order, None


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


def _clock_powers(clocks) -> tuple[list[Fraction] | None, str | None]:
    """Each clock's exponent p in (B/D)^p."""
    powers = []
    for clock in clocks:
        power = horizon_power(clock)
        if power is None or power < 0:
            return None, f"EMA clock {clock} is not a nonnegative power of B/D"
        powers.append(power)
    return powers, None


def _run_sum(coefficient: Lead, decay: Fraction) -> Lead:
    """A geometric tail's sum over the run, c r^L / (1 - r) truncated at its K steps: order(c) - min(order(1 - r), 1)
    (claim SDE_FILTER_PARTIAL_SUM)."""
    return Lead(SDE_FILTER_PARTIAL_SUM.exponent(coefficient=H * coefficient.order,
                                                averaging=H * min(decay, 1))[0].get("batch"), coefficient.sign)


def _tail_decay(r, powers, constants) -> Fraction | str:
    """The exact order of a tail's gap 1 - r on the clocks (`symbolic_betas.lead`), or why r is not in (0, 1) near
    beta = 1."""
    decay, ratio = lead(1 - as_gaps(r), powers, constants), lead(as_gaps(r), powers, constants)
    if decay is None or ratio is None or decay.order < 0 or decay.sign != 1 or ratio.order != 0 or ratio.sign != 1:
        return f"a tail ratio {r} is not in (0, 1) near beta = 1"
    return decay.order


def _filter_parts(filt, powers, constants) -> tuple[list[Lead], Lead | None, list[tuple[Lead, Fraction]]] | str:
    """A symbolic filter's leading parts on the clocks (`symbolic_betas.lead`): each head weight h_k = taps[k] +
    sum_j c_j r_j^k (k < len(taps)), their exact sum, and each tail's coefficient c_j with the order of 1 - r_j."""
    weights = [tap + sum((c * r ** k for c, r in filt.tails), 0) if k else tap for k, tap in enumerate(filt.taps)]
    try:
        heads = [found for found in (lead(as_gaps(w), powers, constants) for w in weights) if found is not None]
        tails = []
        for c, r in filt.tails:
            decay = _tail_decay(r, powers, constants)
            if isinstance(decay, str):
                return decay
            tails.append((lead(as_gaps(c), powers, constants), decay))
        return heads, lead(sum((as_gaps(w) for w in weights), as_gaps(0)), powers, constants), tails
    except VanishingLead as reason:
        return str(reason)


def _leading(terms: list[Lead], what: str) -> Lead | str:
    """The leading part of a sum of terms, or why it is not read: terms tying at the least order with signs that are
    mixed or open may cancel."""
    if not terms:
        return f"{what} vanishes identically"
    least = min(term.order for term in terms)
    signs = {term.sign for term in terms if term.order == least}
    if len(signs) != 1 or None in signs or 0 in signs:
        return f"the terms of {what} at order (B/D)^{least} may cancel (signs {sorted(map(str, signs))})"
    return Lead(least, signs.pop())


def _squared_weight_ratio(data: TransformRuleData, clocks: tuple[Mono, Mono],
                          betas: tuple[float, float] | None) -> tuple[Mono | None, bool | None, str | None]:
    """v, the exponent of max(sum f^2 / (sum f)^2, B/D) over the run for the readout's executed momentum filter f (its
    accumulated covariance exponent alpha = v / h), whether f has a negative weight (None: its sign depends on base
    betas not given), or why it is not derived. f is evaluated at symbolic betas (`symbolic_betas`): each weight's and
    tail's leading order and sign are exact (`_filter_parts`, base constants from ``betas`` where a sign needs them),
    sum f is the heads plus the tails' sums over the run, sum f^2 the heads squared plus each tail pair's
    c_j c_l (r_j r_l)^L / (1 - r_j r_l) over the run (`_run_sum`), its order read only where a square of a term of
    certain sign sets it. EMA and heavy ball on (B/D)^p: v = min(p, 1) h; Lion's argument on (p1, p2 <= 1):
    min(2 p1, p2) h (pro answer p15 (7.20); P47 4), its tail truncated by the run beyond it."""
    name = data.transform.name
    powers, error = _clock_powers(clocks)
    if error:
        return None, None, error
    try:
        filt = data.momentum_filter(_filter_betas(powers, betas))
    except UnsupportedMeasurementError:
        return None, None, f"transform {name} declares no executed momentum filter"
    except NotEvaluated as reason:
        return None, None, f"transform {name}: its filter is not evaluated at symbolic betas ({reason})"
    coefficients = [as_gaps(x) for x in filt.taps] + [as_gaps(x) for tail in filt.tails for x in tail]
    if powers[0] and not any(depends_on(x, 0) for x in coefficients):
        return None, None, f"transform {name}: its executed filter does not follow its declared first-moment clock " \
                           f"{clocks[0]}"
    constants, error = _base_gaps(betas)
    if error:
        return None, None, error
    parts = _filter_parts(filt, powers, constants)
    if isinstance(parts, str):
        return None, None, f"transform {name}: {parts}"
    heads, head_sum, tails = parts
    signs = [head.sign for head in heads] + [coefficient.sign for coefficient, _ in tails]
    negative = True if -1 in signs else None if None in signs or 0 in signs else False
    if not any(powers):
        return Mono(), negative, None
    total = _filter_sum(head_sum, tails)
    # a diagonal pair c_j^2 is positive whatever c_j's sign; 1 - r_j r_l's order is the least of its two decays'
    pairs = [_run_sum(Lead(first.order + second.order,
                           1 if j == l else None if None in (first.sign, second.sign) else first.sign * second.sign),
                      min(decay, other))
             for j, (first, decay) in enumerate(tails) for l, (second, other) in enumerate(tails)]
    # a square's order is exact only where its term's leading part cannot vanish (its sign certified or read at betas)
    exact = [head.sign is not None for head in heads] + [j != l or first.sign is not None
                                                         for j, (first, _) in enumerate(tails) for l in range(len(tails))]
    terms = [Lead(2 * head.order, 1) for head in heads] + pairs
    squares = _leading(terms, "its sum of squares")
    for found in (total, squares):
        if isinstance(found, str):
            return None, None, f"transform {name}: {found}"
    if not any(certain and term.order == squares.order for certain, term in zip(exact, terms)):
        return None, None, (f"transform {name}: its sum of squares at order (B/D)^{squares.order} is only a lower "
                            "bound: every square there is of a term whose leading part may vanish at base betas not "
                            "given")
    exponent = squares.order - 2 * total.order
    if exponent < 0:
        return None, None, f"transform {name}: its squared-weight ratio grows with the run"
    return H * min(exponent, Fraction(1)), negative, None


def _filter_sum(head_sum: Lead | None, tails: list[tuple[Lead, Fraction]]) -> Lead | str:
    """The leading part of a filter's sum over the run: its heads' sum and each tail's truncated sum (`_run_sum`)."""
    return _leading([head for head in (head_sum,) if head] + [_run_sum(*tail) for tail in tails], "its sum")


def _run_clock_carrier(data: TransformRuleData, clocks: tuple[Mono, Mono], betas) -> str | None:
    """Why a readout of a filter faster than the run has no established parameter-only diffusion: a tail as slow as the
    run (gap order >= 1) carries the filter's leading sum. For Lion's argument at p2 = 1, 0 < p1 < 1/2 the limit is
    coloured (P47 4); elsewhere (p2 > 1, other filters) a parameter-only limit is unproved, not refuted. Called where
    `_squared_weight_ratio` read the same filter, so its parts are read."""
    powers, _ = _clock_powers(clocks)
    _, head_sum, tails = _filter_parts(data.momentum_filter(_filter_betas(powers, betas)), powers,
                                       _base_gaps(betas)[0])
    total = _filter_sum(head_sum, tails)
    if any(decay >= 1 and _run_sum(coefficient, decay).order == total.order for coefficient, decay in tails):
        return (f"transform {data.transform.name}: a tail as slow as the run carries its filter's DC gain while its "
                "squared-weight ratio is faster, so a parameter-only diffusion is not established (P47 4: it fails "
                "for Lion's argument at p2 = 1, 0 < p1 < 1/2; unproved elsewhere)")
    return None


def _filter_sums(data: TransformRuleData, betas) -> tuple[Fraction, Fraction] | str:
    """(S1, S2): the readout filter's DC gain sum_k h_k and squared weights sum_k h_k^2, exact at the base ``betas``
    (at any, for a filter that reads none), or why they are not available."""
    try:
        filt = data.momentum_filter(Gaps.betas() if betas is None else betas)
    except UnsupportedMeasurementError:
        return "it declares no executed momentum filter"
    except NotEvaluated as reason:
        return f"its filter is not evaluated at symbolic betas ({reason})"
    if betas is None:
        if any(depends_on(as_gaps(x), i) for x in (*filt.taps, *itertools.chain(*filt.tails)) for i in range(2)):
            return "base betas not given, and its filter reads them"
        taps = tuple(map(float, filt.taps))        # boundary: float — its stored float coefficients
        tails = tuple((float(c), float(r)) for c, r in filt.tails)     # boundary: float — its stored float coefficients
        filt = Filter(taps, tails)
    return filt.exact_dc_gain, filt.exact_power_sum(2)


def _dc_gain_positive(data: TransformRuleData) -> bool:
    """Whether the readout filter's DC gain is certified positive at every base beta in (0, 1) (`symbolic_betas.lead` on
    the open unit box)."""
    try:
        gain = lead(as_gaps(data.momentum_filter(Gaps.betas()).dc_gain), (0, 0))
    except (UnsupportedMeasurementError, NotEvaluated):
        return False
    return gain is not None and gain.sign == 1


def _filtered_side(scale: TrainingScale, data: TransformRuleData, betas, b: Mono | None, step_noise: Mono,
                   reads_side: bool) -> tuple[bool | None, Stated, float | None, str | None]:
    """(mean-dominated, premise, lift S1 / sqrt(S2), refusal) of a fixed filter's first moment, its mean S1 A against
    its noise sqrt(S2) sigma B^-1/2. The side is the noise's where the caller asserts it; the per-step side ``b``
    where the lift cannot move it (a dominant mean and S1 >= sqrt(S2), or the noise and S1 <= sqrt(S2)); else decided
    exactly (`_filter_sums`) at the corners of the stated ranges; else None, which refuses a readout that reads it
    (``reads_side``). A DC gain that is not positive refuses every readout."""
    asserted = "the caller asserts A/sigma below it on the base and transferred runs (`TrainingScale.noise_dominated`)"
    per_step_mean = b is not None and b != step_noise
    sums = _filter_sums(data, betas)
    if isinstance(sums, str):
        head = ("A fixed filter's first moment is mean-dominated above A/sigma = sqrt(S2) / S1, a threshold not "
                f"evaluated ({sums})")
        if scale.noise_asserted:
            premise = Stated(FILTERED_DOMINANCE, f"{head}; {asserted}.")
            if _dc_gain_positive(data):
                return False, premise, None, None
            return None, premise, None, (f"its fixed filter's DC gain is not certified positive ({sums}), so no "
                                         "descent is derived on either side")
        if per_step_mean and _squared_weight_ratio(data, (Mono(), Mono()), betas)[1] is False:
            return True, Stated(FILTERED_DOMINANCE, f"{head}; its taps are nonnegative at every base beta, so S1 >= "
                                "sqrt(S2) and its mean dominates wherever the per-step mean does (`two-moment "
                                "dominance`)."), None, None
        return None, Stated(FILTERED_DOMINANCE, f"{head}: its side is not decided."), None, (
            f"its fixed filter's side is not decided ({sums}): it is read from its exact sums or the caller's "
            "assertion (`TrainingScale.noise_dominated`)" if reads_side else None)
    s1, s2 = sums
    at = f"the executed base betas {betas}" if betas is not None else "every base beta (its filter reads none)"
    printed = f"S1 = {float(s1):.6g} (its DC gain) and S2 = {float(s2):.6g}"      # boundary: float — printed sums only
    head = ("A fixed filter's readout sees its first moment's mean S1 A against its noise sqrt(S2) sigma B^-1/2, "
            f"{printed} (its squared weights) exact at {at}")
    if s1 <= 0:
        cancels = "its mean cancels" if not s1 else "its mean is reversed"
        return None, Stated(FILTERED_DOMINANCE, f"{head}: {cancels}."), None, (
            "its fixed filter's DC gain is zero, so the mean gradient gives no first-order drift" if not s1 else
            "its fixed filter's DC gain is negative, so its step ascends the mean gradient")
    factors = ((s1, Fraction(1)), (s2, Fraction(-1, 2)))
    lift = certified.product(factors)
    ratio = scale.mean_noise_ratio
    count = float(s1 * s1 / s2)       # boundary: float — printed count only
    threshold = (f"{head}: averaging S1^2 / S2 = {count:.4g} steps lifts the per-step A/sigma by S1 / sqrt(S2) "
                 f"= {lift:.4g}, so it is mean-dominated above A/sigma = {1 / lift:.4g}")
    if scale.noise_asserted:
        return False, Stated(FILTERED_DOMINANCE, f"{threshold}; {asserted}, not checked."), lift, None
    moves = scale.mean_gradient - step_noise
    error = None
    if moves != Mono() and b is not None and (s1 * s1 >= s2 if per_step_mean else s1 * s1 <= s2):
        mean, decided = per_step_mean, "the lift cannot move the per-step side (`two-moment dominance`), which it keeps"
    elif ratio is None:
        mean, error, decided = None, "filtered first moment: A/sigma is not stated", "A/sigma is not stated"
    elif moves == Mono():       # one exponent: the ratio alone decides, at every point
        sign = certified.sign_of_log([(Fraction(ratio), Fraction(1)), *factors])
        mean, error = (sign > 0, None) if sign else (None, "filtered first moment: A and noise meet")
        decided = f"A/sigma = {ratio:g}, {ratio * lift:.4g} filtered, at every point (A and the noise share an exponent)"
    else:
        side, error = scale._dominant("filtered first moment", step_noise, factors)
        mean = None if error else side == scale.mean_gradient
        if mean and scale.transfer_asserted:
            mean, error = None, ("filtered first moment: mean-dominated at the base point, against the noise side "
                                 "asserted for the transferred run (`TrainingScale.noise_dominated`); state the "
                                 "ranges the transfer covers (`axis_ranges`)")
        over = ("the one point of the stated ranges, which must be the noise's: the transferred run's side is asserted "
                "(`transfer_asserted`)" if scale.transfer_asserted else
                "the corners of the stated ranges only (a range of one point is that build alone); a build outside "
                "them is refused at render (`torch_bridge.param_groups`)")
        decided = f"A/sigma = {ratio:g} where every scaled axis is 1, compared exactly at {over}"
    return mean, Stated(FILTERED_DOMINANCE, f"{threshold}; {decided}."), lift, error if reads_side else None


def _filtered_state(b: Mono, gain: Mono, v: Mono) -> Mono:
    """The readout's filtered state where the noise dominates it: the per-step noise b averaged over the filter's
    correlation length, times its DC gain."""
    return SDE_FILTERED_NOISE.exponent(noise=b, averaging=v)[0] + gain


def _readout_response(mean: Mono, b: Mono, gain: Mono, v: Mono, grade) -> tuple[Mono, Mono]:
    """(m, Gamma): the mean response and integrated covariance of a readout of grade p_a in its filtered state and p_b
    in states concentrated at b (`CENTRED_RESPONSE_LAW`). 2 m - Gamma = 2 (mean - b), the horizon at the weak force."""
    filtered = _filtered_state(b, gain, v)
    readout = SDE_TRANSFORM_RESPONSE.exponent(first_contribution=grade.first * filtered,
                                              second_contribution=grade.second * b)[0]
    m = SDE_FIXED_MEAN_RESPONSE.exponent(mean_gradient=mean, gain=gain, filtered=filtered, readout=readout)[0]
    return m, SDE_FIXED_INTEGRATED_COVARIANCE.exponent(readout=readout, averaging=v)[0]


def _readout_certificate(data: TransformRuleData, grade, v: Mono, negative_tap: bool | None, scale: TrainingScale,
                         taps: str) -> tuple[tuple[Stated, ...], str | None]:
    """What a readout nonlinear in its filtered state, on a filter faster than the run, declared monotone or of
    invariant descent, rests on, and why it is refused if it is: a bounded (degree-0) readout; monotone, its unit ball's
    LMO (the gradient of the dual norm: a positive definite mean susceptibility under nondegenerate Gaussian noise, so
    the drift J_1 T is nonzero), else its invariant descent under isotropic Gaussian innovations (J = chi I, chi > 0,
    `ISOTROPIC_INNOVATIONS`); and nonnegative filter taps (checked as ``taps`` says; None: unchecked) for Mehler's
    covariance sandwich (on a fixed filter a nonzero long-run covariance is stated instead)."""
    name = data.transform.name
    if scale.innovations is not Innovations.GAUSSIAN:
        law = "no law is declared" if scale.innovations is None else "only a sign-symmetric law is stated"
        return (), f"transform {name}: its readout's susceptibility certificate needs Gaussian innovations, and {law}"
    if grade.first or grade.second:
        return (), f"transform {name}: its readout of grade {grade} is not bounded (degree 0)"
    if data.transform.spectral and data.rank_capped:
        return (), (f"transform {name}: its spectral step's cap binds its counted gradient rank, along an axis or at "
                    "the base build (any cap where the base counts are not read), and its readout's susceptibility "
                    "certificate reads Gaussian innovations nondegenerate over the entries")
    spectral = (SPECTRAL_MEAN_INSIDE_NOISE,) if data.transform.spectral else ()
    monotonicity = data.monotonicity
    ball = None
    if monotonicity is not None and monotonicity.monotone:
        try:
            ball = data.transform.unit_ball()
        except DerivationError:
            pass
    if ball is not None:
        susceptibility = SIGN_SUSCEPTIBILITY if ball.blocks == "entries" else NORM_GRADIENT_SUSCEPTIBILITY
        certificate = (monotonicity.why, susceptibility, NONDEGENERATE_INNOVATIONS, *spectral)
    elif data.invariant_descent is not None:
        certificate = (*data.invariant_descent.premises, ISOTROPIC_INNOVATIONS, *spectral)
    else:
        return (monotonicity.why,), (f"transform {name}: its readout is monotone but no unit ball's LMO, so its "
                                     "mean susceptibility is only positive semidefinite")
    if negative_tap is False:
        return certificate + (_mehler_covariance(taps),), None
    if v != Mono():
        found = "a negative weight" if negative_tap else "a weight whose sign depends on base betas not given"
        return certificate, (f"transform {name}: its readout filter has {found} ({taps}) on a clock between fixed and "
                             "the run, where Mehler's lower bound on its accumulated covariance fails")
    return certificate + (_long_run_covariance(taps if negative_tap else None),), None


def _mehler_covariance(taps: str) -> Stated:
    return Stated(
        "Mehler covariance sandwich",
        f"For a non-constant readout T of a Gaussian filtered state with nonnegative filter taps (checked {taps}), "
        "rho_j^k0 ||J_k0 T||^2 <= Cov(T(R_0), T(R_j)) <= rho_j Var T (k0 its lowest nonzero chaos), so its accumulated "
        "covariance has its filter's exponent (derived here, unreviewed: docs/research/optimizer_calculus.md; sign's "
        "arcsine law: pro answer p16 (9.1), unverified).")


def _long_run_covariance(taps: str | None) -> Stated:
    """Stated where Mehler's lower bound is unavailable on a fixed readout filter: a negative weight found ``taps``,
    or (None) a weight whose sign needs base betas that were not given."""
    found = f"has a negative weight {taps}" if taps else "has a weight whose sign depends on base betas not given"
    return Stated("nonzero long-run covariance",
                  f"The readout's fixed filter {found}, so Mehler's lower bound is not available: the long-run "
                  "covariance of its readout is stated to be nonzero.")


def _shared_damping(name: str, grades, filter_a: Mono, filter_b: Mono) -> tuple[Mono | Undetermined, bool]:
    """The eps exponent: the damped quantities' scale, the smallest on every ray where they differ (`SHARED_DAMPING`),
    undetermined where their scales cross."""
    scales = {SDE_TRANSFORM_RESPONSE.exponent(first_contribution=grade.first * filter_a,
                                              second_contribution=grade.second * filter_b)[0] for grade in grades}
    if len(scales) == 1:
        return next(iter(scales)), False
    smallest = [scale for scale in scales if all(scale.le(other) for other in scales)]
    if not smallest:
        return Undetermined(f"transform {name}: its one eps is added to quantities whose scales cross "
                            f"({', '.join(map(str, scales))})"), False
    return smallest[0], True


def _trained_scale(displacement: Mono, zero_init: bool | None) -> Mono | Undetermined:
    """The weight's scale along batch and duration: the larger of its init's (none along them; absent at a zero
    init) and the displacement."""
    if zero_init or displacement == Mono():
        return displacement
    if zero_init is None:
        return Undetermined(f"decay: the displacement {displacement} moves, and whether the parameter starts at zero "
                            "(its trained scale) is not given")
    for larger, smaller in ((Mono(), displacement), (displacement, Mono())):
        if smaller.le(larger):
            return larger
    return Undetermined(f"decay: the displacement {displacement} and the init's scale cross")


def _rule_data(transform: Transform | TransformRuleData) -> TransformRuleData:
    if isinstance(transform, TransformRuleData):
        return transform
    return transform_rule_data(transform)


def clock_bound_record(betas: tuple[float, float], eps: float) -> Decided:
    """`schedule`'s decision of `MOVING_BETA_STEP_BOUND` at base ``betas`` and ``eps`` (`adam_clock_bound`), which
    `torch_bridge.param_groups` requires its rendered base betas and eps to match."""
    return Decided(MOVING_BETA_STEP_BOUND.name, Decision.DERIVED,
                   f"{ADAM_CLOCK_BOUND.name}: Adam's step on one clock from base betas {betas[0]} < {betas[1]} and "
                   f"eps {eps} > 0")


def base_betas_record(betas: tuple[float, float]) -> Decided:
    """A schedule derived at base ``betas`` (`parameter_schedules`), which `torch_bridge.param_groups` requires its
    base betas to equal as numbers (0 and 0.0 alike)."""
    first, second = (float(beta) for beta in betas)      # boundary: float — equal numbers print alike
    return Decided(BASE_BETAS_READ.name, Decision.DERIVED, f"derived at base betas {first}, {second}")


def horizon_bound_record(betas: tuple[float, float], eps: float) -> Decided:
    """`schedule`'s decision of `MOVING_BETA_STEP_BOUND` on the run's step clock (`adam_horizon_bound`), under
    `RUN_WITHIN_STEPS`; `torch_bridge.param_groups` requires its base betas and eps to match and its rendered betas
    to stay in [1/2, 1)."""
    return Decided(MOVING_BETA_STEP_BOUND.name, Decision.DERIVED,
                   f"{ADAM_HORIZON_BOUND.name}: Adam's step through the run's D/B steps, both betas on the step "
                   f"clock from base betas {betas[0]}, {betas[1]} in [1/2, 1) and eps {eps} > 0: |step| <= "
                   "(1 + c1) e^(c2), c_i = (1 - beta_i) x steps, the same at every size whose rendered betas stay "
                   ">= 1/2 but possibly astronomical (at b2 <= b1^2 the worst case itself grows like "
                   "e^((c2 - 2 c1)/2)), under `run within its declared steps`")


def schedule(transform: Transform | TransformRuleData, scale: TrainingScale, *,
             betas: tuple[float, float] | None = None, eps: float | None = None, exposure: Exposure = Exposure(),
             parameter_scale: Mono | None = None, zero_init: bool | None = None) -> ScheduleExponents:
    """Derive one schedule from declared response and memory data.

    At the weak force (A = sigma D^-1/2 with the per-step noise dominant) every class follows one joint drift-diffusion
    law read off the readout's executed filter (`_readout_response`, `_squared_weight_ratio`); a readout of a filter
    faster than the run derives only under its certificate. Elsewhere on the iso-horizon family (A ~ sigma B^-1/2
    (B/D)^1/2) the per-class rules stand: with the mean dominant, slow and hybrid memory keep the drift-only lr = h - u
    (pro answer p15 (4.7)), and so does fixed memory wherever its filtered first moment is mean-dominated
    (`_filtered_side`, `FIXED_MEAN_DRIFT`; at the weak force too, for a readout nonlinear in it). The displacement
    Delta scales every lr by Delta (drift and diffusion both matched in units of Delta, claim sde_horizon_response).
    A joint drift-diffusion match keeps its batch power and takes its tokens power from ``scale.duration_exponent``
    (`asserted_duration_exponent`); unasserted, its lr, decay, step RMS and step diffusion are undetermined. Off the
    family (a fixed force; A below sigma D^-1/2, where the drift vanishes and no class has a nondegenerate joint
    limit, p16 (A)) every class is refused (`NO_ISO_HORIZON_FAMILY`, `NO_JOINT_DRIFT_DIFFUSION_SCALING`).

    ``betas``, ``eps``: the param group's base values (its eps is the base times a positive factor, so its sign).
    ``zero_init``: whether the parameter starts at zero (None: not given), which decay reads where Delta moves
    (`_trained_scale`). Clock bounds retain a separate numerical premise at the rendered coefficients and state dtype.
    A failed offset certificate is reported in ``offset_certificate_status`` but does not discard
    otherwise determined exponents.
    """
    if not isinstance(exposure, Exposure):
        raise ValueError("exposure must be an Exposure")
    data = _rule_data(transform)
    name = data.transform.name         # reasons name it: a repr's fields would churn them
    memory = data.memory_class
    default_clocks = MemoryClocks.default(memory)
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
    orders = clocks.orders
    if memory is MemoryClass.HYBRID and not data.keeps_second_moment:
        raise ValueError(f"keeps_second_moment: transform {name} has no running second moment")
    if scale.displacement.axes - {"batch", "tokens"}:
        raise ValueError(f"displacement {scale.displacement} may scale only with batch and tokens (`_trained_scale`)")
    batch = B + exposure.scale
    tokens = D + exposure.scale
    horizon = batch - tokens
    # each clock, the stated mean gradient and displacement, is read at this parameter's effective batch and duration
    beta1, beta2 = (clock + exposure.scale * (clock.get("batch") + clock.get("tokens"))
                    for clock in (clocks.first, clocks.second))
    scale = replace(scale, **{name: value + exposure.scale * (value.get("batch") + value.get("tokens"))
                              for name, value in (("mean_gradient", scale.mean_gradient),
                                                  ("displacement", scale.displacement))})
    steps = SDE_STEPS.exponent(tokens=tokens, batch=batch)[0]
    step_noise = SDE_MOMENT_CANDIDATE.exponent(source=scale.token_noise, axis=batch)[0]
    require_first = memory is not MemoryClass.FIXED       # a fixed clock reads its filtered first moment's side
    a, b, dominance, moment_error = scale.moments(batch=batch, tokens=tokens, require_first=require_first)
    # off the family no derived response holds (the docstring), so that is the reason over any dominance or joint-scaling
    # one; a declared response is the user's own, and the user's explicit undetermined statements below win
    off_family = not declared_response and not _has_joint_scaling(scale.mean_gradient, step_noise * 2, horizon)
    if moment_error and off_family:
        moment_error = NO_ISO_HORIZON_FAMILY
    decided: list[Decided] = []
    assumptions = [ISO_HORIZON, dominance,
                   Stated("optimizer memory class",
                          f"The transform declares {memory.value} memory; its clocks' gap orders in D/B are first "
                          f"{orders[0].value}, second {orders[1].value} (pro answer p15 §4.1, unverified).")]
    if scale.regime_change:
        assumptions.append(FORGETTING_CONDITION)
    if scale.displacement != Mono():
        assumptions.append(DISPLACEMENT_READING)
    second_moves = beta2 != Mono()
    if beta1 != Mono() or second_moves:
        assumptions.append(BETA_CLOCK_KEPT)
    # eps > 0 excludes executed 0/0; representability at rendered coefficients remains a numerical premise.
    damped = eps is not None and eps > 0
    equal_betas = beta1 == beta2 and betas is not None and betas[0] == betas[1]
    if data.second_moment_sized and second_moves:
        # equal betas: S_t = 1 (adam_direction_bound (c)); adam_clock_bound (e): one clock keeps
        # kappa = (1 - b2)/(1 - b1) < 1 of base betas 0 <= b1 < b2 < 1 (BETA_CLOCK_KEPT), and
        # `torch_bridge.param_groups` renders only betas in [0, 1): 0 < h <= 1, kappa h < 1
        one_slow_clock = beta1 == beta2 and betas is not None and 0 <= betas[0] < betas[1] < 1
        adam_step = damped and data.transform.step_form is StepForm.ADAM
        proved = one_slow_clock and adam_step
        # adam_horizon_bound: both complements are c_i B/D (the step clock, whatever the exposure), so every step
        # of the run has t h <= 1; c_i h <= 1/2 is betas >= 1/2, at the base here and as rendered in `param_groups`
        run_clock = (adam_step and not proved and not equal_betas and beta1 == beta2 == horizon
                     and betas is not None and all(0.5 <= b < 1 for b in betas))
        if proved and not equal_betas:     # decided at this use, under its guard
            decided.append(clock_bound_record(betas, eps))
        elif run_clock:
            decided.append(horizon_bound_record(betas, eps))
            assumptions.append(RUN_WITHIN_STEPS)
        elif not (equal_betas and damped):
            assumptions.append(MOVING_BETA_STEP_BOUND)
        if proved or run_clock or (equal_betas and damped):
            assumptions.append(REPRESENTABLE_SECOND_MOMENT)
    eps_response = scale.epsilon_response or EpsilonResponse.CO_SCALED
    scope = data.response_scope
    stays_stated = None         # why a stated law leaves this response with claims stated
    if scale.innovations is not None and scope is not None:
        stays_stated = _response_stays_stated(scale, scope, betas, eps_response, declared_response=declared_response,
                                              fixed=memory is MemoryClass.FIXED)
    if eps_response is EpsilonResponse.UNDETERMINED:
        moment_error = "J/sqrt(Gamma) response ratio is not fixed"
    # a clock outlasting the run averages the run's steps (`_averaging`); only an uncorrected running second moment
    # (whichever beta it runs on) is then set by its zero init, V ~ (D/B)^(1-a) E g^2, which b does not read
    # (zero-init V mis-sizes eps wherever V is in the damping, renormalised step or not)
    uncorrected = data.uncorrected_damped_moment
    if uncorrected and GapOrder.BEYOND in orders and not moment_error:
        moment_error = (f"transform {name}: its uncorrected running second moment under a clock outlasting the run "
                        "(gap order above 1 in D/B) is set by its zero init (pro answer p15 Lemma 3, unverified)")
    # the weak force: the mean at the run-averaged noise's scale, the per-step noise dominant, where the joint
    # drift-diffusion law of the readout's filter sets the rule (pro answers p15 (4.6), p16 section 10)
    weak = (a == scale.mean_gradient == SDE_MOMENT_CANDIDATE.exponent(source=scale.token_noise, axis=tokens)[0]
            and b == step_noise and not declared_response)
    if custom_clocks and not declared_response and not weak and not moment_error:
        moment_error = (f"transform {name}: nonstandard memory clocks off the weak force require a declared "
                        "response and covariance")
    declared_filter = () if data.transform.executable else (DECLARED_MOMENTUM_FILTER,)
    if not moment_error and (clocks.first != Mono() or clocks.second != Mono()):   # `_memory_error` reads the filter
        assumptions += declared_filter
    moment_error = moment_error or _memory_error(data, clocks, betas)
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

    damping = data.damping
    output = data.output
    if eps_response is EpsilonResponse.FIXED_DOMINANT and damping is not None:
        output = output.without(damping)     # a fixed dominant eps replaces the quantities it is added to
    if not output.homogeneous:
        moment_error = moment_error or f"transform {name}: its step is {output.spread}"
    if moment_error:
        unknown = Undetermined(moment_error)
        return ScheduleExponents(steps=steps, lr=unknown, update=unknown, gain=unknown,
                                 eps=unknown if damping is not None else None, weight_decay=unknown,
                                 weight_decay_decoupled=unknown,
                                 weight_decay_gradient_coupled=(unknown if parameter_scale is not None else None),
                                 one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                                 step_diffusion=unknown, assumes=tuple(assumptions), decided=tuple(decided),
                                 response_source=("underived" if explicitly_undetermined
                                                  else "moment dominance"),
                                 corrector_status=scale.corrector_status,
                                 offset_certificate_status=offset_certificate_status, biased_drift=biased_drift, augmented_state=
                                 "integrated Ornstein-Uhlenbeck first moment" if memory is MemoryClass.SLOW else None)

    grade = output.grade
    # fixed memory reads its filtered first moment's side; a linear readout at a noise-dominated per-step side keeps
    # the joint law on either (its m and Gamma read the same expressions)
    first_mean = None
    reads_side = b != step_noise or grade.first != 1
    fixed_side = memory is MemoryClass.FIXED and not declared_response
    if fixed_side:
        first_mean, filtered_dominance, lift, side_error = _filtered_side(scale, data, betas, b, step_noise,
                                                                          reads_side)
        assumptions.append(filtered_dominance)
        if side_error:
            moment_error = moment_error or f"transform {name}: {side_error}"
        elif b != step_noise and first_mean is False:
            moment_error = moment_error or (
                f"transform {name}: the per-step mean dominates but its filtered first moment is noise-dominated (its "
                "taps cancel the mean): no limit is derived there")
    deterministic = bool(first_mean) and reads_side
    weak = weak and not deterministic
    lifted = (f": the per-step noise dominates, but its fixed filter multiplies A/sigma by {lift:.4g}, so its filtered "
              f"mean dominates (`{FILTERED_DOMINANCE}`)" if deterministic and b == step_noise else "")
    if deterministic and not off_family and scale.stationary_response in (StationaryResponse.CENTRED,
                                                                          StationaryResponse.SKEWED):
        moment_error = moment_error or (
            f"transform {name}: the stated {scale.stationary_response.value} stationary response is a "
            f"noise-dominated filtered state's linear response, and its filtered first moment is mean-dominated{lifted}")
    # the executed first moment carries its filter's gain (heavy ball's partial sum), which lr and decay must absorb
    damped = frozenset(grade for quantity in damping or () for grade in quantity.grades)
    first_damped = any(grade.first for grade in damped)
    gain, gain_error = _filter_gain(data, (beta1, beta2), betas) if grade.first or first_damped else (Mono(), None)
    if gain_error:
        moment_error = moment_error or f"executed first moment: {gain_error}"
        gain = Mono()
    v = negative_tap = None
    # v enters m and Gamma only through (p_a - 1) f and 2 p_a f - v with f = b + gamma + v/2: for p_a = 1 it cancels,
    # and with no first-grade damping eps does not read f either; a hybrid linear readout is not gated (`fast`), so
    # nothing reads its v (its first moment runs on the fixed clock: v = 0)
    if weak and memory is MemoryClass.HYBRID and grade.first == 1 and not first_damped:
        v = Mono()
    elif weak:
        assumptions += [item for item in declared_filter if item not in assumptions]
        v, negative_tap, v_error = _squared_weight_ratio(data, (beta1, beta2), betas)
        if not v_error and v != horizon:
            v_error = _run_clock_carrier(data, (beta1, beta2), betas)
        if v_error:
            moment_error = moment_error or f"readout filter: {v_error}"
    if v is not None:
        filter_a, filter_b = _filtered_state(b, gain, v), b
    elif memory is MemoryClass.FIXED:   # O(1) steps: the filtered first moment at its side's scale, else the per-step
        filter_a, filter_b = (scale.mean_gradient if first_mean else b) + gain, b
    else:
        filter_a, filter_b = a + gain, b
    u = SDE_TRANSFORM_RESPONSE.exponent(first_contribution=grade.first * filter_a,
                                        second_contribution=grade.second * filter_b)[0]
    shared = False      # eps is the smallest of its quantities' scales (`SHARED_DAMPING`)
    if damping is None:
        eps = None
    elif eps_response is EpsilonResponse.FIXED_DOMINANT:
        eps = Mono()
    else:
        eps, shared = _shared_damping(name, damped, filter_a, filter_b)

    # a readout of a filter faster than the run needs a response certificate: a nonlinear one in every class, a linear
    # one (Gamma its DC gain) outside the hybrid limit, which states its joint limit
    linear = grade.first == 1
    fast = v is not None and v != horizon and (not linear or memory is not MemoryClass.HYBRID)
    fixed_response = memory is MemoryClass.FIXED and not deterministic
    gated = not declared_response and (fixed_response or fast)
    # a fixed, fast or declared response's integrated covariance carries the step noise
    joint = fixed_response or declared_response or fast
    if deterministic:
        assumptions.append(FIXED_MEAN_DRIFT)
    elif memory is MemoryClass.FIXED or declared_response:
        assumptions.append(FIXED_MEMORY_RESPONSE if memory is MemoryClass.FIXED else DECLARED_RESPONSE)
    elif not fast:      # a fast readout rests on the fast-state limit and its certificate instead
        assumptions.append(SLOW_MEMORY_RESPONSE if memory is MemoryClass.SLOW else HYBRID_LIMIT)
        if scope is not None and scale.innovations is not None and stays_stated is None:
            assumptions.append(_gaussian_response_assumption(
                data, scope, betas, f" The {memory.value}-memory limit stated above (the joint, moving-parameter "
                                    "limit of its filter state with the parameters) stays assumed (on paper under "
                                    "fourth moments, P47 1-2)."))
    if not joint:
        if off_family:      # every response's 2m - Gamma reduces to the gradient's 2A - 2 sigma_step
            moment_error = moment_error or NO_ISO_HORIZON_FAMILY
        response = (grade.second * b + step_noise if grade.first == 1 else
                    Undetermined(f"step diffusion: transform {name} is not linear in its filtered first moment"))
    m = gamma = None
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
    elif v is not None or fixed_response:
        m, gamma = _readout_response(scale.mean_gradient, b, gain, v or Mono(), grade)
    if gated:
        if v is not None:
            assumptions.append(FAST_STATE_DIFFUSION_LIMIT)
        if data.centred_response or scale.stationary_response is StationaryResponse.CENTRED:
            if not data.centred_response:
                assumptions.append(Stated(
                    "transform response degree",
                    f"The executed step's grade {grade} is read as its centred response degree {grade.gradient}: "
                    "assumed, homogeneity alone does not fix it (`CENTRED_RESPONSE_LAW`).",
                ))
            gaussian_response = (memory is MemoryClass.FIXED and scope is not None and scale.innovations is not None
                                 and stays_stated is None)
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
            if gaussian_response:
                assumptions.append(_gaussian_response_assumption(
                    data, scope, betas, " The moving-parameter limit (`FIXED_MEMORY_RESPONSE`) stays assumed: sign "
                                        "symmetry does not remove its corrector drift."))
            else:
                assumptions.extend((CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY))
        elif not linear and v is not None and (data.invariant_descent is not None or
                                               data.monotonicity is not None and data.monotonicity.monotone):
            fixed_filter = beta1 == beta2 == Mono()
            taps = ((f"at the executed base betas {betas}" if betas else "certified on (0, 1)^n for every base beta")
                    if fixed_filter else
                    "as exact leading parts on the declared clocks"
                    + (f", at base betas {betas} where a sign depends on them" if betas else ""))
            certificate, refusal = _readout_certificate(data, grade, v, negative_tap, scale, taps)
            assumptions.extend(certificate)
            response_source = "underived" if refusal else "transform_declared"
            moment_error = moment_error or refusal
        else:
            response_source = "underived"
            monotonicity = data.monotonicity
            if monotonicity is not None and not monotonicity.monotone:
                assumptions.append(monotonicity.why)        # why no monotone-map certificate can derive it
            clock = ("fixed-beta" if memory is MemoryClass.FIXED else "fixed-beta1" if beta1 == Mono()
                     else "fast-clock")
            missing = ""
            if not linear and v is not None:    # the certificate's branch, with nothing declared for it
                missing = (": its readout is not declared monotone, and " + (
                    "its step reads a running second moment of its own, so it is no function of its filtered state "
                    "alone" if data.keeps_second_moment else
                    "it declares no invariant descent (a function of its filtered state alone, equivariant under an "
                    "irreducible orthogonal group, positive along it)"))
            moment_error = moment_error or (f"transform {name} {clock} stationary response and integrated covariance "
                                            f"are underived{missing}")
        if memory is MemoryClass.FIXED and response_source != "underived":
            offset_assumption, offset_certificate_status = _fixed_offset_assumption(data, scale, betas, exposure)
            assumptions.append(offset_assumption)
    if joint:
        response = Mono() if gamma is None else gamma / 2
    drift_only = m is None      # a mean-dominated slow or hybrid scale: the drift alone sets the rule (p15 (4.7))
    if drift_only:
        m = u
    elif not moment_error and not _has_joint_scaling(m, gamma, horizon):
        moment_error = NO_ISO_HORIZON_FAMILY if off_family else NO_JOINT_DRIFT_DIFFUSION_SCALING
    if scale.duration_exponent is not None and (declared_response or drift_only):
        moment_error = moment_error or UNREAD_DURATION_EXPONENT + lifted
    if data.transform.weight_relative and not scale.displacement.le(Mono()) and not moment_error:
        moment_error = (f"transform {name}: its weight-relative step reads RMS(W) at the init's scale, but the "
                        f"displacement {scale.displacement} may outgrow it (`RELATIVE_WEIGHT_SCALE`)")
    joint_match = not (moment_error or declared_response or drift_only)
    unasserted = None
    if moment_error:
        unknown = Undetermined(moment_error)
        lr = decay = unknown
        eps = unknown if damping is not None else None
        decoupled = unknown
        coupled_l2 = unknown if parameter_scale is not None else None
    else:
        lr_inputs = dict(horizon=horizon, response=m, displacement=scale.displacement)
        shift = Mono()
        lr = SDE_HORIZON_RESPONSE.exponent(**lr_inputs, duration_shift=shift)[0]
        if joint_match:
            effective = lr + gain - scale.displacement
            if scale.duration_exponent is None:
                lr = unasserted = Undetermined(_unasserted_duration(effective, tokens))
            else:
                shift = tokens * (scale.duration_exponent - effective.get("tokens"))
                lr = SDE_HORIZON_RESPONSE.exponent(**lr_inputs, duration_shift=shift)[0]
        trained = _trained_scale(scale.displacement, zero_init)
        decoupled = trained if isinstance(trained, Undetermined) else SDE_DECAY_DISPLACEMENT.exponent(
            horizon=horizon, displacement=scale.displacement, trained=trained)[0]
        decay = decoupled if isinstance(decoupled, Undetermined) else unasserted or decoupled - lr
        coupled_l2 = None
        if parameter_scale is not None:
            if joint or memory is MemoryClass.FIXED:
                coupled_l2 = Undetermined("gradient-coupled L2: the force balance is stated for slow and hybrid "
                                          "memory, not for a fixed, fast-clock or declared response")
            elif unasserted:
                coupled_l2 = unasserted
            else:
                assumptions.append(COUPLED_L2_BALANCE)
                coupled_l2 = (trained if isinstance(trained, Undetermined)
                              else a - parameter_scale - trained - shift)     # its retention kept as lr moves
    if isinstance(lr, Undetermined):
        update = step_diffusion = lr
    else:
        if not grade.first:
            first, error = Mono(), None
        elif not fixed_side:
            first, error = _filter_rms(scale, beta1, step_noise, gain)
        elif first_mean is None:    # a linear readout's lr keeps the joint law there; its step RMS has no one side
            first, error = None, f"its fixed filter's side is not decided (`{FILTERED_DOMINANCE}`)"
        else:       # the side its fixed filter decided (`_filtered_side`)
            first, error = (scale.mean_gradient if first_mean else step_noise) + gain, None
        if error:
            update = Undetermined(f"step RMS: {error}")
        else:
            if grade.first:
                assumptions.append(FILTERED_RMS)
            update = SDE_STEP_RMS.exponent(lr=lr, first_contribution=grade.first * first,
                                           second_contribution=grade.second * b)[0]
        # the noise passes through the same filter gain lr absorbs; an integrated covariance already sums it
        lifetime = Mono() if joint else gain
        if isinstance(response, Undetermined):
            step_diffusion = response
        else:
            assumptions.append(STEP_DIFFUSION_RESPONSE)
            step_diffusion = SDE_STEP_DIFFUSION.exponent(lr=lr, response=response, gain=lifetime)[0]
    if (cap := data.transform.clip_premise) is not None and is_mono(lr):
        if (binds := clip_binds(data.transform, update - lr if is_mono(update) else update)) is not None:
            unknown = Undetermined(binds)
            lr = decay = decoupled = update = step_diffusion = unknown
            eps = unknown if eps is not None else None
            coupled_l2 = unknown if coupled_l2 is not None else None
        else:
            assumptions.append(cap)
    if damping is not None and not isinstance(eps, Undetermined):
        assumptions.append(eps_premise(data, dominant=eps_response is EpsilonResponse.FIXED_DOMINANT))
    if shared and not isinstance(eps, Undetermined):
        assumptions.append(SHARED_DAMPING)
    if joint_match and scale.duration_exponent is not None and is_mono(lr):
        assumptions.append(asserted_duration_exponent(scale.duration_exponent, effective.get("tokens")))
    if stays_stated and fixed_response:
        assumptions.append(Stated("Gaussian response not derived",
                                  f"The response claims under iid Gaussian innovations are not used: {stays_stated}."))
    return ScheduleExponents(steps=steps, lr=lr, update=update,
                             gain=lr if isinstance(lr, Undetermined) and not unasserted else gain,
                             eps=eps, weight_decay=decay,
                             weight_decay_decoupled=decoupled, weight_decay_gradient_coupled=coupled_l2,
                             one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                             step_diffusion=step_diffusion,
                             assumes=tuple(assumptions), decided=tuple(decided),
                             checked_ranges=scale.checked_ranges(batch=batch, tokens=tokens,
                                                                 require_first=require_first),
                             response_source=response_source, corrector_status=scale.corrector_status,
                             offset_certificate_status=offset_certificate_status, biased_drift=biased_drift,
                             augmented_state="integrated Ornstein-Uhlenbeck first moment"
                             if memory is MemoryClass.SLOW else None)
