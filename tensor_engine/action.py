"""The action of a first step on its own inputs, R = E_q ||U x_q||^2 / (E ||U||_F^2 E x^2) for the step U = T(G) on the
gradient G = k Sum_u delta_u x_u^T of K uses, read by `step_constants.ParamStep.incoherent`: one derivation, which every
transform instantiates through the map its first step declares (`calculus.Transform.step_map`).

Given the signals, Gaussian inputs of independent coordinates and use covariance S regress on the gradient: x_q =
G^T h_q + r_q with r_q independent of G, of covariance s_q^2 I (Gaussian conditioning), so for any map T

    E ||U x_q||^2 = E [s_q^2 ||U||_F^2] + E ||U G^T h_q||^2,                                                  (*)

exact at finite width (the realised Gram's fluctuation is inside it); the coordinates' independence is stated
(`INDEPENDENT_INPUT_COORDINATES`). Each map evaluates (*) in closed form:
  * entrywise, U = c f(G) (`StepMap.LINEAR`, `StepMap.SIGN`): rows separate, and given a row's signals its columns are
    independent, so the n^2 pairs of input coordinates are n diagonal terms and n (n - 1) coherent ones, each the square
    of E[f(G_ij) x_qj | delta] = E[f(g) g] gamma_q / w (Stein), gamma_q = Sum_u delta_u S_uq, w = Var G_ij:
    R = 1 + t_p (d_f + (n - 1) rho_f), rho_f = E[f(g) g]^2 / (w E f^2) and t_p the uses' share at the map's degree p
    (`use_kernels.UseSpectrum.share`). LINEAR (Wick): p = 1, rho_f = 1, d_f = kappa - 1 for entries of kurtosis kappa
    (exact for one use and for uncorrelated or identical uses; the Gaussian reading of non-Gaussian entries at other
    correlations). SIGN (the arcsine law): p = 0, rho_f = 2/pi, d_f = 0 (Sign(G)^2 = 1).
  * POLAR: U^T U projects on G's row space, of rank r, and h_q's part is the projection of x_q, so (*) is
    n - (n - r) E s_q^2 over r (unit mean square): s_q = 0 where the m signal draws span the inputs (m >= their rank),
    E s_q^2 = 1 - m / K for uncorrelated inputs.
  * a rank-one gradient (one use) of a step along G or Sign(G) (`Transform.one_use_direction`), exact for any input
    law: E ||x||^(2p + 2) / (E ||x||^2p E x^2) for degree p in G (n + kappa - 1 linear, n scale-free), and
    E ||x||_1^2 / (E nnz(x) E x^2) = (1 + (n - 1) (E|x|)^2 / E x^2) / P(x != 0) for Sign(G).
  * a lookup's one-hot input selects one column c(q): R = A E_q ||U e_c(q)||^2 / E ||U||_F^2 over its A active columns.
    Sign: 1 (unit entries in every active column); polar with m >= the columns: 1 (unit columns); linear: the
    count-weighted column energy over the mean one (`step_constants.Column.selected`), a population mean adding the
    same energy to every column.
Elsewhere (no declared map, a population mean, a probe's input spectrum, a polar step on correlated uses past its rank)
the step is read on the gradient's draw (`step_constants.drawn_action`, stated `DRAWN_STEP`), which refuses where the
draw keeps no per-use inputs. A lookup's draw has exchangeable active columns of one energy, so on it every map that
commutes with permuting the columns gives 1; the size bias of a column many uses select is what that draw misses."""
from __future__ import annotations

from .assumptions import FIRST_STEP_COHERENCE_RATIOS, INDEPENDENT_INPUT_COORDINATES
from .calculus import OneUseDirection, StepMap
from .errors import FirstStepRefused
from .step_constants import DRAWN_STEP, drawn_action, expected_f2, noise_f2, sign_mean
from .use_kernels import equicorrelated_spectrum


def action_ratio(law, transform, betas) -> float:  # boundary: float — numeric action ratio
    """R of ``transform``'s first step on ``law`` (see the module docstring); ``betas`` as `Transform.first_step`'s."""
    if law.nonzero() == 0:              # a zero step: R multiplies its zero size
        return 1.0
    step_map = transform.step_map(law)
    if law.x is None:
        return _lookup(law, transform, step_map)
    if law.mean or law.mean_sd:         # the dense closed forms are of the zero-mean ensemble
        return drawn_action(law, transform, betas)
    ratio = _rank_one(law, transform, step_map) if law.uses == 1 else None
    if ratio is None and law.x.spectrum is None:
        if step_map in (StepMap.LINEAR, StepMap.SIGN):
            ratio = _entrywise(law, step_map)
        elif step_map is StepMap.POLAR:
            ratio = _polar(law)
    if ratio is None:
        return drawn_action(law, transform, betas)
    _state(law, INDEPENDENT_INPUT_COORDINATES)
    return ratio


def _state(law, premise) -> None:
    if law.context is not None:
        law.context.state(premise)


def _degree(transform, step_map) -> int | None:
    """The step's degree in G: 1 linear, 0 gradient-free (None: neither)."""
    if step_map is StepMap.LINEAR:
        return 1
    return 0 if step_map is not None or transform.gradient_free_step else None


def _rank_one(law, transform, step_map) -> float | None:
    x, n = law.x, law.cols
    direction = transform.one_use_direction
    if direction is OneUseDirection.SIGN:
        zero = x.atom.mass if x.atom is not None and x.atom.zero else 0.0
        return (1.0 + (n - 1) * x.abs ** 2 / x.rms ** 2) / (1.0 - zero)
    degree = _degree(transform, step_map)
    if direction is not OneUseDirection.GRADIENT or degree is None:
        return None
    return n + x.kurt - 1.0 if degree == 1 else float(n)


def _entrywise(law, step_map) -> float:
    spectrum = (equicorrelated_spectrum(law.uses, law.corr) if law.coherence is None
                else law.coherence.spectrum.copied(law.copies))
    if step_map is StepMap.LINEAR:
        return 1.0 + (law.cols + law.x.kurt - 2.0) * spectrum.share(1)
    if law.coherence is not None and law.coherence.inputs.spread_within is not None:
        _state(law, FIRST_STEP_COHERENCE_RATIOS)      # E[gamma^2 / w] over a random S: its numerator's mean
    return 1.0 + (law.cols - 1) * sign_mean() ** 2 * spectrum.share(0)


def _polar(law) -> float | None:
    if law.coherence is not None:
        return None
    m, n, k = law.rows, law.cols, law.uses
    span = 1.0 if law.corr == 1 else k       # the inputs' rank over the uses
    r = min(m, n, span)
    if m >= span:
        residual = 0.0
    elif law.corr == 0:
        residual = 1.0 - m / k
    else:
        return None
    return (n - (n - r) * residual) / r


def _lookup(law, transform, step_map) -> float:
    if law.uses == 1 or step_map is StepMap.SIGN or step_map is StepMap.POLAR and law.rows >= law.cols:
        return 1.0
    if step_map is StepMap.LINEAR:
        if any(c.selected is None for c in law.columns):
            raise FirstStepRefused(f"action ratio of {transform.name} on a lookup: its columns' selection counts are "
                                   "not derived (`Column.selected`)")
        noise = noise_f2(law) / sum(c.count * c.energy for c in law.columns)    # per unit column energy
        mean = law.rows * (law.mean ** 2 + law.mean_sd ** 2)                     # per column
        selected = noise * sum(c.count * c.selected for c in law.columns) / law.uses + mean
        return law.active_cols() * selected / expected_f2(law)
    _state(law, DRAWN_STEP)
    return 1.0
