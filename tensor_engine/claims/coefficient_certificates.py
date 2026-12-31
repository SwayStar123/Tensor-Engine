"""Coefficient certificates: the limiting coefficient of each witness path's attained term is nonzero
(claim `coefficient_certificate`, area Coefficients; the nondegeneracy plan, D6 and section 3.5).

A derived exponent is attained only if the tensor its binding row bounds really reaches C N^0 with C != 0. For a
derivation, `nondegeneracy` gives each maximised variable's witness path (a preferred LP dual) and the onset step
(D1, D5). Here, for every parameter variable whose witness path is made of init rows, one own-update row and the
stability row, the coefficient C is built as an expression tree in the configuration's O(1) constants:

* sigma[p] (step 0): C = mean square of p's op output at init, from forward constant readings;
* mu[p] (the onset step, which must be 1): C = mean square of the change of p's op output over step 1 caused by p's
  own update (on the gradient's own input: one sample, one loss position), from the forward reading of p's input,
  the backward reading of its output gradient and the optimizer's first step.

Per-op constant readings (each the limit coefficient c of a mean square c N^e, exact or a lower bound, with the law
of a coordinate where it is known, and the claims and assumptions it rests on):

* one-hot input over d entries: ms = 1/d, E|x| = 1/d (exact);
* linear, random init (not a coherent output, `Assumptions.init_coherent`: no reading there): ms(Wx) = s^2 N^(2 sigma) fan_in ms(x) (`linear_init_forward`), with the executed init std s =
  std[p] x base gain (1/sqrt(base fan-in) for dense inputs, 1 for one-hot ones; `torch_ops.weight_std`); coordinates
  Gaussian (exact for a fixed input, in the width limit otherwise: assumption `gp_limit`), E|y| = sqrt(2 ms / pi);
* zero-init bias: the identity at init; relu of a Gaussian: ms / 2, E|y| = sqrt(ms / pi) (`act_relu_forward`);
  tanh / silu / sigmoid / gelu of an exact Theta(1) Gaussian of variance v: ms = E phi(sqrt(v) Z)^2, a Gaussian-moment
  atom with rational brackets (`act_gaussian_brackets`; Lean `ActLower.bracketOk`), E|y| >= ms for tanh / sigmoid
  (|phi| <= 1: `act_bounded_forward`, `act_sigmoid_forward`); silu / gelu of any centred Gaussian
  (also a lower-bound reading, any scale): v/4 <= ms <= v/2 (`act_silu_lower`, `act_gelu_lower`), and
  E|y| = E|z|/2 = sqrt(v / (2 pi)) (`act_abs_mean`), both monotone in v;
* rms norm over a growing dim: ms = g^2 c / (c + eps_norm) (`rms_norm_output`), a lower bound when c is
  (`rms_norm_output_lower`: x / (x + eps) increases);
* stream / residual at init: at least the stream's first term (orthogonal branches, `residual_forward`): a lower bound;
  and at most the start plus the depth sum of the branches (E out^2 = start + a^2 sum_l E b_l^2 over L = blocks N^depth blocks,
  a the derived factor): every depth-decaying term is retained at its supremum over N >= 1 (`_stream_upper_bounds`).
  `prenorm_init_depth` proves the analogous infinite-width pre-norm recursion is uniform for alpha >= 1/2; this general
  graph reading remains the stated branch-orthogonality model. `prenorm_transformer_trained_alpha_one` in TrainedStack
  bounds an executed fixed-head trained transformer, but does not prove these init moments or backward non-cancellation;
* norm over a FIXED number d of coordinates (qk-norm over head_dim): E[ms / (ms + eps)] >= (1 - delta)(1 - sqrt(2 d t / (pi v))),
  t = eps (1 - delta) / delta (`fixed_norm_output_lower`, proved in Lean), a lower bound only (no law, no E|.|);
* attend: ms >= ms(v) / K over K keys (`attend_noise_lower` with `softmax_spread_lower`; assumption
  `value_independence`: values at different keys uncorrelated at init);
* loss gradient p - onehot over V classes: at vanishing logits (logit scale -> 0, assumption `vanishing_logits`: p ->
  uniform) ms = (V - 1) / V^2, E|.| = 2 (V - 1) / V^2 (`cross_entropy_uniform_gradient`); at Theta(1) logits
  (assumption `exchangeable_logits`) the same E|.| and ms in [(V - 1) / V^2, 2 (V - 1) / V^2], averaged over the
  classes, with E|delta|_2 >= sqrt((V - 1) / V) for the Gaussian mixture W^T delta
  (`cross_entropy_exchangeable_gradient`);
  the Adam pairing then averages its per-sample bound over delta (jointly convex in E|.| and ms: Jensen);
* linear backward W^T delta: Gaussian, ms = s^2 N^(2 sigma) fan_out ms(delta) (`linear_backward_random`, assumption
  `gradient_independence`), and records the fresh weight which conditionally centres it. This provenance is preserved
  by backward maps linear in the gradient (activation/norm/reshape/residual); a sum is conditionally centred relative
  to the other parts only when every non-anchor part has a recorded fresh weight absent from every other part, and then
  mean squares add and E|.| keeps the anchor's (`fresh_weight_conditioning`, several parts
  `fresh_weight_conditioning_sum`, `centred_sum_noncancel`; the weight's independence from the rest is
  `gradient_independence`);
  relu backward: mask of a symmetric pre-activation, ms / 2, E|.| = sqrt(ms / pi);
  RMS norm backward over a growing dim: the Gaussian u / r, ms = ms(u) / (ms(x) + eps) between the input's bounds
  (`_norm_backward`: `rms_norm_backward`, the radial term is O(n^-1/2)); residual backward: the stream gets g, the branch
  factor g; the gradient of a tensor read by several ops is the sum of the paths. A path dominated only in depth is kept
  via uniform reverse-triangle bounds and an explicit first valid depth L0 (`_combine_uses`); width-dominated paths still
  vanish in the unchanged width limit (with nothing dominating, or an unread path, no reading);
  attend backward to its values (one query row, the loss position, K visible keys): dv_j = p_j u, u the attend
  output's gradient (`attention_value_weight_gradient`), read as u marked with the op's `Primitive.averaging`;
  only a bias, a reshape or the weight update of the linear producing the values read it (the gradient at one key
  needs the law of p); the probabilities' backward (to W_q / W_k) is not read;
  tanh / sigmoid / silu / gelu backward: ms(g) E phi'(z)^2 (`act_backward_lower` / `act_gelu_backward_lower` (1), a
  Gaussian-moment atom; for silu / gelu of any centred Gaussian the v-free brackets [1/8, 9/4], [1/4, 13/16]),
  E|.| >= E|g| E phi'^2 / sup|phi'| (sup 1, 1/4, 5/4, 5/4: `activation_derivative_sups`, proved).

First-step update coefficients (G = k delta x^T, rank one; lr eta = eta0 N^lr, multiplier k). A linear producing an
attend's values has G = k u x_bar_h^T on the rows of probability row h, x_bar_h = sum_j p_hj x_j
(`attention_value_weight_gradient`); every bound below holds with x read as x_bar (`_averaged_input`: ms(x_bar) in
[ms(x) / K, ms_hi(x)] for any probabilities when the inputs at different visible keys have normalised inner products
with a nonnegative limit, uniformly over h; `attention_average_energy`). The change tested is the attend output's at
fixed probabilities, k dW x_bar_h; by the same claim's Jensen half it is at most the largest change of the linear's
output over the visible keys, so that output reaches Theta(1) at some visible key. Muon only with one probability row
(else G has rank up to the heads):

* SGD (`sgd_pairing`, `first_step_descent`): the change k dW x = -eta k^2 delta |x|^2, so C = eta^2 k^4 ms(delta)
  (fan_in ms(x))^2 (exact). Bias: eta^2 k^4 ms(delta). Norm gain: the change -eta k^2 delta_i x_hat_i^2, so
  C >= eta^2 k^4 ms(delta) ms(x_hat)^2 (`gain_sgd_step`: Jensen on x_hat^2, under `norm_gain_independence`).
* Adam step 1 (`adam_first_step_pairing`, `first_step_descent` with Cauchy-Schwarz: |change| >= eta <G, U> / |delta|):
  C >= eta^2 fan_in^2 (s^2 / (s + nz eps))^2 / B_delta (`_pairing`), s = k A_delta A_x, A = mean |.|, B = mean square,
  nz >= the fraction of nonzero gradient entries (1/2 behind a relu, 1/d for a one-hot input, else 1); a lower bound,
  positive wherever s is, uncertified where eps dominates s. Bias: fan_in = A_x = 1; norm gain: A_x = E|x_hat|.
* Muon step 1 on a rank-one G (`newton_schulz_spectral`, `newton_schulz_band`): the update is s u v^T with s in
  [0.68, 1.21] (the box of constant `ns_gain`) if the normalised singular value is >= 1/500, so C = k^2 eta^2 s^2
  fan_in ms(x) / fan_out (exact given s), with the side condition (499/500) ||G||_F - (1/500) eps > 0. Vectors
  (biases) run Adam.

Readout init constants (a parameter whose init exponent binds through a local row: the shared change of its input,
rotated into its output by the random init weight; `_readout_coefficient`): the step-1 change of the readout's input
that the update of an elementwise source (a bias, a norm gain) produces, read through the init weight W. By Gaussian
regression E[W_ij G_j] = (s^2 delta_i / E u^2) E[u G] (u = W^T delta), so ms(W G) >= n^2 s^4 ms(delta) (E[u G] / E u^2)^2
(Jensen; equality when the incoherent part vanishes). E[u G] by the source's step and the activation F between:
identity (SGD, Adam: sqrt and pi only: the norm gain of a transformer), relu (SGD: the orthant probability 1/4 +
arctan(sqrt(v) / tau) / (2 pi), the arctan atom; Adam: the Gaussian tail 1 - Phi(L / sqrt(v)), the Phi atom) and the
increasing tanh / sigmoid under Adam (first order, the Gaussian-moment atom of F'^2), SiLU / exact GELU under SGD
(the activation-specific smooth-readout bracket claim, uniform at every step size), and the remaining smooth cases as
first order minus a Taylor remainder, positive for a small base lr (the certificate's box says how small). The
`ShiftExp` claims prove these expectation bounds; the certificate checks their instantiated arithmetic.

Configuration: one sample and one loss position (assumption `one_sample_one_position`: the gradient of a weight is
rank one; with T = 1 the engine's mean loss is the summed one, so eps = base_eps), the
executed defaults for multipliers (1), norm gains (ones) and init (base gains), and boxes for the
constants the theory leaves free (`BOXES`: every base lr in [1e-4, 10], optimizer eps in [0, 1e-8] (the executed
default is 1e-12, torch's Adam default 1e-8), base sizes up to 2^16, relative init stds and gains in [1/2, 2], ...); a certificate holds for
every configuration in its box. A gradient that is a sum over several uses of a tensor (a residual stream, a norm
read by q, k and v) has a reading only if one path dominates the others in the limit (`_combine_uses`): the terms'
correlation is not known (for the matrices of a transformer block it would also be a sum over positions, the P_eff
assumption).

Expressions are evaluated in exact rational interval arithmetic over the configuration box (the same algorithm as
Lean's `Coefficients.check`, mirrored by `verify`); a coefficient is certified iff its interval excludes 0, else it is
reported "undetermined". Products are kept in a normal form (powers of constants), so e.g. d * (1 / d) cancels; never for a constant whose box
contains 0 (eps), where x * x^-1 = 1 fails at x = 0. A sum's shared positive factors are pulled out, so they cancel too.

What is not certified, and why, is reported per target (`format_report`): witness paths through local / propagated / grown
/ stream rows, assumption rows (residual multipliers: depth coherence), requirement rows, onset steps >= 2 (the TP
training limit), ops without a closed-form constant (attention backward through the probabilities, a fixed-dim norm's
backward, Theta(1) logits), and Adam steps whose eps is not dominated or matched by the gradient.

This module is general: it certifies whatever derivation it is given (`certify_derivation`) and renders it
(`render_lean_file`). Which derivations are certified (the reference models of tests/) and the CLI that writes
formal/TensorEngine/Proofs/Coefficients/<Name>.lean live in tools/coefficient_certificates.py:

    python -m tensor_engine.claims.coefficient_certificates [--write] [--report]

prints (or writes) the file of every certified derivation; --report prints the per-target report (the `__main__`
entry below just calls the tool).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..exponents import Mono
from ..objectives import law as objective_law
from ..objectives import seed as objective_seed
from ..graph import ONE_HOT, POSITION_INDEX
from ..activations import ACTIVATIONS
from . import act_lower
from .coefficients import ACTIVATION_DERIVATIVE_SUPS
from .core import Claim, lean_q
from .updates import NEWTON_SCHULZ_BAND

if TYPE_CHECKING:
    from ..graph import Graph, Op
    from ..primitives.base import Averaging

CERT_DIR = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Proofs" / "Coefficients"
SQRT_DIGITS = 8                     # significant digits of the sqrt atoms' rational enclosures (relative resolution)
SIGNIFICANT = 6                     # claimed enclosures: the computed interval rounded outward to this many digits
PI_INTERVAL = (Fraction(3141592, 10 ** 6), Fraction(3141593, 10 ** 6))
CDF_TERMS = 30                      # series term pairs of the Phi atoms (`ActLower.cdfOk`: tight to ~1e-12 for |q| <= 4)
FIXED_NORM_DELTA = Fraction(1, 10)  # `fixed_norm_output_lower`: ms/(ms+eps) >= 1 - delta once ms > t = eps (1 - delta) / delta
FIXED_NORM_T = (1 - FIXED_NORM_DELTA) / FIXED_NORM_DELTA
ARCTAN_BOUND = Fraction(15708, 10 ** 4)    # |arctan| <= pi/2 < 1.5708 (Lean's `atomOk .arctan`)
NS_DELTA = NEWTON_SCHULZ_BAND.value("delta")   # the claim's constants
NS_BAND = (NEWTON_SCHULZ_BAND.value("lo"), NEWTON_SCHULZ_BAND.value("hi"))
SELECTING_ENCODINGS = (ONE_HOT, POSITION_INDEX)   # input encodings that select one weight column
# sup |phi'| of the activations with Gaussian derivative brackets, from the proved claim `activation_derivative_sups`
# (upper bounds: tanh 1 and sigmoid 1/4 are attained, silu' peaks at 1.0998 and gelu' at 1.129)
SUP_DERIVATIVE = {fn: ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup1")
                  for fn in ("tanh", "sigmoid", "silu", "gelu")}
SUP_PROVED = {fn: ACTIVATION_DERIVATIVE_SUPS.name for fn in SUP_DERIVATIVE}   # the claim proving each sup
# activations whose Gaussian moments are bracketed at EVERY variance v (z ~ N(0, v), symmetric): E phi(z)^2 in
# [lo v, hi v] (act_silu_lower, act_gelu_lower), so a lower / upper bound on the pre-activation's variance gives one
# on the output's; E|phi(z)| = E|z| / 2 exactly (act_abs_mean); E phi'(z)^2 in [lo', hi'] (act_backward_lower /
# act_gelu_backward_lower, the v-free brackets siluD / geluD of act_gaussian_brackets)
LINEAR_FORWARD = {"silu": ("act_silu_lower", act_lower.ACT_SILU_LOWER.value("lower_coef"),
                           act_lower.ACT_SILU_LOWER.value("upper_coef")),
                  "gelu": ("act_gelu_lower", act_lower.ACT_GELU_LOWER.value("lower_coef"),
                           act_lower.ACT_GELU_LOWER.value("upper_coef"))}
# sup |phi''| (the Lipschitz constant S2 of phi', `activation_derivative_sups`): the monotone smooth activations
# (tanh'' peaks at 0.770, sigma'' at 0.096) and, for which only the Taylor derivation below applies, the non-monotone
# ones (silu'' peaks at 1/2, gelu'' at 0.798)
SUP_SECOND = {fn: ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup2") for fn in ("tanh", "sigmoid")}
TAYLOR_SECOND = {fn: ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup2") for fn in ("silu", "gelu")}
FLAT_DERIVATIVE = {"silu": ("act_backward_lower", *act_lower.gaussian_bracket("silu_d", 0)),
                   "gelu": ("act_gelu_backward_lower", *act_lower.gaussian_bracket("gelu_d", 0))}

Expr = tuple   # ("lit", q) | ("theta", name) | ("add", a, b) | ("mul", a, b) | ("neg", a) | ("inv", a) | ("pi",)
#                | ("pow", a, k) | ("sqrt", a, out) | ("gauss", moment, a, out) | ("cdf", m, a, out) | ("arctan", a, out):
#                pow (k a natural number) is for the claims' own constants: `render_lean`, `value` and `claim_enclosure`;
#                `interval`, `annotate` and `_lean_expr` reject it, `_structural_interval` gives it no range;
#                out = (lo, hi), or None before `annotate`; a gauss atom is a Gaussian activation moment of the
#                variance a (claims.act_lower: E phi(z)^2 / E phi'(z)^2), cdf the standard normal CDF Phi(a) (m series
#                term pairs, `act_lower.cdf_ok`), arctan the arctangent (`atom_ok_arctan`)

# =============================================================================================================
# Expressions (products in a normal form: a rational times powers of constants and opaque factors)
# =============================================================================================================


def lit(q) -> Expr:
    return ("lit", Fraction(q))


def theta(name: str) -> Expr:
    return ("theta", name)


PI: Expr = ("pi",)
ONE_E = lit(1)


def _may_vanish(e: Expr) -> bool:
    """A constant whose box contains 0 (e.g. eps): x * x^-1 = 1 fails at x = 0 (Lean's 0^-1 = 0), so its positive
    and negative powers are kept apart, never cancelled."""
    box = BOXES.get(kind_of(e[1])) if e[0] == "theta" else None
    return box is not None and box[0] <= 0


def _positive(e: Expr) -> bool:
    """e is strictly positive at every point of its default box, by structure and a structural interval evaluation that
    needs no atom enclosures. The Gaussian-moment atoms E phi(z)^2 / E phi'(z)^2 are positive at a positive variance (phi,
    phi' are not almost everywhere zero), Phi is positive, arctan of a positive argument is. False where it cannot tell
    (a difference whose range is not known, an expression whose box contains 0)."""
    kind = e[0]
    if kind == "gauss":
        return _positive(e[2])
    if kind == "cdf":
        return True
    if kind in ("arctan", "sqrt", "inv"):
        return _positive(e[1])
    if kind == "mul":
        return _positive(e[1]) and _positive(e[2])
    if kind == "add" and ((_positive(e[1]) and _nonnegative(e[2])) or (_nonnegative(e[1]) and _positive(e[2]))):
        return True
    iv = _structural_interval(e)
    return iv is not None and iv[0] > 0


def _nonnegative(e: Expr) -> bool:
    """e is nonnegative over its default box (a constant whose box starts at 0, e.g. eps, or a positive expression)."""
    box = BOXES.get(kind_of(e[1])) if e[0] == "theta" else None
    return (box is not None and box[0] >= 0) or _positive(e)


def _structural_interval(e: Expr):
    """A (float-free, exact) interval of e over the default boxes, or None where e has an atom without a known range."""
    kind = e[0]
    if kind == "lit":
        return e[1], e[1]
    if kind == "theta":
        return BOXES.get(kind_of(e[1]))
    if kind == "pi":
        return PI_INTERVAL
    if kind in ("add", "mul"):
        a, b = _structural_interval(e[1]), _structural_interval(e[2])
        if a is None or b is None:
            return None
        return (a[0] + b[0], a[1] + b[1]) if kind == "add" else _imul(a, b)
    if kind not in ("neg", "inv", "sqrt"):
        return None
    a = _structural_interval(e[1])
    if a is None:
        return None
    if kind == "neg":
        return -a[1], -a[0]
    if kind == "inv":
        return (1 / a[1], 1 / a[0]) if _excludes_zero(a) else None
    return (_sqrt_lo(a[0]), _sqrt_hi(a[1])) if a[0] >= 0 else None


def _is_root(e: Expr) -> bool:
    """sqrt (before annotation) of an expression that is positive over its box: kept as that expression's power 1/2, so
    that sqrt(x) sqrt(x) = x and sqrt(x y) = sqrt(x) sqrt(y) (x, y > 0) cancel against the other factors of a product
    (interval arithmetic would not see through an opaque sqrt: the dependency problem)."""
    return (e[0] == "sqrt" and e[2] is None and not _contains_root(e[1]) and not _may_vanish(e[1])
            and _positive(e[1]))


def _contains_root(e: Expr) -> bool:
    """Whether ``e`` contains a square-root atom, whose half power the normal form cannot represent."""
    return e[0] == "sqrt" or any(_contains_root(x) for x in e[1:] if isinstance(x, tuple))


def _factors(e: Expr, power: Fraction, coef: list, powers: dict) -> None:
    kind = e[0]
    if kind == "lit" and power.denominator == 1:
        coef[0] *= e[1] ** int(power)
    elif kind == "lit" and power.denominator == 2 and e[1] > 0 and _rational_root(e[1]) is not None:
        coef[0] *= _rational_root(e[1]) ** int(2 * power)          # a half power of a perfect square: exact
    elif kind == "mul":
        _factors(e[1], power, coef, powers)
        _factors(e[2], power, coef, powers)
    elif kind == "inv" and _may_vanish(e[1]):
        powers[e] = powers.get(e, Fraction(0)) + power          # (x^-1)^p, kept apart from x^p
    elif kind == "inv" and (e[1][0] in ("lit", "mul", "inv", "theta") or _is_root(e[1]) or _positive(e[1])):
        _factors(e[1], -power, coef, powers)
    elif _is_root(e):
        _factors(e[1], power / 2, coef, powers)
    else:
        powers[e] = powers.get(e, Fraction(0)) + power


def _rational_root(q: Fraction) -> Fraction | None:
    n, d = math.isqrt(q.numerator), math.isqrt(q.denominator)
    return Fraction(n, d) if n * n == q.numerator and d * d == q.denominator else None


def _power(e: Expr, p: Fraction) -> Expr:
    """e^p for p a nonzero multiple of 1/2 (half powers only of constants): |p| = a + h with h in {0, 1/2},
    rendered as e^a sqrt(e)^(2h), inverted for p < 0 (one inverse, so its interval stays tight)."""
    assert p.denominator in (1, 2), p
    a, h = divmod(abs(p), 1)
    parts = [e] * int(a) + ([("sqrt", e, None)] if h else [])
    out = parts[0]
    for x in parts[1:]:
        out = ("mul", out, x)
    return out if p > 0 else ("inv", out)


def mul(*xs: Expr) -> Expr:
    coef, powers = [Fraction(1)], {}
    for x in xs:
        _factors(x, Fraction(1), coef, powers)
    if coef[0] == 0:
        return lit(0)
    parts = [_power(e, p) for e, p in sorted(powers.items(), key=lambda kv: repr(kv[0])) if p != 0]
    if coef[0] != 1 or not parts:
        parts.insert(0, lit(coef[0]))
    out = parts[0]
    for p in parts[1:]:
        out = ("mul", out, p)
    return out


def inv(a: Expr) -> Expr:
    return mul(("inv", a)) if a[0] in ("lit", "mul", "inv", "theta") or _is_root(a) or _positive(a) else ("inv", a)


def _split(e: Expr) -> tuple[Fraction, dict]:
    """e as a rational coefficient times the powers of its other factors."""
    coef, powers = [Fraction(1)], {}
    _factors(e, Fraction(1), coef, powers)
    return coef[0], powers


def add(a: Expr, b: Expr) -> Expr:
    """a + b with the positive factors both share pulled out (c (a / c + b / c)), so that they cancel against the other
    factors of a product and are not taken at opposite box ends across a difference (subdistributivity: never wider)."""
    if a == lit(0):
        return b
    if b == lit(0):
        return a
    (_, pa), (_, pb) = _split(a), _split(b)
    shared = [_power(f, min(pa[f], pb[f]) if pa[f] > 0 else max(pa[f], pb[f]))
              for f in sorted(pa.keys() & pb.keys(), key=repr) if pa[f] * pb[f] > 0 and _positive(f)]
    if not shared:
        return ("add", a, b)
    common = mul(*shared)
    return mul(common, ("add", mul(a, inv(common)), mul(b, inv(common))))


def neg(a: Expr) -> Expr:
    return mul(lit(-1), a) if a[0] in ("lit", "mul", "theta") else ("neg", a)


def sub(a: Expr, b: Expr) -> Expr:
    return add(a, neg(b))


def sqrt(a: Expr) -> Expr:
    """sqrt(a), with sqrt(f^p) = f^(p/2) taken out for every positive factor f of a product (so they cancel against
    the other factors even where the rest of a, e.g. a factor holding a root, stays an opaque sqrt)."""
    coef, powers = _split(a)
    out = [_power(f, q / 2) for f, q in powers.items() if q and (q / 2).denominator <= 2 and _positive(f)]
    rest = mul(lit(coef), *(_power(f, q) for f, q in powers.items()
                               if q and not ((q / 2).denominator <= 2 and _positive(f))))
    if rest == ONE_E:
        return mul(*out)
    root = mul(("sqrt", rest, None)) if _is_root(("sqrt", rest, None)) else ("sqrt", rest, None)
    return mul(*out, root)


def render_lean(e: Expr, variables: dict[str, str]) -> str:
    """Render an arithmetic expression used by a generated claim."""
    op = e[0]
    if op == "lit":
        q = e[1]
        return str(q.numerator) if q.denominator == 1 else f"({q.numerator} / {q.denominator} : ℝ)"
    if op == "theta":
        try:
            return variables[e[1]]
        except KeyError as exc:
            raise ValueError(f"missing Lean rendering for expression symbol {e[1]!r}") from exc
    if op == "add":
        if e[2][0] == "neg":
            return f"({render_lean(e[1], variables)} - {render_lean(e[2][1], variables)})"
        return f"({render_lean(e[1], variables)} + {render_lean(e[2], variables)})"
    if op == "mul":
        if e[2][0] == "inv":
            return f"({render_lean(e[1], variables)} / {render_lean(e[2][1], variables)})"
        return f"({render_lean(e[1], variables)} * {render_lean(e[2], variables)})"
    if op == "neg":
        return f"(-{render_lean(e[1], variables)})"
    if op == "pow":
        return f"{render_lean(e[1], variables)} ^ {e[2]}"
    if op == "inv":
        return f"({render_lean(e[1], variables)})⁻¹"
    if op == "sqrt":
        return f"Real.sqrt ({render_lean(e[1], variables)})"
    if op == "pi":
        return "Real.pi"
    raise ValueError(f"cannot render certificate expression operation {op!r} in Lean")


def thetas(e: Expr, out: list | None = None) -> list[str]:
    """Constant names in order of first appearance."""
    out = [] if out is None else out
    if e[0] == "theta":
        if e[1] not in out:
            out.append(e[1])
    else:
        for x in e[1:]:
            if isinstance(x, tuple) and x and isinstance(x[0], str):
                thetas(x, out)
    return out


# ----- exact interval arithmetic (the same algorithm as Lean's `Coefficients.evalI`) ----------------------------

def _imul(a, b):
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(min(ps[0], ps[1]), min(ps[2], ps[3])), max(max(ps[0], ps[1]), max(ps[2], ps[3]))


def _excludes_zero(a) -> bool:
    return a[0] > 0 or a[1] < 0


def atom_ok_sqrt(arg, out) -> bool:
    lo, hi = out
    return (lo <= 0 or lo * lo <= arg[0]) and 0 <= hi and arg[1] <= hi * hi


def atom_ok_arctan(arg, out) -> bool:
    """Mirror of Lean's `atomOk .arctan`: x/(1 + x^2) <= arctan x <= x for x >= 0 (so arctan(arg.lo) bounds it below),
    |arctan| < 15708/10000."""
    lo, hi = out
    lower = lo <= -ARCTAN_BOUND or (arg[0] >= 0 and (lo <= 0 or lo * (1 + arg[0] * arg[0]) <= arg[0]))
    upper = hi >= ARCTAN_BOUND or (arg[0] >= 0 and arg[1] <= hi)
    return lower and upper


def interval(e: Expr, box: dict[str, tuple]) -> tuple | None:
    """Interval of ``e`` over the box (None where Lean's `evalI` returns none)."""
    kind = e[0]
    if kind == "lit":
        return e[1], e[1]
    if kind == "theta":
        return box.get(e[1])
    if kind == "pi":
        return PI_INTERVAL
    if kind == "gauss":
        a, out = interval(e[2], box), e[3]
        return out if a is not None and out is not None and act_lower.bracket_ok(e[1], a[0], a[1], *out) else None
    if kind == "cdf":
        a, out = interval(e[2], box), e[3]
        return out if a is not None and out is not None and act_lower.cdf_ok(e[1], a[0], a[1], *out) else None
    if kind in ("add", "mul"):
        a, b = interval(e[1], box), interval(e[2], box)
        if a is None or b is None:
            return None
        return (a[0] + b[0], a[1] + b[1]) if kind == "add" else _imul(a, b)
    a = interval(e[1], box)
    if a is None:
        return None
    if kind == "neg":
        return -a[1], -a[0]
    if kind == "inv":
        return (1 / a[1], 1 / a[0]) if _excludes_zero(a) else None
    if kind == "sqrt":
        out = e[2]
        return out if out is not None and atom_ok_sqrt(a, out) else None
    if kind == "arctan":
        out = e[2]
        return out if out is not None and atom_ok_arctan(a, out) else None
    raise ValueError(f"unknown expression {kind!r}")


def _sqrt_denominator(x: Fraction, digits: int = SQRT_DIGITS) -> int:
    """A power of ten d with sqrt(x) d about 10^SQRT_DIGITS: a relative resolution, so a tiny argument keeps its digits."""
    binary_exponent = x.numerator.bit_length() - x.denominator.bit_length() if x > 0 else 0
    exponent = math.floor(binary_exponent * math.log10(2) / 2)  # boundary: float — precision estimate only
    return 10 ** max(digits - exponent, 0)


def _sqrt_lo(x: Fraction, digits: int = SQRT_DIGITS) -> Fraction:
    if x <= 0:
        return Fraction(0)
    d = _sqrt_denominator(x, digits)
    return Fraction(math.isqrt(math.floor(x * d * d)), d)


def _sqrt_hi(x: Fraction, digits: int = SQRT_DIGITS) -> Fraction:
    if x <= 0:
        return Fraction(0)
    d = _sqrt_denominator(x, digits)
    n = math.ceil(x * d * d)
    r = math.isqrt(n)
    return Fraction(r if r * r == n else r + 1, d)


def _arctan_enclosure(arg: tuple) -> tuple:
    """An enclosure of arctan over ``arg`` that `atom_ok_arctan` accepts: the elementary bounds of Lean's `atomOk
    .arctan` (x / (1 + x^2) <= arctan x <= x, x >= 0), clipped to +-15708/10000, rounded outward."""
    lo_arg, hi_arg = arg
    if lo_arg >= 0:
        lo, hi = lo_arg / (1 + lo_arg * lo_arg), min(hi_arg, ARCTAN_BOUND)
    else:
        lo, hi = -ARCTAN_BOUND, ARCTAN_BOUND
    out = (_round_out(lo, up=False) if lo > 0 else lo, _round_out(hi, up=True) if hi > 0 else hi)
    assert atom_ok_arctan(arg, out), (arg, out)
    return out


def annotate(e: Expr, box: dict[str, tuple]) -> Expr:
    """``e`` with every sqrt atom's enclosure filled in (from its argument's interval over the box)."""
    kind = e[0]
    if kind in ("lit", "theta", "pi"):
        return e
    if kind == "pow":
        raise ValueError("a pow has no interval: it is for claims' own constants (`claim_enclosure`)")
    if kind == "gauss":
        a = annotate(e[2], box)
        arg = interval(a, box)
        try:
            out = act_lower.gaussian_bracket(e[1], arg[0], arg[1]) if arg is not None else None
        except ValueError:
            out = None
        return ("gauss", e[1], a, out)
    if kind == "sqrt":
        a = annotate(e[1], box)
        arg = interval(a, box)
        if arg is None:
            return ("sqrt", a, None)
        return ("sqrt", a, (_sqrt_lo(arg[0]), _sqrt_hi(arg[1])))
    if kind == "cdf":
        a = annotate(e[2], box)
        arg = interval(a, box)
        return ("cdf", e[1], a, act_lower.cdf_bracket(arg[0], arg[1], e[1]) if arg is not None else None)
    if kind == "arctan":
        a = annotate(e[1], box)
        arg = interval(a, box)
        return ("arctan", a, _arctan_enclosure(arg) if arg is not None else None)
    return (kind,) + tuple(annotate(x, box) for x in e[1:])


def value(e: Expr, point: dict[str, float]) -> float:  # boundary: float — float report values
    """Float value at a point (for the report and the tests; never an input to a certificate)."""
    kind = e[0]
    if kind == "lit":
        return float(e[1])
    if kind == "theta":
        return point[e[1]]
    if kind == "pi":
        return math.pi
    if kind == "gauss":
        return _moment_value(e[1], value(e[2], point))
    if kind == "cdf":
        return 0.5 * (1 + math.erf(value(e[2], point) / math.sqrt(2)))
    if kind == "arctan":
        return math.atan(value(e[1], point))
    if kind == "add":
        return value(e[1], point) + value(e[2], point)
    if kind == "mul":
        return value(e[1], point) * value(e[2], point)
    if kind == "pow":
        return value(e[1], point) ** e[2]
    x = value(e[1], point)
    return {"neg": lambda: -x, "inv": lambda: 1 / x, "sqrt": lambda: math.sqrt(x)}[kind]()


CLAIM_DIGITS = 15                   # `claim_enclosure`: significant digits kept at every node (sizes stay bounded)


def upper_sqrt(x: Fraction) -> Fraction:
    """A rational at least sqrt(x) (x >= 0), to CLAIM_DIGITS relative digits."""
    return _sqrt_hi(x, CLAIM_DIGITS)


def claim_enclosure(e: Expr, point: dict[str, tuple]) -> tuple:
    """A rigorous interval of a claim's own constant (``point``: a (lo, hi) pair of Fractions per constant; lit, theta,
    add, mul, neg, pow, inv, sqrt only), rounded outward to CLAIM_DIGITS digits at every node. As in Lean, x⁻¹ = 0 at the
    point 0 (an interval straddling 0 raises): the claim's own statement, not a certificate's, so no cancellation relies
    on it."""
    kind = e[0]
    if kind == "lit":
        return e[1], e[1]
    if kind == "theta":
        return point[e[1]]
    if kind not in ("add", "mul", "neg", "pow", "inv", "sqrt"):
        raise ValueError(f"claim_enclosure: unsupported expression {kind!r}")
    a = claim_enclosure(e[1], point)
    if kind == "neg":
        return -a[1], -a[0]
    if kind in ("add", "mul"):
        b = claim_enclosure(e[2], point)
        lo, hi = (a[0] + b[0], a[1] + b[1]) if kind == "add" else _imul(a, b)
    elif kind == "pow":
        ends = a[0] ** e[2], a[1] ** e[2]
        lo, hi = (0 if e[2] % 2 == 0 and a[0] < 0 < a[1] else min(ends)), max(ends)
    elif kind == "inv":
        if a == (0, 0):
            return a
        if not _excludes_zero(a):
            raise ValueError(f"x⁻¹ over {a} contains 0")
        lo, hi = 1 / a[1], 1 / a[0]
    elif kind == "sqrt":
        if a[0] < 0:
            raise ValueError(f"sqrt of {a} is negative")
        lo, hi = _sqrt_lo(a[0], CLAIM_DIGITS), _sqrt_hi(a[1], CLAIM_DIGITS)
    return _round_out(lo, False, CLAIM_DIGITS), _round_out(hi, True, CLAIM_DIGITS)


@lru_cache(maxsize=None)
def _moment_value(kind: str, v: float) -> float:  # boundary: float — float report values
    """A Gaussian activation moment at variance v by Gauss-Hermite quadrature (the report's float values only)."""
    from ..gaussian_quadrature import normal_nodes
    from ..torch_ops import ACTIVATIONS
    import torch
    nodes, weights = normal_nodes(120)
    fn, what = kind.rsplit("_", 1)
    z = torch.tensor(nodes * math.sqrt(max(v, 0.0)), dtype=torch.float64, requires_grad=True)
    y = ACTIVATIONS[fn](z)
    if what == "d":
        (y,) = torch.autograd.grad(y.sum(), z)
    return float((weights * y.detach().numpy() ** 2).sum())


def gauss(kind: str, a: Expr) -> Expr:
    return ("gauss", kind, a, None)


def cdf(a: Expr) -> Expr:
    """The standard normal CDF Phi(a) (atom: rational brackets `normal_cdf_brackets`)."""
    return ("cdf", CDF_TERMS, a, None)


def arctan(a: Expr) -> Expr:
    return ("arctan", a, None)


def _decimal_exponent(q: Fraction) -> int:
    """floor(log10 |q|) for q != 0, exact and without floats, so a quantity beyond the float range is fine: the bit
    lengths estimate it to within one, and exact comparisons settle it."""
    a = abs(q)
    e = math.floor((a.numerator.bit_length() - a.denominator.bit_length()) * math.log10(2))  # boundary: float — estimate, corrected exactly
    while Fraction(10) ** (e + 1) <= a:
        e += 1
    while Fraction(10) ** e > a:
        e -= 1
    return e


def _round_out(q: Fraction, up: bool, digits: int = SIGNIFICANT) -> Fraction:
    """q rounded outward (down for a lower end, up for an upper end) to ``digits`` significant digits."""
    if q == 0:
        return q
    e = _decimal_exponent(q) - digits + 1
    scale = Fraction(10) ** e
    k = q / scale
    k = math.ceil(k) if up else math.floor(k)
    return k * scale


def enclosure(a: tuple) -> tuple:
    return _round_out(a[0], up=False), _round_out(a[1], up=True)


# =============================================================================================================
# Limit quantities: an expression times N^e (N the scaling ratio per axis)
# =============================================================================================================

@dataclass(frozen=True)
class Q:
    e: Expr
    x: Mono = Mono()

    def __mul__(self, other: "Q") -> "Q":
        return Q(mul(self.e, other.e), self.x + other.x)

    def inv(self) -> "Q":
        return Q(inv(self.e), -self.x)

    def sqrt(self) -> "Q":
        return Q(sqrt(self.e), self.x / 2)

    def sq(self) -> "Q":
        return self * self

    def scale(self, q) -> "Q":
        return Q(mul(lit(q), self.e), self.x)


def C(q) -> Q:
    return Q(lit(q))


def _dominated(a: Mono, b: Mono) -> bool:
    """a < b in the limit: no axis larger, one smaller."""
    axes = a.axes | b.axes
    return a != b and all(a.get(ax) <= b.get(ax) for ax in axes)


def _depth_only_dominated(a: Mono, b: Mono) -> bool:
    """Whether ``a < b`` only because its depth exponent is smaller."""
    axes = (a.axes | b.axes) - {"depth"}
    return all(a.get(axis) == b.get(axis) for axis in axes) and a.get("depth") < b.get("depth")


def _at_depth_floor(q: Q, exponent: Mono, floor: int = 1) -> Q:
    """Lift a depth-decaying quantity to its supremum for depth ratio ``N >= floor``."""
    delta = exponent.get("depth") - q.x.get("depth")
    assert delta >= 0 and all(q.x.get(a) == exponent.get(a) for a in (q.x.axes | exponent.axes) - {"depth"})
    if floor == 1:
        factor = Fraction(1)
    elif delta.denominator == 1:
        factor = Fraction(1, floor ** delta.numerator)
    else:
        lo, hi = 1, floor
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if mid ** delta.denominator < floor:
                lo = mid
            else:
                hi = mid
        root = hi if hi ** delta.denominator == floor else lo
        if root ** delta.denominator != floor:
            raise ValueError(f"depth floor {floor} is not an exact {delta.denominator}-th power")
        factor = Fraction(1, root ** delta.numerator)
    return Q(mul(lit(factor), q.e), exponent)


def _at_depth_power(q: Q, exponent: Mono, base: int, power: int) -> Q:
    """Evaluate a depth factor at ``floor = base ** power`` without irrational arithmetic."""
    delta = exponent.get("depth") - q.x.get("depth")
    assert (power * delta).denominator == 1
    factor = Fraction(1, base ** (power * delta).numerator)
    return Q(mul(lit(factor), q.e), exponent)


def _q_add_upper(a: Q, b: Q) -> Q | None:
    """Uniform upper bound on a + b, lifting a depth-decaying term to its supremum."""
    if a.x == b.x:
        return Q(add(a.e, b.e), a.x)
    if _depth_only_dominated(b.x, a.x):
        return Q(add(a.e, _at_depth_floor(b, a.x).e), a.x)
    if _depth_only_dominated(a.x, b.x):
        return Q(add(_at_depth_floor(a, b.x).e, b.e), b.x)
    if _dominated(b.x, a.x):
        return a
    if _dominated(a.x, b.x):
        return b
    return None


def _q_add_lower(a: Q, b: Q) -> Q | None:
    """Lower bound on an orthogonal sum, retaining only a dominant unequal-exponent term."""
    if a.x == b.x:
        return Q(add(a.e, b.e), a.x)
    if _dominated(b.x, a.x):
        return a
    if _dominated(a.x, b.x):
        return b
    return None


def q_sub(a: Q, b: Q) -> Q | None:
    """a - b in the limit: the dominant term if one is (the other vanishes), None if b dominates or they are not
    comparable."""
    if a.x == b.x:
        # a (1 - b / a): the factors a and b share cancel inside b / a (interval arithmetic would not see them
        # cancel across a difference); equal to a - b wherever a != 0, which a certified positive result implies
        return Q(mul(a.e, sub(ONE_E, mul(b.e, inv(a.e)))), a.x)
    if _depth_only_dominated(b.x, a.x):
        return Q(sub(a.e, _at_depth_floor(b, a.x).e), a.x)
    if _dominated(b.x, a.x):
        return a
    return None


# =============================================================================================================
# Configuration: the constants and their box
# =============================================================================================================

# default boxes by constant kind (name prefix): a point for the executed defaults where one is fixed, else a range
# the certificate covers (every base lr, base width, ... in it)
BOXES: dict[str, tuple[Fraction, Fraction]] = {
    "eta": (Fraction(1, 10 ** 4), Fraction(10)),               # base learning rate
    "eps": (Fraction(0), Fraction(1, 10 ** 8)),                # base optimizer eps (torch_optim default 1e-12)
    "eps_norm": (Fraction(0), Fraction(1, 10 ** 12)),          # norm eps (torch_ops: 1e-12, width independent)
    "std": (Fraction(1, 2), Fraction(2)),                      # init std relative to the base gain (default 1)
    "gain": (Fraction(1, 2), Fraction(2)),                     # norm gain at init (executed: ones)
    "size": (Fraction(1), Fraction(2 ** 16)),                  # base size of a dim
    "classes": (Fraction(2), Fraction(2 ** 16)),               # size of a loss input (classes, vocab)
    "keys": (Fraction(1), Fraction(2 ** 16)),                  # attended key positions
    "ns_gain": NS_BAND,                                        # Muon's Newton-Schulz output singular value
    "blocks": (Fraction(1), Fraction(2 ** 10)),                # blocks of the base depth (stream's upper bound)
}
# a typical point, only for the report's float values
POINT = {"eta": 1e-2, "eps": 0.0, "eps_norm": 1e-12, "std": 1.0, "gain": 1.0, "size": 64.0, "classes": 10.0, "keys": 16.0,
         "ns_gain": 1.0, "blocks": 12.0}


def kind_of(name: str) -> str:
    return name.split("[", 1)[0]


def box_of(names) -> dict[str, tuple]:
    return {n: BOXES[kind_of(n)] for n in names}


def point_of(names) -> dict[str, float]:
    return {n: POINT[kind_of(n)] for n in names}


# =============================================================================================================
# Constant readings
# =============================================================================================================

@dataclass
class Reading:
    """Limit coefficient of a tensor's (or gradient's) mean square, ms ~ c N^e: ``ms`` a lower bound (exact iff
    ``ms_hi is ms``), ``ms_hi`` an upper bound (None: unknown), ``abs`` a lower bound on the mean absolute value
    (None: unknown), the law of a coordinate, and the claims / assumptions the reading rests on. Law "gaussian" means a
    CENTRED Gaussian coordinate (every producer of it: a random linear map's output, a norm or attention average of
    centred Gaussians, a residual sum whose summands all are; the silu / gelu readings need the centring).
    ``abs_cites``: further claims only the mean-|.| reading ``abs`` rests on (cited where it is used: Adam)."""
    ms: Q
    ms_hi: Q | None
    abs: Q | None
    law: str                       # "gaussian", "half_gaussian", "one_hot", "deterministic", "probs"
    cites: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    nz: "Q | None" = None          # upper bound on the limit fraction of nonzero coordinates (None: 1)
    abs_cites: tuple[str, ...] = ()
    depth_min: int = 1             # uniform for every depth ratio N >= depth_min
    depth_sides: tuple[Q, ...] = ()  # positive reverse-triangle obligations on the finite-depth domain
    centred_in: frozenset[str] = frozenset()  # weights whose sole occurrence is the final backward multiplication
    occurrences: tuple[str, ...] = ()         # parameter occurrences in forward Jacobians and backward values
    averaged: "Averaging | None" = None       # the gradient at position j of an averaged input is p_j times this reading

    @property
    def nonzero(self) -> "Q":
        return C(1) if self.nz is None else self.nz

    @property
    def exact(self) -> bool:
        return self.ms_hi is self.ms


@dataclass
class Unavailable:
    reason: str


def _abs_of(ms: Q, law: str) -> Q | None:
    """Mean |x| from the law: Gaussian sqrt(2 ms / pi); relu of / masked Gaussian sqrt(ms / pi). Monotone in ms, so
    a lower bound on ms gives a lower bound."""
    if law == "gaussian":
        return Q(sqrt(mul(lit(2), ms.e, inv(PI))), ms.x / 2)
    if law == "half_gaussian":
        return Q(sqrt(mul(ms.e, inv(PI))), ms.x / 2)
    return None


def _gradient_provenance(result: Reading, *sources: Reading, occurrences=()) -> Reading:
    """Propagate every domain and dependency through a backward rule."""
    result.depth_min = max((source.depth_min for source in sources), default=1)
    result.depth_sides = sum((source.depth_sides for source in sources), ())
    result.occurrences = sum((source.occurrences for source in sources), ()) + tuple(occurrences)
    counts = Counter(result.occurrences)
    candidates = set().union(*(source.centred_in for source in sources))
    result.centred_in = frozenset(p for p in candidates if counts[p] == 1)
    return result


def _reading(ms: Q, ms_hi: Q | None, law: str, cites=(), assumptions=(), abs_: Q | None = None, exact=False,
             nz: Q | None = None):
    ms_hi = ms if exact else ms_hi
    return Reading(ms, ms_hi, abs_ if abs_ is not None else _abs_of(ms, law), law, tuple(cites), tuple(assumptions),
                   nz)


def _merge(*readings) -> tuple[tuple[str, ...], tuple[str, ...]]:
    cites, assumptions = [], []
    for r in readings:
        cites += [c for c in r.cites if c not in cites]
        assumptions += [a for a in r.assumptions if a not in assumptions]
    return tuple(cites), tuple(assumptions)


def _zero(op: Op) -> Unavailable | None:
    """Why nothing is read through op (its fused literal is zero: its output and the gradients through it vanish
    identically), or None."""
    if op.has_factor and Fraction(op.attrs.get("base_factor", 1)) == 0:
        return Unavailable(f"undetermined: {op.output.name}'s fused literal is zero")
    return None


class Config:
    """The constants a derivation's coefficients use (names in order of use) and the parameterisation's
    exponents."""

    def __init__(self, graph: Graph, derivation, rules):
        self.graph, self.d, self.rules = graph, derivation, rules
        # dims of the loss inputs (classes): sizes >= 2
        self.classes = {dim.name for t in graph.loss_inputs for dim in t.dims}

    def size(self, dims) -> Q:
        """Size of these dims: base size (a constant per dim) times N^(dim's growth)."""
        out = C(1)
        for dim in dims:
            role = "classes" if dim.name in self.classes else "size"
            out = out * Q(theta(f"{role}[{dim.name}]"), dim.size)
        return out

    def std(self, op: Op) -> Q:
        """Stored init std of an op's parameter at the executed default (`torch_ops.weight_std`): a relative
        constant std[p] (`base_std` / its executed default 1) times the op's base gain (a linear's 1/sqrt(base
        fan-in) for dense inputs, 1 for a one-hot input; a norm gain starts at its scale: gain[p])."""
        p = op.param.name
        sigma = self.rules[p].init_std
        if op.kind == "norm":
            return Q(theta(f"gain[{p}]"), sigma)
        base = C(1)
        if op.kind == "linear" and not (op.inputs[0].producer is None and op.inputs[0].encoding in SELECTING_ENCODINGS):
            base = Q(self.size(op.param.in_dims).e).sqrt().inv()
        return Q(theta(f"std[{p}]"), sigma) * base

    def init(self, op: Op) -> Q:
        """Effective parameter at init: the stored value times its multiplier at this use (`use`)."""
        return self.std(op) * self.use(op)

    def use(self, op: Op) -> Q:
        """The multiplier of op's parameter as executed: its gauge multiplier times the op's fused factor, if it has one
        (a linear's fused constant: `torch_model.GraphModel.factor`)."""
        k = Q(ONE_E, self.rules[op.param.name].multiplier)
        return k * self.factor(op) if op.has_factor else k

    def factor(self, op: Op) -> Q:
        """The multiplier of an op with a fused factor (a residual's branch, a contraction's scale, a linear's fused
        constant) as executed: the derived exponent of a free one, else the fixed one the graph gave, times the fused
        literal's magnitude (`base_factor`, 1 where absent: the executed default), a constant of the tree, so a zero
        literal leaves every coefficient through it undetermined."""
        fixed = op.attrs.get("factor")
        return Q(lit(abs(Fraction(op.attrs.get("base_factor", 1)))),
                 self.d.factors.get(op.output.name, Mono() if fixed is None else fixed))

    def lr(self, param: str) -> Q:
        return Q(theta("eta"), self.rules[param].lr)

    def eps(self, param: str) -> Q | None:
        e = self.rules[param].eps
        return None if e is None else Q(theta("eps"), e)


# ----- forward (init) -----------------------------------------------------------------------------------------

def _unsupported_norm(op: Op) -> str | None:
    """Why a norm has no reading (only an RMSNorm over its trailing feature dims has one), or None."""
    kind = op.attrs["norm_kind"]
    if kind != "rms":
        return {"layer": "LayerNorm", "l2": "L2 normalisation"}.get(kind, f"norm kind {kind!r}")
    return None if op.attrs["over"].axes is None else f"a norm over executed axes {op.attrs['over']}"


def _forward(op: Op, xs: list, cfg: Config, non_gaussian_streams=frozenset(), stream_hi=None):
    from ..rules import init_coherent
    stream_hi = stream_hi or {}
    if (zero := _zero(op)) is not None:
        return zero
    k, p = op.kind, op.param.name if op.param is not None else None
    # a residual's lower bound reads only its stream (the branch is orthogonal at init) and attend's only its values
    # (sum_k p_k^2 >= 1 / K for any weights), so the other input may be unavailable; every other reading needs all
    needed = xs[:1] if k == "residual" and not op.attrs.get("normalized") else xs[1:] if k == "attend" else xs
    if any(isinstance(x, Unavailable) for x in needed):
        return next(x for x in needed if isinstance(x, Unavailable))
    if k == "linear":
        if op.attrs.get("transpose") or p not in cfg.d.params or cfg.d.params[p].sigma is None:
            return Unavailable(f"{op.output.name}: shared, transposed or zero-init weight")
        if init_coherent(op, cfg.d.assumptions):
            return Unavailable(f"{op.output.name}: coherent init (the input carries this weight's own row: "
                               "linear_init_coherent), no Gaussian (CLT) reading")
        x = xs[0]
        gain = cfg.init(op).sq() * cfg.size(op.inputs[0].dims)
        exact_law = x.law in ("one_hot", "deterministic")
        cites, assumptions = _merge(x)
        return _reading(gain * x.ms, None if x.ms_hi is None else gain * x.ms_hi, "gaussian",
                        cites + ("linear_init_forward",),
                        assumptions + (() if exact_law else ("gp_limit",)), exact=x.exact)
    if k == "bias":
        if cfg.d.params[p].sigma is not None:
            return Unavailable(f"{op.output.name}: random bias (no reading)")
        x = xs[0]
        return Reading(x.ms, x.ms_hi, x.abs, x.law, x.cites + ("add_forward",), x.assumptions, x.nz, x.abs_cites)
    if k == "act":
        fn, x = op.attrs["fn"], xs[0]
        if fn == "identity":
            return x
        if fn == "relu" and x.law == "gaussian":
            half = C(Fraction(1, 2))
            return _reading(half * x.ms, None if x.ms_hi is None else half * x.ms_hi, "half_gaussian",
                            x.cites + ("act_relu_forward",), x.assumptions, exact=x.exact, nz=half)
        kind = act_lower.MOMENTS.get(fn, (None, None))[0]
        # silu / gelu: E|phi(z)| = E|z| / 2 = sqrt(v / (2 pi)) (act_abs_mean), monotone in v, so a lower bound on the
        # variance gives one
        half_abs = (Q(sqrt(mul(lit(Fraction(1, 2)), x.ms.e, inv(PI))), x.ms.x / 2)
                    if fn in LINEAR_FORWARD and x.law == "gaussian" else None)
        if kind is not None and x.law == "gaussian" and x.exact and x.ms.x == Mono():
            # E phi(z)^2 at the pre-activation's variance: a Gaussian-moment atom (exact value, rational brackets)
            ms = Q(gauss(kind, x.ms.e))
            # |tanh|, |sigmoid| <= 1 (proved: act_bounded_forward, act_sigmoid_forward), so E|phi| >= E phi^2
            abs_ = ms if fn in ("tanh", "sigmoid") else half_abs
            abs_cites = ({"tanh": ("act_bounded_forward",), "sigmoid": ("act_sigmoid_forward",)}.get(fn, ("act_abs_mean",))
                         if abs_ is not None else ())
            return Reading(ms, ms, abs_, "other", x.cites + ("act_gaussian_brackets",), x.assumptions,
                           abs_cites=abs_cites)
        if fn in LINEAR_FORWARD and x.law == "gaussian":
            # any variance, a lower (upper) bound on it: lo v <= E phi(z)^2 <= hi v
            claim, lo, hi = LINEAR_FORWARD[fn]
            return Reading(x.ms.scale(lo), None if x.ms_hi is None else x.ms_hi.scale(hi), half_abs, "other",
                           x.cites + (claim,), x.assumptions, abs_cites=("act_abs_mean",))
        return Unavailable(f"{op.output.name}: {fn} forward of a {x.law}{'' if x.exact else ' lower-bound'} input "
                           f"(scale {x.ms.x}): no closed-form moment (act_gaussian_brackets covers tanh / silu / "
                           "sigmoid / gelu of an exact Theta(1) Gaussian; act_silu_lower / act_gelu_lower silu and "
                           "gelu of any centred Gaussian)")
    if k == "norm":
        x = xs[0]
        unsupported = _unsupported_norm(op)
        if unsupported is not None:
            return Unavailable(f"{op.output.name}: {unsupported} (no reading)")
        if not any(d.size.axes for d in op.attrs["over"].extents):
            return _fixed_norm_forward(op, x, cfg)
        m = _norm_ratio(x)
        if isinstance(m, Unavailable):
            return Unavailable(f"{op.output.name}: {m.reason}")
        g2 = cfg.init(op).sq() if p is not None else C(1)
        cites, assumptions = _merge(x)
        law = "gaussian" if x.law == "gaussian" else "other"
        return _reading(g2 * m, g2, law, cites + ("rms_norm_output", "rms_norm_output_lower"), assumptions)
    if k == "stream":
        # the stream at a typical layer: its start plus the branches of the earlier blocks (the residual ops on it),
        # a centred Gaussian only if all of them are (`forward_readings` marks the streams with another branch);
        # upper bound: the start's plus the depth sum of the branches (`stream_hi`)
        x = xs[0]
        law = "gaussian" if x.law == "gaussian" and op.output.name not in non_gaussian_streams else "other"
        return _reading(x.ms, stream_hi.get(op.output.name), law, x.cites + ("residual_forward",),
                        x.assumptions + ("gp_limit",))
    if k == "residual":
        if op.attrs.get("normalized"):
            return Unavailable(f"{op.output.name}: normalised residual (no reading)")
        x, b = xs
        law = "gaussian" if x.law == "gaussian" and isinstance(b, Reading) and b.law == "gaussian" else "other"
        hi = None
        if x.ms_hi is not None and isinstance(b, Reading) and b.ms_hi is not None:
            hi = _q_add_upper(x.ms_hi, cfg.factor(op).sq() * b.ms_hi)    # uniform supremum of the orthogonal sum
        return _reading(x.ms, hi, law, x.cites + ("residual_forward",), x.assumptions + ("gp_limit",))
    if k == "reshape":
        return xs[0]
    if k == "contract":
        # S = factor sum_c a_c b_c over d coordinates of a query row and a key row built from independent weights
        # (W_q, W_k) on the block's input x, possibly the same token's (the self score). `contract_init_forward`
        # (conditional on x, exact): if the query row's second-moment matrix given x is sa(x)^2 I and the key row's
        # mean square given x is sb(x)^2, E S^2 = factor^2 d E_x[sa^2 sb^2], and if sa^2 lies in [a.ms, a.ms_hi] and
        # sb^2 in [b.ms, b.ms_hi] for EVERY x then factor^2 d a.ms b.ms <= E S^2 <= factor^2 d a.ms_hi b.ms_hi, which
        # is what is read below. The executed default factor is 1 / sqrt(d) (`Primitive.base_factor`) times the
        # derived multiplier. Remaining assumption (`qk_independence`): the operands' enclosures bound the second
        # moment given the input for every input (true for rows leaving an RMS norm: its output's mean square is
        # bounded for every draw, `rms_norm_output` / `rms_norm_output_lower`; for other rows they are bounds on
        # the average, and E_x[sa^2 sb^2] can exceed E sa^2 E sb^2), and the query row's second-moment matrix
        # given x is scalar (proved for Gaussian projections, RoPE and a uniform-gain RMS norm)
        a, b = xs
        if op.inputs[0] is op.inputs[1] or init_coherent(op, cfg.d.assumptions):
            return Unavailable(f"{op.output.name}: a coherent (self) contraction has no random-sum reading")
        d = cfg.size(op.attrs["over"])
        # as executed (`GraphModel.factor`): a fixed scale is the graph's (SDPA's scale=), a free one is normalised by
        # 1 / sqrt(d) (`Primitive.base_factor`)
        factor = cfg.factor(op) * d.sqrt().inv() if op.is_free_scale else cfg.factor(op)
        cites, assumptions = _merge(a, b)
        gain = factor.sq() * d
        hi = None if a.ms_hi is None or b.ms_hi is None else gain * a.ms_hi * b.ms_hi
        return Reading(gain * a.ms * b.ms, hi, None, "other", cites + ("contract_init_forward",),
                       assumptions + ("qk_independence",))
    if k == "softmax":
        keys = Q(theta("keys"))
        return _reading(keys.sq().inv(), keys.inv(), "probs", ("softmax_spread_lower",))
    if k == "attend":
        v = xs[1]
        keys = Q(theta("keys"))
        cites, assumptions = _merge(v)
        return _reading(v.ms * keys.inv(), v.ms_hi, "gaussian" if v.law == "gaussian" else "other",
                        cites + ("attend_mean_plus_noise", "attend_noise_lower"), assumptions + ("value_independence",))
    return Unavailable(f"{op.output.name}: no constant reading for op kind {k!r} yet")


def _fixed_norm_forward(op: Op, x: Reading, cfg: Config):
    """A norm over a FIXED number d of coordinates: the mean square r of its input over them stays random, so the output's
    mean square g^2 E[r / (r + eps)] is not a function of the input's variance alone. Lower bound `fixed_norm_output_lower`
    (a Lean claim): E[r / (r + eps)] >= (1 - delta) (1 - sqrt(2 d t / (pi v))), t = eps (1 - delta) / delta, when one
    coordinate is N(0, v), v a lower bound of the coordinates' variance (at the Theta(1) scale; the coordinates of a linear
    map's output are iid N(0, v) given its input: `gp_limit`). Upper bound: the ratio is below 1, so ms <= g^2. The
    output is not Gaussian (x_i / sqrt(r + eps)): no law, no E|.|."""
    over = op.attrs["over"].extents
    if any(d.size.axes for d in over):
        return Unavailable(f"{op.output.name}: norm over a mix of growing and fixed dims")
    if x.law != "gaussian":
        return Unavailable(f"{op.output.name}: norm over fixed dims of a {x.law} input: the bound needs a Gaussian "
                           "coordinate (fixed_norm_output_lower)")
    if x.ms.x != Mono():
        return Unavailable(f"{op.output.name}: norm over fixed dims of an input of scale {x.ms.x} (the bound is stated "
                           "at the Theta(1) scale)")
    d = cfg.size(over)
    t = mul(lit(FIXED_NORM_T), theta("eps_norm"))
    miss = sqrt(mul(lit(2), d.e, t, inv(PI), inv(x.ms.e)))         # P(r <= t) <= sqrt(2 d t / (pi v))
    lower = Q(mul(lit(1 - FIXED_NORM_DELTA), sub(ONE_E, miss)))
    g2 = cfg.init(op).sq() if op.param is not None else C(1)
    cites, assumptions = _merge(x)
    return Reading(g2 * lower, g2, None, "other", cites + ("rms_norm_output", "fixed_norm_output_lower"), assumptions)


def _norm_ratio(x: Reading) -> Q | Unavailable:
    """ms(x) / (ms(x) + eps_norm) in the limit (a lower bound, from x's lower bound; eps_norm is width independent)."""
    eps = Q(theta("eps_norm"))
    if x.ms.x == Mono():
        # c / (c + eps) as 1 - eps / (c + eps): equal wherever c + eps != 0, and the interval does not decorrelate the two
        # occurrences of c (c / (c + eps) over a wide box of c would be [c_lo / (c_hi + eps), ...])
        return Q(sub(ONE_E, mul(theta("eps_norm"), inv(add(x.ms.e, theta("eps_norm"))))))
    if _dominated(eps.x, x.ms.x):
        return C(1)
    return Unavailable("norm input vanishes against eps (eps-dominated: rms_norm_output_lower fails)")


def forward_readings(cfg: Config) -> dict[str, Reading | Unavailable]:
    """Readings of every tensor at init. A stream's typical-layer reading is a centred Gaussian only if every branch
    added to it is one; the branches come after the stream in the graph, so the readings are recomputed with the
    streams that have another branch marked (monotone: at most one pass per stream)."""
    from ..graph import Graph

    non_gaussian: set[str] = set()
    while True:
        out = _forward_pass(cfg, frozenset(non_gaussian))
        bad = {Graph.stream_of(op.inputs[0]).name for op in cfg.graph.ops
               if op.kind == "residual" and not op.attrs.get("normalized")
               and not (isinstance(out[op.inputs[1].name], Reading) and out[op.inputs[1].name].law == "gaussian")}
        if bad <= non_gaussian:
            break
        non_gaussian |= bad
    hi = _stream_upper_bounds(cfg, out)
    return _forward_pass(cfg, frozenset(non_gaussian), hi) if hi else out


def _stream_upper_bounds(cfg: Config, readings) -> dict[str, Q]:
    """Upper bound of each stream's mean square, from the first pass (the branches' upper bounds do not read the stream's):
    E out^2 = start + a^2 sum over the L blocks of the branch moments (`residual_forward`, branches mean zero and
    uncorrelated at init), the depth sum counted as L = blocks N^depth, a = the derived factor. Depth-decaying terms
    are lifted to their supremum over N >= 1; a growing term still gives no bound."""
    from ..graph import Graph

    out: dict[str, Q] = {}
    for op in cfg.graph.ops:
        if op.kind != "stream":
            continue
        start = readings[op.inputs[0].name]
        if not isinstance(start, Reading) or start.ms_hi is None:
            continue
        total = start.ms_hi
        count = Q(theta("blocks"), op.attrs["depth"])
        for res in cfg.graph.ops:
            if res.kind != "residual" or res.attrs.get("normalized") or Graph.stream_of(res.inputs[0]) is not op.output:
                continue
            b = readings[res.inputs[1].name]
            if total is None or not isinstance(b, Reading) or b.ms_hi is None:
                total = None
                break
            total = _q_add_upper(total, count * cfg.factor(res).sq() * b.ms_hi)
        if total is not None:
            out[op.output.name] = total
    return out


def _forward_pass(cfg: Config, non_gaussian_streams, stream_hi=None) -> dict[str, Reading | Unavailable]:
    out: dict[str, Reading | Unavailable] = {}
    for t in cfg.graph.tensors.values():
        if t.producer is not None:
            continue
        if t.encoding in SELECTING_ENCODINGS:
            d = cfg.size(t.dims)
            out[t.name] = _reading(d.inv(), None, "one_hot", (), (), abs_=d.inv(), exact=True, nz=d.inv())
        else:
            out[t.name] = Unavailable(f"{t.name}: dense input (its constants are data, not in the configuration)")
    for op in cfg.graph.ops:
        out[op.output.name] = _forward(op, [out[t.name] for t in op.inputs], cfg, non_gaussian_streams, stream_hi)
    return out


# ----- backward (init) ----------------------------------------------------------------------------------------

def _exchangeable_producer(t, cfg: Config) -> str | None:
    """Why the logits' law may not be exchangeable over the classes given the label (None: it is): the logits must be
    an untied, untransposed random linear map, followed only by unshared biases."""
    from ..primitives.base import sign_symmetric_draw     # lazy: the primitives import the claims
    op = t.producer
    while op is not None and op.kind == "bias":
        if sum(other.param is op.param for other in cfg.graph.ops) != 1 or op.param.pretrained is not None:
            return f"shared or pretrained class bias {op.param.name}"
        op = op.inputs[0].producer
    if op is None or op.kind != "linear":
        return f"the logits are not produced by a linear map ({'an input' if op is None else op.kind})"
    p = op.param.name
    if (op.attrs.get("transpose") or p not in cfg.d.params or cfg.d.params[p].sigma is None
            or not sign_symmetric_draw(op) or sum(other.param is op.param for other in cfg.graph.ops) != 1):
        return f"readout weight {p} is shared, transposed, pretrained or not a random draw"
    return None


def _mixture(r: Reading) -> bool:
    """A scale mixture: the loss gradient's norm stays random (Theta(1) logits), so does every gradient built from it;
    bounds linear in ms hold in expectation, per-sample hypotheses do not."""
    return "exchangeable_logits" in r.assumptions


def _loss_gradient(t, fwd, cfg: Config, law, seed: Mono, occurrences):
    """The cross-entropy gradient's reading, averaged over the classes, times its objective's seed
    (`objectives.seed`, one at the base); another law has none. Vanishing logits: exact; Theta(1) logits: mean square
    within a factor 2, E|.| exact, and the gradient depends on every forward weight (``occurrences``)."""
    if law != "cross_entropy":
        return Unavailable(f"loss gradient: law {law!r} has no reading")
    logits = fwd[t.name]
    if isinstance(logits, Unavailable):
        return Unavailable(f"loss gradient: {logits.reason}")
    vi = cfg.size(t.dims).inv()
    one_minus = Q(sub(ONE_E, vi.e))
    reduced = Q(ONE_E, seed)
    ms, abs_ = vi * one_minus * reduced * reduced, vi * one_minus * C(2) * reduced
    if _dominated(logits.ms.x, Mono()) and (logits.ms_hi is None or _dominated(logits.ms_hi.x, Mono())):
        vanishing = "vanishing_logits" if logits.ms_hi is not None else "vanishing_logit_lower_bound"
        return _reading(ms, None, "deterministic", ("cross_entropy_uniform_gradient",), (vanishing,), abs_=abs_,
                        exact=True)
    if logits.ms.x != Mono() or logits.ms_hi is None or logits.ms_hi.x != Mono():
        upper = None if logits.ms_hi is None else logits.ms_hi.x
        return Unavailable(f"loss gradient: logits neither vanishing nor Theta(1) (scale {logits.ms.x} to {upper}): "
                           "the backward's Z-dot term is not read")
    reason = _exchangeable_producer(t, cfg)
    if reason is not None:
        return Unavailable(f"loss gradient at Theta(1) logits: {reason}")
    result = _reading(ms, C(2) * ms, "other", ("cross_entropy_exchangeable_gradient",), ("exchangeable_logits",),
                      abs_=abs_)
    result.occurrences = tuple(occurrences)
    return result


def _backward(op: Op, i: int, g: Reading, fwd, cfg: Config, forward_occurrences=None):
    from .. import primitives     # lazy: the primitives import the claims
    if (zero := _zero(op)) is not None:
        return zero
    forward_occurrences = forward_occurrences or {}
    forward_dependencies = forward_occurrences.get(op.inputs[0].name, ())
    k, p = op.kind, op.param.name if op.param is not None else None
    if g.averaged is not None and k not in ("bias", "reshape"):
        return Unavailable(f"backward through {op.output.name}: its gradient is p_j u over the {g.averaged.positions} of "
                           f"{g.averaged.producer}, whose per-key law needs the law of the {g.averaged.weights} p")
    averaging = primitives.of(op).averaging(op, i)
    if averaging is not None:
        # the gradient at input position j is p_j u (the claim), u marked with the weights' op
        return _gradient_provenance(replace(g, cites=g.cites + (averaging.gradient_claim.name,), averaged=averaging), g)
    if k == "linear":
        if op.attrs.get("transpose") or p not in cfg.d.params or cfg.d.params[p].sigma is None:
            return Unavailable(f"backward through {op.output.name}: shared, transposed or zero-init weight")
        gain = cfg.init(op).sq() * cfg.size(op.output.dims)
        result = _reading(gain * g.ms, None if g.ms_hi is None else gain * g.ms_hi, "gaussian",
                          g.cites + ("linear_backward_random",), g.assumptions + ("gradient_independence",),
                          exact=g.exact)
        _gradient_provenance(result, g, occurrences=(p,))
        uses = sum(other.param is op.param for other in cfg.graph.ops)
        if uses == 1 and not op.param.depth_tied and p not in g.occurrences:
            result.centred_in |= {p}
        return result
    if k in ("bias", "reshape", "stream"):
        return g
    if k == "act" and op.attrs["fn"] == "relu":
        x = fwd[op.inputs[0].name]
        if isinstance(x, Unavailable) or x.law != "gaussian" or g.law != "gaussian":
            return Unavailable(f"relu backward at {op.output.name}: needs a Gaussian pre-activation and gradient")
        half = C(Fraction(1, 2))
        result = _gradient_provenance(
            _reading(half * g.ms, None if g.ms_hi is None else half * g.ms_hi, "half_gaussian",
                     g.cites + ("mlp_init_backward",), g.assumptions, exact=g.exact, nz=half * g.nonzero), g,
            occurrences=forward_dependencies)
        return result
    if k == "act" and op.attrs["fn"] in SUP_DERIVATIVE:
        fn, x = op.attrs["fn"], fwd[op.inputs[0].name]
        sup_cite = (SUP_PROVED[fn],)                                       # the claim proving sup|phi'|
        if isinstance(x, Unavailable) or x.law != "gaussian":
            return Unavailable(f"{fn} backward at {op.output.name}: needs a centred Gaussian pre-activation")
        lower_claim = "act_gelu_backward_lower" if fn == "gelu" else "act_backward_lower"
        if x.exact and x.ms.x == Mono():
            moment = Q(gauss(act_lower.MOMENTS[fn][1], x.ms.e))      # E phi'(z)^2
            ms = g.ms * moment                                       # (1) of the lower claim: exact under independence
            abs_ = None if g.abs is None else g.abs * moment * C(1 / SUP_DERIVATIVE[fn])   # E|phi'| >= E phi'^2 / sup
            result = _gradient_provenance(
                Reading(ms, ms if g.exact else (None if g.ms_hi is None else g.ms_hi * moment), abs_, "other",
                        g.cites + (lower_claim, "act_gaussian_brackets"),
                        g.assumptions + ("gradient_independence",), g.nz,
                        g.abs_cites + sup_cite if abs_ is not None else ()), g, occurrences=forward_dependencies)
            return result
        if fn not in FLAT_DERIVATIVE:
            return Unavailable(f"{fn} backward at {op.output.name}: needs an exact Theta(1) Gaussian pre-activation")
        claim, lo, hi = FLAT_DERIVATIVE[fn]                  # lo <= E phi'(z)^2 <= hi at every variance
        abs_ = None if g.abs is None else g.abs * C(lo / SUP_DERIVATIVE[fn])
        result = _gradient_provenance(
            Reading(g.ms.scale(lo), None if g.ms_hi is None else g.ms_hi.scale(hi), abs_, "other",
                    g.cites + (claim, "act_gaussian_brackets"),
                    g.assumptions + ("gradient_independence",), g.nz,
                    g.abs_cites + sup_cite if abs_ is not None else ()), g, occurrences=forward_dependencies)
        return result
    if k == "norm":
        result = _norm_backward(op, g, fwd, cfg)
        if isinstance(result, Reading):
            extra = forward_dependencies + (() if op.param is None else (op.param.name,))
            _gradient_provenance(result, result, occurrences=extra)
        return result
    if k == "residual" and not op.attrs.get("normalized"):
        # the stream gets dy, the branch factor * dy (`residual_backward`, exact)
        scale = C(1) if i == 0 else cfg.factor(op)
        hi = None if g.ms_hi is None else scale.sq() * g.ms_hi
        abs_ = None if g.abs is None else scale * g.abs
        return _gradient_provenance(
            Reading(scale.sq() * g.ms, hi, abs_, g.law, g.cites + ("residual_backward",), g.assumptions, g.nz,
                    g.abs_cites), g)
    if k in ("attend", "softmax", "contract"):
        return Unavailable(f"backward through {op.output.name}: the gradient of the attention probabilities is not read: "
                           "the softmax backward of Theta(1) scores has no closed-form reading here (the score gradient's "
                           "joint law with the keys and queries)")
    return Unavailable(f"backward through {op.output.name}: no gradient reading for op kind {k!r} yet")


def _norm_backward(op: Op, g: Reading, fwd, cfg: Config):
    """Gradient at the input of an RMS norm over a growing dim (n entries), from the gradient g at its output and the input
    x (one sample): dx_j = u_j / r - x_j T / (n r^3), u = gain * g, T = sum_i u_i x_i, r^2 = ms(x) + eps (`rms_norm_backward`).
    Under `gradient_independence` (g independent of x's direction; not for a g built from W y, whose radial share can
    be Theta(1), `radial_share_bound`) the radial term is O(n^-1/2) against u_j / r (E T^2 = n^2 ... / n,
    `rms_norm_backward_lower_init`), so dx_j is the centred Gaussian u_j / r in the width limit, with ms = ms(u) / (ms(x) + eps): between ms(u) / (ms_hi(x) + eps)
    and ms_hi(u) / (ms(x) + eps) (the upper end exactly, as an inequality for every draw: `rms_norm_backward`)."""
    x = fwd[op.inputs[0].name]
    unsupported = _unsupported_norm(op)
    if unsupported is not None:
        return Unavailable(f"backward through {op.output.name}: {unsupported} (no reading)")
    if not all(d.size.axes for d in op.attrs["over"].extents):
        return Unavailable(f"backward through {op.output.name}: norm over fixed dims (the radial term is not negligible)")
    if isinstance(x, Unavailable):
        return Unavailable(f"backward through {op.output.name}: input: {x.reason}")
    if g.law != "gaussian" or g.ms_hi is None:
        return Unavailable(f"backward through {op.output.name}: needs a Gaussian gradient with an upper bound")
    if x.ms_hi is None or x.ms.x != Mono() or x.ms_hi.x != Mono():
        return Unavailable(f"backward through {op.output.name}: the input's mean square needs lower and upper bounds at "
                           f"the Theta(1) scale (lower {x.ms.x}, upper {None if x.ms_hi is None else x.ms_hi.x})")
    eps = Q(theta("eps_norm"))
    gain2 = cfg.init(op).sq() if op.param is not None else C(1)
    lo_denominator, hi_denominator = Q(add(x.ms_hi.e, eps.e)), Q(add(x.ms.e, eps.e))
    ms = gain2 * g.ms * lo_denominator.inv()
    ms_hi = gain2 * g.ms_hi * hi_denominator.inv()
    cites, assumptions = _merge(g, x)
    return _gradient_provenance(
        Reading(ms, ms_hi, _abs_of(ms, "gaussian"), "gaussian",
                cites + ("rms_norm_backward", "rms_norm_backward_lower_init"),
                assumptions + ("gradient_independence", "gp_limit"), None), g)


def _combine_uses(name: str, parts: list) -> Reading | Unavailable:
    """The gradient of a tensor read by several ops: the sum of the contributions. Without a reading of the correlation
    between terms there is one case: a term whose mean square is of a strictly larger exponent than every other's UPPER
    bound dominates in the limit (ms(a + b) is within (sqrt ms(a) +- sqrt ms(b))^2 and E|a + b| >= E|a| - sqrt ms(b), so
    depth-only dominated terms are retained at their supremum from an explicit L0, while width-only dominated terms vanish.
    Else no reading. Fresh parts first: mean squares add (`fresh_weight_conditioning`; several at once
    `fresh_weight_conditioning_sum`, each part's weight read once: the sole-occurrence check)."""
    n = len(parts)
    if n == 1:
        return parts[0]
    bad = [r for r in parts if isinstance(r, Unavailable)]
    if bad:
        return Unavailable(f"gradient of {name}: a sum over {n} uses (no reading): {bad[0].reason}")
    # Each noise term must have a weight with exactly one occurrence in the entire conditioned sum.  Occurrences in
    # forward Jacobians and duplicated upstream contributions count, as do repeated uses of a shared parameter.
    for anchor_index, anchor in enumerate(parts):
        others = parts[:anchor_index] + parts[anchor_index + 1:]
        occurrences = Counter(p for part in parts for p in part.occurrences)
        if not all(any(occurrences[p] == 1 for p in o.centred_in) for o in others):
            continue
        if any(o.ms_hi is None for o in parts):
            continue
        ms = anchor.ms
        ms_hi = anchor.ms_hi
        for other in others:
            ms = _q_add_lower(ms, other.ms)
            ms_hi = _q_add_upper(ms_hi, other.ms_hi)
        if ms is None or ms_hi is None:
            continue
        cites, assumptions = _merge(*parts)
        exact = all(o.exact for o in parts) and ms == ms_hi
        # each fresh part is odd in its weight, independent of the rest under `gradient_independence` (carried from
        # `linear_backward_random`)
        conditioning = "fresh_weight_conditioning" if len(others) == 1 else "fresh_weight_conditioning_sum"
        result = Reading(ms, ms if exact else ms_hi, anchor.abs, anchor.law,
                         cites + (conditioning, "centred_sum_noncancel"), assumptions, anchor.nz, anchor.abs_cites)
        _gradient_provenance(result, *parts)
        result.centred_in = frozenset()
        return result
    for anchor_index, r in enumerate(parts):
        others = parts[:anchor_index] + parts[anchor_index + 1:]
        if not all(o.ms_hi is not None and _dominated(o.ms_hi.x, r.ms.x) for o in others):
            continue
        depth_terms = [o for o in others if _depth_only_dominated(o.ms_hi.x, r.ms.x)]
        if not depth_terms:
            return _gradient_provenance(replace(r), *parts)
        if r.ms_hi is None or r.abs is None:
            continue
        # Minkowski and the reverse triangle inequality are finite-depth statements. Find a depth at which their lower
        # bracket is positive over the entire constants box; unlike the former limit rule this never drops a path.
        def bracket_at(floor, base=None, power=None):
            scaled = (_at_depth_floor(o.ms_hi, r.ms.x, floor) for o in depth_terms) if base is None else (
                _at_depth_power(o.ms_hi, r.ms.x, base, power) for o in depth_terms)
            errors = [term.sqrt() for term in scaled]
            error = errors[0]
            for term in errors[1:]:
                error = Q(add(error.e, term.e), error.x)
            side = r.ms.sqrt()
            for term in errors:
                side = Q(sub(side.e, term.e), side.x)
            bound = interval(annotate(side.e, box_of(thetas(side.e))), box_of(thetas(side.e)))
            return bound is not None and bound[0] > 0, errors, error, side

        anchor_bound = interval(annotate(r.ms.sqrt().e, box_of(thetas(r.ms.e))), box_of(thetas(r.ms.e)))
        error_bounds = [interval(annotate(_at_depth_floor(o.ms_hi, r.ms.x).sqrt().e,
                                          box_of(thetas(o.ms_hi.e))), box_of(thetas(o.ms_hi.e)))
                        for o in depth_terms]
        if anchor_bound is None or anchor_bound[0] <= 0 or any(bound is None for bound in error_bounds):
            return Unavailable(f"gradient of {name}: interval bounds do not prove a positive depth threshold")
        gaps = [(r.ms.x.get("depth") - o.ms_hi.x.get("depth")) / 2 for o in depth_terms]
        denominator = math.lcm(*(gap.denominator for gap in gaps))
        base = 1
        floor = 1
        ok, errors, error, side = bracket_at(floor)
        while not ok:
            base *= 2
            floor = base ** denominator
            ok, errors, error, side = bracket_at(floor, base, denominator)
        if ok:
            upper_root = r.ms_hi.sqrt()
            for term in errors:
                upper_root = Q(add(upper_root.e, term.e), upper_root.x)
            lower_abs = q_sub(r.abs, error)
            if lower_abs is not None:
                cites, assumptions = _merge(r, *depth_terms)
                result = Reading(side.sq(), upper_root.sq(), lower_abs, r.law, cites, assumptions,
                                 r.nz, r.abs_cites)
                _gradient_provenance(result, *parts)
                result.depth_min = max(result.depth_min, floor)
                result.depth_sides += (side,)
                return result
        return Unavailable(f"gradient of {name}: interval bounds do not prove a positive depth threshold")
    return Unavailable(f"gradient of {name}: a sum over {n} uses, none dominating the others in the limit (no reading of "
                       "their correlation)")


def backward_readings(cfg: Config, fwd) -> dict[str, Reading | Unavailable]:
    """Readings of the loss gradient of each tensor (one sample, one loss position, at init)."""
    graph = cfg.graph
    forward_occurrences: dict[str, tuple[str, ...]] = {}
    for tensor in graph.tensors.values():
        if tensor.producer is None:
            forward_occurrences[tensor.name] = ()
    for op in graph.ops:
        occurrences = sum((forward_occurrences[t.name] for t in op.inputs), ())
        if op.param is not None:
            occurrences += (op.param.name,)
        forward_occurrences[op.output.name] = occurrences
    out: dict[str, Reading | Unavailable] = {
        t.name: _loss_gradient(t, fwd, cfg, objective_law(graph, t), objective_seed(graph, t),
                               forward_occurrences[t.name])
        for t in graph.loss_inputs}
    parts: dict[str, list] = {}
    for op in reversed(graph.ops):
        if op.output.name not in out:
            if op.output.name not in parts:
                continue
            uses = parts[op.output.name]
            averaged = len(uses) > 1 and any(isinstance(r, Reading) and r.averaged is not None for r in uses)
            out[op.output.name] = (Unavailable(f"gradient of {op.output.name}: a sum over {len(uses)} uses, one of them "
                                               "an averaged input (p_j u per position: no per-position reading)")
                                   if averaged else _combine_uses(op.output.name, uses))
        g = out[op.output.name]
        for i, t in enumerate(op.inputs):
            if t.producer is not None:
                parts.setdefault(t.name, []).append(
                    g if isinstance(g, Unavailable) else _backward(op, i, g, fwd, cfg, forward_occurrences))
    return out


# =============================================================================================================
# Targets: the coefficient of each witness path's attained term
# =============================================================================================================

@dataclass
class Entry:
    label: str
    expr: Expr
    side: bool = False             # a side condition (must be positive), not the coefficient itself


@dataclass
class Target:
    target: str                    # e.g. "mu[W_h1]"
    step: int | None               # Theta(1) from this step (0: init)
    rows: list[str]                # witness rows (index: why) over the solved axes
    entries: list[Entry] = field(default_factory=list)
    exact: bool = False            # the coefficient is exact (else a lower bound)
    cites: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    reason: str = ""               # why not certified (empty: certified)
    intervals: list[tuple] = field(default_factory=list)   # computed interval per entry
    values: list[float] = field(default_factory=list)      # float value per entry at POINT

    @property
    def certified(self) -> bool:
        return not self.reason


def _op_of(graph: Graph, param: str) -> Op:
    return next(op for op in graph.ops if op.param is not None and op.param.name == param)


def _transform(optimizer, op: Op, graph: Graph) -> str | Unavailable:
    """The first-step coefficient family of the transform the parameter's updates run (the optimizer's own
    `transform_for`, so e.g. Muon's vectors run its vector rule, Adam): its declared `calculus.StepForm`. Other
    transforms and constrained (manifold) parameters have none."""
    from ..param_geometry import param_geometry     # lazy: the calculus imports the claims
    param = op.param
    geometry = param_geometry(graph)[param.name]
    transform = optimizer.transform_for(param, geometry)
    if optimizer.manifold_for(param, geometry) is None and transform.step_form is not None:
        return transform.step_form
    return Unavailable(f"no first-step coefficient for transform {transform!r} of parameter {param.name}")


def _norm_input_reading(x):
    """The reading of x_hat, the normalised input of a norm op (what its gain multiplies): ms = ms(x) / (ms(x) +
    eps_norm) (`rms_norm_output`), a centred Gaussian coordinate if x is."""
    if isinstance(x, Unavailable):
        return x
    m = _norm_ratio(x)
    return m if isinstance(m, Unavailable) else _reading(m, C(1), "gaussian" if x.law == "gaussian" else "other",
                                                         x.cites + ("rms_norm_output",), x.assumptions)


def _averaged_input(x: Reading, averaging: Averaging) -> Reading:
    """The reading of x_bar_h = sum_j p_hj x_j over the K positions of one weight row h (`Averaging`): ms(x) / K <=
    ms(x_bar_h) <= ms_hi(x) for any weights, uniformly over h; centred Gaussian if x is (`Averaging.law`, for E|x_bar|)."""
    keys = Q(theta("keys"), averaging.keys)
    return _reading(x.ms * keys.inv(), x.ms_hi, "gaussian" if x.law == "gaussian" else "other",
                    x.cites + (averaging.energy_claim.name,), x.assumptions + (averaging.correlation,))


def _pairing(eta: Q, fan: Q, k: Q, a_delta: Q, a_x: Q, nz: Q, eps: Q | None, b_delta: Q) -> Q | Unavailable:
    """The Adam step-1 bound P (s / (s + nz eps))^2, P = eta^2 fan^2 s^2 / B_d (module docstring); increasing in s,
    decreasing in nz. Unavailable where nz eps dominates s (the step is not at s's scale) or the exponents are
    incomparable."""
    s = k * a_delta * a_x
    damp = None if eps is None else nz * eps
    p = eta.sq() * fan.sq() * s.sq() * b_delta.inv()
    if damp is not None and (damp.x == s.x or _depth_only_dominated(damp.x, s.x)):
        # 1 / (1/P + 2 r / P + r^2 / P), r = damp / s lifted to its supremum over depth: each term a product whose shared
        # factors cancel, all decreasing in s (P (1 + r)^-2 would decorrelate P's and r's dependence on the same constants)
        r = (damp if damp.x == s.x else _at_depth_floor(damp, s.x)) * s.inv()
        q = p.inv()
        return Q(inv(add(add(q.e, mul(lit(2), r.e, q.e)), mul(r.e, r.e, q.e))), p.x)
    if damp is None or _dominated(damp.x, s.x):
        return p
    if _dominated(s.x, damp.x):
        return Unavailable(f"Adam's eps ({damp.x}) dominates the gradient entries ({s.x}): the step is not sign-like")
    return Unavailable(f"Adam's eps ({damp.x}) and the gradient entries ({s.x}) have incomparable exponents: neither "
                       "dominates over the whole limit")


def _update_coefficient(op: Op, cfg: Config, fwd, bwd, optimizer, t: Target) -> None:
    p = op.param.name
    if (zero := _zero(op)) is not None:
        t.reason = zero.reason
        return
    delta = bwd.get(op.output.name)
    if delta is None or isinstance(delta, Unavailable):
        t.reason = f"gradient of {op.output.name}: " + (delta.reason if delta is not None else "not reached")
        return
    kind = _transform(optimizer, op, cfg.graph)
    if isinstance(kind, Unavailable):
        t.reason = kind.reason
        return
    eta, k, eps = cfg.lr(p), cfg.use(op), cfg.eps(p)
    averaging = delta.averaged
    if op.kind == "linear":
        x = fwd[op.inputs[0].name]
        if averaging is not None and isinstance(x, Reading):
            x = _averaged_input(x, averaging)
        fan_in, fan_out = cfg.size(op.inputs[0].dims), cfg.size(op.output.dims)
    elif op.kind == "norm" and averaging is not None:
        t.reason = f"{p}: a norm gain feeding the averaged input of {averaging.producer} (no averaged-input reading)"
        return
    elif op.kind == "bias":
        x, fan_in, fan_out = None, C(1), cfg.size(op.output.dims)
    elif op.kind == "norm":
        x = _norm_input_reading(fwd[op.inputs[0].name])
        fan_in, fan_out = C(1), cfg.size(op.output.dims)
    else:
        t.reason = f"no update coefficient for op kind {op.kind!r}"
        return
    if isinstance(x, Unavailable):
        t.reason = f"input of {p}: {x.reason}"
        return
    readings = [delta] + ([x] if x is not None else [])
    cites, assumptions = _merge(*readings)
    side = []
    for reading in readings:
        for depth_side in reading.depth_sides:
            side.append(Entry(f"{t.target} side: depth reverse-triangle bracket > 0 for every depth ratio "
                              f"N >= L0 = {reading.depth_min}", depth_side.e, side=True))
    if kind == "sgd" and op.kind in ("linear", "bias"):
        coef = eta.sq() * k.sq().sq() * delta.ms
        if x is not None:
            coef = coef * (fan_in * x.ms).sq()
        exact = all(r.exact for r in readings)
        cites += ("first_step_descent", "sgd_pairing")
    elif kind == "sgd" and op.kind == "norm":
        coef = eta.sq() * k.sq().sq() * delta.ms * x.ms.sq()
        exact = False
        cites += ("sgd_pairing", "gain_sgd_step")
        assumptions += ("norm_gain_independence",)
    elif kind == "adam":
        a_x = C(1) if x is None else x.abs
        if delta.abs is None or delta.ms_hi is None or a_x is None:
            t.reason = f"{p}: the Adam bound needs E|delta|, an upper bound on ms(delta) and E|x| (not available)"
            return
        nz = delta.nonzero * (C(1) if x is None else x.nonzero)
        coef = _pairing(eta, fan_in, k, delta.abs, a_x, nz, eps, delta.ms_hi)
        if isinstance(coef, Unavailable):
            t.reason = f"{p}: {coef.reason}"
            return
        exact = False
        cites += delta.abs_cites + (() if x is None else x.abs_cites) + ("first_step_descent", "adam_first_step_pairing")
        if averaging is not None and x is not None and x.law == "gaussian":
            assumptions += (averaging.law,)
    elif kind == "muon" and op.kind == "linear" and averaging is not None and averaging.rows:
        t.reason = (f"{p}: Muon on the gradient of the averaged input of {averaging.producer}: a sum of one rank-one "
                    f"term per row of the {averaging.weights} (rank up to the rows), not the rank-one gradient of the "
                    "Newton-Schulz reading")
        return
    elif kind == "muon" and op.kind == "linear":
        s = Q(theta("ns_gain"))
        coef = k.sq() * eta.sq() * s.sq() * fan_in * x.ms * fan_out.inv()
        norm_g = (k.sq() * fan_out * delta.ms * fan_in * x.ms).sqrt()
        if eps is not None:
            if norm_g.x == eps.x and _mixture(delta):
                t.reason = (f"{p}: Muon's eps is the size of ||G||_F, a random scale at Theta(1) logits: the band "
                            "hypothesis holds on average only")
                return
            if norm_g.x == eps.x:
                side.append(Entry(f"{t.target} side: (1 - {NS_DELTA}) ||G||_F - {NS_DELTA} eps > 0 "
                                  "(Newton-Schulz band hypothesis)",
                                  sub(mul(lit(1 - NS_DELTA), norm_g.e), mul(lit(NS_DELTA), eps.e)), side=True))
            elif not _dominated(eps.x, norm_g.x):
                t.reason = f"{p}: Muon's eps ({eps.x}) dominates ||G||_F ({norm_g.x}): the band claim does not apply"
                return
        exact = x.exact and delta.exact
        cites += ("newton_schulz_spectral", "newton_schulz_band", "orthogonal_pairing")
    else:
        t.reason = f"{p}: no first-step coefficient for {kind} on a {op.kind} op"
        return
    if coef.x != Mono():
        t.reason = f"{p}: coefficient exponent {coef.x} != 0 (reading inconsistent with the stability row)"
        return
    what = {"linear": f"change of {op.output.name} = k dW x", "bias": f"change of {op.output.name} = k db",
            "norm": f"change of {op.output.name} = k dg * x_hat"}[op.kind]
    if averaging is not None and op.kind == "linear":
        what = (f"change of {averaging.producer} at fixed {averaging.weights} = k dW x_bar, x_bar = sum_j p_j "
                f"{op.inputs[0].name}_j; at most the largest change of {op.output.name} over the visible {averaging.positions}")
    t.entries = [Entry(f"{t.target}: ms({what}) at step 1, {'exact' if exact else 'lower bound'}", coef.e)] + side
    t.exact, t.cites, t.assumptions = exact, _unique(cites), _unique(assumptions + ("one_sample_one_position",))



# ----- a readout of a shifted layer (the init constant of a readout that binds through its input's own change) ---------

# A readout y = W h (W: random init, one sample, one loss position) reads a change of its input h that a parameter
# update of an elementwise source (a bias or a norm gain; the "shared" change) shifts: h_j = F(s_j), s_j -> s_j + k ds_j,
# the update of the source's parameter from the gradient g_j = k F'(s_j) x_j u_j (u = W^T delta, the gradient of h;
# x_j = 1 for a bias, x_hat_j for a gain). The row 'term of Dlocal[W]' (the shared change rotated by the init weight W
# into the output) is then the sum T_i = sum_j W_ij G_j, G_j = F(s_j + k ds_j) - F(s_j). W_ij and u_j are jointly
# Gaussian (u_j = sum_i' W_i'j delta_i'), independent of s_j and x_j (W is independent of the forward weights), so
# E[W_ij G_j] = (s^2 delta_i / E u^2) E[u G] (Gaussian regression) and T_i has the coherent mean n E[W_ij G_j] over its
# n summands. Its mean square is at least the mean's square (Jensen) and equals it when the incoherent part (n s^2 E G^2)
# vanishes:
#     ms(T) >= n^2 s^4 ms(delta) (E[u G] / E[u^2])^2        (mean over the output coordinates, delta the loss gradient)
# E[u G] by the optimizer's first step and F (c = eta k^2, psi(g) = g / (|g| + eps), P an orthant probability):
#   * SGD, F = identity:  G = -c x^2 u:                       E[u G] = -c ms(x) E u^2   (exact)
#   * SGD, F = relu, bias: G = -1[s > 0] min(c u, s):         E[u G] = -c E u^2 P,  P = P(Z1 > 0, Z2 > 0) = 1/4 +
#     arctan(sqrt(v) / (c sqrt(E u^2))) / (2 pi), v = E s^2 (correlation rho = sqrt(v / (v + c^2 E u^2)); polar
#     coordinates in (s / sqrt(v), c u / (c sqrt(E u^2))))  (exact)
#   * Adam, F = identity: the update is -eta psi(g), g = k x u, so u G = -eta g psi(g) and g psi(g) >= |g| - eps:
#     -E[u G] >= eta (k E|x| E|u| - eps)  (a lower bound)
#   * Adam, F = relu, bias: G = -1[s > 0] min(m, s), m = k eta psi(g) has the sign of u, so u G <= 0 and -E[u G] >=
#     E[|u| K(u)], K(u) = E_s[1[s > 0] min(|m|, s)] (u > 0) or |m| / 2 (u < 0), both >= H(|m|), H(m) =
#     E[1[s > 0] min(m, s)], nondecreasing in m; |m| >= k eta / 2 when |u| >= eps / k; so -E[u G] >= H(L) (k E|u| - eps) / k
#     for any L <= k eta / 2 (the box's lower end), and H(L) >= L P(s >= L) = L (1 - Phi(L / sqrt(v))) (a lower bound)
#   * Adam, F = tanh or sigmoid (increasing), bias: s -> s - sign(u) m, m = k eta |psi(g)|, g = k F'(s) u, so G has the
#     sign of -u and -E[u G] = E[|u| |G|]. |G| is nondecreasing in m (F increasing) and, by Taylor (S2 >= sup |F''|),
#     |G| >= min(m, L) (F'(s) - L S2 / 2)_+ for any L <= k eta / 2 (the box's lower end); m >= L where |g| >= eps.
#     With s independent of u: -E[u G] >= L E[|u| 1[|g| >= eps] b(s)], b = F' - L S2 / 2, and 1[|g| < eps] |u| b_+ <=
#     eps / k (b_+ <= F'), E b >= E F'^2 / sup F' - L S2 / 2 (F'^2 <= sup F' F'): so
#     -E[u G] >= L (k E|u| (E[F'(s)^2] / sup F' - L S2 / 2) - eps) / k, E[F'(s)^2] a Gaussian-moment atom (tanh_d,
#     sigmoid_d).
#   * SiLU or exact GELU under SGD: Gaussian integration by parts in u gives
#       -E[u G] = c E[u^2] E[F'(s) F'(s - c F'(s) u)] >= c E[u^2] / 16
#     (the activation-specific bracket claim), uniformly for every c and both Gaussian variances, including zero.
#   * the other smooth cases (and SiLU / GELU under Adam), bias: G = F(s + d) - F(s), d the shift, Taylor
#     |G - F'(s) d| <= S2 d^2 / 2, so -u G >= -u F'(s) d - |u| S2 d^2 / 2 pointwise, s independent of u:
#       SGD: d = -c F'(s) u (c = eta k^2): -u F'(s) d = c F'(s)^2 u^2, d^2 = c^2 F'(s)^2 u^2, E|u|^3 = 2 sqrt(2/pi) (E u^2)^(3/2):
#         -E[u G] >= c E[F'(s)^2] E u^2 (1 - S2 sqrt(2/pi) c sqrt(E u^2))
#       Adam: d = -k eta psi(g), g = k F'(s) u, |psi| <= 1, -u F'(s) d = eta g psi(g) >= eta (|g| - eps) (`adam_step_lower`),
#         E|g| = k E|F'(s)| E|u|, E|F'| >= E F'^2 / sup |F'|:
#         -E[u G] >= eta (k E|u| (E[F'(s)^2] / sup |F'| - S2 k eta / 2) - eps)
#     both with E[F'(s)^2] a Gaussian-moment atom; the second factor must be positive (a certified side condition: small base
#     lr). The monotone derivation above is not needed for them; for a large step the sign of E[u G] is not controlled by
#     the first-order term (G can have the sign of u where the shifted point crosses a stationary point of F).
# Lean proves the Gaussian regression (`gaussian_regression`, with an independent variable), the Adam step bounds
# (`adam_step_lower`, `adam_step_half`) and the relu tail bound (`relu_shift_tail_lower`); the remaining steps (the
# first-step formulas and the pointwise monotone / Taylor reductions, Jensen, the identification of the network's weights
# with the lemmas' Gaussians) are assumptions of the certificate, validated numerically
# (tests/test_claims_coefficients.py); the Lean kernel certifies the arithmetic (the atoms, the enclosures).

# claims the readout formulas cite (Lean-proved, area Coefficients): the Gaussian regression E[X g(A, Y)] = Cov(X, Y) /
# Var Y E[Y g(A, Y)] (A independent); with Adam: g psi(g) >= |g| - eps (identity chain: `adam_step_lower`) or |psi| >= 1/2
# where |g| >= eps (relu, tanh, sigmoid: `adam_step_half`); with relu under Adam the tail H(L) >= L (1 - Phi(L / sqrt v))
READOUT_CITES = ("gaussian_regression",)
# assumptions: the readout's init weights and the forward pre-activations are independent centred Gaussians (the executed
# init, `gp_limit` for the forward ones), the sum's mean square is at least its mean's square (Jensen); delta's own come
# with its reading
READOUT_ASSUMPTIONS = ("init_independence", "readout_mean_lower_bound", "readout_term_noncancellation",
                       "one_sample_one_position")

# one line per named assumption, printed into every generated Lean file that uses it (so the file is self-contained)
ASSUMPTION_TEXT = {
    "init_independence": "the readout's init weights are iid centred Gaussian, independent of the forward weights; the "
                         "forward pre-activations / normalised inputs are independent of them (iid across units in the "
                         "width limit): the hypotheses of `gaussian_regression` hold for (W_ij, u_j) and A",
    "readout_mean_lower_bound": "ms(T) >= (E T)^2 (Jensen), E T_i = n E[W_ij G_j] by exchangeability over the n units in "
                                "the width limit; equality when the incoherent part n s^2 E G^2 vanishes",
    "readout_term_noncancellation": "the certified term is the source-only change (the bias / gain update alone) rotated "
                                    "through W(0), not the total change of the readout's input; its non-cancellation "
                                    "against the other changes (Dshared[h1], weight updates) is NOT certified",
    "relu_shift_lower_bound": "Adam on a relu bias: -E[uG] >= E[|u| K(u)], K >= H(|m|), H(m) = E[1[s>0] min(m,s)] "
                              "nondecreasing, |m| >= k eta / 2 where |g| >= eps (`adam_step_half`), L the box's lower end "
                              "of k eta / 2; the tail bound is `relu_shift_tail_lower`",
    "orthant_probability": "E[w min(w, a) 1[a > 0]] = tau^2 (1/4 + arctan(sqrt(v) / tau) / (2 pi)) for independent "
                           "a ~ N(0, v), w ~ N(0, tau^2) (orthant probability by polar coordinates; not proved in Lean)",
    "gp_limit": "the forward coordinates are Gaussian in the width limit (Gaussian-process / CLT reading)",
    "gradient_independence": "the backward use of a weight W (iid Gaussian init law) is independent of the gradient it "
                             "multiplies and of every quantity whose dependence on W is not recorded in "
                             "`Reading.occurrences`; for a fresh weight this is the product space of "
                             "`fresh_weight_conditioning` (W independent of the other contributions, the multiplier "
                             "and the downstream map). The backward W is the forward W, so in a real network this is "
                             "the Tensor Programs gradient-independence assumption, not exact: it can fail at Theta(1) "
                             "for a gradient built from W's own forward output (a loss on W y: the Z-dot term, a norm's "
                             "radial share; P39, `transpose_sandwich`, `radial_share_bound`)",
    "norm_gain_independence": "the gradient at a norm's output is independent of that norm's normalised input, "
                              "coordinate by coordinate (a width-limit reading: at finite width it depends on x_hat "
                              "through the later layers), and ms(delta), ms(x_hat) lower-bound every coordinate's "
                              "second moment (exchangeable coordinates): the hypotheses of `gain_sgd_step`",
    "vanishing_logits": "the logit scale tends to 0, so softmax tends to uniform and delta = p - onehot is deterministic",
    "vanishing_logit_lower_bound": "the logits' reading has a vanishing lower bound and no upper bound; their scale is "
                                   "taken to vanish (stated, not derived), so delta = p - onehot is deterministic as "
                                   "under vanishing_logits",
    "exchangeable_logits": "permuting the classes of the logits leaves the joint law of (logits, label) unchanged, the "
                           "hypothesis of `cross_entropy_exchangeable_gradient`: at init the readout weight is untied, "
                           "untransposed, with iid rows independent of its input and the data (checked on the graph), "
                           "its class biases unshared and zero or iid. The readings are averages over the classes, "
                           "and every gradient built from the loss gradient is a scale mixture: E|.| >= "
                           "sqrt(2 ms / pi) by the claim's l2 bound; Adam's pairing bound, jointly convex in E|delta| "
                           "and ms(delta), holds in expectation by Jensen; per-sample hypotheses (Muon's band, the "
                           "readout's regression) are refused",
    "one_sample_one_position": "one sample and one loss position: each weight's gradient is rank one",
    "value_independence": "values at different attended keys are uncorrelated at init",
    "attended_input_correlation": "a value projection's inputs at different visible keys have normalised inner "
                                  "products with a nonnegative limit (c / n -> 0 in `attention_average_energy`)",
    "attention_conditional_law": "given the probabilities, the inputs' coordinates at the visible keys are iid centred "
                                 "Gaussian across coordinates, uniformly over heads: E|x_bar| = sqrt(2 ms(x_bar) / pi)",
    "qk_independence": "the operands' enclosures bound the second moment of the query row and of the key row GIVEN the "
                       "block's input, for every input (not only on average), and each row's second-moment matrix given "
                       "the input is a multiple of the identity (query) / has the stated trace (key): the hypotheses of "
                       "`contract_init_forward` (conditional on the input, so the self score q = W_q x, k = W_k x is "
                       "covered; W_q, W_k independent of each other and of the input). The scalar second-moment "
                       "matrix is proved in Lean for Gaussian projections, with an RMS norm of uniform gain "
                       "(`qknorm_row_isotropy`) and RoPE (`rope_isotropy`); the per-input enclosures are not proved "
                       "for rows that do not come out of a norm, and the identification of the executed network "
                       "with the claim's product space (independent W_q, W_k, input) is a reading",
}


TAYLOR_OR_SUP = {**SUP_SECOND, **TAYLOR_SECOND}       # sup |phi''| of every activation the Taylor derivation covers


def _derivative_moment(fn: str, pre: Reading) -> tuple[Q, tuple[str, ...]]:
    """A lower bound of E[F'(s)^2], s the pre-activation (a centred Gaussian): the Gaussian-moment atom at its variance if
    that is exact at the Theta(1) scale, else (silu, gelu) the bracket that holds at every variance."""
    if pre.exact and pre.ms.x == Mono():
        return Q(gauss(act_lower.MOMENTS[fn][1], pre.ms.e)), ("act_gaussian_brackets",)
    claim, lo, _ = FLAT_DERIVATIVE[fn]
    return Q(lit(lo)), (claim, "act_gaussian_brackets")


def _readout_source(op: Op):
    """(the op whose own parameter update shifts a readout's input, the activations between it and the readout,
    nearest the source first), walking back through elementwise ops (activations, reshapes)."""
    chain: list[str] = []
    tensor = op.inputs[0]
    while tensor.producer is not None and tensor.producer.kind in ("act", "reshape"):
        if tensor.producer.kind == "act" and tensor.producer.attrs["fn"] != "identity":
            chain.insert(0, tensor.producer.attrs["fn"])
        tensor = tensor.producer.inputs[0]
    return tensor.producer, chain


def _readout_coefficient(op: Op, rows, cfg: Config, fwd, bwd, optimizer, onset, t: Target) -> None:
    """Entries of target ``t`` = the readout's init constant that binds through its input's shared change (see the
    derivation above); sets ``t.reason`` where a piece is not available."""
    from . import CLAIMS, shift_exp

    src, chain = _readout_source(op)
    if src is None or src.kind not in ("bias", "norm") or src.param is None:
        t.reason = f"readout {op.output.name}: the shifted input has no elementwise parameter source"
        return
    owners = {w.row.owner for w in rows if w.row.cls == "update"}
    if src.output.name not in owners:
        t.reason = f"readout {op.output.name}: the witness's update is not the update of {src.output.name}"
        return
    p = src.param.name
    t.step = onset.update.get(p)
    if t.step != 1:
        t.reason = f"first live step {t.step}: the coefficient at step >= 2 needs the training limit (not available)"
        return
    if op.attrs.get("transpose") or op.param.name not in cfg.d.params or cfg.d.params[op.param.name].sigma is None:
        t.reason = f"readout {op.output.name}: shared, transposed or zero-init weight"
        return
    u, delta = bwd.get(op.inputs[0].name), bwd.get(op.output.name)
    for name, r in (("gradient of the readout's input", u), ("loss gradient", delta)):
        if r is None or isinstance(r, Unavailable):
            t.reason = f"{name}: " + ("not reached" if r is None else r.reason)
            return
        if r.averaged is not None:
            t.reason = f"{name}: p_j u over the {r.averaged.positions} of {r.averaged.producer} (no per-key reading)"
            return
    if u.law != "gaussian" or u.ms_hi is None or u.abs is None:
        t.reason = f"gradient of {op.inputs[0].name}: needs a centred Gaussian with E|u| and an upper bound on E u^2"
        return
    if delta.law not in ("deterministic", "gaussian") or _mixture(delta):
        t.reason = (f"gradient of {op.output.name}: the readout's regression coefficient delta_i / |delta|^2 needs a "
                    "concentrated |delta| (a scale mixture at Theta(1) logits)")
        return
    pre = fwd[src.output.name]
    x = None if src.kind == "bias" else _norm_input_reading(fwd[src.inputs[0].name])
    if isinstance(pre, Unavailable) or isinstance(x, Unavailable):
        t.reason = f"source {src.output.name}: " + (pre if isinstance(pre, Unavailable) else x).reason
        return
    if src.kind == "bias" and cfg.d.params[p].sigma is not None:
        t.reason = f"{src.output.name}: random bias"
        return
    transform = _transform(optimizer, src, cfg.graph)
    if isinstance(transform, Unavailable):
        t.reason = transform.reason
        return
    fn = chain[0] if len(chain) == 1 else None
    smooth = fn in SUP_SECOND and transform == "adam"        # increasing F, Adam: |G| monotone in the step (first order)
    bracket_facts = ACTIVATIONS[fn].readout_bracket if fn in ACTIVATIONS else None
    bracket_claim_name = f"smooth_readout_bracket_{fn}" if bracket_facts is not None else None
    bracket_claim = CLAIMS.get(bracket_claim_name) if bracket_claim_name is not None else None
    if bracket_claim_name is not None and not isinstance(bracket_claim, Claim):
        raise ValueError(f"activation {fn!r}: unknown readout bracket claim {bracket_claim_name!r}")
    if bracket_claim is not None and bracket_claim.activation != fn:
        raise ValueError(f"activation {fn!r}: readout bracket claim {bracket_claim.name!r} proves "
                         f"activation {bracket_claim.activation!r}")
    bracket = bracket_claim is not None and transform == "sgd"
    if transform == "sgd" and fn in TAYLOR_SECOND and bracket_facts is None:
        t.reason = (f"readout {op.output.name} through {fn}: activation {fn!r} lacks proved uniform readout "
                    "bracket facts")
        return
    taylor = fn in {**SUP_SECOND, **TAYLOR_SECOND} and not (smooth or bracket)  # remaining smooth F: Taylor remainder
    if chain not in ([], ["relu"]) and not (smooth or bracket or taylor):
        t.reason = (f"readout {op.output.name} through {'+'.join(chain)}: E[u G] is a two-variable Gaussian integral of "
                    f"the shifted {chain[0]} with no bracketed closed form here: only relu (a Gaussian CDF / orthant "
                    "probability), the smooth activations tanh / sigmoid / silu / gelu (first order and a Taylor "
                    "remainder, small base lr) and the identity are covered")
        return
    if chain and (src.kind != "bias" or pre.law != "gaussian" or pre.ms.x != Mono()
                  or ((smooth or bracket or (taylor and fn not in FLAT_DERIVATIVE)) and not pre.exact)):
        t.reason = (f"readout {op.output.name} through {chain[0]}: needs a bias source with an exact-scale centred "
                    "Gaussian input")
        return
    if (zero := _zero(op) or _zero(src)) is not None:
        t.reason = zero.reason
        return
    eta, k, eps = cfg.lr(p), cfg.use(src), cfg.eps(p)
    s2, n = cfg.init(op).sq(), cfg.size(op.inputs[0].dims)
    cites, assumptions = _merge(*[r for r in (u, delta, pre, x) if r is not None and isinstance(r, Reading)])
    side = []
    ms_u = u.ms_hi
    if transform == "sgd":
        c = eta * k.sq()
        if chain == []:
            mean = c * (C(1) if x is None else x.ms) * ms_u                # c ms(x) E u^2
            exact = u.exact and (x is None or x.exact)
        elif bracket:
            mean = c * u.ms * Q(lit(bracket_claim.value("lower")))
            exact = False
            cites = cites + ("gaussian_stein", bracket_claim.name)
        elif taylor:
            # -E[u G] >= c E[F'(s)^2] (E u^2 - S2 sqrt(2/pi) c (E u^2)^(3/2)): the first-order term -u F'(s) d = c F'(s)^2 u^2
            # for d = -c F'(s) u, minus |u| S2 d^2 / 2 (Taylor), s independent of u, E|u|^3 = 2 sqrt(2/pi) (E u^2)^(3/2)
            moment, lower_cites = _derivative_moment(fn, pre)
            tau = c * ms_u.sqrt()                                            # c sqrt(E u^2)
            if tau.x != Mono():
                t.reason = f"the shift c u is not Theta(1) against its Taylor remainder (c sqrt(E u^2) scale {tau.x})"
                return
            bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS[fn]
            gaussian_abs = C(2).sqrt() * Q(inv(sqrt(PI)))
            factor = q_sub(C(1), C(bound.derivative_lipschitz) * gaussian_abs * tau)
            if factor is None:
                t.reason = f"the Taylor remainder of the shift is not comparable to its first-order term ({p})"
                return
            side.append(Entry(f"{t.target} side: 1 - S2 sqrt(2/pi) c sqrt(E u^2) > 0 (Taylor remainder below the "
                              "first-order term: small base lr)", factor.e, side=True))
            mean = shift_exp.sgd_expectation_bound(
                c=c, tau=ms_u.sqrt(), moment=moment,
                derivative_lipschitz=C(bound.derivative_lipschitz), gaussian_abs=gaussian_abs)
            exact = False
            cites = cites + lower_cites + ("smooth_shift_lower", ACTIVATION_DERIVATIVE_SUPS.name,
                                           "shift_sgd_expectation")
        else:
            ratio = pre.ms * (c.sq() * ms_u).inv()                           # v / (c^2 E u^2)
            if ratio.x != Mono():
                t.reason = f"the shift c u is not Theta(1) against the pre-activation (v / c^2 E u^2 scale {ratio.x})"
                return
            orthant = Q(add(lit(Fraction(1, 4)), mul(lit(Fraction(1, 2)), arctan(ratio.sqrt().e), inv(PI))))
            mean = c * ms_u * orthant
            exact = u.exact and pre.exact
            cites = cites + ("atom_arctan_enclosure",)
            assumptions = assumptions + ("orthant_probability",)
        cites = cites + ("first_step_descent", "sgd_pairing")
    elif transform == "adam":
        a_x = C(1) if x is None else x.abs
        if a_x is None:
            t.reason = f"{src.output.name}: the Adam bound needs E|x_hat|"
            return
        low = None
        if chain and not taylor:
            shift = k * eta
            if shift.x != Mono():
                t.reason = f"the update of {p} is not Theta(1) against the pre-activation (scale {shift.x})"
                return
            floor = interval(shift.e, box_of(thetas(shift.e)))
            low = floor[0] / 2 if floor is not None else Fraction(0)
            if low <= 0:
                t.reason = f"the update's size k eta / 2 has no positive lower end over the box ({floor})"
                return
            low = _round_out(low, up=False)
        if taylor:
            # -E[u G] >= eta (k E|u| (E F'(s)^2 / sup |F'| - S2 k eta / 2) - eps): G = F(s + d) - F(s), d = -k eta psi(g),
            # g = k F'(s) u; first order -u F'(s) d = eta g psi(g) >= eta (|g| - eps) (`adam_step_lower`), Taylor remainder
            # |u| S2 d^2 / 2 <= |u| S2 (k eta)^2 / 2 (|psi| <= 1), E|g| = k E|F'(s)| E|u|, E|F'| >= E F'^2 / sup |F'|
            moment, lower_cites = _derivative_moment(fn, pre)
            shift = k * eta
            if shift.x != Mono():
                t.reason = f"the update of {p} is not Theta(1) against the pre-activation (scale {shift.x})"
                return
            bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS[fn]
            factor = q_sub(moment * C(bound.derivative_sup).inv(),
                           C(bound.derivative_lipschitz) * shift.scale(Fraction(1, 2)))
            if factor is None:
                t.reason = f"the Taylor remainder of the shift is not comparable to its first-order term ({p})"
                return
            bracket = q_sub(k * u.abs * factor, C(0) if eps is None else eps)
            side.append(Entry(f"{t.target} side: E[F'(s)^2] / sup F' - S2 k eta / 2 > 0 (Taylor remainder below the "
                              "first-order term: small base lr)", factor.e, side=True))
            signal = k * u.abs * factor
            what_side = "k E|u| (E[F'(s)^2] / sup F' - S2 k eta / 2) - eps > 0 (Adam step 1 sign-like on the gradient entries)"
        elif smooth:
            # E F'(s) >= E F'(s)^2 / sup F' (the Gaussian-moment atom), and the Taylor term of the shift: see the
            # derivation above: -E[u G] >= L (k E|u| (E F'^2 / sup F' - L S2 / 2) - eps) / k
            sup1, s2nd = SUP_DERIVATIVE[chain[0]], SUP_SECOND[chain[0]]
            moment = Q(gauss(act_lower.MOMENTS[chain[0]][1], pre.ms.e))              # E F'(s)^2
            bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS[fn]
            factor = q_sub(moment * C(sup1).inv(), C(low) * C(s2nd).scale(Fraction(1, 2)))
            if factor is None:
                t.reason = f"the Taylor remainder of the shift is not comparable to its first-order term ({p})"
                return
            signal = k * u.abs * factor
            bracket = q_sub(signal, C(0) if eps is None else eps)
            what_side = "k E|u| (E[F'(s)^2] / sup F' - L S2 / 2) - eps > 0 (Adam step 1 sign-like where the entries matter)"
        else:
            signal = k * u.abs * a_x
            what_side = "k E|u| E|x| - eps > 0 (Adam step 1 sign-like on the gradient entries)"
        if not chain or not (taylor or smooth):
            bracket = signal if eps is None else q_sub(signal, eps)
        if bracket is None:
            t.reason = f"{p}: Adam's eps ({eps.x}) dominates the gradient entries: the step is not sign-like"
            return
        if eps is not None and bracket.x == eps.x:
            side.append(Entry(f"{t.target} side: {what_side}", bracket.e, side=True))
        exact = False
        if chain == []:
            mean = eta * bracket                                           # eta (k E|x| E|u| - eps)
        else:
            if taylor:
                mean = shift_exp.adam_expectation_bound(
                    k=k, eta=eta, eps=C(0) if eps is None else eps, tau=ms_u.sqrt(),
                    moment=moment, derivative_sup=C(bound.derivative_sup),
                    derivative_lipschitz=C(bound.derivative_lipschitz),
                    gaussian_abs=C(2).sqrt() * Q(inv(sqrt(PI))))
                cites = cites + lower_cites + ("smooth_shift_lower", ACTIVATION_DERIVATIVE_SUPS.name,
                                               "shift_adam_expectation")
            elif chain == ["relu"]:
                tail = Q(sub(ONE_E, cdf(mul(lit(low), inv(sqrt(pre.ms.e))))))    # P(s >= L), s ~ N(0, v), v >= pre.ms
                mean = Q(lit(low)) * tail * bracket * k.inv()
                cites = cites + ("normal_cdf_brackets", "relu_shift_tail_lower")
                assumptions = assumptions + ("relu_shift_lower_bound",)
            else:
                mean = shift_exp.monotone_expectation_bound(
                    k=k, eps=C(0) if eps is None else eps, tau=ms_u.sqrt(),
                    moment=moment, derivative_sup=C(bound.derivative_sup),
                    derivative_lipschitz=C(bound.derivative_lipschitz), selected_l=C(low),
                    gaussian_abs=C(2).sqrt() * Q(inv(sqrt(PI))))
                cites = cites + ("act_gaussian_brackets", ACTIVATION_DERIVATIVE_SUPS.name)
                cites = cites + ("shift_monotone_pointwise", "shift_monotone_expectation")
        cites = cites + ("first_step_descent", "adam_first_step_pairing") + u.abs_cites + (
            ("adam_step_lower",) if chain == [] or taylor else ("adam_step_half",))
    else:
        t.reason = f"{p}: no readout coefficient for {transform} on a {src.kind} source"
        return
    coef = (n * s2 * mean * ms_u.inv()).sq() * delta.ms
    if coef.x != Mono():
        t.reason = f"readout coefficient exponent {coef.x} != 0 (reading inconsistent with the stability row)"
        return
    # the incoherent part n s^2 E G^2 is negligible against the coherent mean^2 only where its exponent is negative
    exact = exact and _dominated((n * s2).x, Mono())
    what = f"change of {op.output.name} = W (F(s + k ds) - F(s)) through the update of {src.output.name}"
    t.entries = [Entry(f"{t.target}: ms({what}) at step 1, {'exact' if exact else 'lower bound'}", coef.e)] + side
    t.exact, t.cites = exact, _unique(cites + READOUT_CITES)
    t.assumptions = _unique(assumptions + READOUT_ASSUMPTIONS)
    t.rows = t.rows + [f"(readout of {src.output.name}'s update through {'+'.join(chain) or 'the identity'})"]


def _input_scale_requirement(row) -> bool:
    """A requirement row 'input of <op> must be O(1)' (a bounded-input activation or softmax): its term is the scale of the
    owner op's input."""
    return row.why.startswith("input of ") and row.why.endswith(" must be O(1)")


def _requirement_coefficient(required, cfg: Config, fwd, t: Target) -> None:
    """A multiplier that binds through requirement rows 'input of X must be O(1)' only is attained if each such input
    really reaches C N^0, C != 0 (the module's definition of attained): the coefficient is that input's init mean square."""
    graph = cfg.graph
    seen = []
    for w in required:
        owner = next(op for op in graph.ops if op.output.name == w.row.owner)
        tensor = owner.inputs[0]
        if tensor.name in seen:
            continue
        seen.append(tensor.name)
        r = fwd[tensor.name]
        if isinstance(r, Unavailable):
            t.reason = r.reason
            return
        if r.ms.x != Mono():
            t.reason = f"{tensor.name}: init scale exponent {r.ms.x} != 0"
            return
        t.entries.append(Entry(f"{t.target}: ms({tensor.name}) at init, {'exact' if r.exact else 'lower bound'}", r.ms.e))
        t.cites = _unique(t.cites + r.cites)
        t.assumptions = _unique(t.assumptions + r.assumptions)
    t.exact = False


def _init_coefficient(op: Op, fwd, t: Target) -> None:
    r = fwd[op.output.name]
    if isinstance(r, Unavailable):
        t.reason = r.reason
        return
    if r.ms.x != Mono():
        t.reason = f"{op.output.name}: init scale exponent {r.ms.x} != 0"
        return
    t.entries = [Entry(f"{t.target}: ms({op.output.name}) at init, {'exact' if r.exact else 'lower bound'}", r.ms.e)]
    t.exact, t.cites, t.assumptions = r.exact, _unique(r.cites), _unique(r.assumptions)


def _unique(xs) -> tuple[str, ...]:
    return tuple(dict.fromkeys(xs))


ALLOWED = {"sigma": {"init", "stability"}, "mu": {"init", "update", "stability"}}


def _is_readout(graph: Graph, param: str, rows) -> bool:
    """The witness of a parameter's init exponent is a readout of a shifted input: a local row of the parameter's own
    linear op (the shared change of its input rotated into its output by the random init weight), the update of the
    source, and init / stability rows only."""
    op = _op_of(graph, param)
    local = [w for w in rows if w.row.cls == "local"]
    return (op.kind == "linear" and bool(local) and all(w.row.owner == op.output.name for w in local)
            and all(w.row.cls in ("init", "stability", "update", "local") for w in rows))


def targets(derivation, rules, optimizer, reports, onset) -> list[Target]:
    """One `Target` per maximised parameter variable (sigma, mu) and derived multiplier (alpha) of the
    nondegeneracy report, with its coefficient entries or the reason it is not certified. A rule the derivation
    refuses (`Rule.refused`) certifies nothing: the readings every coefficient reads read each rule."""
    graph = derivation.graph
    refused = [f"{name}: {r.refused[0]}" for name, r in rules.items() if r.refused]
    cfg = Config(graph, derivation, rules)
    fwd = bwd = None
    if not refused:
        fwd = forward_readings(cfg)
        bwd = backward_readings(cfg, fwd)
    out = []
    for rep in reports:
        by_target: dict[str, list] = {}
        for key, rows in rep.witness.items():
            by_target.setdefault(key.split(" @ ")[0], []).extend(rows)
        for name, rows in by_target.items():
            kind = name.split("[", 1)[0]
            seen = []
            for w in rows:
                label = f"{w.row.index}: {w.row.why}"
                if label not in seen:
                    seen.append(label)
            t = Target(name, None, seen)
            if refused:
                t.reason = f"not derived: {refused[0]}"
                out.append(t)
                continue
            bad = [w for w in rows if w.row.cls not in ALLOWED.get(kind, set())]
            readout = kind == "sigma" and _is_readout(graph, rep.name, rows)
            if readout:
                bad = []
            required = [w for w in rows if w.row.cls == "requirement" and _input_scale_requirement(w.row)]
            others = [w for w in rows if w.row.cls not in ("stability", "init", "update", "requirement")]
            if kind == "alpha" and required and not others and len(required) == sum(
                    w.row.cls == "requirement" for w in rows):
                t.step = 0
                _requirement_coefficient(required, cfg, fwd, t)
            elif kind == "alpha":
                why = "; ".join(sorted({f"{w.row.cls} row '{w.row.why}'" + (f" ({w.row.assumption})"
                                                                          if w.row.assumption else "")
                                        for w in rows if w.row.cls not in ("stability", "init", "update")}))
                t.reason = f"multiplier: binds through {why}"
            elif bad:
                t.reason = "witness path binds through " + "; ".join(
                    sorted({f"{w.row.cls} row '{w.row.why}'" for w in bad}))
            else:
                op = _op_of(graph, rep.name)
                if readout:
                    _readout_coefficient(op, rows, cfg, fwd, bwd, optimizer, onset, t)
                elif kind == "sigma":
                    t.step = 0
                    _init_coefficient(op, fwd, t)
                else:
                    t.step = onset.update.get(rep.name)
                    if t.step != 1:
                        t.reason = (f"first live step {t.step}: the coefficient at step >= 2 needs the training "
                                    "limit (not available)")
                    else:
                        _update_coefficient(op, cfg, fwd, bwd, optimizer, t)
            out.append(t)
    return out


# =============================================================================================================
# Certificates
# =============================================================================================================

@dataclass
class Certificate:
    """Exact data of one derivation's coefficient certificate (field meanings as in Lean's
    `Coefficients.Certificate`): constants (names, box) and coefficients (label, expression with its sqrt
    enclosures, claimed enclosure)."""
    names: list[str]
    box: dict[str, tuple]
    coefs: list[tuple[str, Expr, tuple]]


def build(tgts: list[Target]) -> Certificate:
    """The certificate of the targets' entries; fills each target's intervals and float values, and turns a target
    whose interval contains 0 into "undetermined" (not certified, never forced)."""
    names: list[str] = []
    for t in tgts:
        for e in t.entries:
            thetas(e.expr, names)
    box = box_of(names)
    point = point_of(names)
    coefs = []
    for t in tgts:
        if not t.certified:
            continue
        done = []
        for e in t.entries:
            expr = annotate(e.expr, box)
            a = interval(expr, box)
            t.intervals.append(a)
            t.values.append(value(expr, point))
            if a is None or not _excludes_zero(a) or (e.side and a[0] <= 0):
                t.reason = (f"undetermined: the interval of '{e.label}' over the box is {a} (it contains 0, or a side "
                            "condition is not positive)")
                break
            done.append((e.label, expr, enclosure(a)))
        if t.certified:
            coefs += done
    return Certificate(names, box, coefs)


def verify(cert: Certificate) -> list[str]:
    """Problems with the certificate (empty: valid), in exact arithmetic as Lean's `Coefficients.check`."""
    problems = [f"box of {n} is empty" for n, (lo, hi) in cert.box.items() if lo > hi]
    for label, expr, bound in cert.coefs:
        a = interval(expr, cert.box)
        if a is None:
            problems.append(f"{label}: interval evaluation fails")
        elif not (bound[0] <= a[0] and a[1] <= bound[1]):
            problems.append(f"{label}: computed {a} not inside the claimed {bound}")
        elif not _excludes_zero(bound):
            problems.append(f"{label}: the claimed enclosure {bound} contains 0")
    return problems


# ----- certifying a derivation ------------------------------------------------------------------------------

@contextmanager
def boxes_override(overrides: dict | None):
    """The boxes of the given constant kinds (e.g. {"eta": (1/10**4, 1/4)}) replaced for the duration: a certificate that
    needs a smaller range of a constant than the default (a Taylor remainder below its first-order term needs a small base
    lr) says so in its box."""
    saved = {kind: BOXES[kind] for kind in (overrides or {})}
    BOXES.update({kind: (Fraction(lo), Fraction(hi)) for kind, (lo, hi) in (overrides or {}).items()})
    try:
        yield
    finally:
        BOXES.update(saved)


def certify_derivation(run, optimizer, gauge, eta_range=BOXES["eta"]):
    """Certify a derivation callable under an optimizer and gauge.

    eta_range declares the covered base-lr domain; every side condition must be certified positive on it.
    The callable is rerun because nondegeneracy records the solver's witness paths while deriving.
    """
    from .. import nondegeneracy as nd
    from ..parameterization import parameterize
    if not BOXES["eta"][0] <= Fraction(eta_range[0]) <= Fraction(eta_range[1]) <= BOXES["eta"][1]:
        # the trees are built (factors judged positive, `_positive`) over the default boxes
        raise ValueError(f"eta: base-lr range {eta_range} is not within the default box {BOXES['eta']}")
    derivation, onset, _, reports = nd.nondegeneracy(run)
    rules = parameterize(derivation, optimizer, gauge)
    tgts = targets(derivation, rules, optimizer, reports, onset)
    with boxes_override({"eta": eta_range}):
        for target in tgts:
            for entry in target.entries:
                if entry.side:
                    box = box_of(thetas(entry.expr))
                    bound = interval(annotate(entry.expr, box), box)
                    if bound is None or bound[0] <= 0:
                        raise ValueError(f"{target.target}: side condition '{entry.label}' is not certified positive "
                                         f"on eta range {BOXES['eta']}: interval {bound}")
        return derivation, tgts, build(tgts)


# ----- Lean rendering --------------------------------------------------------------------------------------------

def _lean_expr(e: Expr, index: dict[str, int]) -> str:
    kind = e[0]
    if kind == "lit":
        return f"(.lit {lean_q(e[1])})"
    if kind == "theta":
        return f"(.theta {index[e[1]]})"
    if kind == "pi":
        return ".pi"
    if kind in ("add", "mul"):
        return f"(.{kind} {_lean_expr(e[1], index)} {_lean_expr(e[2], index)})"
    if kind in ("neg", "inv"):
        return f"(.{kind} {_lean_expr(e[1], index)})"
    if kind == "sqrt":
        lo, hi = e[2]
        return f"(.atom .sqrt {_lean_expr(e[1], index)} ⟨{lean_q(lo)}, {lean_q(hi)}⟩)"
    if kind == "gauss":
        lo, hi = e[3]
        return (f"(.atom (.gauss .{act_lower.LEAN_MOMENT[e[1]]}) {_lean_expr(e[2], index)} "
                f"⟨{lean_q(lo)}, {lean_q(hi)}⟩)")
    if kind == "cdf":
        lo, hi = e[3]
        return f"(.atom (.cdf {e[1]}) {_lean_expr(e[2], index)} ⟨{lean_q(lo)}, {lean_q(hi)}⟩)"
    if kind == "arctan":
        lo, hi = e[2]
        return f"(.atom .arctan {_lean_expr(e[1], index)} ⟨{lean_q(lo)}, {lean_q(hi)}⟩)"
    raise ValueError(kind)


def _text(s: str) -> str:
    return re.sub(r'["\\]', "'", s)


def _comment(s: str) -> str:
    return re.sub(r"-/|/-", "_", s)


def render_lean_file(name: str, description: str, tgts: list[Target], cert: Certificate) -> str:
    """formal/TensorEngine/Proofs/Coefficients/<name>.lean for a certified derivation (``description``: how it is
    called), after verifying its certificate."""
    problems = verify(cert)
    if problems:
        raise ValueError(f"{name}: invalid coefficient certificate: {problems}")
    index = {n: i for i, n in enumerate(cert.names)}
    lines = ["/- GENERATED by `python -m tensor_engine.claims.coefficient_certificates --write`: coefficient",
             f"   certificate of {description}. Do not edit. -/",
             "import TensorEngine.Proofs.Coefficients.Check", "",
             f"namespace TensorEngine.Coefficients.{name}", "", "open TensorEngine.Coefficients", ""]
    used = []
    for t in tgts:
        if t.certified:
            used += [a for a in t.assumptions if a not in used]
    lines.append("/- Assumptions the certified coefficients are composed under (not proved in Lean):")
    for a in used:
        if a not in ASSUMPTION_TEXT:
            raise ValueError(f"{name}: no text for the assumption {a!r} (add it to ASSUMPTION_TEXT)")
        lines.append(f"    {a}: {_comment(ASSUMPTION_TEXT[a])}")
    lines.append("-/")
    lines.append("/-- Not certified (reason), recorded for the report:")
    for t in tgts:
        if not t.certified:
            lines.append(f"    {t.target}: {_comment(t.reason)}")
    lines.append("-/")
    lines += ["def certificate : Certificate where",
              "  names := [" + ", ".join(f'"{n}"' for n in cert.names) + "]",
              "  box := ["]
    for i, n in enumerate(cert.names):
        lo, hi = cert.box[n]
        lines.append(f"    ⟨{lean_q(lo)}, {lean_q(hi)}⟩{',' if i < len(cert.names) - 1 else ''}  -- {i}: {n}")
    lines.append("  ]")
    lines.append("  coefs := [")
    owners = [t for t in tgts if t.certified for _ in t.entries]       # the target of each coefficient, in order
    for i, (label, expr, (lo, hi)) in enumerate(cert.coefs):
        sep = "," if i < len(cert.coefs) - 1 else ""
        t = owners[i]
        if i == 0 or owners[i - 1] is not t:
            lines.append(f"    -- {t.target}: Theta(1) from step {t.step}; witness rows {', '.join(t.rows)}")
            lines.append(f"    --   claims: {', '.join(t.cites)}; assumptions: {', '.join(t.assumptions) or '-'}")
        lines.append(f'    ⟨"{_text(label)}",')
        lines.append(f"      {_lean_expr(expr, index)},")
        lines.append(f"      ⟨{lean_q(lo)}, {lean_q(hi)}⟩⟩{sep}")
    lines.append("  ]")
    lines += ["", "/-- Kernel evaluation of the exact interval checker on the certificate. -/",
              "theorem checks : check certificate = true := by decide +kernel", ""]
    if cert.coefs:
        _, expr, (lo, hi) = cert.coefs[0]
        e = _lean_expr(expr, index)
        width = hi - lo
        lines += [f"/-! Negative controls on the first coefficient (certified in [{lo}, {hi}]): a claimed enclosure that",
                  "   misses its interval, and one that contains 0, are rejected. -/",
                  "theorem rejects_wrong_bound :",
                  f'    check {{ certificate with coefs := [⟨"wrong bound", {e},',
                  f"      ⟨{lean_q(hi + width + 1)}, {lean_q(hi + 2 * width + 2)}⟩⟩] }} = false := by",
                  "  decide +kernel", "",
                  "theorem rejects_empty_box :",
                  "    check { certificate with box := certificate.box.set 0 ⟨1, 0⟩ } = false := by",
                  "  decide +kernel", "",
                  "theorem rejects_bound_with_zero :",
                  f'    check {{ certificate with coefs := [⟨"bound containing zero", {e},',
                  f"      ⟨{lean_q(-hi)}, {lean_q(hi)}⟩⟩] }} = false := by",
                  "  decide +kernel", ""]
    lines += [f"end TensorEngine.Coefficients.{name}", ""]
    return "\n".join(lines)


# ----- report ---------------------------------------------------------------------------------------------------

def format_report(name: str, tgts: list[Target], cert: Certificate) -> str:
    lines = [f"== {name}: {sum(t.certified for t in tgts)} of {len(tgts)} targets certified",
             "   box: " + ", ".join(f"{n} in [{float(lo):.3g}, {float(hi):.3g}]" for n, (lo, hi) in cert.box.items())]
    for t in tgts:
        if t.certified:
            main = t.intervals[0]
            lines.append(f"  {t.target}: Theta(1) from step {t.step}, C {'=' if t.exact else '>='} "
                         f"{t.values[0]:.4g} at the typical point, in [{float(main[0]):.3g}, {float(main[1]):.3g}] "
                         f"over the box" + (f"; {len(t.entries) - 1} side condition(s) positive"
                                            if len(t.entries) > 1 else ""))
            lines.append(f"      cites: {', '.join(t.cites)}" + (f"; assumptions: {', '.join(t.assumptions)}"
                                                                 if t.assumptions else ""))
        else:
            lines.append(f"  {t.target}: NOT certified: {t.reason}")
    return "\n".join(lines)


# The certified derivations need the reference models of tests/, so they live in tools/coefficient_certificates.py.
if __name__ == "__main__":   # CLI convenience (the command named in the generated files): runs the tool
    from tools.coefficient_certificates import main
    main()
