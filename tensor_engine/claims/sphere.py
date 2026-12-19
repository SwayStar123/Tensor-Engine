"""P496: pointwise transfer on tested directions. No reader infers the tests from homogeneity."""
from __future__ import annotations

from ..assumptions import (POWER_FLOOR, SPHERE_CHORD, SPHERE_DOMAIN, SPHERE_PROFILE_BOUNDS, SPHERE_SEPARATION,
                           SURVIVING_SHARE, TANGENTIAL_GAINS)
from .core import Bounds, Claim, F, LowerCredit, claim_exports

AREA = "Sphere"
LEAN_IMPORTS = ("TensorEngine.Proofs.Sphere.Defs",)
LEAN_OPENS = ("TensorEngine.Sphere", "scoped RealInnerProductSpace")
_USE = "degree-zero transfer (not yet read by rules)"
_SPACE = """∀ {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [hd_rms_space : FiniteDimensional ℝ E]
"""
_MAP = _SPACE + """  {Y : Type} [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [hd_rms_space : FiniteDimensional ℝ Y]
  (Ω : Set E) (F : E → Y) (a : ℝ) (hd_norm_scale : 0 < a) (hp_sphere_domain : Cone Ω)
"""
_POINT = _MAP + """  (hp_sphere_domain : Invariant Ω F) (x : E) (hp_sphere_domain : x ∈ Ω)
"""
_PAIR = _POINT + """  (y : E) (hp_sphere_domain : y ∈ Ω)
"""
_METRIC = "Finite-dimensional real inner-product spaces (RMS for arrays). "

SPHERE_VALUE = Claim(
    name="sphere_value",
    used_by=_USE,
    bounds=Bounds.EXACT,
    rests=(SPHERE_DOMAIN, SPHERE_PROFILE_BOUNDS),
    statement=_METRIC + (
        "On a nonzero cone, for fixed a > 0, degree zero iff F(x) = a Φ(U), U = x/‖x‖, Φ = F/a. "
        "At a tested direction with 0 < b ≤ ‖Φ(U)‖ ≤ B, MS(F(x)) = a²‖Φ(U)‖² lies in [(ab)²,(aB)²]."),
    terms=((("a", F(1)),),),
    lean_identity=_POINT + """  (b B : ℝ) (hp_sphere_profile_bounds : 0 < b)
  (hp_sphere_profile_bounds : b ≤ ‖profile a F (dir x)‖ ∧ ‖profile a F (dir x)‖ ≤ B),
  F x = a • profile a F (dir x) ∧ ‖F x‖ ^ 2 = a ^ 2 * ‖profile a F (dir x)‖ ^ 2 ∧
  (a * b) ^ 2 ≤ ‖F x‖ ^ 2 ∧ ‖F x‖ ^ 2 ≤ (a * B) ^ 2
""",
    facts={"representation": _MAP.rstrip() + """,
  Invariant Ω F ↔ ∀ x ∈ Ω, F x = a • profile a F (dir x)
"""},
    lean_scaling="""∀ (N α : ℝ), 0 < N → (N ^ α) ^ 2 = (N ^ ({c0_a} * α)) ^ 2""",
)

SPHERE_CHANGE = Claim(
    name="sphere_change",
    used_by=_USE,
    bounds=Bounds.UPPER,
    rests=(SPHERE_DOMAIN, SPHERE_PROFILE_BOUNDS, SPHERE_CHORD),
    unattained="a profile can fold or be constant; a lower chord needs separation",
    statement=_METRIC + (
        "For two tested rays of a degree-zero map on a nonzero cone, Φ = F/a, a > 0, D the unit chord, "
        "‖Φ‖ ≤ B and profile chord bound J give ‖ΔF‖ ≤ a min(2B, JD) and its square. "
        "With α = 1 + ⟪x,y-x⟫/‖x‖² and t = ‖y-αx‖/‖x‖, t/(‖y‖/‖x‖) ≤ D; if α ≥ k > 0 then D ≤ t/k. "
        "A lower chord j gives ajD. For radii in [m,M], m ≥ 0, the exact squared change is the squared "
        "radius difference plus the product times D², hence ≥ m²D². A differentiable scalar profile A "
        "on units has chord bound L for A(u)u if endpoint |A| and every unit tangent speed are ≤ L. "
        "The scalar sandwich and guard also apply on nonzero projected endpoints in the inherited metric."),
    terms=((("a", F(1)),), (("a", F(1)), ("chord", F(1)))),
    counts=(),
    terms_kind="alternatives",
    lean_identity=_PAIR + """  (B J : ℝ) (hp_sphere_profile_bounds : ‖profile a F (dir x)‖ ≤ B)
  (hp_sphere_profile_bounds : ‖profile a F (dir y)‖ ≤ B) (hp_sphere_chord : 0 ≤ J)
  (hp_sphere_chord : ‖profile a F (dir y) - profile a F (dir x)‖ ≤ J * ‖dir y - dir x‖),
  let D := ‖dir y - dir x‖
  ‖F y - F x‖ ≤ a * min (2 * B) (J * D) ∧
  ‖F y - F x‖ ^ 2 ≤ a ^ 2 * min (4 * B ^ 2) (J ^ 2 * D ^ 2) ∧
  transverse x y / (‖y‖ / ‖x‖) ≤ D ∧
  ∀ k : ℝ, ∀ (hd_axial_guard : 0 < k) (hd_axial_guard : k ≤ axial x y),
    D ≤ transverse x y / k ∧ ‖F y - F x‖ ≤ a * min (2 * B) (J * (transverse x y / k))
""",
    lower=LowerCredit(
        conditions=(SPHERE_SEPARATION.name,),
        lean=_PAIR + """  (j : ℝ) (hp_sphere_separation : 0 < j)
  (hp_sphere_separation : j * ‖dir y - dir x‖ ≤ ‖profile a F (dir y) - profile a F (dir x)‖),
  a * (j * ‖dir y - dir x‖) ≤ ‖F y - F x‖
"""),
    facts={
        "scalar": _SPACE + """  (u v : E) (hp_sphere_domain : ‖u‖ = 1) (hp_sphere_domain : ‖v‖ = 1)
  (m M s p : ℝ) (hp_sphere_profile_bounds : 0 ≤ m)
  (hp_sphere_profile_bounds : m ≤ s ∧ s ≤ M) (hp_sphere_profile_bounds : m ≤ p ∧ p ≤ M),
  ‖p • v - s • u‖ ^ 2 = (p - s) ^ 2 + p * s * ‖v - u‖ ^ 2 ∧
  m * ‖v - u‖ ≤ ‖p • v - s • u‖ ∧ ‖p • v - s • u‖ ≤ 2 * M
""",
        "guarded": _SPACE + """  (x y : E) (hp_sphere_domain : x ≠ 0) (hp_sphere_domain : y ≠ 0)
  (k : ℝ) (hd_axial_guard : 0 < k) (hd_axial_guard : k ≤ axial x y)
  (m M s p L : ℝ) (hp_sphere_profile_bounds : 0 ≤ m)
  (hp_sphere_profile_bounds : m ≤ s ∧ s ≤ M) (hp_sphere_profile_bounds : m ≤ p ∧ p ≤ M)
  (hp_sphere_chord : 0 ≤ L)
  (hp_sphere_chord : ‖p • dir y - s • dir x‖ ≤ L * ‖dir y - dir x‖),
  (m * (transverse x y / (‖y‖ / ‖x‖))) ^ 2 ≤ ‖p • dir y - s • dir x‖ ^ 2 ∧
  ‖p • dir y - s • dir x‖ ^ 2 ≤ min ((2 * M) ^ 2) ((L * (transverse x y / k)) ^ 2)
""",
        "projected": _SPACE + """  (hd_projection : Submodule ℝ E) (hd_restricted_map : hd_projection → ℝ)
  (hp_sphere_domain : Gauge hd_restricted_map) (x y : E)
  (hp_sphere_domain : hd_projection.orthogonalProjectionOnto x ≠ 0)
  (hp_sphere_domain : hd_projection.orthogonalProjectionOnto y ≠ 0),
  let P := hd_projection.orthogonalProjectionOnto
  let q := hd_restricted_map
  let u := dir (P x)
  let v := dir (P y)
  let Z := lift hd_projection (radial q) y - lift hd_projection (radial q) x
  ‖Z‖ ^ 2 = ((q v)⁻¹ - (q u)⁻¹) ^ 2 + (q v)⁻¹ * (q u)⁻¹ * ‖v - u‖ ^ 2 ∧
  ∀ (m M L : ℝ) (hp_sphere_profile_bounds : 0 ≤ m)
    (hp_sphere_profile_bounds : m ≤ (q u)⁻¹ ∧ (q u)⁻¹ ≤ M)
    (hp_sphere_profile_bounds : m ≤ (q v)⁻¹ ∧ (q v)⁻¹ ≤ M)
    (hp_sphere_chord : ‖(q v)⁻¹ • v - (q u)⁻¹ • u‖ ≤ L * ‖v - u‖),
    m * ‖v - u‖ ≤ ‖Z‖ ∧ ‖Z‖ ≤ min (2 * M) (L * ‖v - u‖) ∧
    ∀ (k : ℝ) (hd_axial_guard : 0 < k) (hd_axial_guard : k ≤ axial (P x) (P y)),
      ‖v - u‖ ≤ transverse (P x) (P y) / k
""",
        "sharp": _SPACE + """  (A : E → ℝ) (u v : E) (hp_sphere_domain : ‖u‖ = 1) (hp_sphere_domain : ‖v‖ = 1)
  (L : ℝ) (hp_sphere_profile_bounds : |A u| ≤ L) (hp_sphere_profile_bounds : |A v| ≤ L)
  (hp_sphere_domain : ∀ y, ‖y‖ = 1 → DifferentiableAt ℝ A y)
  (hp_sphere_chord : ∀ y z, ‖y‖ = 1 → ‖z‖ = 1 → ⟪y, z⟫ = 0 →
    ‖fderiv ℝ (fun x => A x • x) y z‖ ≤ L),
  ‖A v • v - A u • u‖ ≤ L * ‖v - u‖
"""},
    lean_scaling="""∀ (N α D : ℝ), 1 ≤ N →
  min (N ^ α) (N ^ α * N ^ D) = N ^ min ({c0_a} * α) ({c1_a} * α + {c1_chord} * D)""",
)

_DIFF = _POINT + """  (hp_sphere_domain : IsOpen Ω)
  (hp_sphere_domain : DifferentiableAt ℝ (profile a F) (dir x))"""
_BACK = _DIFF + """
  (n m : ℕ) (hr_at_least_one_term : 0 < n) (hr_at_least_one_term : 0 < m)
  (g : Y) (b : E) (hd_coordinate_transpose : TransposeAt (fderiv ℝ F x) n m g b)
  (c C : ℝ) (hp_tangential_gains : 0 < c ∧ c ≤ C)
  (hp_tangential_gains : Gains (restricted (profile a F) (dir x)) c C)"""
_SCALAR = _SPACE + """  (q : E → ℝ) (x hd_log_gradient : E) (hp_sphere_domain : 0 < q x)
  (hp_sphere_domain : ∀ c : ℝ, 0 < c → q (c • x) = c * q x)
  (hp_sphere_domain : HasFDerivAt q (q x • innerSL ℝ hd_log_gradient) x)"""

SPHERE_BACKWARD = Claim(
    name="sphere_backward",
    used_by=_USE,
    bounds=Bounds.UPPER,
    rests=(SPHERE_DOMAIN, TANGENTIAL_GAINS),
    unattained="rank may be zero; a lower bound on all of g needs surviving share",
    statement=_METRIC + (
        "Degree zero on an open nonzero cone, Φ = F/a differentiable at U = x/‖x‖, a > 0. "
        "With T = DΦ(U) restricted to U-perp and i inclusion, DF = (a/‖x‖)Ti*, DF* = (a/‖x‖)iT*, orthogonal "
        "to x. Adjoint MS is (a/‖x‖)² times the sum of squared left singular coordinates weighted by squared "
        "singular values. Coordinate transpose b for RMS divisors n,m is (m/n)DF*g. With positive singular "
        "values in [c,C] and λ = ma/n, ‖b‖² is between (λc/‖x‖)² and (λC/‖x‖)² times the squared projection "
        "onto im T. Upper uses contraction; lower against all g requires surviving squared share δ. "
        "For x/q(x), positive degree-one gauge differentiable at x with log gradient w, ⟪w,x⟫ = 1; "
        "q times the derivative is I−xw*, transpose I−wx*, with gains between 1 and ‖x‖‖w‖ on w-perp "
        "for the transpose."),
    terms=((("a", F(1)), ("g", F(1)), ("x", F(-1)), ("outputs", F(1)), ("inputs", F(-1))),),
    counts=("inputs", "outputs"),
    lean_identity=_BACK + """,
  let T := restricted (profile a F) (dir x)
  let r := ((m : ℝ) / n) * (a / ‖x‖)
  b = ((m : ℝ) / n) • (fderiv ℝ F x).adjoint g ∧
  (r * c) ^ 2 * ‖projected T g‖ ^ 2 ≤ ‖b‖ ^ 2 ∧
  ‖b‖ ^ 2 ≤ (r * C) ^ 2 * ‖projected T g‖ ^ 2 ∧
  ‖b‖ ^ 2 ≤ (r * C) ^ 2 * ‖g‖ ^ 2
""",
    lower=LowerCredit(
        conditions=(SURVIVING_SHARE.name,),
        lean=_BACK + """
  (δ : ℝ) (hp_surviving_share : 0 < δ ∧ δ ≤ 1)
  (hp_surviving_share : δ * ‖g‖ ^ 2 ≤ ‖projected (restricted (profile a F) (dir x)) g‖ ^ 2),
  let r := (m : ℝ) / n * (a / ‖x‖)
  (r * c) ^ 2 * δ * ‖g‖ ^ 2 ≤ ‖b‖ ^ 2 ∧
  b = ((m : ℝ) / n) • (fderiv ℝ F x).adjoint g
"""),
    facts={
        "transfer": _DIFF + """,
  let T := restricted (profile a F) (dir x)
  HasFDerivAt F ((a / ‖x‖) • T.comp (tangent (dir x)).orthogonalProjectionOnto) x ∧
  ∀ g, (fderiv ℝ F x).adjoint g = (a / ‖x‖) • ((T.adjoint g : tangent (dir x)) : E) ∧
    ⟪x, (fderiv ℝ F x).adjoint g⟫ = 0
""",
        "spectral": _DIFF + """,
  let T := restricted (profile a F) (dir x)
  ∃ (l : OrthonormalBasis (Fin (Module.finrank ℝ Y)) ℝ Y) (t : Fin (Module.finrank ℝ Y) → ℝ),
    (∀ i, 0 ≤ t i ∧ T (T.adjoint (l i)) = t i • l i) ∧
    ∀ g, ‖(fderiv ℝ F x).adjoint g‖ ^ 2 = (a / ‖x‖) ^ 2 * ∑ i, t i * ⟪l i, g⟫ ^ 2
""",
        "scalar": _SCALAR + """,
  let w := hd_log_gradient
  ⟪w, x⟫ = 1 ∧ DifferentiableAt ℝ (radial q) x ∧
  (∀ v, fderiv ℝ (radial q) x v = (q x)⁻¹ • tilt 1 x w v) ∧
  (∀ g, (fderiv ℝ (radial q) x).adjoint g = (q x)⁻¹ • tilt 1 w x g) ∧
  ∀ g, ‖remove w g‖ ≤ ‖tilt 1 w x g‖ ∧ ‖tilt 1 w x g‖ ≤ ‖w‖ * ‖x‖ * ‖remove w g‖
"""},
    lean_scaling="""∀ (N α γ ξ μ ν : ℝ), 0 < N →
  (N ^ α * N ^ γ / N ^ ξ * N ^ μ / N ^ ν) ^ 2 =
    (N ^ ({c0_a} * α + {c0_g} * γ + {c0_x} * ξ + {c0_outputs} * μ + {c0_inputs} * ν)) ^ 2""",
)

_FLOOR = _SPACE + """  (q : E → ℝ) (hp_power_floor : Gauge q) (d ε : ℝ)
  (hp_power_floor : 0 < d) (hp_power_floor : 0 < ε)"""
_ENDS = _FLOOR + """
  (x y : E) (M G : ℝ) (hp_power_floor : ∀ z, ‖radial q z‖ ≤ M)
  (hp_power_floor : 0 < G) (hp_power_floor : ∀ u v, q v - q u ≤ G * ‖v - u‖)
  (hp_power_floor : q x ≤ q y)"""
_FLOOR_DIFF = _FLOOR + """
  (x w : E) (hp_power_floor : x ≠ 0) (hp_power_floor : HasFDerivAt q (q x • innerSL ℝ w) x)"""
_FLOOR_LETS = """
  let s := q x
  let t := weight d ε s
  let r := rate d ε s
  let k := ‖w‖ * ‖x‖
  let A := fderiv ℝ (floored q d ε) x
"""

FLOORED_STATISTIC = Claim(
    name="floored_statistic",
    used_by=_USE,
    bounds=Bounds.EXACT,
    rests=(POWER_FLOOR,),
    statement=_METRIC + (
        "Positive degree-one gauge q (zero at zero), S = q^d, d,ε > 0. For x ≠ 0, t = S/(S+ε), h = t^(1/d), "
        "ℓ = (1−t)^(1/d), f = x/q, R = ε^(−1/d), Z = (S+ε)^(−1/d)x = hf = ℓRx, including both MS identities. "
        "1−h and 1−ℓ are bounded by min(1,z/d) for z = ε/S and S/ε respectively; squared-factor errors use 2z/d. "
        "The minimum of the high reference ‖f‖ and low R‖x‖ (rate R) is attained within 2^(−1/d), exact factor at "
        "crossover. The derivative at zero is RI for q continuous there. Off zero with log gradient w it is "
        "r(I−txw*), r = (S+ε)^(−1/d), radial multiplier 1−t. The facts give scaling, projected and singular "
        "backward bounds (with the one-dimensional exception), matched high/low derivative errors and, "
        "with gauge Lipschitz G and ‖f‖ ≤ M, "
        "ordered endpoint change bounds through crossover. Angular bounds additionally test the two directions."),
    terms=((("reference", F(1)),), (("rate", F(1)), ("x", F(1)))),
    counts=(),
    terms_kind="alternatives",
    lean_identity=_FLOOR + """
  (x : E) (hp_power_floor : x ≠ 0),
  let S := q x ^ d
  let t := weight d ε (q x)
  let h := t ^ d⁻¹
  let l := (1 - t) ^ d⁻¹
  let R := ε ^ (-d⁻¹)
  let Z := floored q d ε x
  Z = h • radial q x ∧ Z = (l * R) • x ∧
  ‖Z‖ ^ 2 = h ^ 2 * ‖radial q x‖ ^ 2 ∧ ‖Z‖ ^ 2 = (l * R) ^ 2 * ‖x‖ ^ 2 ∧
  (2 : ℝ) ^ (-d⁻¹) * min ‖radial q x‖ (R * ‖x‖) ≤ ‖Z‖ ∧
  ‖Z‖ ≤ min ‖radial q x‖ (R * ‖x‖) ∧
  0 < h ∧ h ≤ 1 ∧ 0 < l ∧ l ≤ 1 ∧
  1 - h ≤ min 1 (ε / S / d) ∧ 1 - l ≤ min 1 (S / ε / d) ∧
  1 - h ^ 2 ≤ min 1 (2 * (ε / S) / d) ∧ 1 - l ^ 2 ≤ min 1 (2 * (S / ε) / d) ∧
  (∀ (hp_power_floor : ε ≤ S), (2 : ℝ) ^ (-d⁻¹) ≤ h) ∧
  (∀ (hp_power_floor : S ≤ ε), (2 : ℝ) ^ (-d⁻¹) ≤ l) ∧
  (∀ (hp_power_floor : S = ε), h = (2 : ℝ) ^ (-d⁻¹) ∧ l = h) ∧
  ∀ (a b : ℝ) (hp_power_floor : a * ε ≤ S) (hp_power_floor : S ≤ b * ε)
    (hp_power_floor : 0 < a),
    (a / (1 + a)) ^ d⁻¹ ≤ h ∧ h ≤ (b / (1 + b)) ^ d⁻¹ ∧ decay d b ≤ l ∧ l ≤ decay d a
""",
    lean_scaling="""∀ (N α r ξ : ℝ), 1 ≤ N →
  min (N ^ α) (N ^ r * N ^ ξ) = N ^ min ({c0_reference} * α) ({c1_rate} * r + {c1_x} * ξ)""",
    facts={
        "zero": _FLOOR + """
  (hp_power_floor : ContinuousAt q 0),
  floored q d ε 0 = 0 ∧ HasFDerivAt (floored q d ε) (ε ^ (-d⁻¹) • ContinuousLinearMap.id ℝ E) 0
""",
        "dilation": _FLOOR + """
  (c : ℝ) (hd_positive_rescaling : 0 < c) (x : E) (hp_power_floor : x ≠ 0),
  floored q d ε (c • x) = floored q d (ε / c ^ d) x ∧
  floored q d (c ^ d * ε) (c • x) = floored q d ε x ∧
  ‖floored q d ε (c • x) - floored q d ε x‖ ≤
    ε / (q x ^ d) / d * |c ^ (-d) - 1| * ‖radial q x‖
""",
        "derivative_dilation": _FLOOR + """
  (c : ℝ) (hd_positive_rescaling : 0 < c) (x : E)
  (hp_power_floor : DifferentiableAt ℝ (floored q d ε) (c • x)),
  fderiv ℝ (floored q d ε) (c • x) = c⁻¹ • fderiv ℝ (floored q d (ε / c ^ d)) x
""",
        "differential": _FLOOR_DIFF + "," + _FLOOR_LETS + """  ⟪w, x⟫ = 1 ∧ DifferentiableAt ℝ (floored q d ε) x ∧
  (∀ v, A v = r • tilt t x w v) ∧ A x = (1 - t) • floored q d ε x ∧
  A.adjoint w = (r * (1 - t)) • w ∧
  ∀ g, A.adjoint g = r • tilt t w x g ∧ ⟪x, A.adjoint g⟫ = (1 - t) * ⟪floored q d ε x, g⟫ ∧
    ‖A.adjoint g - (fderiv ℝ (radial q) x).adjoint g‖ ≤ s⁻¹ * k * (1 + d⁻¹) * (ε / s ^ d) * ‖g‖ ∧
    ‖A.adjoint g - ε ^ (-d⁻¹) • g‖ ≤ ε ^ (-d⁻¹) * (d⁻¹ + k) * (s ^ d / ε) * ‖g‖
""",
        "gains": _FLOOR_DIFF + "," + _FLOOR_LETS + """  let u := extreme t k
  1 ≤ u ∧ u ≤ 1 - t + t * k ∧ u * (u - t * k) = 1 - t ∧
  (∀ g, r * max ‖remove w g‖ ((u - t * k) * ‖g‖) ≤ ‖A.adjoint g‖ ∧
    ‖A.adjoint g‖ ≤ r * (u * ‖g‖)) ∧
  (∀ (hp_power_floor : 2 ≤ Module.finrank ℝ E),
    (∃ g : E, g ≠ 0 ∧ ‖A.adjoint g‖ = r * (u * ‖g‖)) ∧
    (∃ g : E, g ≠ 0 ∧ ‖A.adjoint g‖ = r * ((u - t * k) * ‖g‖))) ∧
  (∀ (hp_power_floor : Module.finrank ℝ E ≤ 1) (g : E), A.adjoint g = (r * (1 - t)) • g) ∧
  ∀ (K b : ℝ) (hp_power_floor : k ≤ K) (hp_power_floor : s ^ d ≤ b * ε) (g : E),
    ε ^ (-d⁻¹) / (K * (1 + b) ^ (1 + d⁻¹)) * ‖g‖ ≤ ‖A.adjoint g‖ ∧
    ‖A.adjoint g‖ ≤ ε ^ (-d⁻¹) * K * ‖g‖
""",
        "orthogonal": _FLOOR + """
  (x : E) (hp_power_floor : x ≠ 0)
  (hp_power_floor : HasFDerivAt q (q x • innerSL ℝ ((‖x‖ ^ 2)⁻¹ • x)) x) (g : E),
  let t := weight d ε (q x)
  ‖(fderiv ℝ (floored q d ε) x).adjoint g‖ ^ 2 = rate d ε (q x) ^ 2 *
    (‖remove x g‖ ^ 2 + (1 - t) ^ 2 * (⟪x, g⟫ ^ 2 / ‖x‖ ^ 2))
""",
        "endpoints": _ENDS + """,
  let p := q y
  let l := ‖y - x‖
  let Z := floored q d ε y - floored q d ε x
  let R := rate d ε p
  let C := M * G
  let v := p ^ d / ε
  let t := weight d ε p
  let r := ε ^ (-d⁻¹)
  damp d ε p - damp d ε (q x) ≤ G * ‖Z‖ ∧
  R / (1 + C * v) * l ≤ ‖Z‖ ∧ ‖Z‖ ≤ min (2 * M) (R * (1 + C * t) * l) ∧
  ‖Z - r • (y - x)‖ ≤ r * (1 - decay d v + C * decay d v * t) * l ∧
  r * (1 - decay d v + C * decay d v * t) * l ≤ r * (d⁻¹ + C) * v * l ∧
  ∀ (b : ℝ) (hp_power_floor : v ≤ b), r * decay d b / (1 + C * b) * l ≤ ‖Z‖ ∧
    ‖Z‖ ≤ r * (1 + C * (b / (1 + b))) * l
""",
        "angular": _ENDS + """
  (hp_power_floor : x ≠ 0) (hp_power_floor : y ≠ 0) (m L : ℝ) (hp_power_floor : 0 ≤ m)
  (hp_power_floor : m ≤ (q (dir x))⁻¹) (hp_power_floor : m ≤ (q (dir y))⁻¹)
  (hp_power_floor : ‖radial q y - radial q x‖ ≤ L * ‖dir y - dir x‖),
  let p := q y
  let s := q x
  let a := (q (dir x))⁻¹
  let b := (q (dir y))⁻¹
  let D := ‖dir y - dir x‖
  let Z := floored q d ε y - floored q d ε x
  let F := radial q y - radial q x
  let P := damp d ε p
  let S := damp d ε s
  let H := P - S
  let u := ε / s ^ d
  ‖Z‖ ^ 2 = (P * b - S * a) ^ 2 + P * S * a * b * D ^ 2 ∧
  max (m * Real.sqrt (P * S) * D) (H / G) ≤ ‖Z‖ ∧
  ‖Z‖ ≤ P * (L * D) + M * H ∧
  ‖Z - F‖ ≤ u / d * ‖F‖ + M * (u * max 1 d⁻¹ * ((p - s) / p)) ∧
  u / d * ‖F‖ + M * (u * max 1 d⁻¹ * ((p - s) / p)) ≤
    u / d * (L * D) + M * (u * max 1 d⁻¹ * (G * ‖y - x‖ / p))
"""},
)

_CENTRE = _SPACE + """  (hd_projection : Submodule ℝ E) (hd_restricted_map : hd_projection → ℝ)
  (hp_sphere_domain : Gauge hd_restricted_map)
  (x : E) (hp_sphere_domain : hd_projection.orthogonalProjectionOnto x ≠ 0) (hd_log_gradient : hd_projection)
  (hp_sphere_domain : HasFDerivAt hd_restricted_map
    (hd_restricted_map (hd_projection.orthogonalProjectionOnto x) • innerSL ℝ hd_log_gradient)
    (hd_projection.orthogonalProjectionOnto x))"""
_CENTRE_LETS = """,
  let H := hd_projection
  let q := hd_restricted_map
  let w := hd_log_gradient
"""

CENTRED_SPHERE = Claim(
    name="centred_sphere",
    used_by=_USE,
    bounds=Bounds.UPPER,
    rests=(SPHERE_DOMAIN, TANGENTIAL_GAINS),
    unattained="the centred tangent can be zero, or the cotangent lost in the kernel H-perp + span(w)",
    statement=_METRIC + (
        "Orthogonally project onto H (for centring, constants-perp), retaining the original metric. For "
        "z = Px ≠ 0, positive degree-one gauge q differentiable there with log gradient w in H, r = 1/q(z), "
        "the derivative of z/q(z) maps v to r(I−zw*)Pv. Transpose maps g to r(I−wz*)Pg in H perpendicular "
        "to z and x. Kernels require Pv parallel to z and Pg parallel to w respectively. Transpose RMS is "
        "between r‖remove w (Pg)‖ and r‖w‖‖z‖‖Pg‖, zero in dimension ≤ 1 of H. The scale reading uses "
        "a = ‖z‖/q(z) and bounded obliqueness; surviving squared share δ gives δr²‖g‖² below. "
        "Any differentiable map on H, including the floor, lifts "
        "with projection on both passes. Projected changes are covered by sphere_change."),
    terms=((("a", F(1)), ("g", F(1)), ("centred", F(-1))),),
    lean_identity=_CENTRE + _CENTRE_LETS + """  let P := H.orthogonalProjectionOnto
  let z := P x
  let r := (q z)⁻¹
  let A := fderiv ℝ (lift H (radial q)) x
  DifferentiableAt ℝ (lift H (radial q)) x ∧
  (∀ v, A v = (r • tilt 1 z w (P v) : H)) ∧
  (∀ v, A v = 0 ↔ ∃ c : ℝ, P v = c • z) ∧
  (∀ g, A.adjoint g = 0 ↔ ∃ c : ℝ, P g = c • w) ∧
  ∀ g, A.adjoint g = (r • tilt 1 w z (P g) : H) ∧ A.adjoint g ∈ H ∧
    ⟪x, A.adjoint g⟫ = 0 ∧ ⟪(z : E), A.adjoint g⟫ = 0 ∧
    r * ‖remove w (P g)‖ ≤ ‖A.adjoint g‖ ∧
    ‖A.adjoint g‖ ≤ r * (‖w‖ * ‖z‖ * ‖P g‖) ∧
    (∀ (hp_sphere_domain : Module.finrank ℝ H ≤ 1), A.adjoint g = 0)
""",
    lower=LowerCredit(
        conditions=(SURVIVING_SHARE.name,),
        lean=_CENTRE + """
  (g : E) (δ : ℝ) (hp_surviving_share : 0 < δ ∧ δ ≤ 1)
  (hp_surviving_share : δ * ‖g‖ ^ 2 ≤ ‖remove hd_log_gradient (hd_projection.orthogonalProjectionOnto g)‖ ^ 2),
  let H := hd_projection
  let q := hd_restricted_map
  (q (H.orthogonalProjectionOnto x))⁻¹ ^ 2 * (δ * ‖g‖ ^ 2) ≤
    ‖(fderiv ℝ (lift H (radial q)) x).adjoint g‖ ^ 2
"""),
    facts={
        "lift": _SPACE + """  (hd_projection : Submodule ℝ E)
  (hd_restricted_map : hd_projection → hd_projection) (x : E)
  (hp_sphere_domain : DifferentiableAt ℝ hd_restricted_map (hd_projection.orthogonalProjectionOnto x)),
  let H := hd_projection
  let f := hd_restricted_map
  DifferentiableAt ℝ (lift H f) x ∧
  (∀ v, fderiv ℝ (lift H f) x v =
    (fderiv ℝ f (H.orthogonalProjectionOnto x) (H.orthogonalProjectionOnto v) : H)) ∧
  ∀ g, (fderiv ℝ (lift H f) x).adjoint g =
    ((fderiv ℝ f (H.orthogonalProjectionOnto x)).adjoint (H.orthogonalProjectionOnto g) : H)
"""},
    lean_scaling="""∀ (N α γ ξ : ℝ), 0 < N →
  (N ^ α * N ^ γ / N ^ ξ) ^ 2 = (N ^ ({c0_a} * α + {c0_g} * γ + {c0_centred} * ξ)) ^ 2""",
)

CLAIMS = (SPHERE_VALUE, SPHERE_CHANGE, SPHERE_BACKWARD, FLOORED_STATISTIC, CENTRED_SPHERE)
EXTRA_THEOREMS = ("Sphere.oblique", "Sphere.floor_pair", "Sphere.diff_errors",
                  "Sphere.Gauge.unit", "Sphere.Gauge.invariant")
__all__ = claim_exports(globals())
