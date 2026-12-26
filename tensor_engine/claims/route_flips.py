"""Route flips (`Proofs/RouteFlips/`): what the route's flip term (`defn.selection.FLIP`) reads. Tied to the executed
`Ops.route`
(normalised, exp scores, no bias) only where a statement names it; bias and `normalize = False` are not covered."""
from __future__ import annotations

from ..assumptions import FLIP_JUMP_BOUNDS, ROUTE_MARGIN, SELECTION_BIAS, TWO_SCALE_SELECTION, UNCORRELATED_MEMBERS
from .core import F, Bounds, Claim, claim_exports

AREA = "RouteFlips"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Integral.Bochner.Set",
                                 "Mathlib.Analysis.InnerProductSpace.PiL2",
                                 "TensorEngine.OpsReal.Route",
                                 "TensorEngine.Proofs.RouteFlips.Gate")
LEAN_OPENS = ("MeasureTheory",)
# the Gaussian margin law at a fresh read and the first-step crossings (`RouteFlips/Gaussian.lean`, `FirstStep.lean`):
# with the exposure at init and a negated fresh read (`Exposure.lean`) they decide `route margin exponent` and
# `selection exposure at init` (`defn.selection.fresh_decided`); no rule reads them
EXTRA_THEOREMS: tuple[str, ...] = ("RouteFlips.flip_witness", "RouteFlips.boundary_witness",
                                   "RouteFlips.twoScale_witness", "RouteFlips.Gaussian.gaussian_gap",
                                   "RouteFlips.Gaussian.cdf_bounds", "RouteFlips.Gaussian.costs",
                                   "RouteFlips.Gaussian.slope_pos", "RouteFlips.Gaussian.slope_eq",
                                   "RouteFlips.Gaussian.slope_le", "RouteFlips.Gaussian.fresh_gap",
                                   "RouteFlips.Gaussian.fresh_margin_one", "RouteFlips.Gaussian.linear_fresh",
                                   "RouteFlips.Gaussian.linear_margin", "RouteFlips.Gaussian.fresh_flip",
                                   "RouteFlips.Gaussian.fresh_flip_sup", "RouteFlips.Gaussian.fresh_share_le",
                                   "RouteFlips.FirstStep.contract_route", "RouteFlips.FirstStep.pull_centered",
                                   "RouteFlips.FirstStep.grad_deriv", "RouteFlips.FirstStep.first_crossing",
                                   "RouteFlips.FirstStep.routed_first", "RouteFlips.FirstStep.crossing_limit",
                                   "RouteFlips.FirstStep.routed_endpoint", "RouteFlips.FirstStep.single_use_endpoint",
                                   "RouteFlips.Exposure.exact_rate", "RouteFlips.Exposure.linear_rate",
                                   "RouteFlips.Exposure.neg_fresh")

ROUTE_CHANGE_SPLIT = Claim(
    name="route_change_split",
    used_by=("defn.selection.FLIP (the flip part over the change at the selection held, and its "
             "size; unbiased selection "
             "only)"),
    statement=("The executed route (`Ops.route`, normalised, scores exp s, no bias, k <= N), its output a Euclidean "
               "vector of features, is scale times routed(A, s, v) for its selection A, a top-k set of s, and its "
               "step splits into held and flip parts with the flip part at most |scale| times the expert diameter (0 "
               "without a flip); the remaining parts are about routed, the "
               "executed op's form only when it is normalised and unbiased. For the softmax gate restricted to A, a "
               "step splits the output change exactly into a held-selection part and a flip part routed(B, s', F') - "
               "routed(A, s', F'). Held part: at most delta + D/4 (hi - lo), for expert change at most delta, diameter "
               "at most D, "
               "update in [lo, hi] on A. Flip part: at most the post-step diameter D' times the gate mass of the "
               "entering experts (so at most D', and 0 if A = B), for A of size k > 0 and B a top-k set of s'. At a "
               "tie s a = s b = z over common set C the branches differ by w (F b - F a), with 0 < w, w <= 1/k when "
               "all common scores are at least z, and e^-B0 / k <= w when they exceed z by at most B0 >= 0. The "
               "single-swap flip is exact around the gate-weighted mean of C; for k = 1 it is F' b - F' a. "
               "How often flips occur is `route_flip_probability`."),
    terms=(),
    lean_identity="""
(∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (A B : Finset (Fin E))
    (s s' : Fin E → ℝ) (F F' : Fin E → V),
    RouteFlips.routed B s' F' - RouteFlips.routed A s F =
      (RouteFlips.routed A s' F' - RouteFlips.routed A s F) +
        (RouteFlips.routed B s' F' - RouteFlips.routed A s' F')) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (A : Finset (Fin E))
  (hd_nonempty_selection : A.Nonempty)
    (s u : Fin E → ℝ) (F F' : Fin E → V) (D δ lo hi : ℝ) (hd_diameter : ∀ a b, ‖F a - F b‖ ≤ D)
    (hd_step_envelope : ∀ e, ‖F' e - F e‖ ≤ δ) (hd_step_envelope : ∀ e ∈ A, lo ≤ u e ∧ u e ≤ hi),
    ‖RouteFlips.routed A (s + u) F' - RouteFlips.routed A s F‖ ≤ δ + D / 4 * (hi - lo)) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (k : ℕ) (A B : Finset (Fin E))
    (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ) (hr_at_least_one_term : 0 < k)
    (hd_selection_size : A.card = k) (hd_top_k : RouteFlips.TopK k B s')
    (hd_diameter : ∀ a b, ‖F' a - F' b‖ ≤ D),
    ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ≤ D * ∑ e ∈ B \\ A, RouteFlips.gate B s' e) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (k : ℕ) (A B : Finset (Fin E))
    (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ) (hr_at_least_one_term : 0 < k)
    (hd_selection_size : A.card = k) (hd_top_k : RouteFlips.TopK k B s')
    (hd_diameter : ∀ a b, ‖F' a - F' b‖ ≤ D),
    ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ≤ if A = B then 0 else D) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (C : Finset (Fin E)) (a b : Fin E)
    (hd_swap : a ∉ C) (hd_swap : b ∉ C) (s : Fin E → ℝ) (F : Fin E → V) (z : ℝ)
    (hd_score_tie : s a = z) (hd_score_tie : s b = z),
    RouteFlips.routed (insert b C) s F - RouteFlips.routed (insert a C) s F =
      (Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z)) • (F b - F a)) ∧
  (∀ {E : ℕ} (k : ℕ) (C : Finset (Fin E)) (hd_selection_size : C.card + 1 = k) (s : Fin E → ℝ) (z B0 : ℝ),
    0 < Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ∧
      ((∀ c ∈ C, z ≤ s c) → Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ≤ 1 / k) ∧
      ((0 ≤ B0 ∧ ∀ c ∈ C, s c - z ≤ B0) →
        Real.exp (-B0) / k ≤ Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z))) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (C : Finset (Fin E))
  (hd_nonempty_selection : C.Nonempty)
    (a b : Fin E) (hd_swap : a ∉ C) (hd_swap : b ∉ C) (s' : Fin E → ℝ) (F' : Fin E → V),
    let Z := ∑ c ∈ C, Real.exp (s' c)
    let Fbar := Z⁻¹ • ∑ c ∈ C, Real.exp (s' c) • F' c
    RouteFlips.routed (insert b C) s' F' - RouteFlips.routed (insert a C) s' F' =
      (Real.exp (s' b) / (Z + Real.exp (s' b))) • (F' b - Fbar) -
        (Real.exp (s' a) / (Z + Real.exp (s' a))) • (F' a - Fbar)) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (a b : Fin E) (s' : Fin E → ℝ)
    (F' : Fin E → V),
    RouteFlips.routed {b} s' F' - RouteFlips.routed {a} s' F' = F' b - F' a) ∧
  (∀ {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ),
    (WithLp.toLp 2 (Ops.route (fun e => Real.exp (s e)) v k true scale none) : EuclideanSpace ℝ (Fin D)) =
      scale • RouteFlips.routed (Ops.routeSel (fun e => Real.exp (s e)) k none) s
        (fun e => (WithLp.toLp 2 (v e) : EuclideanSpace ℝ (Fin D)))) ∧
  (∀ {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (hf_route_capacity : k ≤ N),
    RouteFlips.TopK k (Ops.routeSel (fun e => Real.exp (s e)) k none) s) ∧
  (∀ {N D : ℕ} (s s' : Fin N → ℝ) (v v' : Fin N → Fin D → ℝ) (k : ℕ)
  (hr_at_least_one_term : 0 < k) (hf_route_capacity : k ≤ N) (scale diam : ℝ),
    let A := Ops.routeSel (fun e => Real.exp (s e)) k none
    let B := Ops.routeSel (fun e => Real.exp (s' e)) k none
    let F := fun e => (WithLp.toLp 2 (v e) : EuclideanSpace ℝ (Fin D))
    let F' := fun e => (WithLp.toLp 2 (v' e) : EuclideanSpace ℝ (Fin D))
    ∀ (hd_diameter : ∀ a b, ‖F' a - F' b‖ ≤ diam),
    (WithLp.toLp 2 (Ops.route (fun e => Real.exp (s' e)) v' k true scale none) : EuclideanSpace ℝ (Fin D)) -
        WithLp.toLp 2 (Ops.route (fun e => Real.exp (s e)) v k true scale none) =
      scale • (RouteFlips.routed A s' F' - RouteFlips.routed A s F) +
        scale • (RouteFlips.routed B s' F' - RouteFlips.routed A s' F') ∧
      ‖scale • (RouteFlips.routed B s' F' - RouteFlips.routed A s' F')‖ ≤ |scale| * (if A = B then 0 else diam))
""",
)

CONVEX_COMBINATION_DIAMETER = Claim(
    name="convex_combination_diameter",
    bounds=Bounds.UPPER,
    used_by="defn.selection.reselection (bounds the output change due to re-selection by the value diameter)",
    statement=("For probability vectors p and q on one finite index set and values F with all pairwise distances "
               "at most D, the norm of sum_i p_i F_i minus sum_i q_i F_i is at most D. For re-selection, p and q "
               "are supported on the old and new visible sets, respectively, with post-step values in both sums. "
               "A sink is an index of value zero."),
    terms=(),
    lean_identity="""
∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (p q : Fin E → ℝ) (F : Fin E → V) (D : ℝ)
    (hd_nonnegative_weights : ∀ i, 0 ≤ p i) (hd_nonnegative_weights : ∀ i, 0 ≤ q i)
    (hd_weights_sum_to_one : (∑ i, p i) = 1) (hd_weights_sum_to_one : (∑ i, q i) = 1)
    (hd_diameter : ∀ i j, ‖F i - F j‖ ≤ D),
    ‖(∑ i, p i • F i) - (∑ i, q i • F i)‖ ≤ D
""",
)

ROUTE_FLIP_RMS = Claim(
    name="route_flip_rms",
    rests=(FLIP_JUMP_BOUNDS,),
    used_by=("defn.selection.FLIP (the size of the flip part: RMS proportional to sqrt p; unbiased selection only)"),
    statement=("The flip part j vanishes off the flip event Phi, so E j^2 = E[j^2; Phi]; if that is within "
               "[jlo^2 p, jhi^2 p], p = P(Phi), the RMS of j is within [jlo, jhi] sqrt p. With |j| <= D, "
               "E j^2 <= R^2 p + E[D^2; D > R], also for the routed flip with D the expert diameter. If the post-step "
               "expert Gram form is within [lam, Lam] on zero-sum weights and the post-step scores of the old and new "
               "selections span at most B0, a flip's "
               "jump satisfies c = 2 lam e^(-2 B0) / k^2 <= |J|^2 <= 2 Lam. Over a family with these conditions on an "
               "event G (Lam >= 0), c (p - P(Phi \\ G)) <= E|J|^2 <= 2 Lam p + E[|J|^2; Phi \\ G]: with Phi in G, "
               "E|J|^2 is within [c, 2 Lam] p, so the RMS is proportional to sqrt p. The same bracket, scaled by "
               "scale^2, holds on the executed route (exp scores, normalised, no bias, k <= N) for J = its post-step "
               "vector output minus the same output with the old selection held. lam > 0 on a flip needs "
               "D >= |A u B| - 1 (D >= 2k - 1 suffices); one-hot expert outputs (D = N) attain lam = Lam = 1. "
               "Over T tokens with jump sizes in "
               "[jLower, jUpper] on the flip tokens and 0 elsewhere, the batch RMS is within [jLower, jUpper] "
               "sqrt(flip fraction). The composed moment bound also assumes measurability of the flip event and "
               "integrability of the squared flip part. Assumed: the stated bounds. NOT proved: that they hold for a "
               "trained network."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (j : Ω → ℝ) (Φ : Set Ω) (hr_measurable : MeasurableSet Φ) (hd_flip_support : ∀ ω ∉ Φ, j ω = 0) (jlo jhi : ℝ)
    (hp_route_flip_jump_bounds : 0 ≤ jlo) (hp_route_flip_jump_bounds : 0 ≤ jhi)
    (hp_route_flip_jump_bounds : jlo ^ 2 * (μ Φ).toReal ≤ ∫ ω in Φ, j ω ^ 2 ∂μ)
    (hp_route_flip_jump_bounds : ∫ ω in Φ, j ω ^ 2 ∂μ ≤ jhi ^ 2 * (μ Φ).toReal),
    (∫ ω, j ω ^ 2 ∂μ = ∫ ω in Φ, j ω ^ 2 ∂μ) ∧
      jlo * Real.sqrt (μ Φ).toReal ≤ Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ∧
      Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ≤ jhi * Real.sqrt (μ Φ).toReal) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [hd_probability_space : IsProbabilityMeasure μ]
    (j D : Ω → ℝ) (Φ : Set Ω) (hr_measurable : MeasurableSet Φ) (hr_measurable : Measurable D)
    (hr_integrable : Integrable (fun ω => D ω ^ 2) μ) (hr_measurable : AEStronglyMeasurable j μ)
    (hp_route_flip_jump_bounds : ∀ ω, |j ω| ≤ D ω) (hd_flip_support : ∀ ω ∉ Φ, j ω = 0) (R : ℝ) (hd_tail_threshold : 0 ≤ R),
    ∫ ω, j ω ^ 2 ∂μ ≤ R ^ 2 * (μ Φ).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (k : ℕ) (hr_at_least_one_term : 0 < k)
    (A B : Finset (Fin E)) (s' : Fin E → ℝ)
    (F' : Fin E → V) (lam Lam B0 : ℝ) (hd_selection_size : A.card = k)
    (hd_top_k : RouteFlips.TopK k B s') (hd_flip_event : A ≠ B)
    (hp_route_flip_jump_bounds : ∀ i ∈ A ∪ B, ∀ j ∈ A ∪ B, s' i - s' j ≤ B0)
    (hp_route_flip_jump_bounds : ∀ x : Fin E → ℝ, (∀ e ∉ A ∪ B, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' e‖ ^ 2 ∧ ‖∑ e, x e • F' e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2),
    2 * lam * Real.exp (-2 * B0) / k ^ 2 ≤ ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ^ 2 ∧
      ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ^ 2 ≤ 2 * Lam) ∧
  (∀ {T : ℕ} (hr_at_least_one_term : 0 < T) (J : Fin T → ℝ) (flip : Finset (Fin T)) (jLower jUpper : ℝ)
    (hp_route_flip_jump_bounds : 0 ≤ jLower) (hp_route_flip_jump_bounds : 0 ≤ jUpper)
    (hd_flip_support : ∀ t ∉ flip, J t = 0)
    (hp_route_flip_jump_bounds : ∀ t ∈ flip, jLower ≤ |J t| ∧ |J t| ≤ jUpper),
    jLower * Real.sqrt (flip.card / (T : ℝ)) ≤ Real.sqrt ((∑ t, (J t) ^ 2) / T) ∧
      Real.sqrt ((∑ t, (J t) ^ 2) / T) ≤ jUpper * Real.sqrt (flip.card / (T : ℝ))) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [hd_probability_space : IsProbabilityMeasure μ]
    {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (k : ℕ) (A B : Ω → Finset (Fin E)) (s' : Ω → Fin E → ℝ) (F' : Ω → Fin E → V)
    (D : Ω → ℝ) (hr_at_least_one_term : 0 < k) (hd_selection_size : ∀ ω, (A ω).card = k)
    (hd_top_k : ∀ ω, RouteFlips.TopK k (B ω) (s' ω)) (hd_diameter : ∀ ω a b, ‖F' ω a - F' ω b‖ ≤ D ω)
    (hr_measurable : MeasurableSet {ω | B ω ≠ A ω}) (hr_measurable : Measurable D)
    (hr_integrable : Integrable (fun ω => D ω ^ 2) μ)
    (hr_measurable : AEStronglyMeasurable
      (fun ω => ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖) μ)
    (R : ℝ) (hd_tail_threshold : 0 ≤ R),
    ∫ ω, ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ≤
      R ^ 2 * (μ {ω | B ω ≠ A ω}).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [hd_probability_space : IsProbabilityMeasure μ]
    {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (k : ℕ) (hr_at_least_one_term : 0 < k) (A B : Ω → Finset (Fin E)) (s' : Ω → Fin E → ℝ) (F' : Ω → Fin E → V)
    (lam Lam B0 : ℝ) (hp_route_flip_jump_bounds : 0 ≤ Lam) (G : Set Ω) (hd_measurable_event : MeasurableSet G)
    (hr_measurable : MeasurableSet {ω | B ω ≠ A ω}) (hd_selection_size : ∀ ω, (A ω).card = k)
    (hd_top_k : ∀ ω, RouteFlips.TopK k (B ω) (s' ω))
    (hr_integrable : Integrable
      (fun ω => ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖ ^ 2) μ)
    (hp_route_flip_jump_bounds : ∀ ω ∈ G, ∀ i ∈ A ω ∪ B ω, ∀ j ∈ A ω ∪ B ω, s' ω i - s' ω j ≤ B0)
    (hp_route_flip_jump_bounds : ∀ ω ∈ G, ∀ x : Fin E → ℝ, (∀ e ∉ A ω ∪ B ω, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' ω e‖ ^ 2 ∧ ‖∑ e, x e • F' ω e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2),
    2 * lam * Real.exp (-2 * B0) / k ^ 2 *
        ((μ {ω | B ω ≠ A ω}).toReal - (μ ({ω | B ω ≠ A ω} \\ G)).toReal) ≤
        ∫ ω, ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ∧
      ∫ ω, ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ≤
        2 * Lam * (μ {ω | B ω ≠ A ω}).toReal +
          ∫ ω in {ω | B ω ≠ A ω} \\ G,
            ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ) ∧
  (∀ {N : ℕ} (x : Fin N → ℝ),
    ‖∑ e, x e • (WithLp.toLp 2 (fun c : Fin N => if e = c then (1 : ℝ) else 0) : EuclideanSpace ℝ (Fin N))‖ ^ 2 =
      ∑ e, x e ^ 2) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [hd_probability_space : IsProbabilityMeasure μ]
    {N D : ℕ} (k : ℕ) (hr_at_least_one_term : 0 < k) (hf_route_capacity : k ≤ N) (scale : ℝ) (s s' : Ω → Fin N → ℝ)
    (v' : Ω → Fin N → Fin D → ℝ) (lam Lam B0 : ℝ) (hp_route_flip_jump_bounds : 0 ≤ Lam) (G : Set Ω) (hd_measurable_event : MeasurableSet G),
    let A := fun ω => Ops.routeSel (fun e => Real.exp (s ω e)) k none
    let B := fun ω => Ops.routeSel (fun e => Real.exp (s' ω e)) k none
    let F' := fun ω e => (WithLp.toLp 2 (v' ω e) : EuclideanSpace ℝ (Fin D))
    let J := fun ω => (WithLp.toLp 2 (Ops.route (fun e => Real.exp (s' ω e)) (v' ω) k true scale none) :
      EuclideanSpace ℝ (Fin D)) - scale • RouteFlips.routed (A ω) (s' ω) (F' ω)
    ∀ (hr_measurable : MeasurableSet {ω | B ω ≠ A ω})
    (hr_integrable : Integrable (fun ω => ‖J ω‖ ^ 2) μ),
    ∀ (hp_route_flip_jump_bounds : ∀ ω ∈ G, ∀ i ∈ A ω ∪ B ω, ∀ j ∈ A ω ∪ B ω, s' ω i - s' ω j ≤ B0),
    ∀ (hp_route_flip_jump_bounds : ∀ ω ∈ G, ∀ x : Fin N → ℝ, (∀ e ∉ A ω ∪ B ω, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' ω e‖ ^ 2 ∧ ‖∑ e, x e • F' ω e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2),
    2 * (scale ^ 2 * lam) * Real.exp (-2 * B0) / k ^ 2 *
        ((μ {ω | B ω ≠ A ω}).toReal - (μ ({ω | B ω ≠ A ω} \\ G)).toReal) ≤ ∫ ω, ‖J ω‖ ^ 2 ∂μ ∧
      ∫ ω, ‖J ω‖ ^ 2 ∂μ ≤
        2 * (scale ^ 2 * Lam) * (μ {ω | B ω ≠ A ω}).toReal + ∫ ω in {ω | B ω ≠ A ω} \\ G, ‖J ω‖ ^ 2 ∂μ)
""",
)

ROUTE_FLIP_PROBABILITY = Claim(
    name="route_flip_probability",
    used_by=("defn.selection.FLIP (when the selection flips: the event and its probability bracket; unbiased selection "
             "only)"),
    statement=("With no cutoff ties before or after the step, the selection (size k) changes iff some selected i and "
               "unselected j have s i - s j < u j - u i; a flip forces every cutoff gap G below 2 M when |u| <= M. "
               "For events smallGap x with c- x^b <= P(smallGap x) <= c+ x^b for 0 < x <= x0, flip within "
               "smallGap(C r / tau), smallGap(a r / 2 tau) intersect favorable within flip, and "
               "P(smallGap(a r / 2 tau) intersect favorable) >= q P(smallGap(a r / 2 tau)): "
               "q c- (a r / 2 tau)^b <= P(flip) <= c+ (C r / tau)^b. Assumed: all of these hypotheses. NOT proved: "
               "the exponent b for Gaussian scores (the gap lemmas are open). On the executed selection "
               "(`Ops.routeSel` on exp s, no bias; it equals any strict top-k set) with cutoff ties before or after "
               "the step only on a null set (as when s and s + u have densities, e.g. independent Gaussians), "
               "smallGap is the cutoff-gap event of that selection, the upper inclusion is derived and costs the "
               "step's tail: P(flip) <= c+ (C r / tau)^b + P(some |u_e| > C r / 2); the lower favorable-event "
               "inclusion stays a hypothesis."),
    terms=(),
    lean_identity="""
(∀ {E : ℕ} (k : ℕ) (A B : Finset (Fin E)) (s u : Fin E → ℝ) (hA : RouteFlips.StrictTopK k A s)
    (hB : RouteFlips.StrictTopK k B (s + u)),
    B ≠ A ↔ ∃ i ∈ A, ∃ j ∉ A, s i - s j < u j - u i) ∧
  (∀ {E : ℕ} (k : ℕ) (A B : Finset (Fin E)) (s u : Fin E → ℝ) (G M : ℝ)
    (hA : RouteFlips.StrictTopK k A s) (hB : RouteFlips.StrictTopK k B (s + u))
    (hd_cutoff_gap : ∀ i ∈ A, ∀ j ∉ A, G ≤ s i - s j) (hd_step_envelope : ∀ e, |u e| ≤ M) (hd_flip_event : B ≠ A),
    G < 2 * M) ∧
  (∀ {E : ℕ} (u : Fin E → ℝ) (M : ℝ) (hd_step_envelope : ∀ e, |u e| ≤ M) (i j : Fin E), u j - u i ≤ 2 * M) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [hd_finite_measure : IsFiniteMeasure μ]
    (smallGap : ℝ → Set Ω) (flip favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a) (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (hgapLower : ∀ x, 0 < x → x ≤ x0 →
      cMinus * Real.rpow x β ≤ (μ (smallGap x)).toReal)
    (hgapUpper : ∀ x, 0 < x → x ≤ x0 →
      (μ (smallGap x)).toReal ≤ cPlus * Real.rpow x β)
    (hflipUpper : flip ⊆ smallGap (C * r / τ))
    (hwitnessFlip : smallGap (a * r / (2 * τ)) ∩ favorable ⊆ flip)
    (hconditional : q * (μ (smallGap (a * r / (2 * τ)))).toReal ≤
      (μ (smallGap (a * r / (2 * τ)) ∩ favorable)).toReal),
    q * cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ flip).toReal ∧
      (μ flip).toReal ≤ cPlus * Real.rpow (C * r / τ) β) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [hd_finite_measure : IsFiniteMeasure μ]
    {N : ℕ} (k : ℕ) (s u : Ω → Fin N → ℝ) (favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a) (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (hnoTie : ∀ᵐ ω ∂μ, (∃ A, RouteFlips.StrictTopK k A (s ω)) ∧ ∃ B, RouteFlips.StrictTopK k B (s ω + u ω)),
    let sel := fun t : Fin N → ℝ => Ops.routeSel (fun e => Real.exp (t e)) k none
    (∀ x, 0 < x → x ≤ x0 →
      cMinus * Real.rpow x β ≤ (μ {ω | RouteFlips.CutoffSmallGap (sel (s ω)) (s ω) (τ * x)}).toReal) →
    (∀ x, 0 < x → x ≤ x0 →
      (μ {ω | RouteFlips.CutoffSmallGap (sel (s ω)) (s ω) (τ * x)}).toReal ≤ cPlus * Real.rpow x β) →
    {ω | RouteFlips.CutoffSmallGap (sel (s ω)) (s ω) (a * r / 2)} ∩ favorable ⊆
      {ω | sel (s ω + u ω) ≠ sel (s ω)} →
    q * (μ {ω | RouteFlips.CutoffSmallGap (sel (s ω)) (s ω) (a * r / 2)}).toReal ≤
      (μ ({ω | RouteFlips.CutoffSmallGap (sel (s ω)) (s ω) (a * r / 2)} ∩ favorable)).toReal →
    q * cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ {ω | sel (s ω + u ω) ≠ sel (s ω)}).toReal ∧
      (μ {ω | sel (s ω + u ω) ≠ sel (s ω)}).toReal ≤
        cPlus * Real.rpow (C * r / τ) β + (μ {ω | ∃ e, C * r / 2 < |u ω e|}).toReal)
""",
)

# why the flip reading is an upper bound only (`Claim.unattained`): its readings read upper_only whatever their role,
# which the margin exponent scales (`attainment.Table`)
_UNATTAINED = ("the jump is read at the swapped members' routed sum (`route flip jump bounds`), attained only "
               "under route_flip_rms's Gram hypothesis (the post-step members' Gram form at least lambda > 0 on "
               "zero-sum weights over A u B, p22 eq. 13: not checked, impossible where the value dimension "
               "D < |A u B| - 1) and the crossing's lower side (a step within the margin reverses the cutoff pair "
               "with probability bounded below, p22 eq. 19: not proved)")

ROUTE_FLIP = Claim(
    name="route_flip",
    bounds=Bounds.UPPER,
    used_by=("the route primitive's change: the part a re-selection adds over a step (the flip term), beside the "
             "change at the selection held"),
    statement=("A step moves the scores s to s' = s + u and the members' outputs F to F'; A, B are the selections "
               "before and after, H the change at A held and J = R_B(s', F') - R_A(s', F') the flip part (p22 Lemma "
               "1). Proved here: unnormalised weights give J = sum_{B \\ A} s' F' - sum_{A \\ B} s' F'; for any "
               "selection map S locally constant off a set K (p22 Theorem 16), S(s + u) != S(s) forces dist(s, K) <= "
               "|u|, so P(flip) <= P(dist(s, K) <= r) + P(|u| > r); its top-k instance on the executed selection "
               "(`Ops.routeSel` on exp s, k <= N, K the cutoff ties). Conjoined: `route_change_split` (dy = H + J), "
               "`route_flip_probability` (P(flip) within a power bracket (r / tau)^b) and `route_flip_rms` (RMS J = "
               "conditional jump times sqrt P(flip)). Exponent reading: jump + excess / 2, the excess log_N of the "
               "swapped fraction min(1, (r / tau)^beta) = beta min(0, step - margin) for N >= 1, beta > 0 (the scaling "
               "below), beta the stated margin law's (`route margin`: route_flip_probability's b). The jump = the "
               "routed sum over the swapped members (route_forward's when all k swap) is a stated reading "
               "(`route flip jump bounds`), not proved: route_flip_rms bounds the conditional jump above by "
               "the Gram form, below only under its Gram hypothesis. Stated, not proved: the margin law and that "
               "jump scale; the lower sides (the Gram hypothesis, the crossing) are not read (`Claim.unattained`)."),
    terms=((("jump", F(1)), ("excess", F(1, 2))),),
    regime=ROUTE_MARGIN,
    unattained=_UNATTAINED,
    lean_identity="""(
∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (n : ℕ) (A B : Finset (Fin n)) (s : Fin n → ℝ)
    (F : Fin n → E),
  (∑ e ∈ B, s e • F e) - ∑ e ∈ A, s e • F e
    = (∑ e ∈ B \\ A, s e • F e) - ∑ e ∈ A \\ B, s e • F e) ∧
(∀ {X ι : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] (S : X → ι) (K : Set X),
  (∀ x ∉ K, ∀ᶠ y in nhds x, S y = S x) →
  ∀ x u, ∀ (hd_flip_event : S (x + u) ≠ S x), Metric.infDist x K ≤ ‖u‖) ∧
(∀ {Ω X ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [NormedAddCommGroup X] [NormedSpace ℝ X]
    (S : X → ι) (K : Set X) (x u : Ω → X) (r : ℝ),
  (∀ y ∉ K, ∀ᶠ z in nhds y, S z = S y) →
  μ {ω | S (x ω + u ω) ≠ S (x ω)} ≤ μ {ω | Metric.infDist (x ω) K ≤ r} + μ {ω | r < ‖u ω‖}) ∧
(∀ (N k : ℕ) (hf_route_capacity : k ≤ N),
  let S := fun t : Fin N → ℝ => Ops.routeSel (fun e => Real.exp (t e)) k none
  let K := {t : Fin N → ℝ | ∃ A, RouteFlips.TopK k A t ∧ ∃ i ∈ A, ∃ j ∉ A, t j = t i}
  (∀ t ∉ K, ∀ᶠ y in nhds t, S y = S t) ∧ ∀ s u, ∀ (hd_flip_event : S (s + u) ≠ S s), Metric.infDist s K ≤ ‖u‖) ∧
route_change_split_identity.{0, 0, 0, 0, 0, 0, 0} ∧ route_flip_rms_identity.{0, 0, 0, 0, 0, 0, 0, 0} ∧
  route_flip_probability_identity.{0, 0}
""",
    lean_scaling="""
∀ (N j r τ β : ℝ), 1 ≤ N → ∀ (hf_margin_exponent : 0 < β),
  (N ^ j) ^ 2 * min 1 ((N ^ r / N ^ τ) ^ β) = (N ^ ({c0_jump} * j + {c0_excess} * (β * min 0 (r - τ)))) ^ 2
""",
    rests=(ROUTE_MARGIN, FLIP_JUMP_BOUNDS, UNCORRELATED_MEMBERS, SELECTION_BIAS),
)

ROUTE_TWO_SCALE = Claim(
    name="route_two_scale",
    used_by=("the two-scale selection statement (`TWO_SCALE_SELECTION`'s consequence: its lexicographic selection "
             "follows given its margins; a decreasing map through phi(-x) on the negated fields); tp/select.py "
             "topk_mask's lexicographic reading of ordered scales (prose); unmasked selection with no or an equal "
             "bias only"),
    statement=("Scores s = sum_j w_j c_j + rho: ordered scales c_j (coarsest first), weights w_j >= 0, remainder "
               "|rho| <= r, |c_j| <= B_j below the coarsest. If S (card k) beats every non-member lexicographically "
               "(at some level j, tied at all coarser levels and ahead by g_j at j) and each level's gap beats "
               "everything finer, 2 sum_{i>j} w_i B_i + 2 r < w_j g_j, then S is the strict top-k of s, so the "
               "executed selection (`Ops.routeSel`, no bias) of any strictly increasing map phi of s (exp for the "
               "normalised route, the identity for a router ranking its input) is S. Two scales s = a + delta (b + R) "
               "with delta > 0 (at delta = 0 coarse ties stay ties) are the corollary: coarse gap >= g0 or, on a "
               "coarse tie, fine gap >= g1, |b| <= B, |R| <= u, 2 delta (B + u) < g0, 2 u < g1. Assumed: the "
               "margins, the bounds and that the scores split this way. NOT proved: that a trained network's scores "
               "do, any law of the margins, or the masked selection (`allowed`, keymask)."),
    terms=(),
    lean_identity="""
(∀ {N J : ℕ} (k : ℕ) (S : Finset (Fin N)) (c : Fin J → Fin N → ℝ) (w γ B : Fin J → ℝ) (ρ : Fin N → ℝ) (r : ℝ)
    (φ : ℝ → ℝ) (hf_monotone_ranking : StrictMono φ) (hd_selection_size : S.card = k) (hw : ∀ j, 0 ≤ w j)
    (hlex : ∀ e ∈ S, ∀ f ∉ S, ∃ j, (∀ i < j, c i e = c i f) ∧ γ j ≤ c j e - c j f)
    (hc : ∀ j : Fin J, 0 < (j : ℕ) → ∀ e, |c j e| ≤ B j) (hρ : ∀ e, |ρ e| ≤ r)
    (hm : ∀ j, 2 * ∑ i ∈ Finset.Ioi j, w i * B i + 2 * r < w j * γ j),
    RouteFlips.StrictTopK k S (fun e => ∑ j, w j * c j e + ρ e) ∧
      Ops.routeSel (fun e => φ (∑ j, w j * c j e + ρ e)) k none = S) ∧
  (∀ {N : ℕ} (k : ℕ) (S : Finset (Fin N)) (a b R : Fin N → ℝ) (δ γ0 γ1 B u : ℝ) (φ : ℝ → ℝ)
    (hf_monotone_ranking : StrictMono φ) (hδ : 0 < δ) (hd_selection_size : S.card = k)
    (hlex : ∀ e ∈ S, ∀ f ∉ S, γ0 ≤ a e - a f ∨ (a e = a f ∧ γ1 ≤ b e - b f))
    (hb : ∀ e, |b e| ≤ B) (hR : ∀ e, |R e| ≤ u) (h0 : 2 * δ * (B + u) < γ0) (h1 : 2 * u < γ1),
    RouteFlips.StrictTopK k S (fun e => a e + δ * (b e + R e)) ∧
      Ops.routeSel (fun e => φ (a e + δ * (b e + R e))) k none = S)
""",
    rests=(TWO_SCALE_SELECTION,),
)

CLAIMS = (ROUTE_CHANGE_SPLIT, CONVEX_COMBINATION_DIAMETER, ROUTE_FLIP_RMS, ROUTE_FLIP_PROBABILITY, ROUTE_FLIP,
          ROUTE_TWO_SCALE)

__all__ = claim_exports(globals())

