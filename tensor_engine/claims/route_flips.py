"""Route-flip claims (`Proofs/RouteFlips/`): the flip term the route rule reads (`route_flip`), on the executed
`Ops.route`."""
from __future__ import annotations

from ..assumptions import ROUTE_MARGIN
from .core import F, Claim, claim_exports

AREA = "RouteFlips"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Integral.Bochner.Set", "TensorEngine.OpsReal.Route",
                                 "TensorEngine.Proofs.RouteFlips.Gate")
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = ("RouteFlips.flip_witness", "RouteFlips.boundary_witness")

ROUTE_CHANGE_SPLIT = Claim(
    name="route_change_split",
    used_by=("route.FLIP (the flip term `route_flip` reads: the executed change's split into held and flip parts, and "
             "the jump)"),
    statement=("The executed route (`Ops.route`, normalised, scores exp s, no bias, k <= N) is scale times routed(A, "
               "s, v) for its selection A, a top-k set of s. For the softmax gate restricted to A, a step splits the "
               "output change exactly into a held-selection part and a flip part routed(B, s', F') - routed(A, s', "
               "F'). Held part: at most delta + D/4 (hi - lo), for expert change at most delta, diameter at most D, "
               "update in [lo, hi] on A. Flip part: at most the post-step diameter D' times the gate mass of the "
               "entering experts (so at most D', and 0 if A = B), for A of size k > 0 and B a top-k set of s'. At a "
               "tie s a = s b = z over common set C the branches differ by w (F b - F a), with 0 < w, w <= 1/k when "
               "all common scores are at least z, and e^-B0 / k <= w when they exceed z by at most B0 >= 0. The "
               "single-swap flip is exact around the gate-weighted mean of C; for k = 1 it is F' b - F' a. How often "
               "flips occur is `route_flip_probability`."),
    terms=(),
    lean_identity="""
(∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (A B : Finset (Fin E))
    (s s' : Fin E → ℝ) (F F' : Fin E → V),
    RouteFlips.routed B s' F' - RouteFlips.routed A s F =
      (RouteFlips.routed A s' F' - RouteFlips.routed A s F) +
        (RouteFlips.routed B s' F' - RouteFlips.routed A s' F')) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (A : Finset (Fin E)) (hA : A.Nonempty)
    (s u : Fin E → ℝ) (F F' : Fin E → V) (D δ lo hi : ℝ) (hD : ∀ a b, ‖F a - F b‖ ≤ D)
    (hδ : ∀ e, ‖F' e - F e‖ ≤ δ) (hu : ∀ e ∈ A, lo ≤ u e ∧ u e ≤ hi),
    ‖RouteFlips.routed A (s + u) F' - RouteFlips.routed A s F‖ ≤ δ + D / 4 * (hi - lo)) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (k : ℕ) (A B : Finset (Fin E))
    (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ) (hk : 0 < k) (hAk : A.card = k) (hB : RouteFlips.TopK k B s')
    (hD : ∀ a b, ‖F' a - F' b‖ ≤ D),
    ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ≤ D * ∑ e ∈ B \\ A, RouteFlips.gate B s' e) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (k : ℕ) (A B : Finset (Fin E))
    (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ) (hk : 0 < k) (hAk : A.card = k) (hB : RouteFlips.TopK k B s')
    (hD : ∀ a b, ‖F' a - F' b‖ ≤ D),
    ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ≤ if A = B then 0 else D) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (C : Finset (Fin E)) (a b : Fin E)
    (ha : a ∉ C) (hb : b ∉ C) (s : Fin E → ℝ) (F : Fin E → V) (z : ℝ) (hsa : s a = z) (hsb : s b = z),
    RouteFlips.routed (insert b C) s F - RouteFlips.routed (insert a C) s F =
      (Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z)) • (F b - F a)) ∧
  (∀ {E : ℕ} (k : ℕ) (C : Finset (Fin E)) (hC : C.card + 1 = k) (s : Fin E → ℝ) (z B0 : ℝ),
    0 < Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ∧
      ((∀ c ∈ C, z ≤ s c) → Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ≤ 1 / k) ∧
      ((0 ≤ B0 ∧ ∀ c ∈ C, s c - z ≤ B0) →
        Real.exp (-B0) / k ≤ Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z))) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (C : Finset (Fin E)) (hC : C.Nonempty)
    (a b : Fin E) (ha : a ∉ C) (hb : b ∉ C) (s' : Fin E → ℝ) (F' : Fin E → V),
    let Z := ∑ c ∈ C, Real.exp (s' c)
    let Fbar := Z⁻¹ • ∑ c ∈ C, Real.exp (s' c) • F' c
    RouteFlips.routed (insert b C) s' F' - RouteFlips.routed (insert a C) s' F' =
      (Real.exp (s' b) / (Z + Real.exp (s' b))) • (F' b - Fbar) -
        (Real.exp (s' a) / (Z + Real.exp (s' a))) • (F' a - Fbar)) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (a b : Fin E) (s' : Fin E → ℝ)
    (F' : Fin E → V),
    RouteFlips.routed {b} s' F' - RouteFlips.routed {a} s' F' = F' b - F' a) ∧
  (∀ {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ) (c : Fin D),
    Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * RouteFlips.routed (Ops.routeSel (fun e => Real.exp (s e)) k none) s (fun e => v e c)) ∧
  (∀ {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (hk : k ≤ N),
    RouteFlips.TopK k (Ops.routeSel (fun e => Real.exp (s e)) k none) s) ∧
  (∀ {N D : ℕ} (s s' : Fin N → ℝ) (v v' : Fin N → Fin D → ℝ)
    (k : ℕ) (hk0 : 0 < k) (hkN : k ≤ N) (scale diam : ℝ) (c : Fin D)
    (hdiam : ∀ a b, |v' a c - v' b c| ≤ diam),
    let A := Ops.routeSel (fun e => Real.exp (s e)) k none
    let B := Ops.routeSel (fun e => Real.exp (s' e)) k none
    Ops.route (fun e => Real.exp (s' e)) v' k true scale none c -
        Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * (RouteFlips.routed A s' (fun e => v' e c) - RouteFlips.routed A s (fun e => v e c)) +
        scale * (RouteFlips.routed B s' (fun e => v' e c) - RouteFlips.routed A s' (fun e => v' e c)) ∧
      |scale * (RouteFlips.routed B s' (fun e => v' e c) - RouteFlips.routed A s' (fun e => v' e c))| ≤
        |scale| * (if A = B then 0 else diam))
""",
)

ROUTE_FLIP_RMS = Claim(
    name="route_flip_rms",
    used_by="route.FLIP (the flip term's size: RMS the jump times sqrt p, `route_flip`'s jump + excess / 2)",
    statement=("The flip part j vanishes off the flip event Phi, so E j^2 = E[j^2; Phi]; if that is within "
               "[jlo^2 p, jhi^2 p], p = P(Phi), the RMS of j is within [jlo, jhi] sqrt p. With |j| <= D, "
               "E j^2 <= R^2 p + E[D^2; D > R], also for the routed flip with D the expert diameter. If the "
               "post-step expert Gram form is within [lam, Lam] on "
               "zero-sum weights and the post-step scores of the old and new selections span at most B0, a flip's "
               "jump satisfies 2 lam e^(-2 B0) / k^2 <= |J|^2 <= 2 Lam. Over T tokens with jump sizes in "
               "[jLower, jUpper] on the flip tokens and 0 elsewhere, the batch RMS is within [jLower, jUpper] "
               "sqrt(flip fraction). Assumed: the stated bounds. NOT proved: that they hold for a trained network."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (j : Ω → ℝ) (Φ : Set Ω) (hΦ : MeasurableSet Φ)
    (hj : Integrable (fun ω => j ω ^ 2) μ) (hoff : ∀ ω ∉ Φ, j ω = 0) (jlo jhi : ℝ)
    (hjlo : 0 ≤ jlo) (hjhi : 0 ≤ jhi)
    (hlo : jlo ^ 2 * (μ Φ).toReal ≤ ∫ ω in Φ, j ω ^ 2 ∂μ)
    (hhi : ∫ ω in Φ, j ω ^ 2 ∂μ ≤ jhi ^ 2 * (μ Φ).toReal),
    (∫ ω, j ω ^ 2 ∂μ = ∫ ω in Φ, j ω ^ 2 ∂μ) ∧
      jlo * Real.sqrt (μ Φ).toReal ≤ Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ∧
      Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ≤ jhi * Real.sqrt (μ Φ).toReal) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (j D : Ω → ℝ) (Φ : Set Ω) (hΦ : MeasurableSet Φ) (hD : Measurable D)
    (hD2 : Integrable (fun ω => D ω ^ 2) μ) (hj : AEStronglyMeasurable j μ)
    (hjD : ∀ ω, |j ω| ≤ D ω) (hoff : ∀ ω ∉ Φ, j ω = 0) (R : ℝ) (hR : 0 ≤ R),
    ∫ ω, j ω ^ 2 ∂μ ≤ R ^ 2 * (μ Φ).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ) ∧
  (∀ {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (k : ℕ) (hk : 0 < k)
    (A B : Finset (Fin E)) (s' : Fin E → ℝ)
    (F' : Fin E → V) (lam Lam B0 : ℝ) (hAk : A.card = k) (hB : RouteFlips.TopK k B s') (hflip : A ≠ B)
    (hspan : ∀ i ∈ A ∪ B, ∀ j ∈ A ∪ B, s' i - s' j ≤ B0)
    (hgram : ∀ x : Fin E → ℝ, (∀ e ∉ A ∪ B, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' e‖ ^ 2 ∧ ‖∑ e, x e • F' e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2),
    2 * lam * Real.exp (-2 * B0) / k ^ 2 ≤ ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ^ 2 ∧
      ‖RouteFlips.routed B s' F' - RouteFlips.routed A s' F'‖ ^ 2 ≤ 2 * Lam) ∧
  (∀ {T : ℕ} (hT : 0 < T) (J : Fin T → ℝ) (flip : Finset (Fin T)) (jLower jUpper : ℝ)
    (hjLower : 0 ≤ jLower) (hjUpper : 0 ≤ jUpper)
    (hoff : ∀ t ∉ flip, J t = 0)
    (hon : ∀ t ∈ flip, jLower ≤ |J t| ∧ |J t| ≤ jUpper),
    jLower * Real.sqrt (flip.card / (T : ℝ)) ≤ Real.sqrt ((∑ t, (J t) ^ 2) / T) ∧
      Real.sqrt ((∑ t, (J t) ^ 2) / T) ≤ jUpper * Real.sqrt (flip.card / (T : ℝ))) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (k : ℕ) (A B : Ω → Finset (Fin E)) (s' : Ω → Fin E → ℝ) (F' : Ω → Fin E → V)
    (D : Ω → ℝ) (hk : 0 < k) (hAk : ∀ ω, (A ω).card = k)
    (hB : ∀ ω, RouteFlips.TopK k (B ω) (s' ω)) (hdiam : ∀ ω a b, ‖F' ω a - F' ω b‖ ≤ D ω)
    (hΦ : MeasurableSet {ω | B ω ≠ A ω}) (hD : Measurable D)
    (hD2 : Integrable (fun ω => D ω ^ 2) μ)
    (hj : AEStronglyMeasurable
      (fun ω => ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖) μ)
    (R : ℝ) (hR : 0 ≤ R),
    ∫ ω, ‖RouteFlips.routed (B ω) (s' ω) (F' ω) - RouteFlips.routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ≤
      R ^ 2 * (μ {ω | B ω ≠ A ω}).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ)
""",
)

ROUTE_FLIP_PROBABILITY = Claim(
    name="route_flip_probability",
    used_by="route.FLIP (when the selection flips: the event and its probability bracket, `route_flip`'s excess)",
    statement=("With no cutoff ties before or after the step, the selection (size k) changes iff some selected i and "
               "unselected j have s i - s j < u j - u i; a flip forces every cutoff gap G below 2 M when |u| <= M. "
               "For events smallGap x with c- x^b <= P(smallGap x) <= c+ x^b for 0 < x <= x0, flip within "
               "smallGap(C r / tau), smallGap(a r / 2 tau) intersect favorable within flip, and "
               "P(smallGap(a r / 2 tau) intersect favorable) >= q P(smallGap(a r / 2 tau)): "
               "q c- (a r / 2 tau)^b <= P(flip) <= c+ (C r / tau)^b. Assumed: all of these hypotheses. NOT proved: "
               "the exponent b for Gaussian scores (the gap lemmas are open). The actual-event corollary takes "
               "smallGap as the strict top-k cutoff-gap event, derives the upper inclusion from an a.s. step bound "
               "|u_e| <= C r / 2, and keeps the lower favorable-event inclusion as a hypothesis."),
    terms=(),
    lean_identity="""
(∀ {E : ℕ} (k : ℕ) (A B : Finset (Fin E)) (s u : Fin E → ℝ) (hA : RouteFlips.StrictTopK k A s)
    (hB : RouteFlips.StrictTopK k B (s + u)),
    B ≠ A ↔ ∃ i ∈ A, ∃ j ∉ A, s i - s j < u j - u i) ∧
  (∀ {E : ℕ} (k : ℕ) (A B : Finset (Fin E)) (s u : Fin E → ℝ) (G M : ℝ)
    (hA : RouteFlips.StrictTopK k A s) (hB : RouteFlips.StrictTopK k B (s + u))
    (hG : ∀ i ∈ A, ∀ j ∉ A, G ≤ s i - s j) (hM : ∀ e, |u e| ≤ M) (hflip : B ≠ A),
    G < 2 * M) ∧
  (∀ {E : ℕ} (u : Fin E → ℝ) (M : ℝ) (hM : ∀ e, |u e| ≤ M) (i j : Fin E), u j - u i ≤ 2 * M) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsFiniteMeasure μ]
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
  (∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [MeasureTheory.IsFiniteMeasure μ]
    {E : ℕ} (k : ℕ) (A B : Ω → Finset (Fin E)) (s u : Ω → Fin E → ℝ)
    (favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a) (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (htop : ∀ ω, RouteFlips.StrictTopK k (A ω) (s ω) ∧ RouteFlips.StrictTopK k (B ω) (s ω + u ω))
    (hstep : ∀ᵐ ω ∂μ, ∀ e, |u ω e| ≤ C * r / 2)
    (hgapLower : ∀ x, 0 < x → x ≤ x0 →
      cMinus * Real.rpow x β ≤ (μ {ω | RouteFlips.CutoffSmallGap (A ω) (s ω) (τ * x)}).toReal)
    (hgapUpper : ∀ x, 0 < x → x ≤ x0 →
      (μ {ω | RouteFlips.CutoffSmallGap (A ω) (s ω) (τ * x)}).toReal ≤ cPlus * Real.rpow x β)
    (hlowerFlip : {ω | RouteFlips.CutoffSmallGap (A ω) (s ω) (a * r / 2)} ∩ favorable ⊆ {ω | B ω ≠ A ω})
    (hconditional : q * (μ {ω | RouteFlips.CutoffSmallGap (A ω) (s ω) (a * r / 2)}).toReal ≤
      (μ ({ω | RouteFlips.CutoffSmallGap (A ω) (s ω) (a * r / 2)} ∩ favorable)).toReal),
    q * cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ {ω | B ω ≠ A ω}).toReal ∧
      (μ {ω | B ω ≠ A ω}).toReal ≤ cPlus * Real.rpow (C * r / τ) β)
""",
)

ROUTE_FLIP = Claim(
    name="route_flip",
    used_by=("the route primitive's change: the part a re-selection adds over a step (the flip term), beside the "
             "change at the selection held"),
    statement=("A step moves the scores s to s' = s + u and the members' outputs F to F'; A, B are the selections "
               "before and after, H the change at A held and J = R_B(s', F') - R_A(s', F') the flip part (p22 Lemma "
               "1). Proved here: unnormalised weights give J = sum_{B \\ A} s' F' - sum_{A \\ B} s' F', the swapped "
               "members' weighted outputs; and for any selection map S locally constant off a set K (p22 Theorem 16), "
               "S(s + u) != S(s) forces dist(s, K) <= |u| (the segment from s to s + u meets K), so P(flip) <= "
               "P(dist(s, K) <= r) + P(|u| > r) for every r. Its top-k instance: the executed selection "
               "(`Ops.routeSel` on exp s, k <= N) is locally constant off K = the cutoff ties (some top-k set of s "
               "ties an unselected score), so a flip forces dist(s, K) <= |u|_inf. Proved on the executed normalised "
               "top-k route (`Ops.route`, exp scores), and conjoined here, in `route_change_split` (dy = H + J "
               "exactly, |J| <= D times the entering gate mass, 0 if A = B), `route_flip_probability` (a flip forces "
               "the cutoff gap below twice the step's max, the margin form; P(flip) bracketed under an assumed power "
               "law of the gap) and `route_flip_rms` (J vanishes off the flip event, so its RMS is within [jlo, jhi] "
               "sqrt P(flip) when its size on the event is within [jlo, jhi]). Exponent reading: jump + excess / 2, "
               "the jump the routed sum over the swapped members (route_forward's when all k swap, adding as sqrt of "
               "their count: `uncorrelated selected members`), the excess min(0, step - gap) the log of the swapped "
               "fraction (`route margin`). Stated, not proved: the margin's law (the exponent beta = 1 for Gaussian "
               "scores), the crossing, the members' contrast and the sqrt sum."),
    terms=((("jump", F(1)), ("excess", F(1, 2))),),
    regime=ROUTE_MARGIN,
    lean_identity="""(
∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (n : ℕ) (A B : Finset (Fin n)) (s : Fin n → ℝ)
    (F : Fin n → E),
  (∑ e ∈ B, s e • F e) - ∑ e ∈ A, s e • F e
    = (∑ e ∈ B \\ A, s e • F e) - ∑ e ∈ A \\ B, s e • F e) ∧
(∀ {X ι : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] (S : X → ι) (K : Set X),
  (∀ x ∉ K, ∀ᶠ y in nhds x, S y = S x) →
  ∀ x u, S (x + u) ≠ S x → Metric.infDist x K ≤ ‖u‖) ∧
(∀ {Ω X ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [NormedAddCommGroup X] [NormedSpace ℝ X]
    (S : X → ι) (K : Set X) (x u : Ω → X) (r : ℝ),
  (∀ y ∉ K, ∀ᶠ z in nhds y, S z = S y) →
  μ {ω | S (x ω + u ω) ≠ S (x ω)} ≤ μ {ω | Metric.infDist (x ω) K ≤ r} + μ {ω | r < ‖u ω‖}) ∧
(∀ (N k : ℕ), k ≤ N →
  let S := fun t : Fin N → ℝ => Ops.routeSel (fun e => Real.exp (t e)) k none
  let K := {t : Fin N → ℝ | ∃ A, RouteFlips.TopK k A t ∧ ∃ i ∈ A, ∃ j ∉ A, t j = t i}
  (∀ t ∉ K, ∀ᶠ y in nhds t, S y = S t) ∧ ∀ s u, S (s + u) ≠ S s → Metric.infDist s K ≤ ‖u‖) ∧
route_change_split_identity.{0, 0, 0, 0, 0, 0, 0} ∧ route_flip_rms_identity.{0, 0, 0, 0, 0} ∧
  route_flip_probability_identity.{0, 0}
""",
    lean_scaling="""
∀ (N j x : ℝ), 0 < N → (N ^ j) ^ 2 * N ^ x = (N ^ ({c0_jump} * j + {c0_excess} * x)) ^ 2
""",
)

CLAIMS = (ROUTE_CHANGE_SPLIT, ROUTE_FLIP_RMS, ROUTE_FLIP_PROBABILITY, ROUTE_FLIP)

# the attainment bookkeeping of the route rule's flip terms (`positivity.ATTAINS`, merged by `claims/__init__.py`)
_FLIP = "exact: given route crossing; expert contrast"
ATTAINS_ENTRIES: dict[tuple[str, str, str, int, str], str] = {
    # a re-selection (operand 2: the ranking tensor): unsaturated, saturated at the routed sum (its jump, read through
    # route_forward), and the held terms that share a graph part with it
    **{("route", "delta", "route_flip", 0, role): _FLIP
       for role in ("1/2*dx2+factor+x0+x1-1/2*x2", "1/2*dx2+factor+x1-1/2*x2", "factor+x0+x1", "factor+x1",
                    "dx0+factor+x1", "dx0+factor-x0+x1", "dx1+factor", "dx1+factor+x0")},
    **{("route", "delta", "route_forward", 0, role): _FLIP for role in ("factor+x0+x1", "factor+x1")},
}

__all__ = claim_exports(globals())

