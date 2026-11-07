import TensorEngine.OpsReal.Route
import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.RouteFlips.FlipMoments

/-!
# The executed route is the restricted softmax gate (ties `Gate.lean` to `Ops.route`)

`Ops.route` (`torch_ops.route`) on positive scores `exp s` with `normalize = true` weights the
selected members by `exp s_e / Σ_sel exp s`, i.e. `gate sel s`, and selects a top-`k` set of `s`
(the exponential is increasing). So the smooth/flip decomposition and bounds apply verbatim to the
executed op's output as a Euclidean vector of features.
-/

namespace TensorEngine.RouteFlips

open Finset MeasureTheory

/-- One feature of the executed normalised route on `exp s` is `routed` over its selection. -/
private theorem route_exp_apply {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ)
    (c : Fin D) :
    Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * routed (Ops.routeSel (fun e => Real.exp (s e)) k none) s (fun e => v e c) := by
  rw [Ops.route_apply]
  unfold Ops.routeWeight routed gate
  rw [Ops.route_foldl_sum]
  · simp only [↓reduceIte, smul_eq_mul]
    unfold Ops.routeSel
    rw [← Finset.sum_subset (Finset.subset_univ
      (Ops.routeIndices (fun e => Real.exp (s e)) k none).toFinset)]
    · apply congrArg (scale * ·)
      apply Finset.sum_congr rfl
      intro e he
      simp only [List.mem_toFinset] at he
      simp [he]
    · intro e _ he
      simp [he]
  · exact Ops.routeIndices_nodup _ _ _

/-- The executed normalised route on `exp s`, as a Euclidean vector of features, is `scale • routed` over its
selection with the expert outputs as vectors. -/
theorem route_exp_eq_routed {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ) :
    (WithLp.toLp 2 (Ops.route (fun e => Real.exp (s e)) v k true scale none) : EuclideanSpace ℝ (Fin D)) =
      scale • routed (Ops.routeSel (fun e => Real.exp (s e)) k none) s
        (fun e => (WithLp.toLp 2 (v e) : EuclideanSpace ℝ (Fin D))) := by
  ext c
  simp [route_exp_apply, routed, Finset.sum_apply]

/-- The executed selection on `exp s` is a top-`k` set of `s` (for `k ≤ N`). -/
theorem routeSel_exp_topK {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (hk : k ≤ N) :
    TopK k (Ops.routeSel (fun e => Real.exp (s e)) k none) s := by
  constructor
  · rw [Ops.routeSel_card, Nat.min_eq_left hk]
  · intro i hi j hj
    have h := Ops.routeSel_key_ge (fun e => Real.exp (s e)) k none i hi j hj
    simp only [add_zero] at h
    exact (Real.exp_le_exp).mp h


/-- An executed exp-score route step, as a Euclidean vector of features, is exactly smooth plus flip, with the flip
part at most `|scale|` times the expert diameter. -/
theorem route_exp_change_split {N D : ℕ} (s s' : Fin N → ℝ) (v v' : Fin N → Fin D → ℝ)
    (k : ℕ) (hk0 : 0 < k) (hkN : k ≤ N) (scale diam : ℝ) :
    let A := Ops.routeSel (fun e => Real.exp (s e)) k none
    let B := Ops.routeSel (fun e => Real.exp (s' e)) k none
    let F := fun e => (WithLp.toLp 2 (v e) : EuclideanSpace ℝ (Fin D))
    let F' := fun e => (WithLp.toLp 2 (v' e) : EuclideanSpace ℝ (Fin D))
    (∀ a b, ‖F' a - F' b‖ ≤ diam) →
    (WithLp.toLp 2 (Ops.route (fun e => Real.exp (s' e)) v' k true scale none) : EuclideanSpace ℝ (Fin D)) -
        WithLp.toLp 2 (Ops.route (fun e => Real.exp (s e)) v k true scale none) =
      scale • (routed A s' F' - routed A s F) + scale • (routed B s' F' - routed A s' F') ∧
      ‖scale • (routed B s' F' - routed A s' F')‖ ≤ |scale| * (if A = B then 0 else diam) := by
  intro A B F F' hdiam
  rw [route_exp_eq_routed, route_exp_eq_routed]
  constructor
  · rw [← smul_sub, ← smul_add]
    exact congrArg (scale • ·) (change_eq_smooth_add_flip A B s s' F F')
  · rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (flip_part_le_diam k A B s' F' diam hk0
      (Ops.routeSel_card _ _ _ |>.trans (Nat.min_eq_left hkN)) (routeSel_exp_topK s' k hkN) hdiam) (abs_nonneg scale)

/-- Nonvacuity of the Gram condition: a norm identity giving it with `λ = Λ = 1` for all `x` when the expert outputs
are one-hot (`D = N`). In general `λ > 0` on a flip needs `D ≥ |A ∪ B| - 1` (`D ≥ 2k - 1` suffices). -/
theorem onehot_gram {N : ℕ} (x : Fin N → ℝ) :
    ‖∑ e, x e • (WithLp.toLp 2 (fun c : Fin N => if e = c then (1 : ℝ) else 0) : EuclideanSpace ℝ (Fin N))‖ ^ 2 =
      ∑ e, x e ^ 2 := by
  have h : ∑ e, x e • (WithLp.toLp 2 (fun c : Fin N => if e = c then (1 : ℝ) else 0) : EuclideanSpace ℝ (Fin N)) =
      WithLp.toLp 2 x := by
    ext c
    simp [Finset.sum_apply]
  rw [h, EuclideanSpace.norm_sq_eq]
  simp

/-- The flip moment bracket on the executed route: `J`, its post-step vector output minus the same step with the
selection held at the old one, is `scale` times the routed flip part, so with the Gram and span conditions on `G`,
`scale² c (p − P(Φ \ G)) ≤ E‖J‖² ≤ 2 scale² Λ p + E[‖J‖²; Φ \ G]`, `c = 2λe^{-2B0}/k²`, `Φ` the flip event. -/
theorem route_exp_flip_sq_moment_bounds {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {N D : ℕ} (k : ℕ) (hk0 : 0 < k) (hkN : k ≤ N) (scale : ℝ) (s s' : Ω → Fin N → ℝ)
    (v' : Ω → Fin N → Fin D → ℝ) (lam Lam B0 : ℝ) (hLam : 0 ≤ Lam) (G : Set Ω) (hG : MeasurableSet G) :
    let A := fun ω => Ops.routeSel (fun e => Real.exp (s ω e)) k none
    let B := fun ω => Ops.routeSel (fun e => Real.exp (s' ω e)) k none
    let F' := fun ω e => (WithLp.toLp 2 (v' ω e) : EuclideanSpace ℝ (Fin D))
    let J := fun ω => (WithLp.toLp 2 (Ops.route (fun e => Real.exp (s' ω e)) (v' ω) k true scale none) :
      EuclideanSpace ℝ (Fin D)) - scale • routed (A ω) (s' ω) (F' ω)
    MeasurableSet {ω | B ω ≠ A ω} →
    Integrable (fun ω => ‖J ω‖ ^ 2) μ →
    (∀ ω ∈ G, ∀ i ∈ A ω ∪ B ω, ∀ j ∈ A ω ∪ B ω, s' ω i - s' ω j ≤ B0) →
    (∀ ω ∈ G, ∀ x : Fin N → ℝ, (∀ e ∉ A ω ∪ B ω, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' ω e‖ ^ 2 ∧ ‖∑ e, x e • F' ω e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2) →
    2 * (scale ^ 2 * lam) * Real.exp (-2 * B0) / k ^ 2 *
        ((μ {ω | B ω ≠ A ω}).toReal - (μ ({ω | B ω ≠ A ω} \ G)).toReal) ≤ ∫ ω, ‖J ω‖ ^ 2 ∂μ ∧
      ∫ ω, ‖J ω‖ ^ 2 ∂μ ≤
        2 * (scale ^ 2 * Lam) * (μ {ω | B ω ≠ A ω}).toReal + ∫ ω in {ω | B ω ≠ A ω} \ G, ‖J ω‖ ^ 2 ∂μ := by
  intro A B F' J hΦ hJ hspan hgram
  have hsmul : ∀ ω (C : Finset (Fin N)), routed C (s' ω) (fun e => scale • F' ω e) =
      scale • routed C (s' ω) (F' ω) := fun ω C => by
    simp only [routed, Finset.smul_sum, smul_comm scale]
  have hJeq : J = fun ω => routed (B ω) (s' ω) (fun e => scale • F' ω e) -
      routed (A ω) (s' ω) (fun e => scale • F' ω e) := by
    funext ω
    simp only [J, F', B, route_exp_eq_routed, hsmul]
  have hgram' : ∀ ω ∈ G, ∀ x : Fin N → ℝ, (∀ e ∉ A ω ∪ B ω, x e = 0) → ∑ e, x e = 0 →
      scale ^ 2 * lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • scale • F' ω e‖ ^ 2 ∧
        ‖∑ e, x e • scale • F' ω e‖ ^ 2 ≤ scale ^ 2 * Lam * ∑ e, x e ^ 2 := by
    intro ω hω x hx hx0
    have hnorm : ‖∑ e, x e • scale • F' ω e‖ ^ 2 = scale ^ 2 * ‖∑ e, x e • F' ω e‖ ^ 2 := by
      simp only [smul_comm (x _) scale, ← Finset.smul_sum, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    obtain ⟨hl, hu⟩ := hgram ω hω x hx hx0
    rw [hnorm, mul_assoc, mul_assoc]
    exact ⟨mul_le_mul_of_nonneg_left hl (sq_nonneg _), mul_le_mul_of_nonneg_left hu (sq_nonneg _)⟩
  rw [hJeq] at hJ ⊢
  exact routed_flip_sq_moment_bounds k hk0 A B s' (fun ω e => scale • F' ω e) (scale ^ 2 * lam) (scale ^ 2 * Lam)
    B0 (by positivity) G hG hΦ (fun ω => Ops.routeSel_card _ _ _ |>.trans (Nat.min_eq_left hkN))
    (fun ω => routeSel_exp_topK (s' ω) k hkN) hJ hspan hgram'

/-- Without a cutoff tie the executed selection on `exp s` is the strict top-`k` set of `s`. -/
theorem routeSel_exp_eq_of_strictTopK {N : ℕ} (k : ℕ) (A : Finset (Fin N)) (s : Fin N → ℝ)
    (hA : StrictTopK k A s) : Ops.routeSel (fun e => Real.exp (s e)) k none = A := by
  have hkN : k ≤ N := hA.1 ▸ (card_le_univ A).trans_eq (Fintype.card_fin N)
  have hsel := routeSel_exp_topK s k hkN
  apply eq_of_subset_of_card_le _ (by rw [hsel.1, hA.1])
  intro i hi
  by_contra hiA
  obtain ⟨j, hjA, hjsel⟩ : ∃ j ∈ A, j ∉ Ops.routeSel (fun e => Real.exp (s e)) k none := by
    by_contra hn
    push Not at hn
    exact hiA (eq_of_subset_of_card_le hn (by rw [hsel.1, hA.1]) ▸ hi)
  exact absurd (hsel.2 i hi j hjsel) (not_le.2 (hA.2 j hjA i hiA))

/-- The flip-probability bracket for the executed selection (`Ops.routeSel` on `exp s`) when cutoff ties before or
after the step are null (e.g. `s` and `s + u` with densities); the upper bound adds the step's tail
`P(∃ e, |u e| > C r / 2)`. -/
theorem route_flip_probability_actual
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsFiniteMeasure μ]
    {N : ℕ} (k : ℕ) (s u : Ω → Fin N → ℝ) (favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a) (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (hnoTie : ∀ᵐ ω ∂μ, (∃ A, StrictTopK k A (s ω)) ∧ ∃ B, StrictTopK k B (s ω + u ω)) :
    let sel := fun t : Fin N → ℝ => Ops.routeSel (fun e => Real.exp (t e)) k none
    (∀ x, 0 < x → x ≤ x0 →
      cMinus * Real.rpow x β ≤ (μ {ω | CutoffSmallGap (sel (s ω)) (s ω) (τ * x)}).toReal) →
    (∀ x, 0 < x → x ≤ x0 →
      (μ {ω | CutoffSmallGap (sel (s ω)) (s ω) (τ * x)}).toReal ≤ cPlus * Real.rpow x β) →
    {ω | CutoffSmallGap (sel (s ω)) (s ω) (a * r / 2)} ∩ favorable ⊆ {ω | sel (s ω + u ω) ≠ sel (s ω)} →
    q * (μ {ω | CutoffSmallGap (sel (s ω)) (s ω) (a * r / 2)}).toReal ≤
      (μ ({ω | CutoffSmallGap (sel (s ω)) (s ω) (a * r / 2)} ∩ favorable)).toReal →
    q * cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ {ω | sel (s ω + u ω) ≠ sel (s ω)}).toReal ∧
      (μ {ω | sel (s ω + u ω) ≠ sel (s ω)}).toReal ≤
        cPlus * Real.rpow (C * r / τ) β + (μ {ω | ∃ e, C * r / 2 < |u ω e|}).toReal := by
  intro sel
  have htop : ∀ᵐ ω ∂μ, StrictTopK k (sel (s ω)) (s ω) ∧ StrictTopK k (sel (s ω + u ω)) (s ω + u ω) := by
    filter_upwards [hnoTie] with ω ⟨⟨A, hA⟩, ⟨B, hB⟩⟩
    have hsA : sel (s ω) = A := routeSel_exp_eq_of_strictTopK k A (s ω) hA
    have hsB : sel (s ω + u ω) = B := routeSel_exp_eq_of_strictTopK k B (s ω + u ω) hB
    exact ⟨hsA ▸ hA, hsB ▸ hB⟩
  exact cutoff_flip_probability μ k (fun ω => sel (s ω)) (fun ω => sel (s ω + u ω)) s u favorable τ r x0 C a q
    cMinus cPlus β hτ hr hC ha hq hscale htop

end TensorEngine.RouteFlips
