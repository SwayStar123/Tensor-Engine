import TensorEngine.OpsReal.Route
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# The executed route is the restricted softmax gate (ties `Gate.lean` to `Ops.route`)

`Ops.route` (`torch_ops.route`) on positive scores `exp s` with `normalize = true` weights the
selected members by `exp s_e / Σ_sel exp s`, i.e. `gate sel s`, and selects a top-`k` set of `s`
(the exponential is increasing). So the smooth/flip decomposition and bounds apply verbatim to the
executed op, feature by feature.
-/

namespace TensorEngine.RouteFlips

open Finset MeasureTheory

/-- The executed normalised route on `exp s` is `routed` over its selection, feature by feature. -/
theorem route_exp_eq_routed {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ)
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

/-- The executed selection on `exp s` is a top-`k` set of `s` (for `k ≤ N`). -/
theorem routeSel_exp_topK {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (hk : k ≤ N) :
    TopK k (Ops.routeSel (fun e => Real.exp (s e)) k none) s := by
  constructor
  · rw [Ops.routeSel_card, Nat.min_eq_left hk]
  · intro i hi j hj
    have h := Ops.routeSel_key_ge (fun e => Real.exp (s e)) k none i hi j hj
    simp only [add_zero] at h
    exact (Real.exp_le_exp).mp h


/-- An executed exp-score route step is exactly smooth plus flip, with a diameter bound per feature. -/
theorem route_exp_change_split {N D : ℕ} (s s' : Fin N → ℝ) (v v' : Fin N → Fin D → ℝ)
    (k : ℕ) (hk0 : 0 < k) (hkN : k ≤ N) (scale diam : ℝ) (c : Fin D)
    (hdiam : ∀ a b, |v' a c - v' b c| ≤ diam) :
    let A := Ops.routeSel (fun e => Real.exp (s e)) k none
    let B := Ops.routeSel (fun e => Real.exp (s' e)) k none
    Ops.route (fun e => Real.exp (s' e)) v' k true scale none c -
        Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * (routed A s' (fun e => v' e c) - routed A s (fun e => v e c)) +
        scale * (routed B s' (fun e => v' e c) - routed A s' (fun e => v' e c)) ∧
      |scale * (routed B s' (fun e => v' e c) - routed A s' (fun e => v' e c))| ≤
        |scale| * (if A = B then 0 else diam) := by
  dsimp only
  rw [route_exp_eq_routed, route_exp_eq_routed]
  constructor
  · rw [change_eq_smooth_add_flip]
    ring
  · rw [abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg scale)
    simpa [Real.norm_eq_abs] using flip_part_le_diam k
      (Ops.routeSel (fun e => Real.exp (s e)) k none)
      (Ops.routeSel (fun e => Real.exp (s' e)) k none) s' (fun e => v' e c) diam hk0
      (Ops.routeSel_card _ _ _ |>.trans (Nat.min_eq_left hkN)) (routeSel_exp_topK s' k hkN)
      (fun a b => by simpa [Real.norm_eq_abs] using hdiam a b)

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

/-- The flip-probability bracket for the executed selection (`Ops.routeSel` on `exp s`) when no cutoff ties occur
before or after the step; the upper bound adds the step's tail `P(∃ e, |u e| > C r / 2)`. -/
theorem route_flip_probability_actual
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsFiniteMeasure μ]
    {N : ℕ} (k : ℕ) (s u : Ω → Fin N → ℝ) (favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a) (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (hnoTie : ∀ ω, (∃ A, StrictTopK k A (s ω)) ∧ ∃ B, StrictTopK k B (s ω + u ω)) :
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
  have htop : ∀ ω, StrictTopK k (sel (s ω)) (s ω) ∧ StrictTopK k (sel (s ω + u ω)) (s ω + u ω) := by
    intro ω
    obtain ⟨⟨A, hA⟩, ⟨B, hB⟩⟩ := hnoTie ω
    have hsA : sel (s ω) = A := routeSel_exp_eq_of_strictTopK k A (s ω) hA
    have hsB : sel (s ω + u ω) = B := routeSel_exp_eq_of_strictTopK k B (s ω + u ω) hB
    exact ⟨hsA ▸ hA, hsB ▸ hB⟩
  exact cutoff_flip_probability μ k (fun ω => sel (s ω)) (fun ω => sel (s ω + u ω)) s u favorable τ r x0 C a q
    cMinus cPlus β hτ hr hC ha hq hscale htop

end TensorEngine.RouteFlips
