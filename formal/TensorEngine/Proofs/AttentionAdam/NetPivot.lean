/- With two or more positions, the step-1 forward W_O pivots of two distinct positions are never both nonzero, for every
   configuration (`step1_pivot_vanishes`).

   The step-1 W_V events are proportional (`Ostar_prop`), so the step-1 inputs A_1p = Σ_r P_1,pr (V_0r − η λ_r g(y)) lie
   in span{A_0q} + ⟨g(y)⟩: the step-0 inputs A_0q = Σ_r P_0,qr V_0r span the V_0r (P_0 is lower triangular with positive
   diagonal, `exists_inv_comb`). Of two such uses, the earlier is in the span of the step-0 inputs or its predecessor
   direction g is, so the later is in the span of the step-0 inputs and the earlier (`not_piv_of_comb`). -/
import TensorEngine.Proofs.AttentionAdam.NetRows

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open AdamNet GenX AttnNet Ops

variable {S d : ℕ} {c : Cfg S d}

/-- A causal softmax row weights its own position. -/
lemma softmax_diag_pos (p : Fin S) (sc : Fin S → ℝ) : 0 < causalSoftmaxRow p sc p := by
  rw [causalSoftmaxRow_eq]
  simp only [le_refl, ↓reduceIte]
  refine div_pos (Real.exp_pos _) (lt_of_lt_of_le (by simpa using Real.exp_pos (sc p))
    (Finset.single_le_sum (f := fun j => if j ≤ p then Real.exp (sc j) else 0)
      (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ p)))

/-- A lower-triangular matrix with nonzero diagonal is invertible: every vector is a fixed combination of the
    images of its entries. -/
lemma exists_inv_comb (P : Fin S → Fin S → ℝ) (hlow : ∀ q r, ¬ r ≤ q → P q r = 0) (hdiag : ∀ q, P q q ≠ 0) :
    ∃ γ : Fin S → Fin S → ℝ, ∀ (V : Fin S → ℝ) (r : Fin S), V r = ∑ q, γ r q * ∑ s, P q s * V s := by
  set M : Matrix (Fin S) (Fin S) ℝ := Matrix.of P
  have hdet : M.det ≠ 0 := by
    rw [Matrix.det_of_isLowerTriangular M fun i j hij => hlow i j (not_le.2 (OrderDual.toDual_lt_toDual.1 hij))]
    exact prod_ne_zero_iff.2 fun q _ => hdiag q
  refine ⟨fun r q => (M⁻¹ : Matrix (Fin S) (Fin S) ℝ) r q, fun V r => ?_⟩
  have h : M⁻¹.mulVec (M.mulVec V) = V := by
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul M (isUnit_iff_ne_zero.2 hdet), Matrix.one_mulVec]
  have hr := congrFun h r
  simp only [Matrix.mulVec, dotProduct, M, Matrix.of_apply] at hr
  exact hr.symm

lemma slot_Y_inj {p p' : Fin S} {t : ℕ} (h : (net c).slot (.Y p) t = (net c).slot (.Y p') t) : p = p' := by
  unfold Net.slot at h
  exact Tg.Y.inj ((net c).N.inj (Nat.add_left_cancel h))

section Pivot

lemma sum_swap_mul {n : ℕ} (P : Fin n → ℝ) (γ : Fin n → Fin n → ℝ) (A : Fin n → ℝ) :
    ∑ r, P r * ∑ s, γ r s * A s = ∑ s, (∑ r, P r * γ r s) * A s := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

variable {T : ℕ}

/-- **The step-1 W_O inputs lie in the step-0 inputs plus one direction**: A_1q = Σ_s B_qs A_0s − η μ_q g(y), with
    coefficients and g independent of q (the step-1 W_V events are proportional). -/
lemma Y1_form (hc : Reg c) (hφ : JointPL ((net c).idealPhi ((net c).Ostar T))) (p₀ : Fin S) {u : ℕ}
    (hu : (net c).slot (.Y p₀) 1 ≤ u) (huK : u ≤ (net c).K T) :
    ∃ (B : Fin S → Fin S → ℝ) (μ : Fin S → ℝ) (g : (Fin u → ℝ) → ℝ), ∀ q, (net c).slot (.Y q) 1 ≤ u → ∀ ξ,
      (net c).pInp T u ((net c).slot (.Y q) 1) ξ =
        ∑ s, B q s * (net c).pInp T u ((net c).slot (.Y s) 0) ξ - c.adam.η * (μ q * g ξ) := by
  set M := (net c).pMom T u
  obtain ⟨γ, hγ⟩ := exists_inv_comb (fun q r => causalSoftmaxRow q (fun k => M ((net c).slot (.s q k) 0)) r)
    (fun q r h => causalSoftmaxRow_masked q _ r h) fun q => (softmax_diag_pos q _).ne'
  refine ⟨fun q s => ∑ r, causalSoftmaxRow q (fun k => M ((net c).slot (.s q k) 1)) r * γ r s,
    fun q => ∑ r, causalSoftmaxRow q (fun k => M ((net c).slot (.s q k) 1)) r * lam c (kap c M) r,
    fun ξ => gStep c T (kap c M) ((net c).pRow T u ξ ((net c).slot .bO 0)), fun q hq ξ => ?_⟩
  have h0 : ∀ s, (net c).slot (.Y s) 0 ≤ u := fun s =>
    (Net.slot_lt_slot_step (net := net c) one_pos (Tg.Y p₀) (Tg.Y s)).le.trans hu
  have ha : ∀ s, (net c).pInp T u ((net c).slot (.Y s) 0) ξ =
      ∑ t, causalSoftmaxRow s (fun k => M ((net c).slot (.s s k) 0)) t * (net c).pRow T u ξ ((net c).slot (.v t) 0) :=
    fun s => inp_Y0 ξ s (h0 s)
  rw [inp_Y1 ξ hc hφ q hq huK]
  have hV : ∀ r, (net c).pRow T u ξ ((net c).slot (.v r) 0) =
      ∑ s, γ r s * (net c).pInp T u ((net c).slot (.Y s) 0) ξ := fun r =>
    (hγ (fun r => (net c).pRow T u ξ ((net c).slot (.v r) 0)) r).trans (sum_congr rfl fun s _ => by rw [ha s])
  simp only [mul_sub, sum_sub_distrib]
  congr 1
  · simp only [hV]
    exact sum_swap_mul _ _ _
  · simp only [mul_sum, sum_mul]
    exact sum_congr rfl fun _ _ => by ring

/-- **The earlier of two step-1 W_O pivots, or the later, vanishes.** -/
lemma pair_aux (hc : Reg c) (hT : 1 ≤ T) {p p' : Fin S} (hlt : (net c).slot (.Y p) 1 < (net c).slot (.Y p') 1) :
    ¬ ((net c).piv T ((net c).slot (.Y p) 1) ∧ (net c).piv T ((net c).slot (.Y p') 1)) := by
  rintro ⟨hp, hp'⟩
  have hφ := Net.jointPL_idealPhi (net_reg hc) (Net.outerPL_star T (net_reg hc).pw)
  set u := (net c).slot (.Y p') 1
  obtain ⟨B, μ, g, hB⟩ := Y1_form hc hφ p' (u := u) le_rfl (Net.slot_lt_K hT _).le
  have h0 : ∀ q r, (net c).slot (.Y q) 0 < (net c).slot (.Y r) 1 := fun q r => Net.slot_lt_slot_step (net := net c) one_pos (Tg.Y r) (Tg.Y q)
  by_cases hμ : c.adam.η * μ p = 0
  · refine Net.not_piv_of_comb hφ hlt.le (fun q => (net c).slot (.Y q) 0) (fun q => h0 q p)
      (fun q => cls_Y T q p 0 1) (B p) (fun ξ => ?_) hp
    rw [hB p hlt.le ξ, ← mul_assoc, hμ, zero_mul, sub_zero]
  · have hμp : μ p ≠ 0 := right_ne_zero_of_mul hμ
    obtain ⟨ν, hν⟩ : ∃ ν, ν * μ p = μ p' := ⟨μ p' / μ p, div_mul_cancel₀ _ hμp⟩
    refine Net.not_piv_of_comb hφ le_rfl (Fin.cons ((net c).slot (.Y p) 1) fun q => (net c).slot (.Y q) 0)
      (fun i => Fin.cases hlt (fun q => h0 q p') i) (fun i => Fin.cases (cls_Y T p p' 1 1) (fun q => cls_Y T q p' 0 1) i)
      (Fin.cons ν fun q => B p' q - ν * B p q) (fun ξ => ?_) hp'
    rw [Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ, sub_mul, sum_sub_distrib]
    rw [hB p' le_rfl ξ, hB p hlt.le ξ]
    have e : ∑ q, ν * B p q * (net c).pInp T u ((net c).slot (.Y q) 0) ξ =
        ν * ∑ q, B p q * (net c).pInp T u ((net c).slot (.Y q) 0) ξ := by
      rw [mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    rw [e]
    linear_combination (c.adam.η * g ξ) * hν

end Pivot

/-- **With two or more positions, two step-1 forward pivots of W_O never both survive**, for every configuration
    (`Reg` only): the limit inputs A_1p, A_1p' are not both outside the span of the earlier inputs of their class. -/
theorem step1_pivot_vanishes (c : Cfg S d) (T : ℕ) (hT : 1 ≤ T) (hc : Reg c) (p p' : Fin S) (hpp : p ≠ p') :
    ¬ ((net c).piv T ((net c).slot (.Y p) 1) ∧ (net c).piv T ((net c).slot (.Y p') 1)) := by
  rcases lt_trichotomy ((net c).slot (.Y p) 1) ((net c).slot (.Y p') 1) with h | h | h
  · exact pair_aux hc hT h
  · exact absurd (slot_Y_inj h) hpp
  · exact fun ⟨a, b⟩ => pair_aux hc hT h ⟨b, a⟩

end TensorEngine.Programs.AttentionAdam.AsNet
