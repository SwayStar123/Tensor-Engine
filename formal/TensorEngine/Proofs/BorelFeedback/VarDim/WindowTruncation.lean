import TensorEngine.Proofs.BorelFeedback.VarDim.EmpiricalPolyBudget

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimRate VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}

/-- Coarse polynomial moments of the global budget. The exponent need not be
    sharp because the minimum-width tail has every order. -/
lemma width_budget_integrable (s : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ n : PosProfile C,
      Integrable (fun W : Draw M n => (widthEntryBudget n W)^s) (matsLaw M (Width n)) ∧
      (∫ W : Draw M n, (widthEntryBudget n W)^s ∂matsLaw M (Width n)) ≤
        A*(1+(Width n : ℝ))^(s+2) := by
  by_cases hs : s = 0
  · subst s
    refine ⟨1,zero_le_one,fun n => ⟨by simp,?_⟩⟩
    simp only [pow_zero,integral_const,probReal_univ,one_smul,one_mul]
    exact one_le_pow₀ (le_add_of_nonneg_right (Nat.cast_nonneg _))
  · let J := ∫ x : ℝ, (1+|x|)^s ∂gaussianReal 0 1
    have hJ : 0 ≤ J := integral_nonneg fun _ => by positivity
    let A := (2:ℝ)^(s-1)*(1+(M:ℝ)*J)
    refine ⟨A,by dsimp [A]; positivity,fun n => ?_⟩
    let μ := matsLaw M (Width n)
    let N : ℝ := Width n
    let X (W : Draw M n) := (2:ℝ)^(s-1)*((1+N)^s+‖W‖^s)
    obtain ⟨hI,hBound⟩ := matrix_sup_power_integral (M := M) n s (Nat.pos_of_ne_zero hs)
    have hX : Integrable X μ := ((integrable_const ((1+N)^s)).add hI).const_mul _
    have hX0 (W : Draw M n) : (widthEntryBudget n W)^s ≤ X W :=
      add_pow_le (by positivity) (norm_nonneg W) s
    have hY : Integrable (fun W : Draw M n => (widthEntryBudget n W)^s) μ := by
      refine hX.mono' (by unfold widthEntryBudget; fun_prop) (ae_of_all _ fun W => ?_)
      rw [Real.norm_of_nonneg (pow_nonneg (zero_le_one.trans (widthEntryBudget_one_le n W)) _)]
      exact hX0 W
    refine ⟨hY,(integral_mono hY hX hX0).trans ?_⟩
    unfold X A
    rw [integral_const_mul,integral_add (integrable_const _) hI]
    simp only [integral_const,probReal_univ,one_smul]
    rw [mul_assoc ((2 : ℝ)^(s-1))]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    have h₁ : (1+N)^s ≤ (1+N)^(s+2) :=
      pow_le_pow_right₀ (by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) (Width n)]) (by omega)
    have h₂ : N^2 ≤ (1+N)^(s+2) := by
      refine (pow_le_pow_left₀ (by dsimp [N]; positivity) (by linarith : N ≤ 1+N) 2).trans ?_
      exact pow_le_pow_right₀ (by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) (Width n)]) (by omega)
    have hh := mul_le_mul_of_nonneg_left h₂ (mul_nonneg (Nat.cast_nonneg (α := ℝ) M) hJ)
    rw [add_mul,one_mul]
    refine add_le_add h₁ (hBound.trans ?_)
    change (M : ℝ)*N^2*J ≤ ((M : ℝ)*J)*(1+N)^(s+2)
    rwa [mul_right_comm]

lemma width_poly_integrable {Y : ∀ n : PosProfile C, Draw M n → ℝ}
    (hY : WidthPoly Y) (hm : ∀ n, Measurable (Y n)) (q : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n,
      Integrable (fun W => |Y n W|^q) (matsLaw M (Width n)) ∧
      (∫ W, |Y n W|^q ∂matsLaw M (Width n)) ≤ A*(1+(Width n : ℝ))^d := by
  obtain ⟨A,hA,d,hY⟩ := hY
  obtain ⟨B,hB,hMom⟩ := width_budget_integrable (M := M) (C := C) (d*q)
  refine ⟨A^q*B,by positivity,d*q+2,fun n => ?_⟩
  have h₀ (W : Draw M n) : |Y n W|^q ≤ A^q*(widthEntryBudget n W)^(d*q) := by
    exact (pow_le_pow_left₀ (abs_nonneg _) (hY n W) q).trans_eq (by rw [mul_pow,← pow_mul])
  obtain ⟨hi,hb⟩ := hMom n
  have hI : Integrable (fun W => |Y n W|^q) (matsLaw M (Width n)) :=
    (hi.const_mul (A^q)).mono' (((hm n).abs).pow_const q).aestronglyMeasurable
      (ae_of_all _ fun W => by rw [Real.norm_of_nonneg (by positivity)]; exact h₀ W)
  refine ⟨hI,(integral_mono hI (hi.const_mul _) h₀).trans ?_⟩
  rw [integral_const_mul,mul_assoc]
  exact mul_le_mul_of_nonneg_left hb (pow_nonneg hA _)

/-- Integer-power truncation turns a crude maximum-width moment bound into a
    uniform bound on every set with polynomially bounded width ratios. -/
lemma uniform_moments_of_width_tail {S : Set (PosProfile C)}
    {Y : ∀ n : PosProfile C, Draw M n → ℝ}
    (hm : ∀ n, Measurable (Y n)) (hY : WidthPoly Y) (h₀ : ∀ n W, 0 ≤ Y n W)
    {B : ℝ} (hB : 0 ≤ B)
    (hTail : Rate (Filter.principal S) (fun n => matsLaw M (Width n) {W | B < Y n W}))
    {C₀ : ℝ} (hC₀ : 0 ≤ C₀) (D : ℕ)
    (hW : ∀ n ∈ S, 1+(Width n : ℝ) ≤ C₀*(minDim n.1 : ℝ)^D) (q : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ n ∈ S,
      Integrable (fun W => Y n W^q) (matsLaw M (Width n)) ∧
      (∫ W, Y n W^q ∂matsLaw M (Width n)) ≤ A := by
  by_cases hq : q = 0
  · subst q
    exact ⟨1,zero_le_one,fun n hn => by simp⟩
  obtain ⟨A,hA,b,hI⟩ := width_poly_integrable hY hm q
  obtain ⟨E,hE,d,hMom⟩ := width_poly_integrable hY hm (2*q)
  let s := D*d
  obtain ⟨R,hR,hTail⟩ := hTail (s*q)
  refine ⟨B^q+R.toReal+E*C₀^d,by positivity,fun n hn => ?_⟩
  have hI' : Integrable (fun W => Y n W^q) (matsLaw M (Width n)) := by
    have h : (fun W => |Y n W|^q) = fun W => Y n W^q :=
      funext fun W => by rw [abs_of_nonneg (h₀ n W)]
    exact h ▸ (hI n).1
  refine ⟨hI',?_⟩
  let μ := matsLaw M (Width n)
  let m := (minDim n.1 : ℝ)
  let L := m^s
  let T : Set (Draw M n) := {W | B < Y n W}
  have hmin : 1 ≤ minDim n.1 := minDim_pos n.2
  have hm₀ : 1 ≤ m := by
    unfold m
    exact_mod_cast hmin
  have hL : 0 < L := pow_pos (zero_lt_one.trans_le hm₀) _
  have hT : MeasurableSet T := measurableSet_lt measurable_const (hm n)
  have hPoint (W : Draw M n) :
      Y n W^q ≤ B^q+T.indicator (fun _ => L^q) W + (L^q)⁻¹*Y n W^(2*q) := by
    by_cases h₁ : W ∈ T
    · rw [Set.indicator_of_mem h₁]
      by_cases h₂ : Y n W ≤ L
      · linarith [pow_le_pow_left₀ (h₀ n W) h₂ q,mul_nonneg (inv_nonneg.2 (pow_nonneg hL.le q))
          (pow_nonneg (h₀ n W) (2*q)),pow_nonneg hB q]
      · have hy : L^q ≤ Y n W^q := pow_le_pow_left₀ hL.le (le_of_not_ge h₂) q
        have hy' : Y n W^q ≤ (L^q)⁻¹*Y n W^(2*q) := by
          rw [← div_eq_inv_mul,le_div_iff₀ (pow_pos hL _)]
          rw [mul_comm 2 q, pow_mul, sq]
          exact mul_le_mul_of_nonneg_left hy (pow_nonneg (h₀ n W) _)
        linarith [pow_nonneg hB q,pow_nonneg hL.le q]
    · rw [Set.indicator_of_notMem h₁,add_zero]
      exact (pow_le_pow_left₀ (h₀ n W) (le_of_not_gt h₁) q).trans
        (le_add_of_nonneg_right (mul_nonneg (by positivity) (pow_nonneg (h₀ n W) _)))
  have h2 : Integrable (fun W => Y n W^(2*q)) μ := by
    simpa only [abs_of_nonneg (h₀ n _)] using (hMom n).1
  have hTail' : μ T ≤ R / (minDim n.1 : ℝ≥0∞)^(s*q) := Filter.eventually_principal.1 hTail n hn
  have hR' : L^q*μ.real T ≤ R.toReal := by
    have hne : (minDim n.1 : ℝ≥0∞) ≠ 0 := Nat.cast_ne_zero.mpr (minDim_pos n.2).ne'
    have hreal := ENNReal.toReal_mono (ENNReal.div_ne_top hR (pow_ne_zero _ hne)) hTail'
    rw [ENNReal.toReal_div,ENNReal.toReal_pow,ENNReal.toReal_natCast] at hreal
    dsimp only [measureReal_def]
    rw [show L^q = m^(s*q) from (pow_mul _ _ _).symm,mul_comm]
    exact (le_div_iff₀ (pow_pos (zero_lt_one.trans_le hm₀) _)).1 hreal
  have hMom' : (∫ W, Y n W^(2*q) ∂μ) ≤ E*(1+(Width n : ℝ))^d := by
    simpa only [abs_of_nonneg (h₀ n _)] using (hMom n).2
  have hLast : (L^q)⁻¹*(∫ W, Y n W^(2*q) ∂μ) ≤ E*C₀^d := by
    have hh := hMom'.trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (hW n hn) _) hE)
    have hdiv : 0 < L^q := pow_pos hL _
    rw [← div_eq_inv_mul,div_le_iff₀ hdiv]
    refine hh.trans ?_
    rw [mul_pow,← pow_mul]
    change E*(C₀^d*m^s) ≤ _
    have hPow : m^s ≤ L^q := by
      dsimp only [L]
      simpa only [pow_one] using pow_le_pow_right₀ (one_le_pow₀ hm₀) (Nat.pos_of_ne_zero hq)
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_left hPow (by positivity)
  have hK : Integrable (fun W => (B^q+T.indicator (fun _ => L^q) W)+(L^q)⁻¹*Y n W^(2*q)) μ :=
    ((integrable_const _).add ((integrable_const _).indicator hT)).add (h2.const_mul _)
  refine (integral_mono hI' hK hPoint).trans ?_
  have hLq : Integrable (T.indicator (fun _ => L^q)) μ := (integrable_const _).indicator hT
  have hSum : Integrable (fun W => B^q+T.indicator (fun _ => L^q) W) μ :=
    (integrable_const _).add hLq
  rw [integral_add hSum (h2.const_mul (L^q)⁻¹), integral_add (integrable_const (B^q)) hLq,
    integral_const,probReal_univ,one_smul,
    integral_indicator hT,setIntegral_const,smul_eq_mul,mul_comm (μ.real T),integral_const_mul]
  linarith

end TensorEngine.BorelFeedback.VarDim
