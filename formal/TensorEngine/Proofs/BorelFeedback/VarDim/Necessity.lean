import TensorEngine.Proofs.BorelFeedback.VarDim.GaussianFourth
import TensorEngine.Proofs.AttnBall.SmallBall
import TensorEngine.Proofs.L2Basics
import TensorEngine.Proofs.BorelFeedback.VarDim.WickWalk
import TensorEngine.Proofs.BorelFeedback.VarDim.Refocusing
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectNecessity

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}

variable (U : Usage C M)


private lemma poly_lower_tail {ι : Type} [Fintype ι] {d : ℕ} {f : (ι → ℝ) → ℝ}
    (hf : PosPoly (d+1) f) {b : ℝ} (hb : 0 < b) (hm : b ≤ ∫ x, f x ∂stdG ι) :
    (1 : ℝ≥0∞) / (16 * 9 ^ d) ≤ stdG ι {x | b / 2 ≤ |f x|} := by
  let μ := stdG ι
  letI : MeasureSpace (ι → ℝ) := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure (ι → ℝ)) :=
    inferInstanceAs (IsProbabilityMeasure (stdG ι))
  let Y (x : ι → ℝ) := f x ^ 2
  have hmf : Measurable f := by
    have aux {k} {g : (ι → ℝ) → ℝ} (h : PosPoly k g) : Measurable g := by
      induction h with
      | zero => exact measurable_const
      | one => exact measurable_const
      | step i _ ih => exact (measurable_pi_apply i).mul ih
      | add _ _ h₁ h₂ => exact h₁.add h₂
      | scale _ _ ih => exact measurable_const.mul ih
    exact aux hf
  have hmy : Measurable Y := hmf.pow_const 2
  have hL : MemLp f 2 μ := (memLp_two_iff_integrable_sq hmf.aestronglyMeasurable).2 hf.sq.integrable
  have hY : MemLp Y 2 μ := (memLp_two_iff_integrable_sq hmy.aestronglyMeasurable).2 hf.sq.sq.integrable
  let m := ∫ x, Y x ∂μ
  let v := ∫ x, Y x ^ 2 ∂μ
  have hm' : b^2 ≤ m := (pow_le_pow_left₀ hb.le hm 2).trans (L2.sq_integral_le hL)
  have hpos : 0 < m := (sq_pos_of_pos hb).trans_le hm'
  have hv : 0 < v := (sq_pos_of_pos hpos).trans_le (L2.sq_integral_le hY)
  have h4 : v ≤ 9^(d+1)*m^2 := by
    unfold v m Y
    simp only [← pow_mul,show 2*2 = 4 from rfl]
    exact hf.fourth
  let T := {x : ι → ℝ | (1/4:ℝ)*m ≤ Y x}
  have hp : (1-1/4)^2 * m^2 / v ≤ (μ T).toReal :=
    paley_zygmund_identity_holds Y (1/4) hmy.stronglyMeasurable hY
      (fun x => sq_nonneg _) hpos (by norm_num) (by norm_num)
  have ht : T ⊆ {x | b / 2 ≤ |f x|} := by
    intro x hx
    change (1/4:ℝ)*m ≤ f x ^ 2 at hx
    change b / 2 ≤ |f x|
    apply le_of_sq_le_sq _ (abs_nonneg _)
    rw [sq_abs]
    linarith
  refine le_trans ?_ (measure_mono (μ := μ) ht)
  apply (ENNReal.toReal_le_toReal (ENNReal.div_ne_top (by norm_num) (by positivity))
    (measure_ne_top _ _)).1
  refine le_trans ?_ hp
  rw [ENNReal.toReal_div,ENNReal.toReal_mul,ENNReal.toReal_pow]
  norm_num
  rw [← div_eq_inv_mul,div_le_div_iff₀ (by positivity) hv]
  rw [pow_succ] at h4
  linarith

/-- Gaussian polynomial hypercontractivity plus Paley–Zygmund gives the uniform lower tail. -/
lemma refocusing_lower_tail {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C)
    (hm : Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n)) :
    (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width n) {W | Refocusing.monomial U T n / 2 ≤ |chainMean U T.chain k n W|} := by
  obtain ⟨ho,hl,hc⟩ := refocusing_chain_order U T
  have hf : PosPoly T.chain.length (chainMean U T.chain k n) :=
    chain_mean_poly U n T.derive.chain ho hc
  have hlen : 2*T.right.length = (2*T.right.length-1)+1 := by
    have hr : 0 < T.right.length := by simp [Refocusing.right]
    omega
  rw [hl,hlen] at hf
  have hp : 0 < Refocusing.monomial U T n := by
    apply List.prod_pos
    intro x hx
    obtain ⟨j,_,rfl⟩ := List.mem_map.1 hx
    exact Real.sqrt_pos.2 (div_pos (Nat.cast_pos.2 (n.2 _)) (Nat.cast_pos.2 (n.2 _)))
  exact poly_lower_tail hf hp hm

/-- An unbounded monomial and its positive lower tail rule out tightness, not moving-centre tracking. -/
lemma refocusing_not_tight {k r : ℕ} (T : Refocusing U k r) (n : ℕ → PosProfile C)
    (hm : Tendsto (fun j => Refocusing.monomial U T (n j)) atTop atTop)
    (hl : ∀ j, (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width (n j)) {W | Refocusing.monomial U T (n j) / 2 ≤ |chainMean U T.chain k (n j) W|}) :
    ¬ ScheduleTight n (fun j => chainMean U T.chain k (n j)) := by
  intro ht
  let d : ℝ≥0∞ := 1 / (16 * 9 ^ (2*T.right.length-1))
  have hd : 0 < d := ENNReal.div_pos one_ne_zero (by
    apply ENNReal.mul_ne_top (by norm_num)
    exact ENNReal.pow_ne_top (by norm_num))
  obtain ⟨B, hB⟩ := ht (d / 2) (ENNReal.div_pos hd.ne' (by norm_num))
  obtain ⟨j, hj⟩ := (tendsto_atTop.1 hm (2 * B + 1)).exists
  have hsub : {W | Refocusing.monomial U T (n j) / 2 ≤ |chainMean U T.chain k (n j) W|} ⊆
      {W | B < |chainMean U T.chain k (n j) W|} := by
    intro W hW
    simp only [Set.mem_setOf_eq] at hW ⊢
    linarith
  have hb : d ≤ d / 2 := (hl j).trans ((measure_mono hsub).trans (hB j))
  have hfin : d ≠ ⊤ := by
    unfold d
    exact ENNReal.div_ne_top (by norm_num) (by positivity)
  exact (not_lt_of_ge hb) (ENNReal.half_lt_self hd.ne' hfin)

/-- The one-class growing schedule realizes the exponent, even when the root edge is a self-loop. -/
lemma refocusing_exponent_schedule {k r : ℕ} (T : Refocusing U k r) (a : C)
    (ha : 0 < Refocusing.exponent U T a) : Tendsto (fun j => Refocusing.monomial U T (wideClass a j)) atTop atTop := by
  have h : ∀ j (l : List ℕ),
      (l.map fun i => √(((wideClass a j).1 (U.skeleton.inputClass i) : ℝ) /
        (wideClass a j).1 (U.skeleton.outputClass i))).prod =
        √((j : ℝ) + 1) ^ (((l.filter fun i => U.skeleton.inputClass i == a).length : ℤ) -
          (l.filter fun i => U.skeleton.outputClass i == a).length) := by
    intro j l
    let x := √((j : ℝ) + 1)
    have hx : 0 < x := Real.sqrt_pos.2 (by positivity)
    have hxx : x ^ 2 = (j : ℝ) + 1 := Real.sq_sqrt (by positivity)
    have hw (c : C) : ((wideClass a j).1 c : ℝ) = if c = a then (x ^ 2) ^ 2 else x ^ 2 := by
      simp [wideClass, hxx, Nat.cast_ite]
    induction l with
    | nil => simp
    | cons i l ih =>
      rw [List.map_cons, List.prod_cons, ih, hw, hw]
      change _ * x ^ _ = x ^ _
      simp only [List.filter_cons, beq_iff_eq]
      have hx2 : x ^ 2 ≠ 0 := pow_ne_zero _ hx.ne'
      by_cases hi : U.skeleton.inputClass i = a
      · by_cases ho : U.skeleton.outputClass i = a
        · simp only [hi, ho, if_true, div_self (pow_ne_zero _ hx2), Real.sqrt_one, one_mul,
            List.length_cons, Nat.cast_add, Nat.cast_one]
          congr 1
          omega
        · simp only [hi, ho, if_true, if_false, List.length_cons, Nat.cast_add, Nat.cast_one]
          rw [pow_two (x ^ 2), mul_div_cancel_right₀ _ hx2, Real.sqrt_sq_eq_abs, abs_of_pos hx]
          nth_rewrite 1 [← zpow_one x]
          rw [← zpow_add₀ hx.ne']
          congr 1
          omega
      · by_cases ho : U.skeleton.outputClass i = a
        · simp only [hi, ho, if_true, if_false, List.length_cons, Nat.cast_add, Nat.cast_one]
          rw [show x ^ 2 / (x ^ 2) ^ 2 = (x ^ 2)⁻¹ by field_simp, Real.sqrt_inv,
            Real.sqrt_sq_eq_abs, abs_of_pos hx, ← zpow_neg_one, ← zpow_add₀ hx.ne']
          congr 1
          omega
        · simp [hi, ho, hx2]
  simp only [Refocusing.monomial, h]
  exact (tendsto_zpow_atTop_atTop ha).comp
    (Real.tendsto_sqrt_atTop.comp
      (tendsto_atTop_mono (fun j : ℕ => le_add_of_nonneg_right (zero_le_one (α := ℝ)))
        tendsto_natCast_atTop_atTop))

/-- Only a distinct endpoint is needed to deduce divergence of the edge ratio itself. -/
lemma distinct_edge_schedule (a b : C) (hab : a ≠ b) :
    Tendsto (fun j => ((wideClass a j).1 a : ℝ) / (wideClass a j).1 b) atTop atTop := by
  apply tendsto_atTop_mono (fun j => ?_) (tendsto_natCast_atTop_atTop (R := ℝ))
  simp only [wideClass, ite_true, if_neg hab.symm, Nat.cast_pow, Nat.cast_add, Nat.cast_one]
  rw [pow_two, mul_div_cancel_right₀ _ (by positivity : (j : ℝ) + 1 ≠ 0)]
  linarith

/-- P449 7.1-Nec(2): monomial obstruction for all trees; the per-edge ratio conclusion requires distinct endpoints. -/
theorem vardim_stein_monomial_necessity {k r : ℕ} (T : Refocusing U k r) :
    ChainAdmissible U T.chain k ∧
    (∀ n : PosProfile C, Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n)) ∧
    (∀ n : PosProfile C, (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width n) {W | Refocusing.monomial U T n / 2 ≤ |chainMean U T.chain k n W|}) ∧
    (∀ n, Tendsto (fun j => Refocusing.monomial U T (n j)) atTop atTop →
      ¬ ScheduleTight n (fun j => chainMean U T.chain k (n j))) ∧
    (∀ a, 0 < Refocusing.exponent U T a →
      Tendsto (fun j => Refocusing.monomial U T (wideClass a j)) atTop atTop) ∧
    (∀ a b, U.skeleton.edge k = (a,b) → a ≠ b → 0 < Refocusing.exponent U T a →
      Tendsto (fun j => ((wideClass a j).1 a : ℝ) / (wideClass a j).1 b) atTop atTop ∧
      ¬ ScheduleTight (wideClass a) (fun j => chainMean U T.chain k (wideClass a j))) := by
  have hw := refocusing_wick U T
  have hl := fun n => refocusing_lower_tail U T n (hw n)
  have hn := fun n hm => refocusing_not_tight U T n hm (fun j => hl (n j))
  have he := refocusing_exponent_schedule U T
  obtain ⟨ho, _, hc⟩ := refocusing_chain_order U T
  exact ⟨chain_admissible U _ _ hc ho.nodup, hw, hl, hn, he, fun a b _ hab ha => ⟨distinct_edge_schedule a b hab, hn (wideClass a) (he a ha)⟩⟩

#print axioms vardim_stein_monomial_necessity

end TensorEngine.BorelFeedback.VarDim
