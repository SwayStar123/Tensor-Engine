import TensorEngine.Proofs.VardimRate.BorelTails.WeightedBudget
import TensorEngine.Proofs.VardimRate.Borel

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward

/-- Real power labels embed into the existing polynomial-bounded class by rounding up. -/
lemma Growth.polyBounded {k : ℕ} {b : ℝ} {f : (Fin k → ℝ) → ℝ} (_hb : 0 ≤ b)
    (h : Growth b f) : PolyBounded f := by
  obtain ⟨K, hK, hKf⟩ := h
  obtain ⟨q, hq⟩ := exists_nat_ge b
  refine ⟨K, q, fun u => (hKf u).trans ?_⟩
  rw [← Real.rpow_natCast]
  exact mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_exponent_le (by linarith [norm_nonneg u]) hq) hK.le

variable {C : Type} [DecidableEq C]

/-- At stage j the latest read has degree at most q^⌊(j-1)/2⌋. -/
private lemma depth_norm {j : ℕ} {u : Fin j → ℝ} {q r : ℝ} (hq : 1 ≤ q) (hr : 1 ≤ r)
    (hu : ∀ i, |u i| ≤ r ^ (q ^ (i.val/2))) :
    ‖u‖ ≤ r ^ (q ^ ((j-1)/2)) := by
  refine (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (zero_le_one.trans hr) _)).2 fun i => ?_
  rw [Real.norm_eq_abs]
  exact (hu i).trans (Real.rpow_le_rpow_of_exponent_le hr
    (pow_le_pow_right₀ hq (by omega)))

/-- The uniform degree labels instantiate the common weighted seed certificate. -/
lemma depth_plan (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (_hD : 1 ≤ P.D) :
    let B := 2 / exponent P.D q b
    ∃ d x, DegreePlan P.spec.mat P.spec.tr (rowGate P.spec P.D) P.D d x B ∧
      WeightedTest d B P.D (classTest P.spec P.cls P.test) := by
  let β := exponent P.D q b
  let B := 2/β
  let d := fun j : ℕ => q^(j/2)
  let x := fun j : ℕ => if j = 0 then 0 else q*d (j-1)
  have hβ : 0 < β := (polynomial_exponent_valid P.D hq hb).1
  have hq₀ := zero_lt_one.trans_le hq
  have hd (j) : 1 ≤ d j := one_le_pow₀ hq
  have hdm : Monotone d := fun _ _ h => pow_le_pow_right₀ hq (Nat.div_le_div_right h)
  have hx (j) : 0 ≤ x j := by
    unfold x d
    split <;> positivity
  have hxd (j l) (h : j < l) : x j ≤ d l := by
    unfold x
    split
    · exact zero_le_one.trans (hd l)
    · unfold d
      rw [← pow_succ']
      exact pow_le_pow_right₀ hq (by omega)
  have hg : 2*d P.D ≤ B := by
    have h : β ≤ 1/d P.D := (min_le_right _ _).trans (min_le_left _ _)
    have h' := (le_div_iff₀ (zero_lt_one.trans_le (hd P.D))).1 h
    exact (le_div_iff₀ hβ).2 (by linarith)
  refine ⟨d,x,⟨hd,hx,fun _ _ _ hj _ => hdm hj.le,fun _ _ _ hj _ => hxd _ _ hj,
    ?_,fun j hj => by linarith [hxd _ _ hj],?_⟩,?_⟩
  · intro j hj
    by_cases h : j < P.D
    · by_cases hj₀ : j = 0
      · subst j
        let F := rowGate P.spec P.D 0
        refine ⟨|F 0|+1,by positivity,fun r hr u _ => ?_⟩
        rw [show u = 0 from Subsingleton.elim _ _, show x 0 = 0 from ite_eq_left rfl,
          Real.rpow_zero, mul_one]
        exact le_add_of_nonneg_right zero_le_one
      have hf : Growth q (fun u : Fin j → ℝ => P.spec.rowInput u j) :=
        (hP.2.1 j h).comp (zero_le_one.trans hq) _ (norm_rowInput_arg_le P.spec)
      rw [show rowGate P.spec P.D j = fun u => P.spec.rowInput u j from funext fun _ => ite_eq_left h,
        show x j = q*d (j-1) from ite_eq_right hj₀]
      exact weighted_of_growth hf hq₀.le (zero_le_one.trans (hd _)) id
        (fun _ hr _ hu => depth_norm hq hr hu)
    · refine ⟨1,one_pos,fun r hr u _ => ?_⟩
      rw [rowGate, ite_eq_right h, abs_zero, one_mul]
      exact Real.rpow_nonneg (zero_le_one.trans hr) _
  · intro k hk j hj _ l hl _
    exact (add_le_add (hdm (hj.trans hk).le) (hxd _ _ (hl.trans_lt hk))).trans
      ((two_mul _).symm.le.trans hg)
  · have htest : b*d (P.D-1) ≤ B := by
      rcases hb.eq_or_lt with he|hp
      · rw [← he, zero_mul]
        exact div_nonneg zero_le_two hβ.le
      have h : β ≤ 2/(b*d (P.D-1)) := by
        unfold β exponent
        rw [ite_eq_right hp.ne']
        exact (min_le_right _ _).trans (min_le_right _ _)
      rw [le_div_iff₀ hβ, mul_comm]
      exact (le_div_iff₀ (mul_pos hp (zero_lt_one.trans_le (hd _)))).1 h
    exact (weighted_of_growth hP.2.2.2 hb (zero_le_one.trans (hd (P.D-1))) _
      (fun r hr u hu => (norm_classTest_arg_le P.spec P.cls u).trans (depth_norm hq hr hu))).mono htest

end TensorEngine.VardimReal.BorelTails
