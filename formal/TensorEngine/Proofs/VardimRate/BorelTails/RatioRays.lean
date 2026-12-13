import TensorEngine.Proofs.VardimRate.BorelLocal
import TensorEngine.Proofs.VardimRate.BorelTails.JointTests

open Filter MeasureTheory Finset
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The native-window regression design at a fixed positive reference ratio. -/
abbrev localDesign (P : Observable C) (hp : MeasProgram P.spec P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c) :=
  vardimDesign (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hp
    (fun c => (localScale_pos (S := P.spec) hr c).ne') (localLimits (S := P.spec) hr)

omit [DecidableEq C] in
lemma positive_minimum_ratios {n : C → ℕ} (h : ∀ c, 0 < n c) :
    ∀ c, 0 < minimumRatios n c :=
  fun c => zero_lt_one.trans_le ((minimumRatios_normal h).1 c)

omit [DecidableEq C] in
/-- Each exact ratio ray includes arbitrarily large integer profiles. -/
lemma large_on_ray (z : PosProfile C) (L : ℝ) :
    ∃ w : PosProfile C, minimumRatios w.1 = minimumRatios z.1 ∧ L ≤ minDim w.1 := by
  obtain ⟨j,hj⟩ := exists_nat_gt (max L 0)
  have hj₀ := lt_of_le_of_lt (le_max_right L 0) hj
  have hj' : 0 < j := Nat.cast_pos.1 hj₀
  let n := fun i => j*z.1 i
  have hp (i) : 0 < n i := Nat.mul_pos hj' (z.2 i)
  refine ⟨⟨n,hp⟩,?_,?_⟩
  · change minimumRatios n = _
    rw [minimumRatios_eq,minimumRatios_eq,← normalise_div (v := fun i => (n i:ℝ)) hj₀]
    exact congrArg normalise (funext fun i => by
      simp only [n,Nat.cast_mul]
      field_simp)
  · have hm : j ≤ minDim n := (le_inf'_iff _ _).2 fun i _ =>
      Nat.le_mul_of_pos_right _ (z.2 i)
    exact (le_max_left L 0).trans (hj.le.trans (Nat.cast_le.2 hm))

omit [DecidableEq C] in
private lemma ratio_quotient {z w : PosProfile C} (h : minimumRatios w.1 = minimumRatios z.1)
    (i j : C) (x : ℝ) :
    (w.1 i:ℝ)/(w.1 j*x) = (z.1 i:ℝ)/(z.1 j*x) := by
  have he (v : PosProfile C) :
      minimumRatios v.1 i / (minimumRatios v.1 j*x) = (v.1 i:ℝ)/(v.1 j*x) := by
    have hm : (minDim v.1 : ℝ) ≠ 0 := (Nat.cast_pos.2 (minDim_pos v.2)).ne'
    rw [minimumRatios,minimumRatios,div_mul_eq_mul_div,div_div_div_cancel_right₀ hm]
  rw [← he w,← he z,h]

/-- Every factor used by the predictor is homogeneous in widths. -/
lemma factors_ray {S : Spec C} {T : ℕ} (hp : MeasProgram S T) {r : C → ℝ} (hr : ∀ c, 0 < r c)
    {z w : PosProfile C} (h : minimumRatios w.1 = minimumRatios z.1) :
    let A := vardimDesign (S := S) (tr := S.tr) (fun _ _ => rfl) hp
      (fun c => (localScale_pos (S := S) hr c).ne') (localLimits (S := S) hr)
    A.factors w = A.factors z := by
  intro A
  have hn := fun c => (localScale_pos (S := S) hr c).ne'
  apply Prod.ext
  · funext i
    change A.κ w i = A.κ z i
    simp only [A,Design.κ,Design.oIn,vardimDesign,sq,padScale_mul_div hn w.2 rfl,
      padScale_mul_div hn z.2 rfl]
    exact ratio_quotient h _ _ _
  · funext i
    have he := (classMat_cls S S.tr i).trans (classMat_opp S S.tr i).symm
    simp only [A,Design.factors,Design.oIn,vardimDesign,padScale_mul_div hn w.2 he,
      padScale_mul_div hn z.2 he]
    exact ratio_quotient h _ _ _

end TensorEngine.VardimReal.BorelTails
