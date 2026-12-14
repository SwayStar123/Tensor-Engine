/- Jets of constants and of affine functions of one parameter coordinate: the mean and std of the fitted chain. -/
import TensorEngine.Proofs.DyckTracking.JetCalc

open Set

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

/-- The jet of the constant `c`. -/
def constJ (c : ℝ) : Jet p := fun a _ => if a = base p then c else 0

/-- The jet of the affine function `x ↦ c + r * x κ`: only the first derivative in `κ` survives. -/
def affJ (κ : Fin p) (c r : ℝ) : Jet p := fun a x =>
  if a = base p then c + r * x κ else if a = fun j => decide (j = κ) then r else 0

lemma constJ_base (c : ℝ) (x : Param p) : constJ c (base p) x = c := by simp [constJ]

lemma affJ_base (κ : Fin p) (c r : ℝ) (x : Param p) : affJ κ c r (base p) x = c + r * x κ := by simp [affJ]

lemma front_zero (t : ℝ) (x : Param p) : front t x 0 = t := rfl

lemma front_succ (t : ℝ) (x : Param p) (κ : Fin p) : front t x κ.succ = x κ := rfl

lemma front_eq_base {b : Bool} {a : Mask p} : front b a = base (p+1) ↔ b = false ∧ a = base p := by
  rw [← front_base]
  exact ⟨front_inj, fun h => h.1 ▸ h.2 ▸ rfl⟩

lemma front_eq_single_zero {b : Bool} {a : Mask p} :
    front b a = (fun j => decide (j = (0 : Fin (p+1)))) ↔ b = true ∧ a = base p := by
  have : (fun j : Fin (p+1) => decide (j = 0)) = front true (base p) := by
    funext j
    cases j using Fin.cases <;> simp [front, base, Fin.succ_ne_zero]
  rw [this]
  exact ⟨front_inj, fun h => h.1 ▸ h.2 ▸ rfl⟩

lemma front_eq_single_succ {κ : Fin p} {b : Bool} {a : Mask p} :
    front b a = (fun j => decide (j = κ.succ)) ↔ b = false ∧ a = fun j => decide (j = κ) := by
  have : (fun j : Fin (p+1) => decide (j = κ.succ)) = front false fun j => decide (j = κ) := by
    funext j
    cases j using Fin.cases
    · simp [front, (Fin.succ_ne_zero κ).symm]
    · simp [front]
  rw [this]
  exact ⟨front_inj, fun h => h.1 ▸ h.2 ▸ rfl⟩

lemma slice_constJ_false (c t : ℝ) : slice (constJ c : Jet (p+1)) false t = constJ c := by
  funext a x
  simp [slice, constJ, front_eq_base]

lemma slice_constJ_true (c t : ℝ) : slice (constJ c : Jet (p+1)) true t = fun _ _ => 0 := by
  funext a x
  simp [slice, constJ, front_eq_base]

lemma slice_affJ_zero_false (c r t : ℝ) : slice (affJ (0 : Fin (p+1)) c r) false t = constJ (c + r * t) := by
  funext a x
  simp [slice, affJ, constJ, front_eq_base, front_eq_single_zero, front_zero]

lemma slice_affJ_zero_true (c r t : ℝ) : slice (affJ (0 : Fin (p+1)) c r) true t = constJ r := by
  funext a x
  simp [slice, affJ, constJ, front_eq_base, front_eq_single_zero]

lemma slice_affJ_succ_false (κ : Fin p) (c r t : ℝ) : slice (affJ κ.succ c r) false t = affJ κ c r := by
  funext a x
  simp [slice, affJ, front_eq_base, front_eq_single_succ, front_succ]

lemma slice_affJ_succ_true (κ : Fin p) (c r t : ℝ) : slice (affJ κ.succ c r) true t = fun _ _ => 0 := by
  funext a x
  simp [slice, affJ, front_eq_base, front_eq_single_succ]

lemma JReg.constJ (c : ℝ) : JReg (constJ c : Jet p) := by
  induction p with
  | zero => trivial
  | succ p ih =>
    refine ⟨fun x _ => ?_, fun b t _ => ?_⟩
    · simpa only [slice_constJ_false, slice_constJ_true, constJ_base] using acPair.const c
    · cases b
      · rw [slice_constJ_false]
        exact ih
      · rw [slice_constJ_true]
        exact JReg.zero

lemma JReg.smul {J : Jet p} (s : ℝ) (h : JReg J) : JReg fun a x => s * J a x := by
  induction p with
  | zero => trivial
  | succ p ih =>
    exact ⟨fun x hx => (h.1 x hx).const_mul s, fun b t ht => ih (h.2 b t ht)⟩

lemma JReg.affJ (κ : Fin p) (c r : ℝ) : JReg (affJ κ c r) := by
  induction p with
  | zero => exact κ.elim0
  | succ p ih =>
    cases κ using Fin.cases with
    | zero =>
      refine ⟨fun x _ => ?_, fun b t _ => ?_⟩
      · simp only [slice_affJ_zero_false, slice_affJ_zero_true, constJ_base]
        refine acPair.of_hasDerivAt ?_ (Filter.Eventually.of_forall fun t => ?_)
        · refine (LipschitzWith.of_dist_le_mul (K := ⟨|r|, abs_nonneg r⟩) fun s t => ?_).lipschitzOnWith.absolutelyContinuousOnInterval
          simp only [Real.dist_eq]
          rw [show c + r * s - (c + r * t) = r * (s - t) by ring, abs_mul]
          exact le_rfl
        · simpa using ((hasDerivAt_id t).const_mul r).const_add c
      · cases b
        · rw [slice_affJ_zero_false]
          exact JReg.constJ _
        · rw [slice_affJ_zero_true]
          exact JReg.constJ _
    | succ κ =>
      refine ⟨fun x _ => ?_, fun b t _ => ?_⟩
      · simp only [slice_affJ_succ_false, slice_affJ_succ_true, affJ_base]
        exact acPair.const (c + r * x κ)
      · cases b
        · rw [slice_affJ_succ_false]
          exact ih κ
        · rw [slice_affJ_succ_true]
          exact JReg.zero

lemma measurable_affJ (κ : Fin p) (c r : ℝ) (a : Mask p) : Measurable (affJ κ c r a) := by
  unfold affJ
  split_ifs
  · exact measurable_const.add (measurable_const.mul (measurable_pi_apply κ))
  all_goals exact measurable_const

lemma abs_affJ_le (κ : Fin p) (c r : ℝ) (a : Mask p) {x : Param p} (hx : inside x) :
    |affJ κ c r a x| ≤ |c| + |r| := by
  unfold affJ
  split_ifs
  · have h := hx κ
    calc |c + r * x κ| ≤ |c| + |r * x κ| := abs_add_le _ _
      _ ≤ |c| + |r| := by
        rw [abs_mul, abs_of_nonneg h.1]
        exact add_le_add le_rfl (mul_le_of_le_one_right (abs_nonneg _) h.2)
  · exact le_add_of_nonneg_left (abs_nonneg c)
  · simpa using add_nonneg (abs_nonneg c) (abs_nonneg r)

lemma le_affJ_base {κ : Fin p} {c r l : ℝ} (h0 : l ≤ c) (h1 : l ≤ c + r) {x : Param p} (hx : inside x) :
    l ≤ affJ κ c r (base p) x := by
  have h := hx κ
  rw [affJ_base]
  nlinarith [mul_nonneg (sub_nonneg.mpr h.2) (sub_nonneg.mpr h0), mul_nonneg h.1 (sub_nonneg.mpr h1)]

end TensorEngine.DyckTracking
