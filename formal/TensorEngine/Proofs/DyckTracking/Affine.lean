/- Jets of constants and of affine functions of one parameter coordinate, the mean and std of the fitted chain: a feature times
   an affine coordinate is a parametrised oscillation, and an affine coordinate bounded below is a std jet. -/
import TensorEngine.Proofs.DyckTracking.JetCalc
import TensorEngine.Proofs.DyckTracking.KernelPOsc

open Set

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback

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

/-- The zero family is a parametrised oscillation of amplitude zero. -/
lemma POsc.zero {A : ℝ} {q : ℕ} {k : ℕ} (hA : A = 0) :
    POsc A q (fun _ _ => 0) fun (_ : Row k) => (constJ 0 : Jet p) where
  nonneg := hA ▸ le_rfl
  weights _ _ := le_rfl
  mono _ _ _ _ := le_rfl
  meas a := by
    by_cases ha : a = base p
    · simp only [constJ, ha, if_true]
      exact measurable_const
    · simp only [constJ, ha, if_false]
      exact measurable_const
  reg _ := JReg.constJ 0
  growth u a x _ := by
    simp only [constJ, hA, zero_mul]
    split_ifs <;> simp
  osc j _ u v _ a x _ := by
    simp only [constJ, hA, zero_mul]
    split_ifs <;> simp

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

section Chain

open BorelFeedback

variable {k : ℕ}

/-- A feature times an affine coordinate jet is a parametrised oscillation with the feature's weights. -/
lemma Osc.affine {V : ℝ} {d : ℕ} {b : ℕ → ℝ} {f : Row k → ℝ} (h : Osc V d b f) (κ : Fin p) (c r : ℝ) :
    POsc (V * (|c| + |r|)) d (fun _ => b) fun u a x => f u * affJ κ c r a x where
  nonneg := mul_nonneg h.nonneg (add_nonneg (abs_nonneg c) (abs_nonneg r))
  weights _ := h.weights
  mono _ := monotone_const
  meas a := (h.meas.comp measurable_fst).mul ((measurable_affJ κ c r a).comp measurable_snd)
  reg u := JReg.smul (f u) (JReg.affJ κ c r)
  growth u a x hx := by
    rw [abs_mul]
    calc |f u| * |affJ κ c r a x| ≤ (V * (1 + ‖u‖) ^ d) * (|c| + |r|) :=
          mul_le_mul (h.growth u) (abs_affJ_le κ c r a hx) (abs_nonneg _) (by have := h.nonneg; positivity)
      _ = V * (|c| + |r|) * (1 + ‖u‖) ^ d := by ring
  osc j hj u v huv a x hx := by
    rw [← sub_mul, abs_mul]
    calc |f u - f v| * |affJ κ c r a x| ≤ (V * b j * (1 + ‖(u, v)‖) ^ d) * (|c| + |r|) :=
          mul_le_mul (h.osc j hj u v huv) (abs_affJ_le κ c r a hx) (abs_nonneg _)
            (by have := h.nonneg; have := h.weights j; positivity)
      _ = V * (|c| + |r|) * b j * (1 + ‖(u, v)‖) ^ d := by ring

/-- The feature times the affine coordinate jet `1 + 0 x κ` keeps the feature's constants. -/
lemma Osc.affine_one {V : ℝ} {d : ℕ} {b : ℕ → ℝ} {f : Row k → ℝ} (h : Osc V d b f) (κ : Fin p) :
    POsc V d (fun _ => b) fun u a x => f u * affJ κ 1 0 a x := by
  simpa using h.affine κ 1 0

/-- An affine coordinate jet bounded below on the cube is a std jet. -/
lemma Std.affine {S l c r : ℝ} (κ : Fin p) (hl : 0 < l) (h0 : l ≤ c) (h1 : l ≤ c + r) (hS : |c| + |r| ≤ S) :
    Std S l (affJ κ c r) where
  low_pos := hl
  bd a x hx := (abs_affJ_le κ c r a hx).trans hS
  low x hx := le_affJ_base h0 h1 hx
  reg := JReg.affJ κ c r
  meas := measurable_affJ κ c r

end Chain

end TensorEngine.DyckTracking
