/- Exposure in `sde`: substitution on rays, its domain of monotonicity and the clocks it fixes. -/
import TensorEngine.Core.TimeUnits
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Time

open TensorEngine.Rules TensorEngine.Rules.Exp TensorEngine.Core.Scale

variable {A : Finset String} {w : String → ℝ} {E : Exp} {f g : Scale}

/-- Growth rates in the parameter's units: B E and D E, other coordinates unchanged. -/
noncomputable def unitRay (A : Finset String) (w : String → ℝ) (E : Exp) (a : String) : ℝ :=
  w a + (if a = "batch" then val A w E else 0) + (if a = "tokens" then val A w E else 0)

private theorem val_shiftMono (hb : "batch" ∈ A) (hd : "tokens" ∈ A) (x : Exp) :
    val A w (shiftMono E x) = val A (unitRay A w E) x := by
  calc
    _ = val A w x + (unitDegree x : ℝ) * val A w E := by
      by_cases h : unitDegree x = 0
      all_goals simp [shiftMono, h]
    _ = _ := by
      simp [unitDegree, val, unitRay, mul_add, mul_ite, Finset.sum_add_distrib, hb, hd, add_mul, add_assoc]

private theorem gval_shift (hb : "batch" ∈ A) (hd : "tokens" ∈ A) (G : List Exp) :
    gval A w (G.map (shiftMono E)) = gval A (unitRay A w E) G := by
  induction G with
  | nil => rfl
  | cons m G ih =>
    cases G with
    | nil => exact val_shiftMono hb hd m
    | cons n G =>
      simp only [List.map_cons] at ih ⊢
      rw [gval, gval, ih, val_shiftMono hb hd]

/-- Substitution holds even on signed rays. The summation must include both substituted coordinates. -/
theorem sval_unitShift (hb : "batch" ∈ A) (hd : "tokens" ∈ A) (s : Scale) :
    sval A w (unitShift E s) = sval A (unitRay A w E) s := by
  unfold unitShift
  induction s with
  | nil => rfl
  | cons G s ih =>
    cases s with
    | nil => exact gval_shift hb hd G
    | cons H s =>
      simp only [List.map_cons] at ih ⊢
      rw [sval, sval, ih, gval_shift hb hd]

theorem wf_unitShift (hf : f.wf = true) : (unitShift E f).wf = true := by
  simpa [unitShift, wf, List.all_eq_true] using hf

/-- In `sde.schedule`, computing step noise from the shifted token noise and batch agrees with shifting
    the power law before applying the gradient unit and global batch factor of `sde.seen_scale`. -/
theorem unitShift_ops (hb : "batch" ∈ A) (hd : "tokens" ∈ A) (hf : f.wf = true) (hg : g.wf = true)
    (k : Rat) :
    sval A w (unitShift E (Scale.max f g)) = sval A w (Scale.max (unitShift E f) (unitShift E g)) ∧
    sval A w (unitShift E (Scale.min f g)) = sval A w (Scale.min (unitShift E f) (unitShift E g)) ∧
    sval A w (unitShift E (Scale.add f g)) = sval A w (Scale.add (unitShift E f) (unitShift E g)) ∧
    sval A w (unitShift E (Scale.smul k f)) = sval A w (Scale.smul k (unitShift E f)) ∧
    sval A w (unitShift E (Scale.neg f)) = sval A w (Scale.neg (unitShift E f)) := by
  have hf' := wf_unitShift (E := E) hf
  have hg' := wf_unitShift (E := E) hg
  simp only [sval_unitShift hb hd, sval_max hf hg, sval_max hf' hg', sval_min hf hg, sval_min hf' hg',
    sval_add hf hg, sval_add hf' hg', sval_smul k hf, sval_smul k hf', sval_neg hf, sval_neg hf', and_self]

/-- The clocks passed to `Exposure.seen` in `sde.schedule` stay unchanged under a non-unit exposure
    exactly when their batch and token exponents cancel. -/
theorem unitShift_fixed (hE : ∃ a, E.get a ≠ 0) (x : Exp) :
    unitShift E [[x]] = [[x]] ↔ unitDegree x = 0 := by
  obtain ⟨a, ha⟩ := hE
  by_cases h : unitDegree x = 0
  · simp [unitShift, shiftMono, h]
  · simp [unitShift, shiftMono, h]
    intro he
    simpa [h, ha] using congrArg (fun y : Exp => y.get a) he

/-- In `sde.schedule`, H and the unexposed SDE_STEPS are valid at every exposure (p = 1 and -1). -/
theorem unitShift_horizon (E : Exp) (p : Rat) :
    let clock := Exp.smul p [("batch", 1), ("tokens", -1)]
    unitShift E [[clock]] = [[clock]] := by
  simp [unitShift, shiftMono, unitDegree, get_cons]

/-- The nonnegative-ray orders used to simplify envelopes survive only with domain hypotheses:
    `Exposure.seen` accepts monomials because it cannot assume nondecreasing exposed data sizes. -/
theorem unitShift_mono (hb : "batch" ∈ A) (hd : "tokens" ∈ A)
    (h : ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → sval A r f ≤ sval A r g)
    (hw : ∀ a, a ≠ "batch" → a ≠ "tokens" → 0 ≤ w a)
    (hB : 0 ≤ w "batch" + val A w E) (hD : 0 ≤ w "tokens" + val A w E) :
    sval A w (unitShift E f) ≤ sval A w (unitShift E g) := by
  rw [sval_unitShift hb hd, sval_unitShift hb hd]
  apply h
  intro a
  by_cases b : a = "batch"
  · simpa [unitRay, b] using hB
  by_cases d : a = "tokens"
  · simpa [unitRay, d] using hD
  simpa [unitRay, b, d] using hw a b d

/-- A ray of the schedule's domain: every axis but batch and tokens grows, and so do the own batch B E and
    K = D / B. -/
def OnDomain (A : Finset String) (E : Exp) (w : String → ℝ) : Prop :=
  (∀ a, a ≠ "batch" → a ≠ "tokens" → 0 ≤ w a) ∧ 0 ≤ w "batch" + val A w E ∧ w "batch" ≤ w "tokens"

/-- An exposure that moves neither batch nor tokens itself. -/
def Free (E : Exp) : Prop := E.get "batch" = 0 ∧ E.get "tokens" = 0

theorem get_own (E x : Exp) (a : String) :
    (own E x).get a = if a = "batch" then unitDegree x else x.get a - unitDegree x * E.get a := by
  unfold own
  rw [get_build]
  by_cases hb : a = "batch"
  · simp [hb]
  · have hm : a ∈ "batch" :: (x - Exp.smul (unitDegree x) E).axes ∨
        (x - Exp.smul (unitDegree x) E).get a = 0 := by
      by_cases h : a ∈ (x - Exp.smul (unitDegree x) E).axes
      · exact Or.inl (List.mem_cons_of_mem _ h)
      · exact Or.inr (get_eq_zero_of_not_mem _ _ h)
    have key : (x - Exp.smul (unitDegree x) E).get a = x.get a - unitDegree x * E.get a := by
      change get (sub x _) a = _
      simp
    rcases hm with h | h
    · simp [hb, h, key]
    · simp only [hb, beq_iff_eq, ↓reduceIte]
      split_ifs <;> linarith

private def rest (A : Finset String) := (A.erase "batch").erase "tokens"

/-- A monomial's value on a ray, in own coordinates. -/
theorem val_own (hE : Free E) (hb : "batch" ∈ A) (ht : "tokens" ∈ A) (x : Exp) :
    val A w x = ((own E x).get "batch" : ℝ) * (w "batch" + val A w E) +
      ((own E x).get "tokens" : ℝ) * (w "tokens" - w "batch") + ∑ a ∈ rest A, ((own E x).get a : ℝ) * w a := by
  have split (f : String → ℝ) : ∑ a ∈ A, f a = f "batch" + f "tokens" + ∑ a ∈ rest A, f a := by
    have ht' : "tokens" ∈ A.erase "batch" := Finset.mem_erase.mpr ⟨by decide, ht⟩
    rw [← Finset.add_sum_erase _ _ hb, ← Finset.add_sum_erase _ _ ht', rest, add_assoc]
  have hr : ∀ a ∈ rest A, a ≠ "batch" ∧ a ≠ "tokens" := fun a h => by
    simp only [rest, Finset.mem_erase] at h
    exact ⟨h.2.1, h.1⟩
  have hsum : ∑ a ∈ rest A, ((own E x).get a : ℝ) * w a =
      ∑ a ∈ rest A, (x.get a : ℝ) * w a - (unitDegree x : ℝ) * ∑ a ∈ rest A, (E.get a : ℝ) * w a := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun a h => ?_
    simp only [get_own, (hr a h).1, ↓reduceIte]
    push_cast
    ring
  rw [hsum, val, val, split, split (fun a => (E.get a : ℝ) * w a), get_own, get_own, hE.1, hE.2]
  simp only [show ("tokens" = "batch") = False by decide, ↓reduceIte]
  simp only [unitDegree]
  push_cast
  ring

/-- `ownLe` decides the order on the schedule's domain. -/
theorem ownLe_val {x y : Exp} (h : ownLe E x y = true) (hb : "batch" ∈ A) (ht : "tokens" ∈ A)
    (hw : OnDomain A E w) : val A w x ≤ val A w y := by
  unfold ownLe at h
  simp only [Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true] at h
  rcases h with rfl | ⟨⟨h1, h2⟩, hle⟩
  · rfl
  have hE : Free E := ⟨h1, h2⟩
  have hl := (le_true_iff _ _).mp hle
  have c (a : String) : ((own E x).get a : ℝ) ≤ (own E y).get a := by exact_mod_cast hl a
  rw [val_own hE hb ht x, val_own hE hb ht y]
  have hrest : ∑ a ∈ rest A, ((own E x).get a : ℝ) * w a ≤ ∑ a ∈ rest A, ((own E y).get a : ℝ) * w a := by
    refine Finset.sum_le_sum fun a h => mul_le_mul_of_nonneg_right (c a) ?_
    simp only [rest, Finset.mem_erase] at h
    exact hw.1 a h.2.1 h.1
  have := mul_le_mul_of_nonneg_right (c "batch") hw.2.1
  have := mul_le_mul_of_nonneg_right (c "tokens") (sub_nonneg.mpr hw.2.2)
  linarith

private theorem val_pair (w : String → ℝ) (e : Exp) :
    val {"batch", "tokens"} w e = (e.get "batch" : ℝ) * w "batch" + (e.get "tokens" : ℝ) * w "tokens" := by
  simp [val]

/-- Under a free exposure the order is exact on `OnDomain`, whose rays allow a raw batch below one (only B E >= 1):
    a pair ordered on every domain ray is ordered by `ownLe`; on the raw domain the order can be conservative. -/
theorem ownLe_exact {x y : Exp} (hE : Free E)
    (h : ∀ (A : Finset String) (w : String → ℝ), "batch" ∈ A → "tokens" ∈ A → OnDomain A E w →
      val A w x ≤ val A w y) : ownLe E x y = true := by
  have hle : (own E x).le (own E y) = true := by
    refine (le_true_iff _ _).mpr fun a => ?_
    have pair (wb wt : ℝ) (h0 : 0 ≤ wb) (h1 : wb ≤ wt) :
        (x.get "batch" : ℝ) * wb + x.get "tokens" * wt ≤ (y.get "batch" : ℝ) * wb + y.get "tokens" * wt := by
      have := h {"batch", "tokens"} (fun c => if c = "batch" then wb else if c = "tokens" then wt else 0)
        (by simp) (by simp) ⟨fun c h2 h3 => by simp [h2, h3], by simp [val_pair, hE.1, hE.2, h0], by simpa⟩
      simpa [val_pair] using this
    have hr : ((own E x).get a : ℝ) ≤ (own E y).get a := by
      rw [get_own, get_own]
      by_cases ha : a = "batch"
      · simp only [ha, ↓reduceIte, unitDegree]
        push_cast
        linarith [pair 1 1 zero_le_one le_rfl]
      by_cases hd : a = "tokens"
      · simp only [hd, hE.2, show ("tokens" = "batch") = False by decide, ↓reduceIte, mul_zero, sub_zero]
        linarith [pair 0 1 le_rfl zero_le_one]
      have hv := h {a, "batch", "tokens"}
        (fun c => if c = a then 1 else if c = "batch" ∨ c = "tokens" then -(E.get a : ℝ) else 0)
        (by simp) (by simp)
        ⟨fun c h1 h2 => by simp [h1, h2]; split_ifs <;> norm_num,
         by simp [val, ha, hd, hE.1, hE.2, Ne.symm ha, Ne.symm hd], by simp [Ne.symm ha, Ne.symm hd]⟩
      simp [val, ha, hd, Ne.symm ha, Ne.symm hd] at hv
      simp only [ha, ↓reduceIte, unitDegree]
      push_cast
      linarith
    exact_mod_cast hr
  simp [ownLe, hE.1, hE.2, hle]

end TensorEngine.Core.Time
