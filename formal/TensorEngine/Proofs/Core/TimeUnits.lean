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
    the resulting power law. The global batch factor of `sde._summed` does not enter this arithmetic. -/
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

end TensorEngine.Core.Time
