/- Certificates of tensors that do not depend on the draw (the zero tensor, constants, fixed tables), used by the
   witnesses, and the ray's width `⌈N⌉`. -/
import TensorEngine.AbsInt.Net

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

omit [MeasurableSpace Ω] in
/-- Entries that do not depend on the draw are a function of any sources. -/
theorem depsHold_const (S : String → ℝ → MeasurableSpace Ω) (d : ℝ → ℕ) (D : List String) (f : ℝ → ℕ → ℝ) :
    DepsHold S d (fun N (_ : Ω) => f N) (some D) := fun N _ =>
  @measurable_const _ _ _ (⨆ l ∈ D, S l N) _

/-- `⌈N⌉` lies within `[1, 2] N` on the ray. -/
theorem ceil_bounds {N : ℝ} (hN : 1 ≤ N) : 0 < ⌈N⌉₊ ∧ 1 * N ≤ ⌈N⌉₊ ∧ (⌈N⌉₊ : ℝ) ≤ 2 * N :=
  ⟨Nat.ceil_pos.mpr (by linarith), by simpa using Nat.le_ceil N,
    by linarith [Nat.ceil_lt_add_one (by linarith : 0 ≤ N)]⟩

/-- The witnesses' width `⌈N⌉` is nonzero on the ray. -/
theorem ceil_ne_zero {N : ℝ} (hN : 1 ≤ N) : ⌈N⌉₊ ≠ 0 := (Nat.ceil_pos.mpr (by linarith)).ne'

/-- **An output that is exactly zero** lies within any certificate of upper constant 0, no lower constant and entry
    fourth moment 0, whatever its exponent, threshold and sources. -/
theorem concF_zero {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} {od : ℝ → ℕ}
    {w : ℝ → Ω → ℕ → ℝ} {c : Cert} (hw : ∀ N ω i, w N ω i = 0) (hhi : c.hi = 0) (hlo : c.lo = none)
    (hlaw : c.law = { m4 := some 0 }) : ConcF A r asm S μ od w c := by
  obtain rfl : w = fun _ _ _ => 0 := funext fun N => funext fun ω => funext (hw N ω)
  have hms : ∀ N, (fun ω : Ω => ms (od N) ((fun _ _ _ => (0 : ℝ)) N ω)) = fun _ => 0 := fun N => by
    funext ω
    simp [ms]
  refine ⟨fun _ => ⟨fun N _ _ => by rw [hms]; exact integrable_zero _ _ _,
    ⟨by simp [hlo], fun N _ _ => ⟨by simp [ems, hms, hhi], by simp [hlo]⟩⟩⟩, fun _ => ⟨⟨fun M hM N _ _ => ?_,
      fun T hT => by simp [hlaw] at hT⟩, ?_, fun _ _ => measurable_const⟩⟩
  · simp only [hlaw, Option.some.injEq] at hM
    subst hM
    have h4 : (fun ω : Ω => ms4 (od N) ((fun _ _ _ => (0 : ℝ)) N ω)) = fun _ => 0 := by
      funext ω
      simp [ms4]
    simp [h4]
  · cases c.deps with
    | none => trivial
    | some D => exact depsHold_const S od D fun _ _ => 0

/-- A deterministic tensor of exponent 0, exact mean square `q`, entry fourth moment `q4`, a function of no
    source. -/
def constCert (q q4 : ℝ) : Cert := ⟨Exp.one, q, some q, 1, [], { m4 := some q4 }, some []⟩

/-- A deterministic tensor of mean square `q > 0` and entry fourth moment `q4` from `N = 1` lies within
    `constCert q q4` (any sources). -/
theorem constCert_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω)
    {μ : Measure Ω} [IsProbabilityMeasure μ] {d : ℝ → ℕ} {f : ℝ → ℕ → ℝ} {q q4 : ℝ} (hq : 0 < q)
    (hms : ∀ N : ℝ, 1 ≤ N → ms (d N) (f N) = q) (hms4 : ∀ N : ℝ, 1 ≤ N → ms4 (d N) (f N) = q4) :
    ConcF A r asm S μ d (fun N _ => f N) (constCert q q4) := by
  refine ⟨fun _ => ⟨fun N hN _ => ?_, fun l hl => ?_, fun N hN _ => ?_⟩, fun _ => ⟨⟨fun Q hQ N hN _ => ?_, ?_⟩,
    fun _ _ => measurable_const, fun _ _ => measurable_const⟩⟩
  · exact (integrable_const q).congr (Filter.Eventually.of_forall fun _ => (hms N hN).symm)
  · simp only [constCert, Option.some.injEq] at hl
    exact hl ▸ hq
  · simp [ems, hms N hN, constCert]
  · simp only [constCert, Option.some.injEq] at hQ
    subst hQ
    simp only [hms4 N hN, constCert, val_one, mul_zero, Real.rpow_zero, mul_one]
    exact ⟨integrable_const _, by simp⟩
  · intro T hT
    simp [constCert] at hT

/-- The all-ones tensor of `k ⌈N⌉` entries (`k > 0`). -/
theorem ones_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω) {μ : Measure Ω}
    [IsProbabilityMeasure μ] {k : ℕ} (hk : 0 < k) :
    ConcF A r asm S μ (fun N => k * ⌈N⌉₊) (fun _ _ _ => 1) (constCert 1 1) :=
  constCert_conc asm S one_pos (fun N hN => by simp [ms]; exact ⟨hk.ne', by linarith⟩)
    fun N hN => by simp [ms4]; exact ⟨hk.ne', by linarith⟩

/-- On one point, `d N ≠ 0` entries equal to `f N` with `f N² ∈ [lo, hi] N^(2 val e)` hold `(e; lo, hi)` from 1, no
    law claimed, a function of no draw. -/
theorem fixed_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → d N ≠ 0) {e : Exp} {hi lo : ℝ} (hlo : 0 < lo) (f : ℝ → ℝ)
    (hf : ∀ N : ℝ, 1 ≤ N → lo * N ^ (2 * val A r e) ≤ f N ^ 2 ∧ f N ^ 2 ≤ hi * N ^ (2 * val A r e)) :
    ConcF A r asm S (Measure.dirac ()) d (fun N _ _ => f N) ⟨e, hi, some lo, 1, [], {}, some []⟩ := by
  refine ⟨fun _ => ⟨fun N _ _ => Integrable.of_finite, fun l hl => by cases hl; exact hlo, fun N hN _ => ?_⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S _ [] fun N _ => f N, fun _ _ => measurable_const⟩⟩
  simp only [ems, integral_dirac, ms_const (hd N hN)]
  exact ⟨(hf N hN).2, fun l hl => by cases hl; exact (hf N hN).1⟩

/-- `N` (width¹, exact) on `⌈N⌉` entries. -/
theorem width_ceil_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) (fun N => ⌈N⌉₊) (fun N _ _ => N)
      ⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩ :=
  fixed_concF asm S (fun _ => ceil_ne_zero) one_pos (fun N => N) fun N _ => by
    have hv : val {"width"} (fun _ => 1) [("width", 1)] = 1 := by simp [val, Exp.get]
    rw [hv, mul_one, Real.rpow_two]
    simp

/-- `q > 0` (`O(1)`, exact) on `⌈N⌉` entries. -/
theorem const_ceil_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) (q : ℝ) (hq : 0 < q) :
    ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) (fun N => ⌈N⌉₊) (fun _ _ _ => q)
      ⟨Exp.one, q ^ 2, some (q ^ 2), 1, [], {}, some []⟩ :=
  fixed_concF asm S (fun _ => ceil_ne_zero) (by positivity) (fun _ => q)
    fun N _ => by simp [val_one]

end TensorEngine.AbsInt
