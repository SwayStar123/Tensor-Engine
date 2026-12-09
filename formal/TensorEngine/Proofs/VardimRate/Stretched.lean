/- P444 §4 item 4, the sharp forward concentration: events whose complements have mass `K exp (-a (min n)^β)` for
   some `a > 0` form a filter, so the pathwise forward recursion (`Forward.sampleFactor_tendsto_of`) carries the
   exponent of its fixed class averages: Gram tests of degree `2p + 1` from two MatMuls on, the test of degree `pψ`. -/
import TensorEngine.Proofs.VardimRate.Forward
import TensorEngine.Proofs.VardimRate.SubWeibull

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C]

/-- P444's class-sharp forward exponent (W1/W2 attain it): `min(1, 2/(pψ+1))` with at most one MatMul, `min(1, 1/(p+1), 2/(pψ+1))` from two
    on. -/
def forwardExponent (T p pψ : ℕ) : ℝ :=
  if T ≤ 1 then min 1 (2 / ((pψ : ℝ) + 1)) else min 1 (min (1 / ((p : ℝ) + 1)) (2 / ((pψ : ℝ) + 1)))

theorem forwardExponent_pos (T p pψ : ℕ) : 0 < forwardExponent T p pψ := by
  sorry

theorem forwardExponent_le_one (T p pψ : ℕ) : forwardExponent T p pψ ≤ 1 := by
  sorry

/-- More MatMuls never raise the exponent. -/
theorem forwardExponent_anti {T D : ℕ} (h : T ≤ D) (p pψ : ℕ) : forwardExponent D p pψ ≤ forwardExponent T p pψ := by
  sorry

/-- A bound `K exp (-a (min n)^β)` with some `a > 0`, uniformly over positive profiles. -/
def StretchedBound (β : ℝ) (bad : (C → ℕ) → ℝ≥0∞) : Prop :=
  ∃ a > (0 : ℝ), ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ c, 0 < n c) →
    bad n ≤ (K : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(a * (minDim n : ℝ) ^ β)))

namespace Forward

variable {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the stretched profile rate. -/
def TracksExp {V : Type*} [SeminormedAddCommGroup V] (β : ℝ) (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), StretchedBound β fun n => Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

/-- Events whose complements have the stretched profile rate form a filter: the union bound keeps the smaller `a`. -/
theorem exists_stretched_filter (β : ℝ) :
    ∃ l : Filter (Σ n : C → ℕ, Seeds n T), ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ StretchedBound β (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩}) := by
  sorry

theorem TracksExp.tendsto {V : Type*} [SeminormedAddCommGroup V] {β : ℝ} {X : (n : C → ℕ) → Seeds n T → V}
    {x : V} (hX : TracksExp β T X x) {l : Filter (Σ n : C → ℕ, Seeds n T)}
    (hl : ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ StretchedBound β (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) :
    Tendsto (fun z => X z.1 z.2) l (𝓝 x) := by
  sorry

theorem tracksExp_of_tendsto {V : Type*} [SeminormedAddCommGroup V] {β : ℝ} {X : (n : C → ℕ) → Seeds n T → V}
    {x : V} (h : ∀ l : Filter (Σ n : C → ℕ, Seeds n T), (∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ StretchedBound β (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) →
        Tendsto (fun z => X z.1 z.2) l (𝓝 x)) :
    TracksExp β T X x := by
  sorry

/-- A fixed class average of a test of degree `q` (growth `q + 1`) has every exponent `β ≤ min(1, 2/(q+1))`. -/
theorem fixed_class_average_tracksExp {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {q : ℕ}
    (hf : Limits.PseudoLipschitz f L q) {β : ℝ} (hβ0 : 0 < β) (hβ : β ≤ min 1 (2 / ((q : ℝ) + 1))) :
    TracksExp β T (fun n E => rowAverage n c f E) (∫ ξ, f ξ ∂stdPi k) := by
  sorry

end Forward

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

/-- P444 §4 item 4 (A Thm 1.2, B Thm T1.A2), forward moment-free programs on all positive profiles, no balanced box:
    at each tolerance the deviation from TP1's ratio-free limit has probability `K exp (-a (min n)^β)` with `β` the
    class-sharp forward exponent. The constant `a` depends on `ε`; its ε-dependence is not given. -/
theorem vardim_forward_stretched_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) :
    StretchedBound (forwardExponent T p pψ) fun n =>
      law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - S.realLimit (fun _ => 1) c ψ|} := by
  sorry

end TensorEngine.VardimReal
