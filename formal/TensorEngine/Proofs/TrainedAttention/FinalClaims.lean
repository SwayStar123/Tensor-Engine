/- The part of `Proofs/TrainedAttention/Final.lean` with the results that use proven claims. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.TrainedAttention.Final
import TensorEngine.Proofs.TrainedAttention.Quant2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

/-! ### the realisation's pointwise bounds -/

section Rand

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable (A r p V H D T) (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N))

variable {A r p V H D T net E}

theorem realised_of {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    Realised A r p V H D T net E β KS M0 M1 := by
  intro N hN ω hω
  have hNW := NW_pos (A := A) (r := r) N hN
  obtain ⟨hh, hxh, hq, hk', hv⟩ := prefix_chain A r p V H D T N hNW (net N ω) (R.cond N hN ω hω)
  obtain ⟨hdS, hPpt, hP, hdP, hZ, hdZ⟩ := attn_chain A r p V H D T N β KS M0 M1 (Zf V H D T net E) hNW (net N ω)
    (R.cond N hN ω hω) (R.head N hN ω hω) R.hβ (hM0 N hN ω hω) (hM1 N hN ω hω)
  exact ⟨hh, hxh, hq, hk', hv, hdS, hPpt, hP, hdP, hZ, hdZ⟩

end Rand

end TensorEngine.Rules.TrainedAttn
