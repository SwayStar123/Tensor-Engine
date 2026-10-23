/- The part of `Proofs/TrainedAttention/Final.lean` with the results that evaluate the rule model (`forwardPrim`,
   `delta`, `backward`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.TrainedAttention.Claims5
import TensorEngine.Proofs.TrainedAttention.Final

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

/-! ### bounded heads: the per-head conditions and the score bounds are derived -/

/-- **With a bounded number of heads the score bounds are uniform**: on realisations satisfying `Cond` with the per-head
    conditions, |S| ≤ M0 and |dS| ≤ M1 for constants independent of N. -/
theorem score_consts (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk) (β : ℝ) (hβ : 0 ≤ β) :
    ∃ M0 M1 : ℝ, 0 ≤ M0 ∧ 0 ≤ M1 ∧ ∀ N : ℝ, 1 ≤ N → ∀ (I : Inst (V N) (H N) (D N) (T N)), Cond p N I →
      HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N I →
      (∀ hd s, |I.S hd s| ≤ M0) ∧ ∀ c hd s, |I.dS c hd s| ≤ M1 := by
  obtain ⟨C, hC0, hC⟩ := prefix_uppers hr S
  obtain ⟨K, hK0, hK⟩ := kappaD_le S
  refine ⟨β * C * K, 3 * (β * C * K), by positivity, by positivity, fun N hN I hCnd hS => ?_⟩
  have hκ : I.κ = p.κ N := hCnd.mult.2.2.2.2.2.2
  have hn3 := (prefix_nonneg S).1
  have hn4 := (prefix_nonneg S).2.1
  have hDn : (0 : ℝ) ≤ (D N : ℝ) := Nat.cast_nonneg _
  have hKN : |I.κ| * (D N : ℝ) ≤ K := by rw [hκ]; exact hK N hN
  have hu := hC N hN
  refine ⟨fun hd s => ?_, fun c hd s => ?_⟩
  · refine (scores_bounds I β _ _ _ N hS hd s).1.trans ?_
    exact abs_kappa_sqrt_le I.κ (D N) β _ _ C K hDn hβ (hn3.1 N hN) (hn4.1 N hN) hu.2.1 hu.2.2.1 hKN
  · refine (scores_bounds I β _ _ _ N hS hd s).2 c |>.trans ?_
    have hβ0 : 0 ≤ β := hβ
    have e1 := abs_kappa_sqrt_le I.κ (D N) β (chq (q3 A r p V H D) c N) ((q4 A r p V H D).1 N) C K hDn hβ0
      (hn3.2 c N hN) (hn4.1 N hN) (hu.2.2.2.2 c).1 hu.2.2.1 hKN
    have e2 := abs_kappa_sqrt_le I.κ (D N) β ((q3 A r p V H D).1 N) (chq (q4 A r p V H D) c N) C K hDn hβ0
      (hn3.1 N hN) (hn4.2 c N hN) hu.2.1 (hu.2.2.2.2 c).2.1 hKN
    have e3 := abs_kappa_sqrt_le I.κ (D N) β (chq (q3 A r p V H D) c N) (chq (q4 A r p V H D) c N) C K hDn hβ0
      (hn3.2 c N hN) (hn4.2 c N hN) (hu.2.2.2.2 c).1 (hu.2.2.2.2 c).2.1 hKN
    calc |I.κ| * (Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * (q4 A r p V H D).1 N))
          + Real.sqrt ((β * (D N : ℝ) * (q3 A r p V H D).1 N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N))
          + Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N)))
        = |I.κ| * Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * (q4 A r p V H D).1 N))
          + |I.κ| * Real.sqrt ((β * (D N : ℝ) * (q3 A r p V H D).1 N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N))
          + |I.κ| * Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N)) := by
          ring
      _ ≤ β * C * K + β * C * K + β * C * K := add_le_add (add_le_add e1 e2) e3
      _ = 3 * (β * C * K) := by ring

section Rand

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable (A r p V H D T) (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N))

variable {A r p V H D T net E}

end Rand

end TensorEngine.Rules.TrainedAttn
