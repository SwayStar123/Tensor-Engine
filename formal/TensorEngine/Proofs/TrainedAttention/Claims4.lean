/- The downstream ops' per-op claims (W_o, res, ln_f, unembed) for `qAll`, from the realisation: pointwise bounds on E
   (the chain through the prefix and the attention part) integrated against the event (`tE_le*`). -/
import TensorEngine.Proofs.TrainedAttention.Claims1
import TensorEngine.Proofs.TrainedAttention.Claims4Basic
import TensorEngine.Proofs.TrainedAttention.Quant2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Down

variable {net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)} {E : ∀ N, Set (Ω N)} {β KS KZ KU : ℝ}

/-- The pointwise facts downstream of the attention output, on E. -/
theorem down_pointwise (S : Scales A r p V H D T ed hk) (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) (N : ℝ) (hN : 1 ≤ N)
    (ω : Ω N) (hω : ω ∈ E N) :
    meanSquare (H N * D N) (net N ω).Z ≤ Real.exp (2 * M0) * (q5 A r p V H D).1 N ∧
    (∀ c, meanSquare (H N * D N) ((net N ω).dZ c) ≤ chq (q9 A r p V H D T net E β KS M0 M1) c N) ∧
    meanSquare (H N * D N) (net N ω).o ≤ p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 *
      (NW A r N * meanSquare (H N * D N) (net N ω).Z) ∧
    meanSquare (H N * D N) ((net N ω).dO 0) ≤ 3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N *
      p.aO N ^ 2 * meanSquare (H N * D N) (net N ω).Z) + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N
      * (p.aO N ^ 2 + p.gO N ^ 2) * chq (q9 A r p V H D T net E β KS M0 M1) 0 N)) ∧
    meanSquare (H N * D N) ((net N ω).dO 1) ≤ 3 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N *
      chq (q9 A r p V H D T net E β KS M0 M1) 1 N + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N *
      (p.aO N ^ 2 + p.gO N ^ 2) * chq (q9 A r p V H D T net E β KS M0 M1) 1 N) + p.ko N ^ 2 *
      rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N * chq (q9 A r p V H D T net E β KS M0 M1) 0 N) ∧
    meanSquare (H N * D N) ((net N ω).dO 2) ≤ 3 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N *
      (chq (q9 A r p V H D T net E β KS M0 M1) 2 N + chq (q9 A r p V H D T net E β KS M0 M1) 3 N)) ∧
    meanSquare (H N * D N) ((net N ω).dO 3) ≤ 3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N *
      (p.aO N ^ 2 + p.gO N ^ 2) * (chq (q9 A r p V H D T net E β KS M0 M1) 2 N + chq (q9 A r p V H D T net E β KS M0 M1) 3 N))) := by
  have hC := R.cond N hN ω hω
  have hNW := NW_pos (A := A) (r := r) N hN
  obtain ⟨-, -, -, -, hZ, hdZ⟩ := attn_chain A r p V H D T N β KS M0 M1 (Zf V H D T net E) hNW (net N ω) hC
    (R.head N hN ω hω) R.hβ (hM0 N hN ω hω) (hM1 N hN ω hω)
  obtain ⟨hV, hH, hD⟩ := hC.pos
  have hn : 0 < H N * D N := Nat.mul_pos hH hD
  have hko : (net N ω).ko = p.ko N := hC.mult.2.2.2.2.1
  have hPS : PS H D N = 64 * (((H N * D N : ℕ) : ℝ) + ((H N * D N : ℕ) : ℝ) ^ 2 / ((H N * D N : ℕ) : ℝ)) := rfl
  obtain ⟨h1, h2, h3, h4, h5⟩ := linQ_dominates hn hn (net N ω).ko (p.sO N) (p.aO N) (p.gO N) (net N ω).Wo (net N ω).Go
    (net N ω).dWo hC.opO hC.eO.1 hC.eO.2 (net N ω).Z (net N ω).dZ (rho (PS H D) (NW A r) N) (PS H D N) (NW A r N)
    (meanSquare (H N * D N) (net N ω).Z) (fun c => chq (q9 A r p V H D T net E β KS M0 M1) c N) le_rfl hdZ hPS
    (one_le_rho _ _ _) (P_le_rho _ _ N hNW)
  rw [hko] at h1 h2 h3 h4 h5
  refine ⟨hZ, hdZ, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [Inst.o, hko]; exact h1
  · simp only [Inst.dO, hko]; exact h2
  · simp only [Inst.dO, hko]; exact h3
  · simp only [Inst.dO, hko]; exact h4
  · simp only [Inst.dO, hko]; exact h5

end Down

end TensorEngine.Rules.TrainedAttn
