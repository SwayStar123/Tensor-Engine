import TensorEngine.Proofs.Programs.BPLikePlus.Initial
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.Programs.Degenerate.BPLike
import TensorEngine.Proofs.VardimReal.Identified

noncomputable section

namespace TensorEngine.VardimReal.VarDimWitness

open Programs

/-- Slots 0 and 1 hold x and v in separate classes. Slots 2 and 3 reuse W in opposite orientations. -/
def spec : Spec (Fin 2) where
  M := 3
  source := ![0, 1, 0]
  target := ![0, 1, 1]
  mat := fun k => if k = 0 then 0 else if k = 1 then 1 else 2
  tr := fun k => decide (k = 3)
  σ := fun _ => 1
  φ
    | 2, _, u => u 0
    | 3, m, u => (1 + m 2) * u 1 * u 2
    | _, _, _ => 0
  ψ
    | 2, _, u => u 0 ^ 2
    | 4, _, u => u 3 ^ 2
    | _, _, _ => 0
  momentClass := fun _ => 0

def rd (w : Fin 3) : Bool := decide (w = 1)

/-- The source seed has law N(1,1) and the target readout has law N(0,1). -/
def seeds : ClassSeeds spec 2 4 where
  prefix_le := by decide
  dim := fun _ => 1
  slot := Equiv.sigmaUnique (Fin 2) (fun _ => Fin 1)
  source_eq := by decide
  target_eq := by decide
  forward := by decide
  distinct := by
    intro i j
    -- On the two seed slots the matrix labels reduce to 0 and 1 respectively.
    fin_cases i <;> fin_cases j <;> decide
  reserved := by decide
  mean := fun c _ => if c = 0 then 1 else 0
  cov := fun _ => 1
  psd := fun _ => Matrix.PosSemidef.one

theorem signed : SignedMomentFeedback (width := id) seeds.body.φ seeds.body.ψ
    (oddG spec.mat spec.tr rd) (fun _ => false) spec.tr 4 := by
  constructor
  · intro k hk
    interval_cases k <;> intro m u
    · exact (one_mul (1 : ℝ)).symm
    · exact (one_mul (1 : ℝ)).symm
    · -- Expose the concrete row width so the slot numeral has type Fin 2.
      change Fin 2 → ℝ at u
      exact (one_mul (u 0)).symm
    · change Fin 3 → ℝ at u
      -- Only the readout at slot 1 changes sign in the transpose input.
      change (1 + m 2) * (-u 1) * u 2 = (-1) * ((1 + m 2) * u 1 * u 2)
      simp only [mul_neg, neg_mul, one_mul]
  · intro k hk
    -- Before slot 4 the only nonzero moment map reads the square of the fixed slot 0.
    interval_cases k <;> intro m u <;> exact (one_mul _).symm

theorem regular : (∃ L p, FeedbackPLProgram seeds.body 4 L p) ∧ seeds.body.MomentPL 4 := by
  have hconst {n : ℕ} (c : ℝ) : Limits.PseudoLipschitz (fun _ : Fin n → ℝ => c) 3 2 := by
    intro u v
    rw [sub_self, abs_zero]
    positivity
  have hsq {n : ℕ} (i : Fin n) : Limits.PseudoLipschitz (fun v : Fin n → ℝ => v i ^ 2) 1 1 := by
    simpa only [pow_two] using pseudoLipschitz_mul_coord i i
  refine ⟨⟨3, 2, ⟨by norm_num, ?_, ?_⟩⟩, ?_⟩
  · intro k hk
    simp only [show seeds.body.σ k = 1 by simp [ClassSeeds.body, spec], one_mul]
    interval_cases k <;> try exact hconst 1
    · exact (pseudoLipschitz_coord (2 : Fin 4)).mono (by norm_num) (by decide)
    · -- In the joint argument, coordinates 2, 4 and 5 are the register and the two row entries.
      change Limits.PseudoLipschitz (fun v : Fin 6 → ℝ => (1 + v 2) * v 4 * v 5) 3 2
      have hshift : Limits.PseudoLipschitz (fun v : Fin 6 → ℝ => 1 + v 2) 1 0 := by
        intro u v
        simpa only [add_sub_add_left_eq_sub] using pseudoLipschitz_coord (2 : Fin 6) u v
      have h := Programs.PseudoLipschitz.mul' hshift (pseudoLipschitz_mul_coord (4 : Fin 6) 5)
      norm_num [Pi.zero_apply] at h
      simpa only [mul_assoc] using h
  · intro b hb
    interval_cases b <;> try exact hconst 0
    exact (hsq (2 : Fin 4)).mono (by norm_num) (by decide)
  · -- The terminal register squares row entry 3 after all four register coordinates.
    exact ⟨1, 1, hsq (7 : Fin 8)⟩

end TensorEngine.VardimReal.VarDimWitness
