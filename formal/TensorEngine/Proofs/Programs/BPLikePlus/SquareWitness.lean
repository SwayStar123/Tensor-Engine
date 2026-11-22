import TensorEngine.Proofs.Programs.Degenerate.BPLike
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.Initial.BPLikeDefs

noncomputable section

namespace TensorEngine.Programs.IV.SquareWitness

def μ : Fin 2 → ℝ := ![1, 0]
def ro (i : Fin 2) : Bool := decide (i = 1)
def tr (k : ℕ) : Bool := decide (k = 1)

/-- The row slots are x, v, Wx and the output of the reused transpose. -/
def φ : (k : ℕ) → (Fin k → ℝ) → (Fin (2 + k) → ℝ) → ℝ
  | 0, _, u => u 0
  | 1, m, u => (1 + m 0) * u 1 * u 2
  | _, _, _ => 0

/-- Register zero measures x² and the terminal register measures the transpose output's energy. -/
def ψ : (b : ℕ) → (Fin b → ℝ) → (Fin (2 + b) → ℝ) → ℝ
  | 0, _, u => u 0 ^ 2
  | 2, _, u => u 3 ^ 2
  | _, _, _ => 0

theorem signed : SignedMomentFeedback (width := fun k => 2 + k) φ ψ
    (oddV ro tr) (fun _ => false) tr 2 := by
  constructor <;> intro k hk m u <;> interval_cases k <;>
    norm_num [φ, ψ, tr, oddV, ro, flipB, pm] <;> ring

theorem regular : JointPLV φ ∧ JointPLV ψ := by
  constructor
  · intro k
    apply GenX.Plx.pl
    match k with
    | 0 => exact GenX.plx_coord _
    | 1 => exact (((GenX.plx_const 1).add (GenX.plx_coord _)).mul (GenX.plx_coord _)).mul (GenX.plx_coord _)
    | _ + 2 => exact GenX.plx_const 0
  · intro b
    apply GenX.Plx.pl
    match b with
    | 0 | 2 =>
      simp only [ψ, sq]
      exact (GenX.plx_coord _).mul (GenX.plx_coord _)
    | 1 => exact GenX.plx_const 0
    | _ + 3 => exact GenX.plx_const 0

end TensorEngine.Programs.IV.SquareWitness
