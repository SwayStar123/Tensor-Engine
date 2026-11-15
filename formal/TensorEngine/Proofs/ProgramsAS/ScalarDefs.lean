/- Programs whose inputs and moments read r scalars that depend on the width (TP4 Setup 7.2's initial scalars, e.g.
   the n^-a factors of abc-parametrizations): at width n they read c n. -/
import TensorEngine.Proofs.Programs.General.X.MDefs

namespace TensorEngine.ProgramsAS

open Programs.GenX (InMap xM)

variable {r : ℕ}

/-- The program at fixed scalars c. -/
def atS (φ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (c : Fin r → ℝ) :
    (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun k => φ k c

/-- The input map at width n: inputs and moments read the scalars c n. -/
noncomputable def xS (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (c : ℕ → Fin r → ℝ) : InMap :=
  fun {n} a G => xM σ (atS φ (c n)) (atS ψ (c n)) (n := n) a G

/-- (scalars, moments) read as one coefficient vector. -/
def joinS (φ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (k : ℕ) (m : Fin (r + k) → ℝ)
    (u : Fin k → ℝ) : ℝ :=
  φ k (fun i => m (Fin.castAdd k i)) (fun b => m (Fin.natAdd r b)) u

end TensorEngine.ProgramsAS
