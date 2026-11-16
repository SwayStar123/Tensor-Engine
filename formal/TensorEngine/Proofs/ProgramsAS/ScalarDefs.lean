/- Programs whose inputs and moments read r scalars (TP4 Setup 7.2's initial scalars): the program at fixed scalars c
   (`atS`), width-dependent deterministic scalars c n (`xS`, e.g. the n^-a factors of abc-parametrizations), and joint
   pseudo-Lipschitz regularity in (scalars, moments, row) (`JointPLS`) for random scalars plugged in as c. -/
import TensorEngine.Proofs.Limits.Defs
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

lemma joinS_append (f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ} (x : Fin r → ℝ)
    (m u : Fin k → ℝ) : joinS f k (Fin.append x m) u = atS f x k m u := by
  simp only [joinS, atS, Fin.append_left, Fin.append_right]

/-- f is jointly pseudo-Lipschitz in (scalars, moments, row): f_k(c; m; u) as a function of the stacked vector
    (c, m, u), for every k. -/
def JointPLS (f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : Prop :=
  ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun v : Fin (r + k + k) → ℝ =>
    joinS f k (fun b => v (Fin.castAdd k b)) (fun c => v (Fin.natAdd (r + k) c))) L p

end TensorEngine.ProgramsAS
