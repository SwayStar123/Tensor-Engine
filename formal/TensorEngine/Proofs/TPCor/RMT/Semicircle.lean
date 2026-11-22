import Mathlib.Combinatorics.Enumerative.Catalan.Basic
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.TPCor.RMT.Moments

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

def semicircleLaw : Measure ℝ :=
  volume.withDensity fun x : ℝ => ENNReal.ofReal (Real.sqrt (4 - x ^ 2) / (2 * Real.pi))

def semicircleMoment (k : ℕ) : ℝ := if k % 2 = 0 then (catalan (k / 2) : ℝ) else 0

def goe {n : ℕ} (G : Square n) : Square n :=
  let W := (Real.sqrt 2)⁻¹ • G
  W + W.conjTranspose

theorem goe_hermitian {n : ℕ} (G : Square n) : (goe G).IsHermitian :=
  Matrix.isHermitian_add_transpose_self _

def powerRead {k : ℕ} (t : ℕ) (u : Fin k → ℝ) : ℝ :=
  if t = 0 then Programs.eg u 0 else Programs.eg u (2 * t - 1) + Programs.eg u (2 * t)

/-- Register zero is a fresh probe and each subsequent pair uses opposite orientations [S:59–64]. -/
def goeProgram (t : ℕ) :=
  ProgramsModes.momentFreeRowModel
    (fun k => if k = 0 then (0 : Fin 2) else 1)
    (fun k => decide (0 < k ∧ k % 2 = 0))
    (fun k => if k = 0 then 1 else (Real.sqrt 2)⁻¹)
    (fun k u => if k = 0 then 1 else powerRead ((k - 1) / 2) u) (2 * t + 1)

def goeLimit (t : ℕ) : ℝ :=
  (goeProgram t).expectation (fun u => Programs.eg u 0 * powerRead t u)

/-- The two-register implementation executes the power probe exactly [S:51–64]. -/
theorem goe_program_power (t n : ℕ) (G : Programs.Idx 2 n → ℝ) (i : Fin n) :
    let D := goeProgram t
    let A := goe ((Real.sqrt n)⁻¹ • Matrix.of (Programs.blk G 1))
    let z := (goeProgram 0).row n G
    powerRead t (D.row n G i) = ((A ^ t).mulVec (fun j => Programs.eg (z j) 0)) i := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- Conditional mean convergence in the probe variable gives the trace limit [S:150–161]. -/
theorem goe_trace_to_program (X : SquareDraw P 1) (t : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ t)) (goeLimit t) := by
  sorry

def GoeRecurrence (b : ℕ → ℕ → ℝ) : Prop :=
  (∀ t, b t t = 1) ∧ ∀ t r, r ≤ t →
    b (t + 1) r = ∑ s : Fin t, if r ≤ (s : ℕ) then b s r * b t ((s : ℕ) + 1) else 0

/-- The hat and dot expansion identifies the probe coefficient [S:166–201, eqn:Zzt]. -/
theorem goe_limit_coefficients :
    ∃ b, GoeRecurrence b ∧ ∀ t, goeLimit t = b t 0 := by
  sorry

/-- Catalan convolution solves the triangular coefficient system [S:198–208, eqn:Catalan]. -/
theorem goe_coefficients_catalan {b} (hb : GoeRecurrence b) (t r : ℕ) (hr : r ≤ t) :
    b t r = semicircleMoment (t - r) := by
  sorry

/-- GOE power traces converge almost surely to the parity-indexed Catalan sequence [S:28–40, S:208]. -/
theorem semicircle_trace_moments (X : SquareDraw P 1) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ k)) (semicircleMoment k) := by
  obtain ⟨b, hb, he⟩ := goe_limit_coefficients
  simpa only [he k, goe_coefficients_catalan hb k 0 (Nat.zero_le _), Nat.sub_zero] using
    goe_trace_to_program X k

/-- The normalized semicircle density realizes the Catalan moments [S:11–13, S:28–40]. -/
theorem semicircle_density_moments :
    CompactLaw semicircleLaw ∧ ∀ k, moment semicircleLaw k = semicircleMoment k := by
  sorry

/-- TP3's GOE semicircle law [S:14–22, thm:semicircleLawGOE]. -/
theorem semicircle_esd (X : SquareDraw P 1) :
    WeakAS P (fun n ω => esd (goe_hermitian (X.weight n ω 0))) semicircleLaw := by
  apply weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => goe (X.weight n ω 0)) (fun n ω => goe_hermitian (X.weight n ω 0))
    semicircle_density_moments.1
  intro k
  rw [semicircle_density_moments.2 k]
  exact semicircle_trace_moments X k

end TensorEngine.TPCor.RMT
