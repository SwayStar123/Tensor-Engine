import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Geometry
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Interpolator

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def euclideanRows (S : Rows n K) : EuclideanSpace ℝ (Fin n × Fin K) :=
  WithLp.toLp 2 fun p => S p.1 p.2

def shiftedDraw (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (v : ℝ) : PrimitiveDraw M V n :=
  (x.1, x.2 + v • residualEntry P K c x e)

lemma matMulOutputs_on_fibre (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (v : ℝ) :
    matMulOutputs P K c (shiftedDraw P K c x e v) = matMulOutputs P K c x := by
  sorry

lemma rows_on_fibre (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (v : ℝ) {k : ℕ} (hk : k ≤ K) :
    P.rows k c (shiftedDraw P K c x e v) = P.rows k c x := by
  rw [← wFreeRows_matMulOutputs P K c (shiftedDraw P K c x e v) hk, matMulOutputs_on_fibre]
  exact wFreeRows_matMulOutputs P K c x hk

def rowTangent (P : PrimitiveProgram M V d) (k : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) : EuclideanSpace ℝ (Fin n × Fin (k + k)) :=
  deriv (fun v : ℝ => euclideanRows (P.rows k c (x.1, x.2 + v • Pi.single e 1))) 0

def transcriptTangent (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  deriv (fun v : ℝ => euclideanRows (matMulOutputs P K c (x.1, x.2 + v • Pi.single e 1))) 0

def registerTangent {k : ℕ} (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (R dR : Rows n (k + k)) : EuclideanSpace ℝ (Fin n) :=
  deriv (fun t : ℝ => WithLp.toLp 2 ((P.line k).reg c (R + t • dR))) 0

/-- Outer averaging costs at most a polynomial in row size in the Euclidean tangent norm. -/
lemma registerTangent_bound (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) {k : ℕ} (hk : k < K) :
    ∃ C : ℝ, ∃ D : ℕ, ∀ (n : ℕ) (R dR : Rows n (k + k)),
      ‖registerTangent P c R dR‖ ≤ C * (1 + ‖R‖)^D * ‖euclideanRows dR‖ := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
