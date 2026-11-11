/- The joint directions of a site's consumers (P51 §4.5): Gram–Schmidt over every forward input of every consumer as
   one class (`jcls`), whose span H holds each consumer's own directions, and the projections onto H (`projQ`) and
   its complement (`projC`) splitting the crop. -/
import TensorEngine.Proofs.TransposeBounds.ProgramBound

open Finset
open TensorEngine.Programs (dot cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-! ### Directions of any class map -/

section Gen

variable {N K C : ℕ} (c : ℕ → Fin C) (X : InMap)

/-- Directions of one class are Euclidean orthonormal or zero. -/
theorem qd_orthon_of (G : Fin N → Fin K → ℝ) {s t : ℕ} (hc : c s = c t) :
    ∑ i, qd c X G s i * qd c X G t i = if s = t ∧ qd c X G s ≠ 0 then 1 else 0 := by
  sorry

/-- An input lies in the span of its class's earlier directions. -/
theorem xin_span_of (G : Fin N → Fin K → ℝ) (t : ℕ) :
    xin X G t = ∑ s : Fin (t + 1), if c s = c t then dot (qd c X G s) (xin X G t) • qd c X G s else 0 := by
  sorry

/-- A vector orthogonal to every input of a class up to t is orthogonal to direction t. -/
theorem dot_qd_of_dot_xin (G : Fin N → Fin K → ℝ) (r : Fin N → ℝ) (t : ℕ)
    (h : ∀ a ≤ t, c a = c t → dot r (xin X G a) = 0) : dot r (qd c X G t) = 0 := by
  sorry

/-- Directions inherit a common coordinate support of their class's inputs. -/
theorem qd_support_of (G : Fin N → Fin K → ℝ) (P : Fin N → Prop) (t : ℕ)
    (h : ∀ a ≤ t, c a = c t → ∀ i, P i → xin X G a i = 0) : ∀ i, P i → qd c X G t i = 0 := by
  sorry

/-- Directions agree on a prefix. -/
theorem qd_restr_of {j K : ℕ} (h : j ≤ K) (G : Fin N → Fin K → ℝ) {s : ℕ} (hs : s ≤ j) :
    qd c X (fun i (b : Fin j) => G i (Fin.castLE h b)) s = qd c X G s := by
  sorry

end Gen

/-! ### The projection onto a family of orthonormal-or-zero vectors -/

section ProjQ

variable {N K : ℕ} (F : Finset (Fin K)) (q : Fin K → Fin N → ℝ) (d : ℕ)

/-- Q = Σ_{t∈F} q_t q_tᵀ. -/
def projQ (i j : Fin N) : ℝ := ∑ t ∈ F, q t i * q t j

variable {F q d}
variable (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0)
  (hs : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0)

include hon in
theorem isProjLe_projQ : IsProjLe F.card (projQ F q) := by
  sorry

theorem projC_add_projQ (i j : Fin N) :
    projC F q d i j + projQ F q i j = if i = j ∧ (i : ℕ) < d then 1 else 0 := by
  sorry

include hon hs in
/-- Pythagoras for the crop to the first d coordinates: ‖crop z‖² = ‖P z‖² + ‖Q z‖², P = diag(1_{<d}) − Q. -/
theorem crop_sq_eq (z : Fin N → ℝ) :
    ∑ j : Fin N, (if (j : ℕ) < d then z j else 0) ^ 2
      = ∑ i, (∑ j, projC F q d i j * z j) ^ 2 + ∑ i, (∑ j, projQ F q i j * z j) ^ 2 := by
  sorry

end ProjQ

/-! ### The consumers of a site -/

variable {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- The matrices read by a set of uses. -/
def consumers (S : Finset (Fin K)) : Finset (Fin M) := S.image fun k : Fin K => mat k

/-- The uses t < K of the matrices in C in direction b. -/
def usesC (C : Finset (Fin M)) (b : Bool) (K : ℕ) : Finset (Fin K) :=
  univ.filter fun t : Fin K => mat t ∈ C ∧ tr t = b

/-- One Gram–Schmidt class for the forward uses of the matrices in C, another for every other instruction. -/
def jcls (C : Finset (Fin M)) (t : ℕ) : Fin 2 := if mat t ∈ C ∧ tr t = false then 0 else 1

/-- Within the first K instructions every forward use of any matrix in C precedes every transposed use of any. -/
def GOrdered (C : Finset (Fin M)) (K : ℕ) : Prop :=
  ∀ s t, s < K → t < K → mat s ∈ C → mat t ∈ C → tr s = false → tr t = true → s < t

theorem ordered_of_gOrdered {C : Finset (Fin M)} (h : GOrdered mat tr C K) {w : Fin M} (hw : w ∈ C) :
    Ordered mat tr w K := by
  sorry

end TensorEngine.TransposeBounds
