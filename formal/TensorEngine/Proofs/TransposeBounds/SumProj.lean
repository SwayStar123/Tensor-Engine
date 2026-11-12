/- P51 §4.5 (a sum of transposed vectors at a gradient fan-in), the consumer set's objects: the global ordering
   `GOrdered`, the merged forward class of a set C of matrices (`mmat`, one Gram–Schmidt over all their forward
   inputs), the projection onto their span (`projS`), and the facts that the complement projection `projC` kills every
   consumer forward input and every per-matrix forward direction (`projC_merged_xin`, `projC_merged_qd`). -/
import TensorEngine.Proofs.TransposeBounds.ProgramBound

open Finset
open TensorEngine.Programs (dot cls ip gsDir gsNrm gsRes gsCoef)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-! ### Rank-F projections -/

section ProjS

variable {N K : ℕ} (F : Finset (Fin K)) (q : Fin K → Fin N → ℝ)

/-- Q = Σ_{t∈F} q_t q_tᵀ, the projection onto the span of an orthonormal-or-zero family. -/
def projS (i j : Fin N) : ℝ := ∑ t ∈ F, q t i * q t j

variable {F q}

lemma projS_apply (z : Fin N → ℝ) (i : Fin N) :
    ∑ j, projS F q i j * z j = ∑ t ∈ F, q t i * ∑ j, q t j * z j := by
  simp only [projS, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun t _ => sum_congr rfl fun j _ => by ring

/-- crop_d − `projC` = `projS`. -/
lemma projC_add_projS (d : ℕ) (i j : Fin N) :
    projC F q d i j + projS F q i j = if i = j ∧ (i : ℕ) < d then 1 else 0 := by
  simp only [projC, projS, sub_add_cancel]

/-- PLAN. Symmetry: `mul_comm` termwise. Idempotence: expand with `projS_apply` (z := fun k => projS F q k j), swap
    sums, use `hon` (Σ_k q_t k q_t' k = [t = t' ∧ q_t ≠ 0]) and that q_t = 0 kills its own term. Trace:
    Σ_i Σ_t q_t i² = Σ_t [q_t ≠ 0] = (F.filter (q · ≠ 0)).card ≤ F.card (as in `projC_trace`). -/
lemma isProjLe_projS (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0) :
    IsProjLe F.card (projS F q) := by
  sorry

end ProjS

/-! ### A linear map killing a class's inputs kills its directions -/

/-- PLAN. Strong induction on t, the proof of `gsDir_support` with `L` in place of the coordinate evaluation:
    `Programs.gsDir_eq`, `map_smul`, `gsRes`, `map_sub`, `map_sum`; each summand is `gsCoef • gsDir s`, zero by the
    induction hypothesis when `cl s = cl t` and by `Programs.gsCoef_of_ne` otherwise. -/
lemma gsDir_ker {C n : ℕ} (cl : ℕ → Fin C) (x : ℕ → Fin n → ℝ) (L : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) :
    ∀ t, (∀ a ≤ t, cl a = cl t → L (x a) = 0) → L (gsDir cl x t) = 0 := by
  sorry

/-! ### The consumer set -/

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The uses t < K, in direction b, of the matrices in C. -/
def usesC (C : Finset (Fin M)) (b : Bool) (K : ℕ) : Finset (Fin K) :=
  univ.filter fun t : Fin K => mat t ∈ C ∧ tr t = b

/-- Within the first K instructions every forward use of a matrix in C precedes every transposed use of a matrix
    in C (P51 §4.5: global consumer ordering). -/
def GOrdered (C : Finset (Fin M)) (K : ℕ) : Prop :=
  ∀ s t, s < K → t < K → mat s ∈ C → mat t ∈ C → tr s = false → tr t = true → s < t

variable {mat tr}

lemma GOrdered.ordered {C : Finset (Fin M)} (h : GOrdered mat tr C K) {w : Fin M} (hw : w ∈ C) :
    Ordered mat tr w K := fun s t hs ht hms hmt hts htt =>
  h s t hs ht (by rw [hms]; exact hw) (by rw [hmt]; exact hw) hts htt

variable (mat tr)

/-- The matrices of a site's transposed uses. -/
def consumers (S : Finset (Fin K)) : Finset (Fin M) := S.image fun k : Fin K => mat k

/-- R_v = Σ_{k∈S} m_w / d over the site's uses. -/
def siteRho (m : Fin M → ℕ) (d : ℕ) (S : Finset (Fin K)) : ℝ := ∑ k ∈ S, (m (mat k) : ℝ) / d

/-- The class map merging the forward uses of the matrices in C (class 0); every other instruction is class 1. -/
def mmat (C : Finset (Fin M)) (t : ℕ) : Fin 2 := if mat t ∈ C ∧ tr t = false then 0 else 1

/-- The merged class map's direction flag: every instruction counts as forward. -/
def mtr : ℕ → Bool := fun _ => false

lemma usesC_false (C : Finset (Fin M)) : usesC mat tr C false K = uses (mmat mat tr C) mtr 0 false K := by
  ext t
  by_cases h : mat t ∈ C ∧ tr t = false <;> simp [usesC, uses, mmat, mtr, h]

/-- PLAN. `Finset.card_eq_sum_card_fiberwise` with f := fun t => mat t, then `filter_filter` to identify each fibre
    with `uses mat tr w b K`. -/
lemma card_usesC (C : Finset (Fin M)) (b : Bool) :
    (usesC mat tr C b K).card = ∑ w ∈ C, (uses mat tr w b K).card := by
  sorry

variable (G : Fin N → Fin K → ℝ) (C : Finset (Fin M))

/-- The merged directions are orthonormal or zero (`qd_orthon` for the merged class). -/
lemma merged_orthon : ∀ t ∈ usesC mat tr C false K, ∀ t' ∈ usesC mat tr C false K,
    ∑ i, qd (cls (mmat mat tr C) mtr) X G t i * qd (cls (mmat mat tr C) mtr) X G t' i
      = if t = t' ∧ qd (cls (mmat mat tr C) mtr) X G t ≠ 0 then 1 else 0 := by
  rw [usesC_false]
  exact qd_orthon (mmat mat tr C) mtr X G

/-- PLAN. `qd_support (mmat mat tr C) mtr X G` at w := 0, b := false; its hypothesis is `hx`, since
    `mmat mat tr C t = 0 ↔ mat t ∈ C ∧ tr t = false`. -/
lemma merged_support {d : ℕ}
    (hx : ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0) :
    ∀ t ∈ usesC mat tr C false K, ∀ i : Fin N, d ≤ (i : ℕ) →
      qd (cls (mmat mat tr C) mtr) X G t i = 0 := by
  sorry

/-- The complement projection of the merged forward span kills every consumer forward input.
    PLAN. `xin_span (mmat mat tr C) mtr X G` (w := 0, b := false) writes xin t as Σ_{s ≤ t, merged} ⟨q̃_s, x⟩ q̃_s;
    push the sum through (`mul_sum`, `sum_comm`), each term is 0 by `projC_q` (with `merged_orthon`,
    `merged_support`), the index s : Fin (t + 1) read as ⟨s, _⟩ : Fin K in `usesC`. -/
lemma projC_merged_xin {d : ℕ}
    (hx : ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {t : ℕ} (ht : t < K) (hm : mat t ∈ C) (htr : tr t = false) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun s => qd (cls (mmat mat tr C) mtr) X G s) d i j * xin X G t j = 0 := by
  sorry

/-- The complement projection of the merged forward span kills every per-matrix forward direction of a consumer.
    PLAN. `gsDir_ker (cls mat tr) (xin X G)` with L := the linear map z ↦ (i ↦ Σ_j projC … i j * z j)
    (`Matrix.toLin'` or an explicit `LinearMap`); its hypothesis at a ≤ t with `cls mat tr a = cls mat tr t`
    (`cls_eq_iff`: mat a = w, tr a = false) is `projC_merged_xin`. Then `qd = (√N)⁻¹ • gsDir` and `map_smul`. -/
lemma projC_merged_qd {d : ℕ}
    (hx : ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {t : ℕ} (ht : t < K) (hm : mat t ∈ C) (htr : tr t = false) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun s => qd (cls (mmat mat tr C) mtr) X G s) d i j
      * qd (cls mat tr) X G t j = 0 := by
  sorry

end TensorEngine.TransposeBounds
