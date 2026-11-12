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

/-- The span projection of an orthonormal-or-zero family has rank at most the size of the family. -/
lemma isProjLe_projS (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0) :
    IsProjLe F.card (projS F q) := by
  classical
  have hsym : ∀ i j, projS F q i j = projS F q j i := fun i j => by
    exact sum_congr rfl fun t _ => mul_comm _ _
  have hq : ∀ t ∈ F, ∀ i, ∑ j, projS F q i j * q t j = q t i := by
    intro t ht i
    rw [projS_apply]
    have hsum : ∑ t' ∈ F, q t' i * ∑ j, q t' j * q t j = if q t = 0 then 0 else q t i := by
      rw [sum_congr rfl fun t' ht' => by rw [hon t' ht' t ht]]
      by_cases h0 : q t = 0
      · simp [h0, ite_and, ht]
      · simp [h0, ite_and, ht]
    rw [hsum]
    split_ifs with h0
    · rw [h0, Pi.zero_apply]
    · rfl
  have hidem : ∀ i j, ∑ k, projS F q i k * projS F q k j = projS F q i j := by
    intro i j
    rw [projS_apply]
    have hinner : ∀ t ∈ F, ∑ k, q t k * projS F q k j = q t j := fun t ht => by
      rw [← hq t ht j]
      exact sum_congr rfl fun k _ => by
        rw [hsym k j]
        ring
    exact sum_congr rfl fun t ht => by rw [hinner t ht]
  have htr : ∑ i, projS F q i i = ((F.filter fun t => q t ≠ 0).card : ℝ) := by
    simp only [projS]
    rw [sum_comm, sum_congr rfl fun t ht => hon t ht t ht]
    simp only [true_and]
    rw [sum_boole]
  exact ⟨hsym, hidem, _, card_filter_le _ _, htr⟩

end ProjS

/-! ### A linear map killing a class's inputs kills its directions -/

/-- A linear map killing a class's inputs through t also kills its Gram–Schmidt direction at t. -/
lemma gsDir_ker {C n : ℕ} (cl : ℕ → Fin C) (x : ℕ → Fin n → ℝ) (L : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) :
    ∀ t, (∀ a ≤ t, cl a = cl t → L (x a) = 0) → L (gsDir cl x t) = 0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hx
  have hsum : L (∑ s ∈ range t, gsCoef cl x t s • gsDir cl x s) = 0 := by
    rw [map_sum]
    refine sum_eq_zero fun s hs => ?_
    have hst := mem_range.1 hs
    by_cases hm : cl s = cl t
    · rw [map_smul, ih s hst (fun a ha hc => hx a (ha.trans hst.le) (hc.trans hm)), smul_zero]
    · rw [Programs.gsCoef_of_ne cl x hm, zero_smul, map_zero]
  rw [Programs.gsDir_eq, map_smul, gsRes, map_sub, hsum, hx t le_rfl rfl, sub_zero, smul_zero]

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

lemma mmat_eq_zero (C : Finset (Fin M)) (t : ℕ) :
    mmat mat tr C t = 0 ↔ mat t ∈ C ∧ tr t = false := by
  by_cases h : mat t ∈ C ∧ tr t = false
  · simp [mmat, h]
  · simp [mmat, h]

lemma usesC_false (C : Finset (Fin M)) : usesC mat tr C false K = uses (mmat mat tr C) mtr 0 false K := by
  ext t
  by_cases h : mat t ∈ C ∧ tr t = false <;> simp [usesC, uses, mmat, mtr, h]

/-- The uses of the consumer set are counted by summing the uses of each consumer. -/
lemma card_usesC (C : Finset (Fin M)) (b : Bool) :
    (usesC mat tr C b K).card = ∑ w ∈ C, (uses mat tr w b K).card := by
  have hf : ∀ w ∈ C, (usesC mat tr C b K).filter (fun t : Fin K => mat t = w) = uses mat tr w b K := by
    intro w hw
    ext t
    simp only [usesC, uses, filter_filter, mem_filter, mem_univ, true_and]
    constructor
    · rintro ⟨⟨_, hb⟩, hm⟩
      exact ⟨hm, hb⟩
    · rintro ⟨hm, hb⟩
      have hmem : mat t ∈ C := by
        rw [hm]
        exact hw
      exact ⟨⟨hmem, hb⟩, hm⟩
  rw [card_eq_sum_card_fiberwise (f := fun t : Fin K => mat t) (s := usesC mat tr C b K) (t := C)
    (fun t ht => (mem_filter.1 ht).2.1)]
  exact sum_congr rfl fun w hw => congrArg Finset.card (hf w hw)

variable (G : Fin N → Fin K → ℝ) (C : Finset (Fin M))

/-- The merged directions are orthonormal or zero (`qd_orthon` for the merged class). -/
lemma merged_orthon : ∀ t ∈ usesC mat tr C false K, ∀ t' ∈ usesC mat tr C false K,
    ∑ i, qd (cls (mmat mat tr C) mtr) X G t i * qd (cls (mmat mat tr C) mtr) X G t' i
      = if t = t' ∧ qd (cls (mmat mat tr C) mtr) X G t ≠ 0 then 1 else 0 := by
  rw [usesC_false]
  exact qd_orthon (mmat mat tr C) mtr X G

/-- The merged forward directions inherit the common coordinate support of the consumer inputs. -/
lemma merged_support {d : ℕ}
    (hx : ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0) :
    ∀ t ∈ usesC mat tr C false K, ∀ i : Fin N, d ≤ (i : ℕ) →
      qd (cls (mmat mat tr C) mtr) X G t i = 0 := by
  have hs : ∀ t < K, mmat mat tr C t = 0 → mtr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0 := by
    intro t ht hm _
    obtain ⟨hmem, htr⟩ := (mmat_eq_zero mat tr C t).1 hm
    exact hx t ht hmem htr
  intro t ht i hi
  rw [usesC_false] at ht
  obtain ⟨hm, hb⟩ := (mem_filter.1 ht).2
  exact qd_support (mmat mat tr C) mtr X G hs t t.isLt hm hb i hi

/-- The complement projection of the merged forward span kills every consumer forward input. -/
lemma projC_merged_xin {d : ℕ}
    (hx : ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {t : ℕ} (ht : t < K) (hm : mat t ∈ C) (htr : tr t = false) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun s => qd (cls (mmat mat tr C) mtr) X G s) d i j * xin X G t j = 0 := by
  have hmt : mmat mat tr C t = 0 := (mmat_eq_zero mat tr C t).2 ⟨hm, htr⟩
  rw [xin_span (mmat mat tr C) mtr X G hmt (show mtr t = false from rfl)]
  simp only [Finset.sum_apply, mul_sum]
  rw [sum_comm]
  refine sum_eq_zero fun s _ => ?_
  by_cases hs : mmat mat tr C s = 0 ∧ mtr s = false
  · simp only [if_pos hs, Pi.smul_apply, smul_eq_mul]
    have hst := s.isLt
    let sK : Fin K := ⟨s, by omega⟩
    have hsC : mat s ∈ C ∧ tr s = false := (mmat_eq_zero mat tr C s).1 hs.1
    have hmem : sK ∈ usesC mat tr C false K := mem_filter.2 ⟨mem_univ _, hsC⟩
    have hq := projC_q (merged_orthon mat tr X G C) (merged_support mat tr X G C hx) hmem i
    calc
      _ = dot (qd (cls (mmat mat tr C) mtr) X G s) (xin X G t) *
          ∑ j, projC (usesC mat tr C false K)
            (fun a => qd (cls (mmat mat tr C) mtr) X G a) d i j *
              qd (cls (mmat mat tr C) mtr) X G s j := by
        rw [mul_sum]
        exact sum_congr rfl fun j _ => by ring
      _ = 0 := by rw [hq, mul_zero]
  · simp only [if_neg hs, Pi.zero_apply, mul_zero, sum_const_zero]

/-- The complement projection of the merged forward span kills every per-matrix forward direction of a consumer. -/
lemma projC_merged_qd {d : ℕ}
    (hx : ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {t : ℕ} (ht : t < K) (hm : mat t ∈ C) (htr : tr t = false) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun s => qd (cls (mmat mat tr C) mtr) X G s) d i j
      * qd (cls mat tr) X G t j = 0 := by
  let P := projC (usesC mat tr C false K) (fun s => qd (cls (mmat mat tr C) mtr) X G s) d
  let L : (Fin N → ℝ) →ₗ[ℝ] (Fin N → ℝ) :=
    { toFun := fun z i => ∑ j, P i j * z j
      map_add' := fun u v => by
        funext i
        change ∑ j, P i j * (u j + v j) = (∑ j, P i j * u j) + ∑ j, P i j * v j
        simp only [mul_add, sum_add_distrib]
      map_smul' := fun c z => by
        funext i
        change ∑ j, P i j * (c * z j) = c * ∑ j, P i j * z j
        rw [mul_sum]
        exact sum_congr rfl fun j _ => by ring }
  have hker : L (gsDir (cls mat tr) (xin X G) t) = 0 := by
    apply gsDir_ker (cls mat tr) (xin X G) L t
    intro a ha hc
    obtain ⟨hma, htra⟩ := (cls_eq_iff mat tr).1 hc
    have hmem : mat a ∈ C := by
      rw [hma]
      exact hm
    funext j
    exact projC_merged_xin mat tr X G C hx (ha.trans_lt ht) hmem (htra.trans htr) j
  have hq : L (qd (cls mat tr) X G t) = 0 := by
    rw [qd, map_smul, hker, smul_zero]
  exact congrFun hq i

end TensorEngine.TransposeBounds
