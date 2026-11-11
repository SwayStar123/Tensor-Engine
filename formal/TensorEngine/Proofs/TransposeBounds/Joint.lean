/- The joint directions of a site's consumers (P51 §4.5): Gram–Schmidt over every forward input of every consumer as
   one class (`jcls`), whose span H holds each consumer's own directions, and the projections onto H (`projQ`) and
   its complement (`projC`) splitting the crop. -/
import TensorEngine.Proofs.TransposeBounds.ProgramBound

open Finset
open TensorEngine.Programs (dot cls ip gsDir gsNrm gsRes gsCoef)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-! ### Directions of any class map -/

section Gen

variable {N K C : ℕ} (c : ℕ → Fin C) (X : InMap)

/-- Directions of one class are Euclidean orthonormal or zero. -/
theorem qd_orthon_of (G : Fin N → Fin K → ℝ) {s t : ℕ} (hc : c s = c t) :
    ∑ i, qd c X G s i * qd c X G t i = if s = t ∧ qd c X G s ≠ 0 then 1 else 0 := by
  change dot (qd c X G s) (qd c X G t) = _
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · have h0 : ∀ v : Fin 0 → ℝ, v = 0 := fun v => Subsingleton.elim _ _
    simp [dot, h0 (qd c X G s)]
  have hz : ∀ u, qd c X G u = 0 ↔ gsNrm c (xin X G) u = 0 := fun u => by
    constructor
    · intro h
      have hd : gsDir c (xin X G) u = 0 := by
        rcases smul_eq_zero.1 h with h0 | h0
        · exact absurd h0 (inv_ne_zero (Real.sqrt_pos.2 (Nat.cast_pos.2 hN)).ne')
        · exact h0
      have hr := Programs.gsRes_eq c (xin X G) u
      rw [hd, smul_zero] at hr
      rw [gsNrm, hr, Programs.ip_zero_left, Real.sqrt_zero]
    · intro h
      rw [qd, Programs.gsDir_of_nrm_zero _ _ h, smul_zero]
  have hd : dot (qd c X G s) (qd c X G t) = ip (gsDir c (xin X G) s) (gsDir c (xin X G) t) := by
    unfold dot qd
    exact Programs.sum_smul_mul_smul _ _
  rw [hd]
  by_cases hst : s = t
  · subst hst
    rw [Programs.ip_dir_self]
    by_cases h : gsNrm c (xin X G) s = 0
    · simp [h, (hz s).2 h]
    · simp [h, mt (hz s).1 h]
  · rw [ite_eq_right (fun h => hst h.1)]
    rcases lt_or_gt_of_ne hst with h | h
    · rw [Programs.ip_comm]
      exact (Programs.gs_orth c (xin X G) t s h hc).2
    · exact (Programs.gs_orth c (xin X G) s t h hc.symm).2

/-- An input lies in the span of its class's earlier directions. -/
theorem xin_span_of (G : Fin N → Fin K → ℝ) (t : ℕ) :
    xin X G t = ∑ s : Fin (t + 1), if c s = c t then dot (qd c X G s) (xin X G t) • qd c X G s else 0 := by
  conv_lhs => rw [gs_span c (xin X G) t]
  rw [← Fin.sum_univ_eq_sum_range (fun s => (if c s = c t then
    ip (xin X G t) (gsDir c (xin X G) s) else 0) • gsDir c (xin X G) s)]
  refine sum_congr rfl fun s _ => ?_
  by_cases h : c s = c t
  · rw [ite_eq_left h, ite_eq_left h, qd, dot_smul_left, smul_smul]
    congr 1
    rw [mul_comm, ← mul_assoc, Programs.inv_sqrt_mul_self, dot_comm, ip, dot, div_eq_inv_mul]
  · rw [ite_eq_right h, ite_eq_right h, zero_smul]

/-- A vector orthogonal to every input of a class up to t is orthogonal to direction t. -/
theorem dot_qd_of_dot_xin (G : Fin N → Fin K → ℝ) (r : Fin N → ℝ) (t : ℕ)
    (h : ∀ a ≤ t, c a = c t → dot r (xin X G a) = 0) : dot r (qd c X G t) = 0 := by
  have key : ∀ t, (∀ a ≤ t, c a = c t → dot r (xin X G a) = 0) → dot r (gsDir c (xin X G) t) = 0 := by
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
    intro h
    have hsum : dot r (∑ s ∈ range t, gsCoef c (xin X G) t s • gsDir c (xin X G) s) = 0 := by
      rw [dot_comm, dot_sum_left]
      refine sum_eq_zero fun s hs => ?_
      have hst := mem_range.1 hs
      by_cases hm : c s = c t
      · rw [dot_smul_left, dot_comm, ih s hst (fun a ha hc => h a (ha.trans hst.le) (hc.trans hm)), mul_zero]
      · rw [Programs.gsCoef_of_ne c (xin X G) hm, zero_smul]
        simp [dot]
    rw [Programs.gsDir_eq, dot_comm, dot_smul_left, dot_comm, gsRes, dot_sub_right, hsum, h t le_rfl rfl,
      sub_zero, mul_zero]
  rw [qd, dot_comm, dot_smul_left, dot_comm, key t h, mul_zero]

/-- Directions inherit a common coordinate support of their class's inputs. -/
theorem qd_support_of (G : Fin N → Fin K → ℝ) (P : Fin N → Prop) (t : ℕ)
    (h : ∀ a ≤ t, c a = c t → ∀ i, P i → xin X G a i = 0) : ∀ i, P i → qd c X G t i = 0 := by
  intro i hi
  rw [qd, Pi.smul_apply, gsDir_support c (xin X G) P t h i hi, smul_zero]

/-- Directions agree on a prefix. -/
theorem qd_restr_of {j K : ℕ} (h : j ≤ K) (G : Fin N → Fin K → ℝ) {s : ℕ} (hs : s ≤ j) :
    qd c X (fun i (b : Fin j) => G i (Fin.castLE h b)) s = qd c X G s := by
  rw [qd, qd, (Programs.gs_congr c (xin X _) s fun _ ha => xin_restr X h G (ha.trans hs)).1]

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
  refine ⟨fun i j => sum_congr rfl fun t _ => mul_comm _ _, fun i j => ?_,
    (F.filter fun t => q t ≠ 0).card, card_filter_le _ _, ?_⟩
  · calc ∑ k, projQ F q i k * projQ F q k j
        = ∑ t ∈ F, ∑ t' ∈ F, q t' i * (∑ k, q t' k * q t k) * q t j := by
          simp only [projQ, sum_mul, mul_sum]
          rw [sum_comm]
          refine sum_congr rfl fun t _ => ?_
          rw [sum_comm]
          exact sum_congr rfl fun t' _ => sum_congr rfl fun k _ => by ring
      _ = projQ F q i j := by
          rw [projQ]
          refine sum_congr rfl fun t ht => ?_
          rw [sum_congr rfl fun t' ht' => by rw [hon t' ht' t ht]]
          by_cases h0 : q t = 0
          · simp [h0, ite_and, ht]
          · simp [h0, ite_and, ht]
  · calc ∑ i, projQ F q i i = ∑ t ∈ F, ∑ i, q t i * q t i := by
          simp only [projQ]
          rw [sum_comm]
      _ = _ := by
          rw [sum_congr rfl fun t ht => by rw [hon t ht t ht]]
          simp [Finset.card_filter]

theorem projC_add_projQ (i j : Fin N) :
    projC F q d i j + projQ F q i j = if i = j ∧ (i : ℕ) < d then 1 else 0 := by
  rw [projC, projQ, sub_add_cancel]

include hon hs in
/-- Pythagoras for the crop to the first d coordinates: ‖crop z‖² = ‖P z‖² + ‖Q z‖², P = diag(1_{<d}) − Q. -/
theorem crop_sq_eq (z : Fin N → ℝ) :
    ∑ j : Fin N, (if (j : ℕ) < d then z j else 0) ^ 2
      = ∑ i, (∑ j, projC F q d i j * z j) ^ 2 + ∑ i, (∑ j, projQ F q i j * z j) ^ 2 := by
  have hb : ∀ i, ∑ j, projQ F q i j * z j = ∑ t ∈ F, q t i * ∑ j, q t j * z j := fun i => by
    simp only [projQ, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun t _ => sum_congr rfl fun j _ => by ring
  have hcrop : ∀ i : Fin N, (if (i : ℕ) < d then z i else 0)
      = ∑ j, projC F q d i j * z j + ∑ j, projQ F q i j * z j := fun i => by
    rw [projC_apply, hb, sub_add_cancel]
  have hab : ∑ i, (∑ j, projC F q d i j * z j) * ∑ j, projQ F q i j * z j = 0 := by
    have e : ∀ t ∈ F, ∑ i, (∑ j, projC F q d i j * z j) * (q t i * ∑ j, q t j * z j) = 0 := fun t ht => by
      have e0 : ∑ i, (∑ j, projC F q d i j * z j) * q t i = 0 := by
        simp only [sum_mul]
        rw [sum_comm]
        refine sum_eq_zero fun j _ => ?_
        calc ∑ i, projC F q d i j * z j * q t i = z j * ∑ i, projC F q d j i * q t i := by
              rw [mul_sum]
              exact sum_congr rfl fun i _ => by
                rw [projC_symm]
                ring
          _ = 0 := by rw [projC_q hon hs ht, mul_zero]
      calc ∑ i, (∑ j, projC F q d i j * z j) * (q t i * ∑ j, q t j * z j)
          = (∑ j, q t j * z j) * ∑ i, (∑ j, projC F q d i j * z j) * q t i := by
            rw [mul_sum]
            exact sum_congr rfl fun i _ => by ring
        _ = 0 := by rw [e0, mul_zero]
    calc ∑ i, (∑ j, projC F q d i j * z j) * ∑ j, projQ F q i j * z j
        = ∑ i, ∑ t ∈ F, (∑ j, projC F q d i j * z j) * (q t i * ∑ j, q t j * z j) :=
          sum_congr rfl fun i _ => by rw [hb, mul_sum]
      _ = ∑ t ∈ F, ∑ i, (∑ j, projC F q d i j * z j) * (q t i * ∑ j, q t j * z j) := sum_comm
      _ = 0 := sum_eq_zero e
  simp only [hcrop, add_sq, sum_add_distrib]
  have h2 : ∑ i, 2 * (∑ j, projC F q d i j * z j) * ∑ j, projQ F q i j * z j = 0 := by
    simp_rw [mul_assoc]
    rw [← mul_sum, hab, mul_zero]
  rw [h2]
  ring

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
  intro s t hs ht hms hmt hts htt
  exact h s t hs ht (by rwa [hms]) (by rwa [hmt]) hts htt

end TensorEngine.TransposeBounds
