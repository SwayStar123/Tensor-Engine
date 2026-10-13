/- General NETSOR⊤, the deterministic part: the executed program is `Fprog` of its answers
   (`gvarsT_eq_Fprog`). The revealed column of use s is W q_s = Π_opp W q_s + Σ_t q_t ⟨q_t, W q_s⟩ and
   ⟨q_t, W q_s⟩ = ⟨Wᵀ q_t, q_s⟩ = ⟨a_t, q_s⟩ (the earlier opposite use t revealed Wᵀ q_t, whose other parts are
   orthogonal to q_s); the new G-var is W x̃^k/√n = Σ_s L_ks W q_s (Gram-Schmidt of the input). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-! ### Classes -/

lemma cls_eq_iff {s t : ℕ} : cls mat tr s = cls mat tr t ↔ mat s = mat t ∧ tr s = tr t := by
  constructor
  · intro h
    have h1 := congrArg Fin.val h
    simp only [cls] at h1
    have hs := (mat s).isLt
    have ht := (mat t).isLt
    cases hts : tr s <;> cases htt : tr t <;> simp only [hts, htt, Bool.false_eq_true, if_false, if_true,
      add_zero] at h1 <;> first | exact ⟨Fin.ext (by omega), rfl⟩ | omega
  · rintro ⟨h1, h2⟩
    simp only [cls, h1, h2]

lemma cls_eq_opp_iff {s t : ℕ} : cls mat tr t = oppClass mat tr s ↔ mat t = mat s ∧ tr t ≠ tr s := by
  have hs := (mat s).isLt
  have ht := (mat t).isLt
  constructor
  · intro h
    have h1 := congrArg Fin.val h
    simp only [cls, oppClass] at h1
    cases hts : tr s <;> cases htt : tr t <;> simp only [hts, htt, Bool.false_eq_true, if_false, if_true,
      add_zero, fClass, bClass] at h1 <;> first | omega | exact ⟨Fin.ext (by omega), by simp⟩
  · rintro ⟨h1, h2⟩
    apply Fin.ext
    simp only [cls, oppClass, h1]
    cases hts : tr s <;> cases htt : tr t <;> simp_all [fClass, bClass]

lemma opp_of_opp {s t : ℕ} (h : cls mat tr t = oppClass mat tr s) : cls mat tr s = oppClass mat tr t := by
  rw [cls_eq_opp_iff] at h ⊢
  exact ⟨h.1.symm, Ne.symm h.2⟩

lemma cls_eq_of_opp {s t u : ℕ} (h1 : cls mat tr t = oppClass mat tr s) (h2 : cls mat tr u = oppClass mat tr t) :
    cls mat tr u = cls mat tr s := by
  rw [cls_eq_opp_iff] at h1 h2
  rw [cls_eq_iff]
  refine ⟨h2.1.trans h1.1, ?_⟩
  cases hs : tr s <;> cases ht : tr t <;> cases hu : tr u <;> simp_all

/-! ### Dot products and directions -/

lemma dot_comm (u v : Fin n → ℝ) : dot u v = dot v u := by simp only [dot, mul_comm]

lemma dot_sub_right (u v w : Fin n → ℝ) : dot u (v - w) = dot u v - dot u w := by
  simp only [dot, Pi.sub_apply, mul_sub, sum_sub_distrib]

lemma dot_add_left (u v w : Fin n → ℝ) : dot (u + v) w = dot u w + dot v w := by
  simp only [dot, Pi.add_apply, add_mul, sum_add_distrib]

lemma dot_smul_left (r : ℝ) (u v : Fin n → ℝ) : dot (r • u) v = r * dot u v := by
  simp only [dot, Pi.smul_apply, smul_eq_mul, mul_assoc, ← mul_sum]

lemma dot_sum_left {ι : Type*} (S : Finset ι) (f : ι → Fin n → ℝ) (v : Fin n → ℝ) :
    dot (∑ s ∈ S, f s) v = ∑ s ∈ S, dot (f s) v := by
  simp only [dot, Finset.sum_apply, sum_mul]
  rw [sum_comm]

lemma dot_qd {k : ℕ} (G : Fin n → Fin k → ℝ) (s t : ℕ) :
    dot (qd (cls mat tr) σ φ G s) (qd (cls mat tr) σ φ G t)
      = ip (gsDir (cls mat tr) (xin σ φ G) s) (gsDir (cls mat tr) (xin σ φ G) t) := by
  unfold dot qd
  exact sum_smul_mul_smul _ _

/-- Directions of one class are orthogonal. -/
lemma dot_qd_orth {k : ℕ} (G : Fin n → Fin k → ℝ) {s t : ℕ} (hts : t < s) (hc : cls mat tr t = cls mat tr s) :
    dot (qd (cls mat tr) σ φ G t) (qd (cls mat tr) σ φ G s) = 0 := by
  rw [dot_qd, ip_comm]
  exact (gs_orth (cls mat tr) (xin σ φ G) s t hts hc).2

/-! ### The revealed columns -/

/-- The column revealed by use s of the executed program: W q_s, or Wᵀ q_s for a transposed use. -/
def realCol {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) (s : ℕ) : Fin n → ℝ :=
  if tr s then fun j => ∑ i, W (mat s, i, j) * qd (cls mat tr) σ φ G s i
  else fun i => ∑ j, W (mat s, i, j) * qd (cls mat tr) σ φ G s j

/-- ⟨q_t, W q_s⟩ = ⟨Wᵀ q_t, q_s⟩ for uses of the same matrix in opposite orientations. -/
lemma dot_realCol_adj {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) {s t : ℕ}
    (h : cls mat tr t = oppClass mat tr s) :
    dot (qd (cls mat tr) σ φ G t) (realCol mat tr σ φ G W s)
      = dot (realCol mat tr σ φ G W t) (qd (cls mat tr) σ φ G s) := by
  rw [cls_eq_opp_iff] at h
  obtain ⟨hm, htr⟩ := h
  unfold realCol dot
  cases hs : tr s <;> cases ht : tr t
  · exact absurd (ht.trans hs.symm) htr
  · simp only [hs, ht, Bool.false_eq_true, if_false, if_true, hm]
    simp_rw [mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  · simp only [hs, ht, Bool.false_eq_true, if_false, if_true, hm]
    simp_rw [mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  · exact absurd (ht.trans hs.symm) htr

/-- The revealed column decomposes as the answer plus its components along the earlier opposite directions. -/
lemma realCol_eq_projOut_add {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) (s : ℕ) :
    realCol mat tr σ φ G W s = projOut mat tr σ φ G (oppClass mat tr s) s (realCol mat tr σ φ G W s)
      + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
          dot (qd (cls mat tr) σ φ G t) (realCol mat tr σ φ G W s) • qd (cls mat tr) σ φ G t else 0 := by
  rw [projOut, sub_add_cancel]

/-- If the answers are the executed program's (a_s = Π_opp W q_s for s ≤ k), the columns computed from the
    answers (`gam`) are the revealed columns W q_s. -/
theorem gam_eq_realCol {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) (a : ℕ → Fin n → ℝ)
    (ha : ∀ s ≤ k, a s = projOut mat tr σ φ G (oppClass mat tr s) s (realCol mat tr σ φ G W s)) :
    ∀ s ≤ k, gam mat tr σ φ G a s = realCol mat tr σ φ G W s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs
  rw [realCol_eq_projOut_add mat tr σ φ G W s, ← ha s hs, gam]
  congr 1
  refine sum_congr rfl fun t _ => ?_
  by_cases hc : cls mat tr t = oppClass mat tr s
  · rw [if_pos hc, if_pos hc, dot_realCol_adj mat tr σ φ G W hc, ← ih t t.isLt (t.isLt.le.trans hs), gam,
      dot_add_left, dot_sum_left]
    have h0 : ∑ u : Fin t, dot (if cls mat tr u = oppClass mat tr t then
        dot (a u) (qd (cls mat tr) σ φ G t) • qd (cls mat tr) σ φ G u else 0) (qd (cls mat tr) σ φ G s) = 0 := by
      refine sum_eq_zero fun u _ => ?_
      by_cases hu : cls mat tr u = oppClass mat tr t
      · rw [if_pos hu, dot_smul_left, dot_qd_orth mat tr σ φ G (u.isLt.trans t.isLt)
          (cls_eq_of_opp mat tr hc hu), mul_zero]
      · rw [if_neg hu]
        simp [dot]
    rw [h0, add_zero]
  · rw [if_neg hc, if_neg hc]

/-! ### The new G-var -/

/-- Gram-Schmidt of the input: x̃^k / √n = Σ_{s ≤ k} L_ks q_s. -/
lemma xin_eq_sum_qd {k : ℕ} (G : Fin n → Fin k → ℝ) :
    (Real.sqrt n)⁻¹ • xin σ φ G k
      = ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s • qd (cls mat tr) σ φ G s := by
  set x := xin σ φ G
  have hch := gs_chol (cls mat tr) x k
  rw [← empGram_eq_ip] at hch
  have hdec : x k = gsRes (cls mat tr) x k + ∑ s ∈ range k, gsCoef (cls mat tr) x k s • gsDir (cls mat tr) x s := by
    rw [gsRes, sub_add_cancel]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.coe_castSucc, Fin.val_last]
  rw [← hch.2, hdec, gsRes_eq, smul_add, add_comm, sum_range, Finset.smul_sum]
  congr 1
  · refine sum_congr rfl fun s _ => ?_
    by_cases hm : cls mat tr s = cls mat tr k
    · rw [← hch.1 s s.isLt, qd, smul_comm]
    · rw [gsCoef_of_ne (cls mat tr) x hm, cholRec_lt_ne (cls mat tr) _ s.isLt hm, zero_smul, zero_smul, smul_zero]
  · rw [qd, smul_comm]

/-- The executed op on instruction k, as a function of the stage-k G-vars. -/
lemma linearOp_eq {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) (i : Fin n) :
    (if tr k then Ops.linearT (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (G j))
      else Ops.linear (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (G j))) i
      = ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s * realCol mat tr σ φ G W s i := by
  have hx : ∀ j, σ k * φ k (G j) = xin σ φ G k j := fun j => (inp_self σ φ k (G j)).symm
  have hdec := fun j => congrFun (xin_eq_sum_qd mat tr σ φ G) j
  simp only [Pi.smul_apply, smul_eq_mul, Finset.sum_apply] at hdec
  -- terms of other classes vanish; same class: same matrix and orientation as k
  have hcls : ∀ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s ≠ 0 →
      mat s = mat k ∧ tr s = tr k := by
    intro s hs
    by_contra hne
    apply hs
    rcases lt_or_eq_of_le (Nat.lt_succ_iff.1 s.isLt) with h | h
    · exact cholRec_lt_ne (cls mat tr) _ h (fun hc => hne ((cls_eq_iff mat tr).1 hc))
    · exact absurd ⟨congrArg mat h, congrArg tr h⟩ hne
  cases htk : tr k
  · simp only [Bool.false_eq_true, if_false, Ops.linear_apply, blk]
    calc (∑ j, W (mat k, i, j) * φ k (G j)) * (σ k / Real.sqrt n)
        = ∑ j, W (mat k, i, j) * ((Real.sqrt n)⁻¹ * xin σ φ G k j) := by
          rw [sum_mul]
          exact sum_congr rfl fun j _ => by rw [← hx j, div_eq_mul_inv]; ring
      _ = ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s * realCol mat tr σ φ G W s i := by
          simp_rw [hdec, mul_sum]
          rw [sum_comm]
          refine sum_congr rfl fun s _ => ?_
          by_cases h0 : cholRec (cls mat tr) (empGram σ φ G) k s = 0
          · simp [h0]
          · obtain ⟨hm, ht⟩ := hcls s h0
            simp only [realCol, ht, htk, Bool.false_eq_true, if_false, hm, mul_sum]
            exact sum_congr rfl fun j _ => by ring
  · simp only [if_true, Ops.linearT_apply, blk]
    calc (∑ j, φ k (G j) * W (mat k, j, i)) * (σ k / Real.sqrt n)
        = ∑ j, ((Real.sqrt n)⁻¹ * xin σ φ G k j) * W (mat k, j, i) := by
          rw [sum_mul]
          exact sum_congr rfl fun j _ => by rw [← hx j, div_eq_mul_inv]; ring
      _ = ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s * realCol mat tr σ φ G W s i := by
          simp_rw [hdec, sum_mul]
          rw [sum_comm]
          refine sum_congr rfl fun s _ => ?_
          by_cases h0 : cholRec (cls mat tr) (empGram σ φ G) k s = 0
          · simp [h0]
          · obtain ⟨hm, ht⟩ := hcls s h0
            simp only [realCol, ht, htk, if_true, hm, mul_sum]
            exact sum_congr rfl fun j _ => by ring

end TensorEngine.Programs
