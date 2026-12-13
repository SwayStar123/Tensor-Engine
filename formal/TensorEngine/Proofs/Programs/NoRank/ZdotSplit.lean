/- The new G-var split into a pivot-free part and the Ż part, exact at every width n with zero pivots included:
     g^k = Σ_{s ≤ k} L_ks a_s + Σ_{t < k, cls t = opp k} ⟨a_t, x̃^k⟩_n q_t
   (`newCoord_eq_zdot`, q_t the ⟨·,·⟩_n-unit direction `gsDir`), for any answers a_t orthogonal to the earlier
   directions of k's class; the executed answers are (`dot_ansR_qd`). Proof: gam_s = a_s + Σ_t ⟨a_t, q_s⟩ q_t,
   swap the sums, and Σ_{s > t} L_ks q_s = x̃^k − Σ_{s < t} L_ks q_s (Gram-Schmidt reconstruction). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.LawG

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap) {n : ℕ}

/-- Π_c^(m) v is orthogonal to the directions of class c among the first m instructions. -/
lemma dot_projOut_qd {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) {m s : ℕ} (hs : s < m)
    (hc : cls mat tr s = c) (v : Fin n → ℝ) : dotProduct (projOut mat tr X G c m v) (qd (cls mat tr) X G s) = 0 := by
  set q := qd (cls mat tr) X G
  have hterm : ∀ t ∈ range m, dotProduct (if cls mat tr t = c then dotProduct (q t) v • q t else 0) (q s)
      = if t = s then dotProduct (q s) v * dotProduct (q s) (q s) else 0 := by
    intro t _
    by_cases hts : t = s
    · subst hts
      simp [hc, smul_dotProduct, smul_eq_mul]
    · rw [ite_eq_right hts]
      by_cases ht : cls mat tr t = c
      · rw [ite_eq_left ht, smul_dotProduct, smul_eq_mul]
        rcases lt_or_gt_of_ne hts with h | h
        · rw [show dotProduct (q t) (q s) = 0 from dot_qd_orth mat tr X G h (ht.trans hc.symm), mul_zero]
        · rw [show dotProduct (q t) (q s) = 0 from dotProduct_comm (q t) (q s) ▸ dot_qd_orth mat tr X G h (hc.trans ht.symm),
            mul_zero]
      · rw [ite_eq_right ht]
        simp [dotProduct]
  rw [projOut, sub_dotProduct, sum_dotProduct,
    Fin.sum_univ_eq_sum_range (fun t => dotProduct (if cls mat tr t = c then dotProduct (q t) v • q t else 0) (q s)),
    sum_congr rfl hterm, sum_ite_eq' (range m) s, ite_eq_left (mem_range.2 hs), dot_qd, ip_dir_self]
  by_cases h0 : gsNrm (cls mat tr) (xin X G) s = 0
  · have hq : q s = 0 := by
      simp only [q, qd, gsDir_of_nrm_zero (cls mat tr) (xin X G) h0, smul_zero]
    simp [hq, dotProduct]
  · rw [ite_eq_right h0, mul_one, dotProduct_comm, sub_self]

/-- **The Ż split.** For answers whose opposite-class entries are orthogonal to the earlier directions of k's class,
    the new G-var is the pivot-free sum Σ_s L_ks a_s plus the Ż terms ⟨a_t, x̃^k⟩_n q_t. -/
theorem newCoord_eq_zdot {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ)
    (horth : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ s < t, cls mat tr s = cls mat tr k →
      dotProduct (a t) (qd (cls mat tr) X G s) = 0) :
    newCoord mat tr X G a = ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram X G) k s • a s
      + ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (a t) (xin X G k) • gsDir (cls mat tr) (xin X G) t else 0 := by
  set L := cholRec (cls mat tr) (empGram X G) k
  set q := qd (cls mat tr) X G
  -- each row of the double sum, re-indexed over t < k
  have hrow : ∀ s : Fin (k + 1), L s • ∑ t : Fin s, (if cls mat tr t = oppClass mat tr s then
        dotProduct (a t) (q s) • q t else 0)
      = ∑ t ∈ range k, if (t < s ∧ cls mat tr t = oppClass mat tr k) then (L s * dotProduct (a t) (q s)) • q t
          else 0 := by
    intro s
    by_cases hL : L s = 0
    · simp [hL]
    have hopp : oppClass mat tr s = oppClass mat tr k := by
      rcases Nat.lt_succ_iff_lt_or_eq.1 s.isLt with h | h
      · by_contra hne
        exact hL (cholRec_lt_ne (cls mat tr) _ h fun hc => hne (oppClass_eq_of_cls mat tr hc))
      · rw [h]
    have hk : (range k).filter (· < (s : ℕ)) = range s := by
      ext t
      simp only [mem_filter, mem_range]
      have := s.isLt
      omega
    rw [Finset.smul_sum, Fin.sum_univ_eq_sum_range (fun t => L s • if cls mat tr t = oppClass mat tr s then
      dotProduct (a t) (q s) • q t else 0), ← hk, sum_filter]
    refine sum_congr rfl fun t _ => ?_
    by_cases ht : t < s <;> by_cases hc : cls mat tr t = oppClass mat tr k <;> simp [ht, hc, hopp, smul_smul]
  -- the coefficient of q_t is ⟨a_t, x̃^k⟩ / √n
  have hcol : ∀ t < k, cls mat tr t = oppClass mat tr k →
      ∑ s : Fin (k + 1), (if (t < s ∧ cls mat tr t = oppClass mat tr k) then (L s * dotProduct (a t) (q s)) • q t
        else 0) = ip (a t) (xin X G k) • gsDir (cls mat tr) (xin X G) t := by
    intro t htk hc
    have hlow : ∀ s : Fin (k + 1), (s : ℕ) ≤ t → L s * dotProduct (a t) (q s) = 0 := by
      intro s hs
      rcases hs.lt_or_eq with h | h
      · by_cases hcs : cls mat tr s = cls mat tr k
        · rw [horth t htk hc s h hcs, mul_zero]
        · rw [show L s = 0 from cholRec_lt_ne (cls mat tr) _ (h.trans htk) hcs, zero_mul]
      · have hne : cls mat tr s ≠ cls mat tr k := by
          rw [h]
          intro he
          exact ((cls_eq_opp_iff mat tr).1 hc).2 ((cls_eq_iff mat tr).1 he).2
        rw [show L s = 0 from cholRec_lt_ne (cls mat tr) _ (h ▸ htk) hne, zero_mul]
    have hsum : ∑ s : Fin (k + 1), (if (t < s ∧ cls mat tr t = oppClass mat tr k) then
          (L s * dotProduct (a t) (q s)) • q t else 0)
        = (∑ s : Fin (k + 1), L s * dotProduct (a t) (q s)) • q t := by
      rw [Finset.sum_smul]
      refine sum_congr rfl fun s _ => ?_
      by_cases hts : t < s
      · rw [ite_eq_left ⟨hts, hc⟩]
      · rw [ite_eq_right fun h => hts h.1, hlow s (not_lt.1 hts), zero_smul]
    have hrec : ∑ s : Fin (k + 1), L s * dotProduct (a t) (q s) = dotProduct (a t) ((Real.sqrt n)⁻¹ • xin X G k) := by
      rw [xin_eq_sum_qd mat tr X G, dotProduct_comm, sum_dotProduct]
      refine sum_congr rfl fun s _ => ?_
      rw [smul_dotProduct, smul_eq_mul, dotProduct_comm]
    have hn : (Real.sqrt n)⁻¹ * (Real.sqrt n)⁻¹ = (n : ℝ)⁻¹ := by
      rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg n)]
    rw [hsum, hrec, dotProduct_comm, smul_dotProduct, smul_eq_mul, show q t = (Real.sqrt n)⁻¹ • gsDir (cls mat tr) (xin X G) t from rfl,
      smul_smul, dotProduct_comm]
    congr 1
    rw [ip, dotProduct, div_eq_inv_mul, ← hn]
    ring
  rw [newCoord]
  simp only [gam, smul_add, sum_add_distrib]
  congr 1
  refine (sum_congr rfl fun s _ => hrow s).trans ?_
  rw [sum_comm]
  refine sum_congr rfl fun t ht => ?_
  by_cases hc : cls mat tr t = oppClass mat tr k
  · rw [ite_eq_left hc, hcol t (mem_range.1 ht) hc]
  · rw [ite_eq_right hc]
    exact sum_eq_zero fun s _ => ite_eq_right fun h => hc h.2

/-! ### The executed program -/

/-- An executed answer column is the same at every later stage. -/
lemma colOf_ansR_stage (W : Idx M n → ℝ) {s m m' : ℕ} (hs : s < m) (h : m ≤ m') :
    colOf (ansR mat tr X m' W) s = colOf (ansR mat tr X m W) s := by
  induction m', h using Nat.le_induction with
  | base => rfl
  | succ m' h ih =>
      have hA : ansR mat tr X (m' + 1) W = fun i => Fin.snoc (α := fun _ => ℝ) (ansR mat tr X m' W i)
          (ansStep mat tr X (Fprog mat tr X m' (ansR mat tr X m' W)) W i) := rfl
      rw [hA, colOf_snoc_lt _ _ (hs.trans_le h), ih]

/-- The G-var of use k is `newCoord` of the stage-k G-vars and the executed answers. -/
lemma gvarsT_last_eq_newCoord (W : Idx M n → ℝ) (k : ℕ) :
    (fun i => gvarsT mat tr X n (k + 1) W i (Fin.last k))
      = newCoord mat tr X (gvarsT mat tr X n k W) (colOf (ansR mat tr X (k + 1) W)) := by
  have hA : ansR mat tr X (k + 1) W = fun i => Fin.snoc (α := fun _ => ℝ) (ansR mat tr X k W i)
      (ansStep mat tr X (Fprog mat tr X k (ansR mat tr X k W)) W i) := rfl
  funext i
  rw [(gvarsT_eq_Fprog mat tr X W (k + 1)).1, hA, Fprog_snoc]
  beta_reduce
  rw [Fin.snoc_last, ← hA, ← (gvarsT_eq_Fprog mat tr X W k).1]

/-- The executed answers of the opposite-class uses t < k are orthogonal to the earlier directions of k's class. -/
lemma dot_ansR_qd (W : Idx M n → ℝ) {k t s : ℕ} (hc : cls mat tr t = oppClass mat tr k) (hts : t < k)
    (hst : s < t) (hs : cls mat tr s = cls mat tr k) :
    dotProduct (colOf (ansR mat tr X (k + 1) W) t) (qd (cls mat tr) X (gvarsT mat tr X n k W) s) = 0 := by
  have hq : qd (cls mat tr) X (gvarsT mat tr X n (k + 1) W) s = qd (cls mat tr) X (gvarsT mat tr X n k W) s :=
    qd_snoc (cls mat tr) X (gvarsT mat tr X n k W) _ (hst.trans hts).le
  rw [(gvarsT_eq_Fprog mat tr X W (k + 1)).2 t (hts.trans (Nat.lt_succ_self k)), ← hq]
  exact dot_projOut_qd mat tr X _ _ hst (hs.trans (opp_of_opp mat tr hc)) _

end TensorEngine.Programs.GenX
