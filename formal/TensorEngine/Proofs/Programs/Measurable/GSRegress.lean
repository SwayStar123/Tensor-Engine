/- Regression form of one Gram–Schmidt step (the algebra behind P76 (2.9)–(2.10), note N1; gap G5a).

   For inputs x_t with classes c, L = Cholesky coefficients of ⟨x_a, x_b⟩_n (`gsL`) and e_s the Gram–Schmidt
   directions: x_t = Σ_{s ≤ t} L_ts e_s (`eq_sum_gsDir`). A triangular system in any Cholesky factor vanishes on its
   nonzero pivots (`cholRec_tri_zero`; a zero pivot zeroes its column, `cholRec_of_pivot_zero`), so one with the
   Gram–Schmidt norms on its diagonal vanishes on the nondegenerate directions (`tri_zero`). If Σ_j c_j x_j is the
   projection of x_k on the earlier same-class inputs, then Σ_{s<k} L_ks y_s = Σ_j c_j Σ_{s ≤ j} L_js y_s for every
   transport y of the directions (`sum_gsL_transport`) and x_k − Σ_j c_j x_j is the Gram–Schmidt residual
   (`resid_eq_gsRes`). A combination of earlier inputs of one class with prescribed inner products against them is a
   fixed combination of their directions (`sum_eq_sum_gsDir`). -/
import TensorEngine.Proofs.Programs.GS

open Finset

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section Chol

variable {N : ℕ} {c : ℕ → Fin N} {Γ : ℕ → ℕ → ℝ}

/-- A zero pivot zeroes its column. -/
lemma cholRec_of_pivot_zero {s : ℕ} (h0 : cholRec c Γ s s = 0) (a : ℕ) : cholRec c Γ a s = 0 := by
  rcases lt_trichotomy s a with h | rfl | h
  · by_cases hm : c s = c a
    · rw [cholRec_lt_same c Γ h hm, h0, div_zero]
    · exact cholRec_lt_ne c Γ h hm
  · exact h0
  · exact cholRec_gt c Γ h

/-- A lower-triangular system in a Cholesky factor vanishes on its nonzero pivots. -/
lemma cholRec_tri_zero {k : ℕ} {w : Fin N} {γ : ℕ → ℝ}
    (h : ∀ t < k, c t = w → cholRec c Γ t t ≠ 0 → ∑ u ∈ range (t + 1), cholRec c Γ t u * γ u = 0) :
    ∀ u < k, c u = w → cholRec c Γ u u ≠ 0 → γ u = 0 := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  intro hu hw hn
  have h0 : ∑ u' ∈ range u, cholRec c Γ u u' * γ u' = 0 := sum_eq_zero fun u' hu' => by
    have hlt := mem_range.1 hu'
    by_cases hm : c u' = c u
    · by_cases hn' : cholRec c Γ u' u' = 0
      · rw [cholRec_of_pivot_zero hn', zero_mul]
      · rw [ih u' hlt (hlt.trans hu) (hm.trans hw) hn', mul_zero]
    · rw [cholRec_eq_zero_of_ne c Γ hm, zero_mul]
  have := h u hu hw hn
  rw [sum_range_succ, h0, zero_add] at this
  exact (mul_eq_zero.1 this).resolve_left hn

end Chol

variable {N n : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ)

/-- The Cholesky coefficients of the input Gram matrix ⟨x_a, x_b⟩_n. -/
abbrev gsL (t s : ℕ) : ℝ := cholRec c (fun a b => ip (x a) (x b)) t s

lemma ip_sum_right {ι : Type*} (S : Finset ι) (a : Fin n → ℝ) (f : ι → Fin n → ℝ) :
    ip a (∑ s ∈ S, f s) = ∑ s ∈ S, ip a (f s) := by
  rw [ip_comm, ip_sum_left]
  exact sum_congr rfl fun s _ => ip_comm _ _

lemma gsL_of_ne {t s : ℕ} (h : c s ≠ c t) : gsL c x t s = 0 := cholRec_eq_zero_of_ne c _ h

lemma gsL_gt {t s : ℕ} (h : t < s) : gsL c x t s = 0 := cholRec_gt c _ h

lemma gsL_diag (t : ℕ) : gsL c x t t = gsNrm c x t := (gs_chol c x t).2.symm

lemma gsL_of_lt {t s : ℕ} (h : s < t) : gsL c x t s = gsCoef c x t s := ((gs_chol c x t).1 s h).symm

lemma gsL_of_nrm_zero {s : ℕ} (h : gsNrm c x s = 0) (t : ℕ) : gsL c x t s = 0 :=
  cholRec_of_pivot_zero ((gsL_diag c x s).trans h) t

/-- Row j of L reads x_0, ..., x_j only. -/
lemma gsL_congr {x' : ℕ → Fin n → ℝ} {j : ℕ} (hx : ∀ a ≤ j, x a = x' a) (s : ℕ) : gsL c x j s = gsL c x' j s := by
  rcases lt_trichotomy s j with h | rfl | h
  · rw [gsL_of_lt c x h, gsL_of_lt c x' h, (gs_congr c x j hx).2.2.2 s]
  · rw [gsL_diag, gsL_diag, (gs_congr c x s hx).2.2.1]
  · rw [gsL_gt c x h, gsL_gt c x' h]

/-- x_t = Σ_{s ≤ t} L_ts e_s. -/
lemma eq_sum_gsDir (t : ℕ) : x t = ∑ s ∈ range (t + 1), gsL c x t s • gsDir c x s := by
  have h : ∑ s ∈ range t, gsL c x t s • gsDir c x s = ∑ s ∈ range t, gsCoef c x t s • gsDir c x s :=
    sum_congr rfl fun s hs => by rw [gsL_of_lt c x (mem_range.1 hs)]
  rw [sum_range_succ, gsL_diag, ← gsRes_eq, gsRes, h, add_sub_cancel]

/-- ⟨Σ_{s<m} β_s e_s, e_t⟩_n = β_t (0 if t ≥ m) for a nondegenerate t and β supported on t's class. -/
lemma ip_sum_gsDir {m t : ℕ} {β : ℕ → ℝ} (hβ : ∀ s < m, β s ≠ 0 → c s = c t) (ht : gsNrm c x t ≠ 0) :
    ip (∑ s ∈ range m, β s • gsDir c x s) (gsDir c x t) = if t < m then β t else 0 := by
  have hterm : ∀ s ∈ range m, s ≠ t → ip (β s • gsDir c x s) (gsDir c x t) = 0 := fun s hs hne => by
    rw [ip_smul_left]
    by_cases hb : β s = 0
    · rw [hb, zero_mul]
    have hc := hβ s (mem_range.1 hs) hb
    rcases lt_or_gt_of_ne hne with h | h
    · rw [ip_comm, (gs_orth c x t s h hc).2, mul_zero]
    · rw [(gs_orth c x s t h hc.symm).2, mul_zero]
  rw [ip_sum_left]
  split_ifs with htm
  · rw [sum_eq_single_of_mem t (mem_range.2 htm) hterm, ip_smul_left, ip_dir_self, ite_eq_right ht, mul_one]
  · exact sum_eq_zero fun s hs => hterm s hs fun h => htm (h ▸ mem_range.1 hs)

/-- ⟨x_j, e_t⟩_n = L_jt for t nondegenerate and of j's class. -/
lemma ip_eq_gsL {j t : ℕ} (hc : c t = c j) (ht : gsNrm c x t ≠ 0) : ip (x j) (gsDir c x t) = gsL c x j t := by
  rw [eq_sum_gsDir c x j, ip_sum_gsDir c x (fun s _ hs => ?_) ht]
  · split_ifs with h
    · rfl
    · exact (gsL_gt c x (by omega)).symm
  · by_contra hne
    exact hs (gsL_of_ne c x (fun h => hne (h.trans hc.symm)))

/-- A lower-triangular system with diagonal the Gram–Schmidt norms vanishes on the nondegenerate directions. -/
lemma tri_zero {k : ℕ} {w : Fin N} {γ : ℕ → ℝ}
    (h : ∀ t < k, c t = w → ∑ u ∈ range (t + 1), gsL c x t u * γ u = 0) :
    ∀ u < k, c u = w → gsNrm c x u ≠ 0 → γ u = 0 :=
  fun u hu hw hn => cholRec_tri_zero (fun t ht htw _ => h t ht htw) u hu hw ((gsL_diag c x u).trans_ne hn)

variable {k : ℕ} {cf : ℕ → ℝ}

/-- If x_k − Σ_j c_j x_j is orthogonal to the earlier same-class inputs, it is orthogonal to their directions. -/
lemma ip_resid_gsDir
    (horth : ∀ s < k, c s = c k → ip (x k - ∑ j ∈ range k, cf j • x j) (x s) = 0) {t : ℕ} (ht : t < k)
    (hc : c t = c k) : ip (x k - ∑ j ∈ range k, cf j • x j) (gsDir c x t) = 0 := by
  by_cases hn : gsNrm c x t = 0
  · rw [gsDir_of_nrm_zero c x hn, ip_zero_right]
  refine tri_zero c x (w := c k) (γ := fun u => ip (x k - ∑ j ∈ range k, cf j • x j) (gsDir c x u))
    (fun s hs hsc => ?_) t ht hc hn
  rw [← horth s hs hsc, eq_sum_gsDir c x s, ip_sum_right]
  exact sum_congr rfl fun u _ => by rw [ip_smul_right, mul_comm]

/-- Under the projection hypothesis, L_ks = Σ_j c_j L_js for every s < k. -/
lemma gsL_eq_sum (hcf : ∀ j < k, cf j ≠ 0 → c j = c k)
    (horth : ∀ s < k, c s = c k → ip (x k - ∑ j ∈ range k, cf j • x j) (x s) = 0) {s : ℕ} (hs : s < k) :
    gsL c x k s = ∑ j ∈ range k, cf j * gsL c x j s := by
  by_cases hm : c s = c k
  · by_cases hn : gsNrm c x s = 0
    · rw [gsL_of_nrm_zero c x hn]
      exact (sum_eq_zero fun j _ => by rw [gsL_of_nrm_zero c x hn, mul_zero]).symm
    have h := ip_resid_gsDir c x horth hs hm
    rw [ip_sub_left, ip_sum_left, ip_eq_gsL c x hm hn, sub_eq_zero] at h
    rw [h]
    refine sum_congr rfl fun j hj => ?_
    rw [ip_smul_left]
    by_cases hj0 : cf j = 0
    · rw [hj0, zero_mul, zero_mul]
    · rw [ip_eq_gsL c x (hm.trans (hcf j (mem_range.1 hj) hj0).symm) hn]
  · rw [gsL_of_ne c x hm]
    refine (sum_eq_zero fun j hj => ?_).symm
    by_cases hj0 : cf j = 0
    · rw [hj0, zero_mul]
    · rw [gsL_of_ne c x (fun h => hm (h.trans (hcf j (mem_range.1 hj) hj0))), mul_zero]

/-- Σ_{s<k} L_ks y_s = Σ_j c_j Σ_{s ≤ j} L_js y_s for any transport y of the directions. -/
lemma sum_gsL_transport {E : Type*} [AddCommGroup E] [Module ℝ E] (y : ℕ → E)
    (hcf : ∀ j < k, cf j ≠ 0 → c j = c k)
    (horth : ∀ s < k, c s = c k → ip (x k - ∑ j ∈ range k, cf j • x j) (x s) = 0) :
    ∑ s ∈ range k, gsL c x k s • y s = ∑ j ∈ range k, cf j • ∑ s ∈ range (j + 1), gsL c x j s • y s := by
  have hext : ∀ j ∈ range k, ∑ s ∈ range (j + 1), gsL c x j s • y s = ∑ s ∈ range k, gsL c x j s • y s :=
    fun j hj => sum_subset (range_subset_range.2 (mem_range.1 hj)) fun s _ hs => by
      rw [gsL_gt c x (by simpa using hs), zero_smul]
  have hR : ∑ j ∈ range k, cf j • ∑ s ∈ range (j + 1), gsL c x j s • y s =
      ∑ j ∈ range k, cf j • ∑ s ∈ range k, gsL c x j s • y s := sum_congr rfl fun j hj => by rw [hext j hj]
  rw [hR]
  simp_rw [smul_sum, smul_smul]
  rw [sum_comm]
  exact sum_congr rfl fun s hs => by rw [gsL_eq_sum c x hcf horth (mem_range.1 hs), sum_smul]

/-- Under the projection hypothesis, x_k − Σ_j c_j x_j is the Gram–Schmidt residual of x_k. -/
lemma resid_eq_gsRes (hcf : ∀ j < k, cf j ≠ 0 → c j = c k)
    (horth : ∀ s < k, c s = c k → ip (x k - ∑ j ∈ range k, cf j • x j) (x s) = 0) :
    x k - ∑ j ∈ range k, cf j • x j = gsRes c x k := by
  have h := sum_gsL_transport c x (gsDir c x) hcf horth
  have hx : ∑ j ∈ range k, cf j • ∑ s ∈ range (j + 1), gsL c x j s • gsDir c x s = ∑ j ∈ range k, cf j • x j :=
    sum_congr rfl fun j _ => by rw [← eq_sum_gsDir c x j]
  rw [hx] at h
  rw [← h, gsRes]
  exact congrArg _ (sum_congr rfl fun s hs => by rw [gsL_of_lt c x (mem_range.1 hs)])

/-- Σ_{t<k} d_t x_t (d supported on class w) with ⟨Σ d x, x_t⟩_n = Σ_{u ≤ t} L_tu ρ_u for every earlier x_t of
    class w equals Σ_{u<k, class w} ρ_u e_u. -/
lemma sum_eq_sum_gsDir {w : Fin N} {d ρ : ℕ → ℝ} (hd : ∀ t < k, d t ≠ 0 → c t = w)
    (hip : ∀ t < k, c t = w → ip (∑ t' ∈ range k, d t' • x t') (x t) = ∑ u ∈ range (t + 1), gsL c x t u * ρ u) :
    ∑ t ∈ range k, d t • x t = ∑ u ∈ range k, (if c u = w then ρ u else 0) • gsDir c x u := by
  set β : ℕ → ℝ := fun u => ∑ t ∈ range k, d t * gsL c x t u
  have hz : ∑ t ∈ range k, d t • x t = ∑ u ∈ range k, β u • gsDir c x u := by
    simp only [β, sum_smul]
    rw [sum_comm]
    refine sum_congr rfl fun t ht => ?_
    rw [eq_sum_gsDir c x t, smul_sum]
    refine (sum_subset (range_subset_range.2 (mem_range.1 ht)) fun s _ hs => ?_).trans
      (sum_congr rfl fun s _ => by rw [smul_smul])
    rw [gsL_gt c x (by simpa using hs), zero_smul, smul_zero]
  have hβw : ∀ u < k, β u ≠ 0 → c u = w := fun u _ hu => by
    obtain ⟨t, ht, hne⟩ := exists_ne_zero_of_sum_ne_zero hu
    have hdt : d t ≠ 0 := left_ne_zero_of_mul hne
    by_contra hcu
    exact right_ne_zero_of_mul hne (gsL_of_ne c x fun h => hcu (h.trans (hd t (mem_range.1 ht) hdt)))
  have hzero : ∀ u < k, c u = w → gsNrm c x u ≠ 0 → β u - ρ u = 0 :=
    tri_zero c x (w := w) (γ := fun u => β u - ρ u) fun t ht htw => by
      have hL : ip (∑ t' ∈ range k, d t' • x t') (x t) = ∑ u ∈ range (t + 1), gsL c x t u * β u := by
        rw [hz, eq_sum_gsDir c x t, ip_sum_right]
        refine sum_congr rfl fun u hu => ?_
        rw [ip_smul_right]
        by_cases hn : gsNrm c x u = 0
        · rw [gsL_of_nrm_zero c x hn, zero_mul, zero_mul]
        by_cases hcu : c u = c t
        · rw [ip_sum_gsDir c x (fun s hs hb => (hβw s hs hb).trans (htw.symm.trans hcu.symm)) hn,
            ite_eq_left (by
              have := mem_range.1 hu
              omega)]
        · rw [gsL_of_ne c x hcu, zero_mul, zero_mul]
      simp_rw [mul_sub, sum_sub_distrib]
      rw [← hL, hip t ht htw, sub_self]
  rw [hz]
  refine sum_congr rfl fun u hu => ?_
  by_cases hcu : c u = w
  · by_cases hn : gsNrm c x u = 0
    · rw [gsDir_of_nrm_zero c x hn, smul_zero, smul_zero]
    · rw [ite_eq_left hcu, sub_eq_zero.1 (hzero u (mem_range.1 hu) hcu hn)]
  · rw [ite_eq_right hcu, zero_smul]
    by_cases hb : β u = 0
    · rw [hb, zero_smul]
    · exact absurd (hβw u (mem_range.1 hu) hb) hcu

end TensorEngine.Programs.Measurable
