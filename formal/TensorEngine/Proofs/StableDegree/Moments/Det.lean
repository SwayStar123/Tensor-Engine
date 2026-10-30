/- Deterministic bounds on the moments of the resampled program (`GenX.resGen`): the new G-var of instruction k is
   `newCoord` of the answers a_s = Π e^s, and `mom_newCoord_le` bounds its 2r-th moment by the moments of the answers
   and of the Gram-Schmidt directions of the OPPOSITE class only: no pivot appears. -/
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.StableDegree.Moments.Alg

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

/-! ### The deterministic bounds -/

section Det

variable {n : ℕ}

lemma sum_mul_self_eq (a : Fin n → ℝ) : ∑ i, a i * a i = n * ip a a := by
  unfold ip
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · field_simp

lemma ip_sq_le (a b : Fin n → ℝ) : ip a b ^ 2 ≤ ip a a * ip b b := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq univ a b
  unfold ip
  rw [div_pow, div_mul_div_comm, ← sq]
  refine div_le_div_of_nonneg_right ?_ (sq_nonneg _)
  simpa [sq] using h

lemma dot_sq_le {u : Fin n → ℝ} (hu : ∑ i, u i * u i ≤ 1) (a : Fin n → ℝ) : dot a u ^ 2 ≤ n * ip a a := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq univ a u
  have h1 : ∑ i, a i ^ 2 = n * ip a a := by
    rw [← sum_mul_self_eq]
    simp [sq]
  have h2 : ∑ i, u i ^ 2 ≤ 1 := by simpa [sq] using hu
  calc dot a u ^ 2 ≤ (∑ i, a i ^ 2) * ∑ i, u i ^ 2 := h
    _ ≤ (∑ i, a i ^ 2) * 1 := mul_le_mul_of_nonneg_left h2 (sum_nonneg fun _ _ => sq_nonneg _)
    _ = n * ip a a := by rw [mul_one, h1]

/-- (ip v v)^r ≤ mom (2r) v (Jensen). -/
lemma ip_pow_le_mom (v : Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) : ip v v ^ r ≤ mom (2 * r) v := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [ip, mom, show r ≠ 0 by omega]
  have h := pow_sum_div_card_le_sum_pow (s := (univ : Finset (Fin n))) (f := fun i => v i * v i)
    (fun i _ => mul_self_nonneg _) (r - 1)
  rw [show r - 1 + 1 = r by omega, card_univ, Fintype.card_fin] at h
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h' : (∑ i, v i * v i) ^ r ≤ (∑ i, (v i * v i) ^ r) * (n : ℝ) ^ (r - 1) := by
    rwa [div_le_iff₀ (pow_pos hn' _)] at h
  have e : ip v v ^ r = (∑ i, v i * v i) ^ r / (n : ℝ) ^ r := by rw [ip, div_pow]
  have e2 : mom (2 * r) v = (∑ i, (v i * v i) ^ r) / n := by
    unfold mom
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [pow_mul, sq_abs, sq]
  have e3 : (n : ℝ) ^ r = (n : ℝ) ^ (r - 1) * n := by rw [← pow_succ, show r - 1 + 1 = r by omega]
  rw [e, e2, div_le_div_iff₀ (pow_pos hn' r) hn', e3]
  calc (∑ i, v i * v i) ^ r * n ≤ (∑ i, (v i * v i) ^ r) * (n : ℝ) ^ (r - 1) * n :=
        mul_le_mul_of_nonneg_right h' hn'.le
    _ = _ := by ring

lemma mom_smul_le {u : Fin n → ℝ} (hu : ∑ i, u i * u i ≤ 1) (c : ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (c • u) ≤ c ^ (2 * r) / n := by
  have hui : ∀ i, |u i| ≤ 1 := fun i => by
    have : u i * u i ≤ 1 :=
      (single_le_sum (f := fun i => u i * u i) (fun _ _ => mul_self_nonneg _) (mem_univ i)).trans hu
    nlinarith [abs_nonneg (u i), sq_abs (u i)]
  have hmu : mom (2 * r) u ≤ 1 / n := by
    unfold mom
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    refine le_trans (sum_le_sum fun i _ => ?_) hu
    exact (pow_le_pow_of_le_one (abs_nonneg _) (hui i) (by omega : 2 ≤ 2 * r)).trans_eq (by rw [sq_abs, sq])
  rw [mom_smul, (even_two_mul r).pow_abs]
  calc c ^ (2 * r) * mom (2 * r) u ≤ c ^ (2 * r) * (1 / n) :=
        mul_le_mul_of_nonneg_left hmu ((even_two_mul r).pow_nonneg c)
    _ = c ^ (2 * r) / n := by ring

end Det

section Prog

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) {n : ℕ}

lemma sum_qd_sq_le {k : ℕ} (G : Fin n → Fin k → ℝ) (t : ℕ) :
    ∑ i, GenX.qd (cls mat tr) X G t i * GenX.qd (cls mat tr) X G t i ≤ 1 := by
  unfold GenX.qd
  rw [sum_smul_mul_smul, ip_dir_self]
  split_ifs <;> norm_num

lemma mom_qd {k : ℕ} (G : Fin n → Fin k → ℝ) (t r : ℕ) :
    mom (2 * r) (GenX.qd (cls mat tr) X G t)
      = ((n : ℝ)⁻¹) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) := by
  unfold GenX.qd
  rw [mom_smul, abs_of_nonneg (by positivity), pow_mul, inv_pow, Real.sq_sqrt (Nat.cast_nonneg n)]

/-- G0a: one revealed direction contributes at most (coefficient)^(2r) / n. -/
lemma mom_dot_qd_le {k : ℕ} (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) (t : ℕ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (dot (GenX.qd (cls mat tr) X G t) e • GenX.qd (cls mat tr) X G t)
      ≤ dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n :=
  mom_smul_le (sum_qd_sq_le mat tr X G t) _ hr

/-- G0b: the resampled answer of use k. -/
lemma mom_ansStepS_le {k : ℕ} (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (GenX.ansStepS mat tr X G e) ≤ ((k : ℝ) + 1) ^ (2 * r) *
      (mom (2 * r) e + ∑ t ∈ range k, dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n) := by
  have hd : ∀ t : ℕ, 0 ≤ dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n :=
    fun t => div_nonneg ((even_two_mul r).pow_nonneg _) (Nat.cast_nonneg n)
  unfold GenX.ansStepS
  split_ifs with h0
  · rw [mom_zero_of_ne (by omega)]
    exact mul_nonneg (by positivity) (add_nonneg (mom_nonneg _ _) (sum_nonneg fun t _ => hd t))
  · unfold GenX.projOut
    refine (mom_sub_sum_le e univ _ hr).trans ?_
    rw [card_univ, Fintype.card_fin, Finset.sum_range]
    refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => ?_)) (by positivity)
    split_ifs
    · exact mom_dot_qd_le mat tr X G e t hr
    · rw [mom_zero_of_ne (by omega)]
      exact hd t

end Prog

section Gram

variable {n : ℕ}

/-- A Gram-Schmidt coefficient is at most the norm of the vector: ⟨x, dir⟩² ≤ ⟨x, x⟩. -/
lemma ip_gsDir_sq_le {N : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ) (t s : ℕ) :
    ip (x t) (gsDir c x s) ^ 2 ≤ ip (x t) (x t) := by
  calc ip (x t) (gsDir c x s) ^ 2 ≤ ip (x t) (x t) * ip (gsDir c x s) (gsDir c x s) := ip_sq_le _ _
    _ ≤ ip (x t) (x t) * 1 := by
        refine mul_le_mul_of_nonneg_left ?_ (ip_self_nonneg _)
        rw [ip_dir_self]
        split_ifs <;> norm_num
    _ = _ := mul_one _

/-- Every Cholesky coefficient of row k is at most the norm of x k: L_ks² ≤ ⟨x k, x k⟩. -/
lemma cholRec_sq_le {N : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ) {k s : ℕ} (hs : s ≤ k) :
    cholRec c (fun a b => ip (x a) (x b)) k s ^ 2 ≤ ip (x k) (x k) := by
  rcases hs.lt_or_eq with hlt | rfl
  · by_cases hm : c s = c k
    · rw [← (gs_chol c x k).1 s hlt, gsCoef_of_lt c x hlt hm]
      exact ip_gsDir_sq_le c x k s
    · rw [cholRec_lt_ne c _ hlt hm]
      simpa using ip_self_nonneg (x k)
  · have key := cholRec_diag c (fun a b => ip (x a) (x b)) s
    beta_reduce at key
    rw [key]
    have hsum : 0 ≤ ∑ t : Fin s, if c t = c s then cholRec c (fun a b => ip (x a) (x b)) s t ^ 2 else 0 :=
      sum_nonneg fun t _ => by split_ifs <;> positivity
    by_cases hy : 0 ≤ ip (x s) (x s) - ∑ t : Fin s, if c t = c s then cholRec c (fun a b => ip (x a) (x b)) s t ^ 2 else 0
    · rw [Real.sq_sqrt hy]
      linarith
    · rw [Real.sqrt_eq_zero_of_nonpos (not_le.1 hy).le]
      simpa using ip_self_nonneg (x s)

/-- The 2r-th moment of a Gram-Schmidt direction in terms of the inverse pivot and the earlier directions. -/
lemma mom_gsDir_le {N : ℕ} (cl : ℕ → Fin N) (x : ℕ → Fin n → ℝ) (t : ℕ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (gsDir cl x t) ≤ ((gsNrm cl x t)⁻¹) ^ (2 * r) * (((t : ℝ) + 1) ^ (2 * r) *
      (mom (2 * r) (x t) + ∑ s ∈ range t,
        if cl s = cl t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir cl x s) else 0)) := by
  have hc : ∀ s ∈ range t, mom (2 * r) (gsCoef cl x t s • gsDir cl x s)
      ≤ if cl s = cl t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir cl x s) else 0 := by
    intro s hs
    rw [mom_smul]
    by_cases hm : cl s = cl t
    · rw [ite_eq_left hm, gsCoef_of_lt cl x (mem_range.1 hs) hm, pow_mul, sq_abs]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (sq_nonneg _) (ip_gsDir_sq_le cl x t s) r)
        (mom_nonneg _ _)
    · rw [ite_eq_right hm, gsCoef_of_ne cl x hm]
      simp [show 2 * r ≠ 0 by omega]
  have hnn : 0 ≤ gsNrm cl x t := Real.sqrt_nonneg _
  rw [gsDir_eq, mom_smul, abs_of_nonneg (inv_nonneg.2 hnn), gsRes]
  refine mul_le_mul_of_nonneg_left ((mom_sub_sum_le (x t) _ _ hr).trans ?_) (by positivity)
  rw [card_range]
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum hc)) (by positivity)

end Gram

section Prog2

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) {n : ℕ}

lemma oppClass_eq_of_cls_eq {s k : ℕ} (h : cls mat tr s = cls mat tr k) : oppClass mat tr s = oppClass mat tr k := by
  have hv := congrArg Fin.val h
  unfold oppClass
  simp only [cls] at hv
  cases hs : tr s <;> cases hk : tr k <;> simp [hs, hk] at hv ⊢ <;>
    first | omega | rw [Fin.ext (by omega : (mat s : ℕ) = mat k)]

lemma mom_dot_smul_qd_le (hn : 0 < n) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : Fin n → ℝ) (s t : ℕ) {r : ℕ} :
    mom (2 * r) (dot a (GenX.qd (cls mat tr) X G s) • GenX.qd (cls mat tr) X G t)
      ≤ ip a a ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [mom_smul, mom_qd]
  have h1 : |dot a (GenX.qd (cls mat tr) X G s)| ^ (2 * r) ≤ ((n : ℝ) * ip a a) ^ r := by
    rw [pow_mul, sq_abs]
    exact pow_le_pow_left₀ (sq_nonneg _) (dot_sq_le (sum_qd_sq_le mat tr X G s) a) r
  calc |dot a (GenX.qd (cls mat tr) X G s)| ^ (2 * r) * (((n : ℝ)⁻¹) ^ r *
        mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t))
      ≤ ((n : ℝ) * ip a a) ^ r * (((n : ℝ)⁻¹) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t)) :=
        mul_le_mul_of_nonneg_right h1 (mul_nonneg (by positivity) (mom_nonneg _ _))
    _ = ip a a ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) := by
        have : (n : ℝ) * ip a a * (n : ℝ)⁻¹ = ip a a := by field_simp
        rw [← mul_assoc, ← mul_pow, this]

/-- The revealed column of use s. -/
lemma mom_gam_le (hn : 0 < n) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) (s : ℕ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (GenX.gam mat tr X G a s) ≤ ((s : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (a s) +
      ∑ t ∈ range s, if cls mat tr t = oppClass mat tr s then
        ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0) := by
  unfold GenX.gam
  refine (mom_add_sum_le (a s) univ _ hr).trans ?_
  rw [card_univ, Fintype.card_fin, Finset.sum_range]
  refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => ?_)) (by positivity)
  split_ifs
  · exact mom_dot_smul_qd_le mat tr X hn G (a t) s t
  · rw [mom_zero_of_ne (by omega)]

/-- G0c: the new G-var of instruction k from the answers; no pivot appears. -/
lemma mom_newCoord_le (hn : 0 < n) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (GenX.newCoord mat tr X G a) ≤ ((k : ℝ) + 1) ^ (6 * r) *
      ip (GenX.xin X G k) (GenX.xin X G k) ^ r *
      (∑ s ∈ range (k + 1), mom (2 * r) (a s) + ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
        ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0) := by
  set P := ip (GenX.xin X G k) (GenX.xin X G k) with hPdef
  set A := ∑ s ∈ range (k + 1), mom (2 * r) (a s) with hAdef
  set B := ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
    ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0 with hBdef
  set K : ℝ := (k : ℝ) + 1 with hKdef
  have hP : 0 ≤ P := ip_self_nonneg _
  have hA : 0 ≤ A := sum_nonneg fun s _ => mom_nonneg _ _
  have hBt : ∀ t : ℕ, 0 ≤ (if cls mat tr t = oppClass mat tr k then
      ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0) := fun t => by
    split_ifs
    · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (mom_nonneg _ _)
    · exact le_rfl
  have hB : 0 ≤ B := sum_nonneg fun t _ => hBt t
  have hK : 1 ≤ K := by simp [hKdef]
  have hterm : ∀ s : Fin (k + 1), mom (2 * r) (cholRec (cls mat tr) (GenX.empGram X G) k s •
      GenX.gam mat tr X G a s) ≤ P ^ r * (K ^ (2 * r) * (mom (2 * r) (a s) + B)) := by
    intro s
    rw [mom_smul]
    by_cases hc : cls mat tr s = cls mat tr k
    · have hs : (s : ℕ) ≤ k := Nat.lt_succ_iff.1 s.isLt
      have hL : |cholRec (cls mat tr) (GenX.empGram X G) k s| ^ (2 * r) ≤ P ^ r := by
        rw [pow_mul, sq_abs]
        exact pow_le_pow_left₀ (sq_nonneg _) (cholRec_sq_le (cls mat tr) (GenX.xin X G) hs) r
      have hg := mom_gam_le mat tr X hn G a s hr
      rw [oppClass_eq_of_cls_eq mat tr hc] at hg
      have hg2 : mom (2 * r) (GenX.gam mat tr X G a s) ≤ K ^ (2 * r) * (mom (2 * r) (a s) + B) := by
        refine hg.trans (mul_le_mul (pow_le_pow_left₀ (by positivity) ?_ _) (add_le_add le_rfl ?_)
          (add_nonneg (mom_nonneg _ _) (sum_nonneg fun t _ => ?_)) (by positivity))
        · simpa [hKdef] using hs
        · exact sum_le_sum_of_subset_of_nonneg (range_mono hs) fun t _ _ => hBt t
        · exact hBt t
      exact mul_le_mul hL hg2 (mom_nonneg _ _) (pow_nonneg hP _)
    · rw [cholRec_eq_zero_of_ne _ _ hc]
      simp only [abs_zero, zero_pow (show 2 * r ≠ 0 by omega), zero_mul]
      exact mul_nonneg (pow_nonneg hP _) (mul_nonneg (by positivity) (add_nonneg (mom_nonneg _ _) hB))
  unfold GenX.newCoord
  refine (mom_sum_le univ _ hr).trans ?_
  rw [card_univ, Fintype.card_fin]
  push_cast
  have hA' : ∑ s : Fin (k + 1), mom (2 * r) (a s) = A := (Finset.sum_range fun s => mom (2 * r) (a s)).symm
  calc K ^ (2 * r) * ∑ s : Fin (k + 1), mom (2 * r) (cholRec (cls mat tr) (GenX.empGram X G) k s •
        GenX.gam mat tr X G a s)
      ≤ K ^ (2 * r) * ∑ s : Fin (k + 1), P ^ r * (K ^ (2 * r) * (mom (2 * r) (a s) + B)) :=
        mul_le_mul_of_nonneg_left (sum_le_sum fun s _ => hterm s) (by positivity)
    _ = (K ^ (2 * r) * K ^ (2 * r)) * P ^ r * (A + K * B) := by
        rw [← mul_sum, ← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hA']
        push_cast
        ring
    _ ≤ (K ^ (2 * r) * K ^ (2 * r)) * P ^ r * (K * (A + B)) :=
        mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
    _ = (K ^ (2 * r) * K ^ (2 * r) * K) * P ^ r * (A + B) := by ring
    _ ≤ K ^ (6 * r) * P ^ r * (A + B) := by
        refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right ?_ (pow_nonneg hP _)) (add_nonneg hA hB)
        rw [← pow_add, ← pow_succ]
        exact pow_le_pow_right₀ hK (by omega)

end Prog2

end TensorEngine.Programs.StableDeg
