/- Gram-Schmidt of a sequence of vectors x 0, x 1, ... in ℝ^n, within the vectors of each matrix (same
   `mat`), for the inner product ⟨a, b⟩_n = (1/n) Σ_i a_i b_i, skipping zero residuals (division by 0 is 0):
     res t = x t − Σ_{s<t, mat s = mat t} ⟨x t, dir s⟩ dir s,   nrm t = ‖res t‖_n,   dir t = res t / nrm t.
   Facts: the directions of one matrix are orthonormal (or zero), res t = nrm t · dir t, the coefficients are
   the Cholesky coefficients of the Gram matrix (`gs_chol`), and each depends only on x 0, ..., x t. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Chol
import TensorEngine.Proofs.Programs.Stability.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs

open Finset

/-- ⟨a, b⟩_n = (1/n) Σ_i a_i b_i. -/
def ip {n : ℕ} (a b : Fin n → ℝ) : ℝ := (∑ i, a i * b i) / n

section ip

variable {n : ℕ}

lemma ip_comm (a b : Fin n → ℝ) : ip a b = ip b a := by
  simp only [ip, mul_comm]

lemma ip_sub_left (a b c : Fin n → ℝ) : ip (a - b) c = ip a c - ip b c := by
  simp only [ip, Pi.sub_apply, sub_mul, sum_sub_distrib, sub_div]

lemma ip_smul_left (r : ℝ) (a b : Fin n → ℝ) : ip (r • a) b = r * ip a b := by
  simp only [ip, Pi.smul_apply, smul_eq_mul, mul_assoc, ← mul_sum, mul_div_assoc]

lemma ip_smul_right (r : ℝ) (a b : Fin n → ℝ) : ip a (r • b) = r * ip a b := by
  rw [ip_comm, ip_smul_left, ip_comm]

lemma ip_mul_right (s : ℝ) (x y : Fin n → ℝ) : ip x (fun i => s * y i) = s * ip x y :=
  ip_smul_right s x y

lemma ip_sum_left {ι : Type*} (S : Finset ι) (f : ι → Fin n → ℝ) (b : Fin n → ℝ) :
    ip (∑ s ∈ S, f s) b = ∑ s ∈ S, ip (f s) b := by
  simp only [ip, Finset.sum_apply, sum_mul, ← sum_div]
  rw [sum_comm]

lemma ip_add_left (x y z : Fin n → ℝ) : ip (fun i => x i + y i) z = ip x z + ip y z := by
  simp [ip, add_mul, sum_add_distrib, add_div]

lemma ip_add_right (x y z : Fin n → ℝ) : ip x (fun i => y i + z i) = ip x y + ip x z := by
  simp [ip, mul_add, sum_add_distrib, add_div]

lemma ip_sub_right (w x y : Fin n → ℝ) : ip w x - ip w y = ip w (fun i => x i - y i) := by
  simp [ip, mul_sub, sum_sub_distrib, sub_div]

lemma ip_self (x : Fin n → ℝ) : ip x x = Stab.ms x := by
  simp only [ip, Stab.ms, sq]

lemma ip_zero_left (b : Fin n → ℝ) : ip 0 b = 0 := by simp [ip]

lemma ip_zero_right (a : Fin n → ℝ) : ip a 0 = 0 := by simp [ip]

lemma ip_self_nonneg (a : Fin n → ℝ) : 0 ≤ ip a a :=
  div_nonneg (sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)

lemma eq_zero_of_ip_self (a : Fin n → ℝ) (h : ip a a = 0) : a = 0 := by
  funext i
  have hn : (n : ℝ) ≠ 0 := by
    have := i.pos
    exact_mod_cast this.ne'
  have hs : ∑ j, a j * a j = 0 := by
    rw [ip, div_eq_zero_iff] at h
    exact h.resolve_right hn
  have := (sum_eq_zero_iff_of_nonneg fun j _ => mul_self_nonneg (a j)).1 hs i (mem_univ i)
  simpa using mul_self_eq_zero.1 this

lemma inv_sqrt_mul_self (n : ℕ) : (Real.sqrt n)⁻¹ * (Real.sqrt n)⁻¹ = (n : ℝ)⁻¹ := by
  rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg n)]

lemma sum_smul_mul_smul (a b : Fin n → ℝ) :
    ∑ l, ((Real.sqrt n)⁻¹ • a) l * ((Real.sqrt n)⁻¹ • b) l = ip a b := by
  simp only [Pi.smul_apply, smul_eq_mul, ip]
  rw [div_eq_inv_mul, ← inv_sqrt_mul_self, mul_sum]
  exact sum_congr rfl fun l _ => by ring

end ip

section GS

variable {M : ℕ} (mat : ℕ → Fin M) {n : ℕ}

/-- One Gram-Schmidt step from the directions D of the earlier vectors. -/
def gsStep (x : ℕ → Fin n → ℝ) (D : ℕ → Fin n → ℝ) (t : ℕ) : Fin n → ℝ :=
  (Real.sqrt (ip (x t - ∑ s ∈ range t, (if mat s = mat t then ip (x t) (D s) else 0) • D s)
      (x t - ∑ s ∈ range t, (if mat s = mat t then ip (x t) (D s) else 0) • D s)))⁻¹ •
    (x t - ∑ s ∈ range t, (if mat s = mat t then ip (x t) (D s) else 0) • D s)

/-- The directions of the first t vectors (entries ≥ t are 0). -/
def gsDirs (x : ℕ → Fin n → ℝ) : ℕ → ℕ → Fin n → ℝ
  | 0 => fun _ => 0
  | t + 1 => Function.update (gsDirs x t) t (gsStep mat x (gsDirs x t) t)

/-- The Gram-Schmidt direction of vector t (unit for ⟨·,·⟩_n, or 0). -/
def gsDir (x : ℕ → Fin n → ℝ) (t : ℕ) : Fin n → ℝ := gsDirs mat x (t + 1) t

/-- The coefficient ⟨x t, dir s⟩_n (s < t, same matrix; else 0). -/
def gsCoef (x : ℕ → Fin n → ℝ) (t s : ℕ) : ℝ :=
  if s < t ∧ mat s = mat t then ip (x t) (gsDir mat x s) else 0

/-- The residual of vector t after projecting out the earlier directions of its matrix. -/
def gsRes (x : ℕ → Fin n → ℝ) (t : ℕ) : Fin n → ℝ :=
  x t - ∑ s ∈ range t, gsCoef mat x t s • gsDir mat x s

/-- ‖res t‖_n. -/
def gsNrm (x : ℕ → Fin n → ℝ) (t : ℕ) : ℝ := Real.sqrt (ip (gsRes mat x t) (gsRes mat x t))

variable (x : ℕ → Fin n → ℝ)

lemma gsDirs_lt : ∀ t s, s < t → gsDirs mat x t s = gsDir mat x s
  | 0, s, h => absurd h (Nat.not_lt_zero _)
  | t + 1, s, h => by
      rcases Nat.lt_succ_iff_lt_or_eq.1 h with h' | rfl
      · rw [gsDirs, Function.update_of_ne (Nat.ne_of_lt h')]
        exact gsDirs_lt t s h'
      · rfl

lemma gsDir_eq (t : ℕ) : gsDir mat x t = (gsNrm mat x t)⁻¹ • gsRes mat x t := by
  have hres : x t - ∑ s ∈ range t, (if mat s = mat t then ip (x t) (gsDirs mat x t s) else 0) • gsDirs mat x t s
      = gsRes mat x t := by
    unfold gsRes
    congr 1
    refine sum_congr rfl fun s hs => ?_
    have hs' := mem_range.1 hs
    rw [gsDirs_lt mat x t s hs']
    unfold gsCoef
    by_cases hm : mat s = mat t
    · simp [hs', hm]
    · simp [hm]
  show gsDirs mat x (t + 1) t = _
  rw [gsDirs, Function.update_self]
  unfold gsStep
  rw [hres]
  rfl

lemma gsDir_of_nrm_zero {t : ℕ} (h : gsNrm mat x t = 0) : gsDir mat x t = 0 := by
  rw [gsDir_eq, h, inv_zero, zero_smul]

lemma gsRes_eq (t : ℕ) : gsRes mat x t = gsNrm mat x t • gsDir mat x t := by
  by_cases h : gsNrm mat x t = 0
  · rw [gsDir_of_nrm_zero mat x h, smul_zero]
    have h2 : ip (gsRes mat x t) (gsRes mat x t) = 0 := by
      rw [gsNrm, Real.sqrt_eq_zero (ip_self_nonneg _)] at h
      exact h
    exact eq_zero_of_ip_self _ h2
  · rw [gsDir_eq, smul_inv_smul₀ h]

lemma ip_res_self (t : ℕ) : ip (gsRes mat x t) (gsRes mat x t) = gsNrm mat x t ^ 2 := by
  rw [gsNrm, Real.sq_sqrt (ip_self_nonneg _)]

lemma ip_dir_self (t : ℕ) : ip (gsDir mat x t) (gsDir mat x t) = if gsNrm mat x t = 0 then 0 else 1 := by
  by_cases h : gsNrm mat x t = 0
  · rw [if_pos h, gsDir_of_nrm_zero mat x h, ip_zero_left]
  · rw [if_neg h, gsDir_eq, ip_smul_left, ip_smul_right, ip_res_self]
    field_simp

lemma gsCoef_of_lt {t s : ℕ} (h : s < t) (hm : mat s = mat t) :
    gsCoef mat x t s = ip (x t) (gsDir mat x s) := by
  rw [gsCoef, if_pos ⟨h, hm⟩]

lemma gsCoef_of_ne {t s : ℕ} (hm : mat s ≠ mat t) : gsCoef mat x t s = 0 := by
  rw [gsCoef, if_neg (fun h => hm h.2)]

lemma gs_orth : ∀ t s, s < t → mat s = mat t →
    ip (gsRes mat x t) (gsDir mat x s) = 0 ∧ ip (gsDir mat x t) (gsDir mat x s) = 0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t iht =>
  intro s hst hm
  -- pairwise orthogonality below t
  have hpair : ∀ s', s' < t → s' ≠ s → mat s' = mat s → ip (gsDir mat x s') (gsDir mat x s) = 0 := by
    intro s' hs' hne hm'
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · rw [ip_comm]
      exact (iht s hst s' hlt hm').2
    · exact (iht s' hs' s hgt hm'.symm).2
  have hres : ip (gsRes mat x t) (gsDir mat x s) = 0 := by
    rw [gsRes, ip_sub_left, ip_sum_left]
    rw [sum_eq_single s]
    · rw [ip_smul_left, gsCoef_of_lt mat x hst hm, ip_dir_self]
      by_cases h0 : gsNrm mat x s = 0
      · rw [gsDir_of_nrm_zero mat x h0, ip_zero_right]
        ring
      · rw [if_neg h0]
        ring
    · intro s' hs' hne
      rw [ip_smul_left]
      by_cases hm' : mat s' = mat t
      · rw [hpair s' (mem_range.1 hs') hne (hm'.trans hm.symm), mul_zero]
      · rw [gsCoef_of_ne mat x hm', zero_mul]
    · intro hs
      exact absurd (mem_range.2 hst) hs
  refine ⟨hres, ?_⟩
  rw [gsDir_eq, ip_smul_left, hres, mul_zero]

/-- Gram-Schmidt coefficients are the Cholesky coefficients of the Gram matrix ⟨x a, x b⟩_n. -/
theorem gs_chol : ∀ t, (∀ s, s < t → gsCoef mat x t s = cholRec mat (fun a b => ip (x a) (x b)) t s) ∧
    gsNrm mat x t = cholRec mat (fun a b => ip (x a) (x b)) t t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t iht =>
  set Γ : ℕ → ℕ → ℝ := fun a b => ip (x a) (x b) with hΓ
  have hcoef : ∀ s, s < t → gsCoef mat x t s = cholRec mat Γ t s := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ihs =>
    intro hst
    by_cases hm : mat s = mat t
    · rw [gsCoef_of_lt mat x hst hm, cholRec_lt_same mat Γ hst hm, ← (iht s hst).2, gsDir_eq,
        ip_smul_right, gsRes, ip_comm, ip_sub_left, ip_sum_left, div_eq_inv_mul]
      congr 1
      rw [ip_comm]
      congr 1
      rw [sum_range (fun u => ip (gsCoef mat x s u • gsDir mat x u) (x t))]
      refine sum_congr rfl fun u _ => ?_
      have hu : (u : ℕ) < s := u.isLt
      rw [ip_smul_left]
      by_cases hmu : mat (u : ℕ) = mat t
      · rw [if_pos hmu, (iht s hst).1 u hu, ← ihs u hu (hu.trans hst), gsCoef_of_lt mat x (hu.trans hst) hmu,
          ip_comm]
      · rw [if_neg hmu, gsCoef_of_ne mat x (fun h => hmu (h.trans hm)), zero_mul]
    · rw [gsCoef_of_ne mat x hm, cholRec_lt_ne mat Γ hst hm]
  refine ⟨hcoef, ?_⟩
  -- the norm: ‖res t‖² = Γ t t − Σ c²
  have hsq : ip (gsRes mat x t) (gsRes mat x t)
      = Γ t t - ∑ s : Fin t, if mat (s : ℕ) = mat t then cholRec mat Γ t s ^ 2 else 0 := by
    have h1 : ip (gsRes mat x t) (gsRes mat x t) = ip (x t) (gsRes mat x t) := by
      rw [show ip (gsRes mat x t) (gsRes mat x t)
          = ip (x t - ∑ s ∈ range t, gsCoef mat x t s • gsDir mat x s) (gsRes mat x t) from rfl,
        ip_sub_left, ip_sum_left]
      have : ∑ s ∈ range t, ip (gsCoef mat x t s • gsDir mat x s) (gsRes mat x t) = 0 := by
        refine sum_eq_zero fun s hs => ?_
        rw [ip_smul_left]
        by_cases hm : mat s = mat t
        · rw [ip_comm, (gs_orth mat x t s (mem_range.1 hs) hm).1, mul_zero]
        · rw [gsCoef_of_ne mat x hm, zero_mul]
      rw [this, sub_zero]
    rw [h1, gsRes, ip_comm, ip_sub_left, ip_sum_left, sum_range (fun s => ip (gsCoef mat x t s • gsDir mat x s) (x t))]
    congr 1
    refine sum_congr rfl fun s _ => ?_
    rw [ip_smul_left]
    by_cases hm : mat (s : ℕ) = mat t
    · rw [if_pos hm, ← hcoef s s.isLt, gsCoef_of_lt mat x s.isLt hm, ip_comm, sq]
    · rw [if_neg hm, gsCoef_of_ne mat x hm, zero_mul]
  rw [gsNrm, hsq, cholRec_diag]

/-- Each Gram-Schmidt quantity of vector t depends only on x 0, ..., x t. -/
theorem gs_congr {x' : ℕ → Fin n → ℝ} :
    ∀ t, (∀ a ≤ t, x a = x' a) → gsDir mat x t = gsDir mat x' t ∧ gsRes mat x t = gsRes mat x' t ∧
      gsNrm mat x t = gsNrm mat x' t ∧ ∀ s, gsCoef mat x t s = gsCoef mat x' t s := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t iht =>
  intro hx
  have hcoef : ∀ s, gsCoef mat x t s = gsCoef mat x' t s := by
    intro s
    unfold gsCoef
    by_cases h : s < t ∧ mat s = mat t
    · rw [if_pos h, if_pos h, hx t le_rfl,
        (iht s h.1 fun a ha => hx a (ha.trans h.1.le)).1]
    · rw [if_neg h, if_neg h]
  have hres : gsRes mat x t = gsRes mat x' t := by
    unfold gsRes
    rw [hx t le_rfl]
    congr 1
    refine sum_congr rfl fun s hs => ?_
    rw [hcoef s, (iht s (mem_range.1 hs) fun a ha => hx a (ha.trans (mem_range.1 hs).le)).1]
  have hnrm : gsNrm mat x t = gsNrm mat x' t := by
    unfold gsNrm
    rw [hres]
  refine ⟨?_, hres, hnrm, hcoef⟩
  rw [gsDir_eq, gsDir_eq, hres, hnrm]

lemma gsRes_fresh (x : ℕ → Fin n → ℝ) {s : ℕ} (hfresh : ∀ t < s, mat t ≠ mat s) : gsRes mat x s = x s := by
  unfold gsRes
  rw [Finset.sum_eq_zero fun t ht => by rw [gsCoef_of_ne mat x (hfresh t (mem_range.1 ht)), zero_smul], sub_zero]

lemma gsDir_fresh (x : ℕ → Fin n → ℝ) {s : ℕ} (hfresh : ∀ t < s, mat t ≠ mat s) :
    gsDir mat x s = (Real.sqrt (ip (x s) (x s)))⁻¹ • x s := by
  rw [gsDir_eq, gsNrm, gsRes_fresh mat x hfresh]

variable {mat} in
lemma sum_sq_qd_of_ne (x : ℕ → Fin n → ℝ) {k : ℕ} (h0 : gsNrm mat x k ≠ 0) :
    ∑ j, ((Real.sqrt n)⁻¹ • gsDir mat x k) j ^ 2 = 1 := by
  have h1 := sum_smul_mul_smul (gsDir mat x k) (gsDir mat x k)
  rw [ip_dir_self, ite_eq_right h0] at h1
  rw [← h1]
  exact sum_congr rfl fun j _ => sq _

end GS

end TensorEngine.Programs
