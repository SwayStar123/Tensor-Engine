/- Algebra of one step of the resampled program with transposes (class `FwdThenBwd`): the new coordinate
   computed by the executed op (`Ops.linear` / `Ops.linearT`) on the reconstructed matrix, and how the
   reconstruction changes. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Transpose.ResampleT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-! ### Partners -/

lemma partner_unique {k s t : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hs : s < k) (ht : t < k)
    (hms : mat s = mat k) (hmt : mat t = mat k) : s = t := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have h1 := (hFB s t h (by omega) (hms.trans hmt.symm)).2
    have h2 := (hFB t k ht (by omega) hmt).1
    rw [h1] at h2
    exact absurd h2 (by simp)
  · have h1 := (hFB t s h (by omega) (hmt.trans hms.symm)).2
    have h2 := (hFB s k hs (by omega) hms).1
    rw [h1] at h2
    exact absurd h2 (by simp)

lemma sum_partner {k s0 : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hs0 : s0 < k) (hm : mat s0 = mat k)
    {α : Type*} [AddCommMonoid α] (F : Fin k → α) :
    ∑ s : Fin k, (if mat s = mat k then F s else 0) = F ⟨s0, hs0⟩ := by
  rw [Finset.sum_eq_single ⟨s0, hs0⟩]
  · simp [hm]
  · intro b _ hb
    rw [if_neg]
    intro hb'
    exact hb (Fin.ext (partner_unique mat tr hFB b.isLt hs0 hb' hm))
  · simp

lemma sum_no_partner {k : ℕ} (hno : ∀ s < k, mat s ≠ mat k) {α : Type*} [AddCommMonoid α] (F : Fin k → α) :
    ∑ s : Fin k, (if mat s = mat k then F s else 0) = 0 :=
  Finset.sum_eq_zero fun s _ => if_neg (hno s s.isLt)

lemma fresh_of_partner {k s0 : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hs0 : s0 < k) (hm : mat s0 = mat k) :
    ∀ t < s0, mat t ≠ mat s0 := by
  intro t ht hmt
  have h1 := (hFB t s0 ht (by omega) hmt).2
  have h2 := (hFB s0 k hs0 (by omega) hm).1
  rw [h1] at h2
  exact absurd h2 (by simp)

lemma fresh_of_false {k : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hk : tr k = false) : ∀ s < k, mat s ≠ mat k := by
  intro s hs hm
  have := (hFB s k hs (by omega) hm).2
  rw [hk] at this
  exact absurd this (by simp)

/-! ### Gram-Schmidt of a fresh vector -/

lemma gsRes_fresh (x : ℕ → Fin n → ℝ) {s : ℕ} (hfresh : ∀ t < s, mat t ≠ mat s) : gsRes mat x s = x s := by
  unfold gsRes
  rw [Finset.sum_eq_zero fun t ht => by rw [gsCoef_of_ne mat x (hfresh t (mem_range.1 ht)), zero_smul], sub_zero]

lemma gsDir_fresh (x : ℕ → Fin n → ℝ) {s : ℕ} (hfresh : ∀ t < s, mat t ≠ mat s) :
    gsDir mat x s = (Real.sqrt (ip (x s) (x s)))⁻¹ • x s := by
  rw [gsDir_eq, gsNrm, gsRes_fresh mat x hfresh]

lemma nrm_mul_inv (x : Fin n → ℝ) (j : Fin n) :
    Real.sqrt (ip x x) * ((Real.sqrt (ip x x))⁻¹ * x j) = x j := by
  by_cases h : Real.sqrt (ip x x) = 0
  · have hx : x = 0 := eq_zero_of_ip_self x ((Real.sqrt_eq_zero (ip_self_nonneg x)).1 h)
    simp [hx]
  · field_simp

lemma aHat_eq {k : ℕ} (G : Fin n → Fin k → ℝ) :
    aHat σ φ G = Real.sqrt (ip (xin σ φ G k) (xin σ φ G k)) := by
  unfold aHat ip xin
  congr 2
  exact sum_congr rfl fun i _ => sq _

/-! ### The resampled program -/

lemma resT_succ_eq (k : ℕ) (E : Fin n → Fin (k + 1) → ℝ) :
    resT mat tr σ φ n (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ) (resT mat tr σ φ n k (initCol E) i)
      (bHat mat tr σ φ (resT mat tr σ φ n k (initCol E)) (fun i' => E i' (Fin.last k))
          * partIn mat σ φ k (resT mat tr σ φ n k (initCol E) i)
        + aHat σ φ (resT mat tr σ φ n k (initCol E)) * E i (Fin.last k)) := rfl

lemma resT_snocCol (k : ℕ) (E : Fin n → Fin k → ℝ) (e : Fin n → ℝ) :
    resT mat tr σ φ n (k + 1) (snocCol (E, e)) = fun i => Fin.snoc (α := fun _ => ℝ) (resT mat tr σ φ n k E i)
      (bHat mat tr σ φ (resT mat tr σ φ n k E) e * partIn mat σ φ k (resT mat tr σ φ n k E i)
        + aHat σ φ (resT mat tr σ φ n k E) * e i) := by
  rw [resT_succ_eq, initCol_snocCol]
  have : (fun i' => snocCol (E, e) i' (Fin.last k)) = e := by
    funext i'
    simp [snocCol]
  simp only [this, snocCol, Fin.snoc_last]

/-- A forward instruction's resampled column is ‖x̃^s‖_n e^s. -/
theorem resT_col_fwd : ∀ (k : ℕ) (E : Fin n → Fin k → ℝ) (i : Fin n) (s : Fin k),
    tr s = false → resT mat tr σ φ n k E i s
      = Real.sqrt (ip (xin σ φ (resT mat tr σ φ n k E) s) (xin σ φ (resT mat tr σ φ n k E) s)) * E i s
  | 0, _, _, s, _ => s.elim0
  | k + 1, E, i, s, hs => by
      have hG := resT_succ_eq mat tr σ φ k E
      refine Fin.lastCases ?_ (fun s' => ?_) s hs
      · intro hs
        rw [hG]
        simp only [Fin.snoc_last, Fin.val_last] at hs ⊢
        rw [xin_snoc σ φ _ _ le_rfl, ← aHat_eq, bHat, if_neg (by simp [hs]), zero_mul, zero_add]
      · intro hs
        rw [hG]
        simp only [Fin.snoc_castSucc, Fin.coe_castSucc] at hs ⊢
        rw [resT_col_fwd k (initCol E) i s' hs, xin_snoc σ φ _ _ s'.isLt.le]
        rfl

/-! ### The new coordinate on the reconstructed matrix -/

/-- Forward use (the matrix is fresh): `Ops.linear` on the reconstruction is â_k (W_(mat k) q_k)_i. -/
lemma linear_reconWith_fwd {k : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hk : tr k = false) (G E : Fin n → Fin k → ℝ)
    (W : Idx M n → ℝ) (i : Fin n) :
    Ops.linear (σ k / Real.sqrt n) (blk (reconWith mat σ φ G E W) (mat k)) (fun j => φ k (G j)) i
      = aHat σ φ G * rowMap (mat k) (qd mat σ φ G k) W i := by
  have hno := fresh_of_false mat tr hFB hk
  have hR : ∀ j, reconWith mat σ φ G E W (mat k, i, j) = W (mat k, i, j) := by
    intro j
    simp only [reconWith, piPerp, sum_no_partner mat hno, sub_zero, zero_add, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq', Finset.mem_univ, if_true]
  set x := xin σ φ G k
  have hdir : qd mat σ φ G k = (Real.sqrt n)⁻¹ • (Real.sqrt (ip x x))⁻¹ • x := by
    rw [qd, gsDir_fresh mat _ hno]
  rw [Ops.linear_apply]
  simp only [blk, hR, rowMap, LinearMap.coe_mk, AddHom.coe_mk, hdir, Pi.smul_apply, smul_eq_mul, aHat_eq]
  rw [mul_sum, sum_mul]
  refine sum_congr rfl fun j _ => ?_
  have h1 := nrm_mul_inv x j
  have h2 : x j = σ k * φ k (G j) := inp_self σ φ k (G j)
  rw [div_eq_mul_inv]
  calc W (mat k, i, j) * φ k (G j) * (σ k * (Real.sqrt n)⁻¹)
      = W (mat k, i, j) * (Real.sqrt n)⁻¹ * x j := by rw [h2]; ring
    _ = W (mat k, i, j) * (Real.sqrt n)⁻¹ * (Real.sqrt (ip x x) * ((Real.sqrt (ip x x))⁻¹ * x j)) := by rw [h1]
    _ = _ := by ring

/-- The unit vector u = x̃^k / (√n ‖x̃^k‖_n) along which a transposed use reads the matrix. -/
def uT {k : ℕ} (G : Fin n → Fin k → ℝ) : Fin n → ℝ := (Real.sqrt n)⁻¹ • (aHat σ φ G)⁻¹ • xin σ φ G k

lemma aHat_mul_colMap {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) (w : Fin M) (l : Fin n) :
    aHat σ φ G * colMap w (uT σ φ G) W l = (Real.sqrt n)⁻¹ * ∑ i, W (w, i, l) * xin σ φ G k i := by
  simp only [colMap, LinearMap.coe_mk, AddHom.coe_mk, uT, Pi.smul_apply, smul_eq_mul, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  have := nrm_mul_inv (xin σ φ G k) i
  rw [← aHat_eq] at this
  calc aHat σ φ G * (W (w, i, l) * ((Real.sqrt n)⁻¹ * ((aHat σ φ G)⁻¹ * xin σ φ G k i)))
      = (Real.sqrt n)⁻¹ * W (w, i, l) * (aHat σ φ G * ((aHat σ φ G)⁻¹ * xin σ φ G k i)) := by ring
    _ = _ := by rw [this]; ring

/-- Transposed use: `Ops.linearT` on the reconstruction is b̂_k(f) x̃^s + â_k f with f = W_(mat k)ᵀ u, where
    s is the forward use of the same matrix (b̂ = 0 and no x̃^s if there is none). -/
lemma linearT_reconWith {k : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hk : tr k = true) (E : Fin n → Fin k → ℝ)
    (W : Idx M n → ℝ) (j : Fin n) :
    Ops.linearT (σ k / Real.sqrt n) (blk (reconWith mat σ φ (resT mat tr σ φ n k E) E W) (mat k))
        (fun i => φ k (resT mat tr σ φ n k E i)) j
      = bHat mat tr σ φ (resT mat tr σ φ n k E) (colMap (mat k) (uT σ φ (resT mat tr σ φ n k E)) W)
          * partIn mat σ φ k (resT mat tr σ φ n k E j)
        + aHat σ φ (resT mat tr σ φ n k E) * colMap (mat k) (uT σ φ (resT mat tr σ φ n k E)) W j := by
  set G := resT mat tr σ φ n k E with hGdef
  set x := xin σ φ G k
  set f := colMap (mat k) (uT σ φ G) W with hfdef
  set a := aHat σ φ G
  set c := (Real.sqrt n)⁻¹ with hcdef
  have hc : c * c = (n : ℝ)⁻¹ := inv_sqrt_mul_self n
  have haf : ∀ l, a * f l = c * ∑ i, W (mat k, i, l) * x i := fun l => aHat_mul_colMap σ φ G W (mat k) l
  have hx : ∀ i, σ k * φ k (G i) = x i := fun i => (inp_self σ φ k (G i)).symm
  -- the raw new coordinate
  have hraw : Ops.linearT (σ k / Real.sqrt n) (blk (reconWith mat σ φ G E W) (mat k)) (fun i => φ k (G i)) j
      = c * ∑ i, x i * reconWith mat σ φ G E W (mat k, i, j) := by
    rw [Ops.linearT_apply, mul_sum, sum_mul]
    refine sum_congr rfl fun i _ => ?_
    simp only [blk]
    rw [← hx i, div_eq_mul_inv]
    ring
  rw [hraw]
  by_cases hp : ∃ s < k, mat s = mat k
  · obtain ⟨s0, hs0, hm0⟩ := hp
    have hfr := fresh_of_partner mat tr hFB hs0 hm0
    have htr0 : tr s0 = false := (hFB s0 k hs0 (by omega) hm0).1
    set x0 := xin σ φ G s0
    set r := Real.sqrt (ip x0 x0) with hrdef
    have hq : qd mat σ φ G s0 = c • r⁻¹ • x0 := by rw [qd, gsDir_fresh mat _ hfr]
    have hcol : ∀ i, G i ⟨s0, hs0⟩ = r * E i ⟨s0, hs0⟩ := fun i =>
      resT_col_fwd mat tr σ φ k E i ⟨s0, hs0⟩ htr0
    have hql : ∀ l, qd mat σ φ G s0 l = c * (r⁻¹ * x0 l) := fun l => by
      rw [hq]; simp [Pi.smul_apply, smul_eq_mul]
    have hR : ∀ i, reconWith mat σ φ G E W (mat k, i, j)
        = E i ⟨s0, hs0⟩ * (c * (r⁻¹ * x0 j))
          + (W (mat k, i, j) - (∑ l, W (mat k, i, l) * (c * (r⁻¹ * x0 l))) * (c * (r⁻¹ * x0 j))) := by
      intro i
      simp only [reconWith, piPerp]
      rw [sum_partner mat tr hFB hs0 hm0 (fun s => E i s * qd mat σ φ G s j)]
      simp only [sum_partner mat tr hFB hs0 hm0 (fun s => qd mat σ φ G s _ * qd mat σ φ G s j), hql]
      congr 1
      simp only [mul_sub, sum_sub_distrib, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
        if_true, sum_mul]
      congr 1
      exact sum_congr rfl fun l _ => by ring
    have hpin : ∀ u : Fin k → ℝ, partIn mat σ φ k u = inp σ φ k s0 u := fun u => by
      rw [partIn, sum_partner mat tr hFB hs0 hm0 (fun s => inp σ φ k s u)]
    have hpout : ∀ u : Fin k → ℝ, partOut mat k u = u ⟨s0, hs0⟩ := fun u => by
      rw [partOut, sum_partner mat tr hFB hs0 hm0 (fun s => u s)]
    have hb : bHat mat tr σ φ G f = ((∑ i, r * E i ⟨s0, hs0⟩ * x i) / n - a * ((∑ i, x0 i * f i) / n))
        / ((∑ i, x0 i ^ 2) / n) := by
      simp only [bHat, hk, if_true, hpin, hpout, hcol]
      rfl
    have hr2 : (∑ i, x0 i ^ 2) / n = r * r := by
      rw [hrdef, Real.mul_self_sqrt (ip_self_nonneg x0), ip]
      congr 1
      exact sum_congr rfl fun i _ => sq _
    rw [hpin (G j), hb, hr2]
    show c * ∑ i, x i * reconWith mat σ φ G E W (mat k, i, j) = _ * x0 j + a * f j
    simp_rw [hR]
    -- expand
    have e1 : ∀ i, x i * (E i ⟨s0, hs0⟩ * (c * (r⁻¹ * x0 j))
          + (W (mat k, i, j) - (∑ l, W (mat k, i, l) * (c * (r⁻¹ * x0 l))) * (c * (r⁻¹ * x0 j))))
        = c * r⁻¹ * x0 j * (x i * E i ⟨s0, hs0⟩) + W (mat k, i, j) * x i
          - c * r⁻¹ * x0 j * ∑ l, c * r⁻¹ * x0 l * (W (mat k, i, l) * x i) := by
      intro i
      have hs : c * r⁻¹ * x0 j * ∑ l, c * r⁻¹ * x0 l * (W (mat k, i, l) * x i)
          = (∑ l, W (mat k, i, l) * (c * (r⁻¹ * x0 l))) * (c * (r⁻¹ * x0 j)) * x i := by
        rw [mul_sum, sum_mul, sum_mul]
        exact sum_congr rfl fun l _ => by ring
      rw [hs]
      ring
    simp_rw [e1]
    rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, ← mul_sum]
    rw [sum_comm (f := fun i l => c * r⁻¹ * x0 l * (W (mat k, i, l) * x i))]
    simp_rw [← mul_sum]
    set T : Fin n → ℝ := fun l => ∑ i, W (mat k, i, l) * x i with hTdef
    have hS1 : ∑ i, r * E i ⟨s0, hs0⟩ * x i = r * ∑ i, x i * E i ⟨s0, hs0⟩ := by
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by ring
    have hS2 : a * ((∑ i, x0 i * f i) / n) = c * (∑ l, x0 l * T l) / n := by
      rw [mul_div_assoc', mul_sum, mul_sum]
      congr 1
      exact sum_congr rfl fun i _ => by rw [mul_left_comm, haf]; ring
    have hT : ∑ l, c * r⁻¹ * x0 l * T l = c * r⁻¹ * ∑ l, x0 l * T l := by
      rw [mul_sum]
      exact sum_congr rfl fun l _ => by ring
    rw [hS1, hS2, hT, haf j]
    set S1 := ∑ i, x i * E i ⟨s0, hs0⟩
    set S2 := ∑ l, x0 l * T l
    by_cases hr : r = 0
    · simp only [hr, inv_zero, mul_zero, zero_mul, div_zero, zero_add, sub_zero, add_zero]
    · have h1 : (r * S1 / n - c * S2 / n) / (r * r) = r⁻¹ * S1 * (n : ℝ)⁻¹ - c * S2 * (n : ℝ)⁻¹ * (r⁻¹ * r⁻¹) := by
        field_simp
      rw [h1]
      linear_combination (r⁻¹ * x0 j * S1 - c * r⁻¹ * r⁻¹ * x0 j * S2) * hc
  · push_neg at hp
    have hno : ∀ s < k, mat s ≠ mat k := fun s hs => hp s hs
    have hR0 : ∀ i, reconWith mat σ φ G E W (mat k, i, j) = W (mat k, i, j) := by
      intro i
      simp only [reconWith, piPerp, sum_no_partner mat hno, sub_zero, zero_add, mul_ite, mul_one, mul_zero,
        Finset.sum_ite_eq', Finset.mem_univ, if_true]
    simp_rw [hR0]
    rw [partIn, sum_no_partner mat hno, mul_zero, zero_add, haf j]
    congr 1
    exact sum_congr rfl fun i _ => mul_comm _ _

end TensorEngine.Programs
