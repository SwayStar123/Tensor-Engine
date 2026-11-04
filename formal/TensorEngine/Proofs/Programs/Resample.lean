/- Part (I) of the master theorem with matrix reuse: EXACT resampling at every finite width n.

   The joint law of the G-vars of the executed program (`gvarsR`, matrices reused) equals the law of the
   resampled program (`resG`): g^k = Σ_{t<k} L k t e^t + L k k e^k with an iid N(0, 1) array e and L the
   Cholesky coefficients of the inputs' empirical Gram matrix. Proof by induction over instructions with the
   invariant "(G-vars, matrices) =d (resampled G-vars, reconstructed matrices)", where the reconstruction of
   matrix w is Σ_{s<k, mat s = w} e^s q_sᵀ + W'' Π_w (q_s the Gram-Schmidt directions of w's inputs, Π_w the
   projection onto their orthogonal complement, W'' an independent copy). The step conditions on the past
   fibre by fibre (`map_prod_congr`) and uses rank-one Gaussian conditioning (`rank_one`). No nondegeneracy
   is needed here. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.GS
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

section Defs

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-- The input vectors x̃^a of a stage-k array of G-vars (0 for a > k). -/
def xin {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) : Fin n → ℝ := fun j => inp σ φ k a (G j)

/-- Euclidean-unit (or zero) Gram-Schmidt directions q_s = dir_s / √n. -/
def qd {k : ℕ} (G : Fin n → Fin k → ℝ) (s : ℕ) : Fin n → ℝ :=
  (Real.sqrt n)⁻¹ • gsDir mat (xin σ φ G) s

/-- Π_w = I − Σ_{s<k, mat s = w} q_s q_sᵀ. -/
def piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (w : Fin M) (l j : Fin n) : ℝ :=
  (if l = j then 1 else 0) - ∑ s : Fin k, if mat s = w then qd mat σ φ G s l * qd mat σ φ G s j else 0

/-- Reconstructed matrices from fresh columns E (and directions computed from G) and a copy W. -/
def reconWith {k : ℕ} (G E : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ := fun c =>
  (∑ s : Fin k, if mat s = c.1 then E c.2.1 s * qd mat σ φ G s c.2.2 else 0)
    + ∑ l, W (c.1, c.2.1, l) * piPerp mat σ φ G c.1 l c.2.2

/-- The reconstruction at stage k. -/
def recon (k : ℕ) (E : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ :=
  reconWith mat σ φ (resG mat σ φ n k E) E W

/-- The reconstruction with the k-th direction's component split off: a = W_(mat k) q_k, b = the rest. -/
def splitRecon {k : ℕ} (G E : Fin n → Fin k → ℝ) (a : Fin n → ℝ) (b : Idx M n → ℝ) : Idx M n → ℝ := fun c =>
  (∑ s : Fin k, if mat s = c.1 then E c.2.1 s * qd mat σ φ G s c.2.2 else 0)
    + (if c.1 = mat k then a c.2.1 * qd mat σ φ G k c.2.2 else 0)
    + ∑ l, b (c.1, c.2.1, l) * piPerp mat σ φ G c.1 l c.2.2

/-- One instruction of the executed program, as a map on (G-vars, matrices). -/
def stepT (n k : ℕ) (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) : (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) :=
  (fun i => Fin.snoc (α := fun _ => ℝ) (p.1 i)
    (Ops.linear (σ k / Real.sqrt n) (blk p.2 (mat k)) (fun j => φ k (p.1 j)) i), p.2)

end Defs

section Algebra

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

lemma inp_snoc {k a : ℕ} (ha : a ≤ k) (u : Fin k → ℝ) (z : ℝ) :
    inp σ φ (k + 1) a (Fin.snoc (α := fun _ => ℝ) u z) = inp σ φ k a u := by
  unfold inp
  rw [dif_pos (ha.trans (Nat.le_succ k)), dif_pos ha]
  congr 2
  funext i
  have : (Fin.castLE (ha.trans (Nat.le_succ k)) i : Fin (k + 1)) = Fin.castSucc (Fin.castLE ha i) :=
    Fin.ext rfl
  rw [this, Fin.snoc_castSucc]

lemma inp_self (k : ℕ) (u : Fin k → ℝ) : inp σ φ k k u = σ k * φ k u := by
  unfold inp
  rw [dif_pos le_rfl]
  rfl

lemma xin_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) {a : ℕ} (ha : a ≤ k) :
    xin σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) a = xin σ φ G a := by
  funext j
  exact inp_snoc σ φ ha (G j) (z j)

lemma empGram_eq_ip {k : ℕ} (G : Fin n → Fin k → ℝ) :
    empGram σ φ G = fun a b => ip (xin σ φ G a) (xin σ φ G b) := rfl

lemma qd_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) {s : ℕ} (hs : s ≤ k) :
    qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd mat σ φ G s := by
  unfold qd
  rw [(gs_congr mat (x := xin σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)))
    (x' := xin σ φ G) s fun a ha => xin_snoc σ φ G z (ha.trans hs)).1]

lemma inv_sqrt_mul_self (n : ℕ) : (Real.sqrt n)⁻¹ * (Real.sqrt n)⁻¹ = (n : ℝ)⁻¹ := by
  rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg n)]

lemma sum_smul_mul_smul (a b : Fin n → ℝ) :
    ∑ l, ((Real.sqrt n)⁻¹ • a) l * ((Real.sqrt n)⁻¹ • b) l = ip a b := by
  simp only [Pi.smul_apply, smul_eq_mul, ip]
  rw [div_eq_inv_mul, ← inv_sqrt_mul_self, mul_sum]
  exact sum_congr rfl fun l _ => by ring

lemma sum_smul_mul_div (a b : Fin n → ℝ) :
    (∑ l, ((Real.sqrt n)⁻¹ • a) l * b l) / Real.sqrt n = ip b a := by
  simp only [Pi.smul_apply, smul_eq_mul, ip]
  rw [div_eq_mul_inv, div_eq_inv_mul, ← inv_sqrt_mul_self, sum_mul, mul_sum]
  exact sum_congr rfl fun l _ => by ring

/-- q_kᵀ Π_(mat k) = q_kᵀ: the k-th direction is orthogonal to the earlier directions of its matrix. -/
lemma qd_piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (j : Fin n) :
    ∑ l, qd mat σ φ G k l * piPerp mat σ φ G (mat k) l j = qd mat σ φ G k j := by
  have h0 : ∑ l, qd mat σ φ G k l * ∑ s : Fin k,
      (if mat s = mat k then qd mat σ φ G s l * qd mat σ φ G s j else 0) = 0 := by
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun s _ => ?_
    by_cases hm : mat (s : ℕ) = mat k
    · simp only [hm, ite_true]
      rw [show ∑ l, qd mat σ φ G k l * (qd mat σ φ G s l * qd mat σ φ G s j)
          = (∑ l, qd mat σ φ G k l * qd mat σ φ G s l) * qd mat σ φ G s j by
        rw [sum_mul]; exact sum_congr rfl fun l _ => by ring]
      rw [qd, qd, sum_smul_mul_smul, (gs_orth mat (xin σ φ G) k s s.isLt hm).2, zero_mul]
    · simp [hm]
  simp only [piPerp, mul_sub, sum_sub_distrib, h0, sub_zero, mul_ite, mul_one, mul_zero,
    sum_ite_eq', mem_univ, ite_true]

/-- Σ_l (I − q qᵀ)_ml Π_(mat k)(l, j) = Π_(mat k)(m, j) − q_m q_j. -/
lemma projPerp_piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (m j : Fin n) :
    ∑ l, projPerp (qd mat σ φ G k) m l * piPerp mat σ φ G (mat k) l j
      = piPerp mat σ φ G (mat k) m j - qd mat σ φ G k m * qd mat σ φ G k j := by
  simp only [projPerp, sub_mul, sum_sub_distrib, ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]
  congr 1
  rw [← qd_piPerp mat σ φ G j, mul_sum]
  exact sum_congr rfl fun l _ => by ring

/-- The reconstruction, with W's component along q_k split off. -/
lemma reconWith_eq_split {k : ℕ} (G E : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) :
    reconWith mat σ φ G E W = splitRecon mat σ φ G E (rowMap (mat k) (qd mat σ φ G k) W)
      (restMap (mat k) (qd mat σ φ G k) W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  simp only [reconWith, splitRecon]
  by_cases hw : w = mat k
  · subst hw
    simp only [ite_true, restMap, rowMap, LinearMap.coe_mk, AddHom.coe_mk]
    rw [add_assoc]
    congr 1
    have h2 : ∑ l, (∑ m, W (mat k, i, m) * projPerp (qd mat σ φ G k) m l) * piPerp mat σ φ G (mat k) l j
        = ∑ m, W (mat k, i, m) * (piPerp mat σ φ G (mat k) m j - qd mat σ φ G k m * qd mat σ φ G k j) := by
      simp_rw [sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun m _ => ?_
      rw [← projPerp_piPerp, mul_sum]
      exact sum_congr rfl fun l _ => by ring
    rw [h2, sum_mul, ← sum_add_distrib]
    exact sum_congr rfl fun m _ => by ring
  · have hw' : ∀ l, restMap (mat k) (qd mat σ φ G k) W (w, i, l) = W (w, i, l) := by
      intro l
      simp [restMap, hw]
    simp only [hw, ite_false, add_zero, hw']

/-- Directions and projections at stage k + 1 after appending a coordinate. -/
lemma piPerp_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) (w : Fin M) (l j : Fin n) :
    piPerp mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) w l j
      = piPerp mat σ φ G w l j - (if mat k = w then qd mat σ φ G k l * qd mat σ φ G k j else 0) := by
  have : ∀ s : Fin k, qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd mat σ φ G s :=
    fun s => qd_snoc mat σ φ G z s.isLt.le
  simp only [piPerp, Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, this,
    qd_snoc mat σ φ G z le_rfl]
  ring

lemma resG_snocCol (k : ℕ) (E : Fin n → Fin k → ℝ) (e : Fin n → ℝ) :
    resG mat σ φ n (k + 1) (snocCol (E, e)) = fun i => Fin.snoc (α := fun _ => ℝ) (resG mat σ φ n k E i)
      ((∑ s : Fin k, cholRec mat (empGram σ φ (resG mat σ φ n k E)) k s * E i s)
        + cholRec mat (empGram σ φ (resG mat σ φ n k E)) k k * e i) := by
  funext i
  show Fin.snoc (α := fun _ => ℝ) (resG mat σ φ n k (initCol (snocCol (E, e))) i) _ = _
  rw [initCol_snocCol, Fin.sum_univ_castSucc]
  simp [snocCol]

/-- The reconstruction at stage k + 1 is the split reconstruction with the fresh column in place of W q_k. -/
lemma recon_snocCol (k : ℕ) (E : Fin n → Fin k → ℝ) (e : Fin n → ℝ) (W : Idx M n → ℝ) :
    recon mat σ φ (k + 1) (snocCol (E, e)) W
      = splitRecon mat σ φ (resG mat σ φ n k E) E e (restMap (mat k) (qd mat σ φ (resG mat σ φ n k E) k) W) := by
  unfold recon
  rw [resG_snocCol]
  set G := resG mat σ φ n k E
  funext c
  obtain ⟨w, i, j⟩ := c
  have hq : ∀ (z : Fin n → ℝ) (s : Fin k),
      qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd mat σ φ G s :=
    fun z s => qd_snoc mat σ φ G z s.isLt.le
  have hq' : ∀ (z : Fin n → ℝ), qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) k
      = qd mat σ φ G k := fun z => qd_snoc mat σ φ G z le_rfl
  simp only [reconWith, splitRecon, Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, snocCol,
    Fin.snoc_castSucc, Fin.snoc_last, piPerp_snoc mat σ φ G, hq, hq']
  by_cases hw : w = mat k
  · subst hw
    simp only [ite_true, restMap, LinearMap.coe_mk, AddHom.coe_mk]
    congr 1
    have h2 : ∑ l, (∑ m, W (mat k, i, m) * projPerp (qd mat σ φ G k) m l) * piPerp mat σ φ G (mat k) l j
        = ∑ m, W (mat k, i, m) * (piPerp mat σ φ G (mat k) m j - qd mat σ φ G k m * qd mat σ φ G k j) := by
      simp_rw [sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun m _ => ?_
      rw [← projPerp_piPerp, mul_sum]
      exact sum_congr rfl fun l _ => by ring
    rw [h2]
  · have hw' : ∀ l, restMap (mat k) (qd mat σ φ G k) W (w, i, l) = W (w, i, l) := by
      intro l
      simp [restMap, hw]
    simp only [Ne.symm hw, hw, ite_false, sub_zero, add_zero, hw']

/-- The new coordinate computed by the executed op on the reconstructed matrix. -/
lemma linear_recon (k : ℕ) (E : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) (i : Fin n) :
    Ops.linear (σ k / Real.sqrt n) (blk (recon mat σ φ k E W) (mat k))
        (fun j => φ k (resG mat σ φ n k E j)) i
      = (∑ s : Fin k, cholRec mat (empGram σ φ (resG mat σ φ n k E)) k s * E i s)
        + cholRec mat (empGram σ φ (resG mat σ φ n k E)) k k
          * rowMap (mat k) (qd mat σ φ (resG mat σ φ n k E) k) W i := by
  set G := resG mat σ φ n k E
  set x := xin σ φ G
  have hx : ∀ j, σ k * φ k (G j) = x k j := fun j => (inp_self σ φ k (G j)).symm
  have hch := gs_chol mat x k
  rw [← empGram_eq_ip] at hch
  rw [Ops.linear_apply]
  simp only [blk, recon, reconWith]
  -- move σ k / √n inside
  have h1 : (∑ j, ((∑ s : Fin k, if mat s = mat k then E i s * qd mat σ φ G s j else 0)
        + ∑ l, W (mat k, i, l) * piPerp mat σ φ G (mat k) l j) * φ k (G j)) * (σ k / Real.sqrt n)
      = (∑ s : Fin k, if mat s = mat k then E i s * ((∑ j, qd mat σ φ G s j * x k j) / Real.sqrt n) else 0)
        + ∑ l, W (mat k, i, l) * ((∑ j, piPerp mat σ φ G (mat k) l j * x k j) / Real.sqrt n) := by
    have hA : (∑ j, (∑ s : Fin k, if mat s = mat k then E i s * qd mat σ φ G s j else 0) * φ k (G j))
          * (σ k / Real.sqrt n)
        = ∑ s : Fin k, if mat s = mat k then E i s * ((∑ j, qd mat σ φ G s j * x k j) / Real.sqrt n)
          else 0 := by
      simp_rw [← hx, sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun s _ => ?_
      split_ifs
      · rw [sum_div, mul_sum]
        exact sum_congr rfl fun j _ => by ring
      · simp
    have hB : (∑ j, (∑ l, W (mat k, i, l) * piPerp mat σ φ G (mat k) l j) * φ k (G j)) * (σ k / Real.sqrt n)
        = ∑ l, W (mat k, i, l) * ((∑ j, piPerp mat σ φ G (mat k) l j * x k j) / Real.sqrt n) := by
      simp_rw [← hx, sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun l _ => ?_
      rw [sum_div, mul_sum]
      exact sum_congr rfl fun j _ => by ring
    rw [← hA, ← hB, ← add_mul, ← sum_add_distrib]
    congr 1
    exact sum_congr rfl fun j _ => add_mul _ _ _
  rw [h1]
  congr 1
  · refine sum_congr rfl fun s _ => ?_
    by_cases hm : mat (s : ℕ) = mat k
    · rw [if_pos hm, qd, sum_smul_mul_div, ← gsCoef_of_lt mat x s.isLt hm, hch.1 s s.isLt]
      ring
    · rw [if_neg hm, cholRec_lt_ne mat _ s.isLt hm, zero_mul]
  · -- Π x_k = res_k = nrm_k dir_k
    have hPi : ∀ l, ∑ j, piPerp mat σ φ G (mat k) l j * x k j = gsRes mat x k l := by
      intro l
      simp only [piPerp, sub_mul, sum_sub_distrib, ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ,
        ite_true, gsRes, Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      congr 1
      simp_rw [sum_mul]
      rw [sum_comm, sum_range (fun s => gsCoef mat x k s * gsDir mat x s l)]
      refine sum_congr rfl fun s _ => ?_
      by_cases hm : mat (s : ℕ) = mat k
      · simp only [hm, ite_true]
        rw [gsCoef_of_lt mat x s.isLt hm, ← sum_smul_mul_div (gsDir mat x s) (x k)]
        simp only [qd, Pi.smul_apply, smul_eq_mul]
        rw [div_eq_mul_inv, sum_mul, sum_mul]
        refine sum_congr rfl fun j _ => ?_
        ring
      · rw [gsCoef_of_ne mat x hm, zero_mul]
        simp [hm]
    simp_rw [hPi, gsRes_eq, Pi.smul_apply, smul_eq_mul, ← hch.2]
    simp only [rowMap, LinearMap.coe_mk, AddHom.coe_mk, qd, Pi.smul_apply, smul_eq_mul]
    rw [mul_sum]
    refine sum_congr rfl fun l _ => ?_
    rw [div_eq_mul_inv]
    ring

end Algebra

end TensorEngine.Programs
