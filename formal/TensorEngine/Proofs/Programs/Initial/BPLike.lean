/- BP-like programs with Gaussian input G-vars (`BPLikeV`): the encoding of `IV` is a `Programs.gvarsT` program
   that is `BPLike` with the readout inputs' fresh matrices as readout matrices (`bplike_enc`; √S inherits the
   block structure of S, `sqrt_block`), so its limit row map is linear (`zG_bplike`) and the limit row of the
   program with input G-vars is the affine Gaussian `zBP` (`zV_eq_zBP`, `zBP_affine`) with TP2's
   `eqn:extendedMuSigma` covariance (`cov_inputs`, `cov_cross`, `cov_gvars`). Transpose-free programs are `BPLikeV`
   with no readouts (`bplikeV_of_tr_false`). -/
import TensorEngine.Proofs.Programs.Degenerate.BPLike
import TensorEngine.Proofs.Programs.Degenerate.Kernel
import TensorEngine.Proofs.Programs.Initial.BPLikeDefs
import TensorEngine.Proofs.Programs.Initial.Limit
import TensorEngine.Proofs.Programs.Initial.Master

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.IV

open Limits (PseudoLipschitz)

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool)

/-- Transpose-free programs (TP1's NETSOR) are BP-like with no readouts: the flip is the identity. -/
theorem bplikeV_of_tr_false {K : ℕ} (htr : ∀ k, tr k = false) : BPLikeV tr φ (fun _ => false) K := by
  intro k _ u
  have h : flipB (oddV (fun _ : Fin d => false) tr) u = u := by
    funext c
    simp [flipB, oddV, htr]
  simp [h, htr]

/-! ### The encoding's matrices, orientations and readouts -/

lemma encMat_lt {k : ℕ} (hk : k < d) : encMat mat d k = Fin.natAdd M ⟨k, hk⟩ := by
  rw [encMat, dif_pos hk]
  rfl

lemma encMat_ge {k : ℕ} (hk : d ≤ k) : encMat mat d k = Fin.castAdd d (mat (k - d)) := by
  rw [encMat, dif_neg (by omega)]

lemma encTr_lt {k : ℕ} (hk : k < d) : encTr tr d k = false := by rw [encTr, if_pos hk]

lemma encTr_ge {k : ℕ} (hk : d ≤ k) : encTr tr d k = tr (k - d) := by rw [encTr, if_neg (by omega)]

lemma encSig_add (k : ℕ) : encSig σ d (d + k) = σ k := by
  rw [encSig, if_neg (by omega), Nat.add_sub_cancel_left]

lemma encRd_natAdd (i : Fin d) : encRd (M := M) ro (Fin.natAdd M i) = ro i := by
  unfold encRd
  rw [dif_pos (by simp)]
  congr 1
  ext
  simp

lemma encRd_castAdd (w : Fin M) : encRd ro (Fin.castAdd d w) = false := by
  have := w.isLt
  unfold encRd
  rw [dif_neg (by simp only [Fin.val_castAdd]; omega)]

/-- The encoding's odd G-vars are the readout inputs and the transposed uses. -/
lemma oddG_enc : oddG (encMat mat d) (encTr tr d) (encRd ro) = oddV ro tr := by
  funext s
  unfold oddG oddV
  by_cases hs : s < d
  · rw [dif_pos hs, encMat_lt mat hs, encRd_natAdd, encTr_lt tr hs, Bool.or_false]
  · rw [dif_neg hs, encMat_ge mat (by omega), encRd_castAdd, encTr_ge tr (by omega), Bool.false_or]

/-! ### Sign symmetry of the encoding -/

/-- √S is block diagonal for the readout partition when S is: it commutes with the sign matrix of the readouts. -/
lemma sqrt_block {S : Matrix (Fin d) (Fin d) ℝ} (hS : ∀ i j, ro i ≠ ro j → S i j = 0) :
    ∀ i j, ro i ≠ ro j → CFC.sqrt S i j = 0 := by
  have hpm : ∀ i j, ro i ≠ ro j → pm (ro i) = -pm (ro j) := fun i j h => by
    cases hi : ro i <;> cases hj : ro j <;> simp_all [pm]
  have hSD : S * diagonal (fun i => pm (ro i)) = diagonal (fun i => pm (ro i)) * S := by
    ext i j
    rw [mul_diagonal, diagonal_mul]
    by_cases h : ro i = ro j
    · rw [h, mul_comm]
    · rw [hS i j h, zero_mul, mul_zero]
  have hc : Commute (CFC.sqrt S) (diagonal fun i => pm (ro i)) := by
    rw [CFC.sqrt_eq_cfc]
    exact Commute.cfc_nnreal hSD _
  intro i j h
  have e := congrFun (congrFun hc.eq i) j
  rw [mul_diagonal, diagonal_mul, hpm i j h] at e
  have hne : pm (ro j) ≠ 0 := by cases ro j <;> norm_num [pm]
  have h2 : CFC.sqrt S i j * (2 * pm (ro j)) = 0 := by linear_combination e
  exact (mul_eq_zero.1 h2).resolve_right (mul_ne_zero two_ne_zero hne)

variable {A ro} in
/-- Negating the readout inputs and the transposed uses commutes with reading the row (μ + A ξ, g). -/
lemma encRow_flip (hμ : ∀ i, ro i = true → μ i = 0) (hA : ∀ i j, ro i ≠ ro j → A i j = 0) {a : ℕ}
    (u : Fin a → ℝ) (k : ℕ) :
    encRow μ A (flipB (oddV ro tr) u) k = flipB (oddV ro tr) (encRow μ A u k) := by
  funext c
  rw [flipB_apply]
  unfold encRow
  by_cases hc : (c : ℕ) < d
  · have hoc : oddV ro tr c = ro ⟨c, hc⟩ := by simp only [oddV, dif_pos hc]
    simp only [dif_pos hc, eg_flipB, hoc, mul_add, mul_sum]
    congr 1
    · cases h : ro ⟨c, hc⟩
      · simp [pm]
      · simp [pm, hμ _ h]
    · refine sum_congr rfl fun l _ => ?_
      have hol : oddV ro tr l = ro l := by simp [oddV]
      rw [hol]
      by_cases h : ro ⟨c, hc⟩ = ro l
      · rw [h]
        ring
      · rw [hA _ _ h]
        ring
  · simp only [dif_neg hc, eg_flipB]

lemma encPhiP_add (k : ℕ) (u : Fin (d + k) → ℝ) : encPhiP μ A φ (d + k) u = φ k (encRow μ A u k) := by
  unfold encPhiP
  rw [if_pos (Nat.le_add_right d k)]
  have h := Nat.add_sub_cancel_left (n := d) (m := k)
  generalize d + k - d = x at h ⊢
  subst h
  rfl

variable {μ A ro} in
/-- **The encoding is `BPLike`**, the readout inputs' fresh matrices being the readout matrices. -/
theorem bplike_enc {K : ℕ} (hμ : ∀ i, ro i = true → μ i = 0) (hA : ∀ i j, ro i ≠ ro j → A i j = 0)
    (hBP : BPLikeV tr φ ro K) : BPLike (encMat mat d) (encTr tr d) (encPhiP μ A φ) (encRd ro) (d + K) := by
  intro k hk
  rw [oddG_enc]
  by_cases hkd : k < d
  · refine ⟨fun _ => encTr_lt tr hkd, fun u => ?_⟩
    simp [encPhiP, show ¬ d ≤ k by omega, encTr_lt tr hkd]
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (not_lt.1 hkd)
    refine ⟨fun h => ?_, fun u => ?_⟩
    · rw [encMat_ge mat (Nat.le_add_right d j), encRd_castAdd] at h
      exact absurd h Bool.false_ne_true
    · rw [encPhiP_add, encPhiP_add, encRow_flip tr μ hμ hA, hBP j (by omega), encTr_ge tr (Nat.le_add_right d j),
        Nat.add_sub_cancel_left]

/-! ### Regularity -/

lemma pl_encPhiP (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (a : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (encPhiP μ A φ a) L p := by
  by_cases h : d ≤ a
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
    obtain ⟨L, p, hL⟩ := hφ k
    obtain ⟨L', p', h'⟩ := pl_test_enc μ A hL
    rw [show encPhiP μ A φ (d + k) = fun w => φ k (encRow μ A w k) from funext (encPhiP_add φ μ A k)]
    exact ⟨L', p', h'⟩
  · refine ⟨0, 0, fun u v => ?_⟩
    simp [encPhiP, if_neg h]

lemma jointPLV_liftV (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) : JointPLV (liftV φ) := by
  intro k
  obtain ⟨L, p, h⟩ := hφ k
  have : GenX.Plx fun w : Fin (k + (d + k)) → ℝ => φ k (fun c => w (Fin.natAdd k c)) :=
    LocPL.comp_pl h (F := fun c _ w => w (Fin.natAdd k c)) fun c => GenX.plx_coord _
  exact this.pl

lemma jointPLV_zeroV : JointPLV (zeroV (d := d)) := fun _ => ⟨0, 0, fun u v => by simp [zeroV]⟩

lemma momentFreeV_liftV : MomentFreeV (liftV φ) := fun _ _ _ _ => rfl

/-! ### The limit row -/

lemma encPhi_liftV : encPhi μ A (liftV φ) = phiMF (encPhiP μ A φ) := rfl

lemma encPsi_zeroV : encPsi μ A (zeroV (d := d)) = psi0 := by
  funext a m u
  unfold encPsi psi0 zeroV
  split_ifs <;> rfl

variable {μ A ro}

/-- The encoding's limit row map of the program with input G-vars is the linear map of `zBP`. -/
lemma zG_enc_eq (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ}
    (hE : BPLike (encMat mat d) (encTr tr d) (encPhiP μ A φ) (encRd ro) (d + K)) (ξ : Fin (d + K) → ℝ) :
    GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (liftV φ)) (d + K)
      (thetaV mat tr σ (liftV φ) zeroV μ A K (d + K)) ξ
      = mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ := by
  have hz := zG_bplike (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ A φ) (encRd ro)
    (pl_encPhiP φ μ A hφ) hE ξ
  rw [zG_eq_genX] at hz
  unfold thetaV
  rw [encPhi_liftV, encPsi_zeroV, hz]

/-- **The limit row is `zBP`**: TP IV's limit row of the program with input G-vars, for a BP-like program. -/
theorem zV_eq_zBP (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ}
    (hE : BPLike (encMat mat d) (encTr tr d) (encPhiP μ A φ) (encRd ro) (d + K)) (ξ : Fin (d + K) → ℝ) :
    zV mat tr σ (liftV φ) zeroV μ A K ξ = zBP mat tr σ φ μ A K ξ := by
  unfold zV zBP
  rw [zG_enc_eq mat tr σ φ hφ hE]

/-- The first d coordinates of the linear limit map are ξ. -/
lemma mv_enc_init (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ}
    (hE : BPLike (encMat mat d) (encTr tr d) (encPhiP μ A φ) (encRd ro) (d + K)) (ξ : Fin (d + K) → ℝ)
    (i : Fin d) :
    mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ (Fin.castAdd K i)
      = ξ (Fin.castAdd K i) := by
  rw [← zG_enc_eq mat tr σ φ hφ hE]
  exact zG_enc_init mat tr σ (liftV φ) zeroV μ A K (d + K) ξ (Fin.castAdd K i) (by simp)

variable (μ A)

lemma zBP_castAdd {K : ℕ} (ξ : Fin (d + K) → ℝ) (i : Fin d) :
    zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) = μ i + ∑ l, A i l
      * mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ (Fin.castAdd K l) := by
  simp only [zBP, encRow, Fin.val_castAdd, i.isLt, ↓reduceDIte, Fin.eta]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [eg, dif_pos (by omega)]
  rfl

lemma zBP_natAdd {K : ℕ} (ξ : Fin (d + K) → ℝ) (t : Fin K) :
    zBP mat tr σ φ μ A K ξ (Fin.natAdd d t)
      = mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ (Fin.natAdd d t) := by
  unfold zBP encRow
  rw [dif_neg (not_lt.2 (by simp)), eg, dif_pos (Fin.natAdd d t).isLt]

/-- **The limit row is Gaussian**: an affine image of ξ ~ N(0, I) with mean (μ, 0). -/
theorem zBP_affine (K : ℕ) :
    ∃ B : Fin (d + K) → Fin (d + K) → ℝ, ∀ ξ, zBP mat tr σ φ μ A K ξ = Fin.append μ 0 + mv B ξ := by
  set Lm := limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)
  refine ⟨fun a c => if h : (a : ℕ) < d then ∑ l, A ⟨a, h⟩ l * Lm (Fin.castAdd K l) c else Lm a c,
    fun ξ => funext fun a => ?_⟩
  refine Fin.addCases (fun i => ?_) (fun t => ?_) a
  · rw [zBP_castAdd, Pi.add_apply, Fin.append_left]
    congr 1
    simp only [mv, Fin.val_castAdd, i.isLt, ↓reduceDIte, Fin.eta, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun c _ => sum_congr rfl fun l _ => by ring
  · have h : ¬ (d + (t : ℕ) < d) := by omega
    rw [zBP_natAdd, Pi.add_apply, Fin.append_right, Pi.zero_apply, zero_add]
    simp only [mv, Fin.val_natAdd, h, ↓reduceDIte]
    rfl

/-! ### The covariance -/

lemma integrable_mv_mul {k : ℕ} (L : Fin k → Fin k → ℝ) (a b : Fin k) :
    Integrable (fun ξ => mv L ξ a * mv L ξ b) (stdPi k) := by
  have hint : ∀ s t : Fin k, Integrable (fun ξ : Fin k → ℝ => ξ s * ξ t) (stdPi k) := fun s t => by
    rw [← stdG_fin]
    exact (memLp_coord s).integrable_mul (memLp_coord t)
  have e : (fun ξ => mv L ξ a * mv L ξ b) = fun ξ => ∑ s, ∑ t, (L a s * L b t) * (ξ s * ξ t) := by
    funext ξ
    simp only [mv]
    rw [sum_mul_sum]
    exact sum_congr rfl fun s _ => sum_congr rfl fun t _ => by ring
  rw [e]
  exact integrable_finsetSum _ fun s _ => integrable_finsetSum _ fun t _ => (hint s t).const_mul _

lemma integral_sum_mul {k : ℕ} {ι : Type*} [Fintype ι] (a : ι → ℝ) (X : ι → (Fin k → ℝ) → ℝ)
    (Y : (Fin k → ℝ) → ℝ) (h : ∀ l, Integrable (fun ξ => X l ξ * Y ξ) (stdPi k)) :
    ∫ ξ, (∑ l, a l * X l ξ) * Y ξ ∂(stdPi k) = ∑ l, a l * ∫ ξ, X l ξ * Y ξ ∂(stdPi k) := by
  simp only [sum_mul, mul_assoc]
  rw [integral_finsetSum _ fun l _ => (h l).const_mul _]
  exact sum_congr rfl fun l _ => integral_const_mul _ _

lemma integral_sum_mul_sum {k : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ] (a : ι → ℝ) (b : κ → ℝ)
    (X : ι → (Fin k → ℝ) → ℝ) (Y : κ → (Fin k → ℝ) → ℝ)
    (h : ∀ l m, Integrable (fun ξ => X l ξ * Y m ξ) (stdPi k)) :
    ∫ ξ, (∑ l, a l * X l ξ) * (∑ m, b m * Y m ξ) ∂(stdPi k)
      = ∑ l, ∑ m, a l * b m * ∫ ξ, X l ξ * Y m ξ ∂(stdPi k) := by
  have e : ∀ ξ, (∑ l, a l * X l ξ) * (∑ m, b m * Y m ξ) = ∑ l, ∑ m, a l * b m * (X l ξ * Y m ξ) := fun ξ => by
    rw [sum_mul_sum]
    exact sum_congr rfl fun l _ => sum_congr rfl fun m _ => by ring
  simp only [e]
  rw [integral_finsetSum _ fun l _ => integrable_finsetSum _ fun m _ => (h l m).const_mul _]
  refine sum_congr rfl fun l _ => ?_
  rw [integral_finsetSum _ fun m _ => (h l m).const_mul _]
  exact sum_congr rfl fun m _ => integral_const_mul _ _

/-- The restriction of the row (μ + A ξ, g) to its first d + b coordinates. -/
lemma encRow_castLE {K b : ℕ} (u : Fin (d + K) → ℝ) (h : d + b ≤ d + K) :
    encRow μ A (fun i : Fin (d + b) => u (Fin.castLE h i)) b = fun c => encRow μ A u K (Fin.castLE h c) := by
  have heg : ∀ j : ℕ, j < d + b → eg (fun i : Fin (d + b) => u (Fin.castLE h i)) j = eg u j := fun j hj => by
    rw [eg, eg, dif_pos hj, dif_pos (by omega)]
    rfl
  funext c
  unfold encRow
  by_cases hc : (c : ℕ) < d
  · rw [dif_pos hc, dif_pos (by simpa using hc)]
    congr 1
    refine sum_congr rfl fun l _ => ?_
    rw [heg l (by omega)]
    rfl
  · rw [dif_neg hc, dif_neg (by simpa using hc), heg c c.isLt]
    rfl

variable {μ A}

/-- The input G-vars have covariance A Aᵀ. -/
theorem cov_inputs (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ}
    (hE : BPLike (encMat mat d) (encTr tr d) (encPhiP μ A φ) (encRd ro) (d + K)) (i j : Fin d) :
    ∫ ξ, (zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) - μ i) * (zBP mat tr σ φ μ A K ξ (Fin.castAdd K j) - μ j)
      ∂(stdPi (d + K)) = ∑ l, A i l * A j l := by
  have hrow : ∀ ξ (i : Fin d), zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) - μ i
      = ∑ l, A i l * ξ (Fin.castAdd K l) := fun ξ i => by
    rw [zBP_castAdd, add_sub_cancel_left]
    exact sum_congr rfl fun l _ => by rw [mv_enc_init mat tr σ φ hφ hE]
  have h := integral_sum_mul_sum (A i) (A j) (fun l (ξ : Fin (d + K) → ℝ) => ξ (Fin.castAdd K l))
    (fun m ξ => ξ (Fin.castAdd K m)) fun l m => by
      rw [← stdG_fin]
      exact (memLp_coord _).integrable_mul (memLp_coord _)
  beta_reduce at h
  simp only [hrow, h, integral_coord_mul, Fin.castAdd_inj, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ,
    ite_true]

/-- The input G-vars are uncorrelated with (hence, jointly Gaussian, independent of) the matmul G-vars. -/
theorem cov_cross (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ} (i : Fin d) (t : Fin K) :
    ∫ ξ, (zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) - μ i) * zBP mat tr σ φ μ A K ξ (Fin.natAdd d t)
      ∂(stdPi (d + K)) = 0 := by
  have hrow : ∀ ξ, zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) - μ i = ∑ l, A i l
      * mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ (Fin.castAdd K l) :=
    fun ξ => by rw [zBP_castAdd, add_sub_cancel_left]
  have h := integral_sum_mul (A i)
    (fun l ξ => mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ
      (Fin.castAdd K l))
    (fun ξ => mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ
      (Fin.natAdd d t)) fun l => integrable_mv_mul _ _ _
  beta_reduce at h
  simp only [hrow, zBP_natAdd, h]
  refine sum_eq_zero fun l _ => ?_
  rw [limit_kernel_free (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (pl_encPhiP φ μ A hφ) (d + K),
    if_neg (cls_fresh_ne mat tr (s := (Fin.castAdd K l : Fin (d + K))) (k := (Fin.natAdd d t : Fin (d + K)))
      (by simp) (by simp)), mul_zero]

/-- The matmul G-vars: E Z_s Z_t = σ_s σ_t E φ_s φ_t for uses of one matrix in one orientation, else 0. -/
theorem cov_gvars (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ} (s t : Fin K) :
    ∫ ξ, zBP mat tr σ φ μ A K ξ (Fin.natAdd d s) * zBP mat tr σ φ μ A K ξ (Fin.natAdd d t) ∂(stdPi (d + K))
      = if mat s = mat t ∧ tr s = tr t then σ s * σ t
        * ∫ ξ, φ s (fun c => zBP mat tr σ φ μ A K ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le d) c))
          * φ t (fun c => zBP mat tr σ φ μ A K ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le d) c))
          ∂(stdPi (d + K)) else 0 := by
  have hcls : cls (encMat mat d) (encTr tr d) (Fin.natAdd d s : Fin (d + K))
      = cls (encMat mat d) (encTr tr d) (Fin.natAdd d t : Fin (d + K)) ↔ mat s = mat t ∧ tr s = tr t := by
    rw [cls_eq_iff]
    simp only [Fin.val_natAdd, encMat_ge mat (Nat.le_add_right d _), encTr_ge tr (Nat.le_add_right d _),
      Nat.add_sub_cancel_left, Fin.castAdd_inj]
  simp only [zBP_natAdd]
  rw [limit_kernel_free (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (pl_encPhiP φ μ A hφ) (d + K)]
  by_cases hst : mat s = mat t ∧ tr s = tr t
  · rw [if_pos (hcls.2 hst), if_pos hst, limGram, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
    simp only [inp, Fin.val_natAdd, dif_pos (Nat.add_le_add_left s.isLt.le d),
      dif_pos (Nat.add_le_add_left t.isLt.le d), encSig_add, encPhiP_add, encRow_castLE, zBP]
    ring
  · rw [if_neg (mt hcls.1 hst), if_neg hst]

end TensorEngine.Programs.IV
