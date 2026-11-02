/- CompleteP's output linearization diagnostic for one genuine SGD update of a two-matrix block. -/
import TensorEngine.Proofs.BlockDepthTwo.Gradient
import TensorEngine.Proofs.BlockDepthTwo.Network

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

lemma dot_self (x : Vec n) : dot x x = Stab.ms x := by
  simp only [dot, Stab.ms, sq]

lemma dot_add_right (x y z : Vec n) :
    dot x (fun i => y i + z i) = dot x y + dot x z := by
  simp [dot, mul_add, sum_add_distrib, add_div]

/-- The positive quadratic form in the first-order output change. -/
def descentMass (A B : Mat n) (x d : Vec n) : ℝ :=
  Stab.ms x * Stab.ms (mv (trans B) d) + Stab.ms (mv A x) * Stab.ms d

/-- The readout change with only the chosen block's parameter pair linearized. -/
def localSlope (a χ : ℝ) (A B : Mat n) (x d : Vec n) : ℝ :=
  dot d (fun i => tangentBranch a χ A B x d x i - branch A B x i)

/-- The nonlinear remainder when only the chosen block's parameters are updated. -/
def localRemainder (a χ : ℝ) (A B : Mat n) (x d : Vec n) : ℝ :=
  dot d (fun i => trainedBranch a χ A B x d x i - tangentBranch a χ A B x d x i)

/-- CompleteP's ratio for the network output and the subset consisting of the two matrices of one block.
    Multiplication of both changes by the nonzero residual multiplier cancels. -/
def localLazyRatio (a χ : ℝ) (A B : Mat n) (x d : Vec n) : ℝ :=
  |localRemainder a χ A B x d| / |localSlope a χ A B x d|

lemma descentMass_nonneg (A B : Mat n) (x d : Vec n) : 0 ≤ descentMass A B x d := by
  unfold descentMass
  exact add_nonneg (mul_nonneg (ms_nonneg' _) (ms_nonneg' _))
    (mul_nonneg (ms_nonneg' _) (ms_nonneg' _))

lemma descentMass_pos (A B : Mat n) (x d : Vec n)
    (hy : 0 < Stab.ms (mv A x)) (hd : 0 < Stab.ms d) : 0 < descentMass A B x d := by
  unfold descentMass
  exact add_pos_of_nonneg_of_pos (mul_nonneg (ms_nonneg' _) (ms_nonneg' _)) (mul_pos hy hd)

lemma localSlope_eq (a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    localSlope a χ A B x d = -a * χ * descentMass A B x d := by
  have he : (fun i => tangentBranch a χ A B x d x i - branch A B x i) =
      fun i => mv B (mv (deltaA a χ B x d) x) i + mv (deltaB a χ A x d) (mv A x) i := by
    funext i
    simp only [tangentBranch]
    ring
  unfold localSlope
  rw [he, dot_add_right, dot_mv_adjoint, deltaA, deltaB, mv_rank, mv_rank,
    dot_smul_right, dot_smul_right, dot_self, dot_self, dot_self, dot_self]
  unfold descentMass
  ring

lemma localRemainder_eq (a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    localRemainder a χ A B x d =
      a ^ 2 * χ ^ 2 * Stab.ms x * Stab.ms d * corr A B x d := by
  unfold localRemainder
  rw [trained_sub_tangent, dot_smul_right, dot_self, dot_self]
  ring

/-- Exact change of the readout when this block's two parameters are updated and the other blocks are fixed. -/
lemma localStep_decomp (c a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    dot d (block c (fun i j => A i j + deltaA a χ B x d i j)
      (fun i j => B i j + deltaB a χ A x d i j) x) - dot d (block c A B x) =
      c * localSlope a χ A B x d + c * localRemainder a χ A B x d := by
  rw [block_eq, block_eq]
  change dot d (fun i => x i + c * trainedBranch a χ A B x d x i) -
    dot d (fun i => x i + c * branch A B x i) = _
  rw [dot_add_right, dot_add_right, dot_smul_right, dot_smul_right]
  unfold localSlope localRemainder
  rw [← dot_sub_right, ← dot_sub_right]
  ring

/-- The residual multiplier cancels from CompleteP's ratio, provided it is nonzero. -/
lemma localStep_ratio (c a χ : ℝ) (A B : Mat n) (x d : Vec n) (hc : c ≠ 0) :
    |dot d (block c (fun i j => A i j + deltaA a χ B x d i j)
      (fun i j => B i j + deltaB a χ A x d i j) x) - dot d (block c A B x) -
        c * localSlope a χ A B x d| / |c * localSlope a χ A B x d| =
      localLazyRatio a χ A B x d := by
  rw [localStep_decomp]
  have h : c * localSlope a χ A B x d + c * localRemainder a χ A B x d -
      c * localSlope a χ A B x d = c * localRemainder a χ A B x d := by ring
  rw [h, abs_mul, abs_mul]
  exact mul_div_mul_left _ _ (abs_ne_zero.mpr hc)

/-- The actual network's change when just one block's two matrices take their SGD updates. -/
theorem netOut_localStep_decomp (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    let x := netX c A B u l
    let d := downstream c L A B v l
    netOut c L (vary A l (deltaA a χ (B l) x d) 1)
      (vary B l (deltaB a χ (A l) x d) 1) u v - netOut c L A B u v =
      c * localSlope a χ (A l) (B l) x d + c * localRemainder a χ (A l) (B l) x d := by
  dsimp only
  rw [netOut_varyAB c L A B u v hl]
  have hbase := netOut_varyAB c L A B u v hl
    (deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l))
    (deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) 0
  simp only [vary_zero, zero_mul, add_zero] at hbase
  rw [hbase]
  simpa only [one_mul] using localStep_decomp c a χ (A l) (B l)
    (netX c A B u l) (downstream c L A B v l)

/-- Along the chosen block pair's genuine SGD direction the full-network output is a quadratic polynomial. -/
lemma netOut_localStep_path (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (t : ℝ) :
    let x := netX c A B u l
    let d := downstream c L A B v l
    netOut c L (vary A l (deltaA a χ (B l) x d) t)
      (vary B l (deltaB a χ (A l) x d) t) u v = netOut c L A B u v +
      t * (c * localSlope a χ (A l) (B l) x d) +
      t ^ 2 * (c * localRemainder a χ (A l) (B l) x d) := by
  dsimp only
  have hA : vary A l (deltaA (t * a) χ (B l) (netX c A B u l) (downstream c L A B v l)) 1 =
      vary A l (deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l)) t := by
    ext k i j
    simp only [vary, deltaA, rank]
    split_ifs <;> ring
  have hB : vary B l (deltaB (t * a) χ (A l) (netX c A B u l) (downstream c L A B v l)) 1 =
      vary B l (deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) t := by
    ext k i j
    simp only [vary, deltaB, rank]
    split_ifs <;> ring
  have h := netOut_localStep_decomp c (t * a) χ L A B u v hl
  dsimp only at h
  rw [hA, hB, localSlope_eq, localRemainder_eq] at h
  rw [localSlope_eq, localRemainder_eq]
  nlinarith only [h]

/-- The denominator is the actual derivative of the network output in this parameter-subset direction. -/
theorem netOut_localStep_hasDerivAt (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    let x := netX c A B u l
    let d := downstream c L A B v l
    HasDerivAt (fun t => netOut c L (vary A l (deltaA a χ (B l) x d) t)
      (vary B l (deltaB a χ (A l) x d) t) u v)
      (c * localSlope a χ (A l) (B l) x d) 0 := by
  dsimp only
  have hpath : (fun t => netOut c L
      (vary A l (deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l)) t)
      (vary B l (deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) t) u v) =
      fun t => netOut c L A B u v +
        t * (c * localSlope a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l)) +
        t ^ 2 * (c * localRemainder a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l)) := by
    funext t
    exact netOut_localStep_path c a χ L A B u v hl t
  rw [hpath]
  have h₁ := ((hasDerivAt_id (0 : ℝ)).mul_const
    (c * localSlope a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l))).const_add
    (netOut c L A B u v)
  have h₂ := ((hasDerivAt_id (0 : ℝ)).pow 2).mul_const
    (c * localRemainder a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l))
  convert h₁.add h₂ using 1
  · rfl
  · norm_num

/-- CompleteP's exact output diagnostic, for a subset of parameters in the executed network. -/
theorem netOut_localStep_ratio (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (hc : c ≠ 0) :
    let x := netX c A B u l
    let d := downstream c L A B v l
    |netOut c L (vary A l (deltaA a χ (B l) x d) 1)
      (vary B l (deltaB a χ (A l) x d) 1) u v - netOut c L A B u v -
        c * localSlope a χ (A l) (B l) x d| / |c * localSlope a χ (A l) (B l) x d| =
      localLazyRatio a χ (A l) (B l) x d := by
  dsimp only
  rw [netOut_localStep_decomp c a χ L A B u v hl]
  have h : c * localSlope a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l) +
      c * localRemainder a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l) -
      c * localSlope a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l) =
      c * localRemainder a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l) := by ring
  rw [h, abs_mul, abs_mul]
  exact mul_div_mul_left _ _ (abs_ne_zero.mpr hc)

/-- Nonzero loss slope and a nondegenerate signal give a nonzero Taylor denominator. -/
lemma localSlope_ne_zero (a χ : ℝ) (A B : Mat n) (x d : Vec n)
    (ha : a ≠ 0) (hχ : χ ≠ 0) (hy : 0 < Stab.ms (mv A x)) (hd : 0 < Stab.ms d) :
    localSlope a χ A B x d ≠ 0 := by
  rw [localSlope_eq]
  exact mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr ha) hχ) (ne_of_gt (descentMass_pos A B x d hy hd))

/-- A nonzero local correlation makes the finite network's output genuinely nonlinear along this update. -/
lemma localRemainder_ne_zero (a χ : ℝ) (A B : Mat n) (x d : Vec n)
    (ha : a ≠ 0) (hχ : χ ≠ 0) (hx : 0 < Stab.ms x) (hd : 0 < Stab.ms d)
    (hcorr : corr A B x d ≠ 0) : localRemainder a χ A B x d ≠ 0 := by
  rw [localRemainder_eq]
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (pow_ne_zero 2 ha) (pow_ne_zero 2 hχ))
    (ne_of_gt hx)) (ne_of_gt hd)) hcorr

lemma nrm_residual_pos {c G : ℝ} (hsmall : |c| * G < 1) (x y : Vec n)
    (hy : nrm y ≤ G * nrm x) (hx : 0 < nrm x) :
    0 < nrm (fun i => x i + c * y i) := by
  have he : (fun i => (x i + c * y i) + (-c) * y i) = x := by funext i; ring
  have ht := nrm_add_le (fun i => x i + c * y i) (fun i => (-c) * y i)
  rw [he, nrm_smul, abs_neg] at ht
  have hm := mul_le_mul_of_nonneg_left hy (abs_nonneg c)
  have hp := mul_pos (sub_pos.mpr hsmall) hx
  nlinarith

/-- Residual factors smaller than the identity preserve nonzero backward signals on the operator event. -/
lemma nrm_netD_pos {c R : ℝ} (hR : 0 ≤ R) (hsmall : |c| * R ^ 2 < 1)
    (A B : ℕ → Mat n) (v : Vec n) (L : ℕ) (hv : 0 < nrm v)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ k ≤ L, 0 < nrm (netD c L A B v k) := by
  intro k
  induction k with
  | zero => intro _; exact hv
  | succ k ih =>
    intro hk
    change 0 < nrm (fun i => netD c L A B v k i + c *
      branch (trans (B (L - (k + 1)))) (trans (A (L - (k + 1)))) (netD c L A B v k) i)
    apply nrm_residual_pos hsmall
    · exact nrm_branch_le hR (Stab.opNormLe_transpose (hB _ (by omega)))
        (Stab.opNormLe_transpose (hA _ (by omega))) _
    · exact ih (by omega)

lemma localLazyRatio_eq (a χ : ℝ) (A B : Mat n) (x d : Vec n)
    (ha : a ≠ 0) (hχ : χ ≠ 0) :
    localLazyRatio a χ A B x d =
      |a * χ| * Stab.ms x * Stab.ms d * |corr A B x d| / descentMass A B x d := by
  unfold localLazyRatio
  rw [localRemainder_eq, localSlope_eq]
  simp only [abs_mul, abs_neg, abs_of_nonneg (sq_nonneg a), abs_of_nonneg (sq_nonneg χ),
    abs_of_nonneg (ms_nonneg' x), abs_of_nonneg (ms_nonneg' d),
    abs_of_nonneg (descentMass_nonneg A B x d)]
  have han : |a| ≠ 0 := abs_ne_zero.mpr ha
  have hχn : |χ| ≠ 0 := abs_ne_zero.mpr hχ
  rw [← sq_abs a, ← sq_abs χ]
  field_simp

/-- The two first-order terms have the same descent sign; either one lower-bounds their sum. -/
lemma localLazyRatio_le (a χ : ℝ) (A B : Mat n) (x d : Vec n)
    (ha : a ≠ 0) (hχ : χ ≠ 0) (hy : 0 < Stab.ms (mv A x)) (hd : 0 < Stab.ms d) :
    localLazyRatio a χ A B x d ≤ |a * χ| * Stab.ms x * |corr A B x d| / Stab.ms (mv A x) := by
  rw [localLazyRatio_eq a χ A B x d ha hχ]
  have hm := descentMass_pos A B x d hy hd
  apply (div_le_div_iff₀ hm hy).2
  have h : Stab.ms (mv A x) * Stab.ms d ≤ descentMass A B x d := by
    unfold descentMass
    exact le_add_of_nonneg_left (mul_nonneg (ms_nonneg' _) (ms_nonneg' _))
  have ht := mul_le_mul_of_nonneg_left h
    (show 0 ≤ |a * χ| * Stab.ms x * |corr A B x d| from
      mul_nonneg (mul_nonneg (abs_nonneg _) (ms_nonneg' _)) (abs_nonneg _))
  nlinarith only [ht]

/-- On a forward-norm event the output's lazy ratio is controlled solely by the Gaussian correlation. -/
lemma localLazyRatio_le_corr_of_mass (a χ K : ℝ) (A B : Mat n) (x d : Vec n)
    (ha : a ≠ 0) (hχ : χ ≠ 0) (hy : 0 < Stab.ms (mv A x)) (hd : 0 < Stab.ms d)
    (hxy : Stab.ms x ≤ K * Stab.ms (mv A x)) :
    localLazyRatio a χ A B x d ≤ K * |a * χ| * |corr A B x d| := by
  apply (localLazyRatio_le a χ A B x d ha hχ hy hd).trans
  apply (div_le_iff₀ hy).2
  have ht := mul_le_mul_of_nonneg_left hxy (mul_nonneg (abs_nonneg (a * χ)) (abs_nonneg (corr A B x d)))
  nlinarith only [ht]

/-- The same bound is total: a zero gradient or zero signal gives ratio zero under Lean's field convention. -/
lemma localLazyRatio_le_corr_total (a χ K : ℝ) (A B : Mat n) (x d : Vec n)
    (hK : 0 ≤ K) (hxy : Stab.ms x ≤ K * Stab.ms (mv A x)) :
    localLazyRatio a χ A B x d ≤ K * |a * χ| * |corr A B x d| := by
  have hz : 0 ≤ K * |a * χ| * |corr A B x d| := by positivity
  by_cases ha : a = 0
  · simp [localLazyRatio, localRemainder_eq, ha]
  by_cases hχ : χ = 0
  · simp [localLazyRatio, localRemainder_eq, hχ]
  by_cases hd : Stab.ms d = 0
  · simpa [localLazyRatio, localRemainder_eq, hd] using hz
  by_cases hy : Stab.ms (mv A x) = 0
  · have hx : Stab.ms x = 0 := le_antisymm (by simpa [hy] using hxy) (ms_nonneg' x)
    simpa [localLazyRatio, localRemainder_eq, hx] using hz
  exact localLazyRatio_le_corr_of_mass a χ K A B x d ha hχ
    (lt_of_le_of_ne (ms_nonneg' _) (Ne.symm hy)) (lt_of_le_of_ne (ms_nonneg' _) (Ne.symm hd)) hxy

/-- Squaring the positive Taylor denominator exhibits the angle cancellation at growing width. -/
lemma localLazyRatio_sq_angle (a χ : ℝ) (A B : Mat n) (x d : Vec n)
    (ha : a ≠ 0) (hχ : χ ≠ 0) (hy : 0 < Stab.ms (mv A x)) (hd : 0 < Stab.ms d) :
    4 * Stab.ms (mv A x) * Stab.ms (mv (trans B) d) * localLazyRatio a χ A B x d ^ 2 ≤
      a ^ 2 * χ ^ 2 * Stab.ms x * Stab.ms d * corr A B x d ^ 2 := by
  rw [localLazyRatio_eq a χ A B x d ha hχ, div_pow]
  have hm := descentMass_pos A B x d hy hd
  have hm2 := sq_pos_of_pos hm
  rw [← mul_div_assoc]
  apply (div_le_iff₀ hm2).2
  have ht := sq_nonneg (Stab.ms x * Stab.ms (mv (trans B) d) - Stab.ms (mv A x) * Stab.ms d)
  have hden : 4 * Stab.ms x * Stab.ms (mv A x) * Stab.ms d * Stab.ms (mv (trans B) d) ≤
      descentMass A B x d ^ 2 := by
    unfold descentMass
    nlinarith only [ht]
  have hfac : 0 ≤ a ^ 2 * χ ^ 2 * Stab.ms x * Stab.ms d * corr A B x d ^ 2 := by
    exact mul_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _))
      (ms_nonneg' _)) (ms_nonneg' _)) (sq_nonneg _)
  have hmul := mul_le_mul_of_nonneg_left hden hfac
  simp only [mul_pow, sq_abs] at *
  nlinarith only [hmul]

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.netOut_localStep_decomp
#print axioms TensorEngine.BlockDepthTwo.netOut_localStep_hasDerivAt
#print axioms TensorEngine.BlockDepthTwo.netOut_localStep_ratio
#print axioms TensorEngine.BlockDepthTwo.localSlope_ne_zero
#print axioms TensorEngine.BlockDepthTwo.localRemainder_ne_zero
#print axioms TensorEngine.BlockDepthTwo.localLazyRatio_le_corr_of_mass
#print axioms TensorEngine.BlockDepthTwo.localLazyRatio_le_corr_total
#print axioms TensorEngine.BlockDepthTwo.localLazyRatio_sq_angle
