/- The hat bridge (P479 Lemma 2*, piece b): on a reusable prefix without zero pivots the population row is the triangular
   image Ψ of Yang's Gaussian hats Ẑ = L ξ ~ N(0, L Lᵀ), Z_k = Ẑ_k + γ_k Σ_t κ_{k,t} x_t(Z_<k), κ_{k,t} = E[Y_t x_k],
   Y = Σ⁻¹ Ẑ the Cameron–Martin dual of the hats before k. -/
import TensorEngine.Proofs.DyckTracking.Regression
import TensorEngine.Proofs.Gaussian.CameronMartin
import TensorEngine.Proofs.Programs.Measurable.IdentifyAdjoint
import TensorEngine.Proofs.Programs.Measurable.PolyClass

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (restrRow measurable_restrRow stdPi_map_restr eg_fin)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k m : ℕ} (U : Usage C M) (n : PosProfile C)

/-- The frozen gates at the moving population scales. -/
abbrev frz : (a : ℕ) → Row a → ℝ := U.skeleton.freeze (moving U n)

/-- The population Cholesky factor of the first k inputs: the hats are Ẑ = L ξ. -/
abbrev cholAt (k : ℕ) : ℕ → ℕ → ℝ :=
  cholStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ k

/-- The first k rows of the limit row as a map of ξ ~ N(0, I_k). -/
abbrev rowAt (k : ℕ) := zRow U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ k

/-- The hat Ẑ_j of the first-k hat vector. -/
abbrev hatAt (k j : ℕ) := zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ k j

/-- The input x_t read on the first-k row of ξ. -/
abbrev xAt (k t : ℕ) := xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ k t

/-- The input x_t read on a row of length k. -/
abbrev inpAt (k t : ℕ) := inp (moving U n).σ (frz U n) k t

/-- The hat matrix L over the first k instructions. -/
def hatMat (k : ℕ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun a s => cholAt U n k a s

/-- The hat law N(0, L Lᵀ). -/
abbrev hatLaw (k : ℕ) := CameronMartin.gaussLaw (hatMat U n k)

/-- The dual coordinate Y_t = (Σ⁻¹ Ẑ)_t of the first k hats. -/
abbrev dualAt (k : ℕ) (t : Fin k) : (Fin k → ℝ) → ℝ := CameronMartin.dual (hatMat U n k) t

/-- Yang's κ_{k,t} = E[Y_t x_k] over the hats before k. -/
def yang (k : ℕ) (t : Fin k) : ℝ :=
  ∫ ξ, dualAt U n k t (hatMat U n k *ᵥ ξ) * xAt U n k k ξ ∂stdPi k

/-- The Yang link γ_k κ_{k,t} from the earlier opposite use t to k. -/
def yangLink (k : ℕ) (t : Fin k) : ℝ :=
  if cls U.skeleton.mat U.skeleton.tr t = oppClass U.skeleton.mat U.skeleton.tr k then (moving U n).γ k * yang U n k t
  else 0

/-- The triangular map Ψ from hats to rows. -/
def rowOf : (k : ℕ) → (Fin k → ℝ) → Fin k → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 => fun z => Fin.snoc (α := fun _ => ℝ) (rowOf k (Fin.init z))
      (z (Fin.last k) + ∑ t : Fin k, yangLink U n k t * inpAt U n k t (rowOf k (Fin.init z)))

/-- The inverse of Ψ: Ẑ(z) = z − Ż(z). -/
def hatOf (k : ℕ) (z : Fin k → ℝ) (j : Fin k) : ℝ :=
  z j - ∑ t : Fin j, yangLink U n j t * inpAt U n k t z

/-! ### Gates clipped at K -/

/-- The frozen gates before K and zero after: Borel and polynomially bounded at every index. -/
private def clip (K : ℕ) (a : ℕ) : Row a → ℝ := fun u => if a < K then frz U n a u else 0

variable {U n}

private lemma clip_of_lt {a : ℕ} (ha : a < K) : clip U n K a = frz U n a := funext fun _ => if_pos ha

private lemma clip_of_ge {a : ℕ} (ha : ¬ a < K) : clip U n K a = fun _ => 0 := funext fun _ => if_neg ha

private lemma lawAt_eq_limLaw (k : ℕ) :
    lawAt U n k = limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ k :=
  pop_law_of_frozen U.skeleton (moving U n) (frz U n) fun _ _ => rfl

private lemma limLaw_clip (hk : k ≤ K) :
    limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k = lawAt U n k :=
  (pop_law_of_frozen U.skeleton (moving U n) (clip U n K) fun _ hj => clip_of_lt (hj.trans_le hk)).symm

private lemma inp_clip (j : ℕ) {a : ℕ} (ha : a < K) :
    inp (moving U n).σ (clip U n K) j a = inp (moving U n).σ (frz U n) j a := by
  funext u
  unfold inp
  split_ifs
  · rw [clip_of_lt ha]
  · rfl

private lemma inp_clip_stage (hk : k < K) :
    inp (moving U n).σ (clip U n K) k = inp (moving U n).σ (frz U n) k := by
  funext a
  by_cases ha : a ≤ k
  · exact inp_clip k (ha.trans_lt hk)
  · funext u
    simp only [inp, dif_neg ha]

private lemma popGram_clip (hk : k < K) :
    popGram (moving U n).σ (clip U n K)
        (limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k) =
      popGram (moving U n).σ (frz U n) (lawAt U n k) := by
  rw [limLaw_clip hk.le]
  funext a b
  simp only [popGram, inp_clip_stage hk]

private lemma retained_clip (hk : k < K) (w : Fin (2 * M)) :
    retained U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K)
        (limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k) w =
      retained U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (lawAt U n k) w := by
  simp only [retained, popGram_clip hk]

private lemma cStar_clip (hk : k < K) :
    cStar U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K)
        (limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k) =
      cStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (lawAt U n k) := by
  simp only [cStar, retained_clip hk, popGram_clip hk]

private lemma stepRow_clip (hk : k < K) :
    stepRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ
        (limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k) =
      stepRow U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ
        (limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (moving U n).γ k) := by
  rw [limLaw_clip hk.le, lawAt_eq_limLaw]
  exact stepRow_congr_inp _ (inp_clip_stage hk)

private lemma zRow_clip {m : ℕ} (hm : m ≤ K) :
    zRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m = rowAt U n m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    funext ξ
    simp only [rowAt, zRow]
    rw [stepRow_clip (Nat.lt_of_succ_le hm), ih (Nat.le_of_succ_le hm)]

private lemma cholStar_clip {m : ℕ} (hm : m ≤ K) {a : ℕ} (ha : a < m) (s : ℕ) :
    cholStar U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m a s = cholAt U n m a s := by
  refine cholRec_congr _ a (fun c d hc hd => ?_) s
  rw [limLaw_clip hm, ← lawAt_eq_limLaw]
  simp only [popGram]
  rw [inp_clip m (hc.trans_lt (ha.trans_le hm)), inp_clip m (hd.trans_lt (ha.trans_le hm))]

private lemma zHat_clip {m : ℕ} (hm : m ≤ K) {j : ℕ} (hj : j < m) :
    zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m j = hatAt U n m j :=
  funext fun ξ => sum_congr rfl fun s _ => congrArg (· * ξ s) (cholStar_clip hm hj s)

private lemma xRow_clip {m : ℕ} (hm : m ≤ K) {t : ℕ} (ht : t < K) :
    xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m t = xAt U n m t := by
  funext ξ
  simp only [xAt, xRow]
  rw [zRow_clip hm, inp_clip m ht]

/-! ### Bridge facts from the reusable prefix -/

section Reusable

variable (h : Reusable U K)
include h

private lemma measurable_clip (a : ℕ) : Measurable (clip U n K a) := by
  by_cases ha : a < K
  · rw [clip_of_lt ha]
    change Measurable (U.skeleton.freeze (moving U n) a)
    rw [moment_free_freeze]
    exact h.regular.1 a ha
  · rw [clip_of_ge ha]
    exact measurable_const

private lemma polyBounded_clip (a : ℕ) : PolyBounded (clip U n K a) := by
  by_cases ha : a < K
  · rw [clip_of_lt ha]
    exact h.growth n a ha
  · rw [clip_of_ge ha]
    exact PolyBounded.const 0

private lemma testClass : TestClass U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ
    (fun _ => PolyBounded) :=
  polyClass (measurable_clip h) (polyBounded_clip h)

omit h in
private lemma gamma_cls {a b : ℕ} (hab : cls U.skeleton.mat U.skeleton.tr a = cls U.skeleton.mat U.skeleton.tr b) :
    (moving U n).γ a = (moving U n).γ b := by
  obtain ⟨hm, ht⟩ := (cls_eq_iff U.skeleton.mat U.skeleton.tr).1 hab
  change U.edgeRatio a n = U.edgeRatio b n
  simp only [Usage.edgeRatio, inputClass_eq, outputClass_eq, hm, ht]

/-- Rows of the stage-k Cholesky factor are rows of the stage-j one. -/
private lemma cholAt_eq_stage (hk : k ≤ K) {j : ℕ} (hj : j < K) (hjk : j ≤ k) (s : ℕ) :
    cholAt U n k j s = cholRec (cls U.skeleton.mat U.skeleton.tr)
      (popGram (moving U n).σ (frz U n) (lawAt U n j)) j s := by
  unfold cholAt cholStar
  rw [← lawAt_eq_limLaw]
  exact cholRec_congr _ j (fun c d hc hd => (scaled_population_gram_stage h.borel hjk hk hj hc hd).symm) s

private lemma cholAt_diag_sq (hk : k ≤ K) {j : ℕ} (hj : j < k) : cholAt U n k j j ^ 2 = pivot U n j := by
  have hjK : j < K := hj.trans_le hk
  rw [cholAt_eq_stage h hk hjK hj.le j]
  exact (qStar_eq_cholRec_sq (population_inp_memLp h.borel (h.growth n) hjK)).symm

private lemma cholAt_diag_eq (hk : k < K) : cholAt U n (k + 1) k k = √(pivot U n k) := by
  have hpiv : pivot U n k = cholRec (cls U.skeleton.mat U.skeleton.tr)
      (popGram (moving U n).σ (frz U n) (lawAt U n k)) k k ^ 2 :=
    qStar_eq_cholRec_sq (population_inp_memLp h.borel (h.growth n) hk)
  rw [cholAt_eq_stage h (Nat.succ_le_of_lt hk) hk (Nat.le_succ k) k, hpiv,
    Real.sqrt_sq (by rw [cholRec_diag]; exact Real.sqrt_nonneg _)]

private lemma measurable_xAt (hk : k ≤ K) {t : ℕ} (ht : t < K) : Measurable (xAt U n k t) := by
  rw [← xRow_clip hk ht]
  exact (measurable_inp (measurable_clip h) k t).comp (measurable_zRow (mat := U.skeleton.mat)
    (tr := U.skeleton.tr) (σ := (moving U n).σ) (θ := (moving U n).γ) (measurable_clip h) k)

private lemma integrable_hat_mul (hk : k < K) (j : Fin k) :
    Integrable (fun ξ => hatAt U n k j ξ * xAt U n k k ξ) (stdPi k) := by
  have hT := testClass (n := n) h
  have hmem := (memLp_l2Fun (hatL U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k j)).integrable_mul
    (memLp_l2Fun (xL U.skeleton.mat U.skeleton.tr (moving U n).σ (moving U n).γ (measurable_clip h) hT k k))
  refine Integrable.congr hmem (ae_of_all _ fun ξ => ?_)
  change zHat _ _ _ _ _ k j ξ * xRow _ _ _ _ _ k k ξ = _
  rw [zHat_clip hk.le j.isLt, xRow_clip hk.le hk]

end Reusable

/-! ### The hat factor is invertible without zero pivots -/

private lemma cholAt_gt {a s : ℕ} (h : a < s) : cholAt U n k a s = 0 := cholStar_gt h

private lemma cholAt_of_ne {a s : ℕ}
    (h : cls U.skeleton.mat U.skeleton.tr s ≠ cls U.skeleton.mat U.skeleton.tr a) : cholAt U n k a s = 0 :=
  cholStar_of_ne h

theorem cholAt_det_unit (h : Reusable U K) (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j) :
    IsUnit (hatMat U n k).det := by
  have hlow : (hatMat U n k).IsLowerTriangular := fun i j hij => cholAt_gt (OrderDual.toDual_lt_toDual.1 hij)
  rw [Matrix.det_of_isLowerTriangular _ hlow]
  refine IsUnit.mk0 _ (Finset.prod_ne_zero_iff.2 fun i _ => ?_)
  have hsq := cholAt_diag_sq (n := n) h hk i.isLt
  intro h0
  have : cholAt U n k i i = 0 := h0
  rw [this] at hsq
  exact (hp i i.isLt).ne' (by simpa using hsq.symm)

/-- Hats of different classes are uncorrelated. -/
lemma hatCov_eq_zero {i j : Fin k}
    (hne : cls U.skeleton.mat U.skeleton.tr i ≠ cls U.skeleton.mat U.skeleton.tr j) :
    (hatMat U n k * (hatMat U n k)ᵀ) i j = 0 := by
  rw [Matrix.mul_apply]
  refine sum_eq_zero fun s _ => ?_
  simp only [Matrix.transpose_apply, hatMat, Matrix.of_apply]
  by_cases hs : cls U.skeleton.mat U.skeleton.tr s = cls U.skeleton.mat U.skeleton.tr i
  · have h0 : cholAt U n k j s = 0 := cholAt_of_ne fun e => hne (hs.symm.trans e)
    rw [h0, mul_zero]
  · have h0 : cholAt U n k i s = 0 := cholAt_of_ne hs
    rw [h0, zero_mul]

/-- The dual coordinate Y_t reads only the hats of t's class. -/
theorem dual_block (hdet : IsUnit (hatMat U n k).det) (t : Fin k) {z z' : Fin k → ℝ}
    (hz : ∀ j : Fin k, cls U.skeleton.mat U.skeleton.tr j = cls U.skeleton.mat U.skeleton.tr t → z j = z' j) :
    dualAt U n k t z = dualAt U n k t z' := by
  set S := hatMat U n k * (hatMat U n k)ᵀ with hSdef
  have hS : IsUnit S.det := by
    rw [hSdef, Matrix.det_mul, Matrix.det_transpose]
    exact hdet.mul hdet
  set v := S⁻¹ *ᵥ (z - z') with hv
  have hSv : S *ᵥ v = z - z' := by
    rw [hv, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hS, Matrix.one_mulVec]
  set w : Fin k → ℝ := fun j => if cls U.skeleton.mat U.skeleton.tr j = cls U.skeleton.mat U.skeleton.tr t then v j else 0
    with hw
  have hSw : S *ᵥ w = 0 := by
    funext i
    by_cases hi : cls U.skeleton.mat U.skeleton.tr i = cls U.skeleton.mat U.skeleton.tr t
    · have e : (S *ᵥ w) i = (S *ᵥ v) i := by
        simp only [Matrix.mulVec, dotProduct]
        refine sum_congr rfl fun j _ => ?_
        by_cases hj : cls U.skeleton.mat U.skeleton.tr j = cls U.skeleton.mat U.skeleton.tr t
        · simp only [hw, hj, if_true]
        · rw [show S i j = 0 from hatCov_eq_zero (fun e => hj (e.symm.trans hi)), zero_mul, zero_mul]
      rw [e, hSv]
      simp only [Pi.sub_apply, hz i hi, sub_self, Pi.zero_apply]
    · simp only [Matrix.mulVec, dotProduct, Pi.zero_apply]
      refine sum_eq_zero fun j _ => ?_
      by_cases hj : cls U.skeleton.mat U.skeleton.tr j = cls U.skeleton.mat U.skeleton.tr t
      · rw [show S i j = 0 from hatCov_eq_zero (fun e => hi (e.trans hj)), zero_mul]
      · simp only [hw, hj, if_false, mul_zero]
  have h0 : w = 0 := Matrix.eq_zero_of_mulVec_eq_zero hS.ne_zero hSw
  have h1 : v t = 0 := by simpa only [hw, if_true, Pi.zero_apply] using congrFun h0 t
  change (S⁻¹ *ᵥ z) t = (S⁻¹ *ᵥ z') t
  rw [← sub_eq_zero, ← Pi.sub_apply, ← Matrix.mulVec_sub]
  exact h1

/-! ### Covariance of the hats and the Yang coefficients -/

section Reusable

variable (h : Reusable U K)
include h

private lemma hatCov_eq (hk : k ≤ K) {i j : Fin k}
    (hij : cls U.skeleton.mat U.skeleton.tr i = cls U.skeleton.mat U.skeleton.tr j) :
    (hatMat U n k * (hatMat U n k)ᵀ) i j = ∫ ξ, xAt U n k i ξ * xAt U n k j ξ ∂stdPi k := by
  have hT := testClass (n := n) h
  have h1 := integral_zHat_mul (measurable_clip h) hT i j
  rw [if_pos hij] at h1
  rw [Matrix.mul_apply]
  calc ∑ s, hatMat U n k i s * (hatMat U n k)ᵀ s j
      = ∑ s : Fin k, cholStar U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k i s *
          cholStar U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k j s :=
        sum_congr rfl fun s _ => by
          simp only [hatMat, Matrix.of_apply, Matrix.transpose_apply]
          rw [cholStar_clip hk i.isLt, cholStar_clip hk j.isLt]
    _ = ∫ ξ, zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k i ξ *
          zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k j ξ ∂stdPi k :=
        (integral_mv_mul (fun a s : Fin k => cholStar U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K)
          (moving U n).γ k a s) i j).symm
    _ = ∫ ξ, xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k i ξ *
          xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k j ξ ∂stdPi k := h1
    _ = _ := by
        rw [xRow_clip hk (i.isLt.trans_le hk), xRow_clip hk (j.isLt.trans_le hk)]

omit h in
private lemma mulVec_hat (ξ : Fin k → ℝ) (j : Fin k) : (hatMat U n k *ᵥ ξ) j = hatAt U n k j ξ := rfl

private lemma yang_eq (hk : k < K) (t : Fin k) :
    yang U n k t = (((hatMat U n k * (hatMat U n k)ᵀ)⁻¹) *ᵥ
      fun j : Fin k => ∫ ξ, hatAt U n k j ξ * xAt U n k k ξ ∂stdPi k) t := by
  have e : ∀ ξ, dualAt U n k t (hatMat U n k *ᵥ ξ) * xAt U n k k ξ =
      ∑ j, ((hatMat U n k * (hatMat U n k)ᵀ)⁻¹) t j * (hatAt U n k j ξ * xAt U n k k ξ) := fun ξ => by
    change (∑ j, ((hatMat U n k * (hatMat U n k)ᵀ)⁻¹) t j * (hatMat U n k *ᵥ ξ) j) * _ = _
    rw [Finset.sum_mul]
    exact sum_congr rfl fun j _ => by rw [mul_assoc, mulVec_hat]
  unfold yang
  simp_rw [e]
  rw [integral_finset_sum _ fun j _ => (integrable_hat_mul h hk j).const_mul _]
  exact sum_congr rfl fun j _ => integral_const_mul _ _

end Reusable

/-! ### The Yang decomposition of one row -/

section Stage

/-- The coordinates of the stage-m row read at stage k ≤ m. -/
private lemma xAt_restr (hkm : k ≤ m) {a : ℕ} (ha : a ≤ k) (ξ : Fin m → ℝ) :
    xAt U n m a ξ = xAt U n k a (restrRow hkm ξ) := by
  simp only [xAt, xRow]
  rw [inp_restrRow hkm ha, restrRow_zRow hkm]

private lemma integral_restr_meas (hkm : k ≤ m) {F : (Fin k → ℝ) → ℝ} (hF : Measurable F) :
    ∫ ξ, F (restrRow hkm ξ) ∂stdPi m = ∫ ξ, F ξ ∂stdPi k := by
  rw [← integral_map (measurable_restrRow hkm).aemeasurable hF.aestronglyMeasurable, stdPi_map_restr hkm]

/-- The sum over the opposite uses is the sum over all earlier uses of any extension by zero. -/
private lemma sum_oppIdx {k : ℕ} (b : oppIdx U.skeleton.mat U.skeleton.tr k → ℝ) (b' : Fin k → ℝ)
    (h1 : ∀ t : oppIdx U.skeleton.mat U.skeleton.tr k, b' t.1 = b t)
    (h0 : ∀ t : Fin k, cls U.skeleton.mat U.skeleton.tr t ≠ oppClass U.skeleton.mat U.skeleton.tr k → b' t = 0)
    (f : Fin k → ℝ) : ∑ t : oppIdx U.skeleton.mat U.skeleton.tr k, b t * f t.1 = ∑ t : Fin k, b' t * f t := by
  have h2 : ∑ t : Fin k, b' t * f t = ∑ t ∈ univ.filter fun t : Fin k =>
      cls U.skeleton.mat U.skeleton.tr t = oppClass U.skeleton.mat U.skeleton.tr k, b' t * f t := by
    rw [Finset.sum_filter]
    refine sum_congr rfl fun t _ => ?_
    by_cases ht : cls U.skeleton.mat U.skeleton.tr t = oppClass U.skeleton.mat U.skeleton.tr k
    · rw [if_pos ht]
    · rw [if_neg ht, h0 t ht, zero_mul]
  rw [h2, Finset.sum_subtype (p := fun t : Fin k => cls U.skeleton.mat U.skeleton.tr t =
    oppClass U.skeleton.mat U.skeleton.tr k) (univ.filter fun t : Fin k =>
      cls U.skeleton.mat U.skeleton.tr t = oppClass U.skeleton.mat U.skeleton.tr k) (fun t => by simp)
    (fun t => b' t * f t)]
  exact sum_congr rfl fun t _ => by rw [h1 t]

/-- A vector supported on the class o with (S b) = θ β on o is θ S⁻¹ β there, for S invertible and class-block diagonal. -/
private lemma coeff_unique {ι κ : Type*} [Fintype ι] [DecidableEq ι] (c : ι → κ) (o : κ) (S : Matrix ι ι ℝ)
    (hS : IsUnit S.det) (hz : ∀ i j, c i ≠ c j → S i j = 0) (β b : ι → ℝ) (θ : ℝ)
    (hb : ∀ i, c i = o → (S *ᵥ b) i = θ * β i) (i : ι) (hi : c i = o) :
    b i = θ * (S⁻¹ *ᵥ β) i := by
  set v := S⁻¹ *ᵥ β with hv
  have hSv : S *ᵥ v = β := by
    rw [hv, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hS, Matrix.one_mulVec]
  set u : ι → ℝ := fun j => if c j = o then b j - θ * v j else 0 with hu
  have h0 : S *ᵥ u = 0 := by
    funext i'
    by_cases hi' : c i' = o
    · have e1 : (S *ᵥ u) i' = (S *ᵥ b) i' - θ * (S *ᵥ v) i' := by
        simp only [Matrix.mulVec, dotProduct]
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine sum_congr rfl fun j _ => ?_
        by_cases hj : c j = o
        · simp only [hu, hj, if_true]
          ring
        · simp [hz i' j fun e => hj (e.symm.trans hi'), hu, hj]
      rw [Pi.zero_apply, e1, hb i' hi', hSv]
      ring
    · simp only [Matrix.mulVec, dotProduct, Pi.zero_apply]
      refine sum_eq_zero fun j _ => ?_
      by_cases hj : c j = o
      · simp only [hz i' j fun e => hi' (e.trans hj), zero_mul]
      · simp only [hu, hj, if_false, mul_zero]
  have h1 : u = 0 := Matrix.eq_zero_of_mulVec_eq_zero hS.ne_zero h0
  have h2 := congrFun h1 i
  simp only [hu, hi, if_true, Pi.zero_apply] at h2
  linarith

variable (h : Reusable U K)
include h

private lemma hatAt_restr (hkm : k ≤ m) (hmK : m ≤ K) {j : ℕ} (hj : j < k) (ξ : Fin m → ℝ) :
    hatAt U n m j ξ = hatAt U n k j (restrRow hkm ξ) := by
  have e (r : ℕ) (hr : j < r) (ζ : Fin r → ℝ) :
      hatAt U n r j ζ = ∑ s ∈ range (j + 1), cholAt U n r j s * eg ζ s := by
    have hs (s : Fin r) : cholAt U n r j s * ζ s = cholAt U n r j s * eg ζ s := by
      rw [eg_fin ζ s.isLt]
    change ∑ s : Fin r, cholAt U n r j s * ζ s = _
    refine (sum_congr rfl fun s _ => hs s).trans ?_
    rw [sum_fin_eq_range (fun s => cholAt U n r j s * eg ζ s)]
    refine (sum_subset (range_subset_range.2 (Nat.succ_le_of_lt hr)) fun s _ hs' => ?_).symm
    have : cholAt U n r j s = 0 := cholAt_gt (by simpa using hs')
    rw [this, zero_mul]
  have hjK : j < K := hj.trans_le (hkm.trans hmK)
  rw [e m (hj.trans_le hkm) ξ, e k hj (restrRow hkm ξ)]
  refine sum_congr rfl fun s hs => ?_
  have hsj : s ≤ j := Nat.lt_succ_iff.1 (mem_range.1 hs)
  rw [cholAt_eq_stage h hmK hjK (hj.le.trans hkm) s, cholAt_eq_stage h (hkm.trans hmK) hjK hj.le s,
    eg_restrRow hkm (hsj.trans_lt hj)]

private lemma integral_xAt_mul (hkm : k ≤ m) (hk : k < K) {s t : ℕ} (hs : s ≤ k) (ht : t ≤ k) :
    ∫ ξ, xAt U n m s ξ * xAt U n m t ξ ∂stdPi m = ∫ ξ, xAt U n k s ξ * xAt U n k t ξ ∂stdPi k := by
  have e (ξ : Fin m → ℝ) : xAt U n m s ξ * xAt U n m t ξ =
      (fun ζ => xAt U n k s ζ * xAt U n k t ζ) (restrRow hkm ξ) := by
    simp only [xAt_restr hkm hs, xAt_restr hkm ht]
  simp_rw [e]
  exact integral_restr_meas hkm
    ((measurable_xAt h hk.le (hs.trans_lt hk)).mul (measurable_xAt h hk.le (ht.trans_lt hk)))

private lemma integral_hat_xAt (hkm : k ≤ m) (hmK : m ≤ K) (hk : k < K) {j : ℕ} (hj : j < k) {t : ℕ} (ht : t ≤ k) :
    ∫ ξ, hatAt U n m j ξ * xAt U n m t ξ ∂stdPi m = ∫ ξ, hatAt U n k j ξ * xAt U n k t ξ ∂stdPi k := by
  have e (ξ : Fin m → ℝ) : hatAt U n m j ξ * xAt U n m t ξ =
      (fun ζ => hatAt U n k j ζ * xAt U n k t ζ) (restrRow hkm ξ) := by
    simp only [hatAt_restr h hkm hmK hj, xAt_restr hkm ht]
  simp_rw [e]
  refine integral_restr_meas hkm (Measurable.mul ?_ (measurable_xAt h hk.le (ht.trans_lt hk)))
  exact Finset.measurable_sum _ fun s _ => (measurable_pi_apply s).const_mul _


/-- One row decomposes as Ż_k = Σ_t b_t x_t over the earlier opposite uses, with the normal equations in the hats. -/
private lemma row_normal (hmK : m ≤ K) {k : ℕ} (hkm : k < m) :
    ∃ b : oppIdx U.skeleton.mat U.skeleton.tr k → ℝ,
      (∀ ξ : Fin m → ℝ, rowAt U n m ξ ⟨k, hkm⟩ = hatAt U n m k ξ + ∑ t, b t * xAt U n m t.1 ξ) ∧
      ∀ t' : oppIdx U.skeleton.mat U.skeleton.tr k,
        ∑ t, b t * ∫ ξ, xAt U n m t'.1 ξ * xAt U n m t.1 ξ ∂stdPi m =
          (moving U n).γ k * ∫ ξ, hatAt U n m t'.1 ξ * xAt U n m k ξ ∂stdPi m := by
  have hφm := measurable_clip h (n := n)
  have hT := testClass (n := n) h
  have hkK : k < K := hkm.trans_le hmK
  obtain ⟨b, hb⟩ : ∃ b : oppIdx U.skeleton.mat U.skeleton.tr k → ℝ, ∀ ξ : Fin m → ℝ,
      zRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m ξ ⟨k, hkm⟩ =
        zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m k ξ +
          ∑ t, b t * xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m t.1 ξ :=
    zRow_eq_zHat_add hφm hT ⟨k, hkm⟩
  have hx (t : oppIdx U.skeleton.mat U.skeleton.tr k) := xRow_clip (U := U) (n := n) hmK (t.1.isLt.trans hkK)
  refine ⟨b, fun ξ => ?_, fun t' => ?_⟩
  · calc rowAt U n m ξ ⟨k, hkm⟩ = zRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m ξ
          ⟨k, hkm⟩ := by rw [zRow_clip hmK]
      _ = _ := hb ξ
      _ = _ := by
        rw [zHat_clip hmK hkm]
        exact congrArg _ (sum_congr rfl fun t _ => by rw [hx t])
  · have hd : dotL U.skeleton.mat U.skeleton.tr (moving U n).σ (moving U n).γ hφm hT m k =
        ∑ t : oppIdx U.skeleton.mat U.skeleton.tr k, b t • xL U.skeleton.mat U.skeleton.tr (moving U n).σ
          (moving U n).γ hφm hT m t.1 := by
      apply Subtype.ext
      funext ξ
      simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, coe_xL]
      have hcd : (dotL U.skeleton.mat U.skeleton.tr (moving U n).σ (moving U n).γ hφm hT m k :
          (Fin m → ℝ) → ℝ) ξ = zRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m ξ
            ⟨k, hkm⟩ - zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m k ξ :=
        coe_dotL hφm hT ⟨k, hkm⟩ ξ
      rw [hcd, hb ξ]
      ring
    have hadj := adjoint hφm hT (fun _ _ => gamma_cls (n := n)) k hkm t'.1 (t'.1.isLt.trans hkm) t'.2
    rw [hd] at hadj
    simp only [map_sum, map_smul, smul_eq_mul] at hadj
    have hadj' : ∑ t, b t * ∫ ξ, xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m t'.1 ξ *
          xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m t.1 ξ ∂stdPi m =
        (moving U n).γ k * ∫ ξ, zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m t'.1 ξ *
          xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m k ξ ∂stdPi m := hadj
    have hx' : ∀ (t : oppIdx U.skeleton.mat U.skeleton.tr k) (ξ : Fin m → ℝ),
        xRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ m t.1 ξ = xAt U n m t.1 ξ :=
      fun t ξ => congrFun (hx t) ξ
    simp only [hx'] at hadj'
    rw [zHat_clip hmK (t'.1.isLt.trans hkm), xRow_clip hmK hkK] at hadj'
    exact hadj'

private lemma row_step (hmK : m ≤ K) {k : ℕ} (hkm : k < m) (hp : ∀ j < k, 0 < pivot U n j) (ξ : Fin m → ℝ) :
    rowAt U n m ξ ⟨k, hkm⟩ = hatAt U n m k ξ + ∑ t : Fin k, yangLink U n k t * xAt U n m t ξ := by
  obtain ⟨b, hb, hnorm⟩ := row_normal h (n := n) hmK hkm
  have hkK : k < K := hkm.trans_le hmK
  obtain ⟨b', h1, h0⟩ : ∃ b' : Fin k → ℝ, (∀ t : oppIdx U.skeleton.mat U.skeleton.tr k, b' t.1 = b t) ∧
      ∀ t : Fin k, cls U.skeleton.mat U.skeleton.tr t ≠ oppClass U.skeleton.mat U.skeleton.tr k → b' t = 0 :=
    ⟨fun t => if ht : cls U.skeleton.mat U.skeleton.tr t = oppClass U.skeleton.mat U.skeleton.tr k then
      b ⟨t, ht⟩ else 0, fun t => dif_pos t.2, fun t ht => dif_neg ht⟩
  have hdet := cholAt_det_unit h hkK.le hp
  have hS : IsUnit (hatMat U n k * (hatMat U n k)ᵀ).det := by
    rw [Matrix.det_mul, Matrix.det_transpose]
    exact hdet.mul hdet
  have hyl : ∀ t : Fin k, b' t = yangLink U n k t := by
    intro t
    by_cases ht : cls U.skeleton.mat U.skeleton.tr t = oppClass U.skeleton.mat U.skeleton.tr k
    · rw [yangLink, if_pos ht, yang_eq h hkK t]
      refine coeff_unique (fun i : Fin k => cls U.skeleton.mat U.skeleton.tr i)
        (oppClass U.skeleton.mat U.skeleton.tr k) _ hS (fun i j hij => hatCov_eq_zero hij) _ b'
        ((moving U n).γ k) (fun i hi => ?_) t ht
      change ∑ j, (hatMat U n k * (hatMat U n k)ᵀ) i j * b' j = _
      have e1 : ∑ j, (hatMat U n k * (hatMat U n k)ᵀ) i j * b' j =
          ∑ j, b' j * ∫ ξ, xAt U n k i ξ * xAt U n k j ξ ∂stdPi k := by
        refine sum_congr rfl fun j _ => ?_
        by_cases hj : cls U.skeleton.mat U.skeleton.tr j = oppClass U.skeleton.mat U.skeleton.tr k
        · rw [hatCov_eq h hkK.le (hi.trans hj.symm), mul_comm]
        · rw [h0 j hj, mul_zero, zero_mul]
      rw [e1, ← sum_oppIdx b b' h1 h0 (fun j => ∫ ξ, xAt U n k i ξ * xAt U n k j ξ ∂stdPi k)]
      calc ∑ t : oppIdx U.skeleton.mat U.skeleton.tr k, b t * ∫ ξ, xAt U n k i ξ * xAt U n k t.1 ξ ∂stdPi k
          = ∑ t : oppIdx U.skeleton.mat U.skeleton.tr k, b t * ∫ ξ, xAt U n m i ξ * xAt U n m t.1 ξ ∂stdPi m :=
            sum_congr rfl fun t _ => by
              rw [integral_xAt_mul h hkm.le hkK i.isLt.le t.1.isLt.le]
        _ = (moving U n).γ k * ∫ ξ, hatAt U n m i ξ * xAt U n m k ξ ∂stdPi m := hnorm ⟨i, hi⟩
        _ = _ := by rw [integral_hat_xAt h hkm.le hmK hkK i.isLt le_rfl]
    · rw [yangLink, if_neg ht]
      exact h0 t ht
  rw [hb ξ, sum_oppIdx b b' h1 h0 (fun t => xAt U n m t ξ)]
  exact congrArg _ (sum_congr rfl fun t _ => by rw [hyl t])

private lemma row_eq {k : ℕ} (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j) (ξ : Fin k → ℝ) :
    rowAt U n k ξ = rowOf U n k (hatMat U n k *ᵥ ξ) := by
  induction k with
  | zero => exact funext fun i => i.elim0
  | succ k ih =>
    have hk' := Nat.le_of_succ_le hk
    have hp' : ∀ j < k, 0 < pivot U n j := fun j hj => hp j (hj.trans (Nat.lt_succ_self k))
    have ih' := ih hk' hp' (Fin.init ξ)
    have hinit : Fin.init (hatMat U n (k + 1) *ᵥ ξ) = hatMat U n k *ᵥ Fin.init ξ :=
      funext fun j => hatAt_restr h (Nat.le_succ k) hk j.isLt ξ
    have hlast : rowAt U n (k + 1) ξ (Fin.last k) = (hatMat U n (k + 1) *ᵥ ξ) (Fin.last k) +
        ∑ t : Fin k, yangLink U n k t * inpAt U n k t (rowAt U n k (Fin.init ξ)) := by
      refine (row_step h hk (Nat.lt_succ_self k) hp' ξ).trans (congrArg₂ (· + ·) rfl
        (sum_congr rfl fun t _ => ?_))
      exact congrArg (yangLink U n k t * ·) (xAt_restr (Nat.le_succ k) t.isLt.le ξ)
    have hs := Fin.snoc_init_self (rowAt U n (k + 1) ξ)
    rw [show Fin.init (rowAt U n (k + 1) ξ) = rowAt U n k (Fin.init ξ) from init_zRow k ξ] at hs
    rw [rowOf]
    dsimp only
    rw [hinit, ← ih']
    calc rowAt U n (k + 1) ξ = Fin.snoc (α := fun _ => ℝ) (rowAt U n k (Fin.init ξ))
          (rowAt U n (k + 1) ξ (Fin.last k)) := hs.symm
      _ = _ := by rw [hlast]

/-- **Yang form**: the row is the triangular image of the hats, and the hats are the row minus its Yang term. -/
theorem yang_form {k : ℕ} (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j) (ξ : Fin k → ℝ) :
    rowAt U n k ξ = rowOf U n k (hatMat U n k *ᵥ ξ) ∧ hatMat U n k *ᵥ ξ = hatOf U n k (rowAt U n k ξ) := by
  refine ⟨row_eq h hk hp ξ, funext fun j => ?_⟩
  have hs : rowAt U n k ξ j = hatAt U n k j ξ + ∑ t : Fin j, yangLink U n j t * xAt U n k t ξ :=
    row_step h hk j.isLt (fun i hi => hp i (hi.trans j.isLt)) ξ
  change hatAt U n k j ξ = rowAt U n k ξ j - ∑ t : Fin j, yangLink U n j t * xAt U n k t ξ
  linarith

private lemma measurable_rowOf : ∀ {k : ℕ}, k ≤ K → Measurable (rowOf U n k)
  | 0, _ => measurable_const
  | k + 1, hk => by
    have hA : Measurable fun z : Fin (k + 1) → ℝ => rowOf U n k (Fin.init z) :=
      (measurable_rowOf (Nat.le_of_succ_le hk)).comp (measurable_init k)
    rw [rowOf]
    refine (measurable_snoc k).comp (hA.prodMk ((measurable_pi_apply _).add
      (Finset.measurable_sum _ fun t _ => measurable_const.mul ?_)))
    have e : (fun z : Fin (k + 1) → ℝ => inpAt U n k t (rowOf U n k (Fin.init z))) =
        fun z => inp (moving U n).σ (clip U n K) k t (rowOf U n k (Fin.init z)) :=
      funext fun z => (congrFun (inp_clip (U := U) (n := n) k (t.isLt.trans_le (Nat.le_of_succ_le hk))) _).symm
    rw [e]
    exact (measurable_inp (measurable_clip h) k t).comp hA

/-- **The population row is the Yang image of the Gaussian hats.** -/
theorem lawAt_eq_hat {k : ℕ} (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j) :
    lawAt U n k = (hatLaw U n k).map (rowOf U n k) := by
  have hφm := measurable_clip h (n := n)
  calc lawAt U n k = limLaw U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k :=
        (limLaw_clip hk).symm
    _ = (stdPi k).map (zRow U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ k) :=
        limLaw_eq_map_zRow hφm k
    _ = (stdPi k).map (rowAt U n k) := by rw [zRow_clip hk]
    _ = (stdPi k).map (rowOf U n k ∘ (hatMat U n k).mulVec) :=
        by rw [show rowAt U n k = rowOf U n k ∘ (hatMat U n k).mulVec from funext fun ξ => row_eq h hk hp ξ]
    _ = ((stdPi k).map (hatMat U n k).mulVec).map (rowOf U n k) :=
        (Measure.map_map (measurable_rowOf h hk) (CameronMartin.measurable_mulVec _)).symm
    _ = _ := rfl

/-- One hat step: the new hat is the same-class regression on the earlier hats plus √q fresh noise. -/
def hatStep (U : Usage C M) (n : PosProfile C) (k : ℕ) (p : (Fin k → ℝ) × ℝ) : Fin (k + 1) → ℝ :=
  Fin.snoc (α := fun _ => ℝ) p.1
    ((∑ t ∈ U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k),
      U.skeleton.coef (moving U n) k t * eg p.1 t) + √(pivot U n k) * p.2)

omit h in
private lemma measurable_hatStep (k : ℕ) : Measurable (hatStep U n k) :=
  (measurable_snoc k).comp (measurable_fst.prodMk ((Finset.measurable_sum _ fun t _ =>
    ((measurable_eg k t).comp measurable_fst).const_mul _).add (measurable_snd.const_mul _)))

/-- **The hats are a causal Gaussian recursion**: Ẑ_k = Σ_(t ∈ same-class) c_t Ẑ_t + √q_k ξ_k. -/
theorem hat_kernel {k : ℕ} (hk : k < K) :
    hatLaw U n (k + 1) = ((hatLaw U n k).prod (gaussianReal 0 1)).map (hatStep U n k) := by
  have hφm := measurable_clip h (n := n)
  have hT := testClass (n := n) h
  have hk' : k + 1 ≤ K := hk
  have hpt (v : Fin k → ℝ) (z : ℝ) :
      hatMat U n (k + 1) *ᵥ Fin.snoc (α := fun _ => ℝ) v z = hatStep U n k (hatMat U n k *ᵥ v, z) := by
    have hinit : restrRow (Nat.le_succ k) (Fin.snoc (α := fun _ => ℝ) v z) = v := by
      funext i
      exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ i
    funext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · have hz := zHat_rec hφm hT (Nat.lt_succ_self k) (Fin.snoc (α := fun _ => ℝ) v z)
      have ez : eg (Fin.snoc (α := fun _ => ℝ) v z) k = z := by
        rw [eg_fin _ (Nat.lt_succ_self k)]
        exact Fin.snoc_last _ _
      rw [mulVec_hat, Fin.val_last, ← congrFun (zHat_clip hk' (Nat.lt_succ_self k)) _, hz, retained_clip hk,
        cStar_clip hk, cholStar_clip hk' (Nat.lt_succ_self k) k, cholAt_diag_eq h hk, ez]
      change _ = Fin.snoc (α := fun _ => ℝ) (hatMat U n k *ᵥ v) _ (Fin.last k)
      rw [Fin.snoc_last]
      refine congrArg (· + _) (sum_congr rfl fun t ht => ?_)
      have htk : t < k := (mem_retained_iff.1 ht).1
      have e : zHat U.skeleton.mat U.skeleton.tr (moving U n).σ (clip U n K) (moving U n).γ (k + 1) t
          (Fin.snoc (α := fun _ => ℝ) v z) = eg (hatMat U n k *ᵥ v) t := by
        rw [zHat_clip hk' (htk.trans (Nat.lt_succ_self k)), hatAt_restr h (Nat.le_succ k) hk' htk, hinit,
          eg_fin _ htk]
        rfl
      rw [e]
      rfl
    · rw [mulVec_hat, Fin.val_castSucc, hatAt_restr h (Nat.le_succ k) hk' j.isLt, hinit]
      change _ = Fin.snoc (α := fun _ => ℝ) (hatMat U n k *ᵥ v) _ (Fin.castSucc j)
      rw [Fin.snoc_castSucc]
      rfl
  have e : (hatLaw U n k).prod (gaussianReal 0 1) =
      ((stdPi k).prod (gaussianReal 0 1)).map (Prod.map (hatMat U n k).mulVec id) := by
    rw [← TensorEngine.Programs.prod_map_left _ _ (CameronMartin.measurable_mulVec _)]
    rfl
  rw [e, Measure.map_map (measurable_hatStep k) ((CameronMartin.measurable_mulVec _).prodMap measurable_id)]
  change (stdPi (k + 1)).map (hatMat U n (k + 1)).mulVec = _
  rw [← (measurePreserving_snocRow k).map_eq, Measure.map_map (CameronMartin.measurable_mulVec _) (measurable_snoc k)]
  congr 1
  funext p
  exact hpt p.1 p.2

end Stage

end TensorEngine.DyckTracking
