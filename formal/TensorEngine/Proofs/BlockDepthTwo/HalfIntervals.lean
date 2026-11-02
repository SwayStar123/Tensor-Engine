/- All initial interval operators of the two-matrix Gaussian stack at the square-root depth scale. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfLaw
import TensorEngine.Proofs.DepthRay.AvgEvent
import TensorEngine.Proofs.DepthRay.SuffixBound

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (Idx matsLaw mv)
open DepthRay (E wOf zop)

variable {n L : ℕ}

def matOp (A : Mat n) : E n →L[ℝ] E n := Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of A)

lemma matOp_toLp (A : Mat n) (x : Vec n) :
    matOp A (WithLp.toLp 2 x) = WithLp.toLp 2 (mv A x) := by
  rw [matOp, Matrix.toEuclideanCLM_toLp]
  rfl

lemma matOp_apply (A : Mat n) (x : E n) (i : Fin n) : matOp A x i = ∑ j, A i j * x j := rfl

lemma matOp_norm_le {A : Mat n} {R : ℝ} (hR : 0 ≤ R) (hA : Programs.Stab.OpNormLe A R) :
    ‖matOp A‖ ≤ R := by
  apply ContinuousLinearMap.opNorm_le_bound _ hR
  intro x
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hR (norm_nonneg x))).mp
  rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
  simp only [matOp_apply]
  exact hA (WithLp.ofLp x)

lemma measurable_matOp {Ω : Type*} [MeasurableSpace Ω] (A : Ω → Mat n)
    (hA : ∀ i j, Measurable fun w => A w i j) : Measurable fun w => matOp (A w) :=
  DepthRay.continuous_toEuclideanCLM_of.measurable.comp
    (Measurable.of_eval fun i => Measurable.of_eval fun j => hA i j)

def rawOp (W : Idx L n → ℝ) (k : ℕ) : E n →L[ℝ] E n :=
  matOp (fun i j => wOf W k i j / Real.sqrt n)

lemma rawOp_eq_zop (W : Idx L n → ℝ) (k : ℕ) : rawOp W k = zop W k := by
  by_cases hk : k < L
  · simp [rawOp, matOp, DepthRay.zop, DepthRay.wOf, hk, Programs.blk]
  · simp [rawOp, matOp, DepthRay.zop, DepthRay.wOf, hk]
    rfl

lemma measurable_rawOp (k : ℕ) : Measurable fun W : Idx L n → ℝ => rawOp W k :=
  measurable_matOp _ fun i j => (DepthRay.measurable_wOf k i j).div_const _

def cutOp (R : ℝ) (W : Idx L n → ℝ) (k : ℕ) : E n →L[ℝ] E n :=
  matOp (fun i j => DepthRay.tW R ∅ W k i j / Real.sqrt n)

lemma cutOp_norm_le {R : ℝ} (hR : 0 ≤ R) (W : Idx L n → ℝ) (k : ℕ) : ‖cutOp R W k‖ ≤ R :=
  matOp_norm_le hR (DepthRay.tW_opNormLe R ∅ W k)

lemma measurable_cutOp (R : ℝ) (k : ℕ) : Measurable fun W : Idx L n → ℝ => cutOp R W k :=
  measurable_matOp _ fun i j => (DepthRay.tW_meas ∅ k i j).div_const _

lemma cutOp_eq_on_event {R : ℝ} {W : Idx L n → ℝ}
    (hW : ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) (k : ℕ) :
    cutOp R W k = rawOp W k := by
  unfold cutOp rawOp
  rw [DepthRay.tW_empty_eq hW]

def initBlockOp (c : ℝ) (W : Idx (2 * L) n → ℝ) (k : ℕ) : E n →L[ℝ] E n :=
  1 + c • (matOp (gaussB W k) ∘L matOp (gaussA W k))

lemma initBlockOp_toLp (c : ℝ) (W : Idx (2 * L) n → ℝ) (k : ℕ) (x : Vec n) :
    initBlockOp c W k (WithLp.toLp 2 x) = WithLp.toLp 2 (block c (gaussA W k) (gaussB W k) x) := by
  simp only [initBlockOp, add_apply, one_apply_eq_self,
    smul_apply, ContinuousLinearMap.comp_apply, matOp_toLp, block_eq, branch]
  rfl

def pairBlockOp (c : ℝ) (P : (Idx L n → ℝ) × (Idx L n → ℝ)) (k : ℕ) : E n →L[ℝ] E n :=
  1 + c • (rawOp P.2 k ∘L rawOp P.1 k)

def pairCutBlockOp (R c : ℝ) (P : (Idx L n → ℝ) × (Idx L n → ℝ)) (k : ℕ) : E n →L[ℝ] E n :=
  1 + c • (rawOp P.2 k ∘L cutOp R P.1 k)

lemma measurable_phi {Ω : Type*} [MeasurableSpace Ω] (F : Ω → ℕ → E n →L[ℝ] E n)
    (hF : ∀ k, Measurable fun w => F w k) (i : ℕ) :
    ∀ j, Measurable fun w => HDepth.phi (F w) j i
  | 0 => measurable_const
  | j + 1 => by
    by_cases hi : i ≤ j
    · simp only [HDepth.phi, hi, ↓reduceIte]
      exact (hF j).mul (measurable_phi F hF i j)
    · simp only [HDepth.phi, hi, ↓reduceIte]
      exact measurable_const

lemma measurable_pairBlockOp (c : ℝ) (k : ℕ) :
    Measurable fun P : (Idx L n → ℝ) × (Idx L n → ℝ) => pairBlockOp c P k :=
  measurable_const.add (((measurable_rawOp k).comp measurable_snd).mul
    ((measurable_rawOp k).comp measurable_fst) |>.const_smul c)

lemma measurable_pairCutBlockOp (R c : ℝ) (k : ℕ) :
    Measurable fun P : (Idx L n → ℝ) × (Idx L n → ℝ) => pairCutBlockOp R c P k :=
  measurable_const.add (((measurable_rawOp k).comp measurable_snd).mul
    ((measurable_cutOp R k).comp measurable_fst) |>.const_smul c)

def intervalBad {Ω : Type*} (F : Ω → ℕ → E n →L[ℝ] E n) (M : ℝ) (L : ℕ) : Set Ω :=
  {w | ∃ i j : ℕ, i ≤ j ∧ j ≤ L ∧ M < ‖HDepth.phi (F w) j i‖}

lemma measurableSet_intervalBad {Ω : Type*} [MeasurableSpace Ω] (F : Ω → ℕ → E n →L[ℝ] E n)
    (hF : ∀ k, Measurable fun w => F w k) (M : ℝ) (L : ℕ) : MeasurableSet (intervalBad F M L) := by
  unfold intervalBad
  simp only [Set.ofPred_exists]
  apply MeasurableSet.iUnion
  intro i
  apply MeasurableSet.iUnion
  intro j
  by_cases hi : i ≤ j
  · by_cases hj : j ≤ L
    · simpa only [hi, hj, true_and] using
        measurableSet_lt measurable_const (measurable_phi F hF i j).norm
    · simp [hj]
  · simp [hi]

def intervalGain (c0 R s : ℝ) : ℝ := 2 * Real.exp (c0 ^ 2 * R ^ 2 + s / 2)

def intervalTail (c0 R s : ℝ) (L n : ℕ) : ℝ :=
  (L + 1) ^ 2 * 5 ^ n * Real.exp (-(n * min (s ^ 2 / 16) (L * s / 8)) / (c0 ^ 2 * R ^ 2))

/-- Conditioning on every first matrix leaves the second matrices fresh; the suffix estimate is uniform. -/
theorem pair_cut_interval_bound (hn : 0 < n) (hL : 0 < L) {c0 R s : ℝ}
    (hc0 : 0 < c0) (hR : 0 < R) (hs : 0 ≤ s) :
    (matsLaw L n).prod (matsLaw L n)
      (intervalBad (pairCutBlockOp R (c0 / Real.sqrt L)) (intervalGain c0 R s) L)
      ≤ ENNReal.ofReal (intervalTail c0 R s L n) := by
  rw [Measure.prod_apply (measurableSet_intervalBad _ (measurable_pairCutBlockOp _ _) _ _)]
  have hb : ∀ A, (matsLaw L n)
      (Prod.mk A ⁻¹' intervalBad (pairCutBlockOp R (c0 / Real.sqrt L)) (intervalGain c0 R s) L)
      ≤ ENNReal.ofReal (intervalTail c0 R s L n) := by
    intro A
    have h := DepthRay.init_suffix_bound hn hL hc0 hR hs (fun k _ => cutOp R A k)
      (fun _ => measurable_const) (by intro k W W' h; rfl) (fun k _ => cutOp_norm_le hR.le A k)
    change (matsLaw L n) {B | ∃ i j, i ≤ j ∧ j ≤ L ∧ intervalGain c0 R s <
      ‖HDepth.phi (fun k => 1 + (c0 / Real.sqrt L) • (rawOp B k ∘L cutOp R A k)) j i‖}
      ≤ ENNReal.ofReal (intervalTail c0 R s L n)
    simpa only [intervalGain, intervalTail, rawOp_eq_zop] using h
  exact (lintegral_mono hb).trans_eq (by simp)

lemma initBlockOp_halfJoin (c : ℝ) (P : (Idx L n → ℝ) × (Idx L n → ℝ)) :
    initBlockOp c (halfJoin P) = pairBlockOp c P := by
  funext k
  simp only [initBlockOp, gaussA_halfJoin, gaussB_halfJoin, pairBlockOp, rawOp]

lemma cutBlockOp_eq_on_event {R c : ℝ} {W : Idx (2 * L) n → ℝ}
    (hW : ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) :
    pairCutBlockOp R c (halfSplit W) = initBlockOp c W := by
  have hA : ∀ k, Programs.Stab.OpNormLe
      (fun i j => wOf (halfSplit W).1 k i j / Real.sqrt n) R := by
    intro k
    have he := gaussA_halfJoin (halfSplit W) k
    rw [halfJoin_halfSplit] at he
    rw [← he]
    exact hW (2 * k)
  have he : pairCutBlockOp R c (halfSplit W) = pairBlockOp c (halfSplit W) := by
    funext k
    simp only [pairCutBlockOp, pairBlockOp, cutOp_eq_on_event hA]
  rw [he, ← initBlockOp_halfJoin, halfJoin_halfSplit]

lemma gaussian_cut_interval_bound (hn : 0 < n) (hL : 0 < L) {c0 R s : ℝ}
    (hc0 : 0 < c0) (hR : 0 < R) (hs : 0 ≤ s) :
    matsLaw (2 * L) n (halfSplit ⁻¹'
      intervalBad (pairCutBlockOp R (c0 / Real.sqrt L)) (intervalGain c0 R s) L)
      ≤ ENNReal.ofReal (intervalTail c0 R s L n) := by
  rw [← halfJoin_event]
  simpa only [Set.mem_preimage, halfSplit_halfJoin, Set.ofPred_mem_eq] using pair_cut_interval_bound hn hL hc0 hR hs

/-- All initial interval operators and all individual matrices are simultaneously bounded with explicit probability. -/
theorem gaussian_intervals_and_op_bound (hn : 0 < n) (hL : 0 < L) {c0 anet t s : ℝ}
    (hc0 : 0 < c0) (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t) (hs : 0 ≤ s) :
    let R := t / (1 - 2 * anet)
    matsLaw (2 * L) n {W |
      (¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) ∨
      W ∈ intervalBad (initBlockOp (c0 / Real.sqrt L)) (intervalGain c0 R s) L}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (intervalTail c0 R s L n) := by
  dsimp only
  let R := t / (1 - 2 * anet)
  have hR : 0 < R := div_pos ht (by linarith)
  let Bad := {W : Idx (2 * L) n → ℝ |
    ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R}
  let Cut : Set (Idx (2 * L) n → ℝ) :=
    halfSplit ⁻¹' intervalBad (pairCutBlockOp R (c0 / Real.sqrt L)) (intervalGain c0 R s) L
  have hsub : {W : Idx (2 * L) n → ℝ |
      (¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) ∨
      W ∈ intervalBad (initBlockOp (c0 / Real.sqrt L)) (intervalGain c0 R s) L} ⊆ Bad ∪ Cut := by
    intro W hw
    by_cases hW : ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R
    · have he := cutBlockOp_eq_on_event (c := c0 / Real.sqrt L) hW
      right
      change ∃ i j, i ≤ j ∧ j ≤ L ∧ intervalGain c0 R s <
        ‖HDepth.phi (pairCutBlockOp R (c0 / Real.sqrt L) (halfSplit W)) j i‖
      rw [he]
      exact hw.resolve_left (not_not_intro hW)
    · exact Or.inl hW
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · simpa only [Nat.cast_mul, Nat.cast_ofNat] using DepthRay.event_compl_le (2 * L) n hnet hnet2 ht.le
  · exact gaussian_cut_interval_bound hn hL hc0 hR hs

lemma intervalGain_mono {a b R s : ℝ} (hab : a ^ 2 ≤ b ^ 2) :
    intervalGain a R s ≤ intervalGain b R s := by
  unfold intervalGain
  gcongr

lemma intervalTail_mono {a b R s : ℝ} (ha : 0 < a) (hR : 0 < R) (hs : 0 ≤ s)
    (hab : a ^ 2 ≤ b ^ 2) (L n : ℕ) : intervalTail a R s L n ≤ intervalTail b R s L n := by
  have hnum : 0 ≤ (n : ℝ) * min (s ^ 2 / 16) (L * s / 8) := by positivity
  have hden : 0 < a ^ 2 * R ^ 2 := by positivity
  have hden' : a ^ 2 * R ^ 2 ≤ b ^ 2 * R ^ 2 := mul_le_mul_of_nonneg_right hab (sq_nonneg R)
  have hfrac := div_le_div_of_nonneg_left hnum hden hden'
  unfold intervalTail
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply Real.exp_le_exp.mpr
  simpa only [neg_div] using neg_le_neg hfrac

/-- The same interval event holds for every positive residual factor with bounded total variance c²L. -/
theorem gaussian_intervals_and_op_bound_of_budget (hn : 0 < n) (hL : 0 < L)
    {c c0 anet t s : ℝ} (hc : 0 < c) (hbudget : c ^ 2 * L ≤ c0 ^ 2)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t) (hs : 0 ≤ s) :
    let R := t / (1 - 2 * anet)
    matsLaw (2 * L) n {W |
      (¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) ∨
      W ∈ intervalBad (initBlockOp c) (intervalGain c0 R s) L}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (intervalTail c0 R s L n) := by
  dsimp only
  let R := t / (1 - 2 * anet)
  have hR : 0 < R := div_pos ht (by linarith)
  have hsL : 0 < Real.sqrt L := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hL)
  have he : (c * Real.sqrt L) ^ 2 = c ^ 2 * L := by rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg L)]
  have hb : (c * Real.sqrt L) ^ 2 ≤ c0 ^ 2 := by rw [he]; exact hbudget
  have h := gaussian_intervals_and_op_bound hn hL (mul_pos hc hsL) hnet hnet2 ht hs
  rw [mul_div_cancel_right₀ c hsL.ne'] at h
  have hsub : {W : Idx (2 * L) n → ℝ |
      (¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) ∨
      W ∈ intervalBad (initBlockOp c) (intervalGain c0 R s) L} ⊆
      {W | (¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf W k i j / Real.sqrt n) R) ∨
      W ∈ intervalBad (initBlockOp c) (intervalGain (c * Real.sqrt L) R s) L} := by
    intro W hw
    rcases hw with hw | ⟨i, j, hij, hjL, hg⟩
    · exact Or.inl hw
    · exact Or.inr ⟨i, j, hij, hjL, (intervalGain_mono hb).trans_lt hg⟩
  refine (measure_mono hsub).trans (h.trans (add_le_add le_rfl ?_))
  exact ENNReal.ofReal_le_ofReal (intervalTail_mono (mul_pos hc hsL) hR hs hb L n)

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gaussian_intervals_and_op_bound
#print axioms TensorEngine.BlockDepthTwo.gaussian_intervals_and_op_bound_of_budget
