/- TP1's and TP2's master theorems for Borel gates with Gaussian input G-vars (TP1 `thm:netsorMasterTheorem`
   [L:490], TP2 `thm:netsorTMasterTheoremFormal` [F:201-214]). P76 Theorems A/B on the input encoding
   (`RowProgram`) converge to the Gaussian row `IV.zBP`; for every Borel gate with L² inputs its covariance is the
   class-blocked recursion `eqn:extendedMuSigma` (`integral_limStage_mul`, `zBP_cov`). `RowProgram.ofIV` reads a
   program on M matrices as a `RowProgram` that never uses its zero block. -/
import TensorEngine.Proofs.TPCor.Rows

open MeasureTheory Filter Topology Finset
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)
open Programs.Measurable (popGram)

section Kernel

variable {N' : ℕ} (c : ℕ → Fin N') (σ : ℕ → ℝ) (φ : (j : ℕ) → (Fin j → ℝ) → ℝ)

/-- The first j coordinates of the stage-N limit row are the stage-j row of the first j seeds. -/
lemma mv_limStage_castLE {j : ℕ} : ∀ (N : ℕ) (h : j ≤ N) (ξ : Fin N → ℝ),
    (fun i => mv (limStage c σ φ N) ξ (Fin.castLE h i)) = mv (limStage c σ φ j) fun i => ξ (Fin.castLE h i)
  | 0, h, _ => by
      obtain rfl : j = 0 := by omega
      exact funext fun i => i.elim0
  | N + 1, h, ξ => by
      rcases Nat.lt_or_ge j (N + 1) with hj | hj
      · funext i
        have hc : Fin.castLE h i = Fin.castSucc (Fin.castLE (Nat.lt_succ_iff.1 hj) i) := Fin.ext rfl
        rw [hc, mv_limStage_castSucc]
        exact congrFun (mv_limStage_castLE N (Nat.lt_succ_iff.1 hj) (Fin.init ξ)) i
      · obtain rfl : j = N + 1 := by omega
        rfl

/-- Borel functions of the first j coordinates of the stage-N limit row integrate as at stage j. -/
lemma integral_limStage_castLE {j N : ℕ} (h : j ≤ N) {F : (Fin j → ℝ) → ℝ} (hF : Measurable F) :
    ∫ ξ, F (fun i => mv (limStage c σ φ N) ξ (Fin.castLE h i)) ∂stdPi N =
      ∫ ξ, F (mv (limStage c σ φ j) ξ) ∂stdPi j := by
  have e : (fun ξ => F fun i => mv (limStage c σ φ N) ξ (Fin.castLE h i)) =
      fun ξ => F (mv (limStage c σ φ j) fun i => ξ (Fin.castLE h i)) :=
    funext fun ξ => congrArg F (mv_limStage_castLE c σ φ N h ξ)
  rw [e, ← stdPi_map_castLE N j h, integral_map (f := fun u => F (mv (limStage c σ φ j) u))
    (measurable_restrict_castLE h).aemeasurable (hF.comp (continuous_mv _).measurable).aestronglyMeasurable]

/-- An input read from the first j coordinates of a longer row. -/
private lemma inp_castLE {a j N : ℕ} (ha : a ≤ j) (h : j ≤ N) (u : Fin N → ℝ) :
    inp σ φ N a u = inp σ φ j a fun i => u (Fin.castLE h i) := by
  unfold inp
  rw [dite_eq_left (ha.trans h), dite_eq_left ha]
  rfl

variable {m : ℕ} (mat : ℕ → Fin m) (tr : ℕ → Bool)

/-- The Gaussian candidate's covariance for Borel gates with L² inputs: the population input product within a
    class, 0 across classes (`gaussian_innovation_step`; no opposite-class hypothesis). -/
theorem integral_limStage_mul (hm : ∀ j, Measurable (φ j)) {N : ℕ}
    (h₂ : ∀ j < N, ∀ t ≤ j, MemLp (inp σ φ j t) 2 (choleskyLaw mat tr σ φ j)) (a b : Fin N) :
    ∫ ξ, mv (limStage (cls mat tr) σ φ N) ξ a * mv (limStage (cls mat tr) σ φ N) ξ b ∂stdPi N =
      if cls mat tr a = cls mat tr b then limGram σ φ (limStage (cls mat tr) σ φ N) a b else 0 := by
  wlog hba : (b : ℕ) ≤ a generalizing a b
  · have hg : limGram σ φ (limStage (cls mat tr) σ φ N) b a = limGram σ φ (limStage (cls mat tr) σ φ N) a b := by
      simp only [limGram, mul_comm]
    have e : (fun ξ => mv (limStage (cls mat tr) σ φ N) ξ a * mv (limStage (cls mat tr) σ φ N) ξ b) =
        fun ξ => mv (limStage (cls mat tr) σ φ N) ξ b * mv (limStage (cls mat tr) σ φ N) ξ a :=
      funext fun _ => mul_comm _ _
    rw [e, this b a (by omega), hg]
    by_cases hc : cls mat tr a = cls mat tr b
    · rw [ite_eq_left hc.symm, ite_eq_left hc]
    · rw [ite_eq_right (Ne.symm hc), ite_eq_right hc]
  have ha : (a : ℕ) + 1 ≤ N := a.isLt
  have hb : (b : ℕ) < a + 1 := Nat.lt_succ_of_le hba
  have hF : Measurable fun u => inp σ φ a a u * inp σ φ a b u :=
    (Programs.Measurable.measurable_inp hm a a).mul (Programs.Measurable.measurable_inp hm a b)
  have hl : ∫ ξ, mv (limStage (cls mat tr) σ φ N) ξ a * mv (limStage (cls mat tr) σ φ N) ξ b ∂stdPi N =
      ∫ u, u (Fin.last a) * u ⟨b, hb⟩ ∂choleskyLaw mat tr σ φ (a + 1) := by
    rw [integral_map (f := fun u : Fin (a + 1) → ℝ => u (Fin.last a) * u ⟨b, hb⟩)
      (continuous_mv _).measurable.aemeasurable (Continuous.aestronglyMeasurable (by fun_prop))]
    exact integral_limStage_castLE (cls mat tr) σ φ ha (F := fun u => u (Fin.last a) * u ⟨b, hb⟩)
      ((measurable_pi_apply _).mul (measurable_pi_apply _))
  have hr : limGram σ φ (limStage (cls mat tr) σ φ N) a b = popGram σ φ (choleskyLaw mat tr σ φ a) a b := by
    rw [popGram, integral_map (continuous_mv _).measurable.aemeasurable hF.aestronglyMeasurable,
      ← integral_limStage_castLE (cls mat tr) σ φ a.isLt.le hF, limGram]
    refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
    simp only [inp_castLE σ φ le_rfl a.isLt.le, inp_castLE σ φ hba a.isLt.le]
  rw [hl, (gaussian_innovation_step mat tr σ φ hm a (h₂ a a.isLt)).1 ⟨b, hb⟩, hr]

end Kernel

section Cov

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

/-- `eqn:extendedMuSigma` [L:466, F:179-189] for the Gaussian row of Borel gates with L² inputs: Cov(v) = A Aᵀ,
    v uncorrelated with the G-vars, E Z_s Z_t = σ_s σ_t E φ_s φ_t(Z) within a class (matrix and orientation). -/
theorem zBP_cov {K : ℕ} (hm : ∀ j, Measurable (IV.encPhiP μ A φ j))
    (h₂ : ∀ j < d + K, ∀ t ≤ j, MemLp (inp (IV.encSig σ d) (IV.encPhiP μ A φ) j t) 2
      (choleskyLaw (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) (IV.encPhiP μ A φ) j)) :
    (∀ i j : Fin d, ∫ ξ, (IV.zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) - μ i) *
      (IV.zBP mat tr σ φ μ A K ξ (Fin.castAdd K j) - μ j) ∂stdPi (d + K) = ∑ l, A i l * A j l) ∧
    (∀ (i : Fin d) (t : Fin K), ∫ ξ, (IV.zBP mat tr σ φ μ A K ξ (Fin.castAdd K i) - μ i) *
      IV.zBP mat tr σ φ μ A K ξ (Fin.natAdd d t) ∂stdPi (d + K) = 0) ∧
    ∀ s t : Fin K, ∫ ξ, IV.zBP mat tr σ φ μ A K ξ (Fin.natAdd d s) * IV.zBP mat tr σ φ μ A K ξ (Fin.natAdd d t)
      ∂stdPi (d + K) = if mat s = mat t ∧ tr s = tr t then σ s * σ t *
        ∫ ξ, φ s (fun c => IV.zBP mat tr σ φ μ A K ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le d) c)) *
          φ t (fun c => IV.zBP mat tr σ φ μ A K ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le d) c)) ∂stdPi (d + K)
      else 0 := by
  let L := limStage (cls (IV.encMat mat d) (IV.encTr tr d)) (IV.encSig σ d) (IV.encPhiP μ A φ) (d + K)
  have hK := integral_limStage_mul (IV.encSig σ d) (IV.encPhiP μ A φ) (IV.encMat mat d) (IV.encTr tr d) hm h₂
  have hin (l l' : Fin d) :
      ∫ ξ, mv L ξ (Fin.castAdd K l) * mv L ξ (Fin.castAdd K l') ∂stdPi (d + K) = if l = l' then 1 else 0 := by
    rw [hK]
    by_cases h : l = l'
    · subst h
      have h1 (u : Fin (d + K) → ℝ) : inp (IV.encSig σ d) (IV.encPhiP μ A φ) (d + K) l u = 1 := by
        have hl := l.isLt
        rw [inp, dite_eq_left (by omega)]
        simp only [IV.encSig, IV.encPhiP, ite_eq_left hl, ite_eq_right (not_le.2 hl), mul_one]
      simp [limGram, h1]
    · rw [ite_eq_right h, ite_eq_right fun hc => h ?_]
      have := ((cls_eq_iff _ _).1 hc).1
      simpa [IV.encMat_lt mat l.isLt, IV.encMat_lt mat l'.isLt, Fin.ext_iff] using this
  refine ⟨fun i j => ?_, fun i t => ?_, fun s t => ?_⟩
  · have h := IV.integral_sum_mul_sum (A i) (A j) (fun l (ξ : Fin (d + K) → ℝ) => mv L ξ (Fin.castAdd K l))
      (fun l ξ => mv L ξ (Fin.castAdd K l)) fun _ _ => IV.integrable_mv_mul _ _ _
    beta_reduce at h
    simp only [IV.zBP_castAdd, add_sub_cancel_left]
    rw [h]
    simp only [hin, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true]
  · have h := IV.integral_sum_mul (A i) (fun l (ξ : Fin (d + K) → ℝ) => mv L ξ (Fin.castAdd K l))
      (fun ξ => mv L ξ (Fin.natAdd d t)) fun _ => IV.integrable_mv_mul _ _ _
    beta_reduce at h
    simp only [IV.zBP_castAdd, add_sub_cancel_left, IV.zBP_natAdd]
    rw [h]
    refine sum_eq_zero fun l _ => ?_
    rw [hK, ite_eq_right (IV.cls_fresh_ne mat tr (s := (Fin.castAdd K l : Fin (d + K))) (k := (Fin.natAdd d t : Fin (d + K)))
      (by simp) (by simp)), mul_zero]
  · have hcls : cls (IV.encMat mat d) (IV.encTr tr d) (Fin.natAdd d s : Fin (d + K))
        = cls (IV.encMat mat d) (IV.encTr tr d) (Fin.natAdd d t : Fin (d + K)) ↔ mat s = mat t ∧ tr s = tr t := by
      rw [cls_eq_iff]
      simp only [Fin.val_natAdd, IV.encMat_ge mat (Nat.le_add_right d _), IV.encTr_ge tr (Nat.le_add_right d _),
        Nat.add_sub_cancel_left, Fin.castAdd_inj]
    simp only [IV.zBP_natAdd]
    rw [hK]
    by_cases hst : mat s = mat t ∧ tr s = tr t
    · rw [ite_eq_left (hcls.2 hst), ite_eq_left hst, limGram, ← integral_const_mul]
      refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
      simp only [inp, Fin.val_natAdd, dite_eq_left (Nat.add_le_add_left s.isLt.le d),
        dite_eq_left (Nat.add_le_add_left t.isLt.le d), IV.encSig_add, IV.encPhiP_add, IV.encRow_castLE, IV.zBP]
      ring
    · rw [ite_eq_right (mt hcls.1 hst), ite_eq_right hst]

/-- Controlled tests of the affine Gaussian row are integrable. -/
theorem integrable_zBP (K : ℕ) {ψ : (Fin (d + K) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Programs.Measurable.Controlled ψ) :
    Integrable (fun ξ => ψ (IV.zBP mat tr σ φ μ A K ξ)) (stdPi (d + K)) := by
  obtain ⟨B, hB⟩ := IV.zBP_affine mat tr σ φ μ A K
  let m : Fin (d + K) → ℝ := Fin.append μ 0
  let C : ℝ := ∑ a, ∑ b, |B a b|
  have hC : 0 ≤ C := sum_nonneg fun _ _ => sum_nonneg fun _ _ => abs_nonneg _
  have e : IV.zBP mat tr σ φ μ A K = fun ξ => m + mv B ξ := funext hB
  rw [e]
  refine RowProgram.controlled_integrable_stdPi (hψm.comp (continuous_const.add (continuous_mv B)).measurable)
    (RowProgram.controlled_comp_of_growth hψ (add_nonneg (norm_nonneg m) hC) fun ξ => ?_)
  calc ‖m + mv B ξ‖ ≤ ‖m‖ + C * ‖ξ‖ := (norm_add_le _ _).trans (add_le_add le_rfl (norm_mv_le B ξ))
    _ ≤ (‖m‖ + C) * (1 + ‖ξ‖) := by nlinarith [norm_nonneg m, norm_nonneg ξ, mul_nonneg (norm_nonneg m) (norm_nonneg ξ)]

/-- Moving the matrices below an extra zero block keeps the encoding's classes apart exactly as before. -/
private lemma cls_castSucc_iff (s t : ℕ) :
    cls (IV.encMat (fun j => (mat j).castSucc) d) (IV.encTr tr d) s =
        cls (IV.encMat (fun j => (mat j).castSucc) d) (IV.encTr tr d) t ↔
      cls (IV.encMat mat d) (IV.encTr tr d) s = cls (IV.encMat mat d) (IV.encTr tr d) t := by
  rw [cls_eq_iff, cls_eq_iff]
  refine and_congr_left' ?_
  have hs := (mat (s - d)).isLt
  have ht := (mat (t - d)).isLt
  simp only [IV.encMat, Fin.ext_iff]
  split_ifs <;> simp only [Fin.val_castAdd, Fin.val_castSucc] <;> omega

lemma zBP_castSucc (K : ℕ) : IV.zBP (fun j => (mat j).castSucc) tr σ φ μ A K = IV.zBP mat tr σ φ μ A K := by
  unfold IV.zBP
  rw [limStage_classmap _ _ _ _ (cls_castSucc_iff mat tr)]

lemma choleskyLaw_castSucc (σ' : ℕ → ℝ) (φ' : (j : ℕ) → (Fin j → ℝ) → ℝ) (j : ℕ) :
    choleskyLaw (IV.encMat (fun j => (mat j).castSucc) d) (IV.encTr tr d) σ' φ' j =
      choleskyLaw (IV.encMat mat d) (IV.encTr tr d) σ' φ' j := by
  unfold choleskyLaw
  rw [limStage_classmap _ _ _ _ (cls_castSucc_iff mat tr)]

/-- Matrices below the appended zero block execute the same program. -/
lemma gvarsV_castSucc (ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
    (φ' : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) {n : ℕ} (V : Fin n → Fin d → ℝ) (W : Idx M n → ℝ) :
    ∀ k, IV.gvarsV (fun j => (mat j).castSucc) tr σ φ' ψ' n V k (NoRank.Initial.zeroExtend W) =
      IV.gvarsV mat tr σ φ' ψ' n V k W
  | 0 => rfl
  | k + 1 => by
      have hb : blk (NoRank.Initial.zeroExtend W) (mat k).castSucc = blk W (mat k) := by
        funext a b
        simp only [blk, NoRank.Initial.zeroExtend, Fin.snoc_castSucc]
      funext i
      simp only [IV.gvarsV, gvarsV_castSucc ψ' φ' V W k, hb]

end Cov

namespace RowProgram

section Oriented

variable {M d : ℕ} (P : RowProgram M d)

/-- The inputs' fresh matrices are forward, so the encoding keeps one orientation per matrix. -/
private lemma enc_oriented (h1 : Programs.Measurable.OneOrientation P.mat P.tr) :
    Programs.Measurable.OneOrientation P.encMat P.encTr := by
  intro i j h
  have hi := (P.mat (i - d)).isLt
  have hj := (P.mat (j - d)).isLt
  have hv := congrArg Fin.val h
  simp only [IV.encMat, IV.encTr] at hv ⊢
  split_ifs at hv ⊢ with hid hjd hjd
  · rfl
  · exact absurd hv (by simp only [Fin.val_castAdd]; omega)
  · exact absurd hv (by simp only [Fin.val_castAdd]; omega)
  · exact h1 _ _ (Fin.ext (by simpa only [Fin.val_castAdd] using hv))

/-- `controlled_test_rate` for one orientation per matrix (P76 Thm B on the input encoding). -/
theorem oriented_test_rate {k : ℕ} (h1 : Programs.Measurable.OneOrientation P.mat P.tr)
    (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) {f : (Fin (d + k) → ℝ) → ℝ} (hm : Measurable f)
    (hf : Programs.Measurable.Controlled f) : P.TestRate f (P.regressionMean f) := by
  have hφ' (j : ℕ) : Programs.Measurable.Controlled (prefixGate (d + k) P.encGate j) := by
    by_cases hj : j < d + k
    · rw [show prefixGate (d + k) P.encGate j = P.encGate j from funext fun _ => ite_eq_left hj]
      exact P.encoded_controlled hφ j hj
    · rw [show prefixGate (d + k) P.encGate j = fun _ => 0 from funext fun _ => ite_eq_right hj]
      exact Programs.Measurable.controlled_const (k := j) 0
  obtain ⟨C, hC, hrow⟩ := P.decode_growth k
  exact P.testRate_of_prefix (tr' := P.encTr) hm (fun _ _ => rfl) fun ε hε =>
    Programs.Measurable.netsor_controlled_master_rate (mat := P.encMat) (σ := P.encScale) (P.enc_oriented h1)
      (prefixGate_measurable P.encGate_measurable) hφ' (hm.comp (P.decode_measurable k))
      (controlled_comp_of_growth (r := fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) hf hC hrow) hε

/-- `forward_row_law` for one orientation per matrix: no input is retained in the opposite class. -/
theorem oriented_row_law {k : ℕ} (h1 : Programs.Measurable.OneOrientation P.mat P.tr)
    (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) :
    (P.encodedLaw k).map (fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) =
      (stdPi (d + k)).map (P.gaussianRow k) := by
  obtain ⟨hm, h₂⟩ := P.encoded_moments hφ
  refine P.decoded_gaussian k hm h₂ fun j _ t ht => ?_
  exact absurd (Programs.Measurable.mem_retained_iff.1 ht).2.1
    (Programs.Measurable.cls_ne_oppClass (P.enc_oriented h1) t j)

end Oriented

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (hm : ∀ k, Measurable (φ k)) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (hS : S.PosSemidef)
include hm hS

/-- The program on M matrices with input rows N(μ, S), as a `RowProgram` that never uses its zero matrix. -/
abbrev ofIV : RowProgram M d := ⟨fun j => (mat j).castSucc, tr, σ, φ, hm, μ, S, hS⟩

lemma scale_ofIV : (ofIV mat tr σ φ hm μ S hS).scale = σ :=
  funext fun j => ite_eq_right (Fin.castSucc_lt_last (mat j)).ne

lemma row_ofIV (k : ℕ) {n : ℕ} (q : Draw M d n) (i : Fin n) :
    (ofIV mat tr σ φ hm μ S hS).row k q i =
      Fin.append (q.1 i) (IV.gvarsV mat tr σ (IV.liftV φ) IV.zeroV n q.1 k q.2 i) := by
  rw [row, scale_ofIV, gvarsV_castSucc]

lemma gaussianRow_ofIV (k : ℕ) :
    (ofIV mat tr σ φ hm μ S hS).gaussianRow k = IV.zBP mat tr σ φ μ (CFC.sqrt S) k := by
  rw [gaussianRow, scale_ofIV, zBP_castSucc]

/-- `eqn:extendedMuSigma` [L:466, F:179-189] for the program's Gaussian row with Borel controlled gates: Cov(v) = S,
    v uncorrelated with the G-vars, E Z_s Z_t = σ_s σ_t E φ_s φ_t(Z) within a class (matrix and orientation). -/
theorem gaussian_cov {K : ℕ} (hφ : ∀ j < K, Programs.Measurable.Controlled (φ j)) :
    let Z := IV.zBP mat tr σ φ μ (CFC.sqrt S) K
    (∀ i j : Fin d, ∫ ξ, (Z ξ (Fin.castAdd K i) - μ i) * (Z ξ (Fin.castAdd K j) - μ j) ∂stdPi (d + K) = S i j) ∧
    (∀ (i : Fin d) (t : Fin K), ∫ ξ, (Z ξ (Fin.castAdd K i) - μ i) * Z ξ (Fin.natAdd d t) ∂stdPi (d + K) = 0) ∧
    ∀ s t : Fin K, ∫ ξ, Z ξ (Fin.natAdd d s) * Z ξ (Fin.natAdd d t) ∂stdPi (d + K) =
      if mat s = mat t ∧ tr s = tr t then σ s * σ t *
        ∫ ξ, φ s (fun c => Z ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le d) c)) *
          φ t (fun c => Z ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le d) c)) ∂stdPi (d + K)
      else 0 := by
  obtain ⟨h1, h2⟩ := (ofIV mat tr σ φ hm μ S hS).encoded_moments hφ
  have h₂ : ∀ j < d + K, ∀ t ≤ j, MemLp (inp (IV.encSig σ d) (IV.encPhiP μ (CFC.sqrt S) φ) j t) 2
      (choleskyLaw (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) (IV.encPhiP μ (CFC.sqrt S) φ) j) := by
    intro j hj t ht
    have h := h2 j hj t ht
    rwa [encScale, scale_ofIV, encMat, choleskyLaw_castSucc] at h
  obtain ⟨hv, hx, hg⟩ := zBP_cov mat tr σ φ μ (CFC.sqrt S) h1 h₂
  have hsym (i j : Fin d) : CFC.sqrt S j i = CFC.sqrt S i j := by
    simpa using (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg S)).isHermitian.apply i j
  refine ⟨fun i j => (hv i j).trans ?_, hx, hg⟩
  rw [← congrFun (congrFun (CFC.sqrt_mul_sqrt_self S hS.nonneg) i) j, Matrix.mul_apply]
  exact sum_congr rfl fun l _ => by rw [hsym l j]

/-- The C/n² rate to the Gaussian mean of a controlled test, in the program's own terms: integrability, the rate
    and a.s. convergence under every coupling of the input rows and matrices. -/
theorem gaussian_limit {K : ℕ} {ψ : (Fin (d + K) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Programs.Measurable.Controlled ψ)
    (h : (ofIV mat tr σ φ hm μ S hS).TestRate ψ ((ofIV mat tr σ φ hm μ S hS).meanTest ψ)) :
    Integrable (fun ξ => ψ (IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ)) (stdPi (d + K)) ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
      IV.ivLaw M n μ S {q | ε ≤ |(∑ j, ψ (Fin.append (q.1 j) (IV.gvarsV mat tr σ (IV.liftV φ) IV.zeroV n q.1 K q.2 j)))
        / n - ∫ ξ, ψ (IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ) ∂stdPi (d + K)|} ≤ C / (n : ENNReal) ^ 2) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = IV.ivLaw M n μ S) →
      ∀ᵐ ω ∂P, Tendsto (fun n => (∑ j, ψ (Fin.append ((q n ω).1 j)
        (IV.gvarsV mat tr σ (IV.liftV φ) IV.zeroV n (q n ω).1 K (q n ω).2 j))) / n) atTop
        (𝓝 (∫ ξ, ψ (IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ) ∂stdPi (d + K))) := by
  rw [meanTest, gaussianRow_ofIV] at h
  refine ⟨integrable_zBP mat tr σ φ μ (CFC.sqrt S) K hψm hψ, fun ε hε => ?_, fun P q hq hlaw => ?_⟩
  · simpa only [row_ofIV, Rate.InvSqRate] using h ε hε
  · simpa only [row_ofIV] using (ofIV mat tr σ φ hm μ S hS).testRate_ae h P q ⟨hS, hq, hlaw⟩

end RowProgram

end TensorEngine.TPCor
