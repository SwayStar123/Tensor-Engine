/- The limit of the Borel VarDim forward theorem is TP1's Gaussian expectation (gaps G5a, G9; target (a)).

   For a forward program with Borel inputs in L² of the limit rows: the regression law μ_T of the padded program is
   the Cholesky law of L_T ξ, ξ ~ N(0, I) (`limLaw_eq_choleskyLaw`, P76 (2.4) = [L:466]); within each matrix
   Σ_s L_as L_bs is the limit Gram entry and 0 across matrices (`refFactor_inner`, Gram–Schmidt in L²); hence
   L_k ξ has the law N(0, Σ_k) of the first k hats of the recursion Z_VarDim at unit ratios (`map_refFactor`, by
   strong induction: entry (a, b) of Σ_k is E[X_a X_b] under N(0, Σ_max(a,b)), the stage's coefficients vanish for
   a forward program), and E_μ_T ψ_c = E_(Z ~ N(0, Σ_T)) ψ(Z_c) = `S.realLimit (fun _ => 1) c ψ`
   (`integral_limLaw_eq_realLimit`). No continuity of φ or ψ is used. -/
import TensorEngine.Proofs.TPCor.GaussianInnovation
import TensorEngine.Proofs.VardimRate.BorelRate

open MeasureTheory ProbabilityTheory Finset
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable

lemma limStage_false {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) :
    ∀ k, limStage (cls mat fun _ => false) σ φ k = limStage mat σ φ k
  | 0 => funext fun a => a.elim0
  | k + 1 => by
    funext a t
    simp only [limStage, limStage_false mat σ φ k, cholRec_false]

lemma cls_false_ne_oppClass {M : ℕ} (mat : ℕ → Fin M) (s t : ℕ) :
    cls mat (fun _ => false) s ≠ oppClass mat (fun _ => false) t := fun h =>
  absurd (congrArg Fin.val h) (by simp [cls, oppClass, bClass]; omega)

variable {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ}

/-- The regression law of the padded forward program is the Cholesky law (P76 (2.4) is [L:466] here). -/
theorem limLaw_eq_choleskyLaw {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc) (hm : ∀ j, Measurable (rowGate S T j))
    (k : ℕ) : limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 k =
      TPCor.choleskyLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    exact TPCor.regression_law_eq_cholesky _ _ _ _ hm k (fun j hj t _ => ih j hj ▸ hT.memLp_inp (k := j) hm t)
      fun j _ t ht => absurd (mem_retained_iff.1 ht).2.1 (cls_false_ne_oppClass S.mat t j)

/-- The regression law is the law of the reference row L_k ξ, ξ ~ N(0, I). -/
theorem limLaw_eq_map_refFactor {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc) (hm : ∀ j, Measurable (rowGate S T j))
    (k : ℕ) : limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 k = (stdPi k).map (mv (refFactor S T k)) := by
  rw [limLaw_eq_choleskyLaw S hT hm, TPCor.choleskyLaw, limStage_false]

/-- The inputs on the reference rows L_k ξ are in L², from a test class containing them. -/
lemma memLp_inp_refFactor {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc) (hm : ∀ j, Measurable (rowGate S T j))
    (k a : ℕ) : MemLp (fun ξ => inp (fun _ => 1) (rowGate S T) k a (mv (refFactor S T k) ξ)) 2 (stdPi k) := by
  have h := hT.memLp_inp (k := k) hm a
  rwa [limLaw_eq_map_refFactor S hT hm, memLp_map_measure_iff (measurable_inp hm k a).aestronglyMeasurable
    (continuous_mv _).measurable.aemeasurable] at h

/-- Σ_s L_as L_bs is the within-matrix limit Gram entry and 0 across matrices (Gram–Schmidt in L²). -/
theorem refFactor_inner (hm : ∀ j, Measurable (rowGate S T j)) {k : ℕ}
    (h2 : ∀ a, MemLp (fun ξ => inp (fun _ => 1) (rowGate S T) k a (mv (refFactor S T k) ξ)) 2 (stdPi k))
    (a b : Fin k) : ∑ s, refFactor S T k a s * refFactor S T k b s =
      if S.mat a = S.mat b then limGram (fun _ => 1) (rowGate S T) (refFactor S T k) a b else 0 := by
  set c := cls S.mat fun _ => false
  set Γ := limGram (fun _ => 1) (rowGate S T) (refFactor S T k)
  have hL : ∀ a s : Fin k, refFactor S T k a s = cholRec c Γ a s := fun a s => by
    have h := TPCor.limStage_eq_cholRec_borel S.mat (fun _ => false) (fun _ => 1) (rowGate S T) hm k a s
    rwa [limStage_false] at h
  let X : ℕ → Lp ℝ 2 (stdPi k) := fun a => (h2 a).toLp _
  have hΓ : gramB (innerₗ (Lp ℝ 2 (stdPi k))) X = Γ := by
    funext a b
    change ⟪X a, X b⟫ = Γ a b
    simp only [MeasureTheory.L2.inner_def, Γ, limGram]
    refine integral_congr_ae ?_
    filter_upwards [(h2 a).coeFn_toLp, (h2 b).coeFn_toLp] with ξ ha hb
    simp only [X, ha, hb, RCLike.inner_apply, conj_trivial]
    ring
  simp_rw [hL]
  by_cases hab : S.mat a = S.mat b
  · rw [← hΓ]
    simp only [hab, ↓reduceIte]
    exact cholesky_inner_of_gram c X b.isLt ((cls_false_iff S.mat).2 hab)
  · simp only [hab, ↓reduceIte]
    refine sum_eq_zero fun s _ => ?_
    by_cases hs : c s = c a
    · have hsb : c s ≠ c b := fun h => hab ((cls_false_iff S.mat).1 (hs.symm.trans h))
      rw [cholRec_eq_zero_of_ne c Γ hsb, mul_zero]
    · rw [cholRec_eq_zero_of_ne c Γ hs, zero_mul]

/-- A forward program has no correction coefficients at unit ratios. -/
lemma stage_coef_zero (hf : S.Forward T) : ∀ k ≤ T, ∀ i j, (S.stage (fun _ => 1) k).coef i j = 0
  | 0, _, _, _ => rfl
  | k + 1, hk, i, j => by
    have hkT : k < T := hk
    have hcross : (S.stage (fun _ => 1) k).cross S k = 0 := by
      funext t
      have hr : ¬ S.reverse k t := fun h => h.2 ((hf t (t.isLt.trans hkT)).trans (hf k hkT).symm)
      simp [Stage.cross, hr]
    simp only [Spec.stage, Stage.step, Stage.coefVec, hcross, Matrix.mulVec_zero, smul_zero,
      stage_coef_zero hf k hkT.le i j]
    split_ifs <;> rfl

lemma row_zero (h : ℕ → ℝ) : ∀ k, S.row (fun _ _ => 0) h k = fun t : Fin k => h t
  | 0 => funext fun t => t.elim0
  | k + 1 => by
    funext t
    refine Fin.lastCases ?_ (fun t => ?_) t
    · simp [Spec.row]
    · simp [Spec.row, row_zero h k]

/-- The stage rows of a forward program are the hats. -/
lemma stage_row (hf : S.Forward T) {k : ℕ} (hk : k ≤ T) (h : ℕ → ℝ) (i : ℕ) :
    S.row (S.stage (fun _ => 1) k).coef h i = fun t : Fin i => h t := by
  rw [S.row_congr (a' := fun _ _ => 0) (h' := h) (fun i' _ j => stage_coef_zero S hf k hk i' j) fun _ _ => rfl,
    row_zero]

/-- Instruction i's input on padded hats is the program input on the first m coordinates. -/
lemma rowInput_padHats {m i : ℕ} (hi : i ≤ m) (hiT : i < T) (v : EuclideanSpace ℝ (Fin m)) :
    S.rowInput (fun t : Fin i => padHats v t) i = inp (fun _ => 1) (rowGate S T) m i v := by
  simp only [inp, hi, ↓reduceDIte, one_mul, rowGate, hiT, ↓reduceIte]
  congr 1
  funext t
  simp only [padHats, t.isLt.trans_le hi, ↓reduceDIte]
  rfl

lemma measurable_toLp_mv {k : ℕ} (L : Fin k → Fin k → ℝ) :
    Measurable fun ξ : Fin k → ℝ => WithLp.toLp 2 fun t : Fin k => mv L ξ t :=
  (WithLp.measurable_toLp 2 _).comp (continuous_mv L).measurable

/-- The limit Gram entries of inputs a, b ≤ m do not change past stage m. -/
lemma refGram_of_le (hm : ∀ j, Measurable (rowGate S T j)) {a b m : ℕ} (ha : a ≤ m) (hb : b ≤ m) {k : ℕ}
    (hmk : m ≤ k) : refGram S T k a b = refGram S T m a b := by
  induction k, hmk using Nat.le_induction with
  | base => rfl
  | succ j hmj ih =>
    have h := TPCor.limGram_succ_borel S.mat (fun _ => false) (fun _ => 1) (rowGate S T) hm (ha.trans hmj)
      (hb.trans hmj)
    rw [limStage_false, limStage_false] at h
    exact h.trans ih

/-- **The reference rows have the stage law**: L_k ξ ~ N(0, Σ_k) for k ≤ T. -/
theorem map_refFactor (hf : S.Forward T) (hm : ∀ j, Measurable (rowGate S T j))
    (h2 : ∀ k ≤ T, ∀ a, MemLp (fun ξ => inp (fun _ => 1) (rowGate S T) k a (mv (refFactor S T k) ξ)) 2 (stdPi k)) :
    ∀ k ≤ T, (stdPi k).map (fun ξ => WithLp.toLp 2 fun t : Fin k => mv (refFactor S T k) ξ t) =
      multivariateGaussian 0 ((S.stage (fun _ => 1) k).hatCov k) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    set L := refFactor S T k
    -- entry (a, b) of Σ_k is the limit Gram entry within a matrix, 0 across matrices
    have hentry : ∀ a b : Fin k, (S.stage (fun _ => 1) k).hatCov k a b =
        if S.mat a = S.mat b then refGram S T k a b else 0 := by
      intro a b
      set m := max (a : ℕ) b
      have hmk : m < k := max_lt a.isLt b.isLt
      have hsame : S.sameClass a b ↔ S.mat a = S.mat b := by
        simp [Spec.sameClass, hf a (a.isLt.trans_le hk), hf b (b.isLt.trans_le hk)]
      have hexp : (S.stage (fun _ => 1) m).expect m (fun h => S.rowInput (S.row (S.stage (fun _ => 1) k).coef h a) a
          * S.rowInput (S.row (S.stage (fun _ => 1) k).coef h b) b) = refGram S T k a b := by
        have hF : ∀ v : EuclideanSpace ℝ (Fin m), S.rowInput (S.row (S.stage (fun _ => 1) k).coef (padHats v) a) a *
            S.rowInput (S.row (S.stage (fun _ => 1) k).coef (padHats v) b) b
            = inp (fun _ => 1) (rowGate S T) m a (WithLp.ofLp v) * inp (fun _ => 1) (rowGate S T) m b (WithLp.ofLp v) :=
          fun v => by
            rw [stage_row S hf hk, stage_row S hf hk,
              rowInput_padHats S (le_max_left _ _) (a.isLt.trans_le hk),
              rowInput_padHats S (le_max_right _ _) (b.isLt.trans_le hk)]
        have hmeas : Measurable fun v : EuclideanSpace ℝ (Fin m) =>
            inp (fun _ => 1) (rowGate S T) m a (WithLp.ofLp v) * inp (fun _ => 1) (rowGate S T) m b (WithLp.ofLp v) :=
          ((measurable_inp hm m a).mul (measurable_inp hm m b)).comp (WithLp.measurable_ofLp 2 _)
        rw [Stage.expect, funext hF, ← ih m hmk (hmk.le.trans hk),
          integral_map (measurable_toLp_mv _).aemeasurable hmeas.aestronglyMeasurable,
          refGram_of_le S hm (le_max_left _ _) (le_max_right _ _) hmk.le]
        rfl
      rw [Stage.hatCov, Matrix.of_apply, S.cov_eq (fun _ => 1) hmk (le_max_left _ _) (le_max_right _ _)
        ((max_choice (a : ℕ) b).imp Eq.symm Eq.symm), hexp]
      simp only [Spec.hatScale, div_one, one_mul]
      exact if_congr hsame rfl rfl
    have hcov : ∀ a b : Fin k, ∫ ξ, mv L ξ a * mv L ξ b ∂stdPi k = (S.stage (fun _ => 1) k).hatCov k a b :=
      fun a b => by rw [integral_mv_mul, refFactor_inner S hm (h2 k hk) a b, hentry]
    have hpsd : ((S.stage (fun _ => 1) k).hatCov k).PosSemidef := by
      have h := posSemidef_gram (μ := stdPi k) (fun a : Fin k => S.mat a) (fun _ => 1) (fun _ => zero_le_one)
        (fun a ξ => inp (fun _ => 1) (rowGate S T) k a (mv L ξ)) fun a b => (h2 k hk a).integrable_mul (h2 k hk b)
      convert h using 1
      ext a b
      rw [hentry, Matrix.of_apply, one_mul]
      rfl
    let A : (Fin k → ℝ) →L[ℝ] (Fin k → ℝ) := ContinuousLinearMap.pi fun a => ∑ s, L a s • ContinuousLinearMap.proj s
    have hG : HasGaussianLaw (fun ξ => WithLp.toLp 2 fun t : Fin k => eg (mv L ξ) t) (stdPi k) := by
      have : IsGaussian (stdPi k) := isGaussian_stdG (A := Fin k)
      have hA := (IsGaussian.hasGaussianLaw_id (μ := stdPi k)).map_fun A
      convert hA.toLp_pi 2 using 3 with ξ
      funext t
      simp [A, mv, eg_of_lt]
    have hmean : ∀ t : Fin k, ∫ ξ, eg (mv L ξ) t ∂stdPi k = 0 := fun t => by
      have hi : ∀ s, Integrable (fun ξ : Fin k → ℝ => L t s * ξ s) (stdPi k) := fun s =>
        ((memLp_coord (A := Fin k) s).integrable one_le_two).const_mul _
      simp only [eg_of_lt, mv]
      rw [integral_finsetSum _ fun s _ => hi s]
      refine sum_eq_zero fun s _ => ?_
      have h0 := integral_stdPi_coord (k := k) s measurable_id
      simp only [id] at h0
      rw [integral_const_mul, h0, integral_id_gaussianReal, mul_zero]
    have h := map_toLp_eq_multivariateGaussian (μ := stdPi k) (fun t ξ => eg (mv L ξ) t) hG hmean hpsd
      fun a b => by simpa only [eg_of_lt] using hcov a b
    simpa only [eg_of_lt] using h

/-- **The limit is TP1's Gaussian expectation**: E_μ_T ψ_c = E ψ(Z_c), Z ~ N(0, Σ_T) of the recursion at unit
    ratios, for a forward program with Borel inputs in a test class and a Borel ψ. -/
theorem integral_limLaw_eq_realLimit (hf : S.Forward T) {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc) (hm : ∀ j, Measurable (rowGate S T j))
    (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Measurable ψ) :
    ∫ u, classTest S c ψ u ∂limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T =
      S.realLimit (fun _ => 1) c ψ := by
  have hmap := map_refFactor S hf hm (fun k _ => memLp_inp_refFactor S hT hm k) T le_rfl
  have hcm := measurable_classTest S c hψ
  have hrow : ∀ h : EuclideanSpace ℝ (Fin T), ψ (S.realRow (fun _ => 1) T c h) = classTest S c ψ (WithLp.ofLp h) :=
    fun h => congrArg ψ (funext fun t => by simp [Spec.realRow, stage_row S hf le_rfl, padHats])
  rw [limLaw_eq_map_refFactor S hT hm, Spec.realLimit, ← hmap,
    integral_map (continuous_mv _).measurable.aemeasurable hcm.aestronglyMeasurable, funext hrow,
    integral_map (f := fun x : EuclideanSpace ℝ (Fin T) => classTest S c ψ (WithLp.ofLp x))
      (measurable_toLp_mv _).aemeasurable (hcm.comp (WithLp.measurable_ofLp 2 _)).aestronglyMeasurable]

end TensorEngine.VardimReal.Forward
