/- Proof of `fresh_readout_clt_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.Blocks.CondGauss

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine

open TopKLimit Blocks Programs

private lemma matrixGaussian {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (A : Matrix β α ℝ) :
    (stdG α).map (fun q => WithLp.toLp 2 (A *ᵥ q)) =
      multivariateGaussian 0 (A * A.transpose) := by
  change (stdG α).map (matCLM A ∘ WithLp.toLp 2) = _
  rw [← Measure.map_map (matCLM A).continuous.measurable (by fun_prop), stdG_map_toLp, rows_gauss]

private lemma empiricalBlockGram {N M n : ℕ} (H : Fin M → Fin n → ℝ) :
    bdMat (ι := Fin N) (fun j i => H j i / Real.sqrt n) *
        (bdMat (ι := Fin N) (fun j i => H j i / Real.sqrt n)).transpose =
      kronK (fun j j' => (1 / (n : ℝ)) * ∑ i, H j i * H j' i) := by
  ext a b
  rw [bdMat_gram]
  unfold kronK
  congr 1
  simp_rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n), ← Finset.sum_div]
  ring

/-- Characteristic functions of the Gaussian mixture factor in the limit: replacing
its random covariance by the limiting covariance incurs a bounded error vanishing in probability. -/
private lemma mixtureCharLimit {Ω : ℕ → Type} [∀ n, MeasurableSpace (Ω n)]
    (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
    {ι : Type} [Fintype ι] [DecidableEq ι]
    (G : ∀ n, Ω n → Matrix ι ι ℝ) (K : Matrix ι ι ℝ)
    (hGm : ∀ n, Measurable (G n)) (hG : ∀ n ω, (G n ω).PosSemidef) (hK : K.PosSemidef)
    (hlim : ∀ a b, Programs.CvP P (fun n ω => G n ω a b) (K a b))
    (t : EuclideanSpace ℝ ι) (V : ∀ n, Ω n → ℂ) (hVm : ∀ n, AEMeasurable (V n) (P n))
    (hVb : ∀ n ω, ‖V n ω‖ ≤ 1) (v : ℂ)
    (hV : Tendsto (fun n => ∫ ω, V n ω ∂P n) atTop (𝓝 v)) :
    Tendsto (fun n => ∫ ω, charFun (multivariateGaussian 0 (G n ω)) t * V n ω ∂P n)
      atTop (𝓝 (charFun (multivariateGaussian 0 K) t * v)) := by
  let c (S : Matrix ι ι ℝ) : ℂ :=
    Complex.exp (-((WithLp.ofLp t ⬝ᵥ S *ᵥ WithLp.ofLp t : ℝ) : ℂ) / 2)
  have hc : Continuous c := by
    unfold c dotProduct Matrix.mulVec
    fun_prop
  have hc_eq (S : Matrix ι ι ℝ) (hS : S.PosSemidef) :
      charFun (multivariateGaussian 0 S) t = c S := by
    simp [charFun_multivariateGaussian hS, c, neg_div]
  simp_rw [hc_eq _ (hG _ _), hc_eq _ hK]
  have hc_bound (S : Matrix ι ι ℝ) (hS : S.PosSemidef) : ‖c S‖ ≤ 1 :=
    hc_eq S hS ▸ norm_charFun_le_one t
  let D (n : ℕ) (ω : Ω n) := ‖c (G n ω) - c K‖
  have hDm (n : ℕ) : Measurable (D n) := ((hc.measurable.comp (hGm n)).sub measurable_const).norm
  have hDb (n : ℕ) (ω : Ω n) : D n ω ≤ 2 :=
    (norm_sub_le _ _).trans
      ((add_le_add (hc_bound _ (hG n ω)) (hc_bound _ hK)).trans_eq (by norm_num))
  let F (z : ι × ι → ℝ) := ‖c (fun i j => z (i, j)) - c K‖
  have hF : Continuous F := by
    exact (hc.comp (continuous_pi fun i => continuous_pi fun j => continuous_apply (i, j))).sub
      continuous_const |>.norm
  have hDlim : Tendsto (fun n => ∫ ω, D n ω ∂P n) atTop (𝓝 0) := by
    refine integral_tendsto_of_cvp P D hDm (by norm_num : (0 : ℝ) ≤ 2) (fun n ω => ?_) ?_
    · exact (abs_of_nonneg (norm_nonneg _)).trans_le (hDb n ω)
    · have h := CvP.comp_pi (κ := ι × ι) (fun a => hlim a.1 a.2) F hF.continuousAt
      have hzero : F (fun a => K a.1 a.2) = 0 := by simp [F]
      rw [hzero] at h
      exact h
  have hi (n : ℕ) : Integrable (V n) (P n) :=
    Integrable.of_bound (hVm n).aestronglyMeasurable 1 (ae_of_all _ (hVb n))
  have hi' (n : ℕ) : Integrable (fun ω => c (G n ω) * V n ω) (P n) :=
    Integrable.of_bound ((hc.measurable.comp (hGm n)).aemeasurable.mul (hVm n)).aestronglyMeasurable
      1 (ae_of_all _ fun ω => by
        rw [norm_mul]
        exact mul_le_one₀ (hc_bound _ (hG n ω)) (norm_nonneg _) (hVb n ω))
  have herr : Tendsto (fun n => (∫ ω, c (G n ω) * V n ω ∂P n) -
      c K * ∫ ω, V n ω ∂P n) atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    refine squeeze_zero (fun _ => norm_nonneg _) (fun n => ?_) hDlim
    rw [← integral_const_mul, ← integral_sub (hi' n) ((hi n).const_mul _)]
    refine norm_integral_le_of_norm_le
      (Integrable.of_bound (hDm n).aestronglyMeasurable 2
        (ae_of_all _ fun ω => (Real.norm_of_nonneg (norm_nonneg _)).trans_le (hDb n ω))) ?_
    exact ae_of_all _ fun ω => by
      rw [← sub_mul, norm_mul]
      exact mul_le_of_le_one_right (norm_nonneg _) (hVb n ω)
  simpa only [sub_add_cancel, zero_add] using herr.add (hV.const_mul (c K))

theorem fresh_readout_clt_identity_holds : fresh_readout_clt_identity := by
  classical
  intro N M m Ω _ P _ h hhm K R hR hK Y μY _ hY
  have hweight (n : ℕ) : IsProbabilityMeasure (Limits.weightLaw N n) := by
    rw [← stdG_nested]
    infer_instance
  let X (n : ℕ) (p : Ω n × (Fin N → Fin n → ℝ)) :=
    ((fun e j => (1 / Real.sqrt n) * ∑ i, p.2 e i * h n p.1 j i), Y n p.1)
  have hXm (n : ℕ) : AEMeasurable (X n) ((P n).prod (Limits.weightLaw N n)) := by
    refine Measurable.aemeasurable ?_ |>.prodMk (hY.1 n).comp_fst
    exact measurable_pi_iff.mpr fun e => measurable_pi_iff.mpr fun j =>
      (Finset.measurable_sum _ fun i _ =>
        ((measurable_pi_apply i).comp ((measurable_pi_apply e).comp measurable_snd)).mul
          ((measurable_pi_apply i).comp ((measurable_pi_apply j).comp
            ((hhm n).comp measurable_fst)))).const_mul _
  refine ⟨hXm, ?_⟩
  -- Use Euclidean coordinates for Lévy's theorem, then return to the original arrays.
  let E := EuclideanSpace ℝ (Fin N × Fin M)
  let F := EuclideanSpace ℝ (Fin m)
  let J := WithLp 2 (E × F)
  let pack (x : (Fin N → Fin M → ℝ) × (Fin m → ℝ)) : J :=
    WithLp.toLp 2 (WithLp.toLp 2 (fun a => x.1 a.1 a.2), WithLp.toLp 2 x.2)
  let unpack (z : J) : (Fin N → Fin M → ℝ) × (Fin m → ℝ) :=
    (fun e j => WithLp.ofLp (WithLp.ofLp z).1 (e, j), WithLp.ofLp (WithLp.ofLp z).2)
  have hp : Continuous pack := by
    unfold pack E F J
    fun_prop
  have hu : Continuous unpack := by
    unfold unpack E F J
    fun_prop
  let ν := (gaussField N R).prod μY
  have hfield : IsProbabilityMeasure (gaussField N R) := by
    unfold gaussField
    infer_instance
  have hν : IsProbabilityMeasure ν := inferInstanceAs (IsProbabilityMeasure ((gaussField N R).prod μY))
  let μ (n : ℕ) := (P n).prod (Limits.weightLaw N n)
  have hpm (n : ℕ) : AEMeasurable (pack ∘ X n) (μ n) :=
    hp.measurable.comp_aemeasurable (hXm n)
  let laws (n : ℕ) : ProbabilityMeasure J :=
    ⟨(μ n).map (pack ∘ X n), inferInstance⟩
  let law : ProbabilityMeasure J := ⟨ν.map pack, inferInstance⟩
  have hw : Tendsto laws atTop (𝓝 law) := by
    apply ProbabilityMeasure.tendsto_of_tendsto_charFun
    intro t
    let A (n : ℕ) (ω : Ω n) : Matrix (Fin N × Fin M) (Fin N × Fin n) ℝ :=
      bdMat (fun j i => h n ω j i / Real.sqrt n)
    let B : Matrix (Fin N × Fin M) (Fin N × Fin M) ℝ := bdMat R
    let G (n : ℕ) (ω : Ω n) := A n ω * (A n ω).transpose
    let K' := B * B.transpose
    have hG_eq (n : ℕ) (ω : Ω n) :
        G n ω = kronK (fun j j' => (1 / (n : ℝ)) * ∑ i, h n ω j i * h n ω j' i) :=
      empiricalBlockGram (h n ω)
    have hK_eq : K' = kronK K := by
      ext a b
      rw [show K' a b = _ from bdMat_gram R a b]
      simp only [kronK, hR]
    have hGm (n : ℕ) : Measurable (G n) := by
      have he : G n = fun ω => kronK (fun j j' =>
          (1 / (n : ℝ)) * ∑ i, h n ω j i * h n ω j' i) := funext (hG_eq n)
      rw [he]
      refine measurable_pi_iff.mpr fun a => measurable_pi_iff.mpr fun b => ?_
      unfold kronK
      split_ifs
      · exact (Finset.measurable_sum _ fun i _ =>
          (((measurable_pi_apply i).comp (measurable_pi_apply a.2)).comp (hhm n)).mul
            (((measurable_pi_apply i).comp (measurable_pi_apply b.2)).comp (hhm n))).const_mul _
      · exact measurable_const
    have hGlim (a b : Fin N × Fin M) : Programs.CvP P (fun n ω => G n ω a b) (K' a b) := by
      simp_rw [hG_eq, hK_eq, kronK]
      by_cases hab : a.1 = b.1
      · simpa only [hab, if_true] using hK a.2 b.2
      · simp only [hab, if_false]
        intro ε hε
        simp [not_le.mpr hε]
    let phase (y : Fin m → ℝ) : ℂ :=
      Complex.exp ((⟪(WithLp.toLp 2 y : F), (WithLp.ofLp t).2⟫ : ℝ) * Complex.I)
    have hphase : Continuous phase := by
      unfold phase F
      fun_prop
    have hnorm (y : Fin m → ℝ) : ‖phase y‖ = 1 := Complex.norm_exp_ofReal_mul_I _
    have hphaseLim : Tendsto (fun n => ∫ ω, phase (Y n ω) ∂P n) atTop
        (𝓝 (∫ y, phase y ∂μY)) := by
      have hd : TendstoInDistribution Y atTop id P μY :=
        (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ hY.1 aemeasurable_id).mpr
          (fun f => hY.2 f f.continuous ⟨‖f‖, fun x => (Real.norm_eq_abs _).symm.trans_le (f.norm_coe_le_norm x)⟩)
      let f : BoundedContinuousFunction (Fin m → ℝ) ℂ :=
        BoundedContinuousFunction.mkOfBound ⟨phase, hphase⟩ 2 (fun x y => by
          rw [dist_eq_norm]
          change ‖phase x - phase y‖ ≤ 2
          exact (norm_sub_le _ _).trans (by rw [hnorm, hnorm]; norm_num))
      exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℂ hY.1 aemeasurable_id).mp hd f
    have hmix := mixtureCharLimit P G K' hGm (fun n ω => posSemidef_mul_transpose (A n ω))
      (posSemidef_mul_transpose B) hGlim (WithLp.ofLp t).1 (fun n ω => phase (Y n ω))
      (fun n => hphase.measurable.comp_aemeasurable (hY.1 n)) (fun _ _ => (hnorm _).le) _ hphaseLim
    -- Integrate the fresh weights first: for every fixed sample the readout is exactly Gaussian.
    have hchar (n : ℕ) : charFun (laws n : Measure J) t =
        ∫ ω, charFun (multivariateGaussian 0 (G n ω)) (WithLp.ofLp t).1 * phase (Y n ω) ∂P n := by
      change charFun ((μ n).map (pack ∘ X n)) t = _
      let χ (z : J) := Complex.exp ((⟪z, t⟫ : ℝ) * Complex.I)
      have hχ : Continuous χ := by unfold χ; fun_prop
      rw [show charFun ((μ n).map (pack ∘ X n)) t = ∫ z, χ z ∂(μ n).map (pack ∘ X n) from rfl,
        integral_map (hpm n) hχ.aestronglyMeasurable]
      let ψ (z : E) := Complex.exp ((⟪z, (WithLp.ofLp t).1⟫ : ℝ) * Complex.I)
      have hψ : Continuous ψ := by unfold ψ; fun_prop
      have hi : Integrable (fun p => χ ((pack ∘ X n) p)) ((P n).prod (Limits.weightLaw N n)) :=
        Integrable.of_bound (hχ.measurable.comp_aemeasurable (hpm n)).aestronglyMeasurable 1
          (ae_of_all _ fun _ => (Complex.norm_exp_ofReal_mul_I _).le)
      rw [integral_prod _ hi]
      apply integral_congr_ae
      refine ae_of_all _ fun ω => ?_
      have hfactor (q : Fin N → Fin n → ℝ) :
          Complex.exp ((⟪pack (X n (ω, q)), t⟫ : ℝ) * Complex.I) =
            ψ (WithLp.toLp 2 (fun a => (X n (ω, q)).1 a.1 a.2)) * phase (Y n ω) := by
        rw [WithLp.prod_inner_apply]
        simp only [pack, Complex.ofReal_add, add_mul, Complex.exp_add]
        rfl
      simp_rw [χ, Function.comp_apply, hfactor, integral_mul_const]
      congr 1
      let u (q : Fin N → Fin n → ℝ) := ψ (WithLp.toLp 2 (fun a => (X n (ω, q)).1 a.1 a.2))
      have hum : Measurable u := hψ.measurable.comp (by unfold X; fun_prop)
      have hnest : Measurable (fun (q : Fin N × Fin n → ℝ) (e : Fin N) (i : Fin n) => q (e, i)) :=
        measurable_pi_iff.mpr fun e => measurable_pi_iff.mpr fun i => measurable_pi_apply (e, i)
      change (∫ q, u q ∂Limits.weightLaw N n) = _
      rw [← stdG_nested, integral_map hnest.aemeasurable hum.aestronglyMeasurable]
      have hrow (q : Fin N × Fin n → ℝ) :
          (fun a : Fin N × Fin M => (X n (ω, fun e i => q (e, i))).1 a.1 a.2) = A n ω *ᵥ q := by
        funext a
        rw [show (A n ω *ᵥ q) a = _ from bdMat_mulVec _ _ _]
        simp only [X, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      let L (q : Fin N × Fin n → ℝ) : E := WithLp.toLp 2 (A n ω *ᵥ q)
      have hLm : Measurable L :=
        (by fun_prop : Measurable (WithLp.toLp 2 : (Fin N × Fin M → ℝ) → E)).comp
          (measurable_mulVec (A n ω))
      calc
        _ = ∫ q, ψ (L q) ∂stdG (Fin N × Fin n) := by
          apply integral_congr_ae
          exact ae_of_all _ fun q => by simp only [u, L, hrow]
        _ = ∫ z, ψ z ∂(stdG (Fin N × Fin n)).map L :=
          (integral_map hLm.aemeasurable hψ.aestronglyMeasurable).symm
        _ = _ := by rw [show (stdG (Fin N × Fin n)).map L = _ from matrixGaussian (A n ω)]; rfl
    -- At the limiting covariance the readout has the law of the specified factor R.
    have hchar₀ : charFun (law : Measure J) t =
        charFun (multivariateGaussian 0 K') (WithLp.ofLp t).1 * ∫ y, phase y ∂μY := by
      let p₁ (x : Fin N → Fin M → ℝ) : E := WithLp.toLp 2 (fun a => x a.1 a.2)
      let p₂ : (Fin m → ℝ) → F := WithLp.toLp 2
      have hp₁ : Measurable p₁ := by unfold p₁; fun_prop
      have hp₂ : Measurable p₂ := by unfold p₂; fun_prop
      change charFun (ν.map pack) t = _
      rw [show pack = WithLp.toLp 2 ∘ Prod.map p₁ p₂ from rfl,
        ← Measure.map_map (by fun_prop) (hp₁.prodMap hp₂),
        show ν = (gaussField N R).prod μY from rfl,
        ← Measure.map_prod_map _ _ hp₁ hp₂, charFun_prod]
      have hgauss : (gaussField N R).map p₁ = multivariateGaussian 0 K' := by
        unfold gaussField
        rw [Measure.map_map hp₁ (by fun_prop)]
        rw [← matrixGaussian B]
        apply congrArg (fun f => (stdG (Fin N × Fin M)).map f)
        funext q
        apply congrArg (WithLp.toLp 2)
        funext a
        exact (bdMat_mulVec R q a).symm
      let χ (z : F) := Complex.exp ((⟪z, (WithLp.ofLp t).2⟫ : ℝ) * Complex.I)
      have hχ : Continuous χ := by unfold χ; fun_prop
      have hy : charFun (μY.map p₂) (WithLp.ofLp t).2 = ∫ y, phase y ∂μY :=
        integral_map hp₂.aemeasurable hχ.aestronglyMeasurable
      rw [hgauss, hy]
    simpa only [hchar, hchar₀] using hmix
  intro g hg ⟨C, hC⟩
  let f : BoundedContinuousFunction J ℝ :=
    BoundedContinuousFunction.mkOfBound ⟨g ∘ unpack, hg.comp hu⟩ (2 * C) (fun x y => by
      rw [Real.dist_eq]
      change |g (unpack x) - g (unpack y)| ≤ 2 * C
      exact (abs_sub _ _).trans ((add_le_add (hC _) (hC _)).trans_eq (by ring)))
  have htest := ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.mp hw f
  change Tendsto (fun n => ∫ z, g (unpack z) ∂(μ n).map (pack ∘ X n)) atTop
    (𝓝 (∫ z, g (unpack z) ∂ν.map pack)) at htest
  have he (n : ℕ) : (∫ z, g (unpack z) ∂(μ n).map (pack ∘ X n)) =
      ∫ p, g (X n p) ∂μ n :=
    integral_map (hpm n) (hg.comp hu).aestronglyMeasurable
  have he₀ : (∫ z, g (unpack z) ∂ν.map pack) = ∫ x, g x ∂ν :=
    integral_map hp.measurable.aemeasurable (hg.comp hu).aestronglyMeasurable
  simpa only [he, he₀] using htest

end TensorEngine
