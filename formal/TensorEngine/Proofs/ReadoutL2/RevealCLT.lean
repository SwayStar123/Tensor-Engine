/- The executed one-step output on the training input is Gaussian around its limit, under the engine's init law
   (`Limits.weightLaw`): the engine's μP (1/n readout) extension of gpt-6-pro p24 (3.3). Linear-feature network
   (φ = id), m = 1/n, lrU = η_u n, lrV = η_v n; with g = ‖ξ‖²/d, c = ℓ'(0), c₂ = ℓ''(0) and ℓ' continuous and
   differentiable at 0:
     √n (f₁(ξ) + (η_u + η_v) g c) ⇒ N(0, g (1 − (η_u + η_v) g c₂ + η_u η_v g c²)² + 2 (η_u² + η_v²) g² c²)
   (`reveal_step_clt`). Route: the joint iid CLT of the row statistics (v h, v², h²) (`CLT.iid_joint_clt`), then
   Slutsky through `reveal_out_one`. The first variance term is f₀'s fluctuation, the second the even fluctuation of
   (Q(v), Q(h)), which vanishes when c = 0. Witness: `reveal_step_clt_witness`. p24 (3.3) is z₁ ⇒ (1 − η_u − η_x) G
   for a 1/√n readout z and loss z²/2; with z = √n f, SGD at lr η n on ℓ(f) = f²/2 is SGD at lr η on z²/2, so
   ℓ = f²/2 (c = 0, c₂ = 1) and g = 1 recover it. -/
import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.ReadoutL2.Moment
import TensorEngine.Proofs.ReadoutL2.Reveal

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.ReadoutL2

open Programs Programs.Training

variable {d : ℕ}

/-- The Gaussian moment E Z^k, Z ~ N(0, v). -/
def gm (v : NNReal) (k : ℕ) : ℝ := ∫ z, z ^ k ∂(gaussianReal 0 v)

lemma integrable_gauss_pow (v : NNReal) (k : ℕ) : Integrable (fun z : ℝ => z ^ k) (gaussianReal 0 v) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  have h := (memLp_id_gaussianReal' (μ := 0) (v := v) (k : ENNReal) (ENNReal.natCast_ne_top k)).integrable_norm_pow
    hk.ne'
  exact h.mono' (by fun_prop) (ae_of_all _ fun z => by simp [norm_pow])

/-- The row statistic h^a v^b of a row r = (U-row, v-entry), h = `hrow ξ r`. -/
def rstat (a b : ℕ) (ξ : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := hrow ξ r ^ a * vrow r ^ b

lemma measurable_rstat (a b : ℕ) (ξ : Fin d → ℝ) : Measurable (rstat a b ξ) := by
  unfold rstat hrow vrow
  fun_prop

lemma rstat_snoc (a b : ℕ) (ξ : Fin d → ℝ) (q : (Fin d → ℝ) × ℝ) :
    rstat a b ξ (Fin.snoc (α := fun _ => ℝ) q.1 q.2) = hinit ξ q.1 ^ a * q.2 ^ b := by
  simp [rstat, vrow, hrow, hinit]

/-- E[h^a v^b] = E_{N(0, g)}[Z^a] E_{N(0, 1)}[Z^b]. -/
lemma integral_rstat (a b : ℕ) (ξ : Fin d → ℝ) :
    ∫ r, rstat a b ξ r ∂(stdPi (d + 1)) = gm (gram ξ ξ).toNNReal a * gm 1 b := by
  rw [integral_row (measurable_rstat a b ξ).aestronglyMeasurable]
  simp only [rstat_snoc]
  rw [integral_prod_mul (fun u => hinit ξ u ^ a) (fun t => t ^ b), gm, gm, ← hinit_map ξ,
    integral_map (measurable_hinit ξ).aemeasurable (by fun_prop)]

lemma memLp_rstat (a b : ℕ) (ξ : Fin d → ℝ) : MemLp (rstat a b ξ) 2 (stdPi (d + 1)) := by
  have hm := measurable_rstat a b ξ
  refine (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2 ?_
  have hmp := measurePreserving_snocRow d
  rw [← hmp.map_eq, integrable_map_measure (by rw [hmp.map_eq]; exact (hm.pow_const 2).aestronglyMeasurable)
    hmp.measurable.aemeasurable]
  have hU : Integrable (fun u => hinit ξ u ^ (2 * a)) (stdPi d) := by
    have h := integrable_gauss_pow (gram ξ ξ).toNNReal (2 * a)
    rw [← hinit_map ξ, integrable_map_measure (by fun_prop) (measurable_hinit ξ).aemeasurable] at h
    exact h
  refine (hU.mul_prod (integrable_gauss_pow 1 (2 * b))).congr (ae_of_all _ fun q => ?_)
  simp only [Function.comp_apply, rstat_snoc]
  ring

lemma cov_rstat (a b a' b' : ℕ) (ξ : Fin d → ℝ) :
    cov[rstat a b ξ, rstat a' b' ξ; stdPi (d + 1)]
      = gm (gram ξ ξ).toNNReal (a + a') * gm 1 (b + b')
        - gm (gram ξ ξ).toNNReal a * gm 1 b * (gm (gram ξ ξ).toNNReal a' * gm 1 b') := by
  rw [covariance_eq_sub (memLp_rstat a b ξ) (memLp_rstat a' b' ξ)]
  have h : rstat a b ξ * rstat a' b' ξ = rstat (a + a') (b + b') ξ := by
    funext r
    simp only [Pi.mul_apply, rstat, pow_add]
    ring
  rw [h, integral_rstat, integral_rstat, integral_rstat]

lemma gram_self_nonneg (ξ : Fin d → ℝ) : 0 ≤ gram ξ ξ := by
  unfold gram
  exact div_nonneg (Finset.sum_nonneg fun j _ => mul_self_nonneg (ξ j)) (Nat.cast_nonneg d)

/-- The three row statistics: v h, v², h². -/
def revealStats (ξ : Fin d → ℝ) : Fin 3 → (Fin (d + 1) → ℝ) → ℝ := ![rstat 1 1 ξ, rstat 0 2 ξ, rstat 2 0 ξ]

lemma revealStats_cov (ξ : Fin d → ℝ) :
    CLT.testCov (stdPi (d + 1)) (revealStats ξ)
      = !![gram ξ ξ, 0, 0; 0, 2, 0; 0, 0, 2 * gram ξ ξ ^ 2] := by
  have hg : ((gram ξ ξ).toNNReal : ℝ) = gram ξ ξ := Real.coe_toNNReal _ (gram_self_nonneg ξ)
  have g0 : ∀ v, gm v 0 = 1 := fun v => by simp [gm]
  have g1 : ∀ v, gm v 1 = 0 := fun v => by simp [gm, integral_id_gaussianReal]
  have g2 : ∀ v, gm v 2 = v := integral_sq_gaussianReal_zero
  have g4 : ∀ v, gm v 4 = 3 * (v : ℝ) ^ 2 := Limits.integral_pow_four_gaussianReal
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [CLT.testCov, revealStats, cov_rstat, g0, g1, g2, g4, hg]
  all_goals norm_num [g2, g4, hg]
  all_goals ring_nf

/-- The one-step limit variance (p24 (3.3)'s (1 − η_u − η_x)² at c = 0, c2 = 1, g = 1); `c2` is ℓ''(0). -/
def revealVar (c c2 ηu ηv g : ℝ) : ℝ :=
  g * (1 - (ηu + ηv) * g * c2 + ηu * ηv * g * c ^ 2) ^ 2 + 2 * (ηu ^ 2 + ηv ^ 2) * g ^ 2 * c ^ 2

/-- √n (f₁ + (η_u+η_v) g ℓ'(0)) as a function of the centred row means z and t = 1/√n. -/
def revealMap (dloss : ℝ → ℝ) (ηu ηv g : ℝ) (p : EuclideanSpace ℝ (Fin 3) × ℝ) : ℝ :=
  p.1 0 - ηu * g * p.1 1 * dloss (p.2 * p.1 0) - ηv * p.1 2 * dloss (p.2 * p.1 0)
    + ηu * ηv * g * p.1 0 * dloss (p.2 * p.1 0) ^ 2 - (ηu + ηv) * g * p.1 0 * dslope dloss 0 (p.2 * p.1 0)

lemma continuous_revealMap {dloss : ℝ → ℝ} (hc : Continuous dloss) (hd : DifferentiableAt ℝ dloss 0)
    (ηu ηv g : ℝ) : Continuous (revealMap dloss ηu ηv g) := by
  have hD : Continuous (dslope dloss 0) := continuous_iff_continuousAt.2 fun b => by
    rcases eq_or_ne b 0 with rfl | hb
    · exact continuousAt_dslope_same.2 hd
    · exact (continuousAt_dslope_of_ne hb).2 hc.continuousAt
  have hx : Continuous (fun p : EuclideanSpace ℝ (Fin 3) × ℝ => p.2 * p.1 0) := by fun_prop
  unfold revealMap
  have := hc.comp hx
  have := hD.comp hx
  fun_prop

lemma reveal_alg (dl : ℝ → ℝ) (ηu ηv g s z0 z1 z2 : ℝ) (hs : s ≠ 0) :
    s * (s⁻¹ * z0 - ηu * dl (s⁻¹ * z0) * g * (1 + s⁻¹ * z1) - ηv * dl (s⁻¹ * z0) * (g + s⁻¹ * z2)
        + ηu * ηv * dl (s⁻¹ * z0) ^ 2 * g * (s⁻¹ * z0) + (ηu + ηv) * g * dl 0)
      = z0 - ηu * g * z1 * dl (s⁻¹ * z0) - ηv * z2 * dl (s⁻¹ * z0)
        + ηu * ηv * g * z0 * dl (s⁻¹ * z0) ^ 2 - (ηu + ηv) * g * z0 * dslope dl 0 (s⁻¹ * z0) := by
  have h := sub_smul_dslope dl 0 (s⁻¹ * z0)
  rw [smul_eq_mul, sub_zero] at h
  have hc : dl 0 = dl (s⁻¹ * z0) - s⁻¹ * z0 * dslope dl 0 (s⁻¹ * z0) := by linarith
  rw [hc]
  field_simp
  ring

/-- The statistic on the executed step equals `revealMap` at (joint fluctuation, 1/√n). -/
lemma reveal_stat_eq {n : ℕ} (hn : 0 < n) (dloss : ℝ → ℝ) (ηu ηv : ℝ) (ξ : Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) :
    Real.sqrt n * (outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) (Ue E) (ve E) ξ ξ
        + (ηu + ηv) * gram ξ ξ * dloss 0)
      = revealMap dloss ηu ηv (gram ξ ξ)
          (CLT.jointFluctuation (stdPi (d + 1)) (revealStats ξ) n E, (Real.sqrt n)⁻¹) := by
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.mpr (Nat.cast_pos.mpr hn)
  have hg : ((gram ξ ξ).toNNReal : ℝ) = gram ξ ξ := Real.coe_toNNReal _ (gram_self_nonneg ξ)
  have hmean : ∀ k, ∫ r, revealStats ξ k r ∂(stdPi (d + 1)) = ![0, 1, gram ξ ξ] k := by
    intro k
    fin_cases k <;>
      simp [revealStats, integral_rstat, gm, integral_id_gaussianReal, integral_sq_gaussianReal_zero, hg]
  have hx : ∀ k, (∑ i, revealStats ξ k (E i)) / n
      = ![0, 1, gram ξ ξ] k + (Real.sqrt n)⁻¹ * CLT.fluctuation (stdPi (d + 1)) (revealStats ξ k) n E := by
    intro k
    rw [CLT.fluctuation_eq_sqrt_mean, hmean]
    field_simp
    ring
  have h0 : out id (1 / n) (Ue E) (ve E) ξ = (∑ i, revealStats ξ 0 (E i)) / n := by
    rw [out_eq_rowA]
    simp [revealStats, rstat, rowA, mul_comm, div_eq_inv_mul]
  have h1 : qn (ve E) = (∑ i, revealStats ξ 1 (E i)) / n := by
    simp [qn, revealStats, rstat, ve, vrow]
  have h2 : (∑ i, hid (Ue E) ξ i * hid (Ue E) ξ i) / n = (∑ i, revealStats ξ 2 (E i)) / n := by
    simp [revealStats, rstat, hid_apply, Ue, hrow, sq]
  rw [reveal_out_one hn.ne', chi, h0, h1, h2, hx 0, hx 1, hx 2]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons, zero_add]
  rw [reveal_alg dloss ηu ηv (gram ξ ξ) (Real.sqrt n) _ _ _ hs]
  simp [revealMap, CLT.jointFluctuation]

/-- The limit law of `revealMap` at t = 0 under the joint Gaussian of the row statistics. -/
lemma reveal_limit_law (dloss : ℝ → ℝ) (ηu ηv : ℝ) (ξ : Fin d → ℝ) :
    (multivariateGaussian 0 (CLT.testCov (stdPi (d + 1)) (revealStats ξ))).map
        (fun z => revealMap dloss ηu ηv (gram ξ ξ) (z, 0))
      = gaussianReal 0 (revealVar (dloss 0) (deriv dloss 0) ηu ηv (gram ξ ξ)).toNNReal := by
  set S := CLT.testCov (stdPi (d + 1)) (revealStats ξ)
  set g := gram ξ ξ
  have hS : S.PosSemidef := CLT.testCov_posSemidef _ fun k => by
    fin_cases k <;> exact memLp_rstat _ _ ξ
  let w : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2
    ![1 - (ηu + ηv) * g * deriv dloss 0 + ηu * ηv * g * dloss 0 ^ 2, -(ηu * g * dloss 0), -(ηv * dloss 0)]
  have hfun : (fun z => revealMap dloss ηu ηv g (z, 0)) = innerSL ℝ w := by
    funext z
    simp [revealMap, w, dslope_same, PiLp.inner_apply, Fin.sum_univ_three]
    ring
  rw [hfun, IsGaussian.map_eq_gaussianReal]
  congr 1
  · rw [ContinuousLinearMap.integral_comp_id_comm IsGaussian.integrable_id, integral_id_multivariateGaussian,
      map_zero]
  · rw [show (⇑(innerSL ℝ w) : EuclideanSpace ℝ (Fin 3) → ℝ) = fun z => ⟪w, z⟫ from
        funext fun z => innerSL_apply_apply ℝ w z,
      ← covarianceBilin_self IsGaussian.memLp_two_id, covarianceBilin_multivariateGaussian hS,
      show S = _ from revealStats_cov ξ]
    simp [w, revealVar, dotProduct, Matrix.mulVec, Fin.sum_univ_three, g]
    ring_nf

/-- **The one-step transcript CLT (μP extension of p24 (3.3)), on the executed SGD step:** under
    `Limits.weightLaw n (d+1)`,
    √n (f₁(ξ) + (η_u + η_v) g ℓ'(0)) ⇒ N(0, revealVar), g = ‖ξ‖²/d, for ℓ' continuous and differentiable at 0. -/
theorem reveal_step_clt {dloss : ℝ → ℝ} (hc : Continuous dloss) (hd : DifferentiableAt ℝ dloss 0) (ηu ηv : ℝ)
    (ξ : Fin d → ℝ) :
    TendstoInDistribution
      (fun n (E : Fin n → Fin (d + 1) → ℝ) => Real.sqrt n *
        (outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) (Ue E) (ve E) ξ ξ
          + (ηu + ηv) * gram ξ ξ * dloss 0))
      atTop id (fun n => Limits.weightLaw n (d + 1))
      (gaussianReal 0 (revealVar (dloss 0) (deriv dloss 0) ηu ηv (gram ξ ξ)).toNNReal) := by
  set ν := stdPi (d + 1)
  set ψ := revealStats ξ
  set G := revealMap dloss ηu ηv (gram ξ ξ)
  have hm : ∀ k, Measurable (ψ k) := fun k => by fin_cases k <;> exact measurable_rstat _ _ ξ
  have h2 : ∀ k, MemLp (ψ k) 2 ν := fun k => by fin_cases k <;> exact memLp_rstat _ _ ξ
  let P : Measure (ℕ → Fin (d + 1) → ℝ) := Measure.infinitePi fun _ => ν
  let cut : (n : ℕ) → (ℕ → Fin (d + 1) → ℝ) → (Fin n → Fin (d + 1) → ℝ) := fun n y i => y i
  have hcut (n : ℕ) : Measurable (cut n) := measurable_pi_iff.2 fun i => measurable_pi_apply (i : ℕ)
  have hmap (n : ℕ) : P.map (cut n) = Limits.weightLaw n (d + 1) := CLT.iid_prefix_law ν n
  have hfl (n : ℕ) : Measurable (CLT.jointFluctuation ν ψ n) := by
    apply (show Measurable (WithLp.toLp 2 : (Fin 3 → ℝ) → EuclideanSpace ℝ (Fin 3)) by fun_prop).comp
    apply measurable_pi_iff.mpr
    intro i
    exact (Finset.measurable_sum _ (fun j _ => (hm i).comp (measurable_pi_apply j))).sub_const _ |>.const_mul _
  have hx : TendstoInDistribution (fun n => CLT.jointFluctuation ν ψ n ∘ cut n) atTop id
      (fun _ => P) (multivariateGaussian 0 (CLT.testCov ν ψ)) := by
    refine ⟨fun n => ((hfl n).comp (hcut n)).aemeasurable, aemeasurable_id, ?_⟩
    refine (CLT.iid_joint_clt ν hm h2).tendsto.congr' (Eventually.of_forall fun n => ?_)
    apply Subtype.ext
    change (Measure.pi fun _ : Fin n => ν).map (CLT.jointFluctuation ν ψ n) =
      P.map (CLT.jointFluctuation ν ψ n ∘ cut n)
    rw [← Measure.map_map (hfl n) (hcut n), hmap]
    rfl
  have ht : Tendsto (fun n : ℕ => (Real.sqrt n)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have htm : TendstoInMeasure P (fun (n : ℕ) (_ : ℕ → Fin (d + 1) → ℝ) => (Real.sqrt n)⁻¹) atTop
      (fun _ => (0 : ℝ)) :=
    tendstoInMeasure_of_tendsto_ae (fun _ => stronglyMeasurable_const.aestronglyMeasurable)
      (ae_of_all _ fun _ => ht)
  have hd' := hx.continuous_comp_prodMk_of_tendstoInMeasure_const (continuous_revealMap hc hd ηu ηv (gram ξ ξ))
    htm (fun _ => measurable_const.aemeasurable)
  have hy (n : ℕ) : Measurable (fun E : Fin n → Fin (d + 1) → ℝ => Real.sqrt n *
      (outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) (Ue E) (ve E) ξ ξ
        + (ηu + ηv) * gram ξ ξ * dloss 0)) := by
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp only [Nat.cast_zero, Real.sqrt_zero, zero_mul]
      exact measurable_const
    · simp_rw [reveal_stat_eq hn]
      exact (continuous_revealMap hc hd ηu ηv _).measurable.comp ((hfl n).prodMk measurable_const)
  refine ⟨fun n => (hy n).aemeasurable, aemeasurable_id, ?_⟩
  have hlim : (⟨(gaussianReal 0 (revealVar (dloss 0) (deriv dloss 0) ηu ηv (gram ξ ξ)).toNNReal).map id,
      inferInstance⟩ : ProbabilityMeasure ℝ)
      = ⟨(multivariateGaussian 0 (CLT.testCov ν ψ)).map (fun z => G (id z, 0)), inferInstance⟩ :=
    Subtype.ext (Measure.map_id.trans (reveal_limit_law dloss ηu ηv ξ).symm)
  refine Tendsto.congr' ?_ (hlim ▸ hd'.tendsto)
  filter_upwards [eventually_gt_atTop 0] with n hn
  apply Subtype.ext
  change P.map (fun y => G (CLT.jointFluctuation ν ψ n (cut n y), (Real.sqrt n)⁻¹)) =
    (Limits.weightLaw n (d + 1)).map _
  rw [← hmap n, Measure.map_map (hy n) (hcut n)]
  congr 1
  funext y
  exact (reveal_stat_eq hn dloss ηu ηv ξ (cut n y)).symm

/-- Witness: d = 1, ξ = 1 (g = 1), ℓ'(z) = z − 1 (c = −1, c₂ = 1), η_u = η_v = 3/10: the limit variance is
    (1 − 3/5 + 9/100)² + 2 · 18/100 = 6001/10000. -/
theorem reveal_step_clt_witness :
    TendstoInDistribution
      (fun n (E : Fin n → Fin 2 → ℝ) => Real.sqrt n *
        (outAfter id (fun _ => 1) (fun z => z - 1) (1 / n) (3 / 10 * n) (3 / 10 * n) (Ue E) (ve E) ![1] ![1]
          + (3 / 10 + 3 / 10) * gram (![1] : Fin 1 → ℝ) ![1] * (0 - 1)))
      atTop id (fun n => Limits.weightLaw n 2) (gaussianReal 0 (6001 / 10000 : ℝ).toNNReal) := by
  have h := reveal_step_clt (dloss := fun z => z - 1) (by fun_prop) (by fun_prop) (3 / 10) (3 / 10)
    (![1] : Fin 1 → ℝ)
  have hv : revealVar ((fun z : ℝ => z - 1) 0) (deriv (fun z : ℝ => z - 1) 0) (3 / 10) (3 / 10)
      (gram (![1] : Fin 1 → ℝ) ![1]) = 6001 / 10000 := by
    rw [deriv_sub_const, deriv_id'']
    simp [revealVar, gram]
    norm_num
  rw [hv] at h
  exact h

end TensorEngine.ReadoutL2
