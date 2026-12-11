-- owner: S-G9
import TensorEngine.Proofs.VardimPL.PLCovariance
import TensorEngine.Proofs.Programs.Master

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Polynomial test first moments are in the adjoint image, with a uniform bound even at rank loss. -/
theorem bounded_matrix_stein (k p : ℕ) (L τ : ℝ) (hτ : 0 ≤ τ) :
    ∃ B > (0 : ℝ), ∀ f : (Fin k → ℝ) → ℝ, Limits.PseudoLipschitz f L p →
      ∀ A : Matrix (Fin k) (Fin k) ℝ,
      (∀ z, ‖Matrix.toEuclideanCLM (𝕜 := ℝ) A z‖ ≤ τ*‖z‖) →
      ∃ γ : Fin k → ℝ, (∀ r, |γ r| ≤ B) ∧
        ∀ s, (∫ z, z s * f (A *ᵥ z) ∂Programs.stdPi k) = ∑ r, A r s * γ r := by
  let E := EuclideanSpace ℝ (Fin k)
  let ν := stdGaussian E
  let M := |L| *(1+2*τ)^p * ∫ g : E, (1+‖g‖)^(p+2) ∂ν
  have hI : 0 ≤ ∫ g : E, (1+‖g‖)^(p+2) ∂ν := integral_nonneg (fun _ => by positivity)
  have hM : 0 ≤ M := by unfold M; positivity
  refine ⟨M+1,by positivity,?_⟩
  intro f hf A hA
  let T := Matrix.toEuclideanCLM (𝕜 := ℝ) A
  let F (x : E) (_ : Unit) := f x.ofLp
  let μ : Measure Unit := Measure.dirac ()
  have hnorm (x : E) : ‖x.ofLp‖ ≤ ‖x‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun i => PiLp.norm_apply_le x i
  have hPL (u : Unit) (x y : E) :
      |F x u-F y u| ≤ |L| *(1+‖x‖+‖y‖)^p*‖x-y‖ := by
    refine (hf.abs_const x.ofLp y.ofLp).trans ?_
    apply mul_le_mul
    · exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith only [hnorm x, hnorm y]) _) (abs_nonneg _)
    · exact hnorm (x-y)
    · positivity
    · positivity
  have hpush : (Programs.stdPi k).map (WithLp.toLp 2) = ν := map_pi_eq_stdGaussian
  have hF : MemLp (fun g : E => F (T g) ()) 2 ν := by
    let G (g : E) := f (T g).ofLp
    have hG : Continuous G := (hf.continuous.comp (PiLp.continuous_ofLp 2 _)).comp T.continuous
    change MemLp G 2 ν
    rw [← hpush]
    exact (memLp_map_measure_iff hG.aestronglyMeasurable (WithLp.measurable_toLp 2 _).aemeasurable).2
      (Programs.memLp_two_of_pl (Programs.PseudoLipschitz.comp_mv hf A))
  have hF' : MemLp (fun z : E × Unit => F (T z.1) z.2) 2 (ν.prod μ) := hF.comp_fst μ
  obtain ⟨c,_,hc,hcB⟩ := Identify.gaussian_covariance_solution_pl μ T F (abs_nonneg L) hτ hA hPL hF'
  let b := ∫ g : E, f (T g).ofLp • g ∂ν
  have hbI : Integrable (fun g : E => f (T g).ofLp • g) ν :=
    memLp_one_iff_integrable.mp (hF.smul IsGaussian.memLp_two_id)
  have hb : T b = Identify.gaussianCovector μ T F := by
    unfold b Identify.gaussianCovector
    rw [← T.integral_comp_comm hbI]
    simp only [map_smul,F]
    symm
    change (∫ p : E × Unit, (fun x : E => f (T x).ofLp • T x) p.1 ∂ν.prod μ) = _
    rw [integral_fun_fst (fun x : E => f (T x).ofLp • T x),probReal_univ,one_smul]
  have hker (w : E) (hw : T w = 0) : ⟪w,b⟫_ℝ = 0 := by
    by_cases h0 : w = 0
    · simp [h0]
    let ι := (ℝ ∙ w)ᗮ.reflection
    have hww : ‖w‖^2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr h0)
    have hr (g : E) : ι g = g-(2*(⟪w,g⟫_ℝ/‖w‖^2)) • w := by
      simp only [ι,Submodule.reflection_orthogonal_apply,Submodule.reflection_singleton_apply]
      module
    have hact (g : E) : T (ι g) = T g := by rw [hr,map_sub,map_smul,hw,smul_zero,sub_zero]
    have hs (g : E) : ⟪w,ι g⟫_ℝ = -⟪w,g⟫_ℝ := by
      rw [hr,inner_sub_right,inner_smul_right,real_inner_self_eq_norm_sq]
      field_simp [norm_ne_zero_iff.mpr h0] <;> ring
    let h (g : E) := f (T g).ofLp * ⟪w,g⟫_ℝ
    have he : h ∘ ι = fun g => -h g := by
      funext g
      simp only [Function.comp_apply,h,hact,hs,mul_neg]
    let e := ι.toHomeomorph.toMeasurableEquiv
    have hpres : MeasurePreserving e ν ν := ⟨e.measurable,stdGaussian_map ι⟩
    have hh := hpres.integral_comp' h
    change (∫ g, (h ∘ ι) g ∂ν) = ∫ g, h g ∂ν at hh
    rw [he,integral_neg] at hh
    unfold b
    rw [← integral_inner hbI]
    simp only [real_inner_smul_right]
    linarith only [hh]
  have hdiff : T (b-T.adjoint c) = 0 := by rw [map_sub,hb,hc,sub_self]
  have hb' : b = T.adjoint c := by
    let w := b-T.adjoint c
    have h := hker w hdiff
    have horth : ⟪w,T.adjoint c⟫_ℝ = 0 := by rw [T.adjoint_inner_right,hdiff,inner_zero_left]
    have hw : w = 0 := by
      have hv : ⟪w,w⟫_ℝ = 0 := by
        change ⟪w,b-T.adjoint c⟫_ℝ = 0
        rw [inner_sub_right,h,horth,sub_zero]
      rw [real_inner_self_eq_norm_sq] at hv
      exact norm_eq_zero.mp (by nlinarith only [hv,norm_nonneg w])
    exact sub_eq_zero.mp hw
  refine ⟨c.ofLp, fun r => ?_, fun s => ?_⟩
  · exact ((by simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le c r : |c.ofLp r| ≤ ‖c‖).trans hcB).trans
      (le_add_of_nonneg_right zero_le_one)
  · have hint := (EuclideanSpace.proj (𝕜 := ℝ) s).integral_comp_comm hbI
    have heq : (∫ g : E, g.ofLp s * f (T g).ofLp ∂ν) = b.ofLp s := by
      change (∫ g : E, (f (T g).ofLp • g).ofLp s ∂ν) = b.ofLp s at hint
      have he (g : E) : (f (T g).ofLp • g).ofLp s = g.ofLp s*f (T g).ofLp := by
        change f (T g).ofLp*g.ofLp s = _
        ring
      simpa only [he] using hint
    have hcoord : (T.adjoint c).ofLp s = ∑ r, A r s * c.ofLp r := by
      have hx : T.adjoint = Matrix.toEuclideanCLM (𝕜 := ℝ) A.transpose := by
        unfold T
        rw [← ContinuousLinearMap.star_eq_adjoint,← map_star,Matrix.star_eq_conjTranspose,
          Matrix.conjTranspose_eq_transpose_of_trivial]
      simp only [hx,Matrix.ofLp_toEuclideanCLM,Matrix.mulVec_apply_eq_sum,Matrix.transpose_apply]
    let F₀ (g : E) := g.ofLp s*f (T g).ofLp
    have hC : Continuous F₀ := ((EuclideanSpace.proj (𝕜 := ℝ) s).continuous.mul
      ((hf.continuous.comp (PiLp.continuous_ofLp 2 _)).comp T.continuous))
    have hmap : (∫ g, F₀ g ∂ν) = ∫ z, F₀ (WithLp.toLp 2 z) ∂Programs.stdPi k := by
      rw [← hpush]
      exact integral_map (WithLp.measurable_toLp 2 _).aemeasurable hC.aestronglyMeasurable
    change (∫ g, F₀ g ∂ν) = b.ofLp s at heq
    simpa only [F₀,Matrix.toEuclideanCLM_toLp,WithLp.ofLp_toLp,T] using
      hmap.symm.trans (heq.trans (by rw [hb',hcoord]))

end TensorEngine.VardimReal.BetaStar
