import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.HybridTailEstimate
import TensorEngine.Proofs.Programs.Measurable.Moments

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable
variable {ι : Type*} {d e l : ℕ} {f : Filter ι} {μ₀ : Measure (Row d)}
  {A₀ : Row d →L[ℝ] Row e} {θ₀ : Row l}

/-- Moving retained laws, linear surrogates and parameters share the fixed
    H2(b) envelope. Only fixed Borel polynomial test convergence is needed. -/
lemma moving_window_integral (μ : ι → Measure (Row d)) (A : ι → (Row d →L[ℝ] Row e))
    (θ : ι → Row l) (hμ : ∀ i, PolyMoments (μ i))
    (habs : ∀ i, μ i ≪ μ₀) (hA : Tendsto A f (𝓝 A₀)) (hθ : Tendsto θ f (𝓝 θ₀))
    (hFixed : ∀ g : Row d → ℝ, Measurable g → PolyBounded g →
      Tendsto (fun i => ∫ u, g u ∂μ i) f (𝓝 (∫ u, g u ∂μ₀)))
    {F : (Row d × Row e) × Row l → ℝ} (hF : H2b μ₀ A₀ θ₀ F) :
    Tendsto (fun i => ∫ u, F ((u,A i u),θ i) ∂μ i) f
      (𝓝 (∫ u, F ((u,A₀ u),θ₀) ∂μ₀)) := by
  obtain ⟨r₀,C,p,N,D,hO⟩ := hF
  have hC : 0 ≤ C := by
    exact (abs_nonneg _).trans (by simpa using hO.growth 0 0 θ₀ (by simpa using hO.envelope.positive.le))
  let g (u : Row d) := F ((u,A₀ u),θ₀)
  let H (u : Row d) := (1+‖u‖)^(2*p)
  let m := p+1
  let J (u : Row d) := (1+‖u‖)^(2*m)
  let B := 2*C*(2*(1+‖A₀‖))^p
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hMono (X : Row d →L[ℝ] Row e) (u : Row d) :
      1+‖u‖+‖X u‖ ≤ (1+‖X‖)*(1+‖u‖) := by
    nlinarith [X.le_opNorm u,norm_nonneg X]
  have hgB : PolyBounded g := by
    refine ⟨C*(1+‖A₀‖)^p,p,fun u => ?_⟩
    refine (hO.growth u (A₀ u) θ₀ (by simpa using hO.envelope.positive.le)).trans
      ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (hMono A₀ u) _) hC).trans_eq ?_)
    rw [mul_pow,mul_assoc]
  have hgm : Measurable g := hO.measurable.comp
    ((measurable_id.prodMk A₀.continuous.measurable).prodMk measurable_const)
  have hHm : Measurable H := by fun_prop
  have hJm : Measurable J := by fun_prop
  have hHP : PolyBounded H := ⟨1,2*p,fun u => by rw [one_mul,abs_of_nonneg (by dsimp [H]; positivity)]⟩
  have hJP : PolyBounded J := ⟨1,2*m,fun u => by rw [one_mul,abs_of_nonneg (by dsimp [J]; positivity)]⟩
  have hI : Tendsto (fun i => ∫ u, g u ∂μ i) f (𝓝 (∫ u, g u ∂μ₀)) := hFixed g hgm hgB
  have hDiff : Tendsto (fun i => (∫ u, F ((u,A i u),θ i) ∂μ i) - ∫ u, g u ∂μ i) f (𝓝 0) := by
    apply Metric.tendsto_nhds.2
    intro ε hε
    have hr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
    have hrr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
      nhdsWithin_le_nhds (Iic_mem_nhds hO.envelope.positive)
    obtain ⟨r,⟨hr,hrr⟩,hm⟩ := ((hr.and hrr).and
      ((tendsto_order.1 hO.envelope.vanishes).2 (ε/8) (by positivity))).exists
    obtain ⟨D₀,d₀,hD⟩ := hO.envelope.bound
    have hDm := (hD r hr hrr).1
    have hDp : PolyBounded (D r) := ⟨D₀,d₀,fun u => by
      rw [abs_of_nonneg ((hD r hr hrr).2 u).1]
      exact ((hD r hr hrr).2 u).2⟩
    let η := ε/(8*(1+B)*(1+|∫ u, H u ∂μ₀|))
    let K := B*(1+(r^(2*m))⁻¹+(r^(2*m)*η)⁻¹)
    have hη : 0 < η := by dsimp [η]; positivity
    have hK : 0 ≤ K := by dsimp [K]; positivity
    have hPθ : ∀ᶠ i in f, ‖θ i-θ₀‖ ≤ r :=
      (hθ.eventually (Metric.closedBall_mem_nhds θ₀ hr)).mono fun i hi => by
        simpa only [Metric.mem_closedBall,dist_eq_norm] using hi
    have hPD : ∀ᶠ i in f, (∫ u, D r u ∂μ i) < ε/4 :=
      (tendsto_order.1 (hFixed (D r) hDm hDp)).2 _ (hm.trans (by linarith))
    have hPH : ∀ᶠ i in f, (∫ u, H u ∂μ i) ≤ 1+|∫ u, H u ∂μ₀| :=
      ((tendsto_order.1 (hFixed H hHm hHP)).2 _ (by linarith [le_abs_self (∫ u, H u ∂μ₀)])).mono
        fun _ hi => hi.le
    have hA' : Tendsto (fun i => ‖A i-A₀‖) f (𝓝 0) := by
      simpa only [sub_self,norm_zero] using (hA.sub (tendsto_const_nhds (x := A₀))).norm
    have hR : Tendsto (fun i => K*(‖A i-A₀‖^(2*m)*(∫ u, J u ∂μ i))) f (𝓝 0) := by
      simpa only [zero_pow (show 2*m ≠ 0 by dsimp [m]; omega),zero_mul,mul_zero] using
        ((hA'.pow (2*m)).mul (hFixed J hJm hJP)).const_mul K
    have hPR := (tendsto_order.1 hR).2 (ε/8) (by positivity)
    filter_upwards [hPθ,hPD,hPH,hPR] with i hti hDi hHi hRi
    rw [Real.dist_eq,sub_zero]
    let G (u : Row d) := F ((u,A i u),θ i)
    have hGm : Measurable G := hO.measurable.comp
      ((measurable_id.prodMk (A i).continuous.measurable).prodMk measurable_const)
    have hGB : PolyBounded G := by
      refine ⟨C*(1+‖A i‖)^p,p,fun u => ?_⟩
      refine (hO.growth u (A i u) (θ i) (hti.trans hrr)).trans
        ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (hMono (A i) u) _) hC).trans_eq ?_)
      rw [mul_pow,mul_assoc]
    have hGi := (hμ i).integrable hGm.aestronglyMeasurable hGB
    have hgi := (hμ i).integrable hgm.aestronglyMeasurable hgB
    have hDi' := (hμ i).integrable hDm.aestronglyMeasurable hDp
    have hHi' := (hμ i).integrable hHm.aestronglyMeasurable hHP
    have hJi' := (hμ i).integrable hJm.aestronglyMeasurable hJP
    have hAE₀ : ∀ᵐ u ∂μ₀, u ∉ N := ae_iff.2 (by simpa only [not_not,Set.setOf_mem_eq] using hO.null)
    have hU : ∀ᵐ u ∂μ i, u ∉ N := (habs i).ae_le hAE₀
    have hed : ∀ᵐ u ∂μ i, |G u-g u| ≤
        (D r u+B*η*H u)+(K*‖A i-A₀‖^(2*m))*J u := by
      filter_upwards [hU] with u hu
      refine (hybrid_tail_oscillation hO hC hr hrr hη u hu (A i u) (θ i) hti).trans ?_
      have hs : ‖A i u-A₀ u‖ ≤ ‖A i-A₀‖*(1+‖u‖) := by
        rw [← ContinuousLinearMap.sub_apply]
        exact ((A i-A₀).le_opNorm u).trans (by gcongr; linarith)
      have hp := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hs (2*m)) hK
      change (D r u+B*η*H u)+K*‖A i u-A₀ u‖^(2*m) ≤ _
      exact add_le_add le_rfl (by simpa only [J,mul_pow,mul_assoc] using hp)
    have hInt : (∫ u, |G u-g u| ∂μ i) ≤
        (∫ u, D r u ∂μ i)+B*η*(∫ u, H u ∂μ i)+K*(‖A i-A₀‖^(2*m)*(∫ u, J u ∂μ i)) := by
      refine (integral_mono_ae (hGi.sub hgi).abs
        ((hDi'.add (hHi'.const_mul _)).add (hJi'.const_mul _)) hed).trans_eq ?_
      change (∫ u, (D r u+B*η*H u)+(K*‖A i-A₀‖^(2*m))*J u ∂μ i) = _
      have h₁ : Integrable (fun u => D r u+B*η*H u) (μ i) := hDi'.add (hHi'.const_mul _)
      have h₂ : Integrable (fun u => (K*‖A i-A₀‖^(2*m))*J u) (μ i) := hJi'.const_mul _
      rw [integral_add h₁ h₂,integral_add hDi' (hHi'.const_mul (B*η)),
        integral_const_mul,integral_const_mul]
      ring
    have hSmall : B*η*(∫ u, H u ∂μ i) ≤ ε/8 := by
      refine (mul_le_mul_of_nonneg_left hHi (mul_nonneg hB hη.le)).trans ?_
      dsimp only [η]
      field_simp [(show 0 < 1+B by positivity).ne', (show 0 < 1+|∫ u, H u ∂μ₀| by positivity).ne']
      nlinarith
    change |(∫ u, G u ∂μ i) - ∫ u, g u ∂μ i| < ε
    rw [← integral_sub hGi hgi]
    exact (abs_integral_le_integral_abs.trans hInt).trans_lt (by linarith)
  have hAdd := hDiff.add hI
  simpa only [sub_add_cancel,zero_add] using hAdd

end TensorEngine.BorelFeedback.VarDim
