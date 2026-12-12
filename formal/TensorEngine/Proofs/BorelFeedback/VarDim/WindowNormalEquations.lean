import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.BorelFeedback.H1Projection
import TensorEngine.Proofs.Programs.Measurable.ParamError

open Finset Filter MeasureTheory
open scoped Matrix Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

/-- On an invertible block, any almost-sure representation solves the normal equations. -/
lemma exact_normal_solution {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (Y : ℕ → Ω → ℝ) (J : Finset ℕ) (k : ℕ) (Γ : ℕ → ℕ → ℝ)
    (hΓ : ∀ i j, Γ i j = ∫ u, Y i u * Y j u ∂ν) (hd : IsUnit (gramMat Γ J).det)
    (hI : ∀ i ∈ J, ∀ j ∈ J, Integrable (fun u => Y i u * Y j u) ν)
    (b : ℕ → ℝ) (h : ∀ᵐ u ∂ν, Y k u = ∑ j ∈ J, b j * Y j u) :
    ∀ j ∈ J, b j = solveMat Γ J (fun i => Γ i k) j := by
  let G := gramMat Γ J
  have hm : G *ᵥ (fun j : J => b j) = fun i : J => Γ i k := by
    funext i
    change (∑ j : J, Γ i j * b j) = Γ i k
    rw [Finset.sum_coe_sort J (fun j => Γ i j * b j),hΓ i k]
    let f (j : ℕ) (u : Ω) := b j * (Y i u * Y j u)
    have hfi (j : ℕ) (hj : j ∈ J) : Integrable (f j) ν :=
      (hI i i.property j hj).const_mul _
    have hf (j : ℕ) : Γ i j * b j = ∫ u, f j u ∂ν := by
      unfold f
      rw [hΓ,integral_const_mul,mul_comm]
    simp_rw [hf]
    rw [← integral_finsetSum _ hfi]
    apply integral_congr_ae
    filter_upwards [h] with u hu
    rw [hu, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by
      dsimp [f]
      ring
  have hx := congrArg (fun x => G⁻¹ *ᵥ x) hm
  rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ (show IsUnit G.det from hd), Matrix.one_mulVec] at hx
  intro j hj
  simpa only [solveMat, dite_eq_left hj] using congrFun hx ⟨j,hj⟩

/-- An H1 family of regressors pins down continuous exact coefficients near an invertible centre. -/
lemma continuous_exact_solution {d L : ℕ} {ν : Measure (Row d)} {θ : Row L}
    (hν : PolyMoments ν) (Y : ℕ → Row d × Row L → ℝ)
    (hY : ∀ i, H1 ν θ (Y i)) (J : Finset ℕ) (k : ℕ)
    (hd : IsUnit (gramMat (fun i j => ∫ u, Y i (u,θ)*Y j (u,θ) ∂ν) J).det)
    {b : Row L → ℕ → ℝ}
    (he : ∀ᶠ t in 𝓝 θ, ∀ᵐ u ∂ν, Y k (u,t) = ∑ j ∈ J, b t j * Y j (u,t)) :
    ∀ j ∈ J, ContinuousAt (fun t => b t j) θ := by
  let Γ (t : Row L) (i j : ℕ) := ∫ u, Y i (u,t) * Y j (u,t) ∂ν
  have hΓ : ContinuousAt Γ θ := continuousAt_pi.2 fun i => continuousAt_pi.2 fun j =>
    continuousAt_integral_h1 hν (h1_product hν (hY i) (hY j))
  have hdet : detF J (Γ θ) ≠ 0 := hd.ne_zero
  have hnear : ∀ᶠ t in 𝓝 θ, detF J (Γ t) ≠ 0 :=
    ((continuous_detF J).continuousAt.comp hΓ).eventually_ne hdet
  have hI (i j : J) : ∀ᶠ t in 𝓝 θ, Integrable (fun u => Y i (u,t)*Y j (u,t)) ν := by
    obtain ⟨hm,r,hr,C,p,hg⟩ := (h1_product hν (hY i) (hY j)).1
    filter_upwards [Metric.closedBall_mem_nhds θ hr] with t ht
    have hle : ‖t-θ‖ ≤ r := by simpa only [Metric.mem_closedBall,dist_eq_norm] using ht
    exact hν.integrable (hm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable
      ⟨C,p,fun u => hg u t hle⟩
  have hR : ∀ᶠ t in 𝓝 θ, ∀ j ∈ J, b t j = solveMat (Γ t) J (fun i => Γ t i k) j := by
    filter_upwards [hnear,he,Filter.eventually_all.2 (fun i => Filter.eventually_all.2 (hI i))]
      with t ht he' hI'
    exact exact_normal_solution ν (fun i u => Y i (u,t)) J k (Γ t) (fun _ _ => rfl)
      (isUnit_iff_ne_zero.2 ht) (fun i hi j hj => hI' ⟨i,hi⟩ ⟨j,hj⟩) (b t) he'
  have hb (i : ℕ) : ContinuousAt (fun t => Γ t i k) θ :=
    continuousAt_integral_h1 hν (h1_product hν (hY i) (hY k))
  intro j hj
  exact (continuousAt_solveMat_of hΓ hdet hb j).congr (hR.mono fun t ht => (ht j hj).symm)

end TensorEngine.BorelFeedback.VarDim
