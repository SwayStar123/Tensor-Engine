import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import TensorEngine.Proofs.NoRank.Initial.ParameterMoment

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

/-- P67's in-probability substitution follows by extracting an a.s. subsequence of the parameters. -/
theorem cvp_of_pathwise_substitution {r : ℕ} {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)]
    (T : ∀ n, (Fin r → ℝ) → X n → ℝ) (t : ℝ) (c₀ : Fin r → ℝ)
    (θ : ∀ n, X n → Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hT : ∀ n, Measurable fun x => T n (θ n x) x)
    (hθ : CvP ν (fun n x => ‖θ n x - c₀‖) 0)
    (hpath : ∀ᵐ x ∂(Measure.infinitePi ν), ∀ c : ℕ → Fin r → ℝ, Tendsto c atTop (𝓝 c₀) →
      Tendsto (fun n => T n (c n) (x n)) atTop (𝓝 t)) :
    CvP ν (fun n x => T n (θ n x) x) t := by
  sorry

variable {M d r K : ℕ} (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
  (hφ : ∀ k < K, Joint (P.φ k)) (hψ : ∀ b ≤ K, Joint (P.ψ b) ∨ ParameterOnly (P.ψ b))

include hφ hψ

private theorem smooth_horizon : SmoothThrough P K (K + 1) :=
  ⟨hφ, fun b hb => (hψ b hb).elim Or.inl fun h => Or.inr ⟨Nat.lt_succ_of_le hb, h⟩⟩

/-- Gaussian inputs and random scalars under A3 in probability (P67 Thm 2, R2a, TP4 thm:PLNetsorT+MasterTheorem [TP4:1536-1549]). -/
theorem master_initial_in_probability {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)] (Q : ∀ n, X n → Draw M d n)
    (hS : S.PosSemidef) (hQ : ∀ n, Measurable (Q n)) (hlaw : ∀ n, (ν n).map (Q n) = IV.ivLaw M n μ S)
    (θ : ∀ n, X n → Fin r → ℝ) (c₀ : Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hθ : CvP ν (fun n x => ‖θ n x - c₀‖) 0) (o : Readout r d K) (ho : o.Regular) :
    CvP ν (fun n x => P.eval o (θ n x) (Q n x)) (P.limit μ S o c₀) := by
  let Q' : ∀ n, (∀ j, X j) → Draw M d n := fun n x => Q n (x n)
  have hd : GaussianDraws (Measure.infinitePi ν) μ S Q' := by
    refine ⟨hS, fun n => (hQ n).comp (measurable_pi_apply n), fun n => ?_⟩
    change (Measure.infinitePi ν).map (Q n ∘ fun x : ∀ j, X j => x n) = _
    rw [← Measure.map_map (hQ n) (measurable_pi_apply n), Measure.infinitePi_map_eval ν n, hlaw n]
  refine cvp_of_pathwise_substitution ν (fun n c x => P.eval o c (Q n x)) _ c₀ θ hm ?_ hθ ?_
  · exact fun n => (continuous_eval P hφ hψ o ho n).measurable.comp ((hm n).prodMk (hQ n))
  · exact pathLimits_of_smoothThrough μ S (Measure.infinitePi ν) Q' hd (K + 1) P c₀
      (smooth_horizon P hφ hψ) o ho

/-- Setup 7.2(3) gives the A3 limit on the given space (P68 R2, P73 §1(ii)/E1, TP4 thm:PLNetsorT+MasterTheorem [TP4:1536-1549]). -/
theorem master_initial_ae {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    (Q : ∀ n, Ω → Draw M d n) (hQ : GaussianDraws ν μ S Q)
    (θ : ℕ → Ω → Fin r → ℝ) (c₀ : Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) (o : Readout r d K) (ho : o.Regular) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => P.eval o (θ n ω) (Q n ω)) atTop (𝓝 (P.limit μ S o c₀)) := by
  have h := pathLimits_of_smoothThrough μ S ν Q hQ (K + 1) P c₀ (smooth_horizon P hφ hψ) o ho
  filter_upwards [h, hθ] with ω hω hc
  exact hω (fun n => θ n ω) hc

#print axioms master_initial_in_probability
#print axioms master_initial_ae

end TensorEngine.Programs.NoRank.Initial
