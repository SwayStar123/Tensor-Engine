/- Jointly pseudo-Lipschitz programs with rate-ideal pivot control. -/
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Resampling.Readouts

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Limits (PseudoLipschitz)
open Programs.GenX
open Programs (matsLaw stdPi)
open ParamControlled NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {I : (ℕ → ℝ≥0∞) → Prop}
section Lim

variable {s : ℕ} (hI : RateIdeal I s) (hφ : JointPL φ) (hψ : JointPL ψ)
include hI hφ hψ

/-- **Convergence of the parameters with bad events in I, zero pivots allowed** (stage-wise): under `PivotsOKI I K k0`,
    every empirical parameter up to stage k0 ≤ K converges to the limit parameter. -/
theorem thetaHatGM_cvI_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOKI I mat tr σ φ ψ K k0) :
    ∀ k, k ≤ k0 → ∀ s t q, CvI I (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q) := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  have hA := global_to_local p (classA_of_jointPL p hφ hψ)
  intro k hk
  exact (master hI p hA (hk.trans hk0) (fun u j hu hj h => hOK u j hu hj (h.trans_le hk))).1

/-- **Master theorem for NETSOR⊤+ programs with bad events in I** (any stage k0 ≤ K, under `PivotsOKI I K k0`). -/
theorem netsorGenM_master_I {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOKI I mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      I fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|} := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  intro f L d hf
  exact master_rows hI p (global_to_local p (classA_of_jointPL p hφ hψ)) hk0 hOK f
    hf.continuous.measurable ⟨(PB.of_pl hf).2, ae_of_all _ fun _ => hf.continuous.continuousAt⟩

theorem netsorGenM_moments_I (K : ℕ) (hOK : PivotsOKI I mat tr σ φ ψ K K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|} := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  exact master_moments hI p (global_to_local p (classA_of_jointPL p hφ hψ)) le_rfl hOK b hb

theorem netsorGenM_moments_lt_I (K : ℕ) (hOK : PivotsOKI I mat tr σ φ ψ K K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|} := by
  rw [momStar_eq mat tr σ φ ψ hb]
  exact netsorGenM_moments_I mat tr σ hI hφ hψ K hOK hb.le

theorem netsorGenM_moment_top_I (K : ℕ) (hOK : PivotsOKI I mat tr σ φ ψ K K) :
    ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|} :=
  netsorGenM_moments_I mat tr σ hI hφ hψ K hOK le_rfl

end Lim

/-- If pivot failures decay at every polynomial order, so do all fixed-threshold test deviations. -/
theorem netsorGenM_master_fast (hφ : JointPL φ) (hψ : JointPL ψ) {K k0 : ℕ} (hk0 : k0 ≤ K)
    (hOK : PivotsOKI FastRate mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      FastRate fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|} := by
  intro f L p hf ε hε s
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, ENNReal.one_ne_top, fun n _ => ?_⟩
    rw [pow_zero, div_one]
    exact prob_le_one
  refine netsorGenM_master_I mat tr σ (rateIdeal_invPow hs) hφ hψ hk0 ?_ f L p hf ε hε
  intro u j huj hjK hu hm
  exact (hOK u j huj hjK hu hm).imp_right fun h => h s

end TensorEngine.Rate

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)
open Rate (rateIdeal_probRate)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (hφ : JointPL φ) (hψ : JointPL ψ)
include hφ hψ

/-- **Convergence of the parameters, zero pivots allowed** (stage-wise): under `PivotsOK K k0`, every empirical
    parameter up to stage k0 ≤ K converges in probability to the limit parameter. -/
theorem thetaHatGM_cvp_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k0) :
    ∀ k, k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q) :=
  Rate.thetaHatGM_cvI_deg mat tr σ rateIdeal_probRate hφ hψ hk0 hOK

/-- **Master theorem for NETSOR⊤+ programs, zero pivots allowed** (any stage k0 ≤ K, under `PivotsOK K k0`). -/
theorem netsorGenM_master_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|}) atTop (𝓝 0) :=
  Rate.netsorGenM_master_I mat tr σ rateIdeal_probRate hφ hψ hk0 hOK

/-- **The moments of a NETSOR⊤+ program converge in probability, zero pivots allowed** (under `PivotsOK K K`). -/
theorem netsorGenM_moments_deg (K : ℕ) (hOK : PivotsOK mat tr σ φ ψ K K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) :=
  Rate.netsorGenM_moments_I mat tr σ rateIdeal_probRate hφ hψ K hOK hb

end TensorEngine.Programs.GenX
