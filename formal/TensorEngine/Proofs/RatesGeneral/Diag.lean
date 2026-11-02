/- The pivot of a last use (rows of the Gram-Schmidt residual): the residual vanishes when the limit pivot does
   (`res_zero_of_pivot`), E R(θ*'', ξ)² = L*_kk² (`pivot_sq_star`), and the empirical diagonal pivot
   L̂_kk of `GenX.newRowHat` has tail constants `rDiag` (`pivot_cvr_last`: `rowPivot_sq` and `diag_cvr`). -/
import TensorEngine.Proofs.RatesGeneral.DiagCvr
import TensorEngine.Proofs.RatesGeneral.DiagStar

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls cholRec cholRec_diag stdPi)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K cm k : ℕ} {cφ : ℕ → QC} {Θ : ℝ}

/-- Θ ≥ 0 when some limit parameter exists. -/
private lemma theta_nonneg (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) (hk : k < K) : 0 ≤ Θ :=
  (abs_nonneg _).trans (hΘ ⟨0, by omega⟩ ⟨0, by omega⟩ 0)

/-- **E R(θ*'', ξ)² = L*_kk²** under `PhiReg`, θ*'' the limit parameters with the off-diagonal row L*_kt: the
    residual is the Gram-Schmidt residual (nonzero earlier pivots of k's class). -/
theorem pivot_sq_star (hφ : PhiReg φ cφ Θ K) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) (hk : k < K)
    (hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0) :
    ∫ ξ, resK mat tr σ φ k (thetaOff (thetaStarG mat tr σ φ ψ K k)
        (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k)) ξ ^ 2 ∂(stdPi k)
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k ^ 2 := by
  have h := resStar_sq_integral (theta_nonneg hΘ hk) hφ hΘ hk hprev
  simpa only [resK_thetaStar, sq] using h

/-- **A zero limit pivot kills the residual**: L*_kk = 0 (earlier pivots of k's class nonzero) gives
    R(θ*'', ξ) = 0 for every ξ (E R² = 0, R continuous, the Gaussian charges open sets). -/
theorem res_zero_of_pivot (hφ : PhiReg φ cφ Θ K) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) (hk : k < K)
    (hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k = 0) :
    ∀ ξ, resK mat tr σ φ k (thetaOff (thetaStarG mat tr σ φ ψ K k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k)) ξ = 0 := by
  have hq := qpl_res mat tr σ φ hφ hcm hk.le (thetaOff_star_bdd (theta_nonneg hΘ hk) hΘ hk)
  exact eq_zero_of_integral_sq hq.pl_at.continuous (fun e => by simpa using hq.1 _ e (by simp))
    (by rw [pivot_sq_star hφ hΘ hk hprev, h0]; ring)

/-- **The diagonal pivot of a last use.** The empirical L̂_kk (`GenX.newRowHat`, slot 0 at t = k) tends to L*_kk
    with tail constants `rDiag` of the residual `qRes`, from the tail constants R0 of ‖θ̂'' − θ*''‖ (the old
    parameters and the off-diagonal row), when L*_kk = 0 or L*_kk ≥ lam. -/
theorem pivot_cvr_last {lam : ℝ} (hlam : 0 < lam) (hφ : PhiReg φ cφ Θ K)
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) (hk : k < K)
    (hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0)
    (hpiv : cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k = 0 ∨
      lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
    {R0 : RC} (hR0 : 0 ≤ R0.A ∧ 0 ≤ R0.B)
    (hθ : CvR (fun n => Limits.weightLaw n k)
      (fun _ E => ‖thetaOff (thetaHatG mat tr σ φ ψ K k E) (cholRec (cls mat tr)
          (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) k)
        - thetaOff (thetaStarG mat tr σ φ ψ K k)
            (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k)‖) 0 R0) :
    CvR (fun n => Limits.weightLaw n k)
      (fun _ E => cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) k k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
      (rDiag k (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) R0 lam) := by
  have hnn : 0 ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k := by
    rw [cholRec_diag]
    exact Real.sqrt_nonneg _
  have h := diag_cvr (qpl_res mat tr σ φ hφ hcm hk.le (thetaOff_star_bdd (theta_nonneg hΘ hk) hΘ hk))
    (fun n E => thetaOff (thetaHatG mat tr σ φ ψ K k E) (cholRec (cls mat tr)
      (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) k)) hR0 hθ hlam hnn
    (by rw [pivot_sq_star hφ hΘ hk hprev]) hpiv
  refine CvR.congr (fun n E => ?_) h
  rw [← rowPivot_sq mat tr σ φ (ψ := ψ) hk E]
  refine Real.sqrt_sq ?_
  rw [cholRec_diag]
  exact Real.sqrt_nonneg _

end TensorEngine.RatesGen
