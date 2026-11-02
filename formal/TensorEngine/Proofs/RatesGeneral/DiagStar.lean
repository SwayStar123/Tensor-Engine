/- The limit pivot under `PhiReg`: E res_k(ξ)² = L*_kk² (the Gram-Schmidt identity `GenX.pivot_sq_eq`, stated for
   joint pseudo-Lipschitz φ) for programs whose φ is regular only in the row, and in the moments only near
   bounded ones (`PhiReg`). The limit objects coincide with those of the frozen program (`GenX.phiFrozen`), which is
   joint pseudo-Lipschitz. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.RatesGeneral.DiagRow

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls sg cholRec stdPi)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K : ℕ}

/-- **The Gram-Schmidt identity under `PhiReg`**: E res_k(ξ)² = L*_kk², when the limit pivots of the earlier uses
    of k's class are nonzero (`GenX.pivot_sq_eq` for the frozen program). -/
theorem resStar_sq_integral {cφ : ℕ → QC} {Θ : ℝ} {k : ℕ} (hΘ0 : 0 ≤ Θ) (hφ : PhiReg φ cφ Θ K)
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) (hk : k < K)
    (hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0) :
    ∫ ξ, resStar mat tr σ φ ψ K k ξ * resStar mat tr σ φ ψ K k ξ ∂(stdPi k)
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k ^ 2 := by
  have hJ : JointPL (phiFrozen mat tr σ φ ψ K) := jointPL_phiFrozen_of_pl mat tr σ fun a ha => by
    have hm : ‖fun c : Fin a => momStar mat tr σ φ ψ K c‖ ≤ Θ := (pi_norm_le_iff_of_nonneg hΘ0).2 fun c => by
      rw [Real.norm_eq_abs, ← pg_star4_eq mat tr σ φ ψ (K := K) (k := K) (c.isLt.trans ha)]
      exact pg_abs_le hΘ0 hΘ 4 c c
    refine ⟨(cφ a).L, (cφ a).p, fun u u' => ?_⟩
    simpa using (hφ a ha.le _ hm).2 (fun c : Fin a => momStar mat tr σ φ ψ K c) (fun c => momStar mat tr σ φ ψ K c)
      u u' (by simp) (by simp)
  have hθ := thetaStar_frozen mat tr σ φ ψ k hk.le
  have hG := gramG_frozen mat tr σ φ ψ hk _ fun b hb => pg_star4_eq mat tr σ φ ψ hb
  have h := pivot_sq_eq mat tr σ ψ hJ hk (by rw [hθ, hG]; exact hprev)
  rwa [hθ, hG, resStar_frozen mat tr σ φ ψ hk] at h

/-! ### The residual at the limit parameters -/

lemma inpM_thetaOff {k a : ℕ} (θ : ParG k) (L : ℕ → ℝ) (u : Fin k → ℝ) :
    inpM σ φ (thetaOff θ L) k a u = inpM σ φ θ k a u := by
  unfold inpM
  by_cases h : a ≤ k
  · simp only [h, ↓reduceDIte]
    congr 2
    funext b
    exact pg_thetaOff_old θ L 4 (lt_of_lt_of_le b.isLt h) (lt_of_lt_of_le b.isLt h)
  · simp only [h, ↓reduceDIte]

/-- At the limit parameters the residual `resK` is the limit residual `resStar`. -/
lemma resK_thetaStar (k : ℕ) :
    resK mat tr σ φ k (thetaOff (thetaStarG mat tr σ φ ψ K k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k)) = resStar mat tr σ φ ψ K k := by
  funext ξ
  unfold resK resStar
  rw [restP_thetaOff, inpM_thetaOff]
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  by_cases hc : cls mat tr u = cls mat tr k
  · simp only [hc, ite_true]
    rw [pg_thetaOff_new _ _ u.isLt]
  · simp only [hc, ite_false]

/-- The limit θ*'' (θ*_k with the off-diagonal row L*_kt) is bounded by Θ entrywise. -/
lemma thetaOff_star_bdd {Θ : ℝ} {k : ℕ} (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hk : k < K) :
    ∀ s t q, |thetaOff (thetaStarG mat tr σ φ ψ K k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k) s t q| ≤ Θ := by
  have star : ∀ j ≤ K, ∀ (s t : Fin j) (q : Fin 5), |thetaStarG mat tr σ φ ψ K j s t q| ≤ Θ := fun j hj s t q => by
    have h := pg_thetaStarGM_stage mat tr σ φ ψ (K := K) (k := K) hj q s.isLt t.isLt
    have h1 := pg_abs_le hΘ0 hΘ q s t
    rw [h] at h1
    simpa [pg, s.isLt, t.isLt] using h1
  intro s t q
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · simp [thetaOff, growP_lastM, hΘ0]
    · simp only [thetaOff, growP_lastM, Fin.val_castSucc, t'.isLt, and_true]
      split_ifs with h
      · have := star (k + 1) hk (Fin.last k) (Fin.castSucc t') 0
        simp only [thetaStarG, growP_lastM, newRowStar] at this
        simpa [h] using this
      · simpa using hΘ0
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · rw [thetaOff, growP_padM]
      simpa using hΘ0
    · rw [thetaOff, growP_oldM]
      exact star k hk.le s' t' q

end TensorEngine.RatesGen
