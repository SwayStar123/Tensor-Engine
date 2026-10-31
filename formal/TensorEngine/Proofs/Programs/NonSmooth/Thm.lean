/- The master theorem for NETSOR⊤+ programs with piecewise pseudo-Lipschitz nonlinearities: averages of
   piecewise test functions (in particular every pseudo-Lipschitz one) and every moment converge in probability
   (`netsorPW_master_pw`, `netsorPW_master`, `netsorPW_moments`), under rank stability (`RankStableG`, implied
   by `NonDegenerateG`, `rankStable_of_nonDegenerate`) and no atoms at the kinks (`KinksOK`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}
variable (hφ : PWF eφ) (hψ : PWF eψ)
include hφ hψ

/-- **Master theorem at stage k, piecewise test functions**, under the pivots before k (`PivotsOK … K k`): for a
    well-formed piecewise expression f in the first k G-vars whose kinks have no atom under the stage-k limit law,
    (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorPW_master_stage {K k : ℕ} (hk : k ≤ K) (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K k)
    (hKO : KinksOK mat tr σ eφ eψ K) (f : PExpr k) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi k) (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f.eval (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws i)) / n
        - ∫ ξ, f.eval (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ) ∂(stdPi k)|})
        atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_pw σ hφ hψ
  have hθ := thetaHatPW_cvp mat tr σ hφ hψ hOK hKO k hk le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hK := kinkAt_star mat tr σ hφ hKO hk
  have hreg : LocReg (fun θ e => f.eval (zG mat tr σ (pwFun eφ) k θ e))
      (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) :=
    LocReg.eval (u := fun j θ e => stG mat tr σ (pwFun eφ) k θ e j 0)
      (fun j => locReg_stGM mat tr σ hφ k _ hK j 0) f hf hfk
  have hlln := lln_param_reg hreg (fun n E => thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, f.eval (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ) ∂(stdPi k)
  have hS : MeasurableSet {G : Fin n → Fin k → ℝ | ε ≤ |(∑ i, f.eval (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => f.eval (G i))
      _ fun i _ => (PExpr.measurable_eval f hf).comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, f.eval (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k) {G | ε ≤ |(∑ i, f.eval (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX k) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX k, Measure.map_apply (measurable_resGen mat tr _ hX k) hS]
  simp only [Set.preimage_ofPred_eq, (rowInv_all mat tr σ (pwFun eφ) (pwFun eψ) (K := K) k hk _).1]

/-- **Master theorem, piecewise test functions.** For a well-formed piecewise expression f in the K G-vars whose
    kinks have no atom under the limit law, (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorPW_master_pw (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) (f : PExpr K) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi K) (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f.eval (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i)) / n
        - ∫ ξ, f.eval (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0) :=
  netsorPW_master_stage mat tr σ hφ hψ le_rfl (pivotsOK_of_rankStable mat tr σ hRS K) hKO f hf hfk

/-- **Master theorem for NETSOR⊤+ programs with piecewise nonlinearities** (pseudo-Lipschitz test functions). -/
theorem netsorPW_master (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0) := by
  intro f L p hf ε hε
  have h := netsorPW_master_pw mat tr σ hφ hψ K hRS hKO (PExpr.comp f PExpr.var) ⟨⟨L, p, hf⟩, fun _ => trivial⟩
    (fun _ => trivial) ε hε
  simpa [PExpr.eval] using h

/-- The moments of the earlier stages converge in probability to the stored limit moments. -/
theorem netsorPW_moments_lt (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b
        - pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) 4 b b|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_pw σ hφ hψ
  have hθ := thetaHatPW_cvp mat tr σ hφ hψ (pivotsOK_of_rankStable mat tr σ hRS K) hKO K le_rfl le_rfl ⟨b, hb⟩ ⟨b, hb⟩ 4 ε hε
  have hpg : ∀ θ : ParG K, pg θ 4 b b = θ ⟨b, hb⟩ ⟨b, hb⟩ 4 := fun θ => by
    unfold pg
    rw [dif_pos hb, dif_pos hb]
  refine hθ.congr' (Eventually.of_forall fun n => ?_)
  set c := pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) 4 b b with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF (pwFun eψ) G b - c|} :=
    measurableSet_le measurable_const (((measurable_momF (measurable_pwFun_joint hψ) b).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K) {G | ε ≤ |momF (pwFun eψ) G b - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_resGenM mat tr σ (pwFun eφ) (pwFun eψ) K _ hb, hpg]
  rw [hc, hpg]

/-- The moment of the last stage converges in probability. -/
theorem netsorPW_moment_top (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) K
        - ∫ ξ, pwFun eψ K (fun c : Fin K => pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) 4 c c)
            (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_pw σ hφ hψ
  have hθ := thetaHatPW_cvp mat tr σ hφ hψ (pivotsOK_of_rankStable mat tr σ hRS K) hKO K le_rfl le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hK := kinkAt_star mat tr σ hφ hKO (le_refl K)
  have hlln := lln_param_reg (locReg_mom_zGM mat tr σ hφ hψ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) hK
    (hKO.2 K le_rfl)) (fun n E => thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K K E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, pwFun eψ K (fun c : Fin K => pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) 4 c c)
    (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K) with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF (pwFun eψ) G K - c|} :=
    measurableSet_le measurable_const (((measurable_momF (measurable_pwFun_joint hψ) K).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) K - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K) {G | ε ≤ |momF (pwFun eψ) G K - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_top_resGenM mat tr σ (pwFun eφ) (pwFun eψ) K]

/-- **The moments of a program with piecewise nonlinearities converge in probability** (b ≤ K). -/
theorem netsorPW_moments (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b
        - ∫ ξ, pwFun eψ b (fun c : Fin b => pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K b) 4 c c)
            (zG mat tr σ (pwFun eφ) b (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K b) ξ) ∂(stdPi b)|})
        atTop (𝓝 0) := by
  rcases hb.lt_or_eq with h | rfl
  · have := netsorPW_moments_lt mat tr σ hφ hψ K hRS hKO h
    rwa [momStar_eq mat tr σ (pwFun eφ) (pwFun eψ) h] at this
  · exact netsorPW_moment_top mat tr σ hφ hψ b hRS hKO

end TensorEngine.Programs.GenX.NonSmooth
