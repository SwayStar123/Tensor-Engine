/- The class-𝒜 form of the corrected parameter-controlled NETSOR⊤+ master theorem (G5b, P447 Thm 1.4), in
   probability: for a program in class 𝒜 under rank stability, every moment and every average of a class-𝒜 test
   converges: exact resampling, the row-map identity, the stage induction θ̂ → θ* (`thetaHatA_cvp`) and
   `lln_param_reg`, with `LocReg.comp_cont` giving local regularity. The piecewise theorems (`Thm.lean`) are
   corollaries through `classA_of_pw`. TP III [A:144-159] is
   false as printed (P70 §1: its test 𝟏{x ≠ y} is discontinuous on the limit diagonal); continuity at the limit a.e.
   is the missing hypothesis. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **Master theorem at stage k for class 𝒜**, under the pivots before k (`PivotsOK … K k`): for a Borel test f of
    the first k G-vars that is polynomially bounded and continuous at Z(ξ) for a.e. ξ, (1/n) Σ_i f(g_i) → E f(Z) in
    probability. -/
theorem netsorA_master_stage {K k : ℕ} (hk : k ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k)
    (hA : ClassA mat tr σ φ ψ K) {f : (Fin k → ℝ) → ℝ} (hfm : Measurable f)
    (hf : RegAt f (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k Ws i)) / n
        - ∫ ξ, f (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_A σ hA.1 hA.2.1
  have hθ := thetaHatA_cvp mat tr σ hOK hA k hk le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hC := contAt_star mat tr σ hA hk
  obtain ⟨⟨_, _, _, hfb⟩, hfc⟩ := hf
  have hreg : LocReg (fun θ e => f (zG mat tr σ φ k θ e)) (thetaStarG mat tr σ φ ψ K k) :=
    LocReg.comp_cont hfm hfb (F := fun j θ e => stG mat tr σ φ k θ e j 0)
      (fun j => locReg_stGA mat tr σ hA.1 k _ hC j 0) hfc
  have hlln := lln_param_reg hreg (fun n E => thetaHatG mat tr σ φ ψ K k E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, f (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) ∂(stdPi k)
  have hS : MeasurableSet {G : Fin n → Fin k → ℝ | ε ≤ |(∑ i, f (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => f (G i))
      _ fun i _ => hfm.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n k) {G | ε ≤ |(∑ i, f (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX k) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX k, Measure.map_apply (measurable_resGen mat tr _ hX k) hS]
  simp only [Set.preimage_ofPred_eq, (rowInv_all mat tr σ φ ψ (K := K) k hk _).1]

/-- **Master theorem for class 𝒜, test functions.** For a Borel test f of the K G-vars that is polynomially bounded
    and continuous at Z(ξ) for a.e. ξ, (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorA_master {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K)
    {f : (Fin K → ℝ) → ℝ} (hfm : Measurable f) (hf : RegAt f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
        - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) :=
  netsorA_master_stage mat tr σ le_rfl (pivotsOK_of_rankStable mat tr σ hRS K) hA hfm hf

/-- The moments of the earlier stages converge in probability to the stored limit moments. -/
theorem netsorA_moments_lt {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K)
    {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_A σ hA.1 hA.2.1
  have hθ := thetaHatA_cvp mat tr σ (pivotsOK_of_rankStable mat tr σ hRS K) hA K le_rfl le_rfl ⟨b, hb⟩ ⟨b, hb⟩ 4 ε hε
  have hpg : ∀ θ : ParG K, pg θ 4 b b = θ ⟨b, hb⟩ ⟨b, hb⟩ 4 := fun θ => by
    unfold pg
    rw [dif_pos hb, dif_pos hb]
  refine hθ.congr' (Eventually.of_forall fun n => ?_)
  set c := pg (thetaStarG mat tr σ φ ψ K K) 4 b b with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF ψ G b - c|} :=
    measurableSet_le measurable_const (((measurable_momF_A hA.2.1 b).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |momF ψ G b - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_resGenM mat tr σ φ ψ K _ hb, hpg]
  rw [hc, hpg]

/-- The moment of the last stage converges in probability. -/
theorem netsorA_moment_top {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_A σ hA.1 hA.2.1
  have hθ := thetaHatA_cvp mat tr σ (pivotsOK_of_rankStable mat tr σ hRS K) hA K le_rfl le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hC := contAt_star mat tr σ hA (le_refl K)
  have hlln := lln_param_reg (locReg_mom_zGA mat tr σ hA.1 hA.2.1 (thetaStarG mat tr σ φ ψ K K) hC
    (hA.2.2.2 K le_rfl)) (fun n E => thetaHatG mat tr σ φ ψ K K E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
    (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF ψ G K - c|} :=
    measurableSet_le measurable_const (((measurable_momF_A hA.2.1 K).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |momF ψ G K - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_top_resGenM mat tr σ φ ψ K]

/-- **Master theorem for class 𝒜, moments.** Every moment m_b, b ≤ K, converges in probability to
    E ψ_b(m*_(<b); Z^(<b)). -/
theorem netsorA_moments {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K) :
    ∀ b ≤ K, ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) := by
  intro b hb
  rcases hb.lt_or_eq with h | rfl
  · have := netsorA_moments_lt mat tr σ hA hRS h
    rwa [momStar_eq mat tr σ φ ψ h] at this
  · exact netsorA_moment_top mat tr σ hA hRS

end TensorEngine.Programs.GenX.NonSmooth
