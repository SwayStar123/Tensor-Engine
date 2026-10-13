/- The piecewise master theorem with the empirical moments in the test function.

   `NonSmooth.netsorPW_master_pw` handles test functions of the G-vars only; the ideal Adam program's row
   quantities also read the moments (the output events f_t are moments). Here: for a well-formed piecewise
   expression f of (moments, G-vars) whose kinks have no atom at the limit point `NonSmooth.limPt … K K`,
   (1/n) Σ_i f(m̂, g_i) → E f(m*, Z) in probability (`netsorPW_master_mom`). Same proof: the moments are
   parameters of the row map, locally regular (`locReg_pgM`), and the empirical parameters converge
   (`thetaHatPW_cvp`).

   Also: a piecewise expression of the limit point is measurable with polynomial growth (`pb_pt`, no kink
   hypothesis) so that a vector of them has a finite second moment (`integrable_sq_of_pb`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.Thm
import TensorEngine.Proofs.Programs.NonSmooth.PivPW

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}

lemma measurable_append_mom (hψ : PWF eψ) {n K : ℕ} (i : Fin n) :
    Measurable fun G : Fin n → Fin K → ℝ =>
      (Fin.append (fun b : Fin K => GenX.momF (pwFun eψ) G b) (G i) : Fin (K + K) → ℝ) := by
  refine measurable_pi_iff.2 fun j => ?_
  refine Fin.addCases (fun b => ?_) (fun c => ?_) j
  · simp only [Fin.append_left]
    exact measurable_momF_pw hψ b
  · simp only [Fin.append_right]
    exact (measurable_pi_apply c).comp (measurable_pi_apply i)

/-- **The piecewise master theorem with moments in the test function.** -/
theorem netsorPW_master_mom (hφ : PWF eφ) (hψ : PWF eψ) (K : ℕ)
    (hRS : GenX.RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) (f : PExpr (K + K)) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi K) (limPt mat tr σ eφ eψ K K)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f.eval (Fin.append (fun b : Fin K =>
          GenX.momF (pwFun eψ) (GenX.gvarsT mat tr (GenX.xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b)
          (GenX.gvarsT mat tr (GenX.xM σ (pwFun eφ) (pwFun eψ)) n K Ws i))) / n
        - ∫ ξ, f.eval (limPt mat tr σ eφ eψ K K ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM_pw σ hφ hψ
  have hθ := thetaHatPW_cvp mat tr σ hφ hψ (GenX.pivotsOK_of_rankStable mat tr σ hRS K) hKO K le_rfl
  have hnorm := GenX.cvp_norm_parGM hθ
  have hK := kinkAt_star mat tr σ hφ hKO (le_refl K)
  have hu : ∀ i : Fin (K + K), LocReg (fun (θ : GenX.ParG K) (e : Fin K → ℝ) =>
      (Fin.append (fun b : Fin K => GenX.pg θ 4 b b) (GenX.zG mat tr σ (pwFun eφ) K θ e) : Fin (K + K) → ℝ) i)
      (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) := by
    intro i
    refine Fin.addCases (fun b => ?_) (fun c => ?_) i
    · simp only [Fin.append_left]
      exact locReg_pgM _ 4 b b
    · simp only [Fin.append_right]
      exact locReg_stGM mat tr σ hφ K _ hK c 0
  have hreg : LocReg (fun (θ : GenX.ParG K) (e : Fin K → ℝ) =>
      f.eval (Fin.append (fun b : Fin K => GenX.pg θ 4 b b) (GenX.zG mat tr σ (pwFun eφ) K θ e)))
      (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) :=
    LocReg.eval (u := fun i θ e => (Fin.append (fun b : Fin K => GenX.pg θ 4 b b)
      (GenX.zG mat tr σ (pwFun eφ) K θ e) : Fin (K + K) → ℝ) i) hu f hf hfk
  have hlln := lln_param_reg hreg
    (fun n E => GenX.thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K K E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, f.eval (limPt mat tr σ eφ eψ K K ξ) ∂(stdPi K) with hc
  have hSm : Measurable fun G : Fin n → Fin K → ℝ =>
      (∑ i, f.eval (Fin.append (fun b : Fin K => GenX.momF (pwFun eψ) G b) (G i))) / n - c := by
    refine ((Finset.measurable_sum _ fun i _ => ?_).div_const _).sub_const _
    exact (PExpr.measurable_eval f hf).comp (measurable_append_mom hψ i)
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |(∑ i, f.eval (Fin.append (fun b : Fin K =>
      GenX.momF (pwFun eψ) G b) (G i))) / n - c|} :=
    measurableSet_le measurable_const hSm.abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, f.eval (Fin.append (fun b : Fin K => GenX.momF (pwFun eψ)
      (GenX.gvarsT mat tr (GenX.xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b)
      (GenX.gvarsT mat tr (GenX.xM σ (pwFun eφ) (pwFun eψ)) n K Ws i))) / n - c|}
      = (matsLaw M n).map (GenX.gvarsT mat tr (GenX.xM σ (pwFun eφ) (pwFun eψ)) n K)
        {G | ε ≤ |(∑ i, f.eval (Fin.append (fun b : Fin K => GenX.momF (pwFun eψ) G b) (G i))) / n - c|} :=
    (Measure.map_apply (GenX.measurable_gvarsTM mat tr σ hX K) hS).symm
  have hm : ∀ E : Fin n → Fin K → ℝ, (fun b : Fin K => GenX.momF (pwFun eψ)
      (GenX.resGen mat tr (GenX.xM σ (pwFun eφ) (pwFun eψ)) K E) b)
      = fun b : Fin K => GenX.pg (GenX.thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K K E) 4 b b :=
    fun E => funext fun b => GenX.momF_resGenM mat tr σ (pwFun eφ) (pwFun eψ) K E b.isLt
  beta_reduce
  rw [h1, GenX.resampleGen_law mat tr _ hX K, Measure.map_apply (GenX.measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, hm, GenX.resGenM_eq_rowmap]
  rfl

/-- A piecewise expression of the limit point (moments constant, G-vars the row map at fixed parameters) is
    measurable with polynomial growth: no kink hypothesis. -/
lemma pb_pt (hφ : PWF eφ) (K : ℕ) (θ : GenX.ParG K) (f : PExpr (K + K)) (hf : f.WF) :
    PB fun ξ : Fin K → ℝ =>
      f.eval (Fin.append (fun b : Fin K => GenX.pg θ 4 b b) (GenX.zG mat tr σ (pwFun eφ) K θ ξ)) := by
  have hu : ∀ i : Fin (K + K), PB fun ξ : Fin K → ℝ =>
      (Fin.append (fun b : Fin K => GenX.pg θ 4 b b) (GenX.zG mat tr σ (pwFun eφ) K θ ξ) : Fin (K + K) → ℝ) i := by
    intro i
    refine Fin.addCases (fun b => ?_) (fun c => ?_) i
    · simp only [Fin.append_left]
      exact PB.const _
    · simp only [Fin.append_right]
      exact pb_stG mat tr σ hφ K θ c 0
  exact PB.eval (u := fun i ξ => (Fin.append (fun b : Fin K => GenX.pg θ 4 b b)
    (GenX.zG mat tr σ (pwFun eφ) K θ ξ) : Fin (K + K) → ℝ) i) hu f hf

/-- A vector of measurable, polynomially bounded coordinates is measurable with a finite second moment under the
    standard Gaussian. -/
lemma integrable_sq_of_pb {D k : ℕ} {Φ : (Fin D → ℝ) → Fin k → ℝ} (h : ∀ i, PB fun ξ => Φ ξ i) :
    Measurable Φ ∧ Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) (stdPi D) := by
  have hm : Measurable Φ := measurable_pi_iff.2 fun i => (h i).1
  choose _ C q hC hb using h
  refine ⟨hm, ?_⟩
  set Ca := ∑ i, C i with hCa
  set Q := ∑ i, q i with hQ
  have hCa0 : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  have hnorm : ∀ ξ, ‖Φ ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q := fun ξ =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  refine integrable_of_bound (C := (1 + Ca) ^ 2) (p := 2 * Q)
    ((measurable_const.add hm.norm).pow_const 2) fun ξ => ?_
  have h1 : 1 ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (by linarith [norm_nonneg ξ])
  have h2 : 1 + ‖Φ ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have := hnorm ξ
    nlinarith
  rw [abs_of_nonneg (by positivity), pow_mul', ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) h2 2

end TensorEngine.Programs.AdamRelu
