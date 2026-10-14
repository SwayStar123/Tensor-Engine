/- The MLP training programs' limits with no nondegeneracy hypothesis (round 3): `netsorGenM_master_frozen` applied
   to the one-step program (`mlp_step_limit_free`) and to the T-step program (`mlpT_limit_free`). Compared with
   round 2's `mlp_step_limit` / `mlpT_limit`, the hypotheses used only to prove the pivots nonzero are dropped
   (act ≢ 0, act' ≢ 0, ℓ'(0) ≠ 0; act injective and bounded, act' never 0 and not constant, ℓ' never 0, η ≠ 0), and
   act' bounded is added (needed for the stability of the backward inputs ℓ'(f) v act'(h2)); the conclusion is for
   test functions of degree 1 (pseudo-Lipschitz with p = 1) and every moment. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp
import TensorEngine.Proofs.Programs.General.X.MlpTExec

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

lemma Lip.continuous {g : ℝ → ℝ} (hg : Lip g) : Continuous g := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine Metric.continuous_iff.2 fun x ε hε => ⟨ε / (L + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  calc |g y - g x| ≤ L * |y - x| := hL y x
    _ ≤ L * (ε / (L + 1)) := mul_le_mul_of_nonneg_left hy.le hL0
    _ < ε := by
        rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith

variable {act dact dl : ℝ → ℝ} {B : ℝ}

/-- **One μP SGD step of the MLP: the limit without nondegeneracy hypotheses.** -/
theorem mlp_step_limit_free (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (ρ s η : ℝ) :
    (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |(∑ i, f (gvarsT mlpMat mlpTr
          (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(stdPi 7)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ 7, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |momF (mlpPsi act dact dl ρ s η)
        (gvarsT mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, mlpPsi act dact dl ρ s η b
            (fun c : Fin b => pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η)
              (mlpPsi act dact dl ρ s η) 7 b) 4 c c)
            (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) b
              (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen mlpMat mlpTr (fun _ => 1)
    (jointPL_mlpPsi (ρ := ρ) (s := s) (η := η) ha hd hl) (K := 7)
    (fun k _ => msStab_mlpPhi ha hd hB hl.continuous ρ s η _)
    (fun b _ => avgStab_mlpPsi ha hd hB hl.continuous ρ s η _)
  exact ⟨h.1, fun b hb ε hε => h.2 b hb ε hε⟩

/-- **T μP SGD steps of the MLP: the limit without nondegeneracy hypotheses.** -/
theorem mlpT_limit_free (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (η : ℝ) (T : ℕ) :
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (gvarsT (tMat T) (tTr T)
          (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (tK T)) ξ)
          ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK T, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |momF (tPsi act dact dl η T)
        (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws) b
        - ∫ ξ, tPsi act dact dl η T b
            (fun c : Fin b => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
              (tPsi act dact dl η T) (tK T) b) 4 c c)
            (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) b
              (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen (tMat T) (tTr T) (fun _ => 1)
    (jointPL_tPsi (act := act) (dact := dact) (dl := dl) (η := η) (T := T) ha hd hl) (K := tK T)
    (fun k _ => msStab_tPhi ha hd hB hl.continuous η T _)
    (fun b _ => avgStab_tPsi ha hd hB hl.continuous η T _)
  exact ⟨h.1, fun b hb ε hε => h.2 b hb ε hε⟩

/-- **The EXECUTED network's output after t ≤ T μP SGD steps converges in probability**, without the pivot
    hypotheses of `tExec_out_limit` (act' bounded instead). The output is a moment, so no degree restriction. -/
theorem tExec_out_limit_free (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {η : ℝ} {T : ℕ}
    {t : ℕ} (htT : t ≤ T) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
        (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi act dact dl η T (outIdx T t)
          (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
            (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
              (outIdx T t)) ξ)
        ∂(stdPi (outIdx T t))|}) atTop (𝓝 0) := by
  intro ε hε
  have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  have h := (mlpT_limit_free ha hd hB hl η T).2 (outIdx T t) hk.le ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) htT).1]

end TensorEngine.Programs.GenX
