/- Deep relu MLP at initialisation, forward and backward: the master theorem with every hypothesis discharged
   (`mlp_relu_init`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.Diag
import TensorEngine.Proofs.Programs.NonSmooth.MlpInit
import TensorEngine.Proofs.Programs.NonSmooth.Thm

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable (D : ℕ) {s0 σw : ℝ}

lemma noKink_cstE {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) (c : ℝ) :
    (cstE c).NoKinkAtom μ u := fun i => i.elim0

lemma noKink_rowE {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {a : ℕ} (u : Ω → Fin (a + a) → ℝ) (c : ℕ) :
    (rowE a c).NoKinkAtom μ u := by
  unfold rowE
  split_ifs
  · trivial
  · exact noKink_cstE μ u 0

lemma noKink_mulStepE {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d → ℝ}
    {x y : PExpr d} (hx : x.NoKinkAtom μ u) (hy : y.NoKinkAtom μ u) (h0 : μ {ω | y.eval (u ω) = 0} = 0) :
    (mulStepE x y).NoKinkAtom μ u := by
  intro i
  fin_cases i
  · exact hx
  · exact ⟨hy, h0⟩

/-- The limit row map of the MLP program (no moments). -/
lemma mlp_diag (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) :
    ∀ k ≤ mlpK D, ∀ ξ, zG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) k
        (thetaStarG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) k) ξ
        = diagRow (mlpEll D s0 σw) ξ := by
  rw [pwFun_mlpPsiE]
  exact zG_star_diag _ _ _ _ (mlpEll D s0 σw) (fun a b ha hb h => mlp_cls_inj D ha hb h)
    (fun c hc => mlp_hℓ D s0 σw hs0 hσ hc) (fun k hk t ht => mlp_gia D s0 σw hs0 hσ hk t ht)

lemma mlp_pivot (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) {c : ℕ} (hc : c < mlpK D) :
    cholRec (cls (mlpMat D) (mlpTr D)) (gramG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) c
      (thetaStarG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) c)) c c
      = mlpEll D s0 σw c := by
  rw [pwFun_mlpPsiE]
  exact pivot_star_diag _ _ _ _ (mlpEll D s0 σw) (fun a b ha hb h => mlp_cls_inj D ha hb h)
    (fun c hc => mlp_hℓ D s0 σw hs0 hσ hc) (fun k hk t ht => mlp_gia D s0 σw hs0 hσ hk t ht) hc

lemma mlp_nonDegenerate (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) :
    NonDegenerateG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) := by
  intro u j huj hj _
  rw [mlp_pivot D hs0 hσ (huj.trans hj)]
  exact (mlpEll_pos D s0 σw hs0 hσ u).ne'

lemma mlp_kinksOK (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) :
    KinksOK (mlpMat D) (mlpTr D) (mlpSig s0 σw) (mlpPhiE D) mlpPsiE (mlpK D) := by
  refine ⟨fun a ha => ?_, fun b _ => noKink_cstE _ _ 0⟩
  have hdiag := mlp_diag D hs0 hσ a ha.le
  -- the step at the G-var t < a is relu'(ℓ_t ξ_t): no atom
  have hstep : ∀ t (ht : t < a), stdPi a {ξ | (rowE a t).eval (limPt (mlpMat D) (mlpTr D) (mlpSig s0 σw)
      (mlpPhiE D) mlpPsiE (mlpK D) a ξ) = 0} = 0 := by
    intro t ht
    have e : ∀ ξ, (rowE a t).eval (limPt (mlpMat D) (mlpTr D) (mlpSig s0 σw) (mlpPhiE D) mlpPsiE (mlpK D) a ξ)
        = mlpEll D s0 σw t * ξ ⟨t, ht⟩ := by
      intro ξ
      unfold limPt
      rw [eval_rowE ht, hdiag ξ]
      rfl
    simp_rw [e]
    exact NonSmooth.stdPi_zero_null_of_affine ⟨t, ht⟩ ((measurable_pi_apply _).const_mul _)
      (fun ξ => ⟨mlpEll D s0 σw t, 0, (mlpEll_pos D s0 σw hs0 hσ t).ne', fun x => by simp⟩)
  unfold mlpPhiE
  split_ifs with h1 h2 h3
  · exact noKink_cstE _ _ 1
  · intro i
    fin_cases i
    exact noKink_rowE _ _ _
  · exact noKink_mulStepE (noKink_rowE _ _ _) (noKink_rowE _ _ _) (hstep _ (by omega))
  · exact noKink_mulStepE (noKink_rowE _ _ _) (noKink_rowE _ _ _) (hstep _ (by unfold mlpK at ha; omega))

/-- **Deep relu MLP at initialisation, forward and backward of the readout: the master theorem with every
    hypothesis discharged**, the limit (independent Gaussians, explicit kernels) and the mean squares of all G-vars
    and the fraction of active units. -/
theorem mlp_relu_init (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) :
    NonDegenerateG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) ∧
    KinksOK (mlpMat D) (mlpTr D) (mlpSig s0 σw) (mlpPhiE D) mlpPsiE (mlpK D) ∧
    (∀ k ≤ mlpK D, ∀ ξ, zG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) k
        (thetaStarG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) k) ξ
        = diagRow (mlpEll D s0 σw) ξ) ∧
    (∀ f : PExpr (mlpK D), f.WF → f.NoKinkAtom (stdPi (mlpK D)) (diagRow (mlpEll D s0 σw)) → ∀ ε > 0,
      Tendsto (fun n => matsLaw (D + 2) n {Ws | ε ≤ |(∑ i, f.eval (gvarsT (mlpMat D) (mlpTr D)
          (xM (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE)) n (mlpK D) Ws i)) / n
        - ∫ ξ, f.eval (diagRow (mlpEll D s0 σw) ξ) ∂(stdPi (mlpK D))|}) atTop (𝓝 0)) ∧
    (∀ l ≤ D, mlpEll D s0 σw (l + 1) ^ 2 = s0 ^ 2 * (σw ^ 2 / 2) ^ l) ∧
    (∀ j, mlpEll D s0 σw (D + 2 + j) ^ 2 = (σw ^ 2 / 2) ^ (j + 1)) := by
  have hND := mlp_nonDegenerate D hs0 hσ
  have hKO := mlp_kinksOK D hs0 hσ
  have hdiag := mlp_diag D hs0 hσ
  refine ⟨hND, hKO, hdiag, fun f hf hfk ε hε => ?_, mlpEll_fwd D s0 σw, mlpEll_bwd D s0 σw⟩
  have hk : f.NoKinkAtom (stdPi (mlpK D)) (zG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (mlpK D)
      (thetaStarG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) (mlpK D))) := by
    have e : zG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (mlpK D)
        (thetaStarG (mlpMat D) (mlpTr D) (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE) (mlpK D) (mlpK D))
        = diagRow (mlpEll D s0 σw) := funext (hdiag _ le_rfl)
    rw [e]
    exact hfk
  have h := netsorPW_master_pw (mlpMat D) (mlpTr D) (mlpSig s0 σw) (mlpPhiE_wf D) mlpPsiE_wf (mlpK D) (rankStable_of_nonDegenerate _ _ _ hND) hKO f hf hk
    ε hε
  simpa only [hdiag _ le_rfl] using h

/-- Corollary: the mean square of every G-var converges to ℓ_c² (forward kernel s0² (σw²/2)^l, backward kernel
    (σw²/2)^(j+1)). -/
theorem mlp_relu_init_ms (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) (c : Fin (mlpK D)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (D + 2) n {Ws | ε ≤ |(∑ i, (gvarsT (mlpMat D) (mlpTr D)
        (xM (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE)) n (mlpK D) Ws i c) ^ 2) / n
        - mlpEll D s0 σw c ^ 2|}) atTop (𝓝 0) := by
  intro ε hε
  set f : PExpr (mlpK D) := .comp (fun v : Fin 1 → ℝ => v 0 ^ 2) ![.var c]
  have hf : f.WF := ⟨⟨_, _, (pseudoLipschitz_coord (0 : Fin 1)).sq⟩, fun i => by fin_cases i; trivial⟩
  have hfk : f.NoKinkAtom (stdPi (mlpK D)) (diagRow (mlpEll D s0 σw)) := fun i => by fin_cases i; trivial
  have h := (mlp_relu_init D hs0 hσ).2.2.2.1 f hf hfk ε hε
  have hint : ∫ ξ, f.eval (diagRow (mlpEll D s0 σw) ξ) ∂(stdPi (mlpK D)) = mlpEll D s0 σw c ^ 2 := by
    have e : ∀ ξ : Fin (mlpK D) → ℝ, f.eval (diagRow (mlpEll D s0 σw) ξ)
        = mlpEll D s0 σw c ^ 2 * (fun x => x ^ 2) (ξ c) := by
      intro ξ
      simp [f, PExpr.eval, diagRow]
      ring
    simp_rw [e]
    have h2 := integral_stdPi_coord c (f := fun x => x ^ 2) (measurable_id.pow_const 2)
    beta_reduce at h2
    rw [integral_const_mul, h2, gauss_sq, mul_one]
  rw [hint] at h
  simpa [f, PExpr.eval] using h

/-- Corollary: the fraction of positive coordinates of every G-var (forward and backward) converges to
    E relu'(Z) = 1/2. -/
theorem mlp_relu_init_active (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) (c : Fin (mlpK D)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (D + 2) n {Ws | ε ≤ |(∑ i, heav (gvarsT (mlpMat D) (mlpTr D)
        (xM (mlpSig s0 σw) (pwFun (mlpPhiE D)) (pwFun mlpPsiE)) n (mlpK D) Ws i c)) / n - 1 / 2|}) atTop (𝓝 0) := by
  intro ε hε
  set f : PExpr (mlpK D) := .step (.var c)
  have hfk : f.NoKinkAtom (stdPi (mlpK D)) (diagRow (mlpEll D s0 σw)) := by
    refine ⟨trivial, ?_⟩
    exact NonSmooth.stdPi_zero_null_of_affine c ((measurable_pi_apply _).const_mul _)
      (fun ξ => ⟨mlpEll D s0 σw c, 0, (mlpEll_pos D s0 σw hs0 hσ c).ne', fun x => by simp [PExpr.eval, diagRow]⟩)
  have h := (mlp_relu_init D hs0 hσ).2.2.2.1 f trivial hfk ε hε
  have hint : ∫ ξ, f.eval (diagRow (mlpEll D s0 σw) ξ) ∂(stdPi (mlpK D)) = 1 / 2 := by
    have e : ∀ ξ : Fin (mlpK D) → ℝ, f.eval (diagRow (mlpEll D s0 σw) ξ) = (fun x => heav x ^ 2) (ξ c) := by
      intro ξ
      simp only [f, PExpr.eval, diagRow]
      rw [heav_mul_pos (mlpEll_pos D s0 σw hs0 hσ c), heav_sq]
    simp_rw [e]
    have h2 := integral_stdPi_coord c (f := fun x => heav x ^ 2) (measurable_heav.pow_const 2)
    beta_reduce at h2
    rw [h2, gauss_heav_sq]
  rw [hint] at h
  simpa [f, PExpr.eval] using h

end TensorEngine.Programs.GenX.NonSmooth
