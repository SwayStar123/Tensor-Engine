/- The EXECUTED pre-norm residual network after t ≤ T μP SGD steps converges in probability (corollary of the program limit
   `preT_limit` and the exact identification `rState_exec` with the norm's scale sc = `NormNet.sN ε`, ε > 0): its output, the
   mean square of its stream x_l^t (the norm's input) and the mean square of the norm's output (an exact function of it).
   The output and the mean squares are moments, so no degree restriction. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.ScaleFn
import TensorEngine.Proofs.PreNormLimit.ExecInv
import TensorEngine.Proofs.PreNormLimit.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs.GenX

section ExecLimit

variable {act dact dl : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv γ s0 σv ε : ℝ) (L T : ℕ)

local notation "SC" => NormNet.sN ε

/-- The norm's scale sN ε = 1/sqrt(max m 0 + ε) meets the scale hypothesis at the program's moments (they are ≥ 0:
    M(l,t) is a mean of squares). -/
lemma scaleOK_sN {n : ℕ} (Ws : Idx (L + 3) n → ℝ) :
    ScaleOK act dact dl (NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws := by
  intro t ht l hl
  have hM := rMo_M act dact dl (NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws hl ht
  have h0 : 0 ≤ rMo act dact dl (NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws (iM L T l t) := by
    rw [hM]
    exact div_nonneg (Finset.sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)
  exact NormNet.sN_of_nonneg ε h0

/-- The executed output after t steps converges in probability to the limit moment f*_t. -/
theorem preExec_out_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (hε : 0 < ε)
    {t : ℕ} (ht : t ≤ T) :
    ∀ ε' : ℝ, 0 < ε' → Tendsto (fun n => matsLaw (L + 3) n {Ws | ε' ≤ |netOut act ε γ c L
        (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
        (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).1
        (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).2.2
      - GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl SC c ηu ηW ηv γ L T)
          (rPsi act dact dl SC c ηu ηW ηv γ L T) (tK L T) (iO L T t)|}) atTop (𝓝 0) := by
  intro ε' hε'
  have h := (preT_limit c ηu ηW ηv γ s0 σv L T ha hd hB hl (NormNet.sN_lip hε)).2 (iO L T t) (iO_lt_tK ht).le ε' hε'
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(rState_exec (scaleOK_sN c ηu ηW ηv γ s0 σv ε L T Ws) (scalePos_of_eps hε) ht).1]

/-- The mean square of the executed stream x_l^t (the norm's input, l < L) converges in probability to the limit moment
    M*(l,t). -/
theorem preExec_ms_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (hε : 0 < ε)
    {t : ℕ} (ht : t ≤ T) {l : ℕ} (hlL : l < L) :
    ∀ ε' : ℝ, 0 < ε' → Tendsto (fun n => matsLaw (L + 3) n {Ws | ε' ≤ |Ops.meanSquare n
        (netX act ε γ c (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
          (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).1 l)
      - GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl SC c ηu ηW ηv γ L T)
          (rPsi act dact dl SC c ηu ηW ηv γ L T) (tK L T) (iM L T l t)|}) atTop (𝓝 0) := by
  intro ε' hε'
  have h := (preT_limit c ηu ηW ηv γ s0 σv L T ha hd hB hl (NormNet.sN_lip hε)).2 (iM L T l t)
    (iM_lt_tK hlL ht).le ε' hε'
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  have hS := scaleOK_sN (act := act) (dact := dact) (dl := dl) c ηu ηW ηv γ s0 σv ε L T Ws
  have hX := (rState_exec hS (scalePos_of_eps hε) ht).2.1 l hlL.le
  have hM := rMo_M act dact dl SC c ηu ηW ηv γ s0 σv L T Ws hlL ht
  have hms : Ops.meanSquare n (netX act ε γ c (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
        (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).1 l)
      = rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws (iM L T l t) := by
    rw [hM, Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hX j]
    ring
  rw [hms]

/-- The executed norm's output has mean square γ² M/(M + ε) EXACTLY at every width (M = ms of its input): the engine's
    `rms_norm_output` reading with the ε correction. -/
theorem preExec_norm_output_ms {n : ℕ} (Ws : Idx (L + 3) n → ℝ) (hε : 0 < ε) {t : ℕ} (ht : t ≤ T) {l : ℕ}
    (hlL : l < L) :
    Ops.meanSquare n (nz ε γ (netX act ε γ c (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
        (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).1 l))
      = γ ^ 2 * (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws (iM L T l t)
          / (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws (iM L T l t) + ε)) := by
  have hS := scaleOK_sN (act := act) (dact := dact) (dl := dl) c ηu ηW ηv γ s0 σv ε L T Ws
  have hX := (rState_exec hS (scalePos_of_eps hε) ht).2.1 l hlL.le
  have hx : netX act ε γ c (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
      (rState act dact dl SC ε c ηu ηW ηv γ s0 σv L T Ws t).1 l
      = fun j => val act dact dl SC c ηu ηW ηv γ L T (rRw act dact dl SC c ηu ηW ηv γ s0 σv L T Ws j)
          (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws) t l := funext hX
  have hM := rMo_M act dact dl SC c ηu ηW ηv γ s0 σv L T Ws hlL ht
  set M := rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws (iM L T l t) with hMdef
  have h0 : 0 ≤ M := by
    rw [hM]
    exact div_nonneg (Finset.sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)
  have hr : 0 < M + ε := by linarith
  have hsc : NormNet.sN ε M = 1 / Real.sqrt (M + ε) := hS t ht l hlL
  rw [hx, Ops.meanSquare_eq]
  have hnz : ∀ j, nz ε γ (fun j => val act dact dl SC c ηu ηW ηv γ L T
      (rRw act dact dl SC c ηu ηW ηv γ s0 σv L T Ws j) (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws) t l) j
      = γ * NormNet.sN ε M * val act dact dl SC c ηu ηW ηv γ L T
          (rRw act dact dl SC c ηu ηW ηv γ s0 σv L T Ws j) (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws) t l :=
    fun j => nz_eq hS ht hlL j
  simp only [hnz]
  have hsq : (NormNet.sN ε M) ^ 2 = 1 / (M + ε) := by
    rw [hsc, div_pow, one_pow, Real.sq_sqrt hr.le]
  have hsum : ∑ j, (γ * NormNet.sN ε M * val act dact dl SC c ηu ηW ηv γ L T
        (rRw act dact dl SC c ηu ηW ηv γ s0 σv L T Ws j) (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws) t l) ^ 2
      = γ ^ 2 * (NormNet.sN ε M) ^ 2 * ∑ j, (val act dact dl SC c ηu ηW ηv γ L T
        (rRw act dact dl SC c ηu ηW ηv γ s0 σv L T Ws j) (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws) t l) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hMv : (∑ j, (val act dact dl SC c ηu ηW ηv γ L T
        (rRw act dact dl SC c ηu ηW ηv γ s0 σv L T Ws j) (rMo act dact dl SC c ηu ηW ηv γ s0 σv L T Ws) t l) ^ 2) / n
      = M := by
    rw [hM]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum, mul_div_assoc, hMv, hsq]
  ring

end ExecLimit

end TensorEngine.Programs.PreNorm
