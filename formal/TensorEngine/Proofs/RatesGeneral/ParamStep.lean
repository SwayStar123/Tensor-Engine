/- One instruction of the parameter induction: from the tail constants `rPar k` of ‖θ̂_k − θ*_k‖ to `rPar (k + 1)`
   (`param_step`; the proof of `thetaHatGM_cvp` with each in-probability step replaced by its tail-constant
   version). The pivot of a last use (limit 0) enters as a hypothesis, supplied by `diag_cvr`. -/
import TensorEngine.Proofs.RatesGeneral.Param

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg usedLater cholRec cholRec_congr initCol stdPi)

/-! ### Constants -/

lemma rPar_nonneg (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) (cm : ℕ) (k : ℕ) : (rPar σ cφ cψ lam Θ cm k).Nn := by
  induction k with
  | zero => simp [rPar, RC.Nn]
  | succ k ih =>
    set L := rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
    have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) ih
    have hL : L.Nn := rChol_nonneg _ lam Θ _
    have hz := rLLN_nonneg (k + 1) (qZd σ cφ Θ cm k) ih
    have hD : (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
        (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm) L)) lam).Nn := by
      have h1 := rScale_nonneg (min k cm) hL
      have h2 := gm_nonneg (k + 1) (2 * (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)).p)
      have h3 := gm_nonneg (k + 1) (4 * (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)).g)
      have h4 := gm_nonneg (k + 1) (4 * (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)).p)
      unfold rDiag rUnion
      dsimp only
      have := ih.1
      have := ih.2
      have := h1.1
      have := h1.2
      constructor <;> positivity
    have hzs := rSum_nonneg (min k cm) (rMul_nonneg Θ (iBd k (qZd σ cφ Θ cm k)) hL hz)
    unfold rPar
    simp only
    have hq := rLLN_nonneg (k + 1) (qHs σ cφ Θ cm k) ih
    have hm := rLLN_nonneg (k + 1) (qMom σ cφ Θ cm cψ k) ih
    have hi := rInv_nonneg lam hL
    have hx := rScale_nonneg (min (k + 1) cm) (x := rUnion (rMax L (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
      (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm) L)) lam))
      (rUnion (rLLN (k + 1) (qHs σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k))
        (rAdd (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k))
          (rSum (min k cm) (rMul L (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) Θ
            (iBd k (qZd σ cφ Θ cm k))))))) ⟨add_nonneg (rMax_nonneg hL).1 (add_nonneg hq.1 (rAdd_nonneg hz hzs).1),
              add_nonneg (rMax_nonneg hL).2 (add_nonneg hq.2 (rAdd_nonneg hz hzs).2)⟩
    exact ⟨add_nonneg ih.1 (add_nonneg hx.1 (add_nonneg hi.1 hm.1)), add_nonneg ih.2 (add_nonneg hx.2 (add_nonneg hi.2 hm.2))⟩

end TensorEngine.RatesGen
