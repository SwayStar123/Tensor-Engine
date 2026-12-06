import TensorEngine.Proofs.SpanBatch.FrozenLimit
import TensorEngine.Proofs.SpanBatch.Gram

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

variable {C : Cfg} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η : ℝ} {F : MatMap}
  (form : ∀ t, F.SpanForm C.B t)

local notation "DEC" => (fun t => MatMap.SpanForm.c (form t))
local notation "K" => spanCore C form

/-- At each step, the coefficients are continuous at the factor moments of the limit program. -/
def ContinuousAtGram (C : Cfg) {F : MatMap} (form : ∀ t, F.SpanForm C.B t)
    (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η : ℝ) : Prop :=
  ∀ t < C.T, ∀ p q, ContinuousAt ((form t).K p q)
    (readGram C (limitMoment C (fun s => (form s).c) (spanCore C form) act dact dl η (-1)) t)

lemma stage_le (hB : 0 < C.B) {k : ℕ} (hk : k < C.lay.tK) : C.lay.stepOf k / C.B ≤ C.T :=
  div_le_T (C.lay.stepOf_lt_nb (by
    show 0 < C.T * C.B + C.B
    omega) hk)

lemma gramAt_stage {k w : ℕ} (hwT : w < C.T) (hw : w < C.lay.stepOf k / C.B) :
    readGram C (eg (fun j : Fin k => limitMoment C DEC K act dact dl η (-1) j)) w =
      readGram C (limitMoment C DEC K act dact dl η (-1)) w := by
  have he : C.lay.e ≤ k := by
    by_contra hn
    have hz : C.lay.stepOf k = 0 := by
      unfold Lay.stepOf
      rw [show k - C.lay.e = 0 by omega, Nat.zero_div]
    simp [hz] at hw
  have hb := (C.lay.bS_le_bS (step_bound hw)).trans (C.lay.bS_stepOf_le he)
  funext p q
  exact dif_pos ((gramIdx_lt hwT p q).trans_le hb)

/-- Executed batch outputs converge for span maps continuous at the factor moments. -/
theorem output_limit {Bd : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ Bd)
    (hl : ∀ b, Continuous (dl b)) (hB : 0 < C.B)
    (hcont : ContinuousAtGram C form act dact dl η)
    {t : ℕ} (ht : t ≤ C.T) {b : ℕ} (hb : b < C.B) :
    ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |BatchLimit.netOut act
          (state C DEC K act dact dl η (-1) Ws F t).2.1
          (state C DEC K act dact dl η (-1) Ws F t).1
          (state C DEC K act dact dl η (-1) Ws F t).2.2.1 (C.x b)
          - limitMoment C DEC K act dact dl η (-1) (C.lay.outIdx (t * C.B + b))|}) atTop (𝓝 0) := by
  have hC : ContinuousAtLimits C DEC K act dact dl η (-1) := by
    intro k hk w hw i j
    have hwT := hw.trans_le (stage_le hB hk)
    have h := hcont w hwT (finProdFinEquiv.symm i) (finProdFinEquiv.symm j)
    rw [← gramAt_stage (act := act) (dact := dact) (dl := dl) (η := η) form hwT hw] at h
    exact h.comp (continuous_readGram C w).continuousAt
  have h := (frozen_limit ha hd hdB hl hC).1
  have hk : C.lay.outIdx (t * C.B + b) < C.lay.tK :=
    C.lay.idx_lt_tK (by unfold Lay.bsz; omega) (lt_nb ht hb)
  intro ε hε
  refine (h _ hk ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  rw [Set.mem_setOf_eq, Set.mem_setOf_eq,
    (state_out (spanCore_causal C form) (readsSpan_of_form C form) ht hb).1]

end TensorEngine.Programs.GenX.SpanBatch
