/- Joint stability in the learning rate and moments. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp

noncomputable section

namespace TensorEngine.Programs.GenX

/-- Coordinate 0 stores the learning rate. -/
def trainingParamMom {k : ℕ} (p : Fin (k + 1) → ℝ) : Fin k → ℝ := fun j => p j.succ

lemma continuous_trainingParamMom {k : ℕ} : Continuous (@trainingParamMom k) :=
  continuous_pi fun j => continuous_apply j.succ

variable {act dact dl : ℝ → ℝ} {B : ℝ} {k T : ℕ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)
    (U W V : ℝ → HistoryLinear) (p : Fin (k + 1) → ℝ)
    (hU : HistoryLinear.ContinuousAt U (p 0)) (hW : HistoryLinear.ContinuousAt W (p 0))
    (hV : HistoryLinear.ContinuousAt V (p 0))

private theorem rate_continuousAt {F : ℝ → HistoryLinear}
    (hF : HistoryLinear.ContinuousAt F (p 0)) :
    HistoryLinear.ContinuousAt (fun q : Fin (k + 1) → ℝ => F (q 0)) p := by
  have hproj : ContinuousAt (fun q : Fin (k + 1) → ℝ => q 0) p := (continuous_apply 0).continuousAt
  exact ⟨fun t => (hF.c t).comp' (f := fun q : Fin (k + 1) → ℝ => q 0) (x := p) hproj, fun t s => (hF.k t s).comp' (f := fun q : Fin (k + 1) → ℝ => q 0) (x := p) hproj⟩

include ha hd hB hl hU hW hV

theorem msStab_filterPhi_param :
    MsStab (fun q u => filterPhi act dact dl T (U (q 0)) (W (q 0)) (V (q 0)) k (trainingParamMom q) u) p :=
  msStab_filterPhi ha hd hB hl T _ _ _ (rate_continuousAt p hU) (rate_continuousAt p hW)
    (rate_continuousAt p hV) trainingParamMom continuous_trainingParamMom.continuousAt

theorem avgStab_filterPsi_param :
    AvgStab (fun q u => filterPsi act dact dl T (U (q 0)) (W (q 0)) (V (q 0)) k (trainingParamMom q) u) p :=
  avgStab_filterPsi ha hd hB hl T _ _ _ (rate_continuousAt p hU) (rate_continuousAt p hW)
    (rate_continuousAt p hV) trainingParamMom continuous_trainingParamMom.continuousAt

end TensorEngine.Programs.GenX

#print axioms TensorEngine.Programs.GenX.msStab_filterPhi_param
#print axioms TensorEngine.Programs.GenX.avgStab_filterPsi_param
