/- The generic network of `NetFloat.lean` (evaluated on Float against torch) is the network of `Net.lean` (the one
   the proofs are about) when instantiated over ℝ: forward quantities, backward quantities and the SGD step agree. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionLimit.Net
import TensorEngine.Proofs.AttentionLimit.NetFloat

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open Ops

variable {S n : ℕ}

/-- The weights in the generic format. -/
def NW.toGen (W : NW n) : Gen.Weights ℝ n := ⟨W.WQ, W.WK, W.WV, W.WO, W.v⟩

theorem gen_isq (n : ℕ) : (Gen.isq n : ℝ) = 1 / Real.sqrt n := rfl

theorem gen_invn (n : ℕ) : (Gen.invn n : ℝ) = 1 / (n : ℝ) := rfl

theorem gen_forward (W : NW n) (H : Fin S → Fin n → ℝ) :
    Gen.gQ W.toGen H = nQ W H ∧ Gen.gK W.toGen H = nK W H ∧ Gen.gV W.toGen H = nV W H ∧
    Gen.gSc W.toGen H = nSc W H ∧ Gen.gP W.toGen H = nP W H ∧ Gen.gA W.toGen H = nA W H ∧
    Gen.gY W.toGen H = nY W H ∧ Gen.gF W.toGen H = nF W H :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem gen_backward (dl : Fin S → ℝ → ℝ) (W : NW n) (H : Fin S → Fin n → ℝ) :
    Gen.gbY dl W.toGen H = bY dl W H ∧ Gen.gbA dl W.toGen H = bA dl W H ∧ Gen.gbV dl W.toGen H = bV dl W H ∧
    Gen.gbPm dl W.toGen H = bPm dl W H ∧ Gen.gbSc dl W.toGen H = bSc dl W H ∧ Gen.gbQ dl W.toGen H = bQ dl W H ∧
    Gen.gbK dl W.toGen H = bK dl W H :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem gen_step (dl : Fin S → ℝ → ℝ) (η : ℝ) (W : NW n) (H : Fin S → Fin n → ℝ) :
    Gen.gStep dl η W.toGen H = (nStep dl η W H).toGen := by
  have hWQ : Gen.ggWQ dl (⟨W.WQ, W.WK, W.WV, W.WO, W.v⟩ : Gen.Weights ℝ n) H = gWQ dl W H := by
    funext i j
    simp only [Gen.ggWQ, gWQ, sumFin_eq_sum]
    try rfl
  have hWK : Gen.ggWK dl (⟨W.WQ, W.WK, W.WV, W.WO, W.v⟩ : Gen.Weights ℝ n) H = gWK dl W H := by
    funext i j
    simp only [Gen.ggWK, gWK, sumFin_eq_sum]
    try rfl
  have hWV : Gen.ggWV dl (⟨W.WQ, W.WK, W.WV, W.WO, W.v⟩ : Gen.Weights ℝ n) H = gWV dl W H := by
    funext i j
    simp only [Gen.ggWV, gWV, sumFin_eq_sum]
    try rfl
  have hWO : Gen.ggWO dl (⟨W.WQ, W.WK, W.WV, W.WO, W.v⟩ : Gen.Weights ℝ n) H = gWO dl W H := by
    funext i j
    simp only [Gen.ggWO, gWO, sumFin_eq_sum]
    try rfl
  have hv : Gen.ggv dl (⟨W.WQ, W.WK, W.WV, W.WO, W.v⟩ : Gen.Weights ℝ n) H = gv dl W H := by
    funext i
    simp only [Gen.ggv, gv, sumFin_eq_sum]
    try rfl
  simp only [Gen.gStep, nStep, NW.toGen, hWQ, hWK, hWV, hWO, hv]
  try rfl

end TensorEngine.Programs.AttnNet
