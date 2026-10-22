import TensorEngine.Proofs.Programs.General.X.MlpDefs

namespace TensorEngine.Programs.GenX

lemma netH1_replace_second {n : ℕ} (U : Fin n → Fin 2 → ℝ) (z : Fin n → ℝ) :
    netH1 (fun i j => if j = 1 then z i else U i j) ![1, 0] = netH1 U ![1, 0] := by
  funext i
  simp [netH1, Ops.linear]

lemma netOut_replace_second (act : ℝ → ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) :
    netOut act W (fun i j => if j = 1 then z i else U i j) v ![1, 0] = netOut act W U v ![1, 0] := by
  simp only [netOut, netH2, netH1_replace_second]

end TensorEngine.Programs.GenX
