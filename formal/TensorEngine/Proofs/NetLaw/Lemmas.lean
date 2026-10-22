import TensorEngine.Proofs.NetLaw.Defs

namespace TensorEngine.Programs.GenX

lemma netH1_replace_second {n : ℕ} (U : Fin n → Fin 2 → ℝ) (z : Fin n → ℝ) :
    netH1 (replaceSecond U z) ![1, 0] = netH1 U ![1, 0] := by
  funext i
  simp [netH1, Ops.linear, replaceSecond]

lemma netOut_replace_second (act : ℝ → ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) :
    netOut act W (replaceSecond U z) v ![1, 0] = netOut act W U v ![1, 0] := by
  simp only [netOut, netH2, netH1_replace_second]

lemma sgdRun_replace_second (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) (t : ℕ) :
    let a := sgdRun act dact dl η (U, W, v) t
    let b := sgdRun act dact dl η (replaceSecond U z, W, v) t
    b.2 = a.2 ∧ b.1 = replaceSecond a.1 z := by
  induction t with
  | zero => simp [sgdRun]
  | succ t ih =>
    simp only [sgdRun]
    dsimp only at ih ⊢
    rcases ih with ⟨hrest, hU⟩
    have hW : (sgdRun act dact dl η (replaceSecond U z, W, v) t).2.1 =
        (sgdRun act dact dl η (U, W, v) t).2.1 := congrArg Prod.fst hrest
    have hv : (sgdRun act dact dl η (replaceSecond U z, W, v) t).2.2 =
        (sgdRun act dact dl η (U, W, v) t).2.2 := congrArg Prod.snd hrest
    rw [hW, hv, hU]
    constructor
    · apply Prod.ext
      · funext i j
        simp [netStepW, netGradW, netDelta2, netH1_replace_second,
          netOut_replace_second, netH2]
      · funext i
        simp [netStepV, netGradV, netH1_replace_second, netOut_replace_second, netH2]
    · funext i j
      fin_cases j <;> simp [replaceSecond, netStepU, netGradU, netDx1, netDelta2,
        netH1_replace_second, netOut_replace_second, netH2]

lemma sgdRun_out_replace_second (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) (t : ℕ) :
    let a := sgdRun act dact dl η (U, W, v) t
    let b := sgdRun act dact dl η (replaceSecond U z, W, v) t
    netOut act b.2.1 b.1 b.2.2 ![1, 0] = netOut act a.2.1 a.1 a.2.2 ![1, 0] := by
  obtain ⟨hrest, hU⟩ := sgdRun_replace_second act dact dl η W U v z t
  dsimp only
  rw [hrest, hU]
  exact netOut_replace_second act _ _ _ _

end TensorEngine.Programs.GenX
