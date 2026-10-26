/- Measure transport from program arrays to the iid network law: an observable of the network weights that converges
   in probability when the weights are read from four distinct Gaussian blocks of the program's array
   (`programNetworkWeights`) converges in probability under `netLaw` (iid N(0, 1) entries), since the read-off map
   pushes the array law forward to `netLaw` exactly (`matsLaw_map_programNetworkWeights`). -/
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.Programs.InProb.Prob

open MeasureTheory Filter Topology

namespace TensorEngine.Programs.GenX

lemma measurable_programNetworkWeights {M n : ℕ} (w₀ w₁ w₂ w₃ : Fin M) :
    Measurable fun Ws : Idx M n → ℝ => programNetworkWeights Ws w₀ w₁ w₂ w₃ := by
  unfold programNetworkWeights networkWeights
  refine Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
    (Measurable.prodMk (measurable_blk _) (measurable_gaussianColumn _))
  by_cases hj : j = 0
  · simp only [hj, ite_true]
    exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)
  · simp only [hj, ite_false]
    exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)

/-- **Convergence in probability transfers from program arrays to the iid network law** for every measurable
    observable F of the network weights. -/
theorem netLaw_tendsto {M : ℕ} (w₀ w₁ w₂ w₃ : Fin M) (h₀₁ : w₀ ≠ w₁) (h₀₂ : w₀ ≠ w₂) (h₀₃ : w₀ ≠ w₃)
    (h₁₂ : w₁ ≠ w₂) (h₁₃ : w₁ ≠ w₃) (h₂₃ : w₂ ≠ w₃)
    (F : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : InProb.ToConst (M := M) (fun n Ws => F n (programNetworkWeights Ws w₀ w₁ w₂ w₃)) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLaw n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) := by
  intro ε hε
  convert h ε hε using 1
  funext n
  have hE : MeasurableSet {θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) | ε ≤ |F n θ - L|} :=
    measurableSet_le measurable_const ((hF n).sub_const L).abs
  rw [← matsLaw_map_programNetworkWeights w₀ w₁ w₂ w₃ h₀₁ h₀₂ h₀₃ h₁₂ h₁₃ h₂₃,
    Measure.map_apply (measurable_programNetworkWeights w₀ w₁ w₂ w₃) hE]
  rfl

/-- Block k < 4 of an array with more than three blocks. -/
def blkI {M : ℕ} (hM : 3 < M) (k : ℕ) (hk : k < 4 := by omega) : Fin M := ⟨k, by omega⟩

/-- The network read from blocks 0 (W), 1 and 3 (U's columns), 2 (v). -/
noncomputable def blockNetwork {M n : ℕ} (hM : 3 < M) (Ws : Idx M n → ℝ) :=
  programNetworkWeights Ws (blkI hM 0) (blkI hM 1) (blkI hM 2) (blkI hM 3)

/-- `netLaw_tendsto` for `blockNetwork`. -/
theorem netLaw_tendsto_blk {M : ℕ} (hM : 3 < M)
    (F : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : InProb.ToConst (M := M)
      (fun n Ws => F n (blockNetwork hM Ws)) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLaw n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) :=
  netLaw_tendsto _ _ _ _ (by simp [blkI]) (by simp [blkI]) (by simp [blkI]) (by simp [blkI]) (by simp [blkI])
    (by simp [blkI]) F hF h

/-- **Transfer for programs whose network ignores U's second column** (input x0 = (1, 0)): a limit of an observable
    of the network read as U = [block 1 column, 0], W = block 0, v = block 2 column holds under `netLaw`, when the
    observable does not read U's second column. -/
theorem netLaw_tendsto_unused {M : ℕ} (hM : 3 < M)
    (G : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hG : ∀ n, Measurable (G n))
    (hinv : ∀ n θ z, G n (replaceSecond θ.1 z, θ.2) = G n θ) {L : ℝ}
    (h : InProb.ToConst (M := M) (fun n Ws => G n ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]),
      blk Ws (blkI hM 0), gaussianColumn Ws (blkI hM 2))) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLaw n {θ | ε ≤ |G n θ - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_blk hM G hG ?_
  convert h using 3 with n Ws
  refine (congrArg (G n) ?_).trans (hinv n ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]), blk Ws (blkI hM 0),
    gaussianColumn Ws (blkI hM 2)) (gaussianColumn Ws (blkI hM 3)))
  simp only [blockNetwork, programNetworkWeights, networkWeights]
  refine Prod.ext (funext fun i => funext fun j => ?_) rfl
  fin_cases j <;> simp [replaceSecond]

end TensorEngine.Programs.GenX
