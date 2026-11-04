/- The executed GenX MLP in canonical SP coordinates, with every parameter group trained. -/
import TensorEngine.Proofs.Programs.General.X.MlpNet

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

open Programs.GenX

variable {n : ℕ}

/-- Canonical weights represented in the executable network's gauge. -/
def rawW (A : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => Real.sqrt n * A i j

def rawV (v : Fin n → ℝ) : Fin n → ℝ := fun i => n * v i

def inputWeights (u : Fin n → ℝ) : Fin n → Fin 2 → ℝ := fun i => ![u i, 0]

/-- The linear activation is the activation in `TrainWitness`. -/
def output (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  netOut id (rawW A) (inputWeights u) (rawV v) ![1, 0]

/-- One simultaneous SGD step with common LR η on the canonical SP weights `A`, `u`, `v` (`stepOutput_eq`);
    the executed step receives η, η/n and ηn for `W`, `U` and `V`. -/
def stepOutput (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  let W := rawW A
  let U := inputWeights u
  let w := rawV v
  netOut id
    (netStepW id (fun _ => 1) (fun f => f - y) η W U w ![1, 0])
    (netStepU id (fun _ => 1) (fun f => f - y) (η / n) W U w ![1, 0])
    (netStepV id (fun f => f - y) (η * n) W U w ![1, 0]) ![1, 0]

lemma inputWeights_h1 (u : Fin n → ℝ) (i : Fin n) :
    netH1 (inputWeights u) ![1, 0] i = u i := by
  simp [netH1_apply, inputWeights, Fin.sum_univ_two]

lemma rawW_h2 (hn : 0 < n) (A : Fin n → Fin n → ℝ) (u : Fin n → ℝ) (i : Fin n) :
    netH2 id (rawW A) (inputWeights u) ![1, 0] i = ∑ j, A i j * u j := by
  have hs : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
  simp only [netH2_apply, inputWeights_h1, id_eq, rawW]
  simp_rw [mul_assoc]
  rw [← Finset.mul_sum]
  field_simp

lemma output_eq (hn : 0 < n) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    output A u v = ∑ i, v i * ∑ j, A i j * u j := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [output, netOut_apply, rawW_h2 hn, id_eq, rawV]
  simp_rw [mul_assoc]
  rw [← Finset.mul_sum]
  field_simp

lemma stepU_eq (hn : 0 < n) (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    netStepU id (fun _ => 1) (fun f => f - y) (η / n)
        (rawW A) (inputWeights u) (rawV v) ![1, 0]
      = inputWeights (fun i => u i - η * (output A u v - y) * ∑ l, v l * A l i) := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
  funext i j
  unfold netStepU netGradU
  change inputWeights u i j - η / n * n * (1 / n *
    netDx1 id (fun _ => 1) (fun f => f - y) (rawW A) (inputWeights u) (rawV v) ![1, 0] i
      * 1 * ![1, 0] j) = _
  rw [netDx1_apply]
  simp only [netDelta2, output, rawV, rawW, mul_one]
  have hsum : (∑ l, (output A u v - y) * (n * v l) * (Real.sqrt n * A l i))
      = ((output A u v - y) * n * Real.sqrt n) * ∑ l, v l * A l i := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro l _
    ring
  simp only [output] at hsum
  rw [hsum]
  fin_cases j
  · simp [inputWeights]
    field_simp
  · simp [inputWeights]

lemma stepW_eq (hn : 0 < n) (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    netStepW id (fun _ => 1) (fun f => f - y) η
        (rawW A) (inputWeights u) (rawV v) ![1, 0]
      = rawW (fun i j => A i j - η * (output A u v - y) * v i * u j) := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
  have hs2 := Real.sq_sqrt (Nat.cast_nonneg n)
  funext i j
  simp only [netStepW, netGradW, netDelta2, output, inputWeights_h1, id_eq, rawW, rawV, mul_one]
  field_simp
  rw [hs2]
  ring

lemma stepV_eq (hn : 0 < n) (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    netStepV id (fun f => f - y) (η * n)
        (rawW A) (inputWeights u) (rawV v) ![1, 0]
      = rawV (fun i => v i - η * (output A u v - y) * ∑ j, A i j * u j) := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  funext i
  simp only [netStepV, netGradV, output, rawW_h2 hn, id_eq, rawV]
  field_simp

/-- The executable step in canonical SP coordinates, without a frozen layer. -/
theorem stepOutput_eq (hn : 0 < n) (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    stepOutput y η A u v = output
      (fun i j => A i j - η * (output A u v - y) * v i * u j)
      (fun i => u i - η * (output A u v - y) * ∑ l, v l * A l i)
      (fun i => v i - η * (output A u v - y) * ∑ j, A i j * u j) := by
  dsimp only [stepOutput]
  rw [stepW_eq hn, stepU_eq hn, stepV_eq hn]
  rfl

/-- Squared training loss after the executable SP step. -/
def loss (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  (stepOutput y η A u v - y) ^ 2 / 2

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.stepOutput_eq
