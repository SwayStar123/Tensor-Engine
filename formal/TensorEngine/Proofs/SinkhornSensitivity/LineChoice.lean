import TensorEngine.Proofs.SinkhornSensitivity.LogSumExp

namespace TensorEngine.SinkhornSensitivity

/-- Choose the controlled derivatives of every log-input entry simultaneously. -/
theorem logInput_line_choice {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε)
    (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1) :
    ∃ B1 B2 : ℝ → Fin n → Fin n → ℝ, ∀ t i j,
      HasDerivAt (fun s => logInput ε (fun a b => Z a b + s * E a b) i j) (B1 t i j) t ∧
      HasDerivAt (fun s => B1 s i j) (B2 t i j) t ∧
      |B1 t i j| ≤ 2 ∧ |B2 t i j| ≤ 2 := by
  classical
  have hline (i j : Fin n) := logInput_line ε 1 hε Z E hE i j
  choose b1 b2 hb using hline
  refine ⟨fun t i j => b1 i j t, fun t i j => b2 i j t, ?_⟩
  intro t i j
  simpa using hb i j t

#print axioms logInput_line_choice

end TensorEngine.SinkhornSensitivity
