/- Product dynamics keep the second difference at zero for every number of steps; a shared curved loss does not. -/
import TensorEngine.Proofs.PathComposition.Join
namespace TensorEngine.PathComposition

theorem product_steps {A B X Y V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (Ψ : V →ᵃ[ℝ] W) (P : X → V) (Q : Y → V) (x₀ : A → X) (y₀ : B → Y) (f : A → ℕ → X → X)
    (g : B → ℕ → Y → Y) (T : ℕ) (a₀ : A) (b₀ : B) (a : A) (b : B) :
    secondDiff (fun a b => Ψ (P (run (f a) T (x₀ a)) + Q (run (g b) T (y₀ b)))) a₀ b₀ a b = 0 :=
  affine_join Ψ (fun a => P (run (f a) T (x₀ a))) (fun b => Q (run (g b) T (y₀ b))) a₀ b₀ a b

theorem coupled_one_step (a b : ℝ) :
    secondDiff (coupledRow 1) 0 0 a b = 0 := by
  simp only [secondDiff, coupledRow, coupledStep, Function.iterate_one]
  ring

theorem coupled_two_steps (a b : ℝ) :
    secondDiff (coupledRow 2) 0 0 a b = 2 * (a * b) := by
  simp only [secondDiff, coupledRow, coupledStep, Function.iterate_succ, Function.iterate_zero, Function.comp, id_eq]
  ring

end TensorEngine.PathComposition
