/- The executed batch step is the SGD step of the MEAN loss (1/B) Σ_(b<B) ℓ_b(f(x_b)): the derivative of a mean is the mean
   of the per-example derivatives (`Grad.lean`), and the step subtracts η n times it. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Grad
import TensorEngine.Proofs.BatchLimit.Net

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

namespace Cfg

variable (c : Cfg) {ℓ : ℕ → ℝ → ℝ} (hact : ∀ x, HasDerivAt c.act (c.dact x) x)
  (hℓ : ∀ b f, HasDerivAt (ℓ b) (c.dl b f) f) {n : ℕ}

include hℓ in
theorem stepV_gradient (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ) (i : Fin n) :
    ∃ g, HasDerivAt (fun t => 1 / (c.B : ℝ) * ∑ b : Fin c.B,
        ℓ b (netOut c.act W U (fun k => v k + if k = i then t else 0) (c.inp b))) g 0 ∧
      c.stepV W U v i = v i - c.η * n * g :=
  ⟨1 / (c.B : ℝ) * ∑ b : Fin c.B, netGradV c.act (c.dl b) W U v (c.inp b) i,
    (HasDerivAt.fun_sum fun (b : Fin c.B) _ => netGradV_hasDerivAt (hℓ b) W U v (c.inp b) i).const_mul _, rfl⟩

include hact hℓ in
theorem stepW_gradient (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    ∃ g, HasDerivAt (fun t => 1 / (c.B : ℝ) * ∑ b : Fin c.B,
        ℓ b (netOut c.act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v (c.inp b))) g 0 ∧
      c.stepW W U v i j = W i j - c.η * n * g :=
  ⟨1 / (c.B : ℝ) * ∑ b : Fin c.B, netGradW c.act c.dact (c.dl b) W U v (c.inp b) i j,
    (HasDerivAt.fun_sum fun (b : Fin c.B) _ => netGradW_hasDerivAt hact (hℓ b) W U v (c.inp b) i j).const_mul _, rfl⟩

include hact hℓ in
theorem stepU_gradient (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ) (i : Fin n)
    (j : Fin c.d) :
    ∃ g, HasDerivAt (fun t => 1 / (c.B : ℝ) * ∑ b : Fin c.B,
        ℓ b (netOut c.act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v (c.inp b))) g 0 ∧
      c.stepU W U v i j = U i j - c.η * n * g :=
  ⟨1 / (c.B : ℝ) * ∑ b : Fin c.B, netGradU c.act c.dact (c.dl b) W U v (c.inp b) i j,
    (HasDerivAt.fun_sum fun (b : Fin c.B) _ => netGradU_hasDerivAt hact (hℓ b) W U v (c.inp b) i j).const_mul _, rfl⟩

end Cfg

end TensorEngine.BatchLimit
