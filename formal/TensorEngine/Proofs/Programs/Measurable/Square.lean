import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareInstance

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open BorelFeedback.VarDim

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Absorb arbitrary, possibly zero, per-use scales before taking the unit-width-class instance. -/
def rowProgram : BorelFeedback.Program M 0 where
  mat := mat
  tr := tr
  time := Fin.elim0
  ordered := fun j => Fin.elim0 j
  scalar j := Fin.elim0 j
  φ k x := σ k * φ k x.1

lemma rowProgram_run (n K : ℕ) :
    (rowProgram mat tr σ φ).run n K = gvarsT mat tr σ φ n K :=
  (gvarsT_eq_rowX mat tr σ φ n K).symm

lemma rowProgram_law (K : ℕ) :
    ((rowProgram mat tr σ φ).pop K).law = limLaw mat tr σ φ 1 K := by
  rw [BorelFeedback.pop_eq_frozen]
  change limLaw mat tr 1 (fun k u => σ k * φ k u) 1 K = _
  induction K with
  | zero => rfl
  | succ k ih =>
    rw [limLaw, limLaw, ih]
    congr 1
    apply stepRow_congr_inp
    funext a u
    simp [inp]

variable {mat tr σ φ}

lemma rowProgram_constant (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) (K : ℕ) :
    BorelFeedback.ConstantHyp (rowProgram mat tr σ φ) K := by
  let P := rowProgram mat tr σ φ
  have hm (a : ℕ) : Measurable (fun u => σ a * φ a u) := (hφm a).const_mul _
  have hg (a : ℕ) : PolyBounded (fun u => σ a * φ a u) := (PolyBounded.const _).mul (hφ a)
  have hs : BorelFeedback.Standing P K :=
    ⟨fun a _ => (hm a).comp measurable_fst, fun a _ => hg a, fun j => Fin.elim0 j, fun j => Fin.elim0 j⟩
  apply (square_constant P hs).1
  refine moment_free_constant _ _ (fun a _ => ?_) (fun a _ => ?_) (square_classScales P)
  · simp only [square_gate]
    exact hm a
  · simp only [square_gate]
    exact hg a

end TensorEngine.Programs.Measurable
