import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Convention-I population factors expressed in the transpose scales. -/
def sourceScales (σ : Fin M → ℝ) : Scales :=
  ⟨fun k => if P.tr k then σ (P.mat k) else 1,
   fun k => if P.tr k then σ (P.mat k) else (σ (P.mat k))⁻¹⟩

/-- The hybrid rescales only transposes whose reference scales vanish. -/
def diagonal (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) : Row k :=
  fun j => if P.tr j = true ∧ σ₀ (P.mat j) = 0 then σ (P.mat j) * u j else u j

/-- Hybrid scales vary with the evaluation ratios but not the choice of vanishing matrices. -/
def companionScales (σ₀ σ : Fin M → ℝ) : Scales :=
  ⟨fun k => if P.tr k = true ∧ σ₀ (P.mat k) = 0 then 1 else (sourceScales P σ).σ k,
    (sourceScales P σ).γ⟩

/-- Substitute the vanishing transpose multipliers before evaluating the original row kernels. -/
def Program.companion (σ₀ σ : Fin M → ℝ) : Program C M L :=
  {P with toProgram := {P.toProgram with
    φ := fun k x => P.φ k (diagonal P σ₀ σ x.1, x.2)
    scalar := fun j => match P.scalar j with
      | .map Φ => .map Φ
      | .moment ψ => .moment fun x => ψ (diagonal P σ₀ σ x.1, x.2)}}

lemma diagonal_mask (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) :
    diagonal P σ₀ σ (P.mask c u) = P.mask c (diagonal P σ₀ σ u) := by
  funext i
  simp only [diagonal, Program.mask]
  split_ifs <;> simp

/-- Evaluate a scalar instruction with either an empirical or population averaging operator. -/
def readScalar {a k d : ℕ} (s : Scalar a d) (h : a ≤ k) (t : Row d)
    (E : (Row k → ℝ) → ℝ) : ℝ :=
  match s with
  | .map Φ => Φ t
  | .moment ψ => E fun u => ψ (GenX.restrRow h u, t)

lemma population_read (p : Scales) {k : ℕ} (j : Fin L) (h : P.time j = k) :
    (P.pop p k).θ j = readScalar (P.scalar j) h.le (prior j (P.pop p k).θ)
      (fun g => ∫ u, g (P.mask (P.momentClass j) u) ∂(P.pop p k).law) := by
  refine (windowPopulation_instruction (P := P) p j h).trans ?_
  cases P.scalar j <;> rfl

def multiplier (σ₀ σ : Fin M → ℝ) (k : ℕ) :=
  if P.tr k = true ∧ σ₀ (P.mat k) = 0 then σ (P.mat k) else 1

lemma diagonal_apply (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) (i : Fin k) :
    diagonal P σ₀ σ u i = multiplier P σ₀ σ i * u i := by
  simp only [multiplier, diagonal]
  split <;> simp

lemma companion_read (σ₀ σ : Fin M → ℝ) (j : Fin L) {k : ℕ} (h : P.time j ≤ k)
    (z : Row L) (E : (Row k → ℝ) → ℝ) :
    readScalar ((P.companion σ₀ σ).scalar j) h (prior j z) E =
      readScalar (P.scalar j) h (prior j z) (fun g => E fun u => g (diagonal P σ₀ σ u)) := by
  simp only [Program.companion]
  cases P.scalar j <;> rfl

lemma companion_gate (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) (t : Row L) :
    (P.companion σ₀ σ).gate k u t = P.gate k (diagonal P σ₀ σ u) t := by
  change P.toProgram.input k (diagonal P σ₀ σ (P.mask (P.inputClass k) u)) t = _
  rw [diagonal_mask]
  rfl

end TensorEngine.BorelFeedback.VarDim
