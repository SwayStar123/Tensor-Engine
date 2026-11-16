/- Continuity of the regression quantities in the seed Gram entries (P76 §5.5, (5.17)–(5.21); gap G5a).

   A function of a Gram function Γ that reads only the entries below K and is continuous at the population Gram Γ_*
   stays within ε of its population value once every entry below K is within some δ > 0 of Γ_*
   (`exists_delta_of_continuousAt`). This applies to det Γ|_S (`continuous_detF`), the operator norm of
   (Γ|_S)⁻¹ (`continuousAt_invNormF`) and q(Γ) = Γ_kk − Σ_j ((Γ|_S)⁻¹Γ_·k)_j Γ_jk (`continuousAt_qF`), the last two
   at an invertible Γ_*|_S. The constants (5.17)–(5.21) are obtained this way rather than from Lemma 3.1's explicit
   bounds. -/
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Topology.Algebra.Module.FiniteDimension
import TensorEngine.Proofs.Programs.Measurable.BasisEvent

open Finset Matrix Filter Topology
open scoped Ring

noncomputable section

namespace TensorEngine.Programs.Measurable

section Restrict

variable (K : ℕ)

/-- The entries of a Gram function below K. -/
def gramRestr (Γ : ℕ → ℕ → ℝ) : Fin K × Fin K → ℝ := fun p => Γ p.1 p.2

/-- The Gram function with the given entries below K and 0 elsewhere. -/
def gramExt (v : Fin K × Fin K → ℝ) : ℕ → ℕ → ℝ := fun a b => if h : a < K ∧ b < K then v (⟨a, h.1⟩, ⟨b, h.2⟩) else 0

lemma continuous_gramExt : Continuous (gramExt K) :=
  continuous_pi fun a => continuous_pi fun b => by
    unfold gramExt
    split_ifs
    · exact continuous_apply _
    · exact continuous_const

lemma gramExt_restr {Γ : ℕ → ℕ → ℝ} {a b : ℕ} (ha : a < K) (hb : b < K) : gramExt K (gramRestr K Γ) a b = Γ a b := by
  simp [gramExt, gramRestr, ha, hb]

/-- F reads only the entries below K. -/
def ReadsBelow (F : (ℕ → ℕ → ℝ) → ℝ) : Prop := ∀ Γ Γ', (∀ a < K, ∀ b < K, Γ a b = Γ' a b) → F Γ = F Γ'

variable {K}

/-- **ε–δ in the seed entries**: F reading the entries below K and continuous at the extension of Γ₀'s entries. -/
theorem exists_delta_of_continuousAt {F : (ℕ → ℕ → ℝ) → ℝ} (hF : ReadsBelow K F) {Γ₀ : ℕ → ℕ → ℝ}
    (hc : ContinuousAt F (gramExt K (gramRestr K Γ₀))) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, ∀ Γ, (∀ a < K, ∀ b < K, |Γ a b - Γ₀ a b| < δ) → |F Γ - F Γ₀| < ε := by
  have hext : ∀ Γ, F (gramExt K (gramRestr K Γ)) = F Γ := fun Γ =>
    hF _ _ fun a ha b hb => gramExt_restr K ha hb
  obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.1 (hc.comp (continuous_gramExt K).continuousAt) ε hε
  refine ⟨δ, hδ, fun Γ hΓ => ?_⟩
  have hd : dist (gramRestr K Γ) (gramRestr K Γ₀) < δ :=
    (dist_pi_lt_iff hδ).2 fun p => by simpa [gramRestr, Real.dist_eq] using hΓ p.1 p.1.2 p.2 p.2.2
  have := h hd
  rwa [Function.comp_apply, Function.comp_apply, hext, hext, Real.dist_eq] at this

end Restrict

variable (S : Finset ℕ)

lemma continuous_entry (a b : ℕ) : Continuous fun Γ : ℕ → ℕ → ℝ => Γ a b :=
  (continuous_apply b).comp (continuous_apply a)

lemma continuous_gramMat : Continuous fun Γ : ℕ → ℕ → ℝ => gramMat Γ S :=
  continuous_pi fun i => continuous_pi fun j => continuous_entry i j

lemma readsBelow_gramMat {K : ℕ} (hS : S ⊆ range K) {F : Matrix S S ℝ → ℝ} :
    ReadsBelow K fun Γ => F (gramMat Γ S) := fun Γ Γ' h => by
  have hG : gramMat Γ S = gramMat Γ' S :=
    Matrix.ext fun i j => h _ (mem_range.1 (hS i.2)) _ (mem_range.1 (hS j.2))
  simp only [hG]

lemma gramMat_ext_restr {K : ℕ} (hS : S ⊆ range K) (Γ : ℕ → ℕ → ℝ) :
    gramMat (gramExt K (gramRestr K Γ)) S = gramMat Γ S := by
  refine Matrix.ext fun i j => ?_
  exact gramExt_restr K (mem_range.1 (hS i.2)) (mem_range.1 (hS j.2))

/-- det Γ|_S. -/
def detF (Γ : ℕ → ℕ → ℝ) : ℝ := (gramMat Γ S).det

lemma continuous_detF : Continuous (detF S) := (continuous_gramMat S).matrix_det

lemma continuousAt_gramMat_inv {Γ₀ : ℕ → ℕ → ℝ} (h : detF S Γ₀ ≠ 0) :
    ContinuousAt (fun Γ => (gramMat Γ S)⁻¹) Γ₀ :=
  (continuousAt_matrix_inv (gramMat Γ₀ S) (NormedRing.inverse_continuousAt (Units.mk0 _ h))).comp
    (f := fun Γ : ℕ → ℕ → ℝ => gramMat Γ S) (continuous_gramMat S).continuousAt

/-- ‖(Γ|_S)⁻¹‖ as an operator on Euclidean space. -/
def invNormF (Γ : ℕ → ℕ → ℝ) : ℝ := ‖(toEuclideanCLM (𝕜 := ℝ) (gramMat Γ S))⁻¹ʳ‖

lemma continuousAt_invNormF {Γ₀ : ℕ → ℕ → ℝ} (h : detF S Γ₀ ≠ 0) : ContinuousAt (invNormF S) Γ₀ := by
  have hu : IsUnit (toEuclideanCLM (𝕜 := ℝ) (gramMat Γ₀ S)) :=
    ((isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 h)).map _
  have hT : Continuous (toEuclideanCLM (𝕜 := ℝ) (n := S)) :=
    (toEuclideanCLM (𝕜 := ℝ) (n := S)).toAlgEquiv.toLinearMap.continuous_of_finiteDimensional
  exact continuous_norm.continuousAt.comp ((NormedRing.inverse_continuousAt hu.unit).comp_of_eq
    (hT.comp (continuous_gramMat S)).continuousAt hu.unit_spec.symm)

/-- q(Γ) = Γ_kk − Σ_{j<k} ((Γ|_S)⁻¹Γ_·k)_j Γ_jk. -/
def qF (k : ℕ) (Γ : ℕ → ℕ → ℝ) : ℝ := Γ k k - ∑ j ∈ range k, solveMat Γ S (fun j => Γ j k) j * Γ j k

lemma continuousAt_solveMat {Γ₀ : ℕ → ℕ → ℝ} (h : detF S Γ₀ ≠ 0) (k j : ℕ) :
    ContinuousAt (fun Γ => solveMat Γ S (fun i => Γ i k) j) Γ₀ := by
  unfold solveMat
  by_cases hj : j ∈ S
  · simp only [hj, dite_true, mulVec, dotProduct]
    refine tendsto_finsetSum (f := fun (i : S) (Γ : ℕ → ℕ → ℝ) => (gramMat Γ S)⁻¹ ⟨j, hj⟩ i * Γ i k) _
      fun i _ => ?_
    exact (((continuous_apply i).comp (continuous_apply ⟨j, hj⟩)).continuousAt.comp
      (continuousAt_gramMat_inv S h)).mul (continuous_entry i k).continuousAt
  · simp only [hj, dite_false]
    exact continuousAt_const

lemma continuousAt_qF {Γ₀ : ℕ → ℕ → ℝ} (h : detF S Γ₀ ≠ 0) (k : ℕ) : ContinuousAt (qF S k) Γ₀ :=
  (continuous_entry k k).continuousAt.sub (tendsto_finsetSum
    (f := fun j (Γ : ℕ → ℕ → ℝ) => solveMat Γ S (fun i => Γ i k) j * Γ j k) _ fun j _ =>
      (continuousAt_solveMat S h k j).mul (continuous_entry j k).continuousAt)

lemma readsBelow_qF {k : ℕ} (hS : S ⊆ range k) : ReadsBelow (k + 1) (qF S k) := fun Γ Γ' h => by
  have hS' : S ⊆ range (k + 1) := hS.trans (range_subset_range.2 k.le_succ)
  have hsol : ∀ j, solveMat Γ S (fun i => Γ i k) j = solveMat Γ' S (fun i => Γ' i k) j := fun j => by
    unfold solveMat
    split_ifs with hj
    · congr 1
      · exact congrArg _ (Matrix.ext fun a b => h _ (mem_range.1 (hS' a.2)) _ (mem_range.1 (hS' b.2)))
      · exact funext fun i => h _ (mem_range.1 (hS' i.2)) _ k.lt_succ_self
    · rfl
  unfold qF
  rw [h k k.lt_succ_self k k.lt_succ_self]
  congr 1
  exact sum_congr rfl fun j hj => by
    rw [hsol, h j (Nat.lt_succ_of_lt (mem_range.1 hj)) k k.lt_succ_self]

end TensorEngine.Programs.Measurable
