/- Non-vacuity witness, part 5: integrability of the witness network's forward values, and the generic Gaussian
   constructor of a layer's base claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.AdamMlp
import TensorEngine.Proofs.TrainedRules.GaussFields
import TensorEngine.Proofs.TrainedRules.WitnessNet3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

/-- The base claims of a layer with Gaussian init W0 = sd Z (independent standard Gaussian entries): the moment
    fields (L² entries, orthogonal entries, second moment sd²) are derived. -/
theorem tbase_of_gauss {A : Finset String} {r : String → ℝ} {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {m nn : ℝ → ℕ} (L : LinLayer Ω m nn)
    (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (hW : ∀ N i j ω, L.W0 N i j ω = L.sd N * Z N i j ω)
    (hI : ∀ N, iIndepFun (fun q : Fin (m N) × Fin (nn N) => Z N q.1 q.2))
    (hL : ∀ N i j, HasLaw (Z N i j) (gaussianReal 0 1))
    {X : ∀ N, Ω N → Fin (nn N) → ℝ} {DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ} {σ k fi fo : Exp}
    (hm : ∀ N, 0 < m N) (hnn : ∀ N, 0 < nn N) (hn : ThetaSize A r nn fi) (hmN : ThetaSize A r m fo)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hind : ∀ N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => X N ω j))
    (hs : Upper A r (fun N => L.sd N ^ 2) σ) (hk2 : Upper A r (fun N => L.kf N ^ 2) k) :
    TBase L A r X DX σ k fi fo := by
  have hW' : ∀ N i j, L.W0 N i j = fun ω => L.sd N * Z N i j ω := fun N i j => funext (hW N i j)
  refine ⟨hm, hnn, hn, hmN, fun N i j => ?_, hX2, hD2, fun N i j j' hjj => ?_, fun N i j => ?_, hind, hs, hk2⟩
  · rw [hW']; exact (memLp_of_stdGauss (hL N i j)).const_mul _
  · rw [hW', hW']
    have h1 : ∫ ω, L.sd N * Z N i j ω * (L.sd N * Z N i j' ω) = L.sd N * L.sd N * ∫ ω, Z N i j ω * Z N i j' ω := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    rw [h1]
    have hne : ((i, j) : Fin (m N) × Fin (nn N)) ≠ (i, j') := fun h => hjj (by simpa using congrArg Prod.snd h)
    rw [integral_mul_of_stdGauss (hL N i j) (hL N i j') ((hI N).indepFun hne), mul_zero]
  · rw [hW']
    have h1 : ∫ ω, (L.sd N * Z N i j ω) ^ 2 = L.sd N ^ 2 * ∫ ω, (Z N i j ω) ^ 2 := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    rw [h1, integral_sq_of_stdGauss (hL N i j), mul_one]

namespace Witness

theorem msInt_zero (n : ℝ → ℕ) : MsInt Om n (fun _ _ _ => (0 : ℝ)) := fun N => by
  simp [Ops.meanSquare_eq]

theorem memLp_sum_coords (N : ℝ) (ι : Type) (s : Finset ι) (f : ι → Idx N) :
    MemLp (fun ω : Om N => ∑ k ∈ s, ω (f k)) 2 := by
  refine memLp_finset_sum s fun k _ => ?_
  exact memLp_coord (ι := Idx N) (f k)

theorem memLp_y1 (N : ℝ) (j : Fin (n1 N)) : MemLp (fun ω : Om N => net.y1 N ω j) 2 := by
  have : (fun ω : Om N => net.y1 N ω j) = fun ω => ∑ k : Fin (d0 N), ω (Sum.inl (j, k)) :=
    funext fun ω => y1_eq N ω j
  rw [this]
  exact memLp_sum_coords N _ _ _

theorem memLp_relu {Ω : Type} [MeasureSpace Ω] {f : Ω → ℝ} (hf : MemLp f 2) : MemLp (fun ω => max (f ω) 0) 2 := by
  refine hf.of_le (hf.aestronglyMeasurable.sup aestronglyMeasurable_const) (Filter.Eventually.of_forall fun ω => ?_)
  simp only [Real.norm_eq_abs]
  rw [abs_le]
  constructor
  · have := abs_nonneg (f ω)
    have := le_max_right (f ω) 0
    linarith [neg_abs_le (f ω)]
  · rcases le_total (f ω) 0 with h | h
    · rw [max_eq_right h]; exact abs_nonneg _
    · rw [max_eq_left h]; exact le_abs_self _

theorem memLp_h1 (N : ℝ) (j : Fin (n1 N)) : MemLp (fun ω : Om N => net.h1 N ω j) 2 := by
  have : (fun ω : Om N => net.h1 N ω j) = fun ω => max (net.y1 N ω j) 0 := funext fun ω => h1_eq N ω j
  rw [this]
  exact memLp_relu (memLp_y1 N j)

/-- The entries of a linear output are in L² when its rows are independent of its (L²) input. -/
theorem memLp_linear_entry {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {m nn : ℕ}
    (W : Fin m → Fin nn → Ω → ℝ) (X : Fin nn → Ω → ℝ) (hW : ∀ i j, MemLp (W i j) 2) (hX : ∀ j, MemLp (X j) 2)
    (hind : ∀ i, IndepFun (fun ω j => W i j ω) (fun ω j => X j ω)) (i : Fin m) :
    MemLp (fun ω => ∑ j, W i j ω * X j ω) 2 := by
  refine memLp_finset_sum Finset.univ fun j _ => ?_
  exact memLp_two_mul_of_indep (hW i j) (hX j) ((hind i).comp
    (φ := fun y : Fin nn → ℝ => y j) (ψ := fun y : Fin nn → ℝ => y j) (by fun_prop) (by fun_prop))

theorem memLp_y2 (N : ℝ) (j : Fin (n2 N)) : MemLp (fun ω : Om N => net.y2 N ω j) 2 := by
  have h := memLp_linear_entry (fun (i : Fin (n2 N)) (k : Fin (n1 N)) ω => lay2.W0 N i k ω)
    (fun k ω => net.h1 N ω k) (fun i k => by
      show MemLp (fun ω : Om N => N ^ (-(1 / 2 : ℝ)) * Z2 N i k ω) 2
      exact (memLp_coord (ι := Idx N) _).const_mul _) (fun k => memLp_h1 N k) (hind2 N) j
  have : (fun ω : Om N => net.y2 N ω j) = fun ω => ∑ k, lay2.W0 N j k ω * net.h1 N ω k := by
    funext ω; rw [y2_eq]; rfl
  rw [this]; exact h

theorem memLp_h2 (N : ℝ) (j : Fin (n2 N)) : MemLp (fun ω : Om N => net.h2 N ω j) 2 := by
  have : (fun ω : Om N => net.h2 N ω j) = fun ω => max (net.y2 N ω j) 0 := funext fun ω => h2_eq N ω j
  rw [this]
  exact memLp_relu (memLp_y2 N j)

theorem memLp_y3 (N : ℝ) (j : Fin (n3 N)) : MemLp (fun ω : Om N => net.y3 N ω j) 2 := by
  have h := memLp_linear_entry (fun (i : Fin (n3 N)) (k : Fin (n2 N)) ω => lay3.W0 N i k ω)
    (fun k ω => net.h2 N ω k) (fun i k => by
      show MemLp (fun ω : Om N => N ^ (-1 : ℝ) * Z3 N i k ω) 2
      exact (memLp_coord (ι := Idx N) _).const_mul _) (fun k => memLp_h2 N k) (hind3 N) j
  have : (fun ω : Om N => net.y3 N ω j) = fun ω => ∑ k, lay3.W0 N j k ω * net.h2 N ω k := by
    funext ω; rw [y3_eq]; rfl
  rw [this]; exact h

end Witness

end TensorEngine.Rules.Trained
