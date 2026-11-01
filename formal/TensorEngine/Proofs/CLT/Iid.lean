import Mathlib.Probability.CentralLimitTheorem
import TensorEngine.Proofs.CLT.Transfer

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

/-- The central-limit fluctuation of the empirical mean, on its actual finite product space. -/
def fluctuation {A : Type*} [MeasurableSpace A] (ν : Measure A) (ψ : A → ℝ)
    (n : ℕ) (y : Fin n → A) : ℝ :=
  (Real.sqrt n)⁻¹ * ((∑ i, ψ (y i)) - n * ∫ z, ψ z ∂ν)

lemma fluctuation_eq_sqrt_mean {A : Type*} [MeasurableSpace A] (ν : Measure A)
    (ψ : A → ℝ) (n : ℕ) (y : Fin n → A) :
    fluctuation ν ψ n y = Real.sqrt n * ((∑ i, ψ (y i)) / n - ∫ z, ψ z ∂ν) := by
  by_cases hn : n = 0
  · subst n
    simp [fluctuation]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.mpr (Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn))
  unfold fluctuation
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg n)]

/-- The iid CLT transferred from a single infinite product space to width-dependent finite spaces. -/
theorem iid_clt {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {ψ : A → ℝ} (hψ : Measurable ψ) (h2 : MemLp ψ 2 ν) :
    TendstoInDistribution (fluctuation ν ψ) atTop id
      (fun n => Measure.pi fun _ : Fin n => ν) (gaussianReal 0 (Var[ψ; ν]).toNNReal) := by
  let P : Measure (ℕ → A) := Measure.infinitePi fun _ => ν
  let X : ℕ → (ℕ → A) → ℝ := fun k y => ψ (y k)
  have hrow (k : ℕ) : IdentDistrib (fun y : ℕ → A => y k) id P ν :=
    ⟨(measurable_pi_apply k).aemeasurable, aemeasurable_id, by
      simpa [P] using Measure.infinitePi_map_eval (fun _ : ℕ => ν) k⟩
  have hident (k : ℕ) : IdentDistrib (X k) ψ P ν := (hrow k).comp hψ
  have hmean : ∫ y, X 0 y ∂P = ∫ z, ψ z ∂ν := (hident 0).integral_eq
  have hvar : Var[X 0; P] = Var[ψ; ν] := (hident 0).variance_eq
  have hclt := tendstoInDistribution_inv_sqrt_mul_sum_sub
    (X := X) (P := P) (P' := gaussianReal 0 (Var[ψ; ν]).toNNReal)
    (Y := id) (by simp [hvar])
    ((hident 0).memLp_iff.mpr h2)
    (iIndepFun_infinitePi (fun _ => hψ))
    (fun k => (hident k).trans (hident 0).symm)
  have hmap (n : ℕ) : P.map (fun y : ℕ → A => fun i : Fin n => y i) =
      Measure.pi (fun _ : Fin n => ν) := iid_prefix_law ν n
  have hm (n : ℕ) : Measurable (fluctuation ν ψ n) :=
    (Finset.measurable_sum _ (fun i _ => hψ.comp (measurable_pi_apply i))).sub_const _ |>.const_mul _
  refine ⟨fun n => (hm n).aemeasurable, aemeasurable_id, ?_⟩
  refine hclt.tendsto.congr' (Filter.Eventually.of_forall fun n => ?_)
  apply Subtype.ext
  symm
  change (Measure.pi (fun _ : Fin n => ν)).map (fluctuation ν ψ n) = _
  rw [← hmap n, Measure.map_map (hm n) (by fun_prop)]
  congr 1
  funext y
  change (Real.sqrt n)⁻¹ * ((∑ i : Fin n, ψ (y i)) - n * ∫ z, ψ z ∂ν) = _
  rw [Fin.sum_univ_eq_sum_range (fun k => ψ (y k)) n]
  simp only [X, hmean]

#print axioms iid_clt

end TensorEngine.CLT
