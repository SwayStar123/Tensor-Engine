/- Blocks that are exactly iid across heads: a deterministic (per-channel constant) input to dense matrices gives
   block vectors with iid N(0, 1) coordinates, independent across blocks, so the block average is a row average of
   an iid Gaussian array (`Programs.lln_rows`) and the master theorem's limit is a Gaussian expectation over a
   single block. Used for the nondegeneracy witnesses of the per-head attention and per-expert programs. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.UsedOnce

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- A flat iid N(0, 1) family indexed by (row, column) is an iid array. -/
theorem stdG_nested (a b : ℕ) :
    (stdG (Fin a × Fin b)).map (fun (x : Fin a × Fin b → ℝ) (i : Fin a) (l : Fin b) => x (i, l))
      = Limits.weightLaw a b := by
  let lin : (Fin a × Fin b → ℝ) →ₗ[ℝ] (Fin a → Fin b → ℝ) :=
    { toFun := fun x i l => x (i, l), map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  have hG : HasGaussianLaw (fun (x : Fin a × Fin b → ℝ) (i : Fin a) (l : Fin b) => x (i, l)) (stdG (Fin a × Fin b)) :=
    (IsGaussian.hasGaussianLaw_id (μ := stdG (Fin a × Fin b))).map_fun (LinearMap.toContinuousLinearMap lin)
  have hrows : iIndepFun (fun (i : Fin a) (x : Fin a × Fin b → ℝ) (l : Fin b) => x (i, l)) (stdG (Fin a × Fin b)) :=
    hG.iIndepFun_of_covariance_eval (X := fun (i : Fin a) (l : Fin b) (x : Fin a × Fin b → ℝ) => x (i, l))
      fun i j hij k l => by
      rw [cov_coord, ite_eq_right]
      intro h
      exact hij (Prod.mk.inj h).1
  have hmeas : ∀ i, AEMeasurable (fun (x : Fin a × Fin b → ℝ) (l : Fin b) => x (i, l)) (stdG (Fin a × Fin b)) :=
    fun i => (measurable_pi_iff.2 fun _ => measurable_pi_apply _).aemeasurable
  rw [(iIndepFun_iff_map_fun_eq_pi_map hmeas).1 hrows]
  show _ = Measure.pi fun _ : Fin a => stdG (Fin b)
  congr 1
  funext i
  exact stdG_map_comp (g := fun l : Fin b => ((i, l) : Fin a × Fin b)) fun x y h => (Prod.mk.inj h).2


/-- Normalised sums over pairwise disjoint index sets of size m of an iid N(0, 1) family are iid N(0, 1). -/
theorem map_sel_sum {A ι : Type*} [Fintype A] [DecidableEq A] [Fintype ι] [DecidableEq ι] (m : ℕ) (hm : 0 < m)
    (T : ι → Finset A) (hcard : ∀ i, (T i).card = m) (hdisj : ∀ i i', i ≠ i' → Disjoint (T i) (T i')) :
    (stdG A).map (fun (x : A → ℝ) (i : ι) => (∑ a ∈ T i, x a) / Real.sqrt m) = stdG ι := by
  let L : (A → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => (∑ a ∈ T i, x a) / Real.sqrt m
      map_add' := fun x y => by
        funext i
        simp [Finset.sum_add_distrib, add_div]
      map_smul' := fun c x => by
        funext i
        simp [← Finset.mul_sum, mul_div_assoc] }
  have hcoef : ∀ i a, coefOf L i a = if a ∈ T i then 1 / Real.sqrt m else 0 := by
    intro i a
    simp only [coefOf, L, LinearMap.coe_mk, AddHom.coe_mk, Finset.sum_pi_single']
    split_ifs <;> simp
  have hsq : (1 / Real.sqrt m) * (1 / Real.sqrt m) = 1 / (m : ℝ) := by
    rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg m)]
  have hmr : (m : ℝ) ≠ 0 := by positivity
  have horth : ∀ i i', ∑ a, coefOf L i a * coefOf L i' a = if i = i' then 1 else 0 := by
    intro i i'
    simp_rw [hcoef]
    by_cases h : i = i'
    · subst h
      simp only [if_true]
      calc ∑ a, (if a ∈ T i then 1 / Real.sqrt m else 0) * (if a ∈ T i then 1 / Real.sqrt m else 0)
          = ∑ a ∈ T i, (1 / Real.sqrt m) * (1 / Real.sqrt m) := by
            have : ∀ a, (if a ∈ T i then 1 / Real.sqrt m else 0) * (if a ∈ T i then 1 / Real.sqrt m else 0)
                = if a ∈ T i then (1 / Real.sqrt m) * (1 / Real.sqrt m) else 0 := fun a => by
              split_ifs <;> simp
            simp_rw [this]
            rw [Finset.sum_ite_mem, Finset.univ_inter]
        _ = 1 := by rw [Finset.sum_const, hcard, hsq, nsmul_eq_mul]; field_simp
    · rw [if_neg h]
      refine Finset.sum_eq_zero fun a _ => ?_
      by_cases ha : a ∈ T i
      · have : a ∉ T i' := fun ha' => Finset.disjoint_left.1 (hdisj i i' h) ha ha'
        simp [this]
      · simp [ha]
  have := map_linear_orthonormal L horth
  exact this

/-- Normalised sums over pairwise disjoint index sets of an iid N(0, 1) family, each normalised by its own size, are
    iid N(0, 1). -/
theorem map_sel_sum_var {A ι : Type*} [Fintype A] [DecidableEq A] [Fintype ι] [DecidableEq ι]
    (T : ι → Finset A) (hpos : ∀ i, 0 < (T i).card) (hdisj : ∀ i i', i ≠ i' → Disjoint (T i) (T i')) :
    (stdG A).map (fun (x : A → ℝ) (i : ι) => (∑ a ∈ T i, x a) / Real.sqrt (T i).card) = stdG ι := by
  let L : (A → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => (∑ a ∈ T i, x a) / Real.sqrt (T i).card
      map_add' := fun x y => by
        funext i
        simp [Finset.sum_add_distrib, add_div]
      map_smul' := fun c x => by
        funext i
        simp [← Finset.mul_sum, mul_div_assoc] }
  have hcoef : ∀ i a, coefOf L i a = if a ∈ T i then 1 / Real.sqrt (T i).card else 0 := by
    intro i a
    simp only [coefOf, L, LinearMap.coe_mk, AddHom.coe_mk, Finset.sum_pi_single']
    split_ifs <;> simp
  have hsq : ∀ i, (1 / Real.sqrt (T i).card) * (1 / Real.sqrt (T i).card) = 1 / ((T i).card : ℝ) := by
    intro i
    rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  have horth : ∀ i i', ∑ a, coefOf L i a * coefOf L i' a = if i = i' then 1 else 0 := by
    intro i i'
    simp_rw [hcoef]
    by_cases h : i = i'
    · subst h
      simp only [if_true]
      have hmr : ((T i).card : ℝ) ≠ 0 := by have := hpos i; positivity
      calc ∑ a, (if a ∈ T i then 1 / Real.sqrt (T i).card else 0) * (if a ∈ T i then 1 / Real.sqrt (T i).card else 0)
          = ∑ a ∈ T i, (1 / Real.sqrt (T i).card) * (1 / Real.sqrt (T i).card) := by
            have : ∀ a, (if a ∈ T i then 1 / Real.sqrt (T i).card else 0) * (if a ∈ T i then 1 / Real.sqrt (T i).card else 0)
                = if a ∈ T i then (1 / Real.sqrt (T i).card) * (1 / Real.sqrt (T i).card) else 0 := fun a => by
              split_ifs <;> simp
            simp_rw [this]
            rw [Finset.sum_ite_mem, Finset.univ_inter]
        _ = 1 := by rw [Finset.sum_const, hsq, nsmul_eq_mul]; field_simp
    · rw [if_neg h]
      refine Finset.sum_eq_zero fun a _ => ?_
      by_cases ha : a ∈ T i
      · have : a ∉ T i' := fun ha' => Finset.disjoint_left.1 (hdisj i i' h) ha ha'
        simp [this]
      · simp [ha]
  exact map_linear_orthonormal L horth

end TensorEngine.Blocks
