/- Finite Gaussian identities for the lookup-led Gram law. These are integrals over fresh
   draws, fixing everything they cannot affect. They do not prove the joint concentration
   or normalization step for the bound graph. -/
import TensorEngine.OpsReal
import TensorEngine.Proofs.Core.LedGram
import TensorEngine.Proofs.Programs.Kernel

namespace TensorEngine.Core.Cert

open Finset MeasureTheory Programs

/-- One coordinate of a sum of lookup outputs. A distinct table uses disjoint draw indices;
    ids within a table may repeat arbitrarily. Its population Gram has the table energies
    as coefficients of the id-equality indicators. -/
theorem gaussian_lookup_gram {ι : Type*} {d : ℕ} (L : Finset ι) (A : ι → ℝ) (u v : ι → Fin d)
    (apart : ∀ i ∈ L, ∀ j ∈ L, j ≠ i → u i ≠ v j) :
    ∫ w, (∑ i ∈ L, A i * w (u i)) * (∑ j ∈ L, A j * w (v j)) ∂stdPi d =
      ∑ i ∈ L, A i ^ 2 * (if u i = v i then 1 else 0) := by
  classical
  have hint : ∀ i j, Integrable (fun w => A i * w (u i) * (A j * w (v j))) (stdPi d) := fun i j =>
    ((memLp_coord (u i)).const_mul (A i)).integrable_mul ((memLp_coord (v j)).const_mul (A j))
  simp_rw [sum_mul_sum]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
  refine sum_congr rfl fun i hi => ?_
  rw [integral_finsetSum _ fun j _ => hint i j]
  simp_rw [mul_mul_mul_comm (A i) _ (A _) _, integral_const_mul, integral_coord_mul]
  rw [sum_eq_single_of_mem i hi fun j hj hne => by simp [apart i hi j hj hne], sq]

/-- A fresh Gaussian map against any fixed vector (in particular a lookup). The map input
    may depend on that vector. The mean-square cross error is the product of their energies
    divided by width, with no bound on correlations between different maps. -/
theorem gaussian_map_cross {n d : ℕ} (u : Fin n → ℝ) (x : Fin d → ℝ) (a : ℝ) :
    ∫ w, ((∑ i, u i * Ops.linear a (fun i j => w (finProdFinEquiv (i, j))) x i) / n) ^ 2
      ∂stdPi (n * d) = ((∑ i, u i ^ 2) / n) * (a ^ 2 * ∑ j, x j ^ 2) / n := by
  let c := fun ij : Fin n × Fin d => u ij.1 * (a * x ij.2) / n
  have he : ∀ w : Fin (n * d) → ℝ,
      (∑ i, u i * Ops.linear a (fun i j => w (finProdFinEquiv (i, j))) x i) / n =
        ∑ ij, c ij * w (finProdFinEquiv ij) := by
    intro w
    simp only [Ops.linear_apply, Fintype.sum_prod_type, c, sum_mul, mul_sum, sum_div]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  simp_rw [he, sq]
  rw [gaussian_lookup_gram univ c finProdFinEquiv finProdFinEquiv
    (fun _ _ _ _ h => finProdFinEquiv.injective.ne h.symm)]
  simp only [ite_true, mul_one, c, Fintype.sum_prod_type, sq, div_mul_eq_mul_div, mul_sum, sum_mul, sum_div]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

/-- Conditional second moment of one output coordinate of the executed value projection
    and average. H is in RMS units, so its Gram is H Hᵀ / n. -/
theorem gaussian_value_gram {m n : ℕ} (hn : 0 < n) (p : Fin m → ℝ) (H : Fin m → Fin n → ℝ) (σ : ℝ) :
    ∫ w, (Ops.attend p fun i => Ops.linear (σ / Real.sqrt n) (fun _ : Fin 1 => w) (H i) 0) ^ 2 ∂stdPi n =
      σ ^ 2 * quad p (fun i j => (∑ k, H i k * H j k) / n) := by
  let z := fun k => ∑ i, p i * H i k
  let u : Fin n := ⟨0, hn⟩
  have he : ∀ w, (Ops.attend p fun i => Ops.linear (σ / Real.sqrt n) (fun _ : Fin 1 => w) (H i) 0) =
      σ / Real.sqrt n * mv (fun _ => z) w u := by
    intro w
    simp only [Ops.attend_eq, Ops.linear_apply, mv, z, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun k _ => sum_congr rfl fun i _ => by ring
  have hg : quad p (fun i j => (∑ k, H i k * H j k) / n) =
      quad p (fun i j => ∑ k, H i k * H j k) / n := by
    simp only [quad, sum_div, mul_div_assoc]
  simp_rw [he, mul_pow, sq (mv _ _ _)]
  rw [integral_const_mul, integral_mv_mul, hg, quad_gram, div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  simp only [z, sq]
  ring

end TensorEngine.Core.Cert
