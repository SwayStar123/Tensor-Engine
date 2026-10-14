/- Proofs of the generated claim statements of area StreamMix (`TensorEngine/Generated/StreamMix.lean`, generated
   from `tensor_engine/claims/streammix.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds` when the
   claim has an exponent reading) per claim; `TensorEngine/Axioms/StreamMix.lean` checks they use no `sorry`.

   Helpers here: the Schur test for doubly-stochastic matrices (`ds_contract`), the second moment of a constant plus
   a sum of orthogonal mean-zero terms (`orth_sum_sq`), and the weighted Jensen inequality used by the Sinkhorn step
   (`weighted_mean_sq_le`). -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.StreamMix
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.SumsBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace StreamMix

/-! ### Helpers -/

/-- Weighted Jensen for squares: (Σ_k y_k w_k)² ≤ (Σ_k y_k) (Σ_k y_k w_k²) for nonnegative weights. -/
lemma weighted_mean_sq_le {n : ℕ} (y w : Fin n → ℝ) (hy : ∀ k, 0 ≤ y k) :
    (∑ k, y k * w k) ^ 2 ≤ (∑ k, y k) * ∑ k, y k * w k ^ 2 := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => Real.sqrt (y k))
    (fun k => Real.sqrt (y k) * w k)
  have e1 : ∑ k, Real.sqrt (y k) * (Real.sqrt (y k) * w k) = ∑ k, y k * w k := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← mul_assoc, Real.mul_self_sqrt (hy k)]
  have e2 : ∑ k, Real.sqrt (y k) ^ 2 = ∑ k, y k :=
    Finset.sum_congr rfl fun k _ => Real.sq_sqrt (hy k)
  have e3 : ∑ k, (Real.sqrt (y k) * w k) ^ 2 = ∑ k, y k * w k ^ 2 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mul_pow, Real.sq_sqrt (hy k)]
  rw [e1, e2, e3] at hcs
  exact hcs

/-- Schur test: a nonnegative matrix with row and column sums at most 1 is an l2 contraction (per coordinate r). -/
lemma ds_contract {n d : ℕ} (P : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ)
    (h0 : ∀ i j, 0 ≤ P i j) (hrow : ∀ i, ∑ j, P i j ≤ 1) (hcol : ∀ j, ∑ i, P i j ≤ 1) :
    ∑ i, ∑ r, (∑ j, P i j * X j r) ^ 2 ≤ ∑ j, ∑ r, X j r ^ 2 := by
  have key : ∀ i r, (∑ j, P i j * X j r) ^ 2 ≤ ∑ j, P i j * X j r ^ 2 := by
    intro i r
    have hcs := weighted_mean_sq_le (P i) (fun j => X j r) (h0 i)
    have hnn : 0 ≤ ∑ j, P i j * X j r ^ 2 :=
      Finset.sum_nonneg fun j _ => mul_nonneg (h0 i j) (sq_nonneg _)
    calc (∑ j, P i j * X j r) ^ 2 ≤ (∑ j, P i j) * ∑ j, P i j * X j r ^ 2 := hcs
      _ ≤ 1 * ∑ j, P i j * X j r ^ 2 := mul_le_mul_of_nonneg_right (hrow i) hnn
      _ = ∑ j, P i j * X j r ^ 2 := one_mul _
  have percol : ∀ r, ∑ i, (∑ j, P i j * X j r) ^ 2 ≤ ∑ j, X j r ^ 2 := by
    intro r
    calc ∑ i, (∑ j, P i j * X j r) ^ 2 ≤ ∑ i, ∑ j, P i j * X j r ^ 2 :=
          Finset.sum_le_sum fun i _ => key i r
      _ = ∑ j, (∑ i, P i j) * X j r ^ 2 := by
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
      _ ≤ ∑ j, 1 * X j r ^ 2 :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hcol j) (sq_nonneg _)
      _ = ∑ j, X j r ^ 2 := by simp
  calc ∑ i, ∑ r, (∑ j, P i j * X j r) ^ 2 = ∑ r, ∑ i, (∑ j, P i j * X j r) ^ 2 := Finset.sum_comm
    _ ≤ ∑ r, ∑ j, X j r ^ 2 := Finset.sum_le_sum fun r _ => percol r
    _ = ∑ j, ∑ r, X j r ^ 2 := Finset.sum_comm

/-- Column sums 1 conserve the stream sum. -/
lemma ds_sum {n d : ℕ} (P : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ) (hcol : ∀ j, ∑ i, P i j = 1) (r : Fin d) :
    ∑ i, ∑ j, P i j * X j r = ∑ j, X j r := by
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.sum_mul, hcol j, one_mul]

section Probability

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- E[(c + Σ_l f_l)²] = c² + Σ_l E[f_l²] for mean-zero, pairwise orthogonal f_l in L². -/
theorem orth_sum_sq {L : ℕ} (c : ℝ) (f : Fin L → Ω → ℝ) (hL2 : ∀ l, MemLp (f l) 2)
    (hmean : ∀ l, ∫ ω, f l ω = 0) (horth : ∀ l l', l ≠ l' → ∫ ω, f l ω * f l' ω = 0) :
    ∫ ω, (c + ∑ l, f l ω) ^ 2 = c ^ 2 + ∑ l, ∫ ω, (f l ω) ^ 2 := by
  set S : Ω → ℝ := fun ω => ∑ l, f l ω with hS
  have hSL2 : MemLp S 2 := memLp_finsetSum _ fun l _ => hL2 l
  have hSint : Integrable S := hSL2.integrable one_le_two
  have hSmean : ∫ ω, S ω = 0 := by
    rw [hS, integral_finsetSum _ fun l _ => (hL2 l).integrable one_le_two]
    simp [hmean]
  have hS2 : ∫ ω, S ω ^ 2 = ∑ l, ∫ ω, (f l ω) ^ 2 := by
    rw [hS, integral_sq_sum f (fun i j => (hL2 i).integrable_mul (hL2 j))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single i (fun j _ hji => horth i j (Ne.symm hji))
      (fun h => absurd (Finset.mem_univ i) h)]
    congr 1; ext ω; ring
  have hexp : ∀ ω, (c + ∑ l, f l ω) ^ 2 = c ^ 2 + 2 * c * S ω + S ω ^ 2 := fun ω => by
    rw [hS]; ring
  simp_rw [hexp]
  have hlin : Integrable (fun ω => c ^ 2 + 2 * c * S ω) := (integrable_const _).add (hSint.const_mul _)
  rw [integral_add hlin hSL2.integrable_sq, integral_add (integrable_const _) (hSint.const_mul _),
    integral_const, integral_const_mul, hSmean, hS2]
  simp

/-- A fixed array plus blocks' linear images of writes that are mean zero and orthogonal across blocks: the second
    moment splits exactly into the array's and each block's. -/
theorem orth_stream_eq {L n d : ℕ} (A : Fin n → Fin d → ℝ) (Q : Fin L → Fin n → Fin n → ℝ)
    (V : Fin L → Fin n → Fin d → Ω → ℝ) (hV : ∀ l j r, MemLp (V l j r) 2)
    (hVmean : ∀ l j r, ∫ ω, V l j r ω = 0)
    (hVorth : ∀ l l' j k r, l ≠ l' → ∫ ω, V l j r ω * V l' k r ω = 0) :
    ∫ ω, ∑ i, ∑ r, (A i r + ∑ l, ∑ j, Q l i j * V l j r ω) ^ 2
      = ∑ i, ∑ r, A i r ^ 2 + ∑ l, ∫ ω, ∑ i, ∑ r, (∑ j, Q l i j * V l j r ω) ^ 2 := by
  set f : Fin n → Fin d → Fin L → Ω → ℝ := fun i r l ω => ∑ j, Q l i j * V l j r ω with hf
  have hfL2 : ∀ i r l, MemLp (f i r l) 2 := fun i r l =>
    memLp_finsetSum _ fun j _ => (hV l j r).const_mul (Q l i j)
  have hfmean : ∀ i r l, ∫ ω, f i r l ω = 0 := by
    intro i r l
    simp only [hf]
    rw [integral_finsetSum _ fun j _ => ((hV l j r).integrable one_le_two).const_mul _]
    simp [integral_const_mul, hVmean]
  have hforth : ∀ i r l l', l ≠ l' → ∫ ω, f i r l ω * f i r l' ω = 0 := by
    intro i r l l' hll
    simp only [hf]
    have hexp : ∀ ω, (∑ j, Q l i j * V l j r ω) * (∑ k, Q l' i k * V l' k r ω)
        = ∑ j, ∑ k, (Q l i j * Q l' i k) * (V l j r ω * V l' k r ω) := by
      intro ω
      rw [Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
    simp_rw [hexp]
    have hint : ∀ j k, Integrable (fun ω => (Q l i j * Q l' i k) * (V l j r ω * V l' k r ω)) :=
      fun j k => ((hV l j r).integrable_mul (hV l' k r)).const_mul _
    rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => hint j k]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [integral_finsetSum _ fun k _ => hint j k]
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [integral_const_mul, hVorth l l' j k r hll, mul_zero]
  have hentry : ∀ i r, ∫ ω, (A i r + ∑ l, f i r l ω) ^ 2 = A i r ^ 2 + ∑ l, ∫ ω, (f i r l ω) ^ 2 :=
    fun i r => orth_sum_sq (A i r) (f i r) (hfL2 i r) (hfmean i r) (hforth i r)
  have hZsq : ∀ i r, Integrable (fun ω => (A i r + ∑ l, f i r l ω) ^ 2) := fun i r =>
    ((memLp_const (A i r)).add (memLp_finsetSum _ fun l _ => hfL2 i r l)).integrable_sq
  have hwsq : ∀ l i r, Integrable (fun ω => (f i r l ω) ^ 2) := fun l i r => (hfL2 i r l).integrable_sq
  have hstream : ∀ ω, ∑ i, ∑ r, (A i r + ∑ l, ∑ j, Q l i j * V l j r ω) ^ 2
      = ∑ i, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2 := fun ω => rfl
  simp_rw [hstream]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ => hZsq i r]
  have hinner : ∀ i, ∫ ω, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2 = ∑ r, (A i r ^ 2 + ∑ l, ∫ ω, (f i r l ω) ^ 2) :=
    fun i => by
      rw [integral_finsetSum _ fun r _ => hZsq i r]
      exact Finset.sum_congr rfl fun r _ => hentry i r
  simp only [hinner, Finset.sum_add_distrib]
  congr 1
  have hblock : ∀ l, ∫ ω, ∑ i, ∑ r, (f i r l ω) ^ 2 = ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 := fun l => by
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ => hwsq l i r]
    exact Finset.sum_congr rfl fun i _ => integral_finsetSum _ fun r _ => hwsq l i r
  have hblock' : ∀ l, ∫ ω, ∑ i, ∑ r, (∑ j, Q l i j * V l j r ω) ^ 2 = ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 :=
    fun l => hblock l
  simp only [hblock']
  calc ∑ i, ∑ r, ∑ l, ∫ ω, (f i r l ω) ^ 2 = ∑ i, ∑ l, ∑ r, ∫ ω, (f i r l ω) ^ 2 :=
        Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ l, ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 := Finset.sum_comm

end Probability

/-- Subtracting the mean over streams before a mixing with rows summing to 1: Σ_j (P_ij - 1/n) y_j
    = Σ_j P_ij (y_j - ȳ). -/
lemma dev_mix {n : ℕ} (P : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (hrow : ∀ i, ∑ j, P i j = 1) (i : Fin n) :
    ∑ j, (P i j - 1 / n) * y j = ∑ j, P i j * (y j - (∑ k, y k) / n) := by
  have h1 : ∑ j, (P i j - 1 / n) * y j = ∑ j, P i j * y j - (∑ k, y k) / n := by
    rw [show (∑ j, (P i j - 1 / n) * y j) = ∑ j, (P i j * y j - y j / n) from
      Finset.sum_congr rfl fun j _ => by ring, Finset.sum_sub_distrib, Finset.sum_div]
  have h2 : ∑ j, P i j * (y j - (∑ k, y k) / n) = ∑ j, P i j * y j - (∑ j, P i j) * ((∑ k, y k) / n) := by
    rw [show (∑ j, P i j * (y j - (∑ k, y k) / n)) = ∑ j, (P i j * y j - P i j * ((∑ k, y k) / n)) from
      Finset.sum_congr rfl fun j _ => by ring, Finset.sum_sub_distrib, Finset.sum_mul]
  rw [h1, h2, hrow i, one_mul]

/-- The deviation from the mean is an orthogonal projection: Σ_j (y_j - ȳ)² ≤ Σ_j y_j². -/
lemma dev_sq_le {n : ℕ} (y : Fin n → ℝ) : ∑ j, (y j - (∑ k, y k) / n) ^ 2 ≤ ∑ j, y j ^ 2 := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  set m := (∑ k, y k) / n with hm
  have hsum : ∑ k, y k = n * m := by rw [hm]; field_simp
  have hexp : ∑ j, (y j - m) ^ 2 = ∑ j, y j ^ 2 - n * m ^ 2 := by
    have : ∑ j, (y j - m) ^ 2 = ∑ j, y j ^ 2 - 2 * m * ∑ j, y j + ∑ _j : Fin n, m ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this, hsum]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  rw [hexp]
  nlinarith [sq_nonneg m, hnpos]

/-- A doubly-stochastic mixing of the deviations from the mean is a contraction of the original array. -/
lemma ds_dev_contract {n d : ℕ} (P : Fin n → Fin n → ℝ) (Y : Fin n → Fin d → ℝ)
    (h0 : ∀ i j, 0 ≤ P i j) (hrow : ∀ i, ∑ j, P i j = 1) (hcol : ∀ j, ∑ i, P i j = 1) :
    ∑ i, ∑ r, (∑ j, (P i j - 1 / n) * Y j r) ^ 2 ≤ ∑ j, ∑ r, Y j r ^ 2 := by
  set D : Fin n → Fin d → ℝ := fun j r => Y j r - (∑ k, Y k r) / n with hD
  have heq : ∀ i r, ∑ j, (P i j - 1 / n) * Y j r = ∑ j, P i j * D j r := fun i r =>
    dev_mix P (fun j => Y j r) hrow i
  simp only [heq]
  calc ∑ i, ∑ r, (∑ j, P i j * D j r) ^ 2 ≤ ∑ j, ∑ r, D j r ^ 2 :=
        ds_contract P D h0 (fun i => (hrow i).le) (fun j => (hcol j).le)
    _ = ∑ r, ∑ j, D j r ^ 2 := Finset.sum_comm
    _ ≤ ∑ r, ∑ j, Y j r ^ 2 := Finset.sum_le_sum fun r _ => dev_sq_le (fun j => Y j r)
    _ = ∑ j, ∑ r, Y j r ^ 2 := Finset.sum_comm

end StreamMix

open StreamMix

/-! ### weighted_sum_coherent -/

theorem weighted_sum_coherent_identity_holds : weighted_sum_coherent_identity := by
  intro n s w x
  refine ⟨?_, fun u hu => ?_⟩
  · have h := weighted_mean_sq_le (fun _ : Fin n => (1 : ℝ)) (fun i => w i * x i) (fun _ => zero_le_one)
    simp only [one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
    rw [mul_pow]
    calc s ^ 2 * (∑ i, w i * x i) ^ 2 ≤ s ^ 2 * ((n : ℝ) * ∑ i, (w i * x i) ^ 2) :=
          mul_le_mul_of_nonneg_left h (sq_nonneg s)
      _ = (n : ℝ) * (s ^ 2 * ∑ i, (w i * x i) ^ 2) := by ring
  · simp only [hu, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring

theorem weighted_sum_coherent_scaling_holds : weighted_sum_coherent_scaling := by
  intro N k κ a ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### weighted_sum_orthogonal -/

theorem weighted_sum_orthogonal_identity_holds : weighted_sum_orthogonal_identity := by
  intro Ω _ _ n s u hL2 horth
  have hint : ∀ i j, Integrable (fun ω => u i ω * u j ω) := fun i j => (hL2 i).integrable_mul (hL2 j)
  have hexp : ∀ ω, (s * ∑ i, u i ω) ^ 2 = s ^ 2 * (∑ i, u i ω) ^ 2 := fun ω => by ring
  simp_rw [hexp]
  rw [integral_const_mul, integral_sq_sum u hint]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hji => horth i j (Ne.symm hji)) (fun h => absurd (Finset.mem_univ i) h)]
  congr 1; ext ω; ring

theorem weighted_sum_orthogonal_scaling_holds : weighted_sum_orthogonal_scaling := by
  intro N k κ a ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### coefficient_gradient -/

theorem coefficient_gradient_identity_holds : coefficient_gradient_identity := by
  intro Ω _ _ K s σ g μ ξ hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have h := weighted_mean_plus_noise_uncorr g μ σ ξ hL2 horth hmean hvar
  have hexp : ∀ ω, (s * ∑ c, g c * (μ c + ξ c ω)) ^ 2 = s ^ 2 * (∑ c, g c * (μ c + ξ c ω)) ^ 2 :=
    fun ω => by ring
  simp_rw [hexp]
  rw [integral_const_mul, h]

theorem coefficient_gradient_scaling_holds : coefficient_gradient_scaling := by
  intro N t γ m σ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  rw [mul_add, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 2 <;> ring

/-! ### weighted_sum_vjp -/

theorem weighted_sum_vjp_identity_holds : weighted_sum_vjp_identity := by
  intro n m s w u g x v
  refine ⟨?_, ?_, fun i => ?_⟩
  · have hterm : ∀ r, HasDerivAt (fun t : ℝ => g r * (s * ∑ i, w i * (x i r + t * v i r)))
        (g r * (s * ∑ i, w i * v i r)) 0 := by
      intro r
      have hi : ∀ i, HasDerivAt (fun t : ℝ => w i * (x i r + t * v i r)) (w i * v i r) 0 := by
        intro i
        have h1 : HasDerivAt (fun t : ℝ => t * v i r) (1 * v i r) 0 := (hasDerivAt_id 0).mul_const (v i r)
        have h2 := (h1.const_add (x i r)).const_mul (w i)
        simpa using h2
      have hs : HasDerivAt (fun t : ℝ => ∑ i, w i * (x i r + t * v i r)) (∑ i, w i * v i r) 0 := by
        have := HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hi i)
        simpa using this
      exact (hs.const_mul s).const_mul (g r)
    have hsum : HasDerivAt (fun t : ℝ => ∑ r, g r * (s * ∑ i, w i * (x i r + t * v i r)))
        (∑ r, g r * (s * ∑ i, w i * v i r)) 0 := by
      have := HasDerivAt.fun_sum (u := Finset.univ) (fun r _ => hterm r)
      simpa using this
    convert hsum using 1
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => by ring
  · have hterm : ∀ r, HasDerivAt (fun t : ℝ => g r * (s * ∑ i, (w i + t * u i) * x i r))
        (g r * (s * ∑ i, u i * x i r)) 0 := by
      intro r
      have hi : ∀ i, HasDerivAt (fun t : ℝ => (w i + t * u i) * x i r) (u i * x i r) 0 := by
        intro i
        have h1 : HasDerivAt (fun t : ℝ => t * u i) (1 * u i) 0 := (hasDerivAt_id 0).mul_const (u i)
        have h2 := (h1.const_add (w i)).mul_const (x i r)
        simpa using h2
      have hs : HasDerivAt (fun t : ℝ => ∑ i, (w i + t * u i) * x i r) (∑ i, u i * x i r) 0 := by
        have := HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hi i)
        simpa using this
      exact (hs.const_mul s).const_mul (g r)
    have hsum : HasDerivAt (fun t : ℝ => ∑ r, g r * (s * ∑ i, (w i + t * u i) * x i r))
        (∑ r, g r * (s * ∑ i, u i * x i r)) 0 := by
      have := HasDerivAt.fun_sum (u := Finset.univ) (fun r _ => hterm r)
      simpa using this
    convert hsum using 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => by ring
  · rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun r _ => by ring

theorem weighted_sum_vjp_scaling_holds : weighted_sum_vjp_scaling := by
  intro N κ a γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### sinkhorn_entries -/

theorem sinkhorn_entries_identity_holds : sinkhorn_entries_identity := by
  intro n κ K a b hK hκ ha hb hrow
  set Q : Fin n → Fin n → ℝ := fun i j => a i * K i j * b j with hQ
  have hQpos : ∀ i j, 0 < Q i j := fun i j => mul_pos (mul_pos (ha i) (hK i j)) (hb j)
  have hspos : ∀ j, 0 < ∑ k, Q k j := fun j =>
    Finset.sum_pos (fun k _ => hQpos k j) ⟨j, Finset.mem_univ j⟩
  -- the cross ratio: Q_il Q_kj ≤ κ² Q_ij Q_kl for every four indices
  have cross : ∀ i j k l, Q i l * Q k j ≤ κ ^ 2 * (Q i j * Q k l) := by
    intro i j k l
    have h1 := hκ i l i j
    have h2 := hκ k j k l
    have hKK : K i l * K k j ≤ (κ * K i j) * (κ * K k l) :=
      mul_le_mul h1 h2 (hK k j).le (le_trans (hK i l).le h1)
    have hpos : 0 < a i * a k * b j * b l :=
      mul_pos (mul_pos (mul_pos (ha i) (ha k)) (hb j)) (hb l)
    have := mul_le_mul_of_nonneg_left hKK hpos.le
    simp only [hQ]
    nlinarith [this]
  have hn : ∀ j, (0 : ℝ) < n := fun j => by
    have : 0 < n := Fin.pos j
    exact_mod_cast this
  -- Σ_k Σ_l Q_kl = n (rows sum to 1)
  have htot : ∑ k, ∑ l, Q k l = n := by
    simp only [hQ, hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have hκpos : ∀ j : Fin n, 0 < κ := fun j => by
    have := hκ j j j j
    have h2 := hK j j
    by_contra hneg
    have : κ ≤ 0 := not_lt.mp hneg
    nlinarith
  refine ⟨fun j => ?_, fun i j => ⟨?_, ?_⟩, fun i j => ⟨?_, ?_⟩⟩
  · rw [← Finset.sum_div, div_self (hspos j).ne']
  · exact div_nonneg (hQpos i j).le (hspos j).le
  · rw [div_le_one (hspos j)]
    exact Finset.single_le_sum (fun k _ => (hQpos k j).le) (Finset.mem_univ i)
  · -- lower: Σ_k Q_kj ≤ κ² n Q_ij
    have hsum : ∑ k, ∑ l, Q i l * Q k j ≤ ∑ k, ∑ l, κ ^ 2 * (Q i j * Q k l) :=
      Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun l _ => cross i j k l
    have lhs : ∑ k, ∑ l, Q i l * Q k j = ∑ k, Q k j := by
      have : ∀ k, ∑ l, Q i l * Q k j = Q k j := fun k => by
        rw [← Finset.sum_mul]
        have := hrow i
        simp only [hQ] at this ⊢
        rw [this, one_mul]
      simp only [this]
    have rhs : ∑ k, ∑ l, κ ^ 2 * (Q i j * Q k l) = κ ^ 2 * Q i j * n := by
      rw [← htot, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [lhs, rhs] at hsum
    have hκn : 0 < (n : ℝ) * κ ^ 2 := mul_pos (hn i) (pow_pos (hκpos i) 2)
    rw [div_le_div_iff₀ hκn (hspos j)]
    simp only [hQ] at hsum ⊢
    nlinarith [hsum]
  · -- upper: Q_ij n ≤ κ² Σ_k Q_kj
    have hsum : ∑ k, ∑ l, Q i j * Q k l ≤ ∑ k, ∑ l, κ ^ 2 * (Q i l * Q k j) :=
      Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun l _ => by
        have := cross i l k j
        linarith
    have lhs : ∑ k, ∑ l, Q i j * Q k l = Q i j * n := by
      rw [← htot, Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by rw [Finset.mul_sum]
    have rhs : ∑ k, ∑ l, κ ^ 2 * (Q i l * Q k j) = κ ^ 2 * ∑ k, Q k j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      have hr : ∑ l, Q i l = 1 := by simpa [hQ] using hrow i
      calc ∑ l, κ ^ 2 * (Q i l * Q k j) = κ ^ 2 * ((∑ l, Q i l) * Q k j) := by
            rw [Finset.sum_mul, Finset.mul_sum]
        _ = κ ^ 2 * Q k j := by rw [hr, one_mul]
    rw [lhs, rhs] at hsum
    rw [div_le_div_iff₀ (hspos j) (hn i)]
    simp only [hQ] at hsum ⊢
    nlinarith [hsum]

theorem sinkhorn_entries_scaling_holds : sinkhorn_entries_scaling := by
  intro N k hN
  rw [← Real.rpow_neg hN.le]
  congr 1; ring

/-! ### sinkhorn_step_derivative -/

theorem sinkhorn_step_derivative_identity_holds : sinkhorn_step_derivative_identity := by
  refine ⟨fun n x w i hx => ?_, fun n ymax y w hy0 hymax hsum => ?_⟩
  · set S := ∑ k, x k with hS
    have hSpos : 0 < S := Finset.sum_pos (fun k _ => hx k) ⟨i, Finset.mem_univ i⟩
    have hnum : HasDerivAt (fun t : ℝ => x i * (1 + t * w i)) (x i * w i) 0 := by
      have h1 : HasDerivAt (fun t : ℝ => t * w i) (1 * w i) 0 := (hasDerivAt_id 0).mul_const (w i)
      have h2 := (h1.const_add 1).const_mul (x i)
      simpa using h2
    have hden : HasDerivAt (fun t : ℝ => ∑ k, x k * (1 + t * w k)) (∑ k, x k * w k) 0 := by
      have hk : ∀ k, HasDerivAt (fun t : ℝ => x k * (1 + t * w k)) (x k * w k) 0 := by
        intro k
        have h1 : HasDerivAt (fun t : ℝ => t * w k) (1 * w k) 0 := (hasDerivAt_id 0).mul_const (w k)
        have h2 := (h1.const_add 1).const_mul (x k)
        simpa using h2
      have := HasDerivAt.fun_sum (u := Finset.univ) (fun k _ => hk k)
      simpa using this
    have hd0 : (∑ k, x k * (1 + (0 : ℝ) * w k)) = S := by simp [hS]
    have hdiv := hnum.div hden (by rw [hd0]; exact hSpos.ne')
    convert hdiv using 1
    rw [hd0]
    simp only [zero_mul, add_zero, mul_one]
    have hmean : ∑ k, x k / S * w k = (∑ k, x k * w k) / S := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [hmean]
    field_simp
  · set m := ∑ k, y k * w k with hm
    have hm2 : m ^ 2 ≤ ymax * ∑ k, w k ^ 2 := by
      have h1 := weighted_mean_sq_le y w hy0
      rw [hsum, one_mul] at h1
      have h2 : ∑ k, y k * w k ^ 2 ≤ ∑ k, ymax * w k ^ 2 :=
        Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hymax k) (sq_nonneg _)
      rw [← Finset.mul_sum] at h2
      linarith
    have hA : ∑ i, (w i - m) ^ 2 ≤ 2 * (1 + n * ymax) * ∑ i, w i ^ 2 := by
      have h1 : ∑ i, (w i - m) ^ 2 ≤ ∑ i, (2 * w i ^ 2 + 2 * m ^ 2) :=
        Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (w i + m)]
      have h2 : ∑ i, (2 * w i ^ 2 + 2 * m ^ 2) = 2 * ∑ i, w i ^ 2 + 2 * n * m ^ 2 := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      have h3 : 2 * (n : ℝ) * m ^ 2 ≤ 2 * n * (ymax * ∑ k, w k ^ 2) :=
        mul_le_mul_of_nonneg_left hm2 (by positivity)
      rw [h2] at h1
      nlinarith [h1, h3]
    refine ⟨hA, ?_⟩
    have hB : ∑ i, (y i * (w i - m)) ^ 2 ≤ ∑ i, ymax ^ 2 * (w i - m) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hy0 i) (hymax i) 2) (sq_nonneg _)
    rw [← Finset.mul_sum] at hB
    calc ∑ i, (y i * (w i - m)) ^ 2 ≤ ymax ^ 2 * ∑ i, (w i - m) ^ 2 := hB
      _ ≤ ymax ^ 2 * (2 * (1 + n * ymax) * ∑ i, w i ^ 2) :=
          mul_le_mul_of_nonneg_left hA (sq_nonneg _)

theorem sinkhorn_step_derivative_scaling_holds : sinkhorn_step_derivative_scaling := by
  intro N ν k hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1; ring

/-! ### doubly_stochastic_contraction -/

theorem doubly_stochastic_contraction_identity_holds : doubly_stochastic_contraction_identity := by
  intro n d P X h0 hrow hcol
  refine ⟨ds_contract P X h0 hrow hcol, ?_⟩
  exact ds_contract (fun i j => P j i) X (fun i j => h0 j i) hcol hrow

theorem doubly_stochastic_contraction_scaling_holds : doubly_stochastic_contraction_scaling := by
  intro N ξ hN
  simp

/-! ### doubly_stochastic_product -/

theorem doubly_stochastic_product_identity_holds : doubly_stochastic_product_identity := by
  intro n P Q hP0 hProw hPcol hQ0 hQrow hQcol
  refine ⟨fun i j => Finset.sum_nonneg fun k _ => mul_nonneg (hP0 i k) (hQ0 k j), fun i => ?_, fun j => ?_⟩
  · rw [Finset.sum_comm]
    calc ∑ k, ∑ j, P i k * Q k j = ∑ k, P i k * ∑ j, Q k j :=
          Finset.sum_congr rfl fun k _ => (Finset.mul_sum _ _ _).symm
      _ = 1 := by simp [hQrow, hProw]
  · calc ∑ i, ∑ k, P i k * Q k j = ∑ k, (∑ i, P i k) * Q k j := by
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
      _ = 1 := by simp [hPcol, hQcol]

/-! ### doubly_stochastic_mean -/

theorem doubly_stochastic_mean_identity_holds : doubly_stochastic_mean_identity := by
  intro n d P X x
  refine ⟨fun hrow hX i r => ?_, fun hcol r => ds_sum P X hcol r⟩
  simp only [hX]
  rw [← Finset.sum_mul, hrow i, one_mul]

/-! ### hyper_stream_forward -/

theorem hyper_stream_forward_identity_holds : hyper_stream_forward_identity := by
  intro Ω _ _ L n d P0 P X0 V hP00 hP0row hP0col hP0' hProw hPcol hV hVmean hVorth
  -- the stream's entries: A + Σ_l f_l
  set A : Fin n → Fin d → ℝ := fun i r => ∑ j, P0 i j * X0 j r with hA
  set f : Fin n → Fin d → Fin L → Ω → ℝ := fun i r l ω => ∑ j, P l i j * V l j r ω with hf
  have hfL2 : ∀ i r l, MemLp (f i r l) 2 := fun i r l =>
    memLp_finsetSum _ fun j _ => (hV l j r).const_mul (P l i j)
  have hfmean : ∀ i r l, ∫ ω, f i r l ω = 0 := by
    intro i r l
    simp only [hf]
    rw [integral_finsetSum _ fun j _ => ((hV l j r).integrable one_le_two).const_mul _]
    simp [integral_const_mul, hVmean]
  have hforth : ∀ i r l l', l ≠ l' → ∫ ω, f i r l ω * f i r l' ω = 0 := by
    intro i r l l' hll
    simp only [hf]
    have hexp : ∀ ω, (∑ j, P l i j * V l j r ω) * (∑ k, P l' i k * V l' k r ω)
        = ∑ j, ∑ k, (P l i j * P l' i k) * (V l j r ω * V l' k r ω) := by
      intro ω
      rw [Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
    simp_rw [hexp]
    have hint : ∀ j k, Integrable (fun ω => (P l i j * P l' i k) * (V l j r ω * V l' k r ω)) :=
      fun j k => ((hV l j r).integrable_mul (hV l' k r)).const_mul _
    rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => hint j k]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [integral_finsetSum _ fun k _ => hint j k]
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [integral_const_mul, hVorth l l' j k r hll, mul_zero]
  -- each entry's second moment
  have hentry : ∀ i r, ∫ ω, (A i r + ∑ l, f i r l ω) ^ 2 = A i r ^ 2 + ∑ l, ∫ ω, (f i r l ω) ^ 2 :=
    fun i r => orth_sum_sq (A i r) (f i r) (hfL2 i r) (hfmean i r) (hforth i r)
  have hZL2 : ∀ i r, MemLp (fun ω => A i r + ∑ l, f i r l ω) 2 := fun i r =>
    (memLp_const (A i r)).add (memLp_finsetSum _ fun l _ => hfL2 i r l)
  have hZsq : ∀ i r, Integrable (fun ω => (A i r + ∑ l, f i r l ω) ^ 2) := fun i r => (hZL2 i r).integrable_sq
  have hstream : ∀ ω, ∑ i, ∑ r, (∑ j, P0 i j * X0 j r + ∑ l, ∑ j, P l i j * V l j r ω) ^ 2
      = ∑ i, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2 := fun ω => rfl
  have htotal : ∫ ω, ∑ i, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2
      = ∑ i, ∑ r, (A i r ^ 2 + ∑ l, ∫ ω, (f i r l ω) ^ 2) := by
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ => hZsq i r]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun r _ => hZsq i r]
    exact Finset.sum_congr rfl fun r _ => hentry i r
  simp_rw [hstream]
  refine ⟨?_, ?_⟩
  · -- upper bound: the start contracts, each block's write contracts
    rw [htotal]
    have hstart : ∑ i, ∑ r, A i r ^ 2 ≤ ∑ j, ∑ r, X0 j r ^ 2 :=
      ds_contract P0 X0 hP00 (fun i => (hP0row i).le) (fun j => (hP0col j).le)
    have hwsq : ∀ l i r, Integrable (fun ω => (f i r l ω) ^ 2) := fun l i r => (hfL2 i r l).integrable_sq
    have hVsq : ∀ l j r, Integrable (fun ω => (V l j r ω) ^ 2) := fun l j r => (hV l j r).integrable_sq
    have hwrite : ∀ l, ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 ≤ ∫ ω, ∑ j, ∑ r, (V l j r ω) ^ 2 := by
      intro l
      have hswap : ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 = ∫ ω, ∑ i, ∑ r, (f i r l ω) ^ 2 := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ => hwsq l i r]
        exact Finset.sum_congr rfl fun i _ => (integral_finsetSum _ fun r _ => hwsq l i r).symm
      rw [hswap]
      refine integral_mono (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ => hwsq l i r)
        (integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun r _ => hVsq l j r) fun ω => ?_
      exact ds_contract (P l) (fun j r => V l j r ω) (hP0' l) (fun i => (hProw l i).le) (fun j => (hPcol l j).le)
    have hsplit : ∑ i, ∑ r, (A i r ^ 2 + ∑ l, ∫ ω, (f i r l ω) ^ 2)
        = ∑ i, ∑ r, A i r ^ 2 + ∑ l, ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 := by
      simp only [Finset.sum_add_distrib]
      congr 1
      calc ∑ i, ∑ r, ∑ l, ∫ ω, (f i r l ω) ^ 2 = ∑ i, ∑ l, ∑ r, ∫ ω, (f i r l ω) ^ 2 :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ l, ∑ i, ∑ r, ∫ ω, (f i r l ω) ^ 2 := Finset.sum_comm
    rw [hsplit]
    exact add_le_add hstart (Finset.sum_le_sum fun l _ => hwrite l)
  · -- lower bound: columns summing to 1 conserve the stream sum, and ||Z||² ≥ ||Σ_i Z_i||² / n
    set B : Fin d → ℝ := fun r => ∑ j, X0 j r with hB
    set h : Fin d → Fin L → Ω → ℝ := fun r l ω => ∑ j, V l j r ω with hh
    have hcolsum : ∀ ω r, ∑ i, (A i r + ∑ l, f i r l ω) = B r + ∑ l, h r l ω := by
      intro ω r
      rw [Finset.sum_add_distrib]
      congr 1
      · exact ds_sum P0 X0 hP0col r
      · rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun l _ => ds_sum (P l) (fun j r => V l j r ω) (hPcol l) r
    have hhL2 : ∀ r l, MemLp (h r l) 2 := fun r l => memLp_finsetSum _ fun j _ => hV l j r
    have hhmean : ∀ r l, ∫ ω, h r l ω = 0 := by
      intro r l
      simp only [hh]
      rw [integral_finsetSum _ fun j _ => (hV l j r).integrable one_le_two]
      simp [hVmean]
    have hhorth : ∀ r l l', l ≠ l' → ∫ ω, h r l ω * h r l' ω = 0 := by
      intro r l l' hll
      simp only [hh]
      have hexp : ∀ ω, (∑ j, V l j r ω) * (∑ k, V l' k r ω) = ∑ j, ∑ k, V l j r ω * V l' k r ω :=
        fun ω => Finset.sum_mul_sum _ _ _ _
      simp_rw [hexp]
      have hint : ∀ j k, Integrable (fun ω => V l j r ω * V l' k r ω) :=
        fun j k => (hV l j r).integrable_mul (hV l' k r)
      rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => hint j k]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [integral_finsetSum _ fun k _ => hint j k]
      exact Finset.sum_eq_zero fun k _ => hVorth l l' j k r hll
    have hYL2 : ∀ r, MemLp (fun ω => B r + ∑ l, h r l ω) 2 := fun r =>
      (memLp_const (B r)).add (memLp_finsetSum _ fun l _ => hhL2 r l)
    have hYsq : ∀ r, Integrable (fun ω => (B r + ∑ l, h r l ω) ^ 2) := fun r => (hYL2 r).integrable_sq
    have hsumsq : ∫ ω, ∑ r, (B r + ∑ l, h r l ω) ^ 2
        = ∑ r, (∑ j, X0 j r) ^ 2 + ∑ l, ∫ ω, ∑ r, (∑ j, V l j r ω) ^ 2 := by
      rw [integral_finsetSum _ fun r _ => hYsq r]
      have hr : ∀ r, ∫ ω, (B r + ∑ l, h r l ω) ^ 2 = B r ^ 2 + ∑ l, ∫ ω, (h r l ω) ^ 2 :=
        fun r => orth_sum_sq (B r) (h r) (hhL2 r) (hhmean r) (hhorth r)
      simp only [hr, Finset.sum_add_distrib]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [integral_finsetSum _ fun r _ => (hhL2 r l).integrable_sq]
    have hpt : ∀ ω, (∑ r, (B r + ∑ l, h r l ω) ^ 2) / n ≤ ∑ i, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2 := by
      intro ω
      rcases Nat.eq_zero_or_pos n with hn | hn
      · subst hn
        simp
      · have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
        rw [div_le_iff₀ hnpos]
        have hcs : ∀ r, (∑ i, (A i r + ∑ l, f i r l ω)) ^ 2
            ≤ n * ∑ i, (A i r + ∑ l, f i r l ω) ^ 2 := by
          intro r
          have := weighted_mean_sq_le (fun _ : Fin n => (1 : ℝ)) (fun i => A i r + ∑ l, f i r l ω)
            (fun _ => zero_le_one)
          simpa using this
        calc ∑ r, (B r + ∑ l, h r l ω) ^ 2 = ∑ r, (∑ i, (A i r + ∑ l, f i r l ω)) ^ 2 := by
              simp only [hcolsum ω]
          _ ≤ ∑ r, n * ∑ i, (A i r + ∑ l, f i r l ω) ^ 2 := Finset.sum_le_sum fun r _ => hcs r
          _ = (∑ i, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2) * n := by
              rw [← Finset.mul_sum, Finset.sum_comm, mul_comm]
    calc (∑ r, (∑ j, X0 j r) ^ 2 + ∑ l, ∫ ω, ∑ r, (∑ j, V l j r ω) ^ 2) / n
        = (∫ ω, ∑ r, (B r + ∑ l, h r l ω) ^ 2) / n := by rw [hsumsq]
      _ = ∫ ω, (∑ r, (B r + ∑ l, h r l ω) ^ 2) / n := (integral_div _ _).symm
      _ ≤ ∫ ω, ∑ i, ∑ r, (A i r + ∑ l, f i r l ω) ^ 2 :=
          integral_mono ((integrable_finsetSum _ fun r _ => hYsq r).div_const _)
            (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ => hZsq i r) hpt

theorem hyper_stream_forward_scaling_holds : hyper_stream_forward_scaling := by
  intro N ς D φ ω β hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

/-! ### hyper_stream_deviation -/

theorem hyper_stream_deviation_identity_holds : hyper_stream_deviation_identity := by
  refine ⟨fun n d D X m hD i r => ?_, ?_⟩
  · have h : ∑ j, D i j * (X j r - m r) = ∑ j, D i j * X j r - (∑ j, D i j) * m r := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [h, hD i, zero_mul, sub_zero]
  · intro Ω _ _ L n d P0 P x0 V hP0row hP0 hProw hPcol hV hVmean hVorth
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn
      simp
    have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
    -- the deviation from the mean over streams is Σ_l (P_l - J/n) V_l: the copies cancel
    have hdev : ∀ ω i r, (∑ j, P0 i j * x0 r + ∑ l, ∑ j, P l i j * V l j r ω)
        - (∑ i', (∑ j, P0 i' j * x0 r + ∑ l, ∑ j, P l i' j * V l j r ω)) / n
        = 0 + ∑ l, ∑ j, (P l i j - 1 / n) * V l j r ω := by
      intro ω i r
      have hcopy : ∀ i', ∑ j, P0 i' j * x0 r = x0 r := fun i' => by
        rw [← Finset.sum_mul, hP0row i', one_mul]
      have htot : ∑ i', (∑ j, P0 i' j * x0 r + ∑ l, ∑ j, P l i' j * V l j r ω)
          = n * x0 r + ∑ l, ∑ j, V l j r ω := by
        rw [Finset.sum_add_distrib]
        simp only [hcopy, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        congr 1
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun l _ => ds_sum (P l) (fun j r => V l j r ω) (hPcol l) r
      have hsplit : ∑ l, ∑ j, (P l i j - 1 / n) * V l j r ω
          = ∑ l, ∑ j, P l i j * V l j r ω - (∑ l, ∑ j, V l j r ω) / n := by
        rw [Finset.sum_div, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun l _ => ?_
        rw [Finset.sum_div, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [htot, hcopy i, zero_add, hsplit]
      field_simp
      ring
    simp_rw [hdev]
    have key := orth_stream_eq (fun _ _ => (0 : ℝ)) (fun l i j => P l i j - 1 / n) V hV hVmean hVorth
    rw [key]
    have hz : ∑ i : Fin n, ∑ r : Fin d, (0 : ℝ) ^ 2 = 0 := by simp
    rw [hz, zero_add]
    refine Finset.sum_le_sum fun l _ => integral_mono ?_ ?_ fun ω =>
      ds_dev_contract (P l) (fun j r => V l j r ω) (hP0 l) (hProw l) (hPcol l)
    · exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun r _ =>
        (memLp_finsetSum _ fun j _ => (hV l j r).const_mul _).integrable_sq
    · exact integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun r _ => (hV l j r).integrable_sq

theorem hyper_stream_deviation_scaling_holds : hyper_stream_deviation_scaling := by
  intro N ς D φ ω β hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

/-! ### hyper_depth_bound -/

/-- The writes' share of the stack's second moment with a depth multiplier c L^-α: L^(1-2α) c² s². -/
lemma hyper_depth_share (L : ℕ) (c α s : ℝ) (hL : 1 ≤ L) :
    (L : ℝ) * ((c * (L : ℝ) ^ (-α)) ^ 2 * s ^ 2) = (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s ^ 2) := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  rw [mul_pow, rpow_sq_eq hLpos, show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos, Real.rpow_one]
  ring

theorem hyper_depth_bound_identity_holds : hyper_depth_bound_identity := by
  refine ⟨fun L c α s hL hα => ?_, fun c α s M hα hcs => ?_⟩
  · rw [hyper_depth_share L c α s hL]
    have h1 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
    have h2 : 0 ≤ c ^ 2 * s ^ 2 := by positivity
    nlinarith
  · have hcs2 : 0 < c ^ 2 * s ^ 2 := by
      rw [← mul_pow]; exact lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hcs))
    have ht := (tendsto_rpow_atTop (show (0 : ℝ) < 1 - 2 * α by linarith)).comp tendsto_natCast_atTop_atTop
    obtain ⟨L0, hL0⟩ := Filter.eventually_atTop.mp (ht.eventually_gt_atTop (M / (c ^ 2 * s ^ 2)))
    refine ⟨max L0 1, fun L hL => ?_⟩
    rw [hyper_depth_share L c α s (le_of_max_le_right hL)]
    have h := hL0 L (le_of_max_le_left hL)
    simp only [Function.comp] at h
    rw [div_lt_iff₀ hcs2] at h
    linarith

theorem hyper_depth_bound_scaling_holds : hyper_depth_bound_scaling := by
  intro N D φ ω β ς hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

end TensorEngine
