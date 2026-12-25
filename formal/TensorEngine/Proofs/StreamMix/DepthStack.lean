/- The executed multi-stream stack's writes' part under fixed mixings and writes orthogonal across blocks
   (`hyper_depth_bound`): it unrolls into fixed kernels acting on each block's write (`hyper_stack_unroll`), so its
   second moment is the sum of the blocks' (`hyper_stack_second_moment`), each within the write's band
   (`hyper_block_moment_le`, `hyper_block_moment_ge`: moments of the write's envelope and floor times the branch). Also the transport in the summed square over the streams, which
   costs the stream count (`transport_sq_sum_le`, `transport_adjoint_sq_sum_le`). -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace StreamMix

/-! ### Transport in the summed square over the streams -/

/-- A kernel combination of bounded entries is bounded: |Σ_j K_jk a_j| ≤ B for column mass at most one. -/
lemma kernel_abs_le {n : ℕ} (K : Fin n → Fin n → ℝ) (a : Fin n → ℝ) (B : ℝ) (h0 : ∀ j k, 0 ≤ K j k)
    (hcol : ∀ k, ∑ j, K j k ≤ 1) (hB : 0 ≤ B) (ha : ∀ j, |a j| ≤ B) (k : Fin n) : |∑ j, K j k * a j| ≤ B :=
  calc |∑ j, K j k * a j| ≤ ∑ j, |K j k * a j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, K j k * B := Finset.sum_le_sum fun j _ => by
        rw [abs_mul, abs_of_nonneg (h0 j k)]
        exact mul_le_mul_of_nonneg_left (ha j) (h0 j k)
    _ = (∑ j, K j k) * B := (Finset.sum_mul _ _ _).symm
    _ ≤ 1 * B := mul_le_mul_of_nonneg_right (hcol k) hB
    _ = B := one_mul B

/-- Forward: Σ_k (Σ_j M_jk v_j)² ≤ n Σ_j v_j² for a nonnegative kernel of column mass at most one. -/
lemma transport_sq_sum_le {n : ℕ} (M : Fin n → Fin n → ℝ) (v : Fin n → ℝ) (h0 : ∀ j k, 0 ≤ M j k)
    (hcol : ∀ k, ∑ j, M j k ≤ 1) : ∑ k, (∑ j, M j k * v j) ^ 2 ≤ (n : ℝ) * ∑ j, v j ^ 2 := by
  have hS : 0 ≤ ∑ j, v j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hv : ∀ j, |v j| ≤ √(∑ j, v j ^ 2) := fun j =>
    Real.abs_le_sqrt (Finset.single_le_sum (f := fun j => v j ^ 2) (fun i _ => sq_nonneg _) (Finset.mem_univ j))
  have hk : ∀ k, (∑ j, M j k * v j) ^ 2 ≤ ∑ j, v j ^ 2 := fun k => by
    have h := kernel_abs_le M v _ h0 hcol (Real.sqrt_nonneg _) hv k
    calc (∑ j, M j k * v j) ^ 2 = |∑ j, M j k * v j| ^ 2 := (sq_abs _).symm
      _ ≤ √(∑ j, v j ^ 2) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h 2
      _ = ∑ j, v j ^ 2 := Real.sq_sqrt hS
  calc ∑ k, (∑ j, M j k * v j) ^ 2 ≤ ∑ _k : Fin n, ∑ j, v j ^ 2 := Finset.sum_le_sum fun k _ => hk k
    _ = (n : ℝ) * ∑ j, v j ^ 2 := by simp

/-- Backward: Σ_j (Σ_k M_jk g_k)² ≤ n Σ_k g_k² for a nonnegative kernel of column mass at most one. -/
lemma transport_adjoint_sq_sum_le {n : ℕ} (M : Fin n → Fin n → ℝ) (g : Fin n → ℝ) (h0 : ∀ j k, 0 ≤ M j k)
    (hcol : ∀ k, ∑ j, M j k ≤ 1) : ∑ j, (∑ k, M j k * g k) ^ 2 ≤ (n : ℝ) * ∑ k, g k ^ 2 := by
  have h1 : ∑ j, |∑ k, M j k * g k| ≤ ∑ k, |g k| :=
    calc ∑ j, |∑ k, M j k * g k| ≤ ∑ j, ∑ k, M j k * |g k| := Finset.sum_le_sum fun j _ =>
          (Finset.abs_sum_le_sum_abs _ _).trans (le_of_eq (Finset.sum_congr rfl fun k _ => by
            rw [abs_mul, abs_of_nonneg (h0 j k)]))
      _ = ∑ k, (∑ j, M j k) * |g k| := by
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
      _ ≤ ∑ k, 1 * |g k| := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hcol k) (abs_nonneg _)
      _ = ∑ k, |g k| := by simp
  have h2 : ∑ j, (∑ k, M j k * g k) ^ 2 ≤ (∑ j, |∑ k, M j k * g k|) ^ 2 := by
    simp_rw [← sq_abs (∑ k, M _ k * g k)]
    exact Finset.sum_sq_le_sq_sum_of_nonneg fun j _ => abs_nonneg _
  have h3 : (∑ k, |g k|) ^ 2 ≤ (n : ℝ) * ∑ k, g k ^ 2 := by
    have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun k : Fin n => |g k|)
    simpa [sq_abs] using h
  exact h2.trans ((pow_le_pow_left₀ (Finset.sum_nonneg fun j _ => abs_nonneg _) h1 2).trans h3)

/-! ### One block's write through a fixed kernel -/

/-- Upper: Σ_k (Σ_j K_jk c_j b)² ≤ n χ² b² for write entries |c_j| ≤ χ and column mass at most one. -/
lemma kernel_write_sq_le {n : ℕ} (K : Fin n → Fin n → ℝ) (c : Fin n → ℝ) (b chi : ℝ) (h0 : ∀ j k, 0 ≤ K j k)
    (hcol : ∀ k, ∑ j, K j k ≤ 1) (hc : ∀ j, |c j| ≤ chi) :
    ∑ k, (∑ j, K j k * (c j * b)) ^ 2 ≤ (n : ℝ) * (chi ^ 2 * b ^ 2) := by
  have hk : ∀ k, (∑ j, K j k * (c j * b)) ^ 2 ≤ chi ^ 2 * b ^ 2 := fun k => by
    have hchi : 0 ≤ chi := (abs_nonneg _).trans (hc k)
    have h := kernel_abs_le K c chi h0 hcol hchi hc k
    have e : ∑ j, K j k * (c j * b) = (∑ j, K j k * c j) * b := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [e, mul_pow, ← sq_abs (∑ j, K j k * c j)]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) h 2) (sq_nonneg b)
  calc ∑ k, (∑ j, K j k * (c j * b)) ^ 2 ≤ ∑ _k : Fin n, chi ^ 2 * b ^ 2 := Finset.sum_le_sum fun k _ => hk k
    _ = (n : ℝ) * (chi ^ 2 * b ^ 2) := by simp

/-- Lower: n χ² b² ≤ Σ_k (Σ_j K_jk c_j b)² for write entries c_j ≥ χ ≥ 0 and column mass exactly one. -/
lemma kernel_write_sq_ge {n : ℕ} (K : Fin n → Fin n → ℝ) (c : Fin n → ℝ) (b clo : ℝ) (h0 : ∀ j k, 0 ≤ K j k)
    (hcol : ∀ k, ∑ j, K j k = 1) (hclo : 0 ≤ clo) (hc : ∀ j, clo ≤ c j) :
    (n : ℝ) * (clo ^ 2 * b ^ 2) ≤ ∑ k, (∑ j, K j k * (c j * b)) ^ 2 := by
  have hk : ∀ k, clo ^ 2 * b ^ 2 ≤ (∑ j, K j k * (c j * b)) ^ 2 := fun k => by
    have h : clo ≤ ∑ j, K j k * c j :=
      calc clo = (∑ j, K j k) * clo := by rw [hcol k, one_mul]
        _ = ∑ j, K j k * clo := Finset.sum_mul _ _ _
        _ ≤ ∑ j, K j k * c j := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hc j) (h0 j k)
    have e : ∑ j, K j k * (c j * b) = (∑ j, K j k * c j) * b := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [e, mul_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hclo h 2) (sq_nonneg b)
  calc (n : ℝ) * (clo ^ 2 * b ^ 2) = ∑ _k : Fin n, clo ^ 2 * b ^ 2 := by simp
    _ ≤ ∑ k, (∑ j, K j k * (c j * b)) ^ 2 := Finset.sum_le_sum fun k _ => hk k

/-! ### The executed stack unrolled -/

/-- The writes' part of the executed stack is each block's write through a fixed nonnegative kernel of column mass
    at most one, exactly one when the mixings' is: the kernels depend on the mixings only. -/
lemma hyper_stack_unroll {n d : ℕ} (s : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (h0 : ∀ l j k, 0 ≤ M l j k)
    (hcol : ∀ l k, ∑ j, M l j k ≤ 1) (L : ℕ) :
    ∃ K : ℕ → Fin n → Fin n → ℝ, (∀ l j k, 0 ≤ K l j k) ∧ (∀ l k, ∑ j, K l j k ≤ 1) ∧
      ((∀ l k, ∑ j, M l j k = 1) → ∀ l k, ∑ j, K l j k = 1) ∧
      ∀ (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (X Y : ℕ → Fin n → Fin d → ℝ), Y 0 = X 0 →
        (∀ l, X (l + 1) = Ops.hyperUpdate s (X l) (M l) (c l) (b l)) →
        (∀ l, Y (l + 1) = Ops.hyperUpdate 0 (Y l) (M l) (c l) (b l)) →
        ∀ k r, X L k r - Y L k r = s * ∑ l ∈ Finset.range L, ∑ j, K l j k * (c l j * b l r) := by
  induction L with
  | zero =>
    refine ⟨fun _ j k => if j = k then 1 else 0, fun l j k => by positivity, fun l k => by simp,
      fun _ l k => by simp, fun c b X Y hY _ _ k r => by simp [hY]⟩
  | succ L ih =>
    obtain ⟨K, hK0, hKcol, hKone, hK⟩ := ih
    have swap : ∀ (l : ℕ) (k : Fin n), ∑ j, ∑ i, K l j i * M L i k = ∑ i, (∑ j, K l j i) * M L i k := fun l k => by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => (Finset.sum_mul _ _ _).symm
    refine ⟨fun l j k => if l = L then (if j = k then 1 else 0) else ∑ i, K l j i * M L i k, fun l j k => ?_,
      fun l k => ?_, fun hM l k => ?_, fun c b X Y hY hX hYs k r => ?_⟩
    · by_cases hl : l = L
      · simp only [hl, ite_true]
        positivity
      · simp only [hl, ite_false]
        exact Finset.sum_nonneg fun i _ => mul_nonneg (hK0 l j i) (h0 L i k)
    · by_cases hl : l = L
      · simp [hl]
      · simp only [hl, ite_false]
        rw [swap]
        calc ∑ i, (∑ j, K l j i) * M L i k ≤ ∑ i, 1 * M L i k :=
              Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hKcol l i) (h0 L i k)
          _ ≤ 1 := by simpa using hcol L k
    · by_cases hl : l = L
      · simp [hl]
      · simp only [hl, ite_false]
        rw [swap]
        simp [hKone hM, hM L k]
    · have hstep : X (L + 1) k r - Y (L + 1) k r = ∑ j, M L j k * (X L j r - Y L j r) + s * (c L k * b L r) := by
        rw [hX L, hYs L]
        simp only [Ops.hyperUpdate_apply, mul_sub, Finset.sum_sub_distrib]
        ring
      have hold : ∀ l ∈ Finset.range L, (∑ j, (if l = L then (if j = k then (1 : ℝ) else 0)
          else ∑ i, K l j i * M L i k) * (c l j * b l r)) = ∑ i, M L i k * ∑ j, K l j i * (c l j * b l r) := by
        intro l hl
        simp only [(Finset.mem_range.mp hl).ne, ite_false]
        simp_rw [Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      rw [hstep, Finset.sum_range_succ, Finset.sum_congr rfl hold]
      simp only [ite_true, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ]
      simp_rw [hK c b X Y hY hX hYs]
      have hcomm : ∑ l ∈ Finset.range L, ∑ i, M L i k * ∑ j, K l j i * (c l j * b l r)
          = ∑ i, M L i k * ∑ l ∈ Finset.range L, ∑ j, K l j i * (c l j * b l r) := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
      rw [hcomm, mul_add, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring

/-! ### Second moments -/

variable {Ω : Type*} [MeasureSpace Ω]

/-- E[(Σ_l f_l)²] = Σ_l E[f_l²] for square-integrable terms with vanishing cross moments. -/
lemma integral_sq_sum_of_orthogonal (L : ℕ) (f : ℕ → Ω → ℝ) (hf : ∀ l, MemLp (f l) 2)
    (horth : ∀ l l', l ≠ l' → ∫ ω, f l ω * f l' ω = 0) :
    ∫ ω, (∑ l ∈ Finset.range L, f l ω) ^ 2 = ∑ l ∈ Finset.range L, ∫ ω, f l ω ^ 2 := by
  induction L with
  | zero => simp
  | succ L ih =>
    have hS : MemLp (fun ω => ∑ l ∈ Finset.range L, f l ω) 2 := memLp_finsetSum _ fun l _ => hf l
    have hcross : ∫ ω, (∑ l ∈ Finset.range L, f l ω) * f L ω = 0 := by
      have hi : ∀ l, Integrable (fun ω => f l ω * f L ω) := fun l => (hf l).integrable_mul (hf L)
      simp_rw [Finset.sum_mul]
      rw [integral_finsetSum _ fun l _ => hi l]
      exact Finset.sum_eq_zero fun l hl => horth l L (Finset.mem_range.mp hl).ne
    have e : ∀ ω, (∑ l ∈ Finset.range (L + 1), f l ω) ^ 2
        = (∑ l ∈ Finset.range L, f l ω) ^ 2 + 2 * ((∑ l ∈ Finset.range L, f l ω) * f L ω) + f L ω ^ 2 := fun ω => by
      rw [Finset.sum_range_succ]
      ring
    have hA : Integrable (fun ω => (∑ l ∈ Finset.range L, f l ω) ^ 2) := hS.integrable_sq
    have hB : Integrable (fun ω => 2 * ((∑ l ∈ Finset.range L, f l ω) * f L ω)) :=
      (hS.integrable_mul (hf L)).const_mul 2
    have hAB : Integrable (fun ω => (∑ l ∈ Finset.range L, f l ω) ^ 2
        + 2 * ((∑ l ∈ Finset.range L, f l ω) * f L ω)) := hA.add hB
    have hC : Integrable (fun ω => f L ω ^ 2) := (hf L).integrable_sq
    simp_rw [e]
    rw [integral_add hAB hC, integral_add hA hB, integral_const_mul, hcross, ih, Finset.sum_range_succ]
    ring

/-- The writes' part's second moment is the sum over the blocks of each write's through its kernel, for kernel
    combinations of writes W_l with vanishing cross moments across blocks within a feature. -/
lemma hyper_stack_second_moment {n d : ℕ} (L : ℕ) (s : ℝ) (K : ℕ → Fin n → Fin n → ℝ)
    (W : ℕ → Ω → Fin n → Fin d → ℝ) (hW : ∀ l k r, MemLp (fun ω => W l ω k r) 2)
    (horth : ∀ l l', l ≠ l' → ∀ j k r, ∫ ω, W l ω j r * W l' ω k r = 0) :
    ∫ ω, ∑ k, ∑ r, (s * ∑ l ∈ Finset.range L, ∑ j, K l j k * W l ω j r) ^ 2
      = s ^ 2 * ∑ l ∈ Finset.range L, ∫ ω, ∑ k, ∑ r, (∑ j, K l j k * W l ω j r) ^ 2 := by
  have hV : ∀ l k r, MemLp (fun ω => ∑ j, K l j k * W l ω j r) 2 := fun l k r =>
    memLp_finsetSum _ fun j _ => (hW l j r).const_mul _
  have hVorth : ∀ k r l l', l ≠ l' →
      ∫ ω, (∑ j, K l j k * W l ω j r) * (∑ j, K l' j k * W l' ω j r) = 0 := fun k r l l' hl => by
    have hi : ∀ j j', Integrable (fun ω => K l j k * W l ω j r * (K l' j' k * W l' ω j' r)) := fun j j' =>
      ((hW l j r).const_mul _).integrable_mul ((hW l' j' r).const_mul _)
    simp_rw [Finset.sum_mul_sum]
    rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun j' _ => hi j j']
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [integral_finsetSum _ fun j' _ => hi j j']
    refine Finset.sum_eq_zero fun j' _ => ?_
    have e : (fun ω => K l j k * W l ω j r * (K l' j' k * W l' ω j' r))
        = fun ω => K l j k * K l' j' k * (W l ω j r * W l' ω j' r) := funext fun ω => by ring
    rw [e, integral_const_mul, horth l l' hl j j' r, mul_zero]
  have hint : ∀ l k r, Integrable (fun ω => (∑ j, K l j k * W l ω j r) ^ 2) := fun l k r => (hV l k r).integrable_sq
  have hsum : ∀ k r, Integrable (fun ω => (s * ∑ l ∈ Finset.range L, ∑ j, K l j k * W l ω j r) ^ 2) := fun k r =>
    ((memLp_finsetSum _ fun l _ => hV l k r).const_mul s).integrable_sq
  have hkr : ∀ k r, ∫ ω, (s * ∑ l ∈ Finset.range L, ∑ j, K l j k * W l ω j r) ^ 2
      = s ^ 2 * ∑ l ∈ Finset.range L, ∫ ω, (∑ j, K l j k * W l ω j r) ^ 2 := fun k r => by
    simp_rw [mul_pow]
    rw [integral_const_mul,
      integral_sq_sum_of_orthogonal L (fun l ω => ∑ j, K l j k * W l ω j r) (fun l => hV l k r) (hVorth k r)]
  have hl : ∀ l, ∫ ω, ∑ k, ∑ r, (∑ j, K l j k * W l ω j r) ^ 2 = ∑ k, ∑ r, ∫ ω, (∑ j, K l j k * W l ω j r) ^ 2 :=
    fun l => by
      rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun r _ => hint l k r]
      exact Finset.sum_congr rfl fun k _ => integral_finsetSum _ fun r _ => hint l k r
  rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun r _ => hsum k r,
    Finset.sum_congr rfl fun k _ => integral_finsetSum _ fun r _ => hsum k r]
  simp_rw [hkr, hl, ← Finset.mul_sum]
  congr 1
  exact (Finset.sum_congr rfl fun k _ => Finset.sum_comm).trans Finset.sum_comm

/-- The envelope's moment as a sum of square-integrable terms: u² Σ_r b_r² = Σ_r (u b_r)². -/
lemma envelope_integrable {d : ℕ} (u : Ω → ℝ) (b : Ω → Fin d → ℝ) (hub : ∀ r, MemLp (fun ω => u ω * b ω r) 2) :
    Integrable (fun ω => u ω ^ 2 * ∑ r, b ω r ^ 2) := by
  have h : Integrable (fun ω => ∑ r, (u ω * b ω r) ^ 2) := integrable_finsetSum _ fun r _ => (hub r).integrable_sq
  have e : (fun ω => u ω ^ 2 * ∑ r, b ω r ^ 2) = fun ω => ∑ r, (u ω * b ω r) ^ 2 := funext fun ω => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun r _ => (mul_pow _ _ _).symm
  rw [e]
  exact h

/-- One block's write through its kernel, upper: at most n times the moment of the write's envelope times the
    branch, E[u² ||b||²], for |c_j| ≤ u sample by sample. -/
lemma hyper_block_moment_le {n d : ℕ} (K : Fin n → Fin n → ℝ) (c : Ω → Fin n → ℝ) (b : Ω → Fin d → ℝ)
    (u : Ω → ℝ) (shi : ℝ) (h0 : ∀ j k, 0 ≤ K j k) (hcol : ∀ k, ∑ j, K j k ≤ 1)
    (hW : ∀ k r, MemLp (fun ω => c ω k * b ω r) 2) (hub : ∀ r, MemLp (fun ω => u ω * b ω r) 2)
    (hc : ∀ ω k, |c ω k| ≤ u ω) (hshi : ∫ ω, u ω ^ 2 * ∑ r, b ω r ^ 2 ≤ shi ^ 2) :
    ∫ ω, ∑ k, ∑ r, (∑ j, K j k * (c ω j * b ω r)) ^ 2 ≤ (n : ℝ) * shi ^ 2 := by
  have hint : Integrable (fun ω => ∑ k, ∑ r, (∑ j, K j k * (c ω j * b ω r)) ^ 2) :=
    integrable_finsetSum _ fun k _ => integrable_finsetSum _ fun r _ =>
      (memLp_finsetSum _ fun j _ => (hW j r).const_mul (K j k)).integrable_sq
  have hrhs : Integrable (fun ω => (n : ℝ) * (u ω ^ 2 * ∑ r, b ω r ^ 2)) := (envelope_integrable u b hub).const_mul _
  calc ∫ ω, ∑ k, ∑ r, (∑ j, K j k * (c ω j * b ω r)) ^ 2
      ≤ ∫ ω, (n : ℝ) * (u ω ^ 2 * ∑ r, b ω r ^ 2) := integral_mono hint hrhs fun ω => by
        beta_reduce
        rw [Finset.sum_comm]
        calc ∑ r, ∑ k, (∑ j, K j k * (c ω j * b ω r)) ^ 2 ≤ ∑ r, (n : ℝ) * (u ω ^ 2 * b ω r ^ 2) :=
              Finset.sum_le_sum fun r _ => kernel_write_sq_le K (c ω) (b ω r) (u ω) h0 hcol (hc ω)
          _ = (n : ℝ) * (u ω ^ 2 * ∑ r, b ω r ^ 2) := by simp_rw [← Finset.mul_sum]
    _ = (n : ℝ) * ∫ ω, u ω ^ 2 * ∑ r, b ω r ^ 2 := integral_const_mul _ _
    _ ≤ (n : ℝ) * shi ^ 2 := mul_le_mul_of_nonneg_left hshi (Nat.cast_nonneg n)

/-- One block's write through its kernel, lower: at least n times the moment of the write's floor times the
    branch, E[m² ||b||²], for column mass exactly one and c_j ≥ m ≥ 0 sample by sample. -/
lemma hyper_block_moment_ge {n d : ℕ} (K : Fin n → Fin n → ℝ) (c : Ω → Fin n → ℝ) (b : Ω → Fin d → ℝ)
    (m : Ω → ℝ) (slo : ℝ) (h0 : ∀ j k, 0 ≤ K j k) (hcol : ∀ k, ∑ j, K j k = 1)
    (hW : ∀ k r, MemLp (fun ω => c ω k * b ω r) 2) (hmb : ∀ r, MemLp (fun ω => m ω * b ω r) 2)
    (hm : ∀ ω, 0 ≤ m ω) (hc : ∀ ω k, m ω ≤ c ω k) (hslo : slo ^ 2 ≤ ∫ ω, m ω ^ 2 * ∑ r, b ω r ^ 2) :
    (n : ℝ) * slo ^ 2 ≤ ∫ ω, ∑ k, ∑ r, (∑ j, K j k * (c ω j * b ω r)) ^ 2 := by
  have hint : Integrable (fun ω => ∑ k, ∑ r, (∑ j, K j k * (c ω j * b ω r)) ^ 2) :=
    integrable_finsetSum _ fun k _ => integrable_finsetSum _ fun r _ =>
      (memLp_finsetSum _ fun j _ => (hW j r).const_mul (K j k)).integrable_sq
  have hlhs : Integrable (fun ω => (n : ℝ) * (m ω ^ 2 * ∑ r, b ω r ^ 2)) := (envelope_integrable m b hmb).const_mul _
  calc (n : ℝ) * slo ^ 2 ≤ (n : ℝ) * ∫ ω, m ω ^ 2 * ∑ r, b ω r ^ 2 :=
        mul_le_mul_of_nonneg_left hslo (Nat.cast_nonneg n)
    _ = ∫ ω, (n : ℝ) * (m ω ^ 2 * ∑ r, b ω r ^ 2) := (integral_const_mul _ _).symm
    _ ≤ ∫ ω, ∑ k, ∑ r, (∑ j, K j k * (c ω j * b ω r)) ^ 2 := integral_mono hlhs hint fun ω => by
        beta_reduce
        rw [Finset.sum_comm]
        calc (n : ℝ) * (m ω ^ 2 * ∑ r, b ω r ^ 2) = ∑ r, (n : ℝ) * (m ω ^ 2 * b ω r ^ 2) := by
              simp_rw [← Finset.mul_sum]
          _ ≤ ∑ r, ∑ k, (∑ j, K j k * (c ω j * b ω r)) ^ 2 :=
              Finset.sum_le_sum fun r _ => kernel_write_sq_ge K (c ω) (b ω r) (m ω) h0 hcol (hm ω) (hc ω)

/-- The executed stack's writes' part under fixed mixings and writes orthogonal across blocks: its second moment is
    s² times the sum over the blocks of each write's through a fixed kernel of the mixings. -/
lemma hyper_stack_moment_eq {n d : ℕ} (L : ℕ) (s : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Ω → Fin n → ℝ)
    (b : ℕ → Ω → Fin d → ℝ) (X Y : ℕ → Ω → Fin n → Fin d → ℝ) (h0 : ∀ l j k, 0 ≤ M l j k)
    (hcol : ∀ l k, ∑ j, M l j k ≤ 1) (hY : Y 0 = X 0)
    (hX : ∀ l ω, X (l + 1) ω = Ops.hyperUpdate s (X l ω) (M l) (c l ω) (b l ω))
    (hYs : ∀ l ω, Y (l + 1) ω = Ops.hyperUpdate 0 (Y l ω) (M l) (c l ω) (b l ω))
    (hW : ∀ l k r, MemLp (fun ω => c l ω k * b l ω r) 2)
    (horth : ∀ l l', l ≠ l' → ∀ j k r, ∫ ω, (c l ω j * b l ω r) * (c l' ω k * b l' ω r) = 0) :
    ∃ K : ℕ → Fin n → Fin n → ℝ, (∀ l j k, 0 ≤ K l j k) ∧ (∀ l k, ∑ j, K l j k ≤ 1) ∧
      ((∀ l k, ∑ j, M l j k = 1) → ∀ l k, ∑ j, K l j k = 1) ∧
      ∫ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2
        = s ^ 2 * ∑ l ∈ Finset.range L, ∫ ω, ∑ k, ∑ r, (∑ j, K l j k * (c l ω j * b l ω r)) ^ 2 := by
  obtain ⟨K, hK0, hKcol, hKone, hK⟩ := hyper_stack_unroll (d := d) s M h0 hcol L
  refine ⟨K, hK0, hKcol, hKone, ?_⟩
  have e : ∀ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2
      = ∑ k, ∑ r, (s * ∑ l ∈ Finset.range L, ∑ j, K l j k * (c l ω j * b l ω r)) ^ 2 := fun ω => by
    simp_rw [hK (fun l => c l ω) (fun l => b l ω) (fun l => X l ω) (fun l => Y l ω) (congrFun hY ω)
      (fun l => hX l ω) (fun l => hYs l ω)]
  simp_rw [e]
  exact hyper_stack_second_moment L s K (fun l ω j r => c l ω j * b l ω r) hW horth

end StreamMix

end TensorEngine
