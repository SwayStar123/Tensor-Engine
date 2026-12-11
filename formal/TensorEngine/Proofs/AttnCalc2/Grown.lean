/- A zero-initialised weight grown by T rank-one steps dW_s = u_s v_sᵀ (batch-1 sign steps: u = sign a, v = sign x;
   batch-1 flat / Muon steps: u = a/|a|, v = x/|x| up to Newton–Schulz's constant), acting on an input x through the
   executed linear map:

   * exact: (W x)_i = Σ_s c_s u_{s,i} with c_s = k ⟨v_s, x⟩ (per-step actions), and
     ‖W x‖² = Σ_s Σ_t c_s c_t ⟨u_s, u_t⟩;
   * ‖W x‖² ≤ (Σ_s |c_s| ‖u_s‖)² (at most the sum of the per-step actions: "T times one step");
   * aligned history (u_s = u): ‖W x‖² = (Σ_s c_s)² ‖u‖², attaining the bound when the c_s have one sign;
   * incoherent history (⟨u_s, u_t⟩ = 0 for s ≠ t): ‖W x‖² = Σ_s c_s² ‖u_s‖² ("√T times one step");
   * random history u_{s,i} = μ_i + ξ_{s,i} (ξ pairwise uncorrelated over the steps): E[(W x)_i²] =
     (Σ_s c_s)² μ_i² + (Σ_s c_s²) σ² (between √T and T);
   * same input direction (v_s = v): W = A vᵀ with A = Σ_s u_s, one update of the same structure;
   * a sign step of a rank-one gradient is rank one: sign(a_i b_j) = sign a_i sign b_j, and ⟨sign x, x⟩ = ‖x‖₁. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.SumsBasic
import TensorEngine.Proofs.Gram

open Finset MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnCalc2

open Ops

/-- (W x)_i = Σ_s c_s u_{s,i}, c_s = k ⟨v_s, x⟩. -/
theorem grown_apply {m n T : ℕ} (k : ℝ) (u : Fin T → Fin m → ℝ) (v : Fin T → Fin n → ℝ) (x : Fin n → ℝ)
    (i : Fin m) :
    Ops.linear k (fun i' j => ∑ s, u s i' * v s j) x i = ∑ s, (k * ∑ j, v s j * x j) * u s i := by
  simp only [linear_apply, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring

/-- ‖Σ_s c_s u_s‖² = Σ_s Σ_t c_s c_t ⟨u_s, u_t⟩. -/
lemma sq_norm_combo {m T : ℕ} (c : Fin T → ℝ) (u : Fin T → Fin m → ℝ) :
    ∑ i, (∑ s, c s * u s i) ^ 2 = ∑ s, ∑ t, c s * c t * ∑ i, u s i * u t i := by
  calc ∑ i, (∑ s, c s * u s i) ^ 2 = ∑ i, ∑ s, ∑ t, c s * c t * (u s i * u t i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => by ring
    _ = ∑ s, ∑ i, ∑ t, c s * c t * (u s i * u t i) := Finset.sum_comm
    _ = ∑ s, ∑ t, ∑ i, c s * c t * (u s i * u t i) := Finset.sum_congr rfl fun s _ => Finset.sum_comm
    _ = ∑ s, ∑ t, c s * c t * ∑ i, u s i * u t i := by simp only [Finset.mul_sum]

/-- ⟨f, g⟩ ≤ ‖f‖ ‖g‖. -/
lemma inner_le_norms {m : ℕ} (f g : Fin m → ℝ) :
    ∑ i, f i * g i ≤ Real.sqrt (∑ i, f i ^ 2) * Real.sqrt (∑ i, g i ^ 2) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ f g
  rw [← Real.sqrt_mul (Finset.sum_nonneg fun i _ => sq_nonneg _)]
  exact (le_abs_self _).trans (Real.abs_le_sqrt h)

/-- The triangle bound: ‖Σ_s c_s u_s‖² ≤ (Σ_s |c_s| ‖u_s‖)². -/
theorem combo_le {m T : ℕ} (c : Fin T → ℝ) (u : Fin T → Fin m → ℝ) :
    ∑ i, (∑ s, c s * u s i) ^ 2 ≤ (∑ s, |c s| * Real.sqrt (∑ i, u s i ^ 2)) ^ 2 := by
  rw [sq_norm_combo, sq, Finset.sum_mul_sum]
  refine Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun t _ => ?_
  have h1 : c s * c t * ∑ i, u s i * u t i ≤ |c s * c t| * |∑ i, u s i * u t i| :=
    (le_abs_self _).trans (abs_mul _ _).le
  have h2 : |∑ i, u s i * u t i| ≤ Real.sqrt (∑ i, u s i ^ 2) * Real.sqrt (∑ i, u t i ^ 2) := by
    rw [abs_le]
    constructor
    · have := inner_le_norms (fun i => -u s i) (u t)
      simp only [neg_mul, Finset.sum_neg_distrib, neg_sq] at this
      linarith
    · exact inner_le_norms (u s) (u t)
  calc c s * c t * ∑ i, u s i * u t i ≤ |c s * c t| * |∑ i, u s i * u t i| := h1
    _ ≤ |c s * c t| * (Real.sqrt (∑ i, u s i ^ 2) * Real.sqrt (∑ i, u t i ^ 2)) :=
        mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
    _ = |c s| * Real.sqrt (∑ i, u s i ^ 2) * (|c t| * Real.sqrt (∑ i, u t i ^ 2)) := by
        rw [abs_mul]; ring

/-- Incoherent history: ⟨u_s, u_t⟩ = 0 for s ≠ t gives ‖Σ_s c_s u_s‖² = Σ_s c_s² ‖u_s‖². -/
theorem combo_incoherent {m T : ℕ} (c : Fin T → ℝ) (u : Fin T → Fin m → ℝ)
    (horth : ∀ s t, s ≠ t → ∑ i, u s i * u t i = 0) :
    ∑ i, (∑ s, c s * u s i) ^ 2 = ∑ s, c s ^ 2 * ∑ i, u s i ^ 2 := by
  rw [sq_norm_combo]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_eq_single s (fun t _ hts => by rw [horth s t (Ne.symm hts), mul_zero])
    (fun h => absurd (Finset.mem_univ s) h)]
  simp only [sq]

/-- Aligned history: u_s = u₀ gives ‖Σ_s c_s u_s‖² = (Σ_s c_s)² ‖u₀‖². -/
theorem combo_aligned {m T : ℕ} (c : Fin T → ℝ) (u : Fin T → Fin m → ℝ) (u0 : Fin m → ℝ)
    (h : ∀ s, u s = u0) :
    ∑ i, (∑ s, c s * u s i) ^ 2 = (∑ s, c s) ^ 2 * ∑ i, u0 i ^ 2 := by
  simp only [h, ← Finset.sum_mul, mul_pow, Finset.mul_sum]

/-- Same input direction: Σ_s u_s vᵀ = (Σ_s u_s) vᵀ acts as one update. -/
theorem grown_same_direction {m n T : ℕ} (k : ℝ) (u : Fin T → Fin m → ℝ) (v x : Fin n → ℝ) (i : Fin m) :
    Ops.linear k (fun i' j => ∑ s, u s i' * v j) x i = k * ((∑ s, u s i) * ∑ j, v j * x j) := by
  simp only [linear_apply, ← Finset.sum_mul]
  rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- A sign step of a rank-one gradient is rank one, and ⟨sign x, x⟩ = ‖x‖₁. -/
theorem sign_rank_one (a b : ℝ) :
    ((SignType.sign (a * b) : SignType) : ℝ) = ((SignType.sign a : SignType) : ℝ) * ((SignType.sign b : SignType) : ℝ) := by
  rw [sign_mul, SignType.coe_mul]

theorem sign_inner_self {n : ℕ} (x : Fin n → ℝ) :
    ∑ j, ((SignType.sign (x j) : SignType) : ℝ) * x j = ∑ j, |x j| := by
  refine Finset.sum_congr rfl fun j _ => ?_
  rcases lt_trichotomy (x j) 0 with h | h | h
  · simp [sign_neg h, abs_of_neg h]
  · simp [h]
  · simp [sign_pos h, abs_of_pos h]

/-- Random history: u_{s,i} = μ + ξ_s with ξ pairwise uncorrelated over the steps (mean 0, second moment σ²) and
    fixed per-step actions c: E[(Σ_s c_s u_{s,i})²] = (Σ_s c_s)² μ² + (Σ_s c_s²) σ². -/
theorem combo_mean_plus_noise {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {T : ℕ} (c : Fin T → ℝ) (μ σ : ℝ) (ξ : Fin T → Ω → ℝ) (hL2 : ∀ s, MemLp (ξ s) 2)
    (horth : ∀ s t, s ≠ t → ∫ ω, ξ s ω * ξ t ω = 0) (hmean : ∀ s, ∫ ω, ξ s ω = 0)
    (hvar : ∀ s, ∫ ω, (ξ s ω) ^ 2 = σ ^ 2) :
    ∫ ω, (∑ s, c s * (μ + ξ s ω)) ^ 2 = (∑ s, c s) ^ 2 * μ ^ 2 + (∑ s, c s ^ 2) * σ ^ 2 := by
  have h := (Gram.mean_noise_moment c (fun _ => μ) ξ σ hL2 horth hmean hvar).1
  rw [← Finset.sum_mul, mul_pow] at h
  exact h

end TensorEngine.AttnCalc2
