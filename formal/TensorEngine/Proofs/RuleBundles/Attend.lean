/- Attention with random weights, from the claims (round 4): the deterministic and second-moment lemmas behind
   `AttendClaims` (Proofs/RuleCheck/ConcreteAttn.lean) for a REAL attention row Z_j = Σ_k P_k V_kj with P a random
   probability row and V random values.

   * `attend_ms_le`: for ANY row a and values b (no hypothesis), ms_j(Σ_k a_k b_kj) ≤ T² ms(a) avgMs(b) (Cauchy–Schwarz,
     claims.ATTEND_MEAN_PLUS_NOISE's coherent end): the worst case, which survives training.
   * `ProdBound`: E[X Y] ≤ K E X E Y with the product integrable; K = 1 for independent X, Y, and K = the bound's
     constant when Y ≤ K E Y pointwise (a concentrated mean square).
   * `attend_second_moment`: claims.ATTEND_MEAN_PLUS_NOISE with RANDOM probability weights independent of the values
     (the claim fixes the weights): E z² ≤ ρ⁺ + σ² E Σ_k P_k² when the values have second moment σ² and pairwise
     second-moment cross products at most ρ (mean plus uncorrelated noise: ρ = m²). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.LinkBundles

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

/-- The average over the T keys of the per-key mean squares (over the d features) of the value rows. -/
noncomputable def avgMs {T d : ℕ} (v : Fin T → Fin d → ℝ) : ℝ := (∑ k, Ops.meanSquare d (v k)) / T

theorem avgMs_nonneg {T d : ℕ} (v : Fin T → Fin d → ℝ) : 0 ≤ avgMs v :=
  div_nonneg (Finset.sum_nonneg fun k _ => Ops.meanSquare_nonneg _ _) (Nat.cast_nonneg _)

/-- **Attention's coherent bound (any weights, any values)**: ms_j(Σ_k a_k b_kj) ≤ T² ms(a) · avgMs(b): Cauchy–Schwarz
    over the keys for every feature, summed over the features. The aligned gain of `Ops.attend` (the engine's
    `aligned_gain` over the keys, T²). -/
theorem attend_ms_le {T d : ℕ} (hT : 0 < T) (hd : 0 < d) (a : Fin T → ℝ) (b : Fin T → Fin d → ℝ) :
    Ops.meanSquare d (fun j => Ops.attend a fun k => b k j) ≤ (T : ℝ) ^ 2 * Ops.meanSquare T a * avgMs b := by
  have hT' : (0 : ℝ) < T := by exact_mod_cast hT
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  unfold avgMs
  simp only [Ops.meanSquare_eq, Ops.attend, Ops.sumFin_eq_sum]
  set S : ℝ := ∑ k, a k ^ 2 with hS
  have h1 : ∀ j, (∑ k, a k * b k j) ^ 2 ≤ S * ∑ k, b k j ^ 2 := fun j =>
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have h2 : ∑ j, (∑ k, a k * b k j) ^ 2 ≤ S * ∑ k, ∑ j, b k j ^ 2 := by
    calc ∑ j, (∑ k, a k * b k j) ^ 2 ≤ ∑ j, S * ∑ k, b k j ^ 2 := Finset.sum_le_sum fun j _ => h1 j
      _ = S * ∑ k, ∑ j, b k j ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
  have hrhs : (T : ℝ) ^ 2 * (S / T) * ((∑ k, (∑ j, b k j ^ 2) / d) / T) = S * (∑ k, ∑ j, b k j ^ 2) / d := by
    rw [← Finset.sum_div]
    field_simp
  rw [hrhs]
  exact div_le_div_of_nonneg_right h2 hd'.le

/-! ### a product of two random mean squares -/

/-- `E[X Y] ≤ K E X E Y`, the product integrable (the GIA-type hypothesis on a pair of mean squares). -/
def ProdBound {α : Type*} [MeasureSpace α] (X Y : α → ℝ) (K : ℝ) : Prop :=
  Integrable (fun ω => X ω * Y ω) ∧ ∫ ω, X ω * Y ω ≤ K * ((∫ ω, X ω) * ∫ ω, Y ω)

/-- Independent integrable X, Y: K = 1. -/
theorem prodBound_of_indep {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] {X Y : α → ℝ}
    (hX : Integrable X) (hY : Integrable Y) (h : IndepFun X Y) : ProdBound X Y 1 := by
  refine ⟨h.integrable_mul hX hY, ?_⟩
  rw [h.integral_fun_mul_eq_mul_integral hX.aestronglyMeasurable hY.aestronglyMeasurable, one_mul]

/-- Y concentrated: Y ≤ K E Y for every draw (X ≥ 0 integrable, Y ≥ 0 measurable): K. -/
theorem prodBound_of_le {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] {X Y : α → ℝ}
    (hX : Integrable X) (hX0 : ∀ ω, 0 ≤ X ω) (hY : AEStronglyMeasurable Y volume) (hY0 : ∀ ω, 0 ≤ Y ω) (K : ℝ)
    (hbd : ∀ ω, Y ω ≤ K * ∫ ω, Y ω) : ProdBound X Y K := by
  have hmul : Integrable (fun ω => X ω * Y ω) := by
    refine Integrable.mono' (hX.mul_const (K * ∫ ω, Y ω)) (hX.aestronglyMeasurable.mul hY) (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hX0 ω) (hY0 ω))]
    exact mul_le_mul_of_nonneg_left (hbd ω) (hX0 ω) |>.trans_eq (by ring)
  refine ⟨hmul, ?_⟩
  calc ∫ ω, X ω * Y ω ≤ ∫ ω, X ω * (K * ∫ ω, Y ω) :=
        integral_mono hmul (hX.mul_const _) fun ω => mul_le_mul_of_nonneg_left (hbd ω) (hX0 ω)
    _ = K * ((∫ ω, X ω) * ∫ ω, Y ω) := by rw [integral_mul_const]; ring

/-- X concentrated from above by B pointwise and E X ≥ b > 0 (B / b = K): for every nonnegative integrable Y,
    E[X Y] ≤ B E Y ≤ (B / b) E X E Y. -/
theorem prodBound_of_le_const {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] {X Y : α → ℝ}
    (hX : AEStronglyMeasurable X volume) (hX0 : ∀ ω, 0 ≤ X ω) (hY : Integrable Y) (hY0 : ∀ ω, 0 ≤ Y ω) (B b : ℝ)
    (hb : 0 < b) (hXB : ∀ ω, X ω ≤ B) (hXb : b ≤ ∫ ω, X ω) : ProdBound X Y (B / b) := by
  have hmul : Integrable (fun ω => X ω * Y ω) := by
    refine Integrable.mono' (hY.const_mul B) (hX.mul hY.aestronglyMeasurable) (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hX0 ω) (hY0 ω))]
    exact mul_le_mul_of_nonneg_right (hXB ω) (hY0 ω)
  refine ⟨hmul, ?_⟩
  have h1 : ∫ ω, X ω * Y ω ≤ B * ∫ ω, Y ω := by
    rw [← integral_const_mul]
    exact integral_mono hmul (hY.const_mul B) fun ω => mul_le_mul_of_nonneg_right (hXB ω) (hY0 ω)
  have hEY : 0 ≤ ∫ ω, Y ω := integral_nonneg hY0
  have hB : 0 ≤ B := by
    have h := integral_mono_of_nonneg (ae_of_all _ hX0) (integrable_const (μ := (volume : Measure α)) B) (ae_of_all _ hXB)
    simp only [integral_const, probReal_univ, one_smul] at h
    linarith
  calc ∫ ω, X ω * Y ω ≤ B * ∫ ω, Y ω := h1
    _ = B / b * (b * ∫ ω, Y ω) := by field_simp
    _ ≤ B / b * ((∫ ω, X ω) * ∫ ω, Y ω) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hXb hEY) (div_nonneg hB hb.le)

/-! ### a probability row -/

/-- Σ_k P_k² ≥ 1 / T for a probability row on T entries (Cauchy–Schwarz): ms(P) ≥ 1 / T². -/
theorem sum_sq_ge {T : ℕ} (P : Fin T → ℝ) (h1 : ∑ k, P k = 1) : 1 ≤ (T : ℝ) * ∑ k, P k ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin T => (1 : ℝ)) P
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
  rw [h1] at h
  linarith

/-- A probability row has every entry in [0, 1]. -/
theorem prob_le_one {T : ℕ} (P : Fin T → ℝ) (h0 : ∀ k, 0 ≤ P k) (h1 : ∑ k, P k = 1) (k : Fin T) : P k ≤ 1 := by
  rw [← h1]
  exact Finset.single_le_sum (f := P) (fun j _ => h0 j) (Finset.mem_univ k)

theorem ms_prob_ge {T : ℕ} (hT : 0 < T) (P : Fin T → ℝ) (h1 : ∑ k, P k = 1) :
    1 / (T : ℝ) ^ 2 ≤ Ops.meanSquare T P := by
  have hT' : (0 : ℝ) < T := by exact_mod_cast hT
  rw [Ops.meanSquare_eq, div_le_div_iff₀ (by positivity) hT']
  have := sum_sq_ge P h1
  nlinarith

/-! ### the second moment of attention with random weights -/

section SecondMoment

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- Each term P_k V_k and the sum are in L² (P a probability row, V_k ∈ L²). -/
theorem memLp_attend {T : ℕ} (P v : Fin T → Ω → ℝ) (hP0 : ∀ k ω, 0 ≤ P k ω) (hP1 : ∀ ω, ∑ k, P k ω = 1)
    (hPm : ∀ k, AEStronglyMeasurable (P k) volume) (hv : ∀ k, MemLp (v k) 2) :
    MemLp (fun ω => ∑ k, P k ω * v k ω) 2 := by
  have hm : AEStronglyMeasurable (fun ω => ∑ k, P k ω * v k ω) volume :=
    Finset.aestronglyMeasurable_fun_sum _ fun k _ => (hPm k).mul (hv k).aestronglyMeasurable
  refine MemLp.of_le (g := fun ω => ∑ k, |v k ω|) (memLp_finsetSum _ fun k _ => (hv k).abs) hm (ae_of_all _ fun ω => ?_)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (a := ∑ k, |v k ω|) (Finset.sum_nonneg fun k _ => abs_nonneg _)]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
  rw [abs_mul, abs_of_nonneg (hP0 k ω)]
  exact mul_le_of_le_one_left (abs_nonneg _) (prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k)

/-- The pair products of a probability row are integrable (bounded, measurable). -/
theorem integrable_pair {T : ℕ} (P : Fin T → Ω → ℝ) (hP0 : ∀ k ω, 0 ≤ P k ω) (hP1 : ∀ ω, ∑ k, P k ω = 1)
    (hPm : ∀ k, AEStronglyMeasurable (P k) volume) (k k' : Fin T) : Integrable (fun ω => P k ω * P k' ω) := by
  refine Integrable.of_bound ((hPm k).mul (hPm k')) 1 (ae_of_all _ fun ω => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hP0 k ω) (hP0 k' ω))]
  have h1 := prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k
  have h2 := prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k'
  nlinarith [hP0 k ω, hP0 k' ω]

/-- **claims.ATTEND_MEAN_PLUS_NOISE with random probability weights.** Z = Σ_k P_k V_k, P a random probability row
    independent of the values V (as families), V_k ∈ L² with second moment σ² for every key and pairwise
    cross products E[V_k V_k'] ≤ ρ (k ≠ k'; mean plus uncorrelated noise V_k = m + ξ_k is ρ = m²): the claim's
    E z² = (Σ p)² m² + (Σ p²) s² for fixed p becomes the bound E z² ≤ ρ⁺ + σ² E Σ_k P_k² (ρ⁺ = max ρ 0). -/
theorem attend_second_moment {T : ℕ} (P v : Fin T → Ω → ℝ) (σ2 ρ : ℝ)
    (hP0 : ∀ k ω, 0 ≤ P k ω) (hP1 : ∀ ω, ∑ k, P k ω = 1) (hPm : ∀ k, AEStronglyMeasurable (P k) volume)
    (hv : ∀ k, MemLp (v k) 2) (hind : IndepFun (fun ω k => P k ω) (fun ω k => v k ω))
    (hdiag : ∀ k, ∫ ω, (v k ω) ^ 2 = σ2) (hoff : ∀ k k', k ≠ k' → ∫ ω, v k ω * v k' ω ≤ ρ) :
    ∫ ω, (∑ k, P k ω * v k ω) ^ 2 ≤ max ρ 0 + σ2 * ∫ ω, ∑ k, P k ω ^ 2 := by
  have hPP := integrable_pair P hP0 hP1 hPm
  have hvv : ∀ k k', Integrable (fun ω => v k ω * v k' ω) := fun k k' => (hv k).integrable_mul (hv k')
  have hterm : ∀ k k', Integrable (fun ω => (P k ω * P k' ω) * (v k ω * v k' ω)) := fun k k' =>
    (hvv k k').bdd_mul ((hPm k).mul (hPm k')) (c := 1) (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hP0 k ω) (hP0 k' ω))]
      have h1 := prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k
      have h2 := prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k'
      nlinarith [hP0 k ω, hP0 k' ω])
  have hfac : ∀ k k', ∫ ω, (P k ω * P k' ω) * (v k ω * v k' ω) = (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω := by
    intro k k'
    have hi := hind.comp (φ := fun y : Fin T → ℝ => y k * y k') (ψ := fun y : Fin T → ℝ => y k * y k')
      (by fun_prop) (by fun_prop)
    exact hi.integral_fun_mul_eq_mul_integral ((hPm k).mul (hPm k')) (hvv k k').aestronglyMeasurable
  have hsq : ∀ ω, (∑ k, P k ω * v k ω) ^ 2 = ∑ k, ∑ k', (P k ω * P k' ω) * (v k ω * v k' ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun k' _ => by ring
  simp_rw [hsq]
  rw [integral_finset_sum _ fun k _ => integrable_finset_sum _ fun k' _ => hterm k k']
  simp_rw [integral_finset_sum _ fun k' _ => hterm _ k']
  simp_rw [hfac]
  set R : ℝ := max ρ 0 with hR
  have hR0 : 0 ≤ R := le_max_right _ _
  have hE0 : ∀ k k', 0 ≤ ∫ ω, P k ω * P k' ω := fun k k' =>
    integral_nonneg fun ω => mul_nonneg (hP0 k ω) (hP0 k' ω)
  have hcov : ∀ k k', ∫ ω, v k ω * v k' ω ≤ R + if k = k' then σ2 else 0 := by
    intro k k'
    by_cases h : k = k'
    · subst h
      simp only [if_true]
      have : ∫ ω, v k ω * v k ω = σ2 := by simpa [sq] using hdiag k
      linarith
    · simp only [h, if_false, add_zero]
      exact (hoff k k' h).trans (le_max_left _ _)
  calc ∑ k, ∑ k', (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω
      ≤ ∑ k, ∑ k', (∫ ω, P k ω * P k' ω) * (R + if k = k' then σ2 else 0) :=
        Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun k' _ => mul_le_mul_of_nonneg_left (hcov k k') (hE0 k k')
    _ = R * (∑ k, ∑ k', ∫ ω, P k ω * P k' ω) + σ2 * ∑ k, ∫ ω, P k ω * P k ω := by
        simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true,
          Finset.mul_sum]
        congr 1
        · exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun k' _ => by ring
        · exact Finset.sum_congr rfl fun k _ => by ring
    _ = max ρ 0 + σ2 * ∫ ω, ∑ k, P k ω ^ 2 := by
        have h1 : ∑ k, ∑ k', ∫ ω, P k ω * P k' ω = 1 := by
          have := integral_finset_sum (μ := (volume : Measure Ω)) Finset.univ fun k _ =>
            integrable_finset_sum Finset.univ fun k' _ => hPP k k'
          simp_rw [integral_finset_sum _ fun k' _ => hPP _ k'] at this
          rw [← this]
          have e : ∀ ω, ∑ k, ∑ k', P k ω * P k' ω = 1 := fun ω => by
            rw [← Finset.sum_mul_sum, hP1 ω]; norm_num
          simp [e]
        have h2 : ∑ k, ∫ ω, P k ω * P k ω = ∫ ω, ∑ k, P k ω ^ 2 := by
          simp_rw [sq]
          exact (integral_finset_sum _ fun k _ => hPP k k).symm
        rw [h1, h2, mul_one]


end SecondMoment

end TensorEngine.Rules.Bundles
