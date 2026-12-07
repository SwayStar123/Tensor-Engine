/- Proof of the claim `weight_decay_equilibrium` (area Schedules, `tensor_engine/claims/schedules.py`): weight decay from
   the principle "equilibrium radius = the weight's own scale". (a) the exact norm recursion of coupled decay with
   orthogonal updates of constant norm and its limit, (b) the decay that puts the equilibrium at a given radius and its
   two-sided bound, (c) on a sphere coupled decay is a pure lr rescaling; (a)'s premises (`SchedWd.PartAPremises`)
   hold off the equilibrium (`weight_decay_equilibrium_nonvacuous`, part (a) only). Imported by
   `Proofs/Schedules.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Complex.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Schedules
import TensorEngine.Proofs.Common

open Filter Topology ComplexConjugate

namespace TensorEngine
namespace SchedWd

/-- One step of coupled decay with an orthogonal update: |a W - η u|² = a² |W|² + η² |u|². -/
lemma norm_step {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (a η : ℝ) (W u : E)
    (h : inner ℝ W u = 0) : ‖a • W - η • u‖ ^ 2 = a ^ 2 * ‖W‖ ^ 2 + η ^ 2 * ‖u‖ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right, h, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
  ring

/-- Part (a)'s premises, once: `part_a` and `weight_decay_equilibrium_nonvacuous` read them, and `identity` checks them
against the generated claim. -/
def PartAPremises {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (η wd U : ℝ) (W u : ℕ → E) : Prop :=
  (∀ t, W (t + 1) = (1 - η * wd) • W t - η • u t) ∧
  (∀ t, inner ℝ (W t) (u t) = 0) ∧
  (∀ t, ‖u t‖ = U) ∧
  0 < η * wd ∧ η * wd < 2

theorem part_a : ∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (η wd U : ℝ) (W u : ℕ → E),
    PartAPremises η wd U W u →
    (∀ t : ℕ, ‖W t‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2)
        = (1 - η * wd) ^ (2 * t) * (‖W 0‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2))) ∧
    Tendsto (fun t => ‖W t‖ ^ 2) atTop (𝓝 (η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2))) := by
  intro E _ _ η wd U W u ⟨hW, horth, hU, h0, h2⟩
  set q := 1 - η * wd with hq
  set c := η ^ 2 * U ^ 2 / (1 - q ^ 2) with hc
  have hq2 : q ^ 2 < 1 := by nlinarith
  have hden : 1 - q ^ 2 ≠ 0 := by linarith
  have hstep : ∀ t, ‖W (t + 1)‖ ^ 2 - c = q ^ 2 * (‖W t‖ ^ 2 - c) := by
    intro t
    rw [hW t, norm_step q η (W t) (u t) (horth t), hU t, hc]
    field_simp
    ring
  have hclosed : ∀ t : ℕ, ‖W t‖ ^ 2 - c = q ^ (2 * t) * (‖W 0‖ ^ 2 - c) := by
    intro t
    induction t with
    | zero => simp
    | succ k ih =>
      rw [hstep k, ih, Nat.mul_succ, pow_add]
      ring
  refine ⟨hclosed, ?_⟩
  have hpow : Tendsto (fun t : ℕ => (q ^ 2) ^ t) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg q) hq2
  have hlim : Tendsto (fun t : ℕ => c + (q ^ 2) ^ t * (‖W 0‖ ^ 2 - c)) atTop (𝓝 (c + 0 * (‖W 0‖ ^ 2 - c))) :=
    tendsto_const_nhds.add (hpow.mul_const _)
  rw [zero_mul, add_zero] at hlim
  refine hlim.congr fun t => ?_
  have := hclosed t
  rw [pow_mul] at this
  linarith

theorem part_b : ∀ (η U r0 wd : ℝ), 0 < η → 0 < U → 0 < r0 → η * U < r0 →
    wd = (1 - Real.sqrt (1 - (η * U / r0) ^ 2)) / η →
    η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2) = r0 ^ 2 ∧
    (η * U / r0) ^ 2 / 2 ≤ η * wd ∧ η * wd ≤ (η * U / r0) ^ 2 ∧ 0 < η * wd ∧ η * wd < 2 := by
  intro η U r0 wd hη hU hr hlt hwd
  set x := (η * U / r0) ^ 2 with hx
  have hx0 : 0 < x := by positivity
  have hx1 : x < 1 := by
    have h1 : η * U / r0 < 1 := (div_lt_one hr).mpr hlt
    have h2 : 0 < η * U / r0 := by positivity
    nlinarith
  set s := Real.sqrt (1 - x) with hs
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hs2 : s ^ 2 = 1 - x := Real.sq_sqrt (by linarith)
  have hs1 : s < 1 := by nlinarith
  have hηwd : η * wd = 1 - s := by
    rw [hwd]
    field_simp
  rw [hηwd]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have h1 : 1 - (1 - (1 - s)) ^ 2 = x := by nlinarith
    rw [h1, hx]
    field_simp
  · nlinarith
  · nlinarith
  · linarith
  · linarith

theorem part_c : ∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (W u : E) (η wd r : ℝ),
    0 ≤ η * wd → η * wd < 1 →
    (r / ‖W - η • (u + wd • W)‖) • (W - η • (u + wd • W))
      = (r / ‖W - (η / (1 - η * wd)) • u‖) • (W - (η / (1 - η * wd)) • u) := by
  intro E _ _ W u η wd r h0 h1
  have ha : 0 < 1 - η * wd := by linarith
  have hv : W - η • (u + wd • W) = (1 - η * wd) • (W - (η / (1 - η * wd)) • u) := by
    rw [smul_sub, smul_smul, mul_div_cancel₀ _ ha.ne', smul_add, smul_smul, sub_smul, one_smul]
    abel
  rw [hv, norm_smul, Real.norm_of_nonneg ha.le, smul_smul]
  congr 1
  by_cases hn : ‖W - (η / (1 - η * wd)) • u‖ = 0
  · simp [hn]
  · field_simp

/-- A linearly forced contraction `e (t+1) = q e t + h t` with `0 ≤ q < 1` and `h → 0` tends to zero. -/
lemma tendsto_zero_of_rec (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1) (e h : ℕ → ℝ)
    (hrec : ∀ t, e (t + 1) = q * e t + h t) (hh : Tendsto h atTop (𝓝 0)) :
    Tendsto e atTop (𝓝 0) := by
  rw [Metric.tendsto_atTop] at hh ⊢
  intro ε hε
  have hq : 0 < 1 - q := by linarith
  obtain ⟨N, hN⟩ := hh (ε * (1 - q) / 2) (by positivity)
  have hbound : ∀ k, |e (N + k)| ≤ q ^ k * |e N| + ε / 2 := by
    intro k
    induction k with
    | zero =>
      simp only [add_zero, pow_zero, one_mul]
      linarith
    | succ k ih =>
      have hk := hN (N + k) (by omega)
      rw [Real.dist_eq, sub_zero] at hk
      have h1 : |e (N + (k + 1))| ≤ q * |e (N + k)| + |h (N + k)| := by
        rw [show e (N + (k + 1)) = q * e (N + k) + h (N + k) from hrec (N + k)]
        calc |q * e (N + k) + h (N + k)| ≤ |q * e (N + k)| + |h (N + k)| := abs_add_le _ _
          _ = q * |e (N + k)| + |h (N + k)| := by rw [abs_mul, abs_of_nonneg hq0]
      have h2 : q * |e (N + k)| ≤ q * (q ^ k * |e N| + ε / 2) := mul_le_mul_of_nonneg_left ih hq0
      rw [pow_succ]
      nlinarith
  have hpow : Tendsto (fun k : ℕ => q ^ k * |e N|) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1).mul_const |e N|
  rw [Metric.tendsto_atTop] at hpow
  obtain ⟨K, hK⟩ := hpow (ε / 2) (by positivity)
  refine ⟨N + K, fun n hn => ?_⟩
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (show N ≤ n by omega)
  have hk := hK k (by omega)
  rw [Real.dist_eq, sub_zero] at hk ⊢
  rw [abs_of_nonneg (by positivity : 0 ≤ q ^ k * |e N|)] at hk
  linarith [hbound k]

/-- Closed form of the recursion `W (t+1) = a W t - η u t`. -/
lemma closed_form {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (a η : ℝ) (W u : ℕ → E)
    (hW : ∀ t, W (t + 1) = a • W t - η • u t) (t : ℕ) :
    W t = a ^ t • W 0 - η • ∑ p ∈ Finset.range t, a ^ p • u (t - 1 - p) := by
  induction t with
  | zero => simp
  | succ k ih =>
    have e1 : a • ∑ p ∈ Finset.range k, a ^ p • u (k - 1 - p) =
        ∑ p ∈ Finset.range k, a ^ (p + 1) • u (k + 1 - 1 - (p + 1)) := by
      rw [Finset.smul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [show k + 1 - 1 - (p + 1) = k - 1 - p by omega, smul_smul, pow_succ']
    rw [hW k, ih, Finset.sum_range_succ' _ k, smul_sub, smul_comm a η, e1, pow_succ', mul_smul]
    simp only [pow_zero, one_smul, Nat.add_sub_cancel, Nat.sub_zero, smul_add]
    abel

/-- The cross term `⟨W t, u t⟩` is the (negated) lagged correlation sum. -/
lemma inner_W_u {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ) (hW : ∀ t, W (t + 1) = a • W t - η • u t)
    (hW0 : ∀ j, inner ℝ (W 0) (u j) = 0)
    (hu : ∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) (t : ℕ) :
    inner ℝ (W t) (u t) = -(η * U ^ 2 * ∑ p ∈ Finset.range t, a ^ p * ρ (p + 1)) := by
  have hs : ∑ p ∈ Finset.range t, inner ℝ (a ^ p • u (t - 1 - p)) (u t) =
      U ^ 2 * ∑ p ∈ Finset.range t, a ^ p * ρ (p + 1) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun p hp => ?_
    have hp := Finset.mem_range.1 hp
    rw [real_inner_smul_left, hu, show Int.natAbs (((t - 1 - p : ℕ) : ℤ) - t) = p + 1 by omega]
    ring
  rw [closed_form a η W u hW t, inner_sub_left, real_inner_smul_left, real_inner_smul_left, hW0, sum_inner, hs]
  ring

/-- Exact norm of the weights: the initial part plus the Gram sum of the lagged updates. -/
lemma norm_sq_closed {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ) (hW : ∀ t, W (t + 1) = a • W t - η • u t)
    (hW0 : ∀ j, inner ℝ (W 0) (u j) = 0)
    (hu : ∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) (t : ℕ) :
    ‖W t‖ ^ 2 = a ^ (2 * t) * ‖W 0‖ ^ 2 + η ^ 2 * U ^ 2 *
      ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t, a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q)) := by
  have hcross : inner ℝ (a ^ t • W 0) (η • ∑ p ∈ Finset.range t, a ^ p • u (t - 1 - p)) = 0 := by
    rw [real_inner_smul_left, real_inner_smul_right, inner_sum]
    simp [real_inner_smul_right, hW0]
  have hS : ‖∑ p ∈ Finset.range t, a ^ p • u (t - 1 - p)‖ ^ 2 =
      U ^ 2 * ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t, a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q)) := by
    rw [← real_inner_self_eq_norm_sq, sum_inner, Finset.mul_sum]
    refine Finset.sum_congr rfl fun p hp => ?_
    rw [inner_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun q hq => ?_
    have hp := Finset.mem_range.1 hp
    have hq := Finset.mem_range.1 hq
    rw [real_inner_smul_left, real_inner_smul_right, hu,
      show Int.natAbs (((t - 1 - p : ℕ) : ℤ) - ((t - 1 - q : ℕ) : ℤ)) = Int.natAbs ((p : ℤ) - q) by omega, pow_add]
    ring
  rw [closed_form a η W u hW t, norm_sub_sq_real, hcross, norm_smul, norm_smul, mul_pow, mul_pow, hS,
    Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs, pow_mul]
  ring

/-- The weight norm obeys a forced contraction whose forcing is the lagged correlation partial sum. -/
lemma norm_sq_step {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ) (hW : ∀ t, W (t + 1) = a • W t - η • u t)
    (hW0 : ∀ j, inner ℝ (W 0) (u j) = 0)
    (hu : ∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) (hρ0 : ρ 0 = 1) (t : ℕ) :
    ‖W (t + 1)‖ ^ 2 = a ^ 2 * ‖W t‖ ^ 2 +
      η ^ 2 * U ^ 2 * (1 + 2 * ∑ p ∈ Finset.range t, a ^ (p + 1) * ρ (p + 1)) := by
  have hu2 : ‖u t‖ ^ 2 = U ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, hu]
    simp [hρ0]
  have hsh : ∑ p ∈ Finset.range t, a ^ (p + 1) * ρ (p + 1) = a * ∑ p ∈ Finset.range t, a ^ p * ρ (p + 1) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring
  rw [hW t, norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right, inner_W_u a η U W u ρ hW hW0 hu,
    norm_smul, norm_smul, mul_pow, mul_pow, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs, hu2, hsh]
  ring

theorem part_d_base :
    (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
        (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ),
      (∀ t, W (t + 1) = a • W t - η • u t) →
      (∀ j, inner ℝ (W 0) (u j) = 0) →
      (∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) →
      ρ 0 = 1 → (∀ d, |ρ d| ≤ 1) → |a| < 1 →
      (∀ t, ‖W t‖ ^ 2 = a ^ (2 * t) * ‖W 0‖ ^ 2 + η ^ 2 * U ^ 2 *
        ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t,
          a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q))) ∧
      Summable (fun d : ℕ => a ^ (d + 1) * ρ (d + 1)) ∧
      Tendsto (fun t => ‖W t‖ ^ 2) atTop
        (𝓝 (η ^ 2 * U ^ 2 * (1 + 2 * ∑' d : ℕ, a ^ (d + 1) * ρ (d + 1)) / (1 - a ^ 2)))) ∧
    (∀ (a κ r : ℝ), |a * r| < 1 →
      1 + 2 * ∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1)) =
        1 + 2 * κ * a * r / (1 - a * r)) := by
  constructor
  · intro E _ _ a η U W u ρ hW hW0 hu hρ0 hρ ha
    have hsum : Summable (fun d : ℕ => a ^ (d + 1) * ρ (d + 1)) := by
      refine Summable.of_norm_bounded ((summable_geometric_of_lt_one (abs_nonneg a) ha).mul_left |a|)
        fun d => ?_
      rw [norm_mul, norm_pow, Real.norm_eq_abs, Real.norm_eq_abs, pow_succ']
      exact mul_le_of_le_one_right (by positivity) (hρ _)
    refine ⟨norm_sq_closed a η U W u ρ hW hW0 hu, hsum, ?_⟩
    set T := ∑' d : ℕ, a ^ (d + 1) * ρ (d + 1) with hT
    set L := η ^ 2 * U ^ 2 * (1 + 2 * T) / (1 - a ^ 2) with hL
    have ha2 : a ^ 2 < 1 := by
      have := sq_abs a
      nlinarith [abs_nonneg a]
    have hden : 1 - a ^ 2 ≠ 0 := (sub_pos.2 ha2).ne'
    have hTt : Tendsto (fun t => ∑ p ∈ Finset.range t, a ^ (p + 1) * ρ (p + 1)) atTop (𝓝 T) :=
      hsum.hasSum.tendsto_sum_nat
    have hh : Tendsto (fun t => 2 * η ^ 2 * U ^ 2 *
        (∑ p ∈ Finset.range t, a ^ (p + 1) * ρ (p + 1) - T)) atTop (𝓝 0) := by
      simpa using (hTt.sub_const T).const_mul (2 * η ^ 2 * U ^ 2)
    have he := tendsto_zero_of_rec (a ^ 2) (sq_nonneg a) ha2 (fun t => ‖W t‖ ^ 2 - L) _
      (fun t => by
        rw [norm_sq_step a η U W u ρ hW hW0 hu hρ0 t, hL]
        field_simp
        ring) hh
    simpa using he.add_const L
  · intro a κ r har
    have hgeom : HasSum (fun d : ℕ => (a * r) ^ d) (1 / (1 - a * r)) := by
      simpa [one_div] using hasSum_geometric_of_norm_lt_one har
    have hterms : (∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1))) =
        κ * a * r * ∑' d : ℕ, (a * r) ^ d := by
      rw [← tsum_mul_left]
      apply tsum_congr
      intro d
      rw [pow_succ a, pow_succ r, mul_pow]
      ring
    rw [hterms, hgeom.tsum_eq]
    field_simp

theorem part_d :
    (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
        (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ),
      (∀ t, W (t + 1) = a • W t - η • u t) →
      (∀ j, inner ℝ (W 0) (u j) = 0) →
      (∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) →
      ρ 0 = 1 → (∀ d, |ρ d| ≤ 1) → |a| < 1 →
      (∀ t, ‖W t‖ ^ 2 = a ^ (2 * t) * ‖W 0‖ ^ 2 + η ^ 2 * U ^ 2 *
        ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t,
          a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q))) ∧
      Summable (fun d : ℕ => a ^ (d + 1) * ρ (d + 1)) ∧
      Tendsto (fun t => ‖W t‖ ^ 2) atTop
        (𝓝 (η ^ 2 * U ^ 2 * (1 + 2 * ∑' d : ℕ, a ^ (d + 1) * ρ (d + 1)) / (1 - a ^ 2)))) ∧
    (∀ (a κ r : ℝ), |a * r| < 1 →
      1 + 2 * ∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1)) =
        1 + 2 * κ * a * r / (1 - a * r)) ∧
    (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
        (a η U κ r : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ),
      (∀ t, W (t + 1) = a • W t - η • u t) →
      (∀ j, inner ℝ (W 0) (u j) = 0) →
      (∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) →
      ρ 0 = 1 → (∀ d, |ρ d| ≤ 1) → |a| < 1 →
      (∀ d, ρ (d + 1) = κ * r ^ (d + 1)) → |r| < 1 →
      Tendsto (fun t => ‖W t‖ ^ 2) atTop
        (𝓝 (η ^ 2 * U ^ 2 * (1 + 2 * κ * a * r / (1 - a * r)) / (1 - a ^ 2)))) := by
  refine ⟨part_d_base.1, part_d_base.{0}.2, ?_⟩
  intro E _ _ a η U κ r W u ρ hW hW0 hu hρ0 hρ ha hgeom hr
  have hlim := (part_d_base.1 a η U W u ρ hW hW0 hu hρ0 hρ ha).2.2
  have har : |a * r| < 1 := by rw [abs_mul]; nlinarith [abs_nonneg a, abs_nonneg r]
  have hsum : 1 + 2 * ∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1)) =
      1 + 2 * κ * a * r / (1 - a * r) := by
    have hgeomSum : HasSum (fun d : ℕ => (a * r) ^ d) (1 / (1 - a * r)) := by
      simpa [one_div] using hasSum_geometric_of_norm_lt_one har
    rw [show (∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1))) =
        κ * a * r * ∑' d : ℕ, (a * r) ^ d by
          rw [← tsum_mul_left]
          apply tsum_congr
          intro d
          rw [pow_succ a, pow_succ r, mul_pow]
          ring, hgeomSum.tsum_eq]
    field_simp
  rw [show (∑' d : ℕ, a ^ (d + 1) * ρ (d + 1)) =
      ∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1)) by
        apply tsum_congr
        intro d
        rw [hgeom d], hsum] at hlim
  exact hlim

theorem identity : weight_decay_equilibrium_identity :=
  ⟨fun η wd U W u hW horth hU h0 h2 => part_a η wd U W u ⟨hW, horth, hU, h0, h2⟩, part_b, part_c, part_d⟩

theorem scaling : weight_decay_equilibrium_scaling := by
  intro N q l hN
  rw [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1
  ring

/-- The witness's step size U = sqrt 3 / 2, at which a = 1/2 and eta = 1 put the equilibrium at radius 1. -/
noncomputable def witU : ℝ := Real.sqrt 3 / 2

/-- The witness's weights: W 0 = 2 off the equilibrium, then one coupled-decay step (eta = 1, wd = 1/2) with the update
i (U / |W|) W, orthogonal to W and of norm U: a = 1/2, r* = 1. -/
noncomputable def witW : ℕ → ℂ
  | 0 => 2
  | t + 1 => ((1 / 2 : ℝ) : ℂ) * witW t - Complex.I * ((witU / ‖witW t‖ : ℝ) : ℂ) * witW t

/-- W never vanishes, so U / |W| is a true quotient and the update has norm U. -/
lemma witW_ne_zero : ∀ t, witW t ≠ 0
  | 0 => by simp [witW]
  | t + 1 => by
    have h := witW_ne_zero t
    have hf : ((1 / 2 : ℝ) : ℂ) - Complex.I * ((witU / ‖witW t‖ : ℝ) : ℂ) ≠ 0 := by
      intro h0
      have := congrArg Complex.re h0
      simp at this
    have : witW (t + 1) = (((1 / 2 : ℝ) : ℂ) - Complex.I * ((witU / ‖witW t‖ : ℝ) : ℂ)) * witW t := by
      simp only [witW]; ring
    rw [this]
    exact mul_ne_zero hf h

end SchedWd

/-- Part (a)'s premises (`SchedWd.PartAPremises`, the ones `identity` checks against the claim) hold with a nonzero
step and a start off the equilibrium: in ℂ, eta = 1, wd = 1/2, U = sqrt 3 / 2, |W 0|^2 = 4 against r*^2 = 1, every
update i (U / |W|) W orthogonal to W. Part (a) only. -/
theorem weight_decay_equilibrium_nonvacuous :
    ∃ (η wd U : ℝ) (W u : ℕ → ℂ), SchedWd.PartAPremises η wd U W u ∧ 0 < U ∧
      ‖W 0‖ ^ 2 ≠ η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2) := by
  refine ⟨1, 1 / 2, SchedWd.witU, SchedWd.witW,
    fun t => Complex.I * ((SchedWd.witU / ‖SchedWd.witW t‖ : ℝ) : ℂ) * SchedWd.witW t,
    ⟨?_, ?_, ?_, by norm_num, by norm_num⟩, ?_, ?_⟩
  · intro t
    simp only [SchedWd.witW, Complex.real_smul, one_smul]
    push_cast
    ring
  · intro t
    rw [Complex.inner]
    have : SchedWd.witW t * conj (SchedWd.witW t) = ((‖SchedWd.witW t‖ ^ 2 : ℝ) : ℂ) := by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]
    calc (Complex.I * ((SchedWd.witU / ‖SchedWd.witW t‖ : ℝ) : ℂ) * SchedWd.witW t * conj (SchedWd.witW t)).re
        = (Complex.I * (((SchedWd.witU / ‖SchedWd.witW t‖) * ‖SchedWd.witW t‖ ^ 2 : ℝ) : ℂ)).re := by
          rw [mul_assoc, this]; push_cast; ring_nf
      _ = 0 := by simp [-Complex.ofReal_pow]
  · intro t
    have h : ‖SchedWd.witW t‖ ≠ 0 := norm_ne_zero_iff.mpr (SchedWd.witW_ne_zero t)
    rw [norm_mul, norm_mul, Complex.norm_I, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (div_nonneg (by unfold SchedWd.witU; positivity) (norm_nonneg _))]
    field_simp
  · unfold SchedWd.witU; positivity
  · have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
    simp only [SchedWd.witW, SchedWd.witU]
    rw [div_pow, h3]
    norm_num

end TensorEngine
