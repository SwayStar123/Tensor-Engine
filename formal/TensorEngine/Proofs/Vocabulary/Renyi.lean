/-
Two-sided bounds on the generalised harmonic sums `H(a) = ∑_{k ≤ V} k^-a`, the law-free sandwich of the Rényi
sum `∑ π_k^(1+θ)` of a probability row, and their Zipf-law instance (`zipf_renyi_exponent_identity`).
-/
import TensorEngine.Generated.Vocabulary
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.MeanInequalitiesPow
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.NumberTheory.Harmonic.Bounds

namespace TensorEngine.Vocabulary

/-- The generalised harmonic sum over `V` terms. -/
noncomputable def harmonicSum (V : ℕ) (a : ℝ) : ℝ := ∑ k : Fin V, (((k : ℕ) : ℝ) + 1) ^ (-a)

lemma harmonicSum_eq_range (V : ℕ) (a : ℝ) : harmonicSum V a = ∑ i ∈ Finset.range V, ((i : ℝ) + 1) ^ (-a) :=
  Fin.sum_univ_eq_sum_range (fun i : ℕ => ((i : ℝ) + 1) ^ (-a)) V

lemma harmonicSum_succ (n : ℕ) (a : ℝ) : harmonicSum (n + 1) a = harmonicSum n a + ((n : ℝ) + 1) ^ (-a) := by
  rw [harmonicSum_eq_range, harmonicSum_eq_range, Finset.sum_range_succ]

/-- Every term is at least the last one. -/
lemma rpow_le_harmonicSum {V : ℕ} (hV : 0 < V) {a : ℝ} (ha : 0 ≤ a) : (V : ℝ) ^ (1 - a) ≤ harmonicSum V a := by
  have hV' : (0 : ℝ) < V := by exact_mod_cast hV
  have h : ∑ _k : Fin V, (V : ℝ) ^ (-a) ≤ harmonicSum V a := by
    refine Finset.sum_le_sum fun k _ => ?_
    refine Real.rpow_le_rpow_of_nonpos (by positivity) ?_ (by linarith)
    exact_mod_cast k.isLt
  rw [sub_eq_add_neg, Real.rpow_add hV', Real.rpow_one]
  simpa using h

/-- Bernoulli step: one term is at most the increment of `x^(1-a) / (1-a)`. -/
lemma term_le_increment {a x : ℝ} (ha : 0 ≤ a) (ha1 : a < 1) (hx : 1 ≤ x) :
    (1 - a) * x ^ (-a) ≤ x ^ (1 - a) - (x - 1) ^ (1 - a) := by
  have hx0 : 0 < x := by linarith
  have hinv : x⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hx
  have hb := rpow_one_add_le_one_add_mul_self (s := -x⁻¹) (p := 1 - a)
    (by linarith) (by linarith) (by linarith)
  have hsplit : (x - 1) ^ (1 - a) = x ^ (1 - a) * (1 + -x⁻¹) ^ (1 - a) := by
    rw [← Real.mul_rpow hx0.le (by linarith)]
    congr 1
    field_simp
    ring
  have hpow : x ^ (1 - a) * x⁻¹ = x ^ (-a) := by
    rw [← Real.rpow_neg_one, ← Real.rpow_add hx0]
    congr 1
    ring
  have hm := mul_le_mul_of_nonneg_left hb (Real.rpow_nonneg hx0.le (1 - a))
  rw [← hsplit] at hm
  have hr : x ^ (1 - a) * (1 + (1 - a) * -x⁻¹) = x ^ (1 - a) - (1 - a) * x ^ (-a) := by
    rw [← hpow]
    ring
  linarith

lemma harmonicSum_le_of_lt_one {a : ℝ} (ha : 0 ≤ a) (ha1 : a < 1) (V : ℕ) :
    harmonicSum V a ≤ (V : ℝ) ^ (1 - a) / (1 - a) := by
  have h1 : 0 < 1 - a := by linarith
  rw [le_div_iff₀ h1]
  induction V with
  | zero => simp [harmonicSum, Real.zero_rpow h1.ne']
  | succ n ih =>
    have h := term_le_increment (x := (n : ℝ) + 1) ha ha1 (by simp)
    rw [add_sub_cancel_right] at h
    rw [harmonicSum_succ, add_mul, Nat.cast_add_one]
    linarith

/-- For exponent above one a term is at most the decrement of `x^(1-a) / (a-1)`. -/
lemma term_le_decrement {a x : ℝ} (ha : 1 < a) (hx : 1 < x) :
    (a - 1) * x ^ (-a) ≤ (x - 1) ^ (1 - a) - x ^ (1 - a) := by
  have hx0 : 0 < x := by linarith
  have hy : 0 < 1 - x⁻¹ := by
    have := inv_lt_one_of_one_lt₀ hx
    linarith
  have hb : 1 + (a - 1) * x⁻¹ ≤ (1 - x⁻¹) ^ (1 - a) := by
    rw [Real.rpow_def_of_pos hy]
    have hlog := Real.log_le_sub_one_of_pos hy
    exact le_trans (by nlinarith) (Real.add_one_le_exp _)
  have hsplit : (x - 1) ^ (1 - a) = x ^ (1 - a) * (1 - x⁻¹) ^ (1 - a) := by
    rw [← Real.mul_rpow hx0.le hy.le]
    congr 1
    field_simp
  have hpow : x ^ (1 - a) * x⁻¹ = x ^ (-a) := by
    rw [← Real.rpow_neg_one, ← Real.rpow_add hx0]
    congr 1
    ring
  have hm := mul_le_mul_of_nonneg_left hb (Real.rpow_nonneg hx0.le (1 - a))
  rw [← hsplit] at hm
  have hr : x ^ (1 - a) * (1 + (a - 1) * x⁻¹) = x ^ (1 - a) + (a - 1) * x ^ (-a) := by
    rw [← hpow]
    ring
  linarith

lemma one_le_harmonicSum {V : ℕ} (hV : 0 < V) (a : ℝ) : 1 ≤ harmonicSum V a := by
  have h := Finset.single_le_sum (s := Finset.univ) (f := fun k : Fin V => (((k : ℕ) : ℝ) + 1) ^ (-a))
    (fun k _ => by positivity) (Finset.mem_univ ⟨0, hV⟩)
  simpa [harmonicSum] using h

lemma harmonicSum_le_of_one_lt {V : ℕ} (hV : 0 < V) {a : ℝ} (ha : 1 < a) : harmonicSum V a ≤ a / (a - 1) := by
  have h1 : 0 < a - 1 := by linarith
  have key : ∀ n, 1 ≤ n → harmonicSum n a * (a - 1) ≤ a - (n : ℝ) ^ (1 - a) := by
    intro n hn
    induction n, hn using Nat.le_induction with
    | base => simp [harmonicSum]
    | succ n hn ih =>
      have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have h := term_le_decrement (x := (n : ℝ) + 1) ha (by linarith)
      rw [add_sub_cancel_right] at h
      rw [harmonicSum_succ, add_mul, Nat.cast_add_one]
      linarith
  rw [le_div_iff₀ h1]
  have := key V hV
  have := Real.rpow_nonneg (Nat.cast_nonneg (α := ℝ) V) (1 - a)
  linarith

lemma harmonicSum_one_eq (V : ℕ) : harmonicSum V 1 = (harmonic V : ℝ) := by
  rw [harmonicSum_eq_range, harmonic]
  push_cast
  simp only [Real.rpow_neg_one]

/-- The law-free sandwich of the Rényi sum of a probability row by its largest entry and the uniform row. -/
lemma renyi_sandwich {V : ℕ} (hV : 0 < V) (π : Fin V → ℝ) (θ : ℝ) (top : Fin V) (h0 : ∀ k, 0 ≤ π k)
    (h1 : ∑ k, π k = 1) (hmax : ∀ k, π k ≤ π top) (hθ : 0 < θ) :
    (V : ℝ) ^ (-θ) ≤ (∑ k, π k ^ (1 + θ)) ∧ π top ^ (1 + θ) ≤ (∑ k, π k ^ (1 + θ)) ∧
      (∑ k, π k ^ (1 + θ)) ≤ π top ^ θ := by
  have hV' : (0 : ℝ) < V := by exact_mod_cast hV
  refine ⟨?_, ?_, ?_⟩
  · -- power mean with uniform weights
    have h := Real.rpow_arith_mean_le_arith_mean_rpow Finset.univ (fun _ : Fin V => (V : ℝ)⁻¹) π
      (p := 1 + θ) (fun _ _ => by positivity) (by simp [hV'.ne']) (fun k _ => h0 k) (by linarith)
    rw [← Finset.mul_sum, ← Finset.mul_sum, h1, mul_one] at h
    have hsplit : (V : ℝ)⁻¹ ^ (1 + θ) = (V : ℝ)⁻¹ * (V : ℝ) ^ (-θ) := by
      rw [Real.rpow_add (inv_pos.2 hV'), Real.rpow_one, Real.inv_rpow hV'.le, Real.rpow_neg hV'.le]
    rw [hsplit] at h
    exact le_of_mul_le_mul_left h (inv_pos.2 hV')
  · exact Finset.single_le_sum (f := fun k => π k ^ (1 + θ)) (fun k _ => Real.rpow_nonneg (h0 k) _)
      (Finset.mem_univ top)
  · calc ∑ k, π k ^ (1 + θ) ≤ ∑ k, π top ^ θ * π k := by
          refine Finset.sum_le_sum fun k _ => ?_
          rw [add_comm, Real.rpow_add' (h0 k) (by linarith), Real.rpow_one]
          exact mul_le_mul_of_nonneg_right (Real.rpow_le_rpow (h0 k) (hmax k) hθ.le) (h0 k)
      _ = π top ^ θ := by rw [← Finset.mul_sum, h1, mul_one]

/-- The Zipf row's Rényi sum is a ratio of harmonic sums. -/
lemma zipf_sum_eq (V : ℕ) (s θ : ℝ) :
    ∑ k : Fin V, ((((k : ℕ) : ℝ) + 1) ^ (-s) / harmonicSum V s) ^ (1 + θ)
      = harmonicSum V (s * (1 + θ)) / harmonicSum V s ^ (1 + θ) := by
  have hH : 0 ≤ harmonicSum V s := Finset.sum_nonneg fun k _ => by positivity
  conv_rhs => arg 1; unfold harmonicSum
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Real.div_rpow (by positivity) hH, ← Real.rpow_mul (by positivity), neg_mul]

/-- Bounds on `H(s)^(1+θ)` below the critical exponent `s = 1`. -/
lemma harmonicSum_rpow_bounds {V : ℕ} (hV : 0 < V) {s θ : ℝ} (hs : 0 ≤ s) (hs1 : s < 1) (hθ : 0 < θ) :
    (V : ℝ) ^ ((1 - s) * (1 + θ)) ≤ harmonicSum V s ^ (1 + θ) ∧
      harmonicSum V s ^ (1 + θ) ≤ (V : ℝ) ^ ((1 - s) * (1 + θ)) / (1 - s) ^ (1 + θ) := by
  have hV0 : (0 : ℝ) ≤ V := Nat.cast_nonneg V
  have h1 : 0 < 1 - s := by linarith
  have hH : 0 ≤ harmonicSum V s := Finset.sum_nonneg fun k _ => by positivity
  rw [Real.rpow_mul hV0, ← Real.div_rpow (Real.rpow_nonneg hV0 _) h1.le]
  exact ⟨Real.rpow_le_rpow (Real.rpow_nonneg hV0 _) (rpow_le_harmonicSum hV hs) (by linarith),
    Real.rpow_le_rpow hH (harmonicSum_le_of_lt_one hs hs1 V) (by linarith)⟩

/-- Ratio bounds from two-sided bounds on numerator and denominator. -/
lemma div_bounds {n d nl nu dl du : ℝ} (hn : nl ≤ n ∧ n ≤ nu) (hd : dl ≤ d ∧ d ≤ du) (hnl : 0 ≤ nl)
    (hdl : 0 < dl) : nl / du ≤ n / d ∧ n / d ≤ nu / dl :=
  ⟨div_le_div₀ (hnl.trans hn.1) hn.1 (hdl.trans_le hd.1) hd.2,
    div_le_div₀ (hnl.trans (hn.1.trans hn.2)) hn.2 hdl hd.1⟩

theorem zipf_renyi_exponent : zipf_renyi_exponent_identity := by
  intro V hV
  have hV' : (0 : ℝ) < V := by exact_mod_cast hV
  refine ⟨fun a ha => ⟨rpow_le_harmonicSum hV ha.1, harmonicSum_le_of_lt_one ha.1 ha.2 V⟩, ?_,
    fun a ha => ⟨one_le_harmonicSum hV a, harmonicSum_le_of_one_lt hV ha⟩,
    fun π θ top h0 h1 hmax hθ => by
      obtain ⟨hle, k, rfl⟩ := hmax
      exact renyi_sandwich hV π θ k h0 h1 hle hθ, ?_⟩
  · change Real.log ((V : ℝ) + 1) ≤ harmonicSum V 1 ∧ harmonicSum V 1 ≤ 1 + Real.log (V : ℝ)
    rw [harmonicSum_one_eq]
    exact ⟨by exact_mod_cast log_add_one_le_harmonic V, harmonic_le_one_add_log V⟩
  intro s θ hs hθ H R
  have hR : R = harmonicSum V (s * (1 + θ)) / harmonicSum V s ^ (1 + θ) := zipf_sum_eq V s θ
  have hD := harmonicSum_rpow_bounds hV hs.1 hs.2 hθ
  have h1s : 0 < 1 - s := by linarith [hs.2]
  have hdl : (0 : ℝ) < (V : ℝ) ^ ((1 - s) * (1 + θ)) := Real.rpow_pos_of_pos hV' _
  refine ⟨hR, fun ht => ?_, fun ht => ?_⟩
  · have ht0 : 0 ≤ s * (1 + θ) := mul_nonneg hs.1 (by linarith)
    have hb := div_bounds (n := harmonicSum V (s * (1 + θ)))
      ⟨rpow_le_harmonicSum hV ht0, harmonicSum_le_of_lt_one ht0 ht V⟩ hD (Real.rpow_nonneg hV'.le _) hdl
    have he : (V : ℝ) ^ (1 - s * (1 + θ)) = (V : ℝ) ^ (-θ) * (V : ℝ) ^ ((1 - s) * (1 + θ)) := by
      rw [← Real.rpow_add hV']
      congr 1
      ring
    have hc : (1 - s) ^ (1 + θ) ≠ 0 := (Real.rpow_pos_of_pos h1s _).ne'
    rw [← hR, he] at hb
    refine ⟨le_of_eq_of_le ?_ hb.1, le_of_le_of_eq hb.2 ?_⟩
    · field_simp
    · field_simp
  · have hb := div_bounds (n := harmonicSum V (s * (1 + θ)))
      ⟨one_le_harmonicSum hV _, harmonicSum_le_of_one_lt hV ht⟩ hD zero_le_one hdl
    have he : (V : ℝ) ^ (-((1 + θ) * (1 - s))) = ((V : ℝ) ^ ((1 - s) * (1 + θ)))⁻¹ := by
      rw [mul_comm, Real.rpow_neg hV'.le]
    have hc : (1 - s) ^ (1 + θ) ≠ 0 := (Real.rpow_pos_of_pos h1s _).ne'
    rw [← hR] at hb
    rw [he]
    refine ⟨le_of_eq_of_le ?_ hb.1, le_of_le_of_eq hb.2 ?_⟩
    · field_simp
    · rw [div_eq_mul_inv]

end TensorEngine.Vocabulary
