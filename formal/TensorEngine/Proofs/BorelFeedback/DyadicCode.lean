-- owner: S-G5sq
import Mathlib.MeasureTheory.Function.JacobianOneDim
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Probability.Distributions.Gaussian.Basic
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.Analysis.Normed.Group.FunctionSeries
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.BorelFeedback.FactorialDigits

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- The paper's arctangent map from the real line to (0,1). -/
def squash (u : ℝ) : ℝ := 1 / 2 + Real.arctan u / Real.pi

/-- Each dyadic bin gets a distinct natural index. -/
def binIndex (k v : ℕ) : ℕ := 2 ^ k + v

private def dyadicTerm (i : ℕ) (x : ℝ) : ℝ :=
  (2 : ℝ) ^ (-(Nat.factorial (binIndex (i+1) ⌊(2 : ℝ) ^ (i+1) * x⌋₊) : ℤ))

/-- Factorial-spaced dyadic multiset code, with the sum starting at k=1. -/
def dyadicCode (x : ℝ) : ℝ := ∑' i : ℕ, dyadicTerm i x

/-- The bounded coded statistic used in the Borel-dependence examples. -/
def independentMoment (u : ℝ) : ℝ := dyadicCode (squash u)

/-- Nonterminal dyadic endpoints in the unit interval. -/
def dyadics : Set ℝ := {x | ∃ k v : ℕ, 0 < v ∧ v < 2 ^ k ∧ x = v / (2 : ℝ) ^ k}

/-- Oscillation cutoff level. -/
def oscLevel (r : ℝ) : ℕ := max 1 ⌊(Real.logb 2 (1/r))/2⌋₊

/-- The paper's grid-distance envelope for the coded statistic. -/
def codeEnvelope (r u : ℝ) : ℝ :=
  let k := oscLevel r
  if ∀ v : ℤ, r / Real.pi < |squash u - v / (2 : ℝ) ^ k| then
    2 * (2 : ℝ) ^ (-(Nat.factorial (binIndex (k+1) 0) : ℤ))
  else 1

/-- The analytic part of the coding lemma. -/
def CodeOscillation : Prop :=
  Measurable independentMoment ∧
  (∀ u, independentMoment u ∈ Set.Icc 0 1) ∧
  (∀ u, squash u ∉ dyadics → ContinuousAt independentMoment u) ∧
  ∀ r, 0 < r → r ≤ 1 → Measurable (codeEnvelope r) ∧
    (∀ u, codeEnvelope r u ∈ Set.Icc 0 1 ∧
      ∀ v, |v-u| ≤ r → |independentMoment v - independentMoment u| ≤ codeEnvelope r u) ∧
    ∀ q : ℝ, 1 ≤ q →
      (∫ u, (codeEnvelope r u) ^ q ∂gaussianReal 0 1) ≤
        2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ))
          + (4 / Real.pi) * (Real.sqrt r + r)

private lemma continuous_squash : Continuous squash := by
  unfold squash
  exact continuous_const.add (Real.continuous_arctan.div_const _)

private lemma squash_open (u : ℝ) : squash u ∈ Set.Ioo 0 1 := by
  have hi := (div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.arctan_lt_pi_div_two u)
  have hl := (div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.neg_pi_div_two_lt_arctan u)
  have he : Real.pi / 2 / Real.pi = 1/2 := by field_simp [Real.pi_ne_zero]
  rw [he] at hi
  rw [neg_div, he] at hl
  exact ⟨by unfold squash; linarith, by unfold squash; linarith⟩

private lemma dyadicTerm_nonneg (i : ℕ) (x : ℝ) : 0 ≤ dyadicTerm i x := by
  unfold dyadicTerm
  positivity

private lemma dyadicTerm_le (i : ℕ) (x : ℝ) : dyadicTerm i x ≤ (1/2 : ℝ)^(i+1) := by
  have hp : i+1 < (2:ℕ)^(i+1) := Nat.lt_pow_self (by norm_num)
  have hi : (i+1 : ℕ) ≤ Nat.factorial (binIndex (i+1) ⌊(2:ℝ)^(i+1)*x⌋₊) :=
    (hp.le.trans (Nat.le_add_right _ _)).trans (Nat.self_le_factorial _)
  have he : (1/2:ℝ)^(i+1) = (2:ℝ)^(-((i+1:ℕ):ℤ)) := by
    rw [zpow_neg, zpow_natCast, one_div, inv_pow]
  rw [he]
  unfold dyadicTerm
  exact zpow_le_zpow_right₀ (by norm_num) (neg_le_neg (by exact_mod_cast hi))

private lemma summable_code_majorant : Summable (fun i : ℕ => (1/2:ℝ)^(i+1)) :=
  (summable_nat_add_iff 1).2 (summable_geometric_of_lt_one (by norm_num) (by norm_num))

private lemma summable_dyadicTerm (x : ℝ) : Summable (fun i => dyadicTerm i x) :=
  Summable.of_nonneg_of_le (fun i => dyadicTerm_nonneg i x) (fun i => dyadicTerm_le i x)
    summable_code_majorant

private lemma measurable_dyadicTerm (i : ℕ) : Measurable (dyadicTerm i) :=
  (measurable_of_countable (fun v : ℕ => (2:ℝ)^(-(Nat.factorial (binIndex (i+1) v):ℤ)))).comp
    ((measurable_id.const_mul ((2:ℝ)^(i+1))).nat_floor)

lemma measurable_dyadicCode : Measurable dyadicCode := by
  apply measurable_of_tendsto_metrizable (f := fun N x => ∑ i ∈ Finset.range N, dyadicTerm i x)
  · intro N
    exact Finset.measurable_sum _ fun i _ => measurable_dyadicTerm i
  · exact tendsto_pi_nhds.2 fun x => (summable_dyadicTerm x).hasSum.tendsto_sum_nat

lemma code_borel : Measurable independentMoment :=
  measurable_dyadicCode.comp continuous_squash.measurable

lemma code_bounded : ∀ u, independentMoment u ∈ Set.Icc 0 1 := by
  intro u
  refine ⟨tsum_nonneg fun i => dyadicTerm_nonneg i _, ?_⟩
  calc
    independentMoment u ≤ ∑' i : ℕ, (1/2:ℝ)^(i+1) :=
      (summable_dyadicTerm _).tsum_le_tsum (fun i => dyadicTerm_le i _) summable_code_majorant
    _ = 1 := by
      simp_rw [pow_succ]
      rw [tsum_mul_right, tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
      norm_num

private lemma eventually_dyadicTerm_eq {u : ℝ} (hu : squash u ∉ dyadics) (i : ℕ) :
    ∀ᶠ v in 𝓝 u, dyadicTerm i (squash v) = dyadicTerm i (squash u) := by
  let a := (2:ℝ)^(i+1)
  let n := ⌊a*squash u⌋₊
  have ha : 0 < a := by dsimp [a]; positivity
  have hprod := mul_pos ha (squash_open u).1
  have hn := Nat.floor_le hprod.le
  have hn' : (n:ℝ) < a*squash u := by
    apply lt_of_le_of_ne hn
    intro he
    have hn₀r : (0:ℝ) < n := he.symm ▸ hprod
    have hn₀ : 0 < n := by exact_mod_cast hn₀r
    have hn₁r : (n:ℝ) < (2:ℝ)^(i+1) :=
      hn.trans_lt (mul_lt_of_lt_one_right ha (squash_open u).2)
    have hn₁ : n < 2^(i+1) := by exact_mod_cast hn₁r
    have hh : squash u = (n:ℝ)/(2:ℝ)^(i+1) := (eq_div_iff ha.ne').2 (by
      change squash u * a = (n : ℝ)
      rw [mul_comm]
      exact he.symm)
    exact hu ⟨i+1, n, hn₀, hn₁, hh⟩
  have hn₂ : a*squash u < (n:ℝ)+1 := Nat.lt_floor_add_one _
  have hfun : Continuous (fun v => a*squash v) := continuous_const.mul continuous_squash
  filter_upwards [(hfun.tendsto u).eventually (Ioo_mem_nhds hn' hn₂)] with v hv
  have h0 : 0 ≤ a*squash v := mul_nonneg ha.le (squash_open v).1.le
  have hf : ⌊a*squash v⌋₊ = n := (Nat.floor_eq_iff h0).2 ⟨hv.1.le,hv.2⟩
  unfold dyadicTerm
  change (2:ℝ)^(-(Nat.factorial (binIndex (i+1) ⌊a*squash v⌋₊):ℤ)) = _
  rw [hf] <;> rfl

lemma code_continuous_off_dyadics : ∀ u, squash u ∉ dyadics → ContinuousAt independentMoment u := by
  intro u hu
  let f (i : ℕ) (v : ℝ) := dyadicTerm i (squash v)
  have hU := tendstoUniformly_tsum_nat (f := f) summable_code_majorant
    (fun i v => by rw [Real.norm_of_nonneg (dyadicTerm_nonneg i _)]; exact dyadicTerm_le i _)
  apply Metric.tendsto_nhds.2
  intro ε hε
  obtain ⟨N,hN⟩ := ((Metric.tendstoUniformly_iff.1 hU) (ε/3) (by positivity)).exists
  have hLocal : ∀ᶠ v in 𝓝 u, ∑ i ∈ Finset.range N, f i v = ∑ i ∈ Finset.range N, f i u := by
    filter_upwards [Filter.eventually_all.2 fun i : Fin N => eventually_dyadicTerm_eq hu i] with v hv
    exact Finset.sum_congr rfl fun i hi => hv ⟨i, Finset.mem_range.1 hi⟩
  filter_upwards [hLocal] with v hv
  change dist (independentMoment v) (independentMoment u) < ε
  have h1 : dist (independentMoment v) (∑ i ∈ Finset.range N, f i v) < ε/3 := hN v
  have h2 : dist (independentMoment u) (∑ i ∈ Finset.range N, f i u) < ε/3 := hN u
  rw [hv] at h1
  linarith [dist_triangle_right (independentMoment v) (independentMoment u)
    (∑ i ∈ Finset.range N, f i u)]

private lemma squash_sub_le (u v : ℝ) : |squash v - squash u| ≤ |v-u|/Real.pi := by
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := Real.arctan) (f' := fun x => 1/(1+x^2)) (s := Set.univ) (C := 1)
    (fun x _ => (Real.hasDerivAt_arctan x).hasDerivWithinAt)
    (fun x _ => by
      rw [Real.norm_of_nonneg (by positivity)]
      exact (div_le_iff₀ (by positivity)).2 (by nlinarith [sq_nonneg x]))
    (convex_univ : Convex ℝ (Set.univ : Set ℝ)) (Set.mem_univ u) (Set.mem_univ v)
  dsimp [squash]
  rw [show (1/2+Real.arctan v/Real.pi) - (1/2+Real.arctan u/Real.pi) =
    (Real.arctan v-Real.arctan u)/Real.pi by ring, abs_div, abs_of_pos Real.pi_pos]
  exact div_le_div_of_nonneg_right (by simpa only [Real.norm_eq_abs, one_mul] using h) Real.pi_pos.le

private lemma dyadic_floor_stable {x y e : ℝ} (hy : 0 ≤ y) (hx : 0 ≤ x) (hxy : |y-x| ≤ e)
    {k i : ℕ} (hik : i < k) (hgrid : ∀ j : ℤ, e < |x-(j:ℝ)/(2:ℝ)^k|) :
    ⌊(2:ℝ)^(i+1)*y⌋₊ = ⌊(2:ℝ)^(i+1)*x⌋₊ := by
  let a := (2:ℝ)^(i+1)
  let c : ℕ := 2^(k-(i+1))
  let n := ⌊a*x⌋₊
  have ha : 0 < a := by dsimp [a]; positivity
  have hc : 0 < (c:ℝ) := by dsimp [c]; positivity
  have hpow : (2:ℝ)^k = a*(c:ℝ) := by
    dsimp [a,c]
    push_cast
    rw [← pow_add, Nat.add_sub_of_le hik]
  have hnₗ : (n:ℝ)/a ≤ x := (div_le_iff₀ ha).2 (by
    simpa only [mul_comm x a] using Nat.floor_le (show 0 ≤ a*x by positivity))
  have hnᵣ : x < (n+1:ℝ)/a := (lt_div_iff₀ ha).2 (by
    simpa only [mul_comm x a] using Nat.lt_floor_add_one (a*x))
  have hₗ := hgrid ((n*c : ℕ) : ℤ)
  have hᵣ := hgrid (((n+1)*c : ℕ) : ℤ)
  push_cast at hₗ hᵣ
  rw [hpow, mul_div_mul_right _ _ hc.ne', abs_of_nonneg (sub_nonneg.2 hnₗ)] at hₗ
  rw [hpow, mul_div_mul_right _ _ hc.ne', abs_of_neg (sub_neg.2 hnᵣ)] at hᵣ
  change ⌊a*y⌋₊ = n
  apply (Nat.floor_eq_iff (by positivity)).2
  rw [mul_comm a y, ← div_le_iff₀ ha, ← lt_div_iff₀ ha]
  exact ⟨by linarith [(abs_le.1 hxy).1], by linarith [(abs_le.1 hxy).2]⟩

private lemma dyadicTail_le (k : ℕ) (x : ℝ) :
    (∑' i : ℕ, dyadicTerm (i+k) x) ≤
      2*(2:ℝ)^(-(Nat.factorial (binIndex (k+1) 0) : ℤ)) := by
  let b := binIndex (k+1) 0
  let B := (2:ℝ)^(-(Nat.factorial b:ℤ))
  have hsum : Summable (fun i : ℕ => B*(1/2:ℝ)^i) :=
    (summable_geometric_of_lt_one (by norm_num) (by norm_num)).mul_left B
  have hbound (i : ℕ) : dyadicTerm (i+k) x ≤ B*(1/2:ℝ)^i := by
    have hpow : i + 2^(k+1) ≤ (2:ℕ)^(i+k+1) := by
      induction i with
      | zero => simp
      | succ i ih =>
        rw [show i+1+k+1=i+k+1+1 by omega, pow_succ]
        have hp : 0 < (2:ℕ)^(i+k+1) := by positivity
        omega
    have hidx : i+b ≤ binIndex (i+k+1) ⌊(2:ℝ)^(i+k+1)*x⌋₊ := by
      unfold b binIndex
      simpa only [add_zero] using hpow.trans (Nat.le_add_right _ _)
    have hb : 0 < b := by
      dsimp [b, binIndex]
      positivity
    have hfact := (Nat.add_factorial_le_factorial_add i hb).trans (Nat.factorial_le hidx)
    have he : B*(1/2:ℝ)^i = (2:ℝ)^(-(i+Nat.factorial b:ℕ):ℤ) := by
      dsimp [B]
      rw [show (1/2:ℝ)^i = (2:ℝ)^(-(i:ℤ)) by simp [one_div, zpow_neg, inv_pow],
        ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
      congr 1
      push_cast
      ring
    rw [he]
    unfold dyadicTerm
    exact zpow_le_zpow_right₀ (by norm_num) (neg_le_neg (by exact_mod_cast hfact))
  have h := ((summable_nat_add_iff k).2 (summable_dyadicTerm x)).tsum_le_tsum hbound hsum
  have hg : (1 - (1/2 : ℝ))⁻¹ = 2 := by norm_num
  rw [tsum_mul_left, tsum_geometric_of_lt_one (by norm_num) (by norm_num), hg] at h
  simpa [B, b, mul_comm] using h

lemma code_envelope_pointwise (r : ℝ) (_hr : 0 < r) (_hr₁ : r ≤ 1) :
    Measurable (codeEnvelope r) ∧
    ∀ u, codeEnvelope r u ∈ Set.Icc 0 1 ∧
      ∀ v, |v-u| ≤ r → |independentMoment v - independentMoment u| ≤ codeEnvelope r u := by
  let k := oscLevel r
  let B := 2*(2:ℝ)^(-(Nat.factorial (binIndex (k+1) 0):ℤ))
  let S : Set ℝ := {u | ∀ j : ℤ, r/Real.pi < |squash u-(j:ℝ)/(2:ℝ)^k|}
  have hS : MeasurableSet S := by
    change MeasurableSet {u | ∀ j : ℤ, r/Real.pi < |squash u-(j:ℝ)/(2:ℝ)^k|}
    have he : {u | ∀ j : ℤ, r/Real.pi < |squash u-(j:ℝ)/(2:ℝ)^k|} =
      ⋂ j : ℤ, {u | r/Real.pi < |squash u-(j:ℝ)/(2:ℝ)^k|} := by ext u; simp
    rw [he]
    exact MeasurableSet.iInter fun j => measurableSet_lt measurable_const
      (continuous_squash.measurable.sub_const _).abs
  have hB : B ∈ Set.Icc 0 1 := by
    refine ⟨by dsimp [B]; positivity, ?_⟩
    have hf := Nat.factorial_pos (binIndex (k+1) 0)
    have hf' : (1:ℤ) ≤ (Nat.factorial (binIndex (k+1) 0):ℤ) := by exact_mod_cast hf
    have hpow : (2:ℝ)^(-(Nat.factorial (binIndex (k+1) 0):ℤ)) ≤ (2:ℝ)^(-1:ℤ) :=
      zpow_le_zpow_right₀ (by norm_num) (neg_le_neg hf')
    dsimp [B]
    exact (mul_le_mul_of_nonneg_left hpow (by norm_num)).trans (by norm_num)
  have he : codeEnvelope r = S.piecewise (fun _ => B) (fun _ => 1) := rfl
  rw [he]
  refine ⟨measurable_const.piecewise hS measurable_const, fun u => ?_⟩
  by_cases hu : u ∈ S
  · rw [Set.piecewise_eq_of_mem S _ _ hu]
    refine ⟨hB, fun v hv => ?_⟩
    have hclose := (squash_sub_le u v).trans (div_le_div_of_nonneg_right hv Real.pi_pos.le)
    have hf : (∑ i ∈ Finset.range k, dyadicTerm i (squash v)) =
        ∑ i ∈ Finset.range k, dyadicTerm i (squash u) := by
      apply Finset.sum_congr rfl
      intro i hi
      unfold dyadicTerm
      rw [dyadic_floor_stable (squash_open v).1.le (squash_open u).1.le hclose (Finset.mem_range.1 hi) hu]
    unfold independentMoment dyadicCode
    rw [← (summable_dyadicTerm (squash u)).sum_add_tsum_nat_add k,
      ← (summable_dyadicTerm (squash v)).sum_add_tsum_nat_add k, hf]
    have h₁ := dyadicTail_le k (squash u)
    have h₂ := dyadicTail_le k (squash v)
    have hn₁ : 0 ≤ ∑' i : ℕ, dyadicTerm (i+k) (squash u) := tsum_nonneg fun _ => dyadicTerm_nonneg _ _
    have hn₂ : 0 ≤ ∑' i : ℕ, dyadicTerm (i+k) (squash v) := tsum_nonneg fun _ => dyadicTerm_nonneg _ _
    exact abs_le.2 ⟨by linarith [show _ ≤ B from h₁], by linarith [show _ ≤ B from h₂]⟩
  · rw [Set.piecewise_eq_of_notMem S _ _ hu]
    refine ⟨⟨zero_le_one,le_rfl⟩, fun v _ => abs_le.2 ⟨?_, ?_⟩⟩
    · linarith [(code_bounded v).1, (code_bounded u).2]
    · linarith [(code_bounded v).2, (code_bounded u).1]

private lemma normal_density_le_arctan_deriv (u : ℝ) :
    gaussianPDFReal 0 1 u ≤ 2 * ((1 / (1 + u^2)) / Real.pi) := by
  let t := u^2/2
  have ht : 0 ≤ t := by
    dsimp [t]
    positivity
  have hq := Real.quadratic_le_exp_of_nonneg ht
  have hP : 1+u^2 ≤ (3/2:ℝ)*Real.exp t := by
    have hu : u^2 = 2*t := by
      dsimp [t]
      ring
    rw [hu]
    nlinarith [sq_nonneg (t-1)]
  have hE : Real.exp (-t) * (1+u^2) ≤ 3/2 := by
    refine (mul_le_mul_of_nonneg_left hP (Real.exp_pos _).le).trans_eq ?_
    rw [mul_left_comm, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
  let s := Real.sqrt (2*Real.pi)
  have hs : 0 < s := Real.sqrt_pos.2 (by positivity)
  have hsq : s^2 = 2*Real.pi := Real.sq_sqrt (by positivity)
  have hsp : s ≤ 8/3 := by
    by_contra H
    have hz : 8/3 < s := not_le.1 H
    have hm : (8/3:ℝ)^2 ≤ s^2 := pow_le_pow_left₀ (by norm_num) hz.le 2
    linarith [Real.pi_lt_d2]
  have he : Real.pi / s = s/2 := (div_eq_iff hs.ne').2 (by nlinarith [hsq])
  have hπ : Real.pi / s ≤ 4/3 := by
    rw [he]
    linarith
  rw [gaussianPDFReal]
  simp only [NNReal.coe_one, mul_one, sub_zero]
  rw [show -(u^2) / 2 = -t by
    dsimp [t]
    ring]
  change s⁻¹ * Real.exp (-t) ≤ _
  simp only [div_div, ← mul_div_assoc, mul_one]
  refine (le_div_iff₀ (by positivity)).2 ?_
  calc
    s⁻¹ * Real.exp (-t) * ((1+u^2)*Real.pi) =
        (Real.exp (-t) * (1+u^2)) * (Real.pi/s) := by ring
    _ ≤ (3/2:ℝ)*(4/3) := mul_le_mul hE hπ (by positivity) (by norm_num)
    _ = _ := by norm_num

/-- The law of the squashed Gaussian has Borel set masses at most twice Lebesgue measure. -/
private lemma gaussianReal_preimage_arctan_le (B : Set ℝ) (hB : MeasurableSet B) :
    gaussianReal 0 1 ((fun x : ℝ => 1/2 + Real.arctan x / Real.pi) ⁻¹' B) ≤ 2 * volume B := by
  let f (x : ℝ) := 1/2 + Real.arctan x/Real.pi
  let D (x : ℝ) := (1/(1+x^2))/Real.pi
  let S := f ⁻¹' B
  have hf : Continuous f := continuous_const.add (Real.continuous_arctan.div_const _)
  have hf' : ∀ x, HasDerivAt f (D x) x := fun x =>
    ((Real.hasDerivAt_arctan x).div_const _).const_add _
  have hs : StrictMono f := fun a b h => by
    unfold f
    linarith [((div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.arctan_strictMono h))]
  have hS : MeasurableSet S := hB.preimage hf.measurable
  have hJ : volume (f '' S) = ∫⁻ x in S, ENNReal.ofReal |D x| := by
    simpa only [mul_one, lintegral_const, Measure.restrict_apply_univ, one_mul] using
      lintegral_image_eq_lintegral_abs_deriv_mul hS (fun x _ => (hf' x).hasDerivWithinAt) hs.injective.injOn (fun _ => 1)
  change gaussianReal 0 1 S ≤ _
  rw [gaussianReal_apply _ one_ne_zero]
  calc
    _ ≤ ∫⁻ x in S, 2 * ENNReal.ofReal |D x| := by
      apply lintegral_mono
      intro x
      change gaussianPDF 0 1 x ≤ 2 * ENNReal.ofReal |D x|
      rw [show (2:ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by norm_num)]
      exact ENNReal.ofReal_le_ofReal ((normal_density_le_arctan_deriv x).trans
        (mul_le_mul_of_nonneg_left (le_abs_self (D x)) (by norm_num)))
    _ = 2 * volume (f '' S) := by rw [lintegral_const_mul' _ _ (by norm_num), hJ]
    _ ≤ 2 * volume B :=
      mul_le_mul_right (measure_mono (μ := (volume : Measure ℝ)) (Set.image_preimage_subset f B)) 2


private lemma oscLevel_mass_factor (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) :
    r * (2 : ℝ) ^ oscLevel r ≤ Real.sqrt r + r := by
  let x := Real.logb 2 (1/r)/2
  by_cases hx : 1 ≤ x
  · have hk : oscLevel r = ⌊x⌋₊ := by
      unfold oscLevel
      exact max_eq_right (Nat.le_floor (n := 1) (by simpa [x] using hx))
    have hpow : (2 : ℝ) ^ oscLevel r ≤ Real.sqrt (1/r) := by
      rw [hk, ← Real.rpow_natCast]
      calc
        _ ≤ (2 : ℝ) ^ x := Real.rpow_le_rpow_of_exponent_le (by norm_num) (Nat.floor_le (by linarith))
        _ = Real.sqrt (1/r) := by
          have hx' : x = Real.logb 2 (1/r) * (1/2) := by
            dsimp [x]
            ring
          rw [Real.sqrt_eq_rpow, hx',
            Real.rpow_mul (by norm_num : (0:ℝ) ≤ 2),
            Real.rpow_logb (by norm_num) (by norm_num) (by positivity)]
    have he : r * Real.sqrt (1/r) = Real.sqrt r := by
      rw [Real.sqrt_div (by norm_num : (0:ℝ) ≤ 1), Real.sqrt_one, mul_one_div]
      exact (div_eq_iff (Real.sqrt_pos.2 hr).ne').2 (by
        rw [← sq, Real.sq_sqrt hr.le])
    exact ((mul_le_mul_of_nonneg_left hpow hr.le).trans_eq he).trans (le_add_of_nonneg_right hr.le)
  · have hk : oscLevel r = 1 := by
      unfold oscLevel
      rw [show Nat.floor (Real.logb 2 (1/r)/2) = 0 from Nat.floor_eq_zero.2 (lt_of_not_ge hx)]
      rfl
    rw [hk, pow_one]
    have hs : Real.sqrt r ≤ 1 := by simpa using Real.sqrt_le_sqrt hr₁
    nlinarith [Real.sq_sqrt hr.le, mul_nonneg (Real.sqrt_nonneg r) (sub_nonneg.2 hs)]

/-- The endpoints contribute half intervals, so the count is the number of bins. -/
private lemma gaussian_bad_grid (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) :
    (gaussianReal 0 1).real
      {u | ¬ ∀ v : ℤ, r / Real.pi < |squash u - (v:ℝ)/(2:ℝ)^(oscLevel r)|} ≤
      (4/Real.pi) * (Real.sqrt r+r) := by
  let d : ℕ := 2 ^ oscLevel r
  let e := r / Real.pi
  have hd : 0 < d := by
    dsimp [d]
    positivity
  have he : 0 ≤ e := div_nonneg hr.le Real.pi_pos.le
  let band (i : Fin (d-1)) : Set ℝ :=
    Set.Icc (((i.val+1:ℕ):ℝ)/d-e) (((i.val+1:ℕ):ℝ)/d+e)
  let B := (Set.Icc 0 e ∪ Set.Icc (1-e) 1) ∪ ⋃ i, band i
  have hm : MeasurableSet B :=
    (measurableSet_Icc.union measurableSet_Icc).union (MeasurableSet.iUnion fun _ => measurableSet_Icc)
  have hsub : {u | ¬ ∀ v : ℤ, e < |squash u - (v:ℝ)/(2:ℝ)^(oscLevel r)|} ⊆ squash ⁻¹' B := by
    intro u hu
    obtain ⟨v, hv⟩ := not_forall.mp hu
    have h : |squash u - (v:ℝ)/(d:ℝ)| ≤ e := by
      change ¬ e < _ at hv
      simpa [d] using not_lt.mp hv
    obtain ⟨hl, hu'⟩ := abs_le.mp h
    obtain ⟨hx0, hx1⟩ := squash_open u
    change squash u ∈ B
    by_cases hv0 : v ≤ 0
    · have hz : (v:ℝ)/(d:ℝ) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by exact_mod_cast hv0) (by positivity)
      exact Or.inl (Or.inl ⟨hx0.le, by linarith⟩)
    by_cases hv1 : (d:ℤ) ≤ v
    · have hz : 1 ≤ (v:ℝ)/(d:ℝ) := (one_le_div (by exact_mod_cast hd)).2 (by exact_mod_cast hv1)
      exact Or.inl (Or.inr ⟨by linarith, hx1.le⟩)
    have hvcast : (v.toNat:ℤ) = v := Int.toNat_of_nonneg (by omega)
    have hvnat : 0 < v.toNat := by omega
    have hvd : v.toNat < d := by omega
    let i : Fin (d-1) := ⟨v.toNat-1, by omega⟩
    have hcast : ((i.val+1:ℕ):ℝ) = (v:ℝ) := by
      have hh : i.val + 1 = v.toNat := by
        dsimp [i]
        omega
      rw [hh]
      exact_mod_cast hvcast
    apply Or.inr
    refine Set.mem_iUnion.2 ⟨i, ?_⟩
    unfold band
    rw [hcast]
    exact ⟨by linarith, by linarith⟩
  have hband (i : Fin (d-1)) : volume (band i) = ENNReal.ofReal (2*e) := by
    unfold band
    rw [Real.volume_Icc]
    congr 1
    ring
  have hB : volume B ≤ ENNReal.ofReal (2*e*(d:ℝ)) := by
    calc
      _ ≤ volume (Set.Icc 0 e) + volume (Set.Icc (1-e) 1) + ∑' i, volume (band i) :=
        (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) (measure_iUnion_le _))
      _ = _ := by
        simp only [Real.volume_Icc, sub_zero, sub_sub_cancel, hband, tsum_fintype,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        rw [← ENNReal.ofReal_natCast (d-1), ← ENNReal.ofReal_mul (Nat.cast_nonneg _),
          ← ENNReal.ofReal_add he he, ← ENNReal.ofReal_add (add_nonneg he he) (by positivity),
          Nat.cast_sub (by omega : 1 ≤ d), Nat.cast_one]
        congr 1
        ring
  have hmass : gaussianReal 0 1
      {u | ¬ ∀ v : ℤ, e < |squash u - (v:ℝ)/(2:ℝ)^(oscLevel r)|} ≤ ENNReal.ofReal (4*e*d) := by
    calc
      _ ≤ gaussianReal 0 1 (squash ⁻¹' B) := measure_mono hsub
      _ ≤ 2 * volume B := gaussianReal_preimage_arctan_le B hm
      _ ≤ 2 * ENNReal.ofReal (2*e*d) := by gcongr
      _ = _ := by
        rw [show (2:ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by norm_num)]
        congr 1
        ring
  have hf := (ENNReal.toReal_le_toReal (measure_ne_top _ _) ENNReal.ofReal_ne_top).2 hmass
  rw [ENNReal.toReal_ofReal (by positivity)] at hf
  refine hf.trans ?_
  change 4 * (r/Real.pi) * ((2 ^ oscLevel r : ℕ):ℝ) ≤ _
  push_cast
  rw [show 4 * (r/Real.pi) * (2:ℝ)^oscLevel r = (4/Real.pi)*(r*(2:ℝ)^oscLevel r) by ring]
  exact mul_le_mul_of_nonneg_left (oscLevel_mass_factor r hr hr₁) (by positivity)

lemma code_envelope_gaussian (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) (q : ℝ) (hq : 1 ≤ q) :
    (∫ u, (codeEnvelope r u) ^ q ∂gaussianReal 0 1) ≤
      2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ))
        + (4 / Real.pi) * (Real.sqrt r + r) := by
  let B : Set ℝ := {u | ¬ ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|}
  let a := (Nat.factorial (binIndex (oscLevel r+1) 0) : ℤ)
  let c := 2*(2:ℝ)^(-a)
  have hm : MeasurableSet B := by
    have h : {u | ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|} =
        ⋂ v : ℤ, {u | r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|} := by
      ext u
      simp
    change MeasurableSet ({u | ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|} : Set ℝ)ᶜ
    rw [h]
    exact (MeasurableSet.iInter fun v => measurableSet_lt measurable_const (continuous_squash.measurable.sub_const _).abs).compl
  have hpt (u : ℝ) : (codeEnvelope r u)^q ≤ c^q + B.indicator (fun _ => (1:ℝ)) u := by
    classical
    by_cases hu : u ∈ B
    · have hbad : ¬ ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r| := hu
      rw [Set.indicator_of_mem hu]
      simp only [codeEnvelope, if_neg hbad, Real.one_rpow]
      exact le_add_of_nonneg_left (by positivity)
    · have hgood : ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r| := not_not.mp hu
      rw [Set.indicator_of_notMem hu, add_zero]
      simp [codeEnvelope, hgood, c, a]
  have hi : Integrable (fun u => (codeEnvelope r u)^q) (gaussianReal 0 1) := by
    have he := code_envelope_pointwise r hr hr₁
    have hm' := (Real.continuous_rpow_const (zero_le_one.trans hq)).measurable.comp he.1
    refine (integrable_const 1).mono' hm'.aestronglyMeasurable (ae_of_all _ fun u => ?_)
    have hu := (he.2 u).1
    rw [Real.norm_of_nonneg (Real.rpow_nonneg hu.1 q)]
    simpa only [Real.one_rpow] using Real.rpow_le_rpow hu.1 hu.2 (le_trans zero_le_one hq)
  calc
    _ ≤ ∫ u, c^q + B.indicator (fun _ => (1:ℝ)) u ∂gaussianReal 0 1 :=
      integral_mono hi ((integrable_const _).add ((integrable_const _).indicator hm)) hpt
    _ = c^q + (gaussianReal 0 1).real B := by
      rw [integral_add (integrable_const _) ((integrable_const _).indicator hm), integral_const,
        probReal_univ, one_smul, integral_indicator_const 1 hm, smul_eq_mul, mul_one]
    _ ≤ _ := by
      have hc : c^q = 2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ)) := by
        dsimp [c, a]
        rw [Real.mul_rpow (by norm_num) (by positivity), ← Real.rpow_intCast,
          ← Real.rpow_mul (by norm_num : (0:ℝ) ≤ 2)]
        push_cast
        ring_nf
      rw [hc]
      exact add_le_add le_rfl (gaussian_bad_grid r hr hr₁)

lemma code_oscillation : CodeOscillation :=
  ⟨code_borel, code_bounded, code_continuous_off_dyadics, fun r hr hr₁ =>
    ⟨(code_envelope_pointwise r hr hr₁).1, (code_envelope_pointwise r hr hr₁).2,
      code_envelope_gaussian r hr hr₁⟩⟩

/-- The code is an (H2)(b) observable of a coordinate with the identity population surrogate. -/
def CodeH2b : Prop :=
  H2b ((gaussianReal 0 1).map (fun z (_ : Fin 1) => z))
    (ContinuousLinearMap.id ℝ (Row 1)) (0 : Row 0)
    (fun x => independentMoment (x.1.2 0))

lemma code_h2b (h : CodeOscillation) : CodeH2b := by
  let f : ℝ → Row 1 := fun z _ => z
  let ν := (gaussianReal 0 1).map f
  let D : ℝ → Row 1 → ℝ := fun r u => codeEnvelope r (u 0)
  have hf : Measurable f := measurable_pi_iff.2 fun _ => measurable_id
  letI : IsProbabilityMeasure ν :=
    (Measure.isProbabilityMeasure_map_iff hf.aemeasurable).2 inferInstance
  have hDm (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) : Measurable (D r) :=
    ((h.2.2.2 r hr hr₁).1).comp (measurable_pi_apply _)
  have hDb (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) (u : Row 1) : D r u ∈ Set.Icc 0 1 :=
    ((h.2.2.2 r hr hr₁).2.1 (u 0)).1
  have hDi (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) : Integrable (D r) ν :=
    (integrable_const 1).mono' (hDm r hr hr₁).aestronglyMeasurable (ae_of_all _ fun u => by
      rw [Real.norm_of_nonneg (hDb r hr hr₁ u).1]
      exact (hDb r hr hr₁ u).2)
  have hvan : Tendsto (fun r => ∫ u, D r u ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    let F := 𝓝[Set.Ioi (0:ℝ)] 0
    have hp : ∀ᶠ r : ℝ in F, 0 < r := self_mem_nhdsWithin
    have hp₁ : ∀ᶠ r : ℝ in F, r ≤ 1 := nhdsWithin_le_nhds (Iic_mem_nhds one_pos)
    have hInv : Tendsto (fun r : ℝ => 1/r) F atTop := by simpa [one_div] using tendsto_inv_nhdsGT_zero
    have hLog := (Real.tendsto_logb_atTop (by norm_num : 1 < (2 : ℝ))).comp hInv
    have hLog' : Tendsto (fun r : ℝ => Real.logb 2 (1/r)/2) F atTop := hLog.atTop_div_const (by norm_num)
    have hlevel : Tendsto (fun r => oscLevel r + 1) F atTop := by
      refine tendsto_atTop.2 fun n => ?_
      filter_upwards [(tendsto_nat_floor_atTop.comp hLog').eventually (eventually_ge_atTop n)] with r hr
      exact hr.trans ((le_max_right _ _).trans (Nat.le_succ _))
    have hl := (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2)
      (by norm_num)).comp hlevel
    have hs : Tendsto (fun r : ℝ => Real.sqrt r + r) F (𝓝 0) := by
      simpa using (((Real.continuous_sqrt.tendsto 0).add tendsto_id).mono_left nhdsWithin_le_nhds)
    have hdecay : Tendsto (fun r : ℝ => 2*(1/2:ℝ)^(oscLevel r+1) + (4/Real.pi)*(Real.sqrt r+r))
        F (𝓝 0) := by
      simpa using (hl.const_mul 2).add (hs.const_mul (4/Real.pi))
    apply squeeze_zero' _ _ hdecay
    · filter_upwards [hp,hp₁] with r hr hr₁
      exact integral_nonneg fun u => (hDb r hr hr₁ u).1
    · filter_upwards [hp,hp₁] with r hr hr₁
      rw [integral_map hf.aemeasurable (hDm r hr hr₁).aestronglyMeasurable]
      have h := (h.2.2.2 r hr hr₁).2.2 1 le_rfl
      simp only [Real.rpow_one] at h
      have hFact : oscLevel r + 1 ≤ Nat.factorial (binIndex (oscLevel r+1) 0) :=
        ((show oscLevel r + 1 < (2:ℕ)^(oscLevel r+1) from Nat.lt_pow_self (by norm_num)).le.trans
          (Nat.le_add_right _ _)).trans (Nat.self_le_factorial _)
      have hm : (2:ℝ)^(-1 * (Nat.factorial (binIndex (oscLevel r+1) 0) : ℝ)) ≤
          (1/2:ℝ)^(oscLevel r+1) := by
        rw [show (1/2:ℝ)^(oscLevel r+1) = (2:ℝ)^(-((oscLevel r+1:ℕ):ℝ)) by
          rw [Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2), Real.rpow_natCast, one_div, inv_pow]]
        rw [neg_one_mul]
        exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (neg_le_neg (by exact_mod_cast hFact))
      exact h.trans (add_le_add_left (mul_le_mul_of_nonneg_left hm (by norm_num : (0:ℝ) ≤ 2)) _)
  have hE : Envelope ν 1 D := ⟨one_pos, ⟨1, 0, fun r hr hr₁ =>
    ⟨hDm r hr hr₁, fun u => ⟨(hDb r hr hr₁ u).1, by simpa using (hDb r hr hr₁ u).2⟩⟩⟩,
    hDi, hvan⟩
  refine ⟨1, 1, 0, ∅, D, h.1.comp ((measurable_pi_apply 0).comp
    (measurable_snd.comp measurable_fst)), hE, MeasurableSet.empty, measure_empty, ?_, ?_⟩
  · intro u v t ht
    simpa only [abs_of_nonneg (h.2.1 (v 0)).1, pow_zero, mul_one] using (h.2.1 (v 0)).2
  · intro r hr hr₁ u hu v t hv ht
    refine ((h.2.2.2 r hr hr₁).2.1 (u 0)).2 (v 0) ?_
    change ‖v-u‖ ≤ r at hv
    exact (by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (v-u) 0 : _ ≤ ‖v-u‖).trans hv

private abbrev UnitPoint := Set.Ioo (0 : ℝ) 1

private def codeAddress (x : UnitPoint) (j : ℕ) : ℕ :=
  binIndex (j+1) ⌊(2 : ℝ)^(j+1) * x.val⌋₊

private lemma address_bounds (x : UnitPoint) (j : ℕ) :
    (2:ℕ)^(j+1) ≤ codeAddress x j ∧ codeAddress x j < (2:ℕ)^(j+2) := by
  have ht : (0:ℝ) < 2^(j+1) := by positivity
  have hx : 0 ≤ (2:ℝ)^(j+1) * x.val := mul_nonneg ht.le x.property.1.le
  have hf : ⌊(2:ℝ)^(j+1) * x.val⌋₊ < (2:ℕ)^(j+1) := by
    apply (Nat.floor_lt hx).2
    push_cast
    exact (mul_lt_mul_of_pos_left x.property.2 ht).trans_eq (mul_one _)
  unfold codeAddress binIndex
  rw [show j+2 = (j+1)+1 by omega, pow_succ]
  omega

private lemma address_level {x y : UnitPoint} {i j : ℕ} (h : codeAddress x i = codeAddress y j) :
    i = j := by
  have hlt {a b : UnitPoint} {k l : ℕ} (hkl : k < l) : codeAddress a k < codeAddress b l :=
    (address_bounds a k).2.trans_le ((Nat.pow_le_pow_right (by decide : 0 < (2:ℕ))
      (show k+2 ≤ l+1 by omega)).trans (address_bounds b l).1)
  rcases lt_trichotomy i j with hij | he | hji
  · exact ((hlt (a := x) (b := y) hij).ne h).elim
  · exact he
  · exact ((hlt (a := y) (b := x) hji).ne h.symm).elim

private lemma eventually_address_ne {x y : UnitPoint} (h : x ≠ y) :
    ∀ᶠ j in atTop, codeAddress x j ≠ codeAddress y j := by
  have hn : x.val ≠ y.val := fun he => h (Subtype.ext he)
  have hδ : 0 < |x.val-y.val| := abs_pos.mpr (sub_ne_zero.mpr hn)
  have hT : Tendsto (fun j : ℕ => (2:ℝ)^(j+1)) atTop atTop :=
    (tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1:ℝ) < 2)).comp (tendsto_add_atTop_nat 1)
  filter_upwards [(hT.atTop_mul_const hδ).eventually_gt_atTop 1] with j hj he
  let T : ℝ := (2:ℝ)^(j+1)
  have hT₀ : 0 ≤ T := by
    dsimp [T]
    positivity
  have h₁ := Nat.floor_le (mul_nonneg hT₀ x.property.1.le)
  have h₂ := Nat.floor_le (mul_nonneg hT₀ y.property.1.le)
  have h₃ := Nat.lt_floor_add_one (T*x.val)
  have h₄ := Nat.lt_floor_add_one (T*y.val)
  have he' : ⌊T*x.val⌋₊ = ⌊T*y.val⌋₊ := by
    change binIndex (j+1) ⌊T*x.val⌋₊ = binIndex (j+1) ⌊T*y.val⌋₊ at he
    unfold binIndex at he
    omega
  rw [he'] at h₁ h₃
  have hsmall : |T*x.val - T*y.val| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
  rw [← mul_sub, abs_mul, abs_of_nonneg hT₀] at hsmall
  exact (not_lt_of_ge hsmall) hj

private def activeWeight (x : UnitPoint) (m : ℕ) : ℝ :=
  if m ∈ Set.range (codeAddress x) then factorialWeight m else 0

private lemma activeWeight_nonneg (x : UnitPoint) (m : ℕ) : 0 ≤ activeWeight x m := by
  unfold activeWeight
  split_ifs
  · exact (factorialWeight_pos m).le
  · exact le_rfl

private lemma summable_activeWeight (x : UnitPoint) : Summable (activeWeight x) := by
  refine summable_factorialWeight.of_nonneg_of_le (activeWeight_nonneg x) fun m => ?_
  unfold activeWeight
  split_ifs
  · exact le_rfl
  · exact (factorialWeight_pos m).le

private lemma activeWeight_sum (x : UnitPoint) :
    (∑' m, activeWeight x m) = dyadicCode x.val := by
  have hi : Function.Injective (codeAddress x) := fun _ _ h => address_level h
  have hs : Function.support (activeWeight x) ⊆ Set.range (codeAddress x) := by
    intro m hm
    by_contra he
    exact hm (by simp [activeWeight, he])
  rw [← hi.tsum_eq hs]
  unfold dyadicCode
  refine tsum_congr fun i => ?_
  have hi' : codeAddress x i ∈ Set.range (codeAddress x) := Set.mem_range_self i
  rw [activeWeight, ite_eq_left hi']
  rfl

private lemma integer_code_relation (s : Finset UnitPoint) (c : UnitPoint → ℤ)
    (hz : ∑ x ∈ s, (c x : ℝ) * dyadicCode x.val = 0) : ∀ x ∈ s, c x = 0 := by
  let digit (m : ℕ) : ℤ := ∑ y ∈ s, if m ∈ Set.range (codeAddress y) then c y else 0
  let B : ℝ := ∑ y ∈ s, |(c y : ℝ)|
  have hB : 0 ≤ B := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hb (m : ℕ) : |(digit m : ℝ)| ≤ B := by
    simp only [digit, Int.cast_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun y _ => ?_)
    split_ifs
    · exact le_rfl
    · simpa only [Int.cast_zero, abs_zero] using abs_nonneg (c y : ℝ)
  have hterm (m : ℕ) :
      (digit m : ℝ) * factorialWeight m = ∑ y ∈ s, (c y : ℝ) * activeWeight y m := by
    simp only [digit, Int.cast_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun y _ => ?_
    unfold activeWeight
    split_ifs <;> simp
  have hsum : (∑' m, (digit m : ℝ) * factorialWeight m) = 0 := by
    simp_rw [hterm]
    rw [Summable.tsum_finsetSum (fun y _ => (summable_activeWeight y).mul_left (c y : ℝ))]
    simp_rw [tsum_mul_left, activeWeight_sum]
    exact hz
  obtain ⟨N, hN⟩ := eventually_atTop.1 (factorial_digits_eventually_zero digit hB hb hsum)
  intro x hx
  obtain ⟨i, hi⟩ := eventually_atTop.1 (eventually_all.2 fun y : s =>
    show ∀ᶠ j in atTop, y.val ≠ x → codeAddress y.val j ≠ codeAddress x j from by
      by_cases he : y.val = x
      · exact Eventually.of_forall fun _ h => (h he).elim
      · exact (eventually_address_ne he).mono fun _ hn _ => hn)
  let k := max N i
  have hkN : N ≤ codeAddress x k := by
    have hb := (address_bounds x k).1
    have hpow : k+1 < (2:ℕ)^(k+1) := Nat.lt_pow_self (by decide)
    exact (le_max_left _ _).trans ((le_of_lt (by omega : k < 2^(k+1))).trans hb)
  have hzero := hN _ hkN
  have hcoeff : digit (codeAddress x k) = c x := by
    unfold digit
    rw [Finset.sum_eq_single x]
    · simp [Set.mem_range_self]
    · intro y hy hyx
      have hne : codeAddress x k ∉ Set.range (codeAddress y) := by
        rintro ⟨j, hj⟩
        have he : j = k := address_level hj
        subst j
        exact (hi k (le_max_right _ _) ⟨y, hy⟩ hyx) hj
      simp [hne]
    · exact fun hn => (hn hx).elim
  exact hcoeff.symm.trans hzero

/-- Q-linear independence of the factorial-spaced code on the open unit interval. -/
def CodeIndependent : Prop := LinearIndependent ℚ (fun x : Set.Ioo (0 : ℝ) 1 => dyadicCode x.val)

lemma code_independent : CodeIndependent := by
  unfold CodeIndependent
  rw [linearIndependent_iff']
  intro s g hg x hx
  let D : ℕ := ∏ y ∈ s, (g y).den
  let c (y : UnitPoint) : ℤ := ((D / (g y).den : ℕ) : ℤ) * (g y).num
  have hD : 0 < D := Finset.prod_pos fun y _ => (g y).den_pos
  have hcoef (y) (hy : y ∈ s) : (c y:ℝ) = (D:ℝ) * (g y:ℝ) := by
    have hdiv : (g y).den ∣ D := Finset.dvd_prod_of_mem (fun i => (g i).den) hy
    have hmul : ((D / (g y).den : ℕ):ℝ) * ((g y).den:ℝ) = D := by
      exact_mod_cast Nat.div_mul_cancel hdiv
    have hd : ((g y).den : ℝ) ≠ 0 := by exact_mod_cast (g y).den_pos.ne'
    have he : ((D / (g y).den : ℕ):ℝ) = (D:ℝ) / ((g y).den:ℝ) := (eq_div_iff hd).2 hmul
    simp only [c, Int.cast_mul, Int.cast_natCast, he, Rat.cast_def]
    ring
  have hz : (∑ y ∈ s, (c y:ℝ) * dyadicCode y.val) = 0 := by
    calc
      _ = (D:ℝ) * ∑ y ∈ s, (g y:ℝ) * dyadicCode y.val := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun y hy => by rw [hcoef y hy, mul_assoc]
      _ = 0 := by
        simp only [Rat.smul_def] at hg
        rw [hg, mul_zero]
  have ha := integer_code_relation s c hz x hx
  have hr : (D:ℝ) * (g x:ℝ) = 0 := by rw [← hcoef x hx, ha, Int.cast_zero]
  have hDx : (D:ℝ) ≠ 0 := by exact_mod_cast hD.ne'
  exact_mod_cast (mul_eq_zero.mp hr).resolve_left hDx

end TensorEngine.BorelFeedback
