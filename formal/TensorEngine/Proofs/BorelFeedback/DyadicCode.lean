-- owner: S-G5sq
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Probability.Distributions.Gaussian.Basic
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.Analysis.Normed.Group.FunctionSeries
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.BorelFeedback.Envelope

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

lemma code_borel : Measurable independentMoment := by
  have h : Measurable dyadicCode := by
    apply measurable_of_tendsto_metrizable (f := fun N x => ∑ i ∈ Finset.range N, dyadicTerm i x)
    · intro N
      exact Finset.measurable_sum _ fun i _ => measurable_dyadicTerm i
    · exact tendsto_pi_nhds.2 fun x => (summable_dyadicTerm x).hasSum.tendsto_sum_nat
  exact h.comp continuous_squash.measurable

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
  have h := norm_image_sub_le_of_norm_hasDerivWithin_le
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
    have hfact := (Nat.add_factorial_le_factorial_add i (by positivity : 1 ≤ b)).trans
      (Nat.factorial_le hidx)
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
  rw [tsum_mul_left, tsum_geometric_of_lt_one (by norm_num) (by norm_num)] at h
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

lemma code_envelope_gaussian (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) (q : ℝ) (hq : 1 ≤ q) :
    (∫ u, (codeEnvelope r u) ^ q ∂gaussianReal 0 1) ≤
      2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ))
        + (4 / Real.pi) * (Real.sqrt r + r) := by
  sorry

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

/-- Q-linear independence of the factorial-spaced code on the open unit interval. -/
def CodeIndependent : Prop := LinearIndependent ℚ (fun x : Set.Ioo (0 : ℝ) 1 => dyadicCode x.val)

lemma code_independent : CodeIndependent := by
  sorry

end TensorEngine.BorelFeedback
