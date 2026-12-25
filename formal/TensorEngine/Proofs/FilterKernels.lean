/- Proofs for `tensor_engine/claims/filter_kernels.py`: the l1 distance of two geometric EMA kernels and the clock
   transfer of an EMA beta (gap transfer against power transfer). -/
import TensorEngine.Generated.FilterKernels
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Exponential
import TensorEngine.Proofs.Schedules
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import Mathlib.Probability.Distributions.Uniform
import Mathlib.Probability.Independence.Basic

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- Gaps g ≤ g': the kernels cross once, and the l1 distance is at most 2 (g' - g) / g. -/
lemma kernel_l1_ordered {g g' : ℝ} (n : ℕ) (hg : 0 < g) (hgg : g ≤ g') (hg' : g' ≤ 1) :
    ∑ j ∈ Finset.range n, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤ 2 * (g' - g) / g := by
  have hb : 0 ≤ 1 - g' := by linarith
  have hab : 1 - g' ≤ 1 - g := by linarith
  have hterm : ∀ j : ℕ, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤
      (g' - g) * (1 - g) ^ j + g' * ((1 - g) ^ j - (1 - g') ^ j) := fun j => by
    have h1 : (1 - g') ^ j ≤ (1 - g) ^ j := pow_le_pow_left₀ hb hab j
    have h2 : 0 ≤ (1 - g') ^ j := pow_nonneg hb j
    have h3 : 0 ≤ (1 - g) ^ j := pow_nonneg (by linarith) j
    rw [abs_le]
    constructor <;> nlinarith [mul_nonneg (sub_nonneg.2 hgg) h3, mul_nonneg (by linarith : 0 ≤ g') (sub_nonneg.2 h1)]
  refine (Finset.sum_le_sum fun j _ => hterm j).trans ?_
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_sub_distrib, geom_sum_eq (by linarith : 1 - g ≠ 1), geom_sum_eq (by linarith : 1 - g' ≠ 1)]
  have hg'0 : 0 < g' := hg.trans_le hgg
  have han : (1 - g) ^ n ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have hbn : (1 - g') ^ n ≤ (1 - g) ^ n := pow_le_pow_left₀ hb hab n
  have hbn0 : 0 ≤ (1 - g') ^ n := pow_nonneg hb n
  have e1 : ((1 - g) ^ n - 1) / (1 - g - 1) = (1 - (1 - g) ^ n) / g := by
    rw [show 1 - g - 1 = -g by ring, ← neg_div_neg_eq]; ring_nf
  have e2 : ((1 - g') ^ n - 1) / (1 - g' - 1) = (1 - (1 - g') ^ n) / g' := by
    rw [show 1 - g' - 1 = -g' by ring, ← neg_div_neg_eq]; ring_nf
  rw [e1, e2]
  have key : g' * ((1 - (1 - g) ^ n) / g - (1 - (1 - g') ^ n) / g') ≤ (g' - g) / g := by
    have : g' * ((1 - (1 - g) ^ n) / g - (1 - (1 - g') ^ n) / g') =
        (g' * (1 - (1 - g) ^ n) - g * (1 - (1 - g') ^ n)) / g := by field_simp
    rw [this]
    apply div_le_div_of_nonneg_right _ hg.le
    nlinarith [mul_nonneg hbn0 (sub_nonneg.2 hgg), mul_le_mul_of_nonneg_left hbn hg.le, mul_nonneg hg.le (sub_nonneg.2 hbn)]
  have key2 : (g' - g) * ((1 - (1 - g) ^ n) / g) ≤ (g' - g) / g := by
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (mul_le_of_le_one_right (sub_nonneg.2 hgg) (by linarith [pow_nonneg (by linarith : 0 ≤ 1 - g) n])) hg.le
  calc _ ≤ (g' - g) / g + (g' - g) / g := add_le_add key2 key
    _ = 2 * (g' - g) / g := by ring

lemma kernel_l1 (g g' : ℝ) (n : ℕ) (hg : 0 < g) (hg' : 0 < g') (h1 : g ≤ 1) (h1' : g' ≤ 1) :
    ∑ j ∈ Finset.range n, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤ 2 * |g - g'| / min g g' := by
  rcases le_total g g' with h | h
  · rw [min_eq_left h, abs_sub_comm, abs_of_nonneg (sub_nonneg.2 h)]
    exact kernel_l1_ordered n hg h h1'
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.2 h)]
    have := kernel_l1_ordered n hg' h h1
    simpa only [abs_sub_comm] using this

/-- (1 - q)^r = 1 - r q + O(q²), explicit constant. -/
lemma rpow_one_sub_taylor {r q : ℝ} (hr : 0 < r) (hq : 0 < q) (h : (8 * r + 4) * q ≤ 1) :
    |(1 - q) ^ r - (1 - r * q)| ≤ (4 * r ^ 2 + 2 * r) * q ^ 2 := by
  have hq4 : q ≤ 1 / 4 := by nlinarith
  have hrq : 2 * r * q ≤ 1 := by nlinarith
  have hq1 : |q| < 1 := by rw [abs_of_pos hq]; linarith
  have hlog := Real.abs_log_sub_add_sum_range_le hq1 1
  simp only [Finset.sum_range_one, zero_add, pow_one, Nat.cast_zero, div_one, abs_of_pos hq] at hlog
  rw [show q ^ (1 + 1) = q ^ 2 by ring] at hlog
  set e1 := q + Real.log (1 - q) with he1
  have he1b : |e1| ≤ 2 * q ^ 2 := by
    refine hlog.trans ?_
    rw [div_le_iff₀ (by linarith)]
    nlinarith [sq_nonneg q]
  set L := r * Real.log (1 - q) with hL
  have hLe : L = -(r * q) + r * e1 := by rw [hL, he1]; ring
  have hq2 : 2 * q ^ 2 ≤ q := by nlinarith
  have hLb2 : |L| ≤ 2 * r * q := by
    rw [hLe, abs_le]
    have h1 := mul_le_mul_of_nonneg_left (abs_le.1 he1b).1 hr.le
    have h2 := mul_le_mul_of_nonneg_left (abs_le.1 he1b).2 hr.le
    have h3 := mul_le_mul_of_nonneg_left hq2 hr.le
    constructor <;> nlinarith
  have hLb : |L| ≤ 1 := hLb2.trans hrq
  have hexp := Real.abs_exp_sub_one_sub_id_le hLb
  have hpow : (1 - q) ^ r = Real.exp L := by
    rw [Real.rpow_def_of_pos (by linarith), hL, mul_comm]
  rw [hpow]
  have hL2 : L ^ 2 ≤ 4 * r ^ 2 * q ^ 2 := by
    nlinarith [abs_nonneg L, sq_abs L]
  have hre : |r * e1| ≤ 2 * r * q ^ 2 := by
    rw [abs_mul, abs_of_pos hr]; nlinarith
  have : Real.exp L - (1 - r * q) = (Real.exp L - 1 - L) + r * e1 := by rw [hLe]; ring
  rw [this]
  refine (abs_add_le _ _).trans ?_
  nlinarith [hexp]

theorem sde_beta_clock_kernel_identity_holds : sde_beta_clock_kernel_identity := by
  refine ⟨fun g g' n hg hg' h1 h1' => kernel_l1 g g' n hg hg' h1 h1', fun r q hr hq h => ?_, 2, 1 / 100, by norm_num, by norm_num, by norm_num, ?_⟩
  have htay := rpow_one_sub_taylor hr hq h
  refine ⟨htay, fun n => ?_⟩
  set C := 4 * r ^ 2 + 2 * r with hC
  have hCq : C * q ≤ r / 2 := by
    have : (8 * r + 4) * q ≤ 1 := h
    nlinarith
  have hpow0 : 0 ≤ (1 - q) ^ r := Real.rpow_nonneg (by nlinarith) r
  have hrq1 : r * q ≤ 1 := by nlinarith
  have hd : |(1 - (1 - q) ^ r) - r * q| ≤ C * q ^ 2 := by
    rw [abs_sub_comm]; convert htay using 2; ring
  have hd' := abs_le.1 hd
  have hrqp : 0 < r * q := mul_pos hr hq
  have hg' : r * q / 2 ≤ 1 - (1 - q) ^ r := by nlinarith [hd'.1, hCq, sq_nonneg q, mul_nonneg hq.le hq.le]
  have hmin : r * q / 2 ≤ min (r * q) (1 - (1 - q) ^ r) := le_min (by linarith) hg'
  refine (kernel_l1 _ _ n hrqp (by linarith) hrq1 (by linarith)).trans ?_
  have hnum : 2 * |r * q - (1 - (1 - q) ^ r)| ≤ 2 * (C * q ^ 2) := by
    rw [abs_sub_comm]; linarith
  calc 2 * |r * q - (1 - (1 - q) ^ r)| / min (r * q) (1 - (1 - q) ^ r)
      ≤ 2 * (C * q ^ 2) / (r * q / 2) :=
        div_le_div₀ (by positivity) hnum (by positivity) hmin
    _ = (16 * r + 8) * q := by rw [hC]; field_simp; ring
  · norm_num [Real.rpow_two]

/-- A linear filter of pairwise independent, mean-zero, unit-variance noise at a frozen parameter: the second moment
    is the squared mean plus the noise variance times the squared weights. -/
lemma frozen_filter_second_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (ξ : Fin n → Ω → ℝ) (hL2 : ∀ k, MemLp (ξ k) 2) (hm : ∀ k, ∫ ω, ξ k ω = 0)
    (hv : ∀ k, ∫ ω, ξ k ω ^ 2 = 1) (hind : Pairwise fun i j => IndepFun (ξ i) (ξ j))
    (a : Fin n → ℝ) (f s : ℝ) :
    ∫ ω, (∑ k, a k * (f + s * ξ k ω)) ^ 2 = (f * ∑ k, a k) ^ 2 + s ^ 2 * ∑ k, a k ^ 2 := by
  obtain ⟨Y, hY⟩ : ∃ Y : Fin n → Ω → ℝ, ∀ k ω, Y k ω = a k * s * ξ k ω := ⟨fun k ω => a k * s * ξ k ω, fun _ _ => rfl⟩
  have hYm : ∀ k, MemLp (Y k) 2 := fun k => by
    have : Y k = fun ω => (a k * s) * ξ k ω := funext (hY k)
    rw [this]; exact (hL2 k).const_mul _
  have hXY : ∀ ω, ∑ k, a k * (f + s * ξ k ω) = f * ∑ k, a k + ∑ k, Y k ω := fun ω => by
    simp only [hY, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hEY : ∀ k, ∫ ω, Y k ω = 0 := fun k => by
    simp only [hY, mul_assoc]
    rw [integral_const_mul, integral_const_mul, hm k, mul_zero, mul_zero]
  have hint : ∀ k, Integrable (Y k) := fun k => (hYm k).integrable one_le_two
  have hEX : ∫ ω, (f * ∑ k, a k + ∑ k, Y k ω) = f * ∑ k, a k := by
    rw [integral_add (integrable_const _) (integrable_finsetSum _ fun k _ => hint k),
      integral_finsetSum _ fun k _ => hint k]
    simp [hEY]
  have hVY : ∀ k, variance (Y k) volume = (a k * s) ^ 2 := fun k => by
    have : Y k = fun ω => (a k * s) * ξ k ω := funext (hY k)
    rw [this, variance_const_mul, variance_eq_sub (hL2 k)]
    simp only [Pi.pow_apply, hv k, hm k]
    ring
  have hSm : MemLp (fun ω => ∑ k, Y k ω) 2 := memLp_finsetSum _ fun k _ => hYm k
  have hVX : variance (fun ω => f * ∑ k, a k + ∑ k, Y k ω) volume = s ^ 2 * ∑ k, a k ^ 2 := by
    rw [variance_const_add hSm.aestronglyMeasurable]
    have := IndepFun.variance_sum (μ := volume) (X := Y) (s := Finset.univ) (fun k _ => hYm k)
      (fun i _ j _ hij => by
        have h1 : ξ i ⟂ᵢ ξ j := hind hij
        show Y i ⟂ᵢ Y j
        have e1 : Y i = fun ω => (a i * s) * ξ i ω := funext (hY i)
        have e2 : Y j = fun ω => (a j * s) * ξ j ω := funext (hY j)
        rw [e1, e2]
        exact IndepFun.comp (φ := fun x => (a i * s) * x) (ψ := fun x => (a j * s) * x) h1
          (measurable_const_mul (a i * s)) (measurable_const_mul (a j * s)))
    have hfun : (fun ω => ∑ k, Y k ω) = ∑ k, Y k := funext fun ω => (Finset.sum_apply ω Finset.univ Y).symm
    have h5 : variance (fun ω => ∑ k, Y k ω) volume = ∑ k, variance (Y k) volume :=
      (congrArg (fun F => variance F volume) hfun).trans this
    rw [h5]
    simp only [hVY, Finset.mul_sum, mul_pow]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  have hXm : MemLp (fun ω => f * ∑ k, a k + ∑ k, Y k ω) 2 := by
    have := (memLp_const (f * ∑ k, a k) (μ := volume) (p := 2)).add hSm
    exact this
  have h2 := variance_eq_sub (μ := volume) hXm
  have h3 : ∫ ω, (∑ k, a k * (f + s * ξ k ω)) ^ 2 = ∫ ω, (f * ∑ k, a k + ∑ k, Y k ω) ^ 2 := by
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by show (∑ k, a k * (f + s * ξ k ω)) ^ 2 = (f * ∑ k, a k + ∑ k, Y k ω) ^ 2; rw [hXY ω])
  rw [h3]
  have h2' : variance (fun ω => f * ∑ k, a k + ∑ k, Y k ω) volume =
      (∫ ω, (f * ∑ k, a k + ∑ k, Y k ω) ^ 2) - (∫ ω, (f * ∑ k, a k + ∑ k, Y k ω)) ^ 2 := h2
  rw [hEX, hVX] at h2'
  linarith

lemma emaWeights_sq_sum (b : ℝ) (n : ℕ) :
    ∑ k : Fin n, Ops.emaWeights b n k ^ 2 = ∑ j ∈ Finset.range n, ((1 - b) * b ^ j / (1 - b ^ n)) ^ 2 := by
  rw [← Finset.sum_range_reflect (fun j => ((1 - b) * b ^ j / (1 - b ^ n)) ^ 2) n,
    ← Fin.sum_univ_eq_sum_range (fun k => ((1 - b) * b ^ (n - 1 - k) / (1 - b ^ n)) ^ 2) n]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [Ops.emaWeights, Ops.emaWeight]
  rw [show n - ((k : ℕ) + 1) = n - 1 - (k : ℕ) by omega]

noncomputable def signLaw : Measure Bool := (PMF.uniformOfFintype Bool).toMeasure

instance : IsProbabilityMeasure signLaw := PMF.toMeasure.isProbabilityMeasure _

noncomputable instance : MeasureSpace (Bool × Bool) := ⟨signLaw.prod signLaw⟩

def sgn (b : Bool) : ℝ := if b then 1 else -1

lemma sgn_abs (b : Bool) : |sgn b| = 1 := by cases b <;> simp [sgn]

lemma integral_sgn_comp (g : ℝ → ℝ) : ∫ b, g (sgn b) ∂signLaw = (g 1 + g (-1)) / 2 := by
  rw [signLaw, PMF.integral_eq_sum]
  simp [sgn, PMF.uniformOfFintype_apply]
  ring

lemma integral_fst (g : ℝ → ℝ) : ∫ ω : Bool × Bool, g (sgn ω.1) = (g 1 + g (-1)) / 2 := by
  rw [← integral_sgn_comp g]
  have := integral_map (μ := signLaw.prod signLaw) (φ := Prod.fst) measurable_fst.aemeasurable
    (f := fun b => g (sgn b)) (by exact (measurable_of_finite _).aestronglyMeasurable)
  rw [Measure.map_fst_prod, measure_univ, one_smul] at this
  exact this.symm

lemma integral_snd (g : ℝ → ℝ) : ∫ ω : Bool × Bool, g (sgn ω.2) = (g 1 + g (-1)) / 2 := by
  rw [← integral_sgn_comp g]
  have := integral_map (μ := signLaw.prod signLaw) (φ := Prod.snd) measurable_snd.aemeasurable
    (f := fun b => g (sgn b)) (by exact (measurable_of_finite _).aestronglyMeasurable)
  rw [Measure.map_snd_prod, measure_univ, one_smul] at this
  exact this.symm

lemma rademacher_witness :
    ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : Fin 2 → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) ∧ (∀ k, ∫ ω, ξ k ω = 0) ∧ (∀ k, ∫ ω, ξ k ω ^ 2 = 1) ∧
  (Pairwise fun i j => IndepFun (ξ i) (ξ j)) ∧ (∀ k ω, |ξ k ω| = 1) ∧
  ∃ f s : ℝ, s ≠ 0 ∧ f ^ 2 < ∫ ω, (∑ k, Ops.emaWeights (1 / 2) 2 k * (f + s * ξ k ω)) ^ 2 := by
  have : IsProbabilityMeasure (volume : Measure (Bool × Bool)) :=
    inferInstanceAs (IsProbabilityMeasure (signLaw.prod signLaw))
  let ξ : Fin 2 → Bool × Bool → ℝ := fun k ω => if k = 0 then sgn ω.1 else sgn ω.2
  have habs : ∀ k ω, |ξ k ω| = 1 := fun k ω => by
    simp only [ξ]
    split_ifs <;> exact sgn_abs _
  have hL2 : ∀ k, MemLp (ξ k) 2 := fun k =>
    MemLp.of_bound (measurable_of_finite _).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs, habs])
  have hm : ∀ k, ∫ ω, ξ k ω = 0 := fun k => by
    fin_cases k
    · simpa [ξ] using integral_fst (fun x => x)
    · simpa [ξ] using integral_snd (fun x => x)
  have hv : ∀ k, ∫ ω, ξ k ω ^ 2 = 1 := fun k => by
    fin_cases k
    · have := integral_fst (fun x => x ^ 2)
      norm_num at this
      simpa [ξ] using this
    · have := integral_snd (fun x => x ^ 2)
      norm_num at this
      simpa [ξ] using this
  have hind : Pairwise fun i j => IndepFun (ξ i) (ξ j) := by
    have h01 : IndepFun (fun ω : Bool × Bool => sgn ω.1) (fun ω => sgn ω.2) (signLaw.prod signLaw) :=
      indepFun_prod (measurable_of_finite sgn) (measurable_of_finite sgn)
    intro i j hij
    fin_cases i <;> fin_cases j
    · exact absurd rfl hij
    · change IndepFun _ _ (signLaw.prod signLaw)
      simpa [ξ] using h01
    · change IndepFun _ _ (signLaw.prod signLaw)
      simpa [ξ] using h01.symm
    · exact absurd rfl hij
  refine ⟨Bool × Bool, inferInstance, inferInstance, ξ, hL2, hm, hv, hind, habs, 0, 1, one_ne_zero, ?_⟩
  rw [frozen_filter_second_moment ξ hL2 hm hv hind]
  simp [Fin.sum_univ_two, Ops.emaWeights, Ops.emaWeight]
  norm_num

theorem sde_frozen_filter_moments_identity_holds : sde_frozen_filter_moments_identity := by
  refine ⟨?_, rademacher_witness⟩
  intro Ω _ _ n ξ hL2 hm hv hind
  refine ⟨fun a f s => frozen_filter_second_moment ξ hL2 hm hv hind a f s, fun hn b f s hb0 hb1 => ?_⟩
  have hsum := Ops.sum_emaWeights hb0 hb1 hn
  have hW := (sde_filtered_noise_identity_holds.{0}.1 b n hb0 hb1 hn).2
  rw [← emaWeights_sq_sum] at hW
  have hP : ∀ k : Fin n, b ^ (n - 1 - (k : ℕ)) =
      (1 - b ^ n) / (1 - b) * Ops.emaWeights b n k := fun k => by
    have h1 : (1 - b) ≠ 0 := by linarith
    have h2 : (1 - b ^ n) ≠ 0 := by linarith [pow_lt_one₀ hb0 hb1 (by omega : n ≠ 0)]
    simp only [Ops.emaWeights, Ops.emaWeight]
    rw [show n - ((k : ℕ) + 1) = n - 1 - k by omega]
    field_simp
  refine ⟨?_, hW.1, hW.2, ?_⟩
  · rw [frozen_filter_second_moment ξ hL2 hm hv hind, hsum]; ring
  · simp only [hP]
    rw [frozen_filter_second_moment ξ hL2 hm hv hind]
    simp only [← Finset.mul_sum, mul_pow, hsum]
    ring

end TensorEngine
