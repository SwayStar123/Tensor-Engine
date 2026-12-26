/- P523 route 1: a norm reading a Gaussian lookup row keeps a tangential share of a flat or sign-like change, with
   high probability over that row alone (`Limits.weightLaw`, the column `Ops.linear` reads from a fixed one-hot input).
   * Flat changes `|d_i| = rho`: share `1 - q` for every `q > 2/pi`, except w.p. `cost q / n` (`spread_failure`;
     `quarter_failure`: share 1/4 except w.p. 18/n). The event is exactly the dispersion one (`allFlat_iff`); that
     `2/pi` is the sharp constant is proved on paper only.
   * Any zero mask (`regular`, failing w.p. at most `4 e^{-n/32}`, `regular_failure`): every `d_i in {0, +-rho}` keeps
     share 1/300 (`lookup_on_event`), a first Adam step with at most `kappa n` weak nonzero entries share
     `(1 - 32 kappa)/1200` (`lookup_adam`); through `rmsnormGain` at a fixed gain with floor `gamma` the norm's change
     is at least `gamma^2 c ms(d) / (2 ms(x) + 2 ms(d) + eps)` (`passes`).
   Scope: `x` is exactly one lookup column and `d` exactly that lookup's own change (a sum with other changes can cancel
   the tangential part); one row per bound (m rows cost m times it). A share bounds the fraction of the actual change
   only: its energy is the gradient's support (`action_energy`; Adam: `lookup_adam`'s second part), not the nominal
   update scale. Not wired into the certificate checker: its only blocked norm change row (deep_transformer, the
   stream's propagated `Sprop` change) is not a lookup's own change. -/
import TensorEngine.Proofs.Core.NormEntries
import TensorEngine.Proofs.Core.Lookup
import TensorEngine.Proofs.WidthRegion.Anticonc
import TensorEngine.Proofs.ShiftExp.Gaussian
import TensorEngine.Proofs.Gelu.CdfSeries
import TensorEngine.Proofs.TransposeBounds.Chi
import Mathlib.Analysis.Complex.ExponentialBounds

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

noncomputable section
namespace TensorEngine.Core.LookupShare

open TensorEngine.Ops TensorEngine.Programs TensorEngine.WidthRegion
open TensorEngine.Core.NormEntries

abbrev Vec (n : ℕ) := Fin n → ℝ
abbrev Mat (n m : ℕ) := Fin n → Vec m
variable {n m : ℕ}

private abbrev ν := gaussianReal 0 1

def spread (q : ℝ) (z : Vec n) : Prop :=
  (∑ i, |z i|) ^ 2 ≤ q * ((n : ℝ) * ∑ i, z i ^ 2)

def cost (q : ℝ) : ℝ :=
  let a := 2 / Real.pi
  (4 * a * (1 - a) + 2 * q ^ 2 - 4 * q * a +
    2 * (q - a) * (1 - a)) / (q - a) ^ 2

private def probe (q u : ℝ) := 2 * absMean * |u| - q * u ^ 2

private lemma probe_moments (q : ℝ) :
    MemLp (probe q) 2 ν ∧
    (∫ u, probe q u ∂ν) = 2 * absMean ^ 2 - q ∧
    variance (probe q) ν =
      4 * absMean ^ 2 * (1 - absMean ^ 2) + 2 * q ^ 2 - 4 * q * absMean ^ 2 := by
  have h2 : MemLp (fun u : ℝ => u ^ 2) 2 ν :=
    Limits.memLp_two_of_growth (f := fun u : ℝ => u ^ 2) (by fun_prop)
      (C := 1) (p := 2) (fun u => by simp [abs_pow]) 1
  have hm : MemLp (probe q) 2 ν :=
    (memLp_abs_gauss.const_mul (2 * absMean)).sub (h2.const_mul q)
  have hi := h2.integrable one_le_two
  have he : ∫ u, probe q u ∂ν = 2 * absMean ^ 2 - q := by
    unfold probe
    rw [integral_sub ((memLp_abs_gauss.integrable one_le_two).const_mul _)
      (hi.const_mul _), integral_const_mul, integral_const_mul, integral_sq_std]
    unfold absMean
    ring
  have hc : ∫ u, |u| ^ 3 ∂ν = 2 * absMean := by
    have h := ShiftExp.integral_abs_cube_gaussianReal 1 one_ne_zero
    simpa [ν, absMean, Updates.integral_abs_gaussianReal one_ne_zero] using h
  have hf : ∫ u, u ^ 4 ∂ν = 3 := by
    simpa [ν] using Limits.integral_pow_four_gaussianReal 1
  have hi4 : Integrable (fun u : ℝ => u ^ 4) ν := by
    simpa only [← pow_mul, show 2 * 2 = (4 : ℕ) by decide] using h2.integrable_sq
  have hs (u : ℝ) : probe q u ^ 2 =
      (4 * absMean ^ 2 * u ^ 2 - 4 * absMean * q * |u| ^ 3) + q ^ 2 * u ^ 4 := by
    unfold probe
    rw [sub_sq, mul_pow, mul_pow, sq_abs, pow_succ |u| 2, sq_abs]
    ring
  refine ⟨hm, he, ?_⟩
  rw [variance_eq_sub hm]
  simp only [Pi.pow_apply, hs]
  have hi3 := Limits.integrable_abs_pow_gaussian 3 1
  have h1 : Integrable (fun u : ℝ => 4 * absMean ^ 2 * u ^ 2) ν := hi.const_mul _
  have h3 : Integrable (fun u : ℝ => 4 * absMean * q * |u| ^ 3) ν := hi3.const_mul _
  have h4 : Integrable (fun u : ℝ => q ^ 2 * u ^ 4) ν := hi4.const_mul _
  have h13 : Integrable (fun u : ℝ => 4 * absMean ^ 2 * u ^ 2 - 4 * absMean * q * |u| ^ 3) ν :=
    h1.sub h3
  rw [integral_add h13 h4, integral_sub h1 h3, integral_const_mul,
    integral_const_mul, integral_const_mul, integral_sq_std, hc, hf, he]
  ring

private def fluct (f : ℝ → ℝ) (z : Vec n) : ℝ :=
  (∑ i, f (z i)) / n - ∫ u, f u ∂ν

private lemma fluct_sq (hn : 0 < n) {f : ℝ → ℝ} (hf : MemLp f 2 ν) :
    Integrable (fun z : Vec n => fluct f z ^ 2) (stdPi n) ∧
    (∫ z, fluct f z ^ 2 ∂stdPi n) = variance f ν / n := by
  obtain ⟨hm, he, hv⟩ := Limits.pi_avg ν hf hn
  refine ⟨(hm.sub (memLp_const (∫ u, f u ∂ν))).integrable_sq, ?_⟩
  rw [variance_eq_integral hm.aestronglyMeasurable.aemeasurable, he] at hv
  exact hv

theorem spread_failure (hn : 0 < n) {q : ℝ} (hq : 2 / Real.pi < q) :
    (stdPi n).real {z | ¬spread q z} ≤ cost q / n := by
  let δ := q - absMean ^ 2
  have hδ : 0 < δ := by
    unfold δ
    rw [absMean_sq]
    exact sub_pos.mpr hq
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  obtain ⟨hm, he, hv⟩ := probe_moments q
  let U : Vec n → ℝ := fluct (probe q)
  let V : Vec n → ℝ := fluct (fun u => |u|)
  let Y := fun z => U z ^ 2 + (2 * δ) * V z ^ 2
  obtain ⟨hui, hue⟩ := fluct_sq hn hm
  obtain ⟨hvi, hve⟩ := fluct_sq hn memLp_abs_gauss
  have h0 (z : Vec n) : 0 ≤ Y z := by
    unfold Y
    positivity
  have hsub : {z : Vec n | ¬spread q z} ⊆ {z | δ ^ 2 ≤ Y z} := by
    intro z hz
    change δ ^ 2 ≤ U z ^ 2 + 2 * δ * V z ^ 2
    have hbad : q * ((n : ℝ) * ∑ i, z i ^ 2) < (∑ i, |z i|) ^ 2 := lt_of_not_ge hz
    have hgap : δ < U z + V z ^ 2 := by
      unfold δ U V fluct
      rw [he]
      simp only [probe, Finset.sum_sub_distrib, ← Finset.mul_sum]
      change q - absMean ^ 2 < _ + ((∑ i, |z i|) / n - absMean) ^ 2
      field_simp
      linarith
    nlinarith [sq_nonneg (U z - δ), mul_lt_mul_of_pos_left hgap hδ]
  have hmark := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ h0)
    (hui.add (hvi.const_mul (2 * δ))) (δ ^ 2)
  refine (measureReal_mono hsub).trans ?_
  apply le_of_mul_le_mul_left _ (sq_pos_of_pos hδ)
  refine hmark.trans_eq ?_
  change (∫ z, fluct (probe q) z ^ 2 + 2 * δ * fluct (fun u => |u|) z ^ 2 ∂stdPi n)
    = δ ^ 2 * (cost q / n)
  rw [integral_add hui (hvi.const_mul _), integral_const_mul, hue, hve, hv,
    variance_abs_gauss]
  have hδ' : 0 < q - absMean ^ 2 := hδ
  simp only [cost, ← absMean_sq, δ]
  field_simp

theorem quarter_failure (hn : 0 < n) :
    (stdPi n).real {z | ¬spread (3 / 4) z} ≤ (18 : ℝ) / n := by
  have ha : 5 / 8 < 2 / Real.pi := by
    rw [lt_div_iff₀ Real.pi_pos]
    linarith [Real.pi_lt_d2]
  have hb : 2 / Real.pi < 3 / 4 := by
    rw [div_lt_iff₀ Real.pi_pos]
    linarith [Real.pi_gt_three]
  refine (spread_failure hn hb).trans (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n))
  simp only [cost]
  rw [div_le_iff₀ (sq_pos_of_pos (sub_pos.mpr hb))]
  have h := mul_pos (show 0 < 2 / Real.pi - 3 / 5 by linarith) (sub_pos.mpr ha)
  linarith

theorem spread_limit {q : ℝ} (hq : 2 / Real.pi < q) :
    Tendsto (fun n => (stdPi n).real {z | spread q z}) atTop (𝓝 1) := by
  have ht : Tendsto (fun n => (stdPi n).real {z | ¬spread q z}) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
      (tendsto_const_div_atTop_nhds_zero_nat (cost q))
      (Eventually.of_forall fun _ => measureReal_nonneg) ?_
    exact (eventually_gt_atTop 0).mono fun _ hn => spread_failure hn hq
  have hm (n : ℕ) : MeasurableSet {z : Vec n | spread q z} := by
    unfold spread
    exact measurableSet_le (by fun_prop) (by fun_prop)
  have he (n : ℕ) : (stdPi n).real {z | ¬spread q z} =
      1 - (stdPi n).real {z | spread q z} :=
    probReal_compl_eq_one_sub (hm n)
  simpa only [he, sub_sub_cancel, sub_zero] using
    (tendsto_const_nhds (x := (1 : ℝ))).sub ht

lemma flat_share (hn : 0 < n) {q σ ρ : ℝ} (hq : 0 ≤ q)
    {z d : Vec n} (hz : spread q z) (hd : ∀ i, |d i| = ρ) :
    (1 - q) * meanSquare n d ≤ meanSquare n (perp (fun i => z i * σ) d) := by
  let x : Vec n := fun i => z i * σ
  have hx : spread q x := by
    unfold spread at hz
    have h := mul_le_mul_of_nonneg_right hz (sq_nonneg σ)
    unfold spread x
    simp only [abs_mul, mul_pow, ← Finset.sum_mul, sq_abs]
    linarith
  have hb : (∑ i, |x i|) ^ 2 / ((n : ℝ) * ∑ i, x i ^ 2) ≤ q := by
    rcases (show 0 ≤ (n : ℝ) * ∑ i, x i ^ 2 by positivity).eq_or_lt with h | h
    · simpa only [← h, div_zero] using hq
    exact (div_le_iff₀ h).mpr hx
  have hm : meanSquare n d = ρ ^ 2 := by
    have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.mpr hn : (0 : ℝ) < n).ne'
    have hsum : (∑ i, d i ^ 2) = n * ρ ^ 2 := by simp [← sq_abs (d _), hd]
    rw [meanSquare_eq, hsum, mul_div_cancel_left₀ _ hn']
  rw [hm, mul_comm]
  exact (mul_le_mul_of_nonneg_left (sub_le_sub_left hb 1)
    (sq_nonneg ρ)).trans (flat_change_share hn x d hd)

def allFlat (q : ℝ) (z : Vec n) : Prop :=
  ∀ (σ ρ : ℝ) (d : Vec n), (∀ i, |d i| = ρ) →
    (1 - q) * meanSquare n d ≤ meanSquare n (perp (fun i => z i * σ) d)

theorem allFlat_iff (hn : 0 < n) {q : ℝ} (hq : 0 ≤ q) (z : Vec n) :
    allFlat q z ↔ spread q z := by
  refine ⟨?_, fun hz σ ρ d hd => flat_share hn hq hz hd⟩
  intro h
  rcases (show 0 ≤ ∑ i, z i ^ 2 by positivity).eq_or_lt with hx | hx
  · have h0 (i : Fin n) : z i = 0 :=
      (pow_eq_zero_iff two_ne_zero).mp
        ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (z j)).mp
          hx.symm i (Finset.mem_univ _))
    simp [spread, h0]
  let d : Vec n := fun i => if 0 ≤ z i then 1 else -1
  have hd (i : Fin n) : |d i| = 1 := by
    unfold d
    split <;> norm_num
  have hd2 : (∑ i, d i ^ 2) = (n : ℝ) := by simp [← sq_abs (d _), hd]
  have hdot : (∑ i, d i * z i) = ∑ i, |z i| := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rcases le_or_gt 0 (z i) with hi | hi
    · simp [d, hi, abs_of_nonneg hi]
    simp [d, hi.not_ge, abs_of_neg hi]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hs := h 1 1 d hd
  simp only [mul_one] at hs
  rw [meanSquare_eq, meanSquare_eq, perp_sq, hd2, hdot,
    div_self hn'.ne', mul_one, le_div_iff₀ hn'] at hs
  have hb : (∑ i, |z i|) ^ 2 / (∑ i, z i ^ 2) ≤ q * n := by linarith
  unfold spread
  rw [← mul_assoc]
  exact (div_le_iff₀ hx).mp hb

theorem uniform_flat_limit {c : ℝ} (hc : c < 1 - 2 / Real.pi) :
    Tendsto (fun n => (stdPi n).real {z | allFlat (1 - c) z}) atTop (𝓝 1) := by
  have hq : 2 / Real.pi < 1 - c := by linarith
  refine (spread_limit hq).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hq' : 0 ≤ 1 - c := (by positivity : (0 : ℝ) ≤ 2 / Real.pi).trans hq.le
  have he : {z : Vec n | spread (1 - c) z} = {z | allFlat (1 - c) z} := by
    ext z
    exact (allFlat_iff hn hq' z).symm
  rw [he]

def low : Set ℝ := Ioc (2 / 5) (4 / 5)
def high : Set ℝ := Iic (-(8 / 5)) ∪ (Iic (8 / 5))ᶜ

private lemma low_m : MeasurableSet low := measurableSet_Ioc
private lemma high_m : MeasurableSet high := measurableSet_Iic.union measurableSet_Iic.compl

set_option maxRecDepth 4096 in
private lemma bin_masses : 1 / 10 ≤ ν.real low ∧ 1 / 10 ≤ ν.real high := by
  have h1 : normCdf (2 / 5) ≤ 33 / 50 := by
    simpa only [normCdf, Rat.cast_div, Rat.cast_ofNat] using
      (ActLower.cdfOk_sound 2 (2 / 5) (2 / 5) 0 (33 / 50)
        (by decide +kernel) (2 / 5) (by norm_num) (by norm_num)).2
  have h2 : 39 / 50 ≤ normCdf (4 / 5) := by
    simpa only [normCdf, Rat.cast_div, Rat.cast_ofNat] using
      (ActLower.cdfOk_sound 2 (4 / 5) (4 / 5) (39 / 50) 1
        (by decide +kernel) (4 / 5) (by norm_num) (by norm_num)).1
  have h3 : normCdf (8 / 5) ≤ 19 / 20 := by
    simpa only [normCdf, Rat.cast_div, Rat.cast_ofNat] using
      (ActLower.cdfOk_sound 3 (8 / 5) (8 / 5) 0 (19 / 20)
        (by decide +kernel) (8 / 5) (by norm_num) (by norm_num)).2
  have hc (x : ℝ) : ν.real (Iic x) = normCdf x := by rw [normCdf, cdf_eq_real]
  constructor
  · have hs : Iic (4 / 5 : ℝ) ⊆ Iic (2 / 5) ∪ low := by
      intro x hx
      rcases le_or_gt x (2 / 5) with h | h
      · exact Or.inl h
      exact Or.inr ⟨h, hx⟩
    have hh := (measureReal_mono (μ := ν) hs).trans (measureReal_union_le _ _)
    rw [hc, hc] at hh
    linarith
  · have hd : Disjoint (Iic (-(8 / 5) : ℝ)) (Iic (8 / 5))ᶜ := by
      refine disjoint_left.mpr fun x hx hx' => hx' ?_
      exact (show x ≤ -(8 / 5 : ℝ) from hx).trans (by norm_num)
    rw [high, measureReal_union hd measurableSet_Iic.compl,
      probReal_compl_eq_one_sub measurableSet_Iic, hc, hc, Gelu.normCdf_neg]
    linarith

def countIn (S : Set ℝ) (z : Vec n) := ∑ i, S.indicator (1 : ℝ → ℝ) (z i)

private lemma count_meas {S : Set ℝ} (hs : MeasurableSet S) :
    Measurable (countIn (n := n) S) :=
  Finset.measurable_sum _ fun i _ => (measurable_const.indicator hs).comp (measurable_pi_apply i)

private lemma few (n : ℕ) {S : Set ℝ} (hs : MeasurableSet S)
    (hp : 1 / 10 ≤ ν.real S) :
    (stdPi n).real {z | countIn S z < (n : ℝ) / 32} ≤ Real.exp (-(n / 32 : ℝ)) := by
  let g := fun x : ℝ => Real.exp (-S.indicator (1 : ℝ → ℝ) x)
  have hg : ∫ x, g x ∂ν ≤ Real.exp (-(1 / 16)) := by
    have he (x : ℝ) : g x = 1 + S.indicator (fun _ => Real.exp (-1) - 1) x := by
      by_cases hx : x ∈ S <;> simp [g, hx]
    simp_rw [he]
    rw [integral_add (integrable_const _) ((integrable_const _).indicator hs),
      integral_indicator_const _ hs, integral_const, probReal_univ, one_smul, smul_eq_mul]
    have hu : Real.exp (-1) ≤ 3 / 8 := by
      rw [Real.exp_neg, inv_le_iff_one_le_mul₀ (Real.exp_pos _)]
      linarith [Real.exp_one_gt_d9]
    nlinarith [Real.add_one_le_exp (-(1 / 16 : ℝ)),
      mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr hu)]
  have hm : ∫ z, Real.exp (-countIn S z) ∂stdPi n ≤ Real.exp (-(n / 16 : ℝ)) := by
    simp only [countIn, ← Finset.sum_neg_distrib, Real.exp_sum]
    change (∫ z, ∏ i, g (z i) ∂Measure.pi (fun _ : Fin n => ν)) ≤ _
    rw [integral_fintype_prod_eq_prod (fun _ => g), Finset.prod_const,
      Finset.card_univ, Fintype.card_fin,
      show -(n / 16 : ℝ) = (n : ℝ) * (-(1 / 16 : ℝ)) by ring, Real.exp_nat_mul]
    exact pow_le_pow_left₀ (integral_nonneg fun _ => (Real.exp_pos _).le) hg n
  have hi : Integrable (fun z : Vec n => Real.exp (-countIn S z)) (stdPi n) := by
    refine Integrable.of_bound (count_meas hs).neg.exp.aestronglyMeasurable 1
      (ae_of_all _ fun z => ?_)
    rw [Real.norm_of_nonneg (Real.exp_pos _).le, Real.exp_le_one_iff, neg_nonpos]
    exact Finset.sum_nonneg fun _ _ => Set.indicator_nonneg (fun _ _ => zero_le_one) _
  have hs' : {z : Vec n | countIn S z < (n : ℝ) / 32} ⊆
      {z | Real.exp (-(n / 32 : ℝ)) ≤ Real.exp (-countIn S z)} :=
    fun _ hz => Real.exp_le_exp.mpr (neg_le_neg (le_of_lt hz))
  refine (measureReal_mono hs').trans ?_
  apply le_of_mul_le_mul_left _ (Real.exp_pos (-(n / 32 : ℝ)))
  refine (mul_meas_ge_le_integral_of_nonneg
    (ae_of_all _ fun _ => (Real.exp_pos _).le) hi _).trans (hm.trans_eq ?_)
  rw [← Real.exp_add]
  congr 1
  ring

def regular (z : Vec n) : Prop :=
  ((n : ℝ) / 2 ≤ ∑ i, z i ^ 2) ∧ ((∑ i, z i ^ 2) ≤ 3 * (n : ℝ) / 2) ∧
  (n : ℝ) / 32 ≤ countIn low z ∧ (n : ℝ) / 32 ≤ countIn high z

lemma regular_meas (n : ℕ) : MeasurableSet {z : Vec n | regular z} := by
  have hs : Measurable (fun z : Vec n => ∑ i, z i ^ 2) := by fun_prop
  have h1 : MeasurableSet {z : Vec n | (n : ℝ) / 2 ≤ ∑ i, z i ^ 2} :=
    measurableSet_le measurable_const hs
  have h2 : MeasurableSet {z : Vec n | (∑ i, z i ^ 2) ≤ 3 * (n : ℝ) / 2} :=
    measurableSet_le hs measurable_const
  have h3 : MeasurableSet {z : Vec n | (n : ℝ) / 32 ≤ countIn low z} :=
    measurableSet_le measurable_const (count_meas low_m)
  have h4 : MeasurableSet {z : Vec n | (n : ℝ) / 32 ≤ countIn high z} :=
    measurableSet_le measurable_const (count_meas high_m)
  exact h1.inter (h2.inter (h3.inter h4))

theorem regular_failure (n : ℕ) :
    (stdPi n).real {z | ¬regular z} ≤ 4 * Real.exp (-(n / 32 : ℝ)) := by
  let A := {z : Vec n | (∑ i, z i ^ 2) < (n : ℝ) / 2}
  let B := {z : Vec n | 3 * (n : ℝ) / 2 < ∑ i, z i ^ 2}
  let C := {z : Vec n | countIn low z < (n : ℝ) / 32}
  let D := {z : Vec n | countIn high z < (n : ℝ) / 32}
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have hu : (0 : ℝ) ≤ (n : ℝ) / 25 := by positivity
  have hr : √((n : ℝ) * ((n : ℝ) / 25)) = (n : ℝ) / 5 := by
    rw [show (n : ℝ) * ((n : ℝ) / 25) = (n / 5 : ℝ) ^ 2 by ring,
      Real.sqrt_sq (by positivity)]
  have hl := TransposeBounds.chi_sq_lower n hu
  have hh := TransposeBounds.chi_sq_upper n hu
  rw [hr] at hl hh
  have ha : (stdPi n).real A ≤ Real.exp (-(n / 25 : ℝ)) := by
    refine (measureReal_mono ?_).trans (ENNReal.toReal_le_of_le_ofReal (Real.exp_pos _).le hl)
    intro z hz
    exact (show (∑ i, z i ^ 2) < (n : ℝ) / 2 from hz).trans_le (by linarith)
  have hb : (stdPi n).real B ≤ Real.exp (-(n / 25 : ℝ)) := by
    refine (measureReal_mono ?_).trans (ENNReal.toReal_le_of_le_ofReal (Real.exp_pos _).le hh)
    intro z hz
    exact lt_of_le_of_lt (by linarith) (show 3 * (n : ℝ) / 2 < ∑ i, z i ^ 2 from hz)
  have hc : (stdPi n).real C ≤ _ := few n low_m bin_masses.1
  have hd : (stdPi n).real D ≤ _ := few n high_m bin_masses.2
  have hs : {z : Vec n | ¬regular z} ⊆ (A ∪ B) ∪ (C ∪ D) := by
    intro z hz
    by_contra h
    simp only [A, B, C, D, mem_union, mem_ofPred_eq, not_or, not_lt] at h
    exact hz ⟨h.1.1, h.1.2, h.2.1, h.2.2⟩
  refine (measureReal_mono hs).trans ((measureReal_union_le _ _).trans
    ((add_le_add (measureReal_union_le A B) (measureReal_union_le C D)).trans ?_))
  have hcmp : Real.exp (-(n / 25 : ℝ)) ≤ Real.exp (-(n / 32 : ℝ)) :=
    Real.exp_le_exp.mpr (by linarith)
  linarith

def inBand (t r u : ℝ) : Prop :=
  u = 0 ∨ ((4 / 5 + t) * r ≤ |u| ∧ |u| ≤ (8 / 5 - t) * r)

private lemma residual (z d : Vec n) (hz : regular z)
    {t r κ : ℝ} (ht : 0 ≤ t) (ht' : t ≤ 2 / 5) (hk : κ ≤ 1 / 32)
    (f : Vec n) (hf : ∀ i, 0 ≤ f i) (hs : (∑ i, f i) ≤ κ * n)
    (hd : ∀ i, f i < 1 → inBand t r (d i)) (b : ℝ) :
    (1 - 32 * κ) * t ^ 2 / 48 * (∑ i, z i ^ 2) ≤ ∑ i, (z i - b * d i) ^ 2 := by
  have hS : ∃ S : Set ℝ, (n : ℝ) / 32 ≤ countIn S z ∧
      ∀ i, f i < 1 → z i ∈ S → t ≤ |z i - b * d i| := by
    rcases le_total 1 (|b| * r) with hb | hb
    · refine ⟨low, hz.2.2.1, ?_⟩
      intro i hfi hi
      change 2 / 5 < z i ∧ z i ≤ 4 / 5 at hi
      have hl : 2 / 5 < z i := hi.1
      have hu : z i ≤ 4 / 5 := hi.2
      rcases hd i hfi with he | he
      · rw [he, mul_zero, sub_zero]
        linarith [le_abs_self (z i)]
      have hx : 4 / 5 + t ≤ |b * d i| := by
        rw [abs_mul]
        have h1 := mul_le_mul_of_nonneg_left he.1 (abs_nonneg b)
        have h2 := mul_le_mul_of_nonneg_left hb (show 0 ≤ 4 / 5 + t by linarith)
        linarith
      rw [abs_sub_comm]
      refine le_trans ?_ (abs_sub_abs_le_abs_sub (b * d i) (z i))
      rw [abs_of_pos (show 0 < z i by linarith)]
      linarith
    · refine ⟨high, hz.2.2.2, ?_⟩
      intro i hfi hi
      have hl : 8 / 5 ≤ |z i| := by
        rcases hi with hi | hi
        · change z i ≤ -(8 / 5 : ℝ) at hi
          linarith [neg_le_abs (z i)]
        · have h : 8 / 5 < z i := lt_of_not_ge hi
          linarith [le_abs_self (z i)]
      have hu : |b * d i| ≤ 8 / 5 - t := by
        rcases hd i hfi with he | he
        · rw [he, mul_zero, abs_zero]
          linarith
        rw [abs_mul]
        have h1 := mul_le_mul_of_nonneg_left he.2 (abs_nonneg b)
        have h2 := mul_le_mul_of_nonneg_left hb (show 0 ≤ 8 / 5 - t by linarith)
        linarith
      exact (show t ≤ |z i| - |b * d i| by linarith).trans (abs_sub_abs_le_abs_sub _ _)
  obtain ⟨S, hc, hgap⟩ := hS
  calc
    _ ≤ t ^ 2 * ((n : ℝ) / 32 - κ * n) := by
      have hk' : 0 ≤ 1 - 32 * κ := by linarith
      linarith [mul_le_mul_of_nonneg_left hz.2.1 (mul_nonneg hk' (sq_nonneg t))]
    _ ≤ t ^ 2 * (countIn S z - ∑ i, f i) :=
      mul_le_mul_of_nonneg_left (sub_le_sub hc hs) (sq_nonneg t)
    _ ≤ _ := by
      rw [countIn, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      by_cases hi : z i ∈ S
      · simp only [Set.indicator_of_mem hi, Pi.one_apply]
        rcases lt_or_ge (f i) 1 with hfi | hfi
        · exact (mul_le_of_le_one_right (sq_nonneg t) (sub_le_self _ (hf i))).trans
            ((pow_le_pow_left₀ ht (hgap i hfi hi) 2).trans_eq (sq_abs _))
        exact (mul_nonpos_of_nonneg_of_nonpos (sq_nonneg t)
          (sub_nonpos.mpr hfi)).trans (sq_nonneg _)
      · rw [Set.indicator_of_notMem hi]
        exact (mul_nonpos_of_nonneg_of_nonpos (sq_nonneg t)
          (sub_nonpos.mpr (hf i))).trans (sq_nonneg _)

private lemma swap_share (x d : Vec n) {c : ℝ}
    (h : c * (∑ i, x i ^ 2) ≤ ∑ i, perp d x i ^ 2) (hc : c ≤ 1) :
    c * meanSquare n d ≤ meanSquare n (perp x d) := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rcases (show 0 ≤ ∑ i, d i ^ 2 by positivity).eq_or_lt with hd | hd
  · rw [← hd, mul_zero]
    positivity
  rw [perp_sq] at h ⊢
  rcases (show 0 ≤ ∑ i, x i ^ 2 by positivity).eq_or_lt with hx | hx
  · rw [← hx, div_zero, sub_zero]
    exact mul_le_of_le_one_left hd.le hc
  rw [show (∑ i, x i * d i) = ∑ i, d i * x i by simp only [mul_comm]] at h
  field_simp at h ⊢
  linarith

theorem band_except {z d : Vec n} (hz : regular z) (σ : ℝ)
    {t r κ : ℝ} (ht : 0 ≤ t) (ht' : t ≤ 2 / 5) (hk0 : 0 ≤ κ) (hk : κ ≤ 1 / 32)
    (f : Vec n) (hf : ∀ i, 0 ≤ f i) (hs : (∑ i, f i) ≤ κ * n)
    (hd : ∀ i, f i < 1 → inBand t r (d i)) :
    (1 - 32 * κ) * t ^ 2 / 48 * meanSquare n d ≤
      meanSquare n (perp (fun i => z i * σ) d) := by
  refine swap_share _ _ ?_ (by nlinarith [mul_nonneg hk0 (sq_nonneg t)])
  have h : (1 - 32 * κ) * t ^ 2 / 48 * (∑ i, z i ^ 2) ≤ ∑ i, perp d z i ^ 2 :=
    residual z d hz ht ht' hk f hf hs hd ((∑ i, z i * d i) / ∑ i, d i ^ 2)
  have ha : perp d (fun i => z i * σ) = fun i => perp d z i * σ := by
    simpa only [zero_mul, zero_add, mul_comm σ] using perp_affine d z 0 σ
  rw [ha]
  simp only [mul_pow, ← Finset.sum_mul, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right h (sq_nonneg σ)

theorem band_share {z d : Vec n} (hz : regular z) (σ : ℝ)
    {t r : ℝ} (ht : 0 ≤ t) (ht' : t ≤ 2 / 5)
    (hd : ∀ i, inBand t r (d i)) :
    t ^ 2 / 48 * meanSquare n d ≤ meanSquare n (perp (fun i => z i * σ) d) := by
  simpa only [mul_zero, sub_zero, one_mul] using
    (band_except (d := d) (r := r) hz σ ht ht' (κ := 0) le_rfl (by norm_num)
      (fun _ => 0) (fun _ => le_rfl) (by simp) (fun i _ => hd i))

def passes (c : ℝ) (x d : Vec n) : Prop :=
  c * meanSquare n d ≤ meanSquare n (perp x d) ∧
  0 < meanSquare n x ∧ 0 < meanSquare n (fun i => x i + d i) ∧
  ∀ (eps γ : ℝ) (G : Vec n), 0 ≤ eps → 0 ≤ γ → (∀ i, γ ≤ |G i|) →
    γ ^ 2 * (c * meanSquare n d / (2 * meanSquare n x + 2 * meanSquare n d + eps)) ≤
      meanSquare n (fun i =>
        rmsnormGain eps G (fun j => x j + d j) i - rmsnormGain eps G x i)

lemma pass_of_share (hn : 0 < n) {x d : Vec n} {c : ℝ}
    (hc : 0 < c) (hx : 0 < meanSquare n x)
    (hs : c * meanSquare n d ≤ meanSquare n (perp x d)) : passes c x d := by
  have hy : 0 < meanSquare n (fun i => x i + d i) := by
    rw [meanSquare_eq]
    apply div_pos _ (Nat.cast_pos.mpr hn)
    by_contra! h
    have he := le_antisymm h (Finset.sum_nonneg fun i _ => sq_nonneg (x i + d i))
    have hd (i : Fin n) : d i = -x i := by
      have h0 := (Finset.sum_eq_zero_iff_of_nonneg
        fun j _ => sq_nonneg (x j + d j)).mp he i (Finset.mem_univ _)
      have hh := (pow_eq_zero_iff two_ne_zero).mp h0
      linarith
    have hp : perp x d = fun _ => 0 := by
      have h' : d = fun i => (-1) * x i + 0 * d i := by
        funext i
        simp [hd]
      calc
        _ = perp x (fun i => (-1) * x i + 0 * d i) := congrArg (perp x) h'
        _ = _ := by
          rw [perp_affine]
          simp
    have hm : meanSquare n d = meanSquare n x := by simp [meanSquare_eq, hd]
    rw [hm, hp] at hs
    have hz : meanSquare n (fun _ => (0 : ℝ)) = 0 := by simp [meanSquare_eq]
    exact (mul_pos hc hx).not_ge (hs.trans_eq hz)
  refine ⟨hs, hx, hy, ?_⟩
  intro eps γ G he hγ hg
  exact (mul_le_mul_of_nonneg_left
    (rmsnorm_change_share eps c x d (add_pos_of_pos_of_nonneg hy he) hs)
    (sq_nonneg γ)).trans (rmsnormGain_change eps γ G x d hg hγ)

def hot (J : Fin m) : Vec m := fun j => if j = J then 1 else 0
def selected (J : Fin m) (W : Mat n m) : Vec n := fun i => W i J
def action (J : Fin m) (g : Mat n m) (ρ : ℝ) : Vec n :=
  linear 1 (fun i j => ρ * Real.sign (g i j)) (hot J)

lemma selected_meas (J : Fin m) : Measurable (selected (n := n) J) :=
  measurable_pi_iff.2 fun i => (measurable_pi_apply J).comp (measurable_pi_apply i)

lemma lookup_read (J : Fin m) (W : Mat n m) (σ : ℝ) :
    linear σ W (hot J) = fun i => selected J W i * σ := by
  funext i
  simp [hot, selected]

lemma selected_mass (J : Fin m) {S : Set (Vec n)} (hS : MeasurableSet S) :
    (Limits.weightLaw n m).real (selected J ⁻¹' S) = (stdPi n).real S := by
  have hm : (Limits.weightLaw n m).map (selected J) = stdPi n := by
    have h : selected (n := n) J = fun W => linear 1 W (hot J) := by
      funext W
      simp only [lookup_read, mul_one]
    rw [h, Limits.map_linear_gaussian]
    have hh : (∑ j, hot J j ^ 2) = 1 := by simp [hot, ite_pow]
    simp [hh, stdPi]
  rw [measureReal_def, ← Measure.map_apply (selected_meas J) hS, hm, measureReal_def]

lemma action_eq (J : Fin m) (g : Mat n m) (ρ : ℝ) (i : Fin n) :
    action J g ρ i = ρ * Real.sign (g i J) := by
  rw [action, linear_apply, mul_one]
  exact Lookup.sign_update_onehot g ρ J i

lemma action_flat (J : Fin m) (g : Mat n m) (ρ : ℝ) (i : Fin n) (hi : g i J ≠ 0) :
    |action J g ρ i| = |ρ| := by
  rw [action, linear_apply, mul_one]
  exact Lookup.sign_update_onehot_abs g ρ J i hi

theorem action_energy (J : Fin m) (g : Mat n m) (ρ : ℝ) :
    meanSquare n (action J g ρ) =
      (ρ ^ 2 * ∑ i, if g i J = 0 then (0 : ℝ) else 1) / n := by
  rw [meanSquare_eq, Finset.mul_sum]
  refine congrArg (fun y : ℝ => y / n) (Finset.sum_congr rfl fun i _ => ?_)
  by_cases hi : g i J = 0
  · simp [action_eq, hi]
  rw [ite_eq_right hi, mul_one, ← sq_abs (action J g ρ i), action_flat J g ρ i hi, sq_abs]

theorem lookup_on_event (hn : 0 < n) {J : Fin m} {W : Mat n m}
    (hw : regular (selected J W)) (σ : ℝ) (hσ : σ ≠ 0) :
    let x := linear σ W (hot J)
    σ ^ 2 / 2 ≤ meanSquare n x ∧ meanSquare n x ≤ 3 * σ ^ 2 / 2 ∧
    ∀ (g : Mat n m) (ρ : ℝ),
      passes (1 / 300) x (action J g ρ) ∧
      ∀ q : ℝ, 0 ≤ q → q < 1 → spread q (selected J W) →
        (∀ i, g i J ≠ 0) → passes (1 - q) x (action J g ρ) := by
  dsimp only
  rw [lookup_read]
  let z := selected J W
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hlo : 1 / 2 ≤ meanSquare n z := by
    rw [meanSquare_eq, le_div_iff₀ hn']
    linarith [show (n : ℝ) / 2 ≤ ∑ i, z i ^ 2 from hw.1]
  have hhi : meanSquare n z ≤ 3 / 2 := by
    rw [meanSquare_eq, div_le_iff₀ hn']
    linarith [show (∑ i, z i ^ 2) ≤ 3 * (n : ℝ) / 2 from hw.2.1]
  have hp : 0 < meanSquare n (fun i => z i * σ) := by
    rw [meanSquare_const_mul]
    exact mul_pos (sq_pos_of_ne_zero hσ) (by linarith)
  refine ⟨?_, ?_, ?_⟩
  · rw [meanSquare_const_mul]
    change _ ≤ σ ^ 2 * meanSquare n z
    linarith [mul_le_mul_of_nonneg_left hlo (sq_nonneg σ)]
  · rw [meanSquare_const_mul]
    change σ ^ 2 * meanSquare n z ≤ _
    linarith [mul_le_mul_of_nonneg_left hhi (sq_nonneg σ)]
  intro g ρ
  constructor
  · refine pass_of_share hn (by norm_num) hp ?_
    have hd : ∀ i, inBand (2 / 5) (5 * |ρ| / 6) (action J g ρ i) := by
      intro i
      by_cases hi : g i J = 0
      · left
        simp [action_eq, hi]
      right
      rw [action_flat J g ρ i hi]
      constructor <;> linarith
    have h := band_share hw σ (by norm_num : (0 : ℝ) ≤ 2 / 5) le_rfl hd
    rw [show (2 / 5 : ℝ) ^ 2 / 48 = 1 / 300 by norm_num] at h
    exact h
  · intro q hq hq' hz hg
    exact pass_of_share hn (sub_pos.mpr hq') hp
      (flat_share hn hq hz (fun i => action_flat J g ρ i (hg i)))

private lemma adam_one {b₁ b₂ : ℝ} (h₁ : b₁ < 1) (h₂ : b₂ < 1)
    (e : ℝ) (g : ℕ → ℝ) :
    adamUpdate b₁ b₂ e g 1 = g 1 / (|g 1| + e) := by
  have ha := (sub_pos.mpr h₁).ne'
  have hb := (sub_pos.mpr h₂).ne'
  simp only [adamUpdate, adamEma, biasCorrection_eq, sqrt_real, pow_one, mul_zero,
    zero_add, mul_assoc]
  rw [mul_div_cancel_left₀ _ ha, mul_div_cancel_left₀ _ hb,
    ← sq (g 1), Real.sqrt_sq_eq_abs]

def weakEntry (e u : ℝ) : ℝ := if u ≠ 0 ∧ 2 / 5 * |u| < e then 1 else 0
def strongEntry (e u : ℝ) : ℝ := if u ≠ 0 ∧ e ≤ 2 / 5 * |u| then 1 else 0

theorem lookup_adam (hn : 0 < n) {J : Fin m} {W : Mat n m}
    (hw : regular (selected J W)) {σ b₁ b₂ e : ℝ} (hσ : σ ≠ 0)
    (h₁ : b₁ < 1) (h₂ : b₂ < 1) (he : 0 ≤ e) (ρ : ℝ)
    (g : ℕ → Mat n m) {κ : ℝ} (hk0 : 0 ≤ κ) (hk : κ < 1 / 32)
    (hg : (∑ i, weakEntry e (g 1 i J)) ≤ κ * n) :
    let d := linear 1 (fun i j => ρ * adamUpdate b₁ b₂ e (fun k => g k i j) 1) (hot J)
    passes ((1 - 32 * κ) / 1200) (linear σ W (hot J)) d ∧
    ((5 * |ρ| / 7) ^ 2 * ∑ i, strongEntry e (g 1 i J)) / n ≤ meanSquare n d := by
  let d := linear 1 (fun i j => ρ * adamUpdate b₁ b₂ e (fun k => g k i j) 1) (hot J)
  have hd (i : Fin n) : d i = ρ * (g 1 i J / (|g 1 i J| + e)) := by
    unfold d
    rw [lookup_read]
    simp only [selected, mul_one, adam_one h₁ h₂]
  have ha (i : Fin n) (hi : g 1 i J ≠ 0) (hi' : e ≤ 2 / 5 * |g 1 i J|) :
      5 * |ρ| / 7 ≤ |d i| ∧ |d i| ≤ |ρ| := by
    have hpos : 0 < |g 1 i J| + e := add_pos_of_pos_of_nonneg (abs_pos.mpr hi) he
    rw [hd, abs_mul, abs_div, abs_of_pos hpos,
      ← mul_div_assoc (|ρ|) (|g 1 i J|) (|g 1 i J| + e)]
    constructor
    · rw [le_div_iff₀ hpos]
      linarith [mul_le_mul_of_nonneg_left hi' (abs_nonneg ρ)]
    · rw [div_le_iff₀ hpos]
      linarith [mul_nonneg (abs_nonneg ρ) he]
  constructor
  · have hx := (lookup_on_event hn hw σ hσ).1
    have hc : 0 < (1 - 32 * κ) / 1200 := by linarith
    refine pass_of_share hn hc ((div_pos (sq_pos_of_ne_zero hσ) two_pos).trans_le hx) ?_
    rw [lookup_read J W σ,
      show (1 - 32 * κ) / 1200 = (1 - 32 * κ) * (1 / 5) ^ 2 / 48 by ring]
    refine band_except (d := d) (r := 5 * |ρ| / 7) hw σ
      (by norm_num : (0 : ℝ) ≤ 1 / 5) (by norm_num) hk0 hk.le
      (fun i => weakEntry e (g 1 i J)) ?_ hg ?_
    · intro i
      unfold weakEntry
      split <;> norm_num
    intro i hi
    by_cases h0 : g 1 i J = 0
    · left
      rw [hd, h0, zero_div, mul_zero]
    have he' : e ≤ 2 / 5 * |g 1 i J| := by
      by_contra! h
      simp [weakEntry, h0, h] at hi
    obtain ⟨hl, hu⟩ := ha i h0 he'
    right
    constructor <;> linarith
  · change _ ≤ meanSquare n d
    rw [meanSquare_eq, Finset.mul_sum]
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    unfold strongEntry
    split
    · rename_i hi
      rw [mul_one]
      exact (pow_le_pow_left₀ (by positivity) (ha i hi.1 hi.2).1 2).trans_eq (sq_abs _)
    rw [mul_zero]
    exact sq_nonneg _

theorem lookup_failure (n : ℕ) (J : Fin m) :
    (Limits.weightLaw n m).real {W | ¬regular (selected J W)} ≤
      4 * Real.exp (-(n / 32 : ℝ)) := by
  exact (selected_mass J (regular_meas n).compl).trans_le (regular_failure n)

def common (J : Fin m) (q : ℝ) : Set (Mat n m) :=
  {W | regular (selected J W) ∧ spread q (selected J W)}

lemma common_meas (n : ℕ) (J : Fin m) (q : ℝ) :
    MeasurableSet (common (n := n) J q) := by
  have h : MeasurableSet {z : Vec n | spread q z} := by
    unfold spread
    exact measurableSet_le (by fun_prop) (by fun_prop)
  exact (selected_meas J) ((regular_meas n).inter h)

theorem common_failure (hn : 0 < n) (J : Fin m) {q : ℝ} (hq : 2 / Real.pi < q) :
    (Limits.weightLaw n m).real (common J q)ᶜ ≤
      4 * Real.exp (-(n / 32 : ℝ)) + cost q / n := by
  have hm : MeasurableSet {z : Vec n | spread q z} := by
    unfold spread
    exact measurableSet_le (by fun_prop) (by fun_prop)
  have h : (common (n := n) J q)ᶜ ⊆
      {W | ¬regular (selected J W)} ∪ {W | ¬spread q (selected J W)} := by
    intro W hw
    exact not_and_or.mp hw
  exact (measureReal_mono h).trans ((measureReal_union_le _ _).trans
    (add_le_add (lookup_failure n J)
      ((selected_mass J hm.compl).trans_le (spread_failure hn hq))))

theorem common_limit {m : ℕ → ℕ} (J : ∀ n, Fin (m n))
    {q : ℝ} (hq : 2 / Real.pi < q) :
    Tendsto (fun n => (Limits.weightLaw n (m n)).real (common (J n) q)) atTop (𝓝 1) := by
  have ht : Tendsto (fun n : ℕ =>
      4 * Real.exp (-(n / 32 : ℝ)) + cost q / n) atTop (𝓝 0) := by
    simpa only [mul_zero, add_zero, Function.comp_def] using
      ((Real.tendsto_exp_neg_atTop_nhds_zero.comp
        ((tendsto_natCast_atTop_atTop (R := ℝ)).atTop_div_const
          (by norm_num : (0 : ℝ) < 32))).const_mul (4 : ℝ)).add
        (tendsto_const_div_atTop_nhds_zero_nat (cost q))
  have hf : Tendsto (fun n => (Limits.weightLaw n (m n)).real
      (common (J n) q)ᶜ) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
      (Eventually.of_forall fun _ => measureReal_nonneg) ?_
    exact (eventually_gt_atTop 0).mono fun n hn => common_failure hn (J n) hq
  have he (n : ℕ) : (Limits.weightLaw n (m n)).real (common (J n) q)ᶜ =
      1 - (Limits.weightLaw n (m n)).real (common (J n) q) :=
    probReal_compl_eq_one_sub (common_meas n (J n) q)
  simpa only [he, sub_sub_cancel, sub_zero] using
    (tendsto_const_nhds (x := (1 : ℝ))).sub hf

end TensorEngine.Core.LookupShare
end
