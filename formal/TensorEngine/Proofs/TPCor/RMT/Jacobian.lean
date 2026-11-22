import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Matrix.PosDef
import TensorEngine.Proofs.CLT.GaussianMeanDerivative
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.ProgramsAS.Cor
import TensorEngine.Proofs.Rates.MeasMs
import TensorEngine.Proofs.TPCor.RMT.FreeProductMoments
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

variable {d n : ℕ}

/-- The square weights start after the fixed-fan-in input layer of Limits.pre [J:27–39]. -/
def bodyRaw (d n : ℕ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Square n
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Square n) (bodyRaw d n s p.1) (Matrix.of p.2)

def gates (φ g : ℝ → ℝ) (x : Fin d → ℝ) :
    (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Fin n → ℝ
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Fin n → ℝ) (gates φ g x s p.1)
      (fun i => g (Limits.pre d n 1 φ x s p.1 i))

theorem gates_apply (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (j : Fin s) (i : Fin n) : gates φ g x s p j i = g (gates φ id x s p j i) := by
  sorry

/-- The ordered body product uses the supplied gate at each executed preactivation. -/
def bodyGateProduct (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    Square n :=
  ((List.ofFn fun j : Fin s => ((Real.sqrt n)⁻¹ • bodyRaw d n s p j) *
    Matrix.diagonal (gates φ g x s p j)).reverse).prod

def bodyGram (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  let J := bodyGateProduct φ g x s p
  J.conjTranspose * J

theorem bodyGram_hermitian (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    (bodyGram φ g x s p).IsHermitian := Matrix.isHermitian_conjTranspose_mul_self _

def bodyMap (φ : ℝ → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → (Fin n → ℝ) → Fin n → ℝ
  | 0, _ => id
  | s + 1, p => fun h => Ops.linear ((Real.sqrt n)⁻¹) p.2 (fun i => φ (bodyMap φ s p.1 h i))

def firstPre (φ : ℝ → ℝ) (x : Fin d → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin n → ℝ
  | 0, p => Limits.pre d n 1 φ x 0 p
  | s + 1, p => firstPre φ x s p.1

def derivativeMatrix (φ : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  Matrix.of fun i j => (fderiv ℝ (bodyMap φ s p) (firstPre φ x s p)) (Pi.single j 1) i

/-- At differentiable executed preactivations the matrix product is the derivative of the body [J:27–36]. -/
theorem bodyGateProduct_derivative (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (hg : ∀ j i, HasDerivAt φ (g (gates φ id x s p j i)) (gates φ id x s p j i)) :
    ∃ L : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ), HasFDerivAt (bodyMap φ s p) L (firstPre φ x s p) ∧
      ∀ v, L v = (bodyGateProduct φ g x s p).mulVec v := by
  sorry

def gateMoment (φ g : ℝ → ℝ) (x : Fin d → ℝ) (j k : ℕ) : ℝ :=
  let q := Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j
  Limits.gaussAvg (fun z => g z ^ (2 * k)) q.toNNReal

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [probP : IsProbabilityMeasure P]

structure MLPDraw (P : Measure Ω) (d s : ℕ) where
  raw : (n : ℕ) → Ω → Limits.Space d (n + 1) (s + 1)
  law : ∀ n, MeasurePreserving (raw n) P (Limits.law d (n + 1) (s + 1))

/-- A marginal of the executed product law supplies exactly the independent body matrices [J:39]. -/
theorem body_weight_law {s : ℕ} (X : MLPDraw P d s) (n : ℕ) :
    MeasurePreserving (fun ω (a : Programs.Idx s (n + 1)) =>
      bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2) P (Programs.matsLaw s (n + 1)) := by
  sorry

/-- The gate may be a bounded Borel version of a weak derivative, including a specified value at an atom. -/
structure GateData (φ g : ℝ → ℝ) : Prop where
  activation_measurable : Measurable φ
  activation_growth : ∃ C : ℝ, ∃ p : ℕ, ∀ x, |φ x| ≤ C * (1 + |x|) ^ p
  gate_measurable : Measurable g
  gate_bound : ∃ R : ℝ, ∀ x, |g x| ≤ R

section Forward

open Limits Rate
open scoped ENNReal

/-- At a variance atom the empirical variance must eventually equal zero exactly. -/
private def varianceNhds (q : ℝ) : Filter ℝ := if q = 0 then pure q else 𝓝 q

/-- The input energy concentrates in every relevant neighborhood of the population variance. -/
private def inputEnergyRate (φ : ℝ → ℝ) (x : Fin d → ℝ) (l : ℕ) (q : ℝ) : Prop :=
  ∀ U ∈ varianceNhds q, InvSqRate fun n => law d (n + 1) l
    {p | Ops.meanSquare _ (post d (n + 1) 1 φ x l p) ∉ U}

/-- Integrate a conditional iid row bound against the executed prefix law. -/
private lemma pre_event_rate {φ : ℝ → ℝ} (hφ : Measurable φ) {x : Fin d → ℝ} {l : ℕ}
    {q : ℝ} (hQ : inputEnergyRate φ x l q) (B : (m : ℕ) → Set (Fin m → ℝ))
    (hB : ∀ m, MeasurableSet (B m)) {C : ℝ≥0∞} (hC : C ≠ ⊤)
    (h : ∀ᶠ v in varianceNhds q, ∀ m : ℕ, 0 < m →
      (Measure.pi fun _ : Fin m => gaussianReal 0 v.toNNReal) (B m) ≤ C / (m : ℝ≥0∞) ^ 2) :
    InvSqRate fun n => law d (n + 1) (l + 1) (pre d (n + 1) 1 φ x l ⁻¹' B (n + 1)) := by
  let U : Set ℝ := {v | ∀ m : ℕ, 0 < m →
    (Measure.pi fun _ : Fin m => gaussianReal 0 v.toNNReal) (B m) ≤ C / (m : ℝ≥0∞) ^ 2}
  refine rateIdeal_invSqRate.mono ?_ (rateIdeal_invSqRate.add (hQ U h)
    (rateIdeal_invSqRate.inv_sq C hC))
  intro n
  let m := n + 1
  let μ := law d m l
  let a := post d m 1 φ x l
  let bad : Set (Space d m l) := {p | Ops.meanSquare _ (a p) ∉ U}
  let E := toMeasurable μ bad
  let b := C / (m : ℝ≥0∞) ^ 2
  have hpre := Rates.measurable_pre d m 1 hφ x l
  have hmap (p : Space d m l) : MeasurePreserving (fun W => pre d m 1 φ x l (p, W))
      (weightLaw m (fanIn d m l)) (Measure.pi fun _ : Fin m =>
        gaussianReal 0 (Ops.meanSquare _ (a p)).toNNReal) := by
    refine ⟨hpre.comp measurable_prodMk_left, ?_⟩
    simpa only [pre, factor_sq_sum, one_pow, one_mul, a] using
      (map_linear_gaussian (m := m) (1 / Real.sqrt (fanIn d m l)) (a p))
  change (μ.prod (weightLaw m (fanIn d m l))) (pre d m 1 φ x l ⁻¹' B m) ≤
    μ bad + C / ((n : ℝ≥0∞) + 1) ^ 2
  rw [show (n : ℝ≥0∞) + 1 = (m : ℝ≥0∞) by simp [m]]
  rw [Measure.prod_apply (hpre (hB m))]
  calc
    _ ≤ ∫⁻ p, E.indicator 1 p + b ∂μ := by
      apply lintegral_mono
      intro p
      by_cases hp : p ∈ E
      · rw [Set.indicator_of_mem hp]
        exact prob_le_one.trans (le_add_of_nonneg_right zero_le)
      · rw [Set.indicator_of_notMem hp, zero_add]
        have hu : Ops.meanSquare _ (a p) ∈ U := by
          by_contra hb
          exact hp (subset_toMeasurable μ bad hb)
        change (weightLaw m _) ((fun W => pre d m 1 φ x l (p, W)) ⁻¹' B m) ≤ b
        rw [(hmap p).measure_preimage (hB m).nullMeasurableSet]
        exact hu m (Nat.zero_lt_succ n)
    _ = μ bad + b := by
      rw [lintegral_add_right _ measurable_const, lintegral_indicator_one (measurableSet_toMeasurable μ bad),
        lintegral_const, measure_univ, mul_one, measure_toMeasurable]

/-- Borel Gaussian averages vary continuously at positive variance and are evaluated exactly at the atom. -/
private lemma gaussAvg_variance_tendsto {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ z, |f z| ≤ C * (1 + |z| ^ p)) {q : ℝ} (hq : 0 ≤ q) :
    Tendsto (fun v : ℝ => gaussAvg f v.toNNReal) (varianceNhds q) (𝓝 (gaussAvg f q.toNNReal)) := by
  by_cases hz : q = 0
  · rw [varianceNhds, if_pos hz]
    exact tendsto_pure_nhds _ _
  · rw [varianceNhds, if_neg hz]
    exact (CLT.gaussAvg_hasDerivAt hm hf (lt_of_le_of_ne hq (Ne.symm hz))).continuousAt

/-- The conditional fourth-moment bound gives summable tails for a fixed Borel forward test. -/
private lemma pre_test_rate {φ f : ℝ → ℝ} (hφ : Measurable φ) {x : Fin d → ℝ} {l : ℕ}
    {q : ℝ} (hq : 0 ≤ q) (hQ : inputEnergyRate φ x l q) (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ z, |f z| ≤ C * (1 + |z| ^ p)) (ε : ℝ) (hε : 0 < ε) :
    InvSqRate fun n => law d (n + 1) (l + 1)
      {u | ε ≤ |(∑ i, f (pre d (n + 1) 1 φ x l u i)) / (n + 1 : ℕ) - gaussAvg f q.toNNReal|} := by
  let G := fun v : ℝ => gaussAvg f v.toNNReal
  let F := fun z : ℝ => (f z ^ 2) ^ 2
  let H := fun v : ℝ => gaussAvg F v.toNNReal
  have hmF : Measurable F := (hm.pow_const 2).pow_const 2
  have hfF := growth_sq (growth_sq hf)
  have hG : Tendsto G (varianceNhds q) (𝓝 (G q)) := gaussAvg_variance_tendsto hm hf hq
  have hH : Tendsto H (varianceNhds q) (𝓝 (H q)) := gaussAvg_variance_tendsto hmF hfF hq
  let K := 8 ^ 4 * (H q + 1) / (ε / 2) ^ 4
  let B := fun m : ℕ => {y : Fin m → ℝ | ε ≤ |(∑ i, f (y i)) / m - G q|}
  refine pre_event_rate hφ hQ B (fun m => measurableSet_le measurable_const
    (((Finset.measurable_sum _ fun i _ => hm.comp (measurable_pi_apply i)).div_const _).sub_const _).abs)
    (C := ENNReal.ofReal K) ENNReal.ofReal_ne_top ?_
  filter_upwards [(Metric.tendsto_nhds.mp hG) _ (half_pos hε),
    hH.eventually (Iio_mem_nhds (by linarith : H q < H q + 1))] with v hmean hfour
  have hmean' : |G v - G q| < ε / 2 := by simpa only [Real.dist_eq] using hmean
  intro m hmpos
  let ν := gaussianReal 0 v.toNNReal
  have he (z : ℝ) : |f z| ^ 4 = F z := by
    change |f z| ^ 4 = (f z ^ 2) ^ 2
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs]
  have hint : Integrable F ν := integrable_of_growth hmF hfF _
  have hL : MemLp f 4 ν := by
    refine (integrable_norm_rpow_iff hm.aestronglyMeasurable (by norm_num) (by norm_num)).1 ?_
    have hp : (4 : ENNReal).toReal = ((4 : ℕ) : ℝ) := by norm_num
    simpa only [hp, Real.rpow_natCast, Real.norm_eq_abs, he] using hint
  have htail := VardimReal.Forward.iid_average_tail_even ν f (s := 2) (by norm_num) hm
    (by convert hL using 1 <;> norm_num) (half_pos hε) hmpos
  rw [show 4 * ((2 : ℕ) : ℝ) = 8 by norm_num] at htail
  have hsub : B m ⊆ {y : Fin m → ℝ | ε / 2 ≤ |(∑ i, f (y i)) / m - G v|} := by
    intro y hy
    change ε ≤ |(∑ i, f (y i)) / m - G q| at hy
    change ε / 2 ≤ _
    linarith only [hy, hmean', abs_sub_le ((∑ i, f (y i)) / m) (G v) (G q)]
  rw [← ofReal_div_sq K hmpos.ne']
  refine (measure_mono hsub).trans (htail.trans (ENNReal.ofReal_le_ofReal ?_))
  change 8 ^ 4 * (∫ z, |f z| ^ 4 ∂ν) / ((ε / 2) ^ 4 * (m : ℝ) ^ 2) ≤ K / (m : ℝ) ^ 2
  simp_rw [he]
  rw [← div_div]
  exact div_le_div_of_nonneg_right (div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_left (le_of_lt (show H v < H q + 1 from hfour)) (by norm_num))
    (by positivity)) (sq_nonneg _)

/-- With matching variance type, all finite rows avoid any fixed null set of the limit law. -/
private lemma pre_null_rate {φ : ℝ → ℝ} (hφ : Measurable φ) {x : Fin d → ℝ} {l : ℕ}
    {q : ℝ} (hq : 0 ≤ q) (hQ : inputEnergyRate φ x l q) {B : Set ℝ}
    (hB : MeasurableSet B) (hnull : gaussianReal 0 q.toNNReal B = 0) :
    InvSqRate fun n => law d (n + 1) (l + 1)
      {p | ∃ i, pre d (n + 1) 1 φ x l p i ∈ B} := by
  let hits := fun m : ℕ => {y : Fin m → ℝ | ∃ i, y i ∈ B}
  have eh (m : ℕ) : hits m = ⋃ i : Fin m, (fun y : Fin m → ℝ => y i) ⁻¹' B := by
    ext y
    simp [hits]
  have hm (m : ℕ) : MeasurableSet (hits m) := by
    rw [eh]
    exact MeasurableSet.iUnion fun i => (measurable_pi_apply i) hB
  refine pre_event_rate hφ hQ hits hm (C := 0) (by simp) ?_
  have hv : ∀ᶠ v in varianceNhds q, gaussianReal 0 v.toNNReal B = 0 := by
    by_cases hz : q = 0
    · simpa only [varianceNhds, if_pos hz, eventually_pure] using hnull
    · have hpos := lt_of_le_of_ne hq (Ne.symm hz)
      have hvol := gaussianReal_absolutelyContinuous' 0 (Real.toNNReal_pos.mpr hpos).ne' hnull
      rw [varianceNhds, if_neg hz]
      filter_upwards [Ioi_mem_nhds hpos] with v hv
      exact gaussianReal_absolutelyContinuous 0 (Real.toNNReal_pos.mpr hv).ne' hvol
  filter_upwards [hv] with v hv
  intro m _
  rw [eh, measure_iUnion_null (fun i => Measure.pi_eval_preimage_null (μ := fun _ : Fin m =>
    gaussianReal 0 v.toNNReal) (i := i) hv), zero_div]

/-- The forward variance recursion propagates concentration, including exact collapse at a zero kernel. -/
private lemma post_energy_rate {φ g : ℝ → ℝ} (hg : GateData φ g) (x : Fin d → ℝ) (l : ℕ) :
    inputEnergyRate φ x l (kernel 1 φ (Ops.meanSquare d x) l) := by
  obtain ⟨C, p, hφ⟩ := hg.activation_growth
  have hC : 0 ≤ C := by simpa using (abs_nonneg _).trans (hφ 0)
  have hpoly (z : ℝ) : |φ z| ≤ (C * 2 ^ p) * (1 + |z| ^ p) := by
    refine (hφ z).trans ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (by simpa using one_add_pow_le |z| (abs_nonneg z) p) hC
  induction l with
  | zero =>
    intro U hU
    have hx : Ops.meanSquare d x ∈ U := by
      simp only [kernel, one_pow, one_mul, varianceNhds] at hU
      split at hU
      · exact hU
      · exact mem_of_mem_nhds hU
    refine ⟨0, by simp, fun n _ => ?_⟩
    simp [post, fanIn, hx]
  | succ l ih =>
    let q := kernel 1 φ (Ops.meanSquare d x) l
    let Q := gaussAvg (fun z => φ z ^ 2) q.toNNReal
    have hq : 0 ≤ q := kernel_nonneg 1 φ (Ops.meanSquare_nonneg d x) l
    have eQ : kernel 1 φ (Ops.meanSquare d x) (l + 1) = Q := by simp [kernel, Q, q]
    rw [eQ]
    intro U hU
    by_cases hz : Q = 0
    · have h0 : (0 : ℝ) ∈ U := by simpa [varianceNhds, hz] using hU
      have hvan : ∀ᵐ z ∂gaussianReal 0 q.toNNReal, φ z ^ 2 = 0 :=
        (integral_eq_zero_iff_of_nonneg (fun z => sq_nonneg (φ z))
          (integrable_of_growth (hg.activation_measurable.pow_const 2) (growth_sq hpoly) _)).1 hz
      have hn := pre_null_rate hg.activation_measurable hq ih
        (B := {z | φ z ^ 2 ≠ 0}) (measurableSet_eq_fun (hg.activation_measurable.pow_const 2) measurable_const).compl
        (measure_eq_zero_iff_ae_notMem.2 (hvan.mono fun _ h hn => hn h))
      refine rateIdeal_invSqRate.mono (fun n => measure_mono ?_) hn
      intro u hu
      by_contra h
      have hrow (i : Fin (n + 1)) : φ (pre d (n + 1) 1 φ x l u i) ^ 2 = 0 := by
        by_contra hi
        exact h ⟨i, hi⟩
      apply hu
      rw [Ops.meanSquare_eq]
      change (∑ i, φ (pre d (n + 1) 1 φ x l u i) ^ 2) / (n + 1 : ℕ) ∈ U
      simpa only [hrow, Finset.sum_const_zero, zero_div] using h0
    · have hN : U ∈ 𝓝 Q := by simpa [varianceNhds, hz] using hU
      obtain ⟨ε, hε, hball⟩ := Metric.mem_nhds_iff.mp hN
      have ht := pre_test_rate hg.activation_measurable hq ih (hg.activation_measurable.pow_const 2)
        (growth_sq hpoly) ε hε
      refine rateIdeal_invSqRate.mono (fun n => measure_mono ?_) ht
      intro u hu
      apply le_of_not_gt
      intro h
      apply hu
      rw [Ops.meanSquare_eq]
      apply hball
      simpa only [Metric.mem_ball, Real.dist_eq] using h

/-- Each gate reads a prefix draw with the original product law. -/
private lemma gate_prefix_draw {s : ℕ} (X : MLPDraw P d s) (φ g : ℝ → ℝ) (x : Fin d → ℝ)
    (j : Fin s) : ∃ Y : MLPDraw P d j.val, ∀ n ω i,
      gates φ g x s (X.raw n ω) j i = g (pre d (n + 1) 1 φ x j (Y.raw n ω) i) := by
  induction s with
  | zero => exact j.elim0
  | succ s ih =>
    let Z : MLPDraw P d s := ⟨fun n ω => (X.raw n ω).1, fun n =>
      (measurePreserving_fst (μ := law d (n + 1) (s + 1))
        (ν := weightLaw (n + 1) (n + 1))).comp (X.law n)⟩
    refine Fin.lastCases ?_ (fun a => ?_) j
    · exact ⟨Z, fun n ω i => by simp [gates, Z, Fin.snoc_last]⟩
    · obtain ⟨Y, hY⟩ := ih Z a
      exact ⟨Y, fun n ω i => by simpa only [gates, Fin.snoc_castSucc] using hY n ω i⟩

end Forward

/-- Gaussian layers avoid derivative exceptions except at zero-variance inputs [N:60–71, J:73–76]. -/
theorem bodyGateProduct_eq_derivative_as {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
      let p := X.raw n ω
      DifferentiableAt ℝ (bodyMap φ s p) (firstPre φ x s p) ∧
        derivativeMatrix φ x s p = bodyGateProduct φ g x s p := by
  classical
  have hgate (j : Fin s) : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      HasDerivAt φ (g (gates φ id x s (X.raw n ω) j i)) (gates φ id x s (X.raw n ω) j i) := by
    obtain ⟨Y, hY⟩ := gate_prefix_draw X φ id x j
    let q := Limits.kernel 1 φ (Ops.meanSquare d x) j
    have hq : 0 ≤ q := Limits.kernel_nonneg 1 φ (Ops.meanSquare_nonneg d x) j
    have hgood : ∀ᵐ z ∂gaussianReal 0 q.toNNReal, HasDerivAt φ (g z) z := by
      by_cases hpos : 0 < q
      · exact (gaussianReal_absolutelyContinuous 0 (Real.toNNReal_pos.mpr hpos).ne').ae_le hder
      · have heq : q = 0 := le_antisymm (le_of_not_gt hpos) hq
        rw [heq, Real.toNNReal_zero, gaussianReal_zero_var, ae_dirac_eq]
        exact (hzero j).resolve_left (by simpa only [q, Ops.meanSquare_eq] using hpos)
    obtain ⟨B, hsub, hB, hnull⟩ := exists_measurable_superset_of_null (ae_iff.mp hgood)
    let bad := fun n => {p | ∃ i, Limits.pre d (n + 1) 1 φ x j p i ∈ B}
    have hr : Rate.InvSqRate (fun n => Limits.law d (n + 1) (j.val + 1) (bad n)) :=
      pre_null_rate hg.activation_measurable hq (post_energy_rate hg x j) hB hnull
    have ha := ProgramsAS.ae_eventually_of_summable (A := bad)
      (Rate.invSq_summable (fun _ => prob_le_one) hr) P Y.raw
      (fun n => (Y.law n).measurable) (fun n => (Y.law n).map_eq)
    filter_upwards [ha] with ω hω
    filter_upwards [hω] with n hn
    intro i
    rw [hY n ω i]
    by_contra h
    exact hn ⟨i, hsub h⟩
  filter_upwards [ae_all_iff.2 hgate] with ω hω
  filter_upwards [eventually_all.2 hω] with n hn
  obtain ⟨L, hL, hv⟩ := bodyGateProduct_derivative φ g x s (X.raw n ω) hn
  refine ⟨hL.differentiableAt, ?_⟩
  ext i j
  change (fderiv ℝ (bodyMap φ s (X.raw n ω)) (firstPre φ x s (X.raw n ω)) (Pi.single j 1)) i = _
  rw [hL.fderiv, hv, Matrix.mulVec_single_one]

/-- The Borel forward master theorem gives each squared-gate marginal, including zero variances [N:60–71, J:58]. -/
theorem mlp_gate_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (j : Fin s) (k : ℕ) :
    ASLimit P (fun n ω => (∑ i, gates φ g x s (X.raw n ω) j i ^ (2 * k)) / (n + 1 : ℕ))
      (gateMoment φ g x j k) := by
  obtain ⟨Y, hY⟩ := gate_prefix_draw X φ g x j
  obtain ⟨R, hR⟩ := hg.gate_bound
  let f := fun z => g z ^ (2 * k)
  have hf (z : ℝ) : |f z| ≤ R ^ (2 * k) * (1 + |z| ^ 0) := by
    have hR0 : 0 ≤ R := (abs_nonneg _).trans (hR 0)
    rw [show |f z| = |g z| ^ (2 * k) from abs_pow _ _, pow_zero]
    linarith [pow_le_pow_left₀ (abs_nonneg _) (hR z) (2 * k), pow_nonneg hR0 (2 * k)]
  have h := ProgramsAS.ae_tendsto_of_invSq
    (X := fun n u => (∑ i, f (Limits.pre d (n + 1) 1 φ x j u i)) / (n + 1 : ℕ))
    (fun ε hε => pre_test_rate hg.activation_measurable
      (Limits.kernel_nonneg 1 φ (Ops.meanSquare_nonneg d x) j) (post_energy_rate hg x j)
      (hg.gate_measurable.pow_const (2 * k)) hf ε hε) P Y.raw
    (fun n => (Y.law n).measurable) (fun n => (Y.law n).map_eq)
  simpa only [ASLimit, gateMoment, Ops.meanSquare_eq, hY, f] using h

/-- The normalized body Gram power is the matrix word to which the joint planar law applies [J:32–36]. -/
theorem bodyGram_word (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s k : ℕ) (p : Limits.Space d n (s + 1)) :
    normalizedTrace (bodyGram φ g x s p ^ k) =
      wordTrace (gramWord s k) (fun j => (Real.sqrt n)⁻¹ • bodyRaw d n s p j)
        (fun j => Matrix.diagonal (gates φ g x s p j)) := by
  sorry

/-- The finite Gram moment polynomial preserves almost-sure convergence of the separate gate moments [J:46–57]. -/
theorem gram_word_limit {s : ℕ} {W : (n : ℕ) → Ω → Fin s → Square (n + 1)}
    {b : (n : ℕ) → Ω → Fin s → Fin (n + 1) → ℝ} {a : Fin s → ℕ → ℝ}
    (h : PlanarAS P W (fun n ω j => Matrix.diagonal (b n ω j)))
    (hm : ∀ j k, ASLimit P (fun n ω => (∑ i, b n ω j i ^ (2 * k)) / (n + 1 : ℕ)) (a j k))
    (k : ℕ) : ASLimit P (fun n ω => wordTrace (gramWord s k) (W n ω)
      (fun j => Matrix.diagonal (b n ω j))) (productMoments a k) := by
  sorry

/-- The squared singular moments of the body follow from its gate marginals and circular weights [J:46–57]. -/
theorem bodyGram_trace_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x s (X.raw n ω) ^ k))
      (productMoments (fun j : Fin s => gateMoment φ g x j) k) := by
  let Y : SquareDraw P s :=
    ⟨fun n ω a => bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2, body_weight_law X⟩
  let b := fun n ω => gates φ g x s (X.raw n ω)
  obtain ⟨R, hR⟩ := hg.gate_bound
  have hb (n ω j i) : |b n ω j i| ≤ R := by
    change |gates φ g x s (X.raw n ω) j i| ≤ R
    rw [gates_apply φ g x s (X.raw n ω) j i]
    exact hR _
  have h := gram_word_limit (diagonal_planarAS Y b R hb) (mlp_gate_moments X hd hg x) k
  simp only [bodyGram_word]
  exact h

/-- Uniformly bounded gates and the Gaussian operator tail bound the eventual Gram spectra [X:73–77]. -/
theorem bodyGram_spectral_bound {s : ℕ} (X : MLPDraw P d s) {φ g : ℝ → ℝ}
    (hg : ∃ R : ℝ, ∀ z, |g z| ≤ R)
    (x : Fin d → ℝ) : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      (bodyGram_hermitian φ g x s (X.raw n ω)).eigenvalues i ∈ Set.Icc 0 R := by
  sorry

include probP in
/-- Compact Gram spectra and convergent moments give a unique compactly supported positive law [R:21–37]. -/
theorem existsUnique_gram_law {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {a : ℕ → ℝ}
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (a k)) :
    ∃! ν : Measure ℝ, CompactLaw ν ∧ (∀ᵐ x ∂ν, 0 ≤ x) ∧ ∀ k, moment ν k = a k := by
  sorry

/-- Positive Gram ESD convergence pushes forward to the singular values by square root [J:32–36]. -/
theorem weakAS_sqrt {μ : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (hp : ∀ n ω, ∀ᵐ x ∂(μ n ω), 0 ≤ x) (hν : ∀ᵐ x ∂ν, 0 ≤ x) :
    WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  sorry

/-- The body Gram ESD and singular-value ESD converge to the squared-gate free product and its square root [J:73–83, thm:JacSVMLP corrected]. -/
theorem mlp_body_gate_spectra {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) :
    let μ := fun n ω => esd (bodyGram_hermitian φ g x s (X.raw n ω))
    ∃! ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  let hA := fun n ω => bodyGram_hermitian φ g x s (X.raw n ω)
  have hm := bodyGram_trace_moments X hd hg x
  obtain ⟨ν, hν, hu⟩ := existsUnique_gram_law hA (bodyGram_spectral_bound X (φ := φ) hg.gate_bound x) hm
  have hw := weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => bodyGram φ g x s (X.raw n ω)) hA hν.1
    (fun k => by
      rw [hν.2.2 k]
      exact hm k)
  refine ⟨ν, ⟨hν, hw, weakAS_sqrt hw ?_ hν.2.1⟩, fun y hy => hu y hy.1⟩
  intro n ω
  exact ae_esd_of_eigenvalues (hA n ω)
    (Matrix.eigenvalues_conjTranspose_mul_self_nonneg (bodyGateProduct φ g x s (X.raw n ω)))

/-- The classical derivative has the Gram and singular-value limits of [J:73–83] with squared gates. -/
theorem mlp_body_derivative_esd {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    let μ := fun n ω => esd (Matrix.isHermitian_conjTranspose_mul_self
      (derivativeMatrix φ x s (X.raw n ω)))
    ∃ ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  obtain ⟨ν, ⟨hν, hw, hs⟩, _⟩ := mlp_body_gate_spectra X hd hg x
  have he : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, esd (bodyGram_hermitian φ g x s (X.raw n ω)) =
      esd (Matrix.isHermitian_conjTranspose_mul_self (derivativeMatrix φ x s (X.raw n ω))) := by
    filter_upwards [bodyGateProduct_eq_derivative_as X hd hg x hder hzero] with ω hω
    exact hω.mono fun n hn => congrArg
      (fun J : Square (n + 1) => esd (Matrix.isHermitian_conjTranspose_mul_self J)) hn.2.symm
  refine ⟨ν, hν, hw.congr he, hs.congr ?_⟩
  filter_upwards [he] with ω hω
  exact hω.mono fun n hn => congrArg (fun ξ : Measure ℝ => ξ.map Real.sqrt) hn

/- [J:79] \Spec{J^{\trsp}J}\asto\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots\boxtimes\mu_{\phi'(Z^{h^{L-1}})}\boxtimes\mump^{\boxtimes(L-1)}
   [J:81] “$\mu_{\phi'(Z^{h^{l}})}$ is the distribution of the random variable $\phi'(Z^{h^{l}})$”.
   L = 2, φ(z) = 2z, g = 2 everywhere: a smooth activation with bounded derivative,
   independent weights [J:39]. J is twice the second-layer matrix. The printed law is MP(1) scaled by 2. -/
theorem linear_gate_square_counterexample (X : MLPDraw P 1 1) :
    let φ := fun z : ℝ => 2 * z
    let g := fun _ : ℝ => (2 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let μ := fun n ω => esd (bodyGram_hermitian φ g x 1 (X.raw n ω))
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x 1 (X.raw n ω))) 4 ∧
      WeakAS P μ ((marchenkoPastur 1).map (fun z => 4 * z)) ∧
      ¬ WeakAS P μ ((marchenkoPastur 1).map (fun z => 2 * z)) := by
  sorry

/- [J:85] “When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.”
   L = 3, φ = id, g = 1, independent [J:39] weights. Matching moment two forces ρ = 2,
   where the third MP moment is 11 and the executed limit is 12. -/
theorem identity_two_weights_counterexample (X : MLPDraw P 1 2) :
    let g := fun _ : ℝ => (1 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let T := fun k : ℕ => fun n ω => normalizedTrace (bodyGram id g x 2 (X.raw n ω) ^ k)
    ASLimit P (T 2) 3 ∧ ASLimit P (T 3) 12 ∧
      ∀ ρ : ℝ, 0 < ρ → ¬ WeakAS P
        (fun n ω => esd (bodyGram_hermitian id g x 2 (X.raw n ω))) (marchenkoPastur ρ) := by
  sorry

/- [J:77] “Then its Jacobian $J=\partial h^L/\partial {h^1} \in \R^{n\times n}$ on a fixed input $\xi \in \R^d$ has the $n\to\infty$ limit”.
   ReLU is the explicit example in [J:75]. With ξ=0 and L=2 the first preactivation is exactly zero. -/
theorem relu_zero_input_body_nondifferentiable (X : MLPDraw P 1 1) (n : ℕ) :
    ∀ᵐ ω ∂P, ¬ DifferentiableAt ℝ (bodyMap (fun z => max z 0) 1 (X.raw n ω))
      (firstPre (fun z => max z 0) (fun _ : Fin 1 => 0) 1 (X.raw n ω)) := by
  sorry

end TensorEngine.TPCor.RMT
