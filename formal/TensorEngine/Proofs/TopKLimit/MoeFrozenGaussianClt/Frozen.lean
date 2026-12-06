import Mathlib.Analysis.Calculus.FDeriv.Measurable
import Mathlib.Analysis.Normed.Operator.Prod
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import Mathlib.Tactic.DeriveFintype
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core
import TensorEngine.Proofs.Blocks.GaussRows

/-!
Scalar-*clamped* program on the common iid innovation array. Instead of differentiating an
unrolled V-statistic in pinned rows, keep the finite-dimensional conditioning coefficients as
state. Then P420 astra (5) is just the plug-in expansion of ONE empirical average per stage.
The state includes the empirical projection onto previously revealed transpose directions.
The population and sample use exactly the same GenX slots and matrix labels.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped MatrixOrder Matrix.Norms.L2Operator
noncomputable section

namespace TensorEngine.TopKLimit.B6
open Programs

abbrev Rows (d n : ℕ) := Fin n → Vec d
abbrev rowLaw (d n : ℕ) := Limits.weightLaw n d

def avg {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] {d n : ℕ}
    (f : Vec d → V) (E : Rows d n) : V := (n : ℝ)⁻¹ • ∑ i, f (E i)

/-- A *same-array* expansion; not merely a CLT for each coordinate. -/
def HasInfluence {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [MeasurableSpace V]
    (d : ℕ) (X : ∀ n, Rows d n → V) (x : V) (u : Vec d → V) : Prop :=
  (∀ n, Measurable (X n)) ∧ Measurable u ∧ MemLp u 2 (stdPi d) ∧
    (∫ z, u z ∂stdPi d) = 0 ∧ InProbTo (rowLaw d)
      (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0

def Linearized {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [MeasurableSpace V]
    (d : ℕ) (X : ∀ n, Rows d n → V) (x : V) : Prop :=
  ∃ u, HasInfluence d X x u

section Delta
variable {d : ℕ} {V H : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
  [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
  [NormedAddCommGroup H] [NormedSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
  [FiniteDimensional ℝ H]

/-- At the center x only, uniform in the probe row z (but with polynomial envelope in z).
The derivative includes every occurrence of the old conditioning parameters in the row map. -/
def ProbeTaylor (f : V → Vec d → H) (x : V) : Prop :=
  Measurable (Function.uncurry f) ∧ ∃ D : Vec d → V →L[ℝ] H, Measurable D ∧
    ∃ C : ℝ, ∃ q : ℕ, ∃ r > 0, ∀ z,
    ‖f x z‖ + ‖D z‖ ≤ C * (1 + ‖z‖)^q ∧
    ∀ h : V, ‖h‖ < r → ‖f (x+h) z - f x z - D z h‖ ≤ C * (1 + ‖z‖)^q * ‖h‖^2

def appendIF (f : V → Vec d → H) (x : V) (u : Vec d → V) (z : Vec d) : V × H :=
  (u z, f x z - (∫ w, f x w ∂stdPi d) +
    ∫ w, (fderiv ℝ (fun t => f t w) x) (u z) ∂stdPi d)

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V] [MeasurableSpace H] [BorelSpace H] [FiniteDimensional ℝ H] in
/-- Averaging commutes with continuous linear maps. -/
private lemma avg_clm (L : V →L[ℝ] H) (u : Vec d → V) {n : ℕ} (E : Rows d n) :
    avg (L ∘ u) E = L (avg u E) := by
  simp [avg, map_sum]

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V] in
private lemma avg_sub (f g : Vec d → V) {n : ℕ} (E : Rows d n) :
    avg (fun z => f z - g z) E = avg f E - avg g E := by
  simp [avg, Finset.sum_sub_distrib, smul_sub]

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V] in
private lemma avg_add (f g : Vec d → V) {n : ℕ} (E : Rows d n) :
    avg (fun z => f z + g z) E = avg f E + avg g E := by
  simp [avg, Finset.sum_add_distrib, smul_add]

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V] in
private lemma avg_const {n : ℕ} (hn : 0 < n) (E : Rows d n) (v : V) :
    avg (fun _ => v) E = v := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp [avg, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, hn']

private lemma cvp_dominate {Y Z : ∀ n, Rows d n → ℝ} (hZ : CvP (rowLaw d) Z 0)
    (h : ∀ᶠ n in atTop, ∀ E, |Y n E| ≤ Z n E) : CvP (rowLaw d) Y 0 :=
  cvp_zero_of_le_on (G := fun _ => Set.univ) hZ (by simp) (h.mono fun _ hn E _ => hn E)

/-- Multiplication by a nonnegative tight factor preserves convergence to zero. -/
private lemma tight_mul_cvp {Y Z : ∀ n, Rows d n → ℝ} (hY : Tight (rowLaw d) Y)
    (hY₀ : ∀ n E, 0 ≤ Y n E) (hZ : CvP (rowLaw d) Z 0) :
    CvP (rowLaw d) (fun n E => Y n E * Z n E) 0 := by
  intro ε hε
  refine ENNReal.tendsto_nhds_zero.2 fun δ hδ => ?_
  have hδ₂ := ENNReal.half_pos hδ.ne'
  obtain ⟨B, hB⟩ := hY (δ / 2) hδ₂
  let M := max B 1
  have hM : 0 < M := lt_of_lt_of_le zero_lt_one (le_max_right _ _)
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 (hZ (ε / M) (div_pos hε hM)) _ hδ₂]
    with n hn hn'
  refine (measure_mono (t := {E | B < Y n E} ∪ {E | ε / M ≤ |Z n E - 0|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hn hn').trans (ENNReal.add_halves δ).le))
  intro E hE
  by_contra hb
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, sub_zero, not_le] at hb
  have hh : Y n E * |Z n E| < ε :=
    calc
      _ ≤ M * |Z n E| := mul_le_mul_of_nonneg_right (hb.1.trans (le_max_left _ _)) (abs_nonneg _)
      _ < M * (ε / M) := mul_lt_mul_of_pos_left hb.2 hM
      _ = ε := by field_simp
  exact hh.not_ge (by simpa [abs_mul, abs_of_nonneg (hY₀ n E)] using hE)

private lemma cvp_tight {Z : ∀ n, Rows d n → ℝ} (hZ : CvP (rowLaw d) Z 0) :
    Tight (rowLaw d) Z := by
  intro δ hδ
  refine ⟨1, (ENNReal.tendsto_nhds_zero.1 (hZ 1 zero_lt_one) δ hδ).mono fun n hn => ?_⟩
  exact (measure_mono fun E (hE : 1 < Z n E) => by
    simpa using hE.le.trans (le_abs_self (Z n E))).trans hn

/-- Chebyshev at a root-n threshold gives tightness of a scalar centered average. -/
private lemma scalar_avg_tight {f : Vec d → ℝ} (hf : MemLp f 2 (stdPi d)) :
    Tight (rowLaw d) (fun n E => Real.sqrt n * |avg f E - ∫ z, f z ∂stdPi d|) := by
  refine tight_of_tail fun ε hε => ?_
  let v := Var[f; stdPi d]
  let B := Real.sqrt (v / ε + 1)
  have hv : 0 ≤ v := variance_nonneg _ _
  have hB : 0 < B := Real.sqrt_pos.2 (by positivity)
  have hB₂ : B ^ 2 = v / ε + 1 := Real.sq_sqrt (by positivity)
  refine ⟨B, ?_⟩
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  let T : Set (Rows d n) := {E | B / Real.sqrt n ≤
    |(∑ i, f (E i)) / n - ∫ z, f z ∂stdPi d|}
  have hb : rowLaw d n T ≤ ENNReal.ofReal (v / ((n : ℝ) * (B / Real.sqrt n) ^ 2)) :=
    lln_pi_gen (stdPi d) hf hn (div_pos hB hs)
  rw [div_pow, Real.sq_sqrt hn'.le, mul_div_cancel₀ _ hn'.ne'] at hb
  have hsub : {E : Rows d n | B < Real.sqrt n * |avg f E - ∫ z, f z ∂stdPi d|} ⊆ T := by
    intro E hE
    have hc : B ≤ Real.sqrt n * |avg f E - ∫ z, f z ∂stdPi d| := le_of_lt hE
    change B / Real.sqrt n ≤ |(∑ i, f (E i)) / n - ∫ z, f z ∂stdPi d|
    apply (div_le_iff₀ hs).2
    simpa only [avg, smul_eq_mul, div_eq_inv_mul, mul_comm _ (Real.sqrt n)] using hc
  refine ((measure_mono (μ := rowLaw d n) hsub).trans hb).trans (ENNReal.ofReal_le_ofReal ?_)
  apply (div_le_iff₀ (show 0 < B ^ 2 by positivity)).2
  rw [hB₂, mul_add, mul_one, mul_div_cancel₀ _ hε.ne']
  linarith

omit [MeasurableSpace V] [BorelSpace V] in
/-- Pass from scalar Chebyshev to the norm via any finite coordinate basis. -/
private lemma avg_tight {f : Vec d → V} (hf : MemLp f 2 (stdPi d)) :
    Tight (rowLaw d) (fun n E => Real.sqrt n * ‖avg f E - ∫ z, f z ∂stdPi d‖) := by
  classical
  let e := (Module.finBasis ℝ V).equivFunL
  let L := e.symm.toContinuousLinearMap
  let P i := (ContinuousLinearMap.proj i : (Fin (Module.finrank ℝ V) → ℝ) →L[ℝ] ℝ).comp
    e.toContinuousLinearMap
  let m := ∫ z, f z ∂stdPi d
  have hT := (Tight.sum Finset.univ fun i _ =>
    scalar_avg_tight ((P i).comp_memLp' hf)).const_mul (norm_nonneg L)
  refine Tight.mono (Y' := _) (Eventually.of_forall fun n E => ?_) hT
  have hb : ∀ i, avg (P i ∘ f) E - (∫ z, (P i ∘ f) z ∂stdPi d) =
      P i (avg f E - m) := fun i => by
    rw [avg_clm]
    change P i (avg f E) - (∫ z, P i (f z) ∂stdPi d) = _
    rw [(P i).integral_comp_comm (hf.integrable one_le_two), map_sub]
  simp_rw [hb, ← Finset.mul_sum, ← mul_assoc, mul_comm ‖L‖ (Real.sqrt n), mul_assoc]
  apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg _)
  calc
    ‖avg f E - m‖ = ‖L (e (avg f E - m))‖ := by simp [L]
    _ ≤ ‖L‖ * ‖e (avg f E - m)‖ := L.le_opNorm _
    _ ≤ _ := by
      apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
      have hs : 0 ≤ ∑ j, |P j (avg f E - m)| := Finset.sum_nonneg fun _ _ => abs_nonneg _
      apply (pi_norm_le_iff_of_nonneg (x := e (avg f E - m)) hs).2
      intro i
      exact Finset.single_le_sum (fun j _ => abs_nonneg (P j (avg f E - m)))
        (Finset.mem_univ i)

private lemma unscale_tight {Z : ∀ n, Rows d n → ℝ} (hZ : ∀ n E, 0 ≤ Z n E)
    (h : Tight (rowLaw d) fun n E => Real.sqrt n * Z n E) : CvP (rowLaw d) Z 0 := by
  have ht : Tendsto (fun n : ℕ => (Real.sqrt n)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have hc : CvP (rowLaw d) (fun n _ => (Real.sqrt n)⁻¹) 0 := by
    intro ε hε
    have he := (tendsto_order.1 (continuous_abs.continuousAt.tendsto.comp ht)).2 ε (by simpa)
    apply tendsto_const_nhds.congr'
    filter_upwards [he] with n hn
    rw [show {E : Rows d n | ε ≤ |(Real.sqrt n)⁻¹ - 0|} = ∅ from
      Set.eq_empty_iff_forall_notMem.2 fun E hE => hn.not_ge (by simpa only
        [Set.mem_ofPred_eq, sub_zero, Function.comp_apply] using hE),
      measure_empty]
  refine cvp_dominate (tight_mul_cvp h (fun n E => mul_nonneg (Real.sqrt_nonneg _) (hZ n E)) hc) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn E
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  rw [abs_of_nonneg (hZ n E)]
  exact le_of_eq (by field_simp)

omit [BorelSpace V] in
private lemma influence_tight {X : ∀ n, Rows d n → V} {x : V} {u : Vec d → V}
    (hu : HasInfluence d X x u) :
    Tight (rowLaw d) fun n E => Real.sqrt n * ‖X n E - x‖ := by
  have h := avg_tight hu.2.2.1
  rw [hu.2.2.2.1] at h
  simp only [sub_zero] at h
  refine Tight.mono (Eventually.of_forall fun n E => ?_) ((cvp_tight hu.2.2.2.2).add h)
  rw [← mul_add]
  apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg _)
  simpa only [add_comm] using norm_le_insert' (X n E - x) (avg u E)

omit [MeasurableSpace H] [BorelSpace H] [FiniteDimensional ℝ H] in
private lemma norm_avg_le {f : Vec d → H} {b : Vec d → ℝ} {n : ℕ} (E : Rows d n)
    (h : ∀ z, ‖f z‖ ≤ b z) : ‖avg f E‖ ≤ avg b E := by
  rw [avg, avg, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), smul_eq_mul]
  exact mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans
    (Finset.sum_le_sum fun i _ => h (E i))) (by positivity)

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V] [MeasurableSpace H] [BorelSpace H] [FiniteDimensional ℝ H] in
private lemma probe_hasFDerivAt {f : V → H} {x : V} {D : V →L[ℝ] H} {B r : ℝ}
    (hr : 0 < r) (h : ∀ a : V, ‖a‖ < r → ‖f (x + a) - f x - D a‖ ≤ B * ‖a‖ ^ 2) :
    HasFDerivAt f D x := by
  rw [hasFDerivAt_iff_isLittleO_nhds_zero, Asymptotics.isLittleO_iff]
  intro ε hε
  have hmin : 0 < min r (ε / (|B| + 1)) := lt_min hr (div_pos hε (by positivity))
  filter_upwards [Metric.ball_mem_nhds (0 : V) hmin] with a ha
  have ha' : ‖a‖ < min r (ε / (|B| + 1)) := by simpa [Metric.mem_ball, dist_eq_norm] using ha
  refine (h a (ha'.trans_le (min_le_left _ _))).trans ?_
  have hb : (|B| + 1) * ‖a‖ ≤ ε := by
    rw [mul_comm]
    exact (le_div_iff₀ (by positivity)).1 (ha'.le.trans (min_le_right _ _))
  have hc : B * ‖a‖ ≤ ε :=
    (mul_le_mul_of_nonneg_right (by linarith [le_abs_self B]) (norm_nonneg _)).trans hb
  rw [pow_two, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right hc (norm_nonneg _)

/-- P420 astra (5)-(6) [M; P423 fixed probe]. Append a row average at the *random* old parameters.
Its influence is the centered fixed probe plus the expected parameter derivative times the old influence. -/
lemma append_average {X : ∀ n, Rows d n → V} {x : V} {u : Vec d → V}
    (hu : HasInfluence d X x u) {f : V → Vec d → H} (hf : ProbeTaylor f x) :
    HasInfluence d (fun n E => (X n E, avg (f (X n E)) E))
      (x, ∫ z, f x z ∂stdPi d) (appendIF f x u) := by
  obtain ⟨hm, hum, hu₂, hu₀, hue⟩ := hu
  obtain ⟨hfm, D, hDm, C, q, r, hr, hb⟩ := hf
  let b := fun z : Vec d => C * (1 + ‖z‖) ^ q
  let m := ∫ z, f x z ∂stdPi d
  let A := ∫ z, D z ∂stdPi d
  let v := fun z => f x z - m + A (u z)
  have hb₀ : ∀ z, 0 ≤ b z := fun z => (by positivity : 0 ≤ ‖f x z‖ + ‖D z‖).trans (hb z).1
  have hb₂ : MemLp b 2 (stdPi d) := by
    have hp : MemLp (fun z : Vec d => (1 + ‖z‖) ^ q) 2 (stdPi d) := by
      cases q with
      | zero => simpa using (memLp_const (μ := stdPi d) (p := 2) (1 : ℝ))
      | succ q => exact memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow q)
    exact hp.const_mul C
  have hfₘ : Measurable (f x) := hfm.comp measurable_prodMk_left
  have hf₂ : MemLp (f x) 2 (stdPi d) := hb₂.of_le hfₘ.aestronglyMeasurable
    (Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hb₀ z)]
      exact (le_add_of_nonneg_right (norm_nonneg _)).trans (hb z).1)
  have hD₂ : MemLp D 2 (stdPi d) := hb₂.of_le hDm.aestronglyMeasurable
    (Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hb₀ z)]
      exact (le_add_of_nonneg_left (norm_nonneg _)).trans (hb z).1)
  have hIF : appendIF f x u = fun z => (u z, v z) := by
    funext z
    refine Prod.ext rfl ?_
    change f x z - m + (∫ w, (fderiv ℝ (fun t => f t w) x) (u z) ∂stdPi d) =
      f x z - m + A (u z)
    apply congrArg ((f x z - m) + ·)
    have hd (w : Vec d) : fderiv ℝ (fun t => f t w) x = D w :=
      (probe_hasFDerivAt hr (hb w).2).fderiv
    simp_rw [hd]
    exact (ContinuousLinearMap.apply ℝ H (u z)).integral_comp_comm (hD₂.integrable one_le_two)
  have hA₂ : MemLp (A ∘ u) 2 (stdPi d) := A.comp_memLp' hu₂
  have hv₂ : MemLp v 2 (stdPi d) := (hf₂.sub (memLp_const m)).add hA₂
  have hvm : Measurable v := (hfₘ.sub measurable_const).add (A.continuous.measurable.comp hum)
  have hv₀ : (∫ z, v z ∂stdPi d) = 0 := by
    change (∫ z, ((f x - (fun _ : Vec d => m)) z) + (A ∘ u) z ∂stdPi d) = 0
    rw [integral_add ((hf₂.integrable one_le_two).sub (integrable_const m))
      (hA₂.integrable one_le_two)]
    change (∫ z, f x z - m ∂stdPi d) + (∫ z, A (u z) ∂stdPi d) = 0
    rw [integral_sub (hf₂.integrable one_le_two) (integrable_const m),
      A.integral_comp_comm (hu₂.integrable one_le_two), hu₀, map_zero]
    simp [← show (∫ z, f x z ∂stdPi d) = m from rfl]
  rw [hIF]
  refine ⟨fun n => (hm n).prodMk ?_, hum.prodMk hvm, ?_, ?_, ?_⟩
  · unfold avg
    exact measurable_const.smul (Finset.measurable_sum _ fun i _ =>
      hfm.comp ((hm n).prodMk (measurable_pi_apply i)))
  · exact (hu₂.norm.add hv₂.norm).of_le (hum.prodMk hvm).aestronglyMeasurable (Eventually.of_forall
      fun z => by
        simp only [Prod.norm_def, Pi.add_apply]
        rw [Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ ‖u z‖ + ‖v z‖)]
        exact max_le (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (norm_nonneg _)))
  · apply Prod.ext
    · exact ((ContinuousLinearMap.fst ℝ V H).integral_comp_comm (hu₂.integrable one_le_two |>.prodMk
        (hv₂.integrable one_le_two))).symm.trans hu₀
    · exact ((ContinuousLinearMap.snd ℝ V H).integral_comp_comm (hu₂.integrable one_le_two |>.prodMk
        (hv₂.integrable one_le_two))).symm.trans hv₀
  let h n (E : Rows d n) := X n E - x
  let S n (E : Rows d n) := Real.sqrt n * ‖h n E‖
  let err n (E : Rows d n) := Real.sqrt n * ‖h n E - avg u E‖
  have ht : Tight (rowLaw d) S := influence_tight ⟨hm, hum, hu₂, hu₀, hue⟩
  have hh : CvP (rowLaw d) (fun n E => ‖h n E‖) 0 :=
    unscale_tight (fun _ _ => norm_nonneg _) ht
  have hA : CvP (rowLaw d) (fun n E => ‖avg D E - A‖) 0 :=
    unscale_tight (fun _ _ => norm_nonneg _) (avg_tight hD₂)
  have hB : CvP (rowLaw d) (fun n E => avg b E) (∫ z, b z ∂stdPi d) :=
    (CvP.pi_mean (stdPi d) hb₂).congr fun n E => by
      simp only [avg, smul_eq_mul, div_eq_inv_mul]
  have hB' : CvP (rowLaw d) (fun n E => avg b E - ∫ z, b z ∂stdPi d) 0 :=
    (hB.sub (CvP.const _)).congr_lim (sub_self _)
  have hbavg₀ (n : ℕ) (E : Rows d n) : 0 ≤ avg b E :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => hb₀ (E i))
  have htB : Tight (rowLaw d) (fun n E => avg b E) :=
    Tight.mono (Eventually.of_forall fun n E => le_of_eq (sub_add_cancel _ _).symm)
      ((cvp_tight hB').add (tight_const (∫ z, b z ∂stdPi d)))
  have hSB : Tight (rowLaw d) (fun n E => S n E * avg b E) :=
    ht.mul htB hbavg₀
  have hS₀ : ∀ n E, 0 ≤ S n E := fun _ _ => mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
  have hT := tight_mul_cvp hSB (fun n E => mul_nonneg (hS₀ n E) (hbavg₀ n E)) hh
  have hL := tight_mul_cvp ht hS₀ hA
  have he : CvP (rowLaw d) err 0 := hue
  have hE := ((CvP.const (μ := rowLaw d) ‖A‖).mul he).congr_lim (mul_zero _)
  let Z n (E : Rows d n) := err n E + S n E * avg b E * ‖h n E‖ +
    S n E * ‖avg D E - A‖ + ‖A‖ * err n E
  let G n : Set (Rows d n) := {E | ‖h n E‖ < r}
  let T n (E : Rows d n) := Real.sqrt n * ‖(X n E, avg (f (X n E)) E) -
    (x, m) - avg (fun z => (u z, v z)) E‖
  change CvP (rowLaw d) T 0
  have hZ : CvP (rowLaw d) Z 0 :=
    ((((he.add hT).congr_lim (zero_add 0)).add hL).congr_lim (zero_add 0)).add hE
      |>.congr_lim (zero_add 0)
  refine cvp_zero_of_le_on (μ := rowLaw d) (Y := T) (Z := Z) (G := G) hZ ?_ ?_
  · simpa only [G, Set.compl_ofPred, not_lt, sub_zero, abs_of_nonneg (norm_nonneg _)] using hh r hr
  filter_upwards [eventually_gt_atTop 0] with n hn E hEr
  let R := fun z => f (X n E) z - f x z - D z (h n E)
  have hR : ‖avg R E‖ ≤ avg b E * ‖h n E‖ ^ 2 := by
    refine (norm_avg_le (b := fun z => b z * ‖h n E‖ ^ 2) E fun z => ?_).trans_eq ?_
    · have hxe : x + h n E = X n E := by
        dsimp [h]
        abel
      simpa only [R, ← hxe] using (hb z).2 (h n E) hEr
    · simp [avg, smul_eq_mul, Finset.sum_mul, mul_assoc]
  have hvavg : avg v E = avg (f x) E - m + A (avg u E) := by
    rw [show v = fun z => (f x z - m) + (A ∘ u) z from rfl, avg_add, avg_sub, avg_const hn, avg_clm]
  have hRavg : avg R E =
      avg (f (X n E)) E - avg (f x) E - avg D E (h n E) := by
    change avg (fun z => f (X n E) z - f x z - (ContinuousLinearMap.apply ℝ H (h n E) ∘ D) z) E = _
    rw [avg_sub, avg_sub, avg_clm]
    rfl
  have hid : avg (f (X n E)) E - m - avg v E =
      avg R E + (avg D E - A) (h n E) + A (h n E - avg u E) := by
    rw [hvavg, hRavg, sub_apply, A.map_sub (h n E) (avg u E)]
    abel
  have hnorm := calc
    ‖avg (f (X n E)) E - m - avg v E‖
      ≤ ‖avg R E‖ + ‖(avg D E - A) (h n E)‖ + ‖A (h n E - avg u E)‖ := by
        rw [hid]
        exact (norm_add_le _ _).trans (add_le_add_left (norm_add_le _ _) _)
    _ ≤ avg b E * ‖h n E‖ ^ 2 + ‖avg D E - A‖ * ‖h n E‖ +
      ‖A‖ * ‖h n E - avg u E‖ :=
      add_le_add (add_le_add hR ((avg D E - A).le_opNorm _)) (A.le_opNorm _)
  have hp₁ : (avg (fun z => (u z, v z)) E).1 = avg u E := by
    symm
    exact avg_clm (ContinuousLinearMap.fst ℝ V H) (fun z => (u z, v z)) E
  have hp₂ : (avg (fun z => (u z, v z)) E).2 = avg v E := by
    symm
    exact avg_clm (ContinuousLinearMap.snd ℝ V H) (fun z => (u z, v z)) E
  dsimp only [T]
  rw [abs_of_nonneg (by positivity), Prod.norm_def, Prod.fst_sub, Prod.fst_sub, Prod.snd_sub,
    Prod.snd_sub, hp₁, hp₂, mul_max_of_nonneg _ _ (Real.sqrt_nonneg _)]
  change max (err n E) (Real.sqrt n * ‖avg (f (X n E)) E - m - avg v E‖) ≤ Z n E
  dsimp only [Z]
  apply max_le
  · have h₁ := mul_nonneg (mul_nonneg (hS₀ n E) (hbavg₀ n E)) (norm_nonneg (h n E))
    have h₂ := mul_nonneg (hS₀ n E) (norm_nonneg (avg D E - A))
    have h₃ := mul_nonneg (norm_nonneg A)
      (mul_nonneg (Real.sqrt_nonneg n) (norm_nonneg (h n E - avg u E)))
    linarith
  · calc
      _ ≤ Real.sqrt n * (avg b E * ‖h n E‖ ^ 2 + ‖avg D E - A‖ * ‖h n E‖ +
          ‖A‖ * ‖h n E - avg u E‖) := mul_le_mul_of_nonneg_left hnorm (Real.sqrt_nonneg _)
      _ = S n E * avg b E * ‖h n E‖ + S n E * ‖avg D E - A‖ + ‖A‖ * err n E := by
        dsimp [S, err]
        ring
      _ ≤ _ := by linarith [show 0 ≤ err n E from mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)]

/-- P420 astra (6) [M; P422 positive-pivot localization]. Postcompose in a smooth chart;
a different measurable implementation on events of vanishing probability has the same expansion. -/
lemma apply_chart {X : ∀ n, Rows d n → V} {x : V} (hx : Linearized d X x)
    {g : V → H} (hg : DifferentiableAt ℝ g x) {Y : ∀ n, Rows d n → H}
    (hm : ∀ n, Measurable (Y n))
    (he : Tendsto (fun n => rowLaw d n {E | Y n E ≠ g (X n E)}) atTop (𝓝 0)) :
    Linearized d Y (g x) := by
  obtain ⟨u, hu⟩ := hx
  let A := fderiv ℝ g x
  refine ⟨A ∘ u, hm, A.continuous.measurable.comp hu.2.1, A.comp_memLp' hu.2.2.1, ?_, ?_⟩
  · change (∫ z, A (u z) ∂stdPi d) = 0
    rw [A.integral_comp_comm (hu.2.2.1.integrable one_le_two), hu.2.2.2.1, map_zero]
  let S n (E : Rows d n) := Real.sqrt n * ‖X n E - x‖
  have ht : Tight (rowLaw d) S := influence_tight hu
  have hh : CvP (rowLaw d) (fun n E => ‖X n E - x‖) 0 :=
    unscale_tight (fun _ _ => norm_nonneg _) ht
  let R y := g y - g x - A (y - x)
  let q y := ‖y - x‖⁻¹ * ‖R y‖
  have hq : Tendsto q (𝓝 x) (𝓝 0) := hasFDerivAt_iff_tendsto.1 hg.hasFDerivAt
  have hqX : CvP (rowLaw d) (fun n E => q (X n E)) 0 := by
    intro ε hε
    have hlt : ∀ᶠ y in 𝓝 x, q y < ε := (tendsto_order.1 hq).2 ε hε
    obtain ⟨r, hr, hb⟩ := Metric.eventually_nhds_iff_ball.1 hlt
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hh r hr)
      (Eventually.of_forall fun _ => zero_le) (Eventually.of_forall fun n => measure_mono ?_)
    intro E hE
    have hpos : 0 ≤ q (X n E) := mul_nonneg (inv_nonneg.2 (norm_nonneg _)) (norm_nonneg _)
    simp only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg hpos] at hE
    have hge : r ≤ ‖X n E - x‖ := le_of_not_gt fun hlt' =>
      (hb (X n E) (by simpa [Metric.mem_ball, dist_eq_norm] using hlt')).not_ge hE
    simpa [abs_of_nonneg (norm_nonneg _)] using hge
  have hT := tight_mul_cvp ht (fun n E => mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)) hqX
  have hL := ((CvP.const (μ := rowLaw d) ‖A‖).mul (show CvP (rowLaw d)
    (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0 from hu.2.2.2.2)).congr_lim (mul_zero _)
  let T n (E : Rows d n) := Real.sqrt n * ‖Y n E - g x - avg (A ∘ u) E‖
  let Z n (E : Rows d n) := S n E * q (X n E) +
    ‖A‖ * (Real.sqrt n * ‖X n E - x - avg u E‖)
  let G n : Set (Rows d n) := {E | Y n E = g (X n E)}
  change CvP (rowLaw d) T 0
  have hZ : CvP (rowLaw d) Z 0 := (hT.add hL).congr_lim (zero_add 0)
  refine cvp_zero_of_le_on (μ := rowLaw d) (Y := T) (Z := Z) (G := G) hZ ?_ ?_
  · simpa only [G, Set.compl_ofPred] using he
  refine Eventually.of_forall fun n E hE => ?_
  have hR : ‖R (X n E)‖ = ‖X n E - x‖ * q (X n E) := by
    by_cases hz : X n E = x
    · simp [hz, R, q]
    · have hn : ‖X n E - x‖ ≠ 0 := by simpa [sub_eq_zero] using hz
      dsimp only [q]
      rw [← mul_assoc, mul_inv_cancel₀ hn, one_mul]
  have hEq : Y n E - g x - avg (A ∘ u) E =
      R (X n E) + A (X n E - x - avg u E) := by
    rw [show Y n E = g (X n E) from hE, avg_clm, map_sub]
    dsimp [R]
    abel
  dsimp only [T, Z]
  rw [abs_of_nonneg (by positivity), hEq]
  calc
    _ ≤ Real.sqrt n * (‖R (X n E)‖ + ‖A‖ * ‖X n E - x - avg u E‖) :=
      mul_le_mul_of_nonneg_left ((norm_add_le _ _).trans
        (add_le_add_right (A.le_opNorm _) _)) (Real.sqrt_nonneg _)
    _ = _ := by
      rw [hR]
      dsimp [S]
      ring
end Delta

namespace Clamp
variable (p : Tape)
abbrev F := p.clamp p.φ p.star
abbrev S := p.clamp p.ψ p.star

def center (k : ℕ) : GenX.ParG k :=
  GenX.thetaStarG p.mat p.tr (fun _ => 1) (F p) (S p) p.K k

def seedPrefix {d : ℕ} (k : ℕ) (z : Vec d) : Vec k := fun i => eg z i

def coeff (k n : ℕ) (E : Rows p.K n) : GenX.ParG k :=
  GenX.thetaHatG p.mat p.tr (fun _ => 1) (F p) (S p) p.K k (fun i => seedPrefix k (E i))

/-- The mask is indexed by the very population pivot of `exact_of_momentFree`, not an
independently specified matrix inverse or pivot guessed from the live MoE. -/
def pivot (u : ℕ) : ℝ :=
  cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (F p) u (center p u)) u u

/-- Bound the derivative on a fixed-scalar slice before applying the mean value inequality. -/
private lemma regular_row_pl (f : Slot) (hf : Regular f) (a : ℕ) (s : Vec a) :
    ∃ L q, Limits.PseudoLipschitz (f a s) L q := by
  obtain ⟨δ, hδ, C, q, h⟩ := hf a s
  let g := Function.uncurry (f a)
  let A := ‖fderiv ℝ g (s, (0 : Vec a))‖
  refine ⟨A + |C|, q + 1, fun x y => ?_⟩
  let R := ‖x‖ + ‖y‖
  let B := (A + |C|) * (1 + R) ^ (q + 1)
  let D := ({s} : Set (Vec a)) ×ˢ Metric.closedBall (0 : Vec a) R
  have hD : Convex ℝ D := (convex_singleton s).prod (convex_closedBall _ _)
  have hdiff : ∀ z ∈ D, DifferentiableAt ℝ g z := by
    rintro ⟨t, v⟩ ⟨ht, _⟩
    have ht' : t = s := ht
    subst t
    exact (h (s, v) (s, v) (by simpa) (by simpa)).1
  have hbound : ∀ z ∈ D, ‖fderiv ℝ g z‖ ≤ B := by
    rintro ⟨t, v⟩ ⟨ht, hv⟩
    have ht' : t = s := ht
    subst t
    have hvR : ‖v‖ ≤ R := by simpa using hv
    have hd : ‖fderiv ℝ g (s, v) - fderiv ℝ g (s, 0)‖ ≤ C * (1 + ‖v‖) ^ q * ‖v‖ := by
      simpa [g, Prod.norm_def, max_eq_right (norm_nonneg v)] using
        (h (s, v) (s, 0) (by simpa) (by simpa)).2
    have hR : 0 ≤ R := add_nonneg (norm_nonneg _) (norm_nonneg _)
    have hpow : 1 ≤ (1 + R) ^ (q + 1) := one_le_pow₀ (by linarith)
    calc
      ‖fderiv ℝ g (s, v)‖ ≤ ‖fderiv ℝ g (s, v) - fderiv ℝ g (s, 0)‖ + A :=
        (norm_le_norm_add_norm_sub' _ _).trans_eq (add_comm _ _)
      _ ≤ C * (1 + ‖v‖) ^ q * ‖v‖ + A := add_le_add_left hd A
      _ ≤ |C| * (1 + R) ^ q * (1 + R) + A := by
        gcongr
        · exact le_abs_self C
        · linarith
      _ ≤ B := by
        dsimp [B]
        rw [mul_assoc, ← pow_succ, add_comm A |C|, add_mul]
        exact add_le_add_right (le_mul_of_one_le_right (norm_nonneg (fderiv ℝ g (s, 0))) hpow) _
  have hx : (s, x) ∈ D := ⟨rfl, by simp [R]⟩
  have hy : (s, y) ∈ D := ⟨rfl, by simp [R]⟩
  simpa [g, B, R, Real.norm_eq_abs, Prod.norm_def, max_eq_right (norm_nonneg (x - y)),
    add_assoc] using hD.norm_image_sub_le_of_norm_fderiv_le hdiff hbound hy hx

private lemma regular_clamp_pl (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  unfold Tape.clamp
  simpa only [ite_eq_left trivial] using
    (GenX.jointPL_of_pl (P := fun _ => True) (g := fun a =>
      f a (fun i => if h : i.val < p.K then p.star ⟨i.val, h⟩ else 0))
      (fun a _ => regular_row_pl f hf a _))

/-- P420 astra §2 [S; P422]. C11 with polynomial weight gives pseudo-Lipschitz rows at each
fixed scalar argument. The clamped map ignores its first vector, including on padding slots. -/
lemma jointPL (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) :=
  regular_clamp_pl p f hf

/-- P420 astra (4) [S; P422 zero-pivot identification]. At the clamped program's own `thetaStarG`,
a zero Cholesky diagonal forces the corresponding executed residual to vanish for *every* draw.
Use `exact_of_momentFree` and `empPivot_eq_zero_of_rel`; this includes last uses of a matrix. -/
lemma discarded_exact {u : ℕ} (hu : u < p.K) (h0 : pivot p u = 0)
    (n : ℕ) (W : p.Draw n) :
    GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0 := by
  have hφ := regular_clamp_pl p p.φ p.regφ
  have hψ := regular_clamp_pl p p.ψ p.regψ
  have hMF : GenX.MomentFree (F p) := fun _ _ _ _ => rfl
  obtain ⟨β, hβ⟩ := GenX.exact_of_momentFree p.mat p.tr (fun _ => 1) hφ hψ
    (GenX.degMomentFree_of_momentFree p.mat p.tr (fun _ => 1) (F p) (S p) hMF p.K) u hu h0
  exact GenX.empPivot_eq_zero_of_rel p.mat p.tr (fun _ => 1) (F p) (S p) W β (hβ n W)

/-- All raw averages needed for a GenX parameter row, including *both* transpose corrections. -/
inductive Probe (k : ℕ)
  | gram (a b : Fin (k+1))
  | noise (t : Fin k)
  | ansIn (t : Fin k)
  | ansDir (t u : Fin k)
  | moment
  deriving DecidableEq, Fintype

def probes (k : ℕ) (θ : GenX.ParG k) (z : Vec p.K) : Probe k → ℝ :=
  let v := seedPrefix k z
  let st := GenX.stG p.mat p.tr (fun _ => 1) (F p) k θ v
  let x := fun a => GenX.inpM (fun _ => 1) (F p) θ k a (fun j => st j 0)
  let a := GenX.aRow p.mat p.tr θ st (eg v)
  fun
  | .gram i j => x i * x j
  | .noise t => sg st 1 t * eg z k
  | .ansIn t => a t * x k
  | .ansDir t u => a t * sg st 1 u
  | .moment => S p k (fun i => GenX.pg θ 4 i i) (fun i => st i 0)

open scoped NNReal

/-! Polynomial envelopes on balls for the joint parameter/innovation row calculus. -/
private inductive Weight where
  | const (a : ℝ≥0)
  | radius
  | plus (p q : Weight)
  | times (p q : Weight)

private def Weight.eval : Weight → ℝ → ℝ
  | .const a, _ => a
  | .radius, r => r
  | .plus p q, r => p.eval r + q.eval r
  | .times p q, r => p.eval r * q.eval r

private lemma Weight.nonneg (p : Weight) {r : ℝ} (hr : 0 ≤ r) : 0 ≤ p.eval r := by
  induction p with
  | const a => exact a.coe_nonneg
  | radius => exact hr
  | plus p q hp hq => exact add_nonneg hp hq
  | times p q hp hq => exact mul_nonneg hp hq

private def Weight.subst : Weight → Weight → Weight
  | .const a, _ => .const a
  | .radius, q => q
  | .plus a b, q => .plus (a.subst q) (b.subst q)
  | .times a b, q => .times (a.subst q) (b.subst q)

private lemma Weight.eval_subst (p q : Weight) (r : ℝ) :
    (p.subst q).eval r = p.eval (q.eval r) := by
  induction p
  all_goals simp_all [Weight.subst, Weight.eval]

private lemma Weight.bound (p : Weight) : ∃ C : ℝ≥0, ∃ n : ℕ,
    ∀ r : ℝ, 0 ≤ r → p.eval r ≤ C * (1 + r)^n := by
  induction p with
  | const a => exact ⟨a, 0, by simp [Weight.eval]⟩
  | radius => exact ⟨1, 1, by simp [Weight.eval]⟩
  | plus p q hp hq =>
    obtain ⟨a, i, ha⟩ := hp
    obtain ⟨b, j, hb⟩ := hq
    refine ⟨a + b, i + j, fun r hr => ?_⟩
    rw [NNReal.coe_add, add_mul]
    exact add_le_add
      ((ha r hr).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ (by linarith : 1 ≤ 1 + r) (Nat.le_add_right i j)) a.coe_nonneg))
      ((hb r hr).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ (by linarith : 1 ≤ 1 + r) (Nat.le_add_left j i)) b.coe_nonneg))
  | times p q hp hq =>
    obtain ⟨a, i, ha⟩ := hp
    obtain ⟨b, j, hb⟩ := hq
    refine ⟨a * b, i + j, fun r hr => ?_⟩
    rw [NNReal.coe_mul, pow_add, mul_mul_mul_comm]
    exact mul_le_mul (ha r hr) (hb r hr) (q.nonneg hr) (by positivity)

section RowCalculus
variable {E F G : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup G] [NormedSpace ℝ G]

/-- On each origin ball the derivative has a polynomial Lipschitz bound in its radius. -/
private def RowReg (f : E → F) : Prop :=
  ∃ D : E → E →L[ℝ] F, (∀ x, HasFDerivAt f (D x) x) ∧ ∃ P : Weight,
    ∀ r x y, ‖x‖ ≤ r → ‖y‖ ≤ r → ‖D x - D y‖ ≤ P.eval r * ‖x - y‖

/-- Integrating on the ball bounds values and increments with the same envelope as the jets. -/
private lemma RowReg.estimates {f : E → F} (hf : RowReg f) :
    ∃ D : E → E →L[ℝ] F, (∀ x, HasFDerivAt f (D x) x) ∧ ∃ P : Weight,
    ∀ r x y, ‖x‖ ≤ r → ‖y‖ ≤ r →
      ‖f x‖ ≤ P.eval r ∧ ‖D x‖ ≤ P.eval r ∧
      ‖f x - f y‖ ≤ P.eval r * ‖x - y‖ ∧ ‖D x - D y‖ ≤ P.eval r * ‖x - y‖ := by
  obtain ⟨D, hd, A, ha⟩ := hf
  let B := Weight.plus (.const ‖D 0‖₊) (.times A .radius)
  let C := Weight.plus (.const ‖f 0‖₊) (.times B .radius)
  refine ⟨D, hd, .plus (.plus A B) C, fun r x y hx hy => ?_⟩
  have hr := (norm_nonneg x).trans hx
  have hb (t : E) (ht : ‖t‖ ≤ r) : ‖D t‖ ≤ B.eval r := by
    have h := ha r t 0 ht (by simpa using hr)
    rw [sub_zero] at h
    calc
      ‖D t‖ ≤ ‖D t - D 0‖ + ‖D 0‖ := by simpa using norm_add_le (D t - D 0) (D 0)
      _ ≤ B.eval r := by
        dsimp [B, Weight.eval]
        linarith [mul_le_mul_of_nonneg_left ht (A.nonneg hr)]
  have lip (u v : E) (hu : ‖u‖ ≤ r) (hv : ‖v‖ ≤ r) :
      ‖f u - f v‖ ≤ B.eval r * ‖u - v‖ := by
    apply (convex_closedBall (0 : E) r).norm_image_sub_le_of_norm_hasFDerivWithin_le
      (fun t _ => (hd t).hasFDerivWithinAt)
    · exact fun t ht => hb t (by simpa using ht)
    · simpa using hv
    · simpa using hu
  have hc : ‖f x‖ ≤ C.eval r := by
    have hl := lip x 0 hx (by simpa using hr)
    rw [sub_zero] at hl
    have hn : ‖f x‖ ≤ ‖f x - f 0‖ + ‖f 0‖ := by simpa using norm_add_le (f x - f 0) (f 0)
    dsimp [C, Weight.eval]
    linarith [mul_le_mul_of_nonneg_left hx (B.nonneg hr)]
  let P := Weight.plus (.plus A B) C
  have hA : A.eval r ≤ P.eval r := by
    dsimp [P, Weight.eval]
    linarith [B.nonneg hr, C.nonneg hr]
  have hB : B.eval r ≤ P.eval r := by
    dsimp [P, Weight.eval]
    linarith [A.nonneg hr, C.nonneg hr]
  have hC : C.eval r ≤ P.eval r := by
    dsimp [P, Weight.eval]
    linarith [A.nonneg hr, B.nonneg hr]
  exact ⟨hc.trans hC, (hb x hx).trans hB,
    (lip x y hx hy).trans (mul_le_mul_of_nonneg_right hB (norm_nonneg _)),
    (ha r x y hx hy).trans (mul_le_mul_of_nonneg_right hA (norm_nonneg _))⟩

private lemma RowReg.comp {f : E → F} {g : F → G} (hg : RowReg g) (hf : RowReg f) :
    RowReg (fun x => g (f x)) := by
  obtain ⟨D, hd, P, hp⟩ := hf.estimates
  obtain ⟨L, hl, Q, hq⟩ := hg.estimates
  let A := Q.subst P
  refine ⟨fun x => (L (f x)).comp (D x), fun x => (hl _).comp x (hd x),
    .plus (.times (.times A P) P) (.times A P), fun r x y hx hy => ?_⟩
  obtain ⟨hfx, hdx, hxy, hdxy⟩ := hp r x y hx hy
  obtain ⟨hfy, _, _, _⟩ := hp r y x hy hx
  obtain ⟨_, _, _, hlxy⟩ := hq _ _ _ hfx hfy
  have hly := (hq _ _ _ hfy hfx).2.1
  let R := P.eval r
  let S := Q.eval R
  have hr : 0 ≤ R := (norm_nonneg _).trans hfx
  have hs : 0 ≤ S := Q.nonneg hr
  have h1 : ‖L (f x) - L (f y)‖ ≤ S * (R * ‖x - y‖) :=
    hlxy.trans (mul_le_mul_of_nonneg_left hxy hs)
  rw [show (L (f x)).comp (D x) - (L (f y)).comp (D y) =
      (L (f x) - L (f y)).comp (D x) + (L (f y)).comp (D x - D y) by
        rw [ContinuousLinearMap.sub_comp, ContinuousLinearMap.comp_sub]
        abel]
  calc
    _ ≤ _ := norm_add_le _ _
    _ ≤ (S * (R * ‖x - y‖)) * R + S * (R * ‖x - y‖) :=
      add_le_add ((ContinuousLinearMap.opNorm_comp_le ..).trans
        (mul_le_mul h1 hdx (norm_nonneg _) (by positivity)))
        ((ContinuousLinearMap.opNorm_comp_le ..).trans
          (mul_le_mul hly hdxy (norm_nonneg _) hs))
    _ = _ := by
      simp only [Weight.eval, A, Weight.eval_subst, S, R]
      ring

private lemma reg_linear (L : E →L[ℝ] F) : RowReg L :=
  ⟨fun _ => L, fun _ => L.hasFDerivAt, .const 0, by simp [Weight.eval]⟩

private lemma reg_const (b : F) : RowReg (fun _ : E => b) :=
  ⟨fun _ => 0, fun _ => hasFDerivAt_const _ _, .const 0, by simp [Weight.eval]⟩

private lemma reg_pair {f : E → F} {g : E → G} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => (f x, g x)) := by
  obtain ⟨D, hd, P, hp⟩ := hf
  obtain ⟨L, hl, Q, hq⟩ := hg
  refine ⟨fun x => (D x).prod (L x), fun x => (hd x).prodMk (hl x), .plus P Q,
    fun r x y hx hy => ?_⟩
  rw [show (D x).prod (L x) - (D y).prod (L y) = (D x - D y).prod (L x - L y) from rfl,
    ContinuousLinearMap.opNorm_prod, Prod.norm_def, max_le_iff]
  have hr := (norm_nonneg x).trans hx
  dsimp only [Weight.eval]
  rw [add_mul]
  constructor
  · exact (hp r x y hx hy).trans (le_add_of_nonneg_right (mul_nonneg (Q.nonneg hr) (norm_nonneg _)))
  · exact (hq r x y hx hy).trans (le_add_of_nonneg_left (mul_nonneg (P.nonneg hr) (norm_nonneg _)))

private lemma reg_add {f g : E → ℝ} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => f x + g x) :=
  (reg_linear (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ)).comp (reg_pair hf hg)

private lemma reg_sub {f g : E → ℝ} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => f x - g x) :=
  (reg_linear (ContinuousLinearMap.fst ℝ ℝ ℝ - ContinuousLinearMap.snd ℝ ℝ ℝ)).comp (reg_pair hf hg)

private lemma reg_mul {f g : E → ℝ} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => f x * g x) := by
  let b : IsBoundedBilinearMap ℝ (fun x : ℝ × ℝ => x.1 * x.2) := isBoundedBilinearMap_mul
  let L := b.toContinuousLinearMap.deriv₂
  have hb : RowReg (fun u : ℝ × ℝ => u.1 * u.2) := by
    refine ⟨L, b.hasFDerivAt, .const ‖L‖₊, fun r x y _ _ => ?_⟩
    rw [← map_sub]
    exact L.le_opNorm _
  exact hb.comp (reg_pair hf hg)

private lemma reg_sum {ι : Type} (s : Finset ι) (f : ι → E → ℝ) (hf : ∀ i, RowReg (f i)) :
    RowReg (fun x => ∑ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (reg_const (E := E) (0 : ℝ))
  | insert i s hi ih => simpa [Finset.sum_insert hi] using (reg_add (hf i) ih)

private lemma Weight.common {ι : Type} (s : Finset ι) (P : ι → Weight) :
    ∃ Q : Weight, ∀ i ∈ s, ∀ r, 0 ≤ r → (P i).eval r ≤ Q.eval r := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨.radius, by simp⟩
  | insert i s hi ih =>
    obtain ⟨Q, hQ⟩ := ih
    refine ⟨.plus (P i) Q, fun j hj r hr => ?_⟩
    rcases Finset.mem_insert.mp hj with rfl | hj
    · exact le_add_of_nonneg_right (Q.nonneg hr)
    · exact (hQ j hj r hr).trans (le_add_of_nonneg_left ((P i).nonneg hr))

private lemma reg_pi {ι : Type} [Fintype ι] {f : ι → E → F} (hf : ∀ i, RowReg (f i)) :
    RowReg (fun x i => f i x) := by
  classical
  choose D hd P hp using hf
  obtain ⟨Q, hQ⟩ := Weight.common Finset.univ P
  refine ⟨fun x => ContinuousLinearMap.pi (fun i => D i x), fun x =>
    hasFDerivAt_pi.mpr (fun i => hd i x), Q, fun r x y hx hy => ?_⟩
  have hr := (norm_nonneg x).trans hx
  change ‖ContinuousLinearMap.pi (fun i => D i x - D i y)‖ ≤ _
  apply ContinuousLinearMap.norm_pi_le_of_le _ (mul_nonneg (Q.nonneg hr) (norm_nonneg _))
  exact fun i => (hp i r x y hx hy).trans
    (mul_le_mul_of_nonneg_right (hQ i (Finset.mem_univ _) r hr) (norm_nonneg _))

private def Weight.power (p : Weight) : ℕ → Weight
  | 0 => .const 1
  | n + 1 => .times (p.power n) p

private lemma Weight.eval_power (p : Weight) (n : ℕ) (r : ℝ) :
    (p.power n).eval r = (p.eval r)^n := by
  induction n
  all_goals simp_all [Weight.power, Weight.eval, pow_succ]

private lemma reg_slot {f : Slot} (hf : Regular f) (k : ℕ) (s : Vec k) :
    RowReg (f k s) := by
  obtain ⟨δ, hδ, C, n, h⟩ := hf k s
  let I := (0 : Vec k →L[ℝ] Vec k).prod (ContinuousLinearMap.id ℝ _)
  let D := fderiv ℝ (Function.uncurry (f k))
  have hs : ‖s - s‖ < δ := by simpa using hδ
  refine ⟨fun x => (D (s, x)).comp I, fun x => ?_,
    .times (.times (.const ‖C‖₊) (.power (.plus (.plus (.const 1) .radius) .radius) n))
      (.const ‖I‖₊), fun r x y hx hy => ?_⟩
  · exact ((h (s, x) (s, x) hs hs).1.hasFDerivAt).comp x
      ((hasFDerivAt_const s x).prodMk (hasFDerivAt_id x))
  · rw [← ContinuousLinearMap.sub_comp]
    have hxy := (h (s, x) (s, y) hs hs).2
    have he : ‖(s, x) - (s, y)‖ = ‖x - y‖ := by simp [Prod.norm_def]
    rw [he] at hxy
    refine (ContinuousLinearMap.opNorm_comp_le ..).trans ?_
    have hC : C ≤ ‖C‖ := le_abs_self C
    have hp : (1 + ‖x‖ + ‖y‖)^n ≤ (1 + r + r)^n :=
      pow_le_pow_left₀ (by positivity) (by linarith) _
    have hb := mul_le_mul hC hp (by positivity) (norm_nonneg C)
    have hD := hxy.trans (mul_le_mul_of_nonneg_right hb (norm_nonneg (x - y)))
    calc
      _ ≤ (‖C‖ * (1 + r + r)^n * ‖x - y‖) * ‖I‖ :=
        mul_le_mul_of_nonneg_right hD (norm_nonneg I)
      _ = _ := by
        simp only [Weight.eval, Weight.eval_power, NNReal.coe_one, coe_nnnorm]
        ring
end RowCalculus

section RowStage
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable (p : Tape) {k m : ℕ} {θ : E → GenX.ParG m}
  {st : E → Fin k → Fin 2 → ℝ} {e : E → ℕ → ℝ}

private lemma reg_eg {v : E → Vec k} (hv : ∀ i, RowReg (fun x => v x i)) (s : ℕ) :
    RowReg (fun x => eg (v x) s) := by
  by_cases hs : s < k
  · simpa only [eg, dite_eq_left hs] using hv ⟨s, hs⟩
  · simpa only [eg, dite_eq_right hs] using (reg_const (E := E) (0 : ℝ))

private lemma reg_pg (hθ : ∀ i j q, RowReg (fun x => θ x i j q)) (q : Fin 5) (s t : ℕ) :
    RowReg (fun x => GenX.pg (θ x) q s t) := by
  by_cases hs : s < m
  all_goals by_cases ht : t < m
  all_goals simp only [GenX.pg, hs, ht, dite_true, dite_false]
  · exact hθ _ _ _
  all_goals exact reg_const _

private lemma reg_sg (h : ∀ i q, RowReg (fun x => st x i q)) (q : Fin 2) (s : ℕ) :
    RowReg (fun x => sg (st x) q s) :=
  reg_eg (v := fun x i => st x i q) (fun i => h i q) s

private lemma reg_inp {u : E → Vec k} (hu : ∀ i, RowReg (fun x => u x i)) (a : ℕ) :
    RowReg (fun x => GenX.inpM (fun _ => 1) (F p) (θ x) k a (u x)) := by
  by_cases ha : a ≤ k
  · simp only [GenX.inpM, dite_eq_left ha, one_mul, F, Tape.clamp]
    exact (reg_slot p.regφ a _).comp (reg_pi (fun i => hu (Fin.castLE ha i)))
  · simpa only [GenX.inpM, dite_eq_right ha] using (reg_const (E := E) (0 : ℝ))

private lemma reg_ite (c : Prop) [Decidable c] {f : E → ℝ} (hf : RowReg f) :
    RowReg (fun x => if c then f x else 0) := by
  by_cases h : c
  · simpa [h] using hf
  · simpa [h] using (reg_const (E := E) (0 : ℝ))

variable (hθ : ∀ i j q, RowReg (fun x => θ x i j q))
  (hst : ∀ i q, RowReg (fun x => st x i q)) (he : ∀ s, RowReg (fun x => e x s))

include hθ hst he in
private lemma reg_answer (s : ℕ) :
    RowReg (fun x => GenX.aRow p.mat p.tr (θ x) (st x) (e x) s) := by
  unfold GenX.aRow
  apply reg_sub (he s)
  apply reg_sum
  intro t
  exact reg_ite _ (reg_mul (reg_pg hθ 1 s t) (reg_sg hst 1 t))

include hθ hst he in
private lemma reg_gamma (s : ℕ) :
    RowReg (fun x => GenX.gamRow p.mat p.tr (θ x) (st x) (e x) s) := by
  unfold GenX.gamRow
  apply reg_mul (reg_pg hθ 3 s s)
  apply reg_add (reg_mul (reg_pg hθ 0 s s) (reg_answer p hθ hst he s))
  apply reg_sum
  intro t
  exact reg_ite _ (reg_mul (reg_pg hθ 2 s t) (reg_sg hst 1 t))

/-- The inverse pivot in slot 3 is read from the table, not recomputed from this row. -/
private lemma reg_stage (k : ℕ) (θ : E → GenX.ParG k) (v : E → Vec k)
    (ht : ∀ i j q, RowReg (fun x => θ x i j q)) (hv : ∀ i, RowReg (fun x => v x i))
    (i : Fin k) (q : Fin 2) :
    RowReg (fun x => GenX.stG p.mat p.tr (fun _ => 1) (F p) k (θ x) (v x) i q) := by
  induction k generalizing q with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    let st := fun x => GenX.stG p.mat p.tr (fun _ => 1) (F p) k (GenX.restP (θ x)) (Fin.init (v x))
    have hs (j l) : RowReg (fun x => st x j l) :=
      ih (fun x => GenX.restP (θ x)) (fun x => Fin.init (v x))
        (fun i j => ht i.castSucc j.castSucc) (fun i => hv i.castSucc) j l
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp only [GenX.stG, Fin.snoc_last]
      fin_cases q
      · change RowReg (fun x => GenX.newG p.mat p.tr (θ x) (st x) (eg (v x)))
        unfold GenX.newG
        apply reg_add
        · apply reg_add
          · apply reg_sum
            intro s
            exact reg_ite _ (reg_mul (reg_pg ht 0 k s) (reg_gamma p ht hs (reg_eg hv) s))
          · exact reg_mul (reg_pg ht 0 k k) (reg_answer p ht hs (reg_eg hv) k)
        · apply reg_sum
          intro t
          exact reg_ite _ (reg_mul (reg_pg ht 2 k t) (reg_sg hs 1 t))
      · change RowReg (fun x => GenX.newD p.mat p.tr (fun _ => 1) (F p) (θ x) (st x))
        unfold GenX.newD
        apply reg_mul (reg_pg ht 3 k k)
        apply reg_sub (reg_inp p (fun j => hs j 0) k)
        apply reg_sum
        intro u
        exact reg_ite _ (reg_mul (reg_pg ht 0 k u) (reg_sg hs 1 u))
    · simpa only [GenX.stG, Fin.snoc_castSucc] using hs j q

private lemma reg_eval {ι : Type} [Fintype ι] {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {f : E → ι → V} (hf : RowReg f) (i : ι) : RowReg (fun x => f x i) :=
  (reg_linear (ContinuousLinearMap.proj i)).comp hf

private lemma reg_probes (k : ℕ) : RowReg (Function.uncurry (probes p k)) := by
  let T := GenX.ParG k × Vec p.K
  have ht (i j q) : RowReg (fun x : T => x.1 i j q) :=
    reg_eval (reg_eval (reg_eval (reg_linear (ContinuousLinearMap.fst ℝ (GenX.ParG k) (Vec p.K))) i) j) q
  have hz (i) : RowReg (fun x : T => x.2 i) :=
    reg_eval (reg_linear (ContinuousLinearMap.snd ℝ (GenX.ParG k) (Vec p.K))) i
  let v := fun x : T => seedPrefix k x.2
  have hv (i : Fin k) : RowReg (fun x => v x i) := reg_eg hz i
  let st := fun x : T => GenX.stG p.mat p.tr (fun _ => 1) (F p) k x.1 (v x)
  have hs (i q) : RowReg (fun x => st x i q) := reg_stage p k _ _ ht hv i q
  apply reg_pi
  intro i
  cases i with
  | gram i j => exact reg_mul (reg_inp p (fun j => hs j 0) i) (reg_inp p (fun j => hs j 0) j)
  | noise t => exact reg_mul (reg_sg hs 1 t) (reg_eg hz k)
  | ansIn t => exact reg_mul (reg_answer p ht hs (reg_eg hv) t) (reg_inp p (fun j => hs j 0) k)
  | ansDir t u => exact reg_mul (reg_answer p ht hs (reg_eg hv) t) (reg_sg hs 1 u)
  | moment => exact (reg_slot p.regψ k _).comp (reg_pi (fun j => hs j 0))
end RowStage

/-- Restrict the joint derivative to parameter increments, holding the innovation fixed. -/
private lemma reg_taylor {d : ℕ} {V H : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
    [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
    [NormedAddCommGroup H] [NormedSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
    [FiniteDimensional ℝ H] {f : V → Vec d → H} (hf : RowReg (Function.uncurry f)) (a : V) :
    ProbeTaylor f a := by
  obtain ⟨D, hd, P, hp⟩ := hf.estimates
  have hc : Continuous (Function.uncurry f) := continuous_iff_continuousAt.mpr
    (fun x => (hd x).continuousAt)
  let I := (ContinuousLinearMap.id ℝ V).prod (0 : V →L[ℝ] Vec d)
  have hI : ‖I‖ ≤ 1 := by
    rw [ContinuousLinearMap.opNorm_prod, Prod.norm_def]
    simp [ContinuousLinearMap.norm_id_le]
  let L := fun (t : V) (z : Vec d) => (D (t, z)).comp I
  have hl (t : V) (z : Vec d) : HasFDerivAt (fun b => f b z) (L t z) t := by
    change HasFDerivAt ((Function.uncurry f) ∘ (fun b => (b, z))) ((D (t, z)).comp I) t
    apply HasFDerivAt.comp (f := fun b : V => (b, z)) t (hd (t, z))
    exact (hasFDerivAt_id t).prodMk (hasFDerivAt_const z t)
  have hm : Measurable (L a) := by
    have hc' : Continuous (Function.uncurry (fun (z : Vec d) (t : V) => f t z)) :=
      hc.comp continuous_swap
    have h := (measurable_fderiv_with_param ℝ hc').comp
      (measurable_id.prodMk (measurable_const (a := a)))
    simpa only [Function.comp_def, id_eq, (hl _ _).fderiv] using h
  let R := Weight.plus (.plus (.const ‖a‖₊) (.const 1)) .radius
  obtain ⟨C, n, hC⟩ := (P.subst R).bound
  refine ⟨hc.measurable, L a, hm, 2 * C, n, 1, one_pos, fun z => ?_⟩
  let r := ‖a‖ + 1 + ‖z‖
  have haz : ‖(a, z)‖ ≤ r := by
    rw [Prod.norm_def, max_le_iff]
    constructor
    all_goals dsimp [r]
    all_goals linarith [norm_nonneg a, norm_nonneg z]
  have hP : P.eval r ≤ C * (1 + ‖z‖)^n := by
    simpa [Weight.eval_subst, R, Weight.eval, r] using hC ‖z‖ (norm_nonneg z)
  have h0 := hp r (a, z) (a, z) haz haz
  have hbig : P.eval r ≤ 2 * C * (1 + ‖z‖)^n := by
    linarith [P.nonneg ((norm_nonneg _).trans haz)]
  constructor
  · have hnorm := (ContinuousLinearMap.opNorm_comp_le (D (a, z)) I).trans
      (mul_le_of_le_one_right (norm_nonneg _) hI)
    change ‖Function.uncurry f (a, z)‖ + ‖(D (a, z)).comp I‖ ≤ _
    linarith [h0.1, h0.2.1]
  · intro h hh
    let B := Metric.closedBall a ‖h‖
    have hb (t : V) (ht : t ∈ B) : ‖L t z - L a z‖ ≤ P.eval r * ‖h‖ := by
      have ht' : ‖t - a‖ ≤ ‖h‖ := by simpa [B, Metric.mem_closedBall, dist_eq_norm] using ht
      have htz : ‖(t, z)‖ ≤ r := by
        rw [Prod.norm_def, max_le_iff]
        have hn : ‖t‖ ≤ ‖t - a‖ + ‖a‖ := by simpa using norm_add_le (t - a) a
        constructor
        all_goals dsimp [r]
        all_goals linarith [norm_nonneg a, norm_nonneg z]
      have hdiff := (hp r (t, z) (a, z) htz haz).2.2.2
      have he : ‖(t, z) - (a, z)‖ = ‖t - a‖ := by simp [Prod.norm_def]
      rw [he] at hdiff
      dsimp only [L]
      rw [← ContinuousLinearMap.sub_comp]
      exact (ContinuousLinearMap.opNorm_comp_le ..).trans
        ((mul_le_of_le_one_right (norm_nonneg _) hI).trans
          (hdiff.trans (mul_le_mul_of_nonneg_left ht' (P.nonneg ((norm_nonneg _).trans haz)))))
    have ht := (convex_closedBall a ‖h‖).norm_image_sub_le_of_norm_hasFDerivWithin_le'
      (fun t _ => (hl t z).hasFDerivWithinAt) hb (x := a) (y := a + h)
      (by simp [B, Metric.mem_closedBall]) (by simp [B, Metric.mem_closedBall, dist_eq_norm])
    rw [add_sub_cancel_left] at ht
    calc
      _ ≤ _ := ht
      _ = P.eval r * ‖h‖^2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hbig (by positivity)

/-- P420 astra (4)-(6) [M; P423 fixed-probe qualification]. With seeds fixed, expand all row
products jointly in θ, including the direction row in the projection. No "moving L is constant" rule. -/
lemma probes_regular {k : ℕ} (hk : k < p.K) : ProbeTaylor (probes p k) (center p k) := by
  clear hk
  exact reg_taylor (reg_probes p k) _

def gramOf {k : ℕ} (b : Probe k → ℝ) (i j : ℕ) : ℝ :=
  if hi : i < k+1 then if hj : j < k+1 then b (.gram ⟨i,hi⟩ ⟨j,hj⟩) else 0 else 0

/-- A fixed-rank chart agrees with the unmodified Cholesky computation on its rank stratum. -/
def MaskOK (k : ℕ) (b : Probe k → ℝ) : Prop :=
  ∀ u ≤ k, pivot p u = 0 → cholRec (cls p.mat p.tr) (gramOf b) u u = 0

/-- A fixed scalar slice has polynomially weighted Lipschitz increments. -/
private lemma clampJointPL (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  intro a
  let s : Vec a := fun i => if h : i.val < p.K then p.star ⟨i.val, h⟩ else 0
  let g := Function.uncurry (f a)
  obtain ⟨δ, hδ, C, q, hreg⟩ := hf a s
  refine ⟨‖fderiv ℝ g (s, 0)‖ + |C|, q + 1, fun v w => ?_⟩
  let r (z : Vec (a + a)) : Vec a := fun i => z (Fin.natAdd a i)
  have hr (z : Vec (a + a)) : ‖r z‖ ≤ ‖z‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm z (Fin.natAdd a i)
  let R := ‖v‖ + ‖w‖
  let B : Set (Vec a × Vec a) := {s} ×ˢ Metric.closedBall 0 R
  let L := (‖fderiv ℝ g (s, 0)‖ + |C|) * (1 + R) ^ (q + 1)
  have hR : 0 ≤ R := by positivity
  have hb (z : Vec (a + a)) (hz : ‖z‖ ≤ R) : (s, r z) ∈ B :=
    ⟨rfl, by simpa [Metric.mem_closedBall, dist_zero_right] using (hr z).trans hz⟩
  have hs (x : Vec a × Vec a) (hx : x ∈ B) : x.1 = s := hx.1
  have hnear (x : Vec a × Vec a) (hx : x ∈ B) : ‖x.1 - s‖ < δ := by
    simpa [hs x hx] using hδ
  have hnorm (x : Vec a × Vec a) (hx : x ∈ B) : ‖x.2‖ ≤ R := by
    have h := hx.2
    simpa [Metric.mem_closedBall, dist_zero_right] using h
  have hder (x : Vec a × Vec a) (hx : x ∈ B) : ‖fderiv ℝ g x‖ ≤ L := by
    have hd := (hreg x (s, 0) (hnear x hx) (by simpa using hδ)).2
    have he : ‖x - (s, 0)‖ = ‖x.2‖ := by
      simp [Prod.norm_def, hs x hx]
    change ‖fderiv ℝ g x - fderiv ℝ g (s, 0)‖ ≤ _ at hd
    simp only [norm_zero, add_zero, he] at hd
    have hpow : 1 ≤ (1 + R) ^ (q + 1) := one_le_pow₀ (by linarith)
    calc
      ‖fderiv ℝ g x‖ ≤ ‖fderiv ℝ g x - fderiv ℝ g (s, 0)‖ + ‖fderiv ℝ g (s, 0)‖ :=
        norm_le_norm_sub_add _ _
      _ ≤ |C| * (1 + R)^q * (1 + R) + ‖fderiv ℝ g (s, 0)‖ := by
        gcongr
        exact hd.trans (by
          gcongr
          · exact le_abs_self C
          · exact hnorm x hx
          · linarith [hnorm x hx])
      _ ≤ L := by
        dsimp [L]
        rw [pow_succ, add_mul]
        rw [pow_succ] at hpow
        linarith [mul_le_mul_of_nonneg_left hpow (norm_nonneg (fderiv ℝ g (s, 0)))]
  have hm := Convex.norm_image_sub_le_of_norm_fderiv_le (f := g) (s := B)
    (fun x hx => (hreg x x (hnear x hx) (hnear x hx)).1) hder
    ((convex_singleton s).prod (convex_closedBall 0 R))
    (hb w (by dsimp [R]; linarith [norm_nonneg v])) (hb v (by dsimp [R]; linarith [norm_nonneg w]))
  rw [add_assoc 1 ‖v‖ ‖w‖]
  change |g (s, r v) - g (s, r w)| ≤ L * ‖v - w‖
  rw [← Real.norm_eq_abs]
  refine hm.trans (mul_le_mul_of_nonneg_left ?_ (by dsimp [L]; positivity))
  change max ‖s - s‖ ‖r v - r w‖ ≤ ‖v - w‖
  rw [sub_self, norm_zero, max_eq_right (norm_nonneg _)]
  exact hr (v - w)

private lemma seedPrefix_eq_restrict {d k : ℕ} (h : k ≤ d) (z : Vec d) :
    seedPrefix k z = fun i => z (Fin.castLE h i) := by
  funext i
  rw [seedPrefix, eg, dite_eq_left (i.isLt.trans_le h)]
  rfl

/-- P420 astra (4) [M; P422]. Identify the raw Gram at the resampled empirical parameters with
the executed input Gram in law (`rowPivot_measure`); the deterministic frozen mask is valid a.s. -/
lemma mask_ae {k : ℕ} (hk : k < p.K)
    (hz : ∀ u < p.K, pivot p u = 0 → ∀ n (W : p.Draw n),
      GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0) (n : ℕ) :
    ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (avg (probes p k (coeff p k n E)) E) := by
  let R (E : Rows p.K n) : Rows k n := fun i => seedPrefix k (E i)
  have hrow : MeasurePreserving (seedPrefix k) (stdPi p.K) (stdPi k) := by
    rw [show seedPrefix k = _ from funext (seedPrefix_eq_restrict hk.le)]
    exact ⟨measurable_restrict_castLE hk.le, stdPi_map_castLE p.K k hk.le⟩
  have hR : MeasurePreserving R (rowLaw p.K n) (rowLaw k n) :=
    measurePreserving_pi (fun _ : Fin n => stdPi p.K) (fun _ => stdPi k) (fun _ => hrow)
  have hφ := clampJointPL p p.φ p.regφ
  have hψ := clampJointPL p p.ψ p.regψ
  have hzero (u : ℕ) (hu : u ≤ k) (h0 : pivot p u = 0) :
      ∀ᵐ E ∂rowLaw p.K n, cholRec (cls p.mat p.tr)
        (gramOf (avg (probes p k (coeff p k n E)) E)) u u = 0 := by
    have hl := GenX.rowPivot_measure p.mat p.tr (fun _ => 1) hφ hψ (n := n) hk.le hu
    have hempty : {Ws : p.Draw n | GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u Ws ≠ 0}
        = ∅ := by
      ext Ws
      simp [hz u (hu.trans_lt hk) h0 n Ws]
    rw [hempty, measure_empty] at hl
    have hae := ae_iff.mpr hl
    rw [show Limits.weightLaw n k = _ from hR.map_eq.symm] at hae
    have hpull := ae_of_ae_map hR.aemeasurable hae
    filter_upwards [hpull] with E hE
    rw [cholRec_congr (cls p.mat p.tr) u (Γ' := GenX.empGramM (fun _ => 1) (F p) (coeff p k n E)
      (fun i => GenX.zG p.mat p.tr (fun _ => 1) (F p) k (coeff p k n E) (R E i)))]
    · exact hE
    · intro a b ha hb
      have ha' : a < k + 1 := Nat.lt_succ_of_le (ha.trans hu)
      have hb' : b < k + 1 := Nat.lt_succ_of_le (hb.trans hu)
      simp only [gramOf, dite_eq_left ha', dite_eq_left hb', avg, probes, GenX.empGramM, R,
        Pi.smul_apply, Finset.sum_apply, smul_eq_mul, div_eq_mul_inv]
      exact mul_comm _ _
  exact ae_all_iff.2 fun u => by
    by_cases hu : u ≤ k ∧ pivot p u = 0
    · exact (hzero u hu.1 hu.2).mono fun _ he _ _ => he
    · exact ae_of_all _ fun _ h h0 => (hu ⟨h, h0⟩).elim

def popStats (k : ℕ) := ∫ z, probes p k (center p k) z ∂stdPi p.K

def HasCholChart (k : ℕ) : Prop :=
  ∃ L : (Probe k → ℝ) → Fin (k+1) → Fin (k+1) → ℝ,
      DifferentiableAt ℝ L (popStats p k) ∧
      (∀ᶠ b in 𝓝 (popStats p k), MaskOK p k b → ∀ i j,
        L b i j = cholRec (cls p.mat p.tr) (gramOf b) i j) ∧ MaskOK p k (popStats p k)

/-- At fixed parameters, all probes have Gaussian-integrable polynomial growth. -/
private lemma probes_integrable {k : ℕ} (hk : k ≤ p.K) (θ : GenX.ParG k) :
    ∀ c, Integrable (fun z => probes p k θ z c) (stdPi p.K) := by
  let st (t : GenX.ParG k) (z : Vec p.K) := GenX.stG p.mat p.tr (fun _ => 1) (F p) k t (seedPrefix k z)
  have hφ := clampJointPL p p.φ p.regφ
  have hψ := clampJointPL p p.ψ p.regψ
  have hnorm (z : Vec p.K) : ‖seedPrefix k z‖ ≤ ‖z‖ := by
    rw [seedPrefix_eq_restrict hk]
    exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm z (Fin.castLE hk i)
  have hsub (z w : Vec p.K) : ‖seedPrefix k z - seedPrefix k w‖ ≤ ‖z - w‖ := by
    rw [show seedPrefix k z - seedPrefix k w = seedPrefix k (z - w) by
      simp only [seedPrefix_eq_restrict hk]
      rfl]
    exact hnorm (z - w)
  have hst (j : Fin k) (q : Fin 2) : LocPL (fun t z => st t z j q) θ :=
    (GenX.locPL_stGM p.mat p.tr (fun _ => 1) (F p) hφ k θ j q).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hx (a : ℕ) : LocPL (fun t z => GenX.inpM (fun _ => 1) (F p) t k a (fun j => st t z j 0)) θ :=
    (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ θ a).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hev (j : ℕ) : LocPL (fun (_ : GenX.ParG k) (z : Vec p.K) => eg (seedPrefix k z) j) θ :=
    (locPL_eg (θ₀ := θ) (m := k) j).comp_lip (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have ha (j : ℕ) : LocPL (fun t z => GenX.aRow p.mat p.tr t (st t z) (eg (seedPrefix k z)) j) θ :=
    GenX.locPL_aRowM p.mat p.tr (P := id) (GenX.locPL_pgM θ) hst hev j
  have hm : LocPL (fun t z => S p k (fun i => GenX.pg t 4 i i) (fun i => st t z i 0)) θ :=
    (GenX.locPL_mom_zGM p.mat p.tr (fun _ => 1) (F p) hφ hψ θ).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hp (c : Probe k) : LocPL (fun t z => probes p k t z c) θ := by
    cases c with
    | gram i j => exact (hx i).mul (hx j)
    | noise t => exact (locPL_sg hst 1 t).mul (locPL_eg k)
    | ansIn t => exact (ha t).mul (hx k)
    | ansDir t u => exact (ha t).mul (locPL_sg hst 1 u)
    | moment => exact hm
  intro c
  obtain ⟨C, q, _, hb⟩ := (hp c).growth
  exact integrable_stdPi_of_growth (hp c).continuous_at₀.aestronglyMeasurable
    (fun z => hb θ z (by simp))

/-- The diagonal at the population probes is the pivot at its own stage. -/
private lemma popStats_diag {k u : ℕ} (hk : k ≤ p.K) (hu : u ≤ k) :
    cholRec (cls p.mat p.tr) (gramOf (popStats p k)) u u = pivot p u := by
  have hφ := clampJointPL p p.φ p.regφ
  unfold pivot
  refine cholRec_congr (cls p.mat p.tr) u (fun a b ha hb => ?_) u
  have ha' : a < k + 1 := Nat.lt_succ_of_le (ha.trans hu)
  have hb' : b < k + 1 := Nat.lt_succ_of_le (hb.trans hu)
  rw [gramOf, dite_eq_left ha', dite_eq_left hb', popStats, eval_integral (probes_integrable p hk (center p k))]
  let x (c : ℕ) (z : Vec k) :=
    GenX.inpM (fun _ => 1) (F p) (center p k) k c
      (GenX.zG p.mat p.tr (fun _ => 1) (F p) k (center p k) z)
  change (∫ z, x a (seedPrefix k z) * x b (seedPrefix k z) ∂stdPi p.K) = _
  have hx (c : ℕ) : Continuous (x c) :=
    (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ (center p k) c).continuous_at₀
  simp_rw [seedPrefix_eq_restrict hk]
  rw [integral_stdPi_castLE hk (g := fun z => x a z * x b z) ((hx a).mul (hx b))]
  exact GenX.gramGM_stage p.mat p.tr (fun _ => 1) hφ hu ha hb

/-- Cholesky recursion with discarded columns held constant. -/
private def maskedChol {k : ℕ} (b : Probe k → ℝ) (i j : ℕ) : ℝ :=
  if pivot p j = 0 then 0
  else if h : j < i then
    if cls p.mat p.tr j = cls p.mat p.tr i then
      (gramOf b i j - ∑ t : Fin j, if cls p.mat p.tr t = cls p.mat p.tr i then
        maskedChol b j t * maskedChol b i t else 0) / maskedChol b j j
    else 0
  else if j = i then
    Real.sqrt (gramOf b i i - ∑ t : Fin i, if cls p.mat p.tr t = cls p.mat p.tr i then
      maskedChol b i t ^ 2 else 0)
  else 0
termination_by (i, j)
decreasing_by
  all_goals first
    | exact Prod.Lex.left _ _ h
    | exact Prod.Lex.right _ (by omega)

private lemma maskedChol_eq {k : ℕ} {b : Probe k → ℝ} (hb : MaskOK p k b) :
    ∀ i ≤ k, ∀ j, maskedChol p b i j = cholRec (cls p.mat p.tr) (gramOf b) i j := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    intro hi j
    induction j using Nat.strong_induction_on with
    | _ j hj =>
      rcases lt_trichotomy j i with h | heq | h
      · by_cases hc : cls p.mat p.tr j = cls p.mat p.tr i
        · rw [cholRec_lt_same _ _ h hc, maskedChol, dite_eq_left h, ite_eq_left hc]
          by_cases h0 : pivot p j = 0
          · rw [ite_eq_left h0, hb j (h.le.trans hi) h0, div_zero]
          · rw [ite_eq_right h0, ih j h (h.le.trans hi) j]
            congr 2
            exact Finset.sum_congr rfl fun t _ => by rw [ih j h (h.le.trans hi) t, hj t t.isLt]
        · rw [cholRec_lt_ne _ _ h hc, maskedChol, dite_eq_left h, ite_eq_right hc, ite_self]
      · subst j
        rw [maskedChol, dite_eq_right (lt_irrefl i), ite_eq_left rfl]
        by_cases h0 : pivot p i = 0
        · rw [ite_eq_left h0, hb i hi h0]
        · rw [ite_eq_right h0, cholRec_diag]
          congr 2
          exact Finset.sum_congr rfl fun t _ => by rw [hj t t.isLt]
      · rw [cholRec_gt _ _ h, maskedChol, dite_eq_right (not_lt_of_ge h.le), ite_eq_right h.ne', ite_self]

/-- P420 astra (4) [M; P422]. Smooth extension of the Cholesky table at the population probes.
Force a discarded diagonal and its column to constant zero; sqrt and inverse on retained pivots are smooth. -/
lemma chol_chart {k : ℕ} (hk : k < p.K) :
    HasCholChart p k := by
  have hp := fun u hu => popStats_diag p hk.le (u := u) hu
  have hb : MaskOK p k (popStats p k) := fun u hu h0 => (hp u hu).trans h0
  refine ⟨fun b i j => maskedChol p b i j, ?_,
    Filter.Eventually.of_forall (fun b hm i j => maskedChol_eq p hm i (Nat.le_of_lt_succ i.isLt) j), hb⟩
  have hG (i j : ℕ) : DifferentiableAt ℝ (fun b : Probe k → ℝ => gramOf b i j) (popStats p k) := by
    unfold gramOf
    split
    · split
      · exact differentiableAt_pi.1 differentiableAt_id _
      · exact differentiableAt_const _
    · exact differentiableAt_const _
  have hd : ∀ i ≤ k, ∀ j, DifferentiableAt ℝ (fun b => maskedChol p b i j) (popStats p k) := by
    intro i
    induction i using Nat.strong_induction_on with
    | _ i ih =>
      intro hi j
      induction j using Nat.strong_induction_on with
      | _ j hj =>
        by_cases h0 : pivot p j = 0
        · convert (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k)) using 1
          funext b
          rw [maskedChol, ite_eq_left h0]
        rcases lt_trichotomy j i with h | heq | h
        · by_cases hc : cls p.mat p.tr j = cls p.mat p.tr i
          · have hs : DifferentiableAt ℝ (fun b => ∑ t : Fin j, if cls p.mat p.tr t = cls p.mat p.tr i
                then maskedChol p b j t * maskedChol p b i t else 0) (popStats p k) := by
              refine DifferentiableAt.fun_sum fun t _ => ?_
              by_cases ht : cls p.mat p.tr t = cls p.mat p.tr i
              · simpa only [ite_eq_left ht] using (ih j h (h.le.trans hi) t).fun_mul (hj t t.isLt)
              · simpa only [ite_eq_right ht] using
                  (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k))
            have hn : maskedChol p (popStats p k) j j ≠ 0 := by
              rw [maskedChol_eq p hb j (h.le.trans hi) j, hp j (h.le.trans hi)]
              exact h0
            have he := ((hG i j).fun_sub hs).fun_mul ((ih j h (h.le.trans hi) j).fun_inv hn)
            convert he using 1
            funext b
            rw [maskedChol, ite_eq_right h0, dite_eq_left h, ite_eq_left hc, div_eq_mul_inv]
          · convert (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k)) using 1
            funext b
            rw [maskedChol, ite_eq_right h0, dite_eq_left h, ite_eq_right hc]
        · subst j
          let rad (b : Probe k → ℝ) := gramOf b i i - ∑ t : Fin i,
              if cls p.mat p.tr t = cls p.mat p.tr i then maskedChol p b i t ^ 2 else 0
          have hr : DifferentiableAt ℝ rad (popStats p k) := by
            refine (hG i i).fun_sub (DifferentiableAt.fun_sum fun t _ => ?_)
            by_cases ht : cls p.mat p.tr t = cls p.mat p.tr i
            · simpa only [ite_eq_left ht] using (hj t t.isLt).fun_pow 2
            · simpa only [ite_eq_right ht] using
                (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k))
          have hr0 : rad (popStats p k) ≠ 0 := by
            intro hz
            apply h0
            rw [← hp i hi, ← maskedChol_eq p hb i hi i, maskedChol, ite_eq_right h0,
              dite_eq_right (lt_irrefl i), ite_eq_left rfl]
            change Real.sqrt (rad (popStats p k)) = 0
            rw [hz, Real.sqrt_zero]
          convert hr.sqrt hr0 using 1
          funext b
          rw [maskedChol, ite_eq_right h0, dite_eq_right (lt_irrefl i), ite_eq_left rfl]
        · convert (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k)) using 1
          funext b
          rw [maskedChol, ite_eq_right h0, dite_eq_right (not_lt_of_ge h.le), ite_eq_right h.ne']
  exact differentiableAt_pi.2 fun i => differentiableAt_pi.2 fun j =>
    hd i (Nat.le_of_lt_succ i.isLt) j

def statsPair (k n : ℕ) (E : Rows p.K n) :=
  (coeff p k n E, avg (probes p k (coeff p k n E)) E)

/-- Opposite-class corrections only refer to predecessors. -/
private lemma prior_of_opp {k : ℕ} (t : Fin (k+1))
    (h : cls p.mat p.tr t = oppClass p.mat p.tr k) : (t : ℕ) < k := by
  have ht := t.isLt
  have hne : (t : ℕ) ≠ k := by
    intro he
    apply GenX.cls_ne_opp p.mat p.tr k
    simpa only [he] using h
  omega

private def chartRow {k : ℕ} (L : Fin (k+1) → Fin (k+1) → ℝ) (b : Probe k → ℝ)
    (t : Fin (k+1)) : Fin 5 → ℝ :=
  ![L (Fin.last k) t,
    if h : cls p.mat p.tr t = oppClass p.mat p.tr k then b (.noise ⟨t, prior_of_opp p t h⟩) else 0,
    if h : cls p.mat p.tr t = oppClass p.mat p.tr k then
      let s : Fin k := ⟨t, prior_of_opp p t h⟩
      b (.ansIn s) - ∑ u : Fin k, if cls p.mat p.tr u = cls p.mat p.tr k then
        L (Fin.last k) u.castSucc * b (.ansDir s u) else 0
    else 0,
    if (t : ℕ) = k ∧ usedLater p.mat p.K k ∧ pivot p k ≠ 0 then
      (L (Fin.last k) (Fin.last k))⁻¹ else 0,
    if (t : ℕ) = k then b .moment else 0]

private lemma chartRow_diff {k : ℕ}
    {L : (Probe k → ℝ) → Fin (k+1) → Fin (k+1) → ℝ}
    (hd : DifferentiableAt ℝ L (popStats p k))
    (hdiag : L (popStats p k) (Fin.last k) (Fin.last k) = pivot p k) :
    DifferentiableAt ℝ (fun b => chartRow p (L b) b) (popStats p k) := by
  have hL (t : Fin (k+1)) :
      DifferentiableAt ℝ (fun b => L b (Fin.last k) t) (popStats p k) :=
    differentiableAt_pi.1 (differentiableAt_pi.1 hd _) _
  have hb (i : Probe k) : DifferentiableAt ℝ (fun b : Probe k → ℝ => b i) (popStats p k) :=
    (ContinuousLinearMap.proj i : (Probe k → ℝ) →L[ℝ] ℝ).differentiableAt
  refine differentiableAt_pi.2 fun t => differentiableAt_pi.2 fun q => ?_
  fin_cases q
  · exact hL t
  · by_cases h : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simpa [chartRow, h] using hb (.noise ⟨t, prior_of_opp p t h⟩)
    · simp [chartRow, h, differentiableAt_const]
  · by_cases h : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simp only [chartRow, dite_eq_left h]
      apply (hb _).sub
      apply DifferentiableAt.fun_sum
      intro u _
      by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
      · simp only [ite_eq_left hu]
        exact (hL u.castSucc).fun_mul (hb (.ansDir ⟨t, prior_of_opp p t h⟩ u))
      · simp [hu, differentiableAt_const]
    · simp [chartRow, h, differentiableAt_const]
  · by_cases h : (t : ℕ) = k ∧ usedLater p.mat p.K k ∧ pivot p k ≠ 0
    · simp only [chartRow, ite_eq_left h]
      exact (hL (Fin.last k)).fun_inv (hdiag ▸ h.2.2)
    · simp [chartRow, h, differentiableAt_const]
  · by_cases h : (t : ℕ) = k
    · simpa [chartRow, h] using hb .moment
    · simp [chartRow, h, differentiableAt_const]

private lemma seedPrefix_init {d k : ℕ} (z : Vec d) :
    Fin.init (seedPrefix (k+1) z) = seedPrefix k z := rfl

private lemma popStats_apply {k : ℕ} (hk : k < p.K) (i : Probe k) :
    popStats p k i = ∫ z, probes p k (center p k) z i ∂stdPi p.K := by
  obtain ⟨hm, D, hD, C, q, r, hr, h⟩ := probes_regular p hk
  have hp : MemLp (fun z : Vec p.K => (1 + ‖z‖) ^ q) 2 (stdPi p.K) := by
    cases q with
    | zero => simpa using (memLp_const (μ := stdPi p.K) (p := 2) (1 : ℝ))
    | succ q => exact memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow q)
  have hi : MemLp (probes p k (center p k)) 2 (stdPi p.K) :=
    (hp.const_mul C).of_le (hm.comp measurable_prodMk_left).aestronglyMeasurable
      (Eventually.of_forall fun z => (le_add_of_nonneg_right (norm_nonneg (D z))).trans
        ((h z).1.trans (le_abs_self _)))
  exact ((ContinuousLinearMap.proj i : (Probe k → ℝ) →L[ℝ] ℝ).integral_comp_comm
    (hi.integrable one_le_two)).symm

private lemma integral_seedPrefix {k : ℕ} (hk : k ≤ p.K) {f : Vec k → ℝ} (hf : Continuous f) :
    (∫ z, f (seedPrefix k z) ∂stdPi p.K) = ∫ v, f v ∂stdPi k := by
  have he : (seedPrefix k : Vec p.K → Vec k) = GenX.restrRow hk := by
    funext z i
    simp only [seedPrefix, eg, dite_eq_left (i.isLt.trans_le hk), GenX.restrRow]
    rfl
  rw [he, GenX.integral_restr hk hf]

private lemma pop_chol {k : ℕ} (hk : k < p.K) (t : ℕ) :
    cholRec (cls p.mat p.tr) (gramOf (popStats p k)) k t =
      cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (F p) k (center p k)) k t := by
  refine cholRec_congr (cls p.mat p.tr) k (fun a b ha hb => ?_) t
  rw [gramOf, dite_eq_left (Nat.lt_succ_of_le ha), dite_eq_left (Nat.lt_succ_of_le hb), popStats_apply p hk]
  have hφ := regular_clamp_pl p p.φ p.regφ
  exact integral_seedPrefix p hk.le
    ((GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ (center p k) a).continuous_at₀.mul
      (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ (center p k) b).continuous_at₀)

private lemma chartRow_pop {k : ℕ} (hk : k < p.K) {L : Fin (k+1) → Fin (k+1) → ℝ}
    (hL : ∀ t, L (Fin.last k) t =
      cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (F p) k (center p k)) k t) :
    chartRow p L (popStats p k) =
      GenX.newRowStar p.mat p.tr (fun _ => 1) (F p) (S p) p.K k (center p k) := by
  let θ := center p k
  have hφ := regular_clamp_pl p p.φ p.regφ
  have hψ := regular_clamp_pl p p.ψ p.regψ
  have hS := GenX.locPL_stGM p.mat p.tr (fun _ => 1) (F p) hφ k θ
  have hx a := GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ θ a
  have ha (t : ℕ) := GenX.locPL_aRowM p.mat p.tr (P := id)
    (GenX.locPL_pgM θ) hS (ev := fun _ e => eg e) locPL_eg t
  funext t q
  fin_cases q
  · exact hL t
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simp only [chartRow, GenX.newRowStar, dite_eq_left ht,
        popStats_apply p hk]
      let f (z : Vec k) := sg (GenX.stG p.mat p.tr (fun _ => 1) (F p) k θ z) 1 t
      have hf : Continuous f := (locPL_sg hS 1 t).continuous_at₀
      calc
        _ = ∫ z : Vec p.K, f (Fin.init (seedPrefix (k+1) z)) * (seedPrefix (k+1) z) (Fin.last k)
              ∂stdPi p.K := rfl
        _ = ∫ z : Vec (k+1), f (Fin.init z) * z (Fin.last k) ∂stdPi (k+1) :=
          integral_seedPrefix p (Nat.succ_le_of_lt hk)
            ((hf.comp (continuous_pi fun i => continuous_apply i.castSucc)).mul (continuous_apply _))
        _ = 0 := integral_init_mul_last hf
    · simp [chartRow, GenX.newRowStar, ht]
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simp [chartRow, GenX.newRowStar, ht, hL, popStats_apply p hk]
      congr 1
      · exact integral_seedPrefix p hk.le ((ha t).continuous_at₀.mul (hx k).continuous_at₀)
      · apply Finset.sum_congr rfl
        intro u _
        by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
        · rw [ite_eq_left hu, ite_eq_left hu]
          exact congrArg (_ * ·) (integral_seedPrefix p hk.le
            ((ha t).continuous_at₀.mul (locPL_sg hS 1 u).continuous_at₀))
        · rw [ite_eq_right hu, ite_eq_right hu]
    · simp [chartRow, GenX.newRowStar, ht]
  · by_cases hp : pivot p k = 0
    · have hz : cholRec (cls p.mat p.tr)
          (GenX.gramG p.mat p.tr (fun _ => 1) (F p) k (center p k)) k k = 0 := hp
      simp [chartRow, GenX.newRowStar, hp, hz]
    · simp [chartRow, GenX.newRowStar, hp, hL]
  · by_cases ht : (t : ℕ) = k
    · simp only [chartRow, GenX.newRowStar, ite_eq_left ht,
        popStats_apply p hk]
      exact integral_seedPrefix p hk.le
        (GenX.locPL_mom_zGM p.mat p.tr (fun _ => 1) (F p) hφ hψ θ).continuous_at₀
    · simp [chartRow, GenX.newRowStar, ht]

private lemma chartRow_sample {k n : ℕ} (θ : GenX.ParG k) (E : Rows p.K n)
    {L : Fin (k+1) → Fin (k+1) → ℝ}
    (hL : ∀ i j, L i j = cholRec (cls p.mat p.tr) (gramOf (avg (probes p k θ) E)) i j)
    (hm : MaskOK p k (avg (probes p k θ) E)) :
    chartRow p L (avg (probes p k θ) E) =
      GenX.newRowHat p.mat p.tr (fun _ => 1) (F p) (S p) p.K k θ
        (fun i => seedPrefix (k+1) (E i)) := by
  have hav (i : Probe k) : avg (probes p k θ) E i = (∑ j, probes p k θ (E j) i) / n := by
    simp [avg, Finset.sum_apply, div_eq_inv_mul]
  have hchol (t : Fin (k+1)) : L (Fin.last k) t = cholRec (cls p.mat p.tr)
      (GenX.empGramM (fun _ => 1) (F p) θ
        (fun i => GenX.zG p.mat p.tr (fun _ => 1) (F p) k θ (seedPrefix k (E i)))) k t := by
    rw [hL]
    refine cholRec_congr (cls p.mat p.tr) k (fun a b ha hb => ?_) t
    rw [gramOf, dite_eq_left (Nat.lt_succ_of_le ha), dite_eq_left (Nat.lt_succ_of_le hb), hav]
    rfl
  funext t q
  fin_cases q
  · exact hchol t
  · simp [chartRow, GenX.newRowHat, seedPrefix_init, hav, probes]
    rfl
  · simp [chartRow, GenX.newRowHat, seedPrefix_init, hav, probes, hchol]
    rfl
  · have hdiag : L (Fin.last k) (Fin.last k) = cholRec (cls p.mat p.tr)
        (GenX.empGramM (fun _ => 1) (F p) θ
          (fun i => GenX.zG p.mat p.tr (fun _ => 1) (F p) k θ (seedPrefix k (E i)))) k k :=
      hchol (Fin.last k)
    by_cases hp : pivot p k = 0
    · have hz := (hL (Fin.last k) (Fin.last k)).trans (hm k le_rfl hp)
      simp [chartRow, GenX.newRowHat, seedPrefix_init, hp, hdiag.symm.trans hz]
    · simp [chartRow, GenX.newRowHat, seedPrefix_init, hp, hdiag]
  · simp [chartRow, GenX.newRowHat, seedPrefix_init, hav, probes]
    rfl

/-- P420 astra (3)-(4) [M; P422/P423]. Assemble newRowHat from its raw means and masked Cholesky;
a zero reciprocal slot must itself be masked. Equality uses concentration near the center and exact zero pivots. -/
lemma next_chart {k : ℕ} (hk : k < p.K)
    (hi : Linearized p.K (statsPair p k) (center p k, popStats p k))
    (hm : ∀ n, ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (statsPair p k n E).2)
    (hc : HasCholChart p k) :
    ∃ G : GenX.ParG k × (Probe k → ℝ) → GenX.ParG (k+1),
      DifferentiableAt ℝ G (center p k, popStats p k) ∧
      G (center p k, popStats p k) = center p (k+1) ∧
      Tendsto (fun n => rowLaw p.K n {E | coeff p (k+1) n E ≠ G (statsPair p k n E)}) atTop (𝓝 0) := by
  obtain ⟨L, hL, heq, hmask⟩ := hc
  have hpop (t : Fin (k+1)) := (heq.self_of_nhds hmask (Fin.last k) t).trans (pop_chol p hk t)
  let G := fun x : GenX.ParG k × (Probe k → ℝ) => GenX.growP x.1 (chartRow p (L x.2) x.2)
  refine ⟨G, ?_, ?_, ?_⟩
  · have hd : DifferentiableAt ℝ (fun x : GenX.ParG k × (Probe k → ℝ) =>
        chartRow p (L x.2) x.2) (center p k, popStats p k) :=
      (chartRow_diff p hL (hpop (Fin.last k))).comp (f := Prod.snd)
        (center p k, popStats p k) differentiableAt_snd
    refine differentiableAt_pi.2 fun i => ?_
    cases i using Fin.lastCases with
    | last => simpa only [G, GenX.growP, Fin.snoc_last] using hd
    | cast i =>
      refine differentiableAt_pi.2 fun j => ?_
      cases j using Fin.lastCases with
      | last => simpa only [G, GenX.growP, Fin.snoc_castSucc, Fin.snoc_last] using
          (differentiableAt_const (c := (0 : Fin 5 → ℝ)) (x := (center p k, popStats p k)))
      | cast j =>
        simp only [G, GenX.growP, Fin.snoc_castSucc]
        have hf : DifferentiableAt ℝ (fun x : GenX.ParG k × (Probe k → ℝ) => x.1)
            (center p k, popStats p k) := differentiableAt_fst
        exact differentiableAt_pi.1 (differentiableAt_pi.1 hf i) j
  · change GenX.growP (center p k) (chartRow p (L (popStats p k)) (popStats p k)) = _
    rw [chartRow_pop p hk hpop]
    rfl
  · obtain ⟨u, hu⟩ := hi
    have hcv : CvP (rowLaw p.K) (fun n E => ‖statsPair p k n E - (center p k, popStats p k)‖) 0 :=
      unscale_tight (fun _ _ => norm_nonneg _) (influence_tight hu)
    have hnearChart : ∀ᶠ x in 𝓝 (center p k, popStats p k), MaskOK p k x.2 → ∀ i j,
        L x.2 i j = cholRec (cls p.mat p.tr) (gramOf x.2) i j :=
      (continuous_snd.continuousAt : ContinuousAt Prod.snd (center p k, popStats p k)).tendsto
        |>.eventually heq
    obtain ⟨r, hr, hb⟩ := Metric.eventually_nhds_iff_ball.1 hnearChart
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hcv r hr)
      (fun _ => zero_le) (fun n => measure_mono_ae ?_)
    filter_upwards [hm n] with E hE hne
    by_contra hfar
    have hnear : statsPair p k n E ∈ Metric.ball (center p k, popStats p k) r := by
      simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (norm_nonneg _), not_le,
        Metric.mem_ball, dist_eq_norm] using hfar
    apply hne
    have hrow := chartRow_sample p (coeff p k n E) E (hb _ hnear hE) hE
    change coeff p (k+1) n E = GenX.growP (coeff p k n E) _
    exact (congrArg (GenX.growP (coeff p k n E)) hrow).symm

/-- Assemble the measurable empirical row without masking any pivots. -/
private lemma measurable_seedRowHat {k n : ℕ} {θ : Rows p.K n → GenX.ParG k}
    (hθ : Measurable θ) (t : Fin (k+1)) (q : Fin 5) :
    Measurable (fun E => GenX.newRowHat p.mat p.tr (fun _ => 1) (F p) (S p) p.K k (θ E)
      (fun i => seedPrefix (k+1) (E i)) t q) := by
  let b (E : Rows p.K n) := avg (probes p k (θ E)) E
  obtain ⟨D, hD, _⟩ := reg_probes p k
  have hp : Continuous (Function.uncurry (probes p k)) :=
    continuous_iff_continuousAt.2 fun x => (hD x).continuousAt
  have hb (j : Probe k) : Measurable (fun E => b E j) := by
    simp only [b, avg, Pi.smul_apply, Finset.sum_apply]
    apply measurable_const.mul
    apply Finset.measurable_sum
    intro i _
    exact (measurable_pi_apply j).comp
      (hp.measurable.comp (hθ.prodMk (measurable_pi_apply i)))
  have hav (E : Rows p.K n) (j : Probe k) :
      b E j = (∑ i, probes p k (θ E) (E i) j) / n := by
    simp [b, avg, Finset.sum_apply, div_eq_inv_mul]
  let L (E : Rows p.K n) (u : ℕ) := cholRec (cls p.mat p.tr) (gramOf (b E)) k u
  have hL (u : ℕ) : Measurable (fun E => L E u) := by
    apply measurable_cholRec
    intro a c
    by_cases ha : a < k+1
    all_goals by_cases hc : c < k+1
    all_goals simp only [gramOf, ha, hc, dite_true, dite_false]
    · exact hb _
    all_goals exact measurable_const
  have hchol (E : Rows p.K n) (u : ℕ) : L E u = cholRec (cls p.mat p.tr)
      (GenX.empGramM (fun _ => 1) (F p) (θ E)
        (fun i => GenX.zG p.mat p.tr (fun _ => 1) (F p) k (θ E) (seedPrefix k (E i)))) k u := by
    refine cholRec_congr (cls p.mat p.tr) k (fun a c ha hc => ?_) u
    rw [gramOf, dite_eq_left (Nat.lt_succ_of_le ha), dite_eq_left (Nat.lt_succ_of_le hc), hav]
    rfl
  fin_cases q
  · simpa [GenX.newRowHat, seedPrefix_init, ← hchol] using hL t
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simpa [GenX.newRowHat, ht, seedPrefix_init, hav, probes, seedPrefix] using
        hb (.noise ⟨t, prior_of_opp p t ht⟩)
    · simp [GenX.newRowHat, ht]
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · let s : Fin k := ⟨t, prior_of_opp p t ht⟩
      have hsum : Measurable (fun E => ∑ u : Fin k,
          if cls p.mat p.tr u = cls p.mat p.tr k then L E u * b E (.ansDir s u) else 0) := by
        apply Finset.measurable_sum
        intro u _
        by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
        · simpa [hu] using (hL u).fun_mul (hb (.ansDir s u))
        · simp [hu]
      convert (hb (.ansIn s)).fun_sub hsum using 1
      funext E
      simp [GenX.newRowHat, ht, seedPrefix_init, hav, probes, hchol, s]
      rfl
    · simp [GenX.newRowHat, ht]
  · by_cases ht : (t : ℕ) = k ∧ usedLater p.mat p.K k
    · simpa [GenX.newRowHat, ht, seedPrefix_init, hchol] using (hL k).fun_inv
    · simp [GenX.newRowHat, ht]
  · by_cases ht : (t : ℕ) = k
    · convert hb .moment using 1
      funext E
      simp [GenX.newRowHat, ht, seedPrefix_init, hav, probes]
      rfl
    · simp [GenX.newRowHat, ht]

/-- P420 astra (3) [S; unrestricted ranks]. The padded empirical coefficient recursion is measurable. -/
lemma coeff_measurable (k n : ℕ) : Measurable (coeff p k n) := by
  induction k with
  | zero => exact measurable_pi_iff.2 fun i => Fin.elim0 i
  | succ k ih =>
    change Measurable (fun E => GenX.growP (coeff p k n E) (GenX.newRowHat p.mat p.tr (fun _ => 1)
      (F p) (S p) p.K k (coeff p k n E) (fun i => seedPrefix (k+1) (E i))))
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun q => ?_
    refine Fin.lastCases ?_ (fun i => ?_) i
    · simpa only [GenX.growP, Fin.snoc_last] using measurable_seedRowHat p ih j q
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [GenX.growP, Fin.snoc_castSucc, Fin.snoc_last]
        exact measurable_const
      · simpa only [GenX.growP, Fin.snoc_castSucc] using
          measurable_pi_iff.1 (measurable_pi_iff.1 (measurable_pi_iff.1 ih i) j) q

/-- P420 astra (3)-(6) [S; P422, P423]. Append the joint raw means, then apply
the masked coefficient chart to form growP θ (newRowHat ...), including the projection slot. -/
theorem coeff_succ {k : ℕ} (hk : k < p.K)
    (hi : Linearized p.K (coeff p k) (center p k)) :
    Linearized p.K (coeff p (k+1)) (center p (k+1)) := by
  obtain ⟨u, hu⟩ := hi
  have ha : Linearized p.K (statsPair p k) (center p k, popStats p k) :=
    ⟨_, append_average hu (probes_regular p hk)⟩
  obtain ⟨G, hG, h0, he⟩ := next_chart p hk ha
    (mask_ae p hk (fun _ hu hz => discarded_exact p hu hz)) (chol_chart p hk)
  rw [← h0]
  exact apply_chart ha hG (coeff_measurable p (k+1)) he

/-- P420 astra (6) [S; neither repair]. The stage-zero parameter table is the unique empty array.
Its influence and same-array error are identically zero at every width. -/
lemma coeff_zero : Linearized p.K (coeff p 0) (center p 0) := by
  have hc : ∀ n E, coeff p 0 n E = 0 := fun _ _ => Subsingleton.elim _ _
  have hx : center p 0 = 0 := Subsingleton.elim _ _
  refine ⟨fun _ => 0, ?_, measurable_const, MemLp.zero, by simp, ?_⟩
  · exact fun n => measurable_const' fun E E' => (hc n E).trans (hc n E').symm
  · intro ε hε
    simp only [hc, hx, avg, Finset.sum_const_zero, smul_zero, sub_zero, norm_zero,
      mul_zero, abs_zero, hε.not_ge, Set.ofPred_false, measure_empty]
    exact tendsto_const_nhds

/-- P420 astra (6) [S; P422/P423 handled by step]. Empty coefficient table then induct on the
*common* clamped tape, with earlier zero pivots identified before linearizing the next slot. -/
theorem coeff_expansion (k : ℕ) (hk : k ≤ p.K) :
    Linearized p.K (coeff p k) (center p k) := by
  induction k with
  | zero => exact coeff_zero p
  | succ k ih => exact coeff_succ p (Nat.lt_of_succ_le hk) (ih (Nat.le_of_succ_le hk))

def stored (n : ℕ) (E : Rows p.K n) : Vec p.K :=
  fun j => GenX.pg (coeff p p.K n E) 4 j j

private abbrev clampedInput : GenX.InMap := GenX.xM (fun _ => 1) (F p) (S p)

private lemma meas_clampedInput : GenX.Meas (clampedInput p) :=
  GenX.meas_xM (fun _ => 1) (regular_clamp_pl p p.φ p.regφ) (regular_clamp_pl p p.ψ p.regψ)

private def readMoments {n : ℕ} (G : Rows p.K n) : Vec p.K :=
  fun j => GenX.momF (S p) G j

private lemma measurable_readMoments (n : ℕ) :
    Measurable (readMoments p (n := n)) :=
  measurable_pi_iff.2 fun j => GenX.measurable_momF (regular_clamp_pl p p.ψ p.regψ) j

private lemma stored_eq_readMoments (n : ℕ) :
    stored p n = readMoments p ∘ GenX.resGen p.mat p.tr (clampedInput p) p.K := by
  funext E j
  have he : (fun i => seedPrefix p.K (E i)) = E :=
    funext fun i => funext fun t => GenX.eg_of_lt (E i) t
  unfold stored coeff
  rw [he]
  exact (GenX.momF_resGenM p.mat p.tr (fun _ => 1) (F p) (S p) p.K E j.isLt).symm

/-- P420 astra (3) [S; P422 identification]. Read the stored diagonal using `momF_resGenM`:
`fibreG` / `resampleGen_joint` give the law for the *whole* clamped tape, not just its individual slots. -/
lemma fixed_law (n : ℕ) : (p.law n).map (p.fixed n) =
    (rowLaw p.K n).map (stored p n) := by
  have hg := GenX.measurable_gvarsTM p.mat p.tr (fun _ => 1) (φ := F p) (ψ := S p)
    (meas_clampedInput p) (n := n) p.K
  have hs := GenX.measurable_resGen p.mat p.tr (clampedInput p) (meas_clampedInput p)
    (n := n) p.K
  change (matsLaw p.M n).map
    (readMoments p ∘ GenX.gvarsT p.mat p.tr (clampedInput p) n p.K) = _
  rw [stored_eq_readMoments, ← Measure.map_map (measurable_readMoments p n) hg,
    ← Measure.map_map (measurable_readMoments p n) hs,
    GenX.resampleGen_law p.mat p.tr (clampedInput p) (meas_clampedInput p)]

/-- P420 astra §2 [S; P422 identification]. Clamping both inputs and tests to momStar leaves
population parameters unchanged through K (`thetaStarG_congr_at`, `pg_star4_eq`). -/
lemma fixed_center (j : Fin p.K) : GenX.pg (center p p.K) 4 j j = p.star j := by
  unfold center
  rw [GenX.thetaStarG_congr_at p.mat p.tr (fun _ => 1) (φ := p.φ) (ψ := p.ψ) p.K p.K]
  · exact GenX.pg_star4_eq p.mat p.tr (fun _ => 1) p.φ p.ψ j.isLt
  · intro a ha z
    have h : (fun b : Fin a => GenX.pg
        (GenX.thetaStarG p.mat p.tr (fun _ => 1) p.φ p.ψ p.K a) 4 b b) =
        fun b : Fin a => if hb : b.val < p.K then p.star ⟨b.val, hb⟩ else 0 := by
      funext b
      rw [dite_eq_left (b.isLt.trans ha)]
      exact GenX.pg_star4_eq p.mat p.tr (fun _ => 1) p.φ p.ψ b.isLt
    exact ⟨congrArg (fun s => p.φ a s z) h, congrArg (fun s => p.ψ a s z) h⟩

/-- P420 astra (6) [S; both repairs upstream]. Extract the stored moments by a fixed linear
projection on the *same* expansion, with their centers identified via the clamped population recursion. -/
lemma stored_expansion (hc : Linearized p.K (coeff p p.K) (center p p.K))
    (hm : ∀ j : Fin p.K, GenX.pg (center p p.K) 4 j j = p.star j) :
    Linearized p.K (stored p) p.star := by
  obtain ⟨u, hX, hu, h₂, h₀, he⟩ := hc
  let T : GenX.ParG p.K →L[ℝ] Vec p.K :=
    ContinuousLinearMap.pi fun j =>
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 5 => ℝ) 4).comp
        ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p.K => Fin 5 → ℝ) j).comp
          (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p.K => Fin p.K → Fin 5 → ℝ) j))
  have hT (θ : GenX.ParG p.K) (j : Fin p.K) : T θ j = GenX.pg θ 4 j j := by
    simp [T, GenX.pg, j.isLt]
  have hcenter : T (center p p.K) = p.star := funext fun j => (hT _ j).trans (hm j)
  have hstored (n : ℕ) : stored p n = T ∘ coeff p p.K n := by
    funext E j
    exact (hT _ j).symm
  have hnorm (θ : GenX.ParG p.K) : ‖T θ‖ ≤ ‖θ‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
    exact (norm_le_pi_norm (θ j j) 4).trans
      ((norm_le_pi_norm (θ j) j).trans (norm_le_pi_norm θ j))
  refine ⟨T ∘ u, ?_, T.continuous.measurable.comp hu, T.comp_memLp' h₂, ?_, ?_⟩
  · intro n
    rw [hstored]
    exact T.continuous.measurable.comp (hX n)
  · have hi : Integrable u (stdPi p.K) := h₂.integrable (by norm_num)
    simp [T.integral_comp_comm hi, h₀]
  · have havg (n : ℕ) (E : Rows p.K n) : avg (T ∘ u) E = T (avg u E) := by
      simp [avg, map_sum]
    intro ε hε
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (he ε hε)
      (fun _ => zero_le) fun n => measure_mono fun E hE => ?_
    simp only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg
      (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))] at hE ⊢
    rw [hstored, Function.comp_apply, ← hcenter, havg, ← map_sub, ← map_sub] at hE
    exact hE.trans (mul_le_mul_of_nonneg_left (hnorm _) (Real.sqrt_nonneg _))

/-- The bounded-continuous tests characterize weak convergence of the pushed-forward laws. -/
private lemma inLawTo_iff_distribution {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {E : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    {Y : ∀ n, Ω n → E} {ν : Measure E} [IsProbabilityMeasure ν] :
    InLawTo P Y ν ↔ TendstoInDistribution Y atTop id P ν := by
  constructor
  · rintro ⟨hm, ht⟩
    refine (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ hm aemeasurable_id).2 ?_
    intro g
    apply ht g g.continuous
    refine ⟨dist g 0, fun x => ?_⟩
    simpa [Real.dist_eq] using BoundedContinuousFunction.dist_coe_le_dist (f := g) (g := 0) x
  · intro h
    refine ⟨h.forall_aemeasurable, fun g hg ⟨C, hC⟩ => ?_⟩
    let f : BoundedContinuousFunction E ℝ := BoundedContinuousFunction.mkOfBound ⟨g, hg⟩ (C + C) (fun x y => by
      have h := dist_triangle (g x) 0 (g y)
      have h' : dist (g x) (g y) ≤ |g x| + |g y| := by
        simpa [Real.dist_eq, abs_neg] using h
      exact h'.trans (add_le_add (hC x) (hC y)))
    exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
      h.forall_aemeasurable aemeasurable_id).1 h f

/-- The Gaussian with covariance `R Rᵀ`, in ordinary Pi coordinates. -/
private lemma map_multivariateGaussian_factor {j : ℕ} (R : Matrix (Fin j) (Fin j) ℝ) :
    (multivariateGaussian 0 (R * R.transpose)).map (WithLp.ofLp (p := 2)) = gaussLaw R := by
  have hm := (Blocks.matCLM R).continuous.measurable
  rw [← Blocks.rows_gauss, ← Blocks.stdG_map_toLp, Measure.map_map hm (by fun_prop),
    Measure.map_map (by fun_prop) (hm.comp (by fun_prop))]
  rfl

/-- P420 astra (2) [M; neither repair]. Express the joint iid influence limit in ordinary Pi
coordinates and gaussLaw's square-factor convention; use iid_joint_clt and testCov_posSemidef. -/
lemma iid_gauss {d j : ℕ} (u : Vec d → Vec j) (hm : Measurable u)
    (h₂ : MemLp u 2 (stdPi d)) (h₀ : (∫ z, u z ∂stdPi d) = 0) :
    ∃ R : Fin j → Fin j → ℝ,
      InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R) := by
  let ψ : Fin j → Vec d → ℝ := fun i z => u z i
  have hmψ (i : Fin j) : Measurable (ψ i) := (measurable_pi_apply i).comp hm
  have h₂ψ (i : Fin j) : MemLp (ψ i) 2 (stdPi d) :=
    h₂.continuousLinearMap_comp (ContinuousLinearMap.proj (R := ℝ) i)
  have h₀ψ (i : Fin j) : (∫ z, ψ i z ∂stdPi d) = 0 := by
    change (∫ z, (ContinuousLinearMap.proj (R := ℝ) i) (u z) ∂stdPi d) = 0
    rw [ContinuousLinearMap.integral_comp_comm _ (h₂.integrable one_le_two), h₀, map_zero]
  let C := CLT.testCov (stdPi d) ψ
  let R := CFC.sqrt C
  have hC : C.PosSemidef := CLT.testCov_posSemidef (stdPi d) h₂ψ
  have hR : R * R.transpose = C := by
    have hs : R.conjTranspose = R := (CFC.sqrt_nonneg C).isSelfAdjoint
    rw [Matrix.conjTranspose_eq_transpose_of_trivial] at hs
    rw [hs]
    exact CFC.sqrt_mul_sqrt_self C hC.nonneg
  have hmap : (multivariateGaussian 0 C).map (WithLp.ofLp (p := 2)) = gaussLaw R :=
    hR ▸ map_multivariateGaussian_factor R
  let : IsProbabilityMeasure (gaussLaw R) := by
    unfold gaussLaw
    infer_instance
  have h := (CLT.iid_joint_clt (stdPi d) hmψ h₂ψ).continuous_comp
    (g := WithLp.ofLp (p := 2)) (by fun_prop)
  have hfl : (fun n (E : Rows d n) => WithLp.ofLp (CLT.jointFluctuation (stdPi d) ψ n E)) =
      (fun (n : ℕ) (E : Rows d n) => Real.sqrt n • avg u E) := by
    funext n E i
    change CLT.fluctuation (stdPi d) (ψ i) n E = (Real.sqrt n • avg u E) i
    rw [CLT.fluctuation_eq_sqrt_mean, h₀ψ, sub_zero]
    simp only [avg, ψ, Pi.smul_apply, smul_eq_mul, Finset.sum_apply, div_eq_mul_inv]
    ring
  have hd := CLT.tendstoInDistribution_id_of_map_eq h hmap
  refine ⟨R, inLawTo_iff_distribution.mpr ?_⟩
  rw [← hfl]
  exact hd

/-- P420 astra (2) [M; neither repair]. Slutsky on the common iid array (not an independent copy);
convert the bounded-continuous tests to varying-space convergence in distribution and back. -/
lemma iid_slutsky {d j : ℕ} {u : Vec d → Vec j} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    {R : Fin j → Fin j → ℝ} (hm : ∀ n, Measurable (X n))
    (he : InProbTo (rowLaw d) (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0)
    (hu : InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R)) :
    InLawTo (rowLaw d) (fun n E => Real.sqrt n • (X n E - x)) (gaussLaw R) := by
  let U : ∀ n, Rows d n → Vec j := fun n E => Real.sqrt n • avg u E
  let Y : ∀ n, Rows d n → Vec j := fun n E => Real.sqrt n • (X n E - x)
  let : IsProbabilityMeasure (gaussLaw R) := by
    unfold gaussLaw
    infer_instance
  have hU : TendstoInDistribution U atTop id (rowLaw d) (gaussLaw R) :=
    (inLawTo_iff_distribution (P := rowLaw d) (Y := U)).mp hu
  let U' (n : ℕ) := (hU.forall_aemeasurable n).mk (U n)
  have hue (n : ℕ) : U n =ᵐ[rowLaw d n] U' n := (hU.forall_aemeasurable n).ae_eq_mk
  have hU' : TendstoInDistribution U' atTop id (rowLaw d) (gaussLaw R) :=
    hU.congr hue EventuallyEq.rfl
  let D (n : ℕ) (E : Rows d n) := Y n E - U' n E
  have hDm (n : ℕ) : Measurable (D n) :=
    (((hm n).sub_const x).const_smul (Real.sqrt n)).sub (hU.forall_aemeasurable n).measurable_mk
  have hD : CLT.CvPDist (rowLaw d) D 0 := by
    intro ε hε
    refine (he ε hε).congr' (Eventually.of_forall fun n => ?_)
    apply measure_congr
    filter_upwards [hue n] with E hE
    have hnorm : ‖Y n E - U n E‖ = Real.sqrt n * ‖X n E - x - avg u E‖ := by
      simp only [Y, U, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
    simp only [D, dist_zero_right, ← hE, hnorm, sub_zero,
      abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg (X n E - x - avg u E)))]
  have hs := CLT.varying_continuous_comp_prodMk_cvpDist
    (g := fun z : Vec j × Vec j => z.2 + z.1) hU' hDm hD (by fun_prop)
  simp only [D, sub_add_cancel, zero_add, id_eq] at hs
  exact (inLawTo_iff_distribution (P := rowLaw d) (Y := Y)).mpr hs

/-- P420 astra (2),(6) [S; neither repair]. Joint CLT from a same-array expansion.
Apply the iid CLT just once, to all coordinates of the *one* vector influence. -/
theorem linearized_clt {d j : ℕ} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    (hx : Linearized d X x) :
    ∃ R : Fin j → Fin j → ℝ,
      InLawTo (rowLaw d) (fun n E => Real.sqrt n • (X n E - x)) (gaussLaw R) := by
  obtain ⟨u, hm, hum, h₂, h₀, he⟩ := hx
  obtain ⟨R, hu⟩ := iid_gauss u hum h₂ h₀
  exact ⟨R, iid_slutsky hm he hu⟩

/-- P420 astra (3) [S; P422]. Move the joint root-n limit from iid rows to original matrices,
using measurability of the clamped program, exact pushforward and a deterministic affine recentering. -/
lemma transport_fixed {R : Fin p.K → Fin p.K → ℝ}
    (hμ : ∀ n, (p.law n).map (p.fixed n) = (rowLaw p.K n).map (stored p n))
    (hR : InLawTo (rowLaw p.K) (fun n E => Real.sqrt n • (stored p n E - p.star)) (gaussLaw R)) :
    InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  let A (n : ℕ) (v : Vec p.K) : Vec p.K := Real.sqrt n • (v - p.star)
  have hA (n : ℕ) : Measurable (A n) := by
    unfold A
    fun_prop
  have hf (n : ℕ) : Measurable (p.fixed n) :=
    (measurable_readMoments p n).comp
      (GenX.measurable_gvarsTM p.mat p.tr (fun _ => 1) (φ := F p) (ψ := S p) (meas_clampedInput p) p.K)
  have hs (n : ℕ) : Measurable (stored p n) := by
    rw [stored_eq_readMoments]
    exact (measurable_readMoments p n).comp
      (GenX.measurable_resGen p.mat p.tr (clampedInput p) (meas_clampedInput p) p.K)
  have hmap (n : ℕ) : (p.law n).map (A n ∘ p.fixed n) =
      (rowLaw p.K n).map (A n ∘ stored p n) := by
    rw [← Measure.map_map (hA n) (hf n), ← Measure.map_map (hA n) (hs n), hμ n]
  refine ⟨fun n => ((hA n).comp (hf n)).aemeasurable, fun g hg hb => ?_⟩
  refine (hR.2 g hg hb).congr' (Eventually.of_forall fun n => ?_)
  change (∫ E, g ((A n ∘ stored p n) E) ∂rowLaw p.K n) =
    ∫ W, g ((A n ∘ p.fixed n) W) ∂p.law n
  rw [← integral_map ((hA n).comp (hs n)).aemeasurable hg.aestronglyMeasurable,
    ← integral_map ((hA n).comp (hf n)).aemeasurable hg.aestronglyMeasurable, hmap n]

end Clamp

/-- P420 astra §2 (2) [S; P422 and P423]. Joint centered Gaussian CLT, with all scalar arguments
clamped. Live scalar restoration is separate and must use the original matrices for tangent queries. -/
theorem fixed_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  obtain ⟨R, hR⟩ := Clamp.linearized_clt (Clamp.stored_expansion p
    (Clamp.coeff_expansion p p.K le_rfl) (Clamp.fixed_center p))
  exact ⟨R, Clamp.transport_fixed p (Clamp.fixed_law p) hR⟩

end TensorEngine.TopKLimit.B6
