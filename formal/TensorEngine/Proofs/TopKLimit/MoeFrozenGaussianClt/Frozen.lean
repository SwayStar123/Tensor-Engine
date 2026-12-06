import Mathlib.Tactic.DeriveFintype
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core

/-!
Scalar-*clamped* program on the common iid innovation array. Instead of differentiating an
unrolled V-statistic in pinned rows, keep the finite-dimensional conditioning coefficients as
state. Then P420 astra (5) is just the plug-in expansion of ONE empirical average per stage.
The state includes the empirical projection onto previously revealed transpose directions.
The population and sample use exactly the same GenX slots and matrix labels.
-/

open MeasureTheory ProbabilityTheory Filter Topology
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

/-- P420 astra §2 [S; P422]. C11 with polynomial weight gives pseudo-Lipschitz rows at each
fixed scalar argument. The clamped map ignores its first vector, including on padding slots. -/
lemma jointPL (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  sorry

def center (k : ℕ) : GenX.ParG k :=
  GenX.thetaStarG p.mat p.tr (fun _ => 1) (F p) (S p) p.K k

def seedPrefix {d : ℕ} (k : ℕ) (z : Vec d) : Vec k := fun i => eg z i

def coeff (k n : ℕ) (E : Rows p.K n) : GenX.ParG k :=
  GenX.thetaHatG p.mat p.tr (fun _ => 1) (F p) (S p) p.K k (fun i => seedPrefix k (E i))

/-- The mask is indexed by the very population pivot of `exact_of_momentFree`, not an
independently specified matrix inverse or pivot guessed from the live MoE. -/
def pivot (u : ℕ) : ℝ :=
  cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (F p) u (center p u)) u u

/-- P420 astra (4) [S; P422 zero-pivot identification]. At the clamped program's own `thetaStarG`,
a zero Cholesky diagonal forces the corresponding executed residual to vanish for *every* draw.
Use `exact_of_momentFree` and `empPivot_eq_zero_of_rel`; this includes last uses of a matrix. -/
lemma discarded_exact {u : ℕ} (hu : u < p.K) (h0 : pivot p u = 0)
    (n : ℕ) (W : p.Draw n) :
    GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0 := by
  sorry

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

/-- P420 astra (4)-(6) [M; P423 fixed-probe qualification]. With seeds fixed, expand all row
products jointly in θ, including the direction row in the projection. No "moving L is constant" rule. -/
lemma probes_regular {k : ℕ} (hk : k < p.K) : ProbeTaylor (probes p k) (center p k) := by
  sorry

def gramOf {k : ℕ} (b : Probe k → ℝ) (i j : ℕ) : ℝ :=
  if hi : i < k+1 then if hj : j < k+1 then b (.gram ⟨i,hi⟩ ⟨j,hj⟩) else 0 else 0

/-- A fixed-rank chart agrees with the unmodified Cholesky computation on its rank stratum. -/
def MaskOK (k : ℕ) (b : Probe k → ℝ) : Prop :=
  ∀ u ≤ k, pivot p u = 0 → cholRec (cls p.mat p.tr) (gramOf b) u u = 0

/-- P420 astra (4) [M; P422]. Identify the raw Gram at the resampled empirical parameters with
the executed input Gram in law (`rowPivot_measure`); the deterministic frozen mask is valid a.s. -/
lemma mask_ae {k : ℕ} (hk : k < p.K)
    (hz : ∀ u < p.K, pivot p u = 0 → ∀ n (W : p.Draw n),
      GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0) (n : ℕ) :
    ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (avg (probes p k (coeff p k n E)) E) := by
  sorry

def popStats (k : ℕ) := ∫ z, probes p k (center p k) z ∂stdPi p.K

def HasCholChart (k : ℕ) : Prop :=
  ∃ L : (Probe k → ℝ) → Fin (k+1) → Fin (k+1) → ℝ,
      DifferentiableAt ℝ L (popStats p k) ∧
      (∀ᶠ b in 𝓝 (popStats p k), MaskOK p k b → ∀ i j,
        L b i j = cholRec (cls p.mat p.tr) (gramOf b) i j) ∧ MaskOK p k (popStats p k)

/-- P420 astra (4) [M; P422]. Smooth extension of the Cholesky table at the population probes.
Force a discarded diagonal and its column to constant zero; sqrt and inverse on retained pivots are smooth. -/
lemma chol_chart {k : ℕ} (hk : k < p.K) :
    HasCholChart p k := by
  sorry

def statsPair (k n : ℕ) (E : Rows p.K n) :=
  (coeff p k n E, avg (probes p k (coeff p k n E)) E)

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
  sorry

/-- P420 astra (3) [S; unrestricted ranks]. Coefficients of the clamped row map are measurable:
use measurability of thetaHatG and restriction to the first k seed coordinates. -/
lemma coeff_measurable (k n : ℕ) : Measurable (coeff p k n) := by
  sorry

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
  sorry

/-- P420 astra (6) [S; P422/P423 handled by step]. Empty coefficient table then induct on the
*common* clamped tape, with earlier zero pivots identified before linearizing the next slot. -/
theorem coeff_expansion (k : ℕ) (hk : k ≤ p.K) :
    Linearized p.K (coeff p k) (center p k) := by
  induction k with
  | zero => exact coeff_zero p
  | succ k ih => exact coeff_succ p (Nat.lt_of_succ_le hk) (ih (Nat.le_of_succ_le hk))

def stored (n : ℕ) (E : Rows p.K n) : Vec p.K :=
  fun j => GenX.pg (coeff p p.K n E) 4 j j

/-- P420 astra (3) [S; P422 identification]. Read the stored diagonal using `momF_resGenM`:
`fibreG` / `resampleGen_joint` give the law for the *whole* clamped tape, not just its individual slots. -/
lemma fixed_law (n : ℕ) : (p.law n).map (p.fixed n) =
    (rowLaw p.K n).map (stored p n) := by
  sorry

/-- P420 astra §2 [S; P422 identification]. Clamping both inputs and tests to momStar leaves
population parameters unchanged through K (`thetaStarG_congr_at`, `pg_star4_eq`). -/
lemma fixed_center (j : Fin p.K) : GenX.pg (center p p.K) 4 j j = p.star j := by
  sorry

/-- P420 astra (6) [S; both repairs upstream]. Extract the stored moments by a fixed linear
projection on the *same* expansion, with their centers identified via the clamped population recursion. -/
lemma stored_expansion (hc : Linearized p.K (coeff p p.K) (center p p.K))
    (hm : ∀ j : Fin p.K, GenX.pg (center p p.K) 4 j j = p.star j) :
    Linearized p.K (stored p) p.star := by
  sorry

/-- P420 astra (2) [M; neither repair]. Express the joint iid influence limit in ordinary Pi
coordinates and gaussLaw's square-factor convention; use iid_joint_clt and testCov_posSemidef. -/
lemma iid_gauss {d j : ℕ} (u : Vec d → Vec j) (hm : Measurable u)
    (h₂ : MemLp u 2 (stdPi d)) (h₀ : (∫ z, u z ∂stdPi d) = 0) :
    ∃ R : Fin j → Fin j → ℝ,
      InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R) := by
  sorry

/-- P420 astra (2) [M; neither repair]. Slutsky on the common iid array (not an independent copy);
convert the bounded-continuous tests to varying-space convergence in distribution and back. -/
lemma iid_slutsky {d j : ℕ} {u : Vec d → Vec j} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    {R : Fin j → Fin j → ℝ} (hm : ∀ n, Measurable (X n))
    (he : InProbTo (rowLaw d) (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0)
    (hu : InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R)) :
    InLawTo (rowLaw d) (fun n E => Real.sqrt n • (X n E - x)) (gaussLaw R) := by
  sorry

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
  sorry

end Clamp

/-- P420 astra §2 (2) [S; P422 and P423]. Joint centered Gaussian CLT, with all scalar arguments
clamped. Live scalar restoration is separate and must use the original matrices for tangent queries. -/
theorem fixed_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  obtain ⟨R, hR⟩ := Clamp.linearized_clt (Clamp.stored_expansion p
    (Clamp.coeff_expansion p p.K le_rfl) (Clamp.fixed_center p))
  exact ⟨R, Clamp.transport_fixed p (Clamp.fixed_law p) hR⟩

end TensorEngine.TopKLimit.B6
