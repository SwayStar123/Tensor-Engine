import Mathlib.Analysis.Calculus.FDeriv.Measurable
import Mathlib.Analysis.Normed.Operator.Prod
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Probability

/-! Influence expansions for empirical averages and smooth charts. -/
open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section

namespace TensorEngine.CLT.Empirical
open Programs TopKLimit

abbrev Vec (d : ℕ) := Fin d → ℝ

abbrev Rows (d n : ℕ) := Fin n → Vec d
abbrev rowLaw (d n : ℕ) := Limits.weightLaw n d

def avg {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] {d n : ℕ}
    (f : Vec d → V) (E : Rows d n) : V := (n : ℝ)⁻¹ • ∑ i, f (E i)

/-- A joint influence expansion on the same innovation array. -/
def HasInfluence {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [MeasurableSpace V]
    (d : ℕ) (X : ∀ n, Rows d n → V) (x : V) (u : Vec d → V) : Prop :=
  (∀ n, Measurable (X n)) ∧ Measurable u ∧ MemLp u 2 (stdPi d) ∧
    (∫ z, u z ∂stdPi d) = 0 ∧ CvP (rowLaw d)
      (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0

def Linearized {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [MeasurableSpace V]
    (d : ℕ) (X : ∀ n, Rows d n → V) (x : V) : Prop :=
  ∃ u, HasInfluence d X x u

section Delta
variable {d : ℕ} {V H : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
  [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
  [NormedAddCommGroup H] [NormedSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
  [FiniteDimensional ℝ H]

/-- Taylor expansion in the parameters with a polynomial envelope in the innovation. -/
def ProbeTaylor (f : V → Vec d → H) (x : V) : Prop :=
  Measurable (Function.uncurry f) ∧ ∃ D : Vec d → V →L[ℝ] H, Measurable D ∧
    ∃ C : ℝ, ∃ q : ℕ, ∃ r > 0, ∀ z,
    ‖f x z‖ + ‖D z‖ ≤ C * (1 + ‖z‖)^q ∧
    ∀ h : V, ‖h‖ < r → ‖f (x+h) z - f x z - D z h‖ ≤ C * (1 + ‖z‖)^q * ‖h‖^2

def appendIF (f : V → Vec d → H) (x : V) (u : Vec d → V) (z : Vec d) : V × H :=
  (u z, f x z - (∫ w, f x w ∂stdPi d) +
    ∫ w, (fderiv ℝ (fun t => f t w) x) (u z) ∂stdPi d)

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
  [MeasurableSpace H] [BorelSpace H] [FiniteDimensional ℝ H] in
/-- Averaging commutes with continuous linear maps. -/
lemma avg_clm (L : V →L[ℝ] H) (u : Vec d → V) {n : ℕ} (E : Rows d n) :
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

lemma unscale_tight {Z : ∀ n, Rows d n → ℝ} (hZ : ∀ n E, 0 ≤ Z n E)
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
  have hp := FirstStepTie.small_mul_tight hc h (fun n E => mul_nonneg (Real.sqrt_nonneg _) (hZ n E))
  refine cvp_dominate hp ?_
  filter_upwards [eventually_gt_atTop 0] with n hn E
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  rw [abs_of_nonneg (hZ n E)]
  exact le_of_eq (by field_simp)

omit [BorelSpace V] in
lemma influence_tight {X : ∀ n, Rows d n → V} {x : V} {u : Vec d → V}
    (hu : HasInfluence d X x u) :
    Tight (rowLaw d) fun n E => Real.sqrt n * ‖X n E - x‖ := by
  have h := avg_tight hu.2.2.1
  rw [hu.2.2.2.1] at h
  simp only [sub_zero] at h
  refine Tight.mono (Eventually.of_forall fun n E => ?_) ((FirstStepTie.small_tight hu.2.2.2.2).add h)
  rw [← mul_add]
  apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg _)
  simpa only [add_comm] using norm_le_insert' (X n E - x) (avg u E)

omit [MeasurableSpace H] [BorelSpace H] [FiniteDimensional ℝ H] in
private lemma norm_avg_le {f : Vec d → H} {b : Vec d → ℝ} {n : ℕ} (E : Rows d n)
    (h : ∀ z, ‖f z‖ ≤ b z) : ‖avg f E‖ ≤ avg b E := by
  rw [avg, avg, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), smul_eq_mul]
  exact mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans
    (Finset.sum_le_sum fun i _ => h (E i))) (by positivity)

omit [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
  [MeasurableSpace H] [BorelSpace H] [FiniteDimensional ℝ H] in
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

/-- Append an empirical average evaluated at the random old parameters. -/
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
      ((FirstStepTie.small_tight hB').add (tight_const (∫ z, b z ∂stdPi d)))
  have hSB : Tight (rowLaw d) (fun n E => S n E * avg b E) :=
    ht.mul htB hbavg₀
  have hS₀ : ∀ n E, 0 ≤ S n E := fun _ _ => mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
  have hT := FirstStepTie.small_mul_tight hh hSB (fun n E => mul_nonneg (hS₀ n E) (hbavg₀ n E))
  have hL := FirstStepTie.small_mul_tight hA ht hS₀
  have he : CvP (rowLaw d) err 0 := hue
  have hE := ((CvP.const (μ := rowLaw d) ‖A‖).mul he).congr_lim (mul_zero _)
  let Z n (E : Rows d n) := err n E + S n E * avg b E * ‖h n E‖ +
    S n E * ‖avg D E - A‖ + ‖A‖ * err n E
  let G n : Set (Rows d n) := {E | ‖h n E‖ < r}
  let T n (E : Rows d n) := Real.sqrt n * ‖(X n E, avg (f (X n E)) E) -
    (x, m) - avg (fun z => (u z, v z)) E‖
  change CvP (rowLaw d) T 0
  have hZ : CvP (rowLaw d) Z 0 := by
    simpa only [Z, mul_comm ‖h _ _‖, mul_comm ‖avg D _ - A‖] using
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

/-- Postcompose an influence expansion with a differentiable chart. -/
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
  have hT := FirstStepTie.small_mul_tight hqX ht (fun n E => mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))
  have hL := ((CvP.const (μ := rowLaw d) ‖A‖).mul (show CvP (rowLaw d)
    (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0 from hu.2.2.2.2)).congr_lim (mul_zero _)
  let T n (E : Rows d n) := Real.sqrt n * ‖Y n E - g x - avg (A ∘ u) E‖
  let Z n (E : Rows d n) := S n E * q (X n E) +
    ‖A‖ * (Real.sqrt n * ‖X n E - x - avg u E‖)
  let G n : Set (Rows d n) := {E | Y n E = g (X n E)}
  change CvP (rowLaw d) T 0
  have hZ : CvP (rowLaw d) Z 0 := by
    simpa only [Z, mul_comm (q _)] using (hT.add hL).congr_lim (zero_add 0)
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

end TensorEngine.CLT.Empirical
