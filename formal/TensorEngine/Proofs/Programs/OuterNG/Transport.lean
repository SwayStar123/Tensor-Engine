import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import Mathlib.Analysis.SpecialFunctions.SmoothTransition
import Mathlib.MeasureTheory.Measure.WithDensity
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.Univ.PolyComp
import TensorEngine.Proofs.Programs.Univ.PolySmooth
import TensorEngine.Proofs.Programs.Univ.Tanh

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS

/-- Width zero gets a probability law too; every positive width counts rows with multiplicity. -/
def empiricalLaw {n j : ℕ} (rows : Fin n → Fin j → ℝ) : Measure (Fin j → ℝ) :=
  if n = 0 then Measure.dirac 0
  else ((n : ℝ≥0∞)⁻¹) • ∑ i, Measure.dirac (rows i)

instance {n j : ℕ} (rows : Fin n → Fin j → ℝ) : IsProbabilityMeasure (empiricalLaw rows) := by
  by_cases hn : n = 0
  · rw [empiricalLaw, if_pos hn]
    infer_instance
  · constructor
    simp only [empiricalLaw, if_neg hn, Measure.smul_apply, smul_eq_mul, Measure.finsetSum_apply,
      measure_univ, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact ENNReal.inv_mul_cancel (by exact_mod_cast hn) (ENNReal.natCast_ne_top n)

/-- Use the Euclidean ground distance of P73 §2.4 on the coordinates of a row. -/
def rowDistance {j : ℕ} (x y : Fin j → ℝ) : ℝ≥0∞ :=
  edist (WithLp.toLp 2 x : EuclideanSpace ℝ (Fin j)) (WithLp.toLp 2 y)

/-- Kantorovich's primal formula, with extended cost so infinite transport cost stays infinite. -/
def wasserstein {j : ℕ} (q : ℝ) (μ ν : Measure (Fin j → ℝ)) : ℝ≥0∞ :=
  ⨅ (π : Measure ((Fin j → ℝ) × (Fin j → ℝ))) (_ : π.fst = μ) (_ : π.snd = ν),
    (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q)

/-- Allows change of variables for the powered transport cost. -/
theorem measurable_rowDistance {j : ℕ} :
    Measurable (fun z : (Fin j → ℝ) × (Fin j → ℝ) => rowDistance z.1 z.2) := by
  have h : Measurable (WithLp.toLp 2 : (Fin j → ℝ) → EuclideanSpace ℝ (Fin j)) :=
    (PiLp.continuous_toLp 2 _).measurable
  exact (h.comp measurable_fst).edist (h.comp measurable_snd)

/-- Each fiber of the selector contributes its cardinality to the squared distance. -/
private theorem rowDistance_select_le {j k m : ℕ} (sel : Fin k → Fin j)
    (hm : ∀ a, (Finset.univ.filter (fun i => sel i = a)).card ≤ m)
    (x y : Fin j → ℝ) :
    rowDistance (fun i => x (sel i)) (fun i => y (sel i)) ≤
      ENNReal.ofReal (Real.sqrt m) * rowDistance x y := by
  let f : Fin j → ℝ := fun a => (x a - y a) ^ 2
  have hfiber (a : Fin j) : (∑ i ∈ Finset.univ.filter (fun i => sel i = a), f (sel i)) =
      ((Finset.univ.filter (fun i => sel i = a)).card : ℝ) * f a := by
    calc
      _ = ∑ _i ∈ Finset.univ.filter (fun i => sel i = a), f a := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [(Finset.mem_filter.mp hi).2]
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]
  have hsum : (∑ i, f (sel i)) ≤ (m : ℝ) * ∑ a, f a := calc
    _ = ∑ a : Fin j, ∑ i ∈ Finset.univ.filter (fun i => sel i = a), f (sel i) :=
      (Finset.sum_fiberwise Finset.univ sel (fun i => f (sel i))).symm
    _ ≤ _ := by
      simp only [hfiber, Finset.mul_sum]
      exact Finset.sum_le_sum fun a _ =>
        mul_le_mul_of_nonneg_right (by exact_mod_cast hm a) (sq_nonneg (x a - y a))
  simp only [rowDistance, edist_dist]
  rw [← ENNReal.ofReal_mul (Real.sqrt_nonneg (m : ℝ))]
  apply ENNReal.ofReal_le_ofReal
  simp only [EuclideanSpace.dist_eq, PiLp.toLp_apply, Real.dist_eq, sq_abs]
  rw [← Real.sqrt_mul (Nat.cast_nonneg m)]
  exact Real.sqrt_le_sqrt hsum

/-- A chosen collection of columns inherits joint-row convergence, even with repeated reads (P73 §1). -/
theorem wasserstein_selected_rows {j b k n m : ℕ} (sel : Fin k → Fin j)
    (hm : ∀ a, (Finset.univ.filter (fun i => sel i = a)).card ≤ m) (R : Fin n → Fin j → ℝ)
    {Z : (Fin b → ℝ) → Fin j → ℝ} (hZ : Measurable Z) {q : ℝ} (hq : 1 ≤ q) :
    wasserstein q (empiricalLaw (fun i t => R i (sel t)))
        ((stdPi b).map (fun x t => Z x (sel t))) ≤
      ENNReal.ofReal (Real.sqrt m) * wasserstein q (empiricalLaw R) ((stdPi b).map Z) := by
  let S : (Fin j → ℝ) → Fin k → ℝ := fun x t => x (sel t)
  let c : ℝ≥0∞ := ENNReal.ofReal (Real.sqrt m)
  change wasserstein q (empiricalLaw (fun i => S (R i))) ((stdPi b).map (S ∘ Z)) ≤
    c * wasserstein q (empiricalLaw R) ((stdPi b).map Z)
  have hcTop : c ≠ ⊤ := ENNReal.ofReal_ne_top
  have hS : Measurable S := by
    apply Measurable.of_eval
    intro t
    exact measurable_pi_apply (sel t)
  have hR : (empiricalLaw R).map S = empiricalLaw (fun i => S (R i)) := by
    by_cases hn : n = 0
    · have hS₀ : S 0 = 0 := rfl
      simp only [empiricalLaw, if_pos hn, Measure.map_dirac' hS, hS₀]
    · simp only [empiricalLaw, if_neg hn, Measure.map_smul ((n : ℝ≥0∞)⁻¹) hS.aemeasurable,
        Measure.map_finset_sum' (m := fun i => Measure.dirac (R i)) hS.aemeasurable,
        Measure.map_dirac' hS]
  have hq₀ : 0 < q := zero_lt_one.trans_le hq
  have hroot : (c ^ q) ^ (1 / q) = c := by
    rw [← ENNReal.rpow_mul, one_div, mul_inv_cancel₀ hq₀.ne', ENNReal.rpow_one]
  have hcost (l : ℕ) :
      Measurable (fun z : (Fin l → ℝ) × (Fin l → ℝ) => rowDistance z.1 z.2 ^ q) :=
    (ENNReal.continuous_rpow_const (y := q)).measurable.comp (measurable_rowDistance (j := l))
  have hbound (π : Measure ((Fin j → ℝ) × (Fin j → ℝ)))
      (hfst : π.fst = empiricalLaw R) (hsnd : π.snd = (stdPi b).map Z) :
      wasserstein q (empiricalLaw (fun i => S (R i))) ((stdPi b).map (S ∘ Z)) ≤
        c * (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q) := by
    let T : ((Fin j → ℝ) × (Fin j → ℝ)) → (Fin k → ℝ) × (Fin k → ℝ) :=
      fun z => (S z.1, S z.2)
    have hT : Measurable T := (hS.comp measurable_fst).prodMk (hS.comp measurable_snd)
    have hfst' : (π.map T).fst = empiricalLaw (fun i => S (R i)) := calc
      _ = π.map (S ∘ Prod.fst) :=
        Measure.fst_map_prodMk (hS.comp measurable_fst) (hS.comp measurable_snd)
      _ = _ := by rw [← Measure.map_map hS measurable_fst, ← Measure.fst, hfst, hR]
    have hsnd' : (π.map T).snd = (stdPi b).map (S ∘ Z) := calc
      _ = π.map (S ∘ Prod.snd) :=
        Measure.snd_map_prodMk (hS.comp measurable_fst) (hS.comp measurable_snd)
      _ = _ := by rw [← Measure.map_map hS measurable_snd, ← Measure.snd, hsnd, Measure.map_map hS hZ]
    have hInv : 0 ≤ 1 / q := one_div_nonneg.mpr hq₀.le
    calc
      _ ≤ (∫⁻ z, rowDistance z.1 z.2 ^ q ∂(π.map T)) ^ (1 / q) :=
        iInf_le_of_le (π.map T) (iInf_le_of_le hfst' (iInf_le _ hsnd'))
      _ = (∫⁻ z, rowDistance (S z.1) (S z.2) ^ q ∂π) ^ (1 / q) := by
        rw [lintegral_map (hcost k) hT]
      _ ≤ (∫⁻ z, c ^ q * rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q) := by
        refine ENNReal.rpow_le_rpow (lintegral_mono fun z => ?_) hInv
        rw [← ENNReal.mul_rpow_of_nonneg _ _ hq₀.le]
        exact ENNReal.rpow_le_rpow (rowDistance_select_le sel hm z.1 z.2) hq₀.le
      _ = _ := by
        rw [lintegral_const_mul _ (hcost j), ENNReal.mul_rpow_of_nonneg _ _ hInv, hroot]
  by_cases hc : c = 0
  · let μ := empiricalLaw R
    let ν := (stdPi b).map Z
    have h := hbound (μ.prod ν) (Measure.fst_prod (μ := μ) (ν := ν))
      (Measure.snd_prod (μ := μ) (ν := ν))
    simpa only [hc, zero_mul] using h
  · unfold wasserstein
    simp only [ENNReal.mul_iInf_of_ne hc hcTop]
    exact le_iInf fun π => le_iInf fun hfst => le_iInf fun hsnd => hbound π hfst hsnd

/-- Lyapunov's inequality on each probability coupling orders the transport costs (P73 §2.4). -/
theorem wasserstein_mono_order {j : ℕ} (μ ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure μ]
    {q r : ℝ} (hq : 1 ≤ q) (hqr : q ≤ r) : wasserstein q μ ν ≤ wasserstein r μ ν := by
  unfold wasserstein
  refine iInf_mono fun π => iInf_mono fun hfst => iInf_mono fun _ => ?_
  letI : IsProbabilityMeasure π := ⟨by rw [← Measure.fst_univ, hfst, measure_univ]⟩
  let e : (Fin j → ℝ) → EuclideanSpace ℝ (Fin j) := WithLp.toLp 2
  let f : ((Fin j → ℝ) × (Fin j → ℝ)) → ℝ := fun z => dist (e z.1) (e z.2)
  have he : Continuous e := PiLp.continuous_toLp 2 _
  have hf : Measurable f := ((he.comp continuous_fst).dist (he.comp continuous_snd)).measurable
  have hnorm (z : (Fin j → ℝ) × (Fin j → ℝ)) : ‖f z‖ₑ = rowDistance z.1 z.2 := by
    change ‖dist (e z.1) (e z.2)‖ₑ = edist (e z.1) (e z.2)
    rw [Real.enorm_eq_ofReal dist_nonneg, edist_dist]
  have hLp (p : ℝ) (hp : 0 < p) : eLpNorm f (ENNReal.ofReal p) π =
      (∫⁻ z, rowDistance z.1 z.2 ^ p ∂π) ^ (1 / p) := by
    rw [eLpNorm_eq_lintegral_rpow_enorm_toReal
      (ENNReal.ofReal_pos.mpr hp).ne' ENNReal.ofReal_ne_top hf.aestronglyMeasurable,
      ENNReal.toReal_ofReal hp.le]
    simp only [hnorm]
  have hq₀ : 0 < q := zero_lt_one.trans_le hq
  rw [← hLp q hq₀, ← hLp r (hq₀.trans_le hqr)]
  exact eLpNorm_le_eLpNorm_of_exponent_le (ENNReal.ofReal_le_ofReal hqr)

/-- Match the common weights first, then couple the two residual probability vectors (P73 (6)). -/
theorem finite_matching {t : ℕ} (a b : Fin t → ℝ≥0∞) (ha : ∑ i, a i = 1) (hb : ∑ i, b i = 1) :
    ∃ h : Fin t → Fin t → ℝ≥0∞, (∀ i, ∑ j, h i j = a i) ∧ (∀ j, ∑ i, h i j = b j) ∧
      (∑ i, ∑ j, if i = j then 0 else h i j) = ∑ i, (a i - b i) := by
  let d : Fin t → ℝ≥0∞ := fun i => min (a i) (b i)
  let u : Fin t → ℝ≥0∞ := fun i => a i - d i
  let v : Fin t → ℝ≥0∞ := fun i => b i - d i
  let s : ℝ≥0∞ := ∑ i, u i
  have hu (i : Fin t) : u i + d i = a i := tsub_add_cancel_of_le (min_le_left _ _)
  have hv (i : Fin t) : v i + d i = b i := tsub_add_cancel_of_le (min_le_right _ _)
  have hsumU : s + ∑ i, d i = 1 := by
    simp only [s, ← Finset.sum_add_distrib, hu, ha]
  have hsumV : (∑ i, v i) + ∑ i, d i = 1 := by
    simp only [← Finset.sum_add_distrib, hv, hb]
  have hd : (∑ i, d i) ≤ 1 := calc
    _ ≤ ∑ i, a i := Finset.sum_le_sum fun i _ => min_le_left (a i) (b i)
    _ = 1 := ha
  have hvs : (∑ i, v i) = s :=
    (ENNReal.add_left_inj (ne_top_of_le_ne_top ENNReal.one_ne_top hd)).mp
      (hsumV.trans hsumU.symm)
  have hsTop : s ≠ ⊤ := by
    apply ne_top_of_le_ne_top ENNReal.one_ne_top
    calc
      s ≤ s + ∑ i, d i := le_self_add
      _ = 1 := hsumU
  have hscale (x : ℝ≥0∞) (hx : x ≤ s) : s⁻¹ * s * x = x := by
    by_cases hs : s = 0
    · have hx₀ : x = 0 := le_antisymm (hs ▸ hx) bot_le
      rw [hx₀, mul_zero]
    · rw [ENNReal.inv_mul_cancel hs hsTop, one_mul]
  let c : Fin t → Fin t → ℝ≥0∞ := fun i j => s⁻¹ * (u i * v j)
  have hrow (i : Fin t) : (∑ j, c i j) = u i := calc
    _ = (s⁻¹ * u i) * ∑ j, v j := by simp only [c, ← mul_assoc, Finset.mul_sum]
    _ = s⁻¹ * s * u i := by
      rw [hvs]
      ac_rfl
    _ = _ := hscale _ (Finset.single_le_sum (f := u) (fun _ _ => bot_le) (Finset.mem_univ i))
  have hcol (j : Fin t) : (∑ i, c i j) = v j := calc
    _ = s⁻¹ * ((∑ i, u i) * v j) := by simp only [c, Finset.sum_mul, Finset.mul_sum]
    _ = s⁻¹ * s * v j := (mul_assoc _ _ _).symm
    _ = _ := hscale _ (calc
      v j ≤ ∑ i, v i := Finset.single_le_sum (f := v) (fun _ _ => bot_le) (Finset.mem_univ j)
      _ = s := hvs)
  have hdiag (i : Fin t) : c i i = 0 := by
    rcases le_total (a i) (b i) with hab | hba
    · simp only [c, u, d, min_eq_left hab, tsub_self, zero_mul, mul_zero]
    · simp only [c, v, d, min_eq_right hba, tsub_self, mul_zero]
  let w : Fin t → Fin t → ℝ≥0∞ := fun i j => (if i = j then d i else 0) + c i j
  refine ⟨w, ?_, ?_, ?_⟩
  · intro i
    simpa only [w, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true, hrow] using
      (add_comm (d i) (u i)).trans (hu i)
  · intro j
    simpa only [w, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true, hcol] using
      (add_comm (d j) (v j)).trans (hv j)
  · have hoff (i j : Fin t) : (if i = j then 0 else w i j) = c i j := by
      by_cases hij : i = j
      · subst j
        rw [if_pos rfl, hdiag]
      · simp only [w, if_neg hij, zero_add]
    simp only [hoff, hrow]
    apply Finset.sum_congr rfl
    intro i _
    rcases le_total (a i) (b i) with hab | hba
    · simp only [u, d, min_eq_left hab, tsub_self, tsub_eq_zero_of_le hab]
    · simp only [u, d, min_eq_right hba]

/-- Normalize a density, using the original law when its mass vanishes. -/
private theorem rounding_component {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsProbabilityMeasure μ] (w : α → ℝ≥0∞) (hw : ∀ x, w x ≤ 1) :
    ∃ κ : Measure α, IsProbabilityMeasure κ ∧
      (∫⁻ x, w x ∂μ) • κ = μ.withDensity w := by
  let a := ∫⁻ x, w x ∂μ
  have hm : μ.withDensity w Set.univ = a := by simp [a, withDensity_apply]
  have ha : a ≤ 1 := (lintegral_mono (g := fun _ => 1) hw).trans_eq (by simp)
  by_cases h : a = 0
  · refine ⟨μ, inferInstance, ?_⟩
    change a • μ = _
    rw [h, zero_smul]
    exact (Measure.measure_univ_eq_zero.mp (hm.trans h)).symm
  · have ht : a ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top ha
    refine ⟨a⁻¹ • μ.withDensity w, ⟨?_⟩, ?_⟩
    · rw [Measure.smul_apply, hm, smul_eq_mul, ENNReal.inv_mul_cancel h ht]
    · change a • (a⁻¹ • μ.withDensity w) = _
      rw [smul_smul, mul_comm a, ENNReal.inv_mul_cancel h ht, one_smul]

/-- Summing weighted component integrals recovers integration against the original density. -/
private theorem lintegral_rounding_components {α : Type*} [MeasurableSpace α] {t : ℕ}
    {μ : Measure α} {w : Fin t → α → ℝ≥0∞} {κ : Fin t → Measure α}
    (hw : ∀ a, Measurable (w a))
    (hκ : ∀ a, (∫⁻ x, w a x ∂μ) • κ a = μ.withDensity (w a))
    (F : Fin t → α → ℝ≥0∞) (hF : ∀ a, Measurable (F a)) :
    (∑ a, (∫⁻ x, w a x ∂μ) * ∫⁻ x, F a x ∂κ a) =
      ∫⁻ x, ∑ a, w a x * F a x ∂μ := by
  refine Eq.trans ?_ (lintegral_finsetSum Finset.univ (f := fun a x => w a x * F a x)
    (fun a _ => (hw a).mul (hF a))).symm
  refine Finset.sum_congr rfl fun a _ => ?_
  calc
    _ = ∫⁻ x, F a x ∂((∫⁻ x, w a x ∂μ) • κ a) := by
      simp only [lintegral_smul_measure, smul_eq_mul]
    _ = ∫⁻ x, F a x ∂μ.withDensity (w a) := by rw [hκ a]
    _ = _ := lintegral_withDensity_eq_lintegral_mul μ (hw a) (hF a)

/-- A positive real power is undone by its reciprocal, including at infinite cost. -/
private theorem transport_root_power (v : ℝ≥0∞) {q : ℝ} (hq : 0 < q) :
    (v ^ q) ^ (1 / q) = v := by
  rw [← ENNReal.rpow_mul, show q * (1 / q) = 1 by field_simp [hq.ne'], ENNReal.rpow_one]

/-- P73 (6): rounding both laws to a common mesh leaves only unmatched mass to transport. -/
theorem wasserstein_le_rounding {j t : ℕ} (q : ℝ) (hq : 1 ≤ q)
    (μ ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (grid : Fin t → Fin j → ℝ) (w : Fin t → (Fin j → ℝ) → ℝ≥0∞)
    (hw : ∀ a, Measurable (w a)) (hs : ∀ x, ∑ a, w a x = 1)
    (D : ℝ≥0∞) (hD : ∀ a b, rowDistance (grid a) (grid b) ≤ D) :
    wasserstein q μ ν ≤
      (∫⁻ x, ∑ a, w a x * rowDistance x (grid a) ^ q ∂μ) ^ (1 / q) +
      D * (∑ a, ((∫⁻ x, w a x ∂μ) - (∫⁻ x, w a x ∂ν))) ^ (1 / q) +
      (∫⁻ x, ∑ a, w a x * rowDistance x (grid a) ^ q ∂ν) ^ (1 / q) := by
  classical
  let E := Fin j → ℝ
  let S := (Fin t × Fin t) × (E × E)
  let a : Fin t → ℝ≥0∞ := fun i => ∫⁻ x, w i x ∂μ
  let b : Fin t → ℝ≥0∞ := fun i => ∫⁻ x, w i x ∂ν
  have hsum (κ : Measure E) [IsProbabilityMeasure κ] :
      (∑ i, ∫⁻ x, w i x ∂κ) = 1 := by
    rw [← lintegral_finsetSum Finset.univ (fun i _ => hw i)]
    simp only [hs, lintegral_const, measure_univ, mul_one]
  have hwi (i : Fin t) (x : E) : w i x ≤ 1 := by
    rw [← hs x]
    exact Finset.single_le_sum (f := fun i => w i x) (fun _ _ => zero_le) (Finset.mem_univ i)
  obtain ⟨h, hrow, hcol, hoff⟩ := finite_matching a b (hsum μ) (hsum ν)
  choose A hAp hA using fun i => rounding_component μ (w i) (hwi i)
  choose B hBp hB using fun i => rounding_component ν (w i) (hwi i)
  letI : ∀ i, IsProbabilityMeasure (A i) := hAp
  letI : ∀ i, IsProbabilityMeasure (B i) := hBp
  let lift (i k : Fin t) (z : E × E) : S := ((i, k), z)
  have hlift (i k : Fin t) : Measurable (lift i k) := measurable_const.prodMk measurable_id
  let ρ : Measure S := ∑ i, ∑ k, h i k • ((A i).prod (B k)).map (lift i k)
  have hρ (F : S → ℝ≥0∞) (hF : Measurable F) :
      (∫⁻ z, F z ∂ρ) = ∑ i, ∑ k, h i k * ∫⁻ z, F (lift i k z) ∂(A i).prod (B k) := by
    simp only [ρ, lintegral_finsetSum_measure, lintegral_smul_measure, smul_eq_mul]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
    rw [lintegral_map hF (hlift i k)]
  have hleft (F : Fin t → E → ℝ≥0∞) (hF : ∀ i, Measurable (F i))
      (hFm : Measurable (fun z : S => F z.1.1 z.2.1)) :
      (∫⁻ z, F z.1.1 z.2.1 ∂ρ) = ∫⁻ x, ∑ i, w i x * F i x ∂μ := by
    rw [hρ _ hFm, ← lintegral_rounding_components hw hA F hF]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hp (k : Fin t) :
        (∫⁻ z, F i z.1 ∂(A i).prod (B k)) = ∫⁻ x, F i x ∂A i := by
      rw [← lintegral_map (hF i) measurable_fst]
      change (∫⁻ x, F i x ∂((A i).prod (B k)).fst) = _
      rw [Measure.fst_prod]
    simp only [lift, hp, ← Finset.sum_mul, hrow]
    rfl
  have hright (F : Fin t → E → ℝ≥0∞) (hF : ∀ i, Measurable (F i))
      (hFm : Measurable (fun z : S => F z.1.2 z.2.2)) :
      (∫⁻ z, F z.1.2 z.2.2 ∂ρ) = ∫⁻ x, ∑ k, w k x * F k x ∂ν := by
    rw [hρ _ hFm, Finset.sum_comm, ← lintegral_rounding_components hw hB F hF]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hp (i : Fin t) :
        (∫⁻ z, F k z.2 ∂(A i).prod (B k)) = ∫⁻ x, F k x ∂B k := by
      rw [← lintegral_map (hF k) measurable_snd]
      change (∫⁻ x, F k x ∂((A i).prod (B k)).snd) = _
      rw [Measure.snd_prod]
    simp only [lift, hp, ← Finset.sum_mul, hcol]
    rfl
  let π : Measure (E × E) := ρ.map Prod.snd
  have hπ₁ : π.fst = μ := by
    ext1 s hms
    rw [Measure.fst_apply hms, Measure.map_apply measurable_snd (measurable_fst hms)]
    rw [← lintegral_indicator_one (measurable_snd (measurable_fst hms)), ← lintegral_indicator_one hms]
    have hf : Measurable (s.indicator (fun _ : E => (1 : ℝ≥0∞))) :=
      measurable_const.indicator hms
    simpa [Set.indicator_apply, ← Finset.sum_mul, hs] using
      hleft (fun _ => s.indicator (fun _ => 1)) (fun _ => hf)
        (hf.comp (measurable_fst.comp measurable_snd))
  have hπ₂ : π.snd = ν := by
    ext1 s hms
    rw [Measure.snd_apply hms, Measure.map_apply measurable_snd (measurable_snd hms)]
    rw [← lintegral_indicator_one (measurable_snd (measurable_snd hms)), ← lintegral_indicator_one hms]
    have hf : Measurable (s.indicator (fun _ : E => (1 : ℝ≥0∞))) :=
      measurable_const.indicator hms
    simpa [Set.indicator_apply, ← Finset.sum_mul, hs] using
      hright (fun _ => s.indicator (fun _ => 1)) (fun _ => hf)
        (hf.comp (measurable_snd.comp measurable_snd))
  let U (z : S) := rowDistance z.2.1 (grid z.1.1)
  let V (z : S) := rowDistance (grid z.1.1) (grid z.1.2)
  let W (z : S) := rowDistance z.2.2 (grid z.1.2)
  have hg : Measurable grid := measurable_of_finite _
  have hg₁ : Measurable (fun z : S => grid z.1.1) := hg.comp (measurable_fst.comp measurable_fst)
  have hg₂ : Measurable (fun z : S => grid z.1.2) := hg.comp (measurable_snd.comp measurable_fst)
  have hx : Measurable (fun z : S => z.2.1) := measurable_fst.comp measurable_snd
  have hy : Measurable (fun z : S => z.2.2) := measurable_snd.comp measurable_snd
  have hU : Measurable U :=
    Measurable.comp (g := fun p : E × E => rowDistance p.1 p.2) (f := fun z : S => (z.2.1, grid z.1.1))
      measurable_rowDistance (hx.prodMk hg₁)
  have hV : Measurable V :=
    Measurable.comp (g := fun p : E × E => rowDistance p.1 p.2) (f := fun z : S => (grid z.1.1, grid z.1.2))
      measurable_rowDistance (hg₁.prodMk hg₂)
  have hW : Measurable W :=
    Measurable.comp (g := fun p : E × E => rowDistance p.1 p.2) (f := fun z : S => (z.2.2, grid z.1.2))
      measurable_rowDistance (hy.prodMk hg₂)
  have hq₀ : 0 < q := zero_lt_one.trans_le hq
  have hFm (i : Fin t) : Measurable (fun x => rowDistance x (grid i) ^ q) :=
    (measurable_rowDistance.comp (measurable_id.prodMk measurable_const)).pow_const q
  have hUcost : (∫⁻ z, U z ^ q ∂ρ) = ∫⁻ x, ∑ i, w i x * rowDistance x (grid i) ^ q ∂μ :=
    hleft (fun i x => rowDistance x (grid i) ^ q) hFm (hU.pow_const q)
  have hWcost : (∫⁻ z, W z ^ q ∂ρ) = ∫⁻ x, ∑ k, w k x * rowDistance x (grid k) ^ q ∂ν :=
    hright (fun k x => rowDistance x (grid k) ^ q) hFm (hW.pow_const q)
  have hVcost : (∫⁻ z, V z ^ q ∂ρ) ≤ (∑ i, (a i - b i)) * D ^ q := by
    rw [hρ _ (hV.pow_const q), ← hoff]
    simp only [V, lift, lintegral_const, measure_univ, mul_one, Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => ?_
    by_cases hik : i = k
    · subst k
      simp [rowDistance, ENNReal.zero_rpow_of_pos hq₀]
    · rw [if_neg hik]
      exact mul_le_mul_right (ENNReal.rpow_le_rpow (hD i k) hq₀.le) _
  have htriangle (x y z : E) : rowDistance x z ≤ rowDistance x y + rowDistance y z :=
    edist_triangle _ _ _
  have hsymm (x y : E) : rowDistance x y = rowDistance y x := edist_comm _ _
  have hdist (z : S) : rowDistance z.2.1 z.2.2 ≤ U z + V z + W z := calc
    _ ≤ rowDistance z.2.1 (grid z.1.2) + rowDistance (grid z.1.2) z.2.2 := htriangle _ _ _
    _ = rowDistance z.2.1 (grid z.1.2) + W z :=
      congrArg (rowDistance z.2.1 (grid z.1.2) + ·) (hsymm _ _)
    _ ≤ _ := add_le_add_left (htriangle z.2.1 (grid z.1.1) (grid z.1.2)) _
  let cost (F : S → ℝ≥0∞) := (∫⁻ z, F z ^ q ∂ρ) ^ (1 / q)
  have hadd (F G : S → ℝ≥0∞) (hF : Measurable F) (hG : Measurable G) :
      cost (F + G) ≤ cost F + cost G :=
    ENNReal.lintegral_Lp_add_le hF.aemeasurable hG.aemeasurable hq
  have hcost : (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q) ≤ cost (U + V + W) := by
    rw [lintegral_map (measurable_rowDistance.pow_const q) measurable_snd]
    exact ENNReal.rpow_le_rpow (lintegral_mono fun z => ENNReal.rpow_le_rpow (hdist z) hq₀.le)
      (by positivity)
  calc
    wasserstein q μ ν ≤ (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q) :=
      iInf_le_of_le π (iInf_le_of_le hπ₁ (iInf_le _ hπ₂))
    _ ≤ cost U + cost V + cost W :=
      hcost.trans ((hadd (U + V) W (hU.add hV) hW).trans (add_le_add_left (hadd U V hU hV) _))
    _ ≤ _ := by
      dsimp only [cost]
      rw [hUcost, hWcost]
      refine add_le_add_left (add_le_add_right ?_ _) _
      calc
        _ ≤ ((∑ i, (a i - b i)) * D ^ q) ^ (1 / q) :=
          ENNReal.rpow_le_rpow hVcost (by positivity)
        _ = _ := by
          rw [ENNReal.mul_rpow_of_nonneg _ _ (by positivity : 0 ≤ 1 / q),
            transport_root_power D hq₀, mul_comm]

/-- An affine smooth step has bounded derivatives because its tails are constant. -/
private theorem polySmooth_mesh_step {j : ℕ} (i : Fin j) (z : ℝ) {h : ℝ} (hh : 0 < h) :
    Univ.PolySmooth (fun x : Fin j → ℝ => Real.smoothTransition ((x i - z) / h)) := by
  let F (x : ℝ) := Real.smoothTransition ((x - z) / h)
  have hF : ContDiff ℝ (⊤ : ℕ∞) F :=
    Real.smoothTransition.contDiff.comp ((contDiff_id.sub contDiff_const).div_const h)
  apply Univ.polySmooth_comp_coord hF _ i
  intro r
  obtain ⟨C, hC⟩ := isCompact_Icc.exists_bound_of_continuousOn
    (hF.continuous_iteratedDeriv r (by simp)).continuousOn (s := Set.Icc z (z + h))
  refine ⟨max 1 C, fun x => ?_⟩
  by_cases hleft : x < z
  · have heq : F =ᶠ[𝓝 x] (fun _ => 0) := by
      filter_upwards [Iio_mem_nhds hleft] with y hy
      have hy' : y < z := hy
      exact Real.smoothTransition.zero_of_nonpos
        (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hy'.le) hh.le)
    rw [heq.iteratedDeriv_eq r]
    cases r <;> simpa using (zero_le_one.trans (le_max_left (1 : ℝ) C))
  · by_cases hright : z + h < x
    · have heq : F =ᶠ[𝓝 x] (fun _ => 1) := by
        filter_upwards [Ioi_mem_nhds hright] with y hy
        have hy' : z + h < y := hy
        exact Real.smoothTransition.one_of_one_le ((le_div_iff₀ hh).2 (by linarith))
      rw [heq.iteratedDeriv_eq r]
      cases r with
      | zero => simpa [iteratedDeriv_const] using (le_max_left (1 : ℝ) C)
      | succ r => simpa [iteratedDeriv_const] using (zero_le_one.trans (le_max_left (1 : ℝ) C))
    · calc
        |iteratedDeriv r F x| = ‖iteratedDeriv r F x‖ := (Real.norm_eq_abs _).symm
        _ ≤ C := hC x ⟨le_of_not_gt hleft, le_of_not_gt hright⟩
        _ ≤ max 1 C := le_max_right _ _

/-- Finite products preserve smoothness with polynomially bounded derivatives. -/
private theorem polySmooth_finset_prod {j : ℕ} {ι : Type*} (s : Finset ι)
    {f : ι → (Fin j → ℝ) → ℝ} (hf : ∀ i, Univ.PolySmooth (f i)) :
    Univ.PolySmooth (fun x => ∏ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa only [Finset.prod_empty] using (Univ.polySmooth_const (k := j) 1)
  | insert i s hi ih => simpa only [Finset.prod_insert hi] using (hf i).mul ih

/-- A coordinatewise distance bound gives a Euclidean bound on row distance. -/
theorem rowDistance_le_of_coord {j : ℕ} {x y : Fin j → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (h : ∀ i, |x i - y i| ≤ L) :
    rowDistance x y ≤ ENNReal.ofReal (Real.sqrt j * L) := by
  rw [rowDistance, edist_dist, EuclideanSpace.dist_eq]
  apply ENNReal.ofReal_le_ofReal
  change Real.sqrt (∑ i, dist (x i) (y i) ^ 2) ≤ _
  have hsum : (∑ i, dist (x i) (y i) ^ 2) ≤ (j : ℝ) * L ^ 2 := by
    calc
      _ ≤ ∑ _ : Fin j, L ^ 2 := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [Real.dist_eq]
        exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
      _ = _ := by simp [nsmul_eq_mul]
  apply (Real.sqrt_le_left (mul_nonneg (Real.sqrt_nonneg _) hL)).2
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg j)]
  exact hsum

/-- A point mass couples only as a product, so W_q from a random row's law to δ_y is the q-th root of
    the q-th distance moment. -/
theorem wasserstein_map_dirac {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {j : ℕ} {Y : S → Fin j → ℝ} (hY : AEMeasurable Y μ) (y : Fin j → ℝ) (q : ℝ) :
    wasserstein q (μ.map Y) (Measure.dirac y) = (∫⁻ ω, rowDistance (Y ω) y ^ q ∂μ) ^ (1 / q) := by
  let ν := μ.map Y
  have : IsProbabilityMeasure ν := (Measure.isProbabilityMeasure_map_iff hY).2 ‹_›
  have hm : Measurable fun x => rowDistance x y ^ q :=
    (measurable_rowDistance.comp (measurable_id.prodMk measurable_const)).pow_const q
  have hcost (π : Measure ((Fin j → ℝ) × (Fin j → ℝ))) (hfst : π.fst = ν)
      (hsnd : π.snd = Measure.dirac y) :
      ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π = ∫⁻ x, rowDistance x y ^ q ∂ν := by
    have hy : ∀ᵐ w ∂π.snd, w = y := by
      rw [hsnd, ae_dirac_eq]
      exact Filter.eventually_pure.2 rfl
    rw [lintegral_congr_ae ((ae_of_ae_map measurable_snd.aemeasurable hy).mono fun z hz => by rw [hz]),
      ← hfst, Measure.fst, lintegral_map hm measurable_fst]
  have hfst : (ν.prod (Measure.dirac y)).fst = ν := Measure.fst_prod
  have hsnd : (ν.prod (Measure.dirac y)).snd = Measure.dirac y := Measure.snd_prod
  rw [← lintegral_map' hm.aemeasurable hY]
  unfold wasserstein
  refine le_antisymm ?_ (le_iInf fun π => le_iInf fun h₁ => le_iInf fun h₂ => by rw [hcost π h₁ h₂])
  rw [← hcost _ hfst hsnd]
  exact iInf_le_of_le (ν.prod (Measure.dirac y)) (iInf_le_of_le hfst (iInf_le_of_le hsnd le_rfl))

/-- W_q from a random row's law to δ_y is at most √j times the Lᵠ norm of its sup-norm error. -/
theorem wasserstein_dirac_le {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {j : ℕ} {Y : S → Fin j → ℝ} (hY : AEMeasurable Y μ) (y : Fin j → ℝ) {q : ℝ} (hq : 0 < q) :
    wasserstein q (μ.map Y) (Measure.dirac y) ≤
      ENNReal.ofReal (Real.sqrt j) * eLpNorm (fun ω => ‖Y ω - y‖) (ENNReal.ofReal q) μ := by
  let c := ENNReal.ofReal (Real.sqrt j)
  have hpt (ω : S) : rowDistance (Y ω) y ^ q ≤ c ^ q * ‖‖Y ω - y‖‖ₑ ^ q := by
    rw [← ENNReal.mul_rpow_of_nonneg _ _ hq.le, enorm_norm, ← ofReal_norm,
      ← ENNReal.ofReal_mul (Real.sqrt_nonneg _)]
    exact ENNReal.rpow_le_rpow (rowDistance_le_of_coord (norm_nonneg _) fun i => by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (Y ω - y) i) hq.le
  rw [wasserstein_map_dirac hY, eLpNorm_eq_lintegral_rpow_enorm_toReal
    (ENNReal.ofReal_pos.2 hq).ne' ENNReal.ofReal_ne_top (hY.sub_const y).norm.aestronglyMeasurable,
    ENNReal.toReal_ofReal hq.le]
  calc
    _ ≤ (∫⁻ ω, c ^ q * ‖‖Y ω - y‖‖ₑ ^ q ∂μ) ^ (1 / q) :=
      ENNReal.rpow_le_rpow (lintegral_mono hpt) (by positivity)
    _ = c * (∫⁻ ω, ‖‖Y ω - y‖‖ₑ ^ q ∂μ) ^ (1 / q) := by
      rw [lintegral_const_mul' _ _ (ENNReal.rpow_ne_top_of_nonneg hq.le ENNReal.ofReal_ne_top),
        ENNReal.mul_rpow_of_nonneg _ _ (by positivity), ← ENNReal.rpow_mul, mul_one_div_cancel hq.ne',
        ENNReal.rpow_one]

/-- Smooth mesh weights round the clipped cube with arbitrary resolution, as in P73 (6). -/
theorem smooth_box_rounding (j : ℕ) {R η : ℝ} (hR : 0 < R) (hη : 0 < η) :
    ∃ (t : ℕ) (g : Fin t → Fin j → ℝ) (w : Fin t → (Fin j → ℝ) → ℝ),
      (∀ a, ‖g a‖ ≤ R) ∧ (∀ a, Univ.PolySmooth (w a)) ∧
      (∀ a x, 0 ≤ w a x) ∧ (∀ x, ∑ a, w a x = 1) ∧
      ∀ a x, 0 < w a x → rowDistance x (g a) ≤
        ENNReal.ofReal (η + Real.sqrt j * max (‖x‖ - R) 0) := by
  classical
  obtain ⟨N, hN⟩ := exists_nat_gt (max 0 (2 * R * Real.sqrt j / η))
  have hNpos : 0 < (N : ℝ) := (le_max_left _ _).trans_lt hN
  let h : ℝ := 2 * R / N
  have hh : 0 < h := div_pos (mul_pos two_pos hR) hNpos
  have hmesh : Real.sqrt j * h ≤ η := by
    rw [show h = 2 * R / N by rfl, ← mul_div_assoc]
    apply (div_le_iff₀ hNpos).2
    have hlt := (div_lt_iff₀ hη).1 ((le_max_right _ _).trans_lt hN)
    simpa only [mul_comm, mul_left_comm, mul_assoc] using hlt.le
  let z (k : ℕ) : ℝ := -R + (k : ℝ) * h
  have hz0 : z 0 = -R := by simp [z]
  have hzN : z N = R := by
    dsimp [z, h]
    field_simp [hNpos.ne'] <;> ring
  have hzstep (k : ℕ) : z (k + 1) = z k + h := by
    simp only [z, Nat.cast_add, Nat.cast_one]
    ring
  have hzm : Monotone z := by
    intro k l hkl
    exact add_le_add_right (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hkl) hh.le) _
  let C (k : ℕ) (x : ℝ) : ℝ :=
    if k = 0 then 1 else if k ≤ N then Real.smoothTransition ((x - z (k - 1)) / h) else 0
  have hC0 (x : ℝ) : C 0 x = 1 := by simp [C]
  have hCN (x : ℝ) : C (N + 1) x = 0 := by simp [C]
  have hCstep (k : ℕ) (hk : k < N) (x : ℝ) :
      C (k + 1) x = Real.smoothTransition ((x - z k) / h) := by
    simp [C, Nat.succ_le_of_lt hk]
  have hCb (k : ℕ) (x : ℝ) : C k x ∈ Set.Icc (0 : ℝ) 1 := by
    by_cases hk : k = 0
    · simp [C, hk]
    · by_cases hk' : k ≤ N
      · simp only [C, if_neg hk, if_pos hk']
        exact And.intro (Real.smoothTransition.nonneg ((x - z (k - 1)) / h))
          (Real.smoothTransition.le_one ((x - z (k - 1)) / h))
      · simp [C, hk, hk']
  let u (i : Fin (N + 1)) (x : ℝ) : ℝ := C i.val x - C (i.val + 1) x
  have hu (i : Fin (N + 1)) (x : ℝ) : 0 ≤ u i x := by
    apply sub_nonneg.mpr
    by_cases hi : i.val = 0
    · rw [hi, hC0]
      exact (hCb _ _).2
    · by_cases hj : i.val = N
      · rw [hj, hCN]
        exact (hCb _ _).1
      · have hi' : i.val - 1 < N := by
          have := i.isLt
          omega
        have hj' : i.val < N := by
          have := i.isLt
          omega
        have heq : i.val - 1 + 1 = i.val := by omega
        have hci := hCstep (i.val - 1) hi' x
        rw [heq] at hci
        rw [hCstep _ hj', hci]
        exact Real.smoothTransition.monotone
          ((div_le_div_iff_of_pos_right hh).2 (sub_le_sub_left (hzm (Nat.sub_le _ _)) _))
  have hsum (x : ℝ) : (∑ i, u i x) = 1 := by
    simp only [u, Finset.sum_sub_distrib]
    have hfirst : (∑ i : Fin (N + 1), C i.val x) = C 0 x + ∑ i : Fin N, C (i.val + 1) x :=
      Fin.sum_univ_succ _
    have hlast : (∑ i : Fin (N + 1), C (i.val + 1) x) =
        (∑ i : Fin N, C (i.val + 1) x) + C (N + 1) x :=
      Fin.sum_univ_castSucc _
    rw [hfirst, hlast, hC0, hCN]
    ring
  have hCs (k : ℕ) (i : Fin j) : Univ.PolySmooth (fun x : Fin j → ℝ => C k (x i)) := by
    by_cases hk : k = 0
    · simp only [C, if_pos hk]
      exact Univ.polySmooth_const 1
    · by_cases hk' : k ≤ N
      · simp only [C, if_neg hk, if_pos hk']
        exact polySmooth_mesh_step i _ hh
      · simp only [C, if_neg hk, if_neg hk']
        exact Univ.polySmooth_const 0
  let t := Fintype.card (Fin j → Fin (N + 1))
  let e : Fin t ≃ (Fin j → Fin (N + 1)) := (Fintype.equivFin _).symm
  let g (a : Fin t) (i : Fin j) := z (e a i).val
  let w (a : Fin t) (x : Fin j → ℝ) := ∏ i, u (e a i) (x i)
  refine ⟨t, g, w, ?_, ?_, ?_, ?_, ?_⟩
  · intro a
    refine (pi_norm_le_iff_of_nonneg hR.le).2 fun i => ?_
    rw [Real.norm_eq_abs, abs_le]
    exact ⟨by rw [← hz0]; exact hzm (Nat.zero_le _),
      by rw [← hzN]; exact hzm (Nat.le_of_lt_succ (e a i).isLt)⟩
  · intro a
    exact polySmooth_finset_prod Finset.univ fun i =>
      (hCs (e a i).val i).sub (hCs ((e a i).val + 1) i)
  · exact fun a x => Finset.prod_nonneg fun i _ => hu (e a i) (x i)
  · intro x
    change (∑ a, ∏ i, u (e a i) (x i)) = 1
    rw [e.sum_comp (fun a => ∏ i, u (a i) (x i)), ← Fintype.prod_sum (fun i a => u a (x i))]
    simp only [hsum, Finset.prod_const_one]
  · intro a x hpos
    let T := max (‖x‖ - R) 0
    have hT : 0 ≤ T := le_max_right _ _
    refine (rowDistance_le_of_coord (add_nonneg hh.le hT) ?_).trans ?_
    · intro i
      let k := (e a i).val
      have hk : k ≤ N := Nat.le_of_lt_succ (e a i).isLt
      have hp : 0 < u (e a i) (x i) := by
        by_contra! hbad
        exact hpos.ne' (Finset.prod_eq_zero (Finset.mem_univ i)
          (le_antisymm hbad (hu (e a i) (x i))))
      have hdiff : C (k + 1) (x i) < C k (x i) := sub_pos.mp hp
      have hxi : |x i| ≤ ‖x‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm x i
      have htail : ‖x‖ ≤ R + T := by
        dsimp [T]
        linarith [le_max_left (‖x‖ - R) 0]
      change |x i - z k| ≤ h + T
      rw [abs_le]
      constructor
      · by_cases hk0 : k = 0
        · rw [hk0, hz0]
          linarith [(abs_le.mp (hxi.trans htail)).1]
        · have heq : k - 1 + 1 = k := by omega
          have hspos : 0 < Real.smoothTransition ((x i - z (k - 1)) / h) := by
            rw [← hCstep (k - 1) (by omega), heq]
            exact ((hCb _ _).1).trans_lt hdiff
          have hxgt : z (k - 1) < x i := by
            by_contra! hxle
            rw [Real.smoothTransition.zero_of_nonpos
              (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hxle) hh.le)] at hspos
            exact (lt_irrefl 0) hspos
          have hz := hzstep (k - 1)
          rw [heq] at hz
          linarith
      · by_cases hkN : k = N
        · rw [hkN, hzN]
          linarith [(abs_le.mp (hxi.trans htail)).2]
        · have hslt : Real.smoothTransition ((x i - z k) / h) < 1 := by
            rw [← hCstep k (by omega)]
            exact hdiff.trans_le (hCb _ _).2
          have hxlt : x i < z k + h := by
            by_contra! hxge
            rw [Real.smoothTransition.one_of_one_le ((le_div_iff₀ hh).2 (by linarith))] at hslt
            exact (lt_irrefl 1) hslt
          linarith
    · exact ENNReal.ofReal_le_ofReal (by rw [mul_add]; exact add_le_add_left hmesh _)

/-- A positive-width empirical law integrates by averaging over the original row indices. -/
private theorem empiricalLaw_integrals {n j : ℕ} (hn : 0 < n) (rows : Fin n → Fin j → ℝ)
    (f : (Fin j → ℝ) → ℝ) :
    Integrable f (empiricalLaw rows) ∧
      (∫ x, f x ∂empiricalLaw rows) = (∑ i, f (rows i)) / n := by
  have hd (i : Fin n) : Integrable f (Measure.dirac (rows i)) :=
    integrable_dirac (enorm_ne_top.lt_top)
  rw [empiricalLaw, if_neg hn.ne']
  refine ⟨(integrable_finsetSum_measure.2 fun i _ => hd i).smul_measure
    (ENNReal.inv_ne_top.mpr (by exact_mod_cast hn.ne')), ?_⟩
  rw [integral_smul_measure, integral_finsetSum_measure (fun i _ => hd i)]
  simp only [integral_dirac, ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul,
    div_eq_mul_inv, mul_comm]

/-- Polynomial growth gives integrability under the population row law. -/
private theorem integrable_smooth_row_law {j b : ℕ} {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {f : (Fin j → ℝ) → ℝ} (hf : Univ.PolySmooth f) :
    Integrable f ((stdPi b).map Z) := by
  obtain ⟨C, k, hC⟩ := hf.growth
  have hmeas := hf.1.continuous
  refine (integrable_map_measure hmeas.aestronglyMeasurable
    hZ.continuous.measurable.aemeasurable).2 ?_
  refine ((hZ.integrable_pow k).const_mul C).mono'
    (hmeas.comp hZ.continuous).aestronglyMeasurable (ae_of_all _ fun ξ => ?_)
  simpa only [Real.norm_eq_abs, Function.comp_apply] using hC (Z ξ)

/-- P73 (6)–(7): a finite list of smooth tests detects every fixed transport deviation. -/
theorem finite_transport_tests {j b : ℕ} {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {q ε : ℝ} (hq : 1 ≤ q) (hε : 0 < ε) :
    ∃ (t : ℕ) (f : Fin t → (Fin j → ℝ) → ℝ) (δ : ℝ), 0 < δ ∧
      (∀ a, Univ.PolySmooth (f a)) ∧ ∀ (n : ℕ), 0 < n → ∀ R : Fin n → Fin j → ℝ,
        ENNReal.ofReal ε ≤ wasserstein q (empiricalLaw R) ((stdPi b).map Z) →
          ∃ a, δ ≤ |(∑ i, f a (R i)) / n - ∫ ξ, f a (Z ξ) ∂stdPi b| := by
  classical
  let E := Fin j → ℝ
  let ν : Measure E := (stdPi b).map Z
  have hZm : Measurable Z := hZ.continuous.measurable
  letI : IsProbabilityMeasure ν :=
    ⟨by rw [Measure.map_apply hZm MeasurableSet.univ, Set.preimage_univ, measure_univ]⟩
  have hqp : 0 < q := zero_lt_one.trans_le hq
  obtain ⟨m, hm⟩ := exists_nat_gt (q + 1)
  let A (x : E) : ℝ := 1 + ∑ i, x i ^ 2
  let H (x : E) : ℝ := A x ^ m
  have hA (x : E) : 1 ≤ A x := le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => sq_nonneg (x i))
  have hHn (x : E) : 0 ≤ H x := pow_nonneg (zero_le_one.trans (hA x)) _
  have hAs : Univ.PolySmooth A := (Univ.polySmooth_const 1).add
    (Univ.PolySmooth.sum Finset.univ (f := fun i (x : E) => x i ^ 2) fun i _ => by
      simpa only [pow_two] using (Univ.polySmooth_coord i).mul (Univ.polySmooth_coord i))
  have hHs : Univ.PolySmooth H := by
    simpa only [H, Finset.prod_const, Finset.card_univ, Fintype.card_fin] using
      (polySmooth_finset_prod (Finset.univ : Finset (Fin m)) (f := fun _ => A) (fun _ => hAs))
  have hHν : Integrable H ν := integrable_smooth_row_law hZ hHs
  let M := (∫ x, H x ∂ν) + 1
  have hMp : 0 < M := by
    dsimp [M]
    linarith [integral_nonneg (μ := ν) (f := H) hHn]
  let K := ε / 4
  let η := K / 4
  let c := Real.sqrt j
  let B := (K / 2) ^ q
  let C := (2 * c) ^ q
  have hK : 0 < K := by
    dsimp [K]
    positivity
  have hη : 0 < η := by
    dsimp [η]
    positivity
  have hc : 0 ≤ c := Real.sqrt_nonneg _
  have hB : 0 < B := Real.rpow_pos_of_pos (by positivity) _
  have hC : 0 ≤ C := Real.rpow_nonneg (by positivity) _
  let R := 1 + C * M / B
  have hR₁ : 1 ≤ R := le_add_of_nonneg_right (div_nonneg (mul_nonneg hC hMp.le) hB.le)
  have hR : 0 < R := zero_lt_one.trans_le hR₁
  have hbudget : (C / R) * M ≤ B := by
    rw [div_mul_eq_mul_div]
    apply (div_le_iff₀ hR).2
    have hBR : B * R = B + C * M := by
      dsimp [R]
      field_simp [hB.ne'] <;> ring
    rw [hBR]
    exact le_add_of_nonneg_left hB.le
  obtain ⟨t, g, w, hg, hws, hwn, hwu, hround⟩ := smooth_box_rounding j hR hη
  let W (a : Fin t) (x : E) := ENNReal.ofReal (w a x)
  have hWm (a : Fin t) : Measurable (W a) := (hws a).1.continuous.measurable.ennreal_ofReal
  have hWsum (x : E) : (∑ a, W a x) = 1 := by
    change (∑ a, ENNReal.ofReal (w a x)) = 1
    rw [← ENNReal.ofReal_sum_of_nonneg (fun a _ => hwn a x), hwu x, ENNReal.ofReal_one]
  let d : ℝ := 2 * c * R
  have hd : 0 ≤ d := by
    dsimp [d]
    positivity
  have hdiam (a k : Fin t) : rowDistance (g a) (g k) ≤ ENNReal.ofReal d := by
    have hcoord (l : Fin t) (i : Fin j) : |g l i| ≤ R :=
      (by simpa only [Real.norm_eq_abs] using norm_le_pi_norm (g l) i : |g l i| ≤ ‖g l‖).trans (hg l)
    refine (rowDistance_le_of_coord (add_nonneg hR.le hR.le) fun i => ?_).trans ?_
    · have h1 := abs_le.mp (hcoord a i)
      have h2 := abs_le.mp (hcoord k i)
      exact abs_le.mpr ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩
    · apply ENNReal.ofReal_le_ofReal
      apply le_of_eq
      dsimp [d, c]
      ring
  have htail (x : E) : (max (‖x‖ - R) 0) ^ q ≤ H x / R := by
    by_cases hx : ‖x‖ ≤ R
    · rw [max_eq_right (sub_nonpos.mpr hx), Real.zero_rpow hqp.ne']
      exact div_nonneg (hHn x) hR.le
    · have hxR : R < ‖x‖ := lt_of_not_ge hx
      have hxA : ‖x‖ ≤ A x := by
        refine (pi_norm_le_iff_of_nonneg (zero_le_one.trans (hA x))).2 fun i => ?_
        rw [Real.norm_eq_abs]
        have hsq : x i ^ 2 ≤ ∑ k, x k ^ 2 :=
          Finset.single_le_sum (fun k _ => sq_nonneg (x k)) (Finset.mem_univ i)
        dsimp [A]
        nlinarith [sq_abs (x i), sq_nonneg (|x i| - 1), abs_nonneg (x i)]
      apply (le_div_iff₀ hR).2
      calc
        _ ≤ ‖x‖ ^ q * ‖x‖ := by
          refine mul_le_mul (Real.rpow_le_rpow (le_max_right _ _)
            (max_le (sub_le_self _ hR.le) (norm_nonneg x)) hqp.le)
            hxR.le hR.le (Real.rpow_nonneg (norm_nonneg x) _)
        _ = ‖x‖ ^ (q + 1) := by rw [Real.rpow_add (hR.trans hxR), Real.rpow_one]
        _ ≤ A x ^ (q + 1) := Real.rpow_le_rpow (norm_nonneg x) hxA (by positivity)
        _ ≤ H x := by
          dsimp only [H]
          rw [← Real.rpow_natCast]
          exact Real.rpow_le_rpow_of_exponent_le (hA x) hm.le
  have hsplit (v : ℝ) (hv : 0 ≤ v) : (η + c * v) ^ q ≤ B + C * v ^ q := by
    by_cases hv' : c * v ≤ η
    · refine (Real.rpow_le_rpow (add_nonneg hη.le (mul_nonneg hc hv))
        (show η + c * v ≤ K / 2 by
          have hη' : η = K / 4 := rfl
          linarith) hqp.le).trans ?_
      exact le_add_of_nonneg_right (mul_nonneg hC (Real.rpow_nonneg hv _))
    · calc
        _ ≤ (2 * c * v) ^ q := Real.rpow_le_rpow (add_nonneg hη.le (mul_nonneg hc hv))
          (by linarith [lt_of_not_ge hv']) hqp.le
        _ = C * v ^ q := Real.mul_rpow (mul_nonneg two_pos.le hc) hv
        _ ≤ _ := le_add_of_nonneg_left hB.le
  have hpow : 2 * B ≤ K ^ q := by
    have ht : (2 : ℝ) ≤ 2 ^ q := by
      simpa only [Real.rpow_one] using
        (Real.rpow_le_rpow_of_exponent_le (show (1 : ℝ) ≤ 2 by norm_num) hq)
    calc
      2 * B ≤ (2 : ℝ) ^ q * B := mul_le_mul_of_nonneg_right ht hB.le
      _ = K ^ q := by
        dsimp only [B]
        rw [← Real.mul_rpow two_pos.le (by positivity : 0 ≤ K / 2)]
        congr 1
        ring
  have hclip (κ : Measure E) [IsProbabilityMeasure κ]
      (hM : (∫⁻ x, ENNReal.ofReal (H x) ∂κ) ≤ ENNReal.ofReal M) :
      (∫⁻ x, ∑ a, W a x * rowDistance x (g a) ^ q ∂κ) ^ (1 / q) ≤ ENNReal.ofReal K := by
    have hCv : 0 ≤ C / R := div_nonneg hC hR.le
    have hmH : Measurable (fun x => ENNReal.ofReal (H x)) := hHs.1.continuous.measurable.ennreal_ofReal
    have hpt (x : E) (a : Fin t) :
        W a x * rowDistance x (g a) ^ q ≤
          W a x * (ENNReal.ofReal B + ENNReal.ofReal (C / R) * ENNReal.ofReal (H x)) := by
      by_cases hz : w a x = 0
      · simp [W, hz]
      · have hwpos : 0 < w a x := lt_of_le_of_ne (hwn a x) (Ne.symm hz)
        apply mul_le_mul_right
        refine (ENNReal.rpow_le_rpow (hround a x hwpos) hqp.le).trans ?_
        change ENNReal.ofReal (η + c * max (‖x‖ - R) 0) ^ q ≤ _
        rw [ENNReal.ofReal_rpow_of_nonneg (add_nonneg hη.le (mul_nonneg hc (le_max_right _ _)))
          hqp.le, ← ENNReal.ofReal_mul hCv, ← ENNReal.ofReal_add hB.le (mul_nonneg hCv (hHn x))]
        apply ENNReal.ofReal_le_ofReal
        exact (hsplit _ (le_max_right _ _)).trans (add_le_add_right (by
          rw [div_mul_eq_mul_div, mul_div_assoc]
          exact mul_le_mul_of_nonneg_left (htail x) hC) _)
    have hcost : (∫⁻ x, ∑ a, W a x * rowDistance x (g a) ^ q ∂κ) ≤ (ENNReal.ofReal K) ^ q := by
      calc
        _ ≤ ∫⁻ x, ENNReal.ofReal B + ENNReal.ofReal (C / R) * ENNReal.ofReal (H x) ∂κ := by
          apply lintegral_mono
          intro x
          simpa only [← Finset.sum_mul, hWsum, one_mul] using
            (Finset.sum_le_sum fun a (_ : a ∈ Finset.univ) => hpt x a)
        _ = ENNReal.ofReal B + ENNReal.ofReal (C / R) * (∫⁻ x, ENNReal.ofReal (H x) ∂κ) := by
          rw [lintegral_add_left measurable_const _, lintegral_const_mul _ hmH, lintegral_const,
            measure_univ, mul_one]
        _ ≤ ENNReal.ofReal B + ENNReal.ofReal (C / R) * ENNReal.ofReal M :=
          add_le_add_right (mul_le_mul_right hM _) _
        _ = ENNReal.ofReal (B + (C / R) * M) := by
          rw [ENNReal.ofReal_add hB.le (mul_nonneg hCv hMp.le), ENNReal.ofReal_mul hCv]
        _ ≤ ENNReal.ofReal (K ^ q) := ENNReal.ofReal_le_ofReal
          ((show B + (C / R) * M ≤ 2 * B by linarith).trans hpow)
        _ = (ENNReal.ofReal K) ^ q := (ENNReal.ofReal_rpow_of_nonneg hK.le hqp.le).symm
    exact (ENNReal.rpow_le_rpow hcost (by positivity)).trans_eq (transport_root_power _ hqp)
  let L := K / (d + 1)
  let δ := min 1 (L ^ q / ((t : ℝ) + 1))
  have hL : 0 < L := div_pos hK (by linarith)
  have hδ : 0 < δ := lt_min zero_lt_one (div_pos (Real.rpow_pos_of_pos hL _) (by positivity))
  let f : Fin (t + 1) → E → ℝ := Fin.cons H w
  have hf (a : Fin (t + 1)) : Univ.PolySmooth (f a) :=
    Fin.cases (motive := fun k => Univ.PolySmooth (f k)) hHs hws a
  refine ⟨t + 1, f, δ, hδ, hf, ?_⟩
  intro n hn rows hdev
  by_contra! hgood
  let μ := empiricalLaw rows
  have hclose (a : Fin (t + 1)) :
      |(∫ x, f a x ∂μ) - (∫ x, f a x ∂ν)| < δ := by
    rw [(empiricalLaw_integrals hn rows (f a)).2,
      integral_map_of_stronglyMeasurable hZm (hf a).1.continuous.stronglyMeasurable]
    exact hgood a
  have hMμ : (∫⁻ x, ENNReal.ofReal (H x) ∂μ) ≤ ENNReal.ofReal M := by
    have hcloseH : |(∫ x, H x ∂μ) - (∫ x, H x ∂ν)| < δ := by simpa [f] using hclose 0
    rw [← ofReal_integral_eq_lintegral_ofReal (empiricalLaw_integrals hn rows H).1 (ae_of_all _ hHn)]
    apply ENNReal.ofReal_le_ofReal
    have hδ₁ : δ ≤ 1 := min_le_left _ _
    dsimp [M]
    linarith [(le_abs_self _).trans hcloseH.le]
  have hMν : (∫⁻ x, ENNReal.ofReal (H x) ∂ν) ≤ ENNReal.ofReal M := by
    rw [← ofReal_integral_eq_lintegral_ofReal hHν (ae_of_all _ hHn)]
    exact ENNReal.ofReal_le_ofReal (le_add_of_nonneg_right zero_le_one)
  have hweight (a : Fin t) :
      (∫⁻ x, W a x ∂μ) - (∫⁻ x, W a x ∂ν) ≤ ENNReal.ofReal δ := by
    have hμa := (empiricalLaw_integrals hn rows (w a)).1
    have hνa := integrable_smooth_row_law hZ (hws a)
    have hne := ae_of_all μ (hwn a)
    have hne' := ae_of_all ν (hwn a)
    change (∫⁻ x, ENNReal.ofReal (w a x) ∂μ) -
      (∫⁻ x, ENNReal.ofReal (w a x) ∂ν) ≤ _
    rw [← ofReal_integral_eq_lintegral_ofReal hμa hne,
      ← ofReal_integral_eq_lintegral_ofReal hνa hne',
      ← ENNReal.ofReal_sub _ (integral_nonneg (hwn a))]
    have ha : |(∫ x, w a x ∂μ) - (∫ x, w a x ∂ν)| < δ := by
      simpa [f] using hclose a.succ
    exact ENNReal.ofReal_le_ofReal ((le_abs_self _).trans ha.le)
  have hδbudget : (t : ℝ) * δ ≤ L ^ q := by
    calc
      _ ≤ ((t : ℝ) + 1) * (L ^ q / ((t : ℝ) + 1)) :=
        mul_le_mul (by linarith) (min_le_right _ _) hδ.le (by positivity)
      _ = _ := by field_simp
  have hmass : (∑ a, ((∫⁻ x, W a x ∂μ) - (∫⁻ x, W a x ∂ν))) ≤ (ENNReal.ofReal L) ^ q := by
    calc
      _ ≤ ∑ _ : Fin t, ENNReal.ofReal δ := Finset.sum_le_sum fun a _ => hweight a
      _ = ENNReal.ofReal ((t : ℝ) * δ) := by
        rw [ENNReal.ofReal_mul (Nat.cast_nonneg t), ENNReal.ofReal_natCast]
        simp [nsmul_eq_mul]
      _ ≤ ENNReal.ofReal (L ^ q) := ENNReal.ofReal_le_ofReal hδbudget
      _ = (ENNReal.ofReal L) ^ q := (ENNReal.ofReal_rpow_of_nonneg hL.le hqp.le).symm
  have hmiddle :
      ENNReal.ofReal d * (∑ a, ((∫⁻ x, W a x ∂μ) - (∫⁻ x, W a x ∂ν))) ^ (1 / q) ≤
        ENNReal.ofReal K := by
    calc
      _ ≤ ENNReal.ofReal d * ENNReal.ofReal L := mul_le_mul_right
        ((ENNReal.rpow_le_rpow hmass (by positivity)).trans_eq (transport_root_power _ hqp)) _
      _ = ENNReal.ofReal (d * L) := (ENNReal.ofReal_mul hd).symm
      _ ≤ ENNReal.ofReal K := by
        apply ENNReal.ofReal_le_ofReal
        have hLK : (d + 1) * L = K := by
          dsimp [L]
          field_simp [show d + 1 ≠ 0 by linarith]
        linarith [hL.le]
  refine (not_lt_of_ge hdev) ?_
  calc
    wasserstein q μ ν ≤ _ := wasserstein_le_rounding q hq μ ν g W hWm hWsum _ hdiam
    _ ≤ ENNReal.ofReal K + ENNReal.ofReal K + ENNReal.ofReal K :=
      add_le_add (add_le_add (hclip μ hMμ) hmiddle) (hclip ν hMν)
    _ < ENNReal.ofReal ε := by
      rw [← ENNReal.ofReal_add hK.le hK.le, ← ENNReal.ofReal_add (add_nonneg hK.le hK.le) hK.le]
      apply (ENNReal.ofReal_lt_ofReal_iff hε).2
      dsimp [K]
      linarith

/-- Fixed-tolerance deviation probabilities of an extended distance. -/
def TransportConvergence {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (I : (ℕ → ℝ≥0∞) → Prop) (μ : ∀ n, Measure (Ω n)) (W : ∀ n, Ω n → ℝ≥0∞) : Prop :=
  ∀ ε : ℝ, 0 < ε → I (fun n => μ n {ω | ENNReal.ofReal ε ≤ W n ω})

/-- P73 (7) transfers convergence of smooth empirical tests through a finite union. -/
theorem transport_of_tests {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {j b : ℕ}
    (R : ∀ n, Ω n → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (h : ∀ f, Univ.PolySmooth f →
      CvI I μ (fun n ω => (∑ i, f (R n ω i)) / n) (∫ ξ, f (Z ξ) ∂stdPi b))
    {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence I μ (fun n ω => wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z)) := by
  intro ε hε
  obtain ⟨t, f, δ, hδ, hf, hdetect⟩ := finite_transport_tests hZ hq hε
  let bad (a : Fin t) (n : ℕ) : Set (Ω n) :=
    {ω | δ ≤ |(∑ i, f a (R n ω i)) / n - ∫ ξ, f a (Z ξ) ∂stdPi b|}
  have hsum : I (fun n => ∑ a, μ n (bad a n)) :=
    hI.finset_sum Finset.univ (fun a _ => h (f a) (hf a) δ hδ)
  refine hI.mono_eventually (fun _ => prob_le_one) ?_ hsum
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hsub : {ω | ENNReal.ofReal ε ≤ wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z)}
      ⊆ ⋃ a, bad a n := by
    intro ω hω
    obtain ⟨a, ha⟩ := hdetect n hn (R n ω) hω
    exact Set.mem_iUnion_of_mem a ha
  calc
    _ ≤ μ n (⋃ a, bad a n) := measure_mono hsub
    _ ≤ ∑' a, μ n (bad a n) := measure_iUnion_le _
    _ = ∑ a, μ n (bad a n) := by rw [tsum_fintype]

/-- P73 (7) on a shared space needs only countably many finite test lists. -/
theorem transport_ae_of_tests {S : Type*} [MeasurableSpace S] {μ : Measure S} {j b : ℕ}
    (R : ∀ n : ℕ, S → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z)
    (h : ∀ f, Univ.PolySmooth f → ∀ᵐ ω ∂μ, Tendsto
      (fun n => (∑ i, f (R n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b))) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q → Tendsto (fun n => wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z))
      atTop (𝓝 0) := by
  let ε (k : ℕ) : ℝ := 1 / ((k : ℝ) + 1)
  have hsmall (m k : ℕ) : ∀ᵐ ω ∂μ, ∀ᶠ n in atTop,
      wasserstein ((m : ℝ) + 1) (empiricalLaw (R n ω)) ((stdPi b).map Z) < ENNReal.ofReal (ε k) := by
    have hm : (1 : ℝ) ≤ (m : ℝ) + 1 := le_add_of_nonneg_left (Nat.cast_nonneg m)
    have hk : 0 < ε k := by
      dsimp only [ε]
      positivity
    obtain ⟨t, f, δ, hδ, hf, hdetect⟩ := finite_transport_tests hZ hm hk
    have htests : ∀ᵐ ω ∂μ, ∀ a : Fin t, ∀ᶠ n in atTop,
        |(∑ i, f a (R n ω i)) / n - ∫ ξ, f a (Z ξ) ∂stdPi b| < δ := by
      refine ae_all_iff.2 fun a => ?_
      filter_upwards [h (f a) (hf a)] with ω hω
      simpa only [Real.dist_eq] using Metric.tendsto_nhds.1 hω δ hδ
    filter_upwards [htests] with ω hω
    filter_upwards [eventually_gt_atTop (0 : ℕ), eventually_all.2 hω] with n hn hgood
    exact lt_of_not_ge fun hbad => by
      obtain ⟨a, ha⟩ := hdetect n hn (R n ω) hbad
      exact (not_le_of_gt (hgood a)) ha
  filter_upwards [ae_all_iff.2 fun m => ae_all_iff.2 (hsmall m)] with ω hω
  intro q hq
  obtain ⟨m, hm⟩ := exists_nat_ge q
  have hqm : q ≤ (m : ℝ) + 1 := hm.trans (le_add_of_nonneg_right zero_le_one)
  rw [ENNReal.tendsto_nhds_zero]
  intro η hη
  obtain ⟨r, -, hr, hrη⟩ := ENNReal.lt_iff_exists_real_btwn.1 hη
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt (ENNReal.ofReal_pos.1 hr)
  filter_upwards [hω m k] with n hn
  calc
    wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z) ≤
        wasserstein ((m : ℝ) + 1) (empiricalLaw (R n ω)) ((stdPi b).map Z) :=
      wasserstein_mono_order _ _ hq hqm
    _ ≤ ENNReal.ofReal (ε k) := hn.le
    _ ≤ ENNReal.ofReal r := ENNReal.ofReal_le_ofReal hk.le
    _ ≤ η := hrη.le

variable {M V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ)

/-- The comparison law is the same joint ket as in Lemma 4.8.2, at the limiting scalar tuple. -/
abbrev empiricalKetDistance (q : ℝ) (c₀ c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :=
  wasserstein q (empiricalLaw (P.rows K c x)) ((stdPi K).map (P.encoded.ketRow c₀ K K))

theorem ketRow_coordPL (c₀ : Fin d → ℝ) : Outer.CoordPL (P.encoded.ketRow c₀ K K) :=
  (Outer.frRows_good (mat := P.encoded.mat) (tr := P.encoded.tr) (σ := P.encoded.scale)
    (K := K) (kernPL_at P.encoded c₀) le_rfl).1

section WidthLaws

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ} {c₀ : Fin d → ℝ}

/-- Gaussian empirical convergence in probability, P73 §1, §2.4 extending [TP4b:1219-1246]. -/
theorem gaussian_empirical_probability (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence ProbRate μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) := by
  refine transport_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) rateIdeal_probRate ?_ hq
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  exact nexort_in_probability P hpl hX hθ

/-- Gaussian empirical convergence completely, P73 §1, §2.4 extending [TP4b:1219-1246]. -/
theorem gaussian_empirical_complete (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence SummableRate μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) := by
  refine transport_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) rateIdeal_summableRate ?_ hq
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  exact nexort_complete P hpl hX hθ

end WidthLaws

/-- Gaussian empirical convergence on the given space, P73 E1 extending [TP4b:1219-1246]. -/
theorem gaussian_empirical_ae_readout {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun n => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) atTop (𝓝 0) := by
  refine transport_ae_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) ?_
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  filter_upwards [nexort_ae_readout P K hX hθ] with ω hω
  exact hω f L p hpl

end TensorEngine.Programs.OuterNG
