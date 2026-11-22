import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.Univ.PolySmooth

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
private theorem measurable_rowDistance {j : ℕ} :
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
  have hcTop : c ≠ ∞ := ENNReal.ofReal_ne_top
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
  have hsTop : s ≠ ∞ := by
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
  sorry

/-- Smooth mesh weights round the clipped cube with arbitrary resolution, as in P73 (6). -/
theorem smooth_box_rounding (j : ℕ) {R η : ℝ} (hR : 0 < R) (hη : 0 < η) :
    ∃ (t : ℕ) (g : Fin t → Fin j → ℝ) (w : Fin t → (Fin j → ℝ) → ℝ),
      (∀ a, ‖g a‖ ≤ R) ∧ (∀ a, Univ.PolySmooth (w a)) ∧
      (∀ a x, 0 ≤ w a x) ∧ (∀ x, ∑ a, w a x = 1) ∧
      ∀ a x, 0 < w a x → rowDistance x (g a) ≤
        ENNReal.ofReal (η + Real.sqrt j * max (‖x‖ - R) 0) := by
  sorry

/-- P73 (6)–(7): a finite list of smooth tests detects every fixed transport deviation. -/
theorem finite_transport_tests {j b : ℕ} {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {q ε : ℝ} (hq : 1 ≤ q) (hε : 0 < ε) :
    ∃ (t : ℕ) (f : Fin t → (Fin j → ℝ) → ℝ) (δ : ℝ), 0 < δ ∧
      (∀ a, Univ.PolySmooth (f a)) ∧ ∀ (n : ℕ), 0 < n → ∀ R : Fin n → Fin j → ℝ,
        ENNReal.ofReal ε ≤ wasserstein q (empiricalLaw R) ((stdPi b).map Z) →
          ∃ a, δ ≤ |(∑ i, f a (R i)) / n - ∫ ξ, f a (Z ξ) ∂stdPi b| := by
  sorry

/-- Fixed-tolerance deviation probabilities of an extended distance. -/
def TransportConvergence {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (I : (ℕ → ℝ≥0∞) → Prop) (μ : ∀ n, Measure (Ω n)) (W : ∀ n, Ω n → ℝ≥0∞) : Prop :=
  ∀ ε : ℝ, 0 < ε → I (fun n => μ n {ω | ENNReal.ofReal ε ≤ W n ω})

/-- P73 (7) transfers convergence of smooth empirical tests through a finite union. -/
theorem transport_of_tests {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {j b : ℕ}
    (R : ∀ n, Ω n → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I)
    (h : ∀ f, Univ.PolySmooth f →
      CvI I μ (fun n ω => (∑ i, f (R n ω i)) / n) (∫ ξ, f (Z ξ) ∂stdPi b))
    {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence I μ (fun n ω => wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z)) := by
  sorry

/-- P73 (7) on a shared space needs only countably many finite test lists. -/
theorem transport_ae_of_tests {S : Type*} [MeasurableSpace S] {μ : Measure S} {j b : ℕ}
    (R : ∀ n : ℕ, S → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z)
    (h : ∀ f, Univ.PolySmooth f → ∀ᵐ ω ∂μ, Tendsto
      (fun n => (∑ i, f (R n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b))) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q → Tendsto (fun n => wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z))
      atTop (𝓝 0) := by
  sorry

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
theorem gaussian_empirical_ae {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun n => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) atTop (𝓝 0) := by
  refine transport_ae_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) ?_
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  filter_upwards [nexort_ae P K hX hθ] with ω hω
  exact hω f L p hpl

end TensorEngine.Programs.OuterNG
