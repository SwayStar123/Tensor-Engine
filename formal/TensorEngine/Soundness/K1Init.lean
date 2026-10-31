/- The one-hidden-layer network (k = 1) at x*: the init-level facts `DeepInit`, `BackpropInit`, `BackpropDeloc`,
   `NonDeg`, `ChangeLower`, proved from the row law of large numbers (rows (W_in row, Z_out) iid) and from the
   readout's Gaussian dot product given W_in (the init output has no atom on null sets). -/
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.Grad

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdPi stdG)
open Programs.Training (lln_memLp memLp_of_pow_bound)

/-! ### Gaussian facts -/

section Gauss

/-- A nonzero linear form of N(0, I_m) has a density, so it misses every null set almost surely. -/
private lemma stdPi_lin_null {m : ℕ} {c : Fin m → ℝ} (hc : c ≠ 0) {N : Set ℝ} (hN : volume N = 0) :
    stdPi m {r | ∑ b, r b * c b ∈ N} = 0 := by
  obtain ⟨N', hNN', hN'm, hN'0⟩ := exists_measurable_superset_of_null hN
  obtain ⟨b, hb⟩ : ∃ b, c b ≠ 0 := by simpa [funext_iff] using hc
  have hpos : 0 < ∑ b, c b ^ 2 :=
    lt_of_lt_of_le (by positivity)
      (Finset.single_le_sum (f := fun b => c b ^ 2) (fun b _ => sq_nonneg _) (Finset.mem_univ b))
  have hv : (∑ b, c b ^ 2).toNNReal ≠ 0 := by simpa using hpos
  have hmeas : Measurable fun r : Fin m → ℝ => ∑ b, r b * c b := by fun_prop
  have h : (stdPi m).map (fun r : Fin m → ℝ => ∑ b, r b * c b) N' = 0 := by
    rw [show (stdPi m).map (fun r : Fin m → ℝ => ∑ b, r b * c b) =
      gaussianReal 0 (∑ b, c b ^ 2).toNNReal from Programs.Stab.map_sum_gaussian c]
    exact gaussianReal_absolutelyContinuous 0 hv hN'0
  rw [Measure.map_apply hmeas hN'm] at h
  exact measure_mono_null (fun r hr => hNN' hr) h

/-- Given the coefficients, a dot product with an independent N(0, I) vector misses every null set unless the
    coefficients vanish. -/
private lemma dot_null {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ'] {n : ℕ}
    (a : Ω' → Fin n → ℝ) (ha : Measurable a) {N : Set ℝ} (hN : volume N = 0) :
    (μ'.prod (stdG (Fin n))) {w | ∑ j, a w.1 j * w.2 j ∈ N} ≤
      (μ'.prod (stdG (Fin n))) {w | ∑ j, a w.1 j ^ 2 = 0} := by
  obtain ⟨N', hNN', hN'm, hN'0⟩ := exists_measurable_superset_of_null hN
  have hA : ∀ j, Measurable fun w : Ω' × (Fin n → ℝ) => a w.1 j := fun j =>
    (measurable_pi_apply j).comp (ha.comp measurable_fst)
  have hZ : ∀ j, Measurable fun w : Ω' × (Fin n → ℝ) => w.2 j := fun j =>
    (measurable_pi_apply j).comp measurable_snd
  have hdot : Measurable fun w : Ω' × (Fin n → ℝ) => ∑ j, a w.1 j * w.2 j :=
    Finset.measurable_sum _ fun j _ => (hA j).mul (hZ j)
  have hS' : MeasurableSet {w : Ω' × (Fin n → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'} := hdot hN'm
  have hS0 : MeasurableSet {w : Ω' × (Fin n → ℝ) | ∑ j, a w.1 j ^ 2 = 0} :=
    measurableSet_eq_fun (Finset.measurable_sum _ fun j _ => (hA j).pow_const 2) measurable_const
  refine (measure_mono (t := {w : Ω' × (Fin n → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'}) fun w hw => hNN' hw).trans ?_
  rw [Measure.prod_apply hS', Measure.prod_apply hS0]
  refine lintegral_mono fun u => ?_
  by_cases h : ∑ j, a u j ^ 2 = 0
  · have : Prod.mk u ⁻¹' {w : Ω' × (Fin n → ℝ) | ∑ j, a w.1 j ^ 2 = 0} = Set.univ := by
      ext
      simp [h]
    rw [this, measure_univ]
    exact prob_le_one
  · have hv : (∑ j, a u j ^ 2).toNNReal ≠ 0 := by
      have : 0 < ∑ j, a u j ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg _) (Ne.symm h)
      simpa using this
    have hmeas : Measurable fun y : Fin n → ℝ => ∑ j, y j * a u j := by fun_prop
    have h0 : stdG (Fin n) (Prod.mk u ⁻¹' {w : Ω' × (Fin n → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'}) = 0 := by
      have h1 : (stdG (Fin n)).map (fun y : Fin n → ℝ => ∑ j, y j * a u j) N' = 0 := by
        rw [show (stdG (Fin n)).map (fun y : Fin n → ℝ => ∑ j, y j * a u j) =
          gaussianReal 0 (∑ j, a u j ^ 2).toNNReal from Programs.Stab.map_sum_gaussian (a u)]
        exact gaussianReal_absolutelyContinuous 0 hv hN'0
      rw [Measure.map_apply hmeas hN'm] at h1
      convert h1 using 2
      ext y
      simp [mul_comm]
    rw [h0]
    exact zero_le

/-- A draw split into the weights before the readout and the readout's entries. -/
private def splitMap (k d n : ℕ) (z : Par k d n → ℝ) :
    ((Fin n × Fin d) ⊕ (Fin (k - 1) × Fin n × Fin n) → ℝ) × (Fin n → ℝ) :=
  (fun s => z (Equiv.sumAssoc _ _ _ (.inl s)), fun j => z (.inr (.inr j)))

/-- The readout entries are independent of the other weights: the law is a product. -/
private lemma law_split (k d n : ℕ) :
    MeasurePreserving (splitMap k d n) (law k d n)
      ((stdG ((Fin n × Fin d) ⊕ (Fin (k - 1) × Fin n × Fin n))).prod (stdG (Fin n))) := by
  have h1 := measurePreserving_piCongrLeft
    (α := fun _ : ((Fin n × Fin d) ⊕ (Fin (k - 1) × Fin n × Fin n)) ⊕ Fin n => ℝ)
    (fun _ => gaussianReal 0 1) (Equiv.sumAssoc _ _ _).symm
  have h2 := measurePreserving_sumPiEquivProdPi
    (X := fun _ : ((Fin n × Fin d) ⊕ (Fin (k - 1) × Fin n × Fin n)) ⊕ Fin n => ℝ) (fun _ => gaussianReal 0 1)
  convert h2.comp h1 using 1
  · funext z
    unfold splitMap
    refine Prod.ext (funext fun s => ?_) (funext fun j => ?_) <;>
      simp [MeasurableEquiv.piCongrLeft, Equiv.piCongrLeft, MeasurableEquiv.sumPiEquivProdPi,
        Equiv.sumPiEquivProdPi]
  · rfl
  · rfl

end Gauss

/-! ### Row averages -/

section Rows

variable {d : ℕ}

/-- The law of large numbers for the rows (W_in row, Z_out) of a k = 1 draw. -/
private lemma cvP_rowAvg {F : (Fin (d + 1) → ℝ) → ℝ} (hF : MemLp F 2 (stdPi (d + 1))) :
    CvP (law 1 d) (fun n z => (∑ i, F (rowsOf z i)) / n) (∫ r, F r ∂(stdPi (d + 1))) :=
  CvP.transport (μ := fun n => Limits.weightLaw n (d + 1)) (μ' := law 1 d)
    (f := fun n => rowsOf (d := d) (n := n)) (fun n => (rows_mp n).measurable)
    (fun n => (rows_mp n).map_eq) (X := fun n E => (∑ i, F (E i)) / n) (lln_memLp hF)

private lemma cvP_rms_row {w : (Fin (d + 1) → ℝ) → ℝ} (h2 : MemLp (fun r => w r ^ 2) 2 (stdPi (d + 1))) :
    CvP (law 1 d) (fun _ z => rms fun i => w (rowsOf z i)) (Real.sqrt (∫ r, w r ^ 2 ∂(stdPi (d + 1)))) :=
  (cvP_rowAvg h2).sqrt

private lemma cvP_kurt_row {w : (Fin (d + 1) → ℝ) → ℝ} (h2 : MemLp (fun r => w r ^ 2) 2 (stdPi (d + 1)))
    (h4 : MemLp (fun r => w r ^ 4) 2 (stdPi (d + 1))) (hpos : 0 < ∫ r, w r ^ 2 ∂(stdPi (d + 1))) :
    CvP (law 1 d) (fun _ z => kurt fun i => w (rowsOf z i))
      ((∫ r, w r ^ 4 ∂(stdPi (d + 1))) / Real.sqrt (∫ r, w r ^ 2 ∂(stdPi (d + 1))) ^ 4) :=
  (cvP_rowAvg h4).comp₂ (cvP_rms_row h2) (fun a b => a / b ^ 4)
    (continuousAt_fst.div (continuousAt_snd.pow 4) (pow_ne_zero 4 (Real.sqrt_pos.2 hpos).ne'))

private lemma tendsto_rms_row_zero {w : (Fin (d + 1) → ℝ) → ℝ} (h2 : MemLp (fun r => w r ^ 2) 2 (stdPi (d + 1)))
    (hpos : 0 < ∫ r, w r ^ 2 ∂(stdPi (d + 1))) :
    Tendsto (fun n => law 1 d n {z | rms (fun i => w (rowsOf z i)) = 0}) atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (cvP_rms_row h2 _ (Real.sqrt_pos.2 hpos))
    (fun n => zero_le) fun n => measure_mono fun z (hz : rms (fun i => w (rowsOf z i)) = 0) => by
      simp [hz, abs_of_nonneg (Real.sqrt_nonneg _)]

/-- A function with `|w| ≤ C ‖r‖` has every power in L². -/
private lemma memLp_pow_row {w : (Fin (d + 1) → ℝ) → ℝ} (hw : Continuous w) {C : ℝ} (hC : 0 ≤ C)
    (hb : ∀ r, |w r| ≤ C * ‖r‖) (q : ℕ) : MemLp (fun r => w r ^ q) 2 (stdPi (d + 1)) :=
  memLp_of_pow_bound (hw.pow q).aestronglyMeasurable (pow_nonneg hC q) q fun r => by
    rw [abs_pow, ← mul_pow]
    exact (pow_le_pow_left₀ (abs_nonneg _) ((hb r).trans (mul_le_mul_of_nonneg_left (by linarith) hC)) q)

/-- The second moment of a nowhere-null (almost surely) L² function is positive. -/
private lemma integral_sq_pos {w : (Fin (d + 1) → ℝ) → ℝ} (h2 : MemLp (fun r => w r ^ 2) 2 (stdPi (d + 1)))
    (hne : ∀ᵐ r ∂(stdPi (d + 1)), w r ≠ 0) : 0 < ∫ r, w r ^ 2 ∂(stdPi (d + 1)) := by
  rw [integral_pos_iff_support_of_nonneg (fun r => sq_nonneg (w r)) (h2.integrable one_le_two), pos_iff_ne_zero]
  intro h0
  obtain ⟨r, h1, h3⟩ := (hne.and (measure_eq_zero_iff_ae_notMem.1 h0)).exists
  exact h3 (by simpa using h1)

private lemma kurt_smul {w : ℕ} {a : ℝ} (ha : a ≠ 0) (v : Fin w → ℝ) : kurt (fun i => a * v i) = kurt v := by
  have h4 : ∑ i, (a * v i) ^ 4 = a ^ 4 * ∑ i, v i ^ 4 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [kurt, kurt, rms_smul, h4, mul_pow, Even.pow_abs (by decide), mul_div_assoc,
    mul_div_mul_left _ _ (pow_ne_zero 4 ha)]

end Rows

/-! ### The network at k = 1 -/

section Network

variable {d : ℕ} (S : Setup 1 d)

/-- The coefficients of the first pre-activation h = c_in ⟨u, x⟩ on a row (u, v). -/
private def hCoef : Fin (d + 1) → ℝ := Fin.snoc (α := fun _ => ℝ) (fun a => S.c (0, .sigma) * S.x a) 0

/-- The first pre-activation of a row (u, v). -/
def hRow (r : Fin (d + 1) → ℝ) : ℝ := S.c (0, .sigma) * ∑ a, r a.castSucc * S.x a

/-- The row's backprop entry up to the readout's scale: v φ'(h). -/
def bRow (r : Fin (d + 1) → ℝ) : ℝ := r (Fin.last d) * deriv S.φ (hRow S r)

private lemma hRow_eq (r : Fin (d + 1) → ℝ) : hRow S r = ∑ b, r b * hCoef S b := by
  rw [Fin.sum_univ_castSucc]
  simp only [hRow, hCoef, Fin.snoc_castSucc, Fin.snoc_last, mul_zero, add_zero, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

/-- The first pre-activation of a row is continuous. -/
lemma hRow_cont : Continuous (hRow S : (Fin (d + 1) → ℝ) → ℝ) := by
  unfold hRow
  fun_prop

private lemma hCoef_ne (hS : Hyp S) : hCoef S ≠ 0 := by
  obtain ⟨a, ha⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
  intro h
  have := congrFun h a.castSucc
  simp [hCoef] at this
  exact ha (this.resolve_left (hS.consts _).ne')

/-- The first pre-activation of a row misses every null set almost surely. -/
lemma hRow_null (hS : Hyp S) {N : Set ℝ} (hN : volume N = 0) : stdPi (d + 1) {r | hRow S r ∈ N} = 0 := by
  have := stdPi_lin_null (hCoef_ne S hS) hN
  simpa only [hRow_eq] using this

/-- The readout entry of a row is nonzero almost surely. -/
lemma vRow_null : stdPi (d + 1) {r | r (Fin.last d) = 0} = 0 := by
  have := stdPi_lin_null (c := Pi.single (Fin.last d) (1 : ℝ)) (N := {0})
    (fun h => by simpa using congrFun h (Fin.last d)) (by simp)
  simpa [Pi.single_apply] using this

/-- φ and φ' are Lipschitz and bounded by one constant. -/
lemma phi_bounds (hS : Hyp S) :
    ∃ L : ℝ, 0 ≤ L ∧ (∀ t, |S.φ t| ≤ L * |t|) ∧ ∀ t, |deriv S.φ t| ≤ L := by
  obtain ⟨L, hL⟩ := hS.lip
  refine ⟨L, L.2, fun t => ?_, fun t => ?_⟩
  · have := hL.dist_le_mul t 0
    simpa [Real.dist_eq, hS.odd.map_zero] using this
  · simpa using norm_deriv_le_of_lipschitz (x₀ := t) hL

/-- The first pre-activation grows at most linearly in the row. -/
lemma abs_hRow_le (hS : Hyp S) (r : Fin (d + 1) → ℝ) :
    |hRow S r| ≤ S.c (0, .sigma) * (∑ a, |S.x a|) * ‖r‖ := by
  have hc := (hS.consts (0, .sigma)).le
  have h : ∀ a : Fin d, |r a.castSucc * S.x a| ≤ ‖r‖ * |S.x a| := fun a => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (by simpa using norm_le_pi_norm r a.castSucc) (abs_nonneg _)
  calc |hRow S r| = S.c (0, .sigma) * |∑ a, r a.castSucc * S.x a| := by
        rw [hRow, abs_mul, abs_of_nonneg hc]
    _ ≤ S.c (0, .sigma) * ∑ a, ‖r‖ * |S.x a| :=
        mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => h a)) hc
    _ = _ := by
        rw [← Finset.mul_sum]
        ring

/-- The row backprop entry is continuous. -/
lemma bRow_cont (hS : Hyp S) : Continuous (bRow S : (Fin (d + 1) → ℝ) → ℝ) :=
  (continuous_apply _).mul ((hS.smooth.continuous_deriv le_rfl).comp (hRow_cont S))

/-- Every power of φ(h) of a row is in L². -/
lemma memLp_phi (hS : Hyp S) (q : ℕ) : MemLp (fun r => S.φ (hRow S r) ^ q) 2 (stdPi (d + 1)) := by
  obtain ⟨L, hL, hφ, -⟩ := phi_bounds S hS
  have hc := (hS.consts (0, .sigma)).le
  refine memLp_pow_row (hS.smooth.continuous.comp (hRow_cont S))
    (C := L * (S.c (0, .sigma) * ∑ a, |S.x a|)) (by positivity) (fun r => ?_) q
  calc |S.φ (hRow S r)| ≤ L * |hRow S r| := hφ _
    _ ≤ L * (S.c (0, .sigma) * (∑ a, |S.x a|) * ‖r‖) := mul_le_mul_of_nonneg_left (abs_hRow_le S hS r) hL
    _ = _ := by ring

/-- Every power of the row backprop entry is in L². -/
lemma memLp_b (hS : Hyp S) (q : ℕ) : MemLp (fun r => bRow S r ^ q) 2 (stdPi (d + 1)) := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  refine memLp_pow_row (bRow_cont S hS) hL (fun r => ?_) q
  rw [bRow, abs_mul]
  calc |r (Fin.last d)| * |deriv S.φ (hRow S r)| ≤ ‖r‖ * L :=
        mul_le_mul (by simpa using norm_le_pi_norm r (Fin.last d)) (hφ' _) (abs_nonneg _) (norm_nonneg _)
    _ = _ := by ring

/-- The second moment of φ(h) of a row is positive. -/
lemma phi_pos (hS : Hyp S) : 0 < ∫ r, S.φ (hRow S r) ^ 2 ∂(stdPi (d + 1)) := by
  refine integral_sq_pos (memLp_phi S hS 2) (ae_iff.2 <| measure_mono_null (t := {r | hRow S r ∈ ({0} : Set ℝ)})
    (fun r hr => ?_) (hRow_null S hS (by simp)))
  have h : S.φ (hRow S r) = 0 := by simpa using hr
  exact hS.mono.injective (h.trans hS.odd.map_zero.symm)

/-- The second moment of the row backprop entry is positive. -/
lemma b_pos (hS : Hyp S) : 0 < ∫ r, bRow S r ^ 2 ∂(stdPi (d + 1)) := by
  refine integral_sq_pos (memLp_b S hS 2) (ae_iff.2 <| measure_mono_null
    (t := {r | r (Fin.last d) = 0} ∪ {r | hRow S r ∈ {y | deriv S.φ y = 0}}) (fun r hr => ?_)
    (measure_union_null vRow_null (hRow_null S hS hS.derivNull)))
  have h : bRow S r = 0 := not_not.1 hr
  exact (mul_eq_zero.1 h).imp id id

/-- x*'s input init exponent. -/
lemma xstar_in_sigma : xstar 1 (0, .sigma) = 0 := by simp [xstar, xstarQ]

private lemma hInit_sum (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit p z 0 i = S.c (0, .sigma) * ∑ a, z (.inl (i, a)) * S.x a := by
  simp only [Setup.hInit, Setup.pre, Ops.linear_apply, mul_one, Setup.init, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  have : layer (.inl (i, a) : Par 1 d n) = 0 := rfl
  rw [this, hp]
  simp
  ring

/-- At k = 1 and x*: h_0 = c (Z x). -/
lemma hInit_one {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit (xstar 1) z 0 i = S.c (0, .sigma) * ∑ a, z (.inl (i, a)) * S.x a :=
  hInit_sum S _ xstar_in_sigma z i

lemma bp_one (p : Coord 1 → ℝ) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.bp (S.init p z) 0 i =
      S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) * z (.inr (.inr i)) *
        deriv S.φ (S.hInit p z 0 i) := rfl

/-- The init first pre-activation is the row function `hRow` of the draw's row. -/
lemma hInit_row (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit p z 0 i = hRow S (rowsOf z i) := by
  rw [hInit_sum S p hp, hRow]
  simp [rowsOf]

/-- The init backprop entry is the readout's scale times the row function `bRow`. -/
lemma bp_row (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.bp (S.init p z) 0 i =
      S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) * bRow S (rowsOf z i) := by
  rw [bp_one, hInit_row S p hp, bRow]
  simp [rowsOf]
  ring

end Network

/-! ### The init-level facts -/

section Facts

variable {d : ℕ} (S : Setup 1 d)

theorem deepInit_one : DeepInit 1 := by
  intro d S hS m
  obtain rfl : m = 0 := Subsingleton.elim _ _
  have hv : ∀ {n : ℕ} (z : Par 1 d n → ℝ),
      S.φ ∘ S.hInit (xstar 1) z 0 = fun i => S.φ (hRow S (rowsOf z i)) := fun z => by
    funext i
    simp [hInit_row S _ xstar_in_sigma]
  simp only [Fin.val_zero, hv]
  have h2 := memLp_phi S hS 2
  have h4 := memLp_phi S hS 4
  have hp := phi_pos S hS
  exact ⟨aboveP_of_cvP (Real.sqrt_pos.2 hp) (cvP_rms_row (w := fun r => S.φ (hRow S r)) h2),
    tight_of_cvP (cvP_kurt_row (w := fun r => S.φ (hRow S r)) h2 h4 hp)⟩

/-- x*'s readout init exponent. -/
lemma xstar_out_sigma : xstar 1 (Fin.last 1, .sigma) = -1 := by simp [xstar, xstarQ]

private lemma bp_scale_ne (hS : Hyp S) (p : Coord 1 → ℝ) {n : ℕ} (hn : 0 < n) :
    S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) ≠ 0 :=
  mul_ne_zero (hS.consts _).ne' (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _).ne'

private lemma bp_kurt (hS : Hyp S) (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) :
    kurt (S.bp (S.init p z) 0) = kurt fun i => bRow S (rowsOf z i) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact congrArg kurt (Subsingleton.elim _ _)
  · rw [show S.bp (S.init p z) 0 = fun i => S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) *
      bRow S (rowsOf z i) from funext (bp_row S p hp z), kurt_smul (bp_scale_ne S hS p hn)]

theorem backpropDeloc_one : BackpropDeloc 1 := by
  intro d S hS m p hp
  obtain rfl : m = 0 := Subsingleton.elim _ _
  have h0 : p (0, .sigma) = 0 := by simpa [xstar_in_sigma] using hp 0 (by simp)
  simp only [Fin.val_zero, bp_kurt S hS p h0]
  exact tight_of_cvP (cvP_kurt_row (w := bRow S) (memLp_b S hS 2) (memLp_b S hS 4) (b_pos S hS))

theorem backpropInit_one : BackpropInit 1 := by
  intro d S hS m
  obtain rfl : m = 0 := Subsingleton.elim _ _
  have hx : ∀ {n : ℕ} (z : Par 1 d n → ℝ), (n : ℝ) * rms (S.bp (S.init (xstar 1) z) 0) =
      S.c (Fin.last 1, .sigma) * rms fun i => bRow S (rowsOf z i) := by
    intro n z
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [rms]
    · have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
      rw [show S.bp (S.init (xstar 1) z) 0 = fun i =>
          S.c (Fin.last 1, .sigma) * (n : ℝ) ^ xstar 1 (Fin.last 1, .sigma) * bRow S (rowsOf z i) from
        funext (bp_row S _ xstar_in_sigma z), rms_smul, xstar_out_sigma,
        abs_of_pos (mul_pos (hS.consts _) (Real.rpow_pos_of_pos hn' _)), Real.rpow_neg_one]
      field_simp
  simp only [Fin.val_zero, hx]
  have hc := hS.consts (Fin.last 1, .sigma)
  exact aboveP_of_cvP (mul_pos hc (Real.sqrt_pos.2 (b_pos S hS)))
    ((CvP.const _).mul (cvP_rms_row (w := bRow S) (memLp_b S hS 2)))

private lemma f0_sum (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) :
    S.f0 p z = ∑ j, z (.inr (.inr j)) * (S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) *
      S.φ (hRow S (rowsOf z j))) := by
  simp only [Setup.f0, Setup.out, Ops.linear_apply, mul_one]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h : S.pre (S.init p z) (S.init p z) (1 - 1) j = hRow S (rowsOf z j) := hInit_row S p hp z j
  have hl : layer (.inr (.inr j) : Par 1 d n) = Fin.last 1 := rfl
  simp only [Function.comp, h, Setup.init, hl]
  ring

/-- The first pre-activations from the weights before the readout. -/
private def hIn {n : ℕ} (u : (Fin n × Fin d) ⊕ (Fin (1 - 1) × Fin n × Fin n) → ℝ) (j : Fin n) : ℝ :=
  S.c (0, .sigma) * ∑ a, u (.inl (j, a)) * S.x a

private lemma hRow_split {n : ℕ} (z : Par 1 d n → ℝ) (j : Fin n) :
    hRow S (rowsOf z j) = hIn S (splitMap 1 d n z).1 j := by
  simp [hRow, hIn, rowsOf, splitMap]

/-- The init output has no atom on a null set: given W_in it is Gaussian, unless every activation vanishes. -/
private lemma tendsto_f0_null (hS : Hyp S) (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) :
    Tendsto (fun n => law 1 d n {z | deriv S.ℓ (S.f0 p z) = 0}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_rms_row_zero (w := fun r => S.φ (hRow S r)) (memLp_phi S hS 2) (phi_pos S hS))
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  set A := S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) with hA
  have hA0 : A ≠ 0 := bp_scale_ne S hS p hn
  set a : ((Fin n × Fin d) ⊕ (Fin (1 - 1) × Fin n × Fin n) → ℝ) → Fin n → ℝ :=
    fun u j => A * S.φ (hIn S u j) with ha_def
  have ha : Measurable a := measurable_pi_iff.2 fun j => measurable_const.mul
    (hS.smooth.continuous.measurable.comp (measurable_const.mul
      (Finset.measurable_sum _ fun b _ => ((measurable_pi_apply _).mul measurable_const))))
  have hΦ := law_split 1 d n
  have hT0 : MeasurableSet {w : ((Fin n × Fin d) ⊕ (Fin (1 - 1) × Fin n × Fin n) → ℝ) × (Fin n → ℝ) |
      ∑ j, a w.1 j ^ 2 = 0} :=
    measurableSet_eq_fun (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (ha.comp measurable_fst)).pow_const 2) measurable_const
  calc law 1 d n {z | deriv S.ℓ (S.f0 p z) = 0}
      ≤ law 1 d n (splitMap 1 d n ⁻¹' {w | ∑ j, a w.1 j * w.2 j ∈ {y | deriv S.ℓ y = 0}}) :=
        measure_mono fun z (hz : deriv S.ℓ (S.f0 p z) = 0) => by
          have : ∑ j, a (splitMap 1 d n z).1 j * (splitMap 1 d n z).2 j = S.f0 p z := by
            rw [f0_sum S p hp z]
            refine Finset.sum_congr rfl fun j _ => ?_
            simp only [ha_def, hA, ← hRow_split]
            simp [splitMap]
            ring
          show deriv S.ℓ (∑ j, a (splitMap 1 d n z).1 j * (splitMap 1 d n z).2 j) = 0
          rw [this]
          exact hz
    _ ≤ ((law 1 d n).map (splitMap 1 d n)) {w | ∑ j, a w.1 j * w.2 j ∈ {y | deriv S.ℓ y = 0}} :=
        Measure.le_map_apply hΦ.measurable.aemeasurable _
    _ = ((stdG _).prod (stdG (Fin n))) {w | ∑ j, a w.1 j * w.2 j ∈ {y | deriv S.ℓ y = 0}} := by rw [hΦ.map_eq]
    _ ≤ ((stdG _).prod (stdG (Fin n))) {w | ∑ j, a w.1 j ^ 2 = 0} := dot_null _ a ha hS.lossNull
    _ = law 1 d n (splitMap 1 d n ⁻¹' {w | ∑ j, a w.1 j ^ 2 = 0}) :=
        (hΦ.measure_preimage hT0.nullMeasurableSet).symm
    _ ≤ _ := measure_mono fun z (hz : ∑ j, a (splitMap 1 d n z).1 j ^ 2 = 0) => by
        have h1 : ∑ j, a (splitMap 1 d n z).1 j ^ 2 = A ^ 2 * ∑ j, S.φ (hRow S (rowsOf z j)) ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          simp only [ha_def, ← hRow_split]
          ring
        have h2 : ∑ j, S.φ (hRow S (rowsOf z j)) ^ 2 = 0 :=
          (mul_eq_zero.1 (h1 ▸ hz)).resolve_left (pow_ne_zero 2 hA0)
        show Real.sqrt _ = 0
        rw [h2]
        simp

/-- A nonzero vector has nonzero RMS. -/
lemma rms_ne_zero {w : ℕ} {v : Fin w → ℝ} (hv : v ≠ 0) : rms v ≠ 0 := by
  obtain ⟨i, hi⟩ : ∃ i, v i ≠ 0 := by simpa [funext_iff] using hv
  have hpos : 0 < ∑ i, v i ^ 2 :=
    lt_of_lt_of_le (by positivity)
      (Finset.single_le_sum (f := fun i => v i ^ 2) (fun i _ => sq_nonneg _) (Finset.mem_univ i))
  have hw : (0 : ℝ) < w := Nat.cast_pos.2 (Fin.pos i)
  exact (Real.sqrt_pos.2 (div_pos hpos hw)).ne'

private lemma tendsto_union {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {A B C : ∀ n, Set (Ω n)} (hA : Tendsto (fun n => μ n (A n)) atTop (𝓝 0))
    (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0)) (h : ∀ᶠ n in atTop, C n ⊆ A n ∪ B n) :
    Tendsto (fun n => μ n (C n)) atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using hA.add hB)
    (Eventually.of_forall fun _ => zero_le)
    (h.mono fun n hn => (measure_mono hn).trans (measure_union_le _ _))

/-- The backprop vector is nonzero with probability → 1. -/
private lemma tendsto_bp_zero (hS : Hyp S) (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) :
    Tendsto (fun n => law 1 d n {z | rms (S.bp (S.init p z) 0) = 0}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_rms_row_zero (w := bRow S) (memLp_b S hS 2) (b_pos S hS))
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  refine measure_mono fun z (hz : rms (S.bp (S.init p z) 0) = 0) => ?_
  rw [show S.bp (S.init p z) 0 = fun i => S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) *
    bRow S (rowsOf z i) from funext (bp_row S p hp z), rms_smul] at hz
  exact (mul_eq_zero.1 hz).resolve_left (abs_ne_zero.2 (bp_scale_ne S hS p hn))

/-- The first activation is nonzero with probability → 1. -/
lemma tendsto_phi_zero (hS : Hyp S) (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) :
    Tendsto (fun n => law 1 d n {z | rms (S.φ ∘ S.hInit p z 0) = 0}) atTop (𝓝 0) := by
  have h := tendsto_rms_row_zero (w := fun r => S.φ (hRow S r)) (memLp_phi S hS 2) (phi_pos S hS)
  have e : ∀ {n : ℕ} (z : Par 1 d n → ℝ), S.φ ∘ S.hInit p z 0 = fun i => S.φ (hRow S (rowsOf z i)) :=
    fun z => by
      funext i
      simp [hInit_row S p hp]
  simpa only [e] using h

theorem nonDeg_one : NonDeg 1 := by
  intro d S hS
  have hx : rms S.x ≠ 0 := rms_ne_zero hS.input
  refine ⟨fun l p hp => ?_, fun p hp => tendsto_f0_null S hS p (by simpa [xstar_in_sigma] using hp 0 (by decide))⟩
  have h0 : p (0, .sigma) = 0 := by simpa [xstar_in_sigma] using hp 0 (Fin.zero_le l)
  by_cases hl : l = 0
  · subst hl
    refine tendsto_union (tendsto_f0_null S hS p h0) (tendsto_bp_zero S hS p h0)
      (Eventually.of_forall fun n z hz => ?_)
    replace hz : layerRms (S.grad (S.init p z)) 0 = 0 := hz
    rw [S.layerRms_grad_in hS] at hz
    rcases mul_eq_zero.1 hz with h | h
    · rcases mul_eq_zero.1 h with h | h
      · exact Or.inl (abs_eq_zero.1 h)
      · exact Or.inr h
    · exact absurd h hx
  · have hl1 : l = Fin.last 1 := by
      have := l.isLt
      have := Fin.val_ne_of_ne hl
      exact Fin.ext (by simp at *; omega)
    subst hl1
    refine tendsto_union (tendsto_f0_null S hS p h0) (tendsto_phi_zero S hS p h0)
      (Eventually.of_forall fun n z hz => ?_)
    replace hz : layerRms (S.grad (S.init p z)) (Fin.last 1) = 0 := hz
    rw [S.layerRms_grad_out hS] at hz
    rcases mul_eq_zero.1 hz with h | h
    · exact Or.inl (abs_eq_zero.1 h)
    · exact Or.inr h

theorem changeLower_one : ChangeLower 1 := by
  intro d S hS m hm
  have := m.isLt
  omega

end Facts

end TensorEngine.Soundness
