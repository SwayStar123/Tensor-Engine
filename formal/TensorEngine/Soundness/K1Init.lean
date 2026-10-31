/- Gaussian dot products miss null sets (`stdG_lin_null`, `dot_null`), and the one-hidden-layer network's (k = 1) row
   functions (`hRow`, `bRow`) with their moment and nondegeneracy facts, for the one-step proof (`K1Step`). -/
import TensorEngine.Proofs.Programs.Training.LocPoly
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.GradBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdPi stdG)
open Programs.Training (memLp_of_pow_bound)

/-! ### Gaussian facts -/

section Gauss

/-- A nonzero linear form of N(0, I) has a density, so it misses every null set almost surely. -/
lemma stdG_lin_null {ι : Type*} [Fintype ι] {c : ι → ℝ} (hc : c ≠ 0) {N : Set ℝ} (hN : volume N = 0) :
    stdG ι {r | ∑ b, r b * c b ∈ N} = 0 := by
  obtain ⟨N', hNN', hN'm, hN'0⟩ := exists_measurable_superset_of_null hN
  obtain ⟨b, hb⟩ : ∃ b, c b ≠ 0 := by simpa [funext_iff] using hc
  have hpos : 0 < ∑ b, c b ^ 2 :=
    lt_of_lt_of_le (by positivity)
      (Finset.single_le_sum (f := fun b => c b ^ 2) (fun b _ => sq_nonneg _) (Finset.mem_univ b))
  have hv : (∑ b, c b ^ 2).toNNReal ≠ 0 := by simpa using hpos
  have hmeas : Measurable fun r : ι → ℝ => ∑ b, r b * c b := by fun_prop
  have h : (stdG ι).map (fun r : ι → ℝ => ∑ b, r b * c b) N' = 0 := by
    rw [show (stdG ι).map (fun r : ι → ℝ => ∑ b, r b * c b) =
      gaussianReal 0 (∑ b, c b ^ 2).toNNReal from Programs.Stab.map_sum_gaussian c]
    exact gaussianReal_absolutelyContinuous 0 hv hN'0
  rw [Measure.map_apply hmeas hN'm] at h
  exact measure_mono_null (fun r hr => hNN' hr) h

/-- Given the coefficients, a dot product with an independent N(0, I) vector misses every null set unless the
    coefficients vanish. -/
lemma dot_null {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ'] {ι : Type*}
    [Fintype ι] (a : Ω' → ι → ℝ) (ha : Measurable a) {N : Set ℝ} (hN : volume N = 0) :
    (μ'.prod (stdG ι)) {w | ∑ j, a w.1 j * w.2 j ∈ N} ≤
      (μ'.prod (stdG ι)) {w | ∑ j, a w.1 j ^ 2 = 0} := by
  obtain ⟨N', hNN', hN'm, hN'0⟩ := exists_measurable_superset_of_null hN
  have hA : ∀ j, Measurable fun w : Ω' × (ι → ℝ) => a w.1 j := fun j =>
    (measurable_pi_apply j).comp (ha.comp measurable_fst)
  have hZ : ∀ j, Measurable fun w : Ω' × (ι → ℝ) => w.2 j := fun j =>
    (measurable_pi_apply j).comp measurable_snd
  have hdot : Measurable fun w : Ω' × (ι → ℝ) => ∑ j, a w.1 j * w.2 j :=
    Finset.measurable_sum _ fun j _ => (hA j).mul (hZ j)
  have hS' : MeasurableSet {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'} := hdot hN'm
  have hS0 : MeasurableSet {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j ^ 2 = 0} :=
    measurableSet_eq_fun (Finset.measurable_sum _ fun j _ => (hA j).pow_const 2) measurable_const
  refine (measure_mono (t := {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'}) fun w hw => hNN' hw).trans ?_
  rw [Measure.prod_apply hS', Measure.prod_apply hS0]
  refine lintegral_mono fun u => ?_
  by_cases h : ∑ j, a u j ^ 2 = 0
  · have : Prod.mk u ⁻¹' {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j ^ 2 = 0} = Set.univ := by
      ext
      simp [h]
    rw [this, measure_univ]
    exact prob_le_one
  · have hv : (∑ j, a u j ^ 2).toNNReal ≠ 0 := by
      have : 0 < ∑ j, a u j ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg _) (Ne.symm h)
      simpa using this
    have hmeas : Measurable fun y : ι → ℝ => ∑ j, y j * a u j := by fun_prop
    have h0 : stdG ι (Prod.mk u ⁻¹' {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'}) = 0 := by
      have h1 : (stdG ι).map (fun y : ι → ℝ => ∑ j, y j * a u j) N' = 0 := by
        rw [show (stdG ι).map (fun y : ι → ℝ => ∑ j, y j * a u j) =
          gaussianReal 0 (∑ j, a u j ^ 2).toNNReal from Programs.Stab.map_sum_gaussian (a u)]
        exact gaussianReal_absolutelyContinuous 0 hv hN'0
      rw [Measure.map_apply hmeas hN'm] at h1
      convert h1 using 2
      ext y
      simp [mul_comm]
    rw [h0]
    exact zero_le

end Gauss

/-! ### Moments of row functions -/

section Rows

variable {d : ℕ}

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
  have := stdG_lin_null (hCoef_ne S hS) hN
  rw [Programs.stdG_fin] at this
  simpa only [hRow_eq] using this

/-- The readout entry of a row is nonzero almost surely. -/
lemma vRow_null : stdPi (d + 1) {r | r (Fin.last d) = 0} = 0 := by
  have := stdG_lin_null (c := Pi.single (Fin.last d) (1 : ℝ)) (N := {0})
    (fun h => by simpa using congrFun h (Fin.last d)) (by simp)
  rw [Programs.stdG_fin] at this
  simpa [Pi.single_apply] using this

/-- φ and φ' are Lipschitz and bounded by one constant. -/
lemma phi_bounds (hS : Hyp S) :
    ∃ L : ℝ, 0 ≤ L ∧ (∀ t, |S.φ t| ≤ L * |t|) ∧ ∀ t, |deriv S.φ t| ≤ L := by
  obtain ⟨L, hL⟩ := hS.lip
  exact ⟨L, L.2, S.abs_phi_le hS hL, S.abs_deriv_phi_le hL⟩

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

private lemma hInit_sum (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit p z 0 i = S.c (0, .sigma) * ∑ a, z (.inl (i, a)) * S.x a := by
  rw [S.hInit_zero, hp, Real.rpow_zero, mul_one]

lemma bp_one (p : Coord 1 → ℝ) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.bp (S.init p z) 0 i =
      S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) * z (.inr (.inr i)) *
        deriv S.φ (S.hInit p z 0 i) := rfl

/-- The init first pre-activation is the row function `hRow` of the draw's row. -/
lemma hInit_row (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit p z 0 i = hRow S (rowsOf z i) := by
  rw [hInit_sum S p hp, hRow]
  simp [rowsOf]

end Network

end TensorEngine.Soundness
