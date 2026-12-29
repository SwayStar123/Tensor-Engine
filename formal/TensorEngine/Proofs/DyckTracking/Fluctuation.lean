/- CLT-scale fluctuation on an arbitrary finite parameter cube. -/
import TensorEngine.Proofs.DyckTracking.Family
import TensorEngine.Proofs.Programs.Univ.SubGaussian

open MeasureTheory ProbabilityTheory Set Matrix Real Finset

noncomputable section

namespace TensorEngine.DyckTracking

open Programs Programs.Measurable

local notation "γ" => gaussianReal 0 1

variable {p n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}
variable {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ} {M L η q : ℝ}

/-- Coefficient for the bounded portion of the CLT-scale fluctuation bound. -/
def boundedCost (p r : ℕ) : ℝ :=
  (2^(2*r-1) * 2)^p * (2 * (2*r).factorial * exp (1/2)) * 32^r

/-- Coefficient for the tail portion of the CLT-scale fluctuation bound. -/
def tailCost (p : ℕ) : ℝ := (2^(2-1 : ℕ) * 2)^p * 32

def crossing (P : Matrix (Fin n) (Fin n) ℝ) (G : Fin n → ℝ → Jet p) (η : ℝ) :=
  {e | ∃ x, inside x ∧ η ≤ |fieldAvg P G e (base p) x|}

variable (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2)
include hs hP hd

private lemma bounded_crossing (hn : 0 < n) (h : ∀ i, Family (G i) (D i))
    (hi : ∀ i, Integrable (D i) γ) (hL : 0 < L) (hb : ∀ i y, D i y ≤ L) (hη : 0 < η) (r : ℕ) :
    (stdPi n).real (crossing P G (η/4)) ≤ boundedCost p r * (L^2 / (n * η^2))^r := by
  let c : ℝ := 2 * (2*r).factorial * exp (1/2)
  have HM (a x) (hx : inside x) := projected_mgf hs hP hd hn
    (fun i => (h i).section_meas a x) hL.le (fun i y => ((h i).bound y a x hx).trans (hb i y))
  have H := cube_tail (r := 2*r) (M := c * (2 * L^2 / n)^r)
    (fieldAvg_meas P h) (fieldAvg_primitive P h hi) (fun a x hx =>
      ⟨(HM a x hx).integrable_abs_pow _, (Univ.integral_abs_pow_le (HM a x hx) _).trans_eq (by
        erw [pow_mul, sq_sqrt (show 0 ≤ 2 * L^2 / n by positivity)])⟩) (show 0 < η/4 by positivity)
  refine H.trans_eq ?_
  unfold boundedCost c
  rw [pow_mul, ← mul_assoc, mul_div_assoc, ← div_pow, mul_assoc _ (32^r), ← mul_pow]
  congr 2
  ring

private lemma deviation_square {f : Fin n → ℝ → ℝ} (hi : ∀ i, MemLp (f i) 2 γ) :
    Integrable (fun e => |deviation P f e|^2) (stdPi n) := by
  have hm := (innovation_law hs hP hd).2
  have ht (i) : MeasurePreserving (fun e => (projStd P *ᵥ e) i) (stdPi n) γ :=
    (show MeasurePreserving (fun T => T i) ((stdPi n).map (innovation P)) γ from
      ⟨measurable_coord i, hm i⟩).comp ⟨measurable_innovation P, rfl⟩
  have h : MemLp (deviation P f) 2 (stdPi n) :=
    (memLp_finsetSum univ fun i _ =>
      ((hi i).comp_measurePreserving (ht i)).sub (memLp_const (∫ y, f i y ∂γ))).const_mul _
  simpa only [sq_abs] using h.integrable_sq

private lemma tail_crossing (hn : 0 < n) (h : ∀ i, Family (G i) (D i))
    (hi : ∀ i, MemLp (D i) 2 γ) (hη : 0 < η)
    (hb : ∑ i, ∫ y, D i y ^ 2 ∂γ ≤ n * M) :
    (stdPi n).real (crossing P G (η/4)) ≤ tailCost p * M / (n * η^2) := by
  have hr (a x) (hx : inside x) (i) : MemLp (fun y => G i y a x) 2 γ :=
    (hi i).mono ((h i).section_meas a x).aestronglyMeasurable (Filter.Eventually.of_forall fun y => by
      rw [norm_eq_abs, norm_eq_abs]
      exact ((h i).bound y a x hx).trans (le_abs_self _))
  have he (a x) (hx : inside x) :
      ∫ e, |fieldAvg P G e a x|^2 ∂stdPi n ≤ 2 / (n : ℝ)^2 * (n * M) := by
    simp_rw [sq_abs]
    refine (projected_variance hs hP hd (fun i => (h i).section_meas a x) (hr a x hx)).trans ?_
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    refine le_trans (sum_le_sum fun i _ =>
      integral_mono (hr a x hx i).integrable_sq (hi i).integrable_sq ?_) hb
    intro y
    exact sq_le_sq.mpr (((h i).bound y a x hx).trans (le_abs_self _))
  have H := cube_tail (fieldAvg_meas P h)
    (fieldAvg_primitive P h fun i => (hi i).integrable (by norm_num))
    (fun a x hx => ⟨deviation_square hs hP hd (hr a x hx), he a x hx⟩) (show 0 < η/4 by positivity)
  refine H.trans_eq ?_
  unfold tailCost
  field_simp
  ring

omit hs hP hd in
private lemma high_square (h : ∀ i, Family (G i) (D i)) (hL : 0 < L) (hq : 2 ≤ q)
    (hi : ∀ i, MemLp (D i) (ENNReal.ofReal q) γ)
    (hm : ∑ i, ∫ y, D i y ^ q ∂γ ≤ n * M) {s : Fin n → Set ℝ}
    (ht : ∀ i y, y ∈ s i → L ≤ D i y) :
    ∑ i, ∫ y, ((s i).indicator (D i) y)^2 ∂γ ≤ n * (M / L^(q-2)) := by
  have hq' : 0 ≤ q := by linarith
  rw [← mul_div_assoc]
  refine le_trans ?_ (div_le_div_of_nonneg_right hm (by positivity))
  rw [sum_div]
  refine sum_le_sum fun i _ => ?_
  have hI : Integrable (fun y => D i y ^ q) γ := by
    simpa only [norm_eq_abs, abs_of_nonneg ((h i).nonneg _), ENNReal.toReal_ofReal hq']
      using (hi i).integrable_norm_rpow'
  rw [← integral_div]
  refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => sq_nonneg _)
    (hI.div_const _) (Filter.Eventually.of_forall fun y => ?_)
  dsimp only
  by_cases hy : y ∈ s i
  · rw [indicator_of_mem hy, le_div_iff₀ (by positivity)]
    have hl := ht i y hy
    refine (mul_le_mul_of_nonneg_left (rpow_le_rpow hL.le hl (sub_nonneg.mpr hq)) (sq_nonneg _)).trans_eq ?_
    rw [← Real.rpow_two, ← rpow_add (hL.trans_le hl)]
    ring_nf
  · rw [indicator_of_notMem hy, zero_pow (by decide : 2 ≠ 0)]
    exact div_nonneg (rpow_nonneg ((h i).nonneg _) _) (by positivity)

omit hs hP hd in
private lemma split_field (h : ∀ i, Family (G i) (D i)) (hi : ∀ i, Integrable (D i) γ)
    {s : Fin n → Set ℝ} (hm : ∀ i, MeasurableSet (s i)) (P : Matrix (Fin n) (Fin n) ℝ)
    (e a x) (hx : inside x) :
    fieldAvg P G e a x =
      fieldAvg P (fun i => (s i).indicator (G i)) e a x +
      fieldAvg P (fun i => (s i)ᶜ.indicator (G i)) e a x := by
  unfold fieldAvg deviation
  rw [← mul_add, ← sum_add_distrib]
  refine congrArg (_ * ·) (sum_congr rfl fun i _ => ?_)
  have eq (y : ℝ) : G i y a x = (s i).indicator (G i) y a x + (s i)ᶜ.indicator (G i) y a x := by
    by_cases hy : y ∈ s i <;> simp [hy]
  dsimp only
  rw [sub_add_sub_comm, ← integral_add
    (((h i).indicator (hm i)).integrable ((hi i).indicator (hm i)) a hx)
    (((h i).indicator (hm i).compl).integrable ((hi i).indicator (hm i).compl) a hx)]
  simp_rw [← eq]

/-- Uniform fluctuation on the cube for arbitrary rank, real q ≥ 2 and absolutely continuous parameter sections. -/
theorem projected_cube (hn : 0 < n) (h : ∀ i, Family (G i) (D i))
    (hmeas : ∀ i, Measurable (D i)) (hq : 2 ≤ q) (hi : ∀ i, MemLp (D i) (ENNReal.ofReal q) γ)
    (hm : ∑ i, ∫ y, D i y ^ q ∂γ ≤ n * M) (hη : 0 < η) (hL : 0 < L) (r : ℕ) :
    stdPi n {e | η ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ≤
      ENNReal.ofReal (boundedCost p r * (L^2 / (n * η^2))^r + tailCost p * M / (n * η^2 * L^(q-2))) := by
  let s := fun i => {y | D i y ≤ L}
  let A := fun i => (s i).indicator (G i)
  let B := fun i => (s i)ᶜ.indicator (G i)
  have hs' (i) : MeasurableSet (s i) := measurableSet_le (hmeas i) measurable_const
  have h2 (i) : MemLp (D i) 2 γ := (hi i).mono_exponent (by simpa using ENNReal.ofReal_le_ofReal hq)
  have he (i) : Integrable (D i) γ := (h2 i).integrable (by norm_num)
  have hA := bounded_crossing hs hP hd hn (fun i => (h i).indicator (hs' i))
    (fun i => (he i).indicator (hs' i)) hL (fun i y => by
      by_cases hy : y ∈ s i
      · rw [indicator_of_mem hy]
        exact hy
      · rw [indicator_of_notMem hy]
        exact hL.le) hη r
  have hB := tail_crossing hs hP hd hn (fun i => (h i).indicator (hs' i).compl)
    (fun i => (h2 i).indicator (hs' i).compl) hη
    (high_square h hL hq hi hm fun i y hy => le_of_not_ge hy)
  have : Nonempty {x : Param p // inside x} := ⟨0, inside_zero⟩
  have hsub : {e | η ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ⊆
      crossing P A (η/4) ∪ crossing P B (η/4) := by
    intro e he'
    by_contra hn'
    have hlt : (⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|) ≤ η/2 := by
      apply ciSup_le
      rintro ⟨x, hx⟩
      have ha : |fieldAvg P A e (base p) x| < η/4 := lt_of_not_ge fun h' => hn' (.inl ⟨x, hx, h'⟩)
      have hb : |fieldAvg P B e (base p) x| < η/4 := lt_of_not_ge fun h' => hn' (.inr ⟨x, hx, h'⟩)
      change |fieldAvg P G e (base p) x| ≤ _
      rw [split_field h he hs' P e _ _ hx]
      exact (abs_add_le _ _).trans ((add_le_add ha.le hb.le).trans_eq (by ring))
    exact (not_le_of_gt (half_lt_self hη)) (le_trans he' hlt)
  rw [← ENNReal.ofReal_toReal (measure_ne_top _ _)]
  apply ENNReal.ofReal_le_ofReal
  refine (measureReal_mono hsub).trans ((measureReal_union_le _ _).trans ((add_le_add hA hB).trans_eq ?_))
  ring

/-- Every order at the class-specific floor, with no upper bound on the averaging width. -/
theorem projected_floor (hn : 0 < n) {m : ℕ} (hm : 0 < m) (h : ∀ i, Family (G i) (D i))
    (hmeas : ∀ i, Measurable (D i)) (s : ℕ)
    (hi : ∀ i, MemLp (D i) (4*s+4 : ℕ) γ)
    (hM : ∑ i, ∫ y, D i y ^ (4*s+4) ∂γ ≤ n * M) (hη : 0 < η) :
    stdPi n {e | η * √((m : ℝ) / n) ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ≤
      ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * M / η^2) / m^s) := by
  let L : ℝ := √√(m : ℝ)
  have hl : 0 < L := by
    unfold L
    positivity
  have H := projected_cube hs hP hd hn h hmeas (q := ((4*s+4 : ℕ) : ℝ)) (by
    push_cast
    linarith)
    (fun i => by simpa only [ENNReal.ofReal_natCast] using hi i) (M := M) (by simpa only [Real.rpow_natCast] using hM)
    (show 0 < η * √((m : ℝ) / n) by positivity) hl (2*s)
  refine H.trans (ENNReal.ofReal_le_ofReal ?_)
  have h4 : L^4 = (m : ℝ) := by
    rw [show 4 = 2*2 from rfl, pow_mul, sq_sqrt (by positivity : 0 ≤ √(m : ℝ)), sq_sqrt (by positivity)]
  have he : (n : ℝ) * (η * √((m : ℝ) / n))^2 = η^2 * m := by
    rw [mul_pow, sq_sqrt (by positivity)]
    field_simp
  have hc : L ^ (((4*s+4 : ℕ) : ℝ) - 2) = (m : ℝ)^s * L^2 := by
    rw [show ((4*s+4 : ℕ) : ℝ) - 2 = ((4*s+2 : ℕ) : ℝ) by
      push_cast
      ring,
      rpow_natCast, pow_add, pow_mul, h4]
  rw [he, hc, add_div]
  refine add_le_add (le_of_eq ?_) ?_
  · rw [pow_mul, div_pow, ← pow_mul, show 2*2 = 4 from rfl, h4, mul_pow, ← pow_mul,
      div_pow, mul_pow, ← pow_mul, ← pow_mul, show 2*2 = 4 from rfl]
    field_simp
    ring
  · have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
    have hl1 : 1 ≤ L := one_le_sqrt.mpr (one_le_sqrt.mpr hm1)
    have hM0 : 0 ≤ M := nonneg_of_mul_nonneg_right
      ((sum_nonneg fun i _ => integral_nonneg fun y => pow_nonneg ((h i).nonneg y) _).trans hM)
      (by positivity : (0 : ℝ) < n)
    have ht : 0 ≤ tailCost p := by
      unfold tailCost
      positivity
    refine (div_le_div_of_nonneg_left (mul_nonneg ht hM0) (by positivity : 0 < η^2 * (m : ℝ)^s)
      ?_).trans_eq (by ring)
    exact (le_mul_of_one_le_right (by positivity) (one_le_mul_of_one_le_of_one_le hm1
      (show 1 ≤ L^2 from one_le_pow₀ hl1))).trans_eq (by ring)

end TensorEngine.DyckTracking
