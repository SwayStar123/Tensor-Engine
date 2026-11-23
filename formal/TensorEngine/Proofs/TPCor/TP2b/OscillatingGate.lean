import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.CLT.TwoLayerWitness
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.TPCor.TP2b.Network

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b.OscillatingGate

open Programs

private def step (t : ℝ) : ℝ :=
  if t ≤ 0 then 0 else if t < 1 then t ^ 2 * (3 - 2 * t) else 1

private def cutoff (t : ℝ) : ℝ := step (8 * (t - 1)) * step (4 * (7 / 4 - t))

private def radius (k : ℕ) : ℝ := (1 / 2 : ℝ) ^ k

/-- On the positive dyadic strips the x-derivative oscillates even as the gate vanishes quadratically. -/
def gate (z : ℝ × ℝ) : ℝ :=
  ∑' k : ℕ, cutoff (z.2 / radius k) * radius k ^ 2 * Real.sin (z.1 / radius k ^ 2)

/-- Squaring the positive part removes the corner at zero. -/
private lemma positive_square_deriv (t : ℝ) :
    HasDerivAt (fun x : ℝ => max x 0 ^ 2) (2 * max t 0) t := by
  have hp (x : ℝ) : HasDerivAt (fun y : ℝ => y ^ 2) (2 * x) x := by
    simpa using hasDerivAt_pow 2 x
  rcases lt_trichotomy t 0 with ht | rfl | ht
  · rw [max_eq_right ht.le, mul_zero]
    apply (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [isOpen_Iio.mem_nhds ht] with x hx
    have hx' : x < 0 := hx
    simp [max_eq_right hx'.le]
  · simp only [max_self, mul_zero]
    have hl : HasDerivWithinAt (fun x : ℝ => max x 0 ^ 2) 0 (Set.Iic 0) 0 :=
      (hasDerivAt_const (0 : ℝ) (0 : ℝ)).hasDerivWithinAt.congr_of_mem
        (fun x hx => by simp [max_eq_right (show x ≤ 0 from hx)]) (by simp)
    have hr : HasDerivWithinAt (fun x : ℝ => max x 0 ^ 2) 0 (Set.Ici 0) 0 :=
      (show HasDerivWithinAt (fun x : ℝ => x ^ 2) 0 (Set.Ici 0) 0 by
        simpa using (hp 0).hasDerivWithinAt).congr_of_mem
        (fun x hx => by rw [max_eq_left (show 0 ≤ x from hx)]) (by simp)
    have hu : Set.Iic (0 : ℝ) ∪ Set.Ici 0 = Set.univ := by
      ext x
      simpa only [Set.mem_union, Set.mem_Iic, Set.mem_Ici, Set.mem_univ, iff_true] using
        (le_total x (0 : ℝ))
    have h := hl.union hr
    rw [hu] at h
    exact hasDerivWithinAt_univ.mp h
  · rw [max_eq_left ht.le]
    apply (hp t).congr_of_eventuallyEq
    filter_upwards [isOpen_Ioi.mem_nhds ht] with x hx
    have hx' : 0 < x := hx
    rw [max_eq_left hx'.le]

/-- The two cubic transitions have matching slopes at their endpoints. -/
private lemma step_deriv (t : ℝ) :
    HasDerivAt step (if 0 < t ∧ t < 1 then 6 * t * (1 - t) else 0) t := by
  have he : step = fun x =>
      (max x 0) ^ 2 * (3 - 2 * x) + (max (x - 1) 0) ^ 2 * (1 + 2 * x) := by
    funext x
    by_cases h0 : x ≤ 0
    · simp [step, h0, max_eq_right h0, max_eq_right (show x - 1 ≤ 0 by linarith)]
    by_cases h1 : x < 1
    · simp [step, h0, h1, max_eq_left (le_of_lt (lt_of_not_ge h0)),
        max_eq_right (show x - 1 ≤ 0 by linarith)]
    · simp only [step, if_neg h0, if_neg h1, max_eq_left (show 0 ≤ x by linarith),
        max_eq_left (show 0 ≤ x - 1 by linarith)]
      ring
  have ha : HasDerivAt (fun x : ℝ => 3 - 2 * x) (-2) t := by
    simpa using ((hasDerivAt_id t).const_mul (2 : ℝ)).const_sub 3
  have hb : HasDerivAt (fun x : ℝ => 1 + 2 * x) 2 t := by
    simpa using ((hasDerivAt_id t).const_mul (2 : ℝ)).const_add 1
  have hc : HasDerivAt (fun x : ℝ => (max (x - 1) 0) ^ 2) (2 * max (t - 1) 0) t := by
    simpa [Function.comp_def] using (positive_square_deriv (t - 1)).comp t ((hasDerivAt_id t).sub_const 1)
  rw [he]
  convert ((positive_square_deriv t).mul ha).add (hc.mul hb) using 1
  by_cases h0 : 0 < t
  · by_cases h1 : t < 1
    · rw [if_pos ⟨h0, h1⟩, max_eq_left h0.le, max_eq_right (show t - 1 ≤ 0 by linarith)]
      ring
    · rw [if_neg (fun h => h1 h.2), max_eq_left h0.le,
        max_eq_left (show 0 ≤ t - 1 by linarith)]
      ring
  · rw [if_neg (fun h => h0 h.1), max_eq_right (le_of_not_gt h0),
      max_eq_right (show t - 1 ≤ 0 by linarith [le_of_not_gt h0])]
    ring

/-- The cubic smooth step stays in the unit interval. -/
private lemma step_bounds (t : ℝ) : 0 ≤ step t ∧ step t ≤ 1 := by
  by_cases h0 : t ≤ 0
  · simp [step, h0]
  by_cases h1 : t < 1
  · rw [step, if_neg h0, if_pos h1]
    constructor
    · exact mul_nonneg (sq_nonneg _) (by linarith)
    · nlinarith [mul_nonneg (sq_nonneg (1 - t)) (show 0 ≤ 1 + 2 * t by linarith)]
  · simp [step, h0, h1]

/-- The smooth step has a uniformly bounded derivative. -/
private lemma step_slope_bound (t : ℝ) : ‖deriv step t‖ ≤ 6 := by
  rw [(step_deriv t).deriv]
  split_ifs with h
  · rw [Real.norm_eq_abs, abs_of_nonneg
      (mul_nonneg (mul_nonneg (by norm_num) h.1.le) (sub_nonneg.mpr h.2.le))]
    calc
      6 * t * (1 - t) ≤ 6 * 1 * 1 :=
        mul_le_mul (by linarith [h.2]) (by linarith [h.1]) (by linarith [h.2]) (by norm_num)
      _ = 6 := by norm_num
  · simp

/-- Both cutoff factors are bounded by one. -/
private lemma cutoff_bounds (t : ℝ) : 0 ≤ cutoff t ∧ cutoff t ≤ 1 := by
  have ha := step_bounds (8 * (t - 1))
  have hb := step_bounds (4 * (7 / 4 - t))
  exact ⟨mul_nonneg ha.1 hb.1, (mul_le_mul ha.2 hb.2 hb.1 zero_le_one).trans_eq (one_mul 1)⟩

/-- The cutoff derivative comes from its two cubic ramps. -/
private lemma cutoff_deriv (t : ℝ) :
    HasDerivAt cutoff
      ((deriv step (8 * (t - 1)) * 8) * step (4 * (7 / 4 - t)) +
        step (8 * (t - 1)) * (deriv step (4 * (7 / 4 - t)) * (-4))) t := by
  have ha : HasDerivAt (fun x : ℝ => 8 * (x - 1)) 8 t := by
    simpa using ((hasDerivAt_id t).sub_const 1).const_mul 8
  have hb : HasDerivAt (fun x : ℝ => 4 * (7 / 4 - x)) (-4) t := by
    simpa using ((hasDerivAt_id t).const_sub (7 / 4)).const_mul 4
  have hs (x : ℝ) : HasDerivAt step (deriv step x) x := by
    rw [(step_deriv x).deriv]
    exact step_deriv x
  exact ((hs _).comp t ha).mul ((hs _).comp t hb)

/-- The cutoff has a fixed derivative bound at every scale. -/
private lemma cutoff_slope_bound (t : ℝ) : ‖deriv cutoff t‖ ≤ 72 := by
  rw [(cutoff_deriv t).deriv]
  refine (norm_add_le _ _).trans ?_
  simp only [norm_mul]
  have hs (x : ℝ) : ‖step x‖ ≤ 1 := by
    rw [Real.norm_eq_abs, abs_of_nonneg (step_bounds x).1]
    exact (step_bounds x).2
  calc
    _ ≤ (6 * ‖(8 : ℝ)‖) * 1 + 1 * (6 * ‖(-4 : ℝ)‖) := by
      gcongr <;> first | apply step_slope_bound | apply hs
    _ = 72 := by norm_num [Real.norm_eq_abs]

/-- The closed strips are spaced apart by a fixed fraction of their radii. -/
private def strip (k : ℕ) : Set ℝ := Set.Icc (radius k) (7 / 4 * radius k)

/-- Every strip has positive radius. -/
private lemma radius_pos (k : ℕ) : 0 < radius k := by
  unfold radius
  positivity

/-- Moving to a later strip cannot increase its radius. -/
private lemma radius_le {j k : ℕ} (h : j ≤ k) : radius k ≤ radius j := by
  obtain ⟨l, rfl⟩ := Nat.exists_eq_add_of_le h
  simp only [radius, pow_add]
  exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ (by norm_num) (by norm_num))

/-- A point belongs to at most one closed strip. -/
private lemma strip_unique {j k : ℕ} {m : ℝ} (hj : m ∈ strip j) (hk : m ∈ strip k) : j = k := by
  have exclude {a b : ℕ} (ha : m ∈ strip a) (hb : m ∈ strip b) (hab : a < b) : False := by
    have h := radius_le (Nat.succ_le_of_lt hab)
    have hs : radius (a + 1) = radius a * (1 / 2) := by simp [radius, pow_succ]
    rw [hs] at h
    have h₁ : radius a ≤ m := ha.1
    have h₂ : m ≤ 7 / 4 * radius b := hb.2
    linarith [radius_pos a]
  exact le_antisymm (le_of_not_gt (exclude hk hj)) (le_of_not_gt (exclude hj hk))

/-- One oscillating term of the gate. -/
private def block (k : ℕ) (z : ℝ × ℝ) : ℝ :=
  cutoff (z.2 / radius k) * radius k ^ 2 * Real.sin (z.1 / radius k ^ 2)

/-- Outside the strip the corresponding term vanishes. -/
private lemma block_zero {k : ℕ} {z : ℝ × ℝ} (h : z.2 ∉ strip k) : block k z = 0 := by
  have hr := radius_pos k
  by_cases hl : z.2 < radius k
  · have h₀ : 8 * (z.2 / radius k - 1) ≤ 0 := by
      linarith [(div_lt_iff₀ hr).2 (show z.2 < 1 * radius k by simpa using hl)]
    simp [block, cutoff, step, h₀]
  · have hu : 7 / 4 * radius k < z.2 :=
      lt_of_not_ge (fun hu => h ⟨le_of_not_gt hl, hu⟩)
    have h₀ : 4 * (7 / 4 - z.2 / radius k) ≤ 0 := by
      linarith [(lt_div_iff₀ hr).2 hu]
    simp [block, cutoff, step, h₀]

/-- The sum reduces to the only term that can be nonzero. -/
private lemma gate_eq_block {z : ℝ × ℝ} (k : ℕ)
    (h : ∀ j, j ≠ k → z.2 ∉ strip j) : gate z = block k z := by
  change (∑' j, block j z) = block k z
  exact tsum_eq_single k (fun j hj => block_zero (h j hj))

/-- Where no strip is active the whole gate vanishes. -/
private lemma gate_zero {z : ℝ × ℝ} (h : ∀ j, z.2 ∉ strip j) : gate z = 0 :=
  (gate_eq_block 0 (fun j _ => h j)).trans (block_zero (h 0))

/-- A nonpositive moment lies below every strip. -/
private lemma gate_of_nonpos {z : ℝ × ℝ} (h : z.2 ≤ 0) : gate z = 0 :=
  gate_zero (fun k hk => (not_lt_of_ge (hk.1.trans h)) (radius_pos k))

/-- At a positive moment only finitely many strips can meet a neighborhood. -/
private lemma eventually_strip {z : ℝ × ℝ} (hz : 0 < z.2) :
    ∀ᶠ y in 𝓝 z, ∀ j, y.2 ∈ strip j → z.2 ∈ strip j := by
  have ht : Tendsto radius atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  obtain ⟨N, hN⟩ := eventually_atTop.1 ((tendsto_order.1 ht).2 (z.2 / 4) (by positivity))
  have hn : ∀ᶠ y : ℝ × ℝ in 𝓝 z, z.2 / 2 < y.2 :=
    continuousAt_const.eventually_lt continuous_snd.continuousAt (by linarith)
  have hnear (j : Fin N) : ∀ᶠ y : ℝ × ℝ in 𝓝 z, y.2 ∈ strip j → z.2 ∈ strip j := by
    by_cases hj : z.2 ∈ strip j
    · exact Filter.Eventually.of_forall (fun _ _ => hj)
    · have hclosed : IsClosed {y : ℝ × ℝ | y.2 ∈ strip j} := isClosed_Icc.preimage continuous_snd
      filter_upwards [hclosed.isOpen_compl.mem_nhds hj] with y hy hy'
      exact (hy hy').elim
  filter_upwards [hn, Filter.eventually_all.2 hnear] with y hy hnear' j hj
  by_cases h : j < N
  · exact hnear' ⟨j, h⟩ hj
  · have htop : y.2 ≤ 7 / 4 * radius j := hj.2
    linarith [hN j (le_of_not_gt h)]

/-- The gate vanishes quadratically at the strip accumulation line. -/
private lemma gate_bound (z : ℝ × ℝ) : ‖gate z‖ ≤ ‖z.2‖ ^ 2 := by
  by_cases h : ∃ k, z.2 ∈ strip k
  · obtain ⟨k, hk⟩ := h
    rw [gate_eq_block k (fun j hj hz => hj (strip_unique hz hk)), block]
    have hc := cutoff_bounds (z.2 / radius k)
    have hr : radius k ≤ z.2 := hk.1
    have hr' := radius_pos k
    simp only [norm_mul, norm_pow, Real.norm_eq_abs]
    rw [abs_of_nonneg hc.1, abs_of_nonneg hr'.le, abs_of_nonneg (hr'.le.trans hr)]
    calc
      _ ≤ 1 * z.2 ^ 2 * 1 := by
        gcongr <;> first | exact hc.2 | exact hr | exact Real.abs_sin_le_one _ | positivity
      _ = z.2 ^ 2 := by ring
  · rw [gate_zero (fun j hj => h ⟨j, hj⟩), norm_zero]
    exact sq_nonneg _

/-- The derivative at the accumulation line is zero. -/
private lemma gate_deriv_zero {z : ℝ × ℝ} (hz : z.2 = 0) :
    HasFDerivAt gate (0 : ℝ × ℝ →L[ℝ] ℝ) z := by
  rw [hasFDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro c hc
  have he : ∀ᶠ y : ℝ × ℝ in 𝓝 z, ‖y - z‖ < c :=
    ((continuous_id.sub continuous_const).norm.continuousAt.eventually_lt continuousAt_const)
      (by simpa using hc)
  filter_upwards [he] with y hy
  have hm : ‖y.2‖ ≤ ‖y - z‖ := by
    simpa [hz] using (norm_snd_le (y - z))
  simp only [gate_of_nonpos (z := z) (show z.2 ≤ 0 by rw [hz]),
    ContinuousLinearMap.zero_apply, sub_zero]
  calc
    ‖gate y‖ ≤ ‖y.2‖ ^ 2 := gate_bound y
    _ ≤ ‖y - z‖ ^ 2 := by gcongr
    _ ≤ c * ‖y - z‖ := by
      rw [pow_two]
      exact mul_le_mul_of_nonneg_right hy.le (norm_nonneg _)

/-- Differentiating on a strip cancels the reciprocal frequency in the first coordinate. -/
private lemma block_deriv (k : ℕ) (z : ℝ × ℝ) :
    HasFDerivAt (block k)
      ((cutoff (z.2 / radius k) * Real.cos (z.1 / radius k ^ 2)) •
          ContinuousLinearMap.fst ℝ ℝ ℝ +
        (deriv cutoff (z.2 / radius k) * radius k * Real.sin (z.1 / radius k ^ 2)) •
          ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have ha (x : ℝ) : HasDerivAt cutoff (deriv cutoff x) x := by
    rw [(cutoff_deriv x).deriv]
    exact cutoff_deriv x
  have h₁ := ((ha _).comp z.2 ((hasDerivAt_id z.2).div_const (radius k))).mul_const (radius k ^ 2)
  have h₂ := (Real.hasDerivAt_sin (z.1 / radius k ^ 2)).comp z.1
    ((hasDerivAt_id z.1).div_const (radius k ^ 2))
  have hh := (h₁.comp_hasFDerivAt z (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt).mul
    (h₂.comp_hasFDerivAt z (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt)
  refine (hh.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => rfl)).congr_fderiv ?_
  refine ContinuousLinearMap.ext fun v => ?_
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_eq_mul, id_eq, one_div,
    Function.comp_apply]
  field_simp [ne_of_gt (radius_pos k)]
  <;> ring

/-- Each individual strip derivative has the same operator-norm bound. -/
private lemma block_deriv_bound (k : ℕ) (z : ℝ × ℝ) : ‖fderiv ℝ (block k) z‖ ≤ 73 := by
  rw [(block_deriv k z).fderiv]
  apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
  intro v
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_eq_mul]
  have hc := cutoff_bounds (z.2 / radius k)
  have hr : ‖radius k‖ ≤ 1 := by
    rw [Real.norm_eq_abs, abs_of_pos (radius_pos k)]
    simpa [radius] using (radius_le (Nat.zero_le k))
  have hf : ‖v.1‖ ≤ ‖v‖ := norm_fst_le v
  have hs : ‖v.2‖ ≤ ‖v‖ := norm_snd_le v
  refine (norm_add_le _ _).trans ?_
  simp only [norm_mul]
  calc
    _ ≤ (1 * 1) * ‖v‖ + (72 * 1 * 1) * ‖v‖ := by
      have hcut : ‖cutoff (z.2 / radius k)‖ ≤ 1 := by
        simpa [Real.norm_eq_abs, abs_of_nonneg hc.1] using hc.2
      have hcos : ‖Real.cos (z.1 / radius k ^ 2)‖ ≤ 1 := by
        simpa only [Real.norm_eq_abs] using Real.abs_cos_le_one (z.1 / radius k ^ 2)
      have hsin : ‖Real.sin (z.1 / radius k ^ 2)‖ ≤ 1 := by
        simpa only [Real.norm_eq_abs] using Real.abs_sin_le_one (z.1 / radius k ^ 2)
      gcongr <;> first | assumption | exact cutoff_slope_bound _ | positivity
    _ = 73 * ‖v‖ := by ring

theorem bounded_first_derivative :
    Differentiable ℝ gate ∧ (∃ C : ℝ, ∀ z, ‖fderiv ℝ gate z‖ ≤ C) ∧ ∃ K, LipschitzWith K gate := by
  have h (z : ℝ × ℝ) : DifferentiableAt ℝ gate z ∧ ‖fderiv ℝ gate z‖ ≤ 73 := by
    rcases lt_trichotomy z.2 0 with hz | hz | hz
    · have he : gate =ᶠ[𝓝 z] fun _ => (0 : ℝ) := by
        filter_upwards [continuous_snd.continuousAt.eventually_lt continuousAt_const hz] with y hy
        exact gate_of_nonpos hy.le
      have hd := (hasFDerivAt_const (𝕜 := ℝ) (0 : ℝ) z).congr_of_eventuallyEq he
      refine ⟨hd.differentiableAt, ?_⟩
      rw [hd.fderiv, norm_zero]
      norm_num
    · have hd := gate_deriv_zero hz
      refine ⟨hd.differentiableAt, ?_⟩
      rw [hd.fderiv, norm_zero]
      norm_num
    · by_cases hk : ∃ k, z.2 ∈ strip k
      · obtain ⟨k, hk⟩ := hk
        have he : gate =ᶠ[𝓝 z] block k := by
          filter_upwards [eventually_strip hz] with y hy
          exact gate_eq_block k (fun j hj hj' => hj (strip_unique (hy j hj') hk))
        have hb := block_deriv k z
        have hd := hb.congr_of_eventuallyEq he
        refine ⟨hd.differentiableAt, ?_⟩
        rw [hd.fderiv, ← hb.fderiv]
        exact block_deriv_bound k z
      · have he : gate =ᶠ[𝓝 z] fun _ => (0 : ℝ) := by
          filter_upwards [eventually_strip hz] with y hy
          exact gate_zero (fun j hj => hk ⟨j, hy j hj⟩)
        have hd := (hasFDerivAt_const (𝕜 := ℝ) (0 : ℝ) z).congr_of_eventuallyEq he
        refine ⟨hd.differentiableAt, ?_⟩
        rw [hd.fderiv, norm_zero]
        norm_num
  refine ⟨fun z => (h z).1, ⟨73, fun z => (h z).2⟩, ⟨73, ?_⟩⟩
  exact lipschitzWith_of_nnnorm_fderiv_le (fun z => (h z).1) (fun z => (h z).2)

abbrev Index (n : ℕ) := Parameters 1 2 0 0 n

/-- Independent scalar embeddings, the mean of the second, and a fresh trainable readout. -/
def network : Network 1 2 2 0 0 0 :=
  oneMomentNetwork id (fun z => z 1) (fun m z => gate (z 0, m 0))

def kernel (n : ℕ) (w : Index n → ℝ) : ℝ :=
  initNTK network w (fun _ _ => 1) (fun _ _ => 1)

/-- The first embedding supplies the oscillatory coordinate. -/
private def zIndex {n : ℕ} (i : Fin n) : Index n := .inl (0, i, 0)

/-- The second embedding supplies the row used by the Moment. -/
private def hIndex {n : ℕ} (i : Fin n) : Index n := .inl (1, i, 0)

/-- The last block supplies the independent readout. -/
private def vIndex {n : ℕ} (i : Fin n) : Index n := .inr (.inr (.inr i))

/-- The only Moment is the empirical mean of the second embedding. -/
private def gateMean {n : ℕ} (w : Index n → ℝ) : ℝ :=
  (∑ i : Fin n, w (hIndex i)) / n

/-- At the unit inputs both embedding scales are one. -/
private lemma unit_output {n : ℕ} (w : Index n → ℝ) :
    output network w (fun _ _ => 1) =
      (∑ i : Fin n, w (vIndex i) * gate (w (zIndex i), gateMean w)) / Real.sqrt n := by
  have hrow (i : Fin n) (a : Fin 2) :
      (bodyDraw network w (fun _ _ => 1)).1 i a = w (.inl (a, i, 0)) := by
    change Fin.append
      (fun b : Fin 2 => Training.hid (fun l j => w (.inl (b, l, j))) (fun _ => 1) i)
      (fun b : Fin 0 => w (.inr (.inr (.inl (b, i))))) (Fin.castAdd 0 a) = _
    rw [Fin.append_left]
    simp [Training.hid, Ops.linear_apply, Fin.sum_univ_one]
  let q := bodyDraw network w (fun _ _ => 1)
  let c : Fin 0 → ℝ := Fin.elim0
  have hm : network.body.momentAt 0 c q 0 = gateMean w := by
    unfold Programs.NoRank.Initial.Program.momentAt
    rw [IV.momV, dif_pos (Nat.le_refl 0)]
    unfold gateMean
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    change Fin.append (q.1 i) (network.body.rows 0 c q i) (Fin.castAdd 0 (1 : Fin 2)) = w (hIndex i)
    rw [Fin.append_left]
    exact hrow i 1
  have hf (i : Fin n) : feature network w (fun _ _ => 1) i = gate (w (zIndex i), gateMean w) := by
    change gate (Fin.append (q.1 i) (network.body.rows 0 c q i) (Fin.castAdd 0 (0 : Fin 2)),
      Fin.append c (fun b : Fin 1 => network.body.momentAt 0 c q b) (Fin.natAdd 0 (0 : Fin 1))) = _
    have h0 : q.1 i 0 = w (zIndex i) := hrow i 0
    rw [Fin.append_left, Fin.append_right, h0]
    exact congrArg (fun m => gate (w (zIndex i), m)) hm
  unfold output CLT.readout
  congr 1
  exact Finset.sum_congr rfl fun i _ => congrArg (w (vIndex i) * ·) (hf i)

/-- Scaling the mean by the square root of the width gives a standard normal. -/
private def normalizedMean {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  (∑ i, u i) / Real.sqrt n

/-- The squared coefficients of the normalized mean sum to one. -/
private lemma normalizedMean_law {n : ℕ} (hn : 0 < n) :
    (stdG (Fin n)).map normalizedMean = gaussianReal 0 1 := by
  let c : ℝ := (Real.sqrt n)⁻¹
  have hs : Real.sqrt (n : ℝ) ^ 2 = n := Real.sq_sqrt (by positivity)
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hc : (∑ _ : Fin n, c ^ 2) = 1 := by
    simp [c, inv_pow, hs, hnR, nsmul_eq_mul]
  have h := Stab.map_sum_gaussian (fun _ : Fin n => c)
  rw [hc] at h
  have e : normalizedMean = fun u : Fin n → ℝ => ∑ x, u x * (Real.sqrt n)⁻¹ := by
    funext u
    simp [normalizedMean, div_eq_mul_inv, Finset.sum_mul]
  rw [e]
  simpa only [stdG, Real.toNNReal_one, c] using h

/-- The strict negative half of the centred Gaussian carries half its mass. -/
private lemma gaussian_negative_half : gaussianReal 0 1 (Set.Iio 0) = 1 / 2 := by
  let μ := gaussianReal 0 1
  have hneg : μ (Set.Iio 0) = μ (Set.Ioi 0) := by
    have hm : μ.map (fun x : ℝ => -x) = μ := by simp [μ, gaussianReal_map_neg]
    calc
      μ (Set.Iio 0) = (μ.map (fun x : ℝ => -x)) (Set.Iio 0) := by rw [hm]
      _ = μ ((fun x : ℝ => -x) ⁻¹' Set.Iio 0) := Measure.map_apply measurable_neg measurableSet_Iio
      _ = μ (Set.Ioi 0) := by
        congr 1
        ext x
        simp only [Set.mem_preimage, Set.mem_Iio, Set.mem_Ioi, neg_lt_zero]
  have hzero : μ ({0} : Set ℝ) = 0 := by
    exact (gaussianReal_absolutelyContinuous 0 (by norm_num : (1 : NNReal) ≠ 0)) (by simp)
  have hdisj : Disjoint (Set.Iio (0 : ℝ)) (Set.Ioi 0) :=
    Set.disjoint_left.2 fun _ (hx : _ < (0 : ℝ)) (hy : (0 : ℝ) < _) => lt_asymm hx hy
  have hcover : Set.Iio (0 : ℝ) ∪ Set.Ioi 0 = ({0} : Set ℝ)ᶜ := by
    ext x
    simp only [Set.mem_union, Set.mem_Iio, Set.mem_Ioi, Set.mem_compl_iff, Set.mem_singleton_iff]
    exact ⟨fun h => h.elim ne_of_lt ne_of_gt, lt_or_gt_of_ne⟩
  have hsum : μ (Set.Iio 0) + μ (Set.Ioi 0) = 1 := by
    rw [← measure_union hdisj measurableSet_Ioi, hcover,
      measure_compl (measurableSet_singleton 0) (measure_ne_top _ _), hzero, measure_univ, tsub_zero]
  rw [← hneg] at hsum
  have hreal := congrArg ENNReal.toReal hsum
  rw [ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _), ENNReal.toReal_one] at hreal
  change μ (Set.Iio 0) = 1 / 2
  apply (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (by finiteness)).mp
  norm_num [ENNReal.toReal_div] <;> linarith

theorem negative_half_zero (n : ℕ) (hn : 0 < n) :
    (1 / 2 : ENNReal) ≤ stdG (Index n) {w | kernel n w = 0} := by
  have hi : Function.Injective (hIndex : Fin n → Index n) := by
    intro i j h
    exact congrArg (fun x : Fin 2 × Fin n × Fin 1 => x.2.1) (Sum.inl.inj h)
  let F : (Index n → ℝ) → ℝ := fun w => normalizedMean (fun i => w (hIndex i))
  have hm : Measurable (normalizedMean (n := n)) := by
    unfold normalizedMean
    fun_prop
  have hproj : Measurable (fun (w : Index n → ℝ) (i : Fin n) => w (hIndex i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (hIndex i)
  have hF : (stdG (Index n)).map F = gaussianReal 0 1 := by
    change (stdG (Index n)).map (normalizedMean ∘ (fun w i => w (hIndex i))) = _
    rw [← Measure.map_map hm hproj, stdG_map_comp hi, normalizedMean_law hn]
  have hmeas : Measurable F := hm.comp hproj
  rw [← gaussian_negative_half, ← hF, Measure.map_apply hmeas measurableSet_Iio]
  apply measure_mono
  intro w hw
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.mpr hn)
  have hw' : F w < 0 := hw
  have ht : (∑ i : Fin n, w (hIndex i)) < 0 := by
    by_contra h
    exact absurd hw' (not_lt.2 (div_nonneg (not_lt.1 h) hs.le))
  have hmean : gateMean w < 0 := div_neg_of_neg_of_pos ht (Nat.cast_pos.mpr hn)
  have hcm : Continuous (gateMean (n := n)) := by
    unfold gateMean
    fun_prop
  have he : (fun u => output network u (fun _ _ => 1)) =ᶠ[𝓝 w] fun _ => (0 : ℝ) := by
    filter_upwards [hcm.continuousAt.eventually_lt continuousAt_const hmean] with u hu
    rw [unit_output]
    have hg (i : Fin n) : gate (u (zIndex i), gateMean u) = 0 :=
      gate_of_nonpos (z := (u (zIndex i), gateMean u)) hu.le
    simp only [hg, mul_zero, Finset.sum_const_zero, zero_div]
  have hd := (hasFDerivAt_const (𝕜 := ℝ) (0 : ℝ) w).congr_of_eventuallyEq he
  simp [kernel, initNTK, direction, NTK.gradient, hd.fderiv]

def plateauMass : ENNReal :=
  gaussianReal 0 1 (Set.Ioo (9 / 8 : ℝ) (3 / 2)) / 48

/-- Inside the open plateau the cutoff is identically one. -/
private lemma gate_on_plateau (k : ℕ) (z : ℝ × ℝ)
    (hz : z.2 / radius k ∈ Set.Ioo (9 / 8 : ℝ) (3 / 2)) :
    gate z = radius k ^ 2 * Real.sin (z.1 / radius k ^ 2) := by
  have hr := radius_pos k
  have hl : (9 / 8 : ℝ) < z.2 / radius k := hz.1
  have hu : z.2 / radius k < (3 / 2 : ℝ) := hz.2
  have h1 : 1 ≤ z.2 / radius k := by linarith
  have hs : z.2 ∈ strip k :=
    ⟨by simpa only [one_mul] using (le_div_iff₀ hr).mp h1, (div_le_iff₀ hr).mp (by linarith)⟩
  have h₁ : 1 ≤ 8 * (z.2 / radius k - 1) := by linarith
  have h₂ : 1 ≤ 4 * (7 / 4 - z.2 / radius k) := by linarith
  have hcut : cutoff (z.2 / radius k) = 1 := by
    unfold cutoff step
    rw [if_neg (by linarith : ¬8 * (z.2 / radius k - 1) ≤ 0), if_neg (not_lt_of_ge h₁),
      if_neg (by linarith : ¬4 * (7 / 4 - z.2 / radius k) ≤ 0), if_neg (not_lt_of_ge h₂)] <;> norm_num
  rw [gate_eq_block k (fun j hj hj' => hj (strip_unique hj' hs)), block, hcut, one_mul]

/-- The raw parameters in the first embedding are distinct. -/
private lemma zIndex_injective (n : ℕ) : Function.Injective (zIndex : Fin n → Index n) := by
  intro i j h
  exact congrArg (fun x : Fin 2 × Fin n × Fin 1 => x.2.1) (Sum.inl.inj h)

/-- The derivative in a first-embedding coordinate uses only the corresponding readout. -/
private lemma plateau_direction {n : ℕ} (k : ℕ) (w : Index n → ℝ)
    (hw : gateMean w / radius k ∈ Set.Ioo (9 / 8 : ℝ) (3 / 2)) (i : Fin n) :
    direction network w (fun _ _ => 1) (zIndex i) =
      w (vIndex i) * Real.cos (w (zIndex i) / radius k ^ 2) / Real.sqrt n := by
  let r := radius k ^ 2
  let Z (j : Fin n) : (Index n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (zIndex j)
  let V (j : Fin n) : (Index n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (vIndex j)
  let D (j : Fin n) : (Index n → ℝ) →L[ℝ] ℝ :=
    (V j w * Real.cos (Z j w / r)) • Z j + (r * Real.sin (Z j w / r)) • V j
  have hs (x : ℝ) :
      HasDerivAt (fun y : ℝ => r * Real.sin (y / r)) (Real.cos (x / r)) x := by
    have hr : r ≠ 0 := pow_ne_zero _ (radius_pos k).ne'
    apply (((Real.hasDerivAt_sin (x / r)).comp x ((hasDerivAt_id x).div_const r)).const_mul r).congr_deriv
    simp only [one_div]
    field_simp [hr] <;> ring
  have hd (j : Fin n) :
      HasFDerivAt (fun u : Index n → ℝ => u (vIndex j) * (r * Real.sin (u (zIndex j) / r))) (D j) w := by
    have h := (V j).hasFDerivAt.mul ((hs (Z j w)).comp_hasFDerivAt w (Z j).hasFDerivAt)
    refine h.congr_fderiv ?_
    refine ContinuousLinearMap.ext fun u => ?_
    simp only [D, V, Z, ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
      ContinuousLinearMap.proj_apply, smul_eq_mul, Function.comp_apply]
    ring
  have hsum : HasFDerivAt
      (fun u => ∑ j : Fin n, u (vIndex j) * (r * Real.sin (u (zIndex j) / r))) (∑ j, D j) w := by
    exact HasFDerivAt.fun_sum (u := Finset.univ) (fun j _ => hd j)
  have hscaled : HasFDerivAt
      (fun u => (∑ j : Fin n, u (vIndex j) * (r * Real.sin (u (zIndex j) / r))) / Real.sqrt n)
      ((Real.sqrt n)⁻¹ • ∑ j, D j) w := by
    refine (hsum.const_smul (Real.sqrt n)⁻¹).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun u => ?_)
    simp only [Pi.smul_apply, smul_eq_mul, div_eq_inv_mul]
  have hcm : Continuous (fun u : Index n → ℝ => gateMean u / radius k) := by
    unfold gateMean
    fun_prop
  have he : (fun u => output network u (fun _ _ => 1)) =ᶠ[𝓝 w]
      fun u => (∑ j : Fin n, u (vIndex j) * (r * Real.sin (u (zIndex j) / r))) / Real.sqrt n := by
    have hp : ∀ᶠ u in 𝓝 w, gateMean u / radius k ∈ Set.Ioo (9 / 8 : ℝ) (3 / 2) :=
      hcm.continuousAt.eventually (isOpen_Ioo.mem_nhds hw)
    filter_upwards [hp] with u hu
    rw [unit_output]
    congr 1
    exact Finset.sum_congr rfl fun j _ => congrArg (u (vIndex j) * ·)
      (gate_on_plateau k (u (zIndex j), gateMean u) hu)
  have hder := hscaled.congr_of_eventuallyEq he
  have hv (j : Fin n) : vIndex j ≠ zIndex i := by simp [vIndex, zIndex]
  have hD (j : Fin n) :
      D j (Pi.single (zIndex i) 1) =
        if j = i then w (vIndex i) * Real.cos (w (zIndex i) / r) else 0 := by
    by_cases hj : j = i
    · subst j
      simp [D, Z, V, hv, Ne.symm (hv i)]
    · have hne : zIndex j ≠ zIndex i := fun h => hj (zIndex_injective n h)
      simp [D, Z, V, hv, Ne.symm (hv j), hj, hne, Ne.symm hne]
  change fderiv ℝ (fun u => output network u (fun _ _ => 1)) w (Pi.single (zIndex i) 1) = _
  rw [hder.fderiv]
  simp only [ContinuousLinearMap.smul_apply, ContinuousLinearMap.sum_apply, smul_eq_mul, hD]
  simp [r, div_eq_mul_inv, mul_comm]

/-- The first-embedding term in the kernel, expressed in its two independent Gaussian blocks. -/
private def plateauScore {n : ℕ} (r : ℝ) (u : (Fin n ⊕ Fin n) → ℝ) : ℝ :=
  (∑ i : Fin n, (u (.inr i)) ^ 2 * Real.cos (u (.inl i) / r ^ 2) ^ 2) / n

/-- The remaining kernel terms are squares and only increase the plateau score. -/
private lemma plateauScore_le_kernel {n : ℕ} (k : ℕ) (w : Index n → ℝ)
    (hw : gateMean w / radius k ∈ Set.Ioo (9 / 8 : ℝ) (3 / 2)) :
    plateauScore (radius k) ((fun a => w (Sum.elim zIndex vIndex a))) ≤ kernel n w := by
  unfold kernel initNTK
  let d := fun j : Index n => direction network w (fun _ _ => 1) j
  change _ ≤ ∑ j, d j * d j
  have hd : (∑ i : Fin n, d (zIndex i) ^ 2) =
      plateauScore (radius k) ((fun a => w (Sum.elim zIndex vIndex a))) := by
    unfold plateauScore
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show d (zIndex i) = _ from plateau_direction k w hw i, div_pow, mul_pow,
      Real.sq_sqrt (Nat.cast_nonneg n)]
    rfl
  rw [← hd]
  simp_rw [pow_two]
  let e : Fin n ↪ Index n := ⟨zIndex, zIndex_injective n⟩
  calc
    (∑ i : Fin n, d (zIndex i) * d (zIndex i)) =
        ∑ j ∈ Finset.univ.map e, d j * d j := by rw [Finset.sum_map] <;> rfl
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
      (fun j _ _ => mul_self_nonneg (d j))

/-- Integrating a function of one coordinate only sees the standard Gaussian. -/
private lemma integral_coord {A : Type*} [Fintype A] (a : A) {g : ℝ → ℝ} (hg : Measurable g) :
    ∫ u, g (u a) ∂stdG A = ∫ x, g x ∂gaussianReal 0 1 := by
  rw [← map_coord a, integral_map (measurable_pi_apply a).aemeasurable hg.aestronglyMeasurable]

/-- A standard Gaussian retains at least half its squared cosine at any frequency. -/
private lemma gaussian_cos_sq_lower (t : ℝ) :
    (1 / 2 : ℝ) ≤ ∫ x, Real.cos (t * x) ^ 2 ∂gaussianReal 0 1 := by
  have hcos : Integrable (fun x : ℝ => Real.cos ((2 * t) * x)) (gaussianReal 0 1) :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop)
      (ae_of_all _ fun x => by simpa [Real.norm_eq_abs] using Real.abs_cos_le_one ((2 * t) * x))
  have heq (x : ℝ) :
      Real.cos (t * x) ^ 2 = (1 + Real.cos ((2 * t) * x)) / 2 := by
    rw [show (2 * t) * x = 2 * (t * x) by ring, Real.cos_two_mul]
    nlinarith [Real.sin_sq_add_cos_sq (t * x)]
  have havg : (∫ x, Real.cos ((2 * t) * x) ∂gaussianReal 0 1) =
      Real.exp (-((1 : NNReal) : ℝ) * (2 * t) ^ 2 / 2) :=
    CLT.gaussAvg_cos_mul (2 * t) 1
  simp_rw [heq]
  rw [integral_div, integral_add (integrable_const _) hcos,
    show (∫ _ : ℝ, (1 : ℝ) ∂gaussianReal 0 1) = 1 by simp, havg]
  linarith [Real.exp_pos (-((1 : NNReal) : ℝ) * (2 * t) ^ 2 / 2)]

/-- The Gaussian embedding contribution exceeds a quarter with uniform probability. -/
private lemma plateauScore_mass {n : ℕ} (hn : 0 < n) (r : ℝ) :
    (1 / 48 : ENNReal) ≤ stdG (Fin n ⊕ Fin n) {u | 1 / 4 ≤ plateauScore r u} := by
  let μ := stdG (Fin n ⊕ Fin n)
  let A : Set ((Fin n ⊕ Fin n) → ℝ) := {u | 1 / 4 ≤ plateauScore r u}
  let X (i : Fin n) (u : (Fin n ⊕ Fin n) → ℝ) := u (.inr i) ^ 2
  let C (i : Fin n) (u : (Fin n ⊕ Fin n) → ℝ) := Real.cos (u (.inl i) / r ^ 2) ^ 2
  let Q (u : (Fin n ⊕ Fin n) → ℝ) : ℝ := (∑ i : Fin n, u (.inr i) ^ 4) / n
  have hnR : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hA : MeasurableSet A := by
    apply measurableSet_le measurable_const
    unfold plateauScore
    fun_prop
  have hC (i : Fin n) (u : (Fin n ⊕ Fin n) → ℝ) : C i u ≤ 1 := by
    dsimp [C]
    nlinarith [Real.sin_sq_add_cos_sq (u (.inl i) / r ^ 2), sq_nonneg (Real.sin (u (.inl i) / r ^ 2))]
  have hpow (i : Fin n) (j : ℕ) (hj : j ≤ 4) :
      Integrable (fun u : (Fin n ⊕ Fin n) → ℝ => u (.inr i) ^ j) μ := by
    have hi := (memLp_id_gaussianReal (μ := 0) (v := 1) 4).comp_measurePreserving
      (measurePreserving_eval (fun _ : Fin n ⊕ Fin n => gaussianReal 0 1) (.inr i))
    exact Rate.integrable_pow_of_memLp_four hi hj
  have hiX (i : Fin n) : Integrable (X i) μ := hpow i 2 (by norm_num)
  have hCm (i : Fin n) : Measurable (C i) :=
    (Real.measurable_cos.comp ((measurable_pi_apply (Sum.inl i)).div_const _)).pow_const 2
  have hiC (i : Fin n) : Integrable (C i) μ :=
    (integrable_const (1 : ℝ)).mono' (hCm i).aestronglyMeasurable (ae_of_all _ fun u => by
        dsimp [C]
        rw [abs_of_nonneg (sq_nonneg _)]
        exact hC i u)
  have hiTerm (i : Fin n) : Integrable (fun u => X i u * C i u) μ := by
    apply (hiX i).mono' (((measurable_pi_apply (Sum.inr i)).pow_const 2).mul (hCm i)).aestronglyMeasurable
    exact ae_of_all _ fun u => by
      dsimp [X, C]
      rw [abs_of_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _))]
      exact mul_le_of_le_one_right (sq_nonneg _) (hC i u)
  have hI : iIndepFun (fun j (u : (Fin n ⊕ Fin n) → ℝ) => u j) μ :=
    iIndepFun_pi (X := fun _ (x : ℝ) => x) (fun _ => aemeasurable_id)
  have hterm (i : Fin n) : (1 / 2 : ℝ) ≤ ∫ u, X i u * C i u ∂μ := by
    have hind : IndepFun (X i) (C i) μ := by
      change IndepFun ((fun x : ℝ => x ^ 2) ∘ (fun u : Fin n ⊕ Fin n → ℝ => u (Sum.inr i)))
        ((fun x : ℝ => Real.cos (x / r ^ 2) ^ 2) ∘ (fun u : Fin n ⊕ Fin n → ℝ => u (Sum.inl i))) μ
      exact (hI.indepFun (show (Sum.inr i : Fin n ⊕ Fin n) ≠ Sum.inl i by simp)).comp
        (measurable_id.pow_const 2)
        ((Real.measurable_cos.comp (measurable_id.div_const _)).pow_const 2)
    have hx : (∫ u, X i u ∂μ) = 1 := by
      have h := integral_coord (A := Fin n ⊕ Fin n) (Sum.inr i) (g := fun x : ℝ => x ^ 2)
        (by fun_prop)
      rw [integral_sq_gaussianReal_zero] at h
      exact h.trans NNReal.coe_one
    have hc : (1 / 2 : ℝ) ≤ ∫ u, C i u ∂μ := by
      refine (gaussian_cos_sq_lower (r ^ 2)⁻¹).trans_eq (Eq.trans ?_ (integral_coord
        (A := Fin n ⊕ Fin n) (Sum.inl i) (g := fun x : ℝ => Real.cos (x / r ^ 2) ^ 2)
        ((Real.measurable_cos.comp (measurable_id.div_const _)).pow_const 2)).symm)
      simp only [div_eq_inv_mul]
    calc
      (1 / 2 : ℝ) ≤ (∫ u, X i u ∂μ) * ∫ u, C i u ∂μ := by
        rw [hx, one_mul]
        exact hc
      _ = ∫ u, X i u * C i u ∂μ :=
        (hind.integral_mul_eq_mul_integral (hiX i).aestronglyMeasurable
          (hiC i).aestronglyMeasurable).symm
  have hYInt : Integrable (plateauScore (n := n) r) μ :=
    (integrable_finsetSum _ (fun i _ => hiTerm i)).div_const _
  have hYMean : (1 / 2 : ℝ) ≤ ∫ u, plateauScore r u ∂μ := by
    change (1 / 2 : ℝ) ≤ ∫ u, (∑ i : Fin n, X i u * C i u) / n ∂μ
    rw [integral_div, integral_finsetSum _ (fun i _ => hiTerm i)]
    apply (le_div_iff₀ hnR).2
    calc
      (1 / 2 : ℝ) * n = ∑ _ : Fin n, (1 / 2 : ℝ) := by simp [nsmul_eq_mul, mul_comm]
      _ ≤ _ := Finset.sum_le_sum fun i _ => hterm i
  have hQInt : Integrable Q μ := (integrable_finsetSum _ (fun i _ => hpow i 4 le_rfl)).div_const _
  have hQMean : (∫ u, Q u ∂μ) = 3 := by
    unfold Q
    rw [integral_div, integral_finsetSum _ (fun i _ => hpow i 4 le_rfl)]
    have h4 (i : Fin n) : (∫ u, u (Sum.inr i) ^ 4 ∂μ) = 3 := by
      have h := integral_coord (A := Fin n ⊕ Fin n) (Sum.inr i) (g := fun x : ℝ => x ^ 4)
        (by fun_prop)
      rw [Limits.integral_pow_four_gaussianReal] at h
      exact h.trans (by norm_num)
    simp_rw [h4]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hnR.ne'] <;> ring
  have hpoint (u : (Fin n ⊕ Fin n) → ℝ) :
      plateauScore r u ≤ 1 / 4 + Q u / 24 + 6 * A.indicator (fun _ => 1) u := by
    have hle (i : Fin n) : X i u * C i u ≤ X i u :=
      mul_le_of_le_one_right (sq_nonneg _) (hC i u)
    have hsq : plateauScore r u ^ 2 ≤ Q u := by
      change ((∑ i : Fin n, X i u * C i u) / n) ^ 2 ≤ (∑ i : Fin n, u (.inr i) ^ 4) / n
      have hcs : (∑ i : Fin n, X i u * C i u) ^ 2 ≤
          n * ∑ i : Fin n, (X i u * C i u) ^ 2 := by
        simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun i => X i u * C i u)
      have h4 (i : Fin n) : (X i u * C i u) ^ 2 ≤ u (.inr i) ^ 4 := by
        calc
          (X i u * C i u) ^ 2 ≤ (X i u) ^ 2 := pow_le_pow_left₀ (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (hle i) _
          _ = _ := by
            dsimp [X]
            ring
      calc
        _ ≤ (n * ∑ i : Fin n, (X i u * C i u) ^ 2) / (n : ℝ) ^ 2 := by
          rw [div_pow]
          exact div_le_div_of_nonneg_right hcs (sq_nonneg _)
        _ = (∑ i : Fin n, (X i u * C i u) ^ 2) / n := by field_simp [hnR.ne'] <;> ring
        _ ≤ _ := div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h4 i) hnR.le
    by_cases hu : u ∈ A
    · rw [Set.indicator_of_mem hu]
      norm_num
      nlinarith [sq_nonneg (plateauScore r u - 12)]
    · have hu' : plateauScore r u < 1 / 4 := lt_of_not_ge hu
      have hq : 0 ≤ Q u := (sq_nonneg _).trans hsq
      rw [Set.indicator_of_notMem hu]
      linarith
  have hbase : Integrable (fun u => (1 / 4 : ℝ) + Q u / 24) μ :=
    (integrable_const _).add (hQInt.div_const 24)
  have hind : Integrable (A.indicator (fun _ => (1 : ℝ))) μ := (integrable_const _).indicator hA
  have hbound : ∫ u, plateauScore r u ∂μ ≤
      ∫ u, (1 / 4 + Q u / 24 + 6 * A.indicator (fun _ => (1 : ℝ)) u) ∂μ :=
    integral_mono hYInt (hbase.add (hind.const_mul 6)) hpoint
  rw [integral_add hbase (hind.const_mul 6), integral_add (integrable_const _) (hQInt.div_const 24),
    integral_div 24 Q, hQMean, integral_const_mul, integral_indicator_const 1 hA] at hbound
  simp only [integral_const, measureReal_def, measure_univ, ENNReal.toReal_one, smul_eq_mul,
    one_mul, mul_one] at hbound
  change (1 / 48 : ENNReal) ≤ μ A
  apply (ENNReal.toReal_le_toReal (by finiteness) (measure_ne_top _ _)).mp
  norm_num [measureReal_def, ENNReal.toReal_div] at hbound ⊢
  linarith

/-- Partition the raw standard draw into the Moment block and the other two blocks. -/
private lemma split_law (n : ℕ) :
    (stdG (Index n)).map (fun w => (fun i => w (hIndex i),
      (fun a => w (Sum.elim zIndex vIndex a)))) =
        (stdG (Fin n)).prod (stdG (Fin n ⊕ Fin n)) := by
  let a : Fin n ⊕ (Fin n ⊕ Fin n) → Index n := Sum.elim hIndex (Sum.elim zIndex vIndex)
  have ha : Function.Injective a := by
    rintro (i | (i | i)) (j | (j | j)) hij <;>
      simp [a, hIndex, zIndex, vIndex] at hij ⊢ <;> exact hij
  let e := MeasurableEquiv.sumPiEquivProdPi (fun _ : Fin n ⊕ (Fin n ⊕ Fin n) => ℝ)
  have he := measurePreserving_sumPiEquivProdPi
    (X := fun _ : Fin n ⊕ (Fin n ⊕ Fin n) => ℝ) (fun _ => gaussianReal 0 1)
  change (stdG (Index n)).map (e ∘ (fun w j => w (a j))) = _
  rw [← Measure.map_map e.measurable (by fun_prop), stdG_map_comp ha]
  exact he.map_eq

/-- The dyadic radius agrees with the standard deviation of the Moment at width four to the k. -/
private lemma plateau_scale (k : ℕ) (w : Index (4 ^ k) → ℝ) :
    gateMean w / radius k = normalizedMean (fun i => w (hIndex i)) := by
  have h4 : (((4 ^ k : ℕ) : ℝ)) = ((2 : ℝ) ^ k) ^ 2 := by
    rw [Nat.cast_pow, ← pow_mul, Nat.mul_comm, pow_mul] <;> norm_num
  have hs : Real.sqrt ((4 ^ k : ℕ) : ℝ) = (2 : ℝ) ^ k := by
    rw [h4, Real.sqrt_sq (by positivity)]
  have hr : radius k = ((2 : ℝ) ^ k)⁻¹ := by simp [radius, one_div, inv_pow]
  rw [gateMean, normalizedMean, hs, h4, hr]
  field_simp [show (2 : ℝ) ^ k ≠ 0 by positivity] <;> ring

theorem positive_plateau_mass :
    0 < plateauMass ∧ ∀ k : ℕ,
      plateauMass ≤ stdG (Index (4 ^ k)) {w | 1 / 4 ≤ kernel (4 ^ k) w} := by
  let P := Set.Ioo (9 / 8 : ℝ) (3 / 2)
  have hp : 0 < gaussianReal 0 1 P := by
    apply pos_iff_ne_zero.2
    intro h
    have hvol : volume P = 0 := gaussianReal_absolutelyContinuous' 0 one_ne_zero h
    change volume (Set.Ioo (9 / 8 : ℝ) (3 / 2)) = 0 at hvol
    rw [Real.volume_Ioo] at hvol
    exact (ENNReal.ofReal_pos.2 (by norm_num : (0 : ℝ) < 3 / 2 - 9 / 8)).ne' hvol
  have hmass : plateauMass = gaussianReal 0 1 P * (1 / 48) := by
    simp [plateauMass, P, ENNReal.div_eq_inv_mul, mul_comm]
  refine ⟨?_, fun k => ?_⟩
  · rw [hmass]
    exact pos_iff_ne_zero.2 (mul_ne_zero hp.ne' (by norm_num))
  let n := 4 ^ k
  have hn : 0 < n := by
    dsimp [n]
    positivity
  let A : Set (Fin n → ℝ) := normalizedMean ⁻¹' P
  let B : Set ((Fin n ⊕ Fin n) → ℝ) := {u | 1 / 4 ≤ plateauScore (radius k) u}
  let split : (Index n → ℝ) → (Fin n → ℝ) × ((Fin n ⊕ Fin n) → ℝ) :=
    fun w => (fun i => w (hIndex i), (fun a => w (Sum.elim zIndex vIndex a)))
  have hs : Measurable split :=
    (measurable_pi_iff.2 fun i => measurable_pi_apply (hIndex i)).prodMk
      (measurable_pi_iff.2 fun j => measurable_pi_apply (Sum.elim zIndex vIndex j))
  have hm : Measurable (normalizedMean (n := n)) := by
    unfold normalizedMean
    fun_prop
  have hA : MeasurableSet A := measurableSet_Ioo.preimage hm
  have hB : MeasurableSet B := by
    apply measurableSet_le measurable_const
    unfold plateauScore
    fun_prop
  have hA' : stdG (Fin n) A = gaussianReal 0 1 P := by
    rw [← normalizedMean_law hn, Measure.map_apply hm measurableSet_Ioo]
  have hB' : (1 / 48 : ENNReal) ≤ stdG (Fin n ⊕ Fin n) B := plateauScore_mass hn (radius k)
  calc
    plateauMass = gaussianReal 0 1 P * (1 / 48) := hmass
    _ ≤ stdG (Fin n) A * stdG (Fin n ⊕ Fin n) B := by
      rw [hA']
      exact mul_le_mul' le_rfl hB'
    _ = stdG (Index n) (split ⁻¹' (A ×ˢ B)) := by
      rw [← Measure.map_apply hs (hA.prod hB), show (stdG (Index n)).map split = _ from split_law n,
        Measure.prod_prod]
    _ ≤ _ := measure_mono fun w hw => by
      have ha : normalizedMean (fun i => w (hIndex i)) ∈ P := hw.1
      have hb : (1 / 4 : ℝ) ≤ plateauScore (radius k) (split w).2 := hw.2
      rw [← plateau_scale k w] at ha
      exact hb.trans (plateauScore_le_kernel k w ha)

/- [T:578]: “For a neural network as in \cref{setup:main} below, its Neural Tangent Kernel at initialization has a well-defined infinite-width limit $\mathring{\mathcal K}$.”
   TP2 [M:654] specifies “over any finite set of inputs, to a deterministic kernel $\mathring{\NTK}$”.
   setup:main [T:581-583]: “whose \refNonlin{} all have polynomially bounded derivatives.”
   Its footnote reads “More generally, we can allow any pseudo-Lipschitz function here, but for simplicity
   we go with the statement in the main text.” The gate is globally Lipschitz and has bounded classical
   first derivatives. The Moment is linear, all three factored vectors are iid standard normal, and there
   are no shared weights or transposes. Take unit inputs and the smooth loss L(y) = y. -/
/-- Under a first-derivative-only reading, the deterministic initial NTK in TP2b [T:577-588,601] can fail. -/
theorem no_deterministic_ntk (c : ℝ) :
    ¬ CvP (fun n => stdG (Index n)) kernel c := by
  intro hc
  let bad := fun n : ℕ => stdG (Index n) {w | (1 / 8 : ℝ) ≤ |kernel n w - c|}
  have ht : Tendsto bad atTop (𝓝 0) := hc (1 / 8) (by norm_num)
  by_cases h : (1 / 8 : ℝ) ≤ c
  · have ev := (tendsto_order.1 ht).2 (1 / 2 : ENNReal) (by norm_num)
    obtain ⟨n, hn, hpos⟩ := (ev.and (eventually_gt_atTop 0)).exists
    have hle : (1 / 2 : ENNReal) ≤ bad n := (negative_half_zero n hpos).trans
      (measure_mono (fun w (hw : kernel n w = 0) => by
        change (1 / 8 : ℝ) ≤ |kernel n w - c|
        simpa only [hw, zero_sub, abs_neg, abs_of_nonneg (show 0 ≤ c by linarith)] using h))
    exact (not_lt_of_ge hle) hn
  · obtain ⟨hδ, hp⟩ := positive_plateau_mass
    obtain ⟨k, hk⟩ := eventually_atTop.1 ((tendsto_order.1 ht).2 plateauMass hδ)
    have hpow (j : ℕ) : j < 4 ^ j := by
      induction j with
      | zero => norm_num
      | succ j ih =>
        rw [pow_succ]
        omega
    have hle : plateauMass ≤ bad (4 ^ k) := (hp k).trans (measure_mono (fun w (hw : 1 / 4 ≤ kernel (4 ^ k) w) =>
      (show (1 / 8 : ℝ) ≤ kernel (4 ^ k) w - c by linarith).trans (le_abs_self _)))
    exact (not_lt_of_ge hle) (hk _ (hpow k).le)

end TensorEngine.TPCor.TP2b.OscillatingGate
