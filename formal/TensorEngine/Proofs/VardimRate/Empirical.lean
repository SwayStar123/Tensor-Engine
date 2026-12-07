import Mathlib.MeasureTheory.Function.Floor
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.StrongLaw
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory Filter Finset ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {T : ℕ}

/-- One infinite iid N(0, I_T) innovation sequence, with row α at index α. -/
abbrev sharedLaw (T : ℕ) : Measure (ℕ → Fin T → ℝ) := Measure.infinitePi fun _ => stdPi T

/-- The average of a test of the first k innovation columns over the first N rows. -/
def prefixAverage (k : ℕ) (g : (Fin k → ℝ) → ℝ) (E : ℕ → Fin T → ℝ) (N : ℕ) : ℝ :=
  (∑ i : Fin N, g (fun t => eg (E i) t)) / N

/-- Etemadi's strong law for one integrable test of the first k innovation columns. -/
private theorem ae_prefixAverage_tendsto {k : ℕ} (hk : k ≤ T) {g : (Fin k → ℝ) → ℝ} (hm : Measurable g)
    (hi : Integrable g (stdPi k)) :
    ∀ᵐ E ∂sharedLaw T, Tendsto (prefixAverage k g E) atTop (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
  have hp := prefix_measurePreserving (T := T) hk
  let X (i : ℕ) (E : ℕ → Fin T → ℝ) := g (fun t => eg (E i) t)
  have law (i : ℕ) : IdentDistrib (X i) g (sharedLaw T) (stdPi k) := by
    have hrow := hp.comp (measurePreserving_eval_infinitePi (fun _ : ℕ => stdPi T) i)
    exact (IdentDistrib.mk hrow.measurable.aemeasurable aemeasurable_id
      (by rw [Measure.map_id, hrow.map_eq])).comp hm
  have h := strong_law_ae_real X ((law 0).integrable_iff.2 hi)
    (fun i j hij => (iIndepFun_infinitePi (P := fun _ : ℕ => stdPi T) (fun _ => hm.comp hp.measurable)).indepFun hij)
    (fun j => (law j).trans (law 0).symm)
  filter_upwards [h] with E hE
  rw [(law 0).integral_eq] at hE
  refine hE.congr fun N => ?_
  simp only [prefixAverage, X]
  rw [Fin.sum_univ_eq_sum_range (fun j => g (fun t => eg (E j) t)) N]

/-- The grid cell of mesh 1/q whose coordinatewise floors are z. -/
private def cell {k : ℕ} (q : ℕ) (z : Fin k → ℤ) : Set (Fin k → ℝ) := {u | ∀ t, ⌊(q : ℝ) * u t⌋ = z t}

private lemma measurableSet_cell {k : ℕ} (q : ℕ) (z : Fin k → ℤ) : MeasurableSet (cell q z) := by
  simp only [cell, Set.ofPred_forall]
  exact MeasurableSet.iInter fun t =>
    (Int.measurable_floor.comp ((measurable_pi_apply t).const_mul _)) (measurableSet_singleton (z t))

/-- A sequence converges if, for every ε, it is ε-close to a convergent one relative to a fixed convergent bound. -/
private lemma tendsto_of_approx {X B : ℕ → ℝ} {x b : ℝ} (hB : Tendsto B atTop (𝓝 b))
    (h : ∀ ε > 0, ∃ (Y : ℕ → ℝ) (y : ℝ), Tendsto Y atTop (𝓝 y) ∧ (∀ N, |X N - Y N| ≤ ε * B N) ∧
      |x - y| ≤ ε * b) :
    Tendsto X atTop (𝓝 x) := by
  refine Metric.tendsto_atTop.2 fun δ hδ => ?_
  have hb : 0 < |b| + 1 := by positivity
  let ε := δ / (3 * (|b| + 1))
  have hε : 0 < ε := by positivity
  have hεb : ε * (|b| + 1) = δ / 3 := by
    simp only [ε]
    field_simp
  obtain ⟨Y, y, hY, hXY, hxy⟩ := h ε hε
  obtain ⟨N₁, hN₁⟩ := Metric.tendsto_atTop.1 hY (δ / 3) (by positivity)
  obtain ⟨N₂, hN₂⟩ := Metric.tendsto_atTop.1 hB 1 one_pos
  refine ⟨max N₁ N₂, fun N hN => ?_⟩
  have h1 := hN₁ N (le_of_max_le_left hN)
  have h2 := hN₂ N (le_of_max_le_right hN)
  rw [Real.dist_eq] at h1 h2 ⊢
  have hBN : ε * B N ≤ δ / 3 := by
    rw [← hεb]
    exact mul_le_mul_of_nonneg_left (by linarith [(abs_lt.mp h2).2, le_abs_self b]) hε.le
  have hyb : ε * b ≤ δ / 3 := by
    rw [← hεb]
    exact mul_le_mul_of_nonneg_left (by linarith [le_abs_self b]) hε.le
  have t1 := abs_sub_le (X N) (Y N) x
  have t2 := abs_sub_le (Y N) y x
  rw [abs_sub_comm y x] at t2
  linarith [hXY N]

/-- A PL test is within O(1/q) of its grid discretization on the box of half-width q, relative to a moment. -/
private lemma abs_sub_grid_le {k : ℕ} {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : Limits.PseudoLipschitz g L p) {q : ℕ} (hq : 0 < q) (u : Fin k → ℝ) :
    let Z : Finset (Fin k → ℤ) := Fintype.piFinset fun _ => Finset.Icc (-((q : ℤ) * q)) (q * q)
    |g u - ∑ z ∈ Z, g (fun t => z t / q) * (cell q z).indicator 1 u| ≤
      (|L| * 2 ^ p + (|g 0| + |L|)) * (1 + ‖u‖) ^ (p + 2) * (1 / q) := by
  intro Z
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  have hq1 : (1 : ℝ) ≤ q := by exact_mod_cast hq
  let w : Fin k → ℤ := fun t => ⌊(q : ℝ) * u t⌋
  have hind (z : Fin k → ℤ) : (cell q z).indicator (1 : (Fin k → ℝ) → ℝ) u = if w = z then 1 else 0 := by
    simp only [Set.indicator_apply, cell, Set.mem_ofPred_eq, funext_iff, Pi.one_apply, w]
  -- The discretization reads the cell of u when it lies in the box and vanishes outside.
  have ha : ∑ z ∈ Z, g (fun t => z t / q) * (cell q z).indicator 1 u =
      if w ∈ Z then g (fun t => w t / q) else 0 := by
    simp only [hind, mul_ite, mul_one, mul_zero]
    exact Finset.sum_ite_eq Z w _
  have hu1 : 0 ≤ 1 + ‖u‖ := by positivity
  have hmono : (1 + ‖u‖) ^ (p + 1) ≤ (1 + ‖u‖) ^ (p + 2) :=
    pow_le_pow_right₀ (by linarith [norm_nonneg u]) (by omega)
  rw [ha]
  split_ifs with hw
  · -- Inside the box the grid point is within 1/q of u in the sup norm.
    let v : Fin k → ℝ := fun t => w t / q
    have hdist : ‖u - v‖ ≤ 1 / q := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun t => ?_
      have h1 : (w t : ℝ) ≤ q * u t := Int.floor_le _
      have h2 : (q : ℝ) * u t < w t + 1 := Int.lt_floor_add_one _
      have heq : u t - w t / q = (q * u t - w t) / q := by field_simp
      simp only [Pi.sub_apply, Real.norm_eq_abs, v]
      rw [heq, abs_div, abs_of_pos hqR, abs_of_nonneg (by linarith)]
      exact div_le_div_of_nonneg_right (by linarith) hqR.le
    have hv : ‖v‖ ≤ ‖u‖ + 1 := by
      calc
        ‖v‖ = ‖u - (u - v)‖ := by rw [sub_sub_cancel]
        _ ≤ ‖u‖ + ‖u - v‖ := norm_sub_le _ _
        _ ≤ ‖u‖ + 1 := by linarith [hdist, (div_le_one hqR).2 hq1]
    have hbase : (1 + ‖u‖ + ‖v‖) ^ p ≤ 2 ^ p * (1 + ‖u‖) ^ (p + 2) := by
      calc
        _ ≤ (2 * (1 + ‖u‖)) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
        _ = 2 ^ p * (1 + ‖u‖) ^ p := mul_pow _ _ _
        _ ≤ _ := mul_le_mul_of_nonneg_left
          (pow_le_pow_right₀ (by linarith [norm_nonneg u]) (by omega)) (by positivity)
    calc
      |g u - g v| ≤ L * (1 + ‖u‖ + ‖v‖) ^ p * ‖u - v‖ := hg u v
      _ ≤ |L| * (2 ^ p * (1 + ‖u‖) ^ (p + 2)) * (1 / q) := by
        refine (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity))
          (norm_nonneg _)).trans ?_
        exact mul_le_mul (mul_le_mul_of_nonneg_left hbase (abs_nonneg L)) hdist (norm_nonneg _)
          (by positivity)
      _ ≤ _ := by
        have hK : |L| * 2 ^ p ≤ |L| * 2 ^ p + (|g 0| + |L|) := by linarith [abs_nonneg (g 0), abs_nonneg L]
        nlinarith [mul_le_mul_of_nonneg_right hK (show 0 ≤ (1 + ‖u‖) ^ (p + 2) * (1 / q) by positivity)]
  · -- Outside the box some coordinate has size at least q, which pays for one extra power.
    have hbig : (q : ℝ) ≤ ‖u‖ := by
      simp only [Z, Fintype.mem_piFinset, Finset.mem_Icc, not_forall, not_and_or, not_le] at hw
      obtain ⟨t, ht⟩ := hw
      have h1 : (w t : ℝ) ≤ q * u t := Int.floor_le _
      have h2 : (q : ℝ) * u t < w t + 1 := Int.lt_floor_add_one _
      refine le_trans ?_ (norm_le_pi_norm u t)
      rw [Real.norm_eq_abs]
      rcases ht with ht | ht
      · have hw' : (w t : ℝ) + 1 ≤ -((q : ℝ) * q) := by
          have : w t + 1 ≤ -((q : ℤ) * q) := ht
          exact_mod_cast this
        have : u t < -(q : ℝ) := by nlinarith
        rw [abs_of_neg (by linarith)]
        linarith
      · have hw' : (q : ℝ) * q + 1 ≤ w t := by
          have : (q : ℤ) * q + 1 ≤ w t := ht
          exact_mod_cast this
        have : (q : ℝ) < u t := by nlinarith
        rw [abs_of_pos (by linarith)]
        linarith
    have hpow : (1 + ‖u‖) ^ (p + 1) ≤ (1 + ‖u‖) ^ (p + 2) * (1 / q) := by
      rw [pow_succ (1 + ‖u‖) (p + 1), mul_assoc, le_mul_iff_one_le_right (by positivity), mul_one_div,
        one_le_div hqR]
      linarith
    rw [sub_zero]
    calc
      |g u| ≤ (|g 0| + |L|) * (1 + ‖u‖) ^ (p + 1) := hg.growth u
      _ ≤ (|g 0| + |L|) * ((1 + ‖u‖) ^ (p + 2) * (1 / q)) := mul_le_mul_of_nonneg_left hpow (by positivity)
      _ ≤ _ := by
        have hK : |g 0| + |L| ≤ |L| * 2 ^ p + (|g 0| + |L|) := by
          linarith [mul_nonneg (abs_nonneg L) (pow_nonneg (by norm_num : (0 : ℝ) ≤ 2) p)]
        nlinarith [mul_le_mul_of_nonneg_right hK (show 0 ≤ (1 + ‖u‖) ^ (p + 2) * (1 / q) by positivity)]

/-- Moments and grid-cell frequencies control the empirical average of every PL test. -/
private theorem tendsto_pl_of_cells {k : ℕ} {E : ℕ → Fin T → ℝ}
    (hmom : ∀ m : ℕ, Tendsto (prefixAverage k (fun u => (1 + ‖u‖) ^ m) E) atTop
      (𝓝 (∫ ξ, (1 + ‖ξ‖) ^ m ∂stdPi k)))
    (hcell : ∀ (q : ℕ) (z : Fin k → ℤ), Tendsto (prefixAverage k ((cell q z).indicator 1) E) atTop
      (𝓝 (∫ ξ, (cell q z).indicator 1 ξ ∂stdPi k)))
    {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hg : Limits.PseudoLipschitz g L p) :
    Tendsto (prefixAverage k g E) atTop (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
  let K := |L| * 2 ^ p + (|g 0| + |L|)
  let h (u : Fin k → ℝ) := K * (1 + ‖u‖) ^ (p + 2)
  have hhi : Integrable h (stdPi k) := (integrable_one_add_norm_pow_stdPi k (p + 2)).const_mul K
  have hgi : Integrable g (stdPi k) := integrable_stdPi_of_growth hg.continuous.aestronglyMeasurable hg.growth
  have hK0 : 0 ≤ K := by
    show 0 ≤ |L| * 2 ^ p + (|g 0| + |L|)
    positivity
  have hB : Tendsto (prefixAverage k h E) atTop (𝓝 (∫ ξ, h ξ ∂stdPi k)) := by
    have hK := (hmom (p + 2)).const_mul K
    rw [← integral_const_mul] at hK
    refine hK.congr fun N => ?_
    simp only [prefixAverage, h, ← Finset.mul_sum, mul_div_assoc]
  refine tendsto_of_approx hB fun ε hε => ?_
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt hε
  let q := j + 1
  have hqε : (1 : ℝ) / q < ε := by simpa only [q, Nat.cast_succ] using hj
  let Z : Finset (Fin k → ℤ) := Fintype.piFinset fun _ => Finset.Icc (-((q : ℤ) * q)) (q * q)
  let a (u : Fin k → ℝ) := ∑ z ∈ Z, g (fun t => z t / q) * (cell q z).indicator 1 u
  have hpt (u : Fin k → ℝ) : |g u - a u| ≤ ε * h u := by
    calc
      _ ≤ K * (1 + ‖u‖) ^ (p + 2) * (1 / q) := abs_sub_grid_le hg (Nat.succ_pos j) u
      _ ≤ K * (1 + ‖u‖) ^ (p + 2) * ε := mul_le_mul_of_nonneg_left hqε.le (by positivity)
      _ = ε * h u := mul_comm _ _
  have hci (z : Fin k → ℤ) : Integrable ((cell q z).indicator (1 : (Fin k → ℝ) → ℝ)) (stdPi k) :=
    (integrable_const (1 : ℝ)).indicator (measurableSet_cell q z)
  have hai : Integrable a (stdPi k) := integrable_finsetSum _ fun z _ => (hci z).const_mul _
  refine ⟨prefixAverage k a E, ∫ ξ, a ξ ∂stdPi k, ?_, fun N => ?_, ?_⟩
  · -- The discretization is a finite combination of cell frequencies.
    have hsplit : prefixAverage k a E =
        fun N => ∑ z ∈ Z, g (fun t => z t / q) * prefixAverage k ((cell q z).indicator 1) E N := by
      funext N
      simp only [prefixAverage, a, Finset.mul_sum, ← Finset.sum_div, mul_div_assoc']
      rw [Finset.sum_comm]
    rw [hsplit, integral_finsetSum _ fun z _ => (hci z).const_mul _]
    simp only [integral_const_mul]
    exact tendsto_finsetSum _ fun z _ => (hcell q z).const_mul _
  · exact Outer.avg_sub_le_mul _ _ _ fun i => hpt _
  · rw [← integral_sub hgi hai, ← integral_const_mul]
    exact (abs_integral_le_integral_abs).trans
      (integral_mono (hgi.sub hai).abs (hhi.const_mul ε) fun u => hpt u)

/-- Almost surely every PL test of every innovation prefix has its Gaussian empirical limit. -/
theorem ae_prefixAverage_pl :
    ∀ᵐ E ∂sharedLaw T, ∀ k ≤ T, ∀ (g : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz g L p →
      Tendsto (prefixAverage k g E) atTop (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
  refine ae_all_iff.2 fun k => ?_
  by_cases hk : k ≤ T
  · have hmom : ∀ᵐ E ∂sharedLaw T, ∀ m : ℕ, Tendsto (prefixAverage k (fun u => (1 + ‖u‖) ^ m) E) atTop
        (𝓝 (∫ ξ, (1 + ‖ξ‖) ^ m ∂stdPi k)) := ae_all_iff.2 fun m =>
      ae_prefixAverage_tendsto hk ((continuous_const.add continuous_norm).pow m).measurable
        (integrable_one_add_norm_pow_stdPi k m)
    have hcell : ∀ᵐ E ∂sharedLaw T, ∀ (q : ℕ) (z : Fin k → ℤ),
        Tendsto (prefixAverage k ((cell q z).indicator 1) E) atTop
          (𝓝 (∫ ξ, (cell q z).indicator 1 ξ ∂stdPi k)) := ae_all_iff.2 fun q => ae_all_iff.2 fun z =>
      ae_prefixAverage_tendsto hk (measurable_one.indicator (measurableSet_cell q z))
        ((integrable_const (1 : ℝ)).indicator (measurableSet_cell q z))
    filter_upwards [hmom, hcell] with E h1 h2
    exact fun _ g L p hg => tendsto_pl_of_cells h1 h2 hg
  · exact ae_of_all _ fun E h => absurd h hk

end TensorEngine.VardimReal.Forward
