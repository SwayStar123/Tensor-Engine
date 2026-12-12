/- Pseudo-Lipschitz tests on Gaussian rows: conditional averages, moments and product integrals. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Limits.PseudoLipschitz

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Limits

/-! ### Norms of `Fin.snoc` (sup norm) -/

lemma norm_snoc_le {k : ℕ} (u : Fin k → ℝ) (a : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u a : Fin (k + 1) → ℝ)‖ ≤ ‖u‖ + |a| := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp only [Fin.snoc_last, Real.norm_eq_abs]
    linarith [norm_nonneg u]
  · simp only [Fin.snoc_castSucc]
    exact (norm_le_pi_norm u j).trans (le_add_of_nonneg_right (abs_nonneg a))

lemma norm_snoc_sub_left {k : ℕ} (u u' : Fin k → ℝ) (a : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u a : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u' a‖ ≤ ‖u - u'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp
  · simp only [Pi.sub_apply, Fin.snoc_castSucc]
    exact norm_le_pi_norm (u - u') j

lemma norm_snoc_sub_right {k : ℕ} (u : Fin k → ℝ) (a b : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u a : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u b‖ ≤ |a - b| := by
  refine (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp [Real.norm_eq_abs]
  · simp

/-! ### Gaussian integrals of pseudo-Lipschitz functions of (u, z) -/

lemma one_add_pow_le (x : ℝ) (hx : 0 ≤ x) (q : ℕ) : (1 + x) ^ q ≤ 2 ^ q * (1 + |x| ^ q) := by
  rw [abs_of_nonneg hx]
  calc (1 + x) ^ q ≤ (2 * max 1 x) ^ q :=
        pow_le_pow_left₀ (by positivity) (by linarith [le_max_left 1 x, le_max_right 1 x]) q
    _ = 2 ^ q * max 1 x ^ q := mul_pow _ _ _
    _ ≤ 2 ^ q * (1 + x ^ q) := by
        gcongr
        rcases le_total 1 x with h | h
        · rw [max_eq_right h]; linarith [one_le_pow₀ (M₀ := ℝ) (n := q) h]
        · rw [max_eq_left h, one_pow]; linarith [pow_nonneg hx q]

lemma integrable_one_add_abs_pow (q : ℕ) (v : NNReal) :
    Integrable (fun z : ℝ => (1 + |z|) ^ q) (gaussianReal 0 v) := by
  refine Integrable.mono' ((integrable_of_growth (f := fun z : ℝ => (1 + |z|) ^ q) (by fun_prop)
    (C := 2 ^ q) (p := q) (fun x => ?_) v)) (by fun_prop)
    (Eventually.of_forall fun x => by rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)])
  rw [abs_of_nonneg (by positivity)]
  have := one_add_pow_le |x| (abs_nonneg x) q
  rwa [abs_abs] at this

lemma sq_mul_pow_succ (G a b : ℝ) (p : ℕ) :
    (G * (a * b) ^ (p + 1)) ^ 2 = G ^ 2 * a ^ (2 * (p + 1)) * b ^ (2 * (p + 1)) := by
  rw [mul_pow, mul_pow, pow_mul, pow_mul, ← mul_pow, ← mul_pow]
  ring

/-- (1 + ‖snoc u z‖) ≤ (1 + ‖u‖)(1 + |z|). -/
lemma one_add_norm_snoc_le {k : ℕ} (u : Fin k → ℝ) (z : ℝ) :
    1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖ ≤ (1 + ‖u‖) * (1 + |z|) := by
  have := norm_snoc_le u z
  nlinarith [norm_nonneg u, abs_nonneg z, mul_nonneg (norm_nonneg u) (abs_nonneg z)]

/-- ψ(snoc u ·) is integrable and square integrable under every centred Gaussian. -/
lemma memLp_snoc {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (u : Fin k → ℝ) (v : NNReal) :
    MemLp (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z)) 2 (gaussianReal 0 v) := by
  have hc : Continuous fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z) :=
    hψ.continuous.comp (continuous_const.finSnoc continuous_id)
  rw [memLp_two_iff_integrable_sq hc.aestronglyMeasurable]
  set G := |ψ 0| + |L|
  refine Integrable.mono' (((integrable_one_add_abs_pow (2 * (p + 1)) v).const_mul
    (G ^ 2 * (1 + ‖u‖) ^ (2 * (p + 1))))) (hc.pow 2).aestronglyMeasurable
    (Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_pow]
  have hg := hψ.growth (Fin.snoc (α := fun _ => ℝ) u z)
  have hb : (1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖) ^ (p + 1)
      ≤ ((1 + ‖u‖) * (1 + |z|)) ^ (p + 1) :=
    pow_le_pow_left₀ (by positivity) (one_add_norm_snoc_le u z) _
  calc |ψ (Fin.snoc (α := fun _ => ℝ) u z)| ^ 2
      ≤ (G * ((1 + ‖u‖) * (1 + |z|)) ^ (p + 1)) ^ 2 := by
        gcongr
        exact hg.trans (mul_le_mul_of_nonneg_left hb (by positivity))
    _ = G ^ 2 * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1)) := sq_mul_pow_succ _ _ _ _

lemma integrable_snoc {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (u : Fin k → ℝ) (v : NNReal) :
    Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z)) (gaussianReal 0 v) :=
  (memLp_snoc hψ u v).integrable one_le_two

/-- The conditional average over the new coordinate: u ↦ E ψ(u, Z), Z ~ N(0, v). -/
def condAvg {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (v : NNReal) (u : Fin k → ℝ) : ℝ :=
  ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u z) ∂(gaussianReal 0 v)

/-- The conditional average of a pseudo-Lipschitz function is pseudo-Lipschitz (same degree). -/
lemma pseudoLipschitz_condAvg {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (v : NNReal) :
    PseudoLipschitz (condAvg ψ v) (|L| * 2 ^ p * ∫ z, (1 + |z|) ^ p ∂(gaussianReal 0 v)) p := by
  intro u u'
  set s := 1 + ‖u‖ + ‖u'‖
  have hs : 1 ≤ s := by have := norm_nonneg u; have := norm_nonneg u'; linarith
  have hpt : ∀ z, |ψ (Fin.snoc (α := fun _ => ℝ) u z) - ψ (Fin.snoc (α := fun _ => ℝ) u' z)|
      ≤ |L| * 2 ^ p * s ^ p * ‖u - u'‖ * (1 + |z|) ^ p := by
    intro z
    have h := hψ.abs_const (Fin.snoc (α := fun _ => ℝ) u z) (Fin.snoc (α := fun _ => ℝ) u' z)
    have h1 := norm_snoc_le u z
    have h2 := norm_snoc_le u' z
    have hw : 1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖
        + ‖(Fin.snoc (α := fun _ => ℝ) u' z : Fin (k + 1) → ℝ)‖ ≤ 2 * s * (1 + |z|) := by
      nlinarith [abs_nonneg z]
    calc |ψ (Fin.snoc (α := fun _ => ℝ) u z) - ψ (Fin.snoc (α := fun _ => ℝ) u' z)|
        ≤ |L| * (1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖
            + ‖(Fin.snoc (α := fun _ => ℝ) u' z : Fin (k + 1) → ℝ)‖) ^ p
          * ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u' z‖ := h
      _ ≤ |L| * (2 * s * (1 + |z|)) ^ p * ‖u - u'‖ :=
          mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw p) (abs_nonneg L))
            (norm_snoc_sub_left u u' z) (norm_nonneg _) (by positivity)
      _ = |L| * 2 ^ p * s ^ p * ‖u - u'‖ * (1 + |z|) ^ p := by rw [mul_pow, mul_pow]; ring
  have hint := integrable_snoc hψ u v
  have hint' := integrable_snoc hψ u' v
  unfold condAvg
  rw [← integral_sub hint hint']
  refine (abs_integral_le_integral_abs).trans ?_
  calc ∫ z, |ψ (Fin.snoc (α := fun _ => ℝ) u z) - ψ (Fin.snoc (α := fun _ => ℝ) u' z)| ∂(gaussianReal 0 v)
      ≤ ∫ z, |L| * 2 ^ p * s ^ p * ‖u - u'‖ * (1 + |z|) ^ p ∂(gaussianReal 0 v) :=
        integral_mono (hint.sub hint').abs ((integrable_one_add_abs_pow p v).const_mul _) hpt
    _ = |L| * 2 ^ p * (∫ z, (1 + |z|) ^ p ∂(gaussianReal 0 v)) * s ^ p * ‖u - u'‖ := by
        rw [integral_const_mul]; ring

/-- ψ(snoc u (x z)) is integrable under N(0, 1). -/
lemma integrable_snoc_mul {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (u : Fin k → ℝ) (x : ℝ) :
    Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u (x * z))) (gaussianReal 0 1) := by
  have hmap := gaussianReal_map_const_mul (μ := 0) (v := 1) x
  rw [mul_zero] at hmap
  have h : Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z)) ((gaussianReal 0 1).map (x * ·)) := by
    rw [hmap]
    exact integrable_snoc hψ u _
  exact h.comp_measurable (measurable_const_mul x)

/-- The conditional second moment: for √v ≤ R, E ψ(u, √v Z)² ≤ G² (1+R)^(2(p+1)) M (1 + ‖u‖)^(2(p+1)),
    G = |ψ 0| + |L|, M = E (1+|Z|)^(2(p+1)). -/
lemma condSq_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {v : NNReal} {R : ℝ} (hv : (NNReal.sqrt v : ℝ) ≤ R) (u : Fin k → ℝ) :
    ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u z) ^ 2 ∂(gaussianReal 0 v)
      ≤ (|ψ 0| + |L|) ^ 2 * (1 + R) ^ (2 * (p + 1))
        * (∫ z, (1 + |z|) ^ (2 * (p + 1)) ∂(gaussianReal 0 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) := by
  set a := (NNReal.sqrt v : ℝ)
  have ha : 0 ≤ a := NNReal.coe_nonneg _
  have hc : Continuous fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z) ^ 2 :=
    (hψ.continuous.comp (continuous_const.finSnoc continuous_id)).pow 2
  rw [gaussianReal_eq_map_sqrt v, integral_map (by fun_prop) hc.aestronglyMeasurable]
  set G := |ψ 0| + |L|
  have hpt : ∀ z, ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2
      ≤ G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1)) := by
    intro z
    have hg := hψ.growth (Fin.snoc (α := fun _ => ℝ) u (a * z))
    have h1 := one_add_norm_snoc_le u (a * z)
    have haz : 1 + |a * z| ≤ (1 + R) * (1 + |z|) := by
      rw [abs_mul, abs_of_nonneg ha]
      nlinarith [abs_nonneg z, mul_le_mul_of_nonneg_right hv (abs_nonneg z), ha.trans hv]
    have hb : 1 + ‖(Fin.snoc (α := fun _ => ℝ) u (a * z) : Fin (k + 1) → ℝ)‖
        ≤ (1 + ‖u‖) * ((1 + R) * (1 + |z|)) :=
      h1.trans (mul_le_mul_of_nonneg_left haz (by positivity))
    calc ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2
        = |ψ (Fin.snoc (α := fun _ => ℝ) u (a * z))| ^ 2 := (sq_abs _).symm
      _ ≤ (G * ((1 + ‖u‖) * ((1 + R) * (1 + |z|))) ^ (p + 1)) ^ 2 := by
          gcongr
          exact hg.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) (by positivity))
      _ = G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1)) := by
          rw [sq_mul_pow_succ, mul_pow]; ring
  have hint : Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2) (gaussianReal 0 1) := by
    refine Integrable.mono' ((integrable_one_add_abs_pow (2 * (p + 1)) 1).const_mul
      (G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1))))
      ((hc.comp (continuous_const_mul a)).aestronglyMeasurable) (Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact (hpt z).trans_eq (by ring)
  calc ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2 ∂(gaussianReal 0 1)
      ≤ ∫ z, G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1))
          ∂(gaussianReal 0 1) :=
        integral_mono hint ((integrable_one_add_abs_pow (2 * (p + 1)) 1).const_mul _) hpt
    _ = _ := by rw [integral_const_mul]; ring

/-- Chebyshev for independent, not identically distributed coordinates: under the product of m copies of ν,
    P(|(1/m) Σ_i h_i(y_i) − (1/m) Σ_i E h_i| ≥ ε) ≤ Σ_i E h_i² / (m² ε²). -/
lemma cheb_pi (ν : Measure ℝ) [IsProbabilityMeasure ν] {m : ℕ} (h : Fin m → ℝ → ℝ)
    (hh : ∀ i, MemLp (h i) 2 ν) (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, h i (y i)) / m - (∑ i, ∫ x, h i x ∂ν) / m|}
      ≤ ENNReal.ofReal ((∑ i, ∫ x, h i x ^ 2 ∂ν) / (m ^ 2 * ε ^ 2)) := by
  set P := Measure.pi fun _ : Fin m => ν
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  set g : Fin m → ℝ → ℝ := fun i x => (m : ℝ)⁻¹ * h i x with hg
  set X : (Fin m → ℝ) → ℝ := ∑ i, fun y => g i (y i) with hXdef
  have hXa : ∀ y, X y = ∑ i, g i (y i) := fun y => by simp [X]
  have hX : ∀ y, X y = (∑ i, h i (y i)) / m := by
    intro y
    simp [hXa, g, Finset.mul_sum, div_eq_inv_mul]
  have hmem : ∀ i, MemLp (g i) 2 ν := fun i => (hh i).const_mul _
  have hcomp : ∀ i, MemLp (fun y : Fin m → ℝ => g i (y i)) 2 P :=
    fun i => (hmem i).comp_measurePreserving (measurePreserving_eval _ i)
  have hXL2 : MemLp X 2 P := by
    rw [hXdef]
    exact memLp_finsetSum' _ fun i _ => hcomp i
  have hint : ∀ i, ∫ y, g i (y i) ∂P = (m : ℝ)⁻¹ * ∫ x, h i x ∂ν := by
    intro i
    have h' := integral_map (μ := P) (φ := fun y : Fin m → ℝ => y i) (f := g i)
      (measurable_pi_apply i).aemeasurable
      (by rw [(measurePreserving_eval _ i).map_eq]; exact (hmem i).aestronglyMeasurable)
    rw [(measurePreserving_eval _ i).map_eq] at h'
    rw [← h', integral_const_mul]
  have hmean : P[X] = (∑ i, ∫ x, h i x ∂ν) / m := by
    show ∫ y, X y ∂P = _
    simp_rw [hXa]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp only [hint, ← Finset.mul_sum]
    field_simp
  have hvar : Var[X; P] ≤ (∑ i, ∫ x, h i x ^ 2 ∂ν) / m ^ 2 := by
    rw [hXdef, variance_sum_pi hmem]
    simp only [g, variance_const_mul]
    rw [← Finset.mul_sum, div_eq_inv_mul, inv_pow]
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => ?_) (by positivity)
    exact (variance_le_expectation_sq (hh i).aestronglyMeasurable).trans_eq rfl
  have hcheb := meas_ge_le_variance_div_sq hXL2 hε
  rw [hmean] at hcheb
  have hset : {y | ε ≤ |(∑ i, h i (y i)) / m - (∑ i, ∫ x, h i x ∂ν) / m|}
      = {y | ε ≤ |X y - (∑ i, ∫ x, h i x ∂ν) / m|} := by
    ext y
    simp [hX]
  rw [hset]
  refine hcheb.trans (ENNReal.ofReal_le_ofReal ?_)
  calc Var[X; P] / ε ^ 2 ≤ ((∑ i, ∫ x, h i x ^ 2 ∂ν) / m ^ 2) / ε ^ 2 :=
        div_le_div_of_nonneg_right hvar (sq_nonneg ε)
    _ = (∑ i, ∫ x, h i x ^ 2 ∂ν) / (m ^ 2 * ε ^ 2) := by rw [div_div]

/-! ### The iterated Gaussian integral is the expectation under independent Gaussians -/

lemma one_add_le_prod {k : ℕ} (u : Fin k → ℝ) (m : Fin k) : 1 + |u m| ≤ ∏ j, (1 + |u j|) := by
  rw [← Finset.mul_prod_erase Finset.univ (fun j => 1 + |u j|) (Finset.mem_univ m)]
  have h1 : 1 ≤ ∏ j ∈ Finset.univ.erase m, (1 + |u j|) :=
    Finset.one_le_prod₀ (fun j _ => by linarith [abs_nonneg (u j)])
  nlinarith [abs_nonneg (u m)]

lemma one_add_norm_pow_le_prod {k : ℕ} (u : Fin k → ℝ) (q : ℕ) :
    (1 + ‖u‖) ^ q ≤ ∏ j, (1 + |u j|) ^ q := by
  rw [Finset.prod_pow]
  refine pow_le_pow_left₀ (by positivity) ?_ q
  have hP : 1 ≤ ∏ j, (1 + |u j|) := Finset.one_le_prod₀ (fun j _ => by linarith [abs_nonneg (u j)])
  have : ‖u‖ ≤ ∏ j, (1 + |u j|) - 1 := by
    refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun m => ?_
    rw [Real.norm_eq_abs]
    linarith [one_add_le_prod u m]
  linarith

/-- A pseudo-Lipschitz function is integrable under a product of centred Gaussians. -/
lemma integrable_pi_gaussian {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (v : Fin k → NNReal) : Integrable ψ (Measure.pi fun m => gaussianReal 0 (v m)) := by
  refine Integrable.mono' ((Integrable.fintype_prod (f := fun m (x : ℝ) => (1 + |x|) ^ (p + 1))
    (μ := fun m => gaussianReal 0 (v m)) fun m => integrable_one_add_abs_pow (p + 1) (v m)).const_mul
    (|ψ 0| + |L|)) hψ.continuous.aestronglyMeasurable (Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs]
  exact (hψ.growth u).trans (mul_le_mul_of_nonneg_left (one_add_norm_pow_le_prod u _) (by positivity))

/-- Fubini over the last coordinate of a product of probability measures on ℝ^(k+1). -/
lemma integral_pi_snoc {k : ℕ} (μ : Fin (k + 1) → Measure ℝ) [∀ m, IsProbabilityMeasure (μ m)]
    {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Integrable f (Measure.pi μ)) :
    ∫ x, f x ∂(Measure.pi μ)
      = ∫ u, ∫ a, f (Fin.snoc (α := fun _ => ℝ) u a) ∂(μ (Fin.last k)) ∂(Measure.pi fun j => μ j.castSucc) := by
  have hmp := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) μ (Fin.last k)).symm
  have hsymm : ∀ z : ℝ × (Fin k → ℝ),
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last k)).symm z
        = Fin.snoc (α := fun _ => ℝ) z.2 z.1 := by
    intro z
    simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Fin.insertNth_last']
  have hsucc : (fun j : Fin k => μ ((Fin.last k).succAbove j)) = fun j => μ j.castSucc := by
    funext j
    rw [Fin.succAbove_last]
  rw [← hmp.integral_comp' (g := f)]
  have hint : Integrable (fun z => f ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last k)).symm z))
      ((μ (Fin.last k)).prod (Measure.pi fun j => μ ((Fin.last k).succAbove j))) :=
    (hmp.integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).mpr hf
  rw [integral_prod_symm _ hint]
  simp only [hsymm]
  rw [hsucc]

/-- `gaussIter` is the expectation under the product of the Gaussians N(0, v m) (pseudo-Lipschitz ψ). -/
theorem gaussIter_eq_integral : ∀ (k : ℕ) (v : Fin k → NNReal) (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ),
    PseudoLipschitz ψ L p → gaussIter k v ψ = ∫ u, ψ u ∂(Measure.pi fun m => gaussianReal 0 (v m))
  | 0 => by
      intro v ψ L p _
      rw [Measure.pi_of_empty _ Fin.elim0, integral_dirac]
      rfl
  | k + 1 => by
      intro v ψ L p hψ
      have hIH := gaussIter_eq_integral k (Fin.init v) (condAvg ψ (v (Fin.last k))) _ _
        (pseudoLipschitz_condAvg hψ (v (Fin.last k)))
      show gaussIter k (Fin.init v) (condAvg ψ (v (Fin.last k))) = _
      rw [hIH, integral_pi_snoc (fun m => gaussianReal 0 (v m)) (integrable_pi_gaussian hψ v)]
      rfl

end TensorEngine.Limits
