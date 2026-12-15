/- One layer for a pair of inputs through the same weights, conditionally on the previous layers: the rows
   (h_i, h'_i) = (W_i ⬝ u, W_i ⬝ u') are iid with the law of the Cholesky image of N(0, I₂) for the Gram matrix of
   (u, u') (`map_pair`), so the mean-square error of a row average is Var/n + (mean − c)² exactly (`pair_inner`),
   bounded through the Cholesky perturbation (`entry_bound`, `test_bound`); and the cross term ⟨h, h'⟩_n by
   polarization through the one-input layer (`cross_bound`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Rates.Gauss2
import TensorEngine.Proofs.Rates.Ortho

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- The executed linear op, row by row: (Σ_j W i j a j) k = W i ⬝ (k • a). -/
lemma linear_row {m d : ℕ} (k : ℝ) (W : Fin m → Fin d → ℝ) (a : Fin d → ℝ) (i : Fin m) :
    Ops.linear k W a i = W i ⬝ᵥ (k • a) := by
  rw [Ops.linear_apply, dotProduct, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

lemma measurable_rowdot {m d : ℕ} (i : Fin m) (u : Fin d → ℝ) :
    Measurable fun W : Fin m → Fin d → ℝ => W i ⬝ᵥ u := by
  simp only [dotProduct]
  exact Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _

lemma measurable_dot {d : ℕ} (u : Fin d → ℝ) : Measurable fun w : Fin d → ℝ => w ⬝ᵥ u := by
  simp only [dotProduct]
  exact Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).mul_const _

lemma measurable_pairAvg {m d : ℕ} (f : ℝ × ℝ → ℝ) (hf : Continuous f) (u u' : Fin d → ℝ) (c : ℝ) :
    Measurable fun W : Fin m → Fin d → ℝ =>
      ENNReal.ofReal (((∑ i, f (W i ⬝ᵥ u, W i ⬝ᵥ u')) / m - c) ^ 2) :=
  ENNReal.measurable_ofReal.comp ((((Finset.measurable_sum _ fun i _ => hf.measurable.comp
    ((measurable_rowdot i u).prodMk (measurable_rowdot i u'))).div_const _).sub_const _).pow_const 2)

/-- The Gram data of the scaled inputs: (σ/√d)² (a ⬝ a, a ⬝ a', a' ⬝ a') = σ² (ms a, ⟨a, a'⟩, ms a'). -/
lemma gram_scaled (σ : ℝ) {d : ℕ} (a a' : Fin d → ℝ) :
    gram ((σ / Real.sqrt d) • a) ((σ / Real.sqrt d) • a')
      = ⟨σ ^ 2 * Ops.meanSquare d a, σ ^ 2 * meanProd d a a', σ ^ 2 * Ops.meanSquare d a'⟩ := by
  have hk : (σ / Real.sqrt d) ^ 2 = σ ^ 2 / d := by rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  have e : ∀ u v : Fin d → ℝ, ((σ / Real.sqrt d) • u) ⬝ᵥ ((σ / Real.sqrt d) • v) = σ ^ 2 * ((u ⬝ᵥ v) / d) := by
    intro u v
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, hk]
    ring
  simp only [gram]
  rw [e, e, e]
  simp only [Ops.meanSquare_eq, meanProd, dotProduct, sq]

lemma gram_nonneg {d : ℕ} (u u' : Fin d → ℝ) :
    0 ≤ (gram u u').a ∧ 0 ≤ (gram u u').b ∧ (gram u u').c ^ 2 ≤ (gram u u').a * (gram u u').b :=
  ⟨dot_self_nonneg u, dot_self_nonneg u', dot_sq_le u u'⟩

/-- **The exact mean-square error of a row average** (d ≥ 2): for the n rows of an n × d iid N(0, 1) matrix,
    E((1/n) Σ_i f(W_i ⬝ u, W_i ⬝ u') − c)² = Var f(chol G Z)/n + (gauss2 f G − c)², G = gram u u'. -/
theorem pair_inner {d n : ℕ} (hd : 2 ≤ d) (hn : 0 < n) (u u' : Fin d → ℝ) {f : ℝ × ℝ → ℝ} {Lf : ℝ}
    (hf : PairLip f Lf) (c : ℝ) :
    ∫⁻ W, ENNReal.ofReal (((∑ i, f (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n - c) ^ 2) ∂(weightLaw n d)
      = ENNReal.ofReal (Var[fun z => f (chol (gram u u') z); std2] / n
          + (gauss2 f (gram u u') - c) ^ 2) := by
  set G := gram u u'
  have hfc := hf.continuous
  set h : (Fin 2 → ℝ) → ℝ := fun z => f (chol G z)
  have hhm : Measurable h := (hfc.comp (continuous_chol G)).measurable
  set ν : Measure ℝ := std2.map h
  have hνp : IsProbabilityMeasure ν := inferInstance
  set p : (Fin d → ℝ) → ℝ × ℝ := fun w => (w ⬝ᵥ u, w ⬝ᵥ u')
  have hpm : Measurable p := (measurable_dot u).prodMk (measurable_dot u')
  set g : (Fin d → ℝ) → ℝ := fun w => f (p w)
  have hgm : Measurable g := hfc.measurable.comp hpm
  have hν : (Programs.stdG (Fin d)).map g = ν := by
    have : g = f ∘ p := rfl
    rw [this, ← Measure.map_map hfc.measurable hpm, map_pair hd u u',
      Measure.map_map hfc.measurable (measurable_chol G)]
    rfl
  have hW : (weightLaw n d).map (fun W i => g (W i)) = Measure.pi fun _ : Fin n => ν := by
    have h := Measure.pi_map_pi (μ := fun _ : Fin n => Programs.stdG (Fin d)) (f := fun _ => g)
      (fun _ => hgm.aemeasurable)
    rw [hν] at h
    exact h
  have hFm : Measurable fun y : Fin n → ℝ => ENNReal.ofReal (((∑ i, y i) / n - c) ^ 2) :=
    ENNReal.measurable_ofReal.comp ((((Finset.measurable_sum _ fun i _ =>
      measurable_pi_apply i).div_const _).sub_const _).pow_const 2)
  have hWm : Measurable fun W : Fin n → Fin d → ℝ => fun i => g (W i) := by
    rw [measurable_pi_iff]
    exact fun i => hgm.comp (measurable_pi_apply i)
  have hmem : MemLp (fun t : ℝ => t) 2 ν :=
    (memLp_map_measure_iff aestronglyMeasurable_id hhm.aemeasurable).mpr (memLp_lip_chol hf G)
  have hL := lintegral_map hFm hWm (μ := weightLaw n d)
  rw [hW, pi_avg_sq_dev ν hmem hn c] at hL
  rw [show (fun W : Fin n → Fin d → ℝ => ENNReal.ofReal (((∑ i, f (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n - c) ^ 2))
      = fun W => ENNReal.ofReal (((∑ i, g (W i)) / n - c) ^ 2) from rfl, ← hL]
  congr 2
  · have := variance_id_map (μ := std2) hhm.aemeasurable
    exact congrArg (· / (n : ℝ)) this
  · have hI : ∫ x, x ∂ν = gauss2 f G :=
      integral_map (f := fun x : ℝ => x) (μ := std2) hhm.aemeasurable aestronglyMeasurable_id
    rw [hI]

/-- The squared distance of two covariances. -/
def covDist (V S : Cov2) : ℝ := (V.a - S.a) ^ 2 + (V.c - S.c) ^ 2 + (V.b - S.b) ^ 2

/-- **Bounded Lipschitz entry** (|f| ≤ M): E(avg − gauss2 f S)² ≤ M²/n + 3 Lf² cholGain S ‖G − S‖². -/
theorem entry_bound {d n : ℕ} (hd : 2 ≤ d) (hn : 0 < n) (u u' : Fin d → ℝ) {f : ℝ × ℝ → ℝ} {Lf M : ℝ}
    (hf : PairLip f Lf) (hM : ∀ y, |f y| ≤ M) (S : Cov2) (hSa : 0 < S.a) (hSd : 0 < S.b - S.c ^ 2 / S.a) :
    ∫⁻ W, ENNReal.ofReal (((∑ i, f (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n - gauss2 f S) ^ 2) ∂(weightLaw n d)
      ≤ ENNReal.ofReal (M ^ 2 / n + 3 * Lf ^ 2 * cholGain S * covDist (gram u u') S) := by
  rw [pair_inner hd hn u u' hf]
  refine ENNReal.ofReal_le_ofReal ?_
  obtain ⟨ha, hb, hc⟩ := gram_nonneg u u'
  have hmean := gauss2_sq_diff hf S (gram u u') hSa hSd ha hb hc
  have hvar : Var[fun z => f (chol (gram u u') z); std2] ≤ M ^ 2 := by
    have hm : Continuous fun z => f (chol (gram u u') z) := hf.continuous.comp (continuous_chol _)
    refine (variance_le_expectation_sq hm.aestronglyMeasurable).trans ?_
    have hi : Integrable (fun z => (fun z => f (chol (gram u u') z)) z ^ 2) std2 :=
      (memLp_lip_chol hf _).integrable_sq
    calc ∫ z, ((fun z => f (chol (gram u u') z)) ^ 2) z ∂std2 ≤ ∫ _z, M ^ 2 ∂std2 := by
          refine integral_mono hi (integrable_const _) fun z => ?_
          simp only [Pi.pow_apply]
          rw [← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) (hM _) 2
      _ = M ^ 2 := by simp
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have := div_le_div_of_nonneg_right hvar hnpos.le
  unfold covDist
  linarith

/-- **Lipschitz test function of the pair** (no boundedness): E(avg − gauss2 f S)² ≤ 4 Lf² (G.a + G.b)/n +
    3 Lf² cholGain S ‖G − S‖². -/
theorem test_bound {d n : ℕ} (hd : 2 ≤ d) (hn : 0 < n) (u u' : Fin d → ℝ) {f : ℝ × ℝ → ℝ} {Lf : ℝ}
    (hf : PairLip f Lf) (S : Cov2) (hSa : 0 < S.a) (hSd : 0 < S.b - S.c ^ 2 / S.a) :
    ∫⁻ W, ENNReal.ofReal (((∑ i, f (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n - gauss2 f S) ^ 2) ∂(weightLaw n d)
      ≤ ENNReal.ofReal (4 * Lf ^ 2 * ((gram u u').a + (gram u u').b) / n
          + 3 * Lf ^ 2 * cholGain S * covDist (gram u u') S) := by
  rw [pair_inner hd hn u u' hf]
  refine ENNReal.ofReal_le_ofReal ?_
  obtain ⟨ha, hb, hc⟩ := gram_nonneg u u'
  have hmean := gauss2_sq_diff hf S (gram u u') hSa hSd ha hb hc
  have hvar := var_lip_chol hf (gram u u') ha hb hc
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have := div_le_div_of_nonneg_right hvar hnpos.le
  unfold covDist
  linarith

lemma measurable_ms_lin {m d : ℕ} (k : ℝ) (b : Fin d → ℝ) (c : ℝ) :
    Measurable fun W : Fin m → Fin d → ℝ => ENNReal.ofReal ((Ops.meanSquare m (Ops.linear k W b) - c) ^ 2) := by
  have hf : Measurable fun W : Fin m → Fin d → ℝ => Ops.linear k W b := by
    rw [measurable_pi_iff]
    intro i
    simp only [Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  have hms : Measurable fun y : Fin m → ℝ => Ops.meanSquare m y := by
    simp only [Ops.meanSquare_eq]
    exact (Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).pow_const 2).div_const _
  exact ENNReal.measurable_ofReal.comp (((hms.comp hf).sub_const _).pow_const 2)

/-- One-input layer, exact, as a lower integral: E(ms(h) − σ² ms(b))² = 2 (σ² ms b)²/m for h = linear(σ/√d) W b. -/
lemma ms_inner {m d : ℕ} (hm : 0 < m) (σ : ℝ) (b : Fin d → ℝ) :
    ∫⁻ W, ENNReal.ofReal ((Ops.meanSquare m (Ops.linear (σ / Real.sqrt d) W b) - σ ^ 2 * Ops.meanSquare d b) ^ 2)
        ∂(weightLaw m d)
      = ENNReal.ofReal (2 * (σ ^ 2 * Ops.meanSquare d b) ^ 2 / m) := by
  have hlaw := map_linear_gaussian (m := m) (σ / Real.sqrt d) b
  rw [factor_sq_sum] at hlaw
  set v : NNReal := (σ ^ 2 * Ops.meanSquare d b).toNNReal
  have hv : (v : ℝ) = σ ^ 2 * Ops.meanSquare d b :=
    Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _))
  have hf : Measurable fun W : Fin m → Fin d → ℝ => Ops.linear (σ / Real.sqrt d) W b := by
    rw [measurable_pi_iff]
    intro i
    simp only [Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  set F : (Fin m → ℝ) → ENNReal := fun y =>
    ENNReal.ofReal (((∑ i, (fun t : ℝ => t ^ 2) (y i)) / m - σ ^ 2 * Ops.meanSquare d b) ^ 2)
  have hF : Measurable F :=
    ENNReal.measurable_ofReal.comp ((((Finset.measurable_sum _ fun i _ =>
      (measurable_pi_apply i).pow_const 2).div_const _).sub_const _).pow_const 2)
  have hfun : (fun W : Fin m → Fin d → ℝ => ENNReal.ofReal ((Ops.meanSquare m (Ops.linear (σ / Real.sqrt d) W b)
      - σ ^ 2 * Ops.meanSquare d b) ^ 2)) = fun W => F (Ops.linear (σ / Real.sqrt d) W b) := by
    funext W
    simp only [F, Ops.meanSquare_eq]
  have hmem : MemLp (fun t : ℝ => t ^ 2) 2 (gaussianReal 0 v) :=
    memLp_two_of_growth (f := fun t : ℝ => t ^ 2) (by fun_prop) (C := 1) (p := 2)
      (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) _
  rw [hfun, ← lintegral_map hF hf, hlaw, pi_avg_sq_dev _ hmem hm, variance_sq_gaussianReal,
    show ∫ x, (fun t : ℝ => t ^ 2) x ∂(gaussianReal 0 v) = v from gaussAvg_sq v, hv, sub_self]
  congr 1
  ring

/-- Polarization: ⟨h, h'⟩ = (ms(h + h') − ms(h − h'))/4. -/
lemma polar (m : ℕ) (h h' : Fin m → ℝ) :
    meanProd m h h' = (Ops.meanSquare m (h + h') - Ops.meanSquare m (h - h')) / 4 := by
  simp only [meanProd, Ops.meanSquare_eq, Pi.add_apply, Pi.sub_apply]
  rw [div_sub_div_same, ← Finset.sum_sub_distrib]
  have e : ∀ i, (h i + h' i) ^ 2 - (h i - h' i) ^ 2 = 4 * (h i * h' i) := fun i => by ring
  simp_rw [e, ← Finset.mul_sum]
  ring

lemma linear_add {m d : ℕ} (k : ℝ) (W : Fin m → Fin d → ℝ) (a a' : Fin d → ℝ) :
    Ops.linear k W (a + a') = Ops.linear k W a + Ops.linear k W a' := by
  funext i
  simp only [Ops.linear_apply, Pi.add_apply, mul_add, Finset.sum_add_distrib, add_mul]

lemma linear_sub {m d : ℕ} (k : ℝ) (W : Fin m → Fin d → ℝ) (a a' : Fin d → ℝ) :
    Ops.linear k W (a - a') = Ops.linear k W a - Ops.linear k W a' := by
  funext i
  simp only [Ops.linear_apply, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

lemma ms_add_sub {d : ℕ} (a a' : Fin d → ℝ) :
    Ops.meanSquare d (a + a') + Ops.meanSquare d (a - a') = 2 * (Ops.meanSquare d a + Ops.meanSquare d a') := by
  simp only [Ops.meanSquare_eq, Pi.add_apply, Pi.sub_apply]
  rw [← add_div, ← Finset.sum_add_distrib, ← add_div, ← Finset.sum_add_distrib, mul_div_assoc']
  congr 1
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **The cross term by polarization**: E(⟨h, h'⟩_m − c)² ≤ 2 (G.a + G.b)²/m + 2 (G.c − c)², G the Gram data
    σ² (ms a, ⟨a, a'⟩, ms a'). -/
theorem cross_bound {m d : ℕ} (hm : 0 < m) (σ : ℝ) (a a' : Fin d → ℝ) (c : ℝ) :
    ∫⁻ W, ENNReal.ofReal ((meanProd m (Ops.linear (σ / Real.sqrt d) W a) (Ops.linear (σ / Real.sqrt d) W a')
        - c) ^ 2) ∂(weightLaw m d)
      ≤ ENNReal.ofReal (2 * (σ ^ 2 * Ops.meanSquare d a + σ ^ 2 * Ops.meanSquare d a') ^ 2 / m
          + 2 * (σ ^ 2 * meanProd d a a' - c) ^ 2) := by
  set k := σ / Real.sqrt d
  set A := σ ^ 2 * Ops.meanSquare d (a + a')
  set B := σ ^ 2 * Ops.meanSquare d (a - a')
  set Dp : (Fin m → Fin d → ℝ) → ℝ := fun W => Ops.meanSquare m (Ops.linear k W (a + a')) - A
  set Dm : (Fin m → Fin d → ℝ) → ℝ := fun W => Ops.meanSquare m (Ops.linear k W (a - a')) - B
  set v := σ ^ 2 * meanProd d a a'
  have hpol : ∀ W, meanProd m (Ops.linear k W a) (Ops.linear k W a') - v = (Dp W - Dm W) / 4 := by
    intro W
    simp only [Dp, Dm, v, A, B]
    rw [polar m, polar d a a', ← linear_add, ← linear_sub]
    ring
  have hpt : ∀ W, ENNReal.ofReal ((meanProd m (Ops.linear k W a) (Ops.linear k W a') - c) ^ 2)
      ≤ ENNReal.ofReal (1 / 4) * ENNReal.ofReal (Dp W ^ 2) + ENNReal.ofReal (1 / 4) * ENNReal.ofReal (Dm W ^ 2)
        + ENNReal.ofReal (2 * (v - c) ^ 2) := by
    intro W
    rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
      ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have e : meanProd m (Ops.linear k W a) (Ops.linear k W a') - c = (Dp W - Dm W) / 4 + (v - c) := by
      rw [← hpol]; ring
    rw [e]
    nlinarith [sq_nonneg ((Dp W - Dm W) / 4 - (v - c)), sq_nonneg (Dp W + Dm W)]
  have hp := ms_inner hm σ (a + a')
  have hmn := ms_inner hm σ (a - a')
  have hmeas_p : Measurable fun W => ENNReal.ofReal (Dp W ^ 2) := measurable_ms_lin k (a + a') A
  have hmeas_m : Measurable fun W => ENNReal.ofReal (Dm W ^ 2) := measurable_ms_lin k (a - a') B
  have hA0 : 0 ≤ A := mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _)
  have hB0 : 0 ≤ B := mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _)
  have hAB : A + B = 2 * (σ ^ 2 * Ops.meanSquare d a + σ ^ 2 * Ops.meanSquare d a') := by
    simp only [A, B]
    rw [← mul_add, ms_add_sub]
    ring
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  calc ∫⁻ W, ENNReal.ofReal ((meanProd m (Ops.linear k W a) (Ops.linear k W a') - c) ^ 2) ∂(weightLaw m d)
      ≤ ∫⁻ W, (ENNReal.ofReal (1 / 4) * ENNReal.ofReal (Dp W ^ 2)
          + ENNReal.ofReal (1 / 4) * ENNReal.ofReal (Dm W ^ 2) + ENNReal.ofReal (2 * (v - c) ^ 2))
          ∂(weightLaw m d) := lintegral_mono hpt
    _ = ENNReal.ofReal (1 / 4) * ENNReal.ofReal (2 * A ^ 2 / m)
          + ENNReal.ofReal (1 / 4) * ENNReal.ofReal (2 * B ^ 2 / m) + ENNReal.ofReal (2 * (v - c) ^ 2) := by
        rw [lintegral_add_right _ measurable_const, lintegral_add_left (hmeas_p.const_mul _),
          lintegral_const_mul _ hmeas_p, lintegral_const_mul _ hmeas_m, lintegral_const, measure_univ, mul_one]
        rw [hp, hmn]
    _ = ENNReal.ofReal ((A ^ 2 + B ^ 2) / (2 * m) + 2 * (v - c) ^ 2) := by
        rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
          ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
        congr 1
        field_simp
        ring
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        have : A ^ 2 + B ^ 2 ≤ (A + B) ^ 2 := by nlinarith
        rw [hAB] at this
        have h2 : (A ^ 2 + B ^ 2) / (2 * m) ≤ (2 * (σ ^ 2 * Ops.meanSquare d a + σ ^ 2 * Ops.meanSquare d a')) ^ 2
            / (2 * m) := div_le_div_of_nonneg_right this (by positivity)
        have h3 : (2 * (σ ^ 2 * Ops.meanSquare d a + σ ^ 2 * Ops.meanSquare d a')) ^ 2 / (2 * m)
            = 2 * (σ ^ 2 * Ops.meanSquare d a + σ ^ 2 * Ops.meanSquare d a') ^ 2 / m := by
          field_simp
        linarith

end TensorEngine.Rates
