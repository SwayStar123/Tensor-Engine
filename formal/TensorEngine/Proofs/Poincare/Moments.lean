/- Gaussian moment bound for Euclidean-Lipschitz functions, `‖F - E F‖_{2r} ≤ r K`: the moment recursion
   `E Y^(2r) ≤ (E |Y|^r)² + r² K² E Y^(2r-2)` from the `C¹` Poincare inequality applied to `Y^r`, induction
   on `r` for smooth functions, then mollification. -/
import Mathlib.Probability.Moments.Variance
import TensorEngine.Proofs.Poincare.Lipschitz

open MeasureTheory ProbabilityTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Poincare

variable {n : ℕ} {K : ℝ}

private lemma integrable_even_pow {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) (c : ℝ) (k : ℕ) :
    Integrable (fun x => (F x - c) ^ (2 * k)) (gaussPi n) := by
  simpa [(even_two_mul k).pow_abs] using hF.integrable_abs_pow c (2 * k)

private lemma coordPartial_pow {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ 1 G) (m : ℝ) (s : ℕ)
    (i : Fin n) (x : Fin n → ℝ) :
    coordPartial (fun y => (G y - m) ^ (s + 1)) i x =
      (s + 1) * (G x - m) ^ s * coordPartial G i x := by
  have h1 : HasFDerivAt (fun y => G y - m) (fderiv ℝ G x) x :=
    ((hG.differentiable one_ne_zero x).hasFDerivAt).sub_const m
  have h2 := (hasDerivAt_pow (s + 1) (G x - m)).comp_hasFDerivAt x h1
  have h3 : fderiv ℝ (fun y => (G y - m) ^ (s + 1)) x = _ := h2.fderiv
  simp only [coordPartial, h3, smul_apply, smul_eq_mul]
  push_cast
  ring

/-- The moment recursion for smooth Lipschitz `G`, with `Y = G - E G`. -/
private lemma moment_recursion {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G) (hL : EuclLip K G) (s : ℕ) :
    ∫ x, (G x - ∫ y, G y ∂gaussPi n) ^ (2 * s + 2) ∂gaussPi n ≤
      (∫ x, |G x - ∫ y, G y ∂gaussPi n| ^ (s + 1) ∂gaussPi n) ^ 2 +
        ((s + 1) * K) ^ 2 * ∫ x, (G x - ∫ y, G y ∂gaussPi n) ^ (2 * s) ∂gaussPi n := by
  set m := ∫ y, G y ∂gaussPi n
  have hG1 : ContDiff ℝ 1 G := hG.of_le (by exact_mod_cast le_top)
  set P : (Fin n → ℝ) → ℝ := fun x => (G x - m) ^ (s + 1) with hP
  have hP1 : ContDiff ℝ 1 P := (hG1.sub contDiff_const).pow _
  have hgrad : ∀ x i, coordPartial G i x ^ 2 ≤ K ^ 2 := fun x i =>
    (Finset.single_le_sum (f := fun j => coordPartial G j x ^ 2) (fun j _ => sq_nonneg _)
      (Finset.mem_univ i)).trans (euclLip_gradient_bound hL (hG1.differentiable one_ne_zero x))
  have hY2 := integrable_even_pow hL m (s + 1)
  have hP2 : Integrable (fun x => P x ^ 2) (gaussPi n) := by
    refine hY2.congr (Filter.Eventually.of_forall fun x => ?_)
    simp only [hP]
    ring
  have hMem : MemLp P 2 (gaussPi n) :=
    (memLp_two_iff_integrable_sq hP1.continuous.aestronglyMeasurable).2 hP2
  have hdP : ∀ i x, coordPartial P i x ^ 2 ≤ ((s + 1) * K) ^ 2 * (G x - m) ^ (2 * s) := by
    intro i x
    rw [hP, coordPartial_pow hG1 m s i x]
    have : ((s + 1 : ℝ) * (G x - m) ^ s * coordPartial G i x) ^ 2 =
        ((s + 1) * (G x - m) ^ s) ^ 2 * coordPartial G i x ^ 2 := by ring
    rw [this]
    calc _ ≤ ((s + 1 : ℝ) * (G x - m) ^ s) ^ 2 * K ^ 2 := mul_le_mul_of_nonneg_left (hgrad x i) (sq_nonneg _)
      _ = _ := by ring
  have hbd := (integrable_even_pow hL m s).const_mul (((s + 1) * K) ^ 2)
  have hcont : ∀ i, Continuous (coordPartial P i) := fun i => continuous_coordPartial hP1 i
  have hdMem : ∀ i, MemLp (coordPartial P i) 2 (gaussPi n) := fun i =>
    (memLp_two_iff_integrable_sq (hcont i).aestronglyMeasurable).2
      (hbd.mono' ((hcont i).pow 2).aestronglyMeasurable
        (Filter.Eventually.of_forall fun x => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          exact hdP i x))
  have hPoin := poincare_smooth hP1 hMem hdMem
  have hvar : gvar (gaussPi n) P = ∫ x, P x ^ 2 ∂gaussPi n - (∫ x, P x ∂gaussPi n) ^ 2 := by
    have := variance_eq_sub (μ := gaussPi n) hMem
    rw [variance_eq_integral hMem.aemeasurable] at this
    simpa [gvar] using this
  have hsum : ∑ i, ∫ x, coordPartial P i x ^ 2 ∂gaussPi n ≤
      ((s + 1) * K) ^ 2 * ∫ x, (G x - m) ^ (2 * s) ∂gaussPi n := by
    rw [← integral_const_mul, ← integral_finsetSum _ fun i _ => (hdMem i).integrable_sq]
    exact integral_mono (integrable_finsetSum _ fun i _ => (hdMem i).integrable_sq) hbd
      fun x => by
        have h1 : ∑ i, coordPartial P i x ^ 2 =
            ((s + 1 : ℝ) * (G x - m) ^ s) ^ 2 * ∑ i, coordPartial G i x ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [hP, coordPartial_pow hG1 m s i x]
          ring
        calc _ = ((s + 1 : ℝ) * (G x - m) ^ s) ^ 2 * ∑ i, coordPartial G i x ^ 2 := h1
          _ ≤ ((s + 1 : ℝ) * (G x - m) ^ s) ^ 2 * K ^ 2 := by
              gcongr
              exact euclLip_gradient_bound hL (hG1.differentiable one_ne_zero x)
          _ = _ := by ring
  have habs : (∫ x, P x ∂gaussPi n) ^ 2 ≤ (∫ x, |G x - m| ^ (s + 1) ∂gaussPi n) ^ 2 := by
    refine sq_le_sq.2 ?_
    refine (abs_integral_le_integral_abs).trans (le_abs_self _ |>.trans' ?_)
    simp [hP, abs_pow]
  have h2 : ∫ x, P x ^ 2 ∂gaussPi n = ∫ x, (G x - m) ^ (2 * s + 2) ∂gaussPi n := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    simp only [hP]
    ring
  linarith [hvar ▸ hPoin, hsum]

private lemma two_mul_pow_le (s : ℕ) (hs : 1 ≤ s) : 2 * (s : ℝ) ^ s ≤ ((s : ℝ) + 1) ^ s := by
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have hpos : 0 ≤ 1 / (s : ℝ) := by positivity
  have hB := one_add_mul_le_pow (a := 1 / (s : ℝ)) (by linarith) s
  have h1 : (s : ℝ) * (1 / s) = 1 := by field_simp
  have h2 : (s : ℝ) + 1 = s * (1 + 1 / s) := by field_simp
  rw [h2, mul_pow]
  nlinarith [pow_pos hs0 s]

/-- `s^(2s) (1 + (s+1)²) ≤ (s+1)^(2s+2)`: the arithmetic of the induction step. -/
private lemma step_arith (s : ℕ) (hs : 1 ≤ s) :
    (s : ℝ) ^ (2 * s) * (1 + ((s : ℝ) + 1) ^ 2) ≤ ((s : ℝ) + 1) ^ (2 * s + 2) := by
  have h := two_mul_pow_le s hs
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have h4 : 4 * (s : ℝ) ^ (2 * s) ≤ ((s : ℝ) + 1) ^ (2 * s) := by
    have := pow_le_pow_left₀ (by positivity) h 2
    rw [← pow_mul, mul_comm s 2] at this
    have e : (2 * (s : ℝ) ^ s) ^ 2 = 4 * (s : ℝ) ^ (2 * s) := by ring
    linarith
  have hq : (1 : ℝ) + ((s : ℝ) + 1) ^ 2 ≤ 4 * ((s : ℝ) + 1) ^ 2 := by nlinarith
  calc (s : ℝ) ^ (2 * s) * (1 + ((s : ℝ) + 1) ^ 2) ≤ (s : ℝ) ^ (2 * s) * (4 * ((s : ℝ) + 1) ^ 2) := by
        gcongr
    _ = (4 * (s : ℝ) ^ (2 * s)) * ((s : ℝ) + 1) ^ 2 := by ring
    _ ≤ ((s : ℝ) + 1) ^ (2 * s) * ((s : ℝ) + 1) ^ 2 := by gcongr
    _ = _ := by ring

private lemma amgm {a b l : ℝ} (hl : 0 < l) : a * b ≤ l / 2 * a ^ 2 + 1 / (2 * l) * b ^ 2 := by
  have h : 0 ≤ (l * a - b) ^ 2 / (2 * l) := by positivity
  have : (l * a - b) ^ 2 / (2 * l) = l / 2 * a ^ 2 + 1 / (2 * l) * b ^ 2 - a * b := by
    field_simp
    ring
  linarith

/-- Moment bound for smooth Lipschitz functions, by induction on `r`. -/
private lemma moment_smooth {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G) (hL : EuclLip K G)
    (hK : 0 < K) (r : ℕ) (hr : 1 ≤ r) :
    ∫ x, (G x - ∫ y, G y ∂gaussPi n) ^ (2 * r) ∂gaussPi n ≤ (r * K) ^ (2 * r) := by
  set m := ∫ y, G y ∂gaussPi n
  have hvar : ∫ x, (G x - m) ^ 2 ∂gaussPi n ≤ K ^ 2 := gaussian_poincare_lipschitz hL
  induction r, hr using Nat.le_induction with
  | base => simpa using hvar
  | succ s hs ih =>
    have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
    set c : ℝ := (s * K) ^ s with hc
    have hcpos : 0 < c := by positivity
    have hlam : 0 < K / c := by positivity
    have hint1 := integrable_even_pow hL m s
    have hint2 := integrable_even_pow hL m 1
    have hmid : ∫ x, |G x - m| ^ (s + 1) ∂gaussPi n ≤ K * c := by
      calc _ ≤ ∫ x, (K / c / 2 * (G x - m) ^ (2 * s) + 1 / (2 * (K / c)) * (G x - m) ^ 2) ∂gaussPi n := by
            refine integral_mono (hL.integrable_abs_pow m (s + 1))
              ((hint1.const_mul _).add (by simpa using hint2.const_mul (1 / (2 * (K / c))))) fun x => ?_
            have := amgm (a := |G x - m| ^ s) (b := |G x - m|) hlam
            simp only
            rw [← pow_succ] at this
            refine this.trans_eq ?_
            rw [← pow_mul, mul_comm s 2, (even_two_mul s).pow_abs, sq_abs]
        _ = K / c / 2 * ∫ x, (G x - m) ^ (2 * s) ∂gaussPi n +
              1 / (2 * (K / c)) * ∫ x, (G x - m) ^ 2 ∂gaussPi n := by
            rw [integral_add (hint1.const_mul _) (by simpa using hint2.const_mul (1 / (2 * (K / c)))),
              integral_const_mul, integral_const_mul]
        _ ≤ K / c / 2 * c ^ 2 + 1 / (2 * (K / c)) * K ^ 2 := by
            have : ∫ x, (G x - m) ^ (2 * s) ∂gaussPi n ≤ c ^ 2 := by
              simpa [hc, ← pow_mul, mul_comm] using ih
            gcongr
        _ = K * c := by
            field_simp
            ring
    have hrec := moment_recursion hG hL s
    have hsq : (∫ x, |G x - m| ^ (s + 1) ∂gaussPi n) ^ 2 ≤ (K * c) ^ 2 :=
      pow_le_pow_left₀ (integral_nonneg fun x => by positivity) hmid 2
    have hc2 : c ^ 2 = (s : ℝ) ^ (2 * s) * K ^ (2 * s) := by
      rw [hc, ← pow_mul, mul_comm s 2, mul_pow]
    have hih : ∫ x, (G x - m) ^ (2 * s) ∂gaussPi n ≤ c ^ 2 := by
      simpa [hc, ← pow_mul, mul_comm] using ih
    have hK2 : K ^ (2 * s + 2) = K ^ (2 * s) * K ^ 2 := pow_add _ _ _
    have := step_arith s hs
    calc _ ≤ (K * c) ^ 2 + ((s + 1) * K) ^ 2 * c ^ 2 := by
          refine hrec.trans ?_
          gcongr
      _ = K ^ (2 * s + 2) * ((s : ℝ) ^ (2 * s) * (1 + ((s : ℝ) + 1) ^ 2)) := by
          rw [mul_pow, hc2, hK2]
          ring
      _ ≤ K ^ (2 * s + 2) * ((s : ℝ) + 1) ^ (2 * s + 2) := by gcongr
      _ = _ := by
          push_cast
          rw [mul_pow, show 2 * (s + 1) = 2 * s + 2 by ring, mul_comm]

private lemma pow_add_le {x d η : ℝ} (hx : 0 ≤ x) (hd : 0 ≤ d) (hη : 0 < η) (m : ℕ) :
    (x + d) ^ (m + 1) ≤ (1 + η) ^ m * x ^ (m + 1) + (1 + 1 / η) ^ m * d ^ (m + 1) := by
  have hθ : 0 < 1 / (1 + η) := by positivity
  have hφ : 0 < η / (1 + η) := by positivity
  have hsum : 1 / (1 + η) + η / (1 + η) = 1 := by field_simp
  have h := (convexOn_pow (m + 1)).2 (x := x / (1 / (1 + η))) (y := d / (η / (1 + η)))
    (Set.mem_Ici.2 (by positivity)) (Set.mem_Ici.2 (by positivity)) hθ.le hφ.le hsum
  simp only [smul_eq_mul] at h
  have e1 : 1 / (1 + η) * (x / (1 / (1 + η))) + η / (1 + η) * (d / (η / (1 + η))) = x + d := by
    field_simp
  have e2 : 1 / (1 + η) * (x / (1 / (1 + η))) ^ (m + 1) = (1 + η) ^ m * x ^ (m + 1) := by
    have : x / (1 / (1 + η)) = (1 + η) * x := by field_simp
    rw [this, mul_pow, pow_succ]
    field_simp
  have e3 : η / (1 + η) * (d / (η / (1 + η))) ^ (m + 1) = (1 + 1 / η) ^ m * d ^ (m + 1) := by
    have ha : d / (η / (1 + η)) = (1 + η) / η * d := by field_simp
    have hb : 1 + 1 / η = (1 + η) / η := by
      field_simp
      ring
    rw [ha, hb, mul_pow, pow_succ]
    field_simp
  rwa [e1, e2, e3] at h

private lemma exists_pos_lt {f : ℝ → ℝ} (hf : Continuous f) {b : ℝ} (h : f 0 < b) :
    ∃ η, 0 < η ∧ f η < b := by
  obtain ⟨ε, hε, hd⟩ := Metric.eventually_nhds_iff.1 ((hf.tendsto 0).eventually (gt_mem_nhds h))
  exact ⟨ε / 2, half_pos hε, hd (by rw [Real.dist_eq, sub_zero, abs_of_pos (half_pos hε)]; linarith)⟩

/-- **Gaussian moment bound** for Euclidean-Lipschitz functions: `‖F - E F‖_{2r} ≤ r K`. -/
theorem gaussian_lipschitz_moment {F : (Fin n → ℝ) → ℝ} (hK : 0 ≤ K) (hF : EuclLip K F) (r : ℕ)
    (hr : 1 ≤ r) :
    ∫ x, (F x - ∫ y, F y ∂gaussPi n) ^ (2 * r) ∂gaussPi n ≤ (r * K) ^ (2 * r) := by
  rcases hK.eq_or_lt with rfl | hK
  · have hc : F = fun _ => F 0 := funext fun x => by
      have := hF x 0
      simp only [zero_mul] at this
      linarith [abs_nonneg (F x - F 0), (abs_nonpos_iff.1 this)]
    rw [hc]
    simp
  have hp : 2 * r = (2 * r - 1) + 1 := by omega
  have hr2 : 2 * r ≠ 0 := by omega
  set M : ℝ := (r * K) ^ (2 * r)
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  obtain ⟨η, hη, hηM⟩ := exists_pos_lt (f := fun η => (1 + η) ^ (2 * r - 1) * M)
    (by fun_prop) (b := M + δ / 2) (by simp; linarith)
  obtain ⟨ε, hε, hεC⟩ := exists_pos_lt (f := fun ε => (1 + 1 / η) ^ (2 * r - 1) * (2 * ε) ^ (2 * r))
    (by fun_prop) (b := δ / 2) (by simp [hr2]; linarith)
  obtain ⟨G, hG, hL, hGF⟩ := exists_smooth_euclLip hF hε
  set mG := ∫ y, G y ∂gaussPi n
  set mF := ∫ y, F y ∂gaussPi n
  have hm : |mF - mG| ≤ ε := by
    have h := norm_integral_le_of_norm_le_const (μ := gaussPi n) (f := fun x => F x - G x) (C := ε)
      (Filter.Eventually.of_forall fun x => by simpa [Real.norm_eq_abs, abs_sub_comm] using hGF x)
    have hFi : Integrable F (gaussPi n) := (hF.memLp 1 (by simp)).integrable le_rfl
    have hGi : Integrable G (gaussPi n) := (hL.memLp 1 (by simp)).integrable le_rfl
    rw [integral_sub hFi hGi] at h
    simpa using h
  have hpt : ∀ x, (F x - mF) ^ (2 * r) ≤
      (1 + η) ^ (2 * r - 1) * (G x - mG) ^ (2 * r) + (1 + 1 / η) ^ (2 * r - 1) * (2 * ε) ^ (2 * r) := by
    intro x
    have hD : |F x - mF| ≤ |G x - mG| + 2 * ε := by
      have h1 : F x - mF = (G x - mG) + (F x - G x) + (mG - mF) := by ring
      have := hGF x
      rw [abs_sub_comm] at this
      calc _ ≤ |G x - mG| + |F x - G x| + |mG - mF| := by
            rw [h1]
            exact (abs_add_le _ _).trans (by gcongr; exact abs_add_le _ _)
        _ ≤ _ := by rw [abs_sub_comm mG mF] at *; linarith
    calc (F x - mF) ^ (2 * r) = |F x - mF| ^ (2 * r) := ((even_two_mul r).pow_abs _).symm
      _ ≤ (|G x - mG| + 2 * ε) ^ (2 * r) := pow_le_pow_left₀ (abs_nonneg _) hD _
      _ ≤ _ := by
          rw [hp]
          refine (pow_add_le (abs_nonneg _) (by positivity) hη _).trans_eq ?_
          rw [← hp, (even_two_mul r).pow_abs]
  have hGm := moment_smooth hG hL hK r hr
  calc _ ≤ ∫ x, ((1 + η) ^ (2 * r - 1) * (G x - mG) ^ (2 * r) +
        (1 + 1 / η) ^ (2 * r - 1) * (2 * ε) ^ (2 * r)) ∂gaussPi n :=
        integral_mono (integrable_even_pow hF mF r)
          (((integrable_even_pow hL mG r).const_mul _).add (integrable_const _)) hpt
    _ = (1 + η) ^ (2 * r - 1) * ∫ x, (G x - mG) ^ (2 * r) ∂gaussPi n +
        (1 + 1 / η) ^ (2 * r - 1) * (2 * ε) ^ (2 * r) := by
        rw [integral_add ((integrable_even_pow hL mG r).const_mul _) (integrable_const _),
          integral_const_mul]
        simp
    _ ≤ (1 + η) ^ (2 * r - 1) * M + (1 + 1 / η) ^ (2 * r - 1) * (2 * ε) ^ (2 * r) := by gcongr
    _ ≤ M + δ := by linarith

end TensorEngine.Poincare
