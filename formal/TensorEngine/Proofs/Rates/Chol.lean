/- Perturbation of the Cholesky factor of a 2 × 2 covariance and the resulting Lipschitz bound for Gaussian pair
   averages: for a limit covariance S with S.a > 0 and S.a S.b > S.c², and ANY empirical covariance V (V.a, V.b ≥ 0,
   V.c² ≤ V.a V.b), the squared distance of the Cholesky factors is ≤ cholGain S · ‖V − S‖² (only S appears in
   denominators: a local quadratic bound and a global linear-growth bound, combined), so
   (gauss2 f V − gauss2 f S)² ≤ 3 Lf² cholGain S ‖V − S‖² for Lf-Lipschitz f. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.Proofs.Rates.PairDefs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Rates

/-- |√v − √w|² ≤ |v − w|. -/
lemma sq_abs_sqrt_sub_le {v w : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) :
    |Real.sqrt v - Real.sqrt w| ^ 2 ≤ |v - w| := by
  have hsv := Real.sqrt_nonneg v
  have hsw := Real.sqrt_nonneg w
  have h0 : v - w = (Real.sqrt v - Real.sqrt w) * (Real.sqrt v + Real.sqrt w) := by
    nlinarith [Real.sq_sqrt hv, Real.sq_sqrt hw]
  rw [h0, abs_mul, abs_of_nonneg (by linarith : 0 ≤ Real.sqrt v + Real.sqrt w), sq]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  rcases le_total (Real.sqrt v) (Real.sqrt w) with h | h
  · rw [abs_of_nonpos (by linarith)]; linarith
  · rw [abs_of_nonneg (by linarith)]; linarith

set_option maxHeartbeats 1000000 in
/-- **Cholesky perturbation.** (√V.a − √S.a)² + (αV − αS)² + (βV − βS)² ≤ cholGain S · ‖V − S‖², α = c/√a,
    β = √(b − c²/a), for S.a > 0, S.b − S.c²/S.a > 0 and any V with V.a, V.b ≥ 0, V.c² ≤ V.a V.b. -/
theorem chol_perturb (S V : Cov2) (hSa : 0 < S.a) (hSd : 0 < S.b - S.c ^ 2 / S.a) (hVa : 0 ≤ V.a)
    (hVb : 0 ≤ V.b) (hVc : V.c ^ 2 ≤ V.a * V.b) :
    (Real.sqrt V.a - Real.sqrt S.a) ^ 2 + (V.c / Real.sqrt V.a - S.c / Real.sqrt S.a) ^ 2
      + (Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)) ^ 2
      ≤ cholGain S * ((V.a - S.a) ^ 2 + (V.c - S.c) ^ 2 + (V.b - S.b) ^ 2) := by
  -- notation
  have hcS : 0 ≤ S.c ^ 2 / S.a := div_nonneg (sq_nonneg _) hSa.le
  have hSb : 0 < S.b := by linarith
  set sa := Real.sqrt S.a with hsa
  set sb := Real.sqrt S.b with hsb
  have hsa0 : 0 < sa := Real.sqrt_pos.mpr hSa
  have hsb0 : 0 < sb := Real.sqrt_pos.mpr hSb
  set αs := S.c / sa with hαs
  set βs := Real.sqrt (S.b - S.c ^ 2 / S.a) with hβs
  have hβs0 : 0 < βs := Real.sqrt_pos.mpr hSd
  set va := Real.sqrt V.a with hva
  have hva0 : 0 ≤ va := Real.sqrt_nonneg _
  set α := V.c / va with hα
  set β := Real.sqrt (V.b - V.c ^ 2 / V.a) with hβ
  have hβ0 : 0 ≤ β := Real.sqrt_nonneg _
  set Δa := V.a - S.a
  set Δc := V.c - S.c
  set Δb := V.b - S.b
  set x := |Δa| + |Δc| + |Δb| with hx
  have hx0 : 0 ≤ x := by positivity
  -- facts about the empirical factor
  have hα2 : α ^ 2 = V.c ^ 2 / V.a := by rw [hα, div_pow, Real.sq_sqrt hVa]
  have hα2b : α ^ 2 ≤ V.b := by
    rw [hα2]
    rcases hVa.lt_or_eq with h | h
    · rw [div_le_iff₀ h]; linarith
    · rw [← h, div_zero]; exact hVb
  have hvaα : va * α = V.c := by
    rcases hVa.lt_or_eq with h | h
    · have : va ≠ 0 := (Real.sqrt_pos.mpr h).ne'
      rw [hα]; field_simp
    · have hc0 : V.c = 0 := by
        have : V.c ^ 2 ≤ 0 := by rw [← h, zero_mul] at hVc; exact hVc
        exact pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm this (sq_nonneg _))
      rw [hα, hc0, zero_div, mul_zero]
  have hβ2 : β ^ 2 = V.b - α ^ 2 := by rw [hβ, Real.sq_sqrt (by rw [← hα2]; linarith), hα2]
  have hβs2 : βs ^ 2 = S.b - αs ^ 2 := by
    rw [hβs, Real.sq_sqrt hSd.le, hαs, div_pow, Real.sq_sqrt hSa.le]
  have hsaαs : sa * αs = S.c := by rw [hαs]; field_simp
  -- d1
  have hd1 : |va - sa| ≤ |Δa| / sa := abs_sqrt_sub_le hVa hSa
  have hd1sq : |va - sa| ^ 2 ≤ |Δa| := sq_abs_sqrt_sub_le hVa hSa.le
  set eb := |Real.sqrt V.b - sb|
  have heb : eb ≤ |Δb| / sb := abs_sqrt_sub_le hVb hSb
  have hebsq : eb ^ 2 ≤ |Δb| := sq_abs_sqrt_sub_le hVb hSb.le
  have heb0 : 0 ≤ eb := abs_nonneg _
  -- dα
  have habsα : |α| ≤ sb + eb := by
    have h1 : |α| ≤ Real.sqrt V.b := Real.abs_le_sqrt hα2b
    have h2 : Real.sqrt V.b ≤ sb + eb := by
      have := le_abs_self (Real.sqrt V.b - sb)
      linarith
    linarith
  set cα := (1 + sb / sa) / sa with hcα
  have hcα0 : 0 ≤ cα := by positivity
  have hdα : |α - αs| ≤ cα * x := by
    have hkey : sa * (α - αs) = (sa - va) * α + Δc := by
      have : sa * (α - αs) = sa * α - S.c := by rw [mul_sub, hsaαs]
      rw [this]
      have : (sa - va) * α + Δc = sa * α - va * α + V.c - S.c := by ring
      rw [this, hvaα]
      ring
    have h1 : sa * |α - αs| ≤ |va - sa| * (sb + eb) + |Δc| := by
      rw [← abs_of_pos hsa0, ← abs_mul, abs_of_pos hsa0, hkey]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_sub_comm sa va]
      gcongr
    have h2 : |va - sa| * eb ≤ (|Δa| + |Δb|) / 2 := by
      have := two_mul_le_add_sq |va - sa| eb
      linarith
    have h3 : |va - sa| * sb ≤ sb / sa * |Δa| := by
      calc |va - sa| * sb ≤ |Δa| / sa * sb := mul_le_mul_of_nonneg_right hd1 hsb0.le
        _ = sb / sa * |Δa| := by ring
    have h4 : sa * |α - αs| ≤ (sb / sa + 1) * x := by
      have hΔa := abs_nonneg Δa
      have hΔb := abs_nonneg Δb
      have hΔc := abs_nonneg Δc
      have hsbsa : 0 ≤ sb / sa := by positivity
      have h1' := h1
      rw [mul_add] at h1'
      have hax : |Δa| ≤ x := by rw [hx]; linarith
      have h5 : sb / sa * |Δa| ≤ sb / sa * x := mul_le_mul_of_nonneg_left hax hsbsa
      have h6 : (|Δa| + |Δb|) / 2 + |Δc| ≤ x := by rw [hx]; linarith
      linarith
    rw [hcα, div_mul_eq_mul_div, le_div_iff₀ hsa0]
    linarith
  -- dβ
  set cβ := (1 + 2 * |αs| * cα + cα ^ 2) / βs + 2 * sb + 1 / sb with hcβ
  have hdβ : |β - βs| ≤ cβ * x := by
    have hloc : |β - βs| ≤ (x + cα * x * (2 * |αs| + cα * x)) / βs := by
      rw [le_div_iff₀ hβs0]
      have hprod : |β - βs| * (β + βs) = |β ^ 2 - βs ^ 2| := by
        rw [show β ^ 2 - βs ^ 2 = (β - βs) * (β + βs) by ring, abs_mul,
          abs_of_nonneg (show 0 ≤ β + βs by linarith)]
      have h1 : |β - βs| * βs ≤ |β ^ 2 - βs ^ 2| := by
        rw [← hprod]
        exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
      refine h1.trans ?_
      rw [hβ2, hβs2, show V.b - α ^ 2 - (S.b - αs ^ 2) = Δb - (α - αs) * (α + αs) by ring]
      refine (abs_sub _ _).trans ?_
      rw [abs_mul]
      have hαα : |α + αs| ≤ 2 * |αs| + cα * x := by
        have : |α + αs| ≤ |α - αs| + 2 * |αs| := by
          calc |α + αs| = |(α - αs) + 2 * αs| := by ring_nf
            _ ≤ |α - αs| + |2 * αs| := abs_add_le _ _
            _ = |α - αs| + 2 * |αs| := by rw [abs_mul, abs_two]
        linarith
      have hb : |Δb| ≤ x := by rw [hx]; linarith [abs_nonneg Δa, abs_nonneg Δc]
      have := mul_le_mul hdα hαα (abs_nonneg _) (by positivity)
      linarith
    have hglob : |β - βs| ≤ 2 * sb + |Δb| / sb := by
      have hβle : β ≤ Real.sqrt V.b := Real.sqrt_le_sqrt (by linarith [sq_nonneg α, hβ2])
      have hβsle : βs ≤ sb := Real.sqrt_le_sqrt (by linarith)
      have : Real.sqrt V.b ≤ sb + eb := by have := le_abs_self (Real.sqrt V.b - sb); linarith
      rw [abs_le]
      constructor <;> linarith
    have hA : 0 ≤ (1 + 2 * |αs| * cα + cα ^ 2) / βs := by positivity
    have hB : 0 ≤ 2 * sb + 1 / sb := by positivity
    rcases le_or_gt x 1 with hx1 | hx1
    · refine hloc.trans ?_
      have : x + cα * x * (2 * |αs| + cα * x) ≤ (1 + 2 * |αs| * cα + cα ^ 2) * x := by
        have : cα ^ 2 * x * x ≤ cα ^ 2 * x := by
          have := mul_le_mul_of_nonneg_left hx1 (mul_nonneg (sq_nonneg cα) hx0)
          linarith
        have e1 : x + cα * x * (2 * |αs| + cα * x) = x + 2 * |αs| * cα * x + cα ^ 2 * x * x := by ring
        have e2 : (1 + 2 * |αs| * cα + cα ^ 2) * x = x + 2 * |αs| * cα * x + cα ^ 2 * x := by ring
        rw [e1, e2]
        linarith
      calc (x + cα * x * (2 * |αs| + cα * x)) / βs ≤ (1 + 2 * |αs| * cα + cα ^ 2) * x / βs :=
            div_le_div_of_nonneg_right this hβs0.le
        _ = (1 + 2 * |αs| * cα + cα ^ 2) / βs * x := by ring
        _ ≤ cβ * x := by
            have := mul_nonneg hB hx0
            have e : ((1 + 2 * |αs| * cα + cα ^ 2) / βs + 2 * sb + 1 / sb) * x
                = (1 + 2 * |αs| * cα + cα ^ 2) / βs * x + (2 * sb + 1 / sb) * x := by ring
            rw [hcβ, e]
            linarith
    · refine hglob.trans ?_
      have hb : |Δb| ≤ x := by rw [hx]; linarith [abs_nonneg Δa, abs_nonneg Δc]
      have : 2 * sb + |Δb| / sb ≤ (2 * sb + 1 / sb) * x := by
        have h1 : |Δb| / sb ≤ x / sb := div_le_div_of_nonneg_right hb hsb0.le
        have h2 : 2 * sb * 1 ≤ 2 * sb * x := mul_le_mul_of_nonneg_left hx1.le (by positivity)
        have h3 : x / sb = 1 / sb * x := by ring
        have h4 : (2 * sb + 1 / sb) * x = 2 * sb * x + 1 / sb * x := by ring
        rw [h4]
        linarith
      have := mul_nonneg hA hx0
      have e : ((1 + 2 * |αs| * cα + cα ^ 2) / βs + 2 * sb + 1 / sb) * x
          = (1 + 2 * |αs| * cα + cα ^ 2) / βs * x + (2 * sb + 1 / sb) * x := by ring
      rw [hcβ, e]
      linarith
  -- assemble
  have hx2 : x ^ 2 ≤ 3 * (Δa ^ 2 + Δc ^ 2 + Δb ^ 2) := by
    have h3 : (|Δa| + |Δc| + |Δb|) ^ 2 ≤ 3 * (|Δa| ^ 2 + |Δc| ^ 2 + |Δb| ^ 2) := by
      nlinarith [sq_nonneg (|Δa| - |Δb|), sq_nonneg (|Δa| - |Δc|), sq_nonneg (|Δb| - |Δc|)]
    rw [hx]
    rwa [sq_abs, sq_abs, sq_abs] at h3
  have hd1x : (va - sa) ^ 2 ≤ x ^ 2 / S.a := by
    have hax : |Δa| ≤ x := by rw [hx]; linarith [abs_nonneg Δb, abs_nonneg Δc]
    have : |va - sa| ≤ x / sa := hd1.trans (div_le_div_of_nonneg_right hax hsa0.le)
    have h := pow_le_pow_left₀ (abs_nonneg _) this 2
    rwa [sq_abs, div_pow, Real.sq_sqrt hSa.le] at h
  have hdαx : (α - αs) ^ 2 ≤ cα ^ 2 * x ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg _) hdα 2
    rwa [sq_abs, mul_pow] at h
  have hdβx : (β - βs) ^ 2 ≤ cβ ^ 2 * x ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg _) hdβ 2
    rwa [sq_abs, mul_pow] at h
  have hG : cholGain S = 3 * (1 / S.a + cα ^ 2 + cβ ^ 2) := rfl
  rw [hG]
  have hpos : 0 ≤ 1 / S.a + cα ^ 2 + cβ ^ 2 := by positivity
  calc (va - sa) ^ 2 + (α - αs) ^ 2 + (β - βs) ^ 2 ≤ (1 / S.a + cα ^ 2 + cβ ^ 2) * x ^ 2 := by
        have e : (1 / S.a + cα ^ 2 + cβ ^ 2) * x ^ 2 = x ^ 2 / S.a + cα ^ 2 * x ^ 2 + cβ ^ 2 * x ^ 2 := by ring
        rw [e]
        linarith
    _ ≤ (1 / S.a + cα ^ 2 + cβ ^ 2) * (3 * (Δa ^ 2 + Δc ^ 2 + Δb ^ 2)) :=
        mul_le_mul_of_nonneg_left hx2 hpos
    _ = 3 * (1 / S.a + cα ^ 2 + cβ ^ 2) * (Δa ^ 2 + Δc ^ 2 + Δb ^ 2) := by ring

end TensorEngine.Rates
