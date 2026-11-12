/- Arithmetic and finite-sum steps of P51 §4.5 (a sum of transposed vectors): a symmetric idempotent matrix contracts
   (`proj_sq_le`), vectors with ‖b_k‖² ≤ c_k² Δ_k sum to ‖Σ b_k‖² ≤ (Σ c_k²)(Σ Δ_k) (`sum_family_sq_le`), and the site
   arithmetic under u/d ≤ ε²/(1024 J² (1 + R)) (`site_arith`). -/
import TensorEngine.Proofs.TransposeBounds.Event

open Finset

namespace TensorEngine.TransposeBounds

/-- ‖P z‖² = ⟨z, P z⟩ for a symmetric idempotent P. -/
theorem proj_inner {N : ℕ} (P : Fin N → Fin N → ℝ) (hs : ∀ i j, P i j = P j i)
    (hi : ∀ i j, ∑ k, P i k * P k j = P i j) (z : Fin N → ℝ) :
    ∑ i, (∑ j, P i j * z j) ^ 2 = ∑ i, z i * ∑ j, P i j * z j := by
  have hP : ∀ j k, ∑ i, P i j * P i k = P j k := by
    intro j k
    calc
      ∑ i, P i j * P i k = ∑ i, P j i * P i k :=
        sum_congr rfl fun i _ => by rw [hs i j]
      _ = P j k := hi j k
  calc
    ∑ i, (∑ j, P i j * z j) ^ 2 = ∑ i, ∑ j, ∑ k, (P i j * P i k) * (z j * z k) := by
      refine sum_congr rfl fun i _ => ?_
      rw [sq, sum_mul_sum]
      exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring
    _ = ∑ j, ∑ k, (∑ i, P i j * P i k) * (z j * z k) := by
      rw [sum_comm]
      refine sum_congr rfl fun j _ => ?_
      rw [sum_comm]
      exact sum_congr rfl fun k _ => by rw [sum_mul]
    _ = ∑ j, z j * ∑ k, P j k * z k := by
      refine sum_congr rfl fun j _ => ?_
      rw [mul_sum]
      exact sum_congr rfl fun k _ => by
        rw [hP j k]
        ring

/-- A symmetric idempotent matrix contracts. -/
theorem proj_sq_le {N : ℕ} (P : Fin N → Fin N → ℝ) (hs : ∀ i j, P i j = P j i)
    (hi : ∀ i j, ∑ k, P i k * P k j = P i j) (z : Fin N → ℝ) :
    ∑ i, (∑ j, P i j * z j) ^ 2 ≤ ∑ i, z i ^ 2 := by
  set a := ∑ i, (∑ j, P i j * z j) ^ 2 with ha
  have ha0 : 0 ≤ a := sum_nonneg fun i _ => sq_nonneg _
  have hinner : a = ∑ i, z i * ∑ j, P i j * z j := proj_inner P hs hi z
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq univ z fun i => ∑ j, P i j * z j
  rw [← hinner] at hcs
  change a ^ 2 ≤ (∑ i, z i ^ 2) * a at hcs
  show a ≤ _
  rcases ha0.eq_or_lt with h0 | hpos
  · rw [← h0]
    exact sum_nonneg fun i _ => sq_nonneg _
  · nlinarith

/-- Triangle inequality and Cauchy–Schwarz for a finite family of vectors. -/
theorem sum_family_sq_le {ι : Type*} {N : ℕ} (S : Finset ι) (b : ι → Fin N → ℝ) (c Δ : ι → ℝ)
    (hc : ∀ k ∈ S, 0 ≤ c k) (hΔ : ∀ k ∈ S, 0 ≤ Δ k) (hb : ∀ k ∈ S, ∑ j, b k j ^ 2 ≤ c k ^ 2 * Δ k) :
    ∑ j, (∑ k ∈ S, b k j) ^ 2 ≤ (∑ k ∈ S, c k ^ 2) * ∑ k ∈ S, Δ k := by
  classical
  let v : ι → EuclideanSpace ℝ (Fin N) := fun k => WithLp.toLp 2 (b k)
  have hvnorm : ∀ k, ‖v k‖ ^ 2 = ∑ j, b k j ^ 2 := by
    intro k
    simpa only [v, WithLp.ofLp_toLp] using EuclideanSpace.real_norm_sq_eq (v k)
  have hvle : ∀ k ∈ S, ‖v k‖ ≤ c k * √(Δ k) := by
    intro k hk
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (hc k hk) (Real.sqrt_nonneg _))).1
    rw [hvnorm, mul_pow, Real.sq_sqrt (hΔ k hk)]
    exact hb k hk
  have htri : ‖∑ k ∈ S, v k‖ ≤ ∑ k ∈ S, c k * √(Δ k) :=
    (norm_sum_le S v).trans (sum_le_sum hvle)
  have hsq := pow_le_pow_left₀ (norm_nonneg (∑ k ∈ S, v k)) htri 2
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq S c fun k => √(Δ k)
  have hΔsq : ∑ k ∈ S, √(Δ k) ^ 2 = ∑ k ∈ S, Δ k :=
    sum_congr rfl fun k hk => Real.sq_sqrt (hΔ k hk)
  rw [hΔsq] at hcs
  have hvsum : ‖∑ k ∈ S, v k‖ ^ 2 = ∑ j, (∑ k ∈ S, b k j) ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    simp only [WithLp.ofLp_sum, Finset.sum_apply, v, WithLp.ofLp_toLp]
  rw [hvsum] at hsq
  exact hsq.trans hcs

/-- **The site arithmetic** (P51 §4.5 with condition (1.4)). a = ‖A‖² is the part of the summed vector outside the
    consumers' forward span, within (4√(du) + 4u) D of (d − r) D, r ≤ u the span's rank; b = ‖B‖² is the part inside,
    at most Σ_k (√m_k + 5√u)² D. Then (1 − ε) D ≤ (a + b)/d ≤ (1 + R + ε) D and (1 + R) b ≤ (R + ε)(a + b),
    R = Σ m_k / d. -/
theorem site_arith {ι : Type*} (S : Finset ι) (mm : ι → ℝ) {d u ε D r a b : ℝ} {J : ℕ}
    (hd : 0 < d) (hm : ∀ k ∈ S, 0 ≤ mm k) (hJ : S.card ≤ J) (hJ1 : 1 ≤ J) (hr0 : 0 ≤ r) (hru : r ≤ u)
    (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + ∑ k ∈ S, mm k / d)))
    (hD : 0 ≤ D) (hb0 : 0 ≤ b)
    (ha : |a - (d - r) * D| ≤ (4 * √(d * u) + 4 * u) * D)
    (hb : b ≤ (∑ k ∈ S, (√(mm k) + 5 * √u) ^ 2) * D) :
    (1 - ε) * D ≤ (a + b) / d ∧ (a + b) / d ≤ (1 + ∑ k ∈ S, mm k / d + ε) * D ∧
      (1 + ∑ k ∈ S, mm k / d) * b ≤ (∑ k ∈ S, mm k / d + ε) * (a + b) := by
  classical
  set x := u / d with hx
  set R := ∑ k ∈ S, mm k / d with hR
  have hu : 0 ≤ u := hr0.trans hru
  have hx0 : 0 ≤ x := div_nonneg hu hd.le
  have hR0 : 0 ≤ R := sum_nonneg fun k hk => div_nonneg (hm k hk) hd.le
  have hJ0 : (0 : ℝ) ≤ J := Nat.cast_nonneg J
  have hJ1' : (1 : ℝ) ≤ J := by exact_mod_cast hJ1
  have hJpos : (0 : ℝ) < J := by linarith only [hJ1']
  have hcard : (S.card : ℝ) ≤ J := by exact_mod_cast hJ
  have hJ2 : (J : ℝ) ≤ (J : ℝ) ^ 2 := by
    nlinarith [mul_nonneg hJ0 (sub_nonneg.2 hJ1')]
  have hfactor1 : 1 ≤ (J : ℝ) ^ 2 * (1 + R) := by
    nlinarith [mul_nonneg (sq_nonneg (J : ℝ)) hR0]
  have hfactorJ : (J : ℝ) ≤ (J : ℝ) ^ 2 * (1 + R) := by
    nlinarith [mul_nonneg (sq_nonneg (J : ℝ)) hR0]
  have hfactorRJ : R * J ≤ (J : ℝ) ^ 2 * (1 + R) := by
    nlinarith [mul_nonneg (sub_nonneg.2 hJ2) hR0, sq_nonneg (J : ℝ)]
  have hsite' : x * (1024 * (J : ℝ) ^ 2 * (1 + R)) ≤ ε ^ 2 :=
    (le_div_iff₀ (by positivity)).1 hsite
  have hxe2 : x ≤ ε ^ 2 / 1024 := by
    nlinarith only [hsite', mul_le_mul_of_nonneg_left hfactor1 hx0]
  have hJxe2 : (J : ℝ) * x ≤ ε ^ 2 / 1024 := by
    nlinarith only [hsite', mul_le_mul_of_nonneg_left hfactorJ hx0]
  have hRJxe2 : R * J * x ≤ ε ^ 2 / 1024 := by
    nlinarith only [hsite', mul_le_mul_of_nonneg_left hfactorRJ hx0]
  have hsx0 : 0 ≤ √x := Real.sqrt_nonneg x
  have hsx2 : √x ^ 2 = x := Real.sq_sqrt hx0
  have hsxe : √x ≤ ε / 32 := by
    apply (sq_le_sq₀ hsx0 (by positivity : 0 ≤ ε / 32)).1
    nlinarith only [hsx2, hxe2]
  have hRJx0 : 0 ≤ R * J * x := mul_nonneg (mul_nonneg hR0 hJ0) hx0
  have hsRJx0 : 0 ≤ √(R * J * x) := Real.sqrt_nonneg _
  have hsRJx2 : √(R * J * x) ^ 2 = R * J * x := Real.sq_sqrt hRJx0
  have hsRJxe : √(R * J * x) ≤ ε / 32 := by
    apply (sq_le_sq₀ hsRJx0 (by positivity : 0 ≤ ε / 32)).1
    nlinarith only [hsRJx2, hRJxe2]
  have he2 : ε ^ 2 ≤ ε := by
    nlinarith only [mul_nonneg hε.le (sub_nonneg.2 hε1)]
  have hxe : x ≤ ε / 1024 := by linarith only [hxe2, he2]
  have hJxe : (J : ℝ) * x ≤ ε / 1024 := by linarith only [hJxe2, he2]
  have haerror : 5 * x + 4 * √x ≤ ε / 4 := by
    linarith only [hxe, hsxe, hε]
  have hberror : 10 * √(R * J * x) + 25 * (J : ℝ) * x ≤ ε / 2 := by
    linarith only [hsRJxe, hJxe, hε]
  have hu' : u = d * x := by
    rw [hx]
    field_simp [hd.ne']
  have hm' : ∑ k ∈ S, mm k = d * R := by
    rw [hR, ← sum_div]
    field_simp [hd.ne']
  have hdu : √(d * u) = d * √x := by
    rw [hu', ← mul_assoc, ← sq, Real.sqrt_mul (by positivity), Real.sqrt_sq hd.le]
  set A := a / d
  set B := b / d
  set q := r / d
  have haA : a = d * A := (mul_div_cancel₀ a hd.ne').symm
  have hbB : b = d * B := (mul_div_cancel₀ b hd.ne').symm
  have hr' : r = d * q := (mul_div_cancel₀ r hd.ne').symm
  have hq0 : 0 ≤ q := div_nonneg hr0 hd.le
  have hqx : q ≤ x := div_le_div_of_nonneg_right hru hd.le
  have hB0 : 0 ≤ B := div_nonneg hb0 hd.le
  have hAB : (a + b) / d = A + B := by rw [add_div]
  rw [haA, hr', hdu, hu',
    show d * A - (d - d * q) * D = d * (A - (1 - q) * D) by ring,
    abs_mul, abs_of_pos hd,
    show (4 * (d * √x) + 4 * (d * x)) * D = d * ((4 * √x + 4 * x) * D) by ring] at ha
  have hAabs := abs_le.1 (le_of_mul_le_mul_left ha hd)
  have hAlowerRaw : (1 - x - 4 * √x - 4 * x) * D ≤ A := by
    nlinarith only [hAabs.1, mul_le_mul_of_nonneg_right hqx hD]
  have hAupperRaw : A ≤ (1 + 4 * √x + 4 * x) * D := by
    nlinarith only [hAabs.2, mul_nonneg hq0 hD]
  have hAlower : (1 - ε / 4) * D ≤ A := by
    nlinarith only [hAlowerRaw, mul_le_mul_of_nonneg_right haerror hD]
  have hAupper : A ≤ (1 + ε / 4) * D := by
    nlinarith only [hAupperRaw, mul_le_mul_of_nonneg_right haerror hD, mul_nonneg hx0 hD]
  have hmmSq : ∑ k ∈ S, √(mm k) ^ 2 = ∑ k ∈ S, mm k :=
    sum_congr rfl fun k hk => Real.sq_sqrt (hm k hk)
  have hcs : (∑ k ∈ S, √(mm k)) ^ 2 ≤ (S.card : ℝ) * ∑ k ∈ S, mm k := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) fun k => √(mm k)
    simp only [one_mul, one_pow, sum_const, nsmul_eq_mul, mul_one] at h
    rw [hmmSq] at h
    exact h
  have hsum : ∑ k ∈ S, (√(mm k) + 5 * √u) ^ 2 =
      (∑ k ∈ S, mm k) + 10 * √u * (∑ k ∈ S, √(mm k)) + 25 * (S.card : ℝ) * u := by
    calc
      ∑ k ∈ S, (√(mm k) + 5 * √u) ^ 2 = ∑ k ∈ S, (mm k + 10 * √u * √(mm k) + 25 * u) := by
        refine sum_congr rfl fun k hk => ?_
        nlinarith only [Real.sq_sqrt (hm k hk), Real.sq_sqrt hu]
      _ = _ := by
        rw [sum_add_distrib, sum_add_distrib, ← mul_sum, sum_const, nsmul_eq_mul]
        ring
  have hcrossSq : (√u * ∑ k ∈ S, √(mm k)) ^ 2 ≤ (d * √(R * J * x)) ^ 2 := by
    have hcsu := mul_le_mul_of_nonneg_left hcs hu
    rw [hu', hm'] at hcsu
    have hcardprod := mul_nonneg (sub_nonneg.2 hcard) (mul_nonneg hR0 hx0)
    rw [mul_pow, mul_pow, Real.sq_sqrt hu, hsRJx2, hu']
    nlinarith only [hcsu, mul_nonneg (sq_nonneg d) hcardprod]
  have hcross : √u * (∑ k ∈ S, √(mm k)) ≤ d * √(R * J * x) :=
    (sq_le_sq₀ (mul_nonneg (Real.sqrt_nonneg _) (sum_nonneg fun k _ => Real.sqrt_nonneg (mm k)))
      (mul_nonneg hd.le hsRJx0)).1 hcrossSq
  have hcardu : 25 * (S.card : ℝ) * u = 25 * (S.card : ℝ) * (d * x) := by rw [hu']
  rw [hbB, hsum, hm', hcardu] at hb
  have hBupperRaw : B ≤ (R + 10 * √(R * J * x) + 25 * (J : ℝ) * x) * D := by
    refine le_of_mul_le_mul_left ?_ hd
    nlinarith only [hb, mul_le_mul_of_nonneg_right hcross hD,
      mul_nonneg (sub_nonneg.2 hcard) (mul_nonneg (mul_nonneg hd.le hx0) hD)]
  have hBupper : B ≤ (R + ε / 2) * D := by
    nlinarith only [hBupperRaw, mul_le_mul_of_nonneg_right hberror hD]
  have hcoeff : (1 - ε) * (R + ε / 2) ≤ (R + ε) * (1 - ε / 4) := by
    nlinarith only [mul_nonneg hR0 hε.le, sq_nonneg ε, hε]
  have hmix : (1 - ε) * B ≤ (R + ε) * A := by
    nlinarith only [mul_le_mul_of_nonneg_left hBupper (sub_nonneg.2 hε1),
      mul_le_mul_of_nonneg_left hAlower (by positivity : 0 ≤ R + ε),
      mul_le_mul_of_nonneg_right hcoeff hD]
  change (1 - ε) * D ≤ (a + b) / d ∧ (a + b) / d ≤ (1 + R + ε) * D ∧
    (1 + R) * b ≤ (R + ε) * (a + b)
  rw [hAB]
  refine ⟨?_, ?_, ?_⟩
  · nlinarith only [hAlower, hB0, mul_nonneg hε.le hD]
  · nlinarith only [hAupper, hBupper, mul_nonneg hε.le hD]
  · rw [haA, hbB]
    nlinarith only [mul_le_mul_of_nonneg_left hmix hd.le]

end TensorEngine.TransposeBounds
