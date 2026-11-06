/- Scalar estimates and the post-row floor bridge for Sinkhorn sensitivity. -/
import Mathlib.Analysis.Calculus.Taylor
import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.Proofs.StreamMix

namespace TensorEngine.SinkhornSensitivity

open Set

/-- A stable affine recurrence stays below its fixed point. -/
theorem affine_recurrence (e : ℕ → ℝ) (q c : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hc : 0 ≤ c) (h0 : e 0 ≤ c / (1 - q))
    (hstep : ∀ k, e (k + 1) ≤ q * e k + c) : ∀ k, e k ≤ c / (1 - q) := by
  intro k
  induction k with
  | zero => exact h0
  | succ k ih =>
      calc
        e (k + 1) ≤ q * e k + c := hstep k
        _ ≤ q * (c / (1 - q)) + c := by gcongr
        _ = c / (1 - q) := by
          field_simp [ne_of_gt (sub_pos.mpr hq1)]
          ring

/-- An affine recurrence with geometrically decaying forcing has the explicit bound. -/
theorem geometric_recurrence (e : ℕ → ℝ) (q c : ℝ) (hq0 : 0 ≤ q) (hc : 0 ≤ c)
    (hstep : ∀ k, e (k + 1) ≤ q * e k + c * q ^ k) :
    ∀ k, e k ≤ e 0 * q ^ k + c * k * q ^ (k - 1) := by
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
      calc
        e (k + 1) ≤ q * e k + c * q ^ k := hstep k
        _ ≤ q * (e 0 * q ^ k + c * k * q ^ (k - 1)) + c * q ^ k := by gcongr
        _ = e 0 * q ^ (k + 1) + c * (k + 1) * q ^ ((k + 1) - 1) := by
          rcases k with _ | k
          · simp [mul_comm]
          · simp only [Nat.cast_add, Nat.cast_one, Nat.succ_sub_one, pow_succ]
            ring
        _ = e 0 * q ^ (k + 1) + c * (↑(k + 1) : ℝ) * q ^ ((k + 1) - 1) := by
          norm_num

/-- A polynomial prefactor can be absorbed by a slightly larger geometric rate. -/
theorem polynomial_absorption (q δ : ℝ) (hδ0 : 0 < δ) (hq0 : 0 ≤ q) :
    ∀ k : ℕ, k * q ^ (k - 1) ≤ 2 / δ * (q + δ / 2) ^ k := by
  have hd : 0 < δ / 2 := by positivity
  have hqr : q ≤ q + δ / 2 := by linarith
  have hmain : ∀ k : ℕ, (k : ℝ) * q ^ (k - 1) * (δ / 2) ≤ (q + δ / 2) ^ k := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
        rcases k with _ | k
        · simp; linarith
        · have hp : q ^ (k + 1) ≤ (q + δ / 2) ^ (k + 1) := pow_le_pow_left₀ hq0 hqr _
          calc
            ((k + 2 : ℕ) : ℝ) * q ^ (k + 1) * (δ / 2) =
                q * (((k + 1 : ℕ) : ℝ) * q ^ k * (δ / 2)) + (δ / 2) * q ^ (k + 1) := by push_cast; ring
            _ ≤ q * (q + δ / 2) ^ (k + 1) + (δ / 2) * (q + δ / 2) ^ (k + 1) := by
              gcongr
              simpa using ih
            _ = (q + δ / 2) ^ (k + 2) := by ring
  intro k
  have hm := hmain k
  calc
    (k : ℝ) * q ^ (k - 1) = (2 / δ) * (((k : ℝ) * q ^ (k - 1)) * (δ / 2)) := by field_simp
    _ ≤ (2 / δ) * (q + δ / 2) ^ k := by gcongr

/-- The square root of `1 - δ` lies below its elementary affine majorant. -/
theorem sqrt_one_sub_le (δ : ℝ) (h0 : 0 ≤ δ) (h1 : δ ≤ 1) :
    Real.sqrt (1 - δ) ≤ 1 - δ / 2 := by
  have hr : 0 ≤ 1 - δ / 2 := by linarith
  rw [← sq_le_sq₀ (Real.sqrt_nonneg _) hr, Real.sq_sqrt (by linarith)]
  nlinarith [sq_nonneg δ]

/-- Endpoint control and a second-derivative bound control the initial derivative. -/
theorem deriv_le_of_taylor (g g' g'' : ℝ → ℝ) (h S M : ℝ) (hh : 0 < h)
    (hd : ∀ t ∈ Set.Icc 0 h, HasDerivAt g (g' t) t)
    (hd2 : ∀ t ∈ Set.Icc 0 h, HasDerivAt g' (g'' t) t)
    (hM : ∀ t ∈ Set.Icc 0 h, |g'' t| ≤ M)
    (hS0 : |g 0| ≤ S) (hSh : |g h| ≤ S) : |g' 0| ≤ 2 * S / h + M * h / 2 := by
  have hgcont : ContinuousOn g (Icc 0 h) := fun t ht => (hd t ht).continuousAt.continuousWithinAt
  have hgpcont : ContinuousOn g' (Icc 0 h) := fun t ht => (hd2 t ht).continuousAt.continuousWithinAt
  have hgdiff : DifferentiableOn ℝ g (Icc 0 h) := fun t ht => (hd t ht).differentiableAt.differentiableWithinAt
  have huniq := uniqueDiffOn_Icc hh
  have hderiv : Set.EqOn (derivWithin g (Icc 0 h)) g' (Icc 0 h) := by
    intro t ht
    exact (hd t ht).hasDerivWithinAt.derivWithin (huniq t ht)
  have hcd : ContDiffOn ℝ 1 g (Icc 0 h) :=
    (contDiffOn_one_iff_derivWithin huniq).2 ⟨hgdiff,
      hgpcont.congr (fun _t ht => hderiv ht)⟩
  obtain ⟨x, hx, hrem⟩ := taylor_mean_remainder_lagrange (n := 1) (ne_of_lt hh)
    (by simpa [uIcc_of_le hh.le] using hcd)
    (by
      rw [uIcc_of_le hh.le]
      intro t ht
      have ht' : t ∈ Icc 0 h := by
        rw [uIoo_of_le hh.le] at ht
        exact ⟨ht.1.le, ht.2.le⟩
      have hd' := ((hd2 t ht').hasDerivWithinAt.congr
        (fun _y hy => hderiv hy) (hderiv ht')).differentiableWithinAt.mono
          (Ioo_subset_Icc_self : Ioo 0 h ⊆ Icc 0 h)
      simpa only [iteratedDerivWithin_succ, iteratedDerivWithin_zero, uIoo_of_le hh.le] using hd')
  have hx' : x ∈ Icc 0 h := by
    rw [uIoo_of_le hh.le] at hx
    exact ⟨hx.1.le, hx.2.le⟩
  have hit1 : iteratedDerivWithin 1 g (uIcc 0 h) 0 = g' 0 := by
    rw [uIcc_of_le hh.le, iteratedDerivWithin_succ, iteratedDerivWithin_zero]
    exact (hd 0 ⟨le_rfl, hh.le⟩).hasDerivWithinAt.derivWithin
      (uniqueDiffOn_Icc hh 0 ⟨le_rfl, hh.le⟩)
  have hit2 : iteratedDerivWithin 2 g (uIcc 0 h) x = g'' x := by
    rw [show (2 : ℕ) = 1 + 1 by omega, iteratedDerivWithin_succ, uIcc_of_le hh.le,
      iteratedDerivWithin_succ, iteratedDerivWithin_zero]
    apply HasDerivWithinAt.derivWithin
    · exact (hd2 x hx').hasDerivWithinAt.congr
        (fun _t ht => hderiv ht) (hderiv hx')
    · exact uniqueDiffOn_Icc hh x hx'
  rw [taylorWithinEval_succ, taylor_within_zero_eval, hit1] at hrem
  norm_num at hrem
  rw [hit2] at hrem
  have hR : |g h - g 0 - h * g' 0| ≤ M * h ^ 2 / 2 := by
    rw [show g h - g 0 - h * g' 0 = g h - (g 0 + h * g' 0) by ring,
      hrem, abs_div, abs_mul, abs_pow, abs_of_pos hh]
    norm_num
    gcongr
    exact hM x hx'
  have hgh : |g h - g 0| ≤ 2 * S := by
    calc
      |g h - g 0| ≤ |g h| + |g 0| := abs_sub _ _
      _ ≤ 2 * S := by linarith
  have hslope : h * |g' 0| ≤ 2 * S + M * h ^ 2 / 2 := by
    rw [← abs_of_pos hh, ← abs_mul]
    simp only [abs_of_pos hh]
    calc
      |h * g' 0| = |(g h - g 0) - (g h - g 0 - h * g' 0)| := by congr 1; ring
      _ ≤ |g h - g 0| + |g h - g 0 - h * g' 0| := abs_sub _ _
      _ ≤ 2 * S + M * h ^ 2 / 2 := add_le_add hgh hR
  calc
    |g' 0| ≤ (2 * S + M * h ^ 2 / 2) / h := (le_div_iff₀ hh).2 (by simpa [mul_comm] using hslope)
    _ = 2 * S / h + M * h / 2 := by field_simp

/-- Entrywise floors pass explicitly through a row normalization. -/
theorem rows_floor_bridge {n : ℕ} (ε ℓ u : ℝ) (X : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hℓ : 0 < ℓ) (hX : ∀ i j, ℓ / n ≤ X i j ∧ X i j ≤ u / n) :
    ∀ i j, ℓ / (n * (u + ε)) ≤ Ops.sinkhornRows ε X i j ∧
      Ops.sinkhornRows ε X i j ≤ u / (n * (ℓ + ε)) := by
  intro i j
  have hn : 0 < n := by
    by_contra hz
    have : n = 0 := Nat.eq_zero_of_not_pos hz
    subst n
    exact Fin.elim0 i
  have hrs_lo : ℓ ≤ ∑ k, X i k := by
    calc
      ℓ = ∑ _k : Fin n, ℓ / n := by
        rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
        field_simp
      _ ≤ ∑ k, X i k := Finset.sum_le_sum fun k _ => (hX i k).1
  have hrs_hi : ∑ k, X i k ≤ u := by
    calc
      ∑ k, X i k ≤ ∑ _k : Fin n, u / n := Finset.sum_le_sum fun k _ => (hX i k).2
      _ = u := by
        rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
        field_simp
  have hdenlo : 0 < (∑ k, X i k) + ε := by linarith
  have hud : 0 < u + ε := by linarith
  have hld : 0 < ℓ + ε := by linarith
  rw [Ops.sinkhornRows_apply]
  constructor
  · apply (div_le_div_iff₀ (mul_pos (by positivity) hud) hdenlo).2
    have hij := (hX i j).1
    have hn' : (0 : ℝ) < n := by positivity
    rw [div_le_iff₀ hn'] at hij
    nlinarith
  · apply (div_le_div_iff₀ hdenlo (mul_pos (by positivity) hld)).2
    have hij := (hX i j).2
    have hn' : (0 : ℝ) < n := by positivity
    rw [le_div_iff₀ hn'] at hij
    nlinarith

/-- The executed Sinkhorn floor remains quantitative after one further row step. -/
theorem sinkhorn_rows_floor {n : ℕ} (iters : ℕ) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hiters : 1 ≤ iters) (hZ : ∀ i j, |Z i j| ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    ∀ i j, 1 / (9 * Real.exp (8 * H) ^ 2 * n) ≤ Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j ∧
      Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j ≤ 8 * Real.exp (8 * H) ^ 2 / n := by
  let E := Real.exp (8 * H)
  have hE : 0 < E := Real.exp_pos _
  have hεE : ε ≤ 1 / (4 * E) := by
    rw [le_div_iff₀ (by positivity)]
    simpa [E, mul_comm, mul_left_comm, mul_assoc] using hsmall
  have hH : 0 ≤ H := by
    let i₀ : Fin n := ⟨0, hn⟩
    exact (abs_nonneg (Z i₀ i₀)).trans (hZ i₀ i₀)
  have hEone : 1 ≤ E := by
    simpa only [E, Real.exp_zero] using Real.exp_le_exp.mpr (by linarith : 0 ≤ 8 * H)
  have hentries : ∀ i j, 1 / (4 * E) / n ≤ Ops.sinkhorn iters ε Z i j ∧
      Ops.sinkhorn iters ε Z i j ≤ (2 * E) / n := by
    simpa only [E, div_div] using
      (sinkhorn_entries_uniform iters ε H Z hn hiters hZ hε hsmall)
  have hbridge := rows_floor_bridge ε (1 / (4 * E)) (2 * E)
    (Ops.sinkhorn iters ε Z) hε (by positivity) hentries
  intro i j
  have hb := hbridge i j
  constructor
  · calc
      1 / (9 * Real.exp (8 * H) ^ 2 * n) =
          (1 / (4 * E)) / (n * ((9 / 4) * E)) := by
            simp only [E]
            field_simp
            <;> ring
      _ ≤ (1 / (4 * E)) / (n * (2 * E + ε)) := by
        have hden : 2 * E + ε ≤ (9 / 4) * E := by
          have hEinv : 1 / (4 * E) ≤ E / 4 := by
            rw [div_le_div_iff₀ (by positivity) (by positivity)]
            nlinarith
          linarith
        exact div_le_div_of_nonneg_left (by positivity)
          (mul_pos (by positivity) (add_pos_of_pos_of_nonneg (by positivity) hε))
          (mul_le_mul_of_nonneg_left hden (by positivity))
      _ ≤ Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j := hb.1
  · calc
      Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j ≤
          (2 * E) / (n * (1 / (4 * E) + ε)) := hb.2
      _ ≤ 8 * Real.exp (8 * H) ^ 2 / n := by
        have hden : 0 < n * (1 / (4 * E) + ε) := by positivity
        rw [div_le_iff₀ hden]
        have hn' : (0 : ℝ) < n := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
        simp only [E]
        field_simp
        nlinarith [Real.exp_pos (8 * H)]

#print axioms affine_recurrence
#print axioms geometric_recurrence
#print axioms polynomial_absorption
#print axioms sqrt_one_sub_le
#print axioms deriv_le_of_taylor
#print axioms rows_floor_bridge
#print axioms sinkhorn_rows_floor

end TensorEngine.SinkhornSensitivity
