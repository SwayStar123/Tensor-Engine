/- `PolySmooth` is closed under composition with a one-variable `PolySmooth` function and under subtraction (task 41):
   Faà di Bruno bound `norm_iteratedFDeriv_comp_le` at a point, with the derivative bounds of both sides polynomial in
   `1 + ‖u‖`. -/
import Mathlib.Analysis.Calculus.ContDiff.Bounds
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps

open scoped ContDiff Nat

noncomputable section

namespace TensorEngine.Programs.Univ

/-- One polynomial envelope for the derivatives of every order ≤ n. -/
theorem PolySmooth.envelope {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) (n : ℕ) :
    ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ i ≤ n, ∀ u, ‖iteratedFDeriv ℝ i f u‖ ≤ C * (1 + ‖u‖) ^ p := by
  induction n with
  | zero =>
    obtain ⟨C, p, h⟩ := hf.2 0
    refine ⟨|C|, p, abs_nonneg C, fun i hi u => ?_⟩
    obtain rfl : i = 0 := Nat.le_zero.1 hi
    exact (h u).trans (by gcongr; exact le_abs_self C)
  | succ n ih =>
    obtain ⟨C, p, hC, h⟩ := ih
    obtain ⟨D, q, hD⟩ := hf.2 (n + 1)
    refine ⟨C + |D|, max p q, add_nonneg hC (abs_nonneg D), fun i hi u => ?_⟩
    have hw : 1 ≤ 1 + ‖u‖ := by linarith [norm_nonneg u]
    rcases Nat.lt_or_ge i (n + 1) with hi' | hi'
    · calc ‖iteratedFDeriv ℝ i f u‖ ≤ C * (1 + ‖u‖) ^ p := h i (by omega) u
        _ ≤ (C + |D|) * (1 + ‖u‖) ^ max p q := by
          gcongr
          · linarith [abs_nonneg D]
          · exact le_max_left _ _
    · obtain rfl : i = n + 1 := le_antisymm hi hi'
      calc ‖iteratedFDeriv ℝ (n + 1) f u‖ ≤ D * (1 + ‖u‖) ^ q := hD u
        _ ≤ (C + |D|) * (1 + ‖u‖) ^ max p q := by
          gcongr
          · linarith [le_abs_self D]
          · exact le_max_right _ _

/-- A one-variable `PolySmooth` function of a `PolySmooth` function is `PolySmooth`. -/
theorem PolySmooth.comp_real {g : ℝ → ℝ} {k : ℕ} {f : (Fin k → ℝ) → ℝ}
    (hg : PolySmooth fun u : Fin 1 → ℝ => g (u 0)) (hf : PolySmooth f) : PolySmooth (g ∘ f) := by
  let L : ℝ →L[ℝ] (Fin 1 → ℝ) := ContinuousLinearMap.pi fun _ => ContinuousLinearMap.id ℝ ℝ
  have hL : ‖L‖ ≤ 1 := ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun y => by simp [L, pi_norm_const]
  have hLf : ContDiff ℝ ∞ (L ∘ f) := L.contDiff.comp hf.1
  refine ⟨hg.1.comp hLf, fun r => ?_⟩
  obtain ⟨Cg, pg, hCg, hgb⟩ := hg.envelope r
  obtain ⟨Cf, pf, hCf, hfb⟩ := hf.envelope r
  refine ⟨r ! * Cg * (1 + Cf) ^ (pg + r), pf * (pg + r), fun u => ?_⟩
  have hw : 1 ≤ 1 + ‖u‖ := by linarith [norm_nonneg u]
  set A := (1 + Cf) * (1 + ‖u‖) ^ pf with hA
  have hfu : ‖f u‖ ≤ Cf * (1 + ‖u‖) ^ pf := by simpa using hfb 0 (Nat.zero_le _) u
  have hA1 : 1 ≤ A := one_le_mul_of_one_le_of_one_le (by linarith) (one_le_pow₀ hw)
  have hLfu : 1 + ‖(L ∘ f) u‖ ≤ A := by
    have : ‖(L ∘ f) u‖ = ‖f u‖ := by simp [L, pi_norm_const]
    rw [this, hA]
    nlinarith [one_le_pow₀ (n := pf) hw]
  have key := norm_iteratedFDeriv_comp_le (𝕜 := ℝ) (g := fun v : Fin 1 → ℝ => g (v 0)) (f := L ∘ f) (n := r)
    hg.1 hLf (by simp) u (C := Cg * A ^ pg) (D := A)
    (fun i hi => (hgb i hi _).trans (by gcongr))
    (fun i hi1 hi => by
      calc ‖iteratedFDeriv ℝ i (L ∘ f) u‖ ≤ ‖L‖ * ‖iteratedFDeriv ℝ i f u‖ :=
            L.norm_iteratedFDeriv_comp_left (hf.1.contDiffAt.of_le (m := i) (by simp)) le_rfl
        _ ≤ 1 * (Cf * (1 + ‖u‖) ^ pf) := by gcongr; exact hfb i hi u
        _ ≤ A := by rw [hA]; nlinarith [one_le_pow₀ (n := pf) hw]
        _ ≤ A ^ i := le_self_pow₀ hA1 (by omega))
  calc ‖iteratedFDeriv ℝ r (g ∘ f) u‖ ≤ r ! * (Cg * A ^ pg) * A ^ r := key
    _ = r ! * Cg * A ^ (pg + r) := by ring
    _ = r ! * Cg * (1 + Cf) ^ (pg + r) * (1 + ‖u‖) ^ (pf * (pg + r)) := by
      rw [hA, mul_pow, ← pow_mul]
      ring

theorem PolySmooth.const_mul {k : ℕ} {f : (Fin k → ℝ) → ℝ} (c : ℝ) (hf : PolySmooth f) :
    PolySmooth fun u => c * f u :=
  (polySmooth_const c).mul hf

theorem PolySmooth.sub {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) (hg : PolySmooth g) :
    PolySmooth fun u => f u - g u := by
  simpa [sub_eq_add_neg] using hf.add (hg.const_mul (-1))

end TensorEngine.Programs.Univ
