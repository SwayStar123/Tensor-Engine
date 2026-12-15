import TensorEngine.Proofs.Core.HermiteDeriv
import TensorEngine.Proofs.Core.Mehler
import TensorEngine.Proofs.Core.MehlerFormula

/-! The Hermite quantities are the checker's inputs: for a smooth, polynomially bounded activation `g`,
`a_k = c_k²/k!` and `M_j = ∫ (g^(j))² dγ` satisfy `Mehler.Fits` (given the caller's interval enclosures), and
`E[g(X) g(Y)] = Σ_k a_k ρ^k` (`hasSum_mehler`), so an enclosure accepted by `Mehler.answer` brackets the correlation
map (`correlation_mem_enclosure`). The scaled activation `z ↦ g(r z)` is again smooth and polynomially bounded, with
`j`-th derivative `r^j g^(j)(r z)` (`scaled`). -/

open MeasureTheory ProbabilityTheory Finset
open scoped ContDiff

noncomputable section

namespace TensorEngine.Core.HermiteGauss

/-- Discharges `hd` for the scaled activation `g(r ·)`, the form `gauss_quad` reads: its `j`-th derivative is
`r^j g^(j)(r ·)` (`iteratedDeriv_comp_const_mul`). -/
theorem SmoothPoly.scaled {n : ℕ} {g : ℝ → ℝ} (hg : SmoothPoly n g) (r : ℝ) : SmoothPoly n fun z => g (r * z) where
  smooth := hg.smooth.comp (contDiff_const.mul contDiff_id)
  growth j hj := by
    rw [iteratedDeriv_comp_const_mul (hg.smooth.of_le (by exact_mod_cast hj) : ContDiff ℝ j g) r]
    obtain ⟨C, hC, q, hb⟩ := polyBounded_iff.1 (hg.growth j hj)
    refine (polyBounded_iff (f := fun x => r ^ j * iteratedDeriv j g (r * x))).2
      ⟨|r ^ j| * C * (1 + |r|) ^ q, by positivity, q, fun x => ?_⟩
    calc |r ^ j * iteratedDeriv j g (r * x)| = |r ^ j| * |iteratedDeriv j g (r * x)| := abs_mul _ _
      _ ≤ |r ^ j| * (C * (1 + |r * x|) ^ q) := mul_le_mul_of_nonneg_left (hb _) (abs_nonneg _)
      _ ≤ |r ^ j| * (C * ((1 + |r|) * (1 + |x|)) ^ q) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ q) hC)
            (abs_nonneg _)
          rw [abs_mul]
          nlinarith [abs_nonneg r, abs_nonneg x]
      _ = _ := by
          rw [mul_pow]
          ring

/-- An accepted answer has `|ρ| ≤ 1`. -/
lemma abs_le_one_of_answer {ρ : ℚ} {as ms : List (ℚ × ℚ)} {certs : List Mehler.Cert} {r : ℚ × ℚ}
    (h : Mehler.answer ρ as ms certs = .ok r) : |(ρ : ℝ)| ≤ 1 := by
  unfold Mehler.answer at h
  split_ifs at h with h1
  rw [← Rat.cast_abs, ← Mehler.absQ_eq]
  exact_mod_cast not_lt.1 h1

/-- The Hermite quantities satisfy `Mehler.Fits` once the caller's interval enclosures hold. `M_0` and the
coefficients need only `g ∈ L²(γ)`; the totals `M_j`, `1 ≤ j < ms.length`, need `g` to be C^(ms.length - 1) with
derivatives to that order polynomially bounded. -/
theorem fits {g : ℝ → ℝ} (hg : MemLp g 2 γ) {as ms : List (ℚ × ℚ)}
    (hd : 2 ≤ ms.length → SmoothPoly (ms.length - 1) g)
    (ha : ∀ k < as.length, ((as.getD k (0, 0)).1 : ℝ) ≤ coef g k ^ 2 / k.factorial ∧
      coef g k ^ 2 / k.factorial ≤ (as.getD k (0, 0)).2)
    (hM : ∀ j < ms.length, ((ms.getD j (0, 0)).1 : ℝ) ≤ ∫ x, iteratedDeriv j g x ^ 2 ∂γ ∧
      ∫ x, iteratedDeriv j g x ^ 2 ∂γ ≤ (ms.getD j (0, 0)).2) :
    Mehler.Fits as ms (fun k => coef g k ^ 2 / k.factorial) (fun j => ∫ x, iteratedDeriv j g x ^ 2 ∂γ) := by
  refine ⟨fun k => by positivity, ha, fun j hj => ⟨?_, hM j hj⟩⟩
  rcases Nat.eq_zero_or_pos j with rfl | hj0
  · simpa using hasSum_coef_sq hg
  · exact (hd (by omega)).hasSum_descFactorial (by omega)

/-- **Certified correlation map.** An enclosure `Mehler.answer` accepts brackets `E[g(X) g(Y)]` for `(X, Y)`
standard Gaussians with correlation `ρ`. -/
theorem correlation_mem_enclosure {g : ℝ → ℝ} (hg : MemLp g 2 γ) {ρ : ℚ} {as ms : List (ℚ × ℚ)}
    (hd : 2 ≤ ms.length → SmoothPoly (ms.length - 1) g) {certs : List Mehler.Cert} {lo hi : ℚ}
    (h : Mehler.answer ρ as ms certs = .ok (lo, hi))
    (ha : ∀ k < as.length, ((as.getD k (0, 0)).1 : ℝ) ≤ coef g k ^ 2 / k.factorial ∧
      coef g k ^ 2 / k.factorial ≤ (as.getD k (0, 0)).2)
    (hM : ∀ j < ms.length, ((ms.getD j (0, 0)).1 : ℝ) ≤ ∫ x, iteratedDeriv j g x ^ 2 ∂γ ∧
      ∫ x, iteratedDeriv j g x ^ 2 ∂γ ≤ (ms.getD j (0, 0)).2) :
    (lo : ℝ) ≤ ∫ p, g p.1 * g (corr ρ p) ∂(γ.prod γ) ∧ ∫ p, g p.1 * g (corr ρ p) ∂(γ.prod γ) ≤ hi :=
  Mehler.sound h (fits hg hd ha hM) (hasSum_mehler hg (abs_le_one_of_answer h))

end TensorEngine.Core.HermiteGauss
