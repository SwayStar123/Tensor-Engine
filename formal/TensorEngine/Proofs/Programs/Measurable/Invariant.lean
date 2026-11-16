/- The induction invariant of Theorem A (P76 §5.1, (5.1)–(5.3); gap G5a) and its base case.

   At prefix length k, for the resampled row-wise program on the iid array: prefix events Ω_n with
   P(Ω_nᶜ) ≤ 𝖠/n² on which the rows are restrictedly absolutely continuous w.r.t. the limit law μ_k ((5.1)–(5.2)),
   and the C/n² rate for every Borel polynomially bounded test of the rows ((5.3)). The empty prefix satisfies it
   with Ω_n = everything (`prefixInvariant_zero`). -/
import TensorEngine.Proofs.Programs.Measurable.ACZero
import TensorEngine.Proofs.Programs.Rate.Defs

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- |f(u)| ≤ A(1 + ‖u‖)^p. -/
def PolyBounded {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop := ∃ A : ℝ, ∃ p : ℕ, ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ p

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The deviation event {|(1/n) Σ_i f(g_i) − E_μ_k f| ≥ ε} of the resampled program's rows. -/
def devEvent (k n : ℕ) (f : (Fin k → ℝ) → ℝ) (ε : ℝ) : Set (Fin n → Fin k → ℝ) :=
  {E | ε ≤ |(n : ℝ)⁻¹ * ∑ i, f (GenX.resGen mat tr (rowX σ φ) k E i) - ∫ u, f u ∂(limLaw mat tr σ φ k)|}

/-- **The induction invariant** at prefix length k (P76 (5.1)–(5.3)). -/
structure PrefixInvariant (k : ℕ) : Prop where
  event : ∃ (Ω : ∀ n, Set (Fin n → Fin k → ℝ)) (A : ℝ≥0∞), A ≠ ∞ ∧ (∀ n, MeasurableSet (Ω n)) ∧
    (∀ n, 1 ≤ n → Limits.weightLaw n k (Ω n)ᶜ ≤ A / (n : ℝ≥0∞) ^ 2) ∧
    ∀ n, RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) (Ω n)
      fun i E => GenX.resGen mat tr (rowX σ φ) k E i
  rate : ∀ f : (Fin k → ℝ) → ℝ, Measurable f → PolyBounded f → ∀ ε > 0,
    Rate.InvSqRate fun n => Limits.weightLaw n k (devEvent mat tr σ φ k n f ε)

/-- **Base case**: the empty prefix (every row is the empty vector, μ_0 = δ). -/
theorem prefixInvariant_zero : PrefixInvariant mat tr σ φ 0 := by
  have hrow : ∀ {n : ℕ} (E : Fin n → Fin 0 → ℝ) i, GenX.resGen mat tr (rowX σ φ) 0 E i = Fin.elim0 :=
    fun _ _ => Subsingleton.elim _ _
  refine ⟨⟨fun _ => Set.univ, 0, ENNReal.zero_ne_top, fun _ => MeasurableSet.univ, fun n _ => by simp,
    fun n B hB h0 i => ?_⟩, fun f _ _ ε hε => ⟨0, ENNReal.zero_ne_top, fun n hn => ?_⟩⟩
  · rw [limLaw, Measure.dirac_apply' _ hB, Set.indicator_apply_eq_zero] at h0
    have hB0 : Fin.elim0 ∉ B := fun h => one_ne_zero (h0 h)
    simp [hrow, hB0]
  · have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (by omega)
    have hempty : devEvent mat tr σ φ 0 n f ε = ∅ := by
      ext E
      simp only [devEvent, hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, limLaw,
        integral_dirac, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
      rw [← mul_assoc, inv_mul_cancel₀ hn0, one_mul, sub_self, abs_zero]
      exact hε
    simp [hempty]

end TensorEngine.Programs.Measurable
