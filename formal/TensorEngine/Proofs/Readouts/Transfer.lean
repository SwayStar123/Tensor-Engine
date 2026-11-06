import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Topology.Algebra.Order.LiminfLimsup

/-!
# Width transfer of the expected loss and of near-optimal hyperparameters (p20 Theorem 7.1, Lemma 9.3)

Bounded-Lipschitz closeness of two loss laws plus a uniform `p`-th moment bound gives closeness of the
means (clip at `±M`); a uniformly close objective transfers approximate minimisers; and a causal chain
of readout maps propagates per-stage errors with the explicit product of `(1 + Lipschitz)` factors.
-/

namespace TensorEngine.Readouts

/-- Uniform objective error transfers an approximate minimizer with twice the error. -/
theorem approximate_minimizer_transfer {H : Type*} [Nonempty H]
    (md m : H → ℝ) (eps eps' : ℝ) (hstar hd : H)
    (hunif : ∀ h, |md h - m h| ≤ eps)
    (hmin : ∀ h, m hstar ≤ m h)
    (happrox : md hd ≤ sInf (Set.range md) + eps') :
    m hd - m hstar ≤ 2 * eps + eps' := by
  have hinf : sInf (Set.range md) ≤ md hstar := by
    apply csInf_le
    · refine ⟨m hstar - eps, ?_⟩
      rintro y ⟨h, rfl⟩
      have herr := (abs_le.mp (hunif h)).1
      have hm := hmin h
      linarith
    · exact Set.mem_range_self hstar
  have hd_err : m hd ≤ md hd + eps := by
    have := (abs_le.mp (hunif hd)).1
    linarith
  have hs_err : md hstar ≤ m hstar + eps := by
    have := (abs_le.mp (hunif hstar)).2
    linarith
  linarith

/-- (7.5): if every `1`-bounded `1`-Lipschitz test separates the laws of `X` and `Y` by at most `δ` and
both have `p`-th absolute moment at most `C` (`p > 1`), their means differ by at most
`M δ + 2 C M^{1-p}` for every `M ≥ 1`. -/
theorem mean_diff_le_of_bl {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']
    (μ : MeasureTheory.Measure Ω) (ν : MeasureTheory.Measure Ω')
    [MeasureTheory.IsProbabilityMeasure μ] [MeasureTheory.IsProbabilityMeasure ν]
    (X : Ω → ℝ) (Y : Ω' → ℝ) (hX : Measurable X) (hY : Measurable Y) (p C δ M : ℝ) (hp : 1 < p)
    (hM : 1 ≤ M)
    (hXp : MeasureTheory.Integrable (fun ω => |X ω| ^ p) μ) (hYp : MeasureTheory.Integrable (fun ω => |Y ω| ^ p) ν)
    (hXC : ∫ ω, |X ω| ^ p ∂μ ≤ C) (hYC : ∫ ω, |Y ω| ^ p ∂ν ≤ C)
    (hbl : ∀ f : ℝ → ℝ, (∀ x, |f x| ≤ 1) → LipschitzWith 1 f →
      |∫ ω, f (X ω) ∂μ - ∫ ω, f (Y ω) ∂ν| ≤ δ) :
    |∫ ω, X ω ∂μ - ∫ ω, Y ω ∂ν| ≤ M * δ + 2 * C * M ^ (1 - p) := by
  sorry

/-- The causal execution of readout maps `T r : (Fin R → ℝ) → ℝ`: stage `r` reads the readouts
already produced (coordinates `< r`; later coordinates are `0` when it runs). -/
noncomputable def causalRun {R : ℕ} (T : Fin R → (Fin R → ℝ) → ℝ) : Fin R → ℝ :=
  (List.finRange R).foldl (fun z r => Function.update z r (T r z)) 0

/-- Lemma 9.3 (9.4): if each limit stage is `L r`-Lipschitz in the earlier readouts (sum norm) and each
finite stage is within `α r` of its limit everywhere, the executed readouts differ in sum norm by at
most `Σ_k α_k Π_{j > k} (1 + L_j)`. -/
theorem causalRun_sum_dist_le {R : ℕ} (T T' : Fin R → (Fin R → ℝ) → ℝ) (L α : Fin R → ℝ)
    (hL : ∀ r, 0 ≤ L r)
    (hlip : ∀ r (z w : Fin R → ℝ), |T r z - T r w| ≤ L r * ∑ j ∈ Finset.univ.filter (· < r), |z j - w j|)
    (happrox : ∀ r z, |T' r z - T r z| ≤ α r) :
    ∑ r, |causalRun T' r - causalRun T r| ≤
      ∑ k, α k * ∏ j ∈ Finset.univ.filter (k < ·), (1 + L j) := by
  sorry

end TensorEngine.Readouts
