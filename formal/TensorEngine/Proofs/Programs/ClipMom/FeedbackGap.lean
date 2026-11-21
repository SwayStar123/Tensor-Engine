import TensorEngine.Proofs.Programs.ClipMom.Feedback
import TensorEngine.Proofs.Rates.L1

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom.FeedbackCase

open VardimReal

variable {C : Type} [DecidableEq C] {T J p : ℕ} {L B R : ℝ}
local notation "Case" => FeedbackCase C T J p L B R

/-- The common mean-square gap is the squared empirical norm in the instruction's output class. -/
theorem clipGap_sq_eq (z : Case) (K : ℝ) (W : WIdx z.spec z.width → ℝ) (k : ℕ) :
    clipGap z.spec z.width K W k ^ 2 = StableDeg.mom 2 (z.run.col W k - (z.clippedRun K).col W k) := by
  have hn : (0 : ℝ) ≤ z.width (z.spec.outputClass k) := Nat.cast_nonneg _
  -- Expand the squared Euclidean norm and take the vector difference coordinatewise.
  simp only [clipGap, div_pow, Real.sq_sqrt hn, EuclideanSpace.real_norm_sq_eq, StableDeg.mom,
    WithLp.ofLp_sub, Pi.sub_apply, run, clippedRun, sq_abs]

/-- Integrating P71 Lemma 8's pathwise recursion gives the truncation estimate for TP3 [A:366-379]. -/
theorem mean_gap {k : ℕ} (hk : k < T) (e : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (clipGap z.spec z.width K W k) ∂law z.spec z.width ≤ ENNReal.ofReal (A / K ^ e) := by
  obtain ⟨Λ, d, D, m, hc⟩ := clipping (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  obtain ⟨Mv, Ms, hM⟩ := moment_tables (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  have hv : PrefixBounds (fun z : Case => z.run) k Mv := fun z b hb q => (hM z b (hb.trans hk) q).1
  obtain ⟨U, hU, hg⟩ := mean_square_col_gap (fun z : Case => z.balanced) (fun z => z.matrices) hc hk hv (e * 2)
  refine ⟨Real.sqrt U, Real.sqrt_nonneg _, fun z K hK => ?_⟩
  have hs := Rates.lintegral_abs_le_sqrt (law z.spec z.width) (fun W => clipGap z.spec z.width K W k)
    (div_nonneg hU (pow_nonneg (le_trans zero_le_one hK) (e * 2))) (by simpa only [clipGap_sq_eq z] using hg z K hK)
  have hpos (W : WIdx z.spec z.width → ℝ) : 0 ≤ clipGap z.spec z.width K W k := by
    unfold clipGap
    positivity
  simpa only [abs_of_nonneg (hpos _), pow_mul, Real.sqrt_div hU,
    Real.sqrt_sq (pow_nonneg (le_trans zero_le_one hK) e)] using hs

end TensorEngine.Programs.ClipMom.FeedbackCase
