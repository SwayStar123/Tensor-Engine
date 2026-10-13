/- The positions model for a general bounded update function s (Adam's first step with damping: s(x) = x / (|x| + ε);
   sign descent: s = sign): the action's exact second moment and the sign as the maximally coherent case. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.AdamPositions.Model

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamPositions

set_option linter.unusedSectionVars false

/-- The coherent mean of an update function against a N(0, w) gradient entry: ∫ x s(x) dN(0, w). -/
noncomputable def coherentMean (s : ℝ → ℝ) (w : ℝ) : ℝ := ∫ x, x * s x ∂(gaussianReal 0 w.toNNReal)

/-- Adam's first step (bias-corrected moments, damping ε): g / (|g| + ε). -/
noncomputable def adamFirst (ε : ℝ) (x : ℝ) : ℝ := x / (|x| + ε)

section General

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {R K n : ℕ}

lemma measurable_adamFirst (ε : ℝ) : Measurable (adamFirst ε) := by
  unfold adamFirst; fun_prop

lemma abs_adamFirst_le {ε : ℝ} (hε : 0 < ε) (x : ℝ) : |adamFirst ε x| ≤ 1 := by
  unfold adamFirst
  rw [abs_div, abs_of_pos (by positivity : 0 < |x| + ε), div_le_one (by positivity)]
  linarith

/-- Damping retains a quantitative lower bound: its signed energy loses at most `ε` from the sign energy. -/
lemma abs_sub_eps_le_mul_adamFirst {ε : ℝ} (hε : 0 < ε) (x : ℝ) :
    |x| - ε ≤ x * adamFirst ε x := by
  unfold adamFirst
  rw [← mul_div_assoc]
  have hd : 0 < |x| + ε := by positivity
  rw [le_div_iff₀ hd]
  nlinarith [sq_abs x, abs_nonneg x]

/-- The pointwise damping loss adds over any finite collection of gradient entries. -/
lemma sum_abs_sub_card_mul_eps_le_sum_mul_adamFirst {ι : Type*} [Fintype ι]
    {ε : ℝ} (hε : 0 < ε) (x : ι → ℝ) :
    (∑ i, |x i|) - Fintype.card ι * ε ≤ ∑ i, x i * adamFirst ε (x i) := by
  calc
    (∑ i, |x i|) - Fintype.card ι * ε = ∑ i, (|x i| - ε) := by simp
    _ ≤ ∑ i, x i * adamFirst ε (x i) :=
      Finset.sum_le_sum fun i _ => abs_sub_eps_le_mul_adamFirst hε (x i)

/-- A nonzero gradient and positive aggregate pairing do not prevent cancellation on a tested input. -/
theorem tested_use_action_cancellation {ε a : ℝ} (hε : 0 < ε) (ha : a ≠ 0) :
    adamFirst ε a + adamFirst ε (-a) = 0 ∧
      0 < a * adamFirst ε a + (-a) * adamFirst ε (-a) := by
  unfold adamFirst
  constructor
  · rw [abs_neg]
    ring
  · have hd : 0 < |a| + ε := by positivity
    rw [abs_neg]
    field_simp
    nlinarith [sq_pos_of_ne_zero ha]

lemma StdNoise.integral_lin_mul {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z) (a : Fin R → ℝ) (_hw : ∑ l, a l * a l ≠ 0)
    (s : ℝ → ℝ) (hs : Measurable s) :
    ∫ ω, lin a Z ω * s (lin a Z ω) = coherentMean s (∑ l, a l * a l) := by
  have hw0 : 0 ≤ ∑ l, a l * a l := Finset.sum_nonneg fun l _ => mul_self_nonneg _
  have h := (hZ.hasLaw_lin a hw0).integral_comp (f := fun x => x * s x)
    ((measurable_id.mul hs).aestronglyMeasurable)
  unfold coherentMean
  rw [Real.toNNReal_of_nonneg hw0]
  exact h

/-- The coherent mean of a function bounded by 1 is at most that of the sign: |∫ x s(x)| ≤ E|x| = sqrt(2/π) sqrt(w). -/
lemma abs_coherentMean_le {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z) (a : Fin R → ℝ) (hw : ∑ l, a l * a l ≠ 0)
    (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) :
    |coherentMean s (∑ l, a l * a l)| ≤ Real.sqrt (2 / Real.pi) * Real.sqrt (∑ l, a l * a l) := by
  rw [← hZ.integral_lin_mul a hw s hs, ← hZ.integral_abs_lin a hw]
  have hA2 := hZ.memLp_lin a
  refine (abs_integral_le_integral_abs).trans (integral_mono ?_ ?_ fun ω => ?_)
  · exact (integrable_mul_bdd hA2 s hs hb (lin a Z) hA2.aemeasurable).abs
  · exact (hA2.integrable one_le_two).abs
  · simp only [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (hb _)

/-- Gaussian coherent mean ? ?(2w/?) ? ?; positive when ? < ?(2w/?). -/
lemma coherentMean_adamFirst_lower {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z) (a : Fin R → ℝ)
    (hw : ∑ l, a l * a l ≠ 0) {ε : ℝ} (hε : 0 < ε) :
    Real.sqrt (2 / Real.pi) * Real.sqrt (∑ l, a l * a l) - ε
      ≤ coherentMean (adamFirst ε) (∑ l, a l * a l) := by
  rw [← hZ.integral_abs_lin a hw, ← hZ.integral_lin_mul a hw (adamFirst ε) (measurable_adamFirst ε)]
  have habs : Integrable (fun ω => |lin a Z ω|) := ((hZ.memLp_lin a).integrable one_le_two).norm
  calc
    (∫ ω, |lin a Z ω|) - ε = ∫ ω, |lin a Z ω| - ε := by
      rw [integral_sub habs (integrable_const ε)]
      simp
    _ ≤ ∫ ω, lin a Z ω * adamFirst ε (lin a Z ω) := by
      refine integral_mono (habs.sub (integrable_const ε)) ?_ fun ω =>
        abs_sub_eps_le_mul_adamFirst hε (lin a Z ω)
      exact integrable_mul_bdd (hZ.memLp_lin a) (adamFirst ε) (measurable_adamFirst ε)
        (abs_adamFirst_le hε) (lin a Z) (hZ.memLp_lin a).aemeasurable


lemma indep_terms_s (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ)
    (hind : iIndepFun (fun j ω l => Z j l ω)) (s : ℝ → ℝ) (hs : Measurable s) :
    iIndepFun (fun j ω => lin (A q) (Z j) ω * s (lin (gradVec A g) (Z j) ω)) := by
  have h := hind.comp (fun _ (v : Fin R → ℝ) => (∑ l, A q l * v l) * s (∑ l, gradVec A g l * v l))
    (fun _ => by
      refine Measurable.mul (by fun_prop) (hs.comp (by fun_prop)))
  exact h

lemma memLp_term {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z) (a b : Fin R → ℝ) (s : ℝ → ℝ) (hs : Measurable s)
    (hb : ∀ x, |s x| ≤ 1) : MemLp (fun ω => lin b Z ω * s (lin a Z ω)) 2 := by
  refine (hZ.memLp_lin b).of_le ((hZ.memLp_lin b).aestronglyMeasurable.mul
    ((hs.comp_aemeasurable (hZ.memLp_lin a).aemeasurable).aestronglyMeasurable))
    (ae_of_all _ fun ω => ?_)
  simp only [Real.norm_eq_abs, abs_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (hb _)

lemma integral_term_sq_le {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z) (a b : Fin R → ℝ) (s : ℝ → ℝ) (hs : Measurable s)
    (hb : ∀ x, |s x| ≤ 1) : ∫ ω, (lin b Z ω * s (lin a Z ω)) ^ 2 ≤ ∑ l, b l * b l := by
  rw [← hZ.integral_sq_lin b]
  refine integral_mono (memLp_term hZ a b s hs hb).integrable_sq ((hZ.memLp_lin b).integrable_sq) fun ω => ?_
  show (lin b Z ω * s (lin a Z ω)) ^ 2 ≤ lin b Z ω ^ 2
  rw [mul_pow]
  exact mul_le_of_le_one_right (sq_nonneg _) (by
    have := hb (lin a Z ω)
    nlinarith [abs_nonneg (s (lin a Z ω)), sq_abs (s (lin a Z ω))])

/-- The action of a step dW_ij = s(G_ij) (s bounded by 1: the sign, Adam's first step with damping) on the test
    position's input, summed over the n input coordinates of one weight row: the exact second moment is
    n (n − 1) μ² + Σ_j E (x_qj s(G_j))², where μ = (γ / w) ∫ x s(x) dN(0, w) is the coherent mean and each term of the
    last sum is at most S_qq; μ² is at most the sign's (2/π) γ² / w. -/
theorem positions_second_moment (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j)) (hind : iIndepFun (fun j ω l => Z j l ω))
    (hw : posVar A g ≠ 0) (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) :
    ∫ ω, (∑ j, lin (A q) (Z j) ω * s (∑ k, g k * lin (A k) (Z j) ω)) ^ 2
      = n * (n - 1) * ((posGamma A g q / posVar A g) * coherentMean s (posVar A g)) ^ 2
        + ∑ j, ∫ ω, (lin (A q) (Z j) ω * s (∑ k, g k * lin (A k) (Z j) ω)) ^ 2 := by
  have hw' : ∑ l, gradVec A g l * gradVec A g l ≠ 0 := by rw [dot_gradVec_self]; exact hw
  simp_rw [sum_lin_comb]
  have hmean : ∀ j, ∫ ω, lin (A q) (Z j) ω * s (lin (gradVec A g) (Z j) ω)
      = (posGamma A g q / posVar A g) * coherentMean s (posVar A g) := by
    intro j
    rw [stein_lin (hZ j) (gradVec A g) (A q) hw' s hs hb, (hZ j).integral_lin_mul _ hw' s hs,
      dot_gradVec_row, dot_gradVec_self]
  exact sum_sq_indep _ _ (fun j => memLp_term (hZ j) _ _ s hs hb) (indep_terms_s A g q Z hind s hs) hmean


/-- The bound: any step function bounded by 1 acts at most as coherently as the sign. -/
theorem positions_second_moment_le (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j)) (hind : iIndepFun (fun j ω l => Z j l ω))
    (hw : posVar A g ≠ 0) (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) :
    ∫ ω, (∑ j, lin (A q) (Z j) ω * s (∑ k, g k * lin (A k) (Z j) ω)) ^ 2
      ≤ n * (n - 1) * ((2 / Real.pi) * posGamma A g q ^ 2 / posVar A g) + n * gram A q q := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp
  have hw' : ∑ l, gradVec A g l * gradVec A g l ≠ 0 := by rw [dot_gradVec_self]; exact hw
  have hw0 : 0 < posVar A g := by
    rw [← dot_gradVec_self]
    exact lt_of_le_of_ne (Finset.sum_nonneg fun l _ => mul_self_nonneg _) (Ne.symm hw')
  rw [positions_second_moment A g q Z hZ hind hw s hs hb]
  have hcm := abs_coherentMean_le (hZ ⟨0, hn⟩) (gradVec A g) hw' s hs hb
  rw [dot_gradVec_self] at hcm
  have hmu : ((posGamma A g q / posVar A g) * coherentMean s (posVar A g)) ^ 2
      ≤ (2 / Real.pi) * posGamma A g q ^ 2 / posVar A g := by
    have h1 : coherentMean s (posVar A g) ^ 2 ≤ (2 / Real.pi) * posVar A g := by
      have := pow_le_pow_left₀ (abs_nonneg _) hcm 2
      rw [sq_abs, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hw0.le] at this
      exact this
    calc ((posGamma A g q / posVar A g) * coherentMean s (posVar A g)) ^ 2
        = (posGamma A g q / posVar A g) ^ 2 * coherentMean s (posVar A g) ^ 2 := by ring
      _ ≤ (posGamma A g q / posVar A g) ^ 2 * ((2 / Real.pi) * posVar A g) :=
          mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
      _ = (2 / Real.pi) * posGamma A g q ^ 2 / posVar A g := by field_simp
  have hnn : (0 : ℝ) ≤ n * (n - 1) := by
    rcases Nat.eq_zero_or_pos n with h | h
    · subst h; simp
    · have : (1 : ℝ) ≤ n := by exact_mod_cast h
      nlinarith
  have hsum : ∑ j, ∫ ω, (lin (A q) (Z j) ω * s (∑ k, g k * lin (A k) (Z j) ω)) ^ 2 ≤ n * gram A q q := by
    calc ∑ j, ∫ ω, (lin (A q) (Z j) ω * s (∑ k, g k * lin (A k) (Z j) ω)) ^ 2
        ≤ ∑ _j : Fin n, gram A q q := by
          refine Finset.sum_le_sum fun j _ => ?_
          simp_rw [sum_lin_comb]
          exact integral_term_sq_le (hZ j) _ _ s hs hb
      _ = n * gram A q q := by simp
  nlinarith [mul_le_mul_of_nonneg_left hmu hnn]


/-- The infinite-width statement: the average over the n input coordinates of the sign update's action on the test
    position converges to the coherent mean μ = sqrt(2/π) γ / sqrt(w) in mean square, with the exact error
    E ((Σ_j x_qj sign G_j)/n − μ)² = (S_qq − μ²)/n. -/
theorem sign_positions_lln (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j)) (hind : iIndepFun (fun j ω l => Z j l ω))
    (hw : posVar A g ≠ 0) (hn : 0 < n) :
    ∫ ω, ((∑ j, lin (A q) (Z j) ω * Real.sign (∑ k, g k * lin (A k) (Z j) ω)) / n
        - Real.sqrt (2 / Real.pi) * posGamma A g q / Real.sqrt (posVar A g)) ^ 2
      = (gram A q q - (2 / Real.pi) * posGamma A g q ^ 2 / posVar A g) / n := by
  have hw' : ∑ l, gradVec A g l * gradVec A g l ≠ 0 := by rw [dot_gradVec_self]; exact hw
  have hw0 : 0 < posVar A g := by
    rw [← dot_gradVec_self]
    exact lt_of_le_of_ne (Finset.sum_nonneg fun l _ => mul_self_nonneg _) (Ne.symm hw')
  simp_rw [sum_lin_comb]
  have hfacts := fun j => (hZ j).sign_term (gradVec A g) (A q) hw'
  have hmain := avg_sq_indep hn (fun j ω => lin (A q) (Z j) ω * Real.sign (lin (gradVec A g) (Z j) ω))
    (Real.sqrt (2 / Real.pi) * (∑ l, gradVec A g l * A q l) / Real.sqrt (∑ l, gradVec A g l * gradVec A g l))
    (fun j => (hfacts j).1) (indep_terms A g q Z hind) (fun j => (hfacts j).2.1)
  rw [dot_gradVec_row, dot_gradVec_self] at hmain
  simp_rw [fun j => (hfacts j).2.2] at hmain
  rw [hmain]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hpi : 0 ≤ 2 / Real.pi := by positivity
  have hsq : (Real.sqrt (2 / Real.pi) * posGamma A g q / Real.sqrt (posVar A g)) ^ 2
      = (2 / Real.pi) * posGamma A g q ^ 2 / posVar A g := by
    rw [div_pow, mul_pow, Real.sq_sqrt hpi, Real.sq_sqrt hw0.le]
  rw [hsq]
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have e : ∑ l, A q l * A q l = gram A q q := rfl
  rw [e]
  field_simp


/-- Per coordinate: (E x_qj sign G_j)² = (2/π) γ²/w. With P := (π/2) S_qq w / γ² this is (1/P) E x_qj², the weak-correlation
    hypothesis of `sign_row_action` met with equality. -/
theorem sign_positions_coherence (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin R → Ω → ℝ) (hZ : StdNoise Z) (hw : posVar A g ≠ 0) :
    (∫ ω, lin (A q) Z ω * Real.sign (∑ k, g k * lin (A k) Z ω)) ^ 2
      = (2 / Real.pi) * posGamma A g q ^ 2 / posVar A g := by
  have hw' : ∑ l, gradVec A g l * gradVec A g l ≠ 0 := by rw [dot_gradVec_self]; exact hw
  have hw0 : 0 < posVar A g := lt_of_le_of_ne (by rw [← dot_gradVec_self]; exact Finset.sum_nonneg fun l _ => mul_self_nonneg _) (Ne.symm hw)
  simp_rw [sum_lin_comb]
  rw [stein_sign hZ (gradVec A g) (A q) hw', dot_gradVec_row, dot_gradVec_self]
  have hpi : 0 ≤ 2 / Real.pi := by positivity
  rw [div_pow, mul_pow, Real.sq_sqrt hpi, Real.sq_sqrt hw0.le]

/-- The gradient coherent mean of Adam's damped first step is nonnegative. -/
theorem coherentMean_adamFirst_nonneg {ε : ℝ} (hε : 0 < ε) (w : ℝ) : 0 ≤ coherentMean (adamFirst ε) w := by
  unfold coherentMean
  refine integral_nonneg fun x => ?_
  show 0 ≤ x * adamFirst ε x
  unfold adamFirst
  rw [← mul_div_assoc]
  exact div_nonneg (mul_self_nonneg x) (by positivity)

end General

end AdamPositions
end TensorEngine
