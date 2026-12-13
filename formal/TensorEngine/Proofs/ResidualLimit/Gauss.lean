/- A sum of independent centred Gaussians with weights: the stream of a residual network at init is
   x_l = u_0 + c Σ_(j ≤ l) u_j with u the independent Gaussian G-vars of `Limits.gvars`, so its law is the Gaussian
   N(0, q) with q = Σ cf_j² v_j. Statement: the iterated Gaussian integral `Limits.gaussIter` of f ∘ (weighted sum)
   is E f(√q Z), f pseudo-Lipschitz, by induction over the number of terms (Gaussian convolution). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.GaussianRows

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Limits

/-- Weight of coordinate j in the stream: 1 for the embedding (j = 0), c for every block's branch. -/
def cf (c : ℝ) {m : ℕ} (j : Fin m) : ℝ := if (j : ℕ) = 0 then 1 else c

/-- The stream read from the first m coordinates of a row: x = Σ_j cf_j u_j (u_0 + c Σ_(j ≥ 1) u_j). -/
def strmL (c : ℝ) {m : ℕ} (u : Fin m → ℝ) : ℝ := ∑ j, cf c j * u j

/-- The variance of the stream: Σ_j cf_j² v_j. -/
def qvar (c : ℝ) {m : ℕ} (v : Fin m → NNReal) : ℝ := ∑ j, cf c j ^ 2 * (v j : ℝ)

lemma qvar_nonneg (c : ℝ) {m : ℕ} (v : Fin m → NNReal) : 0 ≤ qvar c v :=
  Finset.sum_nonneg fun j _ => mul_nonneg (sq_nonneg _) (v j).2

/-- The variance as a non-negative real. -/
def qvarN (c : ℝ) {m : ℕ} (v : Fin m → NNReal) : NNReal := ⟨qvar c v, qvar_nonneg c v⟩

lemma coe_qvarN (c : ℝ) {m : ℕ} (v : Fin m → NNReal) : (qvarN c v : ℝ) = qvar c v := rfl

/-- A real function pseudo-Lipschitz of degree p. -/
def PL1 (f : ℝ → ℝ) (L : ℝ) (p : ℕ) : Prop := ∀ x y, |f x - f y| ≤ L * (1 + |x| + |y|) ^ p * |x - y|

lemma strmL_snoc (c : ℝ) {m : ℕ} (u : Fin (m + 1) → ℝ) (z : ℝ) :
    strmL c (Fin.snoc (α := fun _ => ℝ) u z : Fin (m + 2) → ℝ) = strmL c u + c * z := by
  unfold strmL
  rw [Fin.sum_univ_castSucc]
  simp [cf, Fin.snoc_castSucc]

lemma abs_wsum_le {m : ℕ} (a : Fin m → ℝ) (u : Fin m → ℝ) : |∑ j, a j * u j| ≤ (∑ j, |a j|) * ‖u‖ := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm u j) (abs_nonneg _)

/-- A function of a weighted sum of the row is pseudo-Lipschitz when the outer function is. -/
lemma pl_comp_wsum {m : ℕ} (a : Fin m → ℝ) {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) :
    PseudoLipschitz (fun u : Fin m → ℝ => f (∑ j, a j * u j)) (L * (1 + ∑ j, |a j|) ^ (p + 1)) p := by
  intro u u'
  set A := 1 + ∑ j, |a j| with hA
  have hS : 0 ≤ ∑ j, |a j| := Finset.sum_nonneg fun j _ => abs_nonneg _
  have hA1 : 1 ≤ A := by linarith
  have h1 : |∑ j, a j * u j| ≤ A * ‖u‖ := (abs_wsum_le a u).trans
    (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _))
  have h2 : |∑ j, a j * u' j| ≤ A * ‖u'‖ := (abs_wsum_le a u').trans
    (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _))
  have h3 : |∑ j, a j * u j - ∑ j, a j * u' j| ≤ A * ‖u - u'‖ := by
    have : ∑ j, a j * u j - ∑ j, a j * u' j = ∑ j, a j * (u - u') j := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by simp [mul_sub]
    rw [this]
    exact (abs_wsum_le a (u - u')).trans (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _))
  have hs : 1 + |∑ j, a j * u j| + |∑ j, a j * u' j| ≤ A * (1 + ‖u‖ + ‖u'‖) := by
    nlinarith [norm_nonneg u, norm_nonneg u']
  have hs0 : 0 ≤ 1 + |∑ j, a j * u j| + |∑ j, a j * u' j| := by positivity
  calc |f (∑ j, a j * u j) - f (∑ j, a j * u' j)|
      ≤ L * (1 + |∑ j, a j * u j| + |∑ j, a j * u' j|) ^ p * |∑ j, a j * u j - ∑ j, a j * u' j| :=
        hf _ _
    _ ≤ L * (A * (1 + ‖u‖ + ‖u'‖)) ^ p * (A * ‖u - u'‖) := by
        gcongr
    _ = L * A ^ (p + 1) * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by
        rw [mul_pow]; ring


/-- A scalar function viewed as a function of a one-coordinate row. -/
lemma pl1_row {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) :
    PseudoLipschitz (fun u : Fin 1 → ℝ => f (u 0)) (L * (1 + ∑ _j : Fin 1, |(1 : ℝ)|) ^ (p + 1)) p := by
  have h := pl_comp_wsum (fun _ : Fin 1 => (1 : ℝ)) hL hf
  simpa using h

lemma PL1.continuous {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) : Continuous f := by
  have h := (pl1_row hL hf).continuous
  have : f = (fun u : Fin 1 → ℝ => f (u 0)) ∘ (fun x : ℝ => fun _ : Fin 1 => x) := rfl
  rw [this]
  exact h.comp (continuous_pi fun _ => continuous_id)

lemma PL1.growth {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) :
    ∃ C, ∀ x, |f x| ≤ C * (1 + |x| ^ (p + 1)) := by
  have h := pl1_row hL hf
  refine ⟨(|f 0| + |L * (1 + ∑ _j : Fin 1, |(1 : ℝ)|) ^ (p + 1)|) * 2 ^ (p + 1), fun x => ?_⟩
  have hg := h.growth (fun _ => x)
  have hn : ‖(fun _ : Fin 1 => x)‖ = |x| := by simp
  rw [hn] at hg
  simp only [Pi.zero_apply] at hg
  have := one_add_pow_le |x| (abs_nonneg x) (p + 1)
  rw [abs_abs] at this
  calc |f x| ≤ (|f 0| + |L * (1 + ∑ _j : Fin 1, |(1 : ℝ)|) ^ (p + 1)|) * (1 + |x|) ^ (p + 1) := hg
    _ ≤ (|f 0| + |L * (1 + ∑ _j : Fin 1, |(1 : ℝ)|) ^ (p + 1)|) * (2 ^ (p + 1) * (1 + |x| ^ (p + 1))) :=
        mul_le_mul_of_nonneg_left this (by positivity)
    _ = _ := by ring

lemma PL1.integrable {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) (v : NNReal) :
    Integrable f (gaussianReal 0 v) := by
  obtain ⟨C, hC⟩ := hf.growth hL
  exact integrable_of_growth (hf.continuous hL).measurable hC v

/-- Gaussian convolution: E_x E_z f(x + c z) = E f(Y), x ~ N(0, Q), z ~ N(0, v), Y ~ N(0, Q + c² v). -/
lemma integral_conv_gauss {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) (Q v : NNReal) (c : ℝ) :
    ∫ x, (∫ z, f (x + c * z) ∂(gaussianReal 0 v)) ∂(gaussianReal 0 Q)
      = ∫ y, f y ∂(gaussianReal 0 (Q + NNReal.mk (c ^ 2) (sq_nonneg c) * v)) := by
  have hconv : gaussianReal 0 Q ∗ gaussianReal 0 (NNReal.mk (c ^ 2) (sq_nonneg c) * v)
      = gaussianReal 0 (Q + NNReal.mk (c ^ 2) (sq_nonneg c) * v) := by
    rw [gaussianReal_conv_gaussianReal]; simp
  have hint : Integrable f (gaussianReal 0 Q ∗ gaussianReal 0 (NNReal.mk (c ^ 2) (sq_nonneg c) * v)) := by
    rw [hconv]; exact hf.integrable hL _
  rw [← hconv, integral_conv hint]
  refine integral_congr_ae (Eventually.of_forall fun x => ?_)
  simp only
  have hmap := gaussianReal_map_const_mul (μ := 0) (v := v) c
  rw [mul_zero] at hmap
  rw [← hmap, integral_map (by fun_prop)]
  exact ((hf.continuous hL).comp (continuous_const.add continuous_id)).aestronglyMeasurable


/-- The average over one more Gaussian coordinate of a pseudo-Lipschitz function of the sum is pseudo-Lipschitz. -/
lemma PL1.cond {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) (c : ℝ) (ν : NNReal) :
    ∃ L' : ℝ, 0 ≤ L' ∧ PL1 (fun x => ∫ z, f (x + c * z) ∂(gaussianReal 0 ν)) L' p := by
  have hψ := pl_comp_wsum ![1, c] hL hf
  have hc := pseudoLipschitz_condAvg hψ ν
  refine ⟨|L * (1 + ∑ j, |(![1, c] : Fin 2 → ℝ) j|) ^ (p + 1)| * 2 ^ p * ∫ z, (1 + |z|) ^ p ∂(gaussianReal 0 ν),
    ?_, fun x y => ?_⟩
  · exact mul_nonneg (mul_nonneg (abs_nonneg _) (by positivity))
      (integral_nonneg fun z => by positivity)
  · have h := hc (fun _ => x) (fun _ => y)
    have hx : condAvg (fun u : Fin 2 → ℝ => f (∑ j, (![1, c] : Fin 2 → ℝ) j * u j)) ν (fun _ : Fin 1 => x)
        = ∫ z, f (x + c * z) ∂(gaussianReal 0 ν) := by
      unfold condAvg
      refine integral_congr_ae (Eventually.of_forall fun z => ?_)
      simp [Fin.sum_univ_two, Fin.snoc]
    have hy : condAvg (fun u : Fin 2 → ℝ => f (∑ j, (![1, c] : Fin 2 → ℝ) j * u j)) ν (fun _ : Fin 1 => y)
        = ∫ z, f (y + c * z) ∂(gaussianReal 0 ν) := by
      unfold condAvg
      refine integral_congr_ae (Eventually.of_forall fun z => ?_)
      simp [Fin.sum_univ_two, Fin.snoc]
    rw [hx, hy] at h
    have hn : ‖(fun _ : Fin 1 => x) - (fun _ : Fin 1 => y)‖ = |x - y| := by
      rw [show ((fun _ : Fin 1 => x) - fun _ => y) = fun _ => x - y from rfl]
      simp
    rw [hn] at h
    simpa using h

/-- E over the iterated Gaussian integral of a pseudo-Lipschitz function of the weighted sum of the coordinates:
    the sum is N(0, Σ cf² v). -/
theorem gaussIter_strmL (c : ℝ) : ∀ (m : ℕ) (f : ℝ → ℝ) (L : ℝ) (p : ℕ), 0 ≤ L → PL1 f L p →
    ∀ v : Fin (m + 1) → NNReal,
      gaussIter (m + 1) v (fun u => f (strmL c u)) = ∫ x, f x ∂(gaussianReal 0 (qvarN c v))
  | 0 => by
      intro f L p _ _ v
      show ∫ z, f (strmL c (Fin.snoc (α := fun _ => ℝ) (Fin.elim0 : Fin 0 → ℝ) z : Fin 1 → ℝ))
        ∂(gaussianReal 0 (v (Fin.last 0))) = _
      have h1 : ∀ z, strmL c (Fin.snoc (α := fun _ => ℝ) (Fin.elim0 : Fin 0 → ℝ) z : Fin 1 → ℝ) = z := by
        intro z
        simp [strmL, cf, Fin.snoc]
      simp only [h1]
      have h2 : qvarN c v = v (Fin.last 0) := by
        apply NNReal.eq
        rw [coe_qvarN]
        simp [qvar, cf]
      rw [h2]
  | m + 1 => by
      intro f L p hL hf v
      obtain ⟨L', hL', hg⟩ := hf.cond hL c (v (Fin.last (m + 1)))
      show gaussIter (m + 1) (Fin.init v) (fun u => ∫ z, f (strmL c (Fin.snoc (α := fun _ => ℝ) u z : Fin (m + 2) → ℝ))
        ∂(gaussianReal 0 (v (Fin.last (m + 1))))) = _
      have h1 : (fun u : Fin (m + 1) → ℝ => ∫ z, f (strmL c (Fin.snoc (α := fun _ => ℝ) u z : Fin (m + 2) → ℝ))
          ∂(gaussianReal 0 (v (Fin.last (m + 1)))))
          = fun u => (fun x => ∫ z, f (x + c * z) ∂(gaussianReal 0 (v (Fin.last (m + 1))))) (strmL c u) := by
        funext u
        simp only [strmL_snoc]
      have hq : qvarN c v = qvarN c (Fin.init v) + NNReal.mk (c ^ 2) (sq_nonneg c) * v (Fin.last (m + 1)) := by
        apply NNReal.eq
        rw [NNReal.coe_add, NNReal.coe_mul, coe_qvarN, coe_qvarN, NNReal.coe_mk]
        unfold qvar
        rw [Fin.sum_univ_castSucc]
        simp [cf, Fin.init]
      rw [h1, gaussIter_strmL c m _ L' p hL' hg (Fin.init v), hq, integral_conv_gauss hL hf]

end TensorEngine.Programs.ResNet
