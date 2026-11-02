/- A small calculus of pseudo-Lipschitz functions (existential constants): sums, products, scalar multiples, finite
   sums, composition with a Lipschitz outer function, coordinates. Used to show that per-block attention and gated
   expert nonlinearities are pseudo-Lipschitz (the hypothesis `Blocks.BlockPL`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.Witness

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Pseudo-Lipschitz with some constants. -/
def PLx {n : ℕ} (f : (Fin n → ℝ) → ℝ) : Prop := ∃ (L : ℝ) (p : ℕ), PseudoLipschitz f L p

namespace PLx

variable {n : ℕ}

lemma coord (i : Fin n) : PLx (fun v : Fin n → ℝ => v i) := ⟨1, 0, pl_coord i⟩

lemma const (c : ℝ) : PLx (fun _ : Fin n → ℝ => c) := ⟨0, 0, pl_const c⟩

lemma mono {f : (Fin n → ℝ) → ℝ} {L : ℝ} {p p' : ℕ} (hf : PseudoLipschitz f L p) (hp : p ≤ p') :
    PseudoLipschitz f |L| p' := by
  intro u u'
  have h := hf.abs_const u u'
  refine h.trans ?_
  have h1 : (1 + ‖u‖ + ‖u'‖) ^ p ≤ (1 + ‖u‖ + ‖u'‖) ^ p' :=
    pow_le_pow_right₀ (by linarith [norm_nonneg u, norm_nonneg u']) hp
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 (abs_nonneg _)) (norm_nonneg _)

lemma add {f g : (Fin n → ℝ) → ℝ} (hf : PLx f) (hg : PLx g) : PLx (fun v => f v + g v) := by
  obtain ⟨Lf, pf, hf⟩ := hf
  obtain ⟨Lg, pg, hg⟩ := hg
  have h1 := mono hf (le_max_left pf pg)
  have h2 := mono hg (le_max_right pf pg)
  refine ⟨|Lf| + |Lg|, max pf pg, fun u u' => ?_⟩
  have a1 := h1 u u'
  have a2 := h2 u u'
  calc |f u + g u - (f u' + g u')| = |(f u - f u') + (g u - g u')| := by ring_nf
    _ ≤ |f u - f u'| + |g u - g u'| := abs_add_le _ _
    _ ≤ |Lf| * (1 + ‖u‖ + ‖u'‖) ^ max pf pg * ‖u - u'‖ + |Lg| * (1 + ‖u‖ + ‖u'‖) ^ max pf pg * ‖u - u'‖ := by
        exact add_le_add a1 a2
    _ = (|Lf| + |Lg|) * (1 + ‖u‖ + ‖u'‖) ^ max pf pg * ‖u - u'‖ := by ring

lemma mul {f g : (Fin n → ℝ) → ℝ} (hf : PLx f) (hg : PLx g) : PLx (fun v => f v * g v) := by
  obtain ⟨Lf, pf, hf⟩ := hf
  obtain ⟨Lg, pg, hg⟩ := hg
  exact ⟨_, _, PseudoLipschitz.mul' hf hg⟩

lemma const_mul (c : ℝ) {f : (Fin n → ℝ) → ℝ} (hf : PLx f) : PLx (fun v => c * f v) :=
  (const c).mul hf

lemma sub {f g : (Fin n → ℝ) → ℝ} (hf : PLx f) (hg : PLx g) : PLx (fun v => f v - g v) := by
  simpa only [neg_one_mul, ← sub_eq_add_neg] using hf.add (hg.const_mul (-1))

lemma mul_const {f : (Fin n → ℝ) → ℝ} (hf : PLx f) (c : ℝ) : PLx (fun v => f v * c) :=
  hf.mul (const c)

lemma sum {ι : Type*} (s : Finset ι) {f : ι → (Fin n → ℝ) → ℝ} (hf : ∀ i ∈ s, PLx (f i)) :
    PLx (fun v => ∑ i ∈ s, f i v) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using const (n := n) 0
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hf j (Finset.mem_insert_self j s)).add (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

/-- A Lipschitz function (constant c, sup norm) of finitely many pseudo-Lipschitz functions (same constants). -/
lemma comp_lip {r : ℕ} {g : (Fin r → ℝ) → ℝ} (c : ℝ) (hg : ∀ u u', |g u - g u'| ≤ c * ‖u - u'‖)
    {s : Fin r → (Fin n → ℝ) → ℝ} (hs : ∀ j, PLx (s j)) : PLx (fun v => g (fun j => s j v)) := by
  choose L p hp using hs
  set P := ∑ j, p j
  set A := ∑ j, |L j|
  have hc : 0 ≤ |c| := abs_nonneg c
  refine ⟨|c| * (A + 1), P, fun u u' => ?_⟩
  have hbound : ‖(fun j => s j u) - (fun j => s j u')‖ ≤ (A + 1) * (1 + ‖u‖ + ‖u'‖) ^ P * ‖u - u'‖ := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    simp only [Pi.sub_apply, Real.norm_eq_abs]
    have h1 := (hp j).abs_const u u'
    have h2 : (1 + ‖u‖ + ‖u'‖) ^ p j ≤ (1 + ‖u‖ + ‖u'‖) ^ P :=
      pow_le_pow_right₀ (by linarith [norm_nonneg u, norm_nonneg u'])
        (Finset.single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (Finset.mem_univ j))
    have h3 : |L j| ≤ A + 1 := by
      have := Finset.single_le_sum (f := fun j => |L j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)
      linarith
    calc |s j u - s j u'| ≤ |L j| * (1 + ‖u‖ + ‖u'‖) ^ p j * ‖u - u'‖ := h1
      _ ≤ (A + 1) * (1 + ‖u‖ + ‖u'‖) ^ P * ‖u - u'‖ := by gcongr
  calc |g (fun j => s j u) - g (fun j => s j u')| ≤ c * ‖(fun j => s j u) - (fun j => s j u')‖ := hg _ _
    _ ≤ |c| * ((A + 1) * (1 + ‖u‖ + ‖u'‖) ^ P * ‖u - u'‖) :=
        (mul_le_mul_of_nonneg_right (le_abs_self c) (norm_nonneg _)).trans
          (mul_le_mul_of_nonneg_left hbound hc)
    _ = |c| * (A + 1) * (1 + ‖u‖ + ‖u'‖) ^ P * ‖u - u'‖ := by ring

end PLx

end TensorEngine.Blocks
