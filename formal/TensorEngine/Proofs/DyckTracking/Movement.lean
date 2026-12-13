/- Relative oscillation of kernel increments inside the rectangle of empirically attainable coefficients. -/
import TensorEngine.Proofs.DyckTracking.Convolve

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

variable (b : Band U K R k t) {i : Region U K R} {A a a' s s' δ : ℝ} {w : ℕ → ℝ} {p : ℕ}
  {f : Row (k+1) → ℝ}

def limit (b : Band U K R k t) := b.B + 1 + centre b + b.S / b.l

lemma Band.limit_bounds : b.B + 1 ≤ limit b ∧ centre b ≤ limit b ∧ b.S / b.l ≤ limit b := by
  have := b.big
  have := b.centre_pos
  have := div_nonneg (zero_le_one.trans b.high) b.low.le
  unfold limit
  constructor
  · linarith
  constructor <;> linarith

def secondary (U : Usage C M) (k t : ℕ) (u : Row (k+1)) := feature U k t (Fin.init u)

def moved (i : Region U K R) (k t : ℕ) (w : ℕ → ℝ) (j : ℕ) :=
  extendWeight k w j + span i k t * touched U t j * w k

def movedTwice (i : Region U K R) (k t : ℕ) (w : ℕ → ℝ) (j : ℕ) :=
  moved i k t w j + span i k t * touched U t j * moved i k t w k

def stepCost (V S l : ℝ) (p : ℕ) := kernelCost V S p + shiftCost V S l p * V

lemma stepCost_nonneg {V S l : ℝ} (hv : 0 ≤ V) (hs : 0 ≤ S) (hl : 0 < l) (p : ℕ) :
    0 ≤ stepCost V S l p := by
  have := gauss_moment_nonneg p
  have := gauss_moment_nonneg (p+2)
  unfold stepCost kernelCost shiftCost
  positivity

def moveCost (b : Band U K R k t) (A : ℝ) (p : ℕ) :=
  A * 3^p * incCost (limit b) b.V b.S b.l p * stepCost (limit b * b.V) b.S b.l (b.d*(p+1))

def moveDegree (b : Band U K R k t) (p : ℕ) := b.d * (b.d*(p+1)+1)

lemma Band.limit_big : 1 ≤ limit b := le_trans (by linarith [b.big]) b.limit_bounds.1

lemma moveCost_nonneg (hA : 0 ≤ A) (p) : 0 ≤ moveCost b A p := by
  have hs := zero_le_one.trans b.high
  have hv := b.osc.nonneg
  exact mul_nonneg (mul_nonneg (by positivity) (inc_nonneg b.limit_big hv b.low hs p))
    (stepCost_nonneg (mul_nonneg (zero_le_one.trans b.limit_big) hv) hs b.low _)

private lemma inner_pb (hf : Osc A p w f) (ha : |a| ≤ limit b) (hs : 2*b.l ≤ s) (hu : s ≤ b.S) :
    PolyBounded (kernel (fun z => a * secondary U k t z) (residual b.l s) (f ∘ combine)) := by
  obtain ⟨hl,hh,_⟩ := residual_bounds b.low hs
  have hc := scaled_channel b.osc.init b.degree b.low hl (hh.trans hu)
    (zero_le_one.trans b.limit_big) ha zero_le_one (ha.trans_eq (mul_one _).symm)
  exact ⟨_,_,hc.growth_kernel hf.combine.nonneg hf.combine.growth⟩

private lemma split_smoothed (hf : Osc A p w f) (hl : 2*b.l ≤ s) (a a' : ℝ) :
    smoothed U t a s f = kernel (fun u => a' * feature U k t u) b.l
      (kernel (fun z => (a-a') * secondary U k t z) (residual b.l s) (f ∘ combine)) := by
  funext u
  have he (z) : a * feature U k t z = a' * feature U k t z + (a-a') * feature U k t z := by ring
  unfold smoothed
  rw [funext he]
  exact kernel_split hf.meas ⟨_,_,hf.growth⟩ b.low hl
    (fun z => a' * feature U k t z) (fun z => (a-a') * feature U k t z) _

/-- Two applications of the ordinary kernel estimate after splitting off variance l². -/
theorem movement (hf : Osc A p w f)
    (hl : 2*b.l ≤ s) (hu : s ≤ b.S) (hl' : 2*b.l ≤ s') (hu' : s' ≤ b.S)
    (ha' : |a'| ≤ (b.B+1) * span i k t) (hc' : |a'| ≤ centre b)
    (hd : 0 ≤ δ) (hd' : δ ≤ 1) (ha : |a-a'| ≤ δ * span i k t) (hs : |s-s'| ≤ δ) :
    Osc (moveCost b A p * δ) (moveDegree b p) (movedTwice i k t w)
      (fun u => smoothed U t a s f u - smoothed U t a' s' f u) := by
  obtain ⟨h1,h2,h3⟩ := b.limit_bounds
  have h4 := zero_le_one.trans b.limit_big
  have hD := (span_pos i k t).le
  have hD' := (b.mass i).trans ((le_add_of_nonneg_right zero_le_one).trans h1)
  have hlo := b.low
  obtain ⟨h₁,h₂,_⟩ := residual_bounds hlo hl
  obtain ⟨h₃,h₄,_⟩ := residual_bounds hlo hl'
  have hg := (residual_gap hlo hl hl' hu hu').trans (mul_le_mul h3 hs (abs_nonneg _) h4)
  have hI := increment_osc b.osc.init hf.combine b.degree hlo h₁ (h₂.trans hu) h₃ (h₄.trans hu')
    b.limit_big hD hD' hd hd' ha hg
  have hC := scaled_channel b.osc b.degree hlo le_rfl (show b.l ≤ b.S by linarith) h4 (hc'.trans h2) hD
    (ha'.trans (mul_le_mul_of_nonneg_right h1 hD))
  have H := kernel_osc hC hI
  have hZ : (fun z => (a'-a') * secondary U k t z) = 0 := by
    funext z
    simp
  have hB := ha.trans ((mul_le_of_le_one_left hD hd').trans hD')
  have hpb := inner_pb b hf (show |a'-a'| ≤ limit b by simpa using h4) hl' hu'
  rw [hZ] at hpb
  have he (u) : smoothed U t a s f u - smoothed U t a' s' f u =
      kernel (fun z => a' * feature U k t z) b.l
        (increment (secondary U k t) (a-a') (residual b.l s) (residual b.l s') (f ∘ combine)) u := by
    rw [split_smoothed b hf hl a a',split_smoothed b hf hl' a' a', hZ]
    have hm := kernel_meas (m := fun z => (a-a') * secondary U k t z) (measurable_const.mul b.osc.init.meas)
      (residual b.l s) hf.combine.meas
    erw [kernel,kernel,← integral_sub (fiber_integrable hm (inner_pb b hf hB hl hu) _ _ _)
      (fiber_integrable (kernel_meas (m := 0) measurable_const _ hf.combine.meas) hpb _ _ _)]
    rfl
  rw [funext he]
  unfold moveCost moveDegree stepCost
  rw [mul_right_comm _ _ δ]
  simp only [show extendWeight k w (k+1) = w k by simp [extendWeight]] at H
  exact H

end TensorEngine.DyckTracking
