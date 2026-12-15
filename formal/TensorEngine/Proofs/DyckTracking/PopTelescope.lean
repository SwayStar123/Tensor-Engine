/- Telescoping the empirical average of the population kernels of a test down the prefixes of a sample. -/
import TensorEngine.Proofs.DyckTracking.Telescope
import TensorEngine.Proofs.DyckTracking.Smoothing

open MeasureTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M 0} {a : C}

/-- The population law of the longer prefix integrates a Borel test as its population kernel does. -/
lemma pop_Q {f : Row (k+1) → ℝ} (h : Admissible U K) (hk : k < K) (i : Region U K R) (hf : Measurable f) (hg : PolyBounded f) :
    pop i f = pop i (Q i f) := by
  obtain ⟨_,_,_,_,-,-,-,-,hs⟩ := (region_population (R := R) h hk).steps k (Nat.lt_succ_self _)
  have : ∀ i : Region U K R, IsProbabilityMeasure (laws U K R k i) :=
    fun i => population_probability h.borel hk.le
  exact hs.integral inside_zero i hf hg

/-- The error of replacing the fitted kernel of a step by its population kernel under the empirical average. -/
def StepErr (a : C) (t : ℕ) (x : Sample U K R k) (g : Row (k+1) → ℝ) : ℝ :=
  emp x a (smoothed U t (thetaHat x) (slopeHat x t) (scaleHat x) g) - emp x a (Qn U x.i.val k g)

/-- A step of another class has no kernel error. -/
lemma StepErr_inactive {x : Sample U K R k} {g : Row (k+1) → ℝ} (hr : Reads U a g)
    (hc : U.skeleton.outputClass k ≠ a) : StepErr a t x g = 0 := by
  unfold StepErr Qn smoothed
  rw [kernel_inactive hr hc, kernel_inactive hr hc, sub_self]

/-- One step of the sample: the change of the average of the population kernels is the local error plus the kernel
error. -/
lemma emp_step {y : Sample U K R (k+1)} {g : Row (k+1) → ℝ} {g' : Row k → ℝ} (hg : g' = Qn U y.i.val k g) :
    emp y a g - emp y.prev a g' = localErr a t y g + StepErr a t y.prev g := by
  subst hg
  unfold localErr StepErr
  simp only [Sample.prev]
  ring

/-- Every prefix of a sample has kernel error at most `e` for the chain `g`. -/
def KernBounded (a : C) (tt : ℕ → ℕ) (g : ∀ j, Row j → ℝ) (e : ℕ → ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => |StepErr a (tt k) x.prev (g (k+1))| ≤ e k ∧ KernBounded a tt g e x.prev

/-- The average of the terminal test of the population kernel chain is its population up to the sum of the local and
kernel errors of the prefixes, the chain `g` being the parameter `z` of a jet chain `G`. -/
theorem telescope_pop (h : Admissible U K) {p : ℕ} {tt : ℕ → ℕ} {G : ∀ j, Row j → Jet p} {g : ∀ j, Row j → ℝ}
    {η e : ℕ → ℝ} {z : Param p} (hz : inside z) (hG : ∀ j ≤ K, ∀ u, G j u (base p) z = g j u)
    (hm : ∀ j ≤ K, Measurable (g j)) (hp : ∀ j ≤ K, PolyBounded (g j)) :
    ∀ {k}, k ≤ K → ∀ x : Sample U K R k, (∀ j < K, g j = Qn U x.i.val j (g (j+1))) → Bounded a tt G η x →
      KernBounded a tt g e x → |emp x a (g k) - pop x.i (g k)| ≤ ∑ j ∈ range k, (η j + e j) := by
  intro k
  induction k with
  | zero =>
    intro _ x _ _ _
    rw [emp_zero, pop_zero]
    simp
  | succ k ih =>
    intro hk x hc hb hs
    have hkK : k < K := hk
    have hq : pop x.i (g (k+1)) = pop x.i (g k) := by
      rw [pop_Q h hkK x.i (hm _ hk) (hp _ hk), Q, ← hc k hkK]
    have e1 := emp_step (a := a) (t := tt k) (hc k hkK ▸ rfl : g k = Qn U x.i.val k (g (k+1)))
    rw [hq, sum_range_succ]
    have e2 : emp x a (g (k+1)) - pop x.i (g k) = (emp x.prev a (g k) - pop x.i (g k)) +
        (localErr a (tt k) x (g (k+1)) + StepErr a (tt k) x.prev (g (k+1))) := by
      rw [← e1]
      ring
    rw [e2]
    refine (abs_add_le _ _).trans ?_
    have h3 : |emp x.prev a (g k) - pop x.i (g k)| ≤ ∑ j ∈ range k, (η j + e j) :=
      ih hkK.le x.prev hc hb.2 hs.2
    have hl := hb.1 z hz
    rw [show (fun u => G (k+1) u (base p) z) = g (k+1) from funext (hG (k+1) hk)] at hl
    have h4 := (abs_add_le _ _).trans (add_le_add hl hs.1)
    linarith

end TensorEngine.DyckTracking
