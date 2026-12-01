/- Non-vacuity witness of claims.PROPAGATION_SPLIT: for every sizes m, p >= 1 and k != 0 the hypotheses of
   `propagation_split_bound` hold for a Gaussian matrix Z (p x m), a built part b = k Z^T 1 (b_j = k sum_i Z_ij: it
   depends on Z, and is not independent of it) and an independent part e (independent Gaussian entries), both nonzero
   (E b_j^2 = k^2 p, E e_j^2 = 1); b is the canonical `Ops.linearT` k Z 1 and e has mean zero
   (`propagation_split_exact`). All on one product space of independent standard Gaussians (`WitnessSpace.lean`): the
   entries of Z and of e are distinct coordinates. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import TensorEngine.Proofs.TrainedRules.WitnessSpace

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

/-- The coordinates: the entries of Z and those of e. -/
abbrev SIdx (m p : ℕ) : Type := (Fin p × Fin m) ⊕ Fin m

noncomputable instance (m p : ℕ) : MeasureSpace (SIdx m p → ℝ) := ⟨gaussPi (SIdx m p)⟩

instance (m p : ℕ) : IsProbabilityMeasure (volume : Measure (SIdx m p → ℝ)) :=
  inferInstanceAs (IsProbabilityMeasure (gaussPi (SIdx m p)))

variable {m p : ℕ}

def zS : Fin p → Fin m → (SIdx m p → ℝ) → ℝ := fun i j a => a (Sum.inl (i, j))

def eS : Fin m → (SIdx m p → ℝ) → ℝ := fun j a => a (Sum.inr j)

/-- b = k Z^T 1. -/
def bS (k : ℝ) : Fin m → (SIdx m p → ℝ) → ℝ := fun j a => k * ∑ i : Fin p, a (Sum.inl (i, j))

theorem eS_measurable (j : Fin m) : Measurable (eS (m := m) (p := p) j) := measurable_pi_apply _

/-- E[a_x a_y] = 1 if x = y, else 0, for the coordinates. -/
theorem ic_mul (x y : SIdx m p) :
    ∫ ω : SIdx m p → ℝ, ω x * ω y ∂(volume : Measure (SIdx m p → ℝ)) = if x = y then 1 else 0 := by
  by_cases h : x = y
  · subst h
    simp only [if_true]
    have := integral_coord_sq (ι := SIdx m p) x
    change ∫ ω : SIdx m p → ℝ, ω x * ω x ∂(gaussPi (SIdx m p)) = 1
    simpa [sq] using this
  · simp only [h, if_false]
    exact integral_coord_mul (ι := SIdx m p) h

theorem zS_measurable (i : Fin p) (j : Fin m) : Measurable (zS (m := m) (p := p) i j) := measurable_pi_apply _

theorem zS_indep : iIndepFun (fun q : Fin p × Fin m => zS (m := m) (p := p) q.1 q.2) :=
  (iIndep_coord (ι := SIdx m p)).precomp (g := fun q : Fin p × Fin m => (Sum.inl q : SIdx m p)) Sum.inl_injective

theorem zS_law (i : Fin p) (j : Fin m) : HasLaw (zS (m := m) (p := p) i j) (gaussianReal 0 1) :=
  hasLaw_coord (ι := SIdx m p) (Sum.inl (i, j))

theorem eS_memLp (j : Fin m) : MemLp (eS (m := m) (p := p) j) 2 := memLp_coord (ι := SIdx m p) (Sum.inr j)

theorem bS_memLp (k : ℝ) (j : Fin m) : MemLp (bS (m := m) (p := p) k j) 2 := by
  have h := (memLp_finset_sum (Finset.univ : Finset (Fin p)) fun i _ => memLp_coord (ι := SIdx m p) (Sum.inl (i, j)))
  exact h.const_mul k

theorem zS_eS_indep : IndepFun (fun ω (q : Fin p × Fin m) => zS (m := m) (p := p) q.1 q.2 ω)
    (fun ω j => eS (m := m) (p := p) j ω) := by
  classical
  refine indep_of_depends_on (ι := SIdx m p) ((Finset.univ : Finset (Fin p × Fin m)).image Sum.inl)
    ((Finset.univ : Finset (Fin m)).image Sum.inr) ?_ _ _ (measurable_pi_iff.2 fun q => zS_measurable q.1 q.2) (measurable_pi_iff.2 fun j => eS_measurable j) ?_ ?_
  · rw [Finset.disjoint_left]
    intro x hx hx'
    simp only [Finset.mem_image] at hx hx'
    obtain ⟨q, _, rfl⟩ := hx
    obtain ⟨j, _, h⟩ := hx'
    cases h
  · intro a a' h
    funext q
    exact h (Sum.inl q) (by simp)
  · intro a a' h
    funext j
    exact h (Sum.inr j) (by simp)

theorem eS_sq (j : Fin m) : ∫ ω, (eS (m := m) (p := p) j ω) ^ 2 ∂(volume : Measure (SIdx m p → ℝ)) = 1 :=
  integral_coord_sq (ι := SIdx m p) (Sum.inr j)

theorem bS_sq (k : ℝ) (j : Fin m) : ∫ ω, (bS (m := m) (p := p) k j ω) ^ 2 = k ^ 2 * p := by
  have hcoord : ∀ i i' : Fin p, ∫ ω : SIdx m p → ℝ, ω (Sum.inl (i, j)) * ω (Sum.inl (i', j))
      = if i = i' then 1 else 0 := by
    intro i i'
    simpa using ic_mul (m := m) (p := p) (Sum.inl (i, j)) (Sum.inl (i', j))
  have hint : ∀ i i' : Fin p, Integrable (fun ω : SIdx m p → ℝ => ω (Sum.inl (i, j)) * ω (Sum.inl (i', j))) := fun i i' =>
    (memLp_coord (ι := SIdx m p) (Sum.inl (i, j))).integrable_mul (memLp_coord (ι := SIdx m p) (Sum.inl (i', j)))
  have e : ∀ ω : SIdx m p → ℝ, (bS (m := m) (p := p) k j ω) ^ 2
      = k ^ 2 * ∑ i, ∑ i', ω (Sum.inl (i, j)) * ω (Sum.inl (i', j)) := by
    intro ω
    simp only [bS]
    rw [mul_pow, sq (∑ i : Fin p, ω (Sum.inl (i, j))), Finset.sum_mul_sum]
  simp only [e]
  rw [integral_const_mul, integral_finset_sum _ fun i _ => integrable_finset_sum _ fun i' _ => hint i i']
  simp only [integral_finset_sum _ fun i' _ => hint _ i', hcoord]
  simp

theorem eS_mean (j : Fin m) : ∫ ω, eS (m := m) (p := p) j ω ∂(volume : Measure (SIdx m p → ℝ)) = 0 :=
  integral_coord (ι := SIdx m p) (Sum.inr j)

/-- b is the canonical built part `Ops.linearT` k Z 1. -/
theorem bS_canonical (k : ℝ) (j : Fin m) (ω : SIdx m p → ℝ) :
    bS k j ω = Ops.linearT k (fun i' j' => zS i' j' ω) (fun _ => 1) j := by
  simp [bS, zS, mul_comm]

theorem zS_not_indep (k : ℝ) (hk : k ≠ 0) (i : Fin p) (j : Fin m) :
    ¬ IndepFun (zS (m := m) (p := p) i j) (bS (m := m) (p := p) k j) := by
  intro h
  have h1 := h.integral_mul_eq_mul_integral (zS_measurable i j).aestronglyMeasurable
    (bS_memLp k j).aestronglyMeasurable
  have hz : ∫ ω, zS (m := m) (p := p) i j ω = 0 := integral_coord (ι := SIdx m p) (Sum.inl (i, j))
  rw [hz, zero_mul] at h1
  have h2 : ∫ ω : SIdx m p → ℝ, zS (m := m) (p := p) i j ω * bS (m := m) (p := p) k j ω = k := by
    have hcoord : ∀ i' : Fin p, ∫ ω : SIdx m p → ℝ, ω (Sum.inl (i, j)) * ω (Sum.inl (i', j))
        = if i = i' then 1 else 0 := by
      intro i'
      simpa using ic_mul (m := m) (p := p) (Sum.inl (i, j)) (Sum.inl (i', j))
    have hint : ∀ i' : Fin p, Integrable (fun ω : SIdx m p → ℝ => ω (Sum.inl (i, j)) * ω (Sum.inl (i', j))) := fun i' =>
      (memLp_coord (ι := SIdx m p) (Sum.inl (i, j))).integrable_mul (memLp_coord (ι := SIdx m p) (Sum.inl (i', j)))
    have e : ∀ ω : SIdx m p → ℝ, zS (m := m) (p := p) i j ω * bS (m := m) (p := p) k j ω
        = k * ∑ i', ω (Sum.inl (i, j)) * ω (Sum.inl (i', j)) := by
      intro ω
      simp only [zS, bS, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i' _ => by ring
    simp only [e]
    rw [integral_const_mul, integral_finset_sum _ fun i' _ => hint i']
    simp [hcoord]
  have h1' : ∫ ω : SIdx m p → ℝ, zS (m := m) (p := p) i j ω * bS (m := m) (p := p) k j ω = 0 := h1
  rw [h2] at h1'
  exact hk h1'

end TensorEngine.Rules.Trained.Witness
