import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Adaptive
import Mathlib.Logic.Equiv.Fin.Basic

open MeasureTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A X : Type*} [Fintype A] [MeasurableSpace X] {d : ℕ}

/-- The coefficients of a block may use earlier blocks, but not answers within the block. -/
structure BlockQueries (A X : Type*) [MeasurableSpace X] (d : ℕ) where
  coeff : (k : ℕ) → X × (Fin (k * d) → ℝ) → Fin d → A → ℝ
  measurable_coeff : ∀ k j, Measurable (fun h => coeff k h j)

/-- Read a block index and a coordinate from the scalar query index. -/
def BlockQueries.scalar (q : BlockQueries A X d) : Queries A X where
  coeff t h :=
    if hd : 0 < d then
      q.coeff (t / d) (h.1, h.2 ∘ Fin.castLE (Nat.div_mul_le_self t d))
        ⟨t % d, Nat.mod_lt t hd⟩
    else 0
  measurable_coeff t := by
    by_cases hd : 0 < d
    · simp only [dite_eq_left hd]
      exact (q.measurable_coeff _ _).comp (measurable_fst.prodMk
        (measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp measurable_snd))
    · simp only [dite_eq_right hd]
      exact measurable_const

omit [Fintype A] in
lemma BlockQueries.scalar_coeff (q : BlockQueries A X d) (x : X) {k : ℕ}
    (s : Fin (k * d) → ℝ) (i : Fin k) (j : Fin d) :
    let t := finProdFinEquiv (i,j)
    q.scalar.coeff t (x, s ∘ Fin.castLE t.isLt.le) =
      q.coeff i (x, s ∘ Fin.castLE (Nat.mul_le_mul_right d i.isLt.le)) j := by
  have hd : 0 < d := j.pos
  have hv : (finProdFinEquiv (i,j) : Fin (k*d)).val = j + d * i := rfl
  have hdiv : (j.val + d * i.val) / d = i.val := by
    rw [Nat.add_mul_div_left _ _ hd, Nat.div_eq_of_lt j.isLt, zero_add]
  have hmod : (j.val + d * i.val) % d = j.val := by
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt j.isLt]
  have hcast (a : ℕ) (j' : Fin d) (ha : a * d ≤ k * d) (hai : a = i.val) (hji : j' = j) :
      q.coeff a (x, s ∘ Fin.castLE ha) j' =
        q.coeff i (x, s ∘ Fin.castLE (Nat.mul_le_mul_right d i.isLt.le)) j := by
    subst a
    subst j'
    rfl
  simp only [BlockQueries.scalar, dite_eq_left hd]
  refine hcast _ _ ((Nat.div_mul_le_self _ _).trans (finProdFinEquiv (i,j)).isLt.le) hdiv (Fin.ext ?_)
  exact hmod

lemma observe_scalar_coord (q : Queries A X) (x : X) (Y : A → ℝ) {k : ℕ} (i : Fin k) :
    observe q x Y k i = dotProduct (q.coeff i (x, observe q x Y i)) Y := by
  have h := congrFun (observe_prefix q x Y (Nat.succ_le_of_lt i.isLt)) (Fin.last i.val)
  have hi : Fin.castLE (Nat.succ_le_of_lt i.isLt) (Fin.last i.val) = i := Fin.ext rfl
  simpa only [Function.comp_apply, hi, observe, Fin.snoc_last] using h

lemma BlockQueries.observe_coord (q : BlockQueries A X d) (x : X) (Y : A → ℝ) {k : ℕ}
    (i : Fin k) (j : Fin d) :
    observe q.scalar x Y (k*d) (finProdFinEquiv (i,j)) =
      dotProduct (q.coeff i (x, observe q.scalar x Y (i*d)) j) Y := by
  let t := finProdFinEquiv (i,j)
  rw [observe_scalar_coord]
  have hc := q.scalar_coeff x (observe q.scalar x Y (k*d)) i j
  change q.scalar.coeff t (x, _) = _ at hc
  rw [observe_prefix, observe_prefix] at hc
  exact congrArg (dotProduct · Y) hc

end TensorEngine.Gaussian.AdaptiveQueries
