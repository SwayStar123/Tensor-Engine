/- The executed row softmax and Sinkhorn over ℝ: the softmax is a probability vector, and both are measurable in
   their logits. -/
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic
import TensorEngine.OpsReal.Sinkhorn

namespace TensorEngine.Ops

open MeasureTheory

variable {Ω : Type*} {n iters : ℕ} {eps : ℝ}

/-- The executed row softmax over ℝ is a probability vector. -/
theorem softmaxRow_prob (hn : 0 < n) (x : Fin n → ℝ) :
    (∀ j, 0 ≤ softmaxRow x j) ∧ ∑ j, softmaxRow x j = 1 := by
  simp only [softmaxRow, sumFin_eq_sum, exp_real]
  have hS : 0 < ∑ k, Real.exp (x k - maxFin n x) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  exact ⟨fun j => (div_pos (Real.exp_pos _) hS).le, by rw [← Finset.sum_div, div_self hS.ne']⟩

/-- The executed max of a row is measurable in it (any σ-algebra). -/
theorem measurable_maxFin {m : MeasurableSpace Ω} {x : Ω → Fin n → ℝ} (hx : Measurable[m] x) :
    Measurable[m] fun ω => maxFin n (x ω) := by
  have key : ∀ (l : List (Fin n)) (f : Ω → ℝ), Measurable[m] f →
      Measurable[m] fun ω => l.foldl (fun acc j => max acc (x ω j)) (f ω) := by
    intro l
    induction l with
    | nil => exact fun f hf => hf
    | cons j l ih => exact fun f hf => ih _ (hf.max ((measurable_pi_apply j).comp hx))
  unfold maxFin
  cases List.finRange n with
  | nil => exact measurable_const
  | cons i l => exact key l _ ((measurable_pi_apply i).comp hx)

/-- A row softmax entry is measurable in its logits (any σ-algebra). -/
theorem measurable_softmaxRow {m : MeasurableSpace Ω} {x : Ω → Fin n → ℝ} (hx : Measurable[m] x)
    (j : Fin n) : Measurable[m] fun ω => softmaxRow (x ω) j := by
  have hmax := measurable_maxFin hx
  simp only [softmaxRow, sumFin_eq_sum, exp_real]
  exact (((measurable_pi_apply j).comp hx).sub hmax).exp.div
    (Finset.measurable_sum _ fun k _ => (((measurable_pi_apply k).comp hx).sub hmax).exp)

/-- The executed Sinkhorn is measurable in its logits (any σ-algebra). -/
theorem measurable_sinkhorn {m : MeasurableSpace Ω} {F : Ω → Fin n → Fin n → ℝ} (hF : Measurable[m] F) :
    Measurable[m] fun ω => sinkhorn iters eps (F ω) := by
  have hc : ∀ {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G → ∀ i j, Measurable[m] fun ω => G ω i j :=
    fun hG i j => (measurable_pi_apply j).comp ((measurable_pi_apply i).comp hG)
  have hpi : ∀ {G : Ω → Fin n → Fin n → ℝ}, (∀ i j, Measurable[m] fun ω => G ω i j) →
      Measurable[m] G :=
    fun h => measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => h i j
  have hrows : ∀ {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G → Measurable[m] fun ω =>
      sinkhornRows eps (G ω) :=
    fun hG => hpi fun i j => by
      simp only [sinkhornRows_apply]
      exact (hc hG i j).div ((Finset.measurable_sum _ fun k _ => hc hG i k).add_const _)
  have hcols : ∀ {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G → Measurable[m] fun ω =>
      sinkhornCols eps (G ω) :=
    fun hG => hpi fun i j => by
      simp only [sinkhornCols_apply]
      exact (hc hG i j).div ((Finset.measurable_sum _ fun k _ => hc hG k j).add_const _)
  have hrounds : ∀ (t : ℕ) {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G →
      Measurable[m] fun ω => sinkhornRounds eps t (G ω) := by
    intro t
    induction t with
    | zero => exact fun hG => hG
    | succ t ih => exact fun hG => ih (hcols (hrows hG))
  have hsoft : Measurable[m] fun ω => sinkhornSoftmax eps (F ω) := hpi fun i j => by
    have hmax := measurable_maxFin (n := n) ((measurable_pi_apply i).comp hF)
    simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum, exp_real]
    exact (((hc hF i j).sub hmax).exp.div (Finset.measurable_sum _ fun k _ => ((hc hF i k).sub hmax).exp)).add_const _
  exact hrounds _ (hcols hsoft)

end TensorEngine.Ops
