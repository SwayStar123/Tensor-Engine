import TensorEngine.Proofs.DyckTower.Converse
import TensorEngine.Proofs.DyckTower.Identify
import TensorEngine.Proofs.DyckTower.Matrix

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX (restrRow measurable_restrRow)

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M} (W : Witness U k r)
variable [Fintype C] [DecidableEq C] [Nonempty C] (n : PosProfile C) {i j : ℕ}

lemma linearCentre :
    W.program.realLimit (W.scales n) (U.skeleton.outputClass k) W.linearTest = W.tree.monomial U n := by
  have hk : k < W.stop := W.before (by simp [route,Refocusing.chain])
  have he (u : Row W.stop) :
      eg (W.program.mask (U.skeleton.outputClass k) u) k = eg u k := by
    have hc : W.program.outputClass k = U.skeleton.outputClass k := rfl
    simp [eg,hk,Program.mask,hc]
  simp only [Program.realLimit, linearTest, he]
  exact (W.marginal n hk (W.rootPop n).2 (f := fun x => x) measurable_id).trans (gaussFirst ..)

lemma nonzeroCentre :
    W.program.realLimit (W.scales n) W.out W.nonzeroTest = 1 := by
  obtain ⟨hl,hq⟩ := W.lastLive n
  have ht : W.last < W.stop := Nat.lt_succ_self _
  have he (u : Row W.stop) : eg (W.program.mask W.out u) W.last = eg u W.last := by
    have hc : W.program.outputClass W.last = W.out := rfl
    simp only [eg,dite_eq_left ht,Program.mask,hc,ite_true]
  let f (z : ℝ) : ℝ := if z = 0 then 0 else 1
  have hf : Measurable f := Measurable.ite (measurableSet_singleton _) measurable_const measurable_const
  simp only [Program.realLimit, nonzeroTest, he]
  refine (W.marginal n ht (W.freshMean n hl) hf).trans ?_
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hz : ∀ᵐ z ∂gaussianReal 0 1, z ≠ 0 := by simp [ae_iff]
  have h : (fun z => f (0 + √(W.Q n W.last)*z)) =ᵐ[gaussianReal 0 1] fun _ => 1 := by
    filter_upwards [hz] with z hz
    simp only [zero_add,f,ite_eq_right (mul_ne_zero (sqrt_pos.mpr hq).ne' hz)]
  rw [integral_congr_ae h]
  simp

/-- The recursive window criterion with arbitrary floors, on the matrix draw. -/
theorem window_failure {R t : ℝ} (hR : 0 ≤ R) (ht : 1 < t) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∃ N : ℕ, ∀ n : PosProfile C, N ≤ minDim n.1 →
      W.block.bounded n R W.source → 2 < W.tree.monomial U n →
      ∀ K, rare K (W.widths n) (exp (-(W.tree.monomial U n-2)^2 / (2*(W.qStar n*t)))) →
      c ≤ matsLaw M (Width n) (W.bad n) := by
  obtain ⟨c,hc,h⟩ := W.capped hR ht
  obtain ⟨N,hN⟩ := (h.and (eventually_ge_atTop 2)).exists
  refine ⟨c,hc,N,fun n hn hb hm K hr => ?_⟩
  rw [W.exact_failure n (hN.2.trans (hn.trans (minDim_le _ _)))]
  exact hN.1 n (fun i => hn.trans (minDim_le _ i)) hb hm K hr

/-- P479 Theorem 4, margin form, with both Convention II centres and the actual matrix failure event. -/
theorem vardim_borel_tower {R δ : ℝ} (hR : 0 ≤ R) (hδ : 0 < δ) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∃ N : ℕ, ∀ n : PosProfile C, N ≤ minDim n.1 →
      W.block.bounded n R W.source →
      2 * W.qStar n * (1+δ) * log^[(W.widths n).length] ((W.widths n).getLastD 0 : ℝ) ≤
        (W.tree.monomial U n)^2 →
      W.program.pivot (W.scales n) k = W.qStar n ∧
      W.program.realLimit (W.scales n) (U.skeleton.outputClass k) W.linearTest = W.tree.monomial U n ∧
      W.program.realLimit (W.scales n) W.out W.nonzeroTest = 1 ∧
      c ≤ matsLaw M (Width n) (W.bad n) := by
  obtain ⟨c,hc,h⟩ := W.borel_tower_converse hR hδ
  obtain ⟨N,hN⟩ := (h.and (eventually_ge_atTop 2)).exists
  refine ⟨c,hc,N,fun n hn hb hw => ⟨(W.rootPop n).1,W.linearCentre n,W.nonzeroCentre n,?_⟩⟩
  rw [W.exact_failure n (hN.2.trans (hn.trans (minDim_le _ _)))]
  exact (hN.1 n (fun i => hn.trans (minDim_le _ i)) hb hw).2

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
