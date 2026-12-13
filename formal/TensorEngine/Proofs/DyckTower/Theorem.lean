import TensorEngine.Proofs.DyckTower.Converse
import TensorEngine.Proofs.DyckTower.Identify
import TensorEngine.Proofs.DyckTower.Matrix
import TensorEngine.Proofs.DyckTower.Slice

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

/-- Recursive window criterion using the e²p count caps on the matrix draw. -/
theorem window_failure {R t : ℝ} (hR : 0 ≤ R) (ht : 1 < t) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∃ N : ℕ, ∀ n : PosProfile C, N ≤ minDim n.1 →
      bounded n R W.tree.derive → 2 < W.tree.monomial U n →
      rare (W.widths n) (exp (-(W.tree.monomial U n-2)^2 / (2*(W.qStar n*t)))) →
      c ≤ matsLaw M (Width n) (W.bad n) := by
  obtain ⟨c,hc,h⟩ := W.capped hR ht
  obtain ⟨N,hN⟩ := (h.and (eventually_ge_atTop 2)).exists
  refine ⟨c,hc,N,fun n hn hb hm hr => ?_⟩
  rw [W.exact_failure n (hN.2.trans (hn.trans (minDim_le _ _)))]
  exact hN.1 n (fun i => hn.trans (minDim_le _ i)) hb hm hr

/-- P479 Theorem 4 (ρ = 1): margin failure with probability ≥ c > 0 on the actual matrix draw. -/
theorem vardim_borel_tower {R δ : ℝ} (hR : 0 ≤ R) (hδ : 0 < δ) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∃ N : ℕ, ∀ n : PosProfile C, N ≤ minDim n.1 →
      bounded n R W.tree.derive →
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

/-- On widths (m, m²), the one-window margin 4 log m ≤ m holds eventually. -/
theorem slice_failure :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ j : ℕ in atTop,
      c ≤ matsLaw 2 (Width (wideClass (1 : Fin 2) j)) (sliceWitness.bad (wideClass 1 j)) := by
  obtain ⟨c,hc,N,h⟩ := sliceWitness.vardim_borel_tower (R := 0) le_rfl (δ := 1) one_pos
  refine ⟨c,hc,?_⟩
  filter_upwards [eventually_ge_atTop N, eventually_ge_atTop 64] with j hj hj'
  let n := wideClass (1 : Fin 2) j
  have hn : N ≤ minDim n.1 := by
    apply Finset.le_inf'
    intro i _
    change N ≤ if i = (1:Fin 2) then (j+1)^2 else j+1
    split
    · exact (hj.trans (Nat.le_succ j)).trans (Nat.le_self_pow (by decide) _)
    omega
  have hb : bounded n 0 sliceWitness.tree.derive := trivial
  apply (h n hn hb ?_).2.2.2
  rw [Refocusing.monomial_eq]
  change 2 * 1 * (1+1) * log ((j+1:ℕ):ℝ) ≤ (√((((j+1)^2:ℕ):ℝ)/(j+1:ℕ))*1)^2
  push_cast
  rw [mul_one, mul_one, sq_sqrt (by positivity), sq, mul_div_cancel_right₀ _ (by positivity)]
  have he : 8 ≤ √((j:ℝ)+1) := le_sqrt_of_sq_le (by linarith [show (64:ℝ) ≤ j by exact_mod_cast hj'])
  have hl := log_le_sub_one_of_pos (sqrt_pos.mpr (by positivity : 0 < (j:ℝ)+1))
  rw [log_sqrt (by positivity)] at hl
  nlinarith [sq_sqrt (by positivity : 0 ≤ (j:ℝ)+1)]

end TensorEngine.BorelFeedback.VarDim.Tower
