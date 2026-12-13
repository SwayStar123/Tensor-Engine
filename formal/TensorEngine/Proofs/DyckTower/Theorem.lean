import TensorEngine.Proofs.DyckTower.Path
import TensorEngine.Proofs.DyckTower.Stable
import TensorEngine.Proofs.DyckTower.Witness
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

variable {C : Type} {M k r : ℕ} {U : Usage C M}

namespace Witness

variable (W : Witness U k r)

lemma length (n : PosProfile C) : (W.widths n).length = W.rest.length + 1 := by
  simp [widths]

lemma lastBound {n : PosProfile C} {N : ℕ} (hn : ∀ i, N ≤ n.1 i) : N ≤ (W.widths n).getLastD 0 := by
  have h : (W.widths n).getLastD 0 ∈ W.widths n := by
    rw [W.widths_eq, List.getLastD_cons]
    exact List.getLastD_mem_cons
  obtain ⟨i,_,hi⟩ := List.mem_map.mp h
  exact hi ▸ hn _

/-- The prefix criterion only needs a last expected-hit bound of at most 1/2. -/
lemma capped {R t : ℝ} (hR : 0 ≤ R) (ht : 1 < t) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ N : ℕ in atTop, ∀ n : PosProfile C, (∀ i, N ≤ n.1 i) →
      bounded n R W.tree.derive → 2 < W.tree.monomial U n →
      rare (W.widths n) (exp (-(W.tree.monomial U n-2)^2 / (2*(W.qStar n*t)))) →
      c ≤ (W.trial n).μ (W.failure n) := by
  obtain ⟨c,hc,B,_,h⟩ := Forest.stable W.tree.derive hR ht
  have hp : (0 : ℝ≥0∞) < c*(1/2)^(W.rest.length + 1) := by
    have hhalf : (0:ℝ≥0∞) < 1/2 := ENNReal.div_pos one_ne_zero (by norm_num)
    exact ENNReal.mul_pos hc.ne' (pow_ne_zero _ hhalf.ne')
  refine ⟨_, hp, ?_⟩
  filter_upwards [h,eventually_ge_atTop 2] with N h hN
  intro n hn hb hM hr
  obtain ⟨_,_,hz⟩ := h n hn W.source rfl hb
  have hE : ∀ i ∈ W.widths n, 2 ≤ i := by
    intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    exact hN.trans (hn _)
  rw [← W.length n]
  refine fibre (a := W.block.draws n W.source) (b := pathDraw (W.terminal n) (W.widths n) true)
    (W.block.runMeas n W.source (Forest.goodMeas ..)) hz fun e he => ?_
  exact W.conditional n ht hE hM hr e he.2.1

/-- P479 Theorem 4 (ρ = 1): failure with probability ≥ c > 0 at the iterated-log margin. -/
theorem borel_tower_converse {R δ : ℝ} (hR : 0 ≤ R) (hδ : 0 < δ) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ N : ℕ in atTop, ∀ n : PosProfile C, (∀ i, N ≤ n.1 i) →
      bounded n R W.tree.derive →
      2 * W.qStar n * (1+δ) * log^[(W.widths n).length] ((W.widths n).getLastD 0 : ℝ) ≤
        (W.tree.monomial U n)^2 →
      W.targets n = (W.tree.monomial U n, 1) ∧ c ≤ (W.trial n).μ (W.failure n) := by
  obtain ⟨t,ht,hm⟩ := logMargin hδ W.rest.length
  obtain ⟨c,hc,h⟩ := W.capped hR ht
  obtain ⟨N₀,h₀⟩ := eventually_atTop.1 hm
  refine ⟨c,hc,?_⟩
  filter_upwards [h,eventually_ge_atTop N₀] with N h hN
  intro n hn hb hw
  have hM : 0 ≤ W.tree.monomial U n := by
    rw [Refocusing.monomial_eq]
    exact mul_nonneg (sqrt_nonneg _) (weightPos n W.tree.derive).le
  rw [W.length] at hw
  obtain ⟨hm',hr⟩ := h₀ _ (hN.trans (W.lastBound hn)) _ (W.length n) rfl _ _
    hM (onePower n W.tree.derive) hw
  exact ⟨W.targets_eq n, h n hn hb hm' hr⟩

end Witness

namespace Witness

variable (W : Witness U k r)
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

private lemma log_le_floor (m : ℕ) (hm : 0 < m) : 4 * log (m : ℝ) ≤ 3 * ((Nat.log 2 m : ℝ) + 1) := by
  have h : (m : ℝ) < 2 ^ (Nat.log 2 m + 1) := by exact_mod_cast Nat.lt_pow_succ_log_self (by norm_num) m
  have hl := log_lt_log (by exact_mod_cast hm) h
  rw [log_pow] at hl
  push_cast at hl
  nlinarith [log_two_lt_d9, (by positivity : (0:ℝ) ≤ (Nat.log 2 m : ℝ) + 1)]

/-- On widths (m, m·3(⌊log₂ m⌋+1)), M² ≍ log ν clears the one-window margin, so the tests miss. -/
theorem slice_failure :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ j : ℕ in atTop,
      sliceWitness.program.pivot (sliceWitness.scales (sliceProfile j)) 1 = sliceWitness.qStar (sliceProfile j) ∧
      sliceWitness.tree.monomial slice (sliceProfile j) ^ 2 = 3 * ((Nat.log 2 (j+1) : ℝ) + 1) ∧
      sliceWitness.program.realLimit (sliceWitness.scales (sliceProfile j))
        (slice.skeleton.outputClass 1) sliceWitness.linearTest = sliceWitness.tree.monomial slice (sliceProfile j) ∧
      sliceWitness.program.realLimit (sliceWitness.scales (sliceProfile j)) sliceWitness.out
        sliceWitness.nonzeroTest = 1 ∧
      c ≤ matsLaw 2 (Width (sliceProfile j)) (sliceWitness.bad (sliceProfile j)) := by
  obtain ⟨c,hc,N,h⟩ := sliceWitness.vardim_borel_tower (R := 0) le_rfl (δ := 1) one_pos
  refine ⟨c,hc,?_⟩
  filter_upwards [eventually_ge_atTop N] with j hj
  let n := sliceProfile j
  have hn : N ≤ minDim n.1 := by
    apply Finset.le_inf'
    intro i _
    change N ≤ if i = (1:Fin 2) then (j+1) * (3 * (Nat.log 2 (j+1) + 1)) else j+1
    split
    · exact (hj.trans (Nat.le_succ j)).trans (Nat.le_mul_of_pos_right _ (by positivity))
    omega
  have hb : bounded n 0 sliceWitness.tree.derive := trivial
  have hM : sliceWitness.tree.monomial slice n ^ 2 = 3 * ((Nat.log 2 (j+1) : ℝ) + 1) := by
    rw [Refocusing.monomial_eq]
    change (√((((j+1) * (3 * (Nat.log 2 (j+1) + 1)) : ℕ) : ℝ) / ((j+1 : ℕ) : ℝ)) * 1)^2 = _
    push_cast
    rw [mul_one, sq_sqrt (by positivity), mul_div_cancel_left₀ _ (by positivity)]
  have hm := h n hn hb (by
    rw [hM]
    change 2 * 1 * (1+1) * log ((j+1:ℕ):ℝ) ≤ _
    have := log_le_floor (j+1) (Nat.succ_pos j)
    linarith)
  exact ⟨hm.1,hM,hm.2.1,hm.2.2.1,hm.2.2.2⟩

end TensorEngine.BorelFeedback.VarDim.Tower
