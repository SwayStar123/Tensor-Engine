import TensorEngine.Proofs.DyckTower.Margin
import TensorEngine.Proofs.DyckTower.Stable
import TensorEngine.Proofs.DyckTower.Witness

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate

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

/-- Finite-profile form with optional K log E/E floors. Only the last cap must be below half a hit. -/
lemma capped {R t : ℝ} (hR : 0 ≤ R) (ht : 1 < t) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ N : ℕ in atTop, ∀ n : PosProfile C, (∀ i, N ≤ n.1 i) →
      W.block.bounded n R W.source → 2 < W.tree.monomial U n →
      ∀ K, rare K (W.widths n) (exp (-(W.tree.monomial U n-2)^2 / (2*(W.qStar n*t)))) →
      c ≤ (W.trial n).μ (W.failure n) := by
  obtain ⟨c,hc,B,_,h⟩ := W.block.stable hR ht
  have hp : (0 : ℝ≥0∞) < c*(1/2)^(W.rest.length + 1) := by
    have hhalf : (0:ℝ≥0∞) < 1/2 := ENNReal.div_pos one_ne_zero (by norm_num)
    exact ENNReal.mul_pos hc.ne' (pow_ne_zero _ hhalf.ne')
  refine ⟨_, hp, ?_⟩
  filter_upwards [h,eventually_ge_atTop 2] with N h hN
  intro n hn hb hM K hr
  obtain ⟨_,_,hz⟩ := h n hn W.source hb
  have hE : ∀ i ∈ W.widths n, 2 ≤ i := by
    intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    exact hN.trans (hn _)
  rw [← W.length n]
  refine fibre (a := W.block.draws n W.source) (b := pathDraw (W.terminal n) (W.widths n) true)
    (W.block.runMeas n W.source (Forest.goodMeas ..)) hz fun e he => ?_
  exact W.conditional n ht hE hM hr e he.2.1

/-- P479 Theorem 4: a uniform lower bound on failure at the sharp iterated-log margin. -/
theorem borel_tower_converse {R δ : ℝ} (hR : 0 ≤ R) (hδ : 0 < δ) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ N : ℕ in atTop, ∀ n : PosProfile C, (∀ i, N ≤ n.1 i) →
      W.block.bounded n R W.source →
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
    rw [← rootGain]
    exact mul_nonneg (sqrt_nonneg _) (W.block.gainPos n W.source).le
  rw [W.length] at hw
  obtain ⟨hm',hr⟩ := h₀ _ (hN.trans (W.lastBound hn)) _ (W.length n) rfl _ _
    hM (W.block.onePower n W.source) hw
  exact ⟨W.targets_eq n, h n hn hb hm' 0 hr⟩

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
