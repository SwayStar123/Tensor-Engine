/- Class-coordinate averages of executed CDC programs and their embedded Gaussian limits. -/
import TensorEngine.Proofs.Blocks.CDC
import TensorEngine.Proofs.Blocks.PLx

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

/-- The test of one class, averaged over its active channels. -/
def classTest (S : Spec C D) {K : ℕ} (c : C) (f : (Fin K → ℝ) → ℝ) (u : Fin K → Fin D → ℝ) : ℝ :=
  (∑ b : Fin D, if b.val < S.size c then f (S.history c u b) else 0) / S.size c

def classLimit (S : Spec C D) (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) : ℝ :=
  blockLimit S.blocks K (classTest S c f)

lemma history_norm_sub {K : ℕ} (c : C) (b : Fin D) (v v' : Fin (K * D) → ℝ) :
    ‖S.history c (fun t a => v (finProdFinEquiv (t, a))) b -
        S.history c (fun t a => v' (finProdFinEquiv (t, a))) b‖ ≤ ‖v - v'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun t => ?_
  simp only [Spec.history, Pi.sub_apply]
  split_ifs
  · exact norm_le_pi_norm (v - v') _
  · simp

lemma classTest_pl {K : ℕ} (c : C) {f : (Fin K → ℝ) → ℝ} (hf : PLx f) : PLx (blockFlat (classTest S c f)) := by
  obtain ⟨L, p, hf⟩ := hf
  have hcoord : ∀ b : Fin D, PLx (fun v : Fin (K * D) → ℝ =>
      f (S.history c (fun t a => v (finProdFinEquiv (t, a))) b)) := by
    intro b
    have h := pl_comp_lin hf (fun v => S.history c (fun t a => v (finProdFinEquiv (t, a))) b)
      1 le_rfl (by funext t; simp [Spec.history]) (fun v v' => by simpa using history_norm_sub c b v v')
    exact ⟨_, _, h⟩
  have hsum : PLx (fun v : Fin (K * D) → ℝ => ∑ b : Fin D,
      if b.val < S.size c then f (S.history c (fun t a => v (finProdFinEquiv (t, a))) b) else 0) := by
    apply PLx.sum
    intro b _
    split_ifs
    · exact hcoord b
    · exact PLx.const 0
  change PLx (fun v : Fin (K * D) → ℝ =>
    (∑ b : Fin D, if b.val < S.size c then f (S.history c (fun t a => v (finProdFinEquiv (t, a))) b) else 0) / S.size c)
  simpa only [div_eq_mul_inv] using hsum.mul_const ((S.size c : ℝ)⁻¹)

lemma class_average_eq {m K : ℕ} (G : Fin m → Fin K → Fin D → ℝ) (c : C) (f : (Fin K → ℝ) → ℝ) :
    (∑ q : Fin (m * S.size c), f (flatHistory (S := S) G c q)) / (m * S.size c : ℕ) =
      (∑ j, classTest S c f (G j)) / m := by
  simp only [classTest, ← Finset.sum_div, Nat.cast_mul, div_div]
  rw [mul_comm (S.size c : ℝ) m]
  congr 1
  rw [sum_flat]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [sum_fin_pad (S.size c) (S.size_le c)]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp [flatHistory]

/-- The class empirical distribution converges, in probability, for every pseudo-Lipschitz test.
    The limit is the class marginal of the existing embedded row map, not yet TP3's ZVarDim recursion. -/
theorem classRows_master_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks) (K * (D * D)))
    (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K c))
      (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ)) (classLimit S K c f) := by
  intro ε hε
  have hm := block_master S.blocks hPL K hRS (classTest S c f) (classTest_pl c hf) ε hε
  refine hm.congr fun m => ?_
  symm
  have hfm : Measurable f := by obtain ⟨L, p, h⟩ := hf; exact h.continuous.measurable
  have havg : Measurable (fun x : Fin (m * S.size c) → (Fin K → ℝ) =>
      (∑ q, f (x q)) / (m * S.size c : ℕ)) :=
    (Finset.measurable_sum _ fun q _ => hfm.comp (measurable_pi_apply q)).div_const _
  dsimp only
  have hs : MeasurableSet {x : Fin (m * S.size c) → (Fin K → ℝ) |
      ε ≤ |(∑ q, f (x q)) / (m * S.size c : ℕ) - classLimit S K c f|} :=
    measurableSet_le measurable_const ((havg.sub_const (classLimit S K c f)).abs)
  rw [Measure.map_apply (measurable_classRows hPL m K c) hs]
  congr 1
  ext W
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, classRows, class_average_eq, classLimit]

/-- Moment-free CDC programs need no rank hypothesis. -/
theorem classRows_master (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K c))
      (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ)) (classLimit S K c f) := by
  apply classRows_master_stable hPL K _ c f hf
  exact rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
    (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _

#print axioms classRows_master_stable
#print axioms classRows_master

end TensorEngine.Blocks.CDC
