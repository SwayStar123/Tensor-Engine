/- Bounded pseudo-Lipschitz product tests of an executed CDC program
   factorize across the active channels of its Gaussian block limit. -/
import TensorEngine.Proofs.Blocks.CDCLimit
import TensorEngine.Proofs.Blocks.Exchangeable
import TensorEngine.Proofs.Blocks.TopK

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

/-- A product of tests of the scalar histories of the active channels of one CDC. -/
def classProductTest (S : Spec C D) {K : ℕ} (c : C)
    (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (u : Fin K → Fin D → ℝ) : ℝ :=
  ∏ a, f a (S.history c u (Fin.castLE (S.size_le c) a))

lemma classProductTest_pl {K : ℕ} (c : C)
    {f : Fin (S.size c) → (Fin K → ℝ) → ℝ} (hf : ∀ a, PLx (f a)) :
    PLx (blockFlat (classProductTest S c f)) := by
  change PLx (fun v : Fin (K * D) → ℝ => ∏ a, f a
    (S.history c (fun t b => v (finProdFinEquiv (t, b))) (Fin.castLE (S.size_le c) a)))
  apply PLx.prod
  intro a _
  obtain ⟨L, p, ha⟩ := hf a
  have h := pl_comp_lin ha
    (fun v : Fin (K * D) → ℝ => S.history c (fun t b => v (finProdFinEquiv (t, b)))
      (Fin.castLE (S.size_le c) a)) 1 le_rfl
    (by funext t; simp [Spec.history])
    (fun v v' => by simpa using history_norm_sub (S := S) c (Fin.castLE (S.size_le c) a) v v')
  exact ⟨_, _, h⟩

lemma class_product_average_eq {m K : ℕ} (c : C)
    (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (W : DIdx S.blocks m → ℝ) :
    blockProductAverage f (classRows S m K c W) =
      (∑ j, classProductTest S c f (bvars S.blocks m W K j)) / m := by
  simp only [blockProductAverage, classRows, flatHistory, Equiv.symm_apply_apply, classProductTest]

lemma classProduct_master_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C) (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (hf : ∀ a, PLx (f a)) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K c))
      (fun _ x => blockProductAverage f x) (blockLimit S.blocks K (classProductTest S c f)) := by
  intro ε hε
  have hm := block_master S.blocks hPL K hRS (classProductTest S c f) (classProductTest_pl c hf) ε hε
  refine hm.congr fun m => ?_
  symm
  have hfm : ∀ a, Measurable (f a) := by
    intro a
    obtain ⟨L, p, h⟩ := hf a
    exact h.continuous.measurable
  have havg : Measurable (fun x : Fin (m * S.size c) → (Fin K → ℝ) => blockProductAverage f x) :=
    (Finset.measurable_sum _ fun j _ => Finset.measurable_prod _ fun a _ =>
      (hfm a).comp (measurable_pi_apply _)).div_const _
  have hs : MeasurableSet {x : Fin (m * S.size c) → (Fin K → ℝ) |
      ε ≤ |blockProductAverage f x - blockLimit S.blocks K (classProductTest S c f)|} :=
    measurableSet_le measurable_const ((havg.sub_const _).abs)
  rw [Measure.map_apply (measurable_classRows hPL m K c) hs]
  congr 1
  ext W
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, class_product_average_eq]

lemma classProduct_master (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (hf : ∀ a, PLx (f a)) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K c))
      (fun _ x => blockProductAverage f x) (blockLimit S.blocks K (classProductTest S c f)) :=
  classProduct_master_stable hPL K
    (rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _) c f hf

/-- The actual embedded Gaussian block limit factorizes across the active channels of every CDC.
    This is derived from the executed program's coordinate permutation symmetry and master theorem. -/
theorem classLimit_factorization_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C) (f : Fin (S.size c) → (Fin K → ℝ) → ℝ)
    (hf : ∀ a, PLx (f a)) (hb : ∀ a x, |f a x| ≤ 1) :
    blockLimit S.blocks K (classProductTest S c f) = ∏ a, classLimit S K c (f a) := by
  have : ∀ m, IsProbabilityMeasure (denseLaw S.blocks m) := fun m => denseLaw_prob _ m
  have hfm : ∀ a, Measurable (f a) := by
    intro a
    obtain ⟨L, p, h⟩ := hf a
    exact h.continuous.measurable
  exact exchangeable_block_factorization (S.size_pos c)
    (fun m => (denseLaw S.blocks m).map (classRows S m K c))
    (fun m p => classRows_exchangeable hPL m K c p) f hfm hb
    (fun a => classLimit S K c (f a))
    (fun a => classRows_master_stable hPL K hRS c (f a) (hf a))
    (classProduct_master_stable hPL K hRS c f hf)

/-- Moment-free CDC programs need no rank hypothesis. -/
theorem classLimit_factorization (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (f : Fin (S.size c) → (Fin K → ℝ) → ℝ)
    (hf : ∀ a, PLx (f a)) (hb : ∀ a x, |f a x| ≤ 1) :
    blockLimit S.blocks K (classProductTest S c f) = ∏ a, classLimit S K c (f a) :=
  classLimit_factorization_stable hPL K
    (rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _) c f hf hb

#print axioms classLimit_factorization_stable
#print axioms classProduct_master
#print axioms classLimit_factorization

end TensorEngine.Blocks.CDC
