/- Channel marginals of a CDC limit coincide, by exact finite permutation symmetry. -/
import TensorEngine.Proofs.Blocks.CDCLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

def channelTest (S : Spec C D) {K : ℕ} (c : C) (b : Fin (S.size c))
    (f : (Fin K → ℝ) → ℝ) (u : Fin K → Fin D → ℝ) : ℝ :=
  f (S.history c u (Fin.castLE (S.size_le c) b))

lemma channelTest_pl {K : ℕ} (c : C) (b : Fin (S.size c)) {f : (Fin K → ℝ) → ℝ} (hf : PLx f) :
    PLx (blockFlat (channelTest S c b f)) := by
  obtain ⟨L, p, hf⟩ := hf
  have h := pl_comp_lin hf (fun v => S.history c (fun t a => v (finProdFinEquiv (t, a))) (Fin.castLE (S.size_le c) b))
    1 le_rfl (by funext t; simp [Spec.history])
    (fun v v' => by simpa using history_norm_sub c (Fin.castLE (S.size_le c) b) v v')
  exact ⟨_, _, h⟩

def channelPerm (S : Spec C D) (m : ℕ) (c : C) (p : Equiv.Perm (Fin (S.size c))) : S.CoordinatePerm m :=
  fun c' => if h : c' = c then h.symm ▸
    ((finProdFinEquiv.symm.trans ((Equiv.refl (Fin m)).prodCongr p)).trans finProdFinEquiv) else Equiv.refl _

lemma channelPerm_apply (m : ℕ) (c : C) (p : Equiv.Perm (Fin (S.size c))) (j : Fin m) (b : Fin (S.size c)) :
    channelPerm S m c p c (finProdFinEquiv (j, b)) = finProdFinEquiv (j, p b) := by
  simp [channelPerm]

lemma channelTest_permute {m K : ℕ} (c : C) (p : Equiv.Perm (Fin (S.size c)))
    (W : DIdx S.blocks m → ℝ) (j : Fin m) (b : Fin (S.size c)) (f : (Fin K → ℝ) → ℝ) :
    channelTest S c b f (bvars S.blocks m (permuteWeights (channelPerm S m c p) W) K j) =
      channelTest S c (p b) f (bvars S.blocks m W K j) := by
  have h := congrFun (classRows_permute (channelPerm S m c p) W K c) (finProdFinEquiv (j, b))
  rw [channelPerm_apply] at h
  simp only [classRows, flatHistory, Equiv.symm_apply_apply] at h
  exact congrArg f h

/-- Every active channel of a CDC has the same pseudo-Lipschitz marginal in the limiting block row. -/
theorem channelLimit_eq_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks) (K * (D * D)))
    (c : C) (a b : Fin (S.size c)) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    blockLimit S.blocks K (channelTest S c a f) = blockLimit S.blocks K (channelTest S c b f) := by
  let : ∀ m, IsProbabilityMeasure (denseLaw S.blocks m) := fun m => denseLaw_prob _ m
  let π := fun m => channelPerm S m c (Equiv.swap a b)
  have ha := block_master S.blocks hPL K hRS (channelTest S c a f) (channelTest_pl c a hf)
  have hb := block_master S.blocks hPL K hRS (channelTest S c b f) (channelTest_pl c b hf)
  have htr := CvP.transport (μ' := fun m => denseLaw S.blocks m) (f := fun m => permuteWeights (π m))
    (fun m => measurable_permuteWeights (π m)) (fun m => permuteWeights_law (π m)) ha
  have he : ∀ m (W : DIdx S.blocks m → ℝ),
      (∑ j, channelTest S c a f (bvars S.blocks m (permuteWeights (π m) W) K j)) / m =
        (∑ j, channelTest S c b f (bvars S.blocks m W K j)) / m := by
    intro m W
    simp only [π, channelTest_permute, Equiv.swap_apply_left]
  apply Programs.CvP.unique (μ := (fun m => denseLaw S.blocks m))
    (X := fun m W => (∑ j, channelTest S c b f (bvars S.blocks m W K j)) / m) _ hb
  exact CvP.congr he htr

lemma classTest_eq_sum {K : ℕ} (c : C) (f : (Fin K → ℝ) → ℝ) (u : Fin K → Fin D → ℝ) :
    classTest S c f u = (∑ a : Fin (S.size c), channelTest S c a f u) / S.size c := by
  unfold classTest
  rw [sum_fin_pad (S.size c) (S.size_le c)]
  rfl

/-- The averaged class limit is the marginal of any active channel, for arbitrary pseudo-Lipschitz tests. -/
theorem classLimit_of_channel_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks) (K * (D * D)))
    (c : C) (b : Fin (S.size c)) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    classLimit S K c f = blockLimit S.blocks K (channelTest S c b f) := by
  let : ∀ m, IsProbabilityMeasure (denseLaw S.blocks m) := fun m => denseLaw_prob _ m
  have hsize : (S.size c : ℝ) ≠ 0 := by exact_mod_cast (S.size_pos c).ne'
  have hchannel : ∀ a : Fin (S.size c), CvP (fun m => denseLaw S.blocks m)
      (fun m W => (∑ j, channelTest S c a f (bvars S.blocks m W K j)) / m)
      (blockLimit S.blocks K (channelTest S c b f)) := by
    intro a
    exact CvP.congr_lim (channelLimit_eq_stable hPL K hRS c a b f hf)
      (block_master S.blocks hPL K hRS (channelTest S c a f) (channelTest_pl c a hf))
  have hsum := (CvP.finset_sum univ (fun a _ => hchannel a)).div (CvP.const (S.size c : ℝ)) hsize
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ hsize] at hsum
  have he : ∀ m (W : DIdx S.blocks m → ℝ),
      (∑ a : Fin (S.size c), (∑ j, channelTest S c a f (bvars S.blocks m W K j)) / m) / S.size c =
        (∑ j, classTest S c f (bvars S.blocks m W K j)) / m := by
    intro m W
    simp only [classTest_eq_sum, ← Finset.sum_div]
    rw [Finset.sum_comm]
    ring
  exact Programs.CvP.unique (μ := (fun m => denseLaw S.blocks m))
    (X := fun m W => (∑ j, classTest S c f (bvars S.blocks m W K j)) / m)
    (block_master S.blocks hPL K hRS (classTest S c f) (classTest_pl c hf)) (CvP.congr he hsum)

theorem channelLimit_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks) (K : ℕ)
    (c : C) (a b : Fin (S.size c)) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    blockLimit S.blocks K (channelTest S c a f) = blockLimit S.blocks K (channelTest S c b f) := by
  apply channelLimit_eq_stable hPL K _ c a b f hf
  exact rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
    (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _

theorem classLimit_of_channel (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks) (K : ℕ)
    (c : C) (b : Fin (S.size c)) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    classLimit S K c f = blockLimit S.blocks K (channelTest S c b f) := by
  apply classLimit_of_channel_stable hPL K _ c b f hf
  exact rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
    (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _

#print axioms channelLimit_eq_stable
#print axioms classLimit_of_channel_stable
#print axioms channelLimit_eq
#print axioms classLimit_of_channel

end TensorEngine.Blocks.CDC
