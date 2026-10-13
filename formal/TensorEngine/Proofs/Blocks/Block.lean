/- Block programs: the exact resampling law at every width and the master theorem (NETSOR⊤+ with dimension
   classes and fixed-size coordinate blocks), by the exact embedding into the square program. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Law
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- The embedded program's row map at the limit parameters, assembled to the block rows: the limit of the block
    row of the executed program. -/
def blockZ (K : ℕ) (ξ : Fin (K * (D * D)) → ℝ) : Fin K → Fin D → ℝ :=
  fun t => asmRow D (zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D))
    (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D))) ξ) t

/-- The limit expectation E f(Z) of a block test function f. -/
def blockLimit (K : ℕ) (f : (Fin K → Fin D → ℝ) → ℝ) : ℝ :=
  ∫ ξ, f (blockZ S K ξ) ∂(stdPi (K * (D * D)))

lemma jointMeas_of_jointPL {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (h : JointPL f) : JointMeas f :=
  fun a => measurable_of_jointPL h a

/-- **Exact resampling for block programs, every width m.** Only measurability of the block nonlinearities. -/
theorem block_resample_law (h : BlockMeas S) (m K : ℕ) :
    (denseLaw S m).map (fun Wd => bvars S m Wd K)
      = (Limits.weightLaw m (K * (D * D))).map (fun E =>
          asmArr (resGen (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) (K * (D * D)) E) K) := by
  have hX := meas_emb S h
  rw [← restrictW_law S m, Measure.map_map (measurable_bvars S hX m K)
    (measurable_pi_iff.2 fun x => measurable_pi_apply _)]
  have e : (fun Wd : DIdx S m → ℝ => bvars S m Wd K) ∘ restrictW S
      = (fun G => asmArr (D := D) G K) ∘ (emb S m · K) := by
    funext Ws
    exact (emb_eq_dense S m Ws K).symm
  rw [e, ← Measure.map_map (measurable_asmArr K) (measurable_gvarsTM (eMat S) (eTr S) (eσ S) hX (n := m) (K * (D * D)))]
  have h2 := resampleGen_law (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) (n := m) hX (K * (D * D))
  have h3 : (matsLaw S.Mp m).map (emb S m · K) = (matsLaw S.Mp m).map
      (gvarsT (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) m (K * (D * D))) := rfl
  rw [h3, h2, Measure.map_map (measurable_asmArr K) (measurable_resGen (eMat S) (eTr S) _ hX (K * (D * D)))]
  rfl


lemma measurable_blockTest {K : ℕ} {f : (Fin K → Fin D → ℝ) → ℝ}
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) : Measurable f := by
  obtain ⟨L, p, h⟩ := hf
  have hflat : Measurable (fun x : Fin K → Fin D → ℝ => fun q : Fin (K * D) =>
      x (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2) :=
    measurable_pi_iff.2 fun q => (measurable_pi_apply _).comp (measurable_pi_apply _)
  have e : f = blockFlat f ∘ (fun x : Fin K → Fin D → ℝ => fun q : Fin (K * D) =>
      x (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2) := by
    funext x
    simp only [blockFlat, Function.comp, Equiv.symm_apply_apply]
  rw [e]
  exact h.continuous.measurable.comp hflat

/-- A deviation event of a functional of the dense weights has the same probability as that of the same
    functional computed from the embedded family (the dense law is the marginal). -/
lemma dense_event {m : ℕ} (g : (DIdx S m → ℝ) → ℝ) (A : (Idx S.Mp m → ℝ) → ℝ)
    (hg : ∀ Ws, g (restrictW S Ws) = A Ws) (hgm : Measurable g) (c ε : ℝ) :
    denseLaw S m {Wd | ε ≤ |g Wd - c|} = matsLaw S.Mp m {Ws | ε ≤ |A Ws - c|} := by
  have hres : Measurable (restrictW S (m := m)) := measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hS : MeasurableSet {Wd : DIdx S m → ℝ | ε ≤ |g Wd - c|} :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (hgm.sub measurable_const))
  rw [← restrictW_law S m, Measure.map_apply hres hS]
  congr 1
  ext Ws
  simp only [Set.mem_preimage, Set.mem_setOf_eq, hg]

/-- **The master theorem for block programs (NETSOR⊤+ with dimension classes and fixed-size blocks).** -/
theorem block_master (hPL : BlockPL S) (K : ℕ)
    (hRS : RankStableG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)))
    (f : (Fin K → Fin D → ℝ) → ℝ) (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw S m
        {Wd | ε ≤ |(∑ j, f (bvars S m Wd K j)) / m - blockLimit S K f|}) atTop (𝓝 0) := by
  have hφ := jointPL_eφ S hPL
  have hψ := jointPL_eψ S hPL
  have hX : Meas (xM (eσ S) (eφ S) (eψ S)) := meas_xM (eσ S) hφ hψ
  have hOK := pivotsOK_of_rankStable (eMat S) (eTr S) (eσ S) hRS (K * (D * D))
  obtain ⟨L, p, hf'⟩ := pl_test S.hD hf
  have hmain := netsorGenM_master_deg (eMat S) (eTr S) (eσ S) hφ hψ (le_refl (K * (D * D))) hOK
    (fun u => f (fun t => asmRow D u t)) L p hf' ε hε
  have hfm := measurable_blockTest hf
  have hbm := measurable_bvars S hX
  refine hmain.congr fun m => ?_
  symm
  refine dense_event S _ _ (fun Ws => ?_) ?_ _ _
  · have : ∀ j, bvars S m (restrictW S Ws) K j = fun t : Fin K => asmRow D (emb S m Ws K j) t := fun j =>
      (congrFun (emb_eq_dense S m Ws K) j).symm
    simp only [this]
  · refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    exact hfm.comp ((measurable_pi_apply j).comp (hbm m K))


/-- The limit of the block moment b: the embedded limit moment at stage b D². -/
def blockMomLimit (K b : ℕ) : ℝ :=
  ∫ ξ, eψ S (b * (D * D))
      (fun c : Fin (b * (D * D)) => pg (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (b * (D * D))) 4 c c)
      (zG (eMat S) (eTr S) (eσ S) (eφ S) (b * (D * D))
        (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (b * (D * D))) ξ) ∂(stdPi (b * (D * D)))

/-- The block moments (block averages of Ψ_b) converge to the limit moments. -/
theorem block_moments (hPL : BlockPL S) (K : ℕ)
    (hRS : RankStableG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)))
    {b : ℕ} (hb : b ≤ K) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw S m
        {Wd | ε ≤ |bmom S m (bvars S m Wd K) b - blockMomLimit S K b|}) atTop (𝓝 0) := by
  have hφ := jointPL_eφ S hPL
  have hψ := jointPL_eψ S hPL
  have hX : Meas (xM (eσ S) (eφ S) (eψ S)) := meas_xM (eσ S) hφ hψ
  have hOK := pivotsOK_of_rankStable (eMat S) (eTr S) (eσ S) hRS (K * (D * D))
  have hmain := netsorGenM_moments_deg (eMat S) (eTr S) (eσ S) hφ hψ (K * (D * D)) hOK
    (b := b * (D * D)) (Nat.mul_le_mul_right _ hb) ε hε
  refine hmain.congr fun m => ?_
  symm
  have hbm := measurable_bvars S hX
  have hmom : ∀ Ws : Idx S.Mp m → ℝ, momF (eψ S) (emb S m Ws K) (b * (D * D))
      = bmom S m (bvars S m (restrictW S Ws) K) b := by
    intro Ws
    rw [momF_asm S m b K hb (emb S m Ws K), emb_eq_dense]
  refine dense_event S (fun Wd => bmom S m (bvars S m Wd K) b)
    (fun Ws => momF (eψ S) (emb S m Ws K) (b * (D * D))) (fun Ws => (hmom Ws).symm) ?_ _ _
  have e : (fun Wd : DIdx S m → ℝ => bmom S m (bvars S m Wd K) b)
      = (fun Ws => momF (eψ S) (emb S m Ws K) (b * (D * D))) ∘ extW S := by
    funext Wd
    simp only [Function.comp]
    rw [hmom, restrictW_extW]
  rw [e]
  exact (measurable_momF' (jointMeas_of_jointPL hψ) (b * (D * D))).comp
    ((measurable_gvarsTM (eMat S) (eTr S) (eσ S) hX (n := m) (K * (D * D))).comp (measurable_extW S))

/-- The block program does not read the moments in its inputs (the moments may still be computed). -/
def BlockMomentFree : Prop := ∀ k (m m' : Fin k → ℝ) (u : Fin k → Fin D → ℝ) (b : Fin D), S.Φ k m u b = S.Φ k m' u b

lemma momentFree_eφ (h : BlockMomentFree S) : MomentFree (eφ S) := by
  intro a m m' u
  unfold eφ
  split_ifs
  · exact h _ _ _ _ _
  · rfl

/-- **The master theorem for block programs without any nondegeneracy or rank hypothesis** when the inputs do not
    read the moments (general NETSOR⊤ with blocks: forward and backward passes at init, any number of uses). -/
theorem block_master_free (hPL : BlockPL S) (hMF : BlockMomentFree S) (K : ℕ)
    (f : (Fin K → Fin D → ℝ) → ℝ) (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw S m
        {Wd | ε ≤ |(∑ j, f (bvars S m Wd K j)) / m - blockLimit S K f|}) atTop (𝓝 0) :=
  block_master S hPL K (rankStableG_of_momentFree (eMat S) (eTr S) (eσ S) (jointPL_eφ S hPL) (jointPL_eψ S hPL)
    (momentFree_eφ S hMF) (K * (D * D))) f hf ε hε

end TensorEngine.Blocks
