/- Block programs with bad events in a rate ideal (`block_master_rate`): every block event has, at every width, the
   probability of the matching event of the embedded square program (`Blocks.dense_event`), so
   `netsorGenM_master_I` / `netsorGenM_moments_I` transfer, and `ae_tendsto_of_summable` gives the a.s. parts. -/
import TensorEngine.Proofs.Blocks.Block
import TensorEngine.Proofs.ProgramsAS.Master
import TensorEngine.Proofs.ProgramsAS.Rank

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.ProgramsAS

variable {D : ℕ} (S : Blocks.Spec D) {I : (ℕ → ENNReal) → Prop}

/-- Block programs that do not read the moments, or are rank stable with rate I, are rank stable with rate I. -/
lemma rankStableI_block (hI : RateIdeal I) (hPL : Blocks.BlockPL S) (K : ℕ)
    (h : Blocks.BlockMomentFree S ∨
      RankStableI I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))) :
    RankStableI I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) :=
  h.elim (fun hMF => rankStableI_of_degMomentFree _ _ _ hI (Blocks.jointPL_eφ S hPL) (Blocks.jointPL_eψ S hPL)
    (Programs.GenX.degMomentFree_of_momentFree _ _ _ _ _ (Blocks.momentFree_eφ S hMF) _)) id

/-- The block test averages and block moments have bad events in I (the first and second conjunct of
    `block_master_rate_identity` part (1)). -/
theorem block_events_I (hI : RateIdeal I) (hPL : Blocks.BlockPL S) (K : ℕ)
    (hRS : RankStableI I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))) :
    (∀ (f : (Fin K → Fin D → ℝ) → ℝ), (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
      ∀ (ε : ℝ), 0 < ε →
        I (fun m => Blocks.denseLaw S m {Wd | ε ≤ |(∑ j, f (Blocks.bvars S m Wd K j)) / m - Blocks.blockLimit S K f|})) ∧
    (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
      I (fun m => Blocks.denseLaw S m
        {Wd | ε ≤ |Blocks.bmom S m (Blocks.bvars S m Wd K) b - Blocks.blockMomLimit S K b|})) := by
  have hφ := Blocks.jointPL_eφ S hPL
  have hψ := Blocks.jointPL_eψ S hPL
  have hX : Programs.GenX.Meas (Programs.GenX.xM (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S)) :=
    Programs.GenX.meas_xM (Blocks.eσ S) hφ hψ
  have hOK := pivotsOKI_of_rankStableI (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) hRS (K * (D * D))
  have hbm := Blocks.measurable_bvars S hX
  refine ⟨fun f hf ε hε => ?_, fun b hb ε hε => ?_⟩
  · obtain ⟨L, p, hf'⟩ := Blocks.pl_test S.hD hf
    have hmain := netsorGenM_master_I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) hI hφ hψ (le_refl _) hOK
      (fun u => f (fun t => Blocks.asmRow D u t)) L p hf' ε hε
    have hfm := Blocks.measurable_blockTest hf
    convert hmain using 1
    funext m
    refine Blocks.dense_event S _ _ (fun Ws => ?_) ?_ _ _
    · have : ∀ j, Blocks.bvars S m (Blocks.restrictW S Ws) K j
          = fun t : Fin K => Blocks.asmRow D (Blocks.emb S m Ws K j) t := fun j =>
        (congrFun (Blocks.emb_eq_dense S m Ws K) j).symm
      simp only [this]
    · refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
      exact hfm.comp ((measurable_pi_apply j).comp (hbm m K))
  · have hmain := netsorGenM_moments_I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) hI hφ hψ (K * (D * D)) hOK
      (b := b * (D * D)) (Nat.mul_le_mul_right _ hb) ε hε
    convert hmain using 1
    funext m
    have hmom : ∀ Ws : Programs.Idx (Blocks.Spec.Mp S) m → ℝ,
        Programs.GenX.momF (Blocks.eψ S) (Blocks.emb S m Ws K) (b * (D * D))
          = Blocks.bmom S m (Blocks.bvars S m (Blocks.restrictW S Ws) K) b := by
      intro Ws
      rw [Blocks.momF_asm S m b K hb (Blocks.emb S m Ws K), Blocks.emb_eq_dense]
    refine Blocks.dense_event S (fun Wd => Blocks.bmom S m (Blocks.bvars S m Wd K) b)
      (fun Ws => Programs.GenX.momF (Blocks.eψ S) (Blocks.emb S m Ws K) (b * (D * D)))
      (fun Ws => (hmom Ws).symm) ?_ _ _
    have e : (fun Wd : Blocks.DIdx S m → ℝ => Blocks.bmom S m (Blocks.bvars S m Wd K) b)
        = (fun Ws => Programs.GenX.momF (Blocks.eψ S) (Blocks.emb S m Ws K) (b * (D * D))) ∘ Blocks.extW S := by
      funext Wd
      simp only [Function.comp]
      rw [hmom, Blocks.restrictW_extW]
    rw [e]
    exact (Blocks.measurable_momF' (Blocks.jointMeas_of_jointPL hψ) (b * (D * D))).comp
      ((Programs.GenX.measurable_gvarsTM (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) hX (n := m)
        (K * (D * D))).comp (Blocks.measurable_extW S))

/-- Block programs with bad events in a rate ideal, and a.s. under any coupling (the statement of
    `block_master_rate_identity`). -/
theorem block_master_rate :
    ∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ (K : ℕ),
    (∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I →
      (Blocks.BlockMomentFree S ∨ ProgramsAS.RankStableI I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))) →
      (∀ (f : (Fin K → Fin D → ℝ) → ℝ), (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) → ∀ (ε : ℝ), 0 < ε →
        I (fun m => Blocks.denseLaw S m {Wd | ε ≤ |(∑ j, f (Blocks.bvars S m Wd K j)) / m - Blocks.blockLimit S K f|})) ∧
      (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
        I (fun m => Blocks.denseLaw S m {Wd | ε ≤ |Blocks.bmom S m (Blocks.bvars S m Wd K) b - Blocks.blockMomLimit S K b|}))) ∧
    ((Blocks.BlockMomentFree S ∨ ProgramsAS.RankStableI ProgramsAS.SummableRate (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))) →
      ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ m, Ω → Blocks.DIdx S m → ℝ),
      (∀ m, Measurable (W m)) → (∀ m, P.map (W m) = Blocks.denseLaw S m) →
      (∀ (f : (Fin K → Fin D → ℝ) → ℝ), (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun m => (∑ j, f (Blocks.bvars S m (W m ω) K j)) / m) Filter.atTop
          (nhds (Blocks.blockLimit S K f))) ∧
        ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun m => Blocks.bmom S m (Blocks.bvars S m (W m ω) K) b) Filter.atTop
          (nhds (Blocks.blockMomLimit S K b))) := by
  intro D S hPL K
  refine ⟨fun I hI h => block_events_I S hI hPL K (rankStableI_block S hI hPL K h), fun h Ω _ P W hW hlaw => ?_⟩
  obtain ⟨hf, hb⟩ := block_events_I S rateIdeal_summableRate hPL K
    (rankStableI_block S rateIdeal_summableRate hPL K h)
  refine ⟨fun f hfPL => ae_tendsto_of_summable (μ := Blocks.denseLaw S)
    (X := fun m Wd => (∑ j, f (Blocks.bvars S m Wd K j)) / m) (hf f hfPL) P W hW hlaw, ?_⟩
  have hb' : ∀ b, ∀ᵐ ω ∂P, b ≤ K → Tendsto (fun m => Blocks.bmom S m (Blocks.bvars S m (W m ω) K) b) atTop
      (𝓝 (Blocks.blockMomLimit S K b)) := fun b => by
    by_cases hbK : b ≤ K
    · exact (ae_tendsto_of_summable (μ := Blocks.denseLaw S)
        (X := fun m Wd => Blocks.bmom S m (Blocks.bvars S m Wd K) b) (hb b hbK) P W hW hlaw).mono fun _ h _ => h
    · exact Eventually.of_forall fun _ h => absurd h hbK
  filter_upwards [ae_all_iff.2 hb'] with ω hω b hbK using hω b hbK

end TensorEngine.ProgramsAS
