/- Rectangular universality on fixed block dimensions, for executed dense matrices and every test degree.
   The limit is the already proved Gaussian block limit; no limit hypothesis is assumed. -/
import TensorEngine.Proofs.Blocks.Block
import TensorEngine.Proofs.Blocks.UniversalRegularity
import TensorEngine.Proofs.Programs.Univ.Frozen

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.Univ
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- Independent entries with law μ in all dense rectangular matrices. -/
def denseIidLaw (μ : Measure ℝ) (m : ℕ) : Measure (DIdx S m → ℝ) := Measure.pi fun _ => μ

instance (μ : Measure ℝ) [IsProbabilityMeasure μ] (m : ℕ) : IsProbabilityMeasure (denseIidLaw S μ m) := by
  unfold denseIidLaw
  infer_instance

/-- Restricting independent square blocks gives exactly the dense rectangular iid law. -/
lemma restrictW_iidLaw (μ : Measure ℝ) [IsProbabilityMeasure μ] (m : ℕ) :
    (iidLaw μ S.Mp m).map (restrictW S) = denseIidLaw S μ m := by
  classical
  have hi : iIndepFun (fun i (W : Idx S.Mp m → ℝ) => W i) (iidLaw μ S.Mp m) :=
    iIndepFun_pi (fun _ => measurable_id.aemeasurable)
  have hr := hi.precomp (kap_injective S (m := m))
  have hmap := hr.map_fun_eq_pi_map (fun _ => (measurable_pi_apply _).aemeasurable)
  change (iidLaw μ S.Mp m).map (fun W i => W (kap S i)) = _
  rw [hmap]
  congr 1
  funext i
  exact (measurePreserving_eval (fun _ : Idx S.Mp m => μ) (kap S i)).map_eq

lemma dense_iid_event (μ : Measure ℝ) [IsProbabilityMeasure μ] {m : ℕ}
    (g : (DIdx S m → ℝ) → ℝ) (A : (Idx S.Mp m → ℝ) → ℝ)
    (hg : ∀ Ws, g (restrictW S Ws) = A Ws) (hgm : Measurable g) (c ε : ℝ) :
    denseIidLaw S μ m {Wd | ε ≤ |g Wd - c|} = iidLaw μ S.Mp m {Ws | ε ≤ |A Ws - c|} := by
  have hres : Measurable (restrictW S (m := m)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hS : MeasurableSet {Wd : DIdx S m → ℝ | ε ≤ |g Wd - c|} :=
    measurableSet_le measurable_const (hgm.sub_const c).abs
  rw [← restrictW_iidLaw S μ m, Measure.map_apply hres hS]
  congr 1
  ext Ws
  simp only [Set.mem_preimage, Set.mem_setOf_eq, hg]

/-- **Universality of dense rectangular NETSOR⊤ block programs.** Arbitrary matrix reuse and transposes,
    fixed block dimensions, smooth polynomially bounded input derivatives, independent standardised entries
    with every absolute moment finite, and every pseudo-Lipschitz block statistic. Convergence is in probability
    to the Gaussian block limit. -/
theorem block_master_univ {μ : Measure ℝ} (hμ : Std μ)
    (hmom : ∀ q : ℕ, Integrable (fun x => |x| ^ q) μ)
    (hPL : BlockPL S) (hMF : BlockMomentFree S) (hPS : BlockPolySmooth S) (K : ℕ)
    (f : (Fin K → Fin D → ℝ) → ℝ)
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseIidLaw S μ m
      {Wd | ε ≤ |(∑ j, f (bvars S m Wd K j)) / m - blockLimit S K f|}) atTop (𝓝 0) := by
  have := hμ.prob
  let F : (Fin (K * (D * D)) → ℝ) → ℝ := fun u => f (fun t => asmRow D u t)
  let φ : (a : ℕ) → (Fin a → ℝ) → ℝ := fun a u => eφ S a 0 u
  let R : ℝ := ∫ ξ, F (Programs.zG (eMat S) (eTr S) (eσ S) φ (K * (D * D))
    (Programs.thetaStarG (eMat S) (eTr S) (eσ S) φ (K * (D * D)) (K * (D * D))) ξ) ∂stdPi (K * (D * D))
  have he (m : ℕ) (Ws : Idx S.Mp m → ℝ) :
      emb S m Ws K = Programs.gvarsT (eMat S) (eTr S) (eσ S) φ m (K * (D * D)) Ws :=
    congrFun (gvarsT_xM_momentFree (eMat S) (eTr S) (eσ S) (momentFree_eφ S hMF)
      (eψ S) m (K * (D * D))) Ws
  have hφ := jointPL_eφ S hPL
  have hψ := jointPL_eψ S hPL
  have hX : Meas (xM (eσ S) (eφ S) (eψ S)) := meas_xM (eσ S) hφ hψ
  obtain ⟨L, p, hF⟩ := pl_test S.hD hf
  have hφpl := fun a => polySmooth_pseudoLipschitz (polySmooth_eφ S hPS a)
  have hOK := pivotsOK_of_rankStable (eMat S) (eTr S) (eσ S)
    (rankStableG_of_momentFree (eMat S) (eTr S) (eσ S) hφ hψ (momentFree_eφ S hMF) (K * (D * D)))
    (K * (D * D))
  have hG : InProb.ToConst (fun m Ws => (∑ j, F (emb S m Ws K j)) / m) (blockLimit S K f) := by
    exact netsorGenM_master_deg (eMat S) (eTr S) (eσ S) hφ hψ (le_refl (K * (D * D))) hOK F L p hF
  have hQ : InProb.ToConst (fun m Ws => (∑ j, F (emb S m Ws K j)) / m) R := by
    intro δ hδ
    simpa only [he] using
      (netsorGen_master_free (eMat S) (eTr S) (eσ S) φ hφpl (K * (D * D)) F L p hF δ hδ)
  have hlimit : blockLimit S K f = R :=
    le_antisymm (InProb.le_of_toConst hG hQ (fun _ _ => le_rfl))
      (InProb.le_of_toConst hQ hG (fun _ _ => le_rfl))
  have hU := netsor_general_master_univ hμ hmom (eMat S) (eTr S) (eσ S) φ
    (polySmooth_eφ S hPS) (K * (D * D)) F L p hF ε hε
  change Tendsto (fun m => iidLaw μ S.Mp m
    {Ws | ε ≤ |(∑ j, F (Programs.gvarsT (eMat S) (eTr S) (eσ S) φ m (K * (D * D)) Ws j)) / m - R|}) _ _ at hU
  simp only [← he, ← hlimit] at hU
  refine hU.congr fun m => ?_
  symm
  refine dense_iid_event S μ _ _ (fun Ws => ?_) ?_ _ _
  · have hv : ∀ j, bvars S m (restrictW S Ws) K j = fun t : Fin K => asmRow D (emb S m Ws K j) t :=
      fun j => (congrFun (emb_eq_dense S m Ws K) j).symm
    simp only [hv, F]
  · refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    exact (measurable_blockTest hf).comp ((measurable_pi_apply j).comp (measurable_bvars S hX m K))

#print axioms block_master_univ

end TensorEngine.Blocks
