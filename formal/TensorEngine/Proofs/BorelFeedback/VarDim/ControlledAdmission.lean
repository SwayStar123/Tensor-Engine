import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledPopulation
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedAdmission
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowContinuity

open Set Filter MeasureTheory Finset
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

private lemma ctrl_clip {d L : ℕ} {ν : Measure (Row d)} {θ θ' : Row L} {F : Row d × Row L → ℝ}
    (h : HCtrl ν θ F) (Q : Row L → Row L) (hm : Measurable Q) (he : Q θ' = θ)
    (hn : ∀ t, ‖Q t-θ‖ ≤ ‖t-θ'‖) : HCtrl ν θ' (fun x => F (x.1,Q x.2)) := by
  obtain ⟨hf,r,hr,H,hH,hB,D,hD,ht,N,hN,hN₀,ho⟩ := h
  refine ⟨hf.comp (measurable_fst.prodMk (hm.comp measurable_snd)),r,hr,H,hH,
    fun u t h => hB u _ ((hn t).trans h),D,hD,ht,N,hN,hN₀,?_⟩
  intro δ hp hl u hu t ht
  dsimp only
  rw [he]
  exact ho δ hp hl u hu _ ((hn t).trans ht)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L}

lemma CtrlData.gate (h : CtrlData P b K) (hk : k < K) {a : ℕ} (ha : a ≤ k) :
    CtrlTest P b (windowSeedGate P unitScales a (k := k)) := by
  let f (x : Row a × Row L) := P.gate a x.1 x.2
  have hf : CtrlTest P b f := h.tests.1 a (ha.trans_lt hk)
  have he : windowSeedGate P unitScales a (k := k) =
      fun x => f (GenX.restrRow ha x.1,x.2) := by
    funext x
    simp [windowSeedGate,ha,unitScales,f]
  rw [he]
  refine ⟨hf.1.comp (((GenX.measurable_restrRow ha).comp measurable_fst).prodMk measurable_snd),?_⟩
  let A := selectedPrefix (P.pos unitScales a) (P.pos unitScales k)
  have hg := hf.2.pull A.continuous.measurable (selectedPrefix_norm_le _ _)
    (reducedLaw_window_prefix h.borel ha hk.le)
  have ht := ctrl_clip hg (clipScalars P.toProgram a) (continuous_clipScalars _ _).measurable
    (population_clipScalars unitScales ha) (fun t => by
      rw [← population_clipScalars unitScales ha]
      exact norm_clipScalars_sub_le _ _ _ _)
  have hC (u : Row a) (t : Row L) : f (u,clipScalars P.toProgram a t) = f (u,t) :=
    input_clipScalars P.toProgram a (P.mask (P.inputClass a) u) t
  have eq := lifted_window_embed (p := unitScales) (dead := ∅) h.core.causal ha hk.le (f := f) hC
  have hp (u : Row (Fintype.card ↑(P.pos unitScales k))) (t : Row L) :=
    congrFun eq ((u,0),t)
  simp only [map_zero] at hp
  convert ht using 1
  funext x
  exact hp x.1 x.2

/-- No opposite use: only the same-orientation Gram products remain as nonzero seeds. -/
lemma CtrlData.seed (h : CtrlData P b K) (hk : k < K)
    (t : C × (Row k × Row L → ℝ)) (ht : t ∈ SeedTests P unitScales k) :
    CtrlTest P b (P.classTest t.1 t.2) := by
  rw [seed_class_mask t ht]
  have hx {j : ℕ} (hj : j ∈ insert k (P.keep unitScales k (cls P.mat P.tr k))) :
      CtrlTest P b (windowSeedGate P unitScales j (k := k)) := by
    apply h.gate hk
    rcases mem_insert.1 hj with rfl | hj
    · exact le_rfl
    · exact (mem_retained_iff.1 hj).1.le
  simp only [SeedTests,h.opp_empty hk,Set.mem_setOf_eq,Finset.notMem_empty,false_and,exists_false,
    or_false,false_or,sum_empty,zero_pow,OfNat.ofNat_ne_zero,not_false_eq_true] at ht
  rcases ht with ⟨_,i,hi,j,hj,he⟩ | ⟨_,he⟩
  · rw [he]
    exact ⟨(hx hi).1.mul (hx hj).1,(hx hi).2.mul (hx hj).2 (h.reduced hk.le)⟩
  · rw [he]; norm_num
    exact ⟨measurable_const,hctrl_of_h1 (hcont_const _ _ 0 0).h1⟩

end TensorEngine.BorelFeedback.VarDim
