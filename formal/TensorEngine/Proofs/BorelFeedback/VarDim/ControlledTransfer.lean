import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledSection
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer

open Set Filter MeasureTheory Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {v : Convention} {D : WindowFamily C L}

abbrev ctrlPolicy (b : Coefficients L) := StagePolicy.hybrid ∅ b
abbrev ctrlGrowth := fun _d : ℕ => @Controlled _d

lemma ctrlClassTest_pick (c : C) (f : Row k × Row L → ℝ) (u : Row k) (t : Row L) :
    ctrlClassTest P b c f (pick (classPos P unitScales k c) u,t) =
      P.classTest c f (P.embed unitScales ∅ b k t (pick (P.pos unitScales k) u) 0,t) :=
  (congrArg (fun z => ctrlClassTest P b c f (z,t)) (classPack_pick (P := P)
    (P.pos unitScales k) u c).symm).trans (ctrlClassTest_pack _ _ _ _)

lemma CtrlData.class_center (h : CtrlData P b K) (hk : k ≤ K) (c : C)
    {f : Row k × Row L → ℝ} (hf : CtrlTest P b (P.classTest c f)) :
    (∫ u, ctrlClassTest P b c f (u,(P.pop unitScales k).θ) ∂classPosLaw P unitScales k c) =
      P.realLimit unitScales c f := by
  have hm : Measurable (fun u => ctrlClassTest P b c f (u,(P.pop unitScales k).θ)) := (h.section_test hk c hf).1.comp (measurable_id.prodMk
    (measurable_const (a := (P.pop unitScales k).θ)))
  unfold classPosLaw
  rw [integral_map (measurable_pick _).aemeasurable hm.aestronglyMeasurable]
  apply integral_congr_ae
  filter_upwards [scaled_population_frozen_ae_of_memLp h.borel h.facts.lp hk] with u hu
  rw [ctrlClassTest_pick,h.center hk]
  exact congrArg (fun w => P.classTest c f (w,(P.pop unitScales k).θ)) hu

set_option maxHeartbeats 800000 in
/-- Local exact reconstruction consumes only controlled frozen tests and their oscillations.
    During the scalar fold Q keeps precisely the earlier slots. -/
lemma CtrlData.local_rows (h : CtrlData P b K) (hD : WindowRateAlgebra D) (hk : k ≤ K)
    (S : WindowSupportFor (D := D) P v unitScales (ctrlPolicy b) k)
    (hS : ReconstructionFor (D := D) P v unitScales (ctrlPolicy b) S)
    (hr : FamilyReducedRates (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) k)
    (c : C) {f : Row k × Row L → ℝ} (hf : CtrlTest P b (P.classTest c f)) (Q : Row L → Row L)
    (hQ : ∀ t u, P.embed unitScales ∅ b k (Q t) u 0 = P.embed unitScales ∅ b k t u 0) :
    FamilyLocalRows (P := P) (p := unitScales) (v := v) D (ctrlPolicy b) c Q f := by
  intro ε hε
  let T := terminalSample (P := P) (p := unitScales) (v := v) (k := k) D c
  let R z := familyRestrict (P := P) (p := unitScales) (v := v) D (ctrlPolicy b) z k
  let μ := classPosLaw P unitScales k c
  let θ := (P.pop unitScales k).θ
  let g := ctrlClassTest P b c f
  have hReady := terminal_transfer_ready S hr c
  obtain ⟨hg,hm,r,hr₀,E,hE,ht,N,hN,hN₀,ho⟩ := controlled_window_envelope (h.section_test hk c hf)
  have he := half_pos hε
  have hh := half_pos he
  have hp : ∀ᶠ δ in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < δ ∧ δ ≤ r :=
    eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds hr₀))
  obtain ⟨δ,⟨hδ,hδr⟩,hI⟩ := (hp.and (ht.eventually (gt_mem_nhds hh))).exists
  obtain ⟨hEm,hEc⟩ := hE δ hδ hδr
  let A z := R z ∩ {w | ε/2/2 ≤ |avg (fun i => E δ (T.row z i w)) - ∫ u, E δ u ∂μ|}
  let B z := R z ∩ {w | ε/2 ≤ |avg (fun i => g (T.row z i w,θ)) - P.realLimit unitScales c f|}
  let Z z := ⋃ i, S.good z ∩ T.row z i ⁻¹' N
  have hA : D.rate (fun z => T.P z (A z)) := hReady.frozen _ hEm hEc _ hh
  have hB : D.rate (fun z => T.P z (B z)) := by
    have H := hReady.frozen _ hm hg _ he
    rw [h.class_center hk c hf] at H
    exact H
  refine ⟨δ,hδ,hD.mono ?_ (hD.add (hD.add S.rare hA) hB)⟩
  intro z
  have hz : T.P z (Z z) = 0 := measure_iUnion_null fun i => hReady.ac z N hN hN₀ i
  have hu : T.P z ((((R z \ S.good z) ∪ A z) ∪ B z) ∪ Z z) ≤
      T.P z (R z \ S.good z) + T.P z (A z) + T.P z (B z) := by
    refine (measure_union_le _ _).trans ?_
    rw [hz,add_zero]
    exact (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)
  refine (measure_mono ?_).trans hu
  rintro w ⟨hw,hclose,hbad⟩
  by_contra hn
  have hs : w ∈ S.good z := by
    by_contra h'
    exact hn (Or.inl (Or.inl (Or.inl ⟨hw,h'⟩)))
  have hrow (i) : T.row z i w ∉ N :=
    fun hi => hn (Or.inr (mem_iUnion.2 ⟨i,hs,hi⟩))
  let G := familyResampled (P := P) (v := v) D z w
  let s := P.scalarsWith (D.profile z) (D.seed z) G
  let t := Q s
  have h₁ : |avg (fun i => E δ (T.row z i w)) - ∫ u, E δ u ∂μ| < ε/2/2 :=
    lt_of_not_ge fun h' => hn (Or.inl (Or.inl (Or.inr ⟨hw,h'⟩)))
  have h₂ : |avg (fun i => g (T.row z i w,θ)) - P.realLimit unitScales c f| < ε/2 :=
    lt_of_not_ge fun h' => hn (Or.inl (Or.inr ⟨hw,h'⟩))
  have h₃ : |avg (fun i => g (T.row z i w,t)) - avg (fun i => g (T.row z i w,θ))| ≤
      avg (fun i => E δ (T.row z i w)) := by
    unfold avg
    rw [← winAvg_sub]
    exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i _ => ho δ hδ hδr _ (hrow i) t hclose)
  have heq : avg (fun i => g (T.row z i w,t)) =
      winAvg ((D.profile z).1 c) (fun i => f (P.mask c (G i),t)) := by
    rw [← avg_crop (le_outerWidth (D.profile z).1 c)]
    congr 1
    funext i
    let j := Fin.castLE (le_outerWidth (D.profile z).1 c) i
    have hrec : G j = P.embed unitScales ∅ b k s (pick (P.pos unitScales k) (G j)) 0 := by
      simpa only [empty_dead_eq] using (hS.1 z w hs).1 j
    change ctrlClassTest P b c f (pick (classPos P unitScales k c) (G j),Q s) = _
    rw [ctrlClassTest_pick,hQ,← hrec]
    rfl
  change ε ≤ |winAvg ((D.profile z).1 c) (fun i => f (P.mask c (G i),t)) - P.realLimit unitScales c f| at hbad
  rw [← heq] at hbad
  have hlt : avg (fun i => E δ (T.row z i w)) < ε/2 := by
    have hmean : (∫ u, E δ u ∂μ) < ε/2/2 := hI
    linarith [(abs_lt.1 h₁).2]
  exact hbad.not_gt ((abs_sub_le _ (avg (fun i => g (T.row z i w,θ))) _).trans_lt
    ((add_lt_add (h₃.trans_lt hlt) h₂).trans_eq (add_halves ε)))

end TensorEngine.BorelFeedback.VarDim
