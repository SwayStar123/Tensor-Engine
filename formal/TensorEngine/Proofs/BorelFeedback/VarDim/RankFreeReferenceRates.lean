import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeLocalization
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeFrozen
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowStep

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {F : Filter (PosProfile C)}

private lemma momentfree_constant_prefix {Q : Program C M 0} (h : ConstantHyp Q p K) (hk : k ≤ K) :
    ConstantHyp Q p k := by
  have hreg : Q.scalarRegular p k := ⟨fun j => Fin.elim0 j,fun j => Fin.elim0 j⟩
  exact ⟨h.1,hreg,⟨fun j hj => h.2.2.1.1 j (hj.trans_le hk),fun j => Fin.elim0 j⟩,
    fun j hj => h.2.2.2 j (hj.trans_le hk)⟩

private lemma activeLimits_prefix {L : ℕ} {Q : Program C M L} (h : ActiveLimits Q v p F K) (hk : k ≤ K) :
    ActiveLimits Q v p F k :=
  ⟨fun a ha => h.positive a (ha.trans_le hk),
    fun a ha b hb => h.sameScale a (ha.trans_le hk) b (hb.trans_le hk),
    fun a ha => h.gram a (ha.trans_le hk),
    fun a ha b hb => h.cross a (ha.trans_le hk) b hb⟩

/-- Frozen execution has both the active null-hit rate and every fixed Borel
    polynomial row rate. These estimates are supplied by the existing exact
    moment-free prefix result, not by the coupling argument. -/
lemma frozen_reference_rates {c₀ : C} {f : Row K × Row L → ℝ}
    (h : RankFreeHyp P p K c₀ f) (hSc : ClassScales P p) (hl : ActiveLimits P v p F K)
    (hk : k ≤ K) (c : C) :
    let G := (P.frozen p).run v
    (∀ N : Set (Row k), MeasurableSet N → P.classLaw p k c N = 0 →
      Rate F (fun n => matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
        P.mask c (G n k W i) ∈ N})) ∧
    (∀ g : Row k → ℝ, Measurable g → PolyBounded g → ∀ ε > (0 : ℝ),
      Rate F (fun n => matsLaw M (Width n) {W | ε ≤
        |winAvg (n.1 c) (fun i => g (P.mask c (G n k W i))) - ∫ u, g u ∂P.classLaw p k c|})) := by
  intro G
  let Q := P.frozen p
  have hC := rankfree_frozen_constant P h hSc
  have hl' : ActiveLimits Q v p F K := frozen_active_limits P hl
  constructor
  · intro N hN hN₀ s
    have hN' : Q.classLaw p k c N = 0 := by rw [frozen_classLaw P]; exact hN₀
    obtain ⟨A,hA,ht⟩ := constant_local_zero (P := Q) (v := v) (p := p) (F := F) hC hl' hk c s
    exact ⟨A,hA,ht.mono fun n hn => hn N hN hN'⟩
  · intro g hgm hgp ε hε s
    let g' (x : Row k × Row 0) := g x.1
    let φ (u : Row k) := g (Q.mask c u)
    have hφ : Measurable φ := hgm.comp (measurable_mask c)
    have hφp : PolyBounded φ := hgp.comp _ (norm_window_mask_le c)
    have hf : H1 (Q.pop p k).law (Q.pop p k).θ (Q.classTest c g') :=
      h1_parameterFree hφ hφp _ _
    have hH := comp_to_hybrid (constant_to_exact (momentfree_constant_prefix hC hk) hf)
    obtain ⟨dead,b,hCore,hInt,hf'⟩ := hH
    have hV : Valid Q p (.hybrid dead b) k := ⟨hCore,hInt⟩
    have ht := active_master (P := Q) (v := v) (p := p) (F := F) hV (activeLimits_prefix hl' hk) c hf'
    obtain ⟨A,hA,hTa⟩ := ht ε hε s
    have hCenter : Q.realLimit p c g' = ∫ u, g u ∂P.classLaw p k c := by
      rw [← frozen_classLaw P k c,Program.realLimit,Program.classLaw,
        integral_map (measurable_mask c).aemeasurable hgm.aestronglyMeasurable]
    refine ⟨A,hA,hTa.mono fun n hn => ?_⟩
    refine (measure_mono ?_).trans hn
    intro W hW
    refine ⟨Set.mem_univ _,Or.inl ?_⟩
    rw [hCenter]
    exact hW

end TensorEngine.BorelFeedback.VarDim
