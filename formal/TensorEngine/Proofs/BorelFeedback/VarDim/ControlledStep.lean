import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledRates
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledOutput
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixInduction
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowMatrixTails

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.CtrlData

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {v : Convention}
    {F : Filter (PosProfile C)}

lemma limits (h : CtrlData P b K) (hfan : ∀ j < K, P.normalizer v j = P.inputClass j) :
    ActiveLimits P v unitScales F K := by
  refine ⟨fun _ _ => one_pos,fun _ _ _ _ _ => rfl,?_,fun _ hk _ hj he => (h.noOpp hk hj he).elim⟩
  intro j hj
  refine tendsto_const_nhds.congr fun n => ?_
  simp only [gramScale,hfan j hj,unitScales,Pi.one_apply,one_pow,mul_one]
  exact (div_self (Nat.cast_ne_zero.mpr (n.2 _).ne')).symm

/-- Controlled leaf of the common prefix induction. There is no dead or opposite block. -/
lemma step (h : CtrlData P b K) (hl : ActiveLimits P v unitScales F K) (hk : k < K)
    (hs : InvariantFor P v unitScales F ctrlGrowth (ctrlPolicy b) k) :
    InvariantFor P v unitScales F ctrlGrowth (ctrlPolicy b) (k+1) := by
  let D := WindowFamily.fixed (L := L) F
  have hd : WindowRateAlgebra D := fixed_window_rate_algebra
  have hu : ProfileRatesLift F D := fixed_lifts_profile_rates
  have hb := h.seeds hd hk hs
  have hrow : (∃ S : WindowSupportFor (D := D) P v unitScales (ctrlPolicy b) (k+1),
      ReconstructionFor (D := D) P v unitScales (ctrlPolicy b) S) ∧
      FamilyReducedRates (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) (k+1) := by
    by_cases hp : 0 < P.pivot unitScales k
    · obtain ⟨S,hS⟩ := hs.1
      obtain ⟨T,hT⟩ := family_positive_window_event_of_seeds hd hu h.facts hl hk hp S hS hb
      refine ⟨family_positive_window_support hd h.facts hk hp hS T hT,?_⟩
      intro c g hm hg ε hε
      by_cases hc : P.outputClass k = c
      · subst c
        exact positive_window_reduced_output hd fixed_window_order_closure h.borel hk T g hm
          (h.conditional_moments hd hu hl hk hp hs.2.1 hb T hm hg)
          (h.conditional_bias hd hu hl hk hp hs.2.1 hb T hm hg) ε hε
      exact family_reducedRates_no_new_class hd (fun A h hA => Controlled.comp h A hA)
        h.borel hk hs.2.1 c (fun ha => hc ha.2) g hm hg ε hε
    · have hz : P.pivot unitScales k = 0 :=
        le_antisymm (le_of_not_gt hp) (integral_nonneg fun _ => sq_nonneg _)
      refine ⟨family_live_zero_reconstruction hd h.facts hk hz (Set.notMem_empty _) hs,?_⟩
      exact fun c => family_reducedRates_no_new_class hd (fun A h hA => Controlled.comp h A hA)
        h.borel hk hs.2.1 c (fun ha => hp ha.1)
  obtain ⟨⟨S,hS⟩,hr⟩ := hrow
  have hi : OnlyInitialSeeds P D := by simp [OnlyInitialSeeds,D,WindowFamily.fixed]
  exact ⟨⟨S,hS⟩,hr,scalar_block_of_transfers hd hi h.core.scalar hs.2.2
    (h.moments_transfer hd hk S hS hr)⟩

lemma tails (h : CtrlData P b K) (hfan : ∀ j < K, P.normalizer v j = P.inputClass j)
    (c : C) {f : Row K × Row L → ℝ} (hf : CtrlTest P b (P.classTest c f)) :
    P.Tails F v K c f (fun _ => unitScales) (allDraws M) := by
  have hl : ActiveLimits P v unitScales F K := h.limits hfan
  have hs : InvariantFor P v unitScales F ctrlGrowth (ctrlPolicy b) K :=
    active_prefix_of_steps active_empty (fun _ hk => h.step hl hk) K le_rfl
  exact family_matrix_terminal_rate (q := ctrlPolicy b) (p := unitScales) (v := v)
    (fixed_window_rate_algebra (F := F)) h.borel c hf.1
    (h.terminal fixed_window_rate_algebra le_rfl hs c hf) hs.2.2

end TensorEngine.BorelFeedback.VarDim.CtrlData
