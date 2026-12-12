import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeeds
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveOutput
import TensorEngine.Proofs.BorelFeedback.VarDim.UniformRates
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixInitial
import TensorEngine.Proofs.BorelFeedback.VarDim.ZeroSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- One row step followed by a triangular block of feedback scalars. Only the
    positive and zero reconstruction leaves are specific to the pivot. -/
lemma family_active_step {D : WindowFamily C L}
    (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D) (hClose : WindowOrderClosure D)
    (hInit : OnlyInitialSeeds P D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k) :
    FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q (k+1) := by
  have hb := family_seed_rates hD h hk hs
  have hRow : (∃ S : WindowSupportFor (D := D) P v p q (k+1),
      ReconstructionFor (D := D) P v p q S) ∧
      FamilyReducedRates (D := D) P v p (fun _ => PolyBounded) q (k+1) := by
    by_cases hp : 0 < P.pivot p k
    · obtain ⟨S,hS⟩ := hs.1
      obtain ⟨T,hT⟩ := family_positive_window_event_of_seeds hD hLift h.facts hl hk hp S hS hb
      exact ⟨family_positive_window_support hD h.facts hk hp hS T hT,
        positive_window_reduced hD hLift hClose h hl hk hp hs hb T⟩
    · have hz : P.pivot p k = 0 := le_antisymm (le_of_not_gt hp) (integral_nonneg fun _ => sq_nonneg _)
      refine ⟨active_zero_support hD hLift hClose h hl hk hz hs hb,?_⟩
      intro c g hm hg ε hε
      exact family_reducedRates_no_new_class hD (fun A hA hAN => hA.comp A hAN)
        (valid_jointBorel h) hk hs.2.1 c (fun ha => hp ha.1) g hm hg ε hε
  obtain ⟨⟨S,hS⟩,hr⟩ := hRow
  refine ⟨⟨S,hS⟩,hr,?_⟩
  exact family_scalar_block hD hInit h hk hs S hS hr

/-- The shared prefix induction, uniform for nearby stage-zero seeds against one frozen population.
    Compactness is kept in the public interface. The proof only shrinks a neighbourhood of the
    reference seed, so does not require a global modulus on the whole compact set. -/
lemma active_prefix_induction_uniform {J : Finset (Fin L)} {B : Set (Row L)} {x₀ : Row L}
    (_hB : IsCompact B) (_hx₀ : x₀ ∈ B) (hseed : InitialSeedSlots P J x₀)
    (h : Valid P p q K) (hl : ActiveLimits P v p F K) :
    ∀ k ≤ K, FamilyInvariant (D := WindowFamily.seeded F J B x₀) (P := P) (v := v) (p := p)
      (fun _ => PolyBounded) q k :=
  active_prefix_of_steps (active_empty_uniform h hseed) (fun k hk =>
    family_active_step (seeded_window_rate_algebra J B x₀) (seeded_lifts_profile_rates J B x₀)
      (seeded_window_order_closure J B x₀) (seeded_onlyInitial hseed) h hl hk)

end TensorEngine.BorelFeedback.VarDim
