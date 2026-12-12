import TensorEngine.Proofs.BorelFeedback.VarDim.Modes
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioTracking

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

lemma schedule_min_tendsto {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b)
    {n : ℕ → PosProfile C} {w : ℕ → ℝ} (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    Tendsto (fun j => minDim (n j).1) atTop atTop := by
  obtain ⟨B,hB,h⟩ := schedule_global_bounds hρ hn
  apply tendsto_atTop.2
  intro b
  filter_upwards [hw.eventually (eventually_gt_atTop (B*b))] with j hj
  by_contra hb
  have hle : (minDim (n j).1 : ℝ) ≤ b := by exact_mod_cast le_of_not_ge hb
  exact hj.not_ge ((h j).2.trans (mul_le_mul_of_nonneg_left hle hB))

/-- The box estimates apply on the range of the schedule at its fixed centre. -/
lemma ratio_marginal_modes {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    (P.globalPoly K → ∀ b, EnvelopeMoments P .source b (K := K) n) ∧
    (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
      (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) := by
  let p := P.balanced ρ
  let B := Set.range n
  have hnB (j : ℕ) : n j ∈ B := Set.mem_range_self j
  have hp := hybrid_joint_borel P c f (comp_to_hybrid h)
  have hm : Measurable (P.classTest c f) := by
    obtain ⟨_,_,_,hf⟩ := h
    exact hf.1
  have ht := schedule_range_tails hρ hn (vardim_feedback_local.{0} hρ h).1
  have hn' : Tendsto n atTop (comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal B) :=
    tendsto_inf.2 ⟨tendsto_comap_iff.2 (schedule_min_tendsto hρ hn hw),
      tendsto_principal.2 (Eventually.of_forall hnB)⟩
  have hav (ε : ℝ) (hε : 0 < ε) :=
    (profile_average_tendsto P .source c f ht ε hε).comp hn'
  have he (hg : P.globalPoly K) (b : C) : EnvelopeMoments P .source b (K := K) n := by
    obtain ⟨R,hR,hwid⟩ := schedule_global_bounds hρ hn
    have hu : EnvelopeMoments P .source b (K := K) (fun j : B => j.val) := by
      apply polynomial_envelope_moments (p := fun _ => p) hp hg hR 1
      · rintro _ ⟨j,rfl⟩
        exact (hwid j).1
      · intro q
        let g (x : Row K × Row L) := (1+‖x.1‖+‖x.2‖)^q
        have hq := hybrid_envelope_power P b f (comp_to_hybrid h) q
        exact ⟨⟨|P.realLimit p b g|,fun _ _ => le_rfl⟩,
          schedule_range_tails hρ hn (vardim_hybrid_local.{0} hρ hq).1⟩
    intro q t
    obtain ⟨H,hH⟩ := hu q t
    exact ⟨H,fun j => hH ⟨n j,hnB j⟩⟩
  refine ⟨fun hb => bounded_marginal_modes_of_tails P .source c f atTop n (fun _ => p) hp hm hb hav,
    he,fun hg hf => polynomial_marginal_of_tails atTop n (fun _ => p) hp hm hg hf (he hg c)
      (abs_nonneg (P.realLimit p c f)) (fun _ => le_rfl) hav,?_⟩
  rintro hh ⟨s,hs⟩
  have hs' := schedule_min_summable hρ hn hs
  rcases hh with hb | ⟨hg,hf⟩
  · intro Ω m μ hμ W hW T hT
    exact bounded_conditional_of_summable.{u} P .source c f hp hm hb n (fun _ => p)
      (profile_average_complete P .source c f ht n hnB hs') μ W hW T hT
  · intro Ω m μ hμ W hW T hT
    refine polynomial_conditional_of_profile_rates.{u} hp hm hg hf n (fun _ => p) (he hg c)
      (abs_nonneg (P.realLimit p c f)) (fun _ => le_rfl) ?_ ⟨s,hs'⟩ μ W hW T hT
    intro ε hε r
    obtain ⟨A,hA,hR⟩ := profile_average_tail P .source c f ht ε hε r
    exact ⟨A,hA,fun j => hR _ (hnB j)⟩

end TensorEngine.BorelFeedback.VarDim
