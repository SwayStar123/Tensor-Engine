/- The adapted-map lemma of the staged coupling (task 136, G10 S7 §2.4, P10a): maps f_i that read only the coordinates
   ≤ i of a product draw, each pushing its own coordinate to one law ρ_i whatever the earlier coordinates are (the
   constant pushforward of referee F3; the lemma is false if ρ_i may vary with them), push the product law to the
   product of the ρ_i. -/
import Mathlib.MeasureTheory.Constructions.Pi

open MeasureTheory

namespace TensorEngine.Programs.OuterNG

/-- Adapted maps with constant conditional pushforwards push a product law to the product of those pushforwards. -/
theorem map_adapted_pi {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {m : ℕ} {μ : Fin m → Measure α}
    [∀ i, IsProbabilityMeasure (μ i)] {ρ : Fin m → Measure β} {f : Fin m → (Fin m → α) → β}
    (hf : ∀ i, Measurable (f i)) (hadapt : ∀ i (ω ω' : Fin m → α), (∀ j ≤ i, ω j = ω' j) → f i ω = f i ω')
    (hconst : ∀ i (ω : Fin m → α), (μ i).map (fun a => f i (Function.update ω i a)) = ρ i) :
    (Measure.pi μ).map (fun ω i => f i ω) = Measure.pi ρ := by
  induction m with
  | zero =>
    have : ∀ i : Fin 0, SigmaFinite (ρ i) := fun i => i.elim0
    refine (Measure.pi_eq fun s hs => ?_).symm
    rw [Measure.map_apply (measurable_pi_iff.2 hf) (MeasurableSet.univ_pi hs), Finset.univ_eq_empty,
      Finset.prod_empty, Set.eq_univ_of_forall fun _ => Set.mem_univ_pi.2 fun i => i.elim0, Set.preimage_univ,
      measure_univ]
  | succ m ih =>
    have hρ : ∀ i, IsProbabilityMeasure (ρ i) := fun i => by
      obtain ⟨a⟩ := nonempty_of_isProbabilityMeasure (μ i)
      rw [← hconst i fun _ => a]
      infer_instance
    have hF : Measurable fun ω (i : Fin (m + 1)) => f i ω := measurable_pi_iff.2 hf
    refine (Measure.pi_eq fun s hs => ?_).symm
    rw [Measure.map_apply hF (MeasurableSet.univ_pi hs)]
    obtain ⟨a₀⟩ := nonempty_of_isProbabilityMeasure (μ (Fin.last m))
    let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (m + 1) => α) (Fin.last m)
    have he : (⇑e.symm : α × (Fin m → α) → Fin (m + 1) → α) = fun p => Fin.snoc p.2 p.1 := by
      funext p
      simp [e]
      rfl
    have hsnoc : Measurable fun p : α × (Fin m → α) => (Fin.snoc p.2 p.1 : Fin (m + 1) → α) :=
      he ▸ e.symm.measurable
    have hpres : MeasurePreserving e (Measure.pi μ) ((μ (Fin.last m)).prod (Measure.pi fun j => μ j.castSucc)) := by
      simpa only [Fin.succAbove_last_apply] using measurePreserving_piFinSuccAbove μ (Fin.last m)
    -- The first m maps, with the last coordinate set to a₀ (which they do not read).
    let f' (j : Fin m) (ω' : Fin m → α) : β := f j.castSucc (Fin.snoc ω' a₀)
    have hf' (j : Fin m) : Measurable (f' j) := (hf _).comp (hsnoc.comp (measurable_const.prodMk measurable_id))
    have hread (j : Fin m) (ω' : Fin m → α) (a : α) : f j.castSucc (Fin.snoc ω' a) = f' j ω' :=
      hadapt _ _ _ fun k hk => by
        induction k using Fin.lastCases with
        | last => exact absurd hk (not_le.2 (Fin.castSucc_lt_last j))
        | cast k => simp only [Fin.snoc_castSucc]
    have ih' := ih (μ := fun j => μ j.castSucc) (ρ := fun j => ρ j.castSucc) hf'
      (fun j ω₁ ω₂ h => hadapt _ _ _ fun k hk => by
        induction k using Fin.lastCases with
        | last => exact absurd hk (not_le.2 (Fin.castSucc_lt_last j))
        | cast k => simpa only [Fin.snoc_castSucc] using h k (Fin.castSucc_le_castSucc_iff.1 hk))
      fun j ω' => by simpa only [f', Fin.snoc_update] using hconst j.castSucc (Fin.snoc ω' a₀)
    let G : Set (Fin m → α) := (fun ω' j => f' j ω') ⁻¹' Set.univ.pi fun j => s j.castSucc
    have hG : MeasurableSet G := measurable_pi_iff.2 hf' (MeasurableSet.univ_pi fun j => hs j.castSucc)
    -- The last map sees the last coordinate through a constant pushforward.
    have hsec (ω' : Fin m → α) : μ (Fin.last m) ((fun a => (a, ω')) ⁻¹' (⇑e.symm ⁻¹'
        ((fun ω i => f i ω) ⁻¹' Set.univ.pi s))) = G.indicator (fun _ => ρ (Fin.last m) (s (Fin.last m))) ω' := by
      have hlast : μ (Fin.last m) {a | f (Fin.last m) (Fin.snoc ω' a) ∈ s (Fin.last m)} =
          ρ (Fin.last m) (s (Fin.last m)) := by
        rw [← hconst (Fin.last m) (Fin.snoc ω' a₀), Measure.map_apply (show Measurable fun a =>
          f (Fin.last m) (Function.update (Fin.snoc ω' a₀) (Fin.last m) a) from (hf _).comp (measurable_update _))
          (hs _)]
        simp only [Fin.update_snoc_last]
        rfl
      by_cases hω : ω' ∈ G
      · rw [Set.indicator_of_mem hω, ← hlast, he]
        congr 1
        ext a
        simp only [Set.mem_preimage, Set.mem_univ_pi, Fin.forall_fin_succ', hread, Set.mem_ofPred_eq,
          and_iff_right_iff_imp]
        exact fun _ => Set.mem_univ_pi.1 hω
      · rw [Set.indicator_of_notMem hω, he]
        refine measure_mono_null (fun a ha => hω ?_) measure_empty
        simp only [Set.mem_preimage, Set.mem_univ_pi, Fin.forall_fin_succ', hread] at ha ⊢
        exact Set.mem_univ_pi.2 ha.1
    rw [← (MeasurePreserving.symm e hpres).measure_preimage (hF (MeasurableSet.univ_pi hs)).nullMeasurableSet,
      Measure.prod_apply_symm (e.symm.measurable (hF (MeasurableSet.univ_pi hs))), lintegral_congr hsec,
      lintegral_indicator_const hG, ← Measure.map_apply (measurable_pi_iff.2 hf') (MeasurableSet.univ_pi fun j =>
      hs j.castSucc), ih', Measure.pi_pi, Fin.prod_univ_castSucc, mul_comm]

end TensorEngine.Programs.OuterNG
