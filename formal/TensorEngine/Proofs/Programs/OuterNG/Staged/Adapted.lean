/- The adapted-map lemma of the staged coupling (task 136, G10 S7 §2.4, P10a): maps reading a shared parameter and
   the coordinates up to their own in an order σ, each pushing its own coordinate to a law ρ_i that does not depend on
   the others (referee F3; false otherwise), push the product law to the product of the ρ_i. -/
import Mathlib.MeasureTheory.Constructions.Pi

open MeasureTheory

namespace TensorEngine.Programs.OuterNG

/-- Adapted maps with constant conditional pushforwards push a product law to the product of those pushforwards. -/
theorem map_adapted_pi {m : ℕ} {α β : Fin m → Type*} [∀ i, MeasurableSpace (α i)] [∀ i, MeasurableSpace (β i)]
    {μ : ∀ i, Measure (α i)} [∀ i, IsProbabilityMeasure (μ i)] {ρ : ∀ i, Measure (β i)} {f : ∀ i, (∀ j, α j) → β i}
    (hf : ∀ i, Measurable (f i)) (hadapt : ∀ i (ω ω' : ∀ j, α j), (∀ j ≤ i, ω j = ω' j) → f i ω = f i ω')
    (hconst : ∀ i (ω : ∀ j, α j), (μ i).map (fun a => f i (Function.update ω i a)) = ρ i) :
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
      rw [← hconst i fun j => (nonempty_of_isProbabilityMeasure (μ j)).some]
      infer_instance
    have hF : Measurable fun ω (i : Fin (m + 1)) => f i ω := measurable_pi_iff.2 hf
    refine (Measure.pi_eq fun s hs => ?_).symm
    rw [Measure.map_apply hF (MeasurableSet.univ_pi hs)]
    -- Split off the last coordinate p, which only the last map reads.
    set p := Fin.last m
    obtain ⟨a₀⟩ := nonempty_of_isProbabilityMeasure (μ p)
    let e := MeasurableEquiv.piFinSuccAbove α p
    have he : (⇑e.symm : α p × (∀ j, α (p.succAbove j)) → ∀ i, α i) = fun q => p.insertNth q.1 q.2 := rfl
    have hins : Measurable fun q : α p × (∀ j, α (p.succAbove j)) => p.insertNth q.1 q.2 := he ▸ e.symm.measurable
    have hsucc {j : Fin m} {k : Fin (m + 1)} (hk : k ≤ p.succAbove j) : ∃ l ≤ j, p.succAbove l = k := by
      obtain ⟨l, rfl⟩ := Fin.exists_succAbove_eq (hk.trans_lt ((Fin.succAbove_lt_iff_castSucc_lt p j).2
        (Fin.castSucc_lt_last j))).ne
      exact ⟨l, Fin.succAbove_le_succAbove_iff.1 hk, rfl⟩
    let f' (j : Fin m) (ω' : ∀ j, α (p.succAbove j)) : β (p.succAbove j) := f (p.succAbove j) (p.insertNth a₀ ω')
    have hf' (j : Fin m) : Measurable (f' j) := (hf _).comp (hins.comp (measurable_const.prodMk measurable_id))
    have hread (j : Fin m) (ω' : ∀ j, α (p.succAbove j)) (a : α p) : f (p.succAbove j) (p.insertNth a ω') = f' j ω' :=
      hadapt _ _ _ fun k hk => by
        obtain ⟨l, -, rfl⟩ := hsucc hk
        simp only [Fin.insertNth_apply_succAbove]
    have ih' := ih (μ := fun j => μ (p.succAbove j)) (ρ := fun j => ρ (p.succAbove j)) hf'
      (fun j ω₁ ω₂ h => hadapt _ _ _ fun k hk => by
        obtain ⟨l, hl, rfl⟩ := hsucc hk
        simpa only [Fin.insertNth_apply_succAbove] using h l hl)
      fun j ω' => by simpa only [f', Fin.insertNth_update] using hconst (p.succAbove j) (p.insertNth a₀ ω')
    let G : Set (∀ j, α (p.succAbove j)) := (fun ω' j => f' j ω') ⁻¹' Set.univ.pi fun j => s (p.succAbove j)
    have hG : MeasurableSet G := measurable_pi_iff.2 hf' (MeasurableSet.univ_pi fun j => hs (p.succAbove j))
    -- The last map sees the last coordinate through a constant pushforward.
    have hsec (ω' : ∀ j, α (p.succAbove j)) : μ p ((fun a => (a, ω')) ⁻¹' (⇑e.symm ⁻¹'
        ((fun ω i => f i ω) ⁻¹' Set.univ.pi s))) = G.indicator (fun _ => ρ p (s p)) ω' := by
      have hlast : μ p {a | f p (p.insertNth a ω') ∈ s p} = ρ p (s p) := by
        rw [← hconst p (p.insertNth a₀ ω'), Measure.map_apply (show Measurable fun a =>
          f p (Function.update (p.insertNth a₀ ω') p a) from (hf _).comp (measurable_update _)) (hs _)]
        simp only [Fin.update_insertNth]
        rfl
      by_cases hω : ω' ∈ G
      · rw [Set.indicator_of_mem hω, ← hlast, he]
        congr 1
        ext a
        simp only [Set.mem_preimage, Set.mem_univ_pi, p.forall_iff_succAbove, hread, Set.mem_ofPred_eq,
          and_iff_left_iff_imp]
        exact fun _ => Set.mem_univ_pi.1 hω
      · rw [Set.indicator_of_notMem hω, he]
        refine measure_mono_null (fun a ha => hω ?_) measure_empty
        simp only [Set.mem_preimage, Set.mem_univ_pi, p.forall_iff_succAbove, hread] at ha ⊢
        exact Set.mem_univ_pi.2 ha.2
    rw [← (MeasurePreserving.symm e (measurePreserving_piFinSuccAbove μ p)).measure_preimage
      (hF (MeasurableSet.univ_pi hs)).nullMeasurableSet,
      Measure.prod_apply_symm (e.symm.measurable (hF (MeasurableSet.univ_pi hs))), lintegral_congr hsec,
      lintegral_indicator_const hG, ← Measure.map_apply (measurable_pi_iff.2 hf') (MeasurableSet.univ_pi fun j =>
      hs (p.succAbove j)), ih', Measure.pi_pi, p.prod_univ_succAbove]

/-- `map_adapted_pi` with the coordinates read in the order σ. -/
theorem map_adapted_pi_equiv {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ} (σ : Fin m ≃ ι) {α β : ι → Type*}
    [∀ i, MeasurableSpace (α i)] [∀ i, MeasurableSpace (β i)] {μ : ∀ i, Measure (α i)}
    [∀ i, IsProbabilityMeasure (μ i)] {ρ : ∀ i, Measure (β i)} [∀ i, SigmaFinite (ρ i)] {f : ∀ i, (∀ j, α j) → β i}
    (hf : ∀ i, Measurable (f i))
    (hadapt : ∀ i (ω ω' : ∀ j, α j), (∀ j, σ.symm j ≤ σ.symm i → ω j = ω' j) → f i ω = f i ω')
    (hconst : ∀ i (ω : ∀ j, α j), (μ i).map (fun a => f i (Function.update ω i a)) = ρ i) :
    (Measure.pi μ).map (fun ω i => f i ω) = Measure.pi ρ := by
  let A := MeasurableEquiv.piCongrLeft α σ
  let B := MeasurableEquiv.piCongrLeft β σ
  have hA (ω : ∀ k, α (σ k)) (k : Fin m) : A ω (σ k) = ω k := MeasurableEquiv.piCongrLeft_apply_apply σ ω k
  have hB (ω : ∀ k, β (σ k)) (k : Fin m) : B ω (σ k) = ω k := MeasurableEquiv.piCongrLeft_apply_apply σ ω k
  have hupd (ω : ∀ k, α (σ k)) (k : Fin m) (a : α (σ k)) :
      A (Function.update ω k a) = Function.update (A ω) (σ k) a :=
    Function.piCongrLeft'_symm_update α σ.symm ω k a
  let g (k : Fin m) (ω : ∀ k, α (σ k)) : β (σ k) := f (σ k) (A ω)
  have hg := map_adapted_pi (μ := fun k => μ (σ k)) (ρ := fun k => ρ (σ k)) (f := g)
    (fun k => (hf _).comp A.measurable)
    (fun k ω ω' h => hadapt _ _ _ fun j hj => by
      obtain ⟨l, rfl⟩ := σ.surjective j
      rw [hA, hA]
      exact h l (by simpa only [Equiv.symm_apply_apply] using hj))
    fun k ω => by simpa only [g, hupd] using hconst (σ k) (A ω)
  have hAB : (fun ω i => f i ω) ∘ A = B ∘ fun ω k => g k ω := funext fun ω => funext fun i => by
    obtain ⟨k, rfl⟩ := σ.surjective i
    exact (hB (fun k => g k ω) k).symm
  have hG : Measurable fun ω k => g k ω := measurable_pi_iff.2 fun k => (hf _).comp A.measurable
  rw [← (measurePreserving_piCongrLeft μ σ).map_eq, Measure.map_map (measurable_pi_iff.2 hf) A.measurable, hAB,
    ← Measure.map_map B.measurable hG, hg,
    (measurePreserving_piCongrLeft ρ σ).map_eq]

/-- `map_adapted_pi_equiv` jointly with a parameter θ that every map reads: the parameter's law times the product
    of the pushforwards. -/
theorem map_prod_adapted_pi {Θ ι : Type*} [MeasurableSpace Θ] [Fintype ι] [DecidableEq ι] {m : ℕ} (σ : Fin m ≃ ι)
    {α β : ι → Type*} [∀ i, MeasurableSpace (α i)] [∀ i, MeasurableSpace (β i)] (ν : Measure Θ) [SigmaFinite ν]
    {μ : ∀ i, Measure (α i)} [∀ i, IsProbabilityMeasure (μ i)] {ρ : ∀ i, Measure (β i)}
    [∀ i, SigmaFinite (ρ i)] {f : ∀ i, Θ → (∀ j, α j) → β i}
    (hf : ∀ i, Measurable fun q : Θ × (∀ j, α j) => f i q.1 q.2)
    (hadapt : ∀ i θ (ω ω' : ∀ j, α j), (∀ j, σ.symm j ≤ σ.symm i → ω j = ω' j) → f i θ ω = f i θ ω')
    (hconst : ∀ i θ (ω : ∀ j, α j), (μ i).map (fun a => f i θ (Function.update ω i a)) = ρ i) :
    (ν.prod (Measure.pi μ)).map (fun q => (q.1, fun i => f i q.1 q.2)) = ν.prod (Measure.pi ρ) := by
  have hF : Measurable fun q : Θ × (∀ j, α j) => (q.1, fun i => f i q.1 q.2) :=
    measurable_fst.prodMk (measurable_pi_iff.2 hf)
  have hθ (θ : Θ) : Measurable fun ω (i : ι) => f i θ ω :=
    measurable_pi_iff.2 fun i => (hf i).comp (measurable_const.prodMk measurable_id)
  refine (Measure.prod_eq fun s t hs ht => ?_).symm
  rw [Measure.map_apply hF (hs.prod ht), Measure.prod_apply (hF (hs.prod ht))]
  have hsec (θ : Θ) : Measure.pi μ (Prod.mk θ ⁻¹' ((fun q : Θ × (∀ j, α j) => (q.1, fun i => f i q.1 q.2)) ⁻¹'
      s ×ˢ t)) = s.indicator (fun _ => Measure.pi ρ t) θ := by
    by_cases hθs : θ ∈ s
    · rw [Set.indicator_of_mem hθs, ← map_adapted_pi_equiv σ (f := fun i => f i θ) (fun i => (hf i).comp (measurable_const.prodMk
        measurable_id)) (hadapt · θ) (hconst · θ), Measure.map_apply (hθ θ) ht]
      congr 1
      ext ω
      simp [hθs]
    · rw [Set.indicator_of_notMem hθs]
      refine measure_mono_null (fun ω hω => hθs ?_) measure_empty
      exact (Set.mem_prod.1 hω).1
  rw [lintegral_congr hsec, lintegral_indicator_const hs, mul_comm]

end TensorEngine.Programs.OuterNG
