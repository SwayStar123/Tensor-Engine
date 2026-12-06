/- Transfer of the fresh router readout limit to selection events. -/
import TensorEngine.Proofs.TopKLimit.FreshReadoutClt
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Law
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Selection
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Stream

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N : ℕ}

private lemma map_input_router (N n : ℕ) :
    (moeLaw N n).map (fun θ => (wU θ, wQ θ)) =
      (Limits.weightLaw n 2).prod (Limits.weightLaw N n) := by
  exact ((MeasurePreserving.id (Limits.weightLaw n 2)).prod measurePreserving_fst).map_eq

/-- Joint Gaussian limit of all normalized initialization logits. -/
theorem initReadout_inLaw {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) :
    InLawTo (moeLaw N) (fun _ θ => initReadout act xs θ) (gaussField N R) := by
  let H (n : ℕ) (U : Fin n → Fin 2 → ℝ) (b : Fin B) (i : Fin n) :=
    act (∑ l, U i l * xs b l)
  have hac := hact.continuous
  have hHm (n : ℕ) : Measurable (H n) := by
    unfold H
    fun_prop
  let read (n : ℕ) (p : (Fin n → Fin 2 → ℝ) × (Fin N → Fin n → ℝ)) (e : Fin N) (b : Fin B) :=
    (1 / Real.sqrt n) * ∑ i, p.2 e i * H n p.1 b i
  have hr (n : ℕ) : Measurable (read n) := by
    unfold read H
    fun_prop
  let y : Fin 1 → ℝ := 0
  have hy : InLawTo (fun n => Limits.weightLaw n 2) (fun _ _ => y) (Measure.dirac y) := by
    refine ⟨fun _ => aemeasurable_const, fun g _ _ => ?_⟩
    simp
  have hjoint := fresh_readout_clt_identity_holds (N := N) (fun n => Limits.weightLaw n 2)
    H hHm (streamKer act xs) R hR (streamGram_input_inProb hact xs) _ _ hy
  change InLawTo _ (fun n p => (read n p, y)) _ at hjoint
  have h := hjoint.comp_ae_continuous measurable_fst
    (ae_of_all _ fun _ => continuous_fst.continuousAt)
  rw [Measure.map_fst_prod, measure_univ, one_smul] at h
  change InLawTo _ read (gaussField N R) at h
  let pair (n : ℕ) (θ : MoeW N n) := (wU θ, wQ θ)
  have hp (n : ℕ) : Measurable (pair n) := by
    unfold pair wU wQ
    fun_prop
  have he (n : ℕ) : initReadout act xs = read n ∘ pair n := by
    funext θ e b
    simp [initReadout, read, pair, H, moeH, moeH1, Ops.linear]
  constructor
  · intro n
    change AEMeasurable (initReadout act xs) (moeLaw N n)
    rw [he n]
    exact ((hr n).comp (hp n)).aemeasurable
  · intro g hg hg_bdd
    have htest (n : ℕ) :
        (∫ θ, g (initReadout act xs θ) ∂moeLaw N n) =
          ∫ p, g (read n p) ∂(Limits.weightLaw n 2).prod (Limits.weightLaw N n) := by
      rw [he n, ← map_input_router N n]
      exact (integral_map (hp n).aemeasurable (hg.measurable.comp (hr n)).aestronglyMeasurable).symm
    simpa only [htest] using h.2 g hg hg_bdd

/-- Portmanteau transfers the tie-free Gaussian limit to each batch selection event. -/
theorem initSelection_tendsto {act φ : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (hφ : StrictMono φ) (k : ℕ) (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l)
    (hpos : ∀ b, 0 < streamKer act xs b b)
    (cR : ℕ → ℝ) (hcR : ∀ᶠ n in atTop, 0 < cR n) (sel : Fin B → Finset (Fin N)) :
    Tendsto (fun n => moeLaw N n {θ | ∀ b, moeSel act φ k (cR n) none θ (xs b) = sel b})
      atTop (𝓝 (gaussField N R {G | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b})) := by
  let A := {G : Fin N → Fin B → ℝ | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b}
  have hA : MeasurableSet A := by
    have hAe : A = ⋂ b, (fun (G : Fin N → Fin B → ℝ) e => G e b) ⁻¹'
        {s | Ops.routeSel s k none = sel b} := by ext G; simp [A]
    rw [hAe]
    exact MeasurableSet.iInter fun b => (measurableSet_routeSel_eq k (sel b)).preimage (by fun_prop)
  have htie := gaussField_ae_tieFree (N := N) R (fun b => hR b b ▸ hpos b)
  have hnull : gaussField N R (frontier A) = 0 :=
    measure_mono_null (frontier_selection_subset k sel) (ae_iff.mp htie)
  have hG := initReadout_inLaw (N := N) hact xs R hR
  have ht := (inLawTo_iff_tendstoInDistribution.1 hG).tendsto
  have hp := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' ht
    (by simpa only [ProbabilityMeasure.coe_mk, Measure.map_id] using hnull)
  simp only [ProbabilityMeasure.coe_mk, Measure.map_id] at hp
  refine hp.congr' ?_
  filter_upwards [hcR, eventually_gt_atTop 0] with n hc hn
  change (moeLaw N n).map (initReadout act xs) A = _
  rw [Measure.map_apply_of_aemeasurable (hG.1 n) hA]
  congr 1
  ext θ
  simp only [mem_preimage, A, mem_setOf_eq, moeSel_eq_initReadout hφ k hc xs θ hn]

end TensorEngine.TopKLimit
