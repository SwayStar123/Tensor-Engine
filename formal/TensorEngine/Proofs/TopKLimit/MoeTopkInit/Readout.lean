/- Transfer of the fresh router readout limit to selection events. -/
import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Selection
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Law

open MeasureTheory ProbabilityTheory Filter Topology Set Matrix

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N : ℕ}

private lemma map_input_router (N n : ℕ) :
    (moeLaw N n).map (fun θ => (wU θ, wQ θ)) =
      (Limits.weightLaw n 2).prod (Limits.weightLaw N n) := by
  let τ := (Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod
    ((Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod (Programs.stdPi n))
  have : IsProbabilityMeasure τ := by
    dsimp [τ]
    infer_instance
  let μ := Limits.weightLaw n 2
  let ν := Limits.weightLaw N n
  let h := measurePreserving_prodAssoc μ ν τ
  change (μ.prod (ν.prod τ)).map _ = _
  have hm : Measurable (fun θ : MoeW N n => (wU θ, wQ θ)) := by
    unfold wU wQ
    fun_prop
  rw [← h.map_eq, Measure.map_map hm h.measurable]
  change ((μ.prod ν).prod τ).map Prod.fst = _
  rw [Measure.map_fst_prod, measure_univ, one_smul]

/-- Joint Gaussian limit of all normalized initialization logits. -/
theorem initReadout_inLaw {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) :
    InLawTo (moeLaw N) (fun _ θ => initReadout act xs θ) (gaussField N R) := by
  let H (n : ℕ) (U : Fin n → Fin 2 → ℝ) (b : Fin B) (i : Fin n) :=
    act (∑ l, U i l * xs b l)
  let A (n : ℕ) (U : Fin n → Fin 2 → ℝ) : Matrix (Fin N × Fin B) (Fin N × Fin n) ℝ :=
    Blocks.bdMat (fun b i => H n U b i / Real.sqrt n)
  have hac := hact.continuous
  have hA n : Measurable (A n) := by
    refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
    by_cases hij : i.1 = j.1 <;> simp only [A, Blocks.bdMat, hij, if_true, if_false]
    · unfold H
      fun_prop
    · exact measurable_const
  let K : Matrix (Fin N × Fin B) (Fin N × Fin B) ℝ := Blocks.kronK (streamKer act xs)
  have hAg (n : ℕ) (U : Fin n → Fin 2 → ℝ) (b b' : Fin B) :
      ∑ i, H n U b i / Real.sqrt n * (H n U b' i / Real.sqrt n) =
        (1 / (n : ℝ)) * ∑ i, H n U b i * H n U b' i := by
    simp_rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n), ← Finset.sum_div]
    ring
  have hcov (i j : Fin N × Fin B) :
      Programs.CvP (fun n => Limits.weightLaw n 2)
        (fun n U => (A n U * (A n U).transpose) i j) (K i j) := by
    by_cases hij : i.1 = j.1
    · rw [show K i j = streamKer act xs i.2 j.2 from if_pos hij]
      refine Programs.CvP.congr (fun n U => ?_) (streamGram_input_inProb hact xs i.2 j.2)
      change (1 / (n : ℝ)) * ∑ i', H n U i.2 i' * H n U j.2 i' = _
      simp only [A, Blocks.bdMat_gram, if_pos hij]
      exact (hAg n U i.2 j.2).symm
    · rw [show K i j = 0 from if_neg hij]
      refine Programs.CvP.congr (fun n U => ?_) (Programs.CvP.const 0)
      simp [A, K, Blocks.bdMat_gram, Blocks.kronK, hij]
  let nest (z : Fin N × Fin B → ℝ) (e : Fin N) (b : Fin B) := z (e, b)
  have hnest : Continuous nest := by
    unfold nest
    fun_prop
  have hraw := (CLT.gaussian_matrix_clt (fun n => Limits.weightLaw n 2) A hA K hcov).continuous_comp hnest
  let D : Matrix (Fin N × Fin B) (Fin N × Fin B) ℝ := Blocks.bdMat R
  have hD : D * D.transpose = K := by
    ext i j
    simp [D, K, Blocks.bdMat_gram, Blocks.kronK, hR]
  have hlim : (multivariateGaussian 0 K).map (nest ∘ WithLp.ofLp) = gaussField N R := by
    rw [← hD, ← Blocks.rows_gauss, ← Blocks.stdG_map_toLp]
    rw [Measure.map_map ((Blocks.matCLM D).continuous.measurable) (by fun_prop),
      Measure.map_map (hnest.measurable.comp (by fun_prop))
        (((Blocks.matCLM D).continuous.measurable).comp (by fun_prop))]
    unfold gaussField
    congr 1
    funext z e b
    exact Blocks.bdMat_mulVec (ι := Fin N) R z (e, b)
  have hmeas (n : ℕ) : AEMeasurable (initReadout act xs : MoeW N n → _) (moeLaw N n) :=
    Measurable.aemeasurable (by
      unfold initReadout wQ moeH moeH1 Ops.linear wU
      simp only [Ops.dot_eq, mul_one]
      fun_prop)
  apply (inLaw_iff_probabilityLaws_tendsto hmeas).2
  have ht := hraw.tendsto
  rw [show (⟨(multivariateGaussian 0 K).map (nest ∘ WithLp.ofLp), inferInstance⟩ :
    ProbabilityMeasure _) = ⟨gaussField N R, inferInstance⟩ from Subtype.ext hlim] at ht
  refine ht.congr fun n => Subtype.ext ?_
  let unflat (q : Fin N × Fin n → ℝ) (e : Fin N) (i : Fin n) := q (e, i)
  have hu : Measurable unflat := by
    unfold unflat
    fun_prop
  let read (p : (Fin n → Fin 2 → ℝ) × (Fin N → Fin n → ℝ)) (e : Fin N) (b : Fin B) :=
    (1 / Real.sqrt n) * ∑ i, p.2 e i * H n p.1 b i
  have hr : Measurable read := by
    unfold read H
    fun_prop
  have hp : Measurable (fun θ : MoeW N n => (wU θ, wQ θ)) := by
    unfold wU wQ
    fun_prop
  have hread : initReadout act xs = read ∘ fun θ : MoeW N n => (wU θ, wQ θ) := by
    funext θ e b
    simp [read, H, initReadout, moeH, moeH1, Ops.linear]
  change ((Limits.weightLaw n 2).prod (Programs.stdG (Fin N × Fin n))).map
    (nest ∘ fun p => A n p.1 *ᵥ p.2) = (moeLaw N n).map (initReadout act xs)
  have hprod :
      ((Limits.weightLaw n 2).prod (Programs.stdG (Fin N × Fin n))).map (Prod.map id unflat) =
        (Limits.weightLaw n 2).prod (Limits.weightLaw N n) := by
    rw [← Measure.map_prod_map _ _ measurable_id hu, Measure.map_id, Blocks.stdG_nested]
  rw [hread, ← Measure.map_map hr hp, map_input_router, ← hprod,
    Measure.map_map hr (measurable_id.prodMap hu)]
  congr 1
  funext p e b
  simp only [A, nest, Function.comp_apply, Blocks.bdMat_mulVec, read, Prod.map_apply,
    unflat, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  change H n p.1 b i / Real.sqrt n * p.2 (e, i) =
    (1 / Real.sqrt n) * (p.2 (e, i) * H n p.1 b i)
  ring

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
  have ht := (inLaw_iff_probabilityLaws_tendsto hG.1).1 hG
  have hp := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' ht hnull
  refine hp.congr' ?_
  filter_upwards [hcR, eventually_gt_atTop 0] with n hc hn
  change (moeLaw N n).map (initReadout act xs) A = _
  rw [Measure.map_apply_of_aemeasurable (hG.1 n) hA]
  congr 1
  ext θ
  simp only [mem_preimage, A, mem_setOf_eq, moeSel_eq_initReadout hφ k hc xs θ hn]

end TensorEngine.TopKLimit
