/- Theorem T's glued coupling without measurable selection (Part I §8): near-optimal S-couplings at countably many
   x⁰-cell representatives, lifted to matrix couplings (`exists_matsCoupling_lt`) and glued over x⁰ by a countable
   kernel (`exists_cell_coupling`). -/
import TensorEngine.Proofs.Programs.OuterNG.General.Perturb
import TensorEngine.Proofs.Programs.OuterNG.Gluing

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ}

/-- A strict bound on the conditional tensor `W_p` of `S(x⁰, W)` and `S(x⁰, G)` gives a coupling of the matrix laws
    with `L^p` cost of `traceDistance (S(x⁰, W)) (S(x⁰, G))` below the same bound. -/
theorem exists_matsCoupling_lt (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M) {p : ℝ}
    (hp : 0 < p) {n : ℕ} (x₀ : Fin n → Fin V → ℝ) {b : ℝ≥0∞}
    (h : tensorWasserstein p ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
      ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) < b) :
    ∃ Γ : Measure ((Idx M n → ℝ) × (Idx M n → ℝ)), Γ.fst = Univ.prodLaw (E.law n) ∧ Γ.snd = matsLaw M n ∧
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (x₀, z.1)) (matMulOutputs P K c (x₀, z.2)))
        (ENNReal.ofReal p) Γ < b := by
  have : IsProbabilityMeasure (matsLaw M n) := by
    unfold matsLaw
    infer_instance
  have : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
    unfold Univ.prodLaw
    infer_instance
  have hS : Measurable fun W : Idx M n → ℝ => matMulOutputs P K c (x₀, W) :=
    (measurable_matMulOutputs P K c n).comp (measurable_const.prodMk measurable_id)
  have hflat : Measurable (scaledFlat (n := n) (k := K)) :=
    measurable_pi_iff.2 fun j => ((measurable_pi_apply _).comp (measurable_pi_apply _)).div_const _
  have hf : Measurable (scaledFlat ∘ fun W : Idx M n → ℝ => matMulOutputs P K c (x₀, W)) := hflat.comp hS
  unfold tensorWasserstein wasserstein at h
  rw [Measure.map_map (μ := Univ.prodLaw (E.law n)) hflat hS,
    Measure.map_map (μ := matsLaw M n) hflat hS] at h
  rw [iInf_lt_iff] at h
  obtain ⟨γ, h⟩ := h
  rw [iInf_lt_iff] at h
  obtain ⟨h₁, h⟩ := h
  rw [iInf_lt_iff] at h
  obtain ⟨h₂, hcost⟩ := h
  obtain ⟨Γ, hΓ₁, hΓ₂, hΓmap⟩ := exists_lift_coupling hf hf h₁ h₂
  have htd : Measurable fun z : (Idx M n → ℝ) × (Idx M n → ℝ) =>
      traceDistance (matMulOutputs P K c (x₀, z.1)) (matMulOutputs P K c (x₀, z.2)) :=
    measurable_traceDistance.comp (hS.prodMap hS)
  have hnorm : eLpNorm (fun z => traceDistance (matMulOutputs P K c (x₀, z.1)) (matMulOutputs P K c (x₀, z.2)))
      (ENNReal.ofReal p) Γ = (∫⁻ z, rowDistance z.1 z.2 ^ p ∂γ) ^ (1 / p) := by
    rw [← hΓmap, lintegral_map (measurable_rowDistance.pow_const p) (hf.prodMap hf),
      eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hp).ne' ENNReal.ofReal_ne_top
        htd.aestronglyMeasurable, ENNReal.toReal_ofReal hp.le]
    congr 1
    refine lintegral_congr fun z => ?_
    rw [Prod.map_fst, Prod.map_snd]
    change ‖traceDistance (matMulOutputs P K c (x₀, z.1)) (matMulOutputs P K c (x₀, z.2))‖ₑ ^ p =
      rowDistance (scaledFlat (matMulOutputs P K c (x₀, z.1)))
        (scaledFlat (matMulOutputs P K c (x₀, z.2))) ^ p
    rw [rowDistance_scaledFlat, Real.enorm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
  exact ⟨Γ, hΓ₁, hΓ₂, hnorm.trans_lt hcost⟩

/-- **Cell gluing** at one width: a coupling of `(x⁰, W, G)` with the Setup 2.6.4 and Setup 2.6.3 draws as marginals
    and a measurable `η`-close representative map `r` keeping points off `B` off `B`, such that a strict conditional
    bound `b` off `B` bounds the `L^p` cost at the representatives off `B` by `b`. -/
theorem exists_cell_coupling (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M) {p : ℝ}
    (hp : 0 < p) (n : ℕ) (B : Set (Fin n → Fin V → ℝ)) {η : ℝ} (hη : 0 < η) (b : ℝ≥0∞) :
    ∃ (π : Measure ((Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ)))
      (r : (Fin n → Fin V → ℝ) → (Fin n → Fin V → ℝ)),
      IsProbabilityMeasure π ∧ Measurable r ∧ (∀ x, ‖x - r x‖ ≤ η) ∧ (∀ x ∉ B, r x ∉ B) ∧
      π.map (fun z => (z.1, z.2.1)) = drawLaw E V n ∧ π.map (fun z => (z.1, z.2.2)) = primitiveLaw M V n ∧
      ((∀ x₀ ∉ B, tensorWasserstein p ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
          ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) < b) →
        ∫⁻ z in Prod.fst ⁻¹' Bᶜ, ENNReal.ofReal (traceDistance (matMulOutputs P K c (r z.1, z.2.1))
          (matMulOutputs P K c (r z.1, z.2.2))) ^ p ∂π ≤ b ^ p) := by
  classical
  have : IsProbabilityMeasure (matsLaw M n) := by
    unfold matsLaw
    infer_instance
  have : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
    unfold Univ.prodLaw
    infer_instance
  -- Partition `x⁰` into countable `η`-grid cells and pick one representative per cell, preferring points off `B`.
  let idx : (Fin n → Fin V → ℝ) → Fin n → Fin V → ℤ := fun x α v => ⌊x α v / η⌋
  have hfloor : Measurable (Int.floor : ℝ → ℤ) := by
    refine measurable_to_countable' fun m => ?_
    rw [Int.preimage_floor_singleton]
    exact measurableSet_Ico
  have hidx : Measurable idx :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun v =>
      hfloor.comp (((measurable_pi_apply v).comp (measurable_pi_apply α)).div_const η)
  let rep (k : Fin n → Fin V → ℤ) : Fin n → Fin V → ℝ :=
    if h₁ : ∃ y, idx y = k ∧ y ∉ B then h₁.choose
    else if h₂ : ∃ y, idx y = k then h₂.choose
    else 0
  let r : (Fin n → Fin V → ℝ) → (Fin n → Fin V → ℝ) := fun x => rep (idx x)
  have hr : Measurable r := (measurable_of_countable rep).comp hidx
  have hidx_r (x : Fin n → Fin V → ℝ) : idx (r x) = idx x := by
    dsimp only [r, rep]
    split_ifs with h₁ h₂
    · exact h₁.choose_spec.1
    · exact h₂.choose_spec
    · exact absurd ⟨x, rfl⟩ h₂
  have hr_dist (x : Fin n → Fin V → ℝ) : ‖x - r x‖ ≤ η := by
    refine (pi_norm_le_iff_of_nonneg hη.le).2 fun α => (pi_norm_le_iff_of_nonneg hη.le).2 fun v => ?_
    change ‖x α v - r x α v‖ ≤ η
    rw [Real.norm_eq_abs]
    have hfl : ⌊x α v / η⌋ = ⌊r x α v / η⌋ := (congrFun (congrFun (hidx_r x) α) v).symm
    have hlt : |x α v / η - r x α v / η| < 1 := Int.abs_sub_lt_one_of_floor_eq_floor hfl
    rw [← sub_div, abs_div, abs_of_pos hη, div_lt_iff₀ hη, one_mul] at hlt
    exact hlt.le
  have hrB (x : Fin n → Fin V → ℝ) (hx : x ∉ B) : r x ∉ B := by
    have h₁ : ∃ y, idx y = idx x ∧ y ∉ B := ⟨x, rfl, hx⟩
    dsimp only [r, rep]
    rw [dif_pos h₁]
    exact h₁.choose_spec.2
  -- Per-cell matrix coupling: lifted near-optimal coupling when `W_p < b` at `rep k`, independent otherwise.
  let cond (k : Fin n → Fin V → ℤ) : Prop :=
    tensorWasserstein p ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (rep k, W))
      ((matsLaw M n).map fun G => matMulOutputs P K c (rep k, G)) < b
  let Γ (k : Fin n → Fin V → ℤ) : Measure ((Idx M n → ℝ) × (Idx M n → ℝ)) :=
    if hk : cond k then (exists_matsCoupling_lt P K c E hp (rep k) hk).choose
    else (Univ.prodLaw (E.law n)).prod (matsLaw M n)
  have hΓ₁ (k : Fin n → Fin V → ℤ) : (Γ k).fst = Univ.prodLaw (E.law n) := by
    dsimp only [Γ]
    split_ifs with hk
    · exact (exists_matsCoupling_lt P K c E hp (rep k) hk).choose_spec.1
    · exact Measure.fst_prod
  have hΓ₂ (k : Fin n → Fin V → ℤ) : (Γ k).snd = matsLaw M n := by
    dsimp only [Γ]
    split_ifs with hk
    · exact (exists_matsCoupling_lt P K c E hp (rep k) hk).choose_spec.2.1
    · exact Measure.snd_prod
  have hΓprob (k : Fin n → Fin V → ℤ) : IsProbabilityMeasure (Γ k) :=
    ⟨by rw [← Measure.fst_univ, hΓ₁ k, measure_univ]⟩
  have hΓcost (k : Fin n → Fin V → ℤ) (hk : cond k) :
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (rep k, z.1)) (matMulOutputs P K c (rep k, z.2)))
        (ENNReal.ofReal p) (Γ k) < b := by
    dsimp only [Γ]
    rw [dif_pos hk]
    exact (exists_matsCoupling_lt P K c E hp (rep k) hk).choose_spec.2.2
  -- Glue over `x⁰` through the countable-domain kernel `idx ↦ Γ (idx x)`.
  let μ₀ : Measure (Fin n → Fin V → ℝ) := Measure.pi fun _ : Fin n => stdPi V
  have : IsProbabilityMeasure μ₀ := by
    dsimp only [μ₀]
    infer_instance
  let κ : Kernel (Fin n → Fin V → ℝ) ((Idx M n → ℝ) × (Idx M n → ℝ)) :=
    (Kernel.ofFunOfCountable Γ).comap idx hidx
  have hκ_apply (x : Fin n → Fin V → ℝ) : κ x = Γ (idx x) := rfl
  have : IsMarkovKernel κ := ⟨fun x => hΓprob (idx x)⟩
  let π : Measure ((Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ)) := μ₀ ⊗ₘ κ
  have hπprob : IsProbabilityMeasure π := by
    dsimp only [π]
    infer_instance
  have hmarg₁ : π.map (fun z => (z.1, z.2.1)) = drawLaw E V n := by
    have hm : Measurable fun z : (Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ) => (z.1, z.2.1) :=
      measurable_fst.prodMk (measurable_fst.comp measurable_snd)
    have hdraw : drawLaw E V n = μ₀.prod (Univ.prodLaw (E.law n)) := rfl
    ext s hs
    rw [Measure.map_apply hm hs, hdraw]
    dsimp only [π]
    rw [Measure.compProd_apply (hm hs), Measure.prod_apply hs]
    refine lintegral_congr fun x => ?_
    have hpre : Prod.mk x ⁻¹' ((fun z : (Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ) => (z.1, z.2.1)) ⁻¹' s) =
        Prod.fst ⁻¹' (Prod.mk x ⁻¹' s) := rfl
    rw [hpre, hκ_apply, ← Measure.fst_apply (measurable_prodMk_left (x := x) hs), hΓ₁ (idx x)]
  have hmarg₂ : π.map (fun z => (z.1, z.2.2)) = primitiveLaw M V n := by
    have hm : Measurable fun z : (Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ) => (z.1, z.2.2) :=
      measurable_fst.prodMk (measurable_snd.comp measurable_snd)
    have hprim : primitiveLaw M V n = μ₀.prod (matsLaw M n) := rfl
    ext s hs
    rw [Measure.map_apply hm hs, hprim]
    dsimp only [π]
    rw [Measure.compProd_apply (hm hs), Measure.prod_apply hs]
    refine lintegral_congr fun x => ?_
    have hpre : Prod.mk x ⁻¹' ((fun z : (Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ) => (z.1, z.2.2)) ⁻¹' s) =
        Prod.snd ⁻¹' (Prod.mk x ⁻¹' s) := rfl
    rw [hpre, hκ_apply, ← Measure.snd_apply (measurable_prodMk_left (x := x) hs), hΓ₂ (idx x)]
  refine ⟨π, r, hπprob, hr, hr_dist, hrB, hmarg₁, hmarg₂, fun hbound => ?_⟩
  -- Enlarge `Bᶜ` to the measurable cell union `G` where the chosen branch is active.
  let G : Set (Fin n → Fin V → ℝ) := idx ⁻¹' {k | ∃ y, idx y = k ∧ y ∉ B}
  have hGmeas : MeasurableSet G := hidx (Set.to_countable {k : Fin n → Fin V → ℤ | ∃ y, idx y = k ∧ y ∉ B}).measurableSet
  have hsub : (Prod.fst ⁻¹' Bᶜ : Set ((Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ))) ⊆
      G ×ˢ Set.univ := fun z hz => ⟨⟨z.1, rfl, hz⟩, trivial⟩
  let F (z : (Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ)) : ℝ≥0∞ :=
    ENNReal.ofReal (traceDistance (matMulOutputs P K c (r z.1, z.2.1))
      (matMulOutputs P K c (r z.1, z.2.2))) ^ p
  have hF : Measurable F :=
    ((measurable_traceDistance.comp
      (((measurable_matMulOutputs P K c n).comp
          ((hr.comp measurable_fst).prodMk (measurable_fst.comp measurable_snd))).prodMk
        ((measurable_matMulOutputs P K c n).comp
          ((hr.comp measurable_fst).prodMk (measurable_snd.comp measurable_snd))))).ennreal_ofReal).pow_const p
  have hinner (x : Fin n → Fin V → ℝ) (hx : x ∈ G) : ∫⁻ w, F (x, w) ∂κ x ≤ b ^ p := by
    have hrGx : r x ∉ B := by
      have h₁ : ∃ y, idx y = idx x ∧ y ∉ B := hx
      dsimp only [r, rep]
      rw [dif_pos h₁]
      exact h₁.choose_spec.2
    have hcond : cond (idx x) := hbound (r x) hrGx
    have hlt : eLpNorm (fun w => traceDistance (matMulOutputs P K c (r x, w.1)) (matMulOutputs P K c (r x, w.2)))
        (ENNReal.ofReal p) (κ x) < b := by
      rw [hκ_apply]
      exact hΓcost (idx x) hcond
    have hSx : Measurable fun W : Idx M n → ℝ => matMulOutputs P K c (r x, W) :=
      (measurable_matMulOutputs P K c n).comp (measurable_const.prodMk measurable_id)
    have hg : Measurable fun w : (Idx M n → ℝ) × (Idx M n → ℝ) =>
        traceDistance (matMulOutputs P K c (r x, w.1)) (matMulOutputs P K c (r x, w.2)) :=
      measurable_traceDistance.comp (hSx.prodMap hSx)
    have hnorm : (∫⁻ w, F (x, w) ∂κ x) ^ (1 / p) =
        eLpNorm (fun w => traceDistance (matMulOutputs P K c (r x, w.1)) (matMulOutputs P K c (r x, w.2)))
          (ENNReal.ofReal p) (κ x) := by
      rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hp).ne' ENNReal.ofReal_ne_top
        hg.aestronglyMeasurable, ENNReal.toReal_ofReal hp.le]
      congr 1
      refine lintegral_congr fun w => ?_
      dsimp only [F]
      rw [Real.enorm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
    have hlt' : (∫⁻ w, F (x, w) ∂κ x) ^ (1 / p) < b := hnorm.trans_lt hlt
    calc ∫⁻ w, F (x, w) ∂κ x
        = ((∫⁻ w, F (x, w) ∂κ x) ^ (1 / p)) ^ p := by
          rw [← ENNReal.rpow_mul, one_div_mul_cancel hp.ne', ENNReal.rpow_one]
      _ ≤ b ^ p := ENNReal.rpow_le_rpow hlt'.le hp.le
  calc ∫⁻ z in Prod.fst ⁻¹' Bᶜ, F z ∂π
      ≤ ∫⁻ z in G ×ˢ Set.univ, F z ∂π := lintegral_mono_set hsub
    _ = ∫⁻ x in G, ∫⁻ w in Set.univ, F (x, w) ∂κ x ∂μ₀ :=
        Measure.setLIntegral_compProd hF hGmeas MeasurableSet.univ
    _ = ∫⁻ x in G, ∫⁻ w, F (x, w) ∂κ x ∂μ₀ := by simp only [Measure.restrict_univ]
    _ ≤ ∫⁻ _x in G, b ^ p ∂μ₀ := setLIntegral_mono' hGmeas hinner
    _ = b ^ p * μ₀ G := setLIntegral_const G (b ^ p)
    _ ≤ b ^ p * 1 := mul_le_mul' le_rfl prob_le_one
    _ = b ^ p := mul_one _

end TensorEngine.Programs.OuterNG
