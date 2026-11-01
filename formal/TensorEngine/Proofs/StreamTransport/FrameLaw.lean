/- Init-transport item 1 (moving frame) of `docs/research/normalized_stream.md`, independence: a change of frame
   driven by the past keeps i.i.d. inputs i.i.d. when each frame keeps the input law (here: the block weights,
   reframed by the moving frame). -/
import TensorEngine.Proofs.StreamTransport.IndepProduct
import Mathlib.Probability.IdentDistrib

open MeasureTheory ProbabilityTheory

namespace TensorEngine.StreamTransport

variable {Ω 𝒮 𝒲 : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} [MeasurableSpace 𝒮] [MeasurableSpace 𝒲]

/-- The states `s_(j+1) = τ s_j W_j` from `s_0`. -/
def chainState (s0 : 𝒮) (τ : 𝒮 → 𝒲 → 𝒮) (W : ℕ → Ω → 𝒲) : ℕ → Ω → 𝒮
  | 0 => fun _ => s0
  | j + 1 => fun ω => τ (chainState s0 τ W j ω) (W j ω)

lemma measurable_chainState {s0 : 𝒮} {τ : 𝒮 → 𝒲 → 𝒮} (hτ : Measurable (Function.uncurry τ)) {W : ℕ → Ω → 𝒲}
    (j : ℕ) : Measurable[window W 0 j] (chainState s0 τ W j) := by
  induction j with
  | zero => exact measurable_const
  | succ j ih =>
    let := window W 0 (j + 1)
    exact hτ.comp ((ih.mono (window_mono le_rfl (Nat.le_succ j)) le_rfl).prodMk
      (measurable_window (Nat.zero_le j) (Nat.lt_succ_self j)))

/-- One step: if `X` is independent of `𝓕`, `S` is `𝓕`-measurable with values in `T`, and each `Φ s` (`s ∈ T`) keeps
the law of `X`, then `Φ S X` is independent of `𝓕` with the law of `X`. -/
lemma measure_inter_reframe {𝓕 m0 : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ] (h𝓕 : 𝓕 ≤ m0)
    {X : Ω → 𝒲} (hX : Measurable X) (hind : Indep 𝓕 (MeasurableSpace.comap X inferInstance) μ) {S : Ω → 𝒮}
    (hS : Measurable[𝓕] S) {Φ : 𝒮 → 𝒲 → 𝒲} (hΦ : Measurable (Function.uncurry Φ)) {T : Set 𝒮}
    (hST : ∀ ω, S ω ∈ T) (hinv : ∀ s ∈ T, (μ.map X).map (Φ s) = μ.map X) {C : Set Ω}
    (hC : MeasurableSet[𝓕] C) {B : Set 𝒲} (hB : MeasurableSet B) :
    μ (C ∩ (fun ω => Φ (S ω) (X ω)) ⁻¹' B) = μ C * μ (X ⁻¹' B) := by
  let Y : Ω → 𝒮 × Prop := fun ω => (S ω, ω ∈ C)
  have hY𝓕 : Measurable[𝓕] Y := by
    let := 𝓕
    exact hS.prodMk hC.mem
  have hY : Measurable Y := hY𝓕.mono h𝓕 le_rfl
  have hYX : IndepFun Y X μ := by
    rw [IndepFun_iff_Indep]
    exact indep_of_indep_of_le_left hind hY𝓕.comap_le
  have hlaw := (indepFun_iff_map_prod_eq_prod_map_map hY.aemeasurable hX.aemeasurable).1 hYX
  let s : Set ((𝒮 × Prop) × 𝒲) := {p | p.1.2 ∧ Φ p.1.1 p.2 ∈ B}
  have hs : MeasurableSet s := measurableSet_setOfPred.2 <|
    (measurable_snd.comp measurable_fst).and (hB.mem.comp (hΦ.comp ((measurable_fst.comp measurable_fst).prodMk
      measurable_snd)))
  have hΦs : ∀ t, Measurable (Φ t) := fun t => hΦ.comp measurable_prodMk_left
  have hpre : C ∩ (fun ω => Φ (S ω) (X ω)) ⁻¹' B = (fun ω => (Y ω, X ω)) ⁻¹' s := rfl
  rw [hpre, ← Measure.map_apply (hY.prodMk hX) hs, hlaw, Measure.prod_apply hs,
    lintegral_map (measurable_measure_prodMk_left hs) hY]
  have hpt : ∀ ω, (μ.map X) (Prod.mk (Y ω) ⁻¹' s) = C.indicator (fun _ => μ (X ⁻¹' B)) ω := by
    intro ω
    by_cases hω : ω ∈ C
    · have hset : Prod.mk (Y ω) ⁻¹' s = Φ (S ω) ⁻¹' B := by
        ext x
        simp [Y, s, hω]
      rw [hset, Set.indicator_of_mem hω, ← Measure.map_apply (hΦs _) hB, hinv _ (hST ω),
        Measure.map_apply hX hB]
    · have hset : Prod.mk (Y ω) ⁻¹' s = ∅ := by
        ext x
        simp [Y, s, hω]
      rw [hset, Set.indicator_of_notMem hω, measure_empty]
  simp_rw [hpt]
  rw [lintegral_indicator_const (h𝓕 _ hC), mul_comm]

/-- **Reframing keeps i.i.d. inputs i.i.d. (init-transport item 1, independence).** Let `W_j` be i.i.d., `s_j` the
states `s_(j+1) = τ s_j W_j` from `s_0`, kept in a set `T`, and let `Φ s` keep the law of `W_0` for every `s ∈ T`.
Then the reframed inputs `Φ s_j W_j` are i.i.d. with the law of `W_0`. -/
theorem iIndepFun_reframe [IsProbabilityMeasure μ] {W : ℕ → Ω → 𝒲} (hW : ∀ j, Measurable (W j))
    (hind : iIndepFun W μ) (hid : ∀ j, IdentDistrib (W j) (W 0) μ μ) {s0 : 𝒮} {τ : 𝒮 → 𝒲 → 𝒮}
    (hτ : Measurable (Function.uncurry τ)) {Φ : 𝒮 → 𝒲 → 𝒲} (hΦ : Measurable (Function.uncurry Φ)) {T : Set 𝒮}
    (hs0 : s0 ∈ T) (hτT : ∀ s ∈ T, ∀ w, τ s w ∈ T) (hinv : ∀ s ∈ T, (μ.map (W 0)).map (Φ s) = μ.map (W 0)) :
    iIndepFun (fun j ω => Φ (chainState s0 τ W j ω) (W j ω)) μ ∧
      ∀ j, IdentDistrib (fun ω => Φ (chainState s0 τ W j ω) (W j ω)) (W 0) μ μ := by
  set W' := fun j ω => Φ (chainState s0 τ W j ω) (W j ω)
  have hT : ∀ j ω, chainState s0 τ W j ω ∈ T := by
    intro j
    induction j with
    | zero => exact fun _ => hs0
    | succ j ih => exact fun ω => hτT _ (ih ω) _
  have hmap : ∀ j, μ.map (W j) = μ.map (W 0) := fun j => (hid j).map_eq
  have hW'win : ∀ i n, i < n → Measurable[window W 0 n] (W' i) := fun i n hin => by
    let := window W 0 n
    exact hΦ.comp (((measurable_chainState hτ i).mono (window_mono le_rfl hin.le) le_rfl).prodMk
      (measurable_window (Nat.zero_le i) hin))
  have hW' : ∀ i, Measurable (W' i) := fun i =>
    (hW'win i (i + 1) (Nat.lt_succ_self i)).mono (window_le hW 0 (i + 1)) le_rfl
  have step : ∀ n (C : Set Ω), MeasurableSet[window W 0 n] C → ∀ B, MeasurableSet B →
      μ (C ∩ W' n ⁻¹' B) = μ C * μ.map (W 0) B := fun n C hC B hB => by
    have hindn : Indep (window W 0 n) (MeasurableSpace.comap (W n) inferInstance) μ :=
      indep_of_indep_of_le_right (indep_window_of_le (d := n + 1) hW hind le_rfl)
        (measurable_window le_rfl (Nat.lt_succ_self n)).comap_le
    rw [measure_inter_reframe (window_le hW 0 n) (hW n) hindn (measurable_chainState hτ n) hΦ (hT n)
      (fun s hs => by rw [hmap n]; exact hinv s hs) hC hB, ← Measure.map_apply (hW n) hB, hmap n]
  have hlaw : ∀ j, IdentDistrib (W' j) (W 0) μ μ := fun j =>
    ⟨(hW' j).aemeasurable, (hW 0).aemeasurable, Measure.ext fun B hB => by
      rw [Measure.map_apply (hW' j) hB]
      simpa using step j Set.univ MeasurableSet.univ B hB⟩
  refine ⟨?_, hlaw⟩
  have hprod : ∀ (B : ℕ → Set 𝒲), (∀ i, MeasurableSet (B i)) → ∀ n,
      μ (⋂ i ∈ Finset.range n, W' i ⁻¹' B i) = ∏ i ∈ Finset.range n, μ.map (W 0) (B i) := by
    intro B hB n
    induction n with
    | zero => simp
    | succ n ih =>
      have hC : MeasurableSet[window W 0 n] (⋂ i ∈ Finset.range n, W' i ⁻¹' B i) :=
        Finset.measurableSet_biInter _ fun i hi => hW'win i n (Finset.mem_range.1 hi) (hB i)
      rw [Finset.range_add_one, Finset.set_biInter_insert, Set.inter_comm, step n _ hC (B n) (hB n), ih,
        Finset.prod_insert Finset.notMem_range_self, mul_comm]
  rw [iIndepFun_iff_measure_inter_preimage_eq_mul]
  intro S sets hsets
  classical
  let B : ℕ → Set 𝒲 := fun i => if i ∈ S then sets i else Set.univ
  have hB : ∀ i, MeasurableSet (B i) := fun i => by
    by_cases h : i ∈ S
    · simpa [B, h] using hsets i h
    · simp [B, h]
  have hSn : S ⊆ Finset.range (S.sup id + 1) := fun i hi =>
    Finset.mem_range.2 (Nat.lt_succ_of_le (Finset.le_sup (f := id) hi))
  have hinter : ⋂ i ∈ S, W' i ⁻¹' sets i = ⋂ i ∈ Finset.range (S.sup id + 1), W' i ⁻¹' B i := by
    ext ω
    simp only [Set.mem_iInter, Set.mem_preimage]
    refine ⟨fun h i _ => ?_, fun h i hi => ?_⟩
    · by_cases hi : i ∈ S
      · simpa [B, hi] using h i hi
      · simp [B, hi]
    · simpa [B, hi] using h i (hSn hi)
  rw [hinter, hprod B hB, ← Finset.prod_subset hSn fun i _ hi => by simp [B, hi]]
  refine Finset.prod_congr rfl fun i hi => ?_
  rw [← Measure.map_apply (hW' i) (hsets i hi), (hlaw i).map_eq]
  simp [B, hi]

end TensorEngine.StreamTransport
