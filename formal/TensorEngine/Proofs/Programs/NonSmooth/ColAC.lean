/- Rows built column by column from an iid Gaussian array avoid null sets (round 6, area NonSmooth).

   An n × (k + 1) array with iid N(0, 1) entries is its first k columns and an independent N(0, I_n) column
   (`Programs.weightLaw_eq_snocCol`). A row ξ(E) ∈ ℝ^k built column by column (`colRow`: coordinate c is
   F_c(first c columns, ξ_(<c), column c)), with F_c affine with nonzero slope along one entry of the column whenever
   the first c columns lie in a good set, has an absolutely continuous law on the event that every stage is good:
   P(good ∧ ξ(E) ∈ N) = 0 for every Gaussian-null N (`colRow_null`, Fubini column by column). -/
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {n : ℕ} (F : (k : ℕ) → (Fin n → Fin k → ℝ) → (Fin k → ℝ) → (Fin n → ℝ) → ℝ)
  (good : (k : ℕ) → Set (Fin n → Fin k → ℝ))

/-- The row built column by column: coordinate k is F_k(first k columns, earlier coordinates, column k). -/
def colRow : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin k → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 => fun E => Fin.snoc (α := fun _ => ℝ) (colRow k (initCol E))
      (F k (initCol E) (colRow k (initCol E)) fun i => E i (Fin.last k))

/-- The first c columns lie in the good set of stage c, for every c < k. -/
def allGood : (k : ℕ) → Set (Fin n → Fin k → ℝ)
  | 0 => Set.univ
  | k + 1 => {E | initCol E ∈ allGood k ∧ initCol E ∈ good k}

variable {F good}

lemma colRow_snocCol (k : ℕ) (E : Fin n → Fin k → ℝ) (c : Fin n → ℝ) :
    colRow F (k + 1) (snocCol (E, c)) = Fin.snoc (α := fun _ => ℝ) (colRow F k E) (F k E (colRow F k E) c) := by
  have hc : (fun i => snocCol (E, c) i (Fin.last k)) = c := by
    funext i
    simp [snocCol]
  simp only [colRow, initCol_snocCol, hc]

lemma measurable_colRow
    (hF : ∀ k, Measurable fun p : (Fin n → Fin k → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) => F k p.1 p.2.1 p.2.2) :
    ∀ k, Measurable (colRow F k)
  | 0 => measurable_pi_iff.2 fun c => c.elim0
  | k + 1 => by
      have hi := measurable_initCol n k
      have hc := (measurable_colRow hF k).comp hi
      have hcol : Measurable fun E : Fin n → Fin (k + 1) → ℝ => fun i => E i (Fin.last k) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
      have hlast := (hF k).comp (hi.prodMk (hc.prodMk hcol))
      refine measurable_pi_iff.2 fun c => Fin.lastCases ?_ (fun c => ?_) c
      · simp only [colRow, Fin.snoc_last]
        exact hlast
      · simp only [colRow, Fin.snoc_castSucc]
        exact (measurable_pi_apply c).comp hc

lemma measurableSet_allGood (hg : ∀ k, MeasurableSet (good k)) : ∀ k, MeasurableSet (allGood good k)
  | 0 => MeasurableSet.univ
  | k + 1 => ((measurableSet_allGood hg k).preimage (measurable_initCol n k)).inter
      ((hg k).preimage (measurable_initCol n k))

/-- A Gaussian-null set of ℝ^(k+1) has Lebesgue-null sections over almost every y ∈ ℝ^k. -/
lemma ae_volume_section_null {k : ℕ} {N : Set (Fin (k + 1) → ℝ)} (hN : MeasurableSet N) (h0 : stdPi (k + 1) N = 0) :
    ∀ᵐ y ∂stdPi k, volume {x : ℝ | (Fin.snoc (α := fun _ => ℝ) y x : Fin (k + 1) → ℝ) ∈ N} = 0 := by
  have hmp := measurePreserving_snocRow k
  have hs : MeasurableSet ((fun q : (Fin k → ℝ) × ℝ => (Fin.snoc (α := fun _ => ℝ) q.1 q.2 : Fin (k + 1) → ℝ)) ⁻¹' N) :=
    hmp.measurable hN
  have h1 := hmp.measure_preimage hN.nullMeasurableSet
  rw [h0, Measure.measure_prod_null hs] at h1
  filter_upwards [h1] with y hy
  exact gaussianReal_absolutelyContinuous' 0 one_ne_zero hy

/-- **Rows built column by column avoid null sets.** If every F_c is jointly measurable and, on the good set of
    stage c, affine with nonzero slope along some entry of the column (for every value of the earlier coordinates),
    then P(every stage good ∧ colRow(E) ∈ N) = 0 for every measurable Gaussian-null N. -/
theorem colRow_null
    (hF : ∀ k, Measurable fun p : (Fin n → Fin k → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) => F k p.1 p.2.1 p.2.2)
    (hg : ∀ k, MeasurableSet (good k))
    (haff : ∀ k (E : Fin n → Fin k → ℝ), E ∈ good k → ∀ y, ∃ j : Fin n, ∀ c : Fin n → ℝ, ∃ a b : ℝ, a ≠ 0 ∧
      ∀ x, F k E y (Function.update c j x) = a * x + b) :
    ∀ k (N : Set (Fin k → ℝ)), MeasurableSet N → stdPi k N = 0 →
      Limits.weightLaw n k {E | E ∈ allGood good k ∧ colRow F k E ∈ N} = 0
  | 0, N, _, h0 => by
      by_cases hN : (Fin.elim0 : Fin 0 → ℝ) ∈ N
      · have hu : N = Set.univ := Set.eq_univ_of_forall fun y => by
          rwa [Subsingleton.elim y Fin.elim0]
        rw [hu, measure_univ] at h0
        exact absurd h0 one_ne_zero
      · have he : {E : Fin n → Fin 0 → ℝ | E ∈ allGood good 0 ∧ colRow F 0 E ∈ N} = ∅ :=
          Set.eq_empty_of_forall_notMem fun E hE => hN hE.2
        rw [he, measure_empty]
  | k + 1, N, hN, h0 => by
      set S := {E : Fin n → Fin (k + 1) → ℝ | E ∈ allGood good (k + 1) ∧ colRow F (k + 1) E ∈ N} with hSdef
      have hS : MeasurableSet S := (measurableSet_allGood hg (k + 1)).inter (measurable_colRow hF (k + 1) hN)
      set B := {y : Fin k → ℝ | volume {x : ℝ | (Fin.snoc (α := fun _ => ℝ) y x : Fin (k + 1) → ℝ) ∈ N} ≠ 0}
      have hBm : MeasurableSet B := by
        have hsn : MeasurableSet ((fun q : (Fin k → ℝ) × ℝ => (Fin.snoc (α := fun _ => ℝ) q.1 q.2 :
            Fin (k + 1) → ℝ)) ⁻¹' N) := (measurePreserving_snocRow k).measurable hN
        exact (measurable_measure_prodMk_left (ν := volume) hsn (measurableSet_singleton 0)).compl
      have hB0 : stdPi k B = 0 := by
        have h := ae_volume_section_null hN h0
        rw [ae_iff] at h
        exact h
      have hT := colRow_null hF hg haff k B hBm hB0
      have hmp := measurePreserving_snocCol n k
      rw [← hmp.measure_preimage hS.nullMeasurableSet, Measure.measure_prod_null (hmp.measurable hS)]
      have hae : ∀ᵐ E ∂Limits.weightLaw n k, ¬ (E ∈ allGood good k ∧ colRow F k E ∈ B) := by
        rw [ae_iff]
        simpa only [not_not] using hT
      filter_upwards [hae] with E hE
      simp only [Pi.zero_apply]
      by_cases hgE : E ∈ allGood good k ∧ E ∈ good k
      · have hy : colRow F k E ∉ B := fun h => hE ⟨hgE.1, h⟩
        simp only [B, Set.mem_ofPred_eq, not_not] at hy
        obtain ⟨j, hj⟩ := haff k E hgE.2 (colRow F k E)
        have hκ : Measurable (F k E (colRow F k E)) :=
          (hF k).comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))
        refine measure_mono_null (fun c hc => ?_) (stdPi_preimage_null_of_affine j hκ hj
          ((continuous_const.finSnoc continuous_id).measurable hN) hy)
        simp only [Set.mem_preimage, Set.mem_ofPred_eq, hSdef, colRow_snocCol] at hc ⊢
        exact hc.2
      · refine measure_mono_null (fun c hc => ?_) measure_empty
        simp only [Set.mem_preimage, Set.mem_ofPred_eq, hSdef, allGood, initCol_snocCol] at hc
        exact hgE hc.1

end TensorEngine.Programs.GenX.NonSmooth
