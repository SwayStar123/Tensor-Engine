import TensorEngine.Proofs.VardimRate.BorelTails.Prefix

open Filter MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)
    (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)

/-- At zero stages use exact relations and at positive stages use test-specific, past-measurable good events. -/
structure StageBudget (k : ℕ) : Prop where
  monotoneRow : ∀ j, Monotone (R j)
  monotoneInput : ∀ j, Monotone (X j)
  integrable : ∀ f, Measurable f → G (k+1) f → Integrable f (limLaw mat tr σ φ θ (k+1))
  residual : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
    (limLaw mat tr σ φ θ k)
  step : ∃ L > (0 : ℝ), ∀ r ≥ 1, r ≤ L * R k r ∧
    (∀ j < k, mat j = mat k → tr j = tr k → R j r ≤ L * R k r) ∧
    (∀ j < k, mat j = mat k → tr j ≠ tr k → X j r ≤ L * R k r)
  gate : ∀ K > (0 : ℝ), ∃ L > (0 : ℝ), ∀ r ≥ 1, ∀ u : Fin (k+1) → ℝ,
    (∀ j, |u j| ≤ K * R j r) → |inp σ φ (k+1) (k+1) u| ≤ L * X (k+1) r
  grammar : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
    G k (fun u => inp σ φ k j u * inp σ φ k l u)
  cross : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
    G k (fun u => eg u t * inp σ φ k j u)
  clip : ∀ f, G (k+1) f → ∀ K > (0 : ℝ), ∃ Y : (Fin (k+1) → ℝ) → ℝ, Measurable Y ∧
    (∀ z, 0 ≤ Y z) ∧ Integrable Y (Programs.stdPi (k+1)) ∧
    (∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ t ≥ 0,
      Programs.stdPi (k+1) {z | t < Y z} ≤ ENNReal.ofReal (C * Real.exp (-(c * H.eval t)))) ∧
    ∀ (e u : Fin (k+1) → ℝ),
      (∀ j, |u j| ≤ K * R j (1 + ‖e‖)) → |f u| ≤ Y e
  zero : ∀ f, G (k+1) f →
    G k (fun u => f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ θ k) u))
  max_leverage : ∀ c > (0 : ℝ), Cheap A H fun z => Limits.weightLaw (A.N z) k
    {E | ∃ j < k, cls mat tr j = oppClass mat tr k ∧
      ∃ i : Fin (A.N z), c * A.r z (A.oOut k) ≤ (X j (1 + ‖E i‖)) ^ 2}

/-- At prefix zero the first gate is a deterministic constant with its declared input envelope. -/
def SeedEnvelope (_ : Design mat tr σ φ θ) (X : ℕ → ℝ → ℝ) : Prop :=
  ∃ K > (0 : ℝ), |inp σ φ 0 0 Fin.elim0| ≤ K * X 0 1

/-- The empty program's output rows are deterministic. -/
lemma borel_tail_prefix_zero (hbase : SeedEnvelope A X) : BorelTailInvariant A H G R X 0 := by
  obtain ⟨B, hB, hseed⟩ := hbase
  have hrow (z : A.ι) (E : Fin (A.N z) → Fin 0 → ℝ) (i : Fin (A.N z)) :
      prefixRows A 0 z E i = Fin.elim0 := Subsingleton.elim _ _
  have ht (f : (Fin 0 → ℝ) → ℝ) (o : A.O) (ε : ℝ) (hε : 0 < ε) :
      Cheap A H (fun z => Limits.weightLaw (A.N z) 0 (devEvent A 0 z o f ε)) := by
    refine ⟨1, one_pos, 1, one_pos, Filter.Eventually.of_forall fun z => ?_⟩
    have he : devEvent A 0 z o f ε = ∅ := by
      ext E
      simp only [devEvent, hrow, winAvg_const (A.r_pos z o) (A.r_le z o), limLaw,
        integral_dirac, sub_self, abs_zero, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
      exact hε
    change Limits.weightLaw (A.N z) 0 (devEvent A 0 z o f ε) ≤ _
    rw [he, measure_empty]
    exact zero_le
  refine ⟨⟨fun _ => Set.univ, fun _ => MeasurableSet.univ, ?_, ?_, B, hB, ?_⟩,
    fun f _ _ o _ ε hε => ht f o ε hε, fun f _ _ o _ ε hε => ht f o ε hε⟩
  · refine ⟨1, one_pos, 1, one_pos, Filter.Eventually.of_forall fun z => ?_⟩
    simp
  · intro z S hS hnull i
    rw [limLaw, Measure.dirac_apply' _ hS, Set.indicator_apply_eq_zero] at hnull
    have hn : Fin.elim0 ∉ S := fun h => one_ne_zero (hnull h)
    simp [hrow, hn]
  · intro z E _
    refine ⟨fun j => Fin.elim0 j, fun i => ⟨fun j => Fin.elim0 j, ?_⟩⟩
    intro j hj
    have hj' : j = 0 := Nat.eq_zero_of_le_zero hj
    subst j
    have hnorm : ‖E i‖ = 0 := by rw [show E i = 0 from Subsingleton.elim _ _, norm_zero]
    simpa only [hrow, hnorm, add_zero] using hseed

/-- Structural step: exact zero propagation or positive regression, AC, and bounded coefficients/envelopes. -/
lemma borel_tail_structural_succ (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) {k : ℕ}
    (hI : BorelTailInvariant A H G R X k) (hB : StageBudget A H G R X k)
    (hp : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k) →
      ∃ S : ∀ z, Set (Fin (A.N z) → Fin k → ℝ), (∀ z, MeasurableSet (S z)) ∧
        Cheap A H (fun z => Limits.weightLaw (A.N z) k (S z)ᶜ) ∧
        ∀ z E, E ∈ S z → PositivePrefix A k z E) :
    PrefixGood A H R X (k+1) := by
  sorry

/-- Bounded test step: condition on the old event, use projected Borel concentration and kernel L¹. -/
lemma borel_tail_bounded_succ (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) {k : ℕ}
    (hI : BorelTailInvariant A H G R X k) (hB : StageBudget A H G R X k)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
      (limLaw mat tr σ φ θ k))
    (f : (Fin (k+1) → ℝ) → ℝ) (hf : Measurable f) (hb : ∃ L : ℝ, ∀ u, |f u| ≤ L)
    (o : A.O) (hadm : A.Adm o f) (ε : ℝ) (hε : 0 < ε) :
    Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε) := by
  sorry

/-- Unbounded tests reduce to bounded tests and an unconditional i.i.d. clipping cost. -/
lemma borel_tail_remove_clip (hH : H.Valid) {k : ℕ}
    (hB : StageBudget A H G R X k)
    (hgood : PrefixGood A H R X (k+1))
    (hbounded : ∀ (f : (Fin (k+1) → ℝ) → ℝ), Measurable f → (∃ L : ℝ, ∀ u, |f u| ≤ L) →
      ∀ o, A.Adm o f → ∀ ε > (0 : ℝ), Cheap A H fun z =>
        Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε))
    (f : (Fin (k+1) → ℝ) → ℝ) (hf : Measurable f) (hfG : G (k+1) f)
    (o : A.O) (hadm : A.Adm o f) (ε : ℝ) (hε : 0 < ε) :
    Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε) := by
  sorry

/-- The single fixed-reference invariant, assembled once for both scales; scalars are absent in the moment-free case. -/
theorem borel_tail_prefix_all (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) (D : ℕ)
    (hbase : SeedEnvelope A X) (hB : ∀ k < D, StageBudget A H G R X k) :
    BorelTailInvariant A H G R X D := by
  have aux : ∀ k ≤ D, BorelTailInvariant A H G R X k := by
    intro k
    induction k with
    | zero => exact fun _ => borel_tail_prefix_zero A H G R X hbase
    | succ k ih =>
      intro hk
      have hb := hB k (Nat.lt_of_succ_le hk)
      have hi := ih (Nat.le_of_succ_le hk)
      have hp := fun hq => prepare_positive_prefix A H hH G R X hφ hi hb.grammar hb.cross hb.residual hq hb.max_leverage
      have he := borel_tail_structural_succ A H G R X hH hφ hi hb hp
      have ht := borel_tail_bounded_succ A H G R X hH hφ hi hb hb.residual
      exact ⟨he, ht, borel_tail_remove_clip A H G R X hH hb he ht⟩
  exact aux D le_rfl

end TensorEngine.Programs.Measurable
