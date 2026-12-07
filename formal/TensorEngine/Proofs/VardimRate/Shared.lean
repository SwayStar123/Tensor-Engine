import TensorEngine.Proofs.CLT.Transfer
import TensorEngine.Proofs.VardimRate.Empirical
import TensorEngine.Proofs.VardimRate.Initial

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C]

/-- The whole profile lattice as the minimum width grows, with no ratio, path or summability condition. -/
def profileAtTop (C : Type) [Fintype C] [Nonempty C] : Filter (C → ℕ) := comap minDim atTop

/-- Convergence on the profile lattice is the uniform ε–N statement in the minimum width. -/
theorem tendsto_profileAtTop_iff {f : (C → ℕ) → ℝ} {x : ℝ} :
    Tendsto f (profileAtTop C) (𝓝 x) ↔ ∀ ε > 0, ∃ N : ℕ, ∀ n, N ≤ minDim n → |f n - x| < ε := by
  simp only [profileAtTop, (atTop_basis.comap minDim).tendsto_iff Metric.nhds_basis_ball, Set.mem_preimage,
    Set.mem_Ici, Metric.mem_ball, Real.dist_eq, true_and]

/-- Every class width diverges on the profile lattice. -/
theorem tendsto_apply_profileAtTop (c : C) : Tendsto (fun n : C → ℕ => n c) (profileAtTop C) atTop :=
  tendsto_atTop_mono (fun n => Finset.inf'_le n (Finset.mem_univ c)) tendsto_comap

/-- Eventually on the profile lattice every class width is positive. -/
theorem eventually_pos_profileAtTop : ∀ᶠ n in profileAtTop C, ∀ c, 0 < n c :=
  eventually_all.2 fun c => (tendsto_apply_profileAtTop c).eventually_gt_atTop 0

namespace Forward

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- Profile n reads the first max_c n_c rows of the one shared innovation sequence. -/
def restrictSeeds (n : C → ℕ) (E : ℕ → Fin T → ℝ) : Seeds n T := fun i => E i

omit [Nonempty C] [DecidableEq C] in
theorem restrictSeeds_measurePreserving (n : C → ℕ) :
    MeasurePreserving (restrictSeeds (T := T) n) (sharedLaw T) (Limits.weightLaw (outerWidth n) T) :=
  ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, CLT.iid_prefix_law (stdPi T) (outerWidth n)⟩

/-- P72's shared-innovation construction (Prop 20): every profile's history built from the same rows. -/
def sharedHistory (n : C → ℕ) (E : ℕ → Fin T → ℝ) : Fin T → ℕ → ℝ :=
  cropHistory S n (resampled S (fun _ => false) n T T (restrictSeeds n E))

/-- At each positive profile the coupled history has the exact program law. -/
theorem sharedHistory_law (P : PLProgram S T L p) (hf : S.Forward T) (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (sharedLaw T).map (sharedHistory S n) = (law S n).map (fun W => execute S n W T) := by
  rw [resampled_law S P.toMeas (tr := fun _ => false) (fun k hk => (hf k hk).symm) le_rfl n hn,
    ← (restrictSeeds_measurePreserving n).map_eq,
    Measure.map_map (measurable_cropped_resampled S P.toMeas _ n) (restrictSeeds_measurePreserving n).measurable]
  rfl

omit [Nonempty C] in
/-- On all profiles at once, every zero limit pivot is an exact zero empirical pivot, a.s. -/
theorem ae_shared_zero_pivot (P : PLProgram S T L p) (hf : S.Forward T) :
    ∀ᵐ E ∂sharedLaw T, ∀ n : C → ℕ, (∀ c, 0 < n c) → ∀ k ≤ T, ∀ u < k,
      cholRec S.mat (refGram S T k) u u = 0 → cholRec S.mat (sampleGram S n T k (restrictSeeds n E)) u u = 0 := by
  refine ae_all_iff.2 fun n => ?_
  by_cases hn : ∀ c, 0 < n c
  · have h (k u : ℕ) : ∀ᵐ E ∂sharedLaw T, k ≤ T → u < k → cholRec S.mat (refGram S T k) u u = 0 →
        cholRec S.mat (sampleGram S n T k (restrictSeeds n E)) u u = 0 := by
      by_cases hk : k ≤ T
      · by_cases hu : u < k
        · by_cases hz : cholRec S.mat (refGram S T k) u u = 0
          · filter_upwards [(restrictSeeds_measurePreserving n).quasiMeasurePreserving.ae
              (ae_sample_zero_pivot S P hf hu hk hz n hn)] with E hE
            exact fun _ _ _ => hE
          · exact ae_of_all _ fun E _ _ h => absurd h hz
        · exact ae_of_all _ fun E _ h => absurd h hu
      · exact ae_of_all _ fun E h => absurd h hk
    filter_upwards [ae_all_iff.2 fun k => ae_all_iff.2 (h k)] with E hE _ k hk u hu
    exact hE k u hk hu
  · exact ae_of_all _ fun E h => absurd h hn

section Generic

variable {ι : Type*} {l : Filter ι} (n : ι → C → ℕ) (E : (z : ι) → Seeds (n z) T)

/-- Class averages of the resampled history along any filter with fixed PL averages, eventual positivity
and exact zero pivots. -/
theorem empiricalAverage_tendsto_of (P : PLProgram S T L p) (hf : S.Forward T)
    (hfix : ∀ k ≤ T, ∀ (c : C) (g : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz g L p →
      Tendsto (fun z => rowAverage (n z) c g (E z)) l (𝓝 (∫ ξ, g ξ ∂stdPi k)))
    (hpos : ∀ᶠ z in l, ∀ c, 0 < n z c)
    (hzero : ∀ k ≤ T, ∀ u < k, cholRec S.mat (refGram S T k) u u = 0 →
      ∀ᶠ z in l, cholRec S.mat (sampleGram S (n z) T k (E z)) u u = 0)
    (c : C) {ψ : (Fin T → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    Tendsto (fun z => empiricalAverage S (n z) (cropHistory S (n z) (resampled S (fun _ => false) (n z) T T (E z))) c ψ) l
      (𝓝 (S.realLimit (fun _ => 1) c ψ)) := by
  rw [forward_realLimit_eq S P hf c ψ hψ (fun _ => 1) (fun _ => one_pos)]
  simp only [empiricalAverage_crop_resampled]
  exact linearAverage_tendsto_of n E hfix le_rfl c (classTest_pl S c ψ hψ)
    (sampleFactor_tendsto_of S n E P hf hfix hpos hzero T le_rfl)

end Generic

end Forward

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- TP1 [L:3771] for PL forward programs on the whole profile lattice, all PL tests on one event (P72 Prop 20). -/
theorem vardim_shared_innovations_as (P : PLProgram S T L p) (hf : S.Forward T) :
    (∀ n : C → ℕ, (∀ b, 0 < n b) →
      (Forward.sharedLaw T).map (Forward.sharedHistory S n) = (law S n).map (fun W => execute S n W T)) ∧
    ∀ᵐ E ∂Forward.sharedLaw T, ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ),
      (∃ (Lψ : ℝ) (pψ : ℕ), Limits.PseudoLipschitz ψ Lψ pψ) → ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ, N ≤ minDim n →
        |empiricalAverage S n (Forward.sharedHistory S n E) c ψ - S.realLimit (fun _ => 1) c ψ| < ε := by
  refine ⟨Forward.sharedHistory_law S P hf, ?_⟩
  filter_upwards [Forward.ae_prefixAverage_pl (T := T), Forward.ae_shared_zero_pivot S P hf] with E hU hZ
  rintro c ψ ⟨Lψ, pψ, hψ⟩
  rw [← tendsto_profileAtTop_iff]
  -- On this one test-free event, every class average along every profile reads the strong-law limits.
  refine Forward.empiricalAverage_tendsto_of S (l := profileAtTop C) (fun n => n)
    (fun n => Forward.restrictSeeds n E) P hf (fun k hk c g L p hg => ?_) eventually_pos_profileAtTop
    (fun k hk u hu h0 => ?_) c hψ
  · exact (hU k hk g L p hg).comp (tendsto_apply_profileAtTop c)
  · filter_upwards [eventually_pos_profileAtTop] with n hn
    exact hZ n hn k hk u hu h0

namespace GaussianInputs

variable (I : GaussianInputs C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)

/-- The shared-innovation theorem with Gaussian initial rows, singular covariance allowed (R2, TP1 [L:3771]). -/
theorem shared_innovations_as (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p) :
    (∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ), (∃ (Lψ : ℝ) (pψ : ℕ), Limits.PseudoLipschitz ψ Lψ pψ) →
      ∀ n : C → ℕ, (∀ b, 0 < n b) →
      (Forward.sharedLaw (I.d + T)).map (fun E => empiricalAverage (I.encoded S φ) n
        (Forward.sharedHistory (I.encoded S φ) n E) c (I.encodedTest c ψ)) =
      (I.inputLaw S n).map (I.inputAverage S φ n c ψ)) ∧
    ∀ᵐ E ∂Forward.sharedLaw (I.d + T), ∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ),
      (∃ (Lψ : ℝ) (pψ : ℕ), Limits.PseudoLipschitz ψ Lψ pψ) → ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ, N ≤ minDim n →
        |empiricalAverage (I.encoded S φ) n (Forward.sharedHistory (I.encoded S φ) n E) c (I.encodedTest c ψ) -
          (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)| < ε := by
  obtain ⟨hf', ⟨_, _, P⟩, -⟩ := I.encoded_regular S φ hf hφ (Classical.arbitrary C) (fun _ => 0)
    (Lψ := 0) (pψ := 0) (Blocks.pl_const 0)
  refine ⟨fun c ψ ⟨Lψ, pψ, hψ⟩ n hn => ?_, ?_⟩
  · let A := I.encoded S φ
    obtain ⟨_, _, hψ'⟩ := IV.pl_test_enc (I.classMean c) (I.classLoading c) hψ
    have havg : Continuous fun H : Fin (I.d + T) → ℕ → ℝ => empiricalAverage A n H c (I.encodedTest c ψ) :=
      Forward.continuous_empiricalAverage_history A n c hψ'.continuous
    have hexec : Measurable fun W => execute A n W (I.d + T) :=
      measurable_pi_iff.mpr fun t => measurable_pi_iff.mpr fun i => (continuous_execute A n P.momentFree
        (fun k hk => (P.pl k hk).continuous) (I.d + T) le_rfl t i).measurable
    have hshared : Measurable (Forward.sharedHistory A n) :=
      (Forward.measurable_cropped_resampled A P.toMeas _ n).comp (Forward.restrictSeeds_measurePreserving n).measurable
    -- Push the exact history law of the coupling through the continuous class average.
    rw [I.inputAverage_law S φ hf (I.measurable_gates S φ hφ) c hψ.continuous.measurable n hn]
    calc
      _ = ((Forward.sharedLaw (I.d + T)).map (Forward.sharedHistory A n)).map
            fun H => empiricalAverage A n H c (I.encodedTest c ψ) := (Measure.map_map havg.measurable hshared).symm
      _ = ((law A n).map fun W => execute A n W (I.d + T)).map
            fun H => empiricalAverage A n H c (I.encodedTest c ψ) := by rw [Forward.sharedHistory_law A P hf' n hn]
      _ = _ := Measure.map_map havg.measurable hexec
  · filter_upwards [(vardim_shared_innovations_as _ P hf').2] with E hE
    rintro c ψ ⟨Lψ, pψ, hψ⟩
    exact hE c _ (IV.pl_test_enc (I.classMean c) (I.classLoading c) hψ)

end GaussianInputs

end TensorEngine.VardimReal
