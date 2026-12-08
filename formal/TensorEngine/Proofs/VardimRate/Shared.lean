import TensorEngine.Proofs.CLT.Transfer
import TensorEngine.Proofs.VardimRate.Borel
import TensorEngine.Proofs.VardimRate.Engine
import TensorEngine.Proofs.VardimRate.GaussianRow

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs Programs.Measurable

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
theorem sharedHistory_law (hf : S.Forward T) {n : C → ℕ} (hX : GenX.Meas (paddedInput S T n))
    (hn : ∀ c, 0 < n c) : (sharedLaw T).map (sharedHistory S n) = (law S n).map (fun W => execute S n W T) := by
  rw [resampled_law S hX (tr := fun _ => false) (fun k hk => (hf k hk).symm) le_rfl hn,
    ← (restrictSeeds_measurePreserving n).map_eq,
    Measure.map_map (measurable_cropped_resampled S hX _) (restrictSeeds_measurePreserving n).measurable]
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
  simp only [empiricalAverage_crop_resampled S _ le_rfl]
  exact linearAverage_tendsto_of n E hfix le_rfl c (classTest_pl S c ψ hψ)
    (sampleFactor_tendsto_of S n E P hf hfix hpos hzero T le_rfl)

end Generic

section Engine

variable (P : MeasProgram S T) (hφ : ∀ k < T, Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u)
  (hφc : ∀ k < T, ∀ᵐ ξ ∂stdPi k, ContinuousAt (fun u => S.rowInput u k) (mv (refFactor S T k) ξ))

omit [Fintype C] [Nonempty C] in
/-- Continuous gates are continuous at every point. -/
theorem continuous_rowInput (hφc : ∀ k < T, Continuous fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) {k : ℕ} (hk : k < T)
    {j : ℕ} : Continuous fun u : Fin j → ℝ => S.rowInput u k := by
  unfold Spec.rowInput
  refine (hφc k hk).comp (continuous_pi fun t => ?_)
  split_ifs
  exacts [continuous_apply _, continuous_const, continuous_const]

omit [Fintype C] [Nonempty C] in
include hφ in
theorem controlled_rowGate (j : ℕ) : Controlled (rowGate S T j) :=
  rowGate_mem S (fun _ => controlled_const 0) (fun hf r hr => hf.comp r hr) hφ j

omit [Fintype C] [Nonempty C] in
include hφ in
theorem controlled_inp (k c : ℕ) : Controlled (inp (fun _ => 1) (rowGate S T) k c) := by
  unfold inp
  split_ifs
  · exact (controlled_const 1).mul ((controlled_rowGate S hφ c).comp _ fun u =>
      (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_le_pi_norm u _)
  · exact controlled_const 0

omit [Fintype C] [Nonempty C] in
include hφc in
/-- Every prefix input is continuous at almost every point of the limit law of its stage. -/
theorem ae_continuousAt_inp {a : ℕ} (ha : a < T) (k : ℕ) (hk : a ≤ k) :
    ∀ᵐ ξ ∂stdPi k, ContinuousAt (inp (fun _ => 1) (rowGate S T) k a) (mv (refFactor S T k) ξ) := by
  induction k, hk using Nat.le_induction with
  | base =>
    have h : inp (fun _ => 1) (rowGate S T) a a = fun u => 1 * S.rowInput u a :=
      funext fun u => by simp only [inp, le_refl, ↓reduceDIte, rowGate, ha, ↓reduceIte, Fin.castLE_refl]
    filter_upwards [hφc a ha] with ξ hξ
    rw [h]
    exact continuousAt_const.mul hξ
  | succ k hak ih =>
    -- Stage k + 1 reads stage k through the first k coordinates, which have the stage-k law.
    have h : inp (fun _ => 1) (rowGate S T) (k + 1) a = fun u => inp (fun _ => 1) (rowGate S T) k a (Fin.init u) :=
      funext (inp_init (fun _ => 1) (rowGate S T) hak)
    filter_upwards [(MeasurePreserving.quasiMeasurePreserving ⟨measurable_init k, stdPi_map_init k⟩).ae ih]
      with ξ hξ
    have hinit : Fin.init (mv (refFactor S T (k + 1)) ξ) = mv (refFactor S T k) (Fin.init ξ) :=
      funext (mv_limStage_castSucc S.mat (fun _ => 1) (rowGate S T) k ξ)
    rw [← hinit] at hξ
    rw [h]
    exact ContinuousAt.comp (f := fun u : Fin (k + 1) → ℝ => Fin.init u) hξ
      (continuous_pi fun _ => continuous_apply _).continuousAt

omit [Nonempty C] in
include P hφ in
/-- Σ_t L_at L_bt = [mat a = mat b] Γ_ab for the reference factor of every stage, any pivots. -/
theorem refFactor_gram_sum (k : ℕ) (a b : Fin k) :
    ∑ t, refFactor S T k a t * refFactor S T k b t = if S.mat a = S.mat b then refGram S T k a b else 0 := by
  have hm := measurable_rowGate S P
  have hL (a s : Fin k) : refFactor S T k a s = cholRec S.mat (refGram S T k) a s := by
    have h := TPCor.limStage_eq_cholRec_borel S.mat (fun _ => false) (fun _ => 1) (rowGate S T) hm k a s
    rwa [limStage_false, cholRec_false] at h
  simp_rw [hL]
  exact cholRec_l2_sum S.mat (X := fun c ξ => inp (fun _ => 1) (rowGate S T) k c (mv (refFactor S T k) ξ))
    (μ := stdPi k) (fun c => ((controlled_inp S hφ k c).comp_mv _).memLp_two
      ((measurable_inp hm k c).comp (continuous_mv _).measurable)) a.isLt b.isLt

omit [Nonempty C] in
/-- Σ_t Λ_at Λ_bt = [mat a = mat b] Γ_ab for the sample factor, any pivots. -/
theorem sampleFactor_gram_sum (n : C → ℕ) {k : ℕ} (E : Seeds n T) (a b : Fin k) :
    ∑ t, sampleFactor S n T k E a t * sampleFactor S n T k E b t =
      if S.mat a = S.mat b then sampleGram S n T k E a b else 0 :=
  cholRec_gram_sum S.mat (GenX.ipForm (outerWidth n))
    (GenX.xin (paddedInput S T n) (resampled S (fun _ => false) n T k E)) (GenX.ipForm_symm _) (GenX.ipForm_pos _)
    a.isLt b.isLt

include P hφ hφc in
/-- On a typical innovation sequence, ΛΛᵀ of every stage's sample factor tends to the reference along the whole
profile lattice, with no pivot condition (the rank-free stage induction). -/
theorem sampleFactor_mul_tendsto (hf : S.Forward T) {E : ℕ → Fin T → ℝ} (hE : ∀ k ≤ T, Typical k E) :
    ∀ k ≤ T, ∀ a b : Fin k, Tendsto (fun n => ∑ t, sampleFactor S n T k (restrictSeeds n E) a t *
      sampleFactor S n T k (restrictSeeds n E) b t) (profileAtTop C)
        (𝓝 (∑ t, refFactor S T k a t * refFactor S T k b t)) := by
  intro k
  induction k with
  | zero => exact fun _ a => a.elim0
  | succ k ih =>
    intro hk a b
    have hkT : k < T := hk
    simp only [sampleFactor_gram_sum S, refFactor_gram_sum S P hφ]
    split_ifs with hm
    · -- The stage-(k+1) entry is a stage-k Gram entry: a class average along the stage-k factor.
      have ha : (a : ℕ) ≤ k := Nat.le_of_lt_succ a.isLt
      have hb : (b : ℕ) ≤ k := Nat.le_of_lt_succ b.isLt
      have hgm := measurable_rowGate S P
      have hΓ := TPCor.limGram_succ_borel S.mat (fun _ => false) (fun _ => 1) (rowGate S T) hgm ha hb
      rw [limStage_false, limStage_false] at hΓ
      rw [show refGram S T (k + 1) a b = refGram S T k a b from hΓ]
      have hc := (ae_continuousAt_inp S hφc (ha.trans_lt hkT) k ha).and
        (ae_continuousAt_inp S hφc (hb.trans_lt hkT) k hb)
      have hG := (controlled_inp S hφ k a).mul (controlled_inp S hφ k b)
      refine ((hE k hkT.le).tendsto_mv (tendsto_apply_profileAtTop (S.inputClass a)) (ih hkT.le)
        (f := fun _ : Unit => gramTest S T k a b) (θ := fun _ => ()) tendsto_const_nhds
        ((measurable_inp hgm k a).mul (measurable_inp hgm k b))
        ⟨fun v => |gramTest S T k a b v|, hG.of_abs_le fun _ => (abs_abs _).le, fun _ _ _ => le_rfl⟩
        (hc.mono fun ξ h => ContinuousAt.comp (x := ((), _)) (h.1.mul h.2) continuousAt_snd)).congr' ?_
      filter_upwards [eventually_pos_profileAtTop] with n hn
      rw [sampleGram_succ S n _ ha hb, sampleGram_eq_linearAverage S hf hkT ha hb hm n hn,
        gramTest_freeze S P.momentFree]
      rfl
    · exact tendsto_const_nhds (x := (0 : ℝ))

end Engine

end Forward

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

omit [Fintype C] [Nonempty C] in
/-- A test continuous at the class-c mask of u gives a class test continuous at u. -/
theorem Forward.continuousAt_classTest {k : ℕ} (c : C) {ψ : (Fin k → ℝ) → ℝ} {u : Fin k → ℝ}
    (hψ : ContinuousAt ψ fun t : Fin k => if S.outputClass t = c then u t else 0) :
    ContinuousAt (Forward.classTest S c ψ) u :=
  ContinuousAt.comp (f := fun u : Fin k → ℝ => fun t : Fin k => if S.outputClass t = c then u t else 0) hψ
    (continuous_pi fun t => continuous_if_const _ (fun _ => continuous_apply t) fun _ => continuous_const).continuousAt

/-- TP1 [L:3771] on the whole profile lattice under P72's shared-innovation coupling (Prop 20): forward
moment-free programs with Borel controlled gates, each continuous at almost every point of the limit law of the rows
it reads; on one event, every Borel controlled test continuous at almost every point of the class limit row. -/
theorem vardim_shared_innovations_as (P : Forward.MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u)
    (hφc : ∀ k < T, ∀ᵐ ξ ∂stdPi k, ContinuousAt (fun u => S.rowInput u k) (mv (Forward.refFactor S T k) ξ)) :
    (∀ n : C → ℕ, (∀ b, 0 < n b) →
      (Forward.sharedLaw T).map (Forward.sharedHistory S n) = (law S n).map (fun W => execute S n W T)) ∧
    ∀ᵐ E ∂Forward.sharedLaw T, ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ), Measurable ψ → Controlled ψ →
      (∀ᵐ ξ ∂stdPi T, ContinuousAt ψ fun t : Fin T => if S.outputClass t = c then mv (Forward.refFactor S T T) ξ t else 0) →
      ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ, N ≤ minDim n →
        |empiricalAverage S n (Forward.sharedHistory S n E) c ψ - S.realLimit (fun _ => 1) c ψ| < ε := by
  refine ⟨fun n => Forward.sharedHistory_law S hf (P.measurable_paddedInput n), ?_⟩
  filter_upwards [Forward.ae_typical (T := T)] with E hE c ψ hψm hψ hψc
  rw [← tendsto_profileAtTop_iff, Forward.realLimit_eq_referenceMean S P (ctrlClass (fun _ _ _ => rfl)
    (Forward.measurable_rowGate S P) (Forward.controlled_rowGate S hφ)) hf c hψm]
  simp only [Forward.sharedHistory, Forward.empiricalAverage_crop_resampled S _ le_rfl]
  -- On this one test-free event the class average is a typical average along a factor with converging ΛΛᵀ.
  exact (hE T le_rfl).tendsto_mv (tendsto_apply_profileAtTop c)
    (Forward.sampleFactor_mul_tendsto S P hφ hφc hf hE T le_rfl) (f := fun _ : Unit => Forward.classTest S c ψ)
    (θ := fun _ => ()) tendsto_const_nhds (Forward.measurable_classTest S c hψm)
    ⟨fun v => |Forward.classTest S c ψ v|,
      (hψ.comp _ (Forward.norm_classTest_arg_le S c)).of_abs_le fun _ => (abs_abs _).le, fun _ _ _ => le_rfl⟩
    (hψc.mono fun ξ h => ContinuousAt.comp (x := ((), _)) (Forward.continuousAt_classTest S c h) continuousAt_snd)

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
      (Forward.measurable_cropped_resampled A (P.toMeas.measurable_paddedInput n) _).comp (Forward.restrictSeeds_measurePreserving n).measurable
    -- Push the exact history law of the coupling through the continuous class average.
    rw [I.inputAverage_law S φ hf (I.measurable_gates S φ hφ) c hψ.continuous.measurable n hn]
    calc
      _ = ((Forward.sharedLaw (I.d + T)).map (Forward.sharedHistory A n)).map
            fun H => empiricalAverage A n H c (I.encodedTest c ψ) := (Measure.map_map havg.measurable hshared).symm
      _ = ((law A n).map fun W => execute A n W (I.d + T)).map
            fun H => empiricalAverage A n H c (I.encodedTest c ψ) := by rw [Forward.sharedHistory_law A hf' (P.toMeas.measurable_paddedInput n) hn]
      _ = _ := Measure.map_map havg.measurable hexec
  · filter_upwards [(vardim_shared_innovations_as _ P.toMeas hf' (fun k hk => (P.pl k hk).controlled)
      fun k hk => ae_of_all _ fun _ => (Forward.continuous_rowInput _ (fun k hk => (P.pl k hk).continuous)
        hk).continuousAt).2] with E hE
    rintro c ψ ⟨Lψ, pψ, hψ⟩
    obtain ⟨_, _, hψ'⟩ := IV.pl_test_enc (I.classMean c) (I.classLoading c) hψ
    exact hE c _ hψ'.continuous.measurable hψ'.controlled (ae_of_all _ fun _ => hψ'.continuous.continuousAt)

end GaussianInputs

end TensorEngine.VardimReal
