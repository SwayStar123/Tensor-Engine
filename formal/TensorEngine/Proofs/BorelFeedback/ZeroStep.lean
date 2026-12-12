-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.ZeroGramCutoff
import TensorEngine.Proofs.BorelFeedback.ReducedProjection
import TensorEngine.Proofs.BorelFeedback.PrefixEventTransport
import TensorEngine.Proofs.BorelFeedback.ProgramResampling
import TensorEngine.Proofs.BorelFeedback.RankEventMeasurability
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality

open Finset MeasureTheory
open scoped ENNReal Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained gramOn)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- The prefix event used for a zero-pivot step, with input-level exactness on the live branch. -/
structure ZeroPrefixCore (P : Program M L) (q : StagePolicy L) (k : ℕ) where
  event : ∀ n, Set (Fin n → Row k)
  borel : ∀ n, MeasurableSet (event n)
  high : resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) \ event n
  exactInput : match q with
    | .restricted => True
    | .hybrid dead c => k ∉ dead → ∀ n E, E ∈ event n →
      let G := P.resampled E
      GenX.xin P.X G k = ∑ a ∈ P.same k, c k (P.evalScalars G) a • GenX.xin P.X G a

/-- A zero-pivot cutoff also supplies the two retained Gram bases; no positive innovation is assumed. -/
structure ZeroPrefix (P : Program M L) (q : StagePolicy L) (k : ℕ) extends ZeroPrefixCore P q k where
  inverseBound : ℝ
  inverseBound_nonneg : 0 ≤ inverseBound
  gram : ∀ n E, E ∈ event n →
    let x := GenX.xin P.X (P.resampled E)
    IsUnit (gramOn x (P.same k)).det ∧ IsUnit (gramOn x (P.opposite k)).det ∧
      ‖(gramOn x (P.opposite k))⁻¹‖ ≤ inverseBound

/-- Exact input equality or the empirical Gram cutoff selects a test-independent zero event. -/
private lemma zero_prefix_core (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (s : RowSupport P q k) (hc : q.Reconstruction P k s) (hsc : q.ResampledScalars P k)
    (_hseed : SeedRates P q k) :
    ∃ T : ZeroPrefixCore P q k, ∀ n, T.event n ⊆ s.good n := by
  cases q with
  | restricted =>
    exact ⟨⟨s.good, s.borel, s.high, trivial⟩, fun _ => Set.Subset.rfl⟩
  | hybrid dead c =>
    by_cases hd : k ∈ dead
    · exact ⟨⟨s.good, s.borel, s.high, fun hn => (hn hd).elim⟩, fun _ => Set.Subset.rfl⟩
    obtain ⟨r, hr, N, hmN, hN, hex⟩ := h.exact k hk hz hd
    let Θ (n : ℕ) : Set (Fin n → Row k) :=
      {E | r ≤ ‖P.evalScalars (P.resampled E) - (P.pop k).θ‖}
    let Z (n : ℕ) : Set (Fin n → Row k) :=
      ⋃ i : Fin n, s.good n ∩ {E | pick (P.pos k) (P.resampled E i) ∈ N}
    have hZ (n : ℕ) : Limits.weightLaw n k (Z n) = 0 :=
      measure_iUnion_null_iff.2 fun i => s.ac n N hmN hN i
    have hΘ : resRate Θ := by
      simpa only [Θ, StagePolicy.event, Set.preimage_univ, Set.univ_inter] using hsc r hr
    let T : ∀ n, Set (Fin n → Row k) := fun n => s.good n \ (Θ n ∪ Z n)
    refine ⟨⟨T, ?_, ?_, ?_⟩, fun n => Set.diff_subset⟩
    · intro n
      have hRes := measurable_resampled_before h.standing n k hk.le
      have hSc := (measurable_evalScalars h.standing n k).comp hRes
      have hmeΘ : MeasurableSet (Θ n) :=
        measurableSet_le measurable_const (hSc.sub_const (P.pop k).θ).norm
      have hmeZ : MeasurableSet (Z n) :=
        MeasurableSet.iUnion fun i => (s.borel n).inter (hmN.preimage ((measurable_pick _).comp
          ((measurable_pi_apply i).comp hRes)))
      exact (s.borel n).diff (hmeΘ.union hmeZ)
    · apply Rate.FastRate.mono _ (s.high.add hΘ)
      intro n _
      have hsub : (P.resampled ⁻¹' StagePolicy.event (.hybrid dead c) P) \ T n ⊆
          ((P.resampled ⁻¹' StagePolicy.event (.hybrid dead c) P \ s.good n) ∪ Θ n) ∪ Z n := by
        intro E hE
        by_cases hgood : E ∈ s.good n
        · have hbad : E ∈ Θ n ∪ Z n := not_not.1 (fun hn => hE.2 ⟨hgood,hn⟩)
          rcases hbad with hθ | hz
          · exact Or.inl (Or.inr hθ)
          · exact Or.inr hz
        · exact Or.inl (Or.inl ⟨hE.1,hgood⟩)
      refine ((measure_mono hsub).trans (measure_union_le _ _)).trans ?_
      rw [hZ, add_zero]
      exact measure_union_le _ _
    · intro _ n E hE
      let G := P.resampled E
      let t := P.evalScalars G
      have ht : ‖t-(P.pop k).θ‖ ≤ r := (lt_of_not_ge fun hh => hE.2 (Or.inl hh)).le
      funext i
      have hu : pick (P.pos k) (G i) ∉ N :=
        fun hi => hE.2 (Or.inr (Set.mem_iUnion.2 ⟨i,hE.1,hi⟩))
      have hrow := hex (pick (P.pos k) (G i)) hu (pick (P.deadAt dead k) (G i)) t ht
      change P.input k (P.embed dead c k t (pick (P.pos k) (G i)) (pick (P.deadAt dead k) (G i))) t =
        ∑ a ∈ P.same k, c k t a * P.inputAt a
          (P.embed dead c k t (pick (P.pos k) (G i)) (pick (P.deadAt dead k) (G i))) t at hrow
      rw [← (hc.1 n E hE.1).1 i] at hrow
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, xin_eq_inputAt]
      have hSelf (w : Row k) : GenX.restrRow (le_rfl : k ≤ k) w = w := rfl
      simpa only [Program.inputAt, dite_eq_left le_rfl, hSelf] using hrow

/-- Refine the exact-input event by the retained Gram cutoff before the zero update. -/
lemma zero_prefix_event (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (s : RowSupport P q k) (hc : q.Reconstruction P k s) (hsc : q.ResampledScalars P k)
    (hseed : SeedRates P q k) :
    ∃ T : ZeroPrefix P q k, ∀ n, T.event n ⊆ s.good n := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  obtain ⟨A,hsub⟩ := zero_prefix_core h hk hz s hc hsc hseed
  obtain ⟨B,hB,S,hS,hSrate,hGram⟩ := zero_gram_cutoff hP hk hseed
  let G (n : ℕ) := A.event n ∩ S n
  have hG : resRate (k := k) (fun n => Set.diff (P.resampled ⁻¹' q.event P) (G n)) := by
    apply Rate.FastRate.mono _ (A.high.add hSrate)
    intro n _
    refine (measure_mono (t := Set.diff (P.resampled ⁻¹' q.event P) (A.event n) ∪
      Set.diff (P.resampled ⁻¹' q.event P) (S n)) ?_).trans (measure_union_le _ _)
    intro E hE
    by_cases ha : E ∈ A.event n
    · exact Or.inr ⟨hE.1,fun hS => hE.2 ⟨ha,hS⟩⟩
    · exact Or.inl ⟨hE.1,ha⟩
  cases q with
  | restricted =>
    exact ⟨⟨⟨G,fun n => (A.borel n).inter (hS n).1,hG,trivial⟩,B,hB,
      fun n E hE => hGram n E hE.2⟩,fun n E hE => hsub n hE.1⟩
  | hybrid dead c =>
    exact ⟨⟨⟨G,fun n => (A.borel n).inter (hS n).1,hG,
      fun hl n E hE => A.exactInput hl n E hE.1⟩,B,hB,
      fun n E hE => hGram n E hE.2⟩,fun n E hE => hsub n hE.1⟩

private lemma valid_standing (h : q.Valid P K) : Standing P K := by
  cases q with
  | restricted => exact h.1
  | hybrid dead c => exact h.standing

/-- A zero innovation does not add any positive coordinate to an executed row. -/
lemma pick_resampled_zero {n : ℕ} (hz : P.pivot k = 0) (E : Fin n → Row (k+1)) (i : Fin n) :
    pick (P.pos (k+1)) (P.resampled E i) =
      zeroReducedLift P k hz (pick (P.pos k) (P.resampled (initCol E) i)) := by
  have hI : Fin.init (P.resampled E i) = P.resampled (initCol E) i :=
    Programs.Measurable.resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E i
  rw [← hI]
  exact (zeroReducedLift_pick hz (P.resampled E i)).symm

/-- Reduced coordinates do not change at a zero pivot; AC transports to the next support. -/
lemma zero_support (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    {s : RowSupport P q k} (T : ZeroPrefix P q k) (hsub : ∀ n, T.event n ⊆ s.good n) :
    ∃ s' : RowSupport P q (k+1), ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' q.event P := by
  let D (n : ℕ) : Set (Fin n → Row (k+1)) :=
    initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' q.event P
  have hP := valid_standing h
  refine ⟨⟨D, ?_, fun _ => Set.inter_subset_right, ?_, ?_⟩, fun _ => rfl⟩
  · intro n
    have hm : MeasurableSet (q.event P : Set (Fin n → Row (k+1))) := by
      cases q with
      | restricted => exact measurableSet_rankEvent_before hP n (k+1) hk
      | hybrid dead c => exact MeasurableSet.univ
    exact ((T.borel n).preimage (measurable_initCol n k)).inter
      (hm.preimage (measurable_resampled_before hP n (k+1) hk))
  · apply Rate.FastRate.mono _ (resRate_initCol T.high)
    intro n _
    apply measure_mono
    intro E hE
    exact ⟨init_col_event_of_mem hE.1, fun hT => hE.2 ⟨hT,hE.1⟩⟩
  · intro n B hmB hB i
    let b := zeroReducedLift P k hz
    let B₀ := b ⁻¹' B
    have hbm := measurable_zeroReducedLift hz
    have hm₀ := hmB.preimage hbm
    have h₀ : P.reducedLaw k B₀ = 0 := by
      rw [← Measure.map_apply hbm hmB, reducedLaw_zero_succ hP hk hz, hB]
    let A := s.good n ∩ {E | pick (P.pos k) (P.resampled E i) ∈ B₀}
    have hA : Limits.weightLaw n k A = 0 := s.ac n B₀ hm₀ h₀ i
    apply measure_mono_null (t := initCol ⁻¹' A) _ ?_
    · intro E hE
      exact ⟨hsub n hE.1.1, by
        change b (pick (P.pos k) (P.resampled (initCol E) i)) ∈ B
        dsimp only [b]
        rw [← pick_resampled_zero hz]
        exact hE.2⟩
    · have hi := Measure.le_map_apply (μ := Limits.weightLaw n (k+1))
        (measurable_initCol n k).aemeasurable A
      rw [weightLaw_map_initCol, hA] at hi
      exact le_antisymm hi bot_le

/-- At a zero pivot the reduced test rates come from the preceding reduced row, restricted if necessary. -/
lemma zero_reduced_rates (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0) (hs : q.Invariant P k) : q.ReducedRates P (k+1) := by
  intro g hm hg ε hε
  let b := zeroReducedLift P k hz
  have hb : Measurable b := measurable_zeroReducedLift hz
  have hMean : (∫ u, g (b u) ∂(P.reducedLaw k)) = ∫ v, g v ∂(P.reducedLaw (k+1)) := by
    rw [← reducedLaw_zero_succ (valid_standing h) hk hz, integral_map hb.aemeasurable hm.aestronglyMeasurable]
  have hPrev := hs.2.1 (g ∘ b) (hm.comp hb) (hg.comp b (norm_zeroReducedLift_le hz)) ε hε
  apply Rate.FastRate.mono _ (resRate_initCol hPrev)
  intro n _
  apply measure_mono
  intro E hE
  refine ⟨init_col_event_of_mem hE.1, ?_⟩
  change ε ≤ |avg (fun i => g (b (pick (P.pos k) (P.resampled (initCol E) i)))) -
    ∫ u, g (b u) ∂(P.reducedLaw k)|
  rw [hMean]
  simp_rw [b, ← pick_resampled_zero hz]
  exact hE.2

/-- An exact linear dependence among inputs is transported to the new output. -/
lemma resampled_zero_col {n : ℕ} (E : Fin n → Row (k+1)) {a : ℕ → ℝ}
    (hE : GenX.xin P.X (P.resampled (initCol E)) k =
      ∑ j ∈ P.same k, a j • GenX.xin P.X (P.resampled (initCol E)) j) (i : Fin n) :
    P.resampled E i (Fin.last k) = ∑ j ∈ P.same k, a j * eg (P.resampled (initCol E) i) j := by
  have hm : ∀ j ∈ P.same k, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
    fun j hj => (Programs.Measurable.mem_retained_iff.1 hj).imp_right And.left
  have he := Programs.Measurable.resGen_zero_innovation P.mat P.tr P.X E
    (G := P.resampled (initCol E)) rfl hm hE
  simpa only [Program.resampled, GenX.colOf, eg, Finset.sum_apply, Pi.smul_apply,
    smul_eq_mul, Nat.lt_succ_self, dite_eq_left, Fin.last] using congrFun he i

end TensorEngine.BorelFeedback
