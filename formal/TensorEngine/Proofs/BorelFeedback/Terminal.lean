-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.ProgramResampling
import TensorEngine.Proofs.BorelFeedback.RankEventMeasurability
import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.ProgramsAS.InvSq

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L}

/-- Finite resampling preserves Borel event probabilities at every executed prefix. -/
lemma resampled_event_rate_before {k : ℕ} (h : Standing P K) (hk : k ≤ K)
    {B : ∀ n, Set (Fin n → Row k)} (hm : ∀ n, MeasurableSet (B n))
    (hr : resRate (k := k) (fun n => P.resampled ⁻¹' B n)) :
    P.badRate k B := by
  apply Rate.FastRate.mono _ hr
  intro n _
  have hRun := measurable_run_before h n k hk
  have hRes := measurable_resampled_before h n k hk
  apply le_of_eq
  rw [← Measure.map_apply hRun (hm n), run_resampled_law h n k hk, Measure.map_apply hRes (hm n)]

lemma resampled_event_rate (h : Standing P K) {B : ∀ n, Set (Fin n → Row K)}
    (hm : ∀ n, MeasurableSet (B n))
    (hr : resRate (k := K) (fun n => P.resampled ⁻¹' B n)) :
    P.badRate K B :=
  resampled_event_rate_before h le_rfl hm hr

private lemma policy_event_borel (h : Standing P K) (q : StagePolicy L) (n : ℕ) :
    MeasurableSet (q.event P : Set (Fin n → Row K)) := by
  cases q with
  | restricted => exact measurableSet_rankEvent_before h n K le_rfl
  | hybrid dead c => exact MeasurableSet.univ

lemma scalar_dev_borel (h : Standing P K) (q : StagePolicy L) (n : ℕ) (ε : ℝ) :
    MeasurableSet ((q.event P : Set (Fin n → Row K)) ∩
      {G | ε ≤ ‖P.evalScalars G - (P.pop K).θ‖}) := by
  exact (policy_event_borel h q n).inter (measurableSet_le measurable_const
    ((measurable_evalScalars h n K).sub_const (P.pop K).θ).norm)

lemma test_dev_borel (h : Standing P K) (q : StagePolicy L) (n : ℕ) (ε : ℝ)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) :
    MeasurableSet ((q.event P : Set (Fin n → Row K)) ∩
      {G | ε ≤ |P.stat F G - P.center F|}) := by
  have hs : Measurable (P.stat (n := n) F) := by
    unfold Program.stat
    exact Programs.Measurable.measurable_winAvg n fun i =>
      hFm.comp ((measurable_pi_apply i).prodMk (measurable_evalScalars h n K))
  exact (policy_event_borel h q n).inter (measurableSet_le measurable_const
    (hs.sub_const (P.center F)).abs)

/-- The restricted mode transfers its test using an empirical embedding close to the frozen surrogate. -/
lemma restricted_transfer_at (h : (StagePolicy.restricted (L := L)).Valid P K) (hk : k ≤ K)
    (s : RowSupport P (.restricted (L := L)) k) (hRec : s.Restricted)
    (hReduced : (StagePolicy.restricted (L := L)).ReducedRates P k)
    (t : ∀ n, (Fin n → Row k) → Row L)
    (hSc : ∀ ε > 0, resRate (k := k) fun n =>
      (P.resampled ⁻¹' P.rankEvent) ∩ {E | ε ≤ ‖t n E - (P.pop k).θ‖})
    {F : Row k × Row L → ℝ} (hFm : Measurable F) (hf : P.osc F) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' (P.rankEvent : Set (Fin n → Row k))) ∩
      {E | ε ≤ |avg (fun i => F (P.resampled E i,t n E)) - P.center F|} := by
  classical
  obtain ⟨A, hAm, hA, hAr⟩ := hRec
  obtain ⟨r₀, C, p, N, D, hD⟩ := hf
  let A₀ := P.surrogate Set.univ k
  let g (u : Row (Fintype.card ↑(P.pos k))) := F (P.merge k u (A₀ u), (P.pop k).θ)
  have hν := (reduced_probability_moments h.1 k hk).2
  have hfr (u : Row (Fintype.card ↑(P.pos k))) : P.merge k u (A₀ u) = P.frozenEmbed k u :=
    (exact_zero_map_merge (P := P) (c := fun j _ => P.coef j) k 0 u).symm
  have hμ : (∫ u, g u ∂(P.reducedLaw k)) = P.center F := by
    have hm : Measurable (fun u : Row k => F (u,(P.pop k).θ)) :=
      hFm.comp (measurable_id.prodMk measurable_const)
    unfold Program.center
    rw [← reduced_frozen_pushforward h.1 k hk,
      integral_map (measurable_frozen_embed P k).aemeasurable hm.aestronglyMeasurable]
    simp only [g, hfr] <;> rfl
  have hlocal := (borel_feedback_cutoff hν hD).2
    (fun _ => A₀) measurable_const continuousAt_const rfl
  obtain ⟨hgm, r, hr, C', p', hg⟩ := hlocal.1
  have hgM : Measurable g := hgm.comp (measurable_id.prodMk measurable_const)
  have hgP : Programs.Measurable.PolyBounded g :=
    ⟨C', p', fun u => hg u _ (by simpa using hr.le)⟩
  obtain ⟨hEnv, hCut⟩ := cutoff_bound hν hD
  intro ε hε
  have h₄ : 0 < ε / 4 := by positivity
  have h₂ : 0 < ε / 2 := by positivity
  have hpos : ∀ᶠ δ : ℝ in 𝓝[Set.Ioi 0] 0, 0 < δ := self_mem_nhdsWithin
  have hmax : ∀ᶠ δ : ℝ in 𝓝[Set.Ioi 0] 0, δ ≤ min (r₀^2) 1 :=
    nhdsWithin_le_nhds (Iic_mem_nhds hEnv.positive)
  have hsmall : ∀ᶠ δ : ℝ in 𝓝[Set.Ioi 0] 0,
      (∫ u, cutoff A₀ C p D δ u ∂(P.reducedLaw k)) < ε/4 :=
    (tendsto_order.1 hEnv.vanishes).2 _ h₄
  obtain ⟨δ,⟨hδ,hdmax⟩,hmean⟩ := ((hpos.and hmax).and hsmall).exists
  let D' := cutoff A₀ C p D δ
  obtain ⟨D₁, pd, hDb⟩ := hEnv.bound
  obtain ⟨hDm, hDb'⟩ := hDb δ hδ hdmax
  have hDp : Programs.Measurable.PolyBounded D' :=
    ⟨D₁,pd,fun u => by rw [abs_of_nonneg (hDb' u).1]; exact (hDb' u).2⟩
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' P.rankEvent
  let Z (n : ℕ) : Set (Fin n → Row k) :=
    ⋃ i : Fin n, s.good n ∩ {E | pick (P.pos k) (P.resampled E i) ∈ N}
  have hZ (n : ℕ) : Limits.weightLaw n k (Z n) = 0 :=
    measure_iUnion_null_iff.2 fun i => s.ac n N hD.nullMeas hD.null i
  let V (n : ℕ) (E : Fin n → Row k) := A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j))
  let u (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.pos k) (P.resampled E i)
  let BA (n : ℕ) := Q n ∩ {E | δ ≤ ‖V n E-A₀‖}
  let Bt (n : ℕ) := Q n ∩ {E | δ ≤ ‖t n E-(P.pop k).θ‖}
  let BD (n : ℕ) := Q n ∩ {E | ε/4 ≤ |avg (fun i => D' (u n E i)) -
    ∫ w, D' w ∂(P.reducedLaw k)|}
  let Bg (n : ℕ) := Q n ∩ {E | ε/2 ≤ |avg (fun i => g (u n E i)) -
    ∫ w, g w ∂(P.reducedLaw k)|}
  have hBA : resRate BA := hAr δ hδ
  have hBt : resRate Bt := hSc δ hδ
  have hBD : resRate BD := hReduced D' hDm hDp _ h₄
  have hBg : resRate Bg := hReduced g hgM hgP _ h₂
  apply Rate.FastRate.mono _ ((((s.high.add hBA).add hBt).add hBD).add hBg)
  intro n _
  refine ((measure_mono (t := (((((Q n \ s.good n) ∪ BA n) ∪ Bt n) ∪ BD n) ∪ Bg n) ∪ Z n)
    ?_).trans (measure_union_le _ _)).trans ?_
  · intro E hE
    by_contra H
    have hgood : E ∈ s.good n := by
      by_contra h
      exact H (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl ⟨hE.1,h⟩)))))
    have hAn : ‖V n E-A₀‖ ≤ δ := le_of_lt (lt_of_not_ge fun h =>
      H (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hE.1,h⟩))))))
    have htn : ‖t n E-(P.pop k).θ‖ ≤ δ := le_of_lt (lt_of_not_ge fun h =>
      H (Or.inl (Or.inl (Or.inl (Or.inr ⟨hE.1,h⟩)))))
    have hDsmall : avg (fun i => D' (u n E i)) < ε/2 := by
      have h : |avg (fun i => D' (u n E i)) - ∫ w, D' w ∂(P.reducedLaw k)| < ε/4 :=
        lt_of_not_ge fun h => H (Or.inl (Or.inl (Or.inr ⟨hE.1,h⟩)))
      have hself := le_abs_self (avg (fun i => D' (u n E i)) -
        ∫ w, D' w ∂(P.reducedLaw k))
      have hmean' : (∫ w, D' w ∂(P.reducedLaw k)) < ε/4 := hmean
      linarith
    have hgs : |avg (fun i => g (u n E i)) - P.center F| < ε/2 := by
      rw [← hμ]
      exact lt_of_not_ge fun h => H (Or.inl (Or.inr ⟨hE.1,h⟩))
    have hrow (i : Fin n) : |F (P.resampled E i,t n E) - g (u n E i)| ≤ D' (u n E i) := by
      have hu : u n E i ∉ N := fun hi => H (Or.inr (Set.mem_iUnion.2 ⟨i,hgood,hi⟩))
      have he := hA n E hgood i
      have hh := hCut δ hδ hdmax (u n E i) hu (V n E) hAn (t n E) htn
      change P.resampled E i = P.merge k (u n E i) (V n E (u n E i)) at he
      rw [he]
      exact hh
    have hAvg : |avg (fun i => F (P.resampled E i,t n E)) - avg (fun i => g (u n E i))| ≤
        avg (fun i => D' (u n E i)) := by
      unfold avg
      rw [← Programs.Measurable.winAvg_sub]
      exact (Programs.Measurable.abs_winAvg_le _ _).trans
        (Programs.Measurable.winAvg_mono _ fun i _ => hrow i)
    have hd := (abs_sub_le _ _ _).trans_lt (add_lt_add (hAvg.trans_lt hDsmall) hgs)
    have hLarge : ε ≤ |avg (fun i => F (P.resampled E i,t n E)) - P.center F| := hE.2
    linarith
  · rw [hZ, add_zero]
    exact (measure_union_le _ _).trans (add_le_add
      ((measure_union_le _ _).trans (add_le_add
        ((measure_union_le _ _).trans (add_le_add
          (measure_union_le _ _) le_rfl)) le_rfl)) le_rfl)

lemma restricted_terminal_rate_before (h : (StagePolicy.restricted (L := L)).Valid P K) (hk : k ≤ K)
    (hs : (StagePolicy.restricted (L := L)).Invariant P k)
    {F : Row k × Row L → ℝ} (hFm : Measurable F) (hf : P.osc F) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' (P.rankEvent : Set (Fin n → Row k))) ∩
      {E | ε ≤ |P.stat F (P.resampled E) - P.center F|} := by
  obtain ⟨s,hRec⟩ := hs.1
  exact restricted_transfer_at h hk s hRec hs.2.1 (fun _ E => P.evalScalars (P.resampled E)) hs.2.2 hFm hf

lemma restricted_terminal_rate (h : (StagePolicy.restricted (L := L)).Valid P K)
    (hs : (StagePolicy.restricted (L := L)).Invariant P K)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) (hf : P.osc F) :
    ∀ ε > 0, resRate (k := K) fun n => (P.resampled ⁻¹' (P.rankEvent : Set (Fin n → Row K))) ∩
      {E | ε ≤ |P.stat F (P.resampled E) - P.center F|} :=
  restricted_terminal_rate_before h le_rfl hs hFm hf

/-- One test's almost-sure limit on arbitrary width couplings. -/
lemma as_test_from_rate {F : Row K × Row L → ℝ} (ht : TestRate P (fun _ => Set.univ) F)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n K (W n w))) atTop (𝓝 (P.center F)) := by
  refine TensorEngine.ProgramsAS.ae_tendsto_of_invSq
    (μ := matsLaw M) (X := fun n W' => P.stat F (P.run n K W')) (c := P.center F)
    (fun ε hε => ?_) μ W hc.1 hc.2
  simpa only [Program.badRate, Set.univ_inter, Set.preimage_ofPred_eq] using (ht ε hε).invSqRate

/-- Combine the scalar coordinate rate and first Borel–Cantelli to get a.s. norm convergence. -/
lemma as_scalars_from_rate (ht : ScalarRate (k := K) P (fun _ => Set.univ))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ w ∂μ, Tendsto (fun n => P.evalScalars (P.run n K (W n w))) atTop (𝓝 (P.pop K).θ) := by
  have hr : ∀ ε > 0, TensorEngine.Rate.InvSqRate fun n =>
      matsLaw M n {W' | ε ≤ ‖P.evalScalars (P.run n K W') - (P.pop K).θ‖} := by
    intro ε hε
    simpa only [Program.badRate, Set.univ_inter, Set.preimage_ofPred_eq] using (ht ε hε).invSqRate
  have hh := TensorEngine.ProgramsAS.ae_tendsto_of_invSq (μ := matsLaw M)
    (X := fun n W' => ‖P.evalScalars (P.run n K W') - (P.pop K).θ‖) (c := 0)
    (fun ε hε => by simpa only [sub_zero, abs_of_nonneg (norm_nonneg _)] using hr ε hε) μ W hc.1 hc.2
  exact hh.mono fun _ hw => tendsto_iff_norm_sub_tendsto_zero.2 hw

lemma as_of_test_and_scalar_rate {F : Row K × Row L → ℝ} (_h : Standing P K) (_hF : Measurable F)
    (ht : TestRate P (fun _ => Set.univ) F) (hs : ScalarRate (k := K) P (fun _ => Set.univ)) : ASLimit P F :=
  fun μ W hc => (as_test_from_rate ht μ W hc).and (as_scalars_from_rate hs μ W hc)

end TensorEngine.BorelFeedback
