-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveMomentCutoff
import TensorEngine.Proofs.BorelFeedback.PositiveBias
import TensorEngine.Proofs.BorelFeedback.PrefixEventTransport
import TensorEngine.Proofs.BorelFeedback.ProgramResampling

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK)

/-- Integrate the centered conditional fluctuation estimate on the moment cutoff event. -/
lemma positive_conditional_fluctuation (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g)
    (hM : ∀ s : ℕ, ConditionalMomentCutoff P T g s) :
    ∀ ε > 0, resRate (k := k+1) fun n => initCol ⁻¹' T.event n ∩ {E |
      ε ≤ |avg (fun i => reducedTest P g (P.resampled E i) -
        condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) (initCol E) i)|} := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  have hF : Measurable (reducedTest P g) :=
    hm.comp (measurable_pick _)
  have hSX : ∀ j ∈ P.same k, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
    fun j hj => (Programs.Measurable.mem_retained_iff.1 hj).imp_right And.left
  have hSU : ∀ j ∈ P.opposite k, j < k ∧ cls P.mat P.tr j = oppClass P.mat P.tr k :=
    fun j hj => (Programs.Measurable.mem_retained_iff.1 hj).imp_right And.left
  intro ε hε s
  obtain ⟨C, U, hU, hbad, hmoment⟩ := hM s
  obtain ⟨A, hA, hAU⟩ := resRate_initCol hbad s
  let B := ENNReal.ofReal (Programs.Measurable.concG s C ε)
  refine ⟨A+B, ENNReal.add_ne_top.2 ⟨hA, ENNReal.ofReal_ne_top⟩, fun n hn => ?_⟩
  let D : Set (Fin n → Row (k+1)) := {E |
    ε ≤ |avg (fun i => reducedTest P g (P.resampled E i) -
      condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) (initCol E) i)|}
  have hRes : GenX.resGen P.mat P.tr (clippedInput P K) (n := n) k = P.resampled :=
    resampled_clippedInput P K n k hk.le
  have hRes' : GenX.resGen P.mat P.tr (clippedInput P K) (n := n) (k+1) = P.resampled :=
    resampled_clippedInput P K n (k+1) hk
  have hXin (E : Fin n → Row k) : GenX.xin (clippedInput P K) (P.resampled E) =
      GenX.xin P.X (P.resampled E) := xin_clippedInput P hk _
  have hCond (E : Fin n → Row k) (i : Fin n) :
      condF P.mat P.tr (clippedInput P K) (P.same k) (P.opposite k) (reducedTest P g) E i =
        condF P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i := by
    unfold condF Programs.Measurable.condMean Programs.Measurable.condScale
    simp only [hRes, hXin] <;> rfl
  have hCondK (E : Fin n → Row k) (i : Fin n) :
      condK P.mat P.tr (clippedInput P K) (P.same k) (P.opposite k) (reducedTest P g) E i =
        condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i := by
    unfold condK
    rw [hCond]
  have hFl : Limits.weightLaw n (k+1) (initCol ⁻¹' U n ∩ D) ≤ B / (n : ℝ≥0∞)^s := by
    change _ ≤ ENNReal.ofReal _ / _
    rw [← Rate.ofReal_div_pow _ (by omega : n ≠ 0) s]
    have hg' (E : Fin n → Row k) (hE : E ∈ U n) :
        GoodPrefix P.mat P.tr (clippedInput P K) (P.same k) (P.opposite k) E := by
      unfold GoodPrefix
      simp only [hRes, hXin]
      exact T.basis n E ((hU n).2 hE)
    have hl (E : Fin n → Row k) (hE : E ∈ U n) (i : Fin n) :
        projU (GenX.xin (clippedInput P K) (GenX.resGen P.mat P.tr (clippedInput P K) k E))
          (P.opposite k) i i ≤ 1 / 2 := by
      rw [hRes, hXin]
      exact T.leverage n E ((hU n).2 hE) i
    have hf := Programs.Measurable.cond_fluct_le (measurable_clippedInput hP)
      (hU n).1 hSX hSU hg' hl hF s (fun E hE i _ => by rw [hCond]; exact (hmoment n E hE).1 i)
      hε (le_refl n) (Mb := C) (fun E hE => by simp_rw [hCond]; exact (hmoment n E hE).2)
    simpa only [D, hRes', hCondK] using hf
  have hsub : initCol ⁻¹' T.event n ∩ D ⊆ (initCol ⁻¹' (T.event n \ U n)) ∪ (initCol ⁻¹' U n ∩ D) := by
    intro E hE
    by_cases hu : initCol E ∈ U n
    · exact Or.inr ⟨hu, hE.2⟩
    · exact Or.inl ⟨hE.1, hu⟩
  exact ((measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add (hAU n hn) hFl))).trans_eq ENNReal.add_div.symm

/-- Split the final deviation into prefix failure, centered fluctuation and conditional bias. -/
lemma positive_rate_of_parts (q : StagePolicy L) (P : Program M L) (k : ℕ) (T : PositivePrefix P q k)
    (hparts : ∀ g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ, Measurable g → PolyBounded g → ∀ ε > 0,
      (resRate (k := k+1) fun n => initCol ⁻¹' T.event n ∩ {E |
        ε ≤ |avg (fun i => reducedTest P g (P.resampled E i) -
          condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) (initCol E) i)|}) ∧
      (resRate (k := k) fun n => T.event n ∩ {E | ε ≤
        |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i)
        - ∫ u, g u ∂(P.reducedLaw (k+1))|})) : q.ReducedRates P (k+1) := by
  intro g hm hg ε hε
  have hε2 : 0 < ε / 2 := half_pos hε
  obtain ⟨hfluct, hbias⟩ := hparts g hm hg (ε / 2) hε2
  refine Rate.FastRate.mono ?_ (Rate.FastRate.add
    (Rate.FastRate.add (resRate_initCol T.high) hfluct) (resRate_initCol hbias))
  intro n _
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans
    (add_le_add (measure_union_le _ _) le_rfl))
  intro E hE
  by_contra H
  have hOld := init_col_event_of_mem (q := q) hE.1
  have hT : initCol E ∈ T.event n := by
    by_contra hnot
    exact H (Or.inl (Or.inl ⟨hOld, hnot⟩))
  let x := avg (fun i => g (pick (P.pos (k+1)) (P.resampled E i)))
  let y := avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k)
    (reducedTest P g) (initCol E) i)
  let z := ∫ u, g u ∂(P.reducedLaw (k+1))
  have hx : |x-y| < ε / 2 := by
    apply lt_of_not_ge
    intro hn
    exact H (Or.inl (Or.inr ⟨hT, by
      change ε / 2 ≤ |avg (fun i => reducedTest P g (P.resampled E i) -
        condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) (initCol E) i)|
      simpa only [x, y, reducedTest, avg, TensorEngine.Programs.Measurable.winAvg_sub] using hn⟩))
  have hy : |y-z| < ε / 2 := lt_of_not_ge (fun hn => H (Or.inr ⟨hT, hn⟩))
  have hEdev : ε ≤ |x-z| := hE.2
  have ht : |x-z| ≤ |x-y|+|y-z| := abs_sub_le _ _ _
  linarith

lemma positive_reduced_rates (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k) :
    q.ReducedRates P (k+1) :=
  positive_rate_of_parts q P k T fun _ hm hg _ hε =>
    ⟨positive_conditional_fluctuation h hk hp hs hseed T hm hg
        (positive_conditional_moments h hk hp hs hseed T T.sub hm hg) _ hε,
      positive_conditional_bias h hk hp hs hseed T T.sub hm hg _ hε⟩

end TensorEngine.BorelFeedback
