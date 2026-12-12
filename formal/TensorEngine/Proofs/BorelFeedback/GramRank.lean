-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PrefixRank
import TensorEngine.Proofs.BorelFeedback.GramKernelNormalize
import TensorEngine.Proofs.BorelFeedback.TerminalAssembly
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.Normed.Module.FiniteDimension

open Finset Filter MeasureTheory
open scoped Topology ENNReal Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

private lemma mem_empiricalGram_ker {n k d : ℕ} {Y : Row k × Row L → Row d}
    {G : Fin n → Row k} {v : Row d}
    (hv : ∀ i, ∑ j, v j * Y (G i, P.evalScalars G) j = 0) :
    v ∈ matrixKer (empiricalGram P Y G) := by
  rw [matrixKer, LinearMap.mem_ker, Matrix.toLin'_apply]
  funext a
  let y (i : Fin n) := Y (G i, P.evalScalars G)
  change (∑ j, avg (fun i => y i a * y i j) * v j) = 0
  simp only [avg, Programs.Measurable.winAvg, Fin.isLt, if_true]
  calc
    (∑ j, (n:ℝ)⁻¹ * (∑ i, y i a * y i j) * v j) =
        ∑ j, ∑ i, (n:ℝ)⁻¹ * (y i a * (v j * y i j)) := by
      apply Finset.sum_congr rfl
      intro j _
      rw [Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = ∑ i, ((n:ℝ)⁻¹ * y i a) * ∑ j, v j * y i j := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
    _ = 0 := by simp [hv, y]

/-- A Gram matrix inherits the assumed lifted kernel by exact rowwise relation transfer. -/
lemma gram_kernel_inclusion (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y) {r : ℕ}
    {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v) :
    P.badRate K fun _ => {G |
      ¬ Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) ≤ matrixKer (empiricalGram P Y G)} := by
  obtain ⟨hvm, -, -, ρ, hρ, N, hmN, hN, hv⟩ := hv
  let B (a : Fin r) (n : ℕ) : Set (Idx M n → ℝ) :=
    (P.run n K) ⁻¹' {G | ∃ i : Fin n,
      0 ≠ ∑ j, v a (P.evalScalars G) j * Y (G i, P.evalScalars G) j}
  have hB (a : Fin r) : Rate.FastRate fun n => matsLaw M n (B a n) := by
    apply relation_from_feedback h hs (y := fun _ => 0) (Y := Y) (b := v a)
    exact ⟨measurable_const, hm, (hvm a).1, ρ, hρ, N, hmN, hN,
      fun u hu t ht => (hv u hu t ht a).symm⟩
  apply Rate.FastRate.mono _ (Rate.FastRate.finset_sum Finset.univ (fun a _ => hB a))
  intro n _
  refine (measure_mono (t := ⋃ a, B a n) ?_).trans (measure_iUnion_fintype_le _ _)
  intro x hx
  by_contra hn
  apply hx
  apply Submodule.span_le.2
  rintro _ ⟨a, rfl⟩
  apply mem_empiricalGram_ker
  intro i
  by_contra hi
  exact hn (Set.mem_iUnion.2 ⟨a, i, Ne.symm hi⟩)

/-- A small open neighborhood preserves a linearly independent set of matrix images. -/
private lemma exists_rank_tol {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    ∃ δ > 0, ∀ B : Matrix (Fin d) (Fin d) ℝ, (∀ i j, |B i j - A i j| < δ) → A.rank ≤ B.rank := by
  classical
  let R := LinearMap.range A.mulVecLin
  let b : Module.Basis (Fin A.rank) ℝ R := Module.finBasis ℝ R
  have hb (i : Fin A.rank) : ∃ v, A.mulVecLin v = (b i : Row d) := (b i).property
  choose v hv using hb
  let F (B : Matrix (Fin d) (Fin d) ℝ) := fun i : Fin A.rank => B.mulVecLin (v i)
  have hF : Continuous F := by
    refine continuous_pi fun i => continuous_pi fun a => ?_
    simp only [F, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct]
    exact continuous_finset_sum _ fun j _ => (continuous_id.matrix_elem a j).mul continuous_const
  have hLI : LinearIndependent ℝ (F A) := by
    simpa only [F, hv, Function.comp_def, Submodule.subtype_apply] using b.linearIndependent.map' R.subtype (by simp)
  have hLI' : ∀ᶠ B in 𝓝 A, LinearIndependent ℝ (F B) := (hF.tendsto A).eventually hLI.eventually
  obtain ⟨δ, hδ, h⟩ := Metric.eventually_nhds_iff_ball.1 hLI'
  refine ⟨δ, hδ, fun B hB => ?_⟩
  have hnorm : ‖B-A‖ < δ := (Matrix.norm_lt_iff hδ).2 fun i j => by
    simpa only [Matrix.sub_apply, Real.norm_eq_abs] using hB i j
  have hBa := h B (show B ∈ Metric.ball A δ from Metric.mem_ball.2 (by simpa only [dist_eq_norm] using hnorm))
  let F' (i : Fin A.rank) : LinearMap.range B.mulVecLin := ⟨F B i, v i, rfl⟩
  have hF' : LinearIndependent ℝ F' :=
    LinearIndependent.of_comp (LinearMap.range B.mulVecLin).subtype hBa
  have hcard : Fintype.card (Fin A.rank) ≤ Module.finrank ℝ (LinearMap.range B.mulVecLin) :=
    hF'.fintype_card_le_finrank
  rw [Fintype.card_fin] at hcard
  exact hcard

/-- Entrywise Gram convergence prevents the empirical rank from falling below the limiting rank. -/
lemma gram_rank_lower_rate (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y)
    (hg : ∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) :
    P.badRate K fun _ => {G | (empiricalGram P Y G).rank < (populationGram P Y).rank} := by
  obtain ⟨δ, hδ, hclose⟩ := exists_rank_tol (populationGram P Y)
  let B (a : Fin d × Fin d) (n : ℕ) : Set (Idx M n → ℝ) :=
    (P.run n K) ⁻¹' {G | δ ≤ |empiricalGram P Y G a.1 a.2 - populationGram P Y a.1 a.2|}
  have hB (a : Fin d × Fin d) : Rate.FastRate fun n => matsLaw M n (B a n) := by
    have hFm (j : Fin d) : Measurable (fun x => Y x j) := (measurable_pi_apply j).comp hm
    have hcomp (j : Fin d) : H1 (P.reducedLaw K) (P.pop K).θ (P.comp c (fun x => Y x j)) :=
      (deadOsc_empty_iff P c _).1 (hg j)
    have htest : (StagePolicy.hybrid ∅ c).Test P (fun x => Y x a.1 * Y x a.2) :=
      (deadOsc_empty_iff P c (fun x => Y x a.1 * Y x a.2)).2 (h1_product
        (reduced_probability_moments h.standing K le_rfl).2 (hcomp a.1) (hcomp a.2))
    have hr := (rates_of_feedback_stage (.hybrid ∅ c) h hs).2
      (fun x => Y x a.1 * Y x a.2) ((hFm a.1).mul (hFm a.2)) htest δ hδ
    simpa only [B, Program.badRate, StagePolicy.event, Set.univ_inter, Program.stat, empiricalGram, populationGram, Matrix.of_apply] using hr
  apply Rate.FastRate.mono _ (Rate.FastRate.finset_sum Finset.univ (fun a _ => hB a))
  intro n _
  refine (measure_mono (t := ⋃ a, B a n) ?_).trans (measure_iUnion_fintype_le _ _)
  intro x hx
  by_contra hn
  exact (not_lt_of_ge (hclose _ fun i j => lt_of_not_ge fun h => hn
    (Set.mem_iUnion.2 ⟨(i,j),h⟩))) hx

private lemma rank_add_ker_finrank {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    A.rank + Module.finrank ℝ (matrixKer A) = d := by
  have he : Matrix.toLin' A = A.mulVecLin := by
    ext v
    rfl
  rw [matrixKer,he]
  simpa [Matrix.rank] using A.mulVecLin.finrank_range_add_finrank_ker

/-- Combine rank lower bound, inclusion, and continuity of the independent lifts. -/
lemma gram_rank_of_inclusion (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} {r : ℕ} {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v)
    (hlower : P.badRate K fun _ => {G | (empiricalGram P Y G).rank < (populationGram P Y).rank})
    (hker : P.badRate K fun _ => {G |
      ¬ Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) ≤ matrixKer (empiricalGram P Y G)}) :
    LiftedGramRate P Y v := by
  classical
  let t₀ := (P.pop K).θ
  have hc : ContinuousAt (fun t a => v a t) t₀ := continuousAt_pi.2 fun a => (hv.1 a).2
  have hnear : ∀ᶠ t in 𝓝 t₀, LinearIndependent ℝ (fun a => v a t) :=
    hc.tendsto.eventually hv.2.1.eventually
  obtain ⟨δ, hδ, hindep⟩ := Metric.eventually_nhds_iff_ball.1 hnear
  have hrank {n : ℕ} (G : Fin n → Row K) (hG : ‖P.evalScalars G-t₀‖ < δ)
      (hA : (populationGram P Y).rank ≤ (empiricalGram P Y G).rank)
      (hB : Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) ≤ matrixKer (empiricalGram P Y G)) :
      (empiricalGram P Y G).rank = (populationGram P Y).rank ∧
        matrixKer (empiricalGram P Y G) = Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) := by
    have hLI := hindep (P.evalScalars G) (show P.evalScalars G ∈ Metric.ball t₀ δ from Metric.mem_ball.2 (by rwa [dist_eq_norm]))
    have h₁ : Module.finrank ℝ (matrixKer (populationGram P Y)) = r := by
      rw [← hv.2.2.1, finrank_span_eq_card hv.2.1, Fintype.card_fin]
    have h₂ : Module.finrank ℝ (Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G))) = r := by
      rw [finrank_span_eq_card hLI, Fintype.card_fin]
    have hB' := Submodule.finrank_mono hB
    have hA' := rank_add_ker_finrank (populationGram P Y)
    have hC' := rank_add_ker_finrank (empiricalGram P Y G)
    exact ⟨by omega, (Submodule.eq_of_le_of_finrank_le hB (by omega)).symm⟩
  have hsc : P.badRate K fun _ => {G | δ ≤ ‖P.evalScalars G-t₀‖} := by
    simpa [StagePolicy.event, t₀] using
      (rates_of_feedback_stage (.hybrid ∅ c) h hs).1 δ hδ
  refine Rate.FastRate.mono ?_ ((hlower.add hker).add hsc)
  intro n _
  refine (measure_mono (t := (_ ∪ _) ∪ _) ?_).trans ((measure_union_le _ _).trans
    (add_le_add (measure_union_le _ _) le_rfl))
  intro x hx
  by_contra H
  have hA : (populationGram P Y).rank ≤ (empiricalGram P Y (P.run n K x)).rank :=
    Nat.le_of_not_gt fun hlt => H (Or.inl (Or.inl hlt))
  have hB : Submodule.span ℝ (Set.range fun a => v a (P.evalScalars (P.run n K x))) ≤
      matrixKer (empiricalGram P Y (P.run n K x)) :=
    of_not_not (fun h => H (Or.inl (Or.inr h)))
  have ht : ‖P.evalScalars (P.run n K x)-t₀‖ < δ := lt_of_not_ge fun hh => H (Or.inr hh)
  obtain ⟨ha,hb⟩ := hrank (P.run n K x) ht hA hB
  exact hx.elim (fun h => h ha) (fun h => h hb)

lemma lifted_gram_stability (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y)
    (hg : ∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) {r : ℕ}
    {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v) : LiftedGramRate P Y v :=
  gram_rank_of_inclusion h hs hv (gram_rank_lower_rate h hs hm hg) (gram_kernel_inclusion h hs hm hv)

lemma truncated_borel_gram (h : ConstantHyp P K) (hs : (StagePolicy.hybrid ∅ (fun j _ => P.coef j)).Invariant P K)
    {Y : Row K → Row d} (hY : Measurable Y) :
    P.badRate K fun _ => {G |
      matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
      (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)} := by
  classical
  let Z := normalizedFeatures Y
  let F : Row K × Row L → Row d := fun x => Z x.1
  let A := populationGram P F
  let R := matrixKer A
  let r := Module.finrank ℝ R
  let b : Module.Basis (Fin r) ℝ R := Module.finBasis ℝ R
  let v (i : Fin r) (_ : Row L) : Row d := (b i : Row d)
  letI : IsProbabilityMeasure (P.pop K).law := (probability_moments_pop h.standing K le_rfl).1
  have hZm : Measurable Z := measurable_normalizedFeatures hY
  have hF : Measurable F := hZm.comp measurable_fst
  have hZ (u : Row K) (i : Fin d) : |Z u i| ≤ 1 := normalizedFeatures_bound Y u i
  have hR (w : Row d) : w ∈ R ↔ ∀ᵐ u ∂(P.pop K).law, ∑ j, w j * Y u j = 0 := by
    refine (bounded_populationGram_ker_iff hZm hZ w).trans ⟨?_,?_⟩
    · exact fun hv => hv.mono fun u h => (normalized_dot_zero_iff Y u w).1 h
    · exact fun hv => hv.mono fun u h => (normalized_dot_zero_iff Y u w).2 h
  have hKernel : borelKernel P Y = R := by
    unfold borelKernel
    rw [show {w : Row d | ∀ᵐ u ∂(P.pop K).law, ∑ j, w j*Y u j = 0} = (R : Set (Row d)) by
      ext w
      exact (hR w).symm,Submodule.span_eq]
  have hSpan : Submodule.span ℝ (Set.range fun i => v i (P.pop K).θ) = R := by
    refine le_antisymm (Submodule.span_le.2 (by
      rintro _ ⟨i,rfl⟩
      exact (b i).property)) ?_
    intro w hw
    let w' : R := ⟨w,hw⟩
    have he : (∑ i, b.repr w' i • (b i : Row d)) = w :=
      by simpa only [map_sum, map_smul, Submodule.subtype_apply] using congrArg R.subtype (b.sum_repr w')
    rw [← he]
    exact Submodule.sum_mem _ fun i _ => Submodule.smul_mem _ _
      (Submodule.subset_span ⟨i,rfl⟩)
  let N (i : Fin r) : Set (Row (Fintype.card ↑(P.pos K))) :=
    {u | ∑ j, v i (P.pop K).θ j * Z (P.frozenEmbed K u) j ≠ 0}
  have hmN (i : Fin r) : MeasurableSet (N i) := by
    have hh : Measurable (fun u => ∑ j, v i (P.pop K).θ j * Z (P.frozenEmbed K u) j) :=
      Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp
        (hZm.comp (measurable_frozen_embed P K))).const_mul _
    exact (measurableSet_eq_fun hh measurable_const).compl
  have hNull (i : Fin r) : P.reducedLaw K (N i) = 0 := by
    let S : Set (Row K) := {u | ∑ j, v i (P.pop K).θ j * Z u j ≠ 0}
    have hm : MeasurableSet S := (measurableSet_eq_fun
      (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp hZm).const_mul _)
      measurable_const).compl
    have hZero := (bounded_populationGram_ker_iff hZm hZ (v i (P.pop K).θ)).1 (b i).property
    change P.reducedLaw K (P.frozenEmbed K ⁻¹' S) = 0
    rw [← Measure.map_apply (measurable_frozen_embed P K) hm,
      reduced_frozen_pushforward h.standing K le_rfl]
    exact ae_iff.1 hZero
  have hLifts : KernelLifts P (fun j _ => P.coef j) F v := by
    refine ⟨fun _ => ⟨measurable_const,continuousAt_const⟩,?_,hSpan,
      1,one_pos,⋃ i, N i,MeasurableSet.iUnion hmN,measure_iUnion_null_iff.2 hNull,?_⟩
    · exact b.linearIndependent.map' R.subtype (by simp)
    · intro u hu t ht i
      have hni : u ∉ N i := fun h => hu (Set.mem_iUnion.2 ⟨i,h⟩)
      exact not_not.1 hni
  have hTest (j : Fin d) : (StagePolicy.hybrid ∅ (fun a _ => P.coef a)).Test P (fun x => F x j) := by
    have hm := (measurable_pi_apply j).comp hZm
    have hg : Programs.Measurable.PolyBounded (fun u => Z u j) :=
      ⟨1,0,fun u => by simpa using hZ u j⟩
    exact (deadOsc_empty_iff P _ _).2
      (fixed_h1_comp h.standing le_rfl (h1_parameterFree hm hg _ _))
  have hRate := lifted_gram_stability (constant_hyp_to_hyp h) hs hF hTest hLifts
  apply Rate.FastRate.mono _ hRate
  intro n hn
  apply measure_mono
  intro x hx
  let G := P.run n K x
  by_contra h
  have hxNorm : matrixKer (empiricalGram P F G) = R := by
    have hK : matrixKer (empiricalGram P F G) =
        Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) := not_not.1 (not_or.1 h).2
    exact hK.trans hSpan
  have hEq : matrixKer (empiricalGram P (fun x => Y x.1) G) = matrixKer (empiricalGram P F G) := by
    ext w
    rw [empiricalGram_ker_iff (by omega), empiricalGram_ker_iff (by omega)]
    exact ⟨fun hw i => (normalized_dot_zero_iff Y (G i) w).2 (hw i),
      fun hw i => (normalized_dot_zero_iff Y (G i) w).1 (hw i)⟩
  have hk : matrixKer (empiricalGram P (fun x => Y x.1) G) = borelKernel P Y :=
    hEq.trans (hxNorm.trans hKernel.symm)
  have hr := rank_add_ker_finrank (empiricalGram P (fun x => Y x.1) G)
  rw [hk] at hr
  have hRank : (empiricalGram P (fun x => Y x.1) G).rank =
      d - Module.finrank ℝ (borelKernel P Y) := by omega
  exact hx.elim (fun h => h hk) (fun h => h hRank)

end TensorEngine.BorelFeedback
