-- owner: F2-S-G5sq
import TensorEngine.Proofs.BorelFeedback.ModeModel
import TensorEngine.Proofs.BorelFeedback.ExactReduction

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

open TensorEngine.ProgramsModes

lemma packed_rows_measurable (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ n, Measurable ((P.modeModel K hp).row n) := by
  intro n
  have hr := measurable_run_before h n K le_rfl
  exact measurable_pi_iff.2 fun i => (Fin.continuous_append K L).measurable.comp
    (((measurable_pi_apply i).comp hr).prodMk ((measurable_evalScalars h n K).comp hr))

lemma packed_limit_measurable (hp : IsProbabilityMeasure (P.pop K).law) :
    Measurable (P.modeModel K hp).limitRow := by
  exact (Fin.continuous_append K L).measurable.comp (measurable_id.prodMk measurable_const)

private lemma continuous_merge (P : Program M L) (k : ℕ) :
    Continuous (fun x : Row (Fintype.card ↑(P.pos k)) × Row (Fintype.card ↑(P.deadAt Set.univ k)) =>
      P.merge k x.1 x.2) := by
  refine continuous_pi fun j => ?_
  unfold Program.merge picked
  split_ifs <;> fun_prop

private lemma norm_merge_le (P : Program M L) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    ‖P.merge k u v‖ ≤ ‖u‖ + ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  unfold Program.merge picked
  split_ifs
  all_goals first
    | exact (norm_le_pi_norm u _).trans (le_add_of_nonneg_right (norm_nonneg v))
    | exact (norm_le_pi_norm v _).trans (le_add_of_nonneg_left (norm_nonneg u))
    | simpa only [norm_zero] using (add_nonneg (norm_nonneg u) (norm_nonneg v))

lemma packed_limit_moments (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ p : ℕ, Integrable (fun x => (1 + ‖(P.modeModel K hp).limitRow x‖)^p) (P.modeModel K hp).noise := by
  intro p
  have hm := (probability_moments_pop h K le_rfl).2 p
  let t := (P.pop K).θ
  change Integrable (fun u => (1 + ‖Fin.append u t‖) ^ p) (P.pop K).law
  have hF : Measurable fun u : Row K => (1 + ‖Fin.append u t‖) ^ p :=
    (((Fin.continuous_append K L).comp (continuous_id.prodMk continuous_const)).measurable.norm.const_add 1).pow_const _
  refine (hm.const_mul ((1 + ‖t‖) ^ p)).mono' hF.aestronglyMeasurable (ae_of_all _ fun u => ?_)
  rw [Real.norm_of_nonneg (by positivity), ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (by
    nlinarith [norm_append_le u t, mul_nonneg (norm_nonneg u) (norm_nonneg t)]) _

lemma packed_exchangeable (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law)
    (he : AugmentedExchangeable P K) :
    ∀ n, Blocks.Exchangeable (((P.modeModel K hp).law n).map ((P.modeModel K hp).row n)) := by
  intro n π
  let pack (G : Fin n → Row K × Row L) (i : Fin n) := Fin.append (G i).1 (G i).2
  have hm : Measurable pack := measurable_pi_iff.2 fun i =>
    (Fin.continuous_append K L).measurable.comp (measurable_pi_apply i)
  have ha : Measurable (P.augmented n K) := by
    have hr := measurable_run_before h n K le_rfl
    exact measurable_pi_iff.2 fun i =>
      ((measurable_pi_apply i).comp hr).prodMk ((measurable_evalScalars h n K).comp hr)
  have hπ (d : ℕ) : Measurable (fun G : Fin n → Row d => fun i => G (π i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
  have hπ' : Measurable (fun G : Fin n → Row K × Row L => fun i => G (π i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
  have he' : (fun G : Fin n → Row (K+L) => fun i => G (π i)) ∘ pack =
      pack ∘ (fun G : Fin n → Row K × Row L => fun i => G (π i)) := rfl
  change ((matsLaw M n).map (pack ∘ P.augmented n K)).map
      (fun G : Fin n → Row (K+L) => fun i => G (π i)) =
    (matsLaw M n).map (pack ∘ P.augmented n K)
  simp only [← Measure.map_map hm ha]
  let μ := (matsLaw M n).map (P.augmented n K)
  let ρ (G : Fin n → Row K × Row L) (i : Fin n) := G (π i)
  calc
    _ = μ.map ((fun G : Fin n → Row (K+L) => fun i => G (π i)) ∘ pack) :=
      Measure.map_map (hπ (K+L)) hm
    _ = μ.map (pack ∘ ρ) := congrArg (fun f => μ.map f) he'
    _ = (μ.map ρ).map pack := (Measure.map_map (μ := μ) hm hπ').symm
    _ = μ.map pack := congrArg (fun ν => ν.map pack) (he n π)

/-- Packed pseudo-Lipschitz observables have a polynomial radius envelope before exact reconstruction. -/
lemma packed_pseudoLipschitz_osc (h : Standing P K) {f : Row (K+L) → ℝ}
    {C : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f C p) :
    P.osc (fun x => f (Fin.append x.1 x.2)) := by
  let D := Fintype.card ↑(P.pos K)
  let E := Fintype.card ↑(P.deadAt Set.univ K)
  let A := P.surrogate Set.univ K
  let t₀ := (P.pop K).θ
  let pack (u : Row D) (v : Row E) (t : Row L) := Fin.append (P.merge K u v) t
  have hm := (reduced_probability_moments h K le_rfl).2
  let Q := 4 + 2 * ‖A‖ + 2 * ‖t₀‖
  let S := |C| * Q ^ p
  have hS : 0 ≤ S := by
    dsimp [S, Q]
    positivity
  let G (u : Row D) := (1 + ‖u‖) ^ p
  have hG : Measurable G := by
    dsimp [G]
    fun_prop
  have hEnv : Envelope (P.reducedLaw K) 1 (fun r u => (S*r) * G u) := by
    refine ⟨zero_lt_one, ⟨S, p, ?_⟩, fun r _ _ => (hm p).const_mul (S*r), ?_⟩
    · intro r hr hrr
      refine ⟨hG.const_mul _, fun u => ?_⟩
      have h0 : 0 ≤ G u := by
        dsimp [G]
        positivity
      exact ⟨mul_nonneg (mul_nonneg hS hr.le) h0, mul_le_mul_of_nonneg_right (by nlinarith) h0⟩
    · simp_rw [integral_const_mul]
      have hc : Continuous (fun r : ℝ => (S*r) * ∫ u, G u ∂(P.reducedLaw K)) :=
        (continuous_const.mul continuous_id).mul continuous_const
      have ht : Tendsto (fun r : ℝ => (S*r) * ∫ u, G u ∂(P.reducedLaw K))
          (𝓝[Set.Ioi 0] 0) (𝓝 ((S*0) * ∫ u, G u ∂(P.reducedLaw K))) :=
        (hc.tendsto 0).mono_left nhdsWithin_le_nhds
      simpa only [mul_zero, zero_mul] using ht
  have hx (u : Row D) (v : Row E) (t : Row L) : ‖pack u v t‖ ≤ ‖u‖ + ‖v‖ + ‖t‖ :=
    (norm_append_le _ _).trans (add_le_add (norm_merge_le P K u v) le_rfl)
  refine ⟨1, (|f 0| + |C|) * (2 + ‖t₀‖)^(p+1), p+1, ∅, (fun r u => (S*r) * G u), ⟨?_, hEnv,
    MeasurableSet.empty, measure_empty, ?_, ?_⟩⟩
  · refine hf.continuous.measurable.comp ((Fin.continuous_append K L).measurable.comp ?_)
    exact ((continuous_merge P K).measurable.comp measurable_fst).prodMk measurable_snd
  · intro u v t ht
    have ht' := (norm_le_norm_sub_add t t₀).trans (add_le_add ht le_rfl)
    have hnorm : 1 + ‖pack u v t‖ ≤ (2 + ‖t₀‖) * (1 + ‖u‖ + ‖v‖) := by
      nlinarith [hx u v t, mul_nonneg (norm_nonneg t₀) (norm_nonneg u),
        mul_nonneg (norm_nonneg t₀) (norm_nonneg v), norm_nonneg u, norm_nonneg v]
    calc
      _ ≤ (|f 0| + |C|) * (1 + ‖pack u v t‖)^(p+1) := hf.growth _
      _ ≤ (|f 0| + |C|) * ((2 + ‖t₀‖) * (1 + ‖u‖ + ‖v‖))^(p+1) := by gcongr
      _ = _ := by rw [mul_pow, mul_assoc]
  · intro r hr hrr u _ v t hv ht
    have hMv : ‖P.merge K u v - P.merge K u (A u)‖ ≤ ‖v - A u‖ := by
      refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
      simp only [Pi.sub_apply, Program.merge, picked]
      split_ifs
      all_goals first
        | simpa only [Pi.sub_apply] using norm_le_pi_norm (v - A u) _
        | simp [norm_nonneg]
    have hdiff : ‖pack u v t - pack u (A u) t₀‖ ≤ r := by
      refine (pi_norm_le_iff_of_nonneg hr.le).2 (Fin.addCases (fun j => ?_) (fun j => ?_))
      · simpa only [pack, Pi.sub_apply, Fin.append_left] using
          (norm_le_pi_norm (P.merge K u v - P.merge K u (A u)) j).trans (hMv.trans hv)
      · simpa only [pack, Pi.sub_apply, Fin.append_right] using
          (norm_le_pi_norm (t - t₀) j).trans ht
    have hv' : ‖v‖ ≤ r + ‖A‖ * ‖u‖ :=
      (norm_le_norm_sub_add v (A u)).trans (add_le_add hv (A.le_opNorm u))
    have ht' : ‖t‖ ≤ r + ‖t₀‖ := (norm_le_norm_sub_add t t₀).trans (add_le_add ht le_rfl)
    have hh : 1 + ‖pack u v t‖ + ‖pack u (A u) t₀‖ ≤ Q * (1 + ‖u‖) := by
      calc
        _ ≤ 3 + 2 * (‖A‖ * ‖u‖) + 2 * ‖u‖ + 2 * ‖t₀‖ := by
          linarith only [hrr, hx u v t, hx u (A u) t₀, hv', ht', A.le_opNorm u]
        _ ≤ _ := by
          dsimp [Q]
          nlinarith only [norm_nonneg A, norm_nonneg u, mul_nonneg (norm_nonneg t₀) (norm_nonneg u)]
    calc
      _ ≤ |C| * (1 + ‖pack u v t‖ + ‖pack u (A u) t₀‖) ^ p * ‖pack u v t - pack u (A u) t₀‖ :=
        hf.abs_const _ _
      _ ≤ |C| * (Q * (1 + ‖u‖)) ^ p * r := by gcongr
      _ = (S*r) * G u := by
        simp only [S, G, mul_pow]
        ring

lemma packed_pseudoLipschitz_comp (h : HybridHyp P K ∅ c) {f : Row (K+L) → ℝ}
    {C : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f C p) :
    H1 (P.reducedLaw K) (P.pop K).θ (P.comp c (fun x => f (Fin.append x.1 x.2))) :=
  exact_osc_comp h le_rfl (packed_pseudoLipschitz_osc h.standing hf)

lemma packed_test_class (h : HybridHyp P K ∅ c) (bounded : Bool) :
    TestClass (ModeTests P c K bounded) := by
  refine ⟨fun f hf => hf.1, ?_⟩
  rintro f ⟨C, p, hf⟩ ⟨B, hB⟩
  refine ⟨hf.continuous.measurable, ?_, packed_pseudoLipschitz_comp h hf⟩
  cases bounded
  · exact ⟨B, 0, fun x => by simpa using hB x⟩
  · exact ⟨B, hB⟩

lemma packed_average_eq_stat (hp : IsProbabilityMeasure (P.pop K).law) (f : Row (K+L) → ℝ)
    (n : ℕ) (W : Idx M n → ℝ) :
    (P.modeModel K hp).average f n W =
      P.stat (fun x => f (Fin.append x.1 x.2)) (P.run n K W) := by
  simp [RowModel.average, Program.stat, Programs.Measurable.winAvg, Program.modeModel, Program.augmented,
    div_eq_inv_mul, Fin.isLt]

lemma packed_bounded_envelope (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ f ∈ ModeTests P c K true, ∃ p B, (P.modeModel K hp).PolyRowMoments p ∧
      ∀ x, |f x| ≤ B * (1 + ‖x‖)^p := by
  intro f hf
  obtain ⟨B, hB⟩ := hf.2.1
  let D := P.modeModel K hp
  change ∃ p B, D.PolyRowMoments p ∧ ∀ x, |f x| ≤ B * (1 + ‖x‖)^p
  refine ⟨0, B, ⟨?_, ?_⟩, fun x => by simpa using hB x⟩
  · intro n i
    haveI := D.law_prob n
    simp only [pow_zero]
    exact integrable_const 1
  · intro q
    refine ⟨1, ?_⟩
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    haveI := D.law_prob n
    have hc : D.average (fun _ => 1) n = fun _ => (1 : ℝ) := by
      funext W
      simp [D, RowModel.average, Nat.cast_ne_zero.mpr hn.ne']
    simp only [pow_zero, hc, one_pow]
    refine ⟨integrable_const (1 : ℝ), ?_⟩
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul, le_rfl]

lemma constant_modes_restrict (h : ConstantHyp P K) (hp : IsProbabilityMeasure (P.pop K).law)
    (b : Bool) (hm : (P.modeModel K hp).Modes.{u} (ModeTests P (fun j _ => P.coef j) K b)) :
    (P.modeModel K hp).Modes.{u} (ConstantModeTests P K b) := by
  have hs : ConstantModeTests P K b ⊆ ModeTests P (fun j _ => P.coef j) K b := fun f hf => by
    have he : (fun x : Row (K+L) => Fin.append (unpackAugmented (k := K) (l := L) x).1 (unpackAugmented (k := K) (l := L) x).2) =
        id := by
      funext x
      exact Fin.append_castAdd_natAdd (f := x)
    have hu : Measurable (@unpackAugmented K L) :=
      (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd L i)).prodMk
        (measurable_pi_iff.2 fun j => measurable_pi_apply (Fin.natAdd K j))
    have hm' := hf.2.1.1.comp hu
    change Measurable (f ∘ fun x => Fin.append (unpackAugmented (k := K) (l := L) x).1
      (unpackAugmented (k := K) (l := L) x).2) at hm'
    rw [he, Function.comp_id] at hm'
    exact ⟨hm', hf.1, fixed_h1_comp h.standing le_rfl hf.2⟩
  exact {
    measurable_row := hm.measurable_row
    measurable_limit := hm.measurable_limit
    integrable_limit := fun f hf => hm.integrable_limit f (hs hf)
    exchangeable := hm.exchangeable
    averages := fun f hf => hm.averages f (hs hf)
    averages_real := fun f hf => hm.averages_real f (hs hf)
    mean := fun f hf => hm.mean f (hs hf)
    conditionalL1 := fun f hf => hm.conditionalL1 f (hs hf)
    distinct := hm.distinct
    conditionalAS := fun f hf => hm.conditionalAS f (hs hf)
  }

end TensorEngine.BorelFeedback
