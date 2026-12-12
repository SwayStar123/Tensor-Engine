import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.BorelFeedback.FirstColumn

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments PolyBounded measurable_eg polyBounded_eg)

open TensorEngine.Programs

private lemma positivePart_eq_max (x : ℝ) : (if 0 < x then x else 0) = max x 0 := by
  split_ifs with hx
  · exact (max_eq_left hx.le).symm
  · exact (max_eq_right (le_of_not_gt hx)).symm

private lemma pl_max_coord {n : ℕ} (j : Fin n) :
    Limits.PseudoLipschitz (fun u => max (u j) 0) 1 0 := by
  intro u v
  simpa only [pow_zero, one_mul, ← Real.norm_eq_abs, Pi.sub_apply] using
    (abs_max_sub_max_le_abs (u j) (v j) 0).trans
      (by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u-v) j)

lemma pl_one_add {n : ℕ} {f : Row n → ℝ} {C : ℝ} {p : ℕ}
    (h : Limits.PseudoLipschitz f C p) : Limits.PseudoLipschitz (fun u => 1 + f u) C p := by
  intro u v
  simpa only [add_sub_add_left_eq_sub] using h u v

/-- One-sided perturbation of a population-zero pivot, followed by a third use of A. -/
def prefixWitness : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then
    let m := x.2 ⟨0,h⟩
    if k = 1 then 1 + (if 0 < m then m else 0) * eg x.1 0
    else (1 + m) * eg x.1 1
    else 1

/-- The restricted test reads the zero-pivot column rather than only the reduced row. -/
def prefixTest : Row 3 × Row 1 → ℝ := fun x => x.1 1

private lemma prefix_theta_one : (prefixWitness.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := prefixWitness) j (k := 1) rfl]
  change (∫ u, u 0 ∂(prefixWitness.pop 1).law) = 0
  exact first_pop_mean prefixWitness rfl

private lemma prefix_theta_two : (prefixWitness.pop 2).θ = 0 := by
  funext j
  rw [population_scalar_preserved prefixWitness j (j := 1) (k := 2) le_rfl (by decide),
    prefix_theta_one]

private lemma standing_prefixWitness : Standing prefixWitness 3 := by
  refine ⟨?_, ?_, fun _ => (show 1 ≤ 3 by decide), ?_⟩
  · intro k hk
    interval_cases k
    · exact measurable_const
    · simp only [prefixWitness, le_rfl, dite_true, ite_true, positivePart_eq_max]
      exact ((((measurable_pi_apply _).comp measurable_snd).max measurable_const).mul
        ((measurable_eg 1 0).comp measurable_fst)).const_add 1
    · simp only [prefixWitness, show 1 ≤ 2 by decide, dite_true, show (2:ℕ) ≠ 1 by decide, ite_false]
      exact ((measurable_pi_apply _).comp measurable_snd).const_add 1 |>.mul
        ((measurable_eg 2 1).comp measurable_fst)
  · intro k hk
    interval_cases k
    · exact PolyBounded.const 1
    · unfold Program.freeze
      rw [prefix_theta_one]
      simpa [Program.input, prefixWitness] using (PolyBounded.const (k := 1) 1)
    · unfold Program.freeze
      rw [prefix_theta_two]
      simpa [Program.input, prefixWitness] using (polyBounded_eg (k := 2) 1)
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧ PolyBounded (fun u : Row 1 => u 0)
    exact ⟨(measurable_pi_apply _).comp measurable_fst, by simpa [eg] using
      (polyBounded_eg (k := 1) 0)⟩

private lemma prefix_repeat :
    prefixWitness.same 1 = {0} ∧ prefixWitness.coef 1 0 = 1 ∧ prefixWitness.pivot 1 = 0 ∧
      ∀ᵐ u ∂(prefixWitness.pop 2).law, u 1 = u 0 := by
  apply first_repeat_geometry standing_prefixWitness (by decide) rfl
    (by simp [pivot_zero_of_const_one prefixWitness (fun _ => rfl)])
    (fun _ => rfl)
  intro u
  unfold Program.freeze
  rw [prefix_theta_one]
  simp [Program.input, prefixWitness]

private lemma prefix_pivot_two : 0 < prefixWitness.pivot 2 := by
  refine pivot_pos_of_nonconstant standing_prefixWitness (by decide) ?_ (fun _ => rfl) ?_
  · intro a ha
    have h := (mem_retained_population standing_prefixWitness (by decide : 2 < 3)).1 ha
    have ha₂ := h.1
    interval_cases a
    · simp
    · rw [prefix_repeat.2.2.1] at h
      exact ((lt_irrefl 0) h.2.2).elim
  · refine prefix_two_nonconstant standing_prefixWitness (by decide) (first_pop_not_const _ rfl)
      (F := prefixWitness.freeze 2) (q := 1) one_ne_zero ?_
    filter_upwards [prefix_repeat.2.2.2] with u hu
    unfold Program.freeze
    rw [prefix_theta_two]
    simpa [Program.input, prefixWitness, eg] using hu

private lemma prefix_osc_integrands :
    prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) := by
  refine ⟨fun k hk => ?_, fun j => ?_⟩
  · interval_cases k
    · have h := (reduced_probability_moments standing_prefixWitness 0 (by decide)).2
      exact (oscillation_algebra h (prefixWitness.surrogate Set.univ 0)).1 1
    · change prefixWitness.osc (fun x : Row 1 × Row 1 =>
        1 + (if 0 < x.2 0 then x.2 0 else 0) * x.1 0)
      simp only [positivePart_eq_max]
      simpa only [Fin.append_left, Fin.append_right] using
        packed_pseudoLipschitz_osc_before standing_prefixWitness (by decide : 1 ≤ 3)
          (pl_one_add (TensorEngine.Programs.PseudoLipschitz.mul' (pl_max_coord (Fin.natAdd 1 (0 : Fin 1))) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))))
    · change prefixWitness.osc (fun x : Row 2 × Row 1 => (1 + x.2 0) * x.1 1)
      simpa only [Fin.append_left, Fin.append_right] using
        packed_pseudoLipschitz_osc_before standing_prefixWitness (by decide : 2 ≤ 3)
          (TensorEngine.Programs.PseudoLipschitz.mul' (pl_one_add (Blocks.pl_coord (Fin.natAdd 2 (0 : Fin 1)))) (Blocks.pl_coord (Fin.castAdd 1 (1 : Fin 2))))
  · change prefixWitness.osc (fun x : Row 1 × Row 1 => x.1 0)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before standing_prefixWitness
      (by decide : 1 ≤ 3) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))

lemma first_affine_xin {M n : ℕ} (P : Program M 1) (w : Fin M) (g : ℝ → ℝ)
    (hm : P.mat 0 = w) (ht : P.tr 0 = false) (h₀ : ∀ u t, P.input 0 u t = 1)
    (h₁ : ∀ u t, P.input 1 u t = 1 + g (t 0) * u 0)
    (he : ∀ G : Fin n → Row 1, P.evalScalars G 0 = avg fun i => G i 0)
    (W : Idx M n → ℝ) :
    GenX.xin P.X (P.run n 3 W) 0 = 1 ∧
    GenX.xin P.X (P.run n 3 W) 1 = fun i => 1 + g (avg (gaussianColumn w W)) * gaussianColumn w W i := by
  have hG : (fun i => GenX.restrRow (show 1 ≤ 3 by decide) (P.run n 3 W i)) = P.run n 1 W :=
    GenX.gvarsT_restrict P.mat P.tr P.X W (show 1 ≤ 3 by decide)
  have hz (i : Fin n) : P.run n 1 W i 0 = gaussianColumn w W i := by
    rw [first_run_const P ht (fun G j => h₀ (G j) _), hm]
    rfl
  refine ⟨?_, ?_⟩
  · funext i
    simp [GenX.xin, Program.X, h₀]
  · unfold GenX.xin
    rw [dite_eq_left (show 1 ≤ 3 by decide)]
    change P.X 1 (fun i => GenX.restrRow _ (P.run n 3 W i)) = _
    rw [hG]
    funext i
    rw [Program.X, h₁, he]
    simp only [hz]

lemma prefix_witness_hypotheses :
    Standing prefixWitness 3 ∧ prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) ∧
    Measurable prefixTest ∧ prefixWitness.osc prefixTest ∧
    ¬ ∃ c : Coefficients 1, HybridHyp prefixWitness 3 ∅ c := by
  refine ⟨standing_prefixWitness, prefix_osc_integrands, (measurable_pi_apply _).comp measurable_fst, ?_, ?_⟩
  · change prefixWitness.osc (fun x : Row 3 × Row 1 => x.1 1)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc standing_prefixWitness
      (Blocks.pl_coord (Fin.castAdd 1 (1 : Fin 3)))
  · rintro ⟨c, hc⟩
    refine no_exact_first_affine (P := prefixWitness) (j := 0) (by simp [prefix_theta_one])
      (by simp [pivot_zero_of_const_one prefixWitness (fun _ => rfl)])
      prefix_repeat.1 (fun _ _ => rfl) ?_ (first_pop_not_const _ rfl) c
      (hc.exact 1 (by decide) prefix_repeat.2.2.1 (by simp))
    intro u t ht
    change 1 + (if 0 < t 0 then t 0 else 0) * eg u 0 = _
    simp [ht, eg]

lemma prefix_witness_rank_probability :
    ∀ n ≥ 2, (matsLaw 1 n) (prefixWitness.run n 3 ⁻¹' prefixWitness.rankEvent) = 1/2 := by
  intro n hn
  have hp₀ : 0 < prefixWitness.pivot 0 := by
    rw [pivot_zero_of_const_one _ (fun _ => rfl)]
    exact one_pos
  have he := gaussianColumn_mean_nonpos (M := 1) (n := n) 0 (by omega)
  refine (measure_congr ?_).trans he
  filter_upwards [gaussianColumn_injective_ae (M := 1) (n := n) 0] with W hW
  let i : Fin n := ⟨0, by omega⟩
  let j : Fin n := ⟨1, by omega⟩
  have hij : i ≠ j := by
    intro h
    simpa [i,j] using congrArg Fin.val h
  have hnc : ∃ i j, gaussianColumn (M := 1) 0 W i ≠ gaussianColumn 0 W j := ⟨i,j,fun h => hij (hW h)⟩
  obtain ⟨hX₀,hX₁⟩ := first_affine_xin prefixWitness 0 (fun m => if 0 < m then m else 0)
    rfl rfl (fun _ _ => rfl) (fun u t => by simp [Program.input, prefixWitness, eg])
    (fun G => by rw [evalScalars_instruction (P := prefixWitness) G 0 (by decide)]; rfl) W
  have hspan := first_affine_inSpan_iff prefix_repeat.1 hX₀ hX₁ hnc
  change (prefixWitness.run n 3 W ∈ prefixWitness.rankEvent) =
    (avg (gaussianColumn (M := 1) 0 W) ≤ 0)
  apply propext
  constructor
  · intro h
    have he := hspan.1 (h 1 (by decide) prefix_repeat.2.2.1)
    by_contra! hn
    simpa [hn, hn.ne'] using he
  · intro h a ha hq
    interval_cases a
    · exact (hp₀.ne' hq).elim
    · exact hspan.2 (if_neg (not_lt_of_ge h))
    · exact (prefix_pivot_two.ne' hq).elim

lemma witness_13 :
    Standing prefixWitness 3 ∧ prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) ∧
    Measurable prefixTest ∧ prefixWitness.osc prefixTest ∧
    (¬ ∃ c : Coefficients 1, HybridHyp prefixWitness 3 ∅ c) ∧
    ∀ n ≥ 2, (matsLaw 1 n) (prefixWitness.run n 3 ⁻¹' prefixWitness.rankEvent) = 1/2 :=
  ⟨prefix_witness_hypotheses.1, prefix_witness_hypotheses.2.1, prefix_witness_hypotheses.2.2.1,
    prefix_witness_hypotheses.2.2.2.1, prefix_witness_hypotheses.2.2.2.2, prefix_witness_rank_probability⟩

end TensorEngine.BorelFeedback
