import TensorEngine.Proofs.BorelFeedback.ExactWitness
import TensorEngine.Proofs.BorelFeedback.PrefixWitness

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments PolyBounded measurable_eg polyBounded_eg)

open TensorEngine.Programs

/-- An inexact dead step A(1+mean(g₀)g₀), followed by a fresh B reading it. -/
def deadWitness : Program 2 1 where
  mat := fun k => if k < 2 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then
    if k = 1 then 1 + x.2 ⟨0, h⟩ * eg x.1 0 else eg x.1 0 + eg x.1 1 else 1

private lemma dead_theta_one : (deadWitness.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := deadWitness) j (k := 1) rfl]
  change (∫ u, u 0 ∂(deadWitness.pop 1).law) = 0
  exact first_pop_mean deadWitness rfl

private lemma standing_deadWitness : Standing deadWitness 3 := by
  refine ⟨?_, ?_, fun _ => (show 1 ≤ 3 by decide), ?_⟩
  · intro k hk
    interval_cases k
    · exact measurable_const
    · simp only [deadWitness, le_rfl, dite_true, ite_true]
      exact (((measurable_pi_apply _).comp measurable_snd).mul
        ((measurable_eg 1 0).comp measurable_fst)).const_add 1
    · simp only [deadWitness, show 1 ≤ 2 by decide, dite_true, show (2:ℕ) ≠ 1 by decide, ite_false]
      exact ((measurable_eg 2 0).comp measurable_fst).add ((measurable_eg 2 1).comp measurable_fst)
  · intro k hk
    interval_cases k
    · exact PolyBounded.const 1
    · unfold Program.freeze
      rw [dead_theta_one]
      simpa [Program.input, deadWitness] using (PolyBounded.const (k := 1) 1)
    · exact (polyBounded_eg (k := 2) 0).add (polyBounded_eg (k := 2) 1)
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧ PolyBounded (fun u : Row 1 => u 0)
    exact ⟨(measurable_pi_apply _).comp measurable_fst, by simpa [eg] using
      (polyBounded_eg (k := 1) 0)⟩

private lemma dead_pivot_zero : 0 < deadWitness.pivot 0 := by
  rw [pivot_zero_of_const_one _ (fun _ => rfl)]
  exact one_pos

private lemma dead_repeat :
    deadWitness.same 1 = {0} ∧ deadWitness.coef 1 0 = 1 ∧ deadWitness.pivot 1 = 0 ∧
      ∀ᵐ u ∂(deadWitness.pop 2).law, u 1 = u 0 := by
  apply first_repeat_geometry standing_deadWitness (by decide) rfl dead_pivot_zero (fun _ => rfl)
  intro u
  unfold Program.freeze
  rw [dead_theta_one]
  simp [Program.input, deadWitness]

private lemma dead_pivot_two : 0 < deadWitness.pivot 2 := by
  refine pivot_pos_of_nonconstant standing_deadWitness (by decide) ?_ (fun _ => rfl) ?_
  · intro a ha
    have h := (mem_retained_population standing_deadWitness (by decide : 2 < 3)).1 ha
    have ha₂ := h.1
    interval_cases a
    · simp
    · rw [dead_repeat.2.2.1] at h
      exact ((lt_irrefl 0) h.2.2).elim
  · refine prefix_two_nonconstant standing_deadWitness (by decide) (first_pop_not_const _ rfl)
      (F := deadWitness.freeze 2) (q := 2) (by norm_num) ?_
    filter_upwards [dead_repeat.2.2.2] with u hu
    change u 0 + u 1 = 2 * u 0
    linarith

private lemma dead_strict_pivots {k : ℕ} (hk : k < 3) (hz : deadWitness.pivot k = 0) : k = 1 := by
  interval_cases k
  · exact (dead_pivot_zero.ne' hz).elim
  · rfl
  · exact (dead_pivot_two.ne' hz).elim

private lemma dead_full_osc {k : ℕ} (hk : k ≤ 3) {F : Row k × Row 1 → ℝ}
    (h : deadWitness.osc F) : deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) F := by
  have hD : deadWitness.deadAt {1} k = deadWitness.deadAt Set.univ k := by
    ext j
    simp only [Program.deadAt, zeroSlots, Finset.mem_filter, Finset.mem_univ, true_and,
      Set.mem_univ, and_true, Set.mem_singleton_iff]
    exact ⟨And.left, fun hj => ⟨hj, dead_strict_pivots (j.isLt.trans_le hk) hj⟩⟩
  let D := deadWitness.pos k
  let T := deadWitness.deadAt {1} k
  let merger (S : Finset (Fin k)) (u : Row (Fintype.card ↑D)) (v : Row (Fintype.card ↑S)) : Row k :=
    fun j => if j ∈ D then picked D u j.val else picked S v j.val
  let withDead (S : Finset (Fin k)) : Prop :=
    H2b (deadWitness.reducedLaw k)
      (LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of fun i j =>
        let m := ((Fintype.equivFin ↑S).symm i).val
        let a := ((Fintype.equivFin ↑D).symm j).val
        if a.val ∈ deadWitness.same m.val then deadWitness.coef m.val a.val else 0)))
      (deadWitness.pop k).θ (fun x => F (merger S x.1.1 x.1.2, x.2))
  have hh : withDead T := by
    change withDead (deadWitness.deadAt {1} k)
    rw [hD]
    exact h
  have he (t : Row 1) (u : Row (Fintype.card ↑D)) (v : Row (Fintype.card ↑T)) :
      deadWitness.embed {1} (fun a _ => deadWitness.coef a) k t u v = merger T u v := by
    funext j
    by_cases hj : j ∈ D
    · simp [Program.embed, rebuildRow, merger, D] at hj ⊢
      simp [hj]
    · have hp : ¬ 0 < deadWitness.pivot j.val := fun h => hj (by simp [D,Program.pos, positiveSlots,h])
      have hz : deadWitness.pivot j.val = 0 :=
        le_antisymm (le_of_not_gt hp) (integral_nonneg fun _ => sq_nonneg _)
      have hd : j ∈ T := by
        change j ∈ deadWitness.deadAt {1} k
        rw [hD]
        simp [Program.deadAt, zeroSlots, hz]
      change j ∉ deadWitness.pos k at hj
      change j ∈ deadWitness.deadAt {1} k at hd
      simp [Program.embed, rebuildRow, merger, D, T, hj, hd]
  unfold Program.deadOsc
  simp_rw [he]
  exact hh

private lemma pl_add_coords {n : ℕ} (i j : Fin n) :
    Limits.PseudoLipschitz (fun u => u i + u j) 2 0 := by
  intro u v
  rw [show u i + u j - (v i + v j) = (u i - v i) + (u j - v j) by ring]
  have hi : |u i - v i| ≤ ‖u-v‖ := by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u-v) i
  have hj : |u j - v j| ≤ ‖u-v‖ := by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u-v) j
  exact (abs_add_le _ _).trans (by
    simp only [pow_zero,mul_one]
    linarith)

private lemma dead_osc_integrands :
    deadWitness.integrands 3 (fun _ F => deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) F) := by
  refine ⟨fun k hk => dead_full_osc hk.le ?_, fun j => ?_⟩
  · interval_cases k
    · have hm := (reduced_probability_moments standing_deadWitness 0 (by decide)).2
      exact (oscillation_algebra hm (deadWitness.surrogate Set.univ 0)).1 1
    · change deadWitness.osc (fun x : Row 1 × Row 1 => 1 + x.2 0 * x.1 0)
      simpa only [Fin.append_left, Fin.append_right] using
        packed_pseudoLipschitz_osc_before standing_deadWitness (by decide : 1 ≤ 3)
          (pl_one_add (TensorEngine.Programs.PseudoLipschitz.mul' (Blocks.pl_coord (Fin.natAdd 1 (0 : Fin 1)))
            (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))))
    · change deadWitness.osc (fun x : Row 2 × Row 1 => x.1 0 + x.1 1)
      simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before standing_deadWitness
        (by decide : 2 ≤ 3) (pl_add_coords (Fin.castAdd 1 (0 : Fin 2)) (Fin.castAdd 1 (1 : Fin 2)))
  · apply dead_full_osc (show 1 ≤ 3 by decide)
    change deadWitness.osc (fun x : Row 1 × Row 1 => x.1 0)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before standing_deadWitness
      (by decide : 1 ≤ 3) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))

lemma witness_12 :
    HybridHyp deadWitness 3 {1} (fun k _ => deadWitness.coef k) ∧
      deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) witnessTest ∧
      deadWitness.pivot 1 = 0 ∧
      ∀ n ≥ 2, ∀ᵐ W ∂matsLaw 2 n, ¬ deadWitness.inSpan (deadWitness.run n 3 W) 1 := by
  refine ⟨⟨standing_deadWitness, fun _ _ _ _ _ => rfl, fun _ _ _ => measurable_const,
    ?_, ?_, ?_, dead_osc_integrands⟩, ?_, dead_repeat.2.2.1, ?_⟩
  · intro k hk
    have he : k = 1 := hk
    subst k
    exact ⟨by decide, dead_repeat.2.2.1⟩
  · intro k hk j hj hkj
    have he : k = 1 := hk
    subst k
    have hj₂ : j = 2 := by omega
    subst j
    decide
  · intro k hk hz hn
    have he := dead_strict_pivots hk hz
    subst k
    exact (hn (by simp)).elim
  · apply dead_full_osc le_rfl
    change deadWitness.osc (fun x : Row 3 × Row 1 => x.1 2)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc standing_deadWitness
      (Blocks.pl_coord (Fin.castAdd 1 (2 : Fin 3)))
  · intro n hn
    filter_upwards [gaussianColumn_mean_ne_zero (M := 2) (n := n) 0 (by omega),
      gaussianColumn_injective_ae (M := 2) (n := n) 0] with W hm hW
    let i : Fin n := ⟨0, by omega⟩
    let j : Fin n := ⟨1, by omega⟩
    have hij : i ≠ j := by
      intro h
      simpa [i,j] using congrArg Fin.val h
    have hnc : ∃ i j, gaussianColumn (M := 2) 0 W i ≠ gaussianColumn 0 W j := ⟨i,j,fun h => hij (hW h)⟩
    obtain ⟨hX₀,hX₁⟩ := first_affine_xin deadWitness 0 id rfl rfl (fun _ _ => rfl)
      (fun u t => by simp [Program.input, deadWitness, eg])
      (fun G => by rw [evalScalars_instruction (P := deadWitness) G 0 (by decide)]; rfl) W
    exact fun h => hm ((first_affine_inSpan_iff dead_repeat.1 hX₀ hX₁ hnc).1 h)

end TensorEngine.BorelFeedback
