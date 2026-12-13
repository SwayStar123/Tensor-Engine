/- Empirical Gram entries as products of two input readouts. -/
import TensorEngine.Proofs.Programs.Resampling.Master

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

lemma LocalRegAt.mul {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {u : ℕ}
    {f g : P → (Fin u → ℝ) → ℝ} {c : P} {z : (Fin u → ℝ) → Fin u → ℝ}
    (hf : LocalRegAt f c z) (hg : LocalRegAt g c z) :
    LocalRegAt (fun m x => f m x * g m x) c z := by
  obtain ⟨r, hr, C, a, hC, h₁⟩ := hf.growth
  obtain ⟨t, ht, D, b, hD, h₂⟩ := hg.growth
  refine ⟨hf.measurable.mul hg.measurable, ?_, min r t, lt_min hr ht,
    C * D, a + b, mul_nonneg hC hD, ?_⟩
  · filter_upwards [hf.continuous, hg.continuous] with ξ h k
    exact h.mul k
  · intro m x hm
    rw [abs_mul, pow_add, mul_mul_mul_comm C]
    exact mul_le_mul (h₁ m x (hm.trans (min_le_left _ _))) (h₂ m x (hm.trans (min_le_right _ _)))
      (abs_nonneg _) (by positivity)

variable {M : ℕ} (p : Spec M)

/-- An input reads its prefix of the moment vector and row, or zero above the stage. -/
def inputTest (u a : ℕ) (m : Fin (u+1) → ℝ) (x : Fin u → ℝ) : ℝ :=
  if h : a ≤ u then
    p.σ a * p.φ a (fun b => m (Fin.castLE (Nat.le_succ_of_le h) b)) (fun b => x (Fin.castLE h b))
  else 0

private lemma inputTest_local (hA : ClassALoc p) {u : ℕ} (hu : u ≤ p.K) (a : ℕ)
    (ht : a = p.K → u = p.K → LocalRegAt (p.φ p.K) (fun b => p.mstar b) (p.row p.K)) :
    LocalRegAt (inputTest p u a) (fun b => p.mstar b) (p.row u) := by
  by_cases ha : a ≤ u
  · have hf : LocalRegAt (p.φ a) (fun b => p.mstar b) (p.row a) := by
      rcases (ha.trans hu).lt_or_eq with h | rfl
      · exact hA.input a h
      · exact ht rfl (le_antisymm hu ha)
    let F (v : (Fin (u+1) → ℝ) × (Fin u → ℝ)) :=
      (restrRow (Nat.le_succ_of_le ha) v.1, restrRow ha v.2)
    have hc : Continuous F := (continuous_pi fun _ => (continuous_apply _).comp continuous_fst).prodMk
      (continuous_pi fun _ => (continuous_apply _).comp continuous_snd)
    obtain ⟨δ, hδ, C, d, hC, hg⟩ := hf.growth
    unfold inputTest
    simp only [dite_eq_left ha]
    refine ⟨measurable_const.mul (hf.measurable.comp hc.measurable), ?_, δ, hδ, |p.σ a| * C, d,
      by positivity, ?_⟩
    · have h := hf.continuous
      rw [← stdPi_map_restr ha] at h
      filter_upwards [ae_of_ae_map (measurable_restrRow ha).aemeasurable h] with ξ hξ
      have he : F ((fun b => p.mstar b), p.row u ξ) =
          ((fun b : Fin a => p.mstar b), p.row a (restrRow ha ξ)) := by
        exact Prod.ext rfl (funext fun b => zG_stage p.mat p.tr p.σ p.φ p.ψ ha ξ b)
      exact continuousAt_const.mul (hξ.comp_of_eq hc.continuousAt he)
    · intro m x hm
      have hm' : ‖(F (m,x)).1 - (fun b : Fin a => p.mstar b)‖ ≤ δ :=
        (pi_norm_le_iff_of_nonneg hδ.le).2 fun b =>
          (norm_le_pi_norm (m - (fun j : Fin (u+1) => p.mstar j)) (Fin.castLE (Nat.le_succ_of_le ha) b)).trans hm
      have hx : ‖(F (m,x)).2‖ ≤ ‖x‖ :=
        (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b => norm_le_pi_norm x (Fin.castLE ha b)
      rw [abs_mul, mul_assoc]
      exact mul_le_mul_of_nonneg_left ((hg _ (F (m,x)).2 hm').trans (by gcongr)) (abs_nonneg _)
  · unfold inputTest
    simp only [dite_eq_right ha]
    exact ⟨measurable_const, ae_of_all _ fun _ => continuousAt_const,
      1, one_pos, 0, 0, le_rfl, by simp⟩

private lemma inputTest_rows (u a : ℕ) {n : ℕ} (G : Fin n → Fin u → ℝ) (i : Fin n) :
    inputTest p u a (fun b => momF p.ψ G b) (G i) = xin (xM p.σ p.φ p.ψ) G a i := by
  by_cases ha : a ≤ u
  · rw [xin_xM p.σ p.φ p.ψ G ha, inputTest, dite_eq_left ha]
    rfl
  · simp [inputTest, xin, ha]

private lemma inputTest_star (u a : ℕ) (ξ : Fin u → ℝ) :
    inputTest p u a (fun b => p.mstar b) (p.row u ξ) = inpM p.σ p.φ (p.star u) u a (p.row u ξ) := by
  unfold inputTest inpM
  split_ifs with ha
  · have h : (fun b : Fin a => pg (p.star u) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => momStar_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
    rw [h]
    rfl
  · rfl

/-- Only an input at the terminal index itself needs regularity beyond the program's instructions. -/
theorem local_empGram_cvI {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {u : ℕ} (hu : u ≤ p.K) (hA : ClassALoc p) (hP : p.pivots I u) (a b : ℕ)
    (ht : u = p.K → a = p.K ∨ b = p.K → LocalRegAt (p.φ p.K) (fun j => p.mstar j) (p.row p.K)) :
    CvI I (matsLaw M)
      (fun n X => empGram (xM p.σ p.φ p.ψ) (p.rows u n X) a b)
      (gramG p.mat p.tr p.σ p.φ u (p.star u) a b) := by
  have ha := inputTest_local p hA hu a (fun h e => ht e (Or.inl h))
  have hb := inputTest_local p hA hu b (fun h e => ht e (Or.inr h))
  have h := (master hI p hA hu hP).2 _ (ha.mul hb)
  simp only [Spec.moment, inputTest_rows, inputTest_star] at h
  exact h

end TensorEngine.Programs.GenX.ParamControlled
