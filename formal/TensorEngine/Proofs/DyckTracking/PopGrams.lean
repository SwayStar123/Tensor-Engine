/- The same population induction bounds the regressions and keeps every retained
   population Gram block uniformly positive definite, even after discards. -/
import TensorEngine.Proofs.DyckTracking.PopRegion

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {N : ι → PosProfile C}

variable (h : FreeReusable U K)
include h

/-- Only the positive pivots need to be bounded away from zero in triangular
back substitution for the same-orientation regressions. -/
theorem reuse_borel_regression (R : ℝ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), ∀ k < K,
      ∑ t ∈ prev U n k, |U.skeleton.coef (moving U n) k t| ≤ B := by
  obtain ⟨D, δ, hD, hδ, hl⟩ := (borel_population h R).1
  have h1 : 1 ≤ 1 + (√δ)⁻¹ * (1 + D) := le_add_of_nonneg_right (by positivity)
  refine ⟨(1 + (√δ)⁻¹ * (1 + D))^K, by positivity, fun n hn k hk => ?_⟩
  rw [← sum_abs_hatCoef]
  refine (sum_abs_hatCoef_le_live h hk hD.le (by positivity) ?_ ?_).trans (pow_le_pow_right₀ h1 hk.le)
  · intro j hj
    exact (scaled_population_gram_stage h.borel hj hk.le (hj.trans_lt hk) le_rfl le_rfl).symm.trans_le
      (hl ⟨n, hn⟩ j (hj.trans_lt hk)).1
  · intro j hj hp
    exact (inv_mul_cancel₀ (sqrt_pos.mpr hδ).ne').symm.trans_le (mul_le_mul_of_nonneg_left
      (sqrt_le_sqrt ((hl ⟨n, hn⟩ j (hj.trans hk)).2 hp)) (by positivity))

private lemma retained_block [Countable ι] {Λ : ℝ} (hΛ : 1 ≤ Λ)
    (hm : ∀ i, refocusMass U K (N i) ≤ Λ) (hk : k < K) (w : Fin (2 * M)) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ i, ∀ v : ℕ → ℝ,
      δ * ∑ a ∈ U.skeleton.keep (moving U (N i)) k w, v a ^ 2 ≤
        ∑ a ∈ U.skeleton.keep (moving U (N i)) k w, ∑ b ∈ U.skeleton.keep (moving U (N i)) k w,
          v a * v b * gramAt U (N i) k a b := by
  rcases isEmpty_or_nonempty ι with hι | ⟨⟨o⟩⟩
  · exact ⟨1, one_pos, fun i => isEmptyElim i⟩
  obtain ⟨hs, ht⟩ := controlled_population h hΛ hm hk.le
  obtain ⟨a, D, ha⟩ := prepare hk.le hΛ hm ht
  obtain ⟨A, hw⟩ := hs.envelope h hk.le
  obtain ⟨δ, hδ, hd⟩ := ha.block h hk hw o (U.skeleton.keep (moving U (N o)) k w) w (fun j hj => by
    obtain ⟨hlt, he, hp⟩ := (mem_keep_iff_positive h.borel (h.growth (N o)) hk).mp hj
    exact ⟨hlt.le, he, hp⟩)
  refine ⟨δ, hδ, fun i v => ?_⟩
  have he := hd i v
  rw [(rigid_step h hk (N o) (N i)).2.1 w, integral_sq_sum fun a _ b _ =>
    integrable_inp_mul h hk a b] at he
  exact he

/-- One floor for the positive pivots and all retained Gram blocks. Discarded
directions need not be visible in the gates' declared read sets. -/
theorem reuse_borel_floors (R : ℝ) :
    ∃ ℓ : ℝ, 0 < ℓ ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ),
      (∀ j < K, 0 < pivot U n j → ℓ ≤ pivot U n j) ∧
      ∀ k < K, ∀ w : Fin (2 * M), ∀ v : ℕ → ℝ,
        ℓ * ∑ a ∈ U.skeleton.keep (moving U n) k w, v a ^ 2 ≤
          ∑ a ∈ U.skeleton.keep (moving U n) k w, ∑ b ∈ U.skeleton.keep (moving U n) k w,
            v a * v b * gramAt U n k a b := by
  obtain ⟨_, δ, _, hδ, hl⟩ := (borel_population h R).1
  choose c hc hb using fun p : Fin K × Fin (2 * M) =>
    retained_block (N := fun i : Region U K R => i.val) h
    (le_add_of_nonneg_right (sum_nonneg fun _ _ => sum_nonneg fun _ _ =>
      mul_nonneg (Nat.cast_nonneg _) (le_max_right _ _)))
    (fun i : Region U K R => refocusMass_region i le_rfl) p.1.isLt p.2
  obtain ⟨g, hg, hle⟩ := exists_pos_le_fin c hc
  refine ⟨min δ g, lt_min hδ hg, fun n hn => ⟨fun j hj hp =>
    (min_le_left _ _).trans ((hl ⟨n, hn⟩ j hj).2 hp), fun k hk w v => ?_⟩⟩
  exact (mul_le_mul_of_nonneg_right ((min_le_right _ _).trans (hle (⟨k, hk⟩, w)))
    (sum_nonneg fun _ _ => sq_nonneg _)).trans (hb _ ⟨n, hn⟩ v)

end TensorEngine.DyckTracking.AllRoots
