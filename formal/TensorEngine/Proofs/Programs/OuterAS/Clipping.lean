import TensorEngine.Proofs.Programs.Outer.MomBdd
import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.StableDegree.Domination

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M d : ℕ} (P : ScalarProgram M d) {s : ℕ → Fin d → ℝ} {B : ℝ}

/-- Kernels at scalars in a fixed ball form a uniform family. -/
theorem kernPLU_atWidth (hs : ∀ n, ‖s n‖ ≤ B) : Outer.KernPLU P.order fun n => P.kernel (s n) := fun b => by
  obtain ⟨A, L, p, _, h⟩ := kernel_bounds_on_cube P b ((norm_nonneg (s 0)).trans (hs 0))
  exact ⟨A, L, p, fun n => h (s n) (hs n)⟩

/-- This diagonal uses a deterministic parameter at each width, so the clipped moment tables apply directly. -/
theorem tight_rowMoment_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K q : ℕ) :
    Tight (fun n => matsLaw M n) (fun n W => Outer.momA q (P.rows K (s n) n W)) := by
  have hψ := kernPLU_atWidth P hs
  have hG := Outer.momBdd_xO (mat := P.mat) (tr := P.tr) (σ := P.scale) hψ K
  obtain ⟨C, m, hC, hrow⟩ := Outer.momDom_row hψ K (le_refl K) q
  -- Row domination holds at every positive width, hence eventually along the width sequence.
  refine Tight.mono ((eventually_ge_atTop (1 : ℕ)).mono ?_) ((Outer.tight_momA hG m).const_mul hC)
  intro n hn W
  -- Both input maps read the same scalar at every instruction of this width.
  rw [StableDeg.gvarsT_congr_X P.mat P.tr (fun {m} => Outer.xO P.order (P.kernel (s m)) P.scale (n := m))
    (Outer.xO P.order (P.kernel (s n)) P.scale) n W K fun _ _ _ _ => rfl]
  exact hrow n hn _

/-- The probability bound at one deterministic parameter is uniform in that parameter. -/
theorem rowMoment_tight_uniform (K q : ℕ) (hB : 0 ≤ B) (η : ℝ≥0∞) (hη : 0 < η) :
    ∃ t : ℝ, ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t < Outer.momA q (P.rows K c n W)} ≤ η := by
  classical
  let tail (n : ℕ) (c : Fin d → ℝ) (t : ℝ) : ℝ≥0∞ :=
    matsLaw M n {W | t < Outer.momA q (P.rows K c n W)}
  have anti (n : ℕ) (c : Fin d → ℝ) : Antitone (tail n c) := by
    intro u v huv
    exact measure_mono fun W hW => lt_of_le_of_lt huv hW
  let bad (n j : ℕ) : Prop := ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ η < tail n c j
  -- A witness at the largest bad cutoff up to n also witnesses every smaller bad cutoff.
  have selectPoint (n : ℕ) : ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧
      ∀ j ≤ n, tail n c j ≤ η → ∀ x : Fin d → ℝ, ‖x‖ ≤ B → tail n x j ≤ η := by
    by_cases h : ∃ j ≤ n, bad n j
    · obtain ⟨j, hj, hbad⟩ := h
      obtain ⟨c, hc, hlarge⟩ := Nat.findGreatest_spec (P := bad n) hj hbad
      refine ⟨c, hc, ?_⟩
      intro k hk hsmall x hx
      apply le_of_not_gt
      intro hxlarge
      have hkg : k ≤ Nat.findGreatest (bad n) n :=
        Nat.le_findGreatest (P := bad n) hk ⟨x, hx, hxlarge⟩
      exact (not_lt_of_ge hsmall) (hlarge.trans_le (anti n c (Nat.cast_le.mpr hkg)))
    · refine ⟨0, by simpa only [norm_zero] using hB, ?_⟩
      intro k hk _ x hx
      exact le_of_not_gt fun hxlarge => h ⟨k, hk, x, hx, hxlarge⟩
  choose s hs huniform using selectPoint
  obtain ⟨t, ht⟩ := tight_rowMoment_atWidth P hs K q η hη
  -- Round the sequence's tightness cutoff up to an integer that is eventually at most n.
  obtain ⟨k, hk⟩ := exists_nat_ge t
  refine ⟨(k : ℝ), ?_⟩
  filter_upwards [ht, eventually_ge_atTop k] with n hn hkn
  exact huniform n k hkn ((anti n (s n) hk).trans hn)

end TensorEngine.Programs.OuterAS
