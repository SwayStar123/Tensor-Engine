import TensorEngine.Proofs.Programs.OuterAS.Program

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M d : ℕ} (P : ScalarProgram M d)

/-- Deterministic width-dependent kernels can be passed to the existing clipping induction. -/
abbrev inputAtWidth {r : ℕ → ℕ} (ψ : ℕ → Outer.Kern r) (σ : ℕ → ℝ) : GenX.InMap :=
  fun {n} k G => Outer.xO r (ψ n) σ k G

variable {s : ℕ → Fin d → ℝ} {B : ℝ}
local notation "X" => inputAtWidth (fun n => P.kernel (s n)) P.scale
local notation "Xc" => fun t : ℝ => inputAtWidth (fun n => Outer.clipK t (P.kernel (s n))) P.scale

theorem momDom_rows_atWidth (hs : ∀ n, ‖s n‖ ≤ B) {a : ℕ} (b : ℕ) (hb : b ≤ a) (q : ℕ) :
    Outer.MomDom fun n (G : Fin n → Fin a → ℝ) =>
      Outer.momA q (Outer.row P.order (P.kernel (s n)) G b hb) := by
  sorry

theorem boundedLip_clipped_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ∀ t : ℝ, 1 ≤ t →
      ClipMom.BLip (Xc t) K (Λ * t ^ p) (Λ * t ^ p) := by
  sorry

theorem clipping_defect_stage (hs : ∀ n, ‖s n‖ ≤ B) (a e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * Outer.momA m G := by
  sorry

theorem clipping_defect_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n a, a < K → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * (1 + ∑ b, (∑ i, |G i b| ^ m) / n) := by
  sorry

theorem clippable_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ClipMom.Clippable X Xc K Λ p := by
  obtain ⟨Λ, p, h⟩ := boundedLip_clipped_atWidth P hs K
  exact ⟨Λ, p, h, fun n a => Outer.meas_xO P.scale (kernPL_at P (s n)).meas n a,
    clipping_defect_atWidth P hs K⟩

/-- This diagonal uses a deterministic parameter at each width, so P71 applies directly. -/
theorem tight_rowMoment_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K q : ℕ) :
    Tight (fun n => matsLaw M n) (fun n W => Outer.momA q (P.rows K (s n) n W)) := by
  sorry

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
