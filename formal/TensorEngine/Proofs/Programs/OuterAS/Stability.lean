import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.Programs.NoRank.ScalarTight

open Finset

noncomputable section

namespace TensorEngine.Programs.OuterAS

open ProgramsAS (l2)
open Limits (PLn PseudoLipschitz)

variable {d j r : ℕ}

/-- Evaluate one outer instruction on matching empirical row indices, including diagonals. -/
abbrev outerColumn (F : ((Fin d → ℝ) × ((Fin j → ℝ) × (Fin r → Fin j → ℝ))) → ℝ)
    {n : ℕ} (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ) (i : Fin n) : ℝ :=
  Outer.vstat (fun w => F (c, X i, w)) X

variable {F : ((Fin d → ℝ) × ((Fin j → ℝ) × (Fin r → Fin j → ℝ))) → ℝ} {L : ℝ} {p : ℕ}

/-- P73 (5) on bounded rows, in the unnormalized Euclidean norm of the output column. -/
theorem outerColumn_l2_on_ball (hF : PLn F L p) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ {n : ℕ}, 1 ≤ n → ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ)
      (R : ℝ), 1 ≤ R → ‖c‖ ≤ R → ‖c'‖ ≤ R → (∀ i, ‖X i‖ ≤ R) → (∀ i, ‖Y i‖ ≤ R) →
      l2 (outerColumn F c' Y - outerColumn F c X) ≤ C * R ^ p *
        (√n * ‖c' - c‖ + l2 (fun i => ‖Y i - X i‖)) := by
  sorry

/-- Clipping all sampled rows costs arbitrarily little in mean square under one higher moment. -/
theorem outerColumn_clip_ms (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ T ≥ (1 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ), ‖c‖ ≤ B → Outer.momA q X ≤ B →
      Stab.ms (outerColumn F c X - outerColumn F c (fun i => StableDeg.clip T (X i))) < ε := by
  sorry

/-- P73 (5), (27) give a width-independent mean-square modulus on moment-bounded rows. -/
theorem outerColumn_ms_of_moments (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ), ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q X ≤ B → Outer.momA q Y ≤ B →
      ‖c' - c‖ < δ → Stab.ms (fun i => ‖Y i - X i‖) < δ →
      Stab.ms (outerColumn F c' Y - outerColumn F c X) < ε := by
  sorry

variable {M : ℕ} (P : ScalarProgram M d)

/-- P68 (9), R1, tracks every earlier register and G-var in the full row difference. -/
theorem rows_l2_near_reference (K : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      l2 (fun i => ‖P.rows K c' n V i - P.rows K c n W i‖) ≤ C * R ^ D := by
  sorry

/-- P68 (19) supplies the small-neighbourhood estimate used for Gaussian concentration. -/
theorem avg_near_reference (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      |P.avg f c' n V - P.avg f c n W| ≤ C * R ^ D / √n := by
  obtain ⟨C, D, hC, hD, hrows⟩ := rows_l2_near_reference P K
  let A : ℝ := 5 + 2 * C
  have hA : 0 ≤ A := by
    dsimp only [A]
    linarith only [hC]
  refine ⟨max 1 (|L| * A ^ p * C), D * p + D, le_max_left _ _, by omega, ?_⟩
  intro n R c c' W V hR hRn hW hc hX hVW hcc
  let X := P.rows K c n W
  let Y := P.rows K c' n V
  have hgap : l2 (fun i => ‖Y i - X i‖) ≤ C * R ^ D :=
    hrows n R c c' W V hR hRn hW hc hX hVW hcc
  -- The reference radius and the full row error bound the test's PL weight.
  have hRD : R ≤ R ^ D := le_self_pow₀ hR (by omega)
  have hS : 1 + 4 * R + 2 * l2 (fun i => ‖Y i - X i‖) ≤ A * R ^ D := by
    dsimp only [A]
    rw [add_mul, mul_assoc (2 : ℝ) C]
    linarith only [hR.trans hRD, hRD, hgap]
  -- The terminal test ignores the scalar slot, so its scalar difference is zero.
  have htest := ProgramsAS.l2_joint_le (h := fun (_ : Fin d → ℝ) u => f u)
    (m := c) (m' := c) (G := X) (G' := Y) (S := A * R ^ D)
    (abs_nonneg L) (ProgramsAS.jointBound_of_row hf) hc hX
    (by simpa only [sub_self, norm_zero, mul_zero, add_zero] using hS)
  simp only [sub_self, norm_zero, mul_zero, add_zero] at htest
  -- Cauchy–Schwarz converts the column norm to a mean at cost 1/√n.
  change |(∑ i, f (Y i)) / n - (∑ i, f (X i)) / n| ≤ _
  rw [← sub_div, ← sum_sub_distrib]
  refine ProgramsAS.abs_avg_le (v := fun i => f (Y i) - f (X i)) ?_
  have hR0 : 0 ≤ R := zero_le_one.trans hR
  calc
    _ ≤ |L| * (A * R ^ D) ^ p * l2 (fun i => ‖Y i - X i‖) := htest
    _ ≤ |L| * (A * R ^ D) ^ p * (C * R ^ D) := mul_le_mul_of_nonneg_left hgap (by positivity)
    _ = (|L| * A ^ p * C) * R ^ (D * p + D) := by
      rw [mul_pow, pow_add, pow_mul]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_right _ _) (pow_nonneg hR0 _)

/-- Compare two executions on exactly the same matrices, for arbitrarily slowly varying scalars. -/
theorem rows_ms_of_close_scalars (K : ℕ) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      Stab.ms (fun i => ‖P.rows K c' n W i - P.rows K c n W i‖) < ε := by
  sorry

theorem avg_of_close_scalars (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      |P.avg f c' n W - P.avg f c n W| < ε := by
  -- An order-zero kernel reads the outer row through a norm-nonincreasing projection.
  let F : ((Fin d → ℝ) × Slots K 0) → ℝ := fun x => f x.2.1
  have hF : PLn F |L| p := by
    let proj : ((Fin d → ℝ) × Slots K 0) →+ (Fin (K + K) → ℝ) :=
      (AddMonoidHom.fst _ _).comp (AddMonoidHom.snd _ _)
    exact Limits.PLn.comp_hom (f := f) hf proj fun x => (norm_fst_le x.2).trans (norm_snd_le x)
  obtain ⟨qf, hcol⟩ := outerColumn_ms_of_moments (r := 0) (F := F) hF
  obtain ⟨qr, hrow⟩ := rows_ms_of_close_scalars P K
  -- The common moment order supports both moduli, uniformly in the width.
  refine ⟨max qr qf, ?_⟩
  intro B hB ε hε
  obtain ⟨η, hη, htest⟩ := hcol B hB (ε ^ 2) (sq_pos_of_pos hε)
  obtain ⟨δ, hδ, hrows⟩ := hrow B hB η hη
  refine ⟨δ, hδ, ?_⟩
  intro n hn W c c' hW hc hc' hX hY hcc
  let X := P.rows K c n W
  let Y := P.rows K c' n W
  have hgap : Stab.ms (fun i => ‖Y i - X i‖) < η :=
    hrows hn W c c' hW hc hc' ((Outer.momA_mono (le_max_left qr qf) X).trans hX)
      ((Outer.momA_mono (le_max_left qr qf) Y).trans hY) hcc
  -- The kernel ignores its scalar argument, so both column evaluations can use c.
  have hms := htest hn c c X Y hc hc ((Outer.momA_mono (le_max_right qr qf) X).trans hX)
    ((Outer.momA_mono (le_max_right qr qf) Y).trans hY)
    (by simpa only [sub_self, norm_zero] using hη) hgap
  have heval (Z : Fin n → Fin (K + K) → ℝ) : outerColumn F c Z = fun i => f (Z i) :=
    funext fun i => Outer.vstat_zero (fun _ => f (Z i)) Z
  rw [heval Y, heval X] at hms
  -- The square of the mean test difference is at most its mean square.
  have hs := (InProb.avg_sq_le (fun i => f (Y i) - f (X i))).trans_lt hms
  change |(∑ i, f (Y i)) / n - (∑ i, f (X i)) / n| < ε
  rw [← sub_div, ← sum_sub_distrib]
  simpa only [abs_of_pos hε] using (sq_lt_sq.mp hs)

end TensorEngine.Programs.OuterAS
