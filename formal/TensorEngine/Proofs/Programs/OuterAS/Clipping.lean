import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.StableDegree.Domination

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
  have hB : 0 ≤ B := (norm_nonneg (s 0)).trans (hs 0)
  -- The successor estimate needs several moment orders of the same prefix.
  revert hb q
  induction b with
  | zero =>
      intro hb q
      refine (Outer.momDom_const (a := a) 1).mono fun n _ G => ?_
      have hrow (i : Fin n) : ‖Outer.row P.order (P.kernel (s n)) G 0 hb i‖ = 0 := by
        rw [norm_eq_zero]
        funext j
        exact j.elim0
      simp only [Outer.momA, hrow, add_zero, one_pow]
      exact Outer.avg_const_le zero_le_one
  | succ b ih =>
      intro hb q
      have hprev : b ≤ a := Nat.le_of_succ_le hb
      obtain ⟨A, L, p, _, hkernel⟩ := kernel_bounds_on_cube P b hB
      -- The kernel value at zero may vary with width, but its bound is common to the cube.
      let C (n : ℕ) : ℝ := |P.kernel (s n) b 0 0| + |L|
      have hC (n : ℕ) : 0 ≤ C n := add_nonneg (abs_nonneg _) (abs_nonneg _)
      have hcoeff : Outer.MomDom (fun n (_ : Fin n → Fin a → ℝ) => C n) :=
        (Outer.momDom_const (a := a) (A + |L|)).mono fun n _ _ =>
          add_le_add (hkernel (s n) (hs n)).1 le_rfl
      -- Each inner slot contributes one power of the prefix moment.
      have hslots := (ih hprev (p + 1)).pow (fun _ _ => Outer.momA_nonneg _ _) (P.order b)
      have hprod := hcoeff.mul hslots (fun _ _ => pow_nonneg (Outer.momA_nonneg _ _) _)
      have hweight := ((Outer.momDom_const 1).add hprod).pow (fun n G =>
        add_nonneg zero_le_one (mul_nonneg (hC n)
          (pow_nonneg (Outer.momA_nonneg (p + 1) (Outer.row P.order (P.kernel (s n)) G b hprev)) _))) q
      have hsum := (Outer.momDom_momA (2 * q)).add (ih hprev (2 * q * (p + 1)))
      -- These two factors are exactly the pathwise successor bound at the selected scalar.
      refine (hweight.mul hsum (fun _ _ => add_nonneg (Outer.momA_nonneg _ _)
        (Outer.momA_nonneg _ _))).mono fun n _ G => ?_
      exact Outer.momA_row_succ_le (ψ := P.kernel (s n)) (hkernel (s n) (hs n)).2 G hb q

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
  obtain ⟨_, _, hclip⟩ := clippable_atWidth P hs K
  have hG : NoRank.MomBdd (fun n W => GenX.gvarsT P.mat P.tr X n K W) :=
    ClipMom.momBdd_of_clippable hclip
  obtain ⟨C, m, hC, hrow⟩ := momDom_rows_atWidth P hs K (le_refl K) q
  -- Row domination holds at every positive width, hence eventually along the width sequence.
  refine Tight.mono ((eventually_ge_atTop (1 : ℕ)).mono ?_) ((Outer.tight_momA hG m).const_mul hC)
  intro n hn W
  let G := Outer.exG P.mat P.tr P.scale P.order (P.kernel (s n)) n K W
  -- Both input maps read the same scalar at every instruction of this width.
  have hexec : GenX.gvarsT P.mat P.tr X n K W = G :=
    StableDeg.gvarsT_congr_X P.mat P.tr X (Outer.xO P.order (P.kernel (s n)) P.scale) n W K
      (fun _ _ _ _ => rfl)
  calc
    Outer.momA q (P.rows K (s n) n W) ≤ C * Outer.momA m G := hrow n hn G
    _ = C * Outer.momA m (GenX.gvarsT P.mat P.tr X n K W) :=
      congrArg (fun H => C * Outer.momA m H) hexec.symm

/-- The probability bound at one deterministic parameter is uniform in that parameter. -/
theorem rowMoment_tight_uniform (K q : ℕ) (hB : 0 ≤ B) (η : ℝ≥0∞) (hη : 0 < η) :
    ∃ t : ℝ, ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t < Outer.momA q (P.rows K c n W)} ≤ η := by
  sorry

end TensorEngine.Programs.OuterAS
