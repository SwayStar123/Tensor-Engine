-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.FrozenStats

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- L^q error restricted to rows that differ by more than the cutoff. -/
def Program.badRowError {k d n : ℕ} (q : ℕ) (δ : ℝ) (W : Draw M n)
    (a a₀ : Row d) (f : Kernel k d) : ℝ :=
  avg fun i => if δ < ‖P.rows k n W i - P.frozenRows k n W i‖ then
    |f (P.rows k n W i, a) - f (P.frozenRows k n W i, a₀)| ^ q else 0

/-- Polynomial growth on the good coordinates and the square-error bound control the bad rows. -/
lemma bad_rows_small (mode : Mode) (S : Set ℕ) {k q d : ℕ}
    (hq : q = 1 ∨ q = 2) (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hg : MixedGrowth S q f θ₀) {δ : ℝ} (hδ : 0 < δ) :
    Conv mode.rate (fun n W => P.badRowError q δ W (θ n W) θ₀ f) 0 := by
  sorry

end TensorEngine.Programs.RankFree
