-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Continuity
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.NoRank.Zdot
import TensorEngine.Proofs.Programs.Rate.Fast

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- The two square modes of the reduction lemma. -/
inductive Mode
  | fast
  | probability

/-- Error-tail ideal selected by the mode. -/
def Mode.rate : Mode → RatePred
  | .fast => Rate.FastRate
  | .probability => Rate.ProbRate

/-- Fixed-ceiling fast tails, or ordinary boundedness in probability. -/
def Mode.bdd {M : ℕ} (mode : Mode) (Y : ∀ n, Draw M n → ℝ) : Prop :=
  match mode with
  | .fast => ∃ B : ℝ, Rate.FastRate fun n => matsLaw M n {W | B < Y n W}
  | .probability => Stab.BddInProb Y

/-- A row projected onto S (zero in its complementary coordinates). -/
def mask {k : ℕ} (S : Set ℕ) (u : Row k) : Row k :=
  fun j => if (j : ℕ) ∈ S then u j else 0

/-- T2.3 growth relative to S, with a strictly subcritical mixed exponent. -/
def MixedGrowth {k l : ℕ} (S : Set ℕ) (q : ℕ) (f : Kernel k l) (θ : Row l) : Prop :=
  ∃ ρ > 0, ∃ A ≥ 0, ∃ p₁ p₂ : ℕ, ∃ α : ℝ, 0 ≤ α ∧ α < 2 / (q : ℝ) ∧
    ∀ u a, ‖a - θ‖ ≤ ρ →
      |f (u, a)| ≤ A * ((1 + ‖mask S u‖) ^ p₁ +
        (1 + ‖mask S u‖) ^ p₂ * (1 + ‖mask Sᶜ u‖) ^ α +
        (1 + ‖mask Sᶜ u‖) ^ (2 / (q : ℝ)))

/-- The growth and oscillation clauses of (S,q)-admissibility. -/
def Admissible {k l : ℕ} (S : Set ℕ) (q : ℕ) (f : Kernel k l)
    (μ : Measure (Row k)) (θ : Row l) : Prop :=
  Measurable f ∧ MixedGrowth S q f θ ∧ ∃ p, Oscillation p f μ θ

variable {M K L : ℕ} (P : Program M K L)

/-- Fast even coordinate moments or in-probability masked-row moments at a prefix. -/
def Program.momBdd (mode : Mode) (S : Set ℕ) (k : ℕ) : Prop :=
  match mode with
  | .fast => ∀ t < k, t ∈ S → ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows k n W) t)
  | .probability => NoRank.MomBdd (fun n W i => mask S (P.rows k n W i))

/-- Moments of the opposite-class sum, without termwise flatness. -/
def Program.zdotSumMom (mode : Mode) : Prop :=
  ∀ k < K, ∀ r > 0, mode.bdd fun n W =>
    mom (2 * r) (∑ t ∈ range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
      NoRank.zdot P.mat P.tr P.input n K W k t else 0)

/-- Prefix invariant: coupled rows, scalars, and selected higher moments. -/
def Program.prefix (mode : Mode) (S : Set ℕ) (k : ℕ) : Prop :=
  P.frozenCv mode.rate k ∧ P.scalarCv mode.rate k ∧ P.momBdd mode S k

/-- Admissibility of every matrix input and scalar instruction. -/
structure Program.Mixed (S : Set ℕ) : Prop where
  gate : ∀ k < K, Admissible S 2 (P.φ k) (P.law k) (fun l => P.star k l)
  scalar : ∀ l < L, match P.scalar l with
    | .inl f => Admissible S 1 f (P.law (P.stage l)) (fun a => P.star (P.stage l) a)
    | .inr f => Measurable f ∧ ContinuousAt f (fun a => P.star (P.stage l) a)

end TensorEngine.Programs.RankFree
