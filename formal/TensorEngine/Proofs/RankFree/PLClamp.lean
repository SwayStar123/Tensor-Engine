-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Reduction

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)



/-- Joint pseudo-Lipschitz bound with the scalar arguments restricted to a cube. -/
def LocalPL {k l : ℕ} (p : ℕ) (f : Kernel k l) (θ : Row l) : Prop :=
  Measurable f ∧ ∃ ρ > 0, ∃ C ≥ 0, ∀ u v a b, ‖a - θ‖ ≤ ρ → ‖b - θ‖ ≤ ρ →
    |f (u, a) - f (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖) * (1 + ‖u‖ ^ p + ‖v‖ ^ p)

variable {M K L : ℕ} (P : Program M K L)

/-- Local PL matrix gates of degree at most p. -/
def Program.gatePL (p : ℕ) : Prop :=
  ∀ k < K, LocalPL p (P.φ k) (fun l => P.star k l)

/-- Local PL moments and locally Lipschitz scalar maps. -/
def Program.scalarPL (p : ℕ) : Prop :=
  ∀ l < L, match P.scalar l with
  | .inl f => LocalPL p f (fun a => P.star (P.stage l) a)
  | .inr f => LocalPL 0 (fun w : Row 0 × Row l => f w.2) (fun a => P.star (P.stage l) a)

/-- G9's uniform exponent; D counts matrix multiplications only. -/
def beta (D p out : ℕ) : ℝ :=
  min 1 (min (1 / ((p : ℝ) + 1) ^ (D / 2 : ℕ))
    (2 / (((out : ℝ) + 1) * ((p : ℝ) + 1) ^ ((D - 1) / 2 : ℕ))))

/-- A stretched-exponential upper tail at a specified exponent. -/
def Stretched (β : ℝ) (a : ℕ → ℝ≥0∞) : Prop :=
  ∃ C > 0, ∃ c > 0, ∀ n ≥ 1, a n ≤ ENNReal.ofReal (C * Real.exp (-c * (n : ℝ) ^ β))

/-- Coordinatewise projection onto the scalar cube. -/
def clamp {l : ℕ} (θ : Row l) (ρ : ℝ) (a : Row l) : Row l :=
  fun j => max (θ j - ρ) (min (θ j + ρ) (a j))

/-- The globally regular program obtained by clamping each scalar read. -/
def Program.clamped (ρ : ℝ) : Program M K L :=
  { P with
    φ := fun k w => P.φ k (w.1, clamp (fun l => P.star k l) ρ w.2)
    scalar := fun l => match P.scalar l with
      | .inl f => .inl fun w => f (w.1, clamp (fun a => P.star (P.stage l) a) ρ w.2)
      | .inr f => .inr fun a => f (clamp (fun j => P.star (P.stage l) j) ρ a) }

/-- Globally joint PL for inputs and moments, with scalar maps treated as row-constant moments. -/
def Program.globalPL (p : ℕ) : Prop :=
  (∀ k < K, ∃ C, Limits.PLn (P.φ k) C p) ∧
    ∀ l < L, match P.scalar l with
    | .inl f => ∃ C, Limits.PLn f C p
    | .inr f => ∃ C, Limits.PLn f C p

lemma local_pl_hcont {k l p : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (hν : Measurable.PolyMoments ν) (hf : LocalPL p f θ) : HCont (p + 1) f ν θ := by
  sorry

lemma pl_program_hcont (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p)
    :
    P.gateCont (fun _ => p + 1) ∧ P.scalarCont (fun _ => p + 1) := by
  sorry

lemma clamp_global (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p) :
    ∃ ρ > 0, (P.clamped ρ).globalPL p := by
  sorry

lemma clamp_population (ρ : ℝ) (hρ : 0 < ρ) :
    (∀ k ≤ K, (P.clamped ρ).law k = P.law k) ∧
      ∀ k ≤ K, ∀ l, (P.clamped ρ).star k l = P.star k l := by
  sorry

end TensorEngine.Programs.RankFree
