import Mathlib.Data.Finset.Sort
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.BetaStar.Degrees

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} (P : Program C)

namespace Program

/-- Bounded finite row parameters: lower triangular hats, Onsager coefficients, and realized moments. -/
structure Params where
  a : Fin P.T → Fin P.T → ℝ
  gamma : Fin P.T → Fin P.T → ℝ
  mu : Fin P.T → ℝ

variable {P} in
/-- Uniform bound on all parameters; the sup ball is equivalent to the paper's Euclidean ball. -/
def Params.Bounded (θ : P.Params) (K : ℝ) : Prop :=
  (∀ t r, |θ.a t r| ≤ K ∧ |θ.gamma t r| ≤ K) ∧ ∀ t, |θ.mu t| ≤ K

variable [DecidableEq C]

/-- Previous uses of the same matrix and orientation. -/
def same (t : Fin P.T) : Finset (Fin P.T) :=
  univ.filter fun s => s < t ∧ P.spec.sameClass t s

/-- Previous uses in the opposite orientation. -/
def opposite (t : Fin P.T) : Finset (Fin P.T) :=
  univ.filter fun s => s < t ∧ P.spec.reverse t s

/-- Hat coordinates from the row innovations and Gram–Schmidt coefficients. -/
def hats (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  ∑ s ∈ insert t (P.same t), θ.a t s * z s


/-- Read a prefix of the finite parameter vector, extended by zero outside its horizon. -/
def momPrefix (θ : P.Params) (k : ℕ) : Fin k → ℝ := fun b =>
  if h : b.val < P.T then θ.mu ⟨b, h⟩ else 0

/-- Scaled row input to a slot, read only from its class and its prefix. -/
def rowInput (θ : P.Params) (k : ℕ) (v : Fin k → ℝ) : ℝ :=
  P.spec.σ k * P.spec.φ k (P.momPrefix θ k)
    (fun s => if P.spec.outputClass s = P.spec.inputClass k then v s else 0)

/-- Symbolic unwind in formal hat coordinates, with arbitrary fixed moment scalars. -/
def symbolic (θ : P.Params) (u : Fin P.T → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let v := symbolic θ u k
    Fin.snoc v (if hk : k < P.T then
      u ⟨k, hk⟩ + ∑ r ∈ P.opposite ⟨k, hk⟩,
        θ.gamma ⟨k, hk⟩ r * P.rowInput θ r (fun s => if hs : s.val < k then v ⟨s, hs⟩ else 0)
      else 0)

/-- Main row G-var of (2.2). -/
def rowG (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  P.symbolic θ (P.hats θ z) P.T t

/-- Main row H-var, using the realized moments rather than replacing them by expectations. -/
def rowH (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  P.rowInput θ t (fun s => P.rowG θ z (Fin.castLE t.isLt.le s))

/-- Paper moment integrand at fixed row parameters. -/
def rowMoment (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  P.spec.ψ t (P.momPrefix θ t) (fun s =>
    if P.spec.outputClass s = P.spec.momentClass t then P.rowG θ z (Fin.castLE t.isLt.le s) else 0)

/-- Paper test integrand at fixed row parameters. -/
def rowTest (θ : P.Params) (z : Fin P.T → ℝ) : ℝ :=
  P.test (Fin.append θ.mu (fun t => if P.spec.outputClass t = P.testClass then P.rowG θ z t else 0))

/-- The exact Stein equations (2.3), with matrix variance absorbed into the scaled inputs. -/
def Stein (ρ : C → ℝ) (θ : P.Params) : Prop :=
  ∀ t, ∀ s ∈ P.opposite t,
    P.spec.hatScale ρ t * (∫ z, z s * P.rowH θ z t ∂Programs.stdPi P.T) =
      ∑ r ∈ P.opposite t, (if s ≤ r then θ.a r s else 0) * θ.gamma t r

/-- Possible γ coefficients at one step, given the prefix and frozen moments. -/
theorem stein_step (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) (K R : ℝ) (hK : 0 < K) (hR : 1 ≤ R) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params) (ratio : ℝ), θ.Bounded K → 1/R ≤ ratio → ratio ≤ R →
      ∃ γ : Fin P.T → ℝ, (∀ r, |γ r| ≤ B) ∧
        ∀ s ∈ P.opposite t,
          ratio * (∫ z, z s * P.rowH θ z t ∂Programs.stdPi P.T) =
            ∑ r ∈ P.opposite t, (if s ≤ r then θ.a r s else 0) * γ r := by
  sorry

/-- Moments before a real query or needed by the final test; other terminal scalars can be dropped. -/
def keptMoment (j : ℕ) : Prop := j ∈ P.liveMoments ∨ ∃ r ∈ P.steps, j < r

/-- All scalar reads of kept moments or real queries are themselves kept. -/
theorem kept_moment_closed (p q : ℕ) (hp : P.Valid p q) :
    (∀ t ∈ P.steps, ∀ j ∈ (P.inputReads t).scalar, P.keptMoment j) ∧
    (∀ t < P.T, P.keptMoment t → ∀ j ∈ (P.momentReads t).scalar, P.keptMoment j) ∧
    (∀ j ∈ P.testReads.scalar, P.keptMoment j) := by
  sorry

/-- Number of real MatMuls strictly before a padded slot (the zero-based paper index). -/
def rank (t : ℕ) : ℕ := (P.steps.filter (· < t)).card

/-- The ordered slot of a compact MatMul index. -/
def slot (t : ℕ) : ℕ := (P.steps.sort).getD t P.T

/-- Compact graph for (4.1)–(4.5); dummy moment slots do not affect depth. -/
def compactGraph (p : ℕ) : Graph where
  reads := fun t => ((P.inputReads (P.slot t)).vec).image P.rank
  reverse := fun t => (range t).filter (fun s => P.spec.reverse (P.slot t) (P.slot s))
  degree := fun _ => p

/-- Compact rank and slot are inverses on real MatMuls. -/
theorem rank_slot (t : ℕ) (ht : t ∈ P.steps) :
    P.rank t < P.depth ∧ P.slot (P.rank t) = t := by
  sorry

/-- The symbolic unwind observes only the computed active hat support, after inactive coefficients are set to zero. -/
theorem symbolic_support (p q : ℕ) (hp : P.Valid p q) (θ : P.Params)
    (hzero : ∀ t r : Fin P.T, r ∈ P.opposite t → t.val ∈ P.steps → r.val ∈ P.steps →
      P.rank r ∉ (P.compactGraph p).active (P.rank t) → θ.gamma t r = 0)
    (t : Fin P.T) (ht : t.val ∈ P.steps) (u v : Fin P.T → ℝ)
    (huv : ∀ r : Fin P.T, r.val ∈ P.steps →
      P.rank r ∈ ((P.compactGraph p).budget (P.rank t)).gs → u r = v r) :
    P.symbolic θ u P.T t = P.symbolic θ v P.T t := by
  sorry

/-- The uniform-class row-degree bound (2.2) on compact MatMul rank. -/
theorem row_growth (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params), θ.Bounded K → ∀ z (t : Fin P.T), t.val ∈ P.steps →
      |P.rowG θ z t| ≤ B * (1 + ‖z‖ ^ ((p+1) ^ (P.rank t / 2))) ∧
      |P.rowH θ z t| ≤ B * (1 + ‖z‖ ^ ((p+1) ^ ((P.rank t + 1) / 2))) := by
  sorry

variable {P} in
/-- Compact norm on the differences of the three parameter arrays. -/
def Params.gap (θ θ' : P.Params) : ℝ :=
  max ‖θ.a - θ'.a‖ (max ‖θ.gamma - θ'.gamma‖ ‖θ.mu - θ'.mu‖)

/-- Uniform parameter Lipschitz bounds with the very same row envelopes. -/
theorem row_parameter_lip (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    ∃ B > (0 : ℝ), ∀ (θ θ' : P.Params), θ.Bounded K → θ'.Bounded K → ∀ z (t : Fin P.T),
      t.val ∈ P.steps →
      |P.rowG θ z t - P.rowG θ' z t| ≤ B * θ.gap θ' * (1 + ‖z‖ ^ ((p+1) ^ (P.rank t / 2))) ∧
      |P.rowH θ z t - P.rowH θ' z t| ≤ B * θ.gap θ' * (1 + ‖z‖ ^ ((p+1) ^ ((P.rank t + 1) / 2))) := by
  sorry

end Program
end TensorEngine.VardimReal.BetaStar
