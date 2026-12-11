import TensorEngine.Proofs.VardimRate.BetaStar.Empirical
import TensorEngine.Proofs.VardimRate.BetaStar.MomentError

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Equations (2.18)–(2.19), including the full Gram blocks and all live terminal moments. -/
def ApproxEquations (ρ : C → ℝ) (θ : P.Params) (δ : ℝ) : Prop :=
  (∀ t, ∀ r ∈ insert t (P.same t), ∀ s ∈ insert t (P.same t),
    |(∑ i ∈ insert t (P.same t), (if i ≤ r then θ.a r i else 0) *
        (if i ≤ s then θ.a s i else 0)) -
      P.spec.hatScale ρ t * P.rowMean (P.spec.inputClass t)
        (fun z => P.rowH θ z r * P.rowH θ z s)| ≤ δ) ∧
  (∀ j : Fin P.T, P.keptMoment j →
    |θ.mu j - P.rowMean (P.spec.momentClass j) (fun z => P.rowMoment θ z j)| ≤ δ)

/-- Prefix ball control, with earlier but not current coefficients restricted. -/
def PrefixBound (θ : P.Params) (t : ℕ) (K : ℝ) : Prop :=
  (∀ r s : Fin P.T, r.val < t → |θ.a r s| ≤ K ∧ |θ.gamma r s| ≤ K) ∧
  ∀ j : Fin P.T, j.val < t → |θ.mu j| ≤ K

/-- Radii chosen before the good-event constants or accuracy parameters. -/
structure Radii (R : ℝ) where
  radius : ℕ → ℝ
  positive : ∀ j, 0 < radius j
  mono : Monotone radius
  step : ∀ (θ : P.Params) (t : Fin P.T), P.PrefixBound θ t (radius t) →
    |θ.mu t| ≤ 2 + |P.rowMean (P.spec.momentClass t) (fun z => P.rowMoment θ z t)| →
    (∀ s, |θ.a t s| ≤ Real.sqrt
      (R * (2 + P.rowMean (P.spec.inputClass t) (fun z => P.rowH θ z t ^ 2)))) →
    (∃ ratio : ℝ, 1/R ≤ ratio ∧ ratio ≤ R ∧ ∀ s ∈ P.opposite t,
      (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0) * θ.gamma t i) =
        ratio * P.rowMean (P.spec.inputClass t) (fun z => z s * P.rowH θ z t)) →
    (∀ s ∈ P.opposite t, |θ.gamma t s| ≤
      sInf {B : ℝ | 0 ≤ B ∧ ∃ γ : Fin P.T → ℝ,
        (∀ r, |γ r| ≤ B) ∧ ∀ r ∈ P.opposite t,
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0) * γ i) =
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0) * θ.gamma t i)} + 1) →
    (∀ s ∉ P.opposite t, θ.gamma t s = 0) →
    P.PrefixBound θ (t.val+1) (radius (t.val+1))

/-- Deterministic construction of the balls, using the bounded solution of Stein at each prefix. -/
theorem remainder_radii (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (hR : 1 ≤ R) :
    Nonempty (P.Radii R) := by
  sorry

/-- The row error in the unnormalized Euclidean norm. -/
def gError (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T) : Vec (Coord n) :=
  P.outputs n x.1 t - embed n (P.spec.outputClass t)
    (fun i => P.rowG θ (P.gaussianRow n x (P.spec.outputClass t) i) t)

/-- The input error in the unnormalized Euclidean norm. -/
def hError (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T) : Vec (Coord n) :=
  P.inputs n x.1 t - embed n (P.spec.inputClass t)
    (fun i => P.rowH θ (P.gaussianRow n x (P.spec.inputClass t) i) t)

/-- The deterministic conclusions of Lemma 5 (first error zero; output and Gram anchoring). -/
structure Decomposition (n : C → ℕ) (x : P.Sample n) (p : ℕ) (K : P.Radii R) (B δ Y : ℝ) where
  θ : P.Params
  prefix_bound : ∀ t ≤ P.T, P.PrefixBound θ t (K.radius t)
  bound : θ.Bounded (K.radius P.T)
  actual_a : ∀ t s, θ.a t s =
    if t = s then (P.queries n).diag (P.inputs n x.1) t
    else if s ∈ P.same t then (P.queries n).coeff (P.inputs n x.1) t s else 0
  actual_mu : ∀ t : Fin P.T, P.keptMoment t → θ.mu t = outMoment P.spec n x.1 t
  stein : P.Stein (VardimRate.minimumRatios n) θ
  first_error : ∀ t : Fin P.T, P.rank t = 0 → P.gError n x θ t = 0
  g_error : ∀ t : Fin P.T, ‖P.gError n x θ t‖ ≤ B * Y ^ (((p+1 : ℕ) ^ (P.rank t / 2) : ℝ) / 2)
  h_error : ∀ t : Fin P.T, ‖P.hError n x θ t‖ / Real.sqrt (n (P.spec.inputClass t)) ≤ δ
  equations : P.ApproxEquations (VardimRate.minimumRatios n) θ (B * δ)
  test_error : |P.average n x.1 - P.rowMean P.testClass (P.rowTest θ)| ≤ B * δ

/-- The remainder induction (2.4)–(2.10), applied pointwise on the good event. -/
theorem decompose (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) (hpl : MomentTransfer)
    (hinv : ∀ n, (∀ c, 0 < n c) → ∀ (x : P.Sample n) t,
      (P.queries n).InverseEq (P.weights n x.1) (P.inputs n x.1) (P.noise n x) t) :
    ∃ B > (0 : ℝ), ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ ∃ N : ℕ, ∀ n, Balanced n R (minDim n) → N ≤ minDim n →
    ∀ x, let Y := c₀ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
    P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.Decomposition n x p K B δ Y) := by
  sorry

end TensorEngine.VardimReal.BetaStar.Program
