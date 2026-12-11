import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimRate.BetaStar.Remainder

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder Matrix Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Compact normalized box K_R. -/
def RatioBox (_P : Program C) (R : ℝ) (ρ : C → ℝ) : Prop :=
  (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) ∧ ∃ c, ρ c = 1

/-- The balanced profile supplies a point of the normalized ratio box. -/
theorem profile_ratios (n : C → ℕ) (R : ℝ) (hn : Balanced n R (minDim n)) :
    P.RatioBox R (VardimRate.minimumRatios n) := by
  sorry

/-- The row correction term in the paper's opposite-orientation basis. -/
def zdot (θ : P.Params) (t : Fin P.T) (z : Fin P.T → ℝ) : ℝ :=
  ∑ r ∈ P.opposite t, θ.gamma t r * P.rowH θ z r

/-- Exact opposite-orientation normal equations (2.16). -/
theorem zdot_normal (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0)
    (t : Fin P.T) (r : Fin P.T) (hr : r ∈ P.opposite t) :
    P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
      (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t) := by
  sorry

/-- Projection on the reverse hats, expressed by its orthogonality equations in L². -/
theorem zdot_projection (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0) (t : Fin P.T) :
    let c := P.spec.inputClass t
    let lin := fun a : Fin P.T → ℝ => fun z => ∑ r ∈ P.opposite t, a r * P.hats θ z r
    let image := fun a : Fin P.T → ℝ => fun z => ∑ r ∈ P.opposite t, a r * P.rowH θ z r
    (∀ a, P.rowMean c (fun z => lin a z ^ 2) =
      P.spec.hatScale ρ t * P.spec.aspect ρ t * P.rowMean (P.spec.outputClass t) (fun z => image a z ^ 2)) ∧
    ∃ a : Fin P.T → ℝ,
      (∀ r ∈ P.opposite t, P.rowMean c (fun z => P.hats θ z r * (P.rowH θ z t - lin a z)) = 0) ∧
      (P.zdot θ t ∘ P.mask (P.spec.outputClass t)) =ᵐ[Programs.stdPi P.T]
        fun z => P.spec.hatScale ρ t * image a (P.mask (P.spec.outputClass t) z) := by
  sorry

/-- Moore–Penrose form and a.s. uniqueness, including singular reverse-history Gram. -/
theorem zdot_pseudoinverse (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0) (t : Fin P.T) :
    let A : Matrix (Fin P.T) (Fin P.T) ℝ := Matrix.of fun r s =>
      if r ∈ P.opposite t ∧ s ∈ P.opposite t then
        P.rowMean (P.spec.outputClass t) (fun z => P.rowH θ z r * P.rowH θ z s) else 0
    let b : Fin P.T → ℝ := fun r => if r ∈ P.opposite t then
      (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t)
        (fun z => P.hats θ z r * P.rowH θ z t) else 0
    let combination := fun a : Fin P.T → ℝ => fun z =>
      ∑ r ∈ P.opposite t, a r * P.rowH θ (P.mask (P.spec.outputClass t) z) r
    (∃ a, A *ᵥ a = b) ∧
    (∀ a, (A *ᵥ a = b) ↔ combination a =ᵐ[Programs.stdPi P.T] P.zdot θ t ∘ P.mask (P.spec.outputClass t)) ∧
    combination ((cfc (·⁻¹ : ℝ → ℝ) A) *ᵥ b) =ᵐ[Programs.stdPi P.T] P.zdot θ t ∘ P.mask (P.spec.outputClass t) := by
  sorry

/-- Symbolic input map: unwind with formal hats, not independent innovations. -/
def symbolicInput (θ : P.Params) (t : Fin P.T) (u : Fin P.T → ℝ) : ℝ :=
  P.rowInput θ t (P.symbolic θ u t)

/-- Gaussian smoothing of the finite symbolic input. -/
def smoothInput (θ : P.Params) (t : Fin P.T) (ε : ℝ) (u : Fin P.T → ℝ) : ℝ :=
  ∫ z, P.symbolicInput θ t (u + ε • z) ∂Programs.stdPi P.T

/-- Yang's expected-partial representation (2.17), and its mollified L² extension. -/
theorem zdot_expected_partials (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0) (t : Fin P.T) :
    let readout := fun (f : (Fin P.T → ℝ) → ℝ) z =>
      ∑ r ∈ P.opposite t, P.spec.hatScale ρ t *
        P.rowMean (P.spec.inputClass t)
          (fun w => fderiv ℝ f (P.hats θ w) (Pi.single r 1)) * P.rowH θ z r
    (Differentiable ℝ (P.symbolicInput θ t) →
      (readout (P.symbolicInput θ t) ∘ P.mask (P.spec.outputClass t)) =ᵐ[Programs.stdPi P.T]
        (P.zdot θ t ∘ P.mask (P.spec.outputClass t))) ∧
    Filter.Tendsto (fun ε => P.rowMean (P.spec.outputClass t)
      (fun z => (readout (P.smoothInput θ t ε) z - P.zdot θ t z) ^ 2))
      (𝓝[>] (0 : ℝ)) (𝓝 0) := by
  sorry

/-- Lemma 6a: the exact equations recover the complete Gaussian stage and the frozen scalars. -/
theorem exact_stage (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0)
    (hnormal : ∀ t r : Fin P.T, r ∈ P.opposite t →
      P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
        (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t)) :
    let S := P.spec.freeze (P.spec.alpha ρ)
    (Programs.stdPi P.T).map (fun z => (WithLp.toLp 2 (P.hats θ z) : Vec (Fin P.T))) =
      multivariateGaussian 0 ((S.stage ρ P.T).hatCov P.T) ∧
    (∀ j : Fin P.T, P.keptMoment j → θ.mu j = P.spec.alpha ρ j) ∧
    (∀ t : Fin P.T, P.zdot θ t =ᵐ[Programs.stdPi P.T] fun z =>
      P.spec.feedbackDot ρ t (WithLp.toLp 2 (P.hats θ z))) ∧
    P.rowMean P.testClass (P.rowTest θ) = P.center ρ := by
  sorry

/-- Compactness at the moving center (2.20), after exact solutions have been identified. -/
theorem anchor (p q : ℕ) (hp : P.Valid p q) (R K ε : ℝ) (hR : 1 ≤ R) (hK : 0 < K) (hε : 0 < ε)
    (hexact : ∀ (ρ : C → ℝ), P.RatioBox R ρ → ∀ θ : P.Params, P.Stein ρ θ →
      P.ApproxEquations ρ θ 0 → P.rowMean P.testClass (P.rowTest θ) = P.center ρ) :
    ∃ η > (0 : ℝ), ∀ ρ, P.RatioBox R ρ → ∀ θ : P.Params, θ.Bounded K → P.Stein ρ θ →
      P.ApproxEquations ρ θ η → |P.rowMean P.testClass (P.rowTest θ) - P.center ρ| ≤ ε/2 := by
  sorry

end TensorEngine.VardimReal.BetaStar.Program
