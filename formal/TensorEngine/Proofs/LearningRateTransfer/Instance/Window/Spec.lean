import TensorEngine.Proofs.LearningRateTransfer.Instance.OrderOne
import TensorEngine.OpsReal.Gelu

/-! Interface of the order-one window certificate at target 1 on [1/4, 5] (p4b §2–§4).

The window `OrderOneWindow (1/4) 3 5 (1/20) (1/1024)` rests on two packages that meet only through the propositions
below:
* analysis (`Window/Kernel`, `Criterion`, `Mixture`, `Ledger`, `Quadrature`): the monotonicity criterion, the
  erf-mixture approximation and convolution identities, the replacement-error ledger, the midpoint rule and the
  Gaussian tail;
* the checker (`Window/Check/…`): exact dyadic interval and jet evaluation of the one-dimensional integrands defined
  here, giving `NodeBounds` and, from the analytic inputs, `WindowGates`. -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-! ### The erf mixture (p4b §3.1–§3.2) -/

/-- The mixture scales κ_j. -/
def mixK : Fin 3 → ℚ := ![53697034 / 10 ^ 8, 85457706 / 10 ^ 8, 132747250 / 10 ^ 8]

/-- The mixture weights w_j (positive, summing to 1). -/
def mixW : Fin 3 → ℚ := ![20753047 / 10 ^ 8, 58672273 / 10 ^ 8, 20574680 / 10 ^ 8]

/-- The uniform approximation tolerance δ = 1/1024. -/
def tol : ℝ := 1 / 1024

/-- φ̃ = Σ w_j erf(κ_j x), the approximation of tanh. -/
def phiT (x : ℝ) : ℝ := ∑ j, (mixW j : ℝ) * ScalarErf.erf ((mixK j : ℝ) * x)

/-- d̃ = φ̃′ = Σ (2 w_j κ_j / √π) e^{−κ_j² x²}, the approximation of d = sech². -/
def dT (x : ℝ) : ℝ :=
  ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2))

/-- r_j = 1 + 2 κ_j² v. -/
def mixR (j : Fin 3) (v : ℝ) : ℝ := 1 + 2 * (mixK j : ℝ) ^ 2 * v

/-- G_j(μ, v) = (2 w_j κ_j / √π) r_j^{−1/2} e^{−κ_j² μ² / r_j}. -/
def mixGj (j : Fin 3) (μ v : ℝ) : ℝ :=
  2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi / Real.sqrt (mixR j v) *
    Real.exp (-((mixK j : ℝ) ^ 2 * μ ^ 2 / mixR j v))

/-- G(μ, v) = E d̃(μ + √v Z) (13). -/
def mixG (μ v : ℝ) : ℝ := ∑ j, mixGj j μ v

/-- M(μ, v) = E φ̃(μ + √v Z) (13). -/
def mixM (μ v : ℝ) : ℝ := ∑ j, (mixW j : ℝ) * ScalarErf.erf ((mixK j : ℝ) * μ / Real.sqrt (mixR j v))

/-- M_v (14). -/
def mixMv (μ v : ℝ) : ℝ := -∑ j, mixGj j μ v * ((mixK j : ℝ) ^ 2 * μ / mixR j v)

/-- G_v (15). -/
def mixGv (μ v : ℝ) : ℝ :=
  ∑ j, mixGj j μ v * (2 * (mixK j : ℝ) ^ 4 * μ ^ 2 / mixR j v ^ 2 - (mixK j : ℝ) ^ 2 / mixR j v)

/-! ### The one-dimensional integrands (p4b §3.3–§3.4); `b` stands for β, `s` for the step -/

/-- v_s(u) = β s² d(u)². -/
def innerV (b s u : ℝ) : ℝ := b * s ^ 2 * d u ^ 2

/-- ∂_s v_s(u) = 2 β s d(u)². -/
def innerV' (b s u : ℝ) : ℝ := 2 * b * s * d u ^ 2

/-- The integrand of C̃. -/
def cInt (b s u : ℝ) : ℝ := Real.tanh u * mixM u (innerV b s u)

/-- The integrand of 1 − Q̃ (φ² = 1 − d). -/
def qInt (b s u : ℝ) : ℝ := mixG u (innerV b s u)

/-- The integrand of D̃. -/
def dInt (b s u : ℝ) : ℝ := d u * mixG u (innerV b s u)

/-- The integrand of C̃′. -/
def cInt' (b s u : ℝ) : ℝ := Real.tanh u * mixMv u (innerV b s u) * innerV' b s u

/-- The integrand of Q̃′. -/
def qInt' (b s u : ℝ) : ℝ := -(mixGv u (innerV b s u) * innerV' b s u)

/-- The integrand of D̃′. -/
def dInt' (b s u : ℝ) : ℝ := d u * mixGv u (innerV b s u) * innerV' b s u

/-- C̃. -/
def Ct (b s : ℝ) : ℝ := ∫ u, cInt b s u ∂γ

/-- Q̃. -/
def Qt (b s : ℝ) : ℝ := 1 - ∫ u, qInt b s u ∂γ

/-- D̃. -/
def Dt (b s : ℝ) : ℝ := ∫ u, dInt b s u ∂γ

/-- C̃′. -/
def Ct' (b s : ℝ) : ℝ := ∫ u, cInt' b s u ∂γ

/-- Q̃′. -/
def Qt' (b s : ℝ) : ℝ := ∫ u, qInt' b s u ∂γ

/-- D̃′. -/
def Dt' (b s : ℝ) : ℝ := ∫ u, dInt' b s u ∂γ

/-- The integrand of F̃ at step s, readout variance p (for q), covariance c, transpose correlation dd and residual
    variance e: with h = √p x, J = s(c + dd), μ = (c/p) h, v = e + J² d(h)², it is
    J d(h) G(μ, v) + s tanh(h) M(μ, v). -/
def outerInt (s p c dd e x : ℝ) : ℝ :=
  s * (c + dd) * d (Real.sqrt p * x) *
      mixG (c / p * (Real.sqrt p * x)) (e + (s * (c + dd)) ^ 2 * d (Real.sqrt p * x) ^ 2) +
    s * Real.tanh (Real.sqrt p * x) *
      mixM (c / p * (Real.sqrt p * x)) (e + (s * (c + dd)) ^ 2 * d (Real.sqrt p * x) ^ 2)

/-- F̃ (§3.4). -/
def Fout (s p c dd e : ℝ) : ℝ := ∫ x, outerInt s p c dd e x ∂γ

/-! ### The monotonicity quantities (p4b §2) over the true C, Q, D -/

/-- e′ = Q′ − 2 C C′ / q. -/
def eD (s : ℝ) : ℝ := Q' s - 2 * C s * C' s / q

/-- 𝒩 = J′ (1 + 2e) − J e′. -/
def Nn (s : ℝ) : ℝ := J' s * (1 + 2 * sigmaSq s) - J s * eD s

/-- 𝓑 = C′ D − C D′. -/
def Bb (s : ℝ) : ℝ := C' s * D s - C s * D' s

/-! ### The Gaussian smoothings of d and tanh (p4b §2.1), with the derivative forms of `outerSlope` -/

/-- k(μ, v) = E d(μ + √v Z). -/
def kS (μ v : ℝ) : ℝ := ∫ z, d (μ + Real.sqrt v * z) ∂γ

/-- k_μ = E d′(μ + √v Z), d′ = −2 tanh · d. -/
def kMu (μ v : ℝ) : ℝ := ∫ z, -2 * Real.tanh (μ + Real.sqrt v * z) * d (μ + Real.sqrt v * z) ∂γ

/-- k_v = E[d′(μ + √v Z) Z] / (2√v). -/
def kV (μ v : ℝ) : ℝ :=
  (∫ z, -2 * Real.tanh (μ + Real.sqrt v * z) * d (μ + Real.sqrt v * z) * z ∂γ) / (2 * Real.sqrt v)

/-- m(μ, v) = E tanh(μ + √v Z). -/
def mS (μ v : ℝ) : ℝ := ∫ z, Real.tanh (μ + Real.sqrt v * z) ∂γ

/-- m_v = E[d(μ + √v Z) Z] / (2√v). -/
def mV (μ v : ℝ) : ℝ := (∫ z, d (μ + Real.sqrt v * z) * z ∂γ) / (2 * Real.sqrt v)

/-! ### Analysis statements -/

/-- The smoothing facts (2)–(5) used by the decomposition, with the reflection symmetries. -/
def SmoothingFacts : Prop :=
  ∀ μ v : ℝ, 0 < v →
    0 < kS μ v ∧ 0 ≤ kV μ v + kS μ v / (1 + 2 * v) ∧
    kS (-μ) v = kS μ v ∧ kMu (-μ) v = -kMu μ v ∧ kV (-μ) v = kV μ v ∧
    mS (-μ) v = -mS μ v ∧ mV (-μ) v = -mV μ v ∧
    (0 ≤ μ → kMu μ v ≤ 0 ∧ μ * kS μ v ≤ mS μ v ∧ 0 ≤ mV μ v + mS μ v / (1 + 2 * v))

/-- The pointwise monotonicity criterion (1): the gate signs at s give F ≥ 0 and
    F′ ≥ 𝒩 F / (J(1 + 2e + 2J²)). -/
def CriterionStatement : Prop :=
  ∀ s : ℝ, 0 < s → 0 < C s → C' s ≤ 0 → 0 ≤ eD s → 0 ≤ Bb s → 0 < Nn s →
    0 ≤ F s ∧ Nn s * F s / (J s * (1 + 2 * sigmaSq s + 2 * J s ^ 2)) ≤ F' s

/-- Node checks on the grid x_j = j/N of [0, 6]: |tanh − φ̃| < ε₀ and |d − d̃| < ε₁ at each node. -/
def NodeBoundsAt (N : ℕ) (ε₀ ε₁ : ℝ) : Prop :=
  ∀ j : ℕ, j ≤ 6 * N →
    |Real.tanh ((j : ℝ) / N) - phiT ((j : ℝ) / N)| < ε₀ ∧ |d ((j : ℝ) / N) - dT ((j : ℝ) / N)| < ε₁

/-- The node checks (12) of the approximation: at x_j = j/32 within 3/8192. -/
def NodeBounds : Prop := NodeBoundsAt 32 (3 / 8192) (3 / 8192)

/-- The uniform approximation within δ₀ (tanh) and δ₁ (d). -/
def ApproxWithin (δ₀ δ₁ : ℝ) : Prop := ∀ x : ℝ, |Real.tanh x - phiT x| ≤ δ₀ ∧ |d x - dT x| ≤ δ₁

/-- The uniform approximation (11). -/
def ApproxBound : Prop := ApproxWithin tol tol

/-- The exact convolution formulas (13). -/
def ConvIdentities : Prop :=
  ∀ μ v : ℝ, 0 ≤ v →
    (∫ z, phiT (μ + Real.sqrt v * z) ∂γ) = mixM μ v ∧ (∫ z, dT (μ + Real.sqrt v * z) ∂γ) = mixG μ v

/-- The value column of the ledger (16) for tolerances δ₀ (tanh) and δ₁ (d). -/
def LedgerValueAt (δ₀ δ₁ : ℝ) : Prop :=
  ∀ s : ℝ, |C s - Ct beta s| ≤ δ₀ * Real.sqrt q ∧ |Q s - Qt beta s| ≤ δ₁ ∧
    |D s - Dt beta s| ≤ δ₁ * (1 - q)

/-- The value column of the ledger (16). -/
def LedgerValue : Prop := LedgerValueAt tol tol

/-- The derivative column of the ledger (16). -/
def LedgerDeriv : Prop :=
  ∀ s : ℝ, 0 < s →
    |C' s - Ct' beta s| ≤ tol * Real.sqrt q / s ∧ |Q' s - Qt' beta s| ≤ tol / s ∧
      |D' s - Dt' beta s| ≤ tol * (1 - q) / s

/-- The endpoint replacement error (19) for tolerances δ₀ (tanh) and δ₁ (d). -/
def OuterBoundAt (δ₀ δ₁ : ℝ) : Prop :=
  ∀ s : ℝ, |F s - Fout s q (C s) (D s) (sigmaSq s)| ≤ δ₁ * |J s| + δ₀ * (|s| * Real.sqrt q)

/-- The endpoint replacement error (19). -/
def OuterBound : Prop :=
  ∀ s : ℝ, |F s - Fout s q (C s) (D s) (sigmaSq s)| ≤ tol * (|J s| + |s| * Real.sqrt q)

/-- The midpoint rule (23) with a second-derivative bound. -/
def MidpointRule : Prop :=
  ∀ (f f₁ f₂ : ℝ → ℝ) (l r M : ℝ), l ≤ r →
    (∀ x ∈ Icc l r, HasDerivAt f (f₁ x) x) → (∀ x ∈ Icc l r, HasDerivAt f₁ (f₂ x) x) →
    (∀ x ∈ Icc l r, |f₂ x| ≤ M) →
    |(∫ x in l..r, f x) - (r - l) * f ((l + r) / 2)| ≤ M * (r - l) ^ 3 / 24

/-- The Gaussian tail (§4.3): an even continuous integrand bounded by 32 loses at most 2^−40 outside [−8, 8]. -/
def GaussianTail : Prop :=
  ∀ g : ℝ → ℝ, Continuous g → (∀ x, g (-x) = g x) → (∀ x, |g x| ≤ 32) →
    |(∫ x, g x ∂γ) - 2 * ∫ x in (0 : ℝ)..8, g x * gaussianPDFReal 0 1 x| ≤ 2 ^ (-40 : ℤ)

/-- An integrand the tail lemma and the quadrature accept: continuous, even and bounded by 32. -/
def Regular (g : ℝ → ℝ) : Prop := Continuous g ∧ (∀ x, g (-x) = g x) ∧ ∀ x, |g x| ≤ 32

/-- Every integrand the certificate integrates is `Regular` on the parameter region it is evaluated on. -/
def IntegrandRegular : Prop :=
  Regular (fun u => Real.tanh u ^ 2) ∧
  (∀ p : ℝ, Regular (fun z => d (Real.sqrt p * z) ^ 2)) ∧
  (∀ b s : ℝ, 0 ≤ b → b ≤ 1 → |s| ≤ 5 →
    Regular (cInt b s) ∧ Regular (qInt b s) ∧ Regular (dInt b s) ∧
    Regular (cInt' b s) ∧ Regular (qInt' b s) ∧ Regular (dInt' b s)) ∧
  ∀ s p c dd e : ℝ, |s| ≤ 5 → |c| ≤ 1 → 0 ≤ dd → dd ≤ 1 → 0 ≤ e →
    Regular (outerInt s p c dd e)

/-- Everything the checker's soundness consumes from the analysis. -/
def AnalyticInputs : Prop :=
  MidpointRule ∧ GaussianTail ∧ IntegrandRegular ∧ LedgerValue ∧ LedgerDeriv ∧ OuterBound

/-! ### What the certificate establishes (p4b (9), (21), (22), extended to [1/4, 3]) -/

/-- The gates: the criterion's hypotheses on [1/4, 5], the slope constants on [3, 5], and the endpoint values. -/
def WindowGates : Prop :=
  (∀ s ∈ Icc (1 / 4 : ℝ) 5, 0 < C s ∧ C' s < 0 ∧ 0 < eD s ∧ 0 < Bb s ∧ 0 < Nn s) ∧
  (∀ s ∈ Icc (3 : ℝ) 5, 1 / 32 < Nn s ∧ sigmaSq s < 3 / 5 ∧ J s < 9 / 4) ∧
  9 / 10 < F 3 ∧ F 3 < 19 / 20 ∧ 27 / 25 < F 5

end TensorEngine.LearningRateTransfer.Instance.Window
