import TensorEngine.Proofs.LearningRateTransfer.Instance.OrderOne

/-! The closed two-step law of the executed μP tanh MLP at target 1 (P5e §2, (15)–(29)), over the scalar Gaussian
coordinates of `OneStep`: the column ((U, Y), N) with B = √β Y, and the row (((x, E), V), Z) with H = √q x. The first
displacement is s = η and the second α = s(1 − F(s)). The transpose-correction coefficients κ₀, κ₁ are in covariance
form (τ = E[H p₁], ε = E[E p₁]), and ℓ₀, ℓ₁ in the computational form (28). `IdentifyTwo` proves that this is the repo's
limit `limitingOutput … 2 2`; in its convention δh2_t = (f_t − 1) v_t act′(h2_t), i.e. δh2₀ = −p₀ and
δh2₁ = −(1 − F) p₁. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The column law with the second backward coordinate N: ((U, Y), N). -/
abbrev columnLaw3 : Measure ((ℝ × ℝ) × ℝ) := columnLaw.prod γ

/-- The row law with the final forward coordinate Z: (((x, E), V), Z). -/
abbrev rowLaw4 : Measure (((ℝ × ℝ) × ℝ) × ℝ) := rowLaw.prod γ

/-! ### First row (P5e (18)–(21)) -/

/-- The readout after the first step, a₁ = V + s tanh(H). -/
def a1 (s : ℝ) (w : (ℝ × ℝ) × ℝ) : ℝ := w.2 + s * Real.tanh (H w.1.1)

/-- The second backward direction p₁ = a₁ d(H₁). -/
def p1 (s : ℝ) (w : (ℝ × ℝ) × ℝ) : ℝ := a1 s w * d (Hplus s w)

/-- ϱ = E[p₀ p₁], p₀ = V d(H). -/
def rho (s : ℝ) : ℝ := ∫ w, w.2 * d (H w.1.1) * p1 s w ∂rowLaw

/-- S₁₁ = E[p₁²]. -/
def S11 (s : ℝ) : ℝ := ∫ w, p1 s w ^ 2 ∂rowLaw

/-- ω = S₁₁ − ϱ²/β (19); the law is the limit only where ω > 0 (the pivot of instruction 15). -/
def omega (s : ℝ) : ℝ := S11 s - rho s ^ 2 / beta

/-- τ = E[H p₁]. -/
def tau (s : ℝ) : ℝ := ∫ w, H w.1.1 * p1 s w ∂rowLaw

/-- ε = E[E p₁] = √v₀ κ₁. -/
def epsE (s : ℝ) : ℝ := ∫ w, w.1.2 * p1 s w ∂rowLaw

/-- κ₁ = ε/√v₀. -/
def kappa1 (s : ℝ) : ℝ := epsE s / Real.sqrt (sigmaSq s)

/-- κ₀ from τ = q κ₀ + C κ₁ (21). -/
def kappa0 (s : ℝ) : ℝ := (tau s - C s * kappa1 s) / q

/-- The second signed displacement α = s(1 − F(s)) (29). -/
def disp2 (s : ℝ) : ℝ := s * (1 - F s)

/-! ### Second column (P5e (22)–(25), (28)) -/

/-- b₁ = (ϱ/β) B + √ω N + (κ₀ + sϱ) h₀ + κ₁ h₁ (22). -/
def b1 (s : ℝ) (w : (ℝ × ℝ) × ℝ) : ℝ :=
  rho s / beta * (Real.sqrt beta * w.1.2) + Real.sqrt (omega s) * w.2 +
    (kappa0 s + s * rho s) * Real.tanh w.1.1 + kappa1 s * X s w.1

/-- u₂ = u₁ + α d(u₁) b₁. -/
def u2 (s : ℝ) (w : (ℝ × ℝ) × ℝ) : ℝ := u s w.1 + disp2 s * d (u s w.1) * b1 s w

/-- k₀ = E[h₀ h₂]. -/
def k0 (s : ℝ) : ℝ := ∫ w, Real.tanh w.1.1 * Real.tanh (u2 s w) ∂columnLaw3

/-- k_h = E[h₁ h₂]. -/
def kh (s : ℝ) : ℝ := ∫ w, X s w.1 * Real.tanh (u2 s w) ∂columnLaw3

/-- Q₂ = E[h₂²]. -/
def Q2 (s : ℝ) : ℝ := ∫ w, Real.tanh (u2 s w) ^ 2 ∂columnLaw3

/-- m_B = E[B h₂]. -/
def mB (s : ℝ) : ℝ := ∫ w, Real.sqrt beta * w.1.2 * Real.tanh (u2 s w) ∂columnLaw3

/-- m_N = E[N h₂]. -/
def mN (s : ℝ) : ℝ := ∫ w, w.2 * Real.tanh (u2 s w) ∂columnLaw3

/-- k_⊥ = k_h − (C/q) k₀ (23). -/
def kperp (s : ℝ) : ℝ := kh s - C s / q * k0 s

/-- v₂ = Q₂ − k₀²/q − k_⊥²/v₀ (23). -/
def v2 (s : ℝ) : ℝ := Q2 s - k0 s ^ 2 / q - kperp s ^ 2 / sigmaSq s

/-- ℓ₀ = m_B/β + s k₀ − ϱ m_N/(β√ω) (28). -/
def ell0 (s : ℝ) : ℝ := mB s / beta + s * k0 s - rho s * mN s / (beta * Real.sqrt (omega s))

/-- ℓ₁ = m_N/√ω + α k_h (28). -/
def ell1 (s : ℝ) : ℝ := mN s / Real.sqrt (omega s) + disp2 s * kh s

/-! ### Final row (P5e (23)–(29)) -/

/-- H₂ = G₂ + ℓ₀ p₀ + ℓ₁ p₁ with G₂ = (k₀/q) H + (k_⊥/√v₀) E + √v₂ Z (27). -/
def H2 (s : ℝ) (w : ((ℝ × ℝ) × ℝ) × ℝ) : ℝ :=
  k0 s / q * H w.1.1.1 + kperp s / Real.sqrt (sigmaSq s) * w.1.1.2 + Real.sqrt (v2 s) * w.2 +
    ell0 s * (w.1.2 * d (H w.1.1.1)) + ell1 s * p1 s w.1

/-- The two-step limit output f₂(s) = E[(a₁ + α z₁) tanh(H₂)] (29). -/
def f2 (s : ℝ) : ℝ := ∫ w, (a1 s w.1 + disp2 s * Real.tanh (Hplus s w.1)) * Real.tanh (H2 s w) ∂rowLaw4

end TensorEngine.LearningRateTransfer.Instance
