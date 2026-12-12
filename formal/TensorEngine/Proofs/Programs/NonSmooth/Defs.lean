/- Non-smooth nonlinearities in NETSOR⊤+ programs (round 3, area NonSmooth): definitions the claims are stated
   about. No proofs here.

   Piecewise pseudo-Lipschitz expressions (`PExpr d`, d real variables): variables, pseudo-Lipschitz functions of
   finitely many expressions, and unit steps 1[κ > 0] of an expression κ (a bounded jump across the zero set of κ).
   relu' = 1[· > 0] (relu'(0) = 0, as torch), products such as δ_i · relu'(h_i), relu' of a preactivation that is
   itself an expression with steps (h1_(t+1) = h1_t − η δx1_t relu'(h1_t) in training), sign, and every
   pseudo-Lipschitz function are expressions. A step is harmless where its argument has no atom at 0
   (`PExpr.NoKinkAtom`): that is the only extra hypothesis of the piecewise master theorem.

   A NETSOR⊤+ program with piecewise nonlinearities: φ_a(m; u) = eval (eφ a) (m ++ u), ψ_b likewise (`pwFun`),
   with the moments m_(<a) and the row u = (g^0_j, ..., g^(a-1)_j) concatenated (`Fin.append`), as in `GenX.JointPL`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-- The unit step 1[x > 0]: relu'(x), with relu'(0) = 0 (the torch convention). -/
def heav (x : ℝ) : ℝ := if 0 < x then 1 else 0

/-- Piecewise pseudo-Lipschitz expressions in d real variables. -/
inductive PExpr (d : ℕ) : Type
  /-- The variable j. -/
  | var (j : Fin d) : PExpr d
  /-- A function g of r expressions (pseudo-Lipschitz, required by `WF`). -/
  | comp {r : ℕ} (g : (Fin r → ℝ) → ℝ) (args : Fin r → PExpr d) : PExpr d
  /-- The unit step 1[κ > 0] of an expression. -/
  | step (κ : PExpr d) : PExpr d

namespace PExpr

variable {d : ℕ}

/-- The value of an expression at a point. -/
def eval : PExpr d → (Fin d → ℝ) → ℝ
  | var j, x => x j
  | comp g args, x => g (fun i => eval (args i) x)
  | step κ, x => heav (eval κ x)

/-- Well formed: every function node is pseudo-Lipschitz. -/
def WF : PExpr d → Prop
  | var _ => True
  | comp g args => (∃ (L : ℝ) (p : ℕ), PseudoLipschitz g L p) ∧ ∀ i, WF (args i)
  | step κ => WF κ

/-- No kink has an atom at 0: for every step node 1[κ > 0], P(κ(u(ω)) = 0) = 0 under μ, where u(ω) is the point
    at which the expression is evaluated. -/
def NoKinkAtom {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) : PExpr d → Prop
  | var _ => True
  | comp _ args => ∀ i, NoKinkAtom μ u (args i)
  | step κ => NoKinkAtom μ u κ ∧ μ {ω | eval κ (u ω) = 0} = 0

end PExpr

/-- The nonlinearity family of a program with piecewise nonlinearities: φ_a(m; u) = eval (e a) (m ++ u). -/
def pwFun (e : (a : ℕ) → PExpr (a + a)) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun a m u => (e a).eval (Fin.append m u)

/-- Every nonlinearity of the family is a well-formed expression. -/
def PWF (e : (a : ℕ) → PExpr (a + a)) : Prop := ∀ a, (e a).WF

/-- The point (limit moments, limit G-vars) at which the nonlinearity of instruction a is evaluated in the limit:
    (m*_0, ..., m*_(a-1); Z^0, ..., Z^(a-1)) with Z = `zG a θ*_a ξ` the stage-a limit row map and m*_b the stored
    limit moments (slot 4 of θ*_a). -/
def limPt {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → PExpr (a + a)) (K a : ℕ)
    (ξ : Fin a → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K a) 4 b b)
    (zG mat tr σ (pwFun eφ) a (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K a) ξ)

/-- **No-atom hypothesis of the piecewise master theorem (horizon K).** For every instruction a < K, every step
    1[κ > 0] of its nonlinearity φ_a has P(κ(m*, Z) = 0) = 0 in the limit (Z the limit G-vars of the first a
    instructions, ξ ~ N(0, I_a)); likewise for every moment ψ_b, b ≤ K. -/
def KinksOK {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → PExpr (a + a))
    (K : ℕ) : Prop :=
  (∀ a < K, (eφ a).NoKinkAtom (stdPi a) (limPt mat tr σ eφ eψ K a)) ∧
    ∀ b ≤ K, (eψ b).NoKinkAtom (stdPi b) (limPt mat tr σ eφ eψ K b)

/-- The diagonal row (ℓ_0 ξ_0, ..., ℓ_(k-1) ξ_(k-1)): independent centred Gaussians with standard deviations ℓ_c
    when ξ ~ N(0, I_k). -/
def diagRow (ℓ : ℕ → ℝ) {k : ℕ} (ξ : Fin k → ℝ) : Fin k → ℝ := fun c => ℓ c * ξ c

/-- No moments: ψ ≡ 0. -/
abbrev psi0 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0

end TensorEngine.Programs.GenX.NonSmooth
