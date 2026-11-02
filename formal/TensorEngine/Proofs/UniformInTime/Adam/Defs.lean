/- The executed μP tanh network under Adam, in the normalized coordinates of `UniformInTime.Tanh` (p8 §3).

   `IsTraj η β₁ β₂ ε y θ`: θ t are the coordinates (u, A = W/√n, a) after t steps of Adam with
   bias-corrected moments, ε outside the square root, and the squared-loss residual r_s = f_s − y; every update is
   the normalized Adam ratio `upd` of its entry's gradient history (c for u, p xᵀ for A with the extra 1/n, z for a).
   Constants as in p8, with both progress fractions 1/8 (p8 spends 1/2 on the secant error and the full readout
   budget (P+1)d_* ≤ ν, so m* = ⌈4D_*/ε⌉; here m* = ⌈9D_*/(7ε)⌉), and α = 2⁻³³, small-path budget
   2⁻¹⁶ recomputed. p8: the gpt-6-pro answer `pro_answers/p8.txt` on branch `pro-answers` (unverified source,
   formalised here); equation and lemma numbers refer to it. -/
import TensorEngine.Proofs.UniformInTime.Tanh

open Finset
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh

variable {n : ℕ}

/-- The bias-corrected averaging weight π_{t,s}(β) = β^(t−s) / Σ_{j ≤ t} β^j. -/
def piW (β : ℝ) (t s : ℕ) : ℝ := β ^ (t - s) / ∑ j ∈ range (t + 1), β ^ j

/-- Adam's normalized update at step t of the scalar gradient history g_0, …, g_t. -/
def upd (β₁ β₂ ε : ℝ) (t : ℕ) (g : ℕ → ℝ) : ℝ :=
  (∑ s ∈ range (t + 1), piW β₁ t s * g s) / (ε + Real.sqrt (∑ s ∈ range (t + 1), piW β₂ t s * g s ^ 2))

/-- The squared-loss residual r_s = f_s − y. -/
def res (y : ℝ) (θ : ℕ → State n) (s : ℕ) : ℝ := out (θ s) - y

/-- θ is the coordinate trajectory of the executed Adam run (p8 (3.6)–(3.7)). -/
structure IsTraj (η β₁ β₂ ε y : ℝ) (θ : ℕ → State n) : Prop where
  a_step : ∀ t i, a (θ (t + 1)) i = a (θ t) i - η * upd β₁ β₂ ε t (fun s => res y θ s * z (θ s) i)
  u_step : ∀ t i, u (θ (t + 1)) i = u (θ t) i - η * upd β₁ β₂ ε t (fun s => res y θ s * c (θ s) i)
  A_step : ∀ t i j, A (θ (t + 1)) i j =
    A (θ t) i j - η / n * upd β₁ β₂ ε t (fun s => res y θ s * (p (θ s) i * x (θ s) j))

/-- The corrected momentum of a residual sequence, H_t = Σ_{s ≤ t} π_{t,s}(β₁) R_s (p8 (4.2)). -/
def Hm (β₁ : ℝ) (R : ℕ → ℝ) (t : ℕ) : ℝ := ∑ s ∈ range (t + 1), piW β₁ t s * R s

/-- The accumulated step S_t = Σ_{j < t} η H_j (p8 (4.2)). -/
def Ssum (η β₁ : ℝ) (R : ℕ → ℝ) (t : ℕ) : ℝ := ∑ j ∈ range t, η * Hm β₁ R j

/-- p8's B for envelopes M, P. -/
def Bf (M P : ℝ) : ℝ := (P + 2) * (M + 1)

/-- p8's C for envelopes M, L, P. -/
def Cf (M L P : ℝ) : ℝ := 2 * (P + 1) + M + 2 * M ^ 2 + P * M * (M + P) + 4 * P ^ 2 * M * L * (P + 1)

/-! ### The constants (p8 (1.1)–(1.4) with θ = 1/8), for ε > 0, 0 ≤ β₁ < 1, Y ≥ 1 -/

section Constants

variable (ε β₁ Y : ℝ)

def b1 : ℝ := 1 - β₁
def Rc : ℝ := Y + 1
def Ds : ℝ := ε + Rc Y
def alpha : ℝ := (2 ^ 33 : ℝ)⁻¹ * ε / Ds ε Y
def mstar : ℕ := ⌈9 * Ds ε Y / (7 * ε)⌉₊
def Mc : ℝ := 4 * (Y / alpha ε Y) ^ mstar ε Y
def nu : ℝ := alpha ε Y / Mc ε Y
def Sbar : ℝ := ε + 4 * Ds ε Y * Y / nu ε Y ^ 2
def Lc : ℝ := 4 + 2 * Sbar ε Y / ε
def Pc : ℝ := 16 + 2 * Mc ε Y * Sbar ε Y / ε
def Bc : ℝ := Bf (Mc ε Y) (Pc ε Y)
def Cc : ℝ := Cf (Mc ε Y) (Lc ε Y) (Pc ε Y)
def Deltas : ℝ := min 1 (min ((ε * nu ε Y ^ 2 / (8 * Ds ε Y * Cc ε Y)) ^ 2) (nu ε Y / (8 * (Pc ε Y + 1))))

/-- η₀(ε, β₁, Y): p8 (1.3)'s form with the tightened Δ_*. -/
def eta0 : ℝ :=
  min (ε * (2 ^ 25 : ℝ)⁻¹ / Rc Y)
    (min (ε * b1 β₁ / (8 * Bc ε Y ^ 2)) (ε * b1 β₁ * Deltas ε Y / (4 * Rc Y * Bc ε Y)))

/-- The contraction factor λ = 1 − 7 η ν² / (8 D_*) (p8 (1.4) with θ = 1/8). -/
def lam (η : ℝ) : ℝ := 1 - 7 * η * nu ε Y ^ 2 / (8 * Ds ε Y)

end Constants

/-- The initialization event E_n of p8 (1.5); its output bound uses this α. -/
structure InitEvent (ε Y : ℝ) (θ₀ : State n) : Prop where
  operator : ‖A θ₀‖ ≤ 8
  readout : norm₂ (a θ₀) ≤ 5 / 4
  fourth : norm₄ (a θ₀) ≤ 2
  feature : (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z θ₀) ^ 2
  output : |out θ₀| ≤ alpha ε Y / 4

end TensorEngine.UniformInTime.Adam
