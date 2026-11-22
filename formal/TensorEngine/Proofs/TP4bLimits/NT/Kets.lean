import TensorEngine.Proofs.TP4bLimits.Dichotomy.Execution
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.NT

abbrev Site (T B : ℕ) := Fin (T+1) × Fin B
abbrev SiteValues (T B : ℕ) := Site T B → ℝ

variable {H d B T : ℕ}

/-- Uncentered second moments, including cross-input and cross-time entries [TP4b:755–780,2369–2387]. -/
def second {ι : Type*} [Fintype ι] (m : Measure (ι → ℝ)) : Matrix ι ι ℝ :=
  fun a b => ∫ z, z a * z b ∂m

def normal {ι : Type*} [Fintype ι] [DecidableEq ι] (K : Matrix ι ι ℝ) : Measure (ι → ℝ) :=
  (multivariateGaussian 0 K).map WithLp.ofLp

def pushActivation (φ : ℝ → ℝ) (m : Measure (SiteValues T B)) : Measure (SiteValues T B) :=
  m.map (fun x a => φ (x a))

def decayCov (ρ : ℝ) (K : Matrix (Site T B) (Site T B) ℝ) : Matrix (Site T B) (Site T B) ℝ :=
  fun a b => ρ ^ (a.1.val + b.1.val) * K a b

def preLaw (T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) :
    ℕ → Measure (SiteValues T B)
  | 0 => normal (decayCov ρ fun a b => ∑ j, ξ a.2 j * ξ b.2 j)
  | k+1 => normal (decayCov ρ (second (pushActivation φ (preLaw T φ ξ ρ k))))

/-- Reverse covariance recursion with independent forward and upstream kets [TP4b:765–780]. -/
def backLaw (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) :
    ℕ → Measure (SiteValues T B)
  | 0 =>
    let v := normal (decayCov (T := T) (B := B) ρ (fun _ _ => 1))
    ((preLaw T φ ξ ρ H).prod v).map (fun z a => deriv φ (z.1 a) * z.2 a)
  | k+1 =>
    let v := normal (decayCov ρ (second (backLaw H T φ ξ ρ k)))
    ((preLaw T φ ξ ρ (H-(k+1))).prod v).map (fun z a => deriv φ (z.1 a) * z.2 a)

/-- Tangent entries per layer, with counting measure on the fixed input coordinates [eqn:KQ]. -/
def tangent (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (l : Layer H) : Measure (SiteValues T B) :=
  if l.val = 0 then
    ∑ j : Fin d, (backLaw H T φ ξ ρ H).map (fun g a => g a * ξ a.2 j)
  else if l = Fin.last (H+1) then pushActivation φ (preLaw T φ ξ ρ H)
  else
    let m := backLaw H T φ ξ ρ (H-l.val)
    let v := pushActivation φ (preLaw T φ ξ ρ (l.val-1))
    (m.prod v).map (fun z a => z.1 a * z.2 a)

def baseCov (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) :=
  decayCov ρ (second (pushActivation φ (preLaw T φ ξ ρ H)))

/-- T = 0 broadcasts a frozen field to every source time; decay paths use only indices s ≤ T. -/
def timeIndex (T s : ℕ) : Fin (T+1) := ⟨min s T, Nat.lt_succ_of_le (min_le_right _ _)⟩

def response (Q : Optimizer H) (l : Layer H) (s : ℕ) (χ : Fin (s+1) → Rows B)
    (v : SiteValues T B) : ℝ :=
  Q l s fun u => ∑ a, χ u a * v (timeIndex T u.val, a)

/-- The nonlinear operator acts on the whole error history [eqn:KQ, TP4b:867–891]. -/
def operator (m : Layer H → Measure (SiteValues T B)) (Q : Optimizer H)
    (s : ℕ) (χ : Fin (s+1) → Rows B) (target : Site T B) (l : Layer H) : ℝ :=
  ∫ v, v target * response Q l s χ v ∂m l

/-- Ordinary NT recursion evaluated from a supplied initial logit vector [thm:memorylessNTK]. -/
def trajectory (m : Layer H → Measure (SiteValues 0 B)) (R : Routine H B) (f₀ : Rows B) :
    (t : ℕ) → Fin (t+1) → Rows B
  | 0 => fun _ => f₀
  | t+1 =>
    let past := trajectory m R f₀ t
    let χ := fun u : Fin (t+1) => R.error u.val (past u)
    Fin.snoc past (fun a => past (Fin.last t) a -
      R.η * ∑ l, operator m R.Q t χ (0,a) l)

end TensorEngine.TP4bLimits.NT
