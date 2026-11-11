/- Definitions the path-composition claims state: second differences, cliques, and the null family's atoms. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Matrix.Basic
import Mathlib.Basic.Real.Basic

namespace TensorEngine.PathComposition

/-- The row's change is additive in two reaches a, b (from base points a₀, b₀) iff this vanishes. -/
def secondDiff {A B W : Type*} [AddCommGroup W] (F : A → B → W) (a₀ : A) (b₀ : B) (a : A) (b : B) : W :=
  F a b - F a b₀ - F a₀ b + F a₀ b₀

/-- A set of crossovers every two distinct members of which compose. -/
def IsClique {K : ℕ} (C : Fin K → Fin K → Bool) (s : Finset (Fin K)) : Prop :=
  ∀ k ∈ s, ∀ l ∈ s, k ≠ l → C k l = true

instance {K : ℕ} (C : Fin K → Fin K → Bool) (s : Finset (Fin K)) : Decidable (IsClique C s) := by
  unfold IsClique
  infer_instance

/-- The exponent vector of the monomial of A ⊎ B: how often each crossover factor is read. -/
def atomExp {K : ℕ} (A B : Finset (Fin K)) : Fin K → ℕ :=
  fun k => (if k ∈ A then 1 else 0) + (if k ∈ B then 1 else 0)

/-- The null family's atoms: the exponent vectors of A ⊎ B for cliques A, B of `composes`. -/
def atomFamily {K : ℕ} (C : Fin K → Fin K → Bool) : Finset (Fin K → ℕ) :=
  let cliques := (Finset.univ : Finset (Finset (Fin K))).filter (IsClique C)
  (cliques ×ˢ cliques).image fun p => atomExp p.1 p.2

/-- A row's RMS²: paths i read the factor sets A i, with Gram matrix G. -/
def pathRms2 {n K : ℕ} (A : Fin n → Finset (Fin K)) (G : Matrix (Fin n) (Fin n) ℝ) (z : Fin K → ℝ) : ℝ :=
  ∑ i, ∑ j, G i j * ((∏ k ∈ A i, z k) * ∏ k ∈ A j, z k)

/-- The state after T steps of the maps f t from x. -/
def run {X : Type*} (f : ℕ → X → X) (T : ℕ) (x : X) : X := (List.range T).foldl (fun s t => f t s) x

/-- One step of two scalars whose rates a, b scale the gradient x + y + 1 of the shared loss (x + y + 1)² / 2. -/
def coupledStep (a b : ℝ) (s : ℝ × ℝ) : ℝ × ℝ :=
  (s.1 - a * (s.1 + s.2 + 1), s.2 - b * (s.1 + s.2 + 1))

/-- The row x + y after T steps from 0. -/
def coupledRow (T : ℕ) (a b : ℝ) : ℝ :=
  ((coupledStep a b)^[T] (0, 0)).1 + ((coupledStep a b)^[T] (0, 0)).2

end TensorEngine.PathComposition
