import TensorEngine.Proofs.RankFree.TransferDefs

open Finset

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- A kernel reads a coordinate if changing that coordinate can change its value. -/
def reads {a b : ℕ} (f : Kernel a b) (j : ℕ) (scalar : Bool) : Prop :=
  if scalar then ∃ (i : Fin b), i.val = j ∧ ∃ u θ v, f (u, θ) ≠ f (u, Function.update θ i v)
  else ∃ (i : Fin a), i.val = j ∧ ∃ u θ v, f (u, θ) ≠ f (Function.update u i v, θ)

/-- Direct data dependency from a row or scalar coordinate to a later instruction. -/
def Program.edge (src dst : ℕ ⊕ ℕ) : Prop :=
  let j := src.elim id id
  let b := src.isRight
  match dst with
  | .inl k => reads (P.φ k) j b
  | .inr l => match P.scalar l with
    | .inl f => reads f j b
    | .inr f => reads (fun w : Row 0 × Row l => f w.2) j b

/-- Earlier use of the same matrix in the opposite orientation. -/
def Program.opp (t k : ℕ) : Prop := t < k ∧ cls P.mat P.tr t = oppClass P.mat P.tr k

/-- Every higher moment of the normalized empirical direction has a fixed fast ceiling. -/
def Program.dirFlat (t : ℕ) : Prop :=
  ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r)
    (gsDir (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t)

/-- Near the scalar limit, polynomial growth depends only on the selected coordinates. -/
def Program.pureGrowth (S : Set ℕ) (t : ℕ) : Prop :=
  ∃ ρ > 0, ∃ A ≥ 0, ∃ p : ℕ, ∀ u (θ : Row (count L P.stage t)), ‖θ - (fun l : Fin (count L P.stage t) => P.star t l)‖ ≤ ρ →
    |P.φ t (u, θ)| ≤ A * (1 + ‖mask S u‖) ^ p

/-- Local all-row linear identity on the retained same-class inputs. -/
def Program.exactInput (t : ℕ) : Prop :=
  ∃ ρ > 0, ∃ c : ℕ → Row (count L P.stage t) → ℝ,
    (∀ a, Measurable (c a)) ∧ ∀ u (θ : Row (count L P.stage t)), ‖θ - (fun l : Fin (count L P.stage t) => P.star t l)‖ ≤ ρ →
      P.φ t (u, θ) = ∑ a ∈ Measurable.retained P.mat P.tr 1 (P.frozen K) (P.law t) (cls P.mat P.tr t),
        c a θ * P.φ a (read u a, read θ (count L P.stage a))

/-- Fast disappearance of a zero-limit empirical Cholesky pivot. -/
def Program.pivotStable (t : ℕ) : Prop :=
  Rate.FastRate fun n => matsLaw M n {W |
    gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows t n W)) t ≠ 0}

/-- Condition (iv), including collective earlier flatness and transitive dependency exclusions. -/
structure Program.SinglePivot (S : Set ℕ) (t k : ℕ) : Prop where
  opposite : P.opp t k
  earlierFlat : ∀ j < t, P.opp j k → P.dirFlat j
  noReuse : ∀ j, t < j → j < k → P.mat j ≠ P.mat k
  selected : t ∈ S
  pure : P.pureGrowth S t
  noGatePath : ∀ j, t < j → j < k → ¬ Relation.TransGen P.edge (.inl t) (.inl j)
  noScalarPath : ∀ j l, t < j → j ≤ k → P.edge (.inr l) (.inl j) →
    ¬ Relation.TransGen P.edge (.inl t) (.inr l)
  coordinatePL : ∀ ht : t < k, ∃ ρ > 0, ∃ A ≥ 0, ∃ p : ℕ, ∀ u v (θ : Row (count L P.stage k)),
    ‖θ - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ →
    |P.φ k (u, θ) - P.φ k (Function.update u ⟨t, ht⟩ v, θ)| ≤
      A * |u ⟨t, ht⟩ - v| * (1 + ‖mask S u‖ ^ p + |u ⟨t, ht⟩| ^ p + |v| ^ p)

/-- Admission alternatives for opposite-class uses; the all-row growth bound covers substitution at the selected pivot. -/
def Program.admits (S : Set ℕ) (k : ℕ) : Prop :=
  (∀ t, ¬ P.opp t k) ∨
  (∀ t, P.opp t k → P.pureGrowth S t ∧ (P.pivot t = 0 → P.pivotStable t)) ∨
  (∀ t, P.opp t k → P.dirFlat t) ∨
  ∃ t, P.SinglePivot S t k

/-- All-row identities at opposite-class zero pivots. -/
def Program.exactOpposite (S : Set ℕ) : Prop :=
  ∀ k < K, k ∈ S → ∀ t, P.opp t k → P.pureGrowth S t ∧ (0 < P.pivot t ∨ P.exactInput t)

end TensorEngine.Programs.RankFree
