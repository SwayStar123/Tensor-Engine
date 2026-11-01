import Mathlib
import TensorEngine.Ops

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal

/-- The size-independent data of a CDC program, executing the engine's dense primitives. -/
structure Spec (C : Type) where
  M : ℕ
  source : Fin M → C
  target : Fin M → C
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  momentClass : ℕ → C

variable {C : Type} (S : Spec C)

def Spec.inputClass (k : ℕ) : C := if S.tr k then S.target (S.mat k) else S.source (S.mat k)
def Spec.outputClass (k : ℕ) : C := if S.tr k then S.source (S.mat k) else S.target (S.mat k)

abbrev WIdx (n : C → ℕ) := Σ w : Fin S.M, Fin (n (S.target w)) × Fin (n (S.source w))

def law (n : C → ℕ) : Measure (WIdx S n → ℝ) := Measure.pi fun _ => gaussianReal 0 1

def matrix {n : C → ℕ} (W : WIdx S n → ℝ) (w : Fin S.M) :
    Fin (n (S.target w)) → Fin (n (S.source w)) → ℝ := fun i j => W ⟨w, i, j⟩

def factor (n : C → ℕ) (w : Fin S.M) : ℝ := 1 / Real.sqrt (n (S.source w))

variable [DecidableEq C]

/-- Histories use natural coordinates, with each executed vector padded by zero. -/
def history {k : ℕ} (c : C) (G : Fin k → ℕ → ℝ) (i : ℕ) : Fin k → ℝ :=
  fun t => if S.outputClass t = c then G t i else 0

def moments (n : C → ℕ) {a : ℕ} (G : Fin a → ℕ → ℝ) (b : ℕ) : ℝ :=
  if h : b ≤ a then
    (∑ i : Fin (n (S.momentClass b)),
      S.ψ b (fun t : Fin b => moments n G t)
        (history S (S.momentClass b) (fun t => G (Fin.castLE h t)) i)) /
      n (S.momentClass b)
  else 0
termination_by b
decreasing_by exact t.isLt

def input (n : C → ℕ) {k : ℕ} (G : Fin k → ℕ → ℝ) (i : ℕ) : ℝ :=
  S.σ k * S.φ k (fun b => moments S n G b) (history S (S.inputClass k) G i)

def extend {d : ℕ} (x : Fin d → ℝ) (i : ℕ) : ℝ := if h : i < d then x ⟨i, h⟩ else 0

/-- Both orientations retain the fan-in of the original matrix in the fused factor. -/
def next (n : C → ℕ) (W : WIdx S n → ℝ) {k : ℕ} (G : Fin k → ℕ → ℝ) : ℕ → ℝ :=
  if S.tr k then
    extend (Ops.linearT (factor S n (S.mat k)) (matrix S W (S.mat k))
      (fun i => input S n G i))
  else
    extend (Ops.linear (factor S n (S.mat k)) (matrix S W (S.mat k))
      (fun i => input S n G i))

def execute (n : C → ℕ) (W : WIdx S n → ℝ) : (k : ℕ) → Fin k → ℕ → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (execute n W k) (next S n W (execute n W k))

omit [DecidableEq C] in
/-- On a commensurate profile this is literally the dense block weight index shape. -/
theorem commensurate_index (size : C → ℕ) (m : ℕ) :
    WIdx S (fun c => m * size c) =
      (Σ w : Fin S.M, Fin (m * size (S.target w)) × Fin (m * size (S.source w))) := rfl

/-- Appending an instruction executes the dense primitive on the previous prefix. -/
theorem execute_last (n : C → ℕ) (W : WIdx S n → ℝ) (k : ℕ) :
    execute S n W (k + 1) (Fin.last k) = next S n W (execute S n W k) :=
  Fin.snoc_last _ _

#print axioms commensurate_index
#print axioms execute_last

end TensorEngine.VardimReal

