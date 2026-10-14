/- General NETSOR⊤ with an abstract input map: the definitions of the exact resampling (copy of
   `General/Defs.lean`, part I, with the row-wise input replaced by an input map X). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.General.X.Base

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ}

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap) {n : ℕ}

/-- Column s of an array (0 beyond its width). -/
def colOf {k : ℕ} (A : Fin n → Fin k → ℝ) (s : ℕ) : Fin n → ℝ := fun i => if h : s < k then A i ⟨s, h⟩ else 0

/-- Π_c^(m) v = v − Σ_{t<m, cls t = c} q_t ⟨q_t, v⟩: project out the directions of class c among the first m
    instructions (directions computed from G). -/
def projOut {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (m : ℕ) (v : Fin n → ℝ) : Fin n → ℝ :=
  v - ∑ t : Fin m, if cls mat tr t = c then dot (qd (cls mat tr) X G t) v • qd (cls mat tr) X G t else 0

/-- The revealed column of use s (W q_s or Wᵀ q_s) in terms of the answers:
    a_s + Σ_{t<s, opposite class} ⟨a_t, q_s⟩ q_t. -/
def gam {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) (s : ℕ) : Fin n → ℝ :=
  a s + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
    dot (a t) (qd (cls mat tr) X G s) • qd (cls mat tr) X G t else 0

/-- The new G-var of instruction k from the answers: Σ_{s ≤ k} L_ks gam_s. -/
def newCoord {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) : Fin n → ℝ :=
  ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram X G) k s • gam mat tr X G a s

/-- The G-vars as a function of the answers. -/
def Fprog : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun A i => Fin.snoc (α := fun _ => ℝ) (Fprog k (fun i' => Fin.init (A i')) i)
      (newCoord mat tr X (Fprog k (fun i' => Fin.init (A i'))) (colOf A) i)

/-- The answer of instruction k of the executed program: Π_opp (W q_k) or Π_opp (Wᵀ q_k). -/
def ansStep {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) : Fin n → ℝ :=
  projOut mat tr X G (oppClass mat tr k) k
    (if tr k then fun j => ∑ i, W (mat k, i, j) * qd (cls mat tr) X G k i
      else fun i => ∑ j, W (mat k, i, j) * qd (cls mat tr) X G k j)

/-- The answers of the executed program. -/
def ansR : (k : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun W i => Fin.snoc (α := fun _ => ℝ) (ansR k W i)
      (ansStep mat tr X (Fprog mat tr X k (ansR k W)) W i)

/-- The resampled answer of instruction k: Π_opp e (0 if the input's residual is 0). -/
def ansStepS {k : ℕ} (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) : Fin n → ℝ :=
  if gsNrm (cls mat tr) (xin X G) k = 0 then 0 else projOut mat tr X G (oppClass mat tr k) k e

/-- The resampled answers, driven by an iid N(0, 1) array E (column k for instruction k). -/
def ansS : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun E i => Fin.snoc (α := fun _ => ℝ) (ansS k (fun i' => Fin.init (E i')) i)
      (ansStepS mat tr X (Fprog mat tr X k (ansS k (fun i' => Fin.init (E i')))) (fun i' => E i' (Fin.last k)) i)

/-- The resampled program of a general NETSOR⊤ program. -/
def resGen (k : ℕ) (E : Fin n → Fin k → ℝ) : Fin n → Fin k → ℝ := Fprog mat tr X k (ansS mat tr X k E)

/-- The part of each matrix not yet revealed: Π_Y W Π_X (Π_X, Π_Y projecting out the directions of the earlier
    forward, transposed uses of the matrix). -/
def Umat {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ := fun c =>
  ∑ l, ∑ m, piPerp (cls mat tr) X G (bClass c.1) c.2.1 l * W (c.1, l, m) * piPerp (cls mat tr) X G (fClass c.1) m c.2.2

end TensorEngine.Programs.GenX
