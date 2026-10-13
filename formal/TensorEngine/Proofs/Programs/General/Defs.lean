/- General NETSOR⊤ programs (any number of forward and transposed uses of each matrix, in any order):
   definitions of the exact resampling. Imported by `Generated/Programs.lean`.

   The uses of one matrix W split into two classes: forward uses (W x) and transposed uses (Wᵀ y). Within each
   class the inputs are Gram-Schmidt orthonormalised (`qd` with the class map `cls`): q_s (Euclidean unit, or
   0). A use s REVEALS its "answer" a_s = Π_opp (W q_s) (forward) or Π_opp (Wᵀ q_s) (transposed), where Π_opp
   projects out the directions of the earlier uses of the opposite class. Everything else is a deterministic
   function of the answers (`Fprog`): the revealed column W q_s is `gam` = a_s + Σ_t q_t ⟨a_t, q_s⟩ (t earlier
   uses of the opposite class, Yang's Ż-type term), and g^k = Σ_s L_ks · gam_s (L the Cholesky coefficients of
   the inputs within the class). The answers of the executed program have the law of
   Π_opp e^k (e an iid N(0, 1) array), which is the resampled program `resGen`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Transpose.Defs
import TensorEngine.Proofs.Programs.Resample

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ}

/-- The class of instruction s: its matrix and its orientation (2 w for forward, 2 w + 1 for transposed). -/
def cls (mat : ℕ → Fin M) (tr : ℕ → Bool) (s : ℕ) : Fin (2 * M) :=
  ⟨2 * (mat s : ℕ) + (if tr s then 1 else 0), by have := (mat s).isLt; split <;> omega⟩

/-- The class of the forward uses of matrix w. -/
def fClass (w : Fin M) : Fin (2 * M) := ⟨2 * (w : ℕ), by have := w.isLt; omega⟩

/-- The class of the transposed uses of matrix w. -/
def bClass (w : Fin M) : Fin (2 * M) := ⟨2 * (w : ℕ) + 1, by have := w.isLt; omega⟩

/-- The class opposite to instruction s's (same matrix, other orientation). -/
def oppClass (mat : ℕ → Fin M) (tr : ℕ → Bool) (s : ℕ) : Fin (2 * M) :=
  if tr s then fClass (mat s) else bClass (mat s)

/-- The Euclidean dot product. -/
def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ := ∑ i, u i * v i

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-- Column s of an array (0 beyond its width). -/
def colOf {k : ℕ} (A : Fin n → Fin k → ℝ) (s : ℕ) : Fin n → ℝ := fun i => if h : s < k then A i ⟨s, h⟩ else 0

/-- Π_c^(m) v = v − Σ_{t<m, cls t = c} q_t ⟨q_t, v⟩: project out the directions of class c among the first m
    instructions (directions computed from G). -/
def projOut {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (m : ℕ) (v : Fin n → ℝ) : Fin n → ℝ :=
  v - ∑ t : Fin m, if cls mat tr t = c then dot (qd (cls mat tr) σ φ G t) v • qd (cls mat tr) σ φ G t else 0

/-- The revealed column of use s (W q_s or Wᵀ q_s) in terms of the answers:
    a_s + Σ_{t<s, opposite class} ⟨a_t, q_s⟩ q_t. -/
def gam {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) (s : ℕ) : Fin n → ℝ :=
  a s + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
    dot (a t) (qd (cls mat tr) σ φ G s) • qd (cls mat tr) σ φ G t else 0

/-- The new G-var of instruction k from the answers: Σ_{s ≤ k} L_ks gam_s. -/
def newCoord {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) : Fin n → ℝ :=
  ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s • gam mat tr σ φ G a s

/-- The G-vars as a function of the answers. -/
def Fprog : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun A i => Fin.snoc (α := fun _ => ℝ) (Fprog k (fun i' => Fin.init (A i')) i)
      (newCoord mat tr σ φ (Fprog k (fun i' => Fin.init (A i'))) (colOf A) i)

/-- The answer of instruction k of the executed program: Π_opp (W q_k) or Π_opp (Wᵀ q_k). -/
def ansStep {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) : Fin n → ℝ :=
  projOut mat tr σ φ G (oppClass mat tr k) k
    (if tr k then fun j => ∑ i, W (mat k, i, j) * qd (cls mat tr) σ φ G k i
      else fun i => ∑ j, W (mat k, i, j) * qd (cls mat tr) σ φ G k j)

/-- The answers of the executed program. -/
def ansR : (k : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun W i => Fin.snoc (α := fun _ => ℝ) (ansR k W i)
      (ansStep mat tr σ φ (Fprog mat tr σ φ k (ansR k W)) W i)

/-- The resampled answer of instruction k: Π_opp e (0 if the input's residual is 0). -/
def ansStepS {k : ℕ} (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) : Fin n → ℝ :=
  if gsNrm (cls mat tr) (xin σ φ G) k = 0 then 0 else projOut mat tr σ φ G (oppClass mat tr k) k e

/-- The resampled answers, driven by an iid N(0, 1) array E (column k for instruction k). -/
def ansS : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun E i => Fin.snoc (α := fun _ => ℝ) (ansS k (fun i' => Fin.init (E i')) i)
      (ansStepS mat tr σ φ (Fprog mat tr σ φ k (ansS k (fun i' => Fin.init (E i')))) (fun i' => E i' (Fin.last k)) i)

/-- The resampled program of a general NETSOR⊤ program. -/
def resGen (k : ℕ) (E : Fin n → Fin k → ℝ) : Fin n → Fin k → ℝ := Fprog mat tr σ φ k (ansS mat tr σ φ k E)

/-- The part of each matrix not yet revealed: Π_Y W Π_X (Π_X, Π_Y projecting out the directions of the earlier
    forward, transposed uses of the matrix). -/
def Umat {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ := fun c =>
  ∑ l, ∑ m, piPerp (cls mat tr) σ φ G (bClass c.1) c.2.1 l * W (c.1, l, m) * piPerp (cls mat tr) σ φ G (fClass c.1) m c.2.2

/-! ### Part (II): the row map with parameters, the limit

  Coordinates of the resampled program are a function of the row e^·_i of the driving array and of finitely
  many scalar parameters. Per row the state of instruction s is (g^s_i, dir_s,i) (dir_s = √n q_s the
  ⟨·,·⟩_n-unit Gram-Schmidt direction of the input of s within its class). With
    a_s = e^s − Σ_(t<s, opposite class) h_ts dir_t          (the answer of s, h_ts = ⟨dir_t, e^s⟩_n),
    γ_s = λ_s (L_ss a_s + Σ_(t<s, opposite class) c_ts dir_t)  (= W q_s; c_ts = ⟨a_t, res_s⟩_n),
  instruction k gives g^k = Σ_(s<k, same class) L_ks γ_s + L_kk a_k + Σ_(t<k, opposite class) c_tk dir_t and
  dir_k = λ_k (x̃^k − Σ_(u<k, same class) L_ku dir_u). L is the Cholesky factor of the inputs' Gram matrix
  within the class, λ_s = 1/L_ss (only for a use whose matrix is used again before the horizon; else 0). -/

/-- Parameter arrays at stage k: entry (s, t), t ≤ s < k, slots 0 L_st, 1 h_ts, 2 c_ts, 3 (at t = s) λ_s. -/
abbrev ParG (k : ℕ) : Type := Fin k → Fin k → Fin 4 → ℝ

/-- Parameter lookup by natural indices (0 outside the array). -/
def pg {k : ℕ} (θ : ParG k) (q : Fin 4) (s t : ℕ) : ℝ :=
  if hs : s < k then if ht : t < k then θ ⟨s, hs⟩ ⟨t, ht⟩ q else 0 else 0

/-- Row-state lookup by a natural index (0 beyond the stage). -/
def sg {k : ℕ} (S : Fin k → Fin 2 → ℝ) (q : Fin 2) (s : ℕ) : ℝ := if hs : s < k then S ⟨s, hs⟩ q else 0

/-- A row read by natural indices (0 beyond its length). -/
def eg {k : ℕ} (e : Fin k → ℝ) (s : ℕ) : ℝ := if hs : s < k then e ⟨s, hs⟩ else 0

/-- Append a parameter row (the earlier rows get a zero entry). -/
def growP {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) : ParG (k + 1) :=
  Fin.snoc (α := fun _ => Fin (k + 1) → Fin 4 → ℝ) (fun s => Fin.snoc (α := fun _ => Fin 4 → ℝ) (θ s) 0) r

/-- Drop the last parameter row and column. -/
def restP {k : ℕ} (θ : ParG (k + 1)) : ParG k := fun s t => θ (Fin.castSucc s) (Fin.castSucc t)

/-- The answer coordinate a_s = e_s − Σ_(t<s, opposite class) h_ts dir_t. -/
def aRow {k m : ℕ} (θ : ParG m) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ) : ℝ :=
  e s - ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 1 s t * sg S 1 t else 0

/-- The revealed column γ_s = λ_s (L_ss a_s + Σ_(t<s, opposite class) c_ts dir_t). -/
def gamRow {k m : ℕ} (θ : ParG m) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ) : ℝ :=
  pg θ 3 s s * (pg θ 0 s s * aRow mat tr θ S e s
    + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 2 s t * sg S 1 t else 0)

/-- The new G-var coordinate of instruction k. -/
def newG {k : ℕ} (θ : ParG (k + 1)) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) : ℝ :=
  (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * gamRow mat tr θ S e s else 0)
    + pg θ 0 k k * aRow mat tr θ S e k
    + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 k t * sg S 1 t else 0

/-- The new direction coordinate dir_k = λ_k (x̃^k − Σ_(u<k, same class) L_ku dir_u). -/
def newD {k : ℕ} (θ : ParG (k + 1)) (S : Fin k → Fin 2 → ℝ) : ℝ :=
  pg θ 3 k k * (inp σ φ k k (fun s => S s 0)
    - ∑ u : Fin k, if cls mat tr u = cls mat tr k then pg θ 0 k u * sg S 1 u else 0)

/-- The row map: the state (g^s, dir_s)_(s<k) of a row as a function of the parameters and the row e. -/
def stG : (k : ℕ) → ParG k → (Fin k → ℝ) → Fin k → Fin 2 → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun θ e => Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG k (restP θ) (Fin.init e))
      ![newG mat tr θ (stG k (restP θ) (Fin.init e)) (eg e), newD mat tr σ φ θ (stG k (restP θ) (Fin.init e))]

/-- The G-var coordinates of the row map. -/
def zG (k : ℕ) (θ : ParG k) (e : Fin k → ℝ) : Fin k → ℝ := fun s => stG mat tr σ φ k θ e s 0

/-- The matrix of instruction s is used again before the horizon K. -/
abbrev usedLater (K s : ℕ) : Prop := ∃ j ∈ Finset.Ioo s K, mat j = mat s

/-- The limit Gram matrix of the inputs at stage k (row map with parameters θ on ξ ~ N(0, I_k)). -/
def gramG (k : ℕ) (θ : ParG k) (a b : ℕ) : ℝ :=
  ∫ ξ, inp σ φ k a (zG mat tr σ φ k θ ξ) * inp σ φ k b (zG mat tr σ φ k θ ξ) ∂(stdPi k)

/-- The limit parameter row of instruction k (h* = 0). -/
def newRowStar (K k : ℕ) (θ : ParG k) : Fin (k + 1) → Fin 4 → ℝ := fun t =>
  ![cholRec (cls mat tr) (gramG mat tr σ φ k θ) k t, 0,
    if cls mat tr t = oppClass mat tr k then
      (∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * inp σ φ k k (zG mat tr σ φ k θ ξ) ∂(stdPi k))
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then cholRec (cls mat tr) (gramG mat tr σ φ k θ) k u
            * ∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * sg (stG mat tr σ φ k θ ξ) 1 u ∂(stdPi k)
          else 0
    else 0,
    if (t : ℕ) = k ∧ usedLater mat K k then (cholRec (cls mat tr) (gramG mat tr σ φ k θ) k k)⁻¹ else 0]

/-- The limit parameters (horizon K). -/
def thetaStarG (K : ℕ) : (k : ℕ) → ParG k
  | 0 => fun s => s.elim0
  | k + 1 => growP (thetaStarG K k) (newRowStar mat tr σ φ K k (thetaStarG K k))

/-- Nondegeneracy of the first K instructions (a hypothesis of this proof): every use u of a matrix that is used
    again before K has a nonzero limit pivot (the limit input of u is not in the L² span of the limit inputs of
    the earlier uses of its class). -/
def NonDegenerateG (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ K u)) u u ≠ 0

/-- The empirical parameter row of instruction k, from the driving array E (n × (k + 1)). -/
def newRowHat (K k : ℕ) (θ : ParG k) (E : Fin n → Fin (k + 1) → ℝ) : Fin (k + 1) → Fin 4 → ℝ := fun t =>
  ![cholRec (cls mat tr) (empGram σ φ (fun i => zG mat tr σ φ k θ (Fin.init (E i)))) k t,
    if cls mat tr t = oppClass mat tr k then
      (∑ i, sg (stG mat tr σ φ k θ (Fin.init (E i))) 1 t * E i (Fin.last k)) / n
    else 0,
    if cls mat tr t = oppClass mat tr k then
      (∑ i, aRow mat tr θ (stG mat tr σ φ k θ (Fin.init (E i))) (eg (Fin.init (E i))) t
          * inp σ φ k k (zG mat tr σ φ k θ (Fin.init (E i)))) / n
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
            cholRec (cls mat tr) (empGram σ φ (fun i => zG mat tr σ φ k θ (Fin.init (E i)))) k u
              * ((∑ i, aRow mat tr θ (stG mat tr σ φ k θ (Fin.init (E i))) (eg (Fin.init (E i))) t
                  * sg (stG mat tr σ φ k θ (Fin.init (E i))) 1 u) / n)
          else 0
    else 0,
    if (t : ℕ) = k ∧ usedLater mat K k then
      (cholRec (cls mat tr) (empGram σ φ (fun i => zG mat tr σ φ k θ (Fin.init (E i)))) k k)⁻¹
    else 0]

/-- The empirical parameters (horizon K). -/
def thetaHatG (K : ℕ) : (k : ℕ) → (Fin n → Fin k → ℝ) → ParG k
  | 0 => fun _ s => s.elim0
  | k + 1 => fun E => growP (thetaHatG K k (fun i => Fin.init (E i)))
      (newRowHat mat tr σ φ K k (thetaHatG K k (fun i => Fin.init (E i))) E)

end TensorEngine.Programs
