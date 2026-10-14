/- NETSOR⊤+ (programs with scalar moments): definitions.

   Moments: m_b = (1/n) Σ_i ψ_b(m_0, ..., m_(b-1); g^0_i, ..., g^(b-1)_i) (a moment may use earlier moments). The
   input of instruction a is x̃^a_j = σ_a φ_a(m_0, ..., m_(a-1); g^0_j, ..., g^(a-1)_j): the earlier moments enter
   as coefficients. As an input map (`xM`) this is a general NETSOR⊤ program with an abstract input map (`GenX`),
   so exact resampling is `resampleGen_law`. For the limit the row map of `General/Defs.lean` gets a fifth
   parameter slot holding the moments (`pg θ 4 s s`); the inputs read the moments from the parameters
   (`inpM`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.General.X.Base

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} {n : ℕ}

/-- The empirical moments of a stage-a array: m_b = (1/n) Σ_i ψ_b(m_(<b); g_i^(<b)) for b ≤ a (0 beyond). -/
def momF (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) : ℝ :=
  if h : b ≤ a then (∑ i, ψ b (fun c : Fin b => momF ψ G c) (fun c => G i (Fin.castLE h c))) / n else 0
termination_by b
decreasing_by exact c.isLt

/-- The input map of a program with moments: x̃^a_j = σ_a φ_a(m_(<a); g_j^(<a)). -/
def xM (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : InMap :=
  fun a G j => σ a * φ a (fun b : Fin a => momF ψ G b) (G j)

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Parameter arrays at stage k: entry (s, t), t ≤ s < k, slots 0 L_st, 1 h_ts, 2 c_ts, 3 (at t = s) λ_s,
    4 (at t = s) the moment m_s. -/
abbrev ParG (k : ℕ) : Type := Fin k → Fin k → Fin 5 → ℝ

/-- Parameter lookup by natural indices (0 outside the array). -/
def pg {k : ℕ} (θ : ParG k) (q : Fin 5) (s t : ℕ) : ℝ :=
  if hs : s < k then if ht : t < k then θ ⟨s, hs⟩ ⟨t, ht⟩ q else 0 else 0

/-- Append a parameter row (the earlier rows get a zero entry). -/
def growP {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 5 → ℝ) : ParG (k + 1) :=
  Fin.snoc (α := fun _ => Fin (k + 1) → Fin 5 → ℝ) (fun s => Fin.snoc (α := fun _ => Fin 5 → ℝ) (θ s) 0) r

/-- Drop the last parameter row and column. -/
def restP {k : ℕ} (θ : ParG (k + 1)) : ParG k := fun s t => θ (Fin.castSucc s) (Fin.castSucc t)


/-- The input of instruction a read from a row u of a stage-k array, the moments read from the parameters. -/
def inpM {m : ℕ} (θ : ParG m) (k a : ℕ) (u : Fin k → ℝ) : ℝ :=
  if h : a ≤ k then σ a * φ a (fun b : Fin a => pg θ 4 b b) (fun c => u (Fin.castLE h c)) else 0

/-- The empirical Gram matrix of the inputs, the moments read from the parameters. -/
def empGramM {m : ℕ} (θ : ParG m) {k : ℕ} (G : Fin n → Fin k → ℝ) (a b : ℕ) : ℝ :=
  (∑ i, inpM σ φ θ k a (G i) * inpM σ φ θ k b (G i)) / n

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
  pg θ 3 k k * (inpM σ φ θ k k (fun s => S s 0)
    - ∑ u : Fin k, if cls mat tr u = cls mat tr k then pg θ 0 k u * sg S 1 u else 0)

/-- The row map: the state (g^s, dir_s)_(s<k) of a row as a function of the parameters and the row e. -/
def stG : (k : ℕ) → ParG k → (Fin k → ℝ) → Fin k → Fin 2 → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun θ e => Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG k (restP θ) (Fin.init e))
      ![newG mat tr θ (stG k (restP θ) (Fin.init e)) (eg e), newD mat tr σ φ θ (stG k (restP θ) (Fin.init e))]

/-- The G-var coordinates of the row map. -/
def zG (k : ℕ) (θ : ParG k) (e : Fin k → ℝ) : Fin k → ℝ := fun s => stG mat tr σ φ k θ e s 0

/-- The limit Gram matrix of the inputs at stage k (row map with parameters θ on ξ ~ N(0, I_k)). -/
def gramG (k : ℕ) (θ : ParG k) (a b : ℕ) : ℝ :=
  ∫ ξ, inpM σ φ θ k a (zG mat tr σ φ k θ ξ) * inpM σ φ θ k b (zG mat tr σ φ k θ ξ) ∂(stdPi k)

/-- The limit parameter row of instruction k (h* = 0). -/
def newRowStar (K k : ℕ) (θ : ParG k) : Fin (k + 1) → Fin 5 → ℝ := fun t =>
  ![cholRec (cls mat tr) (gramG mat tr σ φ k θ) k t, 0,
    if cls mat tr t = oppClass mat tr k then
      (∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * inpM σ φ θ k k (zG mat tr σ φ k θ ξ) ∂(stdPi k))
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then cholRec (cls mat tr) (gramG mat tr σ φ k θ) k u
            * ∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * sg (stG mat tr σ φ k θ ξ) 1 u ∂(stdPi k)
          else 0
    else 0,
    if (t : ℕ) = k ∧ usedLater mat K k then (cholRec (cls mat tr) (gramG mat tr σ φ k θ) k k)⁻¹ else 0,
    if (t : ℕ) = k then ∫ ξ, ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ ξ) ∂(stdPi k) else 0]

/-- The limit parameters (horizon K). -/
def thetaStarG (K : ℕ) : (k : ℕ) → ParG k
  | 0 => fun s => s.elim0
  | k + 1 => growP (thetaStarG K k) (newRowStar mat tr σ φ ψ K k (thetaStarG K k))

/-- Nondegeneracy of the first K instructions (a hypothesis of this proof): every use u of a matrix that is used
    again before K has a nonzero limit pivot (the limit input of u is not in the L² span of the limit inputs of
    the earlier uses of its class). -/
def NonDegenerateG (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0

/-- The empirical parameter row of instruction k, from the driving array E (n × (k + 1)). -/
def newRowHat (K k : ℕ) (θ : ParG k) (E : Fin n → Fin (k + 1) → ℝ) : Fin (k + 1) → Fin 5 → ℝ := fun t =>
  ![cholRec (cls mat tr) (empGramM σ φ θ (fun i => zG mat tr σ φ k θ (Fin.init (E i)))) k t,
    if cls mat tr t = oppClass mat tr k then
      (∑ i, sg (stG mat tr σ φ k θ (Fin.init (E i))) 1 t * E i (Fin.last k)) / n
    else 0,
    if cls mat tr t = oppClass mat tr k then
      (∑ i, aRow mat tr θ (stG mat tr σ φ k θ (Fin.init (E i))) (eg (Fin.init (E i))) t
          * inpM σ φ θ k k (zG mat tr σ φ k θ (Fin.init (E i)))) / n
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
            cholRec (cls mat tr) (empGramM σ φ θ (fun i => zG mat tr σ φ k θ (Fin.init (E i)))) k u
              * ((∑ i, aRow mat tr θ (stG mat tr σ φ k θ (Fin.init (E i))) (eg (Fin.init (E i))) t
                  * sg (stG mat tr σ φ k θ (Fin.init (E i))) 1 u) / n)
          else 0
    else 0,
    if (t : ℕ) = k ∧ usedLater mat K k then
      (cholRec (cls mat tr) (empGramM σ φ θ (fun i => zG mat tr σ φ k θ (Fin.init (E i)))) k k)⁻¹
    else 0,
    if (t : ℕ) = k then (∑ i, ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ (Fin.init (E i)))) / n
    else 0]

/-- The empirical parameters (horizon K). -/
def thetaHatG (K : ℕ) : (k : ℕ) → (Fin n → Fin k → ℝ) → ParG k
  | 0 => fun _ s => s.elim0
  | k + 1 => fun E => growP (thetaHatG K k (fun i => Fin.init (E i)))
      (newRowHat mat tr σ φ ψ K k (thetaHatG K k (fun i => Fin.init (E i))) E)

/-- The limit Gram-Schmidt residual of the input of instruction k, as a function of the Gaussian row ξ at stage k:
    res_k = x̃^k(Z) − Σ_(u<k, same class) L*_ku dir_u. -/
def resStar (K k : ℕ) (ξ : Fin k → ℝ) : ℝ :=
  inpM σ φ (thetaStarG mat tr σ φ ψ K k) k k (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ)
    - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
        cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k u
          * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 u else 0

/-! ### Yang's form of the Ż coefficients (definitions; statements in `MYang.lean`) -/

/-- The limit Ż coefficient of instruction k on an earlier use t of the opposite class. -/
def zdotC (K k t : ℕ) : ℝ := pg (thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t

/-- The limit Cholesky factor of the stage-k Gram matrix of the inputs. -/
def cholK (K k : ℕ) : ℕ → ℕ → ℝ := cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k))

/-- Yang's coefficients a_j (j an earlier use of the class opposite to k) by back substitution:
    c_t = Σ_(j ≥ t, opposite class) a_j L_jt. -/
def yangA (K k j : ℕ) : ℝ :=
  if j < k ∧ cls mat tr j = oppClass mat tr k then
    (zdotC mat tr σ φ ψ K k j - ∑ i : Fin k, if h : j < (i : ℕ) ∧ cls mat tr i = oppClass mat tr k then
        yangA K k i * cholK mat tr σ φ ψ K k i j else 0) / cholK mat tr σ φ ψ K k j j
  else 0
termination_by k - j
decreasing_by
  have := h.1
  have := i.isLt
  omega

/-- The row-space direction of Ẑ_j (forward substitution): Σ_(s, opposite class) L_is w_j(s) = δ_ij, i.e. moving along
    w_j changes the Gaussian part Ẑ_j = Σ_s L_js ξ_s of use j by 1 and those of the other uses of its class not at all. -/
def yangW (K k j t : ℕ) : ℝ :=
  if t < k ∧ cls mat tr t = oppClass mat tr k then
    ((if t = j then 1 else 0) - ∑ s : Fin t, if cls mat tr s = oppClass mat tr k then
        cholK mat tr σ φ ψ K k t s * yangW K k j s else 0) / cholK mat tr σ φ ψ K k t t
  else 0
termination_by t
decreasing_by exact s.isLt

/-- The direction w_j as a vector of the Gaussian row. -/
def yangDir (K k j : ℕ) : Fin k → ℝ := fun t => yangW mat tr σ φ ψ K k j t

end TensorEngine.Programs.GenX
