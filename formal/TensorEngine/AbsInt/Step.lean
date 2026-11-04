/- t fixed steps. The cumulative update `U` over the t steps is an abstract random object known only through its
   declaration (`UpdateDecl`); a tensor's abstract value is its init certificate and the certificate of its change
   from init, both from the engine's `nodeRun` (forward max and delta channels). A transfer needing a moment or
   covariance the declaration lacks gives UNKNOWN. Soundness is `absRun_sound` again (`absint_step_sound`). -/
import TensorEngine.AbsInt.Compose
import TensorEngine.Rules.Sweep

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

/-- The declared cumulative update: per parameter the moment order and each moment's exponent, and the
    cross-parameter covariances' exponents (p14 §6.1: mean and covariance bound neither a product of updated tensors,
    which needs order 4, nor a sum of two parameters' parts, which needs their covariance). -/
structure UpdateDecl where
  order : String → ℕ
  moment : String → ℕ → Option Exp
  cov : String → String → Option Exp

/-- The first moment or covariance in the lists that the declaration lacks (`none`: all declared). -/
def UpdateDecl.missing (d : UpdateDecl) (orders : List (String × ℕ)) (covs : List (String × String)) :
    Option String :=
  ((orders.find? fun (p, k) => !(decide (k ≤ d.order p) && (d.moment p k).isSome)).map fun (p, k) =>
    s!"moment {k} of the update of {p}").or
  ((covs.find? fun (a, b) => (d.cov a b).isNone).map fun (a, b) => s!"covariance of the updates of {a} and {b}")

/-- The update's entries: parameter `p` at `N` has `size p N` entries, entry `j` of the draw `ω` being `val p N ω j`. -/
structure Update (Ω : Type*) where
  size : String → ℝ → ℕ
  val : String → ℝ → Ω → ℕ → ℝ

variable {Ω : Type*}

/-- An op at step t: its init node, the op executed with the weights `W0 + U` (drawn from `ω`), the constant map of
    its change, and the update moments (parameter, order) and covariances its transfer needs. -/
structure StepNode (Ω : Type*) extends Node Ω where
  execT : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ
  κΔ : List (Cert × Option Cert) → ℝ × Option ℝ × ℝ
  needsOrder : List (String × ℕ) := []
  needsCov : List (String × String) := []

/-- A tensor's abstract value at step t: its init certificate and its change's (`none`: no change). -/
abbrev StepVal := Cert × Option Cert

/-- The step transfer: UNKNOWN if the declaration lacks what the node needs; else `nodeRun` on the inputs' exponents
    (every input change in the shared channel), the change exponent being the max over its four channels. -/
def StepNode.transfer (d : UpdateDecl) (n : StepNode Ω) (vs : List StepVal) : Option StepVal :=
  if (d.missing n.needsOrder n.needsCov).isSome then none else
    (nodeRun true n.op.op n.op.p n.op.ctx (vs.map fun v => (v.1.exp, v.2.map (·.exp), none, none, none))).map
      fun (f, tS, tL, tP, tG) =>
        let st := n.stated ++ vs.flatMap fun v => v.1.stated ++ (v.2.map (·.stated)).getD []
        (Cert.of f (n.κ (vs.map (·.1))) st, (maxList (tS ++ tL ++ tP ++ tG)).map fun e => Cert.of e (n.κΔ vs) st)

theorem StepNode.transfer_missing (d : UpdateDecl) (n : StepNode Ω) (vs : List StepVal)
    (h : (d.missing n.needsOrder n.needsCov).isSome) : n.transfer d vs = none := by
  simp [StepNode.transfer, h]

/-- The abstract values of a graph's tensors at step t (inputs `env` first). -/
def stepRun (d : UpdateDecl) (env : List StepVal) (nodes : List (StepNode Ω)) : Option (List StepVal) :=
  absRun env (nodes.map fun n => (n.op.inputs, n.transfer d))

variable [MeasurableSpace Ω] (A : Finset String) (r : String → ℝ)

/-- `U` has the declared moments (`E Σ_j |U_j|^k / size ≤ C N^(k val e)`) and covariances. -/
def UpdateDecl.Sat (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω) : Prop :=
  (∀ p k e, k ≤ d.order p → d.moment p k = some e → ∃ C, ∀ N : ℝ, 1 ≤ N →
    ∫ ω, (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ k) / U.size p N ∂μ ≤ C * N ^ ((k : ℝ) * val A r e)) ∧
  ∀ a b e, d.cov a b = some e → ∃ C, ∀ N : ℝ, 1 ≤ N →
    |∫ ω, (∑ j ∈ Finset.range (U.size a N), U.val a N ω j * U.val b N ω j) / U.size a N ∂μ| ≤
      C * N ^ (2 * val A r e)

/-- A change certificate holds (`none`: the change is zero). -/
def ChangeHolds (q : ℝ → ℝ) : Option Cert → Prop
  | some c => Holds A r q c
  | none => ∀ N : ℝ, 1 ≤ N → q N = 0

/-- Tensor `i` at init (`X0`) and at step t (`X`) lies within its abstract value. -/
def StepHolds (μ : Measure Ω) (X0 X : Net Ω) (i : ℕ) (v : StepVal) : Prop :=
  Holds A r (X0.q μ i) v.1 ∧ ChangeHolds A r (Net.dq μ X0 X i) v.2

/-- Local soundness at step t: when `U` has its declaration and tensor `out` executes the node at init and at step
    t, the transfer maps values holding at the inputs to one holding at `out`. -/
def StepNode.Sound (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω) (X0 X : Net Ω) (out : ℕ) (n : StepNode Ω) :
    Prop :=
  d.Sat A r μ U → X0.Computes out n.op.inputs n.exec → X.Computes out n.op.inputs n.execT →
    ∀ vs v, List.Forall₂ (StepHolds A r μ X0 X) n.op.inputs vs → n.transfer d vs = some v →
      StepHolds A r μ X0 X out v

variable {A r}

/-- **The engine's rules compose soundly over t steps.** For a graph executed at init by `X0` and at step t by `X`
    (weights `W0 + U`, `U` having its declaration), with every node locally sound and the inputs within their values,
    every tensor's expected mean square at init and of its change lies within the abstract value the run computes. -/
theorem absint_step_sound (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω) (hU : d.Sat A r μ U) (X0 X : Net Ω)
    (nodes : List (StepNode Ω)) (env final : List StepVal) (h : stepRun d env nodes = some final)
    (henv : ∀ i (hi : i < env.length), StepHolds A r μ X0 X i env[i])
    (hcomp0 : ∀ k (hk : k < nodes.length), X0.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].execT)
    (hloc : ∀ k (hk : k < nodes.length), nodes[k].Sound A r d μ U X0 X (env.length + k)) :
    ∀ i (hi : i < final.length), StepHolds A r μ X0 X i final[i] := by
  refine absRun_sound (StepHolds A r μ X0 X) _ env final h henv fun k hk vs v hvs hv => ?_
  simp only [List.length_map] at hk
  simp only [List.getElem_map] at hvs hv
  exact hloc k hk hU (hcomp0 k hk) (hcomp k hk) vs v hvs hv

end TensorEngine.AbsInt
