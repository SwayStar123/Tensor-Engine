/- Exact execution of Adam on the finite-width attention network. -/
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.AttentionAdam.Layout
import TensorEngine.Proofs.AttentionLimit.Net

noncomputable section

namespace TensorEngine.Programs.AttentionAdam

open AttnNet

/-- Adam state for all four square matrices and the readout.  The readout is represented as an `n x 1` matrix so
that it uses exactly the same shipped entrywise Adam recurrence as the matrices. -/
structure State (n : ℕ) where
  WQ : MatrixState n n
  WK : MatrixState n n
  WV : MatrixState n n
  WO : MatrixState n n
  v : MatrixState n 1

def State.weights {n : ℕ} (M : State n) : NW n where
  WQ := M.WQ.weight
  WK := M.WK.weight
  WV := M.WV.weight
  WO := M.WO.weight
  v := fun i => M.v.weight i 0

def init {n : ℕ} (W : NW n) : State n where
  WQ := matrixInit W.WQ
  WK := matrixInit W.WK
  WV := matrixInit W.WV
  WO := matrixInit W.WO
  v := matrixInit fun i _ => W.v i

/-- One attention Adam step.  All five parameters use shipped Adam (including the readout), with learning rates
and epsilons supplied per parameter.  This exposes the complete scaling rule rather than baking a role name into
the optimizer: `Cfg.ε` is replaced by the corresponding supplied epsilon. -/
def step (c : AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) {S n : ℕ} (dl : Fin S → ℝ → ℝ)
    (H : Fin S → Fin n → ℝ) (s : ℕ) (M : State n) : State n :=
  let W := M.weights
  let cfg := fun u : Fin 5 => { c with ε := eps u }
  { WQ := matrixStep (cfg 0) (lr 0) s (gWQ dl W H) M.WQ
    WK := matrixStep (cfg 1) (lr 1) s (gWK dl W H) M.WK
    WV := matrixStep (cfg 2) (lr 2) s (gWV dl W H) M.WV
    WO := matrixStep (cfg 3) (lr 3) s (gWO dl W H) M.WO
    v := matrixStep (cfg 4) (lr 4) s (fun i _ => gv dl W H i) M.v }

/-- The actual finite-width attention training recurrence. -/
def run (c : AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) {S n : ℕ} (dl : Fin S → ℝ → ℝ)
    (H : Fin S → Fin n → ℝ) (W₀ : NW n) : ℕ → State n
  | 0 => init W₀
  | t + 1 => step c lr eps dl H t (run c lr eps dl H W₀ t)

/-- Event inputs are defined from strictly earlier events in the causal layout. -/
def eventInput {S T : ℕ}
    (source : ∀ e : Event S T, (∀ e' : Event S T, Event.idx e' < Event.idx e → ℝ) → ℝ)
    (e : Event S T) : ℝ :=
  source e fun e' h => eventInput source e'
termination_by Event.idx e
decreasing_by exact h

theorem eventInput_eq {S T : ℕ}
    (source : ∀ e : Event S T, (∀ e' : Event S T, Event.idx e' < Event.idx e → ℝ) → ℝ)
    (e : Event S T) :
    eventInput source e = source e (fun e' h => eventInput source e') := by
  rw [eventInput]

/-- Each carried matrix is exactly the standalone shipped-Adam run on the gradients produced by the preceding
attention states. -/
theorem run_matrix_invariant (c : AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) {S n : ℕ}
    (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W₀ : NW n) (t : ℕ) :
    let hist := fun r => (run c lr eps dl H W₀ r).weights
    (run c lr eps dl H W₀ t).WQ = matrixRun ({ c with ε := eps 0 }) (lr 0)
      (fun r => gWQ dl (hist r) H) W₀.WQ t ∧
    (run c lr eps dl H W₀ t).WK = matrixRun ({ c with ε := eps 1 }) (lr 1)
      (fun r => gWK dl (hist r) H) W₀.WK t ∧
    (run c lr eps dl H W₀ t).WV = matrixRun ({ c with ε := eps 2 }) (lr 2)
      (fun r => gWV dl (hist r) H) W₀.WV t ∧
    (run c lr eps dl H W₀ t).WO = matrixRun ({ c with ε := eps 3 }) (lr 3)
      (fun r => gWO dl (hist r) H) W₀.WO t ∧
    (run c lr eps dl H W₀ t).v = matrixRun ({ c with ε := eps 4 }) (lr 4)
      (fun r i _ => gv dl (hist r) H i) (fun i _ => W₀.v i) t := by
  induction t with
  | zero => simp [run, init, matrixRun]
  | succ t ih =>
      rcases ih with ⟨hQ, hK, hV, hO, hv⟩
      simp only [run, step, matrixRun]
      exact ⟨congrArg (matrixStep ({ c with ε := eps 0 }) (lr 0) t
          (gWQ dl (run c lr eps dl H W₀ t).weights H)) hQ,
        congrArg (matrixStep ({ c with ε := eps 1 }) (lr 1) t
          (gWK dl (run c lr eps dl H W₀ t).weights H)) hK,
        congrArg (matrixStep ({ c with ε := eps 2 }) (lr 2) t
          (gWV dl (run c lr eps dl H W₀ t).weights H)) hV,
        congrArg (matrixStep ({ c with ε := eps 3 }) (lr 3) t
          (gWO dl (run c lr eps dl H W₀ t).weights H)) hO,
        congrArg (matrixStep ({ c with ε := eps 4 }) (lr 4) t
          (fun i _ => gv dl (run c lr eps dl H W₀ t).weights H i)) hv⟩

end TensorEngine.Programs.AttentionAdam
