/- Soundness of the operand-invariance decider (`Core/Invariance.lean`).

   The model. Node values lie in `V`; the operands before and after one change of a slot are `x` and `x'`. `sem n x e`
   is node `n`'s value from the operands and the other nodes' values `e`; `run` evaluates the nodes in order, writing
   node `k`'s value at `k`. `Holds c v v'` is what change `c` says of a node's values before and after (none: equal; an
   additive change varying only along some labels; a positive factor to a power; local or premised: for small changes
   or under the premise only). Trusted (hypotheses): each node's change, as `propagate` computes it from the source
   change of a slot's kind, holds of its values whenever the changes of the nodes before it hold of theirs (`steps`:
   each instruction's transfer, `Invariance.step`, the source's for the slot's nodes, and the term's operands before
   their users); and the readings (`read`) of a change as the output's kinds.

   Theorem: `decide_sound` (the reading the decider answers for a slot and kind is the reading of a change that holds
   of the output's values before and after every change of that kind). Not covered: the text protocol and
   `defn.invariance`'s encoding of the term. -/
import Mathlib.Logic.Function.Basic
import TensorEngine.Core.Invariance

namespace TensorEngine.Core.Invariance

variable {V X : Type*}

/-- The nodes evaluated in order from `k`, each written at its index. -/
def run (sem : Node → X → (ℕ → V) → V) (x : X) : List Node → ℕ → (ℕ → V) → ℕ → V
  | [], _, e => e
  | n :: ns, k, e => run sem x ns (k + 1) (Function.update e k (sem n x e))

/-- Changes that hold of the nodes before `k` hold of every node evaluated, from `k` on. -/
theorem run_holds (sem : Node → X → (ℕ → V) → V) (Holds : ℕ → V → V → Prop) (x x' : X) (nodes : List Node)
    (steps : ∀ k n, nodes[k]? = some n → ∀ e e' : ℕ → V, (∀ m < k, Holds m (e m) (e' m)) →
      Holds k (sem n x e) (sem n x' e')) :
    ∀ (ns : List Node) (k : ℕ) (e e' : ℕ → V), (∀ i n, ns[i]? = some n → nodes[k + i]? = some n) →
      (∀ m < k, Holds m (e m) (e' m)) →
      ∀ m < k + ns.length, Holds m (run sem x ns k e m) (run sem x' ns k e' m)
  | [], _, _, _, _, he, m, hm => he m (by simpa using hm)
  | n :: ns, k, e, e', hns, he, m, hm => by
    simp only [run]
    refine run_holds sem Holds x x' nodes steps ns (k + 1) _ _ (fun i n' h => ?_) (fun j hj => ?_) m
      (by simp at hm; omega)
    · have := hns (i + 1) n' (by simpa using h)
      rwa [show k + (i + 1) = k + 1 + i by omega] at this
    · by_cases hjk : j = k
      · subst hjk
        simpa using steps j n (by simpa using hns 0 n rfl) e e' he
      · simp only [Function.update_apply, hjk, if_false]
        exact he j (by omega)

/-- The decider's entry for a slot and kind (`decide` lists them) reads a change that holds of the output's values
    before and after any change of the slot of that kind (`Holds`, per node the change `propagate` gives it). -/
theorem decide_sound {t : Term} {root : ℕ} {slot : Option ℕ} {kind : ℕ} {source : ℕ → Option Change}
    (hs : sources t slot kind = some source) (hroot : root < t.nodes.size)
    (sem : Node → X → (ℕ → V) → V) (Holds : Change → V → V → Prop) (x x' : X)
    (steps : ∀ k n, t.nodes.toList[k]? = some n → ∀ e e' : ℕ → V,
      (∀ m < k, Holds ((propagate t source).getD m Change.top) (e m) (e' m)) →
      Holds ((propagate t source).getD k Change.top) (sem n x e) (sem n x' e'))
    (e e' : ℕ → V) :
    entry t root slot kind = read t (t.node root).labels ((propagate t source).getD root Change.top) ∧
    Holds ((propagate t source).getD root Change.top) (run sem x t.nodes.toList 0 e root)
      (run sem x' t.nodes.toList 0 e' root) :=
  ⟨by simp [entry, hs], run_holds sem (fun m => Holds ((propagate t source).getD m Change.top)) x x' t.nodes.toList
    steps t.nodes.toList 0 e e' (by simp) (by simp) root (by simpa using hroot)⟩

end TensorEngine.Core.Invariance
