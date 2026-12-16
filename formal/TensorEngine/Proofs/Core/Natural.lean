/- Soundness of the naturality decider (`Core/Natural.lean`).

   The model. Node values lie in `V`; `act ls T` permutes a value over the labels `ls` along those of them in `T` (one
   permutation per label), reading `T` on `ls` only (`act_congr`). The op's operands (inputs and parameter) are
   `x : X`, and `ρ` permutes their axes of the dim. `sem n x e` is node `n`'s value from the operands and the other
   nodes' values `e`; `run` evaluates the nodes in order, writing node `k`'s value at `k`. Trusted (hypothesis `local_`:
   the term's instructions, and the boundary flags as the graph's dims): a node `ok` in the touched labels commutes with
   the action, reading `ρ x` and every node's value acted on; `ok` lists what each instruction treats alike, and a
   boundary node's flags make the action on it `ρ`'s.

   Theorem: `natural_sound` (a term decided natural gives, at the permuted operands, its output with the output's axes
   of the dim permuted). Not covered: the text protocol and `defn.natural`'s encoding of the term. -/
import Mathlib.Logic.Function.Basic
import TensorEngine.Core.Natural

namespace TensorEngine.Core.Natural

variable {V X : Type*}

/-- The nodes evaluated in order from `k`, each written at its index. -/
def run (sem : Node → X → (ℕ → V) → V) (x : X) : List Node → ℕ → (ℕ → V) → ℕ → V
  | [], _, e => e
  | n :: ns, k, e => run sem x ns (k + 1) (Function.update e k (sem n x e))

/-- Every node natural: the run at the permuted operands from acted values is the run acted on, at every index. -/
theorem run_acts (sem : Node → X → (ℕ → V) → V) (act : List ℕ → (ℕ → Bool) → V → V) (ρ : X → X) (T : ℕ → Bool)
    (lab : ℕ → List ℕ)
    (local_ : ∀ n x e, ok T n = true → sem n (ρ x) (fun m => act (lab m) T (e m)) = act n.labels T (sem n x e))
    (x : X) : ∀ (ns : List Node) (k : ℕ) (e : ℕ → V), (∀ i n, ns[i]? = some n → lab (k + i) = n.labels) →
      (∀ n ∈ ns, ok T n = true) →
      ∀ m, run sem (ρ x) ns k (fun m => act (lab m) T (e m)) m = act (lab m) T (run sem x ns k e m)
  | [], _, _, _, _, _ => rfl
  | n :: ns, k, e, hlab, hok, m => by
    have hk : lab k = n.labels := by simpa using hlab 0 n rfl
    have written : Function.update (fun m => act (lab m) T (e m)) k (sem n (ρ x) fun m => act (lab m) T (e m)) =
        fun m => act (lab m) T (Function.update e k (sem n x e) m) := by
      funext j
      simp only [Function.update_apply]
      split_ifs with hj
      · subst hj
        rw [local_ n x e (hok n (by simp)), hk]
      · rfl
    simp only [run]
    rw [written]
    refine run_acts sem act ρ T lab local_ x ns (k + 1) _ (fun i n' h => ?_) (fun n' h => hok n' (by simp [h])) m
    have := hlab (i + 1) n' (by simpa using h)
    rwa [show k + (i + 1) = k + 1 + i by omega] at this

/-- A decided natural term commutes with permuting its dim: at operands `ρ x` its output is the output at `x` with the
    output's axes of the dim permuted (`out`'s flags), whatever the nodes' start values. -/
theorem natural_sound {nodes : List Node} {out : List (ℕ × Bool)} (h : natural nodes out = true)
    (sem : Node → X → (ℕ → V) → V) (act : List ℕ → (ℕ → Bool) → V → V) (ρ : X → X)
    (act_congr : ∀ ls T T', (∀ l ∈ ls, T l = T' l) → act ls T = act ls T')
    (lab : ℕ → List ℕ) (hlab : ∀ i n, nodes[i]? = some n → lab i = n.labels)
    (local_ : ∀ n x e, ok (touched nodes out) n = true →
      sem n (ρ x) (fun m => act (lab m) (touched nodes out) (e m)) = act n.labels (touched nodes out) (sem n x e))
    (root : ℕ) (hroot : lab root = out.map (·.1)) (x : X) (e : ℕ → V) :
    run sem (ρ x) nodes 0 (fun m => act (lab m) (touched nodes out) (e m)) root =
      act (out.map (·.1)) (fun l => out.contains (l, true)) (run sem x nodes 0 e root) := by
  simp only [natural, Bool.and_eq_true, List.all_eq_true] at h
  rw [run_acts sem act ρ _ lab local_ x nodes 0 e (by simpa using hlab) h.1 root, hroot]
  refine congrFun (act_congr _ _ _ fun l hl => ?_) _
  obtain ⟨⟨l', d⟩, hmem, rfl⟩ := List.mem_map.mp hl
  have hd := h.2 _ hmem
  simp only [beq_iff_eq] at hd
  cases d
  · have hout : out.contains (l', true) = false := by
      by_contra hc
      simp only [Bool.not_eq_false] at hc
      simp [touched, hc] at hd
    simpa [hout] using hd
  · rw [hd]
    symm
    simpa using hmem

end TensorEngine.Core.Natural
