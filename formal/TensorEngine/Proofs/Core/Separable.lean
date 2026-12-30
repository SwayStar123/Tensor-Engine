/- Soundness of the separability decider (`Core/Separable.lean`).

   The model. A tensor's value is a function of the token `P` (batch entry and position); an environment gives each
   tensor id its value. An execution is an op `o` with a function `f` from the environment to the output's value;
   `run` performs executions in order, writing each output. Trusted (hypotheses, the primitives' and tracer's facts):
   each execution's `f` reads each input flagged `own` at the output's token only and every other input anywhere
   (`Reads`: `Primitive.index_map` and `couples_slots`); the executed run performs only the traced ops, in any order and
   number (a residual stream's blocks repeat its ops, each with its own parameters, and its start reads its updates'
   outputs at their own tokens: the feedback edges `separable.separable` sends).

   Theorems: `run_agrees` (from environments that differ only at the start, and there off token `p`, every tensor
   agrees at `p` after any run of the traced ops), so each loss term at `p`, where it reads the boundary at `p` only
   (premised: `backward_scale._per_token` admits only the declared per-entry laws), reads the start only at `p`;
   `chain_witness` (a separable chain whose loss at `p` moves with the start at `p`) and `mixing_witness` (a mixing op
   flagged off its own token: the decider refuses, and the conclusion fails).
   Not covered: the text protocol, and the index maps' and stream feedback's fidelity to the executed ops. A compact
   block reaches later layers only through its stream ops (depth stacks included), whose feedback edges are sent; a
   block reading another earlier-layer tensor (a value residual, cross-layer KV) is expressible only unrolled, where
   that read is an ordinary edge. -/
import Mathlib.Basic.Real.Basic
import TensorEngine.Core.Separable

namespace TensorEngine.Core.Separable

variable {P A : Type*}

/-- An execution of `o`: its value at token `p` reads each input flagged `own` at `p` and every other input anywhere. -/
def Reads (o : Op) (f : (ℕ → P → A) → P → A) : Prop :=
  ∀ e e' p, (∀ i ∈ o.ins, if i.2 then e i.1 p = e' i.1 p else e i.1 = e' i.1) → f e p = f e' p

/-- The executions in order, each writing its output. -/
def run : List (Op × ((ℕ → P → A) → P → A)) → (ℕ → P → A) → ℕ → P → A
  | [], e => e
  | x :: xs, e => run xs (Function.update e x.1.out (x.2 e))

theorem of_certifies {ops : List Op} {start : ℕ} {r : List ℕ} (h : certifies ops start r = true) :
    start ∈ r ∧ ∀ o ∈ ops, ((∃ i ∈ o.ins, i.1 ∈ r) → o.out ∈ r) ∧ ∀ i ∈ o.ins, i.1 ∈ r → i.2 = true := by
  simp only [certifies, Bool.and_eq_true, List.contains_iff_mem, List.all_eq_true, Bool.or_eq_true,
    Bool.not_eq_eq_eq_not, Bool.not_true, List.any_eq_false] at h
  refine ⟨h.1, fun o ho => ⟨fun ⟨i, hi, hr⟩ => ?_, fun i hi hr => ?_⟩⟩
  · rcases (h.2 o ho).1 with h' | h'
    · simpa using (h' i hi) hr
    · simpa using h'
  · rcases (h.2 o ho).2 i hi with h' | h'
    · simp_all
    · exact h'

/-- The invariant a certified set keeps: its tensors agree at `p`, every other tensor everywhere. -/
def Agrees (r : List ℕ) (p : P) (e e' : ℕ → P → A) : Prop := ∀ t, if t ∈ r then e t p = e' t p else e t = e' t

/-- One execution of a traced op keeps the invariant. -/
theorem step_agrees {ops : List Op} {start : ℕ} {r : List ℕ} (h : certifies ops start r = true) {o : Op}
    (ho : o ∈ ops) {f : (ℕ → P → A) → P → A} (hf : Reads o f) {p : P} {e e' : ℕ → P → A} (he : Agrees r p e e') :
    Agrees r p (Function.update e o.out (f e)) (Function.update e' o.out (f e')) := by
  obtain ⟨-, hops⟩ := of_certifies h
  obtain ⟨closed, own⟩ := hops o ho
  intro t
  by_cases ht : t = o.out
  · subst ht
    simp only [Function.update_self]
    by_cases hreach : ∃ i ∈ o.ins, i.1 ∈ r
    · simp only [closed hreach, ↓reduceIte]
      refine hf e e' p fun i hi => ?_
      by_cases hr : i.1 ∈ r
      · simp only [own i hi hr, ↓reduceIte]
        simpa [hr] using he i.1
      · have := he i.1
        simp only [hr, ↓reduceIte] at this
        split <;> simp [this]
    · have everywhere : f e = f e' := funext fun q => hf e e' q fun i hi => by
        have hr : i.1 ∉ r := fun hr => hreach ⟨i, hi, hr⟩
        have := he i.1
        simp only [hr, ↓reduceIte] at this
        split <;> simp [this]
      split <;> simp [everywhere]
  · simp only [Function.update_of_ne ht]
    exact he t

/-- A certified separable graph: from environments that differ only at the start, and there off token `p`, every
    tensor agrees at `p` after any run of the traced ops (in any order and number). -/
private theorem certified_run {ops : List Op} {start : ℕ} {r : List ℕ} (h : certifies ops start r = true)
    (xs : List (Op × ((ℕ → P → A) → P → A))) (hxs : ∀ x ∈ xs, x.1 ∈ ops ∧ Reads x.1 x.2) {p : P}
    {e e' : ℕ → P → A} (off : ∀ t, t ≠ start → e t = e' t) (at_p : e start p = e' start p) (t : ℕ) :
    run xs e t p = run xs e' t p := by
  have start_mem : start ∈ r := (of_certifies h).1
  have keep : ∀ xs : List (Op × ((ℕ → P → A) → P → A)), (∀ x ∈ xs, x.1 ∈ ops ∧ Reads x.1 x.2) →
      ∀ e e', Agrees r p e e' → Agrees r p (run xs e) (run xs e') := by
    intro xs
    induction xs with
    | nil => exact fun _ _ _ he => he
    | cons x xs ih =>
      intro hxs e e' he
      exact ih (fun y hy => hxs y (List.mem_cons_of_mem _ hy)) _ _
        (step_agrees h (hxs x (List.mem_cons_self ..)).1 (hxs x (List.mem_cons_self ..)).2 he)
  have start_agrees : Agrees r p e e' := fun u => by
    by_cases hu : u = start
    · subst hu
      simp [start_mem, at_p]
    · have := off u hu
      split <;> simp [this]
  have := keep xs hxs e e' start_agrees t
  split at this <;> simp_all

theorem run_agrees {ops : List Op} {start : ℕ} (h : separable ops start = true)
    (xs : List (Op × ((ℕ → P → A) → P → A))) (hxs : ∀ x ∈ xs, x.1 ∈ ops ∧ Reads x.1 x.2) {p : P}
    {e e' : ℕ → P → A} (off : ∀ t, t ≠ start → e t = e' t) (at_p : e start p = e' start p) (t : ℕ) :
    run xs e t p = run xs e' t p :=
  certified_run (r := reach ops (ops.length + 1) [start]) h xs hxs off at_p t

private lemma true_mem (ok : Array Bool) (x : ℕ) :
    x ∈ (List.range ok.size).filter (fun i => ok.getD i false) ↔ ok.getD x false = true := by
  by_cases hx : x < ok.size <;> simp [hx]

/-- Every granted start belongs to the same closed set. In particular
    this does not assume that operations were supplied in DAG order. -/
theorem batch_certifies {ops : List Op} {size start : ℕ} (h : (batch size ops).getD start false = true) :
    ∃ r, certifies ops start r = true := by
  dsimp only [batch] at h
  generalize prune _ _ _ _ = ok at h
  split at h
  · rename_i hc
    refine ⟨(List.range ok.size).filter (fun i => ok.getD i false), ?_⟩
    simp only [closed, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true] at hc
    simp only [certifies, Bool.and_eq_true, List.contains_iff_mem, true_mem, List.all_eq_true,
      Bool.or_eq_true, Bool.not_eq_true', List.any_eq_false]
    refine ⟨h, fun o ho => ⟨?_, fun i hi => ?_⟩⟩
    · by_cases hw : ok.getD o.out false = true
      · exact Or.inr hw
      exact Or.inl fun i hi => Bool.not_eq_true _ |>.mpr ((hc o ho i hi).resolve_right (fun hs => hw hs.2))
    simp only [← Bool.not_eq_true, List.contains_iff_mem, true_mem]
    exact (hc o ho i hi).imp (Bool.not_eq_true _).mpr And.left
  · by_cases hs : start < size <;> simp [hs] at h

/-- Immediate locality of an operation read from the same wire. -/
theorem ownInputs_iff (o : Op) : ownInputs o = true ↔ ∀ i ∈ o.ins, i.2 = true := List.all_eq_true

/-- The same execution guarantee for the public batch as for one source. -/
theorem batch_agrees {ops : List Op} {size start : ℕ} (h : (batch size ops).getD start false = true)
    (xs : List (Op × ((ℕ → P → A) → P → A))) (hxs : ∀ x ∈ xs, x.1 ∈ ops ∧ Reads x.1 x.2) {p : P}
    {e e' : ℕ → P → A} (off : ∀ t, t ≠ start → e t = e' t) (at_p : e start p = e' start p) (t : ℕ) :
    run xs e t p = run xs e' t p := by
  obtain ⟨_, hr⟩ := batch_certifies h
  exact certified_run hr xs hxs off at_p t

/-! ### Witnesses -/

/-- The start `0` read at its own token by `1`, and `1` by the loss term `2`. -/
def chainOps : List Op := [⟨1, [(0, true)]⟩, ⟨2, [(1, true)]⟩]

/-- `2` sums `1` over the tokens (a statistic over them), flagged as such. -/
def mixingOps : List Op := [⟨1, [(0, true)]⟩, ⟨2, [(1, false)]⟩]

/-- Each op's execution on two tokens: `1` squares the start at each token; `2` copies `1` at each token in the
    chain, sums it over both tokens in the mixing graph. -/
def chainRun : List (Op × ((ℕ → Fin 2 → ℝ) → Fin 2 → ℝ)) :=
  [(⟨1, [(0, true)]⟩, fun e q => e 0 q ^ 2), (⟨2, [(1, true)]⟩, fun e q => e 1 q)]

def mixingRun : List (Op × ((ℕ → Fin 2 → ℝ) → Fin 2 → ℝ)) :=
  [(⟨1, [(0, true)]⟩, fun e q => e 0 q ^ 2), (⟨2, [(1, false)]⟩, fun e _ => e 1 0 + e 1 1)]

/-- `run_agrees`'s hypotheses hold on the chain, and its loss term at token `0` moves with the start at token `0`. -/
theorem chain_witness :
    separable chainOps 0 = true ∧ (∀ x ∈ chainRun, x.1 ∈ chainOps ∧ Reads x.1 x.2) ∧
    run chainRun (fun _ _ => 0) 2 0 ≠ run chainRun (fun t q => if t = 0 ∧ q = 0 then 1 else 0) 2 0 := by
  refine ⟨by decide, ?_, ?_⟩
  · simp only [chainRun, chainOps, List.mem_cons, List.not_mem_nil, or_false]
    rintro x (rfl | rfl) <;> refine ⟨by simp, fun e e' p he => ?_⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq, ↓reduceIte] at he
      simp [he]
    · simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq, ↓reduceIte] at he
      simp [he]
  · simp [run, chainRun]

/-- With the mixing op the decider refuses, the executions read as flagged, and the conclusion fails: the loss term at
    token `0` moves with the start at token `1` alone. -/
theorem mixing_witness :
    separable mixingOps 0 = false ∧ (∀ x ∈ mixingRun, x.1 ∈ mixingOps ∧ Reads x.1 x.2) ∧
    run mixingRun (fun _ _ => 0) 2 0 ≠ run mixingRun (fun t q => if t = 0 ∧ q = 1 then 1 else 0) 2 0 := by
  refine ⟨by decide, ?_, ?_⟩
  · simp only [mixingRun, mixingOps, List.mem_cons, List.not_mem_nil, or_false]
    rintro x (rfl | rfl) <;> refine ⟨by simp, fun e e' p he => ?_⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq, ↓reduceIte] at he
      simp [he]
    · simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq, Bool.false_eq_true, ↓reduceIte] at he
      simp [he]
  · simp [run, mixingRun]

end TensorEngine.Core.Separable
