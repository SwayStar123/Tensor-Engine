# P489: flip parity of a recurrence (a fixpoint law for the state)

Goal: extend a proved, executable flip-parity analysis to terms that contain a recurrence. Today the analysis gives a
recurrence's state and output the parity "mixed" in every key that any input is not fixed in. So a linear-attention or
delta-rule memory loses the oddness of its q, k and v. The wanted law: the state's parity is the least post-fixpoint,
over the finite parity lattice, of the body's parity transfer, starting from the initial state's parity (zero, since
the state starts at 0). The output's parity is read off the body at that fixpoint. State it precisely against an
execution semantics of the recurrence, and prove it sound. Give complete proofs, organised to formalise in
Lean 4/Mathlib on top of the definitions below. Where a claim is false, give a counterexample and the corrected
statement. No simulation counts as evidence.

## Setting (as formalised)

**Programs.** A primitive is a term (a DAG). Its scalar projection is a list of nodes in topological order: every
operand index is smaller than the node's own index. Each node has an op and operand indices.

```lean
inductive Op
  | input (slot : Nat) (r : Range)       -- op input `slot` (`r`: a value range, unused here)
  | param (slot : Nat) (fixed : Bool)    -- the op's parameter, slot = arity
  | const (q : Rat)
  | mask | epsilon | leaf                 -- fixed data (masks, ε, constants not given as a number)
  | sel (axis : Nat) | partialSel (axis : Nat)
  | relation (op : String) (i j left right : Nat)
  | co (fn : String)                      -- pointwise function: add, sub, mul, div, sq, abs, tanh, exp, ...
  | sharedMul
  | clamp (q : Rat)
  | red (how : String) (axes : List Nat) (localOnly singleton : Bool) (groups : Nat) (nonempty : Bool)
  | ein                                   -- einsum: sum over terms of the product of the operands' entries
  | patch | copy | cat | radix | stop | fold | alias   -- index moves
  | state                                 -- a recurrence's state slot (no operands)
  | loop                                  -- a recurrence (operands: [next, out])
  | unsupported

structure Node where
  op : Op
  args : List Nat := []
```

**Recurrences in the term.** A recurrence `Rec(args, state, at, next, out)` runs along a position axis of length T.
The state starts at zero. At each position t (in order, or in reverse order; this does not matter here) the body reads
the current state and each operand's slice at t, and gives the next state and the output at t. The executor is:

```
state ← zeros
for t in 0..T-1:
    env[state slot] ← state
    env[at slot j]  ← args[j] sliced at position t
    state ← value(next) in env
    outs[t] ← value(out) in env
result ← stack(outs) along the position axis
```

In the node list, the state slot is a node `.state` with no operands. Each per-position slot `at j` is a node `.alias`
with one operand, `args[j]` (the full operand outside the body). The recurrence itself is a node `.loop` with operands
`[next, out]`. The body is the set of nodes that depend on the state node or on an alias node; `next` and `out` are body
nodes. Body nodes are read only by other body nodes and by the loop node. The body may also read nodes outside it
(inputs, constants), which do not depend on t. The state node comes before every body node that reads it, and the loop
comes after `next` and `out`. There may be several recurrences in a program. Treat nesting (a recurrence inside a body)
only if it costs nothing extra; otherwise exclude it explicitly.

**Example: the delta rule** (with options `decay`, `beta`, `erase`). Operands q, k ∈ R^{dk}, v ∈ R^{dv}, β ∈ R,
decay ∈ R or R^{dk} per position. The state is S ∈ R^{dk×dv}. The body, as written in the term:

```
s       := state
s       := mul(decay, s)                      -- if decay
write   := mul(beta, k)                       -- else write := k
erased  := ein((dv), k, s)                    -- erased_j = Σ_i k_i s_ij          (if erase)
s       := sub(s, mul(write, erased))         -- s − write ⊗ erased              (if erase)
s       := add(s, mul(write, v))              -- s + write ⊗ v
out     := ein((dv), q, s)                    -- out_j = Σ_i q_i s_ij
next    := s
```

So S_t = (I − β_t k_t k_tᵀ) D_t S_{t−1} + β_t k_t v_tᵀ with D_t = diag(decay_t) and S_0 = 0, and the output at t is
S_tᵀ q_t (it reads the updated state). Without erase and decay this is linear attention. A diagonal linear scan,
h_t = a_t ⊙ h_{t−1} + b_t ⊙ x_t, y_t = c_t ⊙ h_t, is another instance.

**Keys and rows.** A source key is one random draw upstream (one weight matrix's initialisation, say). Flipping the key
replaces that draw by its negative, which is a symmetry of its law. The analysis is run once per key. It takes each op
input's parity in that key (the "row") and computes every node's parity. For example, if q, k, v are three projections
with independent weights, then in the key of k's weight the row is (q, k, v, β) = (even, odd, even, even or mixed).

**The parity lattice and its operations** (executable, copied verbatim):

```lean
inductive Par
  | zero
  | odd
  | even
  | mixed
  deriving DecidableEq, Inhabited

namespace Par

/-- Of a sum. -/
def merge : Par → Par → Par
  | zero, p => p
  | odd, zero => odd
  | even, zero => even
  | mixed, _ => mixed
  | odd, odd => odd
  | even, even => even
  | _, _ => mixed

/-- Of a product. -/
def mul : Par → Par → Par
  | zero, _ => zero
  | _, zero => zero
  | mixed, _ => mixed
  | _, mixed => mixed
  | odd, odd => even
  | even, even => even
  | _, _ => odd

/-- Of an even function vanishing at zero. -/
def square : Par → Par
  | odd => even
  | p => p

/-- Of a reciprocal: none claimed of a zero divisor's. -/
def inv : Par → Par
  | zero => mixed
  | p => p

/-- Even or zero: unchanged by the flip. -/
def fixed : Par → Bool
  | zero | even => true
  | _ => false

/-- An own-values key read through a sum or broadcast. -/
def blur : Par → Par
  | odd => mixed
  | p => p

end Par

def sums (ps : List Par) : Par := ps.foldr Par.merge .zero
def products (ps : List Par) : Par := ps.foldr Par.mul .even
def any (ps : List Par) : Par := if ps.all Par.fixed then .even else .mixed
```

The order is zero ⊑ odd ⊑ mixed and zero ⊑ even ⊑ mixed; `merge` is its join.

**Laws and forms.** Each node's kernel (`form`) has a law in its operands (`law`):

```lean
inductive Law
  | input (k : Nat) | zero | fixed | odd | product | quotient | square | any | whole | unknown

inductive Form
  | input (k : Nat) | const (q : Rat) | fixed | unknown | add | sub | mul | div | sq | abs
  | act (fn : String) | ein | sum | moves | step | whole | other

def form (n : Node) : Form :=
  let one := n.args.length == 1
  let two := n.args.length == 2
  match n.op with
  | .input k _ | .param k _ => .input k
  | .const q => .const q
  | .mask | .epsilon | .leaf | .relation .. => .fixed
  | .unsupported => .unknown
  | .co fn =>
    if two && fn == "add" then .add
    else if two && fn == "sub" then .sub
    else if two && fn == "mul" then .mul
    else if two && fn == "div" then .div
    else if one && fn == "sq" then .sq
    else if one && fn == "abs" then .abs
    else if one then .act fn
    else .other
  | .sharedMul => if two then .mul else .other
  | .ein => .ein
  | .red how .. => if one && (how == "sum" || how == "mean") then .sum else .other
  | .patch | .copy | .radix | .cat | .stop | .alias => .moves
  | .fold => .step
  | .state | .loop => .whole          -- today: the whole op's inputs, any function
  | .sel _ | .partialSel _ | .clamp _ => .other

def oddFns : List String := ["neg", "identity", "tanh", "sin", "sign"]

def law (n : Node) : Law × List Nat :=
  match form n with
  | .input k => (.input k, [])
  | .const q => (if q == 0 then .zero else .fixed, [])
  | .fixed => (.fixed, [])
  | .unknown => (.unknown, [])
  | .add | .sub | .sum | .moves => (.odd, n.args)
  | .mul | .ein => (.product, n.args)
  | .div => (.quotient, n.args)
  | .sq | .abs => (.square, n.args)
  | .act fn => (if oddFns.contains fn then .odd else .any, n.args)
  | .step => (.odd, n.args.take 1)
  | .whole => (.whole, [])
  | .other => (.any, n.args)
```

**Finiteness and absorption of zero.** In floating point, 0·∞ and 0/0 are NaN. So a zero operand is absorbed only
beside finite factors and a nonzero divisor:

```lean
/-- Finite whenever its operands are: not a quotient, a function other than the odd ones, a recurrence or an
    unread kernel. -/
def total (n : Node) : Bool :=
  match form n with
  | .div | .whole | .other | .unknown => false
  | .act fn => oddFns.contains fn
  | _ => true

def finite (ns : List Node) : Array Bool :=
  ns.foldl (fun f n => f.push (total n && (law n).2.all fun a => f[a]?.getD false)) #[]

structure Ctx where
  row : List Par              -- the inputs' parities, then the parameter's
  own : Bool                  -- the key flips one entry of the op's own values
  labels : Array (List Nat)
  flags : Array Nat
  fin : Array Bool            -- `finite` of the program's nodes

def at_ (st : Array Par) (a : Nat) : Par := st[a]?.getD .mixed

-- `spread c ... n a`: node n reads operand a through a sum over a growing feature axis or a broadcast; on an own-values
-- key the operand's odd is then read as mixed (`blur`). It only weakens, and is a fixed Boolean per (node, operand).
def operands (c : Ctx) (st : Array Par) (n : Node) : List Par :=
  (law n).2.map fun a => if c.own && spread c.labels c.flags st.size n a then (at_ st a).blur else at_ st a

def rule (c : Ctx) (st : Array Par) (n : Node) : Par :=
  let ps := operands c st n
  match (law n).1 with
  | .input k => c.row.getD k .mixed
  | .zero => .zero
  | .fixed => .even
  | .odd => sums ps
  | .product => products ps
  | .quotient => match ps with
    | [p, q] => p.mul q.inv
    | _ => .mixed
  | .square => match ps with
    | [p] => p.square
    | _ => .mixed
  | .any => any ps
  | .whole => any c.row
  | .unknown => .mixed

def wild (c : Ctx) (st : Array Par) (n : Node) : Bool :=
  let zero := fun a => at_ st a == .zero
  let unbounded := fun a => !(c.fin[a]?.getD false)
  match law n with
  | (.product, args) => args.any zero && args.any unbounded
  | (.quotient, args) => args.any zero && (args.any unbounded || (args.getLast?.map zero).getD false)
  | _ => false

def transfer (c : Ctx) (st : Array Par) (n : Node) : Par :=
  if wild c st n then .mixed else rule c st n

def facts (c : Ctx) (ns : List Node) : Array Par :=
  ns.foldl (fun st n => st.push (transfer c st n)) #[]

def output (c : Ctx) (ns : List Node) : Par := at_ (facts c ns) (ns.length - 1)
```

**Semantics and the proved theorem.** The proof runs the program twice: once as is, and once with the key flipped.
Each input's two values must relate as its row parity says. Every node computes its kernel in both runs with the same
index structure. Values are real (`Val := ℕ → ℝ`, entries by coordinate). Floating-point overflow is outside the model.

```lean
abbrev Val := ℕ → ℝ

def Holds : Par → Val → Val → Prop
  | .zero, u, v => u = 0 ∧ v = 0
  | .odd, u, v => v = -u
  | .even, u, v => v = u
  | .mixed, _, _ => True

structure Kernel where       -- the one-operand functions; the odd ones pinned
  act : String → ℝ → ℝ
  neg : act "neg" = fun t => -t
  identity : act "identity" = id
  tanh : act "tanh" = Real.tanh
  sin : act "sin" = Real.sin
  sign : act "sign" = Real.sign

/-- The index structure, shared by both runs: the entry operand j reads at coordinate (or einsum term) t (`p j t`),
    the terms a reduction or einsum adds at a coordinate, a reduction's scale, whether a move reads an operand at a
    coordinate (else zero) and which, and the function computed by a kernel the analysis does not open. -/
structure Shape where
  p : ℕ → ℕ → ℕ
  sum : ℕ → List ℕ
  c : ℝ
  keep : ℕ → Bool
  pick : ℕ → ℕ
  F : List Val → Val

def prodAt (p : ℕ → ℕ → ℕ) : ℕ → List Val → ℕ → ℝ
  | _, [], _ => 1
  | j, u :: us, t => u (p j t) * prodAt p (j + 1) us t

def opd (args : List ℕ) (w : ℕ → Val) (j : ℕ) : Val := (args.map w).getD j 0

def Run (K : Kernel) (s : Shape) (len : ℕ) (ins : ℕ → Val) (n : Node) (w : ℕ → Val) (out : Val) : Prop :=
  let u := opd n.args w
  match form n with
  | .input k => out = ins k
  | .const q => out = fun _ => (q : ℝ)
  | .fixed => out = s.F []
  | .unknown => True
  | .add => out = fun k => u 0 (s.p 0 k) + u 1 (s.p 1 k)
  | .sub => out = fun k => u 0 (s.p 0 k) - u 1 (s.p 1 k)
  | .mul => out = fun k => prodAt s.p 0 (n.args.map w) k
  | .div => (∀ k, u 1 (s.p 1 k) ≠ 0) ∧ out = fun k => u 0 (s.p 0 k) / u 1 (s.p 1 k)
  | .sq => out = fun k => u 0 (s.p 0 k) ^ 2
  | .abs => out = fun k => |u 0 (s.p 0 k)|
  | .act fn => out = fun k => K.act fn (u 0 (s.p 0 k))
  | .ein => out = fun k => ((s.sum k).map (prodAt s.p 0 (n.args.map w))).sum
  | .sum => out = fun k => s.c * ((s.sum k).map (u 0)).sum
  | .moves => out = fun k => if s.keep k then u (s.pick k) (s.p (s.pick k) k) else 0
  | .step => out = fun k => u 0 (s.p 0 k)
  | .whole => out = s.F ((List.range len).map ins)
  | .other => out = s.F (n.args.map w)

def Exec (K : Kernel) (len : ℕ) (inp : ℕ → Val × Val) (x y : ℕ → Val) (i : ℕ) (n : Node) : Prop :=
  ∃ s, Run K s len (fun k => (inp k).1) n x (x i) ∧ Run K s len (fun k => (inp k).2) n y (y i)

def Executes (K : Kernel) (c : Ctx) (inp : ℕ → Val × Val) (ns : List Node) (x y : ℕ → Val) : Prop :=
  ∀ left n right, ns = left ++ n :: right → Exec K c.row.length inp x y left.length n

/-- Node i's two values obey law l in the values of operands args. -/
def Obeys (len : ℕ) (inp : ℕ → Val × Val) (x y : ℕ → Val) (i : ℕ) (l : Law) (args : List ℕ) : Prop :=
  match l with
  | .input k => x i = (inp k).1 ∧ y i = (inp k).2
  | .zero => x i = 0 ∧ y i = 0
  | .fixed => y i = x i
  | .odd => ∃ F : List Val → Val, (∀ us, F (us.map (-·)) = -F us) ∧
      x i = F (args.map x) ∧ y i = F (args.map y)
  | .product => ∃ F : List Val → Val,
      (∀ us (cs : List ℝ), cs.length = us.length → F (List.zipWith (· • ·) cs us) = cs.prod • F us) ∧
      (∀ us, (0 : Val) ∈ us → F us = 0) ∧ x i = F (args.map x) ∧ y i = F (args.map y)
  | .quotient => match args with
    | [a, b] => ∃ F : Val → Val → Val, (∀ u v, F (-u) v = -F u v) ∧ (∀ u v, F u (-v) = -F u v) ∧
        (∀ v, F 0 v = 0) ∧ x i = F (x a) (x b) ∧ y i = F (y a) (y b)
    | _ => True
  | .square => match args with
    | [a] => ∃ F : Val → Val, (∀ u, F (-u) = F u) ∧ F 0 = 0 ∧ x i = F (x a) ∧ y i = F (y a)
    | _ => True
  | .any => ∃ F : List Val → Val, x i = F (args.map x) ∧ y i = F (args.map y)
  | .whole => ∃ G : List Val → Val, x i = G ((List.range len).map fun k => (inp k).1) ∧
      y i = G ((List.range len).map fun k => (inp k).2)
  | .unknown => True

def Models (st : Array Par) (x y : ℕ → Val) : Prop := ∀ i, Holds (at_ st i) (x i) (y i)
```

Proved, with no sorry (statements verbatim):

```lean
/-- The law table is the kernels'. -/
theorem law_sound (K : Kernel) {s : Shape} {len : ℕ} {inp : ℕ → Val × Val} {x y : ℕ → Val} {i : ℕ} {n : Node}
    (hx : Run K s len (fun k => (inp k).1) n x (x i)) (hy : Run K s len (fun k => (inp k).2) n y (y i)) :
    Obeys len inp x y i (law n).1 (law n).2

theorem rule_sound {c : Ctx} {inp : ℕ → Val × Val} {x y : ℕ → Val} {st : Array Par} {n : Node}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2) (model : Models st x y)
    (exec : Obeys c.row.length inp x y st.size (law n).1 (law n).2) :
    Holds (rule c st n) (x st.size) (y st.size)

theorem facts_sound {K : Kernel} {c : Ctx} {inp : ℕ → Val × Val} {ns : List Node} {x y : ℕ → Val}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2) (h : Executes K c inp ns x y) :
    Models (facts c ns) x y

theorem output_sound {K : Kernel} {c : Ctx} {inp : ℕ → Val × Val} {ns : List Node} {x y : ℕ → Val}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2) (h : Executes K c inp ns x y) :
    Holds (output c ns) (x (ns.length - 1)) (y (ns.length - 1))
```

The real-valued proofs never use `wild` or `fin`: they only weaken. `wild` exists for floating point, where a zero
beside an infinity is not a zero. Today `.state` and `.loop` are `.whole`, so `total` is false for both. A state
reading zero therefore makes every product with it `wild`, even after the state's parity is fixed.

## What has been tried

- **The current rule.** `.state` and `.loop` read `any c.row`. This is sound, since the recurrence is some function of
  the op's inputs, but it is mixed in every key in which any input is odd. The delta rule keeps a hand-written law
  instead: the output's parity is the product of q's, k's and v's parities, times the generic parity of the gates
  (β, decay), which is even where all gates are even and mixed otherwise. The goal is to derive this law, or correct it.
- **A sketch of the fixpoint.** Treat the state node as an extra input of parity p. Run `transfer` over the body. Read
  T(p), the parity of `next`, and iterate p ← p ⊔ T(p) from p = zero. A hand run on the delta rule (with erase, no
  decay, β even) in the key of k gives: S₁ = zero ⊔ (odd·even) = odd; then erased = k·S is even, write·erased is odd,
  and S − odd + odd stays odd. So the state is odd and out = q·S is odd. This run already needs
  `fin(state) = true`, or the first pass makes `ein(k, S=0)` wild. It also needs the product law to count k twice
  (odd·odd = even), not to call the state "mixed". Neither step has been checked against a semantics.
- **Non-monotone pieces.** `inv` sends zero to mixed but odd to odd. `wild` sends a zero operand to mixed but an odd one
  to its rule's value. So T need not be monotone. A plain iteration p ← T(p) can also alternate between odd and even.
  For example, S_t = a_t ⊙ S_{t−1} + b_t with a odd and b zero is a monotone T with T(odd) = even and T(even) = odd.
  Started at odd, it alternates. That is why the sketch joins with the previous iterate.

## Questions

(R1) **Semantics.** Give an execution semantics of a program with recurrences, in the style of `Run`/`Exec`/`Executes`,
that matches the executor above. Suggested shape: per-step node values x_t, y_t for t < T. Non-body nodes are
constant in t. The state node at step t holds σ_t, with σ_0 = 0 and σ_{t+1} = (value of `next` at step t). An alias
node at step t is a move from its operand, with a t-dependent `Shape`. The loop node is a move that reads `out` at
the step its coordinate's position names. The index structures may depend on t but are shared by the two runs. Say
exactly how the state's shape is fixed (one `Val` for all steps), and how `reverse` and T = 0 are covered.

(R2) **The law.** Define the analysis executably, on the same `Par`, `transfer` and node list, in a form that compiles
to a short Lean function:
- for each recurrence, the state's parity P is the least element of {p | zero ⊑ p and T(p) ⊑ p}, or else the result of
  the inflationary iteration from zero, whichever you can prove sound and terminating;
- T(p) is the parity of `next` given by `facts` with the state read as p, other nodes as before;
- the loop's parity is the parity of `out` in the pass with the state at P;
- several recurrences in one program are handled in node order.

Say how `fin` of the state and of the loop is decided. The natural rule is a greatest fixpoint: assume the state
finite, require `next` finite. Give the precise meaning of `fin` in a model where kernels may overflow (values in
ℝ ∪ {±∞, NaN}, each `total` kernel finite on finite operands), and prove that rule sound by induction on t. Or show it
is wrong.

(R3) **Soundness theorem.** State and prove: if each input's two values relate as its row parity says, and every node
runs its kernel in both runs (R1), then for every T, every step t ≤ T and every recurrence:
- Holds(P, σ_t, σ′_t);
- the body's nodes satisfy `Models` at step t;
- the loop's output and the program's output satisfy Holds with their computed parities.

In particular, if P is odd in a key, flipping that key's draw negates every state and the output, for every t. Reuse
`facts_sound`/`output_sound` per step if possible: the body at step t is an ordinary program run whose inputs are the
slices and σ_t. Prove the facts this needs:
- `Holds` is monotone in ⊑ (zero ⇒ odd, zero ⇒ even, anything ⇒ mixed);
- `merge` is the join.

(R4) **Monotonicity and termination.**
- Is T monotone in p? Check `merge`, `mul`, `products`, `square`, `any`, `blur`, and say what `inv` and `wild` break.
- Does soundness need monotonicity, or only that P is a post-fixpoint above zero? Does "least" need it?
- If T is not monotone, is the inflationary iterate still the least post-fixpoint? If not, give a program where the
  two differ, and say which the engine should compute.
- Bound the number of body passes: the lattice has height 2, so p changes at most twice, plus one confirming pass.
  With several state slots, or nested recurrences, give the bound for the product lattice.
- Can `inv`/`wild` be made monotone without losing soundness or precision on programs without recurrences?

(R5) **Zero.** The state starts at exactly zero, and a product with it absorbs only beside finite factors. Show
precisely where the proof uses the initial zero and where it uses finiteness. Is starting the iteration at zero (not
at the row's join) sound? Give an example where starting at even or odd would lose precision. Give one where a body
keeps the state at zero forever (P = zero), and check that the loop then reads zero soundly.

(R6) **Repeated factors.** In S − (βk)(kᵀS), k appears twice. Confirm that `products` (signs multiply, so odd·odd =
even) gives the right parity, and that "mixed" is not needed. Then the converse: is there a body built from these laws
where the fixpoint gives odd or even but the true state is neither, at some t? If so, the sketch is unsound; find the
broken step.

(R7) **The delta rule worked out.** Use the body above, with and without erase, decay and β. In one key, give
(q, k, v, β, decay) each parity in {zero, odd, even, mixed}. Compute P and the output's parity for:
- every row where q, k and v are in {odd, even} and β, decay are in {even, odd, mixed};
- the rows where v or k is zero.

Compare with the hand-written law. List every row where they differ, and say which one is right, with the true
symmetry of S_t (for example: S_t's monomials are v·k^{2m+1}·β^{m+1}·decay^j). Do the same for the diagonal scan
h_t = a_t ⊙ h_{t−1} + b_t ⊙ x_t, y_t = c_t ⊙ h_t.

Also handle the own-values key. Here the key flips one entry of the op's own input, and q, k and v may all come from
it. Say whether `blur` on the einsums over the growing dk axis loses anything the hand law keeps. If the hand law is
stronger, say whether that strength is sound.

## What counts as an answer

- Precise definitions (R1, R2) and the theorem (R3), with complete proofs. Organise them so they formalise in Lean 4 /
  Mathlib on the definitions above: name each lemma, state it in Lean-like syntax, and say which existing lemma it
  reuses.
- For R4–R6: a proof or a counterexample program (nodes, row and the two runs' values) for each claim. Where the
  claim fails, give the corrected statement.
- For R7: the tables, and the derivation of each entry from the law. Hand-checked algebra only, no simulation.
