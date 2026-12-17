# P490 — Flip parity of a recurrence

The fixpoint construction is sound, with three qualifications.

1. **For the existing `transfer`, use the inflationary iteration.** A least post-fixpoint need not exist. Even when it exists, the inflationary iteration need not find it.
2. **The state and the output have separate parity laws.** An odd state does not imply an odd output. The output must be analysed at the state invariant.
3. **The greatest-fixpoint rule for finiteness is sound under a finite-on-finite kernel contract.** That contract requires additional justification for actual floating-point arithmetic.

The delta rule admits a particularly simple closed form. In particular, without erase, an odd β can preserve a definite parity that the hand-written law discards.

I give the definitions and proofs below in a form intended for Lean 4/Mathlib. These are mathematical proofs with Lean-like definitions and lemma interfaces, using the supplied proved theorems. They have not been machine-checked in this workspace.

---

# 1. Notation and the main result

Write

\[
Z=\mathrm{zero},\qquad O=\mathrm{odd},\qquad
E=\mathrm{even},\qquad M=\mathrm{mixed}.
\]

Write \(p\sqcup q\) for `Par.merge p q`, and \(pq\) for `Par.mul p q`.

For a recurrence, let

\[
N(p)=\text{the parity of `next` with state parity }p,
\]

\[
U(p)=\text{the parity of `out` in that same pass}.
\]

I use \(N\) for the body's state transfer to distinguish it from the execution length \(T\).

Define

\[
\begin{aligned}
p_0&=Z,\\
p_{i+1}&=p_i\sqcup N(p_i).
\end{aligned}
\]

Then the proposed executable law is

\[
\boxed{P=p_2,\qquad L=U(P).}
\tag{1}
\]

Here \(P\) is the invariant for the state, and \(L\) is the parity of the stacked loop result.

The main result will be

\[
\boxed{
\begin{aligned}
&N(P)\sqsubseteq P,\\
&\forall t\le T,\quad \operatorname{Holds}(P,\sigma_t,\sigma'_t),\\
&\forall t<T,\quad \operatorname{Holds}(L,u_t,u'_t),\\
&\operatorname{Holds}(L,\operatorname{stack}(u),
                            \operatorname{stack}(u')).
\end{aligned}}
\tag{2}
\]

In addition, every body node obeys its computed parity at every executed body step, and every public node obeys its computed parity.

When \(N\) is monotone, \(P\) is the least post-fixpoint, using the direction \(N(P)\sqsubseteq P\) stipulated in the question. In that case \(N(P)=P\).

The result holds for every execution length, including zero.

---

# 2. R1 — Execution semantics

## 2.1. Binding and scoping information

Retain the binding information of the original `Rec` term when lowering to the node list. For the analysis itself, the following four indices suffice.

```lean
structure Block where
  state : Nat
  next  : Nat
  out   : Nat
  close : Nat
```

For the semantics, also retain the private-node ownership, the alias bindings, the position length, and the coordinate layouts.

A suitable interface is

```lean
structure Layout (T : Nat) where
  order : Fin T ≃ Fin T
  slice : Nat → Fin T → Nat → Nat
  loc   : Nat → Option (Fin T × Nat)

structure RecDesc where
  block   : Block
  slots   : List (Nat × Nat)   -- (alias index, operand index)
  length  : Nat
  layout  : Layout length
```

There is an ownership map

```lean
owner : Nat → Option Nat
```

where `none` denotes a public node, and `some r` denotes a node private to recurrence \(r\).

The additional data are useful because the bare opcode list need not uniquely determine which moves are recurrence bindings, or the position layout of a stack.

### Well-formedness

Let `WF ns rs owner` include the following conditions.

1. All indices are in range and every operand precedes its user.
2. Each `.state` is the state of exactly one block, has no operands, and is private to that block.
3. Each `.loop` is public, closes exactly one block, and has the specified arguments `[next, out]`.
4. The roots `next` and `out` are private to the block and precede its close. They may coincide.
5. Each designated alias is a private `.alias [a]`, where \(a\) is the specified public operand.
6. Public ordinary nodes read only public nodes.
7. Private ordinary nodes read only public nodes and nodes private to their own block.
8. The program result is public.
9. The state and `next` use the same tensor coordinate type and encoding.

Take the block descriptors in increasing order of `close`.

Private dependence stops at a loop boundary. A public node consuming a previous loop reads its stacked result.

These conditions allow multiple recurrences, shared public subexpressions and interleaved node indices.

I exclude nested recurrences. The proof below does not require the body nodes of a recurrence to occupy a contiguous interval.

## 2.2. State shape

For each recurrence fix a single state coordinate encoding for the entire execution.

In terms of the supplied

```lean
abbrev Val := Nat → Real
```

use a single `Val` space for all its states, including the initial state and the value of `next`.

In particular, the transition equation is literally

```lean
σ (t + 1) = X t.val r.next
```

with the appropriate conversions between `Fin T` and `Nat`.

There is no implicit reindexing of the state between steps.

For a physical tensor with finitely many nonempty coordinates, one can represent it by a fixed enumeration of its coordinates from `Nat`, repeating valid coordinates after the end. This is compatible with the supplied total-function semantics of constants and pointwise functions. Require the coordinate maps of the executor to respect that representation.

The proofs only use the resulting equations on `Val`. An implementation using typed finite coordinate spaces admits the same proof by function extensionality on those spaces.

The empty stack is represented by the zero `Val`.

## 2.3. Reverse order and stacking

Let

\[
\rho:\mathrm{Fin}\ T\simeq\mathrm{Fin}\ T
\]

give the physical position visited at iteration \(t\).

For forward order, \(\rho(t)=t\). For reverse order,

\[
\rho(t)=T-1-t.
\]

Reversal is an involution on `Fin T`, so it is an equivalence.

For an alias \(i\) bound to public operand \(a\), require

\[
X_t(i)(k)=x(a)(\operatorname{slice}(i,\rho(t),k)),
\tag{3}
\]

and the corresponding equation for \(Y_t,y\).

This is an ordinary `.moves` execution with the shared shape

```lean
keep := fun _ => true
pick := fun _ => 0
p    := fun _ k => layout.slice i (layout.order t) k
```

and one operand.

The output stack uses a coordinate decoder. At a stacked coordinate \(k\), `loc k` specifies its physical position and its within-slice coordinate.

```lean
def stackAt {T : Nat} (ρ : Fin T ≃ Fin T)
    (loc : Nat → Option (Fin T × Nat))
    (u : Fin T → Val) : Val :=
  fun k =>
    match loc k with
    | none => 0
    | some (j, a) => u (ρ.symm j) a
```

Require that `loc` decodes the physical stack layout, with `none` permitted for zero-filled padding.

The loop is thus a move over the *family* of step outputs.

For \(T=0\), there is no `Fin T` element. Consequently, `loc` must always return `none`. Both stacks are zero.

## 2.4. Paired execution predicate

Use public environments

```lean
x y : Nat → Val
```

and, separately for each block,

```lean
σ σ' : Nat → Val
X Y  : Fin T → Nat → Val
```

The states are relevant through time \(T\). The body environments exist only for times strictly below \(T\).

Extend a block's step environments to all node indices as follows.

* At public indices they equal `x` and `y`.
* At private indices of the block they contain its step values.
* At private indices of other blocks they are zero.

The last convention is harmless by scoping and will simplify the use of `Models`.

Define

```lean
ExecutesRec K c inp ns rs owner tr
```

to be the conjunction of the following conditions, with `tr` packaging the environments, states and layout data.

For every public ordinary node \(i\),

```lean
Exec K c.row.length inp x y i ns[i]
```

For each block \(r\),

```lean
σ 0 = 0
σ' 0 = 0
```

and for every `t : Fin T`,

```lean
X t r.state = σ t.val
Y t r.state = σ' t.val

σ  (t.val + 1) = X t r.next
σ' (t.val + 1) = Y t r.next
```

For every private ordinary node \(i\) of this block,

```lean
Exec K c.row.length inp (X t) (Y t) i ns[i]
```

together with the slice equations (3) for the designated aliases.

Finally,

```lean
x r.close =
  stackAt ρ loc (fun t => X t r.out)

y r.close =
  stackAt ρ loc (fun t => Y t r.out)
```

The two ordinary kernel executions at a given node and step must share their `Shape`, as required by `Exec`. The shape may vary with the iteration number.

Neither `.state` nor `.loop` has an additional `.whole` execution obligation.

### An important detail about the two roots

Both roots are evaluated in the same environment.

If `out` directly reads the state node, it reads the old state. If it reads the expression for `next`, it reads the updated state.

This distinction accounts exactly for the delta-rule body in the question.

## 2.5. Equivalence with the executor

**Lemma `trace_iff_executor`.** Under `WF` and the specified layouts, `ExecutesRec` describes the two synchronized executions of the given recurrence executor.

**Proof.**

Starting from the executor, record all public values and each state just before the corresponding iteration. Record the final state separately. Record the body values computed in each iteration.

The initialization gives the two zero equations. The environment assignments give the state and alias equations. Evaluation in topological order supplies the `Exec` witnesses. Assignment of `next` gives the successor equations.

The coordinate at physical position \(j\) was written at iteration \(\rho^{-1}(j)\), which gives exactly `stackAt`.

Conversely, evaluate public nodes in topological order. When reaching a close, all public operands in the dependency cones of its roots are already available.

Initialize its state using the recorded zero. Suppose the executor's state agrees with the recorded state at iteration \(t\). The slice equations give the required alias values. Traversing the private dependency cones in order, the recorded ordinary kernel executions are legal because all their operands have already been supplied. Thus the recorded roots are valid body results. The successor equation gives agreement at iteration \(t+1\).

Induction establishes all the recorded states and outputs. The stack equation then gives the recorded public loop result. Continue through the remaining public nodes.

For `.unknown`, this is a relational equivalence, exactly as in the supplied `Run`. No determinism assumption about `.unknown` has been introduced. ∎

---

# 3. R3 — Basic parity lemmas

These lemmas can be proved independently of recurrence syntax.

## 3.1. The order and join

A convenient implementation of the order is

```lean
def Par.Le (p q : Par) : Prop :=
  p.merge q = q

infix:50 " ⊑ " => Par.Le
```

Equivalently, encode the lattice by subsets of a two-element set.

\[
\begin{array}{c|c}
p & B(p)\\ \hline
Z&\varnothing\\
O&\{-\}\\
E&\{+\}\\
M&\{-,+\}
\end{array}
\]

This encoding describes the abstract lattice operations. In particular, it does not assert that an arbitrary concrete `mixed` pair differs by a sign.

**Lemma `merge_bits`.**

\[
B(p\sqcup q)=B(p)\cup B(q).
\]

**Proof.** The zero cases give the empty-set identity. The two equal singleton cases give the same singleton. Different singletons give their union. A mixed argument gives the full set. These are exactly the defining equations of `merge`. ∎

Consequently,

\[
p\sqsubseteq q\quad\Longleftrightarrow\quad B(p)\subseteq B(q).
\]

The following lemmas follow immediately, or by finite case splits using `decide`.

```lean
theorem le_refl (p : Par) : p ⊑ p

theorem le_trans {p q r : Par} :
    p ⊑ q → q ⊑ r → p ⊑ r

theorem le_antisymm {p q : Par} :
    p ⊑ q → q ⊑ p → p = q

theorem zero_le (p : Par) : .zero ⊑ p

theorem le_mixed (p : Par) : p ⊑ .mixed

theorem le_merge_left (p q : Par) :
    p ⊑ p.merge q

theorem le_merge_right (p q : Par) :
    q ⊑ p.merge q

theorem merge_le_iff {p q r : Par} :
    p.merge q ⊑ r ↔ p ⊑ r ∧ q ⊑ r
```

The last three establish that `merge` is the join.

We will also use

```lean
theorem merge_eq_left_iff {p q : Par} :
    p.merge q = p ↔ q ⊑ p
```

which follows from the join property and antisymmetry.

## 3.2. Monotonicity of `Holds`

**Lemma `holds_mono`.**

```lean
theorem holds_mono {p q : Par} {u v : Val}
    (hpq : p ⊑ q) (h : Holds p u v) :
    Holds q u v
```

**Proof.**

The reflexive cases are immediate. Every pair satisfies `mixed`.

The only remaining strict comparisons are \(Z\sqsubseteq O\) and \(Z\sqsubseteq E\).

From `Holds .zero u v` obtain \(u=v=0\). Then

\[
v=0=-0=-u
\]

and

\[
v=0=u.
\]

These are the required conclusions. ∎

A direct Lean proof is by cases on `p` and `q`, simplifying `Par.Le`, `Par.merge`, and `Holds`, then substituting the zero equalities.

**Corollary `holds_zero_pair`.**

```lean
theorem holds_zero_pair (p : Par) :
    Holds p (0 : Val) 0
```

Apply `holds_mono (zero_le p)` to the two reflexive zero equations.

## 3.3. Moves and stacking

**Lemma `holds_stackAt`.**

```lean
theorem holds_stackAt {T : Nat}
    {p : Par} {u v : Fin T → Val}
    (ρ : Fin T ≃ Fin T)
    (loc : Nat → Option (Fin T × Nat))
    (h : ∀ t, Holds p (u t) (v t)) :
    Holds p (stackAt ρ loc u) (stackAt ρ loc v)
```

**Proof.**

Case split on \(p\).

* For \(Z\), both families consist of zero functions. At any coordinate, `none` returns zero, and `some (j,a)` reads a zero entry. Function extensionality proves both zero equalities.
* For \(O\), use function extensionality at coordinate \(k\). In the `none` case, the equality is \(0=-0\). In the `some (j,a)` case, apply the equality from \(h(\rho^{-1}j)\) at coordinate \(a\).
* For \(E\), the same argument uses equality instead of negation.
* For \(M\), the result is `True`.

This proof includes \(T=0\). ∎

The corresponding lemma for a slice is the single-family-index version of the same argument.

---

# 4. R2 — Executable analysis with several recurrences

There is a convenient implementation that preserves the original indices and reuses `transfer` literally.

That matters because `spread` receives `st.size`. Extracting a body into a newly numbered list without translating the associated metadata could change the computed result.

## 4.1. A scan with state overrides

Use a generic scan, shared by parity and finiteness analysis.

```lean
def readD {α : Type} (d : α) (st : Array α) (i : Nat) : α :=
  st[i]?.getD d

def put {α : Type} (env : Nat → α) (i : Nat) (v : α) :
    Nat → α :=
  fun j => if j = i then v else env j

def scan {α : Type} (d : α)
    (ordinary : Array α → Node → α)
    (states : Nat → α) (ns : List Node) : Array α :=
  ns.foldl (fun st n =>
    let v :=
      match n.op with
      | .state => states st.size
      | .loop  => readD d st (n.args.getD 1 st.size)
      | _      => ordinary st n
    st.push v) #[]
```

For an ordinary node this is the existing fold.

For a state it reads the supplied invariant.

For a loop it reads its second operand, the body's output fact. This is justified by `holds_stackAt`.

Well-formedness ensures that the fallback for a malformed loop is never used.

## 4.2. The state solver

```lean
def choosePar (N : Par → Par) : Par :=
  let p₁ := Par.merge .zero (N .zero)
  let p₂ := Par.merge p₁ (N p₁)
  p₂
```

The following generic driver visits blocks in closing order.

```lean
def solveStates {α : Type}
    (d init : α)
    (ordinary : Array α → Node → α)
    (choose : (α → α) → α)
    (ns : List Node) (rs : List Block) : Nat → α :=
  rs.foldl (fun env r =>
    let N := fun p =>
      let st := scan d ordinary (put env r.state p) ns
      readD d st r.next
    put env r.state (choose N))
    (fun _ => init)
```

Define the parity analysis by

```lean
def parStates (c : Ctx) (ns : List Node) (rs : List Block) :=
  solveStates Par.mixed Par.zero
    (transfer c) choosePar ns rs

def factsRec (c : Ctx) (ns : List Node)
    (rs : List Block) : Array Par :=
  scan Par.mixed (transfer c) (parStates c ns rs) ns

def outputRec (c : Ctx) (ns : List Node)
    (rs : List Block) : Par :=
  at_ (factsRec c ns rs) (ns.length - 1)
```

Here `c.fin` is the extended finiteness analysis specified in Section 6.

The full-list scans make the implementation particularly short. An optimized implementation can scan just the relevant dependency cones using the original indices and cached public facts.

No change to `rule`, `wild`, `operands`, or `transfer` is required.

## 4.3. Independence of unsolved blocks

The solver temporarily assigns arbitrary initial values to unsolved state slots. We must show that these cannot affect a block being solved.

**Lemma `scan_congr_upto_close`.**

Suppose two state environments agree at the state indices of every block whose close is at most \(r.\mathrm{close}\).

Their scans agree on every public node before \(r.\mathrm{close}\) and every private node before that close belonging to a block with close at most \(r.\mathrm{close}\).

In particular, they agree at \(r.\mathrm{next}\) and \(r.\mathrm{out}\).

**Proof.**

Proceed by strong induction on node index \(i<r.\mathrm{close}\), for nodes in the stated set.

* A relevant state reads equal environment entries.
* A relevant private ordinary node reads only public nodes or earlier private nodes of the same block.
* A public ordinary node reads only earlier public nodes.
* A public loop before the current close reads its output root, which is an earlier private node of a block already in the relevant set.

In each ordinary case the operand facts are equal by induction.

The scan sizes at this index are both \(i\). Thus the `spread` tests agree. The contexts, finiteness flags, and node are the same. Both `rule` and `wild` therefore agree.

The loop case follows from equality of its output fact. ∎

The corresponding statement for the Boolean scan has the same proof.

**Corollary `solved_state_stable`.** Once the driver has solved a block, subsequently assigning other blocks' states does not change its transfer as a function of its own candidate state parity.

Indeed, later updates concern strictly later closing blocks, so the preceding lemma applies for every candidate.

Thus, writing \(e_*\) for the final environment, we can unambiguously define

\[
\begin{aligned}
A_r(p)&=\operatorname{scan}(
 M,\operatorname{transfer}(c),e_*[r.\mathrm{state}:=p],ns),\\
N_r(p)&=A_r(p)[r.\mathrm{next}],\\
U_r(p)&=A_r(p)[r.\mathrm{out}].
\end{aligned}
\]

Then the result of the driver satisfies

\[
e_*(r.\mathrm{state})=\operatorname{choosePar}(N_r).
\tag{4}
\]

The final scan gives \(U_r(P_r)\) at its close.

This also proves that the implementation computes exactly the intended ordinary body analysis with the state read as an extra abstract input.

---

# 5. R4 — Monotonicity, fixpoints and termination

## 5.1. The monotone operations

The following are the relevant Lean interfaces.

```lean
theorem merge_mono {p p' q q' : Par}
    (hp : p ⊑ p') (hq : q ⊑ q') :
    p.merge q ⊑ p'.merge q'

theorem mul_mono {p p' q q' : Par}
    (hp : p ⊑ p') (hq : q ⊑ q') :
    p.mul q ⊑ p'.mul q'

theorem square_mono {p q : Par} (h : p ⊑ q) :
    p.square ⊑ q.square

theorem blur_mono {p q : Par} (h : p ⊑ q) :
    p.blur ⊑ q.blur

theorem le_blur (p : Par) :
    p ⊑ p.blur
```

**Proof of `merge_mono`.** Use `merge_le_iff`, `le_merge_left`, `le_merge_right` and transitivity. Equivalently, use monotonicity of set union. ∎

**Proof of `mul_mono`.** Under the two-bit representation of Section 3,

\[
B(pq)=\{ab:a\in B(p),\ b\in B(q)\},
\]

where \(+\) and \(-\) multiply as signs.

The defining equations of `mul` give exactly this operation, including absorption of the empty set.

If each of the two factor sets increases, its pointwise product can only increase. ∎

This also proves associativity, commutativity, the identity \(E\), absorption by \(Z\), and distributivity over `merge`.

**Proof of `square_mono`.** The nontrivial covering relations of the lattice are

\[
Z\sqsubseteq O,\quad Z\sqsubseteq E,\quad
O\sqsubseteq M,\quad E\sqsubseteq M.
\]

Their images under `square` are respectively

\[
Z\sqsubseteq E,\quad Z\sqsubseteq E,\quad
E\sqsubseteq M,\quad E\sqsubseteq M.
\]

All hold. ∎

**Proof of `blur_mono` and `le_blur`.** The same four comparisons map under `blur` to

\[
Z\sqsubseteq M,\quad Z\sqsubseteq E,\quad
M\sqsubseteq M,\quad E\sqsubseteq M.
\]

Also `blur` only changes \(O\), sending it to \(M\). ∎

For lists, define pointwise comparison using `List.Forall₂ Par.Le`.

```lean
theorem sums_mono {ps qs : List Par}
    (h : List.Forall₂ Par.Le ps qs) :
    sums ps ⊑ sums qs

theorem products_mono {ps qs : List Par}
    (h : List.Forall₂ Par.Le ps qs) :
    products ps ⊑ products qs
```

Both follow by induction on `h`. The empty cases are reflexivity. The cons cases use `merge_mono` and `mul_mono` respectively.

Finally,

```lean
theorem fixed_downward {p q : Par}
    (h : p ⊑ q) (hq : q.fixed = true) :
    p.fixed = true

theorem any_mono {ps qs : List Par}
    (h : List.Forall₂ Par.Le ps qs) :
    any ps ⊑ any qs
```

**Proof.**

`fixed` is true exactly on the lower set \(\{Z,E\}\), proving `fixed_downward`.

If all entries of the larger list are fixed, `fixed_downward` makes every entry of the smaller list fixed. Both results of `any` are \(E\).

Otherwise the larger result is \(M\), which bounds every parity. ∎

All these finite scalar lemmas can alternatively be proved by complete constructor case splits.

## 5.2. What breaks monotonicity

### Reciprocal

The comparison \(Z\sqsubseteq O\) gives

\[
\operatorname{inv}(Z)=M,\qquad
\operatorname{inv}(O)=O.
\]

But \(M\not\sqsubseteq O\).

Thus `inv` is not monotone.

The syntactic body

```text
0  const 1
1  state
2  div [0,1]
3  loop [2,2]
```

illustrates the problem on its abstract transfer.

There is a semantic qualification. The first concrete step divides by zero, so this particular body has no positive-length execution under the supplied real `Run`. It is an example of abstract nonmonotonicity, not an executable real counterexample to soundness.

Indeed, for a body admitting a real first step from zero, the state zero pair satisfies every candidate parity \(p\). Once ordinary body soundness is established, a divisor inferred to be \(Z\) at any such candidate would contradict the nonzero-divisor premise of that first execution.

The `wild` guard supplies genuine executable counterexamples.

### `wild`

Fix a product with one finite-uncertified operand of parity \(E\), and let the other operand have parity \(p\).

With the specified guard,

\[
p=Z\quad\Longrightarrow\quad \operatorname{transfer}=M,
\]

whereas

\[
p=O\quad\Longrightarrow\quad \operatorname{transfer}=O.
\]

The finiteness flags have not changed. The change comes from the disappearance of the certified zero operand.

Likewise, an uncertified nonzero divisor can cause a quotient with zero numerator to be `wild`, while a numerator of parity \(O\) permits an odd result.

Thus a fixed `c.fin` does not restore monotonicity.

## 5.3. Termination without monotonicity

Define

```lean
def inflate (N : Par → Par) (p : Par) : Par :=
  p.merge (N p)

def rank : Par → Nat
  | .zero => 0
  | .odd | .even => 1
  | .mixed => 2
```

The basic lemmas are

```lean
theorem le_inflate (N : Par → Par) (p : Par) :
    p ⊑ inflate N p

theorem inflate_eq_iff (N : Par → Par) (p : Par) :
    inflate N p = p ↔ N p ⊑ p

theorem rank_strict {p q : Par}
    (h : p ⊑ q) (hne : p ≠ q) :
    rank p < rank q
```

The first follows from `le_merge_left`, the second from `merge_eq_left_iff`, and the third by the four strict covering relations and \(Z\sqsubset M\).

**Theorem `choosePar_post`.**

```lean
theorem choosePar_post (N : Par → Par) :
    N (choosePar N) ⊑ choosePar N
```

**Proof.**

Let \(p_0=Z\), \(p_1=\operatorname{inflate}(N,p_0)\), and \(p_2=\operatorname{inflate}(N,p_1)\).

If \(p_1=p_0\), then \(p_0\) is stable by `inflate_eq_iff`, so \(p_2=p_0\) and the claim holds.

Otherwise, if \(p_2=p_1\), apply `inflate_eq_iff` at \(p_1\).

The remaining case has two strict increases

\[
p_0\sqsubset p_1\sqsubset p_2.
\]

By `rank_strict`, \(p_2\) has rank at least two. The unique such element is \(M\). Every parity is below \(M\), so \(N(p_2)\sqsubseteq p_2\).

These cases are exhaustive. ∎

In particular, the analysis needs at most

* two passes to determine \(P\),
* one pass at \(P\) to obtain the final body facts and \(U(P)\).

An implementation that checks stabilization can often finish earlier.

**No monotonicity assumption occurs in this proof.**

## 5.4. Leastness in the monotone case

```lean
def ParMonotone (N : Par → Par) : Prop :=
  ∀ ⦃p q⦄, p ⊑ q → N p ⊑ N q
```

**Theorem `choosePar_least`.**

```lean
theorem choosePar_least {N : Par → Par}
    (hm : ParMonotone N)
    {q : Par} (hq : N q ⊑ q) :
    choosePar N ⊑ q
```

**Proof.**

Initially \(p_0=Z\sqsubseteq q\).

If \(p_i\sqsubseteq q\), monotonicity gives

\[
N(p_i)\sqsubseteq N(q)\sqsubseteq q.
\]

By `merge_le_iff`,

\[
p_{i+1}=p_i\sqcup N(p_i)\sqsubseteq q.
\]

Apply this twice. ∎

**Corollary `choosePar_fixed`.**

```lean
theorem choosePar_fixed {N : Par → Par}
    (hm : ParMonotone N) :
    N (choosePar N) = choosePar N
```

**Proof.**

Write \(P=\operatorname{choosePar}(N)\).

We have \(N(P)\sqsubseteq P\) by `choosePar_post`.

Applying monotonicity,

\[
N(N(P))\sqsubseteq N(P).
\]

Thus \(N(P)\) is itself a post-fixpoint. By leastness, \(P\sqsubseteq N(P)\). Antisymmetry gives equality. ∎

For a monotone transfer, the unjoined iteration starting at the bottom is also ascending. The alternating example in the question starts at an interior element, which is why it does not contradict this fact.

## 5.5. An executable counterexample where the iteration misses the least post-fixpoint

Take scalar values, no blur, one odd input and the following program.

```text
0   const 1
1   div [0,0]          -- g = 1, fin(g) = false
2   input 0            -- parity O
3   alias [2]          -- b
4   state              -- S
5   mul [1,4]          -- g*S
6   add [5,3]          -- g*S + b
7   loop [6,6]
```

The numerical value of \(g\) is exactly one. Its finiteness flag is false because `.div` is not total according to the supplied table.

Even assuming the state finite, node 5 has false finiteness, and so does `next`. The greatest-fixpoint rule below therefore gives a false state flag.

The parity transfer is

| Candidate \(p\) | `mul [1,4]` | \(N(p)\) |
|---|---|---|
| \(Z\) | \(M\), by `wild` | \(M\) |
| \(O\) | \(O\) | \(O\) |
| \(E\) | \(E\) | \(M\) |
| \(M\) | \(M\) | \(M\) |

Thus

\[
\{p:N(p)\sqsubseteq p\}=\{O,M\}.
\]

The least post-fixpoint is \(O\), whereas the joined iteration gives

\[
Z\longrightarrow M\longrightarrow M.
\]

This is a real executable program.

For example, the two input sequences can be

\[
(2,3),\qquad(-2,-3).
\]

The corresponding state sequences, including initialization, are

\[
(0,2,5),\qquad(0,-2,-5).
\]

Both divisions have nonzero divisor one. The true state is odd.

The loss of precision is entirely attributable to `wild` on the initial abstract pass.

## 5.6. An executable counterexample where no least post-fixpoint exists

Use the closely related program

```text
0   const 1
1   div [0,0]
2   state
3   mul [1,2]
4   loop [3,3]
```

Again \(g=1\) and its finiteness flag is false.

The transfer satisfies

\[
N(Z)=M,\quad N(O)=O,\quad N(E)=E,\quad N(M)=M.
\]

Its post-fixpoints are exactly

\[
\{O,E,M\}.
\]

There is no least member. Any element below both \(O\) and \(E\) must be \(Z\), which is not a post-fixpoint.

Both concrete executions have state zero at all times because

\[
\sigma_0=0,\qquad \sigma_{t+1}=1\cdot\sigma_t.
\]

The loop result is zero as well.

This example also shows the distinction between the least true semantic invariant and the least invariant recognized by a particular abstract transfer.

### Which solver should the engine use?

For the existing general `transfer`, I recommend (1) as the minimal implementation change. It has a uniform bound, needs no search and admits the soundness proof below.

A more precise alternative is to enumerate the four candidates.

* If \(Z\) is admitted, choose \(Z\).
* Otherwise test \(O\) and \(E\).
* If exactly one is admitted, it is least.
* If neither is admitted, \(M\) is least.
* If both are admitted, there is no least post-fixpoint.

In the last case either admitted sign is a sound invariant. One can even combine their concrete conclusions, since simultaneous oddness and evenness over the reals imply zero. That refinement requires a separate proof and does not turn \(Z\) into a post-fixpoint of the original transfer.

For a real-only analysis, there is a cleaner monotone solution in Section 5.8.

## 5.7. Several state slots

For \(m\) simultaneous state slots use the product lattice

\[
\mathrm{Par}^m
\]

with componentwise order and join.

Define the rank

\[
R(p)=\sum_{j=1}^m\operatorname{rank}(p_j).
\]

A strict componentwise increase increases \(R\) by at least one, and

\[
0\le R(p)\le 2m.
\]

Therefore an inflationary iteration has at most \(2m\) strict changes. A confirming pass gives the bound

\[
\boxed{2m+1\text{ body passes}.}
\]

This argument needs no monotonicity.

For separately solved single-state recurrences, the corresponding bound is three passes per recurrence over its relevant body. The simple driver in Section 4 uses two full scans per recurrence and one shared final scan.

The product-lattice bound also applies to a simultaneous abstract system arising from nested recurrences if that system has been defined and proved sound. It does not by itself supply the execution semantics of nesting or justify a recursive inner solver being invoked only \(2m+1\) times. Nesting is outside the present theorem.

## 5.8. Restoring monotonicity

There are three distinct requirements to consider.

### A. Real-valued `Run`

For the supplied real semantics, replace `inv` by

```lean
def invReal : Par → Par
  | .zero => .zero
  | p => p
```

and omit `wild` from the real-valued analysis.

The resulting inverse transfer is the identity on `Par`, hence monotone.

**Lemma `quotient_real_zero_divisor_case`.**

If the denominator has parity \(Z\), then the real quotient execution premise is impossible.

**Proof.** `Holds .zero` makes both denominator functions zero, contradicting the nonzero-divisor premise of `Run`. ∎

One can also establish the result directly at the `Obeys` layer. Its second oddness equation yields

\[
F(u,0)=F(u,-0)=-F(u,0),
\]

so \(F(u,0)=0\) over the reals.

For all other denominator parities, `invReal` agrees with `inv`.

The real transfer therefore remains sound. Every elementary operation is now monotone. Induction over the ordinary body scan proves that \(N\) is monotone in the state parity.

Moreover, this change can only strengthen facts in a non-recurrent real program.

To prove that statement, let \(f_{\mathrm{real}}\) be the modified ordinary transfer and \(f_{\mathrm{old}}\) the original one. At identical operand facts,

\[
f_{\mathrm{real}}\sqsubseteq f_{\mathrm{old}}.
\]

This follows because removal of `wild` removes a weakening, and `invReal Z = Z` is below `inv Z = M`.

Suppose the modified facts on a prefix are below the old facts. Monotonicity of the modified transfer gives

\[
f_{\mathrm{real}}(\mathrm{newPrefix})
\sqsubseteq
f_{\mathrm{real}}(\mathrm{oldPrefix})
\sqsubseteq
f_{\mathrm{old}}(\mathrm{oldPrefix}).
\]

Induction proves the claim.

This supplies a genuinely least-fixpoint solution in the real model without losing precision on ordinary programs.

### B. Keeping the exceptional-value interpretation

Suppose a monotone replacement for reciprocal must preserve the old precision at \(O\) and \(E\). Then necessarily

\[
f(Z)\sqsubseteq f(O)\sqsubseteq O,
\qquad
f(Z)\sqsubseteq f(E)\sqsubseteq E.
\]

Thus \(f(Z)=Z\).

That cannot describe a potentially nonzero infinity or NaN produced by reciprocal of zero.

The same obstruction applies to `wild`. For a finite-uncertified even factor, preserving the old results at \(O\) and \(E\) forces the product transfer at \(Z\) to return \(Z\). An actual zero times infinity can yield NaN.

Consequently, with the original four-element domain, preserving both exceptional-value conservatism and all the old sign precision in a globally monotone transfer is impossible.

A richer domain can track definedness, nonzeroness, finiteness or exceptional outcomes separately.

### C. Preserving the existing DAG analysis exactly

One may leave the ordinary DAG analysis untouched and use a monotone majorant solely for the state transfer.

Define

\[
N^\uparrow(p)=\bigsqcup_{q\sqsubseteq p} N(q).
\]

Then

\[
N(p)\sqsubseteq N^\uparrow(p),
\]

and \(N^\uparrow\) is monotone because the indexing set grows with \(p\).

Any post-fixpoint of \(N^\uparrow\) is a post-fixpoint of \(N\).

This preserves the existing analysis on programs without recurrences, although it can lose recurrence precision. In particular it cannot repair the initial `wild` loss in Section 5.5.

---

# 6. R2 and R5 — Finiteness and zero absorption

## 6.1. Boolean invariant for a state

Interpret the flags in the truth order

\[
\mathrm{false}\le\mathrm{true}.
\]

A true flag certifies that every coordinate of the node's value is finite in every admitted execution. A false flag makes no assertion.

Use the existing ordinary finiteness transfer.

```lean
def finStep (st : Array Bool) (n : Node) : Bool :=
  total n &&
    (law n).2.all (fun a => readD false st a)

def chooseFin (F : Bool → Bool) : Bool :=
  F true

def finStates (ns : List Node) (rs : List Block) :=
  solveStates false true finStep chooseFin ns rs

def finiteRec (ns : List Node) (rs : List Block) : Array Bool :=
  scan false finStep (finStates ns rs) ns
```

Then construct the context used in the parity analysis by

```lean
let c' := { c with fin := finiteRec ns rs }
```

For each block, \(F(b)\) is the computed finiteness of `next` when the state is assigned flag \(b\).

The loop flag is the finiteness of `out` in the final pass.

### Why `F true` is the greatest fixpoint

**Lemma `finStep_mono`.** Ordinary finiteness transfer is monotone in its operand flags.

**Proof.** A true conjunction remains true when any false operand flag is replaced by true. The constant `total n` is unchanged. ∎

By induction over the scan, \(F\) is monotone.

**Lemma `chooseFin_greatest`.**

```lean
theorem chooseFin_greatest
    {F : Bool → Bool}
    (hm : Monotone F) :
    F (chooseFin F) = chooseFin F ∧
    ∀ b, b ≤ F b → b ≤ chooseFin F
```

**Proof.**

If \(F(\mathrm{true})=\mathrm{true}\), then `true` is a fixed point and is greatest.

Otherwise \(F(\mathrm{true})=\mathrm{false}\). Since `false ≤ true`, monotonicity gives

\[
F(\mathrm{false})\le F(\mathrm{true})=\mathrm{false}.
\]

Hence \(F(\mathrm{false})=\mathrm{false}\).

The only possible \(b\) satisfying \(b\le F(b)\) is now false. ∎

Notice the direction of the certification condition. Assigning a true state flag is justified when that assumption implies a true successor flag.

## 6.2. Precise exceptional-value model

Let

\[
\mathbb X=\mathbb R\cup\{-\infty,+\infty,\mathrm{NaN}\}.
\]

Use values

```lean
abbrev XVal := Nat → XReal

def AllFinite (u : XVal) : Prop :=
  ∀ k, IsFinite (u k)

def FinHolds (b : Bool) (u : XVal) : Prop :=
  b = true → AllFinite u
```

For the paired theorem require this separately for both runs.

Use an execution predicate analogous to Section 2 over this value type. Its required local contract is the following.

```lean
theorem total_kernel_finite
    (hexec : XExecNode ...)
    (ht : total n = true)
    (hargs : ∀ a ∈ (law n).2, AllFinite (w a)) :
    AllFinite out
```

This includes finite input and parameter values whenever their source nodes are marked total. It also includes finite constants and fixed data. For `.step`, it concerns exactly the operand covered by its law.

The state is initialized with finite zeros.

The slice and stack maps select existing entries or supply a finite zero.

No hypothesis is made about the output of a node whose `total` flag is false.

## 6.3. Proof of the finiteness invariant

**Lemma `fin_ordinary_sound`.**

```lean
theorem fin_ordinary_sound
    (hmodel : ∀ i, FinHolds (readD false st i) (w i))
    (hexec : XExecNode ...)
    (h : finStep st n = true) :
    AllFinite out
```

**Proof.**

Unfold `finStep`. A true result gives `total n = true` and true flags at every argument in `(law n).2`.

Apply `hmodel` to those arguments, then apply `total_kernel_finite`. ∎

**Theorem `finiteRec_sound`.**

For every public node, a true computed flag implies a finite value in each execution. For every block, a true state flag implies finite states at every \(t\le T\). True body flags imply finite values at every \(t<T\).

**Proof.**

Proceed in public node order, as in the parity proof below.

For an ordinary public node, use `fin_ordinary_sound`.

At a block, let \(b=F(\mathrm{true})\).

If \(b=\mathrm{false}\), the state flag imposes no obligation. Body nodes with true flags can still be proved finite by topological induction using the vacuous state `FinHolds false` premise.

Suppose \(b=\mathrm{true}\).

* Base. Both initial states are zero, hence finite.
* Step. Suppose both current states are finite. Supply those facts at the state node. The public operands already satisfy their certificates. The alias moves preserve finiteness. Topological induction using `fin_ordinary_sound` establishes the true body flags at this step.

  By `chooseFin_greatest`, \(F(b)=b=\mathrm{true}\). In particular `next` is certified finite. The transition equations give finiteness of the next states.

Induction proves finiteness through time \(T\).

In either case, the body proof supplies finiteness of each `out` whenever its flag is true. Each coordinate of the stacked result is either zero or an entry of such an output. This proves the loop flag.

Continue through subsequent public nodes. ∎

### Corollary for the examples

In the delta rule and diagonal scan, suppose the operand inputs are finite-certified and the indicated additions, multiplications and einsums are finite-on-finite.

Assume the state finite. Every body node is then finite by a direct topological induction. In particular `next` is finite. Thus the greatest-fixpoint state flag is true.

The loop flag is also true.

This removes precisely the spurious first-pass `wild` problem identified in the question.

## 6.4. What fails for unrestricted floating point

The supplied `total` table alone is insufficient to establish the local contract for actual arithmetic with overflow.

For example, let \(H\) be the largest finite positive floating-point value. Consider

```text
0  input 0       -- H
1  const 2
2  mul [0,1]
```

All three flags are true under the supplied table. In a rounding mode where \(2H\) overflows to positive infinity, node 2 is not finite.

Adding

```text
3  const 0
4  mul [3,2]
```

makes node 4 compute NaN from \(0\cdot\infty\). The incorrect finiteness flag would allow zero absorption.

There is an additional division issue even when both operands are finite.

```text
0  const 0
1  input 0        -- parity E, concrete value 0 in both runs
2  div [0,1]
```

The certified operand parities are \(Z,E\).

* Both finiteness flags are true.
* The denominator's parity is not \(Z\).
* The supplied `wild` is false.
* The supplied rule returns \(Z\).

Floating-point evaluation of \(0/0\) produces NaN.

Parity \(E\) does not certify a nonzero divisor.

Thus the precise conclusion is as follows.

* The greatest-fixpoint proof for *finiteness* is valid under the stated finite-on-finite contract.
* Actual floating-point implementations must justify that contract, for example with range certificates or conservative `total` flags.
* A floating-point zero-quotient rule additionally requires a nonzero-divisor certificate.
* A full floating-point parity theorem would also require appropriate local symmetry laws for exceptional values and rounding.

The real-valued theorem needs none of these extra assumptions because `Run` already excludes zero divisors and the values are real.

---

# 7. R3 — The soundness theorem

This section proves soundness of the existing `transfer` with the recurrence extension.

## 7.1. Local soundness of the existing transfer

The supplied `rule_sound` is exactly the local theorem needed for the induction.

**Lemma `transfer_sound`.**

```lean
theorem transfer_sound
    {K : Kernel} {c : Ctx}
    {inp : Nat → Val × Val}
    {x y : Nat → Val}
    {st : Array Par} {n : Node}
    (hin : ∀ k,
      Holds (c.row.getD k .mixed) (inp k).1 (inp k).2)
    (hm : Models st x y)
    (he : Exec K c.row.length inp x y st.size n) :
    Holds (transfer c st n) (x st.size) (y st.size)
```

**Proof.**

Obtain the common shape and both `Run` witnesses from `he`.

Apply `law_sound`, obtaining

```lean
Obeys c.row.length inp x y st.size (law n).1 (law n).2
```

Apply `rule_sound hin hm` to this result.

If `wild c st n` is false, `transfer` equals `rule`, giving the conclusion.

If it is true, `transfer` is `.mixed`, whose `Holds` proposition is `True`. ∎

The structure of the Lean proof is

```lean
by
  obtain ⟨s, hx, hy⟩ := he
  have hLaw := law_sound K hx hy
  have hRule := rule_sound hin hm hLaw
  unfold transfer
  split
  · trivial
  · exact hRule
```

In particular neither `finiteRec_sound` nor the interpretation of `c.fin` is needed for this real theorem.

## 7.2. Prefix bookkeeping

For fixed context and final state environment, let \(A_i\) be the result of scanning `ns.take i`.

The following elementary lemmas are used.

```lean
theorem scan_size :
    (scan d ordinary states ns).size = ns.length

theorem scan_append_one :
    scan d ordinary states (left ++ [n]) =
      let st := scan d ordinary states left
      st.push (scanValue d ordinary states st n)

theorem scan_prefix_get
    (hj : j < i) (hi : i ≤ ns.length) :
    readD d (scan d ordinary states (ns.take i)) j =
    readD d (scan d ordinary states ns) j
```

**Proof.**

The first follows by induction on the fold, since each node pushes exactly once.

The second is `List.foldl_append` specialized to a singleton.

For the third, decompose the list into its prefix and suffix. The prefix gives the same accumulated array in both folds. Every subsequent push preserves entries strictly below the old size, by the array lookup lemma for `push`. Induct over the suffix. ∎

We also need the immediate `Models` extension lemma.

```lean
theorem models_push {st : Array Par}
    {x y : Nat → Val} {p : Par}
    (hm : Models st x y)
    (hp : Holds p (x st.size) (y st.size)) :
    Models (st.push p) x y
```

**Proof.**

For arbitrary \(i\), split into \(i<st.size\), \(i=st.size\), and \(st.size<i\).

The first case uses the old lookup and `hm`. The second uses `hp`. The third uses the out-of-bounds default `.mixed`. ∎

These are the same prefix facts used in an ordinary `facts_sound` proof.

## 7.3. Conditional body execution lemma

Let \(A=\operatorname{factsRec}(c,ns,rs)\), and let \(P_r\) be its state fact.

For the proof, fix a block \(r\) and a valid step \(t\). Suppose

\[
\operatorname{Holds}(P_r,\sigma_t,\sigma'_t).
\tag{5}
\]

Suppose also that all public facts preceding the close are already established.

**Lemma `body_prefix_sound`.**

```lean
theorem body_prefix_sound
    (hwf : WF ns rs owner)
    (hin : InputHolds c inp)
    (hex : ExecutesRec K c inp ns rs owner tr)
    (hpub : ∀ i, i < r.close → Public i →
      Holds (at_ A i) (x i) (y i))
    (hs : Holds P (σ t.val) (σ' t.val)) :
    Models
      (scan Par.mixed (transfer c) states (ns.take r.close))
      (X t) (Y t)
```

Here `states` denotes the solved state environment and \(P=\mathrm{states}(r.\mathrm{state})\).

**Proof.**

Induct on the prefix length \(i\le r.\mathrm{close}\).

The empty array models every pair of environments since every lookup defaults to \(M\).

For the induction step, suppose the current prefix models \(X_t,Y_t\).

Consider node \(i\).

**Public node.** Its step values equal its public values by the extension convention. Its parity equals its final array fact by `scan_prefix_get`. Apply `hpub`.

**State of the current block.** Its abstract fact is \(P\). Its concrete values are the current states. Apply (5).

**Ordinary private node of the current block.** The execution predicate supplies its `Exec` witness at step \(t\). The induction hypothesis is precisely the `Models` premise of `transfer_sound`. Since the prefix size is \(i\), that lemma proves the required new fact.

This includes aliases, which have the stipulated shared move shapes.

**Private node of another block.** Both extended environments are zero at this index. Apply `holds_zero_pair` to its computed parity.

In every case `models_push` extends the induction hypothesis. ∎

The proof uses the existing local soundness results in the same way as `facts_sound`. It avoids having to rewrite the body as a new program with translated indices and an enlarged input row.

**Corollary `body_roots_sound`.**

Under the same premises,

\[
\operatorname{Holds}(N_r(P), X_t(r.\mathrm{next}),Y_t(r.\mathrm{next})),
\tag{6}
\]

and

\[
\operatorname{Holds}(U_r(P), X_t(r.\mathrm{out}),Y_t(r.\mathrm{out})).
\tag{7}
\]

**Proof.** Apply `body_prefix_sound` at the two root indices, use their bounds, `scan_prefix_get`, and the definitions of \(N_r,U_r\). ∎

## 7.4. The state invariant

It is useful to state the induction independently of the solver.

**Theorem `state_invariant_of_post`.**

```lean
theorem state_invariant_of_post
    (hzero : .zero ⊑ P)
    (hpost : N P ⊑ P)
    (hinit : σ 0 = 0 ∧ σ' 0 = 0)
    (hstep : ∀ t : Fin T,
      Holds P (σ t.val) (σ' t.val) →
      Holds (N P) (σ (t.val + 1)) (σ' (t.val + 1))) :
    ∀ t, t ≤ T → Holds P (σ t) (σ' t)
```

**Proof.**

Induct on \(t\).

At \(t=0\), the two initialization equations establish

\[
\operatorname{Holds}(Z,\sigma_0,\sigma'_0).
\]

Apply `holds_mono hzero`.

Suppose \(t+1\le T\). Then \(t<T\), so \(t\) determines a valid `Fin T` index.

By the induction hypothesis,

\[
\operatorname{Holds}(P,\sigma_t,\sigma'_t).
\]

Apply `hstep`, obtaining

\[
\operatorname{Holds}(N(P),\sigma_{t+1},\sigma'_{t+1}).
\]

Apply `holds_mono hpost`. ∎

For the actual recurrence, `hstep` is exactly (6) after rewriting by the two transition equations.

Since `zero_le P` and `choosePar_post N` establish the other order hypotheses, this proves the desired state invariant.

**This induction is the reason soundness needs only a post-fixpoint.** It never compares \(N(p)\) and \(N(q)\) for distinct candidate parities.

## 7.5. Loop soundness

**Theorem `loop_sound_of_post`.**

Under the premises of `body_prefix_sound` for a block and the state invariant,

```lean
theorem loop_sound_of_post :
    Holds (U P) (x r.close) (y r.close)
```

**Proof.**

Take any \(t:\mathrm{Fin}\ T\).

The state invariant yields the state premise at time \(t\).

Apply (7) to conclude

\[
\operatorname{Holds}(U(P),X_t(r.\mathrm{out}),Y_t(r.\mathrm{out})).
\]

This holds for every step. Apply `holds_stackAt` and rewrite using the two stack equations. ∎

## 7.6. Whole-program theorem

Package the conclusions, for example, as

```lean
structure RecModels
    (A : Array Par) (tr : Trace ...) : Prop where

  public :
    ∀ i, Public i →
      Holds (at_ A i) (tr.x i) (tr.y i)

  state :
    ∀ r, ∀ t, t ≤ length r →
      Holds (at_ A (state r))
        (tr.σ r t) (tr.σ' r t)

  body :
    ∀ r, ∀ t : Fin (length r),
      Models A (tr.X r t) (tr.Y r t)
```

The full `Models` conclusion in `body` uses the extension convention for foreign private nodes.

**Theorem `factsRec_sound`.**

```lean
theorem factsRec_sound
    {K : Kernel} {c : Ctx}
    {inp : Nat → Val × Val}
    {ns : List Node} {rs : List Block}
    (hwf : WF ns rs owner)
    (hin : ∀ k,
      Holds (c.row.getD k .mixed) (inp k).1 (inp k).2)
    (hex : ExecutesRec K c inp ns rs owner tr) :
    RecModels (factsRec c ns rs) tr
```

**Proof.**

First establish the public facts by strong induction on public node index.

For a public ordinary node \(i\), form the prefix scanned up to \(i\). Its earlier public entries satisfy their facts by induction. Set all private environment entries to zero. Each of those entries satisfies its fact by `holds_zero_pair`.

The public node reads only public operands. Its `Exec` witness therefore remains valid with this zero extension. More explicitly, `Run` depends on the operand environment through `n.args.map w`, except for kernels ignoring that environment. Equality on `n.args` suffices by case analysis on `form`.

Apply `transfer_sound` and `scan_prefix_get` to get the public fact at \(i\).

For a public loop \(i=r.\mathrm{close}\), all earlier public facts are available by induction.

By `solved_state_stable` and `choosePar_post`,

\[
N_r(P_r)\sqsubseteq P_r.
\]

Apply `body_roots_sound` conditionally on the state invariant. Theorem `state_invariant_of_post` then establishes that invariant through time \(T_r\).

Apply `loop_sound_of_post`. This gives the public loop fact.

This completes the public induction and establishes the state invariants for every block.

Finally, for any block and step, repeat the proof of `body_prefix_sound` over the entire node list. All public facts are now available. The current state invariant holds. Foreign private nodes have the zero extension. Each current private ordinary node has its step execution.

The same `models_push` induction yields `Models` for the full array at this step. ∎

**Corollary `outputRec_sound`.**

```lean
theorem outputRec_sound
    (hwf : WF ns rs owner)
    (hin : InputHolds c inp)
    (hex : ExecutesRec K c inp ns rs owner tr)
    (hlast : Public (ns.length - 1)) :
    Holds (outputRec c ns rs)
      (tr.x (ns.length - 1))
      (tr.y (ns.length - 1))
```

Apply the `public` field of `factsRec_sound`.

For a nonempty program, `hlast` is part of the specified well-formedness.

## 7.7. Two necessary corrections to the requested formulation

### Body facts are only for \(t<T\)

The final state \(\sigma_T\) exists, but there is no body execution at iteration \(T\).

For \(T=0\), for example, an alias has no step value at all.

If one were to extend its value arbitrarily to a fictitious terminal step, one could assign both runs the value one to an alias whose parity is odd. The execution predicate would still hold, but the claimed terminal body fact would fail.

The correct bounds are

\[
\begin{array}{c|c}
\text{state invariant}&0\le t\le T\\
\text{body facts}&0\le t<T\\
\text{stacked result}&\text{once, after the loop}
\end{array}
\]

### Odd state does not imply odd output

Consider

```text
0  input 0            -- O
1  alias [0]
2  state
3  add [2,1]          -- next
4  sq [3]             -- out
5  loop [3,4]
```

The body transfer is

\[
N(p)=p\sqcup O.
\]

Therefore \(P=O\).

But

\[
U(P)=\operatorname{square}(O)=E.
\]

On the paired inputs

\[
(1,2),\qquad(-1,-2),
\]

the state sequences are

\[
(0,1,3),\qquad(0,-1,-3),
\]

while both output sequences equal

\[
(1,9).
\]

The correct statement is that \(P=O\) negates every state. Odd output follows when \(U(P)=O\), or when another proved relation implies that conclusion.

---

# 8. R5 — Starting at zero

## 8.1. Exactly where zero is used

The semantic proof uses initial zero at one specific point:

\[
\sigma_0=\sigma'_0=0
\quad\Longrightarrow\quad
\operatorname{Holds}(Z,\sigma_0,\sigma'_0).
\]

Since \(Z\sqsubseteq P\) for every \(P\), this establishes the invariant's base case.

The solver uses zero as the most precise available initial fact. It has no reason to begin with the row's join.

For a different initial state with known parity \(I\), the general rule would be

\[
p_0=I,\qquad p_{i+1}=p_i\sqcup N(p_i),
\]

with the invariant obligations

\[
I\sqsubseteq P,\qquad N(P)\sqsubseteq P.
\]

Starting at zero is justified specifically by the zero initialization.

## 8.2. Exactly where finiteness is used

For real `Run`, the state induction uses no finiteness flags. A zero real times any real is zero.

For the exceptional-value interpretation, finiteness is needed locally at a product whenever zero absorption is used.

For example,

\[
0\cdot k=0
\]

requires that \(k\) be an admissible finite factor under the exceptional-value contract.

The Boolean state invariant supplies this fact for state-dependent products whenever its flag is true.

The distinction is important. Initial zero supplies a parity fact. Finiteness supplies permission to use particular arithmetic propagation rules in a model containing exceptional values.

## 8.3. Starting at even loses precision

Use

```text
0  input 0            -- O
1  alias [0]
2  state
3  add [2,1]
4  loop [3,3]
```

Then

\[
N(p)=p\sqcup O.
\]

Starting at zero,

\[
Z\longrightarrow O\longrightarrow O.
\]

Starting at even,

\[
E\longrightarrow M\longrightarrow M.
\]

The executions on \((2,3)\) and \((-2,-3)\) have states

\[
(0,2,5),\qquad(0,-2,-5).
\]

The stronger answer \(O\) is sound.

## 8.4. Starting at odd loses precision

Use the same node list with an even input row.

Then

\[
N(p)=p\sqcup E.
\]

Starting at zero gives \(E\), whereas starting at odd gives \(M\).

On the paired inputs \((2,3)\) and \((2,3)\), both state sequences are \((0,2,5)\).

## 8.5. A forever-zero state

Consider

```text
0  input 0            -- O
1  alias [0]
2  state
3  mul [1,2]
4  loop [3,3]
```

Assume the input and state are finite-certified, as established by the greatest-fixpoint rule.

The transfer is

\[
N(p)=Op.
\]

Consequently,

\[
N(Z)=Z,\quad N(O)=E,\quad N(E)=O,\quad N(M)=M.
\]

The joined iteration from zero stabilizes immediately at \(Z\).

For every input sequence,

\[
\sigma_0=0,\qquad \sigma_{t+1}=a_t\sigma_t=0.
\]

For the paired inputs \((2,3)\) and \((-2,-3)\), both state sequences and both output sequences are zero.

Since `out = next`, the loop output parity is \(Z\).

This example also explains the alternating iteration mentioned in the question. Plain iteration starting at \(O\) alternates between \(O\) and \(E\). Starting at the actual initial parity \(Z\) remains at \(Z\).

A zero state alone still does not force every possible loop output to be zero. Replacing `out` by the alias in this example would give an odd output and the same forever-zero state.

---

# 9. R6 — Repeated factors

For signs \(p,q\in\{E,O\}\), put

\[
s(E)=1,\qquad s(O)=-1.
\]

From the definition of `mul`,

\[
s(pq)=s(p)s(q).
\]

**Lemma `products_sign`.**

For a list \(p_1,\ldots,p_n\) of signs,

\[
s(\operatorname{products}[p_1,\ldots,p_n])
=\prod_{j=1}^n s(p_j).
\]

**Proof.** Induct on the list. The empty product corresponds to \(E\). The cons case applies the two-factor identity. ∎

The product law provided in `Obeys` justifies this even when the operands are correlated or identical.

Suppose \(u'_j=c_ju_j\), with each \(c_j\in\{-1,1\}\). The `Obeys.product` equation gives

\[
F(u'_1,\ldots,u'_n)
=\left(\prod_j c_j\right)F(u_1,\ldots,u_n).
\]

There is no distinctness premise on the arguments.

In particular, the same operand can occur at two positions of the operand list. Its sign multiplier then occurs twice in the product.

For the erase expression, write

\[
k'=s_k k,\qquad
S'=s_S S,\qquad
\beta'=s_\beta\beta.
\]

Then

\[
(k')^\top S'
=s_ks_S\,k^\top S,
\]

and

\[
(\beta'k')((k')^\top S')
=s_\beta s_k^2s_S\,(\beta k)(k^\top S)
=s_\beta s_S\,(\beta k)(k^\top S).
\]

Thus if β is even, the entire erase contribution has exactly the state's sign, including when \(k\) is odd.

In the lattice computation,

\[
(BK)(KP)=B(KK)P=BP
\]

whenever \(K\) is a sign.

This is why a repeated odd \(k\) does not require `mixed`.

For \(K=M\), however, \(KK=M\) in this abstraction. A pair of arbitrary values related by `mixed` need not have equal squares.

For example, \(k=1\), \(k'=2\) gives \(k^2=1\) and \((k')^2=4\).

### Can the analysis give a false definite state parity?

Under the premises of `factsRec_sound`, no.

Suppose \(P=O\). The state theorem gives, for every \(t\le T\),

\[
\sigma'_t=-\sigma_t.
\]

Thus the state cannot fail oddness at any time.

The \(P=E\) case is identical with equality.

This is a direct consequence of the post-fixpoint induction. It holds for arbitrary compositions of the supplied laws, including nonmonotone transfers.

A counterexample would necessarily violate a premise such as the common shape, the input `Holds` facts, the real kernel execution relation, the state assignment, or the post-fixpoint condition.

---

# 10. R7 — Delta rule

I first compute the exact tables for the ordinary, unblurred analysis, with the recurrence's supplied operands finite-certified.

These are precisely the flags obtained when the listed operands are ordinary finite inputs and the body consists of the displayed total operations.

Write the five input parities as

\[
Q,\ K,\ V,\ B,\ D
\]

for query, key, value, β and decay.

For an omitted β or decay, use \(B=E\) or \(D=E\), respectively, in the parity formulas. The omitted factor is concretely one.

An omitted gate is different from a gate of parity \(Z\).

All calculations below are algebraic consequences of `merge` and `mul`.

## 10.1. Deriving the state transfer

Given candidate state parity \(p\), the code computes the following facts.

| Expression | Parity |
|---|---|
| Initial state read | \(p\) |
| Decayed state | \(Dp\) |
| `write` | \(BK\) |
| `erased` | \(KDp\) |
| `write ⊗ erased` | \(BK^2Dp\) |
| State after erase | \(Dp\sqcup BK^2Dp\) |
| `write ⊗ v` | \(BKV\) |
| Updated state | \(Dp\sqcup BK^2Dp\sqcup BKV\) |
| Output | \(Q\,N(p)\) |

If erase is disabled, simply omit its contribution.

Define the injection parity

\[
J=BKV
\]

and the carry parity

\[
A=
\begin{cases}
D,&\text{erase disabled},\\[2mm]
D(E\sqcup BK^2),&\text{erase enabled}.
\end{cases}
\]

Distributivity gives the compact formulas

\[
\boxed{N(p)=Ap\sqcup J,\qquad U(p)=Q\,N(p).}
\tag{8}
\]

Because all body operations in this calculation are monotone, there is a least fixed point and \(N(P)=P\).

Consequently,

\[
\boxed{L=QP.}
\tag{9}
\]

## 10.2. Solving the affine parity recurrence

**Lemma `affine_state_parity`.**

For arbitrary \(A,J\in\mathrm{Par}\), let \(N(p)=Ap\sqcup J\).

Then the invariant obtained from zero is

\[
\boxed{
P=
\begin{cases}
Z,&J=Z,\\
M,&J=M,\\
J,&J\in\{E,O\},\ A\in\{Z,E\},\\
M,&J\in\{E,O\},\ A\in\{O,M\}.
\end{cases}}
\tag{10}
\]

Equivalently,

\[
P=J\sqcup AJ.
\]

**Proof.**

The first pass gives

\[
N(Z)=AZ\sqcup J=J.
\]

The second joined pass gives

\[
J\sqcup N(J)=J\sqcup AJ.
\]

If \(J=Z\), the result is zero.

If \(J=M\), the result is mixed.

Otherwise \(J\) is a sign. For \(A=Z\), \(AJ=Z\). For \(A=E\), \(AJ=J\). Both joins equal \(J\).

For \(A=O\), \(AJ\) is the opposite sign. For \(A=M\), \(AJ=M\). Both joins equal \(M\). ∎

This yields the general table.

| \(J\backslash A\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | E | E | M | M |
| \(O\) | O | O | M | M |
| \(M\) | M | M | M | M |

This single lemma will also solve the diagonal scan.

## 10.3. Delta rule without erase

Let \(K,V\) be signs and put

\[
R=KV.
\]

Write \(\overline R=OR\) for the opposite sign.

Since \(A=D\), \(J=BR\), equation (10) gives the following state table. It includes zero gates for completeness.

### State parity \(P\), erase disabled

| \(B\backslash D\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | R | R | M | M |
| \(O\) | \(\overline R\) | \(\overline R\) | M | M |
| \(M\) | M | M | M | M |

**Derivation.**

* \(B=Z\) makes the injection zero.
* \(B=E\) makes the injection \(R\).
* \(B=O\) makes the injection \(\overline R\).
* \(B=M\) makes the injection mixed.
* A fixed carry \(D\in\{Z,E\}\) preserves a definite injection sign.
* An odd or mixed carry loses that definite sign when there is a nonzero injection.

In particular, with no decay,

\[
\boxed{P=BKV,\qquad L=QBKV}
\]

for all \(B,K,V,Q\), including the mixed and zero cases.

This includes linear attention with \(B=E\).

## 10.4. Delta rule with erase

For sign \(K\),

\[
K^2=E.
\]

Hence

\[
A=D(E\sqcup B).
\]

Now

\[
E\sqcup B=
\begin{cases}
E,&B=Z\text{ or }E,\\
M,&B=O\text{ or }M.
\end{cases}
\]

The state table follows.

### State parity \(P\), erase enabled

| \(B\backslash D\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | R | R | M | M |
| \(O\) | \(\overline R\) | M | M | M |
| \(M\) | M | M | M | M |

The only changed cell compared with the preceding table is \(B=O,D=E\).

When \(B=O\), the two carry terms have opposite signs.

When \(D=Z\), both carry terms are identically zero regardless of the sign of β. Only the current injection survives.

## 10.5. Expanding all eight sign rows for q, k and v

The following table expands both preceding tables into the requested \((Q,K,V)\) rows.

For each gate combination, take the appropriate state-table entry, then read the corresponding column below.

| \(Q\) | \(K\) | \(V\) | If entry is \(R\), \((P,L)\) | If entry is \(\overline R\), \((P,L)\) |
|---|---|---|---|---|
| E | E | E | (E,E) | (O,O) |
| E | E | O | (O,O) | (E,E) |
| E | O | E | (O,O) | (E,E) |
| E | O | O | (E,E) | (O,O) |
| O | E | E | (E,O) | (O,E) |
| O | E | O | (O,E) | (E,O) |
| O | O | E | (O,E) | (E,O) |
| O | O | O | (E,O) | (O,E) |

An entry \(M\) gives \((M,M)\) for every one of these eight rows. An entry \(Z\) gives \((Z,Z)\).

The tables are a factored enumeration of every requested sign and gate row, for both erase options. Omitted gates are selected by their \(E\) column or row.

For example, the motivating row

\[
(Q,K,V,B,D)=(E,O,E,E,E)
\]

gives \(R=O\), \(P=O\), \(L=O\), with or without erase.

The intermediate erase facts in its stable pass are

\[
\begin{aligned}
Dp&=O,\\
BK&=O,\\
KDp&=OO=E,\\
(BK)(KDp)&=OE=O,\\
Dp\sqcup(BK)(KDp)&=O\sqcup O=O,\\
BKV&=O,\\
N(p)&=O.
\end{aligned}
\]

This verifies precisely the repeated-factor calculation in the question.

## 10.6. Zero and mixed rows

The following rules complete the table for all four possible input parities.

### Zero key, value or β

If any of \(K,V,B\) is \(Z\), then \(J=Z\).

Thus

\[
\boxed{P=Z,\qquad L=Z.}
\]

This holds for every \(Q,D\), with either erase choice.

In particular, it holds when \(V=Z\) while \(K\) and the gates are mixed.

The concrete proof is also immediate. Suppose \(S_{t-1}=0\). Its decayed value is zero, the resulting erase term is zero, and the injection is zero because one of \(B,K,V\) denotes an identically zero input. Hence \(S_t=0\).

Induction from \(S_0=0\) proves the conclusion.

### Mixed key, value or β with no zero injection factor

If none of \(B,K,V\) is zero and at least one is mixed, then \(J=M\).

Consequently,

\[
P=M.
\]

The output is \(Z\) when \(Q=Z\) and \(M\) otherwise.

### Mixed or zero query

For arbitrary \(P\),

| \(Q\backslash P\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | Z | E | O | M |
| \(O\) | Z | O | E | M |
| \(M\) | Z | M | M | M |

This is precisely (9).

Together, these rules and the two gate tables cover all rows in \(\mathrm{Par}^5\).

### Dependence on the finiteness flags

These row-only tables use the finite-certified instance.

If arbitrary precomputed operands can have false finiteness flags, their parity row alone does not determine the result of the supplied `transfer`.

For example, replace the finite decay input of parity \(E\) by the expression `div(1,1)` of parity \(E\) but false finiteness flag. With \(K=O,V=E,B=E\), the initial zero state times this decay becomes `wild`.

The ordinary sign table predicts \(O\), whereas the guarded iteration can return \(M\).

One therefore needs both the parity row and the finiteness annotations for arbitrary upstream DAGs. The exact general calculation is still (1), with the displayed body evaluated by the supplied guarded operations.

## 10.7. Comparison with the hand-written law

The stated hand output law is

\[
H=QKV\,G(B,D),
\]

where

\[
G(B,D)=
\begin{cases}
E,&B,D\in\{Z,E\},\\
M,&\text{otherwise}.
\end{cases}
\]

Absent gates can be inserted as \(E\).

### Requested nonzero sign rows

For \(Q,K,V\in\{E,O\}\) and \(B,D\in\{E,O,M\}\), the complete difference classification is

| Erase | \(B\) | \(D\) | Hand law | Fixpoint law |
|---|---|---|---|---|
| Disabled | O | E | M | \(OQKV\) |
| Enabled | O | E | M | M |

Every other gate combination agrees.

Thus the complete set of disagreements in the specified sign rows is

\[
\boxed{
\text{erase disabled},\
B=O,\
D=E,\
(Q,K,V)\in\{E,O\}^3.
}
\]

There are eight such rows when both gates are present. The expansion table in Section 10.5 gives each individual answer.

With no decay, the same eight disagreements occur whenever β is present and odd.

With no β, there are none.

With erase enabled and nonzero sign gates, there are none.

### Rows where \(K=Z\) or \(V=Z\)

There are no differences. Both laws return \(Z\).

This also applies to \(Q=Z\).

### Additional rows when zero gates are allowed

For completeness, across all four parities, the only additional disagreements in the finite, unblurred setting are

1. \(B=Z\) and \(Q,K,V\ne Z\), with arbitrary \(D\). The derived output is \(Z\). The hand law is nonzero as an abstract parity.
2. \(B=O,D=Z\) and \(Q,K,V\) all signs, with either erase choice. The derived output is \(OQKV\), while the hand law gives \(M\).

To verify exhaustiveness, first discard the rows with a zero query, key or value, where both answers are zero. Then handle \(B=Z\). If a remaining injection factor or the query is mixed, both outputs are mixed. The remaining cases have sign \(Q,K,V\), and the two gate tables give precisely the differences above.

The hand law is sound under the global input `Holds` premises. In the disagreement rows, it is weaker than the proved fixpoint law.

## 10.8. True symmetry from the polynomial expansion

The algebraic structure explains the cells of the tables independently of the abstract iteration.

Use one-based iteration numbering for this subsection, and define

\[
J_t=\beta_t k_tv_t^\top,
\qquad
A_t=(I-\beta_t k_tk_t^\top)D_t.
\]

Then

\[
S_t=A_tS_{t-1}+J_t,\qquad S_0=0.
\]

**Lemma `delta_unroll`.**

\[
S_t=\sum_{s=1}^t A_tA_{t-1}\cdots A_{s+1}J_s.
\tag{11}
\]

The empty product is the identity.

**Proof.** At \(t=0\) the sum is empty. Substitute the induction hypothesis into \(S_{t+1}=A_{t+1}S_t+J_{t+1}\) and distribute the left multiplication over the sum. The new injection is exactly the summand with \(s=t+1\). ∎

Now expand each carry matrix by choosing either \(D_i\) or \(-\beta_i k_i k_i^\top D_i\).

A term born at time \(s\), with age \(j=t-s\) and \(m\) erase-factor choices, contains

* one \(v\),
* \(2m+1\) factors of \(k\),
* \(m+1\) factors of β,
* \(j\) decay factors.

Its index contractions are fixed and therefore do not alter those sign counts.

For sign inputs, its parity is

\[
VK^{2m+1}B^{m+1}D^j
=VKB^{m+1}D^j.
\tag{12}
\]

A query contributes one more factor \(Q\) to the corresponding output term.

Consequently:

* Without erase, \(m=0\). Under even decay, every state term has parity \(VKB\), even when β is odd.
* With erase and even β, the β exponent makes no difference. Under even decay every state term has parity \(VK\).
* With erase and odd β, the terms with different \(m\) have opposite signs.
* With odd decay, different ages can have opposite signs.
* With zero decay, only the newest injection survives.
* With zero injection, there are no nonzero state terms.

This proves the definite symmetries given by the tables.

## 10.9. Why the mixed cells are genuinely necessary

The question asks for the true symmetry, which requires distinguishing failure to prove a sign from genuine absence of a universal sign law.

For the unrestricted real input-row model, the \(M\) cells above cannot generally be improved. Scalar examples suffice.

All examples below are exact algebraic evaluations. A sign input is paired with its prescribed signed value at every step.

### Mixed injection

Suppose \(J=M\) and no injection factor is zero.

At the first step the state is

\[
S_1=\beta_1 k_1v_1.
\]

Choose one mixed factor to have the pair \((1,2)\). Choose all other factors to have magnitude one with their required signs. For any additional mixed factor choose equal nonzero values.

Then the two states have magnitudes one and two.

They are neither equal nor negatives. No definite sign is forced.

### Mixed decay

Suppose \(J\) is a sign \(\eta\in\{1,-1\}\), and \(D=M\).

Choose the first states as \(1,\eta\).

At the second step set \(k_2=0\) in both executions. This is permitted even for an odd or even row. Both the erase term and the injection vanish.

Choose the decay pair \((1,2)\).

The second states are

\[
1,\qquad 2\eta.
\]

They are neither equal nor negatives.

### Odd decay without erase

Let the injection sign be \(\eta\), and choose both unflipped injections to equal one. Their flipped counterparts are \(\eta\).

Take the second decay pair \((1,-1)\).

Then

\[
S_1=1,\quad S'_1=\eta,
\]

\[
S_2=1+1=2,\qquad
S'_2=-\eta+\eta=0.
\]

Neither definite sign holds at the second state.

### Odd decay with erase and even β

Take the first states \(1,\eta\).

At step two use

\[
\beta_2=1,\quad k_2=\tfrac12,\quad v_2=1,\quad d_2=1.
\]

The flipped β is unchanged, the flipped \(k_2,v_2\) have their assigned signs, and the flipped decay is \(-1\).

Thus

\[
S_2=
\left(1-\frac14\right)1+\frac12
=\frac54.
\]

The flipped state is

\[
S'_2=
\eta\left(-\frac34+\frac12\right)
=-\frac{\eta}{4}.
\]

The magnitudes differ.

This example also works when β is omitted.

### Odd β with erase and nonzero sign decay

Again arrange the first states as \(1,\eta\).

At step two set

\[
k_2=1,\qquad v_2=0,\qquad
\beta_2=\tfrac12,\qquad d_2=1.
\]

The flipped β is \(-1/2\). Write \(\delta\) for the decay sign.

The injection at step two is zero, so

\[
S_2=1-\frac12=\frac12,
\]

\[
S'_2=\eta\delta\left(1+\frac12\right)
=\frac32\eta\delta.
\]

The magnitudes differ. This establishes the genuinely mixed state for both even and odd decay in the odd-β erase case.

### Mixed query

If the state has a definite nonzero sign, select a nonzero state at the first step and use a query pair \((1,2)\). The output magnitudes differ.

If the state is genuinely mixed and the query is a sign, choosing unit-magnitude queries preserves the state counterexamples above.

These witnesses cover the mixed cells not already forced by a zero factor.

The tables describe the strongest parity guaranteed uniformly by the supplied row information and arbitrary execution length for these bodies. Particular programs can possess extra relations among their operands, and a fixed short horizon can be more precise. In particular at \(T=1\) only the first injection affects the state, regardless of an odd decay or an erase carry.

---

# 11. R7 — Diagonal linear scan

Consider

\[
h_t=a_t\odot h_{t-1}+b_t\odot x_t,
\qquad
y_t=c_t\odot h_t,
\qquad
h_0=0.
\]

Write the operand parities as \(A,B,X,C\).

The abstract body is

\[
N(p)=Ap\sqcup BX,\qquad U(p)=C\,N(p).
\]

Therefore

\[
\boxed{P=BX\sqcup ABX,\qquad L=CP.}
\tag{13}
\]

This is exactly `affine_state_parity` with \(J=BX\).

## 11.1. Full tables

First compute the injection.

| \(B\backslash X\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | Z | E | O | M |
| \(O\) | Z | O | E | M |
| \(M\) | Z | M | M | M |

Then compute the state.

| \(BX\backslash A\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | E | E | M | M |
| \(O\) | O | O | M | M |
| \(M\) | M | M | M | M |

Finally compute the output.

| \(C\backslash P\) | \(Z\) | \(E\) | \(O\) | \(M\) |
|---|---:|---:|---:|---:|
| \(Z\) | Z | Z | Z | Z |
| \(E\) | Z | E | O | M |
| \(O\) | Z | O | E | M |
| \(M\) | Z | M | M | M |

These three factored tables specify every row.

In particular, for sign \(B,X,C\),

\[
P=
\begin{cases}
BX,&A\in\{Z,E\},\\
M,&A\in\{O,M\},
\end{cases}
\]

and

\[
L=
\begin{cases}
CBX,&A\in\{Z,E\},\\
M,&A\in\{O,M\}.
\end{cases}
\]

## 11.2. True symmetry

Unrolling gives

\[
h_t=
\sum_{s=1}^t
\left(\prod_{i=s+1}^t a_i\right)b_sx_s.
\tag{14}
\]

The proof is identical to `delta_unroll`, replacing matrix multiplication by the pointwise product.

An age-\(j\) term has parity

\[
A^jBX.
\]

Thus an even carry preserves the injection sign. An odd carry gives different signs for adjacent ages. Zero carry leaves only the newest injection.

The mixed cells again admit elementary witnesses.

* For mixed nonzero injection, use one mixed factor pair \((1,2)\) at the first step.
* For mixed carry, use first states \(1,\eta\), zero second injection and a carry pair \((1,2)\).
* For odd carry, use two injections \(1,1\), flipped injections \(\eta,\eta\), and a second carry pair \((1,-1)\). The two second states are \(2,0\).
* For a mixed output coefficient and a nonzero sign state, choose the coefficient pair \((1,2)\).

The zero cases follow immediately by induction or direct output multiplication.

## 11.3. Comparison with a hand-written gated law

The question specifies the hand law for delta attention but does not fix which diagonal-scan coefficients count as generic gates. The comparison depends on that choice.

If the intended hand law is

\[
H_1=CBX\,\operatorname{any}([A]),
\]

then it agrees with (13) on every row.

Indeed, `any [A]` is \(E\) precisely for \(A=Z,E\), and is \(M\) otherwise. Multiplication by \(BX\) accounts for all zero and mixed injection cases.

If both \(a\) and \(b\) are treated as generic gates, the hand law is

\[
H_2=CX\,\operatorname{any}([A,B]).
\]

Its complete disagreements are

| Condition | Hand \(H_2\) | Derived \(L\) |
|---|---|---|
| \(B=Z,\ C,X\ne Z\) | E, O or M | Z |
| \(B=O,\ A\in\{Z,E\},\ C,X\) signs | M | \(OCX\) |

For every other row the laws agree.

If all three coefficients \(a,b,c\) are treated as generic gates, the analogous law is

\[
H_3=X\,\operatorname{any}([A,B,C]).
\]

Its disagreements are precisely

* \(X\ne Z\) and either \(B=Z\) or \(C=Z\), in which case the derived answer is zero.
* \(X,B,C\) are signs, \(A\in\{Z,E\}\), and at least one of \(B,C\) is odd, in which case the derived answer is \(CBX\) and the hand answer is mixed.

The derivation of each classification follows by splitting first on the zero factors, then the mixed factors, then applying the sign rows of the preceding tables.

The special role of \(a\) is explained by (14). It may appear a different number of times in different state terms. Each injection contains exactly one \(b\), and the final readout contains exactly one \(c\).

---

# 12. R7 — Own-values keys and `blur`

This part requires distinguishing two meanings of an odd input fact.

The theorem in the question uses a global relation on the entire `Val`:

\[
\operatorname{Holds}(O,u,v)
\quad\Longleftrightarrow\quad
\forall i,\ v(i)=-u(i).
\tag{15}
\]

A flip of one entry of a tensor does not in general satisfy (15) for that tensor.

## 12.1. Under the stated global `Holds` semantics

Suppose the row really satisfies the given global input premises.

Then each `blur` is a sound weakening, by `le_blur` and `holds_mono`.

For a shared, fixed index structure,

\[
\sum_i (-u_i)=-\sum_i u_i
\]

and more generally the supplied `Obeys.product` law gives the appropriate multiplication of global signs through an einsum.

Thus, under precisely these premises, removing blur would also be sound in the real theorem.

The dimensional growth of \(d_k\) does not change this mathematical fact. The argument applies to every finite number of contraction terms.

The existing `blur` can lose precision on a globally odd argument.

For instance, take \(T=1\), and let

\[
q=k=v=(z,2z)
\]

with the upstream key flip \(z\mapsto-z\). All three vectors satisfy global oddness.

With β one and zero initial state,

\[
S_1=kv^\top,
\]

which is even, and

\[
S_1^\top q=v(k^\top q)
=(5z^3,10z^3),
\]

which is odd.

The hand law returns \(O\).

If the final einsum blurs the odd query, the product is abstractly

\[
M\cdot E=M.
\]

The stronger hand result is sound on this globally odd row.

## 12.2. Exact calculation for arbitrary fixed `spread` flags

Because the definition of `spread` is abstract in the question, its presence cannot be inferred solely from a parity row.

Nevertheless, the complete calculation can be specified without knowing its implementation.

For each operand edge \(e\), define

\[
b_e(p)=
\begin{cases}
\operatorname{blur}(p),&\text{the edge is flagged},\\
p,&\text{otherwise}.
\end{cases}
\]

Use a distinct \(b_e\) for each read of an operand.

For the body with erase, let the following subscripts denote the corresponding operand edges.

\[
\begin{aligned}
W&=b_{w,B}(B)b_{w,K}(K),\\
D_s(p)&=b_{d,D}(D)b_{d,S}(p),\\
R(p)&=b_{r,K}(K)b_{r,S}(D_s(p)),\\
C(p)&=b_{c,W}(W)b_{c,R}(R(p)),\\
F(p)&=b_{f,S}(D_s(p))\sqcup b_{f,C}(C(p)),\\
J&=b_{j,W}(W)b_{j,V}(V),\\
N_b(p)&=b_{n,F}(F(p))\sqcup b_{n,J}(J),\\
U_b(p)&=b_{u,Q}(Q)b_{u,S}(N_b(p)).
\end{aligned}
\tag{16}
\]

With a disabled option, omit that operation and use its actual incoming expression directly. For example, without decay \(D_s(p)=p\). Without erase the state contribution before the final addition is \(D_s(p)\).

If an alias edge itself is flagged, apply its \(b_e\) on binding the corresponding input parity.

Under the finite-certified assumptions, (16) is precisely `transfer` for the supplied body. Every operation in (16) is monotone.

Consequently,

\[
P_b=N_b(Z)\sqcup N_b(N_b(Z)),
\qquad
L_b=U_b(P_b).
\tag{17}
\]

Equations (16)–(17) give the exact answer for any pattern of `spread` flags, including broadcasts.

For a general body with uncertain finiteness, each product in (16) must additionally apply its actual `wild` check.

## 12.3. An exact criterion for a lost definite sign

Let \(N_0\) be the unblurred transfer and \(N_b\) the blurred one.

When all relevant factors are finite-certified, both are monotone, and

\[
N_0(p)\sqsubseteq N_b(p)
\]

for every \(p\), by `le_blur` and monotonicity of the other operations.

Write \(P_0\) and \(P_b\) for their least fixed points. Then

\[
P_0\sqsubseteq P_b.
\]

**Proof.** Since \(N_0(P_b)\sqsubseteq N_b(P_b)=P_b\), leastness of \(P_0\) gives the result. ∎

Suppose \(P_0\) is a sign. Then

\[
\boxed{
P_b=P_0
\quad\Longleftrightarrow\quad
N_b(P_0)\sqsubseteq P_0.
}
\tag{18}
\]

The forward direction follows from the fixed-point equation. The reverse direction follows from leastness of \(P_b\) and the previous comparison.

As a consequence, a sign state can only remain that same sign or become mixed under blur.

For the output, if the unblurred answer is a sign, the blurred analysis retains it exactly when the state sign is retained and the final read has not weakened a necessary sign to mixed.

These statements provide a compact test for all fixed edge patterns.

## 12.4. Specializing to blur on both operands of the growing-axis einsums

Suppose, for illustration, that the two operands of each contraction over \(d_k\) are blurred, and the other reads are unblurred.

Assume the hand law gives a definite sign, so that \(Q,K,V\) are signs, \(B=E\), and \(D=E\) or \(Z\).

Write \(R=KV\).

### Final output contraction

The final read computes

\[
\operatorname{blur}(Q)\operatorname{blur}(P_b).
\]

It retains a definite sign precisely when both factors are even.

Therefore it loses the hand law's sign whenever

\[
Q=O\quad\text{or}\quad P_b=O,
\]

and also whenever the state has already become mixed.

In particular, a multiplication of two globally odd factors would produce an even answer without blur, but becomes mixed when either occurrence is blurred.

### Erase contraction

When erase is enabled and \(D=E\), test the unblurred state \(P_0=R\).

The erase contraction reads

\[
\operatorname{blur}(K)\operatorname{blur}(R).
\]

If \(K=O\) or \(R=O\), it returns \(M\). Subsequent multiplication by a sign cannot recover the definite parity. The subtraction then joins a mixed contribution into the state.

By (18), \(P_b=M\).

If \(K=E\) and \(R=E\), the erase contraction preserves the even fact and the state remains even.

If \(D=Z\), the erase term is zero and blur does not disturb that zero.

Thus the following is the full retention table under this particular contraction-only flag pattern, restricted to the sign rows where the hand law is definite.

| \(Q\) | \(K\) | \(V\) | No erase, or \(D=Z\) | Erase and \(D=E\) |
|---|---|---|---|---|
| E | E | E | E | E |
| E | E | O | M | M |
| E | O | E | M | M |
| E | O | O | E | M |
| O | E | E | M | M |
| O | E | O | M | M |
| O | O | E | M | M |
| O | O | O | M | M |

Every mixed cell in this table is a loss relative to its definite hand sign.

The table is conditional on the stated flag pattern. If the actual `spread` flags select fewer contraction operands, the corresponding cases are decided by (16)–(18). Additional broadcast flags can introduce further losses.

Zero injection and zero query cases remain zero under blur when the relevant finiteness facts permit absorption, since `blur Z = Z`.

## 12.5. When the key flips one tensor entry

The situation changes if the odd classification means only that one distinguished coordinate changes sign, with other coordinates unchanged.

Consider a tensor

\[
x=(z,1),
\]

with the key flip changing it to

\[
x'=(-z,1).
\]

This pair is generally neither globally odd nor globally even.

Take

\[
q=k=v=x.
\]

In a one-step linear-attention recurrence with β one,

\[
S_1=xx^\top,\qquad
y_1=x(x^\top x)=(z^2+1)(z,1).
\]

After the flip,

\[
y'_1=(z^2+1)(-z,1).
\]

For example, at \(z=2\),

\[
y_1=(10,5),\qquad y'_1=(-10,5).
\]

These outputs are neither equal nor negatives.

The hand calculation \(OOO=O\) would be false if all three inputs had been labelled odd solely because their distinguished entries were odd.

The input premise (15) was already false in that calculation.

A contraction can even destroy a proposed sign at a single scalar output. Take

\[
q=(1,1),\qquad k=(z,1),\qquad v=1.
\]

Then

\[
y_1=z+1,\qquad y'_1=1-z.
\]

At \(z=2\) these are \(3\) and \(-1\).

One changed-sign entry of \(k\) does not make this contraction odd.

### Conclusion for own-values keys

* If the existing global `Holds` input facts are valid, the stronger unblurred hand signs are sound. Blur deliberately discards some of that precision.
* If an own-values key supplies only a coordinate-local sign fact, the stronger sign multiplication is generally unsound. The examples above witness its failure.
* The supplied `Holds` theorem alone cannot certify an alternative coordinate-local interpretation. Such a theorem needs a richer relation identifying the affected coordinates and how each index map transports them.

A coordinate-dependent sign representation could, for example, associate a sign mask with each value. A product would multiply masks pointwise through its index maps. A sum would retain a sign at a result coordinate only when the contributing nonzero terms have a common sign. This would justify selective precision beyond global blur, but it is a separate abstraction from the four-valued global `Holds` relation.

For the diagonal scan, which has pointwise products, coordinate-local information may be preserved in the absence of broadcast or coordinate mixing. The global `Holds` theorem still requires the whole-value premise for any global odd or even conclusion.

---

# 13. Recommended Lean formalization order

The following dependency order keeps the extension small and leaves the existing real kernel proofs intact.

| New lemma or definition | Main dependencies |
|---|---|
| `Par.Le`, `merge_le_iff`, `merge_eq_left_iff` | `Par.merge` |
| `holds_mono`, `holds_zero_pair` | `Holds`, order lemmas |
| `mul_mono`, `square_mono`, `blur_mono`, `any_mono` | Scalar definitions |
| `holds_stackAt` | `Holds`, function extensionality |
| `scan`, `solveStates` | Original node indices and ordinary transfer |
| `scan_size`, `scan_prefix_get`, `models_push` | List fold and array push lemmas |
| `scan_congr_upto_close` | Topology and block scoping |
| `choosePar_post` | Join and rank lemmas |
| `choosePar_least`, `choosePar_fixed` | Monotonicity, `choosePar_post` |
| `finiteRec`, `chooseFin_greatest` | Boolean monotonicity |
| `finiteRec_sound` | Finite-on-finite local contract and time induction |
| `transfer_sound` | Existing `law_sound`, `rule_sound` |
| `body_prefix_sound` | `transfer_sound`, prefix lemmas |
| `state_invariant_of_post` | `holds_mono`, time induction |
| `loop_sound_of_post` | Body root facts, `holds_stackAt` |
| `factsRec_sound` | Public topological induction and block theorems |
| `outputRec_sound` | `factsRec_sound` |
| `affine_state_parity` | `Par.mul`, `Par.merge`, `choosePar` |
| Delta and diagonal tables | `affine_state_parity`, finite case splits |

The essential implementation change is a scan with two special cases for `.state` and `.loop`, preceded by the Boolean and parity state solvers.

The essential proof obligation for each recurrence is just

\[
\boxed{
\operatorname{Holds}(P,\sigma_0,\sigma'_0)
\quad\land\quad
N(P)\sqsubseteq P.
}
\]

The first conjunct follows from initialization at zero. The second follows unconditionally from the two-step inflationary solver. Ordinary body soundness then transports the invariant through every iteration, and the shared stacking move transports the separately computed output parity to the loop result.

**Workspace note.** The matching `P490_recurrence_flip_parity_answer.md` file was empty. The sandbox was read-only, and both the patch and escalated write approval requests failed, so the file remains unchanged. No Lean installation was found in the workspace environment. The complete proof is provided here, with the Lean interfaces intended for formalization.