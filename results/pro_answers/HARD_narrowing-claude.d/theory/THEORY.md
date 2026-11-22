# Per-coefficient narrowing: definition, algorithm, status semantics

Targets 1, 2 and the semantics half of 3 of `HARD_narrowing.md`. Labels: **PROVED** (complete proof here),
**GIVEN** (refereed in P153 / P166 / P305), **NUMERICAL** (exact-rational run, scripts in this directory),
**HEURISTIC**, **LITERATURE** (standard result quoted from memory, not re-proved), **OPEN**, **FALSE**.
Nothing in the repository was edited or run (no pytest, no Lean). Scripts import `tensor_engine/lp.py` by path, read-only.

## 0. Results in one page

- **Definition (§1).** `R` supports `c` iff every world of the declared product family that agrees with the nominal
  world on `R` gives `c` its nominal value (refusal and Undetermined are values). This is the prompt's second
  candidate; the first (one premise at a time) computes only the *core* (the intersection of all supports); the third
  (two-sided) is the same definition with one particular family. Status soundness (Thm 1.2) and its converse
  (Thm 1.3) are proved: "supports" is exactly the property that makes "c is proven if its own premises are proven"
  true in every scenario consistent with the declared families. The conclusion is conditional on *family adequacy*
  (the truth of a failed premise lies in its family), which must be reported as a premise of its own.
- **Lexicographic sensitivity (§2.1-2.3).** A *lex-dual system* `Λ` (stage multipliers carrying the earlier stage
  values) is RHS-independent; its cell is `{θ : T_Λ(θ) ≠ ∅}` (the rows with positive multipliers can be made tight),
  on the cell the whole lex vector is the affine map `V^Λ(θ)` and the optimal face is `T_Λ(θ)` (Thm 2.3). I1 is
  proved, with the degeneracy rule: the dual system found at **any relative-interior point** of a box works on the
  whole box whenever any dual system does (Thm 2.8). The single-piece test is exact with `2^|O|` feasibility LPs
  (corners, Thm 2.7) and polynomial-but-incomplete with one LP (affine witness, exact iff an affine selection exists).
- **I2 (§2.5)** is the same theorem stated on the engine's certificate objects: only the *inequalities* of
  `uniqueOk`/`lexOk` are re-evaluated, each as the exact maximum of an affine form over the box.
- **Beyond one piece (§2.6).** The *lifted* test `L` treats an earlier stage value that is piecewise on the box as an
  extra parameter `w_j` ranging over a polyhedral envelope that provably contains the truth. It is sound and
  polynomial; on a single leaf, or when every stage bound is a leaf over common rows (all nine MLP-Adam stages), it
  is strictly stronger than the basis and affine-witness tests and contains the corner test (for a union stage whose
  bound needs a case split, `L` as defined has no certificate; §2.6.4). On the MLP-Adam six-group box
  it certifies **exactly the exact supports** `{P,B}`, `{T,V}`, `{T,U}` (corner: `{P,B}`, `{P,B,E,T,V}`, all six;
  single-piece tests: `{P,B}`, `{P,B,T,V}`, `{P,B,T,U,V}`), all certificates verified in exact rationals.
- **Hardness (§2.6.4).** Exact invariance is co-NP-hard (i) for the *first* field on a non-nested box, in the number
  of groups, and (ii) for a later field on a *nested* box with **one** group, in the number of stages (3-SAT through
  the tent-map chain; strong hardness, small coefficients; (i) is weak hardness, PARTITION with binary integers in
  the normals). With P166's corner test (nested and first field: two solves) the frontier is sharp.
- **What is certified.** The status theorem is about the *specification* `D` (exact union lex-max, fixed pins and
  order per solve), not about an engine run in the true world (§2.4). The box algorithm certifies **one solve given
  its pins, order and mode**; until the settle / order / mode guards are shown constant on the box (§2.7, §5 items 6
  and 11), Thm 1.5 puts every `P1` name back on every field. Nothing here narrows a release coefficient yet.
- **Dataflow first (§1.6, A).** A slot never read on the part of the run that computes `c` is outside `supp(c)` for
  the universal family (Thm 1.8): no alternative and no adequacy premise needed. With the phase structure (solve block
  → backward → eps → renderers → schedule) later-phase names leave `init_std` and the multiplier under two
  hypotheses, (NF) no feedback and (NA) no abort, **neither established**: at least four candidate backward → `P1`
  edges exist, one of them the evaluation inside `settle` (referee's code reading). As the code stands only the
  schedule and renderer names can leave `init_std`, and that too is conditional on (NF) and (NA), unexecuted.
  Dataflow and family supports must not be intersected (Lemma 1.10).
- **LP step under massive degeneracy (§2.10, B).** A nominal basis is useless (Prop 2.13); the right single-piece
  test is re-validation with duals from an interior point of the box and a non-vertex witness; one-sided families are
  the favourable case. With few LP-reading names and finite per-name families, exact enumeration
  (`∏ k_X × t_derive`; for two binary names on Llama dense `4 × 4.6 s = 18 s`, arithmetic on ANATOMY's time, not a
  run: neither name has a declared family and the engine has no flip interface for them) is the affordable exact
  route (Prop 2.14).
- **Blanket names (§3.1, C).** Scope by reachability from a declared (op, phase); reporting policy and
  declared-input names as conditions of the derivation rather than premises is a decision for the owner (§5).
- **Status (§3).** Level = bottleneck of the credits over the best certified support; the deletion filter run in
  order of increasing credit is bottleneck-optimal for a monotone test (Prop 3.2), sound in any case.

## 1. Definition

### 1.1 Objects

- **Premises.** A finite set `𝒢` of names (stated assumptions, uncredited claims). Each `X ∈ 𝒢` owns a *slot*: what
  the derivation reads under `X`, jointly over all its occurrences (rows, a branch, a guard input, a field scope). The
  slot has a nominal content `x⁰_X` and a declared **alternative family** `A(X) ∋ x⁰_X` (a finite set of row sets, an
  RHS interval, a branch flip). "No declared alternative" is the universal family: every content of that slot's type.
  `𝒢` is the set of slots read in **any** world of `W`, not only on the nominal run: in a world where one slot takes
  an alternative content the derivation can branch and read a slot the nominal run never read (Lemma 1.10).
- **Worlds.** `W = ∏_X A(X)`; the nominal world is `w⁰`. A world is a joint choice. If the occurrences of `X` can fail
  independently, `A(X)` must be the product over occurrences (one name, several coordinates).
- **Derivation.** `D` is a finite composition of exact steps, each a deterministic total function of the slot contents
  it reads and of earlier outputs: lexicographic maximisation over a finite union of polyhedra (rows from contents,
  pins from earlier outputs), guards (finite-valued, choosing which later steps run), fixed-point sweeps (unrolled),
  renderers. Refusal, `Undetermined` and "rejected desiderata" are values. `D` is the **specification** semantics (exact
  union lex-max; for an unbounded leaf see §2.4). The engine's nominal run equals `D(w⁰)` by its certificates.
- **Coefficient.** A rendered field `c : W → Out` (`parameterization.COEFFICIENTS`: after gauge, optimizer calculus,
  SDE factors), a function of the world through `D`.

### 1.2 The definition and the status theorem

**Definition 1.1.** `R ⊆ 𝒢` *supports* `c` iff `∀ w ∈ W: w|_R = w⁰|_R ⇒ c(w) = c(w⁰)`.

A content is *correct* if what the slot asserts is true of the network (two readings: §1.5). **Family adequacy** `FA`:
there is a world `w* ∈ W` with every content correct and `w*_X = x⁰_X` for every true premise `X`. It holds as soon as,
for every false `X`, `A(X)` contains a correct content: "the truth lies in `A(X)` whether or not `X` holds" (for a
true `X` the nominal content is the correct one).

**Theorem 1.2 (status soundness). PROVED.** If `R` supports `c`, every premise in `R` is true and `FA` holds, then
`c(w⁰) = c(w*)`: the engine's nominal coefficient is the value the same derivation produces in a world all of whose
contents are correct. The premises outside `R` may be false.

*Proof.* `w*` agrees with `w⁰` on `R` because the premises of `R` are true; apply Definition 1.1 to `w = w*`. ∎

**Theorem 1.3 (it is the weakest such property). PROVED.** If `R` does not support `c`, there is a scenario
consistent with every declaration (premises of `R` true, `FA` true) in which `c(w⁰)` is not the true-world value.

*Proof.* Take `w ∈ W` agreeing with `w⁰` on `R` with `c(w) ≠ c(w⁰)`. The scenario "the true world is `w`; `X` is true
iff `w_X = x⁰_X`" satisfies `FA` and makes every premise of `R` true. ∎

So "c is proven if its own premises are proven" is a theorem exactly for supports, and for nothing weaker.

**What "proven" means.** `c(w⁰) = D(w*)`, hence whatever the engine's credited claims give for a derivation with
correct premises. It is conditional on `FA`. For a dropped `X ∉ R`, `FA(X)` ("if `X` fails, a correct content is in
`A(X)`") replaces `X`; it is weaker than `X`, but it is still a premise and must be listed with its own credit (§3).
If a family is **wrong** (X false, truth outside `A(X)`), Theorem 1.2 says nothing for coefficients that dropped `X`.
If a family is **missing** (universal), `X` can leave `supp(c)` only if `c` is constant in that slot over all contents,
i.e. no step in `c`'s dependency cone reads the slot; the universal family contains contents that make any solve
reading them infeasible, so every field downstream of such a solve keeps `X` ("charged: no declared alternative").
**GIVEN** (P153 a, P166 1): with no family nothing sound is possible under tightening (`x ≤ 1` vs `x ≤ 2`).

**The three candidates.** (i) "Every alternative in `X`'s set", `X` varied alone: necessary, not sufficient
(Prop 1.4 d, f). (ii) "Any premise in a declared family", jointly: Definition 1.1. (iii) "Two-sided": Definition 1.1
with `A(X)` = an RHS interval on both sides; it is a choice of family, not another notion. Enlarging a family only
removes supports (Prop 1.4 e), so a conservative over-declaration is always sound.

### 1.3 Lattice facts

For `w ∈ W` let `Δ(w) = {X : w_X ≠ x⁰_X}`; `w` is *bad* for `c` if `c(w) ≠ c(w⁰)`.

**Proposition 1.4. PROVED** (a, b: GIVEN, P166 verdict 1).
- (a) Supports are up-closed, and `𝒢` is one.
- (b) `R` supports `c` iff `R ∩ Δ(w) ≠ ∅` for every bad `w`. The inclusion-minimal supports are exactly the minimal
  hitting sets of the inclusion-minimal bad difference sets.
- (c) The intersection of two supports need not be a support: maximise `x` under `x ≤ 1 [A]`, `x ≤ 1 [B]`, each row
  deletable. `{A}` and `{B}` are supports; `∅` is not (delete both: unbounded).
- (d) The *core* `∩{R : R supports c}` equals `{X : some bad w has Δ(w) = {X}}`. So varying one premise at a time
  computes exactly the core. A least support exists iff the core is a support.
- (e) If `A(X) ⊆ A'(X)` for all `X`, every support for `A'` is a support for `A`.
- (f) For every `t ≥ 2` there are `c` and `O` with `|O| = t` such that `c` is invariant when any `t−1` premises of `O`
  vary jointly and not when all `t` do (`t` copies of `x ≤ 1`, each deletable).
- (g) With an oracle for "`R` supports `c`", the deletion filter returns an inclusion-minimal support in `≤ |𝒢|`
  calls; minimum cardinality is NP-hard (GIVEN, P166 verdict 10).

*Proof.* (a) fewer worlds agree with `w⁰` on a larger set. (b) `R` fails iff a bad `w` agrees with `w⁰` on `R`, i.e.
`Δ(w) ∩ R = ∅`; hitting all bad sets is hitting the minimal ones. (c), (f) by inspection. (d) `X` is in every support
iff `𝒢∖{X}` is not one (up-closure) iff a bad `w` has `Δ(w) ⊆ {X}`, and `Δ(w) ≠ ∅` for a bad `w`. If the core is a
support it is the least one; conversely a least support is contained in every support. (e) `W ⊆ W'`. (g) by (a). ∎

Joint versus single: by (d) and (f) no bounded-order ablation proves independence; a support certificate must cover
the whole product `∏_{X∉R} A(X)` at once. All tests of §2 do this by construction (they certify a box).

### 1.4 Composition across steps

**Theorem 1.5 (union rule). PROVED.** Let `c(w) = f(w, y(w))` with `y : W → Y` an intermediate value (a pin read from
an earlier solve, a guard outcome) and `f : W × Y' → Out`, `Y' ⊇ y(W)`. Regard `y` as one more slot with nominal
`y(w⁰)` and family `Y'`. If `T ⊆ 𝒢 ∪ {y}` supports `f` and `R_y ⊆ 𝒢` supports `y`, then
`(T∖{y}) ∪ (R_y if y ∈ T else ∅)` supports `c`.

*Proof.* Let `w` agree with `w⁰` on that set. If `y ∈ T` then `y(w) = y(w⁰)` since `R_y` supports `y`; so `(w, y(w))`
agrees with `(w⁰, y(w⁰))` on `T`, and `y(w) ∈ Y'`. Hence `f(w, y(w)) = f(w⁰, y(w⁰))`. ∎

The family of the intermediate slot must contain every value the step can output, refusals included. A field that
reads a pinned value therefore inherits the pin's support, and by induction along the acyclic step order the union
of the supports of everything a field transitively reads is a support of the field.

**The union rule is not exact (GIVEN, P305 verdict 14).** `c = y − z` with `y = z = θ_X`: union `{X}`, exact `∅`.
Shipped instance: the unit-gauge hidden lr exponent `m_h − s_h` has support `{U,V}` while `T` moves both inputs.

**Proposition 1.6 (what is exact). PROVED.** Let `W_O = {w : w|_{𝒢∖O} = w⁰|_{𝒢∖O}}`. If on `W_O` the intermediate is
the explicit function `y = Y(w)` and `f = Φ(w, y)` on `W_O × Y(W_O)`, then `𝒢∖O` supports `c` iff `w ↦ Φ(w, Y(w))` is
constant on `W_O`. So the exact rule composes **value forms** (functions on the family), then reads the support off
the composite; the union rule is what remains when the forms are forgotten. In the box model the forms are affine in
`θ` (possibly in lifted parameters, §2.6), composition is substitution, and cancellation is exact arithmetic.

### 1.5 I5: two properties

A row of the LP is an upper bound on a scale. "Correct content" has two readings: **valid** (the bound holds) and
**sharp** (the bound is the true exponent). Valid contents are closed under weakening, sharp ones are not.

**Proposition 1.7.** Structural facts PROVED or GIVEN as marked; then a decision.
- *Exact* (`E`): `c(w⁰) = c(w*)` with `w*` sharp. Per coefficient, two-sided, needs families containing the sharp
  truth. For a CLT-type premise on an upper row the sharp truth lies anywhere at or below the LLN (triangle
  inequality) form: the term may also cancel (GIVEN, P166 verdict 13, `Z, −Z`). So the adequate family for `E` is
  "RHS from the LLN form up to deletion of the term", and its adequacy is PROVED **conditional on occurrence binding and locality**, not
  unconditionally: P166 d gives the premise-free upper bound (triangle inequality); the sharp reading also assumes
  that a failed premise changes only the RHS of its own rows (fixed normals, a power-law exponent exists, occurrences
  bound to rows), and with independent occurrences the family is the product over occurrences. The price (§2.3.3): `X` leaves `supp(c)` only if no multiplier of `c`'s certificate sits on `X`'s rows
  and the witness survives the LLN form.
- *Stable* (`S`): the emitted rule coordinates `(σ, μ)*` admit a completion satisfying every valid stability row of
  the true world. It needs only a valid content per failed premise (the LLN form), so it is one-sided. **It is a
  property of the whole emitted vector, not of one coefficient**: the feasibility question
  `{x ∈ P_stab(w) : x_rule = q*_rule} ≠ ∅` has no per-coordinate version (a coordinate equal to its true-world value
  can still be jointly unstable with another that is not: `σ_1 ≤ 0`, `σ_1 + σ_2 ≤ 1 [X]`, true row
  `σ_1 + σ_2 ≤ 0`, order `(σ_1, σ_2)`; nominal `(0, 1)`, true `(0, 0)`). For nested families `S` is decided exactly by
  one LP at the tight corner, and its minimal premise sets by a deletion filter (`≤ |𝒢|` LPs).
- The engine's desiderata are a lexicographic maximisation subject to stability rows: a coefficient asserts the
  *maximal* exponent, and hyperparameter transfer needs that exponent, not a conservative one.

**Decision.** The user-facing per-coefficient status needs `E` (attainment, two-sided). `S` is a second,
derivation-level line ("stable under the declared conservative alternatives, given {…}"), cheap and one-sided; it
must not be reported per coefficient. Where the engine itself adopts the conservative form (`Decided(…, BOUNDED,
"…; not maximal")`, P359), the premise disappears and the coefficient carries "not maximal" instead.

### 1.6 (A) Dataflow narrowing: no family needed

Facts about the pipeline marked [ANATOMY] are from `nar/anatomy/ANATOMY.md` (sections 0, A, B, C, E), not my reading.

**The pipeline [ANATOMY A.1].** `P1` *solve block*: row build from forward and delta rules only (the LP has no
gradient variable), one lexicographic solve per axis, exact re-evaluation, the desiderata check (a Python guard on the
evaluated point; no desideratum bound on the nine models run), lowering of stream changes to attained values (new
pins) or removal from the order, `_order_choices` (adds rows, re-solves), the outer fixed points (`known` / `Frozen`
rows, `grown_starts`, ordered streams, trained stream reads, propagation shares). Output `Σ = (σ, μ, α, scales)`.
`P2` backward pass: `grad`. `P3` eps = min over all gradient readings of the run, step sizing, their guards.
`P4` renderers, closed form: `init = σ − α`, `lr` from `μ, α, grad`, `eps` from `α, grad`, `wd` from `lr`.
`P5` SDE factors and clocks. `depth_law` re-solves the derivation three times (three derivations, composed by Thm 1.5).

**Theorem 1.8 (trace determinism). PROVED.** Model the computation of a value `c` as a deterministic procedure that
reads slots adaptively (each read returns the content `w_X`; everything else is a function of what was read). Let
`Q_c(w⁰)` be the set of slots read on the nominal run. Then `Q_c(w⁰)` supports `c` **for the universal family**:
any world agreeing with `w⁰` on `Q_c(w⁰)` produces the same run and the same `c`.

*Proof.* Induction along the nominal run: every read returns the same content, so the next action (and the next slot
read) is the same. ∎

No alternative, no family adequacy: a premise dropped this way costs nothing in §3. Today's status is this theorem
for the *whole run* (`Q` = everything the derivation reads). Narrowing by dataflow is *slicing*: replacing the whole
run by the part that computes `c`. A slice is sound iff it is closed under data **and control** dependence (a value
that decides whether a later step runs, or how often a loop turns, is read by everything after it).

**Corollary 1.9 (phase rule). PROVED under hypotheses (NF) and (NA), both unestablished; the table is
CONDITIONAL.** (NF): no value computed in `P2..P5` is read in `P1`, and every slot read goes through a logged call.
(NA), no abort: for every content of the slots read in `P2..P5`, those phases terminate without raising, and no later
phase suppresses or replaces a field rendered from `P1` outputs. (Refusal is a value, Def 1.1; under the universal
family a backward or eps content could make a later step raise, and `refusal`, ANATOMY E.9, turns an unsettled
derivation into no rule at all. The alternative to (NA) is to define each field by its slice and report a
later-phase refusal as a derivation-level outcome.) (NA) is one more executed check beside (NF). Let `Q_1` be the slots read during `P1`, `Q_2(p)` those read by the
backward cone of parameter `p`, `Q_3` those of eps and step sizing (they read every gradient of the run, so
`Q_3 ⊇ ⋃_p Q_2(p)`), `Q_4(p, f)`, `Q_5(p, f)` those of the renderer and schedule of field `f`. Then

| Field of `p` | a support (universal family) |
|---|---|
| multiplier, `init_std` | `Q_1 ∪ Q_4` |
| `lr` | `Q_1 ∪ Q_2(p) ∪ Q_3` (step sizing) `∪ Q_4 ∪ Q_5` |
| `eps` | `Q_1 ∪ Q_3 ∪ Q_4 ∪ Q_5` |
| `weight_decay` | that of `lr`, plus the decay premises |
| clocks | `Q_1 ∪ Q_5` (reading `σ is None` / `μ is None` and the exposure is a read of `P1` outputs; shrinking it to `Q_5` needs a proof that those flags are structural, or Prop 1.6 with a family) |

So a premise read only on the post-LP path (a backward-rule `Under`, an eps guard, a schedule or renderer name) is
outside the support of `init_std` and of the multiplier of **every** parameter; the phases run in sequence, so
(NF) with (NA) is the control-dependence closure. Inside `P1` there is no slicing by dataflow: its loops
(settle, order choices, outer fixed points) make every `P1` output control-dependent on every `P1` read; that block is
where §2 (families, LP sensitivity) or enumeration (§2.10) applies.

**Which feedback edges exist.** Inside `P1` [ANATOMY A.1.2-3, 7; E.3-4]: `solved()` lowering and order removal,
`_order_choices`, the `known` / `grown_starts` / ordered-stream / trained-read fixed points, the propagation-share
fixed point. They stay inside `P1` and are covered by taking `Q_1` over the whole block. Candidates for an edge
`P2 → P1`, each of which falsifies (NF) if it carries a backward reading [ANATOMY B.2, "UNVERIFIED caveat"]:
`unattained_gradients` (a backward at unit scales **during the build**: on MLP-Adam all 12 `read_under` calls of the
build come from it), `backward_scale.budgets` / `weight_reads`, and `provenance.derive_propagation`. A **fourth
candidate, on the main loop of `P1`** (referee's code reading of `solve.py`, not mine and not executed): the backward
pass is not a phase after the solve block, every `evaluate_at` inside `settle()` runs it (`evaluate_at` S:4904 →
`_evaluated` → `_evaluation` → `evaluate_with_shares` S:6050-6056 → `evaluate_resolved` → `_resolved` S:6695, which
calls `_backward` S:6724, 6739 and `_attained_by_order` S:6746, itself a backward at S:1199, then re-sweeps the
attained changes at the refined weak sets S:6748-6752); `solved()` reads that evaluation for `settled`, for the
`violated` test and for the stream changes it lowers into pins or removes from the order. Whether a backward reading
flows from `ctx.attained_change` to `derivation.streams` was not traced. Hence (NF) is not established; as the code
stands, the literal log `Q_1` of MLP-Adam *contains* backward names, and only the schedule and renderer names
(`P4`, `P5`) can leave `init_std`, conditional on (NF) and (NA) for those phases, which is unexecuted. Sound treatments, in order of preference:
1. make the edge structural (the build needs which gradients are unattained, not the regime's content): then the read
   disappears from `Q_1` and Cor 1.9 applies as stated;
2. keep the read and discharge it by families: flip the backward regime, re-run the build, compare its output
   (exact for a finite family; this is §2.10's enumeration restricted to one step);
3. otherwise the name stays in `Q_1`, hence on every field.
(NF) must be an executed check, not a reading: tag every value with the set of slots read to produce it (a bitmask
over the 379 names), take unions through arithmetic and through every branch taken, and assert that the row build
never consumes a value whose tag contains a `P2`-only name.

**Lemma 1.10 (combining dataflow with families; referee's lemma, REFEREE_THEORY.md M1). PROVED.** A dataflow
support and a family support must **not** be intersected (Prop 1.4 c): `Q_c(w⁰)` is the read log of the *nominal*
run, and in a world where a family name `X` takes an alternative content `P1` can branch and read a slot
`Z ∉ Q_1(w⁰)`; a world differing on both `X` and `Z` is covered by neither certificate. Correct combination: let
`𝒢_F` be the names with declared families, `W'` the worlds varying only `𝒢_F` (nominal elsewhere), and
`Q ⊇ ⋃_{w' ∈ W'} Q_c(w')` the union of the read logs over every world of `W'`. If `R ⊆ 𝒢_F` supports `c` within `W'`,
then `R ∪ (Q∖𝒢_F)` supports `c` for the product of the declared families on `𝒢_F` and the universal family elsewhere.

*Proof (the referee's).* For such a `w`, let `w'` equal `w` on `𝒢_F` and be nominal elsewhere; `c(w') = c(w⁰)` since
`R` supports `c` in `W'`; `w` agrees with `w'` on `Q ⊇ Q_c(w')`, so `c(w) = c(w')` by Thm 1.8 applied at `w'`. ∎

Enumeration (§2.10) produces every `Q_c(w')` for free. For the box tests (`W'` infinite) the same conclusion needs
**every guard constant on the box**: then the trace, hence the set of slots read, is the nominal one and
`Q = Q_c(w⁰)`. The same remark applies to Thm 1.2: "every content correct" ranges over the slots of `𝒢` as defined
in §1.1 (read in any world), since `D(w*)` may read slots the nominal run never read.

**What it needs.** Occurrence binding at the level of pipeline **steps**, not rows: (i) every slot read mediated by
one logged call (`read_under`, `Claim._read_regime`, `Primitive.stated`, `optimizer.assumptions_for`, the solver's
and renderer's own statements) with the phase open; memo hits must replay reads [ANATOMY E.13]; (ii) the phase
boundary, the four candidate edges above and (NA); (iii) per-field renderer reads (P153 work item 2). No row
provenance.

**What it buys on Llama dense [ANATOMY B.2, C.2].** 51 names per coefficient today. The 10 schedule and 3 renderer
names leave `init_std` and the multiplier under (NF) and (NA) for `P4`, `P5`; the backward road (R2 / R3 readings,
the copy-sum and noncancellation names) leaves them only once the four candidate edges are settled; only `norm eps dominance` and
`activation alignment` are read inside LP-build rule calls. **No level moves by dataflow alone**: `norm eps dominance`,
the op-level lists and the structure / policy names remain on every LP field. It shortens every list and is the
precondition for §2.10 and §3.1.

## 2. Algorithm

### 2.0 The RHS-box model

One leaf: `P(θ) = {x ∈ ℝⁿ : A x ≤ b(θ), x_p = π_p(θ) (p ∈ Pn)}`, all variables free (as in `_lexicographic_solve`),
`b(θ) = b⁰ + Bθ`, pins `π(θ)` affine. Premise groups `g ∈ G`, `θ_g ∈ I_g = [l_g, u_g] ∋ 0`, possibly one-sided
(`l_g = 0`) or `u_g = +∞`; the nominal world is `θ = 0`; `Θ = ∏ I_g`; `box_O = {θ ∈ Θ : θ_g = 0 for g ∉ O}`. A group
is *nested* if `B_{·g} ≥ 0` (raising `θ_g` only loosens rows). Objectives `d_1,…,d_K` (the engine: coordinates
`e_{o_k}`). Stage values and faces: `F_0 = P`, `v_k(θ) = sup{d_k x : x ∈ F_{k−1}(θ)}`,
`F_k = {x ∈ F_{k−1} : d_k x = v_k}`. Status at `θ`: infeasible, unbounded at stage `k`, or finite. A field is
`c(θ) = r·v(θ) + r₀` (an affine renderer of stage values and of readouts constant on `F_K`, §2.3.4).

A union: `S(θ) = P(θ) ∩ ⋂_d ⋃_a {x : r_{da} x ≤ β_{da}(θ)}` (`FeasibleS`); *common rows* are the rows of `P`.

### 2.1 Lexicographic duality (RHS-independent)

**Definition 2.1.** A *lex-dual system* is `Λ = (λ^k, η^k, ρ^k)_{k ≤ K}` with `λ^k ∈ ℝ^m_{≥0}`, `η^k ∈ ℝ^{k−1}`,
`ρ^k ∈ ℝ^{Pn}` and
`Σ_i λ^k_i a_i + Σ_{j<k} η^k_j d_j + Σ_p ρ^k_p e_p = d_k` (★).
Its *value forms*: `V_k(θ) = λ^k·b(θ) + Σ_{j<k} η^k_j V_j(θ) + ρ^k·π(θ)` (affine in `θ`). Its *tight set*:
`S⁺ = ⋃_k supp λ^k`, and `T_Λ(θ) = {x ∈ P(θ) : a_i x = b_i(θ) for i ∈ S⁺}`; `cell(Λ) = {θ : T_Λ(θ) ≠ ∅}`.

This is the engine's object: `stepOk` asks `dual ≥ 0` and that `combine rows dual − e_target` vanish off `fixed`
(pins and earlier targets); its coefficients there are `−η`, `−ρ` (`Solver/Check.lean:98`).

**Theorem 2.2 (lex-dual feasibility). PROVED.** For a row set `S`: (★) is solvable for every `k ≤ K` with
`supp λ^k ⊆ S` **iff** no `h` with `A_S h ≤ 0`, `h_{Pn} = 0` has `(d_1 h,…,d_K h)` lexicographically positive. For a
basis `J` (`[A_J; E_{Pn}]` invertible): iff every column of `D·[A_J; E_{Pn}]⁻¹` belonging to a row of `J` is
lexicographically non-negative. Neither condition involves `b`.

*Proof.* (⇒) If `A_S h ≤ 0`, `h_{Pn} = 0` and `d_j h = 0` for `j < k`, then by (★) `d_k h = λ^k·A h ≤ 0`; so the first
non-zero entry of `Dh` is negative. (⇐) Fix `k`. The system `A_S h ≤ 0, h_{Pn} = 0, d_j h = 0 (j<k), d_k h > 0` is
infeasible, so by Farkas (Motzkin) there are `λ ≥ 0` on `S`, `η`, `ρ` with (★). Basis: the cone
`{h : A_J h ≤ 0, h_{Pn}=0}` is generated by the negated columns; a sum of lex-non-positive vectors is lex-non-positive,
so the cone has no lex-positive element iff each generator's image is lex-non-positive. ∎

**Theorem 2.3 (cell theorem). PROVED.** For every `θ` and every lex-dual system `Λ`:
- (a) *weak duality*: if `x ∈ P(θ)` and `d_j x = V_j(θ)` for `j < k`, then `d_k x ≤ V_k(θ)`, with equality iff `x` is
  tight on `supp λ^k`;
- (b) `T_Λ(θ) ≠ ∅` **iff** `P(θ) ≠ ∅`, every `v_k(θ)` is finite and `v_k(θ) = V_k(θ)` for all `k`;
- (c) in that case `F_K(θ) = T_Λ(θ)`.

*Proof.* (a) By (★), `d_k x = λ^k·Ax + Σ η^k_j d_j x + ρ^k·x_{Pn} ≤ λ^k·b(θ) + Σ η^k_j V_j(θ) + ρ^k·π(θ)`, with equality
iff `λ^k·(b(θ) − Ax) = 0`. (b, ⇒) Let `x ∈ T_Λ(θ)`. Induction on `k`: assume `v_j = V_j` (`j<k`) and `x ∈ F_{k−1}`.
Every `y ∈ F_{k−1}` has `d_j y = V_j`, so `d_k y ≤ V_k` by (a); `x` is tight on `supp λ^k`, so `d_k x = V_k`. Hence
`v_k = V_k` and `x ∈ F_k`; so `T_Λ ⊆ F_K`. (b, ⇐) and (c): a linear function bounded above on a non-empty polyhedron
attains its supremum, so `F_K(θ) ≠ ∅`; any `y ∈ F_K` has `d_k y = V_k` for all `k`, so by the equality clause of (a)
it is tight on every `supp λ^k`: `y ∈ T_Λ`. ∎

**Corollary 2.4.** (i) `cell(Λ)` is a closed convex polyhedron (a projection), and on it the lex vector is the affine
map `V^Λ`. (ii) **I1**: if `J` is a basis containing `S⁺`, then `x_J(θ) = [A_J; E]⁻¹(b_J(θ); π(θ))` is a lex optimum
for every `θ` at which it is primal feasible, and conversely (an optimum is feasible). (iii) *Boundedness is
RHS-independent*: at any `θ` with `P(θ) ≠ ∅`, all stages are finite iff (★) is solvable for every `k` (Thm 2.2 with
`S` = all rows). (iv) *Strong duality*: if `P(θ) ≠ ∅` and the stages are finite, some `Λ` has `θ ∈ cell(Λ)`.

*Proof.* (i), (ii) from Thm 2.3. (iii) If (★) is solvable, `d_k x ≤ λ·b + η·v_{<k} + ρ·π < ∞` on `F_{k−1}` by induction;
conversely LP duality on stage `k` (constraints `Ax ≤ b`, pins, `d_j x = v_j`) gives multipliers with (★). (iv) the
optimal multipliers of each stage satisfy (★) and `λ·b + η·v_{<k} + ρ·π = v_k`; induction gives `V = v`; Thm 2.3 b. ∎

### 2.2 (a) Exact characterisation and exact algorithms

**Theorem 2.5 (exact criterion, one leaf). PROVED** (given continuity of single-leaf stage values on the feasible
domain, GIVEN P305 verdict 5, and finiteness of the family of cells, GIVEN P305 verdict 1). Let the leaf be
lex-bounded (Cor 2.4 iii) and the intervals of `O` non-degenerate. The field `c = r·v + r₀` is invariant on `box_O` iff
1. `box_O ⊆ {θ : P(θ) ≠ ∅}` (a convex polyhedron), and
2. for every `Λ` whose cell meets `box_O` in a set of dimension `|O|`: `(r·V^Λ)_g = 0` for all `g ∈ O`.

*Proof.* (⇒) 1: infeasibility is a different outcome. 2: on a full-dimensional piece `c = r·V^Λ + r₀` is constant, so
its gradient along `O` vanishes. (⇐) By 1 and Cor 2.4 iv finitely many closed cells cover `box_O`; those of lower
dimension are nowhere dense, so the full-dimensional ones cover it (their union is closed and dense). `c∘v` is constant
on each by 2 and continuous; `box_O` is connected, so the intersection graph of this finite closed cover is connected
and the constants agree. ∎

**Exact algorithms and their parameters.**
- *One piece.* **Theorem 2.7 below: `2^|O|` feasibility LPs.**
- *One free direction (`|O| = 1`, or any segment). PROVED.* First clip to the feasible interval (two LPs; if it is
  not the whole segment, a refusal world is found). `explore([a,b])`: `m = (a+b)/2`; `Λ` := a dual system at
  `m` (`K` LPs); `[α,β] := cell(Λ) ∩ [a,b]` (two LPs in `(θ, x)` over the graph of `T_Λ`); record `(α, β, V^Λ)`;
  recurse on `[a,α]` if `α > a` and on `[β,b]` if `β < b`. If `v` has `N` maximal affine pieces on the segment, there
  are at most `2N − 1` calls. *Proof.* `cell(Λ) ∩ [a,b] = {θ : v(θ) = V^Λ(θ)}` is an interval containing `m`. If `m`
  is interior to a maximal piece `Π`, Thm 2.8 on `Π ∩ [a,b]` gives `[α,β] = Π ∩ [a,b]`. If `m` is a breakpoint,
  `[α,β]` is `{m}` or a whole adjacent piece clipped to `[a,b]` (two affine functions agreeing on a segment of
  positive length agree on the piece). So every explored interval is a union of clipped pieces, each call consumes one
  piece (`≤ N` calls) or splits at a breakpoint that was interior (`≤ N − 1` calls). ∎ The field is invariant on the
  segment iff the feasible interval is the whole segment and every recorded piece of positive length has zero slope.
- *General `O`.* Decidable by finite enumeration (GIVEN, P305 verdict 6); at most `Σ_{i ≤ |O|} C(H, i)`
  full-dimensional pieces for `H` switching hyperplanes (GIVEN, verdict 3). Output-sensitive traversal across facets
  of critical regions in `O(N · m)` lex solves is LITERATURE (multiparametric LP, Gal-Nedoma; Borrelli-Bemporad-Morari)
  under primal and dual non-degeneracy; with the engine's degenerate, non-pointed LPs its complexity is **OPEN**.
- *Unions.* Values can jump (GIVEN, verdict 5), so lower-dimensional pieces count; exact enumeration over the
  arrangement of leaf cells and comparison hyperplanes, `Σ_i 2^i C(H,i)` relatively open cells (GIVEN).
- So exact narrowing is fixed-parameter tractable in the number of pieces meeting the box for one free direction
  (proved), finite in general, and by §2.6.4 not polynomial in `|O|` or in `K` unless P = NP.

### 2.3 (b) The cell / basis test

**Theorem 2.6 (support read-off). PROVED.** Suppose `box_O ⊆ cell(Λ)` and every `I_g`, `g ∈ O`, is non-degenerate.
Then for every field `c = r·v + r₀` at once: `c` is invariant on `box_O` iff `(r·V^Λ)_g = 0` for all `g ∈ O`.
Consequently:
- if the **full** box `Θ ⊆ cell(Λ)`, then `N(c) = {g : (r·V^Λ)_g ≠ 0}` is the **least** support of `c`, for all
  fields simultaneously (exact, one pass);
- if only `box_{G∖R₀} ⊆ cell(Λ)`, then `R₀ ∪ {g ∉ R₀ : (r·V^Λ)_g ≠ 0}` is a support of every `c`.

*Proof.* On `box_O`, `c(θ) = r·V^Λ(θ) + r₀` (Thm 2.3). An affine function is constant on a box iff its coefficients
along the non-degenerate free directions vanish. For the full box: `N(c)` is a support, and each `g ∈ N(c)` moves `c`
when varied alone, so it lies in the core (Prop 1.4 d). ∎

The forms `V^Λ` are computed from the duals alone (`V_k = λ^k B + Σ η^k_j V_j + ρ^k Π`); the witness is needed only
to certify membership in the cell.

**Theorem 2.7 (certifying `box_O ⊆ cell(Λ)`). PROVED.**
- (a) *Corners, exact; single leaf, `box_O` bounded.* `box_O ⊆ cell(Λ)` iff every corner of `box_O` lies in
  `cell(Λ)`: `2^|O|` feasibility LPs (`T_Λ(corner) ≠ ∅`). (For a union the cell is a union of leaf cells, not
  convex, and the corner criterion is only necessary; `u_g = +∞` is §2.3.3.) More generally a polytope lies in the cell iff its vertices do.
- (b) *Affine witness, sufficient.* If `x(θ) = x⁰ + Xθ` satisfies the pins, `a_i x(θ) ≡ b_i(θ)` for `i ∈ S⁺`, and
  `max_{θ ∈ box_O} (a_i x(θ) − b_i(θ)) ≤ 0` for the other rows, then `box_O ⊆ cell(Λ)`. Each maximum is
  `const + Σ_g max(w_g l_g, w_g u_g)`: exact, `O(|O|)` per row. Finding `(x⁰, X)` is one LP with `n(1+|O|)` free and
  `m|O|` auxiliary variables.
- (c) *Basis.* For a basis `J ⊇ S⁺`, (b) with `x = x_J` is the critical-region test; it is exact (iff) when
  `rank[A_{S⁺}; E_{Pn}] = n` (then `T_Λ = {x_J}`), and only sufficient otherwise.

*Proof.* (a) `cell(Λ)` is convex (Cor 2.4 i). (b) `x(θ) ∈ T_Λ(θ)`. (c) `x_J(θ)` is the only candidate when the tight
rows have full rank. ∎

**Theorem 2.8 (degeneracy: which dual system, which witness). PROVED.** Let `Θ' ⊆ Θ` be a polytope on which the lex
vector `v` is finite.
1. *Interior-point rule.* If `v` is affine on `Θ'`, then for **any** `θ* ∈ relint Θ'` and **any** `Λ` with
   `θ* ∈ cell(Λ)`: `Θ' ⊆ cell(Λ)`. So a dual system found at one relative-interior point succeeds whenever any dual
   system does; the nominal dual system (nominal = a degenerate vertex of the box, or an end of a one-sided interval)
   has no such guarantee.
2. *Exactness of the affine-witness test.* There are `Λ` and an affine `x(·)` with `x(θ) ∈ T_Λ(θ)` on `Θ'` **iff**
   `v` is affine on `Θ'` and the face map `θ ↦ F_K(θ)` has an affine selection on `Θ'`.
3. If `Θ'` is a simplex (in particular a segment: one free group), an affine selection exists whenever `v` is affine.
4. If `F_K(θ*)` is a single point for one `θ* ∈ relint Θ'` and `v` is affine on `Θ'`, then `F_K(θ) = {x(θ)}` on `Θ'`
   with `x` affine; the rows `J*` tight at `θ*` are tight on all of `Θ'`, `rank[A_{J*}; E_{Pn}] = n`, and
   `x = x_J` for every basis `J ⊆ J*`. So the basis test (duals from `θ*`, witness `x_J` for any such `J`, the rows of
   `S⁺∖J` checked as identities) is exact for "one piece".

*Proof.* 1. Induction on `k` that `u_k := V_k − v_k ≡ 0` on `Θ'`. Given it for `j < k`: for `θ ∈ Θ'` take `y ∈ F_k(θ)`;
`d_j y = v_j = V_j`, so `v_k(θ) = d_k y ≤ V_k(θ)` (Thm 2.3 a). Thus `u_k ≥ 0` on `Θ'`, it is affine, and
`u_k(θ*) = 0` (Thm 2.3 b). An affine function that is `≥ 0` on a convex set and vanishes at a relative-interior point
vanishes on the set. Then `v = V` on `Θ'` and Thm 2.3 b gives `Θ' ⊆ cell(Λ)`.
2. (⇒) Thm 2.3. (⇐) take `Λ` from 1; `F_K = T_Λ` on `Θ'`.
3. With vertices `θ⁰..θ^d`, points `x^i ∈ F_K(θ^i)` and barycentric coordinates `β_i(θ)`: `x(θ) = Σ β_i(θ) x^i` is
   feasible (`A x(θ) ≤ Σ β_i b(θ^i) = b(θ)`, pins likewise) and `d_k x(θ) = Σ β_i v_k(θ^i) = v_k(θ)` by affinity.
4. The graph `Γ = {(θ,x) : θ ∈ Θ', x ∈ T_Λ(θ)}` is convex. If `θ¹` had two points `y ≠ y'`, pick `ε > 0` with
   `θ² = θ* − ε(θ¹ − θ*) ∈ Θ'` and `z ∈ F_K(θ²)`; with `α = ε/(1+ε)`, `αθ¹ + (1−α)θ² = θ*`, so `(θ*, αy + (1−α)z)` and
   `(θ*, αy' + (1−α)z)` are two points of the fibre over `θ*`. A single-valued map with convex graph is affine. A slack
   `b_i(θ) − a_i x(θ)` is affine, `≥ 0`, and zero at `θ*`, hence zero on `Θ'`. If `[A_{J*}; E]h = 0`, `h ≠ 0`, then
   `x(θ*) + εh ∈ T_Λ(θ*)` for small `ε` (`S⁺ ⊆ J*`), contradicting the singleton. ∎

**2.3.1 When the single-piece tests over-charge. PROVED.** Let `c` sit at stage `k`. The supports certified by an
ideal single-piece test are `{R : (v_1..v_k) is affine on box_{G∖R} and (r·V)_{G∖R} = 0}`. It over-charges exactly by
the groups needed to make the **prefix** affine. Example: `lex (x, y)`, `x ≤ θ_1`, `x ≤ θ_2`, `y ≤ 0`: `y`'s exact
support is `∅`, every single-piece test charges one of `θ_1, θ_2` (`toys.py`, sep ii).

**2.3.2 Non-vertex faces.** The engine maximises 9 of MLP-Adam's 30 free coordinates: `F_K` is a face, not a vertex,
and nothing above assumes a vertex (`F_K = T_Λ`). The affine-witness LP replaces the basis; appending objectives to
reach a vertex is sound but may introduce pieces the original prefix does not have.

**2.3.3 Infinite ends (row deletion). PROVED.** For a group with `u_g = +∞` require `λ^k_i = 0` on every row `i` it
loosens (`B_{ig} > 0`), for all `k`, and let the group be nested (`B_{·g} ≥ 0`) with pins independent of `θ_g`
(a row with `B_{ig} < 0` carrying a multiplier would move the form). Then `V_{kg} = 0`, the certificate does not use those rows, and a witness at any
finite `θ_g` is feasible when the rows are absent: the world "rows deleted" has the same lex vector.

**2.3.4 Readouts that are not objectives.** A linear readout `h` is constant on `F_K(θ)` with value `ρ·b_{S⁺}(θ) + …`
if `h` is in the span of the rows of `S⁺`, the `d_k` and the pins (RHS-independent); in general by the two bounds of
`Uniqueness.face` (`boundOk` on `h` and `−h` with pins and objectives fixed), re-validated as in §2.5.

**2.3.5 Verification. NUMERICAL (exact rationals).**
- `toys.py` T1: 1 800 random (LP, `θ`) pairs, `T_Λ(θ) ≠ ∅` iff the forms of `Λ` equal the re-solved lex vector
  (1 615 inside, 185 outside): Thm 2.3. T2: 384 random segments, on the 309 with collinear values the midpoint's dual
  system was valid on the whole segment: Thm 2.8.1.
- MLP-Adam solve 0 (`mlp.py` parses `Solver/MlpAdam/Solve0.lean`: 54 common rows, 9 disjunctions, 26 arms, 30
  variables, 9 stages; `controls_mlp.py`). The common-row relaxation solved at the interior point of the box of
  `{E,T,U}` gives the dual system `σ_in ← {0,1}`, `μ_in ← {2,3}`, `μ_b_in ← {5,6}`,
  `σ_h1 ← {2,7,12,19,20}` (`η = −1` on `μ_in`), `μ_h1 ← {2,7,12,17,18}` with forms
  `σ_in = p + b`, `μ_in = r + t`, `μ_b_in = 0`, `σ_h1 = −1/2 − t + v`, `μ_h1 = −1 − t`.
  - **P153 failure 1.** Row 16 tightened to −2 (`u = −1`): `T_Λ` is empty on every leaf: the world leaves the cell,
    although row 16 carries no multiplier (`u = +1/2`: inside). The form predicts −1, the truth is −2.
  - **P153 failure 2.** Rows 3, 9, 13 weakened by 1/2 (`t = 1/2`): inside the cell, and the coefficient of `T` in
    `σ[W_h1]` is `−1 ≠ 0`: predicted −1, as refereed. Row 2 weakened (`r = 1/2`): inside, coefficient 0 in `σ[W_h1]`
    (it cancels through `η`), 1 in `μ[W_in]`: only `μ_in` moves, as refereed.
  - The engine's stored nominal system (`u0_l0 = {2,3,52}`, `u0_l3 = {0,4,10,14,15}` with `η = −1` on `σ_in`) has forms
    `σ_in = r + t`, `μ_b_in = t` (rows 8, 9), `σ_h1 = −1/2 + p − r − t`: its cell lies in `{t = 0}` (the true
    `μ_b_in` is 0), a lower-dimensional set. This is why the dual must be
    taken at an interior point (Thm 2.8.1; GIVEN P166 c: "the choice of dual matters").

### 2.4 (c) Unions of leaves

A lex-dual system on **common rows** bounds every leaf. A proof tree (`Proof.leaf / empty / split`,
`Solver/Check.lean:388`) bounds a stage over the union when common rows do not suffice.

**Theorem 2.9 (union certificate on a box). PROVED.** Let `Θ'` be a polytope, `q(θ)` affine, and for each stage a
proof tree whose structural checks pass (duals `≥ 0`; the combination minus the form vanishes off pins and earlier
objectives; one child per alternative). Suppose
1. `max_{Θ'} (a_i q(θ) − b_i(θ)) ≤ 0` for each common row, the pins hold identically, and for each disjunction some
   **one** arm has `max_{Θ'} (r_{da} q(θ) − β_{da}(θ)) ≤ 0`;
2. for each `leaf` node: `max_{Θ'} (dualBound(θ) − f·q(θ) − q_t(θ)) ≤ 0`; for each `empty` node:
   `max_{Θ'} (dualBound(θ) − f·q(θ)) < 0`, the bounds of the path's arms included.

Then for every `θ ∈ Θ'`, `q(θ)` is a lexicographic maximum over `S(θ)` and every lexicographic maximum has the same
objective coordinates `q_{o_k}(θ)`. In particular the union lex vector is affine on `Θ'`, and Thm 2.6 applies.

*Proof.* At a fixed `θ` each Boolean of `proofOk` / `holdsAt` / `disjOk` is a comparison of an affine function of `θ`
with 0, implied by its maximum; so the specialised `lexOk` and feasibility hold, and `lexMaxS_of_lexOk` gives
`LexMaxS`. Uniqueness of the objective coordinates: two lex maxima agreeing on the pins bound each other stage by
stage (the induction `key` in `lexMaxS_order_free`). ∎

**What must hold across the box** for the nominal answer to stay the lex-max over the union is exactly 1-2: the
witness stays in the union (one arm per disjunction here; the winning leaf may change across the box while the value
stays affine, which needs a witness per sub-polytope, §2.6.3), every bounding node stays valid, every `empty` leaf
stays empty. A leaf that is empty at nominal and feasible somewhere in the box fails its strict check: sound.

**Exponential work.** Re-validation is linear in the size of the engine's own proof trees: no new exponential. The
exponential appears only when a node fails and a new tree must be searched over `∏_d |arms_d|` leaves. Sound fallback:
hold nominal the groups with a non-zero coefficient in the failing inequality and retry (at worst all of them).
MLP-Adam: all nine `u0_l*` are `Proof.leaf` over common rows, so no split is ever re-validated there.

**Pruning.** `pruningCheck` uses `implicationOk` (a dual inequality over base rows) to drop alternatives; it is
RHS-dependent and is re-validated the same way; a pruning step that fails on the box is undone (the arm returns); the stage trees then have no child for the
returned arm, so either a new tree is built for the affected stages or, the sound default, the groups whose
coefficients make the step fail are held nominal.

**The unbounded losing leaf (GIVEN, P305 c).** The engine raises `Unbounded` if an explored leaf with no choices
left is unbounded, even if it loses; the outcome is then "rejected", path-dependently. Two facts make this harmless
for narrowing:
- **PROVED.** If (★) is solvable on common rows for every stage (`K` RHS-independent LPs; true whenever the
  `Uniqueness.lex` proofs are leaves over common rows), then no node of any search tree, relaxations included, is
  unbounded when feasible, at any `θ` (Cor 2.4 iii: adding rows keeps a dual system). MLP-Adam satisfies it.
- Otherwise the specification must choose. Recommendation: `D` = the mathematical union lex-max (P305 item 1 A).
  The nominal run equals `D(w⁰)` whenever it did not raise (code reading of `_certify_branches`: a node whose
  relaxed optimum satisfies every pending disjunction is the lex-max of its subtree; `search_check` covers the rest). If the nominal run was
  abandoned (`CaseSplitLimitError` / `Unbounded`, recorded in `coupled_unmet`), the axis is not narrowed. Under the
  engine's policy B the status theorem holds for the specification, not for a hypothetical engine run in the true
  world; this is a decision for the orchestrator, not a theorem.

### 2.5 (d) I2: parametric re-validation of the engine's certificate

**Theorem 2.10. PROVED** (it is Thm 2.9 read on the certificate objects). Take a `Uniqueness` `u` that passes
`uniqueOk` at nominal, affine bounds for its rows and alternatives, and an affine point `q(θ)`. Re-check **only**:
(i) `holdsAt` of every row, (ii) `disjOk`, (iii) the last conjunct of every `boundOk` / `emptyOk` reached by `lexOk`
(and by `u.face` for non-objective readouts), each as the exact maximum over the box of an affine form. The first two
conjuncts of `boundOk` (`dual ≥ 0`, vanishing off `fixed`) do not involve bounds and are inherited. If all pass,
the engine's output on the box is the affine function `q_{o_k}(θ)`: no LP solve, cost `(m + a + T)·|O|` evaluations
(`a` arms, `T` proof nodes) once `q(·)` is given.

**Relation to (b).** With `q = x_J` and the duals of a basis `J` it is the critical-region test. It is strictly more
general in three ways: non-vertex witnesses (`toys.py` sep i: `lex (x)`, `x ≤ 0`, `y ≤ θ`, `y ≤ 0`, `θ ∈ [−1,1]`; both
bases leave their critical region, the witness `(0, −1)` certifies `x`); proof trees over a union, which no basis
represents; pins and face readouts. It is *not* an advantage that stage duals need not lie in one basis: a dual system
whose `S⁺` is linearly dependent has a thin cell (the stored `u0_l0`), and Thm 2.8.1 says to re-derive the duals at an
interior point rather than reuse the nominal ones. Finding `q(·)` is the LP of Thm 2.7 b (I3).

### 2.6 (e) Beyond one piece: the lifted test, the partial order, hardness

**2.6.1 I3 is sound and is exactly "one affine piece with an affine selection"** (Thm 2.8.2). The duals need no
search: stage by stage the LP below (with no lifted parameter) finds duals and witness together.

**2.6.2 The lifted test `L`.** Parameters `ζ = (θ_O, w_U)`: the free groups and one coordinate `w_j` per *unresolved*
earlier stage. `Ω` is a polytope in `ζ`. Each earlier stage `j` has a *prefix form* `H_j(ζ)`: an affine form
(resolved) or the coordinate `w_j` (unresolved). For stage `k` define the single-stage parametric LP
`φ_k(ζ) = sup{x_{o_k} : x ∈ S(θ), x_{o_j} = H_j(ζ) (j<k), pins}` (concave in `ζ` on a leaf).

`LP_res(k)`: find `λ ≥ 0` on common rows, `η`, `ρ`, and `x(ζ) = x⁰ + Xζ` with
- (★) for stage `k`;
- prefix identities `x_{o_j}(ζ) ≡ H_j(ζ)` (`j < k`) and the pins;
- robust feasibility: `∀ζ ∈ Ω`, `a_i x(ζ) ≤ b_i(θ)` for common rows and for one arm of each disjunction;
- robust attainment: `∀ζ ∈ Ω`, `λ·b(θ) + Σ_j η_j H_j(ζ) + ρ·π(θ) ≤ x_{o_k}(ζ)`.

Every robust constraint `∀ζ ∈ {Cζ ≤ c}: e·ζ + e₀ ≤ 0`, with `e, e₀` linear in the unknowns, is replaced by
`∃ π ≥ 0: Cᵀπ = e, c·π + e₀ ≤ 0` (LP duality; `Ω ≠ ∅`). Nothing is bilinear because the `H_j` are known. If
`LP_res(k)` is feasible the stage is **resolved**: `H_k := x_{o_k}(ζ)`. Otherwise it is **lifted**: add `w_k`, set
`H_k := w_k`, and cut `Ω` by
- upper bounds `w_k ≤ λ·b(θ) + Σ η_j H_j(ζ) + ρ·π(θ)` for any solutions of (★) (e.g. the stage duals of lex solves at
  the centre, the nominal point and the axis ends of the box);
- lower bounds `w_k ≥ x_{o_k}(ζ)` for any affine `x(·)` satisfying the prefix identities and robust feasibility;
- more generally any Farkas cut `λ·b(θ) + Σ_j η_j w_j + … ≥ 0` with `λ ≥ 0`, `λA + ηD = 0`.

**Theorem 2.11 (soundness of `L`). PROVED** (NUMERICAL support: the referee's fuzz, 2 864 random lex LPs, 0
violations). Hypotheses: (H-a) every lifted stage carries at least one upper cut from an exact solution of (★) and one
exactly verified lower witness (they give finiteness of `v_k(θ)` and `F_{k−1}(θ) ≠ ∅`, without which `ζ(θ)` is
undefined); (H-b) the `Ω` of a stage's lower-cut and resolution checks is the envelope **before** `w_k` is added.
`NARROW`'s "require (★) on common rows" supplies the first half of (H-a). Then for every `θ ∈ box_O`, the true point
`ζ(θ) = (θ, (v_j(θ))_{j ∈ U})` lies in `Ω`, and `v_k(θ) = H_k(ζ(θ))` for every stage. Hence if a field's composite
`r·H(ζ) + r₀` has no `w`-coefficient, it is the field's exact affine form on `box_O`; if moreover its `θ_O`
coefficients vanish and the constant is nominal, `G∖O` supports the field. If the **full** box was used and the
composite has no `w`-coefficient, `{g : coefficient ≠ 0}` is the field's least support (Thm 2.6).

*Proof.* Induction on `k`; assume `ζ(θ)` satisfies the cuts of stages `< k` and `v_j(θ) = H_j(ζ(θ))` for `j < k`.
*Resolved.* For any `ζ ∈ Ω` and `x ∈ S(θ)` with `x_{o_j} = H_j(ζ)`: by (★) and `λ ≥ 0` on common rows,
`x_{o_k} ≤ λ·b(θ) + Σ η_j H_j(ζ) + ρ·π(θ) ≤ x_{o_k}(ζ)`, and `x(ζ)` is such a point, so `φ_k(ζ) = x_{o_k}(ζ)`. At
`ζ = ζ(θ)` the constraint set of `φ_k` is the true face `F_{k−1}(θ)`, so `v_k(θ) = H_k(ζ(θ))`. *Lifted.* An upper cut
is the first inequality above at `ζ(θ)` with `x` a lex optimum; a lower cut holds because `x(ζ(θ)) ∈ F_{k−1}(θ)`, so
`v_k(θ) ≥ x_{o_k}(ζ(θ))`; a Farkas cut holds at every feasible prefix. `v_k(θ)` is finite and attained (an upper cut bounds it,
the witness makes `F_{k−1}(θ)` non-empty), and `H_k = w_k` is `v_k(θ)` by definition. `Ω ≠ ∅` since it contains `ζ(θ)`. ∎

`L` is monotone as an existence statement: a certificate for `box_O` restricts to `box_{O'}`, `O' ⊆ O`. The
implemented `LIFT` (cuts sampled from the current box, a float LP with rationalisation) need not accept an up-set;
this affects completeness and Prop 3.2 only (observed up-closed on MLP-Adam, NUMERICAL). With no lifted parameter `L`
is the affine-witness test **restricted to common-row stage bounds**. `L` as defined takes `λ ≥ 0` on common rows
only; a union stage whose bound needs a case split is certifiable by `C`, `R`, `AW` (Thm 2.9 trees) and by no `L`
certificate. Extension (not built): give `L` a proof tree per stage, each `leaf` node with the robust attainment
check over `Ω` and each `empty` node the strict one; the proof of Thm 2.11 goes through with Thm 2.9 in place of the
common-row inequality. Per stage, on a single leaf, `LP_res` is exact up to affine
selection: it is feasible iff `φ_k` is affine on `Ω` and its optimal face has an affine selection over `Ω` (the proof
of Thm 2.8.1-2 applies verbatim to the concave `φ_k` on `Ω`: the optimal multipliers at a relative-interior point).

**2.6.3 I4 (budgeted splitting). PROVED sound.** Any of the tests applies to a polytope; if a finite set of
polytopes covers `box_O` and each carries a certificate whose field composite has the same constant and zero slope,
the field is invariant on `box_O`. Splits should follow switching hyperplanes `{V^Λ_k = V^{Λ'}_k}` of dual systems
found at two points (axis-parallel bisection need not terminate on oblique boundaries). Exact in the limit, "charged"
on budget exhaustion. It adds completeness, not soundness.

**2.6.4 The partial order of the tests.** A test is identified with the set of (field, `O`) it certifies. `C`: corner
test on a nested box with its fallback and guard checks (P166). `B`: Thm 2.7 c with a basis `J ⊇ S⁺`. `R`: Thm 2.9
with given trees and a given affine witness. `AW`: Thm 2.9 for some trees and some affine witness. `L`: §2.6.2.
`E`: exact invariance.

| Inclusion | Status | Separating example (`toys.py`) |
|---|---|---|
| `B ⊊ AW` | PROVED | sep i: `lex (x)`, `x ≤ 0`, `y ≤ θ`, `y ≤ 0`: no basis is feasible on `[−1,1]`, witness `(0,−1)` is |
| `C ⊆ R ⊆ AW` | PROVED (below) | `AW ⊄ C`: any varying prefix, e.g. `μ_in = r + t` on MLP-Adam |
| `C`, `B` incomparable | PROVED | sep i is in `C∖B`; a one-cell varying prefix is in `B∖C` |
| `AW ⊊ L` | PROVED on a single leaf, or when every stage bound is a `Proof.leaf` over common rows; FALSE for `L` as defined on a union stage that needs a split | sep ii: `x ≤ θ_1`, `x ≤ θ_2`, `y ≤ 0`: `AW` fails at stage 1, `L` lifts `x` and resolves `y = 0` |
| `L ⊊ E` | PROVED | sep iii: `x = min(θ,0)`, `y = min(−θ,0)`, `z ≤ 1 − θ + x − y`: `z ≡ 1`, `L` returns `1 − θ + w_x − w_y` |
| `AW`, `L` miss a one-piece field | PROVED | sep iv: fibre = tetrahedron over the square, `lex (y)`, `y ≤ 0`: no affine selection |

*`C ⊆ R`.* On a nested box with equal lex prefixes at the corners `l` (tight) and `u` (loose): the proof trees valid
at `u` re-validate on the box with the constant witness `x(l)`: a leaf bound `dual·b(θ) ≤ dual·b(u)` because
`dual ≥ 0` and `b(θ) ≤ b(u)`; an `empty` node stays strictly empty for the same reason; `x(l) ∈ S(l) ⊆ S(θ)`. ∎

**"Strongest" statements that are proved.** (1) Among tests that certify the prefix by one affine certificate, the
interior-point dual with the corner check (Thm 2.7 a, 2.8.1) is *exact* for "the prefix is one affine piece", and `AW`
equals it whenever an affine selection exists (always for one free group). (2) `L` certifies stage `k` iff `φ_k` is
affine on the current envelope with an affine selection (proved: single leaf, exact LP). HEURISTIC: any staged
method whose knowledge of an earlier stage is a convex set in `(θ, w)` can at best work on the convex hull of the
prefix graph; sep iii is a field that is constant on the graph and not on its hull. A statement "strongest among all polynomial tests" is not available: by Thm 2.12
the exact test is co-NP-hard, and between `L` and `E` there is a ladder (finer envelopes, budgeted splits).

**MLP-Adam six-group box** (P166's box; `run_mlp.py`, `corners_mlp.py`; every certificate re-verified exactly:
row maxima by exact LP duals, duals and prefix identities symbolically). **NUMERICAL-exact.**

| Field | exact (GIVEN) | corner (GIVEN) | `AW` (here = prefix in one piece) | `L` |
|---|---|---|---|---|
| `σ[W_in] = min(p+b, p, t+r)` | `{P,B}` | `{P,B}` | `{P,B}` | `{P,B}` |
| `σ[W_h1] = min(−½, −½+v−t)` | `{T,V}` | `{P,B,E,T,V}` | `{P,B,T,V}` | `{T,V}` |
| `μ[W_h1] = min(−1+u, −1−t)` | `{T,U}` | all six | `{P,B,T,U,V}` | `{T,U}` |

- All 64 subsets `O`: the `AW` LP succeeds exactly when every corner of `box_O` lies in the cell of the centre's dual
  system (`corners_mlp.py` lets each corner pick its own leaf, so this is the *necessary* union criterion; `AW` ⇒ box
  in cell ⇒ corners, and the two ends agree: 0 disagreements over prefix lengths 1..5), and exactly when the prefix of formula (3)
  is affine on `box_O` (16, 16, 16, 8, 4 subsets). So on this box `AW` is "the prefix is one piece"; `B` was not run
  separately (`B ⊆ AW`, and the optimum is a face of a 30-variable LP with 9 objectives, not a vertex). The certified families are up-sets: 16 / 4 / 2 sets for
  `AW`, 16 / 16 / 16 for `L` (all supersets of the exact supports).
- *Why the single-piece tests charge `P, B` to every later field.* The nominal point is degenerate:
  `σ_in = min(p+b, p, t+r)` with all three tied at 0. `P` and `B` are two-sided, so the box straddles the kink in
  every direction (`min(b,0)` is not affine on `[−½,½]`); `E`, `T` are one-sided, so `t + r ≥ 0` stays on one side.
  Hence the prefix is affine only with `P, B` held. Likewise `V` must be held to make `σ_h1` affine before `μ_h1`.
  `E` is dropped by `AW` although `μ_in = r + t` moves: `r` cancels through `η` (the corner test cannot see this).
- *What `L` does.* For `σ_h1` with `{T,V}` held: `σ_in` is lifted with envelope `w ≤ p+b`, `w ≤ p`, `w ≤ r`,
  `w ≥ −½ + p`; `μ_in = r` and `μ_b_in = 0` resolve; `σ_h1 = −½` resolves with duals `{8,12,19,20}`, `η = −1` on
  `μ_b_in`, and a witness affine in `(p,b,r,u,w)` valid on the whole envelope: the certificate never uses the value
  of `σ_in`. For `μ_h1` with `{T,U}` held, `σ_in` and `σ_h1` are lifted and `μ_h1 = −1` resolves
  (`{8,12,17,24,26}`).
- *One pass on the full box* (all six free, upper cuts from the 64 corners): `μ_in = r + t`, `μ_b_in = 0`,
  `μ_b_h1 = 0`, `σ_out = −1`, `μ_out = −1`, `μ_b_out = 0` resolve with no `w`-term, so their least supports
  (`{E,T}`, and `∅` five times) are read off at once; the three piecewise stages are lifted. With upper cuts from the
  `2|O|+2` axis points only, the lower witness of `μ_h1` does not exist on the looser envelope and the pass stops
  there (the per-field supports above are unchanged). Envelope generation affects completeness only; a polynomial
  generator that always suffices is **OPEN** (Farkas cuts separated at vertices of `Ω` are the candidate; not built).

**Theorem 2.12 (hardness). PROVED** (reductions; checked on small instances, `toys.py` H1, H2).
- (H1) *First field, non-nested box, in `|G|`.* Given positive integers `a_1..a_G`, `ε = 1/(2 Σ a_i)`:
  maximise `y` subject to `y ≤ 0`, `y + Σ z_i ≤ G − ε`, `−z_i − a_i μ ≤ −θ_i`, `−z_i + a_i μ ≤ θ_i`,
  `θ ∈ [−1,1]^G`. Always feasible; `y*(θ) = min(0, G − ε − min_μ ‖θ − μa‖₁)`; `y*` is invariant iff `a` has no
  partition. So first-field invariance on a two-sided box where a group moves two rows in opposite directions is
  co-NP-hard.
- (H2) *Later field, nested box, one group.* For a 3-CNF `ψ` with `N` variables and `m` clauses there is a lex LP with
  fixed normals, `O(N + m)` stages and a single RHS parameter `θ ∈ [0,1]` entering one row `τ_0 ≤ θ`, whose last
  stage is invariant on `[0,1]` iff `ψ` is unsatisfiable. So exact later-field narrowing is co-NP-hard already for
  `|G| = 1`, and the `2^k` pieces of P305's tent chain are not an artefact of enumeration.
- With GIVEN P166 verdict 4 (nested and constant prefix: two solves, polynomial) the frontier is sharp on both axes,
  with this qualification: H1 is **weak** co-NP-hardness (PARTITION with binary `a_i` puts large coefficients in the
  normals; the engine's normals are small), H2 is **strong** (coefficients 2, 8, 7/2, 3).
- Membership in co-NP (a counter-world of polynomial bit size exists at a vertex of the cell arrangement) is the
  standard argument, not written out: **sketched**.

*Proof of H1.* By LP duality `min_μ ‖θ − μa‖₁ = max{s·θ : ‖s‖_∞ ≤ 1, a·s = 0}`. If `σ ∈ {±1}^G`, `a·σ = 0`, then at
`θ = σ` the maximum is `≥ σ·σ = G > G − ε`, so `y* = −ε ≠ 0 = y*(0)`. Conversely if `y*(θ) < 0` for some `θ` in the
box, some `s` has `s·θ > G − ε`, so `|s_i| > 1 − ε` for all `i`; with `σ = sign(s)`,
`|a·σ| = |a·(σ − s)| < ε Σ a_i < 1`, so `a·σ = 0`. ∎

*Proof of H2.* Stages, each "maximise the new variable under its rows" (`min` of affine forms of earlier variables;
`max(0,h) = h − min(h,0)`): `τ_0 ≤ θ`; tent steps `τ' ≤ 2τ`, `τ' ≤ 2 − 2τ` (so `τ' = T(τ)`); bits read at even
iterates, `g_i = clamp(8·T^{2i}(θ) − 7/2, 0, 1)`; `p_i = min(g_i, 1 − g_i)`; `c_j = min(1, Σ literals of clause j
in g)`; last stage `f = min(0, m − ½ − Σ_j c_j + 3 Σ_i p_i)`. Only the row `τ_0 ≤ θ` depends on `θ`, and it loosens:
nested. (i) Every assignment is realised exactly: code true as the itinerary block `RR`, false as `LR`, and let
`y_{2N} = 2/3`, `y_i = y_{i+1}/2` (symbol `L`) or `1 − y_{i+1}/2` (`R`). Then `T(y_i) = y_{i+1}`, and at every read
position `y_{2i+1} ≤ 7/8` because `y_{2i+2} ≥ 1/4` (it is `≥ ½`, or half of an `R`-position value `≥ ½`, or `2/3`),
so `y_{2i} ≤ 7/16` or `≥ 9/16` and the clamp returns the bit. (ii) If `ψ` is satisfiable, `f = −½` at the code point
of a satisfying assignment and `f(½) = 0` (`g_0 = ½`, `p_0 = ½`): not invariant. (iii) If `f(θ) < 0` for some `θ`:
`Σ c_j − 3Σ p_i > m − ½` with `c_j ≤ 1` gives `p_i < 1/6` and `c_j > ½`; rounding `g` to the nearest vertex changes
each literal by less than `1/6`, so each clause sum stays `> ½ − 3/6 = 0`, hence `≥ 1`: `ψ` is satisfiable. So
`ψ` unsatisfiable iff `f ≡ 0 = f(0)`. ∎

**Delimitation.** Polynomial and exact: nested with constant prefix (corner); one affine piece with one free group
or an affine selection (`AW`); least supports of every stage resolved on the full box (`L`). Exponential in `|O|`:
exact one-piece (corners); in the number of pieces: exact enumeration. Unavoidable unless P = NP: everything else.

### 2.7 (f) Alternatives that are not RHS shifts

| Alternative | Sound treatment | Cost |
|---|---|---|
| Branch flip, same normal (CLT ↔ LLN form) | embed the two points in the RHS interval between them (a larger family, Prop 1.4 e) | none |
| Branch flip / finite family, other normals | add every alternative's rows, each *deletable* (`[β, +∞]`); by §2.3.3 the duals avoid all rows of the free flipping groups and the witness satisfies all alternatives at once. Exact: enumerate `∏ k_g` joint assignments. One flip at a time gives only core witnesses (Prop 1.4 d) | `O(1)` rows per alternative; exact is exponential |
| Normal-changing parameter `a_i(τ) = a_i⁰ + τ a_i¹`, `τ ∈ [τ_l, τ_u]` | the two endpoint rows, both deletable: for a witness constant in `τ`, `a_i(τ)x ≤ b ∀τ` iff it holds at both ends | 2 rows |
| Row-free premise (UNIFORM_IDS, SDE clocks) | a declared field scope: `X ∈ supp(c)` iff `c` is in scope, or `c` reads a scoped field through a pin (Thm 1.5) | `O(1)` |
| Guard | outcome constant on the box: for a comparison of certified affine forms, the sign of `min` / `max` over the box (strict where the guard is strict); only the groups needed for constancy enter the support, not the supports of the values read (Prop 1.6) | `O(|O|)` per guard |
| Desiderata fallback (order → enforced → rejected) | enforced at nominal: the witness gives feasibility and (★) boundedness on the box, so no fallback (GIVEN P166 b for the nested case). Rejected at nominal: re-validate the infeasibility tree (`emptyOk`, strict) on the box. Order mode: the `violated` test is a guard on the order solve's forms | as §2.5 |
| Fixed-point sweeps | unroll the nominal trace; frozen reads are pins (Thm 1.5); the settle test is a guard on forms (equality of two affine forms on the box is symbolic). Parametric re-validation of the `FixedPoint` certificate: **OPEN** | per sweep |
| Sampled envelope | per sample ray a separate derivation; support = union over the samples; the claim is about the samples only | × samples |
| Cross-solve pin | value-form composition (Prop 1.6) when the pin is certified affine on the box, else the union rule (Thm 1.5) | substitution |

### 2.8 (g) Cost model

Per solve: `m` common rows, `a` arms, `n` variables, `K` stages, `G` groups reaching the solve, `T ≥ K` proof nodes,
`F_u` fields left piecewise by the full-box pass. `LP(v, r)`: one LP with `v` variables and `r` rows.

- **One certifying derivation** buys (ANATOMY 0.1: every derive already captures a `SearchCertificate` per final
  solve with *selected-piece* duals; union-valid stage duals are built afterwards in 0.25 s on Llama dense, 20.7 s on
  V4.1; P153 e is stale): the rows with their provenance, `Uniqueness.lex` trees, the point, arms, pruning traces,
  i.e. everything §2.5 re-validates, and the starting basis for every LP below.
- **Forms** from a dual system: `O(K·(s̄ + K)·G)` rational operations (`s̄` = dual support size). No LP.
- **Single-piece pass on a box** (interior dual + witness): `K` stage LPs + 1 witness LP
  `LP(n(1+|O|) + (m+a)|O|, (m+a)(1+|O|))`, or with a basis one sparse factorisation and `|O|+1` solves; then
  `(m + a + T)·|O|` exact evaluations. Corner-exact variant: `2^|O|` feasibility LPs.
- **One `L` run on `box_O`**: `2K` witness LPs of size `LP(n(1+z) + (m+a)q, ·)` with `z ≤ |O| + K`,
  `q ≤ 2|O| + (cuts)` **when the first witness robustly satisfies an arm of every disjunction** (MLP-Adam: measured
  12 = 9 + 3 and 11 = 9 + 2); in general `find` recurses over the arms of each disjunction the witness misses, worst
  case `∏_d |arms_d|` LPs per stage (fixing the arms from the nominal point removes the recursion and is less
  complete). Plus `(2|O| + 2)·K` stage LPs for the upper cuts, and the exact verification: one small LP over `Ω` per
  row and per witness once `Ω` is not a box (`(m + a)` per witness; affine maxima when it is a box).
- **Whole solve**: `1 + F_u·G` `L` runs (deletion filter per piecewise field), all fields of a run shared; divide and
  conquer (QuickXplain, LITERATURE) lowers `G` to `O(|R| log(G/|R|))` calls per field.
- **Whole derivation**: sum over the `S` distinct solves (memoised solves once), plus `O(1)` per guard and renderer.
- Shared across fields: dual systems, value forms, witnesses, envelopes (one run resolves every stage at once).

**MLP-Adam (measured, one thread, pure Python + HiGHS).** `S = 1`, `m = 54`, `a = 26`, `n = 30`, `K = 9`, `G = 6`.
Full-box `L` pass: 12 witness LPs, 0.55 s (6 of 9 stages resolved). One 9-stage run on `{P,B,E,U}`: 11 witness LPs +
10 lex solves, 0.19 s. Deletion filter for the 3 piecewise fields: `3·6 = 18` runs. Brute force over all 64 subsets,
both tests, 5 stages: 8.9 s. Release sizes are another agent's measurement; the formulas above are the prediction.

### 2.9 Pseudocode

```
NARROW(solve):                                        # one solve of a certifying derivation
  require: nominal Uniqueness valid; mode not abandoned; (★) solvable on common rows for every stage   # §2.4
           else: every field of the solve keeps every group; return
  H ← LIFT(box_G)                                     # all groups free
  for field c with composite r·H + r₀ free of w:  Supp(c) ← {g : coefficient of θ_g ≠ 0}     # least support
  for every other field c:                            # piecewise on the full box, or the pass stopped
      R ← G
      for g in G by increasing credit:                # Prop 3.2
          if CONST(c, LIFT(box_{G∖(R∖{g})})):  R ← R∖{g}
      Supp(c) ← R
  guards, fallback, pruning: re-validate on box_{G∖Supp} as in §2.4-2.7      # OPEN: which groups go back on a
                                                                              # failure, and the re-check, are not specified

LIFT(box_O):
  Ω ← box_O; H ← forms of the pins
  for k = 1..K:
      if LP_res(k) feasible and its rationalised solution passes the exact check:  H_k ← x_{o_k}(ζ)
      else:
          U ← dual bounds of stage k from lex solves at centre, nominal, axis ends (corners if |O| small)
          x(·) ← witness LP (prefix identities, robust feasibility), maximising x_{o_k} at the centre
          if none: return H (stages ≥ k unknown)
          Ω ← Ω ∩ {x_{o_k}(ζ) ≤ w_k ≤ u(ζ) for u ∈ U};  H_k ← w_k
  return H

CONST(c, H): r·H + r₀ has no θ_O- and no w-coefficient and equals the nominal value
exact check: every "∀ζ ∈ Ω: e·ζ + e₀ ≤ 0" by an exact dual of max_Ω e·ζ; (★), identities and signs symbolically
AW (§2.6.4: Thm 2.9, trees allowed); its common-row restriction = LIFT that returns at the first unresolved stage
B = AW with x := x_J;  R = AW with given trees and witness
```

### 2.10 (B) Massive degeneracy, and when to enumerate

**What the engine solves [ANATOMY 0.2, A.1.4].** Per axis, a single leaf with stability disjunctions only; each
stage is fixed at the bound of an exact rational dual (no basis is stored); the desiderata are a guard on the
evaluated point. The 54 + 9 row MLP-Adam problem of P153 / P166 used in §2.3-2.6 is the *certified union problem*
built afterwards. Both fit §2.0; for the shipped path the mode guard ("no desideratum violated on the evaluated
point") must in addition be constant on the box (§2.7; as forms of max-affine evaluated scales this is **OPEN**,
enumeration below covers it exactly).

**Degeneracy [ANATOMY C.3]: 960 of 962 rows tight at rank 402 on Llama dense (59 of 63 on MLP-Adam).**

**Proposition 2.13. PROVED.** Let `J` be a basis at the nominal point and `i ∉ J` a row tight there. Its slack along
`x_J(θ)` is a linear form `ℓ_i(θ) = (B_i − a_i X_J)θ` with `ℓ_i(0) = 0`. The critical region of `J` is the cone
`{θ : ℓ_i(θ) ≥ 0 ∀ tight i ∉ J} ∩ {non-tight rows}`. A box that is two-sided in `g` lies in it only if
`ℓ_{ig} = 0` for every tight `i ∉ J`; a box one-sided in `g` (`l_g = 0`) needs only `ℓ_{ig} ≥ 0`.

So with ~560 tight non-basic rows a single-basis region around a two-sided nominal is essentially never
full-dimensional (I1 as a nominal-basis test is dead on release models), and three things replace it:
1. **Tightness is only needed on `S⁺`, not on the tight set.** `cell(Λ) = {T_Λ ≠ ∅}` asks the ~250 rows carrying a
   multiplier [ANATOMY C.3: distinct rows in the union-valid `lex` duals] to stay tight and the other ~700 only to
   stay feasible. The witness is found by an LP and is not a vertex (Thm 2.7 b, 2.9). This is the certificate
   re-validation (I2) with a re-derived dual, and it is the right single-piece test.
2. **Duals at a relative-interior point of the box** (Thm 2.8.1). This is exactly what a lexicographic or generic
   perturbation would do, with the perturbation direction chosen by the box; it is provably the best dual choice.
   The nominal duals (HiGHS's, repaired by `exact_dual`) are one arbitrary member of a large optimal dual face.
3. **One-sided families anchored at the nominal corner.** For a one-sided group the nominal is a vertex of the box
   and Prop 2.13 asks an inequality, not an identity: the conservative-alternative families (LLN form: tightening
   only) are the favourable case; two-sided intervals straddle every tie (`σ_in = min(p+b, p, t+r)`), and the tied
   stage must then be lifted (`L`, §2.6.2).
What these certify: the prefix up to the field's stage is one affine piece on the box (1-2), or the field's own bound
chain is, with the piecewise earlier stages as envelope parameters (`L`). What they cannot: §2.6.4.
Degeneracy also explains why P153's prefix replay charges ~250 rows by the last stage: it charges the cumulative
`S⁺`; `L` charges only the chain a field's certificate uses (`σ_h1`: `{8,12,19,20}`).

**Exact enumeration.** Let `𝒢_LP` be the premises read in `P1` that have a declared *finite* family, `k_X = |A(X)|`.

**Proposition 2.14 (enumeration is exact and trivially sound). PROVED relative to the enumerated family and to
Lemma 1.10** (the names outside `𝒢_LP` that stay charged are the union `Q` of the read logs of all enumerated worlds,
not the nominal log). Run the engine at every world of
`∏_{X ∈ 𝒢_LP} A(X)` (the other premises nominal). From the table world ↦ emitted coefficients, the bad difference
sets, hence all minimal supports of every field (Prop 1.4 b), are read off exactly, with guards, fallback, fixed
points, eps minima, envelopes and solver policy included, because the real derivation is re-run. Cost:
`(∏ k_X) × t_derive`; with a time budget `T` and binary families it is affordable iff `g ≤ log₂(T / t_derive)`.

| Model [ANATOMY C.1] | `t_derive` | `g` for `T` = 10 min | `g` for `T` = 1 h | `g` for `T` = 8 h |
|---|---:|---:|---:|---:|
| Llama dense (834 × 402, 78 stages) | 4.6 s | 7 | 9 | 12 |
| V4.1 (5748 × 2039, 150 stages, 4 axes) | 139 s | 2 | 4 | 7 |

On Llama dense only two names are read in LP-build rule calls [ANATOMY B.2]: four derivations, `4 × 4.6 s = 18 s`.
This is **arithmetic** on ANATOMY's `t_derive`, not a run: neither name has a declared family (`activation alignment`
is "not even declared" there) and the engine has no interface to run an alternative world of a `Stated`. So for the
release models the affordable exact route **is** enumeration, *provided* the family is declared per name and a flip
interface exists.

**Executed enumeration on the global knobs. NUMERICAL** (the prototype's, `nar/proto/PROTO.md` §7 and summary item
7; not my run). Re-deriving and re-rendering under every joint combination of the global `Assumptions` knobs that
have a written other value: on Llama dense none of the 7 knobs moves any of the 273 coefficients, in either gauge,
over all 32 joint worlds of 5 knobs plus single flips of all 7; on the grid transformer `activation_alignment` moves
4 of 133 (the `eps` of `W_q0`, `W_k0`, `W_q1`, `W_k1`) and nothing else moves. Limits: one alternative value per
knob; 7 of the 402 single-knob ablations the engine enumerates on Llama dense; `vocab` cut from 50304 to 1024. It
says these families' other values are inert on that graph, not that the names are proved, and by Lemma 1.10 the
charged remainder must be read off the logs of all enumerated worlds.
- **The caveat is the family, not the algorithm.** `{all occurrences nominal, all flipped}` is adequate only if the
  premise fails uniformly over its occurrences (`norm eps dominance`: 86 sites). If occurrences can fail
  independently, the adequate family is the product over occurrences (`2^86`), and enumeration is out; then the box
  tests take over with one coordinate per occurrence and one *name* per group (a name is in `R` iff all its
  coordinates are nominal): the number of test runs stays `O(names)`, the LP grows with the number of coordinates
  (`n(1+z) + (m+a)q` variables, `z` = coordinates: about `2.8·10⁵` for Llama dense with `z = 118`, sparse; HEURISTIC,
  not run).
- A name with **no** written alternative (30 of 43 rule readings, coordinator's count from ANATOMY) has the universal
  family: neither enumeration nor any LP test can drop it from a `P1` field; only a declaration or a proof can.
- Enumeration verifies the implementation (HiGHS path, budgets, policy B), not the specification: stronger evidence
  for "what the engine emits", and it sidesteps §2.4's specification question.
- Polynomial tests are needed only where `∏ k_X` is large: many LP-reading names, occurrence-level families, interval
  families (continuous), or V4.1 / K3-size derivations.

## 3. Status semantics after narrowing

**Entry of a coefficient.** `𝓡(c)` := the **up-closure of the sets the test accepted** (sound by Prop 1.4 a; the
implemented test need not accept an up-set, §2.6.2). For `R ∈ 𝓡(c)`:
`prem_R(c) = R ∪ {FA(X) : X ∉ R, X not proved} ∪ {NC_R}` plus the scoped row-free premises and the issues in scope.
`NC_R` is the narrowing certificate of the accepted set below `R` (credited when a Lean-checked checker accepts it,
like `uniqueOk`); it depends on `R` and is absent for `R = 𝒢`.
Credits are ordered `stated < derived (uncredited claim) < proved`.

**Levels.**
- `undetermined`: the nominal value is `Undetermined`. Unchanged.
- `conformance-failed`: an executed miss is charged to `c` (below).
- otherwise `level(c) = max_{R ∈ 𝓡(c)} min_{Y ∈ prem_R(c)} credit(Y)`: `stated` if every certified support keeps a
  stated premise (or a stated `FA`, or an issue in scope); `derived` if some support has none but keeps an uncredited
  claim; `proved` if some support has only credited claims, proved family adequacies and a credited `NC`.
- `gauge / convention` **is needed** (GIVEN, P153 d): a field whose value is fixed by the gauge and reads nothing
  (`MultiplierFree` multiplier) has empty support by `rfl`; it is reported outside the proved share.
- A `charged` **marker is needed**, per premise in the entry, not as a level: `necessary` (a counter-world exists:
  the premise is in the core), `not dropped` (the test could not drop it: over-approximation), `no family` (universal
  family). Only the first is certain to matter; the other two say where a sharper test or a declaration would help.

**What the entry lists.** The chosen support by name with the three markers; the dropped unproved premises with the
credit of their family adequacy; the test that certified it (`AW`, `L`, re-validation) and the box; the derivation-
level line "stable given {…}" (§1.5) separately.

**Proposition 3.1 (monotonicity). PROVED.**
- (M1) Discharging a premise never worsens a coefficient: `𝓡(c)` does not depend on credits, `prem_R` changes only
  by losing `FA(X)` when `X` is proved, and `max min` is monotone in each credit.
- (M2) `c` leaves `stated` iff some certified support has no stated premise, no stated family adequacy and no issue.
- (M3) A stronger test (a larger `𝓡`) never worsens a level. **At fixed adequacy credits** a larger family never
  improves a level (Prop 1.4 e); a larger family can improve it only by raising the credit of its adequacy (§1.5
  enlarges the CLT family for exactly that reason).

**Proposition 3.2 (which support to show). PROVED for a monotone test.** Assume the test itself accepts an up-set
(true of an ideal `L`; not proved for the implemented `LIFT`), `credit(FA(X)) ≥ credit(X)` for every `X` (`FA(X)` is
weaker than `X`), and all `NC_R` have one credit `ν` (then every level is capped by `ν` except through `R = 𝒢`, which
the filter's starting point covers). The deletion filter that tries to drop premises in order of increasing credit
returns a support attaining `max_R min_{prem_R} credit` over the sets the test could certify. Without monotonicity
it returns a sound support with no optimality claim.

*Proof.* Let `t` be the optimum, attained by `R*`. When a premise `X` of credit `< t` is tried, only premises of
credit `< t` have been dropped, none of them in `R*`; so the current set minus `X` contains `R*` and is certified.
Every premise of credit `< t` is therefore dropped; its family adequacy is in `prem_{R*}`, so has credit `≥ t`; and
dropping a premise of credit `≥ t` replaces it by an adequacy of credit `≥ t`. ∎ (The displayed list may change when a credit changes; the level
is monotone by M1.)

**Conformance misses.** Today `verification.failed` puts every miss on every coefficient. A miss is an executed
readout `m` (a predicted scale, itself a field with a certified support) that disagrees with measurement. By the
contrapositive of Thm 1.2, for every certified `R_m` some member of `prem_{R_m}(m)` is false: a premise of `R_m`, **or
the family adequacy of a dropped premise** (and then that premise too), **or the narrowing certificate**, or a
credited claim or the bridge. Rule: for one certified `R_m` (any one is sound: each contains a false member),
suspects := `R_m ∪ {FA(X), X : X ∉ R_m, FA(X) not proved} ∪ {NC_m if not Lean-checked}`, a credit below `stated`, and
the level formula is unchanged: `c` is `conformance-failed` iff **every** certified `prem_R(c)` contains a suspect; a
coefficient with a certified `prem_R` free of suspects keeps its level. M1-M3 still hold; with no proved adequacy
every dropped premise is a suspect and the rule degenerates to today's, which is the honest outcome. If `Supp(m)` contains only proved items, the miss contradicts a credited claim or the bridge:
flag the whole derivation.

### 3.1 (C) Blanket premises: scope by reachability

Most names charged today are not readings with an alternative form [ANATOMY B.2: on Llama dense, of 51, two are read
in LP-build rule calls and 13 are schedule / renderer names; the rest are op-level lists, optimizer descriptor,
graph / structure, inputs, solver policy, guards]. Three kinds, with different semantics:

1. **Truth-apt with an alternative** (a written other branch, `over`, an interval): a family; §2 or §2.10.
2. **Truth-apt, blanket** (an op-level `Primitive.stated(op)` condition, an optimizer-descriptor assumption): no
   alternative form, so the universal family, and by Thm 1.8 dependence **is** reachability: `X ∈ supp(c)` iff `c` is
   in the slice of a step that uses what `X` qualifies. This needs one declaration per name: the pairs
   (op, phase ∈ {forward, change, backward, schedule, render}) whose rule calls it qualifies. Every value those calls
   produce carries `X`; a forward / change scope puts `X` in `Q_1`, hence on every `P1` field of the solves that read
   the op's rows (all of them, absent a family); a backward scope puts it on `lr`, `eps`, `wd` of the parameters
   upstream along the gradient flow (what `provenance.backward_regimes` already computes [ANATOMY A.1.6]); an
   optimizer-descriptor name enters where the update gain enters the `μ` rows (`P1`) and at the `lr` / `eps` entry.
   Without the declaration the name stays on everything (today's behaviour; sound).
3. **Not truth-apt**: solver policy (objective order, `non-lazy tensors` as the desideratum that *defines* maximal
   update, canonical choices), declared inputs (`declared P_eff`, traced power laws), structure flags proved from the
   graph. They cannot fail, so they are not premises: they are part of the statement of *what* is derived. Report
   them once per derivation as its conditions (as the gauge is reported), outside every coefficient's weakest link.
   A name is of this kind only by an explicit classification (ANATOMY D / R11D); a policy name that hides an
   assumption about the network (e.g. a "nondegenerate reads" that asserts attainment) is of kind 2.

Monotonicity (Prop 3.1) is unchanged: kinds 2 and 3 only change which names are in `prem_R`, never the formula.
A coefficient leaves `stated` only when every kind-1 and kind-2 name in its best support is discharged; on Llama
dense that set contains, for every `P1` field, at least `norm eps dominance` and the forward op-level names.

## 4. Lean

**Reuse.** Per fixed world: `holdsAt_sound`, `disjOk_sound`, `boundOk_sound`, `emptyOk_sound`, `proofOk_sound`,
`bndOk_sound`, `lexMaxS_of_lexOk` (Thm 2.9); `combine_le`, `evalR_fixed`, `evalR_cast`, `evalR_clean` (weak duality,
Thm 2.3 a); `stepOk_sound`, `stepsOk_sound`, `lexMax_lexLE` (single leaf); `implicationOk_sound`,
`pruningCheck_sound` (pruning on the box); `searchTree_empty`, `searchCheck_sound` (rejected mode);
the induction `key` inside `lexMaxS_order_free` (uniqueness of lex values); `fixedPointCheck_sound` (sweeps).

**New, small.** (1) `affMax_le`: for an affine form over a box given by rational ends, its value at any point of the
box is at most the computed maximum. (2) `lexMaxS_unique`: two `LexMaxS` points agreeing on `fixed` agree on `order`.
(3) the abstract layer: `Supports`, `status_sound`, `supports_mono`, `supports_comp` (Thm 1.2, 1.4 a, 1.5): order
theory, no arithmetic.

**Statement shape of the main theorem** (rational worlds first; a real-`θ` version needs `Feasible` over real bounds
and the same proof of `combine_le`):

```lean
structure PUniqueness where
  u : Uniqueness                              -- nominal rows, disjunctions, proofs, pins, order, point
  rowShift : List (List (Nat × Rat))          -- per row: coefficients of θ in its bound
  altShift : List (List (List (Nat × Rat)))   -- per disjunction, per alternative
  pointShift : List (List (Nat × Rat))        -- per variable: q(θ) = q + Qθ
  box : List (Rat × Rat)                      -- per group

def PUniqueness.at (p : PUniqueness) (θ : Nat → ℚ) : Uniqueness      -- bounds and point evaluated at θ
def InBox (box : List (Rat × Rat)) (θ : Nat → ℚ) : Prop
def paramLexOk (p : PUniqueness) : Bool        -- uniqueOk's row, disjunction and lex checks, each comparison
                                               -- replaced by the exact maximum of its affine form over the box
theorem paramLexOk_sound (p : PUniqueness) (h : paramLexOk p = true) (θ : Nat → ℚ) (hθ : InBox p.box θ) :
    let u := p.at θ
    LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) ∧
    ∀ y : Nat → ℝ, LexMaxS u u.lp.pins u.lp.order y → (∀ j ∈ u.lp.pins, y j = ((u.lp.at j : ℚ) : ℝ)) →
      ∀ t ∈ u.lp.order, y t = ((u.lp.at t : ℚ) : ℝ)

theorem field_invariant (p : PUniqueness) (h : paramLexOk p = true) (t : Nat) (ht : t ∈ p.u.lp.order)
    (hslope : p.pointShift.getD t [] = []) (θ : Nat → ℚ) (hθ : InBox p.box θ) (y : Nat → ℝ)
    (hy : LexMaxS (p.at θ) (p.at θ).lp.pins (p.at θ).lp.order y)
    (hpin : ∀ j ∈ p.u.lp.pins, y j = (((p.at θ).lp.at j : ℚ) : ℝ)) :
    y t = ((p.u.lp.at t : ℚ) : ℝ)
```

It verifies what the engine computes when `p.u` is the checked-in `Uniqueness` of the solve (`Solver.<Model>.unique`)
and the shifts are the recorded alternatives of the freed premises. First instance: MLP-Adam, row 16 free
(GIVEN P166 verdict 17, with `q` piecewise in `z`: two polytopes, §2.6.3), then the `{T,V}`-held certificate for
`σ[W_h1]`, which needs the lifted layer: a `StageCert` list (resolved: duals + witness over `Ω`; lifted: cuts) and
the induction of Thm 2.11, mirroring `stepsOk_sound`.

## 5. Not proved, or not done

1. Output-sensitive exact enumeration for `|O| ≥ 2` under degeneracy (complexity OPEN); the segment case is proved.
2. A polynomial envelope generator for `L` that never loses the full-box pass (axis sampling does on MLP-Adam);
   Farkas-cut separation is proposed, not built. Soundness does not depend on it.
3. Thm 2.9 with `split` / `empty` nodes is proved but not exercised: MLP-Adam's proofs are leaves; the prototype uses
   common-row duals and one arm per disjunction for the whole polytope.
4. "The witness LP is infeasible" is a float (HiGHS) verdict: failures of `AW` / `L` are NUMERICAL, successes are exact.
   On MLP-Adam the `AW` failures are confirmed independently by the corner criterion (also float feasibility LPs).
5. Membership in co-NP for Thm 2.12 is sketched. Hardness in the number of leaves was not studied.
6. Parametric re-validation of the `FixedPoint` certificate and of the order-mode `violated` guard: only the reduction
   to guards on forms is given. Sampled envelopes: union over samples only.
7. Real-valued `θ` in Lean; nothing was formalised.
8. Whether the release premises give nested groups, which groups are two-sided, and the credit of each family
   adequacy: not assessed here (occurrence binding does not exist yet, GIVEN).
10. (NF) of Cor 1.9 is not established: four candidate backward → `P1` edges (three from ANATOMY, unverified there
    too; the evaluation inside `settle` from the referee's code reading); the
    taint check that would establish it is specified, not built.
11. The mode guard of the shipped path (desiderata checked on the evaluated point) as value forms on a box.
12. §2.10's LP size for occurrence-level boxes on release models is a formula, not a run; nothing here was executed
    on a release model. Release facts are ANATOMY's.
9. Decisions for the owner, not theorems: the specification of the unbounded losing leaf (§2.4); the
   per-coefficient / derivation-level split of §1.5; and §3.1's kind 3, i.e. moving policy and declared-input names
   (`traced power laws along width`, which asserts something about the network, `nondegenerate reads`, order and
   desideratum policy) out of every coefficient's weakest link.
13. (NA) of Cor 1.9, and the up-closure of the implemented `LIFT` (Prop 3.2), are not established; `L` with a proof
    tree per stage is specified, not built.

## 6. Files (this directory)

`mlp.py` (parser of `Solve0.lean`), `lexlp.py` (exact lex solve, dual systems, value forms), `witness.py` (robust
affine-witness LP and its exact verifier), `staged.py` (`AW` and `L`), `run_mlp.py` / `.out` (all 64 subsets),
`corners_mlp.py` / `.out` (corner criterion, LP counts, full-box pass), `controls_mlp.py` / `.out` (P153 controls,
nominal vs interior dual systems), `toys.py` / `.out` (T1, T2, separations, H1, H2).
