# An axis calculus for the frontend and graph: roles, extents, layouts and per-axis growth (2026-12-11, read-only research)

Inputs here: `BRIEF.md`; censuses `census_trace.md` (frontend 1-4534), `census_builder.md` (4535-10287), `census_axes.md`
(everything outside the frontend, Lean included); `archaeology.md` (axis bug history); `torch_prims.md` (what torch's own
decompositions give a generic index-map rule); two independent designs, `design_A.md` (index algebra) and `design_B.md`
(units of measure); `adversary_A.md`, `adversary_B.md` (each breaks one design); `worked_cases.md` (calculus-neutral
hand traces of the shipped path); `bug_hunt.md` and `verify_findings.md` (suspected bugs, then an independent re-check);
`referee.md` (a cold referee of a first draft that never saw the designers' reasoning; §9). Master c2b094b52a. Nothing was
run. Labels: QUOTED (path:line), PROVED (argument given, not machine-checked), CONJECTURE. Line counts are spans
(definition line to the next definition, docstrings included) unless marked "grep". Stage 1 = the precedent's Defn IR,
built on `origin/claude/stage-1-primitive-definitions-dfglea` (`tensor_engine/defn/`, `Core/Term.lean`); it is a given.

## 0. Verdict

1. **Worth building, as stage 1 lifted to the graph, for soundness and one source of axis facts; not for lines.** Every
   tensor axis becomes a word of *atoms* (sort, extent expression, origin); each data-movement op is one of seven index
   instructions whose typing rule is a Lean definition with a proved extent theorem; roles, executor layout and derived
   growth are functions of the typed graph. What it buys (CONJECTURE unless marked):
   - **The largest recurring axis-bug class becomes unrepresentable.** 15 of 30 recovered axis fixes (14 distinct gaps:
     #697 and #702 are one) are identity-by-name, identity-by-size, "position axis = axis 1" conventions, lost merge or
     layout lineage, or never-compared extents (#702/#697, #517, #505, #429, #425, 3b82c3f, 54fb05e, #267, the #279
     fuzzer row, task 81's TP spaces, `Layout.along`, dbef94b, task 100's GQA n_kv = n_rep, #420); 4 more a
     by-construction check or the binding witness catches; 11 are untouched (read-set content, dependence, a leaf-growth
     consumer, tooling, non-axis). `archaeology.md` §2 as reclassified by the referee (§1.3); fix sizes in lines are a
     weak proxy and are not used for the verdict.
   - **Extents are compared structurally for traced models, for the first time.** Today `check_extents` runs only on the
     hand-built corpus and never on a frontend trace (QUOTED: no `soundness` import in `tensor_engine/`; corpus
     `tests/derivation_grid.py:18`, `tests/test_soundness.py:234-262`; verified, `verify_findings.md` #5); traced extents
     are checked only where they reach an executed shape at the traced sizes (`trace(check=True)`, `frontend.py:1454`).
   - **One definition per fact.** The conv extent formula has four copies (`graph.py:94`, `index_maps.py:387`,
     `primitives/unfold.py:76`, `frontend.py:6394/9398/9440`); "which ops only move entries" four to seven op lists (four
     are entry-move predicates, `frontend.py:599, 652, 3396, 3500`; three broader walkers, `:412, 437, 481`, carry their
     own op lists); the layout-to-position reading eight readers (`census_axes.md` D2: `index_maps.py:216, 262`,
     `counts.py:183, 271`, `soundness.py:113-149`, `validate.py:1070`, `lipschitz.py:298`, stage-1 `term.py:56`); the
     transpose swap five statements (D1); the size-1 "inserted" re-typing seven sites (`census_builder.md` §7.7).
2. **Not a large deletion.** Gross Python deleted ≈1.8-2.2k over stages 2-4 (§5 is the ledger; the census's
   replaceable lines, ≈1.6-1.8k in the frontend plus ≈0.5k elsewhere, are its upper bound, since graph emission stays)
   against ≈0.8-1.0k added (binding table with argument parsing, driver, witness): **net ≈ −0.8k to −1.3k Python**;
   Lean ≈ +1.6k executable, ≈ +3.6k proof. Both designs overstated their deletion by 3-8× (adversaries §7 / A12).
3. **The per-torch-op table is small; most of `frontend.py` is not an op table.** Of 10,287 lines, ≈1.2-1.4k (12-14%)
   is per-op axis / extent / role derivation a generic index-map rule replaces, and ≈0.4k (4%) is executor-layout
   plumbing that becomes one lowering pass once a value carries typed slots. The other ≈80% stays: the graph-equals-model
   oracle (676), tracing and state (740), stacks and depth (636), the user API (702), parameters and tables (619), ids,
   windows and rotary (474), composite-pattern recognisers (≈370), primitive emission and refusals (630 lines of
   `FrontendError` in the builder alone). Two independent counts agree (`census_*` vs `torch_prims.md` §4.3).
4. **Design B's units of measure already exist** (`Mono` is the free Q-module on axis names, `exponents.py:317-490`,
   Lean `Rules/Exp.lean:18`). What survives of B is a ≈150-line core *checker* of a growth substitution found in Python,
   folded into the calculus (§2.4). Its other claims (fewer measurements, splits recovered by unification, rational
   exponents from relations, expected extents as units) broke (`adversary_B.md` A2, A7, A10, A11).
5. **What it does not do** (§8): leaf growth stays read from the builds (a stated premise, now per leaf instead of per
   axis); the torch-op to instruction binding stays a ≈50-row table checked at runtime, not proved; read *relations*
   (prefix, window, RoPE partner, mask emptiness: 6 of the 30 history rows and the largest fixes) stay with
   `Reads.lean`; routed MoE dispatch couples the batch atom and needs a stated premise; after stage 2 the core-less path
   refuses models whose extents the core derives (§2.5), an owner-visible product change.
6. **Top engine findings (§6, unexecuted, re-checked by `verify_findings.md` and the referee).** A1: a sliding-window
   mask whose window covers every traced key count is classified causal with no stated premise (a coefficient error
   when the attended length is a scaling axis and deployment exceeds the window). A2: AlexNet/VGG heads
   (`AdaptiveAvgPool2d((6,6))` then flatten or view) are refused in every spelling (an int-vs-tuple predicate mismatch).
   A3: no extent of a frontend-traced model is ever compared by `check_extents`; conv / pool / reshape / transform extents
   are not even compared on the corpus. All fixable now without the calculus (stage 0).

## 1. Census

### 1.1 `frontend.py` (10,287 lines)

| region / category | lines | per-op? | a generic index-map rule |
|---|---|---|---|
| 1-4534 a. fx tracing, isolation, state, RNG | 740 | ≈7% | stays |
| b. graph-equals-model oracle | 676 | ≈16% (dropout / cast / draw emulation) | stays (it must not read the calculus) |
| c. stacks, repeated blocks, depth | 636 | ≈6% | stays (`_carried` partly) |
| d. composite-pattern canonicalisation (norms, rotary, conv refold, grouped softmax, broadcast ranks, cat pieces) | 542 | 100% pattern | ≈170 go (`_explicit_broadcast_ranks`, `_piece_range`, `_keeps_entries`, `_rotate_half_sign`); norm / rotary recognisers need stage 1's term, not axes |
| e. name tables (30 sets, ≈270 entries) | 77 | 100% | ≈50 go (8 sets answer "does this op only move entries") |
| f. axis / extent / layout bookkeeping (`Axis`, `canonical_extent`, storage blocks, built sizes) | 458 | ≈16% | ≈75 per-op + ≈65 extent algebra go; storage matching shrinks |
| g. API, init, groups, multipliers | 702 | 0 | stays |
| h. refusal text | 71 | text only | follows the types |
| i. other (P_eff probe, parameter-map probe, walkers) | 632 | ≈40% | stays |
| **subtotal 1-4534** | **4,534** | ≈330 op-keyed lines + 542 pattern recognisers | **≈360 (8%): d 170 + e 50 + f 140** |
| 4535-10287 P. pure index / shape handlers (40 methods) | 1,343 | yes | ≈530 axis/role/extent lines |
| C. compute ops mapped to primitives (43) | 1,395 | yes | ≈175 |
| O. dispatch (`visit_materialized` 389, `call_function` 325) and observability | 1,048 | dispatch | stays (shrinks with the tables) |
| R. parameters, tables, gathered | 619 | | 219-line parameter-view lineage (5630-5848) CONJECTURE: same rule |
| I. ids, windows, rotary, selectors | 474 | | stays |
| X. axis / extent / layout infrastructure | 446 | generic | ≈150 lineage plumbing go; ≈124 layout methods become the lowering |
| L. laws, probes, per-build reads | 260 | generic | leaf reading stays; derived axes stop being read |
| S. streams | 168 | | stays |
| **subtotal 4535-10287** | **5,753** | ≈115 torch names handled specially; 409 raise statements / 630 lines | **≈855 (15%), ≈1.07k with the parameter-view lineage; + ≈0.4k layout plumbing** |

Sources: `census_trace.md` §1-2, `census_builder.md` §1, §8 (sums checked by awk in both; per-row replaceable figures
CONJECTURE). Independent cross-check: the view / shape / index / pad handlers total ≈1,440 lines, of which 45-55% is
mechanical given digit provenance and extent expressions (`torch_prims.md` §4.3), ≈7% of the file.

### 1.2 Axis bookkeeping outside the frontend (`census_axes.md`)

| where | lines | covered by stage 1? |
|---|---|---|
| primitive hooks `axis_links` 520, `index_map` 230, `local_along` 110 | ≈860 | yes, 6 of 44 kinds done |
| `output_layout` 170 (13 defs), `layout_map` 40 (4), `param_roles` 40 (11), `carried` 140, `copy_flow` 70, `multiplicative_inputs` 36, other ≈40 | ≈540 | no; `output_layout`, `layout_map`, `param_roles` (≈250) are this calculus's |
| `index_maps.py` (extents walk `:187-325`) | 685 file, ≈140 extents | no (`index_map` reads are core since #602) |
| `soundness.py` axis oracles (`check_index_map :211-288`, extents `:296-410`, `check_local_along :411-445`, copy checks `:446-499`) | ≈290 | no |
| `graph.py` `count_value` / `exact_count` (`:63-120`), `Dim`, `parameter_axes` | ≈90 | no |
| Lean: `Core/Reads.lean` `CExpr` (`:18-31`) + `value`, `exact`, `Lim`, `eventualCmp` (`:70-250`); stage 1 `Core/Term.lean` (295) | | the extent language is already in the core |

Python-only soundness-relevant axis decisions (`census_axes.md` §6): the extents walk (P1), `Graph.along` (P3), parameter
geometry use counts (P4), role walks (P5), name-keyed copy flows that are `Ties.lean`'s hypotheses (P6), `axis_links`-
derived sums for 38 kinds (P7), layout propagation (P8), `Dim ==` matching in `parameter_axes` (P9), extents handed to
Lean as trusted `OpInfo` fields (P10), and `Dim.size` itself, measured from builds (P11).

### 1.3 Axis bugs in the history (`archaeology.md`; verdicts are CONJECTURE)

30 candidate fixes recovered from 2,010 commits (a lower bound: many sit inside train squashes). The archaeology's
verdicts, reclassified by the referee (`referee.md` §4): #713 is a memo-order fix and 4b8004f draw bookkeeping (not
axis bugs), #688 a tooling crash, #647/#318 a consumer reading one axis of a `Mono` (`size.get("width")`, which a growth
layer does not prevent), 85c3aec an argument-parsing bug in exactly the binding table AX trusts (caught by the witness).

| class | rows | unrepresentable | caught (check or witness) | not addressed |
|---|---|---|---|---|
| extent never / wrongly compared (#702, #697, #436, 86a71c7) | 4 | 2 | 2 | |
| role / axis identity by name (#517, #279 fuzzer) | 2 | 2 | | |
| layout lost / misread (#425, 3b82c3f) | 2 | 2 | | |
| merge lineage (#429; 85c3aec `flatten` ignored `end_dim`; 4b8004f) | 3 | 1 | 1 | 1 |
| position lineage / counts (#492, #267, #420, #696) | 4 | 2 | 1 | 1 |
| head / group / expert identity (task 81 TP spaces, `Layout.along`, task 100 GQA by sizes; #713) | 4 | 3 | | 1 |
| table default (#505 `keeps_entries`) | 1 | 1 | | |
| exponent on an axis (54fb05e, dbef94b; #688, #647/#318) | 4 | 2 | | 2 |
| read-set content (#506, #698), copy-axis dependence (#230, #239), fan semantics of a gather (#436), premise placement (#712) | 6 | | | 6 |
| **total** | **30** | **15** (14 distinct gaps) | **4** | **11** |

The six read-content rows are the largest fixes (≈0.95k of ≈2.26k lines); fix size is a weak proxy for cost and is not
used for the verdict. Last week (#690-#713): #697 and #702 (the same channels-first extent gap, listed then closed
seven hours apart), #698, #696, #712. Two hand-built labelled-axis systems already exist and were each born from one of these
bugs: `tp/spaces.py` ("a name must not label two index spaces", task 81) and `Axis` with five `compare=False` side fields
(`runtime_position`, `source_extent`, `merged`, `keys`, `inserted`, QUOTED `frontend.py:177-189`), each added after a bug.

## 2. The calculus (AX)

Merge of `design_A.md`'s surviving core (`adversary_A.md` "Surviving core") with `design_B.md`'s (`adversary_B.md`),
with every adversary fix adopted. It is the graph-level lift of stage 1: a stage-1 `Label` is an op-local coordinate
space; an AX *atom* is that label instantiated at a use site with an extent and an origin; equal labels in a bound `Defn`
are atom unification.

### 2.1 Types

```
Sort    s ::= B | P | K | F | U                 -- stage 1's b p k f, plus U: extent ≡ 1, joins any sort
Ext     e ::= z | v | d | e+e | e·e | ⌊e/n⌋ | e mod n | max(e,e) | min(e,e)   -- z ∈ ℤ signed literal, n ∈ ℕ, n > 0
Origin  o ::= In(x,k) | Pr(p,slot) | Lit(site,k) | Fresh(site)
Atom    a ::= ⟨s, e, o⟩
Slot    σ ::= [a₁ … a_m]      -- a mixed-radix word of atoms (row-major digits); ext σ = ∏ ext aᵢ
Type    τ ::= [σ₁ … σ_r]      -- torch's logical axis order
```
Values are in ℤ with `Int.fdiv` / `Int.fmod` (as `Reads.lean` already evaluates floors); variables range over ℕ; the
conv / unfold extents need the signed constants (`v + 2p − d(k−1) − 1`). `Ext` is a *superset* of `Core/Reads.lean`'s
`CExpr` (QUOTED `Reads.lean:18-31`: `const, dim, leaf, add, mul, floordiv, slice, max, min, other`): it adds `mod` and
lowers the `other` kinds that are floor forms (conv, pool, resize by an integer) to `floordiv`; `slice` lowers to
`max`/`min`. One evaluator (`CExpr.valueWith`, extended) serves both; the Python `graph.count_value` (`graph.py:63-100`)
is that evaluator's existing twin and goes.
`v`: a graph-input extent variable (`("input", x, k)`) with declared growth; `d`: a parameter-slot leaf (a `Dim`);
`Lit`: an op literal (a config integer passed to `view`, a kernel size). Sorts are declared only at graph inputs (the
user's layout letters, `frontend.py:401`); every other sort is derived (§2.3). Executor storage order is not part of the
type: `λ(τ)` = the stable permutation to (B, P…, F…) over slots, one function, from which `physical_layout`,
`storage_axes` and the materialising transposes are computed (replacing per-handler layout plumbing, §1.1 X, and the
13 `output_layout` / 4 `layout_map` hooks).

### 2.2 Instructions (each a Lean `Ix` with `type` and `eval`; `eval` maps an output coordinate to the input coordinate it reads, `none` = fill)

| instr | index map | typing rule | torch ops bound to it |
|---|---|---|---|
| `Perm π` | c ↦ c∘π | slots permuted | permute, transpose, t, mT, movedim, swapaxes |
| `Bc` / `Drop` | insert / remove a U atom; `Bc` broadcasts it to `e` | a broadcast atom takes the sort of the atom it is broadcast *against* (unification), never "pos" at birth | unsqueeze, squeeze, expand, None / int indexing |
| `Radix` | split / merge by digits | a reshape is a pure digit map iff the union of input and output prefix products is a divisibility chain (Theorem 1); segments at common prefix products are independent (Theorem 2); a *carry* segment is one atom whose sort is the join of its inputs' (`torch_prims.md` §2; proved for natural extents; per build a chain certificate, in general a stated divisibility premise, see below) | view, reshape, flatten, unflatten, pixel_(un)shuffle, stack-as-view |
| `Aff` | c ↦ Σ cᵢbᵢ + o, guarded, floors allowed (c ↦ ⌊c/r⌋) | output extent given by the attribute formula, proved = number of valid coordinates (T1). It is the index-map and extent theorem of stage 1's existing `Window` instruction (`term.py` docstring: "a convolution's patches"): `Window` lowers to `Aff`, one representation | slice, narrow, split, chunk, select, flip, constant pad, conv / pool / unfold windows (stride, dilation, padding; ceil-mode pooling needs a window-start guard and is `Opaque` until `Aff.eval` has one), `Tensor.unfold`, `repeat_interleave` (as `Bc` + `Radix` merge `[g, r]`), integer nearest upsample |
| `Mod` | c ↦ (c − shift) mod n | extent n | roll, `repeat` (tile, word `[r, g]`), circular pad |
| `Cat` | piecewise offset | extent Σ; parts unify on every other atom | cat, stack, KV-cache append, CLS token, reflect pad (a `Cat` of `Aff`s) |
| `Gat` | c ↦ ids[c] | static ids: `Reads.Rel.table`; runtime ids: top | embedding, index_select, gather, take_along_dim |
| stage 1 `Ein`, `Co`, `Red`, `Sel`, `Rec` | label equality | equal labels ⇒ unify atoms (words unify digit-wise, with a Nat product certificate per build) | every primitive |
| `Opaque` | unknown | fresh atoms, sort and extent probed as today, flagged per tensor into `Derivation.stated` | anything else |

**Binding.** A torch op reaches its instruction through a ≈50-row table keyed on the frontend's `op_key` (argument
parsing included; ≈400-600 lines, `adversary_A.md` 6b). The table is the trust boundary, checked at runtime by an
*iota witness*: the node is run once on an int64 tensor of flat input indices, and the core (request `axes.eval`, no
Python evaluator of `Ix`) compares it with `Ix.eval`; node-local, so run at residue-covering shapes (one per residue
class mod the op's strides), not only at the builds (`adversary_A.md` 6a: `⌊(T−1)/2⌋+1` and `T/2` agree at
T = 16, 32, 64). Cost: one node run per residue class, Lᵏ for k runtime variables of the node; capped (e.g. 64 runs per
node), past the cap the row is trusted and the premise stated. This is the same kind of boundary check as
graph-equals-model, not a generated test.

**Theorem 1 sketch (reshape).** Let A, B be the prefix-product sets of the input and output shapes. (⇐) If A ∪ B is a
chain u₀ | u₁ | … | u_p, the digits cₜ = uₜ/uₜ₋₁ refine both shapes: each input and output axis is a product of a
contiguous run of digits, and the row-major flat index r = Σ dₜ uₜ₋₁ gives every coordinate as the mixed-radix number of
its run. (⇒) A digit refinement makes every element of A and B a prefix product of one sequence, hence a chain.
(Theorem 2) At a common prefix value the digits above and below are fixed by the other segments, so segments are
independent. This is a statement about natural numbers; for symbolic extents the core checks the chain at each build
(Nat certificate) and states the divisibility premise for unbuilt sizes; it is not proved symbolically.

### 2.3 Roles (structure only)

| role | rule |
|---|---|
| B | a declared-B atom diagonal in every use until the loss sink (stage 1 `local_along`); batch-statistics ops (BatchNorm in training) are allowed under their stated premise, as today. A `Gat` with runtime ids over a word containing B (routed MoE dispatch) breaks diagonality: allowed only under a stated per-example-routing premise (capacity and expert-choice routing couple examples and must be refused or stated) |
| P | `Aff` / `Cat` / `Radix` images of declared P atoms |
| K | a P atom of one `Ein` operand summed by an `Ein` whose other operand keeps a distinct P atom, with a normalisation over it in between, defined structurally as stage 1's `nrm` form over that atom (`Co` then `Red(sum)` then divide; softmax is `nrm` with `exp`) (`adversary_A.md` 3b; covers cross-attention, Perceiver latents, KV-cache concat). Without a normaliser (linear attention's `kᵀv`, ReLU / sigmoid attention) the atom is a summed P, and the summed count is reported as such |
| F | origin `Pr` or declared F; interior F atoms unify with the parameter slot of the `Ein` that made them |
| parallel F (heads, groups, experts) | an F digit of a `Radix` split that is diagonal in every use until a matching merge or the sink; not a new sort |
| parameter slot class, per use | from `Ein` incidence of stage 1 `Param.slots`: **summed** (fan_in), **selected** by `Gat`/`Sel` (count = selection cardinality, never the table extent), **kept** (fan_out), **diag** (group). fan_in / fan_out = the growth of the summed / kept words. Embedding / readout / hidden are cells of the (fan_in grows, fan_out grows) pair per scaling axis, as the solver consumes them; no separate role inference (`adversary_A.md` 3c, `adversary_B.md` A15) |
| merge join (Radix) | B·P = B (Swin windows, `regroup_rows`), P_fixed·F = F (space-to-depth, a fixed P atom becomes a fan-in digit), F·F = F, B·F and K·x refused. A table over sorts, stated as policy (a role join is a decision, not an index-map fact, `torch_prims.md` §2 consequence 2) |

### 2.4 Growth layer

`growth : Ext → Mono` (or `Envelope`): `g(n) = 0`, `g(v)` declared, `g(d)` = the slot's measured law (stated
`traced_power_law`), `g(Lit)` = the literal's measured law, `g(a·b) = g a + g b`, `g(⌊a/n⌋) = g a`, a sum of equal growths
is that growth, a sum of comparable growths the larger, incomparable ones an `Envelope` or a refusal, a difference of
scaling atoms a refusal ("cancellation"). Quotient atoms (GQA's r, routing exposure) get `g(H) − g(Hk)` by a word
equation, never a second reading. Python finds the substitution of derived atoms over leaves; the core checks it: each
equation holds at every build by exact Nat arithmetic, and each derived growth is the homomorphic image of the leaves'
(`adversary_B.md` surviving core 1-2; ≈150 Lean lines, one-pass proof). The leaves are still read from the builds: the
calculus moves the reading from every axis (46 `self.dim(` calls, grep) to the leaves, and turns every derived axis's
reading into a check.

### 2.5 Theorems (Lean, signature level; `Env` = ℕ-valued runtime variables, ℤ arithmetic, order componentwise)

```lean
def Ext.eqv (cap : Nat) : Ext → Ext → Verdict                  -- Equal | Unproved (max/min: Unproved here)
theorem eqv_sound      : Ext.eqv cap e e' = .Equal → ∀ ρ, e.eval ρ = e'.eval ρ
-- eventual equality / order (max, min, clamps) reuses Reads.lean's `eventualCmp` / `Threshold` (:218-250): one floor procedure
def Ix.validOutputs (i : Ix) (ins) (ρ) : Finset Coord          -- defined from `eval`'s guards, not from the formula
theorem type_extent    : Ix.type i ins = some outs → ∀ ρ ⊨ prem, (Ix.validOutputs i ins ρ).card = ∏ a ∈ outs, a.ext.eval ρ
  -- prem includes, per window, v + 2p − d(k−1) − 1 ≥ 0 (else ⌊·⌋+1 ≤ 0 while the count is 0); for guard-free rows
  -- (Bc, repeat, nearest upsample) the theorem is trivial: its content is windows and slices
theorem eval_comp      : Ix.eval (i₂ ∘ i₁) ρ = Ix.eval i₁ ρ >=> Ix.eval i₂ ρ
theorem rel_sound      : Ix.toRel i = r → ∀ ρ c, Ix.eval i ρ c ∈ r.denote ρ c          -- into Reads.Rel; one-sided
theorem radix_digits   : chain (prefixes ins ∪ prefixes outs) ↔ ∃ digits, Radix ins outs = merge ∘ split digits   -- over ℕ, per build
theorem radix_sorts    : Radix.type σ = some fs → (∀ f ∈ fs, f.sort = sortOfDigit σ f) ∧ (diag G σ → ∀ f, diag G f)
theorem subst_check_sound : substCheck eqs σ builds = true → ∀ b ∈ builds, ∀ e ∈ eqs, (e.l.eval b) = (e.r.eval b)
theorem growth_hom     : growth (s * t) = growth s + growth t
```
The proof of `eqv_sound`'s floor part is the residue argument (substitute xᵢ = L·yᵢ + rᵢ, L = the product of all literal
divisors counted with multiplicity, since nested floors need it (an lcm is wrong); `⌊(c + L·Q)/n⌋ = ⌊c/n⌋ + (L/n)·Q` on ℤ
for n | L, so each floor becomes an integer polynomial in y per residue class, and equality of two such polynomials on
ℕ per class is a polynomial identity. PROVED in `design_A.md` §1.2, re-proved by `adversary_A.md` §1a, checked by the
referee). `max` / `min` are outside it (Unproved, or eventual via `eventualCmp`). What no theorem covers: the binding
table (witnessed), leaf growth (stated), `Opaque` sites (probed and stated).

**What runs.** One core request `axes.check` per traced graph: type the atom graph, check radix certificates and the
growth substitution, evaluate every slot's extent at every build against the executed shape (uniformly: every slot of
every tensor, channels-first or not), emit stated premises (divisibility on residue classes, eventual thresholds,
per-example routing, `Opaque` tensors). The extent probes of `check_extents` survive only for `Opaque` sites.
**Without the core.** In shadow mode (stage 1) every derived extent is `NOT_DERIVED` and the run says the core was
unavailable. From stage 2 on, derived extents also drive execution (reshape targets, replays at changed extents), so the
core-less path *refuses* any traced op whose typing needs a core decision (every `Radix`, `Aff`, `Cat` and word
unification), stating that the core was unavailable; only graphs whose ops keep their input axes unchanged still trace,
which excludes multi-head attention. No Python evaluator or typer of `Ext` survives (it would be a twin). This makes the
compiled core effectively required for the frontend after stage 2: an owner call, to be taken before stage 2.

## 3. Worked derivations (hand; shipped paths from `worked_cases.md`)

### 3.1 Conv then unfold (the #702 case; `tests/test_physical_layouts.py:275` `Merged(mode="unfold")`, `tests/test_frontend.py:6796`)

| step | AX type | shipped (`worked_cases.md` 1.3-1.4) |
|---|---|---|
| x "BCHW" | `[[B:In(x,0)], [F:Cin], [P:v_H], [P:v_W]]` (declared) | `Axis` roles from letters, `physical_axes=[batch,feat,pos,pos]` |
| Conv2d(k,s,p,d) | stage-1 window `Ein`: per spatial a, `Aff` gives `P:E_a`, `E_a = ⌊(v_a + 2p_a − d_a(k_a−1) − 1)/s_a⌋ + 1`, and a tap atom `Lit(k_a)` summed; weight slots: summed `[Cin, k_h, k_w]` (fan_in, growth g(Cin)), kept `[Cout]`. Output `[[B],[F:Cout],[P:E_h],[P:E_w]]`, P derived | `("conv", src, k, s, p, d)` tuples set by `convolution_module` (`frontend.py:6393-6394`); output layout unrecorded until a consumer writes it (`linear.py:259`); conv grid "not derived", uncompared (`tests/test_soundness.py:336-337`) |
| `F.unfold(k,s,p,d)` | `Aff` windows then `Radix` merge: `[[B], [F:Cout, Lit k_h, Lit k_w], [P:E_h, P:E_w]]`; T1 proves the slot extents `Cout·k_h·k_w` and `E_h·E_w` for all v, s, p, d | `spatial_unfold` (`9372-9418`) recomputes the formula per traced build; `("mul", E_h, E_w)` loses the grid factorisation; the same formula again in `unfold.py:76-100` |
| `.transpose(1,2)`, `Linear(4w, 2w)` | `Perm`; the Linear's `Ein` unifies its summed slot with the word `[Cout, k_h, k_w]`: fan_in growth g(Cout) derived, no new reading | `output_feature = self.dim(*self.sizes(node,1))` re-reads the size (`worked_cases.md` 1.4.4) |

#702 in AX terms: before the fix the check read only axis 1 after the batch (`x.shape[1] if positions >= 2 else 0`), so a
channels-first grid was skipped and its corpus extent was 1; the fix added a second convention, "else the recorded
entry" (post-fix `soundness.py:132` `position_axis`, `index_maps.py:262` `recorded_index`). In AX there is no position-axis
convention: every slot's extent is evaluated against the executed shape, and the formula is a theorem for all strides,
paddings and dilations, so the corpus's s = 1, p = 0, d = 1 blindness (`worked_cases.md` 1.6.3) does not matter. What
remains is the binding (argument order of `(k, s, p, d)`), which the iota witness checks at residue-covering shapes.
The AlexNet head (finding A2) types too: `AdaptiveAvgPool2d((6,6))` gives `P:Lit 6` atoms (growth 0); `flatten(1)` is a
`Radix` merge `[F:C, P:6, P:6]` with the join P_fixed·F = F, a fan-in word of growth g(C); no int-versus-tuple predicate.

### 3.2 GQA head split (`tests/test_frontend.py:3994`, `model_zoo/torch_models.py:69` LlamaBlock, heads grow, head_dim 16)

1. `x: [[B],[P:v_T],[F:w]]`; `wq` kept slot `q_out` (leaf `d`, measured width¹); `wk` kept slot `k_out`.
2. `q.view(B,T,H,16)`: `Radix` split of `[F:q_out]` into `[Lit H, Lit 16]` with certificate `ext q_out = H·16` at each
   build. If the view passes `-1`, H = ⌊q_out/16⌋ is derived (growth g(q_out)); if it passes the config integer, H is a
   leaf read from the builds (`adversary_A.md` §2: a literal-factored split is a leaf, reported as such).
3. `k.view(B,T,Hk,16)`, `transpose` = `Perm`. `k.repeat_interleave(G, dim=1)` = `Bc r` + `Radix` merge `[Hk, r]` (kv-major;
   `repeat` would give `[r, Hk]`: provenance, not sizes, tells them apart when Hk = r numerically, the task 100 bug).
4. SDPA's stage-1 `Ein` (`bhtd,bhsd->bhts`) unifies q's head atom `H` with k's word `[Hk, r]`: a word equation with the
   Nat certificate `H = Hk·G` per build; q's head slot becomes `[g, r]` with `g` the kv-head atom present in q, k, v and `r`
   only in q. `g(r) = g(H) − g(Hk)` (Mono subtraction): fixed when Hk tracks H (test 3994), width¹ when Hk is fixed
   (test 4012). `enable_gqa=True` (no repeat op) gets the same types from SDPA's label signature `b(gr)td, bgsd` written
   once in its `Defn` (a per-primitive rule, `adversary_B.md` A9).
5. Scores `bhts`: `s` is k's P atom summed by the second `Ein` while q's `t` is kept, softmax (`Co`) over `s` ⇒ `s:K`,
   `t:P`; key count `ext s = v_T` (cross-attention: k's own origin).
6. MQA (Hk = 1): `Hk` is `Lit 1`, sort U, which joins F; the shipped head axis is typed `pos, inserted` (`frontend.py:9027-9031`)
   and retyped later at seven sites (benign today, `verify_findings.md`).
7. Merge `[g, r, 16]` back to `w'`; `wo`'s summed slot unifies with it: fan_in(wo) growth g(H) + 0, matching the
   ground truth (`worked_cases.md` 2.5). G's exact value at each build is `ext r`, a first-class atom (the literal
   `repeat_interleave` argument); today it is only `output_size − input_size` as a Mono plus a `base_size` divisibility
   (`expand.py:~100`, `:343`). G's *growth* is still measured whenever H or Hk is a literal-factored leaf (step 2), so a
   G-dependent constant such as GQA-μP's (1+√G)/2 (`tests/test_frontend.py:3996`) gets its exact base value from AX but
   its scaling only from the leaves' readings; AX alone does not derive it.

### 3.3 MoE expert axis (`tests/test_frontend_moe.py:29` `_MoE`, axes width × members)

1. Router `Ein`: kept slot `E` (leaf, members¹ or fixed). `topk(k)` = stage-1 `Sel` over `E`, count `k` (leaf).
2. Stacked expert weight `up (E, 2w, w)` in the grouped `Ein`: slots `e` **diag**, `i` **summed** (fan_in = w, not E·w),
   `o` kept. `e` unifies with the router's `E` through the route's `Ein`, by provenance (today `x.axes[-2].dim == group`,
   `grouped.py:163`, and `values.axes[-2].dim != over`, `route.py:779`: identity by `Dim` equality, which accepts either of
   two axes of equal sizes; exponent-neutral, `verify_findings.md` AB6 row).
3. Dispatch `h.reshape(-1, d)`: `Radix` merge `[B, P:T]` (replaces `Axis.merged`, `frontend.py:9070-9078`); the gather by
   runtime ids over that word is `Gat(runtime)`, so B is not diagonal: AX requires the stated per-example routing premise
   (true for token-choice without capacity; false with capacity or expert-choice, which the rewrite already rejects,
   `topk_dispatch.py:~48-55`). The `canonical_routes` rewrite (`topk_dispatch.py:786`) stays a pattern recogniser; AX
   types its output, not the scatter path.
4. Exposure: `k/E` is a *count* (the `Sel` cardinality over `ext E`), growth `g(k) − g(E)`, constant `k₀/E₀` exact from the
   extents at the base build; per-expert tokens are a count under `BALANCED_EXPOSURE` (`route.py:899`), never an extent.
   Matches the shipped exposure `Exposure(k − over.size, top_base/over.base_size)` (`route.py:830`) and the test's
   `eps["members"] == -0.5`.

## 4. Prototype: shadow-mode extents and sorts for data movement, in three cloud tasks

One worker per task (the proof load does not fit one; memory: 1-2 lemmas per Codex task). Tasks (a) and (b) are Lean
only and run in parallel; (c) needs both.

| task | file | content | size (CONJECTURE) |
|---|---|---|---|
| (a) | `formal/TensorEngine/Core/Ext.lean` | `Ext` (ℤ, `Int.fdiv`/`fmod`; `CExpr` plus `mod`, `other` floor forms lowered); `normal` (integer-polynomial normal form); `eqv cap` with the residue split; eventual verdicts delegated to `eventualCmp` | ≈450 |
| (a) | `formal/TensorEngine/Proofs/Core/Ext.lean` | `eqv_sound` (polynomial part, then the residue lemma; stop rule below) | ≈1.2k |
| (b) | `formal/TensorEngine/Core/Axes.lean` | `Sort`, `Atom`, `Slot`, `Ix` = `Perm`, `Bc/Drop`, `Radix` (per-build chain certificate) | ≈300 |
| (b) | `formal/TensorEngine/Proofs/Core/Axes.lean` | `eval_comp`, `radix_digits` (over ℕ), `radix_sorts` | ≈0.7k |
| (c) | `Core/Axes.lean`, proofs | `Aff` (no ceil mode), `Cat`; `type_extent` for them; `check`, `eval` | ≈300 + ≈0.8k |
| (c) | `formal/TensorEngine/Core/AxesApi.lean` | protocol `axes.check`, `axes.eval` beside `reads.*` | ≈150 |
| (c) | `tensor_engine/axes.py` | `AxisProg` (node, binding row, operand atoms, per-build shapes), the binding rows for view / slice / pad / cat / window ops, node-local iota witness compared by the core, `check` via `core.request`; without the core: every extent `NOT_DERIVED`, stated | ≈350 |
| (c) | `tensor_engine/frontend.py` | one additive `self.axes.record(n, ...)` after each handled node | ≈30 |

**Gate of task (c) (derived = shipped), run once by the worker on every model the existing frontend tests trace through reshape /
flatten / concat / slice / pad / unfold / conv / pool (`tests/test_frontend.py:3168, 7802-8261, 9764-9934`,
`tests/test_physical_layouts.py`, `tests/test_frontend_moe.py`) and the release models' traces:** per `Value` and slot,
(a) derived sorts = `Axis.role` of each digit; (b) `Ext.eqv(derived, canonical_extent(runtime_position)) ≠ Unproved` or a
recorded reason; (c) every slot's extent at every build = the executed shape (conv grids and channels-first included:
today uncompared); (d) witness = `Ix.eval`. Each mismatch is a finding (engine, table, or `canonical_extent`), listed,
never silenced. Expected first findings: A2 / A4 below, and the reshape "largest axis" role (A5). Nothing is deleted in
this task; no test is generated (the gate is a one-off assertion the worker runs and reports, removed with the shadow).
**Stop rule:** if more than 5% of traced extents come back `Unproved`, redesign `Ext` before stage 2; if the residue lemma
is not proved in the task, ship the polynomial normal form only (floors stay on the shipped path).

**What it then replaces (stage 2, §7):** `canonical_extent`, `_combined_terms`, `padded_extent` (`frontend.py:199-240`);
`finite_key_count`, `checked_key_count` (`:242-262`); the five `Axis` side fields (`:177-189`, 53 + 16 uses);
`runtime_extent`, `depends_on_runtime_extent`, `rebase_position_lineage`, `extent_expression` (`:4865-4945`); the role and
extent logic of `reshape`, `regroup_*`, `flatten`, `fold_positions` (`:8956-9290`, the "largest input axis" rule at
`:9059`); the extent code of `spatial_unfold`, `tensor_unfold`, `pooling`, `spatial_pad`, `feature_pad`, `pad_positions`,
`position_crop`, `concat`, `copy_axis`, `index`'s slice branch; `soundness.check_extents`, `unchecked_extent`, `_evaluable`
(`soundness.py:296-410`) except for `Opaque` sites; `index_maps.extents`, `_transfer`, `_related`, `_input_axis`
(`index_maps.py:187-310`); `graph.count_value`'s duplicate role (`graph.py:63-100`, replaced by `CExpr.valueWith`).
Tests made redundant by a theorem (CONJECTURE by statement; each deleted with one line naming the theorem, per CLAUDE.md
"proofs replace tests"): `tests/test_frontend.py` `test_extent_canonicalisation_flattens_associative_trees_and_folds_literals`
(10166, `eqv_sound`), `test_physical_reshape_infers_runtime_position_extent` (7823), `..._tracks_each_spatial_source_axis`
(7960), `..._tracks_spatial_pool_extents` (7990), `..._tracks_position_slice_and_concat_extents` (8085),
`..._split_runtime_position_axis_checks_traced_extent_at_execution` (8239), `..._split_spatial_position_axis_replays_its_runtime_extent`
(8261) (`type_extent`, `radix_digits`), the extent half of `test_traced_counts_are_the_engine_batch_axis_and_executed_conv_pool_extents`
(3168), `test_spatial_pad_rejects_nonpositive_traced_extent` (9934, eventual `ext ≥ 1`); `tests/test_soundness.py`
`test_the_extents_not_compared_with_execution_are_the_listed_ones` (342) and `test_a_channels_first_extent_is_compared_at_its_recorded_axis`
(352) with their plants (core-proved checks need no plant, c2b094b52a). Kept: tests that execute changed extents and
gradients (`test_spatial_extent_transform_executes_*` 9764, the concat execution tests) and the graph-equals-model oracle.

## 5. What each stage deletes and costs (§7 is the plan; this is the ledger)

| stage | Python deleted (gross) | Python added | Lean exec / proof | tests deleted |
|---|---|---|---|---|
| 0 fixes | 0 | ≈+100 | 0 | 0 |
| 1 prototype (shadow) | 0 | ≈380 | ≈1.2k / ≈2.7k | 0 |
| 2 switch extents and sorts | ≈1.0-1.2k (frontend ≈0.8k, soundness ≈0.1k, index_maps ≈0.1k, graph ≈0.05k) | ≈150 (rest of binding table) | ≈+0.1k / ≈+0.3k (`Mod`, `Gat` static) | ≈12 frontend/soundness tests + check_extents plants |
| 3 layout as lowering `λ` | ≈0.5-0.6k (`physical_axes`/`storage_axes` plumbing ≈0.4k, `output_layout`/`layout_map` hooks ≈0.21k, 8 layout readers) | ≈120 | ≈0.1k / ≈0.2k | layout tests that assert stored orders (`tests/test_physical_layouts.py` typing halves, CONJECTURE) |
| 4 roles and growth | ≈0.3-0.4k (`param_roles` 40, declared in/out/group lists at `record_param`, `Grouped`/`Route` axis conventions, per-axis `self.dim` reads of derived axes, `extents`/`rounded_extents` for derived axes) | ≈150 | ≈0.2k / ≈0.4k (slot classes, K rule, `subst_check`) | role-assertion tests of derived axes (CONJECTURE) |
| **total** | **≈1.8-2.2k** | **≈0.9k** | **≈1.6k / ≈3.6k** | |

## 6. Engine findings (all UNEXECUTED; "verified" = re-read independently in `verify_findings.md`)

| # | finding | evidence | effect |
|---|---|---|---|
| A1 | a fixed sliding-window mask whose window covers every traced key count is classified **causal** (the causal test precedes the window search) | `frontend.py:6691-6694` before `:6696-6700`; mode equality across builds `:6704` cannot see it; `require_supported_causal_rows` (`:6749`) checks only `key ≥ 1`; no `Stated` on masks (grep) | **coefficient path when the attended length is a scaling axis** and deployment exceeds the window: the visible-key count is w, the engine derives T; silent. If every build is ≤ w the two masks are indistinguishable on the traced tables (sampling, §8.8), so the fix is a stated premise. Verified twice |
| A2 | `fold_positions` refuses a fixed int `runtime_position` that reshape calls fixed; `view(B,-1)` takes an int as runtime by truthiness | `frontend.py:9273-9274` vs `:9019`; `:9061` | valid AlexNet / VGG heads (`AdaptiveAvgPool2d((6,6))` + `flatten(1)`, `view(B,-1)`, `view(B,C*36)`) refused in every spelling; tests use only (1,1)/(1,2). Verified |
| A3 | `check_extents` never runs on a frontend-traced model; on the corpus, conv / reshape / pool / transform outputs and six input kinds stay "not derived" | no `soundness` import under `tensor_engine/`; `tests/test_soundness.py:334-339` | soundness-check gap: extents used only as counts, key counts or position scales are never compared at any size. Verified |
| A4 | `check_index_map` skips every tensor whose layout lead is not 2 (all channels-first and grid ops) | `soundness.py:222`, `:250` | declared read sets of conv / pool / pad / interpolate / roll never probed. Verified |
| A5 | reshape gives a merged group the role of its largest traced input axis | `frontend.py:9059-9060` | the same module traces or is refused depending on traced B/T/C (pos·feat fold with T > C vs C > T); the graph check catches wrong values, so refusal, not a wrong coefficient. Verified |
| A6 | literal-only lineage tuples (`("mul",1,1)` from `flatten`, `("mul",7,7)` queries) are not canonicalised before an `is None` / `isinstance` test | `frontend.py:9254-9256`, `:9019`, `:245` | narrow refusals of valid models. Verified |
| A7 | `concat` uses the torch `dim` as the stored axis of a lazily permuted value (it never materialises the layout) | `frontend.py:9594`, `permute :9223-9238` | refusal with a misleading error under `check=True`; silent only with `check=False`. Path verified, effect unsure |
| A8 | crashes: `repeat_interleave` without `dim`; 1-tuple `kernel_size` for `Unfold` | `frontend.py:9645`; `:137-138`, `:9376-9395` | IndexError instead of FrontendError. Verified |
| A9 | the frontend's non-split `Unfold` primitive gives its `_gather` tensor the layout `("batch", ("mul", C, taps), windows)`, which `recorded_index` reads with the channel·tap product (a tuple at index 1) as the position entry; the frontend's final reshape output (`frontend.py:9411`, a `Dim` at index 1) is read correctly | `index_maps.py:262-276`, `unfold.py:76-100` | mechanism confirmed by the referee; effect CONJECTURE (only the intermediate is misread); no check would catch it (the corpus has only the split variant) |
| A10 | the conv extent formula exists in four copies and soundness exercises only its kernel term (corpus s = 1, p = 0, d = 1, square grid) | `graph.py:94`, `index_maps.py:387`, `unfold.py:76`, `frontend.py:6394/9398/9440`; `worked_cases.md` 1.6.3 | a wrong stride / dilation order passes soundness; the frontend graph check catches it only where executed. Benign today (producers agree, verified) |
| — | refuted: `_Builder.dim` keyed by size tuple can give a shared `Dim` a wrong exponent | a `Dim`'s data is a function of its key (`frontend.py:4717-4733`) | exponent-neutral; identity consumers suffix-match or refuse. `Grouped`/`Route` `dim ==` axis picks unread (open) |

## 7. Staged build plan (each stage deletes what it replaces in the same change)

| stage | content | gate / stop rule | value |
|---|---|---|---|
| 0 | A1 (a stated premise on the mask kind: "read as causal for every key count; a window no larger than the largest traced key count, N, is not excluded", naming N; a refusal rule cannot work, since a true causal mask's smallest matching window is T itself), A2 (one predicate "is a growing extent", used at `:9019`, `:9061`, `:9273`, `:245`), A6, A7 (materialise before `concat`), A8. No interim Python extent oracle: the prototype's gate (§4 (c)) does the traced-model comparison A3 asks for | each fix with a regression model (data); plants only for new checks | one coefficient error and a class of valid CNN heads, now |
| 1 | prototype (§4), three tasks (a) ‖ (b) → (c) | derived = shipped on the corpus; ≤5% `Unproved` | the single source exists in shadow; A3's comparison runs once on traced models |
| 2 | owner decision first: the core-less frontend refuses core-typed ops (§2.5). Then `Value` carries `τ`; delete §4's list; `Mod`, static `Gat` | derivation goldens unchanged except listed findings; gated on stage 1's measured `Unproved` rate | #697/#702 class closed; traced extents compared |
| 3 | layout as `λ(τ)`; delete per-handler `physical_axes`/`storage_axes` plumbing and `output_layout`/`layout_map` | Windows execution golden regenerated (only reorderings allowed, reviewed) | the bigger frontend prize (`census_builder.md` §8.2) |
| 4 | roles (K rule, B diag with routing premise, slot classes) replacing `param_roles` and the declared `in/out/group` lists; growth `subst_check` replacing per-axis reads of derived atoms | coefficient goldens unchanged | fan-in by construction; one reading per leaf |
| 5 (research) | `Mask(pred)` on the mask subgraph (iota-affine symbolic evaluation, as `fixed_index_table` `frontend.py:9951` begins) to derive causal / window from the mask's construction instead of traced tables (closes A1 structurally); `Opaque` shrinkage (adaptive pools as fixed tables, rational-scale interpolate); **binding by certified fit**: run a pure data-movement node on iota inputs at residue-covering shapes and let the core fit and certify a `Perm`/`Radix`/`Aff`/`Cat` program to the result, so the binding table shrinks to op names without argument parsing and the 85c3aec class (wrong argument reading) is detected generically (referee §5; the map at unrun shapes stays a stated affine-form premise) | | the generic "trace the op's index map" rule the brief asks about |

Order against the precedent: stage 1 here depends on the precedent's stage 1 labels (in flight); stage 2 here can run
after the precedent's stage 1 lands on ≥ the six kinds, and stage 4 needs stage-1 `Defn`s for `Ein` incidence on every
kind it types (38 kinds still hand-written).

## 8. Obstructions (candid)

1. **Leaf growth stays measured.** Parameter slots and literal split factors (`view(B,T,H,16)` with H from config) are
   leaves whose growth is read from the builds (stated `traced_power_law`). A product certificate fixes the *sum* of
   factor growths, not their distribution (`adversary_A.md` §2, `adversary_B.md` A2). Only a builder-arithmetic probe
   (design B's "B2", an int subclass) could derive them, and it fails on `__index__`, `math.sqrt`, `max(U, 128)`.
2. **The binding table is per-op and trusted.** ≈50 rows, 400-600 lines with argument parsing (negative dims, `-1`,
   `F.pad`'s reversed pairs, `split` sections, `getitem` mixes). The witness checks it at the user's shapes, not for all.
3. **Data-dependent structure.** Routed dispatch couples B unless a per-example premise holds; ragged per-expert extents
   are counts; sort / argsort / unique / masked_select are `Opaque`. The top-k dispatch rewrite remains a recogniser.
4. **K needs stage 1.** Telling a normalised attend-over from a plain position sum needs the primitive's `Co` / `Red`
   facts, i.e. stage-1 `Defn`s for the kinds involved.
5. **`Ext` completeness.** `int(N ** 0.5)` grids, runtime divisors (`T // x.size(2)`), cross-input relations
   (`T_src = T_tgt`) are `Unproved` plus a stated premise; three runtime variables with strides 2,2,2,3 give 24³ residue
   classes (`adversary_A.md` 1b).
6. **Non-monomial growth.** Differences of scaling atoms (a kernel ∝ L) refuse; incomparable sums need `Envelope`
   (`adversary_B.md` A4-A5).
7. **Read relations are not sorts.** Prefix, window, RoPE partner, mask emptiness, copy-axis dependence: 6 of the 30
   history rows and the largest fixes (`archaeology.md` §4.5). They stay in `Reads.lean` and the precedent's `Mask` domain.
8. **Mask kind from traced tables is sampling** (A1): structural only once the mask's construction is evaluated
   symbolically (stage 5).
9. **Logical versus storage order.** The type is torch's logical order; the executor's order is a lowering. Stage 3 is
   where the execution golden (Windows) moves.
10. **Leaf sorts are declared.** A P-versus-F mislabel of an input axis that every op treats consistently is undetectable.
11. **The core becomes required for the frontend** after stage 2 (§2.5): the alternative, a Python `Ext` evaluator for
    the core-less path, is a twin.
12. **Cost against value.** ≈5k Lean for a net ≈1k Python deletion; the strongest case against building (referee §5):
    stage 0 captures most of the near-term coefficient value in ≈100 lines, the trusted parts (binding, leaf growth) are
    where several history bugs lived, and the release favours depth over breadth. Hence the gate after stage 1.

## 9. Referee verdict (`referee.md`, cold: read only this file's first draft, `BRIEF.md` and the code)

**Accept with fixes.** 20 quoted claims spot-checked: most correct; five wrong line numbers and two wrong claims (the
`CExpr` grammar, `soundness.py:132` as the bug rather than its fix), all corrected above. Findings A2-A5, A8, A10
confirmed by hand; A1 confirmed but conditional on the attended length scaling, and the draft's refusal fix would have
refused every causal mask (replaced by the stated premise); A9's wording corrected to the `_gather` tensor. Nine
MUST-FIX items, all applied: A1's fix; the bug history reclassified (#713, #688, 4b8004f, #647, 85c3aec; 19 → 15
unrepresentable, the line-weighted headline dropped); `Ext` over ℤ with signed literals, `mod` and lowered `other` kinds,
`max`/`min` outside the residue argument, eventual verdicts through the existing `eventualCmp`; T1's non-negativity
premise and ceil mode moved to `Opaque`; Theorem 1 relabelled (proved over ℕ, per-build certificate, stated premise
otherwise) with its sketch included; the witness compared by the core, not a Python `Ix.eval`; the post-stage-2
core-less behaviour stated; the ledger made consistent (360 replaceable lines in 1-4534; gross 1.8-2.2k); line numbers
fixed. SHOULD-FIX applied: `Window` lowers to `Aff`; the prototype split into three tasks; B allows sink reductions and
batch statistics, K's normaliser defined structurally; the op-list counts qualified; the witness cost capped; G's growth
stated as measured; no interim Python oracle in stage 0. The referee's overall reading, kept here: the calculus is sound
and the traced-extent blind spot (A3, A4) and findings are real; the case for the full build is weaker than the draft
argued, so run stage 0 and prototype task (a) now and gate stages 2-4 on the measured `Unproved` rate.
