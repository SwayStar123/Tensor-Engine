# Design B: extents as units (a dimension-type calculus for axis roles, extents and exponents)

Read-only research, master c2b094b52a, nothing run. QUOTED = read in the repo (path:line); PROVED = argument given;
CONJECTURE = not established. Line spans are from `grep -n "def "` boundaries, not executed counts.

## 0. Verdict (candid)

1. **A unit calculus is the right typing discipline for extents, and the engine already holds half of it.** `Dim` is a
   unit: `name`, `size: Mono` (a vector in Q^A), `base_size` (the integer) (QUOTED graph.py:35-38). What is missing is
   the *constraint layer*: today an axis becomes a `Dim` by reading its per-build sizes tuple (`_Builder.dim`,
   frontend.py:4715; `self.dims[sizes]` keys a dim by the tuple of its sizes, so two axes of equal sizes in every build
   are one dim by coincidence, 4716-4717), never by what the graph says about it.
2. **Growth of a generator stays measured; growth of everything else becomes derived.** The builder is an opaque
   Python function, so the unit of an independent size (`width`, `heads`, `head_dim`, `ffn`, `vocab`) can only be read
   off builds (or off the builder's own arithmetic, option B2 below, CONJECTURE). Unit inference reduces the readings
   from one per axis to one per *free generator* of the extent-equation lattice, and every other axis, every product /
   quotient / group count, every fan_in / fan_out and every rational exponent that arises as a quotient (N = H·W, H = W
   gives H ∝ N^(1/2)) is then **solved**, with no `rounded_power`, no `limit_denominator`, no per-axis third-build law.
3. **What it buys is soundness and one source, not a large line deletion.** The torch-op to engine-op translation
   (what to do with `x.view(...)`, `F.unfold`, a fused qkv `split`) stays per torch op; only its extent and role
   bookkeeping becomes inference. CONJECTURE: 0.5-0.7k of frontend.py's 10,287 lines go (5-7%), plus the per-axis
   reading in `Traced` (~0.15k); the returns are (a) a theorem "inferred extent = executed extent at every build", (b)
   dim identity by unification instead of size coincidence, (c) *joint* integer rounding of related axes, (d) roles of a
   parameter's axes from Ein incidence, (e) refusals that name the violated equation.
4. **It composes with stage 1 of the primitive calculus rather than competing**: a stage-1 label *is* an extent
   variable, equal labels in one `Ein` are an equation, `Label.dim` is the unit (QUOTED term.py on
   origin/claude/stage-1-primitive-definitions-dfglea: "equal labels in one term are the same coordinates"). The typing
   rule of every primitive is its label signature, written once.

## 1. The unit group and its decision procedures

### 1.1 Objects

| object | definition | engine counterpart |
|---|---|---|
| atom v ∈ V | an extent variable: a graph-input axis, a parameter axis, or a fresh factor a split introduces | `Label` (stage 1), `Dim` (graph.py:35), `("input", name, axis)` position extents (graph.py:447) |
| extent term | k · ∏ v^{t_v}, k ∈ N+, t ∈ Z^V (exact, integer exponents: the extent is an integer product) | `base_size` times a product of dims |
| growth map φ | homomorphism Z^V → Q^A (log-size growth vector per scaling axis A: width, depth, heads, groups, experts, seq, batch ...) | `Dim.size : Mono` |
| unit of a term | (φ(t), k·∏ base_v^{t_v}) = (`Mono`, base int) | `Dim(size, base_size)` |
| sort of an atom | batch / position / key / feature / fixed (stage 1: B P K F S) | `Axis.role` (frontend.py:177-178), `Label.sort` |
| rounding slack of an atom | an interval [lo, hi] around base·r^e the builder may land in | `Traced.base_bounds`, `_rounded_base_sizes` (frontend.py:875) |

Units are an *ordered* group in the Mono sense: `x + y` of extents has leading unit max(φ(x), φ(y)) (`Mono`/`Envelope`,
`scale_max` in the core, QUOTED core.py:211).

### 1.2 Equations

Every op contributes equations in the free abelian group Z^V (equal-extent, or product-equal):

* an `Ein` label occurring in two operands: v_a = v_b;
* a reshape/view/flatten/unflatten group: ∏ in = ∏ out (a *group* is a maximal run of axes with equal products, the
  grouping the code already builds by running products, frontend.py:9170-9205);
* broadcast: v = 1 or v_a = v_b;
* a residual/elementwise add: operand extents equal (or one is 1).

**Decision procedure (Kennedy dimension-type unification).** A system A·x = 0 over Z^V. Because extents are positive
reals, u^m = 1 forces u = 1, so the solution set is the *saturated* sublattice L = (L ⊗ Q) ∩ Z^V and Gaussian
elimination over Q decides the system and gives a basis (PROVED: positivity makes torsion of Z^V/L_unsaturated
irrelevant; the integers matter only through the constants k, checked separately by exact Nat arithmetic). Output: an
ordered list of *generators* g_1..g_m (free atoms after elimination, preferring to eliminate the product side: C := h·d
for a split C → (h, d)), and for every atom its term over generators. This is a most general unifier: any valuation of
atoms satisfying the equations factors uniquely through the generators (PROVED by the universal property of the
quotient lattice; Kennedy 1994 shows the abelian-group unification is unitary).

Decidable: satisfiability of the equation system; the rank (number of independent readings); whether two axes have
the same extent term (identity); whether a split is determined (its factors are generators) or under-determined.
Not decidable from the graph: φ on generators (needs builds or B2), and whether the builder's integer arithmetic keeps
a divisibility (§4).

### 1.3 Where rational exponents come from

Exactly two sources. (a) A generator's φ, read from builds (a single reading per generator per scaling axis, still
`_exponent_reading`, frontend.py:3181, but now the *only* place `EXPONENT_DENOMINATOR = 16` (frontend.py:350) is
applied). (b) A relation with a repeated factor: N = H·W with H = W unified gives φ(H) = ½φ(N), derived over Q with no
rounding. 2D position axes (tokens = H·W, patch grids), √ of a token count and per-head groups of a square block are
of kind (b) *if the graph equates the factors* (an op that adds, contracts or broadcasts H against W); a reshape that
only introduces H, W with H·W = N leaves two generators and needs a measurement or a declared relation (stated).

## 2. Typing rules per op family

"Equation" = added to the system; "sort" = how the output axis sort follows; "residue" = what is not a unit.

| op family | extent / equation | sort of the output axis | residue (not a monomial or not decidable) |
|---|---|---|---|
| permute / transpose / view-of-same-axes | none (axes relabelled) | unchanged | none |
| reshape merge (a, b) → c | c := a·b | join(sort a, sort b), table below | the merge needs a unit `k` of exact product (Nat) |
| reshape split c → (a, b) | fresh a, b with c = a·b; the engine must see an integer factorisation at every build (checked per build) | from the *unit support* of each factor when its φ pins it (a factor whose φ ⊆ seq-class axes is position-like); else the largest-input rule the code uses today (frontend.py:8956 docstring), as a **stated** assumption | which factor is which when φ(a) = φ(b) = 0 (both fixed): stated |
| expand / broadcast / repeat_interleave | v = 1 → v = w; or w = v·g (repeat factor g fresh): GQA gives H = Hk·g | sort of the broadcast-to axis | the repeat factor may be a builder constant: generator with φ = 0 or a declared `groups` axis |
| Ein / matmul / linear / einsum | labels equal ⇒ extents equal; contracted label: unit contributes to the sum count | batched labels keep sort; contracted labels vanish | none |
| cat (same unit) | extent n_1 + n_2 over one class: unit u with base n_1 + n_2 (exact when φ equal: n_1 r^e + n_2 r^e = (n_1+n_2) r^e) | unchanged | per-part rounding |
| cat (different units) | **segmented dim** S = [b_1 | b_2 | ...], blocks ordered, each a term; leading unit = max_i; a later `split` into pieces equal to the blocks unifies piecewise | unchanged | S is *not* a monomial: exact layer only (below). Replaces the refusal "blocks of different growth ... need a dim of their sum" (frontend.py:4767) |
| split / chunk | pieces s_i with Σ s_i = S: unify s_i with the blocks of S when S is segmented, else with S/m (equal chunks: m·s = S, m the integer count) | per piece | a split with unequal pieces of unsegmented S: stated |
| conv / unfold / pool / shift extent | exact extent expression E(L) = ⌊(L + 2p − d(k−1) − 1)/s⌋ + 1 over atoms and integer constants (`count_value` ASTs: add, mul, floordiv, slice, resize, conv; graph.py:60-90) plus leading unit L/s | position stays position | E is **not a unit**: carried as (exact expression, leading unit, offset class). See §2.1 |
| global / adaptive pool, reductions over a label | label leaves the output; the summed count is the label's unit (stage 1 `Label.count`) | removed | adaptive pool to a fixed size: unit 1 |
| gather / embedding / index_select | table rows are a contracted one-hot label (stage 1 `Input(one_hot=True)`); output extent = ids' extents × row-vector features | ids' sort for ids axes | data-dependent *values*, shapes unaffected |
| attention key axis | `Label` of sort K with `shows` (stage 1); extent = key length, equal to a position atom under self-attention, a different atom under cross-attention | key | windowed / masked visible keys: `count` (a unit) overrides the extent; the visible count is a rule, not a type |
| topk / route (MoE) | selected count k: a generator (fixed, φ = 0, or a declared axis); tokens per expert = N·k/E is an **expected** extent (unit N·k·E^-1), never an exact one | position-like (routed group) | per-expert counts are data-dependent: kind `expected`, with its law (capacity factor / balance) a stated premise, never executed-checked |
| nonzero, boolean mask indexing, `unique` | none | none | data-dependent shape: refused (typed `dynamic`) |

Sort join (reshape merge), written as data: batch·position = batch (Swin windows into the batch, QUOTED
`regroup_rows` docstring 9107-9109), position·feature = feature (token merge, QUOTED 8956 docstring), feature·feature =
feature, batch·feature = refuse, anything·fixed = the other, key·x = refuse. A table keyed by sorts, not names. The
sort of a *scaling axis* is declared with the axis (its kind), never read off its name.

### 2.1 Non-monomial extents: two layers, one interface

Extent = (exact expression E, leading unit u(E), slack class). Exact layer: the integer E at every build (the engine
does this already for positions: `count_value`, graph.py:60-90, and `Graph.position_extents`). Unit layer: u(E) = the
leading monomial (E(L) = L/s + O(1)), valid as a Θ-statement for scales ≥ the base (stated: *the regime is the one in
which the offset is dominated*, which is what a coefficient law needs; CONJECTURE: crossover is already tracked by
`Graph.least_built`, graph.py:450, and `crossover.BaseCount`). Rules: an expression E is a unit exactly when it is a
product of atoms and constants (floor of a monomial by a constant is a unit with slack ≤ 1); E = M + c with c an
integer constant is a unit M with an additive offset; E = M_1 + M_2 is a segmented dim (above); E = max/min of units is
a unit only per region (refused, as today: "a clamp", frontend.py:4666-4670). The interface to `Dim` stays
(`size: Mono`, `base_size`); a derived dim carries a `slack` interval where its exact extent is not the monomial.

## 3. Roles, fan_in / fan_out, heads, experts as equations

**Role of a parameter axis from Ein incidence** (PROVED by case split on which operands carry the label): for a label ℓ
of a parameter W used in `Ein(spec; x, W)` with output y:

| ℓ in W | in x | in y | role of the axis |
|---|---|---|---|
| yes | yes | no | fan_in (contracted with the input) |
| yes | no | yes | fan_out |
| yes | yes | yes | group axis (heads of per-head weights, experts of a stacked expert weight, grouped-conv groups) |
| yes | no | no | summed out of a parameter alone (a scale reduction; refused as ambiguous) |
| yes | one-hot ids | no | table rows (embedding): fan_in is the id vocabulary |

`fan_in(W)` = ∏ units of its fan_in labels; `fan_out(W)` likewise; `group(W)` = ∏ units of its group labels
(QUOTED the three dim lists `group_dims`, `out_dims`, `in_dims` and `group`, `fan_out`, `fan_in` as `total_size`
over them, graph.py:243-255; today the frontend *declares* the three lists at `record_param`; here they are read off
the term). A tied head used transposed swaps the first two (QUOTED `_USED_FAN_IN`, linear.py:40): in this design that is
the incidence of the second use's Ein, not a `Flag("transpose")`.

**Heads / kv-heads.** `view(B, T, H, d)` of a fused feature C: C = H·d. K/V with Hk heads, repeated to H heads:
H = Hk·g (g fresh). Attention `Ein("bgrqd,bgkd->bgrqk")` (stage-1 spirit) puts g (kv-heads) and r (query-per-kv) in
different incidence classes (group vs batched-in-queries only). `kv_heads = heads / group_size` is therefore not a hand
rule: it is the *solved form* g = H / r. Which of H, Hk, r is a scaling axis is the user's declaration + a measurement;
the third is derived and **cross-checked** (three readings of two degrees of freedom).

**Experts.** Stacked expert weight W[e, i, o] with e in the router's combine Ein ⇒ group axis E (generator, an axis
the user scales or fixes). Dispatch `Sel.topk` introduces k. Tokens per expert: N·k/E, an *expected* extent whose
unit is exact (derived), whose value is not (stated); the engine's `count: Mono` label override (QUOTED term.py) is
exactly this unit.

## 4. What replaces the multi-build reading and `check_extents`; theorems; premises

### 4.1 Replacement of the reading

| today | replaced by | residue |
|---|---|---|
| `Traced._Builder.dim(*sizes)` per axis (4715-4740): exponent via `exponents`, rounded bounds, identity by sizes tuple | one atom per axis, unify, one reading per *generator* | generators' `_exponent_reading` (3181) |
| `extents` (4741), `Traced.record_extent`, `extent` (4780-4797) | term lookup | position-extent expression ASTs stay (exact layer) |
| `rounded_power` (4682), `rounded_extents` (4693-4714), `_check_third_build` (4656-4675), `observed_extent` (4620-4630) | a generator's rounding check, once per generator; derived axes inherit | unchanged for the generator |
| `split_blocks` (4747-4770): diagnoses a fused projection | segmented dims (§2) | none |
| `_built_sizes`, `_rounded_base_sizes`, `_block_sizes`, `_storage_blocks`, `_singleton_placements` (842-912, 657-713): match a parameter's stored shape at a target to dims, option sets per dim independent | joint integer assignment: each generator an integer interval, each stored size a monomial of generators; the matching is the solution of one system | grouped-conv merged channels ("stored dims hold a dim that scales") become a product term |
| `Traced.ratios` (810-829), `_extent_options` (835): per-dim floor / ceil independently | per-generator options, derived axes = monomials of the chosen integers | none |

Joint consistency is a real change in precision (PROVED by example): width = 4096, heads 32, head_dim = width/heads. Today
head_dim's options and width's options are independent sets; two options of head_dim may each be inconsistent with the
chosen width. Units let one pick the generator integer, so the derived axes are *determined*, not enumerated. The
derived integer must still be an integer: the divisibility premise (§4.3).

### 4.2 Theorems (Lean statements, signature level; sizes CONJECTURE)

Module `TensorEngine.Core.Units` (executable) with `Proofs/Core/Units.lean`:

```
structure Term where (k : Nat) (t : List (Atom × Int))          -- k · ∏ v^t
def eval (ρ : Atom → Nat) : Term → Rat
structure Eqn where (l r : Term)
inductive Solved | unsat | sol (gens : List Atom) (subst : Atom → Term)
def solve : List Eqn → Solved                                    -- Gauss over Q + Nat constant check
theorem solve_sound   : solve es = .sol g σ → ∀ e ∈ es, eval' σ e.l = eval' σ e.r          -- σ solves them
theorem solve_complete: (∃ ρ, ∀ e ∈ es, eval ρ e.l = eval ρ e.r) → ∃ g σ, solve es = .sol g σ
theorem solve_principal: ρ satisfies es → ρ = (eval of σ at ρ|gens)                          -- factors through gens
theorem extent_exact  : ρ satisfies es → eval ρ (axisTerm a) = executedExtent ρ a           -- the sizes at a build
def growth (φ : Atom → Mono) : Term → Mono ; theorem growth_hom : growth (s * t) = growth s + growth t
theorem growth_solved : (the Mono of every atom = growth of its subst term) given φ on gens  -- exponents derived
theorem sort_join_assoc / sort_join_sound                                                  -- role table is a monoid action
def split_admissible (n : Nat) (a b : Nat) := a * b = n                                    -- exact factorisation per build
theorem lead_add   : φ(a) ≤ φ(b) → growth-bounds (a + b) between unit b and 2·unit b      -- leading order of a sum
theorem monomial_interval : lo_v ≤ s_v ≤ hi_v → ∏ s_v^t ∈ [∏ endpoint by sign] (interval arithmetic of a monomial)
```

`extent_exact`: "the inferred extent at every build equals the executed one" holds as soon as the *equations* hold at that
build; the build check is then a Nat-equation check per equation (`k·∏ s^t` both sides), not a tolerance. The proof
couples to the shipped engine only through the encoding: Python sends the equation system, the core returns `Solved`
and each axis term; no Python twin. PROVED-by-construction pieces: positivity ⇒ saturation, universal property of the
quotient (§1.2). Sorts: `sort_join` is a table plus an associativity/commutativity theorem (small).

### 4.3 What stays a stated premise

| premise | why units cannot decide it | state |
|---|---|---|
| generator growth φ (traced power law) | builder is opaque | `assumptions.traced_power_law` (assumptions.py:614), now per generator |
| builder integer arithmetic keeps the equations at the *target* builds (width divisible by heads, `//` exact) | the equations are checked at executed builds only | a Stated; checked at every executed target (QUOTED `targets` path, frontend.py:4601-4618) |
| generator rounding slack (Llama MLP) | non-multiplicative builder arithmetic | slack interval per generator |
| split factors' sorts when both factors are fixed | no scaling axis separates them | the existing largest-axis rule, stated |
| expected extents (expert load, capacity) | data-dependent | rule + stated law |
| regime (offset of conv / pooled extents dominated) | Θ-statement | crossover + stated |

**Option B2 (CONJECTURE, derive generator growth from the builder's arithmetic).** Call `build(width=U)` where U is an
`int` subclass recording unit arithmetic (`*`, `//`, `+ c`, `int(c * U)`, round-to-multiple); modules keep ctor args as
attributes (`nn.Linear.in_features`), which `Reads.view` already logs (QUOTED `_Builder.__init__`, frontend.py:4537-4540).
Branching on U (`max(U,128)`, `U < k`) is caught as a comparison and refused: it detects clamped laws the third build
only detects by luck. Failures: `math.sqrt`, `torch.empty` of a derived float, any ctor that stores a plain int.
Verdict: worth a spike only after the generator-based core is in; it must stay a *hint verified against the builds*,
never the source.

## 5. Lean placement, driver, conservative path

* `formal/TensorEngine/Core/Units.lean` (Term, eval, `solve`, `growth`, `sort_join`, `split_admissible`, interval
  monomial) CONJECTURE ≈ 250 executable lines; `Core/UnitsApi.lean` (protocol encode/decode like `ReadsApi.lean`,
  ≈ 120); `Proofs/Core/Units.lean` ≈ 700-1,000 (Gauss over Q: invariants rank and row-space preservation dominate).
  The core is 4,155 lines today (wc), so ≈ +1.1-1.4k of it.
* Python: `tensor_engine/units.py` (≈ 150-200): builds the equation list from the typed FX/Graph, calls
  `core.request("units ...")` through the `@verified` wrapper, decodes `Solved` and per-axis terms. It does not solve.
* **Conservative path without the core.** Every axis its own atom and no equations: exactly today's per-axis reading,
  which is sound (each size tuple read and checked on its own) and proves less (no derived relation, no joint rounding).
  `verified(fallback)` returns this; the derivation states `UNAVAILABLE` (QUOTED core.py:31). Consequence: the per-axis
  reading code **cannot be deleted** while a core-less path exists; what is deleted is the *ad hoc layers around it*
  (rounded_extents, third-build special cases, block matching) once the generator reading is the only reading. Decision to
  take (outside this design): is the core-less engine still a product? CLAUDE.md says yes ("conservative path, sound by
  construction"). Then the per-axis reading = the fallback is the one retained piece, ≈0.15k.

## 6. Prototype spec for one cloud worker

Goal: derived terms = shipped dims on the existing frontend corpus, before any deletion.

| item | content |
|---|---|
| files | `formal/TensorEngine/Core/Units.lean`, `Core/UnitsApi.lean`; `tensor_engine/units.py`; the one hook in `_Builder.dim` that records (atom, sizes) and collects equations from `reshape`, `regroup*`, `permute`, `cat`/`split`, `expand`, `linear` |
| functions | `units.equations(builder) -> list[Eq]`, `units.solve(eqs)`, `units.axis_term(atom)`, `units.assign(dim_from_terms)` |
| scope (v1) | exact-product ops only: reshape / view / permute / expand / linear / einsum / attention heads / GQA repeat / embedding. Conv extents, segmented cat, MoE expected extents: v2 |
| gate | a transient assertion in the driver, run once on the cases the tests already build (`tests/frontend_cases.py`, `_heads`, `_split`, `_params`, `_broadcast`, `_layout`, `_maps`, `_stacks`, and `tests/test_frontend_moe.py`'s models; the derivation golden grid): per axis, the derived (Mono, base) equals `Dim(size, base_size)` the shipped path built, per parameter (group, out, in) dims equal `Param.group_dims/out_dims/in_dims`; mismatches are listed, each classified engine bug / differing premise / hand-rule. Removed with the shipped path |
| deletion in the same change | `Traced.rounded_extents` / `rounded_power` / `observed_extent` (4682-4714, 4620-4630), `split_blocks` (4747-4770), `_storage_blocks` / `_singleton_placements` (657-713), `_built_sizes` / `_rounded_base_sizes` / `_block_sizes` (842-912) replaced by joint solves; `Graph.dim` `base_size` stays. CONJECTURE ≈ 0.45k |
| tests that become redundant | none by count; cases pinning *per-axis rounded_extents* behaviour (the "off one power law by the extent's rounding" tests) collapse into generator rounding. The plants for `check_extents`'s position-extent refutation stay (it checks `Primitive.index_map`, a different object: soundness.py:338-340) |

Note on `check_extents`: it checks that each primitive's *derived position extent* (`index_maps.extents`) equals the
executed axis at a site (QUOTED soundness.py:338-352). That is a primitive-level extent typing check, and in this design
the label signature of the stage-1 term replaces `Primitive.index_map`'s extent part; the check becomes "the term's
extents at the site's executed sizes equal the executed shape", the same `extent_exact` theorem instantiated per op. Do
not delete it before stage 1 has absorbed `index_map`.

## 7. Limits and failure modes

| failure | handling | honest status |
|---|---|---|
| non-monomial extent (L − k + 1, floor((L+2p−k)/s)+1) | exact expression + leading unit + offset class | the unit is a Θ-statement; a coefficient law holds in the large-scale regime only, stated |
| data-dependent shape (topk selected counts, nonzero, mask indexing) | `expected` kind with a law, or refused | per-expert load is never executable-checked |
| `ceil(8/3·d)` rounded to 256 (Llama MLP) | a *generator* with rounding slack; φ = width^1 read at ≥ 2 builds; slack ≤ 255 | not a unit of d. The tie ffn = (8/3)d is a premise; at small d the slack exceeds the slack-free reading (stated `base_bounds`) |
| `max(width, 128)`, `min`, clamps | piecewise: refused (as today) | B2 detects at the base build |
| builder with plain-int arithmetic through floats (`int(sqrt(...))`) | generator measured; the relation is a premise | not derivable without B2 |
| rational exponents requiring huge denominators | `EXPONENT_DENOMINATOR` stays a search bound; exact decision = the unique rational e (denominator ≤ D) such that every build's integer is a rounding of n0·r^e in `certified` arithmetic (`rounds_power_law`, forward_check.py:57; `Rounded`) | uniqueness fails at small sizes: refuse "cannot be told apart" |
| two unrelated axes of equal sizes at every build | today merged into one `Dim` by tuple (4716); with atoms they stay distinct unless the graph equates them | a **behaviour change** (identity by unification). CONJECTURE: removes spurious equalities; also removes some accidental ones (a square weight d × d read as one dim): the second occurrence tag (`features`, term.py) already handles repeated dims |
| equal-sized factors in a split with φ = 0 for both (2 × 2) | sort by the stated largest-axis rule | unchanged |
| cat of segments on a *position* axis (concatenated sequences) | segmented position axis; leading unit max; blocks | sort of the seams (keys) not typed |
| tied / shared parameter reads | atoms are per parameter *identity* (`Param` carries an identity, stage-1 adversary S4) | required |

Two hard limits worth stating plainly. (1) Magnitude layer: `y = w·x` has magnitude unit [w][x]·n^κ with κ ∈ {1/2, 1}
(CLT versus LLN); κ is an alignment/coherence fact, never a dimensional one (CLAUDE.md "Alignment is a stated
assumption"). The per-tensor *scale exponents* are therefore the engine's LP rows over `Mono` (QUOTED recipe steps 2-3),
not something extent units derive; units only supply the extents inside those rows (fan_in, counts). Addition of unlike
magnitudes is allowed (max), unlike units-of-measure's type error, because residual branch and stream differ by design.
(2) A units calculus *rejects* models that are fine for torch: any reshape whose factorisation the builder does by float
rounding. That is the correct refusal (the derivation is only sound if the factorisation is exact at every executed build).

## 8. Build order

1. v1: equations and `solve` in Lean for exact-product ops (§6), Python driver, differential assertion on the corpus.
2. Switch `_Builder.dim` to terms; delete the readings in §4.1 table; keep per-axis reading as the core-less fallback.
3. Param role derivation from Ein incidence (needs stage-1 labels on the frontend side); replace the three declared
   dim lists.
4. Segmented dims (fused qkv with unequal blocks), conv / pool exact extents, MoE expected extents.
5. B2 spike (UnitInt), only as a hint.
