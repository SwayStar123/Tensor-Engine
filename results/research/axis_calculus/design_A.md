# Design A: an index-map calculus for axes (2026-12-11, read-only; nothing run)

Master c2b094b52a. Labels: QUOTED (path:line, read this session), PROVED (argument given, not machine-checked), CONJECTURE.
"≈" line numbers are from the brief. Stage 1 = branch `origin/claude/stage-1-primitive-definitions-dfglea` (`defn/term.py`,
`defn/reads.py`, `Core/Term.lean`), precedent = `origin/pro-answers:results/research/primitive_calculus/{RESULT.md,design_structure.md}`.

## 0. Verdict

1. **Yes for extents, sorts and the position / feature / batch roles of every axis that is an index-image of an input or
   parameter axis; no for leaf growth laws and for data-dependent shapes.** A tensor's axes become *atoms*
   `(sort, Ext, growth, origin)`; each data-movement op is one of ~8 *index instructions*; types are derived by composing
   them. What stays observed: the leaf atoms (graph-input axes: the user's `layouts` letters, `frontend.py:1476-1480`; parameter
   slots: their power-law growth, fitted from the builds and stated by `assumptions.traced_power_law`). Everything interior
   is derived and the builds only *check* it. Today the interior is re-fitted from sizes at every tensor
   (`_Builder.dim`, `frontend.py:4715`; 46 `self.dim(` calls; `law` 4601 probes each reading).
2. **Three copies of one fact collapse to one.** Today an extent exists as (i) `Axis.runtime_position` (frontend, a tuple
   expression, `canonical_extent` ≈199), (ii) `index_maps.extents` (`index_maps.py:187`, derived from `Primitive.index_map`
   through `_related` `:279`), (iii) the executed shape, compared by `soundness.check_extents` (`:338`). (i) and (ii) are
   built by different code and agree only by the (iii) comparison.
3. **Net effect (CONJECTURE).** Python: 600-800 lines of axis / extent bookkeeping deleted from `frontend.py`, ≈130 from
   `soundness.py`, ≈150 from `index_maps.py`; ≈450 added (table, glue). Lean: ≈1k executable + ≈3k proof in `Core/Axes.lean`
   and `Proofs/Core/Axes*.lean`. The honest win is not line count but that the two risky decisions (reshape role by "largest
   axis", extent canonicalisation) become theorems instead of heuristics (§3, §4).
4. **Found in the shipped code (QUOTED, relevant to the design).** `reshape` gives each output group "the role of the group's
   largest input axis" (docstring `frontend.py:8956-8962`; `largest = max(group_in, key=lambda k: order(ins[k]))`,
   ≈9060): a role chosen by *size at the builds*, not by structure. The calculus replaces it by factor provenance (§3.3).

## 1. The type grammar

### 1.1 Atoms and tensors

```
Sort    s ::= B | P | K | F                                  -- stage 1's Label sorts (term.py:BATCH,POSITION,KEY,FEATURE)
Ext     e ::= n | v | d | e+e | e*e | ⌊e/n⌋ | e mod n | max(e,e) | min(e,e)    (n literal; n>0 under ⌊⌋ and mod)
Origin  o ::= In(name,k) | Pr(param,side,j) | Fresh(site)    -- leaf, parameter slot (term.py `Param.slots`), opaque result
Atom    a ::= ⟨s, e, g, o⟩        g = growth(e) : Mono        -- g is DERIVED from e, never stored independently
Slot    σ ::= [a₁ … a_m]          -- a mixed-radix word of atoms, row-major; its executed extent is ∏ ext aᵢ
Tensor  τ ::= [σ₁ … σ_r]          -- physical slots in executed order (replaces Value.physical_axes / storage_axes / Axis.merged)
```

`v` ∈ runtime extent variables (graph-input axes `("input", name, k)`), each with a *declared* growth (`graph.seq`'s Mono,
or ONE for a fixed axis). `d` ∈ feature `Dim`s (`graph.py:35`: `Dim.size : Mono`, `base_size`).

`Ext` is `Core/Reads.lean`'s `CExpr` (QUOTED `Reads.lean:18-31`: `const, dim, leaf, add, mul, floordiv, slice, max, min, other`)
with `slice` and `other` expanded to the first rows (conv / pool / resize become macros over `floordiv`). So the extent
language is already in the verified core, with `value`, `exact`, `limit`, `Lim` and `eventualCmp` (`Reads.lean:70-250`).

**Two extent algebras, never mixed in one `+`.** (S) *scale* extents: `Dim` products and same-growth sums,
`Q>0 × Mono` (exact: base size × `Mono`). Equality is `(coefficient, Mono)` equality; `Mono` exponents add under `*`. A sum of
dims with different `Mono` is not a power law, so it is a type error (what the frontend refuses today: "not one power law
over the three builds", `trace` docstring `:1462-1465`). A floored feature extent (`width*4//3`) is a rounded extent:
a stated premise, as `law.rounded` is now. (R) *runtime* extents: integer polynomials in `v` with floor / mod / clamp atoms.
A slot word may carry both kinds (a ViT's `(H/p)*(W/p)` positions times a fixed tap factor).

**Growth (derived):** `g(n)=ONE`, `g(v)=declared`, `g(d)=d.size`, `g(a*b)=g a + g b` (Mono product), `g(a+b)=g a` if equal, else the
componentwise maximum flagged *inexact* (an incomparable pair, e.g. `width + seq`, is `Undetermined`), `g(⌊e/n⌋)=g(e)`,
`g(max/min(e,n))=g(e)`. CONJECTURE (small): Θ-correct along every ray for the sub-fragment without subtraction;
the `Lim` machinery (`Reads.lean:124-172`) gives the eventual value where a literal is subtracted.

### 1.2 What is decidable (the only decisions the core makes about `Ext`)

| question | fragment | verdict |
|---|---|---|
| equality `e ≡ e'` for all runtime values | polynomials with integer coefficients (no floor) | complete: normal form |
| same, floors / mods of integer polynomials by literals | **PROVED (argument)**: let `L = ∏ literal divisors` (nested ones multiplied). Substitute `x_i = L y_i + r_i`, `r_i ∈ [0,L)`. For `n | L`, `⌊P(x)/n⌋ = ⌊P(r)/n⌋ + (L/n) q(y,r)` with `q` an integer polynomial; inner results are again integer polynomials in `y` whose coefficients are multiples of `L/n`, so the outer floor reduces the same way (chain divisibility is why `L` is the *product*). Equal iff the normal forms in `y` agree for every residue tuple `r` | complete up to a cap `L^k ≤ cap`; past it `Unproved` (never "equal") |
| equality with `max / min` | piecewise-polynomial | *eventual* equality (for all `v ≥ v₀`, `v₀` returned): reuse `Lim`, `eventualCmp` (`Reads.lean:124,236`), `EVENTUALLY` (`index_maps.py:23`) |
| inequality `e ≥ 1` (nonempty extent) | same | eventual, same machinery |
| `∃ / ∀` over coordinates inside an extent | would need Presburger quantifier elimination | not needed: the calculus only needs equality and eventual order |
| divisibility `n | e` (the premise of an exact split) | `e mod n ≡ 0` in the above | decided; if it holds only on residue classes the verdict is "holds on `r ∈ R`" and the premise `T ≡ r (mod L)` becomes a **stated** assumption (`Derivation.stated`), never silently assumed |

Multiplication of two *variables* stays outside Presburger (non-linear), but equality of quasi-polynomials does not need
it: the residue argument is exact there. Inequalities between products of variables are only eventual.

## 2. The instruction set

A *morphism* of the atom graph relates an output atom to input atoms. `Ix.eval i ρ c : Option Coord` maps an output
coordinate to the input coordinate it reads (`none` = fill / guard); `Ix.type` is the typing rule (output atoms from input
atoms and the op's attributes); both are Lean functions, so `Ix.type` is the decision and `Ix.eval` the semantics the soundness
theorems quantify over.

| instr | index map (output c ↦ input) | typing rule (output extent; side conditions) | torch ops (table rows) |
|---|---|---|---|
| `Perm π` | `c ↦ c∘π` | atoms permuted, extents unchanged | permute, transpose, t, mT, movedim, swapaxes, einsum-free reorders |
| `Bc a` / `Drop a` | `c ↦ c` ignoring a (`Bc`: a new atom of extent `e`); `Drop` needs `ext a = 1` or a literal pick | `Bc`: fresh atom of origin `Fresh`, sort inherited from the copy source (a *copy*, `Value.inserted`); `Drop`: `ext a ≡ 1` or `Pick k`, `k < ext` eventual | unsqueeze, squeeze, expand, broadcast_to, repeat (as `Bc` + `Cat`/`Pack`), None-indexing, int-indexing |
| `Pack`/`Unpack` (reshape) | mixed radix: `i = Σ_j c_j ∏_{l>j} e_l` | `Pack [a₁..a_k]`: slot word, extent `∏ e`; `Unpack σ [e₁..e_k]`: needs `ext σ ≡ ∏ eᵢ` (**factorisation certificate**, §4 T3), factors inherit σ's atoms' sorts (§3.3) | view, reshape, flatten, unflatten, contiguous, pixel_(un)shuffle after decomposition |
| `Aff a ⟨(b_i,c_i)⟩ o` | `Σ c_i·b_i + o`, guarded `0 ≤ · < ext a` (else fill) | each output atom's extent is **given by a formula of the op's attributes** and *proved* by T1 to equal the count of guarded-valid coordinates: slice `⌈(stop−start)/step⌉` clamped; pad `ext+before+after`; conv / unfold / pool `⌊(ext+2p−d(k−1)−1)/s⌋+1` with a tap atom `u` (`c=d`); ceil-mode pool; flip `c=−1, o=ext−1`; strided / dilated windows | slice, narrow, getitem basic, split, chunk, flip, F.pad (constant), F.unfold / Unfold, conv / pool im2col (stage 1 `Window`), Tensor.unfold, roll (with mod) |
| `Cat a [p₁..p_k]` | `c ↦ (p, c − off_p)` for `off_p ≤ c < off_p + ext p`, `off_p = Σ_{q<p} ext q` | extent `Σ ext p` (same growth, else not a power law (S) / `Undetermined` (R)); all other atoms equal up to `Ext` equality | cat, stack (after `Bc`), concatenated KV cache, CLS token append |
| `Gat a ids` | `c ↦ ids[c_ids]` (data-dependent unless `ids` is a fixed buffer) | output atoms: `ids`' atoms, then the source's other atoms; source atom `a` consumed. Static `ids`: relation `table` (`Reads.lean:Rel.table`); runtime ids: `top` | embedding lookup, index_select, gather with tensor index, take_along_dim |
| `Ein`, `Co`, `Red` | stage 1's (label equality, summed labels) | stage 1 `Defn` labels bound to atoms; equal labels ⇒ equal atoms (unification) | linear, matmul, einsum, softmax, norms, activations |
| `Opaque` | unknown | every output atom a `Fresh` leaf: sort and extent **probed** (today's behaviour), types flagged `unchecked`, the core says so | anything not above (§7) |

Notes. (a) `Aff` is the whole affine family: a pad is `o = −before`; a slice is `c=step`; a conv is two output atoms `(j, u)`
with `c = (stride, dilation)`; so one typing rule, one `eval`, one soundness proof cover `spatial_unfold`, `tensor_unfold`,
`pooling`, `spatial_pad`, `feature_pad`, `pad_positions`, `position_crop`, `index`'s slice branch. (b) conv *transposed* / scatter
ops are the adjoint `Aff†` (sum over the fibre): same extent formula in reverse, one more instruction. (c) circular `roll` is `Aff`
with `mod`; reflect padding is a `Cat` of an `Aff` with `c=+1` and one with `c=−1` (piecewise). (d) nearest `interpolate` by a
literal rational scale `a/b`: `c ↦ ⌊c·b/a⌋` (a floor *inside the coordinate map*, handled by the same residue argument); by a
runtime `size=` it is `Opaque` for the coordinate map but its extent is the literal size.

**Where each torch op gets its instruction: a tiny per-op table, with an exact witness, not decompositions.**

| option | verdict |
|---|---|
| (a) `torch.export` + core-ATen decomposition (≈16 data-movement ATen ops: view, permute, expand, slice, select, cat, index, flip, constant_pad_nd, as_strided, unfold, im2col, ...) | rejected as the *source*: the shipped frontend traces FX modules and functionals (`call_function ≈7041`, `convolution_module ≈6324`), builds graph ops with parameter attachments and checks graph-equals-model; moving to ATen is a re-architecture. Kept as the *reference vocabulary*: every table row's instruction must be expressible as the composition ATen decomposes to |
| (b) table keyed on the frontend's `op_key(n)` normaliser | **chosen**. ≈45-60 rows (permute family 6, view family 5, slice / getitem / narrow / split 5, cat / stack 3, pad 4, unfold / conv / pool windows 6, expand / repeat / squeeze 6, gather / index / embedding 4, flip / roll 2, interpolate 2); each row = op attributes → `Ix` parameters, 1-3 lines. CONJECTURE: ≈150 Python lines |
| (c) derive instruction from the executed op | **as the witness only**. A data-movement op is a deterministic function of *indices*, so running the node once on an `int64` tensor of flat input indices (fill = distinct sentinel) returns its index map *exactly*, no sampling. The core evaluates `Ix.eval` at each build and compares with the witness: finite and exact. This closes the torch boundary for the table (a wrong row is rejected at the user's shapes) and is the only place the calculus touches torch semantics. Ops with arithmetic (bilinear interpolate) are not index maps: table rows say `Ein` with a fixed table, not `Aff` |

Generic frontend (CLAUDE.md "supporting a new op = one small rule"): a new data-movement op is one table row plus, if it
introduces a new affine shape, nothing (it is an `Aff`); a new `Ein` op is a stage-1 `Defn`.

## 3. Roles, inferred

### 3.1 The atom graph

Nodes: atoms. Edges: *identity links* (the same coordinate: `Perm`, `Ein`/`Co` equal labels, `Aff` with `c=1,o=0`, `Bc`'s copy
source) and *morphisms* (`Aff` general, `Cat` part, `Pack` / `Unpack`, `Gat`). Origins propagate along identity links; along a
morphism the sort is preserved and the origin extended (`Aff(In(x,1))`). Equivalent to stage 1: its labels equal ⇒ same
coordinate space; Design A adds morphisms between *different* spaces.

### 3.2 Sort inference (every rule reads structure; no names, no sizes)

| sort | rule | what it replaces |
|---|---|---|
| leaf sorts | graph-input atoms carry the user's declared layout letter (B / T,H,W,S,D → P / F,C); **the declaration is the only axis-typed input**. All else below is derived | `layouts` string; per-op `role` assignments |
| B (batch) | an atom of origin `In` declared B, **verified diagonal**: in every use its coordinate is untouched (never in `Aff` with `c≠1`, never a `Cat` axis, never summed except by the loss sink). A declared-B atom failing this is a type error (coupling over examples) | `couples_slots`, `local_along` batch checks, "batch axis" refusals |
| P (position) | `Aff`/`Cat`/`Gat`-reachable images of declared P atoms; coupled by ops (windows, masks, scans) | `Axis.role == "pos"` |
| K (key) | an atom in the **same origin class as another atom of the same tensor** (a *twin*), born by an `Ein` whose operands each carry that class (`bqd,bkd->bqk`), and **consumed** (summed / normalised) before the loss sink. A twin that reaches the sink unconsumed is P, not K (today `keys=None`: "no loss role") | `Axis.keys`, `key_axis`, `key_consumed`, `finite_key_count` |
| F (feature) | origin `Pr` or declared F/C; interior feature atoms are *unified with the parameter slot* of the `Ein` that produced them. Two different growths in one equality class = type error (a residual add of mismatched widths) | `self.dim(*sizes)` per tensor, `feat_dims` comparisons |
| *parallel F* | an F atom (from an `Unpack` of an F slot) that is **diagonal in every use** until a matching `Pack` or the sink: heads, groups, experts. Not a new sort: derived property `diag` (stage 1 `local_along`) on an F atom | head / group axes inferred from `num_heads` attributes and sizes (`frontend.py:6800`, `_validate_gqa_heads :536`) |

### 3.3 Slot words and the "largest axis" rule

A reshaped slot is a word of atoms; **each factor keeps its own sort**. Merging `(B, T)` into rows gives a word `[B, T]` (replaces
`Axis.merged`, 16 occurrences); Swin's window partition gives `[B, Hw, Ww]` with `B`-sorted batch and `P`-sorted window factors, and
the later in-window attention is typed iff its position atoms are whole slots of P factors (today assumed: "the position-reading
ops after it read the executed rows", `regroup_rows` docstring). A *token merge* (positions folded into channels) is a word
`[F, P_fixed]` consumed by a parameter slot: it is a fan-in factor; a later `Unpack` returns the P factor exactly because it was never
renamed. So the heuristic "role of the group's largest input axis" disappears: the group's output atoms are the factors the
certificate says they are.

### 3.4 Parameters: embedding / readout / hidden, fan_in / fan_out

For each use of a parameter, per scaling axis `a`: `fan_in` = the slot atoms **summed** by the `Ein` (or selected by `Gat`),
`fan_out` = the slot atoms **in the output**. Role = the pair `(g(fan_in).get(a) > 0, g(fan_out).get(a) > 0)` read off the slot
`Ext` growths (which are the leaf-fitted laws):

| (fan_in grows, fan_out grows) | role | structural reading |
|---|---|---|
| (no, yes) | input-like (embedding, patch embed) | `Gat` or `Ein` against a fixed-extent input atom |
| (yes, no) | readout | `Ein` whose output atoms reach the sink without another parameter contraction |
| (yes, yes) | hidden | |
| (no, no) | fixed (a small head, a constant embedding) | no scaling rule |
| no fan-in contraction (`Bc`-added or multiplied) | bias / gain | one slot |

Roles are **per use**: a tied embedding reused as a head has two use-types, which the calculus reports instead of dropping
(the precedent's point that `Param` carries an identity, RESULT §2.1). Multi-axis growth (width, experts, depth) classifies per
axis from the `Mono`s, which is what the exponent solver already consumes.

### 3.5 Heads, groups, experts

Not a new sort and not a separate growth axis: they are a **factor of a split that is `diag`**. The split certificate (§4 T3) fixes
the growth distribution: `width = heads·head_dim` with `g(width) = g(heads) + g(head_dim)`, each case a different type:
`(1,0)` heads grow (head_dim fixed: fan_in of the per-head projections is fixed, heads multiply the parameter groups),
`(0,1)` head_dim grows. Both are the same `Unpack` with different certified growth vectors; today the choice sits in
`self.dim(*outs[k])`, observed from three builds. GQA is a *shared* factor: query heads `h = g·r` is an `Unpack [g, r]`, K and V
carry only `g` and are `Bc`-ed over `r`; the group atom `g` is the equality class present in all of q, k, v, and `r` appears in q only
(`_validate_gqa_heads`'s divisibility is the split's `n | ext`). Experts: an F atom of origin `Pr` (stacked slot) consumed
diagonally by a grouped `Ein`, selected by a `Gat` / stage-1 `Sel` over router atoms; the per-expert data exposure `B·a/N`
(CLAUDE.md §7) is the count of the router's `Sel` cardinality, a stage-1 fact, not an axis fact.

### 3.6 Worked derivation (hand)

`x:(B,T,d)` → `view(B,T,h,dh)` → `transpose(1,2)` → scores `bhtd,bhsd->bhts` → softmax → `bhts,bhsd->bhtd` → `transpose; view(B,T,d)`.
1. `x`: slots `[[B],[T],[d]]`, `d = Pr(W_q,out,0)` (via the linear that produced it), `T = In(x,1)` with extent `v_T`.
2. `Unpack [d] [h,dh]`: certificate `ext d = h·dh`; base `64 = 8·8`; builds give `(8,8),(16,8),(32,8)` and `d: 64,128,256`: the vector product matches at
   every build and `g(h) = width¹, g(dh) = ONE`, sum = `g(d)`. Sorts: both factors F. `h` is `diag` in every use up to the final `Pack` ⇒ parallel F.
3. Scores: the `Ein` has `t` from q and `s` from k; both are images of `In(x,1)` by identity links ⇒ same origin class ⇒ twin; `s` is summed by the
   second `Ein` (consumed before the sink) ⇒ `s : K`, `t : P`. Key count = `ext s = v_T` (cross-attention: `ext` from the key operand's own origin; today
   `finite_key_count`, `checked_key_count` ≈240-263).
4. `Pack [h,dh] → d`: certificate reversed; `W_o`'s fan_in slot `d` is again an F with the same class ⇒ `Pr(W_o,in,0)` unified with `d`, no
   `self.dim` call.

## 4. "Checked by construction": theorems and what runs

All statements are Lean-like signatures; `Ext.eval ρ` is `CExpr.valueWith`, `Env` a map from runtime variables to naturals, `Prem` a
list of stated divisibility premises (T3).

```lean
-- T0  the normaliser is the decision procedure for extent equality
def Ext.eqv (cap : Nat) (e e' : Ext) : Verdict            -- Equal | Unproved | EqualFrom (v₀ : Env)
theorem eqv_sound  : Ext.eqv cap e e' = .Equal       → ∀ ρ, e.eval ρ = e'.eval ρ
theorem eqv_sound_from : Ext.eqv cap e e' = .EqualFrom ρ₀ → ∀ ρ ≥ ρ₀, e.eval ρ = e'.eval ρ
-- T1  an instruction's stated extent is the number of valid output coordinates (independent of torch)
def Ix.type  : Ix → List Atom → Option (List Atom)
def Ix.eval  : Ix → Env → Coord → Option Coord
theorem type_extent : Ix.type i ins = some outs →
    ∀ ρ, (Ix.validOutputs i ins ρ).card = ∏ a ∈ outs, a.ext.eval ρ
-- T2  composition: types and index maps compose; the position relation of stage 1 is a projection
theorem eval_comp   : Ix.eval (i₂ ∘ i₁) ρ = Ix.eval i₁ ρ >=> Ix.eval i₂ ρ
theorem rel_sound   : Ix.toRel i = r → ∀ ρ c, Ix.eval i ρ c ∈ r.denote ρ c     -- Reads.Rel (Reads.lean:418)
-- T3  a split certificate: the factorisation, its premises, and what it implies for growth
def Ix.unpack (σ : Atom) (es : List Ext) (cert : Cert) : Option (List Atom)
theorem unpack_sound : Ix.unpack σ es cert = some fs →
    (∀ ρ ⊨ cert.prem, ∏ f ∈ fs, f.ext.eval ρ = σ.ext.eval ρ)
  ∧ Ix.eval (.pack es) ρ ∘ Ix.eval (.unpack es) ρ = id
theorem unpack_growth : Ix.unpack σ es cert = some fs → growth σ = Σ f ∈ fs, growth f
-- T4  roles are properties of the typed graph
theorem diag_sound  : diag G c = true → ∀ coordinate perturbation at c, outputs change only at c   -- stage 1 local_along
theorem sort_batch  : Typed G → (declared B atom a, diag G a) → examples are independent        -- no op couples a
-- T5  growth is the Θ-class of the extent on every ray (positive fragment); eventual elsewhere
theorem growth_theta : positive e → ∃ c₁ c₂, ∀ ρ in the power-law family, c₁·mono ρ ≤ e.eval ρ ≤ c₂·mono ρ
```

**The theorem a "well-typed composition's derived extent equals the executed shape at every build" is really two parts.**
(i) Calculus-internal and *proved* (T1-T3): composing typing rules yields an extent equal to the number of valid coordinates of the
composed index map, for **all** environments satisfying the stated premises. (ii) The *binding* of a torch op to an instruction
and the leaf laws are the boundary: for data movement the iota witness checks (ii) exactly at each build (§2c); for leaves it is the
stated power-law / declared-extent assumption. So the end-to-end claim is "derived = executed at every traced build, and = the true
extent at every shape in the family under `traced_power_law` and the listed premises", with the one-time boundary check stating what
it rests on. CONJECTURE (not proved): the iota witness at three builds per axis pins down an affine index map uniquely; for `Aff` with
literal coefficients two builds with distinct extents do, so the table row is *rejected*, not inferred, on mismatch.

**What replaces `check_extents` / `check_index_map` at runtime.** One core decision, `axes.check graph builds witnesses :
Verdict` (Lean `Core/Axes.lean`, protocol op `axes.check` beside `reads.*` in `Core/Api.lean`):
1. type the atom graph (T1, T2): output a type per tensor or the first rejected site and reason;
2. check each split certificate (T3) and emit the **stated premises** it relies on (`T ≡ r mod L` etc.) into `Derivation.stated`;
3. evaluate the derived extents at each build and compare with the recorded shapes (finite integer equations, in the core);
4. evaluate `Ix.eval` at each build against the iota witness for table-bound sites;
5. derive `position_map` facts (`rows`, `keeps`, `of`, `gathers`) from the instruction class (T2): `Perm`/identity ⇒ `rows`, `Aff` ⇒ `gathers`
   (one input position per output position, injective iff `|c|≥1` per coordinate), `Cat` ⇒ `keeps`-with-part.
Without the core every extent is `NOT_DERIVED` (`index_maps.NOT_DERIVED`) and the run says so (the conservative path of CLAUDE.md);
the probes of `check_extents` (`soundness.py:338-425`, DRAWS of `torch.randn` bumps for `rows` / `gathers`) survive **only for
`Opaque` sites**. Per the latest commit ("core-proved checks need no plant") a theorem-covered check carries no plant.

## 5. Relation to stage 1's Defn labels

Same label space, lifted: a stage-1 `Label(name, sort, dim, count)` is an op-local coordinate space; an **atom** is that label
instantiated at a graph use site, with a derived `Ext` and `Origin`. Binding a `Defn` at a site (the "torch fn → defn + argument
binding" table of `design_structure.md` §2 last row) unifies operand atoms with labels; label equality is the identity link.
What stage 1's `Li` bucket calls "perm, regroup, slice, concat, gather, window, shift, cumsum, rotate" (each a `Reads.Rel`, term.py docstring) is
exactly the instruction set above with types attached: `Li` is the untyped shadow of `Ix`. `laid_out` (`term.py`: `Label` tuple from `t.physical_layout`)
is the slot word of §1.1 computed by hand per primitive; in Design A a tensor's slots are *derived*, and `physical_layout` becomes a
checked output (T3 + iota witness) instead of the input of `laid_out`. `Label.count` / `shows` (visible keys) stay stage-1 facts
(counts, not coordinates).

| new / changed Lean | contents | size (CONJECTURE) |
|---|---|---|
| `Core/Axes.lean` | `Atom`, `Slot`, `Ix`, `type`, `eval`, `toRel`, atom-graph unification, role inference, `axes.check` | ≈1.0k executable |
| `Core/Ext.lean` (split out) | `Ext` over `CExpr`, residue normal form, `eqv`, eventual verdicts, growth | ≈450 executable (inside the 1.0k if kept together; own module for the build graph) |
| `Core/AxesApi.lean` | text protocol for `axes.check` (tokens, as `ReadsApi.lean`) | ≈150 |
| `Proofs/Core/Axes*.lean` | T0 (≈1.2k: the residue lemma dominates), T1-T3 per instruction (≈80 × 8), T4 reuse stage 1's diag proof, T5 | ≈3k |
| `Core/Reads.lean` | `Map.rel` of data-movement ops now built by `Ix.toRel` | ≈-100 |

## 6. Prototype (one cloud worker, one task) and what it deletes

**Scope: typed extents for data-movement ops, shadow mode, no roles yet.** Instructions: `Perm`, `Bc/Drop`, `Pack/Unpack`, `Aff` (slice, pad,
conv / pool / unfold windows), `Cat`. No `Gat` (embedding stays shipped), no role inference.

| file | function | purpose |
|---|---|---|
| `formal/TensorEngine/Core/Ext.lean` | `Ext.eqv`, `normal`, `residueClasses` | T0 executable + its soundness in `Proofs/Core/Ext.lean` |
| `formal/TensorEngine/Core/Axes.lean` | `Ix`, `type`, `eval`, `check` | T1-T3 for the five instruction families |
| `formal/TensorEngine/Core/AxesApi.lean` | protocol `axes.check` | one request per traced graph |
| `tensor_engine/axes.py` | `AxisProg` (list of `(fx node, instr row, operand atoms, attrs, per-build shapes)`), `table` (the ≈45 rows), `witness(node)` (the iota run), `check(prog) -> Verdict` through `core.request` | ≈300 lines |
| `tensor_engine/frontend.py` | one hook in `_Builder` after each handled node: `self.axes.record(n, ...)` | ≈30 lines, additive |
| `tests` | none generated | the gate below is a check the core performs |

**Gate: derived = shipped.** For every graph the existing frontend tests trace through reshape / flatten / unflatten / concat /
slice / crop / pad / unfold / conv / pool (the cases at `tests/test_frontend.py:7823, 7847, 7990, 8085, 8113, 8139, 8163, 8219,
8239, 8261, 9764, 9822` and `test_physical_layouts.py`), shadow mode asserts for every `Value`: (a) the derived atom list's sorts equal
`Axis.role` per slot word factor; (b) `Ext.eqv(derived, canonical_extent(Axis.runtime_position)) ≠ Unproved` or a recorded reason;
(c) derived extent at each build equals the executed shape; (d) the iota witness equals `Ix.eval`. A mismatch is a finding (engine bug,
table bug, or `canonical_extent` incompleteness), never silenced. Only after the gate is green on all models does the deletion PR follow.

**What it then lets us delete** (spans are the brief's line numbers + `def`-to-next-`def` spans measured here; "kept" = the
graph-op emission and parameter plumbing, about 40-60% of each span):

| where | span | removed by the calculus |
|---|---|---|
| `frontend.py` `canonical_extent`, `_combined_terms`, `padded_extent` | ≈199-240 | `Ext.eqv` in the core; the Python normaliser disappears |
| `finite_key_count`, `checked_key_count` | ≈240-263 | key extent = twin's `Ext` |
| `Axis` fields `runtime_position`, `source_extent`, `merged`, `keys`, `inserted` (53 + 16 uses) | ≈177-190 | derived: slot word + origin |
| `runtime_extent`, `depends_on_runtime_extent`, `rebase_position_lineage` | 4865-4930 | atoms carry their origin |
| `reshape` + `regroup_rows` + `regroup_features` | 8956-9210 (≈250) | `Unpack`/`Pack` + certificate; keeps ≈40 lines of graph emission |
| `spatial_unfold`, `tensor_unfold`, `pooling` | 9372-9502 (≈130) | one `Aff` row each; keep the `g.unfold` emission |
| `spatial_pad`, `feature_pad`, `pad_positions`, `spatial_interpolate` | 7366-7524 (≈160) | `Aff` rows; extent and "nonpositive spatial extent" refusals (`:9380`) become `ext ≥ 1` eventual |
| `concat` (position / batch / feature branches), `position_copies`, `copy_axis` | 9541-9620, 9724-9750 (≈110) | `Cat` + `Bc` |
| `index` (slice / int / None branches; `gather` branch stays) | 9751-9888 (≈90 of 138) | `Aff`, `Drop`, `Bc` |
| `position_crop` | 9913-9950 | `Aff` |
| `soundness.py` `check_extents`, `unchecked_extent`, `_evaluable` | 296-425 (≈130) | `axes.check` steps 3-5 (kept for `Opaque` sites only: ≈30 lines) |
| `index_maps.py` `extents`, `_source`, `_transfer`, `_related`, `_shared`, `_input_axis` | 187-310 (≈125) | derived extents come from `axes.check`; `Primitive.index_map` positions of data-movement kinds become `Ix.toRel` |
| `graph.py` `count_value` (the tuple extent evaluator, `:72-101`) | 30 | `CExpr.valueWith` |

Total span ≈1.5k; CONJECTURE net deletion ≈ 800-1,000 lines (graph emission stays). 46 `self.dim(` call sites reduce to the
parameter leaves + `Opaque` outputs; the 544 `FrontendError` raises lose the extent / role family (reshape, unfold, concat,
crop messages: ≈60-90 of them, CONJECTURE).

**Tests that a theorem covers (CONJECTURE: by statement, to be confirmed against bodies).**
Redundant as typing checks (the derived expression, canonical form or role is now T0-T3): `test_frontend.py` `test_extent_canonicalisation_flattens_associative_trees_and_folds_literals`
(10166, = `eqv_sound`), `test_physical_reshape_infers_runtime_position_extent` (7823), `test_physical_reshape_tracks_*` (7990, 8085, 8219),
`test_physical_reshape_split_*_checks_traced_extent_at_execution` and `..._replays_its_runtime_extent` (8239, 8261: the
split certificate), `test_traced_counts_are_the_engine_batch_axis_and_executed_conv_pool_extents` (3168, T1), the extent halves of
`test_spatial_extent_transform_accepts_same_literals_across_builds` / `..._rejects_differing_literals` (9874, 9895),
`test_spatial_pad_rejects_nonpositive_traced_extent` (9934); `test_soundness.py` `test_the_extents_not_compared_with_execution_are_the_listed_ones` (342)
and `test_a_channels_first_extent_is_compared_at_its_recorded_axis` (352) with its plant. Kept (they test execution, gradients and
changed-extent runs, not typing): `test_concat_over_*_executes_changed_extent_and_gradients` (8113, 8139, 8163),
`test_spatial_extent_transform_executes_*` (9764, 9822), `test_fixed_attention_masks_execute_at_changed_extents` (4417), attention key-count behaviour (5067, 9975, 10002, 10024: key
roles) until K inference lands.

## 7. Limits (what this design cannot handle)

| case | why | status |
|---|---|---|
| data-dependent gathers: top-k indices, argsort, `where` / `masked_select` / `nonzero`, MoE routing coordinates | coordinates (and for ragged ops the *extent*) depend on values; `Gat` with runtime ids has relation `top` | extent typed when fixed (`Sel` k, capacity); ragged extents unsupported (`Opaque`); the engine's stated "selection fixed within a step" stays a stage-1 `Sel` premise |
| ragged / padding masks | validity of a padded position is a value; only the padded extent is typed | padded atom typed P with *unknown* validity; `reject_runtime_masks` (≈6712) stays |
| non-affine index maps: adaptive pooling with runtime windows, interpolate with runtime size, bilinear / bicubic (weights), `Tensor.as_strided` with runtime strides, `unique`, sort / scan permutations | outside `Aff` | `Opaque` coordinate map; extent still typed where it is a literal or a floor of a runtime extent; bilinear is `Ein` with a fixed table (stage 1) |
| extents with products of runtime variables inside floors beyond the residue cap `L^k` | normaliser incomplete there | `Unproved`, refuse or state; never "equal" |
| feature extents that are not one power law (`max(width,128)`, `width + seq`) | scale algebra (S) is a monoid | unchanged refusal; the calculus does not weaken it |
| leaf growth laws | still observed from ≥3 builds (parameters) and declared (inputs); the calculus reduces *where* they are fitted, not whether | `traced_power_law` stays stated |
| sorts at graph inputs | declared by the user (`layouts`); batch independence is verified, but a P-vs-F mislabel of an input axis that every op treats consistently is not detectable | stated |
| value roles (`kind`: ids / const / param / gathered / feature_map / objective, `Value.kind` in `frontend.py`) | about values, not axes | unchanged |
| tied / re-read parameters: roles per use | calculus reports both use-types; scaling rule for the sum is the open Tier-1 problem (RESULT §7) | reported, not solved |
| torch ops whose semantics differ between versions (e.g. `interpolate` rounding) | the iota witness is run on the user's installed torch: a version change is caught per site, not proved | by design |

## 8. Risks and what would make me drop this

1. **Residue normaliser blow-up (cap).** `L^k` for conv chains with strides 2 and `H,W,T` all runtime is `2^3`-`6^3`: fine; nested ceil-mode
   pools and three-variable products may exceed any cap. Stop rule: if the shadow gate leaves `Unproved` on >5% of traced extents, T0
   must be redesigned (symbolic quasi-polynomials) before any deletion.
2. **Witness cost / availability.** Iota runs need the node's callable on a different input. Exported / Dynamo paths (`use_export`) may not
   expose it; there the table row is trusted with a stated premise instead (one more line in `Derivation.stated`).
3. **Role inference for K and `diag` needs the loss sink**; objectives with several sinks (`Objective`, `objective_reduction`) must expose each.
   Until stage 1's `Red`/`Ein` summed-label facts exist for every kind, K stays shipped.
4. **Proof size is dominated by T0.** If the residue lemma is not proved by the end of the first task, ship T0 as the *sound* normal-form-only
   check (complete for polynomials, `Unproved` on floors) and keep floors on the shipped path: it still deletes `canonical_extent` and the
   polynomial cases, and the residue lemma becomes a follow-up (precedent: the "stop rule for 4a").
