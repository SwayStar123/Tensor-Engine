# Adversary against Design A (index-map calculus), 2026-12-11, read-only

Master c2b094b52a. Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Grades: BREAKS / DENTS / HOLDS.
Nothing was run. Quoted code re-read this session: `frontend.py` 199-240, 8956-9070, 9107-9135; `Reads.lean` 10-60;
`census_builder.md` 255-300; `torch_prims.md` 124.

## Scorecard

| # | attack | grade | one line |
|---|---|---|---|
| 1a | residue splitting sound when it says Equal | HOLDS | argument below is correct |
| 1b | decidable / complete enough | DENTS | universe "all ρ" too strong; sqrt, non-literal divisors, cross-input relations fall outside |
| 2 | reshape typing, coinciding factors | HOLDS for provenance; DENTS for growth | atoms are provenance-typed, so size coincidence cannot mis-type; but split-factor *growth* is still observed |
| 3a | sort B "verified diagonal" | BREAKS for routed MoE | `Gat` with runtime ids over a merged `[B,T]` word is not diagonal; capacity routing couples examples |
| 3b | K by "twin origin" | BREAKS (as stated) | cross-attention, Perceiver latents, KV cache concat, linear attention have no twin |
| 3c | param role (fan_in, fan_out growth pair) | DENTS | "selected by Gat" counted as fan_in gives wrong fan-in for expert / vocab tables; table's structural column contradicts its growth column (LoRA-A) |
| 4 | heads/groups/experts as diag factors | DENTS | repeat_interleave not in `Aff`; r = H/Hkv needs Mono division; scatter/index_add dispatch is `Opaque` |
| 5 | channels-first / lazy permutes | DENTS | conflates logical word order with engine storage order; layout emission (regroup_*) is not typing |
| 6a | iota witness vs "proofs replace tests" | HOLDS (as runtime check), DENTS (strength) | same status as graph-equals-model, but cannot see odd residues at even builds |
| 6b | ~50-row table is frontend.py again | DENTS | argument parsing is most of those handlers; 150 lines is low |
| 7 | deletion 800-1000 lines | BREAKS | design's own span table sums to ~1.2k, not 1.5k; net after additions is ~100-350 |
| 8 | Lean statements | DENTS | T1 vacuous-prone, T5 only on one family, T3 growth statement conflates sum with distribution |
| 9 | silent fallbacks | DENTS | three found |

## 1. Extent equality

### 1a. Soundness of "Equal" — HOLDS (PROVED)
Claim: write x_i = L·y_i + r_i, y_i ≥ 0, r_i ∈ [0,L), L = product of all literal divisors. For n | L and integer polynomial P,
P(Ly+r) = P(r) + L·Q(y,r) with Q integer polynomial, and ⌊(c + L·Q)/n⌋ = ⌊c/n⌋ + (L/n)·Q for every integer c, Q
(floor identity on Z, so negative intermediate values such as conv `e+2p−d(k−1)−1` below zero are fine). The result is again an integer
polynomial in y with coefficients multiples of L/n. The next floor by m needs m | L/n; the product convention L = ∏ of all divisors
(also with multiplicity) gives it. Equality of two such residue-indexed polynomials in y over y ∈ N for each of the finitely many r
is polynomial identity (infinite set), hence the verdict "Equal" implies equality at every x ≥ 0. Sound. The proof cost (≈1.2k Lean) is real
but there is no hole.

Subtle point the design misses: `Ext.eqv` equal for all x ∈ N is strictly stronger than equal on the domain of use. That never
produces a false Equal; it produces false `Unproved` (see 1b).

### 1b. Completeness — DENTS
| construct | real source | why the calculus fails | fix |
|---|---|---|---|
| `int(math.sqrt(N))` for square grids (ViT pos-embed interpolation, `h = w = int(N ** 0.5)`) | common | no sqrt in `Ext`; Ext equality `h*w ≡ N` is not a polynomial identity (CONJECTURE: holds only on perfect squares) | `Unproved` plus a stated premise "N is a perfect square"; never "Equal". The design mentions premises only for divisibility; add square-ness as a premise class |
| divisor not a literal: `T // x.size(2)`, `n_rep = H // Hkv` computed from two runtime or per-build quantities | GQA `repeat_kv`, window count `H // ws` where ws read from a tensor | grammar says "n literal; n>0 under ⌊⌋ and mod" (design_A.md:36) | either allow `Dim` divisors with Mono subtraction (see 4) or refuse; the design has neither |
| equality that holds only through a relation between two input variables (`T_src = T_tgt`, `T = (H/p)(W/p)` when the user passes pre-patchified tokens) | encoder-decoder, ViT with both forms | free variables v are independent in `∀ρ` | relation declared by the user's layouts (stated premise), else `Unproved`. Silent if implemented as variable unification |
| clamped extents: conv/pool output below one tap is `max(0, …)` | all stride/dilation ops at small sizes | `eqv` is polynomial-with-floor; the clamp is `max`, handled only "eventually" | already conceded (§1.2 row 3) but then every conv output extent is `EqualFrom ρ₀`, so most typed extents carry a threshold the core must thread into `Derivation.stated`. Unclear who consumes ρ₀ |

Cap: L^k blow-up. 3 runtime vars (B, H, W) with strides 2,2,2,3 (stem 2, pool 2, stage 2, patch 3): L = 24, 24³ = 13,824 residue tuples,
each a polynomial identity. Not fatal, but "5% Unproved" stop rule (§8.1) will fire on any nested ceil-mode network. CONJECTURE.

## 2. Reshape / mixed radix — HOLDS for typing, DENTS for growth

Provenance, not Ext equality, links atoms (word of atoms, `Unpack` returns the atoms the word held), so these cannot mis-type:
- B = T = 8 at all builds, `flatten(0,1)` then `view(T,B,D)`: row-major word `[B,T]` split `[8,8]` returns `[B,T]` in order. The first output slot IS the B coordinate (torch reshape is positional), whatever the user's naming. Sort typing is correct. HOLDS. (The design should say so; today's frontend gets this wrong only through the largest-axis rule.)
- merge then a different split, `(B*T, D) -> (B*T//2, 2, D)`: word `[B,T]` cut at a non-atom boundary needs T even; the result `[B,⌊T/2⌋]` and `2·` part gives a mixed-sort slot (B-factor times P-factor). Design gives "factors inherit sorts" (§1.3 T3) with no rule for a *straddling* cut. Needs: a slot whose word mixes sorts is typed by its word, and a later op that is not diag in the B-part is a type error. DENTS (named change: straddling cut = word with a residue premise).

The real hole (DENTS, near BREAKS for the headline claim "everything interior is derived"): in `x.view(B,T,h,dh)` with `h` and `dh` python literals from config, the factor extents differ per build (8,16,32 vs 8). They are not `Ext` literals `n`; each is a new leaf, and the certificate `ext d = h·dh` only checks the SUM of growths. A design can fit `(g(h), g(dh)) = (1,0)` or `(½,½)`; both satisfy the certificate whenever h·dh = d at every build. Hence the growth of every literal-factored split is still read from the three builds (`_Builder.dim`), exactly where the design says it is removed (§0.1: "everything interior is derived"; §3.5: "today the choice sits in self.dim, observed"). Design_A §3.5 concedes the observation without updating §0.1. Fix: state in the verdict that any split factor not given by a size expression of the traced graph (FX `x.size()` / `-1`) is a leaf, and report it as such.

## 3. Roles

### 3a. B "verified diagonal" — BREAKS for routed MoE
Rule (design_A.md:125): declared-B atom must be untouched in every use, "else type error".
Standard sparse MoE:
```python
x = x.view(-1, d)                         # word [B,T]
ids = router(x).topk(k).indices           # data-dependent
order = ids.flatten().argsort()           # sort-based dispatch
xs = x[order // k]                        # Gat over the merged word
y = expert_ffn(xs)                        # grouped Ein, E diag
out = torch.zeros_like(x).index_add_(0, order // k, y)   # adjoint, runtime ids
```
`x[order//k]` reads input coordinate `order//k` for output coordinate c: a runtime map over the word that contains B. Not diag. With capacity (token dropping, expert-choice routing), outputs of one example depend on other examples' tokens: B coupling is true, not a typing artefact. The design's answer ("stage-1 `Sel` premise", §3.5, §7) contradicts §3.2's "type error": either every routed MoE is rejected or B is silently declared diag under a premise. Fix: sort B = "diag unless the only B-touching ops are `Gat` / adjoint with ids that are themselves functions of single-example data"; routing with a cross-example op (capacity, expert-choice, `cumsum` over tokens) must state the coupling premise explicitly. Also `index_add_` / `scatter_add` have no instruction (the table has `Gat` and "adjoint Aff†" only for affine) so the combine step is `Opaque` and the whole MoE block falls to today's probes (§7 admits "MoE routing coordinates" but §3.5 sells the experts case).

### 3b. K by twin origin — BREAKS as stated
Rule (design_A.md:127): K = atom in the same origin class as another atom of the same tensor, born by an Ein whose operands each carry that class, consumed before the sink.
| model | scores tensor | twin? | consequence |
|---|---|---|---|
| decoder cross-attention | `q: In(dec,1)`, `k: In(enc,1)` | no, different origins | key atom typed P, not K; `finite_key_count` deleted for nothing |
| Perceiver / latent bottleneck | `q: Pr(latents)` (fixed extent), `k: In(x,1)` | no | key axis is a *position* of the input; "twin" absent |
| KV cache | `k = cat([past, new])`, origin `Cat(In(cache,1), In(x,1))` ≠ `In(x,1)` of q | no (Cat origin differs) | same |
| linear attention `(q kᵀ)v` reassociated as `q (kᵀ v)` | `kᵀv` sums positions with no score tensor | no | position summed with no softmax: K and P indistinguishable structurally |
| causal-conv / mean-pool over positions | position atom summed | not a twin | plain P reduction |
The design's own worked example (§3.6 step 3) quietly switches to "ext from the key operand's own origin", i.e. to a different rule. A structural definition that survives: K = a position atom of one operand that is summed by an Ein in which another operand's *distinct* position atom is kept (attend-over), with softmax/normalisation in between, not twinness. Whether "consumed before the sink" is distinguishable from P-summation is CONJECTURE: structure alone cannot tell softmax-normalised mixing from plain sum without the Defn's `Red` kind; the engine then needs the primitive (stage 1 `Co`/`Red`) to say so, which is a per-primitive fact again, not derived. DENTS to BREAKS depending on how much of `Axis.keys` the design claims to remove (§8.3 admits "K stays shipped").

### 3c. Parameter roles — DENTS
- Table (design_A.md:147-153) maps (fan_in grows, fan_out grows) to {input-like, readout, hidden, fixed} and in the same table gives a *structural* reading ("output atoms reach the sink without another parameter contraction"). These disagree: LoRA `A: d -> r` (r fixed) is (yes,no) = "readout" by growth and a hidden-to-bottleneck by structure; a width-fixed model scaled in depth only has every weight (no,no). The rule the engine needs is the growth pair (μP: infinite-in/finite-out), so drop the structural column; "embedding / readout" are then just two cells, not roles to infer. HOLDS in substance after that edit.
- `fan_in` includes atoms "selected by Gat" (§3.4). Embedding vocab V and expert tables `W[E,d,f]` selected by ids: selection has fan-in count 1 (top-k) not E. If E is a scaling axis, summing E into fan_in gives a Mono product `E·d` instead of `d`: wrong exponent on the expert axis. Fix: three classes of slot atoms: summed (fan-in), selected (index; count = Sel cardinality), kept (fan-out). One extra column; stage 1's `Sel` already has the count.
- Per-use roles: tied embedding handled (reported). Good.

## 4. Heads, groups, experts

| construct | design's typing | break |
|---|---|---|
| `k[:,:,:,None,:].expand(B,T,g,r,dh).reshape(B,T,g*r,dh)` (HF `repeat_kv`) | `Bc` of a fresh atom r then `Pack [g,r]` | `Bc` "sort inherited from the copy source" (row 2): r is born from a *size-1 inserted* dim with no source atom. Today `Axis("pos", inserted=True)` is typed pos at birth then retyped (census_builder §7.7: "seven places"). The design reproduces the bug unless a size-1 inserted atom is given the sort of the atom it is broadcast *against* (the q head word's r factor). Name this rule |
| `k.repeat_interleave(r, dim=2)` | not in the instruction table | index map c ↦ ⌊c/r⌋ is a floor *inside the coordinate map*. §2 note (d) mentions it only for nearest interpolate; `Aff` is `Σ c_i b_i + o` (row 4). Add a row `Aff` with a floor, or define `repeat_interleave` as `Bc` + `Pack [g,r]` (identity link on g). Both are small, but without it GQA's central op is untyped |
| `k.repeat(1,1,r,1)` | `[r,g]` order, c ↦ c mod g | opposite word order to `repeat_interleave`; q's split must match. Provenance catches a mismatch; Ext equality cannot when g = r (typical base config 4 kv heads × 4) |
| growth of r = H/Hkv | grammar has Mono sum (product) only; `copies = output.size − input.size` (torch_prims.md:124) is a Mono *difference* | r as a per-build python literal is a leaf (see 2). Mono division missing from `Ext`/growth rules (design_A.md:55) |
| MLA | latent `c` fixed rank, `kv_b_proj` expands to `h(dn+dv)`, `split` (Aff slices), `k = cat([k_nope, k_pe.expand])` | works while dn and drope have the same growth; if `dn` scales and `drope` is fixed, Cat of different growths is refused (S algebra); that matches today's refusal, so no regression, no gain |
| `W[ids]` expert table, `bmm`, `index_add_` | `Gat` from a `Pr` slot, then `Opaque` | see 3a; the claimed derivation of B·a/N exposure from `Sel` cardinality is a stage-1 fact, not an axis fact (the design says so, §3.5, correctly) |
| grouped conv (`groups=g`) | not discussed | weight slot `(C_out, C_in/g, k)`: the group factor appears in *both* C_out and C_in via split; the diag-factor rule applies, but `C_in/g` is a division by a literal g per build, a leaf literal again |

## 5. Channels-first physical layouts and lazy permutes — DENTS
- Design §1.1: "Tensor τ = physical slots in executed order (replaces Value.physical_axes / storage_axes / Axis.merged)". The word calculus is over *logical* torch order (row-major reshape semantics). `Value.physical_axes` / `storage_axes` record the *engine's* stored order, which exists because the executor stores (batch,pos,feat) while torch is NCHW; it decides which transposes to emit (census_builder.md:265-273: layout layer ≈300-400 lines "has no index-map content"). The design defines the type in logical order and then says it replaces the storage record; both cannot be true. A conv output `(B,C,H,W)`, `.flatten(2).transpose(1,2)`, then a Linear needs the type `[[B],[H,W],[C]]` (logical) and a transpose emission to the executor's order; the calculus gives the first, not the second.
- Consequence for deletion: `regroup_rows` (9107-9135 read) executes `g.reshape(... physical_shape ...)` and sets `storage_axes`; `regroup_features` is the same. These are layout emission. Counting them as "removed by the calculus" (§6 table, row 5, ≈250 lines) contradicts the census's own conclusion that a typing calculus "over the current positional Value would not" delete the layout part. Only the extent/role inference lines inside them go.
- Lazy permute: `x.permute(0,2,3,1)` is `Perm`, typed trivially. HOLDS. `.view` on a permuted tensor errors in torch before the calculus sees it; `.reshape` copies: logical semantics. HOLDS.

## 6. Table and witness

### 6a. Iota witness — HOLDS as a check, DENTS in strength
- It runs real torch on an int64 index tensor at the user's builds. CLAUDE.md's "proofs replace tests" is about the repo's test suite, not about runtime validation of a trace; graph-equals-model and `check_extents` are the same class. Nothing is generated as a test. HOLDS.
- Its guarantee is exactly the builds' shapes. The design's CONJECTURE that "two builds with distinct extents pin an affine map" (§4 end) is false for floor-affine maps: PROVED by example: stride-2 pool/conv at builds T = 16, 32, 64 (powers of two, all even): `⌊(T−1)/2⌋+1` and `T/2` coincide (8,16,32). They differ at odd T. A table row `T/2` passes the witness and is wrong for odd T. Likewise `⌊(T+1)/2⌋` vs `⌊T/2⌋`. Fix (named): the witness is node-local so it can run at residue-covering synthetic shapes (one run per residue class mod L for the op alone), not only at builds; where the node's attributes read per-build literals, it cannot, and the residue premise is stated.
- Availability: ops with an int64 CPU kernel gap (CONJECTURE: some pooling and interpolation kernels lack Long) force float64 iota (exact to 2^53); trivial but the design says int64.
- Fully exported (`use_export`) path loses the callable (design §8.2) so the table row is trusted. That path is then "stated" only; fine, but it means the guarantee differs by frontend path.

### 6b. Is the table frontend.py again? — DENTS
The ~45-60 rows are keyed on `op_key(n)` (design §2b), that is the same dispatch frontend.py already does. What the rows must contain: argument extraction (positional vs kwarg: `node_argument`, negative dims, `-1`, `torch.Size` nodes, tuple-or-varargs, `F.pad`'s reversed pair order, `split` sections vs sizes, `chunk` ceil rules, `getitem` with Ellipsis/None/int/slice/tensor mixes). Census: permute 24 lines of which 6 replaceable; `index` 138 lines, `concat` 100+. The index-map content is small, the argument handling is most of the handler. 150 lines (design) is CONJECTURE and low; 400-600 is my CONJECTURE. The table is not wrong, but it is the part with no generality gain: each new op is still a row (CLAUDE.md allows "one small rule"), and the soundness-critical content of a row is exactly what the witness tests.

## 7. Deletion estimate — BREAKS
Design span table (design_A.md:278-292) summed from its own rows: 45 + 24 + 14 + 66 + 250 + 130 + 160 + 110 + 90 + 38 + 130 + 125 + 30 = **1,212**, not "≈1.5k" (§6 end).
Of those, frontend rows (927) are described as "kept ≈40-60% of each span" so removed 370-556; but the reshape row then says "keeps ≈40" of 250 (84% removed), inconsistent with its own rule and with the census (layout emission, §5 above).
Soundness 130 → "kept for Opaque sites only ≈30": 100 removed. `index_maps.extents` 125: `Primitive.index_map` stays and `Ix.toRel` is new code, so at most 60-125. `graph.count_value` 30.
| item | lines |
|---|---|
| frontend removed (40-60% of 927) | 370-556 |
| soundness | ~100 |
| index_maps | 60-125 |
| graph | ~30 |
| gross deleted | **560-810** |
| added Python (design's own: table 150 + axes.py 300 + hook 30) | 480 (my CONJECTURE for the table: 400-600 → 750-1,000 added) |
| **net Python** | **≈ +0 to -330 (design number: -800..-1000)** |
Cross-check with census_builder.md:261-266: axis-derivable in P+C handlers ≈705 + lineage plumbing 150 ≈ 855 (15% of the builder), of which the census itself rates every per-row figure CONJECTURE and asks "65-70% outside any axis calculus". The design's 800-1000 *net* equals the census's 855 *gross*, ignoring additions. Lean added: ≈1.6k executable + ≈3k proof (design's numbers), for a net Python decrease of a few hundred lines. The honest benefit is the one the design states first (§0.3): reshape role and extent canonicalisation become theorems.
Also check: `self.dim(` count 46 verified (grep); `canonical_extent` + `_combined_terms` + `padded_extent` is 42 lines of Python that the design replaces with ≈450 executable and ≈1.2k proof Lean; and the shipped normaliser has no floor reasoning at all, so T0's residue lemma is new capability, not a port.

## 8. Lean statements

| stmt | verdict |
|---|---|
| T0 `eqv_sound` / `eqv_sound_from` | right theorem. Quantifies over all `ρ : Env` over N (or Z); say which. `EqualFrom ρ₀` in the quantifier is "∀ ρ ≥ ρ₀": the order on `Env` must be componentwise, state it |
| T1 `type_extent`: `validOutputs.card = ∏ ext` | DENTS: the `Aff` extent formulas are "given" and then proved equal to the count of guarded-valid coordinates. For *conv with dilation and ceil mode* and negative strides this is a real theorem; for `Cat` / `Perm` it is trivial. Risk of vacuity: `validOutputs` must be defined from `Ix.eval` (the guards), not from the extent formula, else the theorem is a tautology. Also the card is over a possibly infinite-valued Env; define at ℕ-valued ρ only |
| T2 `eval_comp` (Kleisli `>=>`) | right; stated for `Option`-valued maps, fine. `rel_sound` is one-sided (`∈`): matches `Reads.Rel` soundness direction; say that completeness is not claimed, else readers assume exact relations |
| T3 `unpack_sound` | `∏ f.ext.eval = σ.ext.eval` is only the *size* statement and `pack ∘ unpack = id`. It does not state that sorts are preserved or that the *diag* property of σ's atoms transfers to the factors; those are the facts roles consume. Missing theorem |
| T3 `unpack_growth`: `growth σ = Σ growth f` | true but does not determine the distribution of growth over factors (§2); the statement certifies the sum, which is what a fitted split also satisfies. Not false, but the design sells it as eliminating observation |
| T4 `diag_sound` / `sort_batch` | `sort_batch` says "examples are independent". With `Gat` and runtime ids (3a) it is false unless the ids are per-example; hypothesis must be `diag G a` computed with a rule for runtime ids. As stated (design_A.md:208-209) the theorem is either false for MoE or vacuous (diag never true when routing is present) |
| T5 `growth_theta` ("positive fragment", power-law family) | restricted to no-subtraction; the engine's conv formulas subtract; no statement for the fragment actually used. Fine as a CONJECTURE, but then Θ-correct claims (`g(a+b)` max rule, "inexact flag") carry no proof |
No theorem ties `Ix.type` to the *Python* `Axis` data that the shadow gate compares; the gate (§6) is a differential check by (a)-(d), which is acceptable per CLAUDE.md (boundary stays differential), but then the "proofs replace tests" win only applies inside the calculus.

## 9. Silent fallbacks found
1. `Opaque` outputs "sort and extent probed (today's behaviour)" and "flagged unchecked": every op outside the ~50 rows (MoE combine, bilinear interpolate, argsort, unique) keeps the full shipped probe path alongside the new one. That is two typing systems in one frontend; the flag must reach `Derivation.stated` per tensor, not per graph.
2. Leaf laws: `traced_power_law` stays fitted; split factors with literal extents (§2) become leaves; both are reported only if the design lists them. The verdict (§0.1) says interior derived; it should report the count of fitted leaves in the derivation.
3. `EqualFrom ρ₀` thresholds: if the consumer treats `EqualFrom` as `Equal`, small-size behaviour is silently assumed. Needs a stated premise at each use (design §1.2 row 6 says so for divisibility only).
4. Exported path: table row trusted when the callable is unavailable (design §8.2), same as 6a, disclosed but only as "one more line in stated".

## Surviving core (5 lines)
1. Atoms-with-provenance plus mixed-radix words for reshape: replaces the "largest axis" role and `Axis.merged` with a derivation that cannot be fooled by coinciding sizes (§2).
2. One affine-with-floor instruction family (`Aff` + `Cat` + `Perm` + `Pack/Unpack` + `Bc/Drop`) with proved extent = count of valid coordinates (T1) and composition (T2).
3. `Ext.eqv` with the residue normal form, sound by the argument in 1a, returning `Unproved` not `Equal` outside its cap; it is new capability beyond `canonical_extent`.
4. Parameter role = per-use (fan_in summed, selected, fan_out) growth pair; no names (after the edits in 3c).
5. Runtime iota witness at residue-covering node-local shapes as the torch boundary, reported as a check, not a proof.

## Corrected deletion estimate
Gross Python deletion ≈ 560-810 lines; Python added ≈ 480-1,000 (table, `axes.py`, hook); **net ≈ 0 to -330 Python lines**, plus Lean ≈ +1.6k executable and ≈ +3k proof. The layout emission (≈300-400 lines, `regroup_*`, `materialize_layout`, `physical_shape`) is NOT deleted. Role inference for K, routed-MoE B-independence, and split-factor growth remain shipped or stated. Design's "800-1000 net" overstates by about a factor 3-8.
