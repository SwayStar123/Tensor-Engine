# Adversary of Design B (extents as units)

Read-only, master c2b094b52a, nothing run. QUOTED = read this session (path:line); PROVED = argument given; CONJECTURE = not established. Grades: BREAKS, DENTS (fixable with a named change), HOLDS.

## Scoreboard

| # | claim attacked | grade | one-line reason |
|---|---|---|---|
| 1a | Gauss over Q decides the equation system; "saturated" is well-defined | HOLDS (decision), DENTS (terms) | Q-row-space saturation is canonical; but "integer-exponent terms" and "rational exponents from relations" cannot both hold (A1) |
| 1b | atoms identified by unification beat identity by size tuple | BREAKS for split / round-trip | a reshape split imposes no equation that recovers the merged factors; unification leaves them free, so it needs the same size-tuple evidence it claims to replace (A2) |
| 1c | tied generators (heads = width/64) | HOLDS | the tie rides through `C = H·dh` with dh a measured constant; both readings are anyway observed (A3) |
| 2a | non-monomial extent = exact expression + leading unit | DENTS | difference of scaling atoms has no leading unit (cancellation); fix: sums of nonnegative atoms plus integer constants only (A4) |
| 2b | cat of unequal units = segmented dim, leading unit `max` | BREAKS as written | `max` of incomparable `Mono` is not a `Mono`; fix: `Envelope`, which the engine has, or refuse (A5) |
| 2c | Llama MLP rounding as generator with slack | DENTS | slack cannot be derived; today's code uses a hard-coded +-1 (A6) |
| 3 | readings drop from one per axis to one per free generator | DENTS | true as a count of interpretations, false as a count of measurements or builds; the saving is small in builder-opaque models (A7) |
| 3b | residual reading is not a fit | DENTS | the model's sizes are the declaration (fair), but `limit_denominator(16)` snapping and `rounds_power_law` tolerance stay, honestly admitted (A8) |
| 4a | GQA H = Hk·g derived, three readings of two degrees, cross-checked | DENTS | the cross-check is vacuous (exact op semantics); `sdpa(enable_gqa=True)` emits no equation (A9) |
| 4b | MoE N·k/E "expected extent" is a unit | DENTS | a mean, not a shape; unit arithmetic is sound only under a stated concentration premise; dropless routing is ragged (A10) |
| 5 | rational exponents from relations (H ∝ N^1/2) | DENTS (mostly spurious) | needs a graph op that equates H with W; builders equate them by construction (A11) |
| 6 | deletion 0.5-0.7k, "5-7%" | BREAKS (not honest as net) | contradicts its own conservative path; net line count rises by about +0.6 to +1.1k (A12) |
| 7 | Lean signatures | see A13 table: 1 false, 3 vacuous or ill-typed, 1 missing direction, 5 hold |
| 8 | silent fallbacks | DENTS | five found (A14) |
| extra | role table: embedding fan_in = vocabulary | DENTS | conflates extent with count (A15) |

## A1. Lattice versus rational exponents (claim 1a)

PROVED: the equations over positive reals are linear in log-space, so the solution set is a rational subspace and the row space has a canonical saturation. "Saturated" is well-defined and Gauss over Q decides satisfiability over R+. HOLDS.

Where it breaks: the design says an extent term has `t ∈ Z^V` (design_B.md:38 "exact, integer exponents") and also that the solved form gives `φ(H) = ½ φ(N)` (design_B.md:70-77). Both cannot hold for one generator choice.
- N = H·W, H = W. If the generators are {N}, then H = N^(1/2) has a non-integer exponent, so `Term` (Int exponents, design_B.md:170) cannot express it. If the generators are {H}, then N = H² is an integer term, but then φ(H) is measured and φ(N) = 2φ(H): the "derived ½" is the opposite direction of the claim.
- a² = b³: the integer-lattice generator is c with a = c³, b = c²; Gauss over Q with generator a gives b = a^(2/3), not a Term. Over Z the right tool is Hermite or Smith normal form, not Gaussian elimination.
- Integer existence is not decided by Gauss: x² = 2 is satisfiable over R+, not in N. The design acknowledges this as a "divisibility premise" (design_B.md:198), but `solve_complete` is stated one-way only (A13).

Fix (named change): keep two objects. Extent terms have Z-exponents over a lattice basis (HNF), used only for exactness checks. Growth `φ` lives in Q^A and is computed by Q-linear substitution from the *measured* generators. State the generator choice rule as "measured axes are generators", not "eliminate the product side" (which is arbitrary and irrelevant to the result, since every atom is observed in the builds anyway).

## A2. Reshape split: unification does not recover the merge (claim 1b, design_B.md:63, 87, 257)

Counterexample: `x:(B,T,C) -> flatten(0,1):(B·T,C) -> Linear -> view(B,T,C')` (the standard pattern around any per-token op, plus every Swin window reshape).
- merge: n = B·T. split: n = b'·t'. Four atoms, two equations, rank 2 only if b' and B are separately identified; the most general solution of `B·T = b'·t'` has three free generators. Nothing equates b' with B. A graph output is not equated with anything, so b', t' stay free.
- PROVED: no equality collected from the ops forces b' = B (b' = 2B, t' = T/2 satisfies every equation at the base build when T is even). Unification is a *less* informative decision procedure than "same size tuple at all builds", which is what `_Builder.dim` does today (QUOTED frontend.py:4716-4717).
- Consequence: round-trips create more generators, not fewer (opposite to claim 3). The design's patch ("unit support pins which factor") uses measured φ, i.e. the size-tuple evidence, and the both-fixed case uses the "largest-axis" rule (design_B.md:87).
- Also: the "group = maximal run with equal products" (design_B.md:51) is read at one build; coincident products (4,4 -> 2,2,4) make the run grouping build-dependent; the equation must hold at every build or be refused.

Fix: a split unifies with the factors of the merge that produced its input (provenance, exact Nat product check at every build), and otherwise creates fresh atoms with the stated sort rule. That is a lineage rule, not a unification result. The calculus supplies nothing here.

## A3. Tied generators (claim 1c)

heads = width/64: equations `C = H·dh`, `dh` a constant atom (tuple (64,64,64), φ = 0). Gauss gives φ(H) = φ(C). Consistent with the measured reading; no double counting, because all atoms are read from the builds regardless. If the builder ties axes outside the graph (kv = H/4 with sdpa enable_gqa, ffn = 8d/3), the calculus sees independent atoms and the tie stays measured. Treating dependent axes as independent is sound (more readings, never fewer constraints), and treating independent atoms as dependent cannot occur, since only graph-emitted equations are used. HOLDS. The residual risk is that the equations hold at executed builds only (A14).

## A4. Non-monomial extents (claim 2a)

Rule claimed: E is a unit when it is a product of atoms and constants; `M + c` is unit M; `M1 + M2` is segmented (design_B.md:112).
- Counterexample: `E = L − k + 1` with k a scaling kernel (global conv, k = L; or `unfold` with window ∝ L). φ(L) = φ(k) = seq, E = 1. The leading unit under "difference" is undefined (cancellation); `max` of units gives a wrong Θ(L).
- Even `M + c` is a Θ-statement only for scales where M ≫ c (design says "regime", CONJECTURE crossover; `Graph.least_built`). Below base it is silently false.
- For fan_in used in coefficients: the engine needs the exact integer fan_in at the base and a Θ exponent. The Θ exponent for sums of nonnegative atoms is sound. For differences it is not.

Fix: admit only sums of nonnegative atoms and integer offsets with a stated offset-dominated regime; any difference of scaling atoms refuses ("cancellation"). Today's clamp refusal (frontend.py:4666) is the model.

## A5. Segmented dims (claim 2b)

`lead_add` and "leading unit max_i" assume a total order on `Mono`. `Mono` order is partial: q rows = H·dh scale with (width), kv rows with (width, minus heads or groups) when a second axis scales. `max` of incomparable monos is an `Envelope` (QUOTED census: `exponents.py:494-600` Envelope, max-of-min on rays), not a `Dim.size: Mono` (graph.py:35-38). Placing that in `Dim.size` is a type error; the interface claim "interface to Dim stays" (design_B.md:115) fails.
Fix: segmented dims carry an `Envelope`, or are refused when incomparable (today's refusal, frontend.py:4767, is exactly this case, so claim "replaces the refusal" is unproven for incomparable blocks).

## A6. Rounding slack (claim 2c)

QUOTED frontend.py:4715-4740 (`_Builder.dim`): `bounds = [(sizes[0] - 1, sizes[0] + 1)]` and each build at +-1 divided by the ratio. The slack is a hard-coded +-1. Llama multiple-of-256 rounding has slack up to 128. Design states "slack ≤ 255" without saying where it comes from. A slack read from three builds is an estimate (a fit); a slack declared by the user is theory-clean. At *built* targets the engine reads the true integer from the user's module, so slack matters only for unbuilt targets.
Fix: slack is a declared premise (the builder's rounding multiple), listed in `Derivation.stated`, never inferred from residuals.

## A7. The reading count (claim 3)

- The builds execute anyway; every atom's shape is observed at every build. Derivation turns observed readings into checks; it removes *trust*, not *measurements* or builds.
- Counting Llama: atoms with distinct size tuples ≈ {d, H, dh, Hk, g, ffn, V, T, B, 3d?}; equations from reshape/expand (C = H·dh, H = Hk·g) leave generators {d or H, Hk, ffn, V, T, B}: about 10 to 7 (CONJECTURE, not counted on the code). ffn and V (the two opaque ties) stay independent. So the saving is the merged and split axes only, and A2 shows splits add atoms back.
- Conclusion: the true claim is "derived axes are checked, not trusted". The reduction "one per free generator" is true for reshape-merged axes, false for builder-opaque independent axes (ffn, vocab, experts, kv heads with sdpa GQA).

## A8. Is the residual reading a fit? (claim 3b)

Fair judgement: the exponent of a builder-declared size read from its builds is the user's declaration being read, not a training-run fit, so theory-only is not violated. What is a fitted constant: `EXPONENT_DENOMINATOR = 16` snapping (QUOTED frontend.py:350, `_exponent_reading` 3181-3184) and the `rounds_power_law` tolerance. The design keeps them in one place (honest). Open item: with rounding at small sizes the snapping may be non-unique; design says "refuse if cannot be told apart" (design_B.md:256), good. Only B2 (UnitInt) would remove the snapping, and B2 fails on `int` dunders: torch converts args via `__index__`, `range`, `math.ceil`, `max(U,128)` (comparison caught), so B2 stays a hint. HOLDS as an honest admission, DENTS as a "removes `rounded_power`" claim: `rounded_power` (frontend.py:4682) handles scalars that are powers of rounded integers (a non-integer quantity); it is not an extent-reading artefact, so generators do not replace it.

## A9. GQA (claim 4a)

- `expand(B,Hk,g,T,d).reshape(B,H,T,d)` or `repeat_interleave`: equation H = Hk·g is emitted. The check "three readings, two degrees of freedom" is vacuous: it is exact op semantics, so any observed sizes satisfy it; it cannot catch a user error. (A declared-axes mismatch is the only real check: user declares heads and groups both scale while the model fixes Hk; but that is a declaration check, independent of units.)
- `F.scaled_dot_product_attention(q:(B,H,..), k:(B,Hk,..), enable_gqa=True)`: no repeat op and no equation; H ≠ Hk atoms are independent. The calculus needs a per-primitive rule "H = Hk·g", i.e. the label signature in stage 1. Units do not derive `kv_heads = heads/group_size`; the primitive rule asserts it. The design admits per-op translation stays (design_B.md:21), so this claim is only "stated differently".

## A10. MoE expected extent (claim 4b)

- An expected extent is not a shape: no tensor has extent N·k/E. With capacity factor c the executed shape is `ceil(c·N·k/E)` (a real integer, a unit with rounding: HOLDS). Dropless/grouped-GEMM routing has ragged per-expert extents: data-dependent, not a unit; only the mean is.
- Using the mean as a unit is sound for Θ-exponents only under a concentration premise (load balance with fluctuation o(mean)); the engine's data exposure `B·a/N` (CLAUDE.md step 7) is exactly the mean. So it must live as `Label.count` / `expected` kind, with that premise in `Derivation.stated`, not in the extent group. The design says so (design_B.md:97, 145). With k growing: k is a generator (φ read from builds) and N·k/E stays a monomial; fine. Variance-dependent laws (a √count) need the second moment, which a unit does not give. Grade DENTS: keep the separation, add the concentration premise.

## A11. Rational exponents from relations (claim 5)

- Realistic cases: heads or head_dim ∝ width^(1/2) (a builder choice, directly measured, no relation needed); 2D grid N = H·W where the scaling axis is the image side s: φ(N) = 2 along s, integer, measured.
- Derived-½ needs the *graph* to equate H and W. Builders produce H = W by passing one `img_size`; the graph (reshape/permute/conv) never equates them. Equating ops (x + x.transpose(-2,-1), square attention over a grid) are rare. So the derivation applies to almost none of the models where the rational exponent is real; there, the measured generator already carries it. MOSTLY SPURIOUS as a feature; it stays a correct byproduct.
- The same concern as A1: both directions cannot be claimed.

## A12. Deletion estimate (claim 6)

QUOTED design_B.md:21 "0.5-0.7k (5-7%) plus ~0.15k"; §6 "0.45k"; §5 "the per-axis reading code cannot be deleted while a core-less path exists".
- Contradiction: the listed deletions (`rounded_extents`, `rounded_power`, `observed_extent`, `_check_third_build`, `split_blocks`, `_storage_blocks`, `_built_sizes`, design_B.md:153-158) *are* the per-axis reading. CLAUDE.md requires a sound conservative path without the core, and design_B.md:221-226 defines it as "exactly today's per-axis reading". Then they cannot be deleted. Either the fallback refuses (a product change: the core-less engine loses frontend traces, which CLAUDE.md's "conservative path" does not grant) or the code stays. Delete estimate under the CLAUDE.md rule: about 0 to 0.15k (some matching code `_storage_blocks`/`_singleton_placements` may fold into a joint solve, which needs a Diophantine search; see below).
- Additions: Lean 1.1-1.4k (design's own number) + Python 0.15-0.2k + differential gate + plants (every check needs a plant, CLAUDE.md protocol; not counted) = about +1.3-1.6k. Net +0.6 to +1.6k (CONJECTURE).
- "Joint integer assignment ... determined, not enumerated" (design_B.md:157, 160) is a Diophantine problem (stored sizes are monomials of integer generators within intervals) with possibly many solutions: ffn slack 255 and d slack give a box of candidates; it is not determined without a stated rounding rule. The "PROVED by example" at design_B.md:160 is an example, not a proof.
Verdict: dishonest as a deletion estimate, honest only in its text "not a large line deletion". Reframe as an addition buying a verified check.

## A13. Lean signatures (claim 7)

| theorem | verdict | reason |
|---|---|---|
| `solve_sound` | ill-typed | `eval'` undefined; with Q-exponent substitution (A1) `Term` with `Int` exponents cannot carry σ; fix: σ in a lattice basis or `Rat` exponents with eval into Real/`Rat.rpow`-free check by raising to the lcm |
| `solve_complete` | weak | states sat -> sol, the easy direction; the useful soundness of `unsat` ("unsat -> no positive valuation") is not stated; the converse (sol -> integer valuation exists) is false (x² = 2) |
| `solve_principal` | true only for a lattice basis | with Z-exponent terms and Q-pivoting it is false (A1) |
| `extent_exact` | vacuous / circular | `executedExtent` has no Lean semantics (torch). The statement collapses to "each emitted equation holds at the build", which is the per-build Nat check; the real risk is in the Python that *emits* equations (group detection, broadcast cases, A2), left untrusted. That violates CLAUDE.md "decision procedures in Lean". Fix: move equation emission (run-product grouping, 1-broadcast case split) into the core, with theorem "emitted equation holds at every build's shapes" |
| `growth_hom` | holds | trivial in Q^A |
| `growth_solved` | holds if φ is Q-valued | needs Q (A1) |
| `sort_join_assoc` | holds if refuse absorbing | checked on the table listed (design_B.md:100): batch·position = batch, position·feature = feature, batch·feature = refuse; p·p, b·b, f·p undefined in the table: complete it first |
| `sort_join_sound` | vacuous | no semantics of "sound" against |
| `split_admissible` | holds, trivial | `a*b = n` |
| `lead_add` | **false** | "φ(a) ≤ φ(b) -> a+b between b and 2b". Order on `Mono` is asymptotic; at a build a may exceed b (A > B at base). True form: a+b ≤ (1 + a0/b0) b for scales ≥ base when φ(a) ≤ φ(b), constants shown, and only for total-order φ (A5) |
| `monomial_interval` | holds | positive reals, sign-aware endpoints |

Cheaper sound alternative (fits CLAUDE.md "certified derivations"): Python (untrusted) finds σ; the core only *checks* that substituting σ makes every equation `0 = 0` and every Nat constant equality holds (about 100-150 lines, with a one-pass proof). Minimality and principality are not soundness properties and are not needed for coefficients. This cuts the proof budget from 700-1000 to a small fraction, and Gaussian elimination is not verified, only its output.

## A14. Silent fallbacks

| where | what happens silently | fix |
|---|---|---|
| equations hold at executed builds only (design_B.md:198) | equation extrapolated to unbuilt scales; a builder branch (`if width > 1024`) changes the graph | refuse on structure change across builds, state "equations hold along the traced ray" |
| leading unit of E at scales below base | Θ unit used where the offset dominates | gate on `least_built`; state regime |
| `+-1` slack in `dim` | too narrow for multiples of 256 | declared rounding multiple (A6) |
| expected extent as shape | per-expert load treated as the mean | concentration premise stated |
| core-less path | per-axis reading, "UNAVAILABLE" stated | OK (stated) but see A12 on whether it is deletable |
| both-fixed split factors | "largest-axis" rule | stated; same as today |
| slice relations (`pos_emb[:T]`, causal mask buffer, rope cache of max_len) | give inequalities, no equation; maxT stays a separate atom | state; fine |

## A15. Role table: embedding fan_in (extra)

design_B.md:128 says embedding fan_in is the id vocabulary. The contraction count is the number of nonzero (one-hot) terms = 1, not V; init, lr rules need the *count*, the extent V is only the table height. The design distinguishes `Label.count` elsewhere (design_B.md:146), but the table conflates them. Fix: fan_in extent (unit) and fan_in count (summed terms) are separate columns; embeddings get count 1 from `one_hot`.

## Surviving core (5 lines) and corrected value

1. A certified typing of extent equalities: Python finds a substitution of derived atoms over measured generators; the core checks it (equations hold per build by exact Nat arithmetic); no solver proof.
2. Growth derived by Q-linear substitution from measured generators (cross-check, not new measurement); rational exponents are a byproduct, not a feature.
3. Roles from Ein incidence with extent and count kept separate: this is stage 1's gain; B contributes the check.
4. Joint rounding at unbuilt targets under a declared rounding multiple; refusals naming the violated equation; non-monomial extents only as sums of nonnegative atoms plus constants.
5. Out: split recovery by unification, `max` segmented dims in `Mono`, expected extents as units, a net line deletion.

Corrected value: a trust-reduction and refusal-quality feature costing about +0.2k Python and +0.15-0.3k Lean; not a frontend simplification (the deletion is about zero under CLAUDE.md's conservative path), and it solves the splitting and round-trip problem not at all.
