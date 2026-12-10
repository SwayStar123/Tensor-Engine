# Design B: a labelled-support (sign-Fourier) calculus for the coherence-family hooks (2026-12-10, read-only)
Nothing was run. "(inf)" = inference. Master b544cda399. Read: BRIEF, audit_coherence, RESULT §2, `provenance.py`
(parity algebra, `product_coherence`, `correlated_operands`, `coherent_reads`), `lineage.py`, `Core/Support.lean`,
`Core/Linear.lean:140-190`, the hooks named in the task. I did not read any `design_*.md`.
## 0. Thesis, and why not an exponent-valued Gram table
**Object: a value's Walsh expansion over the init laws' symmetry group, with index-labelled generators.** Every init
source (Gen) has a symmetry group (sign flips of its entries for an iid symmetric law; row/column flips of a Haar
orthogonal init, `init_law.py:27-34`; none for a pretrained or non-symmetric one, which is a Const). A value is
Σ_χ c_χ·χ: characters χ (words in labelled generator entries, e.g. `W[o,i]·W[o,i']`) with flip-invariant coefficients
c_χ. Exact facts then follow from one principle (what `Core/Support.lean:1-12` already certifies at finite size):
E[a·b] = Σ_χ E[c_χ(a)c_χ(b)], so **supports disjoint ⇒ uncorrelated**, and **read-sets (the generator entries any
character names) disjoint ⇒ independent**. Parity bits, lineage, `apart`/`own`-keys, draw independence and the Gram
sign pattern are *projections* of this one object. The shipped engine already has the coarse shadow: `provenance.py:73-170`
is one parity bit pair per whole source, and the renamed keys (`OWN ~`, `APART`, derived/view keys,
`provenance.py:829-835`, `Layout.derived/views`) are workarounds for the missing entry-level characters.
**Why not RESULT §2's tropical Gram table as the primary object (challenge):**
1. *Not closed.* γ(x,y) is a pairwise object; a product z = x∘y needs γ(z,z') = fourth-order joint structure, and a sum
   Σ_i x_i y_i is coherent or CLT by E[x_i y_i x_j y_j] (audit §1: "a fourth-moment question, beyond a pairwise Gram table").
   Mehler closes only for jointly Gaussian pairs of coordinatewise images; SwiGLU-style products and anything after a
   norm are outside it (RESULT §2 concedes "a norm carries no law"). Characters form a ring (group algebra of GF(2)^P): closed
   under +, ×, Ein, any polynomial, and under a map by span (`Support.exec .map`). The Gram entry is the quotient
   Gram(x,y) = Σ_χ E[c_χ(x)c_χ(y)]: a query, not the state.
2. *Absent entry = independent (−∞) is the unsafe encoding.* The CLT default in `coherent_reads` is exactly "no record =
   independent" (`findings_log.md:47-53`). In a support domain absent knowledge is the top (every character possible), so
   an unwritten rule yields "coherent", the safe reading, by construction.
3. *Needs Gaussianity everywhere.* Walsh needs only sign symmetry (uniform init, any symmetric law, Haar via its flips). Hermite
   structure enters only as a second tier (§1.4) and only under `InitLaw.GAUSSIAN`, stated.
Considered and rejected as the *state*: a symbolic covariance/kernel graph (TP netsor; `tp/`) is exact for Gaussian values
but is the limit calculator, not a decision procedure under non-Gaussian coordinatewise maps; a pure dependency graph with witnesses
(read-sets only) decides independence but not zero mean/uncorrelatedness under shared sources (odd products), which is
most of `init_parity` (b 109 + c 135 lines); Wiener chaos (Hermite degree) is the refinement of the character by degree
(character = degree mod 2), kept as tier 1 where exponents need it.
## 1. Abstract domain
### 1.1 ISA (revised from BRIEF)
All values carry einsum-style index labels (free index variables with extents as `Mono` scales, `Dim`).
- `Gen(src, G, cells)`: init source; symmetry group G; independence cells (iid entries: one cell per entry; Haar: the whole
  matrix; a lookup row; a data input declared symmetric (`INDEPENDENT_DATA`, stated) is a Gen over its positions).
- `Const(labels)`: flip-invariant: data not declared symmetric, pretrained weights, buffers, positions, ids; with optional
  declared Fixed-finite alphabet (one-hot).
- `Draw(labels)`: fresh independent flip-invariant factor (dropout mask): a new read-set atom, Supp {0}.
- `Ein(spec; v1..vk)`: one multilinear contraction with summed labels, subsuming MM, MMᵀ, Sum, Mo(normalised mean = Ein with a scale),
  contract, mix, attend's weighted sum, feature/position_reduce, grouped (a group label), shortconv taps (a window Const).
- `Idx(σ)`: reindex by an affine/permutation/window map (reshape, rope perm, expand = non-injective σ, unfold, gather by fixed ids);
  `Gather(σ_data; v)`: index computed from data/scores (route, lookup); σ carries its own read-set and an `injective` flag.
- `Co(φ; v1..vk)`: coordinatewise symbolic scalar φ over a closed grammar (consts, +, ×, /, neg, abs, max, pow, exp, log, tanh,
  erf, sigmoid, sign, recip, sqrt) with all-same labels: act, gain/lerp/mul, softmax's exp and ratio (`Co(div)` of a value by its
  broadcast `Ein` sum), norm's rsqrt, scale, offset, bias, residual adds.
- `Map(args)`: opaque (Support.lean `.map`): output ⊆ span of the arguments' supports. The default for any op without a program,
  and for Sel (top-k) unless it declares injective-gather + read-set (route, §4.4).
- `Rec(init; body)`: recurrence over a label (delta_rule, scan, streams): Kleene iteration, then widen to `Map`.
Support.lean's `Instr` is the unlabelled sub-ISA (`gen, const, num, lin, mul, bil, odd, even, map, wrap`, `Core/Support.lean:12-23`).
`Primitive.limit`'s tape ops (`tp/tape.py`) and `netsor` (7 kinds) are the same decomposition written twice; this is the third
reader of one program, not a third source (the program emitter is the single Python source per op; its torch semantics is the op's
`run`, differential-tested, §6).
### 1.2 Elements and order
`Val = (Supp, Read, Lab)`; `Supp` = a finite union of *words* with, per word, three statuses and exponents:
- word w: multiset of labelled generator entries (a character) with its coefficient atoms (flip-invariant, an opaque scale
  `κ` per word: upper `κ⁺` and, if certified, lower `κ⁻` as `Scale`s from `Core/Scale.lean`) and a multiplicity `m` (how many
  distinct words of this shape one coordinate carries; L2 norm = κ + m/2: Parseval over distinct characters).
- status ∈ {ABSENT (certified zero), POSSIBLE, PRESENT (certified nonzero with `κ⁻`)}: Kleene-style interval [Supp⁻, Supp⁺].
- `Read` = generator entries named by any word, plus the read-sets of coefficient atoms (so an even statistic such as a norm
  keeps its dependence: independence needs Read disjoint; uncorrelatedness needs Supp disjoint).
- `Lab` = free index variables the value depends on (words *and* atoms).
Order (information, small = precise): v ⊑ v' iff every PRESENT word of v is PRESENT in v' at ≥ κ⁻ and every possible word of
v⁺ is covered by a word of v'⁺ (label-generalising: an entry with a specific label is covered by the same entry family
at any label) at ≤ κ⁺. Top = `Map` of everything. Join = union, merging words with the same shape (max κ⁺, min κ⁻).
Representation: unions of cosets of GF(2)-subspaces over *entry classes* (a span stays one basis; `odd s` = an affine slice)
rather than Support.lean's explicit sets (cap 4096 explodes over depth, O(depth) sources per tensor, `provenance.py` docstring
at `Parity`); beyond a cap, widen to the affine hull (sound over-approximation).
### 1.3 Safe direction per consumer, and the two-sided need
| consumer | needs | domain side |
|---|---|---|
| coherent_reads, `Contraction`, `law` (Gaussian), zero-moment claims (`odd_product`), `init_parity`, `lineage`, `dependence`, `copy_axes`, `exchangeable_inputs` | an over-approximation of overlap/support (claim zero only when ABSENT; claim independent only when Read disjoint) | Supp⁺, Read |
| `noncancelling`, `coherence_sign`, `capture_law` MEAN, "attained" (Θ) claims, maximality | an under-approximation: a witness | Supp⁻ (PRESENT + κ⁻) |
| `capture_law` DIFFUSE | over-approximation of the 0-word's exponent (κ⁺ < the energy exponent) | κ⁺ of word 0 |
So the two-sided need is handled by carrying both bounds (as `Cert` does with lo/hi): MEAN iff κ⁻(0-word) = energy exponent, DIFFUSE iff
κ⁺(0-word) < it, else UNKNOWN: a derived three-way, replacing the hand `join` table (`capture.py:20-46`) only by its lattice
meaning. `Dependence`'s consumer `correlated_operands` is one-sided (report when overlap *possible*). With no rule for an
instruction the value is ⊤, never ⊥: coherent, mixed, dependent, refused.
### 1.4 Tier 1 (graded): Hermite degree and Stein
Tier 0 is exact at every size for sign-symmetric laws. Where an *exponent* of a 0-word or a single-generator word is needed
(a Z-dot/Stein term, MEAN vs DIFFUSE, `gaussian_mean_nonzero`), words are graded by minimal chaos degree under a Gaussian
init: through `Co(φ)` of an argument of degree-1 part A (A: linear span of generator entries), the degree-1 word of φ(A) has
coefficient c₁(φ) = E φ'; the Wick contraction of a generator in `W[o,j]·φ(Σ_l W[o,l]h_l)` with the word `W[o,j]` is the
0-word with coefficient E φ'·h_j: this is how Tier 0's POSSIBLE 0∈Supp becomes PRESENT with a size, the mechanism behind the
tied WᵀWh recorded miss (cited only: `findings_log.md:167-168`). Upper bounds need only parity (k ≥ 1 for odd φ, ≥ 0 else);
PRESENT needs certified c_k ≠ 0.
## 2. Transfer functions (soundness sketches)
Notation: Supp⁺(v) a set of words; ⊕ = symmetric difference (sumset); `fib_j(t)` = exponent of #{j' : words of term t_j' meet t_j}.
- **Gen**: Supp = {one entry word}, Read = its cell. Sound: the law is flip-invariant under G (assumption `InitLaw`, `Assumptions`),
  so E[f] = E[average over G-flips of f] (`Support.check_average`).
- **Const / Draw**: Supp = {0}. Sound: invariant under every flip. A Draw adds an independent Read atom.
- **Ein over summed labels S**: words of the output at free labels F = ∪_{s∈S} (⊕ of the operands' words at s); a word independent of s
  is *added coherently* (κ += extent(s)) and an s-dependent one is distinct per s (multiplicity m += extent(s), L2 κ + m/2).
  Soundness: multilinearity and sgn(χ)sgn(χ') = sgn(χ⊕χ') (`Support.exec .bil`). **The one init-coherence decision** (replaces
  five procedures, §4.1): for each summed growing label j, terms t_j: `coherent_j` iff (some word of t_j is 0, i.e.
  Supp(a_j)∩Supp(b_j) ≠ ∅, mean ≠ 0) or (`fib_j ≥ extent(j)`: terms at j, j' share a word for a positive fraction of pairs);
  CLT iff 0 ∉ Supp and `fib_j` = 0 (bounded overlap `lineage.bounded_along`); in between (`fib` ∈ (0, extent)) is the
  `DILUTED_READS` regime, reported with its exponent. Var(Σ_j t_j) ≤ Σ_{j,j' overlapping} ‖t_j‖‖t_j'‖ by Cauchy–Schwarz on the
  Parseval pieces (new theorem, §6), mean² n² if 0 ∈ Supp. Overlap of two words at different labels is a unification of affine
  label expressions (extents symbolic `Mono`s); counting the free bound variables left gives `fib`.
- **Idx(σ)**: relabel words; non-injective σ (a copy/expand) makes words *independent of the new label* (one entry read at all copies;
  `Piece.repeats`); exact.
- **Co(φ; args)**: (1) φ polynomial (ring ops): exact folding as `Support.mul/lin` (exact cancellations: Support.lean's CX0 case); (2) otherwise
  the symmetry group Γ_φ ≤ {±1}^k of φ (φ(ε⊙x) = χ_φ(ε)φ(x) identically): a flip s such that every character of argument i has the same
  sign ε_i(s) and ε(s) ∈ Γ_φ filters the output's characters by sgn_s = χ_φ(ε(s)); otherwise the span (Support `odd/even/map`, the
  generalisation of Support's whole-list negation to a per-argument sign vector: a small extension, the soundness argument is
  Support's). Γ_φ is obtained *soundly from a symbolic φ* by a normal-form identity checker in the grammar (ring normal forms with
  tanh/erf/sigmoid/abs/sign oddness rules; unknown ⇒ not in Γ_φ, i.e. top): replaces the hand flags `odd` (`activations.py:259-275`)
  and `par_generic`. For Tier 1: φ's Hermite c_k: nonzero via certified rules (one-signed nonzero ⇒ c₀ > 0; strictly monotone
  ⇒ c₁ = E φ' > 0 by Stein; else certified quadrature, `softmax_moments`-style) replaces `gaussian_mean_nonzero`/`monotone`/`one_signed`.
- **Map(args)** / **Gather(σ; v)**: span of the arguments' supports. Gather additionally: conditioning on the index's read-set R_σ when
  R_σ ∩ Read(v) = ∅ (σ-algebra independence): analyse v at frozen opaque labels, distinct if σ is declared injective. Sound: conditioning on an
  independent σ-algebra; this generalises `Dependence.given_input` and the route premise.
- **Rec**: iterate to a fixpoint on a finite lattice (cap), then widen to `Map`: conservative: depth/streams that do not settle
  give coherent (the engine's `unsettled`, `provenance.py` `InitProvenance.unsettled`, becomes the widening).
- **Pruning (limit view)**: words with `κ⁺ + m/2` strictly below the coordinate's leading exponent are dropped from the *limit view*
  (a norm's statistic over a growing group is its 0-word to leading order: the others sit at n^-1/2); the view is flagged "leading
  order" (stated), the exact finite-N Supp is kept. This is where "an LLN limit is deterministic" lives (§4.2).
## 3. The hooks as queries
Let P = the op's program with each input a fresh `Gen` or `Const` slot and the op's param a Gen (queries run on the whole traced graph's
program for coherence; per-op queries on the op's own program with the input supports as given).
| hook | query | derived? |
|---|---|---|
| `init_parity` | per source s: odd iff every word of Supp⁺ has an odd number of s-entries, absent if all even, else mixed; sources are *projections* (entry-level flips give `own`/`apart` for free) | yes |
| `flip_parity` | same projection for the certified data flip's generators | yes |
| `odd_slots` | slot i is odd iff every word of the output has odd degree in Gen_i when slot i is a Gen (`Const` slot: not odd) | yes |
| `sign_equivariant` | flip of x's generators (and perm) maps the output to ±itself: D3 (§3.2) | yes |
| `lineage` | Read ∩ labels: which generator entries each output coordinate reads, with `Piece.own/axes/repeats/diluted/coupled` = word structure (distinct per label / label-independent / fibre / bounded-fibre / coupled group); `reshape.lineage` (23 lines) is `Idx` | yes |
| `law` | Gaussian iff Supp⁺ ⊆ degree-1 words, every growing `Ein` CLT with `fib`=0 (Lindeberg given Read-disjoint terms), coefficient atoms concentrated (pruned to the 0-word); steady iff atoms position-independent | mostly (concentration premise stated) |
| `dependence` | **not a hook**: the premises of the claim that evaluates the op's second moment. Claims declare `needs(indep(a_i², b_i²))`-style hypotheses over named instruction outputs; the engine evaluates Read-disjointness (or Supp-disjointness for "uncorrelated") and emits `Correlated` records; `along`/`uncorrelated` = two-point overlap along a label; `across`/`means` = overlap across the position label through declared data Gens; `averaged` = the label's extent | derived given structured claim hypotheses (§7.3) |
| `coherent_reads` | the Ein verdicts of the whole graph program + `AVERAGED` for Ein/Mo over counts (`coherent_averages`); `Assumptions.init_coherent` is this table | yes |
| `copy_axes`, `copy_flow`, `repeats` | labels not in `Lab(v)`: translation-invariance along the label (flow = same for outputs of Co/Ein/Idx; summed copy axis = ×extent, `own_sum`) | yes (labels) |
| `exchangeable_inputs` | program equal up to slot permutation: normal form of Ein/Co commutative args | yes |
| `invariance` | D3: group action table through the instructions (§3.2) | partly (algebra yes; gated claims remain) |
| `own_gains` | forward-mode tangent: adjoin a nilpotent generator ε to the source's own row; `Val` over R[ε]/ε²: the ε-linear words' coefficient exponent is the gain (`own_first` = a copy; `own_sum` = a summed copy axis = coherent add ×extent) | yes; None (refuse) when a statistic is not concentrated |
| `copy_backward` | the same tangent calculus on the *adjoint program* (AD of the DAG: Ein→Einᵀ, `Co(φ)`→`Co(φ')·`, Idx→Idx⁻ᵀ/scatter-sum, φ' by symbolic differentiation) with the cotangent g and the copy-axis deviation δ as marked generators: pairs (mean-part, deviation) with exponent arithmetic: sum = max, product d = max(d_a+m_b, m_a+d_b) (first order; `COPY_DEVIATION` states it), summed label adds extent for aligned/ extent/2 for independent deviations. The 156 lines of Jacobian-centring template in norm/softmax/sink_softmax/act (audit finding 5/7) are this one rule | yes; kinks and floors need φ's breakpoints (symbolic) and `floor_bound` (residue) |
| `change_coherence` | run D1 on the *update-unrolled* program (forward+adjoint+optimizer update as instructions; the optimizer descriptor supplies the update instruction: SGD outer product, sign/Adam/Muon maps): ALIGNED iff the update's word meets the forward word (δq·k contains `k` itself ⇒ 0-word present) | derived once the optimizer is an instruction (the `d` share, 33 lines, stays optimizer data) |
| `coherence_sign` | sign lattice on PRESENT words' coefficients (φ monotone/odd/one-signed from symbolic φ, §2): "why a coefficient can flip" = which word loses a sign certificate | yes |
| `noncancelling` | PRESENT 0-word with a one-signed certificate (sum of squares, positive φ, exp) | yes |
| `fixed_sums` | symbolic identity Σ_a(Co(div)(x, Ein_a(x))) = 1 (sinkhorn after its last normalisation along a) | yes (D3 algebra) |
| `capture_law` | quotient of the input's `Val`: FRAME iff words only over fixed-finite Gens/Consts; MEAN iff PRESENT 0-word at the energy exponent; DIFFUSE iff κ⁺(0-word) < energy; join = sum of Vals then requery (no hand `join`) | yes for the b/c share; `capture_inputs`/`capture_stated` = which operand words reach the weight's input + the premise ledger |
`invariance`/`sign_equivariant`/`exchangeable_inputs` are **D3 (group-action domain)**, a second small domain on the same program:
an element is, per operand/label, the set of transformations τ ∈ {shift-by-c-const-along-a, positive scale, sign, permutation of a
slot/label, translation of an index} under which the value is fixed / scaled / shifted-equivariantly. Transfers: `Ein` (multilinear): scale→scale,
shift→shift' = Ein(c, rest) (constant along a key axis when `rest`'s other operand is: the derived "contract_key_shift"); `Co(exp)`: shift→scale (φ(x+c) = m(c)φ(x),
detected from φ's form); `Co` homogeneous deg p: scale→scale^p; `Co(div)(x, Ein_a x)`: degree-0 ⇒ scale-invariant along a; `Idx`: relabel; `Gather/Sel`: commutes
with monotone maps (selection constant under shift/scale of scores). Composition gives `softmax(s+c)=softmax(s)` (shift → scale → degree-0) and RMSNorm degree-0
(`exactly_scale_free` fails exactly when ε sits inside: the identity does not normalise). Soundness is exact algebra (ring-normal-form identity
certificates, §6), no probability: this is the cleanest part. It is not a Fourier question; it is derived from the same instruction list but is
a separate abstract domain: I claim one *program*, not one domain (candidly: three small domains D1 support, D1+ε tangent, D3 symmetry).
## 4. Worked derivations and comparison with shipped hooks
### 4.1 linear (`linear.py:410-446, 346-374, 376-386`)
P: `y[b,o] = Ein(W[o,i], x[b,i]; i)`, W = Gen(entries iid), x with Supp S_x. Words of y[b,o]: {W[o,i]} ⊕ S_x(b,i), summed over i.
- nn (both sides grow): odd in W by degree 1 in W[·]: = `par_mul(without_own(x), src)` (`:424`). `without_own` ("x's ~ keys reset") is the statement that
  an entry-level flip of another source does not fix W-words: automatic in word algebra, no key.
- After the other use (WᵀW h): second use contributes words `W[o,i]·W[o,i']`: 0-word at i = i' (coefficient Σ_o W², exponent +extent(o): the d·h
  term) and Supp ∋ 0 under a map: POSSIBLE 0 (coherent); Tier 1 gives it PRESENT with its Stein size. The shipped hook marks `zdot` and returns `par_merge(y, zdot_parity)`
  (`:431-438`): parity cannot carry the size (recorded miss, cited only).
- Fixed-side (`:441-446`): summed side grows: the Ein verdict `coherent_i` iff 0 ∈ Supp(W[o,i]·x_i) iff x reads W[o,i] (word `W[o,i]` ∈ S_x(b,i)).
  Shipped: `odd_product(src, without_fixed(x))` parity only (§4.7 finding 2). Disagreement: parity-only can read CLT where `fib` > 0 (terms t_i, t_i' share a
  character through x reading one source entry at several coordinates): shipped `linear` never calls `product_coherence`. (inf) U-direction, no known instance.
- `Dependence()` (`linear.py:344`): "W independent of x" is Read(W cell) ∩ Read(x) = ∅: derived, and **false exactly in the tied case** (x reads W through the other use):
  the empty declaration is true only because `lineage` + `zdot` are separate machinery (finding 4).
- `lineage` (28 lines, `:346-374`): W-words with label set {o,i} (own, distinct per label); along a copy axis c carried from x the words at c, c' overlap whenever x reads one entry at both: the shipped `correlated(axis)` choice (recorded under-stated miss, E[T_c T_c'] > 0; cited only) is this overlap query.
- `law` (`:376-386`): Gaussian iff Supp ⊆ degree-1 (words `W[o,i]` single entry) and the growing Ein is CLT; "not a moment of its input" = no coherent verdict; "not its own transpose" = no 0-word: all derived.
### 4.2 RMSNorm (`norm.py:592`, `:399-415`, `:319-345`, `:417`)
P: `a=Co(sq)(x); m=Ein_mean_j(a); r=Co(rsqrt(ε+·))(m); y=Co(g·x·r)`.
x has words P_j (say `W[j,l]h_l`). a_j = P_j⊕P_j: **0-word** (Σ_l W²h_l², Co(sq) polynomial folds exactly) plus words `W[j,l]W[j,l']`. m: the 0-word adds
coherently (κ0 = 2e), the others are distinct per j (m=extent, L2 κ − ½extent): over a growing group they sit n^-1/2 below the 0-word: pruned in the limit view (the statistic is a
constant; flagged "leading order"). r = Co of a 0-dominated argument: 0-word dominant, rest below by the jet φ'(m₀)·(small). y = x ⊕ r: leading Supp(y) = Supp(x).
- `init_parity = xs[0]` (`norm.py:592`, comment "x / rms(x) is odd; a gain multiplies"): **derived, but only in the limit view**: exact Supp(y) also contains x⊕(m's small words) (couplings); `odd`
  is exact only to leading order. The shipped hook is stated without that premise: a stated-assumption gap, not a bug.
- Fixed group (head norm): the statistic's other words have `m` bounded, equal exponent to the 0-word, so not pruned: y_i, y_i' share words for i,i' in a group, bounded `fib`:
  `Coupling.SCALED`/`CENTRED` (`norm.py:399-415`) = derived; centring adds the mean's words to every coordinate (all words shared: coupled at second order).
- `law`/`own_gains`/`lineage` (`:399-428`): "concentrates" = the pruning test; `own_gains` None unless pruned (`:421-426`) is the same test. Derived. `invariance` (`:319-345`): degree-0 + shift by centring + SCALE unless ε inside = D3; `couples_slots` (batch/position statistics) = the Ein label includes batch/position.
- Residue (28 lines e): `eps`/clamp floor branch (`floor_bound`, `divisor_nonzero`, the dtype-rounding branch), `local_along`, `BOUNDED_RADIAL_SHARE` premise text, `_centred_single`.
- `Dependence()` (`norm.py:397`, comment: "eps's attenuation reading the centred moment as of uncorrelated entries ... (LAYER_NORM_UNCORRELATED, stated)"): the comment names an `along` read, the declaration is empty:
  the premise lives in a separately stated constant (finding 4). Derived: Supp-disjointness of x_j, x_j' along the group label (CLT overlap), no stated list to maintain.
### 4.3 Softmax attention (`contract.py:237-266`, `softmax.py:190`, `attend.py:220-239`)
`s[q,k] = c·Ein(Q[q,d],K[k,d]; d)`, `Q=Ein(W_q,x)`, `K=Ein(W_k,x')`; `p = Co(div)(Co(exp)(s), Ein_k Co(exp)(s))`; `o[q,e] = Ein(p[q,k], V[k,e]; k)`, `V=Ein(W_v,x')`.
- contract: terms over d: words `W_q[d,i]⊕W_k[d,i']`, no 0, distinct per d ⇒ CLT. Q=K (self-contraction, tied W) ⇒ 0-word ⇒ coherent ("an operand with itself"). Pretrained W: Const ⇒ coherent
  (the shipped "pretrained weight's sign is no symmetry", `contract.py:237-266` via `apart`/`product_coherence`). Agrees with shipped for these cases. Shipped `Dependence` pair (0,1), `given_input`, fixed-axis
  `uncorrelated` (`:211-218`): derived (Read-disjoint W_q,W_k; along fixed d).
- softmax: Co(exp) has Γ_φ trivial ⇒ Supp(s)-span with the 0-word PRESENT (exp>0: one-signed certificate ⇒ `noncancelling`, `entry_floor` NONNEGATIVE); `Co(div)` of positive by
  its sum. Shipped `par_generic(xs[0])` (`softmax.py:190`): a per-source "mixed"; same conclusion for the downstream product (below). `Dependence()` empty (`:160`): the rule reads
  "spread", i.e. a magnitude premise (`SPREAD_ATTENTION`), not independence: empty is right here; the comment's "rows read as independent" is Read-disjointness of rows' W_q·x entries, derived.
  `invariance` (`:165`): D3 shift→scale→degree 0, gated in the shipped code on `KEY_POSITION_NULL.facts` (`:166-167`) a *proved claim*: the calculus derives the identity and the Lean obligation becomes the algebraic certificate.
  `copy_backward` (`:132-143`): AD of Co(exp)/Ein-normalise.
- attend: terms over keys k: words `p_k-words ⊕ W_v[e,i]⊕x'_{k,i}-words`. Positions share W_v: if x' is a *declared symmetric Gen over positions* the x'-words differ per k ⇒ no overlap ⇒ CLT over keys
  (independent data), and if x' is a Const (undeclared: ids, position ids, fixed maps) the words `W_v[e,i]` coincide across k ⇒ overlap `fib` = extent(k) ⇒ coherent (an upper bound whose size is the data Gram across positions: stated, undetermined; = the shipped
  `across`/`GRAM_ACROSS_POSITIONS`/`means` reads, `attend.py:220-228`, `provenance.py:1049-1083`, now one query over declared Gens). Shipped `init_parity = par_mul(xs[0], xs[1])` (`attend.py:239`): same parity.
  **Disagreement: the shipped UNDECIDED means case** (§4.7 finding 3).
### 4.4 route (`route.py:679, 623-637, 609-617`)
`s = Ein(R[e,i],x[i];i)`; `σ = Sel_top-k(s)` (index over members e, injective, Read(σ) = Read(s)); `w_r = Co(div)(Gather(σ; s)_r, Ein_r Gather(σ;s))` (normalised) ; `v_e = Ein(W[e,·],x)`; `o = Ein(w_r, Gather(σ; v)_r; r)`.
- Selection depends on signs of R-words: top-k not flip-symmetric ⇒ w's characters in R are the span (mixed), the shipped `par_generic(scores)` (`:679`): agrees; for a normalised ratio the Γ_φ argument (degree 0, even under s→−s) would claim even, but the *conditioning* σ is not invariant under the flip: the calculus must *not* use Γ_φ across a Gather whose index reads the flipped Gen. (A rule: Γ_φ filtering is conditional on the index's Read being disjoint from the flip's generators; this is a necessary soundness side condition I want in the Lean statement.)
- v terms: Read(σ) ∩ Read(v) = ∅ (R vs W) ⇒ condition on σ: terms r have words `W[σ(r),·]`: distinct for distinct r (σ injective) ⇒ no overlap, and 0 ∉ Supp (odd in W) ⇒ CLT over the k selected. Derived, replacing `Dependence(((0,1),), averaged=top, given_input=True)` (`:637-640`) and `JOINT_CAPTURE_INDEPENDENCE` gating (`:609-617`): *the premise is the Read-disjointness query*, not a flag.
- If the scores and values share a source (e.g. both read x through the *same* W): Read overlap, conditioning unavailable, fall to Map ⇒ coherent: sound, over-stated.
- Residue (12 e): selection constant / ties at N^-1/2, `normalize` denominator tail and `eps` floor (`invariance :623-634`, `entry_floor`), `_rescaled_refused`. `invariance`'s `selection_constant` = D3 "Sel commutes with monotone maps" plus a count (selected members = 1) fact (counting, not algebra): stays.
### 4.5 feature_reduce / mix (and position_reduce, delta_rule): the five procedures
Each is `Ein` over its summed label with the same query (§2): coherent_j iff 0-word or `fib` ≥ extent.
| shipped | decision used | calculus |
|---|---|---|
| contract `:237-266` | `apart` + `product_coherence` (4 reasons) | the query |
| mix `:425-463` | `product_coherence` + norm branch `:441-450` | the query: the branch is a *consequence* (a norm's statistic is a 0-word/atom: it adds Read but not Supp, so sides sharing only a norm have disjoint Supp ⇒ the overlap test already gives "independent given the norm") |
| delta_rule `:737-755` | parity-only `odd_product(pq,pk)` | the query (strictly stronger) |
| linear fixed-side `:432-446` | parity-only | the query |
| feature_reduce `:227-239` | `correlated()`: repeated read or mean undecided | the query |
| position_reduce `:176-182` | `position_mean != ZERO` ⇒ coherent (UNDECIDED = coherent) | the query (UNDECIDED = Const ⇒ 0-word ⇒ coherent) |
**Replaced machinery**: `provenance.py` parity algebra (`:73-170`), `product_coherence`/`apart`/`feature_mean`/`position_mean`/`record_sum` (~230), `lineage.py` (355), the per-op calls in `_sweep`, `correlated_operands` (150). Net lines are not the win (the unifier is about `lineage.py`'s size, in Lean): one decision, entry-level characters instead of renamed keys, no CLT default.
### 4.7 Findings (every disagreement; evidence)
1. **mix's norm branch (audit F1).** `mix.py:441-450`: when `odd_product(pw,pv)` and the sides' unnormed reads are disjoint, `along` can only drop (`meets`). Contract has no such branch (`contract.py:237-266`). In the calculus the
   branch is derivable (norm statistics add Read, not Supp), so contract's lack is the *conservative* difference (C: contract keeps coherent where mix says CLT). The branch's guard is sound if "`reads` disjoint after `lineage.unnormed`" really means independent given the norm; `Coupling.CENTRED`
   (a fixed-group centring: correlated at second order, `lineage.py:36-41`) is *dropped* by `unnormed` only for `NORMED`; I did not find a path where `CENTRED` is unnormed (inf, needs a case). Verdict: not an engine bug; a calculus-gap in contract (C).
2. **Return convention (audit F2).** After recording a verdict, `contract.py:266`, `linear.py:440`, `delta_rule.py:755` return `{}`/q,k-dropped ("an LLN limit is deterministic"), also when the verdict is CLT; `mix.py:428` returns `par_mul(w,v)`. When the verdict is CLT the sum is O(√n·|t|) and keeps the terms' parity (odd under
   the shared source); it is negligible only when the op's factor is ≤ 1/n. With a 1/√d factor (standard attention scale) the contract is an O(1) Gaussian odd in W_q; returning even makes a later product with a tensor odd in W_q *claim zero* where the true product is even. Calculus: the CLT words are kept with κ, pruned only if
   below the leading exponent. Evidence: code, not a probe (inf); the instance in a standard attention is harmless because `softmax` then takes `par_generic`; unsafe in principle (U), e.g. `contract` feeding a product with q. Needs a `limit_reference` case.
3. **UNDECIDED read oppositely (audit F3), confirmed at the code level.** `provenance.py:1082`: a coherent average is recorded only when `position_mean` is SHARED; UNDECIDED (ids, position ids, fixed maps, `provenance.py:215-229`) records nothing (independent). `position_reduce.py:178-182` records coherent for `mean != ZERO`, so UNDECIDED = coherent. Same fact, opposite reading. `across` covers ids (`provenance.py:1049-1075`),
   not fixed maps. Calculus: undeclared input = Const = 0-word ⇒ coherent (the safe reading) in both. Direction of the shipped attend/pool/route/delta_rule reading: U for undeclared non-id inputs (inf).
4. **28 kinds with empty `Dependence()` (audit F4), counted: `grep -c "return Dependence()"` = 28.** Classes: (a) genuinely nothing read (identity/fixed maps: stream, stop_gradient, depth_stack, reshape, expand, zero, offset, scale, spatial_transform, rope, unfold, concat, bias): fine; (b) reads exist but live elsewhere: `softmax.py:160` (rows independent: its
   own comment), `norm.py:397` (uncorrelated entries: its own comment), `gain.py:142`/`linear.py:344` (param independent of input: `pairs` indexes `op.inputs`, never the param, `base.py:225`), `act.py:437`, `feature_softmax.py:156`, `sink_softmax.py:166`, `scan.py:127`, `spatial_pool.py:191`, `position_reduce.py:154`: (b) is 8-10 kinds (inf). Calculus: independence between a Gen
   leaf and an operand is Read-disjointness, queried whenever a claim needs it; the tied case is exactly where it fails. The mechanism that keeps (b) honest is claims declaring hypotheses (§7.3).
5. **Per-source parity cannot express entry-level structure** (renamed `OWN/APART/derived/view` keys, `provenance.py:829-835`): evidence the engine already pays for entry-level characters in ad hoc form; the `product_coherence` read-once guard that "takes an even factor for a joint flip: over-stated" (`known_misses.py:356`) is that gap; cited, not re-derived.
6. **act hand flags.** `odd/monotone/one_signed/gaussian_mean_nonzero` (`activations.py:259-275`, `act.py:466`) are declarations a symbolic φ derives (parity by identity, sign by range, Hermite c0/c1 by the certified rules in §2); a wrong flag is U (`odd` wrong ⇒ unsound zero moment), today covered only by conformance probes (`soundness.py:556`).
7. **Misses.** tied WᵀWh = POSSIBLE/PRESENT 0-word with Stein coefficient (Tier 1); copy-axis lineage 0.45 vs 0 = `fib` > 0 across the copy label (words at c, c' overlap through x's Gram): both are overlap/multiplicity facts on words, not Gram exponents first. Cited only.
## 5. Coverage (against audit §2: 1,288 lines, 270 overrides; my per-hook estimates, ±10%, not measured)
Derived = lines whose content moves into the instruction program (the emitter) plus generic transfer. In scope (the 18 hooks + `sign_equivariant`, `equivariant_at`: 1,195 lines):
init_parity 244→230 (res 14), flip/odd_slots/sign_eq 32→32, copy_backward 210→170 (40: kinks `act.py:290-304` partly derived from breakpoints; `floor_bound`; mix's "seen only up to a rescaling" is D3), copy_flow/axes/repeats 44→40 (4),
dependence 132→118 (14: structured-claim hypotheses must exist), invariance 134→85 (49: counting facts, KEY_POSITION_NULL claim gating, `couples_slots`, single-entry inputs), lineage 108→100 (8), law 27→22 (5), capture_law 105→80 (25),
own_gains 73→60 (13), change_coherence 33→25 (8: optimizer data), coherence_sign 20→18, noncancelling 9→6, fixed_sums 4→4, exchangeable_inputs 15→15, equivariant_at 5→5.
**≈1,010 / 1,195 = 85% in scope; with `capture_inputs/write/stated` (64, ~40 derived) and `channel_law` (29, 0 derived): ≈1,050 / 1,288 = 82%.** A realistic band is 65-80% (I discount: the symbolic-φ checker covers only the grammar, `Rec` widens, and the 25-30 lines of norm/route/mix/delta_rule residue are the hard ones).
Per-op residue (lines): norm ~28, route ~12, mix ~11, delta_rule ~8, invariance (all kinds) ~49, softmax/sink_softmax key facts ~6, act kinks ~8, capture ~25. Shared machinery replaced: §4.6. Counter-charge: the per-op program (3-8 lines x 43 kinds ≈ 250) is new source, shared with `limit`/netsor/execution (it is the single source the owner asked for), so the
net coherence-only saving is ≈ 1,000 - 250 (inf); the credit is the removed hand maintenance of 270 overrides and of three recorded miss classes.
## 6. Soundness route (what is written once in Lean, `Core/`, compiled, no Python twin)
Python keeps: the op→program *emitter* (data per op), the graph walk, report rendering. Everything that decides a verdict is a core request (`te_core_call`, extending `Core/Api.lean`'s ops beside `support`, `Core/SupportApi.lean`): `coherence <program>` returns per tensor (parity, lineage, labels, read-set) and per Ein (verdict per label, fib, reason code, premises used). Without the core: every Ein coherent, parity mixed,
dependence unproven, invariance empty, own_gains None, capture UNKNOWN (the existing conservative path), stated as unavailable (`core.UNAVAILABLE`).
1. **`Core/Words.lean`** extends `Support.lean` from bitset characters (`Nat`) over unlabelled generators to labelled words (cosets of GF(2) spans over entry classes) with `Instr` gaining `gen src cells labels`, `ein`, `idx`, `co φ`, `gather`, `rec`: ≈700 lines. Proofs (`Proofs/Core/Words.lean`): `values_flip` and `check_average` for labelled generators; **new**: (a) disjoint-supports ⇒ E[t_i t_j] = 0; (b) Var(Σ t_j) ≤ Σ_{overlapping} ‖t_j‖‖t_j'‖ and ≤ n²‖·‖² with a 0-word; (c) unification soundness (label-expression overlap and its counted multiplicity, the stabilisation lemma: an index-uniform program's overlap pattern at extents ≥ n0 is the pattern at n0: *research*, see obstruction 2); (d) conditioning on an independent σ-algebra (Gather). Comparators: Support.lean proofs 1,170 lines; Reads proofs ≈7,000. Estimate: 3-4k proof lines (inf).
2. **`Core/Phi.lean`**: φ grammar, Γ_φ identity checker (ring normal form with named identities), range/sign certificates, symbolic derivative; soundness against Mathlib's real semantics for exp/tanh/erf/abs: ≈600 lines executable, 2k proofs. Hermite c0≠0 (one-signed), c1 = E φ' (Stein, Gaussian only): statement exists in `Axioms/SignStein.lean` territory; full Stein/Hermite in Mathlib is new: 2-3k (Tier 1 only). Quadrature certificates reuse `softmax_moments` (#681) as a certified enclosure, not in the core path.
3. **`Core/Jet.lean`**: dual-ring tangent (R[ε]/ε²) extension of `Words`, adjoint-program checker (AD of the DAG equals the true derivative: statement per instruction), ≈400 + 1.5k.
4. **`Core/Sym.lean`** (D3): ring-identity certificates for shift/scale/perm invariance (exp as formal exponential; degree-0 homogeneity), ≈500 + 1.5k.
5. **Not in Lean (stated, tested)**: that the emitted program equals the op: differential test `program(torch) == op.run` over the conformance cases (`tests/test_conformance.py`), the way Support.lean's "emitted program is the engine's" is left out (`claims/char_support.py` statement); the limit step (a deterministic limit of a flip-symmetric statistic is 0: P450 Lemma 3.9, in `char_support.py` "Not covered"); the pruning/limit view's leading-order claim (an L2 exponent argument, provable once Parseval is in Words: add to item 1 as (e)).
6. Extends `Core/Linear.lean:149-184`: `Env.coherenceDecided` (`:149-153`, `Var.coherentSize`, `Flag.initCoherent/coherentAverage`, "init coherence (Assumptions.init_coherent)") stops being "decided by Python" and becomes a certified fact with this checker as its fact checker: `Cert.lean` then reports those rows certified, with premises (symmetric-law, declared-data Gens) as stated rows.
Total ≈2.2k executable + ≈9-11k proof lines (inf), the size of the Reads track (~9k); items 1+2 gate the claims; items 3-4 can follow (they feed only own_gains/copy_backward/invariance).
## 7. Obstructions (candid)
1. **Sign symmetry is not the whole Gaussian structure.** Walsh sees only flip structure. Stein/Z-dot sizes, χ² channel laws, Haar/rotation invariance, kurtosis constants need Tier 1 (Gaussian, stated) or stay outside: `channel_law` 29 lines, `first_step` constants (not in scope). Where Tier 0 says POSSIBLE 0∈Supp and Tier 1 cannot certify the Stein coefficient, the answer is "coherent, size undetermined" (safe), not a size.
2. **Symbolic extents.** Words with affine labels and symbolic `Mono` extents need unification + counting of free bound variables; for windows, gathers, ropes, cumsum (triangular Const), grouped heads, it must be exact enough not to over-report. I do not have the stabilisation lemma proved; fall-back: decide at concrete representative extents the way `tp/tape.py`'s `Layout` does and prove monotone lifting. `lineage.py` (355 lines of interval algebra) is evidence the real problem is large. This is the main risk (sizing: the Words proofs).
3. **Dependence needs structured claim hypotheses.** `dependence` is derived only if the rules (claims) state which independence they read over named operands; today it is prose in `base.py:203-224` and a few `Stated`. Writing hypotheses into claims is a rule-text project (the same work the audit's finding 4 asks for), not free.
4. **Data are not symmetric Gens.** Real inputs (ids, positions, embeddings) are Consts or declared symmetric under stated assumptions; the engine's `INDEPENDENT_DATA`/`GIVEN_INPUT`/`UNCORRELATED_COORDINATES` stay stated, now as Gen declarations; any claim about data Gram across positions (attend's coherent size) is undetermined by theory, reported as such.
5. **Pruning is a leading-order view.** Exact Supp has subleading couplings (RMSNorm's statistic words); consumers reading exact finite-N zero moments (`odd_product`) must use the unpruned set, consumers reading exponents the pruned one, and the engine's `init_parity` today does not say which (stated assumption gap, §4.2).
6. **Depth and recurrence.** Words over L layers: cosets keep spans small, but `Rec` over streams, `unsettled` sources and delta_rule's state widen to `Map`, i.e. coherent: deep/recurrent models lose derivations until an inductive invariant per `Rec` is supplied (per-op, residue).
7. **Three domains, not one.** Support (D1), tangent (D1 over R[ε]) and group action (D3) share one program and labels but need separate transfers and proofs; invariance has no probabilistic content at all. If the owner wants one domain, `invariance` (134 lines) is the first thing to leave out.
8. **Γ_φ completeness.** An identity checker in a closed grammar is incomplete (unknown ⇒ generic): a new activation outside the grammar gets coherent/mixed (safe) until its identities are added; safe but loses derivation (today: a hand flag, U if wrong).
