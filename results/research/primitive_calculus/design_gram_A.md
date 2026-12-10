# Design A: a Gram / coherence calculus for the coherence-family hooks (read-only, 2026-12-10)

Nothing was run. "(inf)" = inference. Master b544cda399. Audit numbers are `audit_coherence.md`'s (1,288 lines, 270
overrides, classes a-e). Notation: x[o,ℓ] a tensor with labelled axes, extent exponent s_ℓ (0 = fixed); e_x scale exponent
(given by the exponent calculus; the Gram calculus only reads it). No paper rule is stated here; Mehler / Isserlis / Stein
are the textbook Gaussian identities.

## 0. One idea

Today three hand-written layers answer one question, "which pairs of entries can have a nonzero cross moment, and how
many": a Z2 parity per source (`provenance.py:73-170`), a coordinate-level read map (`lineage.py`, 355 lines), and
per-kind decisions (`product_coherence :266`, `mix.py:425-463`, `delta_rule.py:737-755`, `linear.py:410-446`).
`Core/Support.lean` already holds the exact version of the first layer (Fourier support over the flip group, `bil` =
sumset, `odd/even/map`, polynomial normal form with exact cancellation) and `Core/Reads.lean` the read map. The design
adds the missing piece, **exponents on the cross moments (the Gram table)**, and makes all three transfer per
instruction of one decomposition. A hook is then a query on the abstract value, and "no witness" never reads CLT.

## 1. Instruction set (revised)

Six constructors; every value has einsum labels (name, extent exponent, kind: grows / fixed / position / batch):
- `Src(law, labels)`: Param, graph input, Draw (dropout mask; law without sign symmetry = `const` in Support).
- `Ein(spec, c; a, b?)`: `y[o] = c Σ_ℓ a[oa,ℓ] b[ob,ℓ]`. Subsumes MM, MMᵀ (same spec; the transposed use is *history* in
  the read map / draw set, not an instruction), Sum (b = ones), `Li(P)` (b = a structured constant relation P: permute, copy,
  gather, window, cumsum, rotation) and the sum half of `Mo`. A label absent from an operand is a broadcast; absent from
  the output, contracted.
- `Co(φ; x₁..x_m)`: coordinatewise symbolic scalar expression (mul, add, rsqrt, exp, softplus, div ...). `Mo(ψ;ℓ)` is
  `Ein(1/n_ℓ)∘Co(ψ)`.
- `Sel(k;ℓ)`: order-statistic mask (top-k); carries only declared order facts (§2).
- `Const`. `Scan(step)`: loop whose body is the same ISA, analysed by fixpoint (delta_rule, scan).
Changes vs BRIEF: MM/MMᵀ/Sum/Li merged into `Ein` (the label algebra then gives copy / carry / contract for free);
`Scan` added; φ multi-argument. The torch reference is generated from the same spec (not this note's concern).

## 2. Abstract domain

Per tensor x: `V(x) = ⟨R, X, μ, K, Λ⟩`, plus a lazily computed pair table `Π(x,y)` for tensors that meet in an op, plus
a group value `G` (§3, `invariance`). Two sides everywhere, a **may side** (over-approximates dependence) and a **must
side** (under-approximates it): the standard may/must pair.
- **R, reads** (may): per source s, pieces `(frame, region, image, own, axes, repeats, diluted)` = `lineage.Piece`
  (`lineage.py:46-70`); *drawn* sources (random matrices) are kept apart from *conditioning* vectors (graph inputs, entered
  as deterministic Gaussian-family conditioning, `provenance.GIVEN_INPUT`). Order: ⊆ of entry relations; top = spread.
- **X, characters** (may): Fourier support over the flip group of *source-entry blocks*, generator (source, block); the
  whole-source flips of `Support.gen` are the block = everything case, an OWN key (`provenance.OWN`) is a value-level
  generator. `Parity` (odd/mixed/even per source) is the per-source marginal of X; X ⊆ X' = more info. Exact zero
  moment: ⟨a,b⟩ is exactly 0 iff supports of a, b are disjoint (`Support.check :119`).
- **μ, mean** ∈ {Z (E = 0, witness flip), N+ / N- (nonzero, one-signed, certified), ?}. Z from X (no character 0); N from a
  sign certificate of φ (below) or a shared source value (copy).
- **K, correlation table**, per own label set S: `K_S(x) = (d, g)^may × W^must`. d = growth exponent of the number of
  coordinates j differing from i along S with E[x_i x_j] possibly nonzero (the *meeting set*: R-overlap minus those a
  separating block flip kills); g = decay exponent of |ρ_ij| over that set (ρ normalised, g = 0 unknown). Cross-tensor
  `γ_S(x,y) = (d,g)` likewise. Row-sum exponent `κ_S = max(0, d−g)`; **Var(Σ_S x) exponent = 2e + s_S + κ_S**
  (κ = 0 CLT, κ = s_S coherent). `d = −∞` marks exact orthogonality (iid centred entries, separated by X); it is how the
  tropical-ket γ = −∞ appears. Must side `W_S`: a witness that E[x_i x_j] ≥ c > 0 for all i, j along S (shared nonzero
  mean N±, an exact copy, x with itself). Order: (d,g) smaller d / larger g = more precise; W = true more precise.
- **Λ, law**: `gauss(family, gram)` (a leaf of a Gaussian family conditioned on vectors; two leaves of one family are
  jointly Gaussian, their ρ = deterministic Gram of the conditioning vectors), `chaos(k*, parity)` (φ of a leaf),
  `steady`, `?`. This is `Primitive.law` and the capture `Law` lattice's source: FRAME = finite dictionary (`Src` over fixed
  vocabulary), MEAN = μ N with share c₀²/Σc² = Θ(1), DIFFUSE = μ Z.
- **Pair state `Π(x,y)`**: draw-disjoint | conditionally independent given conditioning | same Gaussian family | general.

**Order and safety (why each consumer is safe).** Soundness of a value = the may side contains the truth, the must side is
contained in it. Consumers split by which side they need:
| consumer | reads | wrong direction is unsafe because | default when unknown |
|---|---|---|---|
| zero moments (`init_parity`, `flip_parity`, `odd_slots`) | X may | a too-small X claims an exact zero | X = span (mixed) |
| CLT verdict (`coherent_reads`) | d may, needs κ_hi = 0 | claims the smaller sum | **coherent (κ = s)**, flagged OPEN |
| coherent verdict as Θ, `noncancelling`, `coherence_sign` | W must | claims a lower bound that cancels | no witness: not Θ |
| `copy_flow`, `copy_axes`, `exchangeable_inputs`, `fixed_sums`, `invariance` | exact identity (must) | claims an equality that is false | none |
| `dependence` | obligation list (may) | a missing premise is silently assumed | list generated, never `Dependence()` |
Over-approximating correlation is safe exactly for the may-consumers (it only weakens a derived upper bound or refuses a
CLT); for the must-consumers the safe direction is the opposite, so they read the must side only. The engine's present
absent-op CLT default (`rules.coherent_dims :148-151`) reads the unsafe side of the first two rows; the calculus makes
OPEN the default and routes it to the stated premises (`Derivation.stated`) instead.

## 3. Transfer functions (soundness sketch each)
All return `(V, Ob)`: the value and the *obligations* the transfer used (premises: independence pairs, uncorrelated
axes, conditioning, concentration). Ob is what `Dependence` and the stated premises are generated from.
- **Src.** R = own identity piece; X = {gen}; μ = Z if the law is centred symmetric else `const`; K: d = −∞ across
  distinct entries (iid), fixed-size vectors the same; data inputs: distinct coordinates independent is the stated
  `INDEPENDENT_DATA` (`provenance.py:1041`), recorded in Ob. Pretrained: X = const (no sign symmetry).
- **Ein.** R: the label algebra: shared output label = `lineage.onto` (carried), contracted = `spread`, absent in an
  operand = copy axis (`Piece.axes`), P-operand = `regrouped/copied/sliced/placed/paired` by P's kind. X = `bil`
  (sumset), unchanged by the sum (every term has the same character set). μ = Z iff 0 ∉ X_a ⊕ X_b. Gram of a contracted
  label ℓ, terms t_i = a_i b_i, three cases chosen from Π(a,b):
  (I) a ⟂ b (draw-disjoint, or CI given the conditioning, Ob: `pair`, `given_input`): E[t_i t_j] = E[a_i a_j]E[b_i b_j],
  so (d,g)_t = (min(d_a,d_b), g_a+g_b); mean of t is Z if either is. Proof: factorisation + |ρ| ≤ 1.
  (II) general: E = 0 exactly where a block flip B ⊆ reads(t_i) \ reads(t_j) makes t_i t_j odd (X at block granularity);
  d = growth of the remaining meeting set (0 bounded, extent if diluted, s_ℓ if repeated), g = 0. Proof: the flip is a
  measure-preserving involution. This is `product_coherence` + `lineage.repeated_along/bounded_along/diluted` as one case.
  (III) same Gaussian family, both leaves (Wx, Wx'): Isserlis, E[a_i a_j b_i b_j] = E[a_i a_j]E[b_i b_j] + E[a_i b_i]E[a_j b_j]
  + E[a_i b_j]E[a_j b_i]; the middle term is a shared mean of t (coherent: x with itself, tied reuse); the third is the
  Gram of the conditioning vectors squared, which the proportional-axis case drops and the growing-axis case keeps with
  exponent d = s, g = 2g_x. (This is the Gram-table prediction behind the two recorded misses; not re-derived here.)
  Gram along an *uncontracted* carried label with fresh Gaussian W: ρ_y(b,b') = ρ_x(b,b') exactly (Wx and Wx' conditioned on
  x, x': E[y y'] = σ²⟨x,x'⟩); the output's table is the input's, which is the engine's `correlated(axis)` (`linear.py:352-354`).
  Leaf rule: W Gaussian rotation-invariant ⇒ y's law given its conditioning vectors depends on them only through Gram, so
  the value-level (OWN) generators of the conditioning vectors drop from X_y (the shipped `without_own`, `linear.py:420`).
- **Co(φ), unary on a Gaussian leaf** (the Mehler step). With normalised Hermite coefficients c_k, E[φ(a)φ(b)] =
  Σ_k c_k² ρ^k. So ρ_out = (c₀² + Σ_{k≥1} c_k² ρ^k)/Σ c_k²: if c₀ ≠ 0, ρ_out ≥ c₀²/Σc² = Θ(1) for *every* pair: μ = N, W = true,
  d = s (the shared-mean coherence; "gaussian_mean_nonzero", `activations.py:275`); if c₀ = 0: (d, g) ↦ (d, k*·g) with k* = min{k≥1: c_k ≠ 0},
  d = −∞ preserved. Proof: Mehler series, |ρ|≤1 ⇒ |ρ|^k ≤ |ρ|^{k*}. Facts about φ needed and where they come from:
  (P1) parity c_k = 0 for wrong-parity k: exact symbolic check φ(−x) ≡ ±φ(x) in a ring normal form (the `Support.odd/even`
  discipline); this alone gives the **may** side (k*_may = 1, or 2 if φ even, and "c₀ may be nonzero" unless odd).
  (P2) c₀ ≠ 0 certified: φ one-signed and not a.e. 0 (a sign analysis of the symbolic φ). (P3) c_{k*} ≠ 0 certified, where
  c_k = E φ^{(k)}(Z)/√k! (Stein): φ^{(k)} (distributional, so a kink gives a δ) of one sign and not 0 (monotone ⇒ c₁ > 0; convex
  even ⇒ c₂ > 0); else a certified quadrature (Gauss-Hermite with a subgaussian tail bound, the route of
  `softmax_moments.py`) or *undetermined*. P2/P3 feed only the must side (Θ claims, `noncancelling`, `coherence_sign`, the
  capture MEAN share); an undetermined P3 leaves the may side at k*=1, which is conservative (larger ρ). Non-leaf input:
  Co is a pure function of its inputs' reads: only the X/meeting-set separation applies (d from R, g = 0), no decay.
- **Co(φ) multi-argument** (mul, gain, lerp): ring normal form ⇒ Support `mul/lin`; Gram as Ein case I/II/III
  (the product of two coordinates is a bilinear term). Div by a statistic: Co on (x, Mo(·)); concentrated ⇒ the statistic is
  a constant (below).
- **Mo(ψ;ℓ).** Terms ψ(x_i): (d,g)_ψ from the Co step; Var(Mo) exponent 2e_ψ + κ_ℓ − s_ℓ; *concentrated* iff κ_hi < s_ℓ
  and W (μ N±, ψ one-signed) holds: relative fluctuation exponent (κ − s_ℓ)/2 < 0. Output R = spread over the group; if
  concentrated it is read through a scalar (`lineage.Coupling`): Hermite order k* of the statistic's integrand ψ = the
  coupling level (ψ = x² even ⇒ k*=2 ⇒ SCALED, ψ = x ⇒ k*=1 ⇒ CENTRED; NORMED = read only through it). X: Mo of an even ψ
  has only even characters. Ob: `concentration(ℓ)`, `uncorrelated(x,ℓ)` where d_x could not be certified.
- **Sel(k;ℓ).** Declared facts only: (i) invariant under strictly increasing coordinatewise maps (shift, positive scale),
  *locally* (open set), (ii) mask μ = N+ of exponent k − s_ℓ (a count, not a degree), pair correlation ≈ −1/N (exact count
  constraint), (iii) mask depends on scores only (R). X = span; no Hermite expansion. K = (R-meeting, g=0).
- **Scan.** Fixpoint of the body over X (finite lattice, height ≤ cap) and K (ascending chain, widen to κ = s).
Every transfer is monotone for ⊑ (may side up, must side down); composition soundness is by induction on the DAG.

## 4. Hooks as queries
| hook | one-line query (D = decomposition; Ein spec, φ facts, Sel facts) |
|---|---|
| `init_parity` | X_out marginalised to Parity; the Contraction records are the κ verdicts of every `Ein` over a growing label (verdict CLT iff d_hi = −∞/0 certified) |
| `coherent_reads` | the κ verdicts of all `Ein`/`Mo` plus Ob(average meets): CLT where certified, COHERENT where W, else OPEN (stated); replaces `provenance.coherent_reads :1159` and `correlated_operands :981-1131` |
| `flip_parity`, `odd_slots` | run D with each slot a fresh generator; slot i is odd iff the output support ⊆ characters negated by flip e_i (`Support.odd` check); data flip = flip of an input generator |
| `sign_equivariant` | per-coordinate block flips: output coordinate i has character {e_i} only; fails for centring (mean mixes every e_j) |
| `copy_axes`, `repeats`, `copy_flow`, `equivariant_at`, `exchangeable_inputs`, `carried`, `local_along` | label queries: broadcast labels of the spec; copy flow = labels whose R pieces are identical and whose operands share a shared param; exchangeable = a label automorphism of the spec swapping the operands (counts equal) |
| `lineage` | R of the output (§3 Ein/Li/Mo) |
| `dependence` | **Ob of the transfers**: pair (a,b) where case I was used, `given_input` where CI was used and the count is fixed, `uncorrelated(x,ℓ)` where K could not certify d = −∞, `averaged` = Mo's count, `across` = (a,b) both with d_s > 0 along the contracted position label, `means` = operands with μ ≠ Z |
| `law`, `channel_law`, `capture_law`, `capture_inputs` | Λ and μ: gauss / steady / chaos; MEAN share c₀²/Σc², DIFFUSE iff μ Z; capture_inputs = operands whose scale is leading in the tropical sum (`capture.leading_indices`); channel_law = the chain of c_k² through Co |
| `coherence_sign`, `noncancelling` | the signs of c₀ (one-signed) and c₁ (monotone) of φ, and W witnesses |
| `fixed_sums` | symbolic identity Σ_ℓ f ≡ constant by ring normal form (Sinkhorn x/Σx) |
| `own_gains` | the diagonal of the instruction's Jacobian along the carried label (Stein: c₁ at a Gaussian leaf, P's entry for Li), exact iff the contracted statistic is concentrated (Mo rule) |
| `copy_backward` | not a Gram fact: the VJP of D in the exponent semiring (transposed Ein, Co(φ') ), `centred(VJP(g)) = VJP(centred g) ⊕ g·∂VJP[dev]`; the second-derivative exponent and the kink power ½ come from φ'' and the discontinuity of φ' (symbolic); ε floors are tropical max(m,ε) |
| `invariance` | a second domain on the same D: a graded group action, see below |
| `change_coherence` | only the structural half: da is built from b iff b ∈ R of da's backward tape (overlap, may side); ALIGNED is step-indexed (F9) and stays stated |
**`invariance` (the third calculus).** Transformations of a value: Add_S(c) (shift constant along label set S), Mul(λ>0),
Perm_S(π), Sign, each global or LOCAL. Every instruction carries an equivariance relation `E_I ⊆ G_in × G_out` proved as an
identity `I(g·x) = g'·I(x)`: Ein / Li linear (Mul → Mul, Add_S → Add through the row sums of P), Co(φ) from φ's
*functional equations*, found symbolically: φ(λx) = λ^p φ(x) (homogeneity: relu p=1, rsqrt p=-1; a literal ε breaks it, so
`exactly_scale_free` is derived), φ(x+c) = h(c)φ(x) (exp: Add → Mul, the softmax shift), φ(−x) = ±φ(x) (Sign); Sel: Add and
Mul>0 → identity, locally. `invariance(op, out)` = {g_in : E_I(g_in) ⊆ out-ignored ∪ {id}} propagated backward over D
(Mul-degree 0 = invariant: x/rms(x), s/Σs; Add_i through Mo then subtract = invariant: layer norm centring, softmax over keys).
ALL (route k = 1, "centring one entry leaves 0") = constant folding at literal extent 1 (Support's polynomial cancellation).
Not a Gram calculus; same decomposition, own small lattice; soundness is the identity itself, valid for all x in the op's
domain (eps floors, key masks, divisor_nonzero restrict the domain: Ob).

## 5. Worked derivations
**Linear** y[b,o] = Σ_i W[o,i] x[b,i], W nn Gaussian. D = `Src(W)`, `Ein(oi,bi→bo)`. R: W's row o own along o, broadcast along b
(one weight at every position) ⇒ dependent but, by the leaf rule, ρ_y along b = ρ_x. X = {W} ⊕ X_x with OWN generators of x dropped
= `par_mul(without_own(x), src)` (`linear.py:420`): **agree**. κ_i: case I (W fresh to x: draw-disjoint) ⇒ d = −∞, CLT, forward
size σ + fi/2 + x. Shipped: nn records **no** Contraction at all (`linear.py:418-428` returns the parity; a Contraction is appended only on the
fixed-side branch `:432-440`), so CLT is the absent default. **Finding L1 (engine, unsafe default):** the nn CLT verdict is right here only
because no history precedes; after the other orientation (tied W Wᵀ, `after`, `:421-427`) Π(W,x) is "same family" and case III applies,
the shipped code adds a `zdot` entry and a mixed parity, but still no verdict (the recorded tied miss, cited). The calculus records the verdict
with its witness in both. Fixed-side branch (`:432-440`): the engine's verdict is `odd_product(src, x)` (parity only): calculus case II with
block flips of single W entries certifies CLT for strictly more x (e.g. x_i = W_i²: parity says shared, blocks say separated); the shipped
test is therefore conservative (**L2, C direction**, no bug). `law` (`:376-386`): gauss iff steady input, growing side, not coherent, not Z-dot:
= Λ(Ein): gauss(family) when the κ verdict is CLT and Π is draw-disjoint: **agree**, derived. `lineage` (`:346-374`, 28 lines): the per-axis
`correlated(axis)` choice = whether K_b(x) has d > −∞ (the Gram table of the input), **agree in design**; the copy-axis miss is the case-III term (cited).
**RMSNorm** y = g x / sqrt(Mo_i(x²) + ε). D: `Co(sq)`, `Mo(id;i)`, `Co(rsqrt(m+ε))`, `Co(g·x·r)`. X: x² even ⇒ even
characters; Mo of even keeps them; r even; the mul sumsets {x}⊕even = {x}: X_y = X_x ⊕ {g if random}. Shipped `init_parity = xs[0]`
(`norm.py:592-593`): **agree** (calc adds the gain's generator when the gain is a random source; shipped omits it: C). `odd_slots = (0, PARAM)` (`:595`):
**agree** (odd in x via the above, linear in g). `sign_equivariant` (`:311-317`): block flips: m even per coordinate, so y_i has character
{e_i}; centring puts every e_j into the mean ⇒ not equivariant; the calculus *checks* what the shipped code gates on a proved-claim fact
(`NORM_SIGN_EQUIVARIANT.facts`) and on the exclusions "not centring, clamp, split groups, batch statistic" (derived: a statistic over batch has a
label shared across flips; groups = Mo over a sub-label). Mo: u = x², leaf ⇒ k* = 2, (d,g)_u = (d_x, 2g_x); W: u ≥ 0 so c₀ = 1; concentrated iff κ_u < s_i,
true for growing i with iid-like x. `law` (`:408-415`): "gaussian if growing group and gaussian input and known gain, else steady" = concentrated ⇒ scale is
a constant, Λ unchanged; fixed group: not concentrated ⇒ scale mixture ⇒ steady: **agree**, derived. `lineage` (`:399-406`): Coupling by statistic: x² ⇒ SCALED,
centring ⇒ CENTRED, growing ⇒ NORMED dropped: **agree** (the Hermite order of ψ). `own_gains` (`:417-424`): exact iff concentrated; derived condition is
group *size* grows: shipped additionally requires `over.axes is None and groups == 1` (**N2, C direction**: grouped norms with growing groups are refused without need, inf).
`invariance` (`:319-345`, 20 lines): rsqrt(Mo(x²)+ε) homogeneous of degree −1 iff ε ≡ 0 ⇒ Mul-invariant, derived (the shipped `exactly_scale_free`, `floor_bound`);
centring Add_FEATURES derived; `_centred_single` = literal extent 1 fold: **agree, 20 lines derived**. `dependence` (`:393-397`): shipped `Dependence()`
while its comment says the rule reads the centred moment as of uncorrelated entries (LAYER_NORM_UNCORRELATED): calculus Ob = `uncorrelated(x, i)`
(needed to certify κ_u < s_i) and `concentration(i)`. **Finding N1 (engine, unsafe empty list, audit finding 4):** confirmed; the list is derived. `copy_backward`
(`:219-238`): VJP of D: through Co(rsqrt): d r/r = −½ dm/(m+ε) ⇒ tropical max(m,ε), the `floor_bound` branch; through Mo: dm = 2x dx / n; terms (a) centred VJP, (b) g ⊕ dev
− x ⊕ floor share, (c) gain: **agree structurally** (a numeric exponent check needs a run; share = `2·ROOT` if floored is the (m/ε) share, inf).
**Softmax attention.** q = W_q h, k = W_k h, v = W_v h; S = c Σ_d q k; P = softmax_s S; O = Σ_s P v.
- contract S (`contract.py:237-266`): Ein over d (growing). Π(q,k): drawn sources W_q ⟂ W_k, conditioning h shared ⇒ case I given h
  (Ob: pair (0,1), `given_input`; shipped `dependence :211-216` **agree**, plus `uncorrelated` on fixed over axes **agree**). Rows of q iid given h ⇒ d = −∞ ⇒ CLT,
  size σ + d/2 + a + b = `CONTRACT_INIT_FORWARD`. q = k: case III, middle term, W true ⇒ coherent (`a is b`): **agree**. Shipped X: the contraction returns `{}`
  (`:266`, "an LLN limit is deterministic") for CLT verdicts too. Calculus: S = Σ q k has X = X_q ⊕ X_k ∋ {W_q, W_k}: S is odd under each of W_q, W_k alone. **Finding C1
  (engine, unsafe, inf)**: the CLT-verdict output is a fluctuation of size d^1/2, not a constant; returning even claims zero moments that need not
  hold: minimal case `delta_rule`-free: S = contract(q, k) with k a data input (no W_k), then y = mul(S', q) where S' is any tensor from the same contraction family shaped
  like q: shipped S' even, q odd in W_q ⇒ y odd ⇒ E[y]=0 claimed; truth: E[S' q_i] = k_i σ² ≠ 0. Needs a test on `limit_reference` (`tests/test_provenance.py:463-497`).
  Safe for coherent verdicts (S is then a Gram constant, even): so the fix is verdict-dependent, derived not hard-coded.
- softmax (`softmax.py:190`): exp is `map` (neither parity), division by Mo(exp): X = span(X_S): `par_generic`, **agree**. Score table: for fixed query, ρ_S(s,s') = ρ_h(s,s')
  (leaf rule through W_k): **the keys are as correlated as the input positions**. Shipped `dependence = Dependence()` with the comment "scores' rows read as independent:
  covered by its stated assumption" (`:159-160`): calculus Ob = `uncorrelated(S, keys)` (needed for concentration of Mo_s e^S, i.e. of the softmax denominator at growing T, and for
  the uniform-init claim `SOFTMAX_UNIFORM_INIT`), discharged only if the data Gram along positions is decorrelated (`INDEPENDENT_DATA`): **N1 again** (empty list, premise hidden in a
  stated assumption; 3 of 28 empty `Dependence()` per audit §4.4).
- attend (`attend.py:239`, `:220-228`): X = X_P ⊕ X_v: `par_mul(p,v)` **agree**. Gram along keys s: terms P_s v_s, P ⟂ v given h (case I). P's table: μ = N+ (P ≥ 0, mean 1/T), so d_P = s, g_P = 0; v's: (d_h, g_h)
  of the data Gram. Product: κ = max(0, d_h − g_h): iid positions ⇒ CLT ⇒ noise v − t/2 (`ATTEND_MEAN_PLUS_NOISE`); shared mean (μ_v = N) ⇒ d = s ⇒ the coherent end. Each shipped field falls out:
  `pairs (0,1)` = case I; `averaged = keys` = Mo's count; `given_input = not count_grows(keys)` = case I's CI licence needs a fixed count (the sum over a growing count does not average
  the shared-input cross moment down); `across (0,1)` = both tables have d>0 along s; `means=(1,)` = μ_v; `logits` = scale e_S: P ≈ T^{-1}(1 + (S − S̄) + ...) so the centred part of P is the first Hermite
  order of S with scale e_S, its decay g_P = e_S-driven. `across_moment` is *not* a coherence fact (it says `predict` reads rho): residue. **Agree** on 8 lines; no disagreement beyond C1/N1.
**Route** (`route.py`): s[b,e], v[e,…], top-k, normalise. D: `Sel(k;e)`→M; `Co(s·M)`; `Ein(Σ_e)`→Z (+ε); `Co(÷)`; `Ein(w,v)`.
X: Sel = map ⇒ span(X_s); mul/div generic; ⊕ X_v: `par_mul(par_generic(xs[0]), xs[1])` (`:679-681`): **agree**. `dependence` (`:637-640`): pair (0,1) case I given the shared input, averaged = top:
**agree**, but shipped hard-codes `given_input=True` while attend and delta_rule gate it on `not count_grows(count)` (`attend.py:225`, `delta_rule.py:719`): **Finding R1 (engine, unsafe, inf)**: if `top` grows with width
(a Mono; "counts not degrees" only guards k/N) route reads the shared-input cross moment as averaging down over a growing selection; the calculus gates it on the count like Mo. `invariance` (`:623-634`, 10 lines): Sel
invariant under shift and positive scale, locally; Co(÷) with numerator and denominator both degree 1 in s ⇒ Mul-invariant (derived: `normalize` and no `eps`; with `eps` homogeneity fails ⇒ `frozenset()` **agree**); Ein linear
in v ⇒ Mul passes; "selection constant" (k = 1 ⇒ w = s/s) = constant fold at literal extent 1, LOCAL because Sel is local ⇒ `ALL | {LOCAL}` **agree**; **9 of 10 lines derived**, residue = Sel's declared order facts (shared by every
selection op). Capture law (`:609-621`): `averaged(laws[1])` gated by `JointLaw`: the joint independence of (selected weights, values) is Ob `CI(M·w, v | h)`, a premise: stays stated (residue 8 lines).
Not reached: sizes (selected scores are extreme values, Θ̃ with 1/√(2 ln N)); the may-side Gram only needs separation, so this is fine, but μ and the first-step constants are outside this category.
**delta_rule** (`delta_rule.py:737-755`): S_t = A_t S_{t-1} + B_t, A_t = decay (I − β k kᵀ) (even in k), B_t = β v kᵀ (odd in k and v); o_t = q·S_t. `Scan` fixpoint on X: S odd in k, v; o odd in q, k, v ⇒
X = X_q ⊕ X_k ⊕ X_v ⊕ gates-span. Shipped (grown d): `par_mul(v, gates)` (`:755`), dropping q and k (same "LLN limit deterministic" return as contract). **Finding D1 (engine, unsafe, inf)**: that claims o *even* in W_q, W_k;
the calculus gives o odd in each (linear in q, odd in k). Minimal case: q = W_q x, k = v = x data inputs: E[o_i q_i] = Σ_s β k_{s,i} v_s σ² ≠ 0 but `mul(o, q)` gets parity odd in W_q ⇒ zero mean claimed. As for C1 only the
CLT verdict (`coherent = q is k or not odd_product(pq, pk)`, `:741`) is unsafe to return even. Verdict strength: parity only (**no** `apart`/`product_coherence`, audit finding 1): calculus case II ⇒ the same verdict as contract's. `dependence` (`:710-723`):
pairs except (0,1), `across ((1,2) + (0,1) if q is k)`, `means (1,2)`: derived from the K tables along s (k and v carry the position Gram; q·k is itself an Ein), `given_input` gated on memory growth **agree**; the specific claim pairs
(`DELTA_RULE_SHARED_PROJECTION`) are residue. A growing memory (growing T, Scan over a growing extent) is outside the exponent/Hermite fragment (§8).
Summary of disagreements: C1, D1 (unsafe return parity after CLT verdict), L1 (absent verdict for nn linear), N1 (hidden independence reads: norm, softmax, + audit's gain, linear), R1 (route's unconditional `given_input`) are
engine defects or unsafe defaults, all (inf) until a test; L2, N2 are conservative; no calculus gap found in these five except Sel (§8) and the growing Scan.

## 6. Coverage (against `audit_coherence.md`)
Lines the calculus derives (override deleted), per hook, using the audit's per-hook lines and a-e split; confidence tiers: **T1** = index algebra, parity, φ symbolic (a + c, high);
**T2** = Gram exponents + Mehler + obligations (b, medium); **T3** = op-specific (e, low). Derived / total:
`init_parity` 225/244; `flip_parity` 9/9; `odd_slots` 16/16; `sign_equivariant` 7/7; `copy_backward` 160/210; `copy_flow` + `copy_axes` + `repeats` + `equivariant_at` 42/49; `dependence` 110/132; `invariance` 100/134;
`lineage` 100/108; `law` + `channel_law` 42/56; `capture_law` + `capture_inputs/_write_*` 120/157; `capture_stated` 10/12; `own_gains` 65/73; `change_coherence` 10/33; `coherence_sign` 20/20; `noncancelling` 9/9;
`fixed_sums` 4/4; `exchangeable_inputs` 15/15. **Target ≈ 1,064 / 1,288 = 83%.** Confidence-weighted (T1 505 × 0.95 + T2 520 × 0.7 + T3 230 × 0.35 + d 33 × 0.3, inf) ≈ 960 = **75%**; the audit's
80% "in principle" and 37% "Gram proper" bracket this: the difference to 37% is that index-algebra (24%) and the AD template (12%) are *also* derived here, because they are label / VJP queries on the same decomposition, not Gram facts.
Lines are not the payoff: the 183 trivial overrides (403 lines) vanish for free; the 30 large ones (535) carry the five defects above.
**Residue per op** (what each op still declares beyond its decomposition and its φ / Sel facts, ~1,288 − 1,000 = ~290 lines, inf): norm 14 (statistic-couples-slots condition, clamp floor), mix 25 (seen-up-to-rescaling,
fixed sums), route 12 (Sel order facts once, capture premise), delta_rule 12 (claim pairs, `across_moment`), hyper_residual 10, attend 4, contract 4, softmax 4, linear 12 (rank / lookup `_selects`, train-state), act 0 (φ is the data), expand 3,
plus a shared 50 for `copy_backward` residue and 34 for claim-gated `invariance`. A new C0-C2 op declares: its decomposition (needed anyway) and, if it has a new φ, nothing; if a new Sel-like primitive, its order facts (~4 lines).
**Replaces** (inf, by role, not measured): `provenance.py`'s parity algebra and `_sweep` coherence parts (~600 of 2,497; `product_coherence`, `correlated`, `feature_mean`, `position_mean`, `record_sum`, `Contraction` records,
`correlated_operands :981-1131`), `lineage.py` constructors become the label algebra of Ein/Li (the piece geometry, `meet/repeated_along`, stays as the decision procedure, 355 → ~250), `copies.py`'s copy-flow part (~150 of 617;
deviation propagation stays, it is training state), `capture.py`'s per-op sweep (the `Law` lattice and `join` stay). Mehler is already present on the optimizer side (`step_correlation.py:1-20`) and as quadrature
(`constants.py:290`); `act`'s registry flags (`activations.py:256-275`: odd, monotone, one_signed, gaussian_mean_nonzero) become *derived* by P1-P3 (a hand-declared flag that disagrees with its φ becomes a test).

## 7. Soundness route (what must be executable Lean in `Core/`, no Python twin)
Soundness-critical decisions (a wrong answer makes the engine claim more than is true): (1) the X transfer and its pair test (exists: `Support.lean`, 133 lines, proof 1170); (2) the block-granular extension of X (generators
(source, block), separating-flip search by the read pieces); (3) the κ verdict (CLT / COHERENT / OPEN) per `Ein` and the three-case transfer; (4) the Mo concentration test; (5) the φ certificates P1-P3 (parity by ring normal form, sign analysis, certified
quadrature); (6) the equivariance relation `E_I` and its composition for `invariance`. Not critical: R pieces as *hints* where only used to propose a separating flip the checker then verifies (lineage can stay a proposer, X the checker);
Π classification (case choice is validated by the checker: an unprovable case I falls back to II); Ob generation.
Extensions of `Core/Support.lean`'s IR: add `Instr.ein (spec) (a b)` with a label record (so `bil` knows which labels sum), `Instr.hermite (φ-certificate) (a)` (a `map` with attached (k*, c₀≠0) facts), `Instr.scan (body)`; add a
`Gram` state beside `State` (`List (Poly × List Nat)` → record with (d,g) per label set, W flag); the verdict query `kappa prog a b ℓ : Except String Verdict`; a `Core/Equiv.lean` for `invariance`. Reads.lean (764) stays the read-map decider; the new
module consumes its verdicts. Python calls through `core.request` as `Support` does (`SupportApi.lean`), the conservative path when the core is unavailable: X = span, κ = s (OPEN), no invariance. Certificates: each derivation row that
read a coherence verdict records it; `Core/Cert.lean`'s "decided reads" list (`Linear.lean:149-184`, `coherenceDecided`) shrinks: `.coherentSize`, `.initCoherent`, `.coherentAverage` become checked, not decided.
Proof size (inf, by analogy): X block extension +300 lines proof on 1170; κ transfer cases I/II/III with Isserlis +1,200 (Gaussian conditioning is the hard part: needs the family leaf rule, bounded by `Proofs/Core/Support.lean`'s flip-group
machinery plus Mathlib Gaussian facts, or an axiomatised Mehler/Isserlis as an *Axioms*-listed statement, the existing `Axioms/` mechanism); P3 quadrature +600 (interval arithmetic); `E_I` identities +500 (pure algebra); Scan fixpoint +300.
Order: (2), (3) case II, (6), then Mehler (3, I/III) and P1-P3. The statement-review bar applies; each Lean theorem is "transfer is monotone and the verdict is sound", tied to the shipped `kappa` function by the core protocol.
## 8. Obstructions (candid)
1. **Higher moments.** The verdict needs fourth moments of products (case III uses Isserlis, valid only for jointly Gaussian family leaves); for non-Gaussian entries (uniform / orthogonal init, G10 reuse), a family leaf is not Gaussian: only case II
   (separation) applies and g = 0; kurtosis enters (`init_law.ENTRY_KURTOSIS`). Outside Gaussian: coherent unless separated.
2. **Cancellation.** Hermite coefficients and shared-mean witnesses decide *non*-vanishing; a coefficient that is zero by accident (not by parity) is invisible: k* may side is conservative, the must side needs P3 certificates; Θ claims inherit
   the engine's `EXACT_CANCELLATION` genericity premise.
3. **Order statistics / extremes** (`Sel`): no Hermite expansion, ties at N^{-1/2}, extreme-value sizes; only exact separation and declared facts. route's constants and the selected-score second moment are outside.
4. **Recurrences with growing memory / growing T** (`Scan` over a growing extent, causal softmax at growing T, scan cumsum): the κ lattice has no finite-height guarantee; widening to κ = s is sound but loses the delta_rule-type
   derivations (the engine itself refuses `scan.py:35-37`).
5. **Position axes and the data Gram.** ρ_h across positions is data, not derivable: it enters as `INDEPENDENT_DATA` / `GRAM_ACROSS_POSITIONS`, stated; the calculus makes the dependence on it explicit (N1) but cannot discharge it.
6. **Step-indexed alignment** (`change_coherence`, `capture` MEAN at a later step): needs training state; structural half only (F9).
7. **Invariance beyond group identities**: domain-restricted identities (keys visible only under a mask, `KEY_POSITION_NULL`), gradient-identically-zero (`ALL`) beyond literal folding, and claim-gated facts: ~34 lines stay as proved claims
   (the calculus can state the identity but the engine's proof tie is per claim).
8. **Fixed-size groups with non-concentrating statistics** (head qk-norm, small groups): Mo does not concentrate; the calculus returns a scale mixture (`steady`) and the constants are the fixed-dof law (refused today, stays refused).
9. **Cost / soundness of the pair table**: the lazy table is quadratic in live tensors and each case-II query searches separating flips; capped like `Support.cap`, over the cap ⇒ OPEN (sound), but deep stacks may drown in OPEN.
10. Where the shipped probes exist (`soundness.py:429,457,556,606,702,774`: odd_slots, copy_axes, copy_flow, exchangeable_inputs, noncancelling, fixed_sums) the derived value must be differentially tested against them; for `init_parity`,
    `lineage`, `law`, `dependence`, `own_gains`, `copy_backward` none exists, so the first deliverable is the differential test of the calculus against `limit_reference`, not the migration.
