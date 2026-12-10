# A single-source primitive: what can be derived beyond the exponent rules (2026-12-11, read-only research)

Inputs here: `BRIEF.md`; audits `audit_coherence.md`, `audit_constants.md`, `audit_structure.md`; two independent Gram designs
(`design_gram_A.md`, `design_gram_B.md`), two independent moment designs (`design_moment_A.md`, `design_moment_B.md`), one
structure / codegen design (`design_structure.md`); `adversary.md` (breaks each design, re-checks every claimed engine
finding against the code); `referee.md` (cold referee of a first draft; its 10 MUST-FIX items are applied here, and most
SHOULD-FIX items). Master b544cda399. Nothing was run. "(inf)" = inference. Line counts are awk spans over
`tensor_engine/primitives/*.py` (docstrings and comments included, so "lines" ≠ "logic"); derived fractions are
designers' estimates, ±15-25%, discounted to the audits' calibration where they disagree.

## 0. Verdict

1. **Yes, for about a third, not most.** Primary measure: one per-op definition (a label-typed term over ~8 instructions
   plus its attachments) derives ≈4.35k of the ≈12.4k hook-plus-rule lines (**≈35%**). Secondary: ≈3.75k of the ≈8.55k
   audited hook lines (≈44%: coherence ≈60%, constants ≈25%, structural / execution ≈47%); ≈22% of the 19.9k kind-module
   lines gross, up to ≈30% if module helpers serving only deleted hooks go with them (inf). The previous round reached 13%.
2. **Net lines are roughly neutral; the gain is per-op cost and, inside the core, soundness.** Python: ≈4.35k hook lines
   plus ≈1.5-2k shared lines (`constants.py`, `provenance.py` coherence parts, draws, `fused_reference.py`) deleted against
   ≥4.5k added (≈0.5k definitions, ≈2.9k structure domains and matcher, ≈0.9k evaluator, coherence emitter): net ≈ −0.5k
   to −1.5k. Lean: ≈25-35k added, proofs dominant (§6), against ≈1k identified deletions (the hand-mirrored `Ops/*.lean`
   differentials, part of `Rules/Gen.lean`); the ≈27k rule-specific per-primitive Lean is untouched. Per kind: ≈195
   audited hook lines today (8.55k / 44) → ≈12 definition lines + ≈110 residue (premises, refusals, gains, P_eff,
   op-specific bounds): a ≈40% cut per new op. The decisions made in the Lean core with an OPEN default are safe by
   construction where the shipped ones are not (init coherence's CLT default, empty dependence lists, parity after a CLT
   verdict, dtype-blind floors); this does not extend to the gauge multipliers (certified Python), to the two unproved
   lemmas of §2.2, or to faithfulness (§7.8).
3. **The three calculi are one program read by three abstract domains, plus three small side domains.** All five designers
   converged, independently, on an `Ein`-centred instruction set; `Core/Support.lean` is already its parity projection.
4. **What stays hand-written** (the obstructions, §7): stated premises and refusals, optimizer alignment / training-state
   gains, P_eff, depth laws, op-specific bounds (sinkhorn, pool's Wishart factor, attend's `keys_l1`), conformance
   allowances, route ties and capacity drop, growing-memory recurrences, and every constant whose law is not a
   low-dimensional Gaussian functional.
5. **Sixteen engine findings** (§5; eleven confirmed in the code by the adversary, five from the audits, three of those
   re-read by the referee). Two are direct coefficient-path errors (attend's unit gauge E8, uncertified `act_rms` E11),
   two reach the gauge only through downstream unit constants (norm's Jensen plug-in E6; route's 1/k E7, a stated
   assumption), three are unsafe-direction bookkeeping (E1-E3), two are dtype / mask holes (E9, E10). All but E11's
   certified quadrature are fixable now, without the calculus (stage 0).

## 1. Per-category table

Totals are the audits' measured spans (G1-G4 are `audit_structure.md`'s groups; the census's rough category sizes are in
brackets). "Derived" = central estimate after the adversary's breaks, never above the audit's own calibration. Soundness route: **Core** = decided once in
executable Lean in `formal/TensorEngine/Core/` (no Python twin; conservative path without it); **cert-Py** = certified
Python enclosure with stated libm premise; **probe** = Python, refutation-tested.

| category (census) | mechanism | derived / total | per-op residue | soundness route |
|---|---|---|---|---|
| coherence / copies / parity / invariance / lineage / dependence / capture (≈1.4k) | labelled-character (Walsh) domain + exponent overlap table (§2.2); tangent/adjoint program for `own_gains`, `copy_backward`; group-action domain for `invariance` | ≈800 / 1,288 (≈600 if the two open lemmas fail: index algebra, AD template, parity and invariance survive; the κ verdicts in `init_parity`, `dependence`, `lineage` ≈200 do not, inf) | norm ≈28, route ≈12, mix ≈11, delta_rule ≈8, claim-gated invariance ≈40, capture premises ≈25 | **Core**: `Core/Words.lean` extends `Support.lean`; κ verdict; `Core/Equiv.lean` |
| first-step constants (≈1.2k) | certified Gaussian-functional evaluator (§2.3) + law propagation; covariance algebra per instruction kind | ≈300-350 / 1,244 (numeric core 252 + part of the covariance algebra) | ≈250 index-map / refusal lines, provenance flags (profile, gated, coherence) | cert-Py (diagnostic: only `step_constants._rule` reads it) |
| unit constants, base values, eps moments, value bounds, vanishing order, kinks, jets (rest of the constants audit's 2,123) | the same evaluator; queries on the law (`m2`, `Range`, `Order`, jet) | ≈200-250 / ≈880 (audit 23%, Moment B 27%; Moment A's 35-39% is the upper bound) | lattice sides, `min_c` inequality, bisection, `numeric_scales`, `limit_fluctuation` | **Core** interval checker for values that decide (vanishing order, value bounds, base sides, eps crossovers); cert-Py for gauge multipliers |
| execution / predict / init / trace / conformance / stated premises (≈1.7k + ≈0.25k; G4 2,687 incl. `limit`, `netsor`, zero trio, premise hooks) | term interpreter (`run` = definition, `executes_as` intrinsics); `limit` by instruction dispatch; `netsor` projection; zero trio by ring folding; `predict` by law propagation; conformance graphs generated; premises attached by instruction class | ≈940 / 2,687 (audit calibration 35%; `run` moves into definitions, not saved; the structure designer's 57% is the upper bound) | `limit` guards (ties, degeneracy) ≈340, `predict` for depth / recurrence ≈170, allowances / seeds / misses ≈160, premise text ≈160 | zero trio **Core** (Support folding); rest probe + differential |
| Lipschitz / layout (≈0.7k; G1 1,560 incl. `axis_links`, `index_map`, `local_along`) | union-find on labels; `Rel` composition; per-instruction bounds (‖W‖, sup\|φ′\|, `nrm` summary lemmas) | ≈1,000 / 1,560 | recurrence / sink / hyper-residual / pool / attend `keys_l1` bounds, user-layout half | `index_map`, `local_along` **Core** (`Reads.lean` composes instead of receiving the map); Lipschitz probe (diagnostic) |
| accumulation counts / positions (≈0.5k; G2 529) | summed labels of `Ein` / `Red` and of their VJPs; predicate cardinality for masks | ≈250 / 529 | gains (aligned / CLT / trained), P_eff, routed shares | counts entering exponents **Core** |
| key restrictions + eps / floor reads (≈0.6k; G3 465) | `Mask` predicate language (Presburger with floor-div) + dtype-aware scalar domain over `Co` / `Red` | ≈255 / 465 (audit calibration 50-60%) | tails ≈60, refusals / regime reads ≈36, top-k emptiness ≈40 | **Core** (today decided by Python, unprobed: finding E15); the floor domain is R0's floor-bound checker |
| exponent rules (≈1.1k, previous round) | tropical ket on the decomposition | ≈250 / 1,100 (class A and the instruction part of class B) | optimizer gains, routing, lookup, tying, class C | `Rules/Gen.lean` shrinks to a decomposition table |
| depth / gradient support | none | ≈0 / ≈300 | all | stays |

Sum of the audited rows: 800 + 325 + 225 + 940 + 1,000 + 250 + 255 ≈ 3.8k derived of 8,652, less ≈100 overlap (`eps_moment`,
`capture_write_*`, `base_gain` counted in two audits): ≈3.75k of ≈8.55k.

## 2. The calculus definitions

### 2.1 The single source (`design_structure.md` §1, with fixes from the other designs and the adversary)

A primitive is a Python function of labels and attributes that builds a term. Labels carry a sort: `B` batch, `P`
position, `K` key, `F` feature (growth = its `Mono`), `S` fixed extent, `*h` a variadic group.
- `Ein(spec; a, b?)`: multilinear contraction (subsumes MM, MMᵀ, Sum, mean, contract, attend's sum, mix, reduces).
- `Co(e; x₁..x_k)`: coordinatewise symbolic scalar expression over a closed grammar (rational ops, `exp log sqrt rsqrt
  tanh erf sigmoid softplus`, piecewise `relu abs sign min max step` with symbolic breakpoints).
- `Red(sum|mean|max; label)`; `Li` (perm, regroup, slice, concat, gather by ids, window, shift, cumsum, rotate; each a
  `Reads.Rel`); `Mask(pred)` (`k≤q`, `q−k<c`, `k<q//r`, `member(Sel)`); `Sel.topk(score, k, label)` (detached index;
  stated fixed within a step); `Draw(law, shared)`; `Rec(label, state, step)`; `Map` (opaque: the default for anything
  unexpressed, the top element of every domain).
- Leaves: `Param(labels, init law, norm, id)`, `Fac` (engine multiplier), `Buf`, `Const`, `Ids`. **`Param` carries an
  identity**, so a second read of one parameter is visible to every domain (adversary S4, MB1, A2: tied embeddings,
  weight-tied depth and WᵀWh are otherwise silently unsound).
- Macros with proved summaries: `nrm(x, over, φ, ψ, p, mean, eps|clamp, on_empty)` covers RMS / Layer / L2 / Group norm and
  softmax; analyses use the expansion unless a Lean summary lemma gives a tighter bound (without it norm's Lipschitz bound
  is up to 2× looser, D10). `executes_as=` keeps a torch kernel bit-exact; a differential test ties it to the term.
- Example: `rms_norm(x:"b p f", g:Param("f", Ones), *, eps) = g * nrm(x, over="f", psi=sq, p=2, mean=True, eps=eps)`;
  `route` = `Sel.topk` → `s*sel` → `/(Red(sum,"n")+eps)` → `Ein("bpn,bpn*d->bp*d")`; delta_rule is a `Rec` over `p`.
- Residue outside the term, keyed by instruction class where possible: stated premises, rule sets / claims, alignment
  gains, P_eff laws, refusals, conformance allowances, op-specific bounds.

### 2.2 Coherence domain (merge of Gram A and Gram B, with the adversary's fixes)

Gram B's object is the exact core; Gram A's exponent table is its quantitative layer; both designers' safe-direction
analysis agrees.
- **Value** = a set of *words*: characters over labelled generator entries of the init sources' symmetry groups (sign flips
  of iid symmetric entries; row / column flips of Haar). Per word: status ABSENT / POSSIBLE / PRESENT, coefficient
  exponent interval [κ⁻, κ⁺], multiplicity m (L2 exponent κ + m/2 by Parseval), plus a read-set and free labels. Disjoint
  supports ⇒ uncorrelated; disjoint read-sets ⇒ independent. Parity, lineage, `OWN`/`APART` keys and draw independence
  are projections. Unknown = top (every word POSSIBLE): **absent knowledge reads coherent, never CLT**.
- **κ verdict per summed growing label** (replaces the five shipped procedures: contract, mix, delta_rule, linear,
  feature_reduce, and position_reduce's sixth reading): coherent iff a 0-word is POSSIBLE or the overlap exponent
  `fib ≥ extent`; CLT iff 0 ∉ Supp⁺ and `fib = 0` certified; diluted in between, reported with its exponent; OPEN (stated,
  coherent-sized) when undecidable. Var(Σ t_j) ≤ Σ_overlapping ‖t_j‖‖t_j′‖ (one new lemma).
- **Transfers**: `Ein` = sumset of words per summed label; `Li` = relabel (non-injective ⇒ copy); `Co(polynomial)` = exact
  ring folding (Support's `mul/lin`); `Co(φ)` otherwise = filter by φ's symmetry group Γ_φ, found by a normal-form identity
  checker on the symbolic φ (unknown ⇒ span); `Sel`/`Gather` = span, with conditioning on the index's σ-algebra only when
  its read-set is disjoint; `Rec` = Kleene iteration then widen to `Map`.
- **Two sides**: may-consumers (zero moments, CLT verdicts, dependence) read Supp⁺; must-consumers (`noncancelling`,
  `coherence_sign`, MEAN share, Θ claims) read PRESENT / κ⁻ only.
- **Tier 1 (Gaussian init, stated)**: Hermite grading. Mehler ρ_out = (c₀² + Σ c_k² ρ^k)/Σ c_k² for a coordinatewise image
  of a Gaussian leaf; c_k ≠ 0 certified by sign rules (one-signed ⇒ c₀ > 0; strictly monotone ⇒ c₁ = E φ′ > 0) or by
  certified quadrature (§2.3); Stein / Z-dot term E φ′·h when a parameter is re-read (the recorded tied miss).
- **Adversary fixes adopted** (each was a concrete break): (a) Isserlis case only for two *linear* images of one family; a
  `Co` image of a leaf takes the separation case (g = 0) or the 4-point Wick rule (break A1: x·He₂(x) gives decay 1, not 3);
  (b) conditional read-disjointness: freeze the shared upstream sources as `Const` given the conditioning, with its own
  lemma (break B3: without it every real route / attend verdict falls to coherent); (c) Haar sources carry a constraint
  flag that voids PRESENT for same-character sums (B1: Σ_o W[o,i]W[o,i′] = δ exactly); (d) the must-side Mehler floor
  needs a ρ ≥ 0 certificate (A3: φ = 1+x at ρ = −1 gives 0); (e) a re-read `Param` without a Stein transfer is OPEN; (f)
  overlap counting over symbolic extents is proved (exponent-valued `fib` for affine label maps) or refused, never decided
  at a representative extent (B2: blocks of size ∝ √T read as bounded at n₀ = 16).
- **Side domains on the same term**: (D3) group action for `invariance`, `sign_equivariant`, `exchangeable_inputs`,
  `fixed_sums`: shift / scale / sign / permutation through instructions, from φ's functional equations (φ(λx) = λᵖφ(x),
  φ(x+c) = h(c)φ(x)); pure algebra, no probability; (Tangent) words over R[ε]/ε² on the forward and adjoint programs for
  `own_gains`, `copy_backward` (156 of its 210 lines are one Jacobian-centring template) and the structural half of
  `change_coherence`.
- **`dependence` stops being a hook**: it is the obligation log of the transfers, which requires claims to state their
  independence hypotheses over named instruction outputs (a rule-text project, Gram B §7.3).

### 2.3 Moment calculus (merge of Moment A's evaluator and Moment B's law domain)

- **Law per tensor and feature axis** (Moment B): `Iso(S)` (row = √(nS)·u, u uniform on the sphere, radial law S ∈
  {Point, Gamma, pushforward}), `Co(F, L)`, `Prod`, `Sum`, `Atoms(±c)`, `Dict` (FRAME), `Opaque` (top); a per-axis coupling
  Γ (Gram of input rows; Mehler through `Co`) replaces the scalar `Moments.rho`, which cannot carry two position axes.
- **Transfers exact given an `Iso` input** (marginals; A1 / A2 below still enter m4 and Γ): a fresh left-invariant Gaussian map gives `Iso` with `y | x ~ N(0, s²‖x‖² I)`; RMSNorm
  maps any `Iso` row to `Iso(g² t(S))` (eps = 0: a point radius) with m4 = 3n/(n+2)·E t² (proof needs only a 45° plane
  rotation and permutations); a Gaussian map of a point-radius row is independent of its input, so pre-norm SwiGLU's
  gate and up branches are independent exactly; a residual stream stays `Iso` while every op on the stream axis is
  equivariant (a structural analysis). Non-left-invariant weights (truncated normal, uniform, orthogonal per row,
  pretrained) give `Opaque`: a refusal, not the shipped silent CLT.
- **Stated approximations, each with its number** (adversary MA1 / MB3): A1, the row energy of a coordinatewise image read
  at its mean (relative variance (κ_F−1)/n plus a pair term); A2, the position Gram at its mean; both also enter m4 and the
  coupling, not only nonlinear reads. An enclosure is typed `limit` or `finite-N`; the unit gauge (`op_scale = 1/y[0]`,
  `torch_model.py:352-359`) reads a finite-N mean square, so a limit enclosure carries A1 as a premise.
- **Evaluator** (Moment A): result `Enc = (lo, hi, exact?, tier, premises)`; tiers: (i) closed-form schemas (Isserlis,
  Gaussian shift, truncated moments, orthant / arcsine, relu / abs pair kernels, Price / Stein recursion, chi² / Gamma /
  Dirichlet, sphere coordinate); (ii) certified analytic quadrature (`softmax_moments`' Trefethen-Weideman strip bound,
  split at symbolic kinks; Mehler series with Parseval tail |ρ|^{K+1}√(…) for pairs); (iii) Laplace / Fourier reduction for
  ratios and roots of iid sums (`E(S+ε)^{-L}`, `E√S`, `E|S|`): `softmax_moments`' outer integral with the kernel changed.
- **Top-k selection**: conditioning on the k-th order statistic gives two nested 1-D analytic integrals for any k, N
  (Markov property of order statistics: one new Lean lemma); exposure k/N exact by exchangeability.
- **What the term yields besides moments**: kinks, jet, symbolic derivative (replacing `h = 1e-5` central differences),
  range (`value_bounds`, certified Lipschitz constants), vanishing order by certified root isolation (replacing the grid
  scan), homogeneity degree (the scale-mixture closure), reflection identities (`E|silu| = E|gelu| = E|z|/2`).
- **Lean**: the Python searcher uses the strip bound; the core checks by a different method (dyadic interval arithmetic,
  interval Taylor models, rational-weight panels with Peano-kernel error), so there is no twin. Needed only where a value
  decides something. Size ≈4-5k lines (inf).

## 3. Worked derivations (hand, nothing run)

| op | category | derived | shipped | verdict |
|---|---|---|---|---|
| linear | coherence | y odd in W, OWN keys of x drop; CLT by disjoint words; `law` gauss iff CLT and fresh | `linear.py:418-428`: same parity, **no Contraction record** | agree on value; the absent record reads CLT by default (E2) |
| linear | structure | 9 declarations of `W x` (axis_links, index_map, local_along, forward_sums, sum_rule, base_counts, lipschitz, weight_norm, run) from one einsum | `linear.py:254-539,623-637` | equal; conv prefix dims more general |
| linear | moments | E y² = k²σ²n·ms (linearity, no CLT); kurtosis 3(1+(κ_x−1)/n+2/m) | `predict :555-558`; first-step kurt 3 | agree; O(1/n) kurtosis dropped (stated) |
| RMSNorm | coherence | parity = x's (exact only in the leading-order view); `law`, `lineage` coupling (SCALED / CENTRED / NORMED = Hermite order of ψ), invariance degree 0 iff ε ≡ 0 | `norm.py:592,399-415,319-345` | agree; `Dependence()` empty though its comment names an uncorrelated read (E4); `own_gains` needs `groups==1` (conservative) |
| RMSNorm | moments | E y² = g²(1 − ε E(m+ε)^{-1}), Tricomi / Laplace exact for Gaussian rows | `predict :648-667` plug-in √(ms/(ms+ε)) | **E6**: Jensen gap (2/n)t(1−t) in ms; three hooks read the statistic three ways |
| RMSNorm | floors | divisor floor = dtype-rounded `eps > 0` | `norm.py:430-436,507-510` | **E9**: no-step path dtype-blind |
| attention | coherence | contract CLT via disjoint W_q, W_k words; q = k coherent; attend CLT over keys iff positions declared symmetric, else coherent | `contract.py:237-266`, `attend.py:220-239` | agree on verdicts; **E1** returns even parity after a CLT verdict |
| attention | moments | scores Gaussian across keys with the input Gram; softmax sees the key-centred variance σ²(1−ρ_k) | `softmax.py:209-213`, `contract.py:303-304`, `attend.py:266-283` | **E8**: unit gauge uses uncentred RMS and ρ = 0; first-step uses the centred law |
| attention | keys | visible pairs Θ(T) each way, hidden = exp(−∞) = 0, `empty` from the mask | `softmax.py:146-148,171-173` | **E14** conservative; **E10** all-masked row NaN vs SDPA 0 |
| route | coherence | Sel span; CLT over the k selected by conditional disjointness (fix (b)) | `route.py:637-640,679` | agree; `given_input=True` unconditional (**E5**) |
| route | moments | E Σw² by order-statistic conditioning | `predict :712-719` uniform 1/k | **E7**: 1/k is a lower bound (Cauchy-Schwarz); ≈6% low in RMS at N = k = 2, sigmoid scores (inf) |
| route | structure | sums of length k, normaliser over selected members, `Sel` jump ⇒ no Lipschitz rule | `route.py:532-539,642-688` | equal; **E9** dtype-blind floor again |
| delta_rule | coherence | o odd in q and k (Rec fixpoint) | `delta_rule.py:737-755` | **E1** (q, k parity dropped); growing memory widens to coherent |

Calculus gaps exposed by the derivations: `Sel` has no Hermite structure (route ties, extreme-value sizes); growing `Rec`
widens to coherent; fixed-size groups (qk-norm head_dim, MLA latent) need the outer E_τ integral (open, ≈10× cost);
partial RoPE's key decorrelation depends on the θ spectrum (data).

## 4. Total share

| scope | derived | total | share |
|---|---|---|---|
| **hook + rule lines (primary)**: audited hooks + exponent rules (≈250 of 1.1k, previous round) + unaudited mechanical hooks (`rescaling` 111, `carried` 129, `keeps_entries` 130: ≈350) | **≈4.35k** | ≈12.4k (11.3k method + 1.1k rule text) | **≈35%** |
| audited hooks (three audits, overlap removed) | ≈3.75k | ≈8.55k | ≈44% |
| kind modules | ≈4.35k gross (up to ≈6k with helpers serving only deleted hooks, inf) | 19.9k | ≈22% (up to ≈30%) |
| new code | ≈0.5k definitions, ≥4k generic Python, ≈25-35k Lean | | net Python ≈ −0.5k to −1.5k (shared-module deletions included) |
Not derived (≈8k of the 12.4k): premises and refusals, optimizer / training-state gains, P_eff, depth, op-specific bounds,
conformance data, first-step bookkeeping and refusals, `limit` guards, and the unaudited ≈2.7k of other hooks.

## 5. Engine findings (E1-E11 confirmed in the code by the adversary; E12-E16 from the audits, E12-E14 re-read by the referee; none executed)

| # | finding | evidence | effect |
|---|---|---|---|
| E1 | even parity returned after a CLT verdict; mix keeps term parity for the same sum | `contract.py:266`, `linear.py:440`, `delta_rule.py:755` vs `mix.py:428` | unsafe-direction bookkeeping (false zero mean for a product with a tensor sharing the source); no standard model reaches it |
| E2 | nn linear records no `Contraction`; absent op reads CLT | `linear.py:418-428`, `rules.py:148-151` | right for fresh W; unsafe exactly in the tied case (recorded miss) |
| E3 | UNDECIDED position mean read independent in one place, coherent in another | `provenance.py:1082` vs `position_reduce.py:176-182` | unsafe for undeclared non-id inputs (fixed maps) |
| E4 | 28 empty `Dependence()`; ≈8-10 hide real reads | `norm.py:393-397`, `softmax.py:159-160`, `gain.py:142`, `linear.py:344` | premises are stated elsewhere but not checked against lineage |
| E5 | route `given_input=True` unconditional; attend gates it on count growth | `route.py:640` vs `attend.py:225` | harm needs a growing `top` |
| E6 | norm `predict` plug-in h(E m), h concave | `norm.py:658-660` | over-states RMS; constant on downstream unit constants |
| E7 | route `predict` uniform 1/k, a stated assumption (`route.py:714-715`, `SPREAD_ROUTING`) the law can replace | `route.py:712-719` | under-states RMS; constant-level, route is not `unit_constant` (`route.py:408`); `SPREAD_ROUTING` guards signed scores, so Moment A's "unguarded" claim is refuted |
| E8 | attend unit gauge from uncentred score RMS, `contract.predict` ρ = 0 | `softmax.py:209-213`, `contract.py:303-304`, `attend.py:60,266-283` | **coefficient path** (attend is `unit_constant`), O(ρ_k) |
| E9 | dtype-blind eps floor on the no-step path (eps 1e-12 underflows fp16) | `norm.py:430-436,507-510`, `route.py:650-663` | unsound floor claim in fp16 zero analysis |
| E10 | all-masked softmax row: NaN in the op, 0 in the SDPA reference | `fused_reference.py:66-68`, `softmax.py:204,236` | reachable via padding masks |
| E11 | `act_rms` uncertified Gauss-Legendre feeds the unit gauge | `constants.py:114-123`, `act.py:523-525` | O17 on the coefficient path |
| E12 | `act.vanishing_order` grid scan (0.01 on [−8, 8]) gates norm's backward derivation | `act.py:266-272`, `norm.py:1066` | a decision from a non-certified scan |
| E13 | `base_counts` on 4 of 44 kinds | audit_structure F3 | crossovers unlocated for contract, softmax, attend, mix, pool, delta_rule |
| E14 | `softmax.divisor_nonzero` ignores `KeyRestriction.empty` | `softmax.py:171-173`, `base.py:2752-2758` | conservative |
| E15 | key-restriction hooks have no `soundness.py` probe and no core decider | `soundness.py:1095-1102`, `Core/Linear.lean:151` | soundness-critical, unchecked |
| E16 | further O17 sites not on the O17 list: sinkhorn 4,096 Sobol points (unbounded), `depth_read.key_share` seeded draws feeding a band, `latent.py` RQMC; lerp Gauss-Hermite near a branch point; `offset` Gaussian-only law | audit_constants F1-F11, Moment A §4.5 | O17 |
| — | refuted: `base_gain`/`base_factor` deletable as 1/predict | they read `base_size` and return a correctly rounded `certified.product` | keep (or make the certified rounding the single path) |
| — | open: mix's norm branch (coherent → CLT) unsafe or contract conservative | `mix.py:441-450` | needs a `limit_reference` case |

## 6. Staged build plan (ordered by value per effort; each stage replaces the hooks in the same change)

Lean sizes are designers' estimates (inf), executable + proof.

| stage | content | deletes | effort (Lean) | value |
|---|---|---|---|---|
| 0 | Fix E1-E3, E5, E6 (closed form), E8 (pass ρ and the key-centred RMS through `ctx.notes`), E9, E10, E14 as ordinary PRs, each with a plant; add key-restriction probes (E15) | nothing | small (none) | soundness and two gauge constants now |
| 1 | `Defn` IR, interpreter (`run` = term, `executes_as`), label domains D1 reads / D2 counts; assert derived = shipped on all 44 kinds, then delete; `Reads.lean` composes the map | ≈1.2k (`axis_links`, `index_map`, `local_along`, `key_inputs`, `forward_sums`, `sum_rule` structure, `base_counts` everywhere) | medium (≈1k + ≈3k) | the single source exists |
| 2 | Certified evaluator + law object (per-axis Γ, `Iso`, A1 / A2 numbers) on the coefficient path: `act_rms`/`act_corr`, norm Tricomi, route E Σw², chi² / `gamma_root`; Lean interval checker for decision values | ≈700 shared (`constants.py`, `scalar_maps` quadrature, `chi2_mean`, `gamma_root*`, `sphere_moment`, draws) + ≈300 hook; fixes E11, E12, E16 | medium-high (≈4-5k) | unit-gauge certainty, O17 |
| 3 | Scalar + key domain in Lean (dtype-aware floors, `hidden_after`, `entry_floor/ceiling`, `divisor_nonzero`, `visible_keys`, zero trio by folding) | ≈700 | medium (≈1.5k + ≈3k) | Python-decided soundness facts move to the core; the floor domain serves R0's floor-bound family (157 first blockers, `findings_log.md:61`) |
| 4a | Coherence Tier 0 in `Core/Words.lean` (affine labels, symmetric Gens, κ verdict, OPEN default) + `Core/Phi.lean` (Γ_φ checker) as the core `coherent_reads` | ≈500 hook + ≈600 of `provenance.py` | high (≈2.2k + ≈9-11k, + Phi ≈2.6k, + Gaussian conditioning ≈1.2k) | five procedures → one, safe default |
| 4b | Tangent / adjoint (`own_gains`, `copy_backward`), D3 invariance, `dependence` as obligation log (claims declare hypotheses) | ≈450 | medium-high (≈4.4k) | |
| 5 | Execution codegen: `limit` dispatch, `netsor`, frontend `torch fn → defn` table, conformance graphs, first-step numerics | ≈1.5k | medium; Windows execution golden risk | |
| 6 | Lipschitz from instruction bounds and `nrm` summaries | ≈260 | low-medium (summary lemmas) | diagnostic only |
| 7 | Research: Tier 1 Hermite / Stein for re-read parameters; `Sel` order statistics; `Rec` inductive invariants; outer E_τ for fixed groups | | research | closes the recorded tied misses structurally |

Lean total for stages 1-4b ≈25-35k, against ≈1k identified deletions. **R0 and stage 4a.** Init coherence is first in R0's
checker order (`docs/todo.md` R0) but is one of six blocker families each necessary for any coefficient to certify
(`findings_log.md` 2026-12-10: desideratum coverage, init coherence, propagation share, update attained / rank /
structure); 4a is necessary, not sufficient. A narrow option meets R0's ask sooner: a core `coherent_reads` over the
existing `Support.lean` parity domain with block characters and an OPEN (not CLT) default, on the fragment the eight
certificate models use (≈1k + ≈3k, inf). The full κ calculus is justified by single-source and safety, not by R0 alone.
**Gate.** Stage 0, then stage 1 on six kinds (linear, norm, attend, route, delta_rule, act) with "derived = shipped" on
their derivation goldens, before committing to the rest. **Stop rule for 4a:** if conditional read-disjointness and the
overlap-exponent lemma (§2.2 (b), (f)) are not proved by the time the narrow option ships, coherence stays at ≈600 derived
lines and 4a is not worth its Lean. **Intentional behaviour changes** (reviewed golden updates, never silent): `base_counts`
on ≈40 more kinds locates crossovers (derivation goldens, stage 1); dtype-aware floors and `KeyRestriction.empty` change
zero analysis in fp16 and after keymasks (stage 3); E6 / E8 change act and attend unit constants (execution golden, stage
0, Windows machine); Lipschitz without an `nrm` summary is up to 2× looser (stage 6).

## 7. Obstructions (candid)

1. **Unproved pieces the coherence verdicts rest on**: conditional read-disjointness (without it route / attend verdicts
   fall to coherent: sound, useless) and exponent-valued overlap counting over symbolic extents (the representative-extent
   shortcut is falsified by blocks ∝ √T). Without both, coherence derives ≈600 lines, not ≈800.
2. **Reuse**: tied / re-read parameters need a Stein / Z-dot transfer (Tier 1); until then OPEN. Both recorded misses live here.
3. **Limit vs finite N**: the evaluator certifies the assumed law's constant; the network's finite-N value differs by
   stated A1 / A2 terms that the calculus quantifies but does not bound. Likewise the coherence domain has two views
   (exact finite-N support vs the leading-order pruned view), and each consumer must say which it reads.
4. **Non-Gaussian laws**: uniform / orthogonal / pretrained init (Tier 0 only, `Opaque` for the law domain); kurtosis;
   dropout before a norm (a Bernoulli mixture, not one of the three evaluators).
5. **Selection and order statistics**: ties at N^{-1/2}, capacity drop (cross-token control flow), growing k/N.
6. **Recurrences with growing memory / extent** (Mamba, delta rule, scan cumsum): widen to coherent / `Opaque`.
7. **Not low-dimensional Gaussian functionals**: sinkhorn's n²-dim iterate, pool's Wishart chain, spectral steps (stated
   Marchenko-Pastur limit at best); optimizer polar / Newton-Schulz steps are outside the term language (out of scope).
8. **Fixed-size groups** (qk-norm head_dim, MLA latent, GroupNorm groups): the scale mixture never concentrates; an O(1)
   constant error until the outer E_τ integral is built (≈10× cost).
9. **Faithfulness**: the trust root moves to the frontend matcher and `executes_as` kernels; sampled differential tests
   cover them (E10 shows a kernel difference the engine already misses), so "kernel = term on the tested set" is a premise.
10. **Rounding**: kernel summation order, fp8 staircases and flush-to-zero are outside a real-valued term.
11. **Data facts**: the position Gram, `INDEPENDENT_DATA`, alignment after step 0 (step-indexed, previous round F9) stay stated.
12. **Several domains, not one**: invariance has no probabilistic content; one program, several lattices.
