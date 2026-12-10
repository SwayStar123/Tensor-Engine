# Can one exponent theorem derive the 44 primitive rules? (2026-12-10, read-only research)

Inputs here: `audit_A.md`, `audit_B.md` (classification), `master_theorem_scope.md`, `census.md`, `worked_derivations.md`,
`adversary.md`, `theorem_1.md`, `theorem_2.md` (two independent statement attempts), `referee_adversarial.md`,
`referee_cold.md` (their MUST-FIX items are applied). Nothing was run. "(inf)" = inference.

**Notation.** e: exponent in width N of a tensor's RMS entry size; σ: init-std exponent; fi, fo: size exponents of a
matrix's input / output axes; s_a: of axis a. MT: the Tensor Programs Master Theorems (TP1–TP4b; Lean coverage in
`docs/formalization.md` "L4 — Master Theorem coverage"). Instructions: `MM(W,x)` = Wx, `MMᵀ` = Wᵀg; `Co(φ)` coordinatewise,
φ Lipschitz or pseudo-Lipschitz of degree p (PL_p); `Mo(ψ;a)` = (1/n_a)Σ_a ψ (Moment), `Sum_a` unnormalised; `Li(P)` a
fixed linear map (permute, copy, gather, window, cumsum, rotation). Z-dot (Stein) part: the part of Wᵀg due to g
depending on Wx (TP's Ż), coefficient E ∂g/∂(Wx). Gram entry γ(x,y): exponent of |⟨x,y⟩|/dim; "aligned" (LLN): γ = e_x +
e_y; "orthogonal" (CLT): cross terms vanish in expectation. m4 / hc_p: entry fourth-moment / order-p moment-equivalence
constants a certificate carries (`Cert.law`). P_eff: effective count of independent positions × batch in a gradient
sum. AbsInt: the Lean composition theorem `absint_of_kinds` (`formal/TensorEngine/AbsInt/Obligation.lean:22`) proves a
graph's certificates (`Cert`: exponent, explicit lo/hi, threshold N0, law) sound given one `KindSound` obligation per op
kind; 50 are proved, 64 open, "in prose, none local", each naming a fact no certificate carries
(`formalization.md:2369-2371`). R0: todo's certified-derivations route; R3: the TP Master Theorems in Lean.

## 0. Verdict

1. **As posed (derive every rule from the MT), it does not pay.** Both theorem attempts found this independently. The
   MT contributes nothing to the upper-bound (stability) exponents: those are finite-N and elementary (Gaussian
   conditioning, Minkowski, Cauchy–Schwarz, Jensen), and must hold at polynomially different axis sizes, where with
   transposes the MT's deterministic-limit form fails (`formalization.md:1063`: at (N, N²) "the average is exactly
   N(0, 1)"; exponent bounds survive). The MT is needed only for lower bounds (Θ, nondegeneracy, limit constants,
   Z-dot), and only on proportional-axis programs.
2. **A smaller upper-bound calculus is true** (a "tropical ket" domain: TP-decomposition exponents plus a Gram table)
   and reproduces linear, RMSNorm and fixed-key attention (§3). But it is not the shape AbsInt consumes (`Cert` /
   `KindSound` need explicit constants and two-sided bounds); the 15 easy kinds already have proved obligations, so
   re-deriving them certifies nothing new; and the 64 open obligations are blocked on facts instruction lemmas do not
   supply ("a norm carries no law, so mul after a pre-norm is UNKNOWN", `formalization.md:2400`).
3. **The savings are small where the cost is.** Exponent rule text is ~5.5% of per-primitive Python (≈1.1k of 19.9k
   lines; census §4); structural hooks a typed decomposition yields add ~7.5%; the other ~87% (first-step constants,
   execution, coherence / copies, Lipschitz, key restrictions, premises) has no exponent theorem behind it. ~27k
   per-primitive Lean lines are rule-specific (inf). The easy kinds are covered; the hard ones (route, growing-key
   softmax, depth ops, recurrences) need new maths.
4. **What it demonstrably buys is diagnostic.** Two recorded open engine misses are exactly what its Dot and Gram rows
   predict: the tied WᵀW h miss (`findings_log.md:167-168`: derives fx^-1/2, executes slope −0.01; "its Z-dot part, f/d
   of the CLT part, grows when f and d grow along different axes") and lineage growth 0.45 vs 0
   (`tests/known_misses.py:352`: shared-weight copies have E[T_c T_c'] > 0). One mis-framing, no other new bug: init
   coherence is decided in Python and its CLT default where a correlation is missed is "the smaller, unsafe one"
   (`findings_log.md:47-53`), not conservative.

## 1. Classification of the 44 kinds

Classes (audits): C0 MatMul / coordinatewise / LinComb; C1 also a Moment or scalar-parameter map; C2 fixed fan-in
multi-coordinate; C3 growing fan-in, not a Moment; C4 discontinuous / non-PL; C5 not a width computation.
Coverage: **U** forward and backward derivable as sound upper bounds with no input beyond the class hypotheses (the
trained-delta Gram input every parameterised kind needs after step 0 is not counted); **I** needs a named input; **FA**
fixed arity only, the growth regime is new maths; **Dp** per-block part covered, depth law not; **X** not covered. Where
sources disagreed the more conservative bucket was taken.

| kind | class | decomposition (width n) | cov | named input / gap |
|---|---|---|---|---|
| linear | C0 | MM, MMᵀ; update = outer product | I | trained alignment; P_eff; Dot term when fo, fi grow differently (F1) |
| bias | C0 | LinComb x+b | U | |
| act | C0 (C4: relu', exp, 1/x) | Co φ | I | φ profile; range for exp / log / 1/x |
| norm | C1 | m=Mo(x²); Co x·g/√(m+ε) | I | radial share; lower tail of m |
| add | C0 | LinComb | U | |
| gain | C0 | Co(x,w) | U | product-change moments for delta |
| lerp | C0 | Co(a,b,w) | U | as gain |
| offset | C0 | LinComb with constant | U | |
| mul | C0 | Co a·b | I | m4 / delocalisation; no law after a pre-norm (SwiGLU) |
| scale | C0 | scalar·vector | U | |
| rope | C2 | orthogonal Li | U | |
| stream | C5 | identity | U | depth content in solver |
| reshape | C5 | permutation / regroup | U | |
| expand | C2 | copy Li; backward sums copies | I | copy Gram |
| concat | C2 | class-indicator Co | I | step scaling exact only at k=2 or full-size parts (`formalization.md:2385`) |
| contract | C1/C2 | Mo(q∘k)·factor | I | init coherence; trained alignment |
| softmax | C2 | Co of T scalars | FA | SPREAD_ATTENTION; growing T |
| attend | C2 | Σ_s p_s v_s | FA | value kernel β; growing T |
| residual | C5 | LinComb over L blocks | Dp | |
| dropout | C4 (fresh factor) | Co(x, iid mask) | FA | fixed rate only |
| delta_rule | C1 | unrolled Mo + LinComb | FA | growing memory |
| shortconv | C2 | K tap Co | FA | growing K |
| mix | C1/C2 | Mo_i(w_i x_i) | I | init coherence (Python, no premise) |
| sinkhorn | C2/C3 | exp, alternating row / col Mo | FA | BOUNDED_LOGITS; growing rows |
| hyper_residual | C2+C5 | fixed-stream LinComb + write | Dp | |
| grouped | C0 | G MatMuls | I | member-sum backward over growing G |
| route | C4 | top-k, normalised weights, sum | X | order statistics; ties at N^-1/2 |
| pool | C2 | softmax over r slots, bilinear | FA | spread; bias share |
| keymask | C5/C4 | fixed mask, or top-k | I | visible counts are counts, not degrees; top-k mode X |
| sink_softmax | C2 | softmax with scalar sink | FA | bounded sink logit |
| stop_gradient | C5 | identity, backward cut | U | |
| depth_stack | C5 | identity at first entry | U | |
| depth_push | C5 | concat entry; depth sum | Dp | |
| depth_read | C5+C1 | softmax over depth of Mo logits | Dp | |
| spatial_pool | C2 | fixed avg / PL max | U | |
| spatial_transform | C2 | fixed gather; pad constant | U | |
| unfold | C2 | fixed window gather | U | |
| position_reduce | C5/C2 | sum over positions | I | INDEPENDENT_POSITIONS; coherence Python-decided |
| feature_reduce | C1 | Mo over features | I | coherence Python-decided; aligned change |
| feature_softmax | C1 (C3 joint) | softmax over N | FA | joint growth uncovered (measured −0.49) |
| zero | C0 | ×0 | U | exact zero is a hook |
| score_bias | C2 | fixed gather of table | I | parameter gradient: copy-gradient correlation |
| scan | C2 | fixed triangular map / product | FA | growing extent: ~n^1/2 off (`scan.py:35-37`) |
| stream_map | C5 | N(x+f(x)) | Dp | TRANSPORT |

Counts: U 15, I 13, FA 10, Dp 5, X 1. The U kinds are identities, fixed maps and LinCombs, where hand rules are already
trivial. Independent regime counts: adversary 19 covered / 16 given inputs / 9 not; theorem_2 25 / 13 FA / 5 Dp / 1.
Beyond exponents: every shipped claim is a second-moment identity with an orthogonality hypothesis
(`claims/elementwise.py:809-833`, `claims/attention.py:40-73`, `claims/norm.py:80-111`), so a sound calculus must track
Gram degrees, not scales only. The rules encode, most frequent first: LLN/CLT alignment, non-cancellation, input regimes,
product-change moments, deterministic buffers, ε floors, and counts that are not degrees (visible keys, k/N, P_eff). A
kind overrides 20–49 `Primitive` hooks, ~1–11 of which carry exponents.

## 2. The theorem (merged from theorem_1 / theorem_2; referee corrections applied)

**Class 𝒫.** Independent Gaussian weights and initial vectors N(0, s²N^{2σ}); fresh non-Gaussian factors only
multiplicatively (dropout). T steps, depth L, instruction count K fixed. Instructions: `MM`, `MMᵀ` (any use pattern);
`Co` Lipschitz, read through the monotone envelope of its profile (order at 0, growth at ∞, φ(0) ≠ 0), PL_p only where
its inputs' hc_p is certified (K compositions need order-p^K hypercontractivity); `Mo`, `Sum`, `Li`; fixed-arity blocks
(fixed keys, taps, streams) as `Co` on stride-split vectors (no new instruction); SGD, entrywise Adam (ε > 0), Muon.
Excluded: nonlinear maps over a growing set (softmax over growing keys, top-k, max, growing Sinkhorn rows), growing
depth / batch / duration, ε = 0, non-Gaussian init under reuse (G10).

**Abstract value ("tropical ket")**, the exponent shadow of TP's Ẑ + Σ_k c_k Z^{v_k}: per tensor e⁺, e⁻ (upper / lower),
mean-part exponent ν_a per axis, coherent components with coefficient exponents, draw set (`Cert.deps`), m4 / hc_p;
plus a Gram table γ (−∞ for independent centred pairs, ≤ e_x + e_y, aligned only where certified). Through `Co` on
conditionally Gaussian pairs, Mehler gives γ_out = e_out + k(γ_in − e_a − e_b), k the first Hermite order with a nonzero
coefficient (parity: k odd for odd φ). Delocalisation is required: a = b = √n·e₁ have rms 1 but rms(a∘b) = √n.

**Transfer (non-trivial rows).** `MM`, W fresh to x: exactly σ + fi/2 + e_x. `MM` on an input built through Wᵀ:
σ + fi/2 + (fi−fo)⁺/2 + e_x, the operator-norm bound = the shipped `PROPAGATION_SPLIT` (`claims/trained_rules.py:136`),
not new. `MMᵀ(W,g)`: fresh part σ + fo/2 + e_g; total with the Dot part ≤ σ + fo/2 + (fo−fi)⁺/2 + e_g (the Lean
operator-norm bound is on an event, not in expectation). `Mo(signed ψ)`: ν if E ψ ≠ 0 certified; e_ψ − s_a/2 only if
entries are independent given the past and carry no shared non-concentrated scale (x = r·g with a random shared r
defeats it); else e_ψ. `Sum_a`: coherent +s_a, independent centred +s_a/2. Lipschitz `Co` change: min(Lipschitz, range)
= the shipped `Saturate`.

**Theorem U (stability).** Π ∈ 𝒫, draw-independence records hold, ε > 0 at every divisor and Adam denominator, T, L, K
fixed ⇒ every activation, T-step change, VJP, parameter gradient and update has E ms ≤ C N^{2e⁺} for N ≥ N0, C and N0
explicit from the Lipschitz / hc constants. To plug into `absint_of_kinds` each lemma must emit AbsInt's
explicit-constant certificates, two-sided wherever today's obligations are (a one-sided Tier U would drop every `lo`).

**Theorem L (maximality).** E ms ≥ c N^{2e⁻} given per-node nondegeneracy: (a) no leading-coefficient cancellation;
(b) φ' ≠ 0 with positive probability; (c) each Gram entry read as aligned is nonzero at that step; (d) rank stability
of the conditioning constraints; (e) a lower tail for each divisor Moment. Markov gives O_P from U; Paley–Zygmund gives Θ
with positive probability from L. In finite-N E ms a CLT-level quantity (independent q·k scores) is exact by the
orthogonal `Mo` row; only Θ in probability / almost surely needs a fluctuation theorem.

**Theorem B (the only place the MT enters).** On regular programs rms(x)/N^{e_x} → √E(Z̃^x)² a.s., so e_x is exact iff
the rescaled limit ket is nonzero. Regular: every axis proportional to N; multipliers c_j(N)N^{a_j} with c_j → c_j⁰ ≠ 0;
every rescaled Nonlin in a Lean-covered class; every rescaled scalar converges a.s. Proof: rescale into
`master_initial_ae`, `netsor_general_master_as`, `netsor_moment_master_complete`, `netsor_zdot_identification`
(unverified that one Lean theorem carries transposes, Moment feedback, Gaussian initial vectors and random scalars
together). It discharges L(c) and the constants on the proportional ray only; it fails at CLT-level scalars later
amplified (SP scores at 1/√d).

**Alignment.** At proportional axes and a given step t, LLN vs CLT is whether a computed limit kernel vanishes, decided
modulo one genericity premise on the base constants (the engine's `EXACT_CANCELLATION`) and the data Gram. Kernels are
step-indexed: in causal attention the limit scores "are still 0 after one SGD step and nonzero after two"
(`formalization.md:1873`). So the steady reading (`TRAINED_ALIGNMENT`) is not a theorem output.

**Optimizers.** SGD: entry lr + e_g + e_x + {P, P/2}, degree 1 in the gradient; action +fi aligned, +fi/2 not. Adam /
sign: entry ≤ lr + min(0, grad − e_ε) from |m|/(√v+ε) ≤ min(C, |m|/ε), C = C(β1, β2, T) finite for β2 > 0 or β1 = 0
(`adam_step_bound`, `findings_log.md:19`); "ε tracks what it is added to" is this tropical min, consistent with
`tp4b.md:93` Remark 2.2.6; ε → 0 is a diagonal limit (`adam_eps0_two_step_counterexample`). Muon: lr + (fi−fo)/2 + e_y, a
deterministic operator-norm bound given the Newton–Schulz band. Not covered: P_eff, weight decay, batch, duration,
depth.

**Weakest points.** (1) Blindness to leading-order coefficient cancellation (WᵀWx/(s²fo) − x; ruling it out is identity
testing of Gaussian-integral coefficients, open). (2) Theorem B's scalar convergence fails at CLT-level scalars. (3)
Ill-conditioned constraint Grams may amplify Dot coefficients (no counterexample found).

## 3. Worked derivations

**Linear y = kWx.** Forward σ + fi/2 + x + k = `LINEAR_INIT_FORWARD`; the built term is `PROPAGATION_SPLIT`'s. Readout:
the built term forces σ ≤ −fi − dz − k, no special case (agrees with the unembedding row, `tp5.md:125`). Zero-init
delta lr + {fi, fi/2} + x + k = `UpdateGains`, with LLN derived for the same-sample update (⟨x|x⟩ > 0); Muon gain
(fi−fo)/2 agrees. Backward fresh part σ + fo/2 + g + k = `LINEAR_BACKWARD_RANDOM`. When fo and fi grow at different
rates the honest Dot bound is the operator norm; the shipped CLT reading rests on `RANDOM_BACKWARD_INDEPENDENCE` /
`TRAINED_...` (`assumptions.py:726-760`: "a fan ratio growing with width has only the operator-norm upper bound"), and
it misses at init for tied reuse (F1); the Dot row names the cause. **Agree; explains one recorded miss.**

**RMSNorm y = g∘x/√(m+ε), m = Mo(x²).** Forward ms(y) = g²m/(m+ε) pathwise: exponent g + min(0, x − e_ε/2), whose m ≫ ε
branch is `RMS_NORM_OUTPUT`. Past the crossover the engine leaves coefficients undetermined by design (`norm.py:131-139`)
and already records the attenuation exponent ½·min(a, 0) as a non-binding diagnostic (`parameterization.py:91-100`,
`PastCrossover.limit`): the calculus adds nothing there. Delta `Saturate(gain + dx − x, gain)` derived. Backward
g + gain − max(x, e_ε/2) needs a lower tail of m (E 1/(m+ε) ≲ 1/max(m, ε)): true for conditionally Gaussian growing
groups, open for deep stacks. Θ needs radial share < 1, a Gram fact the calculus derives at init where the engine
states `BOUNDED_RADIAL_SHARE`, except the pre-norm final norm (open, slope ≈ −1/4, `claims/norm.py:104-108`). Fixed groups
(qk-norm) do not concentrate: degree-0 homogeneity still gives the forward exponent, the constants need the fixed-dof
law, which the engine refuses rather than guesses. **Agree.**

**Softmax attention (contract → softmax → attend), d grows, T and H fixed: exactly NETSOR⊤+.** contract: E s² =
k²d·ms_q·ms_k gives k + d/2 + a + b = `CONTRACT_INIT_FORWARD` (exact in E ms); a shared input (q = k) gives +d through
the Gram table (`CONTRACT_SELF_DIAGONAL`); once ⟨dq|k⟩ is aligned the change is Θ(1) at k = −d, the 1/d scale
(`tp5.md:46`), which under SGD holds from step 2, one step late (`formalization.md:1873`). softmax (fixed T): Lipschitz,
e_p ≤ −t, change ≤ Δs − t; a uniform −t and Θ need the score range `SPREAD_ATTENTION`; the calculus saturates at
min(1, p·Δs) where the engine refuses unbounded Δs. attend: E o² = (Σp)²m² + Σp²s² gives a mean term (value Gram β, an
input) plus noise v − t/2 = `ATTEND_MEAN_PLUS_NOISE`; backward as shipped. Not derived: growing T (log factors:
ms ≥ H_T/T², `formalization.md:2386`); fixed head_dim with heads growing (CompleteP imposes a 1/N score factor,
`tests/references.py:196-204`; the calculus has no Moment source for it); exp tails. **Agree at fixed T.**

## 4. Disagreements and recorded misses the calculus speaks to (nothing run)

| # | where | shipped | calculus | verdict |
|---|---|---|---|---|
| F1 | tied WᵀW h, f and d along different axes | CLT under `RANDOM_BACKWARD_INDEPENDENCE` | Dot part f/d of CLT; op-norm bound | recorded open miss (`findings_log.md:167-168`); explained |
| F2 | one weight along an axis its input carries | independent lineage: 0 | Gram: E[T_c T_c'] = σ⁴E[(x_c·x_c')²] > 0 | recorded miss 0.45 vs 0 (`known_misses.py:352`); explained |
| F3 | init coherence: contract, mix, feature_reduce, position_reduce | Python `coherent_reads`; unsafe CLT default when absent | Gram table decides at init | uncertified decision, not conservative (`findings_log.md:47-53`) |
| F4 | softmax unbounded change | refusal | min(1, p·Δs) | engine conservative |
| F5 | attend / contract backward | Cauchy–Schwarz upper; init reads dS independent of keys | exact at fixed T | independence reading misses once T_eff > D (`rule_findings_open.md:24-27`) |
| F6 | fixed head_dim, heads grow | engine's reading | no 1/d source | recorded paper disagreement |
| F7 | feature_softmax along width | exponent 0 | n^-1/2 logits | known miss (−0.49; todo O30) |
| F8 | Muon `Structure.FLAT` | flat spectrum | non-flat tier | known (`tp_calculator.md:44-45`) |
| F9 | step-1 vs steady alignment | steady | step-indexed | theorem cannot give the steady reading |
| F10 | scan cumsum, growing features | aligned Θ(1) | — | engine refuses; a generic Li rule would be ~n^1/2 high |

Not reached: delta_rule W_out (0 vs −0.6), the normalised stream's final-norm gain Stein term, depth α = 1/2.

## 5. Deletion and reduction

| artefact | today | with the calculus | confidence |
|---|---|---|---|
| rule sets of the 15 U kinds | small identities | generated | high, but trivial |
| rule sets of the 13 I kinds (fwd / bwd / delta) | ≈150 rule hits | generated given named inputs; act's per-φ claims → profile data | medium |
| linear's update gains, routing, lookup, tying | ≈60 of 118 lines | stay | high |
| FA / Dp / X kinds | ≈300 hits | only the fixed-arity part | low |
| AbsInt `KindSound`, 50 proved | per kind | re-proved as instances; no new coverage | medium |
| AbsInt, 64 open | blocked on named facts | still blocked until laws propagate through norm and Adam | high |
| RuleCheck glue + AbsInt kinds (≈27k lines, inf) | per kind | reduced only for covered kinds | low-medium |
| claim moment-identity proofs (≈16k) | per kind | stay | high |
| `Rules/Gen.lean` in the certificate trusted base (895 lines) | rule expressions | decomposition table + one theorem | medium |
| R0 decided-unchecked facts | Python | init coherence / parity as Gram decisions; rest stays | medium |
| structural hooks (`rescaling`, `carried`, `axis_links`, zero hooks, `index_map`; ≈1.5k lines) | per kind | derivable from a typed decomposition, no theorem needed | medium |

Stays: conformance of the shipped code path (it also guards decomposition faithfulness), plants, torch differential
tests, `first_step` and unit-scaling constants, finite-width effects, execution, Lipschitz, key restrictions, every
depth / batch / duration rule, route. A new op still needs ~30 non-exponent hooks; a C0–C2 op gets only its exponent
rule (and, after plan item 3, its obligation) from its decomposition.

## 6. Obstructions, ranked

1. Nondegeneracy / cancellation: a max-plus calculus is blind to coefficient zeros; Θ is per node and per step.
2. Zero-limit quantities decided by N^-1/2 fluctuations: μP logits, per-head scores, route ties.
3. Extreme values, order statistics, logs: route's −1 + σ/√(2 ln N), causal H_T/T², head maxima, exp tails (a Θ̃
   domain).
4. Non-TP axes: depth, batch, duration, positions growing with width.
5. The finite-width layer: crossovers, floors, unit constants.
6. No law propagates through norm or Adam: blocks mul after a pre-norm and most of the 64 open obligations.
7. Non-entrywise optimizers beyond Muon (Shampoo, SOAP, grafts).
8. Recurrences with growing memory, extent or taps.
9. G10 reuse under non-Gaussian entries; pretrained inits.

## 7. Recommended plan

Do not build "rules from the Master Theorem". Use the calculus first as a cheap oracle; build the domain only if the
oracle pays.

1. **R0 as planned:** port `provenance.coherent_reads` into the core (`findings_log.md:47-53`). Independent of this
   research; do not wait for it.
2. **Oracle on recorded misses (now, before the release; one Sonnet derivation task plus one Boat run).** Derive F1's
   tied WᵀW h exponent from the Dot row and F2's lineage growth from the copy Gram; compare with the measured −0.01 and
   0.45. Acceptance: both match within each miss's calibrated band, and a negative control (untied W, distinct weights)
   predicts and executes the shipped exponent. If they match, they become engine rule fixes by the normal path (a
   findings entry, `known_misses.py` shrinks).
3. **A Gram/ket decider, only if item 2 pays (after the release; ≥ 2 leads).** Prerequisite: a law (hc_p / m4) that
   propagates through norm and Adam (open). Then extend `Cert` with ν and Gram entries, and write ~10 explicit-constant
   two-sided instruction lemmas in AbsInt's shape, re-proving the 15 U kinds as instances. Acceptance: generated rule
   sets equal `Gen.lean` on every derivation-grid graph (`tp/compare.py` harness, `tests/test_tp_primitives.py`) with
   behaviour goldens unchanged. Its init-coherence decider could later replace the ported Python verdicts by a sound one.
4. **Theorem B on the proportional ray as R3's first engine consumer (after the release; research plus 1 lead).** First
   check that one MT theorem carries transposes, Moment feedback, Gaussian initial vectors and random scalars together.
   Output: step-indexed nondegeneracy certificates (today no AbsInt / Core / Rules file imports MT Lean).
5. **Not through this route:** growing-key softmax, route, depth, batch, duration (new maths); Θ beyond structural
   certificates (genericity stays one stated premise).

Payoff, candidly: item 2 is cheap and may close two recorded misses before the release. Items 3–4 are research-grade,
unify rather than delete, and touch neither ~87% of per-primitive Python nor the release blockers (R1, R9, the route and
feature_softmax misses). Item 4 is still the only route by which R3's MT work feeds coefficients.
