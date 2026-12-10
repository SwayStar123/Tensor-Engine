# Adversary: where one degree / tropical calculus over Tensor Programs breaks

Read-only pass. Evidence: CLAUDE.md, docs/formalization.md (L4 coverage, AbsInt), docs/findings.md,
docs/research/{tp_calculator,rule_findings_open,tp_reference_report,attention_prefix_bound,feature_softmax_joint_growth,
generality_audit}.md, tests/known_misses.py, docs/todo.md, primitive modules, tp/series.py. Paper statements are quoted
only where docs/papers has them (one quote below); other Master Theorem statements are cited as transcribed in
docs/formalization.md (not re-checked against docs/papers). Items marked (inference) are mine, unverified by any run.

## 0. Verdict

A decomposition-level calculus is sound for the part of the engine that is already "linear maps and coordinatewise
maps of Gaussian vectors at proportional widths, SGD or entrywise Adam, fixed t, nondegenerate". That is roughly
the muP derivation recipe itself. It breaks, or silently becomes "an upper bound under a stated input", on every
feature that makes the engine more than muP: extreme-value / order-statistic quantities, ties decided by r^-1/2
fluctuations, non-proportional axes (heads, experts, depth, batch, duration), steady-state versus step-t alignment,
finite-width crossovers, and optimizers that are matrix functions. The theorem can still be useful if it is stated as
"sound upper-bound calculus plus an explicit list of nondegeneracy / fluctuation / extreme-value inputs", not as a
generator of the shipped rules. Several shipped rules already ARE such upper bounds with stated inputs; what the
theorem would add is mechanical derivation and one proof, not new coverage.

The one paper quote available (docs/papers/tp3.md:104, `assm:MasterTheoremSmoothness` [A:88]): "(1) a function
phi(;-) ... with only parameter arguments used in Moment is continuous in those arguments; (2) any other phi(-;-) ...
used in Nonlin+ or Moment is pseudo-Lipschitz in all arguments (inputs and parameters)." Everything below that is
non-PL, n-dependent or not an average of a PL function of a bounded number of coordinates is outside the theorem.

Meta-point: the "TP calculator already hit it" evidence is weaker than it looks. `tensor_engine/tp/__init__.py:1-3`
says it "shares code with the engine (`provenance`, `onset`, claims, `parameterization.rule_for`): where it does, a
comparison is a consistency check of two engine paths, not an independent reference". It is a Monte Carlo particle
series (`tp/series.py:5-9`), not a symbolic calculus, at virtual width 32-64, 3 steps, SGD / Adam entrywise / Muon only
(`calculus.py:1588-1590`: "only Adam's entrywise update is in the limit"), width axis only
(`tp_reference_report.md:90-91`). A symbolic theorem has no such numerical backstop.

## 1. Obstructions, ranked by how much they limit the idea

### O-1. Cancellation and nondegeneracy: tropical magnitudes cannot see zeros (most limiting)
- Why: a degree calculus is max-plus over magnitudes. A TP limit equal to 0 gives an upper bound, not Theta. Every
  place the engine reads "Theta" it needs a certificate that a sum of terms does not cancel.
- Primitives: contract, attend, softmax, sink_softmax, pool, norm (mean subtraction, radial share), sinkhorn (column
  cancellation), hyper_residual / mix / stream_map (copy exchangeability), delta_rule (signed uses), position_reduce,
  grouped, every zero-init parameter (onset.py:1-20: "a sum of structurally nonzero terms is nonzero (analyticity makes
  exact cancellation non-generic)" is a stated assumption, `EXACT_CANCELLATION`).
- Evidence it bites: known_misses.py:330-336 "cancelling scan: ratios zero to float64 rounding against 17/12", the
  signed uses summing to 2/T; hyper_residual head pre-gate step-1 gradient: "its r^-1/2 order cancels (copy
  exchangeability)" (known_misses.py:672-678); tp_reference_report F3: 242 nondegeneracy rows open, the training-built
  means "not certified (a joint law through softmax, norm and sigmoid; no low-dimensional quadrature)"
  (tp_calculator.md:17-21); sink first-step gaps "mostly its population part" (known_misses.py:417-432).
- Verdict: a stated input the theorem must take (E[psi'] != 0 style conditions, Z-dot nonvanishing), per op and per
  composition. Deriving them needs joint laws through the nonlinearities: new maths per composition (the calculator
  cannot decide them either). Who decides LLN vs CLT: in TP it is whether Z-dot is nonzero, which is structural for
  fixed programs but data/loss-dependent for training (nonvanishing derivative expectations), so
  `Assumptions.update_alignment` / `gradient_scale` stay premises; the theorem would name them, not remove them.
- TP calculator hit: yes (F3, `Resolution.told`).

### O-2. Zero-limit moments whose r^-1/2 fluctuation is what matters
- Why: Master Theorem gives only the LLN limit; at a zero limit the object of interest is the CLT term. The
  fluctuation theory is partial: tp_calculator.md:83-104 lists as proved only first-layer iid-row statistics,
  fixed-depth single-input MLP hidden statistics, fresh readouts; open: singular kernels with non-smooth maps,
  one SGD step, centered transpose statistics, growing-output moments ("the engine keeps their CLT term since findings
  2026-10-25; unproved").
- Primitives: route at init (all scores tie to leading order; `route.limit` docstring: ties "are separated by their
  r^-1/2 fluctuation", route.py:722-728), feature_softmax routers, softmax / attend at init (mu-P logits are 1/d scaled,
  zero in the limit), per-head scores over growing heads, linear readouts (head logits), contract of independent
  operands, delta_rule's CLT score sums (`UNCORRELATED_SCORES`), norm of a zero-mean input.
- Verdict: new maths (an order-r^-1/2 Master Theorem). A degree calculus must carry two scales per tensor (limit and
  fluctuation) and a rule for which decides selection / ranking. The engine encodes this as parity bookkeeping
  (series.py:21-26) and onset; a theorem would need that machinery inside it.
- TP calculator hit: yes, partially (fluctuation kept only for exactly-zero LLN moments, series.py:13-16).

### O-3. Extreme values, order statistics, logs: not averages of PL functions
- Why: the Master Theorem controls (1/n) sum psi(coordinates). Top-k of N with k fixed, max over heads, the largest
  softmax weight, a sink logit of size ln N, Adam eps relative to the SMALLEST gradient (`solve.size_eps`,
  findings.md:108-109) are extremes, not moments. They carry factors below any power of N and polylog factors a
  monomial exponent cannot hold.
- Primitives: route (SPREAD_MEMBERS / order-statistic e^{sigma E max_N}), feature_softmax over growing N,
  softmax / attend over growing keys, sink_softmax (dominant sink), keymask topk, sinkhorn with sharpening logits,
  depth_read past n ~ width, any max pool (spatial_pool: "max pooling over a non-finite entry has no limit selection").
- Evidence: todo O1 / known_misses.py:242-262 (route weights: Adam -0.52 vs -1 = -1 + sigma/sqrt(2 ln N); routed forward
  -0.52 vs -1; every expert gradient shifts alike); feature_softmax_joint_growth.md:127-135 (effective exponent
  +sigma/sqrt(2 ln N), "0.5 at N = 8 and 0.3 at N = 256"); formalization.md:2386 (AbsInt: "causal softmax over
  growing keys has ms >= H_T/T^2, a log above the rule's T^-2, so no certificate of polynomial scale holds (the exponent
  is right)"); findings.md:68-69 ("maxima over heads grow polylogarithmically").
- Verdict: new maths, plus a change of the calculus' value domain: exponents with a log slack (Theta-tilde), or a
  separate "spread" input. The shipped engine already takes `SPREAD_MEMBERS` / `SPREAD_ATTENTION` as stated inputs
  and still misses its own conformance by 0.3-0.5 in exponent. A theorem taking them as inputs inherits those misses.
- TP calculator hit: no ("no limit test covers a softmax over a width-growing N", feature_softmax_joint_growth.md:143).
  The calculator runs fixed N.

### O-4. Axes TP does not model, and unbalanced rays
- Depth: TP is width-first. The engine's depth rules (alpha in [1/2, 1], Q(L)^-1/2 law, depth_read / push / stack,
  hyper_residual) rest on premises with known counterexamples: findings.md:15-22 ("It rests on the depth-free stream
  makeup, an unproved premise with a known counterexample class"; "g < 0 while rho_T <= 1"). attention_prefix_bound.md:7-12:
  "No depth-independent all-prefix bound at finite width ... a martingale whose LIL fluctuations are unbounded ...
  invisible at L <= 128" (external, unverified). So depth exponents depend on an order of limits plus a martingale
  argument, not on TP. Lean has `DepthRay` (formalization.md:2107) for specific two-matrix blocks only.
- Batch and duration: `sde.py` is an SDE layer; findings.md:10: "The duration power gamma_D is not graph-determined ...
  the engine takes gamma_D as an assertion and leaves it undetermined without one". TP has no batch / duration
  axis ("Open: batch > 1", formalization.md:2748). Zero of the 44 kinds' batch / duration rules can come from a TP
  theorem; they come from per-op exposure (route's k/N) and optimizer clocks (`MemoryClass`).
- Unbalanced growth with transposes: formalization.md:1063: "with transposes no coupling helps: at (N, N^2) the
  average is exactly N(0, 1) (CE 21), so the unbalanced statement is false in probability under every coupling."
  The engine's rays (`Graph.along`, solve's sampled directions) mix heads / experts / groups / width at different
  exponents, and the backward pass uses transposes. So a TP-based derivation is only licensed on proportional or
  balanced schedules, i.e. it excludes exactly the multi-axis rays the engine claims.
- Positions growing with width (seq ~ n): tp/program.py:645 refuses "input has a width-growing dim";
  tp_calculator.md:27 lists "inputs with a growing dim" as out of reach; known_misses.py:306-318 "recurrence tied
  sequence caps" -0.64 and -1.11, cause "undiagnosed".
- Verdict: depth: new maths or stated premise; batch / duration: a separate non-TP layer; unbalanced rays: the theorem
  must restrict to balanced boxes (G6 / G9 gaps).
- TP calculator hit: yes ("Width only", tp_reference_report.md:90-91; DMFT parked, tp_calculator.md:172-177).

### O-5. Finite-width crossover layer
- The engine's outputs include crossovers, floors, `Rise` factors and base-count terms (`crossover.py:1-5`:
  "where a claim's dropped term, dominated along an axis only because a count fixed along it ... exceeds 1, still
  outweighs the leading term at the base build"), coverage 1-(1-q)^P, Adam eps regimes, lifted rank crossings
  (tp_calculator.md:53-81). `UNIT_CROSSOVER_CONSTANT` (crossover.py:25-30) reads constants at 1.
- A limit theorem is silent on all of them; they depend on constants and on base sizes, so they are formal parameters
  the calculus must carry beside exponents (exponents plus an ordering of limits). Not TP; not provable as limits.
- Eps: sign-regime Adam is non-PL (sign) with atoms at exactly-zero gradient entries; eps-dominated is SGD-like; the
  crossover (eps ~ |g|) needs eps/|g| -> constant, a scalar parameter theta_n -> theta that Setup allows but only if
  the rescaled gradient scale is known, which is the engine's own output. Floors (eps vs the smallest gradient) are
  O-3 again.
- TP calculator hit: yes (tp_calculator.md:24-25: "unheld below-crossovers ... stay 'crossover', with no derived
  prediction past them").

### O-6. Transients versus the steady (fixed-point) reading
- The shipped rules read the alignment training builds at the fixed point of `onset` (`TRAINED_ALIGNMENT`,
  onset.py:62-71: "the step it is built by is not derived: it may grow with the width"). A TP theorem is about a fixed
  step t as n -> infinity. They are different statements; `TRANSIENT_PROPAGATION` (onset.py:52-60) is an upper bound
  "not derived as one". Mechanically derived step-t rules would differ from the shipped steady rules wherever
  alignment is built after step 1 (F8, F11: 159 real rows, tp_reference_report.md:63; step 2 for attention W_q / W_k,
  tp_calculator.md:12-15). Also: "optimizer state beyond the first sign / Adam step is undetermined" (P0.9,
  tp_calculator.md:163-164) and moving-beta clocks are per-step recurrences.
- Verdict: either the theorem is a step-t theorem and the rules are a limit over t after n (an extra uniform-in-time
  argument, `claims/uniform_in_time`, formalization.md:1750, only for specific models), or the theorem is only an
  upper bound at the steady reading.

### O-7. Optimizers that are not entrywise: Muon / polar / Shampoo / SOAP / rank
- TP covers SGD and entrywise Adam in the limit; Muon is finite-rank only. tp_calculator.md:44-45: "the per-direction
  polar premise fails in the TP limit (findings 2026-10-25: grouped blocks from step 1, every graph from step 2)",
  meaning `Structure.FLAT` (assumptions.py:37) is contradicted by the limit: "in the limit it carries a constant share
  of the update". Lag lifts undetermined for Shampoo, SOAP, grafts (tp_calculator.md:55-66). Muon rank growing with
  width (P grows, `calculus.read_rank`) leaves the Lean / TP regime.
- Verdict: new maths (matrix functions of growing-rank gradients: free-probability flavour; formalization.md:2761
  "Haar with transposes (free probability)" open). A TP-instruction decomposition of the polar factor does not exist
  inside MatMul / Nonlin / Moment.

### O-8. Non-PL, n-dependent and fixed-size nonlinearities
- Multipliers inside nonlinearities: attention temperature 1/d versus 1/sqrt(d), residual alpha, eps in norms,
  sharpening are phi_n families, not a fixed PL phi (TP smoothness quoted in section 0). An exponent a != 0 inside
  phi makes the limit degenerate (logits -> 0, softmax uniform) or non-existent; the engine escapes with
  `SPREAD_ATTENTION` (a stated input).
- Division by a vanishing denominator: 1/(m + eps) with eps -> 0 is not PL. Over a fixed group (q/k-norm head_dim 8,
  fixed-group norms) m is chi^2 with few degrees of freedom, so E[1/m] is infinite below dof 3; findings.md:54-59
  ("reads m at its mean only over a growing group ... else refuses"); tp_calculator.md:166-170 (E[1/|o|^2] = infinity;
  "heavy-tailed, max / median 40-2500"); formalization.md:2764 ("missing: an inverse-moment bound E 1/ms(h) for the
  normalised stream"). Fixed-size groups are not Moments; they need exact finite-dimension laws, which the engine
  gets by quadrature (SINKHORN_QUADRATURE: "its error is not bounded", sinkhorn.py:94-102) and refusals.
- Primitives: norm (fixed groups, eps floors), sinkhorn, route's normaliser, delta_rule output norms, sink_softmax,
  keymask topk, spatial_pool max, relu atoms.
- Verdict: stated inputs; a certificate for E 1/m needs per-op new maths. Lean AbsInt already carries 64 open prose
  obligations, none local (formalization.md:2369-2371).

### O-9. Recurrences over positions with growing memory; correlated positions
- delta_rule: memory = min(sequence, decay horizon, erasure horizon ~ dk), "an erasing scan whose memory grows is
  refused (its change rules fail conformance)" (delta_rule.py:20-22, 97-102); keys / values of one input meet across
  positions (P52); trained memory read aligned only as an upper bound (`TRAINED_MEMORY`, P53 certifies only special
  cases: "Input geometry alone does not fix it"); erasure horizon certified only for iid centred keys. shortconv at
  growing K states premises; scan only fixed extent (scan.py:19-27, `GROWING_*` strings: "no rule reads a position
  covariance"). Positions share weights, so across-position covariance (E[R o (Pi R Pi)], known_misses.py:369-382) is
  the unmodelled object ("positions are implicit in the IR", formalization.md:2401). The TP calculator treats position
  as a fixed axis; growing positions are out of reach.
- Verdict: new maths (position-covariance calculus; effectively TP with a growing number of inputs).

### O-10. Reuse, tying, finite rank, non-Gaussian / pretrained inits
- G10 (formalization.md:1064): "Open maths: a matrix reused on its own outputs, tied, or in a backward pass (tp4b
  9a#31)" for the NE x OR-top (Adam / Muon outer-product) class; plain NETSOR-top transposes are fine. Tied heads and
  tied embeddings are common (engine: `test_tied_head_logits_are_order_one_at_init`, tied unembed rows).
- formalization.md:2762: "Vector-like parameters are not universal (limits change), so never provable"; the engine's
  shortconv taps, biases, gains, sinks are vector-like. Non-Gaussian weights: universality open for Adam, Muon, norm,
  attention training (formalization.md:2759-2761). Pretrained inits are outside every statement.
- Finite rank (LoRA, fixed Muon rank) is fine; rank growing with width is O-7.
- Verdict: stated inputs ("Gaussian iid init", `GaussianInput`); tied use is open maths for training steps.

### O-11. Per-instruction composition soundness is not free
- A compositional theorem needs each primitive's decomposition to land in an instruction class closed under the
  theorem's hypotheses (BP-like parity, one orientation per matrix, forward uses before transposes). findings.md:36-45:
  a transposed use's Z-dot term "can exceed its CLT term" and "out of order cancels it"; the ordered band holds only
  "while every forward use of W0 precedes its transposed ones (never across steps; not with a tied embedding or
  checkpointing)". Across training steps the same W is used forward after being used transposed: out-of-order, so
  the CLT / aligned dichotomy becomes the `Propagation` split (assumptions.py:53-66) with shares "derived from the
  graph" but a worst-case default 0.
- Verdict: the composition lemma is itself open maths for multi-step programs.

## 2. Cases where a mechanical derivation would differ from the shipped rule

D1-D5 are cited on both sides; speculative ones are marked.

| # | Case | Shipped | Mechanical (TP-faithful) | Source / status |
|---|---|---|---|---|
| D1 | feature_softmax over fixed N along width | rules read sharpness factors at 1, exponent 0 | logits are an n^-1/2 readout at init, so p-change differs; measured -0.49 (Adam), -0.47 (Muon) | feature_softmax_joint_growth.md:74-78; todo O30. Mechanical likely closer to measurement (inference) |
| D2 | router weights' change along experts | -1 upper bound, +sigma/sqrt(2 ln N) not derived | calculus gives -1 or Theta-tilde, same as shipped | known_misses.py:251-253. Same exponent; shared miss |
| D3 | step-1 key-query / softmax / router / gate change | steady (fixed-point) order | smaller at step 1 (onset over-predicts) | tp_calculator.md:11-12; report F8 / F11 |
| D4 | Muon update gain | `Structure.FLAT` flat spectrum | non-flat tier carries a constant share | tp_calculator.md:44-45 |
| D5 | delta_rule W_out change | 0 | -0.6..-0.7 measured; the read's change lies in the span of a few memory values, structure TP sees (speculative) | known_misses.py:270-273 |
| D6 | a weight applied along a copy axis | independent (CLT) lineage: 0 | exact copies (same G-var) give growth 0.45 | known_misses.py:352-358, todo "Copy-axis coherence" |
| D7 | normalised stream / tied-head final-norm gain INIT gradient | drops per-copy Stein term | Theta(1) relative defect, ~L^-2 over depth, exponent not derived | tp_calculator.md:125-131; findings.md:38-39 (radial share Theta(1), not 1/n) |
| D8 | transposed use of W after its forward use | `Propagation.default` 0 (operator-norm bound) or derived shares | Z-dot exact: within [1, 1+rho] of CLT, cancelled out of order | findings.md:36-39; assumptions.py:53-66 |
| D9 | causal softmax over growing keys | T^-2 | ms >= H_T/T^2 (log) | formalization.md:2386. Exponent equal; certificate differs |
| D10 | per-head scores over growing heads | head averages (converge) | zero LLN; fluctuation decides; maxima polylog | findings.md:68-69 (speculative whether exponent differs) |
| D11 | hyper_residual head pre-gate step-1 gradient | derived exponent | limit refuses in some draws, else r^-1 coefficient or 0 | known_misses.py:672-678 |
| D12 | Adam eps at crossover | exponent regime selected by claim terms with constants at 1 | needs the constants; boundary case is Theta(1) mixture | crossover.py:25-30 (inference) |
| D13 | alpha in residual depth (CompleteP, alpha=1/2) | stated premise on prefix sums | depth-uniform bound false at finite width | attention_prefix_bound.md:7-12 (external); findings.md:15-22 |
| D14 | pre-norm final norm tangential share | constant | falls with width about -1/4 at CPU sizes | rule_findings_open.md:17-19 (open) |
| D15 | gradient_scale INIT for W_q SGD lr | overstated by (T/D)^1/2 once T_eff > D | would read the shared producer's width | rule_findings_open.md:24-27 (open) |

Same-exponent / different-certificate cases (D2, D9) matter for "certified derivations": a monomial-exponent calculus
cannot even phrase them, while the shipped certificate checkers (`certified`, AbsInt `Cert.lo/hi`) need constants.

## 3. Coverage of the 44 kinds (estimates, my judgement; not measured)

By kind, for the SGD / init / width-only features a TP-level degree calculus could in principle derive:

- Fully covered, no extra input beyond Gaussian iid init and nondegeneracy of the generic kind (about 19): act, add, bias,
  concat, expand, gain, lerp, linear, mul, offset, reshape, scale, zero, stop_gradient, rope, scan (fixed extent),
  spatial_transform, position_reduce (without upstream parameters, Q-2), shortconv (fixed K).
- Covered given stated inputs (about 23): contract, feature_reduce, unfold, spatial_pool (average), dropout, grouped,
  mix, stream, stream_map, residual, hyper_residual, depth_push, depth_stack (depth premises), norm (growing groups),
  softmax, sink_softmax, attend, pool (SPREAD_*, independence), sinkhorn (BOUNDED_LOGITS, quadrature), score_bias,
  keymask (window / blocks), delta_rule (fixed memory), depth_read (n <~ width, zero or O(1) query).
- Not covered (about 2 kinds outright, plus regimes): route, feature_softmax over growing N.

Counting regimes instead of kinds (growing keys / experts / heads, topk keymask, erasing growing delta_rule memory,
depth_read past n ~ width, sharpened sinkhorn, fixed-group norms and eps floors move about 7 kinds from the
second bucket to the third): roughly 19 covered, 16 covered given inputs, 9 not covered (about 43 / 36 / 20 percent).
These are inferences from the docs listed above, not from running anything.

By feature (all kinds): batch and duration exponents, Adam eps crossovers and floors, weight decay at equilibrium,
non-entrywise optimizer gains, depth laws: 0 of 44 come from a TP theorem; they come from sde / calculus / crossover
layers plus premises. Init forward scale, backward scale, parameter gradient and SGD / sign-Adam update exponents on
proportional width are the features TP-level derivation can plausibly cover.

## 4. What this means for the idea

1. A single theorem is plausible as: soundness of a tropical upper-bound calculus (scale of each tensor, coordinate
   by coordinate in rescaled programs) over BP-like programs on balanced schedules, with a certificate form
   (exponent + premise list). That matches the verified-core design (CLAUDE.md "Certified derivations") and the
   existing AbsInt interpreter (formalization.md:2339-2407). It would unify, not replace, the 44 hand rules; each
   rule's stated premises would reappear as the theorem's hypotheses (O-1, O-2, O-8 as inputs).
2. It cannot be a source of the lower bounds (Theta) without O-1 nondegeneracy; it cannot generate route,
   growing-N softmax, delta_rule growing memory (O-3, O-9); and it says nothing on depth, batch, duration, crossover
   (O-4, O-5, O-6). Those layers hold most of the engine's current open findings and known misses
   (tests/known_misses.py: route, feature_softmax, replica lr misses, depth steps, recurrence tied sequence, mask /
   square signal rms pins).
3. Risk: a mechanically derived rule set will disagree with the shipped one precisely where the shipped one carries a
   stated approximation (D1, D4, D6, D7, D8). Each disagreement would need adjudication by experiment, and the engine's
   own rule ("Published rules are references, not ground truth" and "Theory-only engine") makes the calculator, which
   shares code with the engine, an insufficient adjudicator.
4. Suggested scoping for the research: (a) first prove the tropical upper-bound calculus for MatMul / Nonlin / Moment
   with parity-aware Z-dot, SGD and entrywise Adam, balanced schedules; (b) treat nondegeneracy, fluctuation, ties and
   extreme-value inputs as named premises exported like `Rule.assumes`; (c) keep depth / batch / duration / crossover
   as separate non-TP theories; (d) do not promise route / softmax-growing / Muon until O-2, O-3, O-7 have maths.
