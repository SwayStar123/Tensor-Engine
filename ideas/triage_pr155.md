Task 110, batch 1: **measure**. This PR adds the measuring tool and the triage of every stated assumption. It changes no rule.

## What changed
- **`Stated.rung`** (`tensor_engine/assumptions.py`) is one of STATED, PROVED, CHECKED or IRREDUCIBLE. It is computed from the assumption's own evidence:
  - `proved`: claims that prove it from weaker premises in the setting the rule uses;
  - `check`: the `validate` function that confirms or refutes it on the user's module;
  - `irreducible`: the one-line reason it is a fact of the user's data or intent.

  `irreducible` cannot be combined with the other two. Derived and Unneeded are visible as an assumption that is no longer stated. `rules_data` round-trips the three fields (schema 19).
- **`tools/assumption_reach.py`** covers every model in the derivation golden (the grid plus the rank-auto cases) and the traced community corpus. For each model it lists:
  - the assumptions it rests on: `Derivation.stated` plus every `Rule.assumes`, at every gauge × training scale the golden renders;
  - the rules resting on each assumption.

  It reports per family the rung, models and params, and per model the counts stated, unchecked, irreducible, checked and proved. `--json` / `--compare` give before and after.

  Failures raise and nothing is dropped. An unknown family raises. So do two instances with the same name and different evidence.
- `tests/derivation_grid.py` now holds the grid and rank cases that both the dump and the tool read. `behaviour_dump derivation` output is byte-identical (checked with `diff`).
- Tests:
  - `tests/test_assumption_reach.py`: the tool's output is consistent with the derivations, and discharging one assumption moves exactly that one.
  - `tests/test_assumptions.py`: evidence names only registered claims and `validate` functions.

## Headline (before)
`python tools/assumption_reach.py` at this head (165 grid + 10 rank-auto + 20 traced corpus models), no error lines:

| models | stated instances | unchecked (rung STATED) | mean per model |
|---:|---:|---:|---:|
| 195 | 7296 | 7296 | 37.42 |

Every instance is stated: no assumption carried proof, check or irreducible evidence before this PR. Later batches (`cl-assume-*`) report against this baseline.

## Triage: every stated assumption (277 families), by reach

**Reach** = how many of the measured models state the assumption.
- The reach column below comes from a first pass that rendered rules at the default training scale only (185 models).
- The tool renders every golden training scale, so the sde schedule family reaches many models there, even though the lists below show it at reach 0:

| family | models |
|---|---:|
| iso-horizon training dynamics | 185 |
| linear step-diffusion response | 185 |
| optimizer memory class | 185 |
| two-moment dominance | 185 |
| uniform terminal-risk transfer | 185 |
| filtered step RMS | 179 |
| beta clock kept | 152 |
| slow-memory OU limit | 152 |
| iid Gaussian innovations, frozen parameter | 146 |
| moving-beta step bound | 115 |

Their rung targets in the zero-reach lists still apply.

**Effort:** S = under 1 h, M = about a day, L = needs a proof, R = research / gpt-6-pro.

**Notation:**
- "→ NotMaximal": the reading is already a sound upper bound, so it moves to the Unneeded rung and only maximality is reported.
- "GIA": the init gradient-independence theorem (c1) below.

### High reach (prize)
| assumption | reach | target rung | why / plan | effort |
|---|---:|---|---|---|
| random backward independence | 185 | Proved (init, BP-like graphs) + Checked | Upper side: op norm where fan_out ≤ fan_in. Lower side: the Ż sandwich (c1) on `netsor_general_master_theorem`. | L |
| vanishing Z-dot | 185 | **Derived** | Exact at init when no other use of the parameter reaches the op's input, a graph predicate. Stated only where one does. | S |
| non-lazy tensors | 185 | Derived | A desideratum computed on the derived point. Stated only for tensors that only an unattained change reaches. | S |
| decay equilibrium | 181 | stays stated (Derived subcase: scale-invariant weight, momentum-free linear step) | ⟨W_t,u_t⟩ is a dynamics fact. Hölder gives only √(rank/width). Research (c4); a wrong reading moves the exponent. | R |
| uniform ids | 178 | **Irreducible** | The id law is the data's; no graph, rule or descriptor sees ids. | S |
| unit crossover constant | 165 | stays stated | Sets crossover locations only; no coefficient reads it. Proved constants would replace the 1. | M |
| backward alignment | 160 | Unneeded (aligned structure) | ΔWᵀg is Cauchy–Schwarz bounded, so mark it unattained. Flat, sign and independent structures stay stated. | S–M (+Lean) |
| canonical built part | 160 | stays stated | Crossover location only. Could use `propagation_split`'s proved constants. | S |
| nondegenerate reads | 159 | Derived | Stated only for enforced reads with "unknown" status. | S |
| norm eps dominance | 150 | Checked (base constant at init) | Asymptotics already derived; every upper bound holds without it. Check per-row ms(x)/eps at init. | M |
| bounded radial share | 150 | Proved (corollary of c1) + Checked | The share is below 1 in the limit when the norm output feeds random-init linears only. | L |
| attained step magnitude | 146 | Proved (step 1: anti-concentration, c3) + Checked | Later steps stay stated (momentum noncancellation). | M/L |
| conditionally Gaussian update coherence | 146 | Checked + Proved (widened Stein, T1) | Scope it to the sign readers; widen `sign_update_coherence`. | L |
| readout coherence, generic constants | 141 | Unneeded except where it feeds a divisor; Checked there | The coherent gain is the PROPAGATION_SPLIT upper bound. | M |
| product change moments | 139 | Unneeded (upper side: Hölder + entry kurtosis) + Checked (lower side) | | M |
| attainment step undetermined | 125 | Unneeded (onset envelope) | The training-scale reading is conservative before alignment. | M |
| symmetric activation input | 123 | Derived at init | The pairing claims need only a symmetric law; sign-flip symmetry follows from the graph. | M (+S Lean) |
| declared P_eff | 119 | **Derived** where the structural count is fixed; Irreducible where it grows | P_eff ≤ 1+(P−1)² in the claim's model. | S–M |
| tested-use noncancellation | 119 | Proved from {CG, P_eff} for direct uses | The lower half of `sign_update_coherence`. | S–M |
| spread attention | 119 | Proved along non-duration axes up to K^{o(1)} (T2) | The sink clause is decidable from the graph. | R |
| inits held on joint rays | 115 | Derived (exact-LP certificate), else NotMaximal | Only joint maximality is unchecked; stability holds. | M |
| previous-solve fixed point | 113 | Unneeded for soundness; maximality via a two-start check | | L |
| uniform head scores | 87 | Proved with spread attention (T2) | | R |
| activation alignment | 75 | aligned branch → NotMaximal; independent branch Irreducible (the user's declared choice) | | M |
| grown-map attainment | 65 | Unneeded (nondegeneracy row upper_only) | | M |
| grown-map near identity | 65 | Proved per structure (T3) + Derived L^-1 check | **Possible latent gap:** hyper_residual / depth_push skip the L^-1 check. | M/L |
| post-filter normalisation memory class | 63 | stays stated → Derived | Needs the normaliser's linear response. | R |
| orthogonal saturated Newton-Schulz branch | 63 | Checked (first step) + explicit crossover r* = v0²δ⁻² | Asymptotically false at fixed K=5 past r ≈ 2.5e5. | M |
| orthogonal_flat_spectrum | 63 | Unneeded for NS (entailed by the saturated branch) | | S |
| depth coherence policy | 55 | Proved (HDEPTH under decay) | Only special cases exist, under a symmetry that history breaks. | R |
| coefficient-gradient independence | 52 | Unneeded (training: CS bound) + Proved (init: GIA, c1) | | L |
| broadcast gradient mean at … | 43 | Irreducible (training-only loss/data statistic) + Checked (init) | | S |
| orthogonal input-covariance capture | 35 | Unneeded (duplicates per-param capture obligations) | | M |
| damped normalisation floor | 35 | Unneeded (entailed by attained step magnitude) + Derived exponent part | | S |
| row-space share | 35 | Derived (cap None ⇒ share 1) | | M |
| sgd sized by its largest gradient | 33 | → NotMaximal where grad_init ≠ grad | The peak convention is sound. | S |
| update-input alignment | 33 | Proved (nonnegative φ: arc-cosine kernel > 0) + Checked + Irreducible (raw data inputs) | | L |
| full_rank_gradient | 30 | Irreducible where counts are undeclared (uses per step = batch schedule) | | S |
| uncertified input capture | 30 | Checked (first-step κ_in) | | M |
| aligned head change | 30 | Unneeded (diagnostic read only) | | S |
| gradient independence | 25 | Proved (init, GIA) + Unneeded (training) | | L |
| values-gradient independence | 25 | Proved (init, GIA) + Unneeded (training) | | L |
| readout coherence | 25 | Checked (one step from init) → Proved (widen `soundness_stage1`) | | M |

### MoE routing family
| assumption | reach | target rung | why / plan | effort |
|---|---:|---|---|---|
| balanced exposure | 22 | Checked (init load histogram) + Irreducible (training balance is the user's scheme) | | M |
| routed member selected every step | 22 | Derived (entailed by exposure where c = Pk/N does not fall) | | S |
| spread routing weights | 22 | **Derived** at fixed k | Size-independent bracket. | S |
| boundary avoidance | 22 | stays stated | Training collapse is possible. | R |
| expert contrast | 22 | Unneeded | Only the lower side of the unattained `route_flip`. | S |
| route crossing | 22 | Unneeded | Same as expert contrast. | S |
| route margin | 22 | Proved (init order-statistic gap) | | L |
| router's own maximality | 22 | Irreducible (a declared desideratum) | | S |
| uncorrelated members' own changes | 22 | Derived (init) / Proved (first step) | | M |
| uncorrelated selected members | 22 | Derived (member-private random rows) | | S–M |
| gradient-linear lr at the training gradient | 20 | → NotMaximal | Same peak convention as "sgd sized by its largest gradient". | S |
| traced power laws along … | 20 | Checked (three-build exactness on the user's module) | | S |
| dictionary frame gap | 19 | Checked (init Gram vs MP) | | M |
| exchange midpoint | 18 | solver choice, not a model premise | | S |
| crossed-fan inits held | 16 | → NotMaximal with the gap | | S |
| selected-mean centering | 16 | **Derived** at fixed k | | S |
| normalised-stream transport | 15 | stays stated | | R |
| aligned members | 15 | Unneeded (triangle bound; unattained) | | M |
| per-block grown action | 15 | Unneeded (envelope for flat structures) | | M |

### Reach 1–13
| assumption | reach | target rung | effort |
|---|---:|---|---|
| depth cone geometry | 13 | Checked (part) | R |
| depth residual-support share | 13 | Checked | M |
| operand coordinates uncorrelated | 13 | Derived (coordinate Gram of loaded tables) | M |
| pretrained weights as sources | 11 | Checked (user's weights) | M |
| exact zero products | 10 | Derived (eps part, from dtype) + Checked | S |
| one-sided gradient coefficients | 10 | → NotMaximal (errs lazy) | S |
| init stream/branch orthogonality | 10 | Proved (Chebyshev + union bound; L/n condition) | L |
| attainment unknown: recurrence refused | 8 | stays stated (engine gap: fix onset's sweep) | M |
| common part of copy sum at … | 8 | → NotMaximal | S |
| streams read at their start's change | 8 | Derived (exponent); crossover as a Rise | M |
| unsplit routed update | 8 | Unneeded (triangle bound) | M |
| LayerNorm uncorrelated coordinates | 7 | Derived (provenance parity) | M |
| loss-invariant parameter | 7 | Proved (exact invariances) | L |
| correlated operands do not cancel | 7 | Checked | M |
| own-row readout | 7 | Checked | M |
| attained divisors | 5 | Checked (unsafe side, cannot be Unneeded) | M |
| rare threshold straddles | 5 | Derived from dtype | S |
| router's own descent | 5 | Proved (widen to sub-Gaussian) | R |
| summed router update | 5 | stays stated | R |
| value-change coherence | 5 | Derived for linear value paths | M |
| writes mean zero over depth | 5 | Checked (real weights) | M |
| adam_eps_above_noise | 4 | Unneeded: implied by exact zero products (0/(0+eps) = 0) | S |
| row-block step unchecked | 2 | Derived (batched-mm row map) | M |
| attained change not cancelled | 2 | Checked | M |
| regular map of a constant parameter | 2 | Derived (affine) / Proved (C¹) | S/L |
| slice maximality unchecked | 2 | Derived (same fix as row-block step unchecked) | M |
| spread feature softmax | 2 | Derived (logit exponents ≤ 0, fixed N) | S |
| streams not read at their start's change | 2 | → NotMaximal | S |
| unsplit router update | 2 | should be **NotDerived**: measured above the rule | R |
| batch-coupled statistics | 1 | Checked (width/depth part) + Proved (batch part) | M/R |
| per-axis product kept | 1 | Derived (exact parametric LP) | M–L |
| input feature map | 1 | Checked + Irreducible (input law) | S |
| input-proportional consumer update | 1 | Derived (SGD/Muon) / NotMaximal (sign). **Known-false premise under Adam today.** | S |
| operands read given their shared input | 1 | Derived (Gaussian closed form) / Checked | M |

### Reach 0 in the first pass (181 families)
Paths: sde schedules, precision lint, first-step constants, Sinkhorn, delta-rule and QK-clip ops, spectral transforms, crossover gates, the TP calculator.

**Irreducible (data or intent):**
- data law, dense input law, input law override, first-step betas
- centred stationary response, declared fixed-memory response exponents, iso-horizon training dynamics
- displacement read at the parameter's data, beta clock kept, in-batch scores, mars approximate correction
- ademamix slow clock, optimizer memory class, per-token positions, rank_one_gradient, stationary step RMS
- nondegenerate Gaussian innovations, pair saddle (its constants), independent data coordinates
- bounded data entries at … (+ Checked max |x|)
- mean loss (Checked when the loss is traced)

**Checked at init on the user's module:**
- Gaussian gradient entries, Gaussian scalar-map sources, balanced_flat_spectrum, bitwise copies
- centred-gradient remainder dominance, cotangent mean share, damping_above_roundoff, declared Sinkhorn iteration growth
- diffuse input law, entry_moments_spread, exact cancellation, first-moment forgetting condition, fixed-memory offset condition
- flat_gradient_spectrum, independent contraction rows, independent score rows, joint capture independence, key-contrast witness
- loaded table entries (a calibrated three-build check exists), module init kept / redrawn, nominal shape RMS
- norm ball clips at most O(1) / inactive, normal-range storage, own-frame gap, rank reading, row-block spectra comparable
- second-moment blocks are dense, structural depth …, weight binade phase at base
- constant-key rows / masked-row effects / query cross-row correlation unconfirmed
- bounded sinkhorn logits

**Derived from graph, descriptor or dtype:**
- fresh masks, gradient-cut parameter (cut branch), unreached parameter, loss reads every output entry
- Gaussian weight entries at init scale / gaussian entries (init read), bounded partial sums, built gradients are first order
- dense rank-one factor, effective memory, integrable normalised read, positive input floor at …, positive sinkhorn epsilon transfer
- relative step weight scale, sign_rank_one_step, update clipping changes no exponent, unit loss gradient per coordinate
- nonzero long-run covariance (H(1) from the betas), factored second moment tracks g^2 (rank-one branch), per-layer buffers differ
- records, not premises: transform response degree, probed effective positions, validation-only spectra, unsettled built shares

**Unneeded (sound bound → NotMaximal):**
- SR bound at RMS values, clip_as_multiplier, coherent averages, copy deviation (bound part), degenerate eigenbasis
- depth-tied blocks, dominant weight part, feature-reduction trained-change coherence, first-order change
- instantaneous second moment, lag lift, mask-independent gradient, mixing independent of the writes
- momentum numerator noncancellation, normalised-stream writes uncorrelated, orthogonal mixed terms
- position-reduction init independence…, prefix-product rows…, selection fixed over a step, shared batch mean
- shared damping tracks the smallest quantity, shifted zero weights, spread pooling, tap independence
- trained gain reading, uncorrelated depth sources, write/erasure path noncancellation
- order selection / symmetric point: solver choices, to be reported as NotDerived
- readout entries: known false; replace with the exact support

**Proved (Lean, from weaker premises):**
- Kahan stall bound
- exact polar factor monotone, sign monotone, unit lines monotone (one convex-subgradient lemma)
- exact polar unit spectrum, newton-schulz quintic not monotone (rational witness)
- finite Sinkhorn mixing (with / without eps), independent sign-symmetric innovations, sub-Gaussian input at …
- rounding position / uniform rounding position (one TV equidistribution theorem)
- slow-memory OU limit, sign susceptibility closed form, step falling with the gradient, path curvature, filtered step RMS
- linear step-diffusion response (linear numerators), two-moment dominance (corner test; A/σ Irreducible)
- ademamix slow-moment bound + moving-beta step bound (C0: **the paper's default betas violate it**)
- mean-field sum, bounded input range at … (init), Sinkhorn leakage over depth (widen), block_moments_comparable (exact branch)
- norm-gradient susceptibility, stream consensus, uniform init mixing (pro answers to formalise)

**Stays stated (research):**
- Gaussian response not derived, batch-noise entry scale, centred fixed-memory response law, centred response with nonzero susceptibility
- coupled L2 force balance, crossover path mix, crossover cycle rate, crossover probe, declared transform response, drawn first step
- entry_reweight_aligned, fast-state diffusion limit, fixed-memory stationary response, first-step coherence ratios
- gaussian_rotated_gradient, hybrid two-moment limit, iid Gaussian innovations (frozen parameter), independent summed coordinates
- input set drift, declared momentum filter, mean-field ratchet, mean-independent rounding, momentum frame ledger
- orthogonal init law, uniform init law, orthogonal linear Newton-Schulz branch, order choice unchecked, query update as a readout
- routed sign coherence, scan gradient independence, selection bias, sign_correlation_map, sign_full_rank, sign_shared_input
- steady-state transient propagation, step independent of the weight, stream-gradient independence, structured step
- uncorrelated scores, uniform terminal-risk transfer, unit_row_moment (equal-exponent case)

### Latent errors the triage found (each a finding, fixed in `cl-assume-latent` / `cl-assume-bounds`)
1. **input-proportional consumer update** is stated under Adam, where its own disposition says it fails.
2. **per-layer buffers differ** reads an optimistic √L sum, but coinciding buffers give L.
3. **grown-map near identity:** hyper_residual and depth_push sum grown-map changes coherently without the L^-1 check.
4. **gradient-cut parameter** on the cancellation branch omits the exact-cancellation caveat under scale-invariant updates.
5. **ademamix slow-moment bound:** the paper's defaults violate β3² < β2, so the O(1) step is false there.
6. **unsplit router update** is measured above the rule. It should be NotDerived.

### Hard mathematics → gpt-6-pro prompts (branch `cl-assume-prompts`, P39–P46 + NOTES_110.md)
(c1) the BP-like Ż sandwich, (c3) step-one anti-concentration, (T1) widened sign Stein, (T2) score uniformity over keys (P42) and over heads (P43), (T3) the grown-map operator norm, (C0) the EMA step bound along clocks, and (c4) the decay-equilibrium correlation.

## Plan (later PRs, by reach)
- **`cl-assume-derived`:** vanishing Z-dot (no upstream use), declared P_eff (fixed structural count), routing at fixed k, and non-lazy / nondegenerate from the derived point.
- **`cl-assume-bounds`:** move to NotMaximal the SGD peak convention, expert contrast / route crossing, adam_eps_above_noise (⊂ zero products), crossed-fan inits, and the consumer update under Adam.
- **`cl-assume-evidence`:** genuine Irreducible marks, plus a calibrated validate check for norm eps dominance.
- **`cl-assume-latent`:** the latent errors above.

## Tests
- `tests/test_assumption_reach.py tests/test_assumptions.py tests/test_rules_data.py tests/test_behaviour_dump.py`, before the review fixes: `155 passed in 437.03s (0:07:17)`
- `tests/test_assumption_reach.py tests/test_assumptions.py tests/test_rules_data.py`, after the review fixes: `153 passed in 131.97s (0:02:11)`
- Edited capture and frontier serialisation tests: `53 passed, 5 deselected in 633.18s (0:10:33)`
- Fast tier (`-m "not slow and not lean" --replicas reduced`): running; the raw summary line will be added in an edit.

## Lean
None touched.

## Review
One ruthless review round (separate agent).
- **Must-fix, all fixed:** swallowed errors (now raise), first-wins duplicate merge (now raises on differing evidence), and a tautological test (replaced by independent properties).
- **Deviation:** the duplicate check ignores `statement` text, because "inits held on joint rays" and "two-moment dominance" legitimately list different parameters per instance in one model.

## Execution golden
Unchanged: no rule and no torch path changed.

---
_Generated by [Claude Code](https://claude.ai/code/session_01KNvKbYxFxtJmXSsgGrh9Wr)_
