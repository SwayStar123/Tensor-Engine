# Todo

Prioritised; open work only (completed items are in `docs/done.md`; item numbers are kept stable because
other docs cite them; numbers 7 and 8 occur in both P0 and P1, so cite items as P0.7, P1.7, ...). Each item lands as its own commit with tests and, where it changes what the engine
predicts, a `findings.md` entry. Items should *replace* special cases, not add to them.

**Generality rule (non-negotiable):**
- Nothing in the engine may be specific to an architecture (transformer, MLP, CNN, DiT), a layer
  role (embedding, head, attention, MLP block) or an optimizer (Adam, Muon, ...).
- Knowledge lives in exactly two places: per-primitive rules (one op = one small rule) and
  per-transform rules in the optimizer calculus (one optimizer = one transform).
- Roles that matter (input / hidden / output, stream-writing, ...) are *derived* from graph
  structure, never from names.
- Presets (`geometry.py`) and test models are data, not engine logic.
- A new architecture or optimizer must need no engine edits outside its primitives or transform.

## Generality audit (2026-11-03)

Ranked. Paths under `tensor_engine/` unless given; probes and discarded candidates are in the audit PR body.

1. **Wrong result.** None open: the init-law and rank-reading items are fixed (`docs/done.md`).
2. **Overstated or silent.**
   - The three-build check reads one power law over (low, high, high²/low) per width axis; a bend outside them, and
     a clamp past the traced depth, are stated (`traced_power_law`, `structural_depth`), not detected.
   - Drawn first steps read i.i.d. Gaussian rows and columns: Adafactor batch 8 `W_h1` 1.20 high (pinned,
     `FACTORED_GAPS`, `step_constants.DRAWN_STEP`). Open: the rows' and columns' K-use norm law.
   - Finite-width terms `predicted_rms` omits, derived only in tests/test_executor.py: keys and values sharing their
     input (`_shared_input_ms`); a tied head's own logit under the final norm's spread (`_own_row_approx`, approximate:
     its floor is master's 0.95).
   - Capped deviations are regression tripwires at held-out measured sizes, not bounds: MoE routed change
     (`route.ROUTED_POSITIONS`: its crossovers raise and lower it, so no side is derived), member change and the
     router's Muon rank (`route.ROUTER_RANK`), the copy deficit. `read_rank` would need two things to derive
     ROUTER_RANK: (i) accept a count that shrinks along an axis, a routed member's k / N share of the uses per step
     (it refuses the block on W_gate: "terms per step experts^-1 ... shrink along an axis"), with its floor at one
     term; (ii) a spectral share: at the router r = min(R, b_in, b_out) = N already, the rank the engine reads, and the
     +0.26 to +0.28 comes from where the gradient's singular values sit when R, d_model and N are comparable (Muon's
     executed share of r, findings 2026-11-04), which no count gives. The AttnRes first-step transient has one coarse cap (1.3) for every changing tensor
     (measured +0.5 to +1.27), so its open side is barely gated. `Stated.rank_one_lift` is declared, not derived.
   - `validate.bounds` does not read train 10's derived crossover direction (`Derivation.crossover_reach`;
     tests/test_routing.py attaches it, `_crossover_bounded`). Tried at train 11 and backed out: (i) a crossover
     lowering a row while the rank-one lift raises it (`test_mlp_width` W_out) collides in `bounds._merged`, which
     refuses both sides: opposite finite-size effects need a two-sided reading there; (ii) a crossover's open side is
     unlimited, also far past it (delta_rule W_out at 0.03-0.79x, hyper_residual W_res at 0.1x of the measured 1-16x):
     bound only where some reaching crossover's `min_ratio(allowance)` exceeds the lowest measured ratio. Then
     `HEAD_CHANGE` (transformer, depth_read, grouped) is derived and goes.
   - Pool's parameter-gradient offsets (+1, +1/2 along compression) are hand-derived: the engine does not carry the
     per-use gradient's count lineage. W_z (+1.29) passes on the k se margin only.
   - No conformance check carries an attained floor today (all cases x Adam / Muon: unattained bounds, none with a
     floor below its exponent); the floor gate is exercised only synthetically.
   - The AttnRes profile's per-tensor signs are not derived (`depth_read.PROFILED` lists them; "downstream of the first
     read" is the whole block).
   - The HDiT conformance (`experiments/coord_check_axes.py`) keeps 3 seeds unchecked against the power rule (too slow
     to measure on the cloud box).
3. **Code smell.**
   - Manifolds dispatched by `"stiefel"` / `"spectral_ball"` strings (torch_optim.py:114, :172; tangent.py:43;
     lipschitz.py:694); step_damping.py:142 restates `Manifold.noise_powers`. Move retraction, checks and degree onto
     `Constraint` / `Manifold`.
   - Ops selected by concrete class outside their rules: own_rows.py:93 (`Linear.kind`), primitives/base.py:635
     (`isinstance(self, Gather)`).
   - Cross-primitive reaches: a consumer's read updates its contraction's `attrs` (`base.read_pairs`,
     primitives/base.py:1210); score_clip.py:99 (`kind == "concat"`). Add a score-producer description hook.
   - claims/coefficient_certificates.py:1535-1600 restates the SGD / Adam / Muon step laws and per-op changes; :157-176
     keys activation sups by name. Move them to transform, primitive and `Activation` metadata.
   - Encoding strings `"one_hot"` / `"position_index"` / `"dense"` compared in six places (roles.py:412,
     capture.py:188, min_width.py:114, :223, claims/coefficient_certificates.py:157, step_constants.py:588). Use
     `is_lookup_input` / `LOOKUP_ENCODINGS`.
   - Measured-slope tests with hand exponents and hand-literal slope tolerances: port to derived exponents and `off`
     (tests/test_propagation_measured.py:94, test_depth_tied.py:283, test_gain_lr.py:298, test_muon_rank,
     test_rule_findings.py:104-877 incl. :227's hand exponent, test_hyper_depth_tied, test_copies, test_copy_sum,
     test_dropout, test_second_moment, test_lipschitz, test_gradient_peak, test_depthmix.py:198, test_routing.py:343,
     test_update_norms.py:512/536, test_conformance.py:86/110/112, test_hdit_transfer.py:865,
     experiments/optimum_power.py:101).
   - Paper tables inside tests (tests/test_calculus.py:118 Qiu; tests/test_depth.py:16 CompleteP);
     tests/test_references_completep.py:115 pins disagreements by name. Move them to tests/references.py.
   - Tests pin engine factors by HF or traced name (tests/test_hf_transfer.py:335, tests/test_frontend.py:3382,
     :3397). Compare against derived rule values.
   - Experiment roles: experiments/release/arms.py:284 takes "write" from an lr exponent's sign, sweep.py / advance.py
     restate the role tuple. Use structural roles.
   - `Transform` hooks grow per family (calculus.py:345-381: Adam-SDE claims, `null_map_sampler`, `uses`, `cap`,
     `StepForm`). Add to the P3 hook review.
   - Fixed-seed Monte Carlo or measured theory constants carry no error (constants.py:320, primitives/softmax.py:273,
     newton_schulz.py:47). Quadrature, or state the error.
   - primitives/delta_rule.py:476 `min(decay, 1.0)` silently caps a decay RMS above 1; refuse or state it.
   - Verdicts parsed from strings: sde.py:387 `startswith("passes")`, solve.py:1981 `startswith(("sigma[", "mu[", "alpha["))`.
   - Hand coverage lists (tests/test_lipschitz.py:598 `VARIANTS`, tests/test_conformance.py:496 `WITHOUT_OWN_CASE`)
     should be derived from primitives.
   - Duplicates and dead code: test-only `chain_direction` / `KINDS` / re-exports (torch_precond.py:11-43);
     executor defaults restating their dataclasses (update_norms.py:373, dual.py:178, torch_ops.py:56);
     `SignOrthogonal.execute` (update_norms.py:464); `Chain.normalises_gradient`; unreachable
     `ROPE_BASE` fallbacks (frontend.py:2018, :2956); Lean `MAX_STREAM_ITERATIONS = 20`
     (formal/TensorEngine/Rules/Values.lean:24) named like solve's 200, with stale "20" texts
     (ExamplesMore.lean:160, tests/rulecheck_differential_shared.py:1337).

## Theory-fuzzer findings (2026-11-04)

IDs and minimal cases are in `results/fuzz/REPORT.md`; each line is one follow-up PR's scope.
- **Engine bugs:**
  - A2: feed the row-share law into the parameter-gradient scale (position tables).
  - A3: run `_has_joint_scaling` in sde.py's slow / hybrid branches.
  - A4 / B1: positivity attainment keys by slot, the missing rows, and a configuration-space coverage test.
  - A6: scale invariance for a dimensionless gain before a norm.
  - A12: divisors restricted to the loss's ancestors.
- **Missing preconditions:**
  - A1: HyperP-family flat steps state `FULL_RANK_GRADIENT`.
  - A5: the displacement scale in `TrainingScale` or `ISO_HORIZON`.
  - A7: P·k/N ≳ 1 in `BALANCED_EXPOSURE`.
  - A8: refuse a binding clip.
  - A9: document `mean_noise_ratio`.
  - A13: the training-gradient reading in the affected rules' `assumes`.
- **Validator / diagnostics:** V2 RMS over visible keys; V3 TP feature_reduce; V4 onset step 1; V5 the rank check in
  `tp.compare`.
- **Fuzzer:**
  - the random-graph false-alarm rate at base widths matched to calibration, with the A13 structure out of the null;
  - a seq-axis calibration set;
  - full common random numbers in `validate.measure`;
  - the unshrunk tail, and the unattributed SGD fires (seeds 8, 11, parts of 1 and 25), plus C1 / C2;
  - the band re-selected to 0.23 at train 11 (was 0.20): the AttnRes case's in-allowance depth profile now enters
    the null (findings 2026-11-06); whether the fuzzer should drop a case's documented in-allowance mechanisms; the
    random-graph rate and power are not re-measured at 0.23;
  - a quantity the engine bounds is judged on its closed side only: an upper bound's attained floor
    (`Check.floor`) is not gated on fuzzed graphs, so a collapse below it agrees.
- **Theory:** Q1 (fixed-filter sign / polar batch rule), Q2 (zero-init depth read), and the α = 1 stream `delta` decay
  along depth.


## SCG batch comparison (2026-11-05), for the optimizer-calculus upgrade

From `docs/research/scg_batch.md` (§4) and the β-clock check (findings 2026-11-05):
- Extend Q1 (A10): lr ∝ (h1·B/D)^1/2 for a step normalised after a filter of first clock h1 ∈ [B/D, 1] (heuristic,
  §7); gate on Q1′ (§9; prompt `results/pro_prompts/P16_normalised_step_any_clock.md`).
- Fuzzer-bug-fix task: `schedule` runs the β1 check (`_filter_gain`) only when output[0] or damping[0] is nonzero
  (sde.py:558). Repro: `_filter_gain(transform_rule_data(Elementwise(damped=False, memory_class="slow")), Mono.of(batch=1,
  tokens=-1))` returns "first-moment filter ... is not geometric in beta1" (Lion's tail rate is β2), yet `schedule` derives
  slow Lion. Checking every non-fixed class refuses slow Lion, so the check needs a per-transform statement of which beta
  its first-moment filter follows (a new declaration on the filter), not a gate change.
- Sphere: derive slow normalised sphere steps (as slow Lion is) or refuse with the real reason
  (`Assignment.memory_class_for` forces fixed).
- Emit `weight_decay_decoupled` = B/D also when lr is Undetermined (the shrinkage clock does not use the response).
- With A3 / A5: `ISO_HORIZON` states that a fixed problem with T → ∞ is outside it; there the measured optimal slow
  1 − β is ≈ B^1/2 K^-1/2 at B = 1, not B/D (open, beside A3).
- β-clock check at B ≳ 50 (the paper's middle regime): the brute force already gives exponents at B = 64 (findings
  2026-11-05); what is missing is estimator power (heavy ball's null fires 0/20 at every planted offset), i.e. an
  optimum estimator robust to heavy ball's non-parabolic loss in β.
- Fixed Muon / `Dual` execute their constant `momentum` and ignore the emitted β1, while fixed Lion executes the
  emitted betas: a design asymmetry; unifying it changes the execution golden, so it goes with this upgrade.
- `parameter_schedules` refuses slow `Dual(sign)` at every rank: its vector block's cap is one (`Dual.cap`), read as a
  counted rank the lag count lifts; sign has no lift, so probably an over-refusal.

## P0 — generality and verification (in progress)

1. **Normalised-stream leftovers** (`docs/research/normalized_stream.md`; findings 2026-10-14, 2026-10-28 to
   2026-10-30). Open:
   - Init transport: an expectation bound on G^c at stream ε > 0; ε of order one; tie the Lean moving-frame model to
     the shipped block (equivariance, antipodes, random h_0, stream ε > 0); an instance with non-scalar frame maps (the
     Lean one has scalar maps and a state-independent J).
   - Trained transport at fixed n, uniformly in L: a signed bound on the flips the rotation coupling changes, or robust
     transport over Adam's step box; a second-order bound for a Θ(1) response at Θ(1) lr.
   - Attention transport: n = 32 at large L, longer T, batches, more steps; a P_eff that grows with the data (declared
     fixed along seq, so the attention average of W_v's own change is seq^-1/4 by the rule, −0.13 measured; Δattn/attn 0
     derived, −0.15 measured).
   - The external skew-orthogonal Adam theorem: unverified, missing the parameter-to-block estimate (16).
   - α = ½ drift: j_x in closed form; the n = 128 r0 offset; the 1/n offset beyond its RMS terms; a non-heuristic
     width limit for a sign step.
   - Jointly infeasible desiderata (decided 2026-10-29): `lint()` reports every maximal attainable subset as one
     conflict finding; the opt-in priority order is recorded in `Derivation.stated`; stability at init never droppable.

2. **Rule-level verification** (formalization lead, workstream E). A Lean model of the IR, each op's
   exponent rule as an executable Lean function proved sound from its claims, and a graph-level
   soundness theorem. Plus a differential test of `rules.py` against the Lean rules on the behaviour
   dump. Both real engine bugs so far were rules applying correct facts wrongly.
   Rounds 1-6 done (`docs/done.md`, `docs/formalization.md`; round 6 is cloud wave 1, PR #2); cloud wave 2 (T9) extended the
   rule model with the propagation share, tied residuals and copy sums. Open:
   - per-head concentration for growing heads: the fourth-moment/union bound is proved and linked to the engine's
     `headSq`; open is a fourth-moment or stronger tail bound for the executed trained changes, and integration with
     the exact-exponent `Upper` theorem. The explicit `H=k^4`, threshold `k^3 B` corollary has failure at most `k^-2`. Parked 2026-10-10 after two astra
     rounds: an H-uniform bound for iid Gaussian rows is easy, but no executed growing-head witness exists. Missing: a
     growing-H attention witness whose per-head projection is proved equal to the bounded row (init and registered
     history);
   - the Gaussian attention witness (T14 B: done for any T ≥ 2, H ≥ 2, event mass ≥ 1/2 from N ≈ 270, with
     H-free K_Z; conditional network-output checks done, `docs/done.md`). Open: exponential tails for the residual /
     score terms; a draw-dependent Adam history; T growing with N (a growing vocabulary); non-uniform attention
     proved, not only measured;
   - attention step 2 (T = 2, any tokens, any target): single head `attention_step2_tokens`, H heads with a trained
     embedding `heads_step2_tokens`. Open: T > 2, Adam, and a finite-width rate (the O(1/n) bias is measured);
   - link the conditional `contract_init_forward` (T14 C) into the Lean rule model: its contract link still takes
     the unconditional form, so it cannot be instantiated for the self score;
   - rule model (T14 E): lower bounds for pretrained weights; a witness with a trained, non-aligned grown part;
   - the trained-stack leftovers (HDEPTH for gradient-based histories, attention with growing heads or at α = ½,
     mixed optimizers; the finite-horizon Adam restriction is done): P0.7.4. HDEPTH's right side is not shown
     nonzero on any witness (needs a positive-probability Gaussian argument);
   - Lean audit leftovers (task 58):
     - the desiderata read `Claim.unattained` only; ATTAINS `upper_only` rows whose reason names no emitted assumption
       (the `_TIES` rows of add / bias / lerp / mul) still count as attained. General fix: `_attained_change` /
       `unattained_gradients` consult ATTAINS and require each upper-only reason to cite an emitted `Stated`;
     - unproved, stated: Muon's matrix Daleckii–Krein step and `readout_coherence`'s concentration (`first-step
       coherence ratios`); the executed fixed-eps L2 norm's training (only its ε = 0 init is proved); the O(1) step of a
       running second moment with b2 moving and b1 != b2 (`moving-beta step bound`, false for a spike after zeros);
       product change moments, both directions, for every product (`product change moments`);
     - `act_lipschitz`'s quantitative constants used by `OpBound` are the declared, grid-checked ones (Lean proves
       finite constants ≥ them);
   - extend pinned-override certificates beyond the adapter residual/init: certify the per-parameter structures of a
     pretrained derivation on the adapter stack and a case where an override changes a rule;
   - composition theorem (tasks 70–72, `docs/formalization.md`): 62 open obligations in prose (`python
     tools/absint_queue.py <file>`), none local; each needs a fact no certificate carries (`FACTS`); next:
     `contract_gaussian_moment` (scores of distinct q, k: a joint law); then keymask → softmax, which does not
     compose yet: the shipped window / blocks masks give ragged visible rows (blocks: empty rows, NaN in torch)
     while `softmaxFixed` needs K per row, and keymask's visible-only exec is not torch's tensor (masked zeros kept,
     attend reads all keys) — needs a softmax over ragged rows or a keymask model keeping the zeros; only an
     unmasked or built-in-causal softmax feeds attend today; a norm law (m4) unlocks mul after a pre-norm; a growing one-hot lookup (an index-input
     certificate); causal softmax over growing keys (a log factor, findings 2026-11-05 "Task 72"); position independence: positions are implicit in the IR (`graph.py`), so neither the lineage nor the
     sources can name one. Design: per-position-iid graph inputs declared (INDEPENDENT_POSITIONS becomes an input
     property); lineage pieces gain a position region (own: position p reads p; attend, pool, position_reduce,
     shortconv, delta_rule spread over positions), one rule per primitive (≈40); sources become (name, position)
     pairs with shared weights in every position's set, so positions are independent only conditionally on the
     weights: position_reduce's orthogonality then needs conditional independence given the weights' σ-algebra and a
     centred conditional mean (a conditional gmix), a new `Sources` form and a re-proved reduce obligation; dropout
     masks as sources (named by the op's output; needs a node index in `FOp`); the step queue's gmix needs for
     entrywise products are met by m4 now, but its change certificates carry no law; an aligned update over inputs
     x_s ≠ x0: a lower bound needs a non-cancellation hypothesis on Σ_s δ_s⟨x_s, x0⟩ that does not assume the conclusion; a live linear op on a
     changed input (`linear_step_sum`); order lowering (Lyapunov) so a higher-order input change certificate is not
     UNKNOWN; `Node.stated` is the primitive's `assumes`, not its variant-dependent `stated` override (overrides on
     linear, norm, attend, residual, …; sound, less faithful); depth_stack / depth_push step rules certify the
     read share, not the executed change;
   Coverage of new primitives: P0.8.
3. **Nondegeneracy through primitives** (workstream F):
   - init positivity: the survey (`python tools/positivity_init_survey.py --no-frontier --models
     deep_normalized_alpha_half,deep_normalized_logit`) has 0 blocked rows (`normalized_residual_forward_lower`, stated
     `init stream/branch orthogonality`). Open:
     - a finite-width cross-moment bound; norm eps dominance per op from the solved scales (stated today);
     - structural conditions for a nonzero attention common component and equal second moments of each concat-gradient
       slice (no surveyed init row needs them); concat backward slices in nondegeneracy reports;
     - the frontier survey (112 min; run before task 25 landed, rerun) failed only on MoE router reads (deepseek_v4,
       deepseek_v41, kimi_k3, kimi_k3_residual under muon / dual / hyperp / moonlight: ray experts = 1);
     - retain the proved upper-bound-only lerp decomposition term;
   - analyticity plus engine-generated interval certificates checked in Lean for training
     ("Θ(1) from step k");
   - coefficient certificates: 105 of 121 certified (`docs/done.md`); the kernel checks interval arithmetic of
     Python-built trees, not that the number is the network's coefficient. Lower ends below 1e-20 are reported, not
     hidden (a test pins the list): `mu[W_v]`, `mu[W_o]` of both transformers (ms(x̄) >= ms(x)/K at K = 2^16, squared
     under SGD) and `mu[W_up]`, `mu[W_down]`, `mu[ln_mlp]` of the SGD one (η and the widths at opposite ends), each
     within 13x of the sampled minimum. `mu[W_v]` is Θ(1) at some visible key, not at a given one. Open, in both
     transformers:
     - `mu[W_q]`: groundwork only (`attention_query_backward_*`: no certificate reads it); its softmax floor e^{-2B} is
       ~1e14 loose at d = 64; next is an exp atom and score-tail control (softmax mass uniform in d and K), then box
       keys >= 2, head_dim >= 3;
     - `mu[W_k]`: angle spread E‖P⊥_{k_j} q̂‖², a Σ_j dS_j² lower bound, a rank-K first-step bound, E|G|;
     - `mu[q_norm]`, `mu[k_norm]`: fixed-dimensional norm backward (behind the probabilities' gradient);
     - `mu[ln_attn]`, `mu[embed]`: quantitative branch cancellation of a p_j u gradient and a three-branch sum
       (one-key centred-softmax rows are exactly zero, excluded);
     - `alpha[res_attn]`, `alpha[res_mlp]`: bind through the stream-change row (stated grown-map attainment, P0.7.4);
     - averaged-input reading (`Primitive.averaging`, answered by attend over a softmax row on a prefix of keys): move
       the pre-existing forward `softmax` / `attend` readings out of the certificate builder into their primitives;
       `_averaged_input` takes one shared `theta("keys")` box variable for every averaging op (a second answerer with
       its own key count needs its own variable); `pool` stays unanswered (its weights are one softmax per channel over
       a block, and no Lean claim covers its blocks or backward; a pool answerer needs a convex-weight energy claim over
       an arbitrary probability vector and a per-channel gradient claim); the energy reading
       (`attention_average_energy`, m ≤ ‖y_j‖² at every visible key) fails for `add_zero_attn`'s zero value (m = 0): not
       live while concat's backward stops the certificate, but the hook must narrow it before concat passes `averaged`
       through;
     - the optimizer-response probe (parked 2026-10-10; `adam_feature_learning.md`, unverified): a conditional
       second-moment claim under an explicit nondegenerate residual hypothesis, then changing inputs, multiple queries;
     - the Adam readout brackets (`sigma[...]`) use g ψ(g) >= |g| - eps (`adam_step_lower`); Jensen's
       E[g²/(|g|+eps)] >= (E|g|)²/(E|g|+eps) would remove their side conditions;
     - certify the exact-GELU Adam readout for all base lr: `A(a,ρ) = -E[z (F(s - a F'(s)z/(|F'(s)z|+ρ)) - F(s))] > 0`
       for `a > 0`, `ρ ≥ 0` (ρ in z-units), `s ∼ N(0,σ²)`, `z ∼ N(0,1)` independent, `σ² > 0` from the certificate.
       The SGD reflection proof and the external 1/16 bracket do not give it (findings 2026-10-15 "A symmetric Adam
       shift does not by itself give the readout coefficient"). Missing lemma (conjectured, GELU and SiLU): a reflected
       comparison of s and −s (f(−s) = 1 − f(s)) with radii a|f|r/(|f|r+ρ), a|1−f|r/(|1−f|r+ρ) for ρ > 0, and with
       signs sign(f), sign(1−f) at ρ = 0. The certificate remains conditional on `η ≤ 1/4`;

     - Random-delta/product-law reduction and its small-ball expectation bound (parked after round 7: the Fubini proof
       needs additional assumptions).
     - Paley–Zygmund probability/moment bound, including θ = 0, and a witness.
     - certify the silu / gelu readouts for ALL base lr (the Taylor derivation stops at η ≤ 1/4). SGD target: prove
       B(c) = E[F'(s)F'(s − cF'(s)u)] ≥ 1/16 for all c > 0 on the full product measure (pairing s with −s; pointwise
       reflection / half-line / 5/4 facts and the zero-variance case are known, the conditional-average step is the
       gap), with error-controlled quadrature past c = 10⁴. See `adam_feature_learning.md` (unverified analytic bracket). The Adam target is a different integral (findings
       2026-10-10); state and prove it separately. Gpt-6.1 and gpt-6-astra rounds (2026-10-08/10) did not reach either;
     - discharge the assumptions introduced specifically by readout composition: `init_independence`,
       `readout_mean_lower_bound`, and `readout_term_noncancellation`; the shift claims themselves are now cited;
4. **Tensor Programs Master Theorem, staged** (workstream D):
   1. **Single-matrix Gaussian conditioning completed; see `done.md`.** The original Monte Carlo failure
      remains unreproduced; its root cause is unverified.
   2. NETSOR in probability;
   3. NETSOR⊤;
   4. training (TP4).
   Plus the remaining L2/L3 items in `docs/formalization.md`. Rounds 4-6 done (`docs/done.md`). Open:
   - Almost-sure convergence (task 39, `claims/programs_as.py`): done for general NETSOR⊤ (O(n⁻²)), NETSOR⊤+
     under summable zero-pivot events, NETSOR⊤+ with no rank hypothesis for `StableLipAt` nonlinearities (degree-1
     tests), the MLP programs incl. `_free`, executed networks, blocks. Open: (i) JointPL outside `StableLipAt` and
     tests of degree > 1 under in-probability `RankStableG` only; first missing lemma: rated higher-moment closeness
     of executed and frozen G-vars, ∀ r, CvI I (avg ‖P_i − F_i‖^(2r)) 0 (the operator-norm bound gives only r = 1,
     and running both programs as one doubled program makes it rank unstable); (ii) a.s. for the other frozen-route
     and piecewise limits (Adam, Muon, batch, NormAdam, attention, `netsor_piecewise_master_theorem`, the
     fixed-fan-in `training_*`) and a rank-free block analogue; (iii) O(n^-q) for every q and TP4b's a.s.
     Õ(n^-1/2); (iv) the remaining copies of the in-probability induction (`General/RowCvp`, `General/X/MRowCvp`,
     `Transpose`, `NonSmooth`, `cvp_norm_parG(M)`, `Stab.gvars_msApprox`) are not yet `ProbRate` instances, and
     `Exec.netLawD_run_bad` repeats `NetLaw/Transport.netLaw_tendsto_unused`'s read-off;
   - **Engine soundness (task 43, `Soundness/`; `docs/formalization.md`).** Proved at every depth (`stage1_all`) for
     strictly increasing C¹ φ, odd or one-signed, one step, plus the shipped-lr facts at x* (`shipped_xstar`). Open:
     (i) more than one step, batches, the shipped lr in the lexicographic part (it does not transfer, findings
     2026-11-01), the shipped step's desiderata at x* (needs the gradient-RMS ratio to converge in probability);
     (ii) activations: relu (kink: needs a no-atom route), gelu / silu (non-monotone: new integral sign proofs);
     monotone φ taking both signs without being odd is false at one constant; (iii) residual depth α, other
     optimizers, other graph classes (`EndGoal` is a schema); (iv) the `LocPolyF` adapter (`RatesJoint.lean`):
     restate `LocPoly` for `Fin r` parameters so it can go; (v) `keeps_sign` is False for one-sided / blocked SOAP
     (u·sign(v)ᵀ on paper, but no executed step to check it against).
   - About 200 other claim `statement`s are over 1500 characters (`claims/*.py`, e.g. norm_limit, prenorm_limit,
     residual_limit, trained_*, attention_*, muon_batch), mostly proof sketches the Lean module docs already
     carry: trim them as #51's Adam / Muon / batch claims were (scope, hypotheses, engine tie, one "not covered" line).
   - Adam limits need no pivot or rank hypothesis (frozen ideal program; ε > 0, degree-1 tests and moments): MLP,
     batch (any inputs, cancelling classes included), NormAdam (ε_norm ≥ 0; ε_norm = 0 needs |act| ≥ m > 0 on a
     half-line, `norm_mlp_adam_eps0_limit`) and attention (every S, d, T, loss with Lipschitz ℓ', row averages;
     `attention_adam_limit`, `attention_adam_avg_limit`). Open: degree ≥ 2 tests of h2_t without pivots (TailUI, below);
   - Muon limits need no pivot or input condition either, given ε0 > 0 or τ*_w > 0 (at ε0 = 0 only under `*_pivots`;
     frozen route; act, act', ℓ' Lipschitz, act' bounded), batch and B = 1, trained averages included. ε0 = 0
     without τ*_w > 0 can fail: a single one-step witness (act = id, squared loss, target 0) has no limit (`muon_eps0_degenerate_no_limit`, network law
     `muon_eps0_network_law`, `muon_tau_alternative_needed`), and there the limit program does not determine the
     executed limit (`muon_eps0_degenerate_undetermined`). The boundary is not characterised: τ*_w > 0 is sufficient,
     not necessary (ℓ' ≡ 0 converges);
   - Adam ε → 0: ε > 0 cannot be dropped in general (one witness: tanh, squared loss with target 0, T = 1; no limit at
     ε = 0 though every ε > 0 gives 0; `adam_eps0_degenerate_no_limit`, `adam_eps0_network_law`; ℓ' ≡ 0 converges).
     Done: at T = 1 and ε = 0 the limit exists when ℓ'(0) ≠ 0 and act, act' vanish only on null sets (the sign update is
     a piecewise program, `netsorPW_master_frozen`; network law in the same claim, `adam_eps0_one_step_limit`).
     Open: T ≥ 2 (Adam's m̂/√v̂ of a longer history is not of product form). Missing: an a.e. version of
     `Outer.outer_lln` / `OuterClose` for the bounded 0-homogeneous Q = m̂/√v̂ (|ΔQ| ≤ C‖Δ‖/min‖a⊙b‖) with
     (ρ⊗ρ){a⊙b = 0} = 0;
   - batch pivots, now structural facts only: nonzero for sign-distinct tanh inputs (`adam_batch_tanh_dependent`),
     zero for a cancelling class (`adam_batch_cancel_pivot_zero`), nonzero for a non-cancelling inconsistent class when
     the aggregated ℓ' avoids 0 at every f*_(t,u) (witnessed for every T at small η). Open: that avoidance in general.
     ReLU batches: no pivot condition (`batch_relu_mlp_t_steps`, piecewise frozen route). `KinksOK` is discharged
     under nonzero inputs plus FwdFresh and BwdFresh, pivot-like conditions on the limit Cholesky factor, sufficient
     only (`batch_relu_kinks_ok`, `batch_relu_mlp_t_steps_fresh`, `batch_relu_network_law_fresh`); at T = 1 it holds
     iff every input is nonzero (`batch_relu_kinks_ok_one_step`, `_one_step` limits and network law). Freshness is
     witnessed for B = 1 at every T, B = 2 at T = 1 (not needed there) and B = 2 orthogonal inputs at T = 2
     (`wit2Cfg`, `batch_relu_fresh_witness`: the first witness where the `_fresh` limits are new). Open:
     (i) non-orthogonal B ≥ 2, T ≥ 2 witness, first gap `zG_update_later` (proposed name): moving ξ_j shifts a later
     same-class G-var z_i by L_ij λ_j L_jj Δ when no direction between j and i reads ξ_j; a two-coordinate direction
     that moves z_(b1) against z_(b0) so h1_2 stays fixed needs it (cholL(f3, f3) ≠ 0);
     (ii) freshness-free T ≥ 2, missing `relu_batch_rows_pl` (proposed): ξ ↦ h1F(eg(zE a ξ))(eg(mst a)) s and h2F are
     continuous, positively 1-homogeneous and piecewise linear on a finite polyhedral fan (moments and ℓ'(m*) are
     constants), and `relu_batch_rows_not_flat` (proposed): no linear piece of h1_s or h2_s vanishes on a nonempty
     open cone. The second is the gap: freshness fails when a step cancels (observed, not proved) (a repeated input with ±labels, or
     ℓ'_b(f*_(t,b)) = 0), and nothing in the repo excludes an exact cancellation on a cone;
   - Adam + ReLU: the instance act' = step(var 0) of the act-generic limits (MLP, batch, NormAdam; frozen piecewise
     route, no pivots; act unbounded, act' any bounded Lipschitz piecewise expression without atoms, `KinkFree`).
     Done: one input (`adam_relu_t_steps_limit_momentum`); batch Adam under pairwise disjoint nonzero input supports,
     a proof device (`adam_batch_relu_limit_disjoint`, `NullTop` by relu pivots, one-hot witness), other batches
     conditional on `NullTop` (`adam_batch_relu_limit`, `adam_batch_relu_limit_network_law`); NormAdam with a trained
     or a gain-only (η = 0, η_G ≠ 0) net for ε_norm ≥ 0 (`norm_mlp_adam_relu_*`); network laws. The devices need ℓ' ≠ 0
     only at the limit outputs, so the squared loss with a nonzero target meets them at T = 1
     (`adam_relu_squared`; f*_0 = 0); for T ≥ 2 later outputs would have to avoid the target. Open: dropping ℓ' ≠ 0
     (first gap: the forward pivot of fI t when ℓ'(f*_(t-1)) = 0); `NullTop` for overlapping supports (the disjointness
     device fails, counter-direction x_b = (1, 1), w ∝ (1, −1)); batch Adam at T = 1 for any nonzero inputs, missing
     `adam_batch_null_h2_one` (proposed): P(h2*_(1,b) = 0) = 0. Unlike SGD's private `null_h2_one`, the readout
     coordinate enters nonlinearly, h2*_(1,b) = ℓ_b + ξ_d GD_b − η ∫ adS₁(ξ_d κ_b) y_b dρ, so it needs Adam-layout ports
     of `zdot_step0` / `zE_fwd_ind` / `zdot_bwd` and `outer_halfline_analytic` (proposed: x ↦ ∫ adS₁(xκ) y dρ is
     real-analytic on each open half-line and → 0 at 0). T ≥ 2 additionally needs no atom of h2*_(t,b), where ξ_d enters
     through v_(t-1) = ξ_d − η Σ adS(…); no lemma identified;
   - fixed-rank LoRA onset: derive the displayed fixed-gradient recurrence from a scalar loss; identify the squared-norm pushforward with a named scaled chi-square law; connect its moments and a nondegenerate Gaussian witness to the recurrence; prove executed two-step Adam adapter updates and noncancellation; expose the engine's generic output-change decomposition and check its cross-term for nonzero update exponents; extend fixed upstream gradients to changing-loss histories and the adapter stack; formalize engine step-dataflow and transient propagation; the representative-stream mismatch remains under P0.5.24;
   - NETSOR⊤+ without rank stability (task 40, `claims/no_rank.py`): for jointly PL programs every degree ⇔ `MomBdd`
     (G-vars and inputs), and `ZdotMom` ⇒ `MomBdd`; both proved under `RankStableOpp` (every program using each matrix
     in one orientation, every rank-stable one) and for one μP SGD step (`netsor_mlp_sgd_step_all_degrees`). Open: (a)
     the first missing lemma, conjectured, not shown necessary (Ż terms could cancel): JointPL φ ψ → `NoRank.ZdotMom mat
     tr (xM σ φ ψ) K` (`NoRank/Zdot.lean`), i.e. bounded moments of every Ż term ⟨a_t, x̃^k⟩_n q_t (a_t the executed
     answer of use t, q_t its unit direction, k a later use of the opposite class). Outside `RankStableOpp` it fails
     term-wise when t, or an earlier use of t's class, has a zero limit pivot and a nonzero empirical one: q_t can be
     spiky (tent of width |m − m*|; T ≥ 2 SGD steps with ℓ'(f*) = 0 are the training instance), while √n |⟨a_t, x̃^k⟩_n|
     stays O(1) in numerics (`tests/test_claims_no_rank.py`). Sufficient, both proposed: (M1) |⟨a_t, x̃^k⟩_n| ≤ B_n (π_t
     + n^(−1/2)) with B_n tight (π_t the empirical pivot) and (M2) bounded moments of π_t q_t. TP3's NoRS proof has the
     same gap (findings 2026-10-31). (b) The mean-square stable route (`MsStab`, not jointly PL) gets every degree only
     from `MomBdd`, proved there only with one orientation per matrix; with transposes it reduces to `ZdotMom` as well
     (input mean squares are bounded with no orientation hypothesis, `bddInProb_ms_xin_stable`, so `momBdd_of_zdotMom`
     and `stable_master_all_degrees` compose); open even for rank-stable programs, since `RankStableOpp` ⇒ `ZdotMom`
     uses joint PL;
   - **Parked 2026-10-22:** TailUI (degree ≥ 2 tests) for Adam's h2_t. Done: δh2_t and every non-h2 quantity at every
     degree under `Reg`; h2_t (t ≥ 1) under nonzero transposed pivots, and for the whole class of
     `adam_transposed_pivots` (`adam_net_avg_all_degrees` (3), tanh witness (4), network law
     `adam_net_avg_all_degrees_network_law`). `Reg` bounds act, so relu, SiLU and GELU are outside regardless; the pivot
     route covers injective act with act' ≠ 0 (tanh, logistic, erf). Open: h2_t pivot-free, which only adds bounded
     non-injective act or act' with zeros. Missing lemma `adam_fwd_gvar_mom` (proposed name, not a declaration): the
     2r-th empirical moment of the forward G-var W_0 x1_t/√n is bounded in probability without bounding the inverse
     empirical pivots of the transposed uses, a finite-width Stein / CLT-rate bound (mean-square closeness to the
     frozen program transfers no higher moment).
   - NormAdam (`norm_mlp_adam_*`; trained gain, ε_norm = 0 and relu done): ε_norm = 0 needs act bounded away from 0 on a
     half-line (a proof device for a δ-uniform moment floor). Open: batch > 1. First missing piece is the program, not a
     lemma: `NormAdamBatch.Cfg` (proposed; per-example moments μ_(t,b), τ_(t,b); the gain's and W's batch-mean Adam
     outer terms in the `AdamBatch.pairP` form) and its executed identity, the analogue of `adam_batch_executed`. For
     relu with a trained gain the shared gain g_t moves with every example's backward coordinate, so earlier same-step
     forward inputs move along every candidate coordinate; missing is a no-atom argument for h2*_(t,b) that avoids a
     fresh Cholesky coordinate (cf. the ξ_d-section argument above);
   - Unify the Adam program forks onto `AdamNet` (task 44's generic IR, the target; none of the four forks is ported
     yet: `Programs/Adam`, `AdamBatch`, `NormAdam`, `AttentionAdam`: `Consistent` up to 79% identical; `zV`,
     `PairHyp`, `pw_idealZ`, `KinksBelow`, `kinkFree_step_iff` / `NullTop`, `genPW_rowF/G`, `piv_all` ×3, the rowF / rowG
     by-cases) and the `InProb` `ToZero` / `ToConst` / `SCl` against the `CvP` algebra. Pre-existing forks; the relu
     work added `RowPW` / `IdealPW` / `Exist` to each;
   - Universality beyond Gaussian init (done: `docs/formalization.md` "L4 — universality"). Open, each with its first
     missing lemma there: relu² outside layered programs; arbitrary rectangular ratios and Stiefel; Lipschitz φ under finite moments;
     relu SGD; Adam, Muon, norm and attention training; a nonzero trained-output limit; Haar with transposes (free
     probability). Vector-like parameters are not universal (limits change), so never provable.
   - Finite-width rates (task 46; formalization.md "L4 — rates"). Usable proved widths exist for chains and residual
     MLPs at init. Open: pre-norm residual (missing: an inverse-moment bound E 1/ms(h) for the normalised stream);
     attention at init (positions share matrices: a Cholesky coupling with pivots, and softmax reads width moments);
     log(1/δ) (missing: a sub-exponential Bernstein bound in Mathlib); relu training rate (missing: a margin form of
     `KinksOK`, E[1{|κ*| ≤ s}·w] ≤ c s, and the margin-aware rate LLN; ~3k lines, constants still astronomical);
     a rate at a zero pivot of a reused use (missing: a moment bound on 1/L̂ there); a training-coefficient width
     (missing: exact limit moments of the engine's training program; `tp/` is Monte Carlo); the general theorem stays
     exponent-only (its Lipschitz constants compound through products per instruction); a model with an op
     `predicted_rms` refuses (`GraphModel.unpredicted`, e.g. a matrix tied across depth) certifies nothing, even
     upstream of it (refuse only the unpredicted ops among a program's steps: needs a partial prediction); `Scale.netsor`
     gives `Combine((factor,))` also for a fixed table (`buffer`, `table_value`, e.g. a 0/1 mask), reading an entrywise
     table product as a scalar multiple;
   (ε = 0 and α ∈ [½, 1) depth-uniformity for pre-norm: done under stated conditions, remainders under P0.7.4.
   Dimension classes and per-head blocks: done by cloud wave 2 (T10), remainders under P0.7.2.)
   - Task 56: proved fixed natural CDC sizes, rank-stable class averages, literal iid channel law, every-degree
     smooth iid universality, scalar Gaussian/adjoint-regression representation (rank-stable Gaussian NETSOR+ too), executed rectangular
     ReLU MLP/broadcast-stack forward and transpose-cotangent limits, genuine moment feedback, and nonlinear SiLU
     universality (`claims/vardim.py`). Real ratios `n_c(m)/m → ρ_c > 0`: limit E ψ(Z_ρ) for Lipschitz programs and
     degree-1 pseudo-Lipschitz tests (energy x²), with pseudo-Lipschitz moment feedback by freezing (`cdc_master_real_ratios`,
     `cdc_plus_master_real_ratios`) and pseudo-Lipschitz programs of any degree (`netsor_master_vardim_real_pl`). Open: uniform moments with
     moment feedback (RMSNorm without ε, degree > 1 tests combined with feedback): `Energy`'s estimates,
     `continuous_execute` and `Clip`'s defect must carry the moment channel (|μ| bounded on the operator event,
     W-Lipschitz moments, clipped moment arguments); freezing gives only the frozen program's moments. Inputs with
     initial arrays. Lʳ for real r (Lyapunov from the natural case; not stated).
     Layered Stiefel: rectangular Gaussian–Stiefel coupling;
     transpose reuse: a separate law; growing/shrinking ratios: uniform moment bounds. Scope in `docs/formalization.md`.
5. **TP limit calculator follow-ups** (the calculator is done: `tensor_engine/tp/`, `provenance.py`). Open:
   - Rank regime: every `rank="auto"` reads r = min(R_base, b_in, b_out) at the base counts (`calculus.read_rank`,
     task 64, `docs/done.md`); defaults are "full". (c), (d)
     and the TP check against `Structure.FLAT` are done (`docs/done.md`; FLAT fails wherever the counted rank grows at
     the tests' fixed B P, findings 2026-10-29). Open:
     - a TP test where B P grows with width, so FLAT can hold with a growing counted rank;
     - the per-direction polar premise fails in the TP limit (findings 2026-10-25: grouped blocks from step 1, every
       graph from step 2): derive whether a sub-a^-K tier can change an exponent (in the limit it carries a constant
       share of the update);
     - `Orthogonal(branch="linear")` (crossover r ~ a^(2K) ≈ 2.4e5, absolute) is validated on the executed map only:
       no dense run reaches it; at fixed K the polar default is a finite-range premise (exact only with
       K >~ log r / (2 log a)); `UnitRMS(by="shape")` over it derives under `NOMINAL_SHAPE_RMS` but does not execute
       (executed polar below a^(2K)); no executed-optimizer check that its lr gives a Theta(1) output change on an
       injected sub-a^-K spectrum; a spectral `Dual` meets the same crossover but has no linear branch (it states the
       polar premise);
     - (e) leftovers of the shared reading:
       - the lag lift (`calculus.LAG_LIFT`, `lag_count`) is derived for Muon (and Dual's spectral step, UnitRMS by
         shape) and matched to execution; Shampoo's needs the group's base betas, unknown at derivation (formula only
         in its test oracle); SOAP has no per-lag response (its v stays in pre-refresh coordinates: carry v across
         refreshes?); Balanced / Sign-Muon / other wrappers and grafts mix or rescale lags (L undetermined);
       - lifted rank crossings bracket L(R)·R on a 2^(1/8) ratio grid up to R = 2^40, then take L settled at L(2^40)
         and add any later meeting in closed form; two meetings within one grid step are missed: an exact root count
         needs a bound on dL/dR; the lift interval [min(1, inf L_t), sup L_t] is proved for R ≥ 5.9e4 and computed on the
         grid below it;
       - an undetermined lift (Shampoo, SOAP, NorMuon, Sign(M), grafts) or a drifting input-set cap
         (`INPUT_SET_DRIFT`) gives unknown crossovers past step one, so those optimizers' later-step rows are
         undetermined, not compared: deriving their lifts would recover them;
       - L's horizon exponent in `sde.schedule` (0 for Shampoo under joint slow clocks, ~1 for polar Muon below
         a^(2K)): until then a counted rank under non-fixed memory is refused in `parameter_schedules`;
       - blocked transforms refuse "auto" (blocks have no base size); BatchNorm's running-stat tables are uncounted;
       - conformance primitive cases `depth_read`, `grouped`, recurrence heads (measured past their crossover) and
         routed `W_gate` ("auto" refused: its k/N share shrinks along experts) still run Muon at "full";
       - `step_constants`' gradient law has a flat backward spectrum (no readout spike: Muon's step above R reads
         10-30% low) and ignores the input-set cap (findings 2026-11-04);
       - the release gate reads rows resting on a rank "above" crossing undetermined (not identity), even measured
         wholly above an exact crossing;
       - Muon with R below the fans: the step-one regime holds nowhere past step one (lift ≈ 140 moves the crossing to
         the base): derive a later-step regime (the lifted rank L·R, capped by the fans) and ship it for steps ≥ 2;
       - the measured crossover location resolves only 4x for Muon / Dual: their lines meet at 55–57 because the
         quintic's share of a readout-spiked spectrum is not derived (findings 2026-11-04); deriving that share (or
         `step_constants` with the readout spike) would make 2x resolvable;
       - Lean checks the exact-rank gain (`updateGains_flat_exact_sound`, a witness) but not that `read_rank`'s r is the
         executed update's rank (the upper bound needs no rank fact); that rests on the differential and the measured
         tests;
   - r^-1/2 fluctuation corrections: Task 55 proves joint first-layer iid-row statistics, fixed-depth single-input MLP
     hidden statistics for finite pseudo-Lipschitz test families, and fresh fixed-dimensional `GenX` readouts
     (including hidden transposes/reuse), with explicit covariance and a
     Lipschitz readout rate. `LimitModel(fluctuations=True)` samples a conditionally Gaussian fresh readout with empirical
     Gram; its Monte Carlo error vanishes with particle count (linear witness excess kurtosis `6/V`). Runtime unchanged.
     The hidden-statistic covariance includes propagated kernel variance. Nonhomogeneous shifted-tanh/cosine has a
     nonzero propagated contribution beyond layer 1; the joint energy/next-statistic CLT is proved at every depth.
     The independence assumption in `moment_fluctuation`'s RMS for deeper-layer, growing-output zero-limit moments
     has neither a proof nor a counterexample.
     Proved: multi-input Gram fluctuations of layered programs jointly with the next statistics, singular kernels
     for C² maps and tests, and history statistics of used-once NETSOR programs (`netsor_clt`). Open: singular
     kernels with non-smooth maps or tests (the finite-width Gram stays in the face ker K ⊆ ker Q_n, so the missing
     pieces are that invariant and the gradient along the face, ½ Cov(ψ, (K⁺X)_a (K⁺X)_b)); netsor_clt at zero
     limit variances; multi-input history programs (k vectors per instruction);
     one SGD step (`sgd_fluctuation_expansion`, shared-weight update/readout terms); centered transpose statistics
     (`resampling_fluctuation_expansion`, projection/Ż fluctuations); Berry–Esseen (`conditional_be_step`, conditional
     third moments and smoothing); growing-output moments
     (the engine keeps their CLT term since findings 2026-10-25; unproved), and a nonzero LLN moment's own relative
     r^-1/2 correction (dropped). Engine-side open:
     - a sum reading a derived source with its base (sum_i Y_i^2 through S x S@i), or a map renaming a derived
       source's axes, raises: the correlation is not carried;
     - base sources are matched to axes by dim name: after growing-heads `merge` every d_model source reads as
       varying along the merged coordinates (upstream d_model-only sources could give a wrong zero) and its VJP
       drops them along heads; raising breaks every growing-heads transformer; fix: per-node renaming of sources;
     - backward and update CLT terms drop all parity (`{}`); zero means parity cannot see are read as the LLN;
     - unequal growing sides: W^T's Z-dot (2 skew) is not checked at finite width (its Gaussian part and the forward
       Z-dot are);
     - attention with heads and head_dim both growing raises in its backward (dq = ds_h k_hd reads W_q and W_q@heads);
     - copy_sum with a growing slot matches finite width at step 1 only under the limit's relu mask
       (`test_growing_slot_step_one_relu_mask_is_pre_asymptotic`: no Taylor correction for a nonsmooth map);
   - Damped first steps (`damping`, findings 2026-10-12; reporting the generic first-order assumption and structural
     unknowns is done).
     Open:
     - wire the opt-in observer (`experiments/damping_observation.py`) into both preregistered runners, then execute
       and report the committed damping-history protocol; no result is claimed;
     - the INIT reading (`broadcast_parameter_means`, `training_only`) drops the per-copy Stein term that a normaliser
       with a coherent radial cotangent (output read by an init-coherent contraction, e.g. a tied head) adds to a
       broadcast gain's init gradient (findings 2026-10-25; derived; measured Theta(1) relative in width, ~L^-2 in the
       coherent / incoherent ratio over depth, not derived). Derive the exponent in the general rule; then
       `test_tied_qk_norm_damping_pins_the_init_reading_defect` changes (and the onset assertion in
       `test_tied_head_logits_are_order_one_at_init`);
     - TP tests run at virtual 64 for cost; a per-copy mean of ~0.1 sd sits near that null-test floor and is detected
       by chance (findings 2026-10-25). Other virtual-64 verdicts are not audited for such weak means;
     - explain PR #5's damped mHC recovery; the Sinkhorn gate's structurally vanishing first derivative leaves its
       built term undetermined;
     - a statistic that isolates the built term once the retained one moves (g_k - g_1 does not).

   - longer-horizon depth checks in the limit, at a small `Trace.fill` (the four-step slopes are explained, findings
     2026-10-13);
   - `unit_scores`: derive damping applicability for retained lower-order gradients (structural onset covers exact zeros
     only); shared TP damping defaults and exact changed-row regressions are done (`done.md`, 2026-10-10).
   - Cloud wave 2 (T11, T12; `docs/done.md`: every primitive has a limit, the Monte Carlo residue is removed at its source and
     the null threshold derived, the four frontier replicas show no TP-larger row, the limit's per-step cost is constant). Open:
     - zero means the limit still resolves statistically. Exact now (findings 2026-10-14 "A normaliser's radial
       identity makes weighted reads of its input exact"): a weighted sum's (mix, gain) weights against a normaliser of
       its output, with every radial-VJP combination retained in `WINDOW` for fixed-output norms. Epsilon radial terms
       are retained exactly at their exponent order, with per-slice leading-monomial crossovers reported only as
       diagnostics. Open: growing L2's width-dependent true-sum epsilon;
       graph-input and Stein zeros need a symbolic dependency DAG (and Gaussian integration by parts for Stein);
       deviation and broadcast moments need copy covariance; Sinkhorn projection cancellation needs symbolic projected
       cotangents; scalable exact multi-input smooth-map VJPs beyond degree 12 remain open (the exact path costs
       exponentially many evaluations in the degree);
     - value symmetry of copies, remaining class A: the executed positive-epsilon row residual still needs a
       growing-axis scale; optimizer state beyond the first sign / Adam step is undetermined (P0.9, copy onset);
     - certified null test remains open: tape conditioning can couple particle rows and the carried global parity proves
       neither row independence nor conditional sign symmetry, while a first-order Edgeworth bound is invalid at V = 8;
     - the particle-noise verdict (`nulltest.particle_dominated`, findings 2026-11-04) tests only rows larger than the
       engine's order: power 56/60 on the dropout residue, level 6/120 at nominal 0.05 on a boundary row, both at a
       one-row family. Open: agreements are untested (a residue at the engine's order over a smaller true term); the
       level at a multi-row family's per-row quantile ALPHA / m; a distribution-free bound (Student's law is
       assumed); re-run the tied transformers' `unembed` step-2 rows (`STALE_NOISE`, 48 replicas of 7-minute runs);
     - `compare`'s `Row.floor` never reaches parameter-gradient rows: their sums are keyed `<param>__<layer>`,
       matched against the row name without the layer suffix;
     - run the frontier replicas at P >= 64, V >= 8 and two or more training steps after deriving a fill-to-error bound;
       re-measure the DeepSeek replicas;
     - SGD sized by the largest gradient of the run is done (`ParamResult.grad_peak`, stated `SGD_PEAK`); open: the *tail*
       (a normalised scalar-times-vector read at the first position has E[1 / |o|^2] = infinity; the delta rule's output
       gradient is heavy-tailed, max / median 40-2500 over (position, head) vectors, largest at the first position, and
       its RMS over n heads grows like n^1/2) is not an engine quantity; it matters for RMS-based comparisons and ε, not
       for the projections' step (also P0.9, delta rule);
     - a limit computation that reaches hundreds of steps: the particles must resolve every Gaussian direction the run creates
       (`Trace.fill`, reported, not corrected: at fill 0.75 four Adam steps doubled per-step changes, findings 2026-10-13
       'Four-step TP depth slopes were a particle artifact and a layer-average transient'; hundreds of steps need n ~ 10^4-10^5 for an MLP, far more for a GPT), so a DMFT-type kernel recursion with exact response
       functions, or truncation with a proved bound on the dropped energy. Parked 2026-10-22; the missing piece is the self-consistent
       single-site sampling of the two-time covariances and responses over the engine graph.
6. **Cross-architecture validation** (first pass done, `docs/done.md`; the project's end goal). Open:
   the open items below are packaged for JUPITER (`experiments/p06_jupiter.py`); not yet run.
   - explain HyperP's small systematic negative lr drift on every vision task (-0.18 to -0.28 octaves per doubling,
     width and depth; findings 2026-10-03) using the sphere-step rank probe;
   - the frontier replicas (P2.17a) and larger / longer runs (P2.17b).

7. **Next formalization rounds: general gaps** (from an external review, 2026-10-03, which started from a
   dispute about GQA-μP's rules). Each gap affects the whole engine; GQA is only one test case. Each item lands with
   an engine change, where it changes a rule, plus a differential test, so the proofs check the shipped code.
   **Pre-register:** record the engine's current prediction before the proof exists. Any rule an item changes is then
   a dated finding, not a quiet patch.
   1. **Derive the propagation reading instead of choosing it** (derived 2026-10-04, T9, `docs/done.md`). Open:
      - the share derivation and `copy_common` are engine computations, not Lean theorems (the injected sweep is not in the
        Lean sweep model);
      - GQA's copy sum: T12's limit agrees with the derived reading at the init scale (51 rows, 0 bad), but the training-scale
        coherent sum over the query heads is not reached within 3 steps, so `copy_common` (a permissive structural rule, with a
        stated entry) is unconfirmed there: refine it (which consumers build a common part) or derive the common part's size;
      - the tied blocks' near-identical-inputs assumption and the partial coherence of the tied gradient at branch L^-1/2
        (measured L^0.38-0.71 against the coherent L);
      - broadcast parameter sums combine per-use axis-sensitive structural zeros or stated, user-overridable mean
        exponents with noise before shared uses are aggregated; open: derive nonzero means from explicit loss-gradient
        contracts (including cross-entropy) instead of stating them (a bias constant along a non-last keys axis is
        conservatively not seen as invariant);
      - the share's constants (coherent coefficient b ~ 1e-3 .. 1e-2 in GQA's K / V and tied heads) are not predicted: only
        the exponent is derived (item 6);
      - rectangular Z-dot: `propagation_zdot` (fixed-ratio case of `propagation_split`'s coherent term, never above the
        CLT term) is read by no rule; fans growing at different rates rest on `propagation_split` (operator norm), which
        `rules.propagation_gain` reads; beyond exact ratios: P0.7.2 item 4;
      - uniqueness of the share fixed point beyond the contraction class (consumers coupled through one tensor's total);
   2. **Rectangular weights and per-head blocks in the master theorem** (done 2026-10-04/05, T10, area `Blocks`, `docs/done.md`).
      Open:
      1. T >= 2 steps with a trained stream / readout: done under Adam (ε > 0) for the square regime (head_dim = d_ff = n,
         H fixed; task 44, `docs/done.md`). Open: the block regime (fixed head_dim, heads ∝ n: rank stability of the
         training program, or a hypercontractive L^p bound, or equicontinuity of the frozen-program averages; first missing
         lemma: the finite-T block unrolling with its finite-pivot rank bound), SGD, GQA / MQA training, S -> infinity, a
         trained witness on the random stream. Task 44 leftovers: the lower bound at a fixed lr (proved only below η₀);
         W_Q / W_K at t >= 2 (expected O(η²): needs the lr derivative of the limit, `AdamNet.lr_deriv` (to be
         written), and a dP_1 not constant across keys at a witness); G3 at practical widths (it binds only for
         n ≳ (C/ε₀)² by a heuristic estimate: a finite-width rate); d_ff ≠ n; degree > 1 tests; a per-position (not summed) lower bound;
      2. MoE: T >= 2 steps, a trained stream / readout, Adam, sigmoid / unnormalised gates in training, a Lean witness for the
         trained statistics, top-k over a GROWING number of experts with a capacity fraction (the threshold is an empirical
         quantile: needs its convergence, then `block_master_stat_piecewise` applies), the exact selection frequency k/N
         (exchangeability), the shared router with d -> infinity, exp-softmax normalisers over a growing number of experts;
      3. GQA / MQA: unbounded MQA statistics (truncation), MQA / GQA with the random stream, GQA with a rectangular key matrix as
         its own block program;
      4. the rectangular Ż (task 33) beyond exact block ratios: its theorems hold for block programs (exact ratios
         d_a / d_b); class programs (`CSpec`) at sizes d_c m + o(m) transfer their averages to the block limit
         (`class_ray_transfer`: Lipschitz φ, no moments), at real ratios only for bounded Lipschitz φ and f
         (`class_ray_transfer_real`), and the class-level coefficient at irrational ratios is witnessed
         (`rect_ray_witness`, `class_ray_witness`), not proved in general. Missing, in order: the class
         recursion with real weights ρ and its identification with the limit of the rational block recursions
         (continuity of `cGram` / `cChol` / `cZdotC` in d / q); for unbounded φ, a bound uniform over the block sizes
         d / q on the energy a block program puts on a vanishing fraction of a class's coordinates (or within-class
         exchangeability of the executed program); class programs that read moments; a bounded nonzero witness of
         `class_ray_transfer_real`;
      5. the random stream: unbounded statistics (uniform integrability), K_o as a closed-form Gaussian integral, joint
         q / k / v / y statistics;
      6. conv channels and sequence length -> infinity as block programs.
      Validation note: MQA models with few key-value heads have a RANDOM init-time limit (spread Var(h)/G for G key heads), so
      coordinate checks of head-averaged attention statistics fluctuate by Theta(1) across seeds at any width. (Engine audit done,
      no change: the unit-scaling attention constants do not assume uniform attention; they are off by O(1/head_dim) at fixed head_dim.)
   3. **Weight reuse and Adam coherence** (the gradient-side twin of 7.1). A reused weight's gradient sums over its
      uses: positions, repeated K/V heads, tied embedding and head, shared QK, tied blocks, tokens routed to one
      expert. That sum's coherence sets the rules.
      - Done 2026-10-03 (T3, area `AdamPositions`, `docs/done.md`): the sign / Adam first step at K positions in a Gaussian
        model, with P_eff = S_qq w / γ² derived. P_eff is defined that way, so this is close to definitional; the P_eff of a
        trained network is not addressed, and the hypothesis of `sign_coherent_actions` (engine finding 6) stays an
        assumption for a backprop-trained network beyond the TP step.
      - Open:
        - derive forward and roles-swapped coherence laws from structural rules and explicit assumptions; the Gaussian
          block model is swap-symmetric, and graph provenance for its covariances is still absent;
        - gradient directions that change between steps / EMA mixing acting as a larger P_eff (still a hypothesis);
        - distinct-structure shared uses are diagnosed jointly but remain outside the population model;
        - see `docs/research/moment_calculus.md` (unverified: reuse statistics, tied-readout self channel);
   4. **Limits along axes other than width.** Every Lean limit is a width limit; round 6 (T1) added depth limits for the
      pre-norm stack (below).
      - Template: width limit at a fixed second axis k, then prove the limit object is Θ(k^e) with e the solver's
        exponent.
      - Done 2026-10-03 (T1, findings, `docs/done.md`): depth for α ∈ [½, 1) in the pre-norm relu-MLP stack. α = 1 holds for
        Adam and Muon and with learned norm gains; α = ½ holds for weight-independent histories (`BSym`), and for
        gradient-based training HDEPTH remains a hypothesis. P0.7.4 propagation routing split; evidence and limitations:
        findings 2026-10-15. Open: the init-map certificate for gradient histories, the residual-to-role excitation
        certificate for non-laziness (response-energy bound (45)), external Theorems 2--5 (separate branch), multistep
        training (the joint ray: task 45's bullet below).
      - Joint width–depth ray (task 45, `docs/formalization.md` "task 45", findings 2026-10-31). Done: α = 1 upper
        bounds (exponents only) for T SGD steps and AdamW (power-law rays) on executed stacks, uniform in n and L;
        step-1 lower bounds given backward alignment; the α = ½ init limit and init backward bound; the
        depth-coherence policy as a Lean predicate (`PrefixSlack`) with its stability theorem; nGPT α = 1 transport.
        Open:
        - the α = 1 trained limit beyond one step: T ≥ 2 (one step is done: `trained_limit_joint_ray_alpha_one`, on
          rays with log L = O(n)); the TP moment
          route gives no rate uniform
          in program length (the backward product doubles the moment order per stage), so it reduces to the L² route;
        - backward alignment at c₀ = O(1) (the lower bounds' θ): neither filtration makes the backward increments
          martingale differences for a fixed readout; with a Gaussian readout the alignment is vᵀMv/n with E tr M/n = 1
          exactly, so missing: the quadratic-form variance, a second-moment bound on tr(M_l)/n − 1, and a uniform-in-l
          tail (Hanson–Wright);
        - α = ½ for gradient histories beyond the linear one-step case (`prefix_linear_one_step_alpha_half`):
          nonlinear blocks, several inputs, T ≥ 2, finite rates; the trained weighted-insertion lemma; α = ½ nGPT; the
          init double limit n, L → ∞ (Euler-scheme ODE q' = c0² F(q)) for the single-matrix `Programs.PreNorm` recursion (not closed at finite n; the
          two-matrix relu block is done, `two_matrix_joint_ray`).
      - Task 54, two-matrix identity blocks: T=1 first-block laziness is Gaussian decorrelation for every
        α∈[½,1] under the bounded-χ/ray hypotheses, not an α-choice theorem; χ≠0 is required with probability →1.
        T=2 separation is proved for matched Gaussian n=L⁴ data and fixed conservative base constants:
        gap/|true linear term| →0 at α=½ (|lin_½| ≥ 2⁻¹⁴c₀²η₀ w.h.p.) and =Θ(1) at α=1, both at one explicit
        point, no finite-depth rate;
        the α=½ absolute gap →0 for all constants; the learned mean is negative Θ(1) at the matched (explicit) constants.
        Open: α=1 at base constants c₀, η₀ = Θ(1) (needs probabilistic signal propagation), tanh blocks.
        A first-block relative witness replaces the misleading absolute-threshold claim. First remaining gaps:
        quantitative signal/propagation bounds for broader α=1 constants/losses, sharp α=½ learned-pairing rate,
        T≥3 learned moments, trained positive response energy, activation remainder, uniform loss/optimum control.
      - Task 57, long training (#80, `Proofs/UniformInTime/`): the executed μP tanh net's width limit holds for all t
        on the small-target basin (η ≤ 1/784, |y| ≤ 2⁻⁷⁹) and for order-one targets (|y| ≤ 1, η ≤ 2⁻⁹⁶⁰), reduced to the
        repo's fixed-time limit, with certified first-step feature motion (claims area `UniformInTime`); under Adam
        for |y| ≤ Y, η ≤ η₀(ε, β₁, Y) ≈ 2⁻⁵³¹³ (ε = Y = 1, β₁ = 0.9; `adam_uniform_in_time`, p8). Open: several inputs,
        all-time rates (`uniform_in_time.md` §8), Adam at a practical η₀ (gaps G1–G3, `uniform_in_time.md` §9).
        #67 follow-up: #75's certificate-horizon sandwich (h ≤ H ≤ 4032768·h, H = Θ((log log n / log log log n)^¼);
        branch `cl-long-training`: Pivot*, Budget*, HorizonInverse, QuantitativeHorizon, RatePrefix, RateHorizon),
        to land after #67 as "certificate growth", not as a long-training result.
      - Open from T1:
        - **HDEPTH for gradient histories beyond task 45's α = 1 T-step upper bounds and α = ½ linear one-step case**:
          extend the external width-first result to multiple steps, or construct a diverging witness. External,
          unverified (`docs/research/hdepth_one_step.md`): a depth-uniform, learning-rate-dependent bound for the
          width-limit analogue of the full propagated channel (grown weights included) after one SGD or first-step Adam
          step, and after two SGD steps for tanh (fixed finite nonnegative block-rate multipliers, positive embedding
          rate; linear, logistic or positive-ε normalised-probe loss) and after two actual-Adam steps on the ReLU stack
          (loss −y, zero or matched ε, no learned gains or weight decay); but initialisation-dependent losses give
          κ = Θ(L) after three SGD or Adam steps, so a theorem must restrict to fixed-data terminal losses and prove a
          drift budget. Also there (unverified): the ordinary-training section (a fixed-loss zero-init counterexample)
          and its 2026-10-16 section (the α = ½ prefix bound for a nonzero-init MLP at one input and one SGD step, and a
          counterexample to per-role lower bounds). The engine exposes whole-channel coherence as a stated policy rather
          than importing the external calculation as a derivation. Open: verification, transfer to the finite-width
          event-truncated statement (needs a depth-uniform Gram error with a loss-modulus term; a 1/n rate is false),
          three or more feature-learning steps, a depth-uniform bound for learned gains beyond one step (shipped pre/post
          channels regression-tested, findings 2026-10-13; the engine's α = ½ rules are the external one-step boundary
          rates, non-lazy through a coherent direct channel, `hdepth_one_step.md` fifth and sixth follow-ups), other
          losses under Adam, the joint ray L ≍ n beyond task 45's cases, and a Lean version.
        - the transformer stack: done at α = 1 for fixed heads under Adam (`prenorm_transformer_trained_alpha_one`, an
          upper bound on the executed stream's displacement). Open: a growing head count at fixed head size (the value
          routes cost a factor H; external: Λ ≳ log n at Gaussian init, QK-norm insufficient, per-head value
          normalisation fixes it); α = ½ (`prenorm_transformer_alpha_half_trained`: the AdamW-trained transformer from the
          prop channel's prefix bound and O(1) own-change depth sums, both still hypotheses): prove them for gradient
          histories. No depth-independent finite-width all-prefix constant exists on an unbounded depth sequence (external, unverified,
          `docs/research/attention_prefix_bound.md`); target the fixed-prefix expectation through the
          martingale-decoupling certificate (open step: a causal-proxy estimate); lemma in `hdepth_one_step.md` (unverified); a finite-horizon $K_\delta(L)$ bound is a
          separate possible target. Lean proves the conditional displacement reduction, two sufficient prefix reductions, the
          sign-symmetric init-map case, and the fixed-rank obstruction. Existing measurements are finite-range evidence
          only (findings 2026-10-14); add a preregistered slope test with uncertainty and held-out depths. Cross-type
          conditions appear width-first; the sign-symmetric
          case is proved only for the init maps in expectation; the own sums need O(L^-½) steps, and under the
          engine's decay an init-forward bound; a positive executed stream-displacement
          witness for both plain and QK-normalised attention (the present witness proves only a conditional bound and
          nonzero parameter steps); a finite-size shipped-path uniformity regression (the former regression used a
          separate network implementation); Muon for the transformer's matrices; RoPE;
        - a nonzero Muon-history witness (the Muon theorems' only witness is the zero history; one astra attempt
          2026-10-22 produced nothing): use the proved shipped
          rank-one formula/nonvanishing result to construct a deterministic non-gradient history satisfying `BSym` and
          `PNBase0`; a gradient history remains the separate HDEPTH question;
          mixed optimizers beyond Muon matrices + Adam
          gains; a model with a separate gain channel (P0.8.4);
        - HPOS for t ≥ 1 of `prenorm_t_steps_eps0` (positivity of the limit norm moments along training): a stated
          hypothesis, discharged only at t = 0, so there is no nonzero-lr Lean instance;
        - external Theorem 4's new parts (general φ, learned gain Γ, explicit F_T / U_T; unverified source). Parked
          2026-10-22 after two astra rounds: missing lemma = executed Adam history (`adamDir`, `adamCSMax`, rates,
          horizon) -> induced operator-norm movement bounds of rectangular A, B and the diagonal gain, with explicit
          dimension factors; then compose with the block bound and give a nonzero growing-depth witness;
        - stream's init-map part (prop) at alpha = 1: `prenorm_stream_init_part_one` bounds it by depth^-1/2 under
          the blocks' sign symmetry only (Adam, Muon; not the gain stacks). Open: a nondegenerate witness that the residual's depth^-1/2 is attained
          (independent last matrices), and a certificate for gradient histories;
        - engine (P0.7.4 partial; init-map / grown-map routing done). Open: derive the near-identity premise
          (`grown-map near identity`) from the residual transform; a two-amplitude recurrence (init maps' part feeding
          the grown maps' part) so `streamClaims_of_blocks` / `ngpt_sphere_bounds_blocks` cover a nonzero head / input
          prop part (they assume it zero; the engine's nGPT prop is depth^-1/2); derive `ngpt_sphere_bounds_blocks`' `hcheck_c` from
          the strict run's `GROWN_RESPONSE` require (it is re-decided there); check it in hyper_residual and depth_push, which
          sum grown-map changes coherently without it; the propagated-channel policy for gradient histories beyond
          one step; attainment of the coherent grown-map sum (momentum, decay, stale state) stays stated. The
          residual's near-identity row bounds the action by the incoming stream change, which the LP holds only as an
          upper bound: the row binds exactly in the evaluation pass, not in the LP. Validation
          only: the cross-layer coherence of grown-map propagation on a small trained pretrained-block or mHC replica.
          Cost: the fourth channel and one more stream-lowering round in `_solve` (runtime: item 12).
      - Next cases: sequence length → ∞ (listed as uncovered), then groups, heads and experts.
   6. **First-step constants from the limit** (step 1 done 2026-10-04/05, T11, `docs/done.md`; the function-space step per class is
      predicted to 0.89-1.18 of measured for Adam at widths 64-512). Open:
      2\. Muon / HyperP hidden class 0.70-0.91 at d 64-256 (cross-parameter coherence with the population correlation, for
         spectral steps whose divergence weights are not positive); W_v1 / W_o1 over-predicted 1.3-1.7 (Adam), W_k under 0.7-0.85;
      3\. the population gradient's input-correlated part for every primitive (the derivative of its output energy; only lerp
         has it);
      4\. the covariance spectra of activations and backward signals from the graph (a probe-measured input today,
         `SpectralProbe`; P2.12; probe-conditioned spectra are validation inputs only);
      5\. first-step rules: single-part fixed masks read the visible-key matrix (top-left aligned), zero key / value / query
         positions the two-class, key-centred row law (`softmax.ScoreClasses`; findings 2026-10-29, 2026-10-31). Still
         rejecting, each needing its own law: joint masks; nonzero constant tokens shared across sequences (a random
         bias_k: position concat); heterogeneous nonzero key variances (softmax rows only); rows seeing zero and
         correlated keys (their common score part is a random offset against the zero keys; drawing it in the moment
         tables would be exact for equicorrelated keys); a causal mask with an always-visible appended slot (the
         frontend refuses rectangular mask semantics with appended positions); rows with no visible key ("blocks");
         top-k (selector-covariance law); sinks (rows are the constant-slot law; `sink_softmax` excludes first steps for
         the joint per-key attention-mass moments of every shared-value and values-gradient term and the sink logit's
         own gradient law); queries off the loss length (`Attend.predict` takes the query count from it); soft-capped
         scores at unequal extents (no record of which queries see each key). A score tensor read by several softmaxes
         merges their gradients without row moments: dense operands take the stated independent rows (not the sum of
         the readers' `ScoreRows`), zero / unequal positions reject. Gaps inside the law: P0.10.3. Feature concat needs size-weighted forward
         marginal statistics and sliced backward statistics; position concat needs a joint cross-part-use law and changed
         position count. Pool likewise still
         needs output position-count propagation (T -> T // ratio while `StepConstants.uses` remains batch * seq_len).
         Other exclusions are route, depth operations, hyper_residual, sinkhorn, delta_rule, tied/grouped parameters
         and four optimizer transforms, each
         with its missing joint law stated explicitly. `step_constants` raises explicit unsupported errors for depth-tied first-step constants (compose the
         joint cross-layer gradient laws first) and for ops that publish
         prediction metadata with an output scale (softmax attention under the unit gauge: carry the executed output scales
         through them) (PR #4 review, 2026-10-06);
         - **First-step coverage gate (parked 2026-10-12 after rounds 8-9).** Missing: a variant inventory derived from
           the builders and transforms, asserted equal to the registry, every case run through `first_step`, one exact
           exclusion set, and mutation tests (deleted case, unlisted variant, `None` return, conditional raise).
      7\. Lean: the proved quintic divided difference supplies the executed quintic's repeated-positive scalar formula.
         Open: derive the matrix Daleckii-Krein derivative, its partial trace and normalisation chain rule (including
         fivefold composition and zero singular values); Stein's identity for those weights; the population gradient;
         the invariance sweep (`Primitive.invariance`, `onset.invariant_params`);
      8\. parameter init values the init statistics ignore (`bias` has its rule, 2026-10-31): a random (zero_init=False)
         pool positional bias, depth_read query or sink logit (`predict` reads them at zero), the normalised residual's
         step in `Residual.predict`'s rho, and `provenance`'s parity of a random bias (read as deterministic).

8. **Close the gap between the engine and the formalization** (2026-10-03 review). The Lean rule model is generated
   from the engine's rule sets for 42 of the 42 kinds (P0.8.2).
   1. **Coverage gate** (gate done 2026-10-03: `tests/test_rulecheck.py::test_every_kind_is_modelled`; every
      registered kind is modelled, every activation modelled or in an explicit not-yet-modelled list; attribute-value
      serialization (per-kind witnesses on collected queries and supplemental contexts) and executable
      protocol-consumption gates added, see `done.md`). Open: cross-owner attribute reads are not yet gated
      independently (a current-op witness can hide a same-name upstream dependency); attribute paths outside
      the tested contexts; upstream contraction-gap diagnostics remain explicitly outside the exponent protocol.
      ScoreClip remains explicitly outside the exponent model because its bounded post-step
      rescaling changes coefficients only. Finish the grouped, shortconv and sink-softmax batch's forward, delta
      (including grouped emission), backward and sink
      parameter-gradient proofs, graph constructors and concrete Python claim links. Grouped (via linear) and
      shortconv have conditional parameter-gradient theorems, but no concrete claim-to-engine derivations. Routed
      grown-linear backward is modelled and differentially checked, but remains outside the dense soundness theorems.
   2. **One source for the rules** (42 of 42 kinds generated; `done.md`). Open:
      - the vocabulary is a closed list mirrored by hand in Lean (`Env.var` / `attr` / `str` / `flag`), with one Var
        per attribute size (`block_size`, `kernel_size`, `rows_size`, `copy_axis_size`); generic attribute reads need
        `OpInfo` to carry an attribute map (a protocol change);
      - graph-only diagnostics (`Primitive.issues`, e.g. delta_rule's memory next to a decay gate) are outside the
        rule language and Lean;
      - `Under` regime logging (`Derivation.stated` / `param_stated`) is outside the Lean model;
      - accumulations (`Primitive.sum_rule`, #41) are Python only: their lengths read the rule sets' expressions
        (`semantics.quantity`), their gains do not;
      - the shared gains (`update_gains`, `sum_gains`, `propagation_gain`, `_prune`, `_effective_count`) and the
        evaluator itself remain two implementations (Python / Lean), tied by the differential test only;
      - the solver's symbolic (`Affine`) pass is not modelled in Lean: the symbolic affine
        branch of `Saturate` (`_LPContext.minimum`), its auxiliary variable, LP rows and disjunction, and
        `Flag("factor_unknown")` (dropout's derived-ratio requirement, never true in Lean) are Python-only, tested
        there, and outside `LangSound`;
      - soundness (`LangSound.lean`): executable `Saturate` is covered; `reads_sound` is instantiated for every
        activation, identity rules and the linear op at init; the other ported rules are covered by per-op theorems
        (which run the generated rules) only where one exists (`grep '"<kind>"\|Gen.<kind>' formal/TensorEngine/Proofs`).
        Open, no per-op soundness theorem: `depth_read`, `pool`, `sink_softmax`, `depth_push`, `sinkhorn`, `route`,
        `delta_rule`, `hyper_residual`, and every kind ported after (`mix`, `feature_reduce`, `unfold`, `zero`,
        `feature_softmax`; `score_bias` runs bias's rule set, but the per-op theorems name kind "bias").
        Multi-term claim arguments (update gains) are read only through a leaf; the leaves are the claims' real
        inequalities as hypotheses, derived from their Lean identities only where the Link*.lean bridges do it for
        `FwdHyp`.
   3. **Statement review in every formalization round.** Lean checks proofs, not statements; rounds 3 and 5 shipped
      vacuous or near-vacuous headline statements. Before a round lands, an adversarial reviewer answers for each
      headline theorem:
      - what exactly it bounds (executed values or the model's decomposition; almost surely or on an event);
      - which hypotheses could fail at Gaussian init;
      - whether the witness is nondegenerate.
   4. **Formalization map follow-ups** (the map is done 2026-10-04: `docs/formalization_map.md`, `tools/formalization_map.py`,
      regenerate after formal changes, ~20 min; `docs/done.md`). (a), (b) done (`docs/done.md`).
      Open, from the map:
      - the transformer theorems (`prenorm_transformer_trained_alpha_one`, `_alpha_half_trained`) are about `PNTf`
        (fixed H, head size ∝ width), not `Deep.ops` (heads ∝ width): missing ops lists, builtins and `evaluates`
        lemmas for `deep_transformer(scale_heads=False)` and a ChangeQ of the stream;
      - LayerNorm's backward centring term `(1 + r(2 - r))/n` is not derived from a claim (a centred analogue of
        `positivity.rms_norm_backward_lower_init`; positivity area);
      - the gain theorems (`prenorm_gain_*`) bound the absorbed network (gain folded into W_a, W_out); the gain
        network's own channels are unproved (needs a gain-norm op in `Rules/`);
      - `DEPTH_COHERENCE` is proved only for the gain-free sign-symmetric stacks (`prenorm_stream_init_part_one`);
        `GROWN_MAP_ATTAINMENT` is unproved;
      - the coefficient-certificate box (task 25) allows optimizer eps in [0, 1e-8], not the conformance runs' base_eps / T
        = 1e-4 / T.
   5. **P0.8.5 completed; see `done.md`.**
9. **Maintenance pass: deferred items** (the pass itself is done, 2026-10-04: `docs/done.md`). Each item says why it
   was not done.
   - `test_score_clip_coalesces_shared_component_parameters_and_clips_exactly` is seeded (0); unseeded it failed for
     9 of 60 seeds (2026-10-30): find why the clip is inexact there;
   - Lean layout, now with the rules lead (P0.8 import layout; T13 / T14 are done):
     - L4 / L5: module merges (RuleCheck, TrainedRules, the Witness chains; one Axioms module);
     - LC3: Coefficients' per-file controls;
   - Needs a decision or theory:
     - G6: split `frontend` / `solve` / `calculus`;
     - UD3: the Lean clone families (Programs/Adam vs AdamBatch, PreNormLimit vs ResidualLimit, ...); across Adam
       variants NormAdam/Consistent is ~71% like Programs/Adam/Consistent, NormAdam/Congr and AdamBatch/Congr copy
       Programs/Adam/Congr, and CloseBase/CloseInd repeat: one consistency lemma parameterised by the event layout
       would remove them;
     - LC2: the remaining duplicates are small, and sharing them adds imports to widely imported files.
     (UD5, `frontend.multiplier` along depth axes, stays under "Open, mHC" below.)
   - Generality (UD10): loss as a registry primitive. `validate` and `torch_model` assume cross-entropy over one class
     dim. Parked 2026-10-11 after ~20 review rounds (branch `w-ud10`, not merged): primitive-owned mean CE/MSE
     needs executed position metadata through every primitive, which kept surfacing new layout bugs. Missing first:
     one canonical executed-length layout (per tensor, through every primitive and the frontend) that construction
     validates, so positional broadcasting, selections and pooling are caught structurally; then target laws for
     soft-label and growing-class CE (log growth), and pooling attainment classes.

- **Frozen / pretrained parameters: open** (done parts in `docs/done.md`, including T5's 2026-10-03 results: LoRA's A
  init n^-1 is the maximal one in the limit, free multipliers pinned, a pretrained weight's
  grown part in `rules.forward`, and fixed-dimension CLT outputs in the TP limit):
  - The last block's c_out adapter (A and B) changes ~n^-1 slower than predicted in every LoRA arm, including the
    fully trained muP null (coordinate checks, findings 2026-10-02): unexplained, narrowed by T5. It does not appear in
    a fresh plain GPT, nor in the toy adapter stack at finite width or in the limit, and a CPU-pretrained base was too
    small and noisy to reproduce it. It needs the GPU bases: decompose its output change per coordinate and check
    outlier coordinates / the last MLP's activation scale (if it is a coordinate effect it is an RMS-over-coordinates
    artefact, not a rate), and the last hidden layer's scale (u) at the end of pretraining;
    `experiments/lora_coord_check.py` reports coordinate concentration;
  - SGD / damped onset: a math helper gives the conditional leading log-width coefficient for an explicit scalar
    deficit and supplied zero-diagonal two-factor Jacobian (findings 2026-10-22); `seeded.blocks` derives the pair's
    block Jacobian from graph rules (findings 2026-10-30). Open: attach it to `onset.orders`; calibrate shipped-path SGD crossings, including the undetermined amplitude/threshold intercept. The required O(1)
    derivatives remain task statistics;
  - Adam / Muon finite-width validation remains open: calibrate an Adam curve detector on separate seeds, test
    removed/sign-flipped/step-shuffled/time-shifted nulls, validate the proposed 1/k transient on held-out seeds,
    derive the absent relative correction of a nonzero LLN moment, and validate Muon. TP RMS truncation handles only
    represented relative n^-1/2 CLT fluctuations; unrepresented corrections remain undetermined;
  - the limit's Z-dot noise floor hides r^-1/2 effects (order-0 Monte Carlo terms ~ N^-1/2): increase V adaptively, or
    remove the term where parity / independence says it is exactly zero (an unfrozen base's W x at a repeated input);
  - pretrained structure: the grown part now acts with its pretraining structure; run the Muon / HyperP-to-Adam
    coordinate check (a Muon / HyperP-pretrained base fine-tuned with Adam) in `experiments/pretrained_base_coord.py`;
  - the pretrained lazy LoRA arm's unembed r^-1/2 change remains under a retained, structurally dependent order-0 Z-dot
    estimate: identify independent particle groups for its uncertainty or adapt V before claiming that effect resolved;
  - sphere TP dynamics remain unsupported: construction rejects every sphere parameter with its name and mode.
    Enabling them requires independent TP-limit / shipped `EngineOptimizer` replicas at several widths and at least
    three seeds, a predeclared statistic and replicate-spread acceptance region, plus power controls for an incorrect
    retraction and width exponent.

- **Dropout: open** (the primitive, the frontend tracing of `nn.Dropout` / `F.dropout` / drop-path / attention-probability
  dropout, the TP limit and the nondegeneracy rows are done, `docs/done.md`; the attention-probability rule is composed from
  `DROPOUT_NOISE`, the attend's sum over keys and the stated `SPREAD_ATTENTION`, not a rule of its own):
  - fading per-example dropout with `e < -1/2` exceeds the TP series window; represent its typical-path correction
    without silent pruning. Fading coordinate dropout also remains rejected pending its Poisson / LLN aggregate across
    growing coordinate axes (`-1/2 <= e < 0` is done, `docs/done.md`);
  - A1 vs A2 at alpha = 1: harden the transfer sweep (finer grid around p*, lr retuned per depth, a task where a
    moderate p is optimal, a transformer; prepared in `experiments/dropout_transfer.py`); if A2 holds, decide whether
    the engine's default desideratum should be the stream's ratio.
- **P0.7.5 follow-ups** (uniqueness part 2 and conditional delta-rule diagnostics are done, `docs/done.md`; T8: both anomalies
  explained, the two desiderata are constraints, `derive` reports undetermined objectives, and the engine-order maxima
  and one-sided gauge cones are certified for the 12 certified derivations):
  - desiderata priority / minimum-violation enforcement: the reusable scan now preserves enforced axes and coupled
    fallback reasons and expands its explicit model-zoo manifest to include `multi_stream`, GQA, tied-depth, lookup,
    detached-head, frozen-copy and dropout variants; it also covers four checked frontend models and five geometry
    presets under SGD, Adam and Muon where applicable. Add the frontier replicas and extend the manifest to the
    remaining model configurations, shipped optimizers and frontend configurations before claiming
    repository-wide coverage. Then, if a real derivation needs priority, decide which desideratum wins and
    implement exact rational, post-checked violation levels with per-stage certificates (the 2026-10-11 attempt
    minimised LP relaxations only). Growing-head-dimension collapse is now an unenforced
    `attend` nondegeneracy read for fixed head count (`docs/done.md`; findings 2026-10-22). Open: select justified O(1)
    base learning-rate constants on held-out data; build and calibrate the `finite_trace` score-change test with
    disjoint null/alternative seeds; then classify every optimizer and determine later-step onset. Uncalibrated SGD
    step-4 slopes depend on the base constant (findings 2026-10-22).
  - determine whether every finite lexicographic maximum lies in the certified gauge cone for each shipped derivation;
    this needs a certified Pareto frontier (the general implication is false, `docs/done.md`);
  - certify the symmetry of the derivation's tensors in Lean (`uniqueness.symmetry_problems` is Python). Partial:
    relational forward homogeneity for `stream`, `depth_stack`, and `stop_gradient`, with a generated shipped-rule
    inventory and runtime consistency check. Open: forward homogeneity for the remaining rule-model primitives; delta
    and backward homogeneity for every primitive (their shifts depend on parameters, factors, sizes, and channels).
  - find a real derivation whose enforcement needs a case split and certify it; the branched proof is exercised by a
    synthetic union and a Lean control, but the repository-wide scan remains incomplete as above;
  - per-term claim attainment: needs, per claim term, a configuration-specific attainment argument (not a random witness:
    Sinkhorn's bounded-logit regime and null cotangents show a witness is not sufficient), terms ineligible for lower
    bounds unless witnessed (a 2026-10-12 attempt was reverted). It also needs structured provenance from each emitted
    rule term through desideratum construction, then eligibility from the matching
    `(op, direction, claim, term, role, configuration)` `ATTAINS` entry; terms without a matching configuration-specific
    lower bound must be upper-only. Claim-wide `Claim.unattained` exclusions remain, but are not per-term evidence; a
    2026-10-22 reporting-only attempt was removed because it changed no eligibility;
  - the pinned-SP dropout MLP still has a choice between sigma[W_in] and mu[W_h1]. With prior pivots fixed, the relaxed
    LP finds mu[W_h1] unbounded and one exact, non-gauge witness: lowering sigma[W_in] by one also lowers its dropout
    noise and moves a loss read.
    Open: characterise the exact feasible set and justify a general desideratum that orders the choice;
  - derive the depth alignments from structure (they decide α = 1 against ½ given non-laziness): P0.7.4;

- **Frontier architectures: open** (the primitives, replicas, first validation and executable Lean checks for
  `delta_rule`, `hyper_residual` and `sinkhorn` are done, `docs/done.md`; findings 2026-10-03 "Frontier
  architectures"). P0.8.1 still needs soundness proofs for the four frontier primitives and six activations,
  routed-linear coverage, and executable Lean validation of growing-stream contraction queries.
  - **Open, MoE:**
    - Muon along granularity: the experts' changes (gate, glu, W_down) and the routed output measure 0.3-1.0 below the
      engine's exponent 0 (same on master; not the rank regime);
    - routed counts not derived (rejected): values reaching two routes over one group (a union of selections), nested
      routes over different groups, a batch-statistics norm between a member's weight and its route;
    - Adam's EMAs when P k/N < 1: a member gets no gradient on most steps, and the zeros in v inflate m / sqrt(v) on the
      steps that select it; neither the per-step routed count nor the exposure clock models this;
    - a routed graph whose scores also feed a dense readout fails multi-axis derivation (same on master):
      `CertificateValidationError ... sampled rule mu[router], mu[readout]: certified ray does not reproduce the full
      returned rule vector` (graph in `tests/test_routing.py::_router_with`, derived on all axes); single rays derive;
    - frontend lowering for frozen-table hash, Quantile Balancing and aux-free bias routing selection and state;
      configured eager routes reject until the graph represents them exactly;
    - hash routing (selection by a frozen token table) in the frontier replicas;
    - derive a selection-switching rule for `route` (positions whose k-th and (k+1)-th scores cross; sigmoid and softmax
      routers; findings 2026-10-30);
    - not derived, findings 2026-10-30: Muon's change of a softmax router's logits along experts
      (`route.ROUTER_RANK`), and the router's parameter gradient above its Gaussian-law slope;
    - `norm` over a routed group is not local along it (an RMS norm mixes it only through `SCALE` when the group is its
      one feature dim, as `feature_softmax`; a centred one also through a common shift, which no invariance kind
      expresses);
  - **Open, mHC:**
    - run the finite-checked `experiments/mhc_grown_coherence.py` measurement over depth;
    - when the depth-audit routing of parameter changes (`decorrelates=True` for `HyperResidual`, branch of the
      depth-audit lead) lands: a mixing initialised near the identity (Sinkhorn of near-uniform logits plus a
      residual) does not decorrelate copies, so that read should come from the mixing's init law, not a constant;
    - the executed ε-final Sinkhorn uses the iteration-uniform entry bound and inverse composed-depth ε described in
      `docs/research/mhc_executed_sinkhorn.md`. Open:
      - an iteration-uniform logit-Jacobian: the proved column-defect sensitivity
        (`sinkhorn_column_defect_sensitivity`) carries an iters-dependent constant 4^iters. Recommended route
        (`docs/research/spectral_view.md` §1): the log-response is projectively iteration-invariant (proved, every
        ε), the ε = 0 sup bound is iteration-uniform by a Dobrushin recursion conditional on kernel floors (F) for the
        row-normalised states, the weighted-L2 bound needs the marginal-oscillation summability (H_osc); Lean targets
        listed there, ε > 0 sup bound conjectured;
      - S5b (copied-stream column sums, ε > 0; distinct from the S3 sup-bound above): conjectured, with a proof outline
        in `spectral_view.md` §1.5 (steps 1 and 6 written, 2-4 stated, 5 and 7 sketched); no Lean;
      - the DeepSeek P3.2 damping case now derives, but its damping step hits `ScaleTooComplex` (33 > 32 monomials in
        `route.delta` via the `MUL_DELTA` present claim); `tests/test_damping_regime.py` pins it;
      - centered backward remains conservative for input-dependent or random Jacobians (`dropout`, `delta_rule`,
        `route`, `pool`, `depth_read`); each can tighten only with an additional law for its masks, selections, winners,
        state, or mixing weights. RoPE remains conservative when its rotary dimension is the copy axis because its
        coordinate-dependent rotations do not preserve copy-constant cotangents;
      - copy onset: the onset analysis (`copies.onset`, `Transform.copy_power`) was removed until a derived result
        consumes it; optimizer state beyond the first sign / Adam step stays undetermined (both replicas refute the
        init-scale closure); unify `onset._copies` with `copies.flows`;
      - `copies.flows` raises a bare `KeyError` on the per-copy weight (`W_down`) of a branch applied per stream on
        an expanded residual stream (task 36's hand-built graphs; same on master): report it or derive it;
      - the measured copy-aware gradients (read gates n^-1, Sinkhorn gate n^-3/2, step-1 deficits) rest on near-unit
        row sums and a small eps: execute an iteration schedule growing logarithmically in the axes, state or derive its
        `C rho^K` contraction law, and retain both constants before using the residual scale in copy backpropagation;
      - the eps=0 two-step TP fixture checks every reported copy deviation (only `xh` is n^-1/2 at step 1), but the
        residual gate's transient gradient is smaller than `onset.orders`: TP n^-3/2 at gradient step 0 against n^-1/2
        at onset step 1 (finite width follows TP), TP n^-1 at step 1 against n^0 (findings 2026-10-23 "mHC first-step
        copy deviations and residual-gate transient orders"). Resolve the transient gate-gradient
        derivation, and the `xh` deviation (TP n^-1/2 at step 1, engine n^0; finite width
        n^-1/2 through step 2).
      - the combination logic of `copy_backward` (which overwrites gradients: `sinkhorn`'s fixed-size eps-scaled
        bound, `mix`'s rescaling shortcut, the centered overrides) is not in the Lean rule model;
      - report where the width-constant eps term that moves init gradient exponents (gates n^-1 -> n^-1/2: an SGD
        lr shift) sets an exponent: the crossover is symbolic until both competing coefficients are derived, and a
        report must arise only from an envelope actually selected during copy backpropagation;
    - single-pass mHC (a read with the previous sublayer's coefficients, across a block boundary);
    - `frontend.multiplier` along depth axes;
  - **Open, delta rule:**
    - mixers report diluted transpose-reuse coherence to downstream weights. A readout after a read along the head
      dim is measured n^-0.6 against Θ(1);
    - derive the effective memory from the decay's and erasure's scales;
    - weights and values meeting at each position (findings 2026-11-03 'An average over a growing count whose operands
      meet is a coherent sum'): missed over a growing d, or a fixed-size input behind a growing map, where Linear's
      lineage drops the input though the conditional cross moment is relatively n^-½ (Θ(1) at a fixed input rank):
      needs the meeting's size through growing maps (the shared source's rank) as a coherence rule, max(n^-½, T^-½)
      for a normalised average;
    - at the init gradient scale the backward's sums through a coherent average are still read CLT (executed ~T^0);
    - `provenance.grows` keys on the "width" axis, so lineage on the solver's projections (`Graph.along`, axis "t")
      reads every dim as fixed (the averages' check runs on the derivation's own graph only);
    - only attend's coherent forward has a RuleCheck soundness link (`fwdHyp_attend_coherent_of_claim`): pool, route,
      depth_read and delta_rule forwards have none;
    - the delta rule's output gradient has a heavy tail: not an engine quantity (P0.5, SGD_PEAK bullet).
  - **Open, compression:**
    - the indexer's auxiliary objective is an O(1)-sensitivity loss input (stated). V4 does not publish its loss;
      V3.2 used a KL;
  - **Open, AttnRes (DepthMix):**
    - calibrate selected per-step depth changes at steps 5/20/50 for Adam and Muon with the paired three-seed
      finite-depth null harness, including a known violation injected into the executed model as a power control at
      every operating point. The earlier 41/40/29 counts are uncalibrated and have no power control; only after this
      run may an optimizer-dependent conclusion be drawn or the trained-depth changes be derived. A CPU-scale
      three-seed attempt (2026-10-23) found the injected-violation power control does not fire at every operating
      point under seed variance (reduced shape), so the harness needs a derived power criterion or a larger operating
      point before it can be pre-registered;
    - derive the gradients' layer profile (~l^-1/2);
    - per-source-group scales in a depth read (with a 1/L branch multiplier the embedding entry dominates);
    - a primitive-independent conformance case for tensors read by every block remains open; the existing numerical
      AttnRes coverage is owned by `depth_push`, so it does not provide that independent regression.
  - **Open, all new primitives:**
    - Tensor Programs limits: done (T12, every registered primitive has one; `tests/test_tp_primitives.py`);
    - Lean rule-model constructors and the rulecheck differential for the new kinds;
    - isolated numerical cases for the kinds in `tests/test_conformance.py::WITHOUT_OWN_CASE`; each variant must
      contain one target op, vary every rule-read branch (including linear initialization/reuse, all norm kinds and
      reshape slices), retain target input gradients by graph edge, and beat an empirical null without expected-failure
      opt-outs; mutation controls must remain solvable and identify the failing variant and quantity;
  - **Validation:**
    - coordinate checks along width / depth / experts are done (findings);
    - lr transfer along width on the DeepSeek-V4 replica is done (3 seeds): the engine's optimum stays put, one
      global lr drifts as ~n^-1 (findings). Open: run depth and experts transfer, K3 and V4.1, and longer schedules with
      `experiments/frontier_transfer.py`;
    - the readout-like projections' small-width deltas (n^-0.35..-0.6 after 5 steps) still need rechecking with
      P_eff ∝ width. The shipped K3 graph/path now supports that joint ray and smaller base widths, but even the
      width 16, depth 1, P = 1 pilot did not reach its first finite run promptly on CPU; a container-sized frontier
      three-seed GPU run is prepared as `experiments/frontier_transfer.py --peff-width`.
10. **A library for arbitrary architectures** (2026-10-06; the current focus). The user's path is: trace a model,
    get its coefficients, tune the O(1) base constants on a small model themselves, transfer. The engine's job ends
    at correct coefficients plus a statement of what they assume; tuning is the user's. Today the path works for
    fx-traceable models built from supported ops, but the two ends of the chain are unchecked: the trace (does the
    graph equal the model?) and the application (do `init_` / `param_groups` / `apply_multipliers` realise the rules
    on the user's module?). `validate.conformance` measures the engine's own `GraphModel`, not the user's module, and
    the coordinate checks on traced models are scripts (`experiments/coord_check_frontend.py`), not library code.
    Structural role keys and trainable multiplicative factor groups are exported (done); shared-output
    groups, MLA's one-to-many conversion policy and numeric path constants remain open; role keys do not tell heads
    from experts axes of equal exponent, and `s` vs `o` axes follow the user's declared base-size scalings.
    `derive_for` raises `KeyError` in `solve._at_returned_rules` when every path from a trainable parameter to the loss
    is cut (a `stop_gradient` before a routed graph's experts; on master too): reject with a reason or report it dead.
    A traced nonzero constant init on a parameter with a growing fan-in is scaled with the zero-mean init exponent,
    like the kept inits `init_plan` refuses (GA-1): refuse it too, or derive the coherent rule.
    1. **Graph equals model.** The default trace-time differential check, ordinary feature slices, indexed parameter
       views, and axis-preserving parameter layouts are supported. Open: structural lineage through parameter
       reshapes/flattening that merge or split non-singleton axes; these views currently reject at matrix use. Also
       open: HDiT's sliced-feature physical reshape, frontier
       hyper-connection gradients, and stateful buffer mutation remain non-executable. Unsupported physical
       operations must reject regardless of `check`; these supported cases still require documented `check=False`: HDiT's sliced-feature physical reshape
       (`tests/test_hdit.py`, `tests/test_frontend.py` mask test, `tools/behaviour_dump.py`), frontier hyper-connections
       (`tests/propagation_cases.py`), stateful buffer mutation (`tests/test_frontend.py`).
       Derive covariance constants for correlated permutations and table multipliers.
       Fixed-table (`table_value`) moment, first-step and TP statistics reject
       explicitly; `buffer` scale statistics ignore the table values (open). Operands read as independent that share a
       source entry (`Primitive.dependence`; `provenance.correlated_operands`) are found on every graph: exponents state
       a non-cancellation, constants reject, averages over a growing count read coherent (constants refuse), a scalar
       function of a Gaussian tensor gets its init moment (`scalar_maps`, `GAUSSIAN_SOURCE`). Contractions, routes,
       attention, pools and delta rules over a fixed count read operands given their shared input (`GIVEN_INPUT`,
       stated: a self-score is off by E|x|⁴ / E[|x|²]², 1.40 executed at k = 5); a contraction's coordinates along a
       fixed `over` are stated uncorrelated where lineage repeats a source (`UNCORRELATED_COORDINATES`: lineage cannot
       tell a copy from a rotation, every RoPE model; needs coordinate covariances). Open:
       - a lookup's cross-position correlation read at ρ = 1/V, exact ρ + (1 − ρ) E[F]² / E[F²] (needs a pair-identity
         law);
       - random biases are no lineage / parity source; Wᵀ feeds are not carried across a stream's layers;
       - two fixed-size readouts meeting only through a shared norm refuse their init moment;
       - correlated operands through a non-elementwise op (`x * rms_norm(x)`, K = V attention), a kink after a
         non-affine map, first-step constants and update lineage of correlated ops (a query read from an attention over
         the key it contracts with refuses: lineage counts a read through softmax weights of scores summed over the
         growing width, a relative n^-½ effect, as a same-coordinate meeting; `test_frontend` pins it);
       - exact cancellation (`proj(h) - proj(h)`, undetected); random-query tied depth reads (`Primitive.stated` cannot
         see the found records);
       - first-step constants of a tied head (refused: its weight's two-use gradient law; its init moment is derived,
         `own_rows`); an own-row readout through ops with no exact `own_gains` (refused).
       Remove opt-outs after exact execution is supported.
       Open rejections of norms over executed axes: their TP limit (physical-axis l2, BatchNorm), the init prediction
       and first-step coefficients of BatchNorm (rms / layer over executed axes), the TP limit of a clamped l2 whose
       clamp may bind, `F.normalize` over a position axis without runtime lineage (unknown count), and first-step
       coefficients of any l2 norm.
       Selection first-step coefficients reject: the sparse gradient moments (a selection's gradient is zero off its
       support) are not derived for index-table multiplicity (duplicate indices) or for a selection overlapping another
       consumer of its source. Backward is derived (injective selections, from the logical size ratio).
       Moment propagation (means / covariances) through primitives is open; see `docs/research/moment_calculus.md` (unverified; its 2026-10-16 section: sufficient conditions C0–C7 for the iid exponent calculus and counterexamples); consecutive LayerNorms and nonzero-mean inputs violate the stated iid-coordinate assumption.
       Joint rules use verified regional atlases for encoded fixed-support component families and compose exact and
       sampled components. Certificate dimensions and split-tree values are validated before solving. Open: support-stratified
       pinning, DeepSeek-scale exploration, and Lean regional coverage (design source: `docs/research/pl_scales_parametric_lp.md`, unverified).
       (b) the frozen-row fixed point is not
       shown to be the lexicographic maximum or start-independent (narrowed: a negative read of a forward scale with an
       exact affine form takes it, so only reads without one freeze); (c) closed by the exact norm minimum, which works
       with envelope constants because each LP solve is along one ray, where `const.at` is exact; (d) closed by generated
       pruning replays checked against separately supplied base rows; accepted indexed rewrites Lean proves preserve the feasible union; (e) the router's joint-ray degeneracy under scale-invariant updates is
       derived (findings 2026-10-14); the shipped-path finite-width score-gradient sum is consistent with its
       shuffled-alignment null for Adam and, at the joint-ray router init, Muon (findings 2026-11-04). (f) A built share whose fixed point jumps inside the cone is read per axis
       (findings 2026-10-14 'Built shares can jump inside the cone'): represent the jump (a share on each side of
       n = L) instead. (g) Runtime: DeepSeek-V4 `derive_for` 104-134 s per optimizer (task 36; was 297-376 s); what remains is item 12.
       **Regime reads:** enforce norm init reads; represent composite residual and `depth_read` gains; improve
       attained-change provenance; certify non-vanishing verdicts against C0-C7 (unverified external note
       external/2026-10-16b). The four mHC Sinkhorn reads stay `unknown`: their copied-stream gradient is the defect
       eps C rho^(K-1) (exact zero only at eps = 0; findings 2026-10-23). Open astra target (statement in
       `docs/research/spectral_view.md` 1.5): executed Sinkhorn column-sum sensitivity <= eps C rho^(K-1), rho < 1 from
       the entry floor; then the engine can state a coefficient instead of the unproved C, rho.
    2. **Conformance on the user's module.** Done parts in `docs/done.md`; SDPA dropout's and `nn.MultiheadAttention`'s
       internals stay unobservable. Gate 1a.1 fails on DeepSeek (findings 2026-10-30). Open:
       - re-measured at train 10 (`coord.conformance_failures`, 3 seeds): Llama 0, DeepSeek 273 beyond 0.4 (width grad
         133, delta 41, param 38; depth grad 37, param 18; experts param 6), #49's clusters; one of the two reasons
         DeepSeek is not release-ready (task 38 fixes them at their roots);
       - the gate compares step-0 gradients with the training reading (153 misses pass under the init reading):
         whether 1a.1 should check gradients at the init reading is the user's decision;
       - mHC: copy backprop keeps the raw Sinkhorn gradient as a bound for ε > 0 while the measured one is second order
         in the copy deviations (≈ L^-2, n^-1.5); the init reading's stream-gradient independence fails for a stream read
         only through norms (its radial gradient is a depth sum of later write terms); declare RMSNorm's `SCALE`
         invariance so onset predicts the first block's zeros;
       - routed changes (findings 2026-10-31). Open:
         - a flat (Muon) update has no derived coherent / own split: a member's is summed aligned (`unsplit routed
           update`, an upper bound); a router's makes the weights' split unbounded (`unsplit router update`: −0.40 to
           −0.32 for −1/2 at 8-32 positions per step). Its part along g_p needs E⟨g_p, polar(Σ_q g_q x_qᵀ) x_p⟩;
         - a shared input's fluctuations correlate Θ(k / N) per pair (exponent max(top/2, top + (top − over)/2)); the
           engine reads top, an over-estimate where k grows while k / N shrinks. Needs the k / N correlation in the
           shared channel and a pair-moment claim;
         - claims.ROUTE_WEIGHTS_SPLIT's unit constants are proved for one per-position descent step on Gaussian values
           (raw u = 0 with per-member rates; centred at uniform weights); a toy layer measures the along part far
           below them (findings 2026-10-31), so the engine reads no constants and a summed update's along part is
           stated as a bound (`summed router update`). Needs the split's moments under an update summed over positions
           (sign / Adam, SGD) and at non-uniform normalised weights;
         - inherited (prop) changes stay aligned at the route; `member_private` is conservative; the joint rules of
           `moe_block(normalize=False)` have no CPU-sized check;
       - provenance reads a contraction's propagated change W₀·Δx as built (n^0) where DeepSeek measures it CLT-size
         (Δx's share in W₀'s row space ≈ random): a bound reported as attained (not what fails those checks);
       - 3 seeds do not resolve scalar gates (`Check.se` reports it; ~24 seeds would: a protocol decision);
       - a quantity zero in exact arithmetic in every measured block is fitted at float roundoff: no dtype-aware floor.
    3. **Frontend reach.** The corpus (`tests/test_community_model_corpus.py`) pins each model's outcome and, for the
       newest traces, its `lint` kinds (Llama RoPE `unchecked` + `vanishing`; Mixtral / Qwen3-MoE `batched_mm` clean;
       T5 `dead` buckets and tied aliases, `vanishing`; Whisper `unchecked` position table, `dead` tied proj_out,
       `vanishing`). Open (done items: `docs/done.md`):
       - SD3's head split of tokens whose positions come from a conv and flatten (a redistribution rule);
       - train-mode Whisper's LayerDrop (a random branch rejects even at layerdrop 0); its frozen position table is a
         fresh draw `init_` redraws (keeping it needs `pretrained`);
       - transformers' grouped_mm top-k dispatch (library grouped matmul, histogram segments: no semantics on slot rows,
         no float64 kernel);
       - `topk_dispatch` rejects per-member biases, experts stored (members, in, out), weights gathered from unbiased
         scores under a biased selection, capacity masks, eps-guarded normalisation and the eager per-expert loop (a
         data-dependent size does not export);
       - masks: runtime padding masks reject up front, naming the input (the visible-key law is a data statistic);
         masks computed from activations need a visible-count law or a score-bias rule; a mask applied after the softmax
         or to a projected q / k / v traces as a generic product; rectangular causal with queries > keys needs
         min(t+1, K) rows; irregular fixed masks and finite additive biases lack a visible-count / score rule;
         MultiheadAttention's appended key / value positions need rectangular semantics; eager attention's additive
         lowest-value masks reject (T5 eager's decoder);
       - key restrictions: an op without a `hidden_after` rule refuses a restriction where it is read; masked logits are
         not carried through gain, mul, dropout or a negative scale;
       - `score_bias` (T5): per-row pair counts hold at the traced length only (far buckets collect Θ(T) to Θ(T²)
         pairs: a growing position axis rejects until the row-exposure law is stated); first-step constants and TP
         limit open;
       - a runtime gate folded into a projected key traces as a dense data input, into a raw key rejects (the mask
         pre-pass reads parameter-dependent ancestors as the attention's);
       - random draws under `use_export=True` reject with Dynamo's message; an exported
         `F.pad(mode=reflect / replicate / circular)` before a convolution rejects (FX folds it in); the FX-to-Dynamo
         draw guard watches the global torch CPU, `random` and numpy generators only;
       - a fixed table computed from batch rows bakes the traced batch; a runtime-selected multiplier's zero /
         finiteness checks read the whole source table; after `h.view(-1, F)` the flattened axis has no runtime extent
         (`flat * flat.shape[0]` fails at the graph check);
       - Θ(1) guards of width-dependent tables: an input feature map is compared on one draw of its data and accepted
         where `exponents` reads exponent 0 (|e| < 1/32; a random per-build table such as `sin(t * B)`, or a sin-only
         map whose RMS only converges, can reject); a loaded buffer's RMS ratio is accepted within
         `LOADED_SAMPLING_SDS` sampling sds of Gaussian entries (a factor-2 step passes width^-1 below 14 base entries
         and width^-1/2 below 56; a one-hot table is refused only above ~60); a table the engine cannot tell is
         deterministic gets the same Gaussian band; neither law is derivable from two builds;
       - `lint` liveness cannot execute the GPT-2, Whisper, ViT and UNet traces, nor a graph loading module buffers
         (growing rope frequencies, added tables, eval BatchNorm): an explicit `[unchecked]` finding (record
         `position_extents`, or execute at the example shapes);
       - DUAL on the traced GPT-2 / Gemma / Gemma3 (tied embeddings, now the max-norm step) is not re-run;
       - Lean: rope's frequency-vector form has no executable op or differential case (`Ops.rope` takes a base);
       - rope frequencies computed in forward from a literal pow base are checked at the traced head sizes only;
       - Lean: `gelu_tanh` has no claim of its own (reads ACT_LIPSCHITZ / ACT_BACKWARD like sin);
       - GroupNorm (a grouped `Reduction`), like BatchNorm, has no init prediction, first-step constants, TP limit,
         unit-scaling constants or Lipschitz bound (all refuse). Batch statistics: the batch / duration rules are
         stated at leading order in B (`batch-coupled statistics`); `LayerNorm uncorrelated coordinates` over-states
         BatchNorm (its readers refuse); an l2 over the batch composes its derived batch exponents with the SDE
         factors additively (not derived); B·T = 2 centred entries (zero gradient) is undetected; `lint`
         liveness cannot execute BatchNorm1d over (B, F) (`[unchecked]`).
       - Rule suspects (task 68) open:
         - Muon / Shampoo over fused slices of unequal gradients: reported with the bracket [g_i/g_D, own step]; the
           share needs a lower bound on the dominant slice's gradient rank and conditioning (ranks are only upper
           bounds). SOAP, Dual, Grafted, blocked Shampoo, Shampoo2 and most wrappers declare no `RowBlocks` (refused
           when unequal), and so does unit-row Muon (fixed-K Newton-Schulz: mHC's coefficient projection).
         - Dual and HyperP's per-matrix sphere declare no row-block share (mHC's coefficient projection reports
           under both): Dual could read Orthogonal's entry (SPANNED); a per-matrix sphere rescales every slice by one
           scalar, so the inner step's share may hold (measure first).
         - A sliced shared parameter (packed MHA in_proj) is stated unchecked, not split per use.
         - The erasure is read factor-wise (β and ‖k‖ each Θ(1), stated in `effective memory`), not as β‖k‖².
         - Saturations and trained-scale negative reads still read the previous solve (exact costs a case split per
           stream tensor); `canonical_ops` ties with equal regime reads and reads fall back to operand order (a gauge
           where tested, not proved).
         - Placements leave returned extra outputs unconstrained (named only); lint re-derives once per held tied use.
         - Conflicts are computed per infeasible ray (stacked fused qkv without o: 25 filters, ~33 s, 2 distinct).
         - `liveness.executed` gives a BF input's position slot seq extent (probe 12b `[unchecked]`).
         - The previous-solve fixed point is stated per result (`previous solve fixed point`); show it maximal and
           start-independent to drop the statement.
         - Exchange ties are split at their midpoint by probing every depth level (derive_for on hdit 3.0 → 6.5 s):
           detect them from the main solve's duals instead. Exchanges are checked only at the final coupled solves,
           resting on an exchange moving no stream (asserted). Automorphic ties take the
           symmetric point; only pairwise parameter swaps are searched (mirrored branches are stated selections), and
           tie groups past 4 members (24 orders) are stated unchecked.
           Exchangeability is a per-primitive declaration checked against the rules by a test (lerp is read alike
           only at an O(1) weight).
         - RoPE's rotate-half slices make Llama's wq / wk sliced, unsplittable parameters ('row-block step unchecked'
           under Adam): decide whether a slice read only by a rotation is a row slice.
       Value ops on float-cast integer ids (`torch.tanh(ids.float())`, `ids.float() + 1`) crash or reject imprecisely;
       only layout ops reject them exactly: classify them once, which needs the list of ops that take ids.
       FX folds a float table computed in `forward` from Python values to a float32 constant, which the float64 check
       rejects (Dynamo keeps the computation).
       The TP limit calculator rejects masked scores through a scale or reshape (`limit_masked`), which pair counts and
       predictions pass (`Primitive.keeps_support`).
       Keyword tuple inputs, canonical ID reshapes/views, encoded integer-input and block-pooled extent lineage through
       reshapes, recorded reduction-layout guards, fixed-map and layout-preserving TP physical-layout propagation,
       finite appended-attention position metadata, and SDPA grouped-query key/value broadcasting are done
       (P0.10.3; `docs/done.md`). Open: masked first-step constants reject as listed under "O(1) constants from the
       limit" item 5; a static key axis of unknown size against a position-varying query. Single-part fixed masks share the
       square attention law and its gaps (findings 2026-10-24, 2026-10-31, 2026-11-02, 2026-11-03; numbers in the log,
       pins in `test_attention_mask_signals.OPEN_KERNELS` / `OPEN_RMS` and the square cases' `OPEN_RMS`): the query side on
       correlated operands needs the law of the realised position correlations the keys and the values' shared part have
       with the score gradient (E[R o (Pi R Pi)]); not modelled: W_q's between-sequence part at a skewed law (a 1/width
       term) and the parts predicted exactly zero but measured nonzero (W_k's at a skewed law, W_v's at i.i.d. targets;
       measure across widths; candidate: the shared loss gradient's mean through fixed weights); T = 16's W_v and W_q
       within-sequence kernels are over the budget, the missing term not identified (candidates, unmeasured: the
       self-attended score's non-exchangeability, the Gaussian score law at sharper rows); W_v's covariance is off on
       correlated operands (an independent review's split, not re-measured: the executed dO covariance through the
       transport, score-scale mixing, score kurtosis 7 against the Gaussian 3; most unexplained); W_q's RMS is low and
       W_v's falls with T; cells within ~1-1.5 SE of the 0.20 RMS budget (two_layer / lookup W_k pinned at 1.21,
       W_q at 0.83-0.85 dense and under a key bias, pinned) are not resolved at 1,800 seeds; unequal powers from an
       upstream attention are read at their mean; plain forward `predict` reads zero positions as Gaussian keys and does
       not centre the score RMS (no per-position energies; position concat weights its parts alike), and `attend_out`
       reads the rows' correlation as their mean cosine, not the covariance ratio its consumers read (causal T = 63,
       independent values 0.300 / 0.232; the sink case at value rho 1 is an xfail in `test_score_row_law.py`);
       `use_kernels.coherence`'s formula is checked only on executed covariances, not against measured first-step gains
       of these projections; Muon's single-draw step constants are noise-dominated at small K (mlp, T = 3, skewed law:
       W_h1's gain 2.42 or 3.55 with another fixed-seed stream of `use_kernels.draw`), so they need several draws or a
       larger K;
       position and feature maxima (a growing-count maximum depends on the input tail law, none is stated;
       fixed-count winner-dependent backward and TP rules are missing), growing-count scaling rules
       outside feature and position sum/mean reductions, growing-position parameter-gradient lineage (until tracked,
       reductions with reachable trainable parameters on either side reject),
       exact tied-leading max-pool TP expansions, position-reduction, spatial-pool and spatial-transform covariance-aware
       TP fluctuation transforms/moment/first-step statistics;
       unfold moment, first-step and TP covariance statistics remain unavailable;
       transposed convolution rejects: needs rule-model encoding plus differential witnesses for the effective input
       and output tap-count fans (attrs); depends on PR #15/#16 (formal/TensorEngine/Rules/, rule language), do after
       they merge;
       cross-build pool configurations, dtype-changing reductions, and unequal-rank virtual broadcasts reject.
       Other rejected frontend items: width-dependent tables other than rope's cos/sin and an added buffer (a
       multiplied one has no entry-scale rule; one not read from a module buffer has no values at other scales),
       noncanonical position selection,
       runtime-ID comparison execution,
       runtime-variable execution after splitting a position axis or merging it with a non-position axis
       (need executable redistribution rules),
       uses of a runtime-selected fixed table other than views, selections, + and * (e.g. a scalar multiple of it),
       selection arguments that scale with the width other than as a feature size, and multiplying by a growing
       runtime-selected buffer,
       runtime-derived functional pool configurations, scalar constants and parameter maps reject rather than freezing,
       growing position-axis selection and duplicate index tables (need selected-use covariance rules), reordered feature axes,
       a softmax over a feature axis not executed last (needs a layout step) or over a dim growing with its logits'
       dims (`feature_softmax.joint_growth`: weights' change -0.83 Adam / -0.54 Muon for -1, findings),
       reciprocal table division, nonsequential or unequal repeated blocks, varying spatial options or position selectors, non-feature trailing norms,
       embedding `max_norm` where the ball binds or, at p = inf, may bind (the clipped table's scale law is not derived;
       Θ(1) table entries (μP init or Adam updates) bind any fixed radius at a growing width) and in the Tensor
       Programs limit, and MultiheadAttention averaged returned weights.
       Open in the frontend: nested stacks and stacks traced with more than one block (refused); input gradients of a
       fixed projection of a float input (`x @ B`) fail the check; a stack buffer fetched before the stream input
       (refused); `autowrap_functions` primitives called as a module attribute (bypassed) or under Dynamo export
       (inlined); structured user inits (eye, sinusoid, orthogonal) are redrawn as Gaussians by `init_`; rules carry no
       optimizer identity (ADAM rules under a Muon descriptor are not refused); `parameterize` renders a derivation
       with `issues`. Setup's per-dim size check refuses stored dims that merge a scaling dim with others (a stored
       reshape), as it cannot tell their sizes apart.
    4. **Rules as data, per-parameter exposure and single-toggle provenance: done.** See `docs/done.md`.
    5. **Library hygiene.** Public API, lazy imports, README examples, inline API docs, and the non-uploading package
       check are done (`docs/done.md`). Open: an authorized versioned PyPI release, which needs a license and absolute
       README links.
    6. **Two-moment batch / duration rule (partial).** The general transform rule derives coefficients and assumptions
       from each group's moment scales, response law, gradient-coupled L2 and user-declared
       memory clocks (response/covariance laws for sub- or longer-than-horizon clocks are declared, not derived from
       the clocks). Open: derive the response law from a clock (Adam's centred fixed-filter response under Gaussian
       innovations and a frozen parameter is proved, P0.11), and prospectively validate vector/matrix convergence
       with held-out null/power and a preregistered GPU run. See `docs/research/adam_clock_rule.md` (external response
       laws remain unverified). Prove the ordinary-exposure product limit under a vanishing-maximum hypothesis (the
       exact-log identity alone is trivial and not claimed).
    7. **Public transfer evidence.** CPU evidence on HF Llama and timm ViT is in (findings 2026-10-31); on ViT the
       width-512 gap is per-role base constants (task 42, findings 2026-11-01). Open:
       - one GPT run at ≥ 2k width transferred from a small proxy, base constants tuned on the proxy;
       - μP across the full sweeps has one seed (pre-registered budget drop; 3 seeds only at the width target);
       - batch and duration transfer are the weakest axes (P1.7's γ ≈ 0.36 vs ½): state them as such until validated;
       - from task 42, derivation first, then a coordinate check, before calling anything a bug:
         - Llama's RMSNorm-gain lr (lr 1; 1-D, undecayed here) gains at d 512 and not at d 128, also with out at its
           optimum (registered): re-derive its width exponent.
         - ViT out (`head.weight`: lr n^-1, wd n; shift +0.71; Llama's head, same rule, +0.12) and hidden (`qkv`, `fc1`:
           lr n^-1, wd n; shift +0.93, gain not above null): null-fired, noise-limited leads.
         - ViT vector (norm gains, `qkv` / `fc1` biases: lr 1; `proj` / `fc2` biases: lr L^-1) and other (`head.bias`:
           lr 1): null-fired, gains not above the null role's; vector's same-sign seeds are by construction: leads.
         - ViT write (`proj`, `fc2`: lr L^-1 n^-1, wd L n): optima flat at both widths (registered); the registration is
           silent on flat optima, and not re-deriving it is a decision. Recheck it, best near frozen (post hoc), at a
           longer horizon and at zero init.
         - Document per-group constants: editing `group["lr"]` after `Traced.param_groups` sets one, and under torch
           AdamW also scales lr·wd, while the engine's decay rule is derived at its own lr. The engine's structural role
           is `Rule.role`; task 42's six labels are experiment code (`experiments.release.arms.engine_roles`).
       - depth-axis discovery on HF blocks: `repeated_blocks` traces a standalone decoder layer without inputs (FX and
         export both reject it), so HF models need `stacks=`; capture each block's call inputs instead.
    8. **Muon width rule under a fixed-depth quintic (partial).** The fixed-K per-direction criterion and joint
       evaluated-input capture are stated; MP and weighted-covariance behavior is tested around the bulk crossover.
       `Derivation.capture` (`capture.py`, exported in `Rule.capture`) derives or states own-input, population,
       persistence and depth obligations per parameter; rule A and descent are proved for the executed
       `Ops.orthogonalise`, the ledger, key-null algebra and Kantorovich abstractly (`Proofs/Capture.lean`); a diffuse
       obstruction is only a conditional alternative and does not change the lr or its capture contract. Open:
       (a) rule B derives the input mean-energy bound from a `MEAN` law and, for one non-transposed,
       non-embedding, non-convolutional linear use, the centred single-use VJP decomposition; cotangent-share,
       centred-remainder dominance, other matrix-operation decompositions, and a decomposition and bound for sums of
       shared-parameter use-site VJPs remain open. The depth cone still needs the executed
       residual/Jacobian pairing, projection sign,
       depth-uniform residual share, conditioning, comparable size, transport, and momentum preservation;
       (b) feedback reachability selects DeepSeek's in-block mHC `hc.fn` projections, but no primitive/VJP theorem
       connects it to their measured rule-B failure. The current model-zoo graph propagates the same `FRAME` law and
       dictionary-gap premise through these projections, the kv / gate value paths, and terminal `collapse.fn`;
       derive the missing primitive/VJP distinction before making a rule-B separation.
       Kimi K3's fixed fan-out weights drift (median slope -0.18 over n <= 256): Θ(1) or slow decay is
       unresolved; (c) the KDA output projection's input (a gated delta-rule read) measures near-diffuse when
       rank-capped (fresh slope -0.89); deriving the stated joint score/value-independence premise for trained reads
       remains open; (c) is otherwise complete;
       (d) is complete; (e) the step constants' `action_ratio`
       credits a shared component a position-null use cannot capture: no measurable effect on one ReLU-mean block
       (8 seeds), unchanged; (f) the key null's VJP form and the depth cone's PSD-kernel model are not derived from
       the executed ops; (g) depth tying gives shared storage and an accumulated update, but not value/Jacobian
       transport: derive whether the executed repeated-block dynamics at the derived alpha imply a depth-uniform
       cone, bounded variation, or Holder field for the use-site gradients; until that missing transport lemma,
       per-use capture is undetermined; (h) derive
       joint sign symmetry and the width-uniform lower sample-energy bound used to preserve diffuse capture through
       normalised-residual RMS rescaling from supported input and primitive laws.
    9. **Fixed-filter and asymmetric-noise validation.** Conditional outputs are in `docs/done.md`; Adam's centred
       response under Gaussian innovations is proved in Lean for the fixed class and a frozen parameter (P0.11;
       D3 and C5-C6 paper-only). Open: the same for non-Gaussian laws and for Muon, Lion and sign; measure the skew statistic
       E[d²(m − m′)]/s_B³; on GPU test the B^0.64 / B^0.28
       signatures required by a true 0.36 batch exponent.
    10. **CompleteP α = ½ comparison (partial).** Checked concrete-shape traces compare the paper's α = ½ and α = 1
        coefficients with fixed $d_\text{head}=64$, growing head count, FFN width $4N$, and executable
        $L^{-\alpha}$ residual factors. Open: lower and execute the paper's width-varying per-head ALiBi table through
        `frontend.trace(check=True)`; that lowering is not implemented.

    **Architecture lint (release item, 2026-10-23; done: `docs/done.md`).** Open:
    - a precision-range check;
    - nGPT's residual derives no init depth sum (claims.NORMALIZED_RESIDUAL_FORWARD: the unit RMS only): lint reports it
      unchecked;
    - a tied weight's gradient sum is coherent only when every update of its block is depth-tied
      (`solve._tied_gradient_gains`): per parameter needs a stated stream-gradient coherence assumption; a per-layer
      buffer counts as differing across blocks (stated);
    - the demo on SD3 (rejected: a feature split after its patch conv) and the frontier replicas; an embedding's
      `padding_idx` row is modelled unread, so lint reports it dead (OLMoE) although a checkpoint's nonzero row is read;
    - per-entry liveness has no invariance kind for a per-position shift along a feature dim (`feature_softmax`'s
      logits, a centred norm's input): a parameter whose every change is one is not found dead;
    - **Index-level liveness** (the dead-parameter check, generalised). Each primitive states, per axis (position,
      feature, head, group, expert), which input indices each output index depends on: identity, all-to-all,
      mask-shaped, or a shifted / restricted range for concat, slice and reshape. A backward pass from the loss then
      gives the demanded index set of every tensor; a parameter (or the rows / columns / heads of one) feeding only
      undemanded indices is dead by structure.
      - Validation is general, not fitted to any example:
        - every rule gets a conformance test against autograd: predicted-dead entries have exactly zero gradient, and
          predicted-live ones are nonzero at a generic point;
        - a randomised test over generated graphs made from all primitives.
      - Real architectures are held-out checks, run unchanged after the analysis is built: MMDiT's last joint block
        (text queries dead, text keys and values live), CLS / pooled readouts, causal last-position readouts, register
        tokens, unrouted experts.
      - Done for every primitive (part 1, `liveness.py`, `linting.py`). Open: gathers' index maps are evaluated by
        running the op on integer labels (exact for a copy and checked by a permuted relabelling, but not a declared
        rule; a declared map would duplicate each op's executor); deadness is checked at one executed size; a
        hand-built graph needs `sizes=` consistent with its reshapes (the graph holds growth, not base sizes);
        cancellations beyond the primitives' invariance kinds (`Primitive.invariance`, carried per entry) and
        identical operands are not seen (e.g. a doubly stochastic mixing of identical streams); the frontend refuses
        runtime position extents (`x[:, t.shape[1]:]`) and constant-zero padding (`torch.zeros`, `F.pad` on features).
    - **Gauge directions** (`rescaling.gauges`). Open: shift gauges (a bias's feature mean before a LayerNorm, a softmax
      logit bias); pinned: delta_rule, depth stack ops, keymask, sink_softmax, offset, route's scores; the rules'
      conformance test skips norm clamp, BatchNorm, GroupNorm, constant_gain, crop / zero padding, the identity
      activation, a table scale and a position sum; the dense elimination (~3 s on gpt(12)) runs in every lint (task 36).

    **Prior-art follow-ups from Modula** (`references/modula`, `docs/papers/modular_norm.md`; 2026-10-23):
    - a normalised-update default: rejected as a global default (findings 2026-10-23 "A normalised-update default
      buys maximality, not safety"); open as a per-transform step (normalised SGD, declared non-worst-case update
      structures) with the duality-based optimizer below;
    - per-slice orthogonal init of a fused matrix (one stored QKV is drawn as one orthogonal matrix, `init_law`);
    - the cost of the tangent step, orders of magnitude over a raw step, most for rectangular matrices and the ℓ∞ ball
      (see `tangent`); the multiplier's warm start saves little;
    - tangent steps for directions that are LMOs of balls `UnitBall` cannot hold: a shape-function radius
      (update-RMS matching by shape: Muon's sqrt(max(rows, cols))) or a weight-relative one (LARS's Frobenius ball at
      the weight's scale); both are refused now (`Transform.unit_ball`);
    - **Precision theory, open (task 16; built in `tensor_engine/precision/`, see done.md).**
      - Stagnation: batch / tokens / depth crossings are checked only on shipped transforms with synthetic gradients,
        not as stored-weight stalls on a model; the experiment uses first steps (width axis only). SGD's step-law shape
        changes with width below about 1024, so a base-width law misses by 0.01-0.02 (experiment `KNOWN_GAPS`).
      - SGD memory class: a fixed beta1 is the linear-scaling regime (lr ~ B); the default slow SGD now gets lr
        B^2 D^-3/2. Decide which class presets declare.
      - Stochastic rounding: explain the W_out width slope of the SR/batch ratio (+0.12 vs 0; readout |A|/sigma_B ~ 0.5);
        the dominance rule keeps pure power laws while A/sigma < 1, so a 0.2-0.5 ratio bends slopes by up to 0.1
        unflagged (report a finite-ratio correction or flag it); `expected_variance` for a measured step law.
      - Range: a readout-aware entry law (softmax minus one-hot) where the Gaussian law fails; Adam's v as its EMA, not
        the instantaneous square; an init-scale reading for outputs of zero-init parameters (`d.forward` gives b_out 1
        instead of n^-1/2: lint misses the logits' init drift, `precision_lint.py`); a zero-init bias's trained RMS
        shrinks with width (-0.14 to -0.28) against `DOMINANT_PART` (findings 2026-10-30); the fraction check sees
        finite-size exponent corrections (up to ~15%) and is reported, not asserted. Adam's first moment m has no
        stored-tensor row (`Precision.moments` covers v only). `precision_lint.py` covers MLPs only (no transformer).
      - Accumulation: sinkhorn's backward sums stay undeclared (they cancel beyond independent terms, against
        `BOUNDED_PARTIAL_SUMS`; the per-sweep rate is not derived), so `lint` reports its ops unchecked. Measure the
        trained gains (contract, attend, softmax / norm / residual gradients, expand, feature_reduce, pool, grouped,
        mix, route, sink_softmax, depth_read); the residual depth gain reaches slope ~0.65, not its declared 1, in short
        training; the depth read's mixture grows with slope 0.42 at K = 16-256 (bound-only, its sources not
        exchangeable); delta_rule and the fixed-K sums have hand-derived declarations only; the normalised residual with
        a branch above unit scale is untested (no derivable graph); cross-attention query count. A one-hot row's count
        follows the encoding's uniform-id law (`UNIFORM_IDS`): a Zipf vocabulary gives the top id more. LayerNorm's
        feature mean is read at the uncorrelated gain sqrt(K) (`LAYER_NORM_UNCORRELATED`: latest swamping onset), sums stating
        `TRAINED_GAIN_READING` / `SHARED_BATCH_MEAN` at the aligned gain (earliest): decide one reading or report both.
      - AdEMAMix's `bias_corrected` is its inner Adam's: the slow EMA added to the numerator is uncorrected, its
        partial sum O(1) on its clock, so the exponents hold, but the flag test covers one-filter steps only.
      - `sde._filter_gain` reads a filter's coefficient exponent (0 or 1 in 1 - beta1) at two beta1 probes; kept over a
        `Transform` flag, which would restate the declared `step_scale_filter` and could disagree with it.
      - `lint` does not report `stagnation.schedule_tail` (the last T% of a schedule that stalls): it needs base values.
    - **Pathwise precision effects (cloud task 17; findings 2026-10-29/30).** Open:
      - seeded escape (`seeded`): λ where the path's curvature block outgrows the cross block (its sign, a task
        statistic, picks x ∈ [x²/y, y]); a trainable op between the factors (a bias over the copies is a third factor
        of the mode); a norm / softmax between them (its internal sums are no declared reduction, so the seed is
        undetermined); equal-row neurons (the IR expresses copies only through `expand`: an init override marking a
        parameter's slices along a dim equal, read by `copies.computed`, would express them); λ for Adam / sign / Muon
        (a noise statistic); λ under gradient-coupled L2 and unequal 1-β₁ or lr·wd exponents of the two factors; λ's
        batch exponent (SGD's SDE lr ∝ B makes the coupling grow along B; `sde` has no critical batch to saturate it);
        the O(1) projection of a rounding error onto the mode (shuffled predictions are anchored); `coupling` on a
        right factor dominated by its random init; sparse seeds (bf16 round-to-nearest storage); the curved shipped
        path's bf16 SR escapes run ~1 step late for tanh and ReLU alike (40 seeds, +1.0 ± 0.35 pooled, findings
        2026-10-30): candidates are the seed's projection constant (`mode_seed`, E ln|Z|), the step-1 entry offset,
        and kink crossings under rounding (ReLU);
      - `adam_eps_above_noise` (fires when `first_update != 1`): decide whether its "finite-width noise" is the TP
        limit's sampling noise (then it stands) or rounding (then zero-init exact zeros carry none and it belongs to
        the `onset.cancelled` parameters);
      - compounding (`compounding`): the sign of v's bias and the noisy-accumulation onset need per-entry gradient SNR
        (task statistics; both branches reported); fused Adam kernel unmodelled; no error bound for the mean-field
        ratchet / sum; the feedback of deviation-independent multipliers (Adam's stalled-low v: ×1.4-1.95 moves the linear edge to
        m·f < 1 until frozen v rises), loss spikes at scale and the duration stall; its structured-step update ratio
        and `precision.stagnation.ratio`'s noise-averaged one are two readings of one step (Adam W_q: (B/D)^1/2 vs
        B/D under weak force): state when each holds, or derive one;
      - width and divergence: the TP σ bound needs a forward-mode tangent of a `Series` and an iid-perturbed matrix
        kind (the tape is reverse-mode), and the r^-1/2 rate after init (item 5); widths ≥ 1024 at saturation;
        escape-time distribution for reordered fp32;
      - frontend: base init stds are the sample std of unseeded draws (`frontend.py`, `base_init`), so constants move
        1-3% between processes; derive them from the declared init law;
      - release power (`PROTOCOL.md`, "Noise floor and power"): measure r̂ from Stage 2's P residuals before go / no-go
        on gates 2.1 / 2.3. User decisions: an all-seed fit window, an SE-based claim rule, the seed count if
        r̂ ≳ 0.75; whether "P optimum" is seed 1's argmin (`sweep.proxy_lr`, as implemented) or the parabola fit.
    - **superset of Modula (2026-10-23).** Missing today:
      - *Automatic duality-based optimizer: open parts* (`dual.DUAL` landed, done.md):
        - a tied or packed parameter's `max_norm` step is within a factor C of steepest descent only for an exact own
          step; the executed Newton-Schulz one is not exact;
        - `Dual(solve=True)` (ADMM where C > 1, one SVD per operator use per iteration) is too slow as a default: a base
          proxy with d < sqrt(vocab) (d = 128, vocab 32000: C = 1.4) runs the within-C step, so its tuned base constants
          carry an O(1) proxy-vs-target factor of at most C;
        - a max no use's norm bounds along the scaling axes is refused; the uses' derived multipliers are not in their
          norms (findings 2026-10-30);
        - a tied lookup's change grows like n^(1/2) at 128 positions, d <= 128 (hypothesis: d below its gradient's
          rank): `Dual(rank="auto")` is not validated on it;
        - width transfer of one base lr under DUAL is validated only by CPU conformance; a GPU lr sweep is not packaged;
        - grouped W_o's 4-16 head crossover is unexplained, steeper under DUAL through the lookup's column step
          (findings 2026-10-23);
      - *Lipschitz certificates* (`lipschitz`, done). Open:
        - the heads' spread premise (`lipschitz.spread`) covers attention's scores and average, not the delta rule's
          heads; it is measured at one shape, not derived from the rules, and training can concentrate a head;
        - Sinkhorn's 4^iters (a contraction argument needs more than the bound algebra's sums, products, min and max);
        - no rule: grouped convolution and unsplit spatial unfold (two dims in one executed axis), batch-statistics
          norms, position sums (the constant is the reduced count, which the certificate's context does not carry);
          no finite bound: top-k routing and key masks;
        - growth (`lipschitz_growth.exponents`) along depth only for blocks affine in their stream input's magnitude with
          a Lipschitz constant free of it (pre-norm streams); unit scaling's op constants, fixed tables and dim-read
          key counts have none. Theta(1) along depth at alpha = 1 hides exp(sum c) (findings 2026-10-30).
      - Already covered or exceeded: width / depth transfer (plus batch, duration, heads, experts, ε, wd), numerical
        soundness (unit-scaling gauge; precision analyses in `precision/`, reported by `lint`).

11. **Reference-audit follow-ups** (`docs/done.md` P0.11.x). Open: 11.1 paper references, 11.3 gain lr, the post-filter
    transfer validation, 11.6 Adam feature learning.
    11.1 **Paper references.** Every `PAPER_CLAIM_RECORDS` field has TeX evidence (findings 2026-10-25).
    `primitives/sinkhorn.py:1` calls its last step a column step without saying its matrix is mHC's H_res transposed.
    Papers that README and findings cite only as components (Adam/AdamW, LoRA, RoPE, ALiBi, GQA, MLA, Kimi Linear,
    ViT, ResNet, LayerNorm, GELU, HDiT, SambaY) have no notes; no rule is attributed to any of them.
    11.3 **Gain learning rate.** The constant gain lr rests on the gain step's attained magnitude, now stated (`attained
       step magnitude`, every damped update its transform's own assumptions do not entail), not on cotangent alignment
       (`docs/research/gain_cotangent_nondegeneracy.md`). Proved: alignment and step-1 attainment at init for any
       readout scale (incl. $R_{ij}=\Theta(n^{-1/2})$); the reference-cotangent premise fails for trained weights. Batch
       (fixed B): alignment under the input-span spread $\psi_V$, step-1 attainment iff the aggregated cotangent is
       $\Theta(1)$ on a fixed energy share. Open: trained nonvanishing $P(Z^{g_T}\ne0)>0$ (M1; M2 reduces to the newest
       readout update, missing lemma in the note); growing B; the gain-only sweep at a longer horizon and at width 64
       (CPU, 200 steps: optimum +0.55 octave 128→256, +0.01 256→512; findings 2026-10-29). The
       per-basis conditions are written out (note §5); Muon's is entailed by its certified input capture (only where the
       executed step keeps the Newton-Schulz row space; `uncertified input capture` entails nothing).
    - **Post-filter SDE transfer validation.** Open: calibrate each batch/duration residual with a condition-matched,
      defensibly exchangeable known null, then settle fixed-beta transfer. The three-block batch and duration-through-16x
      measurements are descriptive, and the duration residual remains unexplained (findings 2026-10-22). A held-out
      fixed-β batch check exceeded the regression tolerance: noise or a real failure of the rule; settle which.

    11.6 **Adam feature learning (formalization).** Done for batch 1, any `d`, one repeated input (`docs/done.md`
       2026-10-28). Open:
       - `B > 1`: no iff in θ alone; the six-input batch counterexample's population cancellation as an exact
         every-step width-limit invariant (the finite-width regression reports only fitted slopes);
       - `SlowTail` activations without an exponential tail (`φ'(R+a)/φ'(R) → 1`; none shipped): no cumulative
         statement, and the scaled limit can vanish (β₁ = 0, θ = (1, −1));
       - relu6 / hardsigmoid: the exact per-step condition (a near-kink cone condition is sufficient) and the
         executed-run corollary (HLimit's no-atom lemma at levels other than 0); sin (near-root limit, not
         formalised);
       - `β₂ = 0 < β₁`, linear tails: the SiLU/GELU near-root limit (paper proof, not formalised) and the cumulative
         iff / ReLU no-atom bound at `β₂ = 0` (Lean keeps `β₂ > 0`);
       - L4 stays an open neighbourhood (positivity only; a probability constant would be exponentially small);
       - any uniform-in-t floor needs a coercivity or persistent-innovation condition; TP IVb's false Lemma 3.1.5
         cannot supply it (`docs/papers/tp4b.md` 9a).
    Done in a separate session (2026-10-06; findings): the weight-decay equilibrium under momentum (claim part (d), the
    correlation factor K), the Malladi / Complete(d)P attributions, and CLAUDE.md's ε ∝ B^-1/2. Still open from it:
    - **Power Lines decay conflict.** The external power-law quadratic argument remains unverified: its asserted
      reduced risk and global-optimum exclusions need a complete derivation; the exact-recursion numerics are
      exploratory, with no conclusion (findings 2026-10-22). Only a complete result can justify a model-scoped
      final-loss qualification; generic schedules report trajectory matching only. Then run GPU arm D and merge GPU arm N with the
      P2.16 wd-transfer sweep; both require a JUPITER Slurm bundle.
    - **SDE limit for transforms that normalise after the momentum filter.** Done (task 47, `docs/done.md`): Adam's
      frozen-parameter horizon increment (Lean, every memory class), the executed tie, and Muon's M1 with the
      counterexample. Open: (a) the moving-parameter SDE limit (the proofs freeze the parameter), and the β-clock
      exponents (the frozen model is indifferent to the clocks): diffusion for κ<1, integrated-OU endpoint at κ=1,
      homogenisation corrector;
      (b) in Lean, D3 and C5-C6 (`docs/formalization.md`); (c) fixed-memory Muon stays underived: its
      susceptibility is positive only under a spectral condition (near-isotropic, paper-only) and fails at condition
      number ≈ 1e4 in a 2x2 family; (d) validated response declarations are not yet consumed by the joint lr / beta
      rule with an executed-path regression (the default Gaussian `TrainingScale.innovations` derive Adam's).

12. **Test runtime** (targets 5 / 15 / 5 min on 4 cores, no file over 3 min; task 66 left full 47 min, fast 16 min,
    Lean differential 0.5 min). CPU-bound; open (profile and estimates: PR #115):
    - Rule evaluation in `derive` (14 % of suite CPU): ~200k tree evaluations per derivation; compile rules to closures.
    - The desiderata case split: a fresh `Highs` model and row forms per branch; reuse one, prune known-infeasible sets.
    - `_couplings` (`parametric_explore`, `_components`): not yet profiled finely.
    - Propagation re-sweeps: one graph sweep per contraction in `derive_propagation`.
    - Derivation memo: unsound as a library cache (tests patch engine rules; `derive` writes ContextVars); a dozen
      test call sites could share via `tests.cached.copied` (~515 CPU-s).
    - The rulecheck corpus build (~900-1000 CPU-s) and `helper_only[contains]` (a witness search that can't succeed).
    - `test_tp_particle_level`: 5440 `LimitModel` runs of series bookkeeping; `_radial` nests one jvp per Taylor degree.
    - Files over 3 min: `test_lipschitz` and `test_conformance` (torch execution), `deepseek_v41_muon` (two replica
      derivations), `test_claims_blocks` (`torch.randn` draws); `test_rule_findings_grid` near it (35 derivations).
    - `coord_check_axes`, `hdit_jupiter`, `damping_regime`: HDiT and replica derivation time (the items above).
    - `--changed-since` selects nearly every file for an engine edit (imports inside functions).
    - Harness: `_SharedCopies` detects changes one container level deep; the real `--shard` command line is run on one
      shard per selection (the rest through `select_shard`).

13. **Optimizer calculus follow-ups (task 24).** Open, each with its reason:
    - Adafactor's beta2_t = 1 - t^-c (c < 1) is a self-scaling clock between FIXED and SLOW: no memory class expresses it.
    - Adam-mini's per-head Q/K blocks need the score's contraction axes in `ParamGeometry` (rows are used: constants only).
    - A weight-relative step from a zero init is not executable (its floor is in units of RMS(W_1) = 0; it would need
      an absolute floor); LARS's original pre-filter ratio and LAMB's in-direction decay are not executed.
    - AdaMuon: its rank crosses over near n ~ 1e3 (flat below, capped at ~424 lifted modes above, `SIGN_FULL_RANK`):
      the engine emits the flat rule at every width. Derive a rule across the crossover, and the shared-input action
      (`SIGN_SHARED_INPUT`; relu MLPs deviate at step 4).
    - AdEMAMix's mixed memory (fixed fast EMA, slow EMA on the horizon) is not a memory class; MARS's exact form and
      global clip are not per-tensor steps.
    - `drawn_step` (Adam-mini's blocks, Adafactor and the row / column post-step moments on several uses, Sign
      Newton-Schulz, Sinkhorn) draws Gaussian entries, blind to heavy-tailed signals (post-step moments on one use
      are closed forms in the law, an entry moment reads its E ||G||_1); a Gamma-matched draw of the signals' tails
      would remove that bias. Relative's first step on a vector needs the law to carry the stored init RMS.
    - A drawn first step is refused above `DRAWN_ENTRIES` (2^24 entries), so those steps on a realistic vocab x d
      embedding or head (50k x 1k) have no first-step prediction until a closed form or a draw that does not
      materialise the matrix replaces them.
    - The capture ledger constant is read at the fixed `capture.BETAS` (0.9, 0.99): exact for Muon / MARS-Muon (own
      momentum), not for a filter built from the group's beta1 (beta / (1 - beta) ranges 9 to 99); the group's betas
      would need to reach capture.
    - Lean: no claims yet. Candidates: the trust-ratio norm identity, the rank-one exactness of the factored second
      moment, the AdEMAMix per-step bound, the MARS-approx kernel identity.
    - Capture on a manifold is uncertified (`Constraint.keeps_row_space`): the retraction's radial term
      -(<W, U>/r^2) W (Stiefel's -W sym(W^T U)/s^2, a binding ball clip) leaves U's row space, and no bound on its
      share of the executed change exists. With one, a per-row sphere's normalised step on its out side (U D, column
      norms) still leaves it: the stream side (`roles.stream_sides`) would then have to reach the derivation.
    - NorMuon's rows moment is a deterministic guard only at literal full row rank (`UNIT_ROW_MOMENT`), read off
      exponents only where fan_out grows strictly slower than fan_in and the rank cap; equal exponents (a fixed head
      against a fixed R, d_ff against d) rest on attainment, as does every case short of a bound on Q's row leverages.

## P1 — reruns

7. **Duration exponent gamma** (finding 2026-10-02). The tuned cosine-to-0 peak lr per horizon falls as T^-γ with
   γ ≈ 0.36 (width 128, T = 1k-16k, 2 seeds) against the engine's fixed-horizon
   ½. Open: rerun as a fixed-horizon sweep with more seeds and widths, and explain the gap:
   - candidate explanations (external, unverified, `docs/research/adam_clock_rule.md`): the residual-weighted spectrum
     exponent q with the schedule endpoint (cosine: γ = (3q − 2)/(3q + 1), 0.36 at q ≈ 1.23), a decaying
     signal-to-noise profile, or a horizon-long β2 with a fast β1 (γ = 1 − ν/2); measure q and check whether β was
     held fixed in the tuned runs; test the schedule endpoint and the per-beta clocks;
   - decide whether `sde` reports the duration exponent as undetermined / a measured structural input (also in the
     fixed-horizon rule lr ~ sqrt(B) D^-gamma).
8. **Rerun key pre-fix results with 3 seeds** (everything before commit dc7c72e had embeddings at
   1/sqrt(V)): geometry presets, calculus-derived transfer (incl. SOAP's measured spread), depth coherence. Rerun `calculus_transfer` SOAP at base eps >= 1e-5: it ran at 1e-8
   (eps / ||G||_F ~ 4e-9, below float32 resolution), so the measured spread (0.75, 0.2) and drift may be affected.
   T7 (2026-10-03): the participation-ratio statistic itself does not depend on eps or dtype in the dense regime
   (float32 vs float64, damping 1e-8 vs 1e-5: identical to three digits); whether eps affected the drift measurement
   (rank-deficient early steps) still needs the GPU transformer.

## P2 — connect to reality

12. **Probe-measured structural inputs.** The frontend measures, from one or a few forward/backward
    passes, and annotates the IR:
    - P_eff (and its growth with width; P_eff = S_qq w / γ², T3);
    - position correlation beta;
    - gradient noise scale;
    - the decay exponents of E[δδᵀ] and E[xxᵀ] per hidden layer (SOAP's spread is derived from them,
      `Rotated(decay=...)`, T7; Muon's gain at K > 1 uses reads the spectra themselves, `SpectralProbe`, T11), with the
      identification condition n_eff ≳ n^(1-a); then predict the transformer's
      26 / 52 / 74 and 4.7 / 6.1 / 6.3 from the measured spectra (GPU task);
    - Muon's effective rank, set by the decay of the gradient's singular spectrum (`Orthogonal` assumes a
      flat spectrum over min(R, fans), `calculus.FLAT_SPECTRUM`; findings 2026-10-02), like SOAP's spread;
    - gamma (P1.7);
    - attention's effective number of keys K_eff = 1 / sum_k p_k^2: the softmax / attend rules assume spread
      attention (K_eff ~ keys, `assumptions.SPREAD_ATTENTION`); sharp heads and attention sinks at long
      context have K_eff ~ O(1), where per-entry and init readings under-estimate; the score lrs hold (findings
      2026-10-29).
    These are inputs to the theory, like shapes, never fitted rules. Goal: predict HDiT's drift.
13. **Positions and batch** (settled 2026-10-29, findings): open are
    - positions grown with the batch on a ray (positions = seq, seq growing tokens per step) count the step noise
      twice (Adam lr ~ B): stated (`PER_TOKEN_POSITIONS`), refused only when `positions` names `batch` / `tokens`;
      the ray-level coupling needs a link between the graph's axes and `sde`'s;
    - the noise count per token along width and depth (separate from the sign-coherence P_eff), assumed fixed;
    - one structural mark on a loss input for "pairwise" (validate._objective / _loss_positions read shape, TP its K
      axis, the frontend Axis.keys); the shape test misreads a loss input with two position axes.
14. **Rule findings** (settled 2026-10-29, findings). Open, each narrowed:
    - now that the rule language landed (#16): `delta_rule`'s cross-slot second-order terms (dq dk, dk dv, dβ dk; bind only if two
      inputs both change past their init scale);
    - a pre-norm stream's final norm: its tangential share falls with width at CPU sizes (slope about -1/4): constant
      or a small exponent (GPU sweep, width >= 4096);
    - concat's training backward over-estimates a diluted part under column-normalised updates
      (`INPUT_PROPORTIONAL_UPDATE`): route, an optimizer-derived input-proportional property per consumer read by
      `Concat.backward` (beside `Assumptions.update_alignment`), plus Lean `BwdHyp.concatTraining`; a width part next to
      a fixed part cannot be traced (a `Dim` that is a sum of power laws);
    - `gradient_scale=INIT` overstates W_q's SGD lr (understates Adam / Muon eps) by (T / D)^1/2 once T_eff > D (keys
      and values read from one input of width D); `damping` / `onset.orders` step-1 transients likewise. Route: the keys'
      and values' common producer from `provenance`, its width setting the T_eff / D term in `Contract.backward`.
15. Validate the final-norm epsilon finding (large width; low priority).
15a. **MoE granularity conformance** (found 2026-10-29): `test_routing.py::test_granularity_conformance` passes on 3
    seeds only through one top-k flip; the 6-seed median routed change is about -0.45 against the engine's 0 under
    either eps convention (selection flips at 32 tokens, or a rule finding). grouped / hyperp delta W_o sits at its
    0.25 tolerance (0.248). Both block redefining `validate.BASE_EPS` on the mean loss (dropping the `/ seq` and the
    experiments' hard-coded `BASE_EPS / 8`, `/ 4`): tried, moves both past their tolerances.
16. **Weight-decay principle.** Theory done (2026-10-04: claim `weight_decay_equilibrium`, `parameterize(decay_radius=...)`;
    `docs/done.md`). The default reading "update" reproduces the old lr·wd invariant by arithmetic; only "init" carries
    the equilibrium-radius principle. Open: the **wd-transfer GPU experiment** (spec in findings 2026-10-04 "Noise-scale
    claim ... (PR #3)", section C: widths 128-1024, arms update / init / no wd, 3 seeds). It validates a prediction (does
    the tuned wd transfer under each reading?), it does not choose or fit a constant. **Default-reading decision,
    recorded:** the default stays "update" until it runs; if "init" transfers and "update" drifts, flip the default (one
    line in `parameterize`, regenerate the golden dumps), otherwise record that the fixed timescale is the principle.
17. Input norm types (one-hot vs dense RMS) in the IR, with operator norms per layer from them. The
    executor's base constant is fixed; the engine side still assumes O(1) inputs. Vocab as a scaling
    axis; the u-muP vs muS embedding-lr question.

17a. **Validate the frontier rules in training** (GPU; after `frontier-arch` merges). Run 2026-10-06 (findings):
    width transfer (V4, V4.1, K3), experts axis, mHC depth. Follow-ups:
    - V4: extend the published grid at width 64 (optimum on the edge) and add a seed bootstrap of fitted optima and
      drift to the transfer reports; V4.1 / K3: wider grids (several optima on edges), K3 with a plain residual, the
      depth axis;
    - mHC report (`experiments/frontier_mhc_depth.py`): compare "exact" rows with their prediction too (today only
      upper_only rows are checked), use a seed-sd-aware tolerance (a fixed 0.15 flags dB_own +0.25 ± 0.31 as
      exceeded), and explain the early-step mismatch of the exact rows (step 1: d_a_res -1.38 vs -½; agree by 300);
    - mHC: make the mixing's contraction on the deviation subspace a structural input to the `hyper_stream_deviation`
      reading (it is `upper_only` today), retest with base_res ≥ 8 I or L ≥ 128, and run depth lr-transfer with and
      without the mixing's L^-½ (is a lazy mixing harmful?);
    - LoRA: tune the width-1024 baselines (copied from 256), A's sphere radius x16 at a lower lr, a HyperP-pretrained
      base, a derivation of A's trained norm.
    Original list:
    - width transfer of update-RMS-matched Muon with one shared lr (the engine predicts drift ~ n^-1/2 for hidden
      matrices) against engine rules;
    - transfer along the experts axis;
    - Block AttnRes: no depth factor needed.
17b. **Larger and longer runs.** Run 2026-10-06 at 25M parameters on TinyStories (findings): width transfer holds (small
    drift). Open: a larger text corpus (TinyStories is the only one on disk). Earlier: every validation was width ≤ 1024,
    ≤ 3000 steps, on small tasks. Pick one GPT-style run on real text that is as large and long as the single GPU allows.
    Check that transfer holds there.

## P3 — larger refactors

- **Lean helper duplicates (trains 7 and 9 audits).** tanh: `hasDerivAt_tanh'` / `GenX.hasDerivAt_tanh` /
  `Univ.hasDerivAt_tanh` / `UniformInTime.Tanh.tanh_deriv`; private `Training.tanh_lip` (`AdamMoveLimit.lean`) vs
  `GenX.lip_tanh`; `continuous_tanh'` / `ActLower.continuous_tanh` / `Univ.continuous_tanh`; `GenX.tanh_sq_le_one` /
  `ActLower.tanh_sq_le_one` (Mathlib `Real.tanh_sq_lt_one`); `UniformInTime.D_interval`. Gaussian second moments:
  `integral_sq_gaussianReal_zero`, `Rates.integral_sq_gaussian` / `integral_sq_std`, `ActLower.integral_sq_gauss`,
  `NonSmooth.gauss_sq` (kept: `Rates.Gaussian` is heavy for `MlpInit`); `integrable_one_add_norm_pow` ×4 (RatesGeneral,
  Stein, RegLLN, `VardimPL.PLCovariance`). `Univ/Haar/Witness.isClosed_opNormLe` (per-block
  `DepthRay.isClosed_opNormLe`). Near-duplicates: `CDC.Spec` vs `VardimReal.Spec`, `CDC.Backprop.Stacked` vs
  `StackedMLP`, `CLT.cvp_of_tendsto` vs `Blocks.cvp_of_tendsto`. One copy each where the import cost allows.
- **TorchLean / FloatLib (later).** github.com/lean-dojo/TorchLean (MIT; arXiv 2602.22631) is a Lean 4
  framework for neural networks: typed graph IR with semantics, verified autograd, CROWN/IBP certificate
  checking. It depends on FloatLib (proved rounding semantics, certified intervals).
  As of 2026-10-01 TorchLean is v0.1.0 with daily API churn. It pins Lean 4.34.0 / Mathlib v4.34.0
  (ours: 4.34.1) and builds with warningAsError. It is documented for Windows/WSL; it is untested
  natively here.
  Look into:
  - FloatLib for certified interval evaluation in the nondegeneracy certificates (P0.3);
  - TorchLean's bound-propagation soundness as the template for rule-level verification (P0.2);
  - its layer specs to replace `formal/.../Ops*.lean` once its API settles (or vendor files).
  First step: a scratch-directory spike checking that FloatLib (then TorchLean) builds as a dependency
  of `formal/` on this machine. Done 2026-10-04 (findings "Noise-scale claim ... (PR #3)", part E): **FloatLib builds**
  against Lean 4.34.1 / Mathlib v4.34.1 (4178 jobs, no warnings), so it can be added to `formal/lakefile.toml` when
  P0.3 needs certified intervals. **TorchLean does not build natively on this Windows machine** (its `dynlibs` C
  library needs a `cc` that Lake finds); it needs Linux / WSL: re-run the spike there with `lake build NN`, which may
  also hit `warningAsError` deprecations on v4.34.1.

- **Primitive hook review** (at the frontier merge). `frontier-arch` adds base-class hooks: `copy_axes`,
  `deferred_inputs`, `visible_keys`, `hidden_after`, `pair_inputs`, `pair_restriction`, `contracts_pairs`,
  `keeps_history`, `bilinear_score`, `rescaling` (was `homogeneous`; its degree-0 norm input is the fact
  `Norm.invariance`'s `SCALE` also encodes), `traced`, `conformance_case`. Each is general in principle, but the hook
  count grows with each architecture family. Check whether a smaller set of concepts (e.g. one description of which
  axes an op reads, sums and keeps) subsumes them.
  Cloud wave 2 added `first_step`, `first_step_excluded` (T11), `equivariant`, `copy_flow` (T12) and `invariance` (the
  integration pass's consolidation of T11's `null_shifts` / `null_param` and T12's `scale_invariant` / `free_inputs`; T9's
  `sums_copies` became `copy_axes(op, repeated=True)`). Include them in the review; open: declare the sound invariances not
  yet declared (`SCALE` through linear / gain / scale), which may add first-block zeros.

20. Envelopes for init scales (sigma is still pinned to per-axis values).
21. SOAP's spread: derived from the gradient covariance's spectral decay (2026-10-03, T7: `Rotated(decay=...)`,
    `gradient_spectrum`; spread = clip(2 (1 − a), 0, 1), asymptotic: over a 4x range of widths the apparent spread is a
    local slope between 2 (1 − a) and 1). Open: the decays a_out, a_in themselves, which are structural inputs from the
    probe (P2.12). SOAP's measured (0.75, 0.2) is not predicted: inverted through the model it gives asymptotic spreads
    (0.63, 0), a hypothesis for the GPU run.
22. SOAP's rank-one rule needs eps / ||G||_F above float32's noise (findings 2026-10-02; the conformance failure was
    the harness's base eps 1e-12, now `validate.BASE_EPS = 1e-4`; SOAP passes). Stated as
    `calculus.DAMPING_ABOVE_ROUNDOFF` on two-sided rank-one `Rotated`. Open: a dtype-aware damping floor in the
    executor relative to ||G||_F (a numerical constant, not a fitted one; a clean floor needs ~sqrt(n) u ||G||_F,
    which starts to damp genuine dense coordinates near n ~ 4096 in float32): decide with evidence.
23. SOAP's second moment at a basis refresh stays with the eigenvalue rank (stated approximation, 2026-10-05).
    Open: a transport option (rotate v with the basis change) and evidence on which one tracks the true second
    moment near degenerate eigenvalues.
24. Conformance with a frozen stream start: freezing a depth-scaled stack's embedding fails conformance loudly
    (onset's stream start stands for a typical layer's stream, but the recorded tensor is the frozen embedding's
    output). Pinned by a test; needs onset and the recording to refer to the same quantity.
26. The execution golden is platform-sensitive (float round-off on another OS / torch changes thousands of rows), so
    cloud workers cannot validate it. Consider tolerance-based comparison for float rows.
27. Release-run harness: run the real GPU validation ladder. A CPU dry run (`experiments.release.dryrun`) covers every
    stage's entry points offline, and DDP / FSDP2 resume is bit-exact on 2 CPU processes; hardware (NCCL, bf16 FSDP),
    multi-node mechanics and training outcomes remain unverified. Open: the engine trace's memory and lint at release
    vocab / seq are measured first by the 1b environment job.
    - Gate 1a.1 (findings 2026-11-03, 2026-11-04): a row is one-sided in the direction its crossovers move it
      (`Derivation.crossover_reach`, probed) and gated beyond by their joint fitted law (fits, a > 0); a coefficient
      not derived leaves it undetermined; SP's rows resting on violated requirements are reported (PROTOCOL change log
      2026-11-04, 2026-11-05). Seed counts come from the power rule on a GPU pilot at the registered widths
      (`slurm/coord_chain.sh`); the CPU check gives Llama 3; DeepSeek none (its stream rows are undetermined).
    - Open (user, 2026-11-04: recorded, nothing changed): (i) the 3-seed pilot's spread reads low, so the true power
      is below 0.95 in about half of pilots; fix: a larger pilot or an upper confidence bound; (ii) power is per row,
      not joint (about 0.95^k over k independent edge rows, floor 1 − 0.05k).
    - DeepSeek is not release-ready: (i) its enc / dec stream changes (Engine, μP) are undetermined: the hc mixers'
      crossovers sit on a gain-1 cycle, and the row mixes powers of the claim with weights not derived (findings
      2026-11-06), so the pilot supports no count; (ii) module conformance, 273 checks (P0.10.2; task 38).
    - Decided (user, 2026-11-06): fit the weighted mix of path terms directly (the derived law with several terms,
      as the low side already fits the derived law), for every tied row, not only cycles: a finite tie of a
      claim-free part with a claim-reading one is the same mix, so `Reach.law`'s single power is exact only for a row
      that is a pure power of the claim. A dedicated follow-up task, general across rows; the extra widths (to 2048)
      registered in PROTOCOL before any stage. It needs each path's coefficient kμ: the hops (`solve._hop_rates`) give
      μ, at ≈ 9 s of a DeepSeek arm's 61 s probe (8 crossovers × 32 hops, measured 2026-11-06).
    - Probe cost (PROTOCOL change log 2026-11-05): DeepSeek's derivations and probes take ≈ 55 min per coord run on 4
      CPUs, ≈ 51 of them SP's unsettled derivation; open: reuse a probe's unaffected upstream values (≈ 34%), cut a
      diverging raised sweep early, and stop an unsettled derivation sooner.
    - Module conformance in 1a.1 moves to the calibrated gate (`validate.off`, allowance 0.4) with its seed count
      from the registered power rule at the 0.05 rate, as the low side's (decided by the user 2026-11-06; a follow-up
      task after train 11). Until then it keeps |error| ≤ 0.4 at 3 seeds on the mean per-seed slope.
    - Also open: the joint law omits the cross terms of crossovers acting multiplicatively (stated, `coord.low_side`);
      gradient rules' claim readings are not recorded as crossovers; `BaseCount` matches a claim argument by name and
      exponent.

## Open questions (not tasks yet)

- **Nonlinear learning-rate transfer.** Every fixed-T Gaussian tanh uniform loss/conditional argmin transfer, one-step
  zero-readout rates (loss exactly (ηqₙ − 1)²/2: LLN rates for one feature moment, not the T-step network), and
  arbitrary-T stability at a sample-dependent η_n → deterministic η₀ are proved in Lean. Linear SP witness, all groups
  trained: the smallest compact argmin →P 0, the largest does not →P 0 (n ≥ 10⁶ eventually). SP tanh, all groups
  trained, any fixed T: nη̂_min = 1/K + O_P(n^-½). Open: a selector bounded away from 0 with probability ≥ p > 0 (then
  no selector transfers, p6 (1.2)), and p6's law a* = √(2/π)(1 + e^{2q}). First missing piece: a uniform-in-n lower
  bound on P(r₁ changes sign on [c, η̄]). At order-one η, tanh(h'_i) saturates to −sign(η r₀ g_i) off O(n^-½)
  transition coordinates, so r₁/√n ≈ −m sign r₀ + η|r₀|Ŝ, Ŝ = Σ z_i sign(g_i)/√n; needs the deterministic saturation
  error (p6 Lemmas 5.1–5.3, 6.1) and P(Ŝ > s, |r₀| ∈ [ρ₁, ρ₂]) ≥ p (Ŝ is not Gaussian given (u, A)). D_T grows like
  T²·4^T (C_T ~ T·2^T from residual growth and kernel drift against Θ₀; D ∝ C²); a T-free one is open. First missing
  lemmas: root-n centered η-sensitivity/increment bound with uniform pivot control for the original Gaussian
  fourth-root rate; limiting response after slowing one group. One-step transfer is unconditional at y = 1/512
  (`tanh_one_step_lr_transfer`) and at y = 1 on [1/4, 5] with an O_P(n^(−1/3)) argmin rate
  (`tanh_one_step_lr_transfer_order_one`). Open (`docs/research/lr_transfer_instance.md`): the n^(−1/2) rate (a
  width-independent second η-derivative bound on `initialGood`); p4b §7's y ∈ [1/2, 1] family. Argmin-set transfer
  without uniqueness (every T, t ≤ T) and sign-change zero stability are proved (`tanh_argmin_set_transfer`,
  `tanh_crossing_zero_stability`); the sign hypothesis is witnessed only at T = t = 1. Slope tyK at η = 0 holds at
  every horizon (`tanh_horizon_noncollapse`); its explicit non-collapse radius (~1e-25) is vacuous in practice. Only T
  = t = 1 localises the optimum (1/K). At target 1 on [1/4, 5], S_1 = {η*} and η* ∈ S_T ≠ {1/K} at every T
  (`tanh_lr_transfer_order_one_every_horizon`). At T = 2, `tanh_two_step_order_one_displacement` holds
  unconditionally (certificate checked in Lean, TwoStepCert library). Open: f₂ < 1 on [1/4, 7/5] would give
  S₂ ⊆ [7/5, 5], i.e. the whole optimal set 3/25 from 1/K (more slabs of the same certificate). At a zero readout the
  hidden gradients vanish at step 1, so the first-step loss cannot detect the hidden lrs (a step-1 fact; its engine
  bridge is tested). Task 53's engine tie (a changed exponent sends η_n to 0/∞)
  is not done. Adam needs optimizer-state continuity/tail bounds; growing T needs uniform-in-T control of the
  recursion bounds.

- HDiT merge / split (findings 2026-10-31). Derived: crossed fans' inits solved on joint rays; zero-init writes into a
  stream whose start vanishes at init bounded at the start's change. Both fire outside HDiT
  (`transformer(ff_axis=True)`, `two_stage_stack`; executed conformance, Adam and Muon, in tests/test_piecewise.py).
  Every rule held at a per-axis product is stated with its parameters (`crossed-fan inits held`, `inits held on joint
  rays`, `per-axis product kept`). Open:
  - SGD keeps the init reading: its step is sized by the run's largest gradient, which needs the init-time gradient
    with the zero-init writes at zero; the engine reads them at their grown size (claims.LINEAR_ZERO_INIT_GROWN).
  - crossed inits are held where the joint init is not returned: no certified atlas (two_stage_stack's merge, over
    budget even at 2048 units), the desiderata off the atlas (a weight read both ways holds a^-1 b^-1 where the
    derivation along a = b gives n^-1/2), shares oscillating as envelopes (moe_block), a failed evaluation
    (deepseek_v4's router), init_independent_of rays.
  - cost, head vs master (one process each, interleaved): moe_block SGD 3.0 / 1.1 s, Adam 11.8 / 6.0 s, Muon 25.8 /
    8.4 s; deepseek_v4 Adam 169 / 110 s; rules equal. The rest is the floated attempt's coupled passes, which show
    that its coupling fails (moe_block Muon: 1.0 + 7.3 + 1.2 + 6.1 s until the envelope shares oscillate; deepseek_v4:
    one 43 s pass ending in the failed evaluation); the held attempt reuses the coupling-free passes and every
    per-axis solve. Not cut: an earlier refusal would have to guess that the shares will not settle.
  - the trained reading's crossover is w* = 32 (init / aligned change)^2 at ratio 1 (`experiments/crossover.py`): 135
    at the check's lr 2^-8 / 10 steps, but the aligned change shrinks with width below it, so it is reached at 512.
    At lr 2^-6 / 40 steps (w* ≈ 4) merge / split fit +0.07 / +0.18 (pass), per doubling up to +0.65, and three
    zero-init writers grow with width (+0.34..+0.51): open (findings 2026-11-02). No Muon conformance test yet.
- HDiT four-axis CPU transfer (findings 2026-11-01): no sweep passes its gate on a noisy proxy. Open: the engine's
  optimum drifts like SP's along width_mid (-0.60 above the proxy) where its init and lr equal μP's (candidate: ≥2-D
  decay, lr·wd fixed vs μP's falling; untested); wo_lm drifts up (+0.40). The JUPITER bundle (`experiments/hdit_jupiter/`,
  larger widths and depths, more steps) is ready for the user to submit; never run, its smoke gates are untested on GPU.
- CNN lr grid not bracketed.
- Formalize Proposition 4's scoped entrywise degree-0 gauge invariance (`docs/research/cross_arch_constants.md`).
