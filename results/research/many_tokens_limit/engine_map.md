# Where Q (tokens per step) enters the Tensor Engine: a factual map

Read-only study of master (b544cda399) plus `origin/pro-answers`; nothing was run. Facts are cited path:line; "INFERENCE" marks my
reading. Q = B·T = tokens per step unless stated. CAUTION: `backward_scale` and the pro-answer notes use "Q" for the number of vector
queries (uses per step x (steps+1), or B·T·K), a different count (§4, §8).

## 1. Axes

- `AXIS_SYMBOLS = {"width": "n", "depth": "L", "batch": "B", "tokens": "D"}` (`tensor_engine/exponents.py:25`).
- A `Mono` is a sorted tuple of `(axis, Fraction)` over any axis names (`exponents.py:317-327`), so `n^a B^b` is representable and
  printed (`:436-445`); piecewise max-of-min exponents are `Envelope` (`:494`). User axes are free except reserved prefixes
  (`graph.py:385-388`); `seq` is such an axis (`Graph(seq=Mono.of(seq=1))`, `graph.py:415-427`; `tests/test_conformance.py:106-107`).
- **Batch units are mixed.** Graph layout is `("batch", seq, *dims)` (`graph.py:484`): traced batch = sequences; a use's per-step count
  is `graph.batch + sequence_uses(op)` (`param_geometry.py:72-82`), `Graph.step_batch` = step batch / traced batch (`graph.py:430-434`).
  The SDE side defines B as tokens per step: claim `sde_steps` "K = D / B ... for a budget of D training tokens at B tokens per step
  (definition of the batch axis)" (`claims/schedules.py:21-35`); `PER_TOKEN_POSITIONS` says "tokens per step B"
  (`assumptions.py:1883-1887`); `sde_gradient_noise`: the minibatch gradient is the mean of n = B per-sample gradients with independent
  noise (`claims/schedules.py:37-48`). Release arm passes `scale_bases={"batch": batch_seqs, "tokens": tokens}`
  (`experiments/release/arms.py:446-447`). INFERENCE: with seq fixed only the B ratio matters, so sequences/tokens per step are
  interchangeable; within-sequence correlation enters only through the declared P_eff.
- **Sequence length / positions is not one of the four named axes** but a user axis: `Graph.seq` (key positions attention mixes over),
  `Graph.positions` (P_eff, "effective number of independent positions a weight gradient sums over per step", default fixed),
  `Graph.uses` ("hard per-step use count for rank caps") (`graph.py:415-427`). A positions axis named batch or tokens is refused
  (findings_log.md:6844-6846). `trace` doc: batch x positions of the example "are the training step's uses per step ... trace with the
  training step's shape"; a runtime-only `seq` has no traced count law (`frontend.py:1468-1475`).
- **`sde.py` model** (`tensor_engine/sde.py`): B = `Mono.of(batch=1)`, D = `Mono.of(tokens=1)` (`:32-33`); steps K = D/B (`:1125`).
  `ISO_HORIZON` (`:139-147`): force, noise covariance and second-moment forcing converge on visited states "on the family where A ...
  scales as the step's noise times (B/D)^1/2"; off it no lr keeps drift and diffusion Theta(1): refused (`NO_ISO_HORIZON_FAMILY`,
  `:133-138`). `TrainingScale` carries A (`mean_gradient`), per-use sigma (`token_noise`), Delta, `axis_ranges`, `mean_noise_ratio`,
  `regime_change` (`:410-427`); noise is sigma B^-1/2 (claim `sde_gradient_noise`; `:1126`).
- **Premise on Q in `moments`** (`sde.py:511-521`): "the step's noise sigma / sqrt(P_noise) is read as sigma B^-1/2, so P_noise / B is
  fixed along the scaled axes (not derived along width and depth). In run terms: B on one side of B_simple = Sigma / G^2 per entry
  (below it: noise dominant) on the base and the transferred run alike". So SDE rules are exponents in B, D at fixed n.
- **Regimes in batch: yes.** Noise vs mean dominance is checked at corners of `axis_ranges`; "cross inside the stated axis ranges" or a
  boundary meeting leaves it undetermined (`sde.py:471-493`). `TrainingScale.noise_dominated` asserts noise dominance (B < B_simple) at
  both ends with A/sigma = 1/2 and ranges of one point: "the transferred end's dominance is asserted, not checked" (`:429-437,508-509`);
  the release engine arm uses it with duration exponent -1/2 (`arms.py:451-458`). Also `SkewBatchRegime` above/at/below sqrt(duration)
  (`:384-387`), `regime_change` -> log D forgetting time (`:365-368`).
- Memory classes SLOW/HYBRID/FIXED (`calculus.py:355-359`); beta clocks `1 - beta ~ c B/D`, `GapOrder` (`calculus.py:362-369`;
  `SLOW_MEMORY_RESPONSE` `sde.py:273`, `HYBRID_LIMIT` `:309`); clocks may scale only with batch and tokens (`:1095-1099`).
- Exposure: per-parameter data fraction (constant + Mono); effective batch `B + exposure.scale`, tokens `D + exposure.scale`
  (`sde.py:35-72,1116-1118`).
- Guards: `IN_BATCH_SCORES` in `d.stated` makes batch/duration rules refused (`sde.py:100-103`; text `assumptions.py:2245-2249`: "reads the
  batch's examples as the positions of one sequence, at the traced batch size: width and depth rules hold at a fixed batch");
  `BATCH_COUPLED_STATISTICS` "batch and duration rules read the step as a mean of B per-example gradients, at leading order in B only"
  (`assumptions.py:2238-2243`; `sde.py:105,131`); `RUN_WITHIN_STEPS` "takes at most its declared D/B optimizer steps"
  (`assumptions.py:1377-1382`). `sparse_batch_law` refuses the entrywise batch law without full gradient support (`sde.py:532-545`).

## 2. Premises mentioning Q / queries / batch / tokens / positions (`tensor_engine/assumptions.py` unless noted)

- **PRODUCT_SCALE_COEFFICIENT** (`:712-725`): "Certified for a Gaussian source tall on the whole family (any g, any training), else read
  only through causal products with Q queries per orientation fixed along the axes the traced uses carry and d* >= 4Q - 2 at the base
  build, within `backward_scale.band`. In training that Q counts the stated run length (`Assumptions.steps`): the premise is that the
  run length is fixed, the certificate does not hold across a duration or batch transfer, which the engine does not check."
- **TRAINED_RANDOM_BACKWARD_INDEPENDENCE** (`:726-740`): "Past the query budget at fan_out / fan_in >= 1 it is refuted in general (P60c:
  constructed losses drive the gain to d^-2 or into W0^T's kernel); natural training kept it within [0.58, 3.6] (P60c 5d), unproved."
- **RANDOM_BACKWARD_INDEPENDENCE** (`:742-766`): Lean bound needs d_w >= 64(1+rho)(cap ln 9 + ...)/eps^2, "cap: W0's matrix-vector uses
  per direction, batch x seq at least ... unsatisfiable at realistic widths; reading the engine's pass as such a program is not
  formalised"; stated where `backward_scale` does not certify (Q = its per-step uses).
- **SUMMED_BACKWARD_NONCANCELLATION** (`:702-710`): sums over "batch, positions, ..." of backward vectors: Z-dot parts "neither cancelling
  the summed CLT parts nor adding coherently past a constant"; Lean `TRANSPOSE_EVENT_PROGRAM` "bounds each vector" only.
- **IN_BATCH_SCORES**, **BATCH_COUPLED_STATISTICS**, **RUN_WITHIN_STEPS**: §1.
- **UPDATE_INPUT_ALIGNMENT** (`:1482-1489`): ALIGNED update "acts on its tested input coherently ... like a law of large numbers (gain
  fan_in) ... It fails if the tested input is unrelated to the update's input side (then fan_in/2, CLT)".
- **TESTED_USE_NONCANCELLATION** (`:1491-1514`): sign action >= fixed fraction of rms(U) rms(x) sqrt(n + n^2/P_sign); "Pr(y^2 >= D/8) >=
  1 - delta holds in the coherent regime n/P_sign >= 4/delta".
- **declared P_eff** (`:638-652`): "A sign-like update reads P_eff ... effective positions in its weight gradient per step, as declared
  ... not from the data ... covariance count is Q S_ii/(S g)_i^2 ... Q = g^T S g the summed gradient's variance" (Q is a variance here);
  "partial independence (value_independence > 0 along seq) alone does not establish this".
- **CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE** (`:1458-1480`): coherence is mu = E[x sign G], P_sign = mu^-2; P_sign = (pi/2) P_eff only for
  conditionally Gaussian coordinates.
- **USE_SUM_NONCANCELLATION(_BEYOND_SAMPLE)** (`:1516-1533`): gradient averaged over uses, "a count that grows or is not known not to",
  keeps a fixed fraction of one use's coherent part; "the uses' sum grows as the count".
- **USE_EFFECTIVE_POSITIONS / COMMON_PART_POSITIONS / SPAN_RANK_POSITIONS / USE_POSITIONS** (`:1535-1563`): P_eff = `Graph.positions`
  capped by the count, "not derived, so its batch and duration coherence rests on it"; span-confined gradient has exactly r = rank U terms.
- **PER_TOKEN_POSITIONS** (`:1883-1887`): "positions ... is not grown with the tokens per step B: grown with B the lr counts B^1/2 twice
  ...; P_eff's own B-dependence need not be a power".
- **BALANCED_EXPOSURE / ROUTED_SIGN_COHERENCE** (`:1568-1580,1603-1609`): routed member sums 1 + Binomial(P-1, k/N) positions.
- **UNIFORM_IDS** (`:2276`): a lookup row "sums batch x uses / size terms"; mean-loss share max(1/size, 1/uses). **INDEPENDENT_TOKENS**
  (`:2300`): i.i.d. tokens, independent targets, "approximate for text". **WINDOW_IDS / SPREAD_IDS** (`:2285-2298`).
- **BLOCKS_FIT** (`:887`): "r <= T ... False once r outgrows T along a scaled axis". **POLAR_ROUTER_ROWS** (`:1706`): R positions per step
  "at most about min(fan_in, N)". **HEAD_AVERAGED_SCORES** (`:1844`): results "at fixed positions S, d and T". **FIRST_STEP_COHERENCE_RATIOS**
  (`:1859`): ratios of random quadratic forms as ratios of expectations, "not exact at a fixed number of uses".
- **READOUT_COHERENCE** (`:579-612`): coefficient (1/n) sum_j Z_W,j dx_j "stays bounded away from zero"; "For the first step on one sample
  at one position ... A batch, a reused matrix or later steps are not covered."
- **TRAINED_ALIGNMENT** (`tensor_engine/onset.py:62-72`): alignment "as built by the first update ... the step it is built by is not
  derived: it may grow with the width". **ACTIVATION_ALIGNMENT** (`:652`), **VALUE_CHANGE_COHERENCE** (`:660`): K aligned vs K/2 independent.
- **ONSET_EPS_SCHEDULE** (`:920-923`): eps at an onset takes the noise's batch factor; "the first gradients it sits at may be dominated by
  their mean, whose batch law differs: not derived". **EPS_BELOW_TRAINED_GRADIENT** (`:911`).
- Rank premises: `FULL_RANK_GRADIENT` (`calculus.py:1684`), `CAPPED_RANK_GRADIENT` (`:1690`), `RANK_READING` (`:1727-1739`), `LAG_LIFT`
  (`:1741-1747`), `INPUT_SET_DRIFT` (`:1749`), `FLAT_GRADIENT_SPECTRUM` (`:1671`). Unit gauge constants "computed at one sequence length
  ... and fixed there" (`UNIT_BASE_RATIOS`, `assumptions.py:1147-1153`). `backward_scale.py` has no premise object of its own.

## 3. Alignment / coherence: where the decision is made

- Enums: `Structure` of an update ALIGNED (rank one, built from past inputs: LLN) / FLAT (Muon) / SIGN ("a normalised sum over positions
  ...: diluted by them") / INDEPENDENT (CLT) (`assumptions.py:34-40`); `Coherence` of a K-term sum ALIGNED / INDEPENDENT / fraction beta
  (`:43-47`). `Transform.structure = ALIGNED` by default (`calculus.py:567`), SIGN for sign transforms (`:1342`), FLAT or ALIGNED by cap
  (`:2419,2676`), SIGN unless own-eigenbasis rank-one (`:2959-2963`); per-parameter override `Assumptions.structures` (`rules.py:454-458`).
- Defaults are the LLN reading: `update_alignment = ALIGNED`, `activation_alignment = ALIGNED`, `gradient_scale = TRAINING`
  (`assumptions.py:2521,2525,2528`; semantics `:2420-2432`).
- Sums: `rules.sum_gains` models every sum as a common direction of relative size K_eff^-1/2 plus independent fluctuation, max(K - K_eff/2,
  K/2) in exponents; K_eff = K x aligned/independent fraction (`rules.py:241-270`; claim `EQUICORRELATED_SUM`, `claims/sums.py:43`).
- `rules.update_gains` (`rules.py:352-412`): ALIGNED gain fan_in (claim `ALIGNED_UPDATE_ACTION`; no token count, premise
  `UPDATE_INPUT_ALIGNMENT`); INDEPENDENT fan_in/2; **SIGN** `SIGN_UPDATE_COHERENCE.exponent(fan_in, positions)` = max(fan_in - P_eff/2,
  fan_in/2) (`claims/updates.py:66-125`, terms/counts `:97-98`): E y^2 = n^2 mu^2 + n(1 - mu^2), mu^2 = (2/pi)/P_eff, meeting at
  h = pi P_eff/2 - 1 (`finite_width.py:1-12`); **FLAT** gain fi - r/2 with r = min(R, fan_in, fan_out), "R ... ~ the positions per step"
  (`rules.py:352-380`; `claims/updates.py:135`). P_eff = `Graph.positions`, capped by the count (`counts.positions_at`, `counts.py:253-277`).
- **Counts that can saturate at min(Q, n)** (yes, several):
  1. SIGN P_eff <= hard use count (batch x positions summed over uses, `param_geometry.py:72-82`); `Crossover` records where a dropped term
     whose count exceeds 1 outweighs the leading one; "the derived exponent holds above the crossover" (`crossover.py:1-5`).
  2. `read_rank`: r = min(R, b_in, b_out), R = "uses per step (batch x positions, summed over its uses)" (`calculus.py:1961-1983,2159-2166`),
     capped by distinct inputs (`:1996-2004`), an `ExactRank` Envelope over rays, "above" crossings (`:2184-2208`);
     `param_geometry.py:305-318`: "A sum of K outer products has rank at most K". `rank="full"` assumes R >= every fan, refused only when a
     distinct-input cap binds (`calculus.py:1684,2011-2050`).
  3. Lookups batch x uses/size (`UNIFORM_IDS`); 4. routed members 1 + Binomial(P-1, k/N); 5. use-sum count (`..._BEYOND_SAMPLE`);
     6. noise = sigma/sqrt(P_noise) read as B^-1/2 (`sde.py:515-517`); 7. flat-step rank-floor crossovers "below" a width where r grows
     (`solve.py:4514-4527`).
- Findings 2026-11-20 (`docs/findings_log.md:2100-2127`): "As n grows r saturates at the token count"; "where a trace has more tokens per step
  than its widths (the release models at 1024 or more), every rank-reading optimizer's hidden rows take the fixed-rank limit, the full-rank
  regime only below the reported crossover (about tokens / width). AdamW, Muon and Moonlight read no rank".

## 4. backward_scale.py, P60b, P60c

- Code (`tensor_engine/backward_scale.py`): `width_threshold(Q) = 4Q - 2` (`:23-26`); `band(p, aspect)` sharp ends of ||W0^T g||^2 /CLT
  (P60c Y (8)) (`:29-45`). **Tall shortcut**: fan_out/fan_in < 1 with fan-in growing and ratio not: certified for every g, any training, no
  count (`_tall` `:96-107`; `_budget` `:129-131`). **Q counted** by `_queries` (`:130-145`): `base_uses * snapshots` with `snapshots = steps + 1`
  in training, 1 at init (`budgets` `:171-176`); refused if uses grow along an axis ("query budget exceeded: its queries grow along"),
  base uses unknown, no `Assumptions.steps`, depth-tied or detached use (`:121-128`). `_budget` (`:148-169`): d* = min(member fan, fan_in);
  certified iff d* >= 4Q - 2, message "Q = {uses} uses per step x {snapshots} snapshot(s) = {Q}"; also refuses growing aspect, shrinking fan,
  d* growing along no axis (`:157-160`); `weight_read` fails it for constraints and trust ratios (`:55-62`).
- **When exceeded** (`:166-167`): `Budget(False, "query budget exceeded ... d* < 4Q - 2")`; the use keeps (`TRAINED_)RANDOM_BACKWARD_INDEPENDENCE`
  stated instead of `PRODUCT_SCALE_COEFFICIENT` (`reading` `:210-215`; `decided` `:218-231`, outcome FAILED with reasons). The CLT
  coefficient-1 reading stays as an unproved premise; no derivation is refused.
- **P60b** (`results/pro_answers/verify/p60b.md:1-30`): under causal products W_t = W + Delta_t, every g in the transpose-input span has
  c_Q s^2(k/d)||g||^2 <= ||W^T g||^2 <= K*^2 ...; "needs Q = P(T+1) and d_* >= 4Q - 2"; c_Q = 4^-Q K*^-2(Q-1) is 1e-53 at Q = 24; "The
  theorem therefore certifies the **width exponent** at fixed (P, S, T) and nothing more" (`:26-29`); "d_* >= 4Q - 2 ... in a sequence model
  ... batch x positions x (T+1), which exceeds the width in any realistic run"; "Not a practical certificate" (`:265-266`). Measured T = 40,
  Q = 164 > d/4 at n = 256, 512: ratios 0.79-1.10, three optimizers (`:187-190`).
- **P60c** (`results/pro_answers/verify/p60c.md:1-31,160-245`): proves (1) for rho = k/d >= 1 no dimension-free lower bound once the transcript
  can recover W0: s_min(A)^2 = O(d^-2) at k = d (autograd exact to 1e-12), exact kernel vector (~1e-30) at k = 2d, plain GD on a quadratic
  gives ~1/t at rho = 1, exponential at rho > 1; (2) at fixed Q, width limit, sharp interval s_min^2(I_Q + sqrt(rho) S_Q) <= R <= 1 + rho +
  2 sqrt(rho) cos(pi/(Q+1)); (3) the per-use test depends on the realised transcript and collapses to a point mass once the forward span is
  full rank, "in real training ... at the first step or two": an a-posteriori check, not graph-derivable. Trivial unconditional case is
  rho <= rho_bar < 1, band [(1 - sqrt rho)^2, (1 + sqrt rho)^2] (`:34-42`). Finite-width versions informative "only for Q <= 2..4 at widths
  10^3-10^4" (`:25-26`). **Measured** (`:176-213`): pre-LN residual MLP L = 4, online Gaussian inputs, teacher CE labels, B = 128, T = 2000,
  Q ~ 2.6e5 >> d, widths 128/256/512, SGD+momentum / Adam / AdamW, 2 seeds, loss 2.30 -> ~0.5: per-example gain **in [0.58, 3.6]** (medians
  0.92-2.6; rho = 4 up-projection moves g out of ker W0^T, 0.75 -> 0.45-0.72); "Coefficient, not exponent"; no trend across n = 128-512; four
  unstable n = 512 SGD runs excluded. Unproved: "Natural training probably keeps R bounded below; that is unproved and stays stated"
  (`:244-245`). Its derivation premise: span ranks q, r "stay bounded as width grows (fixed batch x positions x horizon; counts bound ranks)"
  (`:219-222`). Findings entry: `docs/findings_log.md:2196-2208` (2026-11-19).

## 5. tensor_engine/tp/ (Tensor Programs limit calculator)

- Scope line: "width -> infinity at fixed batch, positions, depth and number of steps (TP's limit)" (`tp/program.py:20`).
- Simulated shape: `BATCH, POSITIONS = 2, 4  # the limit's fixed batch: its updates' rank is at most steps * BATCH * POSITIONS`
  (`tp/reference.py:28`); data drawn at it (`:120-126`): 8 tokens per step.
- Updates assume finite rank: "With a fixed batch (B x positions = M examples per step) the gradient of a weight is an outer product, G =
  sum_m g_m x_m^T: a finite-rank matrix" (`tp/updates.py:3-5`); Muon acts through Gram matrices of the factors (`:11-14`); Adam integrates a
  fixed coordinate sample (`:16-19`, `program.py:33`).
- `rank_regime_mismatches` flags FLAT updates whose counted rank grows with width: "the limit's fixed batch keeps R <= t B P"
  (`tp/compare.py:240-251`); `derive_in_limit_regime` re-derives at BATCH, POSITIONS (`reference.py:105-110`).
- Q << n is the assumption: nothing in `tp/` runs Q >= n. (Gaussian bases saturate when they span all of a side's particles, `program.py:84-98`.)

## 6. Evidence at Q > n

- **Conformance shapes.** `validate.BATCH, SEQ = 4, 16` (Q = 64), `DEFAULT_RATIOS = (1, 2, 4)` (`validate.py:611,617-618`). Transformer width:
  d_model 32 (`tests/test_conformance.py:58`), ratios (1,2,4,8), batch 1, seq 4 (Q = 4), first step, `gradient_scale="init"` (`:879-881`);
  depth batch 2 seq 8 (`:933`). Final-gain test: d_model 32-256, batch 4 and 16 x seq 16 (Q = 64, 256) (`:917-922`): the one point I found with
  Q >= n. Muon rank "auto" at batch 64 / 256 / 16 vs hidden fan 32 / 64: rows past the rank crossover are reported undetermined, not compared
  (`:365-422`). Known misses: `_TIED_CAUSE` "the sign-like step of a gradient summed over T ~ n positions aligned with each position's input
  like T^-1/2 down to an input-dim floor, a crossover the engine does not model" (`tests/known_misses.py:52-54`); `_ROUTER_RANK` "<= 32
  positions per step = d_model, at the edge of the flat-spectrum assumption" (`:44-46`); router misses (`:237-243`).
- **Findings** (`docs/findings_log.md`, header dates):
  - 2026-11-19 (`:2196-2208`): "Past it, rho >= 1, refuted in general (constructed losses); natural training stayed in [0.58, 3.6] (B = 128,
    T = 2000, Q ~ 2.6e5 >> d), so stated as 'query budget exceeded' at realistic scale."
  - 2026-11-20 (`:2102-2127`): Shampoo/SOAP first-step trace/rank slope, widths 128-2048, 12 seeds: T = 64 past the crossover: Shampoo -0.002
    +- 0.007 (derived 0 / full-rank -1), SOAP +0.089 +- 0.004; T = 512 at 1-4x below the 16x crossover: Shampoo -0.97, SOAP -0.51. "Open: at
    n / T <= 8 the flat-spectrum premise is not met ... SOAP's +0.089 ... about 22 standard errors off: unexplained, not counted as agreement."
  - 2026-11-03 (`:5706-5714`): gate 1a.1, Llama widths 128-1024, Adam, 10 steps: logits-change slope "-0.02 / -0.06 / -0.16 / -0.24 / -0.26 at
    T = 16 / 64 / 256 / 1024 / 8192 tokens per step (P_eff saturates below T for random tokens)"; A^2 = 0.049 + 0.149(128/n), crossover ~390.
    This is a width exponent at several Q on one setup (one-step).
  - 2026-10-29 (`:6844-6846`): Adam lr vs B with positions grown with tokens: "-1.4 to -1.6 bits vs -2 at T 16 vs 256".
  - 2026-11-06 (`:5032-5040`, open): sequence tied to width, one Adam step: 0.36-0.47 below the engine at seq ~ n, 0.21-0.27 at seq ~ n^1/2, not
    Adam's eps; gated as stated deviations.
  - 2026-09-30 (`:12390-12400`): `experiments/sign_update_theory.py` measured vs predicted sign action within ~3% for n = 64..4096, P = 16..16384
    (both n > P and n < P); "muP's 1/n is the n >> P_eff limit; n << P_eff gives n^-1/2"; HDiT P_eff 6-44 (n >> P_eff), "My earlier 'width <
    positions' hypothesis was wrong".
- Two-Q measurement: I found none that sweeps width at two batch sizes with trained multi-step runs. The nearest are the one-step entries above
  at several T (2026-11-03, 2026-11-20). INFERENCE: no evidence covers trained width exponents at release Q ~ 2.6e5 vs n <= 2048. The demos are
  "before any run" (`experiments/demos/PROTOCOL.md:295-301`).

## 7. Demos / release protocol

- Run shape: "Every run trains 2^27 tokens at batch 256 x 1024 (512 steps), at every width" (`experiments/demos/PROTOCOL.md:46`): Q = 262,144 per
  step, **batch held fixed across widths**; widths 256-2048 (`experiments/release/sweep.py:62`). Release stages: W and L at B = 256 seqs, P and D
  at 128, T at the variant's target batch 256/512; seq 1024, vocab 50304 (`sweep.py:383-424`, `:34-59`). Trace widths 256, 512 and
  `TRACE_BATCH = 8` sequences (Q = 8192 per trace step) (`arms.py:328`, `sweep.py:429-433`). Adam betas (0.9, 0.95), eps 1e-8 (`sweep.py:416-419`).
- Engine arm: `derive_for(traced.graph, ADAM)`, `parameterize(..., training=TrainingScale.noise_dominated(..., duration_exponent=-1/2))`
  (`arms.py:451-458`), base constants tuned at the proxy and transferred in batch and duration (`sweep.py:397-404`).
- **"Finite-width sign crossover" / `predictions.plateau`** (`PROTOCOL.md:200-213`; `experiments/demos/predictions.py:81-109`): for each stepped
  sign read whose fan-in grows along the axis, compare its base fan-in to the slope onset (`SignAction.onsets` at tau = 1/12 octaves,
  `finite_width.py:160-163`) of the crossover at P_eff = T = its uses per step at the run's shape (`predictions.py:106-108`). Reported:
  h = (pi/2)T - 1 ~ 412,000 at T = 256 x 1024, slope onset ~2.06e6 "against fans 256-704" (`PROTOCOL.md:207-209`); "dense, width: 29 of 29
  stepped sign reads off their plateau" (`:232`). I.e. n << Q: the CLT term dominates the sign action, the derived exponent is not within
  tolerance of its asymptote. Stated as a necessary condition only; "T is a threshold, not a bound on every input law: correlated uses can exceed
  it" (`:209-210`); step-one meeting fans measured on dense's Engine arm at this shape are 61-122 (`:211-213`). Policy: no width drift is derived
  for any arm stepping a sign read; Engine and muP cells "undetermined, not tested", no slope interval, no verdict (`:203-207,225-227`); a toy on
  its plateau still drifted -0.27 / -0.17 octaves per doubling (`:202-203`), so P_eff and the meeting fan "do not determine the width drift of
  the loss-optimal lr" (`finite_width.py:36-39`). "Slope onsets" = fan-in beyond which the local slope is within tolerance of the derived one
  (`Onsets`, `finite_width.py:50-57`).

## 8. The motivating research results (origin/pro-answers)

1. `results/research/trained_clt_release/RESULT.md`: §2 "Non-asymptotic regime" (`:86-88`): "Fixed-eps~ asymptotics need n >> n_c = (rms g/eps)^2.
   Every theorem has a fixed number Q of retained queries; the release has Q >= 8192 against n <= 2048. **n >> Q is a premise** (cf.
   `PRODUCT_SCALE_COEFFICIENT`'s d* >= 4Q - 2)." Headline (`:22-24`): "fixed K and B with n >> Q, and n >> n_c." §8.8 (`:341-343`): "**Q -> infinity.**
   All results hold at fixed Q = B·T·K with n >> Q, while the release has Q > n. P60c shows that Q >~ n can break the gain. This is the largest
   gap between this theory and the release runs."
2. `results/audits/trained_clt_release_referee.md` §6 "Q >> n" (`:119-131`): "One trace step has Q = 8 x 1024 = 8192 > n; a training step at batch 512
   has ~5·10^5 tokens, for thousands of steps. Theorem RE: by (iii), xi is not finite-dimensional there (readout revealed after n tokens, G_n
   singular)." "**Exponents:** moderate; conformance measures at Q >= 8192 > n, the empirical evidence at the steps it reads; nothing covers long
   horizons." "Already stated ... no over-claim in master." Route (ii): "in the engine, Q as an axis next to `sde`'s batch / duration axes, deriving
   coherence exponents jointly in (n, Q) as P60c does for W0^T g. 'n >> Q' must stay a premise on every theorem cited for the release, not a
   footnote." Verdict row (`:17`): "**GAP**, serious for CLT-scale reads and for Theorem RE, moderate for exponents."
3. `results/specs/p450_followups_v3.md` §C first bullet (`:296-301`): "**Q >> n (top).** Every theorem behind D0, Theorem RE and the trained CLT holds
   at fixed Q = B·T·K with n >> Q; the release reads >= 8192 tokens per step against n <= 2048 (~5·10^5 per training step at batch 512): Lemma E1's
   readout is revealed after n queries and P60c breaks the backward gain. Already stated (`PRODUCT_SCALE_COEFFICIENT`,
   `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`); the router eps sized at its init CLT gradient is the most exposed. Routes: proportional asymptotics
   (Q ~ n; shallow models only so far), or Q as an engine axis beside `sde`'s batch and duration ..." Note: their Q = B·T·K (tokens x steps) is
   the `backward_scale` query count.

---

## Where Q could change an exponent (12)

1. `rules.update_gains` SIGN, `claims/updates.py:66-125`: n^2/P_eff + n, P_eff <= use count Q; at Q >> n the action is the sqrt(n) term, derived
   exponent holds only for n >> P_eff. Already surfaced as off-plateau (`predictions.py:81-109`) with width drift left undetermined.
2. `Graph.positions` default fixed / declared (`graph.py:415-427`, `counts.py:253`; `PER_TOKEN_POSITIONS` `assumptions.py:1883`): if true P_eff ~ min(Q,
   f(n)) the sign exponent depends on Q; findings 2026-11-03 saw P_eff saturate below T.
3. `calculus.read_rank` r = min(R, fan_in, fan_out), R = batch x positions (`calculus.py:1961-1983,2159`): FLAT/Shampoo/SOAP flip between full-rank
   and fixed-rank at n ~ Q; `rank="full"` assumes the full-rank side (`:1684,2011-2050`).
4. `LAG_LIFT` (`calculus.py:1741`): past step one R x L, L from momentum clocks that scale with B/D; premise "lags bring fresh directions".
5. `backward_scale` Q = uses x (steps+1) vs d* >= 4Q - 2 (`backward_scale.py:148-169`): exceeded at every release shape, so non-tall W0^T g stays an
   unproved CLT premise (`assumptions.py:726-740`); P60c: adversarial exponents d^-2 / kernel, natural training [0.58, 3.6].
6. `SUMMED_BACKWARD_NONCANCELLATION`, `USE_SUM_NONCANCELLATION_BEYOND_SAMPLE` (`assumptions.py:702,1516`): sums over Q terms read as non-cancelling at the
   count; with Q >= n the sum can span all directions (P60c: transcript recovers W0 after ~n queries).
7. `UPDATE_INPUT_ALIGNMENT` and ALIGNED defaults (`assumptions.py:1482,2521-2528`): fan_in gain assumes a Q-term gradient is aligned with a fresh input;
   `READOUT_COHERENCE` "A batch ... not covered" (`:579-612`).
8. `sde.TrainingScale.moments` (`sde.py:511-521,429-437`): P_noise/B fixed along scaled axes and noise dominance asserted at both ends; B_simple =
   Sigma/G^2 may depend on n, so Q vs B_simple(n) could move B and D exponents with width (unchecked in the release).
9. `PER_TOKEN_POSITIONS` double count (`assumptions.py:1883`; findings_log.md:6844): Adam lr in B between B^1/2 and B depends on whether P_eff grows
   with Q; measured -1.4..-1.6 vs -2.
10. `UNIFORM_IDS` lookups (`assumptions.py:2276`): rows sum batch x uses/size terms (Q/vocab = 262144/50304 ~ 5 at release); share max(1/size, 1/uses).
11. Routed members (`BALANCED_EXPOSURE` `:1568`, `POLAR_ROUTER_ROWS` `:1706`): positions 1 + Binomial(P-1, k/N), "at most about min(fan_in, N)"; router
    misses `tests/known_misses.py:237-243`.
12. `TRAINED_ALIGNMENT` (`onset.py:62-72`) and `known_misses.py:52-54` `_TIED_CAUSE`: alignment step "may grow with the width"; an unmodelled T ~ n
    crossover where a sign step of a gradient summed over T ~ n positions aligns like T^-1/2 (findings_log.md:5032-5040, open).
