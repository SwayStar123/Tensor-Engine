# Tensor Programs limit calculator: open work (todo P0.5)

The calculator is `tensor_engine/tp/` (with `provenance.py`); the done parts are in `docs/done.md`. Statements worth
proving in Lean are in `docs/formalization.md` "Tensor Programs limit calculator (wave 2, T12)".

## The limit as the reference (task 81)
`tp.reference.limit_reference` compares a derivation with the limit per row (kinds: real, open = nondegeneracy / bound /
crossover, onset, noise, unresolved, convention) and lists what is out of reach; `experiments/tp_reference.py` sweeps
the zoo, the corpus and the fuzz graphs (`results/tp_reference/REPORT.md`). Open:
- step-1 transients: onset over-predicts a key-query product's step-1 change in layer 0 only (F8 / fuzz V4); transient
  orders need step-k copy deviations and propagation shares (F11, gate / router step-1 `delta` rows);
- steady scan / depth-read value sums (REPORT pass 2): fuzz 25's delta-rule and fuzz 34's depth-read rows sit at
  onset's fixed point on the training-scale alignment, which onset reads as built by step 1's update; now stated
  (`onset.TRAINED_ALIGNMENT`, "attainment step undetermined", cited on those rows; they stay real). The statement is
  every order whose fixed point the training-scale reading sets, so it also covers attention W_q / W_k and q/k-norm
  gains, which the limit shows attained at step 2: the engine cannot tell slow from fast alignment. Reproducer
  `experiments/onset_attainment.py`: the limit stays r^-1/2 below the engine at steps 2-6; finite width (Adam,
  eps 1e-4, r 4-64, 3 seeds) is near the engine's slopes for fuzz 25's changes from step 2 and moves from the limit's
  order (step 2) toward the engine's (steps 5, 20) for fuzz 34's read gradient: which side is right is open. fuzz 34's
  one-source read `read3` has an exactly zero query gradient (a softmax over one entry) that the engine reads r^0
  (onset misses this zero);
- nondegeneracy rows (F3, q/k-norm gains): the stated training-built means are not certified (a joint law through
  softmax, norm and sigmoid; no low-dimensional quadrature); a row is open only where the limit told no entry of the
  mean's sum from zero at the engine's order (`Resolution.told`), so a fault at the mean-zero order stays real where
  the mean is resolved;
- Gemma's init `logits` (engine r^0, TP and finite width r^-1/2; the engine flags it, `_own_component_issues`): the LP
  reads `LINEAR_INIT_COHERENT`'s own row at the head input's full scale, but the final norm leaves an own fraction
  n^-1/2 beside Θ(1) blocks. Root fix: the own fraction as an LP term (non-convex, a case split; σ n^-1 → n^-3/4);
- open at onset's fixed point, neither shown attained nor stated (REPORT pass 2, 54 rows): parallel_block / qwen3-MoE
  rows reading earlier steps' deficit through the eps-damped copy chain (finite width trends toward the engine by step
  5), fuzz 28's Sinkhorn mixer and its init gradient (F11);
- the limit's eps regime is `program.symmetry`'s rtol, not `REACH`; unheld below-crossovers (l2 norms, normalised
  residual, depth_read, rank readings) stay "crossover", with no derived prediction past them;
- out of reach: buffer RoPE (no module at virtual size), `score_bias`, feature `concat`, `unfold`, inputs with a growing
  dim, rank "auto" on traced graphs (no base uses: every corpus graph under Muon), dead branches (refused, not pruned);
- regroups map the dims of the keys each tensor carries (`Layout.regrouped`), sliced reshapes none; compare-internal
  ValueErrors are triaged as limit refusals; SIGALRM cannot stop native ops (two sweep workers hung past the cap);
- engine follow-ups the sweep exposed: a feature reduction's coherence per summed dim (one flag reads a copied centred
  sum LLN over all dims: an upper bound); constant output at extent 1 for softmax / norms (generalising the route's
  untrained-ray refusal); rules that read an absent zero-init parameter as nothing (an untrained one keeps a stand-in
  update variable); audit the remaining `param.trainable` reads meaning "takes a step" (primitives, provenance,
  roles, torch_model) for untrained parameters; slice-level cancellation (a fused parameter's cancelled slice, e.g. the
  key slice of `b_qkv`, is never stated, so Adam turns its residue into a full step).

## Rank regime
Every `rank="auto"` reads r = min(R_base, b_in, b_out) at the base counts (`calculus.read_rank`, task 64, `done.md`
"One `rank="auto"` rule"); defaults are "full". Parts (c), (d) and the TP check against `Structure.FLAT` are done
(`done.md` "PR #40 review rounds"; FLAT fails wherever the counted rank grows at the tests' fixed B P, findings
2026-10-29). Open:
- a TP test where B P grows with width, so FLAT can hold with a growing counted rank;
- the per-direction polar premise fails in the TP limit (findings 2026-10-25: grouped blocks from step 1, every graph
  from step 2): derive whether a sub-a^-K tier can change an exponent (in the limit it carries a constant share of the
  update);
- `Orthogonal(branch="linear")` (crossover r ~ a^(2K) ≈ 2.4e5, absolute) is validated on the executed map only: no
  dense run reaches it; at fixed K the polar default is a finite-range premise (exact only with
  K >~ log r / (2 log a)); `UnitRMS(by="shape")` over it derives under `NOMINAL_SHAPE_RMS` but does not execute
  (executed polar below a^(2K)); no executed-optimizer check that its lr gives a Theta(1) output change on an
  injected sub-a^-K spectrum; a spectral `Dual` meets the same crossover but has no linear branch (it states the
  polar premise);
- (e) leftovers of the shared reading:
  - the lag lift (`calculus.LAG_LIFT`, `lag_count`) is derived for Muon (and Dual's spectral step, UnitRMS by shape)
    and matched to execution; Shampoo's needs the group's base betas, unknown at derivation (formula only in its test
    oracle); SOAP has no per-lag response (its v stays in pre-refresh coordinates: carry v across refreshes?);
    Balanced / Sign-Muon / other wrappers and grafts mix or rescale lags (L undetermined);
  - lifted rank crossings bracket L(R)·R on a 2^(1/8) ratio grid up to R = 2^40, then take L settled at L(2^40) and
    add any later meeting in closed form; two meetings within one grid step are missed: an exact root count needs a
    bound on dL/dR; the lift interval [min(1, inf L_t), sup L_t] is proved for R ≥ 5.9e4 and computed on the grid
    below it;
  - an undetermined lift (Shampoo, SOAP, NorMuon, Sign(M), grafts) or a drifting input-set cap (`INPUT_SET_DRIFT`)
    gives unknown crossovers past step one, so those optimizers' later-step rows are undetermined, not compared:
    deriving their lifts would recover them;
  - L's horizon exponent in `sde.schedule` (0 for Shampoo under joint slow clocks, ~1 for polar Muon below a^(2K)):
    until then a counted rank under non-fixed memory is refused in `parameter_schedules`;
  - blocked transforms refuse "auto" (blocks have no base size); BatchNorm's running-stat tables are uncounted;
  - conformance primitive cases `depth_read`, `grouped`, recurrence heads (measured past their crossover) and routed
    `W_gate` ("auto" refused: its k/N share shrinks along experts) still run Muon at "full";
  - `step_constants`' gradient law has a flat backward spectrum (no readout spike: Muon's step above R reads 10-30%
    low) and ignores the input-set cap (findings 2026-11-04);
  - the release gate reads rows resting on a rank "above" crossing undetermined (not identity), even measured wholly
    above an exact crossing;
  - Muon with R below the fans: the step-one regime holds nowhere past step one (lift ≈ 140 moves the crossing to the
    base): derive a later-step regime (the lifted rank L·R, capped by the fans) and ship it for steps ≥ 2;
  - the measured crossover location resolves only 4x for Muon / Dual: their lines meet at 55–57 because the
    quintic's share of a readout-spiked spectrum is not derived (findings 2026-11-04); deriving that share (or
    `step_constants` with the readout spike) would make 2x resolvable;
  - Lean checks the exact-rank gain (`updateGains_flat_exact_sound`, a witness) but not that `read_rank`'s r is the
    executed update's rank (the upper bound needs no rank fact); that rests on the differential and the measured
    tests.

## r^-1/2 fluctuation corrections
Proved by task 55 (`done.md` "Task 55 ..." entries): joint first-layer iid-row statistics, fixed-depth single-input MLP
hidden statistics for finite pseudo-Lipschitz test families, and fresh fixed-dimensional `GenX` readouts (including
hidden transposes/reuse), with explicit covariance and a Lipschitz readout rate; multi-input Gram fluctuations of
layered programs jointly with the next statistics, singular kernels for C² maps and tests, history statistics of
used-once NETSOR programs (`netsor_clt`); the joint energy/next-statistic CLT at every depth. The hidden-statistic
covariance includes propagated kernel variance (nonhomogeneous shifted-tanh/cosine has a nonzero propagated
contribution beyond layer 1).
`LimitModel(fluctuations=True)` samples a conditionally Gaussian fresh readout with empirical Gram; its Monte Carlo
error vanishes with particle count (linear witness excess kurtosis `6/V`). Runtime unchanged. The independence
assumption in `moment_fluctuation`'s RMS for deeper-layer, growing-output zero-limit moments has neither a proof nor a
counterexample.

Open (theory):
- singular kernels with non-smooth maps or tests (the finite-width Gram stays in the face ker K ⊆ ker Q_n, so the
  missing pieces are that invariant and the gradient along the face, ½ Cov(ψ, (K⁺X)_a (K⁺X)_b));
- `netsor_clt` at zero limit variances; multi-input history programs (k vectors per instruction);
- one SGD step (`sgd_fluctuation_expansion`, shared-weight update/readout terms);
- centered transpose statistics (`resampling_fluctuation_expansion`, projection/Ż fluctuations);
- Berry–Esseen (`conditional_be_step`, conditional third moments and smoothing);
- growing-output moments (the engine keeps their CLT term since findings 2026-10-25; unproved), and a nonzero LLN
  moment's own relative r^-1/2 correction (dropped).

Engine-side open:
- a sum reading a derived source with its base (sum_i Y_i^2 through S x S@i), or a map renaming a derived source's
  axes, raises: the correlation is not carried;
- base sources are matched to axes by dim name: after growing-heads `merge` every d_model source reads as varying
  along the merged coordinates (upstream d_model-only sources could give a wrong zero) and its VJP drops them along
  heads; raising breaks every growing-heads transformer; fix: per-node renaming of sources;
- backward and update CLT terms drop all parity (`{}`); zero means parity cannot see are read as the LLN;
- unequal growing sides: W^T's Z-dot (2 skew) is not checked at finite width (its Gaussian part and the forward
  Z-dot are);
- attention with heads and head_dim both growing raises in its backward (dq = ds_h k_hd reads W_q and W_q@heads);
- copy_sum with a growing slot matches finite width at step 1 only under the limit's relu mask
  (`test_growing_slot_step_one_relu_mask_is_pre_asymptotic`: no Taylor correction for a nonsmooth map).

## Damped first steps
`damping`, findings 2026-10-12 (reporting the generic first-order assumption and structural unknowns is done;
`done.md` "Damped first steps, partial"). Open:
- wire the opt-in observer (`experiments/damping_observation.py`, `done.md` "P0.5 damping observation and
  preregistration") into both preregistered runners, then execute and report the committed damping-history protocol;
  no result is claimed;
- the INIT reading (`broadcast_parameter_means`, `training_only`) drops the per-copy Stein term that a normaliser with
  a coherent radial cotangent (output read by an init-coherent contraction, e.g. a tied head) adds to a broadcast
  gain's init gradient (findings 2026-10-25; derived; measured Theta(1) relative in width, ~L^-2 in the coherent /
  incoherent ratio over depth, not derived). Derive the exponent in the general rule; then
  `test_tied_qk_norm_damping_pins_the_init_reading_defect` changes (and the onset assertion in
  `test_tied_head_logits_are_order_one_at_init`);
- TP tests run at virtual 64 for cost; a per-copy mean of ~0.1 sd sits near that null-test floor and is detected by
  chance (findings 2026-10-25). Other virtual-64 verdicts are not audited for such weak means;
- explain PR #5's damped mHC recovery; the Sinkhorn gate's structurally vanishing first derivative leaves its built
  term undetermined;
- a statistic that isolates the built term once the retained one moves (g_k - g_1 does not).

## Depth checks and `unit_scores`
- longer-horizon depth checks in the limit, at a small `Trace.fill` (the four-step slopes are explained, findings
  2026-10-13);
- `unit_scores`: derive damping applicability for retained lower-order gradients (structural onset covers exact zeros
  only); shared TP damping defaults and exact changed-row regressions are done (`done.md`, 2026-10-10).

## Cloud wave 2 leftovers (T11, T12)
Done (`done.md` "Cloud wave 2, theory and formalization results"): every primitive has a limit, the Monte Carlo
residue is removed at its source and the null threshold derived, the four frontier replicas show no TP-larger row, the
limit's per-step cost is constant. Open:
- **Zero means the limit still resolves statistically.** Exact now (findings 2026-10-14 "A normaliser's radial
  identity makes weighted reads of its input exact"): a weighted sum's (mix, gain) weights against a normaliser of its
  output, with every radial-VJP combination retained in `WINDOW` for fixed-output norms. Epsilon radial terms are
  retained exactly at their exponent order, with per-slice leading-monomial crossovers reported only as diagnostics.
  Open: growing L2's width-dependent true-sum epsilon; graph-input and Stein zeros need a symbolic dependency DAG (and
  Gaussian integration by parts for Stein); deviation and broadcast moments need copy covariance; Sinkhorn projection
  cancellation needs symbolic projected cotangents; scalable exact multi-input smooth-map VJPs beyond degree 12 remain
  open (the exact path costs exponentially many evaluations in the degree);
- **Value symmetry of copies, remaining class A:** the executed positive-epsilon row residual still needs a
  growing-axis scale; optimizer state beyond the first sign / Adam step is undetermined (P0.9, copy onset);
- **Certified null test** remains open: tape conditioning can couple particle rows and the carried global parity
  proves neither row independence nor conditional sign symmetry, while a first-order Edgeworth bound is invalid at
  V = 8;
- **Particle-noise verdict** (`nulltest.particle_dominated`, findings 2026-11-04) tests only rows larger than the
  engine's order: power 56/60 on the dropout residue, level 6/120 at nominal 0.05 on a boundary row, both at a
  one-row family. Open: agreements are untested (a residue at the engine's order over a smaller true term); the level
  at a multi-row family's per-row quantile ALPHA / m; a distribution-free bound (Student's law is assumed); re-run the
  tied transformers' `unembed` step-2 rows (`STALE_NOISE`, 48 replicas of 7-minute runs);
- **Frontier replicas:** run at P >= 64, V >= 8 and two or more training steps after deriving a fill-to-error bound;
  re-measure the DeepSeek replicas;
- **SGD tail.** SGD sized by the largest gradient of the run is done (`ParamResult.grad_peak`, stated `SGD_PEAK`);
  open: the *tail* (a normalised scalar-times-vector read at the first position has E[1 / |o|^2] = infinity; the delta
  rule's output gradient is heavy-tailed, max / median 40-2500 over (position, head) vectors, largest at the first
  position, and its RMS over n heads grows like n^1/2) is not an engine quantity; it matters for RMS-based comparisons
  and ε, not for the projections' step (also P0.9, delta rule);
- **A limit computation that reaches hundreds of steps** (parked 2026-10-22): the particles must resolve every
  Gaussian direction the run creates (`Trace.fill`, reported, not corrected: at fill 0.75 four Adam steps doubled
  per-step changes, findings 2026-10-13 'Four-step TP depth slopes were a particle artifact and a layer-average
  transient'; hundreds of steps need n ~ 10^4-10^5 for an MLP, far more for a GPT), so a DMFT-type kernel recursion
  with exact response functions, or truncation with a proved bound on the dropped energy. The missing piece is the
  self-consistent single-site sampling of the two-time covariances and responses over the engine graph.
