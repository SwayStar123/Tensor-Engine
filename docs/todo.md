# Todo

Open work only, prioritised; one line of "why" per item, detail where the arrow points (done work: `docs/done.md`;
beliefs: `docs/findings.md`). The generality rule is CLAUDE.md "Design principles": items replace special cases,
never add them. Item numbers are stable because code and docs cite them: cite as P0.7, P1.7, P2.12, "todo 27"
(numbers 7 and 8 occur in P0 and P1). An item that changes predictions lands with tests and a findings entry.

## Now: the library path and the release

- **27 Release gate 1a.1.** Both release models must pass on their merits before JUPITER. → `research/release_gate.md`
  - Llama's seed count pending the user's choice (95 % bound / plug-in): 128–2048 no bound at the 6-seed pilot
    (plug-in 461028), (a) 4096 as a sixth width 274 / 28, (a)+(b) 206 / 21 and 221 / 23, (a)+(c) 45 / 13 and
    100 / 18. → PROTOCOL change log 2026-11-07 (seed-count options, count bound)
  - DeepSeek is not release-ready: 273 conformance clusters (task 38, P0.10.2); its coord run stops at SP
    (`solve.Unsettled`, task 102); its decoder stream cannot be shown free of a slow decay; its straddling decay rows
    get a registered 2800-seed pilot (expected count 17419, ≈ 0.7 GPU-h with the gate; PROTOCOL change log 2026-11-09,
    DeepSeek's pilot); its conformance count needs a pilot in more than 15 GB.
  - Gate 2.1 (task 96, PROTOCOL "Gate 2.1, size and power"): 16 compared seeds registered (user, 2026-11-09; drift-0
    power 1.00 on the toy, 0.14–0.39 on the synthetic laws); the divergence fail rule is interim pending P38's
    divergence-valid exact test. A test using the widths' joint law instead of Bonferroni
    would need fewer seeds. It tests the spline argmin's drift, the true argmin's only up to unbounded interpolation errors;
    the toy optimum drift's open items (findings 2026-11-07).
    `hf_transfer` / `hdit_transfer` / HDiT JUPITER: no drift decision (never PASS; fail only when undetermined) until a
    registered design runs compared seeds on seed 1's whole window at a count with power (their change logs
    2026-11-08). Gate 1a.1: PATH_MIX's path count N would shrink K by 1 − 1/N if stated
    for multi-claim rows.
  - Seed-noise cut (task 94, findings 2026-11-07): P28 Thm 21's ratio-free test needs verified evaluation of its pencil
    (no certified decision
    in floating point, not in the code); P28's optimal couplings (Thms 7–8), Stein controls (Thm 25) and multilevel
    estimation (Thm 26) not measured. → `research/release_gate.md`
  - Also open: pilot power (per test, not joint), probe cost, omitted cross terms. The count is a 95 % upper
    confidence bound (PROTOCOL change log 2026-11-07, count bound): undetermined at the registered 6-seed pilot in 93 %
    of simulated Llama pilots, finite in 94 % at 48 seeds: the pilot size is the user's choice.
- **Release target seed count (user decision).** Δ = κ_lcb h²/8 comes from P's Engine arm in sequential looks (4 .. 64
  seeds, the largest bound used; ≤ 186 extra runs ≈ 117 GPU-h per architecture). With r = σ/(κh²), σ the shift-free
  run noise, Δ is determined at r ≤ 0.5 and in 83% of pilots at r = 1; the realised n (median) is 59 / 386 / 2080 /
  36980 at r = 0.1 / 0.25 / 0.5 / 1 (true-Δ n: 35 / 210 / 834 / 3328). r is measured from Stage 2's P runs first,
  `ACCEPT_SEEDS` gates the target phase, and the budget decision is the user's then.
  `experiments/hf_pergroup.py` keeps its own range / noise-limited rules, outside task 84's release / HDiT scope. →
  PROTOCOL "Paired verdicts"
- **Theory-fuzzer follow-ups.** → `research/theory_fuzzer.md` "Open after task 77"; then validator V2 (V3, V5 fixed
  and V4 open in task 81) and fuzzer calibration (band 0.23 not re-measured).
  - the fuzzer skips exp's sub-Gaussian branch (a tanh precedes every on-range activation) until the gate reads its
    crossover.
  - candidate: seed 30 after task 80's registry change (sin and gelu blocks, a probe on the detached trunk), delta
    `W_probe_out` −0.33 ± 0.09 vs 0 under Adam / width (band 0.23); not shrunk.
- **P0.10.3 Frontend reach.** The largest gap between "any architecture" and what traces today.
  → `research/library.md` "Reach roadmap" and "P0.10.3"
  - data masks (runtime padding, packed documents): needs a visible-count law stated as an input;
  - MoE as libraries write it (grouped_mm, per-expert biases, capacity, stacked expert weights);
  - norms over batch / group axes (BatchNorm / GroupNorm init, first step, TP limit, unit-scaling constants);
  - R1 leftovers (`research/library.md` "Reach roadmap" R1); R2 recurrences (scans, LSTM / GRU); R3 fused outputs,
    Perceiver, Mixer, U-ViT, loss inside the module, randomness in forward; width-dependent tables; liveness / lint
    reach; the task 68 rule suspects.
- **P0.10.2 Conformance on the user's module.** DeepSeek's misses fixed at their roots (task 38), not by gate changes.
  → `research/library.md` "P0.10.2"
- **P0.10 Library open ends** (10.1 graph equals model, 10.6–10.10, the intro's KeyError and constant-init refusals;
  architecture lint, index-level liveness, gauge directions, Modula follow-ups).
  → `research/library.md`
- **Generality audit 2 (task 88), wrong results and silent overreach.** Pool position counts, delta-rule memory,
  unchecked rank "full", BatchNorm SCALE, unstated sampled rules, claims cited outside their domain; each has a strict
  xfail. → `research/generality_audit.md` "1.", "2."
- **Optimizer-calculus upgrade follow-ups (task 79).** Grades, α, clocks, fixed-β certificates and exact polar landed;
  open: formalise what the fixed-memory rules state (p16, fast-state diffusion limit, polar PD), quintic Muon under an
  isotropic law, mixed fixed/slow clocks, typed claims. → `research/optimizer_calculus.md` "Open (task 79)"; SCG items
  → `research/scg_batch.md` "Open (todo, 2026-11-05)"
- **The TP limit as the reference: leftovers.** The reference and the sweep are done (task 81); open: unfold and spatial maps on unrecorded
  layouts (e.g. a traced tensor unfold, which records none), all-padding max-pool windows, a max-pool tie through every kept order (first index; exact only if `Series.prune` dropped no
  order, which it does not record: reported as an issue), step-1
  transients, uncertified nondegeneracy means, unheld crossovers, out-of-reach ops; a linear over a growing prefix
  axis crashes the limit (gaussian.py shapes) and, with the prefix a copy axis, `derive_for` (copies.py KeyError);
  a table scale's fluctuation RMS (no joint law with the table) is refused; a traced module cannot declare
  `AlibiSlopes` (the frontend samples families without runtime extents, and its table is (heads, T, T));
  a family-declared buffer in a block (one law at every layer) is still read as per-layer and differing by
  `roles._per_block` / `solve._tied_stated`: exempting it changes derivations (sqrt L vs L reads), left until a golden check;
  per-index-space keys cost transformer limit runs 1.1-1.6x (`series.smooth`); the sweep runner's worker crashes on
  forward-AD state after a cap overrun; the frontend records no executed layout for a conv's output or a permute's
  input, so `Reshape.axis_links` refuses every 2-D conv to token front-end (hf_vit, timm-ViT, the UNet; out of the
  limit's reach before too): record a spatial linear's executed layout (`Linear.output_layout`).
  → `research/tp_calculator.md` "The limit as the reference"
- **P0.12 Engine and test speed.** Targets 5 / 15 / 5 min (task 103: fast tier −28 to −37 % against master on two
  4-core hosts, 39:05 -> 24:44 and 51:58 -> 36:48; #148's release-gate Monte Carlo adds ~13 CPU-min at its counts);
  `_couplings` (30-60 % of each small derivation: the sampled fallback's ray solves, the atlas), HiGHS ~12-20 %;
  `tests/file_times.json`'s slow / lean classes are estimates until a complete `--write-file-times` run.
  → `research/engine_speed.md`
- **(C) Attention's score-scale floor.** q, k, v of one input read o ~ max(T^-β/2, sd(z)·rank^-½) v; attend reads
  Θ(1) (`Dependence.across`), exact along seq at a fixed width, an over-estimate below the crossover and on joint rays
  seq ~ d (the ids issue; strict xfails), and wherever the derived logits shrink (the logits issue). Its rule needs the
  scores' scale and the Gram's width part (a rule-language input), then the attention constants; position_reduce a
  nonnegative op's mean. → findings 2026-11-08, P36 (#143)
- **Per-position lineage.** Positions are implicit in the IR, so position independence can't be stated; ≈ 40 lineage
  rules. → `formalization.md` "Open work by todo item" P0.2 (composition theorem)
- **Batch / duration critical path.** The axis with the weakest evidence.
  - γ ≈ 0.33 vs the weak-force ½ (task 93): neither p23 explanation excluded; needs noise-free q and ~40 seeds: P1.7;
  - a moving-parameter weak limit for concrete chains (p9 / p15's local-to-global lemma needs derived defects): P0.11;
  - the critical batch from the per-state invariants (p11).
- **gpt-6-pro.** Prompts only from the fuzzer's Q1 / Q2 and task 72's remaining AbsInt obligations, one lemma per
  message, dependency-ordered, prior results as givens.

## Next: engine theory and correctness

- **TP limit: width-varying `Mono` route top** (refused in `Route.limit`). With members growing as the top (k/N = f)
  the selection is the score law's (1-f)-quantile threshold over N -> inf members. The limit has no such quantile
  (it holds a fixed member count; `tp.select.topk_mask` ranks finite virtual particles, error ~1/sqrt(virtual)), nor its
  r^-1/2 series (a threshold's expansion needs the score density) or the weights' mean over the selected tail.
- TP limit, open after G1/G6/G14 (all refused): a score table over growing positions (the pairs per table row as a
  function of the length: the index table is a stated function of the length, `ScoreBias.score_bias`; the tape's
  positions are fixed), a grouped softmax over a growing axis (`group_softmax` takes fixed extents), a pairwise
  physical index or moved position axis, a mask through a packed physical layout, a masked op without a limit rule, an
  empty masked softmax group or row (NaNs in execution).
- **Test-result cache (task 111).** The fast tier is 20 min of real computing per PR: reuse a pass only when all the test
  ran is unchanged, shown by mutation checks; trains and release always run in full.
- **Fewer assumptions (task 110).** Each `Stated` is trust the user must supply: derive it, make it unneeded, prove it
  or check it on the user's module; the rest are irreducible with a reason. Counted per model by a tool.
  Batches #164 #167-#169 in review; general mechanisms next: attainment by dominance (task 112), dependence and
  symmetry analysis (task 113), theorems P39-P47 (gpt-6-pro).
  P42/P43/P49 (114c, 114f): open are the positions axis of `head-averaged scores`, the optimal k_t, the sharp
  T >= 2 score-convergence thresholds (P49 at beta = 2/3: gamma < 3/(4 zeta_T) vs failure from 3/(4T)), spread
  at the engine's derived keys rate past t = 2, and any `spread attention` discharge (data and loss facts).
  `rule_model_attn_plain_adam_trained`'s N-independent `HeadSup`, M0, M1 (refuted at growing heads) as polylog-in-H bounds.
- **P0.1 Normalised-stream leftovers.** Init / trained / attention transport bounds and the α = ½ drift.
  → `research/normalized_stream.md` "Open (todo P0.1)"
- **P0.5 TP limit calculator.** Rank regime past crossovers, r^-1/2 corrections, damped first steps, wave-2 leftovers.
  Scan: a growing scan axis needs a separate process limit; a cumprod gradient mixing prefixes more than `WINDOW` apart
  is truncated (error r^-2, `test_scan_prod_gradient_truncation_error_shrinks_at_the_window_rate`). Clamped norms: a
  clamp tied beyond the retained window reads as clamped.
  Own fraction (task 97): the Lean rule model reads linear's coherent branch at the input's full scale (the split
  is `solve._forward`'s, unmodelled); own rows through attention or contractions are underived (issue, full reading);
  uses reading copies of the rows from different blocks are underived (issue, full reading); own rows written over
  depth through hyper-residual streams untested.
  Repeated writes (task 101): a write's part identical in every block is read coherently (`roles._block_means`,
  `solve._write_means`; solve-side like the own split, not in the Lean rule model). Not derived, stated as "writes mean
  zero over depth" and read as a CLT sum: a write reading the stream other than through a per-block draw (e.g.
  gain · norm(stream)), a nonlinear op of a varying input (relu(W x) written directly keeps a mean), an identical part
  through a depth-tied matrix (no carrying rule), a per-layer buffer; a hyper-residual's per-block write weights and
  an added constant (a bias, a table: read at its op's output scale) bound the identical part from above. `Primitive.init`
  draws a graph-built "const"-law random-kind parameter (a const bias) as Gaussian; the split is unchecked against TP.
  A random bias whose entries another use reads is a parity source (`provenance.reread_params`): sound, but slices of
  it read apart (a packed random `in_proj_bias`) are then read coherently, an upper bound (a joint flip of apart
  sources is not modelled). `Bias.law` reads a random bias as Gaussian under every init law.
  Zoo sweep blockers (stack, 231 runs, 162 ran; each a missing piece, none a `limit_reference` verdict):
  - G10 width-growing graph inputs (14): hdit `fourier` (adam, sgd), `lookup_mlp*` and `prenorm_attention_block` `x`
    refused at `program.py` (no particle draw for an input with a width-growing dim);
  - G4 concat along features (3, `cat_norm`): `concat.limit` runs only `along="positions"`;
  - a dim growing like width^p, p not 0 or 1 (3, `slow_stream`'s `mid`, p = 1/2): `tape.py` takes only fixed or
    linear dims;
  - InvalidState (4: `readout_into_stack`, `two_stage_stack` under Adam and Muon; SGD runs): the derivation's stream
    sweep stops unconverged (below, "stream least fixed points");
  - copy-sum CLT self-correlation (2, `topk_moe_growing_experts` Adam, SGD): `tape.py` refuses a sum reading one source
    through two slots, the fluctuation correlated with its own summands has no exponent or parity rule;
  - Muon rank regime (3 gaps in 1 run, `topk_moe_growing_experts`): the limit's counted rank (R <= tBP) still differs
    from the derivation's r^±1 for the growing-expert group after `derive_in_limit_regime`;
  - `merge` base uses (1, `hdit` Muon): rank 'auto' needs base uses the zoo graph does not declare, and `generic_bases`
    derives none;
  - 120 s deadline (38 runs, 2 workers): `deep_transformer_*` variants, `multi_stream*`,
    `transformer_glu`, `transformer_qk_norm`, and SGD of `transformer_plain`, `transformer_head_dim`,
    `dropout_attention*`, `untied_unit_logits`: cost, not a theory gap.
  → `research/tp_calculator.md`
- **P0.6 Cross-architecture validation.** Explain HyperP's small systematic negative lr drift on every vision task
  (−0.18 to −0.28 octaves per doubling, width and depth; findings 2026-10-03) using the sphere-step rank probe;
  packaged for JUPITER (`experiments/p06_jupiter.py`), not run. Runs: P2.17a-b.
- **P0.11 Reference-audit follow-ups.** 11.1 paper references, 11.3 gain lr, post-filter SDE transfer validation,
  11.6 Adam feature learning, the Power Lines decay conflict, the SDE limit after a momentum filter.
  → `research/reference_audit.md`
- **P0.13 Optimizer calculus follow-ups.** Memory classes (Adafactor, AdEMAMix), drawn first steps above
  `DRAWN_ENTRIES`, AdaMuon / NorMuon, capture on a manifold. → `research/optimizer_calculus.md`
- **Theory Q2.** The zero-init depth read, the α = 1 stream `delta` decay (Q1, the fixed-filter sign / polar rule,
  is derived under stated assumptions: task 79). → `research/theory_fuzzer.md` "Theory"
- **Frontier primitives.** MoE, mHC, delta rule, AttnRes open rules and conformance cases.
  → `research/frontier_primitives.md`
  - stream least fixed points (task 98): refused outside `fixpoint`'s threshold rule (a jump, e.g. DeepSeek-V4.1's mHC
    gain (n/L)^(1/2) under a cap) or where the swept pass outgrows the scale cap, at one swept pass per run (V4.1
    muon test 355 s vs 326 s on master); copy-deviation rounds (`solve._sweep`) are not solved; leastness rests on
    `_constant_growth`'s premises; the rule is stated, not formalised in Lean.
  - attained changes (fix-corpus-batched-mm): some tensors' attained change counts unattained updates (a weak
    parameter's grown part and a built share seeded by an unattained gradient: hyper_residual's W_res output at 1; a
    fused weight's rows reached only through an unattained gradient: mHC's getitem_4); no read sees them, as attained
    parts pass only into ops whose output gradient is attained (`solve._carries_attained`); fix at the source.
    `bounds._unattained`'s two-sided prediction where the attained part equals the change also reads it uncancelled,
    ungated by `solve.unattained_below`.
  - route flips (task 86): boundary avoidance after training (stated; task 95 measured the tie surviving on a vanishing
    ray with N - k >= 2, not certified from structure); deviation flows (`copies.flows`) are still keyed by dim name:
    index spaces cannot key them, as a mix with targets maps block l's stream space to block l+1's (multi_stream), so
    one stream's deviation would split per block; it needs a per-primitive "same copy axis" declaration (task 99), and
    until then a tensor with a dim named like a copy axis joins its flow (the kept n of (n,) -> (n, n));
    `carries_copies` unchecked for lerp, delta_rule, depth_stack / depth_push, spatial_pool, spatial_transform and zero,
    and a slice or regroup along a copy axis claims none (both under-claim: a missed refusal or null); the growing-k
    swap count (needs the Gaussian margin lemmas #131 left
    open); keymask's top-k flips (its own output jumps to -inf, so the finite jump is the masked softmax's: the rule
    would span keymask -> softmax -> attend); a top-1 router (unstepped) still reads its input's change aligned with
    its init though no gradient reaches it (`test_top1_router_logits_change_as_derived`, xfail).
- **Frozen / pretrained parameters; dropout.** LoRA c_out rate, onset, finite-width validation; fading dropout.
  → `research/frozen_parameters.md`, `research/dropout.md`
- **P2.12 Probe-measured structural inputs** (measured, never fitted) and P3.20–23 (init envelopes, SOAP).
  → `research/probe_inputs.md`
- **P2.13–15a, P2.17, P3.24 Open rule findings.** → `research/rule_findings_open.md`
- **Precision (tasks 16, 17).** → `research/precision.md`
- **Generality audit 2, coverage and smell.** Derived invariances, frontend reach, hand-tolerance tests, string
  dispatch, hook growth. → `research/generality_audit.md` "3.", "4."

## Verification (Lean)

Detail: `formalization.md` "Open work by todo item", one heading per number.
- **P0.2 Rule-level verification.** Audit leftovers, the composition theorem's 62 open obligations (tasks 70–72).
- **P0.3 Nondegeneracy.** 16 of 121 coefficients uncertified (eight per transformer: `mu[W_q]`, `mu[W_k]`, …);
  GELU / SiLU readouts for every lr.
- **P0.4 Master Theorem.** Almost-sure beyond `StableLipAt`, engine soundness beyond one step (task 43), Adam ε → 0
  at T ≥ 2, ReLU batches, `ZdotMom`, universality, finite-width rates, VarDim moment feedback, statement length.
- **P0.7.1–7.6 General gaps.** Propagation, blocks (MoE, GQA, rectangular Ż), reuse, depth (task 57: Adam at a
  practical η₀, today ≈ 2⁻⁵³¹³), uniqueness / certification (7.5), first-step constants.
- **P0.8.1–8.4 Engine–formalization gap.** Coverage, one source (43 of 43 kinds generated; Python-only parts left),
  statement review per round, map follow-ups.
- **P40 / P41 open parts (task 114b).** Measure-theoretic: fixed-P entry-share convergence, Gaussian ReLU F(0), the
  small-ball transfer bounds, the scalar sign response (1) with its log-concave constants and the kernel criterion,
  tanh / GELU asymptotics. Discharge needs graph-decided fan-in independence, conditional symmetry and fixed κ, C.
- **ConcreteAttn's unreproduced `decide` failure.** #155 / #169 saw `RuleCheck/ConcreteAttn.lean:79,81,209` fail at
  60c1846 (error text not recorded); its import closure is unchanged since, and a42bbef builds it with and without the
  cache on Linux. Reproducing needs that session's command, host and log; Windows (`D:\Lean\locked`) is untried.
- **Lean refactors.** Helper duplicates, TorchLean / FloatLib. → `formalization.md` "Open Lean refactors and tooling"
- **Lean module splits left (task 116).** Split `Proofs/StreamMix.lean` after #180 and `Proofs/Elementwise.lean`
  after #179 merge (open PRs change them).
- **Lean build tooling (task 109 leftovers).** A plain `lake build` does not upload (only `lean_cache.py build`
  does); `lean_cache.py` has not run on Windows (needs `R2_*` there; the lock and `.cmd` paths are untested); every warm build
  re-reads 2,408 module objects (~40 s).

## Later

- **P1.7 Duration exponent γ.** → `research/adam_clock_rule.md` "Open work (from todo P1.7)"
- **P1.8, P2.16, P2.17a-b GPU validation runs** (pre-fix reruns, wd transfer, frontier rules, larger / longer runs).
  → `research/gpu_validation_queue.md`
- **P0.9 Maintenance** (seeded score_clip test, Lean module merges, G6 / UD3 / LC2; UD10 is F-1, the hook review
  P-8). → `research/generality_audit.md`
- **P0.10.5 PyPI release.** Needs the license (user decision). → `research/library.md`
- **26 Platform-sensitive execution golden.** Float round-off on another OS / torch changes thousands of rows, so
  cloud workers can't validate it; consider tolerance-based comparison for float rows.

## Open questions (not tasks yet)

Nonlinear lr transfer, HDiT merge / split and four-axis transfer, the CNN lr grid, Proposition 4, unbriefed moonshot
follow-ups. → `research/open_questions.md`
