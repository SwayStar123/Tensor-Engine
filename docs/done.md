# Done
- **Precision lint fixes (2026-12-31).** Weights are range-checked in the format autocast reads them in
  (`Primitive.casts_param`, checked against torch), eps against the optimizer state format (`Precision.eps`, `state`,
  replacing the dead `moments`), init loss-scale windows no longer mix trained backward rows (`at_regime`), core-free
  rounding and batch laws report unchecked instead of raising, and `compounding.onsets` says `Holds.ALWAYS` /
  `NEVER` for conditions no axis moves.
- **Train flakes: derivation determinism (2026-12-29).** The replica derivations match their goldens across hash
  seeds 1-5, torch threads 1-3, a parallel Lean build's load and prior derivations in the process; no budget in a
  derivation reads wall time or load. Fixed: the Lean dump tests ran `lake env lean` on `PrimCheck.Parse` (and the other
  libraries' axiom checks) without building them, reading whatever another worker had built (`lean_runner.lean_file`
  now builds a file's project imports); a cached claim reading (`claims.core._reading`) charged a `search_budget` no
  steps, so a budget's outcome depended on the process' cache (now `exponents.metered`).
- **`param_geometry` read once per graph state (2026-12-25).** `parameterize` re-read it outside any memo scope. Kept on the
  graph, keyed on its whole state, logs replayed. Golden shards identical; DeepSeek-V4.1 1052 → 684 s, Kimi-K3 174 → 117 s (4-core VM).
- **Train landing time (2026-12-27).** Train D0 spent 5 h after its 4:44 run re-running master files and scanning
  prefixes linearly, and ended in a 'combination' stop on stale generated files. `tools/train.py` now: a
  `generated`-marked preflight per branch alone on master and on the combined tree (`tools/regen.py --stale` reruns only
  the generators of failed checks, never a golden), one parallel blame run of each failure's unit (train, each branch
  alone, master; a twice-failed master node joins that sha's baseline) with prefix bisection as the fallback, the
  tables' readers rerun on the landing commit, and a re-squash onto a moved master (land.py's rule).
- **Resumable train runner (2026-12-25).** `tools/train.py` replaces `tools/land.py`: a systemd unit (state in
  ~/train/N) that squashes reviewed branches (`tools/verdict.py` statuses), verifies once with checkpointed verdicts
  (`tests/verdicts.py`: `--resume-from` after a box stop), excepts `tests/known_reds.txt`, and lands with its own
  commit of generated files and the run's tables. The hour gate reads the measured wall time, not the replay (2.3x
  low).
- **torch 2.16 and LARS / LAMB first steps (2026-12-23).** torch 2.16 has no Python Meta kernel for add / mul, so every
  width-limit expansion raised; the engine now replaces only Python ones. `drawn_action` executed a weight-relative
  wrapper without its weight (`step_constants` raised for LARS and LAMB); it now draws the inner transform.
- **Scalar regions (2026-12-20).** `Graph.define` reads one-input coordinate DAGs through verified signed charts and certified unit moments; unsupported slopes refuse.
- **depth_read's partial pair (2026-12-19).** `DepthRead.dependence` declared nothing, so a partial sharing the stack's
  source went unrecorded: `depth_read(depth_stack(x), partial=x)` executes to x but was predicted at RMS 1/sqrt(2). It
  now declares the (stack, partial) pair, excused by a zero cross moment only at a zero query (found by packet D).
- **Sum CLT term premise (2026-12-16).** `summed terms not anticorrelated` (c >= 0 in `equicorrelated_sum`) on the 33
  attained CLT-term rows (`positivity.sum_term_readings`), decided by `measurable.summed_terms` (`DECIDED_READS`): held
  where the summed axes are uncorrelated, failed over a gainless layer norm's axis (`Norm.fixed_sums`, exactly 0), else stated. Controls:
  `experiments/premises/anticorrelated_sum.py`.
- **Step-1 gradient rows two-sided (2026-12-16).** First-pass gradient and parameter rows are compared with the init
  reading whatever `gradient_scale`, replacing `bounds._init_gradients`'s interval; an unsettled init reading leaves
  every row read off the first gradient undetermined. `module_conformance` loses `gradient_scale`, coverage its
  training-reading regime.
- **readout_stack joint-ray miss (2026-12-16).** Step-1 rows were read at the steady scale; at the step-1 readings,
  with tanh' at split at its predicted input RMS, the stream gradient and the ratio are in band, delta mid.down 0.002
  out (dropped O(1/n_o) terms). `bounds._init_gradients` floors first-pass gradient rows at their init reading. No
  rule moves.
- **Raised box corner (2026-12-12).** The interval read's lower corner is max(init, the attained change) where the
  input passes `onset.rows_recur`, decided in the core (`Core/Box.lean`, `corner_sound`); copy-sum
  `readout_norm` derives, Model C keeps its n^1/2.
- **Master reds after #750 (2026-12-12).** `setup_plan` raises a rule's own branch refusal instead of asking for
  `apply_multipliers` on a build past an underived crossover (from #733; fixes `test_depthmix`). A change's
  verification short of the whole suite now includes `tests/test_behaviour_dump.py` (the release replicas' goldens).
  Demos predictions regenerated: no prediction moves; the dense Engine arm states 19 more premises (#670, O1, R0
  floor bound). The frozen execution record holds `Rule.assumes` and `memory_class` (#749 reads them) and is
  re-frozen; the root import no longer loads scipy.optimize (#692). The schedule program's explicit fixed-memory
  statements (stationary undetermined, skew below sqrt(D)) again win over its reading-derived refusals (lost in #749).
- **G5 VarDim Borel feedback (2026-12-12).** Balanced and directed width limits, rank stability, controlled and
  linear/quadratic rank-free forms, and the square case via one class (`Proofs/BorelFeedback/VarDim/`).
- **G9 Borel VarDim rates (2026-12-12).** Moment-free polynomial tails with transposes, forward controlled tails,
  sharp integer-label witnesses, exact a.s. schedule criteria and shared-innovation failure (`vardim_borel_*`).
- **G5 rank-free feedback, square (2026-12-12).** Every-degree convergence reduces to the moments of the total
  opposite-class correction; bounded for locally Lipschitz gates, and it fails in general (`Proofs/RankFree/`).
- **G5 Borel programs with moment feedback, square (2026-12-12).** O(n⁻ˢ) and a.s. limits, modes and rank stability for
  Borel polynomially bounded maps with transposes, continuous in mean at the limit scalars, when zero pivots are exact
  near the limit (`borel_feedback_*`).
- **G9 sharp VarDim concentration exponent (2026-12-12).** β* for jointly pseudo-Lipschitz programs with
  transposes, reuse and moment feedback, attained in each class, with the exact a.s. schedule criterion (`vardim_beta_star_*`).
- **G5b parameter-controlled NETSOR⊤⁺ (2026-12-12).** The corrected theorem needs growth only near the limit moments and
  gains a.s. and complete modes, external parameters, a rank-free linear / quadratic form, and a mixed-growth form that
  controls only opposite-use pivots.
- **G10 non-Gaussian vector rate (2026-12-12).** The stopped transcript likelihood, marked transport, and replay give the unrestricted Setup 2.6.4 tensor W_q rate and a checked matrix-reuse witness.
- **Half-line Gaussian moment decider in the core (PR 2 of the moment calculus; 2026-12-12).** `Core/Moment.lean` decides
  E t(Z) for terms built from relu, abs, leaky relu, sign and the step by sums, products, powers (op `moment`,
  `Moment.sound`; bridges `relu_second`, `abs_second`, `leaky_second`). The engine reads the relu / abs / leaky second
  moments from it (`constants.exact_second_moment`); their Python constants, `Activation.second_moment_claim`, and the
  Gaussian conjuncts of `ACT_{RELU,ABS,LEAKY_RELU}_FORWARD` are gone (about 20 Lean users of `gaussian_relu_sq`
  rerouted). silu / gelu E|act| is read from the core's certified quadrature (`gauss_quad.act_abs_bound`, ~1e-7).
- **C2 certificate checker (P450 follow-up 5b, 2026-12-10).** The verified core checks P450's character-support
  certificate over a program (op `support`, `Core/Support.lean`), proved sound at every size (`check_sound`,
  `check_average`, `check_expectation`, claim `c2_character_support`). No engine caller yet (task 5a).
- **Shared-mean soundness, sign-flip certificates (port of #318, #321; 2026-12-07).** Init coherence reads sums over
  dims growing along any axis; a contraction over a fixed dim states `operand coordinates uncorrelated` where an
  operand may share a nonzero mean, unless a sign flip certifies its coordinates (`measurable.uncorrelated_along`:
  slices, uncentred norms, RoPE's rotation; Lean area SignFlip). Moving rolls / pads / resizes and hyper_residual's
  mixing spread their lineage.
- **Entailment by claim; moving-beta base (port of #319, #328, cl-revive-203; 2026-12-07).** A Stated entails a child
  only through a claim declaring the pair (`Claim.entails`, `Rule.deduplicated`). Capture no longer entails attainment;
  the damping floor rides on attainment (`attained_damping_floor`, Lean); `unit row moment` removed. `parameterize(
  base=BaseHyperparameters(betas, eps))` decides the moving-beta step bounds at the base, checked at render.
- **Path composition (task 126, 2026-11-11).** Non-additive at width 128 for every mixed-reach pair of Llama's
  block (`tests/test_stream_reaches_compose.py`); the width trend is open.
- **Upper bounds are typed, not read as attained (2026-11-25).** A rule term carries exact / lower / upper from its
  claim's `bounds` and ATTAINS row (`bound_types`); reachability, desiderata, divisors, reads and `bounds` take lower
  bounds only through `bound_types.lower` (a lower witness or a scoped Stated). Tie rows are conditional on `change
  terms not anticorrelated`; a gradient summed over consumers states `consumer-sum noncancellation` unless witnessed;
  leaky ReLU's backward and change lower bounds proved (Lean). No release exponent moved; stated lists grew.
- **Conformance sees a wrong lr (lr-conformance lead, 2026-11-25).** Per stepped class, an `update` row: the first
  step's stored displacement against the derivation's first-step update (`validate.first_update`,
  `Optimizer.step_entry`; the emitted lr never enters), on both executors; the `own` row (one class stepped alone) on
  the GraphModel path too, at first-step scales. SOAP / Shampoo: conv use counts verified on output positions
  (`input_set.use_terms`), position tables rebuilt from 1-D ids, routed members' update rows unchecked instead of the
  module refused. Planted ±½ lr detected 0.88–1.00 → 0.97–1.00 per optimizer; on the release Llama proxy a +½ plant
  1 / 6 → 8 / 8 (`experiments/lr_power.py`, findings 2026-11-25).
- **Fuzz gates judge crossover rows beyond their derived range (2026-11-24).** A row crossovers reach is tested past the
  range their dropped terms add to its slope on the gate's grid (`crossover.slope_shift`); known-miss runs leave both
  halves (`gate.null`); held-out seeds from 48. Understate (0.08, 0.09), mismatch 0.14 (findings 2026-11-24).
- **Polar router rows (V4.1 router lead, 2026-11-19).** A flat update on a route's router use is read on the selected
  members at sqrt(N / k) times its all-row gain (`SELECTED_RMS`, Lean), so Muon / Dual / V4.1's own optimizer no longer
  refuse a router whose use carries the selection, nor flat parameters upstream of it; a flat use whose logits have
  other readers stays refused. Gaussian top-k swaps at init: beta = 1 uniformly in N and k (stated).
- **Broadcast stacks propagate as the stacked matrix (2026-11-19).** A broadcast `grouped` use reads
  PROPAGATION_SPLIT, its contraction test and the crossed-fan bound on the stacked rows dy reaches (k·out routed, else
  G·out), not on one member's: a G^1/2 over-read removed. Stacked q derives as fused q, and head-wise V4.1 now derives
  in 368 s (before: > 110 min).
- **Train 1123 blockers (2026-11-18).** Limit-vs-finite tolerance reads the seeds' own scatter (`tp_checks`); a mix
  over one stream keeps g's radial share; the unit-gauge test bounds dead parameters by `onset.invariant_layers`.
- **Copy sums derived (#208, 2026-11-15).** `provenance.copy_sums`: copies nothing separates sum coherently at either
  scale (`init_coherent`); weight-separated ones a readout reads are a CLT sum under `uncorrelated copy gradients`;
  others read coherent as a stated upper bound, or (broadcast parameters) with their mean. The copy-sum statement is read off the rule's `Under` (`summed_stated` removed).
- **Summed terms read from linked axes (#189, 2026-11-16).** Mix, contract, feature_reduce/softmax and concat read
  their summed or joined axes from `axis_links`, `product_coherence` included, per axis (a dim held by several axes
  counts once per axis: a mix over (n, n) with a bias repeated along one reads n^3/2, executed); `provenance.correlated`
  decides whether a single sum's terms correlate (a repeated source or a mean, unless odd under the own values of a
  source read at distinct coordinates), with a broadcast drawn bias mixing its input's own-values keys. A copy times an
  independent centred factor now reads CLT, as executed.
- **TP slices share their init (O2(d), 2026-11-15).** A random init's per-row sources are `SliceView`s of one weight;
  a product keeping each row on its coordinates is one product split per row (`Tape._split`); skips are certified by
  a probe independent of the init (`Tape._unread`). Traces equal (`torch.equal`) with and without it on a tied
  transformer and a MoE. GPT-2 vocabulary (50257 rows), one step: 184 s, 2.0 GB (was over an hour).
- **Under-statement fuzzer (O1, 2026-11-16).** Op-level random graphs (`experiments/fuzz/ops.py`), a one-sided
  sequential judge calibrated at its 32x confirmation window (0.24 / 0.19), fresh-seed confirmation with float32
  rounding of exact zeros removed, minimised reproducers and a CLI (`python -m experiments.fuzz.understate`). Seven
  historical under-statements are controls with positional patterns (`controls.py`); standing gates keyed by tensor
  name. Plants detected on the ops seeds whose derivation they change (`python -m experiments.fuzz.controls`):
  copy_axis_clt 7 / 10 in seeds 0-299; in 0-2299 broadcast_bias 4 / 7, fixed_norm_of_copies 1 / 1, data_mean_clt
  5 / 5, and contract_of_copies changes none. The calibration split is a stable hash, stratified by axes (gate band 0.23).
- **O2 MoE cap (2026-11-16): `MAX_MONOMIALS` is not the cause.** Task 131's moe1 / moe4 (from `affd117d3`, depth 4,
  seq 8) refuse on master at 41 monomials because the damped built-share iteration creeps, a breakpoint per step,
  toward w1 / w3's g^-½, where the coupled step jumps: no fixed point. The 41-term form is irredundant; with the cap
  lifted the forms reach 67 terms in 28 min and still grow. On `cl-share-bound` (#251) both derive at depth 4 with at
  most 9 monomials (cap unread). Fixed: a crossover past the float range is infinite, not an `OverflowError` (master
  crashed both models at depth 2), exported as "inf".
- **Delta-rule gate channel laws (2026-11-16).** `DeltaRule.predict` averages per-channel energies over each gate's
  law (chi^2 factors through Gaussian maps, a sphere projection through a norm over a growing statistic;
  `channel_law`); executed KDA bottleneck +0.2% vs pooled +3.3%. Pooled is stated where no law derives (a stream,
  embedding, constant bias); `independent scan inputs` newly states what predict assumed silently. Fixed-rank keys'
  erasure horizon is r/h (measured) but explains neither delta-rule shortfall.
- **SGD's lr at the onset recurrence's peak (2026-11-16).** `onset.peak_gradients` replaces the init-scale reading
  (`grad_init`, a state at no one time); a short first step is an onset (`PEAK_STEP_ONSET`, decided), not a
  `NotMaximal` gap (89 golden gaps to 5); a rule states attainment only where it reads an order resting on the
  training-built alignment, and every reader of such a gradient order states it (`onset.gradient_rests`: the
  derivation, `compounding`, the range rows). Measured: no step over-steps; W_q's first step at its onset.
- **ε at the run's smallest gradient (2026-11-15).** Every step with an ε has it sized at the smallest gradient of its
  run (both gradient scales, its row slices' and their steps, each step of the onset recurrence: `solve.size_eps`), so
  it damps no step; every damped optimizer at once. KDA's decay path agrees with the TP limit at every step
  (`test_delta_mixers_gate.py`). `eps-damped onset` is stated where a reading is refused, unsettled or zero, a falling
  step keeps ε at its sizing gradient, a concat's column blocks are unread, or a step still damped lowers another.
  A derivation's ε sizes are its optimizer's (`parameterize` refuses another). An ε below the trained gradient states
  that its share falls in training (`EPS_BELOW_TRAINED_GRADIENT`).
- **G5a in Lean (task 136, 2026-11-16).** P76 Thms A/B: `netsor_measurable_master_rate` (Borel polynomially bounded,
  any transposes) and `netsor_controlled_master_rate` (controlled, one orientation), C/n² and a.s. under any coupling;
  the limit `limLaw` is the PL limit for PL φ (`netsor_measurable_pl_limit`); witnesses with a live Stein term and
  q_* > 0. Open: `limLaw` = TP3's Z / N(μ, Σ) for Borel φ.
- **VarDim⁺ at real ratios, every degree (task 136, G9a, 2026-11-16).** `cdc_plus_master_real_ratios` now covers jointly
  pseudo-Lipschitz moment feedback of any degree and PL tests of any degree, in probability and every Lʳ, no rank
  hypothesis (P71 Thm 1 via Lemma 11 and Prop 12, `executed_frozen_gap`); the degree-1 pathwise proof is gone
  (`FeedbackProgram.toPL`). Open: ε-free norms (P71 Thm 2), G9b (`vardim_forward_rate`).
- **Random initial scalars (task 136, G1, 2026-11-16).** `netsor_moment_random_scalars`: for jointly pseudo-Lipschitz
  programs reading scalars θ_n with any dependence on the matrices, tight θ_n ⇒ bounded moments, θ_n → θ̊ in probability
  ⇒ every degree and every moment converge to the program at θ̊ (P67 Thm 2). Open: the a.s. conclusion on the given
  space (P68 R2), initial vectors together with random scalars, A3(1).
- **TP4 Thm 7.4 without rank stability (task 136, G7 + G8, 2026-11-16).** For jointly pseudo-Lipschitz NETSOR⊤+
  programs without initial scalars (Gaussian initial vectors included, `netsor_initial_vectors`): bounded moments of every order (P71 Prop 9, moment feedback in the VarDim clipping proof), so every degree
  in probability (`netsor_moment_master_joint_pl`), and O(n⁻²) bad events, a.s. under every coupling, for G-var,
  H-var and scalar tests (P68; `netsor_moment_master_complete`). Open: A3(1) (random scalars: entry above).
- **NE⊗OR⊤ master theorem in Lean (task 136 G10, 2026-11-16).** `nexort_language` (outer registers of every order as
  a general NETSOR⊤ input map, exact resampling, NETSOR⊤⁺ embedded), `nexort_master` (`MomBdd` by P71's clipping for an
  abstract input map; G-vars and registers close to the frozen program; `GenX.Good` of the ket rows at every degree;
  KernPL only, any orientations and reuse, no rank hypothesis), `nexort_witness` (order-1 and order-2 kernels through
  Wᵀ, frozen registers in (0, 1]). `Limits.PLn` is pseudo-Lipschitz on any seminormed group; the ℝ^k lemmas derive
  from it.
- **Position data means; counts as dims (2026-11-16).** Position reductions and attend / pool / delta-rule averages
  read the data's parity (`position_mean`): a mean shared by sign-symmetric data is coherent; the relu position-mean
  xfail passes. A summed or averaged count is a dim (`Primitive.count_dims`: `#summed`, `#averaged`) in
  `Assumptions.init_coherent`, which replaces `coherent_averages` (Lean: one per-op per-dim entry).
- **Stated assumptions checked on the user's module (O11, 2026-11-16).** `validate` checks, credited per use by
  `assumption_reach`, each calibrated against its null with a negative control: `dense_gradient_support` (graph part,
  law-free, float32/64 witness, binomial chance tail), `bounded_radial_share` (not radial above the rounding floor),
  `uniform_ids` (collision count, Monte-Carlo null, declared data), `spread_attention` (row score variance against the
  derived score scale), `use_sum_noncancellation` (sign-flip null, declared data and loss). Each checked part's
  remainder is a `Stated.remainder` stated beside it. Declared P_eff stays stated: a `Mono` has no base-build value.
  Reach: checked 30 → 307; unchecked 8182 → 8493 (four remainders added, data-gated checks unmeasured).
- **Dilution from the sum, not the primitive (O16 fix, 2026-11-16).** Every op summing over growing dims into no growing
  dim dilutes its reads (`provenance.summed_reads`), not through a fixed-size norm; `DILUTED_READS` only where the
  engine's own `init_coherent` reading rests on it.
- **Diluted reads stated; coherent size reads no layout (O16 fix, 2026-11-15).** A dim read CLT only through a
  diluted read states its non-saturating premise (`DILUTED_READS`); `rules.coherent_size` reads only the validated
  names (`solve._check_coherent_tensors` checks them against `rules.summed_dims`), no attribute the protocol omits.
- **Per-dim product test (O16 review, 2026-11-15).** A contract's or mix's dim reads CLT only under a source no two
  terms differing along it share (`provenance.product_coherence`): repeats of a growing frame, read-once biases'
  joint flips and mixes of shared sources no longer under-state; supplied `init_coherent` dims are checked.
- **Rope pair rotation (O16, 2026-11-15).** `Rope.lineage` reads each entry and its pair i ± d/2 (`lineage.paired`),
  not a spread: a fixed-head norm after rope over independent heads sums CLT (0.5, executed 0.5; was 1).
- **Crossover constants from Lean (O16, 2026-11-15).** A claim template's `{t<i>}` is its term constant, so a Lean
  statement fixing them reads them from `Claim.term_constants`; routed_effective_positions (E M = 1 + n q) carries (1, 1)
  and its crossovers are upper bounds. Its 20 lists still state "unit crossover constant" through other crossovers.
- **Per-axis coherence (O16, 2026-11-15).** A sum's init verdict is per summed dim (`Contraction.coherent`, the dims
  read LLN; `Assumptions.init_coherent` per output), its size coherent part × √(CLT part): a feature_reduce, contract
  or mix over a copy axis and a CLT axis reads C√B, executed. A contract through a weight applied along a copy axis no
  longer under-states (0 → ½). Rule model and protocol carry `coherentSize`; Lean: `contract_coherent_forward_reads`.
- **Typed refusals (O15, 2026-11-16).** Every refusal raise is typed (`errors.REFUSALS`): `DerivationError`,
  `LimitRefusal`, `FrontendError`, `UnsupportedMeasurementError`. 115 `NotImplementedError` sites (65 derivation, 11
  executor, 3 bug guards, 36 abstract stubs kept) and 807 `ValueError` / `KeyError` sites (560 input, 180 bug, 67
  refusals converted) classified per site. `tests/test_typed_refusals.py` runs the zoo and 40 fuzz graphs through
  `derive_for` + `parameterize` and fails on any untyped error, plus one test per reachable converted site.
- **Task 131's Llama-MoE derives at depth 4 (2026-11-16).** moe1 / moe4 (seq 16, width and granularity) derive with
  nothing unresolved or capped (98 s / 87 s): each block's w1 / w3 is pinned `built shares bounded` and every rule is
  qualified. Master refused both (a reduced scale of 41 monomials, more than `MAX_MONOMIALS` 32).
- **Bounded built shares owned and qualifying (2026-11-15).** A built share read at an upper bound, a use pinned at the
  scale cap included (no longer an untyped issue), is a `Checked.BOUNDED` premise of the rules around its weight (every
  parameter and multiplier upstream or downstream of any of its uses: `provenance.share_owners`), reaching
  `Rule.qualified_by` (was `product_kept`), the JSON's "qualified" status and codegen's `QUALIFIED_BY`. The nested-share
  premise is stated on every path reading a share below 1, for the same owners.
- **Generated aggregates out of PR diffs (O12, 2026-11-15).** The formalization map is written only by an integration
  train (`--write`, stamped with its commit; the release runs `--check`); task-PR tests check the generator's inputs,
  never the published map, and no doc copies its figures (`test_no_doc_copies_the_formalization_maps_claim_counts`).
  The derivation golden is one file per grid graph (`tests/golden/derivation/`), plus the calculus and rank cases.
- **Random parameters are not deterministic (O8 a, 2026-11-15).** `init_provenance` no longer marks an op reading a
  random parameter deterministic when its lineage hook adds no source (a once-read random bias on a zero-init map).
- **Declared rank one checked (O8 b, 2026-11-15).** A declared rank='one' whose declared counts read a gradient rank
  above one at the base is refused (`calculus.check_rank_one`): a declared rank-one Muon / SOAP router over 16
  positions no longer reads aligned (rank='auto' still reads it as one: todo).
- **Route reads the executed step (O8, 2026-11-15).** A sign / aligned step rescaled by a size of the whole step
  (`grades.Norm.whole`, `grades.rescaled`: a normalised sphere, `UnitRMS` "actual", `Relative`, a graft) keeps no split:
  as a router or a routed member it is refused, not read split or stated as the summed bound.
- **Flat-piece saddles (O8 d, 2026-11-15).** A zero matrix plus a constant on an activation's flat piece (or a kink
  torch differentiates as 0) is an exact saddle: `onset` reads `Activation.flat` at a known uniform value.
- **Absorbed-only parameters (O8 e, 2026-11-15).** The reverse invariance sweep follows a shift the same at every
  feature (add, expand, centring norm, the cross-entropy's logsumexp): a scalar whose every use is absorbed is invariant.
- **Tape soundness holes (O8, 2026-11-15).** A `linear_map` dropping growing dims must select one coordinate per
  output (its rows read exactly by the VJP; else refused); `Tape.reduce` builds its sum from array dims and derives
  `over` from them.
- **Crossed-fan "stable" (O8, 2026-11-15).** A held crossed init's verdict now reads the attributed failed
  requirements its rows enter (`Derivation.violations`, `rests_on`): `NotDerived` there. No known zoo graph reaches it.
- **Depth stack gradients (O7, 2026-11-15).** Every gradient is read at the stack's earliest entries'
  (`earliest_gradient`, `EARLY_READS`): AttnRes's embedding and block 1's parameters L^0 at init, measured flat;
  entries below the first and random queries stated.
- **Position-count lineage (GA2-Q-1, 2026-11-15).** `counts.position_counts` derives each tensor's positions;
  `solve.mean_shares` scales a use's gradient by its positions over its loss's (`USE_POSITIONS` where not derived).
  A pre-pool weight's gradient is compression^0, as executed.
- **Arm (d) κ precision (`cl-kappa-variance`, 2026-11-16).** Each random source of `LimitModel` draws from its own keyed
  stream, so two models share every draw they have in common; `tp.kappa.ratio` bounds κ_g / κ_h on the paired
  replicas, a side `Unbounded` by its own particle bias included; leave-one-out control variates of exact mean 0 (the
  data law); the held-out loss integrates its target exactly (`validate.expected_loss`); the particle bias from V/2,
  V, 2V with a K/N readout refusal (P77b, P79). The delta rule's v and per-head decay are radial on its degenerate
  positions (`Primitive.radial_inputs`), validated against the executed step with an ε negative control.
- **Gated norms derived (todo O2(a), 2026-11-15).** Conditioned on the gates' latent (`latent`, RQMC with its standard
  error): gated writes and reads derive and match execution; mHC stacks refuse (a normalised read of several streams,
  findings 2026-11-16).
- **attend gates its weights where p^T G p stays random (O2(b), 2026-11-15)**: shared score noise along a growing value
  axis or a fixed-size random Gram (`Stat.random_gram`); vanishing-logit mix weights no longer gate.
  `tests/test_attend_gate.py`.
- **Cross-architecture transfer demos redesigned (task 131, 2026-11-13).** Dense Llama and 3:1 GDN / KDA hybrids on one
  layer-pattern skeleton (QK-norm and MoE pairs dropped); the Engine's base lr tuned once on dense, zero-shot across width
  and to the hybrids, against SP / μP tuned per condition (Δ = κ_lcb h²/8 non-inferiority); all three derive with
  `unresolved == []`, every shared rule equals dense's; κ undetermined at every hybrid group (L2 norm). Gate 2.1's seeds
  in weighted-Bonferroni looks after evaluating estimators, blinded re-estimation and two spendings; the EMA weights' loss
  read by every verdict (`RunConfig.ema_halflife`). Predictions frozen; no GPU run yet.
- **Cross-architecture transfer, the architecture part (task 134, 2026-11-12).** `architecture_part(source, target,
  ...)` exports Theorem S's κ_h, e_h, the structural group match and the shares for any pair of traced models, theory
  only. First-step rules for concat / slice (per-coordinate gradient profile), pool, feature and sink softmax,
  hyper_residual and sinkhorn (quadrature through the executed op); `roles.shares`,
  `roles.factor_chains`, the stated first-order split `FACTORISED_RATE_SPLIT`. The norm reads its statistic by a row
  law (chi² for Gaussian rows): QK-norm's κ sign flip fixed. PROTOCOL: the unit-gauge arm was identical to μP's
  (Proposition 4) and is dropped; arm (d-init) registered (cannot run as registered). Lean: sink softmax backward, weighted fourth moment.
- **Data means (2026-11-15).** A sum over a non-odd map of dense data (relu, a square, a shift) is coherent: a data
  parity read by `feature_mean`, propagated by the primitives' `init_parity` rules.
- **Copy-axis under-states (2026-11-13).** A random bias broadcast along a prefix axis, an rms norm over a fixed head
  of copies and a `contract` over copies read their sums CLT where they are coherent; each now derives its executed
  size (`test_a_sum_over_a_copy_axis_is_read_at_its_executed_size`). Expand keeps copy and repeat axes; an unbind
  keeps own pieces; a slice of a repeat axis reads whole entries; a contract drops sources an operand copies.
- **Delta-rule mixers (task 133, 2026-11-12).** Gated DeltaNet and Kimi Delta Attention derive along width at fixed
  sequence (`unresolved == []`), their decay gates' rules read from structure (hidden; readout / input through KDA's
  fixed rank, the TP limit's, not the cut's), and pass module conformance and coord at the release levels. P52-P54:
  the init memory read's CLT condition, `TRAINED_MEMORY` (aligned trained memory an upper bound), the erasure horizon's
  hypotheses and domains (1/θ only on θ ≤ 1; eq. (34) is read nowhere); the refereed laws executed on the shipped scan.
  Not done: Adam's ε, sized at the trained gradient, leaves KDA's fixed-rank decay gate n^-1/2 short at every fixed
  step in the TP limit; it is only stated (`eps-damped onset`, per parameter), and fixing ε sizing at its root is a
  follow-up task.
- **P51 Theorem 1A in Lean; three unstated readings stated (task 123, PR #208).**
  `event_program` bounds each ordered transposed vector of a GenX program with probability ≥ 1 − δ, only at
  d_w ≥ 64 ln 9 (1 + ρ) cap / ε² or more (no realistic width): research toward task 129,
  since every stored parameter gradient sums those vectors and keeps RBI (the per-use guard is on
  `cl-208-chronology`). Trained reading split out; copy sums, fixed-fan-out backward products and Gaussian gradient
  laws now stated.
- **MoE granularity, route part (task 132, 2026-11-12).** The routed sum's coherence moves no coefficient along g
  (test_routed_sum_coherence_moves_no_coefficient_along_granularity); a sqrt(k) reading of dw·dv was refuted (slope 0.15
  against 0, null 0 on random signs; `route.PRODUCT`, mutation-checked) and reverted. `tools/axis_rule_diff.py` diffs
  the engine's rules along an axis against SP and the release muP arm. Open: goal 1 (task 131's moe1 / moe4) stays
  blocked (`docs/todo.md`); goal 3, module conformance along g, is not done; the routed-change row at the training
  reading measures -0.32 against the engine's 0, unexplained.
- **Task 117 (2026-11-11): solver statements certified, rules unchanged.** Grid (165): previous-solve fixed point 93
  -> 9 models (`frozen_reads.greatest`, Lean per derivation), exchange midpoint 10 -> 0 (`exchange.certify`, per update
  descriptor), held inits 115 -> 104 (`solve._float_held`, chained onto certified reads). Grid derive +12 %.
- **P39 sandwich on VardimReal's limit map (task 121, 2026-11-10).** `transpose_sandwich_limit`: on
  `VardimReal.Spec.stage` a transposed use after its matrix's forward uses is H + r Σ⟨ξ, X⟩ dir with the sandwich's
  hypotheses (zero pivots allowed); at finite width `VardimReal.execute`'s energies leave the band widened additively by any ε > 0 with probability → 0; strict
  witnesses at k = 1, 2, 3. Reaches no engine graph (moment-free, all classes growing); the engine route is task 123.
  P51 Theorem 1A's deterministic step (`transpose_event_core`), with a witness.
- **Measurable dependence and sign-flip symmetry (task 113, 2026-11-09).** `measurable`: per tensor at init the atoms it
  may depend on, exact parity per certified flip (`Primitive.flip_parity`) and slice-wise oddness; init-only readings
  discharged per use (`Primitive.certificates`). Symmetric activation input 123 → 13 models, spread routing 20 → 22 (the
  fixed-member bracket now needs scores floored at a positive constant and capped): 6806 → 6698 stated, 34.90 → 34.35 per model. Atoms, parity and
  slice signs checked bitwise on 14 executed graphs, odd slots on every primitive's tapes; the alike flag only through
  its energy spread at two widths (4 graphs), not as an exchangeability test.
- **Master Theorem coverage (task 136, 2026-11-12).** Gap table against TP I–VI (`formalization.md` "Master Theorem
  coverage"). In Lean: Gaussian initial vectors and deterministic width-dependent scalars (G1, partly), TP2's BP-like
  master theorem with its Gaussian limit for NETSOR⊤ (G2; TP2's literal BP-like definition is wrong both ways, tp2
  9a#21), Lean's limit is Yang's Z at zero pivots (G3, square), rank / zero stability for any vectors and Yang's
  asRankStab in both forms (G4, square), TP3's Lʳ, conditional-mean and distributional modes for moment-free NETSOR⊤
  (G6, partly). Refereed gpt-6-pro answers: the parameter-controlled master theorems are false (P70), G5a holds on
  paper (P76), G7–G10 are closed on paper with corrected statements (P67–P68, P71–P74).
- **Exact limits of geometric stream sweeps (task 115, 2026-11-11).** DeepSeek's mHC built sweeps approach their fixed
  point geometrically; the exact solve refused them only because its free pass held 36-72 monomials (cap 32), so they
  swept to the 200-sweep cap unsettled. A `free` block now holds four times the cap (a tractability budget fitted to
  DeepSeek, 2x was not enough; not derived): every built sweep settles within 5 sweeps, test_damping_regime's DeepSeek
  case 7474 s -> 816 s, short of the brief's 10 minutes (todo). Derivation-time refusals are unchanged (threshold rule,
  uncapped too); derivation golden byte-identical. The brief's verify-the-limit jump was not built: a verified limit
  need not be the least fixed point (`_creeping`).
- **Moonshots 4 shipped subset (task 106, 2026-11-11).** #157: balanced exposure remains conditional on the realised
  selector; no shipped balancer establishes it. #158: stream transport is stated along executed streams, with p32's
  failure modes recorded.
- **Gate 1a.1 by design (task 125, 2026-11-12; unverified until its cloud run).** Uses and vocabulary derived so
  every reaching crossover lies below width 128, with a data-free certificate (`design.py`); a decay-exclusion test
  per low-side row, levels α_A / α_B, registered looks at 2^-(k+1) of each share (Lean `spent_level`,
  `sequential_rejection_level`); the count, its pilots and `seed_options.py` deleted. Open: todo item 27.
- **Audit fixes 1 (task 127, 2026-11-11).** No `builtins.isinstance` patch (guarded `is_mono` / `is_envelope`, a
  package-wide scan); `TE_REQUIRE_LEAN=1` and a `lean skips: N` line; formalisation credit only where engine code
  computes from a two-sided claim resting on no undischarged `Stated` (`Claim.bounds` / `conditional_on` / `witness`,
  `Stated.consequence` and regimes, a Lean sidedness verdict; current figures in [the generated map](formalization_map.md)); a
  `linearWeightVjp` primcheck arm; behaviour dumps without `except Exception`; `LimitRefusal` in place of tp's broad
  catch; small bugs.
- **The gates' levels in Lean (task 107 goal 1, 2026-11-10).** On task 104's gates: 1a.1's certified two-cone
  rejection (`two_cone_level`, `polar_shift`, `certified_distance_formula`) and 2.1's drift bounds under any divergence
  (`drift_level`, `sign_tail_domination`), each given its Gaussian law as a stated assumption the reports print.
- **Centred norm backward (2026-11-11).** LayerNorm / BatchNorm / GroupNorm read `layer_norm_backward` (Lean, on
  `Ops.layernormVjp`) instead of the RMS claim and state `bounded centred share`; norm backward attainment is
  `conditional` on the stated share (≥ 3 entries); a gain zero at init is a structural zero that never changes (fixed)
  or refused (learned). No coefficient changes.
- **Master defects (task 102, 2026-11-09).** #142's cut kept (the TP limit's), capped shares pinned per use and their
  per-axis products qualified per coefficient (`coefficient_premises`) through rules_data and codegen, the damping test's #135 / #154 slowdowns fixed, item
  4's onset reading, coord's refused SP arm, exposures over trained uses, `Linear.sum_rule`'s own gradient → findings
  2026-11-09.
- **P47 refutations (task 114d, 2026-11-10).** The batch / duration assumptions P47 refutes as stated now state
  the sharp version (susceptibility, sign CDF criterion, response law, corrector drift, slow / hybrid limits, risk
  transfer, RMS / lifetime / clock readings); mixed-clock Lion refused; counterexamples run through the executed
  steps (`tests/test_sde_refutations.py`).
- **Decay equilibrium refined (P46, task 114d, 2026-11-10).** `DECAY_EQUILIBRIUM` narrowed to K_a = Theta(1) with its
  refutations; stationarity split out; proved per use for one-pole linear steps on exact one-parameter gauges
  (`DECAY_EQUILIBRIUM_TANGENT`). Claims `decay_tangent_momentum`, `decay_coherence_certificate`, `decay_radius_branches`.
  Review fixes: i.i.d. gradients give K_a = Theta(1) only when mean zero; `decay_adam_tangent_orbit` proves its loss's
  gradient and runs on the shipped Adam step from stationary buffers.
- **Adam's step through the run's own steps (the envelope (10), (11) P59 takes as given, 2026-11-12).**
  `adam_horizon_bound` (Lean, on `Ops.adamUpdate`): |step| ≤ (1 + c₁) e^(c₂) for betas 1 − c_i h ≥ ½ and t h ≤ 1, no
  relation between the betas: size-uniform, possibly astronomical. Past the horizon it fails at every ε ≥ 0. `sde.schedule` decides `moving-beta step bound` by it on the step clock where b1 > b2
  (`horizon_bound_record`); `param_groups` refuses rendered betas below ½ and clocks other than B/D.
- **Moving-beta step bounds (task 114d / P45, 2026-11-10).** `adam_clock_bound`, `ademamix_slow_moment` (Lean): the
  exact constant S_t, the local criterion for beta schedules, the corrected clock box, the κ ≤ 1 clock bound, AdEMAMix's
  μκ < 2 threshold and the refutation witnesses. The κ ≤ 1 bound proves `moving-beta step bound` in `sde.schedule`
  only when base betas and an eps > 0 reach it through `schedule(betas=, eps=)` (at eps = 0 the executed 0/0 is nan):
  no shipped model path passes them. Numerical representability remains a separate stated premise at rendered
  betas, eps and state dtype; a base-betas dtype guard cannot establish it. `ademamix slow-moment bound` is carried
  for alpha > 0 only.
- **P47 finite-level formalisation (task 114d, 2026-11-10).** Areas FilterKernels (EMA kernel l1 under gap vs power
  clock transfer; frozen linear-filter second moments), FilterStates (fixed-memory stationary state; Adam entrance and
  bias-correction bounds), FilterWitnesses (centred finite-support law with negative Adam susceptibility at t = 2; sign
  response from the CDF on concrete laws). No diffusion limit; no discharges attached.
- **TP limits for indexed score bias, grouped position softmax, masked score maps (G1/G6/G14, 2026-11-10).** `score_bias`, grouped `feature_softmax`, and key-masked bias/offset/scale/reshape/expand have limit rules; masks propagate through `Tape.add`/`scale`; an empty masked softmax group or row, a non-finite offset or a non-positive scale refuses.
- **TP limit G31 (2026-11-10).** `experiments/tp_reference.py`: one exact solver for every regroup's base sizes (`experiments/regroup_bases.py`); resume repeats only cut-short attempts, keyed on a hash of the imported first-party code; `--skip` and lost workers are recorded; a shrink never decides on a comparison that did not run.
- **TP limit G28/G30 (2026-11-10).** A fixed `Mono` route top runs at its integer reference count (`executed_k` refuses a non-integer or out-of-range count); preflight checks transforms only for stepped parameters (rule `lr`), after op gaps.
- **Smaller Lean modules (task 116, 2026-11-10).** Solver certificates: one module per solve, per gauge check and per
  search; eight hand-written proof files split along their sections. Statements and `#print axioms` unchanged;
  worst one-edit re-check 55.7 s -> 17.7 s (mean 6.4 s over 164 modules).
- **Master defects 2 (2026-11-10).** `weight_scales` reads a parameter #141 drops (`Derivation.dropped`: zero at init,
  loss-invariant, gpt's key biases) as zero, not "no derived rule"; the loop-change differential also refuses #149's
  exact fixed point (the cap alone no longer changes the answer); `rules._certified`'s per-call guard, unreachable,
  becomes a check as `PRIMITIVES` is built.
- **P49 acted on (task 114f, 2026-11-10).** `spread attention` restated to its sufficient conditions. Theory (P49): in
  the limit, spread at the critical keys rate fails at t = 3; convergence at zeta_T. Executed, at fixed S and finite
  width: the third update resolved in sign only, and a finite-size K_eff drop, neither a refutation of asymptotic
  spread. Lean `softmax_score_comparison`, `softmax_concentration` on the executed softmax; no discharge.
- **P42 / P43 acted on (task 114c, 2026-11-10).** `key-count score rate` stated where keys grow; `spread attention`
  and `head-averaged scores` (was `uniform head scores`) corrected to the reconciled results; Lean `SpreadAttention`,
  `HeadScores` on the executed softmax; no discharge.
- **Assumption reach and triage (task 110, 2026-11-09).** `Stated.rung` evidence and `tools/assumption_reach.py`
  (reach per family, unchecked per model; checks land with #168); a triage table of all 277 families (#155's description; evidence lands in the later batches).
- **P40 / P41 acted on (task 114b, 2026-11-10).** `tested-use noncancellation`'s universal reading was false
  (Pr(y=0)=1/2): restated as the root second moment and a fixed probability under named hypotheses. Covariance P_eff
  is a sign update's only for Gaussian coordinates (tanh, ReLU, GELU err both ways and in sign). Attainment,
  damping-floor and rank-window texts sharpened. Lean areas StepShare (5) and SignStein (8), cited as special cases.
- **Lean build cache on R2 (task 109, 2026-11-09).** `tools/lean_cache.py build` shares Lake's
  artifact cache module by module through a private bucket (signing proxy for `lake cache get`, SigV4 uploads, 30-day
  gc); the git-branch store is gone. Fresh VM to full build 4181 s -> 248-333 s, to a one-leaf check 689 s -> 79 s.
- **Fast tier −28 to −37 % (task 103, 2026-11-10: 39:05 -> 24:44, 51:58 -> 36:48 on a slower host).** Two process-wide
  leaks: fx's autowrap marks made every recompile register its globals in fx's patch table, so each later trace
  patched them all (a trace after `test_routing` cost 4x; `frontend._unregistered`), and experiments' `main` left
  torch at 2 threads (conftest restores each test's count). After each module, survivors are frozen out of GC. Engine:
  step results reused across restarted share iterations, one rule memo scope per `derive_for`, `onset.orders`' shared
  start, frontend graph-check and trace overhead; tools: test_select / claim_readers parse once per file; verdicts'
  scipy.special power; per-class file times for the scheduler; within-file repeated derivations shared. DeepSeek V4
  replica mhc cases (Adam, dual, hyperp) to slow: `test_mhc_depth` traces V4's own mHC block (fused gate and mixing
  projection, MLP body) under every frontier optimizer; the replica's attention and MoE bodies stay covered fast by
  the Muon case only. Exact-LP layer, atlas affine sums, release-gate statistics (cached t quantiles, `argmin_reach`
  reuse, a BVLS bound screen) with identical results. Derivation golden byte-identical.
- **Audit group 3 (task 108, 2026-11-09).** Executed moments separated from step sizing; raw spheres retain Adam schedules; a lag response refuses (None) unless its filter is fixed; rank-one bounds derive from declared gain rules; duplicate optimizer helpers removed. Review fixes: sphere entry gains, moving rank controls, per-part uncorrected-V damping, non-gradient moments undetermined. Tangent/undeclared constraints refuse transform-derived first-step certificates; running moments refuse range event rates pending their temporal law/clock. O-1a/b/c, O-3, A2-2, O-7 closed within these refusals; O-4 remains task 79. A depth-tied parameter's use count includes every layer it runs in (`ParamGeometry.uses`): a looped block's rank was read from one layer's tokens, under-stating Muon's (rank auto) update entry RMS by width^1/2.
- **Assumption reach and triage (task 110, 2026-11-09).** `Stated` evidence (only an assumption its input type declares,
  supplied at the use, leaves unchecked at this head), `Derivation.decided`, `tools/assumption_reach.py`; triage
  table in #155.
- **Exact gate nulls (task 104, 2026-11-09).** Gate 1a.1: P37's two-cone lack-of-fit test against the exact path-mix
  cone, certified rejections, power rule re-derived; registered pilots minimise pilot + count (Llama 7 + 274 → 46 +
  66, DeepSeek 2800 + 17419 → 55920 + 6758).
  Gate 2.1: a divergence-valid drift gate on a local C⁰ estimand (t where a test's support is observed, P38's
  certified signs elsewhere) with a joint t across widths (cubic 0.95 at 21 seeds, was 39; mnar 31, was refused); the interim
  refusal removed. P37 / P38 checked (`experiments/p37_checks.py`, `p38_checks.py`); findings 2026-11-09.
- **Audit group 5, solver provenance (task 108, 2026-11-09).** Multi-axis checks are `Verdict` records read by kind
  (S-3); a rule sampled on joint rays states it on its rule (S-2); a desideratum is stated only where it bound
  (A2-5, `Derivation.enforced` by desideratum); LP rows and rule calls are logged on emission, no `mock.patch` (A2-7).
  S-1 left open as a record.
- **P39 transposed-use bounds (task 114a, 2026-11-10).** Random backward independence, the norm's radial share and
  the limits' non-Gaussianity corrected to the reconciled statements (findings 2026-11-10); Lean cores of the ordered
  sandwich, the unordered bounds (the triangle inequality) and the radial product bound (`claims.transpose_bounds`); executed counterexamples
  in `tests/test_transpose_bounds.py`.
- **Exact lack of fit and per-seed drift (task 96, 2026-11-07).** Gate 1a.1's low side: Hotelling distance to the
  remainder's null set (`coord.low_side`, `mix_null`, `null_distance`), simulated power rule, `pilot_seeds`,
  `seed_options`; calibrated on Llama's measured covariance. Gate 2.1: exact bounds on the drift of the spline argmins
  (per-width argmin reaches, Bonferroni; `verdicts.optimum_drift`, `collect._arm21`), compared seeds on the whole W
  grid, calibrated through the collector. Counts re-derived (PROTOCOL change
  log 2026-11-07); the toy optimum drift is a finite-width correction (findings 2026-11-07).
- **Audit group 7, frontend reach (task 100, 2026-11-08).** Float subtraction lowered as an addition of a negation;
  a torch.nn module is a leaf only with a module rule; stacks paired by block structure wherever they sit; a parameter
  tensor is one engine parameter however often read; expand copy axes from axis provenance (GQA with n_kv == n_rep,
  MQA); unsupported constructs raise FrontendError; encoding constants; multiplier markers free along depth (UD5).
- **Attention over one input's maps reads its values' scale (2026-11-08).** attend declares `Dependence.across`
  (probabilities, values); through ids only an issue (an upper bound on joint rays and below the crossover).
- **Shared-input averages beyond the delta rule (2026-11-07).** pool's values and logits of one input read coherent
  (`Dependence.across`); attention's score-scale floor and position_reduce's nonnegative means are strict xfails (P36 (#143)).
- **Delta rule: shared-input memory sum and self-query score (p26, 2026-11-07).** Keys and values of one graph input
  meet across positions (`Dependence.across`): read coherent, an issue through growing inputs only; q is k reads its own
  score aligned in the backward. claims.DELTA_RULE_SHARED_PROJECTION / _SELF_READ, proved.
- **Repeated writes accumulate coherently (task 101, 2026-11-08).** A stream write splits into its part identical in
  every block (`roles._block_means`: computed outside the block or from nothing differing, carried by exact linear own
  rules) and a rest shown mean zero by a block-local sign-symmetric draw; the first is read as one vector (L), the rest
  as a CLT sum. E[token] + W norm(stream): σ(E) L^-1/2 -> L^-1, unit stream (finite depth agrees); own rows through
  mean-zero writes add as √L; `differs_at_init` and `Gain.init` read a traced init law. Unshown parts are stated.
- **A tied readout's own fraction (task 97, 2026-11-08).** The own component's scale is propagated along the graph
  (`Primitive.own_gains`, on the LP's affine forms, over a stream's depth) and the coherent reading takes it beside
  the remainder's CLT sum (`Derivation.own_fractions` names the active term and
  its threshold); `_proved` no longer proves a term row through its own variable. Gemma's init logits agree with the limit (its shape also at finite width); σ stays n^-1 by
  `non_lazy`.
- **Copy information by position (task 99, 2026-11-08).** Copy sets are axis positions from each primitive's
  `axis_links` (`Primitive.copy_flow`; Sinkhorn, hyper_residual and expand state their own); cancellations and
  `onset.block_null` read every block's starts until they repeat; `seeded.symmetric_pairs` matches parameters by index
  space. Copy-carrying ops that are not equivariant (contract, attend, concat, reshape, softmax, ...) declare
  `carries_copies`; a zero or constant parameter is shared by the copies. Fixed: an expanded member vector's Sinkhorn
  consensus at eps = 0 is refused (also behind a zero bias), a copied ranking behind a reshape is refused, later-block
  nulls are found, a repeated axis is no copy axis. Goldens unchanged.
- **Exact least fixed points of the stream sweep (task 98, 2026-11-08).** A sweep run that does not settle in four
  sweeps reads the sweep's map off one swept pass (`exponents.free`: envelopes over fresh state axes, rule-language
  rules only, attested by the engine's pass) and solves its least fixed point exactly (`fixpoint`: Bekić elimination,
  closed-form one-equation thresholds), checked by a concrete sweep; refused with the reason where the rule does not
  decide it. Route-flip streams settle; the derivation golden is unchanged.
- **Theory-fuzzer fixes (task 77, 2026-11-07).** Fuzzer A1-A13, B1, C1 / C2 and M9 fixed, derived or stated;
  generality audit 2's O-2, Q-3, Q-4 / P-1, L-2 and L-1 (forward) closed. Merged with task 81's untrained parameters: one mechanism, `solve.unstepped_graph`
  freezes every `onset.untrained` one. Open: `research/theory_fuzzer.md`.
- **TP limit: RoPE buffers and fixed tables (G5, 2026-11-10).** `LimitModel(buffers=)` takes fixed arrays or declared
  `BufferFamily` laws (`RotaryFrequencies`; the frontend verifies a module's declared family against each buffer);
  table scale / offset and buffer rope have limits. `AlibiSlopes` (Press et al. 2108.12409 s3) declares the zoo's ALiBi
  table (`Graph.offset(buffer=, family=)`; `GraphModel` samples it at finite width), so `completep_transformer` runs.
- **TP limit gap G2 (2026-11-10).** `Scan.limit`: fixed-axis cumsum (linear map) and cumprod (unrolled bilinear products, zero-safe); `Series.prune` keeps each coordinate's leading window. Tests: values/VJPs vs torch, finite-width training, truncation rate.
- **The TP limit as the reference (task 81, 2026-11-06).** `tp.reference.limit_reference` checks a derivation's
  exponents per row against the limit and lists what is out of reach; swept over the zoo, the corpus and 40 fuzz graphs
  (`docs/research/tp_reference_report.md`). Fixed from it: feature_reduce's limit and per-dim LLN / CLT sums, W(Wᵀc)
  coherence, untrained parameters held at init (dead normalised top-1 routers, softmax-cancelled key biases), onset's
  step forward (zero-init parameters at zero), per-row norm eps crossovers held by the limit, built parts stopping at
  fixed-size tensors, the rank-regime and RoPE / regroup / no-rule refusals; open rows (nondegeneracy, bound,
  crossover) are listed, never agreement.
- **Coupled widths measured (task 94, 2026-11-07).** Independent / registered / coupled designs on gates 1a.1 and
  2.1 (`experiments/coupled_widths.py`, `coupled_optimum.py`, `coupling_stats.py`, `nested_init.py`); findings
  2026-11-07. No gate, count or engine code changed.
- **Engine speed (task 89, 2026-11-07).** Byte-identical results. Each solution evaluated once per derivation,
  one-shot LPs on a shared `Highs`, bounded rule memos; diverging sweeps stop at a proved constant growth and report its
  rate. DeepSeek SP 60 s (master: killed at 10 GB); fast tier −3 %. Entry-point scripts import their own checkout.
- **P1.7 γ rerun (task 93, 2026-11-07).** `experiments/duration_gamma.py` (median-curve optimum, joint seed bootstrap,
  jackknife, bend test, operating-point power) and `duration_gamma_probes.py` (edge ratio, q): γ ≈ 0.33 does not
  exclude the weak-force ½, and neither p23 explanation is excluded (findings 2026-11-07). SDE lr rules state
  `sde.OPTIMUM_TRANSFER`.
- **Reach R1 (task 80, 2026-11-06).** Elementwise `exp` (on a stated range or a sub-Gaussian input, both cited), `abs`,
  `leaky_relu`, `sqrt` on a derived floor, integer powers; act claims name every executed op (audit L-1..L-3, L-5, L-7).
  `roll`, new `scan` primitive, channel gain / stack / zero tables / size-1 broadcasts, einsum as one matmul,
  fixed-fraction feature pads, runtime-extent pads and slices, `nn.Softmax`; in-place writes another node reads and one
  coordinate of a width-scaling axis are refused. Trace, conformance open (findings 2026-11-07): in-batch scores
  (`IN_BATCH_SCORES`), Swin window partition / patch merging, fixed-index maps and GAT.
- **Route flips (task 86, 2026-11-06).** The route's change adds the re-selection part (claims.ROUTE_FLIP, Lean,
  over #131's executed-route claims) at the margin law's β (`Assumptions.route_margin_exponent`), an upper reading;
  measured passes read it held; a stream it makes converge geometrically is refused, and every reader of an unsettled
  evaluation is refused with its reasons (`Derivation.unsettled`, `solve.Unsettled`); a
  normalised one-member route's router has an identically zero gradient, locally only (`LOCAL`), so is not
  stepped (`Derivation.unstepped`).
- **GA2 L-2b (2026-11-06).** Witness rows and the solver's forward classification cite ATTAINS keys by dataflow through
  one symbolic attribution (`attainment.Symbolic`); uncited rows 3202 -> 0.
- **GA2 L-1b (2026-11-06).** Softplus' delta / backward claims state the executed ops: Lipschitz bound plus the
  threshold's 2e-9 jump, rare-straddle hypothesis (in expectation) for [dx], `Ops.softplusVjp` / `sqrtSoftplusVjp`,
  Lean forward / delta / backward links; ms(softplus x) bound proved once, read by AbsInt.
- **GA2 L-2 / L-3 / L-5 (2026-11-06).** Attainment rows no longer borrow other roles' entries; relu6, gelu_tanh,
  hardswish and sin forward cite new lower-moment claims (`Proofs/ActLower/Moments`) read by AbsInt. Pre-norm relu6 /
  hardswish / hardsigmoid networks now derive; gelu_tanh before a norm no longer states `attained divisors`.
- **GA2 L-6 / L-7 / L-8 (2026-11-06).** One reader scan shared by the "Read by" lines and the formalization map; a
  resolver test for `used_by` references; stale sweep-cap and claim prose fixed.
- **GA2 L-1 (2026-11-06).** Every claim the act rule reads states each routed activation's executed op (12 backward /
  Lipschitz conjuncts, relu6 / hardswish forward, `Ops.boundedDecay`, `Ops.softplus`).
- **Sinkhorn's column sensitivity proved (task 83, 2026-11-06).** gpt-6-pro's p19, in Lean on `Ops.sinkhorn`: the
  column sums' logit gradient is ≤ ε C ρ^(K−1) in ℓ1, C and ρ < 1 independent of n and K.
  claims.SINKHORN_COLUMN_SENSITIVITY closes the copy rule's fixed-count hypothesis (bounded logits remain stated).
- **Gate 1a.1 mix law and calibrated conformance (task 78, 2026-11-06).** Tied and gain-1-cycle rows
  (`Reach.tied` / `mixed`, `crossover.PATH_MIX`) are fitted as RMS² in the dropped-term ratio to the highest order the
  widths identify, their lack-of-fit F tested at a stated remainder bound (`coord.mix_remainder`). Module conformance
  is gated by `validate.gate` with a χ²-powered count; 0.05 bounds wrong rejections of one family, floors counted. The
  count powers the F against n^-0.3; it is pending the user's choice of option. coord.py resumes a killed run.
- **Calibrated transfer verdicts (task 84, 2026-11-06).** The range rules (more seeds passed more easily; gate 2.1's
  range / slope thresholds) are replaced by `experiments/verdicts.py`: paired non-inferiority / TOST at Δ = κ_lcb h²/8
  (κ's bound from sequential P seeds, per-seed second differences), power-ruled counts behind an `ACCEPT_SEEDS` stop,
  compared seeds 2..n + 1 (the chooser seed never enters), and a weighted TOST on the drift slope within h/(2D); release
  gates 2.1-2.4, exploratory step 5, hf_transfer and the HDiT bundle. Calibrated on CPU (`experiments/paired_power.py`,
  `optimum_power.py`), also under per-seed tilt and heteroscedastic noise.
- **mHC depth against p21 (task 87, 2026-11-06).** Rules agree; depth-transferred Sinkhorn ε reads as ε = 0 (SGD
  mixer lr L, Adam ε L^-1); Sinkhorn leakage and stream consensus stated.
- **Generality audit group 4 (task 91, 2026-11-06).** GA2-P-2: the delta rule's memory is one structural rule,
  min(sequence, decay horizon, erasure horizon ~ dk); a growing memory on an erasing scan is refused (fails
  conformance). GA2-P-7: its init moments are exact under a stated law, erasure included, refusing a geometrically
  growing state instead of capping the decay.
- **Generality audit 2 (task 88, 2026-11-06).** Eight areas audited for what is hardcoded, narrower than its theory
  or resting on an avoidable assumption; ranked in `research/generality_audit.md`, with strict xfails
  (`tests/test_generality_audit_*.py`) for every reproducible rank 1–2 item.
  Decided (S-5): in the unit gauge every stored tensor is Θ(1) at all times; a weight with no init scale takes its
  multiplier from its trained scale (audit group 9 implements it).
- **Accumulated covariance α and fixed-β certificates (task 79 items 2 and 4, 2026-11-06).** At the weak force
  `sde.schedule` reads α off the readout's executed filter evaluated at symbolic betas (`symbolic_betas`; lr =
  (B/D)^((1+α)/2) for sign); fixed Lion, sign, unit-line `Dual`, exact-polar Muon and intermediate clocks derive under
  a stated certificate; the quintic stays Undetermined.
- **Monotone orthogonaliser option (task 79 item 5, 2026-11-06).** `Orthogonal(orthogonaliser=...)`: the shipped quintic
  (not monotone, witness) or the exact polar factor (monotone); every Muon hook and the TP limit read it.
- **Per-state grade records (task 79 item 1, 2026-11-06).** `output_homogeneity` / `damping_homogeneity` replaced by
  each transform's step and damped quantities over its states (`grades.py`); `sde` derives its moment split and the
  dominant-eps reading from them, Newton-Schulz recorded literally.
- **Beta clocks (task 79 item 3, 2026-11-06).** A declared clock's gap order in D/B (`GapOrder`: fixed, fast, slow,
  beyond, off horizon) is reported beside the declared memory class; a gap growing along the run is rejected, and a
  clock outlasting the run is refused only on an uncorrected running second moment. The rendering stays linear in
  1 - beta, a stated convention (claim `sde_beta_clock`: -log beta within 1/beta of 1 - beta; findings 2026-11-06).
- **DeepSeek's stream rows diagnosed (task 75, 2026-11-06).** A raised crossover probe lifting a gain-1 cycle is
  hopped from the derived fixed point and records its growth per hop (`crossover.CYCLE_RATE`, a labelled convention);
  the row's law is a mixture of powers with weights not derived, so gate 1a.1 reads it undetermined. Copy deviations
  that run out of sweeps unsettle the derivation (they capped silently). `coord.py --skip-conformance` for CPU checks.
- **Integration train 11 (2026-11-05, task 74): #111, #110, #113, #114, #115.** One slope estimator (#113's `fit`;
  train 10's `_slope_se` gone), #111's crossed rows and step filter on train 10's derived crossover reach, gate 1a.1's
  conformance on the mean per-seed slope (PROTOCOL 2026-11-05), MoE deviations re-measured under held
  selections, the fuzzer on validate's statistics (band 0.23), and a shared beta over two tails refused when built.
  Far-seed trimming and the full-mean tier removed: under held selections they cut nothing (findings 2026-11-06).
- **Task 68 review fixes (2026-11-05).** Operand spelling no longer decides rules: an exact-exchange tie is split at
  its midpoint, any other walk-decided tie stated as a selection. `parameterize` refuses a derivation whose row-block
  steps are not its optimizer's. A previous-solve fixed point and capped proof searches are stated per result.
  Slope tests use Student-t bands with run-time detector power ≥ 0.99; BatchNorm's finite-width miss is the derived
  W₀dh term. Refused placement re-derivations are `unchecked`; tied-use choices are capped. An automorphic tie no
  rescaling relates takes the symmetric point (`Graph.automorphic`, `Primitive.exchangeable_inputs`); remaining
  selections reach each rule's `assumes`; exhausted probes are stated unchecked; placement amounts are pinned.
- **Probe's suspect rules (task 68, 2026-11-04).** `parts`: a fused slice below its maximum is `NotMaximal`; row-block
  shares per transform (`calculus.RowBlocks`), eps at the smallest slice. `DeltaRule.rescaling`, its trained
  contraction, key step and enforced erasure reads; forward divisors read negatively held at their terms. Value-mapped
  parameters pinned (`Graph.fixed_inits`). Lint reports fixed-multiplier placements (`rescaling.placements`).
  Derivations follow `Graph.canonical_ops` (exact op-order invariance). `batch-coupled statistics` stated.
  `module_conformance` holds BatchNorm's mode and lists lowering internals; (B, F) feature slices execute; minimal
  conflicts learn cores. `tests/slope_null.py` Frontier replica issue pins are generated from the graph (mHC
  projections); split copies keep parameter and tensor names apart (findings 2026-11-04).
- **Generality audit item 2, overstated or silent (2026-11-04).** `EngineOptimizer` requires eps on damped,
  non-tangent groups; `step_constants(betas=)` records them in `stated`; `group_constants` lost `rms` / `greedy`;
  the frontend reads every traced power law from a third build per width axis (refuses clamps; gap and depth stated);
  soundness x* tied to `derive_for` at k ≤ 8; conformance gated at a named allowance plus k·se (registered 0.05, power
  rule), one-sided where the derivation marks a bound (`bounds.py`) or a `Deviation` is declared (seen in some run); the
  hf_transfer provenance keeps torch's PEP 440 local label. Follow-up: far seeds trimmed only under a stated
  re-selection mechanism (MoE powered at 37-49 seeds), its full mean gated in the slow tier with the routed cases'
  full runs (a fast route experts / Muon run stays); Adam-mini's one-use block step in closed form (an engine fix).
- **SCG batch rules against the engine (task 73, 2026-11-05).** Source-anchored entries for arXiv 2603.21191 and
  2503.12645; `SCG_BATCH` records and the reader's family compared with `schedule` per transform and memory class;
  `docs/research/scg_batch.md` classifies each mismatch; `experiments/fuzz/clocks.py` measures the momentum clock on
  frozen quadratics (findings 2026-11-05). Fixed: slow `Orthogonal` / `Dual` execute and declare the emitted β1
  (`Dual` gains `memory_class`), so slow Muon and slow `Dual` derive.
- **Theory fuzzer (2026-11-04, task 69).** `experiments/fuzz/`: random graphs over every primitive kind and random
  optimizer chains, measured against the derivation and the TP limit with a calibrated gate (band 0.20; held-out 0/20
  conformance runs, 0/11 kinds fire; planted mutants recovered 168/171 at ±1/2, 153/171 at ±1/4), ddmin shrinking.
  Fixed `validate`'s dropout-mask redraw across the step; added dropout's conformance case. Findings and math
  questions in `docs/research/fuzz_report.md`; follow-ups in todo.
- **The local AbsInt obligations (task 72, 2026-11-05).** All 35 local queue entries proved in Lean or corrected
  (findings 2026-11-05 "Task 72"); 49 obligations stated and proved, incl. softmax (fixed keys, row-stochastic law)
  and n-part concat with a law; `Node.missingFact`; softplus family in `Ops`; composed witnesses on Mlp2, CatNorm,
  an Attn prefix and a parallel block (mul, gain, rope, expand).
- **Law and sources in the AbsInt certificate (task 71, 2026-11-05).** Certificates carry an entry fourth moment, a
  Gaussian-scale-mixture ratio, entry measurability and source sets, propagated by per-kind rules; own draws come
  from a table generated from the primitives, must be fresh, and are checked against the engine's lineage on the
  derivation grid. 10 of 13 Lean obligations (and the upper part of an eleventh) and 35 of 96 open ones are local;
  the composed init witness needs no global law proof (tanh's lower constant 1/11258 from propagation).
- **One `rank="auto"` rule (2026-11-04, task 64).** Every rank-reading transform (Orthogonal, Dual, Kronecker,
  Rotated, Balanced, SignOrthogonal, wrappers, grafts) reads r = min(R_base, b_in, b_out) at the base counts
  (`calculus.read_rank`): R the summed use count, capped by the distinct inputs of a position-wise function of lookup
  inputs (`input_set`, `Primitive.position_map`). Where r stops growing with the fans is a `Derivation.crossovers` entry
  (`Crossover.holds` "below"/"above"; the release gate reports rows past it undetermined). "auto" refuses unknown base
  counts, blocks and joint-ray ties; defaults are "full" (NorMuon / AdaMuon presets too); `USES_RANK` is gone; routed
  members read their k/N share of R (one share function for every count); past step one R carries the derived lag lift
  (`LAG_LIFT`); conformance declares its measured counts and reports rows past a crossover undetermined; position
  tables, positions concats and constants cap R too. The reading derives the base regime exactly (`ExactRank`, not
  re-minned with the fans; the Lean rule model carries `RankSetting.cap | exact`, `updateGains_flat_exact_sound`);
  the lag lift is an interval [min(1, inf L_t), sup L_t]; unknown lifts and drifting caps report unknown crossovers. Measured on Muon / Dual / Shampoo /
  SOAP, dense and fixed-vocab, both sides (`tests/test_rank_regime_measured.py`). Grafts need no Θ(1) stable rank (Qiu
  et al.'s graft lr recorded at rank one, inside its premise).
- **Test runtime, part 2 (task 66, 2026-11-05).** Byte-identical engine and goldens. Rule memo across the held
  retry, value-keyed rows and assumptions; cheaper `tp` limit runs; Lipschitz symbol memo; batched, hashed-seed
  first-step signal pools; corpus build started at session start with its files scheduled last; pruned backward in
  the precision tests (peak 7.3 → 1.7 GB: master's full suite OOMs a 14 GB box there); lazy `tensor_engine/__init__`
  and `pytest --changed-since REF`; shared builds declared by fixture. #87 had fixed the fast tier's corpus stall
  (every corpus reader is `slow`); in the full suite the first reader still waited for the build.
- **Composition theorem, an abstract interpreter (task 70, 2026-11-04).** Certificates (exponent, explicit
  constants, threshold, stated assumptions, or UNKNOWN) over the generated rules; one induction proves the composed
  init derivation and t steps sound given per-kind obligations, exponents `propagate`'s and (for graphs without
  stream-role ops) the sweep's. 13 Lean obligations, all proved, among them the aligned-gain step (any update upper;
  SGD's update shape δ x0ᵀ two-sided for inputs of bounded kurtosis, no almost-sure condition) and position_reduce
  under its stated assumption; nondegenerate init (tanh on a random hidden layer) and step witnesses (a random relu
  input, a chained change); 92
  open obligations in prose (the queue).
- **Task 37: routed members' own changes add as √k (2026-10-31; ported into the rule language, train 10).** A routed
  matrix use's change splits by channel (`linear.SPLIT_DELTA`); `Route.delta` (rule language, Lean generated) sums
  member-private values' local change as uncorrelated and, at the init reading, the weights' change by
  claims.ROUTE_WEIGHTS_SPLIT (along the output gradient aligned and D^-1/2, off it √k), whose granularity crossover
  `Derivation.crossovers` records; the finite-size factors it reads at 1 are `Derivation.rises`. The granularity tests
  check the declared law, no pinned deviation (findings 2026-10-31).
- **Task 34: module conformance on both release models (2026-10-30, landed in train 10).** `module_conformance`
  measures every quantity of the release Llama and DeepSeek (P0.10.2 below), and `gradient_scale` re-reads the shipped
  scales (`solve.evaluate_resolved`; it re-solved a new parameterization, `Infeasible` on DeepSeek). Gate 1a.1 gates
  it on both models (PROTOCOL change log 2026-10-30; results in findings 2026-10-30).
- **Particle-noise test powered (2026-11-04).** `compare(robust=K)` tests only the rows read larger than the
  engine's order, on K full-count and 2K quarter-count replicas (Welch's t, `nulltest.particle_t`), Bonferroni over
  that family; a called row keeps its verdict after the "noise" prefix. Dropout residue: 56/60 called; level at the
  boundary row 6/120 at nominal 0.05 (findings 2026-11-04). Agreements are not tested.
- **lr53-t2x: two-step order-one displacement, unconditional (2026-11-03).** `limitingOutput_two_step` identifies the
  T = 2 limit with the closed law f₂; `tanh_two_step_order_one_displacement` gives the displaced root ρ ∈ (7/5, 7/4),
  ρ − 1/K > 3/25, and excludes J ∋ 1/K from S₂ and from executed argmins, from `TwoStepBounds`, checked in Lean
  (`two_step_bounds`, TwoStepCert library). `Claim.library` builds a claim's proof in a non-default Lake library.
- **Gate 1a.1's logit-change miss explained (2026-11-03).** Finite-width terms the derivation drops (Adam's sign
  law over the uses per step, the head's propagation split over the vocabulary) are `Derivation.crossovers`; violated
  rule requirements are `Derivation.unsound`; gate 1a.1 reads both (findings 2026-11-03). Crossover rows' low side:
  the declared two-term law fits the seeds and keeps its leading coefficient significantly positive (2026-11-04); SP's unsound rows
  reported, not failed. Seed counts from a registered power rule on a pilot chained before the gate (CPU check: Llama 3, DeepSeek 8).
- **JUPITER harness submit-ready (2026-11-03, task 23).** Atomic DCP checkpoints (model + optimizer, DDP and FSDP2 one
  path), the log cut back to its checkpoint on resume, a requeue cap, a login-node preflight (aarch64 binaries,
  shadowed torch, paths, disk, offline inputs), resumable download incl. the GPT-2 reference, gate 2.2 wired, a CPU
  dry run of every stage, engine `lint()` recorded, a guard against rule fields AdamW would drop, gate 1a.1 against the
  engine's exponents for every arm, and a per-stage checklist with GPU-hours.
- **Integration train 9 (2026-11-03).** #94 (Adam uniform in time), #90, #97, #93 (lr transfer), #95, #98, #96,
  #101, #102 (VarDim pseudo-Lipschitz) landed together, merged on train 7's real history: stacks adapted to train 7's
  helpers and renames, declarations train 7 dropped restored only where #90 uses them, one copy of shared helpers.
- **p7c round D: real-ratio master theorem for pseudo-Lipschitz programs and tests (2026-11-03).**
  `netsor_master_vardim_real_pl` (`claims/vardim_pl.py`): moment-free programs, pseudo-Lipschitz φ and tests of any
  degree, real ratios, in probability and every Lʳ (r ∈ ℕ≥1), continuity in ρ; by truncation (`truncation_l1`) and law
  stability (`vardim_pl_law_stability`). SwiGLU/GEGLU witnesses with Wᵀ reuse at (√2, 1), non-degenerate
  (`pl_master_witnesses`). `LimitModel` from base sizes on these graphs matches the claim's evaluator; wrong ratios are
  rejected. Open: moment feedback with uniform moments, initial arrays.
- **Precision theory (task 16, 2026-10-27).** `formats.py` (fp32, bf16, fp16, E4M3, E5M2 spec constants; MX block
  scaling) and `precision/`: `stagnation` (exact round-to-nearest stall law, stalled-fraction crossings under a stated
  step law, sure-stall bounds, fixes: fp32 master, Kahan, stochastic rounding), `rounding` (SR law, SR vs batch
  diffusion, accumulation under an lr schedule), `range` (stored-tensor exponents per gauge and regime, format windows,
  fp16 loss-scale windows, fixed-scale fp8 drift, MX), `accumulation` (`Primitive.accumulations`; u sqrt(K), u K and
  round-to-nearest swamping). New claims `sde_filtered_noise` (Lean: the EMA's squared-weight bounds; the dominance
  pick stated), `sde_step_diffusion` (Lean: the DC gain), `sde_filter_partial_sum` (Lean: the partial-sum gain within
  2 max(a, c) / min(a, c); a factor 2 for a = c), `sde_step_rms` (an exp-composition identity); SGD's batch /
  duration lr and decay fixed (heavy-ball gain). CPU validation in `experiments/precision_*.py` (3 seeds); paper notes
  Higham-Mary, Connolly-Higham-Mary, MX. In `lint(..., precision=Precision(...))` as base-free findings
  (stagnation, range, accumulation, rounding; unchecked where an analysis cannot run). Every primitive but sinkhorn
  declares its sums (lookup rows by the encoding's id law, routed members by their support, the normalised stream's
  1/c^2 memory); the stall law and the SR variance are Lean-checked claims (`round_nearest_stall`,
  `stochastic_rounding_variance`) the code reads; piecewise scales are read per axis; `experiments/precision_lint.py`
  checks lint's stagnation and range sets on executed bf16 / fp16 training (findings 2026-10-30).
- **Suite speed (2026-11-03, task 52).** Engine output byte-identical. Shifted-equivalent desiderata split once per group
  (Lean `shiftedOk`); the rulecheck corpus built once per run on every core (`tests/disk_cache.py`); LP, row, quadrature
  and rule memos within a derive; `lean_decl_deps` by hash table; `--replicas reduced` for task PRs; the attention-mask
  statistics recalibrated (findings 2026-11-02); `tools/lean_cache.py` shares master Lean builds.
- **`step_correlation` (2026-11-03).** Lag correlations of executed steps on Gaussian gradients, for the weight-decay
  equilibrium and the post-filter β-clock checks.
- **Generality audit GA-1, GA-2 (2026-11-03).** A traced parameter's init law is read from two seeded builds; only
  zero-mean draws are redrawn, others keep the module's tensor rescaled to the rule's RMS (`init_law.base_law`, both
  stated). Shampoo / SOAP read the gradient rank from `ParamGeometry.uses` (`rank="auto"`); a fixed count states
  `full_rank_gradient`, `rank="one"` states `rank_one_gradient`; checked against the executed preconditioners.
- **Tied heads' init moment and unit scaling (2026-11-03).** A use reading its weight's own rows (`own_rows`) gets
  `claims.LINEAR_INIT_COHERENT`'s mean square in `predicted_rms` and a base-shape unit constant; one `own_gains` rule per
  primitive serves exponents and coefficients, refusing without an exact rule (findings 2026-11-03).
- **Averages of meeting operands over a growing count are coherent (2026-11-03).** Attention (MLA's fixed kv latent
  included), pool, delta rule and a zero-query depth read derive the coherent exponent (now an averaged count of `Assumptions.init_coherent`,
  `COHERENT_AVERAGE` stated); their constants refuse (findings 2026-11-03).
- **Depth-tied `hyper_residual` (2026-11-02).** Writes read as one vector (`Assumptions.depth_tied`) take the
  coherent depth bound (claims.HYPER_DEPTH_SUM_COHERENT, proved on the executed `Ops.hyperUpdate` recursion):
  writes bypassing the stream are rejected at L^-1/2; lint reads their init depth sum.
- **Attention query counts (2026-11-02).** The keys' and values' gradients read the queries that see each key
  (`attrs["queries"]`, carried by `KeyRestriction` through `hidden_after` ops: a window's min(w, Q), block causality's
  Q, top-k's routed max(1, Q k / K) under balanced exposure) and gate their regimes on it; a contraction sums over the
  union of its gradient readers' pairs (`base.read_pairs`); the frontend records the traced mask's. The five
  fixed-sequence zoo graphs no longer state them (103 parameters before).
- **Train 5b merges train 6 (2026-11-02).** Train 6's `coherence_sign` and `netsor` hooks sit beside this train's (new
  primitives keep the conservative defaults); its optimizer callers pass betas per group. A matrix tied across depth
  makes `predicted_rms` refuse the stream's residual sum, so `min_widths` reports a structural refusal first, else that
  no init RMS is predicted (`GraphModel.unpredicted`).
- **A route reads operands given their shared input (2026-11-02).** Maps of one fixed-size input are stated
  (`GIVEN_INPUT`), not refused; over a growing count a delta rule's, attention's or pool's read of them refuses (findings
  2026-11-02 'Weighted reads'); over a fixed count they are stated. A deterministic operand meets nothing at init.
- **Train 5b merges master: train 5a and the speed bundle (2026-11-02).** One visible-key mechanism (`KeyRestriction`,
  `softmax.noted_visibility`); lint's `seeded` sits after `lazy`, a dead slice's cancellation states its rounding
  residue under the optimizer; `onset.zero_params` reads `provenance.zero_params`; rules schema 14.
- **A softmax router's starvation from its gradient's support (2026-11-02).** `route.carried_selections` keeps a selection
  through an op the loss is invariant to (`Primitive.local_along`): raw top-k weights leave the router dense (findings
  2026-11-02).
- **Adam uniform in time (2026-11-02, p8).** The executed μP tanh net under the engine's Adam (bias correction, μP ε)
  converges to its fixed-time width limit uniformly over all steps for |y| ≤ Y, 0 < η ≤ η₀(ε, β₁, Y)
  (`adam_uniform_in_time`, `Proofs/UniformInTime/Adam/`). Qualitative: η₀ ≈ 2⁻⁵³¹³ at ε = Y = 1, β₁ = 0.9, init
  event bound below 1 only for n ≳ 2⁷³.
- **Integration train 7 (2026-11-02).** #76, #89 (CLT), #77, #81 (block depth two), #78, #79, #86, #88 (VarDim real
  ratios), #83, #92 with its base `cl-astra-53` (lr transfer) landed together: stacks adapted to train 6's Programs API,
  one copy of the helpers they shared or re-proved, astra-53's dead code and dominated headlines removed, the SP
  selection contrast states its selectors are the least / greatest measurable argmins (finding vs `thm:std-noHP`).
- **LR transfer: order-one transfer at every horizon (2026-11-02).** `tanh_lr_transfer_order_one_every_horizon`: η*
  is the unique T = 1 optimum and persists as a zero-loss optimum at every T ≥ 1, set transfer on [1/4, 5],
  S_T ≠ {1/K} (`frozen_kernel_optimum`); measurable selector at every horizon. The one-step window widened from [1, 5]
  to [1/4, 5] (three certificate slabs on [1/4, 1], +124 cells).
- **LR transfer: argmin sets, crossings, non-collapse (2026-11-02).** Claims `tanh_argmin_set_transfer` (no
  uniqueness, every T, t ≤ T), `tanh_crossing_zero_stability` (endpoint convergence suffices),
  `tanh_horizon_noncollapse` (slope tyK at η = 0 at every horizon, from a finite-width η^{3/2} expansion on an init
  event of probability ≥ 1/2 plus prefix consistency of the limit), `tanh_one_step_noncollapse` (optimum 1/K ± O(|y|)).
- **LR transfer: order-one instance (2026-11-02).** `tanh_one_step_lr_transfer_order_one` (LrTransfer): one-step transfer at
  y = 1 on [1, 5] ∋ 1/K (widened to [1/4, 5] by #97), η* ∈ (3, 5), selectors O_P(n^(−1/3)), from p4b's monotonicity criterion and an exact dyadic
  certificate (`Instance/Window/`, `tools/order_one_cert/`).
- **SP tanh smallest-argmin rate (2026-11-02).** `sp_tanh_min_argmin_rate`, `sp_tanh_no_uniform_transfer` (area
  LrTransfer, `LearningRateTransfer/SPTanh/`): p6 §3/§11 at every fixed T by high-probability events;
  `test_learning_rate_transfer_sp_tanh.py` ties GenX's SP step to the engine's `mlp` graph and hidden init.
- **TP limit at real base sizes (2026-11-02).** A growing dim's base size may be any positive real, so `LimitModel` runs
  irrational ratios; transposed-then-forward reuse (`shared=`) already worked (`tests/test_tp_transpose_reuse.py`).
- **Task 56 real ratios, degree-1 tests and moment feedback (2026-11-02).** `netsor_master_vardim_real_deg1_test`:
  degree-1 pseudo-Lipschitz tests (energy x², cross moments) at real ratios, continuity in ρ included;
  `netsor_plus_master_vardim_real_pl`: pseudo-Lipschitz moment feedback by freezing, no rank hypothesis, with a
  mean-square witness; class members proved (mean square, centred square, RMSNorm/LayerNorm with ε > 0, (1+μ)u:
  `inputFeedback_*`, `momentFeedback_*`). `LimitModel` energies and a cross moment match the claim at
  ρ = (√2, 1) and (1, 1); wrong ratios are rejected.
- **p7c round A: Gaussian Lipschitz moment lemmas (2026-11-02).** Under Mathlib's `stdGaussian E` (any
  finite-dimensional real inner product space, dimension-free constants): Var f ≤ K² for K-Lipschitz f, ‖f − Ef‖_q ≤
  (q/2)K for even q, the restricted-event bound ‖1_S(f − E[f|S])‖_q ≤ (q/2 + P(S)^(-1/2))K for f Lipschitz on S
  only (round C's form), and the attaining witness K⟨e, x⟩ (`claims/vardim_poincare.py`). No engine rule reads them.
- **p7c round C: width-uniform moments for pseudo-Lipschitz programs (2026-11-02).** `uniform_moments_pl`
  (`claims/vardim_pl.py`): for moment-free programs on the shipped evaluator with f_k pseudo-Lipschitz of degree p
  (products such as SiLU(a)·b), arbitrary reuse and transposes, every instruction's empirical q-th moment is bounded
  uniformly over class sizes in [ν, Rν], every q. Clipping induction: Lipschitz stage (Poincaré on the operator event
  + complement), defect from earlier instructions' moments only, layer cake at K = t^(1/2a). Witnesses: a SwiGLU-type
  program with Wᵀ reuse and AᵀReLU(A·1). #96's deterministic hypotheses are discharged for the evaluator.
- **Pseudo-Lipschitz uniform-moment building blocks (2026-11-02).** Claim area `VardimUniform`: operator-event constants
  K_* and Gaussian tail moments for the shipped `operatorEvent`, the complement-of-event moment bound, energy
  polynomials, and the swap mean bound (equivariance + ξ-Lipschitz) with a hand-built AᵀAξ instance and the executed
  evaluator's ξ-free case. Research infrastructure; no rule consumes it.
- **Task 55, history and singular kernels (2026-11-02).** `netsor_clt` (history statistics of used-once NETSOR
  programs, via `conditional_lyapunov_clt`), singular Gram kernels for C² maps (heat equation along the PSD cone); the
  single-input stack is now the k = 1 case. Checked against the executed residual stack.
- **Task 55, Gram CLT (2026-11-02).** Multi-input Gram fluctuations of layered programs jointly with the next layer's
  statistics (`layered_gram_statistic_joint_clt`; MLP instance `mlp_gram_statistic_joint_clt`), from the Gaussian density,
  the covariance gradient of a Gaussian mean and a vector delta method. Checked against the executed two-input MLP.
- **Task 53 instance (2026-11-01).** `tanh_one_step_lr_transfer` (area LrTransfer): unconditional one-step lr
  transfer for the executed Gaussian tanh MLP at y = 1/512, instantiating `tanh_argmin_transfer`;
  `test_learning_rate_transfer_instance.py` checks the engine's μP SGD rules execute that network.
- **Task 56 real-ratio limit (2026-11-01).** Engine programs at real width ratios n_c(m)/m → ρ_c > 0: for Lipschitz
  moment-free programs and Lipschitz tests the class average converges to E ψ(Z_ρ) under the real-ratio Z_VarDim
  recursion (`netsor_master_vardim_real_deg1_test`, claim `cdc_master_real_ratios`): the limit exists via the exact
  `VardimReal.execute` ↔ `Blocks.bvars` bridge, commensurate limits equal the recursion at their profiles, and
  ρ ↦ E ψ(Z_ρ) is continuous through rank changes. The Lean witness limit (`tanh_real_ratio_limit`) is proved positive
  and ratio-dependent. The engine test runs the three-instruction program as an engine graph through `LimitModel` at
  base sizes (√2, 1) and (1, 1) against a Python transcription of the claim's recursion at each ratio, both classes.
- **Task 54 round 4: symmetric block-depth-two separation (2026-11-01).** The α=½ true first-order
  term `|halfSecondLinear|` is ≥2⁻¹⁴c₀²η₀ with probability →1 on the matched n=L⁴ family, so the α=½ relative gap →0;
  `secondSGD_depth_scale_separation` now compares relative gaps on both sides.
- **Task 55 round 4 (2026-11-01).** One depth-l joint energy/next-statistic CLT (`layered_joint_energy_statistic_clt`;
  the two-layer theorem is its l = 1 instance) replaces the TwoStage / TwoLayer* stacks. Claim evaluators for the
  layered recursions, checked against the executed `GraphModel`'s seed variances and cross covariance.
- **Integration train 6 (2026-11-01).** #51, #62–#69 landed together (Lean TP part 2, a.s., universality, transformer under Adam, joint depth ray, rates and min_width, engine soundness, Adam SDE); one rate layer (explicit-constant rates bridge into the rate ideals), keeps_sign decided per transform over train 4's calculus.
- **Lean statement audit (2026-11-01, task 58).** 27 must-fix / 12 should-fix adjudicated against the code: 9 already
  covered, 3 false positives, 3 moot (#58), the rest fixed. The engine now states the premise behind each upper bound
  it reads as attained (gradient-free steps, delta-rule write/erasure paths, centred pooled values, head-averaged scores,
  decay equilibrium, first-step coherence ratios). New Lean: Muon / learned-gain α = ½ under HDEPTH on the prop channel,
  nonzero Muon and HDEPTH witnesses, L2 = RMS training, the composed Newton–Schulz divided difference, Lipschitz for
  every routed activation, Adafactor's factored homogeneity; stated product change moments and the moving-beta step
  bound.
- **Task 29 (2026-10-30/11-03): every rule in the rule language, four-channel Lean model.** 42 of 42 kinds. `rulelang`
  gained variable-arity ops (`Each` / `Item`), copy-axis reads (`Deviation`, `OnCopies`, `FixedSums`), `Acting` with an
  input as its map, `EffectiveCount`, `Prune`, claim-coefficient `Scale`; `Primitive.issues` carries graph-only
  diagnostics; an average read coherent is `Flag("coherent_average")`. Lean carries prop and prop_grown separately
  (`rules.acting_routes`); the differential test compares all four channels. The stream's init-map part at alpha = 1 is bounded for Adam and Muon (`prenorm_stream_init_part_one`)
  only for histories independent of the blocks' last init matrices: not a theorem about gradient training.
- **Long training, task 57 (2026-11-01, #80).** The executed μP tanh net's width limit (one input, SGD) holds
  uniformly in time (small targets; order-one targets at η ≤ 2⁻⁹⁶⁰) and its first step moves features order one;
  claims area `UniformInTime`.
- **Speed bundle (2026-11-01, task 49).** #46 and #60 on trains 4 and 5a, engine output byte-identical to master's
  at each (both behaviour dumps; 19 frontier and 130 zoo derivations under 26 optimizers). `Claim.restricted` is
  cached by identity; `rule_memo` records every context call it replays and `_built` hits replay their logs; no memo
  replays inside a `regimes_read`. Files above 2 GB share one xdist scope, units go out longest first: `-n 4` with Lean
  fits a 14 GB cgroup (1:20 h; master hung after an OOM); `--expect-failure` refreshes the time table.
- **Task 48: HDiT with independent stage widths and depths (2026-11-02).** `solve`: crossed fans' inits solved on joint
  rays, and zero-init writes into a stream after a readout bounded at the start's trained scale; every held rule stated
  (findings 2026-10-31, 2026-11-02). A four-axis CPU coordinate check, a crossover analysis, a pre-registered four-axis
  CPU transfer (702 runs; findings 2026-11-01) and a JUPITER bundle (`experiments/hdit_jupiter/`, not run).
- **Task 43: engine soundness (2026-11-01; findings too).** "derive() returns the maximal-update parametrization" is
  false pointwise; stated lexicographically over the executed network (`Soundness/Statement`), adversarially reviewed
  (three false drafts fixed: odd φ, `derivNull`, no raw probes). Proved at every depth (`stage1_all : Stage1`): the
  bias-free MLP, strictly increasing C¹ φ, odd or one-signed, one step of normalised SGD or Adam: x* is
  executed-maximal and the lexicographic maximum. Also: exact init facts, `hyp_arctan`, `hyp_softplus`, and
  `shipped_xstar` (the shipped lr and ε at x*: every probe O_P(1), every action Θ_P(1); the lexicographic claim does
  not transfer to shipped coordinates). Tied to
  `derive_for` (`test_claims_soundness.py`), which states `Coherence k` per readout (`readout coherence`): at every
  constant when the path keeps each term's sign, else generic constants with the reason (`test_readout_coherence.py`).
- **Task 46: finite-width rates and the minimum width (2026-10-31/11-01; findings too).** Non-asymptotic NETSOR⊤+
  master theorem (`netsor_master_rate`, exponent-only constants) with the T-step SGD MLP rate and witnesses; usable
  constants by an executed-to-limit coupling: `used_once_init_rate`, `residual_init_window`,
  `mlp_init_rate_homogeneous`, `first_layer_rate`, window lemmas. Engine: `min_width.min_widths` reports per parameter
  × coefficient the least proved width (chains, residual MLPs at init) or `Undetermined` with its reason.
- **Task 45: the joint width–depth ray (2026-10-31; findings too).** New area `DepthRay`: the engine's SGD depth
  exponents; α = 1 T-step SGD (ρ form, decay) and AdamW upper bounds on executed stacks, uniform in n and L (exponents
  only), with the depth-averaged operator-norm event; step-1 lower bounds given alignment; α = 1 init limit; α = ½
  init joint limit and init backward bound; the depth-coherence predicate `PrefixSlack` and its martingale routes;
  nGPT α = 1 transport (exponents only); the α = 1 one-step trained limit on joint rays (backward leave-one-out in L²,
  Euler scheme, ODE); the α = ½ one-step prefix bound for linear blocks; `experiments.prop_prefix`. Open: T ≥ 2
  and α = ½ beyond linear one-step (todo P0.7.4).
- **Task 44: a pre-norm transformer under Adam: Θ(1) own updates for every group but W_Q / W_K
  at small lr (2026-10-31; findings too).**
  Generic IR for Adam-trained networks (`Proofs/AdamNet/`): executed run = GenX program (`Net.exec_eq`); limits of
  moments, row averages and own updates with no pivot or rank hypothesis (`Net.mom_limit`, `avg_limit`, `own_limit`);
  continuity in the lr scale (`Net.ownDir_cont`); a table-checked parity principle (`mStar_odd`). The L-layer, H-head
  pre-norm transformer at the engine's Adam exponents is one instance (`Transformer/`; executed run = IR run,
  `transformer_adam_executed`): G1 its TP limit exists for every L, H, T (`transformer_adam_limit`,
  `_limit_program`); G2 below a non-constructive η₀(T) every group but W_Q / W_K (γ_A when H ≥ 1) has a positive own
  update at every step 1..T at the witness (`transformer_adam_feature_learning`); G3 in the width limit at fixed
  ε₀, W_Q / W_K get no step-1 update (`transformer_adam_qk_step1_law`; heuristically only for n ≳ (C/ε₀)²). Fixed L; the
  Lean-to-shipped tie is a Python transcription.
- **Task 40: NETSOR⊤+ moments without rank stability (2026-10-31; findings too).** For jointly PL φ, ψ every degree
  (every program vector) ⇔ bounded empirical moments (`netsor_moment_master_moments`); those follow from bounded Ż terms
  (`netsor_moment_master_zdot`) and hold under `RankStableOpp`, e.g. one orientation per matrix
  (`netsor_moment_master_rank_opp`); a witness with a transpose outside `RankStableG`; one μP SGD step at every degree
  with act, act', ℓ' Lipschitz only (`netsor_mlp_sgd_step_all_degrees`). Open: todo item 4.
- **Task 39: Master Theorem almost surely (2026-10-31; findings too).** Complete convergence of the TP master theorems
  (bad events in a rate ideal; O(n⁻²) by a fourth-moment LLN), hence a.s. under any coupling of the widths and
  exactly Yang's a.s. under the product coupling: general NETSOR⊤ with no new hypothesis, NETSOR⊤+ under summable
  zero-pivot events or, with no rank hypothesis, for `StableLipAt` nonlinearities; MLP training incl. `_free`,
  executed networks, blocks; witnesses that summable pivot events are strictly stronger than `RankStableG` and neither is necessary
  (`rank_stability_witness`, `claims/programs_as.py`). The in-probability chain is now its `ProbRate` instance.
- **Task 41: universality beyond Gaussian init (2026-10-31; findings too).** Hidden n×n matrices i.i.d. from a
  standardised law (PyTorch's uniform, Rademacher, truncated normal) have the Gaussian init's limit: general NETSOR⊤
  with transposes for smooth φ (Lean: tanh; every moment finite) and Lipschitz φ incl. relu (sub-Gaussian), at every test
  degree; mixed laws; layered init forward passes for any pseudo-Lipschitz φ (relu² too) with every moment finite and no
  sorting hypothesis; the SGD MLP executed output and network law (tanh + logistic under uniform init); the
  sub-Gaussian operator norm (`claims/universality.py`, 16 claims). Haar-orthogonal square layered forward passes,
  any pseudo-Lipschitz φ and test degree, have the Gaussian limit; a witness shows the transposed one does not
  (`netsor_layered_haar`, `haar_transposed_witness`).
- **Adam's batch / duration rule under Gaussian innovations (task 47, 2026-10-31).** At a frozen parameter, iid
  Gaussian innovations, weak force and co-scaled eps, Adam's exponents in the fixed, hybrid and slow classes equal
  `sde.schedule`'s (no rule change): Lean `adam_sde_limit_classes` (Θ only; explicit bounds, thresholds in `docs/formalization.md`) with 22
  AdamSde claims, `sde.schedule` cites them for every memory class and calls a response derived only when the schedule
  is determined. Muon: M1, the descent step and tr J > 0 for isotropic noise in Lean; the counterexample is a rigorous
  interval enclosure (mpmath). Open lemmas: `docs/formalization.md`; theorem `docs/research/adam_sde_theorem.md`.
- **Task 42: per-role lr diagnostic (2026-11-01).** `experiments/hf_pergroup.py` (pre-registered, two registered
  follow-ups; `tests/test_hf_pergroup.py`): graph-derived role lr multipliers at d 128 / 512 on #53's matched ViT and
  Llama settings. ViT's gap is per-role base constants that transfer; one exponent lead, Llama's norm-gain lr
  (findings 2026-11-01).
- **Task 32: Tensor Programs part 2 (2026-10-30; findings too).** Batch ReLU SGD: `KinksOK` from nonzero inputs plus
  freshness (`batch_relu_kinks_ok`), iff nonzero inputs at T = 1 (`_one_step`), with limits, averages, network laws;
  freshness witnessed at B = 1, B = 2 (T = 1) and orthogonal B = 2, T = 2 (`wit2Cfg`, `batch_relu_fresh_witness`). Adam:
  every degree under `Reg` except h2_t, which takes transposed pivots (`adam_net_avg_all_degrees`, class-level). ε = 0:
  one-witness counterexamples (`muon_eps0_degenerate_no_limit`, `adam_eps0_degenerate_no_limit`), a T = 1 Adam limit
  when ℓ'(0) ≠ 0 (`adam_eps0_one_step_limit`). Act-generic batch Adam / NormAdam limits (no bounded act); relu on that
  seam, ℓ' ≠ 0 only at the limit outputs (`adam_relu_squared`): batch under disjoint supports
  (`adam_batch_relu_limit_disjoint`), NormAdam with a trained or gain-only gain (`norm_mlp_adam_relu_eps0_limit`).
- **Integration train 4 (2026-10-31).** #42, #39, #45, #35. Attainment follows each transform's own damping; rules A, B
  only where rows keep the row space (manifolds, graft norms: uncertified); unit rows and spanning persistence under a
  strict exponent order; falling steps state their damping cap; the momentum ledger bounds every taps-plus-tails filter
  (MARS's first-step term too); one-use post-moment first steps from declared directions, AdaMuon's from the law's
  E ||G||_1; drawn first steps capped at 2^24 entries; Adafactor executed factored, clipped, relative.
- **Lint: dead slices by invariance (2026-10-31).** `liveness` carries the primitives' invariances per tensor entry, so a
  parameter slice the loss is invariant to is dead with its slice (timm's fused `qkv.bias` key third).
- **Lint: depth-vanishing blocks (2026-10-31).** `fading`: per stream update, `Primitive.depth_share` reads the update's own
  forward and delta rules for the L blocks' summed writes (`residual`, `hyper_residual`, `depth_push`); identical writes add
  coherently (`roles.identical_writes`).
- **Lint: starved parameters (2026-10-31).** `lint` reports trainable groups whose data exposure (`Rule.exposure`) vanishes
  on a ray, with the stated assumptions it rests on.
- **Lint: gauge directions (2026-10-31).** `rescaling.gauges` from per-primitive `rescaling` rules (checked on the executed
  ops): the loss's rescaling invariances as a basis with scopes; nothing restores them without weight decay or a manifold.
- **Lint demo on real models (2026-10-31).** `experiments/lint_demo.py` (`tests/test_lint_demo.py`): HF Llama, HF / timm ViT
  and batched_mm MoE findings (README).
- **Task 35: CPU transfer evidence on HF models (2026-10-31).** `experiments/hf_transfer.py` (pre-registered,
  `tests/test_hf_transfer.py`): SP / μP / Engine on `LlamaForCausalLM` and timm ViT through the public API, widths
  64-512 and depths 2-8 (386 runs), a matched-policy follow-up at width 512 (172 runs) and an ε / matrix-decay
  diagnostic (3 runs); findings 2026-10-31. The release μP arm's init follows Table 3.
- **No silent failures on the library path (task 28, 2026-10-30).** `Primitive.dependence` and
  `provenance.correlated_operands` find operands sharing a source entry: constants reject, exponents state their
  non-cancellation, growing averages of dependent entries refuse; random biases enter init predictions. The frontend
  refuses unrepresentable op options and nested or multi-block stacks; setup refuses a model not built at its scale,
  `param_groups` needs `base_betas` (and `base_eps` where a rule scales eps), `EngineOptimizer` a group's betas; tied
  names alias at trace; `trace` reads the base init std under a fixed RNG state (`init_` bit-identical across
  processes); `export_rules` carries diagnostics (schema 13).
- **DUAL for tied and packed parameters (2026-10-30).** A parameter read differently by its uses, or in slices, takes the
  governing use's step rescaled into every use's ball (`max_norm`), within max(1, C) / (1 - γ) of steepest descent
  (claim `max_norm_step`); `Dual(solve=True)` adds a certified ADMM solve where C > 1; `derive_for` reports an
  `overdrive` use. Tied embeddings and packed MHA biases derive and execute.
- **Lipschitz certificates' growth (Modula superset, task 30 goal 3, 2026-10-30).** `lipschitz_growth.exponents` derives
  each constant's upper exponent per axis or joint ray (`claims.GROWTH_ALGEBRA`; depth from one block's recurrence,
  `Stack`) with its assumptions; attention's rules take a stated head-spread premise (`spread`, `measured_spreads`)
  (findings 2026-10-30).
- **Steepest descent on the manifold (2026-10-30, task 30).** `Manifold` / `Stiefel` take `step="tangent"`: ADMM
  (`tangent.steepest`) maximises <G, A> over the transform's unit ball (`Transform.unit_ball`) on the tangent space, then
  retracts, to a certified duality gap (claim `tangent_duality`, Lean-proved; an unmet gap raises). Rules: the raw
  step's lr, undamped (stated `TANGENT_STEP`); Adam's family, SGD, Shampoo, SOAP, post-moment and weight-relative
  steps, update-RMS matching and AdEMAMix are refused. A tied DUAL parameter's step is the governing use's divided by
  max(1, its uses' norms) (`max_norm_step` (g)); disjoint slices refuse.
- **Top-k MoE written in torch (2026-10-30).** `topk_dispatch` reads index-op dispatch as `route` over dense `grouped`
  members (Mixtral, Qwen3-MoE with `batched_mm`); the `grouped_mm` dispatch rejects precisely.
- **Whisper; Conv1d-3d; LayerDrop rejection (2026-10-30).** One convolution rule for any spatial rank; replicated
  position ids index a learned table; a branch on a random draw rejects with torch's lineage.
- **Softmax over a feature dim (2026-10-30).** `feature_softmax` (router probabilities before a top-k `route`).
- **T5's learned score bias (2026-10-30).** A parameter table read at a fixed (query, key) index and added to scores
  traces as `score_bias`.
- **Width-dependent and runtime-selected fixed tables, part of P0.10.3 (2026-10-30).** Written-out RoPE tables are the
  rope primitive (frequency buffers loaded per scale); runtime-selected views of a fixed table replay at execution
  (`offset.selected_table`); a per-sample scalar input joins the input feature-map rule.
- **Faster derivations, sharded suite (2026-10-31, task 36).** `derive_for` 2.5-3x faster with byte-identical output
  (every frontier replica x optimizer, both behaviour dumps): a per-derivation memo of the evaluation's change rules
  (`rule_memo`, replaying issues, claim logs and branches), numeric records once per evaluation, memoized `Mono`
  arithmetic and claim readings, a per-derive `_build` memo, one sweep per distinct scaled parameterization in
  `built_parts`, shared feasibility checks.
  `pytest --shard I/N` splits whole files over N machines by `tests/file_times.json` (`--write-file-times`).
- **Test suite speed and memory (2026-10-30).** `pytest -n 4 --dist loadfile` completes without Lean where
  master OOM-hung: threads per worker, sharded frontier tests, shared deep-copied builds (`tests/cached`), blocked
  Gaussian draws, one rulecheck corpus copy, a `lake` file lock, per-case `SLOW`. Coverage unchanged.
- **Attention first steps beyond squares (task 22, 2026-10-29/31).** Single-part fixed masks (visible-key matrix per
  operand extent) and zero key / value / query positions (constant keys) read one two-class, key-centred score-row law,
  exact under its Monte Carlo tables (equicorrelated keys without constant keys; zero with correlated keys reject); a
  random bias's init energy enters `Bias`; `require_square_first_step` is gone. Checked executed, with nulls.
- **Pathwise precision effects (task 17, 2026-10-30).** `EXACT_CANCELLATION` / `EXACT_COPIES` state the exact arithmetic
  results rest on; `seeded` (bilinear-pair escape after ln(c/s)/λ steps, within about one step measured; a `lint`
  finding firing on no zoo model) and `compounding` (stored-add rounding, bit-exact against torch CPU: Adam-v freeze /
  ratchet / flush, update bias, accumulation stall); preregistered width test, seed-power analysis
  (`experiments/release/PROTOCOL.md`).
- **P0.8.4 (b), task 31 (2026-10-30).** Trained-network theorems bound `EvaluatesTo 1 <ops> vs`, which the differential
  test compares with the engine; rules read their claims' facts, the Newton-Schulz band (proved to 1/500, also in
  `muon_rank_cap`), `centred_mean_square`, the momentum ledger; unmasked softmax shift invariance proved. Backward
  regimes attach per input to the parameters upstream (an untagged read in a multi-input backward raises); `DRAWN_STEP`
  is stated where a first step reads a non-exact gradient draw; `Stated` links its consequence's claims. Map at the
  train head: rule model 18% (24% under the old statement test), cited 4.9%, single-source 7%; 21 assumptions have their
  consequence proved.
- **Rectangular Z-dot, task 33 (2026-10-30).** `Blocks/RectZdot`: the block Z-dot coefficient is the class-filtered
  Gaussian projection coefficient (class Gram-Schmidt, Bessel, gain, GIA); sizes d_c·m + o(m) and real ratios (bounded
  Lipschitz φ, f) transfer to block programs. `propagation_zdot` (fixed-ratio case of `propagation_split`'s coherent
  term) is read by no rule (research); `rules.propagation_gain` reads PROPAGATION_SPLIT.
- **P0.3 coefficient certificates, task 25 (2026-10-30).** 79 of 92 → 105 of 121 certified (DeepTransformerSgd 21/29):
  Adam step 1 pairs ⟨G, U⟩ >= ‖G‖₁²/(‖G‖₁ + nnz ε), attend's value backward (`mu[W_v]`), `gain_sgd_step`,
  `fresh_weight_conditioning(_sum)` (retires `conditional_weight_independence`), `normalized_residual_forward_lower`
  (the 110 blocked nGPT init rows); the Newton-Schulz band δ = 1/500 is read from its claim; W_q bounds are groundwork
  no certificate reads.
- **P0.1 normalised stream, task 14 (2026-10-25 to 2026-10-30).** Init transport proved at fixed n ≥ 4 with numerical
  constants (shipped ε = 1e-12 included; width-uniformity asymptotic; Lean: Doob, moving frame); trained decoupling
  refuted; α = ½ drift a finite-depth correction (TP agrees); L^-1/2 score read a forced corner; attention transport
  flat in L; desiderata solves hold bound variables at their terms and name a canonical minimal conflict.
  `docs/research/normalized_stream.md`; leftovers: todo item 1.
- **PR #40 review rounds (2026-10-29).** A real TP check against `Structure.FLAT` (`tests/tp_checks.flat_failures`:
  the finite gradient's participation slope in r against the counted rank's exponent, null-calibrated); slow memory
  is refused for every counted rank; a fixed Muon rank, given or resolved, is polar; `Transform.input_law`, checked by
  `capture.require_input_laws` outside the certificates; `UnitRMS(by="shape")` without a shape-fixed RMS
  (`full_rank_rms` None) does not execute and states `NOMINAL_SHAPE_RMS`; tagged Gaussian parts with a finite check of unequal growing sides;
  derived-source dims carried in the key.
- **Tied-head `k_norm` first step explained (2026-10-25).** Pre-asymptotic: an r^0 per-head Stein term through ln_f
  (findings 2026-10-25); the tied TP tests run at virtual 128 (seeds 0-3), where every row agrees. The INIT reading's
  fix is open.
- **Particle-noise verdict (2026-10-25).** `compare(robust=K)`: replicas at N and N/4, a one-sided t against "a
  resolved term" (`nulltest.particle_dominated`; its family and statistic since 2026-11-04); a row a full-count
  replica leads at a larger order is "unresolved" (that order still judged against the engine's), one a replica lacks
  or a fewer-particle one leads higher is reported untested. Replaces the 1.4x cutoff everywhere. Replica seeds hash
  (seed, k) (`compare.replica_seed`), so runs at different seeds share no replica.
- **P0.5 Muon's Newton–Schulz branches and momentum rank (2026-10-25).** `Orthogonal(branch="linear")` derives the
  rule past the absolute crossover a^(2K) (lr x r^1/2, same mu / eps; needs a derived diffuse input law); checked on
  the shipped quintic, dense `orthogonalise` and the limit's core path, with the momentum history's t B P rank and
  bounded lifted count (findings 2026-10-25).
- **P0.5 growing-output TP fluctuations (2026-10-25).** Zero-LLN forward moments keep their CLT term per output
  coordinate; grown matrices with several growing dims per side scale by each side's powers of r (copy_sum's W_c init
  was r^-1/2 too small). Checked against finite width at init; copy_sum's step-1 W_c gap is relu's pre-asymptotic
  mask (todo item 5).
- **Integration train 3 (2026-10-29).** #16, #38, #36 and #34 in one branch: #38's init-map / grown-map routing is in
  the rule language (`rulelang.Acting`, `rules.acting_routes`; Lean keeps one propagated channel, decision B,
  `rulelang.lean.LEAN_CHANNELS`; superseded: the four-channel model, task 29). `lint` moved to `tensor_engine.linting`.
- **Open rule findings, P2.13-15 (2026-10-29, task 21).** Gain / lerp grown terms confirmed; sharp attention, dependent
  contract values, the norm's radial share and concat's training backward narrowed to stated conditions
  (`SPREAD_ATTENTION`, `INPUT_PROPORTIONAL_UPDATE`); the concat builder refuses an off-order joined dim; positions grown
  with the batch double count (`PER_TOKEN_POSITIONS`); `validate` / `step_constants` step on the mean loss. Evidence:
  `tests/test_rule_findings.py`.
- **More optimizers in the calculus (2026-10-29, task 24).** Adafactor, Adam-mini, LAMB, LARS, NorMuon, AdaMuon,
  AdEMAMix and MARS as general rules over `calculus.Wrapper` (`SecondMoment`, `Clipped`, `relative.Relative`,
  `PostSecondMoment`, `SignOrthogonal`, `linear_filter.Filter`): executed, conformance-checked, derive-and-execute
  checked on two zoo models, recorded against their papers (`tests/references.py`).
- **Tensor Programs Master Theorem items (2026-10-25/29, task 12).** Adam (ε > 0) and Muon (ε0 > 0, or τ*_w > 0, which
  at ε0 = 0 is proved only under the `muon_mlp_t_steps_pivots` / `muon_batch_pivots` hypotheses) limits need no pivot,
  rank or input hypothesis (ReLU excepted: `NonDegenerateG` and no-atom): the executed program stays close to the moment-free frozen ideal program (`GenX.phiFrozen`,
  `GenX.rows_close`) for the MLP, batches, NormAdam and multi-position attention; batch ReLU SGD limits need no pivot
  hypothesis beyond `KinksOK` (frozen route: `netsor_piecewise_rank_stable` for the frozen program,
  `netsor_piecewise_master_frozen`; conditional on `KinksOK`, discharged by task 32).
- **P0.11.6 Adam feature learning; gain lr attainment (2026-10-28, task 13).** Lean, row `rsA`, batch 1, any `d`:
  per-step and cumulative moving-event iffs and executed-run limits (SiLU, GELU, tanh, sigmoid; executed runs of SiLU / GELU need β₂ > 0; ReLU under bounded ℓ' and small η/ε; relu6 /
  hardsigmoid on the limit row only; relu6 per-step counterexample). Gain lr rests on attained step magnitude, stated for every damped update unless the
  transform's own assumption entails it (Muon's certified input capture, where the step keeps the Newton-Schulz row
  space).
- **P0.10.3 frontend reach for current community models (2026-10-25).** transformers 5 / diffusers / timm models trace
  through Dynamo; the corpus derives 11 of 16 models (was 1 of 5) and rejects the rest with exact reasons. New
  canonicalisations: fixed tables, RMS-norm and activation formulas, KV-cache concats, `repeat_kv`, Conv1D / Conv2d,
  GroupNorm; the check computes in float64. Fixed: untracked `sym_size` reads, name collisions, concat extents.
- **Paper references sourced (2026-10-25).** All 205 `PAPER_CLAIM_RECORDS` fields parse from literal TeX (prose
  depth-coherence claims as checked quotes); `UNSOURCED_PAPER_CLAIMS` is gone. New records: spectral parametrization,
  Moonlight's and Jordan's Muon, Modula, nGPT. New notes: Lion, Adafactor, Shampoo, Hyper-Connections, mHC.
- **Integration train 2 (2026-10-25).** #23-#26, #28-#32 merged in one branch. A parameter's norm is derived once
  (`param_geometry.ParamNorm`, per use `use_norm`): DUAL steps in it and Lipschitz certificates measure weights in it.
  Norm rules read the `Reduction` record (BatchNorm couples slots), the new position reductions have liveness and
  Lipschitz rules, orthogonal init covers raw stored tables, `lint` reports head collapse as a diagnostic, and
  `Stiefel` / `SpectralBall` compose with DUAL (tested). First-step signals keep their position variances through an
  activation's and a dropout's backward (both had reset them to 1), checked against executed signals behind a
  position selection.
- **P0.7.4 propagation split, partial (2026-10-25).** Zero-init residual branches derive at alpha = 1/2;
  parameter-on-change terms route by the acting map (init map: PROP, independent over depth; grown map: PROP_GROWN,
  coherent), each reading with its own assumption; depth_read routes its output terms and checks every logit change,
  including a random query's on a changed (unit) key.
  A grown-map response through a stream requires per-block action at most L^-1 (`forced_response_near_identity`,
  proved, under the stated near-identity premise). Lean keeps 3 channels (decision B, superseded: task 29): `prop`
  reads max(PROP, PROP_GROWN) independently; the gap is recorded in `docs/formalization.md`. Evidence: findings
  2026-10-15.

- **P0.9 routed sign coherence (2026-10-24).** Every routed parameter (values and router, through nonlinear paths)
  takes P_eff from `routed_effective_positions` (count 1 + Binomial(P - 1, k/N): Lean proves its mean and variance; the
  coherence step rests on the route's stated balance, independent selections and spread weights); the Lean rule model
  reads it (`supportOver`). Routed support needs every consumer and op on the path to keep the selection
  (`Primitive.local_along`, per input; position-mixing ops densify), one reverse pass per group
  (`route.carried_selections`); a union of two routes' selections is rejected. Routed rules state the route's balance
  and spread and the coherence step. Measured on the executed route with router-dependent weights (3 seeds).

- **P0.8.2 one source for the rules, first fragment (2026-10-23).** 22 of 40 kinds write their exponent rules once in a
  rule language (`tensor_engine/rulelang`, `Primitive.rule_set`), evaluated in Python and generated into
  `Rules/Gen.lean` (`python -m tensor_engine.rulelang --write`); their hand-written Python and Lean rules are deleted,
  and spatial_pool / spatial_transform enter the Lean model. `Saturate` calls the context's saturate in
  Python (the piecewise minimum, an Envelope for unordered monomials) and is the ordered choice in Lean: equal on
  ordered inputs, an upper bound otherwise; the symbolic affine branch (`_LPContext.minimum`), including the LP rows and
  disjunction, remains Python-only and outside `LangSound`. A negative `Scale` of a multi-term argument raises in
  Python only.
  Soundness once for the language (`LangSound.lean`, including a `minimum` case no derivation uses yet), with
  `GenFwdHyp` for every activation and every identity rule.
  Remaining: todo P0.8.2.

- **Growing position sum/mean forward rules (2026-10-22).** Reductions without reachable trainable parameters use the
  stated CLT initialisation rule and analytic input-gradient factor. Graphs with reachable trainable parameters reject
  until parameter-gradient count lineage is tracked, and the reference execution golden records the new primitive.
  P0.10.3 remains open for maxima and trained-change validation.

- **P0.10.1 parameter views, partial (2026-10-22).** Execute indexed and axis-preserving views, including composed
  singleton reshapes at new scaling sizes, exactly; reject matrix views whose raw-axis lineage is unknown.

- **Automatic duality-based optimizer (2026-10-23).** `ParamNorm` reads each parameter's norm off its uses
  (`Primitive.param_roles`: in / out / diag axes, one-hot inputs as ℓ1): spectral, unit-RMS columns, rows or sign.
  `dual.DUAL` steps in it (claim `dual_step`, Lean-proved); every derived width and depth lr exponent of the reference
  transformer is 0. Modula's GPT / MLP step scales are recorded in `tests/references.py` (findings 2026-10-23).

- **Lipschitz certificates and constraints (Modula superset part 2, 2026-10-23).** `lipschitz.certify` composes one rule
  per primitive (input / weight constants and magnitude bounds, or unbounded with its reason) over the unrolled graph by
  `claims.LIPSCHITZ_COMPOSITION` (Lean-proved), for graph models and traced modules; every rule is checked numerically
  (random points and gradient ascent on the ratio). `Stiefel` and `SpectralBall` run in `EngineOptimizer`, with a
  derived check that they do not bind at scale; `projected_norms` evaluates a certificate at their radii.
  It also bounds a `max_norm` table's lookup use by the column RMS its radius implies (read columns only); a tied
  head stays measured.

- **Modula follow-ups (2026-10-23).** `InitLaw.ORTHOGONAL` in `Traced.init_`, codegen and `GraphModel`: no exponent
  changes; the operator-norm constant and the first-step readout anisotropy (`haar_inv_width`) do (tested, not proved);
  README "Scaling rules in plain language"; a normalised-update global default rejected (findings 2026-10-23).

- **Architecture lint, part 1 (2026-10-23).** `liveness` per primitive over every executed axis and parameter entry,
  checked exactly against autograd (per rule, random graphs, held-out MMDiT / CLS / causal / registers / masked
  expert); `lint()` ranks dead parameters, conflicts, vanishing reads, lazy tensors and undetermined coefficients.

- **P0.10.3 query-side score rows (2026-10-23).** A score contraction's query and key gradients take their position
  covariance from the softmax rows' second moments (`softmax.ScoreRows`, the key side through the values' covariance;
  findings 2026-10-23, 2026-10-24), checked executed for covariance and RMS; rules state what they applied
  (`StepContext.state`).

- **P0.10.1 physical-axis L2 reductions (2026-10-24).** A norm's `over` is one `Reduction`: its feature dims, or batch /
  position `Count`s at executed axes (BatchNorm, `F.normalize` over any axis). The graph records each traced input
  extent with its scale, so a count follows the run's shape (`Context.position_count`, `Graph.along`); one evaluator
  (`graph.count_value`) serves executed reshapes and predicted counts.
  `F.normalize(eps)` clamps at eps; its TP limit drops the clamp where the norm's dominant term grows past eps (a row
  whose leading coefficient vanishes could still clamp) and rejects otherwise.

- **TP limit: executed-axis and grouped norms, binding L2 clamps (2026-11-10).** The norm limit reduces over executed axes
  and channel groups (radial moments per group); a clamped L2 selects its branch per slice from the full squared-norm
  polynomial (ties clamp, as `F.normalize` executes). Refuses zero divisors, negative eps, groups not dividing the particle width.
  Checked against finite width under SGD, Adam and Muon, with zero slices and a gain tied across depth blocks.

- **P0.10.3 attention source axis (2026-10-23).** First-step statistics carry their tensor's position extent, between-
  sequence covariances are position matrices, and loss kernels travel on every gradient path (transported by attention
  and position selection, merged by energy; a gradient without one is refused). The key gradient's covariance is the
  softmax rows' sum-zero blocks; checked against executed backward signals at square causal attention (T = 4, width 8,
  Adam, `tests/step_constants_cases.py`) with failing mutants. Unequal-length,
  windowed and appended-key/value attention reject.

- **P0.10.3 embedding `max_norm` as a column norm ball (2026-10-23).** `Param.ball` (`norm_ball.NormBall`) is executed
  exactly by `GraphModel` (torch's in-place renorm of the looked-up rows; tracing restores the tables it renormalised).
  `derive` reports a binding ball or a sup-norm ball over a growing length as not derived, else states the ball
  inactive or clipping at most an O(1) factor; `derive_for` also reports a ball on a weight manifold. A gauge
  multiplier on a balled table rejects.

- **P0.10 infeasible LPs name a minimal conflicting row set (2026-10-23).** LP infeasibility raises `Infeasible` naming
  the canonical minimal conflicting rows (the reverse-row-order deletion filter, exactly certified) and the pins they
  use (computed when read); a missing witness is a `CertificateValidationError`.

- **P0.1 normalised-stream half-depth scores (2026-10-22).** At branch scale L^-1/2, unit Q/K gains are stable but
  leave the attention path lazy, so the linearised score is not a gain gauge; failed desideratum solves now report their
  stability conflict in `unmet()["conflict"]`.

- **P0.1 alpha-half drift grid (2026-10-22).** Applied the preregistered held-out, width and seed-bootstrap rule to the completed five-seed grid; every series is inconclusive, while the width-effect threshold is rejected. The drift is not a width effect (<0.006 change from n=64 to 512; depth trend only). Added a JSON analyser and a general TP movement observable; TP at the measured base lr is consistent with the measurements (through L = 256; ≈ 2.5 SE low at L = 512) (the earlier "discrepancy" was a base-lr mismatch).

- **P0.1 transport statement and probe (2026-10-23).** Sharpened the engine's α = ½ assumption to pathwise tangent
  operator-norm and denominator bounds; the float64 probe now caches exact block Jacobians and reports exact all-suffix
  SVD norms (finite grid, n <= 64 at L = 64). Trained Gaussian MLP and attention transport remains open.

- **P0.1 skew-orthogonal Adam, numerical check (2026-10-23).** `normalized_stream_depth.py --structured` checks the
  source's (11)/(12) on the shipped normalised residual (max ratios 0.1930 / 0.001897 on a finite grid); the Lean
  formalization is parked because the per-block estimate (16) was not proved.

- **P0.10.4 rule exposure (2026-10-23).** `Rule.exposure` and JSON export expose each parameter clock's exact
  graph-derived exposure (1 dense, $k/N$ routed).

- **P0.10 structural parameter roles (2026-10-23).** `Rule.role` (also in the JSON): a key from graph structure alone
  (geometry, stream side, primitive paths to each stream write or output, the structure feeding the last projection
  before a write; embeddings keep their input encoding; stream axes apart from other axes, heads and experts not told
  apart) and the trainable groups gating a group's output: factor operands of multiplicative primitives and the own
  parameter of norms, gains, lerps, a normalised residual (`parameter_multiplied_inputs`), transitive
  to the stream; a plain linear / conv weight is a path, not a gate, and a depth read's query
  (weights over stream tensors) gates nothing.
  Stream axes are `s` (decided by the base-size scalings the user declares), other axes `o`.

- **P0.9 GPU experiment preparation (2026-10-22).** Added shipped-path, three-seed GPU harnesses with CPU smoke modes
  for LoRA and pretrained-base coordinates, dropout and frontier transfer; runs remain open.

- **P0.7.5 forward symmetry, partial (2026-10-22).** Lean proves relational forward homogeneity for the shipped
  `stream`, `depth_stack`, and `stop_gradient` rules; generated metadata links those proofs to runtime identity-rule
  checks, including their absence of regime reads and context effects. The remaining forward rules and all delta and
  backward rules remain open.

- **P0.10.6 memory and decay laws (partial, 2026-10-22).** The general schedule takes user-declared per-moment clocks
  (checked against the memory class, passed through to 1-beta) and a user-declared response/covariance law (checked for
  joint matching); lr / weight decay follow the declared response, so the clock-to-response map is not derived.
  Gradient-coupled L2 (slow / hybrid memory) follows the force-over-parameter scale under a stated force balance;
  fixed memory or a declared response leaves it undetermined.
- **P0.11 post-filter transfer validation (partial, 2026-10-22).** Filter/map/decay tail-energy prediction with its
  map-error band and three-block batch / duration (to 16x) measurements; a valid cross-condition null and verdict remain open.

- **P0.11 Power Lines numerical probe (2026-10-22).** Added bounded multi-start exact-recursion checks of
  finite-duration behaviour and truncation sensitivity; the measurements are exploratory, the claimed asymptotics
  remain unverified, and GPU arms D and N require a JUPITER Slurm bundle (todo P0.11).

- **P0.12 rulecheck replay reuse (2026-10-22).** Sweep queries reuse `_record`'s `_propagate` calls; attribute reads are
  recorded once under one class patch; witness replay skips recorded corpus reads. Payload hashes (after a pickle round trip) matched the merge base
  (`tools/rulecheck_payload_hash.py`); corpus -4%, witness search 108 s to 76 s (one concurrent run).

- **P0.10.1 Sinkhorn copied-stream defect (2026-10-23).** The
  copy rule states the fixed-K defect eps C rho^(K-1) (C, rho unproved; gradient scale as the bound) and contracts it under the declared
  `Assumptions.sinkhorn_defect_decay`; exact zero only at eps = 0 (symmetric logits with eps > 0 keep the defect).

- **Release-run harness (2026-10-22).** `experiments/release/`: the pre-registered protocol and validation ladder,
  Llama / DeepSeek-V4.1 models (sparse MoE checked against the traced dense module), sp / μP / engine arms,
  resumable DDP / FSDP2 trainer, streaming preprocessing, sweeps, gates, and JUPITER Slurm bundles; unvalidated
  until Stage 1 runs on JUPITER.

- **Lean incremental rebuilds (2026-10-14, P0.12).** The import checker derives project imports from declaration and
  axiom-print dependencies, requires declaration-free modules to have none, and reports redundant direct Mathlib
  imports only when another direct external import reaches the same module; the full built tree passes it. The rule
  model is split by rule with one generated coefficient module per claim; 64 mixed proof files are split by dependence
  (`docs/formalization.md`). Rebuild sizes, modules
  (CPU s): generated area max 347 → 114, mean per claim 46 → 12 (468 → 98 s); `Rules/Model.lean` 228 → 63
  (2701 → 434 s), `Forward` 74, `Delta` 84, `Backward` 15; `Ops.Norm` 432 → 143. `rulecheck` links without Mathlib.
  Statements unchanged modulo proof irrelevance (26 carry a different proof of ContinuousSMul ℝ ℝ).

- **P0.10.1(d) desiderata pruning certificates (2026-10-22).** Generated certificates replay every indexed rewrite
  against separately supplied generated base rows; Lean checks exact prefix equality and derives semantic equivalence
  of the complete pre-state and solver post-state from an accepted replay.

- **Attention step-2 Gram evaluator** (2026-10-22): `Chain` consumes the evaluator `gramEntry`, proved equal to the limit
  Gram `Ch.GT` (`gramEntry_sound`); one `decide +kernel` example over Rat, no Rat-to-Real cast lemma. The limit theorem
  and evaluator stay S = T = 2 (general S has only the closed form); y0 = 0, Adam and a rate remain open.

- **P0.3 smooth SGD readout certificate (2026-10-15).** The executed SiLU and exact-GELU derivative bracket is at least
  1/16 for every shift and Gaussian variance; the shipped SiLU/SGD certificate covers its eta <= 10 box. GELU/Adam
  remains open.

- **P0.7.6.7 spectral divergence, partial (2026-10-22).** The executed quintic's scalar divided differences use the
  StepConstants claim, with distinct and repeated-positive formulas proved; the matrix derivative,
  Stein bridge, population gradient, and invariance sweep remain open.

- **P0.8.4(c) certificate bridges (2026-10-22).** `CERTIFICATE_BRIDGES` declares per generator the tests tying each
  certified name to the engine (Solver: exact against a fresh solve; Coefficients: measured bound against the executed
  first step); the map test fails on a missing test or uncovered name. Only generated per-name modules are credited.

- **P0.4 unequal-multiplicity Adam, partial (2026-10-23).** The expanded tanh/logistic batch is proved exactly equal at every width and step to the distinct batch with normalized multiplicity-weighted loss (limit: task 12).

- **P0.4 Adam iid-network transport, partial (2026-10-23).** Proved that arbitrary replacement of the unused input column preserves the complete finite-step zero-moment Adam run state (apart from that column) and output.

- **P0.3 attention-init groundwork, partial (2026-10-23).** `AttnBall` proves, over the executed ops, the W_v row-energy bound, K=1 / d=1 zero witnesses, the scalar-gain RMS VJP projection, a non-uniform-gain counterexample, Gaussian moments, Paley--Zygmund, fixed and conditional matrix small ball, the score bound, the softmax-backward trace inequality, the spread decomposition and the reverse-Markov/radius-Markov event; not wired to the certificates (todo P0.3 lists the missing lemmas).

- **P0.3 position pairing, partial (2026-10-22).** Proved the deterministic dense/nnz block bounds, fixed-row Gaussian
  l1 mean, positive-part-square Jensen step, fixed-delta damped and zero-damping bounds with a product-Gaussian witness,
  and the pointwise 1/4 gain lemma. Random-delta/product-law and Paley–Zygmund bounds remain open; none is wired into
  certificates.

- **P0.7.1 per-use broadcast-gradient aggregation (2026-10-22).** Axis-compatible structural zeros and stated means
  combine with noise per use before shared-use aggregation; deriving nonzero loss/data means remains open in todo P0.7.1.

- **P0.10.8 rule-B single-use decomposition (2026-10-22).** The executed non-transposed, non-embedding,
  non-convolutional linear VJP is split exactly into its position-mean rank-one term and centred remainder for one
  parameter use; other matrix operations, shared-parameter sums and the two quantitative bounds remain open.

- **P0.8.6 search soundness (2026-10-22).** `searchCheck` now proves real feasibility and lexicographic maximality, or
  real infeasibility, for the complete disjunctive LP; every advertised search collection is nondegenerate, and a
  boundary-capture test matches each retained certificate to the solver request. Statement review: it concerns the
  solver model and has no probabilistic hypotheses.

- **P0.3 shift expectations (2026-10-22).** Proved the executed smooth activations’ derivative-Lipschitz bounds, Gaussian moments, SGD/Adam product-law shift bounds, monotone tanh/sigmoid Adam bounds, and positive witnesses; coefficient certificates cite these claims. The assumptions introduced specifically by readout composition are `init_independence`, `readout_mean_lower_bound`, and `readout_term_noncancellation`.

- **P0.9 structural Z-dot zeros (2026-10-22).** Propagated Gaussian-family provenance, conservatively retained Z-dot
  for mixed-provenance same-order sums, and exposed raw-moment uncertainty; pretrained lazy LoRA remains open.

- **P0.10.1 divisor and capture assumptions (2026-10-23).** `assumptions.attained_divisors` now classifies each
  divisor by the positivity tables (`claims/attainment.py`): a division by a term whose maximal forward envelope has no
  attained alternative, including `upper_only` terms such as `normalized_residual_forward`, is stated. Capture-law
  joins order exactly comparable piecewise scales and keep genuinely crossing parts.

- **P0.4 fixed-rank LoRA onset, partial (2026-10-22).** Lean proves structural two-step onset under displayed gradient formulas, a closed-form two-step fixed-gradient recurrence, and the Gaussian squared-norm pushforward.

- **P0.4 attention Adam, partial (2026-10-22).** Proved rank-S gradient formulas, finite-width Adam weight-history identities, and positive-epsilon entrywise regularity; GenX packaging, execution, consistency, limits, and pivots remain open.

- **P0.5 fixed-point copy-deviation TP check (2026-10-23).** The default TP report compares each reported
  non-conventional hyper-residual copy deviation once its changing tensors and trained parameter updates reach their
  fixed points, or reports it unavailable with the missing dependency; frozen parameters contribute only their init
  deviation. The hyper-residual fixture agrees on all reported copy deviations except `xh` at step 1, and reports the
  residual-gate gradient disagreement.

- **P0.5 damping observation and preregistration (2026-10-22).** An opt-in observer records each active Adam group's
  `sqrt(v_hat) / eps` from executed state (zero epsilon: not evaluated) with a history validator; the
  damping-history protocol is committed. Runner wiring and execution remain open. The validator also rejects negative
  ratios and non-positive-integer entries; the history JSON carries each record's status.

- **P0.9 conditional scalar-product onset (2026-10-22).** An explicit-deficit math helper computes the leading
  log-width coefficient from a supplied zero-diagonal two-factor Jacobian; deterministic and noisy-recurrence tests
  validate the coefficient and detector. Epsilon remains at the training-gradient scale because sign-like transient
  steps are not a general requirement.

- **P0.7.5 executed decay gap (2026-10-22).** Done; see [findings](findings_log.md#2026-10-22--executed-bounded-decay-has-a-float32-contraction-gap).

- **Sparse backward for selections (2026-10-22).** `reshape_backward_scatter` (injective selection: output gradient
  scattered into the input, mean square diluted by m/n) drives `Reshape.backward` from the logical sizes, which
  covers growing-axis unbind; the exponent is checked against executed module gradients. A non-injective
  selection raises. The Lean link (`bwdHyp_reshape_of_claim`, `backward_reshape_sound`) builds with the
  merge train. Selection first-step coefficients still reject (todo P0.10.1).

- **P0.3 depth-uniform certificates (2026-10-22).** Retained depth-decaying terms uniformly, recorded finite-depth
  dominance thresholds, and added conditional-centering provenance under its stated moment and symmetry assumption.
  DeepTransformerAdam now certifies 19/29 targets; `mu[W_o]` fails its Adam-epsilon bracket at an allowed box corner.

- **P0.3 init-positivity survey tool (2026-10-22).** The direction-aware survey shares the report classifier and the
  frontier suite's case matrix; it fails on unknown, excluded, or issue-bearing cases. The full audit remains open.


- **P0.7.3 shared-weight diagnostic (2026-10-15).** Shared dense and lookup uses report joint and per-use P_eff with a
  gradient-energy decomposition including κ_G, checked against autograd and a dense one-hot oracle.

- **Pinned residual/init certificates (2026-10-22).** Exact generated Python and Lean certificates cover the
  pretrained adapter stack with its residual multiplier frozen and adapter init overrides.


- **P0.6 JUPITER bundle (2026-10-22).** `experiments/p06_jupiter.py` packages the LoRA radius, HyperP drift (with
  the `sphere_step_rank` probe and a spectral-normalisation counterfactual), DeepSeek-V4 transfer and mHC grown-gate
  coherence (`mhc_grown_coherence`) runs as sharded, resumable task lists for the release harness; collect validates
  shards and evaluates the pre-registered criteria (commits 27da0da4, 47a65256). Not yet run.

- **P0.4 SGD network initial-weight law (2026-10-22).** Proved convergence of the finite-step SGD MLP with iid
  standard-Gaussian U, W, and v to the existing program limit under its Lipschitz and bounded-derivative hypotheses.
- **P0.5 bounded smooth-map backward series** (2026-10-22): smooth primitive VJPs expand through Taylor degree eight;
  larger required degrees fail explicitly, and the normaliser radial path retains its closed-form identity.
- **P0.5 exact smooth-map coefficients (2026-10-22):** removed circular interpolation and its fallback; exact jets are used through degree 12 at exponential derivative cost.

- **P0.9 MLA QK-Clip (2026-10-22).** A minimal decoupled-RoPE replica executes QK-Clip through `EngineOptimizer`: the
  graph-derived plan applies sqrt(eta) to the per-head NoPE query/key, eta to the RoPE query, and leaves the shared
  RoPE key unchanged. Malformed or conflicting decompositions reject; identical parameter actions coalesce.

- **P0.10.8 capture laws and routed expert probes (2026-10-22).** Capture propagation now follows Sinkhorn and
  key-mask execution and conditionally follows delta-rule reads, routing, learned pooling and products under one
  explicit joint-independence law. Muon capture probes measure each expert only on its executed routed tokens.

- **P0.10.3 attention extent safeguards (2026-10-22).** First-step propagation preserves and validates position extents
  when backward paths merge, use-pair averaging follows each tensor's extent, and traced fixed masks reject empty query
  rows; unsupported source-axis covariance laws still reject explicitly.

- **P0.10.3 functional GQA (2026-10-22).** SDPA supports grouped-query broadcasting and node-named frontend errors.

- **P0.10.5 target scales (2026-10-22).** Traced application methods take one absolute target-value mapping for every
  scaling axis, including batch and tokens; they derive ratios from recorded trace bases and reject missing or unknown
  axes.

- **P0.10.10 concrete CompleteP comparison (2026-10-22).** Checked concrete-shape traces compare α = ½ and α = 1
  coefficients with fixed $d_\text{head}=64$, growing head count, FFN width $4N$, and executable $L^{-\alpha}$
  residual factors; lowering the width-varying per-head ALiBi table remains open.

- **P0.10.1(e) router-gradient measurement (2026-10-22).** The traced `EngineOptimizer` joint ray has a
  same-estimator shuffled-coordinate calibration and an aligned control that fires; Adam is consistent with the null,
  while Muon is unresolved at the empirical interval boundary.

- **P0.9 UD9 shared TinyStories loader (2026-10-22).** TinyStories experiments share shard discovery, byte loading and
  contiguous splits; NumPy consumers share seeded window sampling, while the distinct torch protocol is preserved.
  CPU equivalence tests cover both sampling protocols.

- **TP represented-prefix truncation (2026-10-22).** Relative n^-1/2 CLT truncations retain every larger represented
  correction, and optimizer transforms preserve the shift provenance they consume; unrepresented terms remain open.

- **P0.9 centered backward rules (2026-10-22).** Fixed affine Jacobians pass the centered cotangent; parameter-affine
  rules also include their parameter deviation, with lerp preserving the cancellation in `(1 - w)g`. Feature
  reductions annihilate a reduced copy axis; RoPE tightens only axes distinct from its rotary dimension.


- **P0.5 mHC executed Sinkhorn bounds (2026-10-15, PR #22).** The engine carries simultaneous-axis Sinkhorn copy
  symmetry, derives and exports its inverse-composed-depth epsilon, and uses either that exponent or the
  width-constant positive-epsilon exponent in fixed-size copy propagation while rejecting conflicting consumers. Lean
  proves the bounded-logit entry floor, Theta(epsilon) defect band, and an epsilon-scaled column-defect sensitivity to
  the logits (`sinkhorn_column_defect_sensitivity`, iters-dependent constant); growing-size sensitivity, an
  iteration-uniform Jacobian, and Lean `mix` / `copy_backward` combination models remain open.

- **P0.12 rulecheck corpus (2026-10-16).** Every attribute-corpus consumer lives in one test module, so
  `--dist loadfile` builds the corpus once (cloud shards: one ~700 s build instead of four to five), and the cache holds
  only immutable pickled bytes, copied per consumer.

- **P0.11 post-filter clock, partial (2026-10-15).** Proved complete filter-tap power sums, positive derived
  tau_w/N_cov relations, explicit analytic CDF and two-point sign response identities, and conditional
  lr/coupled-decay clock algebra; bridged declared Nesterov taps to the executed pre-normalisation
  input. Decoupled-decay limits, nonlinear response scaling, functional limits, the corrector, and engine
  consumption remain open.

- **P0.10.6 core two-moment rule (2026-10-15).** Derived duration schedules from declared transform homogeneity
  and memory, with log-space dominance boundaries and explicit provenance for stated, transform-declared and
  underived fixed-memory responses; formal claims cover exponent readings and the AdamW change of variables only.

- **P0.10.3 TP physical layouts (2026-10-22).** TP primitives validate and preserve traced physical axis order;
  noncanonical value/VJP tests cover layout-preserving and layout-transforming operations, and exact feature extents
  distinguish retained singleton reduction axes from arbitrary fixed-size dimensions.

- **P0.11 Power Lines decay assumption (2026-10-15).** Stated the constant horizon as trajectory matching; external,
  unverified theory makes final-loss optimality conditional on spectral matching.

- **P0.10.3 attention masks (2026-10-15).** Rectangular unmasked attention and fixed full, causal, or sliding-window
  boolean and 0/-inf masks lower by executed values and run with exact value and gradient checks at changed extents;
  generated setup is checked for sliding-window attention, while unsupported visibility laws reject. Causal is
  supported only with queries <= keys under one shared scaling law, windows with queries <= keys; first-step
  constants of rectangular causal attention reject.
- **P0.10.3 appended attention positions (2026-10-15).** MultiheadAttention bias / zero key-value positions execute;
  attention predictions use traced key extents; a mask or `is_causal` with appended positions rejects.

- **P0.10.1 exact regional coupling (2026-10-15).** Parametric families check finite, infeasible, unbounded, and nested
  disjunctive regions with exact lexicographic comparisons; malformed certificate regions and split forms are
  diagnostics, not solver inputs, including invalid tree-node types and non-integer leaf references. The immutable
  model, shared affine operations and budget exception, verification, and exploration have explicit module boundaries.
  Exact and sampled components compose per variable; sampled diagnostics distinguish budget, support, and representation fallbacks.

- **Sampled-rule verification hardening (2026-10-15).** Every sampled-rule certificate now reproduces the complete
  returned rule vector and rechecks its gradient samples; exact finite differences are retained, failed sampling grids
  are discarded, and an over-complex returned scale raises instead of substituting the per-axis product.

- **Exact norm minimum with piecewise scales (2026-10-15).** The exact min(relative, saturated) norm encoding runs on
  envelope scales, which closes todo P0.10.1 (c). Negative reads of a forward scale take its exact affine form where
  it has one, which narrows (b) (findings 2026-10-15).

- **Exact irredundant form (2026-10-14).** `Envelope` comparison branches on each group's strict minimiser, its LP is
  an exact integer matrix-game simplex whose answers are certified (a ray or a Gordan certificate), and reduction
  inserts groups against the kept irredundant set. A polynomial bound for a fixed number of axes is argued, not proved.
  The frontier replicas' reductions (up to 103,079,215,104
  Cartesian choices, refused past 65,536) now finish (findings 2026-10-14 'Normal form without a Cartesian search').

- **Piecewise integration repairs (2026-10-14).** Positivity witnesses track the current returned terms, Muon's
  rank-capped spectral learning rate cancels the hard-use rank branch, and preregistration explanations match the
  merged frontier snapshots.

- **Joint-ray router diagnosis (2026-10-14).** Routing tests record the exact Muon/HyperP score-read degeneracy when
  expert count and width grow together.

- **P0.10.1 piecewise representation (2026-10-12).** `Envelope` represents max-of-min scales and supports exact
  algebra and comparison. Finite-ray projection checks are sampled regressions, while certified coupled-rule
  discovery remains open in `todo.md` P0.10.1.

- **P0.10.8 capture structure (2026-10-15).** Normalised residual capture uses the derived learned-step scale and
  branch-minus-stream law before renormalisation. Joint sign symmetry and a width-uniform lower sample-energy bound
  preserve a diffuse law; a mean-carrying law remains unknown. Rule-B and depth-support premises remain open.

- **P0.10.3 reductions (2026-10-15).** Feature means and sums use measured fixed-linear-map rules and execute through
  permuted layouts with either `keepdim` setting; position means accept verified multi-axis layouts, and an unchanged
  explicit dtype is exact.

- **P0.10.3 unfold (2026-10-15).** `F.unfold`, `nn.Unfold` and `Tensor.unfold` carry runtime extent lineage and tap
  features; covariance statistics remain open.

- **P0.10.3 sparse embeddings and scalar parameter storage (2026-10-15).** Sparse embedding gradients compare
  numerically through tracing and reject at EngineOptimizer pending an update rule; scalar gain and lerp parameters
  retain zero-dimensional or singleton PyTorch storage through execution and parameter groups.

- **P0.11.3 initialized cross-entropy gain lr (2026-10-15).** A small-ball argument gives an $O_p(n^{-1/3})$
  sign-flip bound and an $O_p(\eta n^{-1/6}\sqrt{\log n})$ effect. Fresh first-step Adam counterfactuals show the
  hidden, logit, and linearization remainders vanish at their measured finite-width rates, consistent with but not a
  verification of the proved bound.

- **Depth-tied capture obstruction (2026-10-15).** For every nonzero matrix and nonnegative damping, the executed
  five-step shared Muon direction descends on the sum of use gradients `-G` and `2G` while ascending at the first;
  P0.10.8(g)'s graph-to-transport step remains open.

- **P0.10.3 separate attention projections (2026-10-15).** Unequal query/key/value feature widths and the shared
  packed bias's three slices execute exactly in GraphModel at both widths and layouts; primitive run and TP limit
  values and gradients are checked at both widths.

- **P0.10.3 eval BatchNorm (2026-10-15).** BatchNorm1d/2d running statistics execute from each concrete stack
  member's registered buffers across changed widths and runtime position extents; differing fixed eps literals reject.

- **P0.10.8 capture certificates, partial (2026-10-14).** Ordinary residual and stream capture joins are scale-aware,
  with a growing-depth dominated-mean regression; diffuse obstructions are reported only as conditional alternatives,
  normalised residual writes are unknown, and executed rule-A/descent bounds are formalized.

- **P0.10.3 spatial extent transforms (2026-10-14).** Added fixed integer padding/cropping and nearest integer
  interpolation with exact execution and extent tracking; covariance-based statistics remain open.

- **P0.1 normalised residual at α = ½ (2026-10-14).** A norm's LP change is the exact min(relative, saturated) (a
  stability disjunction, certified piecewise with union searches); the nGPT stream with imposed α = ½ derives without
  `init_independent_of`. Transport hypothesis stated; Adam / SGD storage-covariance tests; shipped-path experiment
  `experiments/normalized_stream_depth.py`.

- **P0.10.3 physical-axis concatenation (2026-10-14).** Batch, position and spatial concatenation validates its exact
  axis across builds, carries sliced source extents, and executes changed extents with value and gradient checks.

- **P0.5 TP limit: fixed-output norm radial reads (2026-10-14).** The radial VJP retains epsilon terms and expands
  through Taylor degree eight; denser orders fail before derivative work. Growing L2 remains open.

- **Norm eps check (2026-10-14).** `Primitive.eps_moment` and `Derivation.assumed`: every fixed eps that outgrows its
  moment at init is noted; it explains K3's step-0 TP rows (findings 2026-10-14 'K3's step-0 TP rows are a fixed norm eps; ...').
- **Frontier TP fill (2026-10-14).** `compare` reports `Trace.fill`; `tp_depth --batch`; the frontier runs' fill
  measured and the stale replica table bisected (findings 2026-10-14 'Frontier TP runs saturate the fill; replica
  table stale').
- **Four-step TP depth slopes (2026-10-13).** Diagnosed as a TP particle artifact plus a layer-average transient
  (no engine error); added `Trace.fill` and a corrected `experiments/tp_depth.py`
  (findings 2026-10-13 'Four-step TP depth slopes were a particle artifact and a layer-average transient').

- **P0.10.3 attention, partial (2026-10-14).** Packed-projection MultiheadAttention supports unmasked cross-attention
  with equal query/key/value feature widths and returned per-head weights.

- **P0.5 Muon hard use count (2026-10-14).** Auto-rank reads the product of every input-axis extent over which a
  parameter is broadcast rather than indexed; indexed dimensions match from the right and consume one occurrence.
  Graph primitive builders add feature axes to the frontend's physical batch/position count.

- **CompleteP exponent comparison, part of P0.10.10 (2026-10-14).** Table 1's α = 1 and α = ½ AdamW exponents are
  compared on a centered-LayerNorm, random-bias, ReLU-squared, logits-/N fixture; disagreements are classified with
  exact engine values. Concrete constants (d_head = 64, FFN 4N, the ALiBi table) remain open.

- **RoPE frontend literal fix (2026-10-14).** Lowering preserves fractional position scales and rejects inverse or
  position-scale changes between traced builds.

- **Frontier validation fix (2026-10-14).** Replica granularity now rejects non-positive and inexact expert widths;
  torch routing rejects invalid top-k counts at its shared execution boundary.

- **Frontier eager Torch routing (2026-10-11).** Added eager Torch modules for validated frozen-table hash routing,
  persistent Quantile Balancing, and explicit-scale aux-free bias state.

- **P0 activation correlations (2026-10-13).** Activation value and derivative correlations now share scale-aware,
  kink-split quadrature; tested through RMS 1000 and near both endpoints.

- **P0.3 witness provenance fix (2026-10-14).** Term rows resolve the op that produced their tensor, so existing
  positivity claims are applied to the correct primitive.

- **Imposed residual scales, pre-norm part of P0.1 (2026-10-13).** Imposed scales constrain the maximal forward input
  scale; alternatives compose without expanding unrelated additive paths, and solver certificates retain the imposed
  constraints. A subdominant initialized alternative remains free, while a dominating mismatch rejects.

- **P0.2 trained transformer stack in Lean (2026-10-14).** Attention (plain or QK-norm, fixed heads) and MLP (relu or gelu)
  as exact sublayers on the shipped ops; at α = 1 with Gaussian init and positive-epsilon AdamW, the executed
  trained stream stays within O(1) of the init stream uniformly in width, depth and length
  (`prenorm_transformer_trained_alpha_one`). Its hypotheses are satisfiable for any gradient history; the exhibited
  nonzero parameter steps do not prove a positive stream displacement. The scales are the engine's for
  `deep_transformer(scale_heads=False)` (tested). The constants are uniform but numerically useless.

- **P0.10.9 fixed-filter and asymmetric-noise clocks (2026-10-13).** Every fixed-filter regime uses one matching
  solver with its explicit mean-response and covariance scalings; missing or incompatible public inputs are
  undetermined. Exports also carry skew-drift, slow-OU and corrector diagnostics.

- **P0.10.3 spatial pooling (2026-10-13).** Fixed-count pools have scale/parity rules and native value/gradient checks;
  TP physical layouts cover averages and max pools with batched unique-leading-winner validation; tied winners reject.

- **P0.10.3 runtime position layout (2026-10-13).** Convolution, spatial pools, constant-bound position slicing,
  position concatenation, flattening and block pooling transform runtime extent expressions, including through
  subsequent reshapes; encoded integer inputs retain that lineage through their GraphModel inputs. Runtime-derived
  slice bounds and unsupported runtime position splits reject.

- **Optimizer fix round (2026-10-13).** Constant-beta bias correction again matches `1 - beta**t` exactly while
  scheduled betas retain cumulative products; a graft with one undamped component now renders epsilon from its
  damped component's moment scale, while incompatible dampings and undefined zero-direction rescaling reject.

- **Lean import memory (2026-10-13).** Replaced the shared Mathlib umbrella with focused per-module imports, including generated claims. Transitive Mathlib closures fell from 8,530 modules at both the median and maximum to 24 at the median and 87 at the maximum across 951 TensorEngine modules.

- **P0.10.1 BatchNorm modes (2026-10-13).** BatchNorm1d/2d/3d (also on a transposed token layout) trace and check
  exactly when torch normalises with batch statistics (training mode, or no running statistics); eval mode with
  running statistics rejects whatever `check`. The CNN / ResNet corpus traces drop `check=False`.

- **P0.10.3 Conv2d padding (2026-10-13).** Reflect, replicate and circular padding trace and execute exactly;
  fixed spatial padding changes constants but not channel fan exponents, and user-module conformance varies both fans.

- **P0.10.8 Muon width assumptions, partial (2026-10-13).** `Orthogonal` now reports an executable fixed-depth
  polar-like validity condition and evaluated-input capture; matrix regressions cover spectral and weighted-sample cases.

- **Damped first steps, partial (2026-10-12).** `damping` reports retained and built terms conditional on
  `BUILT_DERIVATIVE_ORDER`; structurally vanishing paths and the failed V4 criteria remain open (findings 2026-10-12).

- **Learned-gain depth experiment (2026-10-13).** Shipped-path pre/post-κ regression and measurements; interpretation in findings 2026-10-12/13.

- **Rank-r onset (2026-10-12).** Exact structural-zero onset and stated-approximation transient orders
  (`onset.orders`); validation and remaining work in findings 2026-10-12 and P0.5.24.

- **P0.7.4 rank-one Muon step (2026-10-12).** For every positive matrix shape, proved the shipped Frobenius-normalised,
  transpose-aware operation with `eps >= 0` maps `sigma u vᵀ` to `q^[k](sigma/(sigma+eps)) u vᵀ` for unit `u`, `v`,
  and is nonzero for positive `sigma`; the remaining witness construction is tracked in `todo.md`.

- **Test runtime (2026-10-13).** Split behaviour dumps, rulecheck topics, frontend and step-constant
  tests for loadfile distribution; replaced whole-corpus serialization with isolated read-set copies, and vectorized
  Adam-position samples; remaining work: P0.12.

- **Frontier AttnRes later-step harness (2026-10-11).** Added selected-step conformance measurement and a paired,
  three-seed finite-depth null. The calibrated runs remain open because they exceed the available CPU budget; the
  earlier uncalibrated counts are not conclusions and the detector lacks a measured power control.

- **P0.5 TP follow-ups (2026-10-12).** Added asymptotic eps-dominated Adam steps; the TP limit rejects every sphere mode explicitly.

- **P0.7.3 AdamPositions linear theorem** (2026-10-11): proved exact Gaussian first and second moments for the
  unbounded response G/ε. Its relative coherent term is 1/P_eff and its total scale is w/ε²; the latter has zero
  exponent only under the engine's prescribed ε exponent, which tracks the gradient (findings 2026-10-11).

- **P0.10.1 (2026-10-12).** Coefficient-certificate diagnostics distinguish LayerNorm from L2 normalisation.

- **Desiderata conflict at attention (2026-10-12).** Nondegeneracy is asked of the trained scale, not init. Under the
  aligned-change assumption the symbolic exponent is zero. Finite-step classification remains open because it depends
  on the O(1) base learning-rate constant.

- **P0.7.6.5 first-step diagnostics (2026-10-12).** Restricted visibility, sink attention, concat and pool now state
  their missing laws and position-count gaps explicitly.

- **P0.10.3 layout execution (2026-10-12):** Execute fixed pools and position means, preserve supported feature
  slicing and splitting across layouts, reject unsupported physical layouts explicitly, share singleton removal,
  support canonical ID reshapes/views, and match native BatchNorm reductions in executable graph checks.

- **P0.8.1 (2026-10-11).** Added per-kind attribute serialization witnesses and Lean protocol-consumption gates
  for tested contexts, with isolated mutation corpora and helper-read regressions. Cross-owner reads are not yet
  gated independently; remaining coverage and HEAD Lean validation: `todo.md`.

- **P0.8.1 frontier executable ops (2026-10-11).** Added generic Lean/real bridges and differential executables for
  the delta-rule scan (decay, erasure and beta), Sinkhorn projection and hyper-residual mixing; each checks the
  canonical shipped `torch_ops` path. Registrations, tape callbacks, experiments and tests use that path directly;
  the hyper-residual differential covers every index of a multi-axis leading shape.

- **P0.8.1 (2026-10-10/11).** Added Lean rule models for grouped, shortconv, sink_softmax, four frontier primitives
  and six activations, attribute witnesses, protocol-consumption gates and transform/stream mutation checks.
  Soundness proofs, cross-owner attribute coverage and engine links remain open (`todo.md`).

- **P0.11.6 Adam first-step feature positivity (2026-10-10).** Proved a positive executed self-input feature-change
  limit for fixed-fan-in one-hidden-layer μP. ReLU, exact GELU and SiLU discharge the derivative-support condition;
  CPU regressions check `EngineOptimizer` against the coordinatewise first-step formula.

- **P0.11 SDE post-filter normalisation (partial, 2026-10-10).** Fixed-β coefficients implemented; calibrated transfer validation remains open.

- **P0.10.1 selection constants review (2026-10-10):** First-step coefficients reject reshape selections
  through the shipped constants path; the executor-gradient regression covers feature selections.

- **P0.10.1 / P0.10.3 selection review (2026-10-10):** Growing position indexing rejects; growing-axis
  unbind is supported (sparse backward above), while first-step coefficients reject.

- **P0.10.3 keyword tuple inputs (2026-10-10):** Fixed keyword-only unbind, chunk, and tensor_split
  source resolution; all four tuple operations have keyword-input execution coverage.

- **P0.10.1 L2 reduction review (2026-10-10):** Reject batch-position L2 before
  creating gains; feature L2 output and backward scaling checked against execution.

- **P0.10.1 / P0.10.3 execution review (2026-10-10):** Fixed cross-build tuple selectors and
  multidimensional batch-position normalization; output and gradient regressions added.

- **P0.10.1 / P0.10.3 community corpus (2026-10-10):** Five community models have trace expectations;
  ResNet records its graph-execution failure. Dependency-free regressions cover the added operations. Runtime-ID comparisons remain explicitly rejected.

- **P0.3 tested-use Adam obstruction (2026-10-10).** Proved finite-entry pairing and a cancellation witness; sign-like
  linear and depth-query derivations report noncancellation. The diagnostic uses the diluted scale. Attention backward
  remains open.

- **P0.7.2 Gaussian-conditioning Monte Carlo check (2026-10-10).** Reduced regression to independent
  observation coordinates, checked a spanning set, and added overlap and coefficient mutation tests. Entrywise SEs
  give Bonferroni thresholds targeting an approximate test-wide false-failure rate of 10^-6. Restored the parent's
  shared RNG stream to isolate rank reduction from seed changes. The original failure was not reproduced on the
  parent file under xdist (6 passed); its root cause remains unverified.

- **P0.11 Power Lines partial (2026-10-10).** Derived the engine's constant decay-horizon invariant, recorded its
  disagreement with Power Lines' final-loss fit, and exposed the extra iso-horizon assumption. Equivalence to
  final-loss-optimal decay and arm-D / arm-N GPU validation remain open.

- **P0.2 Gaussian value identity network check (2026-10-10).** Resample value matrices with embedding/query/key
  draws fixed and check `GaussWitness.Z` per conditioning draw and head. In-memory network corruptions that move
  energy between heads or conditioning draws are rejected.

- **P0.2 Gaussian attention H-free value constant (2026-10-09).** Conditioning away from the independent Gaussian
  value rows removes the operator-norm head factor: the witness now proves `K_Z = 8`, independent of heads and tokens.
  The numerical check keeps every conditioning-draw/head pair and applies the proved truncation event.

- **P0.2 growing-head concentration, Lean-only step (2026-10-09).** A fourth-moment Markov/union lemma bounds `headSq`
  without independent heads. Its power-law specialization says only that for `H=k^4`, the threshold `k^3 B` has
  exceptional measure at most `k^-2`; executed trained changes do not yet supply a uniform moment bound.

- **P0.7.5 delta-rule memory diagnostics (2026-10-10).** Every shipped decay gate yields the explicit
  unresolved-assumption diagnostic for growing memory under float32. The contradiction flag fires only when the
  gate's primitive rule certifies a contraction gap for the executed dtype, including through value-preserving ops;
  a test-local gate capped at 0.5 exercises this path. Certifying a shipped gate remains open.

- **P0.11.1 Reverse audit (2026-10-09).** Added source-anchored references for DeepSeek-V3.2/V4/V4.1-Flash,
  Kimi K2/K3, AttnRes, StreamingLLM, GPT-OSS and McCandlish; checked every guarded attribution and recorded the
  StreamingLLM, mHC normalization-order and full-run noise-scale corrections in findings. Recorded attribution corrections and added mutation-tested audit regressions.

- **P0.8.4(a) TP claims bridge (2026-10-09).** The TP limit calculator reads its sum, Frobenius and fan-in exponents
  from claims; every consumer has a perturbation test; the remaining unbridged rules are listed in `tp/claim_bridge.py`.

- P0.8.4(d–e): tightened rule-model classification and audited unconnected flags; map regeneration pending.

Completed todo items, moved out of `docs/todo.md` so it lists only open work. Newest first within each section.
Item numbers are the todo's (P0.1, ...), which are kept stable. Details are in `docs/findings.md` and
`docs/formalization.md`.

- **P0.3 attention-backward groundwork (2026-10-09).** Added a Gaussian damped-Adam lower bound, retaining Adam ε
  and its positivity side condition. The shipped update is tested against a summed-outer-product
  reference. The exact centred softmax derivative was already proved and tested, including its zero derivative for a one-key row. This does
  not certify the 7 attention coefficients: their softmax-dependent backward signals still need the quantitative
  joint-law lower bound recorded in `docs/todo.md`.

## Maintenance
- Adam repeated batches: proved exact coordinatewise deduplication and the mixed-time degree-one empirical-average limit for all five trained quantities (`adam_batch_dedup_quantities`, `adam_batch_tanh_weighted_limit`).

- **P0.7.4 depth-assumption provenance (2026-10-13).** Derivations state the depth-coherence policy only when an op
  reads a growing depth sum; fixed-depth graphs no longer overstate that dependency.

- **P0.7.4 policy/structure boundary (2026-10-12).** The graph-derived tied/untied selector is regression-tested for
  depth-push and hyper-residual graphs; the selected whole-channel PROP reading is documented and Lean-checked only as
  a stated conditional policy. An external, unverified width-first proof supports the full untied PROP channel at one
  step; grown terms affect its constant, not its exponent. Multistep and joint-ray validation remain open in `todo.md`.

- **P0.7.4 (2026-10-10):** audited gradient-history search and corrected shared-parameter control; see
  [findings](findings_log.md#2026-10-10--hdepth-shared-control-correction).

- **P0.7.4 Muon first-step regression (2026-10-10).** Checks the shipped rank-one closed form and rejects zero
  Newton–Schulz iterations using normalized Nesterov input. The Lean witness and derived group-rate validation remain open.

- **P0.8.6 search-certificate build fix (2026-10-09).** The Lean checker now uses the derived row equality directly,
  avoiding the reduction blow-up that prevented generated search checks from evaluating; Python runs a transcription
  of the kernel acceptance logic over every generated search. Search-checker soundness remains open in `todo.md`.

- **P0.5 TP epsilon consistency (2026-10-10).** Finite and limit paths share engine-scale `BASE_EPS`; convergence
  passes it explicitly to both. Paired small-epsilon checks select the same regime; `unit_scores` checks every changed
  row's orders, verdict and step-two recovery. Retained lower-order damping applicability remains open.

- **P0.9 G1 (2026-10-10).** Coefficient certificates consume a derivation callable, optimizer descriptor and gauge
  directly; each case declares its base-lr range (default [1e-4, 1/4]), checked against every positivity side
  condition with an explicit error on failure. Unsupported transforms leave explicit undetermined targets; no
  architecture-, role- or optimizer-name dispatch. Generated Lean unchanged.

- **P0.10.3 frontend execution (2026-10-09).** Broadcast expansion, feature-slice selectors, singleton axes and
  generated embedding IDs execute; torchvision ViT and the Llama dump cases pass the default check.

- **P0.10.4 Rules-as-data provenance (2026-10-08).** Opt-in per-coefficient ablation sensitivities and failed-alternative
  diagnostics round-trip; default exports do no re-derivation.

- **P0.11.1 (2026-10-08).** Qualified unavailable-source attributions and added audit regression checks.

- **P0.2 T14 E grown-delta completion (2026-10-08).** The rule model's normalized residual step now carries its
  grown-part bound through the shared depth sum; concat's parameter-independent delta is proved to contribute zero.

- **P0.5 Adam exact-zero gradients (2026-10-09).** Adam states `adam_eps_above_noise` only when structural onset finds
  an exactly absent initial gradient. Adafactor uses squared-gradient units and does not inherit it. TP finite checks
  default to engine-scale damping; callers select other epsilon-to-noise regimes explicitly.
- **P0.5 Init coherence under unit scaling (2026-10-08).** `provenance.init_coherence` now reaches each forward
  contraction rule by structural tensor identity, including through axis projection. Three-width shipped-path checks
  confirm the zero forward exponent for a tied GPT head and shared-QK scores; their T9 propagation exponents remain unchanged.

- **P0.9 G4 (2026-10-08).** Moved attention execution, visibility, sink and moment math from shared constants / torch ops
  into their owning primitives.
- **P0.9 M2 (2026-10-07).** Imported AttentionLimit's generic/real network equivalence and axiom-scanned its five theorems.
- **P0.9 L3 (2026-10-07).** Reduced generated `Rules/Claims.lean` to the claims read by `Rules/Model.lean`.
- **P0.9 L2 (2026-10-07).** Initially gated broad imports behind a shared subset; the 2026-10-13 import-memory work
  subsequently replaced that subset with focused per-module imports.
- **P0.9 T8 (2026-10-07).** Reformatted the frozen execution rules with one parameter rule per line, with parsed JSON unchanged.

- **P0.11.3 Gain learning-rate theory (2026-10-07).** Independent-cotangent first-step gain theory and a robust
  shipped-path exponent check added; see findings 2026-10-07. Initialization-dependent losses, trained-weight theory,
  and transfer remain open.

- **P0.11.1 Reverse-audit fix-up (2026-10-07).** Labelled unavailable McCandlish and DeepSeek-V4.1-Flash sources
  unchecked and made the nGPT row-sphere and normalized-stream wording consistently an engine interpretation.

- **P0.11.7 Depth leads (2026-10-07).** Recorded the hybrid Transformer-SSM no-depth-scaling observation; corrected
  single-author Hayou WD(II)'s theorem and rates to compare matching finite indices, distinct from Hayou--Yang WD(I).

- **P0.11.5 Stated assumptions from Tensor Programs (2026-10-07).** Dense random linear rules now report the
  vanishing Ż-term and Simple GIA Check assumptions through their primitive hook.

- **P0.8.5 Rule-model drift.** Already closed by T14 E (f27eefb): the grown-part term is in `Rules.forward` with its
  soundness and a branch-coverage gate; the stale todo / checklist entries were removed (2026-10-07).

- **P0.11.2 Paper-note contradictions (2026-10-07).** Corrected or marked as interpretation every listed note against its source-anchored paper transcription reference.

- **P0.9 / P0.7.5 Python follow-ups (2026-10-07).** Ported nondegeneracy dual selection to `lp.Polyhedron`; clarified infeasibility messages. UD10 is deferred during the frontend rewrite.

- **P0.11.4 Router rule (2026-10-09).** Added fixed/growing-expert derivation tests and paper references, then
  represented MSSP Regime III's jointly growing active count. Its SGD LR and Adam epsilon agree with the engine once
  $K$ grows with $M,N,N_e$; the earlier disagreement was a differing fixed-$K$ assumption. See findings 2026-10-09.
- **P0.8.6 runtime search certificates (2026-10-08).** Exact verification reconstructs each leaf request from its split
  path, checks feasible leaves and infeasibility witnesses, and checks the returned point's pins, root feasibility,
  disjunctions, and objective coordinates against the best verified leaf.
- **P0.8.6 Lean runtime search certificates (2026-10-09).** The generator renders retained exhaustive split trees,
  feasible LP leaves and Farkas-empty leaves for kernel evaluation; the enforced pre-norm union case is again in the
  solver corpus, whose existing uniqueness theorem bounds the returned objectives over the full desiderata union.
- **P0.8.6 search-certificate hardening (2026-10-09).** Search leaves are bound to the root's exact pin indices and
  values (including infeasible leaves), generated checks use kernel reduction, and every generated search theorem is
  included in the axiom scan. The standalone search-checker soundness theorem remains open in `todo.md`.

- **P0.10.5 package check (2026-10-13).** `tools/package_check.py` builds both artifacts from HEAD twice (wheel
  byte-identical, sdist content-identical), checks they ship exactly the tracked package and that wheel metadata embeds
  the sdist README, and installs each into fresh venvs. Torch installs run the README workflow; base installs run its
  marked torch-free derivation. Focused archive, reproducibility and provenance tests cover the release gates.

- **P0.10.5:** declared public exports, deferred heavy imports, and added a tested library workflow. Import median:
  0.957 → 0.348 s on Python 3.14.

- **P0.10.4 Rules as data (2026-10-07).** Versioned JSON round-trips exact coefficients, reference sizes, and stated
  assumptions. Per-entry assumption provenance remains open.
  No exponent is undetermined; base constants are undetermined by construction, as stated once in the schema docs.

- **Weight-decay equilibrium under momentum; attributions (2026-10-06, separate session; findings).** Claim part (d),
  the correlation factor K, the Malladi / Complete(d)P attributions, and CLAUDE.md's ε ∝ B^-1/2.
- **PR #4 review fixes (2026-10-06, four rounds).** Tied parameters shared in the TP limit; `step_constants` rejects depth ties
  and output-scaled metadata ops (softmax attention under the unit gauge) with explicit errors, keeps correlations at any size and
  reports input-law overrides; fading dropout and dropout on attention probabilities in training raise (eval forwards the notes);
  group constants are probe-free; desiderata enforcement is all-or-nothing and the fallback is reported (priority /
  minimum-violation optimization is not implemented, todo P0.7.5 follow-ups); structured LP error reasons. The open parts moved
  into P0.7.5 follow-ups, P0.7.6.5 and the Dropout item.
- **GPU validation queue (2026-10-04 to 10-06).** Frontier replicas (V4 / V4.1 / K3 width, experts, mHC depth), the LoRA
  sphere diagnosis and a 25M-parameter GPT run; experiment scripts reviewed and smoke-run on master. Findings
  2026-10-06; follow-ups in P2.17a-b. Closed by it: the mHC L^1/2 growth measurement (the bound is not attained at
  base_res = 0).
- **Execution-layer fixes from the repository review (2026-10-05).** Frontend: per-use gauge multipliers and `free`
  factors (P3.19a), any-order setup, structural parameter dispatch with a stated assumption, pretrained parameters
  kept by `init_` and guarded against gauge changes, functional norm arguments checked. Codegen refuses rules that
  are not a plain step. Validation: exhaustive, NaN-safe conformance; norm ε-dominance stated. Findings 2026-10-05.
- **Optimizer executor fixes (2026-10-05, review).** Group `weight_decay` is executed on free groups (theta <- theta (1 - lr wd),
  AdamW's convention, `param_groups(base_weight_decay=)` renders the rules) and refused on spheres; SOAP's second-moment
  convention at a basis refresh is documented as a stated approximation and pinned by a test. `load_state_dict`
  refuses saved groups that put weight decay on a sphere.
- **P0.9 Maintenance pass (2026-10-04).** Faster, leaner, no dead code, losing nothing: the behaviour dump stays
  byte-identical except for the removed features (their golden blocks are the only diff), no test assertion or Lean
  theorem is lost. Totals against master 966e6f8 (same machine, back to back):
  full pytest serial 4561 s -> 1667 s, `-n 8 --dist loadfile` 1387 s -> 334 s (master: 3 order-dependent erf-bridge
  failures under xdist, fixed here); 3439 -> 3443 tests, all passing, none skipped (Lean on PATH); 198 files,
  +3085 / -4130 lines (tensor_engine -193 net, experiments -951, execution golden -622, Lean -209 dead lemmas; the
  solver certificates are +613 lines but 5% fewer bytes and ~2x faster to check).
  - **Must-fix defects.**
    - M1 (3322b6e): the Lean axiom scan allows only propext / Classical.choice / Quot.sound (it accepted any axiom but
      `sorryAx`); no violations in 1514 theorems, and the build fails on a `sorry` warning.
    - M2 (3322b6e): a reachability test (every `.lean` under `formal/TensorEngine` is reachable from a lake root or the
      `--run` list). `Proofs/AttentionLimit/NetGenEq.lean` is the one known orphan: it compiles, import deferred (todo P0.9).
    - M3 (0d06d75): regression test that `x.detach()` and `torch.detach(x)` trace to `stop_gradient` (clone stays the
      identity).
    - M4 (6333add, bea94bc): a param group naming no transform is a `ValueError`, not a silent Adam
      (`LEGACY_DIRECTION` removed).
    - M6 (5a758c5): packaging: `find` packages (subpackages included), `dev` and `experiments` extras (`mpmath`, `pytest-xdist`; `matplotlib`).
    - M7, M8 (9e84ee0): the dead "ATTAINS not present yet" skip and the dead `l2_shift` import fallbacks removed.
  - **Speed.**
    - S1 (8f9836c), S1b (ba6c268): the positivity fixture 409 s -> ~10 s (cached holder scan in `tests/patching.py`, one op
      per signature).
    - S2, S2b (3322b6e): one batched axiom-scan `lake build` and one session-scoped `rulecheck` build:
      `test_claims.py` 563 s -> 26 s (quiet machine).
    - S3, S4, UD1 (ca61491, b8bd67e, eed2e75): the solver's LP loop memoised within one `derive` and run on one
      persistent HiGHS model (`highspy`, now a runtime dependency): derive 5-20x faster (`hdit_graph` `derive_for` ~10 s -> ~1.4 s).
    - S5, S7, UD2 (121add2, 1c02cd0): `tests/conftest.py` with `lean` / `slow` / `reference` markers and one shared
      `one_thread` fixture; `-n 8 --dist loadfile` is the documented default (README).
    - S6 (b1f6b6a): `test_hdit` derives the two HDiT depth graphs once per module.
    - L1 (389176f): solver certificates, one `def` per witness / ray, sparse points, `checks` derived from
      `unique_checks`, controls once in `Check.lean`: TransformerAdam 241 s -> ~60 s CPU; the ten files ~563 -> ~280 s.
    - LC1 (f5e8403): 38 dead Lean lemmas removed (-209 lines).
  - **Removals** (user decision 2026-10-03; every findings entry whose code went has a restore pointer
    `git show <hash>^:<path>`):
    - U3 (3171719): `ChainOptimizer` and the `kind` group key (the transfer experiments run `EngineOptimizer` on free
      groups, step for step identical, verified before the deletion);
    - U5 (c860a3f, 87ea5b7): `sphere_groups.py` / `sphere_relative.py` ran the shipped `EngineOptimizer` (both since removed);
      `coord_check_mlp.py` and `torch_bridge.init_` / `multipliers` removed;
    - U6 (f7e4a9c): `experiments/depth_dilution.py`.
  - **Dead code and sharing:** D1 (5bf866f, 8936166, 66d6554), D2 (69a8a6f, ba6c268, 9e84ee0), D3 (4678c24), D4 (9379b34),
    D5 (66d6554), G3 (c375b05: accessors for the multiplier convention); test dedupe T1 (8381b27) and T7 (8ccb6b1);
    UD8 (95bca68: `depth_decomposition.py` under a `__main__` guard). Lane-C items (after cloud wave 1 merged): T4 (dca3639:
    `tests/adam_programs.py`), T5 (942d36d), T2 rest (80701c5), S7 rest (28e44fa), D1 (9d78ead: `constants.attend_rms`,
    an unused `tp/program` parameter), stale generated Axioms headers (f972417), and an mpmath precision leak between
    test modules (beba616).
  - Deferred items and follow-ups: todo P0.9.

- **P0.9 LC1 leftovers (2026-10-22).** Removed 87 unused Lean declarations from the deferred program,
  GELU/CDF, wave-1, T13 and T14 modules (-489 source lines); all affected importers rebuild.

- **P0.9 maintenance follow-ups (2026-10-11).** Shared the behaviour/rulecheck op grid and pre-norm test scaffolding;
  finished the T2/S7 test cleanup; moved the model zoo into `tensor_engine.model_zoo`; centralized claim exports and
  Gaussian quadrature; moved transform execution onto transforms while preserving torch-free imports; and made
  manifold names `StrEnum`s with plain-string, weights-only-safe optimizer state.

## Verification and theory

- **Tensor Programs master theorem (2026-12-12).** One Gaussian resampling law, off-rank stage induction and
  envelope LLN cover local class 𝒜, jointly PL and piecewise programs under rate-ideal pivot control.
  Moment-free, reuse, transpose and fresh-matrix limits are specializations; see P0.4 in `formalization.md`.

- **All-orders gauge-cone implication refuted in general** (P0.7.5, 2026-10-22).  An exact three-variable LP has a
  finite lexicographic maximum outside the engine solution's certified one-sided gauge cone.  Shipped solves remain open.

- **Cloud wave 2, theory and formalization results** (2026-10-04/05; findings entries "cloud task T8" ... "T12"):
  - **T8, uniqueness part 2** (P0.7.5; follow-ups remain in todo):
    - both anomalies explained and pinned by interventions (`tests/test_uniqueness_anomalies.py`): grouped K/V removes the
      attention branch's depth trade-off on depth alone because the norm after K reads an input whose exact scale is not 1
      (the saturated bound has no mu in it), and the slack of 1/2 on depth + width brings the trade-off back; nGPT's bounded
      `sigma[unembed]` trade-off is bounded by logits at init (n^-1/2 or Theta(1)), and no stable point of the model has
      logits growing as sqrt(width);
    - the two implicit desiderata are constraints (`Assumptions.desiderata`, `tensor_engine/desiderata.py`; nondegenerate
      reads, non-lazy tensors; attainment read from `Claim.unattained`); `derive` reports undetermined objectives,
      gauge directions, degenerate, lazy and unmet tensors;
    - Lean: x* is the engine-order lexicographic maximum over the rows plus desiderata for 11 certified derivations / 51
      solves; `pivots_first` and 58 one-sided gauge directions are certified (`Uniqueness.Sound`,
      `Solver.<Name>.unique`); the all-orders claim remains open for shipped derivations;
    - alpha = 1 follows from non-laziness given the stated depth alignment (incoherent alignment gives 1/2);
    - the highspy port of `uniqueness.py`.
  - **T9, the propagation reading derived** (P0.7.1; remainders in todo):
    - `rules.propagation_gain(fi, fo, share)` proved sound at finite width for any share (`propagation_split` and the node
      theorem `nodeHyp_linear_split` with instances at a share below 0, one with a nonzero built part);
    - the share derived from the graph (both orientations of the weight, a damped / extrapolated fixed point with one
      solution); `Assumptions.delta_propagation` removed; pre-registered predictions in `tests/golden/propagation_preregistered.json`;
    - engine finding 7 explained; tied heads, shared QK and GQA's K / V unchanged at the exponent level; GQA K / V init n^-1 is
      the stable one (GQA-muP's n^-1/2 breaks at width ~ 1/b);
    - depth-tied blocks (`Graph.tie_depth`, `Assumptions.depth_tied`, per stream; engine finding 8) and the coherence of sums
      over repeated uses (`copy_axes(op, repeated=True)`, `copy_common`) derived; the Lean rule model carries them (`depthTied`,
      `copyCommon`, `forward_residual_tied_sound`, `backward_expand_sound`).
  - **T10, the master theorem with dimension classes and per-head blocks** (P0.7.2; remainders in todo; area `Blocks`, 40 claims):
    - exact embedding of block programs into the square program (`block_embedding_exact`), master theorem, moments, moment-free
      theorem, square case as a corollary; the exact class-level adjoint identity and the activation-expansion closed form
      d E[act'];
    - per-head attention at fixed head_dim (MHA, GQA, MQA with a random limit), its backward pass, nondegenerate witnesses, the
      random stream with any kernel and W_O;
    - trained limits: T steps of one attention layer with frozen stream / readout (executed-run equality, gradient correctness,
      attention weights move), one step with every parameter trained;
    - MoE: smooth and moment-normalised gates, the piecewise master theorem, top-k MoE at init with the no-tie hypothesis
      proved, shared router (random limit), one SGD step of the top-k layer (executed-run equality, a.s. gradient).
  - **T11, first-step constants from the limit** (P0.7.6, step 1 and partly step T; remainders in todo):
    - claim area `StepConstants` (8 claims, proved: Gaussian atoms, first-order gains over the executed ops, the exact chi mean,
      the coherent and sign function-space laws, softmax backward, the readout's Wishart anisotropy);
    - `step_constants` composes them through a graph (`DataLaw`, `SpectralProbe`), with the measured counterpart
      (`validate.measure_first_step`); the RMS function-space step per class is predicted to 0.89-1.18 of measured for Adam at widths
      64-512 and Muon / HyperP's hidden class rises 0.70 -> 1.02 / 0.95 (four mechanisms: readout anisotropy, Stein-divergence
      coherence of spectral steps, cross-parameter overlaps, the population gradient);
    - the TP limit's per-step cost is constant (incremental Gaussian conditioning).
  - **T12, Tensor Programs limits for every primitive and dropout leftovers**:
    - `Primitive.limit` for every registered primitive (`NO_LIMIT` empty, a value check per kind); the limit's Monte Carlo residue
      removed at its source (parts of different parity, null-calibrated resolution with a derived threshold, `tp/nulltest.py`);
    - the four frontier replicas against the limit: no TP-larger row and no saturation (classes A, D explained and stated, class C
      fixed in the engine); T9's two recorded contradictions resolved (`test_propagation_prereg.py`);
    - frontend tracing of `nn.Dropout` / `F.dropout` / drop-path / attention-probability dropout, the dropout limit and
      nondegeneracy rows, the attention-probability dropout's sequence-length rule (composed from existing rules).
- **PR #3, formal side** (2026-10-04; findings "Noise-scale claim, weight-decay principle, codegen, formalization map
  (PR #3)"):
  - **Noise-scale claim:** claim `gradient_noise_scale` (McCandlish's quadratic-model result for SGD: exact expected
    change, unique minimiser ε* = ε_max/(1 + B_noise/B), the steps / examples hyperbola); `sde.regime` and
    `TrainingScale.measured` derive the noise / signal regime from it. The Adam version is an unproved extension.
  - **P0.8.4 formalization map:** `docs/formalization_map.md`, generated by `tools/formalization_map.py`.
    Headlines: single-source 7% of the hand-written lines (26% of the claims), rule model 27% (sampled differential
    test, not proved; classified by statement evidence, which is generous), engine-related 33%, research 34%.
    Follow-ups stay open under P0.8.4 (a)-(e).
  - **Schedules claims** `gradient_noise_scale` and `weight_decay_equilibrium` proved
    (`Proofs/SchedulesNoise.lean`, `Proofs/SchedulesWd.lean`); `claim_readers` also scans `sde.py` and `calculus.py`.
  - **TorchLean / FloatLib spike:** FloatLib builds against Lean / Mathlib v4.34.1; TorchLean needs Linux / WSL
    (todo P3).
- **Cloud task T14** (2026-10-04, five parts, reviewed):
  - A: attention step 2 as a limit theorem;
  - B: the Gaussian attention witness for any T, H ≥ 2, with event mass at realistic widths;
  - C: `contract_init_forward` conditional on the input, covering the self score;
  - D: activation suprema proved, and the coefficient enclosures tightened by up to 10^12;
  - E: the Python-Lean rule drift closed, and a per-branch coverage gate.

  Findings 2026-10-04.
- **Cloud wave 1, theory and formalization results** (2026-10-03, PR #2; findings entries "cloud task T1" ... "T4"):
  - **T1, depth α on both sides** (P0.7.4 first case; P0.2 / P0.4 items):
    - pre-norm stack, forward: the stream's increment is Θ(L^(1-2α)) with explicit constants
      (`prenorm_init_depth_theta`);
    - one step: `prenorm_depth_incoherence`, an exact decomposition with a bound conditional on the incoherence factor κ
      and a backward bound D (numerically void at ε = 1e-12);
    - trained, α = 1: Adam and Muon (`prenorm_muon_trained_alpha_one`, the Muon witness is the zero history) and learned
      norm gains absorbed into the reading layer (`prenorm_gain_*`, Adam or Muon matrices, Adam gains);
    - ε = 0 in training under HPOS, discharged only at t = 0 (`prenorm_t_steps_eps0`);
    - α = ½ trained: HDEPTH / HORTH hold for weight-independent (sign-symmetric) histories, `prenorm_hdepth_from_symmetry`
      and `*_half_sym`; for gradient-based training HDEPTH remains a hypothesis (open, P0.7.4);
    - the depth recursion for arbitrary sublayers (`substack_*`, `mixed_*`) with the MLP sublayer's bounds proved and the
      attention sublayer's as a stated hypothesis (proved since P0.2);
  - **T2, attention theory**:
    - a Gaussian witness with nonzero attention weights for the trained attention theorem
      (`trained_attention_gaussian_witness`, V = H = T = 2) and the probability of its norm-input lower-bound event
      (`trained_attention_lower_event`; proved but vacuous at realistic widths, below ½ only near N ≈ 2^24);
    - the closed form of the step-2 scores of the μP attention limit, as arithmetic on the hand-derived formula
      (`attention_step2_closed_form`); T14 A1 proves it is `attnMomStar (sc 2)` and nonzero (`attention_step2_limit`);
    - Adam's first update calculus (`attention_adam_first_step`);
    - the `unit_scores` puzzle (P0.5) resolved: the limit says r^0 from step 2, r^1/2 is the symptom of an uncompensated lr.
  - **T3, optimizer limits**:
    - P0.7.3, the sign / Adam first step at K > 1 positions in a Gaussian leave-one-out model (area `AdamPositions`):
      P_eff = S_qq w / γ² derived, the engine's law holds exactly in that model (near-definitional; a trained network's
      P_eff is not addressed);
    - rank-capped Muon (`muon_rank_cap`);
    - repeated-input outputs in singular-Gram batches for Adam and Muon (`adam_batch_dedup`, `muon_batch_repeated`),
      plus Adam's conditional convergence transfer for arbitrary trained-network observables;
    - arbitrary fixed per-sample weights in the batch SGD limit, via its existing sample-indexed loss derivative, with
      an unequal-weight exact execution test.
  - **T4, coefficient certificates 74 → 83 of 92**: kernel-checked interval certificates under stated readings (not
    "nonzero for the network"; some lower enclosures are tiny); new Lean claims `fixed_norm_output_lower`,
    `smooth_shift_lower`; 9 left (todo P0.3).
- **P0.7.5 Is the parameterization unique?** (2026-10-03, PR #1)
  - What was built: `tensor_engine/uniqueness.py` (`report`, `undetermined`), uniqueness certificates in
    `claims/solver_certificates.py`, and Lean `uniqueness_certificate` plus `Solver.<Name>.unique` for 10
    derivations.
  - Answer: no. Face uniqueness holds but is vacuous, and order independence fails in every single-axis solve.
    - Width: a rescaling gauge between consecutive layers; upstream-first means "hidden tensors Θ(1)".
    - Depth: α = 1 vs α = ½ is decided by the order block-mu-before-multiplier, i.e. "blocks not lazy".
  - Findings 2026-10-03. Follow-ups are in todo P0.7.5.
- **Formalization round 5** (2026-10-03):
  - the trained pre-norm stack with depth growing: α = 1 unconditional, α = ½ under the explicit HDEPTH hypothesis;
  - `prop_depth_alignment` is now a stated assumption;
  - the trained attention block: head_dim growing; heads growing, with per-head bounds as hypotheses;
  - a nonzero-history MLP witness;
  - column lookups with a growing one-hot dim (bug fixed);
  - pre-norm residual programs in the limit;
  - several heads with a trained embedding;
  - Adam + relu for any β1;
  - "attention learns one step late" proved for steps 0 and 1.
- **Formalization round 4** (2026-10-03):
  - the trained 2-layer MLP (Adam, Muon) without gradient independence;
  - update actions and the attention / residual bundles from claims;
  - the size convention fixed (SizeTheta plus growing-ray witnesses);
  - batches (SGD, Adam, Muon), Adam + relu, norm, residual and attention programs;
  - degree-p tests, no-atom, rates;
  - dropout in the rule model, and the dropout backward fix.
- **Formalization rounds 1-3:**
  - about 150 theorems;
  - LP certificates;
  - Lean-vs-torch differential tests;
  - the Lean rule model plus its differential test;
  - the TP master theorem staged through NETSOR⊤.
- **P0.5 TP limit calculator and derived alignment** (2026-10-01): `tensor_engine/tp/`, `provenance.py`.
- **Sigmoid rule fix.**

## Engine

- **Generality audit g2 (2026-11-09):** the score statement and per-head bias invariance read the contractions behind a
  scale (`pairwise_contractions`); every routed parameter's weight gradient counts its k / N share (`weight_gradient`).
- **Task 105 engine (2026-11-10):** attend reads its score-value covariance, o ~ max(m^½, sd(logits)·P^½) v, over one
  normed shared input of fresh Gaussian q, k, v maps, on an allow-list: every op from the input declares an exact carry
  (`Primitive.overlap_carry`, `overlap.overlap`; `Assumptions.across_overlaps`, `RuleSet.reads_logits`); the #147 issues
  vanish where it decides, at the exponent level (lower bound verified on paper, P36 E1; not certified).
- **P0.10.3 (2026-10-09):** grouped/depthwise conv, hard activations and functional pooling; Conv2d, fixed tables,
  physical layouts, rotary signs and `F.linear` / `F.embedding` / `F.layer_norm` execute in `GraphModel`;
  `nn.MultiheadAttention` (self-attention), indexed repeated blocks and the `torch.export` path; torchvision ViT
  checks at two widths and depth 3. What would give a wrong graph is rejected before graph return.

- **P0.10.2:** module conformance checks width/depth coefficients and detects incorrect init and depth factors. Tests:
  `tests/test_module_conformance.py`.
  Every `Check` reports the slope's standard error from the seeds (`Check.se`, delta method, relative variance pooled
  over sizes; NaN with one seed); gating unchanged.
  Release-model features, tested on small modules (the DeepSeek / Llama replicas are only run by hand): masked `-inf`
  scores leave the measured delta, top-k selections are held fixed through the measured passes, `objective` outputs
  enter the loss, layout steps of fused attention are measured through their node only for the quantities they keep exactly
  (a reshape: all; an expand: value and change; an offset: change and gradient; a scale or slice: not aliased), gradients
  only where the node has one gradient-carrying consumer, and `allow_unobservable=True` lists the rest in `result.unobservable`.
  Fused SDPA's scores / probs and the shared key / value copies (SDPA `enable_gqa`, broadcasting matmul) are recorded on
  an explicit reference path (`fused_reference`, `Traced.internal_nodes`) that the measured passes execute, checked equal to
  the fused op (value and one vector-Jacobian product, float64) at each pass.
  `ratios` (of the trace's base size) is per axis (a sequence, or a mapping overriding some axes); a stack is measured
  from 2 blocks, as a one-block stack has no in-stack update upstream of its first block. Every top-k selection
  (keymask, route: `torch_ops.select`) is held through the measured passes in both executors.

- **Cloud wave 2, engine results** (2026-10-04/05):
  - **T8:** the desiderata solver (`desiderata.enforce` / `split`, accepted only if exact, else the pure order is kept and
    `unmet()` says so) and a pinned SP init is non-lazy; the derivation dump is byte-identical.
  - **T9:** the propagation derivation (`provenance.built_parts`, `solve._derived_propagation`), depth-tied blocks and copy sums
    derived per stream / sum; the stated entries `depth-tied blocks` and `common part of copy sums`.
  - **T11:** `Primitive.first_step` / `Transform.first_step`, `step_constants.py`, `use_kernels.py`; the key bias's structural zero from
    `Primitive.invariance` (softmax shift invariance; consolidated with T12's copy-symmetry zeros in the integration pass); a rank-deficient gradient's null directions stay zero in spectral first steps.
  - **T12:** fixes: `torch_ops.gain` over a leading feature dim was multiplied along the wrong axis; feature slices are executed by
    the frontend; `GraphModel` runs traced graphs; SGD is sized by the larger of the init-scale and training-scale gradient
    (`ParamResult.grad_peak`, stated `SGD_PEAK`); `onset.first_block_null` derives the exact first-block zeros of identical stream
    copies; stated `DISTINCT_STREAMS` and `INTEGRABLE_READ`.
- **PR #3, engine side** (2026-10-04):
  - **P2.16 weight decay, theory:** `Optimizer.weight_decay` computes from the claim `weight_decay_equilibrium`; the
    radius is a choice (`parameterize(decay_radius="update" | "init")`). The default "update" reproduces the old lr·wd
    invariant by arithmetic; "init" carries the equilibrium-radius principle. One principle on the batch / duration axes
    too (`sde_weight_decay`). The wd-transfer GPU experiment and the default-reading decision stay open (todo P2.16).
  - **P3.19 codegen:** `tensor_engine/codegen.py` writes a standalone torch-only module with the init (bit-identical
    to `Traced.init_`), param groups (optionally with weight decay), the `free` modules' derived factors and the marker
    multipliers; `tests/test_codegen.py` checks exact reproduction in a fresh interpreter. It found the frontend gap of
    P3.19a (done, above).
  - **Review fixes:** envelope sums are Cartesian per kind (a fix for Adam with `positions=`); `sde.regime` rejects
    NaN / non-positive inputs and breaks ties explicitly; one `DecayRadius` beside the calculus; one `Traced.init_plan`.
- **Cloud wave 1, engine results** (2026-10-03, PR #2):
  - **T3, Muon's rank regime as an option** (engine side of P0.5): `Orthogonal(rank="auto")` takes R from
    `ParamGeometry.uses` and the regime follows from min(R, fan_in, fan_out); the default stays "full" (decision open).
  - **T4, quadrature:** `constants.gaussian_mean` / `act_rms` are now composite Gauss–Legendre (relative error ≤ 1.2e-16
    vs mpmath at r ∈ {0.01 ... 30}, accurate at every scale); the old P0 item "inaccurate for input_rms ≳ 4" is closed.
    The execution golden's last-digit changes were regenerated on the reference machine (commit bea74dc).
  - **T5, LoRA and pretrained graphs** (the done parts of "Frozen / pretrained parameters"):
    - the TP limit represents fixed-dimension CLT outputs (`LimitModel(fluctuations=True)`), so LoRA's adapters move in
      the limit;
    - LoRA's A init n^-1 is the maximal stable init in a stack (the engine's first-step shortfall closes in ~10 steps;
      Kaiming A is lazy or unstable);
    - free multipliers are pinned to the pretraining derivation (`Graph.freeze(..., pretrained=...)`,
      `solve._pretraining`; no natural graph differs);
    - `rules.forward` includes a pretrained weight's grown part, and a pretrained parameter's structure and rank cap are
      carried from its own derivation.
  - **T7, SOAP's spread from theory:** `Rotated(decay=...)` derives the spread from the gradient covariance's spectral
    decay (`gradient_spectrum`, spread = clip(2 (1 − a), 0, 1)); the decays themselves stay structural inputs (item 21).
- **Frontier architectures** (2026-10-03, branch `frontier-arch`): research notes for DeepSeek-V4, V4.1-Flash and Kimi
  K3 (`docs/research/frontier_*.md`); claim areas Routing, StreamMix, Recurrence, Compression, DepthMix, UpdateNorms
  (general primitives and transforms, Lean proofs); replicas in `experiments/models/` that trace along width / depth /
  experts and derive under Adam, Muon, HyperP and the published optimizers; coordinate checks; lr transfer along width
  on the V4 replica; fix: Muon stream gradients and eps no longer grow with the number of experts.
  - **Calculus follow-up (2026-10-11):** UnitRMS uses each independent stacked block's max fan (the existing executor
    is correct; a conformance test rejects the flattened fan), and ScoreClip maps per-coordinate factors through
    flattened projections according to conservative per-primitive coordinate rules, so a scalable operand clips scores
    with a decoupled shared component without an optimizer-level operation or model case.
- **Dropout** (2026-10-03):
  - `primitives/dropout.py`;
  - noise channels via `rules.noise_assumptions`;
  - `Derivation.noise_ratio` / `noise_target`.

  Findings 2026-10-03 "Dropout scaling derived".
- **P0.9 fading drop-path limit (2026-10-22).** For a fixed batch and `-1/2 <= e < 0`, the TP limit keeps the
  typical-path rescale at twice the fading noise-ratio exponent through forward and reverse mode; more-negative
  exponents exceed the series window, and growing-coordinate masks remain rejected.
- **Frozen and pretrained parameters** (2026-10-02):
  - `Param.trainable` / `Graph.freeze(pretrained=True | optimizer)`;
  - the frontend reads requires_grad and `trace(pretrained=...)`.

  Findings 2026-10-02 "Frozen parameters" and "Pretrained frozen parameters".
- **Solver order for representative blocks** (2026-10-02): a stream's change is maximised before the block that reads
  it (`solve._objective_order`). Findings "Unrolled maximality order".
- **`solve.MAX_STREAM_ITERATIONS` 20 → 200** (the Lean sweep reads the cap from the test;
  `tests/test_stream_sweeps.py`).
- **P0.1 Generality audit and refactor** (2026-10-01 to 2026-10-02). Findings "Generality refactor: fixes" and
  "(registry)".
  - **Registries:**
    - a theory registry: one `Primitive` class per op kind (`tensor_engine/primitives/`), holding its rules,
      claims, stated assumptions, structure, onset and provenance rules, execution, TP limit and `Graph` builders;
    - transforms own all their semantics: exponents, vector rule, filter, correlation map, execution
      (`newton_schulz.py`, a TP update registry keyed by transform class);
    - optimizer execution dispatched on the transform; execution and structure registries;
    - input encodings, and a softmax mask attribute.
  - **No role labels:** `param_geometry` describes each operator (input norm, fan growth). `calculus.Assignment`
    is a list of predicates on it, and the HyperP / nGPT / synthesis presets are data in `geometry.py`.
  - **Typed and stated assumptions:**
    - `assumptions.py` StrEnums: `Structure`, `Coherence`, `Propagation`, `GradientScale`, `Beta`;
    - stated assumptions (`Stated`, `Derivation.stated`, `Transform.assumes`, `Primitive.assumes`).
  - **Per-op graph data:** per-op keys / positions / dilution replace the global `Graph.seq` / `positions`.
  - **Generated docs:** claims' "Read by" generated from the registry (`claim_readers.py`), and the compatibility
    shims removed.
  - **Fixes:**
    - Sphere vectors follow the inner optimizer's vector rule;
    - `Shape.blocks` follows each stream's own depth axis;
    - frontend semantics (cos / sin / log, BatchNorm, pooling) and depth detection;
    - test fixtures moved out of the package (`tools/`).
  - **Behaviour-dump golden test,** extended to execution.
  - **Decided against:** nGPT's residual as norm∘lerp. It stays a residual variant (see
    `primitives/residual.py`).

## Validation

- **P0.7.3 P_eff diagnostic** (2026-10-09): an optional scalar-loss probe reports finite-size forward and
  roles-swapped backward P_eff for supplied examples and loss. It supports biased linears, masked activation rows
  and unused cotangent coordinates in both actions; shared weights are rejected pending their joint gradient. Zero-denominator coherence entries stay zero in the average;
  the probe avoids a use-by-use covariance matrix. Explicit zero-coherence states contribute zero before state
  averaging. The optimizer-response probe reports the exact row-aggregated squared uncentered cosine of actual
  updates. Coherence laws remain declared graph inputs (todo P0.7.3).

- **P0.10.1 Graph equals model** (2026-10-07): default tracing compares float64 base-build outputs and projected
  parameter gradients with GraphModel, using entry-local relative bounds and one global magnitude scale. Mapped gains
  and default norm epsilon are evaluated at the rendered initialization and execution dtype. Unsupported executor
  operations require an explicit opt-out; remaining work is tracked in todo.

- **P2.17c "Current beliefs" refreshed** (2026-10-04): covers formalization rounds 4-6, the uniqueness certificates,
  cloud wave 1, the frontier work, the cross-architecture reruns and the maintenance pass.
- **P0.6 Cross-architecture validation, first pass** (2026-10-02 to 2026-10-03):
  - lr transfer along width and depth on ViT, ResNet and LoRA against tuned SP / μP / HyperP;
  - 3 seeds, held-out selection.

  Findings 2026-10-02 and 2026-10-03. Open items moved to todo.
- **P1.7 γ measured** (2026-10-02): γ ≈ 0.36 (2 seeds) for HyperP (`experiments/peak_horizon.py` at 424818eea,
  removed in #58 (300de25e7)), whose duration lr the engine leaves undetermined on its hidden matrices and unembed
  (weak force), so it tested no engine prediction.
- **One param-group builder.**
- **Optimizer calculus**, and batch rules from the calculus.
- **Hardening:** conformance tests, the attention backward fix, the embedding-constant fix.

- **P0.11.6 partial (2026-10-07): SGD support condition.** Generalised the one-step μP feature-change
  limit positivity theorem from pointwise `φ' ≠ 0` to nonzero derivative on a set of positive pre-activation
  Gaussian measure. The pre-activation pushforward law composes kernel-checked Gaussian moments into positive SGD feature-change
  corollaries for ReLU (nonzero input) and GELU/SiLU (every input). This verifies the engine's width-zero feature-change computation for its independent-row one-step SGD
  training model; Adam's coupled training recursion remains open.
- **P0.8.1 partial (2026-10-08): rule-model frontier coverage.** Modelled every rule direction for the
  `depth_stack` primitive (no parameters) and added it to the differential-query coverage gate.
- **P0.8.1 partial (2026-10-08): rule-model coverage batch.** Modelled every rule direction of `stop_gradient`,
  `keymask`, and `pool`, with branch-complete differential queries and deliberate mutation checks. Pool coverage also
  exercises partially correlated values, independent activation alignment, and logits-only and bias-only changes.

- **P0.10.3 corpus (2026-10-09; corrected 2026-10-10):** community-model outcomes were recorded with exact
  diagnostics. Four corpus models trace; ResNet graph execution still fails at its final matmul.

- **P0.8.1 partial (2026-10-09): rule-model coverage batch.** Modelled depth_push, depth_read and mix, with differential and mutation tests; fixed depth-read's per-use rank resolution.

- **Finite-horizon trained Adam bounds** (2026-10-15): trained-stack matrix and gain paths and trained-attention entry bounds use the finite-horizon Cauchy–Schwarz maximum for `0 ≤ β₁ < 1` and `0 < β₂ < 1`.

- **P0.9 growing-head collapse (2026-10-22).** With fixed head count, `attend` reports a vanishing head-specific score
  part in the diagnostic channel as head dimension grows; this unenforced read is conditional on the stated
  aligned-change regime.

- **P0.11.6 partial (2026-10-22): Adam scalar moment histories.** For `B = d = 1`, a constant input and any gradient
  sequence θ, the `rsA` first moment and N² (N the square-root accumulator) are finite EMA sums with nonnegative
  coefficients. L1 telescopes the pre-activation displacement with both histories substituted and the denominator
  rewritten as the nonnegative square root of the second-moment history; all executed denominators are positive.
  The item is parked; the drift bound remains open.

- **P0.5 norm epsilon, assumptions and diagnostics (2026-10-22):** fixed-output norms retain epsilon radial terms
  exactly and report the smallest leading-monomial crossover (computed per slice); rules schema 11 exports validated `Derivation.assumed`
  values; frontier reports preserve the run configuration and measured fill without treating fill as a validity gate.
- **P0.5 TP frontier (2026-10-23):** fixed recorded offset tables have width-zero limits; Muon retains epsilon-dominated series beyond `updates.REACH` and reports their crossover.

- **P0.11 paper-reference fixes (partial) (2026-10-22):** Content-checked the repaired note citations and
  parser-checked 163/188 paper-claim fields against anchored TeX excerpts; the remaining 25 unsourced fields are
  explicitly pinned.

- **P0.9 per-block UnitRMS** (2026-10-22): derived the full-rank block constant and added structural `Param.group_dims` assignment; K3's published dimensions give the 1.31 full-versus-block factor.
- **General-S attention step-2 calculus** (2026-10-22): proved the factorisation of the hand-derived candidate polynomial,
  its S = 2 specialization, and the S = 2 witness embedded at every S ≥ 2; `attnMomStar` identification and executed convergence remain open.
- **General-S attention ordering** (2026-10-22): proved symbolic same/opposite-before characterisations for every
  forward and transposed output-use family; the general-S Gram table remains open.
- **P0.4 TailUI partial (2026-10-22):** proved closure under fixed sums dominated by one TailUI array and scalar products that are uniformly bounded or exceed one fixed threshold with vanishing probability, including the Lipschitz loss derivative of each fixed-time executed Adam output.
- **P0.4 partial (2026-10-22):** Norm-Adam finite-state unrolling, five-event construction, and conditional backward/U-row identities; run identity and limit remain open.
- **TP gaps G3/G9 (2026-11-10).** The TP limit runs `unfold`, affine spatial maps, spatial pooling and packed channel/tap storage on verified physical layouts, and lexicographic tied max pooling; unrecorded layouts are refused.
- **Verification status and the known-miss list (2026-11-20).** Every emitted coefficient carries its weakest link (`Rule.verification`: proved / derived / stated / conformance-failed / undetermined, with its uncredited claims and stated assumptions), from runtime credit data (`claims/credit.py`, `python -m tools.formalization_map --credit`); `--credit-order` ranks the uncredited claims by the coefficients reading them (`formalization.md`); every tolerated conformance or first-step miss is one entry of `tests/known_misses.py`, which only shrinks and blocks the release for the release models.
- **V4.1 replica causality (2026-11-20).** The decoder indexer's top-k could select future positions (blind test P156); masked at every ratio, every frontier replica and release executor checked causal.
- **Rank reading in the limit (2026-11-20, P157 bug class 1):** `rank="auto"` reads min(R, b_in, b_out) as its limit's
  term, the finite-size side reported as an "above" crossover; Llama wk / wv Shampoo eps L^-2 (was n^-1 L^-2).
- **Floored divisors in place of `norm eps dominance` (2026-11-23, P402).** A norm with an eps is no exact scale symmetry; its rule reads the branch its base moment selects (checked), each coefficient past the branch's crossover reported undetermined with the limit exponent as a diagnostic, attainment per side and phase stated per op, and the init output side derived on fresh rows (`measurable.Rows`); controls A, A', B, A'', C execute it.
- **Release gate 2.1 on transfer regret (2026-11-24).** The Engine passes on the held-out regret of carrying the proxy width's lr (paired, intersection-union over the target grid, sequential looks); the drift slope is a diagnostic. Gate 2.3 adds the retuned Engine at the target.
- **Release gates bound to their registered evidence (2026-11-25).** `gates.authorize` covers the calibration, the registered T / XT / X / parity runs and runs before env.sh writes anything; T and XT confirm on seeds disjoint from P's; curves, parity and target arms are read by registered identity.
- **Release evidence by recipe identity (2026-11-25).** Every generated config carries a recipe id; every release reader and `authorize` take runs only by membership in the recipe sets the current evidence registers, so stale, off-grid, partial and β-control runs enter no decision; P's and W's looks are one phase each.
- **Content-addressed release runs (2026-11-25).** A run's name is the hash of its whole config (data identity and topology included); readers take registered lr and seed points only, follow-ups wait for a complete seed-1 curve, diagnostics must be registered, and the calibration, verdicts and GO_MEDIUM carry their inputs' hash.
- **Planted-fault registry (2026-11-24).** Every check found by introspection (`tests/test_plants.py`: verdict-typed returns, `Fired` / `Passed` bools, `check*` guards, raising renderers) has a planted fault and a clean case in `tests/plants/`, each run entering the check and a guard's faults reaching its every `raise`; `use_sum_noncancellation` could never refute and now refutes cancelling uses.
- **Plant registry 2 (2026-11-25, Codex review of #447).** Checks are found by AST in every module of `tensor_engine/` and `experiments/` (nested and private ones too; exclusions are per function with a reason), the engine's own refusals are planted, and a case counts only through the check's own call: its returned verdict, its unwound exception, and the raise instruction its own frame executed.
- **Value anchors (2026-11-24).** Optimizer base constants hold at `reference`, the tuning build (`param_groups`,
  `generate`: base × F(scale) / F(reference)); init, gauge multipliers, factors and op constants at the traced build.
  An envelope whose branches move apart is refused (`exponents.moved`; hourglass merge init: 1/4 traced at A vs the
  old 1 × 1/16 via proxy B, `tests/test_trace_reference.py`).
- **Loss objective (2026-11-25).** `Graph.loss(t, Objective)` / `trace(objective=)`: the law (cross-entropy, MSE, the
  traced value, or a supplied cotangent law) and the reductions over features, positions and batch, traced from the
  module (a batch mean or sum folds into it) or declared, never defaulted. The seed (`objectives.seed`) and law reach
  the derivation, `sde` (a batch sum scales A and the noise), validation, first-step constants (MSE's moments and
  curvature), certificates and the TP limit; kappa refuses any other than a cross-entropy at seed one
  (`tests/test_objectives.py`).
- **Target forward check (2026-11-24).** Setup refuses, before any change, a target whose forward is not the traced graph at its scale: its FX operations and wiring, every block run once, and every value the builder consumes on the target's folds continuing the probes' laws (`Traced.check_forward`, `forward_check`); the builder reads the target only through `read_log`'s logging views, each reading logged with its law in `Traced.reads`; hooks and meta tensors refused.
- **Lint v2, size_scalar (2026-11-25).** The trace records a forward number that moves with the build size by a power
  law while the graph holds its base value (`Traced.unscaled`: a width-dependent LayerNorm eps or slope); `lint`
  reports it as `size_scalar`, also where every parameter it names is dead. A count a lowering carries into the graph
  (`_Builder.carry`: repeat_interleave's) is not unscaled.
- **eps is checkable (2026-11-24).** Each eps use goes through `damped.consumed`, which records its operand;
  `EngineOptimizer` holds the uses to the declared quantities, and conformance gates each eps exponent against the
  limiting unit's statistic (findings 2026-11-24).
- **Blind wave 7 eps classes (2026-11-24).** Eps at init now reads cancelling backward paths' sum (`entrywise_cones`: VAE KL), SOAP's fused-matrix share (`Rotated.row_blocks`) and the unread positions' depth sum (`solve.position_reads`: ViT class-token read); 20 of 21 cells, each repro a regression test.
- **DeepSeek-V3, GLM-4-MoE and SD3 MMDiT trace (2026-11-24).** Biased and group-masked top-k selection, a normaliser eps on `route`, slice-written keys as `cat`, head splits and feature-reordering permutes on a recorded layout; lint liveness reads the buffers a trace keeps (SD3's dead last-block text queries); the lint demo pins all three.
- **Routing and slice-write certificates hold at every input shape (2026-11-25).** A group mask and a slice tiling need a fixed extent (`fx_ops.fixed_extent`); the route loads its selection bias as a buffer; a normaliser eps drops the eps-free exact identities and refuses a vanishing selected mass.
- **Adam eps along batch / duration (2026-11-23).** An emitted eps states its response (`co-scaled eps`,
  `dominant eps`, generated from the grade records: lr * eps^p, p = -1/2 for eps on g^2); Complete(d)P's eps
  recorded as a differing assumption (Malladi's rule with kappa = m_B/m_D; theorem in
  `docs/research/adam_eps_duration.md`); experiment rounds 3-4 (findings 2026-11-23).
- **G9b VarDim.** Registered P72's profile rates, complete and a.s. convergence, Gaussian forward inputs and both counterexamples.
- **G9-F2 (task 136, 2026-11-21).** Local VarDim feedback converges in probability at fixed real ratios, with an ε-free RMSNorm/LayerNorm witness. Empirical powers are uniformly tight under local regularity at every normalized ratio in a balanced box.
- **G10 Gaussian NE⊗OR⊤ (2026-11-22).** Lean proves PL readout convergence in probability, a.s. on the given space,
  and completely with complete initial scalars. A scalar-copy program refutes completeness from a.s. inputs alone.
  Empirical W_q remains open.
- **G10 Gaussian rate (2026-11-22).** Registered complete and a.s. Õ(n^-1/2) rates for scalar readouts and
  for the distance to coupled iid ket rows. A Gaussian mean witnesses sharpness of the scalar rate.

- **TP4 initial data (task 136, G1, 2026-11-22).** `master_initial_*` covers Gaussian initial vectors with random
  scalars and continuous parameter-only moments, in probability, a.s. on the given space, or completely.

- **TP3 modes G6 (2026-11-22).** Lean proves PL mean and distinct-row limits with Gaussian inputs, moment feedback
  and VarDim, plus a.s. conditional means for width-dependent σ-algebras on proportional schedules.
- **G7/G9 clipping (2026-11-22).** Square `MomBdd` and VarDim feedback share one moment induction. VarDim
  truncation uses the profile mean-square gap. The explicit `clipErr` claim still uses the separate feedback
  recursion in `VardimPL/ClipGap` and `VardimPL/ClipError`.
- **TP gaps G2⁺/G3 (2026-11-22).** Formalised BP-like ⁺ Gaussian limits for PL tests, a.s. at square widths and in
  probability and integral Lʳ at real ratios. Identified TP3's VarDim Ż with computed moments, including the expected
  partial formula for differentiable frozen row maps.
- **TP4b executed dichotomy (2026-11-23).** Proved Thm 2.8.15, Thm 2.8.19 (its "operator only if r > 0" off
  resonance) and the nonresonant Cor. 2.8.20 for the executed plain Gaussian MLP, with μP and NTP as instances
  (`tp4b_dich`). The feature-learning half reads a one-example first step; the reused hidden matrix goes through
  `probe_hidden_transition` (exact Gaussian conditioning plus `Programs.Outer.lawConv_fresh`). The printed
  resonant slope step fails, the resonant example still has exactly one regime, and the general resonant case is
  unproved.
- **Depth query gradient (2026-11-23).** `depth_read`'s query gradient is its read's adjoint: no second count over the sources, and behind a norm the writes' depth sum in place of the state (`Primitive.state_projection`); at init the keys' CLT and mean terms with their crossover on the "param" row (findings 2026-11-23).
- **Decay readings (2026-11-24).** `Rule.step_share` (one copy's step over what it stores at its uses, derived);
  for share < 1 a declared `DecayRun` (lr, wd, steps, coherent) picks the horizon or fixed-point reading, each with
  its size crossovers, or leaves wd undetermined in c; `param_groups` checks the run (`base_steps`) and the range.
  Share-1 groups unchanged on the whole grid. Radius anomaly diagnosed; loss-optimum validation; claim `decay_box`.
- **Decay readings, review round (2026-11-24).** Each reading carries its own premises (the fixed point drops
  `decay equilibrium`); `DecayRun.coherent` a bool, asserted for every group at every size; the step share read
  against the parameter's own init (unled forwards, unequal tied uses undetermined); the range checked at render on the
  actual share and recurrence; runs refused beside batch / duration schedules; the share measured on the shipped path
  (MoE W_down a known miss); validation rerun through the engine's decision, reported descriptively.
- **Conformance coverage (2026-11-23).** `validate.verify` gives each emitted coefficient a verdict per axis (`coverage`): passed / bounded only through a check that separates it off by 1/2, else consistent, underpowered, failed or unchecked with why; catches P420 B1 and P157; refusals closed (findings 2026-11-23).
- **Coverage failures diagnosed (2026-11-23).** `module_conformance` compares first-step gradients with the init reading (Llama q / k); a bias before BatchNorm behind a position merge is unstepped; post-norm depth's cause found and #421's gain lr L^-1 validated; coverage cells name their regime (a step coefficient is `onset`, never passed); the replica's mHC alpha and router width misses stay open (findings 2026-11-23).
- **Post-norm streams (2026-11-23, blind wave 6 class B1):** `stream_map` continues a stream at a per-block map of it
  (the frontend finds it; post-norm BERT's FFN and post-add norms get their depth factors), `trace` checks a found
  stack's graph against the deeper build, and `module_conformance`'s refusal of unobservable quantities names them,
  why, and `allow_unobservable`.
- **Post-norm streams, review round (2026-11-23):** a map's transport premise is carried by the parameters that read
  it and maps outside it are refused; a map's op is non-lazy
  within its stream's depth; `trace` refuses a block handing on anything but its stream, and finds a stream mapped
  at the block's start.
- **Post-norm streams, second review round (2026-11-23):** a map's transport is derived per composition (a rectifier
  with a normaliser is refused) and its forward range stated separately; in-stream gains decay by every group's
  rule, with no radius of their own (the decay objective is open, findings); `trace` finds the stream from the
  block's outgoing value and refuses any other feedback.
- **Post-norm streams, review 3 (2026-11-24):** transport proved as a telescoping product for one
  normaliser per map (effective init gain uniform, positive, g² > ε), an update between any two maps; rectifiers and
  split maps refused; the premise reaches writes through the feedback edge; `trace` follows an affine norm's data,
  refuses ambiguous outgoing state, and follows copies by provenance.
- **Post-norm streams, review 4 (2026-11-24):** `TRANSPORT` stated (only the no-write telescoping proved);
  admission checks the executed axes, the exact effective gain and its dtype floor, and one map between residual
  updates on the graph itself; `trace` checks each stack block's handed-on tensor through forward hooks.
- **Finite-width sign crossover (2026-11-23, P300).** `effective_positions` gives a sign step's P_eff (uniform-id collisions exact or bracketed, declared, from init kernels, P300 (9)); `finite_width.declare` reads step one's sign crossover at it (`Transform.action_law`, `Crossover.span`) for lookup reads (the collision count, where the read's input is an odd position-wise map of one token lookup at its id count and T) and caller-supplied input laws, other reads undetermined; `finite_width.report` gives each read's conditional step-one side, lr drift, delivered step and onsets, or why it is undetermined. No rule changes.
- **Forward at init (2026-11-25, #464 fixture).** Conformance compares forward rows measured at init downstream of a
  zero-init parameter with `onset.init_forward` (it zero), not `Derivation.forward` (its grown size): a zero bias after
  a readout-like `up` (fixed hidden width) read relu at n^0 against the measured n^-1/2; a referee artefact.
- **Module loss cotangent (2026-11-25).** `_ModuleRecorder.loss` reads logits against a per-seed class-centred
  Gaussian cotangent, not their sum, whose constant cotangent a BatchNorm before a linear readout cancelled (#464's
  zero-RMS crashes, findings_log 2026-11-25); an unpredicted exact zero is a failing `Finding`.
- **First-step reading (2026-11-25).** At a first step, a change downstream of a contraction read aligned through a
  gradient below its steady step-1 order is an upper bound floored at the independent reading (`bounds`), unread
  readings undetermined; own changes read the step-1 update (archfuzz attention buckets, findings_log 2026-11-25).
- **Step-1 change rows (2026-11-25).** A first step's change rows read the step-1 updates (`first_step_reading`, the
  executed eps); a step 1 at use counts differing across the sizes reads them too (exponents in every count).
- **Multi-use slices (2026-11-25).** A parameter read through disjoint row slices of several uses
  (nn.MultiheadAttention's in_proj) is split into a one-use fused projection; a slice whose parameter is used elsewhere
  refuses.
- **Row-held embeddings in the κ run (2026-11-25).** `LimitModel(rows=)` holds a parameter only row lookups read on the rows a run reads: blocked draw of the same stream, every slice's peaks and liveness kept, so merges decide as dense; maps needing unheld rows refuse. The arm (d) export's tok.weight run fell from ~160 GiB (dense 12.3 GiB table, ~13 alive) to a 12.8 GiB peak at V = 64 (the export still exceeds 14 GiB: todo); held runs agree with dense to the bit or refuse (tests; real model at V = 1).
- **Lint v2, part A (2026-11-25).** `lint` adds `finite_width` (`scale=`: sign reads whose base or target may lie before
  their coherence crossover), `one_sided` (coefficients read from a gradient only bounded above), `rank_saturation`
  (`limit=`: a TP limit run's full Gaussian bases, with the `virtual` that clears them), `redundant` (entries dead only by
  a finite loss invariance: key biases), `exposure` (fine-grained sparsity the clocks follow; `starved` only without
  `training=`); a liveness `stops` cut (OLMoE's `padding_idx` row is read, its gradient stopped); unstepped parameters
  named. Demos: GPT-2, a ConvNeXt and Llama at a target, timm ViT with a zero head.
- **Train v44: stack-level tables tied along depth (2026-11-24).** A parameter outside every block that a block reads
  (T5's relative bias, #425) is one tensor at every layer (`tie_outside_reads`); #421's deeper-build check caught it
  untied per layer.
- **Archfuzz depth and stream buckets (2026-11-25).** #421 restored on v44 with its three failures fixed (the
  deeper-build check's example seeded, `stream_map`'s TP value check, its rule arm in the differential queries); an
  op returning its input is measured through its own view; a stream member's violation is unsound along its stream's
  depth; a stream start's attained change reaches `non_lazy`'s parameter-free fallback, so a gainless pre-norm
  stack's embedding gets init 1 (findings 2026-11-25).
- **Identity-stream start changes for non_lazy (2026-11-25).** On a stream every update keeps with coefficient 1 and no
  map, a parameter-free read gets the start's attained exact change, against its own divisor, as a lower bound of S
  (no-cancellation stated); the gainless pre-norm stack, biased with a last-token head too, gets embedding init 1.
- **Architecture fuzzer (2026-11-25).** `experiments/archfuzz`: a typed-grammar synthesizer, a three-look referee
  calibrated on sampled zoo architectures, coverage by stage, shrinking, 16 rewrites established as one function before
  their rules are compared; the recorder gives pass-through nodes their own gradient (findings 2026-11-25).
- **Fuzzer buckets (2026-11-25).** Conv1d layout and concat certificate fixed (non-lazy row reads grown maps); the
  ReLU MLP and normalised-stream forward misses were referee artefacts (findings 2026-11-25 "Fuzzer buckets").
- **Blind wave 7 eps classes (2026-11-24).** Eps at init now reads cancelling backward paths' sum (`entrywise_cones`: VAE KL), SOAP's fused-matrix share (`Rotated.row_blocks`) and the unread positions' depth sum (`solve.position_reads`: ViT class-token read); 20 of 21 cells, each repro a regression test.
- **κ stencil inside the smooth region (2026-11-24).** `tp.kappa._within` shrinks the piloted step until its stencil's
  largest rho is ≤ 1/4, steps are validated, and each stencil's rounding is an estimated component, an unresolved
  stencil refused (`KAPPA_ROUNDING_ESTIMATE`). One-seed probe: GDN's arm (d) step left its output norms' smooth region.
- **κ particle bias uncertified, width certificates (2026-11-24).** `KAPPA_PARTICLE_BIAS` no longer enters any bound
  (a cubic in 1/V refutes it); `tp.width` carries derived certificates (`FirstStep.limits`); embedding replicas whose
  held-out ids miss the step's are exact zeros (`kappa._unread`).
- **Architecture fuzzer (2026-11-25).** `experiments/archfuzz`: a typed-grammar synthesizer, a three-look referee
  calibrated on sampled zoo architectures, coverage by stage, shrinking, 16 rewrites established as one function before
  their rules are compared; the recorder gives pass-through nodes their own gradient (findings 2026-11-25).
- **Open coefficients in module conformance (2026-11-26).** A coefficient whose branches move apart at a measured
  ratio executes the branch a declared P_eff decides (`finite_width.branch`), else its base value with the rows its
  first update reaches undetermined, not a crash; the DeepSeek-V4.1 replica's routed W_down lr along width (findings
  2026-11-26). Measured past its meeting at ratios conformance derives (`ModuleConformance.past`); a row across a read
  whose P_eff is undeclared names it (`finite_width.unlocated`); every sign read's P_eff is derived from its counts
  (`finite_width.counted`), so the replica declares them all.
- **Release readiness R4 (task 135, 2026-11-26).** The export's blockers in code, tests, Lean comments and stable docs
  removed (only known misses and the working logs remain); arXiv licences re-read (75 of 75 match); quickstart
  refusals say what to do (`tests/test_quickstart_errors.py`); owner actions in the README checklist.
- **Release readiness R4, round 2 (2026-11-27).** `param_groups` requires `optimizer=` and groups carry it
  (`EngineOptimizer` refuses mixes); equal widths, a mis-ordered builder and a short `reference` refused; `__all__`
  cut by 32 names; public `CONTRIBUTING.md`; each `Rule` records its optimizer; `param_groups` refuses rules
  whose update data differ, `parameterize` a derivation that read other update structures.
- **Release readiness R4, round 3 (2026-11-28).** Coefficients carry an immutable optimizer contract
  (`calculus.update_contract`), recorded by `derive_for`, persisted by `export_rules`, required by `parameterize` and
  `param_groups`; `derive()` rules no longer execute. The export is default-deny (`ALLOW`).
- **Release readiness R4, round 4 (2026-11-28).** The contract records what a user function reads (code, closures,
  globals, bound objects) and each group's stored layout; `EngineOptimizer` executes only a group's recorded transform,
  constraint and layout, and resume compares contracts; codegen runs the stock class against the engine step; the
  export admits a reviewed manifest (`tools/release_files.txt`).
- **Copy deviations: init and trained parts (2026-11-27).** A copy deviation is the larger of an init part (per-copy
  draws, fully deviating inputs) carried by forward rules where linear and a trained part through change rules
  (`copies.init_terms`, `trained_terms`). The change rule's aligned reduction read per-copy init draws as an LLN sum: a
  gate (k . RMSNorm(R)) / sqrt(d) over per-copy random keys derived infeasible; its deviation is Theta(1) (measured).
- **Qwen3.8-Flash-Next onboarded (2026-11-26).** Paper note, CPU replica (dense form derives with a full depth law),
  its refusals pinned (`tests/test_qwen_flash_next.py`; findings 2026-11-26).
- **Qwen3.8-Flash-Next's general primitives (2026-11-26).** `keymask`'s grouped top-k (QSA); exp of a structurally
  nonpositive input (GDN's decay, entry ceilings and signed parameter maps); lookups of window ids (n-gram hashes); four
  frontend crashes; an exactly-zero input read at no scale. GR's feature split traces through master's
  `regroup_features`. The replica's QSA, decay and n-gram layers are the released forms (findings 2026-11-26).
- **κ runs collect only after a raise (2026-11-27).** `tp.kappa._run` ran a full `gc.collect()` before every
  replica, whose cost grows with the worker's heap: it set the Jacobian-rescale tests' 850–4300 s. `Slices.derived`
  (weak refs to its other operands) and a normaliser's radial callback (its nodes' values) no longer form cycles, so a
  returning run is freed by refcount; a raise schedules one collection. The rescale test's peak RSS: 0.64 → 0.60 GiB.
- **O24 Earliest-layer stream evaluation (2026-11-26).** The solver reads each stream block at its earliest layer with
  the same rules (`solve.earliest_layer`, `Assumptions.earliest`). A parameter's gradient is the larger reading, and its
  eps reads both. This replaces `layer_spread`, `earliest_gradient` and `EARLY_READS` (findings 2026-11-26).
- **Soundness stage 1 (2026-11-26).** Every constant `Primitive` default states why it is top (`Top:`) or names the
  probe refuting it (`Probed:`); new probes `eps_moment`, `added_table`, `local_along` positions (findings 2026-11-26).
- **Feature softmax sharp base (2026-11-28).** `joint_router`'s width-alone change miss is diagnosed as P1 at a sharp
  base. The forward's moving factor is predicted and gated (`sharpness_deviation`); the change stays listed (todo O30;
  findings 2026-11-28).
- **Setup path: one runtime, one plan (2026-11-28).** `setup_runtime` (torch only, copied into generated files) and
  `setup_plan.SetupPlan` are what Traced's setup and codegen both apply; `Rule.stock` names the torch.optim class that
  executes an update; setup writes or verifies moved numeric constants. Guards: a four-way oracle, a cached-vs-uncached
  fuzzer, four code_check rules and a field inventory with behavioural tests (findings 2026-11-28).
- **Train v54 fixes (2026-11-29).** The forward-state digest reads library code (stdlib, the engine, installed
  distributions) by name and walks only user code and instance state, refusing state no attribute or slot reads
  (#514's recursion through torch). exp of a nonpositive input's backward is attained (expectation; Lean). The n-gram
  gate derives (findings 2026-11-29); the setup check reads its reached-row law along the probes' axes only.
- **The cross-architecture claim dropped (owner, 2026-11-27 / 12-01).** The demos test width transfer per architecture
  (dense Llama ready; DeepSeek-V4.1-Flash and Kimi K3 behind readiness gates, todo R8 / R9): removed phase X, the
  cross-architecture headline and cost, arm (d) with its export and phase D (demos and release), the GDN / KDA hybrids
  as demo and release models, `cross_arch.architecture_part`, the roles helpers only it read (`role_writes`' writes,
  `shares`, `factor_chains`), `FACTORISED_RATE_SPLIT` and the runner's `group_lr`. Role keys unchanged.
- **κ removed with its only caller (2026-12-01, reviews of #521).** `tp.kappa`, `tp.width`, the `KAPPA_*` premises
  and `width certificate`, and the hooks only κ read: `LimitModel`'s row-held parameters, `forward(keep=)`,
  `backward(release=)`, `smooth_reach` and `crossing_reach`; `Tape.through_detach` and entry sums;
  `Primitive.fixed_radius` and its soundness check; `validate.expected_loss`. Kept for the limit: `record_reach`'s
  degenerate-at-init refusal, `radial_inputs` (the normaliser tail guard), keyed streams. Its non-κ tests moved to
  `test_tp_limit.py` / `test_tp_norm_tail.py`.
- **Release exploratory arm removed (owner, 2026-12-01).** Llama's tuned constants on DeepSeek, arms (a)–(c): its role
  scans, phases X / XT (`xroles`, `xfinal`, `xtransfer`, `xtransfer-seeds`, `xtarget`), `RunConfig.role_lr` /
  `scan_role`, the exploratory report and their tests. `arms.engine_roles` / `apply_role_lr` stay for the hf experiments.
- **Slow-tier repair (2026-11-29).** The slow tier on master 6879f96 had 153 failures and 14 errors, unseen because
  trains ran only the fast tier: tests never adapted to #441's declared objectives, #427's floored divisors, #454's
  damped rows, #459, #472, #475, #476, #489 and #445. Engine fixes along the way: `sum([a, b])`'s literal zero hid the
  stream (#472) and `x * 1` is an exact no-op; a trainable parameter without a first step kept no grown part (#475);
  GQA's repeated keys keep a key bias dead; first-step rows an eps damping moves and damped rows past their step's
  crossovers are undetermined; nondegeneracy offers both branches of a sign-resolved re-run. Guard: a fast-tier
  `shard_run collect --write-times` needs a passing full-tier run within 30 first-parent commits (`tests/full_tier.json`).
- **O1 engine defects (2026-11-28).** A tensor or parameter no gradient reaches (`onset.gradient_reach`: structural
  cuts, loss-ignored tensors, detached and null uses) has none, not an unattained bound, and a reader sending none
  leaves an independence reading two-sided (`validate._checks` crashed on a stop_gradient-cut parameter). A residual
  refuses operands one of which has a key axis the other lacks (`primitives.base.key_axis`, kept through a linear map,
  consumed by an attention's weights; not determined: not refused), at build, and executed axis by axis where a key axis
  may be involved (it crashed or silently misaligned the executor). A ray carries the derivation's assumptions (its
  graph-derived means kept as carried, `BroadcastMean.carried`), a copy sum it no longer forms dropped and a use without
  copies reading its own mean (`solve._along_assumptions`: a live broadcast bias, ops seed 171, refused on the depth
  ray; seed 55, the todo's, derives on master).
- **Release test failures (2026-11-28).** Gemma's tied head resolves again (`base.fresh_use`, `Param.init_use`); a
  routed member's eps transfers inside its limiting member's tail bound (`route.SelectionTail`); tests left behind by
  #442, #454, #476, #489 and the #486 lookup gather assert the new truths, with controls (findings 2026-11-28).
- **Train v55 (2026-11-30).** #517, #516, #512, #513, #501, #500 squashed onto v54. Cross-PR fixes: #512's selection
  tails join #517's `damped_crossings`; `setup_plan.Groups` carries #512's run and #501's `moving`; route declares
  `SDE_STEPS`; `param_groups` takes a run's steps as a (base, this build) pair; the execution dump's frozen rules get
  their optimizer's contract (#500); the formalization map disposes of #501's three Stateds; slow tests left behind by
  one PR against another assert the combined truths.
- **R3 Tensor Programs Master Theorems (task 136, 2026-12-05 to 12-08; `formalization.md` "Master Theorem coverage").**
  - P71 Lemma 8 proved once (`ClipMom`); the VarDim and `OuterAS` clipping are its instances.
  - G5a: Borel master theorems at every rate n⁻ˢ with the papers' limits (TP1/TP2 N(μ, Σ), TP3's Z with Gaussian 𝒱);
    TP3's Borel modes conjecture (`netsor_measurable_modes`); Borel VarDim, forward and with transposes
    (`vardim_borel_*`).
  - G1: `Program.limit` is TP4 Def 7.3's Z; random initial scalars with Gaussian 𝒱 at VarDim
    (`vardim_initial_scalars_*`).
  - G9: VarDim⁺ a.s. and Ż with Gaussian 𝒱; rank-free feedback beyond proportional schedules (`vardim_feedback_*`);
    P72's shared innovations (answer not in the repository), Borel and with feedback (`vardim_shared_*`).
  - G10: TP4b Thm 2.6.10 for Def 2.6.1's syntax and the ket law (`nexort_master_theorem`, `nexort_ket_law`);
    Lemmas 4.9.2–3 with feedback, uniform over families; Rem 2.6.11's W_q rate under an Lᵖ initial rate (scalars,
    PL vectors, non-Gaussian staged vectors); its literal a.s.-Õ reading fails (`nexort_wasserstein_witness`).
  - Open: todo R3.
- **MoE routers' gradients attained under their stated spread (2026-12-02).** The block softmax's derivative (feature_softmax,
  pool) was upper_only though each op states spread weights, so since #484 every MoE router linted a conflict. Its rows
  are now conditional on that premise, stated per weight (each in [a/n, b/n]; a logit RMS rate is not enough) with
  the derivative's noncancellation a separate premise, withheld over one member or live slot. Premises go to the
  rules reading their rows (`rests_on`, over-inclusive: O32); `test_damped`'s W_z check passes. Now two-sided, the
  joint router's sharp-base change along the width is a listed miss (O30). Qwen3's per-head q / k norm gains are one-sided (honest since #484).
- **Read analysis in the verified core (2026-12-06).** `index_maps`' per-op transfer, join, seeds, count arithmetic
  and the floor-1 / eventual combination run in executable Lean (`Core/Reads.lean`), with soundness against a model of
  each index relation (`Proofs/Core/Reads*.lean`); the Python twin is deleted, the graph walk, extents and floors stay.
  The proofs found Python soundness bugs, fixed in the core: a slice from k left a listed `may` unshifted, blocks
  merged on equal certainty across two differing dims, a concat index past an exact out-of-class part was misplaced.
  Side by side on 218 corpus models and the release models: 0 mismatches. Without the core every read is `TOP`.
- **O26a, part (2026-12-01).** Gated reads' base values (`conditional_mean`, `Activation.reflection`), the stream
  rule under an exactly doubly stochastic mixing, `centred_write` over several tensors and sums; the executed Sinkhorn
  keeps DeepSeek-V4.1's norms unlocated (findings 2026-12-01).
- **O26a, executed Sinkhorn (2026-12-01).** A copy-started mHC stream keeps sqrt(1/2) of its start's RMS under every
  logit within a derived H* (claims.SINKHORN_ROW_DEFECT, STREAM_MEAN_RETENTION; `validate.sinkhorn_logit_range`);
  `Base.premises` names what a premised lower bound rests on, propagated by `premised_base`.
- **Per-row first-block null (2026-12-01).** `onset.null_changes`: a gate chain whose row slice the loss ignores at a
  block's copies is pooled over its live blocks, its slice checked to cancel (findings 2026-12-01).
- **O26a, DeepSeek-V4.1's norms located (2026-12-02).** The compressor pool's lower base under a checked logit scale
  (claims.POOLED_BASE_LOWER), a premised mHC stream started from another's output (`stream.spread_bounded`), upstream
  premises inherited by clipped locations, unread premises read as underived by measured runs (findings 2026-12-02).
- **Width targets on their own build's evidence (2026-12-01).** `UserModule(scale=...)` runs the user's module at a
  target build; `divisor_rows` confirms an eps-free divisor's rows above eps there, which `require_branch` reads:
  Kimi K3's width targets apply (findings 2026-12-01).
- **A depth read's own counts (2026-12-01).** A traced `depth_read` records its pseudo-query's uses per step, bounds
  its P_eff by its gradient terms and gives its update's fan-in (`Primitive.update_fan_in`): its sign-coherence meeting
  is located once declared (findings 2026-12-01).
- **A depth read's own counts (2026-12-01).** A traced `depth_read` records its pseudo-query's uses per step and gives
  its update's fan-in (`Primitive.update_fan_in`); a count read ambiguously is unknown (findings 2026-12-01).
- **A depth read's P_eff is bracketed (2026-12-01).** 1 <= P_eff <= uses x (sources - 1) behind its normaliser
  (`effective_positions.mixture`, `Primitive.positions_law`, `finite_width.counted` at the build's depth): its meeting
  is placed, a build after it from the upper end and never before it; executed on a traced stack (findings
  2026-12-01).
- **Rows run in the checked mode (2026-12-02).** `UserModule`'s eval-mode forward must hold the operations and numbers
  `Traced.init_` checked, or its rows are unmeasured: an eps changed only in eval mode is caught.
- **Eval-mode configuration checked (2026-12-02).** `_checked_mode` compares node arguments (flags included) and leaf
  modules' attributes by value, sparing only dropout's training flag; a refused build reaches gradient checks per row.
- **Eval-mode configuration by value (2026-12-02).** `_configuration` namespaces arguments apart from the node's target,
  copies tensors, get_attr values and leaf parameters and buffers by their bits, and refuses any other object.
- **Held locations from every count (2026-12-02).** A crossover records the counts its location reads besides its
  fixed ones (`Crossover.others`); `_held_located` unlocates it when any moves along a held stack axis. The replica's
  memory cap reads cgroup limits through the mounts in `/proc/self/mountinfo` and refuses an unread limit.
- **Every mount's view of the cgroup (2026-12-02).** The replica's memory cap reads every mount showing the process's
  group and takes the least limit, whatever the mount order; v1 and v2 memberships together read both.
- **Eval-mode check: classes, Ellipsis, masking off only (2026-12-02).** `_configuration` records each leaf module's
  class and compares Ellipsis by value; a dropout's or module's training flag may only switch off between modes.
- **Hybrid cgroup fixtures (2026-12-02).** The memory cap's tests hold memory on v1 or on v2 of a hybrid host; a limit
  only an invisible ancestor enforces is stated as unseen (an OOM, never a wrong verdict).
- **Eval-mode check: held modes, opaque leaves whole (2026-12-02).** Both snapshots are taken in the held modes (a
  batch norm on batch statistics built in eval passes), and a called module's submodules are snapshotted with it
  (class, attributes, parameter and buffer values and identity).
- **Release conformance checker speed, exact (lead ae65z5, 2026-12-01).** Verdicts bitwise identical on the four
  release replicas (before / after pickles, every check's repr and float bits). The cells' LP is an exact integer dual
  simplex warm-started from the enclosing part (`fixpoint._Margin`, no HiGHS, so no `Inexact` refusal there); jump
  checks walk only cells whose value can differ (value bits in the trie); `_positive_ray`'s memo and last check in
  integers; the 83 own rows read in forked workers (`validate._own_rows`, logs replayed as memo hits). DeepSeek-V4.1
  depth 5.6 h -> 3.0 h, of which module measurement is now 2.3 h (width: 3.5 h of 3.9 h). Timing table: the PR.
- **Routed gradients' order statistic (2026-12-02).** The router's and the members' gradient slopes along the experts
  by quadrature on the shipped route, audited at 128 seeds with planted faults
  (`experiments/route_selection_gradient.py`); a candidate cause of #519's router eps rows, reproduced only at the
  replica's measured logit RMS (findings 2026-12-02).
- **O30 a sharp softmax's own-step change factor (2026-12-01).** An empirical comparison with a conditional model, test
  code only (`tests/softmax_change_audit.py`, with plants); no gate reads it; `sharpness_bracket` / `sharpness_factors`
  deleted.
- **The replica router's width slope (2026-12-02).** n^-0.43 is the router's own step before its sign meeting plus its
  input's change through the init weight (n^-1/2, no lr): derived, then measured term by term with a planted lr fault
  (`experiments/router_change_terms.py`). The row does not refute the rule; the own step's P_eff is a post-hoc
  approximation (the declared count misses by 2.6-8.9 SE); the reading that floors such a row is prototyped on a branch,
  not landed. The O30 shared-cause hypothesis is refuted for this row (findings 2026-12-02).
- **Fully deviating tensors' Vt rows are definitions (2026-12-02).** #509 binds a flow tensor no equivariant op derives to
  its own changes (`solve._deviation_var`); the witness classification read those rows as rule terms and found none
  (`test_every_witness_row_reads_an_attains_role`). Those rows now carry their source ("own", `solve.RowSource`) and
  read as definitions, like T and V; a derived row whose attribution is lost stays uncited (planted).
- **Test suite cut from 44.5 to 14.3 worker-hours (2026-12-06).** The triage's rounds 1 and 2 deleted the fuzzers and
  their code, the release-gate, tooling and statistic-calibration tests, executed experiments (13 cheap cases folded into
  `test_conformance.py`), credited claims numerics, primcheck controls and tool tests; the 14 replica files became a
  per-change replica derivation golden (9 shards, 0.5 h). `pytest.mark.on_change(paths)` tests run under
  `--changed-since` only when touched. Per change 8.9 h (golden included), on change 5.1 h, release-only 0.85 h.
- **A zero-init bias no longer decides `random forward independence` (port of #301's fix, 2026-12-07).** `measurable`
  marks tensors read at a grown size (`Facts.grown`: exactly zero at init, a zero-init parameter's use, or downstream of
  one); the linear forward certificates (`independent_where_read`), `symmetric_input` and the contraction product-law
  certificate refuse them, and `evaluate` reads a parameter given no init scale as zero. Executed: x -> W1 -> +b -> W2
  after one step reads ms(W2 h) ~n / 8 times the CLT reading (`tests/test_measurable_controls.py`). Conservative (a
  zero-init source marks its whole downstream). Only zero init seeds it: a drawn weight's forward is its draw, its grown
  part a change, so W2 h past an outgrown drawn W1 keeps its init reading (`test_a_drawn_weight_outgrown_...`).
- **A stream start read after its block reads the final stream (port of #313's fix, 2026-12-07).** `GraphModel` runs a
  block's every layer first, so a read of the start outside the block executes as the stream after the last layer;
  `Graph.executed` substitutes the block's output there and `reaching`, `measurable`, `provenance` and `evaluate` read
  it (a block any live op is in keeps its updates live). A late contract(s, b) now reads coherent, 1, not n^-1/2.
- **A keymask hiding a self-contraction's diagonal reads x + P^1/2 (port of #330, 2026-12-07).** Block causality on
  contract(h, h) shows only off-diagonal scores: `keymask_hidden_diagonal` (Lean: the fresh-map Jensen bound, a
  lookup's distinct and colliding ids) reads P^1/2 of h's input Gram below the scores (`overlap.gram`; a dense input's
  Gram stated). `keymask_restriction`'s forward is attained only where structure derives it ("visible scores kept").
  Executed slope at vocab ~ width: -0.51 ± 0.043 vs the old reading 0 (`tests/test_keymask_diagonal.py`).
- **O6 credit pass: `weight_decay_equilibrium` declared exact; the init decay radius capped at the step (2026-12-07).**
  The claim's (b) pins lr wd on both sides where the step is at most the radius; `weight_decay_equilibrium_nonvacuous`
  shows (a)'s hypotheses hold off the equilibrium. The cap fixes findings 2026-12-07 'The init decay radius read a
  radius below the step'. The claim goes from undeclared to conditional (`decay equilibrium`). The noise channel's
  premises were dropped (`solve._propagate_noise` ran outside `regimes_read`); its CLT read of `linear_init_forward`
  now states `unbuilt change independence`. The credit table is regenerated.
- **O6 batch 1 ported (#262, 2026-12-07).** `rank_one_frobenius`, read at full rank by `calculus._singular`, is
  `entry_frobenius` at any rank. Credited: `sde_steps` (ceil(D/B) within 2x), `adam_damping`, `orthogonal_damping`,
  `sgd_momentum`, `sign_step`, `graft_norm`, `key_position_null`, `keymask_attending_counts`, `keymask_visible_counts`,
  `max_norm_step` (zero-padding converse), `unit_rms_rescale`. Premises linked (now conditional): Shampoo's own Grams,
  Gaussian coordinates, per-sample noise, step diffusion, effective memory (delta-rule unroll), orthogonal terms.
- **O6 batch 3 ported (#278, 2026-12-08).** `spectral_entry_scale` and `bounded_decay_forward` exact (Lean pins both
  sides; the entry scale rests on `FLAT_SPECTRUM`, so conditional), the four rate claims and
  `sinkhorn_step_derivative` declare `terms_kind="bound"`; the latter is restated for the executed row sum
  1 - eps/(sum x + eps) <= 1 and linked from `BOUNDED_LOGITS`. `stochastic_rounding_variance` stays one-sided (todo O6).
- **O6 batch 2 ported (2026-12-08).** `reshape` reads `select_forward` / `select_backward_scatter` for a selection and
  `reshape_forward` / `reshape_backward_scatter` for a bijection; the selection claims are conditional on
  `REPRESENTATIVE_SELECTION` / `REPEATED_SELECTION`, the concat slice on its own premises. `concat_forward` is k-ary;
  `step_first_order_gain` is exact for G = 0.
- **O6 b4 ported (#292, 2026-12-08).** `delta_rule_contraction` exact; its premise `erasure within its contraction`
  is derived (`Decided`) only for a unit-L2 key and no write strength, else stated; a capped write strength's short
  memory rests on it. `residual_depth_bound` two-sided;
  the depth Stateds (`depth-tied blocks` included) link it or `residual_forward`.
  `REPRESENTATIVE_SELECTION` (concat's slices of g included) / `REPEATED_SELECTION` (not for a dims-keeping slice).
  `concat_forward` is k-ary; `step_first_order_gain` is exact for G = 0.
- **O6 b6 ported (#310, 2026-12-08).** `act_backward`, `act_bounded_forward`, `hyper_depth_sum_coherent` credited as
  bounds; `act_backward_lower` covers abs, relu6, hardsigmoid, hardswish, gelu_tanh, sin (Lean `Proofs/ActLower/Backward`).
  The backward rows' premises are stated (`activation gradient independence`, now also `act_exp_nonpositive_backward`'s;
  `Gaussian activation input`); `positivity.READINGS` holds a tuple of premises per key.
- **O6 credits ported (#327, 2026-12-08).** `rope_rotation` and the AbsInt `rope` kinds read the executed `Ops.ropeFreq`
  (inverse, position scale, frequency buffer; `Ops.rope` deleted). Relu, tanh and sigmoid changes read
  `act_relu_change` / `act_saturating_change`, conditional on the linked Stateds.
- **O6 audit, partial (#326 rest, 2026-12-08).** Stated `swamping read at RMS values` (round-to-nearest crossings) and
  the lerp's `orthogonal ends` gate (odd in a flip source, as the normalised residual's). 116 of 383 upper_only rows of
  EXACT / LOWER claims typed at their definition (`positivity.Typed`) conditional on a premise that links their claims
  (route's 8 ties take `TIES_CONDITIONAL`); the other 267 are still read witnessed, guarded only by the strict xfail of
  `test_no_upper_only_term_is_read_witnessed`.
- **Copy sums rescued from #322 and #332 (2026-12-08).** Copies are mean zero only where a sign-symmetric draw's
  per-copy slice flip negates that copy's gradient summand alone and every loss input they reach is read out
  (`provenance.separated`, `slice_facts`); a loss reached directly separates them (its targets). A parameter use's sum
  is read only through its broadcast mean, a matrix's prefix included (`linear.PARAM_ACTIVATION`, Lean in
  `RuleCheck/Param.lean`). A broadcast group's members' input gradient is a copy sum (claims.GROUPED_MEMBER_SUM,
  `coherent_members`). A coherent prefix is one position of a matrix use's P_eff, capped by the rank of a span its
  inputs are confined to (`linear.refresh_use_attrs`, `span_rank`). Assumptions reading a coherent sum below coherent,
  identical ones included, are refused (`CoherentCopySum`); only underived axis links make a bound (`UnlinkedAxes`).
  A draw a parameter site's inputs do not read moves neither its value nor its Jacobian (a lerp factor's copies stay
  mean zero through a random readout, `test_eps_gated`). The common-part P_eff reads `copy_sums` (one source) in place
  of #322's `shared_along`; #296's fan-in sign caps are not ported.
- **TP limit bands calibrated; hand slacks dropped (rescue of #335, 2026-12-08).** Bands are `bands.log_ratio`,
  calibrated at every operating point (seeds, declared count, pilot sd: `bands.OPERATING`). A test is one
  `tp_checks.Family` (one Bonferroni count, plants and growth at it), sized by `Sizing` for all plants to fire jointly.
  Slacks gone. compressed_attention's `grouped` refusals were a stale expectation.
- **Derivations 1.47x faster, byte-identical (2026-12-07).** Typed delta runs replayed by the rule memo; per-derive
  memos of `deviation_rule`, upstream parameters and ATTAINS entries (`provenance.once_in_scope`); a refresh that
  changes attributes a scoped memo read raises (`provenance.refreshing`). Every derivation golden identical.
- **P450 kernel regularity stated (2026-12-09).** `kernel_regularity`: (RS_lim) on two-sided hidden matrices of non-PL
  programs (`Primitive.kinked`, `Transform.sign_type`) and the in-law step-1 update of a sign-type step through a norm
  and a kink (`Primitive.projects_backward`, `dead_entries`); `netsor_moment_master_zdot` cites Prop R.
- **Certificates bind the operands past the inputs (2026-12-09).** Op lines carry `reads=` (`rules.operands`);
  the checker now matches attend's recipe calls. Plant: attend's scores unbound. What-ifs unchanged: norm's
  saturate blocks next.
- **Certificate duals over accepted rows (2026-12-09).** Each step's duals re-solved over the rows the strict check
  accepts (`certificate._accepted_duals`): 18 strict LPs check (mlp 3, gpt 15), held at 0 by desideratum coverage.
- **Core fact checker: lookup input (2026-12-09).** Decided in Lean from the bound graph (`Core/Lookup.lean`) with
  soundness proofs; strict coverage still 0 of 355 (init coherence is read first).
- **Certificate completeness (2026-12-09).** The verified checker rebuilds the rows the recipe imposes from the bound
  graph (`Core/Cert.lean` `required`) and certifies only when `x*` meets them; `certified` now states lex-max over the
  listed and the recipe's rows (`Imposed`, `Rebuilt`). Plant: two omitted `act_lipschitz` rows. Per-op premises keyed
  by family in the core's table (`assumptions.per_op`, `Generated.restsAt`).
- **Exact activation constants and the Theta(1)-logit loss gradient (O17 c, 2026-12-10).** `closed_forms.py`: exact
  Gaussian moments, E|.| and correlation kernels of the piecewise-polynomial activations (relu, leaky, abs, relu6,
  hardsigmoid, hardswish: truncated moments, Owen's T), exp, sin and erf-GELU; analytic derivatives replace central
  differences; `act_abs` and leaky's second moment compute from their claims; the remaining 2-D quadrature aligns its
  panels with the kink line. Largest error removed: exp's kurtosis at r = 2.5 was half its value (truncation).
  `cross_entropy_exchangeable_gradient` (Lean): under exchangeable logits, averaged over the classes, E|p - onehot| is
  2 (V - 1)/V^2 and its mean square lies in [(V - 1)/V^2, 2 (V - 1)/V^2] at any logit scale; Theta(1) logits now
  certify the readout's own targets (+5 on standard-parameterisation gelu MLPs; shipped certificates
  unchanged).
- **Kink probe (2026-12-09).** `kinks.check_kinks` reads where an executed scalar function jumps (phi or phi', float64
  autograd, bisected) against its declared breakpoints. Every activation (`test_conformance`) and every elementwise site
  of the soundness corpus (`soundness.check_kinked`) passes; none was misdeclared.
- **Token-id premises (2026-12-10).** `UNIFORM_IDS` replaced by `FIXED_ID_LAW` (one id law at every size; at a fixed
  vocabulary no exponent reads the law) and `UNIFORM_GROWTH` (a growing one); `ROW_MEMORY` states where a token table's
  batch and duration factors and statistics hold, `ROW_STEP_HITS` where its per-step gradient does; parameterize,
  compounding and range now agree on an untied one through them (`sde.entrywise_batch_law`). Checks
  `validate.fixed_id_law`, `validate.row_memory`, `validate.row_step_hits` replace the collision check `uniform_ids`;
  `SPREAD_IDS` is stated.
- **Per-family what-if (2026-12-10).** `cert-whatif <families>`, a `blocker` line per uncertified coefficient,
  `certificate.redual`, `tools/cert_whatif.py` (blocker stacks, smallest family sets pruned jointly). Counts: >= 1: 6
  families (9), >= 10: 7 (11), >= 50: 8 (53).
- **Exact softmax moments (2026-12-10, O17(a)).** One row's moments over Gaussian scores, constant keys and a sink
  (`softmax_moments`: Gamma identity, trapezoid quadrature with a stated per-entry bound <= 1e-10 relative, KeyPoly
  expansion) replace the 20,000 fixed-seed draws in attention / router / pool unit constants, `feature_softmax`
  member moments and `cross_entropy_gradient_ms`; score RMS no longer rounded to 3 decimals. Largest move: E c^4 at
  8+1 keys, sigma 3, 1.2107e-4 -> 1.5924e-4 (sampling error 24%). Derivation goldens unchanged.
- **Exact copy ties (2026-12-10, many_tokens_limit change 4).** The verified core decides when a copy axis is an exact
  tie (`Core/Ties.lean`: every op touching it equivariant with no per-copy draw, no input or loss on it; soundness
  `Proofs/Core/Ties.lean`: `tie_invariant`, `fixed_gradient`, `pairing_zero`, `swap_witness`). A tied parameter's
  update is read in its own deviation run under `COPY_TIE_PAIRING` (undetermined) instead of
  `UPDATE_INPUT_ALIGNMENT`; its operands' deviations as for a shared parameter. No grid or zoo graph has a tie:
  goldens unchanged.
- **Copy ties, review fixes (2026-12-10).** The tie is a call field (`Context.tied`, `tie=1`, rule memo keys; the
  checker refuses it, `Cert.lean` `decidedFields`) and decided BOUNDED per tied parameter; only the aligned pairing is
  replaced. `tied_trajectory` proves end to end from the decider's input condition (written-before-read ops, tied
  init, equivariant optimizer step with state); `gain_witness` is nondegenerate. Scale / Offset with a table of
  several values are not equivariant (`fixed_alike`; plant `tie_refuted`). `pairing_zero` is now
  `no_copy_difference_component`. Goldens unchanged.
- **Certified activation moments (2026-12-10, O17(h)).** `Core/Gauss.lean` `expect` encloses E g(Z) for a
  straight-line program g (midpoint rule with interval jets met with the flat rule per cell, Chernoff tails from a
  growth bound; `expect_sound`), served as the core's `quad` op; the dyadic / elementary / program machinery moved from
  Window/Check into `Core/` (single source). `gauss_quad` targets relative 1e-7 for activation moments (1e-6 with a
  kink) and gives Mehler's series with its Parseval tail; `min_width._moment` reads them in place of its assumed 1e-15
  error. Activations without a program (sin, bounded_decay, softplus, sqrt, exp) are now Undetermined in min_width.
- **Certified activation zero sets (2026-12-10, E12).** `Core/Vanish.lean` `vanish` certifies a program's zeros on
  [-8, 8] as none (|g| >= c there, `vanish_none`) or one simple zero at 0 (g 0 = 0, |g z| >= c|z|, `vanish_simple`):
  per dyadic cell a value enclosure excluding 0, or on the cell straddling 0 a jet derivative enclosure excluding 0
  (mean value theorem), g(0) = 0 by point evaluation; served as the core's `vanish` op. `Act.vanishing_order` reads it
  (`vanish.act_zero_set`) in place of its float grid scan, stating `ACT_ZEROS_IN_RANGE`. No longer derived: exp,
  softplus, sqrt_softplus, bounded_decay (no program) and leaky_relu (a kink at 0).
- **Copy ties, round 2 (2026-12-10).** `equivariant_at(op, axis)` is per axis (a fixed table breaks only the axes it
  varies along); `ties` reads the new `Primitive.permutes` (mixed axes order-free; GroupNorm's grouped dim, repeats and
  sliced biases refused). A tied read is decided BOUNDED with a `NotMaximal` report, never stated, from the rows
  that logged it. `gain_trajectory`: `tied_trajectory`'s hypotheses hold together under SGD.
- **Per-token step-0 backward band (2026-12-11, many_tokens_limit 3a).** `Proofs/TransposeBounds/PerToken.lean`,
  claim `per_token_step0_backward`: a Gaussian W0 used once, inputs h_q(theta) and signals g_q = F_q(W0 h_q, theta)
  with theta independent: outside 3 Q e^-u every token has 1 - eps <= R_q <= (1 + eps)(1 + rho), any Q against n
  (Laurent-Massart on chi^2_{n_in - 1} given W0 u, now GramNet's `chi_band`, and on chi^2_{n_out}). At n_in = 4096,
  Q = 2^18, n_out >= 4096: eps = 0.177 at failure 10^-6 (smallest certified 0.17693). Read by no rule yet.
- **Undecided is not failed (2026-12-13).** `Decision.UNDECIDED` (product-scale budgets, Theorem 8's boundary
  avoidance) emits no `decided` line, so the statement stands; a FAILED (refuted) record still overrides it (plant).
  A lower replay's upper-only and op-unattained claims and its passthrough rows must be shown attained
  (`Replayed.upperOn`; plants: a re-selecting route, a crop), which refuses attend's attained change (R0 todo); a
  premise refuted at its op gets no `stated` line there. mlp strict 9 of 9.
- **Certificate premise bugs (2026-12-11, assumption-calculus §6/§7 stage 0).** The core reads gain helpers' claims
  (refusing a helper that does not evaluate) and scopes premises an op's own hooks state to that op (`stated <p>
  <op>`; a parameter's set to its uses). New links: `propagation_split` → `SPLIT_DRAW_LAW` (restated for
  non-Gaussian laws), act backward lowers → `ACT_GRADIENT_INDEPENDENCE`, `reshape_backward_scatter` →
  `INJECTIVE_SELECTION` (decided), backward random/aligned → their regimes, `propagation_split` → unbuilt change
  independence. Dropped `_stated`'s seed of every op's declared premises (rows export their own). No exponent moved.
- **Primitive calculus stage 1 (2026-12-11).** act, attend, delta_rule, linear, norm and route each define one
  label-typed term (`Primitive.defn`, `tensor_engine/defn/`) with the kernel `run` executes; the term interpreted
  matches it (`tests/test_defn.py`). `Core/Term.lean` reads `index_map`, `local_along` and `key_consumed` off the term
  (its lattice and path lemmas in `Proofs/Core/Term.lean`; the traversal and recurrence rules have regression tests,
  not proofs), `axis_links` and `forward_sums` come from its labels. The hand-written hooks are deleted, and with
  them the gate that held the derived hooks equal to them on every op of the six kinds in the grid and
  `tests/defn_corpus.py` (finer in `passes` / `local_along`, coarser for a strided conv, without the conv's claimed
  read of every further position axis), and the hand-written locality expectations for norm and linear.
- **Frontend axis findings (2026-12-11, axis_calculus §6).** A1 (window mask wider than every traced key count reads
  causal): reproduced, not silent: `traced_power_law` now names it, setup past the window refuses (plant). A2/A6: one
  `growing` extent predicate; pooled-grid heads (`flatten(1)`, `view(B, -1)`, `view(B, C*36)`) fold fixed positions;
  literal lineage canonicalised; fixed grid queries over fixed keys count them. A5: a merged reshape axis takes its
  growing parts' role. A7: concat lays out a pending permutation. A8: `repeat_interleave` without dim refused (a 1-tuple
  `Unfold` kernel: torch refuses it). A9: `recorded_index` skips a merged channel x tap entry. A10: `graph.conv_extent`
  the one formula. A3: `module_conformance` checks the derived extents on execution (`validate.executed_extents`). A4:
  `check_index_map` probes channels-first grids (pool, crop, roll refuted: findings_log).
- **O17(g):** Removed the unused frontend position diagnostic, step-correlation hooks and Monte Carlo tables.
  Experiments own the correlation diagnostics and sample Muon at the operating shape.
- **Centred norms and correlated writes (O27).** Exact affine lineage refutes a dominant uniform input to LayerNorm
  and a normalised residual write dominated by a signed copy of its stream. The affected rules are not derived.

- **Feature softmax ray domain (O29).** Mixed-only exclusions export restricted rules, retaining per-axis coefficients.
  The graph is undetermined on excluded rays; a projection to such a ray leaves every rule undetermined.
- **Per-token backward certificate at init (2026-12-11, many_tokens_limit 3b).** Verified-core decider
  `Core/Separable.lean` (`separable.separable`; soundness `Proofs/Core/Separable.lean`, `run_agrees`): every op
  downstream of a tensor reads each reached input at its own token (index maps, `couples_slots`, stream feedback edges).
  `backward_scale` certifies at init a Gaussian source used once (no prefix, no group) with a token-separable downstream
  per token where its query budget fails, at a family eps from the base build's n_in and per-step Q (refused at
  eps >= 1, ln(3Q / delta) / fan growing along a family axis, or a loss law not declared per entry; fixed batch
  stated): the last block's W_o, W_up, W_down of a decoder at Q = 2^18, width 4096. Query budgets read the
  per-step count (`step_count`). Scope: only where nothing downstream mixes tokens, in a stream model the head, in
  an unrolled model the last block's attention output, its MLP and the head.
- **R0 first strict certifications (2026-12-11).** The core decides the propagation share off contractions and in
  lower-bound rows, parameter-side init coherence and update attainment, each proved sound
  (`Proofs/Core/{Share,Coherence,Gradient}.lean`): 9 of 355 coefficients certify strictly.
- **Generated executed run (2026-12-11, R10 G3).** `AdamNet/Fwd*.lean`: a forward IR `FNet` (maps with their
  derivatives) generates its AdamNet net by reverse mode; `FNet.hasDerivAt_lossW` proves its gradients are the loss
  derivative where the maps are differentiable. Transformer: `tfF` (Fwd), `tfNet`'s gradients are the generated ones
  (FwdBwd), training is the IR run, `transformer_adam_gradient` (Gradient) replaces the hand-written Ops backward,
  `ExecBwd.lean`, the step bridge and the Python backward transcription.
- **O17 item 5: eight sampled sites unsampled (2026-12-12; `DRAWN_STEP`'s draws remain, O17(b)).**
  `softmax_mehler`: two softmax rows' correlations (forward and Jacobian) as a Mehler series with a Parseval tail
  (`mehler_tail`, shared with `act_corr_bound`), replacing `pair_moments`' draws; E Σ√w a binomial-series enclosure;
  derivative correlation maps read `act_corr_bound` through `Program.derivative`, with a derivative-Parseval lower
  tail; `lerp` through Gaussian closed forms; `offset` folded-normal or triangle / Jensen / Cauchy-Schwarz enclosures
  read through `enclosed_midpoint`; `depth_read.key_share` 1 − Σr⁴/A² (orthogonal keys stated, refused past the
  features). Refused until derived: Sinkhorn's first step, pool's shared Gram at logit RMS > 0, a gated
  normalisation statistic (`latent.py` deleted).
- **Kinks in the generated gradient (2026-12-12, R10 X1).** `AdamNet/FwdKink.lean`: under `FNet.Kinks K` (activations
  Lipschitz at K with their derivative off K, moment maps differentiable within a set their moments never leave) the
  times on a line where the loss derivative is not the generated gradient lie where an activation input is in K, and
  are countable when K is (`FNet.badTimes_subset_hit`). `transformer_adam_gradient` drops `NormPos`: relu-type act and
  zero RMS mean squares are covered again.
- **Box peak off coefficients in the staircase class (2026-12-12, time calculus stage 1b).** Where both brackets are
  in `core.time_class` (`onset._staircase`), `interval_params` attaches no `BOX_CORNER_PEAK` to a parameter whose eps
  a steady or lower-bracket reading sizes: every update is `mu` at readings at or above eps, so nothing else reads
  the box's largest value; its lower edge's premises size eps and stay. The run still states it for the range rows'
  transient regimes. No coefficient changed: Llama 39/39, K3 58/60 parameters lose it; V4.1 0/83 (outside: H2,
  eps unsized); 108 grid golden sections.
- **Shared adaptive Gaussian conditioning (2026-12-12, task 136).** `Proofs/Gaussian/AdaptiveQueries/`, claims
  `adaptive_gaussian`, `adaptive_matrix_gaussian`: the conditional law of a Gaussian vector given adaptive linear
  queries, and of a Gaussian matrix (entries N(m, b²)) given forward and transposed adaptive products in any order:
  known part + b (I − P_V) Z (I − P_U), Borel in the transcript, also with an independent random mark. One proof for
  the G10 transcript chain, VarDim β* conditioning and the Borel-feedback induction.
- **Execution dump runs again (2026-12-12).** #726's `GraphModel` reads the derivation's `ray_limits` /
  `outside_domain`, which the frozen record lacked. The record now holds every derivation and rule field the model
  section reads, each by a codec (`behaviour_dump.DERIVATION_RECORD`, `RULE_RECORD`); a test records the fields read
  on live derivations and fails on one unrecorded. The committed record gains the new keys at the values the frozen
  path used (verification null until the next `--freeze-rules`). `test_recurrence`'s past-refusal scan takes the
  builder's attrs (#693's `span` was missing, read since #726).
- **Onset recurrence in the verified core (2026-12-12, time-calculus stage 1).** `Core/TimeStep.lean`: the onset
  step `round` (history, upper / attained marks, inflated keys, the overstep refusal) and the staircase class check
  (H1, H2 decided); `staircase_collapse` and `staircase_feedback` proved (transient_irrelevance Thm A; `hN` stated).
  `onset._recurrence` steps through `core.time_round`, `_damps_nothing` skips the damped run by `core.time_class`;
  Python `_step_order` / `_step_attained` deleted; convergence is the full core state (F4). Release rules unchanged.
- **Transformer on the generated net (2026-12-12, R10).** Every Transformer limit theorem and claim runs on
  `(tfF c).net`; `tfNet`, `FwdBwd`, `Spec`, `FwdAgree`, `FwdEval`, the hand backward tags and rows are deleted
  (`FwdReg` gives the generated net's regularity, `FwdTags` / `FwdParity` its tag and parity structure); backward
  fields are `Fld.adj`.
- **Limit-side X1 (2026-12-12, R10).** `Net.mom_limit`, `avg_limit`, `own_limit`, `vown_limit` take piecewise kernels
  (`RegPW`) under `Net.NoAtom T (Ostar T)` (no atom at the kinks along the limit rows, steps ≤ T): the closeness
  calculus (`RowCalc`, `ContRows`) is generic over a `RowClass`, the frozen side runs on `frozen_rows_lln_pw`, and the
  PL copies of the chain are deleted. Stepped witnesses come with the routing PRs.
- **Floor bound and saturate in the core (2026-12-12, R0).** Over-stated reads (share at bound 1, a floored divisor's
  branch, an inexact saturation) bound no lower-bound row; per-op floor premises (`Generated.readingsAt`);
  `Proofs/Core/Floor.lean`. Strict 9 of 355; floor bound 205 → 0.
- **Interval r in the core's quadrature, a generated table, M_0..M_3 Mehler tails (2026-12-12, O17(h)).** `quad`
  takes a box of rational parameter ranges (`expectRat_sound`); r is parameter 0 over `gauss_quad.rms_range`, so
  float-noise r shares one request. `quad_table.json`: the core's replies at the gate set's cells, read by request
  digest under a stamp naming the library and the quad sources' digest; a slow test regenerates it. `mehler_tail`
  bounds the tail by interpolant test functions on the Parseval totals M_0..M_3: tanh (r = 1) and silu, gelu_tanh,
  sigmoid (r = 2) derivative maps certify at rho = 0.9, 0.99. Gate quad 7.0 ks (50.8 %) → 70 s (1.0 %).
- **AdamBatch routed through AdamNet (2026-12-12).** The batch MLP is an `AdamNet.Net` with the same slot layout
  (`AdamBatch/NetBridge`, `NetRun`, `NetLimit`); `Fstar`/`Gstar` are its `Ostar`, the run is its `exRun` (`run_toIR`),
  and the pointwise limits come from `Net.mom_limit` / `avg_limit_sites` through `toConst_reindex`. The closeness
  chain (`Exec`, `IdealProg`, `IdealPW`, `CloseBase`, `CloseInd`, `Exist`, `Limit`) and the `adam_batch_executed`
  claim are deleted; `adam_batch_outer_consistent` now assumes bounded act' and a Lipschitz expression; `KinkFree` / `NullTop`
  need r ≤ T (was r < T): the generic `NoAtom` also covers the step-T gradient sites.
- **Exact key share; P471-P473 refereed (2026-12-12, O17).** `key_share` is the exact share over independent uniform
  keys (P473 (2), (4)) as a certified enclosure (Gauss-Legendre with exact float-rule defects, Landau's Bessel tail),
  for any n including past the features; the orthogonal value bounded it on neither side. Referees: P473 exact, its
  remainder constant 67 → 138; P472's σ² coefficients exact (after a convention fix) but its remainder vacuous at
  T = 20; P471's reduction exact, its certificate ~1e15 operations. Sinkhorn and the shared-Gram pool stay refused.
- **Nondegenerate desideratum and attend's prune in the core (2026-12-12, R0).** Its rows rebuilt per op at exact
  scales (`Cert.nondegenerateRows`); a prune over unknowns where none decides a comparison (`pruneKept`).
- **Exact sign of a log-linear form and data exposure in the verified core (2026-12-12, time calculus Units).** `sign-log`
  (`signLog_sound`) decides Σ q ln r exactly, ties included, for every comparison `certified` made (`sign_of_log`,
  `product_is_one` and their helpers deleted; 14x faster cold); `unit-shift` (`sval_unitShift`) is the one op reading a
  routed parameter's batch and tokens. Without the core these comparisons refuse. Release rules unchanged (182).
- **Batch / duration schedules decided in the verified core (2026-12-12, time calculus Gaps and Program).** Filter
  orders on any clock B^b K^s (b, s ≤ 0; K steps) come from one proved report (`time.filter`, `time.clock`: sum,
  squared-weight ratio, signs, memory, run-long carrier; crossing orders refused with their witness), and
  `sde.schedule` (375 lines, 21 memory-class branches) is a marshaller over one program (`time.schedule`) whose emitted
  lr, eps, decays, RMS, diffusion and premises are proved from the reply itself; 32 mutations of it fail the proofs.
  Readings that hold only at the given base betas are bound to them at render. Release rules unchanged (182).
- **Channels-first index maps (2026-12-12, P0.14).** Pool, crop, roll, nearest resize and spatial unfold read
  positions over the grid (`counts.position_axes`, one reading with the oracle); window cover proved at every shape
  (`spatial_pool.covers`, differential test against executed pools). `test_soundness` REFUTED: pool, crop, roll gone.
- **P475 refereed and implemented; pool's shared-Gram stream stays refused (2026-12-12, O17(a)).** P471's reduction
  evaluated by P475's certificate (C1-C3) encloses W_z's E tr(JCJC) to ≤ 2e-4 in 1-2 s and passes execution (commit
  4e00843), but SGD's W_v / W_out / W_in gains read 0.85-0.87 at logit RMS ≥ 1:
  they need E pᵀCp and mixed-level Gram moments (P476). Not shipped.
- **Sinkhorn's first step certified (2026-12-12, O17(a)).** `sinkhorn_moments` encloses the executed map's
  moments over Gaussian logits (n = 4, T ≥ 20, eps ≤ 1e-6, RMS ≤ 0.05): exact σ^2k (k ≤ 5) by P474's integer-node
  cubature plus its majorant and Gaussian-complement remainder, in arb; E[J^T S J] for any cotangent S, E√q and E q²
  for invariant S. Matches execution (Adam: W_res 0.98, E_r 1.03, embed 0.99; SGD within 3 %); 11 s per (T, eps),
  cached. Muon still refuses there: the logits' gradient is correlated along the streams (`_law_entries`).
- **The onset recurrence's state crosses rounds unchanged, proved (2026-12-13, `hN`).** Python echoes the core's own
  state text, and parse ∘ show is the identity on every state a round emits (`round_roundTrip`), so `staircase_feedback`
  no longer assumes it; carried orders are compacted in the core by certified equalities (`sval_compact`,
  `sval_stepOrder`), 1.5x to over 100x faster per round on multi-term histories. Release rules unchanged (182).
- **Adam's betas refused at b2 <= b1^2 (2026-12-12, todo B1 C4).** `check_betas` refuses
  0 < b2 <= b1^2 (exactly) for the Adam family (AdEMAMix and Graft through their inner step), Shampoo (total
  exponent 1/2) and SOAP (`adam_direction_bound` (a), `BetaUniformStep`), also on stock groups (their rule's
  transform): there the step's bound grows with the run's steps.
  The core's horizon route (`clockBound`) decides only at b1^2 < b2. Plant on (0.9, 0.5); release rules unchanged.
- **The rule model's prune is the engine's (2026-12-13, R0).** `Gains.prune` drops a term only below another by a
  difference reading no unknown (`pruneBelow`), as `rules._prune`; the replay of a prune over unknowns keeps exactly its
  terms (`pruneKept_terms`). Route's aligned product and feature reduction's init mean and trained coherence rest no
  claim: their rows are upper-only.
- **Init coherence on slices and agreeing branches (2026-12-13, R0).** The core reads a sum CLT where an input is
  sliced along each summed coordinate by a draw no other input reads (`Core/Slices.lean`: attention scores); a decided
  choice between branches with the same terms reads nothing (attend over a count its axis does not grow); a coherent
  average rests on `coherent averages` stated. Init coherence first-blocks 61 rows (llama's rope scores), was 208.
- **`NoAtom` takes gradient sites at t < T (2026-12-13, R10).** Instruction sites stay at t ≤ T; `RowCalc.reR_all`,
  `close_sreR`, `svdirQ_c` take the row sites at their step separately, so AdamBatch's `KinkFree` / `NullTop` are back
  to r < T.
- **Slices in classes and through a head split (2026-12-13, R0).** A slice flips a fixed-size class of coordinates
  (rope's pairs: 2), so a sum over pairs reads CLT from above only (a pair may cancel inside: no lower witness); a head
  split carries one-coordinate slices (`Primitive.regroups`). Init coherence first-blocks no row (was 70, llama's
  scores); those rows now stop at desideratum coverage.
- **Exact scales through uncorrelated sums (2026-12-13, R0).** An add or bias whose addends all but one flip alone has
  its terms' largest as exact scale; non-lazy rows are imposed at every choice of the inputs' forms, a nondegenerate
  read takes the form largest at x*. gpt's `ln1_0` is covered (its rows now stop at `ln2_0`, past attention); a
  cancelling sum (x - x) no longer gets an exact scale.
- **A lookup's delta replay is attained (2026-12-13, R0).** A sign update on a lookup's one-hot input is one term
  (`sign_update_onehot`), so its `sign_update_coherence` roles are exact there (`oneHotUpdate`); a role reading the
  change of an operand with none is absent; an acting rule's parts and emissions are classified by their route
  (`directRoutes`). gpt's wte / wpe calls are attained; they now stop at `ownPaths` (their update's gradient path is
  not shown attained), and the first blocker is `ln2_0`'s non-lazy row.
- **DeepSeek-V4.1's Adam eps all sized, its derivation in the staircase class (2026-12-12).** A key mask's visible keys
  are a proved lag (`maskLag_sound`) and a masked score places its operands only through whole-row readers with live,
  separate operands (`flow_sound`, `demand_sound`): 83 of 83 eps sized (was 68), eight of them smaller (findings
  2026-12-12, orders derived twice and measured), `core.time_class` true on both brackets. No eps master sized is lost
  (1,472 parameter readings over the zoo, grid, community and release models).
- **`NoAtom` takes gradient sites at t < T (2026-12-13, R10).** Instruction sites stay at t ≤ T; `RowCalc.reR_all`,
  `close_sreR`, `svdirQ_c` take the row sites at their step separately, so AdamBatch's `KinkFree` / `NullTop` are back
  to r < T.
- **Pool's shared-Gram first step at logit RMS > 0 certified (2026-12-13, O17(a)).** `gram_softmax`: P476's reduction
  (refereed, F1; P471's Q one of its term lists) by P475's certificate: E tr(JCJC) (W_z), E pᵀCp (W_v, the output's
  power), E (pᵀCp)² (its kurtosis), each chain map's energy E_l / w_l (W_in, passed down by `Coupling.below`), each
  summed per chi law, its width checked where read. Refused: overlap halves (C4), widths outside 4..64, m > 16, > 3
  widths, RMS > 4. SGD's gains are within 1 % at a small readout. At the default readout the remaining gap is the
  loss gradient's target mean, coherent over the uses (findings 2026-12-13). It is derived on a linear chain
  (`Population`: SGD 0.66 → 0.99; a step that is not entrywise refuses it, `coherent_mean`), stated elsewhere
  (`TARGET_MEAN_INDEPENDENCE`), and refused on coupled gradients past a |x|^2-weighted Cauchy-Schwarz bound
  (`coupled_population`). The release replicas compute no first step (several losses, or an undeclared objective).
- **AttentionAdam on `AdamNet` (2026-12-13, R10).** The attention network is an `AdamNet.Net` (`AttentionAdam/Net*.lean`); limit, avg_limit, outer_consistent and network_law are its generic limit, the step-1 sign and an order-free step-1 pivot theorem are proved on it over the generic Cholesky-stage API (`AdamNet/Piv.lean`); the bespoke Layout/Rows/.../OutOne chain and `attention_adam_t_steps_executed` are deleted.
- **NormAdam on `AdamNet` (2026-12-13, R10).** The normalised network with a trained gain is an `AdamNet.Net`
  (`NormAdam/Net*.lean`, `NetBridge`, `Layout`); its executed run is the net's (`AsNet.toIR_run`, per-state `ScaleOK`),
  the limit, avg_limit, eps0 and relu claims are the generic net limit, `norm_mlp_adam_t_steps_executed` is dropped and
  the bespoke Exec/Close/Exist/Limit chain deleted. `norm_mlp_adam_outer_consistent` now assumes act' bounded and
  `e.LipWF` (the net's limit theory reads them); `K T = 5T + 8`.
- **Sinkhorn first step from copied streams (2026-12-13, O17).** mHC's n identical streams leave the Sinkhorn logits only
  the column-sum defect; `sinkhorn_defect.gradient_moment` bounds it absolutely (n=4, T≥20, ≈1e-58 at eps 1e-6,
  σ 0.05), read as a zero step for every optimizer whose sub-damping degree is ≥ 1 (`_check_sub_damping`, from the
  transform descriptors; Lion, LAMB refuse). The residue propagates and is checked where it meets a signal.
- **Solver checkers in the verified core (2026-12-13, O39).** `Core/Solver.lean`'s LP, uniqueness, pruning, search,
  envelope and fixed-point checkers run on any derivation's data through the core's `solver` request
  (`Core/SolverData.lean`; `answer_sound`, `accepts_sound`); the 13 per-model certificates and their generator are
  deleted, the Python side only serialises (`claims/solver_certificates.py`) and selects candidates (`lp.py`).
- **RuleCheck activations through the language proof (2026-12-13, O39).** `Reads`/`reads_sound` and `GenFwdHyp`
  (`RuleCheck/LangReads.lean`, `LangAct.lean`) cover the generated forward rules of the activations and stream;
  their per-op `FwdHypPrim` constructors, `forward_*_sound` and `_of_claim` copies are deleted.
- **Credit follows certification (2026-12-13, O33).** A justified LP row counts only if each claim it reads is
  Lean-credited for the row's side and its own conditions (`Core/Credit.lean`, `certified_credited`), from a generated
  table (`Generated/Credit.lean`, 274 claims) that `#check_credits` in `TensorEngine.lean` checks against each claim's
  `_holds` theorems (present, stating its generated statement, standard axioms only). Blocker family `credit <claim>`;
  `tools/cert_whatif.py` ranks the credit targets. Strict 15 → 11: mlp's `mu[W_in]`, `sigma[W_out]` and
  lookup_mlp's `mu[embed]`, `sigma[W_out]` wait on `propagation_split`, whose `identity_under` (`canonical built
  part`) is stated but no row's premise (`Rests`).
- **Shampoo and AdEMAMix beta domains (2026-12-13, todo B1 C4 analogues).** `check_betas` refuses Kronecker at
  b1 >= b2^min(e, 1/2) for every total exponent e > 0 (`power_direction_bound`, `BetaPowerStep`; the e = 1/2 case
  reading `adam_direction_bound` is folded in) and AdEMAMix at alpha > 0 at beta3^2 >= beta2 (`ademamix_slow_moment`
  (e), (f), `BetaSlowStep`), the paper's defaults included. Hypotheses read their transform through `at`. Plants on
  each; release rules unchanged.
- **Adam MLP limits through AdamBatch (2026-12-13).** `adam_mlp_pw_limit`, `adam_mlp_t_steps_limit` and the nine relu
  claims are the batch limit at B = d = 1 read on K T coordinates (`AdamNet/Horizon.lean`: the K-horizon lemma, the
  trailing batch use is unread; `Programs/Adam/{BatchRows,NetBridge,Limit}`); `AdamRelu/{Ideal0,PivPos,PivRelu,
  NullRelu,NullMom,Momentum}` and the bespoke Limit proofs are deleted, the Monte Carlo tests of Lean-proved limits
  too. `adam_relu_null_h1` runs to r <= T (batch `null_h1` strengthened).
- **Master theorem on compiled programs (2026-12-13, O34 stage 1).** `Core/Netsor.lean` compiles a certificate's
  bound graph at x* into a NETSOR program (square Gaussian/zero-init layers, relu/tanh/silu, μP gauges; refuses the
  rest). `compile_sound` ties every op, the loss inputs and every gradient row to `Ops/`; `rows_converge` gives each
  row's limit under `pivots` and no relu kink. Not yet read by the checker.
- **Activation moments certified by the core (2026-12-13, R10 stage 2).** `constants.act_moment`, `act_abs`, the
  derivative moments and kurtosis now read the verified `quad` enclosure (relative check at 1e-4; kurtosis from inputs
  at 1e-4/4) instead of uncertified float Gauss-Legendre, which is deleted with its accuracy tests. `Core/Gauss` grows
  through exp(−u²), 1/√·, abs and sign, so gelu′, sqrt_softplus′ and bounded_decay′ certify; a derivative through the
  sign of a varying slot raises `NoWeakDerivative` (it had read as zero) and Hermite totals stop there. The quad table,
  stale since #754 so every request ran live, is regenerated. Derivation goldens byte-identical.
- O34 stage 2: the SGD tape of a compiled program (`trainCheck`, `train_sound`, `delta_spec`, `train_converge`).
- O34: at a forward call of a square ungrouped drawn matrix whose compiled init row is a homogeneous relu / linear chain
  of initial columns, the checker replaces the two forward independence premises by the stated "Gaussian init draws":
  `limitOps_sound` (the row's mean square has a positive limit, the master theorem), `limitOps_gauge` (the row scales
  exactly with per-matrix factors along its chain, so it is Θ(n^shift) across the LP polyhedron). Not the change,
  backward, attained or lazy calls. The `limit` report line carries why none is read.

- **Pivot lemmas shared** (2026-12-13, R10): `chol_stage`, `slope_ne`, `eg_zG_update_lt/self` are stated once in
  `GenX/PivotRow.lean`; the AdamBatch, NormAdam, Adam, Muon, MuonBatch, MlpT, AdamNet and StableDegree stage / slope
  copies are deleted, the row-update lemmas of the families kept as one-line instances.
- **Certain reads at two levels** (2026-12-14, P470): the core no longer certifies a gradient that executes to zero
  (cat then crop, roll, negative pad, regroups, unbind, stack slices, position folds, adaptive pools: 14 on the grid,
  0 now). EVERY / SOMEWHERE reads, `whole`, `moves`, `covers`, fixed and scaled `regroups`; soundness proved against
  a support model (`Proofs/Core/ReadsLevels.lean`, `ReadsTransfer.lean`, `ReadsRegroup.lean`), Allowed / Covers
  deleted. Release coefficients unchanged; three premises newly cited.
- **General whole-run step bound (2026-12-13, B1 C4).** One claim, `step_bound` (Cauchy-Schwarz constant
  S = Σ a_k²/b_k of a filter over a running second moment: sharpness, eps placements and exponent e, Hölder, the
  unbounded step N'/phi(V') at the core's growing or unsupported verdicts, proved on Adam's executed step, monotone
  majorant, Minkowski), decided in the verified core (`Core/StepBound.lean`) over `Transform.step_bounds`.
  `check_betas` refuses on the proved verdicts for every degree-0 step not fixing its own size (`step_size_fixed`);
  degree != 0 stays `power_direction_bound`'s. Deleted: `adam_direction_bound`, `adam_horizon_bound`,
  `ademamix_slow_moment`, `BetaUniformStep`, `BetaSlowStep`, `adamForm`, `RUN_WITHIN_STEPS`, `ADEMAMIX_SLOW_BOUND`.
  Release rules unchanged.
- **`propagation_split` credited (2026-12-13, O33).** `identity_under` conditions only an exact credit
  (`claims/lean_credit.py`, which `formalization_map.conditions` now reads): a one-sided claim's Lean statement proves
  its side without it, and `propagation_split_identity_holds` bounds above for any built part. Strict 11 → 15 (mlp 9
  of 9, lookup_mlp 6 of 6); no credit target left.
- **Nested certified moments** (2026-12-13, O35): core `nest` / `nest-shift` (`Nest.integrate_sound`,
  `Nest.translated_sound`); softmax row moments (Laplace identity on translated blocks) and `chi2_mean` read its
  enclosures through signed interval propagation to the final read; float row machinery and scipy path deleted;
  quad table holds the replies. Goldens unchanged.
- **Verification scales with the change** (2026-12-13, O37): `tests/disk_cache.py` entries stamp the files their build
  read (`tests/read_stamp.py`), so an unrelated merge keeps them; `tools/affected.py` maps a diff to the tests whose
  recorded reads or module-level imports it touches, plus the behaviour dump; `tools/land.py` squashes a branch onto
  master, runs that set on the combined tree and pushes only if master did not move. The scheduler shuts down a
  worker whose leftover memory blocks the next unit (projection 9,337 -> 8,605 s); `_bases` and `resolve_assumptions`
  read their graph once per scope; `test_grown_map.py` restored (the grown-operator decisions nothing else checked).
- **Damped sign action** (2026-12-14, O35): the first damped Adam step's moments E[Z F], E[F²], E[(Z F)²],
  F = Z / (|Z| + u), are certified core enclosures at every damping (small u: sign(Z)(1 - u/(|Z| + u)); large u: the
  quotient rescaled by 2^-e), meeting the sign limit as u -> 0; a float-underflowing moment is refused. Quad table
  replies unchanged (stamp only).
- **Theorem 1' in Lean** (2026-12-14, task 136): `dyck_rate_uniform` / `dyck_rate_subpoly` (P483 Theorem 1', P484 chain
  lemmas) with constants fixed by program, class and polynomial envelope, not by the observables; Theorem 1 derived from
  them. Old tracking route deleted; DyckTracking files folded and split by concept.
- **Certified Mehler tail** (2026-12-14, O35): the bound enclosing h(rho) = sum a_k rho^k from interval coefficients
  and falling-factorial totals is a verified-core certificate checker (`Mehler.sound`: test polynomials checked exactly
  on a window and by a Bonferroni tail past it); `mehler_tail.py` keeps only the untrusted search. Mehler's formula and
  Parseval stay the callers' cited premises. Enclosures equal or tighter (lambda 30, rho = 1 - 1e-6: 1.5e-6 -> 1e-13).
- **Mehler / Parseval / Stein proved for activations** (2026-12-14): `HermiteGauss.correlation_mem_enclosure`
  (`Proofs/Core/{HermiteGauss,HermiteDensity,MehlerFormula,HermiteDeriv,MehlerFits}.lean`): Hermite orthogonality,
  the Ornstein-Uhlenbeck diagonal action, polynomial density in L2(gamma), Parseval, Mehler's formula and
  c_k(g^(j)) = c_(k+j)(g). For g in L2 the coefficients, M_0 and the Mehler sum are proved; the totals M_j, j >= 1, need
  g C^j with polynomially bounded derivatives. An accepted `Mehler.answer` then brackets E g(X) g(Y) (`mehler`'s proved
  table names it). Premises: the M_j and He_k programs denote their quantities; each activation's program meets the
  derivative hypothesis. Uncovered: bounded_decay's M_1 (derivative kink), `softmax_mehler`'s multivariate Parseval.
- **L2 norm first step** (2026-12-14, O35): an L2 norm derives as an RMS norm at eps/n with a 1/sqrt(n) gain
  (`Norm._rms_form`); a clamped one (every traced `F.normalize`) reads unclamped when a closed-form chi^2 tail bound puts
  its clamped rows' effect within `MOMENT_TOLERANCE` (`clamp_error`, stated `NORM_CLAMP_NEGLIGIBLE`), else refuses.
  Checked against execution at 48 seeds (gaps <= 2.5%). A fixed-size group's statistic (norm ~938) stays refused: its
  certified nest enclosure reaches 0.6% in 580 s, ~60x short of the tolerance.
- **Rules restrict to their rays** (2026-12-14): `Graph.along` pinned a multiplier free on depth alone on a ray growing
  depth with another axis, so readout_stack/SGD's merged derivation solved another problem; it now varies along a ray
  one of its free axes grows on. `tests/ray_restriction_audit.py` derives per axis and on each diagonal: the separate
  point, its stated coefficients taken from the ray, must be the ray's up to a rescaling (`uniqueness.rescaling_problems`,
  which now also moves each tensor's forward, change and inverse gradient together, and each parameter's init and
  update). Every grid graph under SGD, Adam and Muon passed it (one run, this change); the test audits six.
- O36 piece 0 (premise derivation, infrastructure): `Stated.consequence` is `Claim.rests` (`Premise` for one stated where it is used); `rests.DERIVED` (empty) names the premises a read logs in place of a hand site, kept per op in `Derivation.op_stated` / `stated_at`. Rests.lean, Credit.lean and every derivation golden unchanged; Generated/Decay.lean moved one "Mentioned, not read, by" comment line (`decay_reading.run_record`, `decay_reading.readings`). `Claim.premises` now includes `rests`, so `irreducible` and `discharges` are checked against them.
- O36 piece 1 (route margin, the first derived family): `route.own_stated` no longer lists `ROUTE_MARGIN`; `rests.DERIVED = {route margin}`, so a route op states it where its rows' reads of the `route_flips` claims logged it (`Derivation.op_stated`). `tests/premise_audit.py` (premise lint, `tests/test_premise_lint.py`): built by one `Stated(`, no hand site (module names, attributes and local imports), none stated that no row logged. Derivation goldens and `_premise_lines` / `stated` / `param_stated` unchanged over the moe grid cases and the nine release replicas.
- **Softmax rows over score classes (O35, 2026-12-15).** nest-shift's inner kernels carry a rational translation
  ratio (`Nest.translated_sound`, standard axioms; r = 1 replies byte-identical), so a row's keys may sit at several
  score scales (keys independent) or share a Gaussian part against a zero key (equicorrelated keys): softmax's
  unequal-variance and shared-part refusals derive from certified row moments. A sink beside correlated keys stays
  refused (its first step misses execution; todo R10). Found: `centred_share` counted zero keys; ln 1 hung the table
  (Fraction of 1E-10^18).
- **predict from the term for 16 kinds (H3, 2026-12-16).** `laws.evaluate` gains one law for elementwise arithmetic
  over independent atoms (inputs, parameter entries, draws, constants; broadcast copies read cosine 1), a radial law
  for a computed source, and reads of folds, stops and position picks; add, attend, bias, dropout, gain, lerp, linear,
  mul, offset, reshape, residual, scale, stop_gradient, stream, stream_map and zero lose their `predict` (allowlist
  1,421 -> 1,405). Found: `init_gain` ignored a kind's own start (nGPT's alpha read 1, not 1/residuals) and the
  normalised residual's rho ignored alpha (alpha 0.2: measured 0.209, derived 0.178, shipped 0.302).
- O37 expaudit (2026-12-16): deleted the tests of `experiments/` code and finding validations (low_side Monte Carlo, replica gate synthetic cells, stage1 rows file, fused measured pair, first-order ablation), 1.4 ks recorded (fused unrefreshed).
- O37 derive cache (2026-12-16): a derive refreshes its own copy of the graph (`solve.unstepped_graph`), leaving its argument untouched (`param_groups` and lint's liveness read `solve.refreshed`), and a traced parameter map is a value, not a lambda, so the run-wide cache stores release replica derives (DeepSeek: second derive 268 -> 2 s).
- Premise statements (2026-12-16): a nondegenerate read premised by `regimes` (an open scores read, head_dim ∝ width)
  is no longer also reported unmet (`unmet` reads `degenerate`; the solver checks the row's witness, `unwitnessed`);
  a sum the graph makes identically zero (`affine_lineage.identically_zero`) decides "correlated operands do not
  cancel" failed and refuses the coefficients reading it instead of stating it. No coefficient moved.
- H1 batch 1 (2026-12-16): `sum_rule`'s parameter site and `own_gains` derived from the term (`defn.accumulate`,
  `defn.structure`); 18 overrides deleted (allowlist 1,405 -> 1,387). Fixed: drop path and a buffer scale claimed an
  exact own coefficient (now inexact).
- H1 batch 2 (2026-12-16): `forward_zero`, `backward_zero` and `changes` derived from the term's jet in the core
  (`scalar.jet`; a `draw` leaf, both bilinear splits), `gradient_order` and `keeps_entries` from the term; 35 overrides
  deleted (allowlist 1,387 -> 1,352). Fixed: attend's output can be zero, stream_map input 0 and `zero` read no value.
- **first_step_profile from the term (H3, 2026-12-16).** A kind carries a first-step gradient's per-coordinate scale
  when its term reads each input only at the output's coordinate (broadcasts allowed) and any coordinate-varying table
  is only added (`pointwise.carries`); 12 `first_step_profile` attributes go, plus three dead ones (allowlist 1,136 ->
  1,121). A varying table times the input (scale) and the normalised residual (a projection) now refuse a profiled
  gradient instead of carrying it; stop_gradient, a position-broadcast expand and depth_stack carry. The nGPT
  residual's stream/branch independence (`UNCORRELATED_WRITES`), which its predicted moments rest on, is now stated
  with its derivation, not only by the precision analysis.

- 2026-12-16 (O37): per-case mutant tests deleted (conformance primitive / frontend / KDA / module wrong-init); `validate:conformance` and `validate:module_conformance` plants guard the checks.
- **O37 softmax change audit (2026-12-16).** `tests/softmax_change_audit.py` moved to `experiments/softmax_change_audit.py` (finding: findings_log 2026-12-01); its tests and plants deleted, test graphs in `tests/joint_router.py`.
- O37 tailaudit (2026-12-16): deleted the remaining tests that only exercise `experiments/` code (demos seeds/plan/analysis, release sweep/gates/preflight/slurm/coord statistics, trainer bookkeeping, sphere-rank and onset summaries; 11 files and parts of 15), 1.15 ks recorded.
- H1 batch 3 (2026-12-16): `affine` derived in the core (`scalar.affine`: `affinity_sound`, and `plain_sound` for
  `parameter_jacobian`, the Jacobian reading the parameter only); the certificate's `zero` decided in the core from the
  op's term program (`decideZeros_spec`), `passes` from the term's copy where the op has one (`atInit_passes`); allowlist
  1,264 -> 1,249.
- Engine speed (2026-12-16, O37): byte-identical goldens, certificates and `claims_read`. `rule_memo.once` restarts
  at `MAX_KEYS` (a 256-entry bound emptied it every pass); onset's raise bears read on first use; `Unattained` and
  `position_reads` once per scope; an onset recurrence's exact states and `built_parts` once per exact inputs.
  Kimi K3 HyperP 1,453 → 537 s, DeepSeek V4.1 dual 371 → 231, HDiT 25.5 → 15.3, Llama 7.8 → 4.1.
- `predict` from the term, batch 2 (H3, 2026-12-17): contract, mix, feature_reduce (a CLT over feature labels,
  `laws._clt`), expand, grouped, hyper_residual derived; allowlist 1,088 -> 1,082. feature_reduce's "no logical slots"
  `laws._clt`), expand, grouped, hyper_residual derived; allowlist 1,081 -> 1,075. feature_reduce's "no logical slots"
  refusal goes: the CLT sums independent input coordinates whatever slot names them. Fixed constant tables and means
  (`laws.Coords`): per-coordinate mean, second moment and a signed centred profile, exact for products with tables
  (the corpus's `x t / t` 8.56 predicted vs 8.56 measured, was 7.0 vs 3.94); every reader assuming even mean-zero
  entries, hand `predict`s included, refuses them. The evaluator's refusals are `FirstStepRefused`; mix over pair
  values now refuses at prediction (operands of different Gram sorts), where the hand rule multiplied their rhos.
- Theorem 3 maps (R3): `dyck_feedback_rate` holds with scalar maps locally bounded and continuous at their centres
  (`MapsCont`; `fb_rate_cont` over `fb_bad`, `exists_modulus`), witnessed at `x ↦ √|x - c|` (`sqrt_usage_witness`).
- Engine speed (2026-12-17, O37): a sweep skips its confirming pass where every stream op read its final change;
  probes read the rule memo. Byte-identical; Kimi K3 HyperP 511 → 478 s, DeepSeek V4.1 dual 226 → 204.
- H1 batch 4 (2026-12-17): `lipschitz` derived from the term by one calculus (`defn.lipschitz`, a rule per term node);
  13 kinds' `lipschitz` and 12 kinds' `lipschitz_layouts` overrides deleted (allowlist 1,121 -> 1,096). Found:
  shipped `Norm.lipschitz` is unsound near zero (1/sqrt(eps) where the clamp needs 1/eps; todo O8).
- R3 local jets (2026-12-17): `dyck_feedback_rate` takes P484's local θ-jets (`LocalJets`: regular mixed-derivative
  jets with polynomial envelopes near the compact centres of steps k..K) in place of global `PolyJet`; the polynomial
  rates take uniform-radius `JetBoxes`; `exp_usage_witness` (moment E u₀², gate `u₀ e^{-θ}`) is no global jet, and D_R
  is nonempty for it (`unit_mem_dyckRegion`).
- H1 batch 5 (2026-12-17): `trace` / `traced` derived from a declared `Surface` (`defn.surface`: the torch function, its
  op inputs, parameter, dims and the leading roles it hard-codes) checked against the term; delta_rule, hyper_residual,
  shortconv and stop_gradient's overrides deleted (allowlist 1,096 -> 1,088).
- H1 normaliser Lipschitz (2026-12-17): one term rule for u / root(s(u)) (`defn.lipschitz._Walk.normalised`, P489's
  refereed table: eps added or clamped, mean or sum, matched centring, groups, a floor premise on u's RMS measured from
  the term, `numerator_rms`; one recogniser, `structure.core`); norm and residual's `lipschitz` / `lipschitz_layouts`
  and norm, residual and depth_read's `normalised_rms` deleted (allowlist 1,088 -> 1,081), depth_read reads the same
  constant.
  Fixes todo O8: `F.normalize`'s constant is 1/eps, not 1/sqrt(eps); an l2 norm's floor constant is r / sqrt(n).
- Structure field `sends` / `live` (2026-12-17): computed in the core from each op's term (`Cert.decideLives`,
  `Scalar.liveSlots`; dead slots proved, `liveSlots_dead_input` / `_param`), reached from the loss; a `true` stays a
  may-reach trusted as reach on the sent `ign` / `cut` (`onset.gradient_cuts`). Python sends `sends` / `live` only for an
  op without a term. Grid and defn corpus: 1,608 term ops agree.
- H1 sum_rule batch 2 (2026-12-17): `Primitive.sum_rule` reads a linear sum's gain off the derived scales from the
  term (`accumulate.product_gain`: a contraction of leaf products or a sum / mean of one, forward against the output's
  trained scale, backward against this use's pulled-back gradient), resting on the premises stated at the op and a
  trained reading once a scale it reads changes; it sums a `Bc`'s copies (their gain this use's gradient over the
  cotangent's: K at init for identical copies) and a stack fold's later reads. `Const.scale` is tied to the callable's
  value by `test_defn`. contract, depth_push, expand, feature_reduce, feature_softmax, mix,
  position_reduce and softmax's overrides deleted (allowlist 1,081 -> 1,073). Fixed: contract declared gradient sums
  of graph inputs the backward pass never forms; position_reduce's table missed its gradient's sum over the rows;
  attend's gradient gains read the input's total gradient, not this use's (a gain below K/2 at parallel_block init).
- Test memory (2026-12-17, O37): a worker's 7.7 GB was `test_conformance_coverage_replica`'s 32x DeepSeek V4.1 builds
  kept as cyclic garbage (fx proxies' frame cycle, recursive closures holding the builder's records, torch's graph
  modules), which no full collection reached past the cached derivation's 2.3M objects. Those cycles gone, a seed's
  forward freed before the next, and `tests/cached` freezes each fill: `_evidence` 32x peak 7.1 → 4.0 GB.
- `constants` from the term (H3, 2026-12-17): `defn/constants.py` evaluates each kind's Defn in an abstract domain
  (a known value, or unknown finite / positive / nonnegative / any, with an input-entry identity), through
  `run._Interpreter`; 38 kinds lose their hand rule, allowlist 1,075 -> 1,037 (concat, linear, route keep theirs).
  Equal or stronger on every corpus case; the deleted rules' 0 x -inf claims (contract, depth_read, mul, pool, mix,
  delta_rule, scan, hyper_residual, feature_softmax) executed as NaN. `soundness.check_constants` now runs partly
  known inputs in the model dtype and float32, with plants on the derived rules; route's hand rule is refuted there
  (listed). `run._co`'s `winner` read its axes off the first operand's layout, not the aligned output's: fixed.
- Cheap share step (2026-12-17): `_derive_with(couplings=False)` skips what `_ShareStep` drops (uncancelled and
  desiderata statements, ops' decisions, exact copies, the previous-solve check). Byte-identical goldens; claims_read
  identical on the golden grid, replicas and spread. gpt 3.42 → 2.98 s, Llama 4.86 → 4.30 s, HDiT 17.3 → 15.9 s,
  DeepSeek dual 242 → 233 s, peaks unchanged. Exact reuse of the first share evaluation for the nothing-built one
  is out: it is a different solve (one init sigma, then every later scale). Deriving the plain build from the
  desiderata build is out too: its attained-change rows read exact scales.
- `route`'s `constants` derived (2026-12-17): its hand rule (exact 0 where a known zero meets a -inf score: NaN) is
  deleted, `constants` allowlist 3 -> 2 kinds (concat, linear), route off the soundness REFUTED set. Two general rules
  in `defn/constants.py`: a varying output's kind (finite, positive, nonnegative, finite or -inf, any) crosses op
  boundaries (`Known.kind`, `Step.kinds`; an op with no rule reads ANY, concat and linear carry theirs), and a row
  witness (a top-k mask, k >= 1, times a positive finite factor; exp of x minus its slice's finite maximum) makes a
  sum over its axis positive, so a normalised weight's divisor is nonzero. POSITIVE is now underflow-robust: exp is
  only nonnegative (exp(-200) is 0 in float32: 0 / 0). A product of more than one unknown positive is nonnegative (cumprod underflows); linear reads a
  finite-or--inf input as any. Lost versus the one-op rules: sink_softmax's masked-entry zeros
  (its shift also maxes a sink). `check_constants` draws inputs in their producers' kinds and refutes an entry outside
  its kind (plants: a product read positive, a row witness kept through a factor that may be zero). Deleted with the
  last per-entry reader: `divisor`'s measured path, softmax's `readable`, pool's `_slots`. No executed miss in float32
  at logit scales 1e2 and 1e3 on every exp term, master's included.
- `first_step` from the adjoint, increment 1 (H3, 2026-12-17): `defn/linear_step.py` reads a deterministic linear term
  (output = constant x one input or a fixed zero; `diff.adjoint` gives each input constant x seed or none) into the
  `StepRule`, as `Primitive.first_step`'s default; any other term refuses. stream, stream_map, stop_gradient, zero, scale
  lose their overrides (allowlist 32 -> 27). Differences from the hand rules, all derived-right: stop_gradient now carries
  its input's uses and along (output equals input); stream_map's output uses are the mapped value's, not the stream's;
  scale refused a scalar table and silently ignored a buffer, now derives the first and refuses the second.
- **Hooks family M: parameter uses from the term (2026-12-17).** 19 hooks (`param_roles`, `gradient_support`,
  `base_gain`, `base_counts`, `propagation_fans`, ...) read one `ParameterUse` from the labelled term; 44 allowlist
  entries gone. A sliced shared weight's base gain is 1/√(executed fan), not the stored one; `param.support` asks
  `Core/ParamUse`. Goldens byte-identical. Leftovers: todo O13.
- **Hooks family S: scalar bounds and activation facts from the term (2026-12-17).** `entry_floor`, `entry_ceiling`,
  `noncancelling`, `dead_entries`, `kinked`, `contraction_certificate`, `centred_mean`, `conditional_mean`, `variant`
  and `decided` read the term (`defn/bounds.py`, `Core/ScalarBounds`); 26 allowlist entries gone. Fixes Scale's
  `noncancelling` for a table such as [1, -1], [0, 0] or [1, 0]. Leftovers: todo O13.
- `_count_gated` once per op (2026-12-17): `_row_premises` walked each op's rule set per charged entry (gpt: 340 walks for
  43 ops). Byte-identical goldens and certificates; gpt 3.15 → 2.84 s, Llama 4.58 → 4.05 s, HDiT 15.6 → 14.6 s. The
  onset recurrences repeat no exact state (DeepSeek: 22 states, all distinct) and DeepSeek's 12,322 HiGHS runs repeat
  558 LPs (1.3 s): neither has exact work to reuse.
- `first_step` from the adjoint, increment 2 (H3, 2026-12-17): `linear_step` reads a sum of constants times inputs
  (add, sub, neg, the residual's `x + f b`) and `step_constants.combination` is the one correlation-aware forward sum
  (second moments along fixed axes, uses, kurtosis, flags, means, cosines; cotangent per input from `diff.adjoint`).
  add and residual lose their overrides (allowlist 27 -> 25); lerp keeps its (a trained weight, not a constant). Residual
  now also derives `along`, `rms` and the summands' radial split, as add did; the hand rule dropped them, and
  crashed (`None + Mono`) on a random-gram stream without a derived init scale.
- Certificate `sums` from the term in the core (2026-12-17): `GOp.decideSums` / `Scalar.summedSlots`
  (`Core/ScalarSums.lean`) from the op's prog plus a labelling trailer (feature labels, whole-axis selections, each
  input's label per logical axis, checked against its input node) and the declared lookup encodings (`enc` now in
  `node_fields`); `summedSlots_spec`, `decideSums_spec` (structural). `rules.summed_slots` and the sent field deleted; a
  term-less op is `[[]]`. Differential over the grid and defn corpus: 1,250 of 1,253 ops equal; spatial_pool (2) and
  score_bias looser (`?`). Overlap, product and passes answers unchanged by `enc` on all 81 graphs.
- **O36 hypothesis gate, piece 1 (2026-12-17).** Every hypothesis of a claim theorem carries a binder tag (`hp_`
  declared premise, `hd_` definition, `hr_` regularity, `hf_` engine-decided fact) or sits in a shrink-only per-theorem
  ledger (1,481 theorems, 12,595 hypotheses); `check_hypotheses` fails the rest. The dump walker prints binder names,
  ∧-leaf scopes and sides. `equicorrelated_sum` fully tagged. Unread-claim triage: 5 latent, none read (todo O36.4).
- **O36 hypothesis gate, piece 2 (2026-12-17).** `hp_` tags checked per side: a premise must be stated at some read of
  each side of the conjuncts it guards (`side_premises`, `leaf_sides`; one-sided conjuncts wrapped in `Serves.upper` /
  `Serves.lower`). `equicorrelated_sum`'s upper bound is now unconditional (`Kv + K² max c 0`); its lower bound keeps
  `0 ≤ c ≤ v`. Its 73 lower rows state alignment, gradient independence or attainment rather than the premise by name:
  covered in content, checked per read next.
- `first_step` from the adjoint, increment 3 (2026-12-17): `linear_step` reads a product of two constants-times-inputs of
  different inputs whose adjoints are the seed times the other factor; `step_constants.product_rule` is the one forward
  and backward second-moment product (claims MUL_FORWARD / MUL_BACKWARD), constants folded in by `signed`. mul loses its
  override (allowlist 25 -> 24); x*x (refused upstream by the dependence check), a constant on a factor whose gradient flows, a parameter or draw factor and broadcast operands refuse.
  expand/reshape stay: their Move rules need the entry-map reading (todo R10).
  (add, sub, neg, the residual's `x + f b`); `step_constants.combination` is the one forward sum. Uses, kurtosis and
  flags read the summands as independent; the second moments along fixed axes, RMS and cosines (the backward radial
  split) only where every live pair's product is odd under a certified flip (`measurable.uncorrelated_inputs`), else
  they stay not derived, as the old residual had them. One tensor under two inputs is refused. A coefficient's growth is
  a `Mono` (the multiplier's, a Const's stated scale), None where not stated. add and residual lose their overrides
  (allowlist 27 -> 25); lerp keeps its (a trained weight, not a constant). Fixes a `None + Mono` crash of the
  hand rules on a random-gram stream without a derived init scale.
- `first_step` from the adjoint, increment 4 (2026-12-18): `linear_step` reads a registered scalar function (`Co` keyed in
  `ACTIVATIONS`) of one input whose adjoint is the seed times f'(x); `step_constants.pointwise_rule` is act's old rule
  verbatim, now keyed by the term's function (75 real calls and 342 constructed variants identical in every field and
  backward statistic). act loses its override (allowlist 24 -> 23). The rule read its input centred, so an input
  with a derived nonzero mean (an offset, a relu's output) was silently read as N(0, rms^2) (wrong moments, maps and
  output mean); it now refuses.
- `first_step` from the adjoint, increment 5 (2026-12-18): bias and gain. A parameter at a known init value is a
  constant of the term (`linear_step._constant`: zero for a zero-init bias, a gain's `init_value`), a drawn bias is
  `step_constants.combination` with an independent draw summand (`drawn_along`: fixed dims it does not vary along repeat
  its entries), and the parameter's `GradientLaw` is `step_constants.parameter_gradient` from its adjoint (seed times
  the constant 1 or the input, summed over the labels it does not vary along: rows, copies and columns from the
  labels; the `parameter_map` derivative and the stored std read from the op). bias and gain lose their overrides
  (allowlist 23 -> 21). A sliced or nonzero-constant bias and a drawn gain refuse; a gain at
  x.rms 0 is read at its value (the hand rule read 0); a one-summand sum keeps its input's atom (floor scaled, zero
  kept), as the hand bias did.
- `first_step` from the adjoint, increment 6 (2026-12-18): offset and dropout. `linear_step` reads x + c for a scalar c of
  the term's numbers (`step_constants.shift_rule`, the offset's exact E|x + c|, kurtosis and along sums) and x times a
  `mask.Inverted` draw (`mask_rule`: q from the law's second moment, atoms, per-coordinate uses; the identity where
  the law never drops, as in eval). A table (`Buf`, labelled `Const`) refuses, as the hand rule did; a per-example draw
  and a mask on attention probabilities (`ctx.notes`, a fact of the neighbouring op) stay refusals. Zero offset is the
  identity (keeps x's uses and zero atoms). Allowlist 21 -> 19.
- Certificate `odd` from the term in the core (2026-12-17): `GOp.decideOdd` / `Scalar.oddSlots`
  (`Core/ScalarParity.lean`: `Interval.Parity`'s calculus over the prog, `zero` added to it with its proof, functions
  from `parityOps`; `Activation.odd` is now the core's parity of its program); `mem_oddSlots_some` / `_none`,
  `decideOdd_spec` (structural). The sent field is deleted (the core rejects it); a term-less op is `[]`. Differential
  over the grid and defn corpus (1,253 ops): 1,200 equal; tighter where linear (scan prefix sums, interpolate); looser
  on norm's parameter (42: param-less), stream_map post_norm fold (2), pool overlapped `?` (2), delta_rule loops (4).
  Overlap, product and passes answers unchanged on all 81 graphs.
- **Zero-start vectors, piece 2 (2026-12-17).** `trainCheck` takes zero-init width vectors (`Prog.zvecs`). The zero
  mask is a tape argument (`Prog.vecStage`, `tape`, `train`, `denote`): the init semantics reads `p.zeroVec` at the draw,
  the network SGD trains reads `noZero` from `Prog.start`, tied by `Prog.train_start`. `end_to_end` reads the network
  everywhere, clause (1) skips rows identically zero at init (`Expr.zeroAt`), and `gaugeOf` gives a zero-start vector's
  weight scale (its op's factor). `Prog.trainNoKink` and `Prog.train_pivots` hold without `p.zvecs = []`. mlp2_relu SGD
  now stops at `b_out: trained, not a program parameter` (piece 3, readout bias).
- O34 zero-start piece 3, the readout bias: a loss-read zero-law bias of the readout, one per readout coordinate and
  without a factor (`Valued.addsLeaf`), is a program parameter SGD trains (`Prog.rbias`, `Prog.biasAt`,
  `Prog.logitAt`); `CompileSound` states its term is the readout's outputs plus it. mlp2_relu SGD's witness holds in
  full.
- **O36 gate batch 0** (2026-12-17): `core.PROBABILITY` tags its measure `hd_probability_space`; the walker reads
  bundled structure (`bundle@<head>`), instance arguments (`inhabited`) and data types (`Measure`, `MeasurableSpace`)
  as non-hypotheses, and fails the dump when it runs out of fuel; a `Serves` side must be one the claim's credit rows
  cover. Ledger 12,595 → 12,110.
- Certificate `carry`, `blocks` and `regroup` from the term in the core (2026-12-18): `Valued.carries`
  (`Core/SliceParity.lean`: each term node's parity under a sign flip of any set of one label's coordinates of an input
  or the parameter, by `Interval.Parity`'s calculus, with the label an odd node is negated along; rope's half roll keeps
  it under a pair-closed flip (`blocks` 2), a radix reshape carries it to a digit (`regroup`); a node outside
  `TermEval` computing from even operands is even; a parameter that starts at zero is zero under an input's flip, and
  `(k, none)` needs every parameter leaf to hold the label at one axis). Proved against `Core/TermEval`'s step on the
  term's box, any function of the operands at the other nodes (`sliceParity_sound`, `sliceParity_odd`, `mem_found`,
  `mem_carries`). The op line carries the valued term `vt` (overlap lines too; a term with storage labels sends
  `vt=-`, as `NetsorTermCompile` loses it: conservative); the sent fields and `measurable.slice_carries`,
  `slice_blocks`, `slice_regroups`, `carry_slots`, `_pairs`, `Primitive.regroups` and `defn.structure.splits` are
  deleted (the core rejects the fields), with their plants (the core decider's soundness proof replaces them).
  Differential over the grid and defn corpus: 1,251 carries equal, 143 gained (attend and contract along every input's
  own axes, norms, position reduces, scans, unfolds, a zero-query depth_read), one per kind checked against its term;
  47 lost, none proved: folds and loops (stream 17, stream_map 2, depth_stack 2, delta_rule 4), affine moves along the
  label (grouped conv 3), an extent-1 split reusing its input's label (1), and 18 biases with a nonzero init bias
  (not odd). Blocks equal; regroup adds the grouped split's digit. Overlap, product and passes unchanged on all 81
  graphs; strict what-if identical to master (128 of 355).
- **Propagation start checked (2026-12-18).** Where the built shares' run from nothing built is not a plain ascent (a
  step down, a pin, a restart), `_derived_propagation` runs the whole change built too: equal shares are decided
  start-independent (`solve.start_independent`, planted), different ones state `built shares' start` naming both on
  the rules resting on them. Goldens and certificates byte-identical (readout stacks: decided); replicas never pay.
- **Row witness covers (2026-12-18).** A shift maxing a slice's maximum with further operands (sink_softmax's
  max(rowmax, sink)) is a `Cover` in `defn.constants`: the finite shift is one operand, so the slice's exps plus those of
  the other operands minus the shift sum to at least 1. Summed over exactly the slice and completed by the other
  operands' exps, the divisor is positive; sink_softmax's masked entries (fully masked rows too) are exact zeros again.
  Nothing in the corpus can refute a fault there (a finite sink and draws of scale 1 never underflow the divisor):
  `test_divisor_zeros` plants a foreign exp in the divisor.
- **O36 unused declared premises, part 1** (2026-12-18): `newton_schulz_band` no longer rests on a flat spectrum;
  `convex_mean_plus_noise` (spread pooling), `route_normalizer` (eps in the denominator), `select_backward_scatter`
  (repeated selection, r fixed) and `dual_step` (blockwise) now prove the side their reading needs under a tagged
  premise; model-gap dispositions for three premises. Ledger 12,110 → 12,097.
- **Damping in the derivation grid (2026-12-18).** `moe_fixed_top` (`moe_block(fixed_top=True)`): its built shares
  revisit a state under Adam and nGPT and are damped (weight 1/2), the first golden case to reach damping; the start
  check decides it start-independent (`test_propagation` spies the damped step).
- **Unsettled shares say why, not where (2026-12-18).** Built shares that never settle are read at the whole change
  built with "did not settle (they cycle)" or "(within N iterations)" in place of the last iterate, which depends on
  the path; a cycling map without a fixed point is tested. Exact search for such cycles: todo O40.
- **Hooks family K: pairwise reads and hidden entries from the term (2026-12-18).** 34 allowlist entries gone; key
  restrictions, hidden-entry actions, multiplier signs and row emptiness decided in the core (`Core/ScalarKeys`). Fixes:
  a zero table divisor no longer preserves a hidden zero, a nonfinite multiplier no longer keeps masked −∞, sink
  softmax may underflow every ordinary weight, concatenated rows separate key from query joins, a negative-axis
  integer key pick consumes the key axis. Leftovers: todo O13.
- Certificate `joint` from the term in the core (2026-12-18): `Valued.jointAt` asks the slice parity with every op
  input flipped along an output label (`Target.inputs`), two or more inputs each carrying it once; `mem_joint`.
  `measurable.joint_carries` and the `joint=` emission are deleted (the core rejects the field). Differential over the
  grid and defn corpus: 50 equal, 7 gained (broadcast adds, lerps: linear in the joint flip), 6 lost (a three-edge
  `part` concat and depth_push's fold, outside `TermEval`); carries, overlap, product and passes unchanged on all 82
  graphs; strict what-if identical to master (128 of 355). A half roll's even extent is a stated trust (symbolic on
  the wire; `Rope.validate_shape`), and the slice trust lists name a block class a half-roll orbit, a regroup class a
  digit preimage.
- **Hooks family I: initialisation and projection laws from the term (2026-12-18).** 39 allowlist entries gone; a
  parameter's start, law and Gaussian projection read from its leaf (`default_start`, `laws.matrix` over the term).
  Fixes: a [1, −1] scale table now gives NETSOR `Outside` instead of `Combine((1.0,))`; `vector_like` reads the resolved
  parameter law; attainment requires a drawn start. Leftovers: todo O13.
- `first_step` structural over the term (2026-12-19): `linear_step` reads a constant times a sum of linear forms with a
  constant or one drawn parameter, a product of two forms of distinct inputs, a mask draw times a form, or a registered
  function of a form; operands in any order and spelling, adjoints as the seed times a constant times the term's own
  partial (`diff.partial`), inputs by identity, refusals naming the law. `step_constants.scale_rule`;
  `tests/test_first_step_respellings.py` (the one-shape matchers derived 12 of its 44).
- `first_step` through index maps and sums (2026-12-19): `linear_step` reads moves (`Move`) and sums over feature labels
  (`Red`, nested, mean or sum) of a linear form of the input; `defn/entry_map.py` executes the moves on the input's entry
  numbers, so a regroup, selection, copy, permutation and position pick are one table, and `step_transport.py` holds the
  moved hand rules of reshape (profile scatter, position `Uses` restriction) and expand (covariance sum of copies,
  projected radial) over it. reshape and expand lose their overrides, feature_reduce its refusal (allowlist 19 -> 16):
  sums over fixed axes derive (output second moments `A^T S A`, a gradient broadcast along the sum). Derived equal to the
  hand rules on every real call of the mHC, selection and slice cases. A permutation now carries a gradient's profile
  (the hand rule refused); sums over a growing axis still refuse, naming the gradient identical along it.
  Plants (`tests/plants/step_transport.py`) found a port error in the copy rule (the projected gradient read the `Stat` for
  its along), fixed.
- Per-group base values (2026-12-23): `read_optimizer` returns a `Reading` (descriptor, `bases`): each group's lr, eps,
  betas and weight decay per engine name (no decay: None), which `param_groups` / `generate` take as one value or a
  mapping (`sde.base_of`), as `parameterize`'s `run` and `base` do; every check against a base reads the parameter's
  own. AdamW without decay on biases and norms, and coupled L2 on some groups, render; only SGD groups differing in
  momentum stay refused (torch holds no beta2, so the caller's `base_betas` is one).
- Stock torch.optim readings (2026-12-23): `stock_reading.read_optimizer` reads a torch optimizer's groups as a
  composition of existing transforms: SGD (heavy ball; Nesterov via the new `Identity.form`; no momentum: fixed memory),
  Adam and AdamW (L2 coupled unless decoupled), ASGD with `lambd=0`; momentum-free is `Identity(form=None)`, which
  reads no beta; groups reading different descriptors key an `Assignment` by the trace's engine names, and groups with
  different base values or a trained parameter in none are refused. Only heavy ball and no momentum have the SGD closed
  first step. NAdam, RAdam, Adamax, Adagrad, Adadelta, RMSprop, Rprop, SparseAdam, LBFGS, Muon,
  Adafactor, `amsgrad`, `dampening` and `maximize` are refused naming the missing rule. `tests/test_stock_reading.py`.
- Stock readings, round 2 (2026-12-23): `amsgrad` derives as `Elementwise(amsgrad=True)` (Adam's exponents, stated
  `RUN_MAX_SECOND_MOMENT`: the run max tracks V); RMSprop (uncentred, momentum 0) as `PostSecondMoment` over plain SGD
  (alpha fixed; a post-moment over an entrywise inner now normalises vectors too). Adamax, Adagrad, NAdam, RAdam,
  Muon, centred RMSprop and its momentum keep sharper refusals naming the missing claim or rule.
  `tests/test_stock_reading.py`.
- **Fixed-count reads state their terms' moments (2026-12-22).** `claims.core.read_under` dropped every regime of a read
  over a count that does not grow, including its per-term part (`contract_backward_keys` at a fixed sequence: E[(dS b)^2]
  against E[dS^2] E[b^2] with dS built from the keys). `SUM_TERM_MOMENTS` is now stated at every counted read; the counted
  regime still only where the count grows. The step-size decisions (`SGD_PEAK`, `PEAK_STEP_ONSET`, `INIT_SIZED_STEP`)
  do not gate on it (stated on the coefficient), and an init-sized step's under-step gap is reported whatever its premises.
- **The joint moment law in the rule model (2026-12-24).** A product's or sum's joint reading (claims.MONOMIAL_EXPONENT,
  the separated sum) is a rule-language arm, `If(joint_law, joint, declared)`, not a Python-only rule-set swap: Lean's
  `mul` / `add` read it through the `jointLaw` flag (context key `joint_law`, `defn.rules.joint_law` on the call's
  graph), the differential test replays each forward call with its recorded decision. The joint product's soundness
  drops independence: `forward_mul_joint_sound` takes ms(XY) ≤ K ms(X) ms(Y), which `fwdHyp_mulJoint_of_claim` derives
  from claims.MONOMIAL_UPPER at k = (1, 1) for any coupling (K = (H_X H_Y)²); `forward_mul_sound` keeps the declared
  arm's exact identity. `forward_add_sound`, `forward_add_lower` and the `add` / `mul` AbsInt kinds read both arms.
- **Step coefficients certified (2026-12-25).** The certificate states each parameter's gradient, lr, eps and
  weight-decay exponents; the core re-derives them (`Core/StepCoef.lean`: backward rules replayed at `x*` as max-plus rows,
  `MaxPlus.solve_least`; lr / eps / wd off the generated step claims, `Rules/Step.lean`) and reports each certified or
  uncertified with its first rejection. Zoo, Adam, strict, on the prefix-closed verdict: lr 32, wd 32, grad 7, eps 7
  of 177 each (none before); exponents 67 of 355. `weight_decay_equilibrium` rests on decay step stationarity too.
- **AutoP differential defects (2026-12-24).** Per-comparison non-lazy exemption (`solve._build_rows`), no O(1) row on a
  free multiplier's placement-dependent tensors (`Graph.factor_interior`), a routed group's coherent member sum over its
  active members (`grouped.SPARSE_MEMBERS`), a factor a parameter absorbs maximised with its init and no step cap on
  the output between (`Graph.factor_absorbers`), every non-failed desideratum member stated.
- ATen lowering I1 (2026-12-22): a traced call no frontend arm reads is lowered to Core ATen on each build's recorded
  operands (`aten_lowering`) and read as one term: registry activations by their ATen key, `SCALAR` definitions over
  existing leaves (each value/VJP spot-checked), Scalar literals; reductions (`REDUCTIONS`: amin = −amax(−x), var over
  `Red`) are read but refuse in `Graph.define` until it binds `Red`. Newly derived: expm1, sinh, cosh, elu (selu),
  maximum, minimum; clamp / hardtanh read through max/min state their tie gradient (`aten_lowering.TIES`).
  Reciprocal, tan, rsqrt, log, fractional / negative / literal-base powers, amin and var refuse naming the missing law;
  runtime extents, non-finite literals, tensor constants and multi-result calls refuse by name. Deleted the `unsupported op` fallback and the log, rsqrt and power refusal arms
  (each replaced spelling refuses on both paths, with and without the core); what stays is in `todo.md`.
- ATen lowering I1b (2026-12-22): lowered reductions read in `Graph.define`. A sum builder's emitted multiplier is
  stripped when `Fac` times its count correction is 1 or exactly 1 / the executed count (`correspondence._checked_unscaled`:
  sum to mean); a reduced value read back in a pointwise region is broadcast by explicit `Bc`; a square of a graph
  operand binds as the graph product, as the hand arm does. Derive-must-match (with the core; without it both refuse):
  `aten.mean` / `x.mean` / `sum / n`, `torch.var` / mean of squared deviations, centring and variance over two axes.
  Deleted the `reduction` arm's amax branch (its growing-count refusal moved to the lowered reader); what stays is in
  `todo.md`.

- ATen lowering I2 (2026-12-22): step leaves and masks (`docs/research/aten_lowering.md`). Comparisons, sign, heaviside,
  floor/ceil/round/trunc, fmod/remainder, rounding `div`, logical/bitwise algebra on bools, `where` and `any` lower to
  definitions over eight step leaves read by one rule (`defn.rules.step`, primitive `step`). The verified core holds
  each leaf's slope and residual range with soundness proofs for the value and change bounds (`Core/Step.lean`); no
  pull, so a mask's gradient reaches the selected branch only. Without the core a step leaf refuses. Respellings derive
  alike: `x*(x>0)` / `where(x>0,x,0)` / relu, `where(x>0,x,.1x)` / leaky_relu, `x*sign(x)` / abs, `logical_and` / product.
  Finite `masked_fill` / literal `where` fills leave the score-mask arm.
- ATen lowering I1, batch literals (2026-12-22): a scalar argument or position pad read from the batch size refuses
  (`reject_runtime_literal`, `extent_expression`); it was baked in as a Θ(1) constant (`a * a.shape[0]`,
  `F.elu(a, alpha=a.shape[0])`). The fixed-table route stays open (`todo.md`).
- ATen lowering I1, extent certificate (2026-12-22): a lowered call's baked operands and the arithmetic arms' fixed
  tables (`fixed_table_values`) are accepted only if their ancestor computation, replayed on clones, reproduces the
  record and holds its value with the inputs' batch axes grown, then position axes cut (`_Builder.extent_free`); else
  refused naming the extent. Replaces the denylist `reads_extent` and closes `a / a.new_full((), a.shape[0])` and
  `addcmul`'s tables; batch-shaped masks pass.
- ATen lowering I1, certificate fixes (2026-12-22): `extent_free`'s batch step requires equivariance (the replay
  equals the record with rows repeated alike), so batch-index tables (`ones(B).cumsum(0)`) refuse; it refuses a
  value read from a model input's values (`_value_inputs`), runs under `fork_rng`, and certifies every literal
  scalar node (`reject_runtime_literal`; `torch.numel(a)` fills), keeping the denylist only for view sizes.
- ATen lowering I2, review fixes (2026-12-22): a fill of -inf or the dtype's lowest, or one read by a softmax or exp,
  goes to `score_mask` again (`masks_scores`; HF's `finfo.min` causal mask had reached the lowering); comparisons and
  `where` state they are exact on finite reals only, and the safe-log / safe-divide idioms refuse by their leaves'
  domains; `x * (x > 0)` derives as relu with a depth axis too (a unit change term crashed `read_vars`: `sound` lifts
  a constant to its affine form); the scalar kernel contract takes step leaves from `Step.sem`, their ranges proved
  (`step_activation_sound`), not assumed.
- ATen lowering I1, copy sizes certified (2026-12-22): every copy / broadcast (`expand`, `expand_as`, `broadcast_to`,
  `repeat`, `tile`, `repeat_interleave`) has its sizes certified by replay whatever their spelling
  (`_Builder.copy_extents`): each output axis keeps its extent, carries its source's, or follows the batch (n -> 2n + 1)
  or position extents, and the traced value must give it that role (`check_copy_roles`). Replaces the spelling
  parsers `param_copies`, `reject_fixed_count` and the ids size lists; closes counts spelled as `torch.ones(B, W).shape`
  or `torch.full((), B)`. A parameter copied along the batch axis now executes as one copy broadcast (its map baked
  the traced batch); a position table broadcast over the batch traces as the batch axis.
- Extent certificate, second batch point: replays also run at batch n - 1, so a count saturating at the traced batch
  (`min(B, 4)` at B = 4) refuses; `repeat_interleave` of counts alone (length = their sum, uncertified) refuses.
- Routed crossovers (2026-12-22, referee #586): `ROUTED_EFFECTIVE_POSITIONS` states P_eff = 1/E[1/M] (Lean: the binomial
  sum and max(1, P q) <= P_eff <= 1 + n q); each routed sign member records its coherence onset along experts
  (`crossover.composed`, `route.coherence_crossovers`, reported as a band), and the MoE case gates its routed row at the
  sum law's slope (`route.coherence_offset`): the route/experts known miss is retired, no coefficient changed.
- Extent certificate replays only the values it reads (2026-12-23): a tensor read only for its metadata, and a copy's
  source, stand in as their records sized at the step by the extents their traced axes carry (`_Builder.stand_in`;
  replayed where the trace does not give every axis's). Llama's and HDiT's fixed rope / position tables no longer fail
  a replay at extents the model cannot run. A fixed table's copies are certified by its readers (T5's mask).
- Extent stand-in soundness (2026-12-23): `reshape` refuses folding a batch axis or a runtime position axis into
  features (as `flatten` does; a (B, T * F) or (B * w) feature extent read back baked B or T in), `stand_in` replays any
  non-batch/position axis carrying a runtime lineage, and only a fixed table's position copies skip `check_copy_roles`
  (its batch copies are deferred to their uses again; a use that is itself a fixed or gathered table, T5's mask merged
  into its position bias, is certified by its readers).
- **A normalised row read from its value, not its spelling (2026-12-23).** The core's `rowAt` read only `div(e, Σe)`;
  it now reads the weight through a product reader over the kernel laws (`factors`: mul, div, reciprocal, pow by -1,
  exp(a - log d)) and accepts one shifted exponential over the sum, so `e * pow(Σe, -1)`, `reciprocal(Σe) * e` and
  `exp(z - log Σe)` are rows. `RowRun` gained a mul law, reciprocal, pow(-1) and log laws on
  their domain only, and the divisor guard on a row's denominator in any spelling (a masked log elsewhere keeps runs);
  `rowReply_sound` also states the reported parts are the summed exponential row and its sum (plus the sink) and the
  weight their quotient, and `rows.certified` gives every term reading that spelling. keyReply treats a division in
  any spelling as possibly hiding a row (`.unknown`). A respelled softmax primitive derives coefficients and
  premises identical to the canonical one; without the core it refuses as the canonical one.
- **Context axis (2026-12-25).** `context_count`: along a moving context (declared seq, P_eff and use counts, traced
  position extents, key and query counts), a stepped parameter whose cotangent mixes positions on any path (stream
  updates reaching later layers; decided in the verified core, `ContextReads.run_sound`) has its step refused where the
  context grows or shrinks (`Rule.step_limits`, checked by `require_branch`); the others read the declared P_eff (joint
  Gram count stated). Clocks and decay along the context are stated as not derived.
- **Fixed-memory covariance at the dominant moment (T07 rule A).** `prepare` reads Gamma = 2(u - b + s) - v, so the
  mean-dominated rows match on the family: 740 golden refusals become lr = Delta B D^-1 rows (joint where the noise
  response is nonzero, drift-only under `COVARIANCE_BOUND` where it vanishes, diffusion refused there); the readout
  filter's sum is certified at the mean state. Proofs: `Proofs/Core/TimeProgramMean.lean`; claim
  `sde_fixed_integrated_covariance` restated. 3,544 underived rows unchanged (todo O10).
- **Certificate trust boundary (2026-12-25).** The core's verdict is prefix-closed (`verdict_prefix`) over the lex
  order it derives from the op lines (`Cert.objective`; the `order` line is gone, an unjustified pin stays an
  objective), so a certified value is the only lex maximum (`certified_unique`); `var` lines naming no exponent of the
  graph are refused (`Cert.varFault`), unset init coherence is undecided, a given exponent reads `given` and is echoed
  by each step holding it. The `point` line is bound and `check` refuses a value other than the engine's. Strict:
  71 → 67 of 355 (four sat behind an uncertified earlier step). Duplicate `structures` / `activation_alignments`
  entries are refused. A graph exponent with no `var` line is refused (`Cert.unnumbered`, `Divisor.absent`; the op line
  says whether its parameter is trained). The library carries its sources' digest (`core_sources`); `core` loads no
  other and the disk cache keys on it. What an op adds is read from its program (`Core/Sums.lean`), never sent.
  A noise source (the op line's `noise`) is refused, its draw and the trained scales required as variables.
- **Lookup read share decided by the core (2026-12-28).** `Cert.lookupShare` computes a lookup's `read_share` on one
  axis from the op line's bound counts (`lookup_ids`: the computed ids' count, else the table's contracted side;
  `lookup_uses`, batch removed; `positions`) and its encoding's law (generated from `LOOKUP_ENCODINGS`): position ids
  only with no more uses than ids or positions, and `uniform id growth` where shared ids' share falls, then a premise
  of every replay of the op; `readShare_sound` proves it the largest read row's share up to constants, both sides.
  7 step coefficients certified (mlp, lookup_mlp, gpt). Engine finding: `vocabulary.read_share` reads `1 / uses` for
  position ids read by more uses than ids, and counts an input's prefix copies as ids.
- **One pivot object for every Adam family (2026-12-30, R10 limit calculus).** The pivots of any NETSOR⊤+ layout
  under any outer functions are `GenX.ParamControlled.Spec.{pRow,pMom,pInp,piv,mvRow}` (`Resampling/SpecPiv.lean`);
  AdamBatch, NormAdam, `Programs/Adam` and `AdamNet.Net` are `limP … Fs Gs` instances, and their `pTh` / `pPiv` /
  `piv_gram_one` / `piv_row_update_*` copies are deleted (net −75 Lean lines, −16 declarations).
- **Traces from `Surface` (2026-12-31, calculus inventory task 3).** depth_push, depth_stack, depth_read, keymask and
  sink_softmax declare a `Surface`; their hand `trace` / `traced` go (10 of 22 allowlisted overrides). `Surface` gains
  `held` (arguments fixed at their default), `sizes` / `counts` (ints read as dims), `pairs` (keys and queries from a
  pairwise tensor), `trailing` roles, `keeps` (an entrywise op keeps its tensor's traced axes), fresh axes for out
  labels the op creates, and the traced base use count for every parameter use. `objective` is a frontend marker
  beside `multiplier`; `sink_softmax` takes `mask` as `Graph.sink_softmax` does. Left: dropout (library drop-path
  tables), grouped (reused / tied weights, op named by its parameter), mix (broadcast weights), pool (zero-logit
  tables, block position lineage), rope (frequency tables), route (selection-bias buffer, configurations).
- **Core boundary fixes (2026-12-30).** A wrapper's structure descriptor is its inner's only for a positive-scalar
  multiple (`Wrapper.scalar_multiple`); `PostSecondMoment` per entry sends `entrywise <inner>`, which the core decides
  sign for a plain gradient sum (RMSprop: Adam's lr, measured first step sign(G) / sqrt(1 - alpha)) and the inner's
  structure otherwise (`Spec.entrywise*`; a flat one reads no cap, `RankSpec.entrywise`), stating Adam's coherence
  premise where sign-like. Step leaves raise their flats and kinks as hazards
  (h 1[h > 0] states relu's premises). Without the core `Balanced` claims no sign outer product. The unused
  `core.scale_max` / `scale_add` and the core's `max` op are gone.
- **Bounds items (2026-12-30).** `bounds.scaled` answers None, not an empty truthy `Scaled()`, where its table has no
  statistics. `positive_floor`'s "always" says it holds in every executed dtype.
- **Duration conformance (2026-12-31).** `training_conformance` (was `batch_conformance`) runs along tokens at a fixed
  batch as well as along batch over fixed data: each parameter's displacement orthogonal to its init against Delta, and
  each decayed init's lost share against ISO_HORIZON's fixed decay horizon, neither read from the schedule under
  test. Targets are the init softmax plus a Gaussian of the label's covariance (zero mean gradient, Gaussian
  innovations); a mean-dominated scale is refused. Planted +-1/2 on lr, heavy ball's beta1 and weight decay fire on each axis; null calibrated on held-out
  seeds (|bias| <= 0.06 at 0.15). The run derives each step's loss seed once: 2.5x faster.
