# Todo

Open work only, prioritised; one line of "why" per item, detail where the arrow points (done work: `docs/done.md`;
beliefs: `docs/findings.md`). The generality rule is CLAUDE.md "Design principles": items replace special cases,
never add them. Item numbers are stable because code and docs cite them: cite as P0.7, P1.7, P2.12, "todo 27"
(numbers 7 and 8 occur in P0 and P1). An item that changes predictions lands with tests and a findings entry.

## Focus: the open-source release (owner, 2026-11-12)

The goal is a few paths fully working, not breadth. Everything below this section waits unless it blocks an item here.
- **R1 Width-transfer demos (tasks 131–133; owner, 2026-11-27 / 12-01).** Per architecture, on its own engine rules:
  the Engine's base lr tuned at its d256 proxy stays the optimum zero-shot 256 → 2048, against SP and μP tuned per
  condition; predictions frozen, gate 2.1's seeds in group-sequential looks; no base constant crosses architectures.
  Each runs past its readiness gate: release-tier width conformance with no unlisted misses, width targets not refused.
  GPU runs on the owner's vast.ai credit. → `experiments/demos/PROTOCOL.md`, `cloud_leads/131.md`
  - Dense Llama: ready; runs first.
  - DeepSeek-V4.1-Flash, reduced: not ready. Its width targets apply given their premises (O26a done); the replica
    gate (`tests/test_conformance_coverage_replica.py`) fails on listed width misses and lost coverage (counts and
    sources: PROTOCOL "Architectures and readiness"). Blocked by R9 and O21. Then its demos config, predictions and a
    dated PROTOCOL entry.
  - Kimi K3, reduced: not ready. Its gate is the same test (8 seeds): no listed miss, width targets apply, but most
    parameter tests lose coverage (O21, O31; count and source in the same PROTOCOL table). Blocked by R9. Then its
    runner config, micro-batch and FLOP model.
  Task 133 opens:
  - A weight reading a feature concat whose parts' scales differ states `eps-damped onset`: read its column blocks'
    gradients instead (derive, don't state).
  - Unstated direction effect of ε: a normalized sphere step has gradient degree 0, so ε shrinks only its direction;
    in the ε-dominated regime the step ∝ G is neither orthogonalised nor sign-like.
  - `DeltaRule.predict` derives a gate's channel law along Gaussian maps and norms from a dense input (`channel_law`);
    the traced LMs stay pooled (`pooled gate energy`): a one-hot embedding, a constant (-4) bias table and a traced
    norm's constant gain sit on their gates' chains (a zero-init bias passes).
  - Fixed-rank keys' erasure horizon is r/h, not dk/h (measured), but it explains neither shortfall
    ([log](findings_log.md#2026-11-15--fixed-rank-keys-erasure-horizon-is-rh-it-explains-neither-delta-rule-shortfall)).
    Deriving the key's rank (a span-preserving chain from a fixed-size input) would only lift refusals: low priority.
  - Coord along width on one block gates only the logits; the mixer streams need a depth axis (task 131's skeleton).
- **R10 Calculus engine (owner, 2026-12-11).** Move per-case code and proofs into calculi proved once (CLAUDE.md
  "Calculus first"); each stage deletes what it replaces, tests included. Research: `origin/pro-answers:results/research/`.
  - Propagation-share determinacy (findings_log 2026-12-17): a non-plain run from nothing built is now checked
    against the whole change built (`solve.start_independent`, stated where they differ). Open: a plain `final` ascent
    from the cheaper step's fixed point is least only above it. Reach (findings_log 2026-12-18): a small graph for
    extrapolation's success path, `bounded` at the iteration limit, restart and `under_read` pins, or a proof none
    exists.
  - Derived `constants` (`defn/constants.py`) is a soundness-critical decision procedure in Python: port it to the
    verified core; IEEE overflow (exp, 3+-factor products) is outside its claim, underflow is not (POSITIVE is
    robust, exp is nonnegative); a varying output's kind travels to the next op through `Known.kind`.
    Port plan (after `first_step`): an abstract instance of `TermEval.Num` with per-op abstraction lemmas; the
    blocker is `decLt`, on which `where`/`sel`/comparisons branch (needs an abstract three-valued `<`).
    Cover witness (re-review): with two or more extra max operands the bare `Cover.mask` takes the intermediate add's
    axes in the `Red` output's order (harmless: the operands' `fin` flags already exclude the entries; keep axes on
    the mask or drop it); a plant that max(-inf, -inf) is not certified finite.
    Open (re-review): a 2-term exact zero of products in an Ein relies on the abstract einsum rounding like the kernel
    (gemm/FMA can leave ~1e-18: `a@b` vs `einsum`); Sel and `winner` near-ties likewise. `soundness.Site.ctx` casts
    integer fixed buffers to the dtype too; `check_constants`' FLOOR-relative tolerance cannot see a tiny nonzero
    where an exact zero is certified. float32 recurrences overflowing at draw scale 1e3 (delta_rule) are outside the
    real-arithmetic claim.
  - Row witness gap: sink_softmax's shift maxes the row with a sink (max(rowmax, sink)), so its masked-entry zeros
    are no longer certified; a witness for a max with an extra operand would restore them.
  - Bias/gain first step, restore: a sliced zero-init bias (`param_slice`) now refuses; a bias or gain under a
    positioned lead axis (a layout's extra leading dim) refuses, where the hand gain read 0.77 against a measured 2.10
    (30 seeds): count the lead copies in `sc.uses` / `constant_uses` and `parameter_gradient`'s K together, then lift
    the refusal. Tests to add: a tied bias read in parallel branches merged by an op that does not refuse correlated
    operands; a graph-level sequential tied bias (`param_name=`) for the reread plant, which only edits `facts.atoms`.
  - Offset first step of a fixed table (`Buf`, labelled `Const`) refuses: read its mean, mean square and profile along
    positions from the leaf (the zero-or-constant bias is the scalar case).
  - `first_step` from the adjoint (`defn/linear_step.py`, structural over the term; `parameter_gradient` still reads
    `op.attrs["parameter_map"]`: carry its derivative as `Param.differential` from the builders, and let `reads`, `laws`,
    `constants`, `program` and `_constant` accept it): stream, stream_map, stop_gradient, zero,
    scale, add, residual, mul, act, bias, gain, offset, dropout). Not derived yet: `x + x`, `Stop(f) y + x`, a known-init
    `x + 2w`, `Fold` outside `_combination`, `2x + 2w`, `x + 2w`, `x - w` (a scaled or negated drawn bias: refused as a "gain", derivable with std |c| sigma), `scale_rule` / `_through` populations; plant `_scaled_parameter` accepts the superclass `FirstStepRefused`. Next: lerp (its weight is a trained parameter, not a constant:
    `step_constants.combination` needs a weighted-sum law over the parameter's init draw), linear/norm (Param adjoints: `GradientLaw`, `parameter_gradient` for the vector parameters).
    `step_constants.pointwise_rule` reads its input centred and refuses a derived nonzero mean; the means-aware
    series (refereed P491: coefficients of f(mu + sigma z) per Hermite degree, a certified tail) would change
    `act_rms/abs/kurtosis`, the derivative's three, both correlation maps, the output mean (nonzero for an odd f),
    the zero pieces' mass and the input-correlation conversion from the raw correlation to the fluctuations'. A mean
    not derived (`Along().mean` None, `along` None) is still read zero, with no `Stated`: state it or derive it (a
    relu output's abs/rms shows its mean). reshape, expand and feature_reduce over fixed axes derive (`defn/entry_map`
    reads the term's index map by executing it on entry numbers; `step_transport`). Open: a `Move` below a sum or around
    several operands (concat's `Cat`, pool's softmax-weighted blocks), a sum over a growing axis (its gradient is identical
    along it: no `Stat` field), `first_step_profile` MAPS for reshape/concat (a `Move` could declare it), padding windows
    (`Aff` fill). mul with a broadcast operand (a singleton batch/position axis `pointwise.inputs` wraps in a `Move`)
    refuses: it needs a `Move` of one operand read inside a product; the hand rule read the broadcast factor's uses as
    if unrepeated.
  - norm's `Along(0.0)` for LayerNorm ignores centring's -1/(N-1) correlation, which a sum over the normalised axis
    now consumes (about 2.4% at base): fix in norm.
  - A softmax respelled in `Graph.define` (`e * pow(sum e, -1)`, `reciprocal(sum e) * e`, `exp(z - log sum e)`) still
    refuses: correspondence accepts an exact match or `Core/Canonical`'s equivalence, which has no reciprocal, pow, log
    or `Stop`. A primitive's respelled term derives (`rows.certified`, core `rowAt`).
  - `step_transport._gated` reads the op's shipped term (`copy.broadcasts`), not the term read: a respelled copy gets
    `gated=None`; derive it from the entry map (an input entry read more than once into a growing axis).
  - The sum's Gaussian gate (`step_transport.summed_rule`) checks field spelling, so linear -> expand -> feature_reduce
    refuses although the law is Gaussian: derive the law from the entries' provenance. Correlated entries (`Along.cov`)
    and a nonzero mean refuse until their joint law is derived.
  - `concat` (two unplaced position labels) and `linear` (grouped conv) keep their hand `constants`: their terms are
    refused.
  - **Term value semantics (lead sms0kc; groups 1-2 landed, build against this).** `Core/TermEval.lean`: `Valued` = `Term` + per-node `Val` (leaf source
    `param`/`factor`/`buffer`/`lit q`, reduction `how`); `Env α` (label extents, inputs, supplied leaves, draws);
    `Valued.eval env : Tensor α` (`Tensor α := Coord → α`, a node reads only its labels), `cotangents env dy`,
    `vjpInput env dy i`, `vjpLeaf env dy n`; `evaluable` decides coverage. Generic over `Num α`: Float
    (`primcheck_term`, differential against `defn/run.py`) and ℝ (`Proofs/Core/TermEval.lean`: `vjp` is the derivative
    at every live node's differentiable point). Landed: input, leaf, draw, stop, ein, co, red sum/mean/max, move
    (copy, pick, slice, gather, roll, zero-padded affine, radix), pred, 1-axis tables (872 of 1,060 corpus ops checked).
    `compile` (`Core/NetsorTermCompile`) is the one Tensor Programs compiler. Out (TermEval header): sel, fold/rec along a
    growing axis, opaque, masked (−∞ is not a real), cat, multi-axis tables, red prod, fns without a scalar.
    - `Smooth` is stronger than needed: a max over a broadcast label, or relu/abs/max at a `fixed` kink, ties everywhere.
    - `where` sends a NaN condition to its else branch (torch: then); a 1-axis table read out of range is 0 (torch
      raises); the `_tied` hand case does not pin zeros on the `abs` branch.
    - `primcheck_term`'s `valuesWith` tabulation equals the proved identity instance by a prose argument (`nodeOk`
      reads); `_corpus_ops` checks each case/op at its first run only; the exe re-tabulates each node on output.
  - Primitive (`primitive_calculus/`): stage 1 (Defn IR, six kinds) landed (#753); the remaining kinds land in groups;
    stage 2 (certified moments) running. Shipped bugs in hand-written rules are fixed by the ported kind, not patched.
    - Sinkhorn's later sums y / (sum y + eps) are `bounded=False` (shipped: True): the core's `reads.norms` must see a
      positive normalisation. Until then a Sinkhorn with n ∝ width is undetermined (shipped: derived).
    - The divisor guard proves a softmax row positive only as the whole program, and an execution-set eps (a callable
      `Const`) reaches the core with unknown sign: Sinkhorn's `divisor_nonzero` is False.
    - `defn.diff._unit` sees only fixed extents: a growing dim of base size 1 gets gradient order 1, false at its base.
    - `Steady` (`Core/ScalarJet.lean`) overlaps the fully specified `Equation` arms: narrow it to the partial ones.
    - `defn.lipschitz` bounds no sum and no divisor without a fixed floor: Sinkhorn's Lipschitz stays hand-written.
    - `test_precision_accumulation`'s kind sets are stale (`termed - declaring == {"act"}`; sinkhorn listed overriding).
    - `combine` keeps a floor through `add`/`cat` when one operand is raw: keep it only when the other is fixed.
      The `signals_sound` floor statement is provenance only; the drop rule is guarded by a test alone.
    - Without the core, contract's key view refuses every attention model (naming the core): narrow it to plain rows.
    - `constants` (41 kinds): claimed by H3 (2026-12-16; the plan gave it to H1), constant propagation through the
      term after `predict`.
    - score_bias keeps hand `predict`/`sum_rule` (a read through its Pred table); grouped keeps `sum_rule`.
    - `predict` left (19). Notes the evaluator does not propagate: concat, depth_push/read/stack, keymask,
      softmax, sink_softmax. A zero-filled `Aff` window read in full: shortconv, unfold. Derived refuses but
      `required_rules` wants a value: position_reduce, scan, spatial_pool, spatial_transform. No law: norm's
      non-feature statistics (derived raises ValueError), rope (shared leaves), score_bias (Pred), pool and
      feature_softmax, sinkhorn (no term).
    - keymask's one-key window cap and sink_softmax's causal mask are not exercised by the term corpus.
    - `mul.index_map`'s zero-gate (a product gated by a structurally zero part certifies no read) belongs in `defn/reads`
      or the core, not in a wrapper override.
    - Offset/scale recorded tables of lower rank fall to the "buffer" encoding: confirm its precision or fix it.
    - Prove producer axis transport from executed index maps before using certified norm rays on inferred layouts.
    - `fold._stated` and `normalise._stated` key on attr names, not on term structure.
    - `laws.Projection.apply` reads a pretrained weight at fresh-init std (`defn/laws.py`) while `laws._entry` refuses
      a pretrained bias: a pretrained matrix needs the same refusal.
    - `laws._polynomial` reads two inputs that are one graph tensor (`mul(x, x)`) as independent: RMS 1, not
      sqrt(3) for a Gaussian x (as the deleted `Mul.predict` did). Graph-level dependence needs a refusal or a law.
    - `laws._polynomial` tests a unit coefficient as `Fraction(c) == 1` only to pass code_check's float-equality rule:
      let the rule accept an exact guard, or decide the identity structurally (a draw whose eval law is constant one).
    - `solve.eps_sized_for` shares `crossovers` with its input, so `size_eps` writes another optimizer's crossovers into
      the caller's derivation: copy it, and have `export_rules` read every field (factors, scales too) from the copy.
    - `defn/scalar._dtype` raises a bare StopIteration on an unknown precision: refuse it where precision enters.
    - Port `residual` and `stream_map` onto the Fold term (their rules derived from it, replacing their hand-written
      RuleSets) in the group that ports them.
    - Cases the derivation must get right (input; shipped; correct):
      - `Graph(seq=s, positions=s, uses=s)`, `h = W_in x`, `z = h + slice(h, position_index=(1, slice(0, 1)))`,
        `W_out z`, MSE: the token gradient is a sum of `seq` terms at one position. Excluding position copies (shipped) gives
        it `n^-1`, correct `seq n^-1`; counting them gives `W_in` SGD lr `seq^-1 n` and Adam eps `seq^(1/2) n^-1`, correct
        `n` and `n^-1` (needs a position-share / support calculus).
      - Sliced weight, fan-in 16, the contraction sums 8 of its rows; the unit-scaling constant reads fan-in 16
        (1/√16); the sum's 8 terms (1/√8, √2 larger), unless the derivation shows the other 8 enter. A count:
        the linear port's projection law reads the summed labels' extent in the term, not the parameter's slots.
      - Mamba-2 (blind case g-mamba, Adam): `in_bc.weight`, `conv_bc.bias` ε ship L^-1, correct L^-1 n^-1/2;
        `conv_bc.weight` ships L^-1, correct L^-1 n^-1 (blind referees; the copy sum is decided CLT at init,
        6f4ec5b8d). The causal conv's `[..., :T]` crop must be derived to pass a gradient at every length.
      - A norm after one metadata-only `unsqueeze`: the frontend leaves the tensor's physical layout stale (rank 3 on a
        rank-4 tensor) and norm labelling reads the extra axis as part of the one position run; recording it needs a
        layout on the unsqueezed value without a graph op (`Reduction.rank` is the recorded rank).
      - Sinkhorn (no term yet): `eps_moment` claims no fixed epsilon; `soundness.check_eps_moment` refutes it
        (findings).
      - Normalised residual, depth_read (no term yet): `floored` claims no norm, so `roles` reads them as "not a
        normaliser" (findings 2026-11-26).
      - A kind with no term claims `pair_restriction` None (restricts no (query, key) pair): true where relied on
        (keymask overrides), unprobed.
      - Norm / linear `local_along` went False -> None (a batch statistic, a traced conv): a route that needs a
        proven False can now refuse.
      - `group_norm`'s index_map `unsure` went False -> True: the term's read is not yet as sharp as the hand map.
      - A 2-D traced conv's positions read window -> top: needs a radix case in `Core/Term.lean` `transfer` and a
        reproof of `transfer_up`.
      - Reference Mamba-2: one projection split into blocks of different growth (per-slice init, storage, optimizer
        rules); `masked_fill(mask, -inf).exp()` (fixed support through forward, change and backward); exp of a causal
        prefix-sum difference (for x_i <= 0, S_t = sum_{i<=t} x_i, M_ts >= 0 zero for s > t: M_ts (S_t - S_s) <= 0).
      - Tied A·(B·Bᵀ)·Aᵀ with a +1 offset (`tests/test_tp_transpose_reuse.py`, red since c7b12f13): A ships init
        n^-1, correct n^-1/2 (width-flat Monte Carlo). `linear` has no `own_gains`, so A's own row through Bt
        falls back to the coherent upper bound n·σ; its true size is n·σ² (c7b12f13's Z-dot mean f·s²·h).
        Without the offset, B ships n^-3/4 (correct n^-1/2, unconfirmed).
      - sigmoid / silu / tanh kernel at input RMS 1e-4, and sigmoid at RMS 0.51, rho 0.9996 (`tests/test_min_width.py`,
        red since 4e402363): the core quad's enclosure is wider than `MOMENT_TOLERANCE` times min(|h|, |1 - h|), so
        `correlation_midpoint` is Undetermined (tanh: 1.3e-6 off, the test claims 1e-14). Both are bounded Θ(1)
        constants; the certified moment must resolve them, or the test restates its accuracy claim.
      - Attention with a learned sink logit, head width 16, Adam, 3 seeds (predicted / measured): sink 1.36, W_k
        1.44, W_q 1.40 (± 0.2) while W_out, W_v, W_in agree; with a key bias shared by every key, W_k 2.06 ± 0.01,
        b_k 1.68 ± 0.05 and W_out, W_v, W_in ~1.37. The row law matches execution (5-7% on E Σp²) and the same
        shared bias beside a zero key matches (W_out 1.02 ± 0.02), so the miss sits in the sink's hand-written
        gradient or cross-row rules; a sink beside a shared part stays refused until it is found.
      - Attention key side, head 16, Adam, batch 3, seq 3, 400 hashed seeds (predicted / measured ± SE): plain unmasked
        softmax W_k 1.23 ± 0.04, W_q 1.23 ± 0.04 (head 8: 1.19, 1.15; head 32: 1.30, 1.30; W_out 0.91-0.98, W_v 0.95-1.03);
        a zero slot adds nothing (W_k 1.19), a shared key bias beside it gives W_k 1.22, W_q 1.20, b_k 1.21 (± 0.04), so
        the shared-part rule is not its cause: the over-prediction is in the plain path and grows with the head width.
  - Assumption (`assumption_calculus/`): stage 0 premise fixes E1-E10 done; then stage 1 (`Claim.rests`, premise lint).
    Open from stage 0: `decided` premises are matched across ops (not scoped like `stated`); the core's `rests`
    charges `random forward independence` on every `linear_init_forward` read, lookups of a graph input included,
    where it holds by construction (Python states none): needs a core checker (graph input, drawn weight) and scoped
    `decided` lines; blocks mlp's `sigma[W_in]`; linear's `FORWARD` `Flag("selects")` coherent disjunct is unreachable
    since cd51f3c (a lookup takes no `init_coherent`): delete it with its `Rules/Gen.lean` counterpart;
    hyper_residual's rule drops `FIXED_MIXING` when depth-tied while its hook keeps it (review: still needed).
    A premise in `d.stated` that some op's own hooks also state is emitted for those ops only, even when it came
    from a graph-wide source (conservative: other ops' rows refused).
    A growing head_dim with free score scale certifies (`changeWitness`); with a fixed score scale (1 or width^-1/2) the
    W_q/W_k exchange midpoint is uncertified (`Derivation.uncertified_exchanges`: its scales do not move as one
    rescaling), so its two rows have no emitting rule (45/55 strict, Adam, width): a gauge proof or a rule for it.
    Cancellation beside a third operand, add(add(h, x), scale(h, -1)), is still read under "correlated operands do
    not cancel" though `affine_lineage.terms` shows only x survives: compare the surviving terms' bound with the read
    scale (`identically_zero` is the case none survive); tied-weight copies W a - W' a are undetected.
    The scalar-map premise's gate (`provenance._correlated_operands`, `GAUSSIAN_SOURCE`) now skips cancelled records
    (`Correlated.premised`): untested.
  - Axis (`axis_calculus/`): stage 0 frontend fixes A1-A10 running; prototypes `Ext.lean`, `Axes.lean`, shadow gate
    (< 5% unproved traced extents) before stages 2-4; stage 2's core-less refusals need an owner decision.
  - Limit (`limit_calculus/`): the Master Theorem is one theorem, parametric in kernel class, rank, rate ideal and syntax
    (`Programs/Resampling/Master.lean`, done.md); every new architecture or optimizer limit is a `Net` instance. Done: B1,
    G3 (Transformer), the Transformer on the generated net, X1 (limit theorems under `RegPW` + `NoAtom`). Open: G1
    (transport, on `cl-lc-g1`, held until a caller), G2, the Adam copies through AdamNet (stage B, with the
    relu' `NoAtom` witnesses; AdamBatch, AttentionAdam, NormAdam and `Programs/Adam` limits routed: the Adam MLP is
    the batch net at B = d = 1 read on K T coordinates, `AdamNet/Horizon.lean`; residual `Programs/Adam` chain,
    each piece read by a claim outside the limits: `Exist` / `Consistent` (`adam_outer_consistent`, OuterPL over
    all t, past the horizon), `Pivots` (`adam_transposed_pivots`, `adam_mlp_tanh_logistic`), `Exec` / `Close*` /
    `IdealPW` / `RowPW` (StableDegree, Eps0), `Eps0*`). One rate
    calculus (`Rate.RateClosed`, `CvI.of_approx`, `lln_envelope`), one frozen prefix driver (`Rate.frozen_feedback_prefix`) and one Borel induction (`FamilyInvariant`) remain. Families kept apart:
    - Borel kernels (`BorelFeedback/VarDim`, Theorems A, B): necessary; tests may be discontinuous on limit-null sets,
      and Theorem B's growth is not polynomial.
    - Non-Gaussian entries (`Univ`): necessary; a law comparison (Lindeberg, Haar) on top of the Gaussian theorem.
    - Outer products (`Outer*`): necessary; inputs read row averages (1/n) Σ_j Q(R_i, R_j), outside the program class.
    - Explicit constants (`RatesGeneral/ParamMain.thetaHat_cvr`): not necessary, not done; at a last-use zero pivot
      `rDiag` bounds the row residual, not the root of a Gram estimate, so the shared recursion does not yield `rPar`.
    - Rectangular forward programs (`VardimRate/Forward.sampleFactor_tendsto_of`): not necessary, not done; needs the
      master theorem on rectangular designs.
    - `NoRank.close_of_momBdd` stays on `frozen_close_upto`: the `RankFree.transfer_prefix` route adds lines.
  - Adam pivots: the stage / slope / row-update lemmas are shared (`GenX/PivotRow.lean`). Open: the family `pTh` /
    `pPiv` onto `AdamNet/Piv.lean`, which needs the pivot objects generalised over outer functions (Fs Gs), not just
    `Ostar`.
  - Moment (`moment_calculus/`): Gram library and half-line decider landed (done.md). Open: the normal-form copies in
    `Common` (`second_moment_weighted`, `mean_plus_noise_weighted`), `Composition/Lemmas` (`integral_sum_mul_sum`,
    `second_moment_of_cross`) and `Compression` (`sum_sq_integral`); three `uncorrelated_of_iIndepFun` copies; E z^2 in
    `UniformInTime`, `AttnBall/Query/Assembly`, `Soundness/Blocks`; `Moment.run` (the parser) has only differential
    tests, no `run_agrees`.
  - Moment evaluator (stage 2): activation moments, |act|, fn' moments and kurtoses come from `Core/Gauss`
    enclosures (`abs` / `sign`, growth bounds for exp(-u^2) and 1/sqrt(softplus)). Uncertified reads left: scalar
    maps (`scalar_moments`: float quadrature, after wave1 compiled from Defn `Co` trees), softmax rows (scipy / libm
    premise; an iterated-integral core op), `step_constants.chi2_mean` and `gamma_root`, `channel_law.sphere_moment`,
    `softmax_moments.MehlerSeries`, feature_softmax `_root`; act_lower's brackets duplicate `quad` (a `denote program = Ops` lemma);
    the Mehler tail bound is a certified core op (`Mehler.sound`); the Mehler status is in (h) below.
  - Time (`time_calculus/`): exposure, filter orders and the schedule program are in the core (done.md). Open: a graft
    whose direction damps its own first moment refuses eps (per-site filters through the codec); clocks whose order
    crosses 1/K have no uniform exponent (refused with the witness batch); the onset's tier-3 readings (stage 1b).
- **R0 Certified derivations (owner, 2026-12-09).** Strict: 15 of 355 (`tools/cert_whatif.py --strict`), each
  claim a certified row reads Lean-credited (O33).
  Structure fields (`research/defn_groups.md` step 6): each is a decider on `GOp` (`Core/CertData.lean`) from the op
  line's term scalar program (`prog`, `ScalarApi.guarded`) and the graph's declared init (`law`, `mapped`), returning
  the field's old type with a `*_spec` lemma; consumers read `g.field`. Done: `zero` (`GOp.decideZero`, the jet swept
  over the ops), `passes` (`Scalar.atInit`'s copy pass; without a term, the `Gen.forwardRules` pass, trusted on the
  emitted `kind`) and `sends` / `live` (`decideLives`: the jet's tangent slots, `Scalar.liveSlots`, reached from the
  loss), `sums` (`Scalar.summedSlots` over the prog's labelling trailer; a term-less op is `[[]]`) and `odd`
  (`Scalar.oddSlots`, a parity table over the prog; a term-less op is `[]`), and `carry` / `joint`
  (`Valued.carries`, from the valued term `vt`: slice parities proved against `Core/TermEval`; a term-less op is
  `[]`). For `zero`, `passes`, `sends` and `live`, an op without a term keeps the sent field. Each decided field's
  Python decider and emitted field go in the same change. Next on the same wire: `addends` (still reads `adds_param`,
  which keeps bias and score_bias on the hook allowlist).
  Open on `carry`: unknown on folds and loops (stream, stream_map, depth_stack, delta_rule), affine moves along the
  label (grouped conv) and a split reusing its input's label. Trust: `TermEval`'s step is the op's at `nodeOk` nodes,
  but the torch differential (`tests/test_lean_differential_term.py`) covers whole `evaluable` terms only; extend it
  to the `nodeOk` nodes of the terms `carries` reads (rope's `pow` frequencies are outside it). A half roll's extent
  is trusted even (symbolic on the wire; `Rope.validate_shape` refuses odd sizes): put the size on the wire to check
  it. `Facts.sliced`/`uncorrelated` still decide carriage in Python (`_carries`/`_sliced`: local_along,
  sign_equivariant, odd_slots, flip_sum); retire after a core decision of the alike level (IID/EXCHANGEABLE).
  `odd` is the whole-slot case of the slice parity (flip every coordinate); fold `Scalar.oddSlots` into it.
  Open on `odd`: unknown on a fold whose step and stream parities differ (needs count >= 1 on the wire: stream_map
  post_norm), on loops (delta_rule), aliases and the `?` node (pool overlapped). A semantic lemma needs a denotation of
  `Scalar.Program` over ℝ to instance `Interval.parity_sound`'s `Ops.Sound` argument on (none exists; `Core/TermEval`
  is over `Term`). `Primitive.odd_slots` is a Python twin still feeding `measurable._sliced` and
  `effective_positions`. `defn/scalar.py` sends a parameter with a `parameter_map` as a leaf where the program reads
  signs, so that slot is never odd (conservative). `cos` has no `parityOps` entry (unknown on an odd operand).
  Open on `sums`: `summedSlots_spec` omits the whole-axis conjunct (a whole-axis selected coordinate forces `[[]]`);
  cheap cross-check: a `local=1` red's labels must be in `features`. `summedSlots_spec` is structural (the
  classification code); add a semantic lemma against the term
  evaluator (`Core/TermEval`: the labels the value sums, each coordinate's slots). Trusted: label sorts, their
  placement on input axes (checked only as a permutation of the input node's feature labels), whole-axis selections,
  lookup encodings. `defn/counts.py`'s `inventory` is a Python twin to retire; it is tighter on fixed window taps
  (spatial_pool: core `?` for none) and a pick against a two-label table predicate (score_bias: `rel` carries one
  label per side). `single` reads a lookup input only as a direct product operand (a masked or scaled one-hot reads as
  a coordinate, conservative).
  Open on `sends`/`live`: every consumer reads `true`, which is a may-reach trusted as reach (the jet proves only dead
  slots): it rests on a complete `ign` / `cut` (the loss's invariances, `onset.loss_ignored`, `Invariances.null_uses`:
  gpt's key biases; `flat_at`: pool, depth_read; a detached use, not in the term). A cancellation neither sees (a
  one-slot softmax or `x - copy(x)` without a `flat_at`) gives `true` on a zero gradient. Also: a lemma tying `parse`
  to `decideLives (decideZeros ..)`; `bound_types` and `solve`'s attainment (`backward_cuts(op)[0]`) ignore input
  flats; retire `gradient_reach` for term ops or keep a boundary check against the core; `CertData` field comments
  for `sends`/`live` still read as proved reach; `reached` ignores ops fed only through `reads`; must-reach from the
  term: P493 (refereed) certifies one Jacobian entry per op a.s. under a joint density of the op's distinct inputs;
  needed before it can feed `live`: three verdicts (dead / must / unknown, positive-probability apart; ReLU reach is
  1/2, never must), an input-law premise per op (refused past relu atoms, softmax, zero init, gathers, masks), all
  uses and the batch sum of a parameter, upstream non-annihilation, and for EndToEnd a width -> infinity verdict
  (fails for a ReLU on a fixed-size tensor); class A should take eps inside rsqrt. Candidate failing test:
  `onset._live_gradients` moves the parameters upstream of relu(-exp h) at step 1 (`flat_at` reads no sign ceiling).
  Open on `zero`/`passes`: `zeroFallback` should sweep once with no stream held, not set every term's zero false;
  `affine_lineage` and `_passes_at_init` still read `adds_param`, not the core's pass; two
  "parameter zero at init" readings (`provenance.zero_at_init`, the cert's `law`) can disagree;
  `onset.zero_at_init` is a Python twin of `decideZero`; tie `prog` to `Core/Term`.
  Remaining gaps in the recipe rebuild: deep_transformer's shared
  delta call reading a parameter `mu` other than its variable; checking `reads` against the rule set's ranking and
  logits reads; split forward reads, `T` variables, unit tensors, copy deviations, inherited-only and carried
  desideratum terms, and partial inputs' attained changes (`mul`'s `Ashared`). A member premise is stated, not derived.
  Remaining decisions: exact scales past attention (every zoo transformer's next norm reads the attention residual:
  attend's exact scale), a bias's (its trained part's forward term is unattained; its input needs a joint flip of
  several draws, the norm of an add), a contraction's share in an
  upper-bound row, update attainment's witnesses (`bound_types.typed_run`) and per-input claim reading. A flat row
  reading the core's rank cap requires no rank premise in `Rests`, polar Muon states none and a declared cap states no
  `CAPPED_RANK_GRADIENT`: state and require them before such rows count as certified. Union pieces; the replay lemma
  beyond `Expr.substFrag`; then DeepSeek-V4.1 and K3 on the same emitter.
  A lower change replay keeps its attained roles only (`Cert.lowerReplay`) on `change terms not anticorrelated`, where
  the kept terms carry each channel's scale at x* (`carries`); a replay left with no terms bounds nothing. Attend's
  lowered replay keeps `dx0·dx1`, credited by `mul_delta`'s lower credit on noncancellation and product change
  moments. Open: `Credit.rowOps` drops a call with no op (refuse it, or prove `checkRow` does) and its nonemptiness for a
  row reading a conditional claim rests on `checkRow`, not a lemma; no test of a lower replay missing a condition.
  The overlap decision's P36 shape check (`Core/Overlap.lean`'s `shared`) is one bespoke pattern: migrate it into a calculus.
  Likewise a norm's attained change through its gain's own change (`norm` delta passthrough `mu`,
  unattained in its table): attention's frozen ln_f rows are refused.
  Decided divisors (`Divisor.exactScale`): attainment rests on `exactOf`'s trust, so prove `exacts` attained or list
  that trust; compute `exacts` / `scales` once per solve (twice today) and reuse the decided `termsValue`; make
  `readsOf`'s `ds` required; `assessments` reads `witnessed rs`, the premises plain `rs`; the clean test case asserts
  only the premise's absence.
  Exact minimum `M` (free, read by nothing: `fieldsOf`, `checkRow_ok`): the core trusts the `var` kinds (digest only;
  derive the required variables from the graph); prove required rows hold no M; `changeWitness`'s trained witness is
  accounted structurally, with no semantic lower-bound theorem; plant a dropped update premise under it.
  Pins (`justify`): fold `justify_fault` into `Given` / `Product` or call it refusal-only; name the violated row in the
  refusal; compute `violated` once per solve; derive the pin tests' indices from the emitted variables.
  The trained-witness plant (`test_a_transformer_certifies_strictly_...`) needs a control (premise dropped alone still
  certifies) and should select the scores contraction by name, not `op 5`.
  Pool's `convex_mean_plus_noise` rests on the same values' decomposition as attend's (`VALUE_INDEPENDENCE`) with no premise stating it.
  Led averages (`Overlap.ledBy`, `Cert.ledTied`): restate `led_gram_lower` per position (the norm's D), list zero-mean
  `Role.MAP` and distinct-name independence as trusted, replace `summands_spec` by completeness, plant a lookup factor
  and check the untied plant flips only ln_f, give the ledTied downgrade a refusal reason, fold `leads` into `averageAt`.
  `add_bound`'s lower credit: test its credit-side refusal (`_unstated` on an add / bias op), as mul_delta's test does.
  A norm's backward path is read where its group grows (`Attained.structuralHolds`, field `grp`): name `grp` among
  the trusted fields; tie an op-decided claim's decision to its STRUCTURAL rows by a check, not by construction; test
  layer / l2 kinds and a 1-entry group; reuse `group()` in `op_fields`, rename `GOp.group`, move `grows` beside
  `structuralHolds`.
  Update attainment through attention: the softmax's backward row is conditional on `spread attention beyond the
  sample`, but a q / k path still reads attend's and contract's `equicorrelated_sum`, resting on
  `INDEPENDENT_POSITIONS`, which only `position_reduce` states: decide it in the core or state it where those ops
  read it. A selection's `injective selection` is shown for `radix` / `drop` / `crop` / `range` moves (`GOp.moves`,
  `Core/Selection.lean`); a unique pick table (`table`) stays the engine's. `tools/lean_imports.py --write` needs the
  full project build: rerun it on a train's head for `Core/Selection` and its proof.
  Per-kind rests (`Stated.kinds`) is premise-side data on a primitive relation; declare it on the primitive (which of
  its claims' readings rest on which of its `assumes`). Deriving it from `assumes` alone would scope away balanced
  exposure (linear, grouped), input-proportional consumer update (reshape), spread pooling (sink_softmax).
- The attained guard (`Replayed.upperOn`) checks every claim a lower replay reads and every direct term's passthrough
  row (`directPremises`); what it refuses is the remaining attainment gaps above.
  → `research/derivation_certificates.md`
- **R3 The complete Tensor Programs Master Theorems in Lean (task 136).** G5 necessity with zero pivots and transposes
  is settled (P478): an execution-level iff, no program-level iff, a program-level iff on determining classes (Lean: the
  first two and support sufficiency). The sharp width region is settled on paper (P479): ∪_R {max_T M_T ≤ R} is exactly
  the region of uniform tracking with tight centres, under arbitrary reuse (two-step SGD included). Lean has the two-use
  slice, Theorem 1 (via the uniform rate, Theorem 1'), Lemma 2* and Corollary 2*(1) (reuse populations), and Theorem 3
  on D_R (`dyck_feedback_rate`: under `Admissible`, `LocalJets` (regular mixed-derivative θ-jets with polynomial
  envelopes near the centres of steps k..K only), `Dich` and `MapsCont`, fixed-ε every-order tracking of the average and
  of θ̂, with P479 Theorem 1 as its L = 0 corollary), through S8 (θ-general core, scalar errors in program order, the
  probability of `Chk`, Theorem 3′ of size/r: `fb_rate_core`, `dyck_rate_uniform`, `dyck_rate_subpoly`, witnessed at L =
  1 by `rms_usage_witness`) and S10 (the dichotomy `Dich` on D_R: `pivot_zero_of_inactive`, `pivot_floor_of_active`,
  general-L `region_size`, `inactive_radius_of_dich`; `dich_of_zero_iff`, witnessed at L = 1 by `rms_dich`), and
  Corollary 2*(2) (P486: positive pivots at one profile ⇔ at every profile ⇔ `GateIndep`; `reuse_region`, one pivot and
  Gram floor on D_R; `li_witness`, `li_fails_witness`); the local-jet witness `exp_usage_witness` has a gate that is no
  global jet. Refactor: define `Jetted` as `∃ r, JetBoxes` (needs a finite minimum of radii over gates, moments and
  steps in `LocalJets.jetted`) and delete its parallel `of_univ` and interior-form lemmas; replace the
  `PolyMaps U ∨ ρ bounded` disjunction by one `Ctl ρ ‖x‖ ⇒ Ctl ρ |Φ x|` premise and pass populations down from the
  top caller (drops `hg` from five declarations and `Fitted.maps`). `sqrtUsage` witness: a gate reading the map, and a map discontinuous away from its centre (needs
  the moment's population value). Review leftovers: `;` lines in SqrtWitness, stale MapCont/FbCont headers, lines
  over 120 in MapCont/SqrtWitness; `unit_mem_dyckRegion` for every constant width (so `exp_usage_witness` states
  arbitrarily wide profiles in D_R); claim wording in `dyck_local_jet_witness` ("fluctuates" is informal; "all-ones
  profile") and `dyck_feedback_witness` ("the family of all profiles"); claim lines over 120. A Dich witness with a θ-dependent zero set (every current instance
  has Dich = Branched), and claims for the S10 results; Netsor norms as feedback slots
  (`research/netsor_norm_feedback.md`); the order in R of the reuse floor and Cor 2*(3) (zero pivots under reuse);
  P479's converses, Theorem 4 and the refocusing combinatorics are in progress.
  Cleanups: one `MomentTest` predicate for the moment clause (FbWitness `SlotSpec`/`exists_slots`/`moment_slot`);
  `rms_gammas` by `choose` over `Link.tjet`; FeedbackWitness's general jet lemmas to ThetaJet; unused
  `open Filter` in Kernel; `Slot.cast` cleanup; DichRadius's hand-rolled finite minimum; merge
  `FamilyFloor.succ` with `region_size`; `GramFloor` to a shared module; lines over 120.
  Open: program-level necessity outside determining classes, Borel thresholds between iterated logarithms, PL gates
  with PL tests, non-structural zero pivots failing (U); for G9 the tolerance dependence of the tail constant. Scope:
  `formalization.md` "Master Theorem coverage" and `cloud_leads/136.md`.
- **R4 Release readiness (task 135).** Open: the export's 474 blockers (`python tools/release_tree.py <empty dir>`): shipped
  references to todo, done and `docs/research/`, process mentions (pro answers, gpt-*-pro, CTO, `cl-` branches) in
  code and logs, `references/` paths, the release model's known misses; bare pro-answer ids (`p8`) are not scanned;
  generated code for SGD with momentum has no stock class until codegen emits `momentum` (setup-boundary lead);
  `solve.evaluate` takes no optimizer contract; a layout-viewed weight states no dense gradient support (findings
  2026-11-28); macOS and Windows core wheels, manylinux wheel repair (`setup.py`); demo results and the Lean status
  (task 136). Owner actions: licence (Apache-2.0 placeholder), borderline paper rows, PyPI, the public push.
  → `cloud_leads/135.md`
- **R5 The review queue.** Open: #189 → #201 → #208 (fixing), #238 (merging master), #233 (final merge),
  #241 (after #233), share-bound / #226, #161, #166, #180, #182, #198, #199, #202, #203, #204, #209, #232, #235.
- **R6 Finite-width sign crossover (P300), open after the engine side.** Declared P_eff, `finite_width.declare` /
  `report` done (findings 2026-11-23). Open:
  - Validate / release checks compare change rows with the finite law through `finite_width.declare`.
  - A joint input / cotangent law past a token-mixing op (`wo`, deeper blocks: crossover undetermined now; the
    collision count applies only where the read's input is an odd position-wise map of one token lookup), and a joint
    update law for tied / shared parameters: the theory init kernels read deeper blocks 1.1-1.7x, `wo` 1.3-1.5x, the
    head 2.3x too high (findings 2026-11-23).
    Causes: `attend`, `mul` and `rope` drop `Uses.spread_within/across`, so the shared-direction share decays with
    depth; key / value cotangent kernels through attention are not derived; `Coherence.sign_action` carries the logit
    Jacobian mixing and the finite-n term, so it is not the own-output 1/P_eff.
  - `step_constants` refuses the dense release model: `step_transport._copies` gates GQA's fixed-ratio kv-head repeat
    conservatively (gated statistic at blocks.0.mlp_norm) although the head count grows.
  - Measured P_eff drifts with width at small token counts and for `wo` (GQA) and `w2`: one population P_eff per read
    cannot carry it.
  - The damping u derived from the rule's eps (declared now; damped Adam has no default).
  - The Identity / SGD meeting, after P300 items 1-2.
  - The demo registers its drift.
  - A tighter collision bracket for heavily skewed laws at large T.
  - The collision law's same-target remainder beyond the shared target mean (findings 2026-11-24): ~5% at 256
    sequences, larger below ~16.
- **R9 Release replica width coverage (owner, 2026-12-01): a release blocker.** The gate (`tests/test_conformance_
  coverage_replica.py`) loses coverage on DeepSeek-V4.1 and Kimi K3 rows measured across their meetings until the
  second sweep is past every one and its run verifies it (O21, O31); until then it fails, not listed. Closes only on
  a run at `TENSOR_ENGINE_RUNNER_MEMORY_GB=64` (the 16 GB default caps the second sweep at ratio 16).
- **Opportunities (owner, 2026-11-15): refusals, caps and stated limits are research targets, not endpoints.**
  Re-scan with the `find-opportunities` skill. Each item is owned by a lead; drop it only when done.
  - **O33 Credit follows certification (scan 2026-12-13).** LP rows require their claims' Lean credit (done.md).
    Open: gate the claims read outside the rows (rebuilt rows, divisor scales, attainment witnesses, regime reads);
    carry the op a claim is read at in `Read`, so per-op conditions (`<c> at <op>`) can be met (today only exact
    names); retire `credit.BRIDGES` / `Rule.verification`'s separate "conditional" kind for the core's verdict. No
    credit target is left (`tools/cert_whatif.py`). `propagation_split`'s reading rests on two things no row checks:
    its share (`provenance.derive_propagation`, uncertified) and E ms(z) where Lean bounds it on the operator-norm
    event plus that event's tail.
  - **O34 Limits from the master theorem.** The TP family (~403k Lean lines, 79% of formal growth since 11-15) reaches
    the engine through three constants in a validation tool, while 43 kinds hand-write `limit`. Traced graphs as `Net`
    instances; kinds' limits derived from `master`. Plan: `docs/research/limits_from_master.md` (on
    `claude/tensor-limits-master-theorem-k3zdqj`). Stage 1: compiler and proofs landed (`Core/Netsor.lean`); the
    checker reads the init forward row of a square layer (homogeneous relu / linear chain) through it (`limitOps`, premise
    "Gaussian init draws", forward calls only). Stage 2 (SGD tape: `trainCheck`, `train_sound`, `delta_spec`,
    `train_converge`) landed. Next: Adam via FNet; an optimizer-identity field in the certificate (`plain` is trusted as
    momentum- and decay-free SGD); relu `NoKink` at steps >= 1; the engine call site
    (`Core/Api` calls neither `compile` nor `trainCheck`); the step-0 backward and the readout
    (n^-1/2 and `gs=training` reads stay out), proof cleanups the
    review left (`Std.Do`, one forward outcome relation, W-free `InvB`).
    - `limit` from `compileTerm` (H3's scoping, 2026-12-16; `limit`, `limit_masked`, `limit_fluctuation`: 68 hook
      entries, generated from it or deleted with `tp/`). Per instruction: Input/Param (a Param read by an Ein is
      `model.grown`, a one-hot input `model.lookup`); Fac -> `scale` (never folded: its width exponent); input-free
      Const/Buf/Pred -> a fixed array (Buf: `check_table`); add/sub -> `add`; a product of two non-fixed operands
      (mul, Ein) -> `bilinear` (moment = its summed growing labels), recording its fluctuation; a nonlinear maximal
      subterm -> one `smooth` (degree, oddness from the activation table); a growing Red sum -> `reduce`; Move -> a
      linear map over the bound axes; Cat -> `concat`; Stop -> `detach`; Sel / Red max -> top-k with a ties refusal;
      Draw -> a sampled mask; Rec -> unrolled checkpoints; a normaliser -> `smooth(radial=...)` with its guards.
      Coverage: the core alone ~13 kinds today (add, mul, act, gain, lerp, attend, stream, stream_map, zero,
      stop_gradient, bias, residual, linear), ~30 with all terms; then a mask rule (extended-real evaluation:
      `where(., -inf)` through Move, Stop, finite adds, positive scales, consumed by exp; replaces the 12
      `limit_masked` flags and ~8 NaN/inf refusals), one RMS fluctuation rule for a term linear in input 0 with a
      fixed coefficient (replaces 12 `limit_fluctuation`), Consts carrying their width monomial, the selection,
      radial, rank-one-recurrence and draw rules. Traps: `program.symmetry` probes degree on one sample (relu6 reads
      degree 1 at (2,4,8)); a Const/Fac evaluated at finite ratios drops its exponent; `model.fn` runs at factor 1
      (keep Fac out of an interpreted subterm); splitting a fused map changes the series (one `smooth` per maximal
      nonlinear subterm, one `bilinear` per growing moment); `gain.limit_fluctuation` uses mean|w| where the
      convention is RMS; rope's identity fluctuation states no assumption (equal-variance independent pairs).
    - Trained-tape pivots after step 1 (T > 2): open. T = 2 is proved (`train_pivots`).
    - An exact pivot condition: open. The checkable sufficient one (`RateNondeg`) is in place.
    - The core witness decides the new `Scope` fields. `RateNondeg` is no longer a premise: `end_to_end` takes positive
      learning rates (`plain` is descent), which give it (`rateNondeg_of_sign`). The certificate carries no learning
      rate, so `trainCheck` cannot refuse ascent: only `end_to_end`'s hypotheses exclude it, nothing enforces it. Nothing in
      Lean ties `xfOf = .plain` to the sign of `Model.stepAt` (descent is a modelling convention).
    - P488 (relu no-atom; lead sms0kc): `NetsorCellLead` (cell leads, no atom, equivalence to Lebesgue) and `NetsorGate`
      (support-based `Omits`, readout/hidden key disjointness, step-0 no atom and gate, the zero-pivot repeat with c = 1)
      landed; `NetsorTrainKink` proves `TrainNoKink μ 2` (`Prog.trainNoKink`) under the witness conjuncts `unshared`,
      `kinkFree`, `kinkFresh` (a relu VJP's pre-activation is moved freshly by step 1), so `end_to_end` no longer
      assumes it (`Scope.trainNoKink`; `Scope.env` gives `Env`). Open: relu VJPs whose step-1 pre-activation is not
      fresh, and zero-start vectors (below).
    - Zero-start vectors (piece 2: `docs/done.md`). Open:
      - `g1_lead` to `step1_sq_pos` take `p.zvecs = []`: their recursion reads raw `bwdOk` (`Expr.cot` of raw rows, as
        the trained tape evaluates them) while `Prog.bwd_pivot` needs `p.atInit.bwdOk`. Needed: raw `bwdOk j` and
        `atInit.bwdOk j` agree on backward instructions whose rows read no zero column, or the recursion on init views.
      - `row_tie_marked`'s `p.zvecs = []` goes once raw backward rows are proved free of zero columns.
      - `CompileSound`'s bias clause reads `(widthDim c).getD ""`: state `∃ D, widthDim c = some D ∧ …`; `addsLeaf`
        admits a leaf repeating the fixed label ([w, w]), where `effStep`'s `dOut` divisor miscounts.
      - Move `Expr.zeroAt` (EndToEnd) next to `Expr.init` in `Core/Netsor`; its docstring should say it also misses `.g j`
        of a zero input, which `Scope`'s `atInit.gaussFwd` / `bwdOk` exclude.
      - `gaugeOf`'s zero-start case (column κ n^factor times its row, effective rate κ²η, `Env.kappa`) must equal the
        engine's rule (`parameterization.UnitInit.multiplier`: σ None gives 1; `calculus.Optimizer.lr`).
      - Threading the mask put `p.zeroVec` into many Netsor lines: rewrap those over 120 characters.
      - An `inFresh_gauss` lemma for `NetsorTrainKink`'s and `pre1_lead`'s shared gaussianity step.
      - Readout bias (piece 3: `docs/done.md`): `lrStar`'s bias case (2·gauge, no `+1`: η, not η·n) and `effStep`'s
        (its value over κ) must equal the engine's rule (clause (4)'s bridge); end_to_end clause (2)'s bias line
        needs ℓ′ at the limit logits nonzero, as the readout's does. Its d coordinates are stored as d n×n draw
        blocks (`Prog.biasAt`, a block's mean): a width-free block kind in `Tape` would drop the n² factor.
        One name for the bias blocks' offset (`Prog.biasBlk`'s base, spelled out in `delta`, `factor`, `ownerOf`).
    - Step-1 backward positivity for relu and silu: `Prog.gateOpen` proves `GateOpen` when every VJP gate reads a
      Gaussian, fresh pre-activation (`Prog.gateFresh`, the `inFresh` test `fwdFresh` uses) under one-signed rates; a
      witness conjunct and `Scope` field. Still to do: the end-to-end consumer of `GateOpen` / `step1_gram_pos`. Gates
      outside it (zero-law trained biases, untrained matrices with a non-column pre-activation) stay unproved.
      `gateFresh_refuses` does not pin which conjunct refuses (pair it with a near-identical accepted program).
      `unshared_refuses` and `kinkFree_refuses` do not state that the other conjuncts hold.
    - The witness test hard-codes the conjunct names; derive them from the core if the list grows.
    - Gradient route: `gradNode` reads a `limitOps .gradient`-marked op's output gradient as attained under
      `limitPremise` where its row tie holds (`Prog.gradTie`; `gradNode_route_sound`, at x*); an RBI knock costs
      mlp2_relu no row (sgd, adam). Open: the Θ_p lift (`bwdRefusal`) for LPs with backward-row variables (Adam, ngpt);
      `limitPremise` (whole-model, `Stated.whole`) is stated only where a square layer's hook states it
      (`provenance.limit_square`).
    - Backward lift across the feasible set (O34): pieces 1, 2, 3a (`NetsorGain`: exact gain on `bwdHom` chains,
      `out_cv`, `bwdLimitOps_lift_bounded`) and 3b (`ub` lines: a form's bound over the whole feasible set, verdict
      `ubVerdict`, `certified_ub`; `certificate._upper_bounds` emits the loss input's chain of draws) landed, and the
      core coverage fixes certify the bound on mlp2_relu. 3c, slices A and B landed (`Source`, `Solved.liftMask`,
      `bwdRoute` on the Lean gain form, `ub_lift`, `Proofs/Core/NetsorLift.lean`): gates (a)–(e) proved. `bwdLift`
      keeps the bound, no op marked. Decided: `end_to_end` (3) compares only competitors meeting the recipe
      (`Holds`, as `certified_maximal`), so `ub_lift`'s domain covers them
      (`masked_holds`, `splits_disjOk`); a lifted read reports the bound's premises with its RBI relabelled under the
      same mask (shipped code re-added it, so nothing ever lifted). Gates before the switch (slice C; statements and
      sizes: `results/pro_prompts/o34_ties.md`):
      - Point-to-network tie: proved (`compile_sound` at `y`, `gaugeGain_bwdClass`; `Proofs/Core/NetsorTie.lean`).
      - Row tie: proved (`row_tie`, `row_tie_gain`, `row_tie_marked`; `Proofs/Core/NetsorRowTie.lean`), under `Reads`
        on the ops downstream of the row's tensor and `Prog.tie` (false on residual adds, whose rows sum). Both are
        decided in the core (`Core/NetsorRowTie.lean`, `readsFrom_sound`) and read by the gradient route
        (`Prog.gradTie`); `row_tie_marked` reads them once RBI relabelling switches on. `readsAt` fails on a linear op
        without a factor and on multi-input readers (a loss's labels): check which grid graphs meet `Reads`.
        `NetsorRowTie` still keys on kind strings (`readsAt`, `Tie.kind`, the `ruleGrad_*` lemmas): derive them from the
        term. `tieAt`'s `layer` trusts a square layer's `pout`: require size 1 and state the full-exponent tie;
        derive `wholePremises` (Lean) from `Stated.whole` (Python).
      - Lift parked, marking off (`bwdRefusal`); what it needs: `results/pro_prompts/o34_ties.md`, "Parked".
      - Then, with the switch: the bound-independence refusal (a route whose bound's dual reads a marked op's backward
        edge) and the credit-kind claim (a master-theorem lift claim replacing `linear_backward_random` in lifted
        reads; `.exact` under Gaussian init draws; `Solved.relabelled` swaps it in).
      - Witnesses: mlp2_relu under adam, hyperp and ngpt find a route with a certified bound, but that bound reads
        marked backward rows, so under bound independence no grid graph lifts yet. No model with a norm op can get
        a route (its program reads a moment: not `plain`), nor one with a factored activation or a shared parameter
        (refused).
      Then slice C: mask = `p.limitOps c .backward` (one line, `bwdRoute_sound`), with tests, plants and goldens.
      Cleanups:
      - A per-kernel homogeneity flag in place of hard-coded relu.
      - Python's route check (`_report`) does not require strict mode (Lean does); `liftMask` and the `limit backward`
        line disagree in form when a certified route marks no op; `o34_ties.md` credits `gaugeForm`'s uniqueness to
        the deleted `InvF.fresh` (it is `sharedParam`'s nodup).
      - `Solved.route`'s "not in the solve" branch is unreachable (`bwdRoute` indexes `c.ubs`); prove it or drop it.
      - `relabel_credit` covers a read's own conditions only; state that conditions reached through the bound are
        reported exactly (as `adds`).
      - The release replicas cannot get a route while `compile` refuses `norm`.
    - Positivity of the backward limit after a training step: needed before the training swap reads ≥ rows (a ≤-only
      swap removes no use). T = 2 under P487's (8) in progress (`claude/o34-train-pivot-pos`); M2 is false; T > 2 open.
    - Uses of random backward independence (master c3b57366ad, 114 of 125 grid cases; hdit and five slow cases not
      run): 726 knocked-out LP rows, all ≥ attainment rows. By `compile`'s refusal: repeated block 464 (168 at fixed
      depth, 296 with depth growing), norm 134 (all at fixed depth; rms with a gain), input not square 68, merge 20,
      drawn readout bias 19, compiles 21. Unrolling blocks or a norm rule alone compiles none: every such graph also
      has residual add, attention or mul. A norm needs scalars in `Prog` (P485 Theorem 3′; F1–F3 open). Counter:
      `tools/derivation_certificate.py <graph> --optimizer <o> --knock <premise>` (repeatable). Master 11b66ef6b4,
      sgd + adam, 24 of 25 graphs (hdit > 5 min): 710 rows lost (sgd 311, adam 399), 578 ≥; with the gradient
      route in `gradNode` behind its row tie: 701 (sgd 307, adam 394; mlp2_relu none); muon / hyperp / ngpt not re-run. Replace the
      inline re-digests in `tests/test_derivation_certificate.py` with `certificate.rebound`.
    - Moments and scalar maps in `Prog` (landed): `Expr.lit/mom/map`,
      `ScalarMap.rsqrt ε` (ε > 0: x ↦ 1/√(max x 0 + ε)), moment instructions (`Instr.mom`, a `.mom` tape stage),
      `Term.lit/smap` with their regularity, `Prog.plain` (a program with a moment is outside the limit class: "a
      norm's limit class is not yet decided"). Open: `Instr` as an inductive (a
      moment carries dummy `mat/tr/scale`, safe only behind `plain`); a corollary stating the compiled backward row is
      the derivative's adjoint; `GainOut/GainIn.undrawn` → `const`;
      `_law` could reuse `sign_symmetric_draw`; `provenance.drawn` ignores `pretrained`; a callable (default-eps)
      constant encodes `-`; the norm limit class (a positive deterministic scalar keeps a pivot positive).
  - **O35 One certified expectation evaluator.** 11 per-op moment modules (~3.3k lines, own tolerances), 137
    first-step / limit refusals: folded into stage 2's law object and evaluator (primitive-moments). Softmax rows and
    chi^2 read the core's nested integral; open: feature_softmax roots (4,2) and (8,3) refuse, Gamma/Laplace and
    chi^2 log-coordinate identities uncredited, sinkhorn, key_share, lag_enclosure. The Mehler tail bound is a certified
    core op (`Mehler.sound`); the Mehler status is in (h) below.
    Softmax score classes (review leftovers): one tolerance base for `coupled` and `_require_equicorrelated`
    (rho in (-1e-9, 0) refuses with a NaN RMS); a shared part below 1/32 RMS refuses instead of reading the heat
    series; `ScoreRows.query` reads full K or the centred share for non-equicorrelated rows depending on other
    rows' constant mass; `_key_scales` groups by chained isclose.
    Cost: a sink-attention first step takes 1.5-2 h uncached at head 16 (~100 degree-4 nest-shift requests at
    ~18 s, retried at levels 1-2; not in the suite): fewer requests (exchangeable entries), cheaper levels.
    key_share onto the core: a global 0F1 Taylor product on [0, T] needs ~1.4T + 30 terms (T 9-331 at its tail
    budget; ~60k-bit coefficients, 48 s per product in Python ints); route: unit cells with local Taylor from
    phi'' + (D - 1)/x phi' + phi = 0, Landau cited as a premise.
    Cases it must handle (DeepSeek-V4.1's first step stays refused until it does; 2026-12-14, the module's alpha 0.01
    executed; each refusal reached past the earlier ones in a scratch probe):
    (a) Gated norm of mHC streams (`enc.0.attn.norm`, every sublayer norm, both collapses' norms): E over gates
        a_j = phi(alpha z_j) of the norm's backward moments. Out of reach: the gate law (phi, its slope bound, z's
        Gaussian law from a fresh map) is not carried to the norm (`Stat.gated` is a flag), nor a per-use bound
        kappa = max_j |u_j| / |x| on the streams' deviation after block 0 (only second moments are). P480 (refereed):
        the at-mean error is <= 2.9e-7 at copies, alpha <= 0.05; near copies need kappa.
    (b) Indexer cross-entropy over masked keys (`keymask_1`, `keymask_4`): the per-row power sums E sum p^j (j = 2..4)
        of a softmax over n_t keys of scores sum_h w_th ReLU(q_th . k_s / sqrt m). Out of reach: the row-conditional
        score law (shared w_t, q_t; key inputs' cosines from token collisions, rho > 0) is not carried. P481 (refereed):
        exact at rho = 0 under a projection model by a 6-d quadrature; two-row correlations only bounded
        (Cauchy-Schwarz); rho > 0 by simulation only; nested lengths' sign at rho = 0 open. The pair-values `mix`
        behind it refuses as well (weights shared over the keys).
    (c) Compressor pool on the gated norm's output (`enc.0.attn.body` pool): the softmax-pooled shared-Gram moments of
        a source that is a normalised mix of token-embedding streams with correlated positions. Out of reach: P476
        covers i.i.d. Gaussian sources through fresh Gaussian maps and uncorrelated outputs only.
    (d) `c_norm` (RMS over a fixed 16 features of the pool's output): the statistic's law over a fixed-size group of
        gated rows (Theta(1) Jensen gap). Out of reach: no law of the pool's output rows.
    (e) By inspection, not yet reached: the CSA attention's top-k key mask (`keymask` refuses top-k: the selected keys'
        law given the indexer's scores).
    (f) Not enumerated past (e): MoE, decoder, collapses, final norm.
  - **O36 Premises derived (assumption calculus stage 1).** Landed (6e24dc3e08): `Claim.rests`, the switch
    `rests.DERIVED` (a premise in it is stated only where a row's read logs it), premise lint (`tests/premise_audit.py`).
    Derived: route margin. The operation calculus (H2) deletes the per-op hooks (`own_stated`, `assumes`) holding most
    hand sites; a family derived through claims takes its premises from the claims it reads (add it to `DERIVED`, delete
    the override; the lint fails a leftover site). Record: `cl-premise-p2b` (eight hook families; parity unchecked).
    Next: each claim's own premise list checked against its Lean hypotheses.
    1. Each premise standing for a hypothesis gets a named Lean `Prop` (or binder tag). Each credited theorem's
       hypotheses (`formalization_map`'s dump) map to a declared premise, a core-decided fact or a listed
       definition-level side condition; an unmapped one fails the build, an unused premise is reported.
    2. Generate `rests` and the conditions (`conditional_on`, `regime`, `identity_under`, `lower.conditions`) from that
       where the mapping is total.
    3. The four unstated hypotheses (findings_log, 2026-12-16) are stated or decided: hyper_residual orthogonal terms
       61f5bfd90b, offset mean 80ec7b0024, attend probabilities and coefficient gradients 3b6e945265; wording
       5069fbf982; the premise lint fails a `Stated` without a disposition (8f8fb7ae89). Left: their attained
       "exact" term-1 rows need the hypothesis at both scales (the core decides attainment; step 5's per-side
       credits); a multi-stream residual's stream and `defn/key_sum` never decide it; the same CLT shape elsewhere
       (mix over targets, `D_SCORES`, scan, depth_read); `equicorrelated_sum`'s 0 ≤ c is decided since 8c27e9a9ba (mix delta and backward rows stay stated).
    4. The 636 regex-matched "regularity" hypotheses are triaged: shipped 3 unstated (closed: 4de22a1bc3,
       8c27e9a9ba); unread 5 latent, none read today (`step_bound`'s `0 < Σ b x²` and `0 < b2` (h),
       `trained_attention_adam_entries` and `prenorm_stream_init_part_one` `0 < b2`, admitted by betas (0, 0);
       `prenorm_transformer_alpha_half_conditional_bound` `0 < ε`). The engine accepts betas (0, 0) and eps = 0, which
       these exclude (`0 < b2`, `0 < ε`): a rule that comes to read one of these claims must state that condition or
       refuse those values.
    5. The gate (`formalization_map.check_hypotheses`, binder tags `hp_` / `hd_` / `hr_` / `hf_`, shrink-only
       ledger `tools/hypothesis_ledger.txt`; `equicorrelated_sum` mapped; an `hp_` tag is checked against the
       premises stated at some read of each side it guards, a one-sided conjunct wrapped in `Serves.upper` /
       `Serves.lower`). Next: per-read rests (an `hp_` premise stated, or entailed (`Stated.entails`), at every read
       of its side; an attainment premise that assumes a whole leaf covers it: `equicorrelated_sum`'s 73 lower rows
       state alignment, gradient independence or attainment, not the premise by name), per-side rests in the core
       and an "exact" credit with a conditional lower side split, then migrate the ledger (batches:
       `handoff/hypothesis_tagging.md`) and delete it. `side_premises` unions a side's premises over all its credit
       rows; check per row. Walker: the fuel test pins `statementOpen` only, not `conclusionHeads`, and the two
       walkers count fuel differently; `check_hypotheses` and the plants module docstrings predate `bundle@`.
       Batches 17–28 review leftovers: merge near-duplicate keys (`example_index`/`batch_index`,
       `positive_moment_order`/`moment_order`, `absolute_moment_order`/`lp_exponent`,
       `nonempty_classes`/`dimension_classes`, `prefix_length`/`program_prefix`, `hr_block_width`/`input_width`/
       `group_count` vs `at_least_one_term`); widen the reasons of `cutoff_radius`, `weights_sum_to_one`,
       `tail_threshold`, `witness_size`, `base_map` (a matching condition); tag `1 ≤ R` / `a ∈ ratioBox R` alike in
       both VarDim batches; fold `trained_stack.py`'s tagged copies of `trained_deep.py`'s binders into one (batch 36);
       `AdEMAMix.slow_beta` rounds to 1.0 at huge memory (`β₃ < 1` undecided; only research claims read it).
    6. The 18 declared premises no theorem uses. Landed: `newton_schulz_band`'s flat spectrum dropped; four theorems
       strengthened to use theirs (`convex_mean_plus_noise`, `route_normalizer`, `select_backward_scatter`,
       `dual_step`); three model gaps disposed; `weighted_sum_orthogonal` uses "orthogonal mixed terms". Open: the 9
       premises of the reading rule move with per-read rests (step 5); "stream-gradient independence" is now unused
       by `weighted_sum_orthogonal`; `dual_step`'s "max over independent blocks" is unmodelled for tied uses.
  - **O37 Verification by the train.** Landed (2026-12-13): per-input stamps (disk_cache entries hold the
    files their build read; the quad table and seed designs already were), `tools/land.py` (a merge train: one full run,
    a reproduced failure blamed on its branch by a prefix scan; no per-branch full run). Open: `Generated/` stays committed (the verified core compiles
    three of its files; every commit since 12-01 that rewrote one also changed the engine).
    Suite work (`file_times.json` rows; 95.3 ks over 489 files on 2026-12-16, 92.6 ks now; target ≤ ~50 ks for
    3,600 s at `-n 14`). "Hand-written" is what the operation calculus deletes with its rules (no speed-ups there):

    | Category | ks | Hand-written | Delete | Share | Optimise |
    |---|---|---|---|---|---|
    | Measurement runs (conformance cases, lineage growth MC, damped, copy_sum, fused, liveness) | ~21 | – | per-case mutants 3.8 (review done); lineage growth MC 1.6–2.3 if the core certifies its rows; init-law axes 0.6 | – | damped per eps transform class 0.85; tangent pilot, attnres xfail 0.5 |
    | Rulecheck (corpus, kinds, model, attributes, wrappers) | 10.6 (corpus rows interim) | 10.6 | – | – | – |
    | Derivations, top files (golden, replica coverage, positivity, generality, hdit, prereg, lint) | ~19 | – | – | replica `derived` per model 2.5–3 (release replica derives now cached: DeepSeek's second derive 268 → 2 s); hdit, zoo, HF traces 0.8 | prereg fixed point 0.35 |
    | Experiment audits, Monte Carlo of closed-form nulls | ~2.1 | – | softmax_change audit 1.6 (in review); tail audits of `experiments/` 0.9 | – | – |
    | Lean builds and exe runs | ~3.2 | – | map release render 0.35 | primcheck keyed on inputs 1.4 (unchanged inputs only) | quad references 0.35 |
    | Plants | 3.2 | – | soundness probes duplicating `test_soundness` 0.4 | – | act_corr_bound clean input, measurement builds 0.35 |
    | Traces, frontend, test-infra corpus builds | ~3.9 | – | – | – | disk_cache corpus tests on one graph 0.85; `check=True` only 0.25 |
    | Tail (433 files) | 24.6 | ~0.03 | Monte Carlo of unread Lean claims 0.3–0.55, seeded fuzzers 0.28 | – | – |
    | **Expected** | 92.6 | 10.6 | ~10 | ~4 (+1.4) | ~3 |

    Landed: scheduler order (high-increase units first, by increase, leftover-leaving last: projected 8,876 → 7,031 s;
    by weight, a deletion left the 11 GiB `test_formalization_map` stranded until the end, +700 s), experiment
    audits (−1.45 ks rows), tail audits of `experiments/` code (11 files, −1.15 ks rows), the witness-row audit merged
    into one derivation per configuration (rows moved; the cut shows at the next `--record-times`), per-case mutants
    and `softmax_change_audit` (−4.8 ks rows; a case's allowance must stay below the 1/2 shift, planted), release replica
    derives cached (they pickle and leave their argument untouched; the rows shrink at the next `--record-times`). Tail by
    category (60-file stratified sample): 38 % unique rule behaviour, 28 %
    API / tooling / generator currency, 15 % refusals: only ~2 ks is a removable class. Derivations are 42 % of tail
    work and almost all distinct (14 of 773 inputs repeat across files). After the hand-written rules go, ~83 ks
    remains; this plan reaches ~66 ks; ≤ 50 ks needs faster derivations (engine lead).
    Engine speed (2026-12-17, byte-identical goldens, certificates and `claims_read`): base → now, MLP 0.39 → 0.33 s,
    GPT 3.97 → 2.51, readout stack SGD 3.68 → 2.65, Llama 7.82 → 3.81, HDiT 25.5 → 13.6, DeepSeek V4.1 dual 371 → 204,
    Kimi K3 HyperP 1,453 → 478. HiGHS is 3–7 %, not a main cost. Kimi (before the last two landings): whole-graph
    `_sweep` 49 % (callers: the coupled step's ray evaluations, onset `state`, each block's `earliest_layer`: a
    whole-graph sweep per block, every op outside it held); `_couplings`' stage LPs are distinct and cold (certificates
    hold their duals). Next: `_delta_readings`' symbolic run is keyed on the whole assumptions token, so each ray and
    each block's earliest layer reruns it (keying it on the assumptions it reads needs recorded reads); sweep only a
    block's ops in `earliest_layer`; the backward sweep's confirming pass (it writes into the caller's context).
    Open: granularity conformance judges with `coord.fit_passes` / `law_fit`, whose error rate nothing checks now
    (closed form missing); `ConformanceCase`'s 1/2 allowance bound is the deleted mutants' shift, not a derived gap.
    Rulecheck narrowing (rule-model retirement step 1) waits: the strict checker certifies 190 of 835 coefficients on
    40 golden cases (MLPs all, transformer and MoE none: desideratum coverage, unstated premise, propagation share,
    init coherence), so a Python/Lean rule mismatch on an uncertified row fails nothing; `backward` /
    `param_activation` (the gradient behind lr and ε) are never replayed, and ~45 frontier graphs have no golden.
    Narrow after R0 closes those blockers and the frontier graphs carry certificates.
  - **O38 No new per-kind hooks.** 42 kinds override 30+ hooks; `primitives/` +42% (16.6k -> 23.6k). A check refusing
    new hook names; per-kind logic goes into the Defn.
    Open (H1 lipschitz, `defn.lipschitz`): act's nonpositive regime is imported from `primitives.act` (move it to
    activations / assumptions); certify's `ranges` key on `attrs["fn"]`, the bound on `executed(op)`; entrywise kinds
    lost packed-feature layouts to `_placed`; the `own` bookkeeping (when a max bound reaches `OpBound.also`).
    Lipschitz re-review: `param` ignores the use's slice (sound while every read goes through the matching crop: refuse
    otherwise); `crop`'s "sign" branch should require no slice; a kind with no rule, no term and no conformance case
    crashes `certify` (NotImplementedError) untested; Norm's callable `default_eps` now carries an underived growth.
    Fixed tables (`laws.Coords`): constant tables only; a buffer's runtime selection needs the runtime shapes in
    the prediction context. Readers other than the polynomial and a random projection refuse uneven or
    nonzero-mean operands (an activation or norm after an offset) rather than read them at mean zero. Open: an
    output found even keeps only its mean Gram (x A with A = ±1 then another table: `GRAM_AT_MEAN`); a nonzero mean
    beside a key or batch Gram now refuses; `_table` wraps only ValueError/RuntimeError from the interpreter.
    `feature_axes`/`feature_entries` raise a bare ValueError that `lipschitz.bound` catches broadly and `op_bound` does
    not catch at all: raise a dedicated refusal type and catch only that.
    Open (H1 gradient_order): `diff.tangent` seeds piecewise-constant `Co` (comparisons, sign, round) and one-hot ids
    as differentiable, so `gradient_order` reads 1 there (pre-existing).
    Open (H1 normaliser rule, `defn.lipschitz._Walk.normalised`): under a floor the added-eps constants drop eps and
    use the clamped K (monomial bound language); exact would need a non-monomial bound. `_normalisers` counts refused
    matches too (conservative); a bare `u/sqrt(s)` reaching `normalise.applies` raises KeyError on `attrs["over"]` for
    a non-norm kind; the normalised residual lost its layout guard (term vs executor's trailing axes; unreachable
    untraced); `structure.core` should move to the Lean core once `Core/Term` has `Red`. `term._walk` omits
    `Red.first` (a masked max's eligibility mask; pre-existing).
    `sum_rule`'s base parameter site (`accumulate.unmodeled`), open: plain `Ein` adjoints are refused (decide when
    linear ports); whether an overcount of the graph's uses is conservative for `precision.accumulation` and
    `sde.exposure_unit_errors`; score_bias's bucketed `Gat` needs per-entry gather multiplicity in the term language.
    Open (H1 sum_rule, `defn.accumulate`): 12 kinds keep their own. Refused parameter reads: a coordinate mask
    (sink_softmax's causal `Pred`: a use is read unless its row is empty), a tapped window (shortconv, conv-shaped
    linear / grouped: the padded windows' use count), a bucketed table (score_bias). Not derived: a lookup's row
    gradient (linear, `LookupLaw`), a routed use's active share (grouped), and the laws of non-product sums: a
    centring mean (norm, `BOUNDED_CENTRED_SHARE`), a fold adding to its stream (residual, hyper_residual), a
    recurrence's memory (delta_rule), a softmax-weighted mixture (pool, depth_read, route under their spread premises).
    `TRAINED_GAIN_READING` follows the read product's leaves, while `_pulled` reads every input's trained scale: a
    port pulled back along several paths could rest on an unstated changing scale (no shipped kind does). No grid
    graph reaches a copies gradient through the base rule, and `Const.scale` is checked only at scale ONE.
    Open (own_gains, derived in `defn.structure`): move its exactness verdict into the verified core with a
    soundness proof; `roles._op_mean` reads `OwnGains.inexact` as "no expectation", so drop-path and a buffer scale
    (now inexact as row coefficients) lost their block means: roles needs its own expectation reading.
    A draw's mean or an added noise reads exact only while the noise ratio r stays o(sqrt n): not checked for a
    growing r. `OwnExponents.blocks` reads the op's `stream`/`depth` attrs: a future Fold without them would crash.
    Open (H1 trace, `defn.surface`): the builder conventions it calls (`builder.g.<kind>`, `name`, `zero_init`) are
    an implicit contract; `_check_param` reads a dim no build sized at its base size (conservative: refuses); `surface`
    is annotation-only with a getattr default (a `None` default would make it an allowlisted hook per kind).
    - `scalar.affine` follow-ups: `absorption.py`'s FEATURES invariance reads bit 1 (`affine`); check whether a
      broadcast parameter beside an axis-labelled table needs `parameter_jacobian`. `copies.centered`'s `dev - out_scale`
      proxy misses a copy-constant output with a varying Jacobian (`mix`, `hyper_residual`); hoist its per-axis
      `parameter_jacobian` call. Docs: "labelled" means a node with an axis. Pin the reply bits' order in test_core
      (a recorded non-scalar table scale `(1, 0)`, linear `(1, 1)`).
  - **O39 Per-case Lean copies.** Solver part done (the core's `solver` request checks any derivation's data; the
    TP4 MlpSgd fixture is the one generated solver file; open: the core does not tie `Solve.after` to the uniqueness
    `disjunctions`, only the serializer does). RuleCheck: the activations and stream run through
    `GenFwdHyp` (`LangReads`/`LangAct`); the rest of the 55 batches needs, in the language proof: `Reads` for the
    remaining Expr forms, an emit-aware delta lifting, `GenBwdHyp`, `GenParamHyp`, lower/two-sided readings, the grown
    part (frees `FwdHypPrim.linearInit`) and a canonical reading. Links and Concrete networks are not sweeps.
  - **O1 Under-statement fuzzer** (built). Open: route findings 2026-11-16 (1)–(5); `contract_of_copies`' and
    `first_matching_axis`' triggers never arose; the shrink predicate is the screen; SGD uncalibrated, depth and more
    arch seeds not hunted; no null on random graphs; the top-k softmax's n^-1/2 logit term (a derived
    -0.12 slope bias, findings 2026-11-24) has no crossover, so the held-out over rate sits at its ceiling (2 of 20).
    Next: a two-term claim for the route's selected weights (1/N and the order statistic times the logit scale), its
    Lean identity, rulelang and goldens, so the gates read its range. The routed gradients' order-statistic factor
    is derived and measured (`experiments/route_selection_gradient.py`, findings 2026-12-02). Next: a derived offset
    on the gradient-sized rows (param, eps, damped) in `route`, replacing the `_SELECTED` deviations it explains.
    Open: the unnormalised softmax's members (3 SE) and granularity. Once the replica's logit RMS is derived,
    test the order-statistic offset against #519's passing router eps slopes (-0.589 and -0.607). It currently
    reproduces them only at the measured RMS.
    Muon's router change sits ~0.12 below its
    derived range: a positions crossover for Muon's tested-use action (findings 2026-11-24). Engine defects open:
    an elementwise join of a pairwise and a non-pairwise operand is not refused as the residual is (`GraphModel`
    aligns trailing axes). #718 (parked after 5 review rounds) tried a Python pair-free lineage fact plus positive
    admission; every round found holes (keepdim key slots, transposed attention, raw (batch, q, k) grids, depth-stack
    picks, residual query broadcasts, head mixes): it is positional axis typing, for the axis-calculus track (R10),
    with #718's probes as regressions. Broadcast gain's init mean (settled 2026-12-11, two derivations + torch): for a
    fresh Gaussian readout into the loss, Stein gives E[G|x] = s^2 (h.v) E tr d2loss/dz2; under CE the init mean never
    exceeds the fluctuation (RMS Theta(min(sqrt(L/n), 1))): the engine's min(L^1/2 n^1/2, L) is an unattained
    over-reading. The derived CE seed (classes^-1/2 under SPREAD_CE_TARGETS) merged as d4656082d1 and was reverted
    (bb58d78160: six tests outside its verified set; fix-forward on o/o1-broadcast-mean-impl incl. a routed-eps
    t^-3/2 change to referee). Open: the Stein reading needs a verified-core decider (a Python one gave wrong
    first-step constants at a tie); SPREAD_CE_TARGETS needs a legend line in the printed report.
  - **O2 Derive, don't refuse.** mHC sigmoid-gated norm statistics (quadrature over the gate law); attention gating
    (the TP route); MoE at depth 4 (the share iteration's jump at its envelope limit, bounded on #251; the cap
    guards non-termination until O14); coupled atlases past `PARAMETRIC_REGION_BUDGET` (14 on master); the TP
    calculator's slice parts still cost ~1 ms of Python and an O(sources)-bit parity each (a GPT-2 vocabulary step:
    3 min, 2.0 GB).
  - **O3 GPU seed cost.** Gate 1a.1's pilots (46 Llama, 55 920 DeepSeek seeds) and the demos' 40 per arm: paired
    seeds across arms, control variates from the engine's predictions, sequential looks; never by loosening a level.
  - **O4 Unexplained.** Executed (`experiments/eps_onset_check.py`, `sgd_onset_check.py`): the transformers' `ln_f` gain
    gradient falls ~n^-1.5 (engine n^-1) at widths to 256, under any ε sizing; at 32–1024 it reads n^-1.01.
    Shampoo's ε/Q on KDA's matrices reads −0.47..+0.82 against tr(L)/rank(L) (findings 2026-11-16).
  - **O5 Deferred root causes.** An embedding, constant bias table or traced constant gain on a gate's chain leaves its
    law pooled (R1 above). The scan's inputs' per-position dependence and fixed-rank keys' anisotropy are stated
    (`independent scan inputs`), not computed (+0.8% to +9% measured). Item 3 Phase 2: the built fraction and a derived
    attainment step (P59, sent); `attainment step undetermined` stays on 125 lists. The Lean transformer / attention Adam
    claims put every matrix's ε at its training gradient: the shipped W_q / W_k (and attention's W_v) ε sit below
    it, uncovered (a limit with ε → 0 relative to the gradient for those groups).
  - **O6 Lean for the engine's own claims first.** Most claims the engine reads are uncredited
    (`formalization_map.md`): formalise them in the credit order (`formalization.md` "Credit order", ranked by the
    coefficients reading them), each tied to the shipped rule. R3 (TP master theorems) resumes after.
    Open (2026-12-07): `linear_init_forward` is stated by tied and pretrained graphs (`random forward independence`,
    `vanishing Z-dot`) and by noise reads (`unbuilt change independence`), so per-claim credit needs per-read credit
    or those reads on another claim; the same per-claim rests (`claimRests`) make every graph with a drawn matrix state
    `unbuilt change independence` (`linear_init_forward`'s and `propagation_split`'s rows; b242e7f327 also made
    `rules.propagation_gain` read it at every share), needed by neither a forward read nor a split read at share 0 (the
    whole change taken as built, no independent rest): `test_a_derivation_with_every_change_built_...` fails. Route
    (core + Python): discharge it in `Cert.discharged` (`CertData.lean`) at forward calls and share-0 split rows, or
    per-read rests, and read it in Python only at share None or below 0. The dropout-free MLP's 102 share-None reads
    are unselected passes: with the share-0 reads skipped, nothing states it;
    `equicorrelated_sum` needs the reductions' aligned c typed as an upper bound (#575);
    `linear_backward_random` rests on gradient independence.
    `kronecker_damping` stays undeclared: its Lean needs lam + eps > 0, and Shampoo never validates eps >= 0.
    Open (b6): `act_bounded_decay_backward_lower` keeps its own premise.
    Open (2026-12-08): `act_relu_change`'s unmasked premise and `act_saturating_change`'s range premise are not derived
    from the graph (a weight sign flip is no symmetry of training; saturation under training); a leaky_relu two-sided
    change (s^2 ms(d) <= ms(Delta) <= ms(d), EXACT, any slope) is dropped: `act_leaky_relu_change_lower` covers the
    lower side.
    Open: onset's premises reach no derivation's stated list: `Orders.stated` (`TRANSIENT_PROPAGATION`, its
    backward regimes) and its states' forward regimes (`solve.state`). readout_stack* read `unbuilt change
    independence` there only (a step before a gradient is live reads its change unbuilt).
    Open (#292): the decay gate's float32 contraction certificate (`_upstream`) is read through unit-scaled ops
    (`test_certified_decay_gap_rejects_growing_memory`). A write strength's erasure premise is always stated: deriving it
    needs the gauge, which `Assumptions` does not carry (the unit gauge's constant is unbounded over the input law).
    Open (#278): `stochastic_rounding_variance` stays one-sided: its Lean draw is a continuous uniform
    (`stochastic_rounding_uniform_draw`), the executed `torch.rand` float64 is uniform on {k 2^-53}. EXACT needs the
    hypothesis restated as P(U < k 2^-53) = k 2^-53 with (|x| - a)/h on that grid, the satisfiability theorem over the
    grid draw, and the exact variance split from the `RoundingNoise` bound readers.
  - **O7b Depth reads.** The gate channel's incoherence and a coherence-aware grown check in `residual` /
    `hyper_residual` (mHC-gated lead); an executed check isolating the push's summed per-step change; AbsInt
    `depth_read_state`; why the derived gauge degenerates the
    AttnRes norms after the reads (the stream gauge could move the branch's L^-1 onto the start); a read whose scale
    the loss sees drives block 1 past O(1) (`solve.earliest_layer` reports it as an issue: the earliest layer's
    requirements are no constraints of the solve); behind a norm `logit_read` (the forward dual of
    the query's gradient) still reads the state, a bound where the gradient reads the writes' sum; a query's exactly
    zero first-step gradient under zero-initialised last maps is not in `DepthRead.backward_zero`; the earliest-layer
    query reading under depth coherence 1/2 (L^-3/4 below the representative, trained) has no executed check; the
    keys' mean term of a read at the state is a bound (state × n^1/2, over where the start dominates: exact needs the writes'
    sum as the rule's own variable) and its crossover's constant behind a norm (2) is read at 1; the fuzz gate
    leaves every documented deviation out whole: judge one with a derived offset around engine + offset at the run's
    ratios (the cases' deviations built for given ratios), which needs the AttnRes attention reads' consumer gradients
    derived first (an attention branch's backward gain and its positions' dependent gradients: `query_moments` reads
    the forward gain, up to 3x low at block 0; `read_out` at width 32, 64 -> 128 blocks, sits 0.14 above, the keys'
    moment exact there); executed and open (findings 2026-11-23): under Muon
    block 0's read changes drift above L^-1 with depth (-0.55 by 64 blocks); random queries' forward reads
    measure L^-1/2 for L^-1 across the graph; depth-tied writes' queries are bounded, not exact (the rule cannot
    see the stream's tying).
  - **O7c Lookup rows' crossover.** `linear_lookup_rows` (share against the one-use floor) has no base count, so a
    token table's executed gradient row is undetermined: needs the share's base and the uses per example at the base.
  - **O8 Unowned soundness backlog.** Unattributed failed requirements.
    - Structure-visible premise violations (O27 done, c2c6387ba3) still open: a uniform shift of same-scale centred
      rows refutes `LAYER_NORM_UNCORRELATED`; non-affine mean-carrying maps (ReLU of a dominant offset) are not read;
      the lineage and ray checks are Python (refusal-only): port to the core.
    - A linear sum coherent along every growing summed dim reads `linear_init_coherent` as a lower bound, but a
      fixed summed dim its slices vary along (the slices' coefficients c_r) is outside the claim's single c: the
      slice means' sum is not shown non-cancelling.
    - The rule model's forward soundness has no per-op theorem for a partially coherent linear use (the claim at
      the coherent size plus a CLT gain over the growing rest).
  - **O9 The routed product's correlation.** ρ is derived in three regimes at P = 1 (findings 2026-11-16; no rule
    reads it). Open:
    - P > 1 joint width; μP at finite η; ρ∞'s value; c₁'s sign map.
    - The engine's executed table (D ≤ 32 < V = 64, η = 0.1) is in no derived regime.
    - C at the engine's φ (P107 evaluates φ = id only).
    - The k-limit of μP ρ (T_V falls with k at fixed V).
    - μP ρ at fixed F as D → ∞ (4A needs F → ∞).
    - Adam with raw routing (saturation scales do not cancel, P117 §8).
    - Record the training row's two causes (findings 2026-11-15: the members' √k term's base-constant crossover, the
      weights' unattained alignment) as undetermined, so the gate stops flagging it.
  - **O10 Muon / HyperP batch and duration rules.** 1932 golden rows read the fixed-beta stationary response as
    underived (`sde.py:1132`), 424 violate fixed-memory scalings (`sde.py:107`); SGD and Adam have none. Derive the
    response where the quintic is monotone (a premise checked on the user's momentum) or by quadrature over the
    spectral law.
  - **O11 Fused-parameter gradient support.** `dense_gradient_support` refutes a fused qkv bias's key slice (GPT-2,
    ViT; findings 2026-11-16), now on a liveness proof. Open: the derivation still states the premise there; a
    liveness proof inside every derivation (tried: cost 2.5x on derivation-heavy tests, ran the model during
    derivation) is not the way; derive gradient support per slice (O13 phase 3: the query and value slices are
    dense); proofs of cancellations no declared invariance covers (a normalised row's mean: zero at every seed,
    partial). Data-gated checks (spread attention, use-sum noncancellation) stay unmeasured until the user declares
    data (`inputs_are_data`).
  - **O12 Pool waste.** Push after every commit; ccpool: resume a stalled task from its branch (28 % of tasks stalled
    or stopped). The repository part is done (the map is train-only, the derivation golden per model).
  - **O13 Derive primitive facts from executable definitions.** `primitives/base.py` grew 51 → 137 hooks in a month;
    non-lazy tensors (165), dense gradient support (165) and nondegenerate reads (140) stay stated because absorption,
    zero support and copy carrying are declared by hand. One abstract interpreter over each primitive's executable
    definition (the `Ops` / `torch_ops` it is differentially checked against) derives them. Done: phase 2
    (`structural`: index-level gradient zero support; all 37 `demand` rules and the hook deleted; a dense-support
    refutation needs a liveness proof). Given up with the hand rules: a constant-zero member of a positive router is
    never selected (positivity is not derived: its score entry reads live, no parameter changes), and a single
    normalised score's router is live (s / s = 1 leaves a residue a scale-invariant step makes full-size). Until
    phase 3 the derivation states dense support where the check refutes it with proof (a fused qkv bias's key slice),
    and a softmax row with one unmasked key reads as a structural zero (the hand `constants` rule fixes it at 1; a
    user's fused SDPA backward leaves a ~u residue).
    Open: phase 3, an op-local probe for the symbolic readers (`backward_zero`, `gradient_support`,
    `forward_zero`, `constants`, `changes`).
    Primitive calculus (`origin/pro-answers:results/research/primitive_calculus/RESULT.md`): stage 1's six kinds
    (act, attend, delta_rule, linear, norm, route) define a term (`Primitive.defn`, `tensor_engine/defn/`) that gives
    `run`, the read hooks (`Core/Term.lean`) and the forward sums. Open: the other 38 kinds; the `sum_rule` lengths
    from the term (its names are checked, `tests/test_defn_reads.py`); an uncovered-window mode
    (a strided conv reads top, its locality undetermined); a `Rec` along a label spanning several axes reads `pfx`
    as identity (none today: delta_rule's runs along one); the soundness oracle probes no `key_consumed`, `passes`
    or `axis_links` and skips `tests/defn_corpus.py`, the unproved term rules' only execution check.
    Family A's leftovers: `ScalarMap` and `ScalarSeries` prove factor decomposition and exact series on the
    projected DAG. The Python encoding and registered activation Taylor data remain boundary assumptions.
    Without the core `rescaling.placements` drops every site and returns a clean `Placed(())`: return an undecided
    `NoPlacement` so lint says "unchecked". Dropout with `per="example"` and `attention_layout` passes the draw check
    but its rank-4 kernel draws per coordinate: refuse the pair at binding or make the kernel follow the law.
    Family F's leftovers: `roles` (`_skip_branch`, `map_refusal`, `stream_maps`, `stream_tensors`) and `solve`
    (`_trained_stream_reads`, `_grown_starts`) still read input 0 as the stream: use `Op.stream_input` and the bound
    write ports, and test reordered ports end to end. `fold.premise_scale_inputs` expands affine lineage (distinct
    powers can grow exponentially) only to decide a request: a linear may-copy pass suffices. `fold.depth_share` picks
    the hyper/residual reading by deferral and takes the last requirement as the depth bound: attach the claim and
    bound selector to the transfer.
    Family H's leftovers: `eps=np.float32(...)` or `iters=True` pass the builder and crash at derive (canonicalise or
    refuse at construction); `Primitive` calls `alternating.read` in eight hooks; restore the `fixed_sums` and
    fixed-size declared-decay assertions dropped from `test_copies.py` / `test_streammix.py`; duplicate
    `#print axioms` lines in `Proofs/Core/Member.lean` and `Alternating.lean`.
    Family P's leftovers: `Core.Premises` decides the final combination, but its inputs (occurrence collection in
    `_uses`/`_adjoint`, `uncorrelated_along`, `sliced_along`, channel-law supports, upstream sources, value bounds) are
    still Python facts; `contract_premises.certificates` passes the ordinal among FEATURE labels where a tensor axis is
    expected; `scan.independent_inputs` now states `INDEPENDENT_INPUTS` for q, k, v built from one shared input (master
    accepted distinct growing-fan-in maps: restore with a core-checked independent-draw witness); `spread_decided`
    accepts any `value_bounds` (needs negative controls); `selection` still compares terms to route attrs; the
    per-weight peeling in `premises.py` is quadratic.

    Family M's leftovers (parameter uses from the term): `param.support`'s `entry` query only checks label coverage,
    the Python attribute allow-list keyed by the term's root op carries the rest (declare encoded attributes on the
    Defn, send the adjoint's shape to the core); depth-read's mixture counts and `positions_law` still walk the depth
    stack (`defn/bases.py`): derive them from the mixture label; the DELTA rule reads stored fans, provenance executed
    ones; a window over one-hot ids keeps gain 1 though its executed fan is the kernel.
    Family I's leftovers: generic code still reads kind attributes (`Projection.whole`: support, support_over, batched,
    execution_transpose, embedding, parameter_map; `instruction`: embedding; `queries.carries`: norm's `over`): derive
    them from the term or layout; `default_start`'s check against `Primitive.initial` is circular for gain, norm and
    residual (both come from the kind).
    Family K leftovers: no `hidden_sound` relates `Hidden` (`Core/ScalarKeys.lean`) to the program semantics (`.scaled
    g`: source·c with `g.Valid c`; `.shifted`: source + c; `.sum`; `.reduced` over the physical key axis; feature motion
    keeps entries), nor does `CorrectKeys` state the action; `addition_sound` covers 2 parts, the API n.
    `Primitive.stated` gates LOADED_TABLE_ENTRIES / SHIFTED_ZEROS on proxies (an `add` with a `Buf`; a param or
    several inputs): the core reply should say whether RELEASED was decided from samples or assumed.
    `pair_restriction` reads keymask's `score_axes`: derive the matched extents from the term's labels.
    Family S's leftovers (scalar facts from the term): `Hazard.dead .clamp => false` (`Core/ScalarBounds`), though a
    clamp has dead entries; a parameter-map or `Inverted` draw is a sign leaf only when floors are given
    (`defn/scalar.py`): carry the map sign on `param`; the `strict`, `mean` and `shift` core queries are trivial;
    `defn/selection.py` imports five private helpers from `primitives.route`.
  - **O14 Stream fixed points without caps.** `MAX_STREAM_ITERATIONS` raised 20 → 200; a free-pass budget fitted to
    DeepSeek; the V4 Adam derivation is ~45 CPU-min (built sweeps 1,475 s of it). Parametric policy iteration for
    monotone max-min-plus systems on the certified atlas terminates exactly.
  - **O16 Precision (open part).** "unit crossover constant" (145 lists) rests on what no Lean statement fixes:
    propagation_split's share base in its leading term (140 lists, sole source of 130; `transpose_reuse_mixed` bounds
    it by 1, sound only in a dropped term), route_weights_split's constants (proved for one descent step; sole source
    of 5), residual_forward's base scales, the floored divisors' base moments (`floor_branch`).
  - **O17 Exact, not sampled (owner, 2026-11-17).** "No closed form" often meant "none derived". Exact means a closed
    form or a quadrature with a certified bound; fixed-seed Monte Carlo on the coefficient path goes.
    (a) One softmax row is exact (`softmax_moments`, bounded); two rows' correlations (`softmax_moments.MehlerSeries`, Mehler series
    with a Parseval tail) and E Σ√w (binomial series) are enclosures under `softmax_moments`' float bound, refused
    where wider than their tolerance: E Σ√w at n = 2 for score RMS ≥ 1, n = 4 for RMS ≥ 2, n ≤ 16 for RMS ≥ 3 (the
    series' tail at a peaked row decays like degree^-1/2; a moment-problem sandwich on the exact moments of w is the
    way past), ρ near 1 at RMS ≥ 2. The pool's shared-Gram stream at logit RMS > 0 is certified
    (`gram_softmax`: P476's reduction, P475's certificate; m ≤ 16, chain widths 4..64, ≤ 3 widths, RMS ≤ 4); open:
    the overlap's two channel halves (C4); the loss gradient's target mean through activations and the pool (needs
    the input covariance's second moment there; lerp's and sink_softmax's `population_gradient` still read the
    isotropic sigma_J^2 linearisation, not `Population`; findings 2026-12-13); W_z's coupled gradient's entry kurtosis
    (6.0-6.7: about 10 points of Adam's W_z 1.09-1.14; the rest open, inside an inherited 12 % allowance). Sinkhorn's first step is certified (`sinkhorn_moments`, P474) only at n = 4,
    T ≥ 20, eps ≤ 1e-6, logit RMS ≤ 0.05; copied streams' column defect is an absolute bound read as a zero step under
    sub-damping degree ≥ 1 (`sinkhorn_defect`, refereed). Open: other n, larger RMS, both procedures' accept decisions
    in the verified core (`sinkhorn_defect` is Python arb). Open: score RMS > 48
    (refused); top-k `Visibility.mask` → hypergeometric weights. `offset`'s E|x + c| off a Gaussian law is a triangle / Jensen enclosure read at its
    midpoint within `ENCLOSURE_TOLERANCE`, refused wider (tanh + 0.05, shifted sigmoid sums).
    (b) `DRAWN_STEP` (one seeded gradient and its SVD for Muon, polar, Shampoo, SOAP, row / column steps, sign
    agreement; also #235's routed draw): free-probability deterministic equivalents (Marchenko–Pastur, Silverstein).
    (c) Scalar constants: the derivative maps of activations without a closed kernel read `act_corr_bound` through
    `Program.derivative` (certified; a jump in a derivative program refuses); `gamma_root` 7 % high (exact via the
    Laplace transform); `block_fractions` (powers of Φ).
    (d) Lag lift: unresolved tangencies refuse; a tied exponent can leave the meeting's constant undetermined; the
    lifted-crossing rank decision (`lag_enclosure`, read by `RankReading.crossovers_at`) is Python: port to the core.
    (e) Exact nulls in `validate.py` (occupancy, sign-flip); gate laws (Imhof, Fieller) with the #241 demo lead.
    (f) #280's latent RQMC is deleted: a gated normalisation statistic refuses the first step until the exact
    conditional expectation given the common draw is derived. (h) Certified activation
    moments (`gauss_quad`, `Core/Gauss.lean`) cover activations with an `Activation.program`; open: programs for sin,
    softplus, sqrt, bounded_decay, exp (exp(affine) needs a growth bound the core lacks); univariate Mehler /
    Parseval / Stein proved (`correlation_mem_enclosure`); premises: the M_j and He_k programs denote their
    quantities, each activation's program is C^j with polynomially bounded derivatives; cited: bounded_decay's M_1
    (derivative kink) and the softmax rows' multivariate Mehler / Parseval; `act_corr` refuses where
    `act_corr_bound` is wider than `MOMENT_TOLERANCE` of h or 1 - h; the Mehler tails read the Parseval totals
    M_0..M_3 (`mehler_tail`), so tanh (r = 1) and silu, gelu_tanh, sigmoid (r = 2) certify their derivative maps at
    rho = 0.9, 0.99; tanh at r = 10, rho = 0.9 still refuses (4.5e-3 wide: degree 20 is the core's limit).
    (i) Two loss inputs' population parts overlap on a shared trunk (both ~ sigma_J^2 h / R along the same h), read as
    negligible (`SUMMED_LOSS_COTANGENTS`): derive the overlap once Linear applies its population part (cl-pool-p476).
    (j) The readout's sign gain reads a summed one-hot cotangent's row scale from moments: 1.32x high at V = 64, K = 8
    (findings 2026-12-13 'A row-count reading of the readout's sign gain waits on Linear's population part'). The
    row-count reading is on branch `cl-onehot-rows`; it moves norm_stack_vocab4's pinned head miss 0.665 -> 0.396, so it
    waits on a Linear population part beyond Gaussian chains (`Population`).
    Cost (2026-12-12): the core's `quad` takes an interval of r (`expectRat_sound`), so float-noise r shares one
    request (`rms_range`); `quad_table.json` holds the core's replies at the gate set's cells, read under the quad
    sources' digest. Gate set (36 files): quad 70 s of 6.9 ks test-seconds, 1.0 % (was 7.0 ks of 13.8 ks), the rest planted faults' fresh r.
  - **O19 Duration law off the matched horizon.** √B holds inside its regime; the lr's D power is an asserted γ_D
    (P135, findings 2026-11-19), undetermined without it. Measured local γ_D drifts (−0.37 → −0.11), so an assertion
    holds over a short range only. Next: B's §6 measurable (G^T H G / |G|² along tuned runs) to separate the two
    γ_D branches, and a duration law for decay-to-zero schedules (outside D^[−1, 0]).
  - **O18 Coherent position_reduce in Lean.** Its aligned branch (`initCoherent`) has no kind-soundness theorem.
  - **O20 Init moments along fixed axes.** The unit gauge refuses DeepSeek (`tests/known_misses.py`, 'unit gauge
    refusals'): `predict` carries (RMS, ρ), not second moments along a fixed axis. A read of exact copies is
    y = s (Σ_i w_i) x, E y² = s² E[(Σ w)²] E x² (w reads x through a fresh map), but the reads after a
    `hyper_residual` see x 1 + post ⊗ F and the indexer's head sums relu of a shared key: a copy rule alone unblocks
    nothing. Route: carry `along.Along` through `predict`, as `mix.mixed_stream` does for first steps.
  - **O21 The replica's lr misses along width (findings 2026-12-01).** alpha_post's lr n^0 is right under stated
    premises (fixed horizon, m trained to Theta(1) without cancellation, alpha's cumulative movement Theta(t lr), its
    steps sign-coherent): a 30-step run keeps the shipped cumulative alpha and u width-flat, lr x width^1/2 grows them
    +0.47 .. +0.58 and +0.24 .. +0.43. Open:
    (a) the first-step check compares a gate use's step-one change with trained-scale exponents; compare it term by
    term with step-one exponents (m_0 dalpha at -1/2; its fault lr x width^-1/2) and register the cumulative
    multi-step check (fault lr x width^1/2); (b) PR #501's base_res and enc_collapse rows: derive the mixing logits'
    gradient from the doubly centred cotangent <dg_k, D_j> and the collapse read's from <g_y, D_k> (measured base_res
    -1.35 .. -1.64, fn.weight -0.97 .. -1.04, against the engine's width-flat L^-1), the copy spreads at the gates'
    init spread (n^-1/2); three MoE rows' float32 rounding share (26 .. 48% at alpha0 = 0.01, the executed
    cotangent's) is a precision floor;
    (c) the decoder router's n^-0.43 is its own step before its sign meeting plus W0 dx (n^-1/2, no lr in it): no
    refutation, but the own step misses the declared P_eff by 2.6-8.9 SE (findings 2026-12-02). Next: land the reading
    that floors such a row at its dropped term where its own row is decided and two-sided (branch
    `claude/softmax-router-width-slope-bi8zak-floor`): it derives the hand-listed `HEAD_CHANGE` deviations, so those
    listings and the tests pinning the rows two-sided go with it. Open: W0 dx's base amplitude, so its crossover (~12x
    the base for dec.0, a rough extrapolation); the router's P_eff (a lookup's token-collision count, 85.6 against the
    declared 128, fits post hoc but is not established after attention; task b7785f41); dec.0's own reading is
    `Unsettled`; (d) alpha_pre's cells: undiagnosed.
    Every sign read's P_eff is now declared (`finite_width.counted`); the dense meetings sit at 0.78-6.25x the base
    width, so the miss rows are measured across them until widths past 6.25x (ratios 8, 16, 32) fit the 16 GB VM
    (lead v41-conformance-cost): the release gate fails on each listed cell, "coverage lost", until then. Kimi K3's
    gate (reduced replica, 8 seeds) lists no miss, but 53 of its 60 parameter tests fail the same way (coverage
    lost): 394 rows rested on its pseudo-queries' meetings, now placed at most 6.27x (O31; the reads' own rows stay
    undetermined), 6 on the dense meetings (6.25x): both inside the 8x .. 32x sweep, whose run is owed (findings
    2026-12-01).
  - **O31 A depth read's P_eff: its premise unchecked, no lower end (2026-12-01).** Derived: 1 <= P_eff <= uses x
    (sources - 1) on the rows behind its one normaliser, in the conditional Gaussian sign model, at the build its
    counts were read at (findings 2026-12-01). Open: (a) `ISOTROPIC_ACTION_COTANGENTS` (the cotangent's direction in
    the action's range isotropic given the action) is stated, not checked on the user's module; (b) a lower end above
    1 needs the keys' and cotangents' kernels across uses (R6), so no build is before the meeting; (c) a joint law
    for a depth-tied query, several readers and the read's own row; (d) the finite-N term's coefficient; (e) past
    step one.
  - **O22 First-step change after a zero-init branch (archfuzz, owner: PR 489's lead).** A readout's first change
    reads its input at init (n^-1/2), not the grown branch's n^0 (measured -0.24); no first-step change reading is
    derived (`TRANSIENT_PROPAGATION` orders are not bounds). Strict xfail on the row (`test_conformance.py`).
  - **O23 Crossovers between a change rule's alternatives (archfuzz, owner: PR 489's lead).** The ReLU MLP fixture's
    up / down first-step changes measure -0.4 against 0: own-update and propagated terms cross at fixed counts near
    10-60x the base width; no constant is derived. Strict xfails on the two rows (`test_archfuzz_fixtures.py`).
  - **O25 Floored divisors past their crossover (CTO, 2026-11-24).** The rule reads the branch its base moment
    selects; past its crossover coefficients are undetermined (`Rule.past_crossover`, the limit a diagnostic). The
    limit row in the LP moved the moment its branch was chosen from (`readout_into_stack` diverged). Next:
    self-consistent piecewise selection (solve per branch with its condition as a constraint, keep the consistent
    solution), then the eps-dominated Lean theorems for the norm's forward, change, backward and gain gradient.
    Consequence: a traced AttnRes (`test_frontend_traces_block_attnres_along_width_and_depth`) gets no groups off
    its base depth, its norms' crossovers along depth underived (unit base reading).
    Also (train v51): crossovers are located at the representative layer's forward, while an earliest-layer
    row (`solve.earliest_layer`, O24) is read at its own; derive the floored divisors' branch there too.
  - **O26 A floored norm's lower-side base value (CTO, 2026-11-24/25).** Done: base values through copies, regroups,
    streams and sums with a centred write, gated reads (`Mix.base_value`), an mHC stream under an exactly doubly
    stochastic mixing or a checked logit bound for the executed Sinkhorn, started from copies or another premised
    stream's output (`stream.spread_bounded`), and the compressor pool under a checked logit scale
    (claims.POOLED_BASE_LOWER); every DeepSeek-V4.1 norm is located given its premises (findings 2026-12-02). A release run
    reads them on its own first forwards at init, each value as the forward uses it (every op reading its storage or
    a copy of it; step 0's windows, wrapper, autocast, executors), and refuses its first step without them; a base
    value's premise also needs the base build's run and the reference build's (same source;
    `experiments/release/premises.py`), registered as the sweep's `premises` phase (`sweep.premise_runs`), launched
    before the runs needing them: no premise is shown past those windows or init.
    Open: (b) a norm's lower side from an input bounded below (Cauchy-Schwarz: E m / (m + eps) >= 1 / (kappa + eps / E
    m), kappa >= E m^2 / (E m)^2 propagated per producer: a fresh Gaussian layer multiplies it by 1 + 2 / n), which
    retires `upstream floored rows above eps`; (c) an `init="zero"` override of `derive_for` zeroes a parameter at
    execution without `Param.zero_init`, so `sign_symmetric_draw` and `Linear.base_value` read it as a draw (break-it on
    #548: base 1.0 EXACT, executed 0); the pool's premise check catches it there, nothing does elsewhere; (d) base
    values read init constants at their CLT or unit value (`Linear`, `Norm`, `Gain`), while a traced module executes its
    own and a unit gauge the CLT gain: make the base values read the recorded init `GraphModel` executes before placing
    locations from them (findings 2026-12-01). Every executor starts a traced constant as that constant since 2026-12-14
    (`Param.init_constant`; it had run V4.1's 0.01 gate gains at 1, a constant bias as a draw); a kept module table
    ("rescaled") still runs as a draw at the base gain.
  - **O28 Cap copy deviations at the trained scale (#509, 2026-11-27).** |x_b - x_bar| <= 2 max_b |x_b|, but no
    deviation is capped: an over-stated deviation row (the change rule's aligned sums on an init part, a shared update's
    whole action on a non-linear op) can exceed its tensor's scale and make a derivation falsely infeasible. Route: the
    LP's exact minimum (`_LPContext.minimum`, one stability case split per deviation tensor, most proved away by
    `saturate`'s rows), then the evaluation's `mono_min`, together. Witness (2026-12-11): two copies of a dense
    width-N input, a zero-init copy-indexed bias B, a shared linear W (sigma[W] = -1/2) under Adam with independent
    changes: the copy row's transpose-coherent gain forces mu[B] <= -1/2; capping W's total deviation admits
    mu[B] = 0. Blocker: the cap bounds the total centred value, not its separately propagated init and trained parts
    (`copies.py` reads them by different rules; a feature softmax consumer re-reads the raw change), and `saturate`
    substitutes prior forward scales without a dominance proof: needs a transport rule for a capped total.
  - **O30 A sharp softmax's change factor (2026-12-01).** Under the logits' own step it agrees along the width and the mixed ray
    with a conditional model (`tests/softmax_change_audit.py`) whose cotangent is independent of p; a cross-entropy readout
    R p breaks that (a `value` objective linear in R p would not). Derive the cotangent's dependence on p and the
    propagated part (the logits' input changing); until then `joint_router`'s width-alone change keeps its bound, the mixed ray
    is undetermined, and Adam's whole-step gap (-0.49 against -0.33) is unexplained. Joint rays elsewhere (O29 done,
    682091aa05): two independent derivations agree a normaliser's local rule holds on any ray (one inverse count of
    the centred logit change); what can fail is summing whole-step powers across axes. Decide attention, sink, pool,
    depth_read and sinkhorn from their premises; recover an exact reading on admitted oblique rays through a skipped
    diagonal (now refused); the ray-domain check and its closure are Python: port to the core.
  - **O32 Exact premise export (#571, 2026-12-03).** `Rule.assumes` carries the premises of the rows its rule reads
    (`solve._premises_by_rule`: `rests_on` at the training gradient scale over its uses' rows and gradient row, plus
    the premises on the change rows it crosses; a premise sits on the rows whose rules log it,
    `claims.core.regimes_read`). Extra premises are sound, a missing one a bug. Known over-carries (sound, imprecise;
    `tests/test_primitives.py` `OVER_CARRIES`, which fails when one goes):
    - kink flag: no init law crosses a zero-init summand (position table), so `onset._singular_kinks` states
      `INIT_KINK_DENSITY` on every param.
    - eps edge: a step sized by eps alone reads its gradient's premises; only a shrinking change, a Θ claim's lower
      side. The attention and contraction gradient regimes reach the value path and the parameters after attention.
    - change-row crossing: a rule reads every premise on a change row it crosses, its own term's or not (V reads R's
      tested-use premise). Next: change rules log their regimes per operand term.
    - routed closure: routed sign coherence reaches the router and the readout R (and B at a fixed member fan-out).
    - gradient-row logs (b242e7f327): at training scale `rests_on` lets each gradient row read its consumers' input
      changes, so a regime logged on a carrier's gradient row reaches every parameter whose gradient or change reads
      that carrier's step (readouts, parallel branches). Whether those reads depend on it at leading order is not
      derived: sound, possibly imprecise.
    - an op premise no rule logs sits on all its op's rows, stated (`BROAD_PREMISE_EXPORT`): most attention, softmax,
      contraction and norm premises; 25 of the 27 grid golden shards state it. Recorded: batch statistics on the
      norms' downstream readers, a linear's forward premises on the embedding upstream. Next: log them per row.
    `upstream_stated` premises go by their own reach, outside the closure.
  - **O40 Exact fixed point of cycling built shares (2026-12-18).** `moe_block(shared_act=None, fixed_top=True,
    layers=2)`, Adam / nGPT: the held run's shares cycle (gate <-> router, period 3) and are read at the whole change
    built, stated. Routers fixed, the gate/up shares map per ray as min((rho_n - rho_g)/2 - x, -x, 0), fixed point
    min(1, granularity^-1/4 n^1/4); a joint one is open. Search: per cone region where every share is one power law,
    measure the affine map by perturbing each use (one evaluation each), solve x = A x + b in rationals, accept only on
    exact re-evaluation; else today's read ("none found"). Then grid the graph (findings_log 2026-12-18).
  - Folded into running items: the MoE atlas budget (`PARAMETRIC_REGION_BUDGET`) into O2; the init→trained onset
    ("attainment step undetermined", 125 lists, 33 on a rule's own reading; next, the built fraction and a derived
    attainment step for SGD, P59) and the delta-rule rank hypothesis into O5.
- **Paused (breadth):** frontier primitives beyond the demo mixers, P0.6, theory moonshots not on R1–R3.

## Now: the library path and the release

- **Stock optimizers still refused (`stock_reading.REFUSED`).** Adamax a running-max step-bound claim and estimator
  (and its window-max log factor under slow memory); Adafactor its t^-0.8 beta2 clock, rho_t = min(lr, t^-1/2) (a
  crossing at t = lr^-2) and eps1 as a floor; ASGD (`lambd`) its crossing schedule; RMSprop's momentum a filter after a
  normaliser (no calculus piece: the duration rule and the TP limit read the gradient's filter), `centered` an
  SNR-sized step. Muon's `ShapeScaled` on a table stored (fan-in, fan-out) is refused: derive the stored side.
  RAdam's steps 2 to ~5 (lr m_hat, degree 1) are read as the steady step (stated): read them through the onset
  recurrence. Adagrad's and RMSprop's duration rules need a declared stationary response; Adagrad's hybrid class
  renders a beta2 clock it holds no setting for and rests on `HYBRID_LIMIT`'s constant rate (its rate is 1 / s).
  bf16 Muon: `capture._capture`'s diffuse branch still offers rule C to a step leaving the row space.
  LAMB / LARS: derive the trust ratio's batch scaling (AutoP, PR #760: LAMB lr ~ B, LARS lr ~ sqrt(B)).
  `validate`'s zero-state abstention (1 - beta1 scaling along batch / duration) also fires on dampened SGD, whose first
  tap is exactly G: condition it on the first step depending on the zero state.
  amsgrad's `RUN_MAX_SECOND_MOMENT` could be decided by `onset.peak_gradients` (a step g / g_peak) instead of stated.
- **Mapped-parameter term.** `reads.py:70` puts `_` on the certificate's value wire for a mapped Param, which `NetsorTermCompile` refuses as "a buffer leaf" (conservative, misnamed: the wire should encode a mapped parameter); `Param.differential` is the derivative at init (step 1 only); the `value_mapped` predicates in init / writes / bounds / rescaling / affine_lineage / queries / `laws.whole` could read the term.
- **Core claim lists (O34 review).** `branchClaims` drops `.helper` reads in decided branch conditions (latent: nothing enforces no gain helper there). Mechanise `Replayed.used`: `evalProv` + `usedExpr_covers`, so `matching`'s credit lemma discharges "the row's claims list holds every claim its check relies on". `usedExpr .require` drops the bound's claims under an absent sum/sub (no generated bound reads one today). Plant `_require_unstated`: match only the dropped premise on `require` rows, and its clean case should assert certified verdicts. `test_a_covered_ops_non_lazy_row_needs_no_member_premise`: tie the justified row to W_in.
- **Product moment alternative (cert-separation review).** Where the core does not show `independent product factors` the engine reads `monomial_exponent` under the monomial premises, but the checker replays `mul_forward` on the independence premise; `Generated.momentAlternatives` covers only `add_forward` (Theta, `Proofs/Core/Alternative.lean`). Add the product row, with its Theta lemma, once its replay reads the monomial claim.
- **Counterfactual premise reach (readout-norm review).** `onset._raise_bears` (a premise reaches p iff p's readings differ without it) is one shadow run for one premise group: make it a shared rule or fold it away. W_out in copy-sum `readout_norm` lists 'attained change not cancelled' twice (the derivation's and the raised corner's): merge same-named statements.
- **Routed experts' late sqrt(v) along N (findings 2026-11-30).** It falls faster than N^-1/2 late in training
  (eps / sqrt(v) ~ N^0.42 for w_up), with the unrouted embedding drifting too. Separate the N-dependent trajectory
  (per-token sigma) and a within-sequence centred covariance of the selected tokens from the exposure law, e.g.
  at matched loss and with sequences shuffled across steps.
- **Release gate 2.1's step-conformance executor.** Record each read's change across updates 1/8/16/32 themselves
  (not cumulative from init) of the W configuration on both release models with real batches, its sweep phase,
  collect's reading, and #418's finite-size prediction validated there at ±⅛ with both controls (PROTOCOL "Gate 2.1,
  step conformance"). Until then gate 2.1's pending input (`gates.GATES`) holds it at MISSING and `advance.sh` launches nothing.
- **Checker follow-ups (findings 2026-11-24).** hyper_residual's depth `grad` rows (−1.71 to −1.73) still pool block
  0, a tensor null no derivation gives. A varying-copy row's mean-square reading runs above its level: 1.05-1.4x at
  0.001 on the few-entry law, 1.65x (1.9x at 1.25e-4) under a shared seed scale of log-sd 1 at 48 seeds; measure that
  spread on the depth rows. `seeds_needed` holds Kish's share fixed in n, though it falls with n under a seed scale.
- **Float decisions not yet certified (findings 2026-11-24 'Float edge cases decided coefficients, crossovers and LP
  verdicts on master').** Certify `calculus._lifted_crossings` and `precision.rounding.crossings`; build use structures exactly so
  `USE_TRACE_ROUNDING` goes; round unit-gauge factors once; an exact simplex for the LP's undecided cases.
- **Totality classifier, latent holes (#243 review; no shipped claim hits them).** An alias in an equation's codomain
  is not unfolded; `indexBinder` runs before the proof-carrying tests (a function into `Fin m` skips them); library
  classes such as `[Unique (Fin n)]` read as domains; an unused compound binder (`Fin n × ℝ`) is not an index.
- **TP soundness, #233 remerge break-it (pre-existing on master).** (a) Adam on an explicit parameter steps only the
  gradient's lead order (`AdamEntrywise.explicit_step`): an entry led by a lower order or a floor reads a 0 step, not
  O(lr) (a silent wrong value; no graph known to reach it). (b) `_summed_map`'s floor drops its support (`_sum_floor`
  never applies the map): a concat part's decided gradient is refused for another part's floor (too broad).
- **Normaliser tail over batch / position statistics.** `norm._tail_guard` derives vanishing orders over feature
  entries only, so a statistic over batch or position slots refuses its gradient. Derive the order as the rank of
  the slots' input law (a linear map of d data features: at most d, less what centring removes).
- **SGD's normaliser-tail threshold is too broad.** `norm._tail_guard` refuses at order ≤ 8 whenever any group's step
  is linear, also for gradients read once (order > 4 suffices) or feeding only Adam groups (findings 2026-11-18).
- **TP: an unrecorded layout's `axis_links` raises out of `tp/spaces.py:index_spaces`** as a bug, not a refusal
  (pre-existing; TP-gaps review).
- **Loss objective lemma (external review, 2026-11-24).** The backward sweep seeds `objectives.seed` (feature count
  under a mean, position count under a sum); prove that seed, tied to `_backward_sweep`, and give
  `absint_step_sound`'s `hU` the premise.
- **A traced objective summing growing entries is infeasible** (`Infeasible: ... sum is O(1) at init`): the stability
  rows hold the loss value itself to Theta(1), though only its gradient trains. Declared outside it derives.
- **First-step constants of a traced objective (law "value") refuse.** Compose its cotangent and curvature through its
  own ops (square + mean: MSE's); the exponents already read them. Cross-entropy over growing classes keeps
  `UNIT_LOSS_GRADIENT` stated (RMS classes^-1/2): derive its seed from the law.
- **Use-sum premise: derive where it is stated (#160 review).** Its executed oracle covers one scan graph and divides by
  input features (blind to broadcast copies): run it zoo-wide on the parameter's own dims. `USE_COUNTS` is hand-written:
  compare against the derivation. Over-statements follow unrecorded layouts (`transformer` states it on `W_o0`, not
  `W_q0`, at fixed positions): record layouts through contract / softmax / attend. No test covers the `within` exclusion.
- **27 Release gate 1a.1.** Both release models must pass on their merits before JUPITER. → `research/release_gate.md`
  - Llama (task 125): design 1 × 32 positions, vocabulary 64, certified before any seed; a row passes only with its
    decay n^-0.3 excluded (`coord.decay_exclusion`), over registered looks. → PROTOCOL change log 2026-11-11 (design).
    Two decay bounds per row (`coord.decay_contrast`, Lean `decay_contrast_null`): the open side holds every law moved
    past its derived end ratio by n^∓δ, δ ≥ 0.3, in or out of K's box; the closed side every law of K moved past K's
    extreme end ratio (`coord.family_end_ratio`); the planner sizes on both (change log 2026-11-13). Open, in order:
    (1) Blocking before any gate seed: calibrate both decay bounds' levels at 1 × 32's measured per-seed
    distribution (`assumptions.GAUSSIAN_GATE_SEEDS`: few uses inflate them). (2) The selector pilot, then
    `coord.LOOKS` (pending: `--gate` refuses the model). (3) The decay exclusion is implied in coverage by the bound for a lowering
    family: drop it, with its certificate and planner term, once the bound's power is measured (it costs seeds).
    (4) `design.certificate` separates K from d⊙K, the float screen reads the outer wedge K⁺ ⊇ d⊙K: certify against
    K⁺ (power only).
  - The registered Stage 1a smoke DeepSeek engine run (width 128 over its trace's 64) is refused since #427: embed's
    rules rest on kv_norm / c_norm / kv_global_norm above eps at an underived crossover (`require_branch`); the tiny
    widths (256 / 512 over 128) likely too (found by the dry run, 2026-11-29).
  - DeepSeek is not release-ready: 273 conformance clusters (task 38, P0.10.2); its coord run stops at SP
    (`solve.Unsettled`, task 102: a derived divergence, no depth-uniform SP exponent; a fixed-depth exponent needs the
    causal unroll, findings 2026-11-19); its decoder stream cannot be shown free of a slow decay; its gate, checks and
    selector pilot are refused while its SP arm's evaluation is (`design.refusal`; diagnostics run beside it); the experts' and hc's
    splits do not move with uses, so one reaching a gated row at or above width 128 refuses its design (1 × 32,
    vocabulary 64; its derived arms' certificate not re-checked since task 125's merge); its module_conformance needs
    more than 15 GB. P37's Gram restriction (Lemma 13,
    implied by PATH_MIX) would shrink K further (an SDP per β), not implemented.
  - Power gap on multi-reach rows: PATH_MIX's products widen the null wedge (slope section −3.00 to +0.031 at five
    reaches of llama's stream change, vs (−0.0017, 0) at one) and held the decayed means at the old design (8 × 128
    uses); task 125's design puts every reaching crossover below width 128 and certifies d⊙K ∩ K = {0} per row
    (`design.certificate`), so the gap is the decay test's seeds, not its null. A 136.7 s `polar_support` run certified
    no departure at numerical D² 6476 vs threshold 11.39. Path composition (task 126) does not close it at width 128
    (every mixed-reach pair non-additive, `tests/test_stream_reaches_compose.py`); the width trend (~n^-0.4) is open. Certificate exhaustion is inside the level since the
    screen reads a certified outer wedge (change log 2026-11-11, outer wedge); it costs power only (four tied reaches
    of integer exponents: a row at exact T± 108, threshold 5.1, undetermined). Both readings are ad hoc runs (no
    script) on the old per-draw certificate; re-check on `coord.family_slopes` (change log 2026-11-15).
  - Gate 2.1 (PROTOCOL "Gate 2.1, size and power"): registered looks at 24 / 34 / 48 / 68 / 96 compared seeds, look k
    spending 2^-(k+1) of each share (task 125, 2026-11-11); local C⁰ estimand and a joint t across widths (task 104). Open,
    P50 (`results/pro_prompts/`): an interpolant with C⁰ locality and the
    not-a-knot spline's accuracy (the double well and the toy's widths 64 / 128 read 1.5–3× worse); the best exact cut
    at a masked grid end (signs need k + m); a test within 1 + o(1) of the delta-method oracle. The joint t is conservative
    at a dropped end and at a knot (a box bounds both terms / pieces; split the box there: power only). P38's joint sign-flip
    refinement gains nothing here (p38_checks). It tests the interpolant's argmin drift, the true argmin's only up to
    unbounded interpolation errors; the toy optimum drift's open items (findings 2026-11-07).
    `hf_transfer` / `hdit_transfer` / HDiT JUPITER: no drift decision (never PASS; fail only when undetermined) until a
    registered design runs compared seeds on seed 1's whole window at a count with power (their change logs
    2026-11-08). Gate 1a.1: PATH_MIX's path count N would shrink K by 1 − 1/N if stated
    for multi-claim rows.
  - Gate levels in Lean (task 107, on task 104's gates): proved given the Gaussian laws (`assumptions.GAUSSIAN_GATE_SEEDS`
    / `GAUSSIAN_DRIFT_SEEDS`, hypotheses). Open: `polar_support`'s, `exact_hotelling`'s,
    `experiments.quantiles`' and the t cuts' interval bounds are Python only; `law_fit` floats the drops' gaps.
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
- **Init-noise deviation along a shrinking loss count** (findings 2026-11-17). Parameter gradients merged into a
  shrinking count are bounded at init (findings 2026-12-24). Left: parameters outside `solve.merged_counts` that carry the
  noise (a bias after the pool), and deriving the offset from the per-loss-position gradient's common part.
- **Validator eps degree** (findings 2026-11-25). The validator executes BASE_EPS/T for every optimizer; a degree-2 eps
  (Adafactor, Kronecker) should use BASE_EPS^degree.
- **Fixed position counts in crossovers** (findings 2026-11-25). A pool over P independent positions reads its init at
  P^-1/2 and a coherent change at P^0; no row carries P, so a W0 dx term it lifts above dW x is not seen as a crossover
  (#464's Muon GLU fixture, delta up).
- **Init gradient reading** (findings 2026-11-25). The init gradient reading reads zero-init parameters at grown size;
  onset step-1 grads are not yet a sound two-sided reference (hyper_residual): #464's ReLU fixture's param down.weight
  stays open (−1.49 measured, −3/2 at step 1, −1 compared).
- **Attnres depth-read query at init** (findings 2026-11-25). Its zero-init query's own forward row is skipped in
  conformance: `init_forward` and `Derivation.forward` give L^-1, measured L^-1/2 (depth_push / depth_stack).
- **Theory-fuzzer follow-ups.** → `research/theory_fuzzer.md` "Open after task 77"; then validator V2 (V3, V5 fixed
  and V4 open in task 81). Fuzzer calibration: at 36fae2e the bands re-select as stored on the gate's own code
  (0.16; the 0.49 / 0.54 of findings 2026-11-22 do not reproduce); with crossover ranges and null runs, (0.09, 0.09)
  and 0.14 (findings 2026-11-24).
  - the fuzzer skips exp's sub-Gaussian branch (a tanh precedes every on-range activation) until the gate reads its
    crossover.
  - candidate: seed 30 after task 80's registry change (sin and gelu blocks, a probe on the detached trunk), delta
    `W_probe_out` −0.33 ± 0.09 vs 0 under Adam / width (band 0.18); not shrunk.
- **Architecture fuzzer (`experiments/archfuzz`).** Random plain-PyTorch modules through the library path, refereed
  per optimizer; equivalent rewrites must get equal rules. Confirmed buckets: 14 fixtures
  (`experiments/archfuzz/fixtures.py`); findings 2026-11-25.
  - Each fixture lands as a passing test with its fix: 64ef9156 (post-norm and normalised-stream stacks along depth),
    1976ea9b (attention scores, GLU, zero first steps, the MHA KeyError, MHA / fused qkv rules); 3a058f61's five
    are fixed but for O22 and O23 (findings 2026-11-25 "Fuzzer buckets").
  - A Linear as a kernel-1 Conv1d drops the "dense gradient support" assumptions from its stated list.
  - An lr referee (validate lead): the planted-lr control (`null.plant`) fires 7 / 19 at ±½; plug it in when it lands.
  - Switch `gate.measure` to `validate.verify` when #426 lands.
  - No referee for SOAP / Shampoo (use counts refused), MoE dispatch, a hand-written RMS norm; heads, hidden and
    experts axes, and the own, step, decay, eps, damped and update rows, have no null (`gate.CALIBRATED_QUANTITIES`).
    Seed 76: its norm gain's depth gradient reads +0.25 +- 0.093 against 0 since #475, a possible engine miss first;
    no confirmation look is sized by the power rule to decide it (a strict xfail in `test_the_fixed_seed_subset_passes`). 30 unreplicated miss signatures stay candidates (`results/`, `shrink`).
  - ReLU MLP and GLU at a fixed hidden width: their first-step delta rows missed (-0.4 vs 0); the engine now refuses
    them along width alone (`OpenBranchConstants`, `tests/test_fuzz_open_misses.py`): re-read once that refusal lifts.
- **P0.10.3 Frontend reach.** The largest gap between "any architecture" and what traces today.
  → `research/library.md` "Reach roadmap" and "P0.10.3"
  - the metamorphic suite's open pairs (`tests/metamorphic_known.json`; findings 2026-11-23 "Metamorphic
    rewrites"): ops on the stream and between blocks, interleaved feature stacks, width + fixed fused
    rows, a concat slice straddling its parts;
  - in-stream maps (`stream_map`, findings 2026-11-23): a post-norm graph in the derivation grid and the execution
    golden; a map's own noise, second inputs and copy deviations (refused); attainment of the maps' writes;
    `stream_map.TRANSPORT` beyond the no-write case (the write factor, the gains' spread, α < 1); the decay
    objective for a gain on a stream (shipped lr·wd constant; the per-step share and the init radius' equilibrium
    each break or change other rules, findings 2026-11-23); maps refused though bounded (adjacent normalisers, a
    rectifier's range); its two AbsInt obligations (`tools/absint_queue.py`);
  - data masks (runtime padding, packed documents): needs a visible-count law stated as an input;
  - MoE as libraries write it (grouped_mm, per-expert biases, capacity, stacked expert weights);
  - routing (DeepSeek-V3, GLM-4-MoE): group-limited selection (`n_group` > 1 with `topk_group` < `n_group`) has no
    route rule; a nonzero selection bias has no limit rule, and its own differences no margin rule (`selection
    bias`); a normaliser eps over a vanishing selected mass is refused; MLA's rotary on the shared single-head key
    traces as table products, not `rope`;
  - lint liveness stays `unchecked` for a bare `Graph` that loads buffers and for a buffer inside a repeated block;
  - norms over batch / group axes (BatchNorm / GroupNorm init, first step, TP limit, unit-scaling constants);
  - R1 leftovers (`research/library.md` "Reach roadmap" R1); R2 recurrences (scans, LSTM / GRU); R3 fused outputs,
    Perceiver, Mixer, U-ViT, loss inside the module, randomness in forward; width-dependent tables; liveness / lint
    reach; the task 68 rule suspects.
  - blind wave 7's open rule gaps (every refusal class: `results/blind/W7_findings/frontend.md` on `cl-blind-w7`,
    PR #450): token mixing (R20); expert-choice routing (R21); a data-dependent gather / scatter with a degree law
    (R18); a value-changing map of a spread-init parameter (R6, `A_log`); one-sided exp bounds, log as a floored
    activation, a per-head norm whose `NORMALISED.over` survives the head merge (R5); a batch-sum loss (R17); random
    draws in forward (R4).
    - R19: two-sided SOAP's spread / decay at a counted rank > 1 (refused; `rank='auto'` reads the same fixed count as
      `check_rank_one`, never the rank-one regime).
    - U: fused and separate qkv's choice at `sigma[inp.weight]` has a witness in S that is not exact (`exact_at`: probs
      lazy along it; reported provisional, strict xfail in `test_frontend_cases_undet.py`): the choice or S is too loose.
  - depth-tied parameters (shared across a stack's blocks; refused today): then restore the module path's step-0
    use-count skip for inputs coinciding at init (`roles.init_coincident`, as `validate.measure`'s).
  - Qwen3.8-Flash-Next, open (`tests/test_qwen_flash_next.py`, `papers/qwen38_flash_next.md` 9b): the released HF
    model refuses at the indexer's per-query Python loop, then at mRoPE's position ids (an ids `expand` to 4);
    n-gram stand-ins: the EOS reset (cummax), the signed square root (`clamp_min`), the dilated conv's layout;
    `avg_pool1d`; a Lean link for `act_exp_nonpositive_backward`'s lower half.
- **eps classes.** hyper_residual's `W_res`, `S_res`: derive the mixing's gradient (now only bounded above), then size their eps.
  softplus' backward (`act_softplus_backward`) is upper-only, so every parameter below a softplus has an undetermined
  damped row under Adam: prove its lower bound as `act_exp_nonpositive_backward`'s.
- **eps at a merged gradient's noise.** `solve.merged_counts` leaves every merged mean open (the pool's maps, bias and readout: one-sided). Derive the symmetry argument that proves one zero (a zero-sum local backward over the group, exchangeable slots from position-wise ops with no per-position table) to size eps at the noise. Also: `W_in` / `W_v` measure coherent yet are one-sided (lost power). Narrowing to each use's own P_eff does not work: `W_z` / `W_z2` have a fixed P_eff and measure the merged count's noise (+0.32, +0.38).
- **P0.10.2 Conformance on the user's module.** DeepSeek's misses fixed at their roots (task 38), not by gate changes.
  → `research/library.md` "P0.10.2"
  - Muon's unsplit-router refusal resolved by the selected-row bound sqrt(N / k) (`SELECTED_RMS`, findings 2026-11-19).
  - Router selected rows, open: a routed-output tensor's delta row now carries the selected reading while
    `validate` measures all its entries (measure the route's selected entries, or keep the row one-sided); the
    bound is unattained at isotropic init for P > min(fan_in, N) (no `NotMaximal` raised: record it from the rank
    reading); the grown backward (`per-block grown action`) keeps the spread reading.
  - Coverage (`coverage`, `validate.verify`, findings 2026-11-23), open: a trained-regime check (every cell is an init or
    first-step observation); known misses: vitmoe's own steps along
    depth (lead c412647d; a reconstruction conforms), the replica's width misses (O21); the GQA score change's
    small-width miss (zoo Llama); isolate the quantities left consistent (a masked init's effect on
    its use, eps against the statistic it is added to, decay at its equilibrium radius); a zero-init class's decay (a
    second-step check); `verify` does not run the `UserModule` assumption checks; refused: a declared SOAP spread,
    nGPT's plain-torch trace.
  - Archfuzz depth / stream (findings 2026-11-25), open:
    - a stream map whose scale differs from its start's (undetermined now);
    - gradient rows behind a zero-init weight's grown backward read at step 0 against the steady reading
      (`onset.orders` step 0);
    - an unshrunk single-module candidate: seed 204 (Lion param row);
    - archfuzz seed 10: a block with a dropout and a post-norm layer is refused by the deeper-build graph
      check (output 0.012 off at depth 2; either part alone traces): likely the dropout draws' alignment, unverified.
  - lr detection (findings 2026-11-25), open: a ±¼ lr error is inside `SMALL_SIZES` (0.25), so it is not seen
    (0.04–0.21); the `update` row's null spread is near zero for sign-like steps, so a calibrated per-row allowance
    would see it. Strict xfails owned by the lr-conformance lead (diagnoses and the release Llama proxy's
    `FIRST_STEP_ALIGNMENT` reading: findings 2026-11-25): AdaMuon own rows; depth push / stack pooled reads;
    pool-compression pooled_bias; SOAP zoo c_proj / wo update (each scoped to its rows). Routed experts under Muon:
    first-step rows undetermined (routing-share count unverified from one step, even where the fans bind the rank).
    Grouped W_block's −0.31 own row is undetermined on an undecided `FIRST_STEP_ALIGNMENT` (~30 seeds needed).
    Tangent-step update rows are undetermined on `TANGENT_STEP` (its LMO share at a first step's rank-one gradient, ≈ n^-1/4 on the sphere, is not
    derived).
    Stiefel retraction stated (`SMALL_POLAR_RETRACTION`): derivable from the polar perturbation bound.
    `newton_schulz.polar` (Muon's exact polar, float32) runs LAPACK's full SVD, which fails or returns wrong factors on
    clustered nonzero spectra (MKL single-thread gesdd; the Stiefel retraction's cause); unseen on its rank-1..16 or
    Gaussian inputs, and the Stiefel Newton-Schulz cannot share its rank cut (zeroing sub-cut directions needs vectors).
    Refused on the release Llama proxy: Muon (fixed-beta stationary response), SOAP / Shampoo (`tok.weight` lag lift).
    The fuzz gates judge only their calibrated quantities (`experiments/fuzz/gate.QUANTITIES`); the archfuzz gate
    (#464) crashes on `validate.Finding` rows and its SOAP / Shampoo refusal count predates #426.
    `provenance.share_owners` walks plain consumers only, not a stream's accumulated change.
- **P0.10 Library open ends** (10.1 graph equals model, 10.6–10.10, the intro's KeyError and constant-init refusals;
  architecture lint, index-level liveness, gauge directions, Modula follow-ups).
  → `research/library.md`
  - Unit execution on the traced path (findings 2026-11-20), open: `GraphModel`'s `unit` flag is still separate from its
    rules' gauge (read it from `Rule.unit`); whether unit scaling should render eps per group (P152's factor E) is an
    experiment, not a rule yet; Llama's unit constants need init statistics for RoPE's fixed tables (`scale` refuses
    them).
- **First-step predictions (from the retired R2, 2026-12-01).** Engine-wide first-step reads and refusals.
  - Read at the mean, stated: a stream sum's row law (`NORM_STATISTIC_AT_MEAN`); `grouped_block` rms over-read.
  - Closed form only: sigmoid -> LayerNorm (eps 3 or .3) -> readout: the step constants over-state the readout 2.7x
    (Adam) / 7x (SGD) measured.
  - Refused: per-use factors that can cancel (`Stat.gated`, `noncancelling`: tanh, relu, linear gates; `parallel_block`'s
    kv copies, then its contract on value-conditioned keys), a mix's weights under an oblique radial share; at most two Gaussian entries below eps = E m; sigmoid stream mixing; sink attention over keys
    or values correlated across positions, a drawn sink; a feature concat of parts of unequal mean square, several
    signal parts' joint law along positions, a gradient profile through expand / mix / contract or into a weight shared by prefix
    coordinates of unequal profile.
  - mHC's latent quadrature converges at about the Monte Carlo rate (52 coordinates; 1024 draws per 3% SE): variance
    reduction, a bound on the conditioned statistic for cancelling factors (an ungated summand), the Gamma match given
    a common draw, the within-sequence excess read per use, the energy-coherence covariance of the per-draw
    function-space readings, and an executed control for `Stat.oblique` are open. A normalised read of several
    streams hands dx a lost direction W ŷ that no share carries, so a directed read after it refuses: `multi_stream`,
    `hyper`, scaled and near copies. Re-admitting them needs each gradient path's lost direction (a fixed-axes map of
    its stream) with its own covariance, through sums, products, copies, norms and mixes. A gradient carried by an
    op's eps alone (annihilated at eps = 0) is refused, a Sinkhorn's at 20 iterations too (eps 1e-3). Over-refused: a
    final whole norm over (n, d) in place of the gated collapse (`Stat.row`), nonzero-init gate biases.
  - "One source" is structural (a summed dim of exact extent 1): a dim of base size 1 without an exact extent takes
    the generic mix rule, which predicts nonzero read-gate gains the executed step annihilates.
  - Engine-wide, not mHC's: ln_f's first-step gain (`NORM_STATISTIC_AT_MEAN`) and small vocabularies (token
    collisions) miss the executed step (`tests/known_misses.py` "first-step misses": a plain norm stack, vocab 4 and 2;
    findings 2026-11-20). Diagnose; state or refuse token collisions (a vocabulary small against batch x seq: vocab
    4's SGD gains are 0.27-0.46x); measure the release models' first steps, so their misses can block the release.
  - `Concat.predict` weights feature parts alike against `concat_forward` (size-weighted).
  - attend's gate (O2(b)), open: q / k from a fixed-size embedding with heads growing leave a ~0.05 CV floor (pinned by
    verdict only); a drawn v bias shared by growing heads (now gated) leaves W_q at 1.53× (Adam) / 1.95× (SGD) of the
    executed step, W_k matching (predates O2(b); probe on branch `cl-breakit-280-259`); a norm reading a fixed-size
    draw's tensor (`Stat.random_gram`, a shared bias or a bottleneck) reads its statistic at the mean over inits (CV
    0.53 → 0.55 at width 8 → 64; gains within budget); over-gates: a drawn k bias (softmax cancels it), a sigmoid → RMS-norm branch, Θ(1) deterministic logits (ALiBi, positional: RMS stands
    for noise), a value-preserving op between a softmax and its mix (`_uniform`), and every sum part downstream of a
    zero-init parameter (a default zero-init bias included: `init_growth` reads no scale there). A growing key count
    at Θ(1) scores is refused earlier, with no gate branch.
- **Pooled first steps (task 134).** Carry `function_space` templates across position extents. Extend the joint Gram
  law to other input and cotangent laws, bound the independent-reading errors and resolve `expected_l1`'s one-use kurtosis.
- **Attention query Gram.** Bound the random-score and readout-cotangent errors.
- **Solver certificates, open (task 117).** Held inits: built shares (90 of 104 stated grid models) and grown starts
  (4) derived at the held inits need a fixed-point certificate like `frozen_reads`; exchange rows (10) cut points no
  rescaling relates; no Lean atlas checker. Fixed point: enforced desiderata reading a held divisor (attn_plain
  indep), `readout_into_stack(final_norm=True)` exact only on the axes. Exchange: no Lean certificate.
- **Attainment step (onset `TRAINED_ALIGNMENT`, 130 models / 566 uses).** Not a solver statement. (i) Done: the interval
  recurrence (P448 Thm 1) with its premises, dropped boxes, history-max steps and falling-step caps as upper readings,
  `EPS_DAMPED_ONSET` as an allowlist (`solve.EpsReading.upper`). Open:
  - Allowlist: the T5 §3 cases its premises do not name (second-generation sources, R₀ row cells, isolated
    χ̄_k(t) = 0, data zeros); earliest-layer and placed-read readings stated without refining their attainment.
  - The transient referee's H7: mixed coherence states between the brackets (box them or state it).
  - Inputs: ε_norm at width-small staircase inputs (`NORM_EPS_NEGLIGIBLE`'s scope), ε-dominated ones as N2.
  - Boxes: forward rules', one in another stream feeding a divergence; init-order attainment past the rows.
  - Raised corners (`onset._lower_corners`): the gate is ids-only; a fixed dense input (Model D's h) keeps the init
    corner, sound but possibly over-read.
  - Readings: non-default `orders` readings' premises, sticky upper marks, the Lean corner read, max-plus form;
    `solve.forward_premises` still states the concat premises the derivation decided (#694's ``decided``).
  - The box read runs in the aligned bracket only (`_recurrence`'s ``low``); the unaligned one, which
    `peak_gradients` also reads, takes falling inputs at their upper order (time-calculus F6). No case found: boxing
    both brackets moves no derivation golden, no unaligned order on 5 normalised grid graphs, Models B-D or 18
    hand-scaled norm inputs. `solve._corners` enumerates 2^#free corners where the sign split needs 2^#mixed (F8).
  - Labels: `INIT_KINK_DENSITY` narrowed to singular laws, regime (a) / (b), `FALLING_STEP`'s C_m per filter pair;
    fuzz 34's first-block zero.
  - Staircase class (stage 1b): `BOX_CORNER_PEAK` reaches no coefficient (`onset.interval_params`, `staircase_feedback`).
    DeepSeek-V4.1 is in the class; ten of its coefficients (four hyper-connection fn weights, both collapses) keep it.
    `power_direction_bound`: Shampoo's boundary b1 = b2^e at e < 1/2 is bounded on paper and refused (prove it), and
    the refusal of b2^(1/2) <= b1 at e > 1/2 lacks an unboundedness proof against the smallest gradient.
  Next (P450
  §2, §5, refining P448 §8.4 / §8.5): (4) K_S, the set of good steps, in place of "aligned from step 2": the structural-zero pass on each
  sum's support per step and region. Width / position / batch mean sums under sign / Lion / Adam: k_S ≥ 3, never 2;
  scalar gates and logits: at the engine's ε ≍ σ (P452 regime (b)) sign and Adam have no atom at k = 2, 3 (Thm 4,
  Prop 4.4); Lion, and ε ≪ σ (regime (a)), keep Program G's atoms, where k = 3 can fail. (5) k_S = ∞ only with
  a certificate (T2 C1–C5, C6, C8, Lemma F, the tight-coefficient rule, W-copies, the Euler p = 0 identity, Prop M4);
  a zero jet or "no symmetry found" stays undetermined (the D2 Stein zero). Jets decide two-way only on 𝒟; a
  sign-type level-1 zero is never a certificate (Adam adds t log(1/t)). Negative controls: fuzz 25 / 34, the
  log-onset deficits, `tests/test_interval_upper.py`.
- **Generality audit 2 (task 88), wrong results and silent overreach.** Pool position counts, delta-rule memory,
  unchecked rank "full", BatchNorm SCALE, claims cited outside their domain; each has a strict
  xfail. → `research/generality_audit.md` "1.", "2."
  Open (A2-2): executed unit-RMS / Adam checks at their declared P_eff, and general Gaussian-spectrum coverage.
  `test_bounds_rank.py` checks raw/unconstrained Shampoo2 on equal coordinate singular directions with exact
  finite-damping correction and a rounding bound; this does not remove its flat-spectrum assumption.
  Open (O-1a): input scale and clock of second moments of other than the raw gradient's squares
  (`second_moment_statistics`: post-moment Q(G)^2, Shampoo / SOAP Grams), now undetermined in range and compounding;
  a rank-one lift across a damping-regime change (`bounds._damping_change`) is refused, not derived.
  Refused (r5): a nonzero rank-one lift where a parameter's executed uses (depth-tied layers included) are unrecorded;
  range event rates of block statistics and eps-floored v (`Stored.law`); a tied table's gradient and v along batch
  (lookup plus dense readout, no declared support, `sde.entrywise_batch_law`), which parameterize still renders: derive
  its support or refuse it in `parameter_schedules` too.
  Refused (r6): a first-step rank-one lift on an undeclared constraint, or on a tangent step whose rules do not read
  its LMO (`Transform.rules_read_lmo`); all running second-moment event rates until their temporal law and clock are
  derived (scale exponents remain stated).
  Open (gradient support): "full" (Linear, Bias, and the per-entry maps Norm, Gain, Lerp, nGPT Residual,
  SinkSoftmax, each an attribute allow-list) and a lookup's "columns" are per-op declarations that read no structural
  zeros, so every parameter they cover states `DENSE_GRADIENT_SUPPORT` (a Linear behind a concat with a zero part
  gets a gradient on its live columns only).
  Deriving it needs per-coordinate structural zeros of the inputs and of the downstream reads (`liveness` works per
  entry, but needs executable sizes and misses Gain's input constants). Pool, ShortConv, DepthRead and conv kernels
  declare none; a lookup beside a dense use (tied embedding / head) mixes two entry laws on the read columns.
- **Optimizer-calculus upgrade follow-ups (task 79).** Grades, α, clocks, fixed-β certificates and exact polar landed;
  open: formalise what the fixed-memory rules state (p16, fast-state diffusion limit, polar PD), quintic Muon under an
  isotropic law, mixed fixed/slow clocks, typed claims. P47 (task 114d): the coloured limit of a filter whose DC gain
  rides a run-clock tail (mixed-clock Lion, refused) and fixed memory's off-family ODE limit (6f) are not derived.
  → `research/optimizer_calculus.md` "Open (task 79)"; SCG items → `research/scg_batch.md` "Open (todo, 2026-11-05)"
- **The TP limit as the reference: leftovers.** The reference and the sweep are done (task 81); open: unfold and spatial maps on unrecorded
  layouts (e.g. a traced tensor unfold, which records none), all-padding max-pool windows, a max-pool tie through every kept order (`Series.prune` records no dropped order: refused), step-1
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
- **MoE granularity, open (task 132).** Goal 3, module conformance along g, is not done. The training-reading routed
  row (−0.46; −0.32 at a 10× router lr) is explained, not recorded (findings 2026-11-15, O9). The product's
  correlation ρ is derived at P = 1, P > 1 open (O9); on unnormalised routes the coefficients reading it (W_down's
  lr) are conservative, not maximal, where ρ k << 1.
- **Built shares in absolute sizes.** Carry each use's built size h in `Propagation` instead of its share: the use
  map max(a + c, b + h) has the finite fixed point c* = max(c0, b + beta0) for a stream led by its coherent built
  term, where shares have none, and `BuiltPart.share`'s subtraction goes (gpt-6-pro P65 section 4.2). With it, read a
  built part's own built part at min(h, d), the least monotone majorant of the same-share reading (section 5.1): the
  premise `provenance.NESTED_SHARE` is then not needed. Both change the rule language's `share` and its Lean.
- **Bounded built shares, executed.** Check `built shares bounded` through the shipped ops (`validate.measure` on
  jumping_stream raises KeyError 'stream' for a hand-written stream graph) and find a real graph just outside the guard
  (a no-threshold or non-monotone built stream) for a negative control.
- **Premises into export and codegen.** `coefficient_premises` carries the qualifying premises (`QUALIFYING_KINDS`)
  to every consumer; extend it to every stated premise on a coefficient (inits held on joint rays too; the nested-share
  premise on a factor owner reaches no export) and to `Traced.apply_multipliers` (owner: separate task).
- **Stream solves past the free-pass budget.** A stream whose exact solve outgrows a `free` block's budget (four times
  the cap, fitted to DeepSeek: a model needing more repeats the refit) still sweeps to the 200-sweep cap, unsettled. A
  verified limit of an observed geometric phase is no proof (`_creeping`: a fixed point, not the least); `swept`
  accepting an envelope whose one piece moves would be. The V4 damping case (one 3-core cloud thread, profiled): its
  Adam derivation ~2,600 s, now shared with the replica's own tests; `step_damping.damping` 586 s (98 exact solves
  over 33 distinct states: a memo would cut them).
- **P0.12 Engine and test speed.** The full suite at `-n 14` on one xlarge projects 7,068 s (8,876 s longest first;
  high-increase units now go out first, leftover-leaving units last; no synthetic replay case yet sees the
  grouping change a decision), 6,809 s without the memory budget (9,337 s before; the memory-bound tail swings by a few hundred s on small row changes; the 2026-12-12 run
  stopped at 1 h with 13 % of items done). The gap was retained memory: a worker keeps its units' leftovers (~1 GiB
  each by the end), so the high-increase units (formalization_map 11.3 GiB, typed_refusals, tp_primitives, core) only
  fit once others shut down. `Budgeted` now shuts down a worker whose leftover alone blocks the head of the queue
  (never the last one). Replacing it by a fresh worker ran no unit on the clones (the room went to the others during
  their collection) and cost 295 s; backfilling behind a blocked unit was inside the row noise; an order by increase,
  by increase x seconds or above a fair share only moved the tail. The rest is the wide units' memory-time at the end.
  Units whose item count
  changed in the 2026-12-12 merges keep their earlier seconds. Interim time rows until a complete reference run:
  unfinished units are their old row times that run's measured 2.76x; the corpus shards split the readers' 3 x 2,704 s setup by cold-run
  share, plus their old compare rows scaled the same way (that setup held the witness build and waits too, which the
  readers' rows now lack). Grouped-softmax conformance rows: master's times x the paired 1-thread ratio (0.46-0.48)
  of a carried build's canonical graphs (`validate._Carrier`). Rows above 1,200 s measured again (serial, loaded
  4-core box, 2026-12-13): feature_softmax 56 s, conformance_coverage 781 s, routing 859 s (no 430 s test): their
  rows are interim estimates, refreshed by the next reference run. Fixed: claims_positivity (`resolve_assumptions`
  re-read init provenance per check, 1,081 -> 917 s), replica refuted-premise (`_bases` memoised in the provenance
  scope, DeepSeek 2,968 -> 1,099 s). `test_damped[1/3]` stays: it calibrates the finite-size allowance on engine
  runs, which has no closed-form null.
  `_couplings` (30-60 % of each small derivation: the sampled fallback's ray solves, the atlas), HiGHS ~12-20 %.
  The replica width-coverage test stays slow: alpha_pre's own reading holds a continuous stream equation (96 keys,
  5 axes) whose envelope needs every cell (> 250k); its exact cell split is no longer the cost elsewhere.
  Scaling design (measured curves, cache, ranking): `docs/research/engine_speed.md`, "Derivation cost against
  distinct structure".
  Persistent derivation cache: closed (#652, −9% at the replayed hit rate) → findings.md, "A sound per-derive
  manifest cache does not pay in this suite".
  Release conformance (lead ae65z5): the checker's symbolic work is now under half of a DeepSeek-V4.1 axis; module
  measurement leads (depth 2.3 h of 3.0 h, width 3.5 h of 3.9 h: class probes, the fused-reference float64 checks,
  re-traces per build), then the embedding's own reading (~1-2 h: 300k-700k-cell arrangements, the experts axis's
  critical path). Next: a paired first-step seed design (fewer seeds, its band re-calibrated at the operating point),
  one trace per build size.
  Derivations 1.47x faster, byte-identical (2026-12-07); left: per-ray evaluations (`_couplings`, `_sampled_readers`;
  80 % of Kimi hyperp, no two rays' `Graph.along` copies equal: a cross-ray memo needs each rule's graph reads
  recorded), HiGHS (18 % of DeepSeek, cold by design), the replica trace (~10 s a shard, its graph does not pickle).
  → `research/engine_speed.md`
- **(C) Attention's score-scale floor, open part.** attend reads max(m^½, sd(z)·P^½) only where every op from one
  normed shared input to the average declares an exact carry (`Primitive.overlap_carry`, `overlap.overlap`; task 105).
  Only toy graphs certify: `attention_block` variants, the grid's attn_plain / attn_scaled / attn_norm_unit and the
  test builders; over a lookup P ~ max(1 / vocab, 1 / d), so their fixed vocabularies read P^½ = 1 (sd(z), not
  sd(z)·d^-½), and slotted ids or a norm executed over batch / positions refuse. Every zoo transformer, frontier replica and HF / timm / diffusers corpus model refuses (head-split
  reshapes, value biases, expand, streams, dropout, grouped maps), so their reads stay coherent and stated. Open: P not
  derived elsewhere stays an issue; below the crossover along seq the flat read over-estimates (strict xfail; -0.19 /
  -0.22; undetermined constant). β stays a data assumption; no constant from m + λP. Also position_reduce a
  nonnegative op's mean. → findings 2026-11-10, P36 (#143)
  - Lean: the overlap branch is sound given its claim (`forward_attend_overlap_sound`); the claim is derived on
    executed ops only for bounded scores (`attention_exact_moment_dominated`), not Gaussian ones.
  - Joint ray, shared vs own-values paired slopes (normed dense +0.12 ± 0.03, held-out +0.13; token ids -0.02 ±
    0.02): recorded, not gated (finite-window null not derived). The executed gate is exact instead
    (`test_executed_growing_vocabulary_reads_its_score_value_covariance`): on the output linearised about zero scores,
    weight designs with the init's second moments give m, P and λA in closed form; vocab ~ d² separates P's rows
    floor from the collision chance (λP alone sets the read), head_dim ~ d the collision-capped common part.
    Unseparated: the exact output at Θ(1) scores (the stated score regime); Gaussian lookup rows (the tables are
    designs whose P is 1/d exactly, as Gaussian rows' is in mean, not draws); the T^-β common part (every design has T ≥ vocab, so
    the cap binds); P's collision arm alone setting its exponent (vocab growing slower than d); the fixed-size dense
    input's Θ(1).
  - Reach: exact head-split reshapes (row-major regroups with the maps' contracted coordinates tracked) would let real
    models certify; each needs its own exact carry, not a path patch.
  - The TP calculator does not reach seq growth (`attend.limit` at a fixed count).
- **Per-position lineage.** Positions are implicit in the IR, so position independence can't be stated; ≈ 40 lineage
  rules. → `formalization.md` "Open work by todo item" P0.2 (composition theorem)
- **Batch / duration critical path.** The axis with the weakest evidence.
  - γ ≈ 0.33 vs the weak-force ½ (task 93): neither p23 explanation excluded; needs noise-free q and ~40 seeds: P1.7;
  - a moving-parameter weak limit for concrete chains (p9 / p15's local-to-global lemma needs derived defects): P0.11;
  - the critical batch from the per-state invariants (p11).
  - `dominant eps` is stated, not checked: a corner check (as two-moment dominance) needs eps / sigma at the base
    and a stated dominance margin (findings 2026-11-23).
- **gpt-6-pro.** Prompts only from the fuzzer's Q1 / Q2 and task 72's remaining AbsInt obligations, one lemma per
  message, dependency-ordered, prior results as givens.
- **Finite-fill mask at a visible score equal to the dtype's lowest value** (frontend lead): native softmax ties it with
  the hidden keys, the engine gives them zero mass; strict xfail in `tests/test_frontend_cases_layout.py`.
- **A clamp rule** (frontend lead): only `clamp_min(x, 0)` and `clamp_max(x, 0)` trace (relu identities); any other
  bound is refused (relu lowerings shift values by rounding, lose a vanishing input's scale, round the bound in fp16).

## Next: engine theory and correctness

- **ATen lowering I1 leftovers** (`docs/research/aten_lowering.md`). Lowered feature `sum`/`mean` (any fixed axis set,
  kept or broadcast back into a pointwise region), `var` (correction 0) and amax/amin's growing-count refusal now
  read; the frontend `reduction` arm stays for: batch reductions (the objective, not a term), position reductions
  (lowered operands carry runtime position extents, not the power-law layout `position_reduce` verifies), and
  feature means without the core (lowered `Red(mean)` needs the core's correspondence; the arm builds it directly).
  Missing laws: `Red(max)` over a fixed count (value, change and winner adjoint), `var` with correction c != 0 (n / (n - c)
  is no exact binary64 literal at a fixed count and no literal at a growing one). Kept until the lowered path matches:
  `CLAMPS` (clamp_max(x, 0) refuses lowered: a kink off a port), `neg`, `SHIFTED_*`, the integer-power product
  (without the core the lowered chart refuses), and `ACTIVATION_FUNCTIONS/METHODS` (coefficients match with and
  without the core; still read by `_activation_names`, capped-node analysis, the layout `entrywise` check and
  `_leaf_functions`). `2**x` refuses lowered (exp of a computed argument) while `exp(x*ln 2)` derives.
- **Extent certificate (`_Builder.extent_free`) is a finite check.** Baked operands, fixed tables and literal
  scalars and copy sizes replay at batch extents 2B + 1 (rows repeated) and B - 1 (none at B = 1) and position extent
  T // 2 only: a value equal at B - 1, B and 2B + 1 (resized alike; positions on the common prefix) passes though it
  depends on the extent elsewhere, e.g. `min(B, c)` with c < B. A symbolic replay (sizes as symbols) would close it.
- **AutoP differential (findings 2026-12-24, PR #761): defects, gaps and open questions.** Each missing piece:
  - *Indexed RoPE buffer* (xfail `test_frontend_reach.py`; `frontend.py` ~3973): under the fx trace (not
    `use_export=True`) `self.freqs[None, :]` becomes `_tensor_constant0`, so the rope match misses the buffer and the
    refusal falsely says the frequencies are not a buffer; follow the indexed buffer's lineage.
  - *Muon fixed-β over batch* (`sde.py` ~862): derive the fixed-memory stationary response and integrated covariance for
    the orthogonalised transform (AutoP: lr B, ε B^-1 at slow memory; the engine matches only with slow memory).
  - *Batch lr at a fixed budget*: `sde.py` (~278) withholds lr without `duration_exponent`, but at fixed D the B power is
    γ-independent; render the B exponent and keep only the D power undetermined.
  - *Depth-μP not renderable*: no α knob; `Coherence.INDEPENDENT` changes the blocks' own updates too (SGD lr L^1/2).
    Add an explicit residual exponent (with its lr / ε factors) as a stated choice, or document why not.
  - *Depth traced from base > 1* (`frontend.py` ~4363): `axes={"depth": (2, 4)}` refuses ("added block '2' pairs
    ambiguously"); pair blocks by position when the base build has several.
  - *Frontend reach*: `einsum("be,bed->bd")` (`fx_rewrites.py` ~482: lower a batched contraction with one free label
    on each side); `exp` of a router logit (`primitives/act.py` ~151: derive a sub-Gaussian law at init for a linear
    output); a causal mask built from the runtime length (`frontend.py` ~6734: accept `tril` of a ones table of the
    traced length as the fixed table).
  - *Differential coverage left*: 1 - beta clocks compared only over batch (literal betas in the width and depth
    pairs); traced sizes differ (AutoP base 64 / L 4, engine probes 4-32 / L 1-2); AutoP's steady state and data mean
    vs the engine's onset reading are not separated per row.
  - *Memory-class defaults*: shipped `LION` is fixed memory and `SGD` slow (heavy ball); a momentum-free SGD needs
    `Identity(memory_class=FIXED)` and `param_groups` refuses base β1 = 0. Document or derive the default per transform.
- **Factor absorbed off one path: three cases** (findings_log 2026-12-24, AutoP differential defects fixed).
  `Graph.factor_absorbers` trades a free multiplier with an init only along one path into a single-use parameter with
  a free nonzero init. Derive (or state) the trade where (a) the walk splits over a product (scores = alpha q.k: either
  side), (b) the parameter has another use (tied), (c) its init is held, pretrained or zero.
- **LAMB / LARS batch response** (P1; findings 2026-12-24, PR #760). The stationary response and integrated covariance
  of `adam_trust` / `sgd_trust` on fixed memory (`sde.py` returns "underived"), and a slow inner memory, which
  `Relative.imposed_memory` forces to fixed and `checked_memory_class` refuses. Target (AutoP, a blind derivation):
  LAMB lr ~ B (1 - beta1 ~ B), LARS lr ~ B^1/2 at fixed beta. Done when `AUTOP_BATCH_LAMB` / `AUTOP_BATCH_LARS` leave
  `KNOWN_DISAGREEMENTS`.
- **Quintic Muon's fixed-memory batch / duration response** (P2; findings 2026-12-24, PR #760). `Orthogonal`'s default
  memory is fixed; declared slow, Lion and Muon derive AutoP's lr ~ B, fixed gives Lion (B/D)^1/2 and leaves quintic
  Muon undetermined. Done when `_schedule(MUON)["lr"]` is a monomial.
- **Non-laziness is met by shrinking the init** (findings 2026-12-24, PR #762; xfail
  `test_depth_zero_init.py::test_non_lazy_is_not_met_by_shrinking_the_init`). Both pieces: compare own change with
  max(init, attained change) ∧ 1, not `forward.min(ONE)` (`Derivation.lazy`, `_attained_non_lazy`), with rows for the
  witnessed inherited change terms beside the init terms; and let `carries` carry the stream start's change through an
  add whose other operand is partial (stated noncancellation). Use the attained change, not `delta` (an upper bound).
- **An imposed alpha > 1 is silent** (PR #762): only lint `_fading` reports it; decide whether it belongs in `unmet()`.
- **Vocabulary coherence law** (PR #762): state or derive how the logit error spreads over a growing vocabulary
  (K_eff); it decides the head's update coherence at vocabulary ∝ width (Hayou-Liu, `docs/papers/embedding_lr.md`).
- **Expressibility gaps from the depth / architecture papers** (PR #762):
  - looped depth (L distinct × N tied): a second depth axis (`graph.py` holds one tie per stream), Python loops over
    shared blocks traced as it, first-step constants on depth-tied graphs; DeepLoop's αx+f inside the norm does not
    trace and has no intermediate visit alignment;
  - plain-stack depth: a depth-repeated block whose map is not the identity at init (a product of L random maps at
    critical gain; off it the growth is exponential in L, which no monomial holds);
  - crossed-fan joint init on two free axes: `solve._crossed_fans` keeps the per-axis product (`PRODUCT_KEPT`); needs an
    envelope-valued init;
  - GDN: a contraction certificate for the softplus-exp decay gate (`defn/scan.py`), a per-op `gradient_scale` (the
    delta-rule gate backward only), the `SGD_PEAK` corner through a post-scan RMSNorm with a reproducer;
  - MoE router ε sized at the trained reading (`solve.eps_readings`; the owner's call, `cl-eps-trained-scale`).
- **Scalar regions.** Extend the proved slope language to jumps and tie conventions before lowering general pointwise FX subgraphs.
- **ATen lowering I2 leftovers.** argmax/argmin (a winner index read as `Stop`) and the `max_eq` mask (needs amax);
  isnan/isinf; the score-mask `masked_fill`/`where` arm and `MASK_HINT` (a non-finite fill) stay until step 5; the
  `clamp` arm refuses bounds that `where`-spelt clamps derive. The jump law (§4) would tighten the O(1) step change.

- **Origins through dropout may outlive `DROPOUT_EVAL_SUPPORT`.** `solve._conditional_read_edges` / `_eps_support` drop
  the eval-mode premise edge by edge; check that a life carried through dropout's origins is withdrawn with it.
- **hdit's `one_plus` offsets read an unrecorded table.** Without `value` or a table they build a `Buf` over all of
  x's labels, so their rows come out `None` (uncounted), not 1. Also: no graph exercises scale's origins on a
  position-varying known table.
- **Whole-row pulls at a zero-key length are unchecked.** `index_maps.pulled` exempts the scores from the key-existence
  guard by `maskLag_sound`; test_soundness's corpus never pulls a whole row at a length with no visible key (e.g. a
  pooled selection at a small odd length). Add that case.
- **An add of mismatched position counts derives.** `_fitted("regrouped")` with block > 1 adds T//r positions to T (torch
  refuses); the engine leaves the sum's layout None and derives floors. Refuse operands whose position counts differ.
- **Parameter maps capture whole fx nodes.** The `_apply_parameter_operation` partials (frontend.py, the layout and
  value maps) capture the node, the record and module views, so a traced graph does not pickle (`_Composed`'s docstring
  says it does) and each map retains the base build's record; capture the op's target and arguments only.
- **`gathers` licenses an unchanged layout.** `defn/layout.layout_map` reads `PositionMap.gathers` as "same layout",
  false for a feature unbind or a position pick (the removed axis stays; latent: `lipschitz.layout_of` refuses a changed
  dim count). `index_maps._gathers` inspects only the top `Move`, sound only because Reshape alone emits "regroup"; let
  Reshape state the fact.
- **Pooled-values attention RMS ~15% low.** Values `concat(v, pool(v, ...))` (correlated across keys) predict
  `attended` ~15% below the measured RMS (i.i.d. or fixed input);
  `test_predicted_rms_runs_through_the_new_primitives` gates only `kv_pooled`. Derive the rule or list a known miss. Also: the K=V refusal names zero-init `W_z` as shared (only
  `W_kv` couples at init), and `GIVEN_INPUT`'s text says both sides read the input only through its norm (one suffices).
- **Add's exponent needs only no cancellation.** Two lookups of one weight state `ORTHOGONAL_ADDENDS` (false where
  tokens coincide), though the exponent needs only E[XY] ≥ 0, structural for shared input-independent rows. Discharge
  the exponent reading by that fact; keep the premise where the √2 constant is consumed.
- **Pairwise labels with a split batch.** `term.leading` / `term.pair` in pairwise mode hard-code `(B, query, key)`,
  wrong for a layout with several batch axes (unreachable today: `frontend._check_batch_unsplit` refuses one).
- **Positions-concat placements, unplaced parts.** `_joined_axis` refuses parts placed differently but skips a part
  with no placement (unreachable today: every grid op output is placed); refuse a mix of placed and unplaced parts. Its
  signature reads a packed feature axis as `dim=None`, so two packings of the same factors compare alike.
- **Graph inputs as normed lineage sources.** codex-N's projection lineage (`defn.stochastic._project`) adds a
  dense graph input's norm to every nonzero projection reading it; master routed graph inputs to INDEPENDENT_DATA.
  Only the zero-projection case was fixed (2026-12-19); decide whether two nonzero maps of one input may meet.
- **Non-lazy premises past a width-growing horizon are stated without it.** readout_stack's lr / init / eps / decay
  rest on non-lazy tensors whose change `Orders.first` never reaches at a fixed step (findings_log 2026-12-16); state
  the horizon (steps growing with the width) as a premise of the coefficients that read them, or refute the premise in
  the fixed-step limit. Decide which limit the rules claim before changing either.
- **Later-step change rows read the steady order.** `conformance` at `step` > 1, `experiments/release/coord.py` and
  `experiments/coord_check_axes.py` compare a cumulative change with `Derivation.delta` without `onset.orders`; no
  gated row differs today (findings_log 2026-12-16), but nothing guards one whose steps 1..k read below steady.
- **The step-1 gradient check's allowance hides departures under 0.25.** A wrong step-1 rule 0.3 off passes at
  conformance sizes where a finite-size term moves the slope (readout_stack: -0.39 against -0.5); a certified
  finite-size term (`act_derivative_rms` at `predicted_rms`) would let the band shrink where it is derived.
- **Unsettled init reading: leftovers.** `bounds`, `damped_bounds` and `eps_crossed` still run for rows left
  undetermined; update rows measured at no first step become undetermined there instead of raising; no test covers
  own, damped or forward rows on that path. Callers passing `gradient_scale="init"` at step 1 pass a no-op.
- **A rule reading a stated coefficient through its gradient is unqualified.** Qualify a rule by the premises of every
  coefficient its rendering reads (seen on readout_stack/SGD's mid.up lr while mid.down was a kept product; since the
  zero-init depth fix its joint rules are certified and restrict to the ray's; on that ray the stream gradient stays
  at its init order at every fixed step, findings_log 2026-12-16).
- **Attained re-run: ask the core.** `solve._attained_roles` approximates the core's lower replay (`Attributed.routed`
  against `directRoutes` / `Expr.dropSlots` / `Expr.avoids` / `directPremises`): stricter on a claim read with
  arguments, laxer on `.saturate` and other unrouted leaves. Export the roles the replay keeps per call from the core
  and keep exactly those (nothing without the core), giving back the stated non-lazy members (findings_log 2026-12-14
  "The attained re-run").
- **A routed sign update's own action is never attained.** Its `routed_effective_positions` rows (`claims.routing`
  `_POSITIONS`) are upper_only, so under Adam a router's change drops (`tests/test_piecewise.py`'s routed block), though
  `ROUTED_SIGN_COHERENCE` states P_eff = Theta(M) both ways: make them conditional on it, as
  `positivity.OWN_UPDATE_READINGS`, if the count's upper bound is all the lower bound needs.
- **Attend's init moment: two dependences** (failing tests on branch `claude/k3-attend-init-moment-tests`, not merged:
  `known_misses` only shrinks). Keys and values of one fixed-rank source at a fixed sequence (K3's MLA): attend's ms
  0.18 against 0.13 at K3's widths; the test's (rank 16, T = 64, 6 seeds) 0.577 against 0.553 (band 0.013). Record the
  shared source at a fixed count and add the Stein tilt σ²(1 − S2 − 6 S3 + 6 Q) / r. Tied keys of repeated ids (vocab
  4, T = 32, 6 seeds): ms 0.378 against 0.402 predicted (band 0.019; RMS 3% above); the row law reads the scores'
  rho. → findings 2026-12-11 "Unit scaling divided the delta rule's gates".
- **Blind wave P470: open after the fix pass (2026-12-12).** Evidence: `results/blind/P470_*`, `results/blind/astra63/`
  (a newer model's blind runs on all 14 cases flip no verdict). Fixed: GQA and routed MoE ε;
  the LoRA and Gated DeltaNet cells were no engine error (findings 2026-12-12).
  - Read levels (EVERY / SOMEWHERE) landed; open: grid cases for a key-axis stack slot, `stack(..., -1)[..., 0]`,
    masks and `where`; a theorem for Term's `wholeDims` / `cut` (primitive-calc owns `Core/Term.lean`).
  - Routed ε in the sparse regime (under one routed token per member and step): E^0 B^-1, stated as a crossover, not
    emitted. `sde.schedule` refuses a co-scaled ε of gradient degree zero where only the exposure unit is missing.
  - Kimi K3: terminal-projection σ / η / λ, router σ / η, `f_down` / `wkv_a` σ, `f_up` / `wkv_a` ε lose to the local
    order-one init reading; the engine's hold in its coherent small-branch regime (referee: joint rates undetermined).
  - Frontend, wrong on a replay at other lengths: `x + y` of two inputs whose traced lengths coincide; samples coupled
    through `cat([x[:1], x[:1]], 0)`; a lerp weight of higher rank; an unknown layout's class axis read as trailing; a
    reduced singleton through a reshape.
- **An unrecorded routed share refuses all of `parameterize`.** `sde.parameter_exposures` refuses a member whose share
  k / N is unrecorded (a declared support no route carries), and every `Rule` records its exposure, so width-only
  coefficients are refused too: report that parameter's exposure undetermined and keep the rest.
- **Revive #598's own-row non-laziness.** An exempt op (an unattained delta claim upstream, e.g. relu's) drops its
  own ΔW·x row too, so no non-lazy row survives in a relu stack; #598 kept the witnessed own SHARED/LOCAL terms.
  Train v57 dropped it over a DeepSeek issue, not on merit: port it and fix that issue.
- **A mean carried through a norm.** `roles._op_mean` reads an activation's mean carried by a non-entrywise op
  (LN(relu(W x))) as unchanged, a stated upper bound (L^-1); layer norm centres it exactly (a CLT sum, L^-1/2). Derive
  the mean through centring ops.
- **Opportunity: abc trades in `_order_choices`.** A multiplier against the init / lr of the parameters it scales is
  an abc trade; the lex order picks raw coordinates, so a marker can change the trained function where the effective
  face is a segment (x + m·W2 relu(W1 x)). Detect such trades and state or quotient them.

- **Muon: the momentum history's directions beyond one gradient.** Derive in the engine's spectrum theory when they
  fall below the polar edge (O(lr) span move?), replacing `test_tp_grouped._beyond_one_gradient`'s lr-bound assumption.
- **TP limit: the mHC head pre-gate's step-1 gradient.** Finite width has it (r^-1) in every seed; the limit agrees,
  zeroes or refuses it by draw (`known_misses` "tp limit hyper residual"). Diagnose and decide it in every draw.
- **TP limit: a normalised output's series RMS.** `ln_f`'s limit RMS sits above its finite 1 by O(r^-2)
  (`known_misses` "tp limit expand over"); diagnose (truncated series' top order squared?) and fix the comparison.
- **Rescue queue: unlanded PRs, triaged 2026-12-07.** Port by hand; plans and master-failing tests in PR #634's body.
  Soundness first:
  - #301: grown check for independence and symmetric-input reads.
  - #313: use-site premise for add / residual forward reads.
  - #318, then #321: init coherence beyond width growth; rotated operands.
  - #330: a keymask hiding a self-contraction's diagonal.
  - #319: Muon capture entails attained step magnitude.
  - #328: base betas and eps on the optimizer.
  - #326 rest: its sde premise (its rounding and lerp premises and part of its row typing landed: O6 audit).
  - #314: Lean forward split.
  - #315: routed first step.
  - #320: clamped L2 first step, per-use refusals.
  - #347: mHC lost directions, after #320.
  - #317: latent interval.
  - cl-revive-203: Muon Frobenius bound.
  - cl-revive-232: research Lean, read by no rule.

- **Symbolic explorer: invalid atlases above the default budget** (correctness; one graph so far). On the 2-block,
  4-axis stack (`stack:2:distinct:width+depth+positions+ffn`, Adam; `probe/run.py` on `cl-derive-scaling-probe`),
  `PARAMETRIC_REGION_BUDGET` 2048 returns "invalid explored symbolic atlas: region 0: active piece is not guarded
  throughout the region" (inits floated: sampled instead), and 16384 raises it as `AtlasUncertified` for the held
  family, failing the derivation. At 256 the budget runs out first and hides it. Fix `explore` and turn the repro
  into a test.
- **`test_eps_gated` fac along width is underpowered** since #469's derived bands (band 0.686 > 0.25 at 8 seed sets,
  ~60 needed): size its seed sets by the power rule (a strict xfail until then).
- **#484's slow-tier fallout, failing on master 33432264b (found by the slow-tier repair, 2026-11-29).** Adjudicate
  each against #484 (a regression or a real change; the MoE conflict bisects to #484, 8b968f495), then fix the
  engine or the expectation:
  - `test_a_marker_in_a_depth_stack_derives_and_executes_its_depth_exponent`: the marked stack's proj init is
    L^-1 n^-1/2 against the plain stack's L^-1/2 n^-1/2;
- **Bound types, remaining (2026-11-25, `bound_types.py`).** Every rule term is typed exact / lower / upper from its
  claim's `bounds` and ATTAINS row; lower-needing consumers take lower bounds only from `bound_types.lower`. Open:
  - **Deviation parts' roles.** A derived Vi / Vt row's symbols show the deviation parts it reads unnamed (`?Vt[W@n]`):
    `attainment.symbols` has no role for a part the run passes as an operand's x or dx (the cites are right).
  - **Damped rows over upper-only gradients.** A gradient through an upper_only claim leaves its damped row
    undetermined: the AttnRes queries' (`propagation_split`, `test_attnres_query_eps_holds_from_eight_blocks`) is a
    strict xfail until that reading has a lower bound or a conditional premise (the noise-fires control stays).
  - **Desiderata on a partial witness.** A nondegeneracy desideratum is enforced on the witnessed part of its terms
    alone; where that part cannot reach the read while the unwitnessed rest could, the solve is infeasible and lint
    reports "no stable parameterization exists" (it was the MoE routers' conflict while their gradients were upper
    only). Witness: `_stacked_moe(squashed=True)`'s second tanh read (its experts' silu change a Lipschitz bound),
    `test_a_partly_witnessed_read_is_no_stability_conflict` (strict xfail); DeepSeek's `wgate_c` (sinkhorn and
    sink_softmax cut its gradient: `test_engine_arm_executes_every_lint_fix[deepseek]`). Such a row should be open,
    not a conflict. A first cut (branch `claude/fix-tensor-engine-defects-imitvo-witness`: open the partial rows a
    conflict names, state them, keep their all-terms row as a necessary condition) also opens three conflicts tests
    hold (`test_desiderata` half-depth tradeoff, `test_frozen_reads` binding, `test_tied_head_gauge` free uses), and
    DeepSeek's opened width solve lands where `dec.stream`'s grown change diverges in evaluation.
  - **one_sided's cut message.** A gradient cut at a use (`unattained_paths.uses`, e.g. a per-head norm gain's
    coherent `gain_param_gradient` term) reads "no single cut edge": `_cut_edges` drops the cut uses.
  - **Film's emb / conv choice.** The bound types drop the rows that fixed it: its reported witness is provisional
    (`test_frontend_cases_undet` film, strict xfail) until a solver step makes it exact.
  - **A row's own change terms.** A non-lazy row's SHARED / LOCAL terms still witness while reading an input whose
    change has an unattained part (the PROP terms are filtered), so an upper bound serves as a lower-bound witness.
    attn_plain's `indep_act_beta_half` coefficients rest on it (`tests/golden/derivation/attn_plain.txt`, every
    optimizer): W_v's init seq^-1/4 and W_o's seq^1/4 come from W_v's upper-only change holding attn non-lazy
    (`test_plain_attention_under_independent_activations_leaves_attn_open`, strict xfail); a kernel-1 conv1d and a
    linear differ likewise (`test_archfuzz_fixtures`, strict xfail). Filtering them like PROP (b2f200f) drops those
    powers and leaves attn / merge lazy, but moved 12 fast-tier tests (certified-solve pivots, `NoAlternatives` at the
    engine's point, frozen reads, tp references) and took DeepSeek's derivation past 300 s.
  - **Passthrough rows.** Terms built from the inputs alone (source `passthrough`: residual / depth_push ties,
    unfold, scan `prod`, spatial_transform, lerp backward, zero, hyper_residual forward) are untyped: `typed_run` tags
    claim readings only. A stream's accumulation is typed (`solve._accumulation_checked`); the rest is open (#507).
  - **Type the upper_only rows of non-UPPER claims (O6 audit, partly done).** `positivity.Typed` types 116 of the 383 at
    their definition as `conditional: <claim> given <Stated>` (step action, accumulated update, grown action on a new
    vector, alignment, training-scale gradient sum, ties, scan gradient, memory sum; each links its rows' claims); 267
    stay upper_only, still read witnessed, so `Unattained.upper` keeps its UPPER filter and
    `test_no_upper_only_term_is_read_witnessed` its xfail (108 term kinds exposed before this pass). Remaining classes,
    each a premise to name and test (never a blanket Stated): routed (36: `routed sign coherence` is stated by
    `rules.update_gains`, not by the primitive, so the well-formedness test refuses it; route / sparse_rms rows' |v_e -
    u| lower bound), rows with a further clause (fractional coherence, flat rank(G), P_eff, a != 0 coefficient, a stream
    bound beside a tie; on every channel and a depth read's query rows alike), depth (29: coherent depth sum /
    orthogonal block changes at later steps; `trained depth coherence` is stated only under its policy), other (42),
    norm output (16: floor, saturated, tangential change), `linear_init_forward` (14), lookup (13), delta rule (13:
    two-premise rows). Then drop the bounds filter in `Unattained.upper` (the 12 fast-tier tests and DeepSeek's 300 s
    above are its cost) and the EXPOSED set.
  - Activation changes (`act_lipschitz`) have a lower theorem for leaky_relu, relu (`act_relu_change`), tanh and sigmoid
    (`act_saturating_change`; bounded_decay's is stated: `attained gate change`); silu / gelu need a change-law
    statement. Split `act_backward_lower` per
    function (drops `_PAIRED_FUNCTIONS`).
  - `attained score scale`, `attained memory sum`, `attained scan gradient` are charged per op kind (`attained score
    scale` on every attention model, read or not) and have no `check=` (asymptotic constants, not base statistics).
  - Fan-in witness 2: #442's entrywise cones (merged) are not yet a consumer-sum witness: the sweep replaces a
    vanishing source's cone reads by its exits' exact orders, which `_state_consumer_sums` (per-op backward) does not
    see; wiring it needs the exits as parts there (one exit: exact; several: still a max).
  - Enforcement covers UPPER claims; the meta-test's term half (strict xfail, `EXPOSED`) lists what is untyped.
- `codegen.init_` redraws an embedding's padding_idx row (torch keeps it at zero; liveness's `stops` cut freezes it).
- **Stack-wide weight tying (ALBERT-style).** One tensor read by every block of a stack is refused at trace time
  (`_check_parameter_sharing`: the tie set grows with depth). It is a legitimate depth-tied parameter: derive its
  update as the sum of L block uses (its depth exponents from the tie), and let the sharing check elide block indices
  in the tie set itself.
- **P0.14 Primitive facts as abstract interpretations.** Stage 2: one dataflow driver (`dataflow`), each analysis a
  domain. Done: A1, read sets (`index_maps.reads`); A2, `index_map` the one position hook (extents, counts,
  `on_sequence` a forward pass). Then B: the other primitives' vanishing orders as a `Jet` domain through forward
  and the executed pullback (`Act`'s reads the core's certified zero set, `vanish`); z = tanh(u), u = n^-1/2 v, loss
  (u - z).sum(-1) + n^-1 z.sum(-1) summed, not max-kept. Every rejection a stated premise. Stage 1 done (2026-11-26); open: the constant
  defaults left in `tools/code_check_allow.py`, sinkhorn's undeclared eps (findings 2026-11-26), the lint's
  constant computed from a default argument (a strict xfail). Stage 3: results carry provenance. Open defaults:
  `research/primitive_defaults.md`.
  - We size an unrotated key bias even though a common key shift has zero softmax or cross-entropy gradient.
  - A score bias under an own-position window has no eps size yet; its table rows on visible pairs are computable.
  - A concat of a parameter (`param_tensor`, torch order) with float parts stored otherwise (laid out channels-first,
    an unstored inserted axis, the batch off dim 0) crashes in the graph check: lay the parameter out too or refuse.
- Kinked simple zeros (leaky_relu, abs): an `abs` core instruction with one-sided jets would certify c|x| <= |f x|
  (`vanish`); their vanishing order is not derived now.
- **Decay readings (2026-11-24, `decay_reading`).** An undeclared run keeps the horizon reading with `decay horizon`
  stated (owner decision). Open: the fixed-point arm's loss optimum on a coherent task and c = 40 at enough steps; a
  decay run beside batch / duration schedules (refused: the schedules hold lr wd steps, not (1 - lr wd)^steps); step
  shares for unled forwards (nGPT's lerp steps) and unequal tied uses (refused); the post-norm radius rows with a loss
  floor; MoE W_down's step share along granularity (measured slope -0.10 against derived -1/2: a listed known miss).
  MSSP, Bordelon, AdamW-wd, HyperP and Kosson decay records need anchored excerpts in their paper notes first.
- **Vehicles lost with the broadcast-stack over-read (2026-11-19).** Read on the stacked rows, MoE expert inputs are
  no contractions, and no graph tried (fixed or growing top-k, experts narrowing as granularity^-1 or ^-2, 1-3 blocks,
  shared experts, sliced inputs) gives two solver paths a case: `solve.under_read`'s BOUNDED pin (with its negative
  control) and a sampled coupled rule read only through a row-block step (`parts.row_block_steps`). Their tests were
  removed; each needs a graph that fires it. Break-it (2026-11-20): the routed k·out read rests on premises only a
  docstring states (the active set independent of the stack's weights; dy comparable across the members it reaches,
  which a per-head norm reads member by member): state them; its routed-rows test restates the rule.
- **TP limit: width-varying `Mono` route top** (refused in `Route.limit`). With members growing as the top (k/N = f)
  the selection is the score law's (1-f)-quantile threshold over N -> inf members. The limit has no such quantile
  (it holds a fixed member count; `tp.select.topk_mask` ranks finite virtual particles, error ~1/sqrt(virtual)), nor its
  r^-1/2 series (a threshold's expansion needs the score density) or the weights' mean over the selected tail.
- **TP pruning at roundoff (2026-11-28).** mHC's `C@n` step-1 deviation order (`_mhc_compare`) is -1/2 or undecided
  by one ulp of `W_up`'s unit gain (gain^2 fan_in = 1 +- 1 ulp, since #451's correctly rounded `base_gain`): the floor /
  prune decision reads a rounding-scale cancellation. Decide it exactly or refuse it by name; until then
  `test_ready_copy_deviation_orders_are_reported` leaves that one order unasserted.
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
  Random backward independence (tasks 121, 123): readers state each gradient scale they read; first-step random
  maps also state `backward CLT constant` (exact init mean square, `Linear.first_step`). Lean
  `event_program` (P51 1A) bounds each ordered transposed vector (not across steps, tied embeddings or
  checkpointing), with probability ≥ 1 − δ, only at d_w ≳ 140 (1 + ρ) cap / ε², but every stored parameter gradient sums them (`summed
  backward noncancellation`), so nothing is discharged until the sum lemma (task 129, P51 4.5 / 1B, under global
  consumer ordering). The per-use guard that would read it is on `cl-208-chronology` (source identity, order, caps,
  whole views, per-vector reads); the bridge "the pass in a topological order is a GenX program" is not in Lean.
  P60b/P60c's certificates (`backward_scale`) to Lean: the nilpotent-contraction dilation ‖p(H)‖ ≤ ‖p(S_q)‖, the
  decomposition E + κVD, Davidson–Szarek for ρ < 1, tied to `band` / `width_threshold`. `validate`: the a-posteriori
  per-use gain ‖W0ᵀg‖² / (σ²‖g‖²) on the user's run (keeps W0, hooks the matrix output) against `band`.
  Stated, not derived: `uncorrelated copy gradients` (copy sums read out after a random source separates their
  copies, `provenance.copy_sums`; sink and depth-read sums over counts no axis carries),
  `gaussian backward law` (every formed gradient read Gaussian in a step constant, `step_constants.gaussian_read`).
  `Derivation.unattained_grads` is one set for all axes: a gradient attained along width but not depth loses its
  two-sided width gate in `bounds`; make it per axis.
  Still unstated: forward first-step sums read Gaussian (mix's and bias's kurtosis 3); the reach tool does not count
  step-constant Stateds.
  The norm backward is conditional on its stated share at init everywhere (init parities are no exact symmetry
  through contractions; findings 2026-11-11); the coefficient certificate and first-step constant still read an uncorrelated gradient.
  Dependence and sign-flip symmetry (tasks 113, 122, `measurable`) are init only and discharge only readings read at
  init alone. Open: certifying uncorrelated coordinates through entry copies, row-major regroups (a reshape into heads)
  and a clamped l2 norm (#321's grids, to redo on `index_maps`); uncorrelated selected members and LayerNorm
  uncorrelated coordinates are also read at trained scale (split each into an init reading the facts discharge and a
  trained one); trained and cotangent dependence; per-position atoms; slices through a chunking reshape (fused
  gate/up: Mixtral, Qwen3-MoE) and joint flips of W h + b (a random bias: the UNet); the 26 Z-dot uses read a tied,
  depth-tied or pretrained weight (genuine); relu6 needs a Gaussian.
  Spread routing over fixed members needs a score floor at a positive constant; a softmax or a sigmoid of unbounded
  logits is strictly positive without one (no such floor kind): Mixtral and Qwen3-MoE state it again.
- **Copy-axis coherence, over-stated (findings 2026-11-12, 2026-11-13).** A partly correlated prefix axis; relu
  means that cancel (`zero_mean`'s parity heuristic). A contraction odd only under sources its operands' lineages
  do not read (`Wx · Wy` of one W on inputs of odd product) is read coherent (per-axis verdict, findings 2026-11-15):
  CLT by its Gaussian rows, which the lineage does not certify.
  - Over-stated by `product_coherence`: operands scaled by an even copy (the read-once guard takes any omitted
    source for a joint flip). Two maps along c over a summed side h growing slower than c read as copies (1/2 against
    1/2 - h/2). xfail regressions in `tests/test_lineage.py`.
  - A read through a fixed number of width sums (`lineage.diluted`) is still a same-coordinate meeting for
    `correlated_operands`: `first · k` of a query read from an attention over k refuses its first-step constant
    (correlation O(n^-1/2)). The dilution's non-saturating premise is stated (`DILUTED_READS`), not derived: the
    primitives' `lipschitz` bounds are absolute, the premise needs relative ones.
  - A partly coherent contract (`coherent_size < over`) has no AbsInt obligation: `Pre.contractCoherent` requires
    `coherentSizeOf = over`, so its forward is checked by the rule model only.
  - O16 rope break-it (pre-existing): a sum over the rotary axis itself reads coherent (+1 vs +0.49: each entry is
    read at two coordinates, a fixed count); two uses of one tied weight over a fixed side contracted (`normed`
    pieces read uncorrelated, but (V u)(V u') shares σ² u·u': 0 vs +0.47, under-stated); `distinct_uses` reads
    z and s·z (s a per-token scalar) as uncorrelated (overlap Θ(1)), hidden only by `repeated_along`'s via test.
- **Rank-one gaps left by the fixed-rank reading** (break-it, 2026-11-19): a `Grafted` "auto" part lets a declared
  "one" part skip `check_rank_one`; `counted_uses` skips a SignOrthogonal whose declared count chose "full"; Balanced
  at fixed R > 1 states nothing on the rows tau keeps; a transform without `lag_lift` (Shampoo, SOAP, Balanced)
  never reads "one", even at momentum 0 (one-sided SOAP "auto" is refused).
- **Under-declared counts leave a declared rank one only stated.** `check_rank_one` reads it only where the graph
  declares every count (`counts_declared`); a traced model without base uses keeps `rank_one_gradient` unchecked.
- **Known values pass only zeros and scalar offsets.** A constant through mul / scale or a `torch.full` is unknown to
  `Primitive.forward_value`, so a flat-piece saddle behind one reads live (conservative; break-it probe on o8-d).
- **Unattributed failed requirements.** A held crossed init reads only `Derivation.violations`; the unit-scale check,
  primitives' `issues` (rope's), `_across_issues`, `_buffer_issues` and gradient rules' checks reach `issues` with no
  row. A case-split row failing at a held per-axis product: no instance known.
- **Joint-ray exchange midpoint.** An exchange midpoint is a mean of per-axis exponents; where a traded init is solved
  on joint rays (hand-split q / k along width and heads) the derivation is refused ("joint-ray midpoint not derived").
  Derive it as the mean of the orders' envelopes on each ray.
- **Router inits held on a work budget.** With every init whose dims cross the axes floated, the DeepSeek replicas'
  router atlas exhausts `PARAMETRIC_REGION_BUDGET` before the coupled derivation is evaluated (master evaluated it and
  it failed): same held inits and coefficients, but the reason is a budget, not a derived failure.
- **Absorptions no primitive declares.** lerp of equal operands, attend over values equal at every key and a one-entry
  RMSNorm (sign(x), off a sign flip) leave their output still, but `absorption` reads its change as Theta(1): an
  over-estimate, and the desiderata name them open, not failed (they are always stated). Reproducers:
  `tests/test_desiderata.py` `test_an_undeclared_absorption_keeps_non_laziness_stated`, `_one_entry`.
- **Buffer regressions are not null-calibrated.** `tests/test_depth_tied.py`'s buffered-sum slope tests use 1-4 seeds
  and fixed 0.1 / 0.4 allowances at depths 16-256 (review pr169_s1): use the calibrated slope machinery (`validate.gate`)
  or derive finite-sample bounds with power against the competing exponent.
- **Fewer assumptions (task 110).** `tools/assumption_reach.py` counts them over 195 models: 7087 unchecked with
  #155 on master (after #214), 7373 after #167 / #164 / #168 / #169 (7564 with #186's 191 `decay step stationarity`).
  The desiderata are now stated wherever they apply (never decided: four break-it rounds kept refuting the absorption
  reading), +357 instances; 263 removed elsewhere. Open, by reach:
  - Attainment by the dominating path: `solve.unattained_gradients` calls a gradient attained if any attained path reaches
    it, whatever dominates (`COEFFICIENT_GRADIENT`, `SINKHORN_STEP_DERIVATIVE`, `ROUTE_FLIP` too). It blocks the
    upper-only move for backward alignment (170) and readout coherence (151 + 25); a per-channel desiderata
    exemption is the other blocker (WIP: branch `cl-assume-attained-wip`).
  - Proofs behind P39–P46 (#166): random backward independence, radial share, step-one attainment, sign coherence,
    spread attention, head scores, grown-map norm, EMA step bound, decay equilibrium.
  - `declared P_eff` (119): not derivable at fixed P (P_eff unbounded when the tested coefficient is small); needs
    a data statement or a check.
  - Floored divisors (`norm eps dominance` deleted, findings 2026-11-23, 2026-11-24; the limit row is O21): the
    output side at init is derived where every row keeps m >= c E m (`measurable.Rows`). Open: that certificate
    for the fixed-group Q/K and delta-rule output norms (GDN's expectation-level one, P402), the gradient side and
    training (stated, `floor_attained`), per-field dependencies (P402 item 4: `verification.statuses` is an
    all-fields union). Default eps: `ShippedModel` runs float64, so `floor_branch` leaves a traced default-eps
    branch unmeasured there.
  P42/P43/P49 (114c, 114f): open are the positions axis of `head-averaged scores`, the optimal k_t, the sharp
  T >= 2 score-convergence thresholds (P49 at beta = 2/3: gamma < 3/(4 zeta_T) vs failure from 3/(4T)), spread
  at the engine's derived keys rate past t = 2, and any `spread attention` discharge (data and loss facts).
  `rule_model_attn_plain_adam_trained`'s N-independent `HeadSup`, M0, M1 (refuted at growing heads) as polylog-in-H bounds.
  - Decay equilibrium after P46: proved only for one-pole linear steps on exactly scale-invariant weights (eps-free
    norms, rare); K_a = Theta(1) for Adam / sign / Muon and eps-floored norms has no theorem (counterexamples give
    Theta(N)), and `decay step stationarity` is unproved. The uniform-noise teacher theorem (P46 item 3) and A's
    variable-step pathwise bound are not formalised, nor the open answer's Gaussian-noise teacher, burn-in, sign
    four-cycle and invariant-sigma-field accumulation (probabilistic).
- **Centred norm backward leftovers (#207).** Each currently stated or refused, not derived:
  - hand-written centring (`x − mean x`) into an RMSNorm cancels across two backward paths; only the generic
    `correlated operands do not cancel` covers it;
  - a learned gain with any entry exactly zero at init (ReZero α, a zeroed norm weight, a half-zero concat gain, a
    GroupNorm group's zeroed gains) is refused by the frontend: the rules read a gain at its init scale. Support needs
    per-entry zero support (which uses and statistics a zero entry gates) and grown-gain terms (Python and Lean);
  - a centred statistic over a Count extent (BatchNorm at a fixed, known batch) reads its init attainment upper_only:
    `three_centred_entries` does not evaluate Count sizes.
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
  - Exact-zero certificate in the TP limit for copy exchangeability and identically zero derivatives: mHC's
    `S_res`/`W_res` gradients over identical copies and attnres's one-entry depth read cancel above a floor, so they
    are refused (`Series.floor`), not decided; `onset.block_null` already derives them. #283's eps puts that floor in Adam's step
    window, so zero-bias mHC is undetermined after B@0's first change (`test_hyper_residual_limit_refuses_only_...`).
  - Floor open items: `smooth` sets a Taylor floor for a map whose higher derivatives vanish identically unless it is
    declared `linear` (over-conservative); a forward rounding residue of an exact real cancellation reads as a decided
    order (pre-existing); Adam/Muon read entrywise: an entry whose leading gradient coefficient is exactly zero while a
    lower order is not gets a decided zero step there, though Θ(lr) (pre-existing); `Node.accept` flushes contributions
    below `ROUNDING` × the reference, so an exactly computed small-scale gradient (a 1e-11 scale) is deleted unrefused
    (pre-existing); the leading-order update approximation (Adam/Muon) represents no floor for the gradient orders it
    does not read (breakit adam_break (b): a nonzero r^-1/2 step term read as absent, pre-existing); flooring them
    refuses Adam rows broadly (8 TP tests), so it needs its own design (e.g. derive the next-order step term).
- **A sliced SGD step's per-slice peak still reads the init-scale state at no one time** (`parts._slice_gradients`);
  SGD's lr and step damping now read onset's recurrence (`onset.peak_gradients`). `derive_for` still switches grown
  starts off wherever a step grows with the gradient (`solve._grown_starts_off`), which the peak may not need (the
  forced start now settles, `test_a_forced_start_sized_at_the_recurrences_peak_settles`).
- **P0.6 Cross-architecture validation.** Explain HyperP's small systematic negative lr drift on every vision task
  (−0.18 to −0.28 octaves per doubling, width and depth; findings 2026-10-03) using the sphere-step rank probe;
  packaged for JUPITER (`experiments/p06_jupiter.py`), not run. Runs: P2.17a-b.
- **P0.11 Reference-audit follow-ups.** 11.1 paper references, 11.3 gain lr, post-filter SDE transfer validation,
  11.6 Adam feature learning, the Power Lines decay conflict, the SDE limit after a momentum filter.
  → `research/reference_audit.md`
- **P0.13 Optimizer calculus follow-ups.** Memory classes (Adafactor, AdEMAMix), drawn first steps above
  `DRAWN_ENTRIES`, AdaMuon / NorMuon, capture on a manifold. → `research/optimizer_calculus.md`
  - Muon's flat spectrum and saturated branch at a fixed fan: capture cannot entail them (scale-free); a claim
    proving a reading-level pair (comparable singular values, band fraction) from a sound parent would deduplicate them.
  - P59's universal upper bracket (50), E u² ≤ C_univ R: its pathwise part is `step_bound`'s. Open: the oracle model on `Ops.adamUpdate` (filtration, conditional moments), P47's (12) and (13) (martingale
    energy, the denominator's lower tail), then (50)'s two-case assembly. It bears on `FILTERED_RMS`'s upper half,
    not on the O(1) step bound; its oracle hypotheses are not readable from a schedule.
  - moving-beta step bounds (P45, task 114d): the core decides them from the step filters (`step_bound`,
    `adam_clock_bound` (d)) via `parameterize(base=)`, conditional on `representable second moment`; open: the base on
    the optimizer descriptor and `Rule` (rest of #328); a corrected numerator of several terms (AdEMAMix's, MARS's) and
    filters outside EMA / EMA stay stated; `adamDirS` is a Python-checked mirror without a Lean differential; the
    AdEMAMix warmup refutation (R6) and P47's stochastic L^p bound are not in Lean.
  - AdEMAMix first-moment correction: the whole-filter `bias_corrected` is inherited True, but the slow EMA α·ema(β3)
    is uncorrected (constant-gradient step 0.56 off settled at t = 400). No exponent changes today (the corrected fast
    EMA dominates `core.schedule`, its only reader); False would break clocks beyond the run. Declare the uncorrected
    part (`uncorrected_filter`, also giving `zero_state_term`), read it in `core.schedule`, gate on an executed check.
- **Theory Q2.** The zero-init depth read, the α = 1 stream `delta` decay (Q1, the fixed-filter sign / polar rule,
  is derived under stated assumptions: task 79). → `research/theory_fuzzer.md` "Theory"
- **Frontier primitives.** MoE, mHC, delta rule, AttnRes open rules and conformance cases.
  → `research/frontier_primitives.md`
  - mHC (findings 2026-11-19): read the mixing-only gradients' attained double-centred part (size SGD lr / Adam eps
    there); formalise J^T M = S * M; DUAL's row-block share (its resolved kind's; needs `Dual.unit_rows`); the fused
    projection's gap-0 slices miss the base rule by ~0.1 along depth; `validate` cannot measure an embedding under
    Balanced. SOAP (eigenbasis rotation) and HyperP (tangent projection) couple rows: no share. V4.1's own step on
    the projection is `UnitRMS`, which declares none: forward the inner's `row_blocks` for `scalar_multiple` wrappers.
  - the mixing's own gradient (findings 2026-11-24) is bounded, not derived. Its value in consensus: max(the
    source-centred part, `copy_backward`'s; the write's gradient times the write, summed over this and the later
    blocks: orthogonal at init, L^-1/2, coherent in training, L^0), L^-1 in the last blocks before the stream's end
    (a later stack's mixing, not degree 0, keeps the sum running: V4.1's last encoder block reads L^-1/2).
    Missing: a claim for <M, dM> = <X', g'> − c · dc with its Lean proof; the degree-0 premise read off every later
    reader's `Primitive.rescaling` (a finite-eps norm is degree 0 only approximately); the later stacks' writes in
    the sum; the cotangent's consensus; a last-block reading (the typical layer has none); an executed gate (middle
    and last block, L^0 and L^-1 as detectors, depths past 2..8). The mark is `upper` where the reading is the full
    count's Cauchy-Schwarz bound (depth; every axis in the training reading), two-sided under
    `COEFFICIENT_GRADIENT_INDEPENDENCE` along the feature count's axes at init (`bounds._independence_reading`: no
    bound covers aligned features there). Still bounded without evidence: the training reading, a fixed-depth stack
    on streams apart. The solve's weak sets stay per edge. `_independence_reading` reads only a reader's counted
    claims: a reader also unattained otherwise (a zero-at-init weight, a coherent copy sum) would read two-sided;
    a weak parameter (`unattained_grads[0]`) stays upper on every axis.
  - stream least fixed points (task 98; gradients too since 2026-11-19, `fixpoint` rule and Bekić in Lean): a jump
    (DeepSeek-V4.1's mHC gain (n/L)^(1/2) under a cap) has no scale and no least scale bound; its exact form is a
    value per relatively open cell of the ray cone, which every downstream rule and LP would have to carry (findings
    2026-11-19); mutual waits refuse representable systems (min(x + y, w), min(y + x, w)): a joint per-cell
    policy-basis solve would decide them; refused where the swept pass outgrows the scale cap; copy-deviation rounds
    (`solve._sweep`) are not solved; leastness rests on `_constant_growth`'s premises; the cell arrangement, envelope
    and `substituted` are not in Lean.
  - attained changes (fix-corpus-batched-mm): some tensors' attained change counts unattained updates (a weak
    parameter's grown part and a built share seeded by an unattained gradient: hyper_residual's W_res output at 1; a
    fused weight's rows reached only through an unattained gradient: mHC's getitem_4); no read sees them, as attained
    parts pass only into ops whose output gradient is attained (`solve._carries_attained`); fix at the source.
    `bounds._unattained`'s two-sided prediction where the attained part equals the change also reads it uncancelled,
    ungated by `solve.unattained_below`.
  - route flips (task 86): boundary avoidance after training (stated); where never-selected rows stay at init,
    two-scale selection is stated beside it and the replacement recorded failed until p34 Theorem 8 is formalised in
    Lean. Row exclusion is checked from the graph (Lemma 5), gradient-coupled L2 from the optimizer; a softmax ranking
    renormalised over the selection (its denominator cancels) and a per-expert trained bias get boundary avoidance
    alone (under-claims); deviation flows (`copies.flows`) are still keyed by dim name: index spaces cannot key them,
    as a mix with targets maps block l's stream space to block l+1's (multi_stream), so one stream's deviation would
    split per block; it needs a per-primitive "same copy axis" declaration (task 99), and until then a tensor with a
    dim named like a copy axis joins its flow (the kept n of (n,) -> (n, n)); `carries_copies` unchecked for lerp,
    delta_rule, depth_stack / depth_push, spatial_pool, spatial_transform and zero, and a slice or regroup along a copy
    axis claims none (both under-claim: a missed refusal or null); the growing-k swap count: beta = 1 at init for
    Gaussian scores, uniformly in N and k (findings 2026-11-19, unformalised; its Lean statement is there), beta = 2/3
    under an RMS budget alone; top-k attention's attainment and an upper exponent where its value-scale premises are
    unavailable; auxiliary cross-entropy with singleton, growing or unknown counts; an unstepped top-1 router still
    reads its input's change aligned with its init though no gradient reaches it
    (`test_top1_router_logits_change_as_derived`, xfail).
- **Frozen / pretrained parameters; dropout.** LoRA c_out rate, onset, finite-width validation; fading dropout.
  → `research/frozen_parameters.md`, `research/dropout.md`
- **P2.12 Probe-measured structural inputs** (measured, never fitted) and P3.20–23 (init envelopes, SOAP).
  → `research/probe_inputs.md`
- **P2.13–15a, P2.17, P3.24 Open rule findings.** → `research/rule_findings_open.md`
- **Precision (tasks 16, 17).** → `research/precision.md`
- **Generality audit 2, coverage and smell.** Derived invariances, frontend reach, hand-tolerance tests, string
  dispatch, hook growth. → `research/generality_audit.md` "3.", "4."
  S-1: fixed points with no exact solve (refused `_least_fixed_point`, copy deviations, stream noise and gradients)
  still iterate under `MAX_STREAM_ITERATIONS`, `INTERIOR_SWEEPS`, `PROBE_SWEEPS`.

- **Moonshots 4 opens (task 106, 2026-11-11).** Open items per proof; the p29 diffuse read and the p34 route-flips notes have their
  own items. gpt-6-pro prompts: P52-P58.
  - p29: use-sum noncancellation counts are conservative where a traced position change has no recorded layout; the
    cone / finite-Gram certificates (task 114e) could discharge it per use. The diffuse read: item (C). Declared
    position law and per-primitive Gram carrying; the read scale between fixed-rank and spherical inputs: P52; the
    trained averaged-loss read: P53.
  - p30: the decay horizon is invariant to its claim at a fixed gap; the aligned count and the trained-key lower
    bound are read from `EFFECTIVE_MEMORY`, not derived (the state cap bounds the weights' energy, not their sum); the
    aligned count: P54.
  - p31 / p32: trained transport along executed streams: refuted as stated (P55, findings 2026-11-18);
    separated inputs open.
  - p33: explicit-parameter Adam / Muon read the gradient's leading order without a cancellation check; the Lipschitz
    noise bound uses sup|φ'| (conservative); a shared-matrix pair's CLT is refused, not computed (P56), and its Lean
    joint CLT is open beyond the second moment; the particle-noise flags' boundary level is anti-conservative (11 of 120
    at 128 per unit, 14 of 120 at 64, nominal 0.05; findings 2026-11-11), so no test asserts one. Replacement for the
    deleted `tests/test_tp_particle_level.py`: a boundary-level test whose draws and threshold come from a stated level,
    chosen once a cloud run measures the per-draw rate.
  - p34: formalise Theorem 8 (then two-scale selection may replace boundary avoidance, now a failed `Decided`
    record); decide Lemma 5.5's zero-state optimizer from the transform and constraint (only gradient-coupled L2 is
    read; retractions mixing rows, spectral balls, matrix-sphere tangent steps and SOAP break it); row exclusion is checked from the graph, not in Lean; `TWO_SCALE_SELECTION`'s hypotheses (fixed lr, Props
    17–18; joint field convergence; Lemmas 5.1, 5.5) stay stated; the router input's positive trained RMS: P58.
  - p35: exposure: P57.
  - Infrastructure: `tools/lean_imports.py --write` exits 1 at f7ddf61eb on master's own SignStein / StepShare
    modules (redundant external imports; seen by the p30 and p33 runs).

## Verification (Lean)

Detail: `formalization.md` "Open work by todo item", one heading per number.
- **O35 interval ops unchecked against torch.** `Ival.log1p`, `sin`, `softplus`, `abs`, `sign` (core activation and
  nested-moment programs) have no Lean-vs-torch spot check; the order-one mirror skips them (no integrand reads them).
- **Sorry scan blind to cached modules.** `test_lake_build_everything` reads `sorry` from lake's replayed warnings; a
  module the artifact cache delivered replays none. Scan with `#print axioms` over every declaration instead.
- **Cut labels.** Prove every `sel` on a path from an arc's operands has its label in `besides` (`Core/Term.lean`;
  `wholeDims` / `cutKept` rely on it, unproved).
- **Zero moving leaf.** `ScalarJet.propagate` makes a zero-sign leaf nil whatever its `fixed`; gate it on `fixed` (latent:
  no moving buffer is recorded, so none starts at a known 0).
- **Onset recurrence in the core (time-calculus stage 1).** `staircase_feedback` (`Proofs/Core/TimeStep.lean`):
  - extend `staircase_collapse`'s closure conjunct (grown, history, update) to the upper / attained / bounded marks,
    which the engine's full-state convergence test reads.
- **Shampoo step bound, general matrices.** `shampoo_step_bound` is proved for gradients diagonal in a common basis;
  the operator-norm bound ≤ B on any gradients (L^ ⪰ u G Gᵀ, operator monotonicity of the square root, push-through, triangle over the momentum lags) is
  checked on the executed step only.
- **Grouped-twin premise test, tighter.** `test_a_grouped_update_rests_on_its_linear_twins_own_update_premises` fails
  only through 'change terms not anticorrelated'; alignment (SGD) and `ROW_SPACE_SHARE` (Muon, also from the capture
  certificate) reach `stated` without the twin row. Attribute each premise to the grouped op's own-update row.
- **Per-coefficient premises (narrowing).** Every coefficient is charged the derivation's whole stated list, so the
  release replicas sit at `stated`. A step's reads (`Cert.readsOf`: the rows its closure's duals weigh) are not
  premises its value rests on: they prove only the upper bound, while the lex optimum it attains rests on every row.
  Counterexample (maximise W0 then W2; rows W2 ≤ 0, P: W0 ≤ 0, W0 + W2 ≤ 0): W2's dual weighs only W2 ≤ 0, yet P
  read as W0 ≤ 5 gives W2 = −5. A positive-weight closure of earlier targets misses it too. On mlp 20 of 32 stated
  premises are read by no step (the attained side: non-lazy tensors, attained step magnitude). Sound options: charge a
  coefficient the reads of every row and disjunction of each solve it is in (core report of all-row reads), or a
  sensitivity certificate that the value is invariant to the unread rows; the first narrows only LP-free premises.
  Phase 2 (CHECKABLE premises discharged by a confirming `validate`) waits on this.
- **Retire coefficient_certificates into Core/Cert.** The core certifies 0/29 of each deep_transformer derivation's
  coefficients (residual depth tying and `vocabulary.earliest` have no core fact checker) and states as premises what
  the per-coefficient certificates prove on a box of base constants: readout coherence (generic constants), the
  Newton–Schulz band, fixed-norm eps, the depth threshold L0, Adam's eps pairing. Needs (i) a core fact checker for
  depth tying, (ii) a core positivity-on-a-box check over the attained claims' constants. Then delete cc, its
  generator, tests and Lean (keep `ActSups` / `SmoothShift`; move the expression helpers min_width / rates read).
- **P0.2 Rule-level verification.** Audit leftovers, the composition theorem's 64 open obligations (tasks 70–72).
- **P0.3 Nondegeneracy.** 16 of 121 coefficients uncertified (eight per transformer: `mu[W_q]`, `mu[W_k]`, …);
  GELU / SiLU readouts for every lr.
- **P0.4 Master Theorem.** Almost-sure beyond `StableLipAt`, engine soundness beyond one step (task 43), Adam ε → 0
  at T ≥ 2, ReLU batches, `ZdotMom`, universality, finite-width rates, VarDim moment feedback, statement length.
- **P0.7.1–7.6 General gaps.** Propagation, blocks (MoE, GQA, rectangular Ż), reuse, depth (task 57: Adam at a
  practical η₀, today ≈ 2⁻⁵³¹³), uniqueness / certification (7.5), first-step constants.
- **Audit leftovers (task 127; `cl-linus-audit` area files).** Left because each needs a design call or spans modules
  that open PRs rewrite:
  - Credit: engine-read claims with undeclared `bounds` take exact credit only when Lean finds them total; sidedness outside the Lean verdict's
    predicates is declared by hand; the AbsInt certificates' stated sets are per kind (`statedTable`, from
    `Primitive.assumes`), so op-dependent `stated()` (linear and contraction forward premises, scale's multiplier
    bounds, loaded tables) is missing from Lean (the Lean `Node` needs the op's attributes); the duration rule
    names the AdamSde / AdEMAMix response claims but computes nothing from them; `min_width` re-implements four window claims; scaling left sides are hand-typed (#20).
  - Lean: a test that every `Ops.*` has a primcheck arm or a proof from ones that do; `linter.unusedVariables false` in 43
    files; copy-paste proofs (`CoreC`, `Programs/General/X`); `lp.verify` vs `Solver.check` differential; a cache-free
    build per train; Lean-in-Python claim strings; `BOUNDED_INPUT` prose in claims (needs a Lean regen).
  - Tests: `KNOWN_DISAGREEMENTS` without pinned engine values (needs the engine side recorded per key); per-area
    claims tests that restate claims; the xfail debt line; experiments' tests in their own tree; tests on solver
    privates; monolith files; `test_xarch_smoke`'s CIFAR skip.
  - Engine: `decay_radius="init"` and dropped manifolds fall back silently (`calculus.py:219`, `:3060`: state or
    raise); `MEAN_FIELD_RATCHET` / `MEAN_FIELD_SUM` are never reported; `STREAM_OPS` is test-only; duplicated `cap`
    / `structure` properties; `solve.py`'s 50-line docstring (solve.py is being split, task 128).
  - Experiments: PROTOCOL deliverable (a)'s drift slope; `p06_jupiter` verdict labels need registered criteria;
    `coord.py` on validate's privates; ten lr-optimum fitters; six unreferenced scripts and `tools/coverage_lines.py`.
  - Structural top-20 items #1, #4–#6, #9, #11–#13, #15–#19: task 128 or the owner's.
- **`MONOMIAL_EXPONENT` has no Lean model.** The product's joint reading under the monomial premises
  (`defn.rules.ProductRules.joint_value`) is in `tests/test_rulecheck.py`'s `NOT_MODELLED_BRANCHES`: the Lean replay
  models the independence law alone.
- **Earliest-layer sweeps have no Lean model (train v51).** The rulecheck corpus checks each rule call of
  `solve.earliest_layer`'s passes (keyed with their O(1) depths), but its `sweep` query compares only the
  representative fixed point: the earliest passes hold every other op (`held`), which the Lean sweep does not model.
- **P0.8.1–8.4 Engine–formalization gap.** Coverage, one source (45 of 45 kinds generated; Python-only parts left),
  statement review per round, map follow-ups.
- **P40 / P41 open parts (task 114b).** Measure-theoretic: fixed-P entry-share convergence, Gaussian ReLU F(0), the
  small-ball transfer bounds, the scalar sign response (1) with its log-concave constants and the kernel criterion,
  tanh / GELU asymptotics. Discharge needs graph-decided fan-in independence, conditional symmetry and fixed κ, C.
- **ConcreteAttn's unreproduced `decide` failure.** #155 / #169 saw `RuleCheck/ConcreteAttn.lean:79,81,209` fail at
  60c1846 (error text not recorded); its import closure is unchanged since, and a42bbef builds it with and without the
  cache on Linux. Reproducing needs that session's command, host and log; Windows (the Windows lock wrapper) is untried.
- **Lean refactors.** Helper duplicates, TorchLean / FloatLib. → `formalization.md` "Open Lean refactors and tooling"
- **Lean module splits left (task 116).** Split `Proofs/StreamMix.lean` after #180 and `Proofs/Elementwise.lean`
  after #179 merge (open PRs change them).
- **Lean build tooling (task 109 leftovers).** A plain `lake build` does not upload (only `lean_cache.py build`
  does); `lean_cache.py` has not run on Windows (needs `R2_*` there; the lock and `.cmd` paths are untested); every warm build
  re-reads 2,408 module objects (~40 s).

- **P47 diffusion limits (task 114d).** Open in Lean (paper proofs exist): joint slow/hybrid Adam limits, slow sign
  under moving covariance, fast Adam for 0 < a < 1; the stationary-state W2 and sign-susceptibility criterion in general (need SDE convergence /
  Wasserstein theory the proofs here do not build); finite-level pieces are in FilterKernels / FilterStates / FilterWitnesses.

## Later

- **P1.7 Duration exponent γ.** → `research/adam_clock_rule.md` "Open work (from todo P1.7)"
- **P1.8, P2.16, P2.17a-b GPU validation runs** (pre-fix reruns, wd transfer, frontier rules, larger / longer runs).
  → `research/gpu_validation_queue.md`
- **P0.9 Maintenance** (seeded score_clip test, Lean module merges, G6 / UD3 / LC2; UD10 is F-1 (undeclared probe: #475), the hook review
  P-8). → `research/generality_audit.md`
- **Routed lookup row gradient.** Refuses: needs the routing's dependence on the looked-up id. → `research/generality_audit.md`
- **P0.10.5 PyPI release.** Needs the license (user decision). → `research/library.md`
- **26 Platform-sensitive execution golden.** Float round-off on another OS / torch changes thousands of rows, so
  cloud workers can't validate it; consider tolerance-based comparison for float rows.

## Open questions (not tasks yet)

Decay coherence (2026-11-24): derive whether a group's learned part is a coherent mean step over 1 / (lr wd) steps
(K_a, `experiments.step_correlation`), to replace the user's `DecayRun.coherent`.

Grown-map near identity (findings 2026-11-10): Bai–Yin / sign-operator asymptotics, init factors and the sandwiched
gate term on one event over depths. Matrix optimizers
(findings 2026-11-19): SOAP's noisy full-rank regime (Adam in a fixed rotation) as a derived reading; the spectrum of
sgn(zᵀDw) for geometric lags, which would place AdaMuon's flat-window crossover; Lean: the k = 2 kernel identity in
Abel form, SOAP's step one at any rank, the stale-basis algebra, the kernel lower bound, its spectrum at ℓ = 1 and
k = 2. Break-it on #352 (2026-11-20): AdaMuon's fixed-count rows (k >= 2, or momentum; also a count capped by distinct
inputs) carry rank-one exponents with `SIGN_TERM_COUNT`'s flat window stated but recorded as no step-one crossover;
Shampoo at e_left + e_right = 1/2 has no roundoff control on a rank-deficient or float32 gradient; the roundoff floor's
crossover reads eps / s_typ, not eps / ||G||_op (they differ off a flat spectrum); blocked SOAP's floor reads the whole
fans (over-stated); AdaMuon "auto" refuses a count growing below the fans (was "full").
Measured at the grown-map operator (executed ||ΔW||_R over μ N^gain, #350): AdaMuon at one use per step, step 2,
1.02 / 2.10 / 4.08 at n = 64 / 256 / 1024 (∝ √N, as `SIGN_TERM_COUNT` reads two terms; undeclared counts still read
"full"; 0.35–0.39 by step 5; step 1, 1.6 / 3.2 / 6.4, is the stated `sign_rank_one_step` lift); SOAP at a full-rank
batch (B = n), 1.05 / 1.30 / 2.05 at n = 128 / 512 / 2048 (cause open; a Marchenko–Pastur gradient spectrum is not
flat, the noisy regime `EIGENBASIS_DIAGONAL_GRADIENT` excludes).

Nonlinear lr transfer, HDiT merge / split and four-axis transfer, the CNN lr grid, Proposition 4, unbriefed moonshot
follow-ups. → `research/open_questions.md`
