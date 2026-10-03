# Todo

Prioritised. Each item lands as its own commit with tests and, where it changes what the engine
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

## P0 — generality and verification (in progress)

1. **Generality audit and refactor.** Find every place the engine names an architecture, a layer role
   or an optimizer outside its own rule, and remove it. A read-only audit is running. Known so far:
   - an op registry: a primitive is one class with forward / delta / backward / param_activation /
     execute / claims, instead of ~60 `kind ==` branches across rules.py, torch_model.py, solve.py,
     frontend.py and torch_precond.py;
   - optimizer execution dispatched on the calculus transform (a registry keyed by transform class),
     with no `direction == "muon"` branches;
   - assumptions as typed enums, not strings (done: `assumptions.py`);
   - the nGPT residual-step init heuristic and the normalised-residual exemption in solve.py move into
     the primitive.

   **Audit done (2026-10-01).** The exponent core (graph, solve, calculus algebra, sde) is general.
   Violations:
   - one primitive in ~9 files and ~150 `kind` dispatch sites;
   - optimizer semantics in 4 places, already drifted;
   - "hidden" decided by a fan-growth proxy, which breaks for LoRA and routers (resolved 2026-10-02: treatment
     follows the operator's geometry by design, so a LoRA A or a router is treated by its fans, like a head);
   - Sphere vectors hardcoded to Adam;
   - causal attention, one-hot inputs and the residual-stream structure hardwired in execution;
   - frontend pass-throughs with wrong semantics (cos / sin / log, BatchNorm, pooling);
   - ~~test fixtures imported by the claims' certificate modules~~ (done: the certified graphs and CLIs are in
     tools/solver_certificates.py and tools/coefficient_certificates.py; the compatibility shims are gone, only the
     `python -m` CLI entries remain, delegating to tools/);
   - bug: `Shape.blocks` ignores the stream's depth Mono.

   Refactor plan:
   - **Steps 0-5 (running; refactor lead)**, touching execution / frontend / walk:
     - behaviour-dump golden test, extended to execution;
     - an optimizer execution registry keyed by transform;
     - a per-group lr-free walk filter;
     - execution + structure registries, input encodings, a softmax mask attribute;
     - frontend correctness and depth detection;
     - test code moved out of the package.
   - **Steps 6-11 (wait for the formalization team to free rules.py / calculus / claims):**
     - ~~a theory registry: one `Primitive` class per op~~ (done 2026-10-02: `tensor_engine/primitives/`, one
       module per op kind with its theory (rules, claims, stated assumptions), structure (stream role,
       carried inputs, multiplier parameters, own-component propagation), onset and provenance rules, execution,
       Tensor Programs limit and its `Graph` builders; `rules.py` keeps the shared helpers and dispatches;
       findings 2026-10-02 "Generality refactor: fixes (registry)"). Left outside the primitives: see the
       registry findings entry;
     - ~~Transforms owning all their semantics (exponents, vector rule, filter, correlation map,
       execution)~~ (done 2026-10-02: param groups carry the transform; Muon's execution knowledge in
       `newton_schulz.py`; the TP limit's update rules are a registry keyed by transform class);
     - ~~`roles.py` (input / hidden / readout from structure) and Sphere split into Manifold +
       Assignment, with HyperP's assignment as preset data~~ (done 2026-10-02, by design differently: no role
       labels; `param_geometry` describes each operator (input norm, fans' growth), `calculus.Assignment` is
       predicates on it, presets in `geometry.py`; findings 2026-10-02). Open: `claims/coefficient_certificates.
       _transform` still maps optimizer names to "sgd"/"adam"/"muon" (formalization team's module: read
       `Chain.transform_for` instead);
     - nGPT residual as norm∘lerp;
     - typed Assumptions (done 2026-10-02: `tensor_engine/assumptions.py`, one `StrEnum` per vocabulary:
       `Structure`, `Coherence`, `Propagation`, `GradientScale`, plus `Beta` for a fractional coherence;
       `rules.Channel`, `sde.Regime`. Strings are still accepted and validated; unknown values raise);
     - stated assumptions (`assumptions.Stated`, `Derivation.stated`): the softmax primitive (spread attention,
       K_eff ~ K) and the Orthogonal transform (flat singular spectrum over the update's rank) declare theirs
       (findings 2026-10-02). Transform side done 2026-10-02: `Transform.assumes`, `calculus.FLAT_SPECTRUM` on
       Orthogonal, `derive_for` fills `Derivation.stated`, Rotated checks spread in [0, 1]. Primitive side done
       2026-10-02: `Primitive.assumes` (softmax / attend: spread attention; norm; contract);
     - ~~per-op keys / positions replacing the global `Graph.seq` / `positions`~~ (done 2026-10-02: builders take
       ``keys=`` / ``positions=`` / ``dilution=``; the graph's values are only their defaults; `validate` draws
       inputs from their encodings and needs no tokens or "seq" axis);
     - ~~claims `used_by` generated from the registry~~ (done 2026-10-02: `tensor_engine/claim_readers.py` finds the
       functions of the primitives, the rule helpers and the transforms that name each claim; the generated Lean
       prints them as "Read by (generated)" under the hand-written "Used by", which still names `rules.forward` etc.,
       now dispatchers); compatibility shims removed (`rules._l2_shift`, the certificate modules').
2. **Rule-level verification** (formalization lead, workstream E). A Lean model of the IR, each op's
   exponent rule as an executable Lean function proved sound from its claims, and a graph-level
   soundness theorem. Plus a differential test of `rules.py` against the Lean rules on the behaviour
   dump. Both real engine bugs so far were rules applying correct facts wrongly.
   Round 4 (docs/formalization.md): the trained 2-layer MLP (Adam, Muon) without gradient independence, the update
   actions and the attention / residual bundles from claims, the size convention fixed. Round 5: the trained pre-norm
   stack with depth growing (α = 1 unconditional, α = ½ under the explicit HDEPTH hypothesis; `prop_depth_alignment` is
   now a stated assumption), the trained attention block (head_dim growing; heads growing with per-head bounds as
   hypotheses), a nonzero-history MLP witness, column lookups with a growing one-hot dim (bug fixed). Open: a Gaussian
   attention witness with nonzero attention weights and the norm-input lower-bound event's probability; per-head
   concentration for growing heads; HDEPTH derived from structure and α = ½ with a nonzero history; Muon / norm gains /
   attention in the trained stack; rank-capped Muon; sign coherence for positions > 1 (engine finding 6).
3. **Nondegeneracy through primitives** (workstream F):
   - positivity lemmas that compose at init;
   - analyticity plus engine-generated interval certificates checked in Lean for training
     ("Θ(1) from step k").
4. **Tensor Programs Master Theorem, staged** (workstream D):
   1. single-matrix Gaussian conditioning;
   2. NETSOR in probability;
   3. NETSOR⊤;
   4. training (TP4).
   Plus the remaining L2/L3 items in `docs/formalization.md`. Round 4 added batches (SGD, Adam, Muon), Adam + relu,
   norm, residual, attention programs, degree-p tests, no-atom, rates. Round 5: pre-norm residual programs, several
   heads with a trained embedding, Adam + relu for any β1, finding 9 proved for steps 0/1. Open: Adam in the attention
   and norm programs; ε = 0 and α ∈ [½, 1) depth-uniformity for pre-norm; scores at step ≥ 2; singular-Gram batches;
   TailUI for non-rank-stable programs; the initial-weight law in network form.
5. ~~TP limit calculator + derived alignment~~ (done: `tensor_engine/tp/`, `provenance.py`; findings
   2026-10-01). Open:
   - wire `provenance.init_coherence` into `rules.forward` (tied heads, shared QK: wrong rules under
     unit scaling). Executor side done 2026-10-02: unit scaling's base multiplier is per use, so a tied
     embedding and head both start at unit scale (findings "Generality refactor: fixes (registry)");
   - choose Muon's rank regime (flat vs `rank="one"`) from batch x positions vs width;
   - r^-1/2 fluctuation corrections after init;
   - longer-horizon depth checks in the limit.
   - `unit_scores` (independent Q/K, growing head_dim, unit scores): the limit says scores grow ~ r^1/2 at
     step 2, but finite width shows none up to r = 64 over 3 steps (RMS ~1.1-1.4). Either a tiny coefficient
     or the limit is wrong there: investigate.
6. **Cross-architecture validation** (agent running; the project's end goal):
   - lr transfer on ViT, MLP-Mixer/CNN and LoRA through the frontend;
   - lr-free (anytime, DoG) vs Prodigy, AdamG and tuned AdamW;
   - 3 seeds, held-out selection.

7. **Next formalization rounds: general gaps** (from an external review, 2026-10-03, which started from a
   dispute about GQA-μP's rules). Each gap affects the whole engine; GQA is only one test case. Each item lands with
   an engine change, where it changes a rule, plus a differential test, so the proofs check the shipped code.
   **Pre-register:** record the engine's current prediction before the proof exists. Any rule an item changes is then
   a dated finding, not a quiet patch.
   1. **Derive the propagation reading instead of choosing it** (highest leverage; `Assumptions.delta_propagation`,
      SPECTRAL vs INDEPENDENT, is a hand-picked knob).
      - The master theorem already splits a fixed W₀ acting on a change into two parts: an independent part with
        the CLT gain, and the part built through W₀ᵀ, which gets the coherent gain (`netsor_yang_zdot`, Stein c*).
      - Rule-level claim: exponent(W₀ Δx) = max(CLT gain · |Δx|, coherent gain · |W₀ᵀ-built part of Δx|), proved
        sound from the Ż theorem.
      - `provenance.py` carries the *size* of each transpose-built part, not only whether it exists.
      - Should explain engine finding 7 (readouts need the spectral reading: their input change is mostly built
        through W_outᵀ) and finding 8 (tied blocks). Should fix item 5's tied heads and shared QK, and the
        rank-deficient shared weights in grouped / multi-query attention, which the spectral reading overstates
        by ~√r.
   2. **Rectangular weights and per-head blocks in the master theorem.**
      - Now: square n×n matrices, and attention with head_dim = n at a fixed head count. Real transformers keep
        head_dim fixed and grow H ∝ n.
      - Extend the resampling law and NETSOR⊤+ to dimension classes n_a = ρ_a n (rectangular weights, expansion
        ratios) and to fixed-size per-head coordinate blocks (per-head softmax). Redo the attention-heads limit as
        H → ∞.
      - Also covers GQA / MQA, MoE experts and conv channels.
   3. **Weight reuse and Adam coherence** (the gradient-side twin of 7.1). A reused weight's gradient sums over its
      uses: positions, repeated K/V heads, tied embedding and head, shared QK, tied blocks, tokens routed to one
      expert. That sum's coherence sets the rules.
      - The sign-coherence law (fan_in / √P_eff) rests on the hypothesis `sign_coherent_actions` (engine finding 6).
      - Prove the sign / Adam update's action on a reused weight with batch and positions > 1 (piecewise and
        AdamBatch machinery). Derive P_eff, or what replaces it. Also closes item 2's "sign coherence for
        positions > 1".
   4. **Limits along axes other than width.** Every Lean limit is a width limit; depth has only one-step bounds at
      α = 1.
      - Template: width limit at a fixed second axis k, then prove the limit object is Θ(k^e) with e the solver's
        exponent.
      - First cases: depth for α ∈ [½, 1) (the CompleteP vs Complete(d)P question), then sequence length → ∞
        (listed as uncovered), then groups, heads and experts.
   5. **Is the parameterization unique? (cheap; first).** The solver's answer is unique by construction, because
      its priority order breaks ties. Certify per graph which exponents the stability and maximal-update
      constraints fix on their own, up to the abc gauge (an LP dual certificate). List the free directions that the
      order resolves, and report them as undetermined (CLAUDE.md "Theory-only engine").
   6. **O(1) constants from the limit.** Exponents cannot settle per-group lr constants (open question:
      ~5x spread), unit-scaling constants, or constants such as GQA's.
      - Once 7.2 and 7.3 land, each primitive's step-1 (and step-T) limit is an explicit Gaussian-expectation
        recursion. Add a claim family for each primitive's and transform's limit coefficients (forward, backward,
        update; e.g. a sign step's E|Z| = √(2/π)), proved in Lean and computed by the engine. Turn them into
        per-group function-space lr constants.
      - Experiment: do theory-derived per-group constants remove the spread? Step-1 constants may not predict
        long-horizon optima.

8. **Close the gap between the engine and the formalization** (2026-10-03 review). Today the Lean rule model is a
   second implementation of `rules.py`, tied to it by a differential test (~45-60k queries), not by construction.
   Coverage is voluntary: the model has 19 op kinds, master has 22 primitive modules, and `frontier-arch` adds ~14
   with no model entries.
   1. **Coverage gate (now; before or with the frontier merge).** A test fails when a registered primitive or
      transform has no Lean rule-model entry, or no differential-test queries. This is the same policy as
      `Primitive.conformance_case`. Then add the frontier primitives to the model.
   2. **One source for the rules.** Write each primitive's exponent rule once, in a small rule language (exponent
      arithmetic, max / sum over terms, channel emits), and generate both the Python rule and the Lean model from
      it, as the claims already are. "The engine is what we proved" then holds by construction.
   3. **Statement review in every formalization round.** Lean checks proofs, not statements; rounds 3 and 5 shipped
      vacuous or near-vacuous headline statements. Before a round lands, an adversarial reviewer answers for each
      headline theorem:
      - what exactly it bounds (executed values or the model's decomposition; almost surely or on an event);
      - which hypotheses could fail at Gaussian init;
      - whether the witness is nondegenerate.
   4. **Formalization map.** For each Lean area, which engine computation or stated assumption it verifies, through
      which bridge (claims, rule model, differential test, TP comparison). Areas that verify nothing the engine uses
      are labelled research. Input to the maintenance pass (item 9).
9. **Maintenance pass** (2026-10-03; plan being drafted). Faster, leaner, no dead code, losing nothing: behaviour dump
   byte-identical, no test assertion or Lean theorem lost, experiments cited in docs kept. Superseded features
   (schedule-free on the sphere, `CurvatureFeedback`) are the user's decision. Runs after `frontier-arch` merges;
   items touching cloud wave-1 files (`docs/cloud_tasks.md`) wait for those PRs.

- ~~Frozen (non-trained) parameters~~ (done 2026-10-02: `Param.trainable` / `Graph.freeze`, frontend reads
  requires_grad; findings 2026-10-02 "Frozen parameters"). ~~Pretrained frozen parameters~~ (done 2026-10-02:
  `Graph.freeze(pretrained=True | optimizer)`, `trace(pretrained=...)`; findings 2026-10-02 "Pretrained frozen
  parameters"). Open:
  - ~~Solver order for representative blocks~~ (done 2026-10-02: a stream's change is maximised before the block
    that reads it, `solve._objective_order`; findings 2026-10-02 "Unrolled maximality order").
  - ~~Re-run the LoRA experiments on GPU~~ (done 2026-10-03: adapter rules are unchanged by the pretrained
    declaration, so results are identical; the +0.21 lr-free gap is not the frozen base; findings 2026-10-03).
    Next: the engine gives A init std n^-1 (fixed fan-out, the readout geometry), while reference LoRA uses
    n^-1/2. Test whether this starves the adapter path early: a coordinate check at 100+ steps, and the same runs
    with A at Kaiming init. If it does, find what the theory misses rather than overriding A's init.
  - The last block's c_out adapter (A and B) changes ~n^-1 slower than predicted in every LoRA arm, including the
    fully trained muP null (coordinate checks, findings 2026-10-02): unexplained.
  - ~~`solve.MAX_STREAM_ITERATIONS` = 20 can stop a slowly converging stream early~~ (done: 200; the Lean sweep reads
    the cap from the test; a contrived graph needs ~40 sweeps, `tests/test_stream_sweeps.py`).
  - Free multipliers (`graph.scale(x)` without a factor) are re-derived for a fine-tuning graph although, for a
    pretrained network, they are part of its function: pin them to the pretraining derivation's (none occur in the
    traced models yet).
  - `rules.forward` of a linear op with a random part ignores its grown part, so a pretrained head's init logits are
    reported n^-1/2 (they are O(1)); changes and gradients include the grown part.
  - The TP limit cannot represent LoRA's adapters: A's CLT init makes A x an O(1) Gaussian fluctuation (LLN limit 0),
    so in the limit the adapters never move. Representing fixed-dim CLT outputs as random variables would close it.

- **Dropout** (done 2026-10-03: `primitives/dropout.py`, noise channels via `rules.noise_assumptions`,
  `Derivation.noise_ratio` / `noise_target`; findings 2026-10-03 "Dropout scaling derived"). Open:
  - frontend: trace `nn.Dropout` / `F.dropout` (p > 0) and drop-path as dropout ops instead of the identity (traced
    graphs then gain noise reporting; their rules do not change at a constant rate);
  - the TP limit (`Primitive.limit`) and nondegeneracy rows for dropout graphs;
  - A1 vs A2 at alpha = 1: harden the transfer sweep (finer grid around p*, lr retuned per depth, a task where a
    moderate p is optimal, a transformer); if A2 holds, decide whether the engine's default desideratum should be
    the stream's ratio;
  - attention-probability dropout (mask on the softmax output: its noise averages over keys) and its seq-length
    rule.
- ~~**P0.7.5 Is the parameterization unique?**~~ (done 2026-10-03: `tensor_engine/uniqueness.py` (`report`,
  `undetermined`), uniqueness certificates in `claims/solver_certificates.py`, Lean `uniqueness_certificate` +
  `Solver.<Name>.unique` for 10 derivations; draft findings `docs/findings_uniqueness_draft.md`). Answer: no. Face
  uniqueness holds but is vacuous (every reported exponent is an objective), and order independence fails in every
  single-axis solve. Width: a rescaling gauge between consecutive layers (upstream first = "hidden tensors Θ(1)").
  Depth: α = 1 vs α = ½ is the order block-mu-before-multiplier ("blocks not lazy"). Open:
  - state both implicit desiderata explicitly (nondegeneracy lower bounds; branch non-laziness) and re-certify;
  - `derive` should flag undetermined objectives (or record the order's choice in `Derivation.stated`);
  - explain GQA's determined attention multiplier on depth alone, and nGPT's bounded `sigma[unembed]` width
    trade-off.
- `constants.gaussian_mean` / `act_rms` (120-node Gauss–Hermite) are inaccurate for input_rms ≳ 4: kinks at scale 1/r
  fall between nodes (r = 10: act_rms('tanh')² = 0.954 above the proved bound 0.930, true 0.921; E tanh'² 0.0095 below
  the proved bound 0.0499). Unit scaling calls them at rms ≈ 1 (error ~1e-10), so nothing current is affected; use a
  composite / rescaled rule before any large-rms use (`tests/test_claims_act_lower.py` records it). Found by round 2.

## P1 — the lr-free recipe

7. **Duration exponent gamma** (findings: theory + hardened eval).
   - The anytime gap to per-length tuned cosine grows with T (≈0 at 2k, 0.008–0.015 at 8k) because the
     decay exponent should equal gamma, the horizon exponent of the tuned peak lr. gamma is a landscape
     quantity, estimated ~0.36 vs the engine's 1/2.
   - Running: the alpha sweep (`anytime_alpha.py`) and the gamma measurement (`peak_horizon.py`).
   - If confirmed: `sde` reports the D exponent as undetermined / a measured structural input (also in
     the fixed-horizon rule lr ~ sqrt(B) D^-gamma), and anytime uses alpha = gamma.
   - Then: how to measure gamma online from the run itself (structural probe), so it stays lr-free.
8. **Rerun key pre-fix results with 3 seeds** (everything before commit dc7c72e had embeddings at
   1/sqrt(V)): geometry presets, calculus-derived transfer (incl. SOAP's measured spread), per-group
   constants, depth coherence. Rerun `calculus_transfer` SOAP at base eps >= 1e-5: it ran at 1e-8
   (eps / ||G||_F ~ 4e-9, below float32 resolution), so the measured spread (0.75, 0.2) and drift may be affected.
9. **Averaging power r from theory.** It is constant in the noisy-quadratic analysis (set by bias lag vs
   the (r+1)^2/(2r+1) noise cost). Derive its value, or justify measuring it.
10. Momentum and beta2 under the anytime rule (1 - beta ~ 1/t applies to optimizer EMAs too): test.
11. Older lr-free variants (schedule-free on the sphere, curvature feedback, confinement-rate decay)
    are superseded by the anytime recipe. Revisit only if the anytime recipe fails somewhere.
11a. **Confinement detector follow-ups** (findings 2026-10-02 exact null; 2026-10-03 derived schedule):
    - Done 2026-10-03: window 3 filter memories, a check per memory, first window after one memory
      (`walk.confinement_schedule`); it fires at different steps (70-320) across tasks, widths, batch modes and
      start angles, never at its first check except with a start angle 10x the default (findings). Settling delay removed.
    - **Adam's early-step preconditioner** (the null takes the preconditioner statistics as constant; its first ~10 steps
      are sign-like): the window from step 0 moves 1.75% less than the null for the Adam head. Model it in the
      transform's rule (the calculus), then the first window may start at step 0 (first check 3 m = 60, not 80).
    - **The earliest measurable confinement is not the best switch** (anytime eval, d_model 128, 3 seeds, findings
      2026-10-03): forced switch at 100 / 140 (the derived detector) / 175 / 250 gives gaps to tuned cosine at 8000 of
      +0.020 / +0.016 / +0.013 / +0.013. After the switch eta = eta0 sqrt(t0 / t): a later switch is a higher lr level.
      The long-horizon gap is the level / decay-exponent question (gamma measurement, item 7), not detection timing.
      Decide whether the detector should wait (a derived "settled" criterion: statistic at its null-implied floor, not
      its first 3-sd crossing) or whether the level should be set another way; cheap test: the same eval across r_eps.
    - Cadence m (20 steps) vs 5: a check every 5 localises the onset to 5 steps (text stream width 1: 125-130 vs 140);
      the eval says finer localisation is not what matters; keep m unless the settled criterion needs it.
    - DoG's onset depends on the start angle r_eps (t0 70 to 320 for r_eps 10x to 0.1x): the earlier "insensitive over
      10x" refers to the final loss; check that with the derived switch (anytime eval across r_eps).
    - DoG's walk (`walk.noise_walk`) still uses the shape-independent orthogonalisation table (off by
      up to ~2% at 32-64 wide matrices); move it to the per-shape map if DoG's ~1% matters.
    - Claim `confinement_null_spread` (sqrt(2 / D)) no longer describes the detector's spread; the
      formalization lead should state the per-matrix first-order spread (Wishart model) instead.
    - The spread model treats the steps' fourth moments as those of normalised Gaussian vectors; it
      matches Muon at 64-344 wide matrices within 5%, but is untested for sign (Lion) steps.
    - The null sd shrinks as sqrt(2 / D): at d_model 512 the mean must be right to ~0.005%. Derive a floor
      for the null's own accuracy (O(1/D) terms, spread model, measured-map error), or a threshold that
      does not tighten past it (real confinement moves the statistic by 2-15%).
    - Maps of transposed shapes are measured twice (orthogonalisation is transpose-equivariant); let the
      transform say so (`Transform.transposed`-style) and share them.

## P2 — connect to reality

12. **Probe-measured structural inputs.** The frontend measures, from one or a few forward/backward
    passes, and annotates the IR:
    - P_eff (and its growth with width);
    - position correlation beta;
    - gradient noise scale;
    - SOAP's spread;
    - Muon's effective rank, set by the decay of the gradient's singular spectrum (`Orthogonal` assumes a
      flat spectrum over min(R, fans), `calculus.FLAT_SPECTRUM`; findings 2026-10-02), like SOAP's spread;
    - gamma (item 7);
    - attention's effective number of keys K_eff = 1 / sum_k p_k^2: the softmax / attend rules assume spread
      attention (K_eff ~ keys, `assumptions.SPREAD_ATTENTION`); sharp heads and attention sinks at long
      context have K_eff ~ O(1), where the rules under-estimate (findings 2026-10-02, spread attention).
    These are inputs to the theory, like shapes, never fitted rules. Goal: predict HDiT's drift.
13. **Parameter gradients summing over positions** (audit item 11): model it, and reconcile it with
    the batch axis in `sde.py` (eps ~ B^-1/2).
14. Rule findings to settle with evidence (formalization lead, workstream A):
    - gain / lerp deltas' second-order terms;
    - concat part sizes;
    - softmax derivative's 1/T under sharp attention;
    - contract backward with dependent values;
    - norm backward's radial over-estimate.
15. Validate the final-norm epsilon finding (large width; low priority) and the batch/token epsilon
    disagreement with Complete(d)P (B and D grown together).
16. Weight-decay principle: derive it (equilibrium radius = init scale) rather than hardcode
    lr·wd invariant; validate with a wd-transfer sweep.
17. Input norm types (one-hot vs dense RMS) in the IR, with operator norms per layer from them. The
    executor's base constant is fixed; the engine side still assumes O(1) inputs. Vocab as a scaling
    axis; the u-muP vs muS embedding-lr question.

17a. **Validate the frontier rules in training** (GPU; after `frontier-arch` merges). So far the replicas have
    coordinate checks and one lr-transfer run. Next:
    - width transfer of update-RMS-matched Muon with one shared lr (the engine predicts drift ~ n^-1/2 for hidden
      matrices) against engine rules;
    - mHC's depth prediction: mixing updates grow ~ L^1/2 under a constant gate, measured past 8 blocks;
    - transfer along the experts axis;
    - Block AttnRes: no depth factor needed.
17b. **Larger and longer runs.** Every validation so far is width ≤ 1024, ≤ 3000 steps (8000 for anytime), on
    small tasks. Pick one GPT-style run on real text that is as large and long as the single GPU allows. Check that
    transfer, the lr-free gap, and the gap's growth with length hold there.
17c. **Refresh `findings.md` "Current beliefs"** (dated 2026-10-01; it predates rounds 4-5, the uniqueness
    certificates, the cross-architecture results and the frontier work). It is the one place a reader should be
    able to trust.

## P3 — larger refactors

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
  of `formal/` on this machine.

- **Primitive hook review** (at the frontier merge). `frontier-arch` adds base-class hooks: `copy_axes`,
  `deferred_inputs`, `visible_keys`, `keeps_history`, `bilinear_score`, `homogeneous`, `traced`,
  `conformance_case`. Each is general in principle, but the hook count grows with each architecture family. Check
  whether a smaller set of concepts (e.g. one description of which axes an op reads, sums and keeps) subsumes them.

18. **O(1) constants.** Per-group constants matter (~0.05 nats; pre-fix). Need a theory that includes
    the long horizon, or online estimation of a few per-group scalars.
19. **Codegen**: emit a patched `nn.Module` + param groups directly.
20. Envelopes for init scales (sigma is still pinned to per-axis values).
21. SOAP's spread from theory (the gradient covariance spectrum) or from the probe (item 12).
22. SOAP's rank-one rule needs eps / ||G||_F above float32's noise (findings 2026-10-02; the conformance failure was
    the harness's base eps 1e-12, now `validate.BASE_EPS = 1e-4`; SOAP passes). Stated as
    `calculus.DAMPING_ABOVE_ROUNDOFF` on two-sided rank-one `Rotated`. Open: a dtype-aware damping floor in the
    executor relative to ||G||_F (a numerical constant, not a fitted one; a clean floor needs ~sqrt(n) u ||G||_F,
    which starts to damp genuine dense coordinates near n ~ 4096 in float32): decide with evidence.

## Done (recent)

- Optimizer calculus.
- Hardening:
  - conformance tests;
  - attention backward fix;
  - embedding-constant fix;
  - batch rules from the calculus.
- Honest confinement detector; derived noise walk; one param-group builder.
- Confinement detector's schedule derived from the walk (2026-10-03; findings): window, cadence, first check; fires at
  different steps across conditions; validated on the shipped path.
- Confinement detector's null derived exactly (2026-10-02): the executed walk on each matrix's sphere,
  per-matrix ratios with inverse-variance weights, the null sd from each matrix's own spread, Muon's
  correlation map measured at the matrix's shape (findings).
- Formalization round 1: about 150 theorems, LP certificates, differential tests.
- Sigmoid rule fix.

## Open questions (not tasks yet)

- Merge/split under-updating in HDiT with independent level widths.
- CNN lr grid not bracketed.
