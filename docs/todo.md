# Todo

Prioritised; open work only (completed items are in `docs/done.md`; item numbers are kept stable because
other docs cite them). Each item lands as its own commit with tests and, where it changes what the engine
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

1. ~~Generality audit and refactor~~ (done 2026-10-02; `docs/done.md`). New architectures keep testing it: see the
   primitive hook review (P3).
2. **Rule-level verification** (formalization lead, workstream E). A Lean model of the IR, each op's
   exponent rule as an executable Lean function proved sound from its claims, and a graph-level
   soundness theorem. Plus a differential test of `rules.py` against the Lean rules on the behaviour
   dump. Both real engine bugs so far were rules applying correct facts wrongly.
   Rounds 1-5 done (`docs/done.md`, `docs/formalization.md`). Open: a Gaussian attention witness with nonzero attention
   weights and the norm-input lower-bound event's probability; per-head concentration for growing heads; HDEPTH
   derived from structure and α = ½ with a nonzero history; Muon / norm gains / attention in the trained stack;
   rank-capped Muon; sign coherence for positions > 1 (engine finding 6). Coverage of new primitives: item 8.
3. **Nondegeneracy through primitives** (workstream F):
   - positivity lemmas that compose at init;
   - analyticity plus engine-generated interval certificates checked in Lean for training
     ("Θ(1) from step k").
4. **Tensor Programs Master Theorem, staged** (workstream D):
   1. single-matrix Gaussian conditioning;
   2. NETSOR in probability;
   3. NETSOR⊤;
   4. training (TP4).
   Plus the remaining L2/L3 items in `docs/formalization.md`. Rounds 4-5 done (`docs/done.md`). Open: Adam in the
   attention and norm programs; ε = 0 and α ∈ [½, 1) depth-uniformity for pre-norm; scores at step ≥ 2;
   singular-Gram batches; TailUI for non-rank-stable programs; the initial-weight law in network form.
5. **TP limit calculator follow-ups** (the calculator is done: `tensor_engine/tp/`, `provenance.py`). Open:
   - wire `provenance.init_coherence` into `rules.forward` (tied heads, shared QK: wrong rules under
     unit scaling). Executor side done 2026-10-02: unit scaling's base multiplier is per use, so a tied
     embedding and head both start at unit scale (findings "Generality refactor: fixes (registry)");
   - choose Muon's rank regime (flat vs `rank="one"`) from batch x positions vs width;
   - r^-1/2 fluctuation corrections after init;
   - longer-horizon depth checks in the limit.
   - `unit_scores` (independent Q/K, growing head_dim, unit scores): the limit says scores grow ~ r^1/2 at
     step 2, but finite width shows none up to r = 64 over 3 steps (RMS ~1.1-1.4). Either a tiny coefficient
     or the limit is wrong there: investigate.
6. **Cross-architecture validation** (first pass done, `docs/done.md`; the project's end goal). Open:
   - LoRA: anytime trails tuned SP by ~0.21 and the sphere geometry hurts; not the frozen base. Next: A's init
     (frozen-parameter item below);
   - HyperP's small systematic negative lr drift on every vision task (-0.18 to -0.28 octaves per doubling, width
     and depth; findings 2026-10-03);
   - the frontier replicas (P2.17a) and larger / longer runs (P2.17b).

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
   5. ~~Is the parameterization unique?~~ (done, `docs/done.md`). Follow-ups: "P0.7.5 follow-ups" below.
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
   1. **Coverage gate** (gate done 2026-10-03: `tests/test_rulecheck.py::test_every_kind_is_modelled_or_listed`; every
      registered kind and activation is modelled or in an explicit not-yet-modelled list). Open: model the listed
      frontier kinds (14) and activations (3) and the linear's routed branch, with differential-test queries, and
      extend the gate to the calculus transforms (UnitRMS, Balanced, ScoreClip are not in the model).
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
   byte-identical (except for removed features), no test assertion or Lean theorem lost, experiments cited in docs kept.
   **User decision 2026-10-03:** remove the superseded features:
   - schedule-free on the sphere;
   - `CurvatureFeedback` / `eta_override` / `virtual_radius`;
   - `ChainOptimizer`;
   - the τ_r confinement experiment;
   - experiments that reimplement shipped code (port the ones still cited);
   - experiments behind retracted claims.

   Findings entries whose code goes get a restore pointer to the removing commit. Must-fix defects the audit found:
   - the axiom scan accepts any axiom other than sorryAx;
   - the orphan `Proofs/AttentionLimit/NetGenEq.lean`;
   - the frontend maps `detach` to the identity;
   - a group naming no transform silently runs Adam;
   - `test_prodigy` skips silently, and `mpmath` is undeclared.

   Runs after `frontier-arch` merges; items touching cloud wave-1 files (`docs/cloud_tasks.md`) wait for those PRs.

- **Frozen / pretrained parameters: open** (done parts in `docs/done.md`):
  - LoRA's A init: the engine gives std n^-1 (fixed fan-out, the readout geometry), reference LoRA n^-1/2. Test
    whether this starves the adapter path early: a coordinate check at 100+ steps, and the same runs with A at
    Kaiming init. If it does, find what the theory misses rather than overriding A's init.
  - The last block's c_out adapter (A and B) changes ~n^-1 slower than predicted in every LoRA arm, including the
    fully trained muP null (coordinate checks, findings 2026-10-02): unexplained.
  - Free multipliers (`graph.scale(x)` without a factor) are re-derived for a fine-tuning graph although, for a
    pretrained network, they are part of its function: pin them to the pretraining derivation's (none occur in the
    traced models yet).
  - `rules.forward` of a linear op with a random part ignores its grown part, so a pretrained head's init logits are
    reported n^-1/2 (they are O(1)); changes and gradients include the grown part.
  - The TP limit cannot represent LoRA's adapters: A's CLT init makes A x an O(1) Gaussian fluctuation (LLN limit 0),
    so in the limit the adapters never move. Representing fixed-dim CLT outputs as random variables would close it.

- **Dropout: open** (the primitive is done, `docs/done.md`):
  - frontend: trace `nn.Dropout` / `F.dropout` (p > 0) and drop-path as dropout ops instead of the identity (traced
    graphs then gain noise reporting; their rules do not change at a constant rate);
  - the TP limit (`Primitive.limit`) and nondegeneracy rows for dropout graphs;
  - A1 vs A2 at alpha = 1: harden the transfer sweep (finer grid around p*, lr retuned per depth, a task where a
    moderate p is optimal, a transformer); if A2 holds, decide whether the engine's default desideratum should be
    the stream's ratio;
  - attention-probability dropout (mask on the softmax output: its noise averages over keys) and its seq-length
    rule.
- **P0.7.5 follow-ups** (uniqueness certificates done, `docs/done.md`; the order decides hidden-tensor scale and α):
  - state both implicit desiderata explicitly (nondegeneracy lower bounds; branch non-laziness) and re-certify;
  - `derive` should flag undetermined objectives (or record the order's choice in `Derivation.stated`);
  - explain GQA's determined attention multiplier on depth alone, and nGPT's bounded `sigma[unembed]` width
    trade-off.
- **Frontier architectures: open** (the primitives, replicas and first validation are done, `docs/done.md`; findings
  2026-10-03 "Frontier architectures"). Rule-model coverage of the new kinds: P0.8.1.
  - **Open, MoE:**
    - per-expert P_eff (k/N of the positions) for Adam's sign coherence; it must stay ≥ 1, so it is kept at the
      graph's positions for now;
    - hash routing (selection by a frozen token table);
    - Quantile Balancing / aux-free bias updates in the executor;
    - the granularity axis in the replicas.
  - **Open, mHC:**
    - track the streams' deviation scale in the IR (it tightens dM·dX and the read / mixing gradients, now measured
      0.3-1.9 below the bound);
    - single-pass mHC (a read with the previous sublayer's coefficients, across a block boundary);
    - `frontend.multiplier` along depth axes;
    - measure the predicted L^1/2 growth of the mixing's updates under DeepSeek's constant alpha_res.
  - **Open, delta rule:**
    - mixers report diluted transpose-reuse coherence to downstream weights. A readout after a read along the head
      dim is measured n^-0.6 against Θ(1);
    - derive the effective memory from the decay's and erasure's scales;
    - the KV correlation for long memories (scores' coherent part, slope 0.76 for memory = T);
    - Lean executable ops and a differential test for the scan.
  - **Open, compression:**
    - the indexer's auxiliary objective is an O(1)-sensitivity loss input (stated). V4 does not publish its loss;
      V3.2 used a KL;
    - RoPE (and V4's inverse RoPE on the output) is not in the replicas.
  - **Open, AttnRes (DepthMix):**
    - depth conformance at init does not conform in the K3 configuration. Per-step changes measure L^+0.5..+1.1 after
      one step and 55 of 152 checks are whitelisted. Verify the "init transient" by measuring at later steps;
    - derive the gradients' layer profile (~l^-1/2);
    - per-source-group scales in a depth read (with a 1/L branch multiplier the embedding entry dominates);
    - a conformance case for tensors read by every block, as a primitive-independent regression.
  - **Open, calculus:**
    - K3's per-head UnitRMS constant (block vs full-matrix max fan, a factor 1.31 in K3);
    - a `geometry` preset for K3 (Muon on every matrix incl. per-head blocks, by an assignment predicate on
      `Param.group_dims`);
    - QK-Clip's rule for MLA's decoupled rope parts in the replicas (K3 is NoPE).
  - **Open, all new primitives:**
    - Tensor Programs limits;
    - Lean rule-model constructors and the rulecheck differential for the new kinds;
    - the pre-existing kinds without a conformance case of their own (`tests/test_conformance.py`
      `WITHOUT_OWN_CASE`).
  - **Validation:**
    - coordinate checks along width / depth / experts are done (findings);
    - lr transfer along width on the DeepSeek-V4 replica is done (3 seeds): the engine's optimum stays put, one
      global lr drifts as ~n^-1 (findings). Open: depth and experts transfer, the K3 and V4.1 replicas, and longer runs;
    - the readout-like projections' small-width deltas (n^-0.35..-0.6 after 5 steps) should be rechecked with the
      positions as an axis (P_eff ∝ width).
- `constants.gaussian_mean` / `act_rms` (120-node Gauss–Hermite) are inaccurate for input_rms ≳ 4: kinks at scale 1/r
  fall between nodes (r = 10: act_rms('tanh')² = 0.954 above the proved bound 0.930, true 0.921; E tanh'² 0.0095 below
  the proved bound 0.0499). Unit scaling calls them at rms ≈ 1 (error ~1e-10), so nothing current is affected; use a
  composite / rescaled rule before any large-rms use (`tests/test_claims_act_lower.py` records it). Found by round 2.

## P1 — the lr-free recipe

7. **Duration exponent gamma** (findings: theory + hardened eval).
   - The anytime gap to per-length tuned cosine grows with T (≈0 at 2k, 0.008–0.015 at 8k). gamma, the horizon
     exponent of the tuned peak lr, is ≈ 0.36 (2 seeds) vs the engine's 1/2, but the noisy-quadratic prediction
     "decay exponent = gamma" is falsified at that value (`docs/done.md`). Why is open: the averaging, the switch
     transient, gamma varying with T (cloud task T6).
   - Still to decide: whether `sde` reports the D exponent as undetermined / a measured structural input (also in
     the fixed-horizon rule lr ~ sqrt(B) D^-gamma).
   - Then: how to measure gamma online from the run itself (structural probe), so it stays lr-free.
8. **Rerun key pre-fix results with 3 seeds** (everything before commit dc7c72e had embeddings at
   1/sqrt(V)): geometry presets, calculus-derived transfer (incl. SOAP's measured spread), per-group
   constants, depth coherence. Rerun `calculus_transfer` SOAP at base eps >= 1e-5: it ran at 1e-8
   (eps / ||G||_F ~ 4e-9, below float32 resolution), so the measured spread (0.75, 0.2) and drift may be affected.
9. **Averaging power r from theory.** It is constant in the noisy-quadratic analysis (set by bias lag vs
   the (r+1)^2/(2r+1) noise cost). Derive its value, or justify measuring it.
10. Momentum and beta2 under the anytime rule (1 - beta ~ 1/t applies to optimizer EMAs too): test.
11. Older lr-free variants (schedule-free on the sphere, curvature feedback, confinement-rate decay) are superseded
    by the anytime recipe. Their code is being removed (P0.9); restore from git if the anytime recipe fails somewhere.
11a. **Confinement detector follow-ups** (findings 2026-10-02 exact null; 2026-10-03 derived schedule):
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

## Open questions (not tasks yet)

- Merge/split under-updating in HDiT with independent level widths.
- CNN lr grid not bracketed.
