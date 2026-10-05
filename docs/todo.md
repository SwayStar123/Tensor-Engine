# Todo

Prioritised; open work only (completed items are in `docs/done.md`; item numbers are kept stable because
other docs cite them; numbers 7-9 occur in both P0 and P1, so cite items as P0.7, P1.7, ...). Each item lands as its own commit with tests and, where it changes what the engine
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
   Rounds 1-6 done (`docs/done.md`, `docs/formalization.md`; round 6 is cloud wave 1, PR #2); cloud wave 2 (T9) extended the
   rule model with the propagation share, tied residuals and copy sums. Open:
   - per-head concentration for growing heads;
   - the Gaussian attention witness (round 6 gave one with V = H = T = 2, and the event's probability): H or T growing
     (needs a growing vocabulary of distinct tokens for the true value-independence `fZ`); a tighter bound for the
     lower event's residual term (its 2^20 constant: use the attention output's actual second moment); a witness whose
     Adam history is an actual trajectory;
   - the trained-stack leftovers of round 6 (HDEPTH for gradient-based histories, the attention sublayer's own bounds,
     mixed optimizers, a nonzero Muon-history witness): P0.7.4;
   - pinned multipliers and per-parameter structures of a pretrained derivation (`derive`'s overrides) are
     solver-level, Python only: certify the pinned LP sequences (`claims/solver_certificates.py`) for the adapter stack
     with the residual multiplier frozen.
   Coverage of new primitives: P0.8.
3. **Nondegeneracy through primitives** (workstream F):
   - positivity lemmas that compose at init;
   - analyticity plus engine-generated interval certificates checked in Lean for training
     ("Θ(1) from step k");
   - coefficient certificates: 83 of 92 limiting coefficients have kernel-checked interval certificates under stated
     readings (2026-10-03, T4; `docs/done.md`): the kernel checks interval arithmetic of Python-built expression trees,
     not that the number is the network's coefficient, and some lower enclosures are tiny (e.g. `mu[W_o]` ≥ 2.9e-25).
     The 9 open, each with a stated reason: `mu[embed]`, `mu[ln_attn]`, `mu[W_q]`, `mu[W_k]`, `mu[W_v]`, `mu[q_norm]`,
     `mu[k_norm]` (the gradient through attention, and the sum over K attended positions, not rank one) and
     `alpha[res_attn]`, `alpha[res_mlp]` (they bind through the stream-change row, which carries the
     `depth_alignment` assumption, the depth-coherence question of P0.7.4, not a per-op constant). Next:
     - attention backward at init: the gradient of the values (p_k·do), of the scores and through the softmax with Θ(1)
       scores, plus the sum over K attended positions (replace "first-step pairing for a rank-one G" by a bound for
       G = Σ_k δ_k x_kᵀ). Unlocks the 7. Needs the P_eff assumption stated and ideally derived (P0.7.3);
     - certify the silu / gelu readouts for ALL base lr (the Taylor derivation stops at η ≤ 1/4: for larger steps the
       first-order term does not control the sign; a global argument would need the two-variable Gaussian integral
       E[F'(s)F'(s − cF'(s)u)] bracketed, e.g. by a 2-D version of the Φ atom);
     - prove the elementary suprema in Lean (`|tanh'| ≤ 1`, `|tanh''| ≤ 4/5`, `|sigmoid''| ≤ 1/10`, `silu' ≤ 11/10`,
       `|silu''| ≤ 3/5`, `|gelu''| ≤ 4/5`; `act_gelu_exact` already proves gelu' ∈ [−1/4, 5/4]) to drop
       `elementary_sup_bounds`;
     - reconcile `contract_init_forward` (`Generated/Attention.lean:53`) with T4's `qk_independence`. The claim assumes
       unconditional independence of the query and key rows, which fails for the self score (q and k read the same token);
       T4 cites it under `qk_independence`, which is a conditional statement. T2's `glin` bound avoids the independence
       for the Gaussian witness; state what the certificate actually needs;
     - lift the depth-limit statements of the certificates (the stream's upper bound, the dominance rule: limits in L)
       to a uniform bound, via the pre-norm results of P0.7.4 (`PreNormLimit`, `TrainedStack`).
4. **Tensor Programs Master Theorem, staged** (workstream D):
   1. single-matrix Gaussian conditioning;
   2. NETSOR in probability;
   3. NETSOR⊤;
   4. training (TP4).
   Plus the remaining L2/L3 items in `docs/formalization.md`. Rounds 4-6 done (`docs/done.md`). Open:
   - Adam in the attention program (the update calculus and the first step are done, `attention_adam_first_step`; the
     program needs Tensor Programs IVb outer nonlinearities for a rank-S gradient, with `adam_limit` as the template,
     ~3k lines) and in the norm programs;
   - `attnMomStar (sc 2)` nonzero: the closed form of `Proofs/AttentionLimit/Step2.lean` (T2) is the target value.
     Needs (a) an LLN for same-matrix G-var Gram entries with constant inputs, (b) Gaussian conditioning of W_Oᵀ on
     W_O's forward uses (Z-dot), (c) uniqueness of limits in probability. Also the step-2 closed form for general S,
     H heads and a trained embedding (the frozen-embedding S = 2 case is done);
   - singular-Gram batches: repeated inputs are done for Adam and Muon (T3). Open: dependent distinct inputs, B > d
     with distinct inputs (the forward pivots at later steps), Muon with unequal multiplicities, relu (`KinksOK` fails
     for repeated inputs), the non-output quantities (h1, h2, v) of a repeated batch, SGD with weights;
   - a Lean statement for a rank-r CLT bottleneck feeding a zero-init matrix (LoRA's A x with r fixed; the NETSOR⊤
     development assumes every intermediate has a growing dimension; candidate claim: the width limit of the two-step
     LoRA program, hand derivation in findings 2026-10-03, T5), and the orders the engine claims for the adapter stack
     from step 2 (`first_steps` in `provenance.py` handles exact zeros only);
   - TailUI for non-rank-stable programs; the initial-weight law in network form.
   (ε = 0 and α ∈ [½, 1) depth-uniformity for pre-norm: done under stated conditions, remainders under P0.7.4.
   Dimension classes and per-head blocks: done by cloud wave 2 (T10), remainders under P0.7.2.)
5. **TP limit calculator follow-ups** (the calculator is done: `tensor_engine/tp/`, `provenance.py`). Open:
   - wire `provenance.init_coherence` into `rules.forward` (tied heads, shared QK: wrong rules under
     unit scaling). Executor side done 2026-10-02: unit scaling's base multiplier is per use, so a tied
     embedding and head both start at unit scale (findings "Generality refactor: fixes (registry)"). The
     propagation reading of tied heads and shared QK was derived in cloud wave 2 (T9) and changes no exponent; the
     forward init coherence under unit scaling is a separate rule and stays open;
   - Muon's rank regime (flat vs `rank="one"`): the engine side is done as an option (2026-10-03, T3):
     `Orthogonal(rank="auto")` reads R from `ParamGeometry.uses` (the componentwise max of its ops' `positions`) and
     the regime follows from min(R, fan_in, fan_out), with no threshold. `Orthogonal()`'s default stays "full".
     Open:
     (a) decide whether the default becomes "auto". Flipping it turns every graph that does not declare `positions`
     (default ONE, the TP limit) into rank one, the opposite of real training (batch x sequence >> width), and
     changes the behaviour dump;
     (b) add the hard count of uses as its own graph quantity (`Graph(uses=)`). Today `positions`, the Adam P_eff, is
     read for both, and for strongly correlated uses (P_eff << K) `auto` under-estimates R. Have the torch frontend
     set it from the traced batch x sequence;
     (c) the momentum horizon multiplies R by at most 1/(1 - momentum), an O(1) factor, not modelled;
     (d) at K ~ n, singular values below 0.0028 after normalisation are not lifted (the lifted fraction is 0.94, 0.91,
     0.89 of n at n = 64, 128, 256): a constant-factor correction that grows with width;
   - r^-1/2 fluctuation corrections after init: partly done (2026-10-03, T5) for fixed-dimension outputs whose LLN
     limit is exactly zero (`LimitModel(fluctuations=True)`, kept as a sampled CLT term). Open: growing-output moments,
     and the own relative r^-1/2 correction of a nonzero LLN moment (dropped);
   - longer-horizon depth checks in the limit.
   - `unit_scores`: resolved (findings 2026-10-03, T2). The limit says r^0 from step 2 for SGD / Adam, never r^1/2;
     r^1/2 is the symptom of an uncompensated lr on W_q, W_k; finite width converges to the plateau slowly from above.
     New items from it:
     (a) `adam_eps_above_noise`: add a stated assumption to the Adam transform for layers whose limit gradient is 0
     (attention's W_q, W_k at step 0, zero-init readout). With eps below the n^-1/2 fluctuation such a layer learns at
     step 1 by sign amplification; decide whether the engine should report the delay conditional on eps;
     (b) make `tp_engine_check` / `finite_trace` take an engine-scale eps (they use base_eps = 1e-12), or document that
     the Adam step-1 rows of the TP check describe the eps-above-noise regime only;
     (c) the TP limit with a zero limit gradient cannot see sign amplification: model it (a gradient with a noise term
     of size n^-1/2 through the Adam nonlinearity) or declare it.
   - Cloud wave 2 (T11, T12; `docs/done.md`: every primitive has a limit, the Monte Carlo residue is removed at its source and
     the null threshold derived, the four frontier replicas show no TP-larger row, the limit's per-step cost is constant). Open:
     - derive the zero means the limit now resolves statistically (Stein / orthogonality facts: a gradient against the
       activation it is a function of, a gradient orthogonal to a normalised input) as exact facts in the series, so the
       resolution floor and `tp/nulltest.py` go away (a true mean below ~0.5 of the term's sd at V = 100 particles is read as
       zero today);
     - value symmetry of copies, the rest of class A: the exact first-block zeros are derived (`onset.first_block_null`);
       derive the streams' deviation from copies (init: the per-stream gates' fluctuation, r^-1/2; after an update O(1)) by
       propagating it through the delta rules from the stream-indexed parameters, and that a coefficient gradient is first
       order in it (read gates, collapse) or second order (Sinkhorn gate): that gives the later blocks' r^-1 and the mixing
       gates' onset from update 2, and retires `DISTINCT_STREAMS`;
     - the limit's backward pass differentiates at the leading-order inputs, so exact identities (a norm's radial gradient)
       break at lower orders once a series has several: differentiate at the full series (or re-project) so first-block zeros
       hold at every step;
     - `LimitModel(test_updates=True)` at V >= 8 / sample >= 1024 (the floor z / sqrt(m - z^2) falls from 0.43 sd to 0.2) to see
       whether the update sums carry any residue; extend `nulltest` to skewed terms (a Cramer-type correction to z);
     - replicas at P >= 64, V >= 8, two or more training steps, HyperP / sphere presets; Adam with a damping that wins within
       reach (`updates.REACH`: neglected beyond r = 1e6 with a note); a TP check of Muon's rank structure against
       `Structure.FLAT` (class D is a documented convention); `offset` with a table has no limit;
     - SGD sized by the largest gradient of the run is done (`ParamResult.grad_peak`, stated `SGD_PEAK`); open: the *tail*
       (a normalised scalar-times-vector read at the first position has E[1 / |o|^2] = infinity and the RMS of the delta
       rule's output gradient over n heads grows like n^1/2) is not an engine quantity; it matters for RMS-based comparisons
       and ε, not for the projections' step;
     - a limit computation that reaches hundreds of steps: the particles must resolve every Gaussian direction the run creates
       (488 steps need n ~ 10^4-10^5 for an MLP, far more for a GPT), so a DMFT-type kernel recursion with exact response
       functions, or truncation with a proved bound on the dropped energy; then the horizon experiment on the sweep's data
       (TinyStories) instead of a bigram chain.
6. **Cross-architecture validation** (first pass done, `docs/done.md`; the project's end goal). Open:
   - LoRA: anytime trails tuned SP by ~0.21 and the sphere geometry hurts; not the frozen base, and not A's init
     (2026-10-03, T5: the engine's n^-1 is the largest init that is stable in a stack, and its first-step shortfall
     closes within ~10 steps). The cause is open;
   - HyperP's small systematic negative lr drift on every vision task (-0.18 to -0.28 octaves per doubling, width
     and depth; findings 2026-10-03);
   - the frontier replicas (P2.17a) and larger / longer runs (P2.17b).

7. **Next formalization rounds: general gaps** (from an external review, 2026-10-03, which started from a
   dispute about GQA-μP's rules). Each gap affects the whole engine; GQA is only one test case. Each item lands with
   an engine change, where it changes a rule, plus a differential test, so the proofs check the shipped code.
   **Pre-register:** record the engine's current prediction before the proof exists. Any rule an item changes is then
   a dated finding, not a quiet patch.
   1. **Derive the propagation reading instead of choosing it** (done 2026-10-04, T9, `docs/done.md`; findings "The propagation
      reading is derived"). The knob `Assumptions.delta_propagation` is gone: the rule `rules.propagation_gain(fi, fo, share)` is
      proved sound at finite width for any share, the share is derived from the graph (`provenance.built_parts`), depth-tied
      blocks and the coherence of sums over copies are derived per stream / per sum. Open:
      - the share derivation and `copy_common` are engine computations, not Lean theorems (the injected sweep is not in the
        Lean sweep model);
      - GQA's copy sum: T12's limit agrees with the derived reading at the init scale (51 rows, 0 bad), but the training-scale
        coherent sum over the query heads is not reached within 3 steps, so `copy_common` (a permissive structural rule, with a
        stated entry) is unconfirmed there: refine it (which consumers build a common part) or derive the common part's size;
      - the tied blocks' near-identical-inputs assumption and the partial coherence of the tied gradient at branch L^-1/2
        (measured L^0.38-0.71 against the coherent L);
      - broadcast PARAMETER sums (bias, gain, norm gain, step, depth read) are still read by the global `gradient_scale` pick
        (`rules._pick`): their common part comes from the data's mean (a head bias: the class prior), not from structure;
      - the share's constants (coherent coefficient b ~ 1e-3 .. 1e-2 in GQA's K / V and tied heads) are not predicted: only
        the exponent is derived (item 6);
      - the Z-dot theorem for rectangular classes: T10 proved the exact class-level adjoint identity and the
        activation-expansion closed form (`block_class_zdot*`), `propagation_zdot` is still for square classes (item 2.4);
      - uniqueness of the share fixed point beyond the contraction class (consumers coupled through one tensor's total);
      - `tests/test_copy_sum.py::test_the_tp_limit_has_a_common_part_at_step_one_iff_the_consumers_train[sgd|adam]` fails at the
        merged baseline (limit values 0.102 / 0.060 at r = 16 / 64, expected flat within 1%): find whether T12's null
        resolution moved the limit's constant or the test's premise is wrong.
   2. **Rectangular weights and per-head blocks in the master theorem** (done 2026-10-04/05, T10, `docs/done.md`, area `Blocks`: the
      init-time forward and backward pass, one attention layer's T-step trained limit with frozen stream / readout, one step with
      every parameter trained, MoE with smooth gates and top-k over a fixed N per block including one SGD step, GQA / MQA, the
      random stream, and the class-level adjoint identity). Open:
      1. T >= 2 steps with a trained stream / readout: needs rank stability of the training program (W_Q applied to a vector
         nonlinear in the moments), or a hypercontractive L^p (p > 2) bound for (1/m) sum |(W delta)_i|^p with delta
         W-measurable, or equicontinuity in the moments of the frozen-program averages. Also several layers, Adam, GQA / MQA
         training, S -> infinity as a block program, a Lean nondegeneracy witness for the all-trained step, a trained witness on
         the random stream;
      2. MoE: T >= 2 steps, a trained stream / readout, Adam, sigmoid / unnormalised gates in training, a Lean witness for the
         trained statistics, top-k over a GROWING number of experts with a capacity fraction (the threshold is an empirical
         quantile: needs its convergence, then `block_master_stat_piecewise` applies), the exact selection frequency k/N
         (exchangeability), the shared router with d -> infinity, exp-softmax normalisers over a growing number of experts;
      3. GQA / MQA: unbounded MQA statistics (truncation), MQA / GQA with the random stream, GQA with a rectangular key matrix as
         its own block program;
      4. a closed-form class-level Z-dot coefficient with rho for a general block program; irrational or inexact ratios
         n_a(n)/n -> rho;
      5. the random stream: unbounded statistics (uniform integrability), K_o as a closed-form Gaussian integral, joint
         q / k / v / y statistics;
      6. conv channels and sequence length -> infinity as block programs.
      Validation note: MQA models with few key-value heads have a RANDOM init-time limit (spread Var(h)/G for G key heads), so
      coordinate checks of head-averaged attention statistics fluctuate by Theta(1) across seeds at any width. (Engine audit done,
      no change: the unit-scaling attention constants do not assume uniform attention; they are off by O(1/head_dim) at fixed head_dim.)
   3. **Weight reuse and Adam coherence** (the gradient-side twin of 7.1). A reused weight's gradient sums over its
      uses: positions, repeated K/V heads, tied embedding and head, shared QK, tied blocks, tokens routed to one
      expert. That sum's coherence sets the rules.
      - Done 2026-10-03 (T3, `docs/done.md`): the sign / Adam first step's action on a weight used at
        K = batch x positions uses, in a Gaussian model (area `AdamPositions`). P_eff = S_qq w / γ² is derived (≥ 1; K
        for independent equal uses; K / (1 + (K-1)ρ) ≤ 1/ρ for equally correlated uses), and the sign-coherence law
        (fan_in / √P_eff, constant √(2/π)) holds exactly in that Gaussian leave-one-out model, also for damped Adam: every
        bounded step is at most as coherent as the sign. P_eff is defined as S_qq w / γ², so this is close to
        definitional for the model; the P_eff of a trained network is not addressed. The hypothesis of
        `sign_coherent_actions` (engine finding 6) is met with equality in that model; it stays an assumption for a
        backprop-trained network beyond the TP step.
      - Open:
        - gradient directions that change between steps / EMA mixing acting as a larger P_eff (still a hypothesis);
        - the same for the transposed (backward) action, whose P_eff is the roles-swapped functional (the engine uses
          the one `positions` for both);
        - tied embedding / head and shared QK: uses with DIFFERENT structure (lookup vs read) are not in the model (its
          uses share one covariance); the same machinery with stacked uses;
        - make P_eff a derived or measured frontend input (it is S_qq w / γ², a property of the data covariance and the
          backward signals);
        - reconcile w = P_eff γ² / S_qq (the summed gradient entry is √P_eff times the test use's own contribution)
          with the batch axis of `sde.py` (P2.13): the identity is exact in the model;
        - the linear regime (unbounded step x / ε) as a Lean theorem (`positions_step_bound` covers |s| ≤ 1; needs
          Gaussian fourth moments), low priority.
   4. **Limits along axes other than width.** Every Lean limit is a width limit; round 6 (T1) added depth limits for the
      pre-norm stack (below).
      - Template: width limit at a fixed second axis k, then prove the limit object is Θ(k^e) with e the solver's
        exponent.
      - Done 2026-10-03 (T1, findings, `docs/done.md`): depth for α ∈ [½, 1) in the pre-norm relu-MLP stack, the
        CompleteP vs Complete(d)P question. Forward at init: the stream's increment is Θ(L^(1-2α)). One step
        (`prenorm_depth_incoherence`): an exact decomposition, plus a depth-uniform bound that is conditional on the
        incoherence factor (α = 1 needs none, α = ½ needs κ = O(1), intermediate α κ = O(L^(2α-1))) and on a backward
        bound D (a hypothesis at α = 1 too); its constant exp(128 κ0 c0² A² 4γ²/ε) is numerically void at the default
        ε = 1e-12. Trained: α = 1 holds for Adam and Muon and with learned norm gains (absorbed model); the Muon theorems'
        non-vacuity witness is the zero history; ε = 0 holds under HPOS, which is discharged only at t = 0 (no nonzero-lr
        Lean instance). α = ½: HDEPTH / HORTH hold for weight-independent histories (a sign symmetry of each block's second
        init matrix, `BSym`); every gradient-based history violates the symmetry at step 1, so for gradient-based training
        HDEPTH remains a hypothesis, and the `*_half_sym` theorems' only nonzero witness is a constant-gradient history.
        κ measures 1.0-1.5 at the depths tested (no growth to L = 32), so both exponents transfer there; nothing in the
        engine's rules determines κ.
      - Open from T1:
        - **HDEPTH for gradient-based histories** (theory; stays a hypothesis: the sign symmetry covers only
          weight-independent histories, `BSym` fails at step 1 of any gradient-based one): show that the
          backward-pass dependence on W_B,l correlates only an O(1/L) fraction per block, or find the counterexample.
          The aligned-adversary numerics gave κ 1.3-1.5 with no growth to L = 32, so a counterexample needs a cleverer
          adversary or a different mechanism;
        - the attention sublayer's four bounds (output F, shared U0, local U1, prop-Lipschitz Λ) with O(1) constants
          inside the depth recursion: causal prefix rows at every position, the score-change sup bound on the ball, the
          gains of W_q, W_k, W_v, W_o. The recursion for arbitrary sublayers and the MLP sublayer's bounds are proved;
          the attention's are a stated hypothesis. α = ½ for the extra sublayers (incoherence of their propagated
          changes) is open;
        - a nonzero Muon-history witness (the Muon theorems' only witness is the zero history; a Muon trajectory at every width with nonzero orthogonalised directions, e.g.
          `orthogonalise_single_pos` generalised to a rank-one direction); mixed optimizers beyond Muon matrices + Adam
          gains; a learned gain on the attention sublayer's norms; a model with a separate gain channel (the engine's gain
          graph puts the gain's change in the norm's shared channel, the absorbed model in the next layer's shared
          channel, so the engine's per-channel table is not what is bounded);
        - HPOS for t ≥ 1 of `prenorm_t_steps_eps0` (positivity of the limit norm moments along training): a stated
          hypothesis, discharged only at t = 0, so there is no nonzero-lr Lean instance;
        - the double limit n, L → ∞ at α = ½ (Euler-scheme ODE q' = c0² F(q)): the forward statement is for the n → ∞
          recursion at each L only;
        - engine: for untied streams κ is still an input (`prop_depth_alignment`, default INDEPENDENT); tied streams derive
          ALIGNED (T9). With the non-laziness desideratum stated (T8), α = 1 follows given that blocks' own updates add
          coherently (`depth_alignment`, default DILUTED = aligned asymptotically) and α = ½ given they add incoherently, so
          deriving the two alignments (own updates, propagated changes) from the graph (Tensor Programs style) is what decides
          α = 1 against ½ (see also 7.1).
      - Next cases: sequence length → ∞ (listed as uncovered), then groups, heads and experts.
   5. ~~Is the parameterization unique?~~ (done, `docs/done.md`). Follow-ups: "P0.7.5 follow-ups" below.
   6. **O(1) constants from the limit** (step 1 done 2026-10-04/05, T11, `docs/done.md`: the claim family `StepConstants`, 8 claims
      proved in Lean and read by the engine; the composition `step_constants`; the measured counterpart; first-step rules for all
      but 11 primitive kinds and 4 transform cases; the function-space step per class predicted to 0.89-1.18 of measured for
      Adam at widths 64-512). The experiment's answer: **no step-1 criterion explains the sweep's per-group constants**; the
      horizon explains the embedding's constant (3.0 octaves over the hidden class at 488 steps on a finite bigram GPT, sweep
      2.4) but not the vector class's (-2.7 against +1.1) nor the readout's. Open, in order of what the data say matters:
      1. the horizon: the vector and readout constants at hundreds of steps (not width-converged), and a limit computation that
         reaches them (P0.5, wave 2: the particles must resolve every Gaussian direction the run creates);
      2. Muon / HyperP hidden class 0.70-0.91 at d 64-256 (cross-parameter coherence with the population correlation, for
         spectral steps whose divergence weights are not positive); W_v1 / W_o1 over-predicted 1.3-1.7 (Adam), W_k under 0.7-0.85;
      3. the population gradient's input-correlated part for every primitive (the derivative of its output energy; only lerp
         has it);
      4. the covariance spectra of activations and backward signals from the graph (a probe-measured input today,
         `SpectralProbe`; P2.12);
      5. first-step rules for the 11 excluded kinds (`Primitive.first_step_excluded`): per-tensor position counts in `Stat`
         (concat, pool, route), Visibility-aware softmax / attend energies (keymask, sink_softmax), an entries axis (depth_*),
         tied weights, grouped linears; and the 4 excluded transform cases;
      6. the sweep's data law: only a unigram law is modelled, not the context dependence of the targets;
      7. Lean: the Stein / Daleckii-Krein divergence weights (checked against autograd to 1e-14 only), the population gradient,
         the null-shift invariance (`Primitive.null_shifts`);
      8. fallback if the engine cannot predict the constants: online estimation of a few per-class scalars (item 18).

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
      are labelled research. Input to the maintenance pass (P0.9).
   5. **Rule-model drift** (2026-10-03, T5). `rules.forward` now adds a grown-part change term for a pretrained random
      weight (a weight with sigma, no mu and a grown part: a live update of the grown size with the input unchanged). The
      Lean rule model (`Rules/Model.lean`, `Proofs/RuleCheck/{Forward,Lower}.lean`: `forward_linear_init_*`) has no such
      term, and the differential test misses it because no dumped graph has a pretrained weight with a random part. Add a
      dumped graph that exercises it (the differential test will then fail), then add the term to the model
      (`ParamScales.mu = none && grown.isSome && sigma.isSome` adds `delta` of `⟨none, grown, none⟩` with no input change),
      restate the three theorems with the extra hypothesis, and add a pretrained-head graph to the differential set.
9. **Maintenance pass: deferred items** (the pass itself is done, 2026-10-04: `docs/done.md`). Each item says why it
   was not done.
   - Waits for cloud T13 / T14 (they own those files):
     - L2: narrowed Mathlib imports (`TensorEngine.MathSubset` replacing `import Mathlib`), plus a check that new files
       use the narrow import set (UD11);
     - L3: `Rules/Claims.lean` emits only the claims `Rules/Model` reads;
     - L4 / L5: module merges (RuleCheck, TrainedRules, the Witness chains; one Axioms module);
     - M2: `Proofs/AttentionLimit/NetGenEq.lean`: import it from `Proofs/AttentionLimit` and add its five theorems to the
       axiom scan (it compiles and uses only the standard axioms);
     - LC3: Coefficients' per-file controls;
     - T3: a shared op grid for `behaviour_dump` and `test_rulecheck_differential`;
     - T8: `execution_rules.json` with one line per rule;
     - T6: prenorm / residual test scaffolding;
     - T2 / S7 leftovers in `test_claims_attention_limit`, `test_claims_trained_attention`, `test_claims_trained_deep`;
     - G4: the attention mask math out of `constants` / `torch_ops` into the softmax / attend primitives.
   - Needs a decision or theory:
     - G2: move the transform executors into their transforms (needs a module layout: `calculus.py` and
       `update_norms.py` are torch-free by design, and ~12 test files import executors by private name);
     - G5: manifold `StrEnum`s (~26 sites in 8 files; enum values would leak into param groups / `state_dict` and break
       `weights_only` loading);
     - D6: `torch_optim.null_spread` and the claim `confinement_null_spread` (the formalization lead restates it);
     - G1: generality of `coefficient_certificates` (its own task);
     - G6: split `frontend` / `solve` / `calculus`;
     - UD3: the Lean clone families (Programs/Adam vs AdamBatch, PreNormLimit vs ResidualLimit, ...);
     - UD7: the model zoo (`tests/models.py`, `torch_models`, `hdit.py`, `walk_simulation.py`) out of `tests/`;
     - UD9: one shared TinyStories loader for the experiments (every touched experiment would need a GPU re-run);
     - LC4: the claims `__all__` helper, `AREA_OF`, the duplicated `hermegauss`;
     - LC1 leftovers: lemmas whose removal rebuilds hundreds of modules (`OpsReal.ropeAngle_eq`, Gelu / Cdf,
       `Programs/{Chol, GS, Master, Degenerate/Chol, Stability/Basic, Transpose/ResampleT}`) and the wave-1 / T13 / T14 areas;
     - LC2: the remaining duplicates are small, and sharing them adds imports to widely imported files.
     (UD5, `frontend.multiplier` along depth axes, stays under "Open, mHC" below.)
   - Follow-ups found:
     - `uniqueness.py` now runs on the persistent HiGHS layer `lp.Polyhedron` (cloud wave 2, T8); `nondegeneracy.py` still uses
       scipy `linprog` (P0.7.5 follow-ups);
     - `walk.noise_walk` results depend on the call history at ~1e-4 relative: the per-shape `SampledMap` refines on each
       call (within `WALK_MAP_ERROR` 5e-4, but the golden moves when the call order changes). Make the map deterministic
       per shape;
     - the solver's infeasible message now carries HiGHS's status name instead of scipy's text;
   - Generality (UD10): loss as a registry primitive. `validate` and `torch_model` assume cross-entropy over one class
     dim.

- **Frozen / pretrained parameters: open** (done parts in `docs/done.md`, including T5's 2026-10-03 results: LoRA's A
  init n^-1 is the maximal one in the limit and does not explain the gap, free multipliers pinned, a pretrained weight's
  grown part in `rules.forward`, and fixed-dimension CLT outputs in the TP limit):
  - The last block's c_out adapter (A and B) changes ~n^-1 slower than predicted in every LoRA arm, including the
    fully trained muP null (coordinate checks, findings 2026-10-02): unexplained, narrowed by T5. It does not appear in
    a fresh plain GPT, nor in the toy adapter stack at finite width or in the limit, and a CPU-pretrained base was too
    small and noisy to reproduce it. It needs the GPU bases: decompose its output change per coordinate and check
    outlier coordinates / the last MLP's activation scale (if it is a coordinate effect it is an RMS-over-coordinates
    artefact, not a rate), and the last hidden layer's scale (u) at the end of pretraining;
  - SGD onset: the adapter stack's near-saddle onset is ~ln n steps in the limit (geometric growth ~x1.65 per step at
    lr 0.5; about 13 steps at n = 1024); the exponent calculus has no onset for near-zero (n^-1/2) starts. Either add an
    `onset` notion for scale-dependent optimizers or state the claim as "after ~log n steps". Check at finite width (SGD,
    widths 64-1024);
  - Adam ε at the trained gradient scale dominates a zero-init parameter's first gradient (B's: n^-1/2 smaller). Let
    `adam_direction` return eps-dominated steps (psi ~ g / eps, order top - eps.exp) so the limit can show it; decide
    whether the engine's eps should track the smallest gradient the step must stay sign-like for;
  - the limit's Z-dot noise floor hides r^-1/2 effects (order-0 Monte Carlo terms ~ N^-1/2): increase V adaptively, or
    remove the term where parity / independence says it is exactly zero (an unfrozen base's W x at a repeated input);
  - pretrained structure: the grown part now acts with its pretraining structure; add a coordinate check of a Muon /
    HyperP-pretrained base fine-tuned with Adam;
  - the `lora_stack` limit under HyperP (sphere) is unsupported by the limit (`transform_of` rejects manifolds).

- **Dropout: open** (the primitive, the frontend tracing of `nn.Dropout` / `F.dropout` / drop-path / attention-probability
  dropout, the TP limit and the nondegeneracy rows are done, `docs/done.md`; the attention-probability rule is composed from
  `DROPOUT_NOISE`, the attend's sum over keys and the stated `SPREAD_ATTENTION`, not a rule of its own):
  - A1 vs A2 at alpha = 1: harden the transfer sweep (finer grid around p*, lr retuned per depth, a task where a
    moderate p is optimal, a transformer); if A2 holds, decide whether the engine's default desideratum should
    be the stream's ratio.
- **P0.7.5 follow-ups** (uniqueness, part 2 done 2026-10-04, T8, `docs/done.md`: both anomalies explained, the two desiderata are
  constraints, `derive` reports undetermined objectives, order independence up to a certified gauge for the 11 certified
  derivations):
  - prove or refute "every order's lexicographic maximum lies on the gauge orbit" (needs the Pareto frontier of S; measured true
    on random orders in 4 derivations; the two-sided "every orbit point is equally optimal" is false for the lexicographic order);
  - certify the symmetry of the derivation's tensors in Lean (`uniqueness.symmetry_problems` is Python): a rule-level
    homogeneity theorem per primitive;
  - find a real derivation whose enforcement needs a case split and certify it (none in a 16-model scan; the branched proof is
    exercised by a synthetic union and a Lean control);
  - refuse (or flag) a delta-rule graph that declares a growing memory next to a decay gate (an inconsistent model: no
    derivation conforms);
  - mark further unattained claims where conformance shows them (`Claim.unattained`; only `SINKHORN_STEP_DERIVATIVE` today);
    per-term rather than per-claim granularity;
  - the dropout MLP with a pinned SP init still has a choice (sigma[W_in] against mu[W_h1]): find what orders it;
  - `nondegeneracy.py` still uses scipy `linprog`: port it to `lp.Polyhedron`;
  - derive the depth alignments from structure (they decide α = 1 against ½ given non-laziness): P0.7.4.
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
      0.3-1.9 below the bound; T12 class A: the exact first-block zeros are derived by `onset.first_block_null`, the later
      blocks' r^-1 read-gate gradient and the mixing gates' onset from update 2 are still the stated `DISTINCT_STREAMS`, P0.5);
    - single-pass mHC (a read with the previous sublayer's coefficients, across a block boundary);
    - `frontend.multiplier` along depth axes;
    - measure the predicted L^1/2 growth of the mixing's updates under DeepSeek's constant alpha_res.
  - **Open, delta rule:**
    - mixers report diluted transpose-reuse coherence to downstream weights. A readout after a read along the head
      dim is measured n^-0.6 against Θ(1);
    - derive the effective memory from the decay's and erasure's scales;
    - the KV correlation for long memories (scores' coherent part, slope 0.76 for memory = T);
    - Lean executable ops and a differential test for the scan;
    - the delta rule's output gradient has a heavy tail (max / median 40-2500 over (position, head) vectors, largest at the
      first position): not an engine quantity (P0.5, wave 2).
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
    - Tensor Programs limits: done (T12, every registered primitive has one; `tests/test_tp_primitives.py`);
    - Lean rule-model constructors and the rulecheck differential for the new kinds;
    - the pre-existing kinds without a conformance case of their own (`tests/test_conformance.py`
      `WITHOUT_OWN_CASE`).
  - **Validation:**
    - coordinate checks along width / depth / experts are done (findings);
    - lr transfer along width on the DeepSeek-V4 replica is done (3 seeds): the engine's optimum stays put, one
      global lr drifts as ~n^-1 (findings). Open: depth and experts transfer, the K3 and V4.1 replicas, and longer runs;
    - the readout-like projections' small-width deltas (n^-0.35..-0.6 after 5 steps) should be rechecked with the
      positions as an axis (P_eff ∝ width).
- `constants.act_corr` (2-D trapezoid on [−8, 8], 801 points per axis) at large input_rms with rho ≠ 0 was not
  examined; the separable case rho = 0 agrees with the 1-D rule to 1e-14 up to r = 30 and to 1e-7 at r = 100. Same fix
  as for `gaussian_mean` / `act_rms` (done 2026-10-03, T4, `docs/done.md`): panels at the feature scale.

## P1 — the lr-free recipe

7. **Duration exponent gamma** (findings: theory + hardened eval; T6 2026-10-03).
   - The anytime gap to per-length tuned cosine grows with T (≈0 at 2k, 0.008–0.015 at 8k). gamma, the horizon
     exponent of the tuned peak lr, is ≈ 0.36 (2 seeds) vs the engine's 1/2, and the finite-T prediction "decay exponent
     = gamma" fails at that value (α = 1/3 loses to α = ½ at 8000 steps; `docs/done.md`).
   - Theory (T6; noisy quadratic with a power-law spectrum, exact recursion): α = γ_avg = 1 − 1/(p + ν) is the asymptotic
     decay exponent of averaged anytime training, and averaging changes constants, not γ. The last iterate's is
     γ_last = ν / (1 + ν), which is where the engine's ½ belongs (unaveraged). The finite-T failure is attributed to the
     level η0, the model's one free input, not to the averaging, the switch transient or γ varying with T. With η0 = 1.5
     times the T = 1000 optimum the model reproduces the measured best-α table qualitatively (the 1.5 was chosen by
     looking at that table: consistent, not a confirmation).
   - Still to decide: whether `sde` reports the D exponent as undetermined / a measured structural input (also in
     the fixed-horizon rule lr ~ sqrt(B) D^-gamma).
   - Then: how to measure gamma online from the run itself (structural probe), so it stays lr-free.
   - New (T6):
     1. GPU: level sweep (η0 × 0.5, 0.7, 1, 1.4) times α ∈ {1/3, 1/2}, T up to 32k (predictions P1, P2 in the findings
        entry): the cheapest experiment that separates "level" from the other causes;
     2. GPU: rerun the α sweep printing the last-iterate loss per α (P4), and the best r per α and T (P3);
     3. level from theory (P5): derive e* from DoG's distance estimate and the measured gradient noise (in the model
        e*^(p+ν) is fixed by the ratio of the bias constant, the distance scale X² that DoG estimates, to the noise
        constant σ²); test whether it removes the best-α drift without a sweep;
     4. model gaps: curvature that depends on lr (annealing's extra benefit), to explain the 0.8-1.7% gap to cosine (the
        model puts averaged anytime 2-5% better than tuned cosine).
8. **Rerun key pre-fix results with 3 seeds** (everything before commit dc7c72e had embeddings at
   1/sqrt(V)): geometry presets, calculus-derived transfer (incl. SOAP's measured spread), per-group
   constants, depth coherence. Rerun `calculus_transfer` SOAP at base eps >= 1e-5: it ran at 1e-8
   (eps / ||G||_F ~ 4e-9, below float32 resolution), so the measured spread (0.75, 0.2) and drift may be affected.
   T7 (2026-10-03): the participation-ratio statistic itself does not depend on eps or dtype in the dense regime
   (float32 vs float64, damping 1e-8 vs 1e-5: identical to three digits); whether eps affected the drift measurement
   (rank-deficient early steps) still needs the GPU transformer.
9. **Averaging power r from theory** (theory result 2026-10-03, T6; still open). In the noisy-quadratic model r_opt is
   constant in T (the problem is scale-free) when α = γ and the level is tuned or fixed at its optimum. It is not a
   universal constant: it is set by p = 1/a + 1 − m (a: the Hessian spectrum's decay, m: the noise covariance's exponent
   relative to the Hessian) and weakly by α and the switch. r_opt is O(1)-O(10), grows with α and shrinks with a late
   switch. The optimum is flat (r = 8 costs 1-19% of the reducible loss for m = 1, 0-5% for p ≥ 0.75), and averaging
   does nothing at m = 0. No closed-form rule survived checking, so `sde.py` gets no function and the default r = 8
   stays. Open:
   - measure the structural exponent p (the noise covariance's spectrum exponent m against the Hessian's a: per-sample
     gradient covariance in the transformer), or keep selecting r on validation (the flat optimum makes it cheap);
   - model/data mismatch: m = 1 predicts r_opt 1-4 (r = 2 better than r = 8), while the transformer shows r = 8-16 and
     r = 2 worse by 0.018; m = 0 predicts averaging worthless. p ≈ 1 fits both observations but is an inference from
     them, not a measurement;
   - GPU prediction P3 (untested): the best r drifts up with T when α > γ.
10. Momentum and beta2 under the anytime rule (1 - beta ~ 1/t applies to optimizer EMAs too): test.
11. Older lr-free variants (schedule-free on the sphere, curvature feedback, confinement-rate decay) are superseded
    by the anytime recipe. Their code was removed in the maintenance pass (2026-10-04); the findings entries carry the
    restore pointers (`git show <hash>^:<path>`) if the anytime recipe fails somewhere.
11a. **Confinement detector follow-ups** (findings 2026-10-02 exact null; 2026-10-03 derived schedule; 2026-10-03 T7):
    - Done 2026-10-03 (T7, `docs/done.md`): Adam's early-step preconditioner is modelled (`adam_noise`,
      `Transform.early_steps`) and the first window starts at step 0 (`walk.first_window_start`,
      `EngineOptimizer.first_start`; first check at 3 memories = 60, not 80); the sign (Lion) steps' spread model is
      checked (1-3% over, mean exact); a floor on the null's own accuracy (`walk.confinement_floor`, threshold
      3 sqrt(sd² + floor²)); DoG's walk uses the per-shape orthogonalisation map.
    - **The earliest measurable confinement is not the best switch** (anytime eval, d_model 128, 3 seeds, findings
      2026-10-03): forced switch at 100 / 140 (the derived detector) / 175 / 250 gives gaps to tuned cosine at 8000 of
      +0.020 / +0.016 / +0.013 / +0.013. After the switch eta = eta0 sqrt(t0 / t): a later switch is a higher lr level.
      The long-horizon gap is the level question (P1.7: T6's level sweep), not detection timing. The switch time
      matters only through the level (a later switch is a different eta0), not through a transient (T6). Decide whether
      the detector should wait (a derived "settled" criterion: statistic at its null-implied floor, not its first 3-sd
      crossing) or whether the level should be set another way; cheap test: the same eval across r_eps.
    - Cadence m (20 steps) vs 5: a check every 5 localises the onset to 5 steps (text stream width 1: 125-130 vs 140);
      the eval says finer localisation is not what matters; keep m unless the settled criterion needs it.
    - DoG's onset depends on the start angle r_eps (t0 70 to 320 for r_eps 10x to 0.1x): the earlier "insensitive over
      10x" refers to the final loss; check that with the derived switch (anytime eval across r_eps).
    - Claim `confinement_null_spread` (sqrt(2 / D)) no longer describes the detector's spread; the
      formalization lead should state the per-matrix first-order spread (Wishart model) instead (now also checked for
      sign steps).
    - The spread model treats the steps' fourth moments as those of normalised Gaussian vectors; it matches Muon at
      64-344 wide matrices within 5%, and sign (Lion) steps are now tested (T7).
    - Maps of transposed shapes are measured twice (orthogonalisation is transpose-equivariant); let the
      transform say so (`Transform.transposed`-style) and share them.
    - New (T7): model SOAP / Shampoo's early statistics so their one-memory start can go; measure the O(1/D)
      finite-size bias of the null at small D (and the spread-model error), neither of which is in the floor; Adam at β2
      close to β1 or small β2 (the closed form's remainder grows; `remainder` reports it for the actual betas); the
      mixed Adam / Lion / Muon / SGD run read its Muon matrices +0.36% ± 0.12% over all checks (2-3 σ) while the dedicated
      Muon run reads no step-0 deficit: unresolved.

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
      context have K_eff ~ O(1), where the rules under-estimate (findings 2026-10-02, spread attention).
    These are inputs to the theory, like shapes, never fitted rules. Goal: predict HDiT's drift.
13. **Parameter gradients summing over positions** (audit item 11): model it, and reconcile it with
    the batch axis in `sde.py` (eps ~ B^-1/2). T3 (2026-10-03): in the Gaussian positions model w = P_eff γ² / S_qq
    exactly, i.e. the summed gradient entry is √P_eff times the test use's own contribution (not averaged down); the
    engine's eps growing like √P_eff is this identity, and it overlaps the SDE B^-1/2 only through the loss
    normalisation.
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
    certificates, the cross-architecture results, the frontier work and cloud waves 1-2, T1-T12; four bullets were edited on
    2026-10-05 for T8-T12, the full refresh is pending). It is the one place a reader should be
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
  Cloud wave 2 added more: `sums_copies` (T9); `first_step`, `first_step_excluded`, `null_shifts`, `null_param` (T11);
  `equivariant`, `copy_flow`, `scale_invariant`, `free_inputs` (T12: four hooks for one family, copy symmetry, with
  `copy_flow` / `free_inputs` overridden only by `expand`, `hyper_residual`, `mix`). Include them in the review.

18. **O(1) constants.** Per-group constants matter (~0.05 nats; pre-fix). T11 (2026-10-05): no step-1 criterion explains
    the sweep's constants; the horizon compresses the embedding's to ~3 octaves (sweep 2.4) and not the vector class's.
    Need a theory that includes the long horizon (P0.7.6.1), or online estimation of a few per-group scalars.
19. **Codegen**: emit a patched `nn.Module` + param groups directly.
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

## Open questions (not tasks yet)

- Merge/split under-updating in HDiT with independent level widths.
- CNN lr grid not bracketed.
