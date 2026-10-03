# Done

Completed todo items, moved out of `docs/todo.md` so it lists only open work. Newest first within each section.
Item numbers are the todo's (P0.1, ...), which are kept stable. Details are in `docs/findings.md` and
`docs/formalization.md`.

## Verification and theory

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
      attention sublayer's as a stated hypothesis.
  - **T2, attention theory**:
    - a Gaussian witness with nonzero attention weights for the trained attention theorem
      (`trained_attention_gaussian_witness`, V = H = T = 2) and the probability of its norm-input lower-bound event
      (`trained_attention_lower_event`; proved but vacuous at realistic widths, below ½ only near N ≈ 2^24);
    - the closed form of the step-2 scores of the μP attention limit, as arithmetic on the hand-derived formula
      (`attention_step2_closed_form`; not a theorem about `attnMomStar`, which is open);
    - Adam's first update calculus (`attention_adam_first_step`);
    - the `unit_scores` puzzle (P0.5) resolved: the limit says r^0 from step 2, r^1/2 is the symptom of an uncompensated lr.
  - **T3, optimizer limits**:
    - P0.7.3, the sign / Adam first step at K > 1 positions in a Gaussian leave-one-out model (area `AdamPositions`):
      P_eff = S_qq w / γ² derived, the engine's law holds exactly in that model (near-definitional; a trained network's
      P_eff is not addressed);
    - rank-capped Muon (`muon_rank_cap`);
    - repeated inputs in singular-Gram batches for Adam and Muon (`adam_batch_dedup`, `muon_batch_repeated`).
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
      Kaiming A is lazy or unstable): it does not explain the lr-free LoRA gap;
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
- **Dropout** (2026-10-03):
  - `primitives/dropout.py`;
  - noise channels via `rules.noise_assumptions`;
  - `Derivation.noise_ratio` / `noise_target`.

  Findings 2026-10-03 "Dropout scaling derived".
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

## The lr-free recipe and validation

- **Cloud wave 1, lr-free recipe** (2026-10-03, PR #2):
  - **T7, confinement detector follow-ups (P1.11a):** Adam's early-step preconditioner is modelled (`adam_noise`,
    `Transform.early_steps`) and the first window starts at step 0 (first check at 3 memories = 60); the sign (Lion)
    spread model is checked; a floor on the null's accuracy (`walk.confinement_floor`, threshold 3 sqrt(sd² + floor²));
    DoG's walk uses the per-shape orthogonalisation map.
  - **T6, theory of the anytime schedule** (P1.7, P1.9 stay open): in the noisy quadratic, α = γ_avg is the asymptotic
    decay exponent of averaged anytime training and averaging changes constants, not γ; the finite-T failure of α = γ is
    attributed to the level η0; r_opt is scale-free but depends on the noise-covariance exponent (no closed-form rule).
    This refines the earlier "α = γ falsified" entry below: falsified at T ≤ 8000, the asymptotic statement survives.
- **P0.6 Cross-architecture validation, first pass** (2026-10-02 to 2026-10-03):
  - lr transfer along width and depth on ViT, ResNet and LoRA;
  - lr-free (anytime, DoG) vs Prodigy, AdamG and tuned SP / μP / HyperP;
  - 3 seeds, held-out selection.

  Findings 2026-10-02 and 2026-10-03. The LoRA rerun showed the gap is not caused by the frozen base. Open items
  moved to todo.
- **P1.7 γ measured and α = γ tested** (2026-10-02): γ ≈ 0.36 (2 seeds). α = 1/3 loses to α = ½ at 8000 steps, so
  the noisy-quadratic prediction α = γ is falsified.
- **Confinement detector:**
  - an honest detector;
  - the null derived exactly (2026-10-02): the executed walk on each matrix's sphere, per-matrix ratios, and Muon's
    correlation map at the matrix's shape;
  - the schedule derived from the walk (2026-10-03): a window of 3 filter memories, a check per memory, the first
    window after one memory. It fires at different steps (70-320) across conditions, and the settling delay is
    removed.
- **Derived noise walk; one param-group builder.**
- **Optimizer calculus**, and batch rules from the calculus.
- **Hardening:** conformance tests, the attention backward fix, the embedding-constant fix.
