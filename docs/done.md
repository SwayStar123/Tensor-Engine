# Done

Completed todo items, moved out of `docs/todo.md` so it lists only open work. Newest first within each section.
Item numbers are the todo's (P0.1, ...), which are kept stable. Details are in `docs/findings.md` and
`docs/formalization.md`.

## Verification and theory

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
