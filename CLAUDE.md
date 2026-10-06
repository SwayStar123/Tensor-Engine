# Tensor Engine — geometry-aware scaling engine for LR-free training

## Goal

Every μP-family paper (μP, Depth-μP, CompleteP, Complete(d)P, u-μP, μnit Scaling,
GQA-μP, Complete-μE, HyperP, Scion, ...) hand-derives per-parameter rules — init
scale, multipliers, learning rate, Adam ε, weight decay, residual factors — for one
architecture and one optimizer. The moment you change either, the derivation has to
be redone by hand and it usually breaks.

This project builds an **engine that derives those rules automatically** for any
network built from supported primitives (linear, conv, embedding, norm, attention,
residual, MoE routing, ...) and any optimizer describable in the engine's optimizer
calculus (SGD, Adam/sign, Muon/orthogonalized, Shampoo/SOAP-style preconditioning,
hypersphere/LMO steps), across scaling axes: **width, depth, batch size, training
duration** (and heads/groups/experts).

The engine is **geometry-aware**: each tensor carries a norm/scale type, each
parameter a manifold constraint, each optimizer a step geometry. That lets it express
unit scaling and hypersphere training natively, not as special cases.

**End goal:** combine engine-derived geometry + unit scaling + hypersphere
optimization + Prodigy-style parameter-free step size estimation into a training
recipe that is **substantially more reliable at learning-rate-free training** than
existing parameter-free optimizers. Central hypothesis: Prodigy/D-Adaptation fail on
deep nets because they estimate one global scale for tensors with very different
natural scales. If the engine fixes all *relative* scales (per-layer geometry and
exponents), the parameter-free method only has to estimate one O(1),
width-independent scalar — a much easier and better-conditioned problem.

## The derivation recipe the engine automates

Every paper surveyed reduces to the same steps (see `docs/research/`):

1. Assign every tensor a scale exponent over the scaling axes.
2. **Forward/backward stability at init:** activations and gradients Θ(1) (or unit
   scale). Weights independent of inputs → contraction grows like √fan_in (CLT).
3. **Maximal update:** each update moves its layer's output by Θ(1) (Θ(1/L) per
   residual block). Updates correlated with inputs → contraction grows like fan_in
   (LLN). This *alignment* assumption is a config knob, not a hard-coded truth.
4. **Depth:** residual multiplier L^-α (α ∈ [½, 1]) and matching LR/ε factors.
5. **Optimizer calculus:** how the update's size depends on the gradient's size
   (SGD: linear; Adam/sign/Lion/Muon: scale-invariant). This determines LR exponents,
   the abc-symmetry that applies (LR shifts by 1/θ vs 1/θ²), and where ε must sit
   (ε tracks the size of the quantity it is added to).
6. **Weight decay** keeps decay the same size as the update; on a fixed-radius sphere
   it is a pure LR rescaling and the radius replaces it.
7. **Batch/duration:** SDE-limit factors layered on top (LR, WD ∝ √(B/D); 1−β ∝ B/D;
   ε ∝ B^−½ with no D factor, because ε tracks √v, the per-step gradient noise σ, as in Malladi et al.),
   using each parameter's own data exposure (MoE experts see B·a/N). Complete(d)P's ε ∝ √(D/B) is a
   recorded disagreement (`tests/references.py` KNOWN_DISAGREEMENTS): the two agree under batch scaling
   and differ only when D changes.

### Geometry layer
- **Activation norm types:** RMS / unit-variance, unit-L2 (hypersphere), one-hot/ℓ∞
  (embedding inputs), plus conversion constants (√d, d) between them.
- **Parameter manifolds:** free, norm ball (radius ρ), sphere (fixed radius; per-row or
  per-matrix Frobenius as in nGPT/HyperP).
- **Operator norms per layer** from input/output activation norms (Scion-style
  RMS→RMS spectral, ℓ1→RMS for embeddings, RMS→ℓ∞ for readout).
- **Gauge (abc-symmetry):** init, multiplier and LR are interchangeable. The engine
  derives one canonical parameterization, then renders it in any gauge (μP-style,
  u-μP/unit-scaled, spherical), moving ε consistently. Getting this wrong is the
  exact bug Complete(d)P found in CompleteP's embedding ε.
- **Unit-scaling constants:** computed from theory, never fitted to training runs.
  Closed form where possible (matmul, cross-entropy); otherwise by numerical
  integration/quadrature over the assumed input distribution (elementwise nonlinearities
  via 1-D Gaussian integrals, softmax attention, gated units). Track or flag correlated
  inputs (causal attention) that break independence assumptions.

## Theory-only engine

The engine must produce its rules **purely from theory**: graph structure, primitive
rules, optimizer descriptors and stated assumptions. It must never need a training
run, sweep or fitted constant to produce a rule.

- Experiments (coordinate checks, transfer sweeps, FSLR) exist to **validate the
  theory**, first to confirm the engine's predictions correlate with reality, and later
  as regression checks. They are never an input to a derivation.
- Where the theory leaves a quantity undetermined, the engine reports it as
  undetermined; it does not fill it in empirically. Current examples: O(1) base
  constants such as the base LR, which the parameter-free work aims to remove; and
  the alignment assumptions not yet derived from the graph's structure (Tensor Programs style). The propagation
  reading (`Assumptions.propagation`), copy-sum coherence and depth-tied alignment are derived (cloud T9); the
  own-update depth alignment is still a stated input.
- Results whose theory rests on an approximation (e.g. independence, Taylor expansion)
  say so, so a validation mismatch can be traced to that approximation.

## Design principles

- **Fully general, no special cases.** Nothing in the engine may be specific to an architecture,
  a layer role (embedding, head, attention, ...) or an optimizer. Knowledge lives only in per-primitive
  rules and per-transform rules (the optimizer calculus); roles that matter are derived from graph
  structure, never from names. Presets and test models are data. If supporting a new architecture or
  optimizer needs an edit outside its primitives or its transform, the abstraction is wrong (docs/done.md P0.1; docs/todo.md P3, primitive hook review).
- **Adding a primitive or optimizer = writing one small rule**, not a new subsystem. A growing set of
  base-class hooks, each added for one architecture family, is the same warning sign.
- **Assumptions are explicit.** Alignment, coherence, nondegeneracy and desiderata are stated (`assumptions.py`,
  `Derivation.stated`) and derived from structure where possible, never hidden in code paths or solver order.
- **Formal work verifies the engine.** Each proof should verify something the engine computes or assumes, and
  should say which. A theorem about a separate model of the engine counts only as far as that model is tied to the
  shipped code. Prefer exponents and stated assumptions over fixture-specific certificates.
- **Lean, readable code.** Size is acceptable when the code is useful. Remove dead code, duplication and
  compatibility shims. Normal Python formatting, clear names, one concept per module. No one-line `;`-chained code.
- **Git, not manifests.** Version control replaces SHA256 ledgers, provenance zips and
  "preservation audits". Generated results/logs live outside the source tree
  (gitignored), never beside the code.
- **One README, one status.** No per-milestone README/REPORT pairs.

## Subagents

- **Codex writes the code whenever it can.** Implementation and fixes go to Codex Cloud first (`codex cloud exec`, model
  gpt-6.1-sol), then local `codex exec`, and only then to a Claude worker. Claude subagents review Codex's diffs, verify
  findings, lead, and do work that needs this machine (the GPU, the Windows execution golden).
- **Claude workers run on Sonnet whenever their output is verifiable**, e.g. by tests, a Lean build with the
  axiom scan, a differential or conformance check, a measured coordinate check, or a reviewer reading a
  diff. That covers nearly all implementation, proof, debugging and review work. Benchmarked on this
  repo: Sonnet 5.5 matched Opus 5.5 on code review, Lean proofs and bug fixing.
- A task being hard is not a reason to use Opus if its result can be checked: the check catches mistakes.
- Opus is for leads that coordinate workers and for judgement calls nothing can verify, such as choosing
  an abstraction or interpreting ambiguous evidence.
- Every Agent call names its model explicitly. Leads pass these rules on to their workers.
- At most 3 workers run at once per lead, since each Lean worktree build is heavy.
- **Every change gets a dedicated review before it merges.** This covers PRs, cloud-task diffs and branches from
  local leads. A separate subagent, not the author, reviews it for:
  - **correctness:** bugs, wrong math, silent fallbacks, untested paths;
  - **code quality:** readability, the generality rule, consistency with the surrounding code;
  - **bloat:** dead code, duplication, unneeded abstractions, anything that shouldn't exist.

  The reviewer reports findings with file:line evidence, and its must-fix items are fixed before the merge. New Lean
  theorems also get the adversarial statement review (docs/cloud_tasks.md, "Statement quality bar").

## Planned architecture (sketch — refine as it's built)

The engine is a **compiler** with four stages:

- **Frontend:** traces a PyTorch module, or takes a hand-built `Graph`, and produces the IR.
- **IR:** ops annotated with dims, scaling axes, and positions/sequence structure.
- **Analysis passes:** per-op rules emit exponent constraints. The solver solves them per axis,
  then extracts envelopes across axes for rules that are not a single power law.
- **Codegen:** param groups, inits, multipliers, and lr/ε/wd rules for a given optimizer.

Optimizer semantics (e.g. Adam = sign-like updates) belong in the rules. That way the compiler
*derives* laws such as the update-coherence envelope instead of hardcoding them.

**Geometry is three independent choices** (`tensor_engine/geometry.py`), any combination derived:
stream (pre-norm, or nGPT's normalised stream `Graph.residual(normalized=...)` with a learned
step), weight manifold / optimizer (`Sphere(direction, edge, per=matrix|row, step=normalized|raw,
exclude_input)`, executed by `torch_optim.EngineOptimizer`), and gauge (μP-style or unit scaling).
Presets: mup, unit, hyperp, ngpt, synthesis. Update structure can differ per parameter
(`Optimizer.structure_for`), e.g. HyperP's MuonH hidden + AdamH head.

- `ir` — scaling axes, symbolic exponents, tensor scale/geometry annotations, graph.
- `primitives` — per-op rules: forward/backward scale propagation, update response
  (CLT vs LLN), unit-scaling constants, hyperparameter placement.
- `optimizers` — optimizer descriptors: update-vs-gradient scaling, step norm/geometry,
  preconditioning exponents, ε/momentum/WD semantics, manifold retraction.
- `solve` — collect constraints from the graph → solve for exponents per parameter
  group (exact rational arithmetic) → render in a chosen gauge.
- `torch` frontend — trace a real `nn.Module` into the IR and emit a param-group /
  initialization / multiplier config usable directly in training.
- `parameter_free` — built as `EngineOptimizer(lr_free=True)` (angle-space DoG on the hypersphere,
  momentum-aware) and the current best, `anytime=True`: no lr and no planned training length. The older
  schedule-free (averaging on the sphere) and `CurvatureFeedback` variants were removed in the maintenance
  pass (findings has the restore pointers). `anytime=True` runs DoG until the weights are confined (windowed
  angle below the calibrated noise walk), then the duration rules rendered anytime (`sde.anytime`,
  eta ~ t^-1/2) and a polynomial weight average (r ~ 8) for evaluation. Against cosine tuned for each
  length it trails by a gap that grows with length (+0.017 at 16k steps, 3 seeds); a faster decay from a
  higher level (the best arms) closes about 70% of it at 8k and 35-50% at 16k (2026-10-06, not yet the default). Status and numbers in `docs/findings.md`.
- `validate` — coordinate checks, width/depth LR-transfer sweeps, per-layer
  function-space learning rates (FSLR) as a gauge-invariant verifier.

## Experiment protocol (validation must be as careful as the theory)

- **Every rule has a numerical conformance test.** For each primitive and optimizer transform,
  measure forward / backward / update / gradient-entry scales in torch at several sizes and assert
  the engine's exponents (`tests/test_conformance.py`). A new primitive or optimizer gets one
  automatically.
- **Every statistic is calibrated against its null at the operating point.** Pure noise, same step
  size, same geometry (e.g. a random walk on the sphere is already mean-reverting at real angles).
- **Detectors must be shown able to fire at different times.** A switch that always fires at its
  first opportunity has detected nothing.
- **Select constants on held-out data.** Never on the batches the result is reported on.
- **Baselines tuned per condition.** Peaks per length/width, decay-to-zero and WSD where relevant.
- **Three seeds** before a claim enters findings; report the spread.
- **Validate the shipped code path,** not an experiment's reimplementation of it.

## Published rules are references, not ground truth

Complete(d)P found a real error in CompleteP (embedding Adam ε), and papers disagree
with each other (depth α, embedding LR). Assume small mistakes may remain even in
standard modern-transformer parameterizations. So:

- The engine derives rules from its primitive/optimizer rules and stated assumptions.
  **Never tune or special-case the engine to match a paper's table.**
- Comparison tests record each paper's claimed rule separately from the engine's
  derivation. A mismatch is a finding to investigate: an engine bug, a differing
  assumption, or a paper error. Record it with its explanation; don't hide it.
- Resolve disagreements in theory first (which assumption differs, and which is right); then confirm with experiments (coordinate checks, transfer sweeps, FSLR).

## Validation targets (in order)

1. Reproduce known tables from first principles: μP (SGD + Adam), CompleteP /
   Complete(d)P (width + depth + batch/duration), u-μP gauge, Scion/HyperP
   (Muon + sphere), GQA-μP, Complete-μE.
2. Coordinate checks and LR-transfer sweeps on small GPT-style models across widths
   and depths (a single consumer GPU is the budget).
3. Geometry-aware parameter-free training vs Prodigy, AdamG and a tuned μP+AdamW
   baseline, including the settings where Prodigy is known to fail (ViT from scratch,
   mixed-scale tensors, LoRA).

## Known open questions / conflicts to resolve by experiment

- Depth α: CompleteP (only α=1 transfers) vs Complete(d)P (α=½ also works).
  Measured (findings): blocks' own updates add coherently (c^2 ~ 0.5 after one step, 0.15-0.37 after five), so α=1 is the maximal-update
  exponent; propagated changes (incoherent, ~L^-1/2) dominate the total by a constant until ~64 blocks.
  Theory (formalization rounds 5-6, uniqueness certificates):
  - α = 1 holds for any training history.
  - α = ½ needs different blocks' propagated changes to add incoherently (κ = O(1); measured 1.0-1.5). This is
    proved only for weight-independent histories, so it is still a hypothesis for real training.
  - The solver no longer chooses by its priority order (cloud T8): with the stated desiderata (nondegenerate reads,
    non-lazy blocks) α = 1 follows from non-laziness given coherent own updates, and α = ½ given incoherent ones.
- Embedding LR: u-μP (1/√fan_out) vs μS (constant).
- HyperP unembedding multiplier may let logits grow as √width — verify.
- **Engine finding:** Complete(d)P's table gives the final (pre-unembedding) norm gain a
  width-independent Adam ε, but its gradient is Θ(1/n) (engine derivation; measured at init),
  so ε should be ∝ 1/n. CompleteP's fixed reference code also uses 1/n for it. See
  `tests/references.py`.
- Batch and duration exponents in HyperP are empirical, not derived.
- Why averaging cannot replace annealing on a hypersphere: cosine decay gains 0.04-0.06 there while
  schedule-free averaging gains ~0 (Euclidean scale-invariant training decays the angle implicitly as ||W||
  grows). Open (findings); the schedule-free code was removed in the maintenance pass (restore pointers in
  findings).
- SOAP's lr drift is the rotated gradient's spread, a structural input (`Rotated(spread=...)`),
  measured ~(0.75, 0.2). Theory (cloud task T7): spread = clip(2(1 − a), 0, 1) from the rotated gradient energy's
  decay exponent a (`Rotated(decay=a)`); a itself is still a structural input, so (0.75, 0.2) is not yet predicted.
- Depth coherence: the *total* stream change adds incoherently at practical depths because
  propagated changes dominate by a constant; blocks' own updates are coherent as CompleteP assumes
  (see `docs/findings.md`). The crossover is an O(1)-constant question.
- **Per-group constants** (findings): with engine exponents, per-group lr constants (hidden /
  embedding / vector) still differ by up to ~5x and are worth ~0.05 nats; they transfer across
  width. So the lr-free problem is a few scalars, not one, unless the engine predicts them.
  Cloud T11: the engine now predicts each class's step-1 function-space step (≈1 of measured), but no step-1
  criterion explains the sweep's constants; the horizon compresses the embedding's to within ~1 octave, the vector
  class is still unexplained.
  On the hypersphere (HyperP: MuonH hidden, AdamH head) matrix constants nearly collapse; left:
  head ~4x smaller angle, vectors ~1.5x larger lr (findings).
- Prodigy's d is a running max, so an overestimate is permanent; it still needs
  warmup/schedule.

## Reference material

- `formal/` — Lean 4 + Mathlib proofs of the engine's claims. Single source: `tensor_engine/claims/`
  (one module per area: sums, linear, norm, attention, elementwise, updates, calculus, schedules, solver,
  composition) holds each claim (exact finite-size identity + exponent coefficients / constants); the rules,
  the optimizer calculus and `sde.py` compute from them, and `python -m tensor_engine.claims --write`
  generates `formal/TensorEngine/{Generated,Axioms}/<Area>.lean`. Proofs: `Proofs/<Area>.lean`. Executable
  ops: `Ops/<Area>.lean` (bridged to ℝ in `OpsReal/<Area>.lean`); claims are stated about them, and the
  `primcheck*` exes + `tests/test_lean_differential*.py` check them against the executed `torch_ops.py`
  (and `torch_optim.orthogonalise`). LP certificates for derivations: `claims/solver_certificates.py`.
  `tests/test_claims*.py` fail on a stale generated file, a rule not computing from its claim, or any
  `sorryAx`. Checklist: `docs/formalization.md`. Toolchain on D: (Lean 4.34.1, Mathlib v4.34.1); set
  `ELAN_HOME='D:\Lean\elan'` and put `/d/Lean/locked` then `/d/Lean/elan/bin` on PATH, otherwise the Lean
  tests are skipped. `/d/Lean/locked/lake` limits the machine to 2 concurrent Lake runs (each capped at
  `LEAN_NUM_THREADS=6`). Too many parallel Lean builds froze the PC on 2026-10-03, so never call
  `/d/Lean/elan/bin/lake` directly.

- Generators (they write Lean files that tests check for staleness; the three `claims` ones print without `--write`):
  `python -m tensor_engine.claims --write` (Generated/Axioms Lean), `python -m tensor_engine.claims.solver_certificates
  --write` (also `tools/solver_certificates.py`), `python -m tensor_engine.claims.coefficient_certificates --write`
  (also `tools/coefficient_certificates.py`), `python -m tests.gen_rulecheck_claims` (Rules/Claims.lean). Tests:
  `python -m pytest -n 8 --dist loadfile --basetemp=<dir>` (parallel, one worker per file; plain `python -m pytest`
  is serial); markers `lean` (runs `lake`), `slow` (> ~10 s), `reference` (needs `prodigyopt` or `references/`)
  select with `-m "not lean"` etc. (README "Running the tests").
- `docs/todo.md` — prioritised todo list; keep it current.
- `docs/formalization.md` — formalization checklist (what is proved in Lean, what is next); keep it current.
- `docs/findings.md`: current beliefs, meaning what is established and what is hypothesis, plus a one-line index of
  the dated entries. The full entries are in `docs/findings_log.md`, newest first. Add an entry there and an index line
  here when validation contradicts or refines the theory.
- `references/` (gitignored) — shallow clones of reference implementations (nanoGPT-mup
  CompleteP branch, ArchScale/HyperP, mup, prodigy, schedule_free, unit-scaling, ngpt, modula).
- `docs/papers/*.md` — source-anchored references for 56 papers (index: `docs/papers/index.md`): every formula,
  rule table, assumption and theorem as the paper states it, anchored to `file:line` in its arXiv TeX
  (`references/papers/`, gitignored, pinned in `docs/papers/sources.txt`); paper errors (9a) and where our files
  disagree (9b) are kept separate. **Check every rule you attribute to a paper against its file here before stating
  or using it**, and never state a paper's rule from memory: agents have hallucinated these (e.g. a depth factor on
  CompleteP's α = 1 Adam LR, which its Table 1 does not have). A paper without a file here: read its TeX first.
- `docs/research/*.md` — dense technical notes (exact formulas, tables, engine
  requirements, validation targets, critiques) for each paper. Read the relevant note
  before implementing a primitive/optimizer rule. Items marked "verify against code" or
  "my analysis" were not confirmed from the paper text. These are interpretations: where a note and
  `docs/papers/` disagree, the paper file wins (its 9b section lists known disagreements).
- Source PDFs: `D:\MyStuff\Study\Papers\mup\`, `D:\MyStuff\Study\Papers\optimizer\`,
  and `D:\MyStuff\Study\Papers\nGPT ...pdf`.
