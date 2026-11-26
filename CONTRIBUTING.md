# Contributing

## Goal

μP-family papers (μP, Depth-μP, CompleteP, Complete(d)P, u-μP, μnit Scaling, GQA-μP, Complete-μE, HyperP, Scion, ...)
hand-derive per-parameter rules (init, multipliers, lr, Adam ε, weight decay, residual factors) for one architecture and
one optimizer. This engine **derives them automatically** for any network built from supported primitives and any
optimizer in its optimizer calculus, along width, depth, batch size, training duration (and heads / groups / experts).
It is geometry-aware: tensors carry norm types, parameters manifolds, optimizers step geometries, so unit scaling and
hypersphere training are native.

The engine is a library. A user traces their model, gets correct coefficients plus the assumptions they rest on, tunes
the O(1) base constants on a small model, and transfers. The engine's job ends at coefficients: no tuning helpers, no
constant estimation. Formal work serves coefficient correctness and must be tied to the shipped engine.

## The derivation recipe

1. Every tensor gets a scale exponent per scaling axis.
2. Stability at init: activations and gradients Θ(1); input-independent weights contract like √fan_in (CLT).
3. Maximal update: each update moves its layer's output by Θ(1) (Θ(1/L) per residual block); updates correlated with
   inputs contract like fan_in (LLN). Alignment is a stated assumption, not a hard-coded truth.
4. Depth: residual multiplier L^-α (α ∈ [½, 1]) with matching lr / ε factors.
5. Optimizer calculus: how the update scales with the gradient (SGD linear; Adam / sign / Lion / Muon scale-invariant)
   sets the lr exponents, the abc-symmetry that applies, and where ε sits (ε tracks the quantity it is added to).
6. Weight decay keeps decay the size of the update; on a fixed-radius sphere the radius replaces it.
7. Batch / duration: SDE factors on top; beta1/beta2 clocks follow each group's declared slow/hybrid/fixed memory class,
   per parameter data exposure (MoE experts see B·a/N). Complete(d)P's ε ∝ √(D/B) is a recorded disagreement
   (`tests/references.py`).

Geometry is three independent choices (`geometry.py`): stream (pre-norm or nGPT's normalised stream), weight manifold /
optimizer (`Sphere(...)`, executed by `torch_optim.EngineOptimizer`), gauge (μP-style or unit scaling). Unit-scaling
constants come from theory (closed form or quadrature over the assumed input law), never from fits.

## Theory-only engine

Rules come purely from graph structure, primitive rules, optimizer descriptors and stated assumptions; never from a
training run, sweep or fitted constant. Experiments validate the theory and act as regression checks; they are never an
input. What the theory leaves open (base constants, alignment assumptions not yet derived) is reported as undetermined
or stated, never filled in empirically. Results resting on an approximation say so.

## Design principles

- **Fully general, no special cases.** Nothing specific to an architecture, a layer role or an optimizer. Knowledge
  lives only in per-primitive rules and per-transform rules; roles are derived from graph structure, never from names.
  Presets and test models are data. Supporting a new architecture or optimizer = one small rule; a growing set of
  base-class hooks for one family is the warning sign. Derive everything the engine can derive: tests, gates and
  experiments compare against the derivation's predictions, never hand-written exponents, constants or cases.
- **Assumptions are explicit** (`assumptions.py`, `Derivation.stated`), derived from structure where possible.
- **Formal work verifies the engine.** Each proof says what engine computation or assumption it verifies; a theorem
  about a separate model counts only as far as that model is tied to the shipped code.
- **Lean, readable code.** No dead code, duplication, unneeded abstraction, or `;`-chained lines. One concept per
  module. The LP is exact rational. Tests must test what they claim (no count-only asserts, no tolerances loosened to
  pass, no silent opt-outs).
- **Short docs.** Docstrings do not restate signatures; comments are one line where possible; overlong prose is bloat.
- **No backwards compatibility.** Never keep aliases, shims, deprecated paths or schema migrations; update callers in
  the same change.
- **Generated results live outside the source tree** (gitignored).

## Experiment protocol

- Every primitive and optimizer transform has a numerical conformance test (`tests/test_conformance.py`).
- Every check registers a planted fault it fires on and a clean case it passes (`tests/plants/`, enforced by
  `tests/test_plants.py`); a bool verdict names its polarity (`tensor_engine.checks`).
- Every statistic is calibrated against its null at the operating point; detectors must be shown able to fire at
  different times.
- Constants are selected on held-out data; baselines are tuned per condition; three seeds before a claim enters
  findings; validate the shipped code path, not a reimplementation.
- A conformance or first-step miss beyond its calibrated band is a failing test or a listed known miss
  (`tests/known_misses.py`: the list only shrinks, and is empty for the release models at release).

## Published rules are references, not ground truth

Papers contain errors (Complete(d)P found CompleteP's embedding ε) and disagree. Never tune or special-case the engine to
match a table. `tests/references.py` records each paper's claim separately from the engine's derivation; a mismatch is a
finding to explain (engine bug, differing assumption, or paper error), resolved in theory first, then by experiment.
Check every rule you attribute to a paper against the paper itself; never state a paper's rule from memory.

## Running

See the README: setup, the test tiers (`python -m pytest`), the source checker (`python -m tools.code_check --list`,
these rules as AST invariants) and the Lean build.
