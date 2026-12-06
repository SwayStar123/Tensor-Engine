# Contributing

## Goal

The engine derives per-parameter scaling rules (init, multipliers, lr, Adam ε, weight decay, residual factors) for any
network built from supported primitives and any optimizer in its calculus; the README explains the derivation and the
library workflow. The engine's job ends at coefficients: no tuning helpers, no constant estimation. Formal work serves
coefficient correctness and must be tied to the shipped engine.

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

## Test tiers and experiment protocol

- Every test names the shipped behaviour it protects (coefficients, refusals, stated assumptions, public API,
  generated Lean/claims currency); a test that cannot is deleted.
- A merge runs the per-change tests its diff can affect (`--changed-since <base>`), and each `on_change` test only when
  the diff touches its own file or key paths; the full suite runs at release.
- Experiments that validated a finding are not kept as tests. The release replicas' rules are frozen by a per-change
  derivation golden (`tests/golden/`).
- Every primitive and optimizer transform has a numerical conformance case (`tests/test_conformance.py`, on-change). A
  primitive's case retires once its rule is Lean-credited and its torch op is differentially checked against Lean.
- A shipped check has a planted fault and a clean case (`tests/plants/`, on-change); a bool verdict names its polarity
  (`tensor_engine.checks`).
- A shipped check's statistic is calibrated against its null at the operating point; a closed-form null replaces the
  simulation. No fuzzers: a bug class worth hunting gets a proved decision procedure.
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
