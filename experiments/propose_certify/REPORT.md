# Propose and certify (prototype, master bbf02df)

Question: can one generic mechanism give AutoP's breadth (an answer for any traced op) without giving up soundness,
by splitting the work into a proposer (generic, numeric, unverified) and a checker (the verified core)?

Answer: yes for a single unknown op between known ones, no for a whole model as a black box.
MEASURED_SUMMARY

No shipped code changes. Runs: torch 2.14.1 CPU, verified core built, 4 cores.

## Prototype

- `measure.py`: a `TorchDispatchMode` recorder sees every ATen call of a forward pass (the JAX-trace analogue; no
  export, no fx). Per call: what it depends on, and its joint Euler degree in its float operands by re-running it
  on scaled operands (None: not homogeneous, a "site"). Terms: RMS of a value at init, of one parameter's update
  acting on it (a 1e-5 relative step along -g or -sign g, float64), of each gradient.
- `propose.py`: each term's exponent is its log-log slope over widths 8p, p = 11, 23, 47, 97 (interquartile mean
  over seeds, bootstrap error; proposed only within 0.13 of a half-integer with error <= 0.08). Each term's degree in
  each parameter's scale is read by rescaling the parameter. Rows: init `S_v <= 0`, move `E_{v,p} <= 0` at site
  inputs, first data uses and the output; learn `E_{u(p),p} = 0`. A parameter some term is not homogeneous in is
  pinned at the measured scale. Exact lexicographic LP (`lp.exact_dual`), each step with its dual.
  `self_check`: the model rebuilt at the proposed scales, every row's term measured again against its prediction.
- `check.py`: the checker's obligations in exact arithmetic (a Python model of the core's part): duals, an
  order-free test (a dual that fixes nothing proves the same value), and per measured fact a core decision. No
  measured fact has one, so nothing the proposer says is certified.
- `MaxClosed.lean`: `maxClosed_sound`, proved over the core's own `Form` / `Row` without Mathlib (axioms: propext,
  Classical.choice, Quot.sound): rows with at most one positive coefficient are closed under the pointwise max of two
  feasible points. It is the lemma under the coincidence theorem (certified_autop.md T1).
- `classify.py`: each op's structural class as a black box (movement, linear, pointwise, homogeneous, ...): which
  existing core decider its facts would go to.
- `run_aten.py`, `run_corpus.py`, `report.py`: the measurements below (`results/propose_certify/`, gitignored).

No file reads an op name to decide anything (names appear in labels and in the driver's lookups only).

## Measurements

MEASUREMENTS

## Where the proposer is wrong or silent

CANDID

## Design: where the proposer sits

The measurements decide it: a local signature of one op is a clean power law and composes; a whole model is not.

1. **Unit of proposal = one op's rule instance, never an answer.** A traced call no arm and no lowering reads
   becomes one IR op of one new primitive (`opaque`): the recorded ATen call kept executable, no term. Its rule
   instance is the op's measured signature in isolation, under a centred Gaussian input at prime extents: per operand
   the Euler degree, the forward exponent, the backward exponent under an independent cotangent and under the
   coherent one (the four numbers the sandwich LP needs), and its structural class. The engine's LP composes them
   as it composes hand rules. No per-op code; AutoP's rule table for JAX primitives has no counterpart.
2. **Structure first, statistics last.** What can be read exactly is read exactly: extents and index maps (the
   index-map reader, `cl-smarter-index-map`), degrees and pointwise / linear structure (`classify.py`), torch's own
   decomposition. For movement and linear ops the statistical exponents then follow from the one sum rule
   (`max(E + mean, E/2 + scale)`) and need no slope. A measured slope is the last resort and is labelled as such.
3. **The certificate carries it.** A row built from an `opaque` call cites a call kind the core has no rule
   instance for. `Core/Chain.lean` already reports each exponent certified or uncertified with its first rejected
   row, so every exponent whose dual (through its pins) reads such a row comes back
   `uncertified: proposed <fact>` from the verified checker. Python cannot upgrade it.
4. **Four labels per coefficient**, computed from the checker's report: `certified`; `conditional` (certified
   given named premises, today's `stated`); `proposed` (the first proposed fact its proof reads, the probe's
   extents and input law, and the self-check's result); `refused` (no clean exponent, a row system with no
   solution, or an op the probe cannot isolate).
5. **It cannot be mistaken for a certified answer** because: the label is the core's; `Verification.level` gets
   `PROPOSED` below `STATED`; a proposed coefficient is a distinct type that `init_`, `param_groups`, `codegen` and
   `EngineOptimizer` refuse unless the caller passes `proposed="accept"`; `trace` keeps refusing unless
   `propose=True`; proposed values never enter goldens, claims credit or `rules_data` without their level; and
   wherever the engine also derives the fact, a shipped check requires equality (a mismatch is a failing test).
6. **What the core must prove**, in the order the class counts below give: (a) the order-free test (a pin-free dual;
   `maxClosed_sound` is its existence half); (b) index-map facts for movement ops (`AxisImage`, `Selection`: the
   deciders exist, the reader table is missing); (c) degrees of lowered terms (`Degree.lean` exists; reach grows
   with the ATen lowering, I3 onward); (d) the sum rule over an index map with weights (linear ops: `Reads`,
   `Moment`); (e) per-claim work for the rest (order statistics, norms' statistics). Each upgrades proposals to
   certified wholesale, with no proposer change: the proposer is the queue, the core is the service.

## First landable step

The order-free verdict in the verified checker: `Core/MaxClosed.lean` (the scan and `maxClosed_sound`, from this
branch) plus, per solved exponent, a second dual that holds no pin; `certificate.Report` gains `order_free`. It needs
no proposer, changes no coefficient, labels every exchange-face coefficient (the Q/K split, the one-matrix alpha) as
order-dependent in the report, and is the checker half of T1. Test: one plant (a two-positive row) and one clean
case, at the boundary only.

Second: the label plumbing with zero proposals (`Level.PROPOSED`, the refusing consumers, the `opaque` call kind
rejected by `Chain.lean` with a plant). Third: `opaque` for movement ops only, facts from the index map, no slope.
Fourth: the measured signature for the rest, behind `propose=True`.

## Deletions

DELETIONS

## Not done

- AutoP was not run (its repository is outside this session's access); the 3-layer MLP table is compared with the
  transcription's literal excerpt (`docs/papers/autop.md`, [RM:83-91]).
- Width-like axes only: the proposer needs the same parameter tensors at every size, so depth, batch at fixed data
  and duration are out. No optimizer state (first step only: Adam is sign descent, eps -> 0); no weight decay.
- The checker is a Python model; only `maxClosed_sound` is Lean.
- The local-signature design is argued from the sandwich results; the `opaque` primitive itself is not built.
