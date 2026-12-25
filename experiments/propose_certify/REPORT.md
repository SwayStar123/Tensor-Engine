# Propose and certify (prototype, master bbf02df)

Question: can one generic mechanism give AutoP's breadth (an answer for any traced op) without giving up soundness,
by splitting the work into a proposer (generic, numeric, unverified) and a checker (the verified core)?

Answer: yes for a single unknown op between known ones, no for a whole model as a black box.
On the 193 Core ATen overloads (one op between two trained layers, Adam): 88 of the engine's 100 refusals get a
proposal, the proposal equals the engine's table on all 54 overloads both answer, and the checker certifies none
of the proposer's facts. On the 26 community models as black boxes: 0 proposals.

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
  The sweep ran in two halves plus a rerun of 33 overloads after the sum-splitting fix; `report.py --aten` merges them.

No file reads an op name to decide anything (names appear in labels and in the driver's lookups only).

## Measurements

**193 Core ATen overloads** (the coverage tracker's probe: `right(op(left(x)))`, widths 88 to 776, 192 seeds).
156 probed, 35 without a probe layout, 2 killed the process (`_native_batch_norm_legit.no_stats` segfault,
`_cdist_forward` hang).

| | Adam | SGD |
|---|---|---|
| engine derives, proposer proposes | 54, all equal | 54, all equal |
| engine derives, proposer silent | 2 | 2 |
| engine refuses, proposer proposes | 88 | 72 |
| engine refuses, proposer silent | 9 | 24 |
| engine refuses, proposer crashes | 3 | 4 |

- Coefficients (Adam): 468 equal to the engine's (134 on exponents the engine's own certificate certifies), 562
  proposed where the engine is silent, 64 refused inside a proposal (no gradient reaches the parameter, or a NaN).
  Certified from the proposer's facts: 0. Order-free (a pin-free dual exists): 918 of 1,030 answered.
- The 88 Adam proposals fall into 27 tables; 35 overloads (25 of them movement ops) get the table of the identity.
  By class: movement 30 of 30 refused are proposed, linear 9 of 11, pointwise 15 of 20, scale-free 13 of 13,
  homogeneous 6 of 9, other 15 of 16.
- Self-check (the model rebuilt at the proposed scales, every row re-measured, tolerance 0.2): Adam 84 of 87
  proposals pass, SGD 71 of 72. The misses: `amax`, `max.dim`, `topk` (the readout's init predicted -0.50, measured
  -0.26: a maximum of n Gaussians grows like a logarithm and the first pass snapped it to a power) and `atanh` under
  SGD (+1.00 against +0.73). Those four proposals are wrong or unsupported and would ship as `refused`.
- 3-layer ReLU MLP: Adam init 0, -1/2, -1; lr 0, -1, -1; eps -1, -1, 0 (AutoP's README table and the engine's);
  SGD lr 1, 0, -1.

**Community corpus** (26 cases, widths 88 to 376, 24 seeds, the whole model as one program).

- The recorder runs all 26, including the 6 the frontend refuses: 3,052 ATen calls, 62 overloads.
- Proposals: 0. 23 have a term with no clean exponent (gpt2 +1.17, llama +0.20, whisper +0.65, each with error
  <= 0.03), 2 crash (a float32-only grouped matmul under the float64 probe), 1 timed out (diffusers UNet).
  Snapping every slope regardless (`PROPOSE_SLOPE_TOL=0.26`) gives infeasible row systems, not answers.
- The engine derives 20 of the 26; its own certificate certifies 10 of their 807 exponents today.
- Locally: 35 of the 62 overloads (1,969 calls, 65%) have a sandwich proposal above; 20 (935 calls) are names the
  193 set does not hold (`t`, `transpose.int`, `_unsafe_view`, `detach`, `silu`, in-place variants, fused
  attention); 6 have no probe layout (`embedding`, `index.Tensor`, `bmm`, `convolution`, `native_group_norm`,
  `_local_scalar_dense`); `div.Tensor` is silent. No model has every overload covered.

## Where the proposer is wrong or silent

- **A whole model is not a power law at reachable widths.** llama's first embedding term has local slopes +0.24,
  +0.20, +0.02, +0.03 between 88 and 1,528: a crossover between two terms. AutoP-style black-box slopes at such
  widths would snap to a wrong half-integer with a small error bar; the strict snap is why the corpus count is 0.
- **A wrong proposal was produced and only the engine caught it.** With a skip head the output sum mixed two
  differently scaling branches; the proposer pinned every parameter and proposed lr -3/2 where the engine derives
  -1 (four bitwise overloads). Fixed by splitting such sums into their operands.
  The self-check tests consistency of the measured model, not truth.
- **Four proposals fail their own self-check** (`amax`, `max.dim`, `topk`, `atanh` under SGD): slow logarithmic
  growth read as a power. The self-check is therefore part of the proposer, not an optional extra.
- **Where the engine is silent nothing tells a wrong proposal from a right one.** The 562 coefficients are
  AutoP-level: plausible, self-consistent, unverified.
- **Silence is often correct, sometimes just noise.** `reciprocal`, `tan`, `div` (no second moment), `amin`,
  `min.dim`, `_log_softmax` (slopes +0.13, +0.17: logarithms, not powers) have no exponent to find. Most of the 16 SGD
  "no clean exponent" refusals of reductions sit within 0.05 of a half-integer with error 0.09 to 0.10: more seeds would
  answer them (the update's RMS through a 1-wide readout is heavy-tailed).
- **A proposal is about the probed arguments.** Pooling with kernel 1 and `sort` read as the identity; `sqrt` and
  `log` see NaNs under a centred input and return partial tables; `arange` and `empty` get a table about a constant.
- **Typical-scale statistics miss rare events** (a pad-token row, a mask that fires once per batch): the
  interquartile mean drops them by construction.
- Finite-size, as with the index-map probe: extents are 8p with p prime so no two axes coincide, and a degree is
  accepted only if it holds at every width and seed (`gemma3` is refused on exactly that).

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

The proposer alone deletes no rule: a rule is the certified answer, a proposal is not.

- With the label plumbing and `opaque`: the catch-all refusals (`aten_lowering.py:417` "has no scalar law" and its
  siblings; 88 of 100 probed refusals) become proposals. Refusals that state a real obstruction stay.
- With the measured signature: one generic differential (rule instance vs measured signature, every primitive,
  prime extents) replaces the hand-written per-primitive cases of `tests/test_conformance.py` (2,972 lines) that
  compare forward, backward and update exponents. Candidate only: its power must first be shown by the existing plant.
- With the index-map reader and the one sum rule in the core (steps 6b, 6d): the movement and linear-reduction
  rules become instances of two rules and their modules go: `reshape` 796, `pool` 681, `concat` 441,
  `spatial_pool` 312, `feature_reduce` 273, `position_reduce` 252, `unfold`, `expand` (about 3,100 lines). The sweep's
  evidence: all 30 refused movement overloads are proposed, 25 with the identity's table.
- Not deletable by this route: `norm`, `softmax`, `attend`, `route` (their facts are per-claim, step 6e).

## Not done

- AutoP was not run (its repository is outside this session's access); the 3-layer MLP table is compared with the
  transcription's literal excerpt (`docs/papers/autop.md`, [RM:83-91]).
- Width-like axes only: the proposer needs the same parameter tensors at every size, so depth, batch at fixed data
  and duration are out. No optimizer state (first step only: Adam is sign descent, eps -> 0); no weight decay.
- The checker is a Python model; only `maxClosed_sound` is Lean.
- The local-signature design is argued from the sandwich results; the `opaque` primitive itself is not built.
