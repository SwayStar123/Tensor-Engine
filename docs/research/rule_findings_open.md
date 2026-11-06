# Open rule findings

Open rule findings and conformance gaps (todo P2.13-15a, P2.17, P3.24).

## P2.13 Positions and batch
Settled 2026-10-29 (findings; done.md "Open rule findings, P2.13-15"). Open:
- positions grown with the batch on a ray (positions = seq, seq growing tokens per step) count the step noise twice
  (Adam lr ~ B): stated (`PER_TOKEN_POSITIONS`), refused only when `positions` names `batch` / `tokens`; the ray-level
  coupling needs a link between the graph's axes and `sde`'s;
- the noise count per token along width and depth (separate from the sign-coherence P_eff), assumed fixed;
- one structural mark on a loss input for "pairwise" (validate._objective / _loss_positions read shape, TP its K axis,
  the frontend Axis.keys); the shape test misreads a loss input with two position axes.

## P2.14 Rule findings
Settled 2026-10-29 (findings). Open, each narrowed:
- now that the rule language landed (#16): `delta_rule`'s cross-slot second-order terms (dq dk, dk dv, dβ dk; bind only
  if two inputs both change past their init scale);
- a pre-norm stream's final norm: its tangential share falls with width at CPU sizes (slope about -1/4): constant or a
  small exponent (GPU sweep, width >= 4096);
- concat's training backward over-estimates a diluted part under column-normalised updates
  (`INPUT_PROPORTIONAL_UPDATE`): route, an optimizer-derived input-proportional property per consumer read by
  `Concat.backward` (beside `Assumptions.update_alignment`), plus Lean `BwdHyp.concatTraining`; a width part next to a
  fixed part cannot be traced (a `Dim` that is a sum of power laws);
- `gradient_scale=INIT` overstates W_q's SGD lr (understates Adam / Muon eps) by (T / D)^1/2 once T_eff > D (keys and
  values read from one input of width D); `damping` / `onset.orders` step-1 transients likewise. Route: the keys' and
  values' common producer from `provenance`, its width setting the T_eff / D term in `Contract.backward`.

## P2.15 Final-norm epsilon
Validate the final-norm epsilon finding (large width; low priority).

## P2.15a MoE granularity conformance
Found 2026-10-29 (findings_log "Found in passing", todo P2.15a): `test_routing.py::test_granularity_conformance` passes
on 3 seeds only through one top-k flip; the 6-seed median routed change is about -0.45 against the engine's 0 under
either eps convention (selection flips at 32 tokens, or a rule finding). grouped / hyperp delta W_o sits at its 0.25
tolerance (0.248). Both block redefining `validate.BASE_EPS` on the mean loss (dropping the `/ seq` and the
experiments' hard-coded `BASE_EPS / 8`, `/ 4`): tried, moves both past their tolerances.

## P2.17 Input norm types
One-hot vs dense RMS in the IR, with operator norms per layer from them. The executor's base constant is fixed; the
engine side still assumes O(1) inputs. Vocab as a scaling axis; the u-muP vs muS embedding-lr question.

## P3.24 Conformance with a frozen stream start
Freezing a depth-scaled stack's embedding fails conformance loudly (onset's stream start stands for a typical layer's
stream, but the recorded tensor is the frozen embedding's output). Pinned by a test; needs onset and the recording to
refer to the same quantity.
