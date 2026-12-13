# Handoff: primitive-moments (R10 stage 2, certified moments; todo O35)

## Goal
Every moment the engine reads (activation moments, scalar maps, softmax rows, chi^2, sinkhorn, ...) comes from the
verified core's certified enclosures under one read policy, and each per-op moment module is deleted as its kind
moves. Read policy (M1): enclosure of relative width <= `constants.MOMENT_TOLERANCE` (1e-4), read at its midpoint
(`constants._checked`, `_midpoint`), refusal (DerivationError) when not certified, no float fallback. Errors add
linearly. Report per merge: kinds on the evaluator (n/44), modules deleted, lines +/-, tests and test-seconds removed,
bugs found; release derivations byte-identical unless derived, explained and checked at three seeds.

Widened scope (orchestrator, owner-approved, O35): fold sinkhorn_moments.py, sinkhorn_defect.py, softmax_moments.py,
softmax_mehler.py, mehler_tail.py, key_share.py, lag_enclosure.py and the per-op parts of step_constants.py,
constants.py, gauss_quad.py into the one evaluator; one tolerance policy; report how many of the 137
FirstStepRefused/LimitRefusal sites become derived values (survey: `primitive-moments-o35-refusal-map.txt` in the
orchestrator's side-session notes folder; only 3 numeric sites are directly certifiable, 7 need a nested integral:
norm:919,938, softmax:709,718, pool:381, sink_softmax:216,220). n/44 is evaluator-level here: per-kind propagation is
primitive-calc's pc/all (`defn/laws.py` derives predict for 44 kinds, first_step for 32 of 33).

## Merged
- f3d4a0a10c: quad table restamped (stale since #754: every quad request had run live).
- 4e402363c4 (M1): activation moments / abs / derivative moments / kurtosis from core `quad`; float Gauss-Legendre
  deleted; Core/Gauss growth through exp(-u^2), 1/sqrt, abs, sign; `NoWeakDerivative` for a derivative through a
  varying sign. Goldens byte-identical.

## Open branches (all pushed)
- `pm/nest` (8bbdcb2ebd, on master 4cfb35f15): core nested Gaussian integral (`nest`, `nest-shift` protocols;
  `Nest.integrate_sound`, `Nest.translated_sound`, `complement_power`), expm1/log1p, translated Gaussian blocks with
  interval Taylor moments. Probes: all 27 softmax points (G 2/64/131072, sigma .5/3/48, l 2/(1,1)/4) <= 8.9e-5
  relative, ~29 s/request; chi^2 E[m^j/(m+eps)^l] and E sqrt(S) to 1e-5. No engine caller wired. Lean build 7,384
  jobs ok, test_gauss_quad 106 passed, test_claims 409 passed (worker's logs). STATE: fixed at 80a397116 after one statement review + one code review (both CHANGES, all items fixed: tail domains for log1p/inv, axioms in Axioms.lean, smoke tests, expm1 opcode removed, one walker, typed refusals, work caps). Merge gate on master+nest (1763f7cd5): core, full Lean build, generators clean; the test run OOMed under its own 14G cap and a rerun at -n 4 was cut by the wind-down: rerun the gate tests, then land.
- `pm/m2a`: damped first-step Adam moments (`finite_width.SignAction`) from the core. STATE: m2a is fixed at 2b58731cb (every decade 1e-20..1e14 certifies, continuity with the sign limit restored) and waits on pm/nest. Generic Grow rule: positive constant lower bounds through abs/sq/mul/exp/add, reciprocal of a positive floor (statement review APPROVE). Scalar-map part dropped (per-primitive hooks). After pm/nest lands: merge master (conflicts likely in Core/Gauss.lean, Proofs/Core/Gauss.lean grow_sound, quad_table.json digest), rebuild core, regenerate the table, gate, land.
- `pm/wire` (from pm/nest): softmax_moments + step_constants.chi2_mean onto `gauss_quad.nested`, float code deleted,
  nest requests recorded in the quad table. STATE: 3c03f84a4 (also pm/wire-wip), contains reviewed pm/nest. Lean part (translated outer-series rule, batch path) reviewed APPROVE; Python review CHANGES, all items addressed (smaller-share simplex, small-RMS heat expansion, Bernstein root brackets, signed RowLaw/sink/sandwich interval propagation, boundary tests, 679 more table replies); goldens unchanged, claims 409 passed; final combined rerun not done. Remaining refusals: feature_softmax roots (4,2) and (8,3). Uncredited: the Gamma/Laplace and chi^2 log-coordinate identities. Land after pm/nest (merge master, gate).
- `pm/m1` (merged as 4e402363c4; delete once nothing branches from it).

## Next, in priority order
1. Land pm/nest after its statement review + code review (verified core: one of each, no review-fix loop; a later hole
   becomes a failing test or corrected statement).
2. Land pm/wire: softmax_moments.py float machinery and chi2_mean's scipy path deleted; callers (constants.
   cross_entropy_gradient_ms, primitives/softmax.py, feature_softmax.py, pool.py, softmax_mehler.py, norm.py,
   claims/step_constants.py) read enclosures. Watch: Möbius cancellation in `expect` (apply the policy to the final
   read); 1e-10 floats -> 1e-4 midpoints may move golden digits (explain each, three-seed check, never update goldens
   silently); per-request cost (needs caching + table).
3. Bivariate quad in the core (retires mehler_tail's cited Mehler/Parseval tail; scalar-map 2-D correlation).
4. Scalar-maps compiler from Defn `Co` terms once primitive-calc's wave1 lands `defn/scalar.py` (reuse its
   `_function` Co fn -> core-instruction mapping, refuse on "?"); then delete `scalar_moments`, `_act_corr_value`,
   `gaussian_mean*`. Never add per-primitive hooks (a pm/m2a draft did; it was dropped).
5. Sinkhorn: absorb pool lead f5e91427's P476/P477 work once it lands (don't build a parallel version), then
   sinkhorn_moments / sinkhorn_defect onto the evaluator.
6. key_share (0F1 characteristic-function integral), lag_enclosure, channel_law (log-chi^2 convolution, sphere),
   effective_positions (Laplace integrals: nest), precision/range block maxima: each needs a capability noted in
   pm/m2a's first report (order statistics, nested, non-Gaussian laws).
7. Lean credit for the Laplace/Gamma identities identifying each functional with its program (outside the core today).

## Ownership (agreed)
- This lead: constants.py, gauss_quad.py, quad_table.*, mehler_tail.py, softmax_moments.py, sinkhorn_moments.py,
  scalar_maps.py (pc touches 4 lines), new evaluator modules, `Core/Gauss*`, `Moment*`, `Law*`, `Nest*`, `Shift*`,
  `Series*`, `Envelope*` and their proofs.
- primitive-calc (local_b7af77d5): `tensor_engine/defn/*`, `Core/Term*.lean`, `Core/Scalar*.lean`, branches pc/wave1,
  pc/all; gets radial.py, selected.py, sphere.py after wave1. Ping it before changing any public name `defn/laws.py`
  calls. Sliced-weight unit constant (1/sqrt(8) not 1/sqrt(16)) is its `Projection.apply` count.
- blind-diff: `Core/Reads*`, ReadsApi, Term.lean edits.
- Owner rule (2026-12-13): a bug in a hand-written per-op rule is not patched; record it in todo R10 "Primitive: cases
  the derivation must get right". Bugs in the evaluator / core / shared machinery are fixed.
- If the evaluator becomes the first reader of a term's gradient: refuse embedding `padding_idx` / `scale_grad_by_freq`
  (linear's term models them wrong), with a reason and a plant.

## Traps
- The quad table is read only when its stamp names `tools/build_core.py:sources_digest()` (the quad op's Lean import
  closure). Any Core change in that closure stales it silently (everything runs live, slowly): regenerate
  (`python -m tensor_engine.quad_table --write` after `build_core`) in every Core-touching change. pm/nest, pm/m2a
  and pm/wire all touch Core: whichever lands second must regenerate.
- Master failures not ours (2026-12-13): test_release_tree + test_plants (sinkhorn_defect.py unlisted, its `_moment`
  unplanted; from 620d443e45), test_formalization_map (KeyError 'sub-damping Sinkhorn column defect', lean_decl_deps),
  test_typed_refusals (base_std; memory_clocks beta), test_lineage spatial transform 'shear'.
- test_claims / formalization_map Lean tests fail if run before the Lean library is built: build first.
- Box: MSYS_NO_PATHCONV=1 for boat paths from Git Bash; build_core needs `libuv1-dev`; venv outside the checkout.
- Codex workers slip in out-of-scope edits (pm/m2a added a primitive hook family; lean_imports --write removes an
  unrelated import in Proofs/Core/Axioms.lean): diff the final head by path before landing.
