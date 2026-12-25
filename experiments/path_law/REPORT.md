# Path-law spike, stage 0 (master bbf02df)

Scripts: `stage0.py` (family export, cost, cells, path mix), `generic_point.py` (cost at real log-sizes),
`gram_atom.py` (the Gram atom against `finite_width` and the cut depth law); the numbers below are their output.
`tensor_engine/depth_law.py` is not on master (cut in 2a00b92); the depth check uses that commit's formula.

## 1. Family export

`solve._cone_family` over every axis of the model, with the engine's own rows, case splits and pins.

| models | exported (floated and held) | None |
|---|---|---|
| zoo, 26 grid graphs (adam) | 26 and 26 | 0 |
| replica goldens, 9 (V4.1: adam, muon, dual, head-wise; K3: adam, muon, dual, hyperp, moonlight) | 9 and 9 | 0 |

The engine's own `_cone_family` calls (coupled components only) also all export: 18 on the replicas, 20 on the zoo.

- A reserved axis no row reads (`@reserved` appended to the axes) goes through `_cone_family` unchanged (zoo 26 of
  26, replicas 8 of 8 tried).
- It is the LP of the last build only. One `derive` makes 18 to 56 lexicographic solves along depth alone (zoo), over
  rebuilt rows, staged solves and case splits; the family holds none of that fixed point.
- Not the full LP on 20 of 26 zoo graphs: every init is pinned to its per-axis product unless a fan crosses (the
  MoE graphs, hourglass, readout stacks; both replicas float every init, 0 pins).
- The case splits matter: the relaxation's optimum misses 2 splits on all four V4.1 goldens floated (6 on
  `deep_normalized_alpha_half`, 2 on `pretrained_deep`), and the depth relaxation is unbounded on
  `deep_normalized_logit`. Those need `_explore_branched_relaxation`, not one `_solve_region`.
- Regions and `verify_atlas` cover the nonnegative orthant. A constant below 1 has a negative log: outside it.

## 2. Chain

No. `rulecheck_fields.Along` takes each Mono's rate on the solve's ray (`value.at(weights)`) in Python, before the
certificate text exists. In Lean a rebuilt row's terms are `Exp`s whose only keys are that ray's key and `$i`
unknowns; `CertData.termRow` rejects any other key and stores `Row.bound : Rat`. `Exp.max` / `Exp.min` are
componentwise, exact on one axis only (`Rules/Exp.lean`), so a multi-axis `Exp` cannot be carried through the replay.

So rows are justified at one ray per certificate. What changes for a path law:
- one certificate chain per cell, at a rational interior ray (log-sizes are irrational, so never at the user's point);
- the cell's guards, and that the point lies in it, are Python today (`parametric_verify`): a new decision procedure
  for the verified core, with a log enclosure;
- that the rows keep one affine form across the cell (the replay's max / min choices) is not checked by any certificate;
- `Pins.justify` wants exactly one earlier single-axis solve per weighted axis: a reserved axis has none.

## 3. Cost

One `_solve_region` (relaxation, every log2-size 4), seconds, with `verify_region` beside it; the replicas ran four
at a time on 4 cores:

| model | variables | rows | free | k as built | k = 10 | k = 20 | verify |
|---|---|---|---|---|---|---|---|
| zoo (26) | 32 to 576 | 62 to 1,372 | 1 to 44 | 0.002 to 0.37 | 0.003 to 0.19 | 0.005 to 0.46 | 0.014 to 0.36 |
| Kimi K3 (5) | 935 to 955 | 2,434 to 2,440 | 60 to 115 | 0.42 to 1.35 | 0.40 to 1.39 | 0.50 to 1.59 | 0.64 to 1.82 |
| V4.1 (4) | 2,003 to 2,029 | 5,850 to 5,940 | 83 to 150 | 1.34 to 3.19 | 1.25 to 3.49 | 1.22 to 4.05 | 1.29 to 3.47 |

- The parameter count costs little (20 parameters: at most 1.6x). The point's digits cost a lot (exact vertex
  reconstruction, `lp.rational_point`): at log-sizes rounded to 1e-6, `attnres` 0.34 -> 15.4 s and
  `deep_modern_tied_pos` 0.027 -> 0.63 s; on K3 one solve at a point of denominator 4096 took 345 s against 0.7 s.
- Cells crossed (no '@' axis exists yet, so these are the homogeneous cones): width 256 -> 2048 and depth 4 -> 32
  each cross 1 cell on every zoo graph and on V4.1 adam (floated and held), except `moe_fixed_top` floated (2 on
  width). K3 adam: floated 2 on width (the base point sits on a wall), 1 on depth; held 1 and 1. V4.1 muon floated
  leaves its base cell on width; the next cell's solve was stopped unfinished after 6 minutes. The other six
  goldens' paths were not walked.
- Crossovers whose located meeting lies on an 8x path from the base build, each a breakpoint a '@' axis would add:
  V4.1 34 of 40 `sign_update_coherence` reads along width (and 8 of 8 routed along experts); K3 37 of 42 (8 of 8).
- Path mix on V4.1 (adam): width 153 rows reached, all 153 mixed (640 reaches, all tied, 108 on a cycle, 52
  crossovers); experts 36 of 36; granularity 28 of 28; depth 0. Zoo: 509 of 515 reached rows mixed.
  The probes that read them took 466 s on width (821 s over the axes), against 595 s for the derivation.

## Gram atom

- Sign step: `finite_width.SignAction` at u = 0 equals G(n, 2 / (pi P_eff)) and its meeting pi P_eff / 2 - 1 to a
  relative 0.0 (5 values of P_eff, 5 fan-ins). P_eff 1024, 256 -> 2048: action ratio 3.961 against 8; meeting 1607.5.
  Per read (`finite_width.report` on the two-read `head` model, P_eff 64 and 1024): steps and lr drifts agree to 1e-16.
  The zoo graphs have no base build, so every read there is undetermined ("fan-in at the base build is unknown").
- Depth, two ends as one right-hand-side family (tau = 0 coherent, 1 independent) on the depth axis's fullest solve:
  the ends list different rows (313 and 309 on `deep`) but the same distinct forms; 2 to 8 forms move with tau,
  affinely. On 8 zoo graphs: one dual piece over [0, 1], the family's optimum equals the engine's own at
  beta = 0, 1/4, 1/2, 3/4, 1, and each dual read at the actual values (log L, log G) equals the cut depth law's
  L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind), 4 -> 32, rho in {0, 0.01, 0.05, 0.25, 1}, to 4e-16.
  Not covered: `deep_normalized_logit` (unbounded relaxation), `deep_alpha_half` and `deep_normalized_alpha_half`
  (no solve along depth alone), `pretrained_ngpt` (the engine refuses an interior beta: no positivity classification).
- The sign step has no such family: with the claim's readings lowered by the whole gap during `derive`
  (`solve._PROBE`), no LP row moved on 3 models. The probe hook sits in `_EvalContext.rule`
  (`_propagate`, the evaluation sweep); `build` does not pass through it. `crossover` and `finite_width` read
  evaluated rows at fixed coefficients, not the LP.

## Verdict: no-go as designed

1. It is not a refactor of `finite_width` / `crossover`. Those report how evaluated rows respond at the derived
   coefficients ("moves no exponent or coefficient"); a dual of the LP gives re-solved coefficients.
   `FIRST_STEP_SIGN_LAW` records a referee's counterexample to reading the lr drift off the meeting, and the owner
   cut the depth law.
2. "The dual is the law" fails where the machinery is used: every reached row on V4.1 is a tie (a path mix, whose law
   is a sum over paths with an underived Gram, not one monomial).
3. One atom does not cover the module: coverage (1 - (1 - q)^P, 8 per replica), floored divisors (4 and 11),
   rank readings (a min), and the claims whose `terms_kind` is `bound` (24), `lower` (3) or `alternatives` (4)
   are not G(N, c).
4. A Gram row's log-value is not affine in t (a log-sum-exp); only its two-monomial envelope is, off by up to 2 in G
   at the meeting.
5. The certificate side is new verified-core work per cell (section 2), and `derive` is a fixed point the family
   does not hold (section 1).

What holds: the export, the cost at small-denominator points, and the atom's algebra.

## Plan B: single-ray LP with right-hand side beta + tau sigma

`gram_atom.tau_family` is the prototype. Per axis, the two ends are ordinary derivations the chain already certifies
(sum exponent 1 and 1/2). Where both certificates carry the same step duals for a coefficient, its exponent is affine
between them (the dual bounds it above, concavity in the right-hand side below), so the factor is
N^e_coh (G(N, c) / N^2)^(e_coh - e_ind) with no cell walk, no '@' axis and no new decision procedure beyond comparing
two certificates' duals. Measured: one piece on 8 of 8 zoo graphs whose family solves at both ends. It applies to
depth (if the depth law returns) and to any claim whose two ends are assumptions; the sign step's own-term end is
not an assumption today. `finite_width.SignAction` already is the atom in closed form: sharing one `gram(N, c)`
between it and a depth factor is the whole dedupe available now.
