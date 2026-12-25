# F200-V22: tightness of the Lipschitz certificate (`lipschitz.certify`)

master bbf02df, float64, verified core built (needs `libgmp-dev`). Scripts: `python -m fleet.V22.{acts,norms,attention,e2e}`,
raw results in `*.json` / `e2e.log`. Ratio = attained change / certified change at two chosen points, with the rule
evaluated at the radii both points reach (the harness `tests/lipschitz_harness.OpCheck`); 1 = tight.

**Scope.** The engine certifies first-order constants only. It has no smoothness or curvature certificate:
`step_constants`' `curvature` is a Gauss-Newton estimate at init, not a bound. CE is not certified either (the
certificate stops at the logits). End to end I therefore compare (a) the certified bound on the logits' directional
derivative along the engine's first Adam step, and (b) the Gauss-Newton curvature bound that bound implies,
V/2 (Σ L_W‖ΔW‖)², using λmax(CE Hessian) ≤ 1/2. The residual term ⟨∂L/∂z, z''⟩ has no certified bound.

## Per-primitive tightness (attained / certified)

| primitive | construction | ratio | init point |
|---|---|---|---|
| 17 unfloored activations | every coordinate at argmax‖φ'‖ | 0.9975–1.0000 (softplus 0.9975: grid ends at x=6) | 0.51–1.0 |
| exp (on range ‖x‖≤M) | x = M | 1.0000 | 0.51 |
| exp, composed range M | certified M vs executed max | M_cert 7.19 vs 3.73: e^M is **32× loose** (√n spike needed to attain it) | |
| rms / l2 / clamped-l2 norm, eps 1e-5, 1e-12, 1e-3 | zero input (global 1/√eps or 1/eps) | 1.0000 | 0.46–0.82 |
| same | floor premise, tangent step on the RMS-ρ sphere, ρ=1 / 0.01 | 1.0000 / 0.953–1.0 (0.953 = exact eps correction) | |
| softmax (max → keys_l1, L=1) | two-way exact tie, ±δ | 1.0000; gap 1: 0.79; gap 5: 0.027 | 0.38 |
| attend, probs term | mass moved between two keys with opposite values | 1.0000 | 0.19 |
| attend, values term | common Δv / one-head Δv / head h routed to key h | 1.0000 / 0.577 / **1.0000** (√H factor is attained) | |
| CE | not certified | n/a | |

Every rule is attained. Its looseness comes from the inputs: values at init sit far from the worst point.

## End to end (3 seeds; directional = measured/certified, GN = measured GN / certified GN bound)

| model | premises | directional | GN | measured curvature / GN | per-parameter ratio range |
|---|---|---|---|---|---|
| MLP 3×64 gelu | none | 0.054–0.063 | 2.3–2.9e-4 | 0.3–1.5 | 0.02–1.0 |
| prenorm stack (3 blocks, d=64) | unstated (eps 1e-12) | ~1e-25 | ~1e-51 | | |
| | floors measured | 0.0077–0.011 | 6–9e-6 | 0.78–0.96 | 0.0015–0.80 |
| GPT 2 layers (d=64, H=4) | unstated | ~3e-36 | ~3e-73 | | |
| | floors + spreads measured | 0.6–1.0e-5 | 1–2e-12 | 0.5–0.9 | ~1e-6–0.71 |

Notes: cancellation across parameters costs ≤ 2× (the sum of the per-parameter measured derivatives is within
1.1–1.9× of the joint one). In GPT, W_q / W_k of layer 0 dominate the bound (1.5e5 each): the bilinear score's
max-norm constants composed through softmax and two layers. b_k has no lr group, since its gradient is zero.
