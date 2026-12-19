# Blind differential — pre-norm residual MLP, plain SGD

**Bottom line:** No coefficient bug found for the requested free-depth model. The engine chose a residual multiplier of **1/L**; all six parameter groups match the frozen hand derivation on both axes. With **1/√L imposed**, only the depth exponent of branch weight decay differs: **0 rather than −½**. That is a different objective (fixed decay horizon versus matching local action), not an SGD scaling error. There is a concrete limit to the default horizon rule: with nonzero branch decay at 1/√L it fails a separate, explicitly stated operator-size premise.

## What was compared

- Checkout `/home/user/Tensor-Engine`, HEAD `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. Frozen [hand prediction](mlp_sgd_depth_hand.md) SHA-256 `82015cf283e5930d1e40d000d43a651a03e3e3e8fa8b7a2e383dbc33658552c3`, written before inspecting builders. No goldens or test expectations used.
- Shipped `tensor_engine/model_zoo/models.py:382–407`, `prenorm_mlp_stack`, with `gain=True, final_gain=True`: dense fixed-size input → W_e → symbolic stack of L untied pre-RMSNorm → W_a → ReLU → W_b residual blocks → final RMSNorm → W_out → fixed-class cross-entropy. Both channel dimensions grow like n. No biases. The two norms have a gain, not a shift; the default norm is RMS with fixed numerical ε (`primitives/norm.py:433–435`). Also ran the builder defaults without gains.
- `derive_for(g, SGD)` and `parameterize(d, SGD)`, default `MultiplierFree` gauge, no training schedule or run declaration. `SGD` is the linear identity transform on matrices **and** vectors (`calculus.py:1124–1165,3597`); plain execution corresponds to zero momentum. No optimizer ε. The derivation is symbolic; no training was run.
- Free factor, imposed 1/L and imposed 1/√L with gains; free and imposed 1/√L without gains; also imposed 1/√L with gains and `init_independent_of=("depth",)`. All six returned `issues=[]`, `unsettled=()`, stepped rules with no refusals. Fixed branch factors are in the graph, not in the dictionary of solved free factors. A clean issues list is **not** evidence that every assumption or desideratum holds.

## Group comparison

The entries are powers written as monomials: n^p L^d means exponent pair (p,d), 1 means (0,0). Tuple order is **(stored init std, parameter forward multiplier, SGD LR, optimizer ε, weight decay λ)**. “–” means absent. Gain init is its nominal scale. λ is multiplied by the LR. The residual factor is separate.

### Free residual factor (also confirmed with 1/L imposed)

| Group | Hand | Engine | Verdict | Reasoning |
|---|---|---|---|---|
| W_e | (1, 1, n, –, n⁻¹) | (1, 1, n, –, n⁻¹) | Match | Fixed fan-in; 1/n gradient needs LR n for unit change. |
| ln, pre-norm gain | (1, 1, nL, –, n⁻¹L⁻¹) | (1, 1, nL, –, n⁻¹L⁻¹) | Match | Gradient 1/(nL), no fan-in sum. Unit gain step before residual scaling. |
| W_a | (n⁻¹ᐟ², 1, L, –, L⁻¹) | (n⁻¹ᐟ², 1, L, –, L⁻¹) | Match | Init uses √n summation; SGD uses n. Gradient 1/(nL) → step 1/n. |
| W_b | (n⁻¹ᐟ², 1, L, –, L⁻¹) | (n⁻¹ᐟ², 1, L, –, L⁻¹) | Match | Same contraction on the ReLU features. The branch multiplier is already in its gradient. |
| ln_f, final gain | (1, 1, n, –, n⁻¹) | (1, 1, n, –, n⁻¹) | Match | Outside the stack; per-channel 1/n gradient, no residual factor. |
| W_out | (n⁻¹, 1, n⁻¹, –, n) | (n⁻¹, 1, n⁻¹, –, n) | Match | Order-one entry gradient; the update sums coherently over n. Random initial logits scale as n⁻¹ᐟ². |
| res, not trainable | multiplier L⁻¹ | multiplier L⁻¹ | Match | Unit internal learning with coherent L-block accumulation gives L⁻¹ per write. |

The default gain-free graph gives the same four matrix rows. In this regime ηλ is order one for every row under **both** decay objectives; agreement does not by itself distinguish them.

### Imposed residual factor 1/√L

| Group | Hand | Engine | Verdict | Reasoning |
|---|---|---|---|---|
| W_e | (1, 1, n, –, n⁻¹) | (1, 1, n, –, n⁻¹) | Match | Stream adjoint still 1/n. |
| ln | (1, 1, n, –, n⁻¹L⁻¹ᐟ²) | (1, 1, n, –, n⁻¹) | WD objective only | SGD gain motion L⁻¹ᐟ²; horizon decay moves an order-one gain by order one. |
| W_a | (n⁻¹ᐟ², 1, 1, –, L⁻¹ᐟ²) | (n⁻¹ᐟ², 1, 1, –, 1) | WD objective only | Step on normalized inputs is L⁻¹ᐟ²; horizon shrink is constant. |
| W_b | (n⁻¹ᐟ², 1, 1, –, L⁻¹ᐟ²) | (n⁻¹ᐟ², 1, 1, –, 1) | WD objective only | Step on ReLU features is L⁻¹ᐟ²; see direct countercheck below. |
| ln_f | (1, 1, n, –, n⁻¹) | (1, 1, n, –, n⁻¹) | Match | Outside the stack. |
| W_out | (n⁻¹, 1, n⁻¹, –, n) | (n⁻¹, 1, n⁻¹, –, n) | Match | Outside the stack. |
| res | multiplier L⁻¹ᐟ² | multiplier L⁻¹ᐟ² | Imposed | Not independently chosen here. |

Removing gains leaves just the two matrix WD differences. Locking init against depth makes no difference. There is no width discrepancy or gauge conversion in either table.

## Assumptions checked and adjudication

I inspected `d.stated`, `d.decided`, `d.lazy()`, `d.params`, and the individual `Rule.assumes` and `step_share` fields, not just the printed coefficients.

- **Depth.** “depth coherence policy” assumes bounded prefix transport and orthogonality at initialization. “trained depth coherence” assumes the learned writes' normalized cross-block Gram ratio stays positively bounded below **at the tuning horizon**, not merely same-sign first-step loss responses. “grown-map near identity” and “grown-map attainment” assume controlled transport and no cancellation. These are stronger than my heuristic and not established here for SGD. With r=L^−α, local step q=1/(Lr), requiring nonvanishing own changes selects α=1; stability alone does not. The default desiderata include non-laziness and nondegeneracy (`solve.py:1–24`). The free solve had `lazy() == {}`; the imposed half-power solve explicitly marked ln, W_a, act and W_b lazy at L⁻¹ᐟ². That is the expected local linearization, not a different SGD LR rule.
- **Width and gradients.** “update-input alignment”, “backward alignment”, random/trained backward independence and noncancellation support the aligned-update versus random-init distinction. The norm rows rely on the above-ε regime and bounded radial share; the ReLU path needs unmasked change and activation-gradient assumptions. W_out relies on “readout coherence, generic constants” (no sign proof through these norms/residuals). “inits held on joint rays” means joint maximality of init is not checked. See `assumptions.py:647,809–826,927,1140–1207,1638,2280,2380–2435`. These conditions are compatible with the hand scale model, not claims about arbitrary datasets.
- **SGD peak.** The rules state “sgd sized by its largest gradient” (`assumptions.py:984`). In both gain-enabled endpoint solves, every `grad_peak` equaled `grad`: 1/n for W_e and ln_f, 1 for W_out, r/n for ln, W_a and W_b. The latter three `mu` entry changes were q, q/n and q/n respectively. Thus the raw-gradient LR is n/(Lr²) for ln and 1/(Lr²) for either matrix. No peak correction or Adam-style normalization explains the WD difference.
- **Decay.** All groups state “decay step stationarity” and “decay equilibrium” for the default reading; these are extra long-run assumptions, not consequences of a finite-step calculation. Only ln, W_a and W_b at α=½ additionally state **“decay box” and “decay horizon”**. Their `step_share` is q=L⁻¹ᐟ² (local action, not entry size divided by entry std); every other share is 1. Without a `DecayRun`, the policy keeps ηλ constant, hence retention (1−ηλ)^T fixed at a fixed T. It does **not** claim to hold the init radius for those groups. See `calculus.py:308–327`, `parameterization.py:493–498,599–610,635–655`, `decay_reading.py:25–30`, `assumptions.py:3139–3164`.

**Who is right?** For constant retention the engine is right: λ=1/η up to constants. For matching the decay action to the SGD feature step the hand rule is right: λ=q/η. Their ratio is √L at α=½, exactly the observed difference. Neither stability alone nor an AdamW table identifies an optimal SGD decay. As a control, re-rendering the half-power derivation with `run=DecayRun(lr=.1, weight_decay=.1, steps=100, coherent=True)` from `tensor_engine.decay_reading` selected `fixed_point` for exactly the three differing rows and reproduced all hand powers. This is a conditional, range-limited reading with an extra mean-dominance assertion, not a proof of that assertion or a recommendation for constants. The separate `decay_radius="init"` option instead gave λ=1/(nL) for all three; it is not the local-action rule.

**Important boundary of that verdict.** W_a and W_b explicitly carry “grown update operator: decay” (`assumptions.py:1247–1251`, attached by `solve.py:4633–4669`). It assumes ηλ‖W‖ in RMS operator norm is at most the transform's tested step gain. For a fixed aspect ratio, an iid fan-in-initialized matrix has order-one norm, whereas that gain is q. At α=½, nonzero fixed-horizon decay violates this premise already on step one. For example, freeze the input v to W_b: the decay-only change of the write is −rηλ W_b v, RMS Θ(L⁻¹ᐟ²), versus Θ(L⁻¹) for the data step. The same size issue arises locally for ln if decayed, although the operator warning is attached to the matrices. Random shrinkage of independent initial writes need not add coherently, so this is not a proof that the stack diverges. It means **do not infer the full-step 1/L budget from that conditional table**. The transform-only operator decision excludes decay; the separate warning even names the √L excess. This is a disclosed applicability limit, not a silent wrong exponent. It does not arise at α=1 or for zero base decay.

## Minimal reproduction

From the checkout, use `/home/user/venv/bin/python -B` with BLAS and OMP threads set to 1. No test suite, fitting or graph edits needed.

```python
from tensor_engine import Mono, SGD, derive_for, parameterize, format_table
from tensor_engine.model_zoo.models import prenorm_mlp_stack

for scale in (None, Mono.of(depth="-1/2")):
    g = prenorm_mlp_stack(branch_scale=scale)  # smallest shipped variant, no gains
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    print(scale, d.factors, d.issues, d.unsettled, d.lazy())
    print(format_table(rules))
    b = rules["W_b"]
    print(b.step_share, [s.name for s in b.assumes if "decay" in s.name])
```

Add `gain=True, final_gain=True` to reproduce the six rows. W_b goes from (LR L, WD 1/L, share 1) to (LR 1, WD 1, share 1/√L). The second case reproduces the assumption difference, not a defect in the free-depth result.

**Bottom line:** All free-depth powers agree. No engine coefficient bug found. Only imposed 1/√L exposes the fixed-horizon versus local-action WD choice and its stated operator-bound limitation.
