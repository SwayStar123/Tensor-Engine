# nGPT / Sphere — differential result

**No exponent bug found** for this graph. All 14 groups match on initialization, multiplier, LR and WD. Three vector ε powers differ from my trained-gradient choice; all three match the smaller first-backward alternative written down beforehand. The engine is right for its declared aim of not damping startup relative to later steps by a growing factor.

## Scope and evidence

Checkout c75872cfbf3b8e52011a9d0abf264aab9b899aae, /home/user/venv. Hand file SHA-256 before derivation: `daf756251e9b8c97cee53fbe7b90c268f6ea5c988ed0812a7b7d13e2037de29e`. See that file for sources, assumptions and the caveat that the required paper notes themselves included a historical relative-rate comparison. No test expectations or goldens used.

Shipped deep_transformer, normalized stream, modern=True, logit_scale=True, qk_norm=True, scale_heads=True. Width grows the number of fixed-size heads, not head dim. Two residuals per untied layer; fixed token/vocab/batch/time scales. The variant uses RMS states, separate head-shared Q and K gains, no extra MLP gains. The result is not a full reproduction of the published architecture, its scalar storage conventions or its common LR. Checked these descriptors serially:

* **N** = Sphere(ADAM) (matrix sphere, normalized direction). Sphere(ADAM, per="row") gives an identical table.
* **R** = Sphere(ADAM, per="row", step="raw"). PRESETS["ngpt"].optimizer gives an identical table. This is Adam then retraction, **not** the default Sphere step.
* All four settled (`unsettled=()`); the score factor is 1. No batch/duration adjustment. Full tables: [log](ngpt_sphere.log). Formatted Derivation.stated and per-rule premise names: [N](ngpt_sphere_default.txt), [R](ngpt_sphere_raw.txt), [row N](ngpt_sphere_row.txt), [preset](ngpt_sphere_preset.txt).

## Group comparison

Columns are exponent monomials, in the order **(init std or deterministic level, multiplier, LR N / LR R, Adam ε, WD)**. A single LR means both. 1 = powers (0,0), x = n^(-1/2), y = n^(-1), t = L^(-1); juxtaposition is multiplication. — means no decay, distinct from a transferable constant. Free-vector WD is conditional on enabling decoupled decay; zero base decay stays zero. As predicted, residual and gain initializers use constant_start (primitives/residual.py, norm.py, gain.py), not random draws with that standard deviation.

| Group | Hand | Engine | Verdict and reason |
|---|---|---|---|
| embed | 1, 1, 1, y, — | 1, 1, 1, y, — | Match. One-hot selection; angular motion order one, stream gradient y. |
| W_q | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Aligned input sum; fixed-d Q norm preserves tangent order. |
| W_k | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Same contraction, fixed number of query positions. |
| W_v | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Fixed-size attention mixture; one branch factor t. |
| q_norm | 1, 1, 1, t, 1 | 1, 1, 1, xt, 1 | ε target differs. Shared over heads: CLT at onset vs coherent trained bound. |
| k_norm | 1, 1, 1, t, 1 | 1, 1, 1, xt, 1 | Same ε distinction; a separate gain, not tied to Q. |
| W_o | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Merged fan-in grows as n; branch adjoint yt. |
| step_attn | t, 1, t, y, L | t, 1, t, y, L | Match. Step itself carries t; its derivative does not. LR × WD constant. |
| W_gate | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Order-one SiLU slope and up factor. |
| W_up | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Order-one multiplicative gate. |
| W_down | x, 1, x / y, yt, — | x, 1, x / y, yt, — | Match. Growing FFN fan-in; same normalized branch budget. |
| step_mlp | t, 1, t, y, L | t, 1, t, y, L | Match. Same direct interpolation derivative as step_attn. |
| unembed | y, 1, 1 / y, 1, — | y, 1, 1 / y, 1, — | Match. Coherent readout; unit relative LR means y entry step, not 1. |
| logit_scale | 1, 1, 1, 1, 1 | 1, 1, 1, x, 1 | ε target differs. Initial logit x vs trained logit 1. |

## Adjudication

**ε.** The relevant code is tensor_engine/solve.py, ParamResult.eps_gradient, labelled_eps_readings, eps_readings and size_eps (around lines 309, 4086–4225). It sizes ε on the *smallest* gradient order over the readings of the run, including onset, not just the trained scale. All three groups state **eps below the trained gradient**. In the first Adam step the ratio is g/(|g|+ε). With my trained ε and an initial gradient smaller by x, this tends to zero like x at fixed positive base ε; with the engine's ε it stays order one under the onset assumptions. Conversely the engine's ε/|g_trained| falls like x when the larger trained scale is attained. No one power preserves both ratios. This is a choice of objective, not an algebra mistake.

* **q_norm and k_norm** each accumulate Θ(n) head contributions of size yt. The engine's **uncorrelated copy gradients** premise permits the CLT order √n yt = xt at initialization (including its stated restriction on readout dependence). The **broadcast gradient mean at q_norm/k_norm** premises take the largest training mean order as an upper bound; coherent addition gives n yt = t, as in my hand calculation. The engine is not asserting cancellation throughout training. **One-sided gradient coefficients** and **eps-damped onset** qualify these gains and the seven internal matrices: the backward bounds need not be attained, so ε can still over-damp if the gradient is smaller. **Attainment step undetermined** cautions that trained alignment need not arise by step two. No contradiction with the larger conditional trained prediction.
* **logit_scale** multiplies an unscaled cosine-like logit, a sum of n independent centered terms of RMS y at initialization. Its gradient multiplies that x-sized result by an order-one loss derivative. After alignment the sum can be n y = 1. The engine states **attained change not cancelled** here and **readout coherence, generic constants** at unembed. No growing head sum is needed for this discrepancy.

**Geometry and scope of agreement.** A non-cancelling aligned dense update needs an entry displacement y. In N the direction already has entry scale equal to stored σ, so η = y/σ; in R it has unit entry scale, so η = y. Retraction restores the initial radius, not a universal numeric radius. The engine states **tested-use noncancellation**, **attained step magnitude**, **dense gradient support** and, for hidden matrices, **grown update operator: retraction**. Radial collapse or a zero vector would invalidate the generic step argument. The embedding uses fixed id law and the lookup's reached columns. Free step vectors have η=t and θ~t, so λ~L is the correct coefficient for ηλθ~t, not a recommendation to turn decay on.

**Depth.** The **trained depth coherence** and **grown-map attainment** premises support the 1/L budget. **Init stream/branch orthogonality**, **normalised-stream writes uncorrelated**, **bounded radial share** and **normalised-stream transport** qualify the RMS projection argument. Transport requires bounded tangent Jacobian products and local branch controls; it is not guaranteed by normalization alone. The engine itself flags a counterexample for a special activation, not evidence that this particular SiLU graph violates the assumption. **Inits held on joint rays** means simultaneous maximality of all initialization powers is not certified. These are conditional scaling results, not a proof of transfer for all data, mask patterns or joint limits.

## Reproduction

No failing coefficient to minimize. The shortest way to see both the ε distinction and the LR units is:

```python
from tensor_engine import ADAM, Sphere, derive_for, parameterize, format_table
from tensor_engine.model_zoo.models import deep_transformer
for opt in (Sphere(ADAM), Sphere(ADAM, per="row", step="raw")):
    g = deep_transformer(stream="normalized", modern=True, logit_scale=True)
    d = derive_for(g, opt)
    print(format_table(parameterize(d, opt)))
```

[Full run](ngpt_sphere_repro.py) and [execution check](ngpt_sphere_step.py), from /home/user/Tensor-Engine with PYTHONPATH=$PWD, PYTHONDONTWRITEBYTECODE=1 and OMP/MKL/OpenBLAS threads each set to 1, run serially with /home/user/venv/bin/python. The second script checks only the runtime formula, using graph-derived update configurations, synthetic dense gradients and base scalars, not training or estimating exponents. EngineOptimizer.step matched direct bias-corrected Adam plus the indicated normalization/retraction for all 14 groups in all four cases (float64, rtol 1e-10, atol 1e-12). For per-row spheres the stream is on the output side for embed, W_o and W_down and the input side for the remaining matrices.
