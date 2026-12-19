# Blind differential — Llama-style decoder × AdamW

**Bottom line:** No coefficient bug found for the shipped depth-scaled dense decoder with its derived residual factors. After putting the untied head in the same gauge, **60/60** parameter fields match exactly, as do the score and both residual factors. The tied control matches **55/55** plus the four use-site factors. Imposing a different depth law exposes two policy differences and a limitation of a stated decay premise, detailed below.

## Protocol and reproduction

Checkout `/home/user/Tensor-Engine`, revision `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. The [hand sheet](llama_adamw_hand.md) was written before builder/source inspection or derivation, after the project instructions and local paper checks. SHA-256 at that boundary and after the runs: `665dda74e8d0333ff60186f7de7db5778e2d785ba2978accf4664c238b0ea973`. No goldens or test expectations needed. Single-process, one CPU affinity, one thread per numerical library, no training or repository edits. The comparisons use exact symbolic rules, not a fit to numerical runs.

Primary case: `tensor_engine/model_zoo/models.py:77–156`, `deep_transformer(modern=True, qk_norm=False)`. This represents L distinct repeats, fixed vocabulary and sequence scaling, H ∝ n at fixed d, ordinary multi-head attention (no growing K/V reuse), causal softmax, RoPE on Q,K, two pre-RMSNorms, SiLU(gate) × up, final RMSNorm, no biases, untied by default. See also `primitives/norm.py:335,433,651` and `primitives/softmax.py:115` under `tensor_engine/`. This is the scale-aware Llama-style graph, not the separate PyTorch example with fixed K/V head count as query heads grow. The latter is a different limit.

Run from the checkout using `/home/user/venv/bin/python -B`:

```python
from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer

g = deep_transformer(modern=True, qk_norm=False)  # add tied=True for the control
d = derive_for(g, ADAM)
rules = parameterize(d, ADAM)
print(d.factors, d.issues, d.unsettled, d.unmet())
for name, r in rules.items():
    print(name, r.stock, tuple(map(str, (r.init_std, r.multiplier, r.lr,
                                         r.eps, r.weight_decay))))
    print([s.name for s in r.assumes])
# Full premise texts: s.statement for s in d.stated and in each r.assumes.
```

`ADAM` is the elementwise chain (`calculus.py:3598`); every rule returned `stock='AdamW'`, not a coupled gradient penalty. Decay here means the coefficient λ in θ ← (1−ηλ)θ − η m̂/(√v̂+ε). No SDE schedule, duration scaling, base run, init override or special gauge in the primary call. Main and tied: no issues, unsettled fixed points, unmet desiderata, refused groups or ray limits. Verification levels were **stated**, not unconditional proofs.

## Group comparison: derived depth law

Each code stands for a **signed exponent pair (width, depth)**. In order, the five entries are **(init std or deterministic scale, forward multiplier, LR, Adam ε, AdamW λ)**. Coefficients multiply base constants; a zero base λ stays zero.

| Code | Pair | Factor |
|---|---|---|
| Z | (0,0) | 1 |
| S | (−1/2,0) | n^−1/2 |
| N | (−1,0) | 1/n |
| P | (+1,0) | n |
| B | (−1,−1) | 1/(nL) |
| R | (0,−1) | 1/L |

| Group | Hand | Engine | Verdict | Reasoning |
|---|---|---|---|---|
| embed | Z Z Z N Z | Z Z Z N Z | Match | One-hot lookup, no wide reduction; active row sees the stream adjoint. |
| ln_attn | Z Z Z B Z | Z Z Z B Z | Match | Per-channel gain inside the branch, gradient pays one residual factor. |
| W_q | S Z N B P | S Z N B P | Match | Model-width fan-in; fixed-d score derivative, orthogonal rotation. |
| W_k | S Z N B P | S Z N B P | Match | Same; no growing sum of shared query copies. |
| W_v | S Z N B P | S Z N B P | Match | Attention mixes finitely many positions in this limit. |
| W_o | S Z N B P | S Z N B P | Match | Merged heads give fan-in Hd ∝ n; R is on the add. |
| ln_mlp | Z Z Z B Z | Z Z Z B Z | Match | Two incoming adjoint paths of the same order, not a growing sum. |
| W_gate | S Z N B P | S Z N B P | Match | SiLU derivative times up is order one. |
| W_up | S Z N B P | S Z N B P | Match | Gate activation contributes no width/depth power. |
| W_down | S Z N B P | S Z N B P | Match | FFN fan-in ∝ n; second residual, not an extra R in its own weight. |
| ln_f | Z Z Z N Z | Z Z Z N Z | Match | Once-only gain **before** the head; sees its 1/n adjoint even in the multiplier-free gauge. |
| unembed | Z N Z N Z → N Z N Z P | N Z N Z P | Gauge only | Same effective readout, update, relative ε and retention. |
| scores factor | Z | Z | Match | Head dimension held fixed; a base temperature is not measured by an exponent. |
| res_attn factor | R | R | Match | Coherent order-one learned branch changes, L writes. |
| res_mlp factor | R | R | Match | Same budget for the other branch. |

For a norm, `init_std=1` denotes transfer of the constant start at one, **not** a random std of one. A matrix's local update acts as nη whereas its decay acts as ηλ on a unit feature. Thus at α=1 the hand's local balance and the engine's constant ηλ criterion both give λ ∝ n for the seven hidden matrices. Gains have no such fan-in. The two add factors are in `d.factors`, not in `Rule.multiplier`.

**Untied head.** The hand's main column used TP V Table 8; the engine's default is `MultiplierFree` (Table 3, `parameterization.py:57–64,472`). Starting with logits Uh/n, store U′=U/n. Then g′=ng and √v̂′=n√v̂; ε′=nε preserves the Adam direction, η′=η/n gives the required raw displacement, λ′=nλ preserves retention. This explains all five cells and is the conversion predicted on the hand sheet. Comparing only the LRs or forgetting to change ε and λ would give a false discrepancy.

**Tied control.** With `tied=True`, no independent `unembed` rule exists. Hand and engine both give `embed = Z Z Z N Z`, plus `d.factors["unembed"] = N` on the second use. All ten remaining groups and the other factors are unchanged. The engine states **own-row readout** and **use-sum noncancellation**: the hidden state can contain a copy of the input row, so its score need not be a CLT-sized random logit. One cannot gauge-transform just the head of a shared raw tensor.

## What the agreement assumes

I checked `d.assumptions`, `d.stated`, `Rule.assumes`, `Rule.step_share` and the diagnostic fields, not just the printed exponents. Relevant premise names and how they enter:

* **All data steps:** sign structure, elementwise transform, training gradient scale, aligned activation and depth changes, fixed effective position count. **Conditionally Gaussian update coherence**, **tested-use noncancellation**, **attained step magnitude**, and **dense gradient support** provide the response needed for the n rather than √n argument. The hand posits the actual overlap; covariance alone need not give it. **Fixed id law** applies to the lookup, not to never-visited rows.
* **Backward and branches:** **trained random backward independence**, **backward alignment**, **consumer-sum noncancellation** and **summed backward noncancellation** justify the scale of transposed maps and sums. **Depth coherence policy** assumes controlled init transport and init orthogonality; **trained depth coherence** is a lower bound on the Gram overlap of horizon-built writes, not just parallelism on one step. **Grown-map near identity** requires a common O(1/L) operator budget; the tested feature change alone does not prove it. These are stronger premises than a single-step argument.
* **Attention:** **head-averaged scores**, **spread attention**, **contraction forward moments** and **at least two visible keys** for rows that actually read logits. This is not a uniform-in-head bound. A causal singleton row gives no Q/K signal; the count is for active, nontrivial contexts. **Nondegenerate read at scores** is stated in the primary solve.
* **MLP and gains:** **symmetric activation input**, **activation gradient independence** at init, **product change moments**, **change terms not anticorrelated**, **bounded radial share** and the RMS divisor's above-floor conditions. In particular `ln_f` is not a gain on vocabulary logits. The direct gradient count, not the broad “output” category in `docs/papers/complete_d_p.md` §4.1, determines its ε.
* **Decay:** **decay step stationarity** and **decay equilibrium** are assumptions about step RMS and time correlations, not proofs of optimal regularization. **Inits held on joint rays** limits the claim of maximality when n and L grow together; neither the hand count nor this test establishes a new joint-limit theorem.

## Stress test: impose α = 1/2 instead of deriving it

This is **not the default result**. It tests the hand sheet's general-α extension. Run the same code with `branch_scale=Mono.of(depth="-1/2")` on the graph. That factor is then fixed on both residual ops, so only `scores: 1` appears in the free factors. All width powers match the primary comparison. Below are **depth powers only**, same five-field order.

| Group | Hand | Engine (imposed R, otherwise defaults) | Verdict | Reasoning |
|---|---|---|---|---|
| embed, ln_f, unembed | 0 0 0 0 0 | 0 0 0 0 0 | Match | Outside branches; head gauge as above. |
| ln_attn, ln_mlp | 0 0 −½ −½ 0 | 0 0 −½ −½ +½ | Different decay objective | Same unit gains and L^−½ local data step. |
| W_q, W_k | 0 0 −½ −½ 0 | −¼ 0 −¼ −¾ +¼ | Different score and update priorities | Engine lets scores vanish; changed ε follows the opposite operand. Decay follows the altered LR. |
| W_v, W_o | 0 0 −½ −½ 0 | 0 0 −½ −½ +½ | Different decay objective | Unit feature; engine holds ηλ, not local parity. |
| W_gate, W_up, W_down | 0 0 −½ −½ 0 | 0 0 −½ −½ +½ | Different decay objective | Same as V/O; no extra SiLU power. |
| scores; both residual factors | 0; −½, −½ | 0; −½, −½ | Match | The score **multiplier** stays fixed even though the score **tensor** shrinks. |

**Q/K adjudication.** The hand fixes hidden init at unit activation scale and accepts a smaller own change D=L^−½. The engine tries non-laziness and nondegeneracy together. Its `d.unmet()` reports a conflict on depth: for example a unit own change of the pre-attention gain can reach the imposed unit-scale branch through V/O, and L coherent writes of size L^−½ are too large. Per `assumptions.py:2737–2746`, a conflict retains upstream-first maximization, not a re-solve prioritizing the still-feasible nondegenerate reads. The engine **does** flag the vanishing softmax input in `d.issues`.

For fixed d, write q,k for coordinate scales and u,v for their own update sizes. The score change contains uk, qv and uv, each budgeted at most D. The hand takes q=k=1 and u=v=D. Giving one side both unit init and unit update first instead forces the other side's init and update down to D. Swapping the order exchanges Q and K; the recorded two-order `d.exchanges` midpoint makes q=k=u=v=√D. This follows `solve.py:_objective_segments, _order_choices`. Reciprocal rescaling of Q and K is a gauge; **changing their product is not**. The resulting scores and their changes are L^−½, while softmax probabilities themselves remain order one over fixed contexts. The score adjoint is still R/n; multiplication by the other operand gives R√D/n = L^−¾/n, hence the observed ε. Update size √D requires η=√D/n. At this shrunken scale decay comparable to the local movement also gives ηλ ∼ 1. This is a different limit, not a Q/K differentiation error.

**Controls run.** With the same imposed graph, either `init_independent_of=("depth",)` in `derive_for` or `assumptions=Assumptions(desiderata=("nondegenerate",))` restores the hand Q/K init, LR and ε. The former still reports the non-lazy conflict; the latter has `d.issues == []` and `d.unmet() == {}` because non-laziness is not requested. Exactly nine λ fields then differ.

**Decay adjudication.** The hand requires ηλ ∼ D for unit-scale branch features. In the engine, `decay horizon` and `decay box` explicitly select ηλ ∼ 1 without a declared run when `step_share < 1` (`calculus.py:308–330`, `decay_reading.py:25–40,152–194`). That preserves the retention curve, not the size of the local decay relative to a data step. Thus the engine is correct for that horizon objective; the hand is correct for local parity. As a sensitivity check only, I rendered the nondegenerate-only solve with:

```python
from tensor_engine.decay_reading import DecayRun
r = parameterize(d, ADAM, run=DecayRun(lr=0.01, weight_decay=0.1,
                                      steps=1000, coherent=True))
```

This hypothetical base declaration selects `fixed_point` for exactly the nine branch groups. All 60 fields then match the hand. It asserts a coherent mean-dominated learned part in the relevant range; no training was done and no claim is made that this declaration describes a real run or holds at all depths.

### Applicability gap: a decay premise can fail even with empty diagnostics

The horizon choice is **not** a proof of the separate **grown update operator: decay** premise (`assumptions.py:1247–1251`, attached in `solve.py:_descriptor_operators`). That statement itself warns of the √L excess. For nonzero constant base ηλ, a unit-scale initial V/O or FFN matrix has decay operator Θ(1), while its tested *learning displacement* is Θ(L^−½). Even at step one, the former cannot be bounded by a depth-independent constant times the latter. The same issue applies to Q/K when their init is held fixed. This is a real limitation of using the half-depth horizon rules to justify an **executed-step** bound, not a contradiction in the retention formula. It does not arise at the default α=1. It also does not by itself prove a divergent network: decay of a centered init need not accumulate as a coherent learned write.

Smallest reproduction I ran, with one parameter and depth only (fixed model dimension ≥2):

```python
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.graph import DENSE
from tensor_engine.objectives import CROSS_ENTROPY

g = Graph()
n = g.dim("model")
h = g.stream(g.input("x", n, encoding=DENSE), "stream", depth=Mono.of(depth=1))
y = g.residual(h, g.linear(h, n, "W"), "sum", scale=Mono.of(depth="-1/2"))
g.loss(y, CROSS_ENTROPY)
d = derive_for(g, ADAM)
r = parameterize(d, ADAM)["W"]
print(d.issues, d.unmet(), d.unsettled)  # [] {} ()
print(r.init_std, r.lr, r.weight_decay, r.step_share)  # 1 L^(-1/2) L^(1/2) L^(-1/2)
print([s.name for s in r.assumes if "decay" in s.name])
```

Here, for any fixed nonzero base decay and LR with 0 < η₀λ₀ < 1, the ratio of decay to the tested data step grows as √L. A user reading only the issue list could miss this; the explicit assumption is essential. I classify it as a **conditional-coverage/diagnostic gap**, not a wrong derived default Llama exponent. No mismatch remains for the requested case under like assumptions.
