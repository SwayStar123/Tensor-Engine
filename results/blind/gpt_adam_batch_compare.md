# GPT + Adam — blind differential

**Primary result:** 12/12 parameter rows agree at α=1, including both clocks, after converting the LM head to the same gauge. The matched duration exponent is **asserted**, not inferred from the GPT. No missing √T in ε under gradient-relative damping.

## Reproduction

Checkout c75872cfbf3b8e52011a9d0abf264aab9b899aae, /home/user/venv, serial CPU. Hand file SHA-256 before engine inspection: 9f17da7ab9eba01705608462869c015d9cf5fc3423484f1a47773775d083c56d. See its source/blinding caveat. No golden or test file needed.

```python
from fractions import Fraction as F
from tensor_engine import (ADAM, Mono, TrainingScale, derive_for, parameterize,
                           format_table, format_stated)
from tensor_engine.model_zoo.models import deep_transformer

g = deep_transformer(branch_scale=Mono.of(depth=-1), qk_norm=False,
                     scale_heads=True, pos_embed=True)
d = derive_for(g, ADAM)
print(d.issues, d.unsettled, d.factors)
s = TrainingScale.noise_dominated(duration_exponent=F(-1, 2))
rules = parameterize(d, ADAM, training=s)
print(format_table(rules))
print(format_stated(d.stated))
print(format_stated(rules["W_q"].assumes))
```

This shipped graph (tensor_engine/model_zoo/models.py:77–156) uses a representative untied repeated block, token and absolute position lookups, pre-norm gains, full MHA, GELU MLP, two residual adds, final gain, independent linear head and cross entropy. No biases, QK norm, grouped keys, gates or tied weights. Width grows the number of heads and FF width, not head size. Fixed context; count B in tokens or fixed-length examples consistently (same ratios). No growing positions axis. The exponent test concerns aggregate attention over nontrivial rows, not a claim that the first causal query sees two keys. In particular a one-visible-key row alone cannot meet the attention nondegeneracy premise.

I compared the unscheduled call (omit training) to the scheduled call, inspected d.stated and the individual Rule.assumes and fields. Primary result: issues=[], unsettled=(), no refused fields, all STEPPED, unit exposure, score multiplier 1. Both residual multipliers L⁻¹ are **inputs** in this run, not part of a projection's multiplier.

## Comparison

Monomials encode the exponents directly. Tuple order **(init std, forward multiplier, LR, Adam ε, WD)**. First strip the common B,T factors in the next table. Init 1 for a gain denotes its scale, not a noisy draw. WD is λ in 1−ηλ, if enabled. Engine D = T.

| group | hand | engine | verdict | reasoning |
|---|---|---|---|---|
| embed | (1,1,1,1/n,1) | (1,1,1,1/n,1) | match | active lookup, unscaled skip derivative |
| pos_embed | (1,1,1,1/n,1) | (1,1,1,1/n,1) | match | fixed positions, no growing fan-in |
| ln_attn | (1,1,1,1/(nL),1) | (1,1,1,1/(nL),1) | match | per-channel, inside residual |
| W_q, W_k | (n⁻¹ᐟ²,1,1/n,1/(nL),n) | (n⁻¹ᐟ²,1,1/n,1/(nL),n) | match | fixed head dimension, no further score power |
| W_v, W_o | (n⁻¹ᐟ²,1,1/n,1/(nL),n) | (n⁻¹ᐟ²,1,1/n,1/(nL),n) | match | each projected fan-in ∝ n, aligned action |
| ln_mlp | (1,1,1,1/(nL),1) | (1,1,1,1/(nL),1) | match | branch gain, one residual factor in VJP |
| W_up, W_down | (n⁻¹ᐟ²,1,1/n,1/(nL),n) | (n⁻¹ᐟ²,1,1/n,1/(nL),n) | match | fixed expansion, regular GELU derivative |
| ln_f | (1,1,1,1/n,1) | (1,1,1,1/n,1) | match | final gain sees head transpose, not a logit gradient directly |
| unembed | (1,1/n,1,1/n,1) | (1/n,1,1/n,1,n) | gauge only | identical effective weight, update, relative damping and shrink |

The default parameterize gauge is MultiplierFree. If θ′=θ/n then the head is θ′x, ∇θ′=n∇θ, and Adam's normalized direction is unchanged for ε′=nε. η′=η/n gives the same function step; λ′=nλ preserves ηλ. The pre-run hand file gives this second tuple explicitly. No change to either clock.

| group / quantity | hand (B,T) | engine (B,T) | verdict | reasoning |
|---|---|---|---|---|
| all 12: init, forward, branch/score factors | (0,0) | (0,0) | match | no time factor on forward graph |
| all 12: η | (½,−½) | (½,−½) | conditional match | K=T/B, K u² constant; asserted γ=−½ |
| all 12: ε | (−½,0) | (−½,0) | match | noisy batch-mean RMS, not inverse LR |
| all 12: λ | (½,−½) | (½,−½) | match | Kηλ unchanged |
| all 12: 1−β1 | (1,−1) | (1,−1) | match | slow first moment |
| all 12: 1−β2 | (1,−1) | (1,−1) | match | slow second moment |
| steps | (−1,1) | (−1,1) | match | token accounting; at least one full step |

For example W_q has η ∝ √(B/T)/n, ε ∝ 1/(nL√B), λ ∝ n√(B/T). At B=T=4 in ratio units only ε among the optimizer settings changes (×½). At fixed B and T×4, η and λ halve, gaps quarter and ε is unchanged. At B×4 alone the formal factors are 2, 2, 4 and ½ respectively, **only** if still noise dominated and betas valid.

## What is and is not inferred

- **Shape assumptions.** The derivation states Gaussian init draws, trained random backward independence, backward alignment, tested-use noncancellation, fixed effective positions (declared P_eff=1 for shape counting), head-averaged scores, spread attention and noncancelling softmax derivatives, bounded radial share and active norm denominators. Untied init maps use depth-prefix stability and orthogonal branch writes at init; trained depth coherence concerns the accumulated learned writes at the tuning horizon, not a theorem about alignment at each step. My coherent per-step picture is stronger in that respect. The returned rules rely on attainment and non-laziness premises; STEPPED is not a claim that the data satisfy them. Joint-axis init maximality is not certified.
- **Exposure and noise.** The scheduled rules assume independent per-sample mean-gradient noise, dense support on used coordinates, noise dominance on both ends and a fixed noise scale along duration. For embed, also fixed id law and row memory: many hits per β2 memory and over the run (in token units Bp/(1−β2) ≫ 1 and Tp ≫ 1 for the least frequent used row). Positions are read every example. No expert-like exposure divisor. These assumptions can fail for rare tokens or correlated packing. The helper checks a point at the base, not an arbitrary transfer range; see tensor_engine/sde.py:448–455,498–545. Its base A/σ=½ is on the noise side, not a quantitative guarantee that the mean is negligible.
- **Duration.** The helper assumes mean force A ∝ T⁻¹ᐟ² with single-use noise σ ∝ 1 and displacement ∝ 1. Thus the hand's integrated signal ∝ √T μ is also constant *if* μ follows that family. At constant μ my calculation matches noise only, not drift. The engine states iso-horizon training dynamics, frozen-parameter iid Gaussian response, slow-memory joint limit, moving-beta step bound and additional terminal-risk assumptions, not an unconditional optimum. It explicitly labels the tuned duration power as asserted. Varying that assertion on the same d gave:

| scheduled call, all 12 | extra LR | extra WD | extra ε | each slow gap |
|---|---|---|---|---|
| no training argument | 1 | 1 | 1 | 1 |
| noise_dominated(duration_exponent=None) | Undetermined | Undetermined | B⁻¹ᐟ² | B/T |
| γ = −½ | B¹ᐟ² T⁻¹ᐟ² | B¹ᐟ² T⁻¹ᐟ² | B⁻¹ᐟ² | B/T |
| γ = −⅓ | B¹ᐟ² T⁻¹ᐟ³ | B¹ᐟ² T⁻²ᐟ³ | B⁻¹ᐟ² | B/T |

The general horizon relation is λ factor = (B/T)/u for u=B¹ᐟ² T^γ. Changing γ away from −½ does not also preserve K u². With γ unspecified, the LR diagnostic still names the batch power and matched γ, but the **whole fields** LR and WD are undetermined. This is a distinction from treating the hand convention as mandatory, not a solver error.

- **ε disagreement with Complete(d)P.** Rule.assumes says “co-scaled eps”: in this regime the filter average of gradient squares has order σ²/B throughout the run. Its square root has no independent T power. Complete(d)P's table (docs/papers/complete_d_p.md §4.1 [tab:46–50]) instead gives √(T/B). This preserves ηε at γ=−½, but at fixed B, ε/√v grows as √T. It can change the relative strength of damping even on the first batch. The engine is right for the declared invariant; the other extension is not implied by the batch-only theorem (docs/papers/adaptive_sde.md §4). If noise falls with the loss or the mean dominates, this argument no longer decides the damping law.
- **Clocks.** ADAM = Chain(Elementwise(), "adam"), slow by default. I also ran the same primary graph with Chain(Elementwise(memory_class=m), "adam") in both derive_for and parameterize for the other two m. For every row, all non-clock factors at γ=−½ were identical. Premises name the declared memory class and gap orders, with separate response assumptions; in particular a fixed-memory stationary response is not enough by itself to prove a moving-parameter limit.

| class | hand gap factors (1,2) | engine | verdict | reasoning |
|---|---|---|---|---|
| slow | B/T, B/T | B/T, B/T | match | both memories track run fraction |
| hybrid | 1, B/T | 1, B/T | match | only second moment slow |
| fixed | 1, 1 | 1, 1 | match | both memories in steps |

“beta clock kept” explicitly uses β′=1−r(1−β), not rβ or β^r. This keeps the inverse-gap convention, not exact exponential retention. The rendering code checks [0,1) and transform restrictions (tensor_engine/torch_bridge.py:140–158); a symbolic power is not permission to extrapolate through that boundary.

## Depth and architecture controls

**Free depth.** Replacing branch_scale by None returned scores=1, res_attn=res_mlp=L⁻¹, no issues and identical scheduled rows to the primary run. Thus α=1 is also the engine's choice here.

**Fixed-depth GPT.** I also ran tensor_engine.model_zoo.models.gpt(n_layers=1) with ADAM. No issues, scores0=1. All 20 stepped groups have the same batch/time table. Below, Z means exact zero init (engine init_std=None), not exponent zero; the multiplier is 1 except the hand head. No depth axis.

| group | hand tuple | engine tuple | verdict | reasoning |
|---|---|---|---|---|
| wte, wpe, ln1_0, ln2_0, ln_f | (1,1,1,1/n,1) | (1,1,1,1/n,1) | match | lookup or gain |
| W_q0, W_k0, W_v0, W_o0, W_up0, W_down0 | (1/√n,1,1/n,1/n,n) | (1/√n,1,1/n,1/n,n) | match | width fan-in |
| ln1_b0, ln2_b0, ln_f_b, b_q0, b_v0, b_o0, b_up0, b_down0 | (Z,1,1,1/n,1) | (Z,1,1,1/n,1) | match | zero-init version of ordinary active vector |
| b_k0 | zero; no active gradient | Z, multiplier 1, UNSTEPPED, no optimizer fields | match | q·b_k shifts all visible logits equally, annihilated by softmax; stated loss invariance |
| head | (1,1/n,1,1/n,1) | (1/n,1,1/n,1,n) | gauge | same conversion as unembed |

**Forced α=½ stress test, not the free solution.** Replace branch_scale by Mono.of(depth="-1/2") in the primary snippet. No B,T or width differences after gauge conversion. Below are **L exponents only**, same tuple order.

| group | hand | engine | verdict | reasoning |
|---|---|---|---|---|
| embed, pos_embed, ln_f, unembed | (0,0,0,0,0) | (0,0,0,0,0) | match | outside residual |
| ln_attn, ln_mlp | (0,0,−½,−½,0) | (0,0,−½,−½,+½) | WD objective | constant shrink vs local function decay |
| W_v, W_o, W_up, W_down | (0,0,−½,−½,0) | (0,0,−½,−½,+½) | WD objective | same |
| W_q, W_k | (0,0,−½,−½,0) | (−¼,0,−¼,−¾,+¼) | different init/learning tradeoff; flagged degeneracy | score product shrinks, WD follows LR inversely |

1. **Q/K is not a gauge change.** The hand kept unit q,k and allowed their own score change to shrink as L⁻¹ᐟ². Under coherent learned writes, a direct score change of this order times the branch L⁻¹ᐟ² gives 1/L. The engine instead makes both q,k and their own changes order L⁻¹ᐟ⁴, so q Δk, k Δq, Δq Δk and qk are all L⁻¹ᐟ². This also saturates the branch budget but has order-one *relative* score change. An extra L⁻¹ᐟ⁴ from the opposite operand in the VJP gives L⁻³ᐟ⁴/n for ε. This is a real difference in the attention function: the softmax approaches uniform over visible keys at fixed step count. The engine explicitly reported in d.issues that the trained score read vanishes as L⁻¹ᐟ², despite returning stepped coefficients. I would not use this as a nondegenerate-attention prescription.
2. **Control on the disagreement.** The solver considers internal non-laziness as well as stability and nondegenerate nonlinear reads (tensor_engine/solve.py module header and Derivation.lazy). For a non-lazy *own* score change comparable to a unit score, direct, noncancelling O(1) probability changes through unit V and O would produce coherent √L cumulative movement at half depth. One must relax something. The hand fixed the initial scales and did not impose internal non-laziness. Running derive_for(g, ADAM, init_independent_of=("depth",)) on this half-depth graph reproduced the hand init, multiplier, LR and ε, including Q/K. Its d.unmet() explicitly reported non_lazy for ln_attn, scores, probs, merge and ln_mlp, and a stability/desiderata conflict. This supports a tradeoff, not a proof the unpinned solution is uniquely necessary. A repeat to collect unpinned d.unmet() hit the 50 s cap; the unpinned table and d.issues above are from the completed first run.
3. **WD.** The engine's default update-radius, no-run rule holds ηλ constant in shape (tensor_engine/calculus.py Optimizer.weight_decay; parameterization.py:493–498, decay_reading.py DECAY_HORIZON). It states equilibrium/stationarity premises and, for step share L⁻¹ᐟ², “decay box” and “decay horizon”. The hand instead scales fractional shrink like L⁻¹ᐟ² on a unit branch map. Inverting the actual group LR gives exactly +½ or +¼ in the engine. This is correct for its horizon, not for matching the local learned change on unit random features. The stated “grown update operator: decay” caveat matters: with nonzero fixed ηλ the init component's decay can exceed a shrinking update by √L. A horizon rule alone does not establish that operator bound. At α=1 the two WD objectives give the same powers.

**Bottom line:** No demonstrated engine exponent bug in the requested GPT/Adam transfer. The matched √(B/T) LR requires a duration premise; ε tracks B⁻¹ᐟ², and default Adam moves both gaps by B/T. The smallest observed caveat is the extra forced-half-depth run above: inspect d.issues for vanishing scores, not just format_table. It is a reported tradeoff, not a silent SDE error.
