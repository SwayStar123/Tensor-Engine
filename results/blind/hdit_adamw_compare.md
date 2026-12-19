# HDiT grid × AdamW — blind differential

**No engine exponent bug found.** 211/220 parameter coefficient expressions match, as do all six residual factors. The nine differences are all ε. The hand prediction sized ε for trained gradients. The engine protects the first and other early updates, even when that makes ε asymptotically negligible in training. For maximal updates starting at step one, the engine's choice is better under its assumptions.

## Run and coverage

Checkout `c75872cfbf3b8e52011a9d0abf264aab9b899aae`, `tests/derivation_grid.py` entries hdit and adam. The pre-run hand file's SHA-256 was and remains `e2c7d5a809723f41ac1b9afe79e688495efe15cc8a6ceaeace333421e6bcf840`. One derivation, no training or grid sweep, no goldens needed. Reproduce in /home/user/Tensor-Engine with /home/user/venv/bin/python:

```python
from tensor_engine import ADAM, derive_for, parameterize, format_table, format_stated
from tensor_engine.model_zoo.models import hdit_graph

d = derive_for(hdit_graph(), ADAM)
rules = parameterize(d, ADAM)  # MultiplierFree, default decay, no SDE rescaling
print(format_table(rules), d.factors, d.issues)
print(format_stated(d.stated))
for p in ("fac", "time_in"):
    print(p, d.params[p].grad, d.params[p].eps_gradient, rules[p].eps)
    print(format_stated(rules[p].assumes))
```

All 44 rules were stepped, stock **AdamW** (Adam direction with separate −ηλw shrinkage), no refusals; `issues=[]`, `unsettled=()`, no excluded rays. Verification levels are **stated**, not proofs. I compared the five rendered fields of each named rule against the hand groups, counting an envelope as one expression. Unrequested beta clocks were constant.

## Comparison

Signed exponents in order **(init std/scale, parameter multiplier, lr, Adam ε, weight decay λ)**. An integer or fraction is the width exponent with zero depth powers. **D** = (−1,−1,0) on (width, depth_outer, depth_mid) for enc and dec, (−1,0,−1) for mid. **E** is the envelope max of monomials with triples (−1,−½,0) and (−1,0,−½), not the componentwise maximum of the exponents. B denotes each of enc, mid, dec. A 0 exponent means constant scale, not zero initialization or disabled decay.

| Group (templates) | Hand | Engine | Verdict | Reason |
|---|---|---|---|---|
| patch_in (1) | (0,0,0,−1,0) | (0,0,0,−1,0) | Match | Fixed dense fan; hidden adjoint. |
| time_in (1) | (−½,0,−1,−1,1) | (−½,0,−1,E,1) | ε target differs | Dense growing Fourier fan; shared condition, §A. |
| map_in, map.norm, map.norm2, map_out (4) | (0,0,0,−1,0) | (0,0,0,E,0) | ε target differs | Gains have no fan contraction; same shared adjoint, §A. |
| map.up, map.gate, map.down (3) | (−½,0,−1,−1,1) | (−½,0,−1,E,1) | ε target differs | One mapping block, not repeated; same shared adjoint, §A. |
| merge, split (2) | (−½,0,−1,−1,1) | (−½,0,−1,−1,1) | Match | Wide-to-wide; fixed reshuffling; outside repeated writes. |
| fac (1) | (0,0,0,0,0) | (0,0,0,−½,0) | ε target differs; one-sided | One scalar summed over width, §B. |
| B.attn_norm.linear, B.ff_norm.linear (6) | (−½,0,−1,D,1) | (−½,0,−1,D,1) | Match | Wide modulation matrix per branch, not shared across layers. |
| B.wq, B.wk, B.wv, B.out_proj (12) | (−½,0,−1,D,1) | (−½,0,−1,D,1) | Match | Wide projections; head reductions fixed; branch adjoint. |
| B.scale (3) | (0,0,0,D,0) | (0,0,0,D,0) | Match | One entry per head, tied twice, not across the growing head count. |
| B.up, B.gate, B.down (9) | (−½,0,−1,D,1) | (−½,0,−1,D,1) | Match | Dense FF fan; GEGLU multiplies unit-scale factors. |
| out_norm (1) | (0,0,0,−1,0) | (0,0,0,−1,0) | Match | Upstream of the readout; 1/n gradient per coordinate. |
| patch_out (1) | (−1,0,−1,0,1) | (−1,0,−1,0,1) | Match | Aligned feedback limits init; fixed-output MSE gives unit weight gradient. |

| Forward edge | Hand triple | Engine triple | Verdict | Reason |
|---|---|---|---|---|
| enc and dec, each res_attn and res_ff | (0,−1,0) | (0,−1,0) | Match | Outer stacks accumulate coherent learned writes. |
| mid.res_attn, mid.res_ff | (0,0,−1) | (0,0,−1) | Match | Only middle depth counts. |

The single map.res add is unscaled by construction. No additional numeric scales. The depth discount on branch gradients is from these edges, not a second factor on the parameters.

## Why the ε differences are not bugs

I checked `Derivation.stated`, the affected rules' `assumes`, and `tensor_engine/solve.py:4164–4259` (eps_readings, size_eps). Despite `gradient_scale='training'`, **ε is not simply that gradient**. For Adam it uses the minimum across available gradient readings, including init and onset steps. Both “eps-damped onset” and “eps below the trained gradient” are stated on all nine differences (see also `tensor_engine/assumptions.py:1063–1081`). These are precisely the nine rules with the latter warning. A bias-corrected first Adam data step has magnitude η |g₀|/(|g₀|+ε). When |g₀| ≪ |g_trained|, fixing ε proportional to the latter loses a power on that step. When ε instead follows |g₀|, the step stays order η, but the ratio ε/|g_trained| vanishes. No single constant-in-time ε preserves both ratios. My hand file anticipated both initial scales but did not choose them as its transfer target.

### A. Shared mapping (all eight rules)

Write O = depth_outer, M = depth_mid. In a stack of depth S, each independent Ada projection sends a per-coordinate contribution of size 1/(nS) to the same conditioning vector. At init, with centered weakly correlated backward contributions, summing S gives variance of order S/(nS)². Two outer stacks and one middle stack, each with a fixed number of consumers per layer, give combined RMS of order

**n⁻¹ √(cₒ/O + cₘ/M) ≍ n⁻¹ max(O⁻¹ᐟ², M⁻¹ᐟ²)**

for positive order-one constants. This passes through the fixed-size-in-depth mapping network unchanged in powers. This uses fresh branch matrices and no systematic cancellation, not unconditional independence given a common loss. Relevant stated premises include “random backward independence”, “summed backward noncancellation” and “consumer-sum noncancellation” (map_out: six consumers). On the trained side “backward alignment” and “trained depth coherence” allow the learned transposes to add coherently, restoring 1/n. Indeed all eight `ParamResult.grad` values are n⁻¹ as in the hand derivation; `eps_gradient` is E. The **max over stacks** describes one onset gradient; the **min over steps** then selects it instead of the larger trained gradient.

At fixed depths, or growing only one depth with the other fixed, there is no exponent discrepancy here. With O and M both proportional to L, E becomes n⁻¹ L⁻¹ᐟ². The hand ε would suppress the first mapping data step by L⁻¹ᐟ². With depths growing as tᵖ and tᑫ, the extra power is −min(p,q)/2. **Verdict:** different damping objective, not a missing shared use or wrong depth axis.

### B. Lerp scalar fac

Let z be the final normalized hidden vector and v its derivative with respect to fac. The initial perturbation is unfold(split(mid)) − enc. Under nondegenerate transport and a nonradial component through out_norm, ‖v‖² ≍ n. Conditional on the backbone, a centered independent patch_out row with variance Θ(n⁻²) has Var(Wv) ≍ 1/n. With a fixed number of outputs and a generic nonzero target independent of initialization, the leading MSE derivative multiplies Wv by an order-one error; the initial prediction part of that error is smaller. This explains n⁻¹ᐟ² without assuming the final norm leaves all coordinates independent. It is consistent with “uncorrelated copy gradients” and “unit loss gradient per entry”.

Later an aligned output gradient can give an order-one scalar sum, but a nonzero limiting overlap with that difference is **not guaranteed**. The hand assumed it; the engine's `grad=1` is only an upper bound (“broadcast gradient mean at skip”, “one-sided gradient coefficients (at fac)”; fac alone in the parameter set of `unattained_grads`). Its `eps_gradient=n^(-1/2)` matches the generic initial scale. Constant ε would suppress the initial data update by n⁻¹ᐟ². If the true gradient is smaller still, the engine explicitly does not guarantee attainment. **Verdict:** different damping objective and stronger hand assumption about trained overlap, not an engine error.

## Scope and bottom line

The agreement elsewhere is conditional: sign-like aligned updates, generic coherent readout response, order-one loss derivative, noncollapsed norms and spread attention. “Inits held on joint rays” explicitly does not establish joint maximality; the reported absence of issues is not a proof. No claims about finite-size tuning or the zero-init Torch variant.

**No engine bug reproduced.** Width alone differs only for fac ε. Joint depth scaling additionally exposes the eight mapping ε differences. All nine reconcile by applying the engine's onset criterion to the hand gradient estimates; the code above reproduces both discrepancy classes.
