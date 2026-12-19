# Blind differential — gated delta rule × Adam

**No coefficient bug found.** All eight groups agree in all five requested width fields. The single-scan graph does not scale depth. This comparison concerns the width-up ray, not growing sequence length, head count, batch or duration.

## Reproduction

Checkout `/home/user/Tensor-Engine`, revision `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. The pre-run hand file SHA-256 was and remains `b95deb976582b33c59c1768356070404a2dd07a10de807c50f96c303ca9becd2`. Used direct Python, serial, one CPU, not a test suite. No golden or expected table needed.

```bash
cd /home/user/Tensor-Engine
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 10 /home/user/venv/bin/python -B - <<'PY'
from tensor_engine import ADAM, derive_for, parameterize, format_table
from tensor_engine.primitives.delta_rule import conformance_graph
d = derive_for(conformance_graph(), ADAM)
rules = parameterize(d, ADAM)
print(format_table(rules))
for n, r in rules.items():
    p = d.params[n]
    print(n, p.grad, p.eps_gradient, r.status, r.refused, [a.name for a in r.assumes])
for a in d.stated:
    print(a)
PY
```

The graph is the shipped erasing scan with separate L2 Q/K, sigmoid β, bounded per-key-channel retention and a direct classifier on the merged heads. The defaults gave multiplier-free rules, sign structure, AdamW stock execution, all groups STEPPED, no rule refusals. On inspecting the derivation, no issues, violations, unsettled entries, refuted premises or extra factors were reported.

## Exponents

Tuple = **(init std/scale, forward multiplier, LR, Adam ε, decoupled WD λ)**, signed powers of n; 0 means no scaling. The learning rate multiplies λ in the shrinkage. Reasoning refers to the assumptions below and the full calculation in `deltanet_adam_hand.md`.

| Group | Hand | Engine | Verdict | Reasoning |
|---|---|---|---|---|
| W_in | (0,0,0,−3/2,0) | (0,0,0,−3/2,0) | Match | Fixed fan-in. Hidden random transposes preserve the onset n^(-3/2) gradient; the β path is smaller. |
| h (RMS gain) | (0,0,0,−3/2,0) | (0,0,0,−3/2,0) | Match | Pointwise gain on order-one features. Printed init 1 is a constant scale, not a random draw of std 1 (`Norm.init` calls `constant_start`). |
| W_q | (−1/2,0,−1,−3/2,+1) | (−1/2,0,−1,−3/2,+1) | Match | Raw score derivative per coordinate n^(-1) times initial value/error overlap n^(-1/2). |
| W_k | (−1/2,0,−1,−3/2,+1) | (−1/2,0,−1,−3/2,+1) | Match | Same direct term; unit key and fixed memory bound the erase terms. Assume no path cancellation. |
| W_v | (−1/2,0,−1,−3/2,+1) | (−1/2,0,−1,−3/2,+1) | Match | Initial read coefficient n^(-1/2) times classifier cotangent n^(-1). |
| W_beta | (−1,0,−1,−1,+1) | (−1,0,−1,−1,+1) | Match | Finite-head readout, not a wide hidden projection. Two initial n^(-1/2) overlaps enter its gradient; sigmoid slope is finite. |
| W_decay | (−1/2,0,−1,−3/2,+1) | (−1/2,0,−1,−3/2,+1) | Match | A retention **channel** gets two n^(-1/2) coordinates, not their dot, times the n^(-1/2) value/error overlap. Needs an active delayed write. |
| W_out | (−1,0,−1,−1/2,+1) | (−1,0,−1,−1/2,+1) | Match | The initial classifier input is n^(-1/2), but the trained input can be order one and aligned over n entries. |

## Assumption audit and apparent discrepancies

- **Initial versus trained:** `d.forward` gives n^(-1/2) at q, k, W_beta (pre-sigmoid), o and merge; n^(-1) at logits. `d.delta` gives order one at o and logits, n^(-1/2) per normalized Q/K coordinate. The engine's “uncorrelated scores”, “scan gradient independence”, “activation alignment” and “effective memory” reproduce the CLT-to-LLN distinction. No need for exact independence across time for the hand exponents: a fixed number of terms can change constants, with a noncancelled current write. The engine also states “independent scan inputs”, “first-order change”, “attained memory sum”, “attained scan gradient” and “write/erasure path noncancellation”. These are not unconditional identities for shared inputs. The hand argument bounds even products of changes by contractions and fixed memory; a lower bound still requires noncancellation.
- **Update and readout coherence:** Each rule lists “conditionally Gaussian update coherence”, “tested-use noncancellation”, “declared P_eff”, “attained step magnitude” and dense support assumptions. These go beyond merely bounding the Adam step. They implement the response to a driving example used in the hand calculation. For W_beta and W_out, `d.stated` specifically names **both** in “readout coherence, generic constants”: the original row can act coherently on an input change built through its transpose. This is why n^(-1), rather than the independent CLT n^(-1/2), is the maximal safe initial std under that reading. The engine does not have a general sign proof through the intervening norm/scan. Maximality is conditional, as in the hand argument.
- **Gradient checks:** For W_in and h the rules include consumer-sum noncancellation; for W_q, W_k, W_v and W_decay they include “rank-stable limit”. The norm Jacobians require a bounded radial share, not a purely radial change. W_beta and W_decay carry “attained change not cancelled”; the gate readings also assume nonsaturation and attained slopes. W_out lists use-sum noncancellation. Exact independence of an incoming gate gradient and its preactivation is stronger than my typical-slope assumption; it is not proven here. These qualifications introduce no different width powers on the declared regime.
- **Adam ε:** `d.assumptions.gradient_scale` is training. Yet `d.params[n].grad` is n^(-1) for W_in, h, Q/K/V and decay, and 1 for β and output, while `eps_gradient` is the smaller onset scale in the table. Both columns agree with the separate hand predictions. `solve.size_eps` sizes for the small gradient, not just the trained one. All eight rules state “eps below the trained gradient”: the later ε/gradient ratio drops as n^(-1/2) except for β where it drops as n^(-1). A nonnegligible trained damping ratio is **not** preserved. “Attainment step undetermined” in `d.stated` cautions that the onset recurrence takes trained alignment from step two, not that it has derived the time to alignment. This is a limitation, not a conflicting coefficient.
- **WD and floors:** The default update-radius convention gives λ proportional to 1/LR as predicted. “Decay step stationarity” and “decay equilibrium” qualify an equilibrium-radius interpretation; constant fractional shrinkage alone does not prove stationarity. Every printed caret concerns the Q/K **norm** ε crossover below approximately 2×10^(-12) times base width under the h premises. This is neither an Adam ε override nor a restriction encountered on the requested width-up ray.

**Bottom line:** no disagreement and hence no failing reproducer. The snippet reproduces the agreement; it does not establish transfer outside the stated alignment, gate and normalization regime.
