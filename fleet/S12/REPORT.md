F200-S12 | DONE | 1 P (vanishing normaliser derived, not refused) + 4 W (over- or under-stated premises at edges); exposure, k = 1 / k = N, softmax router, ties at init clean

# F200-S12: MoE frontier primitives, soundness read

Master bbf02df, verified core built (`tools/build_core.py`), Adam only. Static read of `primitives/route.py`,
`defn/selection.py`, `defn/selected_updates.py`, `sde.py` (exposure), the routing premises in `assumptions.py`, plus
probes on a public-`Graph` MoE block (`moe.py`: embed, norm, router, SwiGLU `grouped` experts, `route`, shared expert).

Run: `cd fleet/S12 && python repro_normaliser.py && python repro_edges.py`. Raw output: `out_normaliser.txt`,
`out_edges.txt`.

Severity: W wording / over- or under-statement, P a premise stated where structure decides it false, C a wrong
coefficient, V a verified-core hole. No C or V found.

## Findings

### F1 (P) A normalised route whose selected sum can vanish is derived under a stated premise structure refutes

`route(normalize=True, eps=0)` on scores without a positive floor. `repro_normaliser.py`:

```
relu scores, N=4 k=2: NaN positions 3 of 32 (law: 32 * 2^-4 = 2)
raw scores, N=4 k=2: mean w^2 over 1000 / 1e5 / 1e7 positions = 1.69e+04 / 286 / 9.23e+04 (rule: Theta(1/k^2))
relu: got W_down lr n^(-4/3), eps max(...); 'spread routing weights' stated: True | expected: refused
raw:  got W_down lr n^(-4/3), eps max(...); 'spread routing weights' stated: True | expected: refused
```

- ReLU scores: every score is 0 with probability 2^-N per position, so S = 0 and the output is NaN at init.
- Raw signed scores: S has a density at 0, so E[w^2] is infinite; `claims.ROUTE_NORMALIZER` (weight = -top) has no
  second moment to read.
- The engine states `spread routing weights` (whose text does mention "signed or zero-able scores' S may cancel or
  vanish") and renders the experts' rules. `W_router` is refused in both cases, but for an unrelated reason (held init).
- Where: `defn/selected_updates.py:43` (`spread_decided` is two-valued: proved or stated),
  `defn/selection.py:155` (`upstream` refuses a vanishing denominator only on the `eps > 0` path).
- General fix: make the spread decision three-valued in the core's evidence (proved / refuted / open) from the facts it
  already reads (`entry_floor`, `value_bounds`, the map's strict positivity); refuted becomes a recorded failure.
- Refusal that makes it sound: `NotDerived` for every parameter reading the route ("normaliser not bounded away from
  0: declare eps > 0 or positive scores") when `normalize`, `eps == 0` and the scores' image reaches 0 or below.

### F2 (W) Float saturation of a bounded ranking map ties the executed selection; nothing states it

```
F2 sigmoid(17, 25, 40) = [1.0, 1.0, 1.0] top-1 index 1 (largest logit: 2); ordered_below = inf
```

`ordered score range` is not stated for the sigmoid router. `activations.py:373` defaults `ordered_below` to inf and
only softplus sets it (`:660`, `:670`); `defn/selection.py:187` states the premise only for a finite bound. Float32
sigmoid is exactly 1.0 from about 17 (half precision from about 8.3), where `torch.topk` breaks ties by index.
Fix: derive `ordered_below` for every map whose executed image saturates at the dtype's resolution, so the existing
premise is stated. No refusal needed.

### F3 (W) k = 1 normalised: premises about a weight that is identically 1

```
F3 k=1 normalised: router lr=None ... stated: [..., 'spread routing weights', 'selected-mean centering', ...]
```

The weight is s / s = 1 and the router is unstepped (correct), yet `selected-mean centering` (its recorded factor
`_centering`, `route.py:69`, is sqrt((k - 1) / k) = 0 by code read) and `spread routing weights` are stated.
`route.py:218` keys on `normalize and not eps`; `selection_constant(op)` (`:79`) already decides the case.
Over-statement only: coefficients are unaffected.

### F4 (W) k = N at every size: exposure and selection premises stated at exposure exactly 1

```
F4 k=N every size: selects_all=True {'W_router': '1 x 1', 'W_down': '1 x 1'} ... stated: ['balanced exposure',
   'routed member selected every step', 'spread routing weights', ...]
```

`route.py:203` (`assumes`, unconditional) and `:505` (`support_stated`) do not read `selects_all` /
`selects_every_member`. No flip, two-scale or boundary premise is stated there (correct). Over-statement only.

### F5 (W) k = N at the reference with k fixed: accepted silently

```
F5 k=N at the reference only: selects_all=False {'W_router': 'experts^-1 x 1', ...} issues=0
```

The reference build has no selection boundary and exposure 1, so nothing selection-dependent can be tuned there;
`defn/selection.py:151` raises the analogous reference notice only for k = 1. Exponents are unaffected. Fix: one
reference notice keyed on "the reference sits on a face the scaling ray leaves" (k = 1 and k = N both).

## Checked and clean

Probed (`out_edges.txt`):
- Exposure is k / N with the exact reference constant for experts and an elementwise-activation router; 1 for the
  shared expert; k fixed with N fixed gives scale 1, constant k / N.
- Softmax router: normalised top-k cancels the shared denominator, router exposure k / N; unnormalised or `eps > 0`
  makes the router dense (exposure 1). All three as derived.
- k = 1: normalised gives the router no rule (lr None); with `eps` or unnormalised it gets a rule and exposure k / N.
- k growing from a reference k = 1: refused.
- k = N at every size: `selects_all`, exposure 1, also with a selection bias.
- Ties at init: zero-init router refused (`DegenerateInit`).
- Selection bias stated; two-scale selection stated for sigmoid, absent for softmax (coupled denominator) and for
  the gradient-free k = 1 router.
- Mono top k = experts^1/2 (exposure experts^-1/2 x 1/2); two blocks sharing the experts dim.

Static read only, not executed:
- `_exposure` refuses reference k > N; `Graph.route` refuses k outgrowing N; `executed_k` never rounds;
  `routed_share` refuses a fractional reference count.
- `parameter_exposures` refuses a parameter whose uses differ in exposure; `carried_selections` lets dense
  dominate and refuses a union of two routes' selections; nested routing refused.
- The grown-operator floor is capped at fan_in (`rules.py:457`).
- Frontend: a configured route, a non-buffer bias, and `normalize` / `eps` differing between builds are refused.

## Not covered

Muon and SGD; batch / duration schedules at B k / N (`parameterize(training=...)`); the fx-trace path on a torch module;
`SelectionTail` transfers; the Lean side of the routing claims. Stopped at 5 findings on time, not at the cap of 10.
