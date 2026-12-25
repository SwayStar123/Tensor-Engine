F200-PAF | DONE | all five premise kinds reproduce on master bbf02df: coefficients are emitted on a stated premise the model's own graph refutes

# PREMISE-AF: stated premises the graph refutes

Master `bbf02df`, verified core built (`tools/build_core.py`; no output contains `verified core unavailable`).
Each case runs through the public API (`trace` / `Graph`, `derive_for`, `parameterize(d, opt, *RULE_SETTINGS[0])`,
`format_table`, `format_stated`). Run from the repo root: `PYTHONPATH=. python fleet/PREMISE-AF/caseN_*.py`.
Full outputs: `fleet/PREMISE-AF/out/`. Torch checks are float64 autograd on the same modules.

| # | premise | confirmed | refuted by | what is emitted anyway |
|---|---------|-----------|------------|------------------------|
| 1 | consumer-sum noncancellation | yes | `h + (1 - h)`: gradient of `h` is g - g = 0 | `lin1` lr 1, eps n^-1 |
| 2a | activation gradient independence | yes | `relu(-relu(.))`: input nonpositive, phi' = 0 | `a` lr 1, eps n^-1 |
| 2b | attained gate gradient / change | yes | gate input in [-26, -24], on the cap | `a` lr 1, eps n^-1 |
| 3 | erasure within its contraction | yes | key `k + k`, beta = 1: beta ‖k‖² = 4 | every scan parameter's rules, no refusal |
| 4 | change terms not anticorrelated | yes | `exp(u) exp(-u)` = 1 | `fc` lr 1, eps n^-1; `delta[mul] = 1` |
| 5 | full_rank_gradient / rank reading | yes | linear chain: rank(dW2) <= 3 | Shampoo eps n^-1 (true-rank: 1); linear Muon lr n^1/2 |

In no case is the premise decided failed, no issue is raised (`issues: []`), and the premise is in
`Derivation.param_stated` of the dead or mis-ranked parameter.

## 1. consumer-sum noncancellation

`case1_consumer_sum.py`: `head(h + (1 - h))`, `h = tanh(lin1(x))`. Traced ops: `linear, act tanh, scale sub_scaled,
offset sub, add, linear`.

```
width 16 max|grad|: {'lin1.weight': 0.0, 'head.weight': 0.5112731456756592}
width 256 max|grad|: {'lin1.weight': 0.0, 'head.weight': 0.5712120532989502}
param         shape    multiplier  init std  lr    eps   wd  1-beta1  1-beta2
lin1.weight+  n4 x f8  1           1         1     n^-1  1   1        1
head.weight+  f2 x n4  1           n^-1      n^-1  1     n   1        1
issues: []
STATED> consumer-sum noncancellation (at tanh): ... (tanh: 2 consumers)
```

- `solve.py:5037` charges the premise whenever `witness` (`solve.py:5012-5022`) finds neither dominance nor a fresh
  weight. The two contributions to `tanh` here are `g` and `-g` through a fixed `scale(-1)` and an `offset`: exactly
  opposite, decidable from the graph.
- `solve._cancelled_sums` (`solve.py:4784-4791`) only refuses where `Correlated.cancels` says the forward is
  identically zero. Here the forward is the constant 1, so it does not fire. Also stated: `correlated operands do not
  cancel (at add)`, `uncancelled entrywise paths`.
- Fix: decide the backward sum the way the forward is decided. Per tensor with several consumers, compose the
  consumers' exact affine VJP coefficients back to the meeting point (`entrywise_cones` already finds the paths); a
  coefficient sum of zero is "gradient identically zero": decide the premise failed and withhold the upstream
  coefficients (`refute_premise`), not state it.

## 2. activation gradient independence, attained gate gradient / change

`case2_activation_gradient.py`. (a) `head(relu(-relu(a(x))) + tanh(b(x)))`; (b)
`head(bounded_decay(tanh(a(x)) - 25) * tanh(b(x)))`.

```
=== Dead
width 16 max|grad|: {'a.weight': 0.0, 'b.weight': 0.0220..., 'head.weight': 0.0589...}
width 256 max|grad|: {'a.weight': 0.0, 'b.weight': 0.0104..., 'head.weight': 0.0940...}
  act      relu           entry_floor=nonnegative entry_ceiling=None
  scale    neg            entry_floor=None entry_ceiling=nonpositive
  act      relu_1         entry_floor=nonnegative entry_ceiling=None
a.weight+     n4 x f8  1           1         1     n^-1  1   1        1
STATED> symmetric activation input: ...
STATED> activation gradient independence: ...
=== Gate
width 16 max|grad|: {'a.weight': 0.0, ...}     width 256 max|grad|: {'a.weight': 0.0, ...}
  act      tanh           value_bounds=(-1, 1)
  offset   sub            value_bounds=None
  act      bounded_decay  entry_floor=positive value_bounds=(0, 1)
a.weight+     n4 x f8  1           1         1     n^-1  1   1        1
STATED> attained gate gradient: ... an O(1) input on the gate's cap (x <= -19, e.g. tanh(.) - 25) has phi' = 0 ...
STATED> attained gate change: ...
STATED> activation gradient independence: ...
```

- The engine's range analysis already knows (a): `entry_ceiling(neg) == nonpositive` (`primitives/base.py:3190-3235`),
  so `relu_1`'s input never enters relu's active range. The premise text of (b) names this exact model as its
  counterexample, yet it is stated for it.
- Root cause as audited: `positivity.READINGS` (`claims/positivity.py:1505`, `gradient_readings` `:1528`, gate rows
  `claims/recurrence.py:881-882`) is charged at every op of the row's kind by `InitStructure.charged`
  (`claims/attainment.py:417-429`, read at `solve.py:6846`); only the three `DECIDED_READS` premises
  (`claims/attainment.py:137-141`) have a decision, so `refuted()` (`solve.py:6847-6849`) can never fail these.
- For (b) the range analysis is also too weak: `value_bounds` stops at the `offset` (None), so [-26, -24] is not
  derived although tanh's (-1, 1) is.
- Fix: one decision per activation premise from the input's range, in `DECIDED_READS`: each activation declares its
  active interval (where |phi'| >= c); the input's interval (`entry_floor` / `entry_ceiling` / `value_bounds`, with
  `value_bounds` carried through `offset` and `scale`) disjoint from it decides the premise failed (entry reads
  upper_only, coefficients upstream withheld); contained in it decides it held; otherwise stated. No per-function case.

## 3. erasure within its contraction

`case3_erasure_contraction.py`: the graph of `tests/test_recurrence.py::_premise_graph`, key `g.add(k, k)` of an
L2-normalised `k`, no write strength.

```
executed scan, key k: |read| at t = 1, 2, 5, 10, 40: [1.0, 1.0, 1.0, 1.0, 1.0]
executed scan, key k + k: |read| at t = 1, 2, 5, 10, 40: [4.0, 8.0, 244.0, 59048.0, 1.2157665458902305e+19]
=== key k       primitive.decided: [('erasure within its contraction', 'derived')]
=== key k + k   primitive.stated has the premise: True   primitive.decided: []   premise decided anywhere: []
W_k+^    heads x dk x d  1           n^(-1/2)  n^-1  n^(-3/2)  n   1        1     (identical table to key k)
issues: []
=== key 2 k     same: stated, not decided, same table
```

- `defn/scan.py:286-295` (`erasure_contracts`) returns only True or "not derived"; `:318` then states the premise.
  There is no failed outcome, so a key whose squared norm is exactly 4 by structure (a sum of two copies, or a fixed
  factor 2, of a unit-L2 root) gets the same rules as the contracting scan. The state grows as 3^t.
- `tests/test_recurrence.py:1962` (`"key + key": (..., False)`) and `:1961` (`"doubled key"`) pin "stated".
- Fix: make the decider three-valued. `_unit_key` follows exact maps from a unit-L2 root; let it carry the exact
  norm factor those maps apply (add of copies, fixed `scale`) and the write strength's `value_bounds`, and ask the
  core's `erasure` fact for the product interval: within [0, 2] derived, provably outside failed (refuse the scan's
  coefficients), unknown stated. The two test rows become failed.

## 4. change terms not anticorrelated

`case4_change_terms.py`: `head(exp(u) * exp(-u))`, `u = tanh(fc(x))`.

```
width 16 max|exp(u) exp(-u) - 1| = 2.22e-16 max|grad|: {'fc.weight': 4.86e-18, 'head.weight': 0.387}
width 256 max|exp(u) exp(-u) - 1| = 2.22e-16 max|grad|: {'fc.weight': 9.73e-19, 'head.weight': 0.344}
fc.weight+    n4 x f8  1           1         1     n^-1  1   1        1
STATED> correlated operands do not cancel (at mul): ...
STATED> change terms not anticorrelated: ...
delta[mul] = 1  forward[mul] = 1  grad[tanh] = n^-1
```

- The product's change is `exp(u) d exp(-u) + exp(-u) d exp(u) = 0` exactly (the 1e-18 gradient is float rounding of
  an exact zero), but `mul_delta`'s tie row (`claims/positivity.py:842-844`, `tie_readings` `:1499-1501`) reads each
  term attained under the stated premise: `delta[mul] = 1`, and `fc` gets maximal-update lr/eps.
- Fix: the same structural check as case 1 on the change side. Where a product's (or sum's) operands are functions
  of one source (`provenance.correlated_operands` already reports the op), compose their exact derivative
  coefficients to the shared source; log-derivatives summing to zero (sum: coefficients summing to zero) decide the
  premise failed and the change row unattained. Operands with no shared source keep the premise decided held only
  where independence is derived; otherwise stated.

## 5. full_rank_gradient and rank reading

`case5_full_rank.py`: `Linear(4, n) -> Linear(n, n) -> Linear(n, 3)`, no nonlinearity, MSE.

```
width 8: fc2 gradient rank = 3 of min(fans) = 8 (batch 64)
width 64: fc2 gradient rank = 3 of min(fans) = 64 (batch 64)
width 512: fc2 gradient rank = 3 of min(fans) = 512 (batch 64)
=== Graph API, shampoo             fc2+   n x n    1   n^(-1/2)  1        n^-1  1     assumes ['full_rank_gradient']
--- same step, rank='one' (true exponent)  fc2+   n x n    1   n^(-1/2)  1        1     1
=== Graph API, muon_linear         fc2+   n x n    1   n^(-1/2)  n^(1/2)  1     n^(-1/2)   assumes ['full_rank_gradient']
=== Graph API, adamuon             fc2+   n x n    1   n^(-1/2)  n^(-1/2) n^(-1/2) n^(1/2) assumes ['full_rank_gradient']
=== traced, shampoo                fc2.weight+ n4 x n4 1 n^(-1/2) 1 1 1   assumes ['rank reading']
fc2.weight rank crossovers: "rank reading's term 1 along width crosses its leading 0 at 16x the base width
  (set by read fan-in = 4, uses per step ... = 64; constant 1; ... step one)"
--- traced, rank='one': refused: parameter fc1.weight: rank 'one' (rank_one_gradient): the declared counts read a
  gradient of rank 4 at the base ...
```

- Graph API (no declared counts): `full_rank_reading` returns None without an input set (`calculus.py:2162-2170`) and
  the premise is only stated (`Kronecker.assumes` `:2711`, `Orthogonal.assumes` linear branch `:2467`, `Rotated`
  `:2972`, `SignOrthogonal.assumes` `update_norms.py:505`). The counted rank r = n enters the coefficients: Shampoo's
  `fc2` eps is n^-1, against 1 at the true (fixed) rank; linear Muon and AdaMuon rest `fc2`'s rules on the same
  premise (their true-rank tables were not derived here: a fixed R refuses the linear branch). dW2 = W3^T (dL/dy) (W1 x)^T has rank <= min(3, 4) at every width and batch.
- Traced models: `declared_rank` (`calculus.py:2214-2220`) swaps the premise for `rank reading`,
  r = min(R, b_in, b_out) with R = 64 uses (`read_rank` `:2111`, `_outer_products` `:2260`). Along width the exponent
  is right only because the batch is fixed: the reading says the rank is the fan below 16x the base width (64) and
  64 above; it is 3 throughout. The crossover moves with the batch (a count), and a duration / batch transfer or a
  batch above the width reads a growing rank that is not there. The truth cannot even be declared: `rank='one'` is
  refused by `check_rank_one` against the same counts (`fc1`: "rank 4 at the base"; its true rank is <= 3).
- Fix: read the rank from spans, not counts. Propagate, per tensor, an upper bound on the dimension of the span of
  its values over a step's uses (forward) and of its gradients (backward): a `linear` preserves or lowers it to
  min(span, fan_out), an entrywise nonlinearity lifts it to the use count, a graph input starts at its feature dim
  (the existing distinct-input cap V is the one-hot instance), the loss starts the backward span at the output dim.
  r = min(forward span of the input, backward span of the output, R, fans). `full_rank_gradient` is then decided
  failed (refused, as `full_rank_reading` already refuses for V) where a span stays below both fans, and
  `rank reading` rests on spans; `check_rank_one` compares against the same bound.

## Common shape of the fix

Each premise is charged by op kind or by a missing witness and has no "fails here" decision. The engine already
holds the structure that decides these models (range labels, exact affine VJPs, correlated-operand provenance, exact
key maps, fan and input-set counts). Per CLAUDE.md these deciders belong in the verified core with soundness proofs
(gradient-identically-zero, range-disjoint-from-active-interval, norm-factor interval, span bound), each three-valued:
derived / failed (coefficients withheld, `NotDerived`) / stated.

## Not done

No engine change, no test change, no full-suite run: reproduction only.
