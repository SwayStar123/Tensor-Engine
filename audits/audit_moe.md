# Audit: MoE end to end (2026-12-31)

Read-only, on origin/master b7a039b1a9 and origin/cl-router-loop 16b78a5c98 (includes 649e65bbd6). Nothing was run:
every item is from reading code and goldens. Three sub-audits (frontend, exposure, the branch) were done by forks of
this auditor; their findings were re-read here before inclusion.

Count: 0 soundness, 1 wrong-coefficient (branch only), 2 over-refusal, 1 suspected conservative coefficient, 4 quality.

## 1. cl-router-loop: the floated Muon router init is experts^(1/2) too large

Severity: wrong-coefficient (branch only; master holds the init at n^-1 and is safe). The rule inconsistency is
CONFIRMED-BY-READING; its measured size is SUSPECTED.

Reproducer (sandbox, on the branch):
```python
from tensor_engine import MUON, derive_for
from tensor_engine.primitives.route import moe_block
d = derive_for(moe_block(), MUON)
print(d.scales["W_router"].sigma)
```
- Actual (branch goldens `moe.txt`, `moe_unnormalized.txt`, muon and hyperp, 48 rule rows): init
  `min(experts^(1/2) granularity^(1/2) n^-1, n^(-1/2))` = min(sqrt(N)/n, n^-1/2); `grad ln` / `grad embed` become
  `max(min(experts^(1/2) n^-1, granularity^(-1/2) n^(-1/2)), n^-1)`; hyperp lr follows as `experts^(-1/2)`.
- Expected: `granularity^(1/2) n^-1` = sqrt(k)/n (capped by n^-1/2).

Argument. The score gradient dz sits on the k selected rows, each ~1/k in the training reading (golden: `grad scores =
experts^(-1/2) granularity^-1` as RMS over N). Two conditions give the same bound:
- Backward: the router's init path into the stream is W0^T dz, sigma / sqrt(k) per coordinate. It stays within the
  stream's n^-1 only if sigma <= sqrt(k)/n. At sqrt(N)/n it is experts^(1/2)/n, which is the branch's own `grad ln` row.
- Forward (built change): a stream change aligned with W0^T dz gives W0 dx ~ sigma^2 n dz, i.e. sigma n / sqrt(k) on
  each selected row and nothing elsewhere. The route reads exactly those rows (in `moe_block` the router reads
  ln(embed(token)), so a token's stream change and its selection coincide). The rule reads the built gain as an RMS over
  all fan_out = N rows (sigma n / sqrt(N) = 1), which is sqrt(N/k) = experts^(1/2) below the selected-row value.
  At the branch's init the selected logits move by experts^(1/2) per step.
The update part of the same rule already reads selected rows (`SELECTED_RMS` in `forward_gains` for flat + routed); the
built part does not.

The branch's findings entry (2026-12-31, "Objection checked") dismisses this from one Muon step at 3 seeds. At one step
the score gradient is still the CLT reading (n^-1/2 smaller), so the built share is ~0 there; the aligned regime the LP
row presupposes was not measured, and a measurement is choosing a coefficient. Its own number ("at the init
g^1/2 n^-1 it stays 0.35-0.38") supports sqrt(k)/n.

Cause (branch): `tensor_engine/defn/matrix.py` `delta()`, `PropagationGain(FAN_IN, fan_out, SHARE, "built")` takes the
whole fan_out with no routed-support reading; `solve._crossed_fans` (solve.py:7051) bounds by fan_out^(1/2) / fan_in.
Master has the same rule and quotes the same too-permissive bound in its issue text ("below the largest init its uses'
fans keep stable, min(experts^(1/2) granularity^(1/2) n^-1, n^(-1/2))"), but the held init keeps it out of the
coefficients; eeb02eff3b / ca7736df87 let it float.

Fix: for a use with a routed output, read the built part on the active rows (fan_in - active/2, any update structure)
and the same in `_crossed_fans`; until then keep the init held. `tests/test_propagation_prereg.py`'s amended
`moe_granularity/muon` record rests on this and should not land with it.
Sandbox check: `moe_block`, Muon, N in {4, 16, 64}, k = 2, n >= 256, >= 3 steps: RMS of W0 dx on each position's
selected rows against all rows, and n * rms(dL/d ln) against N.

The branch's other moves were checked and are right: replica router lr under Muon `granularity^(1/2) n^(-1/2)` (a
polar step moves the k selected rows by eta sqrt(n/k), adding aligned through (1/S) sum ds_e (v_e - u)), wd following
it, the dual / headwise / moonlight lr rows, and the flat grown backward at the operator norm
(||dW^T dz|| <= eta ||dz|| keeps the stream gradient at n^-1). No non-routing parameter moved in the DeepSeek or Kimi
goldens. No test was loosened. `Rules/Gen.lean` changed `linearBackward`: its Lean build log is needed at landing.

## 2. `scores.detach().topk(k).indices` + `scores.gather` is refused

Severity: over-refusal. CONFIRMED-BY-READING.

Reproducer: `_MoE` from `tests/test_frontend_moe.py`, default branch of `forward`, replacing
`weights, members = torch.topk(scores, self.k, dim=-1)` with
```python
members = scores.detach().topk(self.k, dim=-1).indices
weights = scores.gather(-1, members)
```
then `trace(_MoE, TOKENS, (8, 16), {"tokens": "BT"})`.
- Actual: `FrontendError: gather: top-k dispatch from topk: routing weights gathered from a tensor other than the scores
  top-k ranks (up to a fixed selection bias)`; the same with `(scores + self.bias).detach().topk(...)`.
- Expected: the graph of the non-detached spelling. The indices carry no gradient, so the detach is a no-op; it is the
  spelling `torch_ops.route` itself executes (torch_ops.py:223) and `experiments/models/deepseek.py` writes.

Cause: `tensor_engine/topk_dispatch.py:247-270` (`_Region.selection`) peels only `masked_fill` and `add`, so
`self.scores` is the `detach` node; `gathered_weights` (485-487) compares identity roots, and `detach` is rightly not
in `IDENTITY_METHODS` (fx_ops.py:19).
Fix: peel a `detach` on the ranked tensor in `selection` (an identity there only, since the ranking is gradient-free)
and own the node. Top-k *values* of a detached tensor keep today's gradient-free-router lowering.

## 3. A certified-empty selection mask is refused unless its fill is -inf

Severity: over-refusal (low). CONFIRMED-BY-READING for the code path.

Reproducer: `_MoE(variant="grouped", groups=1)` in `tests/test_frontend_moe.py` with `select_in_groups`'
`masked_fill(~allowed.bool(), float("-inf"))` changed to a fill of `0.0`, then `_trace(variant="grouped")`.
- Actual: `FrontendError: masked_fill: ... a selection restricted to the members a mask allows has no route rule`.
- Expected: the route. A mask proved false everywhere (`_Region.empty`) makes `masked_fill` the identity whatever the
  fill.

Cause: `tensor_engine/topk_dispatch.py:250-251` tests the fill before the emptiness certificate.
Fix: accept any fill where `self.empty(mask)` holds.

## 4. A shared parameter applied per member below a route is counted dense over all N copies

Severity: suspected conservative coefficient (off by experts^(1/2) in the training reading if it bites). SUSPECTED.

Reproducer: `moe_block`'s structure with a shared matrix between the expert values and the route:
```python
y  = g.grouped(g.mul(gate, up, "glu"), experts, d, "W_down")
y2 = g.linear(y, d, "W_post")              # (d_model, d_model), broadcast over experts
routed = g.route(scores, y2, experts, topk, "routed")
```
Derive under SGD and Adam at the training gradient scale; compare `W_post`'s grad / lr / eps exponents along `experts`
and its "cap" / "positions" base counts with autograd on the built `GraphModel`.
- Expected: `W_post`'s output gradient is zero on the N - k unselected members, so its weight gradient sums P k terms:
  aligned sum sqrt(k N) RMS_all (`SPARSE_ALIGNED_SUM`); P_eff and the flat rank cap read P k terms.
- Actual (by reading): no `support_over` is recorded, so the coherent branch reads N RMS_all, sqrt(N/k) above, and
  "cap" / "examples" count P N addends (`seeded.reductions`' docstring says nonzero addends only).

Cause: `tensor_engine/primitives/route.py:482` (`over not in op.param.shape -> continue`, though `carried_selections`
carries the route to that output); `defn/matrix.py` `PREFIX` / `PARAM_ACTIVATION`; `seeded.py:276`; `defn/bases.py`
`_matrix_counts`.
Fix: record the carried selection on any parameter use whose output carries it along a broadcast axis, as an
active / total pair for that axis; the parameter's SDE exposure stays 1.

## 5. Quality

- `Route.trace` (`primitives/route.py:416`) reads `record[node.args[0].name]`: a direct
  `route(scores=..., values=..., k=..., bias=buf)` call with keyword scores raises `IndexError`, not a `FrontendError`.
- `_Region.weight_op` (`topk_dispatch.py:616-621`): renormalising an already normalised `Weight` returns
  `Weight(normalize=True, eps=total.eps / scale)`, dropping the first eps and misreading w / (sum w + eps2). Not silent
  (the graph check rejects a visible eps); reject at the op unless `total.eps == 0`.
- `SelectionTail._runs` (`primitives/route.py:681-682`): a `(T_reference, T_target)` tuple with a zero is not refused
  ("a build's run executes no step" only on the `Run` path), so ln 0 reaches `_inside`.
- Branch: `PER_BLOCK_ACTION` (assumptions.py:1190) says "read for separate members (`grouped`)", but matrix.py:133 still
  reads it, correctly, for one routed `linear` under a sign or aligned structure. `tests/test_weight_decay.py` drops its
  Muon case as vacuous: Muon coverage of the init-radius decay bound is lost with no replacement model.

## Derived by hand and found consistent

DeepSeek-style block (sigmoid router, normalised top-k, SwiGLU experts, shared expert; `moe.txt`, and the moe rows of
`replica_deepseek_v41_adam.txt`, which are the same rows with depth factors). N = experts x granularity, k =
granularity, ff = n / granularity, w = 1/k.
- SGD: embed lr n, unembed init and lr n^-1, shared lr 1; expert lr experts^(1/2) (W_down
  experts^(1/2) granularity^2 at init (granularity/n)^(1/2)); router lr experts^(1/2) granularity n^-1 from the score
  gradient <g, v_e - u> / S = 1/k on selected rows. `init_grads` rows re-derived too (CLT gradients, unembed n^-1/2).
- Adam: expert and router lr n^-1 (no experts factor: a sign step is full size whenever a row is selected); W_down lr
  granularity n^-1, capped at its init; eps rows are the init gradients (router
  experts^(-1/2) granularity^-1 n^(-1/2)).
- Muon: W_gate / W_up lr granularity^(-1/2) (eta sqrt(n) over ff coordinates), W_down granularity^(1/2), embed n^(1/2),
  unembed n^(-1/2), router granularity^(1/2) n^(-1/2).
- Batch / duration rows: routed eps carries the static experts^(-1/2) on the dense B, D powers; 1 - beta is B/D on
  every row.

Mixtral-style block (softmax over all N, top-k, renormalise, no shared expert): no golden exists for a softmax router,
so this is by rule reading only. `ROUTE_NORMALIZER` gives weight = -top whatever the scores' 1/N scale; the score
gradient's N/k cancels the softmax Jacobian's 1/N, and the centring identity sum_sel w_j (v_j - u) = 0 leaves the
unselected logits' gradient exactly zero, so the router keeps its k/N exposure. Unnormalised softmax weights (Qwen,
`norm_topk_prob=False`) go dense, correctly. A softmax-router golden shard would close this gap.

Frontend: softmax-then-top-k, the eps algebra (c s)/(c S + eps) -> eps / c, scale through mul / div, buffer-only
selection bias, the structural group-mask certificate, and the rejections of capacity, permuted orders, shared rows and
expert-choice routing all read right. k cannot unify with a dim of different growth (`builder.dim` keys on the per-build
size tuple). `torch_ops.route` matches the documented semantics.

Exposure: `sde.Exposure`, `effective_positions.routed` (E[1/M] = (1 - (1 - q)^P) / (P q)), `_exposure`,
`rebase_routes`, `executed_k` (never rounds), `SelectionTail`'s Chernoff region and its k = N shortcut, and
`selection_crossovers` read right.

Not a finding, but worth knowing: the SGD expert lr experts^(1/2) is the independent-terms reading (a member's change
is experts^(1/2) on the 1/experts of steps that select it; a coherent sum over P k / N >> 1 positions would give
experts^1). It is stated (`EXPOSURE_UNITS`, `BALANCED_EXPOSURE`) and `exposure_unit_errors` refuses a coherent trained
gradient along the exposure axes.
