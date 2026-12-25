# F200-X01: spelling invariance

Master bbf02df, verified core built. 26 families (the 15 asked, plus eps-floored norms, ReLU, fixed-class softmax,
multi-head attention, traced MSE and second rounds), 223 spellings, each derived for Adam and SGD from two width
pairs, (8, 16) and (16, 32). Every spelling is checked numerically equal to its family's first (same state dict,
relative difference below 1e-6).

Run: `python harness.py [family ...]` then `python compare.py -v` (from this directory). `out/<family>.json` holds
every table or refusal; `compare.txt` is the comparison.

## Result

- 125 spellings answered, 98 refused. The two width pairs agree everywhere.
- 24 families: every answered table equal.
- 1 finding (one root cause, three spellings), in the attention families.
- Not a finding: a width-dependent constant moved between operands (`(q/√n) @ kᵀ`, `q @ (k/√n)ᵀ`,
  `(q n^-¼) @ (k n^-¼)ᵀ`, `(q @ kᵀ)/√n`) changes the printed rows of `wq` / `wk`, but the constant becomes that
  linear's `factor` and the rows are the same trained function under the abc-symmetry (multiplier × init,
  multiplier × lr, eps / multiplier, lr × wd for Adam; multiplier² × lr for SGD all agree). Checked by hand.

## Finding 1: an unplaced read silently sizes Adam eps at the training gradient, not the onset minimum

Adam only (SGD tables equal). `wq`, `wk`: eps `n^(-5/4)` in the canonical spelling, `n^(-3/4)` in the others; init,
lr, wd identical.

```python
h = F.linear(x, w_in); q, k, v = F.linear(h, wq), F.linear(h, wk), F.linear(h, wv)
s = q @ k.transpose(-1, -2) / math.sqrt(n)
out = F.linear(F.softmax(s, -1) @ v, w_out)                                   # eps(wq) = n^(-5/4)
# each of these, alone, gives eps(wq) = eps(wk) = n^(-3/4):
s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) / math.sqrt(n)                  # mul + feature_reduce, no contract
F.softmax(s - s.mean(-1, keepdim=True), -1)                                   # a shift the softmax ignores
(F.softmax(s, -1).unsqueeze(-1) * v.unsqueeze(1)).sum(2)                      # value read as mul + position sum
```

Cause. Both spellings read the same gradients (`n^(-3/4)` trained, `n^(-5/4)` at init and at onset steps 1-2), and
the canonical one sizes eps at their minimum. In the others the parameter is `unproven` with `proven_grad=None`:

- `tensor_engine/solve.py:4133-4134` appends a `None` reading for an unproven parameter;
- `tensor_engine/solve.py:4193-4194` turns any `None` reading into "no size derived" (`sizes[name] = None`);
- `tensor_engine/calculus.py:3619` (called at `:3639`) then defaults eps to `r.grad`, the training gradient: the
  largest reading, although `solve.py:4126` says "an extra reading only lowers eps".

The rule is neither refused nor marked: `Rule.refused == ()`, `Derivation.issues == []`, and the canonical
spelling's `eps below the trained gradient` premise is absent. An eps a factor n^(1/2) too large damps the first
steps (`EPS_DAMPED_ONSET` territory) without saying so.

General fix (either, not spelling-specific):

1. In `eps_readings`, a `None` lower-bound reading must not discard the others: size eps at the minimum of the
   derived readings and keep `upper=True` (state it), or refuse the eps coefficient (`Rule.refused`) when no size
   is derived. Never fall through to the training gradient in `_stored`.
2. Independently, the read analysis should place these reads: a softmax row shift, and `mul` + reduce over the
   contracted dim, are the reads `contract` / `attend` already prove.

## Refusals (fine, listed for coverage)

Common reasons: `mm` / `bmm` / `tensordot` / `multi_dot` / `baddbmm` lowering, `W @ h` with the parameter on the
left, parameter-parameter products, `erf` / `log_softmax` / `logsumexp` with no scalar law, `sqrt` / `rsqrt`
without an eps floor, `squeeze` layouts, `one_hot`, data-dependent gathers, a softmax over a growing feature dim,
every in-module cross-entropy and MSE (declared objectives answer). Three are harness errors, not engine refusals
(`nn.GELU()`, `nn.Softmax()`, `nn.CrossEntropyLoss()` built inside `forward`). `torch.cat(h.split(...))` and
`h.chunk(2)` fail with a raw `TypeError: 'Node' object is not iterable` (fx, not a `FrontendError`).

## Not done

No training run checks which eps is right; the finding is the inconsistency and the silent fallback. Refused
spellings were not rewritten until answered, so coverage of GELU (2 answered), embedding (3) and cross-entropy
(declared only) is thin.
