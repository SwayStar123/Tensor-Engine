F200-T38 | NEGATIVE | 8 of DeepSeek-V4.1's 12 unit-gauge refusals (every `mix`) are derived and numpy-checked; 4 (`keymask` top-k, `attend` with shared key-values) are a different, underived dependence

# F200-T38: init second moments along fixed axes (todo O20)

Master bbf02df, verified core built, torch 2.16 CPU. No engine, test or doc edits. Nothing here is fitted: values are
closed form or Gauss-Hermite quadrature; the simulation only tests them.

## The refusals (reproduced)

`tests/known_misses.py` has no 'unit gauge refusals' group at master (todo O20 cites one). Reproduced directly:
trace `experiments.models.frontier.REPLICAS["deepseek_v41"]`, `derive_for(graph, ADAM)`,
`parameterize(d, ADAM, PRESETS["unit"].gauge)`, `traced.engine_model(defaults, rules, d, seq_len=64)`. It raises in
`GraphModel.predicted_rms` (`torch_model.py:364`) from `GraphModel.unpredicted` (`torch_model.py:309`), text built at
`provenance.py:980`. Full list: `refusals_deepseek_v41.log`. 12 ops, 3 classes:

| class | ops | refusal |
|---|---|---|
| 1 stream mix | mix, mix_2, mix_3, mix_4, mix_6, mix_7 | "reads the entries of <stream> along f4 as uncorrelated ... read 'embed.weight' at more than one coordinate" |
| 2 indexer head | mix_1, mix_5 | "reads the entries of relu along f2 as uncorrelated" (heads share the key) |
| 3 operand dependence | keymask_2, keymask_5, matmul_3, matmul_7 (attend) | "reads A and B as independent ... both read <kv weights> at the same coordinates" |

With `unpredicted` emptied, the next refusal is `laws._even` (`defn/laws.py:688`) on `mix`: the gate's entries have
a mean, which the CLT read does not take. Claim A below is the rule for exactly that read.

## Derivations

K = the fixed axis size (4 streams; H index heads). S_jk = E[X_jd X_kd] is the stream's second-moment matrix along
the fixed axis, the same at each coordinate d of the growing axis.

**Premise P (exact, not a limit).** A coefficient computed as g(W u), u = rms_norm of the flattened stream, W a
fresh Gaussian map: given the stream, W u ~ N(0, sigma_W^2 |u|^2 I) and |u|^2 is fixed by the norm, so the
coefficient's law does not depend on the stream and it is independent of it. Other init laws make it a CLT
statement (to be stated, `init_law`).

**A. `mix` over fixed streams.** y_d = sum_k a_k X_kd, a under P:

    E y^2 = sum_jk E[a_j a_k] S_jk = tr(E[a a^T] S)

For DeepSeek a_k = sigmoid(alpha z_k + base_k) + 1e-6, z_k iid N(0, tau^2), tau^2 = sigma_fn^2 * (K n):
E[a_j a_k] = m1_j m1_k (j != k), m2_k (j = k), m1 and m2 one-dimensional Gauss-Hermite integrals. Exact copies
(S = E x^2 11^T): E y^2 = E[(sum_k a_k)^2] E x^2, todo O20's copy rule with its constant. The refused reading
(sum_k E a_k^2 S_kk) is low by ~K.

**B. `hyper_residual` carries S.** X'_k = sum_j M_jk X_j + c_k F, M and c under P, F the branch output through a
fresh zero-mean map (E[X_j F] = 0 exactly):

    S' = E[M^T S M] + E[c c^T] E F^2

E[M_ja M_kb] is the mixing's own law (`sinkhorn_moments.py` for the Sinkhorn mixing; not re-derived here), E[c c^T]
as in A. c's nonzero mean makes S' off-diagonal even from independent streams: this is why "a copy rule alone
unblocks nothing". A then reads S' at the next block: the recursion closes over depth.

**C. Indexer head.** I = sum_h w_h relu(s_h), s_h = q_h . k / sqrt(d), q_h and k rms-normed, w = W x with W fresh,
zero-mean, rows independent. Given x, E[w_h w_h'] = 0 for h != h' and W is independent of the scores, so only the
diagonal survives; s_h is symmetric with E s_h^2 = 1 exactly (|q| = |k| = sqrt(d), direction uniform), so
E relu(s)^2 = 1/2 at every d:

    E I^2 = (1/2) sum_h E w_h^2

Closed form, no Gaussian limit. The shared key never enters (the heads' relu entries are uncorrelated anyway: the
key's direction is uniform given either query); the refusal is conservative here.

## Claim statement (proposed, `tensor_engine/claims/`)

MIX_FIXED_SECOND: for y = sum_k a_k X_k over a fixed axis with a independent of X (P) and X of second-moment matrix
S along it, E y^2 = tr(E[a a^T] S). HYPER_FIXED_SECOND: S' = E[M^T S M] + E[c c^T] E F^2 under P and E[X F] = 0.
C is MIX_FIXED_SECOND with S diagonal 1/2 after E[a a^T] is diagonal (zero-mean independent weights).

## Numpy check

`python fleet/T38/check_fixed_axis_moments.py` (numpy only, ~1 min, exit 0). 10 claims within 5 SE (worst z 1.8), 8
negative controls rejected (z 44 .. 426): the refused uncorrelated reading (A, B), S's diagonal only, the write's
mean dropped (B), relu centred (C), and C's premise broken (weights with a shared mean). Not checked: the engine's
own Sinkhorn mixing (B uses a row-softmax stand-in and simulates its moments), non-Gaussian init laws.

## Code location and the refusal replaced

- Carrier: `defn/laws.Law` gains the fixed-axis second-moment matrix (reuse `along.Along`, as O20's route says;
  `step_constants` already carries it for first steps). `laws._even` (`defn/laws.py:685`) stops refusing a read
  whose mean and fixed-axis covariance the law carries.
- A, C: `Mix.predict` / `Mix.dependence` (`primitives/mix.py:327`) declare the stream axis as read through `Along`
  rather than `uncorrelated`; `GraphModel._dependent` (`torch_model.py:290`) then drops those records, as it does
  for `law_mean`. Replaces refusals of class 1 and 2 (8 ops).
- B: `HyperResidual` (`primitives/hyper_residual.py:260`, no `predict` override today) emits S'.

## Not done (why NEGATIVE)

- Class 3 stays refused. `attend` with values = keys and `keymask` top-k with a selector sharing the scores' keys
  are operand dependences, not a missing fixed-axis moment. Size estimate only (not derived, not checked): by
  Stein, E[p_s v_s] has a component along the query of relative mean-square order 1/head_dim, an O(1) constant at
  fixed head_dim = 16. So DeepSeek stays refused by the unit gauge after A-C.
- Nothing implemented in the engine (task rule: no engine edits); the claims are not in Lean.
- Only deepseek_v41 was reproduced (one trace + derive takes ~7 min here); deepseek_v4 not run.
