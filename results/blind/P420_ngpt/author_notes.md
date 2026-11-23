# P420 ngpt: author notes (not shown to blind agents)

## Status: partially refused; frozen answer = the zoo graph

`tensor_engine.trace` accepts the plain-torch nGPT in `model.py` (the trace itself succeeds), but the derivation on the
traced graph is refused. The engine models nGPT's normalised stream only as the zoo graph's `Graph.residual(...,
normalized=<step>)` primitive, which no plain-torch form maps to. The frozen answer (`engine/table.txt`) is therefore
`model_zoo.models.deep_transformer(stream="normalized", logit_scale=True, scale_heads=False)` derived under
`PRESETS["ngpt"]` (Adam everywhere, matrices on per-row spheres with raw steps, multiplier-free gauge). `engine/zoo/`
holds the same answer. Every run also writes the refusals below.

### Refusal 1: model.py as written (`engine/trace_refusal.txt`)

The trace reads `h + alpha * (ALPHA_INIT / ALPHA_SCALE) * (Norm(branch) - h)` as an ordinary additive residual `add`
whose branch is `mul(alpha, sub(branch, h))`, then a norm on the stream. `alpha` is a constant-initialised gain, so its
init exponent is pinned at 0 and the L summed branches cannot stay within the stream at init. `derive_for` raises:

    tensor_engine.solve.Infeasible: [depth] no stable parameterization exists: every case of the stability and
    desiderata constraints is infeasible; conflicting rows: term of F[rms_norm_3]; term of F[sub]; term of F[mul_6];
    branches of add summed over depth stay within the stream's scale at init, under the pinned values of
    sigma[blocks.0.alpha_attn]

Smallest reproduction: `model.py`, `trace(lambda width, depth: Model(width=width, depth=depth), example, None,
{"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})`, then `derive_for(traced.graph, PRESETS["ngpt"].optimizer)`.
The per-block renormalisation, which is what bounds the stream in nGPT, is not used by the solver's depth-sum row
(the traced graph has no normalised-residual op). The engine would need either a frontend pattern
`Norm(h + a (b - h))` -> `Graph.residual(normalized=...)` or a depth bound that reads a stream norm.

### Refusal 2: the torch.lerp form (`variant_lerp.py`, `engine/variant_lerp.txt`)

`Norm(torch.lerp(h, Norm(branch), alpha))` with a plain learned `alpha` (no reparameterisation):

    tensor_engine.errors.FrontendError: no residual add found in stacks ['blocks']

With attention written by einsum, this form first crashes in the frontend's einsum lowering (its fake-tensor run fails
on `torch.lerp` with symbolic shapes: `FrontendError: einsum lowering reads its operands' shapes ... from a
fake-tensor run, which failed: ... SymIntArrayRef expected to contain only concrete integers ...` while executing
`%lerp`). That is a frontend robustness bug independent of nGPT; `variant_lerp.py` now uses matmul attention.

## model.py <-> zoo graph (op for op)

| model.py | zoo op / param |
|---|---|
| `embed` (nn.Embedding) | `embed` (linear of one-hot tokens, `d_model x vocab`) |
| `unit_rms(embed(idx))` | `embed_norm` (RMS, no gain, eps 1e-12) -> `stream` |
| `q`, `k`, `v` (`width x width`, viewed `HEADS x head_dim`) | `W_q`, `W_k`, `W_v` (`heads x head_dim x d_model`, heads fixed) |
| `unit_rms(q) * s_q_eff`, same for k | `q_norm`, `k_norm` (RMS over head_dim, gain over head_dim) |
| `einsum(q, k) * SCORE_SCALE`, softmax over keys (no mask) | `scores` (contract, derived factor), `probs`, `attn` |
| reshape, `o` | `merge`, `W_o` |
| `unit_rms(o(...))` | `res_attn_norm` (RMS, no gain) |
| `unit_rms(h + alpha_attn_eff * (branch - h))` | `res_attn` (normalised residual, step `step_attn`, factor 1, RMS eps 1e-12) |
| `up`, gelu, `down`, `unit_rms` | `W_up` (`d_ff = 4 width`), `act` (gelu), `W_down`, `res_mlp_norm` |
| `unit_rms(h + alpha_mlp_eff * (branch - h))` | `res_mlp` (step `step_mlp`) |
| `head(h) * s_z_eff` (no final norm) | `unembed`, `logit_scale` (gain over vocab) |

`*_eff = param * (X_INIT / X_SCALE)`: the reparameterisation adds a constant multiplier the zoo graph does not have.
Under the engine's multiplier-free gauge every multiplier exponent is 0, so `X_INIT / X_SCALE` is size-independent and
the zoo param's init exponent is the exponent of the stored init `X_SCALE`, hence of `X_INIT` too. Names:
`engine/names.json`.

Differences from the paper's nGPT (all from following the zoo graph, which is the only form the engine supports):
RMS-normalised stream and q/k (unit RMS, not unit L2: the sqrt(d) factors nGPT puts in s_qk / s_u / s_v / sqrt(d_k)
are absorbed), separate q and k gains of size head_dim shared over heads (nGPT: one s_qk), a GELU MLP with no s_u /
s_v, a normalised embedding output instead of normalised embedding rows only, non-causal attention, no RoPE. The
engine's sphere keeps each row at its **init** norm (`EngineOptimizer`, `state["radius"]`), not at unit norm; case.md
states the init-norm retraction, so the matrices' init std is a real coefficient (it is the radius).

## Expected answer in case.md terms (engine table, fixed heads; n = width, L = depth)

Matrices (no wd: "n/a"): `embed` init 1, lr 1, eps n^-1; `q`, `k` init n^-1/2, lr n^-1, eps L^-1 n^-3/2; `v`, `o`,
`up`, `down` init n^-1/2, lr n^-1, eps L^-1 n^-1; `head` init n^-1, lr n^-1, eps 1.
Vectors (init "const"): `s_q`, `s_k` lr 1, eps L^-1 n^-3/2, wd 1; `alpha_attn`, `alpha_mlp` lr L^-1, eps n^-1, wd L;
`s_z` lr 1, eps n^-1/2, wd 1.
Knobs: `SCORE_SCALE` = engine factor `scores` n^-1 (depth 0); `ALPHA_INIT`, `ALPHA_SCALE` both L^-1 (width 0);
`SQK_*`, `SZ_*` all 0.

Gauge family to allow when comparing: for each reparameterised vector Adam is invariant under moving size between
`X_SCALE` and the multiplier `X_INIT / X_SCALE`. Invariants: e(X_INIT) (the effective init), e(lr) - e(X_SCALE),
e(eps) - e(X_INIT) + e(X_SCALE), e(lr) + e(wd). The engine's member keeps the multiplier fixed. The embedding is
followed by a norm, so its init/lr pair is also only fixed up to a common factor.

## Lint (zoo graph, `engine/lint.txt`)

`[gauge]` q_norm / k_norm trade a factor c (so `SQK_*` / `s_q`, `s_k` have a degenerate direction); `[vanishing]` the
head-specific part of the scores read at n^-1/2 at init (fixed heads, growing head dim); liveness unchecked (lint of a
bare graph has no sizes).

## Things that look suspicious (not fixed)

- `freeze.py` writes `derivation.undetermined` with `getattr`, but it is a method (`DesiderataReport.undetermined`):
  the pipeline's `undetermined.txt` would hold a bound-method repr (310 KB), not the undetermined list. This case's
  `write` calls it; it is empty here.
- The traced nGPT is refused rather than recognised (refusal 1): a user writing nGPT in plain torch gets an
  infeasibility, not the normalised-stream rules the engine has for the hand-built graph.
