# Embedding coefficients under a skewed id law (theory audit, origin/master ccc268bcd3)

**Verdict.** At a fixed vocabulary V the id law changes no exponent along width, depth or context. `UNIFORM_IDS` is not
needed for those exponents: the share bound c_t/U <= 1 holds deterministically, and the head row's share is >= 1/V > 0.
It is needed only where V grows. Batch and duration factors keep their exponents for rows hit many times within the
optimizer's memory. Rows below that threshold follow a different batch law under fixed-beta memory. Everything else
is a per-row O(1) constant, fixed by the law. Those constants are real (up to ~10x on eps, ~10^5 on SGD row steps).

## 1. What the engine reads from "uniform ids"

| Read | Where | What it reads |
|---|---|---|
| law definition | `param_geometry.py:56` `LOOKUP_ENCODINGS[ONE_HOT]` | share = -size, collision = -size, stated `(UNIFORM_IDS,)` |
| row-gradient share | `rulelang/vocabulary.py:60-67` `read_share` -> `primitives/linear.py:151` `PARAM_ACTIVATION` | max(1/V, 1/U) of one use's gradient, which sets `r.grad` and therefore SGD lr, Adam eps (`solve.py:3772`) and decay |
| premise attached | `primitives/linear.py:287` `own_stated` (every selecting lookup) | the reason it appears 175x in `tests/golden/derivation` |
| claim | `claims/linear.py:152-170` `LINEAR_LOOKUP_ROWS` | "typical row" bound c_t/U <= C max(1/V,1/U); its Lean identity already proves c_t/U <= 1 |
| precision K | `primitives/linear.py:916-928` `_row_gradient` | terms per row B*U/V (`precision.accumulation`) |
| first-step examples | `seeded.py:286` | examples per entry += share exponent |
| collisions | `overlap.py:81-95` `_collision`, `_lookup` | Gram P ~ max(pi, 1/rows), pi = 1/V |
| check | `validate.py:5824-5893` `uniform_ids` | collision test against the uniform null: refutes on any LM's declared data |
| rows a step reads | `param_geometry.py:343-371` `read_fan_in` | min(ids, uses), no law (an upper count). Read by calculus `_stored` (`calculus.py:3466`) |
| SDE exposure | `sde.py:48-71` `parameter_exposures` | only routed uses (`support_over`). A lookup gets `Exposure()` = 1 |
| SDE batch law | `sde.py:532-542` `sparse_batch_law` | lookup batch law refused in `compounding.py:339` and `precision/range.py:233`, but **not** in `parameterization.py:491`, which renders the dense law (inconsistent) |
| clocks | `sde.py:1116-1123` | betas, mean gradient and displacement at batch*a and tokens*a. a is the route's k/N (`primitives/route.py:818-825`, `BALANCED_EXPOSURE`) |
| constants | `step_constants.py:623,963-966,2062-2066`, `effective_positions.py:378-392` | **already read `DataLaw.tokens`** (Binomial(K, p_j) per column) |

The derivation's exponents read only the encoding law. The concrete law already exists (`DataLaw.tokens`) and feeds
only the first-step constants.

## 2. Theory under a declared law p (rows i = 1..V, p_1 >= ... >= p_V)

Setup: ids i.i.d. (`INDEPENDENT_TOKENS`); M = B*T uses per step under the mean loss; use gradient g_u. Write
mu_i = E[g | id=i] and S_i = E[g^2 | id=i] entrywise. The count c_i ~ Bin(M, p_i) and G_i = M^-1 sum_u 1[id_u=i] g_u. Then:

    E G_i = p_i mu_i,   Var G_i = (p_i S_i - p_i^2 mu_i^2) / M,   hit rate r_i = 1-(1-p_i)^M ~ min(1, M p_i).

So a row's exposure is the MoE analogue a_i = p_i: an expert sees B*k/N, a row sees M*p_i.

**Adam's v per row.** When the EMA spans many hits, n_i := W2 r_i >> 1 (W2 = 1/(1-beta2)), v_i -> E G_i^2 =
p_i^2 mu_i^2 + p_i (S_i - p_i mu_i^2)/M. In the noise regime (M p_i mu^2 << S), sqrt(v_i) ~ sqrt(p_i S_i / M).

**Per-row update.** m/sqrt(v) has noise RMS ~ sqrt((1-b1)/(1+b1)) and drift mu_i sqrt(M p_i / S_i). The step **size** is
p-free, which is why the engine's Adam lr for a table needs no share. The per-row **signal** scales as sqrt(p_i). A row is
rare when n_i <~ 1: each hit moves it by ~eta/sqrt(1-b2), so its mean drift per step is ~eta*M*p_i/sqrt(1-b2), linear in
B instead of the dense sqrt(B).

**Eps.** A row runs as Adam only if eps << sqrt(v_i). Across rows, sqrt(v_i) spans [sqrt(p_min S/M), ~p_1 |mu|], so one eps
must sit under the least-exposed trained row: eps ~ sqrt(p_min S / M). Along width this has the same exponent as uniform
(through S). Along batch it is M^-1/2; mean-dominated head rows only have larger v. The constant differs: a uniform-sized
eps is (V p_min)^-1/2 times too large for the tail. That is sqrt(ln V) ~ 3.4 at s = 1, V = 1.3e5. At the s = 1.26
measured in findings_log 2026-09-30 it is ~10.

**Decay** (AdamW, dense table gradients, every row decays every step). Noise-regime Adam has a p-free step mean-square,
so the equilibrium radius^2 ~ eta*kappa/(2 lambda) is the same for every row. "Decay the size of the update" holds row by
row. For a rare Adam row, radius^2 is proportional to r_i. For SGD, the row step is eta(p_i mu + sqrt(p_i S/M) xi), so one
lambda sized on the head over-decays row i by p_1/p_i (or the square root of that in the noise regime).

**Clocks.** Hits inside a moment's memory: W*M*p_i. On the horizon clock (slow and hybrid classes, 1-beta ~ M/D with D
in tokens, so W ~ D/M steps), this is W*M*p_i ~ D*p_i, which is B-invariant. So a row's regime is fixed along the
iso-horizon family. With fixed memory, W is fixed and n_i is proportional to B, so rows with n_i ~ 1 change
regime along a batch sweep. That is **the only exponent change at fixed V**. Duration: rows with D*p_i <~ 1 (expected hits
in the run) are never in the SDE limit (untrained, decay only).

**Per-row, not per-tensor.** Every quantity above is per row. One coefficient per tensor is exact iff each row's factor
relative to a reference row is the same at every size of the sweep, which holds iff the law is fixed and no row changes
regime. The per-tensor rule must name its reference row per field:
- **lr.** The engine's update norm for a lookup is the largest column (`ParamNorm` "columns"), so lr is sized on the
  head p_1. For Adam this is p-free. The claim, by contrast, says "typical row". The two agree only under uniform ids,
  a latent inconsistency.
- **eps.** Sized on the tail, p_min over trained rows.
- **decay.** p-free for Adam; the head row for SGD.

The honest statement: each row's effective rule differs from the tensor's by a factor set by the id law alone. Transfer
holds row by row while that law is fixed and every trained row stays in the dense-memory regime.

**Axes.** Width and depth: none, because p does not depend on n or L. Context T: none at fixed V (max(p_i, 1/T) -> p_i,
exponent 0, as max(1/V, 1/T) is). Batch: the dense rows keep their exponents; the rare-row regime and the distinct rows a
step reads (~M uniform until V ln V; ~M^(1/s) for Zipf s>1; ~M/ln M at s=1) change. The latter matters only to
rank-reading transforms (Muon) while rows read < n. Duration: rows crossing D p_i ~ 1. **Vocabulary** (V growing, e.g.
`model_zoo.lookup_mlp(vocab_grows=True)`) changes the exponents. With H_{V,s} = sum_{i<=V} i^-s:

| law | head p_1 | tail p_V | collision sum p^2 |
|---|---|---|---|
| uniform | V^-1 | V^-1 | V^-1 |
| Zipf s>1 | 1 | V^-s | 1 |
| Zipf s=1 | 1/ln V | 1/(V ln V) | 1/ln^2 V |
| Zipf 1/2<s<1 | V^(s-1) | V^-1 | V^(2s-2) |

For example, SGD with V proportional to width takes lr ~ V from the uniform share. Under Zipf s>=1 that makes the head
row's step grow like V (up to a log factor): an unsafe exponent.

## 3. General mechanism: a declared per-index exposure law

One concept, `IndexLaw`, replaces three ad-hoc laws: `LookupLaw.share/collision` (`UNIFORM_IDS`), the route's uniform k/N
(`BALANCED_EXPOSURE`), and computed ids' 1/rows (`WINDOW_IDS`/`SPREAD_IDS`).
- **What it carries.** Per index input: `head`, `tail` and `collision`, each an exponent plus a base constant, and
  `distinct(m)` at the base.
- **Instances.** `Fixed(probs)` applies when the indexed size has no axes: every exponent is ONE and the constants come
  from `DataLaw.tokens`. Then `Uniform`, `Zipf(s)` (the closed forms above, logs stated), and `Balanced(k/N)` (a route).
- **Derived, not declared.** Position index: injective. A hash or route that is a map of the tokens: the pushforward of
  the token law (`torch_ops.id_reads` already pushes `token_probs` through maps, `step_constants.py:956`; DeepSeek-V4 hash
  routing, `docs/research/frontier_deepseek_v4.md:240`).

Rule changes:
- `read_share` reads `head` (consistent with the largest-column norm).
- `PARAM_ACTIVATION` gains the tail share, landing in the existing `ParamResult.eps_gradient` (`solve.py:312,3772`) so
  eps is sized on the tail.
- `sde.parameter_exposures` gives lookup-only parameters `Exposure(tail)`, the same field routes fill.
- `sparse_batch_law`'s refusal becomes a checked premise, and parameterize, compounding and range agree.
- `seeded`, `overlap` and precision K read `head` and `collision`.

**User declares:** nothing new at fixed V (default `Fixed`); optionally `DataLaw.tokens` (already in the API) for
constants and premise checks; for a V-growing sweep the growth class is required (no silent uniform default).

**Stated:** `FIXED_ID_LAW` (one tokenizer and data mix at every size; checkable: the swept builds' declared data share
one law); `ROW_MEMORY` (every trained row has W2*M*p >> 1 and D*p >> 1; computed from `DataLaw.tokens` at the base and
swept B); `ZIPF_LAW(s)` only when declared.

The fixed-V case needs no new Lean: `LINEAR_LOOKUP_ROWS` already proves c_t/U <= 1 and >= 1/U on read rows.

## 4. Literature (`docs/papers/`, source anchors)

- **TP5** treats vocab as a "finite" dimension (`tp5.md:26`, TP5.tex:420), embedding fan-in = vocabsize (TP5.tex:1136);
  **CompleteP**: one-hot input, so init independent of input dimension ([main:159], `completep.md:44`). Neither states
  any frequency dependence.
- **u-muP** replaces muP's constant embedding lr by 1/sqrt(fan_out), empirically: "We offer no theoretical
  justification for our rule" ([s4:203], `u_mup.md:11,154`). At fixed V a frequency law cannot produce a width exponent
  (section 2), so Zipf does not explain that rule.
- **Adam-mini**: the embed and output Hessian is near-block-diagonal with one block per token ([M:626],
  `adam_mini.md:39,165`). This is the per-row structure of section 2, found empirically.
- **DeepSeek-V4.1-Flash** gives Engram tables, token embeddings and the head Nesterov plus alternating row/column L2
  normalisation, with a near-zero-row mask relative to the mean row norm ([377-380, 398-415], `deepseek_v41_flash.md:33-38`).
  A row-normalised step removes p_i from the row step size by construction; only hit/no-hit remains.
- **mu-nit**: token frequency correlates value tokens (munit TeX:262, `munit.md:155`): attention, not the lr.
- **Not found.** Grepping docs/papers and the reference TeX for Zipf/frequency finds no rule tying embedding lr, eps or
  decay to frequency skew in muP, CompleteP, Complete(d)P, u-muP, mu-nit, HyperP or Scion.

## 5. Release impact

The release models all have a fixed vocabulary and are width/depth sweeps. Their embedding exponents are exactly those
derived, for **any** fixed id law. Only O(1) per-row constants depend on it, and the user's tuned base constants absorb
them because the law is fixed. Precisely:
1. Width, depth and context exponents hold under FIXED_ID_LAW. The uniform premise is unnecessary there, and
   `validate.uniform_ids` would wrongly report it refuted on real text.
2. Batch and duration factors hold for rows under ROW_MEMORY. Rare rows under fixed-beta memory follow a B^1 law; they
   are a stated exclusion, not a coefficient error.
3. Not a coefficient issue but real: precision under-counts the head row's K by V*p_1 (~V/ln V ~ 1e4), which biases
   `breaks`. And parameterize renders a lookup's dense batch law that compounding and range refuse.
4. An exponent error exists only for vocab-growing sweeps (e.g. SGD lr ~ V), outside the release.
