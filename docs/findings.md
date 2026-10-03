# Findings

Results the engine or its validation produced that go beyond reproducing published
rules. Newest first. Each entry says what is established and what is not.

## Current beliefs (summary; updated 2026-10-01, after the audit and hardening)

The dated log below is the record; this section is what is currently believed, and how firmly.
**Note on scale:** experiments before commit dc7c72e (2026-10-01) ran with embeddings at RMS
1/sqrt(V) (an executor bug, now fixed). Results marked *pre-fix* need a rerun before they are relied on.

**Established** (formal proof, conformance tests, or several seeds):
- **Engine exponents conform to the real computation.**
  - MLP: within 0.15 over 16x width for Adam / SGD / Muon.
  - Modern transformer: width and depth (CompleteP alpha = 1).
  - Attention sequence-length gradients (after the audit's fix).
  - Tests: `tests/test_conformance.py`.
- **The rules compute from proved claims.** About 150 Lean theorems, no sorry; LP certificates
  for derivations; Lean-vs-torch differential tests (`docs/formalization.md`). Not yet proved: that
  `rules.py` applies the right claim with the right arguments (rule-level verification, in progress).
- **Batch and duration exponents follow the optimizer calculus** (e, p from each transform). The
  D exponent of 1/2 is under question (see Open).
- **Duration-free lr-free training** (`EngineOptimizer(lr_free=True, anytime=True)`; hardened eval:
  shipped optimizer, honest detector, cosine tuned per length to 10% and to 0, r on validation):
  - it matches per-length tuned cosine up to 2000 steps (gaps -0.004 to +0.006, 2 seeds at 512);
  - it **trails by ~0.008-0.015 at 8000 steps**, and the gap grows with length (2026-10-03, 3 seeds at 128: +0.016 +- 0.005
    with the derived switch at step 140, +0.013 with the switch at 175; the switch time is not what sets the gap).
  - Theory (noisy quadratic, power-law spectrum): the gap stays bounded only if the decay exponent
    equals gamma, the horizon exponent of the tuned peak lr. gamma is a landscape quantity
    (~0.36 estimated vs the engine's 1/2). **Tested and falsified for alpha = 1/3** (alpha = 1/2 is near-best;
    the best alpha drifts down with T); gamma itself is being measured.

**Single seed and/or pre-fix (likely, not established):**
- nGPT-preset results: per-row spheres normalised W_o (and, without stream ops, embeddings / W_down) along
  the wrong axis until the stream side was derived from graph structure (commit after 62f68a3).
- Per-group lr constants (~0.05 nats, transfer across width); HyperP best of the geometry presets;
  nGPT stream hurts at this scale.
- Calculus-derived lr transfer (Adam / Muon / Shampoo / Lion); SOAP's drift explained by the
  measured spread.
- Schedule-free on the sphere: averaging cannot replace annealing.
- Curvature feedback; confinement schedule; angular-rate statistics (the kappa values were also
  confounded by sphere curvature, now corrected).
- Depth coherence magnitudes (own updates coherent; propagated changes incoherent).
- "Near-zero embedding init is an lr schedule in disguise": likely tied to the pre-fix embedding
  scale.

**Retracted or superseded:** depth dilution K; the confinement detector firing at step 250; the
extrapolated-baseline anytime claims; "edge of coherence" exactness; the old SDE "injected noise held
fixed" reading of anytime (the injected noise grows ~ log t, proved).

**Open:**
- The duration exponent (gamma) as a measured input.
- Parameter gradients summing over positions (unmodelled; overlaps the batch eps rule).
- Alignment derived from the graph (TP bookkeeping, in progress).
- Rule-level verification and the Master Theorem (in progress).
- Cross-architecture (2026-10-02, 3 seeds): anytime beats Prodigy / AdamG everywhere; within 0.01-0.04 of the best
  tuned baseline on ViT / ResNet; trails by ~0.21 on LoRA (frozen base derived as trained is the suspect; frozen
  parameters are now derived as such, rerun pending).
- Rerun of the key pre-fix results with 3 seeds.


## 2026-10-03 — Frontier architectures (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3): general primitives, derived rules vs published, coordinate checks

Branch `frontier-arch`. Research notes with citations: `docs/research/frontier_deepseek_v4.md`,
`frontier_deepseek_v41_flash.md`, `frontier_kimi_k3.md`. Before this, CSA/HCA and the lightning indexer were checked
against the papers. They are trained during pretraining, not added in post-training:
- V4 §4.2.2: dense warm-up for 1T tokens, then sparse attention for the rest of the 32-33T;
- V4.1 §4: "Sparse attention is trained from scratch ... without any dense attention warmup".

**What was added (each mechanism a general primitive or transform; no architecture, role or optimizer named outside
its own module; 6 new claim areas, every claim proved in Lean, no sorry):**

| area | primitives / transforms | covers |
|---|---|---|
| Routing | `grouped` (stacked independent matrices: `Param.group_dims`, per-member Muon / sphere), `route` (top-k routing, normalised weights, scale, non-gradient selection bias), router activations `softplus`, `sqrt_softplus` | MoE (DeepSeekMoE, LatentMoE), grouped output projections, per-head Muon |
| StreamMix | `mix` (data-dependent weighted sum over a dim, also over score pairs), `sinkhorn`, `hyper_residual` (multi-stream residual update); `expand` executed; frontend copies | mHC / hyper-connections, the indexer's head sum, stream collapse |
| Recurrence | `delta_rule` (gated delta-rule scan; erase off = gated linear attention), `shortconv`, activation `bounded_decay` | KDA, DeltaNet, Gated DeltaNet, GLA, RetNet, Mamba-2-style gates |
| Compression | `pool` (block softmax pooling, overlap, positional bias), `keymask` (window / block causality / top-k by a selector, plus an `objective` for the selector), `sink_softmax`, `stop_gradient`; keys inherited by softmax / attend (`Primitive.visible_keys`); concatenation along keys | CSA, HCA, CSA2, DSA's indexer, sliding windows, attention sinks |
| DepthMix | `depth_stack`, `depth_push`, `depth_read` (`Primitive.keeps_history`); gradients of a tensor read by every block summed over blocks (`solve._repeated_reads`) | Block Attention Residuals; cross-layer KV reuse (V4.1's decoder), DiT conditioning |
| UpdateNorms | `UnitRMS(inner, gamma)` (update-RMS matching), `Balanced` (Sinkhorn-balanced update), `ScoreClip` (QK-Clip; scores and their scaling parameters found from graph structure via `Primitive.bilinear_score` / `homogeneous`); presets `MOONLIGHT`, `DEEPSEEK_V41` as data | Moonlight / Kimi / DeepSeek Muon, V4.1's embedding / head update, MuonClip |

General extension points added:
- `Primitive.traced` / `trace`: the frontend autowraps torch-level functions, so plain `nn.Module`s that call them
  trace.
- `Primitive.conformance_case`: `tests/test_conformance.py` measures every new primitive automatically.
- Attainment entries supplied by each area.
- `Primitive.copy_axes`, `deferred_inputs`, `visible_keys`, `keeps_history`, `bilinear_score`, `homogeneous`.

Replicas (`experiments/models/deepseek.py`, `kimi.py`; registry `frontier.py`):
- The kept and omitted features are listed in each module docstring. Omitted: RoPE, the SwiGLU clamp, hash routing,
  MTP, Engram and single-pass mHC.
- All four replicas (K3 with AttnRes, and with a plain residual for comparison) trace along width, depth and experts.
  They derive with no issues under Adam, Muon, HyperP and the published optimizer assignments
  (`tests/test_frontier_replicas.py`; tables from `python -m experiments.frontier_rules`).

**Engine fix found while deriving the replicas:** under Muon the stream gradients and every ε grew ∝ N (number of
experts).
- Cause: a linear map's grown-part backward over a routed output kept the whole-matrix spectral bound for Muon's flat
  structure.
- A k-of-N sparse gradient overlaps the spread singular directions only by (k/N)^1/2, so that bound overcounts by
  (N/k)^1/2. It now sums the active blocks, as for the other structures (`primitives/linear.py`).
- Adam and Muon now agree along experts. Regression test: `test_muon_gradients_do_not_grow_with_the_experts`.

**Derived rules vs the published ones** (references; mismatches explained, nothing tuned). n = width, L = depth,
N = experts:
- **Update-RMS-matched Muon does not transfer across width on its own** (calculus finding).
  - γ·sqrt(max(n,m))·NS(M), as in Moonlight / Kimi K2-K3 (γ = 0.2) and DeepSeek-V4 / V4.1 (γ = 0.18), is Muon's lr
    rescaled per shape. The engine's maximal-update lr is therefore Muon's × max(fan)^-1/2: hidden matrices
    n^-1/2, readouts n^-1, inputs 1.
  - The published recipes use one width-independent lr shared with AdamW.
  - DeepSeek's two sizes give a check: their lr ratio Pro/Flash (2.0e-4 / 2.7e-4 = 0.741) matches
    sqrt(4096/7168) = 0.756. This is confounded with depth (61 vs 43 layers) and batch, so it is suggestive only.
- **mHC carries no depth factor in DeepSeek; the engine derives one.**
  - With the code's plain adds, the engine moves L^-1 into the branch out-projections (init and lr), as CompleteP's
    α = 1.
  - L^-1/2 goes into the Sinkhorn mixing's gate α_res and its static bias (init and lr). Reason: the mixing's change
    acts only on the streams' deviation from their mean, which is summed over depth (exact claim
    `hyper_stream_deviation`).
  - The coefficient projection `hc_fn` (n·d → 24) is readout-like: init and lr ∝ 1/n.
  - DeepSeek uses a constant α = 0.01 and one lr. The engine predicts mixing updates growing like L^1/2 there. This is
    not measured beyond 8 blocks.
- **MoE.**
  - Each expert's data exposure k/N enters through the route's sparse values gradient, with no rule of its own. Expert
    Adam ε ∝ (k/N)^1/2 along experts; the shared expert's ε does not depend on N.
  - Expert lr and init do not depend on N; the router is readout-like (n^-1).
  - Normalised top-k routing shrinks the routed output as k^-1/2 at init (claim `route_forward`).
    - HyperP's √k SqrtGate fixes this.
    - DeepSeek's route_scale (1.5 Flash, 2.5 Pro) is a constant of comparable size at k = 6 (√6 = 2.45).
    - K3's RMSNorm on the routed sum removes it.
- **Compressed attention.**
  - The KV, compressor and indexer projections map the width into a fixed head size (512 / 128 in the real models).
    They are readout-like: init n^-1, lr n^-1 (Adam) or n^-1/2 (Muon).
  - The indexer's head-sum scale with a free multiplier comes out as 1/H (aligned in training); DeepSeek uses
    (H·hd)^-1/2.
  - The sink and the positional bias are vectors.
- **KDA** gets softmax attention's rules for its projections. The engine derives the keys' normalisation:
  β‖k‖² = O(1) is needed for the erasure to contract, and a free key multiplier comes out as dk^-1/2, the
  L2-normalisation scale.
- **Block AttnRes.**
  - No depth factor in any lr or init under either depth-alignment assumption, because reads are convex combinations
    (claim `depthmix_convex_bound`). This agrees with K3, which has no depth multiplier.
  - The only depth dependence is ε ∝ L^-1 at block parameters and pseudo-queries.
  - The plain-residual K3 variant gets the usual L^-1 out-projections.
- **Cross-layer reuse (V4.1 decoder KV, DiT conditioning).** A tensor read by every block now gets its gradient summed
  over the blocks: L^-1/2 at init, L^0 at α = 1 under coherence.
  - Measured along depth: -0.36 to -0.46, against the old engine value of -1.0 and the new -0.5.
  - Measured values sit 0.1-0.15 above the engine: a finite-L approach. The engine value is the conservative bound.
- **QK-Clip.** Under engine-derived rules it binds by at most a constant (no exponent changes). Under SP with Muon at
  a fixed lr, scores grow as n^1/2 and the clip becomes the score multiplier n^-1/2, i.e. muP's 1/head_dim
  (`test_clip_under_engine_rules_binds_by_a_constant_and_is_the_score_multiplier_otherwise`).
- **DeepSeek-V4.1's Sinkhorn-balanced update.** Entries O(1), no ε, a sign outer product on a rank-one gradient
  (claim). With positions ~ width it is diluted like Adam's sign on hidden matrices, but not on a matrix with a fixed
  fan: there the readout keeps n^-1 where Adam drops to n^-1/2. The `DEEPSEEK_V41` assignment conforms within 0.3 on
  the reference transformer along width.

**Primitive conformance** (`tests/test_conformance.py::test_primitive_case`; every case passes, with its explained
deviations listed in the primitive):
- Recurrence: within 0.25 except the readout after a delta-rule read along the head dim, -0.6 vs 0. Cause: a change
  confined to the span of the memory's values overlaps the readout's rows by (memory/dv)^1/2. Absent in the K3 regime
  (heads grow, head dim fixed).
- StreamMix: max |error| ≤ 0.21 for mix and sinkhorn. hyper_residual forward and stream deltas conform. The read and
  mixing weights' gradients measure below the engine's upper bound (near-copy streams feed scale-invariant norms;
  Sinkhorn's backward removes the column-constant part).
- Routing, Compression: pass with listed deviations: discrete re-selection over a step, P_eff-diluted readout updates,
  per-position parameter gradients.
- DepthMix:
  - Width: mean |error| 0.035 (Adam) / 0.06 (Muon).
  - Depth **does not conform at init** in the K3 configuration. Per-step changes measure L^+0.5 to +1.1 against 0
    after one step, and gradients follow a layer profile ~l^-1/2. 55 of 152 checks are whitelisted as an unverified
    init transient / profile.
  - With a 1/L multiplier the read is dominated by the embedding entry; heterogeneous source scales are not modelled.

**Coordinate checks of the replicas** (`experiments/frontier_check.py`; the shipped path: `Traced.init_`,
`Traced.param_groups`, `EngineOptimizer` / AdamW).
- Setup: real nn.Modules, 5 steps on byte-level TinyStories, batch 8 × 64 positions, 3 seeds. Every module's output
  RMS at init and per-step change, with the log-log slope compared with the engine's exponent of that tensor.
  Sweeps: width 64/128/256, depth 2/4/8 blocks, experts 4/8/16 (k = 2). Summary in `results/frontier_coord_summary.txt`
  (gitignored).
- **Init: every forward slope conforms** within 0.3, on all 4 replicas, 3 axes and 3 arms (Adam, Muon, HyperP;
  160-282 modules each).
- **Experts axis: 0 deviations** in all 12 runs (forward and change).
- **Width:** 12-24 of 160-282 changes are off by > 0.3, all of the same kind.
  - Every one is a fixed-fan-out (readout-like) projection or its direct consumer: routers, indexer projections,
    compressor gates, KDA's decay down/up-projection, the MLA KV latent down-projection, mHC's `hc_fn`, the head.
  - Their first-steps change measures n^-0.35 to n^-0.6 against the engine's Θ(1).
  - This is the known small-width signature of μP readouts: the existing transformer's `("delta", "unembed")`
    expected deviation. Two contributing explanations:
    - 512 positions per step exceed the widths, so Adam's sign update is P_eff-diluted. With positions ∝ width the
      engine prescribes lr n^-1/2 for these, where the fixed-P rules give n^-1.
    - After 5 steps the updates are not yet aligned with the probe inputs.
  - Hidden matrices, experts and token mixers conform.
- **Depth:** deviations are confined to the first block.
  - DeepSeek-V4 (mHC): 8-13 of 160, first-block sublayer norms and their consumers at L^-0.3..-0.8.
  - V4.1: 1-2 of 164.
  - K3 with a plain residual: 25-41 of 282, all in the first block, up to L^-0.87.
  - K3 with AttnRes: 1-5 of 282, mostly last-block shared experts at +0.32..+0.36 against 0 (one first-block norm at
    +0.30, HyperP).
  - Cause: the engine gives every stream op the stream's accumulated change (a typical-to-late-layer reading), while
    a first block sees only its own and the embedding's change. The convention is known (CompleteP: a block's own
    change ~L^-1).
  - AttnRes is the exception that conforms at the first block too: every read is a uniform mean that includes the
    block's own partial sum.

**Not established / open:**
- LR transfer along depth and experts (only width was swept, below).
- The mHC mixing's predicted L^1/2 growth under DeepSeek's constant α.
- The DepthMix init-depth discrepancy.
- Heterogeneous source scales in a depth read.
- Single-pass mHC (not expressible; A is a bounded gate either way).
- Hash routing and Engram (not modelled).
- P_eff per expert (k/N of the positions: kept at the graph's positions, since it must stay ≥ 1).
- TP limits for all new primitives.
- No Lean rule model for the new kinds: the rulecheck differential covers the old kinds only.

**LR transfer along width** (DeepSeek-V4 replica: mHC, compressed attention, MoE).
- Setup: `experiments/frontier_transfer.py`; `results/frontier_transfer.jsonl` (gitignored).
  - Width 64 / 128 / 256 at depth 2, 4 experts; 300 steps, batch 16 × 64 positions, TinyStories bytes.
  - Constant lr after a 5% warmup, then cosine; log2 lr grid -9..-5; 3 seeds.
  - The best lr is chosen on validation and its test loss reported.
- Both arms use the published optimizer assignment `MOONLIGHT`: RMS-matched Muon with γ = 0.2 where both fans grow,
  AdamW elsewhere.
  - `engine`: the engine's inits and per-parameter lr / ε exponents.
  - `published`: one lr for every parameter at every width, with PyTorch's default init.

| width | engine: val at log2 lr -9 / -8 / -7 / -6 / -5 | best, test | published: val at -9 / -8 / -7 / -6 / -5 | best, test |
|---|---|---|---|---|
| 64 | 2.015 / 1.876 / 1.785 / **1.746** / 1.759 | -6, 1.729 | 2.007 / 1.869 / 1.784 / **1.756** / 1.769 | -6, 1.736 ± 0.009 |
| 128 | 1.903 / 1.751 / 1.660 / **1.629** / 1.671 | -6, 1.611 ± 0.020 | 1.777 / 1.677 / **1.625** / 1.644 / 1.687 | -7, 1.607 ± 0.010 |
| 256 | 1.801 / 1.645 / 1.551 / **1.533** / 1.571 | -6, 1.513 ± 0.017 | 1.599 / **1.540** / 1.544 / 1.582 / 1.632 | -8, 1.523 ± 0.007 |

- **The engine's optimum stays at 2^-6** at every width, interior to the grid.
- **The published practice's optimum moves by 2^-2 over 4× width** (-6 → -7 → -8), close to lr ∝ n^-1.
- At each width's own best lr, the two arms are within seed spread (1.513 ± 0.017 vs 1.523 ± 0.007 at 256).
- Transferring the width-64 lr to width 256 costs the published arm 0.049 nats (val 1.582 vs 1.533) and the engine
  arm none.
- So the engine's exponents for RMS-matched Muon (hidden lr n^-1/2, readout-like projections n^-1, μP inits) make
  this replica's lr transfer across width; one global lr does not.
- Caveats:
  - one replica, one depth, short runs (300 steps);
  - the engine arm's width-64 cell was run twice with the same seeds (an orphaned queue), so its spread is not
    independent there;
  - depth and experts transfer were not swept.

## 2026-10-03 — Is the derived parameterization unique? The priority order decides two things: hidden-tensor scale and α

From PR #1 (cloud agent). Code: `tensor_engine/uniqueness.py`,
`claims/solver_certificates.py` (`certify_uniqueness`, `verify_uniqueness`), Lean `Solver.uniqueOk` /
`uniqueness_certificate_identity_holds` (Proofs/Solver/Check.lean, Proofs/Solver.lean), per derivation
`Solver.<Name>.unique` (Proofs/Solver/<Name>.lean, generated). Tests: `tests/test_uniqueness.py`.

### Question

`solve._solve_axis` maximises the objectives (S, sigma, mu, alpha) lexicographically in graph order ("upstream
first") under the stability rows, so its answer is unique by construction. Do the constraints determine it, or does
the order? Per `_solve_axis` call of the final `_solve`:

- (a) **Order independence**: every objective's maximum over the pinned feasible set, the other objectives free,
  equals its engine value. Certified by a dual step with only the pins fixed. If every objective passes, Lean proves
  that every priority order has x* as its lexicographic maximum, with the same values. Where an objective fails, it
  gets a **witness**: the lexicographic optimum of the order that puts it first, an exact feasible point that beats
  x* on it. Lean proves that any order maximising it first ends above x*. If it is unbounded alone, it also gets a
  certified **ray** (recession direction).
- (b) **Face uniqueness**: each reported sigma / mu / alpha has min = max over the lexicographic optimal face (the pins
  and every objective fixed at x*). Two dual bounds per quantity.

All ten certified derivations are kernel-checked, and every theorem uses only propext, Classical.choice and Quot.sound.
The Python side verifies every alternative exactly as the lexicographic optimum of its order. In every case the
engine's own `_solve_axis` solved the reordered problem, so the defensive fallback never fired.

### Results

(b) holds everywhere, but it is **vacuous by construction**: every quantity `derive` reports (sigma, mu, alpha) is
itself an objective or a pin, so fixing the objectives fixes it (the certificates have empty duals). The derived
quantities (forward, delta, grad) are functions of these through `evaluate`. So uniqueness is entirely a question
of (a), and (a) **fails in every certified derivation**. Order independence holds only in the multi-axis ray solves
that pin sigma and S: the 26 ray solves of MlpPositionsAdam, and NgptAdam's depth+width. A one-linear-layer graph is
fully determined (a test), as a positive control.

| Derivation | Axis | Objectives | Determined | Competing | Unbounded alone |
|---|---|---|---|---|---|
| MlpSgd / MlpAdam / MlpMuon | width | 9 | 5 | 4 | 4 |
| MlpPositionsAdam | positions, width (each) | 6 | 2 | 4 | 4 |
| MlpPositionsAdam | 26 ray solves | 3 | 3 | 0 | 0 |
| DeepTransformerAdam | depth / width / depth+width | 15 / 29 / 15 | 13 / 12 / 13 | 2 / 17 / 2 | 0 / 17 / 0 |
| TransformerAdam | width | 40 | 12 | 28 | 28 |
| AttentionScaledAdam | seq / width / seq+width | 17 / 17 / 8 | 6 / 6 / 7 | 11 / 11 / 1 | 11 / 11 / 0 |
| DeepTiedAdam | depth / width / depth+width | 14 / 28 / 14 | 12 / 12 / 12 | 2 / 16 / 2 | 0 / 16 / 0 |
| NgptAdam | depth / width / depth+width | 14 / 25 / 12 | 12 / 17 / 12 | 2 / 8 / 0 | 0 / 7 / 0 |
| DeepGqaAdam | depth / width / depth+width | 15 / 29 / 15 | 14 / 12 / 12 | 1 / 17 / 3 | 0 / 17 / 0 |

The undetermined directions fall into two classes.

#### 1. Rescaling gauge between consecutive layers (width; also depth without `init_independent_of`)

Raising a layer's sigma (or mu) by s lowers the sigma and mu of the layer that feeds it by s (and its biases' mu),
with no bound. For example, `MlpAdam`'s `sigma[W_h1]` competes with `sigma[W_in]`, `mu[W_in]` and `mu[b_in]`, each at
-1 per +1, and `mu[W_h1]` comoves +1. In transformers the norm gain trades with every projection it feeds:
`ln_attn` against W_q, W_k and W_v together, `ln_mlp` against W_up, and `ln_f` against unembed. Each projection
also trades with its consumer: W_v against W_o, and W_up against W_down. Each free multiplier trades with the weight
before it: `alpha[scores]` against `k_norm`, `alpha[res_*]` against W_o / W_down on width, `alpha[attn_scale]` against
W_v on seq, and the tied head's multiplier against `ln_f`.

**Effects** (`Tradeoff.effects`, by re-evaluating the alternative): only the tensors strictly between the competing
layers move (e.g. `forward[h0]`, `delta[h0]` by -1), along with their gradients. Everything at and after the raised
layer is invariant, including the loss input. So the stability rows constrain only products along a path. The scale
of each intermediate tensor is a gauge, and the upstream-first order fixes it at its largest allowed value, Θ(1).

**Why it matters:** the LP cannot see whether a nonlinearity is homogeneous. The trade-off is identical for
`mlp(act="tanh")` under SGD. For relu (and linear maps, norm gains) the direction is an exact symmetry of
training, given matching lr and ε. For tanh / GELU / softmax inputs, the alternative's n^-1 pre-activations
linearise the nonlinearity. So "upstream first" stands in for an **unstated desideratum: hidden tensors are Θ(1),
not just O(1)** (nondegeneracy of the nonlinearities). The answer is right, but it rests on the order, not on a stated
constraint. CLAUDE.md "theory-only" asks for that desideratum to be explicit.

With `init_independent_of=("depth",)` (CompleteP's convention) the sigma are pinned on depth and this gauge
disappears from the depth axis. Without it, the depth axis has the same gauge as width
(`derive_for(deep_transformer(), ADAM)`: every projection / norm-gain pair competes on depth).

#### 2. Residual multiplier against block learning rates (depth): α = 1 vs α = ½ is an order choice

On depth, in every pre-norm depth model (DeepTransformer, Tied, GQA for the MLP branch): `alpha[res_attn]` is L^-1
in the engine's order, but L^-1/2 alone. Reaching L^-1/2 lowers every mu of that block's branch by L^-1/2:
`ln_attn`, W_q, W_k, W_v, q_norm, k_norm and W_o (and `ln_mlp`, W_up and W_down for `alpha[res_mlp]`). nGPT's learned
step `sigma[step_*]` shows the same trade-off with the branch's mu. The engine orders the block's mu before the
multiplier (graph order), so it gets α = 1 (CompleteP). Putting the multiplier first gives α = ½ with block updates
L^-1/2 smaller (Depth-μP's Adam rule). Both are stable and Pareto-optimal for the stated desiderata.

**Effects:** at the exponent level the alternative changes only those parameters' gradient scales, by +1/2 (hence
Adam's ε). No reported forward or delta exponent changes: the stream's scale is Θ(1) either way, and the branch
tensor before the multiplier is the same. This is **not** a pure gauge, though. The multiplier lives inside the
residual op, so no reported tensor carries a block's own contribution to the stream. That contribution differs: at α = 1
a block's init output and its update both enter at L^-1. At α = ½ the init output enters at L^-1/2 and the
update at L^-1, so the update is L^-1/2 relative to the block's own init output. That is the laziness CompleteP
argues against. So the order "mu before alpha" stands in for a **second unstated desideratum: blocks are not lazy**
(each block's update is Θ(1) relative to its own contribution). The engine's `lazy()` does not check it, because it
skips stream ops. This lines up with the open question in CLAUDE.md (CompleteP: only α = 1 transfers; Complete(d)P:
α = ½ works too). At the exponent level the theory does not decide it; the desideratum does. Which desideratum
matters empirically is what the transfer experiments measure.

**Convergent evidence (main session, 2026-10-03).** Formalization round 5 reached the same split independently, from
the trained-network side (finding 14, `Assumptions.prop_depth_alignment`). α = 1 is sound for any training history.
α = ½ is stable only if different blocks' propagated changes add incoherently. Taken together: α = ½ needs two extra
things, a desideratum that tolerates lazy blocks and an orthogonality assumption on the trained stack. α = 1 needs
neither.

#### Smaller observations

- **nGPT width:** `sigma[unembed]` has the one bounded width trade-off seen: n^-1 in the engine's order, n^-1/2 alone,
  competing with `mu[embed]` and with both sigma and mu of `step_attn` and `step_mlp` (each -1/2). Unexplained beyond the LP;
  worth a look given the open question "HyperP unembedding multiplier may let logits grow as √width".
- **GQA (K/V heads fixed, repetition ∝ width):** the attention multiplier `alpha[res_attn]` is *determined* on depth
  (only the MLP branch competes), but on depth+width `mu[W_o]` and both residual multipliers compete again (with
  `mu[embed]`, `mu[ln_attn]`, `mu[W_v]`; -1/2 each). Why grouped K/V removes the attention branch's depth trade-off on
  the depth axis alone is not understood yet. K/V get the readout-like rule (sigma = mu = n^-1) that
  `tests/references.py` KNOWN_DISAGREEMENTS predicts.
- **Coupled solves (seq+width):** `AttentionScaledAdam` has `mu[W_o]` at n^-1 with order, n^-1/2 alone, competing with
  the earlier block mu's (-1/2 each): the same multiplier-vs-lr shape as depth, on the coupled ray.

### What is certified and what is not

- **Certified (Lean kernel, no extra axioms):** the classification of every objective (independent, or a competing
  witness); the independent maxima; for each witness, that any order maximising it first ends above x*; the rays; the
  face bounds; and, when no objective competes, the order-free corollary.
- **Python only (exact):** that each alternative is the lexicographic optimum of its order (`sc.verify`); `ranges`
  (their lower ends are only attained by some order, not a global minimum over orders); and `effects` (via
  `evaluate`, not an LP).
- **Negative controls in each generated file:** x* as a witness for its own objective is rejected, and the engine's
  lexicographic dual offered as an order-independence certificate for a competing objective is rejected.
- **Cost:** the generated files are 9-137 KB. Lean build is 4-93 s per module, except TransformerAdam at 244 s (40
  objectives, 28 witnesses).

### Proposed follow-ups (todo)

1. State the two implicit desiderata as constraints, or as derived structure, rather than an order: (i) nondegeneracy
   (each hidden tensor Θ(1), at least where a non-homogeneous op reads it), which needs a lower bound on a max of terms,
   a disjunction the LP cannot express directly; (ii) block non-laziness (a branch's own update relative to its own
   init output). Then re-run the uniqueness certificates. The goal is order independence on every axis, with the
   remaining freedom reported as a gauge.
2. Decide α by the desideratum and test it: run the CompleteP vs Depth-μP transfer comparison through
   `uniqueness.report` (both are this trade-off's two ends).
3. Explain the GQA depth asymmetry and nGPT's `sigma[unembed]` trade-off.
4. Make `derive` warn on undetermined objectives (`uniqueness.undetermined`) instead of letting the order decide
   silently, or record the order's choice in `Derivation.stated`.

## 2026-10-03 — Cross-architecture queue 2: the LoRA gap is not the frozen base; ViT d12; depth transfer

Setup: `results/xarch_queue2.sh`, run from the GPU worktree pinned at b26a56d. 3 seeds, lr selected on
validation, test loss reported. Full tables: `results/xarch_summary.txt`.

**LoRA under the frozen / pretrained base: rules unchanged, results unchanged.**
- With the base declared pretrained (`trace(pretrained=...)`, the LoRA task's default since b26a56d), every
  adapter rule under mup and hyperp is the same as with a freshly frozen base. Rules: A init n^-1, lr n^-1
  (hyperp: lr 1). B zero init, lr 1, or L^-1 where it writes the residual stream.
- Training is deterministic, so the reruns reproduce the earlier numbers to 4 digits. The frozen base is
  therefore **not** why LoRA lags:

| width | anytime | gap to best tuned (sp) | gap to best engine-tuned (mup) |
|---|---|---|---|
| 256 | 1.706 | +0.208 | +0.198 |
| 1024 | 1.613 | +0.222 | +0.199 |

- **Tuned geometry:** sp 1.392 ≈ mup 1.414 < hyperp 1.490 at w1024. Here the sphere geometry hurts, unlike
  on ViT and ResNet. Lr-free costs a further ~0.12 against tuned hyperp, versus 0.00-0.04 on the other tasks.
- **η_B / η_A = n** matches LoRA+ (Hayou et al. 2024). **A's init differs:** the engine gives A std n^-1,
  because A has a fixed fan-out (rank 8), the readout geometry. Reference LoRA uses Kaiming, std ~ n^-1/2.
  So the engine's A x is Θ(n^-1/2) at init, and the adapter path starts weaker as width grows.
- **Coordinate check** (`results/xarch_coord_lora_frozen.txt`, 10 steps): under mup and hyperp the adapters'
  output changes *shrink* with width (slopes -0.1 to -0.5; median |slope| 0.24 / 0.30). Under sp they grow
  (+0.54).
  - Hypothesis, untested: within 10 steps the init term A x ~ n^-1/2 still outweighs ΔA x, so this is a
    transient of the readout-style init. The rules would then be maximal only asymptotically.
  - Test: the coordinate check at 100+ steps, and engine rules with A at Kaiming init.
- **The μP width-transfer "break" at 1024 is the stability edge, not a moved optimum.** At widths 128-512
  the best lr 2^-4 sits next to a diverging 2^-3. At 1024, 2^-4 diverges (val 2.58), while 2^-4.5 is near the
  best (1.414). The regret of +1.18 comes from picking a diverging lr. The fitted optimum drifts only -0.26
  octaves per doubling (hyperp +0.09). The divergence edge does move down about ½ octave at 1024; that is
  unexplained.

**ViT w128 d12 (tuned baselines finished):** hyperp 0.7174 ± 0.0023, anytime 0.7147 ± 0.0005. Anytime
matches the best tuned baseline (gap -0.003). Prodigy 1.057-1.085, AdamG 1.13-1.20.

**LR transfer along depth** (blocks 2-16; drift in octaves per doubling of depth, regret against the lr chosen
at depth 2):

| | sp | mup | hyperp |
|---|---|---|---|
| ViT w128 | -0.52 (regret +0.13 at 16) | -0.28 (+0.16 at 16) | -0.19 (≤ +0.04) |
| ResNet | -0.57 (+0.03 at 16) | -0.98 (fits at the grid edge; best at depth 2 is the unrun 2^-4) | -0.25 (≤ +0.03) |

**LR transfer along width on ResNet:** sp -1.35, hyperp -0.18 (regret ≤ +0.017). The mup fits sit at the
grid edge (regret ≈ +0.03).

**Pattern:** HyperP's optimum drifts by a small negative amount on every vision task, along both width and
depth (-0.18 to -0.28 octaves per doubling). It is consistent across tasks, so it looks systematic, not
noise. Its regret is small at these sizes, but it would compound. Open; the per-group constants (head angle)
are a candidate.

## 2026-10-03 — Formalization round 5: trained residual / pre-norm / attention theorems, and what they found

Round 5 (details and every hypothesis in docs/formalization.md, "Rule-level verification", "L4 — round 5", engine findings
14-18) extended round 4's no-GIA trained theorems beyond the MLP and closed several limit-theorem gaps:
- **Trained pre-norm residual stack, depth growing** (`claims/trained_deep.py`): for any history of executed Adam steps,
  the engine's exponents bound every tensor and channel change (truncated to the operator-norm event of all 2L + 2
  matrices, model channel decomposition at the init base point). At alpha = 1 with NO orthogonality hypothesis; at
  alpha = 1/2 only under one explicit hypothesis on the trained network (the blocks' propagated changes add incoherently,
  HDEPTH) plus an init-level forward orthogonality. Witness on a ray where width and depth both grow.
- **Trained attention block** (`claims/trained_attention.py`): head_dim growing at bounded heads, with deterministic
  per-op bounds on the event replacing round 4's GIA product hypotheses. The heads-growing variant keeps per-head
  concentration bounds as hypotheses (see below). The witness is weak: not Gaussian, attention weights zero.
- **Limits:** pre-norm stream (`claims/prenorm_limit.py`); several heads with a trained one-hot embedding
  (`claims/attention_heads.py`); Adam + relu WITH momentum, any 0 <= beta1 < 1, no hypothesis beyond the
  hyperparameter ranges (`adam_relu_t_steps_limit_momentum`, `adam_relu_logistic`); a nonzero, init-dependent training
  history for round 4's MLP theorems (`trained_nonvacuous_history`).

What it found about the engine:
- **Unstated assumption made explicit (14):** the residual's propagated-change channel was hard-coded as a random sum
  over blocks. It is now `Assumptions.prop_depth_alignment` (default unchanged). With the worst case "aligned" (true for
  any trained stack) the rules are identical at alpha = 1, and there is no stable parameterization at alpha = 1/2. This is
  checked in Python on the dump's deep transformer and by kernel evaluation in Lean on the pre-norm stack. So
  Complete(d)P's alpha = 1/2 rests on the blocks' propagated changes being orthogonal (independently initialised blocks;
  measured cross terms ~0, versus ~L - 1 for tied blocks); CompleteP's alpha = 1 does not.
- **Bug, fixed (15), only for a GROWING one-hot dim:** graph inputs were read as dense vectors, so a vocabulary scaled
  with width gave the embedding init n^-1/2 and Adam lr n^-1. The measured forward slope was -0.52 against the engine's 0.
  A column lookup reads one term, so its fan-in is now read as N^0 for every action (`linear_lookup`). A growing-vocab
  embedding derives exactly the fixed-vocab rules, measured within 0.04. Every dumped graph has a fixed vocabulary, so
  the dump is byte-identical.
- **Pre-norm (16):** the stream grows additively in depth at init. The one-step depth bounds need the base stream's RMS
  bounded below: the norm's Jacobian is 2|gamma|/rho, and its worst case rho = sqrt(eps) is vacuous at eps = 1e-12.
  Measured change 0.30 against a bound of 6.8 at every depth (alpha = 1).
- **Finding 9 proved for steps 0/1 (17):** in the muP limit W_Q / W_K get no first update and the scores are still 0
  after one step, for every head.
- **Attention (18):** the operator-norm event does not control per-head concentration when the head count grows (a
  proof-technique limit; measured head-share growth is only logarithmic and no exponent was violated). Value independence
  needs distinct tokens: with repeated tokens the attention output is Theta(ms v), not ms v / T.

Main gaps left:
- a Gaussian attention witness with nonzero attention weights, and the probability of the norm-input lower-bound event;
- per-head concentration for growing heads;
- HDEPTH derived from structure, and alpha = 1/2 with a nonzero history;
- alpha in [1/2, 1) depth-uniformity in the TP limit;
- Muon, and norm gains, in the trained stacks;
- steps >= 2 of attention scores;
- singular-Gram batches, rank-capped Muon, and 18 uncertified coefficients (from round 4).

## 2026-10-03 — Formalization round 4: trained-network rule soundness, and what it found about the engine

Round 4 (commits 142a477, 8c4d03e; details and every hypothesis in docs/formalization.md) proved that the
engine's exponents bound a trained 2-hidden-layer relu MLP under Adam or Muon with no gradient-independence
assumption and no assumed update actions, for any training history of executed update directions (init
actions bounded by the operator norm on a Gaussian event; the restriction is to that event / in probability,
and the bounded quantities are the model's channel decomposition, not executed activations). It also
proved Tensor Programs limits for batches, Adam/Muon/relu, RMS norm, a no-norm residual stream and causal
attention, all about the executed ops. What it found about the engine (finding numbers as in
docs/formalization.md):

- **Bug, fixed (13):** `Dropout.backward` returned two terms for its one input and `solve._backward` kept
  only the first, so the input-gradient exponent dropped the dropout-ratio term whenever the ratio grows.
  Constant rates (everything validated so far) were unaffected. Regression test added.
- **The default 'spectral' propagation reading is right and necessary (7):** it is exactly the operator-norm
  bound, proved for every layer shape. The opt-in 'independent' reading under-estimates layers with
  fan_in > fan_out (readouts, LM heads) in trained networks: measured ratio ~N^1.04 after real Adam steps.
- **Grown-bias base point (7):** at the hybrid base point (layers at init, biases grown) the readout's
  forward value is ~flat in width, not the engine's init exponent (-1/2). A convention mismatch, not a rule
  bug: forward exponents are init values and the O(1) readout output is a tracked change. The trained
  theorems keep the base point's forward independence as a hypothesis.
- **Residual depth reading (8):** the propagated-change channel is read as independent over blocks (L), which
  needs propagated changes of different blocks to be orthogonal: true for independently initialised blocks
  (measured coherence ~1/L), false for tied blocks (factor ~0.65 L). By hand arithmetic this changes the
  derived exponents at alpha = 1/2 but not at alpha = 1: that orthogonality is what separates CompleteP from
  Complete(d)P. Depth-uniformity of one SGD step is proved only at alpha = 1.
- **Attention learns one step late (9):** in the muP limit the scores are still 0 after one SGD step (dP_0
  contracts independent Gaussians); W_Q / W_K reach their maximal-update envelope at step 2. Numeric
  (n = 128..2048); alignment is time-dependent, not a rule error.
- **Adam's sign gain with growing positions (6)** needs a coherence hypothesis not derived for trained nets;
  **Adam's step constant (10)** grows like 2/sqrt(1-beta) under duration scaling (true sup 1, proved only
  for beta1 = beta2); **the L^(alpha-1) init factor (11)** comes from a trained weight upstream of the
  stream-writer, not from the norm (alpha is gauge when init is free).
- **Statement bug, fixed (12):** see the 2026-10-03 correction below (vacuous size convention).

Main gaps left: trained (no-GIA) theorems for attention / residual / norm graphs, a nonzero-history witness,
pre-norm blocks, multi-head attention and a trained embedding, Adam + relu with momentum, singular-Gram
batches, rank-capped Muon, 18 uncertified coefficients.

## 2026-10-03 — The confinement detector's schedule, derived: it now localises the onset (steps 70-320)

Follows "The confinement detector's null, derived exactly" (2026-10-02): with that null, the real task was confined
before the old detector's first possible check (step 175), so it fired at its first opportunity and localised
nothing. Theory only, nothing fitted: `walk.confinement_schedule`, used by `EngineOptimizer(anytime=True)` when
``window`` / ``check_every`` are not given.

**Derivation.**
- The statistic is the matrices' moved angle^2 over their exact null (`walk.window_null`), and fires 3 sd below 1.
  Its sd is a few 1e-3 here (sqrt(2/D)-ish, nearly independent of the window), so the threshold is a ~1% deficit.
- *Window.* What a window can test is set by the momentum filter's memory m = 1 / (1 - r), r the slowest tail ratio
  (`lag_correlation`: Muon's Nesterov 0.95 gives m = 20). Within m steps the filter makes the steps one coherent push
  whatever the gradient's signal does, so the moved angle says nothing about restoring forces (a fully coherent path
  has no spread). The filter's correlation has decayed to e^-3 after 3 m steps (the old settling criterion), so the
  window is 3 m, the shortest that tests confinement rather than the filter: 60 here (Adam alone: 30).
- *Cadence.* A check every m: successive windows share 2/3 of their steps, a later check adds steps decorrelated from
  the earlier ones by e^-1, and the onset is localised to within m. The 3-sd threshold applies per check.
- *First check.* The null follows the momentum filter exactly from step 0, so a window from the init is allowed in
  principle (the statistic is then DoG's own displacement over its noise walk, first check at 3 m). But the null takes
  the preconditioner's statistics as constant, which fails in the first steps (Adam's second moment averages t squared
  gradients; step 0 is a sign). Measured on pure noise (window 40, 24 seeds, a check every 10, so windows starting at
  0, 10, ...): the window from step 0 moves 1.75% less than its null for the Adam head (0.1% for Muon matrices), the
  statistic -0.36% = -1.1 sd (a ~2% false-trigger rate at that one check instead of 0.135%). Window start 10:
  head -0.19%, statistic -0.11%; start 20: -0.05%, -0.07%; start 30 and later: within +-0.04%. So the first window
  starts after one memory (step m): first check at 4 m = 80. The error per step is a sampling error of an average of
  t terms, O(1/t), which is the argument for one memory; the measured decay is faster. Not yet derived per transform
  (todo).
- Result: Muon momentum 0.95: window 60, a check every 20 steps from step 80. The old fixed 100 / 25 with a settling
  delay first checked at 175.
- DoG's own walk keeps its calibration at 100 steps (``calibration``; ``window`` if given), so the angle schedule is
  the same as before and only the switch moves (the scale moves 0.4% between 60 and 100 steps).
- Removed: the settling delay (`settle`), and the snapshot of the init is not needed.

**(a) Pure noise** (`experiments/confinement_null.py`, shipped optimizer, HyperP, derived schedule, re-armed after each
firing; `results/confinement_null_v3`):

| setting | checks | mean statistic | sd measured / derived | firings |
|---|---:|---:|---|---:|
| width 1, 6 seeds x 10,000 steps | 2982 | 0.99959 +- 0.00005 | 0.00289 / 0.00293 | 6 (0.20%; 5 independent: 5220 and 5240 are one episode) |
| width 2, 3 seeds x 5000 | 741 | 0.99980 +- 0.00006 | 0.00164 / 0.00154 | 0 |
| first checks, 24 seeds x 140 steps | 96 | 0.99930 +- 0.00031 | 0.00307 / 0.00294 | 0 |

- Pooled: 6 firings in 3819 checks (0.16%; nominal Phi(-3) = 0.135%, so 5.2 expected). The same seeds at width 1
  gave 5, 7 and 6 firings across three code revisions (first window from step 0 / after one memory; DoG calibrated at
  60 / 100): the null's Muon map is sampled, so checks near z = -3 flip.
- The first check (t = 80), 24 seeds: statistic 0.99903 +- 0.00074, z = -0.33 +- 0.25; Adam head moved / null 0.9996
  (0.9874 with a window from step 0 at t = 60: 0.99698 +- 0.00069).

**(b) The switch fires at different steps** (`experiments/confinement_fire.py`, shipped optimizer, HyperP, CPU, 3
seeds each, derived schedule: first possible check 80, a check every 20; `results/confinement_fire_v3`). t0 per seed:

| condition | t0 |
|---|---|
| text stream, width 1 (d_model 64) | 140, 140, 140 |
| text stream, width 2 | 140, 160, 140 |
| text stream, width 1, r_eps 1e-3 / 3e-2 / 1e-1 (start angle x0.1 / x3 / x10) | 320 x3 / 100 x3 / **80 x3 (the first possible check)** |
| text, one fixed batch of 16, width 1 / width 2 | 140 x3 / 140, 140, 220 |
| text, one fixed batch of 4, width 1 / width 2 | 140, 140, 220 / 140 x3 |
| markov (random sparse order-1 byte chain; another task), stream, width 1 / width 2 | 120 x3 / 120 x3 |
| markov, fixed batch 16, width 1 | 120 x3 |

- Never at the first check except with a start angle 10x the default, where the weights are confined within the first
  window (a legitimate firing at the earliest calibrated check).
- Range 80-320 across conditions (the old fixed schedule: 175 in every stream run). Larger start angle: earlier; task:
  markov earlier than text; width 2 later than width 1 by 0 to 20 steps.
- The onset is nearly deterministic across seeds (the DoG ramp sets it), so the seed spread is at the cadence: with a
  check every 5 (window 60, first check 65): text stream width 1 125, 125, 130; width 2 140, 145, 145; markov 115 x3;
  text fixed batch 16 130, 140, 135; r_eps 1e-3 305, 305, 320; r_eps 1e-1 **70 x3** (not at the first check, 65).
- The statistic trails show a detector, not a threshold crossing at a fixed time: e.g. text stream width 1, seed 0:
  1.72, 1.29, 1.005, 0.905 at steps 80, 100, 120, 140 (null sd 0.003).
- Windows shorter than a memory fire earlier (window 15, cadence 5: 80-105 on text stream) but test the filter, not
  confinement; not used, false-trigger rate not measured.

**Tests** (`tests/test_lr_free.py`): the schedule values and the grid check; pure noise on 6 seeds (first check at
window + check_every, no statistic below -3 sd, mean z within 0.5); three conditions on the small model fire at three
different steps, none at the first check (fixed batch 140, stream 180, start angle x3 100). `tests/test_walk.py`,
`tests/test_claims_schedules.py` (two lines: no settling delay), `tests/test_confinement_null.py` and the behaviour dump
pass (the execution golden changed in five text lines: `settle=` became `window= check_every=`).

**Anytime eval at d_model 128** (`experiments/anytime_eval.py --width 2 --seeds 0,1,2 --checkpoints 2000,4000,8000
--arms detector,175` and `--arms 100,250`, GPU; test loss, r chosen on validation, cosine tuned per length to 10% and
to 0 with the peak on validation, baselines cached in `results/anytime_eval_cache.json`). The shipped detector fired at
step 140 in all three seeds (angle 2^-6.05; the old fixed schedule: 175). Gap = anytime minus the better tuned cosine
(cosine to 0 in every cell), mean +- sd over 3 seeds, per-seed values x1e4 in brackets. Forced arms switch at the given
step with the same code, seeds and DoG phase (they differ only in t0):

| switch | 2000 | 4000 | 8000 |
|---|---|---|---|
| t0 = 100 (forced) | +0.0084 +- 0.0041 | +0.0146 +- 0.0063 | +0.0200 +- 0.0082 |
| **t0 = 140 (derived detector)** | +0.0043 +- 0.0039 (15, 27, 87) | +0.0107 +- 0.0064 (77, 64, 181) | +0.0163 +- 0.0054 (136, 128, 225) |
| t0 = 175 (old detector's step, forced) | +0.0035 +- 0.0020 (28, 19, 57) | +0.0086 +- 0.0056 (61, 46, 150) | +0.0127 +- 0.0059 (116, 74, 190) |
| t0 = 250 (forced) | +0.0045 +- 0.0042 | +0.0089 +- 0.0076 | +0.0131 +- 0.0068 |

- **The earlier, derived switch does not close the long-horizon gap; it widens it slightly.** Against the forced 175
  arm (paired by seed): +0.0008, +0.0021, +0.0036 at 2000 / 4000 / 8000 (worse in 3/3 seeds at 4000 and 8000; at
  2000, 1/3 better). The gap grows with T for every switch (about +0.004 at 2000 to +0.013-0.020 at 8000).
- The gap falls monotonically as t0 rises from 100 to 175 (0.020 to 0.013 at 8000) and is flat from 175 to 250. After
  the switch eta = eta0 sqrt(t0 / t), so a later switch is a higher lr level at every later step (x1.12 from 140 to
  175): the long-horizon loss is set by that level, not by how early the weights are declared confined. The detector
  reports the earliest measurable confinement (140), which is not what the long-horizon gap wants: the best switch
  here is at or after the old 175, and the detector has no derived reason to wait. The remaining gap to tuned cosine
  is the lr level / decay exponent question (the gamma measurement; todo), not the switch time.
- Caveats: one task and width; seed 2 is the outlier in every arm (its tuned cosine-to-0 is 0.003-0.008 stronger at 4000 and 8000 while the anytime losses are not better);
  3 seeds, sd 0.002-0.008, so differences below ~0.003 are not resolved (the 100 vs 175 gap is; 140 vs 175 is
  consistent in sign but small). The old eval (`results/eval_128.txt`, old code, same seeds) gave +0.006 / +0.015 at
  2000 / 8000 for seed 0 with t0 = 175 (now +0.003 / +0.012: DoG calibration and the retuned cosine peaks differ).

**Open.**
- The preconditioner's early-step error (Adam: sign-like first steps) is not modelled; with it, windows from step 0 would
  be calibrated and the first check could be 3 m. It belongs to the transform's rule.
- The onset is a landscape quantity, undetermined by the theory; the detector measures it to within one cadence. A finer
  cadence costs O(n^2) per check (n ~ 330 steps of history); the cadence m is a resolution choice, not an optimum.

## 2026-10-03 — Dropout scaling derived: a constant rate is maximal; its effect fades in muP logits and alpha=1 streams

**Question.** Can the engine derive how a dropout rate p (and where it sits) should scale with width, depth,
batch and duration, from primitive rules, as it derives lr / init / multiplier rules?

**Theory.** Inverted dropout is y = x (1 + r xi), with xi fresh every step, mean 0, variance 1, independent across
coordinates; r = sqrt(p / (1 - p)) is the noise ratio.
- **Single layer** (claims `dropout_forward`, `dropout_noise`, exact, proved in Lean):
  - E[y] = x and E[y^2] = (1 + r^2) x^2: exponents pass unchanged, only constants change.
  - The backward is the same map, under the stated assumption that the output gradient is independent of the mask
    (`MASK_INDEPENDENT_GRADIENT`, approximate).
- **Update alignment** (`dropout_fresh_pair`, exact):
  - An aligned (LLN) sum's coherent part survives a fresh mask with common factor exactly 1, not (1 - p): inverted
    dropout renormalises. The masked remainder is a CLT fluctuation of relative size ~ r / sqrt(n).
  - The same-step self term is inflated by 1 + r^2: a constant on per-example curvature and Adam's v / eps. No
    exponent changes.
- **Noise channel** (`dropout_noise_sum`, exact). A fresh mask is independent of every weight, including grown
  (aligned) parts and past updates, so mask noise adds incoherently (CLT) through every sum, even one aligned with
  the signal. Through each layer type:
  - linear: sigma + fi/2 and grown + fi/2, never grown + fi;
  - residual: independent over depth;
  - contraction and attention: independent.
  - Drop-path (one mask per example, shared over positions and features) multiplies the signal by a random scalar,
    so within a block it sums like the signal, and independently over blocks.
- **Consequences:**
  - **Width (muP).** The noise-to-signal ratio is Theta(r) at every hidden tensor and r n^-1/2 at the logits (the
    readout is an LLN sum, the noise CLT). So muP removes dropout's explicit regulariser (the logits' mask
    variance) at rate n^-1/2, and what remains is a feature-level smoothing (Theta(1) in the infinite-width limit).
    Drop-path, and an SP init of the hidden and readout layers, keep the logit ratio Theta(1).
  - **Depth.** The stream's ratio is L^(1/2 - alpha) r: flat at alpha = 1/2 (and in pre-LN SP), L^-1/2 at
    alpha = 1 (CompleteP), for both mask kinds. The block's own features keep Theta(r) for every alpha.
  - **Batch and duration.** Per-example masks are independent, so the mask noise in a mean gradient goes as
    B^-1/2, like data noise (`sum_of_mean_plus_noise`). It is a constant share of the SDE's sigma: the `sde.py`
    rules are unchanged and p has no batch exponent. The best regularisation strength against data repetition
    (D vs the dataset size) is statistical, so the engine reports it as undetermined.

**Desideratum A1 (stated; the engine's default).** At each dropout's own output, the mask's noise is at most its
signal (r = O(1)), and maximal.
- A derived ratio (`g.dropout(..., ratio=None)`) is maximised by the LP subject to this and to "noise <= 1" at every
  tensor. It derives to r = Theta(1): **a constant p in width, depth (any alpha), batch and duration**.
- `Derivation.noise_ratio()` reports where the effect then fades: muP logits by n^-1/2, the alpha = 1 stream by
  L^-1/2.

**Alternative A2 (optional stated objective, `Derivation.noise_target(name)`).** Keep a chosen tensor's ratio Theta(1),
e.g. the stream.
- This needs r^2 ∝ L^(2 alpha - 1). At alpha = 1 that is p / (1 - p) ∝ L: keep probability ~1/L, a jump-process
  limit.
- It is feasible only with the dropout placed after the L^-alpha multiplier, where it violates A1 at the site.
  Placed before the multiplier, the derivation is infeasible.
- Under muP no ratio makes the logits' mask variance Theta(1) without breaking stability.

**Implementation.**
- Primitive `primitives/dropout.py`, one class. Its factor is r (a fixed Mono, or None to derive), with
  `per="coordinate" | "example"`. Executed by `GraphModel` via `torch_ops.dropout` and `Context.training`.
- Noise channels `rules.Channel.NOISE` / `EXAMPLE_NOISE`: the change rules read under `rules.noise_assumptions`
  (every sum independent for per-coordinate masks; depth and init weights independent for per-example ones).
  - No primitive has noise-specific code except the source and a generic `.get(channel, INDEPENDENT)` fallback in
    residual.
  - `solve` sweeps the noise channels (LP rows and evaluation, streams iterated to their fixed point) only for graphs
    with a source.
- Graphs without dropout are untouched: both behaviour dumps are byte-identical, and the Lean rule-model differential
  passes.
- With a constant rate, every graph's (sigma, mu) and factors equal those of the graph without the dropout ops
  (tests).
- Not done:
  - the frontend still maps `nn.Dropout` to the identity;
  - the TP limit and the nondegeneracy analysis do not handle dropout ops.

**Validation on the shipped path** (`experiments/dropout_noise.py`): 3 seeds, seed spread < 0.02, log-log slopes of the
noise / signal ratio.
- Width (muP MLP, hidden 64-2048, p = 0.2, Adam, 100 steps):
  - Hidden, after training: -0.09 / -0.09 / -0.03 (engine 0). This is a step-size transient: -0.02 to -0.05 at lr
    1e-3, and -0.04 over the largest widths.
  - Logits, per-coordinate: -0.47 [-0.48, -0.47] (tail -0.49; engine -1/2).
  - Drop-path: 0.00 at hidden and logits.
  - SP init (W_h1 and W_out at n^-1/2): logits -0.10 (tail -0.03; engine 0).
  - Pinning only W_out to n^-1/2 still gives n^-1/2 at the logits, because the engine then shrinks W_h1; the
    measurement agrees with the engine.
  - Null (p = 0): noise exactly 0.
- Depth (width 128, L = 2-64):
  - alpha = 1, final stream: -0.43 at init, -0.42 trained (tails -0.48 / -0.48; engine -1/2). The gap is the
    embedding's 1 + c/L share (c ~ 1.5 predicts -0.42). Logits -0.38 to -0.44.
  - The block's own dropout output: -0.02 at both alphas (engine 0).
  - alpha = 1/2 at init: 0.02 (engine 0).
  - alpha = 1/2 after training: -0.21 (tail -0.12). This is a finite-step transient: the branch's change falls as
    L^-1/2, so small L is change-dominated. At lr 3e-4: -0.03 / 0.00 / +0.01 (res / ln_f / logits).
- Conformance tests in `tests/test_dropout.py` (tolerance 0.2) pin these.

**Transfer of the best rate across depth** (`experiments/dropout_transfer.py`).
- Setup:
  - 1024 teacher-labelled examples with 20% label noise; width 128; L = 2 / 8 / 32;
  - 9 base rates, 3 seeds; Adam with engine rules;
  - selection on validation, test reported.
- **alpha = 1, constant p.** p* drifts 0.7 → 0.85 → ≥0.95 (grid edge; 3/3 seeds each). The test gain at a modest
  p = 0.1 vanishes: 0.016 → 0.011 → 0.0006.
- **alpha = 1, A2** (ratio L^1/2 after the multiplier). The base rate transfers: 0.7 / 0.7 / 0.5, flat within a grid
  step (executed p 0.7 / 0.90 / 0.94).
  - The gain at p0 = 0.1 grows: 0.016 / 0.034 / 0.057.
  - Best tuned test loss at L = 32: 1.040, vs 1.043 for constant p at its grid edge.
- **alpha = 1/2, constant p.** Near-transfer, one grid step up (0.7 → 0.85 → 0.85). The gain at p = 0.1 grows mildly:
  0.016 / 0.021 / 0.033.
- Caveats:
  - the task favours very high p, partly a slow-fit / early-stopping effect;
  - the grid is coarse (odds 2-4x per step);
  - the base lr was tuned only at L0 with p0 = 0.1;
  - the p = 0 baseline itself changes with depth (it improves at alpha = 1);
  - high-p runs hit the 100-epoch cap.

**Status.**
- **Established** (proved claims, conformance, 3 seeds): the noise-ratio exponents above in width and depth; the
  constant rate as the maximal stable (A1) rule; muP removing dropout's logit-variance regulariser at rate n^-1/2.
- **Supported, not established** (one task, coarse grid):
  - Under CompleteP (alpha = 1) a constant rate does not transfer across depth: the stream-level effect fades as the
    theory says, and p* drifts.
  - The A2 rule (r^2 ∝ L, after the multiplier) transfers the base rate.
  - So whether regularisation acts through the stream (A2) or at the site (A1) matters at alpha = 1; at alpha = 1/2
    the two agree.
- **Undetermined by the theory:** the O(1) base rate, and its dependence on data repetition.


## 2026-10-03 — Correction: the rule-level theorems with growing sizes were vacuous (size convention)

Found by a round-4 reviewer and machine-checked (`size_unsat`): the rule-level Lean layer (round 3's
`Proofs/RuleCheck/Link3` and the files built on it: Link4/6/8/9, LinkBundles, LinkContract, LinkNode)
states each size as n : R -> N with the exact law `(n N : R) = c * N ^ v` for every real N >= 1. For
v != 0 that is unsatisfiable (the right side is continuous and strictly monotone, the left integer-valued).
So every theorem with such a hypothesis on a growing size holds trivially:
- round 3's `rule_model_mlp2_real` on growing-width rays (the hidden fan-in grows), and the per-op
  hypotheses the Links derive for growing sizes;
- round 4's `attn_plain_adam_bounds_derived` (sequence-growing rays) and `deep_adam_bounds_derived(_orth)`
  (depth-growing rays), in work not yet committed.
What is NOT affected: the claims layer (exact finite-size identities with real-valued sizes), the
Tensor Programs limit theorems, the coefficient certificates, and the executable rule model plus its
differential test against rules.py (which compare exponents, not size laws). The round-2/3 concrete
corollaries that take abstract per-op hypotheses are being audited.
Fix in progress: sizes as Θ-bounds c1 N^v <= n N <= c2 N^v (satisfiable, e.g. n N = ceil(N^v)), with Lean
non-vacuity witnesses on a growing ray for the headline rule-level theorems. Until then, the round-3
statement "the rules are proved sound for an MLP with real weights" should be read as unproved on
growing rays. Lesson: every rule-level theorem needs a non-vacuity witness on a ray where its sizes grow.

## 2026-10-02 — The confinement detector's null, derived exactly: calibrated to ~0.05% and the nominal rate

Fixes the miscalibration found below (entry "The confinement detector's null is miscalibrated by ~0.4%").
Theory only: nothing is fitted; the one numerical expectation (Muon's correlation map at each shape) is
taken over the null's own input distribution (Gaussian noise), with its error budgeted against the
detector's sd. Code: `walk.window_null` / `sphere_walk_null`, `sampled_map.py`,
`Transform.null_map_sampler`, `EngineOptimizer.confinement_null` / `confinement_statistic`.

**Derivation.**
- *Mean, exact walk on the sphere (high-dimensional limit).* The unit steps' Gram matrix is derived:
  inputs from the momentum filter truncated at the first gradient (h_0 = a, h_j = c r^j), with
  <in_i, in_k> = c r^d (a + c s_i), |in_i|^2 = a^2 + c^2 s_i, s_i = r^2 (1 - r^(2i)) / (1 - r^2)
  (exact from step 0, so no settling assumption), then G_ik = f(rho_ik) (the transform's map). With
  p_k = (<x_k, u_j>)_j and q_k = <x_k, x_s>, the executed step and retraction give exactly
  n_k^2 = 1 - 2 a_k p_k[k] + a_k^2, p_{k+1} = (p_k - a_k G_k) / n_k, q_{k+1} = (q_k - a_k p_s[k]) / n_k,
  theta^2 = arccos(q)^2, at the executed angles a_k = ratio x eta_k (DoG's varying angle included) and the
  tangent factor sqrt(1 - 1/D) (leading finite-size term). History before the window is kept back to
  r^lag < 1e-6. The old arccos(exp(-Theta^2/2)) bending is right only to second order: coherent stretches
  follow great circles (cos Theta), and the fourth-order terms differ by Theta^4 / 12 (at Theta ~ 1, the
  old reference is 1-6% high; tests/test_confinement_null.py).
- *Statistic.* Each matrix's angle^2 over its own null; ratios combined with inverse-variance weights;
  1 on pure noise. Its sd: sqrt(1 / sum_m 1 / s_m^2), independent matrices.
- *Spread s_m^2 = Var theta^2 / E^2,* first order in the Gram matrix's sampling noise, modelled as
  normalised Gaussian vectors over D_m coordinates (Wishart): Var = (2 / D_m) tr(M A M A), M = d theta^2 /
  dA by the recursion's adjoint. Exactly normalised, momentum-coherent steps fluctuate less than
  sqrt(2 / D) (fully coherent: not at all). This is why the measured sd was below sqrt(2/D).
- *Muon's map, measured per shape.* The stated map tabulates the higher chaos at 128 x 128; at other
  shapes it is off by 1-3% (f(0.9): 32 x 32 -2%, 64 x 64 -0.5%, 32 x 96 +1.5%, 128 x 344 +3%). The map is
  measured on Gaussian pairs through the executed `orthogonalise` (vmapped) on a 0.05 grid, and refined
  until its standard error moves the statistic by < 0.1 null sd. The bound uses each matrix's map
  sensitivity sum_{i != j} |d theta^2 / dG_ij| / theta^2 (from the adjoint; 4-6 here). Square matrices
  need ~1 / (D e^2) samples: their steps' inner products fluctuate by ~1/sqrt(D) at any correlation.

**Validation on the shipped path** (`experiments/confinement_null.py`): pure-noise gradients through
`EngineOptimizer(lr_free=True, anytime=True)`, HyperP, window 100, a check every 25 steps, and the
detector re-armed after each firing.

| setting | checks | mean statistic | sd measured / derived (sqrt(2/D)) | firings |
|---|---:|---:|---|---:|
| width 1 (D = 115,200), 6 seeds x 10,000 steps | 2364 | 0.99930 | 0.00326 / 0.00334 (0.00417) | 3 (0.13%) |
| width 2, 3 seeds x 5000 | 582 | 0.99997 | 0.00183 / 0.00174 (0.00216) | 0 |
| width 1 depth x2, 3 seeds x 5000 | 582 | 0.99958 | 0.00241 / 0.00244 (0.00306) | 2 (0.34%) |

- Pooled: 5 firings in 3528 checks (0.14%; nominal Phi(-3) = 0.135%), against 0.9% before.
- After merging the transforms refactor, the code reproduces these runs bit for bit (3 seeds x 3000 steps).
- Per matrix kind, moved / null is 0.997-1.002 everywhere; the old reference ranged 0.993-0.995 (width 1)
  and up to 1.013 (width 2 MLP). The residual is the measured maps' sampling error, inside its budget.
- Isolated (batched independent matrices, constant angle), sim / exact:
  - Gaussian normalised steps 64^2: 1.0007 +- 0.0003, spread 0.0190 vs 0.0189 derived;
  - Muon 64^2: 1.0001 +- 0.0003, spread 0.0195 vs 0.0193;
  - Muon 128 x 344 (map error 1e-4): 1.0001-1.0005 +- 0.0002, spread 0.0054 vs 0.0056.
- Lessons on the way:
  - With the 128^2 table, width 1 averaged 0.9998 only by cancellation (attention -0.35%, MLP +0.12%).
  - Measured maps on a sparse 8-point grid at a fixed error 5e-4 gave width 2 a -0.19% bias and 3.4%
    false triggers. Two causes: chords of the convex correction, and map errors amplified 4-6x by the
    walk.
  - The precision needed scales as 1 / sqrt(D), so any approximation in the null must shrink with model
    size (below).

**Firing** (`experiments/confinement_fire.py`, CPU, TinyStories bytes, the shipped optimizer).
- It fires at different times for different settings, after its first possible check when the window
  allows.
- Window 50, checks every 10 (first possible check: step 110). The statistic at 110 is 1.02-1.56
  (coherent drift), then falls.
  - Fixed batch: width 1 fires at 120-150; width 2 at 120-130.
  - Stream (real task): width 1 at 120; width 2 at 140 (3 seeds each).
- Default window 100 (first possible check: 175).
  - Stream, widths 1 and 2: fires at 175 in 6/6 runs, the same step as the old criterion on the same
    trajectory (width 1 statistic 0.86-0.89, ~35 sd below 1).
  - Fixed batch: 175, 175, 250 (batch 4); 175 x 3 (batch 16).
- Width 4, stream, one seed: fires at 225, where the old criterion (biased low) would have fired at 200.
- Caveat: with the default window the real-task onset (~120-140, from the window-50 runs) comes before the
  first possible check, so at width 1 the default fires at its first opportunity. The window-50 runs are
  the evidence that it detects something. The exact null no longer needs the settle delay (todo).

**Open.**
- The null sd shrinks as sqrt(2/D), so the mean must be right to ~0.1 sd = 0.03% at width 1 and ~0.005%
  at d_model 512.
- Remaining approximations, each to be re-checked as D grows:
  - the Wishart spread model (Muon's per-pair fluctuations are larger; measured sd within +-5%);
  - the O(1/D) mean terms beyond the tangent factor;
  - the shape-wise measured map (cost ~1 / (D e^2) samples per shape; GPU at scale).
- Real confinement moves the statistic by 2-15%, so a coarser threshold would lose nothing. A
  theory-derived floor on the null's own accuracy is the open design question (todo).

## 2026-10-02 — Generality refactor: fixes (registry)

The primitive registry (todo P0.1 step 6: `tensor_engine/primitives/`, one class per op kind) is a pure
restructuring: both behaviour dumps are byte-identical through stages 1-3. The deliberate behaviour changes,
each with a test:

- **Tied weights under unit scaling get a base gain per use.** `GraphModel`'s unit-scaling base multiplier was
  per parameter (the last use won), so a tied embedding (one-hot ids select a column: base gain 1) and head (a
  CLT sum over the stream: 1/sqrt(fan-in)) shared the head's gain, and the embedding started at 1/sqrt(base d)
  instead of unit scale. Now each use multiplies by its own base gain (`GraphModel.use_multiplier`). Two related
  fixes: the base gain of a transposed (tied) use sums over the use's side (the weight's out dims), not its
  in dims (it was 1/sqrt(vocab) for a tied head); and the init-RMS prediction reads a shared weight's base std
  from the use it is initialised at (`Context.init_op`), as the executor draws it. Measured on the dump's
  `deep_tied` model (width 2, vocab 4096): mu-P gauge head RMS 2.82, predicted 2.83 (was predicted 0.5); unit
  gauge embedding 0.99 (was 1/sqrt(base vocab): 0.18 in the dump), head 0.71, both as predicted. Execution
  golden: only the `deep_tied` cases move (the unit-gauge runs, and the mu-P prediction of `unembed`). Untied
  graphs are unchanged.
- **Frontend: a constant times the residual stream is refused.** `(x + f(x)) * c` was fused into the residual
  op's factor, which scales only the branch; the constant rescales the whole stream at every block (a
  depth-dependent scale the engine does not model), so it is now a `FrontendError`. Fusion into a producer
  now requires its factor to scale its whole output (`Primitive.output_factor`: linear, contract, scale). No
  traced model in the goldens does this.
- **A size-changing `Graph.slice` is refused by the executor** with a clear `NotImplementedError` (it failed
  in a reshape): the slice records neither which features it keeps nor which positions it folds in.
- **sin keeps parity (provenance).** The init-parity analysis treated only tanh and the identity as odd
  (`provenance.ODD_ACTS`); each activation now declares its oddness (`Activation.odd`, checked against torch),
  and sin is odd. This changed in the registry's stage 1 commit (7a5ebd7), which should have been a pure
  restructuring; no golden graph has sin on a coherence path, so the dumps did not move. It matters for a tied
  head reading an even function of its own embedding: for h * sin(h) the head's init contraction is a CLT sum
  (E[w^2 sin w] = 0), forward n^-1/2, where the old reading (sin mixed) said coherent, forward 1
  (`tests/test_provenance.py::test_odd_activations_keep_parity_sin_included`).
- **A convolution is refused by the executor** (it contracted its kernel window with the positions axis); a
  derivation through an activation at an exact zero no longer imports torch (declared `zero_at_zero` /
  `flat_at_zero`, checked against torch).
- What still names op kinds or attrs outside the primitives, and why: the IR-wide multiplier convention
  (``factor`` / ``free_axes`` attrs: `Graph.free_scales`, the solver, the executors); the residual's ``stream``
  attr, which nothing reads but the goldens and the Lean rule-model serialisation print; the frontend's
  torch-function table (the translation itself); `claims/coefficient_certificates.py` (the formalization
  team's); the nGPT residual stays a variant of the residual primitive (norm o lerp is not a pure composition:
  the per-block renormalisation removes the depth bound, and the stream would need a stream norm op).
- `validate.measure` draws every graph input from its encoding and the targets from the loss input
  (`positions=` for a growing sequence), so dense-input graphs can be measured; the existing callers draw
  the same random numbers as before.
## 2026-10-02 — SOAP's rank-one conformance failure is floating-point noise above a too-small damping

The SOAP conformance failure (refactor entry below: every per-step change ~ width^1.5-2.1 at batch 1 x 1 position)
is neither a rule error nor an eps-placement bug. The harness ran every transform at base eps 1e-12, far below
what float32 resolves; SOAP's rank-one step is the one rule that needs the damping above the arithmetic's noise.
Measured (MLP of the test, widths 64-1024, 4 seeds; single matrices n = 32-512; scripts in the session scratchpad):

- **eps is applied as derived.** `Rotated.eps` tracks ||G||_F (the single rotated coordinate, claims.ROTATED_DAMPING);
  the executed eps / ||G||_F is width-independent (hidden matrices 3.3e-13..4.6e-13 at every width), and `_soap`
  adds it where the claim says (sqrt(v) of the rotated second moment; the eps added to L, R before `eigh` does not
  change the bases). The test reaches t = 1 only, so the bases are fresh and `every` plays no part.
- **In exact arithmetic the claim holds.** float64 on an exactly rank-one G (or the MLP's one-hot-input W_in) gives
  ||u||_F = 1.000 at eps / ||G||_F down to 1e-12.
- **The float32 gradient is not rank one.** G = fl(delta h^T) is rank one only to ~1e-7 relative (each entry is
  rounded separately). Running the SOAP step in float64 on that gradient still gives ||u||_F ~ n/2 at eps / ||G||_F
  ~ 4e-13 (W_h1: 29 at n = 64, 475 at n = 1024): Adam is scale-invariant per coordinate, so every rounding-noise
  coordinate above eps becomes O(1), i.e. Adam's dense limit. No executor change can remove this.
- **The float32 rotation adds more.** Off-lead rotated coordinates reach 1.5e-7 ||G||_F (eigenvector roundoff along
  the leading row / column), and the first moment and the second moment are rotated by separate roundoff paths, so on
  noise coordinates |m_rot| / sqrt(v_rot) is a ratio of independent noises: measured up to 1e3-2e4 (float64: 1e-3).
  Executed ||u||_F at eps / ||G||_F = 1e-12: 660 (n = 32) -> 7000 (n = 512) on a single matrix; 3e2-7e4 in the MLP.
  This is the width^1.5-2 growth the test saw.
- **The base eps sweep** (float32, as executed; off = checks beyond 0.15):

  | base eps | eps / ||G||_F (hidden) | executed ||u||_F (W_h1, n = 64 -> 1024) | off |
  |---|---|---|---|
  | 1e-12 | ~4e-13 | 4e2-1.5e3 -> 1.2e4-2.9e4 | 8 |
  | 1e-8 | ~4e-9 | 10-13 -> 43-50 | 6 |
  | 1e-6 | ~4e-7 | 1.1-1.3 -> 1.7-2.0 | 0 |
  | 1e-4 | ~4e-5 | 1.000 -> 1.000 | 0 |

  At 1e-6 the test passes but the step still carries junk growing with width; it is invisible to this test because
  it lies in the null space of the single input (the rotated bases' other directions are orthogonal to it).

**Fix (validation harness, not engine).** `validate.measure` takes `base_eps`, default `validate.BASE_EPS = 1e-4`
(~1e3 x float32's unit roundoff, still negligible against every rule's damped quantity); the SOAP xfail is removed
and every executed transform passes `test_mlp_width`. `tests/test_calculus.py::
test_soap_rank_one_step_needs_a_damping_above_the_arithmetic_noise` pins the mechanism (float32 at 1e-13: ||u||_F >
10; at 1e-4: rank one, norm 1; float64 on an exactly rank-one G: norm 1 at both). Rules, claims and the executor
are unchanged; the behaviour dumps are unchanged.

**Established:** the rank-one SOAP rule needs eps / ||G||_F well above the arithmetic's unit roundoff (float32:
>~1e-5 for a clean step at n <= 1024). It is a precondition on the O(1) base constant, not an exponent error.

**Not established / open:**
- Whether to state it in the engine (a `Stated` assumption on two-sided `Rotated` at rank one, like
  `FLAT_SPECTRUM`) or guard it in the executor (a damping floor at the arithmetic's resolution; a floor of
  u ||G||_F alone still leaves junk growing ~n^0.25, so a clean floor needs ~sqrt(n) u ||G||_F, which starts to damp
  genuine dense coordinates at n ~ 4096 in float32). Left to the lead.
- The SOAP transfer runs (`experiments/calculus_transfer.py`) use base eps 1e-8, i.e. eps / ||G||_F ~ 4e-9, below
  float32's resolution. With full-rank statistics this matters only where the rotated gradient has coordinates
  below ~1e-7 ||G||_F (early steps, rank-deficient batches). Whether it contributes to SOAP's measured spread or
  drift is untested (a rerun at base eps 1e-5 would tell).

## 2026-10-02 — Generality refactor: transforms own their semantics; roles from structure

Steps 7 and 8 of the refactor (todo P0.1). Behaviour changes, each deliberate; everything else reproduces the
behaviour dumps byte for byte.

- **Each transform states its vector rule; Adafactor's vectors keep power 2.** `Chain` chose the vector rule by
  `isinstance` and rebuilt `Elementwise(damped=...)`, dropping `power`, so Adafactor's biases and gains got Adam's
  eps (~ g) instead of Adafactor's (damping added to v ~ g^2: eps ~ g^2, twice the exponent). Now
  `Transform.vectors()`: SGD -> SGD, the elementwise family -> itself, Muon / Shampoo / SOAP -> Adam, a graft -> its
  norm's. Adafactor is not executed, so no run changes; its derived vector eps does (no dump covers it).
- **Sphere vectors follow the inner optimizer's vector rule, not Adam's.** `Sphere` hard-coded `ADAM` for vectors
  (lr, eps, noise powers, execution). Now they run `direction`'s vector rule, unconstrained: unchanged for every
  preset (HyperP / nGPT / synthesis use Muon or Adam, whose vector rule is Adam). `Sphere(LION)` vectors now take
  sign steps (no eps), `Sphere(SGD)` vectors SGD's lr (mu - grad) instead of Adam's. Execution dump: the
  `sphere_lion_rows` cases' vector groups run Lion (their training losses and parameters change); no other case.
- **Param groups carry the transform.** `torch_bridge.param_groups` / `torch_optim.update_config` put the
  transform itself in each group (`transform`, a frozen dataclass; a stored-transposed matrix gets
  `Transform.transposed()`, e.g. Shampoo's swapped exponents) instead of an executor name plus `transform_args`;
  `EngineOptimizer` / `ChainOptimizer` / `walk` call the transform's own `execute` / `momentum_filter` /
  `correlation_map`. A parameter off any manifold now reports `per="matrix", step="raw"` (it reported its Sphere's
  settings, which `EngineOptimizer` ignores when `sphere=False`). Execution dump: every group line changes in
  presentation only (checked mechanically: same lr / eps / sphere / side / out_ndim, the transform is the old
  executor with its arguments, per / step differ only for groups with `sphere=False`).
- **Hand-built groups that name no transform still run Adam** (`torch_precond.LEGACY_DIRECTION`): protected tests
  (`test_claims_schedules`, `test_programs_training`) build such groups. The engine's own groups always carry their
  transform.
- **Assignment by geometry, not by role.** `calculus._is_hidden` and `Sphere`'s input test are replaced by
  `param_geometry`: each parameter's operator geometry (the input's norm, "ℓ1" for a one-hot / position-index lookup
  else "RMS", and which scaling axes its fans grow along; a tied matrix has its stored fans). No role labels: a
  `calculus.Assignment` is an ordered list of (predicate on geometry, optimizer, manifold or None), first match
  wins, and the HyperP / nGPT / synthesis presets in `geometry.py` are such lists; `Sphere(direction, edge, per, step,
  exclude_input)` builds the same predicates (vectors -> direction's vector rule; a fixed fan-in -> edge, off the
  sphere if `exclude_input`; both fans growing -> direction; any other matrix -> edge). This reproduces the
  pre-refactor treatment exactly (derivation dump identical to before the branch): LoRA's A (d -> r) is treated like a
  head (AdamH on the sphere under HyperP), B (r -> d, zero init) like a stem, a router (d -> experts) like a head,
  HDiT's `time_in` (dense input of growing width) like a hidden matrix, and ViT's patch projection, ResNet's stem and
  one-hot embeddings (fixed fan-in) stay off HyperP's sphere. (An intermediate commit on this branch derived
  input / hidden / readout roles from data flow; replaced, by design: treatment follows the operator's geometry.)
- **Transforms state their assumptions** (`Transform.assumes`, `assumptions.Stated`): `Orthogonal` declares the
  flat singular spectrum over its rank (`calculus.FLAT_SPECTRUM`, "Two unstated assumptions" below), a graft its
  components'; `derive_for` adds those of the transforms the trained parameters run to `Derivation.stated`
  (deduplicated). `Rotated` rejects a spread outside [0, 1] on either side. No exponent changes.
- **Review fixes (no rule changes; execution unchanged).**
  - Execution settings are the transform's fields: Muon's `momentum`, Shampoo's / SOAP's `stat_beta` and `every`
    (defaults as before). `EngineOptimizer(momentum=...)` (default 0.95 as before; None keeps the transform's own)
    or a group's `momentum`, `ChainOptimizer`'s keywords and `chain_direction` set them where a transform has them
    (`calculus.with_settings`). Execution dump: the group lines' transform reprs gain these fields (presentation
    only).
  - Executed transforms come from one registry (`Transform.variants`, `calculus.executed_transforms`): the by-name
    entry points (torch-free, in `calculus`), the behaviour dump and the conformance test read it.
  - `EngineOptimizer.state_dict()` is plain data again (the transforms are kept out and re-attached on load; it had
    become unloadable with `torch.load(weights_only=True)`); same for `ChainOptimizer`.
  - The TP limit's updates are per-transform rules (`Transform.limit_rule`, `tp/limits.py`), with momentum taken
    from the transform's own filter; no type table.
  - A group naming a direction that contradicts its transform, or carrying a ChainOptimizer `kind`, is refused; one
    naming nothing still runs Adam, now with a DeprecationWarning.
  - `Grafted` keeps its direction's rank cap and transposes both parts; Orthogonal(rank="one") states no flat-spectrum
    assumption, full-rank Shampoo / SOAP state the flat gradient spectrum they rely on (`FLAT_GRADIENT_SPECTRUM`).
- **SOAP fails conformance at a rank-one gradient** (found by running the MLP width conformance check on every
  executed transform): at batch 1 x 1 position every per-step change grows like width^1.5-2.1 in the executed
  SOAP, where the engine predicts width^0; SGD, Adam, Lion, Muon and Shampoo pass. Not investigated (suspect:
  Adam on rotated coordinates whose gradient is numerically zero, divided by the tiny eps 1e-12 used there).
  `tests/test_conformance.py` marks it as an expected failure. **Resolved** (entry above: float32 noise in the
  gradient and the rotation above a damping of 1e-12; the harness now runs at base eps 1e-4 and SOAP passes).
- **Frozen rules re-frozen** (`tests/golden/execution_rules.json`): only Adafactor's vector eps (power 2, above) and
  `Sphere(LION)`'s vector eps (now none) change; in the execution dump the `sphere_lion_rows` vector groups lose
  their (unused) eps.

## 2026-10-02 — Unrolled maximality order: a stream's change before the block that reads it

**Change** (supersedes the open question of the entry below). Maximality stays lexicographic and upstream-first, but
in the order of the unrolled network: a residual stream's ops are one representative block standing for all L, and
blocks 2..L read the change earlier blocks' updates made, so the stream's per-step change (`Var("S", stream)`) is
maximised where the stream starts, before the block's own variables (`solve._objective_order`). It must be attained
by the stream's own update terms: `_solve` lowers it to the evaluated change (or drops it when nothing changes the
stream, e.g. all frozen). Where graph order already attains every stream's maximal change the optimum is the same,
and `derive` keeps graph order (the lexicographic solves, hence the certified LP sequences, are then unchanged).
Stated in graph terms only (streams, the representative block); rules.py unchanged. Also: a pretrained parameter's
pretraining derivation now takes only the pretrained parameters' `init` entries (an init chosen for a trained
parameter, e.g. an adapter, is not part of the base's pretraining), and `evaluate` skips the stability check of a
stream nothing changes (it compared None).

**Behaviour.** Derivation dump (`tools/behaviour_dump.py derivation`, every all-trained graph x optimizer x
assumption set x gauge): byte-identical. Execution dump: identical. Solver certificates (`tests/test_claims_solver.py`):
current, byte-identical. Coefficient certificates and the non-Lean rulecheck differential: pass. Only graphs with
frozen parameters change. Traced LoRA GPT (`experiments/lora_pretrained_rules.py`): fresh-frozen, pretrained-frozen
(`pretrained=True` or `ADAM`) and fully trained bases now give the same adapter rules, Adam: every A sigma n^-1,
lr n^-1, eps L^-1; c_attn.B / c_fc.B lr 1, eps L^-1 n^-1; c_proj.B / c_out.B lr L^-1, eps n^-1; logits change O(1);
the lazy set equals the fully trained graph's. HyperP: A lr (angle) 1, B as Adam's. The frozen head keeps n^-1.
`experiments/xarch_common.engine` now traces the LoRA base `pretrained=` the optimizer of the preset that pretrained
it (`PRETRAINING = "mup"`, Adam; `xarch_pretrain` uses the same constant).

**Validation** (3 seeds each; slopes of log RMS change vs log width).
1. *Adapter stack at finite width* (`experiments/frozen_adapter_widths.py`, widths 64-1024, 12 steps after a 20-step
   pretraining of the base; GraphModel + EngineOptimizer). The engine's rules now give logits -0.53±.08 (step 1, the
   degenerate first step: B = 0 gives A no gradient) -> -0.21±.09 (step 4) -> -0.01±.03 (step 12), stream -0.03±.05,
   later blocks' A outputs -0.06 .. +0.00, the same numbers as the A-pinned arm of the entry below (the same rules).
   The previous order, reproduced by pinning A at n^-1/2 (`tp_frozen_order`'s "upstream-first"), still gives
   logits -0.45±.05 at step 12 (engine -1/2), and the LoRA+ rates on it (B lr 1) blow the later A outputs up
   (+0.46 .. +0.64; spectral bound n^1/2 attained) — both reproduce the earlier numbers exactly. On a fresh-frozen
   base the stream now moves by O(1): stream +0.01±.03, logits -0.08±.01 at step 12 (was -0.5 for the stream).
2. *Traced LoRA GPT, per-step* (`experiments/lora_coord_check.py`, the muP-pretrained xarch bases, widths 128-1024,
   AdamW 2^-8): logits -0.66 / -0.42 / -0.24 / -0.06±.04 at steps 1 / 2 / 5 / 10 (engine 0), ln_f -0.13±.01 at step
   10; the previous order (A pinned n^-1/2): -0.53±.02 (engine -1/2), ln_f -0.70; fresh-frozen base: ln_f -0.05±.01
   (was -0.50), logits -0.28±.02; null (everything trained, muP): logits +0.10±.07.
3. *Traced LoRA GPT, shipped path* (`experiments/xarch_coord_check.py --task lora`, `make_arm`, depth 4, widths
   128-1024, batch 16, total change after N steps with the arms' warmup / cosine schedule):

   | arm | logits N = 10 / 40 / 100 | ln_f N = 40 / 100 | adapter outputs at N = 100 |
   |---|---|---|---|
   | mup | -0.15 / -0.11 / -0.08 | -0.01 / +0.01 | -0.38 .. +0.30, except the last block's c_out A / B: -0.98 / -1.07 |
   | hyperp | -0.16 / -0.08 / -0.10 | -0.01 / +0.01 | -0.37 .. +0.28, except the last block's c_out A / B: -0.95 / -1.07 |
   | null: plain GPT, all trained (`--task gpt`) | mup +0.00 / -0.02; hyperp +0.05 / -0.06 (N = 10 / 40) | | |

   The logits' and the stream's change are width-independent to within ~0.1 of the null after 40 steps (the first
   steps are the degenerate onset), and no adapter output grows faster than +0.3 (the null's worst module: +0.24).
   The last block's c_out adapter changes ~n^-1 slower than predicted; it does so in every arm of the earlier runs
   too, including the fully trained muP null (-0.75 / -0.87 at 10 steps), so it is not the order: unexplained (todo).
4. *Frozen-readout MLP, TP limit* (`experiments/tp_frozen_order.py`, Adam and SGD, 3 seeds): unchanged (no stream),
   58/58 orders agree in all 12 runs for upstream-first and readout-first.

Evidence that settled it (entry below): the engine's previous derivation was self-consistent but lazy (logits
-0.53 on the adapter stack, -0.53 on the traced LoRA GPT, all its exponents measured), the A-pinned / unrolled rules
reached -0.01 / -0.06, LoRA+ rates on the CLT-init A blew up as the spectral bound says, and the TP calculator cannot
represent the fixed-rank CLT intermediate A x (its LLN limit is 0, so in the limit the adapters never move).

**Not established.** The GPU reruns (LoRA lr-free and transfer) with these rules. The last block's c_out anomaly.
`MAX_STREAM_ITERATIONS` = 20 (shared with the Lean sweep model) can stop a slowly converging stream early: the
evaluation now says "did not reach a fixed point within 20 sweeps" instead of "grows without bound"; a contrived
graph needing ~40 sweeps (`tests/test_stream_sweeps.py`) gives a stream change short by n^5/2 at 20.


## 2026-10-02 — Pretrained frozen parameters; upstream-first order inside a representative block

**Change.** `Graph.freeze(*names, pretrained=True)` (or `pretrained=<optimizer>`, the optimizer it was trained
with); the frontend takes `trace(..., pretrained=...)` for its requires_grad=False parameters. A pretrained frozen
parameter has scales (sigma, no update, grown): sigma and grown = mu are read off a copy of the graph in which it is
trainable (`solve._pretraining`, under the declared optimizer if given), sigma pinned (it is the pretraining init),
grown acting like an update (aligned), as for any trained parameter (`ParamScales`; training lasts O(1) steps on the
derivation's axes). `Derivation.pretraining` records them. A pretrained zero-init parameter is allowed (its grown
part): onset does not count it as a structural zero, and the frontend keeps a frozen zero bias when pretrained.
rules.py unchanged. Check: on the traced LoRA GPT the pretraining derivation reproduces the plain GPT's (sigma, mu)
for all 17 base parameters (the adapters' presence changes none of them). Tests: `tests/test_frozen.py`.

**LoRA adapter rules** (traced `lora_gpt`, width n, depth L; `experiments/lora_pretrained_rules.py`). Adam, muP gauge,
sigma / lr / eps:

| adapter | fresh-frozen base | pretrained-frozen base | fully trained |
|---|---|---|---|
| c_attn.A, c_fc.A | n^-1/2, n^-1, L^-1 | n^-1/2, n^-1, L^-1 n^-1/2 | n^-1, n^-1, L^-1 |
| c_proj.A, c_out.A | n^-1, n^-1, L^-1 | n^-1/2, n^-1, L^-1 n^-1/2 | n^-1, n^-1, L^-1 |
| c_attn.B, c_fc.B | 0, 1, L^-1 n^-1 | 0, n^-1/2, L^-1 n^-1 | 0, 1, L^-1 n^-1 |
| c_proj.B, c_out.B | 0, L^-1 n^-1/2, n^-1/2 | 0, L^-1 n^-1/2, n^-1 | 0, L^-1, n^-1 |
| lm_head (sigma) | n^-1/2 (frozen) | n^-1, grown n^-1 (frozen) | n^-1 (lr n^-1) |
| logits' change | 1 | **n^-1/2** | 1 |

HyperP (`Sphere(MUON, edge=ADAM, exclude_input=True)`): the same sigmas and B rules; A's lr (an angle): fresh
n^-1/2 (c_attn, c_fc) and 1 (c_proj, c_out); pretrained n^-1/2 for all four; fully trained 1. A base pretrained with
Adam and fine-tuned with HyperP (`pretrained=ADAM`, the xarch setting) gives the same rules as `pretrained=True`.

**Why the pretrained base is lazy, and whether upstream-first is the right order.** Nothing upstream of the first
block moves (frozen embeddings), so upstream-first gives A (ordered before B in the representative block) its CLT
init n^-1/2. The same rule then holds in blocks 2..L, whose A reads the stream's change with spectral gain n^1/2, so
the stream's change is capped at n^-1/2. A fresh frozen head can then take its CLT init n^-1/2 and the logits still
change by O(1); a pretrained head keeps its n^-1 and they change by n^-1/2 (the engine's `lazy()` lists the whole
stack). Settled by experiment (validation only):

1. *Frozen readout MLP, TP limit* (`experiments/tp_frozen_order.py`: 3 tanh layers, W_out frozen fresh; Adam and SGD,
   3 Monte Carlo seeds, 3 steps). Upstream-first (W_out sigma n^-1, every hidden change O(1), logits O(1)) and the
   alternative "readout first" (W_out pinned at its CLT n^-1/2; the solver then shrinks W_h2 to sigma n^-1, mu n^-3/2:
   h2 is n^-1/2 at init and changes by n^-1/2) both agree with the limit on all 58 orders in all 12 runs. So with a
   fixed readout and an unrolled graph, upstream-first is the maximal choice; readout-first sacrifices the last hidden
   layer. The frozen readout acting on the hidden change it drove (Delta h ∝ W_out^T g) is the transpose-reuse case:
   the limit gives W_out Delta h ~ n^0 with sigma n^-1, the spectral gain (`claims.TRANSPOSE_REUSE_ACTION`,
   `propagation_gain` "spectral"), not CLT (n^-1/2). Also unrolled: two sequential adapters in a plain MLP get
   A1 n^-1/2, B1 lr 1, A2 n^-1, everything O(1).
2. *Adapter stack, TP limit: not representable.* LoRA's A at its CLT init makes A x an O(1) Gaussian fluctuation whose
   LLN limit is 0, so in the limit B's first gradient and A's are exactly zero and no adapter ever moves (Adam and SGD,
   3 seeds); at finite width Adam turns the n^-1/2 gradient into an O(1) step. (Frozen Gaussian matrices also show
   ~N^-1/2 Z-dot regression noise on a repeated input.)
3. *Adapter stack, finite width* (`experiments/frozen_adapter_widths.py`: residual stack, 3 blocks, of
   tanh(W_up + B A) -> W_down + B A between a frozen embedding and unembedding; base pretrained 20 steps, then 12 adapter
   steps; GraphModel + EngineOptimizer, Adam; widths 64-1024; 3 seeds; slope of log RMS change per step vs log width,
   mean ± sd over seeds):

   | parameterization | logits s1 / s4 / s12 | stream (block 3) s12 | later blocks' A out s12 | engine |
   |---|---|---|---|---|
   | engine, upstream-first (A n^-1/2, B lr n^-1/2) | -0.53±.08 / -0.54±.08 / -0.45±.05 | -0.48±.04 | -0.08 .. -0.15 | -1/2, -1/2, 0: all match |
   | A pinned n^-1 (solver gives B lr 1) | -0.53±.08 / -0.21±.09 / -0.01±.03 | -0.03±.05 | -0.06 .. +0.00 | 0, 0, 0 |
   | engine sigmas, B lr raised to 1 (LoRA+ rates) | -0.03 / +0.07 / +0.18±.12 | +0.35±.07 | +0.46 .. +0.64 | violations: +1/2 on A |
   | fresh-frozen rules on the pretrained base | -0.12 / -0.13 / +0.02 | +0.01±.05 | +0.26 .. +0.31 | violations |
   | null: everything trained (muP) | -0.11 / -0.06 / -0.08±.01 | -0.03±.01 | -0.13 .. -0.25 | 0 |

   Every exponent the engine claims for its own (lazy) derivation is measured. Pinning A at n^-1 gives exactly the
   fully trained adapter rules, and after one degenerate step (B = 0 gives A no gradient, and A x is n^-1/2) every
   slope converges to the null's: the logits change by Theta(1), every layer is maximal, nothing blows up. Raising B's
   lr with A at its CLT init blows the later blocks' A outputs up like n^1/2, as the spectral bound says: Adam's sign
   aligns Delta h with the next block's A^T u, so the spectral gain is attained.
4. *Traced LoRA GPT* (`experiments/lora_coord_check.py`: the muP-pretrained xarch bases, widths 128-1024, depth 4,
   Python-source batches of 8 x 128, AdamW at base lr 2^-8, 10 steps, 3 seeds; per-step change on a fixed probe batch;
   slopes vs log width, engine's exponent in brackets):

   | rules (base) | logits s1 / s2 / s5 / s10 | ln_f (the stream) s10 |
   |---|---|---|
   | pretrained-frozen (pretrained) | -0.66 / -0.66 / -0.68 / -0.53±.02 [-1/2] | -0.70±.02 [-1/2] |
   | pretrained-frozen, A pinned n^-1 (pretrained) | -0.66 / -0.42 / -0.24 / -0.06±.04 [0] | -0.13±.01 [0] |
   | fresh-frozen (pretrained: the xarch setting) | -0.25 / -0.29 / -0.35 / -0.19±.01 [0] | -0.25±.02 [-1/2] |
   | fresh-frozen (fresh base) | -0.35 / -0.29 / -0.27 / -0.22±.03 [0] | -0.50±.01 [-1/2] |
   | null: everything trained, muP (pretrained) | -0.17 / -0.13 / -0.12 / +0.10±.07 [0] | +0.02±.05 [0] |

   The same picture on the real model and data: with the engine's pretrained rules the logits' change per step
   shrinks like n^-1/2 (lazy, as derived); with A at n^-1 it converges to the null's slope within 10 steps. Adapter
   outputs are noisier (the null's own slopes reach -0.5 .. -0.9 for the last block's c_out adapter); no arm blows up
   within 10 steps at these widths (the fresh rules' A growth seen in 3 only appears after ~8 steps there).

**Conclusion (established for the graphs above, 3 seeds).** Upstream-first is right on the unrolled network (TP).
Inside a representative residual block it is not: the block stands for blocks 2..L, whose stream-reading inits act on
the change earlier blocks' updates made, but upstream-first fixes them at the value only the first block can afford.
With a frozen embedding (any LoRA) that makes the derivation self-consistent but lazy (logits n^-1/2); the order of
the unrolled network (block l's B before block l+1's A) gives the non-lazy rules, which equal the fully trained
adapter rules. **Proposed solver change (implemented the same day, entry above; the tables in this entry are the
previous derivation, and its experiment arms are now `tp_frozen_order`'s "upstream-first"):** maximise in
the unrolled order for representative blocks: a stream's per-step change is maximised (as a lower bound, attained by
its own-update terms) before the init scales of the ops that read it; equivalently, rank "no lazy tensor" above init
maximality. It changes nothing where the derivation is not lazy (every trained graph). For the traced LoRA it gives
the "A n^-1" column (sigma n^-1 for every A, B lr 1 / L^-1) on a pretrained base, and on a fresh-frozen base too,
whose current rules keep the logits' change O(1) only through the head's CLT init while the stack is lazy (stream
n^-1/2, measured -0.50±.01 above). Until then, `derive(init={A: n^-1})` gives those rules.

**Not established.** HyperP was not coordinate-checked; the xarch LoRA lr-free and transfer runs still use the
fresh-frozen rules (`xarch_common.engine` traces without `pretrained`); free multipliers would be re-derived for a
fine-tuning graph although for a pretrained network they are part of its function (none occur in the traced models);
`rules.forward` ignores a pretrained random-init weight's grown part, so the pretrained head's init logits are reported
n^-1/2 (they are O(1)).


## 2026-10-02 — Frozen parameters

**Change.** `Param.trainable` (`Graph.freeze`; the frontend reads `requires_grad=False`). A frozen parameter has no
update variable: its scales are (sigma, no update, no grown part) in every channel, so the existing rules (unchanged)
give its effect on a change through its init part only (W·Δh, spectral / CLT, in the "local" channel). It gets no
lr / eps / wd / 1-beta (`Rule` fields None; multiplier and init kept), `GraphModel` creates it with
`requires_grad=False`, `param_groups` gives it no group, the TP limit never steps it, onset does not call it a
saddle, and provenance does not count it as trained. Frozen and zero-initialised is an error (identically zero); the
frontend leaves out a frozen bias that is exactly zero (e.g. a frozen LayerNorm's bias). Theory check: the TP limit
agrees with every order of the derivation (MLP depth 3, frozen hidden or readout matrix, SGD / Adam, 3 steps;
`tests/test_frozen.py`). Behaviour dumps: derivation unchanged; execution changes only in the traced LoRA graph.

**LoRA adapter rules** (traced `lora_gpt`, width n, depth L; before = base derived as trained). Adam, muP gauge:

| adapter | sigma before -> after | lr before -> after | eps before -> after |
|---|---|---|---|
| c_attn.A, c_fc.A | n^-1 -> n^-1/2 | n^-1 | L^-1 |
| c_proj.A, c_out.A | n^-1 | n^-1 | L^-1 |
| c_attn.B, c_fc.B | 0 | 1 | L^-1 n^-1 |
| c_proj.B, c_out.B | 0 | L^-1 -> L^-1 n^-1/2 | n^-1 -> n^-1/2 |

HyperP (`Sphere(MUON, edge=ADAM, exclude_input=True)`): the same sigmas and B rules; the sphere lr (an angle,
mu - sigma) of c_attn.A / c_fc.A goes 1 -> n^-1/2, c_proj.A / c_out.A stay at 1. The base matrices, embeddings,
norm gains and head leave the optimizer entirely (they had lr 1 on the sphere before).

Why: with the embeddings and base frozen nothing upstream of the first adapter moves, so A (width -> rank) keeps its
CLT init n^-1/2 (A x = O(1), LoRA's usual init); the Adam rates A ~ n^-1, B ~ 1 are LoRA+'s. Upstream-first
maximality then caps the residual stream's change at n^-1/2 (the next block's A acts on it with spectral gain n),
which sets the residual-output B's at L^-1 n^-1/2 and lets the frozen head take its CLT init n^-1/2, so the logits
still change by O(1), through W·Δh.

**Not established / open.** Nothing was rerun: the LoRA lr-free gap (~0.21) and the width-1024 transfer break are
still to be re-tested with these rules (the cross-architecture experiments pick them up through the frontend). The
derivation treats the frozen base as a fresh init (its sigma maximised); the experiments load a muP-pretrained base
(head ~ n^-1 plus a grown part). Pinning the base's sigmas to the plain GPT's (`derive(init=...)`) leaves the logits
changing only by n^-1/2 (lazy): the A inits still take precedence over the head. So for a pretrained base the rules
depend on modelling its grown part (`ParamScales(sigma, None, grown)`) and on whether upstream-first is the right
order when the readout is fixed (todo).

## 2026-10-02 — The confinement detector's null is miscalibrated by ~0.4%: false triggers ~6.5x too often

Found by a round-3 formalization claim (`confinement_null_spread`, now with proved tail bounds) and a
reviewer's simulation of the shipped path: pure-noise gradients through
`EngineOptimizer(lr_free=True, anytime=True)`, HyperP width 1, D = 115,200, 3 seeds x 3000 steps (342
checks). No code changed yet.
- moved / noise-walk has mean 0.9957 +- 0.0004: the reference walk is biased by -0.44% (per matrix
  -0.6 to -0.9% for attention, -0.2% MLP, -0.1% head).
- The null's sd is 0.0034, below the code's sqrt(2/D) = 0.0042 (orthogonalised steps fluctuate less than
  iid Gaussian ones).
- Net: the 3-sigma threshold is only 2.4 measured sd below the null mean; false-trigger rate 0.9% per
  check (6.5x the intended 0.135%); first null firing expected after ~100 checks (~2500 steps). Without
  the bias the margin would be ~3.7 sd.
- Cause: the reference's calibration, not noise. The proved second-order error of the exp(-Theta^2/2)
  reference at this Theta is ~2%, larger than the 1.25% margin 3 sqrt(2/D).
- Secondary: the statistic sums unnormalised whole-matrix angles^2, so its effective dimension is
  D_eff = (sum theta_m^2)^2 / sum(theta_m^4 / D_m), 0.82-0.86 D here.
- Bearing on results: real runs confine at steps 175-275, far earlier than the null's ~2500 (about 7
  checks by step 275, so a false firing by then has ~6% probability). So the recorded firings are most
  likely real, but the detector's null must be fixed before longer or noisier runs rely on it.
- Fixed: see "The confinement detector's null, derived exactly" (above).

## 2026-10-02 — Two unstated assumptions found by formalization: spread attention and a flat update spectrum

Both are found and proved in round 3 of the formalization (independently reviewed). Neither is a bug at
init; both are assumptions the rules make silently. No engine change yet.

**Softmax derivative assumes spread attention.** The rules read the softmax derivative's exponent as
v - keys for any input whose score exponent is <= 0.
- Proved (Lean `softmax_derivative`, any scores): sum dS^2 <= 1/4 sum dP^2; the worst-case gain is
  Theta(p_max (1 - p_max)), with lower bound (P_k (1 - P_k))^2 for a unit gradient on key k.
- With p_max = K^-mu (a score gap ~(1 - mu) ln K, invisible to exponents) the worst-case exponent is
  v - mu keys. For dP independent of the scores (as at init) gain^2 ~ sum P^2 / K, set by the effective
  number of keys K_eff = 1 / sum P^2.
- So the rule holds when K_eff = Theta(K): at init with Theta(1) Gaussian scores it does (constant
  e^{sigma^2/2}, measured 1.65 at sigma = 1). It under-estimates for mu < 1/2: sharp trained retrieval
  heads and attention sinks at long context are mu ~ 0 (measured slope ~ -0.5 instead of -1).
- Action: state the assumption (K_eff ~ K) explicitly; later, model K_eff (a probe-measured structural
  input, todo P2.12).

**Orthogonal (Muon) assumes a flat spectrum over the update's rank.** `calculus.Orthogonal` takes unit
singular values; the executed `orthogonalise` runs 5 Newton-Schulz steps after Frobenius normalisation.
- Proved: output singular values lie in [0.68, 1.21] once the normalised value t >= 0.0028.
- With a flat spectrum, output sigma <= 487 r^-1/2 as the rank r -> infinity, so the strict infinite-width
  exponent is -rank/2, not 0; in practice this needs r > ~4e5 (at n <= 4096 RMS output sigma is
  0.88-0.94, 1-6% below 0.68 for square Gaussian gradients).
- The practical gap is spectral decay. At n = 2048 with s_i = i^-a: a = 1 puts 75% of output singular
  values below 0.68 (RMS 0.57); a = 1.5 gives RMS 0.20 (median 0.013). So Muon's effective rank is set
  by the gradient spectrum's shape, not by min(R, fans).
- Action: record "flat spectrum over the rank" as an assumption of Orthogonal; the effective rank is a
  candidate probe-measured input, like SOAP's spread.

**SOAP's spread (note).** Exact for a rank-one gradient (separates per side). Theory gives s = 0 with fresh
paired eigenbases (distinct singular values) and s = 1 on a side with stale or generic bases; a flat
spectrum in eigh bases gives r^2 entries, not r. The measured (0.75, 0.2) is not fixed by theory: keep
`spread` structural, check each side is in [0, 1].

## 2026-10-02 — Cross-architecture validation (first results) and the measured duration exponent gamma

**Cross-architecture, lr-free** (`experiments/xarch_lrfree.py`; 3 seeds; test loss; constants selected on
validation; tuned arms swept per condition). Gap = anytime minus the best tuned arm.

| task | best tuned (arm) | anytime | gap | Prodigy (best of plain / cos) | AdamG (best) |
|---|---|---|---|---|---|
| ViT w128 d6, 3000 steps | 0.757 (hyperp) | 0.765 | +0.008 | 1.104 | 1.182 |
| ViT w512 d4 | 0.704 (hyperp) | 0.731 | +0.027 | 1.056 | 1.039 |
| ViT w64 d4 | 0.868 (hyperp) | 0.909 | +0.041 | 1.153 | 1.379 |
| ViT w128 d12 | (tuned pending) | 0.715 | | 1.057 | 1.133 |
| ResNet w64 d8 (CIFAR-10) | 0.387 (hyperp; acc 0.869) | 0.429 (acc 0.858) | +0.042 | 0.595 | 0.575 |
| LoRA w256 d4, 1000 steps | 1.498 (sp) | 1.706 | +0.208 | 2.936 | 2.077 |
| LoRA w1024 d4 | 1.391 (sp, lr at grid edge) | 1.613 | +0.222 | 3.226 | 1.926 |

- **Established (3 seeds):** anytime beats Prodigy and AdamG on every task, by 0.15-1.6 nats, including
  the settings where Prodigy is known to fail (ViT from scratch, LoRA).
- On ViT and ResNet it is within 0.01-0.04 of the best tuned baseline. The best tuned baseline is always
  the sphere geometry (HyperP), which beats tuned SP / muP AdamW by ~0.2-0.3 there. So most of the
  win over Prodigy comes from geometry, and the lr-free part costs 0.01-0.04 at 3000 steps.
- **LoRA is the exception.** The sphere geometry itself hurts (tuned hyperp 1.593 vs sp 1.498 at w256),
  and anytime trails tuned sp by ~0.21. Likely cause: the frozen base is derived as trained (todo P0,
  frozen parameters), so the adapters' rules and the sphere assignment are wrong for LoRA.
- The confinement detector fires at 200-275 steps on every task (it varies by seed and task, but
  within a narrow window). Averaging power r = 16 is selected almost everywhere (8 on two ResNet seeds).

**Cross-architecture, lr transfer along width** (val-selected; 3 seeds):
- ViT: muP drift +0.01 octaves per doubling, zero transfer regret 64->512; HyperP drift -0.28, zero
  regret; SP -0.99 (regret +0.63 at 512).
- LoRA: muP and HyperP transfer 128->512 with zero regret, then break at 1024 (muP: lr 2^-4 diverges,
  regret +1.18; HyperP +0.03). SP drifts -0.69. Same suspect: frozen base parameters.
- Caveat: LoRA w1024 SP's best lr 2^-7 is at the grid edge (2^-6.5 not run), so that baseline may be
  slightly under-tuned. (ResNet SP is bracketed: 2^-10.5 is worse on val than 2^-10.)

**Duration exponent gamma** (`experiments/peak_horizon.py`, width 128, cosine-to-0 tuned per T on a
quarter-octave grid, quadratic peak fit on validation, T = 1000, 4000, 16000):
- seed 0: gamma = 0.421; seed 1: gamma = 0.307 (mean 0.36, matching the earlier estimate; 2 seeds).
- So the tuned peak decays slower than the engine's T^-1/2, as the theory said. But the alpha sweep
  showed alpha = 1/3 decaying slower than this loses to alpha = 1/2 at 8000 steps. **The prediction
  alpha = gamma is falsified at the measured gamma**, not only at the guessed one. The noisy-quadratic
  model misses something about the anytime schedule (candidates: the averaging, which a per-length
  cosine does not use; the switch transient; gamma itself varying with T).

## 2026-10-01 — Tensor Programs limit: the engine's exponents hold; weight reuse breaks init independence

**Tool.** `tensor_engine/tp/` trains a graph in the infinite-width limit under the engine's rules:
NETSOR-transpose Z-variables by Monte Carlo (Gaussian conditioning for W / W^T reuse, Stein regression
for Z-dot), SGD / Muon updates as finite-rank outer products, Adam entrywise (TP IVb). Values are
series in r = width ratio, so it reports for each tensor and step the leading order and its
coefficient. `tensor_engine/provenance.py` does the same bookkeeping symbolically (parities per init
source, W^T history, exact-zero dataflow). Validation only.

**The limit is right** (`experiments/tp_convergence.py`, same batch, finite = GraphModel +
EngineOptimizer). MLP, 3 steps, max relative error over tensors of the change since init:

| r | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|
| SGD | 0.10 | 0.04 | 0.018 | 0.010 |
| Adam | 0.03 | 0.05 | 0.021 | 0.005 |

Muon matches to ~1% at r = 256 once the batch's targets are distinct. With repeated targets the
limit's gradient has rank 2. At finite width the r^-1/2 logit fluctuations add two tiny singular
directions, and Newton-Schulz boosts them by ~3.44^5 ~ 490x. Finite width then converges extremely
slowly (25% off at r = 256): Muon's update is not continuous at rank-deficient G.

**Engine vs TP** (`experiments/tp_engine_check.py`: 17 graphs x SGD / Adam / Muon, 3 steps;
forward / per-step change / gradient for every tensor, update size for every parameter; ~150-290
checks per run). Everything agrees, except:

- **Tied embeddings: init logits are O(1), not n^-1/2.** The transposed embedding acts on a stream
  holding its own column: an LLN sum, E[w_tok h] != 0, where the engine assumes a CLT sum. Measured:
  2.27 in the limit; finite width 6.1, 3.6, 2.8, 2.5 at r = 1, 4, 16, 64.
- **Shared query/key projection with growing head_dim: scores at init are O(1)** (1.59), not n^-1/2.
  E[q k] = E[a a'] != 0. The engine treats only `contract(a, a)` as coherent.
- **A wrong rule follows under unit scaling.** Requiring unit logits (tied) or unit scores (shared
  QK), the engine derives an n^-1/2 head / score multiplier from the CLT assumption. The quantity
  then grows like n^1/2: finite-width RMS 6.1 / 8.6 / 16.3 / 32.0 (logits), 2.0 / 3.3 / 6.0 / 11.6
  (scores) at r = 1 / 4 / 16 / 64. The default maximal-update rules are unaffected: there the LLN
  bound gives the same 1/n factor.
  **Resolved (2026-10-01, formal verification round 2):** the engine now derives init coherence from the
  graph (`rules.Assumptions.init_coherent` defaults to `provenance.init_coherence`); a coherent linear use
  reads `claims.LINEAR_INIT_COHERENT` (E[y] = k c n s², proved), a coherent contract reads
  `CONTRACT_SELF_DIAGONAL` (extended to E[a b] = ρ). Only change in the derivation dump: the tied head's init
  logits n^-1/2 → 1 (`deep_modern_tied_pos`, 5 lines). TP agreement: transformer_tied 183/183 (SGD, Adam),
  tied_unit_logits no longer blows up (183/183), shared-QK scores agree (145/156 SGD, rest noise).
- **Muon: hidden update entries are n^-1 in the limit, not n^-1/2.** At fixed batch x positions the
  update has rank B*P (the "flat" structure assumes rank ~ n). The learning rates and actions are the
  same. `Chain(Orthogonal(rank="one"))` agrees with the limit everywhere (MLP 71/71, transformer
  131/131). The default "flat" describes the B*P >> n regime, which TP's limit cannot test.
  Round 2: `Orthogonal(rank=...)` now takes a cap R (a Mono), the rank min(R, fan_in, fan_out) entering
  `flat_update_action` (any-rank identity proved); the default stays R ≥ every fan (dump unchanged);
  `Orthogonal(rank=Mono())` agrees with the limit everywhere.
- **Degenerate first steps are exact zeros, then the engine's order:**
  - zero-init readout: hidden features and their updates from step 2;
  - zero-init W_o: W_q / W_k / W_v / ln_attn from step 2;
  - a learned logit scale: from step 2 (its gradient sum g * logits vanishes with the init logits).

**Depth at infinite width** (`experiments/tp_depth.py`, SGD, engine-derived L^-1 multiplier): every
per-step change after 2 steps flattens to a constant (residual stream 0.3454 at L = 32, 0.3447 at
L = 64), as the engine's L^0 says. This is a short-horizon check: 2 steps.

**Derived alignment** (`experiments/tp_alignment.py`). Update alignment derived from provenance is
"aligned" for every matrix, optimizer and graph in the zoo, because each use's current input is
correlated with its own past inputs. That includes looped weights, tied encoder/decoder and
cross-attention. `delta_propagation` (spectral) and `activation_alignment` (aligned) are derived
equal to the defaults everywhere. The configured defaults that are wrong are the *init* coherence
cases above, and Muon's rank regime.

Not established:
- fluctuation (r^-1/2) corrections after init are not computed;
- depth only up to L = 64 at two steps;
- the B*P >~ n regime (Adam's P_eff dilution, Muon's flat rank) is outside TP's limit.

## 2026-10-01 — Generality refactor: fixes

Behaviour changes made while moving execution knowledge into per-transform / per-primitive registries
(`torch_precond.EXECUTORS`, ...). Each is its own commit; the execution golden
(`tests/golden/execution.txt`) moved only where stated.

- **ChainOptimizer's Muon now uses the engine's eps.** `torch_precond.chain_direction("muon")` called
  `orthogonalise` with its default eps 1e-7 instead of the group's eps, which `EngineOptimizer` passes
  (the `Orthogonal.eps` rule: eps damps the normalisation by ||G||_F and scales with the gradient). With
  one executor per transform the two paths now share the step, so ChainOptimizer runs the rule the
  engine derived. Affects only runs with ChainOptimizer(kind="muon") (`experiments/calculus_transfer.py`,
  `update_gain.py`); at their gradient sizes eps is negligible against ||G||_F unless the derived eps
  is large.
- **One meaning of "no first moment" for every transform.** `chain_direction` documented
  betas[0] = 0 as schedule-free's z step (no first moment), but Muon ignores betas[0] and kept its
  Nesterov momentum, while `EngineOptimizer` drops it under schedule-free. EngineOptimizer no longer goes
  through that convention (it passes `schedule_free` to each executor), and `chain_direction` now takes
  `schedule_free` explicitly, dropping the first moment of every kind. No caller passed betas[0] = 0
  for Muon, so no run changes.
- **lr-free: each sphere matrix's noise walk uses its own group's momentum filter.** Angle-DoG divided by
  one global walk: the EMA formula with beta = Muon's momentum if any sphere group ran Muon, else
  Adam's beta1 (an optimizer-specific branch), scaled to the derived walks at the calibration window.
  Now walk(t) is the RMS over the sphere matrices of each matrix's own filter walk
  (`walk.filter_walk`: its executor's momentum filter, lag correlation kappa r^d, in closed form),
  scaled to that matrix's derived walk at the window (`EngineOptimizer.walk`). The anytime settle time
  is the slowest filter's. Changes: HyperP's hidden matrices use Nesterov's kappa = 0.84 instead of an
  EMA's 1 and its Adam head beta1 = 0.9 instead of Muon's 0.95 (HyperP test model: walk(1) 0.81 -> 0.90,
  first angle ~9.5% smaller; equal at the window); Lion's filter decays with beta2, so its walk shape
  follows beta2 and its settle time is 300 steps, not 31. Pure-Adam spheres are unchanged (to rounding);
  groups that override betas / momentum now use their own. Assumptions kept: the correlation map's
  effect (orthogonalisation) is a constant factor over time, and the filter is stationary. Review
  measurement (64x64, pure noise, from init): the stationarity assumption is the larger error early on:
  the real walk from zero-initialised moments is below the stationary one by 6-15% (Muon, t = 2-50) and
  25-36% (Lion, t = 50-100); the walk theory applied to the finite filter (rho_ij of steps built from
  gradients 1..i) matches simulation within ~1% at every t and would remove the window calibration
  (open; not done here). Also open: DoG's displacement and walk are unweighted RMS over matrices,
  although each group steps at its own ratio x eta.

- **A stream's block count follows its own depth axis.** GraphModel's Shape.blocks ignored a stream's
  declared depth monomial and scaled every stream by ratios["depth"], so graphs whose streams grow along
  other axes (HDiT's depth_outer and depth_mid, multi-stack traces with stacks={...: axis}) were
  executed with the wrong number of blocks (always the base depth unless the axis was literally
  "depth"). Blocks now follow the stream's own depth Mono. No derivation changed; only executed models
  of graphs with non-"depth" depth axes (none of the existing experiments) are affected.

- **nGPT's normalised residual renormalises over all stream feature dims.** GraphModel's nGPT residual
  renormalised only over the stream's last feature dim, so a stream with several feature dims (e.g.
  (heads, head_dim)) was kept at unit RMS per row instead of per position vector, which is not the
  hypersphere the engine's normalised-residual rule (unit RMS over the whole stream vector) describes.
  It now normalises over all of the stream's feature dims. Only executed models with multi-dim
  normalised streams change (none in the existing experiments); derivations are unaffected.

- **Graph inputs declare their encoding.** GraphModel treated every graph input as one-hot token ids
  (base gain 1, prediction "selects one column", input correlation 1/size) and recognised a position
  index only by the input's name. Inputs now declare an encoding: one_hot, position_index or dense. Two
  corrections follow: a dense input (Fourier features, image patches) gets the CLT base gain 1/sqrt(base
  fan-in) instead of 1 (it would otherwise start at RMS sqrt(fan-in)), and a position-index input has
  cross-position correlation 0 instead of 1/ctx, since different positions never share an index; the
  latter lowers the predicted rho downstream (e.g. 0.047 -> 0.016 after the embedding sum at ctx=16) and
  the unit-scaling attention constants that depend on it. Dense inputs are assumed unit-RMS, independent
  and zero-mean across positions (an approximation for images). Derivations are unaffected.

- **A traced bias is zero-initialised only if the module's bias is zero.** The frontend declared every
  traced bias zero-init (Graph.bias's default) although nn.Linear / nn.Conv biases start uniform; it now
  passes the recorded init (another agent's edit, committed during the refactor's integration).

- **Softmax declares its mask.** The executor hard-wired causal attention: GraphModel always ran a
  causal softmax, the unit-scaling attention constants (constants.attend_out) assumed query t averages t
  + 1 keys, and the frontend ignored is_causal, so non-causal models (HDiT, ViT) were executed and
  predicted as causal. The softmax op now carries its mask; unmasked attention is executed over every
  key and its init RMS / correlation predicted with every query averaging all T keys (same i.i.d.-score
  approximation). The engine's exponent rules do not depend on the mask (both average Theta(T) keys for
  a typical query). The Lean claims and differential tests still cover only the causal softmax.

- **Frozen parameters get no optimizer group.** Parameter groups included frozen parameters
  (requires_grad=False), so lr-free EngineOptimizer measured displacement / confinement over frozen
  sphere matrices too, diluting its angle statistics in LoRA-style fine-tuning; frozen parameters now
  get no group. The engine itself has no notion of a frozen parameter: a frozen weight is still derived
  as if it were trained (its update contributes to the derived activation changes and hence to the other
  parameters' rules), which is wrong for LoRA bases. Theory registry: derivations should accept a set of
  frozen parameters whose updates are zero.

- **A bias declared random starts random.** GraphModel initialised every bias at zero, even when the
  graph declares it random (Graph.bias(zero_init=False)); the derivation then described a different
  network from the one executed (e.g. tests.models.mlp(zero_bias=False) with zero-init weights ran as an
  exact zero-init saddle). A bias declared random now starts Gaussian at the rule's init std (base
  constant 1); zero_init=True stays zero. Found by the formalization lead's workers.

- **Literal scalars are read from every traced build.** The PyTorch frontend traced python scalars from
  the base-width build only, so any multiplier the model code computes from its configuration (1 / width
  output scales, LoRA's alpha / r, an explicit attention scale=1/head_dim) lost its width or rank
  dependence and was derived as a fixed constant; the derived rules for the surrounding parameters then
  compensated for a multiplier that does not exist at the base shape's ratio. Literals are now read per
  build, so such multipliers carry their exponents (log of the value ratio over the size ratio, as for
  every other traced size). No dumped or experiment model was affected (the xarch LoRA keeps alpha / r =
  1). Separately, c / x was traced as a scale by 1 / c; it is now rejected.

- **Added constants are offsets recording their value; no magnitude threshold.** The frontend decided
  whether an added constant mattered by a magic magnitude threshold (|c| >= 1e-3: an O(1) offset;
  smaller: dropped), and dropped added fixed tables (buffers) entirely. Both are now offsets (output
  scale max(x, 1)), which is what the engine's exponent model says of any fixed nonzero constant; an eps
  is therefore conservative: it makes a tensor that would shrink with width count as O(1) after the add,
  which is right asymptotically and only matters where the tensor really is below the eps. No traced
  test or experiment model adds an eps or a buffer, so no derived rule moved; the recorded value / table
  makes offsets executable later (they are not executed yet).

- **sin is a bounded activation, cos a shifted sin, log refused.** The frontend treated cos, sin and log
  as identities, which is right at the exponent level only for sin of an O(1) input; cos of a small
  input is ~1 (not ~input) and log has no scale rule at all. sin is now a bounded-input activation, cos
  is traced exactly as sin(x + pi/2) (an offset then sin) so its output is O(1) whatever the input's
  scale, and log is refused. HDiT's Fourier features (cos / sin of a fixed random projection of the
  noise level, a dense O(1) input) keep their rules. Approximation: sin has no Lean claim of its own
  (like GELU); its bounds are stated in activations.py, and the bounded-input forward [x] assumes an
  O(1) input (a large input makes sin non-monotone, which the O(1)-input requirement excludes).

- **BatchNorm is traced as a norm with batch statistics.** BatchNorm2d was traced as a per-position
  feature norm. At the exponent level that is equivalent (output O(1) times the gain, input-scale
  invariant, gradient g * gain / x, relative change passed on) because the batch and positions BN
  averages over do not scale; the norm op now records that BatchNorm's statistics are per channel over
  batch x positions, so an executor cannot mistake it for a feature norm, and eval-mode BatchNorm is
  refused. Approximations, shared with LayerNorm traced as an RMS norm: centring is ignored (the input's
  mean is assumed no larger than its fluctuation), and BN's coupling of samples within a batch is not
  modelled beyond its scale.

- **A traced softmax is unmasked; masks added to scores are refused.** Hand-written attention (F.softmax
  of q k^T) was traced as causal attention whatever the code did, and an additive mask buffer was
  dropped, so a bidirectional model was predicted and executed as causal and a masked one silently lost
  its mask. The exponent rules do not depend on the mask (a typical query averages Theta(T) keys either
  way); the executor's softmax and the unit-scaling attention constants (constants.attend_out) do. A
  traced softmax is now unmasked, as traced; masks the frontend cannot represent (added tables,
  masked_fill) are refused rather than dropped.

- **Position ids keep their encoding through indexing.** Position ids reshaped before their embedding
  (arange(T)[None, :], common in GPT-2 style code) were traced as one-hot token ids, so the executor
  would have built the position table's input from the token ids and predicted its correlation across
  positions as that of random tokens (1 / vocab instead of 0). The derived exponents are unaffected
  (both encodings select one weight column), but the executed and predicted model was wrong. Values now
  keep their kind and encoding through ops that only relabel axes, and unsqueeze / expand of ids are
  supported.

- **Pooling and position means require a fixed pooled count.** The frontend treated every average / max
  pool and position mean as exactly scale-preserving. That holds on exponents only for a fixed pooled
  count; when the pooled positions grow with a scaling axis (an image or sequence resized with the
  model) the average shrinks like k^-1/2 for independent entries but not at all for entries sharing a
  mean, so the exponent depends on the inputs' cross-position correlation, which the engine does not
  derive. Such graphs are now refused rather than silently given the identity rule; models at a fixed
  resolution are unchanged.

- **flatten merges position axes.** The frontend could not trace the standard ViT patch-embedding code
  (flatten(2) of the H x W position grid) and silently mis-traced flatten with an end_dim. Flattening
  only positions is now one position axis (positions are implicit, so no engine op), and flatten merges
  exactly the axes asked for. No rule changes for already-traceable models.

- **A parameter added directly is a position table or a bias.** A learned position table or offset added
  as a raw nn.Parameter (the usual ViT code) could not be traced. It is now the same engine graph as the
  equivalent nn.Embedding of position ids (or a bias when it is constant along positions), so it gets
  the same rules; derived from the parameter's shape and broadcasting, not from its name. Caveat: its
  stored shape has size-1 leading axes that the executor's matrix views (out_ndim) do not yet skip.

- **Concatenation along positions; a CLS token is an embedding of one id.** CLS tokens could not be
  traced. A learned vector concatenated before the positions is now exactly an embedding of a constant
  id, and concatenation along positions keeps the features (output scale the max of the parts', each
  part's gradient its own positions'). Approximation: the engine's positions are typical and implicit,
  so the CLS position is treated like any other position (its own scale and update are those of a one-
  hot embedding); the executor has no "constant id" encoding yet (a one_hot input of size 1 built from
  token ids fails loudly rather than running), and concat is not executed (as before).

- **Token mixing raises.** The engine cannot derive rules for a learned linear map over positions (MLP-
  Mixer token mixing, a learned (T, T) mixing matrix): positions are implicit in the IR and sequence
  length is not a width-like dim of a weight. The frontend now says so instead of failing with a
  misleading or internal error. A token-mixing primitive (fan-in T, scaling with the seq axis) is future
  work.

- **Depth stacks found by building at two depths.** Depth scaling of a traced model no longer needs its
  residual stacks declared by module prefix: building it at one and two blocks per depth axis shows
  which parameters repeat, and those blocks become the residual stacks (GPT and HDiT give exactly the
  hand-declared graphs and rules). The stream detection inside a stack is unchanged (the first residual
  add whose other operand is computed outside the stack), so a stack whose blocks do not add into a
  residual stream still raises.

- **Review caveats on the frontend fixes (open).** (1) An added eps is an offset, and the offset rule
  (forward max(x, 1)) makes it dominate a shrinking tensor: head(fc2(...) * (1/w) + 1e-6) now derives
  the same head rules as + 1 (init n^-1/2, lr n^-1) instead of those of + 0. Asymptotically right, but
  the crossover width (~1e5-1e6 here) is far beyond practical widths; the engine should report such a
  constant's effect as depending on an O(1) constant (crossover from the recorded value) rather than
  choose silently. (2) cos traced as sin(x + pi/2) is exact in value, but for an input that shrinks with
  width its change and gradient are ~x dx and ~x g, below the rules' dx and g bounds (conservative, not
  unstable), and quadrature on the recorded sin node would give cos the wrong constants if offsets were
  ever predicted. (3) A learned (T, T) attention bias added to scores is traced as a position table; a
  fixed one is refused; neither is tested. (4) Activation properties are still also keyed by name in
  rules.py (act forward dispatch), provenance.py and tp/program.py (ODD_ACTS, ZERO_AT_ZERO, ACT_DEGREE),
  which do not list sin.

- **Executor rope over any number of feature dims; batch-statistics norms refused.** The executor's rope
  computed its 'lead' dims as always 1, so rope over a single feature dim raised and over three or more
  feature dims rotated with wrongly broadcast angles (two feature dims, the dumped and tested case, were
  right by luck); fixed and tested for 1-3 dims. A norm with batch statistics (BatchNorm) is now refused
  by the executor rather than executed as a feature norm.

- **Literal scalars must be power laws; pairwise position tables refused.** Literal scalars read per
  build are now accepted only as power laws of the sizes (the fitted rational exponent must reproduce
  the measured ratio; a log(width) factor used to become n^(4/15) silently) and only their sign must be
  constant (-1/width was refused). A learned table over pairs of positions (an attention bias added to
  scores) is refused as unmodelled instead of being traced as a position-id embedding.

- **Extra leading size-1 stored dims are not optimizer rows.** A parameter stored with extra leading
  size-1 dims (a (1, positions, d) position table added directly, now traced) was viewed by the
  optimizer as a (1, positions x d) matrix, so Muon orthogonalised and per-row spheres normalised the
  wrong matrix; the extra size-1 leading dims are now skipped when forming the optimizer's rows. Adam-
  like elementwise steps were unaffected.

## 2026-10-01 — Formal verification round 2: rule fixes, rule findings, L3 / L4 results

**Rule fixes (behaviour changes, decided before this round).**
- Gain / lerp deltas now carry the second-order terms of their exact product identities (`gain_delta`:
  grown + dx; `lerp_delta`: grown + db, grown + da). Only the learned logit scale changes: its input (μP logits)
  is n^-1/2 at init but changes by Θ(1), so the old first-order terms allowed a step n^1/2 of a gain of size 1;
  its lr goes n^1/2 → 1 in `deep_transformer(logit_scale=True)` (pre-norm and normalized stream, every
  optimizer). A short CPU run (memorisation task, d_model 32 × ratios 1-8) could not separate the two rules at
  small base lr (the second-order term is suppressed by lr²); at base lr 0.1 the logit scale drifts further under
  the old rule (|s| 2.2 vs 1.45 at ratio 8). Weak evidence; the identity is exact.
- Concat reads the exact size-weighted mean square (a fixed-size part at scale N next to a width part at scale 1
  gives N^1/2, measured, not N). No dump graph has unequal parts, so nothing changed there.

**Round-1 findings assessed (no rule change; stated assumptions / stronger claims).** Scripts were in the
session scratchpad (`findings2/`); loose checks are in `tests/test_rule_findings.py`.
- Softmax derivative −keys: proved two-sided for any score range ≤ 2M (weights in [e^-2M, e^2M]/K). One row,
  slope of RMS(Jv)/RMS(v) over K = 64..4096 (rule −1): constant scores −1.00; uniform [−1, 1] −1.00; uniform
  [−3, 3] −1.00; Gaussian σ = 1 about −0.95 (seed-dependent, −0.8 to −1.05), σ = 2 about −0.8 (−0.5 to −0.95);
  one key at +ln K: −0.49 (v random), −0.05 (v on the top key). Sharp attention (score range ~ c ln K) is outside
  the rule; Gaussian O(1) scores are right only up to K^o(1).
- Contract backward at init with β < 1: the β reading is exact for repeated content (slope −0.25 at β = ½),
  over-estimates a part constant over the keys (annihilated: rows of the softmax derivative sum to 0) and
  queries' gradients independent across positions (db: −0.45 vs −¼), and misses a T-independent part of
  relative size n^-1/2 when keys and values share their input (slope about −0.1 to −0.2 vs −½ at β = 1,
  d_model 32-64). The training (aligned) reading bounds all of them.
- Norm backward: exact mean(dx²) = (1 − cos²(u, x)·r(2 − r))·mean(u²)/(ms + ε), r = ms/(ms + ε). Radial share
  measured in a 2-layer qk-norm transformer (d_model 32→256, engine Adam lrs, up to 1000 steps): ≤ 0.2 for every
  norm, flat or decreasing in width (init ~1/n). The rule's bound is exact in exponent there.

**L3 / L4 results worth knowing.**
- `transpose_reuse_action`: W acting on a change built through its own transpose, dx = Wᵀdy, has ms gain
  max(fi − fo/2, fi/2): exactly the engine's 'spectral' `propagation_gain`, so that rule is attained (not only an
  upper bound) by the backprop-correlated change. Any iid L⁴ law: Σ E z² = k⁴m((m + p − 2)s⁴ + μ4)|dy|².
- After one SGD step layer 2's weights and layer 1's output are provably correlated:
  E[W2_ij h'_j] = −η1k1²k2|x|²s²dy_i ≠ 0 — the point where the init independence (and the CLT reading) stops.
- MLP backward at init: the per-op CLT lemma does not apply at layer 1 (a weight column is not independent of
  the relu mask); the exact second moment still holds by row symmetry (E[W² 1[h > 0]] = s²/2).
- Tensor Programs in Lean (docs/formalization.md, L4): GP limit of an MLP at init; NETSOR with matrix reuse (exact
  finite-n resampling + limit, Yang's kernel); NETSOR⊤ for one forward + one backward pass with the Ż term and Stein's
  identification b* = E ∂x̃/∂Ẑ; gradient independence holds iff every b* = 0 (fails for a loss ½‖h‖²: b* = σ);
  general NETSOR⊤ exact resampling. The stage-2 master theorem needs a nondegeneracy hypothesis of the proof (Yang's
  pseudo-Lipschitz theorem needs none); it fails for repeated inputs, where the stated limit still holds numerically.

**More findings of the round (evidence in the tests named).**
- **Sphere steps can ascend at step 1.** With the retraction to a fixed radius, the first-order change is
  −⟨P_T G, u⟩; SGD descends, but sign / Adam / Lion / Muon steps can increase the loss (W = diag(1, ½),
  G = diag(1, 1/10): ⟨P_T G, u⟩ = −4/25), proved (`pairing.sphere_step_no_pairing`) and reproduced with the real
  `EngineOptimizer(sphere=True)`. Descent pairing holds only for unconstrained parameters.
- **Init coherence under weight reuse** is now derived from the graph (above); a decision through a fresh random matrix
  (embed → W → gelu → tied head) is correctly CLT: the Gaussian part of W x is a leaf of W's family. The TP limit
  calculator had the same parity gap (it reported Monte Carlo noise as r^0) and re-applied a linear op's free
  multiplier to its init fluctuation at every step; both fixed.
- **Exact zero-init saddles** (two consecutive zero matrices with zero biases, relu with zero W_in and biases, W_v and
  W_o both zero, ...) are now rejected by `derive` (`onset.DegenerateInit`); the frontend counted every traced bias as
  zero-init (fixed); `GraphModel` zero-initialises every bias even when the graph says random (executor, reported).
- **Rule soundness:** the norm delta took a componentwise min of power laws (under-estimates on rays where both axes
  grow; never triggered), lerp backward to the start ignored σ > 0, the Muon rank cap was not mapped on coupled
  directions (wrong gradient / eps when R is on its own axis): all fixed with unchanged dump.
- **Quadrature:** `constants.act_rms` / `gaussian_mean` are inaccurate for input RMS ≳ 4 (Gauss–Hermite misses kinks at
  scale 1/r: tanh² at r = 10 above its proved upper bound); unused there today (todo).
- **Muon rank (R1):** at one sample the update entries are n^-1, not n^-1/2 (the action is unchanged); a coefficient
  certificate uses `Orthogonal(rank="one")`.

## 2026-10-01 — Anytime decay exponent: the noisy-quadratic prediction (alpha = gamma ~ 1/3) is falsified

**Hardened eval** (`experiments/anytime_eval.py`, test loss, r chosen on validation; cosine tuned per
length to 10% and to 0). Gap = anytime minus the best tuned cosine:

| T | d_model 128 seed 0 | 128 seed 1 | 512 seed 0 | 512 seed 1 |
|---:|---:|---:|---:|---:|
| 1000 | -0.003 | +0.001 | +0.001 | +0.002 |
| 2000 | +0.006 | +0.003 | -0.004 | +0.002 |
| 8000 | +0.015 | +0.008 | +0.009 | +0.007 |

Level with tuned cosine to 2000 steps, ~0.01 behind at 8000; cosine-to-0 is the stronger baseline at
long T.

**Theory** (agent; noisy quadratic with a power-law spectrum). A duration-free schedule keeps a
bounded loss ratio to per-T tuning only if its decay exponent alpha equals gamma, the horizon
exponent of the tuned peak lr. Estimated gamma ~ 0.36 from three half-octave tuned peaks. Prediction:
alpha = 1/3 flat; alpha = 1/2 drifting.

**Test** (`experiments/anytime_alpha.py`, d_model 128, seed 0, best r per cell, test loss):

| alpha | T = 1000 | 2000 | 4000 | 8000 |
|---|---:|---:|---:|---:|
| 1/4 | 1.037 | 0.970 | 0.919 | 0.878 |
| 1/3 | 1.030 | 0.960 | 0.906 | 0.863 |
| 1/2 | 1.019 | 0.949 | 0.893 | **0.848** |
| 2/3 | 1.016 | **0.944** | **0.892** | 0.854 |
| 3/4 | **1.015** | 0.945 | 0.894 | 0.859 |
| 1 | 1.021 | 0.961 | 0.916 | 0.887 |

- **Falsified by its own criterion:** alpha = 1/2 beats 1/3 at every T, by 0.011-0.015, far beyond
  seed noise.
- The engine's t^-1/2 is close to the best constant exponent here.
- **New: the best alpha drifts down with T** (~3/4 at 1k, 2/3 at 2-4k, 1/2 at 8k), so no constant
  exponent is optimal across lengths; the model does not capture this pre-asymptotic regime.
- r = 8-16 is best throughout (constant r, as the theory says).
- Open: the gamma measurement (`experiments/peak_horizon.py`, quarter-octave tuned peaks at
  1k / 4k / 16k, queued) and whether the best alpha keeps falling at 16k-32k; an alpha that depends on
  t (e.g. a slowly decreasing exponent) as a structural input.

## 2026-10-01 — Hardening: conformance tests, fixes they found, an honest confinement detector, Lean proofs

**Conformance harness** (`tensor_engine/validate.py`, `tests/test_conformance.py`). For every tensor
and parameter, the measured log-log slope of forward RMS, loss gradient, stored-parameter gradient and
per-step change (one optimizer step with the engine's rules) is compared with the engine's exponent:
- MLP over 16x width: all 27 checks within 0.15 for Adam, SGD and Muon.
- Modern transformer over 8x width: within 0.3 (Adam, Muon).
- Modern transformer over 8x depth: within 0.25.
- Attention over 16x sequence length: q / k / v gradients bracketed by the engine's init- and
  training-scale values.
- Explained deviations are listed in the tests with reasons:
  - small-width approach of the head's change;
  - incoherent propagated depth changes;
  - causal-attention log corrections;
  - parameter gradients summing over positions (audit item 11).

**What it found:**
- **Attention backward** (audit item 1, fixed): dq, dk sum over keys. Measured flat in T; the engine
  said T^-1.
- **One-hot input base constant (executor bug, fixed).** `GraphModel` gave embeddings the dense
  1/sqrt(fan-in) constant, so the embedding RMS was 1/sqrt(V): 1/16 at V = 256 in **every experiment
  before this commit**. The depth check failed because the tiny stream let the 1/L branches dominate.
  Results recorded before commit dc7c72e ran with this small embedding. It may matter for the
  "near-zero embedding init" finding.
- **Biases.** The engine treated bias init as unit while the executor zeroed them. Biases are now
  zero-init in the graph by default.
- **Batch/duration rules** now come from the optimizer calculus per parameter (audit item 3):
  - Adafactor and Shampoo eps ~ B^-1;
  - Shampoo^2 lr ~ D^-1/2 with no batch factor (it crashed before).
- **Sphere eps** (audit item 4): normalised sphere steps now have the eps of the damping inside their
  direction.
- **Execution follows the descriptor:**
  - Shampoo^2 ran with Shampoo's exponents;
  - Lion's vectors ran Adam;
  - Muon's eps was a hardcoded 1e-7.
- **All lr-free modes use the calibrated noise walk** (audit item 9): the plain DoG was ~0.37 octave
  low.

**Confinement detector, rebuilt** (audit items 5-6; `EngineOptimizer(anytime=True)`):
- The noise reference at the operating angle includes the sphere's curvature:
  arccos(exp(-Theta^2 / 2)), within 1-3% of simulation up to 2^-5.
- It fires only at 3 standard errors (sqrt(2/D) for D coordinates).
- Its window starts after the momentum filter settles.
- Window 100, checks every 25 steps.
- Tests: it fires on a fixed batch (a basin) and never on pure-noise gradients (5 seeds x 800
  steps). The old test passed on a random walk.
- **Measured onset** (`experiments/confinement_onset.py`, corrected kappa, DoG phase without
  switching). Motion is coherent first (kappa_100 = 1.07-1.12), then confined:

  | model | kappa_100 crosses 1 at step | plateau kappa_200 |
  |---|---|---:|
  | d_model 128 | ~150 | ~0.74 |
  | d_model 512 | ~225 | 0.92-0.95 (weakly confined) |
  | depth x4 | ~150 | ~0.81 |

  So the regime change is real. The old detector's step 250 was its first possible check, not a
  measurement.

**Formal verification** (`formal/`, Lean 4.34.1 + Mathlib v4.34.1):
- `tensor_engine/claims.py` is the single source. The rules compute their gains from each claim's
  coefficients, and the Lean statements are generated from the same coefficients.
- Proved without sorry (axioms: propext, Classical.choice, Quot.sound only):
  - the mean-plus-noise sum identity E[(sum (m + xi_j))^2] = K^2 m^2 + K s^2, behind every
    `sum_gains`;
  - the linear map at init, E[(sum W_j x_j)^2] = s^2 sum x_j^2;
  - the aligned-update action;
  - each one's exponent reading.
- Changing a coefficient in Python breaks the proof (checked).
- `torch_ops.py` now holds every primitive's executed computation as pure functions (bit-identical
  to before), so a Lean-vs-torch differential test can target the executed code.

**Long-horizon anytime result** (old recipe: pinned switch at 250, old embedding constant, one seed,
r = 8 / 16):

| T | 8000 | 16000 | 32000 |
|---|---:|---:|---:|
| cosine (extrapolated peak) | 0.839 | 0.800 | 0.775 |
| anytime | 0.846 | 0.811 | 0.787 |
| gap | 0.006 | 0.010 | 0.012 |

The gap grows with length. Depth x4 matched cosine within 0.001-0.007 from 500 to 8000 steps.

## 2026-10-01 — Audit: mistakes in the theory and confounds in recent findings

An independent read-only audit of the theory, plus a generalization review. Each item is either
fixed in code (later commits, with tests) or marked inline in the entries below.

**Derivation bugs (engine).**
1. Attention-score backward (`rules.backward`, kind "contract") dropped the sum over positions.
   - dq_i = sum_j dS_ij k_j sums over T keys, and the rule added no gain for it.
   - The engine gave dq ~ T^-1; measured at init, T^-1/2 (CPU check: 0.0153 / 0.0079 / 0.0039 at
     T = 64 / 256 / 1024).
   - So SGD lr for W_q / W_k came out ~ seq (should be at most seq^1/2), and Adam eps was too small.
2. Gradients used an activation's init scale even where the engine's own delta says the activation
   grows (W_o's input on the seq axis: forward seq^-1/2, delta 1). This contradicts
   `gradient_scale="training"`.
3. The batch/duration rules (`sde.schedule`) add one eps factor, B^-1/2, to every normalising
   optimizer. That is wrong when the damping sits on g^2:
   - Adafactor and Shampoo eps should go as B^-1;
   - Shampoo^2 (update ~ 1/g) was treated as SGD, and crashed.
4. `Sphere.eps` returned no rule for normalised sphere steps. Adam's sqrt(v) + eps inside AdamH still
   needs one. All sphere experiments used eps = 1e-12, so the engine's eps exponents are untested
   there. Shampoo's "eps in eigenvalue units transfers" (calculus entry) is likewise untested: no eps
   ablation was run.

**Measurement confounds (findings of 2026-10-01).**
5. **Sphere curvature inside kappa.** The noise walk was calibrated at eta = 1e-3, where the sphere is
   flat. At operating angles a pure random walk on the sphere is itself mean-reverting
   (cos theta ~ exp(-Theta_free^2 / 2)). Pure-noise kappa_200:
   - 0.89 at eta = 2^-6 and 0.97 at 2^-7 (Muon);
   - 0.77 for schedule-free z at 2^-3.

   Consequences:
   - The measured relaxation times are part geometry: 30% (2^-6) to 60% (schedule-free z).
     Corrected, tau_r is ~170 / ~280 steps.
   - "tau_r grows only 1.4x for a 4x smaller angle" becomes ~1.0x.
   - "kappa < 1 = confined" has a null below 1 at the operating angle.
6. **The confinement detector was pinned to its first possible check.** The first check is at a
   multiple of 50 above window = 200, i.e. step 250, and every run reported t0 = 250.
   - "Noise regime from step 250 at both widths" is therefore not evidence of a regime change.
   - The anytime recipe as run is "angle-DoG for 250 steps, then t^-1/2 and averaging".
7. **The anytime finding overstates its baseline and selection:**
   - cosine is tuned only at T = 2000; other peaks are extrapolated by the engine's T^-1/2 rule;
   - cosine decays to 10%, not 0, with no WSD baseline;
   - r was chosen on the same eval batches it is scored on;
   - one seed: "beats cosine at 512" is inside the seed spread (~0.01);
   - "within 0.001-0.006 at every T" fails at T = 8000 for r = 8 (0.007);
   - the table came from `experiments/anytime.py`'s own loop, not the committed
     `EngineOptimizer(anytime=True)`, whose confinement test and DoG differ.
8. **`sde.anytime`'s justification was mis-stated.**
   - Under eta ~ t^-1/2 the injected noise grows ~ log t; it is not held fixed.
   - "Use the hyperparameters of a length-t run" is a separate, adiabatic assumption.
     Complete(d)P reports that optimal short schedules are not prefixes of longer ones.
   - The 1 - beta ~ 1/t rule is derived for optimizer EMAs, but was applied to an iterate average
     the SDE model does not contain, while momentum and beta2 stayed fixed.
9. **Edge of coherence** (2026-09-30): C = 5.5-5.9 was matched to sqrt(tau) = 6.2 from the EMA
   formula. Muon's real walk is 1.29x smaller (angular-rate entry), so the path is ~1.2-1.3x *more*
   coherent than momentum alone, not "exactly as coherent". The plain lr-free mode still uses the
   uncalibrated walk (eta ~0.37 octave low).
10. **Depth.** c^2 ~ 0.5 is a one-step measurement. The 5-step table implies
    c^2 = (coherence^2 - 1)/L ~ 0.15 / 0.28 / 0.37 at 4 / 16 / 64 blocks. The conclusion (own
    updates coherent, sum flat in L under alpha = 1) stands.
11. Questionable, to state or fix:
    - On the positions axis, gradient entries carry no 1/sqrt(P_eff) averaging. The engine's eps
      grows with P_eff, and this overlaps the SDE B^-1/2 without being reconciled.
    - `CurvatureFeedback` uses the Euclidean Hessian on the sphere. The retraction adds a term that
      is nonzero for non-scale-invariant matrices (the head), which c absorbs.

**Checked and sound:**
- width rules: muP SGD/Adam, u-muP gauge, Muon sqrt(fo/fi), CompleteP depth alpha = 1, Complete(d)P
  width eps, ln_f eps ~ 1/n;
- `sum_gains`, the sign-update coherence law, propagation_gain, the norm / softmax / attend rules;
- the calculus width exponents (Kronecker, Rotated incl. spread, Grafted, Orthogonal);
- the SDE batch exponents;
- the momentum_walk closed form, the polynomial-averaging recursion, the OU kappa formula itself;
- the envelope solver's fallback.

**Process change** (CLAUDE.md "Experiment protocol"):
- every rule has a numerical conformance test;
- every statistic is calibrated against its null at the operating point;
- detectors must be shown able to fire at different times;
- constants are selected on held-out data;
- baselines are tuned per condition;
- three seeds before a claim.

## 2026-10-01 — Duration-free lr-free training matches cosine tuned for each length

> **Audit (above), items 5-8:** t0 = 250 is the detector's first possible check, not a measured
> regime change. The cosine peaks are extrapolated except at T = 2000, and cosine decays to 10%.
> r was selected on the eval batches. One seed. The table is from the experiment's loop, not
> `EngineOptimizer(anytime=True)`. The result stands as "one lr-free run tracks cosine closely"; the
> mechanism and the margins need the hardened rerun.

**Recipe** (`experiments/anytime.py`; every piece from the engine except one O(1) constant):
- relative scales per group: engine rules, HyperP geometry;
- before the noise regime (hidden matrices' kappa_200 >= 1): angle-DoG with the calibrated Muon walk;
- from the first confinement t0: `sde.anytime`, the duration rules rendered for a run with no
  planned length. eta = eta(t0) (t / t0)^-1/2;
- evaluate a growing-window average: 1 - beta_t ~ 1/t from the same rules, i.e. polynomial averaging
  x <- x + c (W - x), c = (r + 1) / (t + r + 1), renormalised to each sphere. The power r is the
  constant.

No lr, no horizon, no Hessian-vector product. Noise regime from step 250 at both widths; angle there
2^-7.04 (128) / 2^-7.11 (512).

**Against cosine tuned to end at each T** (peak from the engine's duration rule,
eta(T) = eta(2000) (T/2000)^-1/2, with the tuned optimum at 2000; seed 0; one anytime run per width,
evaluated at each T):

| d_model | T | cosine@T | anytime, last iterate | average r = 2 | r = 8 | r = 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 500 | 1.109 | 1.159 | 1.144 | 1.114 | 1.114 |
| 128 | 1000 | 1.017 | 1.057 | 1.036 | 1.018 | 1.020 |
| 128 | 2000 | 0.940 | 0.980 | 0.960 | 0.942 | 0.942 |
| 128 | 4000 | 0.884 | 0.921 | 0.899 | 0.886 | 0.886 |
| 128 | 8000 | 0.839 | 0.872 | 0.856 | 0.846 | 0.845 |
| 512 | 500 | 0.979 | 1.035 | 1.002 | 0.988 | 0.993 |
| 512 | 1000 | 0.891 | 0.932 | 0.903 | 0.892 | 0.897 |
| 512 | 2000 | 0.831 | 0.854 | 0.837 | **0.825** | 0.826 |
| 512 | 4000 | 0.772 | 0.802 | 0.778 | **0.768** | 0.770 |
| 512 | 8000 | 0.730 | 0.752 | 0.734 | **0.726** | 0.727 |

(r = 0 / 0.5 / 1 are worse than r = 2 everywhere; r = 4 is between r = 2 and r = 8.)

- **One run, no lr and no planned length, tracks the tuned-cosine curve.**
  - Width 128: within 0.001-0.006 of cosine at every T.
  - Width 512: 0.001-0.009 behind at T <= 1000; *better* by 0.004-0.007 at T >= 2000.
- That is what scaling-law fits need: every checkpoint of one long run is a usable data point.
- **r ~ 8 transfers.** It is best (or tied with 16) at both widths and at every T from 500 to 8000.
  The optimum is broad: 4-16 are within ~0.005.
- **Prediction falsified:** I expected the best r to scale with the relaxation time, i.e. smaller at
  512 (tau_r ~2.3x longer). It does not. The window ~t/9 is a fixed fraction of elapsed time.
- Averaging is worth 0.02-0.05 over the last iterate; it supplies what cosine's final decay supplies.
- The decay alone (t^-1/2) under-anneals at any fixed endpoint, as expected.
- The earlier sphere schedule-free gap came from schedule-free's coupling (gradient at the
  interpolation point y with a constant angle). Plain momentum + t^-1/2 + a separate average does not
  show it.

**Caveats.**
- One seed.
- The cosine peaks at T != 2000 come from the engine's T^-1/2 rule, not tuned per T (the rule was
  validated at 8000 steps).
- Depth, longer runs and other architectures are untested.
- r is fitted, not derived.

## 2026-10-01 — Confinement schedule: lr-free and anytime, beats the curvature recipe; its clock is not tau_r

> **Audit items 5-6:** kappa and tau_r include sphere curvature, and the detector fired at its first
> possible check. The losses stand; the reading of tau_r as curvature does not.

`experiments/confinement_schedule.py`, building on the angular-rate finding.
- Hold the angle while the hidden matrices drift (kappa_200 >= 1).
- Once confined, decay it at c e-folds per measured OU relaxation time: d ln eta / dt = -c / tau_r.
- lr-free mode ("free"): angle-DoG on the hidden matrices with the calibrated Muon noise walk until
  the first confinement; that angle is the peak.
- Momentum HyperP (no schedule-free), no horizon. 2000 steps.

| d_model | cosine (tuned peak), seeds 0 / 1 / 2 | lr-free confinement, c = 1/4, seeds 0 / 1 / 2 | lr-free curvature recipe (schedule-free) |
|---:|---|---|---|
| 128 | 0.940 / 0.943 / 0.939 | 0.957 / 0.965 / 0.957 | 0.965 (seed 0), 0.973 (median seeds 1-2) |
| 512 | 0.831 / 0.833 / 0.833 | 0.834 / 0.843 / 0.845 | 0.854 (seed 0), 0.861 (median seeds 1-2) |

- **Best lr-free result so far.** Medians 0.957 / 0.843: 0.017 / 0.010 behind tuned cosine, and
  0.01-0.02 ahead of the schedule-free + curvature recipe. It needs no Hessian-vector product and no
  horizon.
- DoG reaches 2^-7.0-7.1 at the first confinement (step ~250) at both widths.

**c sweep** (seed 0):

| d_model | start | c = 0.125 | c = 0.25 | c = 0.5 | c = 1 | c = 2 |
|---:|---|---:|---:|---:|---:|---:|
| 128 | tuned peak 2^-6 | 0.948 | 0.948 | 0.978 | 1.018 | 1.062 |
| 512 | tuned peak 2^-7 | 0.868 | 0.844 | — | — | — |
| 512 | lr-free | 0.862 | 0.834 | **0.830** | — | — |

- **The best c does not transfer.** It is ~0.125-0.25 at 128 and >= 0.5 at 512. tau_r is ~2.3x longer
  at 512 (~270 vs ~115 steps), so a decay counted in relaxation times is slower per step there.
- Per step, the best rates agree: ~0.001-0.002 at 128 and ~0.002 at 512.
- Cosine decays its angle 10x over the run; in its decay phase it runs c ~ 0.14-0.3 per tau_r at 128.
- **So tau_r is not the clock.** The adiabatic argument (decay no faster than the iterate
  re-equilibrates) is falsified: the best decay is ~20x slower than one e-fold per tau_r, and is
  roughly a fixed rate per step.
- Confinement is a good *start* signal; the decay speed seems tied to the horizon (as in cosine) or
  to something not measured yet.
- Candidates: an explicit horizon (decay over the remaining steps once confined); the basin's drift
  velocity (fit E|delta|^2 = 2 sigma^2 (1 - e^(-W/tau)) + v^2 W^2 over three windows); or a fixed
  per-step rate whose scale must be derived, not fitted.

## 2026-10-01 — Angular rate: no drift signal, but a precise confinement signal

> **Audit item 5:** the noise walk was calibrated on a flat sphere.
> - Pure noise at 2^-6 already gives kappa_200 ~ 0.89, so part of the "confinement" is geometry.
> - Corrected tau_r: ~170 steps at 2^-6.
> - "Grows 1.4x for 4x smaller angle" becomes ~1.0x.
> - The Muon walk calibration (1.29x below the EMA formula) stands.

**Question.** Can the rate of angular change set the schedule? Distance from init (angle-DoG's
signal) saturates near pi/2 on the sphere: theta_T = 1.45-1.56 rad in schedule-free runs. A
short-window angle does not saturate.

**Measure** (`experiments/angular_rate.py`; HyperP, d_model 128, 2000 steps, hidden matrices).
- kappa_W = angle(W_t, W_{t-W}) / (eta_rms * walk(W)): 1 = pure noise, > 1 = coherent drift,
  < 1 = confined (mean-reverting).
- walk(W) is calibrated by running the optimizer's own step on pure-noise gradients.
- One step moves exactly eta (step/eta = 0.985-1.000).
- **Calibration finding:** for Muon (Nesterov momentum, then orthogonalisation) the noise walk is
  7.6 / 27.8 / 65.1 eta over 10 / 50 / 200 steps. `momentum_walk`'s EMA formula gives 9.2 / 35.3 /
  83.9, ~1.29x too high. So the momentum angle-DoG estimator set eta ~0.37 octave low. With no
  momentum (schedule-free z) the formula is exact (3.17 vs 3.16).

| run | kappa_200 at t = 300 / 600 / 1000 / 2000 | loss at t = 1000 / 2000 |
|---|---|---|
| constant 2^-8 (best constant) | 1.32 / 1.01 / 0.86 / 0.77 | 1.096 / 1.016 |
| constant 2^-6 | 0.91 / 0.73 / 0.70 / 0.70 | 1.161 / 1.117 |
| cosine from 2^-6 (best schedule) | 0.92 / 0.74 / 0.75 / 0.87 | 1.094 / 0.923 |
| schedule-free 2^-3 (z) | 0.70 / 0.68 / 0.67 / 0.66 | 1.003 / 0.946 |

- **Drift is invisible after the first few hundred steps.** Coherent drift d is ~0 at every window
  (kappa_10 = 0.97-1.03). Only the best constant angle shows early drift (kappa_200 > 1 until ~600).
  A drift-following schedule has nothing to follow.
- **Confinement is a clean signal.** kappa_200 < 1: the matrices diffuse in a well. At 2^-6 constant,
  kappa_200 settles at 0.70 exactly when the loss plateaus. Cosine tracks it until the decay starts,
  then kappa rises back (0.87) as the angle shrinks.
- **One Ornstein-Uhlenbeck timescale fits both windows.** kappa_W^2 = (tau/W)(1 - e^(-W/tau)). The
  relaxation time tau_r = 1/(eta h) from kappa_200 predicts kappa_50 to within 0.03 (schedule-free z:
  0.08). tau_r measures eta times the curvature along the noise, with no Hessian-vector product:
  - constant 2^-6: tau_r = 121 steps;
  - cosine: 148 -> 342 steps as the angle decays;
  - constant 2^-8 (end): 173.
  It grows only 1.4x for a 4x smaller angle: the curvature adapts to the step (as t* did).
- **Hypothesis for a schedule:** Robbins-Monro's noise-dominated optimum eta_t = 1/(h t) is
  tau_r(t) = t. The runs that end better are more annealed by this measure: tau_r / t at the end is
  0.17 (cosine), 0.09 (constant 2^-8), 0.06 (constant 2^-6). Untested as a controller.

## 2026-10-01 — SOAP's drift explained by a measured spread; the derived rule transfers

**Calculus.** `Rotated(spread=s)` or `spread=(s_left, s_right)`. With full-rank EMA statistics a
step's rotated gradient is not one coordinate. On each rotated side its mass spreads over fan^s
coordinates. Adam makes each of them O(1), and rotations keep the Frobenius norm. So the entries move
(1 - s) of the way from the rank-one value to Adam's O(1):
- s = 0 is Qiu et al.'s rule (hidden lr constant);
- s = 1 is exactly Adam's rules (tested);
- in between, the hidden lr is n^-(s_left + s_right)/2.
The theory does not fix s. It is a structural input, like P_eff.

**Measured spread** (`experiments/soap_spectrum.py`; SOAP with Adam's rules, near-optimal at every
width, 300 steps). Participation ratio of the current gradient's energy over SOAP's eigenbases,
geometric mean over hidden matrices:

| quantity | 128 | 256 | 512 | exponent |
|---|---:|---:|---:|---:|
| gradient energy over L's eigenbasis (output side) | 26 | 52 | 74 | +0.75 |
| gradient energy over R's eigenbasis (input side) | 4.7 | 6.1 | 6.3 | +0.20 |
| eigenvalue participation of L | 30 | 39 | 56 | +0.46 |
| eigenvalue participation of R | 5.6 | 5.5 | 5.4 | -0.02 |

- Backward signals spread over more directions as width grows; layer inputs stay concentrated in a
  handful of directions.
- Predicted hidden lr: n^-(0.75 + 0.20)/2 = n^-0.48.

**Independent check: logit change per unit lr** (`experiments/update_gain.py`). After 300 steps,
the next update per unit base lr (a dry run, state restored); its linear logit change vs width.
With correct rules it is width-independent, and its slope predicts the drift without a sweep:

| rules | gain slope per octave | predicted drift 128->512 | measured drift |
|---|---:|---:|---:|
| Adam | -0.14 | +0.3 | 0.0 |
| Muon | -0.20 | +0.4 | -0.2 |
| Shampoo | +0.03 | -0.05 | 0.0 |
| Lion | +0.22 | -0.4 | -0.3 |
| SOAP with Adam's rules | -0.41 | +0.8 | +0.6 |
| SOAP with its own rules | -0.28 | +0.6 | **-1.3** |

- Within ~0.5 octave when the rules are near-correct.
- It fails for SOAP's own rules: width 512 then trains 1.3 octaves too hot, a different, self-limited
  state. **The probe is only trustworthy near the optimum.**
- Under Adam's rules the hidden-matrix gain falls 0.48 per octave, so the gain-flat hidden lr is
  n^-0.52. This agrees with the spread measurement.

**Not basis staleness.** With the eigenbases refreshed every step (`--precondition-every 1`) the drift
remains: 2^-8.00 -> 2^-9.62. Losses improve (1.079 / 0.949 vs 1.088 / 0.964).

**Validation** (`calculus_transfer --optimizers soap@soap_measured`: SOAP with the engine's rules for
spread (3/4, 1/5); 1000 steps; 1-octave grid):

| rules | best lr 128 -> 512 | drift | best loss 512 |
|---|---|---:|---:|
| rank-one (Qiu et al.) | 2^-8.02 -> 2^-9.3 | -1.3 | 0.964 |
| Adam's (dense) | 2^-7.24 -> 2^-6.65 | +0.6 | 0.968 |
| **measured spread** | 2^-7.68 -> 2^-8.04 | **-0.36** | **0.962** |

The residual -0.36 matches the bracket: the sweeps put the effective exponent at ~0.65, vs 0.48 here.
**Established:** SOAP's drift is the rotated gradient's spread, a measurable structural input.
Feeding it to the calculus gives a rule that transfers to within ~1/3 octave over 4x width.
**Not established:** a theory that predicts the spread exponents from the architecture or data.

## 2026-10-01 — Schedule-free on the sphere: the sphere helps cosine, not schedule-free

**Mechanism (hypothesis, supported).** In Euclidean training the hidden matrices' norms grow:
||z_t|| / ||z_0|| = 1.09 / 1.26 / 1.64 / 2.11 / 2.78 at steps 100 / 200 / 500 / 1000 / 2000
(muP Adam schedule-free, d_model 128; `experiments/sf_norm_growth.py`), ~t^0.4 over the second half.
- The network is nearly scale-invariant in each normalised matrix, so only the average's direction
  matters.
- A uniform mean of z_t weights each direction by its norm, so later iterates count more: implicit
  polynomial averaging with power ~0.3-0.4.
- On the sphere every z_t has the same norm. Early, worse directions count fully.

**Test** (`EngineOptimizer(sf_r=r)`: weights t^r (running max lr)^2, the reference's ``r``;
`angle_free --sf-r`; HyperP, 2000 steps, seed 0). Tuned schedule-free:

| d_model | angle | r = 0 | r = 0.5 | r = 1 | r = 2 |
|---|---|---:|---:|---:|---:|
| 128 | 2^-4 | — | — | 0.960 | 0.956 |
| 128 | 2^-3.5 | — | 0.951 | 0.950 | — |
| 128 | 2^-3 | 0.958 | **0.946** | **0.947** | 0.952 |
| 128 | 2^-2.5 / 2^-2 | — | 0.955 | 0.957 / 0.968 | — / 0.966 |
| 512 | 2^-3.5 | — | — | 0.854 | — |
| 512 | 2^-3 | **0.852** | — | 0.853 | — |
| 512 | 2^-2.5 | — | — | 0.855 | — |

Tuned cosine is 0.940 / 0.831.
- **At 128**, r = 0.5-2 all beat uniform averaging; r ~ 0.5-1 closes 0.012 of the 0.018 gap.
- **At 512** r = 1 changes nothing, and the gap there is larger (0.021).
- Euclidean control (muP Adam, 128): r = 1 gains only 0.002 (0.977 vs 0.979 at 2^-5). As predicted,
  Euclidean schedule-free already has the late weighting.
- lr-free recipe (curvature feedback, c = 1/2) with r = 1: 0.956 at 128 (vs 0.965 with r = 0; tuned
  cosine 0.940); 0.858 at 512 (vs 0.854).

**Reframed by the Euclidean control at 512** (muP Adam, 2000 steps, seed 0):

| d_model | geometry | tuned cosine | tuned schedule-free |
|---|---|---:|---:|
| 128 | Euclidean (muP) | 0.999 | 0.979 |
| 128 | sphere (HyperP) | **0.940** | 0.958 (r = 1: 0.947) |
| 512 | Euclidean (muP) | 0.869 | 0.855 |
| 512 | sphere (HyperP) | **0.831** | 0.852 (r = 1: 0.853) |

- Schedule-free does not get worse on the sphere. It barely gains from it: 0.855 -> 0.852 at 512.
- Cosine gains 0.04-0.06.
- In Euclidean scale-invariant training the angular step decays implicitly as ||W|| grows (2.8x here),
  so explicit decay adds little. On the sphere only an explicit schedule anneals the angle.
- **So the open question is why averaging cannot substitute for annealing a fixed angular step.**
  Schedule-free's equivalence to a decaying schedule is a convex-case result.
- Late-iterate weighting (r ~ 0.5-1) is part of it at 128, not at 512.

**Tested and rejected: virtual radius** (`EngineOptimizer(virtual_radius=True)`). This decays the
sphere angle by the radius a free matrix would reach with orthogonal steps,
eta / sqrt(1 + sum eta_s^2). Schedule-free, 128: 0.970 / 0.967 / 0.976 at nominal 2^-3 / -2 / -1,
worse than without it (0.958). The decay is far stronger (~10x by the end) than the real Euclidean
norm growth (2.8x): Adam's steps are not orthogonal to W.

## 2026-10-01 — Curvature feedback at depth: measuring sooner does not help

The lr-free recipe trailed tuned schedule-free at depth x4 (0.882 vs 0.859). The angle climbed slowly
(2^-6.1 at step 100, 2^-4.2 at the end vs tuned 2^-4). Variants of `CurvatureFeedback`'s schedule
(`first`, `min_gap`, `max_rise`; d_model 128, 2000 steps, c = 1/2, schedule-free):

| schedule | depth x1 | depth x4 |
|---|---:|---:|
| original: DoG until step 100, then every 100, log-smoothed | 0.965 / 0.973 (seeds 0 / 1) | 0.882 / 0.879 |
| from step 10, gaps t/5 in [10, 100], rises followed up to x2 | 0.993 / 0.986 | 0.870 |
| from step 10, same gaps, always smoothed | 0.999 | 0.881 |
| DoG until 100, then gaps t/5 in [20, 100], rises up to x2 | 0.969 (median of 2) | 0.876 (median of 2) |

- **Measuring from step 10 hurts** at depth 1, with either smoothing. Near init the curvature allows
  large steps; the matrices move 0.50 rad by step 50 vs 0.33. Skipping the angle-DoG phase removes
  a natural warmup.
- **With the warmup kept**, faster tracking afterwards is neutral at depth 1 and within seed noise at
  depth x4 (0.876 vs 0.879-0.882).
- At depth x4 the first curvature measurement pulls the angle *down* from the DoG estimate
  (2^-5.2 -> 2^-6.1 at step 100). So early in deep-model training the greedy curvature step is
  smaller than the best constant angle; it is not slow adaptation.
- The defaults stay the original schedule. Open: what early-training criterion schedule-free's
  optimum follows at depth.

## 2026-10-01 — Calculus-derived rules transfer in training: Adam, Muon, Shampoo, Lion; SOAP drifts

`experiments/calculus_transfer.py`. Setup:
- each optimizer is a `calculus.Chain`; the engine derives per-layer lr and eps exponents;
  `torch_precond.ChainOptimizer` runs it;
- modern transformer, TinyStories bytes, 1000 steps, 1 seed;
- global base lr grid 2^-13..2^-1 in 2-octave steps, fitted optima.

| optimizer | fitted best lr, 128 -> 512 | drift | best loss 128 / 512 |
|---|---|---:|---|
| Adam | 2^-6.68 -> 2^-6.66 | 0.0 | 1.163 / 1.020 |
| Muon | 2^-5.54 -> 2^-5.73 | -0.2 | 1.111 / 0.976 |
| Shampoo (1/4, 1/4) | 2^-6.28 -> 2^-6.31 | 0.0 | 1.154 / 1.029 |
| SOAP (two-sided) | 2^-7.53 -> 2^-8.15 | -0.6 | 1.092 / **0.964** |
| Lion | 2^-8.49 -> 2^-9.54 | -1.0 | 1.224 / 1.061 |

- The engine's Shampoo rules, including damping in eigenvalue units, transfer exactly, as do
  Adam's and Muon's.
- **Finer grids** (1-octave steps):
  - Lion 2^-9.66 -> 2^-9.95 (drift -0.3). It transfers; the coarse-grid -1.0 was a grid artifact.
  - SOAP 2^-8.02 -> ~2^-9.3 (drift -1.3; the 512 optimum is near the grid's low edge, flat between
    2^-10 and 2^-9).
- SOAP's drift is real, as Qiu et al. report (its coordinate check fails; they point to dense
  eigenbasis updates). The stable-rank knob does not explain it: plain lr exponents are the same for
  rank one and full rank. The effective exponent is ~n^-0.6 beyond the derived rule.
- **Mechanism, bracketed.** With full-rank EMA statistics, a single step's rotated gradient is not one
  entry (rank-one model) but spread out. Adam makes the spread entries O(1) and rotations keep the
  Frobenius norm, so in the fully dense limit SOAP has Adam's entries and rules (hidden lr ~ 1/n).
  Running SOAP with Adam's rules (`calculus_transfer --optimizers soap@adam`) gives 2^-7.24 -> 2^-6.65
  (drift +0.6, overshooting the other way), best loss 0.968 (vs 0.964).
- So SOAP sits ~65% of the way from the rank-one rule to the dense rule (effective hidden lr
  ~ n^-0.65). The fix belongs in the calculus: an envelope over a stable-rank axis, as P_eff does for
  Adam's coherence.

## 2026-10-01 — Optimizer calculus: any preconditioner's rules from its gradient transform

`tensor_engine/calculus.py`. An optimizer is a transform Q of the gradient. For the rank-one-like
gradient of a step (G = delta x^T, entry scale g; Qiu et al. 2025), each primitive gives:
- the entry scale of Q(G), so lr = stored update size - entry;
- the scale its damping is added to;
- the structure of its action.

The primitives:
- `Identity` (SGD);
- `Elementwise` (Adam, sign, Lion, Adafactor with damping on g^2);
- `Orthogonal` (Muon);
- `Kronecker(e_L, e_R, block)` (Shampoo, eigenvalue lambda = ||G||_F^2);
- `Rotated(left, right, block)` (SOAP).

`Chain(transform)` is an engine optimizer. Vectors use SGD under SGD and Adam otherwise.

**Established** (`tests/test_calculus.py`):
- `Chain` reproduces the hand-written SGD / Adam / Muon learning rates exactly on the MLP and the
  deep transformer.
- The engine derives Qiu et al.'s Table 1 (width, lr and eps) for SGD, Adam, Lion, Muon, Shampoo,
  Shampoo^2, SOAP (two-sided and left-only) and Adafactor.
- It derives their blocked Shampoo / SOAP formulas (fixed blocks: Shampoo -> Adam's 1/d_in;
  Shampoo^2 -> 1/(d_in d_out)).
- It derives their depth rules: Adam, Muon and SOAP lr have no L factor with eps ~ 1/L; Shampoo eps
  ~ 1/L^2; Shampoo^2 lr ~ 1/L. The depth rules come from the engine's own gradient scales inside
  alpha = 1 blocks.

New relative to the hand-written Muon: its Frobenius-normalisation damping is derived,
eps ~ sqrt(d_in/d_out) / L. Grafting (`Grafted(norm, direction)`) matches their Table 1 too. Torch execution: `torch_precond.ChainOptimizer`
(Lion, Shampoo, SOAP, Muon, Adam, SGD).

**Stable rank is a knob, and it matters on the sphere.** With a rank-one update (a step on O(1)
examples), the calculus gives Shampoo / SOAP hidden matrices n^-1/2 under a normalised sphere step.
With `rank="full"` (many positions per batch; the singular values are ||G||_F spread over
min(b_in, b_out)):
- Shampoo(1/4, 1/4) and two-sided SOAP both reduce to orthogonalisation;
- their learning rates equal Muon's exactly;
- on the sphere they get HyperP's width-independent angle (tested).

Plain (un-normalised) learning rates do not depend on this choice, but normalised steps do. This
is the mechanism behind Qiu et al.'s late-training width drift of RMS-normalised preconditioners.

## 2026-10-01 — Schedule-free on the hypersphere + angle estimator: lr-free within 0.03 of tuned cosine

`EngineOptimizer(schedule_free=True)`: Defazio et al.'s schedule-free, checked against
`references/schedule_free` (reference weighting: running max of lr, squared). Additions:
- z, x and y are renormalised to the sphere after every combination (extrinsic mean);
- a Muon direction for z;
- the step angle from DoG on z (no momentum, so the random-walk reference is sqrt(t)).

HyperP geometry and engine rules on the modern transformer, 2000 steps, 1 seed; best over bracketed
sweeps:

| method | d_model 128 | d_model 512 | best angle |
|---|---:|---:|---|
| tuned angle + cosine decay | **0.940** | **0.831** | 2^-6 / 2^-7 |
| schedule-free, tuned angle | 0.958 | 0.852 | 2^-3 / 2^-3 |
| **schedule-free + angle DoG, no lr** | **0.972** (0.981-0.989 old weighting) | **0.866** (0.864-0.870) | ends 2^-5 |
| momentum + angle DoG, no lr | 1.000-1.009 | 0.879-0.890 | ends 2^-8 |
| tuned constant angle, momentum | 1.032 | 0.897 | 2^-8 |

- **The lr-free gap to the best tuned schedule is 0.03 at both widths**, down from 0.05-0.06. The
  earlier engine-Prodigy trailed a tuned constant lr by 0.11-0.15.
- The estimator is insensitive to r_eps (3e-3..3e-2, spread < 0.01). Schedule-free's best angle
  transfers across width (2^-3 at both).
- Schedule-free itself trails tuned cosine by ~0.02 at this horizon.

**Seeds** (median of seeds 1-2; seed 0 in parentheses):

| method | d_model 128 | d_model 512 |
|---|---:|---:|
| tuned cosine | 0.941 (0.940) | 0.833 (0.831) |
| schedule-free, tuned | 0.959 (0.958) | 0.858 (0.852) |
| schedule-free + angle DoG | 0.976 (0.972) | 0.875 (0.866) |

The lr-free gap to tuned cosine is 0.035-0.041 for every seed and width.

**Depth x4** (8 layers, d_model 128, seed 0; best of the grid):

| method | depth x1 | depth x4 |
|---|---|---|
| tuned cosine | 0.940 at 2^-6 | 0.848 at 2^-7 |
| schedule-free, tuned | 0.958 at 2^-3 | 0.859 at 2^-4 |
| schedule-free + angle DoG | 0.972, ends 2^-5.1 | 0.872, ends 2^-5.2 |

- The tuned optima drift 0.5-1 octave with 4x depth under the engine's HyperP depth rules (a mild
  depth-transfer imperfection).
- The estimator adapts within the run, so it is unaffected. Its gap to tuned cosine shrinks to
  0.024: lr-free training absorbs residual transfer errors.

**Longer runs** (8000 steps, d_model 128, seed 0):

| method | 2000 steps | 8000 steps |
|---|---|---|
| tuned cosine | 0.940 at 2^-6 | 0.839 at 2^-7 |
| schedule-free, tuned | 0.958 at 2^-3 | 0.874 at 2^-4 |
| schedule-free + angle DoG | 0.972, ends 2^-5.1 | 0.887, ends 2^-6.0 |

- Every optimum shifts ~-1 octave for 4x steps: eta ~ T^-1/2, the engine's SDE duration rule
  (lr ~ sqrt(B/D)). The estimator follows it by itself: on the sphere its displacement saturates near
  pi/2, so eta then decays as 1/sqrt(t).
- **Schedule-free's gap to cosine grows with length** (0.018 -> 0.035), contrary to the paper's
  parity at long horizons. It may be specific to extrinsic averaging of points ~90 degrees apart on the
  sphere, or to the missing weight decay. Open; this caps the current recipe at 0.03-0.05 behind
  cosine.

**Euclidean control: schedule-free's gap is sphere-specific.** muP geometry with Adam, d_model 128,
2000 steps:
- tuned cosine: best 0.999 (2^-7);
- schedule-free: best 0.979 (2^-5), i.e. it *beats* cosine by 0.02, as the paper claims.

On the sphere it trails cosine by 0.018. So the averaging on the sphere is at fault, not schedule-free.
Sphere + cosine (0.940) is still the best overall.

**Refuted: letting the average keep its Euclidean norm** (`sphere_average="euclidean"`, z and y on the
sphere). Loss 1.101 / 1.448 / 2.203 at 2^-5 / 2^-4 / 2^-3, vs 0.994 / 0.965 / 0.958 for the extrinsic
mean. z rotates ~90 degrees, so its Euclidean average shrinks far inside the ball, and evaluating
there is a large temperature change. The extrinsic mean is the right sphere average. The gap must come
from averaging over a z path that decorrelates almost completely.

**The interpolation beta does not help** (d_model 128, 2000 steps; best over 2^-4..2^-2):
- beta = 0.9: 0.958;
- beta = 0.95: 0.957;
- beta = 0.98: 0.965.

So schedule-free on the sphere stays ~0.02 behind tuned cosine at this horizon (and ~0.035 at 8000
steps).

**Geodesic averaging does not help either** (`sphere_average="geodesic"`: slerp running mean, the
intrinsic mean; nlerp lags for far-apart points). Best tuned: 0.9585 at 128 and 0.8549 at 512, vs
0.9577 / 0.8521 extrinsic. Curvature recipe at 128: 0.9652, identical. So how the sphere average is
formed does not matter. The gap is intrinsic to schedule-free on this constrained geometry; its
mechanism is open. (Refined above: the sphere helps cosine far more than schedule-free.)

**Curvature along schedule-free steps** (`experiments/sf_curvature.py`): t* = -g.s / s'Hs along the
optimizer's update direction at y, on a held-out batch, median over training:

| d_model | angle 2^-5 | angle 2^-3 (tuned optimum) |
|---:|---:|---:|
| 128 | t* = 2^-6.7 | t* = 2^-5.7 |
| 512 | t* = 2^-6.2 | t* = 2^-5.3 |

- The curvature adapts to the step (edge-of-stability-like): larger steps find flatter regions.
- At the tuned optimum, y's actual step (1 - beta) eta = 2^-6.3 is ~0.5-0.66 t* at both widths. At
  2^-5 it is ~0.25-0.3 t*.
- So the feedback eta = c t* / (1 - beta), with c ~ 0.6, has its fixed point near the tuned angle at
  both widths.

**Tested: curvature feedback, lr-free** (method "sf-curv"; angle DoG until the first measurement,
then t* every 100 steps, smoothed in log space; 2000 steps, seed 0):

| d_model | tuned schedule-free | angle DoG | curv c = 0.5 | c = 0.7 | c = 1.0 |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.958 | 0.972 | **0.965** | 0.962 | 0.980 |
| 512 | 0.852 | 0.866 | **0.854** | 0.858 | 0.878 |

- With no lr, it lands within 0.002-0.007 of the best tuned schedule-free angle at both widths. It
  ends at 2^-3.4 / 2^-3.3, next to the tuned 2^-3.
- c = 0.5-0.7 is flat. c = 1 runs away, because t* keeps growing with eta.
- Cost: one Hessian-vector product per 100 steps.
- The lr-free recipe (sphere + schedule-free + curvature feedback, c = 1/2) is now 0.023-0.025 behind
  tuned cosine. That is the sphere-averaging gap, not the estimator.
- **Robustness** (c = 0.5):
  - seeds 1-2 (median): 0.973 at 128 (tuned schedule-free 0.959, cosine 0.941); 0.861 at 512 (0.858,
    0.833). So it is within 0.003-0.014 of tuned schedule-free and 0.028-0.032 behind tuned cosine.
  - Depth x4: 0.882, vs angle DoG 0.872 and tuned schedule-free 0.859. The angle climbs slowly
    (2^-6.1 at step 100, only 2^-4.2 at the end vs tuned 2^-4), so it spends most of training
    under-stepped. The feedback adapts too slowly at depth. Fix to try: measure more often early, or
    drop the log-smoothing while the angle is still rising. (Tried, above: neither helps beyond seed noise.)
- **Without schedule-free it fails** (momentum HyperP + `CurvatureFeedback`, 2000 steps). The angle
  rises throughout training at every c (e.g. 2^-8.5 -> 2^-6.7 at c = 0.25, 2^-6.5 -> 2^-3.7 at c = 1).
  Loss is 1.08-1.42 vs tuned cosine 0.966 / 0.840. Along a momentum direction t* keeps growing with
  the step (edge-of-stability), so there is no fixed point near the optimum. Schedule-free's averaging
  is what makes the feedback stable.
- In the engine: `CurvatureFeedback(EngineOptimizer(schedule_free=True, lr_free=True), c)` reproduces
  the experiment exactly (loss 1.19176, angle 2^-3.78 at step 320). The optimizer's update direction is
  factored into `EngineOptimizer._direction`, bit-identical to before (max |diff| 0 on HyperP and muP,
  momentum and schedule-free).


**The recipe is in the engine**: `EngineOptimizer(schedule_free=True, lr_free=True)` reproduces the
experiment's estimator exactly (identical angle trajectory and eval loss, 100-step check).

**Why the estimator stops short under schedule-free.** At the tuned schedule-free angle, the z path
has rotated ~pi/2 by the end (theta_T 1.52-1.55), i.e. it is fully decorrelated from init, and the
coherence statistic is just that saturation. With averaging, the best constant step is the largest
stable one (Polyak-Ruppert: averaging removes the noise floor), not the edge of coherence. DoG
targets coherence, so it lands 1-2 octaves low.

A consistent reading: the gradient point y = 0.9 x + 0.1 z moves ~(1 - beta) = 0.1 of z's step.
- At the best schedule-free angle (2^-3), y moves ~2^-6.3 per step, at the tuned cosine peak
  (2^-6..-7).
- At the estimator's 2^-5, y moves ~2^-8.3, the tuned constant optimum.

So the estimator finds the constant-lr optimum, and averaging / annealing let the best step sit 1-2
octaves higher. Next: a stability-type criterion for schedule-free
(grow until the loss at y stops improving or becomes unstable), or a theory for the saturation
point.

## 2026-09-30 — The best angle sits at the "edge of coherence": displacement ~ sqrt(tau) eta sqrt(T)

> **Audit item 9:** sqrt(tau) here came from the EMA formula. Muon's real walk is 1.29x smaller, so
> at the tuned angle the path is ~1.2-1.3x more coherent than momentum alone, not exactly as coherent.

Setup: HyperP geometry with engine rules on the modern transformer. One scalar is left, the step
angle eta. `experiments/angle_free.py` measures the RMS angle each sphere matrix has moved from
init by the end (theta_T), at constant eta:

| d_model | eta multiple | theta_T | C = theta_T / (eta sqrt(T)) | loss |
|---:|---:|---:|---:|---:|
| 128 | x0.25 | 0.33 | 8.8 | 1.376 |
| 128 | **x1 (tuned)** | 0.83 | **5.5** | **1.202** |
| 128 | x4 | 1.48 | 2.5 | 1.321 |
| 512 | x0.25 | 0.25 | 8.6 | 1.212 |
| 512 | **x1 (tuned)** | 0.68 | **5.9** | **1.060** |
| 512 | x4 | 1.47 | 2.5 | 1.174 |

**Established.** At the best angle C ~ 5.5-5.9 at both widths. The theory candidate: a random walk
of momentum-filtered steps has displacement eta sqrt(tau T), with tau = (1 + beta) / (1 - beta) = 39
for Muon's beta = 0.95, so sqrt(tau) = 6.2. At the optimum the long-run path is as coherent as
momentum alone makes it: the edge of coherence.

**As an online estimator it does not work yet**, and the reasons are informative:
- Plain DoG in angle units (eta_t = max theta / sqrt(t)) targets C = 1. It overshoots to
  eta ~ 2^-2 rad/step within 50 steps (tuned 2^-7.2).
- The momentum-corrected version (eta_t = max theta / sqrt(tau t)) targets the right C. But it
  bootstraps too slowly from a tiny start in 488 steps (log-growth needs t >> tau ln^2(r*/r_eps)):
  loss 1.53-3.8, strongly r_eps-dependent.
- Displacement over short windows (60 steps) cannot tell learning rates apart: C / sqrt(tau)
  moves only 0.52-1.0 over a 16x range of eta. Momentum dominates at that timescale. Only the
  long-run drift discriminates.

**At 2000 steps it works against a constant lr** (exact momentum random-walk variance
sqrt(t tau - 2 beta (1 - beta^t) / (1 - beta)^2) in the early phase; eval loss):

| method | d_model 128 | d_model 512 |
|---|---:|---:|
| tuned constant angle (best 2^-8; 2 seeds) | 1.032 / 1.034 | 0.897 / 0.903 |
| angle-DoG, r_eps 1e-2, no lr given (2 seeds) | 1.000 / 1.009 | 0.879 / 0.890 |
| tuned angle + cosine decay (best 2^-6 at 128, at the grid edge; 2^-7 at 512) | 0.940 | 0.831 |

- The estimator ends at 2^-8.0 +- 0.4 at both widths, i.e. on the tuned constant angle, and beats
  the tuned constant lr by 0.01-0.03.
- It is insensitive to r_eps over [3e-3, 3e-2] at 512 and [1e-3, 3e-2] at 128.
- 1e-4 is still bootstrapping at 2000 steps (loss 1.079 at 128), as the log-growth argument
  predicts.
- It is deterministic: the seed-0 rerun matched exactly.

**The remaining gap is the schedule.** The estimator trails a tuned cosine schedule by 0.05-0.06.
With decay, the best peak angle is 1-2 octaves above the best constant angle. The estimator targets
the constant-lr optimum and only decays gently, as its displacement saturates. Candidates:
- schedule-free averaging on the sphere (an open problem, CLAUDE.md);
- a decay whose shape (not level) is set by the estimator.

Compare the earlier engine-Prodigy, which trailed tuned constant Adam by 0.11-0.15.

## 2026-09-30 — Geometry presets on a modern transformer: all transfer; HyperP best; nGPT stream hurts here

`experiments/geometry_presets.py`. Setup:
- engine transformer with RoPE, SwiGLU, RMSNorm, QK-norm, no biases; 2 layers;
- TinyStories bytes, 488 steps;
- 2 seeds; lr grid 2 octaves apart, with fitted optima.

| preset | d_model 128 | d_model 512 | fitted best lr, 128 -> 512 |
|---|---:|---:|---|
| mup | 1.268 | 1.124 | 2^-6.73 -> 2^-6.74 |
| unit (u-muP gauge) | 1.311 | 1.170 | 2^-4.50 -> 2^-4.43 |
| unit + derived op constants | 1.308 | 1.176 | 2^-4.03 -> 2^-4.06 |
| hyperp | **1.201** | **1.066** | 2^-6.48 -> 2^-6.92 |
| ngpt | 1.340 | 1.188 | 2^-7.64 -> 2^-7.15 |
| synthesis (nGPT stream + sphere + unit) | 1.236 | 1.099 | 2^-6.37 (2^-6.73) -> 2^-6.73 (2^-7.51) |

- **Every geometry's engine rules transfer lr across 4x width within ~0.5 octaves.** muP's is exact.
- **HyperP is best**: -0.058 vs muP at 512.
- **The normalised (nGPT) stream costs** 0.03-0.12 here: ngpt is worst, and the synthesis loses to
  plain HyperP. This is a small model on a short run. nGPT's reported gains are at scale and with
  its s_qk / s_u scaling vectors.
- **Unit scaling's gauge** (equal relative steps for every matrix under Adam) is ~0.05 worse than
  muP. That is consistent with the per-group finding that equal relative steps are not the optimum.
- **Exact op constants change nothing measurable** (1.308 vs 1.311): pre-norm and Adam absorb
  activation scales.

**Head constant on this model**: 2^-2.3 at both widths (no drift), worth ~0.005 nats. A learned
logit scale neither removes it nor helps. The drift seen on nanoGPT does not reproduce here.

## 2026-09-30 — Unit-scaling constants derived: init statistics predicted layer by layer

`tensor_engine/constants.py` computes unit scaling's O(1) constants by integrating over the
assumed input distribution; nothing is fitted:
- activation RMS by 1-D Gauss-Hermite: relu 0.7071 (exact), gelu 0.6521, silu 0.5965;
- activation correlation between positions by 2-D quadrature;
- causal attention's average from the softmax weights of i.i.d. scores.

u-muP fits its attention and gated-SiLU constants empirically.

`GraphModel.predicted_rms` propagates (RMS, rho) through the concrete model at init. rho is the
mean cross-position cosine, which:
- non-zero-mean activations create;
- attention's overlapping causal averages create (queries t, t' share min(t, t') + 1 keys);
- sums mix;
- RoPE removes.

**Validation** (`experiments/init_rms.py`, `init_rho.py`; modern transformer, width 128, 4 layers,
random tokens):
- RMS is within 7% everywhere. At layer 1, attention is 0.478 measured vs 0.447 predicted. With
  independence assumed it would be 0.278.
- Correlations are within +0.01-0.07. For example, attention's rho grows 0.32 -> 0.85 over 4
  layers; predicted 0.33 -> 0.92.
- Layer-0 attention with independent values: 0.290 vs 0.278.

**Unit scaling from theory.** `GraphModel(unit=True, seq_len=...)` divides each activation's and
attention's output (per layer) by its predicted RMS:
- random tokens: every tensor is unit within 2-4%;
- text: attention was 1.46, because repeated bytes correlate values. With the corpus's unigram
  repeat probability sum_b f_b^2 = 0.072 as `input_rho` (a data statistic, like P_eff), attention
  is 1.09 / 0.97 and activations 0.94 / 1.07. The remaining error is sequential structure beyond
  unigram repeats.

This replaces the engine's hand-set `value_independence` beta with a computed correlation (not yet
wired into the exponent engine).

## 2026-09-30 — A near-zero embedding init is an lr schedule in disguise (all of ArchScale's gain)

HyperP optimizer split (`sphere_groups.py --direction hyperp`), 2 seeds; best eval loss over a
global lr grid:

| init | d_model 128 | d_model 512 |
|---|---:|---:|
| engine (unit embedding, head std ~ 1/n) | 1.416 | 1.315 |
| ArchScale (embeddings std 1e-4, head 0.02) | 1.357 | 1.218 |
| embeddings 1e-4 only | 1.364 | 1.211 |
| head 0.02 only | 1.405 | 1.297 |

- The tiny embedding init is essentially the whole gain.
- With it, the best global lr moves from 2^-6 (128) to 2^-7 (512), so transfer is less clean.

**Explanation (theory, not yet validated).** The embedding feeds a norm, so its scale is pure gauge:
with init scale s and Adam lr eta its relative step is eta/s.
- A tiny init is a very large relative lr. It decays by itself as the embedding grows (roughly ~t
  under coherent Adam steps), so the relative step falls ~1/t: an automatic annealing schedule.
- A multiplier sweep at unit init (up to x4) cannot reproduce that.
- The engine's maximal-init desideratum (largest stable sigma) picks unit init for embeddings.
  That is wrong at the constant level.
- **Exact zero init matches 1e-4** on the traced nanoGPT: 1.364 (128) and 1.216 (512), same
  protocol.
- **But it does not carry over to the modern transformer** (RMSNorm, no biases, RoPE;
  `geometry_presets.py --zero-embed`, rules derived with `init={"embed": "zero"}`):

  | | d_model 128 | d_model 512 |
  |---|---:|---:|
  | muP, unit embedding | 1.268 | 1.124 |
  | muP, zero embedding | 1.399 | 1.159 |
  | HyperP, unit embedding | 1.201 | 1.066 |
  | HyperP, zero embedding | 1.295 | 1.064 |

  So "one constant removed" is withdrawn.
- A 1e-4 init on the modern model separates the two explanations (same grid):
  - muP: 1.239 / 1.103, a small gain (-0.02 to -0.03);
  - HyperP: 1.194 / 1.066, no effect (within 0.007).

  So exact zero is a dead start here: without biases, every RMSNorm block outputs 0 at step 0. Under
  HyperP the embedding init is not a sensitive constant at all, and the best lr still transfers
  (2^-7.2 -> 2^-7.6).

**Head constant: the radius theory is out.** HyperP's head wants a smaller angle with either init:
- engine init: 2^-3.3 (128) and 2^-3.95 (512);
- ArchScale init: 2^-2.74 and 2^-3.59.

A drift of about -0.75 octaves per 4x width, whatever the radius, rules out the "frozen radius sets
the constant" theory (which predicted a drift of 0 and -2). It suggests the head's lr exponent on
the sphere is ~n^-0.35..-0.4, between the engine's width-independent AdamH-head rule and the
n^-1/2 of the sign-update envelope where the head's P_eff << n. Open.

**GraphModel fixes, which affect earlier GraphModel runs:**
- The engine transformer had no position information: a learned position embedding is added.
- Free contraction multipliers (attention scale) got base value 1, which with QK-norm made the
  scores std ~sqrt(head_dim) at init, i.e. near one-hot attention. They now use unit scaling's
  base constant 1/sqrt(base size summed over).
- The earlier GraphModel probes (depth coherence, block coherence) ran with near one-hot attention.
  Rechecked after the fix, and the conclusions stand:
  - own-update shared fraction c^2 = 0.54-0.59 at every P = 8..2048;
  - at 64 blocks, coherence 5.7-6.0 of 8 for own updates and 1.2-2.6 for the propagated rest;
  - the propagated rest dominates at 4-16 blocks.

## 2026-09-30 — Equal per-step relative change does not set the constants, on the sphere either

`experiments/sphere_relative.py` (HyperP, engine init) measures each group's relative output
change per step and the head's P_eff, then compares the multiplier that equalises relative change
with the swept optimum (`sphere_groups.py`: head 2^-3.3 at 128 and 2^-3.95 at 512, others ~x1).

| group | implied by equal change (vs hidden) | swept optimum |
|---|---:|---:|
| head | about 0 to +1 | -3.3 / -4.0 |
| embed | +1.5 to +2.2 | ~0 (flat) |
| vector | +1.4 to +2.5 | ~0 to +0.6 |

So on the sphere too, the groups that change less per step do not want more lr.

**A Stein formula is suggestive at best.** 2^(-1/2 log2(1 + (2/pi) n / P_eff)) with the head's
measured P_eff (2-3.5 after training) gives -2.4 (128) and -3.3 (512). That is within ~1 octave of
the sweep, with the right drift. But its premise, that the head's output moves sqrt(n/P_eff)
times more per step, is contradicted by the direct measurement, so the match is not treated as a
theory.

What the geometry removes by construction:
- base init scales (unit rows / stream / gauge);
- matrix weight decay and epsilon (sphere, normalised step);
- the residual multiplier constant (learned nGPT step).

The collapse of the hidden / embedding / vector lr constants on the sphere is measured, not
derived.

Next: whether a learned logit scale (nGPT's s_z) absorbs the head constant; the head radius is a
frozen logit temperature on the sphere.

## 2026-09-30 — Hypersphere optimizers collapse most per-group lr constants

`experiments/sphere_groups.py`. Same protocol as `group_lr.py`: GPT, width 128, 2 seeds, best
global lr, then one group's lr x 2^k. On the sphere, matrices take a step of lr * ||W|| along the
normalised direction and are retracted to their init radius, as ArchScale's hyperball. Per-parameter
lr exponents come from the engine's `Sphere(...)` rules. "hyperp" follows HyperP's code:
- hidden matrices MuonH;
- the 2-D head AdamH (it sits in the AdamW group, which applies the hyperball to 2-D params);
- the token embedding excluded from the sphere (plain Adam);
- vectors Adam.

Best multiplier per group, in octaves (flat = insensitive):

| setup | loss at x1 | embed | hidden | vector | head |
|---|---:|---:|---:|---:|---:|
| engine Adam (muP-style) | 1.518 | +0.86 | -1.55 | -0.45 | flat |
| MuonH, all matrices | 1.433 | -1.6 (flat) | +0.2 | +0.6 | -2.2 |
| AdamH, all matrices | 1.576 | -0.8 | -0.3 | +0.8 | flat |
| HyperP | 1.414 | -0.45 | +0.37 | +0.66 | <= -2 (edge) |

- On the sphere the lr of every matrix is a relative step (an angle), so the groups share units.
  Embedding, hidden and head constants then agree within ~0.5-1 octave (AdamH). Under HyperP, only
  the head is off.
- The loss available from per-group tuning shrinks:
  - engine Adam: 0.02-0.03 per group, 0.06 combined;
  - HyperP: < 0.006 for embed / hidden / vector, ~0.024 for the head, which wants a ~4x smaller
    angle.
- What remains is a vector-vs-matrix constant of ~+0.6 octaves (vectors on plain Adam), plus the
  AdamH head.
- HyperP at one global lr (1.414) beats engine Adam with hand-tuned per-group constants (1.452).
- Unit scaling's gauge is built in on the sphere (dynamics do not depend on the init/multiplier
  split). Unit scaling with plain Adam (u-muP) was not tested separately.
- Not established: 2 seeds only (seed noise ~0.01-0.03), width 128 only.

## 2026-09-30 — Per-group lr constants matter (~0.05 nats) and transfer across width

Setup: GPT (2 layers, TinyStories bytes, 1M tokens, engine rules traced from the nn.Module).

**Sweep** (`experiments/group_lr.py`, width 128, 2 seeds). One group's lr is multiplied by 2^k
around the best global base lr 2^-6. Best multipliers:
- hidden matrices 2^-1.55;
- embeddings 2^+0.86;
- vectors (norm gains, biases) 2^-0.45;
- head: flat, insensitive.

So embeddings want ~2^2.4 and vectors ~2^1.1 the hidden lr.

**Tuned constants help and transfer** (`experiments/group_constants.py`, 3 seeds, global lr grid
2^-7..2^-4). Median eval loss, best over the grid:

| d_model | one global lr | tuned constants (from width 128) |
|--------:|--------------:|---------------------------------:|
|     128 |         1.511 |                            1.452 |
|     512 |         1.424 |                            1.382 |

- The best global lr stays at 2^-6..2^-5 at both widths, and the basin is wider.
- Consequence for the central hypothesis (CLAUDE.md): with the engine's exponents, one global
  scalar is not enough. A few per-group constants (hidden / embedding / vector) are needed. Once
  set, they transfer across width, as the exponents do.

**Theories of the constants, tested against the sweep** (multiplier vs hidden):

| theory | embed | vector |
|---|---:|---:|
| equal per-step relative output change (`relative_update.py`) | +5.5 | +4.9 |
| equal accumulated relative change over the run (`accumulated_update.py`) | +3.6 | +3.7 |
| quadratic-model optimal step t* = g.s / s'Hs per group (`curvature_lr.py`), after 200 steps | +3.2 | +0.7 |
| measured | +2.4 | +1.1 |

- Equal per-step change: wrong.
- Accumulated change: wrong. Step coherence over the run is similar in every group (4-6 of a
  possible 22), so it does not explain the gap.
- Quadratic model: within ~1 octave. Its absolute hidden value (2^-6.6) is also near the swept
  optimum (2^-7.55). Noisy early in training (after 50 steps: embed +5.3).
- Hidden layers' outputs end ~5x away from their init values. Init-relative change is not the
  right yardstick in this regime.

**Using the quadratic-model constants directly.** Constants from `curvature_lr.py` after 200
steps, with no sweep: hidden 2^-0.64, embed 2^+2.52, vector 2^+0.07, head 2^-0.52, relative to 2^-6.
Best eval loss at width 128 is 1.496, against 1.511 with one global lr and 1.452 with the swept
constants. So the probe captures about a quarter of the gain: the embeddings are over-predicted and
the hidden lr is not lowered enough. The quadratic model is greedy and ignores the long horizon, so
it is a partial predictor, not a theory of the constants.

## 2026-09-30 — Correction: blocks' own updates DO add coherently over depth; no dilution K

This corrects the "K ~ 20-50" entry below. Its coherence measured each block's *total* output
change, which mixes two channels. Measured separately (engine CompleteP rules, alpha = 1, 5 Adam
steps; `experiments/depth_decompose_channels.py`, `experiments/block_coherence.py`):

| P | blocks | own: \|sum\| | own: coherence | rest: \|sum\| | rest: coherence | total: \|sum\| | total: coherence |
|--:|-------:|------------:|---------------:|-------------:|----------------:|--------------:|-----------------:|
| 512 | 4 | 169 | 1.27 | 641 | 1.02 | 682 | 1.05 |
| 512 | 16 | 145 | 2.35 | 324 | 1.02 | 371 | 1.14 |
| 512 | 64 | 165 | 4.98 | 194 | 1.19 | 268 | 1.60 |

- "own" is s dW x, the engine's "shared" channel. "rest" is changes of the block's input propagated
  through it (the "local"/"prop" channels). A coherent sum has coherence sqrt(blocks) (8 at 64).
- **Own updates add coherently** (audit item 10: the 5-step table above implies c^2 ~ 0.15-0.37,
  growing with depth; 0.5 is the one-step value): shared fraction c^2 ~ 0.5 after one sign step, only weakly
  dependent on P (0.53 -> 0.42 for P = 8 -> 2048). Their summed size is flat in depth under
  alpha = 1, exactly CompleteP's assumption.
- This holds although the output gradients of different blocks are nearly orthogonal per position
  (cosine 0.01-0.05 at 16-64 blocks). The likely shared part is the positive mean of features
  such as GELU outputs. It makes sign updates rank-one-like whatever P is (as in
  `sign_update_theory.py`).
- The Stein prediction for one block (0.83-0.99) overestimates the cross-block share by ~2x. The
  coherent vectors are not identical across blocks.
- **Propagated changes add incoherently** and fall as ~L^-0.45 under alpha = 1. They are 2-4x
  larger in constant than the own part at small depth, so they dominate the total until ~64 blocks.
  At 64 blocks they partly cancel the own part: total < own.

**Consequence.** The exponents are CompleteP's: alpha = 1 keeps every block's own update maximal
and O(1) in total. The low total coherence at practical depths is a constant-factor crossover
between channels (a question for tracking O(1) constants), not a dilution of the shared direction.
- `Graph(depth_dilution=...)` stays as a modelling option, but no measurement supports it. The
  default is fixed K, i.e. coherent.
- The alpha = min(L^-1/2, sqrt(K)/L) prediction is withdrawn.
- Whether alpha = 1/2 transferring in Complete(d)P relates to the propagated channel dominating at
  practical depths is open.

## 2026-09-30 — HDiT's P_eff saturates with width: muP's 1/n is asymptotically right for Adam

`experiments/peff_hdit.py` measures P_eff after 100 Adam steps. Setup: lr scaled as 1/width from
2^-9 at 64, which keeps every width healthy (final loss 0.224 -> 0.205).

| d_model | down qkv | down up | mid qkv | merge | split |
|--------:|---------:|--------:|--------:|------:|------:|
|      64 |        6 |       7 |      19 |    11 |    10 |
|     256 |        4 |       9 |      31 |    13 |    15 |
|    1024 |        5 |      11 |      36 |    16 |    20 |
|    2048 |        4 |      12 |      37 |    17 |    21 |

- P_eff levels off by 512-1024. Every layer sits in the coherent regime (P_eff << n), where
  lr ~ sqrt(P_eff)/n. So 1/n is the asymptotic rule.
- The lr drift measured at widths 64-512 is a finite-width correction from P_eff still growing
  there: sqrt of a 1.5-2x growth is 0.3-0.5 octaves.
- The earlier, larger values (6-44 growing to 512) were measured at a fixed lr 2^-9. P_eff depends
  on the training state, not only on data and architecture.
- Artifact to avoid: at width 1024 with lr 2^-9 the run stalls (loss 0.96) and P_eff collapses to
  ~1. A P_eff probe must check the run is healthy.

## 2026-09-30 — (Superseded above) Depth coherence has its own dilution K ~ 20-50; alpha = min(L^-1/2, sqrt(K)/L)

**Measured** (`experiments/depth_dilution.py`). Setup:
- 5 Adam steps, engine CompleteP rules;
- independent random tokens from an 8192 vocabulary, with random targets;
- 3 seeds per cell.

Coherence of the blocks' contributions: |sum| / sqrt(sum |each|^2) = sqrt(1 + L c^2), where c is
the relative size of the direction the blocks share.
- Implied c^2 ~ 0.015-0.05 at every P = 8..2048 and every d_model = 64..1024.
- It does NOT fall like 1/P: c^2 P grows from ~1 to ~30 over that range.
- At P = 8 and 4 blocks, c^2 ~ 1/P. At more blocks, c^2 falls to the floor.
- So the shared direction is mostly position-independent. Likely the gradient's common part (e.g.
  pushing every position's prediction toward the marginal), which positions cannot dilute.

This falsifies the hypothesis in "Block updates add up far less coherently" below, that the shared
component is diluted by ~1/sqrt(#positions). That entry's data used repeated tokens with a
deterministic target map, which is a different setting.

**Engine.** The sum over blocks is max(L / sqrt(K), sqrt(L)) with its own effective count K
(`Graph(depth_dilution=...)`), separate from the P_eff that dilutes Adam's updates. The maximal
residual multiplier is then min(L^-1/2, sqrt(K)/L):
- alpha = 1/2 (Complete(d)P) while L < K;
- alpha = 1 (CompleteP) beyond.

With the measured K ~ 20-50 blocks, practical depths straddle the crossover. That fits both papers
seeing transfer, but it is a prediction, not yet validated by a transfer sweep. What sets K, and
whether it drifts during training (5 steps only here), is open. With K fixed (the default), every
earlier result is unchanged.

**The same unified sum model covers the other cases** (`rules.sum_gains`). Each term is a shared
direction of relative size K_eff^-1/2 plus an independent fluctuation, so the sum is
max(K / sqrt(K_eff), sqrt(K)):
- aligned (K_eff = 1);
- CLT (K_eff = K);
- Adam's sign updates (K_eff = P_eff);
- attention's value average (K_eff = T^beta).

**Solver changes:**
- Free multipliers and gradient scales (hence epsilon and SGD learning rates) get envelopes. The
  graph is evaluated along sampled directions as one axis (`Graph.along`).
- Extraction is joint per group of coupled axes. Slopes are read only at interior rays, with an
  Euler check.
- A gradient coupled in several independent groups gets the min over combined pieces, verified on
  mixed rays. Example: a block's epsilon is min(L^-1/2, sqrt(K)/L) x min(n^-1/2, sqrt(P_eff)/n).

**Bug fixed.** In backward, a weight's grown part used the aligned gain fan_out. It now uses the
optimizer's update structure, transposed. The old rule made gradients grow with width once P_eff
scaled.

**HDiT.** The shared conditioning's gradient is the max over the two stacks (the shallower one
dominates). The old product underestimated it, so its epsilon was too small.

## 2026-09-30 — The engine derives Adam's coherence law itself

The sign-update theory below is now part of the engine's semantics rather than a separate
calculation. Adam declares `update_structure = "sign"`. `rules.update_gains` gives a sign update
two gain terms, max(fi - P_eff/2, fi/2), which come from the Stein's-lemma derivation.
`Graph(positions=...)` declares how P_eff scales, so the solver sees two constraints per linear layer.

The optimal exponent is concave and piecewise linear in the axis growth rates. `solve._couplings`:

- samples it along several directions and reads each piece off finite differences;
- rejects samples on a kink, where the forward and backward slopes disagree;
- keeps the pieces that bind;
- verifies V = min(pieces) at every sample, then emits an `Envelope`.

For a hidden Adam layer the engine emits lr = min(n^-1/2, P_eff^1/2 n^-1). This matches the closed
form at every tested (n, P_eff) (`tests/test_coherence.py`). With P_eff fixed it reduces to muP's
1/n, and SGD is unaffected. The same extraction handles HDiT's multi-stack conditioning, where the
rule is the min over the two stacks' depth rules, so the deeper stack binds.

Not established: predicting HDiT's measured drift also needs P_eff's width dependence. That
dependence comes from the data and from training (see the next entry), so today it is a user input.
The next step is to make it a measured frontend input.

## 2026-09-30 — Theory of Adam's update coherence; it accounts for HDiT's lr drift

**Derivation** (sign approximation to Adam's first step; features independent across the feature index,
Gaussian CLT over positions). For G = sum_p g_p x_p^T over P positions and dW = -eta sign(G), split
G_ij = g_qi x_qj + R_ij and apply Stein's lemma, E[X sign(aX + R)] = sqrt(2/pi) a / sqrt(a^2 + var R):
each of the n input coordinates contributes a coherent mean sqrt(2/pi) c_qi and an O(1) fluctuation, so
    RMS(dW x_q) = eta sqrt(n) sqrt(1 + (2/pi) n / P_eff),   eta* ~ n^-1/2 (1 + (2/pi) n / P_eff)^-1/2,
with, for positions correlated through rho_pq (cosine similarity of x_p, x_q),
c_qi = (rho g)_qi / sqrt((g^T rho g)_i) and P_eff = 1/<c^2> (P if independent, 1 if fully shared).
So muP's 1/n is the n >> P_eff limit (with a sqrt(P_eff) constant); n << P_eff gives n^-1/2.
`experiments/sign_update_theory.py`: measured vs predicted within ~3% for n = 64..4096, P = 16..16384;
with a shared feature mean (ReLU-like) the action is coherent at any P (~600 vs 33-207 predicted
without it), explaining the earlier MLP dilution result.

**HDiT** (`experiments/peff_hdit.py`, after 100 steps): P_eff is small, 6-44, because positions are
strongly correlated, so layers are in the coherent regime (n >> P_eff). My earlier "width < positions"
hypothesis was wrong. But P_eff grows with width (64 -> 512: 6 -> 11, 7 -> 18, 19 -> 44, 11 -> 39,
10 -> 42), and eta* ~ sqrt(P_eff)/n then raises the best base lr. With the measured P_eff and no fitting,
the formula predicts drifts of +0.45..+1.10 octaves by layer (merge +0.95, split +1.10, ff +0.73); the
measured drift is +0.94.
Resolved above (saturates by width 512-1024). Was open: why P_eff grows with width. In the infinite-width limit the correlations converge to a fixed
kernel, so P_eff should saturate (then muP's 1/n is asymptotically right and this is a finite-width
correction); if it does not, the engine needs a P_eff-aware rule. Measure P_eff at widths 1024-2048.

## 2026-09-30 — HDiT: engine rules cut lr drift ~3x but over-correct; independent level widths

**Bracketed sweep with sub-grid optima** (`lr_transfer.py --arch hdit --widths 64,512`, lr 2^-13..2^-6,
2 seeds, per-seed parabola fit in log-lr; ranges are the seeds):
- engine: optimum 2^-8.89 [-9.08, -8.70] at width 64, 2^-7.95 [-8.18, -7.71] at 512: +0.94 octaves;
- standard: 2^-8.48 [-8.62, -8.33] at 64, 2^-11.07 [-11.16, -10.98] at 512: -2.59 octaves.
The engine reduces the drift ~3x but does not remove it, and over-corrects (its optimum rises with
width): the implied hidden-lr exponent is ~ -0.69, not -1. Best loss at 512: 0.1584 vs 0.1597.

**Independent level widths** (`trace(..., axes=...)`, `HDiT(width_outer=, width_mid=)`): merge (outer ->
middle) gets init and lr ~ 1/width_outer (a readout of the outer level, an input layer of the middle),
split ~ 1/width_mid, each level's weights only their own axis, no coupling. Coordinate check varying each
width alone (`experiments/coord_check_axes.py`): engine median slope +0.04 / -0.07 vs standard +0.73 /
+0.10, but merge/split changes shrink as width_outer grows (slopes about -0.4), starving the middle level.

**Hypothesis (untested).** Both are the same over-correction: the 1/n rule assumes rank-one-like updates
acting coherently over the whole fan-in. With ~8000 positions per batch against widths 64-512, the summed
gradient is high-rank and Adam's update acts more like a flat-spectrum update (n^-1/2); n^-0.69 lies
between. The update structure would then be a crossover in fan-in vs positions per batch (an envelope
rule), tying in with the depth-coherence finding. Test: far fewer positions per batch should shrink the
drift.

## 2026-09-30 — HDiT LR transfer at widths 64-512 (weaker than first stated)

Correction (user review): this sweep does not show the optimum staying put. The engine's best lr moved
2^-9 -> 2^-8 between widths 64 and 128, and at width 512 neighbouring lrs differ by 0.0005, inside the
noise of 2 seeds; what it shows is a flatter, width-stable basin. Standard's optimum is not bracketed at
256-512 (2^-10 is the grid edge), so nothing can be said about where it sits, only that high lrs blow up.
A better test: grid extended both ways and a parabola fit in log-lr for a sub-grid optimum per width.

Original entry:

`experiments/lr_transfer.py --arch hdit --widths 64,128,256,512` (CIFAR-10 diffusion, 400 steps,
2 seeds, lr 2^-10..2^-6; plot `results/lr_transfer_hdit.png`):
- Engine: best lr 2^-9 / 2^-8 / 2^-8 / 2^-8; loss 0.1725 / 0.1666 / 0.1598 / 0.1592, monotone in width.
- Standard: best lr 2^-9 / 2^-9 / 2^-10 / 2^-10 (bottom of grid, not bracketed); higher lrs blow up at
  large width (0.47-0.67 at 2^-6 for widths 256-512); best loss 0.1722 / 0.1658 / 0.1622 / 0.1665 —
  worse at 512 than at 256.
This confirms the reading below: the engine's small-width drift settles, and standard's apparent
stability over 32-128 was a small-width coincidence. At width 512 the engine beats standard's best by
0.007 (0.1592 vs 0.1665).

## 2026-09-30 — CNN and HDiT LR sweeps: small widths are not decisive; coordinate checks are

`experiments/lr_transfer.py` on CIFAR-10, 400 steps, 2 seeds, lr 2^-11..2^-6.
- CNN (widths 16-128): engine best lr 2^-6 / 2^-6 / 2^-7 / 2^-6 (grid edge: not bracketed), loss
  improving with width. Standard: 2^-7 / 2^-8 / 2^-7 / 2^-8, no clear drift, and slightly lower loss
  than the engine at widths >= 32 at this short budget.
- HDiT (widths 32-128, diffusion eps-prediction): engine best lr drifts up 2^-9 / 2^-8 / 2^-7;
  standard stays at 2^-9 with about equal loss.
- Coordinate check (`experiments/coord_check_frontend.py`, 10 steps, widths 32-256): under engine rules
  HDiT's module output changes are flat (median slope +0.01 over 29 modules; exception: the
  zero-initialised AdaNorm conditioning linears, +0.10..+0.37). Under standard parameterisation they
  grow ~width^0.93 (median), the token-split projection's change going 0.12 -> 27 from width 32 to 256.
So standard's stable optimum over 32-128 is a small-width coincidence (its instability had not reached
the loss-optimal lr yet), and the engine's drift over the same range is most likely finite-width; to
confirm, sweep widths 256-512.

AdaNorm conditioning linears, resolved as finite-width: extending the coordinate check to width 512,
their per-step changes grow from 32 to 256 and then level off (e.g. 0.217 -> 0.211, 0.278 -> 0.269,
0.258 -> 0.250 from 256 to 512; the largest, mid.0.ff.norm.linear, 0.315 -> 0.337). A wrong exponent
would keep growing at a constant rate. Neither zero init (exponent-neutral here) nor the conditioning
vector being shared across positions (it strengthens the aligned-update assumption and only matters
along position axes, not width) changes the width rule. Median slope over all modules to 512: +0.03.

## 2026-09-30 — HDiT: per-stack depth axes, and shared conditioning couples them

`tests/hdit.py` (fx-traceable HDiT after k-diffusion) traces through the frontend with no issues:
per-level widths get hidden rules, patch-in input rules, patch-out readout rules, per-head cosine
temperatures and the lerp factor vector/scalar rules. `tests/models.py::hdit_graph` adds depth: the
encoder and decoder stacks scale with `depth_outer`, the middle with `depth_mid`.
- With free branch multipliers each stack derives its own alpha = 1 (1/L of its own axis), and each
  stack's parameters carry only their own depth in eps. The shared mapping network needs no depth
  factor (each block's conditioning effect is scaled by 1/L, cancelling the sum over L blocks).
- With alpha = 1/2 stacks the mapping network's output reaches every block of every stack, so its lr
  must shrink with both depths: engine gives L_outer^-1/2 L_mid^-1/2 (x 1/n). Mixed alpha = 1 outer /
  1/2 middle: L_mid^-1/2 only.
- Resolved (later the same day): axes are solved separately, so each per-axis rule is a monomial and
  their product is conservative when a quantity feeds several stacks. `derive` now also solves pairs of
  axes growing together (inits and multipliers held at their per-axis solutions) and reports
  min(...) "envelope" rules where the learning rate couples: the mapping network gets
  lr ~ min(L_outer^-1/2, L_mid^-1/2) / n. Only these eight parameters couple; single-stack models and
  alpha = 1 HDiT have none. Also: with the stacks declared, the frontend traces HDiT's depth directly
  (`stacks=`), giving each stack's zero-initialised output projections lr ~ 1/L of its own axis.

## 2026-09-30 — LR transfer on a real model, rules traced by the frontend

`experiments/lr_transfer.py` (+ `plot_lr_transfer.py`): nanoGPT-style model (2 layers, fixed
head size 16, widths 64-512), TinyStories bytes, 1M tokens, Adam with 5% warmup, median of 3 seeds.
Rules come from tracing the ordinary nn.Module (`tensor_engine.frontend`), applied as param
groups + re-init relative to width 64.
- Engine: best lr 2^-6 at every width, bracketed (2^-7 .. 2^-3); loss 1.594 / 1.467 / 1.417 /
  1.396, monotone in width.
- Standard (PyTorch default init, one global lr): best lr 2^-6 / 2^-7 / 2^-8 / 2^-9 (halving per
  width doubling); best loss 1.607 / 1.489 / 1.464 / 1.438 — engine better at every width >= 128.
Established for this model and budget (3 seeds, x2 lr grid).

## 2026-09-30 — Correction: single-seed loss comparisons at this scale are within noise

Same config and seed reproduce exactly (deterministic), but seeds differ a lot: the small
transformer (d_model 64, 4 blocks, 2M tokens of TinyStories bytes, Adam, engine rules) gave eval
loss 1.737 / 1.653 / 2.032 at lr 8e-3 and 1.906 / 1.822 / 1.869 at 4e-3 for seeds 0 / 1 / 2
(occasional loss spikes). So differences below ~0.2 nats between single runs are not resolved.
This weakens the *loss* comparisons in the entries below (engine-Prodigy vs Prodigy, Prodigy vs
tuned Adam, the batch-size sweep's best-lr picks, the alpha=1/2 interior test). The step-size
facts (Prodigy's d levels, their width-invariance in engine coordinates) are separate
measurements and stand. Future validation: >= 3 seeds, report median and spread.

## 2026-09-30 — Per-step feature change is not a good lr-free target

`experiments/feature_change.py`: lr sweep (2e-3..3.2e-2) in three settings (text / word-shuffled
text at batch 16, text at batch 4), logging on a fixed probe batch the relative change per step
of the final hidden state, logits, MLP activations and attention output. Within a setting the
change barely moves over a 16x lr range (final hidden state 0.053-0.086 for text at batch 16), so
a controller targeting it would be badly conditioned; and its value at the best lr differs
between settings (~0.086 / 0.052 / 0.044). (Best-lr picks here are single-seed; see above.)

## 2026-09-30 — Prodigy in engine coordinates: d becomes width-invariant; its level is the gap

`tensor_engine/prodigy.py` (ScaledProdigy, identical to reference Prodigy when all scales are 1)
and `experiments/param_free.py`: engine-initialised CompleteP-style transformer, TinyStories
bytes, 2M tokens, batch 16x128, 4 blocks, one seed. Eval loss:

| width | Prodigy (d at end) | engine-Prodigy (d at end) | Adam, engine rules, lr tuned at 1x |
|---|---|---|---|
| 1x  | 1.882 (5.4e-3) | 1.882 (identical) | 1.737 (lr 8e-3) |
| 4x  | 1.538 (1.2e-3) | 1.490 (4.6e-3)    | 1.395 |
| 16x | 1.344 (3.0e-4) | 1.348 (4.6e-3)    | 1.236 |

- Established: in engine coordinates the estimated d is width-invariant (5.4e-3, 4.6e-3, 4.6e-3);
  plain Prodigy's d falls ~1/width, tracking the hidden matrices that carry most gradient mass,
  so embeddings and vectors get steps ~width x too small. Tuned Adam transfers across 16x width.
- Loss: engine-Prodigy better at 4x (-0.05), tied at 16x; within single-seed noise at 16x.
- Both Prodigy variants trail tuned Adam by 0.11-0.15 nats at every width. The d estimate
  settles in the first ~10% of steps at ~5e-3 vs the tuned 8e-3: Prodigy's d-hat is a lower
  bound on the distance to the solution and underestimates the best lr by ~1.5-2x here.
- So the geometry fixes "which step size for which layer"; the remaining obstacle to lr-free
  training is the level of the single scalar.

**Depth** (16 blocks, width 1x): tuned Adam's lr is still 8e-3 (the engine's CompleteP depth rules
transfer), but Prodigy's d drops to 3.5e-3 (loss 1.521 vs Adam 1.488): the underestimate is
0.68x at 4 blocks and 0.44x at 16, so no single fixed correction would be reliable. (With alpha =
1 all engine depth ratios are 1, so both Prodigy variants coincide here.) Cause: the reference
d-hat averages per-group estimates weighted by raw gradient mass, and gradient sizes differ
between groups by powers of width and depth, so the weighting moves with the model's shape.

**Coordinate-pooled estimator** (`pooling="coordinates"`: per-tensor estimates averaged with equal
weight per coordinate): d 2.3e-3 / 2.9e-3 / 2.0e-3 at 1x-4-block / 4x-4-block / 1x-16-block, loss
1.963 / 1.513 / 1.495. Not more shape-invariant, and lower (likely pulled down by embedding rows
of rare tokens that barely receive gradient). It keeps growing through training instead of
freezing after ~10% of steps, acting like a warmup, which probably explains the near-tie with
tuned Adam at 16 blocks.

**Engine-weighted estimator** (`pooling="engine"`: each group's gradients divided by the engine's
predicted gradient-entry scale before pooling): final d 3.8e-3 / 3.6e-3 / 2.5e-3 (more consistent
across shapes) but d starts low and climbs late (1.4e-3 at 10% of training at 4x width); loss
1.886 / 1.600 / 1.513 — worse than the reference at 4x width. Across all three estimators, how fast
d reaches a good level early matters more than how groups are weighted. Reweighting the
Prodigy estimator does not solve the level problem; a different scalar estimator is needed.
Single seed throughout.

## 2026-09-30 — Batch-size validation: the sweep sat at the noise/signal crossover

**Sweep** (`experiments/batch_transfer.py`, results/batch_transfer.txt): d_model 128, 4 blocks,
TinyStories bytes, 1M tokens, Adam, batches 8-64 sequences of 128, base lr grid x2, one seed.
- With the engine's noise-regime rule (lr ~ sqrt(B), 1 - beta ~ B, relative to B = 64) the
  best base lr was 0.008 / 0.016 / 0.008 / 0.008 for B = 8 / 16 / 32 / 64.
- With no batch rule (same raw lr and betas) the best raw lr was 0.016 / 0.008 / 0.008 /
  0.008 — no growth with B — and at B = 8 the loss was much better (1.955 vs 2.170): scaling
  1 - beta down to ~0.0125 at small batch hurt.

**Noise scale** (`experiments/noise_scale.py`, McCandlish two-batch estimator): B_noise ~ 10-30
sequences (1.2k-4k tokens) over the first 800 steps. The sweep straddles it: B = 8 near/below,
32-64 well above (signal-dominated), where the engine's own "signal" regime says no batch
scaling of lr or momentum — consistent with the baseline doing well. So the result does not
contradict the SDE rules; it shows they only hold well below B_noise and that the regime must be
chosen from a measured B_noise, not assumed.

**Implication.** Exponents cannot express the crossover. For normalising optimizers the smooth
form lr_opt ~ 1/sqrt(1 + B_noise/B) (sqrt(B) below, constant above) needs B_noise, a data- and
training-phase-dependent quantity that can be estimated online from gradient norms at two batch
sizes — the same kind of online estimate as Prodigy's d. Low-resolution evidence (one seed,
x2 grid, short budget); a clean test of the sqrt(B) rule needs batches well below B_noise.

## 2026-09-30 — Hypersphere optimizers: update spectrum decides the rule; HyperP's LM head

The engine now takes the spectral structure of matrix updates from the optimizer: rank-one-like
(SGD, Adam: acts with gain fan_in) or flat over min(fan_in, fan_out) directions (Muon's
orthogonalised updates: the same Frobenius size acts sqrt(min) more weakly). `Sphere(direction)`
keeps matrices on a Frobenius sphere of their init radius with steps rescaled to lr x ||W||, so
the lr is a relative step mu - sigma and weight decay is redundant.
- Muon's sqrt(fan_out/fan_in) rule comes out identical under either structure.
- MuonH (sphere + Muon direction): every matrix, embedding and unembedding included, gets a
  width-independent relative step (HyperP Thm 2); branch scale L^-1/2 gives hidden lr ~ L^-1/2
  (HyperP Thm 3). Outside the residual stack the engine gives no depth factor, whereas HyperP
  (and muP++) use 1/sqrt(d) on embeddings, vectors and the head (their empirical choice).
- AdamH on hidden matrices would need n^-1/2 (rank-one-like updates); on the head it is
  width-independent, consistent with HyperP using AdamH only there.
- Audit of the ArchScale code (MuonH run): LM head init std 0.02 independent of width and no
  output multiplier, so initial logits grow as sqrt(width) (engine: violates init stability;
  muP gives 1/n). Mild at practical widths because 0.02 is small, but not width-stable, and the
  sphere then fixes the head at that radius. `tests/test_sphere.py`.

## 2026-09-30 — Why unit-scaled attention needs a norm (muS), derived

**Engine result** (`tests/test_sequence.py`, sequence length T as a scaling axis,
`value_independence` beta: attended values behave like T^beta independent ones). Under muP the
attention logits vanish at init, so attention is uniform and its output is ~T^(-beta/2) of
the value scale; learned changes of the pattern stay Theta(1) (they concentrate coherently).
- muP rules themselves do not depend on T; the shrinking output at init is harmless for
  learning (nothing lazy).
- Requiring unit-scale attention output at init with a *static* factor (unit scaling,
  u-muP-style) forces the factor T^(beta/2), and then the attention pattern, the values and
  everything upstream feeding them (embedding, norm) must learn T^(-beta/2) too slowly to keep
  training stable: static unit scaling of attention trades away learning as T grows.
- A norm on the attention output gives exact unit scale with no laziness, for any beta.
- Only fully correlated values (beta = 0) avoid the tradeoff.

This is muS's choice of Res-Post-LayerNorm over square-root-softmax / fitted scales, derived
rather than found empirically, and it explains why they saw the problem as data-dependent: the
cost depends on beta, which the Zipf finding below shows is data- and training-phase-dependent.
Established at the level of exponents; not yet validated in training with a T sweep.

## 2026-09-30 — Batch and duration rules from one principle; epsilon disagrees with Complete(d)P

`tensor_engine/sde.py`: fixing the total injected noise and keeping every timescale fixed in
SDE time derives, from whether the optimizer normalises the gradient: SGD lr ~ B at fixed data
(linear rule), normalising optimizers lr ~ sqrt(B) (Malladi); lr and coupled weight decay
~ sqrt(B/D), 1 - beta ~ B/D, AdamLH decay ~ lr^2 (all Complete(d)P). Adam epsilon comes out as
B^-1/2 with no D factor (it tracks sqrt(v), set by per-step noise), vs Complete(d)P's
sqrt(D/B), which rests on their empirical "no change when B and D grow together" claim.
The signal-dominated regime (B above the gradient noise scale) is a separate input: the lr is
then stability-limited and batch-independent. Not yet validated by sweeps.

## 2026-09-30 — Gradient correlation across positions is unlearned structure, mostly Zipf early

**Setup** (`experiments/position_correlation.py`): TinyStories as bytes; a ladder of corpora
removing one layer of structure at a time (original -> sentences shuffled -> words shuffled
-> random bytes). For MLP weights of the engine-parameterised transformer (d_model 256,
8 blocks), P_eff = P sum|c_p|^2 / |sum c_p|^2 with c_p = g_p x_p^T (P for independent
positions, 1 for identical), within sequences vs length T (P_eff ~ T^beta) and across a
batch. One model per corpus, trained on it.

**Data.** Zipf s = 1.26 for all; Heaps ~0.6 for all three text corpora, including globally
shuffled words, so Heaps < 1/s (0.79) is a finite-sample Zipf effect, not burstiness.
Long-range byte repetition (C(d) ~ d^-0.36) exists only in the original text; shuffling
sentences removes it (story-level structure).

**Gradients.**
- At init beta ~ 0.65 for original, sentence-shuffled and word-shuffled text alike (random
  bytes 0.99), close to the Heaps exponent: within-sequence correlation at init is entirely
  repetition of frequent units (Zipf), not sequential predictiveness. Across the batch the
  sequences share one gradient direction (P_eff/B ~ 0.2: "learn the unigram distribution").
- Within ~300 steps this is learned away: beta -> 0.88-0.97 and the batch becomes
  noise-dominated (P_eff/B 0.85-1.0), i.e. the gradient noise scale grows as loss falls.
- Predictive structure leaves a small residual: beta 0.88-0.90 (original, sentence-shuffled)
  vs 0.97 (word-shuffled) after 1500 steps.

**Implications.** The effective-positions exponent is a property of *structure the model has
not yet learned*, so it changes with training phase: coherent early, near-independent later.
The conservative `local_depth_alignment="aligned"` protects the early phase. Caveats: bytes,
small model, simple text, short training; real tokenizers and harder corpora may leave more
predictive structure unlearned for longer.

## 2026-09-30 — What is shared across layers: direct updates yes, rotated changes mostly not

**Decomposition** (`experiments/depth_decomposition.py`, 32 blocks, d_model 256): each
block's MLP-output change splits into A = dW_down @ act (the last weight's own update) and
B = W_down @ d(act) (earlier changes pushed through that block's random W_down).
- A is largely coherent across layers: 3.3 of a possible 5.7 (iid tokens), 4.3-4.5 with
  repeated tokens. Its direction is set by the shared backward signal.
- B is incoherent (1.04 ~ random sum) for iid tokens, partly coherent (1.4-1.6) for
  repeated tokens, and ~4x larger than A. It dominates at practical depths, which explains
  the weak overall coherence below.

**Effective positions, not raw count** (`experiments/depth_alignment.py`, fixed 256
positions): fewer distinct tokens -> more depth coherence (64 blocks: 1.30 / 1.53 / 2.03 /
3.14 for 256 / 16 / 4 / 1 distinct tokens; 4 distinct ~ the 8-position run). So the
relevant quantity is the number of *independent* positions. Zipf/Heaps (distinct tokens
~ T^(1/s)) would then make it a power of sequence length: a natural exponent knob.

**Refuted mechanism** (`experiments/update_dilution.py`): a sign/Adam update's direct
action on features barely shrinks with batch (P^-0.07 from 1 to 1024 positions), so
"dilution by 1/sqrt(P_eff)" of the update's size is wrong; the effect is on direction.
SGD's action scales exactly as 1/P_eff (1/P iid, 1/#distinct when repeated) — the linear
batch-scaling rule falls out of the effective-position count.

**Engine change.** Parameter-driven change is now split into a "shared" channel (set
directly by an update: coherent over depth) and a "local" channel (rotated by a random init
matrix: incoherent for independent positions). `local_depth_alignment` defaults to
"aligned" (conservative: any fixed coherent fraction wins as L -> infinity at fixed batch),
which keeps CompleteP/Complete(d)P's rules. With "independent", alpha = 1/2 needs the
L^-1/2 LR correction only on stream-writing weights (W_o, W_down, their biases), and no
block is lazy.

**Test of that prediction** (`experiments/alpha_half_interior.py`, L = 2-32, 10 steps):
inconclusive. Both rule sets are stable; the engine's variant grows slightly faster
(stream slope +0.06 vs +0.02 iid; +0.07 vs -0.05 with repeated tokens, where B is more
coherent), and the interior-feature measure cannot separate the two because the stream's
own change drives block interiors either way. Needs larger L and loss/LR-transfer tests.

## 2026-09-30 — Block updates add up far less coherently over depth than assumed

> Superseded by "Correction: blocks' own updates DO add coherently over depth" above.

**Claim tested.** CompleteP's depth derivation (and the engine's `depth_alignment="aligned"`)
assumes the parameter-driven changes of the L residual blocks add coherently (a factor L),
because backward signals are shared across layers. With alpha = 1 this predicts a
depth-independent residual-stream change.

**Measured** (pre-norm transformer with QK-norm, engine CompleteP rules, Adam, 5 steps,
`experiments/coord_check.py --axis depth`, `/tmp` alignment probes):
- Plain muP (no depth scaling): stream change grows as ~L^0.60 — the known instability.
- Engine rules (alpha = 1): the growth is gone, but the stream change *decays* ~L^-0.44.
- Mean cosine between different blocks' contributions: 0.085 / 0.031 / 0.014 at 4 / 16 / 64
  blocks (~1/L); |sum| is 1.1-1.3x the incoherent value, vs 2-8x if coherent.
- Not a finite-width effect: identical at d_model 64, 256, 1024.
- Not a data effect: same for random targets and a learnable token map.
- Depends on positions per batch: with 8 positions (vs 256) a coherent component appears
  and grows with depth (|sum| 2.1x incoherent at 64 blocks).

**Interpretation (hypothesis).** The component shared across layers is diluted by roughly
1/sqrt(#positions) relative to per-layer fluctuations, so coherence only dominates beyond a
depth that grows with batch x sequence. CompleteP's rule is then the right *asymptotic* rule
but practical depths sit between the coherent and incoherent regimes, which may be why
Complete(d)P also sees alpha = 1/2 transfer. The depth rule therefore couples to the batch
axis. To do: make this part of the theory (track shared vs per-layer components with the
batch/position axis) rather than an assumption.

## 2026-09-30 — alpha = 1/2 vs alpha = 1 is a choice between two desiderata

With a free residual multiplier, maximality derives alpha = 1 (CompleteP). Imposing
alpha = 1/2 with depth-independent init reproduces Complete(d)P's alpha = 1/2 rules and the
engine flags every block tensor as lazy (own change ~L^-1/2), which is CompleteP's D3. So:
- alpha = 1/2: branches' summed contribution is Theta(1) at init (non-trivial signal
  propagation), but blocks learn lazily;
- alpha = 1: every block learns maximally, but branches vanish at init.
Both cannot hold at once. Without the depth-independent-init convention, the engine keeps
alpha = 1/2 blocks non-lazy by shrinking only each branch's last weight: the branch
multiplier and that weight's scale are gauge-equivalent, so "alpha" alone is not meaningful.

## 2026-09-30 — Final-norm Adam epsilon should scale as 1/n (Complete(d)P table)

Complete(d)P's Table 1 gives "output weights/biases/norms" a width-independent epsilon.
The final (pre-unembedding) norm gain's gradient is the hidden-state gradient
(W_out^T dlogits ~ 1/n) times the normalised input, so Theta(1/n). Measured at init:
grad x width = 0.044 constant over widths 128-8192. CompleteP's reference code (after its
epsilon fix) uses eps/m_N for ln_f, agreeing with the engine. Likely a table error.
