# Releasing against AutoP: gaps, its failures, and the user path

AutoP @20c99344 (JAX 0.10.2, CPU) and the engine (`cl-autop-differential`, torch 2.14.1, verified core built) run on
2026-12-25: the seven `experiments/autop_differential` cases, plus the probes of section 4. Source notes:
`docs/papers/autop.md`, `docs/research/autop.md` (branch `cl-autop`). "Runs" below means run here; "docs" means only
AutoP's documentation says it.

## 1. What AutoP has that we lack

Ranked by release impact. Route = the smallest rule or calculus instance; none needs a special case.

| # | Capability | Evidence | Route | Size | Running branch |
|---|---|---|---|---|---|
| 1 | Diagnose a given parameterization (`check(table)`: each missed requirement, by how much, next to which term, at `file:line`) | runs: README step 3 | Evaluate the derivation's LP rows at a user table (the as-written one is already read: trace's init stds, `read_optimizer`'s bases); a violated row is the finding. No new rule: the certificate's rows are the requirements | S (render) | none |
| 2 | Source-located refusals and violations | runs: `(at ap.py:124:29 (loss))`; ours: `unsupported op gt at gt` | Put `observed._traced_site`'s user frame on every op at trace; print it in `Violation`, conflicts, `FrontendError` | S | none (`docs/research/autop.md` (g)) |
| 3 | Any optimizer, read from its step code | runs: 6 hand-written steps traced | Class readers exist on master (`stock_reading.read_optimizer`: SGD, Adam, AdamW, ASGD, RMSprop); the principled route is the step lowered to term constructors (`compositional_rules.md`), which retires the registry | L | partial: `cl-optim-coverage-4` adds NAdam, RAdam, Muon, Adagrad readers; lowering not started |
| 4 | Comparisons and `where` in the forward | runs: `torch.where(z > 0, z*z, 0)` refused (`unsupported op gt`), AutoP answers μP | ATen lowering's `where` reader (scalar regions with jumps, todo "Scalar regions") | M | `cl-aten-i5` (I5 of the lowering; `where` is a later increment) |
| 5 | Batch lr without a duration exponent | runs: every engine batch lr is `undetermined` until γ_D is asserted; AutoP prints B^1/2 | `sde.py` ~278: render the B power (γ-independent at fixed D), leave only the D power undetermined | S | none |
| 6 | Muon's fixed-β batch schedule | runs: engine `Undetermined` (lr, ε); AutoP lr B, ε B^-1 (engine agrees with slow memory) | Fixed-memory stationary response and integrated covariance of the orthogonalised transform, as an instance of the existing fixed-memory calculus | M (theory) | none |
| 7 | Depth-μP as an output (α = 1/2 on request) | runs: `depthmup_*` are paper tables, the engine cannot be asked | A stated residual exponent α with its lr / ε factors (one `Assumptions` field read by the depth rows); CompleteP stays the default | S-M | `cl-branch-depth-exponent` is a November experiment, not this |
| 8 | einsum / `exp` of a router logit / causal mask from the runtime length / indexed RoPE buffer | differential todo (frontend refusals met while porting) | Generic `Ein` (lowering I8); a sub-Gaussian init law for a linear output; `tril` of a ones table of the traced length as the fixed table; follow an indexed buffer's lineage | S each, `Ein` M | `cl-aten-i5` (path to I8), `cl-fix-mask-extents` and `cl-frontend-holes-3` (table and extent lineage); `exp` and RoPE: none |
| 9 | Context / set size as a solved axis | runs: `autop(..., symbol="N")` gives exponents; `trace` renders none for a runtime position count | A traced position axis (`axes={"seq": ...}` read like a width, with the existing `position_mean` rule) | M | none |
| 10 | Auxiliary loss terms (L1 on activations, penalties) | runs: SAE loss `mse + 0.1 |z|` refused ("reads a reduction over the batch axis") | Objectives as a sum of traced terms, each its own cotangent source | M | none |
| 11 | Loops, graph nets, noise, SAM, weight-EMA, clipping thresholds, 35 Flax HF families | docs | Outside the release scope; each is a primitive or transform rule | L | none |

Not gaps (runs): LoRA over width (4/4 engine tables pass AutoP's `check`), soft MoE over experts (2/2), AdamW decay
(4/4), MLP width under SGD / Adam / Lion / Muon (10/10), depth with a two-matrix branch (8/8). LoRA rank is untested.

Engine defects the differential found, all fixed on `cl-autop-diff-bugs` (unmerged): the one-matrix branch's α depends on
the `multiplier(.., "res")` marker (reproduced here: `mlp1_mult_*` miss AutoP's check by 1/2), top-k's loose member sum
(W0's Adam ε reads E^1/2, measured Θ(1)), the logit-gain placement.

Decide before publishing: six of the nine transformer tables (literal, scaled, unscaled, rope, fused, fused_literal)
fail AutoP's `check` on one thing, W_q / W_k's Adam ε sized at the onset gradient, n^1/2 below AutoP's steady state;
with only that ε raised all six pass (reproduced). It is a stated convention (findings 2026-12-24), but every
transformer row of a public table reads "differs" until the trained-scale reading (`cl-eps-trained-scale`) is chosen or
the row carries the explanation. `heads` passes; `qknorm` is the logit-gain defect above.

## 2. Where AutoP is wrong, refuses or crashes

All rows run here. "Silent" = an answer with `meets=True` and no warning naming the problem.

| # | Program | AutoP | Engine | Verified by |
|---|---|---|---|---|
| A | `pip install -e .` as its README says, then its Quick Start | **crash**: resolves JAX 0.12.2, `KeyError: 'num_consts'` (`autop/symmetry.py:181`) | n/a (torch) | run in a fresh venv |
| B | Sum pooling of centred tokens over set size N, then a tanh layer | **silent, wrong**: `meets=True`, `init:W0` N^-1 (data read with a mean) | states the premise instead (`position-reduction initialization independence`: centred positions are orthogonal at init); no N exponent rendered (gap 9) | at AutoP's init the pre-activation RMS falls 12 → 0.73 over N = 16..4096, slope -0.50, 3 seeds: the layer dies |
| C | Textbook bias-corrected Adam / AdamW over batch | **false alarm**: its own answer reports `meets=False` (`term:pow:const^hp:r1 by -1`), 39-205 s; exponents are the SDE rules | derives the same exponents (lr B^1/2, 1-β B, ε B^-1/2, wd B^1/2), premises stated | `batch` case |
| D | Depth as a Python loop over a list of blocks (every `nn.ModuleList` model) | **refuses**: `StructureError` (needs `lax.scan` over stacked weights) | derives CompleteP from `nn.ModuleList` (`depth` case, 8/8 pass AutoP's own check) | probe, `depth` |
| E | Cross-entropy over a growing class count (vocabulary) | **refuses** ("scatter of a fixed number of entries") | derives (hidden Adam ε classes^1/2; init, lr fixed) | probe. Our ε is unconfirmed: measured hidden-gradient slope 0.03 at init, 0.15 after 30 Adam steps, K = 16..4096, 3 seeds. Not for the public table until refereed |
| F | Post-norm residual stack over depth | **refuses** (carry replaced each step) | derives (branch out L^-1, up lr L under SGD), on stated trained depth coherence | probe |
| G | Top-k routing over experts | **refuses** | derives; W0's ε is the loose E^1/2 here, fixed on `cl-autop-diff-bugs` | `moe_experts` |
| H | Number of training steps T | lr T^-1, `meets=True`, with a warning; its own sweeps give T^-0.24, T^-0.5 (docs) | `undetermined`, γ_D ∈ [-1, 0] | probe |
| I | One lr and one ε for the model (`Adam(model.parameters(), lr)`) | `meets=False`, 42 s, a compromise that moves the input layer's init to n^-1/2; a warning asks for per-leaf leaves | one base lr in, per-parameter groups out; table equals AutoP's per-leaf answer | probe |
| J | torch's coupled L2 under Adam | `meets=False`, readout init n^-3/2 | derives μP init with the decay rule (needs `training=`) | probe |
| K | SAE over dictionary size | **silent** (`meets=True`, dense reading; docs: active latents 47 → 280, loss 3-100× worse) | refuses (gap 10), for an unrelated reason | probe; the harm is docs only |

Docs only, not run: efficient-KAN solved to lr G^-4 with `meets=True` (training wants G^-1.2); heads at fixed width
H^0 against its own sweep's H^1/2; RoPE read n^-1/2 short when traced at head dims 8 and 16; float search (`yogi`
stops short); FORMULATION:204 contradicts its own suite (`docs/papers/autop.md` 9a.5).

### Public comparison table design

Four blocks, every row a pair of runnable programs at pinned commits, both run in CI of the comparison repo:

1. **Agreement** (credibility first): the 35 engine tables AutoP's own `check` accepts (width × 4 optimizers 10, AdamW 4,
   LoRA 4, depth 10, soft MoE 2, batch 4, heads 1). One line each.
2. **AutoP answers, and is wrong**: B (with the measured slope plot), C, K. Column "how you would find out".
3. **AutoP refuses or crashes, we derive**: A, D, F, G (after `cl-autop-diff-bugs`), E (after a referee).
4. **We refuse or leave open, AutoP answers** (stated honestly): gaps 4-10, each with our refusal text.

Columns: program (two links) · axis · AutoP verdict (`answers` / `wrong` / `false alarm` / `refuses` / `crashes`) ·
engine verdict (`derives` / `undetermined` / `refuses`) · evidence (command, or measured slope with seeds). Rules: no
row without both runs; a "wrong" needs a measurement, not a paper; H and I are user-experience rows, not errors.

## 3. The user path

AutoP: one call on a JAX program rewritten to its conventions (`lax.scan` training loop, a leaf per hyperparameter, a
key per parameter), exponents out, 4 s for the MLP. Ours: torch modules as written, exponents and applied groups,
1.2 s trace + derive, but nine names to import and seven calls before the first step.

**One call**, composed only of public pieces (`trace`, `read_optimizer`, `derive_for`, `parameterize`, `Traced.init_ /
apply_multipliers / param_groups`, `EngineOptimizer`, `lint`); no tuning, no constants:

```python
import tensor_engine as te

small = MLP(64)
plan = te.scale(MLP, example, like=torch.optim.AdamW(small.parameters(), lr=3e-3, weight_decay=0.01),
                axes={"width": (64, 128)}, layouts={"x": "BF"}, objective=te.MSE)
print(plan)                                   # table, premises, open coefficients, findings: one screen
model, optimizer = plan.build(width=1024)     # init, multipliers, groups; bases are `like`'s, at the small build
plan.check({"W1.weight": {"lr": -1.5}})       # gap 1: an existing table, row by row
```

`like` is read by `read_optimizer` (descriptor and base constants from the tuned small model); an engine descriptor
with `base_lr=` stays possible. `build` returns the stock class where it executes the update exactly, else
`EngineOptimizer`.

**Diagnostics** (each seen in a run here):
- A summary line first, as AutoP's `Result(meets=True, 1 answer, 2 exact symmetries)`: parameters, coefficients by
  level, undetermined, refused, gauge directions.
- An open coefficient is a short cell (`open: γ_D`) and one footnote. Today the batch table's lr cell is 300
  characters, repeated per parameter and column.
- Footnotes shared by every row print once, in one line (`unit loss gradient per entry` is 500 characters per table).
- Every refusal and violation names `file:line (function)` and the smallest rewrite (AutoP's "give each its own").
- Refusals that are frontend reach say so, apart from refusals of theory.

**Docs**: the README opens with the torch quick start above and the section 2 table; then "what is refused and why";
then a table of known rules reproduced (μP per optimizer, CompleteP, SDE batch rules, LoRA+), each a one-line command
as AutoP's `python -m autop.examples.<name>`; the 730-line reference moves below.

## 4. Probes

AutoP side (its venv); the engine twins are the same forward as an `nn.Module` through `trace`, `derive_for`,
`parameterize`. `adam_train` is the README's Adam scan with per-leaf `lr`, `eps`.

```python
def set_sum(sizes):                                  # row B
    N, k = sizes["N"], jax.random.split(jax.random.PRNGKey(0), 4)
    params = {"W0": jax.random.normal(k[0], (32, 8)), "w": jax.random.normal(k[1], (1, 32))}
    d = {"x": jax.random.normal(k[2], (4, N, 8)), "y": jax.random.normal(k[3], (4, 1))}
    hp = {"lr": {q: np.float32(1e-2) for q in params}, "eps": {q: np.float32(1e-8) for q in params}}
    def fn(params, d, hp):
        loss = lambda p: jnp.mean((jnp.tanh(jnp.sum(d["x"], 1) @ p["W0"].T) @ p["w"].T - d["y"]) ** 2)
        return loss(adam_train(loss, params, lambda q: hp["lr"][q], lambda q: hp["eps"][q]))
    return fn, (params, d, hp)
autop(set_sum, base={"N": 16}, symbol="N")           # meets=True, init:W0 -1, lr:W0 -1, eps:W0 +1
# measured: rms(sum_i x_i @ (W0 (N/16)^-1).T) for x ~ N(0, 1): slope -0.50 over N = 16..4096
```

Row D: the README MLP's blocks as `for i in range(L): h = h + gamma * relu(rms(h) @ p[f"A{i}"].T) @ p[f"B{i}"].T`,
`autop(..., base={"depth": 4}, symbol="depth")`. Row E: `-mean(take_along_axis(log_softmax(logits), y))` with the
readout `(K, n)`, `symbol="classes"`. Row F: `scan` of `rms(h + gamma * relu(h @ W1.T) @ W2.T)`. Row H: the README MLP
under SGD with `steps=sizes["T"]`. Row I: `hp = {"lr": 1e-2, "eps": 1e-8}`. Row J: `g + hp["l2"][k] * p[k]` before
Adam. Row K: `mean((relu(x @ enc.T) @ dec.T - x) ** 2) + 0.1 * mean(sum(|z|, -1))`, `symbol="dict"`.
