# F200-D12: initialisation as users write it

Master bbf02df, torch + verified core built (`tools/build_core.py`). Repros: `python fleet/D12/pN.py [case]` from the
repo root; raw output in `pN.log`. All runs trace under ADAM / MSE (p4's token model: CROSS_ENTROPY).

**Verdict.** Init written inside `build` is read (sample std of the seed-0 base build), HF `apply(_init_weights)`,
`trunc_normal_`, `orthogonal_`, constants, zero heads and const biases included. Eight cases where the read init is
not the applied one, or a refusal misleads, follow. Not run: the pytest suite (out of scope), conv / attention models.

## Findings

### 1. Zero-init of one block by depth index is read as zero-init of every block (silent)
`p2.py zero_last`, `zero_first`. `nn.init.zeros_(m.blocks[-1].down.weight)`, axes `depth: (1, 2)`.
- Got: `base_init['blocks.0.down.weight'] = ('const', 0.0)`, rule init `None`; `init_` at depth 4 zeroes **all four**
  `down` weights (module's own: three at 0.072, one at 0). Nothing stated. The depth-2 probe build has block 0 random
  and block 1 zero and still passes.
- Expected: refusal (init law differs across a stack's blocks), or a per-block init reading.
- Where: `frontend.py:5498-5500` (`record_param` keeps the first reading per engine name, base build only),
  `frontend.py:5484` (`is_zero`), `frontend.py:1402` (plan reads the one entry for every block).
- Fix: classify each stack parameter's init on every block of every probe build and refuse when `base_law` kind or
  the std's fitted law differs across blocks.

### 2. Per-block init std collapses to block 0's (silent)
`p2.py per_index`: `std = 0.01 * 10**i` on block i.
- Got: module's own `down` stds 0.01 / 0.1 / 1.0 / 10.0; after `init_` all four 0.0013. Stated: only "module init
  redrawn".
- Expected: refuse or state. Same lines and fix as 1.

### 3. `param_groups` accepts a model whose init is not the rule's
`p3.py post_construction_no_init_`, `zero_head_after_trace`.
- Got: target re-initialised by the user at std 5.0 (rule plan 0.198 / 0.077 / 0.017), `init_` never called:
  `param_groups` returns groups. Same for a head zeroed after `init_` (traced as random).
- Expected: refusal or a stated premise; lr and eps are derived at the rule's init.
- Where: `setup_plan.py:111-114` checks `apply_multipliers` ran, nothing checks the init.
- Fix: `param_groups` compares each parameter's RMS (and zero / non-zero kind) with `init_plan` within the sample
  std's band, refusing otherwise; exact for `zero` and `const` kinds.

### 4. A non-zero-mean init is read as zero-mean at small base builds; the verdict flips with the base width
`p1.py "uniform(0,1) hidden"`, `"mean 0.5 std 1 hidden"`, `p3.py seed_dependent_classification`.
- Got: `nn.init.uniform_(fc2.weight, 0, 1)`, widths (4, 8): `('normal', 0.277)`, rule `n^(-1/2)`, redrawn zero-mean
  (mean 0.5 dropped). Widths (16, 32): `('rescaled', 0.577)`, rule `n^-1`, refused.
- Expected: one verdict for one init.
- Where: `init_law.py:22,137`: the F bound at alpha 1e-9 is 38.1 for 16 entries (2.14 for 256); a mean of 0.5 at
  std 0.29 gives a ratio near 7.
- Fix: test on the pooled entries of all probe builds (and both seeds), and state the test's detectable mean per
  parameter in "module init redrawn" instead of only alpha.

### 5. `padding_idx` row and partial zeros are redrawn
`p4.py padding_idx`, `p3.py partial_zero_rows`.
- Got: `nn.Embedding(32, w, padding_idx=0)`: padding row norm 0 before, 7.99 after `init_` (torch never updates that
  row, so it stays). Half-zero `fc2` rows: 0 of 64 zero after `init_`. Stated only as "dependence between the
  module's entries is not kept".
- Expected: keep exact-zero support, or refuse.
- Where: `init_law.py:124-139` (`base_law` has no support reading), `frontend.py:1402-1422`.
- Fix: a per-entry zero-support reading over the probe builds; a structured support is kept (mask after the draw)
  or refused, as `refuse_zero_gain` already does for gains.

### 6. A trainable checkpoint has no path; the refusal recommends what was already passed
`p3.py checkpoint_in_build`, `p4.py` checkpoint cases.
- Got: `load_state_dict` in `build`, trainable, `trace(..., pretrained=True)`: refused with "...or declare it
  pretrained (`trace(..., pretrained=...)`)". `pretrained` only reaches `requires_grad=False` parameters
  (`frontend.py:5620-5621`). Frozen + `pretrained=True` refuses differently: "init_coherent reads ['fc2.weight
  along n4'] CLT, sums nothing decides".
- Expected: the refusal names the real condition (frozen), or fine-tuning from a checkpoint is supported.
- Where: `frontend.py:1418-1420`.

### 7. Seeding inside `build` is refused as "not a zero-mean draw"
`p1.py "manual_seed in build"`, `"own generator"` (`torch.manual_seed(0)` in `__init__`, or `generator=`).
- Got: all parameters `rescaled`; same refusal text as 6. The refusal is sound, its reason is wrong.
- Where: `init_law.py:133-134`, message `frontend.py:1418-1420`.
- Fix: the message distinguishes "identical under both seeds (deterministic or self-seeded build)" from a detected
  mean.

### 8. The base constant is one small sample's std
`p1.py trunc_normal`: `trunc_normal_(std=0.02)` on the 2x4 head reads 0.0278 (+39%), on fc2 0.0194; default
Linear head 0.279 vs 0.289 written.
- Documented in `trace`'s docstring (relative error 1/sqrt(2 numel)) but not stated in the output; it becomes the
  transferred base constant.
- Where: `init_law.py:139`. Fix: pool the two seeded base builds and the probe builds through the fitted width law.

## Checked and consistent
- `constant_(fc2.weight, 0.01)`: `const`, rule `n^-1`, applied 0.01/16. Const biases kept exactly.
- `eye_` on a hidden matrix: refused (growing fan-in, not a zero-mean draw).
- Zero head in `build`: `const 0`, init `None`, stays zero.
- GPT-2 `0.02/sqrt(2L)` and a width-dependent std: read at the base build, then moved by the engine's exponent
  (`L^-1 n^(-1/2)`); the user's own exponent is overridden without a statement that it differed (by design; the
  three builds would allow stating it).
- `sparse_`, `orthogonal_`: redrawn Gaussian at the read std, covered by "module init redrawn".
