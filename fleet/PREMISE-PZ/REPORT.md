F200-PPZ | DONE | 4 of 6 probes reproduce a stated-but-refuted premise with wrong or missing output (sigmoid-family depth write, hashed ids, AMSGrad run max, repeated-selection difference); per-layer buffers and W(WᵀY) do not

# PREMISE-PZ: premises stated although the graph refutes them

Master `bbf02df`, verified core built (`python tools/build_core.py`, no `CoreUnavailableWarning` in any run), torch
2.16, CPU. Every repro goes through the public API (`trace` with `axes=`, `derive_for`, `parameterize`, and the README
setup path `Traced.init_` / `apply_multipliers` / `param_groups` / `EngineOptimizer` where something is executed).
Run from the repo root: `PYTHONPATH=fleet/PREMISE-PZ python fleet/PREMISE-PZ/<script>`. Raw output: `out/`.

| # | premise | verdict | wrong output |
|---|---|---|---|
| 1 | writes mean zero over depth | **confirmed**, under `depth_coherence=INDEPENDENT` only | branch factor `L^-1/2`, executed stream grows as `L^1/2` |
| 2 | spread ids | **confirmed** once positions grow with width | table SGD lr `n^2`, Adam eps `n^-2`; the same read of a 2-row table gets `n`, `n^-1` |
| 3 | run-max second moment tracks V | **confirmed** | no `NotMaximal` for AMSGrad where SGD gets five; executed step falls as `outer^-0.25…-0.41` |
| 4 | per-layer buffers differ | **not confirmed** on coefficients | premise is stated against bit-identical traced buffers, but only under `depth_tied=()`, and the factor stays `L^-1` |
| 5 | random forward independence / vanishing Z-dot | **not confirmed** | accepted (not refused); the read is sized coherently and the executed read is flat in width |
| 6 | repeated selection, differenced | **confirmed** | executed gradient exactly 0, lr / eps / decay offered, `lint` returns `[]` |

Not run: the test suite (nothing in the engine was changed), more than one seed per measurement, and any fix.

## 1. `writes mean zero over depth`: confirmed under the independent depth policy

`case1_sigmoid_write.py`, `out/case1_sigmoid_write.txt`. Block `x + multiplier(act(fc(x)), "branch")`,
`axes={"width": (16, 32), "depth": (1, 2)}`, ADAM.

| act | policy | derived `branch` | executed stream RMS at depth 4 / 16 / 64 / 256 (width 256) |
|---|---|---|---|
| sigmoid | default (aligned) | `L^-1` | 0.757 / 0.752 / 0.782 / 0.775 |
| sigmoid | `depth_coherence=INDEPENDENT` | `L^-1/2` | 1.153 / 2.073 / 4.039 / 8.025 |
| softplus | INDEPENDENT | `L^-1/2` | 1.583 / 3.288 / 9.529 / 61.586 |
| cos | INDEPENDENT | `L^-1/2` | 1.791 / 2.627 / 3.454 / 4.163 |
| relu (control) | INDEPENDENT | `L^-1` | 0.592 / 0.581 / 0.622 / 0.603 |
| tanh (control) | INDEPENDENT | `L^-1/2` | 0.649 / 0.650 / 0.688 / 0.663 |

Stated in each failing row: `writes mean zero over depth | at ('add',)`, reason
`add: act sigmoid: no exact linear own rule, so its mean over the blocks is not derived`; `forward['add'] = 1`.
Sigmoid doubles per 4x depth (exactly `L^1/2`).

Limits of the finding:
- Under the default policy the factor is `L^-1` (trained coherence already forces it) and the stream is flat. The
  wrong coefficient needs the user's `Assumptions(depth_coherence=INDEPENDENT)`, which is a statement about the
  *updates*; the init mean is the engine's own reading.
- Without a derived multiplier (`x + act(fc(x))`) sigmoid, softplus and cos are refused `Infeasible [depth]` under both
  policies: correct. `exp` is refused at trace (`neither a bounded range nor a sub-Gaussian law`).
- cos grows slower than `L^1/2` at these depths (cos of a growing stream decorrelates); softplus faster (the write
  grows with the stream).

Where: `roles.py:249-254`. `forward_zero` (`roles.py:241`) already finds the term added identically in every block
(`adds`), but the inexact-rule branch returns `_Mean(False, ...)` unless `centred_mean` is not None, dropping `adds`.
Relu is right only because it has a `centred_mean`.

General fix: in that branch, ask the existing decider `primitives/base.py:2914 conditional_mean(t, *given)` (the core's
`bounds.conditional_mean`, `base.py:1838-1841`) for the output's mean given the block's inputs. Nonzero: the write
carries a per-block mean, return a coherent (`L`) mean with `adds=True`. Zero: `MEAN_ZERO` is proved, not stated.
`None`: keep today's stated reading. No activation is named.

## 2. `spread ids`: confirmed

`case2_hashed_ids.py`, `out/case2_hashed_ids.txt`. `nn.Embedding(8 * width, width)` read at `ids % 2`, then
`head(tanh(.))`, `CROSS_ENTROPY`, `widths=(32, 64)`.

With 16 positions per example the share `max(1/rows, 1/uses)` (`rulelang/vocabulary.py:60-68`) is `1/16` at every
width, so nothing moves: hashed, direct and 2-row tables all get SGD lr `n`, Adam eps `n^-1`. With the example's
sequence length equal to `width`:

| table | stated | grad entry | SGD lr | Adam eps |
|---|---|---|---|---|
| `Embedding(8w, w)` at `ids % 2` | spread ids, window ids, uniform id growth | `n^-2` | `n^2` | `n^-2` |
| `Embedding(8w, w)` at `ids` (control) | uniform id growth | `n^-2` | `n^2` | `n^-2` |
| `Embedding(2, w)` at `ids % 2` (what is executed) | spread ids, window ids, fixed id law | `n^-1` | `n` | `n^-1` |

Executed (hashed model, head at `n^-1`, target determined by the id): 2 rows touched of 256 / 512 / 1024 / 2048 / 4096;
reached rows' gradient RMS 1.151e-02, 5.156e-03, 2.561e-03, 1.335e-03, 6.307e-04 at width 32…512: slope −1, the
2-row rule's `n^-1`, not the derived `n^-2`. SGD lr is one power of width too large, Adam eps one too small.
(With random targets the slope is about −1.5: label noise averaging over the growing positions, not the share.)

Where: `frontend.py:8195-8206`. `domains` holds `None` because no table reads the raw tokens (`token_domain`,
`frontend.py:8179-8185`), so `maps` is `None` and `self.state(SPREAD_IDS, WINDOW_IDS)` runs with no reach check; the
premise's own text promises the refusal ("refused where a map of the tokens alone reaches rows growing slower than its
table", `assumptions.py:2793-2797`).

General fix: the reach check needs the ids' domain, not a table. Take it from the traced token values where no table
bounds them (the recorded input's distinct ids per build), run `id_maps` / `reached` (`frontend.py:8281`, `8315`) on
that, and apply the existing `grows_as` refusal (`frontend.py:8227`). A map whose image is enumerated should take the
enumerated path (`graph.IdMap`), which gives the hashed table its true 2-row share.

## 3. `run-max second moment tracks V`: confirmed

`case3_amsgrad_peak.py --torch`, `case3_amsgrad_executed.py`, `out/case3_*.txt`.
`AMSGRAD = Chain(Elementwise(amsgrad=True), "amsgrad")`.

Derivation, `model_zoo.readout_into_stack(final_norm=True)` and a torch module of the same shape:
- SGD: `grad_peak` above `grad` for five parameters, five `NotMaximal` issues, e.g. `W_a's step ... is sized at its
  run's peak gradient max(inner^(-1/2) outer^(-1/2), outer^-1), above its training-scale one outer^-1`.
- AMSGrad: same `grad`, `grad_peak None`, `issues: []`, `unsettled: []`, rules identical to Adam's; only
  `STATED: run-max second moment tracks V | at: ()`, with no site and no decision.

Executed (torch module traced along `outer` and `depth`, inner fixed at 16, README setup, `EngineOptimizer`, 80 steps,
fresh batch per step with 30% label noise, betas (0.9, 0.9), one seed). Shortfall = `rms(sqrt(V)) / rms(sqrt(max V))`
read from the optimizer's state at the last step:

| parameter | SGD's derived peak / train | shortfall at outer 64 / 256 / 1024 / 4096 | slope |
|---|---|---|---|
| `w_a.weight` | `outer^-1/2` | 0.368 / 0.276 / 0.173 / 0.109 | −0.29 |
| `merge.weight` | `outer^-1/2` | 0.338 / 0.230 / 0.146 / 0.089 | −0.32 |
| `blocks.0.down.weight` | `outer^-1/2` | 0.229 / 0.141 / 0.079 / 0.041 | −0.41 |
| `w_in.weight` | `outer^-1/2` | 0.589 / 0.532 / 0.352 / 0.211 | −0.25 |
| `w_out.weight` (no gap) | 1 | 0.707 / 0.675 / 0.650 / 0.631 | −0.03 |
| `blocks.0.up.weight` | (see below) | 0.598 / 0.574 / 0.577 / 0.619 | +0.01 |

The stream start grows from 0.072 / 0.039 / 0.017 / 0.010 at init to 0.68 / 0.59 / 0.45 / 0.39 (final loss 0.77-0.81, not memorised). The step falls with
width where the peak is above training and is flat where it is not. Slopes are shallower than −1/2: 80 steps, the
stream at outer 4096 has not finished growing.

Two things to know:
- `up` has a derived SGD gap but no executed AMSGrad shortfall: its gradient is exactly 0 at step 1 (zero-init `down`),
  so its run max never sees the init-scale gradient. The peak has to be read per parameter, as SGD's already is.
- On the three-axis trace (`outer`, `inner`, `depth`) setup refuses this ray with `OpenBranchConstants`
  (`merge.weight.init_std = min(inner^(1/2) outer^-1, outer^(-1/2))`); with inner fixed it is accepted.

Where: `calculus.py:1587` appends the premise for every AMSGrad optimizer; `calculus.py:148-151 sized_by_peak` is
`noise_powers(...)[0] > 0`, so `solve.py:5265 steps_grow_with_gradient` is False and `solve.py:4519-4520` never calls
`_peak_sized_steps` (`solve.py:4451-4478`).

General fix: let the transform declare what its step's size remembers. A run max of V is sized by the run's peak with
degree −1, an EMA is not. Make `sized_by_peak` read that declaration, then `_peak_sized_steps` computes
`onset.peak_gradients` for those parameters and `peak_sized_step` emits `NotMaximal` with `(grad / grad_peak)^1`; state
`RUN_MAX_SECOND_MOMENT` only at parameters whose peak equals their training gradient, decided `DERIVED` as `SGD_PEAK`
is at `solve.py:4477`.

## 4. `per-layer buffers differ`: not confirmed

`case4_layer_buffers.py`, `out/case4_layer_buffers.txt`. Blocks with a `register_buffer("shift", randn(width))`.

- Default reading is the safe side: `STATED: per-layer buffers coincide`, `branch: L^-1`, executed stream flat
  (1.408 at every depth for `c + b_l`). "Differ" appears only with the user's `Assumptions(depth_tied=())`.
- Under `depth_tied=()` the premise *is* stated against buffers that are bit-identical in every block
  (`STATED: per-layer buffers differ | at ('add_1',)` for `c + b_l` and `0*c + b_l`), but the factor stays `L^-1` in
  every form I could trace, because the non-buffer part of the write is read coherent. No wrong coefficient.
- The trace cannot produce differing buffers at all: per-block draws are refused,
  `stack 'blocks': added blocks do not execute the same operations as the base block` — `_block_graph` compares buffer
  values (`frontend.py:4710`, `_fx_key` `frontend.py:4660-4661`). A buffer-only write (`x + multiplier(shift)`,
  `zeros_like(x) + shift`) and a depth-scaled one (`c / depth + shift`) are refused at trace.
- The `sqrt L` under-read exists on a hand-built `Graph` with `depth_tied=()`; it is the repo's own negative control
  (`tests/test_depth_tied.py:307-316`).

Remaining defect: a premise the trace has already refuted is stated. Fix: `_load_check_buffers`
(`frontend.py:2189-2200`) holds every layer's buffer; compare them once and record on the graph whether they coincide,
so `_tied_stated` (`solve.py:9236-9249`) decides "differ" / "coincide" from values and refuses `depth_tied=()` over a
write whose buffers coincide.

## 5. `random forward independence` / `vanishing Z-dot`: not confirmed

`case5_transpose.py`, `out/case5_transpose.txt`. All three forms are accepted by the frontend, and both premises are
stated, but no size is wrong:

- Square `W (Wᵀ y)`: `forward['linear_1'] = 1`. Executed RMS 1.433 / 1.439 / 1.379 / 1.402 at n = 64…4096 against
  1.037 / 0.999 / 0.986 / 0.999 for independent `W (Vᵀ y)`: a constant √2, no width exponent. (For square `W` the
  coherent `n σ²` and the CLT `σ² sqrt(mn)` coincide.)
- `W` of shape 8 x width, where they differ by `n^1/2`: derived `init_std = n^-1/2`, `forward: w.weight n^-1/2,
  linear_1 1`, i.e. the coherent size. Executed at the engine's init: 0.3654 / 0.3390 / 0.3292 / 0.3326 at width
  64…4096. Flat.
- Tied `E[ids] Eᵀ`: `init_std = n^-1/2`, `forward['linear'] = 1`, the coherent diagonal.

The premises are legitimately stated for the first (`Wᵀ y`) read; what is missing is only that `stated`
(`defn/matrix.py:199-213`) does not say the second read was taken coherently. Cosmetic.

## 6. Repeated selection, differenced: confirmed

`case6_repeated_selection.py`, `out/case6_repeated_selection.txt`.
`h = tanh(inp(x))[:, [0, 0]]`, `head(h[:, 0] - h[:, 1])`.

- Executed: `inp.weight.grad` and `head.weight.grad` max abs `0.0`.
- Engine: accepted. SGD `inp.weight lr=n`, `head.weight lr=n^-1`; ADAM `lr=1, eps=n^-1` and `lr=n^-1, eps=1`.
  `issues: []`, `lint(traced, opt)` returns `[]` (no `dead` finding).
- Stated: `correlated operands do not cancel | at ('sub',)`, `repeated selection`,
  `consumer-sum noncancellation | at ('getitem',)`, `dense gradient support`.

The graph refutes all four: both operands of `sub` are the same entries of the same tensor.

Where: `provenance.py:900-907 NONCANCELLING` is stated for operands sharing a source without asking whether they are
the same tensor at the same coordinates; `frontend.py:10620` allows repeats under `assumptions.py:914
REPEATED_SELECTION`.

General fix: decide it from structure. The selection's index table is fixed and known, and `lineage.read_overlap`
(used at `provenance.py:896`) already compares read entries; when two operands of a signed sum read identical entries
of one tensor with opposite signs, the sum is exactly zero. Read it as zero (the lint's dead-gradient pass then reports
both parameters) instead of stating non-cancellation. The same check covers `h - h` reached through any reshape or
selection, with no special case for `[0, 0]`.

## Side observation

`frontend.multiplier` markers are process-global: after `Traced.set_multipliers`, a second `trace` in the same process
of a model using the same marker name fails with `graph check output differs (max abs difference …)`. The repros run
one model per process for that reason. Not investigated further.
