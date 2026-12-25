# F200-S21: frontend periphery (fx_rewrites, fx_ops, buffers, init_law)

Master bbf02df, torch 2.16.0, CPU. Run: `cd fleet/S21 && python repro_N_*.py`.
The verified core was still compiling when the repros ran (`tools/build_core.py` had not finished in the time box),
so they ran on the engine's no-core path. All four findings are in Python frontend / init code that the core does not
enter; not re-run with the core.

Severity: W wrong coefficient or wrong model silently, P unstated or unchecked premise, C cosmetic, V verification gap.

## Answers

- **Is the graph-equals-model check after the rewrites?** Yes. `_canonical` (`frontend.py:2021`) applies every
  rewrite, the builder reads the rewritten graph, then `_check_graph` (`frontend.py:2574`) compares the engine graph
  to the *original module's* forward (outputs and projected gradients, 1e-8 relative, float64). A rewrite that
  changed a value at the base build would fail it. Two things it does not see: the module's rounding at floating
  casts (F3, neutralised on purpose) and anything that differs only away from the traced sizes (none found: fixed
  `split(2)` / `tensor_split([2])` of a growing parameter are refused as not a power law).
- **Does init_law read the user's actual init?** It reads the *base build's constructor* init, numerically: sample std
  of the seed-0 build, classified against a seed-1 build (`init_law.base_law`). So `reset_parameters` and an
  `_init_weights` called in `__init__` are read; a checkpoint loaded in the builder reads as deterministic
  ("rescaled": kept, or refused on a growing fan-in with the advice to declare `pretrained`). The *target's* own
  values are never read: `init_` redraws them (documented). The reading itself is wrong in F1, F2 and F4.

## Findings

### F1 (W) A small random parameter with a non-zero mean is redrawn zero-mean
`repro_1_small_random_param.py`. `gate = rand(2) + 0.5` (positive, mean 1).
- got: `base_init ('normal', 0.1999)`; after `init_`: `[-0.062, 0.079]`; stated only as "module init redrawn".
- expected: kept ("rescaled") or refused.
- Where: `init_law.py:137-139`. The F test at alpha 1e-9 has no power at small numel and "cannot tell" falls to
  "normal". Undetected mean/std: numel 2 up to 2e4, 8 up to 14.7, 16 up to 4.3, 64 up to 1.4, 256 up to 0.75. A
  per-head or per-group gain, a small bias and a gate all sit there. The base constant is also a 2-entry sample std.
- General fix: make "normal" the verdict that needs evidence. Compute the test's detectable mean/std at the
  parameter's numel (closed form from the F quantile) and read "normal" only when it is below a stated bound.
- Refusal that makes it sound: below that numel, keep the tensor ("rescaled") where the fan-in is fixed and refuse
  where it grows, naming the detectable mean.

### F2 (W) A random one-entry parameter is read as a constant
`repro_2_random_scalar.py`. `temp = rand(1) + 1`.
- got: `base_init ('const', 1.5263)` (the trace's seed-0 draw); targets drawn at 1.0279 and 1.9063 both become
  1.5263; the value also enters the graph as `init_constants`.
- expected: not "const", since the seed-1 build differs.
- Where: `init_law.py:131` decides "const" from `p` alone and never consults `r` (also any tensor filled with one
  random number).
- General fix: "const" requires `torch.equal(p, r)` as well; otherwise fall through (with F1's rule, to "rescaled").
- Refusal: all-equal entries that differ between the two seeded builds: "a random constant fill has no init law".

### F3 (P) A floating cast is read as the identity, unchecked and unstated
`repro_3_float_cast.py`. `(h * 3e-7).to(torch.float16).float() * (1 / 3e-7)`.
- got: traced; the graph equals the cast-free model's; module vs graph function differ by 19% (float16 subnormals);
  nothing in `stated` or `conventions` names a cast. The same forward spelt `.half()` is refused
  ("aten._to_copy.default: no scalar law").
- expected: a refusal or a stated assumption.
- Where: `fx_ops.py:19` (`IDENTITY_METHODS` holds `to`, `type`, `type_as`), `frontend.py:7398-7402` (only float to
  integer is refused), `frontend.py:2509` (`_FloatDtype` runs the check's module with every floating cast replaced by
  float64, so the check cannot see it).
- General fix: one cast rule for every spelling: a cast to a narrower floating dtype records a `Stated` at its node
  (the function is checked, the rounding is not; values must stay in the dtype's normal range), or goes through the
  existing precision calculus.
- Refusal: any cast to a floating dtype narrower than its operand's until that statement exists (what `.half()` gets
  today).

### F4 (P) Zero-mean but not identically distributed entries are pooled
`repro_4_block_init.py`. Two row blocks of `fc1.weight` with stds 100:1.
- got: `('normal', 12.48)`; block std ratio 127 before `init_`, 0.74 after. The statement says dependence is not
  kept; it does not say per-entry variances are pooled.
- expected: structure kept, a refusal, or that statement.
- Where: `init_law.py:136-139`: the ratio test's null is i.i.d. but its statistic only sees the mean.
- General fix: add a second closed-form statistic against the same null (e.g. sample kurtosis of the entries, or a
  variance-homogeneity test over the storage axes) and read "normal" only when both pass.
- Refusal: failing it, "rescaled" on a fixed fan-in and the existing refusal on a growing one.
- Weaker than F1/F2: the redraw is stated; only its extent is not.

## Checked and clean

Traced through the public API with the graph check on, and `check_forward` at width 16:
- `canonical_maps`: `clamp(min=0)`, `clamp(max=0.0)`, `logsigmoid` (traced, values agree); other bounds, tensor
  bounds, `out=` and seen in-place writes are refused by reading the code.
- `stacks_as_cat` / `_summed_stack`: `stack([a, b], -1).sum(-1)`; dtype guard `summed_stacks_promote_nothing`.
- `canonical_addmm`, `parameter_matmuls_as_linear` (via einsum), `canonical_activations` (GPT-2 tanh GELU formula).
- `einsums_as_matmul`: explicit, implicit output, three operands; size-1 contracted label refused.
- `parameter_splits_as_indexing`: `chunk(2)`, `unbind(0)` traced; `split(2)[0]` and `tensor_split([2])` of a
  width-growing parameter refused (selector not a power law), so the fraction-of-extent bounds are not trusted
  across sizes.
- `out_of_place_augmented`: `fp16 += fp32` refused (not rewritten to a promoting add).
- `returns_input`: an `nn.Dropout` subclass with its own forward is traced through, not read as identity.
- `self-seeding builder` (`torch.manual_seed` in `__init__`): every parameter "rescaled", loud downstream.

Read only, no defect found, not executed: `canonical_depth_to_space` (index algebra checked by hand; a
non-divisible fold output fails the reshape), `narrows_as_slices` (negative start and `x[-k:0]` handled),
`parameter_repeats_as_broadcast`, `positional_shapes`, `canonical_functionals`, `buffers.py` (families are checked
against the recorded buffer at every traced size).

Not covered: `slice_writes_as_cat` beyond one refused case, `_refold_convolutions`, `aten_lowering`, Dynamo
(`use_export=True`) paths, and `narrow` / `repeat_interleave` end to end (my probes hit unrelated refusals).
