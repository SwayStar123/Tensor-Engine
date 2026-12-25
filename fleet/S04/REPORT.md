F200-S04 | DONE | 6 findings by static read of solve.py 8601-11465 (1 confirmed by reading a wrong-typed set difference, 5 premise/default gaps); none executed

# F200-S04: static soundness read of `tensor_engine/solve.py` 8601-end (master bbf02df)

Severity: W wrong/over-conservative but sound, P premise not attached, C coefficient may be wrong, V verified by a run.
**Nothing here is V.** The verified core did not build: `tools/build_core.py` stopped at Lean's runtime configure, which
wants GMP >= 6.3.0 and the container's `libgmp-dev` is older (I did not force the older GMP: the message says Lean may
then be unsound). The zoo models refuse to build without the core (`softmax ... (verified core unavailable)`), so
`repro_tied_earliest.py` is written but **not run**. Every finding below is from reading the code.

## Findings

### F1 (C, by reading) `earliest_layer` never leaves depth-tied parameters out: names of two kinds subtracted
`solve.py:8882`: `own = set(graph.params) - set(_tied_gradient_gains(graph, assumptions))`. `_tied_gradient_gains`
(`9164-9171`) is keyed by `CopySum.site`, a use's **output name** (`provenance.py:2230`), not a parameter name, so the
difference removes nothing unless a tensor and a parameter share a name. `own` is the `names` filter of `_param_uses`
(`8913`), so a depth-tied parameter's uses are read at each block's earliest layer with the L-copy gain added
(`9019`, `tied.get(op.output.name)`), land in `params` (it is in `layered`), and become `layer_grads` + a raised
`param_grads` (`8940-8947`). A tied parameter has one gradient (the sum over layers): "earliest copy x L" is no layer's
reading. Effect: its gradient is raised to an over-count where the earliest reading is larger (lr of a gradient-linear
step too small), and its eps gets an extra "earliest" reading (`solve.py:4129`), which only lowers eps.
- Repro: `fleet/S04/repro_tied_earliest.py` (prints got vs expected `tied & own`; not run, see above).
- Fix: subtract the tied uses' parameters (`graph.tensors[site].producer.param.name`), or filter `_param_uses` by use.
- Sound today: refuse (or report NotDerived on) a depth-tied parameter that shows `layer_grads`.

### F2 (P) `_copy_param_stated` decides "rests on the copy sum" from `.grad` alone
`solve.py:9375-9376`: a parameter gets `_copy_stated(site)` only if `n in without and without[n].grad != r.grad`.
- A parameter that loses its gradient entirely without the coherent reading (`n not in without`) is skipped: the
  strongest dependence gets no premise.
- eps also reads `layer_grads` and `proven_grad` (`solve.py:4126-4133`); a change there with `.grad` equal attaches
  nothing.
- `9364`: at `GradientScale.INIT` it returns `{}`, but eps also reads the other gradient scale's derivation
  (`4126-4127`), whose training reading rests on `copy_common`.
- Fix: compare the whole `ParamResult` gradient readings, treat a missing parameter as changed, and run it for the
  training-scale derivation whose readings eps uses. Sound today: state it on every trained parameter (the `unread`
  path already does this). May overlap the `parameterize` premise-loss work at the call site (`4575`).

### F3 (P) `EARLIEST_LAYER` is not stated for gradients raised without a layer reading
`_read_earliest` raises `param_grads[name]` for parameters used outside the block (`8948-8950`, "raised, no reading of
its own") and raises tensor gradients (`8934-8938`), but `_earliest_layer_premises` (`11300-11305`) states the premise
only where `r.layer_grads` is non-empty. A coefficient sized by a `combined` raise rests on the earliest-layer reading
with nothing on `param_stated`, and `d.stated` lacks it entirely when no parameter has `layer_grads`.
- Fix: return the raised names from `_read_earliest` and state on them. Sound today: state `EARLIEST_LAYER` globally
  whenever `tensor_layers` or `combined` is non-empty.

### F4 (P/W) An earliest layer that gives no reading is only a global issue string
`earliest_layer` `continue`s on an unsettled block or refused forward (`8892-8894`, `8904-8907`); `_resolved` turns that
into `ctx.issues` (`8795`), not `unsettled` and not per parameter. The block's parameters keep the representative-only
gradient and eps, while `EARLIEST_LAYER` (where stated) says the gradient is the larger reading. `state()` refuses the
same case (`9067`).
- Fix: carry the block's parameters with the miss and mark them undetermined. Sound today: treat it as `unsettled`.

### F5 (W) A parameter with a gradient only at the earliest layer is dropped
`solve.py:8943`: `param_grads.get(name, g)` makes a reading compare equal to itself when the representative has none,
so `other` stays empty and `8945` skips it; `_resolved` then reports "does not reach the loss" (`8798-8800`) although a
layer sends a gradient. Fix: keep the earliest reading as the gradient (or an explicit issue naming the layer).

### F6 (C?, unverified) `_copy_symmetry` reads an unknown relative deviation as none
`solve.py:8980-8982`: `relative = ... if parts and size else None`. At the training scale a zero-init per-copy
parameter with an update and no grown part has `parts` but no `size`, giving None; `copies.centered` reads None as "no
variation" (`copies.py:654-656`). `copies.check_weight` refuses only a declared-zero **matrix** (`copies.py:660-664`,
`op.param.zero_init`, not the effective init `_zero_init(scales)` that `_resolved` uses at `8786`), so a non-matrix
zero-init per-copy parameter, or an `init=`-overridden one, passes with its centered part dropped (gradient
under-read). Fix: an explicit "undetermined" value distinct from "none", refused for every parameter kind. Sound
today: extend `check_weight` to every per-copy parameter with None relative and to the effective init.

### Minor (W)
- `_tied_sources_stated` (`9315`) walks every `depth_copy_sums` entry, including blocks read as one vector
  (`depth_tied`, already aligned in `_tied_gradient_gains`): a possible spurious NotDerived there.
- `_depth_sums` (`11353`) `hows.pop()` raises `KeyError` on a block with no updates; picks arbitrarily if two
  non-aligned coherences ever coexist (today `rules.depth_coherence` gives at most one).

## Checked and clean
- `_constant_growth` / `_jump` / `_check_solved_streams`: growth proved on fresh axes, last step re-checked, raise on
  mismatch; premises documented.
- Weak-set refinement in `_resolved` (`8787-8792`): one round suffices, the weak sets feed attained changes only, not
  gradients.
- Memo keys: `_buffered_updates` (reads only `depth_tied`), `_gated_reads` / `depth_copy_sums` (`provenance._cached`
  keys the zero set and core availability), `_one_vector` / `_incoherent`, `position_reads`.
- `_write_means`: a carried mean always has an own rule or `adds` (`roles._op_mean`), so no part is silently dropped;
  missing built writes fall back to the full scale (upper bound).
- `_eps_crossovers`, `_inside`, `_validity`, `_intersected`, `_meets`: float only at the declared boundary, rounding
  direction conservative per branch, unknown stays None and poisons downstream regions.
- `rests_on` closure (trained change read only at training scale, matching `state_reads`); `_crossovers` raises on
  missing claim readings.
- `_reach` / `_hop_rates` / `_periodic_rates`: failures and unsettled probes fall back to MIXED; conventions recorded.
- `_backward` fixed point: plain-sweep fallback only where not diverging; unsettled recorded; `state()` refuses on any
  issue including unsettled.
- `_own_fixed_point` / `_own_fractions`: bounded iterations, missing component reported or violated.
- `_free`, `_corners`, `_falls`, `_boxed`: refusing probes count as falling; centre probe becomes a box issue.
- `state_reads`: underived sum keeps the state and states `UNDERIVED_DEPTH_SUM`; no surviving source raises.
- `_check_copy_sums`, `_check_averages`, `_check_undecided`, `_check_sign_positions`: refusals, no defaults.

## Not done
- No finding executed: the core build failed on the GMP version. Stopped at 6 (limit 10) on time.
- `_backward_sweep` position/unread logic (`11021-11060`) and `_propagate` attained/unattained split (`10624-10681`)
  were read once, not traced case by case.
