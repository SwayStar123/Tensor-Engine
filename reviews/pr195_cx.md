Reviewed `b3f841094` against `origin/cl-tp-g1`, excluding the lower stack. No earlier independent review files were supplied. No tests or builds were run.

## MUST-FIX

1. **`tensor_engine/tp/series.py:407` — equality selects the wrong VJP.**  
   For `norm(x, kind="l2", clamp=True, eps=1)` at `x=(1,0)`, a radial cotangent `(1,0)` must produce `(0,0)`. PyTorch’s `clamp_min` differentiates its input at equality (`self >= min`), whereas this implementation returns `(1,0)`. [PyTorch derivative definition](https://github.com/pytorch/pytorch/blob/v2.12.0/tools/autograd/derivatives.yaml#L407-L409).

   `test_l2_clamp_threshold_series_follow_f_normalize_values_and_vjps[0]` therefore contradicts its executed reference: that reference gives `(0,-0.4)`, while the new assertion expects `(0.7,-0.4)`. Correct the rule, test and documentation.

2. **`tensor_engine/primitives/norm.py:459` — truncated inputs cannot justify a clamp decision.**  
   Construct the shipped graph `add(x, scale(x, factor=width^-2)) → clamped_l2(eps=1)`, with fixed-dimensional `x=(1,0)`. `Series.prune` removes the `r^-2` correction before this call. The calculator sees equality and selects the linear branch; the executed input `(1+r^-2,0)` is strictly above the clamp for every finite width. Its radial VJP is zero, but the calculator returns a leading coefficient of one.

   Correcting exact equality alone is insufficient: a negative correction requires the opposite branch. Preserve decisive tail information or refuse unresolved ties. Recording this as an open todo does not justify returning a definite reference result.

3. **`tensor_engine/primitives/norm.py:435` — newly admitted grouped L2 norms retain epsilon at the wrong scale.**  
   Expand a fixed scalar input of one into `2r` identical coordinates, then apply an unlearned L2 norm with two groups and additive `eps=4`. Each executed output is
   `1/sqrt(r+4) = r^-1/2 − 2r^-3/2 + …`.

   With base width 2 and `virtual=4`, each particle group has four entries and `coef=1/4`. This branch instead returns `r^-1/2/sqrt(2)`, with no epsilon correction. The leading coefficient is wrong by roughly 29%, independently of width. The former grouped-norm refusal prevented this newly supported case. Expand epsilon at its true width order.

## SHOULD-FIX

- **`tests/test_tp_limit.py:1224` — calibrate the training comparison at this operating point.** The generic tolerance uses the Gaussian independent-entry formula based on `n`, plus unexplained `0.04` slack. Grouped normalization, shared positions and tied depth uses violate that independence premise. The analytic covariance test handles its own null correctly; these training checks need a seed-level variance calculation or demonstrated null calibration and a planted-error control.

The PR-description review items resolve as follows: binding-clamp coverage is **FIXED**, guarded by `test_norm_limit_executed_axes_and_groups_match_torch_values_and_vjps`’s two-branch assertions; the tie-convention item is **NOT FIXED**, as finding 1 shows.

CHANGES