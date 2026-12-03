/- `primcheck_norm`: evaluates area Norm's executable ops (`TensorEngine/Ops/Norm.lean`) on Float, for
   `tests/test_lean_differential_norm.py`. Protocol: `PrimCheck/Parse.lean`. Ops (one case per line; the forward
   RMSNorm is in the shared `primcheck`):
     l2norm      n eps hasGain(0|1) [g[n]] x[n]            -> y[n]
     rmsnorm_vjp n eps hasGain(0|1) [g[n]] dy[n] x[n]      -> dx[n]
     l2norm_vjp  n eps hasGain(0|1) [g[n]] dy[n] x[n]      -> dx[n]
     l2norm_clamp     n eps hasGain(0|1) [g[n]] x[n]       -> y[n]
     l2norm_clamp_vjp n eps hasGain(0|1) [g[n]] dy[n] x[n] -> dx[n]
     layernorm   n eps hasGain(0|1) [g[n]] x[n]            -> y[n]
     layernorm_vjp n eps hasGain(0|1) [g[n]] dy[n] x[n]    -> dx[n]
   (the gain, when present, comes first: the vjp ops use `rmsnormGainVjp` / `l2normGainVjp` / `l2normClampGainVjp` /
   `layernormGainVjp`, and without a gain `rmsnormVjp` / `l2normVjp` / `l2normClampVjp` / `layernormVjp` with u = dy)
-/
import PrimCheck.Parse
import TensorEngine.Ops.Norm

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "l2norm" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let x ← vector n
      pure (values (l2normGain eps g x))
    else
      let x ← vector n
      pure (values (l2norm eps x))
  | "rmsnorm_vjp" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let dy ← vector n; let x ← vector n
      pure (values (rmsnormGainVjp eps g dy x))
    else
      let dy ← vector n; let x ← vector n
      pure (values (rmsnormVjp eps dy x))
  | "l2norm_vjp" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let dy ← vector n; let x ← vector n
      pure (values (l2normGainVjp eps g dy x))
    else
      let dy ← vector n; let x ← vector n
      pure (values (l2normVjp eps dy x))
  | "l2norm_clamp" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let x ← vector n
      pure (values (l2normClampGain eps g x))
    else
      let x ← vector n
      pure (values (l2normClamp eps x))
  | "l2norm_clamp_vjp" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let dy ← vector n; let x ← vector n
      pure (values (l2normClampGainVjp eps g dy x))
    else
      let dy ← vector n; let x ← vector n
      pure (values (l2normClampVjp eps dy x))
  | "layernorm" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let x ← vector n
      pure (values (layernormGain eps g x))
    else
      let x ← vector n
      pure (values (layernorm eps x))
  | "layernorm_vjp" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let dy ← vector n; let x ← vector n
      pure (values (layernormGainVjp eps g dy x))
    else
      let dy ← vector n; let x ← vector n
      pure (values (layernormVjp eps dy x))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
