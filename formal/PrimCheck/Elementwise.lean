/- `primcheck_elementwise`: evaluates area Elementwise's executable ops (`TensorEngine/Ops/Elementwise.lean`) on Float,
   for `tests/test_lean_differential_elementwise.py`. Protocol: `PrimCheck/Parse.lean`. Ops (one case per line;
   `fn` is a registry activation (`activations.ACTIVATIONS`; act_family: a family's name, s its parameter); every
   vector has n entries, a matrix is row-major):
     act            fn n x[n]                        -> y[n]            (id / relu / tanhAct / sigmoid / silu / gelu /
                                                                         geluTanh / relu6 / hardSigmoid / hardswish /
                                                                         sin / softplus / sqrtSoftplus / boundedDecay /
                                                                         absAct / exp / sqrtAct)
     act_vjp        fn n dy[n] x[n]                  -> dx[n]           (id dy / reluVjp / tanhVjp / sigmoidVjp /
                                                                         siluVjp / geluVjp / relu6Vjp / hardSigmoidVjp /
                                                                         hardswishVjp / geluTanhVjp / sinVjp /
                                                                         softplusVjp / sqrtSoftplusVjp /
                                                                         boundedDecayVjp / absVjp / expVjp / sqrtVjp)
     act_family     fn s n x[n]                      -> y[n]            (leakyRelu s)
     act_family_vjp fn s n dy[n] x[n]                -> dx[n]           (leakyReluVjp s)
     bias           n x[n] b[n]                      -> y[n]            (biasAdd)
     gain           n x[n] w[n]                      -> y[n]            (gainMul)
     gain_vjp_x     n dy[n] w[n]                     -> dx[n]           (gainVjpX)
     scale          n k x[n]                         -> y[n]            (scaleBy)
     mul            n a[n] b[n]                      -> y[n]            (mulElem; also the VJP of mul: dy * other)
     offset         n c x[n]                         -> y[n]            (offsetBy)
     residual       n factor x[n] branch[n]          -> y[n]            (residualAdd)
     residual_stack L factor x0 b[L]                 -> y               (residualStack, one number)
     normresidual   n eps factor step[n] x[n] br[n]  -> y[n]            (normResidual)
     normresidual_vjp n eps factor step[n] x[n] br[n] dy[n] -> dx[n] dbr[n] dstep[n] (normResidualVjpX / Branch / Step)
     lerp           n a[n] b[n] w[n]                 -> y[n]            (lerpMix)
     lerp_vjp       n dy[n] a[n] b[n] w[n]           -> da[n] db[n] dw[n]  (lerpVjpA, lerpVjpB, lerpVjpW)
     reindex        n m idx[m] x[n]                  -> y[m]            (reindex: y_i = x[idx_i], idx_i < n a natural)
     scatter        n m idx[m] x[m]                  -> y[n]            (scatter, summing repeated indices)
     concat         m n a[m] b[n]                    -> y[m + n]        (concat2)
     concat_parts   k n_1 .. n_k a_1[n_1] .. a_k[n_k] -> y[n_1 + .. + n_k]  (concatParts, left-nested concat2)
     expand         n K x[n]                         -> y[n K]          (expandCopies, flattened row-major)
     expand_vjp     n K dy[n K]                      -> dx[n]           (expandVjp)
     bias_vjp       K n dy[K n]                      -> db[n]           (biasVjpB)
     gain_vjp       K n dy[K n] x[K n]               -> dw[n]           (gainVjpW)
-/
import PrimCheck.Parse
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.ElementwiseVjp
import TensorEngine.Ops.Gates
import TensorEngine.Ops.NormResidual
import TensorEngine.Ops.Gelu
import TensorEngine.Ops.GeluTanh

open TensorEngine.Ops PrimCheck

def activation (fn : String) (x : Float) : Except String Float :=
  match fn with
  | "identity" => pure (id x)
  | "relu" => pure (relu x)
  | "tanh" => pure (tanhAct x)
  | "sigmoid" => pure (sigmoid x)
  | "silu" => pure (silu x)
  | "gelu" => pure (gelu x)
  | "relu6" => pure (relu6 x)
  | "gelu_tanh" => pure (geluTanh x)
  | "hardsigmoid" => pure (hardSigmoid x)
  | "hardswish" => pure (hardswish x)
  | "sin" => pure (Scalar.sin x)
  | "softplus" => pure (softplus x)
  | "sqrt_softplus" => pure (sqrtSoftplus x)
  | "bounded_decay" => pure (boundedDecay x)
  | "abs" => pure (absAct x)
  | "exp" => pure (Scalar.exp x)
  | "sqrt" => pure (sqrtAct x)
  | _ => throw s!"unknown activation '{fn}'"

def activationVjp (fn : String) (dy x : Float) : Except String Float :=
  match fn with
  | "identity" => pure (id dy)
  | "relu" => pure (reluVjp dy x)
  | "tanh" => pure (tanhVjp dy x)
  | "sigmoid" => pure (sigmoidVjp dy x)
  | "silu" => pure (siluVjp dy x)
  | "gelu" => pure (geluVjp dy x)
  | "relu6" => pure (relu6Vjp dy x)
  | "hardsigmoid" => pure (hardSigmoidVjp dy x)
  | "hardswish" => pure (hardswishVjp dy x)
  | "gelu_tanh" => pure (geluTanhVjp dy x)
  | "sin" => pure (sinVjp dy x)
  | "softplus" => pure (softplusVjp dy x)
  | "sqrt_softplus" => pure (sqrtSoftplusVjp dy x)
  | "bounded_decay" => pure (boundedDecayVjp dy x)
  | "abs" => pure (absVjp dy x)
  | "exp" => pure (expVjp dy x)
  | "sqrt" => pure (sqrtVjp dy x)
  | _ => throw s!"unknown activation '{fn}'"

/-- The activation families (`activations.Parameter`) at parameter `s`. -/
def familyActivation (fn : String) (s x : Float) : Except String Float :=
  match fn with
  | "leaky_relu" => pure (leakyRelu s x)
  | _ => throw s!"unknown activation family '{fn}'"

def familyActivationVjp (fn : String) (s dy x : Float) : Except String Float :=
  match fn with
  | "leaky_relu" => pure (leakyReluVjp s dy x)
  | _ => throw s!"unknown activation family '{fn}'"

def run : String → Parser (List Float)
  | "act" => do
    let fn ← token; let n ← nat; let x ← vector n
    let ys ← (List.finRange n).mapM fun i => (activation fn (x i) : Except String Float)
    pure ys
  | "act_vjp" => do
    let fn ← token; let n ← nat; let dy ← vector n; let x ← vector n
    let ys ← (List.finRange n).mapM fun i => (activationVjp fn (dy i) (x i) : Except String Float)
    pure ys
  | "act_family" => do
    let fn ← token; let s ← float; let n ← nat; let x ← vector n
    let ys ← (List.finRange n).mapM fun i => (familyActivation fn s (x i) : Except String Float)
    pure ys
  | "act_family_vjp" => do
    let fn ← token; let s ← float; let n ← nat; let dy ← vector n; let x ← vector n
    let ys ← (List.finRange n).mapM fun i => (familyActivationVjp fn s (dy i) (x i) : Except String Float)
    pure ys
  | "bias" => do
    let n ← nat; let x ← vector n; let b ← vector n
    pure (values fun i => biasAdd (x i) (b i))
  | "gain" => do
    let n ← nat; let x ← vector n; let w ← vector n
    pure (values fun i => gainMul (x i) (w i))
  | "gain_vjp_x" => do
    let n ← nat; let dy ← vector n; let w ← vector n
    pure (values fun i => gainVjpX (dy i) (w i))
  | "scale" => do
    let n ← nat; let k ← float; let x ← vector n
    pure (values fun i => scaleBy (x i) k)
  | "mul" => do
    let n ← nat; let a ← vector n; let b ← vector n
    pure (values fun i => mulElem (a i) (b i))
  | "offset" => do
    let n ← nat; let c ← float; let x ← vector n
    pure (values fun i => offsetBy (x i) c)
  | "residual" => do
    let n ← nat; let factor ← float; let x ← vector n; let br ← vector n
    pure (values fun i => residualAdd (x i) (br i) factor)
  | "residual_stack" => do
    let L ← nat; let factor ← float; let x0 ← float; let b ← vector L
    pure [residualStack factor x0 b]
  | "normresidual" => do
    let n ← nat; let eps ← float; let factor ← float
    let step ← vector n; let x ← vector n; let br ← vector n
    pure (values (normResidual eps factor step x br))
  | "normresidual_vjp" => do
    let n ← nat; let eps ← float; let factor ← float
    let step ← vector n; let x ← vector n; let br ← vector n; let dy ← vector n
    pure (values (normResidualVjpX eps factor step x br dy) ++ values (normResidualVjpBranch eps factor step x br dy)
      ++ values (normResidualVjpStep eps factor step x br dy))
  | "lerp" => do
    let n ← nat; let a ← vector n; let b ← vector n; let w ← vector n
    pure (values fun i => lerpMix (a i) (b i) (w i))
  | "lerp_vjp" => do
    let n ← nat; let dy ← vector n; let a ← vector n; let b ← vector n; let w ← vector n
    pure (values (fun i => lerpVjpA (dy i) (w i)) ++ values (fun i => lerpVjpB (dy i) (w i))
      ++ values (fun i => lerpVjpW (dy i) (a i) (b i)))
  | "reindex" => do
    let n ← nat; let m ← nat
    let mut idx : Array Nat := #[]
    for _ in [0:m] do
      idx := idx.push (← nat)
    let x ← vector n
    if h : 0 < n then
      pure (values (reindex (fun i : Fin m => (⟨idx.getD i.val 0 % n, Nat.mod_lt _ h⟩ : Fin n)) x))
    else
      throw "reindex: n = 0"
  | "scatter" => do
    let n ← nat; let m ← nat
    let mut idx : Array Nat := #[]
    for _ in [0:m] do
      idx := idx.push (← nat)
    let x ← vector m
    if h : 0 < n then
      pure (values (scatter (fun i : Fin m => (⟨idx.getD i.val 0 % n, Nat.mod_lt _ h⟩ : Fin n)) x))
    else
      throw "scatter: n = 0"
  | "concat" => do
    let m ← nat; let n ← nat; let a ← vector m; let b ← vector n
    pure (values (concat2 a b))
  | "concat_parts" => do
    let k ← nat
    let mut sizes : Array Nat := #[]
    for _ in [0:k] do
      sizes := sizes.push (← nat)
    let mut parts : Array (Array Float) := #[]
    for i in [0:k] do
      let v ← vector (sizes.getD i 0)
      parts := parts.push (values v).toArray
    pure (values (concatParts k (fun i => sizes.getD i.val 0) fun i j => (parts.getD i.val #[]).getD j.val 0))
  | "expand" => do
    let n ← nat; let K ← nat; let x ← vector n
    pure (flatten (expandCopies K x))
  | "expand_vjp" => do
    let n ← nat; let K ← nat; let dy ← matrix n K
    pure (values (expandVjp dy))
  | "bias_vjp" => do
    let K ← nat; let n ← nat; let dy ← matrix K n
    pure (values (biasVjpB dy))
  | "gain_vjp" => do
    let K ← nat; let n ← nat; let dy ← matrix K n; let x ← matrix K n
    pure (values (gainVjpW dy x))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
