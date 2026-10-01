/- `primcheck_attention`: evaluates area Attention's executable ops (`TensorEngine/Ops/Attention.lean`) on Float, for
   `tests/test_lean_differential_attention.py`. Protocol: `PrimCheck/Parse.lean`. Ops (one case per line, one head,
   matrices row-major):
     contractBackA Tq Tk d factor dS[Tq*Tk] b[Tk*d]   -> da[Tq*d]   (gradient of contract to the queries)
     contractBackB Tq Tk d factor dS[Tq*Tk] a[Tq*d]   -> db[Tk*d]   (gradient of contract to the keys)
     softmaxBack   T s[T*T] dP[T*T]                   -> dS[T*T]    (causal softmax backward)
     attendBackP   Tq Tk d g[Tq*d] v[Tk*d]            -> dp[Tq*Tk]  (gradient of attend to the weights)
     attendBackV   Tq Tk d p[Tq*Tk] g[Tq*d]           -> dv[Tk*d]   (gradient of attend to the values)
-/
import PrimCheck.Parse
import TensorEngine.Ops.Attention

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "contractBackA" => do
    let tq ← nat; let tk ← nat; let d ← nat; let k ← float
    let dS ← matrix tq tk; let b ← matrix tk d
    pure (flatten (contractBackA k dS b))
  | "contractBackB" => do
    let tq ← nat; let tk ← nat; let d ← nat; let k ← float
    let dS ← matrix tq tk; let a ← matrix tq d
    pure (flatten (contractBackB k dS a))
  | "softmaxBack" => do
    let t ← nat; let s ← matrix t t; let dP ← matrix t t
    pure (flatten (causalSoftmaxBack s dP))
  | "attendBackP" => do
    let tq ← nat; let tk ← nat; let d ← nat
    let g ← matrix tq d; let v ← matrix tk d
    pure (flatten (attendBackP g v))
  | "attendBackV" => do
    let tq ← nat; let tk ← nat; let d ← nat
    let p ← matrix tq tk; let g ← matrix tq d
    pure (flatten (attendBackV p g))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
