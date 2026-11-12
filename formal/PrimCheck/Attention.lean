/- `primcheck_attention`: evaluates area Attention's executable ops (`TensorEngine/Ops/Attention.lean`) on Float, for
   `tests/test_lean_differential_attention.py`. Protocol: `PrimCheck/Parse.lean`. Ops (one case per line, one head,
   matrices row-major):
     contractBackA Tq Tk d factor dS[Tq*Tk] b[Tk*d]   -> da[Tq*d]   (gradient of contract to the queries)
     contractBackB Tq Tk d factor dS[Tq*Tk] a[Tq*d]   -> db[Tk*d]   (gradient of contract to the keys)
     softmaxBack   T s[T*T] dP[T*T]                   -> dS[T*T]    (causal softmax backward)
     sinkSoftmax   T s[T*T] b                         -> P[T*T]     (causal sink softmax)
     sinkSoftmaxBack T s[T*T] b dP[T*T]               -> dS[T*T] db (its backward to the scores and the sink logit)
     attendBackP   Tq Tk d g[Tq*d] v[Tk*d]            -> dp[Tq*Tk]  (gradient of attend to the weights)
     attendBackV   Tq Tk d p[Tq*Tk] g[Tq*d]           -> dv[Tk*d]   (gradient of attend to the values)
   and the convex reads (`TensorEngine/Ops/ConvexRead.lean`, one lane / position):
     pool          T r D v[T*D] z[T*D] bias[r*D]      -> out[(T/r)*D]
     poolOverlap   T r H v[T*2H] z[T*2H] bias[r*2H]   -> out[(T/r)*H]
     depthRead     S P F eps stack[S*F] part[P*F] w[F] -> out[F]
-/
import PrimCheck.Parse
import TensorEngine.Ops.Attention
import TensorEngine.Ops.ConvexRead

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
  | "sinkSoftmax" => do
    let t ← nat; let s ← matrix t t; let b ← float
    pure (flatten (causalSinkSoftmax s b))
  | "sinkSoftmaxBack" => do
    let t ← nat; let s ← matrix t t; let b ← float; let dP ← matrix t t
    pure (flatten (causalSinkBack s b dP) ++ [causalSinkBackLogit s b dP])
  | "attendBackP" => do
    let tq ← nat; let tk ← nat; let d ← nat
    let g ← matrix tq d; let v ← matrix tk d
    pure (flatten (attendBackP g v))
  | "attendBackV" => do
    let tq ← nat; let tk ← nat; let d ← nat
    let p ← matrix tq tk; let g ← matrix tq d
    pure (flatten (attendBackV p g))
  | "pool" => do
    let t ← nat; let r ← nat; let d ← nat
    let v ← matrix t d; let z ← matrix t d; let b ← matrix r d
    pure (flatten (pool v z b))
  | "poolOverlap" => do
    let t ← nat; let r ← nat; let h ← nat
    let v ← matrix t (h + h); let z ← matrix t (h + h); let b ← matrix r (h + h)
    pure (flatten (poolOverlap v z b))
  | "depthRead" => do
    let s ← nat; let p ← nat; let f ← nat; let eps ← float
    let stack ← matrix s f; let part ← matrix p f; let w ← vector f
    pure (values (depthRead eps stack part w))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
