/- `primcheck`: evaluates executable primitive definitions on Float.

   Used by `tests/test_lean_differential.py` to compare them with `tensor_engine/torch_ops.py`.
   Protocol: `PrimCheck/Parse.lean`. Area ops have their own executables (`PrimCheck/<Area>.lean`).

     linear   m n factor W[m*n] x[n]              -> y[m]
     linearT  m n factor W[m*n] x[m]              -> y[n]
     linearWeightVjp P m n factor dy[P*m] x[P*n]  -> dw[m*n]
     rmsnorm  n eps hasGain(0|1) [g[n]] x[n]      -> y[n]
     contract Tq Tk d factor a[Tq*d] b[Tk*d]      -> S[Tq*Tk]
     softmax  T s[T*T]                            -> P[T*T]   (causal, one head)
     attend   Tq Tk d p[Tq*Tk] v[Tk*d]            -> o[Tq*d]
     concat_size k sizes[k]                       -> length (separate from concatParts, whose type depends on it)
     rope     T h scale inverse(0|1) hasFreq(0|1) (freq[h] | base) x[T*(h+h)]
                                                  -> y[T*(h+h)] (position t = row index)
-/
import PrimCheck.Parse
import TensorEngine.Ops
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.Rope

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "linear" => do
    let m ← nat; let n ← nat; let k ← float
    let w ← matrix m n; let x ← vector n
    pure (values (linear k w x))
  | "linearT" => do
    let m ← nat; let n ← nat; let k ← float
    let w ← matrix m n; let x ← vector m
    pure (values (linearT k w x))
  | "linearWeightVjp" => do
    let p ← nat; let m ← nat; let n ← nat; let k ← float
    let dy ← matrix p m; let x ← matrix p n
    pure (flatten (linearWeightVjp k dy x))
  | "rmsnorm" => do
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let x ← vector n
      pure (values (rmsnormGain eps g x))
    else
      let x ← vector n
      pure (values (rmsnorm eps x))
  | "contract" => do
    let tq ← nat; let tk ← nat; let d ← nat; let k ← float
    let a ← matrix tq d; let b ← matrix tk d
    pure (flatten (contract k a b))
  | "softmax" => do
    let t ← nat; let s ← matrix t t
    pure (flatten (causalSoftmax s))
  | "attend" => do
    let tq ← nat; let tk ← nat; let d ← nat
    let p ← matrix tq tk; let v ← matrix tk d
    pure (flatten (attendMap p v))
  | "concat_size" => do
    let k ← nat
    let sizes ← Vector.ofFnM fun _ : Fin k => nat
    let length := concatSize k sizes.get
    if length > 2 ^ 53 then throw "length exceeds exact binary64 integer range"
    pure [Float.ofNat length]
  | "rope" => do
    let t ← nat; let h ← nat; let scale ← float; let inverse ← nat; let hasFreq ← nat
    let freq ← if hasFreq == 1 then vector h else do let base ← float; pure (ropeInvFreq base h)
    let x ← matrix t (h + h)
    pure (flatten fun (pos : Fin t) => ropeFreq freq scale (inverse == 1) pos.val (x pos))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
