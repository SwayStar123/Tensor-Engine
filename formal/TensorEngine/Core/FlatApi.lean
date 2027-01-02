/- The flat scales' binary boundary (`te_core_flat`, bound by `tensor_engine/core.py`): no text, no per-monomial
   object. A request and its reply are 64-bit little-endian words; the word `-2^63` escapes a big integer (its signed
   byte count, then its magnitude's bytes, padded to whole words).

   Request: the op, the step budget (`-1`: none), then the scales: a scale is its groups' count, then per group its
   monomials' count, then per monomial its triples' count and triples `axis, num, den` (`Core/Flat.lean`; axis ids in
   the names' order). Ops: `1` normal form (one scale), `2` summands of two normal forms, `3` witness (a ray where
   the first scale exceeds the second).
   Reply: `0`, the steps taken and the answer; `1` past the budget; `2` refused, then the reason in UTF-8. A scale
   answer's monomials are a request monomial's index (≥ 0), or `-1 - k` and `k` triples; summands answer their count,
   then each pair's group indices; a witness answers `0` (none) or `1` and the ray's triples. -/
import TensorEngine.Core.FlatNormal

namespace TensorEngine.Core.Flat.Api

def escape : Int := -(2 ^ 63 : Nat)

/-- The little-endian word at byte `i`, signed. -/
def word (data : ByteArray) (i : Nat) : Int :=
  let v := (List.range 8).foldl (fun acc k => acc + (data.get! (i + k)).toNat <<< (8 * k)) 0
  if v < 2 ^ 63 then v else (v : Int) - (2 ^ 64 : Nat)

/-- The integers from byte `i` on, appended to `out`. -/
def ints (data : ByteArray) (i : Nat) (out : Array Int) : Except String (Array Int) :=
  if i + 8 ≤ data.size then
    let w := word data i
    if w != escape then ints data (i + 8) (out.push w)
    else if i + 16 ≤ data.size then
      let count := word data (i + 8)
      let bytes := count.natAbs
      let next := i + 16 + (bytes + 7) / 8 * 8
      if next ≤ data.size then
        let mag := (List.range bytes).foldl (fun acc k => acc + (data.get! (i + 16 + k)).toNat <<< (8 * k)) 0
        ints data next (out.push (if count < 0 then -(mag : Int) else mag))
      else .error "a truncated integer"
    else .error "a truncated integer"
  else if i == data.size then .ok out else .error "a request of no whole words"
termination_by data.size - i

def pushWord (out : ByteArray) (v : Int) : ByteArray :=
  let u := (v % (2 ^ 64 : Nat)).toNat
  (List.range 8).foldl (fun out k => out.push (UInt8.ofNat (u >>> (8 * k)))) out

def pushInt (out : ByteArray) (v : Int) : ByteArray :=
  if escape < v && v < (2 ^ 63 : Nat) then pushWord out v else
    let bytes := ((Nat.log2 v.natAbs) / 8) + 1
    let out := pushWord (pushWord out escape) (if v < 0 then -(bytes : Int) else bytes)
    let out := (List.range bytes).foldl (fun out k => out.push (UInt8.ofNat (v.natAbs >>> (8 * k)))) out
    (List.range ((bytes + 7) / 8 * 8 - bytes)).foldl (fun out _ => out.push 0) out

def encode (vs : Array Int) : ByteArray := vs.foldl pushInt (ByteArray.emptyWithCapacity (8 * vs.size + 8))

abbrev Reader := StateT Nat (ReaderT (Array Int) (Except String))

def next : Reader Int := do
  let i ← get
  match (← read)[i]? with
  | some v => set (i + 1); pure v
  | none => throw "a truncated request"

/-- A count no larger than the words left (so no reply allocates past the request). -/
def count : Reader Nat := do
  let n ← next
  if n < 0 || (← read).size < (← get) + n.toNat then throw "a count past the request's end"
  pure n.toNat

def mono : Reader Mono := do
  let k ← count
  let i ← get
  if (← read).size < i + 3 * k then throw "a monomial past the request's end"
  let m := (← read).extract i (i + 3 * k)
  set (i + 3 * k)
  if !Mono.wf m then throw "a monomial out of canonical form"
  pure m

def group : Reader Group := do
  let k ← count
  if k == 0 then throw "an empty group"
  (List.range k).mapM fun _ => mono

def scale : Reader Scale := do
  let k ← count
  (List.range k).mapM fun _ => group

def showMono (inputs : Array Mono) (m : Mono) : Array Int :=
  match inputs.findIdx? (· == m) with
  | some k => #[(k : Int)]
  | none => #[-1 - ((m.size / 3 : Nat) : Int)] ++ m

def showScale (inputs : Array Mono) (s : Scale) : Array Int :=
  s.foldl (init := #[(s.length : Int)]) fun out g =>
    g.foldl (init := out.push (g.length : Int)) fun out m => out ++ showMono inputs m

def reply : Except Stop (Array Int × Nat) → ByteArray
  | .ok (answer, steps) => encode (#[0, (steps : Int)] ++ answer)
  | .error .exhausted => encode #[1]
  | .error (.error why) => encode #[2] ++ why.toUTF8

/-- A ray where `f > g`, checked: canonical, nonnegative, on the inputs' axes only, and `f` above `g` on it. -/
def witness (f g : Scale) : M (Option Mono) := do
  let some w ← violation f g | return none
  let on := fun (s : Scale) => (s.map fun G => (G.map (Mono.dot w)).min?.getD 0).max?.getD 0
  let named := fun (i : Int) => (f ++ g).any fun G => G.any fun m => Mono.get m i != 0
  if Mono.wf w && Mono.nonneg w && (Mono.axes w).all named && on g < on f then return some w
  throw (.error "a ray failed its check")

def answer (vs : Array Int) : Except String (Except Stop (Array Int × Nat)) := do
  let (op, budget, scales) ← (do
    let op ← next
    let budget ← next
    let scales ← (List.range (if op == 1 then 1 else 2)).mapM fun _ => scale
    if (← get) != (← read).size then throw "trailing words"
    pure (op, budget, scales)).run' 0 |>.run vs
  let inputs := (scales.flatMap fun s => s.flatten).toArray
  let limit := if budget < 0 then none else some budget.toNat
  let run {α : Type} (x : M α) (shown : α → Array Int) := (x.run limit |>.run 0).map fun (a, n) => (shown a, n)
  match op, scales with
  | 1, [s] => pure (run (normal 2 s) (showScale inputs))
  | 2, [f, g] => pure (run (summands f g) fun ps => ps.foldl (init := #[(ps.length : Int)])
      fun out (i, j) => (out.push i).push j)
  | 3, [f, g] =>
    if f.isEmpty || g.isEmpty then throw "an empty scale"
    pure (run (witness f g) fun | some w => #[1, ((w.size / 3 : Nat) : Int)] ++ w | none => #[0])
  | _, _ => throw s!"unknown op {op}"

@[export te_core_flat]
def run (request : ByteArray) : ByteArray :=
  match ints request 0 #[] >>= answer with
  | .ok result => reply result
  | .error why => reply (.error (.error why))

end TensorEngine.Core.Flat.Api
