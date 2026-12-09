/- SHA-256 (FIPS 180-4) of a string's UTF-8 bytes, as lowercase hex: the derivation certificate's graph digest
   (`Core/Cert.lean`), computed by the core over the graph lines it reads. Agreement with Python's `hashlib` is a
   differential test (`tests/test_derivation_certificate.py`). Lean core only. -/

namespace TensorEngine.Core.Sha256

def k : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]

def init : Array UInt32 :=
  #[0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]

def rotr (x : UInt32) (n : UInt32) : UInt32 := (x >>> n) ||| (x <<< (32 - n))

/-- The message padded to a multiple of 64 bytes (a 1 bit, zeros, the bit length big-endian). -/
def pad (msg : ByteArray) : ByteArray := Id.run do
  let bits := msg.size * 8
  let mut out := msg.push 0x80
  while out.size % 64 != 56 do
    out := out.push 0
  for i in [0:8] do
    out := out.push (UInt8.ofNat (bits >>> (8 * (7 - i)) % 256))
  return out

def word (b : ByteArray) (i : Nat) : UInt32 :=
  (b.get! i).toUInt32 <<< 24 ||| (b.get! (i + 1)).toUInt32 <<< 16 ||| (b.get! (i + 2)).toUInt32 <<< 8 |||
    (b.get! (i + 3)).toUInt32

/-- One 64-byte block at `off` folded into the state. -/
def block (b : ByteArray) (off : Nat) (h : Array UInt32) : Array UInt32 := Id.run do
  let mut w : Array UInt32 := (List.range 16).toArray.map fun i => word b (off + 4 * i)
  for i in [16:64] do
    let s0 := rotr w[i - 15]! 7 ^^^ rotr w[i - 15]! 18 ^^^ (w[i - 15]! >>> 3)
    let s1 := rotr w[i - 2]! 17 ^^^ rotr w[i - 2]! 19 ^^^ (w[i - 2]! >>> 10)
    w := w.push (w[i - 16]! + s0 + w[i - 7]! + s1)
  let mut v := h
  for i in [0:64] do
    let e := v[4]!
    let a := v[0]!
    let t1 := v[7]! + (rotr e 6 ^^^ rotr e 11 ^^^ rotr e 25) + ((e &&& v[5]!) ^^^ (~~~e &&& v[6]!)) + k[i]! + w[i]!
    let t2 := (rotr a 2 ^^^ rotr a 13 ^^^ rotr a 22) + ((a &&& v[1]!) ^^^ (a &&& v[2]!) ^^^ (v[1]! &&& v[2]!))
    v := #[t1 + t2, a, v[1]!, v[2]!, v[3]! + t1, e, v[5]!, v[6]!]
  return (List.range 8).toArray.map fun i => h[i]! + v[i]!

def hex (x : UInt32) : String :=
  let digits := "0123456789abcdef".toList
  String.ofList ((List.range 8).map fun i => digits.getD ((x >>> (4 * (7 - i).toUInt32)) % 16).toNat '0')

/-- SHA-256 of `s`'s UTF-8 bytes, lowercase hex. -/
def digest (s : String) : String :=
  let b := pad s.toUTF8
  let h := (List.range (b.size / 64)).foldl (fun h i => block b (64 * i) h) init
  String.join (h.toList.map hex)

end TensorEngine.Core.Sha256
