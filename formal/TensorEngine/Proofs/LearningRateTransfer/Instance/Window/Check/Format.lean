import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands

/-! The order-one window certificate format: slabs, endpoints and the whole certificate (`Cert`), whose `Cert.Ok` the
generated files `Window/Cert/*` prove by `decide +kernel`, and the node check (12) they also prove. -/

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-! ### The certificate format -/

/-- The parameter box (β, s) at one step s. -/
def pointBox (Iβ : Ival) (s : ℚ) : List Ival := [Iβ, Ival.ofRat s s]

/-- A slab [a, b] with centre s0: the channel of C̃, ∫ qInt, D̃ at s0 and that of C̃′, Q̃′, D̃′ over the slab. -/
structure Slab where
  a : ℚ
  b : ℚ
  s0 : ℚ
  pt : Channel
  der : Channel

/-- An endpoint s: the channel of C̃, ∫ qInt, D̃ at s, the outer parameter box and the channel of F̃. -/
structure Endpoint where
  s : ℚ
  pt : Channel
  box : List Ival
  f : Channel

/-- The whole certificate: q, β, the slabs of [1/4, 3] and of [3, 5], and the endpoints 3 and 5. -/
structure Cert where
  q : Channel
  beta : Channel
  lo : List Slab
  hi : List Slab
  e3 : Endpoint
  e5 : Endpoint

/-- The channels of a slab are certified. -/
def Slab.Ok (Iβ : Ival) (sl : Slab) : Prop :=
  sl.pt.Ok (pointBox Iβ sl.s0) innerProg innerOuts ∧ sl.der.Ok [Iβ, Ival.ofRat sl.a sl.b] inner'Prog inner'Outs

/-- The channels of an endpoint are certified. -/
def Endpoint.Ok (Iβ : Ival) (ep : Endpoint) : Prop :=
  ep.pt.Ok (pointBox Iβ ep.s) innerProg innerOuts ∧ ep.f.Ok ep.box outerProg outerOuts

/-- Every channel of the certificate is certified. -/
def Cert.Ok (c : Cert) : Prop :=
  c.q.Ok [] qProg qOuts ∧ c.beta.Ok [c.q.val 0] betaProg betaOuts ∧ (∀ sl ∈ c.lo, sl.Ok (c.beta.val 0)) ∧
    (∀ sl ∈ c.hi, sl.Ok (c.beta.val 0)) ∧ c.e3.Ok (c.beta.val 0) ∧ c.e5.Ok (c.beta.val 0)

/-! ### The node checks -/

/-- Strictly within ±3/8192. -/
def within (I : Ival) : Bool := I.loGt (-3 / 8192) && I.hiLt (3 / 8192)

/-- Both node differences at j/32 lie strictly within ±3/8192. -/
def nodeOk (j : ℕ) : Bool :=
  match (ivalOps [] (Ival.ofRat ((j : ℚ) / 32) ((j : ℚ) / 32))).outs nodeProg nodeOuts with
  | some [I, J] => within I && within J
  | _ => false

lemma within_sound {I : Ival} {x : ℝ} (hm : I.Mem x) (h : within I = true) : |x| < 3 / 8192 := by
  simp only [within, Bool.and_eq_true] at h
  have h1 := Ival.loGt_sound h.1 hm
  have h2 := Ival.hiLt_sound h.2 hm
  push_cast at h1 h2
  exact abs_lt.mpr ⟨by linarith, h2⟩

end TensorEngine.LearningRateTransfer.Instance.Window.Check
