import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands

/-! The order-one window certificate format: slabs, endpoints and the whole certificate (`Cert`), whose `Cert.Ok` the
generated files `Window/Cert/*` prove by `decide +kernel`, and the node checks (12) on a grid j/N they also prove,
with their soundness `node_bounds_of`. -/

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

open TensorEngine.Core.Interval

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

/-- Strictly within ±e. -/
def within (e : ℚ) (I : Ival) : Bool := I.loGt (-e) && I.hiLt e

/-- At j/N, tanh − φ̃ lies strictly within ±e₀ and d − d̃ within ±e₁. -/
def nodeOkAt (N : ℕ) (e₀ e₁ : ℚ) (j : ℕ) : Bool :=
  match (ivalOps [] (Ival.ofRat ((j : ℚ) / N) ((j : ℚ) / N))).outs nodeProg nodeOuts with
  | some [I, J] => within e₀ I && within e₁ J
  | _ => false

/-- Both node differences at j/32 lie strictly within ±3/8192. -/
def nodeOk (j : ℕ) : Bool := nodeOkAt 32 (3 / 8192) (3 / 8192) j

lemma within_sound {e : ℚ} {I : Ival} {x : ℝ} (hm : I.Mem x) (h : within e I = true) : |x| < e := by
  simp only [within, Bool.and_eq_true] at h
  have h1 := Ival.loGt_sound h.1 hm
  have h2 := Ival.hiLt_sound h.2 hm
  push_cast at h1 h2
  exact abs_lt.mpr ⟨by linarith, h2⟩

/-- The node checks on the grid j/N from their computable form. -/
theorem node_bounds_of {N : ℕ} {e₀ e₁ : ℚ} (h : ∀ j, j ≤ 6 * N → nodeOkAt N e₀ e₁ j = true) :
    NodeBoundsAt N e₀ e₁ := by
  intro j hj
  have h := h j hj
  have hx : (Ival.ofRat ((j : ℚ) / N) ((j : ℚ) / N)).Mem ((j : ℝ) / N) := by
    simpa using Ival.mem_rat ((j : ℚ) / N)
  unfold nodeOkAt at h
  split at h
  case h_2 => exact absurd h (by decide)
  rename_i Is I J hIs
  obtain ⟨F, hF, hm⟩ := ival_mem (ρ := params []) (inBox_params .nil) hIs
  have hb := denote_nodeProg (params [])
  simp only [nodeOuts, List.map_cons, List.map_nil, List.cons.injEq, and_true, List.forall₂_cons] at hF hm hb
  obtain ⟨rfl, rfl⟩ := hF
  obtain ⟨hb1, hb2, -⟩ := hb
  simp only [Bool.and_eq_true] at h
  refine ⟨?_, ?_⟩
  · simpa [hb1] using within_sound (hm _ (by simp) _ hx) h.1
  · simpa [hb2] using within_sound (hm _ (by simp) _ hx) h.2

end TensorEngine.LearningRateTransfer.Instance.Window.Check
