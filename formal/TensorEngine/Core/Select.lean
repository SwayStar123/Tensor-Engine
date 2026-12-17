/- The term-to-rule selector (`docs/research/defn_groups.md`, "Retiring the rule model", step 2): the summary an op's
   scalar program is, as `tensor_engine/defn/rules.py` reads it from the term, for the elementwise summaries and the
   identity. Anything else is an error, never a fallback. What the wire does not carry is a trusted Python domain
   check (`Reading.domain`, `defn/rules.py`), not a core check: a fold's count, dropout's `per`, and zero's `like`
   (that the zero is shaped like its input). A crop's same-size and a row table's row/sort conditions are checked
   by `defn/scalar.py` before it emits `crop` / `rel rows`. -/
import TensorEngine.Core.Scalar
import TensorEngine.Core.ScalarTerm
import TensorEngine.Rules.Gen

namespace TensorEngine.Core.Select

open Scalar (Node Op Program Source Patch)

/-- Named by the kind that declares it (`Rules/Gen.lean`'s `summaryTable`). -/
inductive Summary
  | act | stopGradient | stream | zero | dropout | scale | lerp | gain | bias | offset | mul
  deriving DecidableEq

def Summary.key : Summary → String
  | .act => "act"
  | .stopGradient => "stop_gradient"
  | .stream => "stream"
  | .zero => "zero"
  | .dropout => "dropout"
  | .scale => "scale"
  | .lerp => "lerp"
  | .gain => "gain"
  | .bias => "bias"
  | .offset => "offset"
  | .mul => "mul"

/-- The rule set the summary runs: the generated one of its declaring kind. -/
def Summary.rules (s : Summary) : Option Rules.RuleSet := Rules.Gen.summaryTable.lookup s.key

/-- In `rules.read`'s order. -/
def summaries : List Summary :=
  [.act, .stopGradient, .stream, .zero, .dropout, .scale, .lerp, .gain, .bias, .offset, .mul]

def label (p : Program) (i : Nat) : List Nat := p.labels[i]?.getD []

/-- The node an operand reads once peer broadcasts are peeled (`rules._peer_source`). -/
def peel (p : Program) : Nat → Nat → Nat
  | 0, i => i
  | n + 1, i =>
    match p.nodes[i]? with
    | some ⟨.patch .broadcast, [d]⟩ =>
      match p.nodes[d]? with
      | some ⟨.copy, [s]⟩ => peel p n s
      | _ => i
    | _ => i

/-- The operands are the program's `input k`, in port order (`rules.instantiate`). -/
def ports (p : Program) (os : List Nat) : Bool :=
  os.length == p.arity && os.zipIdx.all fun (o, k) =>
    match p.nodes[peel p o o]? with
    | some ⟨.input s _, []⟩ => s == k
    | _ => false

def isParam (p : Program) (i : Nat) : Bool :=
  match p.nodes[i]? with
  | some ⟨.param .., _⟩ => true
  | _ => false

def isFactor (p : Program) (i : Nat) : Bool :=
  match p.nodes[i]? with
  | some ⟨.leaf _ _ .factor, _⟩ => true
  | _ => false

/-- A positional row table (`rules._broadcast_parameter`; the wire's `rel rows`, emitted for a row == the parameter's
    first label, POSITION and KEY sorts, no size powers). -/
def isRowTable (p : Program) (i : Nat) : Bool :=
  match p.nodes[i]? with
  | some ⟨.relation "rows" .., _⟩ => true
  | _ => false

/-- A constant or a buffer (`term.Const`, `term.Buf`): never a factor or a predicate table. -/
def isConstant (p : Program) (i : Nat) : Bool :=
  match p.nodes[i]? with
  | some ⟨.const _, _⟩ | some ⟨.epsilon, _⟩ | some ⟨.mask, _⟩ | some ⟨.leaf _ _ .stored, _⟩ => true
  | _ => false

/-- Only constants, buffers and coordinatewise functions below `i` (`rules._coordinate`'s constant factor). -/
def constantTree (p : Program) : Nat → Nat → Bool
  | 0, _ => false
  | f + 1, i =>
    match p.nodes[i]? with
    | some ⟨.co _, as⟩ | some ⟨.clamp _, as⟩ | some ⟨.sharedMul, as⟩ => as.all (constantTree p f)
    | some ⟨_, as⟩ => isConstant p i && as.all (constantTree p f)
    | none => false

def subset (xs ys : List Nat) : Bool := xs.all ys.contains

/-- One entry broadcast from a parameter (`rules._broadcast_parameter`), as far as the wire shows it. -/
def broadcastParameter (p : Program) (w : Nat) : Bool :=
  match p.nodes[w]? with
  | some ⟨.param .., _⟩ => true
  | some ⟨.patch .crop, [s]⟩ => isParam p s && (label p s).length == 1 && (label p w).length == 1
  | some ⟨.ein, [r, s]⟩ =>
    isRowTable p r && isParam p s && (label p w).length == (label p s).length + 1 &&
      (label p w).drop 2 == (label p s).drop 1 && 1 ≤ (label p s).length
  | _ => false

/-- The operand of a product by a factor: below a product or quotient by a constant, else the operand itself. -/
def treeOperand (p : Program) (a : Nat) : Nat :=
  match p.nodes[a]? with
  | some ⟨.co "mul", [x, c]⟩ | some ⟨.co "div", [x, c]⟩ => if constantTree p p.nodes.length c then x else a
  | _ => a

/-- The operand a fixed-factor product reads: `mul(x, Fac)` (through a constant scaling `mul|div(x, c)` of `x`),
    `mul(Fac, x)`, or `mul|div(x, c)` for a constant `c`. -/
def scaled (p : Program) (fn : String) (a b : Nat) : Option Nat :=
  if fn == "mul" && isFactor p b then some (treeOperand p a)
  else if fn == "mul" && isFactor p a then some b
  else if (fn == "mul" || fn == "div") && isConstant p b then some a
  else none

def isInvertedDraw (p : Program) (d : Nat) : Bool :=
  match p.nodes[d]? with
  | some ⟨.draw true, []⟩ => true
  | _ => false

def shapeAct (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co fn, [x]⟩ => Rules.Gen.activations.contains fn && ports p [x]
  | _ => false

def shapeStop (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.stop, [x]⟩ => ports p [x]
  | _ => false

def shapeStream (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.fold, [x, y]⟩ => x == y && ports p [x]
  | _ => false

def shapeZero (p : Program) : Bool :=
  match p.nodes with
  | [⟨.input k _, []⟩, ⟨.const q, []⟩] => k == 0 && q == 0 && p.arity == 1
  | _ => false

def shapeDropout (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co "mul", [x, d]⟩ =>
    isInvertedDraw p d && (label p d == label p x || label p d == (label p x).take 1) && ports p [x]
  | _ => false

def shapeScale (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co fn, [a, b]⟩ =>
    match scaled p fn a b with
    | some x => ports p [x]
    | none => false
  | _ => false

/-- `add(a, mul(w, sub(b, a)))` of a parameter `w`. -/
def lerpRead (p : Program) (m a : Nat) : Option Nat :=
  match p.nodes[m]? with
  | some ⟨.co "mul", [w, t]⟩ =>
    match p.nodes[t]? with
    | some ⟨.co "sub", [b, start]⟩ =>
      if isParam p w && start == a && label p a == label p b && subset (label p w) (label p a) then some b else none
    | _ => none
  | _ => none

def shapeLerp (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co "add", [a, m]⟩ =>
    match lerpRead p m a with
    | some b => ports p [a, b]
    | none => false
  | _ => false

def shapeGain (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co "mul", [a, b]⟩ =>
    (isParam p b && subset (label p b) (label p a) && ports p [a]) ||
      (isParam p a && subset (label p a) (label p b) && ports p [b])
  | _ => false

def shapeBias (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co "add", [x, w]⟩ => subset (label p w) (label p x) && broadcastParameter p w && ports p [x]
  | _ => false

def shapeOffset (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co "add", [x, c]⟩ => isConstant p c && ports p [x]
  | _ => false

def shapeMul (p : Program) : Bool :=
  match p.nodes.getLast? with
  | some ⟨.co "mul", [a, b]⟩ => label p a == label p b && ports p [a, b]
  | _ => false

def shape : Summary → Program → Bool
  | .act => shapeAct
  | .stopGradient => shapeStop
  | .stream => shapeStream
  | .zero => shapeZero
  | .dropout => shapeDropout
  | .scale => shapeScale
  | .lerp => shapeLerp
  | .gain => shapeGain
  | .bias => shapeBias
  | .offset => shapeOffset
  | .mul => shapeMul

/-- The summary a program is, or why none. -/
def select (p : Program) : Except String Summary :=
  match summaries.find? (shape · p) with
  | some s => .ok s
  | none => .error "no elementwise summary reads this program"

/-- How a fixed-factor product reads its operand `x` (`scaled`). -/
inductive Scales (p : Program) : String → Nat → Nat → Nat → Prop
  | tree {a b x c : Nat} {op : String} : isFactor p b = true → p.nodes[a]? = some ⟨.co op, [x, c]⟩ →
      (op = "mul" ∨ op = "div") → constantTree p p.nodes.length c = true → Scales p "mul" a b x
  | factor {a b : Nat} : isFactor p b = true → Scales p "mul" a b a
  | factorFirst {a b : Nat} : isFactor p a = true → Scales p "mul" a b b
  | constant {fn : String} {a b : Nat} : (fn = "mul" ∨ fn = "div") → isConstant p b = true → Scales p fn a b a

/-- The program's shape for each summary: its root, its operands and the nodes it reads. -/
inductive Shape : Summary → Program → Prop
  | act {p : Program} {fn : String} {x : Nat} :
      p.nodes.getLast? = some ⟨.co fn, [x]⟩ → Rules.Gen.activations.contains fn = true →
      ports p [x] = true → Shape .act p
  | stopGradient {p : Program} {x : Nat} : p.nodes.getLast? = some ⟨.stop, [x]⟩ → ports p [x] = true →
      Shape .stopGradient p
  | stream {p : Program} {x : Nat} :
      p.nodes.getLast? = some ⟨.fold, [x, x]⟩ → ports p [x] = true → Shape .stream p
  | zero {p : Program} {r : Scalar.Range} :
      p.nodes = [⟨.input 0 r, []⟩, ⟨.const 0, []⟩] → p.arity = 1 → Shape .zero p
  | dropout {p : Program} {x d : Nat} :
      p.nodes.getLast? = some ⟨.co "mul", [x, d]⟩ → p.nodes[d]? = some ⟨.draw true, []⟩ →
      (label p d = label p x ∨ label p d = (label p x).take 1) → ports p [x] = true → Shape .dropout p
  | scale {p : Program} {fn : String} {a b x : Nat} :
      p.nodes.getLast? = some ⟨.co fn, [a, b]⟩ → Scales p fn a b x → ports p [x] = true → Shape .scale p
  | lerp {p : Program} {a b m w t : Nat} :
      p.nodes.getLast? = some ⟨.co "add", [a, m]⟩ → p.nodes[m]? = some ⟨.co "mul", [w, t]⟩ →
      isParam p w = true → p.nodes[t]? = some ⟨.co "sub", [b, a]⟩ → label p a = label p b →
      subset (label p w) (label p a) = true → ports p [a, b] = true → Shape .lerp p
  | gain {p : Program} {a b : Nat} :
      p.nodes.getLast? = some ⟨.co "mul", [a, b]⟩ →
      ((isParam p b = true ∧ subset (label p b) (label p a) = true ∧ ports p [a] = true) ∨
        (isParam p a = true ∧ subset (label p a) (label p b) = true ∧ ports p [b] = true)) → Shape .gain p
  | bias {p : Program} {x w : Nat} :
      p.nodes.getLast? = some ⟨.co "add", [x, w]⟩ → subset (label p w) (label p x) = true →
      broadcastParameter p w = true → ports p [x] = true → Shape .bias p
  | offset {p : Program} {x c : Nat} :
      p.nodes.getLast? = some ⟨.co "add", [x, c]⟩ → isConstant p c = true → ports p [x] = true →
      Shape .offset p
  | mul {p : Program} {a b : Nat} :
      p.nodes.getLast? = some ⟨.co "mul", [a, b]⟩ → label p a = label p b → ports p [a, b] = true →
      Shape .mul p

theorem treeOperand_sound {p : Program} {a b x : Nat} (hb : isFactor p b = true) (h : treeOperand p a = x) :
    Scales p "mul" a b x := by
  unfold treeOperand at h
  split at h
  · next x' c e =>
    split at h
    · next ht => subst h; exact .tree hb e (.inl rfl) ht
    · subst h; exact .factor hb
  · next x' c e =>
    split at h
    · next ht => subst h; exact .tree hb e (.inr rfl) ht
    · subst h; exact .factor hb
  · subst h; exact .factor hb

theorem scaled_sound {p : Program} {fn : String} {a b x : Nat} (h : scaled p fn a b = some x) :
    Scales p fn a b x := by
  unfold scaled at h
  split at h
  · have hc := Bool.and_eq_true_iff.1 ‹_›
    have : fn = "mul" := by simpa using hc.1
    subst this
    exact treeOperand_sound hc.2 (Option.some.inj h)
  split at h
  · have hc := Bool.and_eq_true_iff.1 ‹_›
    have : fn = "mul" := by simpa using hc.1
    subst this
    cases Option.some.inj h
    exact .factorFirst hc.2
  split at h
  · have hc := Bool.and_eq_true_iff.1 ‹_›
    cases Option.some.inj h
    exact .constant (by simpa using hc.1) hc.2
  · contradiction

theorem lerpRead_sound {p : Program} {m a b : Nat} (h : lerpRead p m a = some b) :
    ∃ w t, p.nodes[m]? = some ⟨.co "mul", [w, t]⟩ ∧ isParam p w = true ∧
      p.nodes[t]? = some ⟨.co "sub", [b, a]⟩ ∧
      label p a = label p b ∧ subset (label p w) (label p a) = true := by
  unfold lerpRead at h
  split at h
  · next w t e1 =>
    split at h
    · next b' start e2 =>
      split at h
      · next hc =>
        cases h
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        obtain ⟨⟨⟨hw, hs⟩, hl⟩, hsub⟩ := hc
        subst hs
        exact ⟨w, t, e1, hw, e2, hl, hsub⟩
      · contradiction
    · contradiction
  · contradiction

theorem isInvertedDraw_sound {p : Program} {d : Nat} (h : isInvertedDraw p d = true) :
    p.nodes[d]? = some ⟨.draw true, []⟩ := by
  unfold isInvertedDraw at h
  split at h
  · next e => exact e
  · contradiction

theorem shapeAct_sound {p : Program} (h : shapeAct p = true) : Shape .act p := by
  unfold shapeAct at h
  split at h
  · next fn x heq =>
    have hc := Bool.and_eq_true_iff.1 h
    exact .act heq hc.1 hc.2
  · contradiction

theorem shapeStop_sound {p : Program} (h : shapeStop p = true) : Shape .stopGradient p := by
  unfold shapeStop at h
  split at h
  · next x heq => exact .stopGradient heq h
  · contradiction

theorem shapeStream_sound {p : Program} (h : shapeStream p = true) : Shape .stream p := by
  unfold shapeStream at h
  split at h
  · next x y heq =>
    have hc := Bool.and_eq_true_iff.1 h
    have : x = y := by simpa using hc.1
    subst this
    exact .stream heq hc.2
  · contradiction

theorem shapeZero_sound {p : Program} (h : shapeZero p = true) : Shape .zero p := by
  unfold shapeZero at h
  split at h
  · next k r q heq =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨hk, hq⟩, ha⟩ := h
    subst hk hq
    exact .zero heq ha
  · contradiction

theorem shapeDropout_sound {p : Program} (h : shapeDropout p = true) : Shape .dropout p := by
  unfold shapeDropout at h
  split at h
  · next x d heq =>
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨⟨hd, hl⟩, ho⟩ := h
    exact .dropout heq (isInvertedDraw_sound hd) hl ho
  · contradiction

theorem shapeScale_sound {p : Program} (h : shapeScale p = true) : Shape .scale p := by
  unfold shapeScale at h
  split at h
  · next fn a b heq =>
    split at h
    · next x hx => exact .scale heq (scaled_sound hx) h
    · contradiction
  · contradiction

theorem shapeLerp_sound {p : Program} (h : shapeLerp p = true) : Shape .lerp p := by
  unfold shapeLerp at h
  split at h
  · next a m heq =>
    split at h
    · next b hb =>
      obtain ⟨w, t, e1, hw, e2, hl, hsub⟩ := lerpRead_sound hb
      exact .lerp heq e1 hw e2 hl hsub h
    · contradiction
  · contradiction

theorem shapeGain_sound {p : Program} (h : shapeGain p = true) : Shape .gain p := by
  unfold shapeGain at h
  split at h
  · next a b heq =>
    simp only [Bool.and_eq_true, Bool.or_eq_true] at h
    exact .gain heq
      (h.imp (fun ⟨⟨h1, h2⟩, h3⟩ => ⟨h1, h2, h3⟩) (fun ⟨⟨h1, h2⟩, h3⟩ => ⟨h1, h2, h3⟩))
  · contradiction

theorem shapeBias_sound {p : Program} (h : shapeBias p = true) : Shape .bias p := by
  unfold shapeBias at h
  split at h
  · next x w heq =>
    simp only [Bool.and_eq_true] at h
    exact .bias heq h.1.1 h.1.2 h.2
  · contradiction

theorem shapeOffset_sound {p : Program} (h : shapeOffset p = true) : Shape .offset p := by
  unfold shapeOffset at h
  split at h
  · next x c heq =>
    have hc := Bool.and_eq_true_iff.1 h
    exact .offset heq hc.1 hc.2
  · contradiction

theorem shapeMul_sound {p : Program} (h : shapeMul p = true) : Shape .mul p := by
  unfold shapeMul at h
  split at h
  · next a b heq =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact .mul heq h.1 h.2
  · contradiction

theorem shape_sound {s : Summary} {p : Program} (h : shape s p = true) : Shape s p := by
  cases s
  · exact shapeAct_sound h
  · exact shapeStop_sound h
  · exact shapeStream_sound h
  · exact shapeZero_sound h
  · exact shapeDropout_sound h
  · exact shapeScale_sound h
  · exact shapeLerp_sound h
  · exact shapeGain_sound h
  · exact shapeBias_sound h
  · exact shapeOffset_sound h
  · exact shapeMul_sound h

/-- The selected summary's shape: what `Gen.summaryTable`'s rule set is then applied to. -/
theorem select_sound {p : Program} {s : Summary} (h : select p = .ok s) : Shape s p := by
  unfold select at h
  split at h
  · rename_i t ht
    cases h
    have hs := List.find?_some ht
    exact shape_sound hs
  · contradiction

/-- The summary a kind declares among those read from programs (`Rules.Gen.selected`). -/
def Summary.ofKind? (kind : String) : Option Summary := summaries.find? (·.key == kind)

/-- The rule set an op runs. A kind whose summary is read from programs takes its program's summary's rules, and an
    op without a program, or without a summary, is an error (no kind fallback); any other kind, its row of ``table``
    (one of `Rules.Gen`'s kind tables). -/
def rulesFor (table : List (String × Rules.RuleSet)) (kind : String) (prog : Option Program) :
    Except String (Option Rules.RuleSet) :=
  match Summary.ofKind? kind, prog with
  | none, _ => .ok (table.lookup kind)
  | some _, none => .error s!"{kind} has no scalar program"
  | some _, some p => (select p).map Summary.rules

theorem rulesFor_other {table kind prog} (h : Summary.ofKind? kind = none) :
    rulesFor table kind prog = .ok (table.lookup kind) := by
  simp [rulesFor, h]

/-- A selected kind's rules are its program's summary's. -/
theorem rulesFor_selected {table kind p rs} {k : Summary} (hk : Summary.ofKind? kind = some k)
    (h : rulesFor table kind (some p) = .ok rs) : ∃ s, select p = .ok s ∧ rs = s.rules := by
  simp only [rulesFor, hk] at h
  cases hs : select p with
  | error e => simp only [hs, Except.map] at h; cases h
  | ok s => simp only [hs, Except.map] at h; cases h; exact ⟨s, rfl, rfl⟩

#guard Rules.Gen.selected.all fun k => (Summary.ofKind? k).isSome
#guard summaries.all fun s => Rules.Gen.selected.contains s.key

/-! ### The collision pairs of the wire: one term shape each, different programs -/

private def unary (c : Op) (fn : String) : Program :=
  ⟨[⟨.input 0 {}, []⟩, ⟨c, []⟩, ⟨.co fn, [0, 1]⟩], 1, #[[0], [0], [0]]⟩

private def picked (p : Program) : Option Summary := (select p).toOption

#guard picked (unary (.leaf {} true .stored) "add") == some .offset
#guard picked (unary (.leaf {} true .factor) "add") == none
#guard picked (unary (.leaf {} true .factor) "mul") == some .scale
#guard picked (unary (.leaf {} true .stored) "mul") == some .scale
#guard picked (unary (.leaf {} true .predicate) "mul") == none
#guard picked (unary (.draw true) "mul") == some .dropout
#guard picked (unary (.draw false) "mul") == none
#guard picked (unary (.patch .crop) "mul") == none
#guard picked ⟨[⟨.input 0 {}, []⟩, ⟨.co "relu", [0]⟩], 1, #[[0], [0]]⟩ == some .act
#guard picked ⟨[⟨.input 0 {}, []⟩, ⟨.co "neg", [0]⟩], 1, #[[0], [0]]⟩ == none
#guard picked ⟨[⟨.input 0 {}, []⟩, ⟨.fold, [0, 0]⟩], 1, #[[0], [0]]⟩ == some .stream
#guard picked ⟨[⟨.input 0 {}, []⟩, ⟨.const 0, []⟩], 1, #[[0], [0]]⟩ == some .zero
#guard picked ⟨[⟨.const 0, []⟩], 1, #[[0]]⟩ == none
#guard summaries.all (·.rules.isSome)

end TensorEngine.Core.Select
