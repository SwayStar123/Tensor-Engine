import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Program

/-! Interval 4-jets of #90's straight-line programs: enclosures of the Taylor coefficients f, f′, f″/2, f‴/6, f⁗/24 of
every slot over an input interval, by Leibniz's rule for products and Faà di Bruno's formula for the unary operations
(tanh and erf derivatives in closed form). Computable only; soundness is open. -/

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- Enclosures of a value and of its Taylor coefficients of orders 1 to 4. -/
structure J4 where
  v : Ival
  d1 : Ival
  d2 : Ival
  d3 : Ival
  d4 : Ival

namespace J4

/-- A constant jet. -/
def const (C : Ival) : J4 := ⟨C, Ival.zero, Ival.zero, Ival.zero, Ival.zero⟩

/-- I = [0, 0]. -/
def isZero (I : Ival) : Bool := Ival.nonneg I.lo && Ival.nonneg (-I.hi)

/-- The four derivative enclosures are [0, 0] (the jet rules then skip the derivative products). -/
def isConst (A : J4) : Bool := isZero A.d1 && isZero A.d2 && isZero A.d3 && isZero A.d4

/-- The non-constant case of `comp`, with P2 ∋ a₁². -/
def compCore (A : J4) (P2 G0 G1 G2 G3 G4 : Ival) : J4 :=
  ⟨G0, G1.mul A.d1, (G1.mul A.d2).add (G2.mul P2),
    ((G1.mul A.d3).add (G2.mul ((A.d1.mul A.d2).mulNat 2))).add (G3.mul (A.d1.mul P2)),
    ((G1.mul A.d4).add (G2.mul (((A.d1.mul A.d3).mulNat 2).add A.d2.sq))).add
      ((G3.mul ((P2.mul A.d2).mulNat 3)).add (G4.mul P2.sq))⟩

/-- The jet of g ∘ a from enclosures G0, …, G4 of g^(k)/k! over a's value (G1, …, G4 are not evaluated for a constant
a). -/
def comp (A : J4) (G0 G1 G2 G3 G4 : Ival) : J4 :=
  bif A.isConst then const G0 else compCore A A.d1.sq G0 G1 G2 G3 G4

/-- The product by Leibniz's rule (a constant factor skips the cross terms). -/
def mul (A B : J4) : J4 :=
  bif A.isConst then ⟨A.v.mul B.v, A.v.mul B.d1, A.v.mul B.d2, A.v.mul B.d3, A.v.mul B.d4⟩
  else bif B.isConst then ⟨A.v.mul B.v, A.d1.mul B.v, A.d2.mul B.v, A.d3.mul B.v, A.d4.mul B.v⟩
  else ⟨A.v.mul B.v, (A.v.mul B.d1).add (A.d1.mul B.v), ((A.v.mul B.d2).add (A.d1.mul B.d1)).add (A.d2.mul B.v),
    (((A.v.mul B.d3).add (A.d1.mul B.d2)).add (A.d2.mul B.d1)).add (A.d3.mul B.v),
    ((((A.v.mul B.d4).add (A.d1.mul B.d3)).add (A.d2.mul B.d2)).add (A.d3.mul B.d1)).add (A.d4.mul B.v)⟩

/-- The square. -/
def sq (A : J4) : J4 :=
  ⟨A.v.sq, (A.v.mul A.d1).mulNat 2, ((A.v.mul A.d2).mulNat 2).add A.d1.sq,
    ((A.v.mul A.d3).add (A.d1.mul A.d2)).mulNat 2,
    (((A.v.mul A.d4).add (A.d1.mul A.d3)).mulNat 2).add A.d2.sq⟩

/-- 1/a from I ∋ 1/a and I2 ∋ 1/a²: g^(k)/k! = (−1)^k a^(−k−1). -/
def inv (A : J4) (I I2 : Ival) : J4 := A.comp I I2.neg (I.mul I2) I2.sq.neg (I.mul I2.sq)

/-- √a from S ∋ √a, R ∋ 1/√a, R2 ∋ 1/a, R3 ∋ a^(−3/2), R5 ∋ a^(−5/2): g^(k)/k! = binom(1/2, k) a^(1/2−k). -/
def sqrt (A : J4) (S R R2 R3 R5 : Ival) : J4 :=
  A.comp S (R.divNat 2) (R3.divNat 8).neg (R5.divNat 16) (((R5.mul R2).mulNat 5).divNat 128).neg

/-- eᵃ from E ∋ eᵃ. -/
def exp (A : J4) (E : Ival) : J4 := A.comp E E (E.divNat 2) (E.divNat 6) (E.divNat 24)

/-- tanh a from T ∋ tanh a, T2 ∋ T², U ∋ 1 − T², TU ∋ TU: tanh′ = U, tanh″ = −2TU, tanh‴ = U(6T² − 2),
tanh⁗ = 8TU(2 − 3T²). -/
def tanh (A : J4) (T T2 U TU : Ival) : J4 :=
  A.comp T U TU.neg ((U.mul ((T2.mulNat 3).sub Ival.one)).divNat 3)
    ((TU.mul ((Ival.ofInt 2).sub (T2.mulNat 3))).divNat 3)

/-- erf a from E ∋ (2/√π)e^(−a²), T2 ∋ a², TE ∋ aE: erf″ = −2aE, erf‴ = (4a² − 2)E, erf⁗ = a(12 − 8a²)E. -/
def erf (A : J4) (E T2 TE : Ival) : J4 :=
  A.comp A.v.erf E TE.neg ((E.mul ((T2.mulNat 2).sub Ival.one)).divNat 3)
    ((TE.mul ((Ival.ofInt 3).sub (T2.mulNat 2))).divNat 6)

end J4

/-- Interval 4-jets of the slots for parameters in `box` and x in `X`. -/
def jet4Ops (box : List Ival) (X : Ival) : Ops J4 where
  rat q := J4.const (Ival.ofRat q q)
  pi := J4.const Ival.pi
  param i := J4.const (nth Ival.zero box i)
  var := ⟨X, Ival.one, Ival.zero, Ival.zero, Ival.zero⟩
  add A B := ⟨A.v.add B.v, A.d1.add B.d1, A.d2.add B.d2, A.d3.add B.d3, A.d4.add B.d4⟩
  sub A B := ⟨A.v.sub B.v, A.d1.sub B.d1, A.d2.sub B.d2, A.d3.sub B.d3, A.d4.sub B.d4⟩
  mul := J4.mul
  neg A := ⟨A.v.neg, A.d1.neg, A.d2.neg, A.d3.neg, A.d4.neg⟩
  sq := J4.sq
  inv A := bif A.v.invOk then some (A.inv A.v.inv A.v.inv.sq) else none
  sqrt A := bif A.v.pos && A.v.sqrt.invOk then
      some (A.sqrt A.v.sqrt A.v.sqrt.inv A.v.sqrt.inv.sq (A.v.sqrt.inv.mul A.v.sqrt.inv.sq)
        ((A.v.sqrt.inv.mul A.v.sqrt.inv.sq).mul A.v.sqrt.inv.sq))
    else none
  exp A := A.exp A.v.exp
  tanh A := A.tanh A.v.tanh A.v.tanh.sq (Ival.one.sub A.v.tanh.sq) (A.v.tanh.mul (Ival.one.sub A.v.tanh.sq))
  erf A := A.erf (Ival.erfC.mul A.v.sq.neg.exp) A.v.sq (A.v.mul (Ival.erfC.mul A.v.sq.neg.exp))

/-- The pair of an x-jet R and a y-jet S of one slot, S's value replaced by R's (the same enclosure, shared so that
the next unary operation evaluates its g-coefficients once). -/
def share (R S : J4) : J4 × J4 := (R, ⟨R.v, S.d1, S.d2, S.d3, S.d4⟩)

/-- The 4-jets in x and in y of the slots over the cell X × Y, x the variable and y the parameter `box.length`. -/
def jxyOps (box : List Ival) (X Y : Ival) : Ops (J4 × J4) where
  rat q := (J4.const (Ival.ofRat q q), J4.const (Ival.ofRat q q))
  pi := (J4.const Ival.pi, J4.const Ival.pi)
  param i := bif Nat.beq i box.length then (J4.const Y, ⟨Y, Ival.one, Ival.zero, Ival.zero, Ival.zero⟩)
    else (J4.const (nth Ival.zero box i), J4.const (nth Ival.zero box i))
  var := (⟨X, Ival.one, Ival.zero, Ival.zero, Ival.zero⟩, J4.const X)
  add A B := share ((jet4Ops box X).add A.1 B.1) ((jet4Ops box X).add A.2 B.2)
  sub A B := share ((jet4Ops box X).sub A.1 B.1) ((jet4Ops box X).sub A.2 B.2)
  mul A B := share (A.1.mul B.1) (A.2.mul B.2)
  neg A := share ((jet4Ops box X).neg A.1) ((jet4Ops box X).neg A.2)
  sq A := share A.1.sq A.2.sq
  inv A := bif A.1.v.invOk then some (share (A.1.inv A.1.v.inv A.1.v.inv.sq) (A.2.inv A.1.v.inv A.1.v.inv.sq))
    else none
  sqrt A := bif A.1.v.pos && A.1.v.sqrt.invOk then
      some (share (A.1.sqrt A.1.v.sqrt A.1.v.sqrt.inv A.1.v.sqrt.inv.sq (A.1.v.sqrt.inv.mul A.1.v.sqrt.inv.sq)
          ((A.1.v.sqrt.inv.mul A.1.v.sqrt.inv.sq).mul A.1.v.sqrt.inv.sq))
        (A.2.sqrt A.1.v.sqrt A.1.v.sqrt.inv A.1.v.sqrt.inv.sq (A.1.v.sqrt.inv.mul A.1.v.sqrt.inv.sq)
          ((A.1.v.sqrt.inv.mul A.1.v.sqrt.inv.sq).mul A.1.v.sqrt.inv.sq)))
    else none
  exp A := share (A.1.exp A.1.v.exp) (A.2.exp A.1.v.exp)
  tanh A := share (A.1.tanh A.1.v.tanh A.1.v.tanh.sq (Ival.one.sub A.1.v.tanh.sq)
      (A.1.v.tanh.mul (Ival.one.sub A.1.v.tanh.sq)))
    (A.2.tanh A.1.v.tanh A.1.v.tanh.sq (Ival.one.sub A.1.v.tanh.sq) (A.1.v.tanh.mul (Ival.one.sub A.1.v.tanh.sq)))
  erf A := share (A.1.erf (Ival.erfC.mul A.1.v.sq.neg.exp) A.1.v.sq (A.1.v.mul (Ival.erfC.mul A.1.v.sq.neg.exp)))
    (A.2.erf (Ival.erfC.mul A.1.v.sq.neg.exp) A.1.v.sq (A.1.v.mul (Ival.erfC.mul A.1.v.sq.neg.exp)))

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
