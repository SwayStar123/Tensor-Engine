import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Jet4
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Quad

/-! The fourth-order quadrature checks of the two-step certificate, for all output slots of a program at once: the
two-point Gauss–Legendre rule on cells of [0, 8] (the values at enclosures of the nodes m ∓ h/(2√3) and the error
h⁵·sup|f⁗|/4320 from a 4-jet over the cell) and its tensor product on cells of [0, 8] × [−8, 8] (four node values and
the error hx·hy·(hx⁴·sup|f_xxxx| + hy⁴·sup|f_yyyy|)/4320 from the x- and y-jets over the cell), the flat rule beside
both; every program split into a parameter-only prelude, evaluated once per check, and its main part; #90's chunks
over [0, 8], split trees with claimed subtrees over the plane, and the channels' totals, plain or in mean-value form
(the integral at the box centre plus, per wide parameter, its offset times the integral of the derivative program over
the box). Computable only; soundness is open. -/

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- 2^(kG) (`Window.Check.G` by name: `Instance.G` shadows it here). -/
def gridPow (k : ℕ) : ℤ := Ival.pow2 (k * Window.Check.G)

/-- The grid step 2^−G at precision P. -/
def step : ℤ := Ival.pow2 (P - Window.Check.G)

/-- The midpoint of [a, b]·2^−G. -/
def midAt (a b : ℤ) : Ival := ⟨(a + b) * (step / 2), (a + b) * (step / 2)⟩

/-- The interval [a, b]·2^−G. -/
def spanAt (a b : ℤ) : Ival := ⟨a * step, b * step⟩

/-- An enclosure of 1/√3. -/
def rt3 : Ival := ⟨10650232656628343401, 10650232656628343402⟩

/-- An enclosure of (h/2)/√3 for h = w·2^−G. -/
def glOff (w : ℤ) : Ival := Ival.mul ⟨w * (step / 2), w * (step / 2)⟩ rt3

/-- An enclosure of the lower Gauss node of [a, b]·2^−G. -/
def glLo (a b : ℤ) : Ival := (midAt a b).sub (glOff (b - a))

/-- An enclosure of the upper Gauss node. -/
def glHi (a b : ℤ) : Ival := (midAt a b).add (glOff (b - a))

/-- The Gauss rule on a cell of width h = w·2^−G: h/2·S ± h⁵·|c₄|/180, S ∋ f(x₁) + f(x₂), c₄ ∋ f⁗/24. -/
def glOf (w : ℤ) (S : Ival) (A : J4) : Ival :=
  let e := Ival.cdiv (A.d4.mag * (w * w * w * w * w)) (180 * gridPow 5)
  ⟨S.lo * w / (2 * gridPow 1) - e, Ival.cdiv (S.hi * w) (2 * gridPow 1) + e⟩

/-- Enclosures of the integrals of the output slots ks over [a, b]·2^−G by the flat or the Gauss rule. -/
def cell4Bound (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) (a b : ℕ) : Option (List Ival) :=
  if a < b then
    bif flat then ((ivalOps box (spanAt a b)).outs p ks).map (List.map (flatOf ((b : ℤ) - a)))
    else ((ivalOps box (glLo a b)).outs p ks).bind fun V1 => ((ivalOps box (glHi a b)).outs p ks).bind fun V2 =>
      ((jet4Ops box (spanAt a b)).outs p ks).map
        (List.zipWith (glOf ((b : ℤ) - a)) (List.zipWith Ival.add V1 V2))
  else none

/-- The sums of the cell enclosures over the consecutive grid points a, pts. -/
def chunk4Sum (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) : ℕ → List ℕ → Option (List Ival)
  | _, [] => some (ks.map fun _ => Ival.zero)
  | a, b :: pts =>
    (cell4Bound box p ks flat a b).bind fun I => (chunk4Sum box p ks flat b pts).map (List.zipWith Ival.add I)

/-! ### Cells of the plane -/

/-- The cell [a, b] × [c, d] (grid units). -/
structure Rect where
  a : ℤ
  b : ℤ
  c : ℤ
  d : ℤ
deriving DecidableEq

/-- [0, 8] × [−8, 8]. -/
def Rect.root : Rect := ⟨0, 8 * gridPow 1, -8 * gridPow 1, 8 * gridPow 1⟩

/-- The lower half of a cell split at the midpoint of x (sx) or y. -/
def Rect.lo (r : Rect) (sx : Bool) : Rect :=
  bif sx then ⟨r.a, (r.a + r.b) / 2, r.c, r.d⟩ else ⟨r.a, r.b, r.c, (r.c + r.d) / 2⟩

/-- The upper half. -/
def Rect.hi (r : Rect) (sx : Bool) : Rect :=
  bif sx then ⟨(r.a + r.b) / 2, r.b, r.c, r.d⟩ else ⟨r.a, r.b, (r.c + r.d) / 2, r.d⟩

/-- The tensor-product rule on a cell of widths wx·2^−G, wy·2^−G: hx·hy/4·S ± hx·hy·(hx⁴|c₄ˣ| + hy⁴|c₄ʸ|)/180, S the
sum of the four node values. -/
def gl2Of (wx wy : ℤ) (S : Ival) (A : J4 × J4) : Ival :=
  let e := Ival.cdiv ((A.1.d4.mag * (wx * wx * wx * wx) + A.2.d4.mag * (wy * wy * wy * wy)) * wx * wy)
    (180 * gridPow 6)
  ⟨S.lo * wx * wy / (4 * gridPow 2) - e, Ival.cdiv (S.hi * wx * wy) (4 * gridPow 2) + e⟩

/-- The flat rule: hx·hy·I. -/
def flat2Of (wx wy : ℤ) (I : Ival) : Ival := ⟨I.lo * wx * wy / gridPow 2, Ival.cdiv (I.hi * wx * wy) (gridPow 2)⟩

/-- f(X, Y1) + f(X, Y2) for p with variable x and y the parameter `box.length`. -/
def pairAt (box : List Ival) (p : List Instr) (ks : List ℕ) (X Y1 Y2 : Ival) : Option (List Ival) :=
  ((ivalOps (box ++ [Y1]) X).outs p ks).bind fun V1 => ((ivalOps (box ++ [Y2]) X).outs p ks).map
    (List.zipWith Ival.add V1)

/-- Enclosures of the integrals of the output slots over a cell by the flat or the tensor-product rule, p computing
the integrand with variable x and y the parameter `box.length`. -/
def cell2Bound (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) (r : Rect) : Option (List Ival) :=
  if r.a < r.b ∧ r.c < r.d then
    bif flat then ((ivalOps (box ++ [spanAt r.c r.d]) (spanAt r.a r.b)).outs p ks).map
      (List.map (flat2Of (r.b - r.a) (r.d - r.c)))
    else (pairAt box p ks (glLo r.a r.b) (glLo r.c r.d) (glHi r.c r.d)).bind fun S1 =>
      (pairAt box p ks (glHi r.a r.b) (glLo r.c r.d) (glHi r.c r.d)).bind fun S2 =>
        ((jxyOps box (spanAt r.a r.b) (spanAt r.c r.d)).outs p ks).map
          (List.zipWith (gl2Of (r.b - r.a) (r.d - r.c)) (List.zipWith Ival.add S1 S2))
  else none

/-- A split tree over a cell: a leaf by the flat (`true`) or the tensor-product rule, or the halves of its midpoint
split in x (`true`) or y. -/
inductive Tree
  | cell (flat : Bool)
  | split (sx : Bool) (lo hi : Tree)

/-- The sums of the leaf enclosures of a tree over r. -/
def treeSum (box : List Ival) (p : List Instr) (ks : List ℕ) : Rect → Tree → Option (List Ival)
  | r, .cell flat => cell2Bound box p ks flat r
  | r, .split sx lo hi => (treeSum box p ks (r.lo sx) lo).bind fun I =>
    (treeSum box p ks (r.hi sx) hi).map (List.zipWith Ival.add I)

/-- A subtree over `rect` with a claimed enclosure of the integrals of the output slots over it. -/
structure Chunk2 where
  rect : Rect
  tree : Tree
  claim : List Ival

/-- The top of a split tree, down to its chunks. -/
inductive Top
  | chunk
  | split (sx : Bool) (lo hi : Top)

/-- The claims of the chunks at the leaves of t over r, taken in order from cs, each on its leaf's cell: their sum
and the chunks left over. -/
def topSum : Rect → Top → List Chunk2 → Option (List Ival × List Chunk2)
  | _, .chunk, [] => none
  | r, .chunk, c :: cs => if c.rect = r then some (c.claim, cs) else none
  | r, .split sx lo hi, cs => (topSum (r.lo sx) lo cs).bind fun (I, cs) =>
    (topSum (r.hi sx) hi cs).map fun (J, cs) => (List.zipWith Ival.add I J, cs)

/-- The chunks of a split tree over [0, 8] × [−8, 8]. -/
structure Part2 where
  top : Top
  chunks : List Chunk2

/-- The sums over [0, 8] × [−8, 8] of the claims, when the chunks tile it. -/
def Part2.sum (pt : Part2) : Option (List Ival) :=
  match topSum Rect.root pt.top pt.chunks with
  | some (I, []) => some I
  | _ => none

/-! ### Programs and checks -/

/-- A program split into a prelude computing its parameter-only slots and the main part reading the prelude's outputs
as its first parameters. -/
structure Split where
  pre : List Instr
  preOuts : List ℕ
  main : List Instr
  outs : List ℕ

/-- The main part's parameter box. -/
def Split.box (sp : Split) (box : List Ival) : Option (List Ival) := (ivalOps box Ival.zero).outs sp.pre sp.preOuts

/-- The check of a chunk over [0, 8] (one `decide +kernel` theorem each). -/
def chunkOk1 (sp : Split) (box : List Ival) (c : Chunk) : Bool :=
  match sp.box box with
  | some B => match chunk4Sum B sp.main sp.outs c.flat c.start c.pts with
    | some I => boxSub I c.claim
    | none => false
  | none => false

/-- The check of a chunk of the plane. -/
def chunkOk2 (sp : Split) (box : List Ival) (c : Chunk2) : Bool :=
  match sp.box box with
  | some B => match treeSum B sp.main sp.outs c.rect c.tree with
    | some I => boxSub I c.claim
    | none => false
  | none => false

/-- A #90 channel over [0, 8] certified by `chunkOk1`. -/
def Channel.Ok4 (sp : Split) (box : List Ival) (ch : Channel) : Prop :=
  ch.chainOk sp.outs = true ∧ ∀ c ∈ ch.chunks, chunkOk1 sp box c = true

/-! ### Mean-value totals -/

/-- 2·I ± t·2^−P: a Gaussian expectation from its integral over the half domain, t bounding the tail. -/
def gaussT (t : ℤ) (I : Ival) : Ival := ⟨2 * I.lo - t, 2 * I.hi + t⟩

/-- The tail bound 2^−32 of the two-step integrands (envelopes 32(1 + x²) and 32(1 + x² + y²)). -/
def tail2 : ℤ := Ival.pow2 (P - 32)

/-- P_k + Σ_j δ_j S_{jn+k} for the n = |P| outputs, S listing per wide parameter j its n derivative integrals. -/
def mvSum (P S : List Ival) : List Ival → List Ival
  | [] => P
  | δ :: δs => List.zipWith Ival.add (mvSum P (S.drop P.length) δs) ((S.take P.length).map δ.mul)

/-- The offsets δ_j = box_j − cbox_j of the wide parameters. -/
def offsets (box cbox : List Ival) (wide : List ℕ) : List Ival :=
  wide.map fun j => (nth Ival.zero box j).sub (nth Ival.zero cbox j)

/-- gauss(P + Σ_j δ_j S_j) lies in `total`. -/
def mvOk (box cbox : List Ival) (wide : List ℕ) (P S total : List Ival) : Bool :=
  boxSub ((mvSum P S (offsets box cbox wide)).map (gaussT tail2)) total

/-- A mean-value channel over [0, 8]: chunks at the centre box, chunks of the derivative program over the box. -/
structure MV1 where
  centre : List Chunk
  deriv : List Chunk
  total : List Ival

/-- The chunks are contiguous over [0, 8] and their claims give `total`. -/
def MV1.chainOk (box cbox : List Ival) (wide ks dks : List ℕ) (ch : MV1) : Bool :=
  match chainSum ks 0 ch.centre, chainSum dks 0 ch.deriv with
  | some P, some S => mvOk box cbox wide P S ch.total
  | _, _ => false

/-- A mean-value channel of the plane. -/
structure MV2 where
  centre : Part2
  deriv : Part2
  total : List Ival

/-- The chunks tile the plane in both parts and their claims give `total`. -/
def MV2.chainOk (box cbox : List Ival) (wide : List ℕ) (ch : MV2) : Bool :=
  match ch.centre.sum, ch.deriv.sum with
  | some P, some S => mvOk box cbox wide P S ch.total
  | _, _ => false

/-- A mean-value channel over [0, 8] is certified for its program's split sp and its derivative program's dsp. -/
def MV1.Ok (sp dsp : Split) (box cbox : List Ival) (wide : List ℕ) (ch : MV1) : Prop :=
  ch.chainOk box cbox wide sp.outs dsp.outs = true ∧ (∀ c ∈ ch.centre, chunkOk1 sp cbox c = true) ∧
    ∀ c ∈ ch.deriv, chunkOk1 dsp box c = true

/-- A mean-value channel of the plane is certified. -/
def MV2.Ok (sp dsp : Split) (box cbox : List Ival) (wide : List ℕ) (ch : MV2) : Prop :=
  ch.chainOk box cbox wide = true ∧ (∀ c ∈ ch.centre.chunks, chunkOk2 sp cbox c = true) ∧
    ∀ c ∈ ch.deriv.chunks, chunkOk2 dsp box c = true

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
