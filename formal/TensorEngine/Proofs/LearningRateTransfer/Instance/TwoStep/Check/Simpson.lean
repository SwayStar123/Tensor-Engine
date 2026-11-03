import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Jet4
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Quad

/-! The fourth-order quadrature checks of the two-step certificate, for all output slots of a program at once:
Simpson's rule on cells of [0, 8] (three node values and the error (b − a)⁵·sup|f⁗|/2880 from a 4-jet over the cell,
`TwoStep.simpson_rule`) and its tensor product on cells of [0, 8] × [−8, 8] (nine node values, an x-jet with y boxed
and a y-jet with x boxed, `TwoStep.simpson_rule₂`), the flat rule beside both; #90's chunks over [0, 8], split trees
with claimed subtrees over the plane, and the channels' totals, plain or in mean-value form (the integral at the box
centre plus, per wide parameter, its offset times the integral of the derivative program over the box). Computable
only; soundness is open. -/

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- 2^(kG) (`Window.Check.G` by name: `Instance.G` shadows it here). -/
def gridPow (k : ℕ) : ℤ := Ival.pow2 (k * Window.Check.G)

/-- The grid step 2^−G at precision P. -/
def step : ℤ := Ival.pow2 (P - Window.Check.G)

/-- The grid point n·2^−G. -/
def ptAt (n : ℤ) : Ival := ⟨n * step, n * step⟩

/-- The midpoint of [a, b]·2^−G. -/
def midAt (a b : ℤ) : Ival := ⟨(a + b) * (step / 2), (a + b) * (step / 2)⟩

/-- The interval [a, b]·2^−G. -/
def spanAt (a b : ℤ) : Ival := ⟨a * step, b * step⟩

/-- A + 4M + B. -/
def weigh (A M B : Ival) : Ival := (A.add (M.mulNat 4)).add B

/-- `weigh` entrywise. -/
def weighL : List Ival → List Ival → List Ival → List Ival
  | A :: as, M :: ms, B :: bs => weigh A M B :: weighL as ms bs
  | _, _, _ => []

/-- Simpson's rule on a cell of width h = w·2^−G: h/6·S ± h⁵·|c₄|/120, S ∋ f(a) + 4f(m) + f(b), c₄ ∋ f⁗/24. -/
def simpOf (w : ℤ) (S : Ival) (A : J4) : Ival :=
  let e := Ival.cdiv (A.d4.mag * (w * w * w * w * w)) (120 * gridPow 5)
  ⟨S.lo * w / (6 * gridPow 1) - e, Ival.cdiv (S.hi * w) (6 * gridPow 1) + e⟩

/-- Enclosures of the integrals of the output slots ks over [a, b]·2^−G by the flat or Simpson's rule. -/
def cell4Bound (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) (a b : ℕ) : Option (List Ival) :=
  if a < b then
    bif flat then ((ivalOps box (spanAt a b)).outs p ks).map (List.map (flatOf ((b : ℤ) - a)))
    else ((ivalOps box (ptAt a)).outs p ks).bind fun VA => ((ivalOps box (midAt a b)).outs p ks).bind fun VM =>
      ((ivalOps box (ptAt b)).outs p ks).bind fun VB => ((jet4Ops box (spanAt a b)).outs p ks).map
        (List.zipWith (simpOf ((b : ℤ) - a)) (weighL VA VM VB))
  else none

/-- The sums of the cell enclosures over the consecutive grid points a, pts. -/
def chunk4Sum (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) : ℕ → List ℕ → Option (List Ival)
  | _, [] => some (ks.map fun _ => Ival.zero)
  | a, b :: pts =>
    (cell4Bound box p ks flat a b).bind fun I => (chunk4Sum box p ks flat b pts).map (List.zipWith Ival.add I)

/-- The leaf check of a chunk (#90's `Chunk`) by the flat or Simpson's rule. -/
def check4 (box : List Ival) (p : List Instr) (ks : List ℕ) (c : Chunk) : Bool :=
  match chunk4Sum box p ks c.flat c.start c.pts with
  | some I => boxSub I c.claim
  | none => false

/-- A #90 channel certified by `check4`. -/
def Ok4 (box : List Ival) (p : List Instr) (ks : List ℕ) (ch : Channel) : Prop :=
  ch.chainOk ks = true ∧ ∀ c ∈ ch.chunks, check4 box p ks c = true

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

/-- The tensor-product rule on a cell of widths wx·2^−G, wy·2^−G: hx·hy/36·S ± hx·hy·(hx⁴|c₄ˣ| + hy⁴|c₄ʸ|)/120, S the
(1, 4, 1) ⊗ (1, 4, 1)-weighted sum of the nine node values. -/
def simp2Of (wx wy : ℤ) (S : Ival) (Ax Ay : J4) : Ival :=
  let e := Ival.cdiv ((Ax.d4.mag * (wx * wx * wx * wx) + Ay.d4.mag * (wy * wy * wy * wy)) * wx * wy)
    (120 * gridPow 6)
  ⟨S.lo * wx * wy / (36 * gridPow 2) - e, Ival.cdiv (S.hi * wx * wy) (36 * gridPow 2) + e⟩

/-- The flat rule: hx·hy·I. -/
def flat2Of (wx wy : ℤ) (I : Ival) : Ival := ⟨I.lo * wx * wy / gridPow 2, Ival.cdiv (I.hi * wx * wy) (gridPow 2)⟩

/-- The weighted node values f(a, Y) + 4f(m, Y) + f(b, Y) of px (variable x, y the last parameter). -/
def rowAt (box : List Ival) (px : List Instr) (ks : List ℕ) (a b : ℤ) (Y : Ival) : Option (List Ival) :=
  ((ivalOps (box ++ [Y]) (ptAt a)).outs px ks).bind fun VA => ((ivalOps (box ++ [Y]) (midAt a b)).outs px ks).bind
    fun VM => ((ivalOps (box ++ [Y]) (ptAt b)).outs px ks).map (weighL VA VM)

/-- Enclosures of the integrals of the output slots over a cell by the flat or the tensor-product rule; px computes
the integrand with variable x and y the last parameter, py with variable y and x the last parameter. -/
def cell2Bound (box : List Ival) (px py : List Instr) (ks : List ℕ) (flat : Bool) (r : Rect) : Option (List Ival) :=
  if r.a < r.b ∧ r.c < r.d then
    bif flat then ((ivalOps (box ++ [spanAt r.c r.d]) (spanAt r.a r.b)).outs px ks).map
      (List.map (flat2Of (r.b - r.a) (r.d - r.c)))
    else (rowAt box px ks r.a r.b (ptAt r.c)).bind fun RC => (rowAt box px ks r.a r.b (midAt r.c r.d)).bind
      fun RM => (rowAt box px ks r.a r.b (ptAt r.d)).bind fun RD =>
        ((jet4Ops (box ++ [spanAt r.c r.d]) (spanAt r.a r.b)).outs px ks).bind fun AX =>
          ((jet4Ops (box ++ [spanAt r.a r.b]) (spanAt r.c r.d)).outs py ks).map fun AY =>
            List.zipWith (fun S (A : J4 × J4) => simp2Of (r.b - r.a) (r.d - r.c) S A.1 A.2) (weighL RC RM RD)
              (List.zip AX AY)
  else none

/-- A split tree over a cell: a leaf by the flat (`true`) or the tensor-product rule, or the halves of its midpoint
split in x (`true`) or y. -/
inductive Tree
  | cell (flat : Bool)
  | split (sx : Bool) (lo hi : Tree)

/-- The sums of the leaf enclosures of a tree over r. -/
def treeSum (box : List Ival) (px py : List Instr) (ks : List ℕ) : Rect → Tree → Option (List Ival)
  | r, .cell flat => cell2Bound box px py ks flat r
  | r, .split sx lo hi => (treeSum box px py ks (r.lo sx) lo).bind fun I =>
    (treeSum box px py ks (r.hi sx) hi).map (List.zipWith Ival.add I)

/-- A subtree over `rect` with a claimed enclosure of the integrals of the output slots over it. -/
structure Chunk2 where
  rect : Rect
  tree : Tree
  claim : List Ival

/-- The check of a chunk (one `decide +kernel` theorem each). -/
def Chunk2.check (box : List Ival) (px py : List Instr) (ks : List ℕ) (c : Chunk2) : Bool :=
  match treeSum box px py ks c.rect c.tree with
  | some I => boxSub I c.claim
  | none => false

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

/-- Every chunk of a part is checked. -/
def Part2.Ok (box : List Ival) (px py : List Instr) (ks : List ℕ) (pt : Part2) : Prop :=
  ∀ c ∈ pt.chunks, c.check box px py ks = true

/-! ### Totals -/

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

/-- A mean-value channel's total encloses gauss(P + Σ_j δ_j S_j) from the sums P at the centre box and S of the
derivative program over the box. -/
def mvOk (box cbox : List Ival) (wide : List ℕ) (P S total : List Ival) : Bool :=
  boxSub ((mvSum P S (offsets box cbox wide)).map (gaussT tail2)) total

/-- A one-dimensional mean-value channel: chunks at the centre box, chunks of the derivative program over the box. -/
structure MV1 where
  centre : List Chunk
  deriv : List Chunk
  total : List Ival

/-- The chunks are contiguous over [0, 8] and their claims give `total`. -/
def MV1.chainOk (box cbox : List Ival) (wide ks dks : List ℕ) (ch : MV1) : Bool :=
  match chainSum ks 0 ch.centre, chainSum dks 0 ch.deriv with
  | some P, some S => mvOk box cbox wide P S ch.total
  | _, _ => false

/-- A two-dimensional mean-value channel. -/
structure MV2 where
  centre : Part2
  deriv : Part2
  total : List Ival

/-- The chunks tile the plane in both parts and their claims give `total`. -/
def MV2.chainOk (box cbox : List Ival) (wide : List ℕ) (ch : MV2) : Bool :=
  match ch.centre.sum, ch.deriv.sum with
  | some P, some S => mvOk box cbox wide P S ch.total
  | _, _ => false

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
