/- The soundness statement `compile` (`Core/NetsorTermCompile.lean`) meets (`CompileSound`, the O34 handoff's §3
   shape): each forward row is its op's term's value (`Valued.eval`) at the op's environment (`envOf`), each gradient
   row the sum over its readers of their terms' `vjpInput`. -/
import TensorEngine.Proofs.Core.NetsorLift
import TensorEngine.Proofs.Core.TermEval
import TensorEngine.Proofs.Programs.Stability.Tail

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

namespace Feature

variable (x : Feature)

/-- In units of the effective scale, complete a row with prescribed projection `v`, leaving
    all perpendicular coordinates free. -/
def row (a : ℕ → ℝ) (v : ℝ) (j : ℕ) : ℝ :=
  a j + (v - ∑ k ∈ Finset.range x.dim, x.value k * a k) /
    (∑ k ∈ Finset.range x.dim, x.value k ^ 2) * x.value j

theorem project (a : ℕ → ℝ) (v : ℝ) :
    ∑ j ∈ Finset.range x.dim, x.value j * x.row a v j = v := by
  let t := ∑ k ∈ Finset.range x.dim, x.value k * a k
  let e := ∑ k ∈ Finset.range x.dim, x.value k ^ 2
  have he : e ≠ 0 := x.nonzero
  have h (j : ℕ) : x.value j * x.row a v j =
      x.value j * a j + (v - t) / e * x.value j ^ 2 := by
    unfold row t e
    ring
  simp_rw [h]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  change t + (v - t) / e * e = v
  rw [div_mul_cancel₀ _ he]
  ring

/-- This covers every actual table row, not just rank-one tables. -/
theorem reconstruct (a : ℕ → ℝ) :
    x.row a (∑ j ∈ Finset.range x.dim, x.value j * a j) = a := by
  funext j
  simp [row]

theorem lookup (a : ℕ → ℝ) (d i : ℕ) (hi : i < d) :
    ∑ j ∈ Finset.range d, (if j = i then (1 : ℝ) else 0) * a j = a i := by
  simp [ite_mul, hi]

open MeasureTheory ProbabilityTheory

/-- Conditional on the fixed feature, each independent Gaussian row contributes one Gaussian
    with scale the feature norm, absorbed into the input layer's base constant. -/
theorem gaussian :
    (Measure.pi fun _ : Fin x.dim => gaussianReal 0 1).map (fun a => ∑ j : Fin x.dim, a j * x.value j) =
      (gaussianReal 0 1).map (fun z => Real.sqrt (∑ j ∈ Finset.range x.dim, x.value j ^ 2) * z) := by
  have hp : 0 ≤ ∑ j ∈ Finset.range x.dim, x.value j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [Programs.Stab.map_sum_gaussian (fun j : Fin x.dim => x.value j),
    Fin.sum_univ_eq_sum_range (fun j => x.value j ^ 2), gaussianReal_map_const_mul, mul_zero]
  congr 1
  ext
  simp [Real.sq_sqrt hp, max_eq_left hp]

end Feature

/-! ### The soundness statement -/

section Statement

open TensorEngine.Programs
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor)

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- The program's model at point `y`: base constants moved by `gaugeGain` (each parameter's gauge from x* to `y`). -/
def modelAt (n : ℕ) : Model := μ.scaleκ (gaugeGain c p y n)

/-- Op `g`'s term labels' roles at the program's width. -/
def axAt (g : GOp) (t : Valued) : Nat → Option Ax := axOf c g ((widthAxis c).getD "") t

/-- The first label of `ls` with role `r` (0 if none). -/
def labelWith (ax : Nat → Option Ax) (r : Ax) (ls : List Nat) : Nat := (ls.find? (ax · == some r)).getD 0

/-- The coordinate of role `r` among coordinates `xs` of labels `ls` (0 if none). -/
def coordWith (ax : Nat → Option Ax) (r : Ax) (ls xs : List Nat) : Nat :=
  (((ls.zip xs).find? (ax ·.1 == some r)).map (·.2)).getD 0

/-- Op `g`'s output has a fixed label: it is the readout, its output over the readout's coordinates. -/
def rootFixed (g : GOp) (t : Valued) : Bool := (t.labelsOf t.term.root).any (axAt c g t · == some Ax.fixed)

/-- The exponent at point `y` of parameter `q`'s init scale, 0 where it has none. -/
def sigmaAt (q : String) : ℝ := match varOf c "sigma" q with
  | some s => y s
  | none => 0

/-- The exponent at point `y` of op `g`'s factor: its fixed part and its multiplier's value. -/
def factorAt (g : GOp) : ℝ := fixedFactor c g + match g.factor, varOf c "alpha" g.out with
  | some none, some a => y a
  | _, _ => 0

/-- The op's only external input direction. -/
def featureOf (g : GOp) : Feature := μ.feature ((source c g).getD "")

/-- The compiler's op interfaces, read back exclusively from the checked program.
    Finite families are expressions in the program, not additional width rows. -/
def wires (bw : Bool) : Wires :=
  match passes (Entries.lookup p) c ((widthAxis c).getD "") with
  | .ok (f, b) => if bw then b else f.fw
  | .error _ => []

/-- A fixed wire reads coordinate r; its expression is constant over the width. -/
def bandValue (es : Array Expr) (r : Nat) : ℝ :=
  coord (p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0))) 0

def bandAt (u : String) (bw : Bool) (r : Nat) : ℝ :=
  match (wires c p bw).lookup u with
  | some (.band es) => (if bw then (n : ℝ) else 1) * bandValue c p μ y W es r
  | _ => 0

/-- A band of rows' wire at band coordinate r and width coordinate i. -/
def rowsValue (es : Array Expr) (r i : Nat) : ℝ :=
  if h : i < n then p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) ⟨i, h⟩ else 0

def rowsAt (u : String) (bw : Bool) (r i : Nat) : ℝ :=
  match (wires c p bw).lookup u with
  | some (.rows es) => rowsValue c p μ y W es r i
  | _ => 0

/-- Block r of parameter q's band of square matrices, `0` off the program's block. -/
def Prog.blockAt (q : String) (r i j : Nat) : ℝ :=
  if h : i < n ∧ j < n ∧ p.mats.idxOf q + r < p.matrices μ ∧ p.mats[p.mats.idxOf q + r]? = some q then
    W (⟨p.mats.idxOf q + r, h.2.2.1⟩, ⟨i, h.1⟩, ⟨j, h.2.1⟩) else 0

/-- A band's block entry from its non-unit labels' (role, coordinate) pairs: band coordinate, then the two widths in
    order. -/
def Prog.blockOf (q : String) : List (Option Ax × Nat) → ℝ
  | [(some .band, r), (some .width, i), (some .width, j)]
  | [(some .width, i), (some .band, r), (some .width, j)]
  | [(some .width, i), (some .width, j), (some .band, r)] => p.blockAt μ W q r i j
  | _ => 0

/-- Gaussian row or column r of q's block of initial vectors. -/
def Prog.column (q : String) (r : Nat) (i : Fin n) : ℝ :=
  if p.vecs[p.vecs.idxOf q + r]? = some q then
    coord (p.exec p.zeroVec μ W i) (p.vecs.idxOf q + r)
  else 0

/-- Op `g`'s parameter at coordinates `xs` of labels `ls`: its base constant times n^σ times its start (`law`): one for
    a constant, the program's draw for a Gaussian (a vector, a square matrix (fan-out, fan-in), an input layer's
    table with given projection, the readout's rows, a band's block of square matrices), zero otherwise. -/
def paramAt (g : GOp) (t : Valued) (ls xs : List Nat) : ℝ :=
  -- no parameter: `compile` refuses a parameter leaf without one (`Ctx.param`)
  let q := g.param.getD ""
  let w := μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q
  let ax := axAt c g t
  match Protocol.str g.fields "law" "-", ((ls.zip xs).filter (ax ·.1 != some Ax.unit)).map fun (l, x) => (ax l, x) with
  | "const", _ => w
  | "gaussian", [x₁, x₂, x₃] => w * p.blockOf μ W q [x₁, x₂, x₃]
  | "gaussian", [(some Ax.width, i)] => w * coord (p.vector p.zeroVec μ W q) i
  | "gaussian", [(some Ax.width, i), (some Ax.fixed, j)] =>
    w * (featureOf c μ g).row (μ.table q i) (coord (p.vector p.zeroVec μ W q) i) j
  | "gaussian", [(some Ax.band, r), (some Ax.width, i)]
  | "gaussian", [(some Ax.width, i), (some Ax.band, r)] => w * coord (p.column μ W q r) i
  | "gaussian", [(some Ax.width, i), (some Ax.width, j)] =>
    w * if h : i < n ∧ j < n then p.square μ W q ⟨i, h.1⟩ ⟨j, h.2⟩ else 0
  | "gaussian", [(some Ax.fixed, r), (some Ax.width, j)] =>
    w * if h : r < μ.dOut ∧ j < n then p.readRows p.zeroVec μ W ⟨r, h.1⟩ ⟨j, h.2⟩ else 0
  -- `zero`, or a shape or law `compile` refuses (`leafParam`, `einRow`, `einSel`: "outside the program", "not square")
  | _, _ => 0

/-- The labels of the node reading op input `k`. -/
def inLabels (t : Valued) (k : Nat) : List Nat :=
  ((List.range t.term.nodes.size).findSome? fun m => match t.nd m with
    | .input j ls => if j = k then some ls else none
    | _ => none).getD []

/-- Op `g`'s environment at point `y`, width `n` and draw `W`: a width label has extent n, a batch or position label one
    (one example at one position), a scalar family its declared count, a fixed label the readout's outputs on the readout and the feature dimension elsewhere; an input is its row at `y`
    or the actual fixed feature at the contracted coordinate, a parameter
    `paramAt`, a factor n^`factorAt`. -/
def envOf (g : GOp) (t : Valued) : Env ℝ where
  ext l := match axAt c g t l with
    | some Ax.width => n
    | some Ax.band => countOf t l
    | some Ax.fixed => if rootFixed c g t then μ.dOut else (featureOf c μ g).dim
    | _ => 1
  input k xs := match g.ins[k]? with
    | some u => if produced c u then
        match (wires c p false).lookup u with
        | some (.band es) => bandValue c p μ y W es (coordWith (axAt c g t) Ax.band (inLabels t k) xs)
        | some (.rows es) => rowsValue c p μ y W es (coordWith (axAt c g t) Ax.band (inLabels t k) xs)
            (coordWith (axAt c g t) Ax.width (inLabels t k) xs)
        | _ => coord (p.val p.zeroVec (modelAt c p μ y n) W u false) (coordWith (axAt c g t) Ax.width (inLabels t k) xs)
      else (μ.feature u).value (coordWith (axAt c g t) Ax.fixed (inLabels t k) xs)
    | none => 0     -- `Ctx.node` refuses ("no input k")
  leaf m xs := match t.val m with
    | .param => paramAt c p μ y W g t (t.labelsOf m) xs
    | .factor => (n : ℝ) ^ factorAt c y g
    | _ => 0        -- a literal is no environment leaf; `Ctx.node` refuses a buffer ("a buffer leaf")
  draw _ _ := 0     -- `Ctx.node` refuses a draw node ("a node outside the program")

/-- Put every width label at `i`, all other labels at zero. The root reads only its own labels. -/
def outCoord (g : GOp) (t : Valued) (i : ℕ) : Coord :=
  fun l => if axAt c g t l = some Ax.width then i else 0

/-- Put every readout-role label at `r`, all other labels at zero. An absent role moves no label. -/
def fixedAt (g : GOp) (t : Valued) (r : ℕ) : Coord :=
  fun l => if axAt c g t l = some Ax.fixed then r else 0

/-- The readout op's outputs: its term's value at each readout coordinate. -/
def yOf (g : GOp) (t : Valued) (r : Fin μ.dOut) : ℝ := t.eval (envOf c p μ y W g t) (fixedAt c g t r)

/-- The readout bias op's environment: its input the readout's outputs `yo`, its parameter leaf the bias's value
    (`Prog.biasAt`), each at its fixed label's coordinate. -/
def biasEnv (g : GOp) (t : Valued) (yo : Fin μ.dOut → ℝ) : Env ℝ :=
  { envOf c p μ y W g t with
    input := fun _ xs => coord yo (coordWith (axAt c g t) Ax.fixed (t.labelsOf t.term.root) xs)
    leaf := fun m xs => coord (p.biasAt (modelAt c p μ y n) W) (coordWith (axAt c g t) Ax.fixed (t.labelsOf m) xs) }

/-- The cotangent at op `g`'s output: its gradient row, or on the readout n^-ρ times the loss gradient at its
    outputs. -/
def dyOf (g : GOp) (t : Valued) (ρ : ℚ) : Tensor ℝ := fun c' =>
  let ax := axAt c g t
  let ls := t.labelsOf t.term.root
  if rootFixed c g t then (n : ℝ) ^ (-(ρ : ℝ)) * coord (μ.loss (yOf c p μ y W g t)) (c' (labelWith ax Ax.fixed ls))
  else match (wires c p true).lookup g.out with
    | some (.band ds) => n * bandValue c p μ y W ds (c' (labelWith ax Ax.band ls))
    | some (.rows ds) => rowsValue c p μ y W ds (c' (labelWith ax Ax.band ls)) (c' (labelWith ax Ax.width ls))
    | _ => coord (p.val p.zeroVec (modelAt c p μ y n) W g.out true) (c' (labelWith ax Ax.width ls))

/-- Op `g`'s VJP into tensor `u` at width coordinate `i` or finite coordinate `r`: its term's `vjpInput` summed over its inputs that are `u`. -/
def vjpOf (g : GOp) (u : String) (ρ : ℚ) (i : ℕ) (r : ℕ := 0) : ℝ := match termOf g with
  | none => 0
  | some t => (((List.range g.ins.length).filter (g.ins[·]? == some u)).map fun k =>
      t.vjpInput (envOf c p μ y W g t) (dyOf c p μ y W g t ρ) k
        ((inLabels t k).map fun l => if axAt c g t l = some Ax.width then i else if axAt c g t l = some Ax.band then r else 0)).sum

/-- Exact forward and reverse equations at every coordinate of an intermediate
    fixed tensor. In particular every reader sees its true input, and contributions
    from multiple readers add before the producer's VJP. -/
def BandSound (g : GOp) : Prop :=
  ∃ t o es, termOf g = some t ∧ (wires c p false).lookup g.out = some (.band es) ∧
    oneOf (axAt c g t) .band (t.labelsOf t.term.root) = some o ∧ es.size = countOf t o ∧
    ∀ r < es.size,
      bandAt c p μ y W g.out false r = t.eval (envOf c p μ y W g t) (fun l => if l = o then r else 0) ∧
      bandAt c p μ y W g.out true r = ((c.ops.filter (·.ins.contains g.out)).map fun h =>
        vjpOf c p μ y W h g.out readoutGauge 0 r).sum

/-- The same equations at every coordinate of a band of rows: one width row per band coordinate. -/
def RowsSound (g : GOp) : Prop :=
  ∃ t o w es, termOf g = some t ∧ (wires c p false).lookup g.out = some (.rows es) ∧
    bandRow (axAt c g t) (t.labelsOf t.term.root) = some (o, w) ∧ es.size = countOf t o ∧
    ∀ r < es.size, ∀ i < n,
      rowsAt c p μ y W g.out false r i =
        t.eval (envOf c p μ y W g t) (fun l => if l = o then r else if l = w then i else 0) ∧
      rowsAt c p μ y W g.out true r i = ((c.ops.filter (·.ins.contains g.out)).map fun h =>
        vjpOf c p μ y W h g.out readoutGauge i r).sum

/-- **The width body with its input values held fixed**, at every LP point `y` (x* is `solved c`), width and
    draw, the program run at `modelAt` (its base constants carrying each parameter's gauge move): each forward row is
    its op's term's value at the op's environment at `y`, multi-input ops included; every op is a forward row, a fixed
    family, a band of rows, the
    readout `g₀` (on the μP gauge) or its zero bias, and only the latter two are loss ops; the readout's term is the
    program's readout, and a loss-read bias's term is the readout's outputs plus the bias's value (`Prog.biasAt`);
    each gradient row is the sum over its readers of their terms' VJPs, seeded at the readout by the loss gradient at
    x*'s normalisation. -/
def WidthSound : Prop :=
  ∀ (y : ℕ → ℝ) (n : ℕ), 0 < n → ∀ W : Idx (p.matrices μ) n → ℝ,
    (∀ g ∈ c.ops, ∀ i : Fin n, (p.rows.any fun r => r.tensor == g.out && !r.backward) = true →
      ∃ t, termOf g = some t ∧
        p.val p.zeroVec (modelAt c p μ y n) W g.out false i = t.eval (envOf c p μ y W g t) (outCoord c g t i)) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧ gauge c g₀ q₀ = .ok readoutGauge ∧ (∀ g ∈ c.ops, Guarded g) ∧
      (∀ g ∈ c.ops, g = g₀ ∨ (p.rows.any fun r => r.tensor == g.out && !r.backward) = true ∨
        ZeroBias c p ((widthAxis c).getD "") g g₀ ∨ BandSound c p μ y W g ∨ RowsSound c p μ y W g) ∧
      (∀ g ∈ c.ops, g.loss = true → g = g₀ ∨ ZeroBias c p ((widthAxis c).getD "") g g₀) ∧
      (∃ t₀ u₀, termOf g₀ = some t₀ ∧ g₀.ins = [u₀] ∧ (∀ r, yOf c p μ y W g₀ t₀ r =
        p.readoutAt p.zeroVec (modelAt c p μ y n) W (p.weight c (modelAt c p μ y n) n g₀ q₀) u₀ r) ∧
        ∀ g ∈ c.ops, ZeroBias c p ((widthAxis c).getD "") g g₀ → g.loss = true →
          ∃ t, termOf g = some t ∧ ∀ r : Fin μ.dOut, t.eval (biasEnv c p μ y W g t (yOf c p μ y W g₀ t₀))
            (fixedAt c g t r) = yOf c p μ y W g₀ t₀ r + p.biasAt (modelAt c p μ y n) W r) ∧
      ∀ u, (p.rows.any fun r => r.tensor == u && r.backward) = true → produced c u = true ∧ ∀ i : Fin n,
        p.val p.zeroVec (modelAt c p μ y n) W u true i = ((c.ops.filter (·.ins.contains u)).map fun g =>
          vjpOf c p μ y W g u (gaugeAt c g₀ q₀) i).sum

end Statement

end TensorEngine.Core.Netsor
