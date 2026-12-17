/- What `compileTerm` (`Core/NetsorTermCompile.lean`) produces: a well-formed program (`compileTerm_wf`,
   `compileTerm_good`) that its own check reads back (`compileTerm_spec`), and the soundness statement it is to meet
   (`CompileTermSound`, the O34 handoff's §3 shape): each forward row is its op's term's value (`Valued.eval`) at the
   op's environment (`envOf`), each gradient row the sum over its readers of their terms' `vjpInput`. -/
import TensorEngine.Core.NetsorTermCompile
import TensorEngine.Proofs.Core.NetsorLift
import TensorEngine.Proofs.Core.TermEval

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

theorem Expr.within_below {gb vb : Nat} {sd : Bool} : ∀ {e : Expr}, e.within gb vb sd = true → e.Below gb vb sd
  | .g _, h | .mom _, h | .v _, h => by simpa [Expr.within, Expr.Below] using h
  | .c _, _ | .lit _, _ => trivial
  | .seed, h => h
  | .act _ e, h | .map _ e, h => Expr.within_below (e := e) h
  | .vjp _ a b, h | .add a b, h | .mul a b, h => by
    simp only [Expr.within, Bool.and_eq_true] at h
    exact ⟨Expr.within_below h.1, Expr.within_below h.2⟩

/-- `Prog.wf` decides `Prog.Wf`. -/
theorem Prog.wf_sound {p : Prog} (h : p.wf = true) : p.Wf := by
  simp only [Prog.wf, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨hf, hi⟩, hr⟩, hrows⟩ := h
  refine ⟨hf, fun k hk => ⟨p.instrs[k], List.getElem?_eq_getElem hk, ?_⟩, Expr.within_below hr,
    fun r hm => Expr.within_below (hrows r hm)⟩
  have := hi (p.instrs[k], k) (List.mem_zipIdx_iff_getElem?.2 (by simp [hk]))
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at this
  refine ⟨Expr.within_below this.1, fun hm => ?_⟩
  rcases this.2 with h | h
  · simp [hm] at h
  · exact h

/-- What a compiled program passed: the initial checks, well-formedness, and its own check (the passes read back from
    it alone give its rows, readout and base constant). -/
theorem compileTerm_spec {c : Cert} {p : Prog} (hc : compileTerm c = .ok p) :
    p.wf = true ∧ (c.ops.map (·.out)).Nodup ∧ sharedParam c = false ∧ ∃ D f bw, widthDim c = some D ∧
      passes (Entries.lookup p) c D = .ok (f, bw) ∧ termRows f bw = p.rows ∧
      (f.readout.any fun (_, _, k, e) => k == p.scale && decide (e = p.readout)) = true := by
  unfold compileTerm at hc
  simp only [bind, Except.bind, pure, Except.pure] at hc
  split at hc <;> try contradiction
  split at hc <;> try contradiction
  rename_i hnd
  split at hc <;> try contradiction
  rename_i hsh
  split at hc <;> try contradiction
  split at hc <;> try contradiction
  rename_i D hD
  split at hc <;> try contradiction
  split at hc <;> try contradiction
  split at hc <;> try contradiction
  rename_i hck
  split at hc <;> try contradiction
  rename_i hwf
  cases hc
  refine ⟨by simpa using hwf, by simpa using hnd, by simpa using hsh, D, ?_⟩
  unfold checks at hck
  split at hck
  · rename_i f bw hp
    simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true, decide_eq_true_eq] at hck
    exact ⟨f, bw, hD, hp, hck.1, hck.2⟩
  · simp at hck

theorem compileTerm_wf {c : Cert} {p : Prog} (hc : compileTerm c = .ok p) : p.Wf :=
  Prog.wf_sound (compileTerm_spec hc).1

/-- A plain compiled program is `Good`: the master theorem's tape (`Prog.denote`) applies. -/
theorem compileTerm_good {c : Cert} {p : Prog} (hc : compileTerm c = .ok p) (hpl : p.plain = true) : p.Good :=
  (compileTerm_wf hc).good hpl

/-! ### The soundness statement -/

section Statement

open TensorEngine.Programs
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor)

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- The program's model at point `y`: base constants moved by `gaugeGain` (each parameter's gauge from x* to `y`). -/
def modelAt (n : ℕ) : Model := μ.scaleκ (gaugeGain c p y n)

/-- Op `g`'s term labels' roles at the program's width. -/
def axAt (g : GOp) (t : Valued) : Nat → Option Ax := axOf c g ((widthDim c).getD "") t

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

/-- Op `g`'s parameter at coordinates `xs` of labels `ls`: its base constant times n^σ times its start (`law`): one for
    a constant, the program's draw for a Gaussian (a vector, a square matrix (fan-out, fan-in), an input layer's
    selected column, the readout's rows), zero otherwise. -/
def paramAt (g : GOp) (t : Valued) (ls xs : List Nat) : ℝ :=
  let q := g.param.getD ""
  let w := μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q
  let ax := axAt c g t
  match Protocol.str g.fields "law" "-", ((ls.zip xs).filter (ax ·.1 != some Ax.unit)).map fun (l, x) => (ax l, x) with
  | "const", _ => w
  | "gaussian", [(some Ax.width, i)] | "gaussian", [(some Ax.width, i), (some Ax.fixed, _)] => w * coord (p.vector μ W q) i
  | "gaussian", [(some Ax.width, i), (some Ax.width, j)] =>
    w * if h : i < n ∧ j < n then p.square μ W q ⟨i, h.1⟩ ⟨j, h.2⟩ else 0
  | "gaussian", [(some Ax.fixed, r), (some Ax.width, j)] =>
    w * if h : r < μ.dOut ∧ j < n then p.readRows μ W ⟨r, h.1⟩ ⟨j, h.2⟩ else 0
  | _, _ => 0

/-- The labels of the node reading op input `k`. -/
def inLabels (t : Valued) (k : Nat) : List Nat :=
  ((List.range t.term.nodes.size).findSome? fun m => match t.nd m with
    | .input j ls => if j = k then some ls else none
    | _ => none).getD []

/-- Op `g`'s environment at point `y`, width `n` and draw `W`: a width label has extent n, a batch or position label one
    (one example at one position), a fixed label the readout's outputs on the readout and one elsewhere (a selected
    input reads one column); an input is its row in the program at `y` (the selected input one), a parameter
    `paramAt`, a factor n^`factorAt`. -/
def envOf (g : GOp) (t : Valued) : Env ℝ where
  ext l := match axAt c g t l with
    | some Ax.width => n
    | some Ax.fixed => if rootFixed c g t then μ.dOut else 1
    | _ => 1
  input k xs := match g.ins[k]? with
    | some u => if produced c u then
        coord (p.val (modelAt c p μ y n) W u false) (coordWith (axAt c g t) Ax.width (inLabels t k) xs) else 1
    | none => 0
  leaf m xs := match t.val m with
    | .param => paramAt c p μ y W g t (t.labelsOf m) xs
    | .factor => (n : ℝ) ^ factorAt c y g
    | _ => 0
  draw _ _ := 0

/-- Op `g`'s output coordinate `i`: its root's width label at `i`, the rest at 0. -/
def outCoord (g : GOp) (t : Valued) (i : ℕ) : Coord :=
  fun l => if l = labelWith (axAt c g t) Ax.width (t.labelsOf t.term.root) then i else 0

/-- The readout op's outputs: its term's value at each readout coordinate. -/
def yOf (g : GOp) (t : Valued) (r : Fin μ.dOut) : ℝ :=
  t.eval (envOf c p μ y W g t) fun l => if l = labelWith (axAt c g t) Ax.fixed (t.labelsOf t.term.root) then r else 0

/-- The cotangent at op `g`'s output: its gradient row, or on the readout n^-ρ times the loss gradient at its
    outputs. -/
def dyOf (g : GOp) (t : Valued) (ρ : ℚ) : Tensor ℝ := fun c' =>
  let ax := axAt c g t
  let ls := t.labelsOf t.term.root
  if rootFixed c g t then (n : ℝ) ^ (-(ρ : ℝ)) * coord (μ.loss (yOf c p μ y W g t)) (c' (labelWith ax Ax.fixed ls))
  else coord (p.val (modelAt c p μ y n) W g.out true) (c' (labelWith ax Ax.width ls))

/-- Op `g`'s VJP into tensor `u` at width coordinate `i`: its term's `vjpInput` summed over its inputs that are `u`. -/
def vjpOf (g : GOp) (u : String) (ρ : ℚ) (i : ℕ) : ℝ := match termOf g with
  | none => 0
  | some t => (((List.range g.ins.length).filter (g.ins[·]? == some u)).map fun k =>
      t.vjpInput (envOf c p μ y W g t) (dyOf c p μ y W g t ρ) k
        ((inLabels t k).map fun l => if axAt c g t l = some Ax.width then i else 0)).sum

/-- **The term compiler's soundness statement** (O34 handoff §3), at every LP point `y` (x* is `solved c`), width and
    draw, the program run at `modelAt` (its base constants carrying each parameter's gauge move): each forward row is
    its op's term's value at the op's environment at `y`, multi-input ops included; every op is a forward row, the
    readout `g₀` or its zero bias, and only the latter two are loss ops; the readout's term is the program's readout;
    each gradient row is the sum over its readers of their terms' VJPs, seeded at the readout by the loss gradient at
    x*'s normalisation. -/
def CompileTermSound : Prop :=
  ∀ (μ : Model) (y : ℕ → ℝ) (n : ℕ), 0 < n → ∀ W : Idx (p.matrices μ) n → ℝ,
    (∀ g ∈ c.ops, ∀ i : Fin n, (p.rows.any fun r => r.tensor == g.out && !r.backward) = true →
      ∃ t, termOf g = some t ∧
        p.val (modelAt c p μ y n) W g.out false i = t.eval (envOf c p μ y W g t) (outCoord c g t i)) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧ (∀ g ∈ c.ops, Guarded g) ∧
      (∀ g ∈ c.ops, g = g₀ ∨ (p.rows.any fun r => r.tensor == g.out && !r.backward) = true ∨ ZeroBias g g₀) ∧
      (∀ g ∈ c.ops, g.loss = true → g = g₀ ∨ ZeroBias g g₀) ∧
      (∃ t₀ u₀, termOf g₀ = some t₀ ∧ g₀.ins = [u₀] ∧ ∀ r, yOf c p μ y W g₀ t₀ r =
        p.readoutAt (modelAt c p μ y n) W (p.weight c (modelAt c p μ y n) n g₀ q₀) u₀ r) ∧
      ∀ u, (p.rows.any fun r => r.tensor == u && r.backward) = true → ∀ i : Fin n,
        p.val (modelAt c p μ y n) W u true i = ((c.ops.filter (·.ins.contains u)).map fun g =>
          vjpOf c p μ y W g u (gaugeAt c g₀ q₀) i).sum

end Statement

end TensorEngine.Core.Netsor
