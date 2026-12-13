/- `compile`'s soundness: the denoted program's rows are the bound graph's init forward and backward passes as `Ops`
   executes them at x*. Every compiled tensor's row solves its op's equation, each weight scaled by its base constant
   times n^(its gauge at x*), and every gradient row (scaled by n^-ρ, ρ the readout's gauge) is the sum of its
   consumers' VJPs, seeded by the loss gradient ℓ' at the readout. The weights are the program's draw: a square matrix
   its block, an input layer's selected column, a drawn bias and the readout's rows its initial vectors. These
   equations determine the pass op by op, so the rows are the executed model's. -/
import TensorEngine.Proofs.Core.NetsorDenote

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

variable (c : Cert) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- The executed rows at the horizon. -/
def Prog.exec (i : Fin n) : Fin (p.denote μ).K → ℝ := (p.denote μ).rows (p.denote μ).K n W i

/-- The executed moments at the horizon. -/
def Prog.moments (b : Fin ((p.denote μ).K + 1)) : ℝ := (p.denote μ).moment (p.denote μ).K b n W

/-- Tensor `t`'s compiled value at coordinate `i` (its gradient's if `bw`), `0` if it has no row. -/
def Prog.val (t : String) (bw : Bool) (i : Fin n) : ℝ :=
  match p.rows.find? fun r => r.tensor == t && r.backward == bw with
  | some r => p.rowMap μ r.expr (p.moments μ W) (p.exec μ W i)
  | none => 0

/-- Parameter `q`'s square matrix: its block of the draw. -/
def Prog.square (q : String) (i j : Fin n) : ℝ :=
  if h : p.mats.idxOf q < p.matrices μ then W (⟨p.mats.idxOf q, h⟩, i, j) else 0

/-- Parameter `q`'s initial vector: an input layer's selected column or a drawn bias. -/
def Prog.vector (q : String) (i : Fin n) : ℝ := coord (p.exec μ W i) (p.vecs.idxOf q)

/-- The readout's rows. -/
def Prog.readRows (r : Fin μ.dOut) (i : Fin n) : ℝ := coord (p.exec μ W i) (p.vecs.length + r)

/-- The exponent at x* of op `g`'s weight scale (`gauge`), 0 where it is undefined. -/
def gaugeAt (g : GOp) (q : String) : ℚ := (gauge c g q).toOption.getD 0

/-- Op `g`'s weight scale at width n: its base constant times n^(its gauge). -/
def Prog.weight (n : ℕ) (g : GOp) (q : String) : ℝ := μ.κ (p.params.idxOf q) * (n : ℝ) ^ ((gaugeAt c g q : ℚ) : ℝ)

/-- The kind of op `g` and its size exponent `key` (`size`), `-1` where it is undefined. -/
def kindOf (g : GOp) : String := Protocol.str g.fields "kind" ""
def sizeAt (g : GOp) (key : String) : ℚ := (size c g key).toOption.getD (-1)

/-- The readout `g` (parameter `q`) reading `t`: its outputs y = `Ops.linear` of its rows. -/
def Prog.readoutAt (g : GOp) (q t : String) : Fin μ.dOut → ℝ :=
  Ops.linear (p.weight c μ n g q) (p.readRows μ W) (p.val μ W t false)

/-- Op `g`'s forward equation at coordinate `i`, its one input `t` and parameter `q`. -/
def Prog.Forward (g : GOp) (t q : String) (i : Fin n) : Prop :=
  match kindOf g with
  | "act" => ∀ k, Kernel.ofName (Protocol.str g.fields "fn" "") = some k →
    p.val μ W g.out false i = k.fn (p.val μ W t false i)
  | "bias" => p.val μ W g.out false i = Ops.biasAdd (p.val μ W t false i)
      (if (varOf c "sigma" q).isSome then p.weight c μ n g q * p.vector μ W q i else 0)
  | "linear" =>
    if sizeAt c g "pin" = 0 then p.val μ W g.out false i = p.weight c μ n g q * p.vector μ W q i
    else p.val μ W g.out false i = Ops.linear (p.weight c μ n g q) (p.square μ W q) (p.val μ W t false) i
  | _ => False

/-- Op `g`'s VJP into its input `t`'s gradient row at coordinate `i` (that row times n^-ρ, ρ the readout's gauge
    `rho`); the readout's is its rows' transposed product with the loss gradient at its outputs. -/
def Prog.vjp (rho : ℚ) (g : GOp) (t q : String) (i : Fin n) : ℝ :=
  match kindOf g with
  | "act" => match Kernel.ofName (Protocol.str g.fields "fn" "") with
    | some k => k.vjp (p.val μ W g.out true i) (p.val μ W t false i)
    | none => 0
  | "bias" => p.val μ W g.out true i
  | "linear" =>
    if sizeAt c g "pout" = 0 then
      (n : ℝ) ^ (-(rho : ℝ)) * Ops.linearT (p.weight c μ n g q) (p.readRows μ W) (μ.loss (p.readoutAt c μ W g q t)) i
    else Ops.linearT (p.weight c μ n g q) (p.square μ W q) (p.val μ W g.out true) i
  | _ => 0

/-- The readout of a compiled program: its op and parameter. -/
def readoutOf (g : GOp) (q : String) : Prop :=
  g ∈ c.ops ∧ kindOf g = "linear" ∧ g.param = some q ∧ sizeAt c g "pin" = 1 ∧ sizeAt c g "pout" = 0

/-- **`compile` is sound**: at every width and draw, each forward row solves its op's `Ops` equation and each
    gradient row is the sum of its consumers' VJPs, seeded at the readout. -/
theorem compile_sound (hc : compile c = .ok p) :
    (∀ g ∈ c.ops, ∀ t q, g.ins = [t] → (g.param = some q ∨ g.param = none) →
      (p.rows.any fun r => r.tensor == g.out && !r.backward) → ∀ i, p.Forward c μ W g t q i) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧ ∀ t, (p.rows.any fun r => r.tensor == t && r.backward) → ∀ i,
      p.val μ W t true i = ((c.ops.filter (·.ins.contains t)).map fun g =>
        p.vjp c μ W (gaugeAt c g₀ q₀) g t (g.param.getD "") i).sum := by
  sorry

end TensorEngine.Core.Netsor
