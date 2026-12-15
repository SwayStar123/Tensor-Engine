/- The end-to-end statement every engine lemma composes into (`docs/research/end_to_end.md` maps its obligations):
   a certificate the verified checker accepts gives, in the width limit, a stable, maximal-update network, and no
   competitor parametrization of it does better on a certified coefficient. Its proof is the one deliberate `sorry`:
   a lemma that does not plug into it is misstated. Not a default target; not credited.

   New definitions (none existed): `atPoint`, `Premise.holds`, `ms`, `Theta1`, `Tight`, `owns`, `ownStep`,
   `lrShift`, `Stable`, `Competitor`, `Scope`. The rest is the checker (`Core/Chain.lean`), the NETSOR compiler
   (`Core/Netsor.lean`), its semantics (`Proofs/Core/NetsorSound.lean`, `NetsorTrain.lean`) and the master theorem's
   convergence (`Programs/Rate/CvI.lean`). -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Core.NetsorLimit
import TensorEngine.Proofs.Core.NetsorTrain

open MeasureTheory Filter Topology TensorEngine.Programs TensorEngine.Rate
open scoped ENNReal

noncomputable section

namespace TensorEngine.EndToEnd

open TensorEngine.Rules TensorEngine.Core TensorEngine.Core.Cert TensorEngine.Core.Netsor

/-! ### What is certified -/

/-- Every coefficient of the derivation's one solve is certified in the strict check (no what-if, no prior solve). -/
def Accepted (c : Cert) : Prop :=
  c.whatIf = [] ∧ ∀ k < c.lp.steps.length, verdict c (errors c) (unmet c) (pinWhy [] c) k = none

/-- The same bound graph at exponent point `y`. -/
def atPoint (c : Cert) (y : List ℚ) : Cert := { c with lp := { c.lp with point := y } }

/-- The premises the certified coefficients rest on (`Chain.report`'s). -/
def premises (c : Cert) : List String := solvePremises c (replays c)

/-- A stated premise's meaning on the executed network: trusted, and `False` for every premise today (none has a Lean
    meaning), so only premise-free derivations are covered; each meaning the premises calculus adds strengthens the
    statement. -/
def Premise.holds (_ : String) : Prop := False

/-! ### Scales in the width limit -/

/-- The mean square of a width vector. -/
def ms {n : ℕ} (v : Fin n → ℝ) : ℝ := (∑ i, v i ^ 2) / n

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- Θ(1): `X` converges at rate ideal `I` under `law` to a positive limit. -/
def Theta1 (I : (ℕ → ℝ≥0∞) → Prop) (law : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∃ L, 0 < L ∧ CvI I law X L

/-- O(1): `|X|` is tight under `law`. -/
def Tight (law : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∃ C, Tendsto (fun n => law n {ω | C < |X n ω|}) atTop (𝓝 0)

/-! ### The executed network and its first step -/

/-- Draw block `m` holds parameter `q`: its square matrix, its initial vector, or a readout row. -/
def owns (p : Prog) (q : String) (m : ℕ) : Bool :=
  p.mats.idxOf? q == some m || (p.vecs.idxOf? q).any (p.mats.length + · == m) ||
    (p.params[p.scale]? == some q && decide (p.mats.length + p.vecs.length ≤ m))

/-- The draw with only `q`'s blocks taken from `W'`: `q`'s own step, everything else at `W`. -/
def ownStep {M n : ℕ} (p : Prog) (q : String) (W W' : Idx M n → ℝ) : Idx M n → ℝ :=
  fun x => if owns p q x.1 then W' x else W x

/-- Base learning rate `q` times n^(s q). -/
def lrShift (μ : Model) (n : ℕ) (s : ℕ → ℚ) : Model := { μ with η := fun q => μ.η q * (n : ℝ) ^ (s q : ℝ) }

/-- Stability of the run with learning rates shifted by `s` from draw map `D` (one example, one SGD step): every
    compiled row at init and after the step, and every readout output, is O(1). -/
def Stable (p : Prog) (μ : Model) (s : ℕ → ℚ) (D : ∀ n, (Idx (p.matrices μ) n → ℝ) → Idx (p.matrices μ) n → ℝ) :
    Prop :=
  ∀ t ≤ 1,
    (∀ r ∈ p.rows, Tight (matsLaw (p.matrices μ)) fun n W =>
      ms (p.ev (lrShift μ n s) (p.sgd (lrShift μ n s) (D n W) t) r.expr)) ∧
    ∀ i : Fin μ.dOut, Tight (matsLaw (p.matrices μ)) fun n W =>
      p.out (lrShift μ n s) (p.sgd (lrShift μ n s) (D n W) t) i

/-- A competitor parametrization of the compiled network: each draw block's init scale times n^(a m), each base
    learning rate times n^(s q). The exponents it realises (`realises`): sigma moved by its block's `a`, alpha kept,
    and mu the measured entry exponent of its parameter's effective step (`sgdOp`'s reading: mu + factor is that
    exponent). -/
structure Competitor where
  a : ℕ → ℚ
  s : ℕ → ℚ

def Competitor.draw (k : Competitor) (M n : ℕ) (W : Idx M n → ℝ) : Idx M n → ℝ :=
  scaleDraw (fun m => (n : ℝ) ^ (k.a m : ℝ)) W

/-- Competitor `k` realises point `y` on the free variables: `y` is `x*` with sigma moved by `a`, alpha kept, and each
    mu the exponent at which its parameter's effective step (κ n^gauge times its draw step) is Θ(1) in mean square. -/
def Competitor.realises (k : Competitor) (c : Cert) (p : Prog) (μ : Model) (I : (ℕ → ℝ≥0∞) → Prop)
    (y : List ℚ) : Prop :=
  ∀ i kind q, c.vars[i]? = some (kind, q) →
    (kind = "alpha" → y.getD i 0 = c.lp.at i) ∧
    (kind = "sigma" → ∃ m, owns p q m ∧ y.getD i 0 = c.lp.at i + k.a m) ∧
    (kind = "mu" → ∃ g ∈ c.ops, g.param = some q ∧ ∀ m, owns p q m →
      Theta1 I (matsLaw (p.matrices μ)) fun n W =>
        (∑ x : Idx (p.matrices μ) n, if x.1.val = m then (μ.κ (p.params.idxOf q) * (n : ℝ) ^ ((gaugeAt c g q : ℚ) : ℝ) *
          (p.sgd (lrShift μ n k.s) (k.draw _ n W) 1 x - k.draw _ n W x)) ^ 2 else 0) /
          ((n : ℝ) ^ (2 * ((y.getD i 0 + (factor c g).toOption.getD 0 : ℚ) : ℝ)) * n * n))

/-! ### Scope: width first -/

/-- What the statement covers today, each a hypothesis an extension discharges (`docs/research/end_to_end.md`). -/
structure Scope (c : Cert) : Prop where
  /-- One scaling axis, at rate one: batch, duration, heads and experts are not on the ray (the SDE calculus, lead 47;
      `Proofs/AdamSde`, `BatchLimit`; `AttentionHeads`, lead 37). -/
  ray : c.weights = [(c.axis, 1)]
  /-- No repeated block: Θ(1/L) per residual block is not exercised (the joint width–depth limit, lead 45;
      `Proofs/DepthRay`). -/
  depth : c.streams = []
  /-- Plain SGD: every trained parameter's descriptor (the optimizer calculus's semantics for the others). -/
  plain : ∀ g ∈ c.ops, ∀ q, g.param = some q → c.xfOf q = some .plain
  /-- The graph lies in NETSOR's class at some exponent point (the O34 compiler's reach extends it). -/
  compiles : ∃ y p, compile (atPoint c y) = .ok p ∧ trainCheck (atPoint c y) p = .ok ()

/-! ### The statement -/

/-- **End to end, width first.** A certificate the checker accepts (every coefficient, strict) of a graph in scope,
    with every premise its coefficients rest on holding (`Premise.holds`), compiles at its own point
    `x*` to a NETSOR⊤+ program `p` on which SGD is the derived step (`trainCheck`), and for every model with nonzero
    base constants and learning rates and a proved loss law, at every rate ideal:
    (1) every compiled row (each tensor's forward value and gradient) is Θ(1) at init and every readout output O(1);
    (2) each parameter's own first step moves its op's output row by Θ(1), and the readout's moves some output by a
        nonzero limit;
    (3) the run is stable, and no stable competitor realising a point that agrees with `x*` on the pins and on the
        earlier targets of a certified coefficient has a larger value of that coefficient.
-/
theorem end_to_end (c₀ : Cert) (hacc : Accepted (ready c₀)) (hscope : Scope (ready c₀))
    (hprem : ∀ s ∈ premises (ready c₀), Premise.holds s) :
    let c := ready c₀
    ∃ p, compile c = .ok p ∧ trainCheck c p = .ok () ∧
      ∀ (μ : Model), μ.Proved c → (∀ q < p.params.length, μ.κ q ≠ 0 ∧ μ.η q ≠ 0) →
      ∀ {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}, RateIdeal I s →
      let law := matsLaw (p.matrices μ)
      -- (1) stable at init
      ((∀ r ∈ p.rows, Theta1 I law fun n W => ms (p.ev μ W r.expr)) ∧
        ∀ r : Fin μ.dOut, Tight law fun n W => p.out μ W r) ∧
      -- (2) maximal update
      (∀ g ∈ c.ops, ∀ q, g.param = some q →
        ((p.rows.any fun r => r.tensor == g.out && !r.backward) →
          Theta1 I law fun n W => ms fun i =>
            p.val μ (ownStep p q W (p.sgd μ W 1)) g.out false i - p.val μ W g.out false i) ∧
        (readoutOf c g q → ∃ r : Fin μ.dOut, ∃ L ≠ 0,
          CvI I law (fun n W => p.out μ (ownStep p q W (p.sgd μ W 1)) r - p.out μ W r) L)) ∧
      -- (3) maximal: stable, and no stable competitor beats a certified coefficient
      Stable p μ (fun _ => 0) (fun _ W => W) ∧
      ∀ (k : Competitor) (y : List ℚ),
        Stable p μ k.s (fun n => k.draw _ n) →
        k.realises c p μ I y →
        ∀ j (st : Solver.Step), c.lp.steps[j]? = some st →
          let lp := sub c (masked c.lp.rows (errors c)) j
          (∀ i ∈ lp.pins ++ lp.order.take (lp.order.idxOf st.target), y.getD i 0 = c.lp.at i) →
          y.getD st.target 0 ≤ c.lp.at st.target := by
  sorry

end TensorEngine.EndToEnd
