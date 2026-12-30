/- The end-to-end statement every engine lemma composes into (`docs/research/end_to_end.md` maps its obligations):
   a certificate the verified checker accepts compiles, in the width limit, to a stable, maximal-update network whose
   emitted learning rates are the compiled run's, and no competitor parametrization does better on a certified
   coefficient. Its proof is the one deliberate `sorry`: a lemma that does not plug into it is misstated. Not a default
   target, not credited (`tools/formalization_map.py`'s `OPEN_STATEMENTS`).


   Built on the checker (`Core/Chain.lean`), the NETSOR compiler (`Core/Netsor.lean`) and its semantics
   (`Proofs/Core/Netsor{Sound,Train}.lean`); every definition here is new. -/
import TensorEngine.Proofs.Core.NetsorLift
import TensorEngine.Proofs.Core.NetsorTrainKink
import TensorEngine.Proofs.Core.Witness

open MeasureTheory Filter Topology TensorEngine.Programs TensorEngine.Rate
open scoped ENNReal

noncomputable section

namespace TensorEngine.EndToEnd

open TensorEngine.Rules TensorEngine.Core TensorEngine.Core.Cert TensorEngine.Core.Netsor

/-! ### What is certified -/

/-- Every coefficient of the derivation's one solve is certified in the strict check (no what-if, no prior solve). -/
def Accepted (c : Cert) : Prop :=
  c.whatIf = [] ∧ ∀ k < c.lp.steps.length, verdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy [] c) k = none

/-- The premises solve `s`'s steps' reads rest on, the solve's and each row's, before `Chain.report` relabels them. -/
def readPremises (s : Solved) : List String :=
  let rs := replays s.cert
  (List.range s.cert.lp.steps.length).flatMap fun k => (readsOf s.cert rs (s.solve rs) k s.splits).2.1.map (·.premise)

/-- The premises solve `s`'s steps rest on as `Chain.report` prints them (`Solved.stepRead`). -/
def premises (s : Solved) : List String :=
  let rs := replays s.cert
  let solve := s.solve rs
  (List.range s.cert.lp.steps.length).flatMap fun k => (s.stepRead rs solve (s.gain rs solve) k).2.1

/-- A stated premise's meaning on the compiled network of `c` (trusted). `Gaussian init draws` (`assumptions.py`): the
    draws are `matsLaw`'s by construction, so it means nonzero base constants, and the loss the master theorem reads is
    the certificate's declared law (`Model.Proved`, the trusted `lossLaw` fields). Every other premise is `True`: in
    scope it is an obligation the proof discharges, not an assumption; a premise with content beyond the compiled run
    gets its meaning here, as a hypothesis. -/
def Premise.holds (s : String) (c : Cert) (p : Prog) (μ : Model) : Prop :=
  s = "Gaussian init draws" → (∀ q < p.params.length, μ.κ q ≠ 0) ∧ μ.Proved c

/-- **The relabelling bridge (gate e)**: every reported premise holding gives every premise the reads rest on. The
    relabelling drops only `bwdPremise` (`relabelled_spec`), which has no content in `Premise.holds`. -/
theorem premises_bridge {s : Solved} {c : Cert} {p : Prog} {μ : Model} (h : ∀ x ∈ premises s, Premise.holds x c p μ) :
    ∀ x ∈ readPremises s, Premise.holds x c p μ := by
  intro x hx
  obtain ⟨k, hk, hx⟩ := List.mem_flatMap.mp hx
  by_cases hb : x = bwdPremise
  · intro hg
    exact absurd (hb.symm.trans hg) (by decide)
  · exact h x (List.mem_flatMap.mpr ⟨k, hk, ((relabelled_spec s _ _ _).1 x).2 (Or.inl ⟨hx, Or.inl hb⟩)⟩)

/-- The stored SGD learning-rate exponent the rule table emits for parameter `q` (`calculus.Optimizer.lr`, Python).
    Opaque until it is a verified-core function the engine calls: clause (4) is its open bridge. -/
opaque emittedLr : Cert → String → ℚ

/-- Parameter `q`'s tensor has no width axis: no square matrix, initial vector or readout row of `p` holds it (of the
    program's parameters, the readout bias, one entry per readout coordinate). -/
def widthFree (p : Prog) (q : String) : Bool :=
  !(p.mats.contains q || p.vecs.contains q || p.params.idxOf q == p.scale)

/-- The exponent of parameter `q`'s weight scale at op `g`: its gauge (`gauge`, init scale plus factor), or for a
    zero-start vector or a width-free parameter (the readout bias, zero law), which have no init scale and compile at
    exponent 0 (`leafParam`, `Prog.biasAt`), the op's factor alone. Undefined where either is. -/
def gaugeOf (c : Cert) (p : Prog) (g : GOp) (q : String) : Except Refusal ℚ :=
  if p.zvecs.contains q || widthFree p q then factor c g else gauge c g q

/-- The stored SGD learning-rate exponent `Prog.sgd` applies to `q` at op `g`: effective 2·gauge + 1 for a width
    tensor (draw-unit rate η·n, `Model.stepAt` with `delta_spec`), 2·gauge for a width-free one (rate η), less twice
    the op's factor (stored = effective − 2α, `calculus.py`). -/
def lrStar (c : Cert) (p : Prog) (g : GOp) (q : String) : Except Refusal ℚ := do
  let w : ℚ := if widthFree p q then 0 else 1
  pure (2 * (← gaugeOf c p g q) + w - 2 * (← factor c g))

/-! ### Scales in the width limit -/

/-- The mean square of a width vector. -/
def ms {n : ℕ} (v : Fin n → ℝ) : ℝ := (∑ i, v i ^ 2) / n

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- Θ(1): `X` converges at rate ideal `I` under `law` to a positive limit. -/
def Theta1 (I : (ℕ → ℝ≥0∞) → Prop) (law : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∃ L, 0 < L ∧ CvI I law X L

/-- O(1) in probability. -/
def Tight (law : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∀ ε > 0, ∃ C, ∀ᶠ n in atTop, law n {ω | C < |X n ω|} ≤ ENNReal.ofReal ε

/-! ### The executed network, its first step and its competitors

Every statement reads the network SGD trains (`noZero`) from the draw with zero blocks set to 0 (`Prog.start`): a
zero-start vector starts at 0 and moves from its first step. -/

/-- `e` is identically zero at init where the vectors `z` marks start at zero: a marked vector, a product with such a
    factor, a sum of two, a kernel of one (relu, tanh and silu fix 0), a VJP of one's cotangent, or a relu VJP at one
    (`Ops.reluVjp` is 0 at 0). On a plain row it misses only cancellation between summands. -/
def _root_.TensorEngine.Core.Netsor.Expr.zeroAt (z : ℕ → Bool) : Netsor.Expr → Bool
  | .v i => z i
  | .mul a b => a.zeroAt z || b.zeroAt z
  | .add a b => a.zeroAt z && b.zeroAt z
  | .act _ e => e.zeroAt z
  | .vjp k dy x => dy.zeroAt z || k == .relu && x.zeroAt z
  | _ => false

/-- The parameter draw block `m` holds: a square matrix, an initial vector, a readout row or the readout bias (`""`:
    none). -/
def ownerOf (p : Prog) (dOut m : ℕ) : String :=
  if m < p.mats.length then p.mats.getD m ""
  else if m < p.mats.length + p.vecs.length then p.vecs.getD (m - p.mats.length) ""
  else if m < p.mats.length + p.vecs.length + dOut then p.params.getD p.scale ""
  else match p.rbias with
    | some q => if p.mats.length + p.vecs.length + dOut < m then q else ""
    | none => ""

/-- The draw with only `q`'s blocks taken from `W'`: `q`'s own step, everything else at `W`. -/
def ownStep (p : Prog) (μ : Model) {n : ℕ} (q : String) (W W' : Idx (p.matrices μ) n → ℝ) :
    Idx (p.matrices μ) n → ℝ :=
  fun x => if ownerOf p μ.dOut x.1 = q then W' x else W x

/-- Each base learning rate `k` times n^(s of its parameter). -/
def lrShift (p : Prog) (μ : Model) (n : ℕ) (s : String → ℚ) : Model :=
  { μ with η := fun k => μ.η k * (n : ℝ) ^ (s (p.params.getD k "") : ℝ) }

/-- The mean square of parameter `q`'s effective change (κ n^a times its tensor, `a` its weight scale's exponent) from
    `θ` to `θ'`: over its n² entries (square), n (initial vector), dOut (width-free: the readout bias, its value
    `Prog.biasAt` over κ) or n · dOut (readout). -/
def effStep (p : Prog) (μ : Model) {n : ℕ} (a : ℚ) (q : String) (θ θ' : Idx (p.matrices μ) n → ℝ) : ℝ :=
  (μ.κ (p.params.idxOf q) * (n : ℝ) ^ ((a : ℚ) : ℝ)) ^ 2 *
    if q ∈ p.mats then (∑ i, ∑ j, (p.square μ θ' q i j - p.square μ θ q i j) ^ 2) / (n * n)
    else if q ∈ p.vecs then ms fun i => p.vector noZero μ θ' q i - p.vector noZero μ θ q i
    else if widthFree p q then
      (∑ r, (p.biasAt μ θ' r - p.biasAt μ θ r) ^ 2) / (μ.dOut * μ.κ (p.params.idxOf q) ^ 2)
    else (∑ r, ∑ i, (p.readRows noZero μ θ' r i - p.readRows noZero μ θ r i) ^ 2) / (n * μ.dOut)

/-- A competitor parametrization of the compiled network: parameter `q`'s init scale times n^(a q) and its learning
    rate times n^(s q). -/
structure Competitor where
  a : String → ℚ
  s : String → ℚ

/-- Competitor `k`'s init draw. -/
def Competitor.draw (k : Competitor) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) :
    Idx (p.matrices μ) n → ℝ :=
  scaleDraw (fun m => (n : ℝ) ^ (k.a (ownerOf p μ.dOut m) : ℝ)) W

/-- Competitor `k`'s run from draw `W` at step `t`. -/
def Competitor.step (k : Competitor) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) :
    Idx (p.matrices μ) n → ℝ :=
  p.sgd noZero (lrShift p μ n k.s) (k.draw p μ (p.start μ W)) t

/-- Every compiled row (of the network, `Prog.net`), readout output and readout bias of competitor `k`'s run, at init
    and after its step, is O(1). -/
def Competitor.Stable (k : Competitor) (p : Prog) (μ : Model) : Prop :=
  ∀ t ≤ 1,
    (∀ r ∈ p.rows, Tight (matsLaw (p.matrices μ)) fun n W =>
      ms (p.net noZero (lrShift p μ n k.s) (k.step p μ W t) r.expr)) ∧
    ∀ i : Fin μ.dOut, Tight (matsLaw (p.matrices μ)) (fun n W =>
      p.out noZero (lrShift p μ n k.s) (k.step p μ W t) i) ∧
      Tight (matsLaw (p.matrices μ)) fun n W => p.biasAt (lrShift p μ n k.s) (k.step p μ W t) i

/-- Competitor `k` realises point `y`: alpha as at `x*`, each sigma moved by its parameter's `a`, each mu the exponent
    at which its parameter's effective step is Θ(1) per entry (`sgdOp`'s reading: mu + factor is that exponent). -/
def Competitor.realises (k : Competitor) (c : Cert) (p : Prog) (μ : Model) (I : (ℕ → ℝ≥0∞) → Prop)
    (y : List ℚ) : Prop :=
  ∀ i kind q, c.vars[i]? = some (kind, q) →
    (kind = "alpha" → y.getD i 0 = c.lp.at i) ∧
    (kind = "sigma" → y.getD i 0 = c.lp.at i + k.a q) ∧
    (kind = "mu" → ∃ g ∈ c.ops, g.param = some q ∧ ∃ a f, gaugeOf c p g q = .ok a ∧ factor c g = .ok f ∧
      Theta1 I (matsLaw (p.matrices μ)) fun n W =>
        effStep p (lrShift p μ n k.s) a q (k.step p μ W 0) (k.step p μ W 1) /
          (n : ℝ) ^ (2 * ((y.getD i 0 + f : ℚ) : ℝ)))

/-! ### Scope: width first -/

/-- What the statement covers today, each a hypothesis an extension discharges (`docs/research/end_to_end.md`). -/
structure Scope (c : Cert) : Prop where
  /-- One scaling axis at rate one: batch, duration, heads and experts are not on the ray (the SDE calculus, lead 47;
      `Proofs/AdamSde`, `BatchLimit`; `AttentionHeads`, lead 37). -/
  ray : c.weights = [(c.axis, 1)]
  /-- No repeated block: Θ(1/L) per residual block is not exercised (the joint width–depth limit, lead 45;
      `Proofs/DepthRay`). -/
  depth : c.streams = []
  /-- No exponent given to the derivation (a given pin is not derived, so nothing certifies it). -/
  given : c.given = []
  /-- Every certified coefficient is an init scale or an update size (alpha is a gauge direction). -/
  targets : ∀ st ∈ c.lp.steps, ∃ q, c.vars[st.target]? = some ("sigma", q) ∨ c.vars[st.target]? = some ("mu", q)
  /-- Every parameter's op passes it a gradient (a parameter off the loss's path never moves). -/
  live : ∀ g ∈ c.ops, g.param.isSome → g.live = true
  /-- Plain SGD, a descent step, for every trained parameter (the optimizer calculus's semantics for the other
      descriptors). -/
  plain : ∀ g ∈ c.ops, ∀ q, g.param = some q → c.xfOf q = some .plain
  /-- The graph lies in NETSOR's class at its own point (the O34 compiler's reach extends it). -/
  compiles : ∃ p, compile c = .ok p ∧ trainCheck c p = .ok ()
  /-- At init (`Prog.atInit`), every forward instruction reads a Gaussian pre-activation through at most one map
      (`Prog.gaussFwd`). -/
  gaussFwd : ∀ p, compile c = .ok p → p.atInit.gaussFwd = true
  /-- Every backward instruction has a positive init limit pivot (`Prog.bwdOk` at init, `Prog.bwd_pivot`). -/
  bwdOk : ∀ p, compile c = .ok p → ∀ j < p.instrs.length, p.forward ≤ j → p.atInit.bwdOk j = true
  /-- Step 1 gives each trained forward use a nonzero pivot (`Prog.fwd1_pivot`; `RateNondeg` follows from positive rates). -/
  fwdFresh : ∀ p, compile c = .ok p → ∀ k < p.forward, p.fwdFresh k = true
  /-- Every step-1 backward VJP gate is open for every kernel (`Prog.gateOpen`, with `fwdFresh` and positive rates). -/
  gateFresh : ∀ p, compile c = .ok p → p.gateFresh = true
  /-- No matrix is applied twice in one pass and no norm-only form is read (`Prog.unshared`). -/
  unshared : ∀ p, compile c = .ok p → p.unshared = true
  /-- At init, every relu VJP reads a Gaussian pre-activation and the readout applies none (`Prog.kinkFree`,
      `Prog.noKink`). -/
  kinkFree : ∀ p, compile c = .ok p → p.atInit.kinkFree = true
  /-- Every relu VJP's pre-activation is Gaussian at init and moved freshly by step 1 (`Prog.trainKinkFresh`,
      `Prog.trainNoKink`). -/
  kinkFresh : ∀ p, compile c = .ok p → p.trainKinkFresh = true

/-- The core's witness deciders (`Core/Witness.lean`, the `witness` request) returning `true` give the statement's
    hypotheses: `Accepted ∧ Scope` hold on any certificate they accept. -/
theorem witness_sound {c : Cert} (h : Witness.all c = true) : Accepted c ∧ Scope c := by
  obtain ⟨ha, hr, hd, hg, ht, hl, hp, p, hc, htc, hgf, hb, hf, hgt, hu, hk, hkf⟩ := Witness.all_sound h
  have same : ∀ q, compile c = .ok q → q = p := fun q hq => Except.ok.inj (hq.symm.trans hc)
  refine ⟨Witness.accepted_sound ha, Witness.ray_sound hr, Witness.depth_sound hd, Witness.given_sound hg,
    Witness.targets_sound ht, Witness.live_sound hl, Witness.plain_sound hp, ⟨p, hc, htc⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro q hq
    rwa [same q hq]
  · intro q hq
    rw [same q hq]
    exact fun j hj => Witness.bwdAll_sound hb j (by simpa [Prog.atInit] using hj)
  · intro q hq
    rw [same q hq]
    exact Witness.fwdAll_sound hf
  all_goals intro q hq
  all_goals rwa [same q hq]

/-- `Scope`, a proved loss law and nonzero base constants give `Prog.Env`. -/
theorem Scope.env {c : Cert} (hs : Scope c) {p : Prog} (hc : compile c = .ok p) {μ : Model} (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) : p.Env μ := by
  have hU := hs.unshared p hc
  have hK := hs.kinkFree p hc
  have hl := Model.Proved.loss hc hμ
  exact ⟨hU, hs.gaussFwd p hc, Expr.vjpFree_init (Prog.kinkFree_iff.1 hK).2.1,
    compile_good hc (Prog.unshared_plain hU), hκ, hl.1, Prog.noKink hU hK hκ, hl.2 _⟩

/-- The two-step tape hits no relu kink for a graph in `Scope` at nonzero constants and positive rates. -/
theorem Scope.trainNoKink {c : Cert} (hs : Scope c) {p : Prog} (hc : compile c = .ok p) {μ : Model}
    (hμ : μ.Proved c) (hη : ∀ q < p.params.length, μ.κ q ≠ 0 ∧ 0 < μ.η q) : p.TrainNoKink μ 2 :=
  Prog.trainNoKink (hs.env hc hμ fun q hq => (hη q hq).1) (hs.kinkFree p hc) (hs.kinkFresh p hc) (hs.fwdFresh p hc)
    (Or.inl fun q hq => (hη q hq).2)

/-! ### The statement -/

/-- **End to end, width first.** A certificate the checker accepts (its text parsed, every coefficient certified,
    strict) of a graph in scope compiles at its own point `x*` to a NETSOR⊤+ program `p` on which SGD is the derived
    step (`trainCheck`), and for every model with nonzero base constants and positive learning rates (`plain` is
    descent: ascent is outside the statement), a proved loss law and every premise the coefficients rest on as reported
    (`premises`) holding (`Premise.holds`), at every rate ideal (`p.Env μ` is `Scope.env`; positive rates give
    `Prog.RateNondeg` by `Prog.rateNondeg_of_sign`, hence its pivots, `Prog.train_pivots`; the two-step tape hits no
    relu kink by `Scope.trainNoKink`):
    (1) every compiled row of the network (`Prog.net`: each tensor's forward value and gradient) not identically zero
        at init (`Expr.zeroAt`) is Θ(1) there, every readout output O(1);
    (2) each parameter's own first step moves its op's output row by Θ(1), and the readout's moves some output by a
        nonzero limit;
        the readout bias's moves some loss input (`Prog.logitAt`) by a nonzero limit;
    (3) the identity competitor is stable and realises `x*`, and no stable competitor realising a point that agrees
        with `x*` on the pins and earlier targets of a certified coefficient has a larger value of it;
    (4) each trained parameter's weight scale is defined (`gaugeOf`) and the rule table's learning rates are the ones
        the run applies.
    (3)'s open bridge: stable ∧ realises y ⇒ y meets the recipe, the only place RBI is consumed off `x*`. -/
theorem end_to_end (text : String) (c₀ : Cert) (hparse : parse text = .ok c₀) (hacc : Accepted (ready c₀))
    (hscope : Scope (ready c₀)) :
    let c := ready c₀
    ∃ p, compile c = .ok p ∧ trainCheck c p = .ok () ∧
      -- (4) the emitted learning rates
      (∀ g ∈ c.ops, ∀ q, g.param = some q → lrStar c p g q = .ok (emittedLr c q)) ∧
      ∀ (μ : Model), μ.Proved c → (∀ q < p.params.length, μ.κ q ≠ 0 ∧ 0 < μ.η q) →
      (∀ s ∈ premises (settle [] c (prepare c₀).2), Premise.holds s c p μ) →
      ∀ {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}, RateIdeal I s →
      let law := matsLaw (p.matrices μ)
      -- (1) stable at init
      ((∀ r ∈ p.rows, r.expr.zeroAt p.zeroVec = false →
          Theta1 I law fun n W => ms (p.net noZero μ (p.start μ W) r.expr)) ∧
        ∀ r : Fin μ.dOut, Tight law fun n W => p.out noZero μ (p.start μ W) r) ∧
      -- (2) maximal update
      (∀ g ∈ c.ops, ∀ q, g.param = some q →
        ((p.rows.any fun r => r.tensor == g.out && !r.backward) →
          Theta1 I law fun n W => ms fun i =>
            p.val noZero μ (ownStep p μ q (p.start μ W) (p.sgd noZero μ (p.start μ W) 1)) g.out false i -
              p.val noZero μ (p.start μ W) g.out false i) ∧
        (readoutOf c g q → ∃ r : Fin μ.dOut, ∃ L ≠ 0,
          CvI I law (fun n W => p.out noZero μ (ownStep p μ q (p.start μ W) (p.sgd noZero μ (p.start μ W) 1)) r -
            p.out noZero μ (p.start μ W) r) L) ∧
        (p.rbias = some q → ∃ r : Fin μ.dOut, ∃ L ≠ 0,
          CvI I law (fun n W => p.logitAt noZero μ (ownStep p μ q (p.start μ W) (p.sgd noZero μ (p.start μ W) 1)) r -
            p.logitAt noZero μ (p.start μ W) r) L)) ∧
      -- (3) maximal: the derived point is a stable competitor, and no stable competitor beats a certified coefficient
      (Competitor.mk 0 0).Stable p μ ∧ (Competitor.mk 0 0).realises c p μ I c.lp.point ∧
      ∀ (k : Competitor) (y : List ℚ), k.Stable p μ → k.realises c p μ I y →
        ∀ j (st : Solver.Step), c.lp.steps[j]? = some st →
          let lp := sub c (splitsOf c (replays c)) (masked c.lp.rows (errors c)) j
          (∀ i ∈ lp.pins ++ lp.order.take (lp.order.idxOf st.target), y.getD i 0 = c.lp.at i) →
          y.getD st.target 0 ≤ c.lp.at st.target := by
  sorry

-- `end_to_end` reports `sorryAx` (its deliberate `sorry`); the rest only `propext`, `Classical.choice`, `Quot.sound`.
#print axioms witness_sound
#print axioms Scope.env
#print axioms Scope.trainNoKink
#print axioms end_to_end

end TensorEngine.EndToEnd
