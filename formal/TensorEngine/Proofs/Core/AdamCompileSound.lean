/- Interface to rectangular execution and the trainer. Compare *local*
   forward/reverse equations, initialization and one normalized step, not
   trajectories or limits. In particular a matrix-gradient sum runs over
   the actual tokens and an update reads the entire pre-update panel. -/
import TensorEngine.Proofs.Core.AdamCompileGate

/- A small wire witness, not an accepted LP proof. Two different tokens,
   positive learning rates, three steps with both EMAs, five trained groups.
   The horizon and targets are bound on the same line as the gradient scale. -/

namespace TensorEngine.Core.AdamCompile.Example

private def panel (labels body : String) : String :=
  " vt=" ++ ("term " ++ labels ++ " 0 " ++ body).replace " " "%20"

private def dense (a b : String) (i o : String) :=
  panel ("4 b 0 0 _ p 0 0 _ " ++ a ++ " " ++ b)
    ("5 in 0 3 0 1 2 leaf 2 3 2 ein 3 0 1 3 2 0 1 leaf 0 co 3 0 1 3 mul 2 2 3 4 1 1 " ++
     i ++ " 2 1 " ++ o ++ " 3 5 _ p _ f _")

private def param (name divisor : String) :=
  " groups=0 law=gaussian execTranspose=0 tokenCount=2 tokenPowers=1 adGroup=1:1/10:1" ++
  " adBase=1:1/10:1:0 adGauge=1:1:" ++ divisor ++
  " adInit=normal adDecay=0 adBetas=9/10:19/20 adStep=adam:1:1:1:0 pname=" ++ name

private def group (name lr eps wd : String) : List String :=
  ["xf " ++ name ++ " elementwise", "sx " ++ name ++ " adam_step_bound adam_damping 1 0 0 0",
   "coef lr " ++ name ++ " " ++ lr, "coef eps " ++ name ++ " " ++ eps, "coef wd " ++ name ++ " " ++ wd]

/-- Fixed, two distinct tokens. A diamond: SiLU(U E) * V E, followed by W
    and a 2-way readout. The middle width is twice that of the stream. -/
def wire : String :=
  let v := "f 2 1 i 2"
  let d := "f 1 2 d n1"
  let h := "f 2 2 d n2"
  let body := panel "3 b 0 0 _ p 0 0 _ f 2 2 d n2"
  let grow := " vd=_;_;w:1;w:1"
  "\n".intercalate ([
    "op 0 kind=linear in=id enc=one_hot out=x vd=_;_;1;w:1" ++ param "E" "0" ++ dense v d "f2" "n1",
    "op 1 kind=linear in=x out=u" ++ grow ++ param "U" "1/2" ++ dense d h "n1" "n2",
    "op 2 kind=act fn=silu in=u out=a vd=_;_;w:1" ++ body "2 in 0 3 0 1 2 co 3 0 1 2 silu 1 0 1 1 1 n2 2 1 n2 2 2 _ _",
    "op 3 kind=linear in=x out=b" ++ grow ++ param "V" "1/2" ++ dense d h "n1" "n2",
    "op 4 kind=mul in=a;b out=z vd=_;_;w:1" ++
      body "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 mul 2 0 1 2 2 1 n2 2 1 n2 2 1 n2 2 3 _ _ _",
    "op 5 kind=linear in=z out=y" ++ grow ++ param "W" "1/2" ++ dense h d "n2" "n1",
    "op 6 kind=linear in=y out=f vd=_;_;w:1;1 loss=1 seed=1 lossLaw=cross_entropy lossDim=2 adReduction=sum:mean:mean" ++
      param "R" "1" ++ dense d v "n1" "f2",
    "axis w", "assume gs=training adRun=adam:9/10:19/20:3:2:0,1:1,0 adSchedule=- adBatch=- adClip=- adSetup=-",
    "var 0 sigma E", "var 1 mu E", "var 2 sigma U", "var 3 mu U", "var 4 sigma V", "var 5 mu V",
    "var 6 sigma W", "var 7 mu W", "var 8 sigma R", "var 9 mu R",
    "point 0 0 -1/2 -1 -1/2 -1 -1/2 -1 -1 -1"] ++
    group "E" "0" "-1" "0" ++ (["U","V","W"].flatMap fun k => group k "-1" "-1" "1") ++
    group "R" "-1" "0" "1")

private def runProbe (text : String) : Except String String := do
  let c ← Cert.parse text
  match h : compile c with
  | .error e => throw e
  | .ok b => do
    let p := b.plan
    if hi : 4 < p.layers.size then
      let i : p.Key := ⟨4,hi⟩
      let some g := p.gate c i (Closed.origin h) | throw "no gate"
      if hx : 0 < p.run.ids.size then
        if ha : p.zero.val < p.width i then
          let first := g.pair ⟨0,hx⟩ p.zero ha false
          let second := g.pair ⟨0,hx⟩ p.zero ha true
          if first.1.1.val == 4 && first.2.1.val == 3 && second.2.1.val == 2 then
            return "both gate edges"
    throw "wrong rows"

-- Execution checks, not a kernel proof of the string parser.
def smoke := runProbe wire
#guard smoke.toOption == some "both gate edges"

-- Relabel the axes, insert an unused square, swap input nodes and reverse
-- the scalar product. The same two generated edges must still bind.
#guard Id.run do
  let old := "vd=_;_;w:1" ++ panel "3 b 0 0 _ p 0 0 _ f 2 2 d n2"
    "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 mul 2 0 1 2 2 1 n2 2 1 n2 2 1 n2 2 3 _ _ _"
  let new := "vd=w:1;_;_" ++ panel "3 f 2 2 d n2 b 0 0 _ p 0 0 _"
    "4 in 1 3 1 2 0 co 3 1 2 0 sq 1 0 in 0 3 1 2 0 co 3 1 2 0 mul 2 0 2 3 2 1 n2 0 1 n2 0 1 n2 0 4 _ _ _ _"
  return wire.contains old && (runProbe (wire.replace old new)).toOption == smoke.toOption

private def closed (text : String) := ((Cert.parse text).bind compile).toOption.isSome

#guard closed (wire.replace "kind=mul" "kind=alias") &&
  (runProbe (wire.replace "kind=mul" "kind=alias")).toOption.isNone
#guard ["1", "2", "oops"].all fun s => !closed (wire.replace "groups=0" ("groups=" ++ s))
#guard !closed (wire.replace "3%20_%20_%20_" "0") &&
  !closed (wire.replace "seed=1" "seed=w:3") &&
  !closed (wire ++ "\nassume gs=training adRun=adam:9/10:19/20:7:2:0,1:0,1") &&
  !closed (wire.replace "adStep=adam:1:1:1:0" "adStep=adam:1:1:0:0")
end TensorEngine.Core.AdamCompile.Example

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs Programs.AdamNet Programs.AttentionAdam

/-- The selected horizon, data and optimizer are from the solve itself.
    No unlinked instruction in a closed result. -/
theorem compile_sound {c : Cert.Cert} {b : Closed} (ok : compile c = .ok b) :
    trajectory c = .ok b.plan.run ∧
    (∃ ss, graph c = .ok ss ∧
      (ss.mapIdxM fun i s => (bindSite b.plan.run s).mapError (atOp i s.g)) = .ok b.plan.layers) ∧
    b.net.WF ∧ b.net.Poly := by
  unfold compile at ok
  simp only [bind, Except.bind, pure, Except.pure] at ok
  split at ok <;> try contradiction
  rename_i p hp
  split at ok <;> try contradiction
  cases ok
  unfold compileOpen at hp
  simp only [bind, Except.bind, pure, Except.pure] at hp
  split at hp <;> try contradiction
  rename_i ss hg
  split at hp <;> try contradiction
  rename_i run hr
  split at hp <;> try contradiction
  rename_i ls hl
  split at hp <;> try contradiction
  cases hp
  exact ⟨hr, ⟨ss, hg, hl⟩, Closed.regular _⟩

namespace Plan

variable {p : Plan} {n : ℕ} (lib : p.Library)

/-- External cells in tile gauge: input to a dense map or its transpose,
    partial contraction, activation, cotangent, or VJP. The layout and the
    scale changes that expose these cells are NOT inferred from sizes alone. -/
structure Trace (p : Plan) (n : ℕ) where
  state : ℕ → p.Weights n
  cells : ℕ → p.Tag → Cell n

variable (T : p.Trace n)

/-- Gradient from the external trace, without calling pass, run or AdamNet. -/
def Trace.sum (t : ℕ) (matrix : Bool) (k : p.Tile) (i j : Fin n) : ℝ :=
  ∑ x : p.Pos, (p.grad matrix k x).1.value (fun a => T.cells t a.val) (T.state t).w i *
    (p.grad matrix k x).2.value (fun a => T.cells t a.val) (T.state t).w j

variable (W : p.Tile → Fin n → Fin n → ℝ) (v : p.Tile → Fin n → ℝ)

/-- What a rectangular/gauge bridge must show. The site equations mention
    only the incoming arguments at a primitive, with no limit or hypothesis
    identifying any external row with the compiled network's. -/
structure Realizes : Prop where
  mats : ∀ k, ((T.state 0).mat k) = matrixInit (W k)
  vecs : ∀ k, ((T.state 0).vec k) = matrixInit fun i _ => (p.vstart k).getD (v k i)
  localEq : ∀ t ≤ p.run.steps, ∀ a,
    T.cells t a = (p.code a).exec lib (T.state t) (fun u => T.cells t u.val)
  matrix : ∀ t < p.run.steps, ∀ k,
    let g := (p.layer k.1).group
    (T.state (t+1)).mat k =
      matrixStep (p.cfg (g.eps / (n * Real.sqrt n))) (g.lr / Real.sqrt n) t
        (fun i j => T.sum t true k i j / (n * Real.sqrt n)) ((T.state t).mat k)
  vector : ∀ t < p.run.steps, ∀ k,
    let g := (p.layer k.1).group
    (T.state (t+1)).vec k =
      matrixStep (p.cfg (g.eps / n)) g.lr t
        (fun i _ => T.sum t false k i i / n) ((T.state t).vec k)

def execution : p.Trace n where
  state := train lib W v
  cells := fun t => pass lib (train lib W v t)

/-- Witness for every program and every initialization. -/
theorem realizes_execution : Realizes lib (execution lib W v) W v where
  mats := fun _ => rfl
  vecs := fun _ => rfl
  localEq := fun _ _ _ => by simp only [execution]; rw [pass]
  matrix := fun _ _ _ => rfl
  vector := fun _ _ _ => rfl

variable {lib T W v} (h : Realizes lib T W v)
include h

private theorem Realizes.fixed {t : ℕ} (ht : t ≤ p.run.steps) (a : p.Tag) :
    T.cells t a = pass lib (T.state t) a := by
  induction ha : p.rank a using Nat.strong_induction_on generalizing a with
  | h k ih =>
    rw [h.localEq t ht a, pass]
    exact congrArg ((p.code a).exec lib (T.state t))
      (funext fun b => ih _ (ha ▸ b.property) b.val rfl)

/-- Pathwise simulation up to the actual bound horizon, not one size or
    one query. W and v need not be Gaussian. -/
theorem Realizes.simulate {t : ℕ} (ht : t ≤ p.run.steps) :
    T.state t = (net lib).run W v t ∧
    ∀ a, T.cells t a = observed lib ((net lib).run W v t) a := by
  suffices hs : T.state t = train lib W v t by
    rw [train_eq] at hs
    exact ⟨hs, fun a => by rw [h.fixed ht, hs, pass_eq]⟩
  induction t with
  | zero =>
    rw [train, ← funext h.mats, ← funext h.vecs]
  | succ t ih =>
    rw [train, ← ih (by omega)]
    have he (m : Bool) (k : p.Tile) (i j : Fin n) :
        T.sum t m k i j = gradient lib (T.state t) m k i j := by
      simp only [Trace.sum, h.fixed (t := t) (by omega), gradient]
    have hm := h.matrix t ht
    have hv := h.vector t ht
    simp only [he] at hm hv
    unfold update
    rw [← funext hm, ← funext hv]

/-- At the coupled Gaussian-array initialization, the incoming row, other
    factor and VJP (and all other rows) are the trained program rows. -/
theorem Realizes.trained {t : ℕ} (ht : t ≤ p.run.steps)
    (Z : Idx ((net lib).nMat p.run.steps) n → ℝ)
    (hW : W = (net lib).W0 p.run.steps Z) (hv : v = (net lib).g0 p.run.steps Z)
    (a : p.Tag) :
    (T.cells t a).1 = (net lib).trained p.run.steps t (.row a) Z := by
  rw [(h.simulate ht).2 a, hW, hv]
  rfl

end Plan

end TensorEngine.Core.AdamCompile
