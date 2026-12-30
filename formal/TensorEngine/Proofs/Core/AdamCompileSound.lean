/- Interface to rectangular execution and the trainer. Compare *local*
   forward/reverse equations, initialization and one normalized step, not
   trajectories or limits. In particular a matrix-gradient sum runs over
   the actual tokens and an update reads the entire pre-update panel. -/
import TensorEngine.Proofs.Core.AdamCompileGate
import TensorEngine.Proofs.Core.AdamCompileMoving
import TensorEngine.Proofs.Core.Support

/- A small wire witness, not an accepted LP proof. Two different tokens,
   positive learning rates, warmup, decay and five trained groups.
   The horizon and targets are bound on the same line as the gradient scale. -/

namespace TensorEngine.Core.AdamCompile.Example

private def panel (labels body : String) : String :=
  " vt=" ++ ("term " ++ labels ++ " 0 " ++ body).replace " " "%20"

private def dense (a b : String) (i o : String) :=
  panel ("4 b 0 0 _ p 0 0 _ " ++ a ++ " " ++ b)
    ("5 in 0 3 0 1 2 leaf 2 3 2 ein 3 0 1 3 2 0 1 leaf 0 co 3 0 1 3 mul 2 2 3 4 1 1 " ++
     i ++ " 2 1 " ++ o ++ " 3 5 _ p _ f _")

private def param (name divisor powers : String) :=
  " factor=1 adUse=1 groups=0 law=gaussian execTranspose=0 tokenCount=2 tokenPowers=1 adGroup=1:1/10:1" ++
  " adBase=2:1/5:1/2:1/20 adGauge=2:1/2:" ++ divisor ++
  " adPowers=" ++ powers ++ " adInit=normal adDecay=1/10 adBetas=9/10:19/20 adStep=adam:1:1:1:0 pname=" ++ name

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
  let grow := " vd=_;_;n1~w:1~1~w:1~1;n2~w:1~2~w:1~2"
  let shrink := " vd=_;_;n2~w:1~2~w:1~2;n1~w:1~1~w:1~1"
  "\n".intercalate ([
    "op 0 kind=linear in=id enc=one_hot adLookup=scatter:-:0:0 out=x vd=_;_;1;n1~w:1~1~w:1~1" ++ param "E" "0" "0:-1:0" ++ dense v d "f2" "n1",
    "op 1 kind=linear in=x out=u" ++ grow ++ param "U" "1/2" "-1:-1:1" ++ dense d h "n1" "n2",
    "op 2 kind=act fn=silu in=u out=a vd=_;_;n2~w:1~2~w:1~2" ++ body "2 in 0 3 0 1 2 co 3 0 1 2 silu 1 0 1 1 1 n2 2 1 n2 2 2 _ _",
    "op 3 kind=linear in=x out=b" ++ grow ++ param "V" "1/2" "-1:-1:1" ++ dense d h "n1" "n2",
    "op 4 kind=mul in=a;b out=z vd=_;_;n2~w:1~2~w:1~2" ++
      body "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 mul 2 0 1 2 2 1 n2 2 1 n2 2 1 n2 2 3 _ _ _",
    "op 5 kind=linear in=z out=y" ++ shrink ++ param "W" "1/2" "-1:-1:1" ++ dense h d "n2" "n1",
    "op 6 kind=linear in=y out=f vd=_;_;n1~w:1~1~w:1~1;1 loss=1 seed=1 lossLaw=cross_entropy lossDim=2 adReduction=sum:mean:mean" ++
      param "R" "1" "-1:0:1" ++ dense d v "n1" "f2",
    "axis w", "assume gs=training adRun=adam:9/10:19/20:3:2:0,1:1,0 adSchedule=1/2,1,1/4 adBatch=- adClip=- adSetup=- adUnscaled=-",
    "var 0 sigma E", "var 1 mu E", "var 2 sigma U", "var 3 mu U", "var 4 sigma V", "var 5 mu V",
    "var 6 sigma W", "var 7 mu W", "var 8 sigma R", "var 9 mu R",
    "point 0 0 -1/2 -1 -1/2 -1 -1/2 -1 -1 -1"] ++
    group "E" "0" "-1" "0" ++ (["U","V","W"].flatMap fun k => group k "-1" "-1" "1") ++
    group "R" "-1" "0" "1")

private def runProbe (text : String) : Except String String := do
  let c ← Cert.parse text
  match h : compileFixed c with
  | .error e => throw e
  | .ok b => do
    let p := b.plan
    unless (List.range p.run.steps).map p.run.rate == [1/2,1,1/4] &&
        p.layers.all (fun l => l.g.param.isNone || l.group.decay == 1/10) do
      throw "wrong schedule or decay"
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
#eval match (Cert.parse wire) with
  | .error e => "parse: " ++ e
  | .ok c => match compileFixed c with
    | .error e => "compileFixed: " ++ e
    | .ok _ => "fixed ok"
#eval match (Cert.parse wire).bind compile with
  | .error e => "compile: " ++ e
  | .ok _ => "compile ok"
#eval runProbe wire
def smoke := runProbe wire
#guard smoke.toOption == some "both gate edges"

-- Relabel the axes, insert an unused square, swap input nodes and reverse
-- the scalar product. The same two generated edges must still bind.
#guard Id.run do
  let old := "vd=_;_;n2~w:1~2~w:1~2" ++ panel "3 b 0 0 _ p 0 0 _ f 2 2 d n2"
    "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 mul 2 0 1 2 2 1 n2 2 1 n2 2 1 n2 2 3 _ _ _"
  let new := "vd=n2~w:1~2~w:1~2;_;_" ++ panel "3 f 2 2 d n2 b 0 0 _ p 0 0 _"
    "4 in 1 3 1 2 0 co 3 1 2 0 sq 1 0 in 0 3 1 2 0 co 3 1 2 0 mul 2 0 2 3 2 1 n2 0 1 n2 0 1 n2 0 4 _ _ _ _"
  return wire.contains old && (runProbe (wire.replace old new)).toOption == smoke.toOption

private def closed (text : String) := ((Cert.parse text).bind compile).toOption.isSome

-- W bypasses the product. V still feeds z, but neither reaches the loss.
#guard match (Cert.parse (wire.replace "in=z " "in=a ")).bind compile with
  | .error e => e == "op 3 (b): non-participating AdamW parameter: no path to loss"
  | .ok _ => false

#guard closed (wire.replace "kind=mul" "kind=alias") &&
  (runProbe (wire.replace "kind=mul" "kind=alias")).toOption.isNone
#guard ["1", "2", "oops"].all fun s => !closed (wire.replace "groups=0" ("groups=" ++ s))
#guard !closed (wire.replace "3%20_%20_%20_" "0") &&
  !closed (wire.replace "seed=1" "seed=w:3") &&
  !closed (wire ++ "\nassume gs=training adRun=adam:9/10:19/20:7:2:0,1:0,1") &&
  !closed (wire.replace "adDecay=1/10" "adDecay=1/20") &&
  !closed (wire.replace "adSchedule=1/2,1,1/4" "adSchedule=1,1") &&
  !closed (wire.replace "adStep=adam:1:1:1:0" "adStep=adam:1:1:0:0")

private def changing := (wire.replace ":0,1:1,0" ":-:-").replace "adBatch=-" "adBatch=Order%3A%3A1%3A1"

#guard closed changing && !(Cert.parse changing |>.bind compileFixed).toOption.isSome
#guard ["Order::1:2", "Order::1:0", "Order::x:1", "Order:bad:1:1", "shuffled"].all fun src =>
  !closed (changing.replace "Order%3A%3A1%3A1" src)
#guard !closed (wire.replace "adBatch=-" "adBatch=Order%3A%3A1%3A1") &&
  !closed (changing.replace "tokenCount=2" "tokenCount=2 tokenCount=3") &&
  !closed (changing.replace "adClip=-" "adClip=1")

#guard match (Cert.parse (changing.replace "in=z " "in=a ")).bind compile with
  | .error e => e == "op 3 (b): non-participating AdamW parameter: no path to loss"
  | .ok _ => false
end TensorEngine.Core.AdamCompile.Example

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs Programs.AdamNet Programs.AttentionAdam

/-- A structural path from this site to a loss, in the actual producer
    slots. This does not require the numerical derivative to be nonzero. -/
inductive Participates (ss : Array Site) : Nat → Prop
  | loss (i : Fin ss.size) : ss[i].op = .readout → Participates ss i.val
  | via (i : Fin ss.size) (j : Nat) : j < i.val → j ∈ ss[i].parents →
      Participates ss i.val → Participates ss j

private def Marked (ss : Array Site) (a : Array Bool) : Prop :=
  ∀ j : Nat, a[j]? = some true → Participates ss j

private lemma Marked.put {ss : Array Site} {a : Array Bool} (h : Marked ss a)
    {j : Nat} (hj : Participates ss j) : Marked ss (a.modify j (fun _ => true)) := by
  intro k hk
  rw [Array.getElem?_modify] at hk
  split at hk
  · subst k
    exact hj
  · exact h k hk

private lemma markParents_sound {ss : Array Site} {a : Array Bool} (h : Marked ss a)
    (i : Fin ss.size) : Marked ss (markParents ss i a) := by
  unfold markParents
  split
  · rename_i hi
    have path : Participates ss i.val := by
      simp only [Bool.or_eq_true, beq_iff_eq] at hi
      exact hi.elim (.loss i) (h i.val)
    suffices ∀ js : List Nat, js ⊆ ss[i].parents → ∀ b, Marked ss b →
        Marked ss (js.foldl (fun r j => if j < i.val then r.modify j (fun _ => true) else r) b) from
      this _ (by rfl) _ (h.put path)
    intro js
    induction js with
    | nil => exact fun _ _ hb => hb
    | cons j js ih =>
      intro sub b hb
      rw [List.foldl_cons]
      apply ih (by intro k hk; exact sub (by simp [hk]))
      split
      · exact hb.put (.via i j (by assumption) (sub (by simp)) path)
      · exact hb
  · exact h

theorem graph_participates {c : Cert.Cert} {ss : Array Site} (ok : graph c = .ok ss)
    (i : Fin ss.size) (hp : ss[i].g.param.isSome) : Participates ss i.val := by
  have hn : disconnected ss = none := by
    unfold graph at ok
    simp only [bind, Except.bind, pure, Except.pure] at ok
    split at ok <;> try contradiction
    split at ok <;> try contradiction
    cases ok
    rename_i noHit
    cases he : disconnected ss with
    | none => rfl
    | some j => exact (noHit j he).elim
  have marked (ks : List (Fin ss.size)) :
      Marked ss (ks.foldr (markParents ss) (Array.replicate ss.size false)) := by
    induction ks with
    | nil =>
      intro j hj
      by_cases hj' : j < ss.size <;> simp [hj'] at hj
    | cons k ks ih => exact markParents_sound ih k
  unfold disconnected at hn
  have live := List.find?_eq_none.mp hn i (by simp)
  apply marked (List.finRange ss.size) i.val
  simp at live
  exact live hp

open TensorEngine.Rules.Protocol (str)
open private floorProbe bindPanel from TensorEngine.Core.AdamCompile

private theorem bindPanel_lookup {β₁ β₂ : Rat} {tokens : Nat} {s : Site} {l : Layer}
    (ok : bindPanel β₁ β₂ tokens s = .ok l) (op : s.op = .lookup) :
    str s.g.fields "adLookup" = "scatter:-:0:0" := by
  by_contra bad
  unfold bindPanel at ok
  simp only [bind, Except.bind, op, beq_self_eq_true, bne_iff_ne, Bool.true_and] at ok
  split at ok <;> try contradiction
  rw [ite_eq_left bad] at ok
  contradiction

/-- A bound lookup uses unweighted scatter-add, not just one-hot forward. -/
theorem bindSite_lookup {r : Run} {s : Site} {l : Layer}
    (ok : bindSite r s = .ok l) (op : s.op = .lookup) :
    str s.g.fields "adLookup" = "scatter:-:0:0" := by
  unfold bindSite at ok
  simp only [bind, Except.bind] at ok
  split at ok <;> try contradiction
  exact bindPanel_lookup (by assumption) op

theorem bindOrder_lookup {h : Header} {o : Order} {vocab : Nat} {s : Site} {l : Layer}
    (ok : bindOrder h o vocab s = .ok l) (op : s.op = .lookup) :
    str s.g.fields "adLookup" = "scatter:-:0:0" := by
  unfold bindOrder at ok
  simp only [bind, Except.bind] at ok
  repeat' first | contradiction | split at ok
  all_goals exact bindPanel_lookup ok op

private lemma floorProbe_wire {gain : Bool} {mode row : String} {x : FloorProbe}
    (h : floorProbe gain mode row = .ok x) :
    (row.splitOn ":").tail = x.policy ∧ x.policy.head? = some mode := by
  unfold floorProbe at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h <;> try contradiction
  rename_i hs
  split at h <;> try contradiction
  split at h <;> try contradiction
  rename_i hcheck
  simp only [Bool.and_eq_true, beq_iff_eq] at hcheck
  cases h
  rw [hs]
  exact ⟨rfl, congrArg some hcheck.1.1.1.1.2⟩

/-- Every sample on the wire agrees on the whole policy (including the
    floor convention), not just on a dtype at the first probe. -/
theorem checkFloorPolicy_sound {gain : Bool} {mode text : String}
    (ok : checkFloorPolicy gain mode text = .ok ()) :
    ∃ count rows policy, text.splitOn ";" = count :: rows ∧
      count.toNat? = some rows.length ∧ 2 ≤ rows.length ∧
      ∀ row ∈ rows, (row.splitOn ":").tail = policy ∧ policy.head? = some mode := by
  unfold checkFloorPolicy at ok
  simp only [bind, Except.bind, pure, Except.pure] at ok
  split at ok <;> try contradiction
  rename_i count rows hs
  split at ok <;> try contradiction
  rename_i hc
  split at ok <;> try contradiction
  rename_i hr
  split at ok <;> try contradiction
  rename_i x xs
  split at ok <;> try contradiction
  rename_i ha
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at hc ha
  refine ⟨count, rows, x.policy, hs, hc.1, hc.2, ?_⟩
  intro row h
  obtain ⟨y,hy,he⟩ := Support.forall₂_mem_right (Support.mapM_ok hr).flip row h
  have hpol : y.policy = x.policy := by
    rcases List.mem_cons.mp hy with rfl|hy
    · rfl
    · exact (ha.2 _ hy).2
  rw [← hpol]
  exact floorProbe_wire he

/-- The selected horizon, data, schedule and groups are from this solve,
    independently of the choice of a local kernel library. -/
theorem compileOpen_sound {c : Cert.Cert} {p : Plan} (hp : compileOpen c = .ok p) :
    trajectory c = .ok p.run ∧
    ∃ ss, graph c = .ok ss ∧
      (ss.mapIdxM fun i s => (bindSite p.run s).mapError (atOp i s.g)) = .ok p.layers := by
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
  exact ⟨Netsor.mapError_ok.mp hr, ss, hg, hl⟩

/-- Standalone success additionally gives a closed WF, Poly network. -/
theorem compileFixed_sound {c : Cert.Cert} {b : Closed} (ok : compileFixed c = .ok b) :
    trajectory c = .ok b.plan.run ∧
    (∃ ss, graph c = .ok ss ∧
      (ss.mapIdxM fun i s => (bindSite b.plan.run s).mapError (atOp i s.g)) = .ok b.plan.layers) ∧
    (∀ δ : b.plan.Floors, (b.net δ).WF ∧ (b.net δ).Poly) := by
  obtain ⟨hr,hs⟩ := compileOpen_sound (Closed.origin ok).compiled
  exact ⟨hr, hs, b.regular⟩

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
def Trace.sum (δ : p.Floors) (t : ℕ) (matrix : Bool) (k : p.Tile) (i j : Fin n) : ℝ :=
  ∑ x : p.Pos, (p.grad matrix k x).1.value δ (fun a => T.cells t a.val) (T.state t).w i *
    (p.grad matrix k x).2.value δ (fun a => T.cells t a.val) (T.state t).w j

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
    let g := p.group k
    let s := p.clock k
    (T.state (t+1)).mat k =
      adamW (p.cfg (g.eps / (n * Real.sqrt n))) (g.lr / Real.sqrt n * s.rate t) (s.keep g.lr t) t
        (fun i j => T.sum lib.floors t true k i j / (n * Real.sqrt n)) ((T.state t).mat k)
  vector : ∀ t < p.run.steps, ∀ k,
    let g := p.group k
    let s := p.clock k
    (T.state (t+1)).vec k =
      adamW (p.cfg (g.eps / n)) (g.lr * s.rate t) (s.keep g.lr t) t
        (fun i _ => T.sum lib.floors t false k i i / n) ((T.state t).vec k)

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
    T.state t = (net lib).runW p.schedule W v t ∧
    ∀ a, T.cells t a = observed lib ((net lib).runW p.schedule W v t) a := by
  suffices hs : T.state t = train lib W v t by
    rw [train_eq] at hs
    exact ⟨hs, fun a => by rw [h.fixed ht, hs, pass_eq]⟩
  induction t with
  | zero =>
    rw [train, ← funext h.mats, ← funext h.vecs]
  | succ t ih =>
    rw [train, ← ih (by omega)]
    have he (m : Bool) (k : p.Tile) (i j : Fin n) :
        T.sum lib.floors t m k i j = gradient lib (T.state t) m k i j := by
      simp only [Trace.sum, h.fixed (t := t) (by omega), gradient]
    have hm := h.matrix t ht
    have hv := h.vector t ht
    simp only [he] at hm hv
    unfold update
    rw [← funext hm, ← funext hv]

/-- At positive width, the same simulation in the emitted storage units;
    no extra matching assumption for any of the three state fields. -/
theorem Realizes.stored (hn : 0 < n) {t : ℕ} (ht : t ≤ p.run.steps) :
    p.gauge.stored (T.state t) = (net lib).rawRun p.gauge p.schedule W v t := by
  rw [(h.simulate ht).1, Net.gauge_transport _ _ _ _ _ hn p.gauge_fits]

/-- At every draw, the two stored reads in RawEnergy give the actual
    valued VJP in the simulated cells, in the chosen signal units. -/
theorem Realizes.raw_vjp {t : ℕ} (ht : t ≤ p.run.steps) {c : Cert.Cert} {i : p.Key}
    (g : p.Gate c i) (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool)
    (u v' : ℝ) (j : Fin n) :
    let pr := g.pair x a ha b
    let R := (net lib).rawRow p.gauge p.schedule W v t
    Ops.mulElem (R (.row pr.1) u j) (R (.row pr.2) v' j) =
      u * v' * g.vt.vjpInput (g.env lib (T.state t)) (g.dy lib (T.state t)) b.toNat
        [x.val / p.run.seq, x.val % p.run.seq, p.width i * j.val + a.val] := by
  dsimp only
  rw [Net.gauge_row _ _ _ _ _ (Fin.pos j) p.gauge_fits, Net.gauge_row _ _ _ _ _ (Fin.pos j) p.gauge_fits,
    g.vjp lib (T.state t) x a ha b j, g.edge_eq lib (T.state t) x a ha b j, (h.simulate ht).1]
  simp only [pass_eq, observed, Ops.mulElem]
  ring

/-- At the coupled Gaussian-array initialization, the incoming row, other
    factor and VJP (and all other rows) are the trained program rows. -/
theorem Realizes.trained {t : ℕ} (ht : t ≤ p.run.steps)
    (Z : Idx ((net lib).nMat p.run.steps) n → ℝ)
    (hW : W = (net lib).W0 p.run.steps Z) (hv : v = (net lib).g0 p.run.steps Z)
    (a : p.Tag) :
    (T.cells t a).1 = (net lib).trainedW p.schedule p.run.steps Z t (.row a) := by
  rw [(h.simulate ht).2 a, hW, hv]
  rfl

/-- A cell is the decoder applied to the actual interleaved GenX execution. -/
theorem Realizes.decoded {t : ℕ} (ht : t ≤ p.run.steps)
    (Z : Idx ((net lib).nMat p.run.steps) n → ℝ)
    (hW : W = (net lib).W0 p.run.steps Z) (hv : v = (net lib).g0 p.run.steps Z)
    (a : p.Tag) (j : Fin n) :
    let N := net lib
    let H := p.run.steps
    (T.cells t a).1 j = N.decodeW p.schedule H t (.row a)
      (Programs.Outer.row Programs.Outer.ordM (N.kernelW p.schedule)
        (N.gvarsW p.schedule H Z) (2 * N.K H) le_rfl j) := by
  dsimp only
  rw [Net.decodeW_exec (wf lib) p.schedule ht, h.trained ht Z hW hv]

end Plan

/-- The order, optimizer and every layer come from this same solve.
    No port or link hypothesis for the front-end statement. -/
theorem compileOrderOpen_sound {c : Cert.Cert} {b : Stream} (hp : compileOrderOpen c = .ok b) :
    recipe c = .ok (b.header, .order b.order) ∧
    ∃ ss, graph c = .ok ss ∧
      (ss.mapIdxM fun i s => (bindOrder b.header b.order b.vocab s).mapError (atOp i s.g)) =
        .ok b.layers := by
  unfold compileOrderOpen at hp
  simp only [bind, Except.bind, pure, Except.pure] at hp
  split at hp <;> try contradiction
  rename_i ss hg
  split at hp <;> try contradiction
  rename_i a ha
  split at hp <;> try cases hp
  repeat first | contradiction | split at hp
  all_goals cases hp
  exact ⟨Netsor.mapError_ok.mp ha,ss,hg,by assumption⟩

/-- Every Order panel passes the concrete column bounds. Nat.any uses
    short-circuiting traversal; the finRange rewrite is proof-only. -/
private lemma Stream.in_range {b : Stream} (D : b.Windows) (t : b.Step) :
    (b.panel D t).run.ids.any (· ≥ b.vocab) = false ∧
    (b.panel D t).run.targets.any (· ≥ b.vocab) = false := by
  constructor <;> simp only [Column.any, Nat.any_eq_finRange_any, List.any_eq_false]
  · intro x _
    change ¬decide ((b.sample D t x).1 ≥ b.vocab) = true
    simp [Stream.sample]
  · intro x _
    change ¬decide ((b.sample D t x).2 ≥ b.vocab) = true
    simp [Stream.sample]

private lemma Stream.bind_panel {b : Stream} (D : b.Windows) (t : b.Step) {s : Site} {l : Layer}
    (ok : bindOrder b.header b.order b.vocab s = .ok l) :
    bindSite (b.panel D t).run s = .ok l := by
  have ⟨hx,hy⟩ := Stream.in_range D t
  unfold bindSite
  unfold bindOrder at ok
  have hd : bindPanel b.header.b1 b.header.b2 (b.order.sequences * b.header.seq) s =
      bindPanel (b.panel D t).run.b1 (b.panel D t).run.b2 (b.panel D t).run.ids.size s := rfl
  rw [hd] at ok
  simp only [bind, Except.bind, pure, Except.pure] at ok ⊢
  repeat' first | contradiction | split at ok
  all_goals simp_all

private lemma map_sites {f g : Nat → Site → Except String Layer}
    (step : ∀ i s l, f i s = .ok l → g i s = .ok l) {ss : Array Site} {ls : Array Layer}
    (ok : ss.mapIdxM f = .ok ls) : ss.mapIdxM g = .ok ls := by
  have go (xs : List Site) (acc : Array Layer) (ys : List Layer) :
      List.mapIdxM.go f xs acc = .ok ys → List.mapIdxM.go g xs acc = .ok ys := by
    induction xs generalizing acc with
    | nil => exact id
    | cons x xs ih =>
      rw [List.mapIdxM.go, List.mapIdxM.go]
      cases h : f acc.size x with
      | error => intro h; contradiction
      | ok l =>
        rw [step _ _ _ h]
        exact ih (acc.push l)
  cases ss with
  | mk xs =>
    rw [List.mapIdxM_toArray] at ok ⊢
    unfold List.mapIdxM at ok ⊢
    cases h : List.mapIdxM.go f xs #[] with
    | error => rw [h] at ok; contradiction
    | ok ys =>
      rw [go _ _ _ h]
      rw [h] at ok
      exact ok

/-- Not just WF and Poly: every step and every choice of windows passes
    exactly the fixed compiler's site checks, yielding the same layers. -/
theorem compileOrder_panels {c : Cert.Cert} {b : Stream} (hp : compileOrderOpen c = .ok b) :
    ∃ ss, graph c = .ok ss ∧ (∀ i : Fin ss.size, ss[i].g.param.isSome → Participates ss i.val) ∧
      ∀ D t, (ss.mapIdxM fun i s =>
        (bindSite (b.panel D t).run s).mapError (atOp i s.g)) = .ok b.layers := by
  obtain ⟨_,ss,hg,hl⟩ := compileOrderOpen_sound hp
  refine ⟨ss,hg,graph_participates hg,fun D t => map_sites ?_ hl⟩
  exact fun _ _ _ h => Netsor.mapError_ok.mpr (Stream.bind_panel D t (Netsor.mapError_ok.mp h))

namespace Stream.Closed

variable (b : Stream.Closed)

def atStep (D : b.family.Windows) (t : b.family.Step) : AdamCompile.Closed :=
  ⟨b.family.panel D t, b.linked⟩

def libraries (D : b.family.Windows) (δ : b.family.Floors) : Stream.Libraries D where
  floors := δ
  get := fun t => (b.atStep D t).library δ
  shared := fun _ => rfl

theorem regular (δ : b.family.Floors) (D : b.family.Windows) :
    let N := (Stream.batches D (b.libraries D δ)).union
    N.WF ∧ N.Poly := ⟨Batch.union_wf _,Batch.union_poly _⟩

/-- The extra panels in the union cannot leak held-out data into
    training. Equality of earlier windows suffices, not equality at k. -/
theorem train_prefix {n k : ℕ} (δ : b.family.Floors) (D D' : b.family.Windows)
    (hk : k ≤ b.family.header.steps) (h : ∀ t : b.family.Step, t.val < k → D t = D' t)
    (W : (b.family.panel D 0).Tile → Fin n → Fin n → ℝ)
    (v : (b.family.panel D 0).Tile → Fin n → ℝ) :
    Stream.train D (b.libraries D δ) W v k = Stream.train D' (b.libraries D' δ) W v k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    let t := Batch.index b.family.header.steps k
    let applyPanel (w : Fin b.family.order.sequences → b.family.Window)
        (S : (b.family.panel D 0).Weights n) : (b.family.panel D 0).Weights n :=
      Plan.update (p := b.family.panel (fun _ => w) t) (b.libraries (fun _ => w) δ t) S k
    have ht : t.val < k+1 := Nat.lt_succ_of_le (min_le_left _ _)
    exact congrArg₂ applyPanel (h t ht) (ih (by omega) fun d hd => h d (by omega))

end Stream.Closed

/-- Diagnostic success is either a fixed plan or a universally quantified
    family. A changing stream can never satisfy compileFixed. -/
theorem compile_sound {c : Cert.Cert} {z : Closed ⊕ Stream.Closed} (ok : compile c = .ok z) :
    match z with
    | .inl b => compileFixed c = .ok b ∧ ∀ δ, (b.net δ).WF ∧ (b.net δ).Poly
    | .inr b => compileOrderOpen c = .ok b.family ∧
        ∀ D δ, let N := (Stream.batches D (b.libraries D δ)).union
               N.WF ∧ N.Poly := by
  unfold compile at ok
  split at ok
  · cases h : compileFixed c with
    | error => simp [h, Functor.map, Except.map] at ok
    | ok b =>
      simp [h, Functor.map, Except.map] at ok
      subst z
      exact ⟨rfl, b.regular⟩
  · cases h : compileOrder c with
    | error => simp [h, Functor.map, Except.map] at ok
    | ok b =>
      simp [h, Functor.map, Except.map] at ok
      subst z
      refine ⟨?_, fun D δ => b.regular δ D⟩
      unfold compileOrder at h
      simp only [bind, Except.bind, pure, Except.pure] at h
      split at h <;> try contradiction
      rename_i hp
      split at h <;> try contradiction
      cases h
      exact hp

namespace Stream

open Plan TensorEngine.Rules

variable {b : Stream} (D : b.Windows) (L : Libraries D)

local notation "P" => b.panel D 0
local notation "B" => batches D L

/-- The order reader receives the global sample number (before rank
    slicing). Both columns are in range and drawn from one window, offset
    by one. No training step uses the terminal observation. -/
theorem sample_index (read : b.Reader) (probe : Fin b.order.sequences → b.Window)
    (t : b.Step) (ht : t.val < b.header.steps) (x : b.Pos) (hs : 0 < b.header.seq) :
    let w := read b.order.identity b.order.seed
      (t.val * b.order.sequences + x.val / b.header.seq)
    let j := x.val % b.header.seq
    b.sample (b.windows read probe) t x =
      ((w ⟨j, Nat.lt_succ_of_lt (Nat.mod_lt x.val hs)⟩).val,
       (w ⟨j+1, Nat.succ_lt_succ (Nat.mod_lt x.val hs)⟩).val) := by
  simp [sample, windows, ht]

/-- Choose either edge of a product in the tiled graph and resolve
    the OTHER operand by slot. No distinct-parent assumption. -/
theorem edge_eq {i : (P).Key} (hi : ((P).layer i).op = .mul) (slot : Bool)
    {k : Fin i.val} (parent : (P).parent i (!slot) = some k)
    (x : b.Pos) (a : (P).Col) {t : ℕ} {n} (Z : (B).Draw n) (j : Fin n) :
    let dy : (P).Row := .row (i,x,a,.cot)
    let other : (P).Row := .row ((P).up (i := i) k,x,a,.value)
    (cells D L Z t (i,x,a,.edge slot)).1 j =
      Ops.mulElem ((B).trainedW (P).schedule Z t dy j)
        ((B).trainedW (P).schedule Z t other j) := by
  intro dy other
  let d := Batch.index b.header.steps t
  let p := b.panel D d
  have hh : p.edge i x a slot = .row (.mul (p.incoming i x a)
      (p.input (r := p.back i+2) i (by unfold back; omega) (!slot) x a)) := by
    have h : (p.layer i).op = .mul := hi
    unfold edge
    dsimp only
    split <;> first | rfl | rename_i he; simp [h] at he
  have hk : p.parent i (!slot) = some k := parent
  dsimp only [dy, other]
  rw [← trained_eq, ← trained_eq]
  dsimp only [cells]
  erw [Plan.pass, code, hh]
  simp only [input, hk, Line.exec, E.value, incoming]
  rfl

/-- The same edge read through rawRun at arbitrary signal units. -/
theorem raw_edge {i : (P).Key} (hi : ((P).layer i).op = .mul) (slot : Bool)
    {k : Fin i.val} (parent : (P).parent i (!slot) = some k)
    (x : b.Pos) (a : (P).Col) {t : ℕ} (ht : t ≤ b.header.steps) {n} (Z : (B).Draw n) (j : Fin n) (u v : ℝ) :
    let dy : (P).Row := .row (i,x,a,.cot)
    let other : (P).Row := .row ((P).up (i := i) k,x,a,.value)
    let R := (B).rawRow (P).schedule (P).gauge Z t
    Ops.mulElem (R dy u j) (R other v j) = u * v * (cells D L Z t (i,x,a,.edge slot)).1 j := by
  intro dy other R
  have he (e : (P).Row) (z : ℝ) : R e z j = z * (B).trainedW (P).schedule Z t e j := by
    unfold R
    rw [Batch.rawRow_eq _ _ _ (P).gauge_fits ht, Batch.trained_eq _ _ ht,
      Net.gauge_row _ _ _ _ _ (Fin.pos j) (Batch.units_fit _ (P).gauge_fits)]
    rfl
  rw [he, he, edge_eq D L hi slot parent x a Z j]
  dsimp only [dy, other, Ops.mulElem]
  ring

theorem edge_limit {i : (P).Key} (hi : ((P).layer i).op = .mul) (slot : Bool)
    {k : Fin i.val} (parent : (P).parent i (!slot) = some k)
    (x : b.Pos) (a : (P).Col) {t : ℕ} (ht : t ≤ b.header.steps) :
    let dy : (P).Row := .row (i,x,a,.cot)
    let other : (P).Row := .row ((P).up (i := i) k,x,a,.value)
    let N := (B).union
    ∃ C : ℝ, RowStats (M := N.nMat b.header.steps)
        (fun _ Z j => (cells D L Z t (i,x,a,.edge slot)).1 j ^ 2) C ∧
      (0 < C ↔ ∃ ξ, (B).limitW (P).schedule t dy ξ ≠ 0 ∧
        (B).limitW (P).schedule t other ξ ≠ 0) := by
  intro dy other N
  obtain ⟨_,hs,hp⟩ := (B).mul_backward_limitW (P).schedule ht
    (dy := dy) (gate := other) trivial trivial
  refine ⟨_, ?_, hp⟩
  simp_rw [edge_eq D L hi slot parent x a]
  exact hs

/-- The two rule-language readings, in stored coordinates, on the same
    selected product, including all earlier batches' AdamW steps. -/
theorem readings {i : (P).Key} (_hi : ((P).layer i).op = .mul)
    {l r : Fin i.val} (_hl : (P).parent i false = some l) (_hr : (P).parent i true = some r)
    {op : OpInfo} (_ho : Rules.Protocol.opInfo ((P).layer i).g.fields = .ok op) (hk : op.kind = "mul")
    (x : b.Pos) (a : (P).Col) {t : ℕ} (ht : t ≤ b.header.steps)
    (A : Finset String) (ray : String → ℝ) (g u v : Exp) (p : Option ParamScales)
    (factor : Option Exp) (assumptions : Assumptions) (effects : Effects) :
    let dy : (P).Row := .row (i,x,a,.cot)
    let left : (P).Row := .row ((P).up (i := i) l,x,a,.value)
    let right : (P).Row := .row ((P).up (i := i) r,x,a,.value)
    ∃ ml mr, (backward op [u,v] g p factor assumptions).run effects = .ok ([some ml,some mr],effects) ∧
      (B).RawEnergy (P).schedule (P).gauge A ray t dy right g v ml ∧
      (B).RawEnergy (P).schedule (P).gauge A ray t dy left g u mr := by
  intro dy left right
  exact (B).raw_mul_backward_rule (P).schedule (P).gauge (P).gauge_fits ht A ray
    (dy := dy) (u := left) (v := right) trivial trivial trivial op hk g u v p factor assumptions effects

end Stream

end TensorEngine.Core.AdamCompile

/- Two updates of the same product/CE plan on disjoint vocabulary
   windows. The second update sees an embedding untouched except for
   decay, and the SAME readout's gradient changes sign. -/
namespace TensorEngine.Core.AdamCompile.Changing

open Plan Programs
open private Moving.layers from TensorEngine.Proofs.Core.AdamCompileMoving

variable (md : Cert.GOp)

private def problem : Stream.Closed :=
  let b : Stream := ⟨⟨1/2,1/2,2,1,![1,1]⟩, ⟨"",1,1,by decide⟩, 2, by decide, Moving.layers md, by
    norm_num [Header.valid, Header.fill, ready, Moving.layers]
    intro i
    fin_cases i <;> norm_num [Group.eps]⟩
  ⟨b,by rfl⟩

private def data : (problem md).family.Windows := fun t _ _ => if t.val = 0 then (0 : Fin 2) else (1 : Fin 2)

local notation "L" => Stream.Closed.libraries (problem md) (data md) (fun _ => Subtype.mk 1 one_pos)
local notation "P" => Stream.panel (Stream.Closed.family (problem md)) (data md) 0

private def key (k : Fin 3) : (P).Key := k
private def ch (k : Fin 3) : (P).Col := k
private def pos : (P).Pos := (0 : Fin 1)
private def output : (P).Tile := (key md 2,ch md 1,ch md 0)
private def unused : (P).Tile := (key md 0,ch md 1,ch md 0)

variable {n : ℕ}

private def vectors (k : (P).Tile) (_ : Fin n) : ℝ := if k.1.val = 0 then 1 else 0

private def state (n : ℕ) (t : ℕ) : (P).Weights n :=
  Stream.train (data md) L 0 (vectors md) t

private def row (j : Fin n) (t : Fin 3) (k a : Fin 3) (ph : Phase 3) :=
  (Plan.pass (L t) (state md n t.val) (key md k,pos md,ch md a,ph)).1 j

private lemma fresh (j : Fin n) : (state md n 1).w (unused md) j = 99/100 := by
  let g := gradient (L 0) (state md n 0) false (unused md) j j / n
  have hz : g = 0 := by
    unfold g gradient
    erw [Fin.sum_univ_one]
    change (((0 : Rat) : ℝ) * ((0 : Rat) : ℝ)) / n = 0
    norm_num
  let rate := (((1/5) / 2 : Rat) : ℝ) * ((1 : Rat) : ℝ)
  let m := ((1/2 : Rat) : ℝ)
  change (1 - rate * (((1/20) * 2 : Rat) : ℝ)) * 1 - rate *
    Training.adamUpd m m ((((1/2) * 2 : Rat) : ℝ) / n) 1
      (m * 0 + (1 - m) * g) (m * 0 + (1 - m) * (g * g)) = 99/100
  rw [hz]
  norm_num [rate, Training.adamUpd]

set_option maxHeartbeats 800000 in
private lemma emb (j : Fin n) (t : Fin 3) (ht : t.val < 2) : 0 < row md j t 0 0 .value := by
  unfold row
  erw [Plan.pass]
  simp only [code, forward, Line.exec]
  change 0 < Plan.E.value _ _ _ _ (Plan.scale _ (Plan.total _ _))
  simp only [Plan.scale, Plan.total, Plan.E.value, Ops.mulElem]
  erw [Fin.sum_univ_three]
  fin_cases t
  · change 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) * (1 + ((0 : Rat) : ℝ) + ((0 : Rat) : ℝ))
    norm_num
  · change 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) *
      (((0 : Rat) : ℝ) + (state md n 1).w (unused md) j + ((0 : Rat) : ℝ))
    rw [fresh]
    norm_num
  · contradiction

private lemma product (j : Fin n) (t : Fin 3) (ht : t.val < 2) : 0 < row md j t 1 0 .value := by
  unfold row
  erw [Plan.pass]
  exact mul_pos (emb md j t ht) (emb md j t ht)

private lemma loss (j : Fin n) : 0 < row md j 0 2 1 .cot ∧ row md j 1 2 1 .cot < 0 := by
  let logits (t : Fin 3) := fun a : Fin 3 => (Plan.pass (L t) (state md n t.val)
    (key md 2,pos md,a,.aux (P).zero)).2
  unfold row
  erw [Plan.pass, Plan.pass]
  change 0 < ((1 / 1 : Rat) : ℝ) * (Ops.causalSoftmaxRow (ch md 1) (logits 0) (ch md 1) - 0) ∧
    ((1 / 1 : Rat) : ℝ) * (Ops.causalSoftmaxRow (ch md 1) (logits 1) (ch md 1) - 1) < 0
  norm_num only [div_one, Rat.cast_one, one_mul, sub_zero, sub_neg]
  refine ⟨softmax_diag_pos _ _, ?_⟩
  change Ops.causalSoftmaxRow (1 : Fin 3) (logits 1) 1 < 1
  erw [Ops.causalSoftmaxRow_eq, Fin.sum_univ_three]
  simp only [show (0 : Fin 3) ≤ 1 by decide, le_refl, show ¬ (2 : Fin 3) ≤ 1 by decide, ↓reduceIte,
    add_zero]
  exact (div_lt_one (by positivity)).mpr (lt_add_of_pos_left _ (Real.exp_pos _))

private def grad (j : Fin n) (t : Fin 3) :=
  gradient (L t) (state md n t.val) false (output md) j j / n

private lemma signs (j : Fin n) : 0 < grad md j 0 ∧ grad md j 1 < 0 := by
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos j
  have hs : 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) := by norm_num
  unfold grad gradient
  erw [Fin.sum_univ_one, Fin.sum_univ_one]
  exact ⟨div_pos (mul_pos (loss md j).1 (mul_pos hs (product md j 0 (by decide)))) hn,
    div_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (loss md j).2
      (mul_pos hs (product md j 1 (by decide)))) hn⟩

/-- Both batches contribute strictly to the final second EMA at every
    replication, even though their gradients have opposite signs. -/
theorem two_steps (j : Fin n) :
    0 < grad md j 0 ∧ grad md j 1 < 0 ∧
    ((state md n 2).vec (output md)).second j 0 =
      (grad md j 0)^2 / 4 + (grad md j 1)^2 / 2 := by
  refine ⟨(signs md j).1,(signs md j).2,?_⟩
  let m := ((1/2 : Rat) : ℝ)
  change m * (m * 0 + (1-m) * (grad md j 0 * grad md j 0)) +
    (1-m) * (grad md j 1 * grad md j 1) = _
  norm_num [m]
  ring

end TensorEngine.Core.AdamCompile.Changing
