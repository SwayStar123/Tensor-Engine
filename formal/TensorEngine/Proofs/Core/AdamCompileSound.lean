/- Interface to rectangular execution and the trainer. Compare *local*
   forward/reverse equations, initialization and one normalized step, not
   trajectories or limits. In particular a matrix-gradient sum runs over
   the actual tokens and an update reads the entire pre-update panel. -/
import TensorEngine.Proofs.Core.AdamCompileGate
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

private def param (name divisor : String) :=
  " groups=0 law=gaussian execTranspose=0 tokenCount=2 tokenPowers=1 adGroup=1:1/10:1" ++
  " adBase=2:1/5:1/2:1/20 adGauge=2:1/2:" ++ divisor ++
  " adInit=normal adDecay=1/10 adBetas=9/10:19/20 adStep=adam:1:1:1:0 pname=" ++ name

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
    "op 0 kind=linear in=id enc=one_hot adLookup=scatter:-:0:0 out=x vd=_;_;1;w:1" ++ param "E" "0" ++ dense v d "f2" "n1",
    "op 1 kind=linear in=x out=u" ++ grow ++ param "U" "1/2" ++ dense d h "n1" "n2",
    "op 2 kind=act fn=silu in=u out=a vd=_;_;w:1" ++ body "2 in 0 3 0 1 2 co 3 0 1 2 silu 1 0 1 1 1 n2 2 1 n2 2 2 _ _",
    "op 3 kind=linear in=x out=b" ++ grow ++ param "V" "1/2" ++ dense d h "n1" "n2",
    "op 4 kind=mul in=a;b out=z vd=_;_;w:1" ++
      body "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 mul 2 0 1 2 2 1 n2 2 1 n2 2 1 n2 2 3 _ _ _",
    "op 5 kind=linear in=z out=y" ++ grow ++ param "W" "1/2" ++ dense h d "n2" "n1",
    "op 6 kind=linear in=y out=f vd=_;_;w:1;1 loss=1 seed=1 lossLaw=cross_entropy lossDim=2 adReduction=sum:mean:mean" ++
      param "R" "1" ++ dense d v "n1" "f2",
    "axis w", "assume gs=training adRun=adam:9/10:19/20:3:2:0,1:1,0 adSchedule=1/2,1,1/4 adBatch=- adClip=- adSetup=- adUnscaled=-",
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
open private floorProbe from TensorEngine.Core.AdamCompile

/-- A bound lookup uses unweighted scatter-add, not just one-hot forward. -/
theorem bindSite_lookup {r : Run} {s : Site} {l : Layer}
    (ok : bindSite r s = .ok l) (op : s.op = .lookup) :
    str s.g.fields "adLookup" = "scatter:-:0:0" := by
  by_contra bad
  unfold bindSite at ok
  simp only [bind, Except.bind, op, beq_self_eq_true, bne_iff_ne, Bool.true_and] at ok
  split at ok <;> try contradiction
  rw [ite_eq_left bad] at ok
  contradiction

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
theorem compile_sound {c : Cert.Cert} {b : Closed} (ok : compile c = .ok b) :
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

end TensorEngine.Core.AdamCompile
