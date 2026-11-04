/- t fixed steps. The cumulative update `U` over the t steps is an abstract random object known through its
   declaration (`UpdateDecl`: moments with explicit constants, cross terms of two changes). A tensor's abstract value
   is its init certificate and a change certificate whose exponents are the engine's change channels (`changeNode`,
   one op of `solve._propagate`), bounding the change's k-th moment by the sum over channels. The moment order and
   cross terms a node needs are derived from how its inputs combine (`needs`); a missing moment gives UNKNOWN.
   Soundness is `graph_soundV` again (`absint_step_sound`); without stream ops the exponents are the engine's sweep
   (`absint_step_sweep`). -/
import TensorEngine.AbsInt.Compose
import TensorEngine.Proofs.RuleCheck.ChannelGraph
import TensorEngine.Rules.Sweep

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

/-- The declared cumulative update: each parameter's k-th moment (exponent and constant), and the cross term of the
    changes of two named tensors (p14 §6.1: mean and covariance bound neither a product of updated tensors, which
    needs order 4, nor the energy of a sum of two changes, which needs their cross term). -/
structure UpdateDecl where
  moment : String → ℕ → Option (Exp × ℝ)
  cross : ℕ → ℕ → Option (Exp × ℝ)

/-- The update's entries: parameter `p` at `N` has `size p N` entries, entry `j` of the draw `ω` being `val p N ω j`. -/
structure Update (Ω : Type*) where
  size : String → ℝ → ℕ
  val : String → ℝ → Ω → ℕ → ℝ

/-- A tensor at init (`v0`) and at step t (`vt`), of size `dim`. -/
structure Tensor (Ω : Type*) where
  dim : ℝ → ℕ
  v0 : ℝ → Ω → ℕ → ℝ
  vt : ℝ → Ω → ℕ → ℝ

/-- Tensor `i` of the init network `X0` and the step-t network `X`. -/
def Tensor.of {Ω : Type*} (X0 X : Net Ω) (i : ℕ) : Tensor Ω := ⟨X0.dim i, X0.val i, X.val i⟩

/-- A change certificate: the change's exponent per engine channel (shared, local, prop, prop_grown; `none`: none),
    the moment order `k` it bounds, explicit constants and threshold, and stated assumptions. -/
structure DCert where
  chans : Option Exp × Option Exp × Option Exp × Option Exp
  order : ℕ
  hi : ℝ
  lo : Option ℝ
  N0 : ℝ
  stated : List String := []

/-- A tensor's step-t certificate: init and change. -/
abbrev StepCert := Cert × DCert

/-- Its exponents as the engine's `ChangeVal`. -/
def StepCert.val (c : StepCert) : ChangeVal := (c.1.exp, c.2.chans)

/-- Whether the change is nonzero in some channel. -/
def DCert.changed (c : DCert) : Bool :=
  c.chans.1.isSome || c.chans.2.1.isSome || c.chans.2.2.1.isSome || c.chans.2.2.2.isSome

/-- How a kind's output change combines its inputs' changes and its parameter's update, for moment orders: a sum, a
    product, or a map of one input (a kind not listed: no moment rule, UNKNOWN). -/
inductive Combine
  | sum
  | product
  | unary

def combine (kind : String) : Option Combine :=
  if kind ∈ ["add", "concat", "bias", "offset", "residual", "stream"] then some .sum
  else if kind ∈ ["mul", "linear", "contract", "gain", "grouped"] then some .product
  else if kind ∈ ["scale", "reshape", "expand", "stop_gradient", "spatial_pool", "depth_stack"] then some .unary
  else none

/-- The moment order each change contribution needs for an output moment of order `k`, given `m` contributions
    (changed inputs and a live parameter): a product of `m ≥ 2` needs order `m k` of each (Hölder), else `k`. -/
def needs (c : Combine) (k m : ℕ) : ℕ := if c matches .product ∧ 2 ≤ m then m * k else k

variable {Ω : Type*}

/-- An op at step t: its init node, the op executed with the weights `W0 + U` (`execT U`), the moment order its
    change certificate bounds, and its change's constant map. -/
structure StepNode (Ω : Type*) extends Node Ω where
  execT : Update Ω → ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ
  order : ℕ := 2
  κΔ : UpdateDecl → List StepCert → ℝ × Option ℝ × ℝ

/-- The node's parameter, if it is updated (`paramName`, with an update scale). -/
def StepNode.live (n : StepNode Ω) : Option String :=
  if (n.op.p.bind (·.mu)).isSome then n.op.op.paramName else none

/-- The engine's change rule for the node (`changeNode`: forward max and channels' maxes). -/
def StepNode.rule (n : StepNode Ω) : VNode ChangeVal := changeNode n.op.op n.op.inputs n.op.p n.op.ctx

/-- The first moment the node's change transfer needs that is missing (`none`: all present): every input's change
    certificate is of the order the node needs (its own when nothing changes; another order bounds neither the
    moment's integrability below the certificate's threshold nor, without Lyapunov, its size), a live parameter's
    declared. -/
def StepNode.missing (d : UpdateDecl) (n : StepNode Ω) (cs : List StepCert) : Option String :=
  let changed := cs.filter (·.2.changed)
  let m := changed.length + if n.live.isSome then 1 else 0
  match if m = 0 then some n.order else (combine n.op.op.kind).map (needs · n.order m) with
  | none => some s!"{n.op.op.kind}: no moment rule for its change"
  | some k =>
    if cs.any (·.2.order != k) then some s!"{n.op.op.kind}: moment {k} of an input"
    else n.live.bind fun p => if (d.moment p k).isSome then none else some s!"moment {k} of the update of {p}"

/-- Whether a two-sided change bound is derivable: one change contribution, or a sum of changed inputs (no live
    parameter) whose every pair's cross term is declared. -/
def StepNode.twoSided (d : UpdateDecl) (n : StepNode Ω) (cs : List StepCert) : Bool :=
  let changed := (n.op.inputs.zip cs).filter (·.2.2.changed)
  let m := changed.length + if n.live.isSome then 1 else 0
  m ≤ 1 || (combine n.op.op.kind matches some .sum) && n.live.isNone &&
    changed.all fun a => changed.all fun b => (d.cross a.1 b.1).isSome

/-- The node's step certificate from known inputs: the engine's exponents, the node's constants (the change's lower
    constant only when two-sided), stated assumptions. -/
def StepNode.certify (d : UpdateDecl) (n : StepNode Ω) (cs : List StepCert) : Option StepCert :=
  (n.rule.rule (cs.map StepCert.val)).map fun (f, chans) =>
    let st := (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
    let k := n.κΔ d cs
    (Cert.of f (n.κ (cs.map (·.1))) st,
      ⟨chans, n.order, k.1, if n.twoSided d cs then k.2.1 else none, k.2.2, st⟩)

/-- The step transfer: UNKNOWN if an input is, a needed moment is missing, or the rule fails. -/
def StepNode.transfer (d : UpdateDecl) (n : StepNode Ω) (vs : List (Except String StepCert)) :
    Except String StepCert := do
  let cs ← vs.mapM id
  if let some m := n.missing d cs then throw m
  match n.certify d cs with
  | some c => pure c
  | none => throw s!"{n.op.op.kind}: the change rule fails"

/-- The abstract values of a graph's tensors at step t (the known inputs `env` first). -/
def stepRun (d : UpdateDecl) (env : List StepCert) (nodes : List (StepNode Ω)) :
    Option (List (Except String StepCert)) :=
  propagateV (env.map .ok) (nodes.map fun n => ⟨n.op.inputs, fun vs => some (n.transfer d vs)⟩)

/-- The change's k-th moment `Σ_j |Δ_j|^k / dim`. -/
noncomputable def dmom (k : ℕ) (t : Tensor Ω) (N : ℝ) (ω : Ω) : ℝ :=
  (∑ j ∈ Finset.range (t.dim N), |t.vt N ω j - t.v0 N ω j| ^ k) / t.dim N

theorem StepNode.transfer_ok {d : UpdateDecl} {n : StepNode Ω} {vs : List (Except String StepCert)} {c : StepCert}
    (h : n.transfer d vs = .ok c) : ∃ cs, vs = cs.map .ok ∧ n.missing d cs = none ∧ n.certify d cs = some c := by
  unfold StepNode.transfer at h
  cases hcs : vs.mapM id with
  | error m => simp [hcs, bind, Except.bind] at h
  | ok cs =>
    refine ⟨cs, mapM_ok_eq hcs, ?_⟩
    cases hm : n.missing d cs <;> cases hc : n.certify d cs <;>
      simp [hcs, hm, hc, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h ⊢
    exact h

theorem changeNode_rule (op : OpInfo) (inputs : List ℕ) (p : Option ParamScales) (ctx : Ctx)
    (vs : List ChangeVal) : (changeNode op inputs p ctx).rule vs =
      (nodeRun true op p ctx vs).map fun v => (v.1, maxList v.2.1, maxList v.2.2.1, maxList v.2.2.2.1,
        maxList v.2.2.2.2) := by
  simp only [changeNode, nodeRun]
  cases (forward op (vs.map (·.1)) p ctx).run {} with
  | error => rfl
  | ok fr =>
    cases (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1))
      (vs.map (·.2.2.2.2)) p ctx).run {} with
    | error => rfl
    | ok dr =>
      obtain ⟨fts, fe⟩ := fr
      obtain ⟨⟨tS, tL, tP, tG⟩, de⟩ := dr
      simp only [Bool.not_true, Bool.false_or]
      split_ifs <;> simp [Option.map_map, Function.comp_def]

/-- Without stream ops, the engine's sweep (`solve._propagate`) is the propagation of the ops' change nodes, the
    streams unchanged. -/
theorem sweep_eq_propagateV (S : Streams) : ∀ (ops : List FOp) (env : List ChangeVal),
    sweep true (ops.map fun o => ⟨o.op, o.inputs, o.p, o.ctx, none⟩) env S =
      (propagateV env (ops.map fun o => changeNode o.op o.inputs o.p o.ctx)).map (·, S) := by
  intro ops
  induction ops with
  | nil => intro env; rfl
  | cons o ops ih =>
    intro env
    simp only [sweep, List.map_cons, List.foldlM_cons] at ih ⊢
    have hin : (changeNode o.op o.inputs o.p o.ctx).inputs = o.inputs := rfl
    simp only [sweepOp, propagateV, Option.bind_eq_bind, changeNode_rule, hin]
    cases o.inputs.mapM (env[·]?) with
    | none => simp
    | some vs =>
      cases hn : nodeRun true o.op o.p o.ctx vs with
      | none => simp [hn]
      | some v => simp [hn, ih]

/-- **The step exponents are the engine's.** When no tensor is UNKNOWN, the run's exponents are the propagation of
    the engine's change nodes and, for a graph without stream ops, `solve._propagate`'s sweep (any streams `S`). -/
theorem absint_step_sweep (d : UpdateDecl) (nodes : List (StepNode Ω)) (env : List StepCert)
    (final : List (Except String StepCert)) (h : stepRun d env nodes = some final)
    (hknown : ∀ v ∈ final, ∃ c, v = .ok c) (S : Streams) :
    ∃ vals, sweep true (nodes.map fun n => ⟨n.op.op, n.op.inputs, n.op.p, n.op.ctx, none⟩) (env.map StepCert.val) S =
      some (vals, S) ∧ List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.val = e) final vals := by
  have := sweep_eq_propagateV S (nodes.map (·.op)) (env.map StepCert.val)
  simp only [List.map_map, Function.comp_def] at this
  rw [this]
  let R := fun (v : Except String StepCert) (e : ChangeVal) => ∃ c, v = .ok c ∧ c.val = e
  have hnodes : List.Forall₂ (fun n n' => n'.inputs = n.inputs ∧ ∀ vs ws v, List.Forall₂ R vs ws →
      n.rule vs = some v → (∃ w, R v w) → ∃ w, n'.rule ws = some w ∧ R v w)
      (nodes.map fun n => (⟨n.op.inputs, fun vs => some (n.transfer d vs)⟩ : VNode _))
      (nodes.map fun n => changeNode n.op.op n.op.inputs n.op.p n.op.ctx) := by
    rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    refine List.forall₂_same.mpr fun n _ => ⟨rfl, fun vs ws v hR hv hvk => ?_⟩
    simp only [Option.some.injEq] at hv
    subst hv
    obtain ⟨_, c, hc, -⟩ := hvk
    obtain ⟨cs, rfl, -, hcert⟩ := StepNode.transfer_ok hc
    rw [List.forall₂_map_left_iff] at hR
    have hws : ws = cs.map StepCert.val := by
      clear hcert hc
      induction hR with
      | nil => rfl
      | cons h _ ih => obtain ⟨_, h1, h2⟩ := h; cases h1; simp [h2, ih]
    subst hws
    unfold StepNode.certify at hcert
    cases he : n.rule.rule (cs.map StepCert.val) with
    | none => simp [he] at hcert
    | some e =>
      simp only [he, Option.map_some, Option.some.injEq] at hcert
      exact ⟨e, he, c, hc, by rw [← hcert]; rfl⟩
  have henv : List.Forall₂ R (env.map .ok) (env.map StepCert.val) := by
    rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    exact List.forall₂_same.mpr fun c _ => ⟨c, rfl, rfl⟩
  obtain ⟨vals, hv, hF⟩ := propagateV_sim R _ _ _ final _ hnodes h
    (fun v hv => let ⟨c, hc⟩ := hknown v hv; ⟨c.val, c, hc, rfl⟩) henv
  exact ⟨vals, by rw [hv]; rfl, hF⟩

variable [MeasurableSpace Ω] (A : Finset String) (r : String → ℝ) (asm : String → Prop)

/-- The update has its declared moments: `E Σ_j |U_j|^k / size ≤ C N^(k val e)`, integrable. -/
def UpdateDecl.MomentSat (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω) : Prop :=
  ∀ p k e C, d.moment p k = some (e, C) → ∀ N : ℝ, 1 ≤ N →
    Integrable (fun ω => (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ k) / U.size p N) μ ∧
    ∫ ω, (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ k) / U.size p N ∂μ ≤ C * N ^ ((k : ℝ) * val A r e)

/-- The changes of two tensors of equal size have cross term `|E Σ_j Δa_j Δb_j / dim| ≤ C N^(2 val e)`. -/
def CrossBound (μ : Measure Ω) (a b : Tensor Ω) (e : Exp) (C : ℝ) : Prop :=
  (∀ N, a.dim N = b.dim N) ∧ ∀ N : ℝ, 1 ≤ N →
    |∫ ω, (∑ j ∈ Finset.range (a.dim N), (a.vt N ω j - a.v0 N ω j) * (b.vt N ω j - b.v0 N ω j)) / a.dim N ∂μ| ≤
      C * N ^ (2 * val A r e)

/-- The declared cross terms among the tensors `ins` hold. -/
def UpdateDecl.CrossSat (d : UpdateDecl) (μ : Measure Ω) (ins : List (ℕ × Tensor Ω)) : Prop :=
  ∀ a ∈ ins, ∀ b ∈ ins, ∀ e C, d.cross a.1 b.1 = some (e, C) → CrossBound A r μ a.2 b.2 e C

/-- The channels' scale at order k: `Σ_channels N^(k val e)`. -/
noncomputable def chanSum (c : DCert) (N : ℝ) : ℝ :=
  ([c.chans.1, c.chans.2.1, c.chans.2.2.1, c.chans.2.2.2].filterMap id |>.map fun e =>
    N ^ ((c.order : ℝ) * val A r e)).sum

/-- The change lies within `c`: given its stated assumptions, its `c.order`-th moment is integrable and, beyond
    `N0`, within `lo` and `hi` times the channels' scale. -/
def DConc (μ : Measure Ω) (t : Tensor Ω) (c : DCert) : Prop :=
  (∀ s ∈ c.stated, asm s) → (∀ N : ℝ, 1 ≤ N → Integrable (dmom c.order t N) μ) ∧ (∀ l, c.lo = some l → 0 < l) ∧
    ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → ∫ ω, dmom c.order t N ω ∂μ ≤ c.hi * chanSum A r c N ∧
      ∀ l, c.lo = some l → l * chanSum A r c N ≤ ∫ ω, dmom c.order t N ω ∂μ

/-- A tensor lies within its step-t value (UNKNOWN: trivially). -/
def StepConc (μ : Measure Ω) (t : Tensor Ω) : Except String StepCert → Prop
  | .ok c => Conc A r asm μ t.dim t.v0 c.1 ∧ DConc A r asm μ t c.2
  | .error _ => True

/-- Local soundness at step t, on the node's own data: when the update has its declared moments and its inputs
    (with their tensor indices) their declared cross terms, inputs within `cs` with no needed moment missing give an
    output (of size `outDim`, run at init and with `W0 + U`) within the node's certificate. -/
def StepNode.LocalSound (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω) (n : StepNode Ω)
    (ins : List (ℕ × Tensor Ω)) (outDim : ℝ → ℕ) : Prop :=
  d.MomentSat A r μ U → d.CrossSat A r μ ins → ∀ cs c,
    List.Forall₂ (fun t c => StepConc A r asm μ t.2 (.ok c)) ins cs → n.missing d cs = none →
      n.certify d cs = some c →
      StepConc A r asm μ ⟨outDim, fun N ω => n.exec N ω (ins.map (·.2.v0 N ω)),
        fun N ω => n.execT U N ω (ins.map (·.2.vt N ω))⟩ (.ok c)

variable {A r asm}

/-- **The engine's rules compose soundly over t steps.** For a graph executed at init by `X0` and at step t by `X`
    (weights `W0 + U`), the update having its declared moments and the tensors their declared cross terms, each node
    locally sound and the inputs within their values: every tensor's init and change lie within its abstract value
    (UNKNOWN: trivially). -/
theorem absint_step_sound (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω) (hU : d.MomentSat A r μ U)
    (X0 X : Net Ω) (hX : ∀ a b e C, d.cross a b = some (e, C) → CrossBound A r μ (.of X0 X a) (.of X0 X b) e C)
    (nodes : List (StepNode Ω)) (env : List StepCert) (final : List (Except String StepCert))
    (h : stepRun d env nodes = some final)
    (henv : ∀ i (hi : i < env.length), StepConc A r asm μ (.of X0 X i) (.ok env[i]))
    (hcomp0 : ∀ k (hk : k < nodes.length), X0.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs (nodes[k].execT U))
    (hloc : ∀ k (hk : k < nodes.length), nodes[k].LocalSound A r asm d μ U
      (nodes[k].op.inputs.map fun j => (j, .of X0 X j)) (X0.dim (env.length + k))) :
    ∀ i (hi : i < final.length), StepConc A r asm μ (.of X0 X i) final[i] := by
  refine graph_soundV (fun i v => StepConc A r asm μ (.of X0 X i) v) id _ _ final h
    (fun i hi => by simp only [List.getElem_map]; exact henv i (by simpa using hi)) fun k hk vs v hv hvs => ?_
  simp only [List.length_map] at hk
  simp only [List.getElem_map, Option.some.injEq, List.map_id, id, List.length_map] at hv hvs ⊢
  subst hv
  cases ht : nodes[k].transfer d vs with
  | error m => trivial
  | ok c =>
    obtain ⟨cs, rfl, hm, hc⟩ := StepNode.transfer_ok ht
    rw [List.forall₂_map_right_iff] at hvs
    have hout : Tensor.of X0 X (env.length + k) = ⟨X0.dim (env.length + k),
        fun N ω => nodes[k].exec N ω ((nodes[k].op.inputs.map fun j => (j, Tensor.of X0 X j)).map (·.2.v0 N ω)),
        fun N ω => nodes[k].execT U N ω ((nodes[k].op.inputs.map fun j => (j, Tensor.of X0 X j)).map
          (·.2.vt N ω))⟩ := by
      simp only [Tensor.of, Tensor.mk.injEq, true_and]
      constructor <;> funext N ω <;> simp [hcomp0 k hk N ω, hcomp k hk N ω, Function.comp_def]
    rw [hout]
    refine hloc k hk hU (fun a ha b hb e C he => ?_) cs c ?_ hm hc
    · obtain ⟨i, -, rfl⟩ := List.mem_map.mp ha
      obtain ⟨j, -, rfl⟩ := List.mem_map.mp hb
      exact hX i j e C he
    · rw [List.forall₂_map_left_iff]
      exact hvs

/-- A precondition at step t, on the ray, the declaration, the node, the law, the update, its inputs (with their
    tensor indices) and its output's size. -/
abbrev StepPrecond (Ω : Type*) [MeasurableSpace Ω] :=
  Finset String → (String → ℝ) → UpdateDecl → StepNode Ω → Measure Ω → Update Ω → List (ℕ × Tensor Ω) →
    (ℝ → ℕ) → Prop

/-- Kind `kind`'s step transfer is locally sound wherever `pre` holds. -/
def StepKindSound (kind : String) (pre : StepPrecond Ω) : Prop :=
  ∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) → ∀ (asm : String → Prop) d n μ U ins od,
    n.op.op.kind = kind → pre A r d n μ U ins od → n.LocalSound A r asm d μ U ins od

/-- **Step-t soundness from per-kind obligations.** -/
theorem absint_step_of_kinds (hr : ∀ a, 0 ≤ r a) (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω)
    (hU : d.MomentSat A r μ U) (X0 X : Net Ω)
    (hX : ∀ a b e C, d.cross a b = some (e, C) → CrossBound A r μ (.of X0 X a) (.of X0 X b) e C)
    (nodes : List (StepNode Ω)) (env : List StepCert) (final : List (Except String StepCert))
    (h : stepRun d env nodes = some final)
    (henv : ∀ i (hi : i < env.length), StepConc A r asm μ (.of X0 X i) (.ok env[i]))
    (hcomp0 : ∀ k (hk : k < nodes.length), X0.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs (nodes[k].execT U))
    (hkind : ∀ k (hk : k < nodes.length), ∃ pre, StepKindSound nodes[k].op.op.kind pre ∧
      pre A r d nodes[k] μ U (nodes[k].op.inputs.map fun j => (j, .of X0 X j)) (X0.dim (env.length + k))) :
    ∀ i (hi : i < final.length), StepConc A r asm μ (.of X0 X i) final[i] :=
  absint_step_sound d μ U hU X0 X hX nodes env final h henv hcomp0 hcomp fun k hk =>
    let ⟨_, hs, hp⟩ := hkind k hk
    hs A r hr asm d _ μ U _ _ rfl hp

end TensorEngine.AbsInt
