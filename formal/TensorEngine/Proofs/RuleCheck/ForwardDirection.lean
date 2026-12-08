/- The init-direction channel's sweep (`sweepWithForwardDirection`, run by `rulecheck`'s `sweep` query and compared
   with solve) on a graph without it: no op's parameter step multiplies an init write (`forwardDirectionUpdate`) and
   no input carries an init-direction change. There it is the four-channel `sweep` the soundness theorems are about
   (`evaluate_sound`), each value's init-direction channel none. -/
import TensorEngine.Proofs.RuleCheck.Sweep

namespace TensorEngine.Rules

/-- A shared change joined with absent init-direction changes is itself. -/
theorem zipWith_maxList_none (dS dF : List (Option Exp)) (hF : ∀ d ∈ dF, d = none)
    (hlen : dF.length = dS.length) :
    List.zipWith (fun a b => Exp.maxList (a.toList ++ b.toList)) dS dF = dS := by
  induction dS generalizing dF with
  | nil => cases dF <;> simp_all
  | cons a dS ih =>
    cases dF with
    | nil => simp at hlen
    | cons b dF =>
      have hb : b = none := hF b (by simp)
      subst hb
      simp only [List.zipWith_cons_cons, Option.toList_none, List.append_nil]
      rw [ih dF (fun d hd => hF d (by simp [hd])) (by simpa using hlen)]
      cases a <;> rfl

/-- One op's channels without the init-direction channel: the four-channel run's, its init-direction terms empty. -/
theorem deltaWithForwardDirection_none (op : OpInfo) (xs : List Exp) (dS dL dP dG dF : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (hop : op.forwardDirectionUpdate = false)
    (hF : ∀ d ∈ dF, d = none) (hlen : dF.length = dS.length) :
    (deltaWithForwardDirection op xs dS dL dP dG dF p ctx).run s =
      ((deltaChannels op xs dS dL dP dG p ctx).run s).map
        fun r => ((r.1.1, r.1.2.1, r.1.2.2.1, r.1.2.2.2, []), r.2) := by
  have hshared : (if op.keepsForwardDirection then dS else
      List.zipWith (fun a b => Exp.maxList (a.toList ++ b.toList)) dS dF) = dS := by
    split <;> simp [zipWith_maxList_none dS dF hF hlen]
  have hany : dF.any Option.isSome = false := by
    rw [List.any_eq_false]
    intro d hd
    simp [hF d hd]
  unfold deltaWithForwardDirection
  rw [hshared]
  simp only [hop, hany, Bool.and_false, Bool.false_and]
  simp only [bind, StateT.bind, StateT.run, pure, get, getThe, MonadStateOf.get, StateT.get]
  cases h : deltaChannels op xs dS dL dP dG p ctx s with
  | error e => simp [Except.bind, h, Except.map]
  | ok r => simp [Except.bind, h, Except.map, Except.pure, StateT.bind, StateT.pure, StateT.get, bind, pure]

/-- Reading inputs from values with an absent init-direction channel. -/
theorem mapM_getElem?_map (is : List Nat) (vals : List ChangeVal) :
    is.mapM ((vals.map (·, (none : Option Exp)))[·]?) = (is.mapM (vals[·]?)).map (List.map (·, none)) := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    rw [List.mapM_cons, List.mapM_cons, ih, List.getElem?_map]
    cases vals[i]? <;> cases is.mapM (vals[·]?) <;> rfl

/-- One op of the init-direction sweep without the channel is `sweepOp`, its value's init-direction channel none. -/
theorem sweepOpWithForwardDirection_eq (strict : Bool) (S : Streams) (vals : List ChangeVal) (updated : Streams)
    (o : GOp) (hop : o.op.forwardDirectionUpdate = false) :
    sweepOpWithForwardDirection strict S (vals.map (·, none), updated) o =
      (sweepOp strict S (vals, updated) o).map fun r => (r.1.map (·, none), r.2) := by
  unfold sweepOpWithForwardDirection sweepOp nodeRun
  simp only [mapM_getElem?_map]
  cases hm : o.inputs.mapM (vals[·]?) with
  | none => rfl
  | some vs =>
    have hrun := deltaWithForwardDirection_none o.op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1))
      (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2)) (vs.map fun _ => none) o.p o.ctx {} hop (fun d hd => by
        simp only [List.mem_map] at hd
        obtain ⟨_, _, rfl⟩ := hd
        rfl) (by simp)
    simp only [Option.map_some, bind, Option.bind, List.map_map, Function.comp_def]
    rw [hrun]
    cases (forward o.op (vs.map (·.1)) o.p o.ctx).run {} with
    | error e => rfl
    | ok fr =>
      cases (deltaChannels o.op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1))
          (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2)) o.p o.ctx).run {} with
      | error e => rfl
      | ok dr =>
        obtain ⟨fts, fe⟩ := fr
        obtain ⟨⟨tS, tL, tP, tG⟩, de⟩ := dr
        simp only [Except.map]
        cases strict <;>
        cases hreq : (fe.requires.all (fun b => b.1.le b.2) && de.requires.all (fun b => b.1.le b.2)) <;>
        cases Exp.maxList fts <;> cases o.stream <;> simp [Exp.maxList]

/-- The init-direction sweep on a graph without the channel is the four-channel `sweep`, each value's
    init-direction channel none. -/
theorem sweepWithForwardDirection_eq_sweep (strict : Bool) (ops : List GOp) (env : List ChangeVal) (S : Streams)
    (hops : ∀ o ∈ ops, o.op.forwardDirectionUpdate = false) :
    sweepWithForwardDirection strict ops (env.map (·, none)) S =
      (sweep strict ops env S).map fun r => (r.1.map (·, none), r.2) := by
  unfold sweepWithForwardDirection sweep
  suffices h : ∀ (vals : List ChangeVal) (updated : Streams),
      ops.foldlM (sweepOpWithForwardDirection strict S) (vals.map (·, none), updated) =
        (ops.foldlM (sweepOp strict S) (vals, updated)).map fun r => (r.1.map (·, none), r.2) from h env S
  induction ops with
  | nil => intro vals updated; rfl
  | cons o ops ih =>
    intro vals updated
    simp only [List.foldlM_cons, sweepOpWithForwardDirection_eq strict S vals updated o (hops o (by simp))]
    cases sweepOp strict S (vals, updated) o with
    | none => rfl
    | some r =>
      obtain ⟨vals', updated'⟩ := r
      exact ih (fun o' ho' => hops o' (by simp [ho'])) vals' updated'

/-- The init-direction loop on a graph without the channel is `evaluateStreams`, each value's init-direction channel
    none. -/
theorem iterateStreams_forwardDirection_eq (strict : Bool) (ops : List GOp) (env : List ChangeVal)
    (hops : ∀ o ∈ ops, o.op.forwardDirectionUpdate = false) :
    ∀ (fuel : Nat) (S : Streams) (k : Nat),
      iterateStreams (sweepWithForwardDirection strict ops (env.map (·, none))) (env.map (·, none)) fuel S k =
        (evaluateStreams strict ops env fuel S k).map fun r => (r.1.map (·, none), r.2) := by
  intro fuel
  induction fuel with
  | zero => intro S k; simp [evaluateStreams, iterateStreams]
  | succ fuel ih =>
    intro S k
    simp only [evaluateStreams, iterateStreams, sweepWithForwardDirection_eq_sweep strict ops env _ hops]
    cases h : sweep strict ops env S with
    | none => simp
    | some r =>
      obtain ⟨vals, U⟩ := r
      by_cases hU : U = S
      · simp [hU]
      · by_cases hf : fuel = 0
        · simp [hU, hf]
        · simpa [hU, hf, evaluateStreams] using ih U (k + 1)

/-- **`evaluate_sound` for solve's run without the channel.** On a graph where no op's parameter step multiplies an
    init write, a converged strict init-direction run from the inputs bounds every tensor's real quantities as
    `evaluate_sound` does, and carries no init-direction change. -/
theorem evaluate_sound_forwardDirection {A : Finset String} {r : String → ℝ} (hr : ∀ a, 0 ≤ r a)
    (q : Nat → ChangeQ) (ops : List GOp) (nIn : Nat) (vals : List (ChangeVal × Option Exp)) (S : Streams) (k : Nat)
    (hops : ∀ o ∈ ops, o.op.forwardDirectionUpdate = false)
    (h : iterateStreams (sweepWithForwardDirection true ops ((inputVals nIn).map (·, none)))
      ((inputVals nIn).map (·, none)) MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k))
    (hin : ∀ i, i < nIn → ChangeR A r (q i) (Exp.one, none, none, none, none))
    (hnode : ∀ j (hj : j < ops.length), NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j))) :
    (∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i].1 ∧ vals[i].2 = none) := by
  rw [iterateStreams_forwardDirection_eq true ops (inputVals nIn) hops] at h
  cases he : evaluateStreams true ops (inputVals nIn) MAX_STREAM_ITERATIONS [] 0 with
  | none => simp [he] at h
  | some res =>
    obtain ⟨vals4, S4, conv, k4⟩ := res
    simp only [he, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨hv, -, hc, -⟩ := h
    subst hv hc
    have hsound := (evaluate_sound hr q ops nIn vals4 S4 k4 he hin hnode).1
    intro i hi
    simp only [List.length_map] at hi
    simpa using hsound i hi

end TensorEngine.Rules
