/- Successful readings refer to the reports on the actual filters, at either the bound base
   or every open-box base. The stochastic laws are inputs, not inferred from the orders. -/
import TensorEngine.Proofs.Core.TimeProgramDepend
import TensorEngine.Proofs.Core.TimeProgramEvidence
import TensorEngine.Proofs.Core.TimeProgramBox

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Exp Forms

def Early : Reason → Prop
  | .rows | .unasserted _ | .damping _ => False
  | _ => True

variable {i : Input} {r : Reading}

theorem map_error_ok {α β ε : Type} {v : Except ε α} {f : ε → β} {y : α}
    (h : v.mapError f = .ok y) : v = .ok y := by
  cases v <;> simp_all [Except.mapError]

def selected (i : Input) (bound : Bool) : Clocks :=
  if bound then i.clocks else {i.clocks with base := none}

theorem seen_order (i : Input) (o : Order) (a : String) :
    (i.seen o).get a =
      (if a = "batch" then o.batch - o.steps else 0) +
      (if a = "tokens" then o.steps else 0) + o.batch * i.exposure.get a := by
  have coord (k : String) : (ofOrder o).get k =
      (if k = "batch" then o.batch - o.steps else 0) + (if k = "tokens" then o.steps else 0) := by
    unfold ofOrder
    rw [show ∀ x y : Exp, (x + y).get k = x.get k + y.get k from fun x y => get_add x y k]
    by_cases b : k = "batch"
    · simp [b, get_cons,get_nil]
    by_cases t : k = "tokens"
    · simp [t,get_cons,get_nil]
    simp [get_cons,get_nil,b,t,Ne.symm b,Ne.symm t]
  have deg : unitDegree (ofOrder o) = o.batch := by simp [unitDegree,coord]
  unfold Input.seen shiftMono
  simp only [deg]
  split <;> simp_all

private def checkFlag (i : Input) (m : Option Bool) (_ : Unit) : Except Reason (ForInStep Unit) := do
  let some moves := m | throw .movement
  if moves == (i.clocks.first == .zero) then throw .mismatch
  return .yield ()

theorem memory_checked {p} (h : checkMemory i p = .ok ()) :
    (p.moves = [] → i.clocks.first = .zero) ∧ ∀ m ∈ p.moves, m = some (i.clocks.first != .zero) := by
  let xs := if p.moves.isEmpty then [some false] else p.moves
  have he : forIn xs () (checkFlag i) = .ok () := by
    change (forIn xs () (checkFlag i) >>= fun _ => Except.ok ()) = .ok () at h
    obtain ⟨_,h,_⟩ := bind_ok.mp h
    exact h
  have spec : ∀ m ∈ xs, m = some (i.clocks.first != .zero) := by
    clear h
    generalize xs = flags at he ⊢
    induction flags with
    | nil => simp
    | cons m ms ih =>
      rw [List.forIn_cons] at he
      obtain ⟨v,hv,he'⟩ := bind_ok.mp he
      cases m with
      | none => contradiction
      | some b =>
        simp only [checkFlag] at hv
        split at hv
        · contradiction
        rename_i e
        cases hv
        rw [List.forall_mem_cons]
        exact ⟨by cases b <;> simp_all,ih he'⟩
  cases hm : p.moves <;> simp [xs,hm] at spec ⊢ <;> exact spec

private theorem report_base {step useSum signs : Bool} {c : ℝ × ℝ} (hc : i.clocks.Base c) :
    (selected i (report i step useSum signs).2).Base c := by
  simp only [report]
  split_ifs with h
  · exact hc
  change 0 < c.1 ∧ c.1 < 1 ∧ 0 < c.2 ∧ c.2 < 1
  unfold Clocks.Base at hc
  cases he : i.clocks.base with
  | none => rwa [he] at hc
  | some p =>
    rw [he] at hc h
    simp at h
    rw [hc.1]
    dsimp only
    obtain ⟨⟨⟨a,b⟩,c⟩,d⟩ := h.2
    exact_mod_cast And.intro a (And.intro b (And.intro c d))

structure CheckedFilter (i : Input) (step useSum bound : Bool) (out : Option Filter.Report) : Prop where
  shape : out.isSome = useSum
  recorded : bound → i.clocks.base.isSome
  base : (!i.fixed || useSum) → ∀ c, i.clocks.Base c → (selected i bound).Base c
  checked : (!i.fixed || useSum) → ∃ f p,
    (if step then i.step else i.momentum) = some f ∧ Filter.report (selected i bound) f = .ok p ∧
    (¬i.fixed → checkMemory i p = .ok ()) ∧
    (useSum → out = some p ∧ (∃ s, p.total = .ok s ∧ s.sign.exact) ∧
      (¬step → i.clocks.first ≠ .zero → follows (selected i bound) f))

private theorem inspect_ok {step useSum : Bool} {c : Clocks} {p : Filter.Report}
    (h : inspectFilter i step useSum c = .ok p) :
    ∃ f, (if step then i.step else i.momentum) = some f ∧ Filter.report c f = .ok p ∧
      (¬i.fixed → checkMemory i p = .ok ()) ∧
      (useSum → (∃ s, p.total = .ok s ∧ s.sign.exact) ∧ (¬step → c.first ≠ .zero → follows c f)) := by
  simp only [inspectFilter] at h
  split at h
  case h_2 => contradiction
  rename_i f hf
  obtain ⟨q,hq,he⟩ := bind_ok.mp h
  have hh := map_error_ok hq
  have tail : q = p ∧ (¬i.fixed → checkMemory i q = .ok ()) ∧
      (useSum → (∃ s, q.total = .ok s ∧ s.sign.exact) ∧ (¬step → c.first ≠ .zero → follows c f)) := by
    split at he
    · obtain ⟨_,hm,he'⟩ := bind_ok.mp he
      split at he'
      · obtain ⟨s,hs,hh'⟩ := bind_ok.mp he'
        split at hh' <;> try contradiction
        split at hh' <;> try contradiction
        cases hh'
        exact ⟨rfl, fun _ => hm, fun _ => ⟨⟨s, map_error_ok hs, by simp_all⟩, by simp_all⟩⟩
      · cases he'
        exact ⟨rfl, fun _ => hm, by simp_all⟩
    · split at he
      · obtain ⟨s,hs,hh'⟩ := bind_ok.mp he
        split at hh' <;> try contradiction
        split at hh' <;> try contradiction
        cases hh'
        exact ⟨rfl, by simp_all, fun _ => ⟨⟨s, map_error_ok hs, by simp_all⟩, by simp_all⟩⟩
      · cases he
        exact ⟨rfl, by simp_all, by simp_all⟩
  exact ⟨f, hf, tail.1 ▸ hh, tail.1 ▸ tail.2⟩

private theorem needed_ok {step useSum signs b : Bool} {src : Source} {ps : List Premise} {out}
    (h : needed i step useSum signs src ps = .ok (out,b)) : CheckedFilter i step useSum b out := by
  simp only [needed] at h
  split at h
  · rename_i e
    cases h
    simp at e
    refine ⟨by simp [e],?_,by simp [e], by simp [e]⟩
    cases i.clocks.base <;> simp
  obtain ⟨p,hp,e⟩ := bind_ok.mp h
  cases e
  have ho := map_error_ok hp
  have he : inspectFilter i step useSum (selected i (report i step useSum signs).2) = .ok p := by
    simp only [report] at ho ⊢
    split_ifs at ho ⊢ <;> exact ho
  obtain ⟨f,hf,hr,hm,hu⟩ := inspect_ok he
  refine ⟨by cases useSum <;> rfl,?_,fun _ _ hc => report_base hc,fun _ => ⟨f,p,hf,hr,hm,?_⟩⟩
  · cases hb : i.clocks.base <;> simp [report,hb]
  intro huse
  refine ⟨by simp [huse], (hu huse).1, ?_⟩
  intro hstep hfirst
  apply (hu huse).2 hstep
  unfold selected
  split <;> exact hfirst

private theorem needed_error {i : Input} {step useSum signs : Bool} {src : Source} {ps : List Premise} {e}
    (h : needed i step useSum signs src ps = .error e) : Early e.why ∧ e.source = src ∧ e.rests = ps := by
  simp only [needed] at h
  split at h
  · cases h
  cases hr : (report i step useSum signs).1 <;> rw [hr] at h <;> cases h
  cases step <;> exact ⟨True.intro,rfl,rfl⟩

theorem ratio_ok {p : Filter.Report} {o : Order} (h : ratio p = .ok o) :
    p.ratio = .ok o ∧ o.le .zero := by
  obtain ⟨v,hv,he⟩ := bind_ok.mp h
  split at he
  · contradiction
  cases he
  exact ⟨map_error_ok hv,by simp_all⟩

theorem gain_ok {p : Filter.Report} {k} (h : gain i p = .ok k) :
    (i.corrected ∧ k = []) ∨ (¬i.corrected ∧ ∃ o, p.total = .ok ⟨o,.pos⟩ ∧ k = i.seen o) := by
  simp only [gain] at h
  split at h
  · cases h
    exact Or.inl ⟨by assumption,rfl⟩
  obtain ⟨⟨o,s⟩,hs,he⟩ := bind_ok.mp h
  split at he
  · contradiction
  cases he
  rename_i hneg
  simp at hneg
  subst s
  exact Or.inr ⟨by assumption,o,map_error_ok hs,rfl⟩

theorem firstSize_ok {p : Filter.Report} {k f} (h : firstSize i p k = .ok f) :
    ∃ o u, p.ratio = .ok o ∧ o.le .zero ∧
      dominant i.toDemand (filtered_noise (moment_candidate i.noise i.batch) (i.seen o)) = .ok u ∧ f = u + k := by
  obtain ⟨o,ho,he⟩ := bind_ok.mp h
  obtain ⟨u,hu,he⟩ := bind_ok.mp he
  cases he
  have hv := ratio_ok (map_error_ok ho)
  exact ⟨o,u,hv.1,hv.2,map_error_ok hu,rfl⟩

def needsSize (i : Input) (g : Grade) :=
  g.1 != 0 || (i.dominant != some true && i.damping.any (·.1 != 0))

def filtered (i : Input) (r : Reading) (a : Exp) :=
  r.v.elim (if i.fixed then r.b else a) (filtered_noise r.b) + r.gain

def response (i : Input) (r : Reading) (a : Exp) :=
  let f := filtered i r a
  transform_response (Exp.smul r.g.1 f) (Exp.smul r.g.2 r.b)

def Comparisons (i : Input) := i.uncorrected →
  ∀ c ∈ i.gaps, (∃ o, top c .horizon = .ok o) ∧ classify c ≠ .read .beyond .horizon

structure Guards (i : Input) (b : Exp) : Prop where
  batch : ∀ c ∈ i.gaps, classify c ≠ .batch
  eps : i.dominant = some true → i.damping ≠ [] → ¬i.zeroEps
  clocks : Comparisons i
  custom : i.custom → regime i b = .weak ∨ i.declared
  fixed : i.fixed → i.stationary ≠ .undetermined ∧ i.stationary ≠ .below

def needStep (i : Input) (r : Reading) := regime i r.b == .weak || needsSize i r.g

structure Prepared (i : Input) (r : Reading) (a : Exp) (mom step : Option Filter.Report) (mb sb : Bool) : Prop where
  tokens : i.tokens.get "tokens" = 1
  exposure : i.exposure.get "tokens" = 0
  guards : Guards i r.b
  grade : i.grade = some r.g
  first : (if i.fixed then .ok i.mean else dominant i.toDemand (moment_candidate i.noise i.tokens)) =
    Except.ok a
  second : dominant i.toDemand (moment_candidate i.noise i.batch) = .ok r.b
  meanBox : ¬i.fixed → Dominates i.toDemand (moment_candidate i.noise i.tokens) a
  rmsBox : Dominates i.toDemand (moment_candidate i.noise i.batch) r.b
  mode : i.dominant.isSome
  momentum : CheckedFilter i false (regime i r.b == .weak) mb mom
  stepScale : CheckedFilter i true (needStep i r) sb step
  signs : r.nonneg = mom.bind (·.nonneg)
  gainEq : step.elim (.ok []) (gain i) = .ok r.gain
  size : r.size = if needsSize i r.g then step.elim (.ok []) (fun p => firstSize i p r.gain) else .ok []
  velocity : r.v = (mom.mapM ratio).toOption.join.map i.seen
  clean : r.fault = none → ∀ p ∈ mom, ∃ o, p.ratio = .ok o ∧ o.le .zero ∧ r.v = some (i.seen o) ∧
    (o ≠ .horizon → p.carried = .ok false)
  fault : ∀ e ∈ r.fault, Early e
  mean : r.meanResponse = if i.declared then i.meanResponse.getD [] else
    if r.v.isSome || i.fixed then fixed_mean_response i.mean r.gain (filtered i r a) (response i r a)
    else response i r a
  covariance : r.cov = if i.declared then i.covariance else
    if r.v.isSome || i.fixed then some (fixed_integrated_covariance (response i r a) (r.v.getD [])) else none
  premises : r.rests = clockPremises i ++ whenP (!i.executable) .filter ++ whenP (mb || sb) .filterBase

def ReadingSpec (i : Input) (r : Reading) := ∃ a mom step mb sb, Prepared i r a mom step mb sb

private def prepResult (i : Input) (p : Except Failure Reading) : Prop :=
  match p with
  | .error e => Early e.why ∧ e.source ≠ .derived ∧ Granted i e.rests
  | .ok r => ReadingSpec i r

private theorem needed_bind {step useSum signs : Bool} {src : Source} {ps : List Premise}
    {f : Option Filter.Report × Bool → Except Failure Reading}
    (srcOk : src ≠ .derived) (init : Granted i ps)
    (h : ∀ out b, CheckedFilter i step useSum b out → prepResult i (f (out,b))) :
    prepResult i (needed i step useSum signs src ps >>= f) := by
  cases he : needed i step useSum signs src ps with
  | error e =>
    obtain ⟨he,h1,h2⟩ := needed_error he
    exact ⟨he,h1.symm ▸ srcOk,h2.symm ▸ init⟩
  | ok pair =>
    rcases pair with ⟨out,b⟩
    exact h out b (needed_ok he)

private theorem test {q : Prop} [Decidable q] {u v : Except Failure Reading}
    (a : q → prepResult i u) (b : ¬q → prepResult i v) : prepResult i (if q then u else v) := by
  split
  · exact a (by assumption)
  · exact b (by assumption)

private theorem skip_clocks {src : Source} {ps : List Premise} {rest : Except Failure Reading}
    (srcOk : src ≠ .derived) (init : Granted i ps) (h : Comparisons i → prepResult i rest) :
    prepResult i (if i.uncorrected then do
      for x in i.gaps do
        if let .error e := top x .horizon then throw (Failure.mk (.filter e) src ps)
      if i.gaps.any (fun x => classify x == .read .beyond .horizon) then
        throw (Failure.mk .beyond src ps)
      rest
    else rest) := by
  split
  · simp only [Input.gaps, List.forIn_cons, List.forIn_nil]
    cases hf : top i.clocks.first .horizon <;> cases hs : top i.clocks.second .horizon <;>
      simp only [Bind.bind, Except.bind, pure, Except.pure, throw] <;>
      try exact ⟨True.intro,srcOk,init⟩
    refine test (fun _ => ⟨True.intro,srcOk,init⟩) fun hn => h ?_
    simp [Input.gaps,Comparisons,hf,hs] at hn ⊢
    grind
  · exact h (by simp_all [Comparisons])

private theorem early_readout {e : Reason} {v : Option Reason} (h : e ∈ v.map Reason.readout) : Early e := by
  cases v <;> simp at h
  rw [← h]
  trivial

private theorem prepare_result (i : Input) : prepResult i (prepare i) := by
  have src : (if i.fixed && i.stationary == .undetermined then Source.underived else .dominance) ≠ .derived := by
    split <;> simp
  have ps := granted_clock i
  have qs : Granted i (clockPremises i ++ whenP (!i.executable) .filter) := by simp [ps,Certified]
  unfold prepare
  refine test (fun _ => ⟨True.intro,src,ps⟩) fun ht => ?_
  simp at ht
  refine test (fun _ => ⟨True.intro,src,ps⟩) fun batch => ?_
  refine test (fun _ => ⟨True.intro,src,ps⟩) fun eps => ?_
  refine test (fun _ => ⟨True.intro,src,ps⟩) fun hdom => ?_
  generalize ha : (if i.fixed then Except.ok i.mean else dominant i.toDemand (moment_candidate i.noise i.tokens)) = a
  generalize hb : dominant i.toDemand i.stepNoise = b
  cases a with
  | error e =>
    refine ⟨?_,src,ps⟩
    change Early (if regime i (b.toOption.getD []) == .off then .off else .moment .first e)
    split <;> trivial
  | ok a =>
    cases b with
    | error e =>
      refine ⟨?_,src,ps⟩
      change Early (if regime i [] == .off then .off else .moment .second e)
      split <;> trivial
    | ok b =>
      dsimp only [Except.toOption, Option.getD_some]
      refine skip_clocks src ps fun cmp => ?_
      refine test (fun _ => ⟨True.intro,src,ps⟩) fun custom => ?_
      refine test (fun _ => ⟨True.intro,src,qs⟩) fun stat => ?_
      refine test (fun _ => ⟨True.intro,src,qs⟩) fun skew => ?_
      have guards : Guards i b := by
        constructor
        · simpa [List.any_eq_false] using batch
        · simp at eps
          grind
        · exact cmp
        · simp at custom
          grind
        · simp at stat skew
          grind
      split
      case h_2 => exact ⟨True.intro,src,qs⟩
      rename_i g hg
      refine needed_bind src qs ?_
      intro mom mb hm
      refine needed_bind src qs ?_
      intro step sb hs
      generalize hk : step.elim (.ok []) (gain i) = k
      cases k with
      | error e =>
        refine ⟨True.intro,src,granted_append.mpr ⟨qs,granted_when.mpr ?_⟩⟩
        intro he
        exact (Bool.or_eq_true_iff.mp he).elim hm.recorded hs.recorded
      | ok k =>
        refine ⟨a,mom,step,mb,sb,ht.2,ht.1,guards,hg,ha,hb,?_,dominant_sound hb,?_,hm,hs,
          rfl,hk,rfl,rfl,?_,?_,rfl,rfl,rfl⟩
        · intro hn
          rw [ite_eq_right hn] at ha
          exact dominant_sound ha
        · cases hd : i.dominant <;> simp_all
        · intro hf p hp
          cases mom with
          | none => contradiction
          | some m =>
            cases hp
            simp only [Option.mapM_some] at hf ⊢
            cases he : ratio p with
            | error =>
              simp only [he] at hf
              contradiction
            | ok o =>
              have hw := ratio_ok he
              refine ⟨o,hw.1,hw.2,rfl,?_⟩
              intro ho
              simp [he, ho, failure] at hf
              cases hx : p.carried with
              | error =>
                rw [hx] at hf
                contradiction
              | ok b =>
                cases b
                · rfl
                rw [hx] at hf
                contradiction
        · intro e he
          exact early_readout he

theorem prepare_spec (h : prepare i = .ok r) : ReadingSpec i r := by
  have hh := prepare_result i
  rw [h] at hh
  exact hh

theorem prepare_error {e} (h : prepare i = .error e) : Early e.why ∧ e.source ≠ .derived ∧ Granted i e.rests := by
  have hh := prepare_result i
  rw [h] at hh
  exact hh

theorem ReadingSpec.early_size (h : ReadingSpec i r) {e} (he : r.size = .error e) : Early e := by
  obtain ⟨_,_,step,_,_,hp⟩ := h
  rw [hp.size] at he
  split at he
  case isFalse => contradiction
  cases step with
  | none => cases he
  | some p =>
    change firstSize i p r.gain = _ at he
    unfold firstSize at he
    cases hv : ratio p <;> rw [hv] at he
    · cases he
      trivial
    · rename_i v
      cases hd : dominant i.toDemand (filtered_noise i.stepNoise (i.seen v)) <;>
        simp [hd, Bind.bind, Except.bind, Except.mapError, pure, Except.pure] at he
      subst e
      trivial

/-- A consumed report certifies its actual sum and every ratio it returns, on the selected base domain. -/
theorem CheckedFilter.weights {step bound : Bool} {p : Filter.Report}
    (h : CheckedFilter i step true bound (some p)) {c} (hc : i.clocks.Base c) :
    ∃ f s, (if step then i.step else i.momentum) = some f ∧ p.total = .ok s ∧ s.sign.exact ∧
      ReadsRun (fun B n => f.run ((selected i bound).gaps c B n) 1 n) s ∧
      ∀ o, p.ratio = .ok o → ReadsRun (fun B n =>
        f.run ((selected i bound).gaps c B n) 2 n / f.run ((selected i bound).gaps c B n) 1 n ^ 2) ⟨o,.pos⟩ := by
  obtain ⟨f,q,hf,hq,_,hs⟩ := h.checked (by simp)
  obtain ⟨e,⟨s,ht,hex⟩,_⟩ := hs rfl
  have hb := h.base (by simp) c hc
  cases e
  exact ⟨f,s,hf,ht,hex,Filter.report_total hb hq ht,fun _ => Filter.report_ratio hb hq⟩

end TensorEngine.Core.Time.Program
