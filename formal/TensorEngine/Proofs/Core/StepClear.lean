/- Compare the report with a full re-derivation at x* itself. Replays, exact expressions
   and the backward sweep at fixed scales are unchanged unconditionally. Only evaluation
   of forward row pairs and exact forms needs the variable support hypothesis StepClean. -/
import TensorEngine.Proofs.Core.StepCoef

namespace TensorEngine.Core.Cert

open TensorEngine.Solver TensorEngine.Rules

variable {c : Cert}

private theorem fields_clear (c : Cert) (k : ℕ) (call : Call) :
    fieldsOf c.offMinima k call = fieldsOf c k call := by
  unfold fieldsOf
  rw [coreAverage_offMinima]
  rfl

private theorem untied_clear (c : Cert) (tables : List String) : untied c.offMinima tables = untied c tables := by
  have h : ∀ p, (varOf c.offMinima "sigma" p).map c.offMinima.lp.at = (varOf c "sigma" p).map c.lp.at :=
    fun p => Option.map_congr (x := varOf c "sigma" p) fun _ hi => clear_var hi (by decide)
  simp only [untied, h]

private theorem replay_clear (c : Cert) (k : ℕ) (call : Call) (xs : Option (List Exp)) :
    replay c.offMinima k call xs false = replay c k call xs false := by
  unfold replay
  simp only [fields_clear, untied_clear, Cert.coreUpperOnly, coreAverage_offMinima, Bool.false_and,
    Bool.false_eq_true, ite_false]
  rfl

theorem replays_clear (c : Cert) : replays c.offMinima = replays c := by
  unfold replays
  simp only [replay_clear]
  rfl

private theorem rests_clear (c : Cert) : restsOn c.offMinima = restsOn c := by
  funext j pass claims
  simp only [restsOn, kept, Cert.discharged, coreAverage_offMinima]
  rfl

private theorem forwardRests_clear (c : Cert) : @forwardRests c.offMinima = @forwardRests c := by
  funext g rp b
  simp only [forwardRests, rests_clear]
  rfl

private theorem terms_clear (c : Cert) : @forwardTerms c.offMinima = @forwardTerms c := by
  funext rs j g b
  simp only [forwardTerms, forwardRests_clear]
  rfl

theorem exacts_clear (c : Cert) : exacts c.offMinima = exacts c := by
  simp only [exacts, exactOf, coreAverage_offMinima, replay_clear, forwardRests_clear]
  rfl

/-- Syntactic support of the two kinds of numerical forms used by scale replay. -/
structure StepClean (c : Cert) : Prop where
  terms : ∀ {j g b ts}, c.ops[j]? = some g → forwardTerms c (replays c) j g b = .ok ts →
    ∀ p ∈ ts, ∀ e ∈ p.1.form ++ p.2.form, OffMin c e.1
  forms : ∀ {t fs ps rows}, (exacts c).lookup t = some (.ok (some (fs, ps))) →
    fs.mapM (termRow c.axis · []) = some rows → ∀ r ∈ rows, ∀ e ∈ r.form, OffMin c e.1

private theorem scaleRead_clear (ss : Scales) {i : ℕ} (h : OffMin c i) :
    scaleRead c.offMinima ss i = scaleRead c ss i := by
  simp only [scaleRead, h.at]
  rfl

private theorem scalePoints_clear {p : Row × Row} (ss : Scales) (ups : Uppers)
    (h : ∀ e ∈ p.1.form ++ p.2.form, OffMin c e.1) :
    valueAt (scalePoint c.offMinima ss) p = valueAt (scalePoint c ss) p ∧
    valueAt (upperPoint c.offMinima ss ups) p = valueAt (upperPoint c ss ups) p := by
  constructor
  · exact valueAt_congr fun e he => by simp only [scalePoint, scaleRead_clear ss (h e he)]
  · refine valueAt_congr fun e he => ?_
    simp only [upperPoint, upperRead, scaleRead_clear ss (h e he)]
    rfl

private theorem known_clear (c : Cert) : known c.offMinima = known c := by
  funext ss i
  simp only [known, scaleRead, show c.offMinima.vars = c.vars from rfl]
  split <;> rfl

private theorem same_read (c : Cert) (ss : Scales) (i : ℕ) :
    scaleRead c.offMinima ss i = scaleRead c ss i ∨
      scaleRead c.offMinima ss i = .ok (c.offMinima.lp.at i) ∧ scaleRead c ss i = .ok (c.lp.at i) := by
  simp only [scaleRead, show c.offMinima.vars = c.vars from rfl]
  split <;> simp

private theorem checkReads_clear (c : Cert) : checkReads c.offMinima = checkReads c := by
  funext ss f
  unfold checkReads
  congr 1
  apply congrArg (fun fn => f.findSome? fn)
  funext e
  obtain ⟨i, _⟩ := e
  dsimp only
  rcases same_read c ss i with h | ⟨h, h'⟩
  · rw [h]
  · rw [h, h']

private theorem mono_clear (c : Cert) : monotone c.offMinima = monotone c := by
  funext ss ups p
  have he : ∀ i, (upperRead c.offMinima ss ups i).isSome = (upperRead c ss ups i).isSome := by
    intro i
    unfold upperRead
    rcases same_read c ss i with h | ⟨h, h'⟩
    · rw [h]
      rfl
    · rw [h, h']
      rfl
  simp only [monotone, he, known_clear]

private theorem knownTerm_clear (c : Cert) : knownTerm c.offMinima = knownTerm c := by
  funext ss p
  simp only [knownTerm, known_clear]

private theorem termsValue_clear (h : StepClean c) (ss : Scales) (ups : Uppers) (j : ℕ) (g : GOp) (b : Bool)
    (hg : c.ops[j]? = some g) :
    termsValue c.offMinima (replays c) ss ups j g b = termsValue c (replays c) ss ups j g b := by
  simp only [termsValue, terms_clear, knownTerm_clear, mono_clear, checkReads_clear, bind, Except.bind]
  cases ht : forwardTerms c (replays c) j g b with
  | error => rfl
  | ok ts =>
    have hm : ∀ l : List (Row × Row), l ⊆ ts →
        l.map (valueAt (scalePoint c.offMinima ss)) = l.map (valueAt (scalePoint c ss)) :=
      fun _ hs => List.map_congr_left fun p hp => (scalePoints_clear ss ups (h.terms hg ht p (hs hp))).1
    have hu : ∀ q : ℚ, ts.filter (fun p => !monotone c ss ups p || decide (q < valueAt (upperPoint c.offMinima ss ups) p)) =
        ts.filter (fun p => !monotone c ss ups p || decide (q < valueAt (upperPoint c ss ups) p)) :=
      fun _ => List.filter_congr fun p hp => by rw [(scalePoints_clear ss ups (h.terms hg ht p hp)).2]
    simp only [hm (ts.filter (knownTerm c ss)) (fun _ hp => (List.mem_filter.mp hp).1), hu]

private theorem upperOf_clear (h : StepClean c) (ss : Scales) (ups : Uppers) (j : ℕ) (g : GOp)
    (hg : c.ops[j]? = some g) :
    upperOf c.offMinima (replays c) ss ups j g = upperOf c (replays c) ss ups j g := by
  simp only [upperOf, terms_clear, mono_clear]
  apply Option.bind_congr
  intro ts ht
  cases he : forwardTerms c (replays c) j g true <;> simp [he, Except.toOption] at ht
  subst ts
  rw [List.map_congr_left (fun p hp => (scalePoints_clear ss ups (h.terms hg he p hp)).2)]

private theorem forms_clear (h : StepClean c) {t fs ps} (he : (exacts c).lookup t = some (.ok (some (fs, ps)))) :
    formsValue c.offMinima fs = formsValue c fs := by
  unfold formsValue
  apply Option.bind_congr (o := fs.mapM (termRow c.axis · []))
  intro rows hr
  have hm : rows.map (residual · c.offMinima.lp.at) = rows.map (residual · c.lp.at) := by
    refine List.map_congr_left fun r hrow => ?_
    unfold residual Solver.eval
    rw [List.map_congr_left (fun e he' => congrArg (e.2 * ·) (h.forms he hr r hrow e he').at)]
  rw [hm]
  rfl

private theorem exactScale_clear (h : StepClean c) (ss : Scales) (ups : Uppers) (j : ℕ) (g : GOp)
    (hg : c.ops[j]? = some g) :
    exactScale c.offMinima (replays c) (exacts c) ss ups j g = exactScale c (replays c) (exacts c) ss ups j g := by
  simp only [exactScale, termsValue_clear h ss ups j g true hg]
  rcases he : (exacts c).lookup g.out with _ | (_ | (_ | ⟨fs, ps⟩)) <;> try rfl
  simp only [forms_clear h he]

private theorem scalesUppers_clear (h : StepClean c) :
    scalesUppers c.offMinima (replays c) (exacts c) = scalesUppers c (replays c) (exacts c) := by
  have step : scaleStep c.offMinima (replays c) (exacts c) = scaleStep c (replays c) (exacts c) := by
    funext acc j
    simp only [scaleStep, show c.offMinima.ops = c.ops from rfl]
    cases hg : c.ops[j]? with
    | none => rfl
    | some g =>
      simp only [scaleOf, upperOf_clear h _ _ j g hg, exactScale_clear h _ _ j g hg,
        termsValue_clear h _ _ j g false hg]
  unfold scalesUppers
  rw [step]
  rfl

private theorem premises_clear (h : StepClean c) (roots : List String) :
    scalePremises c.offMinima (replays c) (exacts c) roots = scalePremises c (replays c) (exacts c) roots := by
  simp only [scalePremises, scalesUppers_clear h, forwardRests_clear, show c.offMinima.ops = c.ops from rfl,
    show c.offMinima.statedAny = c.statedAny from rfl]
  congr 5
  funext j acc
  obtain ⟨needed, used⟩ := acc
  dsimp only
  cases hg : c.ops[j]? with
  | none => rfl
  | some g =>
    simp only [exactScale_clear h _ _ j g hg]
    rfl

private theorem varAt_clear (c : Cert) (k o : String) (hk : k ≠ "M") :
    c.offMinima.varAt k o = c.varAt k o := by
  unfold Cert.varAt
  refine Option.map_congr (x := varOf c k o) fun i hi => ?_
  rw [clear_var hi hk]
  rfl

private theorem backEnv_clear (c : Cert) : backEnv c.offMinima = backEnv c := by
  funext ss j g
  simp only [backEnv, fields_clear, Cert.coreUpperOnly, coreAverage_offMinima,
    varAt_clear c "sigma" _ (by decide), varAt_clear c "mu" _ (by decide),
    varAt_clear c "grown" _ (by decide), varAt_clear c "alpha" _ (by decide)]
  rfl

private theorem rowRun_clear (c : Cert) : rowRun c.offMinima = rowRun c := by
  funext j g own pass dir slot env e
  simp only [rowRun, gradientRests, rests_clear]
  rfl

private theorem readVars_clear (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (roots : List String) :
    readVars c.offMinima rs ex roots = readVars c rs ex roots := by
  funext reads
  simp only [readVars, terms_clear]
  rfl

private theorem sweep_clear (h : StepClean c) (ss : Scales) :
    sweep c.offMinima ss (replays c) (exacts c) = sweep c ss := by
  have he : c.offMinima.leadTable = c.leadTable := by
    have at_eq : leadAt c.offMinima = leadAt c := by
      funext j
      simp only [leadAt, coreAverage_offMinima, lookupScale_offMinima]
      rfl
    simp only [leadTable_eq, at_eq]
    rfl
  simp only [sweep, backRow, backEnv_clear, rowRun_clear, he, readVars_clear, premises_clear h]
  rfl

theorem grad_clear (h : StepClean c) (ss : Scales) (w : Swept) (p : String) :
    gradOf c.offMinima (replays c) ss w p = gradOf c (replays c) ss w p := by
  simp only [gradOf, gradRows, useRow, backEnv_clear, rowRun_clear, exacts_clear,
    premises_clear h, readVars_clear]
  rfl

private theorem stepRule_clear (c : Cert) : stepRule c.offMinima = stepRule c := by
  funext p claims rule grad base
  simp only [stepRule, stepRests, rests_clear]
  rfl

private theorem lrOf_clear (c : Cert) : lrOf c.offMinima = lrOf c := by
  funext grad p
  simp only [lrOf, stepRule_clear, show varOf c.offMinima = varOf c from rfl, bind, Except.bind]
  cases hi : varOf c "mu" p with
  | none => rfl
  | some i =>
    simp only [clear_var hi (by decide)]
    rfl

private theorem derive_clear (h : StepClean c) (ss : Scales) (w : Swept) (k p : String) :
    derive c.offMinima (replays c) ss w k p = derive c (replays c) ss w k p := by
  simp only [derive, epsOf, wdOf, lrOf_clear, stepRule_clear, grad_clear h]
  rfl

private theorem coef_clear {s : Solved} (h : StepClean s.cert) (solve : List Source) (ss : Scales)
    (w : Swept) :
    coefLines { s with cert := s.cert.offMinima } (replays s.cert) solve ss w =
      coefLines s (replays s.cert) solve ss w := by
  funext coef
  obtain ⟨k, p, q⟩ := coef
  simp only [coefLines, derive_clear h]
  rfl

/-- On well-scoped numerical forms, the step lines are the ones re-derived at x* itself,
    without clearing any coordinate. This concerns the report, including rejected lines. -/
theorem stepLines_uncleared {s : Solved} (h : StepClean s.cert) (solve : List Source) :
    stepLines s solve =
      let c := s.cert
      let rs := replays c
      let ss := scales c rs (exacts c)
      c.coefs.flatMap (coefLines s rs solve ss (sweep c ss)) := by
  unfold stepLines
  split
  · next he => simp only [List.isEmpty_iff.mp he, List.flatMap_nil]
  · simp only [replays_clear, scales, exacts_clear, scalesUppers_clear h, sweep_clear h, coef_clear h]
    rfl

end TensorEngine.Core.Cert
