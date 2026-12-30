/- Consequences of the execution trace for emitted monomials. The matched rows apply before
   the optional duration shift. Component equalities are on canonical exponent vectors. -/
import TensorEngine.Proofs.Core.TimeProgram
import TensorEngine.Proofs.Core.TimeProgramTrace

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Exp Forms

variable {i : Input} {o : Output} {r : Reading} {x l : Exp}

/-- Any success, including partial results when duration is unasserted. -/
def AnyOK (o : Output) := ∃ y, o.lr = .ok y ∨ o.gain = .ok y ∨ o.eps = some (.ok y) ∨
  o.decay = .ok y ∨ o.decoupled = .ok y ∨ o.coupled = some (.ok y) ∨
  o.update = .ok y ∨ o.diffusion = .ok y

private theorem not_stopped (h : AnyOK o) {e} (hs : Stopped i o e) : False := by
  obtain ⟨_,_,rfl⟩ := hs
  obtain ⟨y,h⟩ := h
  simp [refuse] at h

theorem schedule_emits (h : AnyOK (schedule i)) : ∃ r x, Emitted i (schedule i) r x := by
  rcases schedule_trace i with ⟨_,_,hs⟩ | ⟨_,_,_,_,_,hs,_⟩ | good
  · exact (not_stopped h hs).elim
  · exact (not_stopped h hs).elim
  · exact good

def UniqueRows (i : Input) (r : Reading) (x : Exp) : Prop :=
  Canon x ∧ Meets r.meanResponse r.cov i.delta x ∧
  ∀ y, Meets r.meanResponse r.cov i.delta y → ∀ a, y.get a = x.get a

private theorem normalize_meets {m d y : Exp} {cov} (h : Meets m cov d y) :
    Meets m cov d (Exp.add y []) := by
  intro A w N hN
  simpa [show val A w [] = 0 from val_one A w] using h A w N hN

private theorem Emitted.unique (h : Emitted i o r x) : UniqueRows i r x := by
  have hc : Canon x := by
    have e := h.base
    unfold rows at e
    split at e
    · cases e
      exact canon_build _ _
    · contradiction
  refine ⟨hc, (rows_iff _ _ _ _ hc).mpr h.base, ?_⟩
  intro y hy a
  have e := (rows_iff _ _ _ _ (canon_build ..)).mp (normalize_meets hy)
  have he := Except.ok.inj (e.symm.trans h.base)
  have key := congrArg (fun z => Exp.get z a) he
  change (Exp.add y []).get a = _ at key
  rwa [get_add, get_nil, add_zero] at key

private theorem base_eq (h : Emitted i o r x) : x = horizon_response H r.meanResponse i.delta [] := by
  have e := h.base
  unfold rows at e
  split at e <;> cases e
  rfl

theorem Emitted.price (h : Emitted i o r x) (hl : o.lr = .ok l) :
    l = horizon_response H r.meanResponse i.delta (correction i r x) ∧
    (regime i r.b = .weak → i.duration.isSome) := by
  rw [h.fields.lr] at hl
  split at hl
  · contradiction
  split at hl
  · contradiction
  rename_i e
  cases hl
  refine ⟨rfl, ?_⟩
  intro hw
  cases hd : i.duration <;> simp_all

private theorem remove_shift (h : Emitted i o r x) (hl : o.lr = .ok l) :
    l - correction i r x = x := by
  refine eq_of_canon ?_ h.unique.1 ?_
  · exact canon_build ..
  intro a
  rw [(h.price hl).1, base_eq h]
  simp only [horizon_response, get_minus, get_plus, get_nil]
  ring

/-- After removing the shift, the emitted lr is the unique row solution. Its effective
    token power on the weak branch is precisely the asserted power. -/
theorem schedule_lr (hl : (schedule i).lr = .ok l) :
    ∃ r x, Emitted i (schedule i) r x ∧ UniqueRows i r (l - correction i r x) ∧
      l - correction i r x = x ∧ (regime i r.b ≠ .weak → correction i r x = []) ∧
      (regime i r.b = .weak → i.duration = some ((l + Exp.smul r.g.1 r.gain - i.delta).get "tokens")) := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨l,Or.inl hl⟩
  have e := remove_shift h hl
  refine ⟨r,x,h, e.symm ▸ h.unique,e,?_,?_⟩
  · intro hn
    refine eq_of_canon ?_ ⟨.nil,by simp⟩ ?_
    · exact canon_build ..
    intro a
    simp [correction,h.duration hn,get_nil]
  intro hw
  obtain ⟨_,_,_,_,_,hp⟩ := h.spec
  have hd := (h.price hl).2 hw
  cases he : i.duration with
  | none => simp [he] at hd
  | some d =>
    have hget := congrArg (fun z => Exp.get z "tokens") e
    simp only [get_minus, correction, he, Option.getD_some, get_smul, hp.tokens, effective, get_plus] at hget ⊢
    congr 1
    linarith

theorem schedule_unasserted {u} (hl : (schedule i).lr = .error (.unasserted u)) :
    ∃ r x, Emitted i (schedule i) r x ∧ UniqueRows i r x ∧
      regime i r.b = .weak ∧ i.duration = none ∧ u = x + Exp.smul r.g.1 r.gain - i.delta := by
  rcases schedule_trace i with ⟨e,he,_,_,h⟩ | ⟨_,_,_,_,_,⟨_,_,h⟩,_⟩ | ⟨r,x,h⟩
  · rw [h] at hl
    cases hl
    contradiction
  · rw [h] at hl
    cases hl
  · rw [h.fields.lr] at hl
    split at hl
    · cases hl
    split at hl
    · rename_i hu
      cases hl
      simp at hu
      exact ⟨r,x,h,h.unique,hu.1,hu.2,rfl⟩
    · contradiction

theorem schedule_rows (hl : (schedule i).lr = .error .rows) :
    ∃ r, prepare i = .ok r ∧ ReadingSpec i r ∧ r.fault = none ∧
      ¬∃ y, Meets r.meanResponse r.cov i.delta y := by
  rcases schedule_trace i with ⟨e,he,_,_,h⟩ | ⟨r,hp,hs,_,hc,_,he⟩ | ⟨r,x,h⟩
  · rw [h] at hl
    cases hl
    contradiction
  · refine ⟨r,hp,hs,hc,?_⟩
    rintro ⟨y,hy⟩
    have e := (rows_iff _ _ _ _ (canon_build ..)).mp (normalize_meets hy)
    rw [he] at e
    contradiction
  · rw [h.fields.lr] at hl
    split at hl
    · cases hl
    split at hl <;> cases hl

/-- Zero initialization selects displacement. Otherwise the certified trained order is the larger of
    displacement and one on every ray of the schedule's domain, and equals one of them. -/
def Trained (i : Input) (t : Exp) :=
  trained i = .ok t ∧ (i.zeroInit = some true ∧ t = i.delta ∨
    (i.zeroInit = some false ∨ i.delta = []) ∧ (t = [] ∨ t = i.delta) ∧
      ∀ (A : Finset String) (w : String → ℝ), "batch" ∈ A → "tokens" ∈ A → OnDomain A i.exposure w →
        val A w t = max 0 (val A w i.delta))

private theorem trained_ok {t} (h : trained i = .ok t) : Trained i t := by
  refine ⟨h,?_⟩
  have nil (A : Finset String) (w : String → ℝ) : val A w ([] : Exp) = 0 := by simp [val, get_nil]
  unfold trained at h
  split_ifs at h with h1 h2 h3 h4 <;> cases h
  · simp only [Bool.or_eq_true, beq_iff_eq] at h1
    rcases h1 with h1 | h1
    · exact Or.inl ⟨h1, rfl⟩
    · exact Or.inr ⟨Or.inr h1, Or.inr rfl, fun A w _ _ _ => by simp [h1, nil]⟩
  all_goals
    have zf : i.zeroInit = some false ∨ i.delta = [] := by
      cases hz : i.zeroInit with
      | none => simp [hz] at h2
      | some b => cases b <;> simp_all
  · refine Or.inr ⟨zf, Or.inl rfl, fun A w hb ht hw => ?_⟩
    have := ownLe_val h3 hb ht hw
    rw [nil] at this ⊢
    exact (max_eq_left this).symm
  · refine Or.inr ⟨zf, Or.inr rfl, fun A w hb ht hw => ?_⟩
    have := ownLe_val h4 hb ht hw
    rw [nil] at this
    exact (max_eq_right this).symm

theorem schedule_decay {w} (hd : (schedule i).decay = .ok w) :
    ∃ r x l t, Emitted i (schedule i) r x ∧ (schedule i).lr = .ok l ∧ Trained i t ∧
      (schedule i).decoupled = .ok (decay_displacement H i.delta t) ∧
      l + w = H + i.delta - t := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨w,.inr (.inr (.inr (.inl hd)))⟩
  rw [h.fields.decay] at hd
  split at hd
  · cases hd
  cases ht : trained i with
  | error => rw [ht] at hd
             cases hd
  | ok t =>
    rw [ht] at hd
    cases hl : (schedule i).lr <;> rw [hl] at hd <;> cases hd
    rename_i l
    refine ⟨r,x,l,t,h,rfl,trained_ok ht,?_,?_⟩
    · rw [h.fields.perStep,ht]
      rfl
    · refine eq_of_canon ?_ ?_ ?_
      · exact canon_build ..
      · exact canon_build ..
      intro a
      simp only [decay_displacement,get_minus,get_plus]
      ring

theorem schedule_per_step {w} (hd : (schedule i).decoupled = .ok w) :
    ∃ r x t, Emitted i (schedule i) r x ∧ Trained i t ∧ w = decay_displacement H i.delta t := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨w,.inr (.inr (.inr (.inr (.inl hd))))⟩
  rw [h.fields.perStep] at hd
  cases ht : trained i <;> rw [ht] at hd <;> cases hd
  exact ⟨_,_,_,h,trained_ok ht,rfl⟩

theorem schedule_coupled {w} (hd : (schedule i).coupled = some (.ok w)) :
    ∃ r x l t p, Emitted i (schedule i) r x ∧ (schedule i).lr = .ok l ∧ Trained i t ∧
      i.parameter = some p ∧ ¬joint i r ∧ w = i.mean - p - t - correction i r x := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨w,.inr (.inr (.inr (.inr (.inr (.inl hd)))))⟩
  rw [h.fields.coupled] at hd
  cases hp : i.parameter <;> rw [hp] at hd
  · cases hd
  simp only [Option.map_some,Option.some.injEq] at hd
  split at hd
  · cases hd
  split at hd
  · contradiction
  cases hl : (schedule i).lr <;> rw [hl] at hd
  · cases hd
  cases ht : trained i <;> rw [ht] at hd <;> cases hd
  exact ⟨_,_,_,_,_,h,rfl,trained_ok ht,rfl,by assumption,rfl⟩

theorem schedule_gain {g} (hg : (schedule i).gain = .ok g) :
    ∃ r x, Emitted i (schedule i) r x ∧ g = r.gain ∧
      (if needStep i r then ∃ bound p, CheckedFilter i true true bound (some p) ∧
         ((i.corrected ∧ g = []) ∨ (¬i.corrected ∧ ∃ o, p.total = .ok ⟨o,.pos⟩ ∧ g = i.seen o))
       else g = []) := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨_,.inr (.inl hg)⟩
  have eg := Except.ok.inj (hg.symm.trans h.fields.gain)
  subst g
  refine ⟨_,_,h,rfl,?_⟩
  obtain ⟨a,mom,step,mb,sb,hp⟩ := h.spec
  rw [← hp.stepScale.shape]
  have e := hp.gainEq
  have checked := hp.stepScale
  rw [← hp.stepScale.shape] at checked
  cases step with
  | none => exact (Except.ok.inj e).symm
  | some p => exact ⟨sb,p,checked,gain_ok e⟩

theorem schedule_update {u} (hu : (schedule i).update = .ok u) :
    ∃ r x l f, Emitted i (schedule i) r x ∧ (schedule i).lr = .ok l ∧
      (r.g.1 = 0 ∧ f = [] ∨ r.g.1 ≠ 0 ∧ r.size = .ok f) ∧
      u = step_rms l (Exp.smul r.g.1 f) (Exp.smul r.g.2 r.b) := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨_,.inr (.inr (.inr (.inr (.inr (.inr (.inl hu))))))⟩
  rw [h.fields.update] at hu
  obtain ⟨l,hl,e⟩ := bind_ok.mp hu
  dsimp only at e
  split at e
  · contradiction
  split at e
  · rename_i he
    cases e
    refine ⟨r,x,l,[],h,hl,Or.inl ⟨beq_iff_eq.mp he,rfl⟩,?_⟩
    rfl
  · rename_i he
    cases hf : r.size <;> rw [hf] at e <;> cases e
    exact ⟨r,x,l,_,h,hl,Or.inr ⟨by simpa using he,hf⟩,rfl⟩

theorem schedule_diffusion {u} (hu : (schedule i).diffusion = .ok u) :
    ∃ r x l, Emitted i (schedule i) r x ∧ (schedule i).lr = .ok l ∧
      ((joint i r ∧ ∃ c ∈ r.cov, u = step_diffusion l (Exp.smul (1/2) c) []) ∨
       (¬joint i r ∧ r.g.1 = 1 ∧ u = step_diffusion l
         (Exp.smul r.g.2 r.b + moment_candidate i.noise i.batch) r.gain)) := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨_,.inr (.inr (.inr (.inr (.inr (.inr (.inr hu))))))⟩
  rw [h.fields.diffusion] at hu
  obtain ⟨l,hl,e⟩ := bind_ok.mp hu
  refine ⟨r,x,l,h,hl,?_⟩
  split at e
  · rename_i hj
    cases hc : r.cov <;> rw [hc] at e <;> cases e
    exact Or.inl ⟨hj,_,rfl,rfl⟩
  split at e
  · rename_i he
    cases e
    exact Or.inr ⟨by assumption,beq_iff_eq.mp he,rfl⟩
  contradiction

def Sized (i : Input) (r : Reading) (f : Exp) :=
  (i.damping.any (·.1 != 0) = true ∧ ¬i.separateDamping ∧ r.size = .ok f) ∨
    ((∀ g ∈ i.damping, g.1 = 0) ∧ f = [])

private theorem eps_result {e : Result} (h : Emitted i o r x) (he : o.eps = some e) :
    i.damping ≠ [] ∧ damping i r = e := by
  rw [h.fields.eps] at he
  cases hd : i.damping <;> rw [hd] at he <;> simp_all

private theorem scale_input {f : Exp} (hd : ¬(i.damping.any (·.1 != 0) && i.separateDamping) = true)
    (hf : demandSize i r = .ok f) : Sized i r f := by
  unfold demandSize at hf
  split at hf
  · rename_i h
    exact Or.inl ⟨h,by simpa [h] using hd,hf⟩
  · rename_i h
    cases hf
    exact Or.inr ⟨by simpa [List.any_eq_false] using h,rfl⟩

private theorem least_dedup {E : Exp} (xs : List Exp) {e} :
    LeastOnRays E xs.eraseDups e ↔ LeastOnRays E xs e := by
  simp only [LeastOnRays, List.mem_eraseDups]

theorem schedule_eps {e} (he : (schedule i).eps = some (.ok e)) :
    ∃ r x, Emitted i (schedule i) r x ∧ i.damping ≠ [] ∧
      (i.dominant = some true ∧ ¬i.zeroEps ∧ e = [] ∨
       i.dominant = some false ∧ ∃ f, Sized i r f ∧ LeastOnRays i.exposure (sizes i r f) e) := by
  obtain ⟨r,x,h⟩ := schedule_emits (i := i) ⟨_,.inr (.inr (.inl he))⟩
  obtain ⟨hne,hd⟩ := eps_result h he
  refine ⟨r,x,h,hne,?_⟩
  unfold damping at hd
  split at hd
  · cases hd
    obtain ⟨_,_,_,_,_,hs⟩ := h.spec
    have hh := beq_iff_eq.mp (show (i.dominant == some true) = true by assumption)
    exact Or.inl ⟨hh,hs.guards.eps hh hne,rfl⟩
  rename_i hdom
  split at hd
  · cases hd
  split at hd
  · cases hd
  rename_i hsep
  have hn : i.dominant = some false := by
    obtain ⟨_,_,_,_,_,hs⟩ := h.spec
    have := hs.mode
    cases hopt : i.dominant <;> simp_all
  refine Or.inr ⟨hn,?_⟩
  unfold candidates at hd
  cases hf : demandSize i r <;> rw [hf] at hd
  · cases hd
  rename_i f
  change least i.exposure (sizes i r f).eraseDups = _ at hd
  have hl := eps_least i.exposure (sizes i r f).eraseDups
  rw [hd] at hl
  exact ⟨f,scale_input hsep hf,(least_dedup _).mp hl⟩

private theorem not_damping {xs : List Exp} {e} (he : Early e) (h : Stopped i o e)
    (hd : o.eps = some (.error (.damping xs))) : False := by
  obtain ⟨_,_,rfl⟩ := h
  simp [refuse] at hd
  obtain ⟨_,_,rfl⟩ := hd
  contradiction

theorem schedule_damping {xs} (he : (schedule i).eps = some (.error (.damping xs))) :
    ∃ r x f, Emitted i (schedule i) r x ∧ Sized i r f ∧ xs = (sizes i r f).eraseDups ∧
      (Free i.exposure → ¬∃ e, LeastOnRays i.exposure (sizes i r f) e) := by
  rcases schedule_trace i with ⟨_,ha,hs⟩ | ⟨_,_,_,_,_,hs,_⟩ | ⟨r,x,h⟩
  · exact (not_damping ha hs he).elim
  · obtain ⟨_,_,h⟩ := hs
    rw [h] at he
    simp [refuse] at he
  obtain ⟨_,hd⟩ := eps_result h he
  unfold damping at hd
  split at hd
  · contradiction
  split at hd
  · cases hd
  split at hd
  · cases hd
  rename_i hsep
  unfold candidates at hd
  cases hf : demandSize i r <;> rw [hf] at hd
  · cases hd
    unfold demandSize at hf
    split at hf
    · have hbad := h.spec.early_size hf
      contradiction
    · contradiction
  rename_i f
  change least i.exposure (sizes i r f).eraseDups = _ at hd
  have hl := eps_least i.exposure (sizes i r f).eraseDups
  rw [hd] at hl
  exact ⟨r,x,f,h,scale_input hsep hf,Reason.damping.inj hl.1,
    fun hE ⟨e,g⟩ => hl.2 hE ⟨e,(least_dedup _).mpr g⟩⟩

/-- If the step or its damping reads the first moment, its size uses that filter's
    own squared-weight ratio and gain. -/
theorem schedule_size (h : Emitted i (schedule i) r x) (need : needsSize i r.g) {f} (hf : r.size = .ok f) :
    ∃ bound p o u, CheckedFilter i true true bound (some p) ∧
      (bound → Premise.filterBase ∈ r.rests) ∧ p.ratio = .ok o ∧ o.le .zero ∧
      dominant i.toDemand (filtered_noise (moment_candidate i.noise i.batch) (i.seen o)) = .ok u ∧
      Dominates i.toDemand (filtered_noise (moment_candidate i.noise i.batch) (i.seen o)) u ∧
      gain i p = .ok r.gain ∧ f = u + r.gain := by
  obtain ⟨a,mom,step,mb,sb,hp⟩ := h.spec
  have hc := hp.stepScale
  simp only [needStep,need,Bool.or_true] at hc
  have hh := hc.shape
  cases step with
  | none => contradiction
  | some p =>
    rw [hp.size,ite_eq_left need] at hf
    obtain ⟨o,u,ho,hle,hd,he⟩ := firstSize_ok (i := i) (p := p) (k := r.gain) hf
    refine ⟨sb,p,o,u,hc,?_,ho,hle,hd,dominant_sound hd,hp.gainEq,he⟩
    intro b
    obtain ⟨_,hq,_⟩ := hp.premises
    simp [hq,whenP,b]

/-- On the weak branch the actual momentum report supplies v. An off-horizon ratio also
    requires its carrier check to clear. -/
theorem schedule_readout (h : Emitted i (schedule i) r x) :
    (regime i r.b = .weak ∧ ∃ bound p o,
      CheckedFilter i false true bound (some p) ∧ (bound → Premise.filterBase ∈ r.rests) ∧
      p.ratio = .ok o ∧ o.le .zero ∧ r.v = some (i.seen o) ∧ r.nonneg = p.nonneg ∧
      (o ≠ .horizon → p.carried = .ok false)) ∨
    (regime i r.b ≠ .weak ∧ r.v = none ∧ r.nonneg = none) := by
  obtain ⟨a,mom,step,mb,sb,hp⟩ := h.spec
  have hc := hp.momentum
  have hh := hc.shape
  cases mom with
  | none =>
    right
    exact ⟨by simpa using hh,hp.velocity,hp.signs⟩
  | some p =>
    left
    obtain ⟨o,ho,hle,hv,hcarr⟩ := hp.clean h.clean p rfl
    rw [← hh] at hc
    refine ⟨by simpa using hh,mb,p,o,hc,?_,ho,hle,hv,hp.signs,hcarr⟩
    intro b
    obtain ⟨_,hq,_⟩ := hp.premises
    simp [hq,whenP,b]


private theorem dominant_choice {d : Demand} {b n : Exp} (h : dominant d n = .ok b) :
    b = d.mean ∨ b = n := by
  simp only [dominant] at h
  split at h
  · cases h
    exact Or.inr rfl
  split at h
  case h_2 => contradiction
  split at h
  · contradiction
  split at h
  · contradiction
  obtain ⟨_,_,he⟩ := bind_ok.mp h
  split at he
  · contradiction
  split at he
  · contradiction
  split at he <;> cases he <;> simp

/-- An emitted declared response has both inputs. Without a declaration the mean is
    on the iso-horizon family and the b comparison selects the weak or drift branch. -/
theorem schedule_regime (h : Emitted i (schedule i) r x) :
    (regime i r.b = .declared ∧ i.meanResponse = some r.meanResponse ∧ i.covariance = r.cov ∧ r.cov.isSome) ∨
    (i.meanResponse = none ∧ i.covariance = none ∧ i.mean = moment_candidate i.noise i.tokens ∧
      (regime i r.b = .weak ∧ r.b = moment_candidate i.noise i.batch ∨
       regime i r.b = .drift ∧ r.b = i.mean ∧ r.b ≠ moment_candidate i.noise i.batch)) := by
  obtain ⟨_,_,_,_,_,hp⟩ := h.spec
  by_cases hd : i.declared
  · have hc := h.complete hd
    refine Or.inl ⟨by simp [regime,hd],?_,?_,hc.2⟩
    · rw [hp.mean,ite_eq_left hd]
      have hm := hc.1
      cases he : i.meanResponse <;> simp_all
    · rw [hp.covariance,ite_eq_left hd]
  have hm : i.mean = moment_candidate i.noise i.tokens := by
    by_contra hn
    exact h.mode (by simp [regime,hd,hn])
  have no := hd
  simp [Input.declared] at no
  refine Or.inr ⟨no.1,no.2,hm,?_⟩
  by_cases he : r.b = i.stepNoise
  · exact Or.inl ⟨by simp [regime,hd,hm,he],he⟩
  exact Or.inr ⟨by simp [regime,hd,hm,he],(dominant_choice hp.second).resolve_right he,he⟩

end TensorEngine.Core.Time.Program
