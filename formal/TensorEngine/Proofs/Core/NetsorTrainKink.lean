/- The trained tape hits no relu kink at T = 2 (`Prog.TrainNoKink`). A step-1 relu pre-activation that step 1 moves
   freshly (`Prog.trainKinkFresh`) is affine in a row coordinate and equals its init value wherever the slope vanishes, so it
   has no atom at 0; every other relu VJP reads an init pre-activation, a nonzero linear form. -/
import TensorEngine.Proofs.Core.NetsorGate

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- A function affine in `t` that equals a function with no atom at 0 wherever its slope vanishes has no atom at 0. -/
theorem stdPi_aff_zero_null {a : ℕ} (t : Fin a) {f g s : (Fin a → ℝ) → ℝ} (hf : Measurable f) (haf : AffIn t f s)
    (hg : stdPi a {ξ | g ξ = 0} = 0) (hfg : ∀ ξ, s ξ = 0 → f ξ = g ξ) : stdPi a {ξ | f ξ = 0} = 0 := by
  have hu : ∀ c : ℝ, Measurable fun ξ : Fin a → ℝ => Function.update ξ t c := fun c => measurable_update_left
  set A := {ξ | f (Function.update ξ t 1) ≠ f (Function.update ξ t 0)}
  have hA : ∀ ξ, ξ ∈ A ↔ s ξ ≠ 0 := fun ξ => by
    simp only [A, Set.mem_ofPred_eq, ne_eq, haf ξ]
    constructor <;> intro h h' <;> apply h
    · simp [h']
    · linarith
  have hAt : ∀ ξ x, Function.update ξ t x ∈ A ↔ ξ ∈ A := fun ξ x => by simp [A]
  refine measure_mono_null (fun ξ (hξ : f ξ = 0) => ?_) (measure_union_null (s := A ∩ {ξ | f ξ = 0}) ?_ hg)
  · by_cases hs : s ξ = 0
    · exact Or.inr (show g ξ = 0 by rw [← hfg ξ hs]; exact hξ)
    · exact Or.inl ⟨(hA ξ).2 hs, hξ⟩
  refine stdPi_null_of_sections t
    ((measurableSet_eq_fun (hf.comp (hu 1)) (hf.comp (hu 0))).compl.inter (hf (measurableSet_singleton 0)))
    fun ξ => ?_
  by_cases hξ : ξ ∈ A
  · have hs := (hA ξ).1 hξ
    refine measure_mono_null (fun x hx => Set.mem_singleton_iff.2 ?_) (Real.volume_singleton (a := ξ t - f ξ / s ξ))
    have h0 : f ξ + s ξ * (x - ξ t) = 0 := by
      rw [← haf ξ x]
      exact hx.2
    have hx' : x - ξ t = -f ξ / s ξ := by
      rw [eq_div_iff hs]
      linear_combination h0
    rw [neg_div] at hx'
    linarith
  · exact measure_mono_null (fun x hx => (hξ ((hAt ξ x).1 hx.1)).elim) measure_empty

end TensorEngine.Programs.GenX.NonSmooth

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled

variable {p : Prog} {μ : Model}

theorem Expr.leaves_mono {np nv b b' : ℕ} (hb : b ≤ b') {e : Expr} {l : List Expr}
    (h : e.leaves np nv b = some l) : e.leaves np nv b' = some l := by
  induction e generalizing l with
  | g j =>
    by_cases hj : j < b
    · have hj' : j < b' := by omega
      simp only [Expr.leaves, hj, hj', ite_true] at h ⊢
      exact h
    · simp [Expr.leaves, hj] at h
  | mul x y ihx ihy => cases x <;> cases y <;> simp_all [Expr.leaves]
  | add x y ihx ihy =>
    simp only [Expr.leaves] at h
    cases hx : x.leaves np nv b <;> cases hy : y.leaves np nv b <;> simp [hx, hy] at h
    simp [Expr.leaves, ihx hx, ihy hy, h]
  | _ => simp [Expr.leaves] at h

theorem Expr.gauss_mono {np nv b b' : ℕ} (hb : b ≤ b') {e : Expr} (h : e.gauss np nv b = true) :
    e.gauss np nv b' = true := by
  cases hl : e.leaves np nv b with
  | none => simp [Expr.gauss, hl] at h
  | some l => simpa [Expr.gauss, Expr.leaves_mono hb hl, hl] using h

/-- `e` applies no VJP, so it hits no kink. -/
def Term.NoVjp : Term → Prop
  | .vjp .. => False
  | .act _ e | .neg e | .smap _ e | .sum e | .loss e => e.NoVjp
  | .add x y | .mul x y => x.NoVjp ∧ y.NoVjp
  | _ => True

theorem Term.not_kinked_of_noVjp : ∀ {e : Term}, e.NoVjp → ∀ u m r, ¬ e.Kinked μ u m r
  | .act _ e, h, u, m, r | .neg e, h, u, m, r | .smap _ e, h, u, m, r => Term.not_kinked_of_noVjp (e := e) h u m r
  | .sum e, h, u, m, _ => fun ⟨r', hr⟩ => Term.not_kinked_of_noVjp (e := e) h u m r' hr
  | .loss e, h, _, m, _ => fun ⟨r', hr⟩ => Term.not_kinked_of_noVjp (e := e) h _ m r' hr
  | .add x y, h, u, m, r | .mul x y, h, u, m, r => fun hk =>
    Or.elim hk (Term.not_kinked_of_noVjp (e := x) h.1 u m r) (Term.not_kinked_of_noVjp (e := y) h.2 u m r)
  | .vjp .., h, _, _, _ => h.elim
  | .row _, _, _, _, _ | .rowR _, _, _, _, _ | .mom _, _, _, _, _ | .momR _, _, _, _, _ | .c _, _, _, _, _
  | .lr _, _, _, _, _ | .lit _, _, _, _, _ => id

theorem Term.noVjp_addAll : ∀ {b : Term} {l : List Term}, b.NoVjp → (∀ x ∈ l, x.NoVjp) → (addAll b l).NoVjp
  | _, [], hb, _ => hb
  | b, x :: l, hb, hl => Term.noVjp_addAll (b := .add b x) (l := l) (And.intro hb (hl x List.mem_cons_self))
    fun y hy => hl y (List.mem_cons_of_mem _ hy)

theorem Term.kinked_addAll {u m : ℕ → ℝ} {r : ℕ} : ∀ {b : Term} {l : List Term}, (addAll b l).Kinked μ u m r →
    b.Kinked μ u m r ∨ ∃ x ∈ l, x.Kinked μ u m r
  | _, [], h => Or.inl h
  | b, x :: l, h => Or.elim (Term.kinked_addAll (b := .add b x) (l := l) h)
    (fun h' => Or.elim h' Or.inl fun hx => Or.inr ⟨x, List.mem_cons_self, hx⟩)
    fun ⟨y, hy, hk⟩ => Or.inr ⟨y, List.mem_cons_of_mem _ hy, hk⟩

theorem Prog.lower_noVjp (d : ℕ) : ∀ {e : Expr}, e.vjpFree = true → (p.lower d e).NoVjp
  | .g _, _ | .v _, _ | .c _, _ | .lit _, _ | .mom _, _ => trivial
  | .seed, _ => by simp [Prog.lower, Term.NoVjp]
  | .act _ e, h | .map _ e, h => Prog.lower_noVjp d (e := e) (by simpa [Expr.vjpFree, Expr.fold] using h)
  | .add x y, h | .mul x y, h => by
    simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true] at h
    exact And.intro (Prog.lower_noVjp d h.1) (Prog.lower_noVjp d h.2)
  | .vjp .., h => absurd h (by simp [Expr.vjpFree, Expr.fold])

theorem Prog.logit_noVjp (d T : ℕ) : ∀ t, (p.logit d T t).NoVjp := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hy : (p.yv d T t).NoVjp := by
    rw [Prog.yv, Prog.yAt]
    refine Term.noVjp_addAll trivial fun x hx => ?_
    obtain ⟨s, rfl⟩ := List.mem_ofFn.1 hx
    simp only [Term.NoVjp, rate2, true_and, and_true]
    exact ih s s.2
  rw [Prog.logit_eq]
  refine Term.noVjp_addAll ⟨trivial, hy⟩ fun x hx => ?_
  unfold Prog.biasSteps at hx
  split at hx
  · obtain ⟨s, rfl⟩ := List.mem_ofFn.1 hx
    simp only [Term.NoVjp, rate2, true_and]
    exact ih s s.2
  · simp at hx

/-- The seed at step 1 applies no VJP when the readout applies none. -/
theorem Prog.seed1_noVjp (hro : p.readout.vjpFree = true) (d : ℕ) : (p.exprAt d 2 1 .seed).NoVjp := by
  rw [Prog.exprAt]
  simp only [one_ne_zero, ite_false, Term.NoVjp, true_and]
  refine ⟨p.logit_noVjp _ _ _, Term.noVjp_addAll trivial fun x hx => ?_⟩
  obtain ⟨s, rfl⟩ := List.mem_ofFn.1 hx
  have hs : (s : ℕ) = 0 := by
    have := s.isLt
    omega
  rw [hs, Prog.exprAt_zero]
  simp only [Term.NoVjp, rate2, true_and]
  exact ⟨p.logit_noVjp _ _ _, p.lower_noVjp _ hro⟩

/-- For `Prog.TrainNoKink`: a relu pre-activation that step 1 moves freshly has no atom at 0 at a later stage. -/
theorem Prog.pre1_noAtom (h : p.Env μ) (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) {x : Expr} {b a : ℕ}
    (hbF : b ≤ p.forward) (hx : (x.init p.zeroVec).gauss p.params.length p.vecs.length b = true)
    (hfx : p.inFresh (.act .relu x) b = true) (hKa : (p.denote p.zeroVec μ).K ≤ a) (haK : a ≤ (p.trained μ).K)
    (hab : ∀ j < b, p.gS μ.dOut 2 1 j < a) : stdPi a {ξ | p.evT μ a (p.exprAt μ.dOut 2 1 x) ξ = 0} = 0 := by
  obtain ⟨t, -, sl, haff, -, h0⟩ := p.pre1_lead (x := .act .relu x) h hbF hfx (p.rateOk_of_sign h.kappa hη _ _)
    hKa haK hab fun j hj => p.fwd1_pivot h hfr (p.rateNondeg_of_sign h.kappa hη) j (hj.trans_le hbF)
  have hE0 : ∀ ξ, p.evT μ a (p.lower μ.dOut (x.init p.zeroVec)) ξ = p.evT μ a (p.lower μ.dOut x) ξ := fun ξ =>
    Prog.lower_init μ μ.dOut (fun i hi => p.trained_zero h.unshared hi ξ) x
  have hA := p.pre0_noAtom h.good h.unshared h.gaussFwd h.kappa hKa (Expr.gauss_mono hbF hx) (Expr.zfree_init _ _)
  simp only [hE0] at hA
  exact stdPi_aff_zero_null t (p.evT_meas h haK _) haff hA h0

/-- A row read at step 0 at a later stage hits no kink when its init view's relu VJPs
    have almost surely nonzero arguments. -/
theorem Prog.ae_not_kinked0 (h : p.Env μ) {a b : ℕ} (hbF : b ≤ p.forward) (hKa : (p.denote p.zeroVec μ).K ≤ a)
    (M : ℕ → ℝ) {e : Expr} (he : (e.init p.zeroVec).reluAll (fun y => (p.atInit.support b y).ae) = true) :
    ∀ᵐ ξ ∂(stdPi a), ¬ (p.lower μ.dOut e).Kinked μ (coord ((p.trained μ).row a ξ)) M 0 := by
  have hF := h.good.fwd
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hF
  refine (Prog.ae_not_kinked h.unshared h.gaussFwd h.kappa hbF (fun j hj => ?_) (by omega)
    (fun ξ => coord ((p.trained μ).row a ξ)) (fun ξ c hc hg => p.trained_own h.unshared hc hg ξ) he (Expr.zfree_init _ _)
    M 0).mono fun ξ hξ => Prog.not_kinked_init μ.dOut (fun i hi => p.trained_zero h.unshared hi ξ) e hξ
  simp only [Prog.gStage, show j < p.forward by omega, ite_true]
  omega

/-- For `Prog.TrainNoKink`: a row whose relu VJPs read Gaussian, freshly moved pre-activations, read at step 1 at a
    stage above the step-1 forward G-vars it reads, hits no kink. -/
theorem Prog.ae_not_kinked1 (h : p.Env μ) (hK : p.atInit.kinkFree = true)
    (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) {a b : ℕ} (hbF : b ≤ p.forward)
    (hKa : (p.denote p.zeroVec μ).K ≤ a) (haK : a ≤ (p.trained μ).K) (hba : p.bnd μ.dOut 2 1 b false ≤ a)
    (M : ℕ → ℝ)
    (hM : ∀ c < a, M c = coord (fun c : Fin a => pg ((p.trained μ).star a) 4 c c) c) :
    ∀ e : Expr, e.reluAll (fun x => (x.init p.zeroVec).gauss p.params.length p.vecs.length b &&
      p.inFresh (.act .relu x) b) = true →
      ∀ᵐ ξ ∂(stdPi a), ¬ (p.exprAt μ.dOut 2 1 e).Kinked μ (coord ((p.trained μ).row a ξ)) M 0 := by
  have hF := h.good.fwd
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hF
  obtain ⟨-, -, hins, hrows⟩ := Prog.kinkFree_iff.1 hK
  have instr0 : ∀ k (i : Instr), p.instrs[k]? = some i →
      ∀ᵐ ξ ∂(stdPi a), ¬ (p.lower μ.dOut i.input).Kinked μ (coord ((p.trained μ).row a ξ)) M 0 :=
    fun k i hi => p.ae_not_kinked0 h (min_le_right _ _) hKa M
      (hins k { i with input := i.input.init p.zeroVec } (by simp [Prog.atInit, hi]))
  have hab : ∀ j < b, p.gS μ.dOut 2 1 j < a := fun j hj => by
    have : p.gS μ.dOut 2 1 j < p.bnd μ.dOut 2 1 b false := by
      simp only [Prog.gS, Prog.bnd, Prog.islot, one_ne_zero, ite_false, hj.trans_le hbF, ite_true,
        Bool.false_eq_true]
      omega
    omega
  have hs0 : ∀ s : Fin 1, (s : ℕ) = 0 := fun s => by
    have := s.isLt
    omega
  intro e
  induction e with
  | g k =>
    intro _
    rcases hk : p.instrs[k]? with _ | i
    · refine ae_of_all _ fun ξ hk1 => ?_
      rw [Prog.exprAt] at hk1
      simp [hk, Term.Kinked] at hk1
    rcases hf : p.useOf i.mat false with _ | f
    · refine ae_of_all _ fun ξ hk1 => ?_
      rw [Prog.exprAt] at hk1
      simp [hk, hf, Term.Kinked] at hk1
    rcases hb : p.useOf i.mat true with _ | u
    · refine ae_of_all _ fun ξ hk1 => ?_
      rw [Prog.exprAt] at hk1
      simp [hk, hf, hb, Term.Kinked] at hk1
    have h0 : ∀ᵐ ξ ∂(stdPi a), ¬ (p.lower μ.dOut (if i.tr then f.input else u.input)).Kinked μ
        (coord ((p.trained μ).row a ξ)) M 0 := by
      split
      · obtain ⟨k', hk'⟩ := Prog.useOf_mem hf
        exact instr0 k' f hk'
      · obtain ⟨k', hk'⟩ := Prog.useOf_mem hb
        exact instr0 k' u hk'
    filter_upwards [h0] with ξ hξ hk1
    rw [Prog.exprAt] at hk1
    simp only [one_ne_zero, ite_false, hk, hf, hb] at hk1
    rcases Term.kinked_addAll hk1 with h1 | ⟨y, hy, hky⟩
    · exact h1
    obtain ⟨s, rfl⟩ := List.mem_ofFn.1 hy
    rw [hs0 s, Prog.exprAt_zero] at hky
    simp only [Term.Kinked, rate3, rate2, false_or] at hky
    exact hξ hky
  | v j =>
    intro _
    rcases hv : p.vecGrad j with _ | ⟨q, g⟩
    · refine ae_of_all _ fun ξ hk1 => ?_
      rw [Prog.exprAt] at hk1
      simp [hv, Term.Kinked] at hk1
    obtain ⟨r, hr, rfl⟩ := Prog.vecGrad_mem hv
    filter_upwards [p.ae_not_kinked0 h le_rfl hKa M (hrows _ (List.mem_map_of_mem hr))] with ξ hξ hk1
    rw [Prog.exprAt] at hk1
    simp only [one_ne_zero, ite_false, hv] at hk1
    rcases Term.kinked_addAll hk1 with h1 | ⟨y, hy, hky⟩
    · exact h1
    obtain ⟨s, rfl⟩ := List.mem_ofFn.1 hy
    rw [hs0 s, Prog.exprAt_zero] at hky
    simp only [Term.Kinked, rate2, false_or] at hky
    exact hξ hky
  | c q =>
    intro _
    refine ae_of_all _ fun ξ hk1 => ?_
    rw [Prog.exprAt_c] at hk1
    exact hk1
  | lit q | mom q =>
    intro _
    refine ae_of_all _ fun ξ hk1 => ?_
    rw [Prog.exprAt] at hk1
    simp [Term.Kinked] at hk1
  | seed => exact fun _ => ae_of_all _ fun ξ => Term.not_kinked_of_noVjp (p.seed1_noVjp h.vjpFree _) _ _ _
  | act k e ih =>
    intro h1
    filter_upwards [ih (by simpa [Expr.reluAll, Expr.fold] using h1)] with ξ hξ hk1
    rw [Prog.exprAt_act] at hk1
    exact hξ hk1
  | map f e ih =>
    intro h1
    filter_upwards [ih (by simpa [Expr.reluAll, Expr.fold] using h1)] with ξ hξ hk1
    rw [Prog.exprAt] at hk1
    simp only [one_ne_zero, ite_false] at hk1
    exact hξ hk1
  | add x y ihx ihy =>
    intro h1
    simp only [Expr.reluAll, Expr.fold, Bool.and_eq_true] at h1
    filter_upwards [ihx h1.1, ihy h1.2] with ξ e1 e2 hk1
    rw [Prog.exprAt_add] at hk1
    exact Or.elim hk1 e1 e2
  | mul x y ihx ihy =>
    intro h1
    simp only [Expr.reluAll, Expr.fold, Bool.and_eq_true] at h1
    filter_upwards [ihx h1.1, ihy h1.2] with ξ e1 e2 hk1
    rw [Prog.exprAt_mul] at hk1
    exact Or.elim hk1 e1 e2
  | vjp f dy x ihd ihx =>
    intro h1
    simp only [Expr.reluAll, Expr.fold, Bool.and_eq_true] at h1
    obtain ⟨⟨hd1, hx1⟩, hg⟩ := h1
    have h3 : ∀ᵐ ξ ∂(stdPi a), f = .relu →
        (p.exprAt μ.dOut 2 1 x).eval μ (coord ((p.trained μ).row a ξ)) M 0 ≠ 0 := by
      cases f with
      | relu =>
        obtain ⟨hg1, hg2⟩ : (x.init p.zeroVec).gauss p.params.length p.vecs.length b = true ∧
            p.inFresh (.act .relu x) b = true := by
          simpa using hg
        have hg0 : x.gauss p.params.length p.vecs.length b = true := by
          have h' := hg2
          unfold Prog.inFresh at h'
          rw [Bool.and_eq_true] at h'
          exact h'.1
        have hxB : x.Below b p.vecs.length false := by
          cases hl : x.leaves p.params.length p.vecs.length b with
          | none => simp [Expr.gauss, hl] at hg0
          | some l => exact Expr.leaves_below hl
        have heval : ∀ ξ, (p.exprAt μ.dOut 2 1 x).eval μ (coord ((p.trained μ).row a ξ)) M 0 =
            p.evT μ a (p.exprAt μ.dOut 2 1 x) ξ := fun ξ =>
          Term.eval_congr (μ := μ) (a := a) (fun c hc => hM c hc) _ (fun _ _ => rfl)
            ((p.exprAt_below μ h.good (T := 2) 1 x (by norm_num) (hbF.trans hF) (fun h' => absurd h' (by simp))
              (fun _ => hbF) hxB 1).mono hba) 0 Nat.zero_lt_one
        rw [ae_iff]
        refine measure_mono_null (fun ξ hξ => ?_) (p.pre1_noAtom h hfr hη hbF hg1 hg2 hKa haK hab)
        simp only [Set.mem_ofPred_eq, not_forall, not_not] at hξ ⊢
        rw [← heval ξ]
        exact hξ.2
      | tanh => exact ae_of_all _ fun ξ h' => absurd h' (by simp)
      | silu => exact ae_of_all _ fun ξ h' => absurd h' (by simp)
    filter_upwards [ihd hd1, ihx hx1, h3] with ξ e1 e2 e3
    rw [Prog.exprAt_vjp]
    simp only [Term.Kinked, not_or]
    exact ⟨e1, e2, fun h5 => e3 h5.1 h5.2⟩

/-- A step-1 instruction slot's term (T = 2): a pad, its G-var's input, or the moment of its init and step-1 inputs. -/
theorem Prog.instr2_terms {d k s : ℕ} {e : Term} (he : e ∈ (p.instrStage d 2 1 k s).terms) :
    e = .c 0 ∨ ∃ i, p.instrs[k]? = some i ∧
      (e = p.exprAt d 2 1 i.input ∨ e = .mul (p.lower d i.input) (p.exprAt d 2 1 i.input)) := by
  unfold Prog.instrStage at he
  rcases hk : p.instrs[k]? with _ | i
  · simp only [hk, Prog.pad, Stage.terms, List.mem_singleton] at he
    exact Or.inl he
  simp only [hk] at he
  split_ifs at he with h1 h2
  · simp only [Stage.terms, List.mem_singleton] at he
    exact Or.inr ⟨i, rfl, Or.inl he⟩
  · obtain rfl : s = 0 := by omega
    simp only [Stage.terms, List.mem_singleton, Prog.exprAt_zero] at he
    exact Or.inr ⟨i, rfl, Or.inr he⟩
  · simp only [Prog.pad, Stage.terms, List.mem_singleton] at he
    exact Or.inl he

/-- A step-1 stage's term (T = 2): a pad, or an instruction's input or the readout at step 1, alone or times a row or
    its init value, read at a stage above the step-1 forward G-vars it reads. -/
theorem Prog.train2_term {d a : ℕ} (ha : (p.tape p.zeroVec d).stages.length ≤ a) {st : Stage}
    (h : (p.train p.zeroVec d 2).stages[a]? = some st) {e : Term} (he : e ∈ st.terms) :
    e = .c 0 ∨ ∃ x b, b ≤ p.forward ∧ p.bnd d 2 1 b false ≤ a ∧
      (x = p.readout ∨ ∃ k i, p.instrs[k]? = some i ∧ x = i.input ∧ b = min k p.forward) ∧
      (e = p.exprAt d 2 1 x ∨ e = .mul (p.lower d x) (p.exprAt d 2 1 x) ∨
        ∃ c, e = .mul (.row c) (p.exprAt d 2 1 x)) := by
  have hlen := (List.getElem?_eq_some_iff.1 h).1
  simp only [Prog.train, List.length_append, List.length_map, List.length_range] at hlen
  norm_num at hlen
  obtain ⟨j, rfl⟩ : ∃ j, a = (p.tape p.zeroVec d).stages.length + j := ⟨a - (p.tape p.zeroVec d).stages.length, by omega⟩
  have hj : j < p.block d 2 := by omega
  have hst := p.train_slot (z := p.zeroVec) d 2 (t := 1) le_rfl (by norm_num) hj
  have hoff : p.off d 2 1 = (p.tape p.zeroVec d).stages.length := by
    rw [p.off_eq (z := p.zeroVec)]
    simp
  rw [hoff, h, Option.some.injEq] at hst
  subst hst
  have hbnd : ∀ b, p.bnd d 2 1 b false = (p.tape p.zeroVec d).stages.length + b * 2 := fun b => by
    simp only [Prog.bnd, one_ne_zero, ite_false]
    rw [hoff]
    simp
  have hinstr : ∀ k s, e ∈ (p.instrStage d 2 1 k s).terms → min k p.forward * 2 ≤ j →
      e = .c 0 ∨ ∃ x b, b ≤ p.forward ∧ p.bnd d 2 1 b false ≤ (p.tape p.zeroVec d).stages.length + j ∧
        (x = p.readout ∨ ∃ k i, p.instrs[k]? = some i ∧ x = i.input ∧ b = min k p.forward) ∧
        (e = p.exprAt d 2 1 x ∨ e = .mul (p.lower d x) (p.exprAt d 2 1 x) ∨
          ∃ c, e = .mul (.row c) (p.exprAt d 2 1 x)) := fun k s he' hk => by
    rcases p.instr2_terms he' with rfl | ⟨i, hi, he''⟩
    · exact Or.inl rfl
    · refine Or.inr ⟨i.input, min k p.forward, min_le_right _ _, ?_, Or.inr ⟨k, i, hi, rfl, rfl⟩,
        Or.elim he'' Or.inl fun h' => Or.inr (Or.inl h')⟩
      rw [hbnd]
      omega
  have hro : p.bnd d 2 1 p.forward false ≤ (p.tape p.zeroVec d).stages.length + j → ∀ e', (e' = p.exprAt d 2 1 p.readout ∨
      e' = .mul (p.lower d p.readout) (p.exprAt d 2 1 p.readout) ∨
        ∃ c, e' = .mul (.row c) (p.exprAt d 2 1 p.readout)) → e' = .c 0 ∨ ∃ x b, b ≤ p.forward ∧
      p.bnd d 2 1 b false ≤ (p.tape p.zeroVec d).stages.length + j ∧
        (x = p.readout ∨ ∃ k i, p.instrs[k]? = some i ∧ x = i.input ∧ b = min k p.forward) ∧
        (e' = p.exprAt d 2 1 x ∨ e' = .mul (p.lower d x) (p.exprAt d 2 1 x) ∨
          ∃ c, e' = .mul (.row c) (p.exprAt d 2 1 x)) := fun hb _ he' =>
    Or.inr ⟨p.readout, p.forward, le_rfl, hb, Or.inl rfl, he'⟩
  unfold Prog.slot at he
  by_cases h1 : j < p.forward * 2
  · simp only [h1, ite_true] at he
    exact hinstr _ _ he (by omega)
  simp only [h1, ite_false] at he
  have hb : p.bnd d 2 1 p.forward false ≤ (p.tape p.zeroVec d).stages.length + j := by
    rw [hbnd]
    omega
  by_cases h2 : j < p.forward * 2 + d
  · simp only [h2, ite_true, Stage.terms, List.mem_singleton] at he
    exact hro hb _ (Or.inr (Or.inr ⟨_, he⟩))
  simp only [h2, ite_false] at he
  by_cases h3 : j < p.forward * 2 + d + 2
  · simp only [h3, ite_true] at he
    split_ifs at he with h4
    · have h5 : j - p.forward * 2 - d = 0 := by omega
      simp only [Stage.terms, List.mem_singleton, h5, Prog.exprAt_zero] at he
      exact hro hb _ (Or.inr (Or.inl he))
    · simp only [Prog.pad, Stage.terms, List.mem_singleton] at he
      exact Or.inl he
  simp only [h3, ite_false] at he
  exact hinstr _ _ he (by omega)

/-- **The trained tape's NoKink** (T = 2), under `Prog.kinkFree`, `Prog.trainKinkFresh`, fresh forward inputs and
    one-signed rates: its init stages are the init tape's, and each step-1 stage reads rows at step 1 above the step-1
    forward G-vars they read (`Prog.ae_not_kinked1`). -/
theorem Prog.train_noKink (h : p.Env μ) (hK : p.atInit.kinkFree = true) (hKF : p.trainKinkFresh = true)
    (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) : (p.train p.zeroVec μ.dOut 2).NoKink μ := by
  have hF := h.good.fwd
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hF
  obtain ⟨-, hro, hins, -⟩ := Prog.kinkFree_iff.1 hK
  have hfi := (Prog.reluAll_iff.1 hKF).1
  intro a ha s hs e he
  by_cases haK : a < (p.tape p.zeroVec μ.dOut).stages.length
  · rw [p.train_pre μ.dOut 2 haK] at hs
    exact p.noKink_stage h.unshared hK h.kappa (fun a ξ => coord ((p.trained μ).row a ξ))
      (fun a ξ c hc hg => p.trained_own h.unshared hc hg ξ) (fun a => coord fun b : Fin a => (p.trained μ).mstar b)
      haK hs he
  rcases p.train2_term (not_lt.1 haK) hs he with rfl | ⟨x, b, hbF, hba, hx, he'⟩
  · exact ae_of_all _ fun ξ hk => hk
  have hKa : (p.denote p.zeroVec μ).K ≤ a := not_lt.1 haK
  obtain ⟨hx0, hx1⟩ : (x.init p.zeroVec).reluAll (fun y => (p.atInit.support b y).ae) = true ∧
      x.reluAll (fun y => (y.init p.zeroVec).gauss p.params.length p.vecs.length b &&
        p.inFresh (.act .relu y) b) = true := by
    rcases hx with rfl | ⟨k, i, hi, rfl, rfl⟩
    · exact ⟨Expr.reluAll_of_vjpFree hro, Expr.reluAll_of_vjpFree h.vjpFree⟩
    · exact ⟨hins k { i with input := i.input.init p.zeroVec } (by simp [Prog.atInit, hi]), hfi k i hi⟩
  have h1 := p.ae_not_kinked1 h hK hfr hη hbF hKa ha.le hba (coord fun b : Fin a => (p.trained μ).mstar b)
    (fun c hc => by
    simp only [coord, hc, dite_true]
    exact (pg_star4_eq _ _ _ _ _ hc).symm) x hx1
  rcases he' with rfl | rfl | ⟨c, rfl⟩
  · exact h1
  · have h0 := p.ae_not_kinked0 h hbF hKa (coord fun b : Fin a => (p.trained μ).mstar b) hx0
    filter_upwards [h0, h1] with ξ e0 e1 hk
    exact Or.elim hk e0 e1
  · filter_upwards [h1] with ξ e1 hk
    exact Or.elim hk id e1

/-- **`Prog.TrainNoKink` at T = 2**, under `Prog.kinkFree`, `Prog.trainKinkFresh`, fresh forward inputs and
    one-signed rates. -/
theorem Prog.trainNoKink (h : p.Env μ) (hK : p.atInit.kinkFree = true) (hKF : p.trainKinkFresh = true)
    (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) : p.TrainNoKink μ 2 := by
  refine ⟨p.train_noKink h hK hKF hfr hη, fun t ht r hr => ?_⟩
  obtain rfl | rfl : t = 0 ∨ t = 1 := by omega
  · exact p.train0_noKink h.unshared h.kappa hK hr
  have hF := h.good.fwd
  have hK2 : (p.trained μ).K = (p.tape p.zeroVec μ.dOut).stages.length + p.block μ.dOut 2 := by
    simp [Prog.train, Tape.denote]
  refine p.ae_not_kinked1 h hK hfr hη le_rfl (p.train_prefix 2).1 le_rfl ?_ _ (fun c hc => ?_) r.expr
    ((Prog.reluAll_iff.1 hKF).2 r hr)
  · rw [hK2]
    simp only [Prog.bnd, Prog.block, one_ne_zero, ite_false, Bool.false_eq_true]
    rw [p.off_eq (z := p.zeroVec), Nat.sub_self, zero_mul, add_zero]
    omega
  · simp only [coord, hc, hc.trans (Nat.lt_succ_self _), dite_true]
    exact (pg_star4_eq _ _ _ _ _ hc).symm

/-- `Prog.unshared`'s planted refusal: two forward instructions apply one matrix. -/
theorem Prog.unshared_refuses :
    ({ mats := ["W"], vecs := ["v"], forward := 2, readout := .g 1,
       instrs := [{ mat := 0, tr := false, scale := 0, input := .v 0 },
         { mat := 0, tr := false, scale := 0, input := .g 0 }] } : Prog).unshared = false := by
  rfl

/-- `Prog.kinkFree`'s planted refusal: a relu VJP reads a tanh, not a Gaussian pre-activation. -/
theorem Prog.kinkFree_refuses :
    ({ vecs := ["v"], params := ["v"],
       rows := [{ tensor := "x", backward := true, expr := .vjp .relu .seed (.act .tanh (.mul (.c 0) (.v 0))) }] } :
      Prog).kinkFree = false := by
  simp only [Prog.kinkFree, Prog.support, Prog.zeroVec, members_fun]
  rfl

/-- `Prog.trainKinkFresh`'s planted refusal, on a `kinkFree` program: the relu VJP's column has no gradient row. -/
theorem Prog.trainKinkFresh_refuses :
    let p : Prog :=
      { vecs := ["v"], params := ["v"],
        rows := [{ tensor := "x", backward := true, expr := .vjp .relu .seed (.mul (.c 0) (.v 0)) }] }
    p.kinkFree = true ∧ p.trainKinkFresh = false := by
  simp only [Prog.kinkFree, Prog.support, Prog.trainKinkFresh, Prog.zeroVec, members_fun]
  exact ⟨rfl, rfl⟩

end TensorEngine.Core.Netsor
