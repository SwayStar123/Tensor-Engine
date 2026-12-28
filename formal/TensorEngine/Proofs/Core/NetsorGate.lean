/- Step-0 omission and no-atom facts and the zero-pivot repeat of a step-1 forward use, toward `Prog.GateOpen` and
   `Prog.TrainNoKink` at T = 2. -/
import TensorEngine.Proofs.Core.NetsorCellLead
import TensorEngine.Proofs.Core.NetsorTrainPivots

open MeasureTheory

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled

variable {p : Prog} {μ : Model}

/-! ### Support-based omission -/

/-- Coordinate `t` is neither a hidden column's nor a forward G-var's init coordinate. -/
def Prog.FwdFree (p : Prog) (μ : Model) {s : ℕ} (t : Fin s) : Prop :=
  ∀ c, (c < p.vecs.length ∨ ∃ j < p.forward, p.gStage μ.dOut j = c) → c ≠ t

/-- A seed-free row omits a coordinate every leaf it reads omits. -/
theorem Prog.lower_omits {a : ℕ} (U : (Fin a → ℝ) → ℕ → ℝ) (m : ℕ → ℝ) (r : ℕ) (t : Fin a) {gb nv : ℕ}
    (hI : ∀ c, (c < nv ∨ ∃ j < gb, p.gStage μ.dOut j = c) → Omits t fun ξ => U ξ c) :
    ∀ e : Expr, e.Below gb nv false → Omits t fun ξ => (p.lower μ.dOut e).eval μ (U ξ) m r
  | .g j, h => hI _ (Or.inr ⟨j, h, rfl⟩)
  | .v i, h => hI _ (Or.inl h)
  | .c _, _ | .lit _, _ | .mom _, _ => fun _ _ => rfl
  | .act _ e, h | .map _ e, h => fun ξ x => by
    simp only [Prog.lower, Term.eval, Prog.lower_omits U m r t hI e h ξ x]
  | .vjp _ a b, h | .add a b, h | .mul a b, h => fun ξ x => by
    simp only [Prog.lower, Term.eval, Prog.lower_omits U m r t hI a h.1 ξ x, Prog.lower_omits U m r t hI b h.2 ξ x]
  | .seed, h => absurd h (by simp [Expr.Below])

/-- For `Prog.TrainNoKink`/`Prog.GateOpen`: a seed-free forward row read at step 0 at a later stage omits every
    `FwdFree` coordinate. -/
theorem Prog.fwd0_omits (hg : p.Good) (hU : p.unshared = true) {s : ℕ} {e : Expr} (he : e.Below p.forward p.vecs.length false)
    {t : Fin s} (ht : p.FwdFree μ t) : Omits t (p.evT μ s (p.lower μ.dOut e)) := by
  refine p.lower_omits (fun ξ => coord ((p.trained μ).row s ξ)) _ 0 t (fun c hc ξ x => ?_) e he
  have hc' : c < p.vectors μ + p.forward := by
    rcases hc with hc | ⟨j, hj, rfl⟩
    · simp only [Prog.vectors]
      omega
    · simp only [Prog.gStage, hj, ite_true, Prog.vectors]
      omega
  simp only [p.trained_own hU hc' (Prog.plain_isG hg hc'), coord_update_ne ξ (ht c hc) x]

/-- A readout row's coordinate is free of the hidden columns and forward G-vars. -/
theorem Prog.fwdFree_ro {s r : ℕ} {t : Fin s} (hr : r < μ.dOut) (ht : (t : ℕ) = p.vecs.length + r) : p.FwdFree μ t := by
  intro c hc hct
  subst hct
  rcases hc with hc | ⟨j, hj, hjt⟩
  · omega
  · simp only [Prog.gStage, hj, ite_true] at hjt
    omega

/-- Readout-hidden key disjointness: step-0 forward inputs and the readout omit every readout row's coordinate. -/
theorem Prog.ro_omits (hg : p.Good) (hU : p.unshared = true) {s r : ℕ} (hr : r < μ.dOut)
    (hrs : p.vecs.length + r < s) :
    (∀ k i, k < p.forward → p.instrs[k]? = some i →
      Omits ⟨p.vecs.length + r, hrs⟩ (p.evT μ s (p.lower μ.dOut i.input))) ∧
      Omits ⟨p.vecs.length + r, hrs⟩ (p.evT μ s (p.lower μ.dOut p.readout)) := by
  have ht : p.FwdFree μ (⟨p.vecs.length + r, hrs⟩ : Fin s) := Prog.fwdFree_ro hr rfl
  exact ⟨fun k i hk hi => p.fwd0_omits hg hU ((p.fwd_input hg hk hi).mono hk.le le_rfl id) ht,
    p.fwd0_omits hg hU hg.readout ht⟩

/-! ### Step 0: no atom at the kink -/

/-- A Gaussian pre-activation read at step 0 at a later stage of the trained tape is a nonzero linear form. -/
theorem Prog.lin0 (hg : p.Good) (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {s : ℕ} (hs : (p.denote p.zeroVec μ).K ≤ s) {x : Expr}
    (hx : x.gauss p.params.length p.vecs.length p.forward = true) (h0 : x.ZFree p.zeroVec) :
    ∃ w : Fin s → ℝ, (∃ k, w k ≠ 0) ∧ ∀ (ξ : Fin s → ℝ) (m : ℕ → ℝ) (r : ℕ),
      (p.lower μ.dOut x).eval μ (coord ((p.trained μ).row s ξ)) m r = ∑ k, w k * ξ k := by
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
    p.tape_length (z := p.zeroVec) μ.dOut (Prog.unshared_forward hU)
  have hF := Prog.unshared_forward hU
  refine Prog.lin hκ le_rfl (fun j hj => ?_) ?_ (Prog.pivot_pos hU hG hκ) _
    (fun ξ c hc ha => p.trained_own hU hc ha ξ) (hg.gaussAt le_rfl hx) h0
  · simp only [Prog.gStage, hj, ite_true]
    omega
  · omega

/-- For `Prog.TrainNoKink`: a Gaussian pre-activation read at step 0 at a later stage has no atom at the kink. -/
theorem Prog.pre0_noAtom (hg : p.Good) (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {s : ℕ} (hs : (p.denote p.zeroVec μ).K ≤ s) {x : Expr} (hx : x.gauss p.params.length p.vecs.length p.forward = true)
    (h0 : x.ZFree p.zeroVec) : stdPi s {ξ | p.evT μ s (p.lower μ.dOut x) ξ = 0} = 0 := by
  obtain ⟨w, hw, hev⟩ := p.lin0 hg hU hG hκ hs hx h0
  refine measure_mono_null (fun ξ hξ => ?_) ((lin_null_iff hw (measurableSet_singleton 0)).2 Real.volume_singleton)
  show ∑ i, w i * ξ i = 0
  rw [← hev ξ (coord fun c : Fin s => pg ((p.trained μ).star s) 4 c c) 0]
  exact hξ

/-- For `Prog.GateOpen`: every kernel's gate at a Gaussian pre-activation read at step 0 at a later stage is open. -/
theorem Prog.pre0_gate (hg : p.Good) (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {s : ℕ} (hs : (p.denote p.zeroVec μ).K ≤ s) {x : Expr} (hx : x.gauss p.params.length p.vecs.length p.forward = true)
    (h0 : x.ZFree p.zeroVec) (f : Kernel) : 0 < stdPi s {ξ | f.vjp 1 (p.evT μ s (p.lower μ.dOut x) ξ) ≠ 0} := by
  obtain ⟨w, hw, hev⟩ := p.lin0 hg hU hG hκ hs hx h0
  refine lt_of_lt_of_le (stdPi_lin_gate_pos hw f) (measure_mono fun ξ hξ => ?_)
  show f.vjp 1 ((p.lower μ.dOut x).eval μ (coord ((p.trained μ).row s ξ))
    (coord fun c : Fin s => pg ((p.trained μ).star s) 4 c c) 0) ≠ 0
  rw [hev]
  exact hξ

/-- `Prog.TrainNoKink`'s row clause at step 0 (T = 2): under `Prog.kinkFree` no row read at step 0 hits a kink. -/
theorem Prog.train0_noKink (hU : p.unshared = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (hK : p.atInit.kinkFree = true) {r : Row} (hr : r ∈ p.rows) :
    ∀ᵐ ξ ∂(stdPi (p.trained μ).K), ¬ (p.exprAt μ.dOut 2 0 r.expr).Kinked μ
      (coord ((p.trained μ).row (p.trained μ).K ξ))
      (coord fun b : Fin ((p.trained μ).K + 1) => (p.trained μ).mstar b) 0 := by
  obtain ⟨hG, -, -, hrows⟩ := Prog.kinkFree_iff.1 hK
  rw [Prog.exprAt_zero]
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
    p.tape_length (z := p.zeroVec) μ.dOut (Prog.unshared_forward hU)
  have hpre : (p.denote p.zeroVec μ).K ≤ (p.trained μ).K := (p.train_prefix 2).1
  have hf := Prog.unshared_forward hU
  refine (Prog.ae_not_kinked hU hG hκ le_rfl (fun j hj => ?_) (by omega)
    (fun ξ => coord ((p.trained μ).row (p.trained μ).K ξ)) (fun ξ c hc ha => p.trained_own hU hc ha ξ)
    (hrows _ (List.mem_map_of_mem hr)) (Expr.zfree_init _ _) _ 0).mono fun ξ h =>
      Prog.not_kinked_init μ.dOut (fun i hi => p.trained_zero hU hi ξ) _ h
  simp only [Prog.gStage, hj, ite_true]
  omega

/-! ### A zero step-1 forward pivot repeats the init use -/

/-- For `Prog.TrainNoKink`/`Prog.GateOpen`: a zero step-1 forward pivot with the step-1 pre-activation equal to the
    init one or leading on a positive cell in a `FwdFree` coordinate forces equality, and step-1 G-var = init G-var. -/
theorem Prog.fwd1_repeat (h : p.Env μ) {j : ℕ} {i : Instr} (hj : j < p.forward)
    (hi : p.instrs[j]? = some i) (hk0 : (p.trained μ).pivotStar (p.gS μ.dOut 2 1 j) = 0)
    (hD : p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) =ᵐ[stdPi (p.gS μ.dOut 2 1 j)]
        p.evT μ _ (p.lower μ.dOut i.input.preArg) ∨
      ∃ (t : Fin (p.gS μ.dOut 2 1 j)) (C : Set (Fin (p.gS μ.dOut 2 1 j) → ℝ)), MeasurableSet C ∧
        0 < stdPi _ C ∧ p.FwdFree μ t ∧ CellLead t C (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg))) :
    p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) =ᵐ[stdPi (p.gS μ.dOut 2 1 j)]
        p.evT μ _ (p.lower μ.dOut i.input.preArg) ∧
      ∀ ξ, coord ((p.trained μ).row (p.trained μ).K ξ) (p.gS μ.dOut 2 1 j) =
        coord ((p.trained μ).row (p.trained μ).K ξ) (p.gStage μ.dOut j) := by
  have hF := h.good.fwd
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hF
  have hgk : p.gStage μ.dOut j = p.vectors μ + j := by simp [Prog.gStage, Prog.vectors, hj]
  have hgK : p.gStage μ.dOut j < (p.denote p.zeroVec μ).K := by
    rw [hgk, hKl]
    simp only [Prog.vectors]
    omega
  have hKa : (p.denote p.zeroVec μ).K ≤ p.gS μ.dOut 2 1 j := by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _
  have haK := (List.getElem?_eq_some_iff.1 (p.train_gvar (z := p.zeroVec) μ h.good (T := 2) (t := 1) (by norm_num) hi)).1
  have hsc := p.fwd_scale h.good h.gaussFwd hj hi
  obtain ⟨hcls, hone⟩ := p.step1_cls (μ := μ) h.unshared h.good hi
  have hs : (p.trained μ).pivotStar (p.gStage μ.dOut j) ≠ 0 := by
    rw [(p.train_prefix 2).pivotStar hgK]
    have hzj : p.zeroVec (p.gStage μ.dOut j) = false := by
      rw [hgk]
      unfold Prog.vectors at *
      exact p.zeroVec_ge (by omega)
    exact (Prog.pivot_pos h.unshared h.gaussFwd h.kappa _ (by omega) (Prog.plain_isG h.good (by omega)) hzj).ne'
  have hφ := Tape.phiPB (t := p.train p.zeroVec μ.dOut 2) h.loss
  obtain ⟨c, -, hcs, hss, hae, hrow⟩ := zG_repeat hφ (hgK.trans_le hKa) haK le_rfl hcls hone hs hk0
  have hm : ∀ e, Measurable (p.evT μ (p.gS μ.dOut 2 1 j) e) := fun e =>
    (Term.pb_row (S := p.trained μ) h.loss hφ haK.le e _ 0).1
  have hrep : (fun ξ => i.input.preMap (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) ξ)) =ᵐ[stdPi _]
      fun ξ => c * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ) := hae.mono fun ξ hξ => by
    have hξ' : μ.κ i.scale * i.input.preMap (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) ξ) =
        c * (μ.κ i.scale * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ)) := by
      rw [← p.inp_self h.good hi, ← p.inp_init h.good hj hi]
      exact hξ
    refine mul_left_cancel₀ (h.kappa _ hsc) ?_
    rw [hξ']
    ring
  have h10 : p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) =ᵐ[stdPi (p.gS μ.dOut 2 1 j)]
      p.evT μ _ (p.lower μ.dOut i.input.preArg) := by
    rcases hD with hD | ⟨t, C, hC, hpos, ht, hl⟩
    · exact hD
    exfalso
    have hcont := i.input.preMap_cont
    obtain ⟨y, hy⟩ := hcont.2 (i.input.preMap 0)
    have hO := p.fwd0_omits h.good h.unshared ((p.fwd_input h.good hj hi).preArg.mono hj.le le_rfl id) ht
    have hQ : Omits t fun ξ => c * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ) := fun ξ x =>
      congrArg (fun z => c * i.input.preMap z) (hO ξ x)
    have hlt := cellLead_ne (hm _) hC hl hpos (measurable_const.mul (hcont.1.measurable.comp (hm _))) hQ hcont.1
      ⟨y, 0, hy⟩
    exact hlt.ne' (measure_mono_null Set.inter_subset_right (ae_iff.1 hrep))
  refine ⟨h10, fun ξ => ?_⟩
  have hks : gramG (p.trained μ).mat (p.trained μ).tr (p.trained μ).σ (p.trained μ).φ (p.gS μ.dOut 2 1 j)
      ((p.trained μ).star (p.gS μ.dOut 2 1 j)) (p.gS μ.dOut 2 1 j) (p.gStage μ.dOut j) =
      gramG (p.trained μ).mat (p.trained μ).tr (p.trained μ).σ (p.trained μ).φ (p.gS μ.dOut 2 1 j)
        ((p.trained μ).star (p.gS μ.dOut 2 1 j)) (p.gStage μ.dOut j) (p.gStage μ.dOut j) := by
    refine integral_congr_ae ?_
    filter_upwards [h10] with ξ hξ
    show inpM _ _ _ _ _ ((p.trained μ).row _ ξ) * inpM _ _ _ _ _ ((p.trained μ).row _ ξ) =
      inpM _ _ _ _ _ ((p.trained μ).row _ ξ) * inpM _ _ _ _ _ ((p.trained μ).row _ ξ)
    rw [p.inp_self h.good hi, p.inp_init h.good hj hi, hξ]
  have hc1 : c = 1 := mul_right_cancel₀ hss ((hcs.trans hks).trans (one_mul _).symm)
  have h1 : p.gS μ.dOut 2 1 j < (p.trained μ).K := haK
  have h0 : p.gStage μ.dOut j < (p.trained μ).K := (hgK.trans_le hKa).trans haK
  simp only [coord, h1, h0, dite_true]
  have e := hrow ξ
  rw [hc1, one_mul] at e
  exact e

/-! ### Step 1: open gates -/

/-- `Prog.GateOpen` for every kernel (relu, silu): each step-1 backward VJP's gate reads a fresh pre-activation
    (`Prog.gateFresh`), affine in a row coordinate with slope nonzero with positive probability. -/
theorem Prog.gateOpen (h : p.Env μ) (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) (hgf : p.gateFresh = true) :
    p.GateOpen μ := by
  intro j i f dy x hj hi he
  have hgj := List.all_eq_true.1 hgf j (List.mem_range.2 (List.getElem?_eq_some_iff.1 hi).1)
  simp only [hi, Option.map_some, he, hj, decide_true, Bool.not_true, Bool.false_or] at hgj
  have hKa : (p.denote p.zeroVec μ).K ≤ p.gS μ.dOut 2 1 j := by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _
  have haK := (List.getElem?_eq_some_iff.1 (p.train_gvar (z := p.zeroVec) μ h.good (T := 2) (t := 1) (by norm_num) hi)).1
  have hab : ∀ k < p.forward, p.gS μ.dOut 2 1 k < p.gS μ.dOut 2 1 j := fun k hk => by
    simp only [Prog.gS_one, Prog.islot, hk, not_lt.2 hj, ite_true, ite_false]
    omega
  obtain ⟨t, -, sl, haff, hA, -⟩ :=
    p.pre1_lead (x := .act f x) h le_rfl hgj (p.rateOk_of_sign h.kappa hη _ _)
    hKa haK.le hab fun k hk => p.fwd1_pivot h hfr (p.rateNondeg_of_sign h.kappa hη) k hk
  obtain ⟨U, hU, h1, hne⟩ := Kernel.gate_open f
  exact lt_of_lt_of_le (pos_iff_ne_zero.2 (stdPi_aff_mem_pos t (p.evT_meas h haK.le _) haff hA hU h1))
    (measure_mono fun ξ hξ => hne _ hξ)

/-- `Prog.gateFresh`'s planted refusal: a relu gate on a column with no gradient row (no `Prog.vecGrad`) is not fresh. -/
theorem Prog.gateFresh_refuses :
    ({ vecs := ["v"], params := ["v"], forward := 1,
       instrs := [{ mat := 0, tr := false, scale := 0, input := .act .relu (.mul (.c 0) (.v 0)) },
         { mat := 0, tr := true, scale := 0, input := .vjp .relu .seed (.mul (.c 0) (.v 0)) }] } : Prog).gateFresh =
      false := by
  rfl

end TensorEngine.Core.Netsor
