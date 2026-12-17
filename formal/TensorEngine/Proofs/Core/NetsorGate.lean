/- Toward `Prog.GateOpen` and `Prog.TrainNoKink` at T = 2 (P488 after its referee, must-fixes 1 and 3):
   * `Prog.fwd0_omits`, `Prog.ro_omits`: a step-0 forward term read at a later stage omits, by its support, every
     coordinate that is no hidden column's and no forward G-var's (`Prog.FwdFree`): the readout rows and the step-0
     backward innovations, so readout keys are disjoint from hidden ones;
   * `Prog.pre0_noAtom`, `Prog.pre0_gate`, `Prog.train0_noKink`: a Gaussian pre-activation (a rooted one,
     `Expr.rooted_gauss`) read at step 0 at a later stage has no atom at the kink, every VJP gate at it is open, and no
     row reads a kink at step 0 at the trained horizon;
   * `Prog.fwd1_repeat` (Lemma 5): a zero step-1 forward pivot forces the step-1 pre-activation to repeat the init one
     a.e., and the step-1 G-var to equal the init G-var (`zG_repeat` with `c = 1`). -/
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

/-- **Support-based omission** (P488 referee, must-fix 1). A seed-free forward row read at step 0 at a later stage's
    limit row of the trained tape omits every coordinate free of the hidden columns and forward G-vars: the leaves it
    reads are their pivots times their own coordinates (`Prog.trained_own`). -/
theorem Prog.fwd0_omits (hU : p.unshared = true) {s : ℕ} (hs : (p.denote μ).K ≤ s) {e : Expr}
    (he : e.Below p.forward p.vecs.length false) {t : Fin s} (ht : p.FwdFree μ t) :
    Omits t (p.evT μ s (p.lower μ.dOut e)) := by
  refine p.lower_omits (fun ξ => coord ((p.trained μ).row s ξ)) _ 0 t (fun c hc ξ x => ?_) e he
  have hc' : c < p.vectors μ + p.forward := by
    rcases hc with hc | ⟨j, hj, rfl⟩
    · simp only [Prog.vectors]
      omega
    · simp only [Prog.gStage, hj, ite_true, Prog.vectors]
      omega
  simp only [p.trained_own hU hs hc', coord_update_ne ξ (ht c hc) x]

/-- The readout rows' coordinates, and every coordinate from the readout moments on (the step-0 backward innovations
    and the step-1 stages), are free of the hidden columns and forward G-vars. -/
theorem Prog.fwdFree_of {s : ℕ} {t : Fin s}
    (ht : (∃ r < μ.dOut, (t : ℕ) = p.vecs.length + r) ∨ p.vectors μ + p.forward ≤ t) : p.FwdFree μ t := by
  intro c hc hct
  subst hct
  rcases hc with hc | ⟨j, hj, hjt⟩
  · rcases ht with ⟨r, -, ht⟩ | ht
    · omega
    · simp only [Prog.vectors] at ht
      omega
  · simp only [Prog.gStage, hj, ite_true] at hjt
    rcases ht with ⟨r, hr, ht⟩ | ht
    · omega
    · simp only [Prog.vectors] at ht
      omega

/-- **Readout keys are disjoint from the hidden ones.** In a compiled program (`Good`) forward instructions and the
    readout read readout rows only through `.seed`, which forward rows exclude, and hidden columns sit below
    `vecs.length` (each `vec` a fresh index): read at step 0 at a later stage, they omit every readout row's
    coordinate. Verifies the compiler invariant P488 assumes. -/
theorem Prog.ro_omits (hg : p.Good) (hU : p.unshared = true) {s : ℕ} (hs : (p.denote μ).K ≤ s) {r : ℕ}
    (hr : r < μ.dOut) (hrs : p.vecs.length + r < s) :
    (∀ k i, k < p.forward → p.instrs[k]? = some i →
      Omits ⟨p.vecs.length + r, hrs⟩ (p.evT μ s (p.lower μ.dOut i.input))) ∧
      Omits ⟨p.vecs.length + r, hrs⟩ (p.evT μ s (p.lower μ.dOut p.readout)) := by
  have ht : p.FwdFree μ (⟨p.vecs.length + r, hrs⟩ : Fin s) := Prog.fwdFree_of (Or.inl ⟨r, hr, rfl⟩)
  exact ⟨fun k i hk hi => p.fwd0_omits hU hs ((p.fwd_input hg hk hi).mono hk.le le_rfl id) ht,
    p.fwd0_omits hU hs hg.readout ht⟩

/-! ### Step 0: no atom at the kink -/

/-- A rooted pre-activation is a Gaussian one. -/
theorem Expr.rooted_gauss {np nv b : ℕ} {e : Expr} (h : e.rooted np nv b = true) : e.gauss np nv b = true := by
  unfold Expr.rooted at h
  unfold Expr.gauss
  split at h
  · rename_i l hl
    rw [hl]
    simp only [Bool.and_eq_true] at h
    exact h.1
  · exact absurd h Bool.false_ne_true

/-- A Gaussian pre-activation read at step 0 at a later stage's limit row of the trained tape is a nonzero linear form
    of the row. -/
theorem Prog.lin0 (h : p.Env μ) {s : ℕ} (hs : (p.denote μ).K ≤ s) {x : Expr}
    (hx : x.gauss p.params.length p.vecs.length p.forward = true) :
    ∃ w : Fin s → ℝ, (∃ k, w k ≠ 0) ∧ ∀ (ξ : Fin s → ℝ) (m : ℕ → ℝ) (r : ℕ),
      (p.lower μ.dOut x).eval μ (coord ((p.trained μ).row s ξ)) m r = ∑ k, w k * ξ k := by
  have hF := h.good.fwd
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hF
  have hg : ∀ j < p.forward, p.gStage μ.dOut j = p.vectors μ + j := fun j hj => by
    simp [Prog.gStage, Prog.vectors, hj]
  have hpos := Prog.pivot_pos (μ := μ) h.unshared h.gaussFwd h.kappa
  refine Prog.gauss_lin μ.dOut hx (p.denote μ).pivotStar h.kappa (fun j hj => ⟨?_, (hpos _ ?_).ne'⟩)
    (fun i hi => ⟨?_, (hpos i ?_).ne'⟩) (fun j hj j' hj' e => ?_) (fun j hj i hi => ?_)
    (fun ξ c => coord ((p.trained μ).row s ξ) c) (fun ξ c hc => p.trained_own h.unshared hs ?_ ξ)
  · rw [hg j hj]
    simp only [Prog.vectors]
    omega
  · rw [hg j hj]
    omega
  · omega
  · simp only [Prog.vectors]
    omega
  · rw [hg j hj, hg j' hj'] at e
    omega
  · rw [hg j hj]
    simp only [Prog.vectors]
    omega
  · rcases hc with hc | ⟨j, hj, rfl⟩
    · simp only [Prog.vectors]
      omega
    · rw [hg j hj]
      omega

/-- **No atom at the kink at step 0** (P488 (13)–(15)): a Gaussian pre-activation, rooted ones included, read at step 0
    at a later stage's limit row of the trained tape is zero with probability 0. Verifies the init half of
    `Prog.TrainNoKink`'s premise for pre-activations the trained tape rereads. -/
theorem Prog.pre0_noAtom (h : p.Env μ) {s : ℕ} (hs : (p.denote μ).K ≤ s) {x : Expr}
    (hx : x.gauss p.params.length p.vecs.length p.forward = true) :
    stdPi s {ξ | p.evT μ s (p.lower μ.dOut x) ξ = 0} = 0 := by
  obtain ⟨w, hw, hev⟩ := p.lin0 h hs hx
  refine measure_mono_null (fun ξ hξ => ?_) ((lin_null_iff hw (measurableSet_singleton 0)).2 Real.volume_singleton)
  show ∑ i, w i * ξ i = 0
  rw [← hev ξ (coord fun c : Fin s => pg ((p.trained μ).star s) 4 c c) 0]
  exact hξ

/-- **The VJP gates are open at step 0**: at a Gaussian pre-activation, rooted ones included, read at step 0 at a later
    stage's limit row of the trained tape, every kernel's derivative is nonzero with positive probability (the step-0
    counterpart of `Prog.GateOpen`). -/
theorem Prog.pre0_gate (h : p.Env μ) {s : ℕ} (hs : (p.denote μ).K ≤ s) {x : Expr}
    (hx : x.gauss p.params.length p.vecs.length p.forward = true) (f : Kernel) :
    0 < stdPi s {ξ | f.vjp 1 (p.evT μ s (p.lower μ.dOut x) ξ) ≠ 0} := by
  obtain ⟨w, hw, hev⟩ := p.lin0 h hs hx
  obtain ⟨U, hU, h1, hne⟩ := Kernel.gate_open f
  refine lt_of_lt_of_le (stdPi_lin_mem_pos hw hU h1) (measure_mono fun ξ hξ => ?_)
  show f.vjp 1 ((p.lower μ.dOut x).eval μ (coord ((p.trained μ).row s ξ))
    (coord fun c : Fin s => pg ((p.trained μ).star s) 4 c c) 0) ≠ 0
  rw [hev]
  exact hne _ hξ

/-- **The step-0 half of `Prog.TrainNoKink`'s row clause** (T = 2): when every relu VJP reads a Gaussian
    pre-activation (`Prog.kinkFree`), no compiled row read at step 0 at the trained tape's horizon hits a kink. -/
theorem Prog.train0_noKink (h : p.Env μ) (hK : p.kinkFree = true) {r : Row} (hr : r ∈ p.rows) :
    ∀ᵐ ξ ∂(stdPi (p.trained μ).K), ¬ (p.exprAt μ.dOut 2 0 r.expr).Kinked μ
      (coord ((p.trained μ).row (p.trained μ).K ξ))
      (coord fun b : Fin ((p.trained μ).K + 1) => (p.trained μ).mstar b) 0 := by
  simp only [Prog.kinkFree, Bool.and_eq_true, List.all_eq_true] at hK
  rw [Prog.exprAt_zero]
  refine Prog.ae_not_kinked_expr μ.dOut _ _ 0 (fun x hx => ?_) r.expr (hK.2 r hr)
  obtain ⟨w, hw, hev⟩ := p.lin0 h (p.train_prefix 2).1 hx
  exact ⟨w, hw, fun ξ => hev ξ _ 0⟩

/-! ### Lemma 5: a zero step-1 forward pivot repeats the init input -/

/-- **Lemma 5 (P488): a zero step-1 forward pivot repeats the init use** (T = 2). Let `H₁`, `H₀` be forward instruction
    `j`'s step-1 and init pre-activations at its step-1 stage's limit row. If its step-1 limit pivot is zero and `H₁`
    satisfies P488's dichotomy (25) (`H₁ = H₀` a.e., or `H₁` leads on a positive-mass cell in a coordinate free of the
    hidden columns and forward G-vars, which `H₀` then omits: `Prog.fwd0_omits`), then `H₁ = H₀` a.e. and its step-1
    G-var equals its init G-var in the trained tape's final row (`zG_repeat` with `c = 1`). The zero-pivot branch of
    the forward induction behind `Prog.TrainNoKink` and `Prog.GateOpen`; `hone` comes from `unshared`
    (`Prog.step1_cls`), the init pivot from `Prog.pivot_pos` through `Prog.train_prefix`. `hφ` is the trained tape's
    growth premise (the induction needs it at the stage's own horizon). -/
theorem Prog.fwd1_repeat (h : p.Env μ)
    (hφ : PhiPB (p.trained μ).mat (p.trained μ).tr (p.trained μ).σ (p.trained μ).φ (p.trained μ).ψ (p.trained μ).K)
    {j : ℕ} {i : Instr} (hj : j < p.forward) (hi : p.instrs[j]? = some i)
    (hk0 : (p.trained μ).pivotStar (p.gS μ.dOut 2 1 j) = 0)
    (hD : p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) =ᵐ[stdPi (p.gS μ.dOut 2 1 j)]
        p.evT μ _ (p.lower μ.dOut i.input.preArg) ∨
      ∃ (t : Fin (p.gS μ.dOut 2 1 j)) (C : Set (Fin (p.gS μ.dOut 2 1 j) → ℝ)), MeasurableSet C ∧
        0 < stdPi _ C ∧ p.FwdFree μ t ∧ CellLead t C (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg))) :
    p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) =ᵐ[stdPi (p.gS μ.dOut 2 1 j)]
        p.evT μ _ (p.lower μ.dOut i.input.preArg) ∧
      ∀ ξ, coord ((p.trained μ).row (p.trained μ).K ξ) (p.gS μ.dOut 2 1 j) =
        coord ((p.trained μ).row (p.trained μ).K ξ) (p.gStage μ.dOut j) := by
  have hF := h.good.fwd
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hF
  have hgk : p.gStage μ.dOut j = p.vectors μ + j := by simp [Prog.gStage, Prog.vectors, hj]
  have hgK : p.gStage μ.dOut j < (p.denote μ).K := by
    rw [hgk, hKl]
    simp only [Prog.vectors]
    omega
  have hKa : (p.denote μ).K ≤ p.gS μ.dOut 2 1 j := by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _
  have haK := (List.getElem?_eq_some_iff.1 (p.train_gvar μ h.good (T := 2) (t := 1) (by norm_num) hi)).1
  obtain ⟨hsc, -⟩ := p.pre_leaves h.gaussFwd hj hi
  obtain ⟨hcls, hone⟩ := p.step1_cls (μ := μ) h.unshared h.good hi
  have hs : (p.trained μ).pivotStar (p.gStage μ.dOut j) ≠ 0 := by
    rw [(p.train_prefix 2).pivotStar hgK]
    exact (Prog.pivot_pos h.unshared h.gaussFwd h.kappa _ (by omega)).ne'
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
    have hO := p.fwd0_omits h.unshared hKa ((p.fwd_input h.good hj hi).preArg.mono hj.le le_rfl id) ht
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

end TensorEngine.Core.Netsor
