/- Non-vacuity of the step obligations of `Kinds/StepShapeMore.lean` on the Gaussian witness space: each kind's op
   over a growing size, its input Gaussian at init and changed by an independent Gaussian of exponent width^(-1/2)
   (`gaussStep`, order 2, exact), with no moment missing and the step certificate computed (the change at
   width^(-1/2), two-sided where the kind's constants give a lower bound). -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Kinds.StepShapeMore

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

/-- The witness input's step certificate: order 2, `E Z² = 1`. -/
abbrev gaussIn (b : Bool) : StepCert := gaussStepCert 2 1 b

theorem gaussIn_conc (asm : String → Prop) (k : ℕ) {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) (b : Bool) :
    StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep k d b) (.ok (gaussIn b)) :=
  gaussStep_conc asm k hd two_pos gaussian_abs_sq one_pos b

theorem gaussStep_changeMeas (j k : ℕ) (d : ℝ → ℕ) (b : Bool) : Pre.ChangeMeas [(j, gaussStep k d b)] :=
  fun x hx N => by
    rcases List.mem_singleton.mp hx with rfl
    cases b
    · simp only [gaussStep, Bool.false_eq_true, ↓reduceIte, add_zero, sub_self]
      exact measurable_const
    · simp only [gaussStep, ↓reduceIte, add_sub_cancel_left]
      exact measurable_gaussRow _ _ N

variable (asm : String → Prop) (d : UpdateDecl) (U : Update WΩ)

/-! ### expand -/

/-- `expandWitness` at step t (the same copies). -/
noncomputable def expandWNode : StepNode WΩ :=
  { expandWitness with execT := fun _ => expandWitness.exec, order := 2, needs := 2, κΔ := Pre.passκΔ }

/-- **`Pre.expandStep` is satisfiable**: two copies of each of `⌈N⌉` Gaussian entries changed at width^(-1/2), the
    change certified two-sided `(1, 1)` at width^(-1/2). -/
theorem expand_step_witness :
    Pre.expandStep wA (fun _ => 1) asm witnessSrc d expandWNode gaussianEntries U [(0, gaussStep 0 wdim true)]
        (fun N => ⌈N⌉₊ * 2) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      expandWNode.missing d [gaussIn true] = none ∧
      ∃ c, expandWNode.certify d [gaussIn true] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 1 ∧ c.2.lo = some 1 := by
  refine ⟨⟨0, _, rfl, ⟨_, _, fun _ => 2, fun _ => finProdFinEquiv.symm, rfl, rfl, rfl, fun _ => two_pos, rfl, rfl,
    rfl⟩, rfl, rfl, rfl, two_pos⟩, gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, expandWNode, expandWitness], ?_⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := expandWNode) (d := d) (cs := [gaussIn true])
    (k := (1, some 1, 1)) (f := Exp.one) (ch := gaussCh) rfl rfl (by decide +kernel)
  exact ⟨c, hc, hch, hhi, hlo.trans (by simp [StepNode.twoSided, StepNode.live, gaussStepCert, DCert.changed,
    expandWNode, expandWitness])⟩

/-! ### zero -/

/-- The zero op at step t. -/
def zeroWNode : StepNode WΩ :=
  { op := ⟨{ kind := "zero" }, [0], none, {}⟩, exec := fun _ _ _ _ => 0, κ := Pre.zeroκ, law := Pre.zeroLaw,
    execT := fun _ _ _ _ _ => 0, order := 2, needs := 2, κΔ := Pre.zeroκΔ }

/-- **`Pre.zeroStep` is satisfiable** on `⌈N⌉` Gaussian entries changed at width^(-1/2): the output's change is
    certified with no channel (the zero tensor does not change), upper 0. -/
theorem zero_step_witness :
    Pre.zeroStep wA (fun _ => 1) asm witnessSrc d zeroWNode gaussianEntries U [(0, gaussStep 0 wdim true)] wdim ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      zeroWNode.missing d [gaussIn true] = none ∧
      ∃ c, zeroWNode.certify d [gaussIn true] = some c ∧ c.2.chans = (none, none, none, none) ∧ c.2.hi = 0 := by
  refine ⟨⟨0, _, rfl, ⟨_, _, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩,
    gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, zeroWNode], ?_⟩
  obtain ⟨c, hc, hch, hhi, -⟩ := StepNode.certify_of (n := zeroWNode) (d := d) (cs := [gaussIn true])
    (k := (0, none, 0)) (f := Exp.one) (ch := (none, none, none, none)) rfl rfl (by decide +kernel)
  exact ⟨c, hc, hch, hhi⟩

/-! ### spatial_transform -/

/-- `⌈N⌉` copies of the input's entries, then `⌈N⌉` pad entries. -/
noncomputable def spatialσ (N : ℝ) : Fin (⌈N⌉₊ + ⌈N⌉₊) → Fin (⌈N⌉₊ + 1) := Fin.addCases (Fin.castAdd 1) fun _ => Fin.last _

/-- Each input entry is copied once. -/
theorem spatialσ_card (N : ℝ) (j : Fin ⌈N⌉₊) :
    (Finset.univ.filter fun i => spatialσ N i = Fin.castAdd 1 j).card = 1 := by
  refine Finset.card_eq_one.mpr ⟨Fin.castAdd _ j, Finset.ext fun i => ?_⟩
  refine Fin.addCases (fun a => by simp [spatialσ, Fin.ext_iff]) (fun b => ?_) i
  simp only [spatialσ, Fin.addCases_right, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton,
    Fin.ext_iff, Fin.val_castAdd, Fin.val_last, Fin.val_natAdd]
  constructor <;> intro h <;> omega

/-- `spatial_transform` inserting the constant 1: `⌈N⌉` copies and `⌈N⌉` pads (`π = 1/2`), the same at step t. -/
noncomputable def spatialWNode : StepNode WΩ :=
  let ex : ℝ → WΩ → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs i => if h : i < ⌈N⌉₊ + ⌈N⌉₊ then
    Ops.reindex (spatialσ N) (Ops.concat2 (fun t : Fin ⌈N⌉₊ => (xs.headD fun _ => 0) t) fun _ : Fin 1 => 1) ⟨i, h⟩
    else 0
  { op := ⟨{ kind := "spatial_transform", insertsConstant := true }, [0], none, {}⟩, exec := ex,
    κ := Pre.spatialκ (1 / 2) (1 / 2) 1 true, law := Pre.spatialLaw (1 / 2) 1, execT := fun _ => ex, order := 2,
    needs := 2, κΔ := Pre.spatialκΔ (1 / 2) }

/-- **`Pre.spatialStep` is satisfiable with the lower constant firing**: `⌈N⌉` Gaussian entries changed at
    width^(-1/2) next to `⌈N⌉` pads, the change certified two-sided `(1, 1/2)` at width^(-1/2). -/
theorem spatial_step_witness :
    Pre.spatialStep (1 / 2) (1 / 2) 1 wA (fun _ => 1) asm witnessSrc d spatialWNode gaussianEntries U
        [(0, gaussStep 0 wdim true)] (fun N => ⌈N⌉₊ + ⌈N⌉₊) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      spatialWNode.missing d [gaussIn true] = none ∧
      ∃ c, spatialWNode.certify d [gaussIn true] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 1 ∧
        c.2.lo = some (1 / 2) := by
  refine ⟨⟨0, _, rfl, ⟨_, _, spatialσ, fun _ => 1, rfl, rfl, rfl, fun N j => spatialσ_card N j, rfl, rfl, rfl,
    inferInstance, by norm_num, le_rfl, by norm_num, fun _ => ⟨one_ne_zero, by norm_num⟩, (fun h => by cases h),
    fun N hN => ⟨Nat.add_pos_left (wdim_pos hN) _, by push_cast; linarith, by push_cast; linarith⟩⟩,
    rfl, rfl, rfl, two_pos⟩, gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, spatialWNode], ?_⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := spatialWNode) (d := d) (cs := [gaussIn true])
    (k := (1, some ((1 - 1 / 2) * 1), 1)) (f := Exp.one) (ch := gaussCh) rfl rfl (by decide +kernel)
  exact ⟨c, hc, hch, hhi, hlo.trans (by norm_num [StepNode.twoSided, StepNode.live, gaussStepCert, DCert.changed,
    spatialWNode])⟩

/-! ### keymask -/

/-- `keymaskWitness` at step t (the same visible half). -/
noncomputable def keymaskWNode : StepNode WΩ :=
  { keymaskWitness with execT := fun _ => keymaskWitness.exec, order := 2, needs := 2, κΔ := Pre.keymaskκΔ 2 }

/-- **`Pre.keymaskStep` is satisfiable** with half of `2⌈N⌉` Gaussian scores masked, the scores changed at
    width^(-1/2): the change certified upper only, `a hi = 2`, at width^(-1/2). -/
theorem keymask_step_witness :
    Pre.keymaskStep 2 wA (fun _ => 1) asm witnessSrc d keymaskWNode gaussianEntries U
        [(0, gaussStep 0 (fun N => ⌈N⌉₊ + ⌈N⌉₊) true)] wdim ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 (fun N => ⌈N⌉₊ + ⌈N⌉₊) true)
        (.ok (gaussIn true)) ∧
      keymaskWNode.missing d [gaussIn true] = none ∧
      ∃ c, keymaskWNode.certify d [gaussIn true] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 2 := by
  refine ⟨⟨⟨0, _, rfl, ⟨_, _, fun N => Fin.castAdd ⌈N⌉₊, rfl, rfl, rfl, fun _ => Fin.castAdd_injective _ _,
    fun N hN => ⟨wdim_pos hN, by push_cast; linarith⟩, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩,
    gaussStep_changeMeas 0 0 _ true⟩, gaussIn_conc asm 0 (fun _ hN => Nat.add_pos_left (wdim_pos hN) _) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, keymaskWNode, keymaskWitness], ?_⟩
  obtain ⟨c, hc, hch, hhi, -⟩ := StepNode.certify_of (n := keymaskWNode) (d := d) (cs := [gaussIn true])
    (k := (2 * 1, none, 1)) (f := Exp.one) (ch := gaussCh) rfl rfl (by decide +kernel)
  exact ⟨c, hc, hch, hhi.trans (by norm_num)⟩

/-! ### rope -/

/-- `ropeWitness` at step t (the same positions). -/
noncomputable def ropeWNode : StepNode WΩ :=
  { ropeWitness with execT := fun _ => ropeWitness.exec, order := 2, needs := 2, κΔ := Pre.ropeκΔ }

/-- **`Pre.ropeStep` is satisfiable**: `⌈N⌉` Gaussian feature pairs rotated at positions `0, 1, …`, changed at
    width^(-1/2), the change certified two-sided `(1, 1)` at width^(-1/2). -/
theorem rope_step_witness :
    Pre.ropeStep wA (fun _ => 1) asm witnessSrc d ropeWNode gaussianEntries U
        [(0, gaussStep 0 (fun N => ⌈N⌉₊ * (1 + 1)) true)] (fun N => ⌈N⌉₊ * (1 + 1)) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 (fun N => ⌈N⌉₊ * (1 + 1)) true)
        (.ok (gaussIn true)) ∧
      ropeWNode.missing d [gaussIn true] = none ∧
      ∃ c, ropeWNode.certify d [gaussIn true] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 1 ∧ c.2.lo = some 1 := by
  refine ⟨⟨⟨0, _, rfl, ⟨_, fun N => ⌈N⌉₊, fun _ => 1, fun _ => finProdFinEquiv.symm, fun _ => 10000, fun _ p => p,
    rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, le_rfl, gaussStep_changeMeas 0 0 _ true⟩,
    gaussIn_conc asm 0 (fun _ hN => Nat.mul_pos (wdim_pos hN) two_pos) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, ropeWNode, ropeWitness], ?_⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := ropeWNode) (d := d) (cs := [gaussIn true])
    (k := ((2 : ℝ) ^ ((2 : ℝ) / 2 - 1) * 1, some ((2 : ℝ) ^ (1 - (2 : ℝ) / 2) * 1), 1)) (f := Exp.one)
    (ch := gaussCh) rfl (by simp [ropeWNode, Pre.ropeκΔ, gaussStepCert]) (by decide +kernel)
  exact ⟨c, hc, hch, hhi.trans (by norm_num), hlo.trans (by norm_num [StepNode.twoSided, StepNode.live,
    gaussStepCert, DCert.changed, ropeWNode, ropeWitness])⟩

/-! ### concat (two parts) -/

/-- A witness part: `⌈N⌉ ∈ [1, 2] N` entries of size width¹. -/
noncomputable def widthPart : CatPart := ⟨wdim, Mlp2.width 1, 1, 2⟩

theorem twoParts (N : ℝ) : 2 * ⌈N⌉₊ = (([widthPart, widthPart].map (·.d)).map (· N)).sum := by
  simp [widthPart, two_mul]

/-- Two-part concat of `⌈N⌉` entries each, the output in `[2, 4] N`, the same at step t. -/
noncomputable def concatWNode : StepNode WΩ :=
  let ex := catExec ([widthPart, widthPart].map (·.d)) (fun N => 2 * ⌈N⌉₊) fun N => Fin.cast (twoParts N)
  { op := ⟨{ kind := "concat", inputSizes := [Mlp2.width 1, Mlp2.width 1] }, [0, 1], none, {}⟩, exec := ex,
    κ := concatκ [widthPart, widthPart] (Mlp2.width 1) 2 4 1, law := fun _ => {}, execT := fun _ => ex, order := 2,
    needs := 2, κΔ := Pre.concatκΔ widthPart widthPart 2 4 1 }

/-- **`Pre.concatStep` is satisfiable with its lower branch firing**: `⌈N⌉` Gaussian entries changed at
    width^(-1/2) next to `⌈N⌉` unchanged independent ones, the change certified two-sided at width^(-1/2):
    `((C_a hi_a + C_b hi_b) / ct, c_a lo_a / Ct) = (2, 1/4)`. -/
theorem concat_step_witness :
    Pre.concatStep widthPart widthPart (Mlp2.width 1) 2 4 1 wA (fun _ => 1) asm witnessSrc d concatWNode
        gaussianEntries U [(0, gaussStep 0 wdim true), (1, gaussStep 2 wdim false)] (fun N => 2 * ⌈N⌉₊) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 2 wdim false) (.ok (gaussIn false)) ∧
      concatWNode.missing d [gaussIn true, gaussIn false] = none ∧
      ∃ c, concatWNode.certify d [gaussIn true, gaussIn false] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 2 ∧
        c.2.lo = some (1 / 4) := by
  refine ⟨⟨0, _, 1, _, rfl, ⟨fun N => Fin.cast (twoParts N), rfl, rfl, rfl, by rfl,
    fun N => (finCongr (twoParts N)).bijective, rfl, rfl, rfl, rfl, two_pos, by simp [widthPart], fun N hN _ => ?_⟩,
    .inl rfl, .inl rfl, rfl, rfl, rfl, two_pos⟩, gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true,
    gaussIn_conc asm 2 (fun _ hN => wdim_pos hN) false, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, concatWNode], ?_⟩
  · have h1 := Nat.le_ceil N
    have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
    have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
    simp only [hv, Real.rpow_one, widthPart, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq,
      Nat.cast_mul, Nat.cast_ofNat]
    refine ⟨Nat.mul_pos two_pos (wdim_pos hN), by linarith, by linarith, ⟨by linarith, by linarith⟩, by linarith,
      by linarith⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := concatWNode) (d := d) (cs := [gaussIn true, gaussIn false])
    (k := ((2 * max 1 0 + 2 * max 1 0) / 2, some (1 / 4 * 1), 1)) (f := Exp.one) (ch := gaussCh) rfl
    (by simp [concatWNode, Pre.concatκΔ, gaussStepCert, DCert.changed, widthPart]) (by decide +kernel)
  exact ⟨c, hc, hch, hhi.trans (by norm_num), hlo.trans (by norm_num [StepNode.twoSided, StepNode.live,
    gaussStepCert, DCert.changed, concatWNode])⟩

end TensorEngine.AbsInt
