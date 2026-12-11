/- Non-vacuity of the aligned step obligation on a random hidden input: `W_h1` declaring "aligned" updates on the
   unchanged graph input `x0 = relu(g)` (`g` iid N(0, 1) from the source `input`, disjoint from `W_h1`'s; its
   certificate's fourth moment and sources proved directly), with SGD's update shape `δ x0ᵀ` (`δ` Gaussian,
   independent), runs to a known, changed, two-sided Θ(1) value with every hypothesis of `absint_step_of_kinds`
   discharged: the lower bound holds with no almost-sure condition on `x0`. Also the Gaussian witness step input
   (`gaussStep`), whose change, when it changes, is an independent row of scale N^(-1/2), exact at any order, and a
   step node's certificate on known inputs (`StepNode.certify_of`). -/
import TensorEngine.Proofs.Core.MomentActs
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.StepWitness
import TensorEngine.Proofs.CLT.HomogeneousRelu
import TensorEngine.Proofs.Composition.Lemmas

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-- Functions of two distinct coordinates are independent: the expectation of their product factors. -/
theorem coord_pair {f g : ℝ → ℝ} {a b : ℕ × ℕ} (hab : a ≠ b) (hfm : Measurable f) (hgm : Measurable g)
    (hf : Integrable f (gaussianReal 0 1)) (hg : Integrable g (gaussianReal 0 1)) :
    Integrable (fun ω : WΩ => f (ω a) * g (ω b)) gaussianEntries ∧
      ∫ ω, f (ω a) * g (ω b) ∂gaussianEntries = (∫ z, f z ∂gaussianReal 0 1) * ∫ z, g z ∂gaussianReal 0 1 := by
  have hi : IndepFun (fun ω : WΩ => f (ω a)) (fun ω => g (ω b)) gaussianEntries :=
    (coord_iIndep.indepFun hab).comp hfm hgm
  obtain ⟨hfi, hfe⟩ := coord_comp a hfm hf
  obtain ⟨hgi, hge⟩ := coord_comp b hgm hg
  rw [← hfe, ← hge]
  exact ⟨hi.integrable_mul hfi hgi, hi.integral_mul_eq_mul_integral hfi.aestronglyMeasurable hgi.aestronglyMeasurable⟩

theorem integrable_abs_relu_pow (k : ℕ) : Integrable (fun z => |Ops.relu z| ^ k) (gaussianReal 0 1) :=
  (Limits.integrable_abs_pow_gaussian k 1).mono' (measurable_relu.abs.pow_const k).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact pow_le_pow_left₀ (abs_nonneg _) (abs_relu_le z) k)

/-- `E relu(Z)⁴ ≤ E Z⁴ = 3`. -/
theorem relu_four_le : ∫ z, |Ops.relu z| ^ 4 ∂gaussianReal 0 1 ≤ 3 :=
  gaussian_abs_pow_four ▸ integral_mono (integrable_abs_relu_pow 4) (Limits.integrable_abs_pow_gaussian 4 1)
    fun z => pow_le_pow_left₀ (abs_nonneg _) (abs_relu_le z) 4

theorem relu_sq_mean : ∫ z, |Ops.relu z| ^ 2 ∂gaussianReal 0 1 = 1 / 2 := by
  simp only [sq_abs, Core.Moment.relu_second, NNReal.coe_one, one_mul]

/-- The hidden input: `relu` of iid standard Gaussians `ω (2⌈N⌉ + l, 1)`, coordinates of the source `input`. -/
noncomputable def hidX (N : ℝ) (ω : WΩ) (l : ℕ) : ℝ := Ops.relu (ω (2 * ⌈N⌉₊ + l, 1))

theorem hidX_ms {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => ms (wdim N) (hidX N ω)) gaussianEntries ∧
      ems gaussianEntries wdim hidX N = 1 / 2 := by
  have h := avg_integral (wdim_pos hN) (v := 1 / 2) fun l =>
    let h := coord_comp (f := fun z => |Ops.relu z| ^ 2) (2 * ⌈N⌉₊ + l, 1) (measurable_relu.abs.pow_const 2)
      (integrable_abs_relu_pow 2)
    ⟨h.1, h.2.trans relu_sq_mean⟩
  simpa only [ms, ems, hidX, sq_abs] using h

/-- The hidden input's entry fourth moment: `E ms4(x0) = E relu(Z)⁴ = 3/2`. -/
theorem hidX_m4 {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => ms4 (wdim N) (hidX N ω)) gaussianEntries ∧
      ∫ ω, ms4 (wdim N) (hidX N ω) ∂gaussianEntries = 3 / 2 := by
  have hi : Integrable (fun z => Ops.relu z ^ 4) (gaussianReal 0 1) := by
    simpa only [abs_pow_four] using integrable_abs_relu_pow 4
  have h := avg_integral (wdim_pos hN) (v := 3 / 2) fun l =>
    let h := coord_comp (f := fun z => Ops.relu z ^ 4) (2 * ⌈N⌉₊ + l, 1) (measurable_relu.pow_const 4) hi
    ⟨h.1, h.2.trans (by simpa using CLT.gaussian_relu_fourth 1)⟩
  simpa only [ms4, hidX] using h

/-- The hidden input is a function of the source `input`. -/
theorem hidX_deps : DepsHold witnessSrc wdim hidX (some ["input"]) := fun N _ => by
  let _ : MeasurableSpace WΩ := ⨆ l ∈ ["input"], witnessSrc l N
  exact measurable_pi_iff.mpr fun l => measurable_relu.comp ((measurable_coordSigma (B := witnessBlocks "input" N)
    (q := (2 * ⌈N⌉₊ + l, 1)) (by simp [witnessBlocks])).mono
      (le_iSup₂ (f := fun l (_ : l ∈ ["input"]) => witnessSrc l N) "input" (by simp)) le_rfl)

/-- SGD's update shape `δ x0ᵀ` on `W_h1` at the hidden input: entry `i ⌈N⌉ + l` is `δ_i x0_l`,
    `δ_i = N^(-1) ω (⌈N⌉ + i, 0)` independent of `x0`. -/
noncomputable def hidUpdate : Update WΩ where
  size _ N := ⌈N⌉₊ * ⌈N⌉₊
  val _ N ω j := N ^ (-1 : ℝ) * ω (⌈N⌉₊ + j / ⌈N⌉₊, 0) * Ops.relu (ω (2 * ⌈N⌉₊ + j % ⌈N⌉₊, 1))

/-- The update's k-th entry moment: `N^(-k) E|Z|^k E relu(Z)^k`. -/
theorem hidUpdate_moment (k : ℕ) {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => (∑ j ∈ Finset.range (hidUpdate.size "W_h1" N), |hidUpdate.val "W_h1" N ω j| ^ k) /
      hidUpdate.size "W_h1" N) gaussianEntries ∧
    ∫ ω, (∑ j ∈ Finset.range (hidUpdate.size "W_h1" N), |hidUpdate.val "W_h1" N ω j| ^ k) /
      hidUpdate.size "W_h1" N ∂gaussianEntries =
        |N ^ (-1 : ℝ)| ^ k * ((∫ z, |z| ^ k ∂gaussianReal 0 1) * ∫ z, |Ops.relu z| ^ k ∂gaussianReal 0 1) :=
  avg_integral (Nat.mul_pos (wdim_pos hN) (wdim_pos hN)) fun j => by
    have hab : (⌈N⌉₊ + j / ⌈N⌉₊, 0) ≠ (2 * ⌈N⌉₊ + j % ⌈N⌉₊, 1) := by simp
    obtain ⟨hi, he⟩ := coord_pair (f := fun z => |z| ^ k) hab (continuous_abs.measurable.pow_const k)
      (measurable_relu.abs.pow_const k)
      (Limits.integrable_abs_pow_gaussian k 1) (integrable_abs_relu_pow k)
    have hv : ∀ ω : WΩ, |hidUpdate.val "W_h1" N ω j| ^ k =
        |N ^ (-1 : ℝ)| ^ k * (|ω (⌈N⌉₊ + j / ⌈N⌉₊, 0)| ^ k * |Ops.relu (ω (2 * ⌈N⌉₊ + j % ⌈N⌉₊, 1))| ^ k) :=
      fun ω => by simp only [hidUpdate, abs_mul, mul_pow, mul_assoc]
    simp only [hv, integral_const_mul]
    exact ⟨hi.const_mul _, by rw [he]⟩

/-- The hidden witness's declaration: `W_h1`'s fourth moment of exponent `width (-1)` with constant 12 (`≥ 3 · 3`). -/
noncomputable def hidDecl : UpdateDecl where
  moment p k := if p = "W_h1" ∧ k = 4 then some (Mlp2.width (-1), 12) else none
  cross _ _ := none

theorem hidUpdate_momentSat : hidDecl.MomentSat wA (fun _ => 1) gaussianEntries hidUpdate := by
  intro p k e C h N hN
  simp only [hidDecl] at h
  split_ifs at h with hp
  obtain ⟨rfl, rfl⟩ := hp
  obtain ⟨rfl, rfl⟩ := Option.some.inj h |> Prod.mk.inj
  obtain ⟨hi, he⟩ := hidUpdate_moment 4 hN
  refine ⟨hi, he.trans_le ?_⟩
  have hNp : 0 < N := by linarith
  have hk : |N ^ (-1 : ℝ)| ^ 4 = N ^ (((4 : ℕ) : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1))) := by
    rw [abs_of_pos (Real.rpow_pos_of_pos hNp _), ← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
    push_cast
    ring_nf
  rw [gaussian_abs_pow_four, hk, mul_comm (12 : ℝ)]
  have := relu_four_le
  have hp : 0 < N ^ (((4 : ℕ) : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1))) := Real.rpow_pos_of_pos hNp _
  nlinarith

/-- The hidden witness's constants: fan-in within `[1, 2] N`, `kf²` exact, `E ms U = N^(-2)/2`,
    `E ms δ E ms x0 = N^(-2)/2`, from `N = 1`. -/
noncomputable def hidConsts : OuterConsts := ⟨1, 2, 1, 1, 1 / 2, 1 / 2, 1⟩

/-- `alignedNode` with the hidden witness's change constants. -/
noncomputable def hidNode : StepNode WΩ := { alignedNode with κΔ := linearOuterκΔ hidConsts 12 true }

/-- The hidden input's value: `E ms = 1/2` exactly, entry fourth moment 3/2, a function of the source `input`,
    unchanged. -/
noncomputable def hidIn : StepCert :=
  (⟨Exp.one, 1 / 2, some (1 / 2), 1, [], { m4 := some (3 / 2) }, some ["input"]⟩, stepIn.2)

/-- `W_h1`'s output: Θ(1) at init (entry fourth moment 18, Gaussian-mixture entries of ratio 6, a function of `W_h1`
    and `input`), a shared change of exponent 0 two-sided with constants `[1/4, 12√2]` (`4 √((3/2) · 12)`). -/
noncomputable def hidOut : StepCert :=
  (⟨Exp.one, 1, some (1 / 2), 1, [], { m4 := some 18, gmix := some 6 }, some ["W_h1", "input"]⟩,
    ⟨(some Exp.one, none, none, none), 2, 12 * √2, some (1 / 4), 1, []⟩)

noncomputable def hidFinal : List (Except String StepCert) := [.ok hidIn, .ok hidOut]

/-- The executed tensors at init (`hidNet0`) and at step t (`hidNet`). -/
noncomputable def hidNet0 : Net WΩ where
  dim _ := wdim
  val
    | 0 => hidX
    | _ => fun N ω => hidNode.exec N ω [hidX N ω]

noncomputable def hidNet : Net WΩ where
  dim _ := wdim
  val
    | 0 => hidX
    | _ => fun N ω => hidNode.execT hidUpdate N ω [hidX N ω]

theorem hidRun_witness : stepRun hidDecl [hidIn] [hidNode] = some hidFinal := by
  have h1 : hidNode.rule.rule [hidIn.val] = some (Exp.one, (some Exp.one, none, none, none)) :=
    (by decide +kernel : (changeNode alignedNode.op.op [0] alignedNode.op.p alignedNode.op.ctx).rule
      [(Exp.one, none, none, none, none)] = some (Exp.one, some Exp.one, none, none, none))
  have h2s : hidNode.twoSided hidDecl [hidIn] = true := by
    simp [StepNode.twoSided, StepNode.live, hidIn, stepIn, DCert.changed, hidNode, alignedNode, linearStepNode,
      witnessNode, Mlp2.linear, GOp.toFOp]
  have hs : hidNode.stated = [] := by decide
  have hsq : 4 * (√3 / √2 * √12) = 12 * √(2 : ℝ) := by
    have h2 : (0 : ℝ) < √2 := by positivity
    rw [show (12 : ℝ) = 2 ^ 2 * 3 by norm_num, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    field_simp
    rw [Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)]
    ring
  have t1 : hidNode.transfer hidDecl [.ok hidIn] = .ok hidOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, hidIn, stepIn, DCert.changed, hidDecl, hidNode,
        alignedNode, linearStepNode, witnessNode, Mlp2.linear, GOp.toFOp])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h1, h2s, hs, Option.map_some, ite_true]
        norm_num [Cert.of, hidNode, alignedNode, linearStepNode, witnessNode, linearκ, linearLaw, linearOuterκΔ,
          witnessConsts, hidConsts, hidIn, stepIn, hidOut, hsq, Cert.m4e, Node.deps, Node.fresh, FOp.deps, FOp.fresh,
            FOp.src, drawOf, drawTable, List.lookup, Mlp2.linear,
          GOp.toFOp, List.eraseDups_cons])
  have i1 : hidNode.op.inputs = [0] := rfl
  simpa [stepRun, hidFinal, propagateV, i1] using t1

theorem hidNode_fan : (fans hidNode.op.op).1 = Mlp2.width 1 := rfl

/-- `hidNode` is a fresh Gaussian linear op at init on the hidden input. -/
theorem hid_fresh (asm : String → Prop) : freshGaussianLinear witnessConsts true wA (fun _ => 1) asm witnessSrc
    hidNode.toNode gaussianEntries ⟨[wdim], [hidX]⟩ wdim :=
  freshGaussianLinear_gaussian asm witnessBlocks_disjoint (fun N i j hi _ => by simp [witnessBlocks, hi]) rfl rfl
    rfl rfl rfl rfl rfl rfl rfl hidX

/-- `hidNode`'s step precondition (two-sided) on the unchanged hidden input. -/
theorem hidNode_pre (asm : String → Prop) :
    linearStepOuter witnessConsts hidConsts true wA (fun _ => 1) asm witnessSrc hidDecl hidNode gaussianEntries
      hidUpdate
      [(0, ⟨wdim, hidX, hidX⟩)] wdim := by
  refine ⟨0, _, _, _, _, "W_h1", _, "aligned", none, Mlp2.width 1, Mlp2.width (1 / 2), fun _ => 1,
    fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), 12, true, rfl, hid_fresh asm, rfl, rfl, rfl, rfl, rfl, rfl,
    by simp [hidDecl], rfl, rfl, alignedNode_updateGains, alignedNode_propagationGain, rfl, rfl, rfl, rfl,
    by rw [hidNode_fan], fun _ => ⟨by rw [hidNode_fan], one_pos, one_pos, by norm_num [hidConsts],
      by norm_num [hidConsts]⟩,
    fun N hN _ => ?_⟩
  have hN' : 0 < N := by linarith
  have hm2 : N ^ (2 * ((-1 : ℚ) : ℝ)) = |N ^ (-1 : ℝ)| ^ 2 := by
    rw [sq_abs, ← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
    norm_num
  obtain ⟨hδi, hδ⟩ := gaussian_ms (N ^ (-1 : ℝ)) (fun i => (⌈N⌉₊ + i, 0)) (wdim_pos hN)
  obtain ⟨hxi, hx⟩ := hidX_ms hN
  simp only [hidNode_fan, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul,
    one_pow, le_refl, true_and, forall_const, hidConsts]
  refine ⟨wdim_pos hN, rfl, fun j => ?_, by linarith [Nat.ceil_lt_add_one hN'.le], Nat.le_ceil N,
    ⟨fun ω i => N ^ (-1 : ℝ) * ω (⌈N⌉₊ + i, 0), fun ω i l _ hl => ?_, hδi, ?_⟩, ?_⟩
  · exact (((measurable_pi_apply _).const_mul _).mul
      (measurable_relu.comp (measurable_pi_apply _))).aestronglyMeasurable
  · simp only [updateRows, hidUpdate, hidX]
    rw [add_comm (i * _), Nat.add_mul_div_right _ _ (wdim_pos hN), Nat.div_eq_of_lt hl, zero_add,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hl]
  · rw [hδ, hx, ← sq_abs, ← hm2, mul_comm]
  · rw [show ∫ ω, updateMs hidUpdate "W_h1" N ω ∂gaussianEntries = _ from (hidUpdate_moment 2 hN).2, hm2,
      relu_sq_mean]
    simp [sq_abs, integral_sq_gaussianReal_zero, mul_comm]

/-- **The aligned step obligation holds on a random hidden input**: on the width ray, the unchanged input
    `x0 = relu(g)` (`g` iid N(0, 1) from the source `input`; `E ms x0 = 1/2` exactly, entry fourth moment 3/2) →
    `W_h1` declaring "aligned" updates,
    fresh Gaussian init weights and SGD's update shape `δ x0ᵀ` (`δ` iid Gaussian of variance `N^(-2)`, independent
    of `x0`; declared fourth moment `12 N^(-4)`) runs to `hidFinal` (every value known, `W_h1`'s change in the shared
    channel of exponent 0, two-sided with constants `[1/4, 12√2]`), the hypotheses of `absint_step_of_kinds` hold with
    the precondition discharged by `linear_step_aligned_kindSound`, and every tensor's init and change lie within its
    step value. -/
theorem absint_step_witness_hidden (asm : String → Prop) :
    stepRun hidDecl [hidIn] [hidNode] = some hidFinal ∧ hidOut.2.changed ∧ hidOut.2.lo.isSome ∧
      ∀ i (hi : i < hidFinal.length),
        StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (.of hidNet0 hidNet i) hidFinal[i] := by
  refine ⟨hidRun_witness, rfl, rfl, absint_step_of_kinds (fun _ => zero_le_one) hidDecl gaussianEntries hidUpdate
    hidUpdate_momentSat hidNet0 hidNet (fun a b e C h => by simp [hidDecl] at h) [hidNode] [hidIn] hidFinal
    hidRun_witness (fun i hi => ?_) (fun k hk => ?_) (fun k hk => ?_) fun k hk => ?_⟩
  · obtain rfl : i = 0 := by simpa using hi
    refine unchanged_conc asm rfl ⟨fun _ => ⟨fun N hN _ => (hidX_ms hN).1, fun l hl => ?_, fun N hN _ => ?_⟩,
      fun _ => ⟨⟨fun Q hQ N hN _ => ?_, fun T hT => by simp at hT, fun _ h => by simp at h⟩, hidX_deps,
        fun N _ => measurable_pi_iff.mpr fun l => measurable_relu.comp (measurable_pi_apply _)⟩⟩
    · rw [← Option.some.inj hl]
      norm_num
    · simp only [Tensor.of, hidNet0, (hidX_ms hN).2, val_one, mul_zero, Real.rpow_zero, mul_one, le_refl, true_and]
      intro l hl
      rw [← Option.some.inj hl]
    · obtain rfl : (3 / 2 : ℝ) = Q := Option.some.inj hQ
      simpa [Tensor.of, hidNet0, val_one] using And.intro (hidX_m4 hN).1 (hidX_m4 hN).2.le
  all_goals obtain rfl : k = 0 := by simpa using hk
  · exact fun _ _ => rfl
  · exact fun _ _ => rfl
  exact ⟨_, linear_step_aligned_kindSound witnessConsts hidConsts true, hidNode_pre asm⟩

/-- The witness step input `k` of `d N` entries: `gaussRow k 1` at init, at step t plus, when it changes (`b`), the
    independent `gaussRow (k + 1)` of scale `N^(-1/2)`. -/
noncomputable def gaussStep (k : ℕ) (d : ℝ → ℕ) (b : Bool) : Tensor WΩ :=
  ⟨d, gaussRow k fun _ => 1, fun N ω j =>
    gaussRow k (fun _ => 1) N ω j + if b then gaussRow (k + 1) (fun N => N ^ (-1/2 : ℝ)) N ω j else 0⟩

theorem measurable_gaussStep_vt (k : ℕ) (d : ℝ → ℕ) (b : Bool) (N : ℝ) (j : ℕ) :
    Measurable fun ω => (gaussStep k d b).vt N ω j := by
  have h : ∀ k' (s : ℝ → ℝ), Measurable fun ω => gaussRow k' s N ω j := fun k' s =>
    measurable_pi_iff.mp (measurable_gaussRow k' s N (n := j + 1)) ⟨j, j.lt_succ_self⟩
  cases b
  · simpa [gaussStep] using h k fun _ => 1
  · simp only [gaussStep, ↓reduceIte]
    exact (h k _).add (h (k + 1) _)

/-- The channels of `gaussStep`'s change: shared, width^(-1/2). -/
abbrev gaussCh : Option Exp × Option Exp × Option Exp × Option Exp := (some (Mlp2.width (-1/2)), none, none, none)

/-- Its certificate at order `p`, `E|Z|^p = g`: init `gaussRowCert one`; the change in `gaussCh` when it changes
    (none otherwise), exact at `g`. -/
def gaussStepCert (p : ℕ) (g : ℝ) (b : Bool) : StepCert :=
  (gaussRowCert one, ⟨if b then gaussCh else (none, none, none, none), p, g, some g, 1, []⟩)

theorem gaussStep_conc (asm : String → Prop) (k : ℕ) {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N)
    {p : ℕ}
    {g : ℝ} (hp : 0 < p) (hg : ∫ z, |z| ^ p ∂gaussianReal 0 1 = g) (hg0 : 0 < g) (b : Bool) :
    StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep k d b) (.ok (gaussStepCert p g b)) := by
  have hdm : ∀ N, dmom p (gaussStep k d b) N = fun ω => if b then
      (∑ j ∈ Finset.range (d N), |gaussRow (k + 1) (fun N => N ^ (-1/2 : ℝ)) N ω j| ^ p) / d N else 0 :=
    fun N => funext fun ω => by cases b <;> simp [dmom, gaussStep, zero_pow hp.ne']
  refine ⟨gaussRow_conc asm k (fun N _ => by simp) hd, fun _ => ⟨fun N hN _ => ?_,
    ⟨fun l hl => by cases hl; exact hg0, fun N hN _ => ?_⟩⟩⟩ <;> dsimp only [gaussStepCert] <;> rw [hdm N] <;>
    cases b
  · exact integrable_const _
  · exact (gaussRow_moment (k + 1) p _ (hd N hN) N).1
  · simp [chanSum]
  · have hNp : 0 < N := by linarith
    have hs : |N ^ (-1/2 : ℝ)| ^ p = N ^ ((p : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1/2))) := by
      rw [abs_of_pos (Real.rpow_pos_of_pos hNp _), ← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
      push_cast
      ring_nf
    simp only [↓reduceIte, (gaussRow_moment (k + 1) p _ (hd N hN) N).2, hg, hs]
    simp [chanSum, mul_comm]

/-- A step node's certificate on known inputs with fresh own draws, change constants `k` and the rule's value
    `(f, ch)`: channels `ch`, upper `k.1`, lower `k.2.1` when two-sided. -/
theorem StepNode.certify_of {Ω : Type*} {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert}
    {k : ℝ × Option ℝ × ℝ} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hf : n.fresh (cs.map (·.1)) = true) (hk : n.κΔ d cs = some k) (hr : n.rule.rule (cs.map StepCert.val) = some (f,
        ch)) :
    ∃ c, n.certify d cs = some c ∧ c.2.chans = ch ∧ c.2.hi = k.1 ∧
      c.2.lo = if n.twoSided d cs then k.2.1 else none := by
  simp only [StepNode.certify, hf, ↓reduceIte, hk, Option.bind_some, hr, Option.map_some]
  exact ⟨_, rfl, rfl, rfl, rfl⟩

end TensorEngine.AbsInt
