/- Non-vacuity of the aligned step obligation on a random hidden input: `W_h1` declaring "aligned" updates on the
   unchanged input `x0 = relu(g)` (`g` iid N(0, 1), coordinates `W_h1`'s init weights do not read), with SGD's update
   shape `δ x0ᵀ` (`δ` Gaussian, independent), runs to a known, changed, two-sided Θ(1) value with every hypothesis of
   `absint_step_of_kinds` discharged: the lower bound holds with no almost-sure condition on `x0`. -/
import TensorEngine.AbsInt.StepWitness
import TensorEngine.AbsInt.Witness
import TensorEngine.Proofs.Composition.Lemmas

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-- `f` of one coordinate has `f`'s standard Gaussian expectation. -/
theorem coord_comp {f : ℝ → ℝ} (q : ℕ × ℕ) (hm : Measurable f) (hf : Integrable f (gaussianReal 0 1)) :
    Integrable (fun ω : WΩ => f (ω q)) gaussianEntries ∧
      ∫ ω, f (ω q) ∂gaussianEntries = ∫ z, f z ∂gaussianReal 0 1 :=
  ⟨(coord_hasLaw q).integrable_comp hf, (coord_hasLaw q).integral_comp hm.aestronglyMeasurable⟩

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

/-- An average of `n > 0` integrable terms of expectation `v` has expectation `v`. -/
theorem avg_integral {n : ℕ} (hn : 0 < n) {F : ℕ → WΩ → ℝ} {v : ℝ}
    (hF : ∀ j, Integrable (F j) gaussianEntries ∧ ∫ ω, F j ω ∂gaussianEntries = v) :
    Integrable (fun ω => (∑ j ∈ Finset.range n, F j ω) / n) gaussianEntries ∧
      ∫ ω, (∑ j ∈ Finset.range n, F j ω) / n ∂gaussianEntries = v := by
  refine ⟨(integrable_finsetSum _ fun j _ => (hF j).1).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun j _ => (hF j).1]
  simp only [fun j => (hF j).2, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  field_simp

theorem integrable_abs_relu_pow (k : ℕ) : Integrable (fun z => |Ops.relu z| ^ k) (gaussianReal 0 1) :=
  (Limits.integrable_abs_pow_gaussian k 1).mono' (measurable_relu.abs.pow_const k).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact pow_le_pow_left₀ (abs_nonneg _) (abs_relu_le z) k)

theorem abs_pow_four (z : ℝ) : |z| ^ 4 = z ^ 4 := Even.pow_abs (by decide) z

theorem gaussian_abs_pow_four : ∫ z, |z| ^ 4 ∂gaussianReal 0 1 = 3 := by
  simp only [abs_pow_four, Limits.integral_pow_four_gaussianReal]
  norm_num

/-- `E relu(Z)⁴ ≤ E Z⁴ = 3`. -/
theorem relu_four_le : ∫ z, |Ops.relu z| ^ 4 ∂gaussianReal 0 1 ≤ 3 :=
  gaussian_abs_pow_four ▸ integral_mono (integrable_abs_relu_pow 4) (Limits.integrable_abs_pow_gaussian 4 1)
    fun z => pow_le_pow_left₀ (abs_nonneg _) (abs_relu_le z) 4

theorem relu_sq_mean : ∫ z, |Ops.relu z| ^ 2 ∂gaussianReal 0 1 = 1 / 2 := by
  simp only [sq_abs, gaussian_relu_sq, NNReal.coe_one, one_mul]

/-- The hidden input: `relu` of iid standard Gaussians `ω (⌈N⌉ + l, 1)`, coordinates `W_h1`'s weights do not read. -/
noncomputable def hidX (N : ℝ) (ω : WΩ) (l : ℕ) : ℝ := Ops.relu (ω (⌈N⌉₊ + l, 1))

theorem hidX_ms {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => ms (wdim N) (hidX N ω)) gaussianEntries ∧
      ems gaussianEntries wdim hidX N = 1 / 2 := by
  have h := avg_integral (wdim_pos hN) (v := 1 / 2) fun l =>
    let h := coord_comp (f := fun z => |Ops.relu z| ^ 2) (⌈N⌉₊ + l, 1) (measurable_relu.abs.pow_const 2)
      (integrable_abs_relu_pow 2)
    ⟨h.1, h.2.trans relu_sq_mean⟩
  simpa only [ms, ems, hidX, sq_abs] using h

/-- The hidden input's kurtosis: `E ms(x0)² ≤ E relu(Z)⁴ ≤ 3 = 12 (E ms x0)²`. -/
theorem hidX_kurtosis {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => ms (wdim N) (hidX N ω) ^ 2) gaussianEntries ∧
      ∫ ω, ms (wdim N) (hidX N ω) ^ 2 ∂gaussianEntries ≤ 12 * ems gaussianEntries wdim hidX N ^ 2 := by
  obtain ⟨h4i, h4⟩ := avg_integral (wdim_pos hN) fun l => coord_comp (f := fun z => |Ops.relu z| ^ 4)
    (⌈N⌉₊ + l, 1) (measurable_relu.abs.pow_const 4) (integrable_abs_relu_pow 4)
  simp only [abs_pow_four] at h4i h4
  have hle : ∀ ω, ms (wdim N) (hidX N ω) ^ 2 ≤ (∑ l ∈ Finset.range (wdim N), hidX N ω l ^ 4) / wdim N :=
    fun ω => ms_sq_le _ _
  have hi : Integrable (fun ω => ms (wdim N) (hidX N ω) ^ 2) gaussianEntries :=
    h4i.mono' ((hidX_ms hN).1.aestronglyMeasurable.pow 2) (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact hle ω)
  refine ⟨hi, (integral_mono hi h4i hle).trans ?_⟩
  have := relu_four_le
  simp only [abs_pow_four] at this
  rw [(hidX_ms hN).2]
  linarith

/-- `W_h1`'s rows are fresh against the hidden input: scaled iid Gaussians on disjoint coordinates. -/
theorem hid_rows (N : ℝ) : FreshRows gaussianEntries wdim wdim hidX (fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j))
    (fun N => N ^ (-1/2 : ℝ)) N := by
  refine ⟨fun l => ?_, fun i => ?_⟩
  · exact ((coord_hasLaw _).memLp (memLp_id_gaussianReal (μ := 0) (v := 1) 2)).of_le
      (measurable_relu.comp (measurable_pi_apply _)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => abs_relu_le _)
  obtain ⟨h1, h2, h3⟩ := gaussian_scaled_row (fun l : Fin (wdim N) => (i.val, l.val))
    (fun l l' h => Fin.ext (by simpa using h)) (N ^ (-1/2 : ℝ))
  refine ⟨h1, h2, h3, ?_⟩
  let S : Finset (ℕ × ℕ) := {i.val} ×ˢ Finset.range ⌈N⌉₊
  let T : Finset (ℕ × ℕ) := Finset.Ico ⌈N⌉₊ (⌈N⌉₊ + ⌈N⌉₊) ×ˢ {1}
  have hST : Disjoint S T := by
    rw [Finset.disjoint_left]
    rintro ⟨a, b⟩ h1 h2
    simp only [S, T, Finset.mem_product, Finset.mem_singleton, Finset.mem_range, Finset.mem_Ico] at h1 h2
    have := i.2
    simp only [wdim] at this
    omega
  exact (coord_iIndep.indepFun_finset S T hST fun q => measurable_pi_apply q).comp
    (φ := fun (y : S → ℝ) (l : Fin (wdim N)) => N ^ (-1/2 : ℝ) * y ⟨(i.val, l.val), by simp [S]⟩)
    (ψ := fun (y : T → ℝ) (l : Fin (wdim N)) => Ops.relu (y ⟨(⌈N⌉₊ + l.val, 1), Finset.mem_product.mpr
      ⟨Finset.mem_Ico.mpr ⟨Nat.le_add_right _ _, Nat.add_lt_add_left l.2 _⟩, Finset.mem_singleton_self _⟩⟩))
    (Measurable.of_eval fun _ => (measurable_pi_apply _).const_mul _)
    (Measurable.of_eval fun _ => measurable_relu.comp (measurable_pi_apply _))

/-- SGD's update shape `δ x0ᵀ` on `W_h1` at the hidden input: entry `i ⌈N⌉ + l` is `δ_i x0_l`,
    `δ_i = N^(-1) ω (⌈N⌉ + i, 0)` independent of `x0`. -/
noncomputable def hidUpdate : Update WΩ where
  size _ N := ⌈N⌉₊ * ⌈N⌉₊
  val _ N ω j := N ^ (-1 : ℝ) * ω (⌈N⌉₊ + j / ⌈N⌉₊, 0) * Ops.relu (ω (⌈N⌉₊ + j % ⌈N⌉₊, 1))

/-- The update's k-th entry moment: `N^(-k) E|Z|^k E relu(Z)^k`. -/
theorem hidUpdate_moment (k : ℕ) {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => (∑ j ∈ Finset.range (hidUpdate.size "W_h1" N), |hidUpdate.val "W_h1" N ω j| ^ k) /
      hidUpdate.size "W_h1" N) gaussianEntries ∧
    ∫ ω, (∑ j ∈ Finset.range (hidUpdate.size "W_h1" N), |hidUpdate.val "W_h1" N ω j| ^ k) /
      hidUpdate.size "W_h1" N ∂gaussianEntries =
        |N ^ (-1 : ℝ)| ^ k * ((∫ z, |z| ^ k ∂gaussianReal 0 1) * ∫ z, |Ops.relu z| ^ k ∂gaussianReal 0 1) :=
  avg_integral (Nat.mul_pos (wdim_pos hN) (wdim_pos hN)) fun j => by
    have hab : (⌈N⌉₊ + j / ⌈N⌉₊, 0) ≠ (⌈N⌉₊ + j % ⌈N⌉₊, 1) := by simp
    obtain ⟨hi, he⟩ := coord_pair (f := fun z => |z| ^ k) hab (continuous_abs.measurable.pow_const k)
      (measurable_relu.abs.pow_const k)
      (Limits.integrable_abs_pow_gaussian k 1) (integrable_abs_relu_pow k)
    have hv : ∀ ω : WΩ, |hidUpdate.val "W_h1" N ω j| ^ k =
        |N ^ (-1 : ℝ)| ^ k * (|ω (⌈N⌉₊ + j / ⌈N⌉₊, 0)| ^ k * |Ops.relu (ω (⌈N⌉₊ + j % ⌈N⌉₊, 1))| ^ k) :=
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

/-- The hidden witness's constants: fan-in within `[1, 2] N`, `kf²` exact, kurtosis 12, `E ms U = N^(-2)/2`,
    `E ms δ E ms x0 = N^(-2)/2`, from `N = 1`. -/
noncomputable def hidConsts : OuterConsts := ⟨1, 2, 1, 1, 12, 1 / 2, 1 / 2, 1⟩

/-- `alignedNode` with the hidden witness's change constants. -/
noncomputable def hidNode : StepNode WΩ := { alignedNode with κΔ := linearOuterκΔ hidConsts 12 true }

/-- The hidden input's value: `E ms = 1/2` exactly, unchanged. -/
noncomputable def hidIn : StepCert := (⟨Exp.one, 1 / 2, some (1 / 2), 1, []⟩, stepIn.2)

/-- `W_h1`'s output: Θ(1) at init, a shared change of exponent 0 two-sided with constants `[1/4, 24]`. -/
noncomputable def hidOut : StepCert :=
  (⟨Exp.one, 1, some (1 / 2), 1, []⟩, ⟨(some Exp.one, none, none, none), 2, 24, some (1 / 4), 1, []⟩)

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
  have hsq : √(12 * 12 : ℝ) = 12 := Real.sqrt_mul_self (by norm_num)
  have t1 : hidNode.transfer hidDecl [.ok hidIn] = .ok hidOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, hidIn, stepIn, DCert.changed, hidDecl, hidNode, alignedNode,
        linearStepNode, witnessNode, Mlp2.linear, GOp.toFOp])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h1, h2s, hs, Option.map_some, ite_true]
        simp only [Cert.of, hidNode, alignedNode, linearStepNode, witnessNode, linearκ, linearOuterκΔ, witnessConsts,
          hidConsts, hidIn, stepIn, hidOut, hsq]
        norm_num)
  have i1 : hidNode.op.inputs = [0] := rfl
  simpa [stepRun, hidFinal, propagateV, i1] using t1

theorem hidNode_fan : (fans hidNode.op.op).1 = Mlp2.width 1 := rfl

/-- `hidNode` is a fresh Gaussian linear op at init on the hidden input. -/
theorem hid_fresh (asm : String → Prop) : freshGaussianLinear witnessConsts wA (fun _ => 1) asm hidNode.toNode
    gaussianEntries ⟨[wdim], [hidX]⟩ wdim :=
  ⟨_, _, _, _, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), rfl, rfl, rfl,
    rfl, rfl, rfl, rfl, rfl, inferInstance, one_pos, one_pos, one_pos, fun N _ => hid_rows N, rfl,
    fun N hN _ => by
      have hN' : 0 < N := by linarith
      simp only [hidNode_fan, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul,
        one_pow, le_refl, and_true, witnessConsts]
      refine ⟨wdim_pos hN, Nat.le_ceil N, by linarith [Nat.ceil_lt_add_one hN'.le], ?_⟩
      rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
      norm_num⟩

/-- `hidNode`'s step precondition (two-sided) on the unchanged hidden input. -/
theorem hidNode_pre (asm : String → Prop) :
    linearStepOuter witnessConsts hidConsts true wA (fun _ => 1) asm hidDecl hidNode gaussianEntries hidUpdate
      [(0, ⟨wdim, hidX, hidX⟩)] wdim := by
  refine ⟨0, _, _, _, _, "W_h1", _, "aligned", none, Mlp2.width 1, Mlp2.width (1 / 2), fun _ => 1,
    fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), 12, rfl, hid_fresh asm, rfl, rfl, rfl, rfl, rfl, rfl,
    by simp [hidDecl], rfl, rfl, alignedNode_updateGains, alignedNode_propagationGain, rfl, rfl, rfl,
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
  refine ⟨wdim_pos hN, rfl, fun j => ?_, by linarith [Nat.ceil_lt_add_one hN'.le], (hidX_kurtosis hN).1,
    (hidX_kurtosis hN).2, Nat.le_ceil N, ⟨fun ω i => N ^ (-1 : ℝ) * ω (⌈N⌉₊ + i, 0), fun ω i l _ hl => ?_, hδi, ?_⟩, ?_⟩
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
    `x0 = relu(g)` (`g` iid N(0, 1); `E ms x0 = 1/2` exactly, kurtosis 12) → `W_h1` declaring "aligned" updates,
    fresh Gaussian init weights and SGD's update shape `δ x0ᵀ` (`δ` iid Gaussian of variance `N^(-2)`, independent
    of `x0`; declared fourth moment `12 N^(-4)`) runs to `hidFinal` (every value known, `W_h1`'s change in the shared
    channel of exponent 0, two-sided with constants `[1/4, 24]`), the hypotheses of `absint_step_of_kinds` hold with
    the precondition discharged by `linear_step_aligned_kindSound`, and every tensor's init and change lie within its
    step value. -/
theorem absint_step_witness_hidden (asm : String → Prop) :
    stepRun hidDecl [hidIn] [hidNode] = some hidFinal ∧ hidOut.2.changed ∧ hidOut.2.lo.isSome ∧
      ∀ i (hi : i < hidFinal.length),
        StepConc wA (fun _ => 1) asm gaussianEntries (.of hidNet0 hidNet i) hidFinal[i] := by
  refine ⟨hidRun_witness, rfl, rfl, absint_step_of_kinds (fun _ => zero_le_one) hidDecl gaussianEntries hidUpdate
    hidUpdate_momentSat hidNet0 hidNet (fun a b e C h => by simp [hidDecl] at h) [hidNode] [hidIn] hidFinal
    hidRun_witness (fun i hi => ?_) (fun k hk => ?_) (fun k hk => ?_) fun k hk => ?_⟩
  · obtain rfl : i = 0 := by simpa using hi
    refine unchanged_conc asm rfl fun _ => ⟨fun N hN => (hidX_ms hN).1, fun l hl => ?_, fun N hN _ => ?_⟩
    · rw [← Option.some.inj hl]
      norm_num
    · simp only [Tensor.of, hidNet0, (hidX_ms hN).2, val_one, mul_zero, Real.rpow_zero, mul_one, le_refl, true_and]
      intro l hl
      rw [← Option.some.inj hl]
  all_goals obtain rfl : k = 0 := by simpa using hk
  · exact fun _ _ => rfl
  · exact fun _ _ => rfl
  exact ⟨_, linear_step_aligned_kindSound witnessConsts hidConsts true, hidNode_pre asm⟩

end TensorEngine.AbsInt
