/- Non-vacuity of the composition theorem: a six-node graph on the width ray (a fresh Gaussian `W_h1` on an all-ones
   input, a ReLU on its output, their residual sum, a `scale` of the ReLU by N^(-1/2), a second fresh Gaussian `W_h2`
   on it and a tanh (a bounded-input fn) on its output, a Gaussian scale mixture whose mixing law has moment ratio at
   most 12), every tensor known with explicit constants, the hypotheses of `absint_of_kinds` discharged by the
   per-kind obligations, so its conclusion holds there. -/
import TensorEngine.AbsInt.Kinds.Act
import TensorEngine.AbsInt.Kinds.Add
import TensorEngine.AbsInt.Kinds.Linear

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-- On known inputs the transfer is the certificate. -/
theorem Node.transfer_of_certify {Ω : Type*} {n : Node Ω} {cs : List Cert} {c : Cert} (h : n.certify cs = some c) :
    n.transfer (cs.map .ok) = .ok c := by
  unfold Node.transfer
  rw [mapM_ok_map]
  show (match n.certify cs with | some c => pure c | none => _) = _
  rw [h]
  rfl

/-- The draw: iid N(0, 1) entries `ω (i, j)` (`gaussianEntries`). -/
abbrev WΩ := ℕ × ℕ → ℝ

theorem coord_hasLaw (q : ℕ × ℕ) : HasLaw (fun ω : WΩ => ω q) (gaussianReal 0 1) gaussianEntries :=
  ⟨(measurable_pi_apply q).aemeasurable, Measure.infinitePi_map_eval _ q⟩

theorem coord_iIndep : iIndepFun (fun q (ω : WΩ) => ω q) gaussianEntries :=
  iIndepFun_infinitePi (P := fun _ => gaussianReal 0 1) (X := fun _ => id) fun _ => measurable_id

/-- Row `a`'s first `n` entries are independent. -/
theorem row_iIndep (a n : ℕ) : iIndepFun (fun (l : Fin n) (ω : WΩ) => ω (a, l)) gaussianEntries :=
  coord_iIndep.precomp fun l l' h => Fin.ext (by simpa using h)

/-- The hidden tensor: `W_h1` (`witnessNode`) on the all-ones input of size `⌈N⌉`. -/
noncomputable def hidden (N : ℝ) (ω : WΩ) : ℕ → ℝ := witnessNode.exec N ω [fun _ => 1]

/-- Hidden entry `i < ⌈N⌉` is its row's scaled sum. -/
theorem hidden_apply {N : ℝ} {i : ℕ} (hi : i < ⌈N⌉₊) (ω : WΩ) :
    hidden N ω i = ∑ j : Fin ⌈N⌉₊, N ^ (-1/2 : ℝ) * ω (i, j) := by
  simp [hidden, witnessNode, linearExec, hi]

/-- Each hidden entry is exactly `N(0, ⌈N⌉/N)`. -/
theorem hidden_hasLaw {N : ℝ} {i : ℕ} (hi : i < ⌈N⌉₊) :
    HasLaw (fun ω => hidden N ω i) (gaussianReal 0 (⌈N⌉₊ / N).toNNReal) gaussianEntries := by
  have hN : 0 < N := Nat.ceil_pos.mp (by omega)
  have hc : (N ^ (-1/2 : ℝ)) ^ 2 = N⁻¹ := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le, ← Real.rpow_neg_one]
    norm_num
  have h := hasLaw_wsum (fun l => coord_hasLaw _) (row_iIndep i ⌈N⌉₊) fun _ => N ^ (-1/2 : ℝ)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hc, ← div_eq_mul_inv] at h
  simpa only [hidden_apply hi] using h

theorem hidden_measurable (N : ℝ) (i : ℕ) : Measurable fun ω => hidden N ω i := by
  by_cases hi : i < ⌈N⌉₊
  · simp only [hidden_apply hi]
    exact Finset.measurable_sum _ fun j _ => (measurable_pi_apply _).const_mul _
  · simp [hidden, witnessNode, linearExec, hi]

/-- The witness `w`'s activation `name` on tensor `i` (an `act` op as in `Mlp2`), executed entrywise. -/
noncomputable def actAt {fn : String} (w : ActMoments fn) (name : String) (i : ℕ) : Node WΩ where
  op :=
    { op := { kind := "act", fn := fn, normKind := "-", inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1,
              outputName := name }
      inputs := [i], p := none, ctx := { assumptions := Mlp2.assumptions, exact := some Exp.one } }
  exec := fun _ _ xs j => w.φ ((xs.headD fun _ => 0) j)
  κ := actκ w

/-- The residual sum of tensors 2 and 1 (an `add` op as in `Attn`), executed by `addExec`. -/
noncomputable def addNode : Node WΩ where
  op :=
    { op := { kind := "add", fn := "-", normKind := "-", inputSizes := [Mlp2.width 1, Mlp2.width 1],
              outputSize := Mlp2.width 1, outputName := "res" }
      inputs := [2, 1], p := none, ctx := { assumptions := Mlp2.assumptions, exact := some Exp.one } }
  exec := addExec
  κ := addκ wA fun _ => 1

/-- A `scale` of tensor 2 by the multiplier `N^(-1/2)` (factor `width^(-1/2)`), executed by `Ops.scaleBy`. -/
noncomputable def scaleNode : Node WΩ where
  op :=
    { op := { kind := "scale", fn := "-", normKind := "-", inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1,
              outputName := "scaled" }
      inputs := [2], p := none,
      ctx := { assumptions := Mlp2.assumptions, factor := some (Mlp2.width (-1/2)), exact := some Exp.one } }
  exec := fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1/2 : ℝ))
  κ := scaleκ 1 1 1

/-- A second hidden linear op `W_h2` (`W_h1`'s scales) on tensor 4, its `⌈N⌉ × ⌈N⌉` weights
    `N^(-1/2) ω (⌈N⌉ + i, j)` disjoint from `W_h1`'s. -/
noncomputable def w2Node : Node WΩ where
  op := (Mlp2.linear "W_h2" 4 (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width (-1/2)) (Mlp2.width (-1)) Exp.one).toFOp
  exec := linearExec (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun _ => 1) fun N ω i j => N ^ (-1/2 : ℝ) * ω (⌈N⌉₊ + i, j)
  κ := linearκ witnessConsts

/-- The witness's tanh moments, on mixing laws of moment ratio at most 12 (`mix2_moments`). -/
noncomputable def witnessTanh : ActMoments "tanh" := tanhMoments 12 (by norm_num)

/-- The graph: tensor 0 the input, then `W_h1`, ReLU, the residual sum, the scale, `W_h2`, tanh. -/
noncomputable def witnessNodes : List (Node WΩ) :=
  [witnessNode, actAt reluMoments "h1" 1, addNode, scaleNode, w2Node, actAt witnessTanh "h2" 5]

noncomputable def act1 (N : ℝ) (ω : WΩ) : ℕ → ℝ := (actAt reluMoments "h1" 1).exec N ω [hidden N ω]

noncomputable def scaled (N : ℝ) (ω : WΩ) : ℕ → ℝ := scaleNode.exec N ω [act1 N ω]

noncomputable def hidden2 (N : ℝ) (ω : WΩ) : ℕ → ℝ := w2Node.exec N ω [scaled N ω]

theorem scaled_hidden (N : ℝ) (ω : WΩ) (l : ℕ) :
    scaled N ω l = Ops.scaleBy (Ops.relu (hidden N ω l)) (N ^ (-1/2 : ℝ)) := rfl

/-- The entries `ω (l, j)`, `l, j < ⌈N⌉`, that `W_h1` reads. -/
noncomputable def blockT (N : ℝ) : Finset (ℕ × ℕ) := Finset.range ⌈N⌉₊ ×ˢ Finset.range ⌈N⌉₊

/-- Row `i` of `W_h2`'s weights at `N`. -/
noncomputable def blockS (N : ℝ) (i : ℕ) : Finset (ℕ × ℕ) := {⌈N⌉₊ + i} ×ˢ Finset.range ⌈N⌉₊

/-- `W_h2`'s input at `N`, read off `W_h1`'s block. -/
noncomputable def scaledOf (N : ℝ) (y : blockT N → ℝ) (l : Fin ⌈N⌉₊) : ℝ :=
  Ops.scaleBy (Ops.relu (∑ j : Fin ⌈N⌉₊, N ^ (-1/2 : ℝ) * y ⟨(l, j), by simp [blockT]⟩)) (N ^ (-1/2 : ℝ))

theorem measurable_scaledOf (N : ℝ) : Measurable (scaledOf N) :=
  Measurable.of_eval fun _ => (measurable_relu.comp
    (Finset.measurable_sum _ fun _ _ => (measurable_pi_apply _).const_mul _)).mul_const _

theorem scaled_eq (N : ℝ) (ω : WΩ) :
    (fun l : Fin ⌈N⌉₊ => scaled N ω l) = scaledOf N fun q : blockT N => ω q :=
  funext fun l => by rw [scaled_hidden, hidden_apply l.2]; rfl

theorem measurable_scaled (N : ℝ) : Measurable fun (ω : WΩ) (l : Fin ⌈N⌉₊) => scaled N ω l := by
  rw [show (fun (ω : WΩ) (l : Fin ⌈N⌉₊) => scaled N ω l) = fun ω => scaledOf N fun q : blockT N => ω q from
    funext (scaled_eq N)]
  exact (measurable_scaledOf N).comp (Measurable.of_eval fun _ => measurable_pi_apply _)

/-- Row `i` of `W_h2`'s draw is independent of its input. -/
theorem row2_indep (N : ℝ) (i : ℕ) : IndepFun (fun (ω : WΩ) (l : Fin ⌈N⌉₊) => ω (⌈N⌉₊ + i, l))
    (fun ω (l : Fin ⌈N⌉₊) => scaled N ω l) gaussianEntries := by
  have hST : Disjoint (blockS N i) (blockT N) := by
    rw [Finset.disjoint_left]
    rintro ⟨a, b⟩ h1 h2
    simp only [blockS, blockT, Finset.mem_product, Finset.mem_singleton, Finset.mem_range] at h1 h2
    omega
  have h := (coord_iIndep.indepFun_finset _ _ hST fun q => measurable_pi_apply q).comp
    (φ := fun (y : blockS N i → ℝ) (l : Fin ⌈N⌉₊) => y ⟨(⌈N⌉₊ + i, l), by simp [blockS]⟩)
    (Measurable.of_eval fun _ => measurable_pi_apply _) (measurable_scaledOf N)
  rw [show (fun (ω : WΩ) (l : Fin ⌈N⌉₊) => scaled N ω l) = fun ω => scaledOf N fun q : blockT N => ω q from
    funext (scaled_eq N)]
  exact h

/-- `W_h2`'s mixing law at `N`: the law of `N^(-1) ‖scaled‖²`. -/
noncomputable def mix2 (N : ℝ) : Measure NNReal :=
  gaussianEntries.map fun ω => ((N ^ (-1/2 : ℝ)) ^ 2 * ∑ l : Fin ⌈N⌉₊, scaled N ω l ^ 2).toNNReal

/-- `W_h2`'s output entries are Gaussian scale mixtures of mixing law `mix2`. -/
theorem hidden2_hasLaw {N : ℝ} {i : ℕ} (hi : i < ⌈N⌉₊) :
    HasLaw (fun ω => hidden2 N ω i) (gaussMix (mix2 N)) gaussianEntries := by
  have hG : HasLaw (fun ω (l : Fin ⌈N⌉₊) => ω (⌈N⌉₊ + i, l)) (Measure.pi fun _ => gaussianReal 0 1)
      gaussianEntries := (row_iIndep _ _).hasLaw_pi fun _ => coord_hasLaw _
  refine (hasLaw_gaussMix_of_indep hG (measurable_scaled N).aemeasurable (row2_indep N i) (N ^ (-1/2 : ℝ))).congr
    (Filter.Eventually.of_forall fun ω => ?_)
  simp [hidden2, w2Node, linearExec, hi]

/-- `W_h2`'s rows are fresh against `scaled`: scaled iid Gaussians (`gaussian_scaled_row`) independent of it
    (`row2_indep`). -/
theorem w2_rows (N : ℝ) : FreshRows gaussianEntries (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) scaled
    (fun N ω i j => N ^ (-1/2 : ℝ) * ω (⌈N⌉₊ + i, j)) (fun N => N ^ (-1/2 : ℝ)) N := by
  refine ⟨fun l => ?_, fun i => ?_⟩
  · have hh := (hidden_hasLaw l.2).memLp (memLp_id_gaussianReal (μ := 0) (v := (⌈N⌉₊ / N).toNNReal) 2)
    refine (hh.const_mul (N ^ (-1/2 : ℝ))).of_le
      ((measurable_pi_apply l).comp (measurable_scaled N)).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
    have h := relu_sq_add (hidden N ω l)
    have hr : |Ops.relu (hidden N ω l)| ≤ |hidden N ω l| :=
      sq_le_sq.mp (by nlinarith [sq_nonneg (Ops.relu (-hidden N ω l))])
    simp only [scaled_hidden, Ops.scaleBy, Real.norm_eq_abs, abs_mul]
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left hr (abs_nonneg _)
  · obtain ⟨h1, h2, h3⟩ := gaussian_scaled_row (fun l : Fin ⌈N⌉₊ => (⌈N⌉₊ + i.val, l.val))
      (fun l l' h => Fin.ext (by simpa using h)) (N ^ (-1/2 : ℝ))
    exact ⟨h1, h2, h3, (row2_indep N i).comp (φ := fun g l => N ^ (-1/2 : ℝ) * g l)
      (Measurable.of_eval fun _ => (measurable_pi_apply _).const_mul _) measurable_id⟩

/-- `W_h2` is a fresh Gaussian linear op on `scaled` (`w2_rows`). -/
theorem w2_fresh (asm : String → Prop) : freshGaussianLinear witnessConsts wA (fun _ => 1) asm w2Node gaussianEntries
    ⟨[fun N => ⌈N⌉₊], [scaled]⟩ (fun N => ⌈N⌉₊) := by
  refine ⟨_, _, _, _, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), fun N ω i j => N ^ (-1/2 : ℝ) * ω (⌈N⌉₊ + i, j),
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, one_pos, one_pos, one_pos, fun N _ => w2_rows N,
    fun N hN hN0 => ?_⟩
  · have hN' : 0 < N := by linarith
    have hf : (fans w2Node.op.op).1 = Mlp2.width 1 := rfl
    simp only [hf, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
      le_refl, and_true, witnessConsts]
    refine ⟨Nat.ceil_pos.mpr (by linarith), Nat.le_ceil N, ?_, ?_⟩
    · linarith [Nat.ceil_lt_add_one hN'.le]
    · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
      norm_num

/-- **`W_h2`'s mixing law has `E v² ≤ 12 (E v)²`**: with `g_l ~ N(0, c)` the hidden entries and `k = N^(-1/2)`,
    `v = k⁴ ∑ relu(g_l)²` has mean `k⁴ n c/2`, and `v² ≤ k⁸ n ∑ g_l⁴` (Cauchy–Schwarz, `relu(g)⁴ ≤ g⁴`) of mean
    `3 k⁸ n² c²` (the Gaussian fourth moment). -/
theorem mix2_moments (N : ℝ) :
    ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂mix2 N ≤ ENNReal.ofReal 12 * (∫⁻ v, ENNReal.ofReal v ∂mix2 N) ^ 2 := by
  set n := ⌈N⌉₊
  set k : ℝ := N ^ (-1/2 : ℝ)
  set c : NNReal := ((n : ℝ) / N).toNNReal
  set Y : Fin n → WΩ → ℝ := fun l ω => Ops.relu (hidden N ω l) ^ 2
  set q : WΩ → ℝ := fun ω => k ^ 4 * ∑ l, Y l ω
  set B : WΩ → ℝ := fun ω => k ^ 8 * (n * ∑ l : Fin n, hidden N ω l ^ 4)
  have hY0 : ∀ l ω, 0 ≤ Y l ω := fun _ _ => sq_nonneg _
  have hq0 : ∀ ω, 0 ≤ q ω := fun ω => mul_nonneg (by positivity) (Finset.sum_nonneg fun l _ => hY0 l ω)
  have hqm : Measurable q := (Finset.measurable_sum (f := Y) _ fun l _ =>
    (measurable_relu.comp (hidden_measurable N l)).pow_const 2).const_mul _
  have hmix : mix2 N = gaussianEntries.map fun ω => (q ω).toNNReal := by
    unfold mix2
    congr 1
    funext ω
    simp only [q, Y, scaled_hidden, Ops.scaleBy, Finset.mul_sum]
    exact congrArg Real.toNNReal (Finset.sum_congr rfl fun l _ => by ring)
  have hlaw : ∀ l : Fin n, HasLaw (fun ω => hidden N ω l) (gaussianReal 0 c) gaussianEntries :=
    fun l => hidden_hasLaw l.2
  have hYi : ∀ l, Integrable (Y l) gaussianEntries := fun l =>
    (hlaw l).integrable_comp (f := fun z => Ops.relu z ^ 2) (reluMoments.upper c).1
  have hEY : ∀ l, ∫ ω, Y l ω ∂gaussianEntries = c * (1 / 2) := fun l =>
    ((hlaw l).integral_comp (f := fun z => Ops.relu z ^ 2) (measurable_relu.pow_const 2).aestronglyMeasurable).trans
      (gaussian_relu_sq c)
  have hz4 : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 c) :=
    (Limits.integrable_abs_pow_gaussian 4 c).congr (Filter.Eventually.of_forall fun z => Even.pow_abs ⟨2, rfl⟩ z)
  have h4i : ∀ l : Fin n, Integrable (fun ω => hidden N ω l ^ 4) gaussianEntries := fun l =>
    (hlaw l).integrable_comp (f := fun z : ℝ => z ^ 4) hz4
  have hE4 : ∀ l : Fin n, ∫ ω, hidden N ω l ^ 4 ∂gaussianEntries = 3 * (c : ℝ) ^ 2 := fun l =>
    ((hlaw l).integral_comp (f := fun z : ℝ => z ^ 4) (measurable_id.pow_const 4).aestronglyMeasurable).trans
      (Limits.integral_pow_four_gaussianReal c)
  have hqi : Integrable q gaussianEntries := (integrable_finsetSum _ fun l _ => hYi l).const_mul _
  have hEq : ∫ ω, q ω ∂gaussianEntries = k ^ 4 * (n * (c * (1 / 2))) := by
    simp only [q]
    rw [integral_const_mul, integral_finsetSum _ fun l _ => hYi l]
    simp [hEY]
  have hBi : Integrable B gaussianEntries := ((integrable_finsetSum _ fun l _ => h4i l).const_mul _).const_mul _
  have hEB : ∫ ω, B ω ∂gaussianEntries = k ^ 8 * (n * (n * (3 * (c : ℝ) ^ 2))) := by
    simp only [B]
    rw [integral_const_mul, integral_const_mul, integral_finsetSum _ fun l _ => h4i l]
    simp [hE4]
  have hqB : ∀ ω, q ω ^ 2 ≤ B ω := fun ω => by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun l => Y l ω) fun _ => 1
    simp only [mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hcs
    have hY4 : ∀ l, Y l ω ^ 2 ≤ hidden N ω l ^ 4 := fun l => by
      have h := relu_sq_add (hidden N ω l)
      have hr : Y l ω ≤ hidden N ω l ^ 2 := by nlinarith [sq_nonneg (Ops.relu (-hidden N ω l))]
      calc Y l ω ^ 2 ≤ (hidden N ω l ^ 2) ^ 2 := pow_le_pow_left₀ (hY0 l ω) hr 2
        _ = hidden N ω l ^ 4 := by ring
    calc q ω ^ 2 = k ^ 8 * (∑ l, Y l ω) ^ 2 := by ring
      _ ≤ k ^ 8 * (n * ∑ l, Y l ω ^ 2) := mul_le_mul_of_nonneg_left (hcs.trans_eq (mul_comm _ _)) (by positivity)
      _ ≤ B ω := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l _ => hY4 l)
        (Nat.cast_nonneg _)) (by positivity)
  have hg := hqm.real_toNNReal
  rw [hmix, lintegral_map (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal hg,
    lintegral_map measurable_coe_nnreal_real.ennreal_ofReal hg]
  simp only [Real.coe_toNNReal _ (hq0 _)]
  rw [← ofReal_integral_eq_lintegral_ofReal hqi (Filter.Eventually.of_forall hq0)]
  calc ∫⁻ ω, ENNReal.ofReal (q ω ^ 2) ∂gaussianEntries ≤ ∫⁻ ω, ENNReal.ofReal (B ω) ∂gaussianEntries :=
        lintegral_mono fun ω => ENNReal.ofReal_le_ofReal (hqB ω)
    _ = ENNReal.ofReal (∫ ω, B ω ∂gaussianEntries) := (ofReal_integral_eq_lintegral_ofReal hBi
        (Filter.Eventually.of_forall fun ω => (sq_nonneg _).trans (hqB ω))).symm
    _ = ENNReal.ofReal 12 * ENNReal.ofReal (∫ ω, q ω ∂gaussianEntries) ^ 2 := by
        rw [← ENNReal.ofReal_pow (integral_nonneg hq0), ← ENNReal.ofReal_mul (by norm_num), hEB, hEq]
        congr 1
        ring

/-- The tanh's mixing condition on `W_h2`'s output: `E_ρ v² ≤ 12 M E_ρ v` with `M = E_ρ v` its expected mean
    square (`ems_gaussMix`). -/
theorem hidden2_mix {N : ℝ} (hN : 1 ≤ N) :
    witnessTanh.mix (ems gaussianEntries (fun N => ⌈N⌉₊) hidden2 N) (mix2 N) := by
  have hd : 0 < ⌈N⌉₊ := Nat.ceil_pos.mpr (by linarith)
  have hM := ems_gaussMix hd (fun i hi => hidden2_hasLaw hi) (linear_ems (kf := fun _ => 1) (w2_rows N)).1
  show _ ≤ ENNReal.ofReal (12 * _) * _
  rw [ENNReal.ofReal_mul (by norm_num), hM, mul_assoc, ← sq]
  exact mix2_moments N

/-- The input's certificate: all ones, exactly Θ(1). -/
def witnessEnv : List Cert := [⟨Exp.one, 1, some 1, 1, []⟩]

/-- The abstract values: Θ(1) up to the residual sum (two-sided except the sum: no input dominates the other), then
    Θ(N^(-1/2)) two-sided from the scale on (the tanh's constants `[1/146, 2]`: `1/(1 + 3·12·2)` of the lower). -/
noncomputable def witnessFinal : List (Except String Cert) :=
  [.ok ⟨Exp.one, 1, some 1, 1, []⟩, .ok ⟨Exp.one, 2, some 1, 1, []⟩, .ok ⟨Exp.one, 1, some (1 / 2), 1, []⟩,
    .ok ⟨Exp.one, 6, none, 1, []⟩, .ok ⟨Mlp2.width (-1/2), 1, some (1 / 2), 1, []⟩,
    .ok ⟨Mlp2.width (-1/2), 2, some (1 / 2), 1, []⟩, .ok ⟨Mlp2.width (-1/2), 2, some (1 / 146), 1, []⟩]

/-- The executed tensors, each of size `⌈N⌉`. -/
noncomputable def witnessNet : Net WΩ where
  dim _ N := ⌈N⌉₊
  val
    | 0 => fun _ _ _ => 1
    | 1 => hidden
    | 2 => act1
    | 3 => fun N ω => addNode.exec N ω [act1 N ω, hidden N ω]
    | 4 => scaled
    | 5 => hidden2
    | _ => fun N ω => (actAt witnessTanh "h2" 5).exec N ω [hidden2 N ω]

theorem witness_certRun : certRun witnessEnv witnessNodes = some witnessFinal := by
  have h1 : witnessNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h2 : (actAt reluMoments "h1" 1).rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h3 : addNode.rule.rule [Exp.one, Exp.one] = some Exp.one := by decide +kernel
  have h4 : scaleNode.rule.rule [Exp.one] = some (Mlp2.width (-1/2)) := by decide +kernel
  have h5 : w2Node.rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)) := by decide +kernel
  have h6 : (actAt witnessTanh "h2" 5).rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)) := by decide +kernel
  have hs1 : witnessNode.stated = [] := by decide
  have hs2 : (actAt reluMoments "h1" 1).stated = [] := by decide
  have hs3 : addNode.stated = [] := by decide
  have hs4 : scaleNode.stated = [] := by decide
  have hs5 : w2Node.stated = [] := by decide
  have hs6 : (actAt witnessTanh "h2" 5).stated = [] := by decide
  have t1 : witnessNode.transfer [.ok ⟨Exp.one, 1, some 1, 1, []⟩] = .ok ⟨Exp.one, 2, some 1, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h1, hs1, Option.map_some]
      norm_num [Cert.of, witnessNode, linearκ, witnessConsts])
  have t2 : (actAt reluMoments "h1" 1).transfer [.ok ⟨Exp.one, 2, some 1, 1, []⟩] = .ok ⟨Exp.one, 1, some 2⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h2, hs2, Option.map_some]
      norm_num [Cert.of, actAt, actκ, reluMoments])
  have t3 : addNode.transfer [.ok ⟨Exp.one, 1, some 2⁻¹, 1, []⟩, .ok ⟨Exp.one, 2, some 1, 1, []⟩] =
      .ok ⟨Exp.one, 6, none, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_, _]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h3, hs3, Option.map_some]
      norm_num [Cert.of, addNode, addκ, addLo])
  have t4 : scaleNode.transfer [.ok ⟨Exp.one, 1, some 2⁻¹, 1, []⟩] =
      .ok ⟨Mlp2.width (-1/2), 1, some 2⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h4, hs4, Option.map_some]
      norm_num [Cert.of, scaleNode, scaleκ])
  have t5 : w2Node.transfer [.ok ⟨Mlp2.width (-1/2), 1, some 2⁻¹, 1, []⟩] =
      .ok ⟨Mlp2.width (-1/2), 2, some 2⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h5, hs5, Option.map_some]
      norm_num [Cert.of, w2Node, linearκ, witnessConsts])
  have t6 : (actAt witnessTanh "h2" 5).transfer [.ok ⟨Mlp2.width (-1/2), 2, some 2⁻¹, 1, []⟩] =
      .ok ⟨Mlp2.width (-1/2), 2, some 146⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h6, hs6, Option.map_some]
      norm_num [Cert.of, actAt, actκ, witnessTanh, tanhMoments])
  have i1 : witnessNode.op.inputs = [0] := rfl
  have i2 : (actAt reluMoments "h1" 1).op.inputs = [1] := rfl
  have i3 : addNode.op.inputs = [2, 1] := rfl
  have i4 : scaleNode.op.inputs = [2] := rfl
  have i5 : w2Node.op.inputs = [4] := rfl
  have i6 : (actAt witnessTanh "h2" 5).op.inputs = [5] := rfl
  simpa [certRun, witnessEnv, witnessNodes, witnessFinal, propagateV, i1, i2, i3, i4, i5, i6, t1, t2, t3, t4, t5]
    using t6

/-- **The composition theorem is not vacuous**: on the width ray, the graph input → `W_h1` (fresh Gaussian) → ReLU,
    the residual sum of the ReLU and `W_h1`'s output, and ReLU → scale by N^(-1/2) → `W_h2` (fresh Gaussian) →
    tanh (on a Gaussian scale mixture of mixing-law moment ratio at most 12, `hidden2_mix`) runs to `witnessFinal`
    (every tensor known, exponents 0 then -1/2, two-sided except the sum), the hypotheses of `absint_of_kinds` hold
    with each node's precondition discharged, and its conclusion holds: every executed tensor lies within its
    certificate, and the exponents are `propagate`'s. -/
theorem absint_witness (asm : String → Prop) :
    certRun witnessEnv witnessNodes = some witnessFinal ∧
      (∀ i (hi : i < witnessFinal.length),
        ConcE wA (fun _ => 1) asm gaussianEntries (witnessNet.dim i) (witnessNet.val i) witnessFinal[i]) ∧
      ∃ es, propagate (witnessEnv.map (·.exp)) (witnessNodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) witnessFinal es := by
  have hlin := freshGaussianLinear_witness asm
  obtain ⟨hsound, hexp⟩ := absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (fun _ => zero_le_one)
    gaussianEntries witnessNet witnessNodes witnessEnv witnessFinal witness_certRun
    (fun i hi => by
      obtain rfl : i = 0 := by simpa [witnessEnv] using hi
      exact hlin.2.1)
    (fun k hk => by
      simp only [witnessNodes, List.length_cons, List.length_nil] at hk
      interval_cases k <;> exact fun _ _ => rfl)
    (fun k hk => by
      simp only [witnessNodes, List.length_cons, List.length_nil] at hk
      interval_cases k
      · exact ⟨_, linear_init_kindSound witnessConsts, hlin.1⟩
      · exact ⟨_, act_kindSound reluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
          fun N _ => Measure.dirac (⌈N⌉₊ / N).toNNReal, fun N _ i hi =>
            ⟨by rw [gaussMix_dirac]; exact hidden_hasLaw hi, fun _ => trivial⟩⟩
      · exact ⟨_, add_kindSound, _, _, rfl, rfl, rfl, rfl, rfl, fun N j =>
          ⟨(measurable_relu.comp (hidden_measurable N j)).aestronglyMeasurable,
            (hidden_measurable N j).aestronglyMeasurable⟩⟩
      · refine ⟨_, scale_kindSound _ _ _ _, _, _, Mlp2.width (-1/2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos,
          fun N hN _ => ?_⟩
        have hv : (2 : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1/2)) = -1 := by
          rw [val_wwidth]
          norm_num
        rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
        norm_num
      · exact ⟨_, linear_init_kindSound witnessConsts, w2_fresh asm⟩
      · exact ⟨_, act_kindSound witnessTanh, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun N _ => mix2 N,
          fun N hN i hi => ⟨hidden2_hasLaw hi, fun _ => hidden2_mix hN⟩⟩)
  exact ⟨witness_certRun, hsound, hexp fun v hv => by
    simp only [witnessFinal, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
