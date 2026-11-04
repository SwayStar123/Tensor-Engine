/- Non-vacuity of the composition theorem: a six-node graph on the width ray (a fresh Gaussian `W_h1` on an all-ones
   input, a ReLU on its output, their residual sum, a `scale` of the ReLU by N^(-1/2), a second fresh Gaussian `W_h2`
   on it and a SiLU (a bounded-input fn) on its output, a Gaussian scale mixture), every tensor known with explicit constants, the
   hypotheses of `absint_of_kinds` discharged by the per-kind obligations, so its conclusion holds there. -/
import TensorEngine.AbsInt.Kinds.Act
import TensorEngine.AbsInt.Kinds.Add
import TensorEngine.AbsInt.Kinds.Linear

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-- Known values pass `mapM id` unchanged. -/
theorem mapM_map_ok (cs : List Cert) : (cs.map Except.ok).mapM id = (.ok cs : Except String _) := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.map_cons, List.mapM_cons, ih]
    rfl

/-- On known inputs the transfer is the certificate. -/
theorem Node.transfer_of_certify {Ω : Type*} {n : Node Ω} {cs : List Cert} {c : Cert} (h : n.certify cs = some c) :
    n.transfer (cs.map .ok) = .ok c := by
  unfold Node.transfer
  rw [mapM_map_ok]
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

/-- The graph: tensor 0 the input, then `W_h1`, ReLU, the residual sum, the scale, `W_h2`, SiLU. -/
noncomputable def witnessNodes : List (Node WΩ) :=
  [witnessNode, actAt reluMoments "h1" 1, addNode, scaleNode, w2Node, actAt siluMoments "h2" 5]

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

/-- `W_h2`'s output entries are Gaussian scale mixtures, of mixing law that of `N^(-1) ‖scaled‖²`. -/
theorem hidden2_hasLaw {N : ℝ} {i : ℕ} (hi : i < ⌈N⌉₊) :
    HasLaw (fun ω => hidden2 N ω i) (gaussMix (gaussianEntries.map fun ω =>
      ((N ^ (-1/2 : ℝ)) ^ 2 * ∑ l : Fin ⌈N⌉₊, scaled N ω l ^ 2).toNNReal)) gaussianEntries := by
  have hG : HasLaw (fun ω (l : Fin ⌈N⌉₊) => ω (⌈N⌉₊ + i, l)) (Measure.pi fun _ => gaussianReal 0 1)
      gaussianEntries := (row_iIndep _ _).hasLaw_pi fun _ => coord_hasLaw _
  refine (hasLaw_gaussMix_of_indep hG (measurable_scaled N).aemeasurable (row2_indep N i) (N ^ (-1/2 : ℝ))).congr
    (Filter.Eventually.of_forall fun ω => ?_)
  simp [hidden2, w2Node, linearExec, hi]

/-- `W_h2` is a fresh Gaussian linear op on `scaled` (its rows' entries disjoint from the ones `scaled` reads). -/
theorem w2_fresh : freshGaussianLinear witnessConsts wA (fun _ => 1) w2Node gaussianEntries
    ⟨[fun N => ⌈N⌉₊], [scaled]⟩ (fun N => ⌈N⌉₊) := by
  let _ : MeasureSpace WΩ := ⟨gaussianEntries⟩
  have : IsProbabilityMeasure (volume : Measure WΩ) := (inferInstance : IsProbabilityMeasure gaussianEntries)
  refine ⟨_, _, _, _, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), fun N ω i j => N ^ (-1/2 : ℝ) * ω (⌈N⌉₊ + i, j),
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, one_pos, one_pos, one_pos,
    fun N hN => ⟨fun l => ?_, fun i => ?_⟩, fun N hN hN0 => ?_⟩
  · have hh := (hidden_hasLaw l.2).memLp (memLp_id_gaussianReal (μ := 0) (v := (⌈N⌉₊ / N).toNNReal) 2)
    refine (hh.const_mul (N ^ (-1/2 : ℝ))).of_le ((measurable_pi_apply l).comp (measurable_scaled N)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    have h := relu_sq_add (hidden N ω l)
    have hr : |Ops.relu (hidden N ω l)| ≤ |hidden N ω l| :=
      sq_le_sq.mp (by nlinarith [sq_nonneg (Ops.relu (-hidden N ω l))])
    simp only [scaled_hidden, Ops.scaleBy, Real.norm_eq_abs, abs_mul]
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left hr (abs_nonneg _)
  · obtain ⟨hL2, hmean, hvar, -⟩ := gaussian_row_hypotheses (n := ⌈N⌉₊) 1 0
      (fun (l : Fin ⌈N⌉₊) (ω : WΩ) => ω (⌈N⌉₊ + i, l)) 0 (fun _ => coord_hasLaw _) (row_iIndep _ _)
    have horth := uncorrelated_of_iIndepFun _ hL2 (row_iIndep _ _) hmean
    refine ⟨fun l => (hL2 l).const_mul _, fun l l' h => ?_, fun l => ?_,
      (row2_indep N i).comp (φ := fun g l => N ^ (-1/2 : ℝ) * g l)
        (Measurable.of_eval fun _ => (measurable_pi_apply _).const_mul _) measurable_id⟩
    · simp only [mul_mul_mul_comm, integral_const_mul]
      rw [show (∫ ω, ω (⌈N⌉₊ + i.val, l.val) * ω (⌈N⌉₊ + i.val, l'.val) ∂gaussianEntries) = 0 from horth l l' h,
        mul_zero]
    · simp only [mul_pow, integral_const_mul]
      rw [show (∫ ω, ω (⌈N⌉₊ + i.val, l.val) ^ 2 ∂gaussianEntries) = 1 from (hvar l).trans NNReal.coe_one, mul_one]
  · have hN' : 0 < N := by linarith
    have hf : (fans w2Node.op.op).1 = Mlp2.width 1 := rfl
    simp only [hf, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
      le_refl, and_true, witnessConsts]
    refine ⟨Nat.ceil_pos.mpr (by linarith), Nat.le_ceil N, ?_, ?_⟩
    · linarith [Nat.ceil_lt_add_one hN'.le]
    · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
      norm_num

/-- The input's certificate: all ones, exactly Θ(1). -/
def witnessEnv : List Cert := [⟨Exp.one, 1, some 1, 1, []⟩]

/-- The abstract values: Θ(1) up to the residual sum (two-sided except the sum: no input dominates the other), then
    Θ(N^(-1/2)) two-sided from the scale on (the SiLU's constants `[1/8, 1]`). -/
noncomputable def witnessFinal : List (Except String Cert) :=
  [.ok ⟨Exp.one, 1, some 1, 1, []⟩, .ok ⟨Exp.one, 2, some 1, 1, []⟩, .ok ⟨Exp.one, 1, some (1 / 2), 1, []⟩,
    .ok ⟨Exp.one, 6, none, 1, []⟩, .ok ⟨Mlp2.width (-1/2), 1, some (1 / 2), 1, []⟩,
    .ok ⟨Mlp2.width (-1/2), 2, some (1 / 2), 1, []⟩, .ok ⟨Mlp2.width (-1/2), 1, some (1 / 8), 1, []⟩]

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
    | _ => fun N ω => (actAt siluMoments "h2" 5).exec N ω [hidden2 N ω]

theorem witness_certRun : certRun witnessEnv witnessNodes = some witnessFinal := by
  have h1 : witnessNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h2 : (actAt reluMoments "h1" 1).rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h3 : addNode.rule.rule [Exp.one, Exp.one] = some Exp.one := by decide +kernel
  have h4 : scaleNode.rule.rule [Exp.one] = some (Mlp2.width (-1/2)) := by decide +kernel
  have h5 : w2Node.rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)) := by decide +kernel
  have h6 : (actAt siluMoments "h2" 5).rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)) := by decide +kernel
  have t1 : witnessNode.transfer [.ok ⟨Exp.one, 1, some 1, 1, []⟩] = .ok ⟨Exp.one, 2, some 1, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h1, Option.map_some]
      norm_num [Cert.of, witnessNode, linearκ, witnessConsts])
  have t2 : (actAt reluMoments "h1" 1).transfer [.ok ⟨Exp.one, 2, some 1, 1, []⟩] = .ok ⟨Exp.one, 1, some 2⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h2, Option.map_some]
      norm_num [Cert.of, actAt, actκ, reluMoments])
  have t3 : addNode.transfer [.ok ⟨Exp.one, 1, some 2⁻¹, 1, []⟩, .ok ⟨Exp.one, 2, some 1, 1, []⟩] =
      .ok ⟨Exp.one, 6, none, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_, _]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h3, Option.map_some]
      norm_num [Cert.of, addNode, addκ, addLo])
  have t4 : scaleNode.transfer [.ok ⟨Exp.one, 1, some 2⁻¹, 1, []⟩] =
      .ok ⟨Mlp2.width (-1/2), 1, some 2⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h4, Option.map_some]
      norm_num [Cert.of, scaleNode, scaleκ])
  have t5 : w2Node.transfer [.ok ⟨Mlp2.width (-1/2), 1, some 2⁻¹, 1, []⟩] =
      .ok ⟨Mlp2.width (-1/2), 2, some 2⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h5, Option.map_some]
      norm_num [Cert.of, w2Node, linearκ, witnessConsts])
  have t6 : (actAt siluMoments "h2" 5).transfer [.ok ⟨Mlp2.width (-1/2), 2, some 2⁻¹, 1, []⟩] =
      .ok ⟨Mlp2.width (-1/2), 1, some 8⁻¹, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h6, Option.map_some]
      norm_num [Cert.of, actAt, actκ, siluMoments])
  have i1 : witnessNode.op.inputs = [0] := rfl
  have i2 : (actAt reluMoments "h1" 1).op.inputs = [1] := rfl
  have i3 : addNode.op.inputs = [2, 1] := rfl
  have i4 : scaleNode.op.inputs = [2] := rfl
  have i5 : w2Node.op.inputs = [4] := rfl
  have i6 : (actAt siluMoments "h2" 5).op.inputs = [5] := rfl
  simpa [certRun, witnessEnv, witnessNodes, witnessFinal, propagateV, i1, i2, i3, i4, i5, i6, t1, t2, t3, t4, t5]
    using t6

/-- **The composition theorem is not vacuous**: on the width ray, the graph input → `W_h1` (fresh Gaussian) → ReLU,
    the residual sum of the ReLU and `W_h1`'s output, and ReLU → scale by N^(-1/2) → `W_h2` (fresh Gaussian) →
    SiLU (on a Gaussian scale mixture, no bound on its mixing law) runs to `witnessFinal` (every tensor known, exponents 0 then -1/2, two-sided
    except the sum), the hypotheses of `absint_of_kinds` hold with each node's precondition discharged, and its
    conclusion holds: every executed tensor lies within its certificate, and the exponents are `propagate`'s. -/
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
      · exact ⟨_, linear_init_kindSound witnessConsts, w2_fresh⟩
      · exact ⟨_, act_kindSound siluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, _, fun N _ i hi =>
          ⟨hidden2_hasLaw hi, fun _ => trivial⟩⟩)
  exact ⟨witness_certRun, hsound, hexp fun v hv => by
    simp only [witnessFinal, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
