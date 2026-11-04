/- Non-vacuity of the composition theorem: a three-node graph on the width ray (a fresh Gaussian `W_h1` on an
   all-ones input, a ReLU on its output, their residual sum), every tensor known with explicit constants, the
   hypotheses of `absint_of_kinds` discharged by the per-kind obligations, so its conclusion holds there. -/
import TensorEngine.AbsInt.Kinds.Linear
import TensorEngine.AbsInt.Kinds.Act
import TensorEngine.AbsInt.Kinds.Add
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence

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

/-- A row of `n` scaled iid standard Gaussians sums to a centred Gaussian of variance `n c²`. -/
theorem hasLaw_row_sum (i n : ℕ) (c : ℝ) :
    HasLaw (fun ω : WΩ => ∑ j : Fin n, c * ω (i, j)) (gaussianReal 0 (n * c ^ 2).toNNReal) gaussianEntries := by
  set X : Fin n → WΩ → ℝ := fun j ω => c * ω (i, j)
  have hlaw : ∀ j, HasLaw (X j) (gaussianReal 0 (.mk (c ^ 2) (sq_nonneg _) * 1)) gaussianEntries := fun j => by
    simpa [X] using gaussianReal_const_mul
      (⟨(measurable_pi_apply (i, (j : ℕ))).aemeasurable, Measure.infinitePi_map_eval _ _⟩ :
        HasLaw (fun ω : WΩ => ω (i, j)) (gaussianReal 0 1) gaussianEntries) c
  have hind : iIndepFun X gaussianEntries :=
    ((iIndepFun_infinitePi (P := fun _ => gaussianReal 0 1) (X := fun _ => id) fun _ => measurable_id).precomp
      (g := fun j : Fin n => (i, (j : ℕ))) fun j j' h => Fin.ext (by simpa using h)).comp
      (fun _ x => c * x) fun _ => measurable_const_mul c
  have hL2 : ∀ j, MemLp (X j) 2 gaussianEntries := fun j => (hlaw j).hasGaussianLaw.memLp_two
  have hY := hind.hasGaussianLaw_fun_sum fun j => (hlaw j).hasGaussianLaw
  have hmean : ∫ ω, ∑ j, X j ω ∂gaussianEntries = 0 := by
    rw [integral_finsetSum _ fun j _ => (hL2 j).integrable one_le_two]
    exact Finset.sum_eq_zero fun j _ => by rw [(hlaw j).integral_eq, integral_id_gaussianReal]
  have hvar : Var[fun ω => ∑ j, X j ω; gaussianEntries] = n * c ^ 2 := by
    rw [show (fun ω => ∑ j, X j ω) = ∑ j, X j from (Finset.sum_fn _ _).symm,
      IndepFun.variance_sum (fun j _ => hL2 j) fun j _ j' _ h => hind.indepFun h]
    simp [fun j => (hlaw j).variance_eq, variance_id_gaussianReal]
  exact ⟨hY.aemeasurable, by rw [hY.map_eq_gaussianReal, hmean, hvar]⟩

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
  have h := hasLaw_row_sum i ⌈N⌉₊ (N ^ (-1/2 : ℝ))
  rw [hc, ← div_eq_mul_inv] at h
  simpa only [hidden_apply hi] using h

theorem hidden_measurable (N : ℝ) (i : ℕ) : Measurable fun ω => hidden N ω i := by
  by_cases hi : i < ⌈N⌉₊
  · simp only [hidden_apply hi]
    exact Finset.measurable_sum _ fun j _ => (measurable_pi_apply _).const_mul _
  · simp [hidden, witnessNode, linearExec, hi]

/-- `Mlp2`'s ReLU `h1` on tensor 1, executed entrywise. -/
noncomputable def reluNode : Node WΩ where
  op := (Mlp2.relu "h1" 1 (Mlp2.width 1)).toFOp
  exec := fun _ _ xs i => reluMoments.φ ((xs.headD fun _ => 0) i)
  κ := actκ reluMoments

/-- The residual sum of tensors 2 and 1 (an `add` op as in `Attn`), executed by `addExec`. -/
noncomputable def addNode : Node WΩ where
  op :=
    { op := { kind := "add", fn := "-", normKind := "-", inputSizes := [Mlp2.width 1, Mlp2.width 1],
              outputSize := Mlp2.width 1, outputName := "res" }
      inputs := [2, 1], p := none, ctx := { assumptions := Mlp2.assumptions, exact := some Exp.one } }
  exec := addExec
  κ := addκ

/-- The graph: tensor 0 the input, then `W_h1`, ReLU, the residual sum. -/
noncomputable def witnessNodes : List (Node WΩ) := [witnessNode, reluNode, addNode]

/-- The input's certificate: all ones, exactly Θ(1). -/
def witnessEnv : List Cert := [⟨Exp.one, 1, some 1, 1, []⟩]

/-- The abstract values: every tensor Θ(1), two-sided except the sum (no input dominates the other). -/
noncomputable def witnessFinal : List (Except String Cert) :=
  [.ok ⟨Exp.one, 1, some 1, 1, []⟩, .ok ⟨Exp.one, 2, some 1, 1, []⟩, .ok ⟨Exp.one, 1, some (1 / 2), 1, []⟩,
    .ok ⟨Exp.one, 6, none, 1, []⟩]

/-- The executed tensors, each of size `⌈N⌉`. -/
noncomputable def witnessNet : Net WΩ where
  dim _ N := ⌈N⌉₊
  val
    | 0 => fun _ _ _ => 1
    | 1 => hidden
    | 2 => fun N ω => reluNode.exec N ω [hidden N ω]
    | _ => fun N ω => addNode.exec N ω [reluNode.exec N ω [hidden N ω], hidden N ω]

theorem witness_certRun : certRun witnessEnv witnessNodes = some witnessFinal := by
  have h1 : witnessNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h2 : reluNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h3 : addNode.rule.rule [Exp.one, Exp.one] = some Exp.one := by decide +kernel
  have t1 : witnessNode.transfer [.ok ⟨Exp.one, 1, some 1, 1, []⟩] = .ok ⟨Exp.one, 2, some 1, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h1, Option.map_some]
      norm_num [Cert.of, witnessNode, linearκ, witnessConsts])
  have t2 : reluNode.transfer [.ok ⟨Exp.one, 2, some 1, 1, []⟩] = .ok ⟨Exp.one, 1, some (1 / 2), 1, []⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h2, Option.map_some]
      norm_num [Cert.of, reluNode, actκ, reluMoments])
  have t3 : addNode.transfer [.ok ⟨Exp.one, 1, some (1 / 2), 1, []⟩, .ok ⟨Exp.one, 2, some 1, 1, []⟩] =
      .ok ⟨Exp.one, 6, none, 1, []⟩ :=
    Node.transfer_of_certify (cs := [_, _]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h3, Option.map_some]
      norm_num [Cert.of, addNode, addκ, addLo])
  have i1 : witnessNode.op.inputs = [0] := rfl
  have i2 : reluNode.op.inputs = [1] := rfl
  have i3 : addNode.op.inputs = [2, 1] := rfl
  simpa [certRun, witnessEnv, witnessNodes, witnessFinal, propagateV, i1, i2, i3, t1, t2] using t3

/-- **The composition theorem is not vacuous**: on the width ray, the graph input → `W_h1` (fresh Gaussian) → ReLU,
    plus the residual sum of the ReLU and `W_h1`'s output, runs to `witnessFinal` (every tensor known, Θ(1), two-sided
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
      · refine ⟨_, act_kindSound reluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
          fun N => (⌈N⌉₊ / N).toNNReal, fun N i hi => hidden_hasLaw hi⟩
      · exact ⟨_, add_kindSound, _, _, rfl, rfl, rfl, rfl, rfl, fun N j =>
          ⟨(measurable_relu.comp (hidden_measurable N j)).aestronglyMeasurable,
            (hidden_measurable N j).aestronglyMeasurable⟩⟩)
  exact ⟨witness_certRun, hsound, hexp fun v hv => by
    simp only [witnessFinal, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
