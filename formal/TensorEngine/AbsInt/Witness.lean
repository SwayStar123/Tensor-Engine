/- Non-vacuity of the composition theorem: a seven-node graph on the width ray (a fresh Gaussian `W_h1` on an
   all-ones input, a ReLU on its output, a quarter of it, the residual sum of the two (the ReLU dominating, so
   two-sided), a `scale` of the sum by N^(-1/2), a second fresh Gaussian `W_h2` on it and a tanh on its output),
   every tensor known and two-sided with explicit constants and law facts propagated by the kinds' law maps (tanh's
   lower constant from the mixture law `linearLaw` gives `W_h2`'s output), the hypotheses of `absint_of_kinds`
   discharged by the kinds' preconditions, so its conclusion holds there. -/
import TensorEngine.AbsInt.Kinds.Act
import TensorEngine.AbsInt.Kinds.Add
import TensorEngine.AbsInt.Kinds.Linear

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-- The draw: iid N(0, 1) entries `ω (i, j)` (`gaussianEntries`). -/
abbrev WΩ := ℕ × ℕ → ℝ

/-- The witness's source blocks: `W_h1` draws the rows below `⌈N⌉`, `W_h2` the rest; no other source draws. -/
def witnessSrcBlocks (l : String) (N : ℝ) : Set (ℕ × ℕ) :=
  if l = "W_h1" then {q | q.1 < ⌈N⌉₊} else if l = "W_h2" then {q | ⌈N⌉₊ ≤ q.1} else ∅

theorem witnessSrcBlocks_disjoint (N : ℝ) (l l' : String) (h : l ≠ l') :
    Disjoint (witnessSrcBlocks l N) (witnessSrcBlocks l' N) := by
  unfold witnessSrcBlocks
  rw [Set.disjoint_left]
  intro q hq hq'
  split_ifs at hq hq' <;> subst_vars
  all_goals first | exact h rfl | exact hq | exact hq' | (simp only [Set.mem_ofPred_eq] at hq hq'; omega)

/-- The witness's source model: each weight draws its block's coordinates (`sources_of_blocks`). -/
@[instance_reducible]
def witnessSrc (l : String) (N : ℝ) : MeasurableSpace WΩ := coordSigma (witnessSrcBlocks l N)

theorem witnessSrc_sources : Sources witnessSrc gaussianEntries :=
  sources_of_blocks coord_iIndep witnessSrcBlocks witnessSrcBlocks_disjoint

/-- `linearExec`'s entries with weights `s G` are measurable where `G`'s and the input's are. -/
theorem measurable_linearExec {m d : ℝ → ℕ} {kf s : ℝ → ℝ} {G : ℝ → WΩ → ℕ → ℕ → ℝ} {x : ℝ → WΩ → ℕ → ℝ} (N : ℝ)
    (hG : ∀ i j, Measurable fun ω => G N ω i j) (hx : ∀ j, Measurable fun ω => x N ω j) (i : ℕ) :
    Measurable fun ω => linearExec m d kf (fun N ω i l => s N * G N ω i l) N ω [x N ω] i := by
  by_cases hi : i < m N
  · simp only [linearExec_gauss_apply hi]
    exact Finset.measurable_sum _ fun j _ => ((hG i j).const_mul _).mul (hx j)
  · simp [linearExec, hi]

/-- The witness `w`'s activation `name` on tensor `i` (an `act` op as in `Mlp2`), executed entrywise. -/
noncomputable def actAt {fn : String} (w : ActMoments fn) (name : String) (i : ℕ) : Node WΩ where
  op :=
    { op := { kind := "act", fn := fn, normKind := "-", inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1,
              outputName := name }
      inputs := [i], p := none, ctx := { assumptions := Mlp2.assumptions, exact := some Exp.one } }
  exec := fun _ _ xs j => w.φ ((xs.headD fun _ => 0) j)
  κ := actκ w
  law := actLaw w
  src := some []

/-- The residual sum of tensors 2 and 3 (an `add` op as in `Attn`), executed by `addExec`. -/
noncomputable def addNode : Node WΩ where
  op :=
    { op := { kind := "add", fn := "-", normKind := "-", inputSizes := [Mlp2.width 1, Mlp2.width 1],
              outputSize := Mlp2.width 1, outputName := "res" }
      inputs := [2, 3], p := none, ctx := { assumptions := Mlp2.assumptions, exact := some Exp.one } }
  exec := addExec
  κ := addκ wA fun _ => 1
  law := addLaw
  src := some []

/-- A `scale` `name` of tensor `i` by the multiplier `kf N` of factor `k`, executed by `Ops.scaleBy`, with
    `kf² = c N^(2k)` (constants `scaleκ c c 1`). -/
noncomputable def scaleAt (name : String) (i : ℕ) (k : Exp) (kf : ℝ → ℝ) (c : ℝ) : Node WΩ where
  op :=
    { op := { kind := "scale", fn := "-", normKind := "-", inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1,
              outputName := name }
      inputs := [i], p := none, ctx := { assumptions := Mlp2.assumptions, factor := some k, exact := some Exp.one } }
  exec := fun N _ xs j => Ops.scaleBy ((xs.headD fun _ => 0) j) (kf N)
  κ := scaleκ c c 1
  law := scaleLaw c
  src := some []

/-- A quarter of `W_h1`'s output (factor 1). -/
noncomputable def quarterNode : Node WΩ := scaleAt "quarter" 1 Exp.one (fun _ => 1 / 4) (1 / 16)

/-- The residual sum scaled by `N^(-1/2)` (factor `width^(-1/2)`). -/
noncomputable def scaleNode : Node WΩ := scaleAt "scaled" 4 (Mlp2.width (-1/2)) (fun N => N ^ (-1/2 : ℝ)) 1

/-- A second hidden linear op `W_h2` (`W_h1`'s scales) on tensor 5, its `⌈N⌉ × ⌈N⌉` weights
    `N^(-1/2) ω (⌈N⌉ + i, j)` from its own block. -/
noncomputable def w2Node : Node WΩ where
  op := (Mlp2.linear "W_h2" 5 (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width (-1/2)) (Mlp2.width (-1)) Exp.one).toFOp
  exec := linearExec (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun _ => 1) fun N ω i j => N ^ (-1/2 : ℝ) * ω (⌈N⌉₊ + i, j)
  κ := linearκ witnessConsts
  law := linearLaw witnessConsts
  src := some ["W_h2"]

/-- The graph: tensor 0 the input, then `W_h1`, ReLU, the quarter, the residual sum, the scale, `W_h2`, tanh. -/
noncomputable def witnessNodes : List (Node WΩ) :=
  [witnessNode, actAt reluMoments "h1" 1, quarterNode, addNode, scaleNode, w2Node, actAt tanhMoments "h2" 6]

noncomputable def hidden (N : ℝ) (ω : WΩ) : ℕ → ℝ := witnessNode.exec N ω [fun _ => 1]

noncomputable def act1 (N : ℝ) (ω : WΩ) : ℕ → ℝ := (actAt reluMoments "h1" 1).exec N ω [hidden N ω]

noncomputable def quarter (N : ℝ) (ω : WΩ) : ℕ → ℝ := quarterNode.exec N ω [hidden N ω]

noncomputable def res (N : ℝ) (ω : WΩ) : ℕ → ℝ := addNode.exec N ω [act1 N ω, quarter N ω]

noncomputable def scaled (N : ℝ) (ω : WΩ) : ℕ → ℝ := scaleNode.exec N ω [res N ω]

noncomputable def hidden2 (N : ℝ) (ω : WΩ) : ℕ → ℝ := w2Node.exec N ω [scaled N ω]

theorem hidden_measurable (N : ℝ) (i : ℕ) : Measurable fun ω => hidden N ω i :=
  measurable_linearExec (m := fun N => ⌈N⌉₊) (d := fun N => ⌈N⌉₊) (kf := fun _ => 1) (s := fun N => N ^ (-1/2 : ℝ))
    (G := fun _ ω i j => ω (i, j)) (x := fun _ _ _ => 1) N
    (fun _ _ => measurable_pi_apply _) (fun _ => measurable_const) i

theorem scaled_measurable (N : ℝ) (i : ℕ) : Measurable fun ω => scaled N ω i :=
  ((measurable_relu.comp (hidden_measurable N i)).add ((hidden_measurable N i).mul_const _)).mul_const _

theorem hidden2_measurable (N : ℝ) (i : ℕ) : Measurable fun ω => hidden2 N ω i :=
  measurable_linearExec (m := fun N => ⌈N⌉₊) (d := fun N => ⌈N⌉₊) (kf := fun _ => 1) (s := fun N => N ^ (-1/2 : ℝ))
    (G := fun N ω i j => ω (⌈N⌉₊ + i, j)) (x := scaled) N
    (fun _ _ => measurable_pi_apply _) (scaled_measurable N) i

/-- The input's certificate. -/
def witnessEnv : List Cert := [onesCert]

/-- The abstract values, all two-sided: Θ(1) up to the residual sum (lo = (√(1/2) − √(1/8))² = 1/8, the ReLU
    dominating the quarter), then Θ(N^(-1/2)) from the scale on; `W_h2`'s output a Gaussian mixture of ratio
    `2 · (771/8) / (1/8) = 1542` (`linearLaw`), so the tanh's lower constant is `1/(1 + 3·1542)` of its input's. -/
noncomputable def witnessFinal : List (Except String Cert) :=
  [.ok onesCert,
    .ok ⟨Exp.one, 2, some 1, 1, [], { q4 := some 12, gmix := some 2 }, some ["W_h1"]⟩,
    .ok ⟨Exp.one, 1, some (1 / 2), 1, [], { q4 := some 12 }, some ["W_h1"]⟩,
    .ok ⟨Exp.one, 1 / 8, some (1 / 16), 1, [], { q4 := some (3 / 64) }, some ["W_h1"]⟩,
    .ok ⟨Exp.one, 9 / 4, some (1 / 8), 1, [], { q4 := some (771 / 8) }, some ["W_h1"]⟩,
    .ok ⟨Mlp2.width (-1/2), 9 / 4, some (1 / 8), 1, [], { q4 := some (771 / 8) }, some ["W_h1"]⟩,
    .ok ⟨Mlp2.width (-1/2), 9 / 2, some (1 / 8), 1, [], { q4 := some (2313 / 2), gmix := some 1542 },
      some ["W_h2", "W_h1"]⟩,
    .ok ⟨Mlp2.width (-1/2), 9 / 2, some (1 / 37016), 1, [], { q4 := some (2313 / 2) }, some ["W_h2", "W_h1"]⟩]

/-- The executed tensors, each of size `⌈N⌉`. -/
noncomputable def witnessNet : Net WΩ where
  dim _ N := ⌈N⌉₊
  val
    | 0 => fun _ _ _ => 1
    | 1 => hidden
    | 2 => act1
    | 3 => quarter
    | 4 => res
    | 5 => scaled
    | 6 => hidden2
    | _ => fun N ω => (actAt tanhMoments "h2" 6).exec N ω [hidden2 N ω]

theorem witness_certRun : certRun witnessEnv witnessNodes = some witnessFinal := by
  have h1 : witnessNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h2 : (actAt reluMoments "h1" 1).rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h3 : quarterNode.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have h4 : addNode.rule.rule [Exp.one, Exp.one] = some Exp.one := by decide +kernel
  have h5 : scaleNode.rule.rule [Exp.one] = some (Mlp2.width (-1/2)) := by decide +kernel
  have h6 : w2Node.rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)) := by decide +kernel
  have h7 : (actAt tanhMoments "h2" 6).rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)) := by decide +kernel
  have hs1 : witnessNode.stated = [] := by decide
  have hs2 : (actAt reluMoments "h1" 1).stated = [] := by decide
  have hs3 : quarterNode.stated = [] := by decide
  have hs4 : addNode.stated = [] := by decide
  have hs5 : scaleNode.stated = [] := by decide
  have hs6 : w2Node.stated = [] := by decide
  have hs7 : (actAt tanhMoments "h2" 6).stated = [] := by decide
  have hle : Exp.le Exp.one Exp.one = true := by decide
  have hsq : ((√2)⁻¹ - (√8)⁻¹ : ℝ) ^ 2 = 1 / 8 := by
    have h8 : √(8 : ℝ) = 2 * √2 := by
      rw [show (8 : ℝ) = 2 ^ 2 * 2 by norm_num, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    rw [h8, show (√2)⁻¹ - (2 * √2)⁻¹ = (√2)⁻¹ / 2 by ring, div_pow, inv_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have t1 : witnessNode.transfer [.ok onesCert] =
      .ok ⟨Exp.one, 2, some 1, 1, [], { q4 := some 12, gmix := some 2 }, some ["W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, onesCert, h1, hs1, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, witnessNode, linearκ, linearLaw, witnessConsts])
  have t2 : (actAt reluMoments "h1" 1).transfer
      [.ok ⟨Exp.one, 2, some 1, 1, [], { q4 := some 12, gmix := some 2 }, some ["W_h1"]⟩] =
      .ok ⟨Exp.one, 1, some 2⁻¹, 1, [], { q4 := some 12 }, some ["W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h2, hs2, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, actAt, actκ, actLaw, reluMoments])
  have t3 : quarterNode.transfer
      [.ok ⟨Exp.one, 2, some 1, 1, [], { q4 := some 12, gmix := some 2 }, some ["W_h1"]⟩] =
      .ok ⟨Exp.one, 8⁻¹, some 16⁻¹, 1, [], { q4 := some (3 / 64) }, some ["W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h3, hs3, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, quarterNode, scaleAt, scaleκ, scaleLaw])
  have t4 : addNode.transfer [.ok ⟨Exp.one, 1, some 2⁻¹, 1, [], { q4 := some 12 }, some ["W_h1"]⟩,
      .ok ⟨Exp.one, 8⁻¹, some 16⁻¹, 1, [], { q4 := some (3 / 64) }, some ["W_h1"]⟩] =
      .ok ⟨Exp.one, 9 / 4, some 8⁻¹, 1, [], { q4 := some (771 / 8) }, some ["W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_, _]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h4, hs4, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, addNode, addκ, addLo, addLaw, hle, hsq])
  have t5 : scaleNode.transfer [.ok ⟨Exp.one, 9 / 4, some 8⁻¹, 1, [], { q4 := some (771 / 8) }, some ["W_h1"]⟩] =
      .ok ⟨Mlp2.width (-1/2), 9 / 4, some 8⁻¹, 1, [], { q4 := some (771 / 8) }, some ["W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h5, hs5, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, scaleNode, scaleAt, scaleκ, scaleLaw])
  have t6 : w2Node.transfer
      [.ok ⟨Mlp2.width (-1/2), 9 / 4, some 8⁻¹, 1, [], { q4 := some (771 / 8) }, some ["W_h1"]⟩] =
      .ok ⟨Mlp2.width (-1/2), 9 / 2, some 8⁻¹, 1, [], { q4 := some (2313 / 2), gmix := some 1542 },
        some ["W_h2", "W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h6, hs6, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, w2Node, linearκ, linearLaw, witnessConsts])
  have t7 : (actAt tanhMoments "h2" 6).transfer [.ok ⟨Mlp2.width (-1/2), 9 / 2, some 8⁻¹, 1, [],
      { q4 := some (2313 / 2), gmix := some 1542 }, some ["W_h2", "W_h1"]⟩] =
      .ok ⟨Mlp2.width (-1/2), 9 / 2, some 37016⁻¹, 1, [], { q4 := some (2313 / 2) }, some ["W_h2", "W_h1"]⟩ :=
    Node.transfer_of_certify (cs := [_]) (by
      simp only [Node.certify, List.map_cons, List.map_nil, h7, hs7, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, List.eraseDups_cons, List.eraseDups_nil, actAt, actκ, actLaw, tanhMoments])
  have i1 : witnessNode.op.inputs = [0] := rfl
  have i2 : (actAt reluMoments "h1" 1).op.inputs = [1] := rfl
  have i3 : quarterNode.op.inputs = [1] := rfl
  have i4 : addNode.op.inputs = [2, 3] := rfl
  have i5 : scaleNode.op.inputs = [4] := rfl
  have i6 : w2Node.op.inputs = [5] := rfl
  have i7 : (actAt tanhMoments "h2" 6).op.inputs = [6] := rfl
  simpa [certRun, witnessEnv, witnessNodes, witnessFinal, propagateV, i1, i2, i3, i4, i5, i6, i7, t1, t2, t3, t4, t5,
    t6] using t7

/-- `W_h2` is a fresh Gaussian linear op on `scaled`: its rows are its block's coordinates. -/
theorem w2_fresh (asm : String → Prop) : freshGaussianLinear witnessConsts wA (fun _ => 1) asm witnessSrc w2Node
    gaussianEntries ⟨[fun N => ⌈N⌉₊], [scaled]⟩ (fun N => ⌈N⌉₊) := by
  refine ⟨_, _, _, _, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), fun N ω i j => ω (⌈N⌉₊ + i, j), "W_h2",
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance, one_pos, one_pos,
    one_pos, fun N _ => gaussRows_coords (B := witnessSrcBlocks) (fun N i l => (⌈N⌉₊ + i, l))
      (fun i l l' h => Fin.ext (by simpa using h)) fun i _ l _ => by
        simp only [witnessSrcBlocks, String.reduceEq, ↓reduceIte, Set.mem_ofPred_eq]
        exact Nat.le_add_right _ _, rfl,
    fun N hN hN0 => ?_⟩
  have hN' : 0 < N := by linarith
  have hf : (fans w2Node.op.op).1 = Mlp2.width 1 := rfl
  simp only [hf, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
    le_refl, and_true, witnessConsts]
  refine ⟨Nat.ceil_pos.mpr (by linarith), Nat.le_ceil N, ?_, ?_⟩
  · linarith [Nat.ceil_lt_add_one hN'.le]
  · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
    norm_num

/-- **The composition theorem is not vacuous**: on the width ray, the graph input → `W_h1` (fresh Gaussian) → ReLU,
    a quarter of `W_h1`'s output, the residual sum of the two (two-sided: the ReLU dominates), the sum → scale by
    N^(-1/2) → `W_h2` (fresh Gaussian, its output a Gaussian mixture by `linearLaw`) → tanh runs to `witnessFinal`
    (every tensor known, two-sided, exponents 0 then -1/2), the hypotheses of `absint_of_kinds` hold in the source
    model `witnessSrc` with each node's precondition its kind's, and its conclusion holds: every executed tensor lies
    within its certificate with its law facts and sources, and the exponents are `propagate`'s. -/
theorem absint_witness (asm : String → Prop) :
    certRun witnessEnv witnessNodes = some witnessFinal ∧
      (∀ i (hi : i < witnessFinal.length),
        ConcE wA (fun _ => 1) asm witnessSrc gaussianEntries (witnessNet.dim i) (witnessNet.val i) witnessFinal[i]) ∧
      ∃ es, propagate (witnessEnv.map (·.exp)) (witnessNodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) witnessFinal es := by
  obtain ⟨hlin, hin⟩ := freshGaussianLinear_gaussian (n := witnessNode) (B := witnessSrcBlocks) asm
    witnessSrcBlocks_disjoint (fun N i j hi _ => by simp [witnessSrcBlocks, hi]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
  obtain ⟨hsound, hexp⟩ := absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (S := witnessSrc)
    (fun _ => zero_le_one) gaussianEntries witnessNet witnessNodes witnessEnv witnessFinal witness_certRun
    (fun i hi => by
      obtain rfl : i = 0 := by simpa [witnessEnv] using hi
      exact hin)
    (fun k hk => by
      simp only [witnessNodes, List.length_cons, List.length_nil] at hk
      interval_cases k <;> exact fun _ _ => rfl)
    (fun k hk => by
      simp only [witnessNodes, List.length_cons, List.length_nil] at hk
      interval_cases k
      · exact ⟨_, linear_init_kindSound witnessConsts, hlin⟩
      · exact ⟨_, act_kindSound reluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
          fun N j => (hidden_measurable N j).aestronglyMeasurable⟩
      · refine ⟨_, scale_kindSound _ _ _ _, _, _, Exp.one, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by norm_num,
          fun N hN _ => ?_⟩
        simp only [val_one, mul_zero, Real.rpow_zero]
        norm_num
      · exact ⟨_, add_kindSound, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun N j =>
          ⟨(measurable_relu.comp (hidden_measurable N j)).aestronglyMeasurable,
            ((hidden_measurable N j).mul_const _).aestronglyMeasurable⟩⟩
      · refine ⟨_, scale_kindSound _ _ _ _, _, _, Mlp2.width (-1/2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
          one_pos, fun N hN _ => ?_⟩
        have hv : (2 : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1/2)) = -1 := by
          rw [val_wwidth]
          norm_num
        rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
        norm_num
      · exact ⟨_, linear_init_kindSound witnessConsts, w2_fresh asm⟩
      · exact ⟨_, act_kindSound tanhMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
          fun N j => (hidden2_measurable N j).aestronglyMeasurable⟩)
  exact ⟨witness_certRun, hsound, hexp fun v hv => by
    simp only [witnessFinal, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
