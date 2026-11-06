/- Non-vacuity of the step theorem with a live parameter: a two-node graph on the width ray (`W_h1` declaring the
   "independent" update structure, with fresh Gaussian init weights and an independent Gaussian update of variance
   N^(-2) on an unchanged all-ones input, then a stop_gradient), every step value known, `W_h1`'s output changed with
   a two-sided Θ(N^(-1/2)) change, the hypotheses of `absint_step_of_kinds` discharged by `linear_step_kindSound` and
   `identity_stepKindSound`, so its conclusion holds there; the aligned one (`absint_step_witness_aligned`):
   `W_h1` declaring "aligned" updates with SGD's update shape `δ x0ᵀ` on the all-ones input, a two-sided Θ(1) change;
   and that change through a `scale` (`absint_step_witness_chain`). -/
import TensorEngine.AbsInt.Kinds.StepAligned
import TensorEngine.Proofs.RuleCheck.ConcreteRule

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-- The width `⌈N⌉`. -/
noncomputable abbrev wdim : ℝ → ℕ := fun N => ⌈N⌉₊

/-- `freshGaussianLinear_gaussian` in the source model `witnessSrc`. -/
theorem linear_pre (asm : String → Prop) {n : Node (ℕ × ℕ → ℝ)} {mu g : Option Exp}
    (hp : n.op.p = some ⟨some (Mlp2.width (-1/2)), mu, g⟩) (hng : pretrainedShape n.op.p = false)
    (hf : n.op.ctx.factor = some Exp.one) (hcoh : initCoherent n.op.op n.op.ctx.assumptions = false)
    (hfan : (fans n.op.op).1 = Mlp2.width 1) (hexec : n.exec = witnessNode.exec) (hκ : n.κ = linearκ witnessConsts)
    (hlaw : n.law = linearLaw witnessConsts true) (hpn : n.op.op.paramName = some "W_h1") :
    freshGaussianLinear witnessConsts true wA (fun _ => 1) asm witnessSrc n gaussianEntries ⟨[wdim], [fun _ _ _ => 1]⟩
      wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (fun _ _ _ => 1) onesCert :=
  ⟨freshGaussianLinear_gaussian asm witnessBlocks_disjoint (fun N i j hi _ => by simp [witnessBlocks, hi]) hp hng
    hf hcoh hfan hexec hκ hlaw hpn _, onesCert_conc asm _⟩

/-- The update: `W_h1`'s entry `j` is `N^(-1) ω (⌈N⌉ + j, 0)`, at coordinates `W_h1`'s init weights do not read. -/
noncomputable def stepUpdate : Update (ℕ × ℕ → ℝ) where
  size _ N := ⌈N⌉₊ * ⌈N⌉₊
  val _ N ω j := N ^ (-1 : ℝ) * ω (⌈N⌉₊ + j, 0)

/-- The declaration: `W_h1`'s Gaussian moments of exponent `width (-1)` (its `mu`), the second with constant 1, the
    fourth with 3 (`E Z⁴ = 3 (E Z²)²`); no cross terms. -/
noncomputable def stepDecl : UpdateDecl where
  moment p k := if p = "W_h1" then if k = 2 then some (Mlp2.width (-1), 1) else if k = 4 then
    some (Mlp2.width (-1), 3) else none else none
  cross _ _ := none

/-- `Mlp2`'s assumptions with `W_h1`'s update structure declared "independent". -/
def indepAssumptions : Assumptions := { Mlp2.assumptions with structures := [("W_h1", "independent")] }

/-- `W_h1` (`witnessNode`) declaring "independent" updates, at step t its weights `W0 + U`, the change constants
    `linearStepκΔ` two-sided (the independent structure's gain fan_in/2 is the update's true gain). -/
noncomputable def linearStepNode : StepNode (ℕ × ℕ → ℝ) :=
  { witnessNode with
    op := { witnessNode.op with ctx := { witnessNode.op.ctx with assumptions := indepAssumptions } }
    execT := fun U => linearExec wdim wdim (fun _ => 1) fun N ω i l =>
      N ^ (-1/2 : ℝ) * ω (i, l) + updateRows U "W_h1" wdim N ω i l
    order := 2
    needs := 2
    κΔ := linearStepκΔ witnessConsts true }

/-- A stop_gradient of tensor 1, the identity at init and at step t. -/
def stopNode : StepNode (ℕ × ℕ → ℝ) where
  op := ⟨{ kind := "stop_gradient" }, [1], none, {}⟩
  exec := fun _ _ xs => xs.headD fun _ => 0
  κ := passκ
  law := passLaw
  execT := fun _ _ _ xs => xs.headD fun _ => 0
  order := 2
  needs := 2
  κΔ := passκΔ

noncomputable def stepNodes : List (StepNode (ℕ × ℕ → ℝ)) := [linearStepNode, stopNode]

/-- The input: all ones (`onesCert`: exactly Θ(1), fourth moment 1, deterministic), unchanged. -/
def stepIn : StepCert := (onesCert, ⟨(none, none, none, none), 2, 0, some 1, 1, []⟩)

/-- `W_h1`'s init output: Θ(1) with constants `[1, 2]`, fourth moment 12, Gaussian-mixture entries of moment ratio 2,
    a function of `W_h1`. -/
def linOut : Cert := ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["W_h1"]⟩

/-- `W_h1`'s output: `linOut` at init, a shared change of exponent width^(-1/2) with constants `[1, 2]`. -/
def stepOut : StepCert := (linOut, ⟨(some (Mlp2.width (-1/2)), none, none, none), 2, 2, some 1, 1, []⟩)

/-- The change certificate is two-sided, so `absint_step_witness` bounds `W_h1`'s change from both sides. -/
theorem stepOut_twoSided : stepOut.2.lo.isSome := rfl

def stepFinal : List (Except String StepCert) := [.ok stepIn, .ok stepOut, .ok stepOut]

/-- The executed tensors at init (`X0`) and at step t (`X`), each of size `⌈N⌉`. -/
noncomputable def stepNet0 : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | _ => fun N ω => linearStepNode.exec N ω [fun _ => 1]

noncomputable def stepNet : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | _ => fun N ω => linearStepNode.execT stepUpdate N ω [fun _ => 1]

theorem stepRun_witness : stepRun stepDecl [stepIn] stepNodes = some stepFinal := by
  have h1 : linearStepNode.rule.rule [stepIn.val] = some (Exp.one, (some (Mlp2.width (-1/2)), none, none, none)) :=
    (by decide +kernel : (changeNode linearStepNode.op.op [0] linearStepNode.op.p linearStepNode.op.ctx).rule
      [(Exp.one, none, none, none, none)] = some (Exp.one, some (Mlp2.width (-1/2)), none, none, none))
  have h2 : stopNode.rule.rule [stepOut.val] = some (Exp.one, (some (Mlp2.width (-1/2)), none, none, none)) :=
    (by decide +kernel : (changeNode { kind := "stop_gradient" } [1] none {}).rule
      [(Exp.one, some (Mlp2.width (-1/2)), none, none, none)] =
        some (Exp.one, some (Mlp2.width (-1/2)), none, none, none))
  have h2s : linearStepNode.twoSided stepDecl [stepIn] = true := by
    simp [StepNode.twoSided, StepNode.live, stepIn, DCert.changed, linearStepNode, witnessNode, Mlp2.linear,
      GOp.toFOp]
  have hs1 : linearStepNode.stated = [] := by decide
  have hs2 : stopNode.stated = [] := by decide
  have t1 : linearStepNode.transfer stepDecl [.ok stepIn] = .ok stepOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, stepIn, DCert.changed, stepDecl, linearStepNode, witnessNode,
        Mlp2.linear, GOp.toFOp])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h1, h2s, hs1, Option.map_some, ite_true]
        norm_num [Cert.of, linearStepNode, witnessNode, linearκ, linearLaw, linearStepκΔ, witnessConsts, stepIn,
          stepOut, linOut, onesCert, Node.deps, Node.fresh, FOp.deps, FOp.fresh, FOp.src, drawOf, drawTable,
            List.lookup, Cert.m4e, Mlp2.linear, GOp.toFOp,
          List.eraseDups_cons])
  have t2 : stopNode.transfer stepDecl [.ok stepOut] = .ok stepOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, stepOut, DCert.changed, stopNode])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h2, hs2, Option.map_some]
        simp [Cert.of, stopNode, passκ, passLaw, passκΔ, StepNode.twoSided, StepNode.live, stepOut, linOut,
          DCert.changed, Node.deps, Node.fresh, FOp.deps, FOp.fresh, FOp.src, drawOf, drawTable, List.lookup,
          List.eraseDups_cons])
  have i1 : linearStepNode.op.inputs = [0] := rfl
  have i2 : stopNode.op.inputs = [1] := rfl
  simpa [stepRun, stepNodes, stepFinal, propagateV, i1, i2, t1] using t2

/-- An unchanged tensor within the init certificate `c` lies within `(c, stepIn.2)`. -/
theorem unchanged_conc (asm : String → Prop) {t : Tensor (ℕ × ℕ → ℝ)} (ht : t.vt = t.v0) {c : Cert}
    (h : ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.dim t.v0 c) :
    StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries t (.ok (c, stepIn.2)) := by
  refine ⟨h, fun _ => ⟨fun N _ _ => ?_, fun l hl => ?_, fun N _ _ => ?_⟩⟩
  · exact (integrable_const 0).congr (Filter.Eventually.of_forall fun ω => by simp [dmom, stepIn, ht])
  · rw [← Option.some.inj hl]
    exact one_pos
  · simp [dmom, stepIn, ht, chanSum]

/-- An update whose entries are `c ω (q j)` (standard Gaussian coordinates, not necessarily distinct) has k-th entry
    moment of expectation `|c|^k E|Z|^k`. -/
theorem gaussian_updateMoment {U : Update (ℕ × ℕ → ℝ)} {p : String} {N : ℝ} (k : ℕ) (c : ℝ) (q : ℕ → ℕ × ℕ)
    (hU : ∀ ω j, U.val p N ω j = c * ω (q j)) (hn : 0 < U.size p N) :
    Integrable (fun ω => (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ k) / U.size p N) gaussianEntries ∧
      ∫ ω, (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ k) / U.size p N ∂gaussianEntries =
        |c| ^ k * ∫ z, |z| ^ k ∂gaussianReal 0 1 := by
  have hlaw : ∀ j, HasLaw (fun ω : ℕ × ℕ → ℝ => ω (q j)) (gaussianReal 0 1) gaussianEntries := fun j =>
    ⟨(measurable_pi_apply (q j)).aemeasurable, Measure.infinitePi_map_eval _ (q j)⟩
  have hint : ∀ j ∈ Finset.range (U.size p N), Integrable (fun ω => |U.val p N ω j| ^ k) gaussianEntries :=
    fun j _ => by
      simp only [hU, abs_mul, mul_pow]
      exact ((hlaw j).integrable_comp (f := fun z => |z| ^ k) (Limits.integrable_abs_pow_gaussian k 1)).const_mul _
  have hE : ∀ j, ∫ ω, |U.val p N ω j| ^ k ∂gaussianEntries = |c| ^ k * ∫ z, |z| ^ k ∂gaussianReal 0 1 := fun j => by
    simp only [hU, abs_mul, mul_pow, integral_const_mul]
    exact congrArg _ ((hlaw j).integral_comp (f := fun z => |z| ^ k) (continuous_abs.pow k).aestronglyMeasurable)
  refine ⟨(integrable_finsetSum _ hint).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ hint]
  simp only [hE, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  field_simp

/-- Scaled standard Gaussians `c ω (q i)` (not necessarily distinct) have `E ms = c²`. -/
theorem gaussian_ms {d : ℕ} (c : ℝ) (q : ℕ → ℕ × ℕ) (hd : 0 < d) :
    Integrable (fun ω : ℕ × ℕ → ℝ => ms d fun i => c * ω (q i)) gaussianEntries ∧
      ∫ ω, ms d (fun i => c * ω (q i)) ∂gaussianEntries = c ^ 2 := by
  obtain ⟨h1, h2⟩ := gaussian_updateMoment (U := ⟨fun _ _ => d, fun _ _ ω i => c * ω (q i)⟩) (p := "") (N := 0) 2 c
    q (fun _ _ => rfl) hd
  simp only [sq_abs] at h1 h2
  refine ⟨h1, h2.trans ?_⟩
  simp [integral_sq_gaussianReal_zero]

/-- An update of `W_h1` with entries `N^(-1) ω (q N j)` has the declared moments of `stepDecl`. -/
theorem stepDecl_momentSat {U : Update (ℕ × ℕ → ℝ)} (q : ℝ → ℕ → ℕ × ℕ)
    (hU : ∀ N ω j, U.val "W_h1" N ω j = N ^ (-1 : ℝ) * ω (q N j)) (hn : ∀ N : ℝ, 1 ≤ N → 0 < U.size "W_h1" N) :
    stepDecl.MomentSat wA (fun _ => 1) gaussianEntries U := by
  have h2 : ∫ z, |z| ^ 2 ∂gaussianReal 0 1 = 1 := by simp [sq_abs, integral_sq_gaussianReal_zero]
  have h4 : ∫ z, |z| ^ 4 ∂gaussianReal 0 1 = 3 := by
    simp only [fun z : ℝ => Even.pow_abs ⟨2, rfl⟩ z, Limits.integral_pow_four_gaussianReal]
    norm_num
  intro p k e C h N hN
  have hNp : 0 < N := by linarith
  have hk : ∀ k : ℕ, |N ^ (-1 : ℝ)| ^ k = N ^ ((k : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1))) := fun k => by
    rw [abs_of_pos (Real.rpow_pos_of_pos hNp _), ← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
    push_cast
    ring_nf
  simp only [stepDecl] at h
  split_ifs at h with hp hk2 hk4 <;> simp only [Option.some.injEq, Prod.mk.injEq] at h
  all_goals
    obtain ⟨rfl, rfl⟩ := h
    subst hp
    obtain ⟨hi, he⟩ := gaussian_updateMoment k _ (q N) (hU N) (hn N hN)
    refine ⟨hi, ?_⟩
    rw [he, hk]
  · rw [hk2, h2, mul_one, one_mul]
  · rw [hk4, h4, mul_comm]

/-- The update's moments: iid Gaussian entries of second moment `N^(-2)`. -/
theorem stepUpdate_momentSat : stepDecl.MomentSat wA (fun _ => 1) gaussianEntries stepUpdate :=
  stepDecl_momentSat (fun N j => (⌈N⌉₊ + j, 0)) (fun _ _ _ => rfl) fun N hN =>
    Nat.mul_pos (Nat.ceil_pos.mpr (by linarith)) (Nat.ceil_pos.mpr (by linarith))

/-- **The step theorem has a nondegenerate instance**: on the width ray, an unchanged all-ones input → `W_h1` with
    fresh Gaussian init weights and an independent Gaussian update of variance `N^(-2)` (its declared `mu`) → a
    stop_gradient runs to `stepFinal` (every value known, `W_h1`'s output changed in the shared channel, two-sided:
    `stepOut_twoSided`), the hypotheses of `absint_step_of_kinds` hold with each node's precondition discharged, and
    its conclusion holds: every tensor's init and change lie within its step value. -/
theorem absint_step_witness (asm : String → Prop) :
    stepRun stepDecl [stepIn] stepNodes = some stepFinal ∧ stepOut.2.changed ∧
      ∀ i (hi : i < stepFinal.length),
        StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (.of stepNet0 stepNet i) stepFinal[i] := by
  have hlin := linear_pre (n := linearStepNode.toNode) asm rfl rfl rfl rfl rfl rfl rfl rfl rfl
  refine ⟨stepRun_witness, rfl, absint_step_of_kinds (fun _ => zero_le_one) stepDecl gaussianEntries stepUpdate
    stepUpdate_momentSat stepNet0 stepNet (fun a b e C h => by simp [stepDecl] at h) stepNodes [stepIn] stepFinal
    stepRun_witness (fun i hi => ?_) (fun k hk => ?_) (fun k hk => ?_) fun k hk => ?_⟩
  · obtain rfl : i = 0 := by simpa using hi
    exact unchanged_conc asm rfl hlin.2
  · simp only [stepNodes, List.length_cons, List.length_nil] at hk
    interval_cases k <;> exact fun _ _ => rfl
  · simp only [stepNodes, List.length_cons, List.length_nil] at hk
    interval_cases k <;> exact fun _ _ => rfl
  have hug : updateGains (fans linearStepNode.op.op).1 (fans linearStepNode.op.op).2 "independent"
      (positionsOf linearStepNode.op.op) none = pure [Mlp2.width (1 / 2)] :=
    eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
  have hpg : propagationGain (fans linearStepNode.op.op).1 (fans linearStepNode.op.op).2
      (shareOf linearStepNode.op.op linearStepNode.op.ctx.assumptions) = pure (Mlp2.width (1 / 2)) :=
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)
  have hf : (fans linearStepNode.op.op).1 = Mlp2.width 1 := rfl
  have hgu : 2 * val wA (fun _ => 1) (Mlp2.width (1 / 2)) = val wA (fun _ => 1) (fans linearStepNode.op.op).1 := by
    simp only [hf, val_wwidth]
    norm_num
  simp only [stepNodes, List.length_cons, List.length_nil] at hk
  interval_cases k
  · show ∃ pre, StepKindSound linearStepNode.op.op.kind pre ∧ pre wA (fun _ => 1) asm witnessSrc stepDecl linearStepNode
      gaussianEntries stepUpdate [(0, .of stepNet0 stepNet 0)] wdim
    refine ⟨_, linear_step_kindSound witnessConsts witnessConsts true, 0, _, _, _, _, "W_h1", _, "independent", none,
      Mlp2.width (1 / 2), Mlp2.width (1 / 2), fun _ => 1, fun N => N ^ (-1 : ℝ),
      fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), true, rfl, hlin.1, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hug, hpg,
      rfl, rfl,
      rfl, rfl, one_pos, one_pos, one_pos,
      fun N _ => gaussian_freshRows _ (fun N i l => (⌈N⌉₊ + (i * ⌈N⌉₊ + l), 0))
        fun i l l' h => Fin.ext (by simpa using h), hgu.ge, fun _ => hgu, fun N hN _ => ?_⟩
    have hN' : 0 < N := by linarith
    simp only [hf, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
      le_refl, and_true, witnessConsts, Tensor.of, stepNet0]
    refine ⟨Nat.ceil_pos.mpr (by linarith), Nat.le_ceil N, ?_, ?_⟩
    · linarith [Nat.ceil_lt_add_one hN'.le]
    · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
      norm_num
  · exact ⟨_, identity_stepKindSound "stop_gradient" ⟨_, rfl, rfl⟩ ⟨_, rfl, rfl⟩, 1, _, rfl,
      ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩

/-! ### The aligned update: SGD's update shape δ x0ᵀ -/

/-- `Mlp2`'s assumptions with `W_h1`'s update structure declared "aligned". -/
def alignedAssumptions : Assumptions := { Mlp2.assumptions with structures := [("W_h1", "aligned")] }

/-- SGD's update shape `δ x0ᵀ` on `W_h1` at the all-ones input `x0`: entry `i ⌈N⌉ + l` is
    `δ_i = N^(-1) ω (⌈N⌉ + i, 0)`. -/
noncomputable def outerUpdate : Update (ℕ × ℕ → ℝ) where
  size _ N := ⌈N⌉₊ * ⌈N⌉₊
  val _ N ω j := N ^ (-1 : ℝ) * ω (⌈N⌉₊ + j / ⌈N⌉₊, 0)

/-- The aligned witness's constants: fan-in within `[1, 2] N`; `kf²`, `E ms U` and `E ms δ` exact; from `N = 1`. -/
def alignedConsts : OuterConsts := ⟨1, 2, 1, 1, 1, 1, 1⟩

/-- `W_h1` (`witnessNode`) declaring "aligned" updates, at step t its weights `W0 + U`, needing the update's fourth
    moment (constant 3), the change constants `linearOuterκΔ` two-sided. -/
noncomputable def alignedNode : StepNode (ℕ × ℕ → ℝ) :=
  { linearStepNode with
    op := { witnessNode.op with ctx := { witnessNode.op.ctx with assumptions := alignedAssumptions } }
    needs := 4
    κΔ := linearOuterκΔ alignedConsts 3 true }

/-- `W_h1`'s output: `linOut` at init, a shared change of exponent 0 (Θ(1), μP's maximal update) with constants
    `[1, 4√3]` (`√(Q C4)` with the input's `Q = 1`). -/
noncomputable def alignedOut : StepCert :=
  (linOut, ⟨(some Exp.one, none, none, none), 2, 4 * √3, some 1, 1, []⟩)

noncomputable def alignedFinal : List (Except String StepCert) := [.ok stepIn, .ok alignedOut]

/-- The executed tensors at step t of the aligned witness (at init: `stepNet0`). -/
noncomputable def alignedNet : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | _ => fun N ω => alignedNode.execT outerUpdate N ω [fun _ => 1]

theorem alignedNode_transfer : alignedNode.transfer stepDecl [.ok stepIn] = .ok alignedOut := by
  have h1 : alignedNode.rule.rule [stepIn.val] = some (Exp.one, (some Exp.one, none, none, none)) :=
    (by decide +kernel : (changeNode alignedNode.op.op [0] alignedNode.op.p alignedNode.op.ctx).rule
      [(Exp.one, none, none, none, none)] = some (Exp.one, some Exp.one, none, none, none))
  have h2s : alignedNode.twoSided stepDecl [stepIn] = true := by
    simp [StepNode.twoSided, StepNode.live, stepIn, DCert.changed, alignedNode, linearStepNode, witnessNode,
      Mlp2.linear, GOp.toFOp]
  have hs : alignedNode.stated = [] := by decide
  exact StepNode.transfer_of_certify (cs := [_])
    (by simp [StepNode.missing, StepNode.live, stepIn, onesCert, DCert.changed, stepDecl, alignedNode,
      linearStepNode, witnessNode, Mlp2.linear, GOp.toFOp])
    (by
      simp only [StepNode.certify, List.map_cons, List.map_nil, h1, h2s, hs, Option.map_some, ite_true]
      norm_num [Cert.of, alignedNode, linearStepNode, witnessNode, linearκ, linearLaw, linearOuterκΔ, witnessConsts,
        alignedConsts, stepIn, alignedOut, linOut, onesCert, Node.deps, Node.fresh, FOp.deps, FOp.fresh, FOp.src,
          drawOf, drawTable, List.lookup, Cert.m4e, Mlp2.linear,
        GOp.toFOp, List.eraseDups_cons])

theorem alignedRun_witness : stepRun stepDecl [stepIn] [alignedNode] = some alignedFinal := by
  have i1 : alignedNode.op.inputs = [0] := rfl
  simpa [stepRun, alignedFinal, propagateV, i1] using alignedNode_transfer

theorem wdim_pos {N : ℝ} (hN : 1 ≤ N) : 0 < wdim N := Nat.ceil_pos.mpr (by linarith)

theorem outerUpdate_momentSat : stepDecl.MomentSat wA (fun _ => 1) gaussianEntries outerUpdate :=
  stepDecl_momentSat (fun N j => (⌈N⌉₊ + j / ⌈N⌉₊, 0)) (fun _ _ _ => rfl) fun _ hN =>
    Nat.mul_pos (wdim_pos hN) (wdim_pos hN)

theorem alignedNode_updateGains : updateGains (fans alignedNode.op.op).1 (fans alignedNode.op.op).2 "aligned"
    (positionsOf alignedNode.op.op) none = pure [Mlp2.width 1] :=
  eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)

theorem alignedNode_propagationGain : propagationGain (fans alignedNode.op.op).1 (fans alignedNode.op.op).2
    (shareOf alignedNode.op.op alignedNode.op.ctx.assumptions) = pure (Mlp2.width (1 / 2)) :=
  eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)

theorem alignedNode_fan : val wA (fun _ => 1) (fans alignedNode.op.op).1 = 1 := (val_wwidth 1).trans Rat.cast_one

/-- `alignedNode`'s step precondition (two-sided) on the unchanged all-ones input. -/
theorem alignedNode_pre (asm : String → Prop) :
    linearStepOuter witnessConsts alignedConsts true wA (fun _ => 1) asm witnessSrc stepDecl alignedNode gaussianEntries
      outerUpdate [(0, ⟨wdim, fun _ _ _ => 1, fun _ _ _ => 1⟩)] wdim := by
  have hlin := linear_pre (n := alignedNode.toNode) asm rfl rfl rfl rfl rfl rfl rfl rfl rfl
  have hms : ∀ N : ℝ, 1 ≤ N → ms (wdim N) (fun _ => (1 : ℝ)) = 1 := fun N hN => by
    have : (wdim N : ℝ) ≠ 0 := by have := wdim_pos hN; positivity
    simp [ms, this]
  have hems : ∀ N : ℝ, 1 ≤ N → ems gaussianEntries wdim (fun _ _ _ => 1) N = 1 := fun N hN => by
    simp [ems, hms N hN]
  have hUms : ∀ N : ℝ, 1 ≤ N → ∫ ω, updateMs outerUpdate "W_h1" N ω ∂gaussianEntries = N ^ (2 * (-1 : ℝ)) :=
    fun N hN => by
      simp only [updateMs]
      rw [(gaussian_updateMoment 2 _ (fun j => (⌈N⌉₊ + j / ⌈N⌉₊, 0)) (fun _ _ => rfl)
        (Nat.mul_pos (wdim_pos hN) (wdim_pos hN))).2, sq_abs, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
      simp [sq_abs, integral_sq_gaussianReal_zero]
  refine ⟨0, _, _, _, _, "W_h1", _, "aligned", none, Mlp2.width 1, Mlp2.width (1 / 2), fun _ => 1,
    fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), 3, true, rfl, hlin.1, rfl, rfl, rfl, rfl, rfl, rfl, by simp [stepDecl],
    rfl, rfl, alignedNode_updateGains, alignedNode_propagationGain, rfl, rfl, rfl, rfl,
    by rw [alignedNode_fan, val_wwidth, Rat.cast_one],
    fun _ => ⟨by rw [alignedNode_fan, val_wwidth, Rat.cast_one], one_pos, one_pos, one_pos, one_pos⟩, fun N hN _ => ?_⟩
  have hN' : 0 < N := by linarith
  simp only [alignedNode_fan, val_wwidth, val_one, mul_zero, Real.rpow_zero, Real.rpow_one, one_mul,
    one_pow, le_refl, true_and, alignedConsts, hems N hN, hUms N hN, mul_one, forall_const]
  refine ⟨wdim_pos hN, rfl, fun j => ((measurable_pi_apply _).const_mul _).aestronglyMeasurable, ?_, Nat.le_ceil N,
    ⟨fun ω i => N ^ (-1 : ℝ) * ω (⌈N⌉₊ + i, 0), fun ω i l _ hl => ?_, (gaussian_ms _ _ (wdim_pos hN)).1,
      ?_⟩, ?_⟩
  · linarith [Nat.ceil_lt_add_one hN'.le]
  · simp only [updateRows, outerUpdate]
    rw [add_comm (i * _), Nat.add_mul_div_right _ _ (wdim_pos hN), Nat.div_eq_of_lt hl, zero_add]
  · rw [(gaussian_ms _ _ (wdim_pos hN)).2, Real.rpow_neg_one, inv_pow]
    push_cast
    norm_num
  · push_cast
    norm_num

/-- **The aligned step obligation has a nondegenerate instance**: on the width ray, an unchanged all-ones input →
    `W_h1` declaring "aligned" updates, with fresh Gaussian init weights and SGD's update shape `δ x0ᵀ`
    (`δ` Gaussian of variance `N^(-2)`, the declared `mu`, fourth moment `3 N^(-4)`) runs to `alignedFinal` (every
    value known, `W_h1`'s change in the shared channel of exponent 0, two-sided with constants `[1, 4√3]`; its exact
    `E ms = ⌈N⌉² / N²`), the hypotheses of `absint_step_of_kinds` hold with the precondition discharged by
    `linear_step_aligned_kindSound`, and every tensor's init and change lie within its step value. -/
theorem absint_step_witness_aligned (asm : String → Prop) :
    stepRun stepDecl [stepIn] [alignedNode] = some alignedFinal ∧ alignedOut.2.changed ∧
      alignedOut.2.lo.isSome ∧ ∀ i (hi : i < alignedFinal.length),
        StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (.of stepNet0 alignedNet i) alignedFinal[i] := by
  refine ⟨alignedRun_witness, rfl, rfl, absint_step_of_kinds (fun _ => zero_le_one) stepDecl gaussianEntries
    outerUpdate outerUpdate_momentSat stepNet0 alignedNet (fun a b e C h => by simp [stepDecl] at h) [alignedNode]
    [stepIn] alignedFinal alignedRun_witness (fun i hi => ?_) (fun k hk => ?_) (fun k hk => ?_) fun k hk => ?_⟩
  · obtain rfl : i = 0 := by simpa using hi
    exact unchanged_conc asm rfl
      (linear_pre (n := alignedNode.toNode) asm rfl rfl rfl rfl rfl rfl rfl rfl rfl).2
  all_goals obtain rfl : k = 0 := by simpa using hk
  · exact fun _ _ => rfl
  · exact fun _ _ => rfl
  exact ⟨_, linear_step_aligned_kindSound witnessConsts alignedConsts true, alignedNode_pre asm⟩

/-! ### A changed tensor through a scale -/

/-- A `scale` of tensor 1 by `N^(-1/2)` (factor `width^(-1/2)`), the same op at init and at step t. -/
noncomputable def chainScale : StepNode (ℕ × ℕ → ℝ) where
  op := ⟨{ kind := "scale" }, [1], none, { factor := some (Mlp2.width (-1/2)) }⟩
  exec := fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1/2 : ℝ))
  κ := scaleκ 1 1 1
  law := scaleLaw 1
  execT := fun _ N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1/2 : ℝ))
  order := 2
  needs := 2
  κΔ := scaleκΔ 1 1 1

/-- The scaled output: Θ(N^(-1/2)) at init (fourth moment 12, Gaussian-mixture entries of ratio 2, a function of
    `W_h1`), its change Θ(N^(-1/2)) two-sided with constants `[1, 4√3]`. -/
noncomputable def chainOut : StepCert :=
  (⟨Mlp2.width (-1/2), 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["W_h1"]⟩,
    ⟨(some (Mlp2.width (-1/2)), none, none, none), 2, 4 * √3, some 1, 1, []⟩)

noncomputable def chainFinal : List (Except String StepCert) := [.ok stepIn, .ok alignedOut, .ok chainOut]

/-- The executed tensors of the chain at init (`chainNet0`) and at step t (`chainNet`). -/
noncomputable def chainNet0 : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | 1 => stepNet0.val 1
    | _ => fun N ω => chainScale.exec N ω [stepNet0.val 1 N ω]

noncomputable def chainNet : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | 1 => alignedNet.val 1
    | _ => fun N ω => chainScale.exec N ω [alignedNet.val 1 N ω]

theorem chainRun_witness : stepRun stepDecl [stepIn] [alignedNode, chainScale] = some chainFinal := by
  have h1 : chainScale.rule.rule [alignedOut.val] =
      some (Mlp2.width (-1/2), (some (Mlp2.width (-1/2)), none, none, none)) :=
    (by decide +kernel : (changeNode { kind := "scale" } [1] none { factor := some (Mlp2.width (-1/2)) }).rule
      [(Exp.one, some Exp.one, none, none, none)] =
        some (Mlp2.width (-1/2), some (Mlp2.width (-1/2)), none, none, none))
  have hs : chainScale.stated = [] := by decide
  have t2 : chainScale.transfer stepDecl [.ok alignedOut] = .ok chainOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, alignedOut, DCert.changed, chainScale])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h1, hs, Option.map_some]
        norm_num [Cert.of, chainScale, scaleκ, scaleLaw, scaleκΔ, StepNode.twoSided, StepNode.live, alignedOut,
          linOut, chainOut, DCert.changed, Node.deps, Node.fresh, FOp.deps, FOp.fresh, FOp.src, drawOf, drawTable,
            List.lookup, Cert.m4e, List.eraseDups_cons])
  have i1 : alignedNode.op.inputs = [0] := rfl
  have i2 : chainScale.op.inputs = [1] := rfl
  simpa [stepRun, chainFinal, propagateV, i1, i2, alignedNode_transfer] using t2

/-- **A changed tensor propagates through a proved step kind**: the aligned witness's `W_h1` (its output changed,
    Θ(1) two-sided) → a `scale` by `N^(-1/2)` runs to `chainFinal` (every value known, the scaled change Θ(N^(-1/2))
    two-sided with constants `[1, 4√3]`), the hypotheses of `absint_step_of_kinds` hold with the preconditions
    discharged by `linear_step_aligned_kindSound` and `scale_stepKindSound`, and every tensor's init and change lie
    within its step value. -/
theorem absint_step_witness_chain (asm : String → Prop) :
    stepRun stepDecl [stepIn] [alignedNode, chainScale] = some chainFinal ∧ chainOut.2.changed ∧
      chainOut.2.lo.isSome ∧ ∀ i (hi : i < chainFinal.length),
        StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (.of chainNet0 chainNet i) chainFinal[i] := by
  refine ⟨chainRun_witness, rfl, rfl, absint_step_of_kinds (fun _ => zero_le_one) stepDecl gaussianEntries
    outerUpdate outerUpdate_momentSat chainNet0 chainNet (fun a b e C h => by simp [stepDecl] at h)
    [alignedNode, chainScale] [stepIn] chainFinal chainRun_witness (fun i hi => ?_) (fun k hk => ?_)
    (fun k hk => ?_) fun k hk => ?_⟩
  · obtain rfl : i = 0 := by simpa using hi
    exact unchanged_conc asm rfl
      (linear_pre (n := alignedNode.toNode) asm rfl rfl rfl rfl rfl rfl rfl rfl rfl).2
  all_goals simp only [List.length_cons, List.length_nil] at hk
  · interval_cases k <;> exact fun _ _ => rfl
  · interval_cases k <;> exact fun _ _ => rfl
  interval_cases k
  · exact ⟨_, linear_step_aligned_kindSound witnessConsts alignedConsts true, alignedNode_pre asm⟩
  refine ⟨_, scale_stepKindSound (fun N => N ^ (-1/2 : ℝ)) 1 1 1, 1, _, rfl,
    ⟨_, _, Mlp2.width (-1/2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos, fun N hN _ => ?_⟩, rfl, rfl, rfl,
      two_pos⟩
  have hv : (2 : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1/2)) = -1 := by
    rw [val_wwidth]
    norm_num
  rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

end TensorEngine.AbsInt
