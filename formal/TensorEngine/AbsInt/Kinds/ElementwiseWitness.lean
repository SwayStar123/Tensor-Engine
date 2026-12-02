/- Non-vacuity of the elementwise obligations on the Gaussian witness space, each with the certificate the run
   computes, two-sided: identity, reshape (the reversal of `⌈N⌉` entries) and scale (by `N^(-1/2)`) on `⌈N⌉` iid
   N(0, N²) entries (exponent width¹) at init and on `⌈N⌉` Gaussian entries changed at width^(-1/2)
   (`gaussStep`) at step t (`Kinds/Shape.lean`, `Kinds/StepShape.lean`); a ReLU on `W_h1`'s fresh Gaussian output
   (`hidden`, within `linOut`), its lower constant firing (`Kinds/Act.lean`); `add` of width¹ entries and a
   dominated input, each branch of its lower constant firing (`Kinds/Add.lean`). -/
import TensorEngine.AbsInt.Kinds.StepShapeMoreWitness

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable (asm : String → Prop) (d : UpdateDecl) (U : Update WΩ)

/-- The init witness input's certificate: width¹, exact. -/
abbrev widthIn : Cert := gaussRowCert (Mlp2.width 1)

/-- The witness identity node (`stop_gradient`). -/
def identityWitness : Node WΩ :=
  { op := ⟨{ kind := "stop_gradient" }, [0], none, {}⟩
    exec := fun _ _ xs => xs.headD fun _ => 0
    κ := Pre.passκ
    law := Pre.passLaw }

/-- **`Pre.identityExec` is satisfiable, two-sided**: on `⌈N⌉` iid N(0, N²) entries the rule certifies the input's
    exponent width¹ at constants `(1, 1)`. -/
theorem identity_pre_witness :
    Pre.identityExec wA (fun _ => 1) asm witnessSrc identityWitness gaussianEntries
        ⟨[wdim], [gaussRow 0 fun N => N]⟩
        wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N) widthIn ∧
      ∃ c, identityWitness.certify [widthIn] = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 1 ∧ c.lo = some 1 := by
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, gaussWidth_conc asm fun _ hN => wdim_pos hN, ?_⟩
  have hrule : identityWitness.rule.rule [widthIn.exp] = some (Mlp2.width 1) := by decide +kernel
  have hf : identityWitness.fresh [widthIn] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, identityWitness, Pre.passκ, gaussRowCert]

/-- The witness reshape node: `⌈N⌉` entries reversed (`Ops.reindex` by `Fin.rev`). -/
noncomputable def reshapeWitness : Node WΩ :=
  { op := ⟨{ kind := "reshape" }, [0], none, {}⟩
    exec := fun N _ xs i => if h : i < wdim N then
      Ops.reindex Fin.rev (fun t : Fin (wdim N) => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
    κ := Pre.passκ
    law := Pre.passLaw }

/-- **`Pre.reshapeExec` is satisfiable, two-sided**: `⌈N⌉` iid N(0, N²) entries reversed keep the input's exponent
    width¹ and constants `(1, 1)`. -/
theorem reshape_pre_witness :
    Pre.reshapeExec wA (fun _ => 1) asm witnessSrc reshapeWitness gaussianEntries ⟨[wdim], [gaussRow 0 fun N => N]⟩
        wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N) widthIn ∧
      ∃ c, reshapeWitness.certify [widthIn] = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 1 ∧ c.lo = some 1 := by
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, fun _ => Fin.rev, fun _ => Fin.rev_involutive.bijective, rfl, rfl, rfl⟩,
    gaussWidth_conc asm fun _ hN => wdim_pos hN, ?_⟩
  have hrule : reshapeWitness.rule.rule [widthIn.exp] = some (Mlp2.width 1) := by decide +kernel
  have hf : reshapeWitness.fresh [widthIn] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, reshapeWitness, Pre.passκ, gaussRowCert]

/-- The witness scale node: `Ops.scaleBy` by `N^(-1/2)`, factor width^(-1/2), constants exact from `N = 1`. -/
noncomputable def scaleWitness : Node WΩ :=
  { op := ⟨{ kind := "scale" }, [0], none, { factor := some (Mlp2.width (-1 / 2)) }⟩
    exec := fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1 / 2 : ℝ))
    κ := Pre.scaleκ 1 1 1
    law := Pre.scaleLaw 1 }

theorem scaleWitness_bounds {N : ℝ} (hN : 1 ≤ N) :
    (N ^ (-1 / 2 : ℝ)) ^ 2 ≤ 1 * N ^ (2 * val wA (fun _ => 1) (Mlp2.width (-1 / 2))) ∧
      1 * N ^ (2 * val wA (fun _ => 1) (Mlp2.width (-1 / 2))) ≤ (N ^ (-1 / 2 : ℝ)) ^ 2 := by
  have h := width_pow_sq (-1 / 2) hN
  push_cast at h
  rw [← h, one_mul]
  exact ⟨le_rfl, le_rfl⟩

/-- **`Pre.scale` is satisfiable, two-sided**: `⌈N⌉` iid N(0, N²) entries scaled by `N^(-1/2)` are certified at
    exponent width^(1/2) with constants `(1, 1)`. -/
theorem scale_pre_witness :
    Pre.scale (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 wA (fun _ => 1) asm witnessSrc scaleWitness gaussianEntries
        ⟨[wdim], [gaussRow 0 fun N => N]⟩ wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N) widthIn ∧
      ∃ c, scaleWitness.certify [widthIn] = some c ∧ c.exp = Mlp2.width (1 / 2) ∧ c.hi = 1 ∧ c.lo = some 1 := by
  refine ⟨⟨_, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos,
    fun N hN _ => scaleWitness_bounds hN⟩, gaussWidth_conc asm fun _ hN => wdim_pos hN, ?_⟩
  have hrule : scaleWitness.rule.rule [widthIn.exp] = some (Mlp2.width (1 / 2)) := by decide +kernel
  have hf : scaleWitness.fresh [widthIn] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, scaleWitness, Pre.scaleκ, gaussRowCert]

/-! ### Step t -/

/-- `identityWitness` at step t. -/
def identityWNode : StepNode WΩ :=
  { identityWitness with execT := fun _ => identityWitness.exec, order := 2, needs := 2, κΔ := Pre.passκΔ }

/-- **`Pre.identityStep` is satisfiable**: `⌈N⌉` Gaussian entries changed at width^(-1/2), the change certified
    two-sided `(1, 1)` at width^(-1/2). -/
theorem identity_step_witness :
    Pre.identityStep wA (fun _ => 1) asm witnessSrc d identityWNode gaussianEntries U [(0, gaussStep 0 wdim true)]
        wdim ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      identityWNode.missing d [gaussIn true] = none ∧
      ∃ c, identityWNode.certify d [gaussIn true] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 1 ∧
          c.2.lo = some 1 := by
  refine ⟨⟨0, _, rfl, ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩,
    gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, identityWNode, identityWitness], ?_⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := identityWNode) (d := d) (cs := [gaussIn true])
    (k := (1, some 1, 1)) (f := Exp.one) (ch := gaussCh) rfl rfl (by decide +kernel)
  exact ⟨c, hc, hch, hhi, hlo.trans (by simp [StepNode.twoSided, StepNode.live, gaussStepCert, DCert.changed,
    identityWNode, identityWitness])⟩

/-- `reshapeWitness` at step t (the same reversal). -/
noncomputable def reshapeWNode : StepNode WΩ :=
  { reshapeWitness with execT := fun _ => reshapeWitness.exec, order := 2, needs := 2, κΔ := Pre.passκΔ }

/-- **`Pre.reshapeStep` is satisfiable**: `⌈N⌉` Gaussian entries changed at width^(-1/2) and reversed, the change
    certified two-sided `(1, 1)` at width^(-1/2). -/
theorem reshape_step_witness :
    Pre.reshapeStep wA (fun _ => 1) asm witnessSrc d reshapeWNode gaussianEntries U [(0, gaussStep 0 wdim true)]
        wdim ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      reshapeWNode.missing d [gaussIn true] = none ∧
      ∃ c, reshapeWNode.certify d [gaussIn true] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 1 ∧
          c.2.lo = some 1 := by
  refine ⟨⟨0, _, rfl, ⟨_, _, rfl, rfl, rfl, rfl, fun _ => Fin.rev, fun _ =>
      Fin.rev_involutive.bijective, rfl, rfl, rfl⟩,
    rfl, rfl, rfl, two_pos⟩, gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, reshapeWNode, reshapeWitness], ?_⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := reshapeWNode) (d := d) (cs := [gaussIn true])
    (k := (1, some 1, 1)) (f := Exp.one) (ch := gaussCh) rfl rfl (by decide +kernel)
  exact ⟨c, hc, hch, hhi, hlo.trans (by simp [StepNode.twoSided, StepNode.live, gaussStepCert, DCert.changed,
    reshapeWNode, reshapeWitness])⟩

/-- `scaleWitness` at step t (the same multiplier). -/
noncomputable def scaleWNode : StepNode WΩ :=
  { scaleWitness with execT := fun _ => scaleWitness.exec, order := 2, needs := 2, κΔ := Pre.scaleκΔ 1 1 1 }

/-- **`Pre.scaleStep` is satisfiable**: `⌈N⌉` Gaussian entries changed at width^(-1/2), scaled by `N^(-1/2)`: the
    change certified two-sided `(1, 1)` at width^(-1) (the channel shifted by the factor). -/
theorem scale_step_witness :
    Pre.scaleStep (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 wA (fun _ => 1) asm witnessSrc d scaleWNode gaussianEntries U
        [(0, gaussStep 0 wdim true)] wdim ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok (gaussIn true)) ∧
      scaleWNode.missing d [gaussIn true] = none ∧
      ∃ c, scaleWNode.certify d [gaussIn true] = some c ∧
        c.2.chans = (some (Mlp2.width (-1)), none, none, none) ∧ c.2.hi = 1 ∧ c.2.lo = some 1 := by
  refine ⟨⟨0, _, rfl, ⟨_, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos,
    fun N hN _ => scaleWitness_bounds hN⟩, rfl, rfl, rfl, two_pos⟩,
    gaussIn_conc asm 0 (fun _ hN => wdim_pos hN) true, by
      simp [StepNode.missing, StepNode.live, gaussStepCert, DCert.changed, scaleWNode, scaleWitness], ?_⟩
  obtain ⟨c, hc, hch, hhi, hlo⟩ := StepNode.certify_of (n := scaleWNode) (d := d) (cs := [gaussIn true])
    (k := (1, some 1, 1)) (f := Mlp2.width (-1 / 2)) (ch := (some (Mlp2.width (-1)), none, none, none)) rfl
    (by simp [scaleWNode, scaleWitness, Pre.scaleκΔ, gaussStepCert]) (by decide +kernel)
  exact ⟨c, hc, hch, hhi, hlo.trans (by simp [StepNode.twoSided, StepNode.live, gaussStepCert, DCert.changed,
    scaleWNode, scaleWitness])⟩

/-! ### act -/

/-- **`Pre.actExec` is satisfiable, two-sided**: a ReLU on `hidden` (within `linOut`: `[1, 2]`, gmix 2) is certified
    with constants `(1, 1/2)` (`E relu(Z)² = v/2` on the mixture), entry fourth moment 12, a function of `W_h1`. -/
theorem actExec_witness :
    Pre.actExec reluMoments wA (fun _ => 1) asm witnessSrc (actAt reluMoments "h1" 1) gaussianEntries
        ⟨[wdim], [hidden]⟩ wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim hidden linOut ∧
      (actAt reluMoments "h1" 1).certify [linOut] =
        some ⟨Exp.one, 1, some (1 / 2), 1, [], { m4 := some 12 }, some ["W_h1"]⟩ := by
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, linOut_conc asm, ?_⟩
  have h : (actAt reluMoments "h1" 1).rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have hs : (actAt reluMoments "h1" 1).stated = [] := by decide
  simp only [Node.certify, List.map_cons, List.map_nil, linOut, h, hs, Option.map_some]
  norm_num [Cert.of, Node.fresh, Node.deps, FOp.deps, FOp.fresh, FOp.src, drawOf, drawTable, List.lookup, Cert.m4e,
    List.eraseDups_cons, List.eraseDups_nil, actAt, Pre.actκ, Pre.actLaw, reluMoments]

/-! ### add -/

/-- The witness node: `add` of tensors 0 and 1 with `add`'s executed op, constants and law on the width ray. -/
noncomputable def addWitness : Node WΩ :=
  { op := ⟨{ kind := "add" }, [0, 1], none, {}⟩
    exec := addExec
    κ := addκ wA fun _ => 1
    law := addLaw }

theorem addWitness_rule : addWitness.rule.rule [Mlp2.width 1, Exp.one] = some (Mlp2.width 1) := by decide +kernel

theorem addWitness_fresh (cs : List Cert) : addWitness.fresh cs = true := rfl

/-- The constant input `1/2`: exact mean square `1/4`, entry fourth moment `1/16`. -/
noncomputable abbrev halfCert : Cert := constCert (1 / 4) (1 / 16)

theorem half_conc :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (fun _ _ _ => 1 / 2) halfCert :=
  constCert_conc asm witnessSrc (by norm_num) (fun N hN => (ms_const (ceil_ne_zero hN) _).trans (by norm_num))
    fun N hN => by
      simp [ms4, ceil_ne_zero hN]
      norm_num

/-- **`Pre.addDominant` is satisfiable with each lower-constant branch firing**: `⌈N⌉` iid N(0, N²) entries
    (width¹, within `widthIn`) plus the constant `1/2` (`hi_b = 1/4 < lo_a = 1`: lo = (1 − 1/2)² = 1/4), and plus an
    independent N(0, 1) row (`hi_b = 1 = lo_a`, exponent gap 1: lo = lo_a/4 = 1/4 beyond N0 = (4·1/1)^(1/2) = 2);
    both certified at exponent width¹. -/
theorem add_witness :
    (Pre.addDominant wA (fun _ => 1) asm witnessSrc addWitness gaussianEntries
        ⟨[wdim, wdim], [gaussRow 0 fun N => N, fun _ _ _ => 1 / 2]⟩ wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        [(wdim, gaussRow 0 fun N => N), (wdim, fun _ _ _ => 1 / 2)] [widthIn, halfCert] ∧
      ∃ c, addWitness.certify [widthIn, halfCert] = some c ∧ c.exp = Mlp2.width 1 ∧ c.lo = some (1 / 4)) ∧
    (Pre.addDominant wA (fun _ => 1) asm witnessSrc addWitness gaussianEntries
        ⟨[wdim, wdim], [gaussRow 0 fun N => N, gaussRow 1 fun _ => 1]⟩ wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        [(wdim, gaussRow 0 fun N => N), (wdim, gaussRow 1 fun _ => 1)] [widthIn, gaussRowCert one] ∧
      ∃ c, addWitness.certify [widthIn, gaussRowCert one] = some c ∧ c.exp = Mlp2.width 1 ∧
        c.lo = some (1 / 4) ∧ c.N0 = 2) := by
  have hd : ∀ N : ℝ, 1 ≤ N → 0 < wdim N := fun _ hN => wdim_pos hN
  have hle : Exp.le Exp.one (Mlp2.width 1) = true := by decide
  have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simp [val_wwidth]
  have hcert : ∀ cb : Cert, cb.exp = Exp.one → addWitness.certify [widthIn, cb] = some (Cert.of (Mlp2.width 1)
      (addκ wA (fun _ => 1) [widthIn, cb]) (addWitness.stated ++ [widthIn, cb].flatMap (·.stated)).eraseDups
      (addLaw [widthIn, cb]) (addWitness.deps [widthIn, cb])) := fun cb hcb => by
    have hmap : [widthIn, cb].map (·.exp) = [Mlp2.width 1, Exp.one] := by simp [hcb, gaussRowCert]
    rw [Node.certify]
    simp only [addWitness_fresh, ↓reduceIte]
    rw [hmap, addWitness_rule]
    rfl
  have h4 : √(1 / 4 : ℝ) = 1 / 2 := by
    rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  have h2 : (4 * 1 / 1 : ℝ) ^ (1 / (2 * (1 - 0)) : ℝ) = 2 := by
    rw [show (4 * 1 / 1 : ℝ) = 2 ^ (2 : ℝ) by norm_num, ← Real.rpow_mul (by norm_num)]
    norm_num
  refine ⟨⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl⟩, .cons (gaussWidth_conc asm hd) (.cons (half_conc asm) .nil),
    _, hcert _ rfl, rfl, ?_⟩, ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl⟩,
    .cons (gaussWidth_conc asm hd) (.cons (gaussRow_conc asm 1 (fun N _ => by simp) hd) .nil),
    _, hcert _ rfl, rfl, ?_⟩
  · simp only [Cert.of, addκ, addLo, gaussRowCert, constCert, hle, Option.bind_some, ↓reduceIte, h4]
    norm_num
  · simp only [Cert.of, addκ, addLo, gaussRowCert, hle, Option.bind_some, ↓reduceIte, hv, val_one]
    norm_num [h2]

end TensorEngine.AbsInt
