/- Non-vacuity of the init obligations of `Kinds/ShapeInit.lean` and `Kinds/ActMore.lean` (`act` nonzero at 0) on the
   Gaussian witness space: each kind's op over a growing size on iid Gaussian entries (`gaussRow`) within their
   certificates, and the certificate the run computes. -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Kinds.ActMore
import TensorEngine.AbsInt.Pre.ShapeInit

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

/-- iid N(0, 1) entries of any nonempty size lie within `gaussRowCert one`. -/
theorem gaussOne_conc (asm : String → Prop) {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries d (gaussRow 0 fun _ => 1) (gaussRowCert one) :=
  gaussRow_conc asm 0 (fun N _ => by simp) hd

/-- iid N(0, N²) entries (width¹) of any nonempty size lie within `gaussRowCert width¹`. -/
theorem gaussWidth_conc (asm : String → Prop) {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries d (gaussRow 0 fun N => N) (gaussRowCert (Mlp2.width 1)) :=
  gaussRow_conc asm 0 (fun N _ => width_sq N) hd

/-- The witness `expand` node: two copies (`repeat_interleave`) of each of `⌈N⌉` entries. -/
noncomputable def expandWitness : Node WΩ :=
  { op := ⟨{ kind := "expand" }, [0], none, {}⟩
    exec := fun N _ xs i => if h : i < ⌈N⌉₊ * 2 then
      Ops.expandCopies 2 (fun j : Fin ⌈N⌉₊ => (xs.headD fun _ => 0) j) (finProdFinEquiv.symm ⟨i, h⟩).1
        (finProdFinEquiv.symm ⟨i, h⟩).2 else 0
    κ := Pre.passκ
    law := Pre.passLaw }

/-- **`Pre.expandRepeat` is satisfiable, two-sided**: on `⌈N⌉` iid Gaussian entries (within `gaussRowCert one`) the
    precondition holds and the rule certifies the copies at the input's constants `(1, 1)`. -/
theorem expand_witness (asm : String → Prop) :
    Pre.expandRepeat wA (fun _ => 1) asm witnessSrc expandWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊], [gaussRow 0 fun _ => 1]⟩ (fun N => ⌈N⌉₊ * 2) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊) (gaussRow 0 fun _ => 1)
          (gaussRowCert one) ∧
      ∃ c, expandWitness.certify [gaussRowCert one] = some c ∧ c.hi = 1 ∧ c.lo = some 1 := by
  refine ⟨⟨_, _, fun _ => 2, fun _ => finProdFinEquiv.symm, rfl, rfl, rfl, fun _ => two_pos, rfl, rfl, rfl⟩,
    gaussOne_conc asm fun N hN => Nat.ceil_pos.mpr (by linarith), ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (expandWitness.rule.rule [(gaussRowCert one).exp]).isSome = true by decide)
  have hf : expandWitness.fresh [gaussRowCert one] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, expandWitness, Pre.passκ, gaussRowCert]

/-- The witness `rope` node: `⌈N⌉` rows of one feature pair, row `p` at position `p + 1` (base 10000). -/
noncomputable def ropeWitness : Node WΩ :=
  { op := ⟨{ kind := "rope" }, [0], none, {}⟩
    exec := fun N _ xs i => if hi : i < ⌈N⌉₊ * (1 + 1) then
      Ops.rope (Ops.ropeInvFreq 10000 1) 1 false ((finProdFinEquiv.symm ⟨i, hi⟩).1 + 1)
        (fun f => (xs.headD fun _ => 0) (finProdFinEquiv.symm.symm ((finProdFinEquiv.symm ⟨i, hi⟩).1, f)))
        (finProdFinEquiv.symm ⟨i, hi⟩).2 else 0
    κ := Pre.passκ
    law := Pre.ropeLaw }

/-- **`Pre.ropeRows` is satisfiable, two-sided**: `⌈N⌉` Gaussian rows rotated at the distinct positions `1, 2, …`
  hold the input's
    constants `(1, 1)`. -/
theorem rope_witness (asm : String → Prop) :
    Pre.ropeRows wA (fun _ => 1) asm witnessSrc ropeWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊ * (1 + 1)], [gaussRow 0 fun _ => 1]⟩ (fun N => ⌈N⌉₊ * (1 + 1)) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * (1 + 1)) (gaussRow 0 fun _ => 1)
        (gaussRowCert one) ∧
      ∃ c, ropeWitness.certify [gaussRowCert one] = some c ∧ c.hi = 1 ∧ c.lo = some 1 := by
  refine ⟨⟨_, fun N => ⌈N⌉₊, fun _ => 1, fun _ => finProdFinEquiv.symm, fun _ => Ops.ropeInvFreq 10000 1,
      fun _ => 1, fun _ => false, fun _ p => p + 1, rfl, rfl, rfl,
    rfl, rfl, rfl⟩, gaussOne_conc asm fun N hN => Nat.mul_pos (Nat.ceil_pos.mpr (by linarith)) two_pos, ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (ropeWitness.rule.rule [(gaussRowCert one).exp]).isSome = true by decide)
  have hf : ropeWitness.fresh [gaussRowCert one] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, ropeWitness, Pre.passκ, gaussRowCert]

/-- The witness `keymask` node: the first `⌈N⌉` of `⌈N⌉ + ⌈N⌉` scores visible (`a = 2`). -/
noncomputable def keymaskWitness : Node WΩ :=
  { op := ⟨{ kind := "keymask" }, [0], none, {}⟩
    exec := fun N _ xs i => if h : i < ⌈N⌉₊ then
      Ops.reindex (Fin.castAdd ⌈N⌉₊) (fun j : Fin (⌈N⌉₊ + ⌈N⌉₊) => (xs.headD fun _ => 0) j)
          ⟨i, h⟩ else 0
    κ := Pre.keymaskκ 2
    law := Pre.keymaskLaw 2 }

/-- **`Pre.keymaskVisible` is satisfiable with half the scores masked**: on `2⌈N⌉` Gaussian scores the precondition
    holds and the rule certifies the visible half upper only, `a hi = 2`. -/
theorem keymask_witness (asm : String → Prop) :
    Pre.keymaskVisible 2 wA (fun _ => 1) asm witnessSrc keymaskWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊ + ⌈N⌉₊], [gaussRow 0 fun _ => 1]⟩ (fun N => ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ + ⌈N⌉₊) (gaussRow 0 fun _ => 1)
        (gaussRowCert one) ∧
      ∃ c, keymaskWitness.certify [gaussRowCert one] = some c ∧ c.hi = 2 := by
  refine ⟨⟨_, _, fun N => Fin.castAdd ⌈N⌉₊, rfl, rfl, rfl, fun _ => Fin.castAdd_injective _ _, fun N hN =>
    ⟨Nat.ceil_pos.mpr (by linarith), by push_cast; linarith⟩, rfl, rfl, rfl⟩,
    gaussOne_conc asm fun N hN => Nat.add_pos_left (Nat.ceil_pos.mpr (by linarith)) _, ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (keymaskWitness.rule.rule [(gaussRowCert one).exp]).isSome = true by decide)
  have hf : keymaskWitness.fresh [gaussRowCert one] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, keymaskWitness, Pre.keymaskκ, gaussRowCert]

/-- The witness `zero` node. -/
def zeroWitness : Node WΩ :=
  { op := ⟨{ kind := "zero" }, [0], none, {}⟩, exec := fun _ _ _ _ => 0, κ := Pre.zeroκ, law := Pre.zeroLaw }

/-- **`Pre.zeroTensor` is satisfiable** on `⌈N⌉` iid N(0, N²) entries (width¹): the run certifies the zero
    output at the rule's exponent (the input's) with upper constant 0, no lower one. -/
theorem zero_pre_witness (asm : String → Prop) :
    Pre.zeroTensor wA (fun _ => 1) asm witnessSrc zeroWitness gaussianEntries ⟨[wdim], [gaussRow 0 fun N => N]⟩
        wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N)
          (gaussRowCert (Mlp2.width 1)) ∧
      ∃ c, zeroWitness.certify [gaussRowCert (Mlp2.width 1)] = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 0 ∧
        c.lo = none := by
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl⟩, gaussWidth_conc asm fun _ hN => wdim_pos hN, ?_⟩
  have hrule : zeroWitness.rule.rule [(gaussRowCert (Mlp2.width 1)).exp] =
      some (Mlp2.width 1) := by decide +kernel
  have hf : zeroWitness.fresh [gaussRowCert (Mlp2.width 1)] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, rfl,
      ?_⟩
  simp [Cert.of, zeroWitness, Pre.zeroκ]

/-- A zero-initialised linear map `W_h1` (no random part) from width to width, reading tensor 0. -/
def linearZeroOp : FOp :=
  ⟨{ kind := "linear", fn := "-", paramName := some "W_h1", normKind := "-", inputSizes := [Mlp2.width 1],
     outputSize := Mlp2.width 1, outputName := "W_h1" }, [0],
   some { sigma := none, mu := some (Mlp2.width (-1)), grown := some (Mlp2.width (-1)) },
   { assumptions := Mlp2.assumptions, factor := some Exp.one, exact := some Exp.one }⟩

/-- `linearZeroOp` executed with `W ≡ 0` on `⌈N⌉` entries. -/
noncomputable def linearZeroWitness : Node WΩ :=
  { op := linearZeroOp
    exec := Pre.linearExec wdim wdim (fun _ => 1) fun _ _ _ _ => 0
    κ := Pre.zeroκ
    law := Pre.zeroLaw }

/-- **`Pre.linearZero` is satisfiable** on `⌈N⌉` iid N(0, N²) entries (width¹): the run certifies the zero
    output at the rule's exponent (O(1)) with upper constant 0, no lower one. -/
theorem linearZero_pre_witness (asm : String → Prop) :
    Pre.linearZero wA (fun _ => 1) asm witnessSrc linearZeroWitness gaussianEntries
        ⟨[wdim], [gaussRow 0 fun N => N]⟩
        wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N)
          (gaussRowCert (Mlp2.width 1)) ∧
      ∃ c, linearZeroWitness.certify [gaussRowCert (Mlp2.width 1)] = some c ∧ c.exp = one ∧ c.hi = 0 ∧
        c.lo = none := by
  refine ⟨⟨_, _, _, _, _, _, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, rfl, rfl⟩,
    gaussWidth_conc asm fun _ hN => wdim_pos hN, ?_⟩
  have hrule : linearZeroWitness.rule.rule [(gaussRowCert (Mlp2.width 1)).exp] =
      some one := by decide +kernel
  have hf : linearZeroWitness.fresh [gaussRowCert (Mlp2.width 1)] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, rfl,
      ?_⟩
  simp [Cert.of, linearZeroWitness, Pre.zeroκ]

/-- The witness `bias` node: a zero-initialised bias whose grown part is O(1). -/
noncomputable def biasZeroWitness : Node WΩ :=
  { op := ⟨{ kind := "bias", paramName := some "b" }, [0], some ⟨none, some Exp.one, some Exp.one⟩, {}⟩
    exec := fun _ _ xs j => Ops.biasAdd ((xs.headD fun _ => 0) j) 0
    κ := Pre.biasZeroκ Exp.one
    law := Pre.passLaw }

/-- **`Pre.biasZero` is satisfiable with the two-sided branch firing**: on `⌈N⌉` iid N(0, N²) entries (width¹,
    above the grown O(1)) the run certifies the input's exponent and constants, two-sided `(width¹; 1, 1)`. -/
theorem biasZero_witness (asm : String → Prop) :
    Pre.biasZero wA (fun _ => 1) asm witnessSrc biasZeroWitness gaussianEntries ⟨[wdim], [gaussRow 0 fun N => N]⟩
        wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N)
          (gaussRowCert (Mlp2.width 1)) ∧
      ∃ c, biasZeroWitness.certify [gaussRowCert (Mlp2.width 1)] = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 1 ∧
        c.lo = some 1 := by
  refine ⟨⟨_, _, _, fun _ _ _ => 0, rfl, rfl, rfl, rfl, fun _ _ _ => rfl, rfl, rfl⟩,
    gaussWidth_conc asm fun _ hN => wdim_pos hN, ?_⟩
  have hrule : biasZeroWitness.rule.rule [(gaussRowCert (Mlp2.width 1)).exp] =
      some (Mlp2.width 1) := by decide +kernel
  have hf : biasZeroWitness.fresh [gaussRowCert (Mlp2.width 1)] = true := rfl
  have hle : Exp.le Exp.one (Mlp2.width 1) = true := by decide
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, rfl,
      ?_⟩
  simp [Cert.of, biasZeroWitness, Pre.biasZeroκ, gaussRowCert, hle]

/-- `⌈N⌉` copies of the input's entries, then `⌈N⌉` pad entries. -/
noncomputable def spatialσ (N : ℝ) : Fin (⌈N⌉₊ + ⌈N⌉₊) → Fin (⌈N⌉₊ + 1) :=
  Fin.addCases (Fin.castAdd 1) fun _ => Fin.last _

/-- Each input entry is copied once. -/
theorem spatialσ_card (N : ℝ) (j : Fin ⌈N⌉₊) :
    (Finset.univ.filter fun i => spatialσ N i = Fin.castAdd 1 j).card = 1 := by
  refine Finset.card_eq_one.mpr ⟨Fin.castAdd _ j, Finset.ext fun i => ?_⟩
  refine Fin.addCases (fun a => by simp [spatialσ, Fin.ext_iff]) (fun b => ?_) i
  simp only [spatialσ, Fin.addCases_right, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton,
    Fin.ext_iff, Fin.val_castAdd, Fin.val_last, Fin.val_natAdd]
  constructor <;> intro h <;> omega

/-- The witness `spatial_transform` node, inserting the constant 1: `⌈N⌉` copies and `⌈N⌉` pads (`π = 1/2`). -/
noncomputable def spatialWitness : Node WΩ :=
  { op := ⟨{ kind := "spatial_transform", insertsConstant := true }, [0], none, {}⟩
    exec := fun N _ xs i => if h : i < ⌈N⌉₊ + ⌈N⌉₊ then
      Ops.reindex (spatialσ N) (Ops.concat2 (fun t : Fin ⌈N⌉₊ => (xs.headD fun _ => 0) t) fun _ : Fin 1 => 1)
          ⟨i, h⟩
      else 0
    κ := Pre.spatialκ (1 / 2) (1 / 2) 1 true
    law := Pre.spatialLaw (1 / 2) 1 }

/-- `Pre.spatialPad` holds for `spatialWitness` on any input of `⌈N⌉` entries. -/
theorem spatial_pre (asm : String → Prop) (v : ℝ → WΩ → ℕ → ℝ) :
    Pre.spatialPad (1 / 2) (1 / 2) 1 wA (fun _ => 1) asm witnessSrc spatialWitness gaussianEntries ⟨[wdim], [v]⟩
      (fun N => ⌈N⌉₊ + ⌈N⌉₊) :=
  ⟨_, _, spatialσ, fun _ => 1, rfl, rfl, rfl, fun N j => spatialσ_card N j, rfl, rfl, rfl, inferInstance,
    by norm_num, le_rfl, by norm_num, fun _ => ⟨one_ne_zero, by norm_num⟩, (fun h => by cases h),
    fun N hN => ⟨Nat.add_pos_left (wdim_pos hN) _, by push_cast; linarith, by push_cast; linarith⟩⟩

/-- **`Pre.spatialPad` is satisfiable with both lower branches firing**: next to `⌈N⌉` pads, `⌈N⌉` iid N(0, 1)
    entries take the copy branch, `(1 − π) lo = 1/2`; `⌈N⌉` iid N(0, N⁻²) entries (width⁻¹, below the
    inserted constant) make the rule's exponent O(1) and take the pad branch, `π c² = 1/2`; both upper
    `hi + π c² = 3/2`. -/
theorem spatial_witness (asm : String → Prop) :
    (Pre.spatialPad (1 / 2) (1 / 2) 1 wA (fun _ => 1) asm witnessSrc spatialWitness gaussianEntries
        ⟨[wdim], [gaussRow 0 fun _ => 1]⟩ (fun N => ⌈N⌉₊ + ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun _ => 1) (gaussRowCert one) ∧
      ∃ c, spatialWitness.certify [gaussRowCert one] = some c ∧ c.exp = one ∧ c.hi = 3 / 2 ∧
        c.lo = some (1 / 2)) ∧
    Pre.spatialPad (1 / 2) (1 / 2) 1 wA (fun _ => 1) asm witnessSrc spatialWitness gaussianEntries
        ⟨[wdim], [gaussRow 0 fun N => N ^ (-1 : ℝ)]⟩ (fun N => ⌈N⌉₊ + ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun N => N ^ (-1 : ℝ))
        (gaussRowCert (Mlp2.width (-1))) ∧
      ∃ c, spatialWitness.certify [gaussRowCert (Mlp2.width (-1))] = some c ∧ c.exp = one ∧ c.hi = 3 / 2 ∧
        c.lo = some (1 / 2) := by
  refine ⟨⟨spatial_pre asm _, gaussOne_conc asm fun _ hN => wdim_pos hN, ?_⟩, spatial_pre asm _,
    gaussRow_conc asm 0 (fun N hN => by simpa using width_pow_sq (-1) hN) fun _ hN => wdim_pos hN, ?_⟩
  · have hrule : spatialWitness.rule.rule [(gaussRowCert one).exp] = some one := by decide +kernel
    have hf : spatialWitness.fresh [gaussRowCert one] = true := rfl
    have h1 : Exp.le Exp.one one = true := by decide
    refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, rfl,
      ?_⟩
    simp only [Cert.of, spatialWitness, Pre.spatialκ, gaussRowCert, h1, Bool.or_true, ↓reduceIte]
    norm_num
  · have hrule : spatialWitness.rule.rule [(gaussRowCert (Mlp2.width (-1))).exp] = some one := by
      decide +kernel
    have hf : spatialWitness.fresh [gaussRowCert (Mlp2.width (-1))] = true := rfl
    have h1 : Exp.le Exp.one (Mlp2.width (-1)) = false := by decide
    have h2 : Exp.le (Mlp2.width (-1)) Exp.one = true := by decide
    refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, rfl,
      ?_⟩
    simp only [Cert.of, spatialWitness, Pre.spatialκ, gaussRowCert, h1, h2, Bool.or_false, Bool.not_true,
      ↓reduceIte]
    norm_num

/-! ### `act` nonzero at 0 (`Kinds/ActMore.lean`) -/

section actOffset

open Pre

/-- The witness act node: `w`'s activation on one input. -/
noncomputable def actOffsetNode {fn : String} (w : ActOffsetMoments fn) : Node WΩ :=
  { op := ⟨{ kind := "act", fn := fn }, [0], none, {}⟩, exec := fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)
    κ := actOffsetκ w }

/-- Where the act rule fires on a Θ(1) input, the witness node certifies a unit Gaussian row two-sided. -/
theorem actOffsetNode_certify {fn : String} (w : ActOffsetMoments fn) (hr : (actOffsetNode w).rule.rule [one]
    = some one) :
    ∃ c, (actOffsetNode w).certify [gaussRowMixCert one] = some c ∧ c.exp = one ∧ c.hi = w.a + w.b + w.c ∧
      c.lo = some w.lo := by
  have hf : (actOffsetNode w).fresh [gaussRowMixCert one] = true := rfl
  simp only [Node.certify, hf, ↓reduceIte]
  rw [show [gaussRowMixCert one].map (·.exp) = [one] from rfl, hr]
  refine ⟨_, rfl, rfl, ?_, ?_⟩ <;> simp [Cert.of, actOffsetNode, actOffsetκ, gaussRowMixCert, gaussRowCert]

/-- `Pre.actOffsetExec w` holds of the witness node for every `w` on a unit Gaussian row, which lies within
    `gaussRowMixCert one`; the rule's `ξ ≤ 0` branch fires for each executed activation, and the composition run
    certifies the output two-sided (`lo = w.lo > 0`). -/
theorem actOffsetExec_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim], [gaussRow 0 fun _ => 1]⟩
    let cert : ∀ {fn : String}, ActOffsetMoments fn → Prop := fun w => ∃ c,
      (actOffsetNode w).certify [gaussRowMixCert one] = some c ∧ c.exp = one ∧ c.hi = w.a + w.b + w.c ∧
        c.lo = some w.lo
    (∀ {fn : String} (w : ActOffsetMoments fn),
      actOffsetExec w wA (fun _ => 1) asm witnessSrc (actOffsetNode w) gaussianEntries ins wdim) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim (gaussRow 0 fun _ => 1) (gaussRowMixCert one) ∧
      cert sigmoidOffset ∧ cert hardsigmoidOffset ∧ cert softplusOffset ∧ cert sqrtSoftplusOffset ∧
      cert boundedDecayOffset :=
  ⟨fun _ => ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, fun _ hN => wdim_pos hN⟩,
    gaussRow_conc_mix asm 0 (fun N _ => by simp [val_one]) fun _ hN => wdim_pos hN,
    actOffsetNode_certify _ (by decide +kernel), actOffsetNode_certify _ (by decide +kernel),
    actOffsetNode_certify _ (by decide +kernel), actOffsetNode_certify _ (by decide +kernel),
    actOffsetNode_certify _ (by decide +kernel)⟩

end actOffset

/-! ### `act` bounded only on a range (`Kinds/ActMore.lean`) -/

section actRange

open Pre

/-- The witness act node: `w`'s activation on one input. -/
noncomputable def actRangeNode {fn : String} (w : ActRangeMoments fn) : Node WΩ :=
  { op := ⟨{ kind := "act", fn := fn }, [0], none, {}⟩, exec := fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)
    κ := actRangeκ w }

/-- The witness tanh node: `tanhMoments`' activation on one input. -/
noncomputable def tanhNode : Node WΩ :=
  { op := ⟨{ kind := "act", fn := "tanh" }, [0], none, {}⟩
    exec := fun _ _ xs i => Ops.tanhAct ((xs.headD fun _ => 0) i)
    κ := actκ tanhMoments
    law := actLaw tanhMoments }

/-- tanh of a unit Gaussian row: a random input with every entry in `[-1, 1]`. -/
noncomputable def tanhRow : ℝ → WΩ → ℕ → ℝ := fun N ω i => Ops.tanhAct (gaussRow 0 (fun _ => 1) N ω i)

/-- `tanhRow`'s certificate, as the tanh node computes it from the row's. -/
noncomputable def tanhRowCert : Cert :=
  Cert.of one (actκ tanhMoments [gaussRowCert one]) [] (actLaw tanhMoments [gaussRowCert one])
    (tanhNode.deps [gaussRowCert one])

/-- `tanhRow` lies within `tanhRowCert` (`act_local` on the unit Gaussian row). -/
theorem tanhRow_conc (asm : String → Prop) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim tanhRow tanhRowCert :=
  act_local (fun _ => zero_le_one) tanhMoments tanhNode (op := { kind := "act", fn := "tanh" }) (inputs := [0])
    (p := none) (ctx := {}) rfl rfl rfl (gaussOne_conc asm fun _ hN => wdim_pos hN) (by decide +kernel)
    (by simp [gaussRowCert])

/-- `Pre.actRangeExec (expRange 1)` holds of the witness node on `tanhRow` (random, within `tanhRowCert`, in the range
    `|x| ≤ 1`); the rule's `ξ ≤ 0` branch fires and the composition run certifies the output two-sided,
    `[e^(−2), e²]`. -/
theorem actRangeExec_witness (asm : String → Prop) :
    actRangeExec (expRange 1 zero_le_one) wA (fun _ => 1) asm witnessSrc (actRangeNode (expRange 1 zero_le_one))
        gaussianEntries ⟨[wdim], [tanhRow]⟩ wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim tanhRow tanhRowCert ∧
      ∃ c, (actRangeNode (expRange 1 zero_le_one)).certify [tanhRowCert] = some c ∧ c.exp = one ∧
        c.hi = Real.exp 1 ^ 2 ∧ c.lo = some (Real.exp (-1) ^ 2) := by
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, fun _ hN => wdim_pos hN,
    fun _ _ => Filter.Eventually.of_forall fun _ _ _ => ?_⟩, tanhRow_conc asm, ?_⟩
  · simpa [expRange, tanhRow] using (Real.abs_tanh_lt_one _).le
  have hr : (actRangeNode (expRange 1 zero_le_one)).rule.rule [one] = some one := by decide +kernel
  have hf : (actRangeNode (expRange 1 zero_le_one)).fresh [tanhRowCert] = true := rfl
  simp only [Node.certify, hf, ↓reduceIte]
  rw [show [tanhRowCert].map (·.exp) = [one] from rfl, hr]
  refine ⟨_, rfl, rfl, ?_, ?_⟩ <;> simp [Cert.of, actRangeNode, actRangeκ, expRange, tanhRowCert]

end actRange

end TensorEngine.AbsInt
