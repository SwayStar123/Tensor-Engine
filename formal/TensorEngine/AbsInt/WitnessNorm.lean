/- Composed init witnesses over the engine's norm graphs: `CatNorm.ops` (`Rules/ExamplesMore.lean`) whole (two
   Gaussian embeddings, their concatenation, an RMS norm without a gain over the concatenated features, a readout;
   all two-sided) and
   the prefix of `Attn.ops` (`Rules/Examples.lean`) up to its projections (the embedding, the RMS norm with its unit
   gain, `W_q`, `W_k`, `W_v`), the norms executed with torch's eps `1e-12` (`torch_ops.norm`), every hypothesis of
   `absint_of_kinds` discharged by the kinds' preconditions. `Attn`'s next node, the scores `contract(q, k)`, does not
   meet `Pre.contractCoherent`: `q` and `k` are distinct parameters' outputs without init coherence (the rule's
   independent branch) and have no entry fourth moment (`normEpsDominated` claims no law fact). First the witnesses of
   the preconditions of `Kinds/Concat.lean` (`depth_push`, `concat` on Gaussian rows) and `Kinds/Norm.lean`. -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Kinds.Concat
import TensorEngine.AbsInt.Kinds.Norm
import TensorEngine.AbsInt.WitnessMore
import TensorEngine.Rules.ExamplesMore

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-! ### The kinds' preconditions -/

/-- The witness layout: two parts of `⌈N⌉` entries side by side. -/
theorem twoCeil (N : ℝ) : 2 * ⌈N⌉₊ = ([fun N : ℝ => ⌈N⌉₊, fun N : ℝ => ⌈N⌉₊].map (· N)).sum :=
    by simp [two_mul]

/-- The witness node: `depth_push` of tensor 1 onto tensor 0, both of `⌈N⌉` entries (`L = 1`), a depth of scale
    `N^0`. -/
noncomputable def pushWitness : Node WΩ :=
  { op := ⟨{ kind := "depth_push", depth := some Exp.one }, [0, 1], none, {}⟩
    exec := catExec [fun N => ⌈N⌉₊, fun N => ⌈N⌉₊] (fun N => 2 * ⌈N⌉₊) fun N => Fin.cast (twoCeil N)
    κ := pushκ 1 1
    law := fun _ => {} }

/-- **`Pre.depthPushAppend` is satisfiable with a nonzero exponent**: pushing iid N(0, N²) entries (width¹) onto a
    one-entry stack of independent such entries (`L = 1`) holds two-sided `(width¹; 1/2, 1)`. -/
theorem depthPush_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [gaussRow 0 fun N => N, gaussRow 1 fun N => N]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert (Mlp2.width 1)]
    Pre.depthPushAppend 1 1 wA (fun _ => 1) asm witnessSrc pushWitness gaussianEntries ins (fun N => 2 * ⌈N⌉₊) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, pushWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 1 ∧ c.lo = some (1 / 2) := by
  intro ins cs
  have hw : ∀ N : ℝ, 1 ≤ N → N ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width 1)) := fun N _ => width_sq N
  refine ⟨⟨wdim, wdim, _, _, _, rfl, rfl, fun N => (finCongr (twoCeil N)).bijective, rfl, rfl, rfl, rfl, one_pos,
    fun N hN _ => ⟨Nat.mul_pos two_pos (wdim_pos hN), by simp⟩, Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 hw fun _ hN => wdim_pos hN) (.cons (gaussRow_conc asm 1 hw fun _ hN => wdim_pos hN)
      .nil), ?_⟩
  have hrule : pushWitness.rule.rule [Mlp2.width 1, Mlp2.width 1] = some (Mlp2.width 1) := by decide +kernel
  have hf : pushWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, pushWitness, pushκ, cs, gaussRowCert]
  norm_num

/-- The witness parts: `⌈N⌉ ∈ [1, 2] N` entries of size width¹ (the dominant) and one entry of fixed size. -/
noncomputable def catParts : List CatPart :=
  [⟨fun N => ⌈N⌉₊, Mlp2.width 1, 1, 2⟩, ⟨fun _ => 1, Exp.one, 1, 1⟩]

/-- The witness layout: the width part, then the fixed one. -/
theorem ceilOne (N : ℝ) : ⌈N⌉₊ + 1 = ((catParts.map (·.d)).map (· N)).sum := by simp [catParts]

/-- The witness node: `concat` of tensors 0 and 1 (input sizes width¹ and 1), `concatκ` with the output in
    `[1, 3] N`. -/
noncomputable def concatWitness : Node WΩ :=
  { op := ⟨{ kind := "concat", inputSizes := [Mlp2.width 1, Exp.one] }, [0, 1], none, {}⟩
    exec := catExec (catParts.map (·.d)) (fun N => ⌈N⌉₊ + 1) fun N => Fin.cast (ceilOne N)
    κ := concatκ catParts (Mlp2.width 1) 1 3 1
    law := concatLaw catParts (Mlp2.width 1) 1 wA fun _ => 1 }

/-- **`Pre.concatParts` is satisfiable with a nonzero exponent and the size correction exercised**: `⌈N⌉` iid
    N(0, N²) entries (width¹) next to one independent N(0, N³) entry (width^(3/2)) hold two-sided
    `(width¹; 2/3, 3)`: the one-entry part's share `1/(⌈N⌉ + 1)` takes its width^(3/2) to width^(3/2 + 0/2 −
    1/2) = width¹, so both parts' terms are dominant. -/
theorem concat_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨catParts.map (·.d), [gaussRow 0 fun N => N, gaussRow 1 fun N => N ^ (3 / 2 : ℝ)]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert (Mlp2.width (3 / 2))]
    Pre.concatParts catParts (Mlp2.width 1) 1 3 1 wA (fun _ => 1) asm witnessSrc concatWitness gaussianEntries ins
        (fun N => ⌈N⌉₊ + 1) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, concatWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 3 ∧ c.lo = some (2 / 3) := by
  intro ins cs
  have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
  refine ⟨⟨fun N => Fin.cast (ceilOne N), rfl, rfl, rfl, by rfl, fun N => (finCongr (ceilOne N)).bijective,
    rfl, rfl, rfl, rfl, one_pos, by simp [catParts], fun N hN _ => ?_⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => wdim_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N hN => by simpa using width_pow_sq (3 / 2) hN) fun _ _ => one_pos) .nil),
    ?_⟩
  · have h1 := Nat.le_ceil N
    have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
    simp only [hv, val_one, Real.rpow_one, Real.rpow_zero, catParts, List.mem_cons, List.not_mem_nil, or_false,
      forall_eq_or_imp, forall_eq, Nat.cast_add, Nat.cast_one]
    refine ⟨by omega, by linarith, by linarith, ⟨by linarith, by linarith⟩, by norm_num, by norm_num⟩
  have hrule : concatWitness.rule.rule [Mlp2.width 1, Mlp2.width (3 / 2)] = some (Mlp2.width 1) := by
    decide +kernel
  have hf : concatWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width (3 / 2)] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  have h0 : concatTerm (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width 1) = Mlp2.width 1 := by decide +kernel
  have h1 : concatTerm (Mlp2.width (3 / 2)) Exp.one (Mlp2.width 1) = Mlp2.width 1 := by decide +kernel
  have hself := (le_true_iff (Mlp2.width 1) (Mlp2.width 1)).mpr fun _ => le_rfl
  simp [Cert.of, concatWitness, concatκ, concatTerms, catParts, termsκ, termsLo, termsDom, h0, h1, hself, cs,
    gaussRowCert]
  norm_num

/-- A unit-L2 norm `ln` over width entries (gain init 1), reading tensor 0. -/
def normWitnessOp : FOp :=
  ⟨{ kind := "norm", fn := "-", paramName := some "ln", paramFanOut := Mlp2.width 1, normKind := "l2",
     over := some (Mlp2.width 1), inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1, outputName := "ln" }, [0],
   some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
   { assumptions := Mlp2.assumptions, exact := some Exp.one }⟩

/-- The witness's constants: gain 1, `D = ⌈N⌉ ∈ [1, 2] N`, from `N = 1`. -/
def normWitnessConsts : NormConsts := ⟨1, 1, 1, 2, 1⟩

/-- `normWitnessOp` executed over one position of `⌈N⌉` entries, eps 1/2, gain 1. -/
noncomputable def normWitness : Node (ℕ × ℕ → ℝ) where
  op := normWitnessOp
  exec := normExec (P := fun _ => 1) (D := wdim) true (fun _ => finProdFinEquiv.trans (finCongr (one_mul _))) (1 / 2)
    fun _ _ => 1
  κ := normκ normWitnessConsts true (1 / 2) (Mlp2.width 1) wA (fun _ => 1)
  discharged := ["norm eps dominance"]

/-- **`normEpsDominated` is satisfiable on a growing ray**, two-sided: on `normWitness` (eps = 1/2 > 0) and `W_h1`'s
    fresh Gaussian output (`hidden`, within `linOut`: lower constant 1, m4 12, exponent 0) the precondition holds,
    and the rule certifies the output (exponent width^(-1/2)) with lower constant `1 · 1² / (4 · 12) / 2 = 1/96`,
    eps below the input's `cD l N^(0 + 1)` beyond `1/2` (`normLo`). -/
theorem norm_witness (asm : String → Prop) :
    normEpsDominated normWitnessConsts true wA (fun _ => 1) asm witnessSrc normWitness gaussianEntries
        ⟨[wdim], [hidden]⟩ wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim hidden linOut ∧
      ∃ c, normWitness.certify [linOut] = some c ∧ c.lo = some (1 / 96) := by
  refine ⟨⟨rfl, _, _, Exp.one, Mlp2.width 1, fun _ => 1, wdim, _, 1 / 2, fun _ _ => 1, rfl, rfl, rfl, rfl,
    Or.inr ⟨_, _, rfl⟩, rfl, rfl, rfl, rfl, rfl, inferInstance, by norm_num, one_pos, fun _ => one_pos,
    fun N hN _ => ?_⟩, linOut_conc asm, ?_⟩
  · obtain ⟨h0, hlo, hhi⟩ := ceil_bounds hN
    simp only [normWitnessConsts, val_one, val_wwidth, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one,
      one_pow, mul_one, le_refl, and_self, implies_true, forall_const]
    exact ⟨h0, trivial, hlo, hhi⟩
  · have : ((forwardNode normWitnessOp.op normWitnessOp.inputs normWitnessOp.p
        normWitnessOp.ctx).rule [Exp.one]).isSome = true := by decide +kernel
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp this
    have hfr : normWitness.fresh [linOut] = true := rfl
    refine ⟨_, by simp only [Node.certify, hfr, ↓reduceIte]; exact congrArg (Option.map _) he, ?_⟩
    simp [Cert.of, normWitness, normκ, normLo, epsBeyond, normWitnessConsts, linOut, Cert.m4e, val_one,
      val_wwidth]
    norm_num

/-! ### The norm graphs -/

/-- torch's norm eps (`torch_ops.norm`). -/
noncomputable def torchEps : ℝ := 1 / 10 ^ 12

/-- The engine's norm op `g` (unit gain or none) over all `D N` features of one position (rms), eps `torchEps`. -/
noncomputable def normNode (g : GOp) (D : ℝ → ℕ) : Node WΩ where
  op := g.toFOp
  exec := normExec (P := fun _ => 1) false (fun N => finProdFinEquiv.trans (finCongr (one_mul (D N)))) torchEps
    fun _ _ => 1
  κ := normκ ⟨1, 1, 1, 1, 1⟩ false torchEps (g.op.over.getD Exp.one) wA fun _ => 1
  discharged := ["norm eps dominance"]

/-- `normEpsDominated` for `normNode`, the gain's exponent `γ` 0 (no gain or init 1). -/
theorem normNode_pre (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) {g : GOp} {D : ℝ → ℕ}
    {v : ℝ → WΩ → ℕ → ℝ} {o : Exp} (hng : pretrainedShape g.p = false)
    (hγ : (g.p = none ∧ Exp.one = Exp.one) ∨ ∃ mu gr, g.p = some ⟨some Exp.one, mu, gr⟩)
    (hk : g.op.normKind = "rms") (ho : g.op.over = some o) (hD : ∀ N : ℝ, 1 ≤ N → 0 < D N) :
    normEpsDominated ⟨1, 1, 1, 1, 1⟩ false wA (fun _ => 1) asm S (normNode g D) gaussianEntries
      ⟨[D], [v]⟩ D := by
  refine ⟨rfl, D, v, Exp.one, o, fun _ => 1, D, _, torchEps, fun _ _ => 1, rfl, rfl, rfl, hng, hγ, hk, ho, rfl,
    by simp [normNode, ho], rfl, inferInstance, by norm_num [torchEps], one_pos, by simp, fun N hN _ => ?_⟩
  simp [val_one, hD N hN]

/-! ### `CatNorm`, whole -/

/-- `CatNorm`'s parameters with a random init part, in block order. -/
def catSrc : List String := ["W_1", "W_2", "W_out"]

/-- The concatenated parts: two of `⌈N⌉ ∈ [1, 2] N` entries (input size width). -/
noncomputable def catParts2 : List CatPart :=
    [⟨fun N => ⌈N⌉₊, Mlp2.width 1, 1, 2⟩, ⟨fun N => ⌈N⌉₊, Mlp2.width 1, 1, 2⟩]

namespace CatW

noncomputable def w1 : Node WΩ :=
    linNode 2 (CatNorm.ops[0]'(by decide)) (fun N => ⌈N⌉₊) (fun _ => 1) (fun _ => 1) 0
noncomputable def w2 : Node WΩ :=
    linNode 2 (CatNorm.ops[1]'(by decide)) (fun N => ⌈N⌉₊) (fun _ => 1) (fun _ => 1) 1
/-- The concatenation, laid out as torch.cat (`Fin.cast`), the output of `2 ⌈N⌉ ∈ [2, 4] N` entries. -/
noncomputable def cat : Node WΩ where
  op := (CatNorm.ops[2]'(by decide)).toFOp
  exec := catExec (catParts2.map (·.d)) (fun N => 2 * ⌈N⌉₊) fun N => Fin.cast (twoCeil N)
  κ := concatκ catParts2 (Mlp2.width 1) 2 4 1
  law := concatLaw catParts2 (Mlp2.width 1) 2 wA fun _ => 1
noncomputable def ln : Node WΩ := normNode (CatNorm.ops[3]'(by decide)) fun N => 2 * ⌈N⌉₊
noncomputable def wOut : Node WΩ :=
  linNode 4 (CatNorm.ops[4]'(by decide)) (fun _ => 1) (fun N => 2 * ⌈N⌉₊) (fun N => N ^ (-1 : ℝ)) 2

end CatW

open CatW in
noncomputable def catNodes : List (Node WΩ) := [w1, w2, cat, ln, wOut]

theorem catNodes_ops : catNodes.map (·.op) = CatNorm.ops.map GOp.toFOp := rfl

noncomputable def catDim : ℕ → ℝ → ℕ
  | 0 | 5 => fun _ => 1
  | 1 | 2 => fun N => ⌈N⌉₊
  | _ => fun N => 2 * ⌈N⌉₊

namespace CatW

noncomputable def y1 (N : ℝ) (ω : WΩ) : ℕ → ℝ := w1.exec N ω [fun _ => 1]
noncomputable def y2 (N : ℝ) (ω : WΩ) : ℕ → ℝ := w2.exec N ω [fun _ => 1]
noncomputable def yCat (N : ℝ) (ω : WΩ) : ℕ → ℝ := cat.exec N ω [y1 N ω, y2 N ω]
noncomputable def yLn (N : ℝ) (ω : WΩ) : ℕ → ℝ := ln.exec N ω [yCat N ω]

end CatW

open CatW in
noncomputable def catVal : ℕ → ℝ → WΩ → ℕ → ℝ
  | 0 => fun _ _ _ => 1
  | 1 => y1
  | 2 => y2
  | 3 => yCat
  | 4 => yLn
  | _ => fun N ω => wOut.exec N ω [yLn N ω]

noncomputable def catNet : Net WΩ := ⟨catDim, catVal⟩

/-- The norm's stated assumptions but the discharged `norm eps dominance`, and the concatenation's. -/
def catStated : List String := ["bounded radial share", "input-proportional consumer update"]

/-- The certificates, all two-sided: the embeddings Θ(1) Gaussian (ratio 2, entry fourth moment 12), the
    concatenation `(4, 1/2)` with entry fourth moment `(2/2) 12 + (2/2) 12 = 24` and ratio 2 (`concatLaw`), so the
    norm's lower constant `1 · (1/2)² / (4 · 24) = 1/384` (`normLo`: eps ≤ 1/2 · N^0), the readout's
    `(4, 1/384)`. -/
noncomputable def catCerts : List Cert :=
  [constCert 1 1,
    ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["W_1"]⟩,
    ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["W_2"]⟩,
    ⟨Exp.one, 4, some (1 / 2), 1, ["input-proportional consumer update"], { m4 := some 24, gmix := some 2 },
      some ["W_1", "W_2"]⟩,
    ⟨Exp.one, 1, some (1 / 384), 1, catStated, {}, some ["W_1", "W_2"]⟩,
    ⟨Mlp2.width (-1/2), 4, some (1 / 384), 1, catStated, {}, some ["W_out", "W_1", "W_2"]⟩]

noncomputable def catFinal : List (Except String Cert) := catCerts.map .ok

/-- A two-input transfer on known inputs: the certificate of the rule's exponent. -/
theorem transfer_two {Ω : Type*} {n : Node Ω} {c c' : Cert} {e : Exp} (hm : n.missingFact [c, c'] = none)
    (hf : n.fresh [c, c'] = true) (hr : n.rule.rule [c.exp, c'.exp] = some e) :
    n.transfer [.ok c, .ok c'] = .ok (Cert.of e (n.κ [c, c']) (n.stated ++ (c.stated ++ c'.stated)).eraseDups
      (n.law [c, c']) (n.deps [c, c'])) :=
  Node.transfer_of_certify (cs := [c, c']) hm (by simp [Node.certify, hf, hr])

open CatW in
theorem cat_certRun : certRun [constCert 1 1] catNodes = some catFinal := by
  have t1 : w1.transfer [.ok catCerts[0]] = .ok catCerts[1] := by
    rw [transfer_one rfl rfl (by decide +kernel : w1.rule.rule [Exp.one] = some Exp.one)]
    norm_num [catCerts, Cert.of, w1, linNode, linearκ, linearLaw, fanConsts, constCert, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, CatNorm.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t2 : w2.transfer [.ok catCerts[0]] = .ok catCerts[2] := by
    rw [transfer_one rfl rfl (by decide +kernel : w2.rule.rule [Exp.one] = some Exp.one)]
    norm_num [catCerts, Cert.of, w2, linNode, linearκ, linearLaw, fanConsts, constCert, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, CatNorm.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t3 : cat.transfer [.ok catCerts[1], .ok catCerts[2]] = .ok catCerts[3] := by
    rw [transfer_two rfl rfl (by decide +kernel : cat.rule.rule [Exp.one, Exp.one] = some Exp.one)]
    have h0 : concatTerm Exp.one (Mlp2.width 1) (Mlp2.width 1) = Exp.one := by decide +kernel
    have hself : Exp.le Exp.one Exp.one = true := by decide
    have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
    norm_num [catCerts, Cert.of, cat, concatκ, concatTerms, concatLaw, catParts2, termsκ, termsLo, termsDom, h0,
        hself,
      hv, val_one, Cert.m4e, Node.stated, statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable,
      GOp.toFOp, CatNorm.ops, List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t4 : ln.transfer [.ok catCerts[3]] = .ok catCerts[4] := by
    rw [transfer_one rfl rfl (by decide +kernel : ln.rule.rule [Exp.one] = some Exp.one)]
    norm_num [catCerts, catStated, Cert.of, ln, normNode, normκ, normLo, epsBeyond, torchEps, val_one, Cert.m4e,
      Node.stated, statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, CatNorm.ops,
      Ex.normNoGain, List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t5 : wOut.transfer [.ok catCerts[4]] = .ok catCerts[5] := by
    rw [transfer_one rfl rfl (by decide +kernel : wOut.rule.rule [Exp.one] = some (Mlp2.width (-1/2)))]
    norm_num [catCerts, catStated, Cert.of, wOut, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, CatNorm.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  simp only [catCerts, List.getElem_cons_zero, List.getElem_cons_succ, one_div] at t1 t2 t3 t4 t5
  have i1 : w1.op.inputs = [0] := rfl
  have i2 : w2.op.inputs = [0] := rfl
  have i3 : cat.op.inputs = [1, 2] := rfl
  have i4 : ln.op.inputs = [3] := rfl
  have i5 : wOut.op.inputs = [4] := rfl
  simpa [certRun, propagateV, catNodes, catFinal, catCerts, i1, i2, i3, i4, i5, t1, t2, t3, t4] using t5

open CatW in
/-- **The init composition applies to the engine's `CatNorm` graph, whole**: `CatNorm.ops` (input → `W_1`, `W_2` →
    `concat` → RMS norm without a gain → `W_out`), executed with iid Gaussian weights of the declared init
    scales from disjoint blocks on an all-ones input, the concatenation as torch.cat and the norm over all
    `2 ⌈N⌉` features with eps `1e-12`, runs to `catFinal` (every tensor known and two-sided: the norm's lower
    constant from the concatenation's entry fourth moment, `concatLaw`), every node meets its kind's precondition
    (`freshGaussianLinear`, `Pre.concatParts`, `Pre.normEpsDominated`), so every executed tensor lies within its
    certificate and the exponents are `propagate`'s. -/
theorem absint_witness_catnorm (asm : String → Prop) :
    catNodes.map (·.op) = CatNorm.ops.map GOp.toFOp ∧ certRun [constCert 1 1] catNodes = some catFinal ∧
      (∀ i (hi : i < catFinal.length),
        ConcE wA (fun _ => 1) asm (pairSrc catSrc) gaussianEntries (catNet.dim i) (catNet.val i) catFinal[i]) ∧
      ∃ es, propagate ([constCert 1 1].map (·.exp)) (catNodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) catFinal es := by
  have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
  obtain ⟨hsound, hexp⟩ := absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (S := pairSrc catSrc)
    (fun _ => zero_le_one) gaussianEntries catNet catNodes [constCert 1 1] catFinal cat_certRun
    (fun i hi => by
      obtain rfl : i = 0 := by simpa using hi
      exact one_conc asm _)
    (fun k hk => by
      simp only [catNodes, List.length_cons, List.length_nil] at hk
      interval_cases k <;> exact fun _ _ => rfl)
    (fun k hk => by
      simp only [catNodes, List.length_cons, List.length_nil] at hk
      interval_cases k
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm catSrc (p := "W_1") (by decide) rfl rfl
          rfl rfl (by decide +kernel) (f := Exp.one) (by decide +kernel)
          (fun N hN => ⟨(ceil_bounds hN).1, (fan_one N).1, (fan_one N).2, by simp [val_one]⟩) _⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm catSrc (p := "W_2") (by decide) rfl rfl
          rfl rfl (by decide +kernel) (f := Exp.one) (by decide +kernel)
          (fun N hN => ⟨(ceil_bounds hN).1, (fan_one N).1, (fan_one N).2, by simp [val_one]⟩) _⟩
      · refine ⟨_, concat_kindSound catParts2 (Mlp2.width 1) 2 4 1, fun N => Fin.cast (twoCeil N), rfl, rfl, rfl,
          by rfl,
          fun N => (finCongr (twoCeil N)).bijective, rfl, rfl, rfl, rfl, two_pos,
          by simp [catParts2], fun N hN _ => ?_⟩
        obtain ⟨h0, h1, h2⟩ := ceil_bounds hN
        simp only [hv, Real.rpow_one, catParts2, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
          forall_eq, catNet, catDim, List.length_cons, List.length_nil, Nat.cast_mul, Nat.cast_ofNat]
        refine ⟨by omega, by linarith, by linarith, ⟨by linarith, by linarith⟩, by linarith, by linarith⟩
      · exact ⟨_, norm_kindSound _ false, normNode_pre asm _ rfl (Or.inl ⟨rfl, rfl⟩) rfl rfl
          fun N hN => by have := (ceil_bounds hN).1; omega⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 4) true, linNode_pre asm catSrc (p := "W_out") (by decide) rfl
          rfl rfl rfl (by decide +kernel) (f := Mlp2.width 1) (by decide +kernel) (fun N hN => by
            obtain ⟨-, h1, h2⟩ := ceil_bounds hN
            refine ⟨one_pos, ?_, ?_, ?_⟩
            · simp only [hv, Real.rpow_one, Nat.cast_mul, Nat.cast_ofNat]
              linarith
            · simp only [hv, Real.rpow_one, Nat.cast_mul, Nat.cast_ofNat]
              linarith
            · rw [rpow_sq hN, show Ex.width (-1) = Mlp2.width (-1) from rfl, val_wwidth]
              norm_num) _⟩)
  exact ⟨catNodes_ops, cat_certRun, hsound, hexp fun v hv => by
    simp only [catFinal, catCerts, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

/-! ### `Attn`, up to its projections -/

/-- `Attn`'s parameters with a random init part in the prefix, in block order. -/
def attnSrc : List String := ["embed", "W_q", "W_k", "W_v"]

namespace AttnW

noncomputable def embed : Node WΩ :=
  linNode 2 (Attn.ops[0]'(by decide)) (fun N => ⌈N⌉₊) (fun _ => 1) (fun _ => 1) 0
noncomputable def ln : Node WΩ := normNode (Attn.ops[1]'(by decide)) fun N => ⌈N⌉₊
noncomputable def wq : Node WΩ :=
  linNode 2 (Attn.ops[2]'(by decide)) (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun N => N ^ (-1/2 : ℝ)) 1
noncomputable def wk : Node WΩ :=
  linNode 2 (Attn.ops[3]'(by decide)) (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun N => N ^ (-1/2 : ℝ)) 2
noncomputable def wv : Node WΩ :=
  linNode 2 (Attn.ops[4]'(by decide)) (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun N => N ^ (-1/2 : ℝ)) 3

noncomputable def yEmbed (N : ℝ) (ω : WΩ) : ℕ → ℝ := embed.exec N ω [fun _ => 1]
noncomputable def yLn (N : ℝ) (ω : WΩ) : ℕ → ℝ := ln.exec N ω [yEmbed N ω]

end AttnW

open AttnW in
noncomputable def attnNodes : List (Node WΩ) := [embed, ln, wq, wk, wv]

theorem attnNodes_ops : attnNodes.map (·.op) = (Attn.ops.take 5).map GOp.toFOp := rfl

noncomputable def attnDim : ℕ → ℝ → ℕ
  | 0 => fun _ => 1
  | _ => fun N => ⌈N⌉₊

open AttnW in
noncomputable def attnVal : ℕ → ℝ → WΩ → ℕ → ℝ
  | 0 => fun _ _ _ => 1
  | 1 => yEmbed
  | 2 => yLn
  | 3 => fun N ω => wq.exec N ω [yLn N ω]
  | 4 => fun N ω => wk.exec N ω [yLn N ω]
  | _ => fun N ω => wv.exec N ω [yLn N ω]

noncomputable def attnNet : Net WΩ := ⟨attnDim, attnVal⟩

/-- The norm's stated assumptions but the discharged `norm eps dominance`. -/
def normStated : List String := ["bounded radial share"]

/-- The certificates, all two-sided Θ(1): the embedding a Gaussian mixture (ratio 2, entry fourth moment 12), the
    norm's lower constant `1 · 1² / (4 · 12) = 1/48` from them (`normLo`: eps ≤ 1 · N^0), no law fact after
    it, the projections'
    `(2, 1/48)`. -/
noncomputable def attnCerts : List Cert :=
  [constCert 1 1,
    ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["embed"]⟩,
    ⟨Exp.one, 1, some (1 / 48), 1, normStated, {}, some ["embed"]⟩,
    ⟨Exp.one, 2, some (1 / 48), 1, normStated, {}, some ["W_q", "embed"]⟩,
    ⟨Exp.one, 2, some (1 / 48), 1, normStated, {}, some ["W_k", "embed"]⟩,
    ⟨Exp.one, 2, some (1 / 48), 1, normStated, {}, some ["W_v", "embed"]⟩]

noncomputable def attnFinal : List (Except String Cert) := attnCerts.map .ok

open AttnW in
theorem attn_certRun : certRun [constCert 1 1] attnNodes = some attnFinal := by
  have t1 : embed.transfer [.ok attnCerts[0]] = .ok attnCerts[1] := by
    rw [transfer_one rfl rfl (by decide +kernel : embed.rule.rule [Exp.one] = some Exp.one)]
    norm_num [attnCerts, Cert.of, embed, linNode, linearκ, linearLaw, fanConsts, constCert, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Attn.ops, Attn.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t2 : ln.transfer [.ok attnCerts[1]] = .ok attnCerts[2] := by
    rw [transfer_one rfl rfl (by decide +kernel : ln.rule.rule [Exp.one] = some Exp.one)]
    norm_num [attnCerts, normStated, Cert.of, ln, normNode, normκ, normLo, epsBeyond, torchEps, val_one, Cert.m4e,
        Node.stated, statedOf, statedTable,
      Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Attn.ops, Attn.norm, List.lookup,
      List.eraseDups_cons, List.eraseDups_nil]
  have t3 : wq.transfer [.ok attnCerts[2]] = .ok attnCerts[3] := by
    rw [transfer_one rfl rfl (by decide +kernel : wq.rule.rule [Exp.one] = some Exp.one)]
    norm_num [attnCerts, normStated, Cert.of, wq, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Attn.ops, Attn.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t4 : wk.transfer [.ok attnCerts[2]] = .ok attnCerts[4] := by
    rw [transfer_one rfl rfl (by decide +kernel : wk.rule.rule [Exp.one] = some Exp.one)]
    norm_num [attnCerts, normStated, Cert.of, wk, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Attn.ops, Attn.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t5 : wv.transfer [.ok attnCerts[2]] = .ok attnCerts[5] := by
    rw [transfer_one rfl rfl (by decide +kernel : wv.rule.rule [Exp.one] = some Exp.one)]
    norm_num [attnCerts, normStated, Cert.of, wv, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Attn.ops, Attn.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  simp only [attnCerts, List.getElem_cons_zero, List.getElem_cons_succ, one_div] at t1 t2 t3 t4 t5
  have i1 : embed.op.inputs = [0] := rfl
  have i2 : ln.op.inputs = [1] := rfl
  have i3 : wq.op.inputs = [2] := rfl
  have i4 : wk.op.inputs = [2] := rfl
  have i5 : wv.op.inputs = [2] := rfl
  simpa [certRun, propagateV, attnNodes, attnFinal, attnCerts, i1, i2, i3, i4, i5, t1, t2, t3, t4] using t5

/-- The projections `W_q`, `W_k`, `W_v` on the norm's output: `freshGaussianLinear`, each its own block. -/
theorem attn_proj_pre (asm : String → Prop) {k : ℕ} (hk : 2 ≤ k ∧ k ≤ 4) :
    ∃ pre, KindSound (Ω := WΩ) "linear" pre ∧ pre wA (fun _ => 1) asm (pairSrc attnSrc)
      (attnNodes[k]'(by simp [attnNodes]; omega)) gaussianEntries (attnNet.inputs [2]) (fun N => ⌈N⌉₊) := by
  have hsz : ∀ N : ℝ, 1 ≤ N → 0 < ⌈N⌉₊ ∧ N ^ val wA (fun _ => 1) (Mlp2.width 1) ≤ ⌈N⌉₊ ∧
      (⌈N⌉₊ : ℝ) ≤ 2 * N ^ val wA (fun _ => 1) (Mlp2.width 1) ∧
      (N ^ (-1/2 : ℝ)) ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width (-1/2))) := fun N hN =>
    ⟨(ceil_bounds hN).1, (fan_width hN).1, (fan_width hN).2, by rw [rpow_sq hN, val_wwidth]; norm_num⟩
  obtain ⟨h2, h4⟩ := hk
  interval_cases k
  · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm attnSrc (p := "W_q") (by decide) rfl rfl rfl
      rfl (by decide +kernel) (f := Mlp2.width 1) (by decide +kernel) hsz _⟩
  · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm attnSrc (p := "W_k") (by decide) rfl rfl rfl
      rfl (by decide +kernel) (f := Mlp2.width 1) (by decide +kernel) hsz _⟩
  · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm attnSrc (p := "W_v") (by decide) rfl rfl rfl
      rfl (by decide +kernel) (f := Mlp2.width 1) (by decide +kernel) hsz _⟩

open AttnW in
/-- **The init composition applies to the engine's `Attn` graph up to its projections**: the first five ops of
    `Attn.ops` (input → `embed` → RMS norm `ln` with its unit gain → `W_q`, `W_k`, `W_v`), executed with iid
    Gaussian weights of the declared init scales from disjoint blocks on an all-ones input and the norm over the
    `⌈N⌉` features with eps `1e-12`, run to `attnFinal` (every tensor known and two-sided: the norm's lower
    constant from the embedding's entry fourth moment), every node meets its kind's precondition (`freshGaussianLinear`,
    `Pre.normEpsDominated`), so every executed tensor lies within its certificate and the exponents are
    `propagate`'s. -/
theorem absint_witness_attn_prefix (asm : String → Prop) :
    attnNodes.map (·.op) = (Attn.ops.take 5).map GOp.toFOp ∧ certRun [constCert 1 1] attnNodes = some attnFinal ∧
      (∀ i (hi : i < attnFinal.length),
        ConcE wA (fun _ => 1) asm (pairSrc attnSrc) gaussianEntries (attnNet.dim i) (attnNet.val i) attnFinal[i]) ∧
      ∃ es, propagate ([constCert 1 1].map (·.exp)) (attnNodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) attnFinal es := by
  obtain ⟨hsound, hexp⟩ := absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (S := pairSrc attnSrc)
    (fun _ => zero_le_one) gaussianEntries attnNet attnNodes [constCert 1 1] attnFinal attn_certRun
    (fun i hi => by
      obtain rfl : i = 0 := by simpa using hi
      exact one_conc asm _)
    (fun k hk => by
      simp only [attnNodes, List.length_cons, List.length_nil] at hk
      interval_cases k <;> exact fun _ _ => rfl)
    (fun k hk => by
      simp only [attnNodes, List.length_cons, List.length_nil] at hk
      interval_cases k
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm attnSrc (p := "embed") (by decide) rfl
          rfl rfl rfl (by decide +kernel) (f := Exp.one) (by decide +kernel)
          (fun N hN => ⟨(ceil_bounds hN).1, (fan_one N).1, (fan_one N).2, by simp [val_one]⟩) _⟩
      · exact ⟨_, norm_kindSound _ false, normNode_pre asm _ rfl (Or.inr ⟨_, _, rfl⟩) rfl rfl
          fun N hN => (ceil_bounds hN).1⟩
      · exact attn_proj_pre asm (k := 2) (by norm_num)
      · exact attn_proj_pre asm (k := 3) (by norm_num)
      · exact attn_proj_pre asm (k := 4) (by norm_num))
  exact ⟨attnNodes_ops, attn_certRun, hsound, hexp fun v hv => by
    simp only [attnFinal, attnCerts, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
