/- Composed init witness over the engine's parallel block (`Parallel.ops`, `Rules/ExamplesParallel.lean`) up to its
   attention scores: the embedding, the RoPE'd query, the RoPE'd key and the value of one kv head repeated to the query
   heads (`expand`), and the SwiGLU MLP (`W_gate` → SiLU, `W_up`, their product, `W_down`) with its LayerScale `gain`,
   every hypothesis of `absint_of_kinds` discharged by the kinds' preconditions. The next node, the scores
   `contract(q_rope, k_rep)`, does not meet `Pre.contractCoherent` (distinct parameters' outputs without init coherence:
   the rule's independent branch, whose obligation needs the joint law of q and k), so the window `keymask` reading the
   scores is not reached. Also the witnesses of `Kinds/Product.lean`'s preconditions: `mul` and `contract` of `W_h1`'s
   Gaussian output with itself. -/
import TensorEngine.AbsInt.Kinds.Gain
import TensorEngine.AbsInt.Kinds.Product
import TensorEngine.AbsInt.WitnessMore
import TensorEngine.Rules.ExamplesParallel

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-! ### The kinds' preconditions -/

/-- The `mul` witness node: tensor 0 times tensor 1. -/
noncomputable def mulWitness : Node WΩ :=
  { op := ⟨{ kind := "mul" }, [0, 1], none, {}⟩
    exec := mulExec
    κ := fun cs => (m4Prod cs, none, maxN0 cs)
    missingFact := needsM4e "mul" }

/-- **`Pre.mulFourth` is satisfiable on dependent factors**: `W_h1`'s Gaussian output (`hidden`, within `linOut`,
    effective `m4 = 12`) times itself, no fact missing, certified `(0; hi = √(12 · 12) = 12)`. -/
theorem mul_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [hidden, hidden]⟩
    Pre.mulFourth wA (fun _ => 1) asm witnessSrc mulWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [linOut, linOut] ∧ mulWitness.missingFact [linOut, linOut] = none ∧
      ∃ c, mulWitness.certify [linOut, linOut] = some c ∧ val wA (fun _ => 1) c.exp = 0 ∧ c.hi = 12 := by
  intro ins
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩,
    .cons (linOut_conc asm) (.cons (linOut_conc asm) .nil), rfl, ?_⟩
  obtain ⟨e, hrule⟩ := Option.isSome_iff_exists.mp
    (show (mulWitness.rule.rule [Exp.one, Exp.one]).isSome = true by decide +kernel)
  have hf : mulWitness.fresh [linOut, linOut] = true := by decide
  have hmap : [linOut, linOut].map (·.exp) = [Exp.one, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_, ?_⟩
  · simpa [Cert.of, val_one] using mul_rule_val (A := wA) (r := fun _ => 1) rfl rfl hrule
  · simp [Cert.of, mulWitness, m4Prod, Cert.m4e, linOut]

/-- The witness layout: one block, one row, `n` coordinates (or keys). -/
def blockLayout (n : ℕ) : Fin 1 × Fin 1 × Fin n ≃ Fin n := (Equiv.uniqueProd _ _).trans (Equiv.uniqueProd _ _)

/-- The witness contraction's constants: `⌈N⌉ ≤ 2 N`, factor 1, from `N = 1`. -/
def contractWConsts : ContractConsts := ⟨2, 1, 1⟩

/-- The `contract` witness node: tensor 0 with itself (same inputs) over its `⌈N⌉` coordinates, factor 1, one
    score. -/
noncomputable def contractWitness : Node WΩ :=
  { op := ⟨{ kind := "contract", over := some (Mlp2.width 1), sameInputs := true }, [0, 0], none,
      { factor := some Exp.one }⟩
    exec := contractExec (fun _ => 1) (fun _ => 1) (fun _ => 1) wdim wdim wdim (fun _ => 1)
      (fun N => blockLayout (wdim N)) (fun N => blockLayout (wdim N)) (fun _ => blockLayout 1) fun _ => 1
    κ := fun cs => (contractWConsts.kHi * contractWConsts.Cd ^ 2 * m4Prod cs, none, max (maxN0 cs) contractWConsts.N0)
    missingFact := needsM4e "contract" }

/-- **`Pre.contractCoherent` is satisfiable with a nonzero exponent**: `W_h1`'s Gaussian output (`linOut`) contracted
    with itself over width coordinates, no fact missing, certified `(width¹; hi = 1 · 2² · √(12 · 12) = 48)`. -/
theorem contract_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [hidden, hidden]⟩
    Pre.contractCoherent contractWConsts wA (fun _ => 1) asm witnessSrc contractWitness gaussianEntries ins
        (fun _ => 1) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [linOut, linOut] ∧ contractWitness.missingFact [linOut, linOut] = none ∧
      ∃ c, contractWitness.certify [linOut, linOut] = some c ∧ val wA (fun _ => 1) c.exp = 1 ∧ c.hi = 48 := by
  intro ins
  refine ⟨⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, rfl, rfl, rfl, Or.inl rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    fun N hN _ => ⟨?_, by simp [contractWConsts, val_one]⟩⟩,
    .cons (linOut_conc asm) (.cons (linOut_conc asm) .nil), rfl, ?_⟩
  · simp only [contractWConsts, val_wwidth, Rat.cast_one, Real.rpow_one]
    linarith [Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)]
  obtain ⟨e, hrule⟩ := Option.isSome_iff_exists.mp
    (show (contractWitness.rule.rule [Exp.one, Exp.one]).isSome = true by decide +kernel)
  have hf : contractWitness.fresh [linOut, linOut] = true := by decide
  have hmap : [linOut, linOut].map (·.exp) = [Exp.one, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_, ?_⟩
  · simpa [Cert.of, val_one, val_wwidth] using contract_rule_val (A := wA) (r := fun _ => 1) rfl rfl (Or.inl rfl) rfl
      rfl hrule
  · simp [Cert.of, contractWitness, contractWConsts, m4Prod, Cert.m4e, linOut]
    norm_num

/-! ### The parallel block -/

/-- The engine's `rope` op `g` on `P N` rows of one feature pair, every row at position 1 (one token), base 10000. -/
noncomputable def ropeNode (g : GOp) (P : ℝ → ℕ) : Node WΩ where
  op := g.toFOp
  exec := fun N _ xs i => if hi : i < P N * (1 + 1) then
    Ops.rope (Ops.ropeInvFreq 10000 1) 1 false 1
      (fun f => (xs.headD fun _ => 0) (finProdFinEquiv.symm.symm ((finProdFinEquiv.symm ⟨i, hi⟩).1, f)))
      (finProdFinEquiv.symm ⟨i, hi⟩).2 else 0
  κ := passκ
  law := ropeLaw

/-- Copy `c` of feature `j` at entry `c d + j` (the `(heads, head_dim)` layout of a repeated kv head). -/
def copyIx (d K : ℕ) : Fin (K * d) ≃ Fin d × Fin K := finProdFinEquiv.symm.trans (Equiv.prodComm _ _)

/-- The engine's `expand` op `g`: `K N` copies of the `d N` input features, laid out by `copyIx`. -/
noncomputable def expandNode (g : GOp) (d K : ℝ → ℕ) : Node WΩ where
  op := g.toFOp
  exec := fun N _ xs i => if h : i < K N * d N then
    Ops.expandCopies (K N) (fun j : Fin (d N) => (xs.headD fun _ => 0) j) (copyIx (d N) (K N) ⟨i, h⟩).1
      (copyIx (d N) (K N) ⟨i, h⟩).2 else 0
  κ := passκ
  law := passLaw

/-- `Parallel`'s parameters with a random init part in the prefix, in block order. -/
def parSrc : List String := ["embed", "W_q", "W_k", "W_v", "W_gate", "W_up", "W_down"]

/-- The query heads, `⌈N/2⌉` from `N = 1` (positive at every `N`, as `expand`'s copy count must be). -/
noncomputable def heads (N : ℝ) : ℕ := max ⌈N / 2⌉₊ 1

theorem heads_pos (N : ℝ) : 0 < heads N := lt_of_lt_of_le one_pos (le_max_right _ _)

/-- d_model = heads · head_dim (head_dim 2), as the graph's `merge` reshape requires. -/
noncomputable def dModel (N : ℝ) : ℕ := heads N * (1 + 1)

/-- A fan-in of d_model entries lies within `[1, 2] N`. -/
theorem fan_dModel {N : ℝ} (hN : 1 ≤ N) : N ^ val wA (fun _ => 1) (Mlp2.width 1) ≤ dModel N ∧
    (dModel N : ℝ) ≤ 2 * N ^ val wA (fun _ => 1) (Mlp2.width 1) := by
  have h1 : 1 ≤ ⌈N / 2⌉₊ := Nat.ceil_pos.mpr (by linarith)
  have hle := Nat.le_ceil (N / 2)
  have hlt := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N / 2)
  simp only [dModel, heads, max_eq_left h1, val_wwidth, Rat.cast_one, Real.rpow_one]
  push_cast
  refine ⟨by linarith, ?_⟩
  rcases Nat.lt_or_ge 1 ⌈N / 2⌉₊ with h | h
  · have := (Nat.lt_ceil.mp h : ((1 : ℕ) : ℝ) < N / 2)
    push_cast at this
    linarith
  · have : (⌈N / 2⌉₊ : ℝ) ≤ 1 := by exact_mod_cast h
    linarith

/-- One kv head of head_dim 2 (one RoPE pair). -/
def kvDim : ℝ → ℕ := fun _ => 1 * (1 + 1)

namespace ParW

/-! `Parallel.ops` up to `layer_scale`: d_model = `dModel N`, d_ff = `⌈N⌉`, `heads N` query heads of head_dim 2,
    unit embedding weights, the other projections of variance `N^(2σ)` (σ the declared init scale), the LayerScale
    gain 1. -/

noncomputable def embed : Node WΩ :=
  linNode 2 (Parallel.ops[0]'(by decide)) dModel (fun _ => 1) (fun _ => 1) 0
noncomputable def wq : Node WΩ :=
  linNode 2 (Parallel.ops[1]'(by decide)) dModel dModel (fun N => N ^ (-1/2 : ℝ)) 1
noncomputable def qRope : Node WΩ := ropeNode (Parallel.ops[2]'(by decide)) heads
noncomputable def wk : Node WΩ :=
  linNode 2 (Parallel.ops[3]'(by decide)) kvDim dModel (fun N => N ^ (-1 : ℝ)) 2
noncomputable def kRope : Node WΩ := ropeNode (Parallel.ops[4]'(by decide)) fun _ => 1
noncomputable def kRep : Node WΩ := expandNode (Parallel.ops[5]'(by decide)) kvDim heads
noncomputable def wv : Node WΩ :=
  linNode 2 (Parallel.ops[6]'(by decide)) kvDim dModel (fun N => N ^ (-1 : ℝ)) 3
noncomputable def vRep : Node WΩ := expandNode (Parallel.ops[7]'(by decide)) kvDim heads
noncomputable def wGate : Node WΩ :=
  linNode 2 (Parallel.ops[8]'(by decide)) (fun N => ⌈N⌉₊) dModel (fun N => N ^ (-1/2 : ℝ)) 4
noncomputable def siluGate : Node WΩ := actNode (Parallel.ops[9]'(by decide)) siluMoments
noncomputable def wUp : Node WΩ :=
  linNode 2 (Parallel.ops[10]'(by decide)) (fun N => ⌈N⌉₊) dModel (fun N => N ^ (-1/2 : ℝ)) 5
noncomputable def glu : Node WΩ where
  op := (Parallel.ops[11]'(by decide)).toFOp
  exec := mulExec
  κ := fun cs => (m4Prod cs, none, maxN0 cs)
  missingFact := needsM4e "mul"
noncomputable def wDown : Node WΩ :=
  linNode 2 (Parallel.ops[12]'(by decide)) dModel (fun N => ⌈N⌉₊) (fun N => N ^ (-1/2 : ℝ)) 6
noncomputable def layerScale : Node WΩ where
  op := (Parallel.ops[13]'(by decide)).toFOp
  exec := gainExec fun _ _ _ => 1
  κ := scaleκ 1 1 1
  law := scaleLaw 1

noncomputable def yEmbed (N : ℝ) (ω : WΩ) : ℕ → ℝ := embed.exec N ω [fun _ => 1]
noncomputable def yQ (N : ℝ) (ω : WΩ) : ℕ → ℝ := wq.exec N ω [yEmbed N ω]
noncomputable def yK (N : ℝ) (ω : WΩ) : ℕ → ℝ := wk.exec N ω [yEmbed N ω]
noncomputable def yKr (N : ℝ) (ω : WΩ) : ℕ → ℝ := kRope.exec N ω [yK N ω]
noncomputable def yV (N : ℝ) (ω : WΩ) : ℕ → ℝ := wv.exec N ω [yEmbed N ω]
noncomputable def yGate (N : ℝ) (ω : WΩ) : ℕ → ℝ := wGate.exec N ω [yEmbed N ω]
noncomputable def yG (N : ℝ) (ω : WΩ) : ℕ → ℝ := siluGate.exec N ω [yGate N ω]
noncomputable def yUp (N : ℝ) (ω : WΩ) : ℕ → ℝ := wUp.exec N ω [yEmbed N ω]
noncomputable def yGlu (N : ℝ) (ω : WΩ) : ℕ → ℝ := glu.exec N ω [yG N ω, yUp N ω]
noncomputable def yDown (N : ℝ) (ω : WΩ) : ℕ → ℝ := wDown.exec N ω [yGlu N ω]

end ParW

open ParW in
noncomputable def parNodes : List (Node WΩ) :=
  [embed, wq, qRope, wk, kRope, kRep, wv, vRep, wGate, siluGate, wUp, glu, wDown, layerScale]

theorem parNodes_ops : parNodes.map (·.op) = (Parallel.ops.take 14).map GOp.toFOp := rfl

noncomputable def parDim : ℕ → ℝ → ℕ
  | 0 => fun _ => 1
  | 1 | 2 | 3 | 13 | 14 => dModel
  | 4 | 5 | 7 => kvDim
  | 6 | 8 => fun N => heads N * kvDim N
  | _ => fun N => ⌈N⌉₊

open ParW in
noncomputable def parVal : ℕ → ℝ → WΩ → ℕ → ℝ
  | 0 => fun _ _ _ => 1
  | 1 => yEmbed
  | 2 => yQ
  | 3 => fun N ω => qRope.exec N ω [yQ N ω]
  | 4 => yK
  | 5 => yKr
  | 6 => fun N ω => kRep.exec N ω [yKr N ω]
  | 7 => yV
  | 8 => fun N ω => vRep.exec N ω [yV N ω]
  | 9 => yGate
  | 10 => yG
  | 11 => yUp
  | 12 => yGlu
  | 13 => yDown
  | _ => fun N ω => layerScale.exec N ω [yDown N ω]

noncomputable def parNet : Net WΩ := ⟨parDim, parVal⟩

/-- The product's stated assumption (`mul`; the gain's are its kind's, `statedOf "gain"`). -/
def productStated : List String := ["product change moments"]

/-- The certificates: the embedding Θ(1) Gaussian (ratio 2), each projection's output Gaussian of moment ratio
    `2 · 12 / 1 = 24` (the kv projections at width^-1/2, their fan-out fixed), RoPE doubling the entry fourth moment,
    `expand` passing its input's, SiLU's `(1/2, 1/4)` on the Gaussian gate, the product upper only at
    `√(144 · 144) = 144` (both inputs' fourth moments), `W_down` and the gain upper only, no law fact after the
    product. -/
noncomputable def parCerts : List Cert :=
  [constCert 1 1,
    ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["embed"]⟩,
    ⟨Exp.one, 4, some 1, 1, [], { m4 := some 144, gmix := some 24 }, some ["W_q", "embed"]⟩,
    ⟨Exp.one, 4, some 1, 1, [], { m4 := some 288 }, some ["W_q", "embed"]⟩,
    ⟨Mlp2.width (-1/2), 4, some 1, 1, [], { m4 := some 144, gmix := some 24 }, some ["W_k", "embed"]⟩,
    ⟨Mlp2.width (-1/2), 4, some 1, 1, [], { m4 := some 288 }, some ["W_k", "embed"]⟩,
    ⟨Mlp2.width (-1/2), 4, some 1, 1, [], { m4 := some 288 }, some ["W_k", "embed"]⟩,
    ⟨Mlp2.width (-1/2), 4, some 1, 1, [], { m4 := some 144, gmix := some 24 }, some ["W_v", "embed"]⟩,
    ⟨Mlp2.width (-1/2), 4, some 1, 1, [], { m4 := some 144, gmix := some 24 }, some ["W_v", "embed"]⟩,
    ⟨Exp.one, 4, some 1, 1, [], { m4 := some 144, gmix := some 24 }, some ["W_gate", "embed"]⟩,
    ⟨Exp.one, 2, some (1 / 4), 1, [], { m4 := some 144 }, some ["W_gate", "embed"]⟩,
    ⟨Exp.one, 4, some 1, 1, [], { m4 := some 144, gmix := some 24 }, some ["W_up", "embed"]⟩,
    ⟨Exp.one, 144, none, 1, productStated, {}, some ["W_gate", "embed", "W_up"]⟩,
    ⟨Exp.one, 288, none, 1, productStated, {}, some ["W_down", "W_gate", "embed", "W_up"]⟩,
    ⟨Exp.one, 288, none, 1, statedOf "gain", {}, some ["W_down", "W_gate", "embed", "W_up"]⟩]

noncomputable def parFinal : List (Except String Cert) := parCerts.map .ok

open ParW in
set_option maxHeartbeats 1000000 in
theorem par_certRun : certRun [constCert 1 1] parNodes = some parFinal := by
  have t1 : embed.transfer [.ok parCerts[0]] = .ok parCerts[1] := by
    rw [transfer_one rfl rfl (by decide +kernel : embed.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, Cert.of, embed, linNode, linearκ, linearLaw, fanConsts, constCert, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t2 : wq.transfer [.ok parCerts[1]] = .ok parCerts[2] := by
    rw [transfer_one rfl rfl (by decide +kernel : wq.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, Cert.of, wq, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t3 : qRope.transfer [.ok parCerts[2]] = .ok parCerts[3] := by
    rw [transfer_one rfl rfl (by decide +kernel : qRope.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, Cert.of, qRope, ropeNode, passκ, ropeLaw, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Parallel.plain,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t4 : wk.transfer [.ok parCerts[1]] = .ok parCerts[4] := by
    rw [transfer_one rfl rfl (by decide +kernel : wk.rule.rule [Exp.one] = some (Mlp2.width (-1/2)))]
    norm_num [parCerts, Cert.of, wk, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t5 : kRope.transfer [.ok parCerts[4]] = .ok parCerts[5] := by
    rw [transfer_one rfl rfl
      (by decide +kernel : kRope.rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)))]
    norm_num [parCerts, Cert.of, kRope, ropeNode, passκ, ropeLaw, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Parallel.plain,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t6 : kRep.transfer [.ok parCerts[5]] = .ok parCerts[6] := by
    rw [transfer_one rfl rfl
      (by decide +kernel : kRep.rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)))]
    norm_num [parCerts, Cert.of, kRep, expandNode, passκ, passLaw, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Parallel.plain,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t7 : wv.transfer [.ok parCerts[1]] = .ok parCerts[7] := by
    rw [transfer_one rfl rfl (by decide +kernel : wv.rule.rule [Exp.one] = some (Mlp2.width (-1/2)))]
    norm_num [parCerts, Cert.of, wv, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t8 : vRep.transfer [.ok parCerts[7]] = .ok parCerts[8] := by
    rw [transfer_one rfl rfl
      (by decide +kernel : vRep.rule.rule [Mlp2.width (-1/2)] = some (Mlp2.width (-1/2)))]
    norm_num [parCerts, Cert.of, vRep, expandNode, passκ, passLaw, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Parallel.plain,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t9 : wGate.transfer [.ok parCerts[1]] = .ok parCerts[9] := by
    rw [transfer_one rfl rfl (by decide +kernel : wGate.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, Cert.of, wGate, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t10 : siluGate.transfer [.ok parCerts[9]] = .ok parCerts[10] := by
    have hhi : siluMoments.hi = 1 / 2 := rfl
    have hlo : siluMoments.lo = some fun _ => 1 / 4 := rfl
    have hlip : siluMoments.lip = 1 := rfl
    rw [transfer_one rfl rfl (by decide +kernel : siluGate.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, Cert.of, siluGate, actNode, actκ, actLaw, hhi, hlo, hlip, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Parallel.plain,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t11 : wUp.transfer [.ok parCerts[1]] = .ok parCerts[11] := by
    rw [transfer_one rfl rfl (by decide +kernel : wUp.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, Cert.of, wUp, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t12 : glu.transfer [.ok parCerts[10], .ok parCerts[11]] = .ok parCerts[12] := by
    have hr : glu.rule.rule [Exp.one, Exp.one] = some Exp.one := by decide +kernel
    have hf : glu.fresh [parCerts[10], parCerts[11]] = true := rfl
    have hmap : [parCerts[10], parCerts[11]].map (·.exp) = [Exp.one, Exp.one] := rfl
    have hs : √(20736 : ℝ) = 144 := by
      rw [show (20736 : ℝ) = 144 * 144 by norm_num]
      exact Real.sqrt_mul_self (by norm_num)
    refine Node.transfer_of_certify (cs := [parCerts[10], parCerts[11]]) rfl ?_
    rw [Node.certify]
    simp only [hf, ↓reduceIte]
    rw [hmap, hr]
    norm_num [parCerts, productStated, Cert.of, glu, m4Prod, maxN0, hs, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Parallel.plain,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t13 : wDown.transfer [.ok parCerts[12]] = .ok parCerts[13] := by
    rw [transfer_one rfl rfl (by decide +kernel : wDown.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, productStated, Cert.of, wDown, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops, Ex.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t14 : layerScale.transfer [.ok parCerts[13]] = .ok parCerts[14] := by
    rw [transfer_one rfl rfl (by decide +kernel : layerScale.rule.rule [Exp.one] = some Exp.one)]
    norm_num [parCerts, productStated, Cert.of, layerScale, scaleκ, scaleLaw, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Parallel.ops,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  simp only [parCerts, List.getElem_cons_zero, List.getElem_cons_succ, one_div] at t1 t2 t3 t4 t5 t6 t7
  simp only [parCerts, List.getElem_cons_zero, List.getElem_cons_succ, one_div] at t8 t9 t10 t11 t12 t13 t14
  have i1 : embed.op.inputs = [0] := rfl
  have i2 : wq.op.inputs = [1] := rfl
  have i3 : qRope.op.inputs = [2] := rfl
  have i4 : wk.op.inputs = [1] := rfl
  have i5 : kRope.op.inputs = [4] := rfl
  have i6 : kRep.op.inputs = [5] := rfl
  have i7 : wv.op.inputs = [1] := rfl
  have i8 : vRep.op.inputs = [7] := rfl
  have i9 : wGate.op.inputs = [1] := rfl
  have i10 : siluGate.op.inputs = [9] := rfl
  have i11 : wUp.op.inputs = [1] := rfl
  have i12 : glu.op.inputs = [10, 11] := rfl
  have i13 : wDown.op.inputs = [12] := rfl
  have i14 : layerScale.op.inputs = [13] := rfl
  simpa [certRun, propagateV, parNodes, parFinal, parCerts, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13,
    i14, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13] using t14

/-- A projection of `fi ∈ [N, 2N]` features to `od` entries with `s = N^e`, its parameter `p` declared at σ with
    `val σ = e`: `freshGaussianLinear`. -/
theorem par_proj_pre (asm : String → Prop) {k : ℕ} (hk : k < Parallel.ops.length) {p : String} {σ : Exp} {e : ℝ}
    {od : ℝ → ℕ} {mu gr : Option Exp} (hp : p ∈ parSrc) (hpn : (Parallel.ops[k]'hk).op.paramName = some p)
    (hσ : (Parallel.ops[k]'hk).p = some ⟨some σ, mu, gr⟩) (he : val wA (fun _ => 1) σ = e)
    (hng : pretrainedShape (Parallel.ops[k]'hk).p = false) (hf : (Parallel.ops[k]'hk).ctx.factor = some Exp.one)
    (hcoh : initCoherent (Parallel.ops[k]'hk).op (Parallel.ops[k]'hk).ctx.assumptions = false)
    (hfan : (fans (Parallel.ops[k]'hk).op).1 = Mlp2.width 1) (hod : ∀ N : ℝ, 1 ≤ N → 0 < od N)
        {fi : ℝ → ℕ}
    (hfi : ∀ {N : ℝ}, 1 ≤ N → N ^ val wA (fun _ => 1) (Mlp2.width 1) ≤ fi N ∧
      (fi N : ℝ) ≤ 2 * N ^ val wA (fun _ => 1) (Mlp2.width 1)) (x : ℝ → WΩ → ℕ → ℝ) :
    freshGaussianLinear (fanConsts 2) true wA (fun _ => 1) asm (pairSrc parSrc)
      (linNode 2 (Parallel.ops[k]'hk) od fi (fun N => N ^ e) (parSrc.idxOf p))
      gaussianEntries ⟨[fi], [x]⟩ od :=
  linNode_pre asm parSrc hp hpn hσ hng hf hcoh hfan
    (fun N hN => ⟨hod N hN, (hfi hN).1, (hfi hN).2, by rw [rpow_sq hN, he]⟩) x

open ParW in
/-- **The init composition applies to the engine's parallel block up to its scores**: the first fourteen ops of
    `Parallel.ops` (input → `embed` → `W_q` → RoPE; `W_k` → RoPE → `expand` to the query heads; `W_v` →
    `expand`; `W_gate` → SiLU, `W_up`, their product → `W_down` → LayerScale `gain`), executed with iid
    Gaussian weights of the declared init scales from disjoint blocks on an all-ones input, every row rotated at
    position 1, run to `parFinal` (every tensor known; two-sided up to the SiLU, the product and what follows upper
    only), every node meets its kind's precondition (`freshGaussianLinear`, `Pre.ropeRows`, `Pre.expandRepeat`,
    `Pre.actExec`, `Pre.mulFourth` with both inputs' entry fourth moments, `Pre.gainBounded`), so every executed
    tensor lies within its certificate and the exponents are `propagate`'s. -/
theorem absint_witness_parallel (asm : String → Prop) :
    parNodes.map (·.op) = (Parallel.ops.take 14).map GOp.toFOp ∧ certRun [constCert 1 1] parNodes = some parFinal ∧
      (∀ i (hi : i < parFinal.length),
        ConcE wA (fun _ => 1) asm (pairSrc parSrc) gaussianEntries (parNet.dim i) (parNet.val i) parFinal[i]) ∧
      ∃ es, propagate ([constCert 1 1].map (·.exp)) (parNodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) parFinal es := by
  have hceil : ∀ N : ℝ, 1 ≤ N → 0 < ⌈N⌉₊ := fun N hN => (ceil_bounds hN).1
  obtain ⟨hsound, hexp⟩ := absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (S := pairSrc parSrc)
    (fun _ => zero_le_one) gaussianEntries parNet parNodes [constCert 1 1] parFinal par_certRun
    (fun i hi => by
      obtain rfl : i = 0 := by simpa using hi
      exact one_conc asm _)
    (fun k hk => by
      simp only [parNodes, List.length_cons, List.length_nil] at hk
      interval_cases k <;> exact fun _ _ => rfl)
    (fun k hk => by
      simp only [parNodes, List.length_cons, List.length_nil] at hk
      interval_cases k
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm parSrc (p := "embed") (by decide) rfl
          rfl rfl rfl (by decide +kernel) (f := Exp.one) (by decide +kernel)
          (fun N _ => ⟨Nat.mul_pos (heads_pos N) two_pos, (fan_one N).1, (fan_one N).2, by simp [val_one]⟩) _⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, par_proj_pre asm (k := 1) (p := "W_q")
          (by decide) (by decide) rfl rfl (by simp [val, Ex.width, Exp.get]) rfl rfl (by decide +kernel)
          (by decide +kernel)
          (fun N _ => Nat.mul_pos (heads_pos N) two_pos) fan_dModel _⟩
      · exact ⟨_, rope_kindSound, _, heads, fun _ => 1, fun _ => finProdFinEquiv.symm,
          fun _ => Ops.ropeInvFreq 10000 1, fun _ => 1, fun _ => false, fun _ _ => 1, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, par_proj_pre asm (k := 3) (p := "W_k")
          (by decide) (by decide) rfl rfl (by simp [val, Ex.width, Exp.get]) rfl rfl (by decide +kernel)
          (by decide +kernel)
          (fun _ _ => two_pos) fan_dModel _⟩
      · exact ⟨_, rope_kindSound, _, fun _ => 1, fun _ => 1, fun _ => finProdFinEquiv.symm,
          fun _ => Ops.ropeInvFreq 10000 1, fun _ => 1, fun _ => false, fun _ _ => 1, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · exact ⟨_, expand_kindSound, _, _, heads, fun N => copyIx (kvDim N) (heads N), rfl, rfl, rfl, heads_pos, rfl,
          rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, par_proj_pre asm (k := 6) (p := "W_v")
          (by decide) (by decide) rfl rfl (by simp [val, Ex.width, Exp.get]) rfl rfl (by decide +kernel)
          (by decide +kernel)
          (fun _ _ => two_pos) fan_dModel _⟩
      · exact ⟨_, expand_kindSound, _, _, heads, fun N => copyIx (kvDim N) (heads N), rfl, rfl, rfl, heads_pos, rfl,
          rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, par_proj_pre asm (k := 8) (p := "W_gate")
          (by decide) (by decide) rfl rfl (by simp [val, Ex.width, Exp.get]) rfl rfl (by decide +kernel)
          (by decide +kernel) hceil fan_dModel _⟩
      · exact ⟨_, act_kindSound siluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, par_proj_pre asm (k := 10) (p := "W_up")
          (by decide) (by decide) rfl rfl (by simp [val, Ex.width, Exp.get]) rfl rfl (by decide +kernel)
          (by decide +kernel) hceil fan_dModel _⟩
      · exact ⟨_, mul_kindSound, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, par_proj_pre asm (k := 12) (p := "W_down")
          (by decide) (by decide) rfl rfl (by simp [val, Ex.width, Exp.get]) rfl rfl (by decide +kernel)
          (by decide +kernel) (fun N _ => Nat.mul_pos (heads_pos N) two_pos) (fan_width ·) _⟩
      · exact ⟨_, gain_kindSound (fun _ _ => 1) 1 1 1, _, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos,
          fun N _ _ => ⟨Nat.mul_pos (heads_pos N) two_pos, fun _ _ => by simp [val_one]⟩⟩)
  exact ⟨parNodes_ops, par_certRun, hsound, hexp fun v hv => by
    simp only [parFinal, parCerts, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
