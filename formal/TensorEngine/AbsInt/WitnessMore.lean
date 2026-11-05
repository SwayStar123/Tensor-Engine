/- Composed init witnesses over the engine's example graphs: `Mlp2.ops` (`Rules/Examples.lean`) whole, the linear,
   zero-init bias and ReLU ops executed with iid Gaussian weights drawn from disjoint coordinate blocks of one
   Gaussian field (`pairBlocks`), every hypothesis of `absint_of_kinds` discharged by the kinds' preconditions. The
   norm and concat graphs are in `WitnessNorm.lean`. -/
import TensorEngine.AbsInt.Kinds.Act
import TensorEngine.AbsInt.Deterministic
import TensorEngine.AbsInt.Kinds.ShapeInit
import TensorEngine.AbsInt.Witness

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

/-! ### Gaussian linear ops on disjoint blocks -/

/-- Disjoint coordinate blocks for the sources `ps`: `ps[k]` draws the coordinates `(i, pair k j)`. -/
def pairBlocks (ps : List String) (l : String) (_ : ℝ) : Set (ℕ × ℕ) :=
  if l ∈ ps then {q | (Nat.unpair q.2).1 = ps.idxOf l} else ∅

theorem pairBlocks_disjoint (ps : List String) (N : ℝ) (l l' : String) (h : l ≠ l') :
    Disjoint (pairBlocks ps l N) (pairBlocks ps l' N) := by
  unfold pairBlocks
  rw [Set.disjoint_left]
  intro q hq hq'
  split_ifs at hq hq' with h1 h2
  · exact h ((List.idxOf_inj h1).mp ((Set.mem_ofPred_eq ▸ hq).symm.trans hq'))
  all_goals simp at hq hq'

/-- The blocks' source model (`sources_of_blocks`). -/
@[instance_reducible]
def pairSrc (ps : List String) (l : String) (N : ℝ) : MeasurableSpace WΩ := coordSigma (pairBlocks ps l N)

theorem pairSrc_sources (ps : List String) : Sources (pairSrc ps) gaussianEntries :=
  sources_of_blocks coord_iIndep (pairBlocks ps) fun N l l' h => pairBlocks_disjoint ps N l l' h

/-- A linear op's constants: the fan-in within `[1, b] N^f`, `s²` and `kf²` exact, from `N = 1`. -/
def fanConsts (b : ℝ) : LinearConsts := ⟨1, b, 1, 1, 1, 1, 1⟩

/-- The engine's linear op `g` (multiplier 1) executed on `d N` inputs with the `od N × d N` weights
    `s N ω (i, pair k j)`, the fan-in within `[1, b] N^f`. -/
noncomputable def linNode (b : ℝ) (g : GOp) (od d : ℝ → ℕ) (s : ℝ → ℝ) (k : ℕ) : Node WΩ where
  op := g.toFOp
  exec := linearExec od d (fun _ => 1) fun N ω i j => s N * ω (i, Nat.pair k j)
  κ := linearκ (fanConsts b)
  law := linearLaw (fanConsts b) true

/-- **`freshGaussianLinear` holds for `linNode`** on any input, its parameter `p ∈ ps` drawing block `ps.idxOf p`:
    no pretrained part or weight reuse, multiplier 1, the fan-in within `[1, b] N^f` and `s² = N^(2σ)`. -/
theorem linNode_pre (asm : String → Prop) (ps : List String) {b : ℝ} {g : GOp} {od d : ℝ → ℕ} {s : ℝ → ℝ} {p : String}
    {σ : Exp} {mu gr : Option Exp} (hp : p ∈ ps) (hpn : g.op.paramName = some p)
    (hσ : g.p = some ⟨some σ, mu, gr⟩) (hng : pretrainedShape g.p = false) (hf : g.ctx.factor = some Exp.one)
    (hcoh : initCoherent g.op g.ctx.assumptions = false) {f : Exp} (hfan : (fans g.op).1 = f)
    (hsz : ∀ N : ℝ, 1 ≤ N → 0 < od N ∧ N ^ val wA (fun _ => 1) f ≤ d N ∧
      (d N : ℝ) ≤ b * N ^ val wA (fun _ => 1) f ∧ s N ^ 2 = N ^ (2 * val wA (fun _ => 1) σ))
    (x : ℝ → WΩ → ℕ → ℝ) :
    freshGaussianLinear (fanConsts b) true wA (fun _ => 1) asm (pairSrc ps) (linNode b g od d s (ps.idxOf p))
      gaussianEntries ⟨[d], [x]⟩ od := by
  refine ⟨_, _, _, _, _, _, fun _ => 1, s, fun N ω i j => s N * ω (i, Nat.pair (ps.idxOf p) j), p, rfl, rfl, hσ,
    hpn, hng, hf, hcoh, rfl, rfl, rfl, pairSrc_sources ps, inferInstance, one_pos, one_pos, one_pos,
    ⟨fun N ω i j => ω (i, Nat.pair (ps.idxOf p) j), rfl, fun N _ => gaussRows_coords (B := pairBlocks ps)
      (fun _ i l => (i, Nat.pair (ps.idxOf p) l)) (fun i l l' h => Fin.ext (by simpa using h))
      fun i _ l _ => by simp [pairBlocks, hp]⟩, fun N hN _ => ?_⟩
  obtain ⟨h0, hlo, hhi, hs⟩ := hsz N hN
  have hfan' : (fans (linNode b g od d s (ps.idxOf p)).op.op).1 = f := hfan
  simp only [fanConsts, val_one, mul_zero, Real.rpow_zero, one_mul, one_pow, le_refl, and_true, hs, hfan']
  exact ⟨h0, hlo, hhi⟩

/-- The engine's zero-init bias op `g` (grown part O(1)), executed as `Ops.biasAdd` of zero entries. -/
noncomputable def biasNode (g : GOp) : Node WΩ where
  op := g.toFOp
  exec := fun _ _ xs j => Ops.biasAdd ((xs.headD fun _ => 0) j) 0
  κ := biasZeroκ Exp.one
  law := passLaw

/-- The engine's activation op `g`, executed entrywise by the moment witness `w`. -/
noncomputable def actNode {fn : String} (g : GOp) (w : ActMoments fn) : Node WΩ where
  op := g.toFOp
  exec := fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)
  κ := actκ w
  law := actLaw w

/-- A one-input transfer on a known input: the certificate of the rule's exponent. -/
theorem transfer_one {Ω : Type*} {n : Node Ω} {c : Cert} {e : Exp} (hm : n.missingFact [c] = none)
    (hf : n.fresh [c] = true) (hr : n.rule.rule [c.exp] = some e) :
    n.transfer [.ok c] = .ok (Cert.of e (n.κ [c]) (n.stated ++ c.stated).eraseDups (n.law [c]) (n.deps [c])) :=
  Node.transfer_of_certify (cs := [c]) hm (by simp [Node.certify, hf, hr])

/-- The all-ones input of one entry (`Mlp2`'s `x`: fan-in 1). -/
theorem one_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) :
    ConcF wA (fun _ => 1) asm S gaussianEntries (fun _ => 1) (fun _ _ _ => 1) (constCert 1 1) :=
  constCert_conc asm S one_pos (fun N _ => by simp [ms]) fun N _ => by simp [ms4]

/-! ### `Mlp2`, whole -/

/-- `Mlp2`'s parameters with a random init part, in block order. -/
def mlpSrc : List String := ["W_in", "W_h1", "W_out"]

namespace MlpW

/-! `Mlp2.ops` executed: `W_in` (1 → ⌈N⌉, unit weights), `W_h1` (⌈N⌉ → ⌈N⌉, variance `N^(-1)`), `W_out` (⌈N⌉ → 1,
    variance `N^(-2)`), the zero-init biases and the ReLUs. -/

noncomputable def wIn : Node WΩ := linNode 2 (Mlp2.ops[0]'(by decide)) (fun N => ⌈N⌉₊) (fun _ => 1) (fun _ => 1) 0
noncomputable def bIn : Node WΩ := biasNode (Mlp2.ops[1]'(by decide))
noncomputable def h0 : Node WΩ := actNode (Mlp2.ops[2]'(by decide)) reluMoments
noncomputable def wH1 : Node WΩ :=
  linNode 2 (Mlp2.ops[3]'(by decide)) (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun N => N ^ (-1/2 : ℝ)) 1
noncomputable def bH1 : Node WΩ := biasNode (Mlp2.ops[4]'(by decide))
noncomputable def h1 : Node WΩ := actNode (Mlp2.ops[5]'(by decide)) reluMoments
noncomputable def wOut : Node WΩ :=
  linNode 2 (Mlp2.ops[6]'(by decide)) (fun _ => 1) (fun N => ⌈N⌉₊) (fun N => N ^ (-1 : ℝ)) 2
noncomputable def bOut : Node WΩ := biasNode (Mlp2.ops[7]'(by decide))

end MlpW

open MlpW in
noncomputable def mlpNodes : List (Node WΩ) := [wIn, bIn, h0, wH1, bH1, h1, wOut, bOut]

/-- The nodes run exactly the engine's ops. -/
theorem mlpNodes_ops : mlpNodes.map (·.op) = Mlp2.ops.map GOp.toFOp := rfl

/-- `Mlp2`'s tensor sizes: the input and the output (fan-out 1) one entry, the hidden ones `⌈N⌉`. -/
noncomputable def mlpDim : ℕ → ℝ → ℕ
  | 0 | 7 | 8 => fun _ => 1
  | _ => fun N => ⌈N⌉₊

/-- `Mlp2`'s executed tensors: the all-ones input, then each node on the previous tensor (the graph is a chain). -/
noncomputable def mlpVal : ℕ → ℝ → WΩ → ℕ → ℝ
  | 0 => fun _ _ _ => 1
  | k + 1 => fun N ω => match mlpNodes[k]? with
    | some n => n.exec N ω [mlpVal k N ω]
    | none => fun _ => 0

noncomputable def mlpNet : Net WΩ := ⟨mlpDim, mlpVal⟩

/-- The certificates: Θ(1) two-sided through the hidden layers (`W_in`'s output a Gaussian mixture of ratio 2, the
    ReLU halving the lower constant, `W_h1`'s of ratio `2 · 12 / (1/2) = 48`), `W_out`'s Θ(N^(-1/2)), and `b_out`'s
    at the rule's exponent max(-1/2, 0) = 0 (the bias's grown part), upper only. -/
noncomputable def mlpCerts : List Cert :=
  [constCert 1 1,
    ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["W_in"]⟩,
    ⟨Exp.one, 2, some 1, 1, [], { m4 := some 12, gmix := some 2 }, some ["W_in"]⟩,
    ⟨Exp.one, 1, some (1 / 2), 1, [], { m4 := some 12 }, some ["W_in"]⟩,
    ⟨Exp.one, 2, some (1 / 2), 1, [], { m4 := some 144, gmix := some 48 }, some ["W_h1", "W_in"]⟩,
    ⟨Exp.one, 2, some (1 / 2), 1, [], { m4 := some 144, gmix := some 48 }, some ["W_h1", "W_in"]⟩,
    ⟨Exp.one, 1, some (1 / 4), 1, [], { m4 := some 144 }, some ["W_h1", "W_in"]⟩,
    ⟨Mlp2.width (-1/2), 2, some (1 / 4), 1, [], { m4 := some 1728, gmix := some 1152 },
      some ["W_out", "W_h1", "W_in"]⟩,
    ⟨Exp.one, 2, none, 1, [], { m4 := some 1728, gmix := some 1152 }, some ["W_out", "W_h1", "W_in"]⟩]

noncomputable def mlpFinal : List (Except String Cert) := mlpCerts.map .ok

open MlpW in
theorem mlp_certRun : certRun [constCert 1 1] mlpNodes = some mlpFinal := by
  have hle : Exp.le Exp.one Exp.one = true := by decide
  have hle' : Exp.le Exp.one (Mlp2.width (-(1/2))) = false := by decide +kernel
  have t1 : wIn.transfer [.ok mlpCerts[0]] = .ok mlpCerts[1] := by
    rw [transfer_one rfl rfl (by decide +kernel : wIn.rule.rule [Exp.one] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, wIn, linNode, linearκ, linearLaw, fanConsts, constCert, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t2 : bIn.transfer [.ok mlpCerts[1]] = .ok mlpCerts[2] := by
    rw [transfer_one rfl rfl (by decide +kernel : bIn.rule.rule [Exp.one] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, bIn, biasNode, biasZeroκ, passLaw, hle, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.bias,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t3 : h0.transfer [.ok mlpCerts[2]] = .ok mlpCerts[3] := by
    rw [transfer_one rfl rfl (by decide +kernel : h0.rule.rule [Exp.one] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, h0, actNode, actκ, actLaw, reluMoments, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.relu,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t4 : wH1.transfer [.ok mlpCerts[3]] = .ok mlpCerts[4] := by
    rw [transfer_one rfl rfl (by decide +kernel : wH1.rule.rule [Exp.one] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, wH1, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t5 : bH1.transfer [.ok mlpCerts[4]] = .ok mlpCerts[5] := by
    rw [transfer_one rfl rfl (by decide +kernel : bH1.rule.rule [Exp.one] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, bH1, biasNode, biasZeroκ, passLaw, hle, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.bias,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t6 : h1.transfer [.ok mlpCerts[5]] = .ok mlpCerts[6] := by
    rw [transfer_one rfl rfl (by decide +kernel : h1.rule.rule [Exp.one] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, h1, actNode, actκ, actLaw, reluMoments, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.relu,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t7 : wOut.transfer [.ok mlpCerts[6]] = .ok mlpCerts[7] := by
    rw [transfer_one rfl rfl (by decide +kernel : wOut.rule.rule [Exp.one] = some (Mlp2.width (-1/2)))]
    norm_num [mlpCerts, Cert.of, wOut, linNode, linearκ, linearLaw, fanConsts, Cert.m4e, Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.linear,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  have t8 : bOut.transfer [.ok mlpCerts[7]] = .ok mlpCerts[8] := by
    rw [transfer_one rfl rfl (by decide +kernel : bOut.rule.rule [Mlp2.width (-1/2)] = some Exp.one)]
    norm_num [mlpCerts, Cert.of, bOut, biasNode, biasZeroκ, passLaw, hle', Node.stated,
      statedOf, statedTable, Node.deps, FOp.deps, FOp.src, drawOf, drawTable, GOp.toFOp, Mlp2.ops, Mlp2.bias,
      List.lookup, List.eraseDups_cons, List.eraseDups_nil]
  simp only [mlpCerts, List.getElem_cons_zero, List.getElem_cons_succ, one_div] at t1 t2 t3 t4 t5 t6 t7 t8
  have i1 : wIn.op.inputs = [0] := rfl
  have i2 : bIn.op.inputs = [1] := rfl
  have i3 : h0.op.inputs = [2] := rfl
  have i4 : wH1.op.inputs = [3] := rfl
  have i5 : bH1.op.inputs = [4] := rfl
  have i6 : h1.op.inputs = [5] := rfl
  have i7 : wOut.op.inputs = [6] := rfl
  have i8 : bOut.op.inputs = [7] := rfl
  simpa [certRun, propagateV, mlpNodes, mlpFinal, mlpCerts, i1, i2, i3, i4, i5, i6, i7, i8, t1, t2, t3, t4, t5, t6,
    t7] using t8

/-- A fan-in of one entry lies within `[1, 2] N^0`. -/
theorem fan_one (N : ℝ) : N ^ val wA (fun _ => 1) Exp.one ≤ (1 : ℕ) ∧
    ((1 : ℕ) : ℝ) ≤ 2 * N ^ val wA (fun _ => 1) Exp.one := by
  simp only [val_one, Real.rpow_zero, Nat.cast_one]
  norm_num

/-- A fan-in of `⌈N⌉` entries lies within `[1, 2] N`. -/
theorem fan_width {N : ℝ} (hN : 1 ≤ N) : N ^ val wA (fun _ => 1) (Mlp2.width 1) ≤ ⌈N⌉₊ ∧
    (⌈N⌉₊ : ℝ) ≤ 2 * N ^ val wA (fun _ => 1) (Mlp2.width 1) := by
  obtain ⟨-, h1, h2⟩ := ceil_bounds hN
  simp only [val_wwidth, Rat.cast_one, Real.rpow_one]
  exact ⟨by linarith, h2⟩

/-- `s = N^q` has `s² = N^(2q)`. -/
theorem rpow_sq {N : ℝ} (hN : 1 ≤ N) (q : ℝ) : (N ^ q) ^ 2 = N ^ (2 * q) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  ring_nf

open MlpW in
/-- **The init composition applies to the engine's `Mlp2` graph, whole**: `Mlp2.ops` (input → `W_in` → zero-init
    `b_in` → ReLU → `W_h1` → zero-init `b_h1` → ReLU → `W_out` → zero-init `b_out`), executed with iid Gaussian
    weights of the declared init scales from disjoint blocks of one Gaussian field on an all-ones input, runs to
    `mlpFinal` (every tensor known, two-sided up to `W_out`'s output; `b_out`'s upper only, at the rule's exponent 0
    above its input's -1/2), every node meets its kind's precondition (`freshGaussianLinear`, `Pre.biasZero`,
    `Pre.actExec`), so every executed tensor lies within its certificate and the exponents are `propagate`'s. -/
theorem absint_witness_mlp2 (asm : String → Prop) :
    mlpNodes.map (·.op) = Mlp2.ops.map GOp.toFOp ∧ certRun [constCert 1 1] mlpNodes = some mlpFinal ∧
      (∀ i (hi : i < mlpFinal.length),
        ConcE wA (fun _ => 1) asm (pairSrc mlpSrc) gaussianEntries (mlpNet.dim i) (mlpNet.val i) mlpFinal[i]) ∧
      ∃ es, propagate ([constCert 1 1].map (·.exp)) (mlpNodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) mlpFinal es := by
  obtain ⟨hsound, hexp⟩ := absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (S := pairSrc mlpSrc)
    (fun _ => zero_le_one) gaussianEntries mlpNet mlpNodes [constCert 1 1] mlpFinal mlp_certRun
    (fun i hi => by
      obtain rfl : i = 0 := by simpa using hi
      exact one_conc asm _)
    (fun k hk => by
      simp only [mlpNodes, List.length_cons, List.length_nil] at hk
      interval_cases k <;> exact fun _ _ => rfl)
    (fun k hk => by
      simp only [mlpNodes, List.length_cons, List.length_nil] at hk
      interval_cases k
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm mlpSrc (p := "W_in") (by decide) rfl rfl
          rfl rfl (by decide +kernel) (f := Exp.one) (by decide +kernel)
          (fun N hN => ⟨(ceil_bounds hN).1, (fan_one N).1, (fan_one N).2, by simp [val_one]⟩) _⟩
      · exact ⟨_, biasZero_kindSound "bias" (Or.inl rfl), _, _, _, fun _ _ _ => 0, rfl, rfl, rfl, rfl,
          fun _ _ _ => rfl, rfl, rfl⟩
      · exact ⟨_, act_kindSound reluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm mlpSrc (p := "W_h1") (by decide) rfl rfl
          rfl rfl (by decide +kernel) (f := Mlp2.width 1) (by decide +kernel)
          (fun N hN => ⟨(ceil_bounds hN).1, (fan_width hN).1, (fan_width hN).2, by
            rw [rpow_sq hN, val_wwidth]
            norm_num⟩) _⟩
      · exact ⟨_, biasZero_kindSound "bias" (Or.inl rfl), _, _, _, fun _ _ _ => 0, rfl, rfl, rfl, rfl,
          fun _ _ _ => rfl, rfl, rfl⟩
      · exact ⟨_, act_kindSound reluMoments, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · exact ⟨_, linear_init_kindSound (fanConsts 2) true, linNode_pre asm mlpSrc (p := "W_out") (by decide) rfl rfl
          rfl rfl (by decide +kernel) (f := Mlp2.width 1) (by decide +kernel)
          (fun N hN => ⟨one_pos, (fan_width hN).1, (fan_width hN).2, by
            rw [rpow_sq hN, val_wwidth]
            norm_num⟩) _⟩
      · exact ⟨_, biasZero_kindSound "bias" (Or.inl rfl), _, _, _, fun _ _ _ => 0, rfl, rfl, rfl, rfl,
          fun _ _ _ => rfl, rfl, rfl⟩)
  exact ⟨mlpNodes_ops, mlp_certRun, hsound, hexp fun v hv => by
    simp only [mlpFinal, mlpCerts, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩⟩

end TensorEngine.AbsInt
