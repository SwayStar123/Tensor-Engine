/- The generated forward rules read for the linear op at init and a coherent contraction (`GenFwdHyp`,
   `LangReads.lean`), and `exGraph_bounds`: the graph theorem (`forward_graph_sound_of_claims`, through `FwdHyp.gen`)
   run on a concrete linear -> relu -> linear chain. Every activation is `LangAct.lean`'s `genFwdHyp_act`, a rule that
   is its input `LangReads.lean`'s `genFwdHyp_identity`. -/
import TensorEngine.Proofs.RuleCheck.BridgeGraph
import TensorEngine.Proofs.RuleCheck.LangAct
import TensorEngine.Proofs.RuleCheck.WitnessNet
import TensorEngine.Rules.Examples

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A linear op at init (random part, no weight reuse) is read by its generated rule
    from the hypotheses of the hand-written per-op theorem (`forward_linear_init_sound`): claims.LINEAR_INIT_FORWARD on
    the real quantities, its weight's and multiplier's scales, the fan-in an exact size. -/
theorem linear_init_forward_reads (op : OpInfo) (x σ k : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (qx qy s2 kk n : ℝ → ℝ) (hx : Upper A r qx x) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * s2 N * (n N * qx N))) :
    Reads A r { op, xs := x :: rest, p := some ⟨some σ, μ, g⟩, ctx } Gen.linear.forward qy := by
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_in" then (fun N => n N ^ 2)
    else if nm = "x" then qx else kk
  refine Reads.iteFalse ?_ (Reads.iteFalse ?_
    (Reads.claim Q ?_ ?_ (fun h => by simp at h) (fun h => by simp at h) K ?_))
  · intro s v s' h
    simp [holds, eval, Env.var, need] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro s v s' h
    simp [holds, Env.flag, hcoh] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro nm N hN
    simp only [Q]
    split_ifs
    · exact h0.1 N hN
    · exact sq_nonneg _
    · exact h0.2.1 N hN
    · exact h0.2.2 N hN
  · intro s vals s' h nv hnv
    simp [evalArgs, eval, Env.var, need, nth, hf] at h
    obtain ⟨rfl, -⟩ := h
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hnv
    rcases hnv with rfl | rfl | rfl | rfl <;>
    · refine Or.inr ⟨_, rfl, fun t ht p hp hpn => ?_⟩
      simp only [LINEAR_INIT_FORWARD, List.mem_singleton] at ht
      subst ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> simp [Q] at hpn ⊢
      all_goals first | exact hs2 | exact upper_count hn | exact hx | exact hkk
  · intro N hN
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    refine (hid N hN).trans_eq ?_
    congr 1
    simp [claimSum, termProd, LINEAR_INIT_FORWARD, Q]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    ring

/-- **`GenFwdHyp` is inhabited for a linear op at init**, from the hypotheses of the hand-written per-op theorem. -/
theorem genFwdHyp_linear_init (op : OpInfo) (ctx : Ctx) (σ k : Exp) (μ g : Option Exp) (hk : op.kind = "linear")
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false) (qx qy s2 kk n : ℝ → ℝ)
    (rest : List (ℝ → ℝ)) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * s2 N * (n N * qx N))) :
    GenFwdHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy := by
  refine ⟨Gen.linear, by simp [Gen.forwardRules, hk], fun es hes => ?_⟩
  cases hes with
  | cons hx _ => exact linear_init_forward_reads op _ σ k _ μ g ctx hf hcoh qx qy s2 kk n hx hs2 hkk hn h0 K hid

/-- A contraction of distinct operands read coherent at init along some contracted dims (`coherentSizeOf`, of count
    `c = N^coh`) is read by its generated rule from claims.CONTRACT_SELF_DIAGONAL over those dims and
    claims.EQUICORRELATED_SUM (independent) over the rest (`m = N^(over - coh)`): `hid`, E[S²] ≤ K kk c² m qx qy, the
    bound of a sum whose terms differing along a CLT dim are uncorrelated. -/
theorem contract_coherent_forward_reads (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (o x y k : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (hs : op.sameInputs = false) (hcoh : initCoherent op ctx.assumptions = true)
    (ho : op.over = some o) (hf : ctx.factor = some k) (qx qy qz kk c m : ℝ → ℝ) (hx : Upper A r qx x)
    (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hc : ∀ N : ℝ, 1 ≤ N → c N = N ^ val A r (coherentSizeOf op ctx.assumptions))
    (hm : ∀ N : ℝ, 1 ≤ N → m N = N ^ val A r (o.sub (coherentSizeOf op ctx.assumptions)))
    (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * c N ^ 2 * m N * qx N * qy N)) :
    Reads A r { op, xs := x :: y :: rest, p, ctx } Gen.contract.forward qz := by
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else if nm = "b" then qy
    else if nm = "size" then (fun N => c N ^ 2) else kk
  have nm := count_nonneg hm
  have nq : Nonneg fun N => kk N * c N ^ 2 * qx N * qy N := fun N hN =>
    mul_nonneg (mul_nonneg (mul_nonneg (h0.2.2 N hN) (sq_nonneg _)) (h0.1 N hN)) (h0.2.1 N hN)
  refine Reads.iteFalse ?_ (Reads.iteTrue ?_ (Reads.sum (qa := fun N => kk N * c N ^ 2 * qx N * qy N) (qb := m)
    (Reads.claim Q ?_ ?_ (fun h => by simp at h) (fun h => by simp at h) 1 ?_) (Reads.leaf ?_) ⟨nq, nm⟩ K ?_))
  · intro s v s' h
    simp [holds, Env.flag, hs] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro s v s' h
    simp [holds, Env.flag, hcoh] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro nm N hN
    simp only [Q]
    split_ifs
    · exact h0.1 N hN
    · exact h0.2.1 N hN
    · exact sq_nonneg _
    · exact h0.2.2 N hN
  · intro s vals s' h nv hnv
    simp [evalArgs, eval, Env.var, need, nth, hf] at h
    obtain ⟨rfl, -⟩ := h
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hnv
    rcases hnv with rfl | rfl | rfl | rfl <;>
    · refine Or.inr ⟨_, rfl, fun t ht p hp hpn => ?_⟩
      simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton] at ht
      subst ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> simp [Q] at hpn ⊢
      all_goals first | exact hx | exact hy | exact upper_count hc | exact hkk
  · intro N hN
    simp [claimSum, termProd, CONTRACT_SELF_DIAGONAL, Q]
    linarith [mul_comm (kk N * c N ^ 2) (qx N * qy N)]
  · intro s ts s' hrun _
    simp [eval, Env.var, Env.str, need, oneTerm, ho] at hrun
    have heff : effectiveCount (o.sub (coherentSizeOf op ctx.assumptions)) "independent"
        = pure ((o.sub (coherentSizeOf op ctx.assumptions)).smul 1) := by
      simp [effectiveCount, Claim.value, EQUICORRELATED_SUM]
    refine sumGains_sound hr _ _ "independent" heff s ts s' hrun m m m hm
      (fun N hN => by rw [hm N hN, val_smul]; simp) 1 fun N hN => ?_
    have := div_nonneg (sq_nonneg (m N)) (nm N hN)
    linarith
  · intro N hN
    calc qz N ≤ K * (kk N * c N ^ 2 * m N * qx N * qy N) := hid N hN
      _ = K * ((kk N * c N ^ 2 * qx N * qy N) * m N) := by ring

/-- **`GenFwdHyp` for a contraction of distinct operands coherent at init along some contracted dims**, from
    `contract_coherent_forward_reads`' hypotheses. -/
theorem genFwdHyp_contract_coherent (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx)
    (over k : Exp) (hk : op.kind = "contract") (hs : op.sameInputs = false)
    (hcoh : initCoherent op ctx.assumptions = true) (ho : op.over = some over) (hf : ctx.factor = some k)
    (qx qy qz kk c m : ℝ → ℝ) (rest : List (ℝ → ℝ)) (hkk : Upper A r kk k)
    (hc : ∀ N : ℝ, 1 ≤ N → c N = N ^ val A r (coherentSizeOf op ctx.assumptions))
    (hm : ∀ N : ℝ, 1 ≤ N → m N = N ^ val A r (over.sub (coherentSizeOf op ctx.assumptions)))
    (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * c N ^ 2 * m N * qx N * qy N)) :
    GenFwdHyp A r op p ctx (qx :: qy :: rest) qz := by
  refine ⟨Gen.contract, by simp [Gen.forwardRules, hk], fun es hes => ?_⟩
  cases hes with | cons hx hes => cases hes with | cons hy _ =>
    exact contract_coherent_forward_reads hr op over _ _ k _ p ctx hs hcoh ho hf qx qy qz kk c m hx hy hkk hc hm
      h0 K hid

/-! ### A concrete graph through the generated rules -/

/-- The graph op of an evaluator op (`Rules/Examples.lean`). -/
def GOp.toFOp (g : GOp) : FOp := ⟨g.op, g.inputs, g.p, g.ctx⟩

/-- Tensors: 0 the input, 1 `W_in x`, 2 its ReLU, 3 `W_out` of that (`Mlp2.ops` without the biases, Adam's scales). -/
def exOps : List FOp :=
  [(Mlp2.linear "W_in" 0 Exp.one (Mlp2.width 1) Exp.one Exp.one Exp.one).toFOp,
   (Mlp2.relu "h" 1 (Mlp2.width 1)).toFOp,
   (Mlp2.linear "W_out" 2 (Mlp2.width 1) Exp.one (Mlp2.width (-1)) (Mlp2.width (-1)) Exp.one).toFOp]

/-- The forward propagation of the chain (computed by the kernel): scale 1 through the ReLU, width^(-1/2) at the output. -/
theorem exOps_propagate : propagate [Exp.one] (exOps.map fun o => forwardNode o.op o.inputs o.p o.ctx)
    = some [Exp.one, Exp.one, Exp.one, Mlp2.width (-1/2)] := by decide +kernel

/-- The real quantities of the chain's tensors on the ray `width ~ N` (positive, none identically zero): the input
    second moment 1, `W_in`'s output 1 (init variance 1, fan-in 1), its ReLU half of that, and `W_out`'s output with
    init variance N^(-2) and fan-in N. -/
noncomputable def exQ : Nat → ℝ → ℝ
  | 0 => fun _ => 1
  | 1 => fun _ => 1
  | 2 => fun _ => 1 / 2
  | _ => fun N => N ^ (-2 : ℝ) * (N ^ (1 : ℝ) * (1 / 2))

theorem exQ_pos (i : Nat) (hi : i < 4) (N : ℝ) (hN : 1 ≤ N) : 0 < exQ i N := by
  have hN0 : 0 < N := by linarith
  match i, hi with
  | 0, _ => simp [exQ]
  | 1, _ => simp [exQ]
  | 2, _ => simp [exQ]
  | 3, _ => simp only [exQ]; positivity

theorem exOps_fans0 : (fans exOps[0].op).1 = Exp.one := by rfl

theorem exOps_fans2 : (fans exOps[2].op).1 = Mlp2.width 1 := by rfl

theorem exSel : Cases.select "relu" actForwardCases
    = some (.claim ACT_RELU_FORWARD (.cons "x" (.input 0) .nil) false) := by rfl

/-- **The graph theorem on a concrete graph, every op through the generated rules.** For the chain linear -> ReLU ->
    linear, each op's `GenFwdHyp` holds (`genFwdHyp_linear_init`, `genFwdHyp_act_claim`) for the explicit quantities `exQ`, so
    each has the scale the kernel-computed propagation gives it: 1, 1, 1, width^(-1/2) (`exQ_pos`: all positive). -/
theorem exGraph_bounds : ∀ i (hi : i < 4),
    Upper wA wr (exQ i) [Exp.one, Exp.one, Exp.one, Mlp2.width (-1/2)][i] := by
  refine forward_graph_sound_of_claims wr_nonneg exQ exOps [Exp.one] _ exOps_propagate (fun i hi => ?_)
    fun k hk => ?_
  · obtain rfl : i = 0 := by simpa using hi
    exact ⟨1, fun N hN => by simp [exQ]⟩
  · have hlen : exOps.length = 3 := rfl
    rw [hlen] at hk
    match k, hk with
    | 0, _ =>
      exact FwdHyp.gen (genFwdHyp_linear_init _ _ Exp.one Exp.one (some Exp.one) (some Exp.one) rfl rfl rfl
        (qx := exQ 0) (qy := exQ 1) (s2 := fun _ => 1) (kk := fun _ => 1) (n := fun _ => 1) [] ⟨1, fun N hN => by simp⟩
        ⟨1, fun N hN => by simp⟩ (fun N hN => by rw [exOps_fans0]; simp)
        ⟨fun N hN => by simp, fun N hN => by simp [exQ], fun N hN => by simp⟩ 1 (fun N hN => by simp [exQ])) rfl
    | 1, _ =>
      refine FwdHyp.gen (genFwdHyp_act_claim wr_nonneg rfl ACT_RELU_FORWARD exSel (fun N hN => by simp [exQ])
        fun _ => ⟨1, fun N hN => ?_⟩) rfl
      simp [claimSum, termProd, ACT_RELU_FORWARD, exQ]
      norm_num
    | 2, _ =>
      refine FwdHyp.gen (genFwdHyp_linear_init _ _ (Mlp2.width (-1)) Exp.one (some (Mlp2.width (-1)))
        (some (Mlp2.width (-1))) rfl rfl rfl (qx := exQ 2) (qy := exQ 3) (s2 := fun N => N ^ (-2 : ℝ))
        (kk := fun _ => 1) (n := fun N => N ^ (1 : ℝ)) [] ⟨1, fun N hN => ?_⟩ ⟨1, fun N hN => by simp⟩
        (fun N hN => by rw [exOps_fans2, val_width]; norm_num)
        ⟨fun N hN => by positivity, fun N hN => by simp [exQ], fun N hN => by simp⟩ 1 (fun N hN => ?_)) rfl
      · rw [val_width]
        norm_num
      · simp [exQ]
    | n + 3, h => exact absurd h (by omega)

end TensorEngine.Rules
