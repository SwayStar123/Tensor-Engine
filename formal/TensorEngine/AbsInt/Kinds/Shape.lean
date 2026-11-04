/- Local soundness of the shape-preserving kinds under `Pre/Shape.lean`: the rule's exponent (via `forwardNode_ok`,
   the generated rule read as in `forward_scale_sound` / `forward_reshape_sound` / `identity_rule_sets`) and the
   executed op's mean-square identity (`gain_forward_identity_holds`, `reshape_forward_identity_holds`). -/
import TensorEngine.AbsInt.Pre.Shape
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.RuleCheck.LangSound

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- `ms` is the executed `Ops.meanSquare` of the first `d` entries. -/
theorem ms_eq_meanSquare (d : ℕ) (v : ℕ → ℝ) : ms d v = Ops.meanSquare d (fun i : Fin d => v i) := by
  rw [Ops.meanSquare_eq, ms, Finset.sum_range]

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} {x e : Exp}

/-- The rule's output exponent for `scale`: the multiplier's plus the input's. -/
theorem scale_rule_val (hk : op.kind = "scale") (hng : pretrainedShape p = false) {k : Exp}
    (hf : ctx.factor = some k) (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r k + val A r x := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, hf, nth, need, Claim.exponent, Claim.termValue, Claims.GAIN_FORWARD] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp [maxList] at hm
  subst hm
  simp

/-- The rule's output exponent for `reshape`: the input's. -/
theorem reshape_rule_val (hk : op.kind = "reshape") (hng : pretrainedShape p = false)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) : val A r e = val A r x := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, Claims.RESHAPE_FORWARD] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp [maxList] at hm
  subst hm
  simp

/-- The rule's output exponent for a kind whose forward rule is its input: the input's. -/
theorem identity_rule (hk : op.kind ∈ Pre.identityKinds) (hng : pretrainedShape p = false)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) : e = x := by
  obtain ⟨rs, hrs, hf⟩ := identity_rule_sets _ hk
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng, forwardPrim_gen hrs] at hrun
  simp [RuleSet.runForward, hf, eval, nth, need] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simpa [maxList] using hm.symm

end rule

/-- A one-input node's transfer: the input's certificate `c0` and the rule's exponent `e` for `[c0.exp]`. -/
theorem transfer_one {n : Node Ω} {j : ℕ} (hin : n.op.inputs = [j]) {μ : Measure Ω} {X : Net Ω} {cs : List Cert}
    {c : Cert} (hcs : List.Forall₂ (fun j c => Holds A r (X.q μ j) c) n.op.inputs cs) (h : n.transfer cs = some c) :
    ∃ c0 e, Holds A r (X.q μ j) c0 ∧ (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule [c0.exp] = some e ∧
      c = Cert.of e (n.κ [c0]) (n.stated ++ c0.stated) := by
  rw [hin] at hcs
  obtain ⟨c0, hc0, rfl⟩ : ∃ c0, Holds A r (X.q μ j) c0 ∧ cs = [c0] := by
    cases hcs with
    | cons h0 h1 => cases h1; exact ⟨_, h0, rfl⟩
  simp only [Node.transfer, Node.rule, List.map_cons, List.map_nil, Option.map_eq_some_iff] at h
  obtain ⟨e, he, rfl⟩ := h
  exact ⟨c0, e, hc0, he, by simp⟩

/-- Output equal to the input's quantity (same size, entries with the same mean square). -/
theorem q_congr {μ : Measure Ω} {X : Net Ω} {out j : ℕ} (hd : ∀ N, X.dim out N = X.dim j N)
    (hv : ∀ N ω, ms (X.dim out N) (X.val out N ω) = ms (X.dim j N) (X.val j N ω)) :
    X.q μ out = X.q μ j := by
  funext N
  simp only [Net.q, hv]

/-- **`identity` kinds** (stream, stop_gradient, spatial_pool, depth_stack: forward rule `input 0`) executed as the
    identity: the rule's exponent is the input's and the input's certificate holds unchanged. -/
theorem identity_kindSound (k : String) (hk : k ∈ Pre.identityKinds) :
    KindSound k (Pre.identityExec (Ω := Ω)) := by
  intro A r _ n μ X out hkind ⟨j, hin, hng, hexec, hκ, hd⟩ hcomp cs c hcs hc
  obtain ⟨c0, e, h0, he, rfl⟩ := transfer_one hin hcs hc
  have hq : X.q μ out = X.q μ j := by
    refine q_congr hd fun N ω => ?_
    rw [hcomp N ω, hexec, hin]
    simp only [List.map_cons, List.map_nil, List.headD_cons, hd]
  rw [hq]
  obtain rfl := identity_rule (hkind ▸ hk) hng (by rwa [hin] at he)
  simp only [Cert.of, hκ, Pre.passκ]
  exact h0

/-- **`reshape`** executed as `Ops.reindex` by a bijection: the mean square is preserved exactly, so the input's
    certificate (two-sided if the input's is) holds unchanged at the rule's exponent. -/
theorem reshape_kindSound : KindSound "reshape" (Pre.reshapeExec (Ω := Ω)) := by
  intro A r _ n μ X out hkind ⟨j, hin, hng, σ, hσ, hexec, hκ⟩ hcomp cs c hcs hc
  obtain ⟨c0, e, h0, he, rfl⟩ := transfer_one hin hcs hc
  have hbij : ∀ N, X.dim out N = X.dim j N := fun N => by
    simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))
  have hq : X.q μ out = X.q μ j := by
    refine q_congr hbij fun N ω => ?_
    rw [hcomp N ω, hexec, hin, ms_eq_meanSquare, ms_eq_meanSquare]
    simp only [List.map_cons, List.map_nil, List.headD_cons]
    have := (reshape_forward_identity_holds _ _ (σ N) (fun t : Fin (X.dim j N) => X.val j N ω t)).2 (hσ N)
    rw [← this]
    simp [Ops.reindex]
    rfl
  have hv := reshape_rule_val (A := A) (r := r) hkind hng (by rwa [hin] at he)
  rw [hq]
  obtain ⟨hl, hh⟩ := h0
  refine ⟨by simpa [Cert.of, hκ, Pre.passκ] using hl, fun N hN hN0 => ?_⟩
  simp only [Cert.of, hκ, Pre.passκ, hv] at hN0 ⊢
  exact hh N hN hN0

/-- The expected mean square is nonnegative. -/
theorem q_nonneg (μ : Measure Ω) (X : Net Ω) (i : ℕ) (N : ℝ) : 0 ≤ X.q μ i N :=
  integral_nonneg fun _ => div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- **`scale`** executed as `Ops.scaleBy` by `kf N` (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` for the rule's
    factor `k` along the ray `(A, r)`): `E ms (kf x) = kf² E ms x`, so the output holds the certificate with exponent
    `val k + val x` (the rule's), upper constant `cHi · hi`, lower constant `cLo · lo` when the input is two-sided, and
    threshold `max N0 N0'`. -/
theorem scale_sound (A : Finset String) (r : String → ℝ) (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) (n : Node Ω) (μ : Measure Ω)
    (X : Net Ω) (out : ℕ) (hkind : n.op.op.kind = "scale") (hpre : Pre.scale A r kf cHi cLo N0 n μ X out) :
    n.Sound A r μ X out := by
  obtain ⟨j, k, hin, hng, hf, hexec, hκ, hd, hcLo, hk⟩ := hpre
  intro hcomp cs c hcs hc
  obtain ⟨c0, e, h0, he, rfl⟩ := transfer_one hin hcs hc
  have hq : ∀ N, X.q μ out N = kf N ^ 2 * X.q μ j N := fun N => by
    simp only [Net.q]
    rw [← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only
    rw [hcomp N ω, hexec, hin, hd N, ms_eq_meanSquare, ms_eq_meanSquare]
    simpa [Ops.scaleBy] using (gain_forward_identity_holds (X.dim j N) 0 0 (fun _ => 0)
      (fun t : Fin (X.dim j N) => X.val j N ω t)).2.1 (kf N)
  have hv := scale_rule_val (A := A) (r := r) hkind hng hf (by rwa [hin] at he)
  obtain ⟨hl, hh⟩ := h0
  refine ⟨fun l hl' => ?_, fun N hN hN0 => ?_⟩
  · simp only [Cert.of, hκ, Pre.scaleκ, Option.map_eq_some_iff] at hl'
    obtain ⟨l0, hl0, rfl⟩ := hl'
    exact mul_pos hcLo (hl l0 hl0)
  simp only [Cert.of, hκ, Pre.scaleκ, hv, max_le_iff] at hN0 ⊢
  obtain ⟨hu, hlo⟩ := hh N hN hN0.1
  obtain ⟨hku, hkl⟩ := hk N hN hN0.2
  have hN' : 0 < N := by linarith
  have hsplit : N ^ (2 * (val A r k + val A r c0.exp)) = N ^ (2 * val A r k) * N ^ (2 * val A r c0.exp) := by
    rw [← Real.rpow_add hN']; ring_nf
  have hpow : 0 ≤ N ^ (2 * val A r k) := Real.rpow_nonneg hN'.le _
  have hq0 := q_nonneg μ X j N
  rw [hq N, hsplit]
  refine ⟨?_, fun l' hl' => ?_⟩
  · calc kf N ^ 2 * X.q μ j N ≤ kf N ^ 2 * (c0.hi * N ^ (2 * val A r c0.exp)) :=
          mul_le_mul_of_nonneg_left hu (sq_nonneg _)
      _ ≤ cHi * N ^ (2 * val A r k) * (c0.hi * N ^ (2 * val A r c0.exp)) :=
          mul_le_mul_of_nonneg_right hku (hq0.trans hu)
      _ = _ := by ring
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl'
    have hlp := hlo l0 hl0
    calc cLo * l0 * (N ^ (2 * val A r k) * N ^ (2 * val A r c0.exp))
        = (cLo * N ^ (2 * val A r k)) * (l0 * N ^ (2 * val A r c0.exp)) := by ring
      _ ≤ kf N ^ 2 * X.q μ j N :=
          mul_le_mul hkl hlp (mul_nonneg (hl l0 hl0).le (Real.rpow_nonneg hN'.le _)) (sq_nonneg _)

/-! ### Non-vacuity -/

/-- Every precondition is satisfiable. `Pre.scale` on the growing ray (one axis, `width ~ N`) with the multiplier
    `N^(-1/2)`, whose exponent `width (-1/2)` is nonzero; `Pre.identityExec` and `Pre.reshapeExec` by any node of the
    kind with one input (a one-entry tensor, the identity bijection). -/
theorem scale_pre_witness (μ : Measure Ω) : ∃ (n : Node Ω) (X : Net Ω) (out : ℕ), n.op.op.kind = "scale" ∧
    Pre.scale wA wr (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 n μ X out := by
  refine ⟨⟨⟨{ kind := "scale" }, [0], none, { factor := some (Mlp2.width (-1 / 2)) }⟩,
    fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1 / 2 : ℝ)), Pre.scaleκ 1 1 1, []⟩,
    ⟨fun _ _ => 1, fun _ _ _ _ => 0⟩, 1, rfl, 0, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, fun _ => rfl,
    one_pos, fun N hN _ => ?_⟩
  have hv : (2 : ℝ) * val wA wr (Mlp2.width (-1 / 2)) = -1 := by
    rw [val_width]; push_cast; norm_num
  rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

theorem identity_pre_witness (μ : Measure Ω) : ∃ (n : Node Ω) (X : Net Ω) (out : ℕ), n.op.op.kind = "stream" ∧
    Pre.identityExec n μ X out :=
  ⟨⟨⟨{ kind := "stream" }, [0], none, {}⟩, fun _ _ xs => xs.headD fun _ => 0, Pre.passκ, []⟩,
    ⟨fun _ _ => 1, fun _ _ _ _ => 0⟩, 1, rfl, 0, rfl, rfl, rfl, rfl, fun _ => rfl⟩

theorem reshape_pre_witness (μ : Measure Ω) : ∃ (n : Node Ω) (X : Net Ω) (out : ℕ), n.op.op.kind = "reshape" ∧
    Pre.reshapeExec n μ X out :=
  ⟨⟨⟨{ kind := "reshape" }, [0], none, {}⟩, fun N _ xs i => if h : i < 1 then
      Ops.reindex (fun _ : Fin 1 => (0 : Fin 1)) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0,
    Pre.passκ, []⟩, ⟨fun _ _ => 1, fun _ _ _ _ => 0⟩, 1, rfl, 0, rfl, rfl, fun _ _ => 0,
    fun _ => ⟨fun a b _ => Subsingleton.elim a b, fun b => ⟨0, Subsingleton.elim _ _⟩⟩, rfl, rfl⟩

end TensorEngine.AbsInt
