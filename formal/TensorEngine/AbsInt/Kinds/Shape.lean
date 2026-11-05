/- Local soundness of the shape-preserving kinds under `Pre/Shape.lean`: the rule's exponent (via `forwardNode_ok`,
   the generated rule read as in `forward_scale_sound` / `forward_reshape_sound` / `identity_rule_sets`) and the
   executed op's mean-square identity (`gain_forward_identity_holds`, `reshape_forward_identity_holds`). -/
import TensorEngine.AbsInt.Pre.Shape
import TensorEngine.AbsInt.Obligation
import TensorEngine.Proofs.ElementwiseClaims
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
theorem identity_rule (hk : ∃ rs, Gen.forwardRules op.kind = some rs ∧ rs.forward = .input 0) (hng : pretrainedShape p = false)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) : e = x := by
  obtain ⟨rs, hrs, hf⟩ := hk
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng, forwardPrim_gen hrs] at hrun
  simp [RuleSet.runForward, hf, eval, nth, need] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simpa [maxList] using hm.symm

end rule

/-- Same mean squares (at the same `N`) and the exponents' values: the input's certificate holds of the output with
    the same constants, whatever stated assumptions the output's certificate adds. -/
theorem conc_pass {μ : Measure Ω} {asm : String → Prop} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {c0 : Cert}
    (hms : ∀ N ω, ms (od N) (w N ω) = ms (d N) (v N ω)) (e : Exp) (hval : val A r e = val A r c0.exp)
    (st : List String) (hst : ∀ s ∈ c0.stated, s ∈ st) (h0 : Conc A r asm μ d v c0) :
    Conc A r asm μ od w ⟨e, c0.hi, c0.lo, c0.N0, st⟩ := by
  intro hasm
  obtain ⟨hi, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  have hf : ∀ N, (fun ω => ms (od N) (w N ω)) = fun ω => ms (d N) (v N ω) := fun N => funext (hms N)
  have hq : ems μ od w = ems μ d v := funext fun N => by simp only [ems, hf N]
  refine ⟨fun N hN => by rw [hf N]; exact hi N hN, ?_⟩
  rw [hq]
  simpa only [Holds, hval] using hh

/-- **Kinds whose forward rule is `input 0`** executed as the identity: the rule's exponent is the input's and the
    input's certificate holds unchanged. -/
theorem identity_kindSound (k : String) (hk : ∃ rs, Gen.forwardRules k = some rs ∧ rs.forward = .input 0) :
    KindSound k (Pre.identityExec (Ω := Ω)) := by
  intro A r _ asm n μ ins od hkind ⟨d, v, hd, hv, hng, hexec, hκ, hod⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, rfl⟩ := certify_one hd hv hcs hc
  obtain rfl := identity_rule (hkind ▸ hk) hng he
  subst hod
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, Pre.passκ]
  exact conc_pass (fun _ _ => rfl) _ rfl _ (stated_sub (List.Subset.refl _)) h0

/-- **`reshape`** executed as `Ops.reindex` by a bijection: the mean square is preserved exactly, so the input's
    certificate (two-sided if the input's is) holds unchanged at the rule's exponent. -/
theorem reshape_kindSound : KindSound "reshape" (Pre.reshapeExec (Ω := Ω)) := by
  intro A r _ asm n μ ins od hkind ⟨d, v, hd, hv, hng, σ, hσ, hexec, hκ⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, rfl⟩ := certify_one hd hv hcs hc
  have hbij : ∀ N, od N = d N := fun N => by simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, Pre.passκ]
  refine conc_pass (fun N ω => ?_) e (reshape_rule_val hkind hng he) _ (stated_sub (List.Subset.refl _)) h0
  rw [ms_eq_meanSquare, ms_eq_meanSquare]
  have := (reshape_forward_identity_holds _ _ (σ N) (fun t : Fin (d N) => v N ω t)).2 (hσ N)
  rw [← this]
  simp [Ops.reindex]
  rfl

/-- **`scale`** executed as `Ops.scaleBy` by `kf N` (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` for the rule's
    factor `k` along the ray): `E ms (kf x) = kf² E ms x`, so the output is integrable and holds the certificate with
    exponent `val k + val x` (the rule's), upper constant `cHi · hi`, lower constant `cLo · lo` when the input is
    two-sided, and threshold `max N0' N0`. -/
theorem scale_kindSound (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : KindSound "scale" (Pre.scale kf cHi cLo N0 (Ω := Ω)) := by
  intro A r _ asm n μ ins od hkind ⟨d, v, k, hd, hv, hng, hf, hexec, hκ, hod, hcLo, hk⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, rfl⟩ := certify_one hd hv hcs hc
  subst hod
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  have hval := scale_rule_val (A := A) (r := r) hkind hng hf he
  have hms : ∀ N ω, ms (od N) (fun i => Ops.scaleBy (v N ω i) (kf N)) = kf N ^ 2 * ms (od N) (v N ω) := fun N ω => by
    rw [ms_eq_meanSquare, ms_eq_meanSquare]
    simpa [Ops.scaleBy] using (gain_forward_identity_holds (od N) 0 0 (fun _ => 0)
      (fun t : Fin (od N) => v N ω t)).2.1 (kf N)
  intro hasm
  obtain ⟨hi, hh⟩ := h0 fun s hs => hasm s (stated_sub (List.Subset.refl _) s hs)
  refine ⟨fun N hN => by simp only [hms]; exact (hi N hN).const_mul _, ?_⟩
  simp only [Holds, Cert.of, hκ, Pre.scaleκ, hval]
  refine Within.mul hh (fun N => kf N ^ 2) (fun N => N ^ (2 * val A r k)) (le_max_left _ _) rfl lo_map
    (fun _ => hcLo) fun N hN hN' => ?_
  obtain ⟨hku, hkl⟩ := hk N hN ((le_max_right _ _).trans hN')
  exact ⟨by simp only [ems, hms, integral_const_mul], by rw [mul_add, Real.rpow_add (by linarith)],
    ems_nonneg μ od v N, Real.rpow_nonneg (by linarith) _, sq_nonneg _, hku, fun _ => hkl⟩

/-! ### Non-vacuity -/

/-- Every precondition is satisfiable: `Pre.scale` on the growing ray (one axis, `width ~ N`) with the multiplier
    `N^(-1/2)`, whose exponent `width (-1/2)` is nonzero; `Pre.identityExec` and `Pre.reshapeExec` by a one-input
    node of the kind on a one-entry tensor (the identity bijection). -/
theorem scale_pre_witness (asm : String → Prop) (μ : Measure Ω) : ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ),
    n.op.op.kind = "scale" ∧ Pre.scale (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 wA wr asm n μ ins od := by
  refine ⟨⟨⟨{ kind := "scale" }, [0], none, { factor := some (Mlp2.width (-1 / 2)) }⟩,
    fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1 / 2 : ℝ)), Pre.scaleκ 1 1 1⟩,
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl,
    rfl, one_pos, fun N hN _ => ?_⟩
  have hv : (2 : ℝ) * val wA wr (Mlp2.width (-1 / 2)) = -1 := by
    rw [val_width]; push_cast; norm_num
  rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

theorem identity_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "stream" ∧ Pre.identityExec A r asm n μ ins od :=
  ⟨⟨⟨{ kind := "stream" }, [0], none, {}⟩, fun _ _ xs => xs.headD fun _ => 0, Pre.passκ⟩,
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem reshape_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "reshape" ∧ Pre.reshapeExec A r asm n μ ins od :=
  ⟨⟨⟨{ kind := "reshape" }, [0], none, {}⟩, fun _ _ xs i => if h : i < 1 then
      Ops.reindex (fun _ : Fin 1 => (0 : Fin 1)) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0,
    Pre.passκ⟩, ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, fun _ _ => 0,
    fun _ => ⟨fun a b _ => Subsingleton.elim a b, fun _ => ⟨0, Subsingleton.elim _ _⟩⟩, rfl, rfl⟩

end TensorEngine.AbsInt
