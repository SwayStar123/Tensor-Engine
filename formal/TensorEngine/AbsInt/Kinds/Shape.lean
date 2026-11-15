/- Local soundness of the shape-preserving kinds under `Pre/Shape.lean`: the rule's exponent (via `forwardNode_ok`,
   the generated rule read as in `forward_scale_sound` / `forward_reshape_sound` / `identity_rule_sets`) and the
   executed op's mean-square identity (`gain_forward_identity_holds`, `reshape_forward_identity_holds`). -/
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Pre.Shape
import TensorEngine.AbsInt.Obligation
import TensorEngine.Proofs.ElementwiseClaims
import TensorEngine.Proofs.RuleCheck.LangSound

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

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
  cases hse : op.selectsEntries <;>
    simp [forwardPrim, hk, hse, nth, need, Claim.exponent, Claim.termValue, Claims.RESHAPE_FORWARD,
      Claims.SELECT_FORWARD] at hrun <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun) <;>
    simp [maxList] at hm <;>
    subst hm <;>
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

/-- **Kinds whose forward rule is `input 0`** executed as the identity: the rule's exponent is the input's and the
    input's certificate and law hold unchanged. -/
theorem identity_kindSound (k : String) (hk : ∃ rs, Gen.forwardRules k = some rs ∧ rs.forward = .input 0) :
    KindSound k (Pre.identityExec (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, hd, hv, hng, hexec, hκ, hlaw, hod⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  obtain rfl := identity_rule (hkind ▸ hk) hng he
  subst hod
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.passLaw]
  exact ⟨conc_pass h0.1 (fun _ _ => rfl) rfl rfl rfl rfl (stated_sub (List.Subset.refl _)),
    facts_pass h0.2 (fun _ _ => rfl) (fun N i hi => ⟨i, hi, fun _ => rfl⟩) rfl le_rfl rfl
      (stated_sub (List.Subset.refl _)) rfl⟩

/-- **`reshape`** executed as `Ops.reindex` by a bijection: the mean square is preserved exactly and the entries
    permuted, so the input's certificate (two-sided if the input's is) and law hold unchanged at the rule's
    exponent. -/
theorem reshape_kindSound : KindSound "reshape" (Pre.reshapeExec (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, hd, hv, hng, σ, hσ, hexec, hκ, hlaw⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hbij : ∀ N, od N = d N := fun N => by simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.passLaw]
  have hms : ∀ N ω, ms (od N) (fun i => if h : i < od N then
      Ops.reindex (σ N) (fun t : Fin (d N) => v N ω t) ⟨i, h⟩ else 0) = ms (d N) (v N ω) := fun N ω => by
    rw [ms_eq_meanSquare, ms_eq_meanSquare]
    have := reshape_forward_identity_holds _ _ (σ N) (fun t : Fin (d N) => v N ω t) (hσ N)
    rw [← this]
    simp [Ops.reindex]
    rfl
  have hm4 : ∀ N ω, ms4 (od N) (fun i => if h : i < od N then
      Ops.reindex (σ N) (fun t : Fin (d N) => v N ω t) ⟨i, h⟩ else 0) = ms4 (d N) (v N ω) := fun N ω => by
    have hsum : ∑ i ∈ Finset.range (od N), (if h : i < od N then
        Ops.reindex (σ N) (fun t : Fin (d N) => v N ω t) ⟨i, h⟩ else 0) ^ 4 = ∑ j ∈ Finset.range (d N), v N ω j ^ 4 := by
      rw [Finset.sum_range, Finset.sum_range]
      simp only [Fin.is_lt, ↓reduceDIte, Ops.reindex]
      exact Equiv.sum_comp (Equiv.ofBijective _ (hσ N)) fun j => v N ω j ^ 4
    rw [ms4, ms4, hsum, show ((od N : ℕ) : ℝ) = d N from congrArg Nat.cast (hbij N)]
  exact ⟨conc_pass h0.1 hms (reshape_rule_val hkind hng he) rfl rfl rfl (stated_sub (List.Subset.refl _)),
    facts_pass h0.2 hm4 (fun N i hi => ⟨σ N ⟨i, hi⟩, (σ N ⟨i, hi⟩).2, fun ω => by simp [hi, Ops.reindex]⟩)
      (reshape_rule_val hkind hng he) le_rfl rfl (stated_sub (List.Subset.refl _)) rfl⟩

/-- **`scale`** executed as `Ops.scaleBy` by `kf N` (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` for the rule's
    factor `k` along the ray): `E ms (kf x) = kf² E ms x`, so the output is integrable and holds the certificate with
    exponent `val k + val x` (the rule's), upper constant `cHi · hi`, lower constant `cLo · lo` when the input is
    two-sided, and threshold `max N0' N0`; the entry fourth moment bound is `cHi² M` (`M` the input's effective
    one), a Gaussian mixture stays one of ratio `cHi T` (its mixing law pushed forward by `kf²`), the sources the
    input's. -/
theorem scale_kindSound (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : KindSound "scale" (Pre.scale kf cHi cLo N0 (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, k, hd, hv, hng, hf, hexec, hκ, hlaw, hod, hcLo, hk⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  subst hod
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  have hval := scale_rule_val (A := A) (r := r) hkind hng hf he
  have hms : ∀ N ω, ms (od N) (fun i => Ops.scaleBy (v N ω i) (kf N)) = kf N ^ 2 * ms (od N) (v N ω) := fun N ω => by
    rw [ms_eq_meanSquare, ms_eq_meanSquare]
    simpa [Ops.scaleBy] using (gain_forward_identity_holds (od N) 0 0 (fun _ => 0)
      (fun t : Fin (od N) => v N ω t)).2.1 (kf N)
  have hasm0 : (∀ s ∈ (Cert.of e (n.κ [c0]) (n.stated ++ c0.stated).eraseDups (n.law [c0]) (n.deps [c0])).stated,
      asm s) → ∀ s ∈ c0.stated, asm s := fun hasm s hs => hasm s (stated_sub (List.Subset.refl _) s hs)
  have hN0 : ∀ N, (Cert.of e (n.κ [c0]) (n.stated ++ c0.stated).eraseDups (n.law [c0]) (n.deps [c0])).N0 ≤ N →
      c0.N0 ≤ N ∧ N0 ≤ N := fun N h => by simpa only [Cert.of, hκ, Pre.scaleκ, max_le_iff] using h
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
    refine ⟨fun N hN hN' => by
      simp only [hms]
      exact (hi N hN (hN0 N hN').1).const_mul _, ?_⟩
    simp only [Holds, Cert.of, hκ, Pre.scaleκ, hval]
    refine Within.mul hh (fun N => kf N ^ 2) (fun N => N ^ (2 * val A r k)) (le_max_left _ _) rfl lo_map
      (fun _ => hcLo) fun N hN hN' => ?_
    obtain ⟨hku, hkl⟩ := hk N hN ((le_max_right _ _).trans hN')
    exact ⟨by simp only [ems, hms, integral_const_mul], by rw [mul_add, Real.rpow_add (by linarith)],
      ems_nonneg μ od v N, Real.rpow_nonneg (by linarith) _, sq_nonneg _, hku, fun _ => hkl⟩
  obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
  obtain ⟨hl, hd, hm⟩ := h0.2 (hasm0 hasm)
  have hl4 := m4e_sound hi hh hl
  refine ⟨⟨fun M' hM' N hN hN' => ?_, fun T' hT' N hN hN' => ?_, fun _ h => by
    simp [Cert.of, hlaw, Pre.scaleLaw] at h⟩, n.facts_of_outMeas (outMeas_one fun N _ hx =>
    measurable_pi_iff.mpr fun i => ((measurable_pi_apply i).comp hx).mul_const _) (.cons ⟨hd, hm⟩ .nil)⟩
  · simp only [Cert.of, hlaw, Pre.scaleLaw, Option.map_eq_some_iff] at hM'
    obtain ⟨M, hM, rfl⟩ := hM'
    obtain ⟨hNx, hNk⟩ := hN0 N hN'
    obtain ⟨hi4, hle⟩ := hl4.1 M hM N hN hNx
    have hM0 := m4_nonneg hl4 hM
    obtain ⟨hku, -⟩ := hk N hN hNk
    have hNp : 0 < N := by linarith
    have hm4 : ∀ ω, ms4 (od N) (fun i => Ops.scaleBy (v N ω i) (kf N)) = kf N ^ 4 * ms4 (od N) (v N ω) := fun ω => by
      simp only [ms4, Ops.scaleBy, mul_pow, ← Finset.sum_mul]
      ring
    have hkk : kf N ^ 4 ≤ cHi ^ 2 * N ^ (4 * val A r k) := by
      have h2 : (N ^ (2 * val A r k)) ^ 2 = N ^ (4 * val A r k) := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul hNp.le]
        norm_num
        ring_nf
      calc kf N ^ 4 = (kf N ^ 2) ^ 2 := by ring
        _ ≤ (cHi * N ^ (2 * val A r k)) ^ 2 := pow_le_pow_left₀ (sq_nonneg _) hku 2
        _ = _ := by rw [mul_pow, h2]
    refine ⟨by simp only [hm4]; exact hi4.const_mul _, ?_⟩
    simp only [hm4, integral_const_mul]
    calc kf N ^ 4 * ∫ ω, ms4 (od N) (v N ω) ∂μ ≤ kf N ^ 4 * (M * N ^ (4 * val A r c0.exp)) :=
          mul_le_mul_of_nonneg_left hle (by positivity)
      _ ≤ cHi ^ 2 * N ^ (4 * val A r k) * (M * N ^ (4 * val A r c0.exp)) :=
          mul_le_mul_of_nonneg_right hkk (by positivity)
      _ = _ := by
        simp only [Cert.of]
        rw [hval, mul_add, Real.rpow_add hNp]
        ring
  · simp only [Cert.of, hlaw, Pre.scaleLaw, Option.map_eq_some_iff] at hT'
    obtain ⟨T, hT, rfl⟩ := hT'
    obtain ⟨hNx, hNk⟩ := hN0 N hN'
    obtain ⟨ρ, hρ⟩ := hl.2.1 T hT N hN hNx
    obtain ⟨hku, -⟩ := hk N hN hNk
    have hNp : 0 < N := by linarith
    have hsc : cHi * T * N ^ (2 * val A r e) = cHi * N ^ (2 * val A r k) * (T * N ^ (2 * val A r c0.exp)) := by
      rw [hval, mul_add, Real.rpow_add hNp]
      ring
    refine ⟨fun i => (ρ i).map fun t => (kf N ^ 2).toNNReal * t, fun i hi => ?_⟩
    obtain ⟨hfin, hmix⟩ := mix_map_const_mul (hρ i hi).2.1 (hρ i hi).2.2 hku
    refine ⟨(hasLaw_gaussMix_const_mul (hρ i hi).1 (kf N)).congr (Filter.Eventually.of_forall fun ω => ?_), hfin,
      by simpa only [Cert.of, hsc] using hmix⟩
    simp only [Ops.scaleBy, mul_comm]

end TensorEngine.AbsInt
