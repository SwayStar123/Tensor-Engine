/- Local soundness of the shape-preserving kinds under `Pre/Shape.lean`: the rule's exponent (via `forwardNode_ok`,
   the generated rule read as in `forward_scale_sound` / `forward_reshape_sound` / `identity_rule_sets`) and the
   executed op's mean-square identity (`gain_forward_identity_holds`, `reshape_forward_identity_holds`). -/
import TensorEngine.AbsInt.Law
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

/-- A transfer whose output entries are input entries and whose entry fourth moment is the input's keeps the input's
    law facts (the output's threshold at least the input's). -/
theorem lawHolds_pass {μ : Measure Ω} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {e N0 N0' : ℝ} {L : Law}
    (hm4 : ∀ N ω, ms4 (od N) (w N ω) = ms4 (d N) (v N ω))
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) (hN0 : N0 ≤ N0')
    (h : LawHolds μ d v e N0 L) : LawHolds μ od w e N0' L := by
  refine ⟨fun M hM N hN hN' => ?_, fun T hT N hN hN' => ?_⟩
  · simp only [hm4]
    exact h.1 M hM N hN (hN0.trans hN')
  · obtain ⟨ρ, hρ⟩ := h.2 T hT N hN (hN0.trans hN')
    choose! J hJ using hent N
    refine ⟨fun i => ρ (J i), fun i hi => ?_⟩
    obtain ⟨hj, hl⟩ := hJ i hi
    obtain ⟨h1, h2, h3⟩ := hρ (J i) hj
    have : (fun ω => w N ω i) = fun ω => v N ω (J i) := funext hl
    rw [this]
    exact ⟨h1, h2, h3⟩

omit [MeasurableSpace Ω] in
/-- Output entries that are input entries are a measurable function of them. -/
theorem outMeas_pass {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ}
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) : OutMeas [(d, v)] od w :=
  outMeas_one fun N _ hv => by
    choose! J hJ using hent N
    refine measurable_pi_iff.mpr fun i => ?_
    obtain ⟨hj, hl⟩ := hJ i i.2
    rw [show (fun ω => w N ω i) = fun ω => v N ω (J i) from funext hl]
    exact (measurable_pi_apply (⟨J i, hj⟩ : Fin (d N))).comp hv

omit [MeasurableSpace Ω] in
/-- Entries that do not depend on the draw are a function of any sources. -/
theorem depsHold_const (S : String → ℝ → MeasurableSpace Ω) (d : ℝ → ℕ) (D : List String) (f : ℝ → ℕ → ℝ) :
    DepsHold S d (fun N (_ : Ω) => f N) (some D) := fun N _ =>
  @measurable_const _ _ _ (⨆ l ∈ D, S l N) _

/-- **Facts of a transfer whose output entries are input entries** with the input's entry fourth moments and law
    (`hlaw`), the node's sources. -/
theorem facts_pass {A : Finset String} {r : String → ℝ} {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω}
    {μ : Measure Ω} {n : Node Ω} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {c0 c : Cert} (h0 : Facts A r asm S μ d v c0)
    (hm4 : ∀ N ω, ms4 (od N) (w N ω) = ms4 (d N) (v N ω))
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) (hval : val A r c.exp = val A r c0.exp)
    (hN0 : c0.N0 ≤ c.N0) (hlaw : c.law = c0.law) (hst : ∀ s ∈ c0.stated, s ∈ c.stated)
    (hdeps : c.deps = n.deps [c0]) : Facts A r asm S μ od w c := by
  intro hasm
  obtain ⟨hl, hd, hm⟩ := h0 fun s hs => hasm s (hst s hs)
  rw [hdeps]
  exact ⟨by rw [hval, hlaw]; exact lawHolds_pass hm4 hent hN0 hl,
    n.facts_of_outMeas (outMeas_pass hent) (.cons ⟨hd, hm⟩ .nil)⟩

/-- Same mean squares (at the same `N`) and the exponents' values: the input's certificate holds of the output with
    the same constants, whatever stated assumptions the output's certificate adds. -/
theorem conc_pass {μ : Measure Ω} {asm : String → Prop} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {c0 c : Cert}
    (h0 : Conc A r asm μ d v c0) (hms : ∀ N ω, ms (od N) (w N ω) = ms (d N) (v N ω))
    (hval : val A r c.exp = val A r c0.exp) (hhi : c.hi = c0.hi) (hlo : c.lo = c0.lo) (hN0 : c.N0 = c0.N0)
    (hst : ∀ s ∈ c0.stated, s ∈ c.stated) : Conc A r asm μ od w c := by
  intro hasm
  obtain ⟨hi, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  have hf : ∀ N, (fun ω => ms (od N) (w N ω)) = fun ω => ms (d N) (v N ω) := fun N => funext (hms N)
  have hq : ems μ od w = ems μ d v := funext fun N => by simp only [ems, hf N]
  refine ⟨fun N hN => by rw [hf N]; exact hi N hN, ?_⟩
  rw [hq]
  simpa only [Holds, hval, hhi, hlo, hN0] using hh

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
    have := (reshape_forward_identity_holds _ _ (σ N) (fun t : Fin (d N) => v N ω t)).2 (hσ N)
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
    refine ⟨fun N hN => by simp only [hms]; exact (hi N hN).const_mul _, ?_⟩
    simp only [Holds, Cert.of, hκ, Pre.scaleκ, hval]
    refine Within.mul hh (fun N => kf N ^ 2) (fun N => N ^ (2 * val A r k)) (le_max_left _ _) rfl lo_map
      (fun _ => hcLo) fun N hN hN' => ?_
    obtain ⟨hku, hkl⟩ := hk N hN ((le_max_right _ _).trans hN')
    exact ⟨by simp only [ems, hms, integral_const_mul], by rw [mul_add, Real.rpow_add (by linarith)],
      ems_nonneg μ od v N, Real.rpow_nonneg (by linarith) _, sq_nonneg _, hku, fun _ => hkl⟩
  obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
  obtain ⟨hl, hd, hm⟩ := h0.2 (hasm0 hasm)
  have hl4 := m4e_sound hi hh hl
  refine ⟨⟨fun M' hM' N hN hN' => ?_, fun T' hT' N hN hN' => ?_⟩, n.facts_of_outMeas (outMeas_one fun N _ hx =>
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
    obtain ⟨ρ, hρ⟩ := hl.2 T hT N hN hNx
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

/-! ### Non-vacuity -/

/-- Every precondition is satisfiable: `Pre.scale` on the growing ray (one axis, `width ~ N`) with the multiplier
    `N^(-1/2)`, whose exponent `width (-1/2)` is nonzero; `Pre.identityExec` and `Pre.reshapeExec` by a one-input
    node of the kind on a one-entry tensor (the identity bijection). -/
theorem scale_pre_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ),
      n.op.op.kind = "scale" ∧ Pre.scale (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 wA wr asm S n μ ins od := by
  refine ⟨{
      op := ⟨{ kind := "scale" }, [0], none, { factor := some (Mlp2.width (-1 / 2)) }⟩
      exec := fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1 / 2 : ℝ))
      κ := Pre.scaleκ 1 1 1
      law := Pre.scaleLaw 1 },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl,
    rfl, rfl, one_pos, fun N hN _ => ?_⟩
  have hv : (2 : ℝ) * val wA wr (Mlp2.width (-1 / 2)) = -1 := by
    rw [val_width]; push_cast; norm_num
  rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

theorem identity_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "stream" ∧ Pre.identityExec A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "stream" }, [0], none, {}⟩
     exec := fun _ _ xs => xs.headD fun _ => 0
     κ := Pre.passκ
     law := Pre.passLaw },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem reshape_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "reshape" ∧ Pre.reshapeExec A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "reshape" }, [0], none, {}⟩
     exec := fun _ _ xs i => if h : i < 1 then
       Ops.reindex (fun _ : Fin 1 => (0 : Fin 1)) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
     κ := Pre.passκ
     law := Pre.passLaw },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, fun _ _ => 0,
    fun _ => ⟨fun a b _ => Subsingleton.elim a b, fun _ => ⟨0, Subsingleton.elim _ _⟩⟩, rfl, rfl, rfl⟩

end TensorEngine.AbsInt
