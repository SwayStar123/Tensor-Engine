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

omit [MeasurableSpace Ω] in
/-- A node with no own draws has the sources of its input's: tracked ones, contained in the node's. -/
theorem Node.deps_one_sub {n : Node Ω} {c0 : Cert} {X : List String} (hs : n.src = some [])
    (h : n.deps [c0] = some X) : ∃ D, c0.deps = some D ∧ ∀ l ∈ D, l ∈ X := by
  cases hc : c0.deps with
  | none => simp [Node.deps, hs, hc] at h
  | some D =>
    rw [Node.deps_one hs hc, Option.some.injEq] at h
    exact ⟨D, rfl, fun l hl => h ▸ List.mem_eraseDups.mpr (by simp [hl])⟩

omit [MeasurableSpace Ω] in
/-- A node with no own draws has the sources of its two inputs'. -/
theorem Node.deps_two_sub {n : Node Ω} {ca cb : Cert} {X : List String} (hs : n.src = some [])
    (h : n.deps [ca, cb] = some X) :
    ∃ Da Db, ca.deps = some Da ∧ cb.deps = some Db ∧ (∀ l ∈ Da, l ∈ X) ∧ ∀ l ∈ Db, l ∈ X := by
  cases hca : ca.deps with
  | none => simp [Node.deps, hs, hca] at h
  | some Da =>
    cases hcb : cb.deps with
    | none => simp [Node.deps, hs, hca, hcb] at h
    | some Db =>
      have : n.deps [ca, cb] = some ([] ++ (Da ++ Db)).eraseDups := by simp [Node.deps, hs, hca, hcb]
      rw [this, Option.some.injEq] at h
      exact ⟨Da, Db, rfl, rfl, fun l hl => h ▸ List.mem_eraseDups.mpr (by simp [hl]),
        fun l hl => h ▸ List.mem_eraseDups.mpr (by simp [hl])⟩

/-- A transfer whose output entries are input entries and whose mean square is the input's keeps the input's law
    facts (the output's exponent value and threshold at least the input's). -/
theorem lawHolds_pass {μ : Measure Ω} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {e N0 N0' : ℝ} {L : Law}
    (hms : ∀ N ω, ms (od N) (w N ω) = ms (d N) (v N ω))
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) (hN0 : N0 ≤ N0')
    (h : LawHolds μ d v e N0 L) : LawHolds μ od w e N0' L := by
  refine ⟨fun Q hQ N hN hN' => ?_, fun T hT N hN hN' => ?_⟩
  · simp only [hms]
    exact h.1 Q hQ N hN (hN0.trans hN')
  · obtain ⟨ρ, hρ⟩ := h.2 T hT N hN (hN0.trans hN')
    choose! J hJ using hent N
    refine ⟨fun i => ρ (J i), fun i hi => ?_⟩
    obtain ⟨hj, hl⟩ := hJ i hi
    obtain ⟨h1, h2, h3⟩ := hρ (J i) hj
    have : (fun ω => w N ω i) = fun ω => v N ω (J i) := funext hl
    rw [this]
    exact ⟨h1, h2, h3⟩

omit [MeasurableSpace Ω] in
/-- Output entries that are input entries are functions of the sources the input's are. -/
theorem depsHold_pass {S : String → ℝ → MeasurableSpace Ω} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ}
    {D D' : List String} (hD : ∀ l ∈ D, l ∈ D') (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j)
    (h : DepsHold S d v (some D)) : DepsHold S od w (some D') := by
  intro N hN
  let _ : MeasurableSpace Ω := ⨆ l ∈ D', S l N
  have hm := measurable_deps_mono (S := S) hD (h N hN)
  choose! J hJ using hent N
  refine measurable_pi_iff.mpr fun i => ?_
  obtain ⟨hj, hl⟩ := hJ i i.2
  have : (fun ω => w N ω i) = fun ω => v N ω (J i) := funext hl
  rw [this]
  exact (measurable_pi_apply (⟨J i, hj⟩ : Fin (d N))).comp hm

omit [MeasurableSpace Ω] in
/-- Entries that do not depend on the draw are a function of any sources. -/
theorem depsHold_const (S : String → ℝ → MeasurableSpace Ω) (d : ℝ → ℕ) (D : List String) (f : ℝ → ℕ → ℝ) :
    DepsHold S d (fun N (_ : Ω) => f N) (some D) := fun N _ =>
  @measurable_const _ _ _ (⨆ l ∈ D, S l N) _

/-- **Facts of a transfer whose output entries are input entries** with the input's mean squares and law
    (`hlaw`), sources contained in the output's (`hdeps`: those it tracks). -/
theorem facts_pass {A : Finset String} {r : String → ℝ} {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω}
    {μ : Measure Ω} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {c0 c : Cert} (h0 : Facts A r asm S μ d v c0)
    (hms : ∀ N ω, ms (od N) (w N ω) = ms (d N) (v N ω))
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) (hval : val A r c.exp = val A r c0.exp)
    (hN0 : c0.N0 ≤ c.N0) (hlaw : c.law = c0.law) (hst : ∀ s ∈ c0.stated, s ∈ c.stated)
    (hdeps : ∀ D, c.deps = some D → ∃ D0, c0.deps = some D0 ∧ ∀ l ∈ D0, l ∈ D) : Facts A r asm S μ od w c := by
  intro hasm
  obtain ⟨hl, hd⟩ := h0 fun s hs => hasm s (hst s hs)
  refine ⟨by rw [hval, hlaw]; exact lawHolds_pass hms hent hN0 hl, ?_⟩
  cases hcd : c.deps with
  | none => trivial
  | some D =>
    obtain ⟨D0, h0d, hsub⟩ := hdeps D hcd
    rw [h0d] at hd
    exact depsHold_pass hsub hent hd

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
  intro A r _ asm S n μ ins od hkind ⟨d, v, hd, hv, hng, hexec, hκ, hlaw, hsrc, hod⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  obtain rfl := identity_rule (hkind ▸ hk) hng he
  subst hod
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.passLaw]
  exact ⟨conc_pass h0.1 (fun _ _ => rfl) rfl rfl rfl rfl (stated_sub (List.Subset.refl _)),
    facts_pass h0.2 (fun _ _ => rfl) (fun N i hi => ⟨i, hi, fun _ => rfl⟩) rfl le_rfl rfl
      (stated_sub (List.Subset.refl _)) fun D hD => Node.deps_one_sub hsrc hD⟩

/-- **`reshape`** executed as `Ops.reindex` by a bijection: the mean square is preserved exactly and the entries
    permuted, so the input's certificate (two-sided if the input's is) and law hold unchanged at the rule's
    exponent. -/
theorem reshape_kindSound : KindSound "reshape" (Pre.reshapeExec (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, hd, hv, hng, σ, hσ, hexec, hκ, hlaw, hsrc⟩ cs c hcs hc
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
  exact ⟨conc_pass h0.1 hms (reshape_rule_val hkind hng he) rfl rfl rfl (stated_sub (List.Subset.refl _)),
    facts_pass h0.2 hms (fun N i hi => ⟨σ N ⟨i, hi⟩, (σ N ⟨i, hi⟩).2, fun ω => by simp [hi, Ops.reindex]⟩)
      (reshape_rule_val hkind hng he) le_rfl rfl (stated_sub (List.Subset.refl _))
      fun D hD => Node.deps_one_sub hsrc hD⟩

/-- A fourth moment bound `Q N^(4e)` on a nonnegative integral has `0 ≤ Q`. -/
theorem q4_nonneg {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {e N0 Q : ℝ} {L : Law}
    (h : LawHolds μ d v e N0 L) (hQ : L.q4 = some Q) : 0 ≤ Q := by
  have hN : (1 : ℝ) ≤ max N0 1 := le_max_right _ _
  obtain ⟨-, hle⟩ := h.1 Q hQ _ hN (le_max_left _ _)
  exact nonneg_of_mul_nonneg_left ((integral_nonneg fun ω => sq_nonneg _).trans hle)
    (Real.rpow_pos_of_pos (by linarith) _)

/-- **`scale`** executed as `Ops.scaleBy` by `kf N` (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` for the rule's
    factor `k` along the ray): `E ms (kf x) = kf² E ms x`, so the output is integrable and holds the certificate with
    exponent `val k + val x` (the rule's), upper constant `cHi · hi`, lower constant `cLo · lo` when the input is
    two-sided, and threshold `max N0' N0`; the fourth moment bound is `cHi² Q`, the sources the input's. -/
theorem scale_kindSound (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : KindSound "scale" (Pre.scale kf cHi cLo N0 (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, k, hd, hv, hng, hf, hexec, hκ, hlaw, hsrc, hod, hcLo, hk⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  subst hod
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  have hval := scale_rule_val (A := A) (r := r) hkind hng hf he
  have hms : ∀ N ω, ms (od N) (fun i => Ops.scaleBy (v N ω i) (kf N)) = kf N ^ 2 * ms (od N) (v N ω) := fun N ω => by
    rw [ms_eq_meanSquare, ms_eq_meanSquare]
    simpa [Ops.scaleBy] using (gain_forward_identity_holds (od N) 0 0 (fun _ => 0)
      (fun t : Fin (od N) => v N ω t)).2.1 (kf N)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (stated_sub (List.Subset.refl _) s hs)
    refine ⟨fun N hN => by simp only [hms]; exact (hi N hN).const_mul _, ?_⟩
    simp only [Holds, Cert.of, hκ, Pre.scaleκ, hval]
    refine Within.mul hh (fun N => kf N ^ 2) (fun N => N ^ (2 * val A r k)) (le_max_left _ _) rfl lo_map
      (fun _ => hcLo) fun N hN hN' => ?_
    obtain ⟨hku, hkl⟩ := hk N hN ((le_max_right _ _).trans hN')
    exact ⟨by simp only [ems, hms, integral_const_mul], by rw [mul_add, Real.rpow_add (by linarith)],
      ems_nonneg μ od v N, Real.rpow_nonneg (by linarith) _, sq_nonneg _, hku, fun _ => hkl⟩
  · obtain ⟨hl, hd⟩ := h0.2 fun s hs => hasm s (stated_sub (List.Subset.refl _) s hs)
    refine ⟨⟨fun Q' hQ' N hN hN' => ?_, fun T hT => ?_⟩, ?_⟩
    · simp only [Cert.of, hlaw, Pre.scaleLaw, Option.map_eq_some_iff] at hQ'
      obtain ⟨Q, hQ, rfl⟩ := hQ'
      have hN' : max c0.N0 N0 ≤ N := by simpa only [Cert.of, hκ, Pre.scaleκ] using hN'
      obtain ⟨hi4, hle⟩ := hl.1 Q hQ N hN ((le_max_left _ _).trans hN')
      have hQ0 := q4_nonneg hl hQ
      obtain ⟨hku, -⟩ := hk N hN ((le_max_right _ _).trans hN')
      have hNp : 0 < N := by linarith
      have hms2 : ∀ ω, ms (od N) (fun i => Ops.scaleBy (v N ω i) (kf N)) ^ 2 =
          kf N ^ 4 * ms (od N) (v N ω) ^ 2 := fun ω => by rw [hms]; ring
      have hkk : kf N ^ 4 ≤ cHi ^ 2 * N ^ (4 * val A r k) := by
        have h2 : (N ^ (2 * val A r k)) ^ 2 = N ^ (4 * val A r k) := by
          rw [← Real.rpow_natCast, ← Real.rpow_mul hNp.le]
          norm_num
          ring_nf
        calc kf N ^ 4 = (kf N ^ 2) ^ 2 := by ring
          _ ≤ (cHi * N ^ (2 * val A r k)) ^ 2 := pow_le_pow_left₀ (sq_nonneg _) hku 2
          _ = _ := by rw [mul_pow, h2]
      refine ⟨by simp only [hms2]; exact hi4.const_mul _, ?_⟩
      simp only [hms2, integral_const_mul]
      calc kf N ^ 4 * ∫ ω, ms (od N) (v N ω) ^ 2 ∂μ ≤ kf N ^ 4 * (Q * N ^ (4 * val A r c0.exp)) :=
            mul_le_mul_of_nonneg_left hle (by positivity)
        _ ≤ cHi ^ 2 * N ^ (4 * val A r k) * (Q * N ^ (4 * val A r c0.exp)) :=
            mul_le_mul_of_nonneg_right hkk (by positivity)
        _ = _ := by
          simp only [Cert.of]
          rw [hval, mul_add, Real.rpow_add hNp]
          ring
    · simp [Cert.of, hlaw, Pre.scaleLaw] at hT
    · show DepsHold S od _ (n.deps [c0])
      cases hcd : n.deps [c0] with
      | none => trivial
      | some X =>
        obtain ⟨D0, h0d, hsub⟩ := Node.deps_one_sub hsrc hcd
        rw [h0d] at hd
        intro N hN
        let _ : MeasurableSpace Ω := ⨆ l ∈ X, S l N
        exact measurable_pi_iff.mpr fun i =>
          ((measurable_pi_apply i).comp (measurable_deps_mono (S := S) hsub (hd N hN))).mul_const _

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
      law := Pre.scaleLaw 1
      src := some [] },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl,
    rfl, rfl, rfl, one_pos, fun N hN _ => ?_⟩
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
     law := Pre.passLaw
     src := some [] },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem reshape_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "reshape" ∧ Pre.reshapeExec A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "reshape" }, [0], none, {}⟩
     exec := fun _ _ xs i => if h : i < 1 then
       Ops.reindex (fun _ : Fin 1 => (0 : Fin 1)) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
     κ := Pre.passκ
     law := Pre.passLaw
     src := some [] },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, fun _ _ => 0,
    fun _ => ⟨fun a b _ => Subsingleton.elim a b, fun _ => ⟨0, Subsingleton.elim _ _⟩⟩, rfl, rfl, rfl, rfl⟩

end TensorEngine.AbsInt
