/- `lerp` at init (`KindSound "lerp" Pre.lerpOrthogonal`): the executed `Ops.lerpMix` (claims.LERP_FORWARD,
   `lerp_forward_identity_holds`: lerp(a, b, w) = a + w (b − a), lerp² ≤ 3 (a² + w² b² + w² a²)) by a weight drawn from
   the node's own source, fresh against both inputs (independent under `Sources`) and centred: for orthogonal inputs
   `E ms = E ms(a) + E w² (E ms(a) + E ms(b))` entrywise, a sum of LERP_FORWARD's three terms (`within_terms`);
   otherwise three times their upper constants; and by a deterministic weight, upper only
   (`KindSound "lerp" Pre.lerpDeterministic`). Witnesses: `Kinds/OrthWitness.lean`. -/
import TensorEngine.AbsInt.Kinds.AddMore
import TensorEngine.AbsInt.Pre.Lerp

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory ProbabilityTheory

variable {A : Finset String} {r : String → ℝ}

/-- The engine's `lerp` exponent (claims.LERP_FORWARD with the weight's random part σ): the max of its terms `a`,
    `σ + b`, `σ + a`. -/
theorem lerp_terms {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "lerp")
    {σ : Exp} {mu g : Option Exp} (hp : p = some ⟨some σ, mu, g⟩) (hng : pretrainedShape p = false) {x y m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x, y] = some m) :
    maxList [one.add x, (one.add σ).add y, (one.add σ).add x] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  subst hp
  simp [forwardPrim, hk, nth, need, Claim.exponent, LERP_FORWARD, Claim.termValue] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  exact hmax

/-- The entrywise lerp moment `k (E a² + s² (E a² + E b²))`, averaged: `k` times the average of the three terms. -/
theorem avg_three (d : ℕ) (x y s : ℕ → ℝ) (k : ℝ) :
    (∑ j ∈ Finset.range d, k * (x j + s j * (x j + y j))) / d = k * ((∑ j ∈ Finset.range d, x j) / d +
      (∑ j ∈ Finset.range d, s j * y j) / d + (∑ j ∈ Finset.range d, s j * x j) / d) := by
  simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

theorem forall_mem_three {α : Type*} {P : α → Prop} {a b c : α} (ha : P a) (hb : P b) (hc : P c) :
    ∀ t ∈ [a, b, c], P t := by
  simp [ha, hb, hc]

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **A lerp by an independent weight** (`lerp_forward_identity_holds`: lerp(a, b, w) = a + w (b − a) and
    lerp² ≤ 3 (a² + w² b² + w² a²)): `lerp(X, Y, W)²` is integrable with
    `E lerp² ≤ 3 (E X² + E W² (E X² + E Y²))`, an equality without the 3 for `E W = 0` and `E X Y = 0`. -/
theorem integral_lerp_sq {μ : Measure Ω} [IsProbabilityMeasure μ] {X Y W : Ω → ℝ} (hX : MemLp X 2 μ)
    (hY : MemLp Y 2 μ) (hW : MemLp W 2 μ) (hind : IndepFun W (fun ω => (X ω, Y ω)) μ) :
    Integrable (fun ω => Ops.lerpMix (X ω) (Y ω) (W ω) ^ 2) μ ∧
      ∫ ω, Ops.lerpMix (X ω) (Y ω) (W ω) ^ 2 ∂μ ≤
        3 * (∫ ω, X ω ^ 2 ∂μ + (∫ ω, W ω ^ 2 ∂μ) * (∫ ω, X ω ^ 2 ∂μ + ∫ ω, Y ω ^ 2 ∂μ)) ∧
      (∫ ω, W ω ∂μ = 0 → ∫ ω, X ω * Y ω ∂μ = 0 → ∫ ω, Ops.lerpMix (X ω) (Y ω) (W ω) ^ 2 ∂μ =
        ∫ ω, X ω ^ 2 ∂μ + (∫ ω, W ω ^ 2 ∂μ) * (∫ ω, X ω ^ 2 ∂μ + ∫ ω, Y ω ^ 2 ∂μ)) := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := (inferInstance : IsProbabilityMeasure μ)
  have hid := fun ω => (lerp_forward_identity_holds X Y (W ω)).1 (X ω) (Y ω)
  have hle := fun ω => (lerp_forward_identity_holds X Y (W ω)).2.1 (X ω) (Y ω)
  have hpt : ∀ ω, Ops.lerpMix (X ω) (Y ω) (W ω) ^ 2 =
      X ω ^ 2 + 2 * (W ω * (X ω * (Y ω - X ω))) + W ω ^ 2 * (Y ω - X ω) ^ 2 := fun ω => by
    rw [hid]; ring
  have hU : IndepFun W (fun ω => X ω * (Y ω - X ω)) μ :=
    hind.comp measurable_id (by fun_prop : Measurable fun q : ℝ × ℝ => q.1 * (q.2 - q.1))
  have hV : IndepFun (fun ω => W ω ^ 2) (fun ω => (Y ω - X ω) ^ 2) μ :=
    hind.comp (measurable_id.pow_const 2) (by fun_prop : Measurable fun q : ℝ × ℝ => (q.2 - q.1) ^ 2)
  have hVY : IndepFun (fun ω => W ω ^ 2) (fun ω => Y ω ^ 2) μ :=
    hind.comp (measurable_id.pow_const 2) (by fun_prop : Measurable fun q : ℝ × ℝ => q.2 ^ 2)
  have hVX : IndepFun (fun ω => W ω ^ 2) (fun ω => X ω ^ 2) μ :=
    hind.comp (measurable_id.pow_const 2) (by fun_prop : Measurable fun q : ℝ × ℝ => q.1 ^ 2)
  have iU : Integrable (fun ω => X ω * (Y ω - X ω)) μ := hX.integrable_mul (hY.sub hX)
  have iWU : Integrable (fun ω => W ω * (X ω * (Y ω - X ω))) μ := hU.integrable_mul (hW.integrable one_le_two) iU
  have iD : Integrable (fun ω => (Y ω - X ω) ^ 2) μ := (hY.sub hX).integrable_sq
  have iWV : Integrable (fun ω => W ω ^ 2 * (Y ω - X ω) ^ 2) μ := hV.integrable_mul hW.integrable_sq iD
  have iWY : Integrable (fun ω => W ω ^ 2 * Y ω ^ 2) μ := hVY.integrable_mul hW.integrable_sq hY.integrable_sq
  have iWX : Integrable (fun ω => W ω ^ 2 * X ω ^ 2) μ := hVX.integrable_mul hW.integrable_sq hX.integrable_sq
  have iz : Integrable (fun ω => Ops.lerpMix (X ω) (Y ω) (W ω) ^ 2) μ :=
    ((hX.integrable_sq.add (iWU.const_mul 2)).add iWV).congr (Filter.Eventually.of_forall fun ω => (hpt ω).symm)
  have eWY : ∫ ω, W ω ^ 2 * Y ω ^ 2 ∂μ = (∫ ω, W ω ^ 2 ∂μ) * ∫ ω, Y ω ^ 2 ∂μ :=
    hVY.integral_fun_mul_eq_mul_integral (hW.aestronglyMeasurable.pow 2) (hY.aestronglyMeasurable.pow 2)
  have eWX : ∫ ω, W ω ^ 2 * X ω ^ 2 ∂μ = (∫ ω, W ω ^ 2 ∂μ) * ∫ ω, X ω ^ 2 ∂μ :=
    hVX.integral_fun_mul_eq_mul_integral (hW.aestronglyMeasurable.pow 2) (hX.aestronglyMeasurable.pow 2)
  refine ⟨iz, ?_, fun hW0 hXY => ?_⟩
  · calc ∫ ω, Ops.lerpMix (X ω) (Y ω) (W ω) ^ 2 ∂μ
        ≤ ∫ ω, 3 * (X ω ^ 2 + W ω ^ 2 * Y ω ^ 2 + W ω ^ 2 * X ω ^ 2) ∂μ :=
          integral_mono iz (((hX.integrable_sq.add iWY).add iWX).const_mul 3) hle
      _ = _ := by
          have i1 : Integrable (fun ω => X ω ^ 2 + W ω ^ 2 * Y ω ^ 2) μ := hX.integrable_sq.add iWY
          rw [integral_const_mul, integral_add i1 iWX, integral_add hX.integrable_sq iWY, eWY, eWX]
          ring
  have eU : ∫ ω, W ω * (X ω * (Y ω - X ω)) ∂μ = 0 := by
    rw [hU.integral_fun_mul_eq_mul_integral hW.aestronglyMeasurable iU.aestronglyMeasurable, hW0, zero_mul]
  have eD : ∫ ω, (Y ω - X ω) ^ 2 ∂μ = ∫ ω, X ω ^ 2 ∂μ + ∫ ω, Y ω ^ 2 ∂μ := by
    have iXY : Integrable (fun ω => X ω * Y ω) μ := hX.integrable_mul hY
    have hexp : ∀ ω, (Y ω - X ω) ^ 2 = Y ω ^ 2 + X ω ^ 2 - 2 * (X ω * Y ω) := fun ω => by ring
    simp_rw [hexp]
    have i1 : Integrable (fun ω => Y ω ^ 2 + X ω ^ 2) μ := hY.integrable_sq.add hX.integrable_sq
    rw [integral_sub i1 (iXY.const_mul 2),
      integral_add hY.integrable_sq hX.integrable_sq, integral_const_mul, hXY]
    ring
  have eV : ∫ ω, W ω ^ 2 * (Y ω - X ω) ^ 2 ∂μ = (∫ ω, W ω ^ 2 ∂μ) * ∫ ω, (Y ω - X ω) ^ 2 ∂μ :=
    hV.integral_fun_mul_eq_mul_integral (hW.aestronglyMeasurable.pow 2) iD.aestronglyMeasurable
  simp_rw [hpt]
  have i1 : Integrable (fun ω => X ω ^ 2 + 2 * (W ω * (X ω * (Y ω - X ω)))) μ :=
    hX.integrable_sq.add (iWU.const_mul 2)
  rw [integral_add i1 iWV, integral_add hX.integrable_sq (iWU.const_mul 2),
    integral_const_mul, eU, eV, eD]
  ring

omit [MeasurableSpace Ω] in
/-- A node's own draw `p` (`src = [p]`) is absent from both fresh inputs' sources. -/
theorem fresh_two {n : Node Ω} {p : String} (hsrc : n.op.src = some [p]) {ca cb : Cert} (h : n.fresh [ca, cb] = true) :
    ∃ Da Db, ca.deps = some Da ∧ cb.deps = some Db ∧ p ∉ Da ∧ p ∉ Db := by
  cases ha : ca.deps with
  | none => simp [Node.fresh, FOp.fresh, hsrc, ha] at h
  | some Da =>
    cases hb : cb.deps with
    | none => simp [Node.fresh, FOp.fresh, hsrc, ha, hb] at h
    | some Db =>
      simp only [Node.fresh, FOp.fresh, hsrc, ha, hb, Option.getD_some, List.map_cons, List.map_nil, List.all_cons,
        List.all_nil, Bool.and_true, Option.any_some, Bool.not_eq_eq_eq_not, Bool.not_true,
        Bool.and_eq_true] at h
      exact ⟨Da, Db, rfl, rfl, by simpa using h.1, by simpa using h.2⟩

omit [MeasurableSpace Ω] in
/-- A node's tracked sources contain its own draws. -/
theorem Node.src_mem {n : Node Ω} {L : List String} (hs : n.op.src = some L) {cs : List Cert} {X : List String}
    (h : n.deps cs = some X) : ∀ l ∈ L, l ∈ X := by
  cases hd : cs.mapM (·.deps) with
  | none => simp [Node.deps, FOp.deps, hs, hd] at h
  | some ds =>
    simp only [Node.deps, FOp.deps, hs, List.mapM_map, CompTriple.comp_eq, hd, Option.bind_eq_bind,
      Option.bind_some, Option.pure_def, Option.some.injEq] at h
    intro l hl
    rw [← h]
    exact List.mem_eraseDups.mpr (List.mem_append_left _ hl)

omit [MeasurableSpace Ω] in
/-- The executed lerp of measurable vectors is measurable (any σ-algebra). -/
theorem measurable_lerp_vec {m : MeasurableSpace Ω} {d : ℕ} {a b w : Ω → ℕ → ℝ}
    (ha : Measurable[m] fun ω (j : Fin d) => a ω j) (hb : Measurable[m] fun ω (j : Fin d) => b ω j)
    (hw : Measurable[m] fun ω (j : Fin d) => w ω j) :
    Measurable[m] fun ω (j : Fin d) => Ops.lerpMix (a ω j) (b ω j) (w ω j) := by
  simp only [Ops.lerpMix_real]
  exact measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp ha).add (((measurable_pi_apply j).comp hw).mul
    (((measurable_pi_apply j).comp hb).sub ((measurable_pi_apply j).comp ha)))

/-- **`lerp` by a fresh centred weight is sound at init** (`Pre.lerpOrthogonal`): the weight `W` of the node's
    parameter `p`, fresh against both inputs (independent of the pair under `Sources`) and centred, each entry's
    second moment `s_j² ∈ [sLo, sHi] N^(2σ)` (`integral_lerp_sq`). For orthogonal inputs (`Cert.orth`)
    `E ms = E ms(a) + avg_j s_j² E b_j² + avg_j s_j² E a_j²`, the terms `a`, `σ + b`, `σ + a` of the engine's exponent
    (claims.LERP_FORWARD), so the output holds `termsκ (lerpTerms C σ ca cb)`: hi = (1 + sHi) hi_a + sHi hi_b, lo the
    dominant terms' lower constants' sum; otherwise three times their upper constants, no lower. Threshold
    max(N0_a, N0_b, C.N0); no law; sources `p` and the inputs'. -/
theorem lerp_kindSound (C : DrawConsts) : KindSound "lerp" (Pre.lerpOrthogonal C (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, σ, mu, g, p, W, hdims, hvals, hp, hpn, hng, hex, hκ, hlaw, hS, hμ, hsLo,
    hW, hWm⟩ cs c hcs _ hc
  have hsrc : n.op.src = some [p] := by simp [FOp.src, hk, drawOf, drawTable, hp, hpn]
  obtain ⟨ca, cb, e, rfl, h1, h2, hrule, hfresh, rfl⟩ := certify_two hdims hvals hcs hc
  obtain ⟨Da, Db, hDa, hDb, hpa, hpb⟩ := fresh_two hsrc hfresh
  have hmax := lerp_terms hk hp hng hrule
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω j => Ops.lerpMix (va N ω j) (vb N ω j) (W N ω j) := by
    funext N ω j
    simp [hex, hvals, lerpExec]
  rw [hexec]
  have hWmeas : ∀ N : ℝ, 1 ≤ N → Measurable fun ω (j : Fin (od N)) => W N ω j := fun N hN =>
    (hW N hN).1.mono ((hS N).1 p) le_rfl
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨ia, hca1⟩ := h1.1 sa
    obtain ⟨ib, hcb1⟩ := h2.1 sb
    obtain ⟨la, da, ma⟩ := h1.2 sa
    obtain ⟨lb, db, mb⟩ := h2.2 sb
    rw [hDa] at da
    rw [hDb] at db
    set N0 := max (max ca.N0 cb.N0) C.N0
    have hent := fun N (hN : 1 ≤ N) j (hj : j < od N) =>
      integral_lerp_sq (memLp_entry (ia N hN) (ma N hN) hj) (memLp_entry (ib N hN) (mb N hN) hj)
        ((hW N hN).2 j hj).1 ((indepFun_of_sources hS (D := Da ++ Db) (by simp [hpa, hpb]) (hW N hN).1
          ((measurable_deps_mono (fun l hl => by simp [hl]) (da N hN)).prodMk
            (measurable_deps_mono (fun l hl => by simp [hl]) (db N hN)))).comp
          (measurable_pi_apply (⟨j, hj⟩ : Fin (od N)))
          (by fun_prop : Measurable fun q : (Fin (od N) → ℝ) × (Fin (od N) → ℝ) => (q.1 ⟨j, hj⟩, q.2 ⟨j, hj⟩)))
    have hz := fun N (hN : 1 ≤ N) => ms_integral fun j hj => (hent N hN j hj).1
    have hqa : ∀ N : ℝ, 1 ≤ N → ems μ od va N = (∑ j ∈ Finset.range (od N), ∫ ω, va N ω j ^ 2 ∂μ) / od N :=
      fun N hN => (ms_integral fun j hj => (memLp_entry (ia N hN) (ma N hN) hj).integrable_sq).2
    have hqb : ∀ N : ℝ, 1 ≤ N → ems μ od vb N = (∑ j ∈ Finset.range (od N), ∫ ω, vb N ω j ^ 2 ∂μ) / od N :=
      fun N hN => (ms_integral fun j hj => (memLp_entry (ib N hN) (mb N hN) hj).integrable_sq).2
    -- the weighted terms `σ + b`, `σ + a`
    set T2 : ℝ → ℝ := fun N => (∑ j ∈ Finset.range (od N), (∫ ω, W N ω j ^ 2 ∂μ) * ∫ ω, vb N ω j ^ 2 ∂μ) / od N
    set T3 : ℝ → ℝ := fun N => (∑ j ∈ Finset.range (od N), (∫ ω, W N ω j ^ 2 ∂μ) * ∫ ω, va N ω j ^ 2 ∂μ) / od N
    have hweight : ∀ {v : ℝ → Ω → ℕ → ℝ} {cv : Cert}, Holds A r (ems μ od v) cv → cv.N0 ≤ N0 → (∀ N : ℝ, 1 ≤ N →
        ems μ od v N = (∑ j ∈ Finset.range (od N), ∫ ω, v N ω j ^ 2 ∂μ) / od N) →
        Within (C.sHi * cv.hi) (cv.lo.map (C.sLo * ·)) N0 (fun N => N ^ (2 * val A r (σ.add cv.exp)))
          (fun N => (∑ j ∈ Finset.range (od N), (∫ ω, W N ω j ^ 2 ∂μ) * ∫ ω, v N ω j ^ 2 ∂μ) / od N) :=
      fun {v cv} hv hvN hq => within_weighted hsLo (hv.mono_N0 hvN)
        fun N hN hN0 => by
          obtain ⟨hpos, hs⟩ := hWm N hN ((le_max_right _ _).trans hN0)
          obtain ⟨hl, hu⟩ := sum_weighted (fun j _ => integral_nonneg fun _ => sq_nonneg (v N _ j)) hs
          have hP : 0 < N ^ (2 * val A r σ) := Real.rpow_pos_of_pos (zero_lt_one.trans_le hN) _
          have h0 := (hs 0 hpos).1.trans (hs 0 hpos).2
          refine ⟨by rw [hq N hN]; exact hl, by rw [hq N hN]; exact hu,
            nonneg_of_mul_nonneg_left ((mul_pos hsLo hP).le.trans h0) hP, ems_nonneg μ od v N⟩
    have hT2 := hweight hcb1 ((le_max_right _ _).trans (le_max_left _ _)) hqb
    have hT3 := hweight hca1 ((le_max_left _ _).trans (le_max_left _ _)) hqa
    have hnn : ∀ (v : ℝ → Ω → ℕ → ℝ) (N : ℝ),
        0 ≤ (∑ j ∈ Finset.range (od N), (∫ ω, W N ω j ^ 2 ∂μ) * ∫ ω, v N ω j ^ 2 ∂μ) / od N := fun v N =>
      div_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (integral_nonneg fun _ => sq_nonneg _)
        (integral_nonneg fun _ => sq_nonneg _)) (Nat.cast_nonneg _)
    -- LERP_FORWARD's three terms: `a`, `σ + b`, `σ + a`
    have hterms := within_terms (A := A) (r := r) (N0 := N0) (qz := fun N => ems μ od va N + T2 N + T3 N) hr hmax
      [(ca.term, ems μ od va), ((σ.add cb.exp, C.sHi * cb.hi, cb.lo.map (C.sLo * ·)), T2),
        ((σ.add ca.exp, C.sHi * ca.hi, ca.lo.map (C.sLo * ·)), T3)]
      (.cons (fun z => (get_one_add _ z).symm) (.cons (fun z => by simp) (.cons (fun z => by simp) .nil)))
      (forall_mem_three (hca1.mono_N0 ((le_max_left _ _).trans (le_max_left _ _))) hT2 hT3)
      (forall_mem_three (fun N _ _ => ems_nonneg μ od va N) (fun N _ _ => hnn vb N) (fun N _ _ => hnn va N))
      (fun N _ _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; ring)
    have hκS : (termsκ ([(ca.term, ems μ od va), ((σ.add cb.exp, C.sHi * cb.hi, cb.lo.map (C.sLo * ·)), T2),
        ((σ.add ca.exp, C.sHi * ca.hi, ca.lo.map (C.sLo * ·)), T3)].map (·.1)) N0) =
        termsκ (lerpTerms C σ ca cb) N0 := rfl
    rw [hκS] at hterms
    have hsum := fun N (hN : 1 ≤ N) => avg_three (od N) (fun j => ∫ ω, va N ω j ^ 2 ∂μ)
      (fun j => ∫ ω, vb N ω j ^ 2 ∂μ) (fun j => ∫ ω, W N ω j ^ 2 ∂μ)
    refine ⟨fun N hN => (hz N hN).1, ?_⟩
    cases ho : ca.orth cb with
    | true =>
      obtain ⟨Da', Db', hDa', hDb', hD, hg⟩ := Cert.orth_spec ho
      rw [hDa] at hDa'
      rw [hDb] at hDb'
      cases hDa'
      cases hDb'
      have hκ' : n.κ [ca, cb] = termsκ (lerpTerms C σ ca cb) N0 := by simp [hκ, lerpκ, ho, N0]
      rw [Holds, Cert.of, hκ']
      refine ⟨hterms.1, fun N hN hN0 => ?_⟩
      have hN0' : max ca.N0 cb.N0 ≤ N := (le_max_left _ _).trans hN0
      have horth : ∀ j < od N, ∫ ω, va N ω j * vb N ω j ∂μ = 0 := fun j hj => by
        refine integral_mul_eq_zero_of_indep ((indepFun_of_disjoint hS hD (da N hN) (db N hN)).comp
          (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))) (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))))
          (measurable_entry (ma N hN) hj).aestronglyMeasurable (measurable_entry (mb N hN) hj).aestronglyMeasurable ?_
        rcases hg with ⟨T, hT⟩ | ⟨T, hT⟩
        · exact Or.inl (centred_of_gmix la hT hN ((le_max_left _ _).trans hN0') j hj)
        · exact Or.inr (centred_of_gmix lb hT hN ((le_max_right _ _).trans hN0') j hj)
      have heq : ems μ od (fun N ω j => Ops.lerpMix (va N ω j) (vb N ω j) (W N ω j)) N =
          ems μ od va N + T2 N + T3 N := by
        rw [ems, (hz N hN).2, Finset.sum_congr rfl fun j hj => (hent N hN j (Finset.mem_range.mp hj)).2.2
          ((hW N hN).2 j (Finset.mem_range.mp hj)).2 (horth j (Finset.mem_range.mp hj)), hqa N hN]
        simpa using hsum N hN 1
      rw [heq]
      exact hterms.2 N hN hN0
    | false =>
      have hκ' : n.κ [ca, cb] = (3 * (ca.hi + C.sHi * cb.hi + C.sHi * ca.hi), none, N0) := by
        simp [hκ, lerpκ, ho, lerpUpκ, N0]
      rw [Holds, Cert.of, hκ']
      refine ⟨fun l hl => by simp at hl, fun N hN hN0 => ⟨?_, fun l hl => by simp at hl⟩⟩
      have hu := (hterms.2 N hN hN0).1
      have hle : ems μ od (fun N ω j => Ops.lerpMix (va N ω j) (vb N ω j) (W N ω j)) N ≤
          3 * (ems μ od va N + T2 N + T3 N) := by
        rw [ems, (hz N hN).2, hqa N hN, ← hsum N hN 3]
        exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun j hj => (hent N hN j (Finset.mem_range.mp hj)).2.1)
          (Nat.cast_nonneg _)
      simp only [termsκ, lerpTerms, Cert.term, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
        add_zero] at hu
      nlinarith [hu, hle]
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨-, da, ma⟩ := h1.2 sa
    obtain ⟨-, db, mb⟩ := h2.2 sb
    simp only [Cert.of, hlaw]
    refine ⟨lawHolds_unknown _ _ _ _ _, ?_, fun N hN => measurable_lerp_vec (ma N hN) (mb N hN) (hWmeas N hN)⟩
    cases hX : n.deps [ca, cb] with
    | none => trivial
    | some X =>
      obtain ⟨Da', hDa', hsa⟩ := Node.deps_sub hX ca (by simp)
      obtain ⟨Db', hDb', hsb⟩ := Node.deps_sub hX cb (by simp)
      rw [hDa'] at da
      rw [hDb'] at db
      intro N hN
      exact measurable_lerp_vec (measurable_deps_mono hsa (da N hN)) (measurable_deps_mono hsb (db N hN))
        ((hW N hN).1.mono (le_iSup₂ (f := fun l (_ : l ∈ X) => S l N) p (Node.src_mem hsrc hX p (by simp))) le_rfl)

/-- **`lerp` by a deterministic weight is sound at init, upper only** (`Pre.lerpDeterministic`): pathwise
    lerp² ≤ 3 (a² + w² b² + w² a²) (`integral_lerp_sq` with a constant weight) and `w_j² ≤ sHi N^(2σ)` give
    `E ms ≤ 3 (E ms(a) + sHi N^(2σ) (E ms(b) + E ms(a)))`, LERP_FORWARD's terms `a`, `σ + b`, `σ + a`, so the output
    holds `lerpUpκ` at the engine's exponent (their max, `within_terms`). No law; the inputs' sources. -/
theorem lerpDet_kindSound (w : ℝ → ℕ → ℝ) (sHi N0 : ℝ) :
    KindSound "lerp" (Pre.lerpDeterministic w sHi N0 (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, σ, mu, g, hdims, hvals, hp, hng, hex, hκ, hlaw, hμ, hsHi, hw⟩ cs c hcs _ hc
  obtain ⟨ca, cb, e, rfl, h1, h2, hrule, -, rfl⟩ := certify_two hdims hvals hcs hc
  have hmax := lerp_terms hk hp hng hrule
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω j => Ops.lerpMix (va N ω j) (vb N ω j) (w N j) := by
    funext N ω j
    simp [hex, hvals, lerpExec]
  rw [hexec]
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨ia, hca1⟩ := h1.1 sa
    obtain ⟨ib, hcb1⟩ := h2.1 sb
    obtain ⟨-, -, ma⟩ := h1.2 sa
    obtain ⟨-, -, mb⟩ := h2.2 sb
    set N0' := max (max ca.N0 cb.N0) N0
    have hent := fun N (hN : 1 ≤ N) j (hj : j < od N) =>
      integral_lerp_sq (W := fun _ => w N j) (memLp_entry (ia N hN) (ma N hN) hj)
        (memLp_entry (ib N hN) (mb N hN) hj) (memLp_const _) (indepFun_const_left _ _)
    have hz := fun N (hN : 1 ≤ N) => ms_integral fun j hj => (hent N hN j hj).1
    have hq : ∀ {v : ℝ → Ω → ℕ → ℝ}, (∀ N : ℝ, 1 ≤ N → ∀ j < od N, MemLp (fun ω => v N ω j) 2 μ) →
        ∀ N : ℝ, 1 ≤ N → ems μ od v N = (∑ j ∈ Finset.range (od N), ∫ ω, v N ω j ^ 2 ∂μ) / od N :=
      fun hv N hN => (ms_integral fun j hj => (hv N hN j hj).integrable_sq).2
    -- the weighted terms `σ + b`, `σ + a`, upper only
    have hup : ∀ {v : ℝ → Ω → ℕ → ℝ} {cv : Cert}, Holds A r (ems μ od v) cv → cv.N0 ≤ N0' →
        Within (sHi * cv.hi) none N0' (fun N => N ^ (2 * val A r (σ.add cv.exp)))
          (fun N => sHi * N ^ (2 * val A r σ) * ems μ od v N) := fun {v cv} hv hvN =>
      ⟨fun l hl => by simp at hl, fun N hN hN0 => ⟨by
        have hP : 0 ≤ N ^ (2 * val A r σ) := Real.rpow_nonneg (by linarith) _
        dsimp only
        rw [val_add, mul_add, Real.rpow_add (by linarith)]
        calc sHi * N ^ (2 * val A r σ) * ems μ od v N
            ≤ sHi * N ^ (2 * val A r σ) * (cv.hi * N ^ (2 * val A r cv.exp)) :=
              mul_le_mul_of_nonneg_left (hv.2 N hN (hvN.trans hN0)).1 (mul_nonneg hsHi hP)
          _ = _ := by ring, fun l hl => by simp at hl⟩⟩
    have hW := within_terms (A := A) (r := r) (N0 := N0')
      (qz := fun N => ems μ od va N + sHi * N ^ (2 * val A r σ) * ems μ od vb N +
        sHi * N ^ (2 * val A r σ) * ems μ od va N) hr hmax
      [((ca.exp, ca.hi, none), ems μ od va),
        ((σ.add cb.exp, sHi * cb.hi, none), fun N => sHi * N ^ (2 * val A r σ) * ems μ od vb N),
        ((σ.add ca.exp, sHi * ca.hi, none), fun N => sHi * N ^ (2 * val A r σ) * ems μ od va N)]
      (.cons (fun z => (get_one_add _ z).symm) (.cons (fun z => by simp) (.cons (fun z => by simp) .nil)))
      (forall_mem_three ⟨fun l hl => by simp at hl, fun N hN hN0 =>
          ⟨(hca1.2 N hN ((le_max_left _ _).trans ((le_max_left _ _).trans hN0))).1, fun l hl => by simp at hl⟩⟩
        (hup hcb1 ((le_max_right _ _).trans (le_max_left _ _))) (hup hca1 ((le_max_left _ _).trans (le_max_left _ _))))
      (forall_mem_three (fun N _ _ => ems_nonneg μ od va N)
        (fun N hN _ => mul_nonneg (mul_nonneg hsHi (Real.rpow_nonneg (by linarith) _)) (ems_nonneg μ od vb N))
        (fun N hN _ => mul_nonneg (mul_nonneg hsHi (Real.rpow_nonneg (by linarith) _)) (ems_nonneg μ od va N)))
      (fun N _ _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; ring)
    simp only [termsκ, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at hW
    refine ⟨fun N hN => (hz N hN).1, ?_⟩
    rw [Holds, Cert.of, hκ]
    refine ⟨fun l hl => by simp [lerpUpκ] at hl, fun N hN hN0 => ⟨?_, fun l hl => by simp [lerpUpκ] at hl⟩⟩
    simp only [lerpUpκ] at hN0 ⊢
    have hP : 0 ≤ N ^ (2 * val A r σ) := Real.rpow_nonneg (by linarith) _
    have hle : ems μ od (fun N ω j => Ops.lerpMix (va N ω j) (vb N ω j) (w N j)) N ≤
        3 * (ems μ od va N + sHi * N ^ (2 * val A r σ) * ems μ od vb N +
          sHi * N ^ (2 * val A r σ) * ems μ od va N) := by
      rw [ems, (hz N hN).2, hq (fun N hN j hj => memLp_entry (ia N hN) (ma N hN) hj) N hN,
        hq (fun N hN j hj => memLp_entry (ib N hN) (mb N hN) hj) N hN]
      calc (∑ j ∈ Finset.range (od N), ∫ ω, Ops.lerpMix (va N ω j) (vb N ω j) (w N j) ^ 2 ∂μ) / od N
          ≤ (∑ j ∈ Finset.range (od N), 3 * (∫ ω, va N ω j ^ 2 ∂μ + sHi * N ^ (2 * val A r σ) *
              (∫ ω, va N ω j ^ 2 ∂μ + ∫ ω, vb N ω j ^ 2 ∂μ))) / od N := by
            refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun j hj => ?_) (Nat.cast_nonneg _)
            have hj := Finset.mem_range.mp hj
            refine ((hent N hN j hj).2.1).trans ?_
            simp only [integral_const, probReal_univ, one_smul]
            have hs : 0 ≤ ∫ ω, va N ω j ^ 2 ∂μ + ∫ ω, vb N ω j ^ 2 ∂μ :=
              add_nonneg (integral_nonneg fun ω => sq_nonneg _) (integral_nonneg fun ω => sq_nonneg _)
            have := hw N hN ((le_max_right _ _).trans hN0) j hj
            nlinarith
        _ = _ := by
            simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
            ring
    have hu := (hW.2 N hN hN0).1
    nlinarith [hu, hle]
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨-, da, ma⟩ := h1.2 sa
    obtain ⟨-, db, mb⟩ := h2.2 sb
    simp only [Cert.of, hlaw]
    exact ⟨lawHolds_unknown _ _ _ _ _, n.facts_of_outMeas (ins := [(od, va), (od, vb)])
      (fun N _ h => measurable_lerp_vec (h (od, va) (by simp)) (h (od, vb) (by simp)) measurable_const)
      (.cons ⟨da, ma⟩ (.cons ⟨db, mb⟩ .nil))⟩

end TensorEngine.AbsInt
