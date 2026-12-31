/- Local soundness at init under `Pre/AddMore.lean` of the sums with orthogonal parts (`add` of independent inputs one
   of them centred, `Cert.orth`; `offset` of a centred input; `bias` / `score_bias` by a fresh mean-zero draw): the
   output's expected mean square is the sum of its parts' (claims.ADD_FORWARD, `add_forward_identity_holds`), so it
   holds `termsκ` (`within_terms`) at the generated rule's exponent, the max of the terms. Witnesses:
   `Kinds/OrthWitness.lean`. -/
import TensorEngine.AbsInt.Kinds.Add
import TensorEngine.AbsInt.Pre.AddMore

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory ProbabilityTheory

variable {A : Finset String} {r : String → ℝ}

/-! ### Orthogonal parts -/

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}

/-- The engine's `add` exponent: the max of claims.ADD_FORWARD's terms `a`, `b`, or of the joint reading's inputs. -/
theorem add_terms (hk : op.kind = "add") (hng : pretrainedShape p = false) {x y m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x, y] = some m) :
    maxList [one.add x, one.add y] = some m ∨ maxList [x, y] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  by_cases ho : ctx.moment = "orthogonal addends" ∨ ctx.moment = "unread"
  · simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD, Claim.termValue, if_pos ho] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact .inl hmax
  · simp [forwardPrim, hk, nth, need, if_neg ho] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact .inr hmax

/-- The engine's `offset` exponent (claims.ADD_FORWARD with the constant's `b = 0`): the max of `x` and `0`. -/
theorem offset_terms (hk : op.kind = "offset") (hng : pretrainedShape p = false) {x m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x] = some m) : maxList [one.add x, one.add one] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD, Claim.termValue] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  exact hmax

/-- The engine's `bias` / `score_bias` exponent (claims.ADD_FORWARD with `b` the random part σ): the max of `x`,
    `σ`. -/
theorem bias_terms (hk : op.kind = "bias" ∨ op.kind = "score_bias") {σ : Exp} {mu g : Option Exp}
    (hp : p = some ⟨some σ, mu, g⟩) (hng : pretrainedShape p = false) {x m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x] = some m) : maxList [one.add x, one.add σ] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  subst hp
  rcases hk with hk | hk <;>
  · simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD, Claim.termValue] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact hmax

end rule

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **Orthogonal parts' mean squares add** (claims.ADD_FORWARD, `add_forward_identity_holds` per entry): entries in
    L² with `E a_j b_j = 0` give `E ms(a + b) = E ms(a) + E ms(b)`, the sum's mean square integrable. -/
theorem ems_add_orth {μ : Measure Ω} [IsProbabilityMeasure μ] {d : ℕ} {a b : Ω → ℕ → ℝ}
    (ha : ∀ j < d, MemLp (fun ω => a ω j) 2 μ) (hb : ∀ j < d, MemLp (fun ω => b ω j) 2 μ)
    (hab : ∀ j < d, ∫ ω, a ω j * b ω j ∂μ = 0) :
    Integrable (fun ω => ms d fun j => Ops.biasAdd (a ω j) (b ω j)) μ ∧
      ∫ ω, ms d (fun j => Ops.biasAdd (a ω j) (b ω j)) ∂μ = ∫ ω, ms d (a ω) ∂μ + ∫ ω,
          ms d (b ω) ∂μ := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := (inferInstance : IsProbabilityMeasure μ)
  have hz : ∀ j < d, Integrable (fun ω => Ops.biasAdd (a ω j) (b ω j) ^ 2) μ := fun j hj =>
    ((ha j hj).add (hb j hj)).integrable_sq
  obtain ⟨iz, ez⟩ := ms_integral hz
  refine ⟨iz, ?_⟩
  rw [ez, (ms_integral fun j hj => (ha j hj).integrable_sq).2, (ms_integral fun j hj => (hb j hj).integrable_sq).2,
    ← add_div, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun j hj => (add_forward_identity_holds (fun ω => a ω j) (fun ω => b ω j) 0).1
    (ha j (Finset.mem_range.mp hj)) (hb j (Finset.mem_range.mp hj)) (hab j (Finset.mem_range.mp hj))

/-- **A centred tensor offset by a fixed table** (claims.ADD_FORWARD's constant part, `add_forward_identity_holds`
    per entry): `E ms(x + c) = E ms(x) + ms(c)`, integrable. -/
theorem ems_offset {μ : Measure Ω} [IsProbabilityMeasure μ] {d : ℕ} {x : Ω → ℕ → ℝ} {c : ℕ → ℝ}
    (hx : ∀ j < d, MemLp (fun ω => x ω j) 2 μ) (h0 : ∀ j < d, ∫ ω, x ω j ∂μ = 0) :
    Integrable (fun ω => ms d fun j => Ops.offsetBy (x ω j) (c j)) μ ∧
      ∫ ω, ms d (fun j => Ops.offsetBy (x ω j) (c j)) ∂μ = ∫ ω, ms d (x ω) ∂μ + ms d c := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := (inferInstance : IsProbabilityMeasure μ)
  have hz : ∀ j < d, Integrable (fun ω => Ops.offsetBy (x ω j) (c j) ^ 2) μ := fun j hj =>
    ((hx j hj).add (memLp_const (c j))).integrable_sq
  obtain ⟨iz, ez⟩ := ms_integral hz
  refine ⟨iz, ?_⟩
  rw [ez, (ms_integral fun j hj => (hx j hj).integrable_sq).2, ms, ← add_div, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun j hj => (add_forward_identity_holds (fun ω => x ω j) (fun _ => 0) (c j)).2
    (hx j (Finset.mem_range.mp hj)) (h0 j (Finset.mem_range.mp hj))

/-! ### `add` of orthogonal inputs -/

/-- **`add` of orthogonal inputs is sound at init** (`Pre.addOrthogonal`): for orthogonal certificates (`Cert.orth`:
    disjoint sources, independent under `Sources`, one a Gaussian mixture, centred) the sum's expected mean square is
    the sum of the inputs' (`ems_add_orth`), so the sum holds `termsκ` of their terms at the engine's exponent (the
    max, claims.ADD_FORWARD): hi = hi_a + hi_b, lo the dominant inputs' lower constants' sum, beyond the larger
    threshold; otherwise `add_kindSound`'s constants. Law `addLaw`, the union of the sources. -/
theorem add_orth_kindSound : KindSound "add" (Pre.addOrthogonal (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, hdims, hvals, hex, hκ, hlaw, hng, hS, hμ⟩ cs c hcs hm hc
  obtain ⟨ca, cb, e, rfl, h1, h2, hrule, -, hcdef⟩ := certify_two hdims hvals hcs hc
  cases ho : ca.orth cb with
  | false =>
    have hc' : ({ n with κ := addκ A r } : Node Ω).certify [ca, cb] = n.certify [ca, cb] := by
      simp [Node.certify, Node.fresh, Node.rule, Node.stated, Node.deps, hκ, addOrthκ, ho]
    exact add_kindSound A r hr asm S { n with κ := addκ A r } μ ins od hk
        ⟨va, vb, hdims, hvals, hex, rfl, hlaw, hng⟩
      [ca, cb] c hcs hm (hc'.trans hc)
  | true =>
  subst hcdef
  obtain ⟨Da, Db, hDa, hDb, hD, hg⟩ := Cert.orth_spec ho
  have hget := add_rule_get hk hng hrule
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.biasAdd (va N ω j) (vb N ω j) :=
      by
    funext N ω j
    simp [hex, hvals, addExec]
  rw [hexec]
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨ia, hca1⟩ := h1.1 sa
    obtain ⟨ib, hcb1⟩ := h2.1 sb
    obtain ⟨la, da, ma⟩ := h1.2 sa
    obtain ⟨lb, db, mb⟩ := h2.2 sb
    rw [hDa] at da
    rw [hDb] at db
    have horth : ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N →
        ∀ j < od N, ∫ ω, va N ω j * vb N ω j ∂μ = 0 := by
      intro N hN hN0 j hj
      refine integral_mul_eq_zero_of_indep ((indepFun_of_disjoint hS hD (da N hN) (db N hN)).comp
        (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))) (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))))
        (measurable_entry (ma N hN) hj).aestronglyMeasurable (measurable_entry (mb N hN) hj).aestronglyMeasurable ?_
      rcases hg with ⟨T, hT⟩ | ⟨T, hT⟩
      · exact Or.inl (centred_of_gmix la hT hN ((le_max_left _ _).trans hN0) j hj)
      · exact Or.inr (centred_of_gmix lb hT hN ((le_max_right _ _).trans hN0) j hj)
    have hκ' : n.κ [ca, cb] = termsκ [ca.term, cb.term] (max ca.N0 cb.N0) := by simp [hκ, addOrthκ, ho]
    have hN0ab : ∀ N, (n.κ [ca, cb]).2.2 ≤ N → max ca.N0 cb.N0 ≤ N := fun N h => by
      rw [hκ'] at h
      exact h
    refine ⟨fun N hN hN0 => (add_local hr [] hget ma mb ia ib hca1 hcb1).1 N hN (hN0ab N hN0), ?_⟩
    rw [Holds, Cert.of, hκ']
    rcases add_terms hk hng hrule with hmax | hmax <;>
    exact within_terms hr hmax [(ca.term, ems μ od va), (cb.term, ems μ od vb)]
      (.cons (fun z => by simp [Cert.term]) (.cons (fun z => by simp [Cert.term]) .nil))
      ⟨hca1.mono_N0 (le_max_left _ _), hcb1.mono_N0 (le_max_right _ _)⟩
      ⟨fun N _ _ => ems_nonneg μ od va N, fun N _ _ => ems_nonneg μ od vb N⟩
      fun N hN hN0 => by
        rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons, List.sum_nil, add_zero]
        exact (ems_add_orth (fun j hj => memLp_entry (ia N hN ((le_max_left _ _).trans hN0)) (ma N hN) hj)
          (fun j hj => memLp_entry (ib N hN ((le_max_right _ _).trans hN0)) (mb N hN) hj) (horth N hN hN0)).2
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨ia, hca1⟩ := h1.1 sa
    obtain ⟨ib, hcb1⟩ := h2.1 sb
    obtain ⟨la, da, ma⟩ := h1.2 sa
    obtain ⟨lb, db, mb⟩ := h2.2 sb
    refine ⟨?_, n.facts_of_outMeas (ins := [(od, va), (od, vb)])
      (fun N _ h => measurable_add_vec (h (od, va) (by simp)) (h (od, vb) (by simp)))
      (.cons ⟨da, ma⟩ (.cons ⟨db, mb⟩ .nil))⟩
    simp only [Cert.of, hκ, hlaw, addOrthκ, ho, ↓reduceIte, termsκ]
    exact add_lawHolds ma mb (m4e_sound ia hca1 la) (m4e_sound ib hcb1 lb)
      (val_mono A r hr fun z => by rw [hget]; simp) (val_mono A r hr fun z => by rw [hget]; simp)
      (le_max_left _ _) (le_max_right _ _)

/-! ### `offset` of a centred input -/

/-- A fixed table holds `tableCert` (its mean square within `[cLo, cHi]` beyond `N0`). -/
theorem tableCert_holds {d : ℝ → ℕ} {c : ℝ → ℕ → ℝ} {cLo cHi N0 : ℝ} (hcLo : 0 < cLo)
    (hc : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → cLo ≤ ms (d N) (c N) ∧ ms (d N) (c N) ≤ cHi) :
    Holds A r (fun N => ms (d N) (c N)) (tableCert cLo cHi N0) := by
  refine ⟨fun l hl => by cases hl; exact hcLo, fun N hN hN0 => ?_⟩
  simp only [tableCert, val_one, mul_zero, Real.rpow_zero, mul_one]
  exact ⟨(hc N hN hN0).2, fun l hl => by cases hl; exact (hc N hN hN0).1⟩

/-- **`offset` of a centred input is sound at init** (`Pre.offsetCentered`): for a Gaussian-mixture input (centred
    entries) `E ms(x + c) = E ms(x) + ms(c)` (`ems_offset`), so the output holds `termsκ` of the input's term and the
    table's (exponent 0) at the engine's exponent (max(ξ, 0), claims.ADD_FORWARD): hi = hi_x + cHi, lo the dominant
    terms' lower constants' sum (lo_x if ξ ≥ 0, cLo if ξ ≤ 0 componentwise, lo_x + cLo at ξ = 0), beyond
    max(N0_x, N0); otherwise `addκ` of the input and the table (`add_local`). No law; the input's sources. -/
theorem offset_kindSound (c : ℝ → ℕ → ℝ) (cLo cHi N0 : ℝ) :
    KindSound "offset" (Pre.offsetCentered c cLo cHi N0 (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨v, hd, hv, hex, hκ, hlaw, hng, hμ, hcLo, hc⟩ cs c' hcs _ hc'
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, -, rfl⟩ := certify_one hd hv hcs hc'
  have hmax := offset_terms hk hng he
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.offsetBy (v N ω j) (c N j) := by
    funext N ω j
    simp [hex, hv, offsetExec]
  rw [hexec]
  have hasm0 : (∀ s ∈ (n.stated ++ cx.stated).eraseDups, asm s) → ∀ s ∈ cx.stated, asm s := fun hasm s hs =>
    hasm s (stated_sub (List.Subset.refl _) s hs)
  have hT := tableCert_holds (A := A) (r := r) hcLo hc
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨ix, hx⟩ := hcx (hasm0 hasm)
    obtain ⟨lx, -, mx⟩ := hfx (hasm0 hasm)
    cases hg : cx.law.gmix with
    | none =>
      have hκ' : n.κ [cx] = addκ A r [cx, tableCert cLo cHi N0] := by simp [hκ, offsetκ, hg]
      rw [hκ']
      have hTe : Holds A r (ems μ od fun N (_ : Ω) => c N) (tableCert cLo cHi N0) := by
        rwa [show ems μ od (fun N (_ : Ω) => c N) = fun N => ms (od N) (c N) from funext fun N => by simp [ems]]
      have h := add_local hr [] (m := e) (vb := fun N (_ : Ω) => c N)
        (fun z => by simp [maxList_pair hmax, tableCert]) mx
        (fun N _ => measurable_const) ix (fun N _ _ => integrable_const _) hx hTe
      exact ⟨fun N hN hN0 => h.1 N hN ((le_max_left _ _).trans hN0), h.2⟩
    | some T =>
      have hκ' : n.κ [cx] = termsκ [cx.term, (tableCert cLo cHi N0).term] (max cx.N0 N0) := by
        simp [hκ, offsetκ, hg]
      rw [hκ']
      have hmeas : ∀ N : ℝ, 1 ≤ N →
          Measurable fun ω (j : Fin (od N)) => Ops.offsetBy (v N ω j) (c N j) := fun N hN =>
        measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp (mx N hN)).add_const _
      refine ⟨fun N hN hN0 => (((ix N hN ((le_max_left _ _).trans hN0)).add
        (integrable_const (ms (od N) (c N)))).const_mul 2).mono'
        (measurable_ms (hmeas N hN)).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_of_nonneg (ms_nonneg _ _)]
          exact ms_add_le _ _ _), ?_⟩
      rw [Holds, Cert.of]
      exact within_terms hr hmax [(cx.term, ems μ od v), ((tableCert cLo cHi N0).term, fun N => ms (od N) (c N))]
        (.cons (fun z => by simp [Cert.term]) (.cons (fun z => by simp [Cert.term, tableCert]) .nil))
        ⟨hx.mono_N0 (le_max_left _ _), hT.mono_N0 (le_max_right _ _)⟩
        ⟨fun N _ _ => ems_nonneg μ od v N, fun N _ _ => ms_nonneg _ _⟩
        fun N hN hN0 => by
          rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons, List.sum_nil, add_zero]
          exact (ems_offset (c := c N) (fun j hj => memLp_entry (ix N hN ((le_max_left _ _).trans hN0)) (mx N hN) hj)
            (centred_of_gmix lx hg hN ((le_max_left _ _).trans hN0))).2
  · obtain ⟨-, hxd, mx⟩ := hfx (hasm0 hasm)
    simp only [Cert.of, hlaw]
    exact ⟨lawHolds_unknown _ _ _ _ _, n.facts_of_outMeas (outMeas_one fun N _ h =>
      measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp h).add_const _) (.cons ⟨hxd, mx⟩ .nil)⟩

/-! ### `bias` / `score_bias` by a fresh draw -/

omit [MeasurableSpace Ω] in
/-- The own draw `p` of a node with `src = [p]` is absent from a fresh input's sources. -/
theorem fresh_one {n : Node Ω} {p : String} (hsrc : n.op.src = some [p]) {c : Cert} (h : n.fresh [c] = true) :
    ∃ D, c.deps = some D ∧ p ∉ D := by
  cases hD : c.deps with
  | none => simp [Node.fresh, FOp.fresh, hsrc, hD] at h
  | some D => exact ⟨D, rfl, by simpa [Node.fresh, FOp.fresh, hsrc, hD] using h⟩

/-- **`bias` / `score_bias` by a fresh mean-zero draw is sound at init** (`Pre.biasRandom`): the draw `B` of the
    node's parameter `p`, fresh against the input (independent under `Sources`) and centred, so
    `E ms(x + B) = E ms(x) + E ms(B)` (`ems_add_orth`): the output holds `termsκ` of the input's term and the draw's
    `(σ; sLo, sHi)` at the engine's exponent (max(ξ, σ), claims.ADD_FORWARD): hi = hi_x + sHi, lo the dominant terms'
    lower constants' sum, beyond max(N0_x, N0). No law; sources `p` and the input's. -/
theorem biasAdd_kindSound {kind : String} (hkind : kind = "bias" ∨ kind = "score_bias") (C : DrawConsts) :
    KindSound kind (Pre.biasRandom C (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk
      ⟨v, σ, mu, g, p, B, hd, hv, hp, hpn, hng, hex, hκ, hlaw, hS, hμ, hsLo, hB, hBm⟩
    cs c hcs _ hc
  have hk' : n.op.op.kind = "bias" ∨ n.op.op.kind = "score_bias" := hk ▸ hkind
  have hsrc : n.op.src = some [p] := by
    rcases hk' with h | h <;> simp [FOp.src, h, drawOf, drawTable, hp, hpn]
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, hfresh, rfl⟩ := certify_one hd hv hcs hc
  obtain ⟨D, hD, hpD⟩ := fresh_one hsrc hfresh
  have hmax := bias_terms hk' hp hng he
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.biasAdd (v N ω j) (B N ω j) :=
      by
    funext N ω j
    simp [hex, hv, biasExec]
  rw [hexec]
  have hasm0 : (∀ s ∈ (n.stated ++ cx.stated).eraseDups, asm s) → ∀ s ∈ cx.stated, asm s := fun hasm s hs =>
    hasm s (stated_sub (List.Subset.refl _) s hs)
  have hBl2 : ∀ N : ℝ, 1 ≤ N → ∀ j < od N, MemLp (fun ω => B N ω j) 2 μ := fun N hN j hj =>
      ((hB N hN).2 j hj).1
  have hBmeas : ∀ N : ℝ, 1 ≤ N → Measurable fun ω (j : Fin (od N)) => B N ω j := fun N hN =>
    (hB N hN).1.mono ((hS N).1 p) le_rfl
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨ix, hx⟩ := hcx (hasm0 hasm)
    obtain ⟨-, hxd, mx⟩ := hfx (hasm0 hasm)
    rw [hD] at hxd
    have hsum : ∀ N : ℝ, 1 ≤ N → cx.N0 ≤ N → _ := fun N hN hN0 =>
      ems_add_orth (fun j hj => memLp_entry (ix N hN hN0) (mx N hN) hj)
      (hBl2 N hN) fun j hj => integral_mul_eq_zero_of_indep
        ((indepFun_of_sources hS hpD (hB N hN).1 (hxd N hN)).symm.comp
          (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))) (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))))
        (measurable_entry (mx N hN) hj).aestronglyMeasurable (measurable_entry (hBmeas N hN) hj).aestronglyMeasurable
        (Or.inr ((hB N hN).2 j hj).2)
    have hN0x : ∀ N, (n.κ [cx]).2.2 ≤ N → cx.N0 ≤ N := fun N h => by
      rw [hκ] at h
      exact le_of_max_le_left h
    refine ⟨fun N hN hN0 => (hsum N hN (hN0x N hN0)).1, ?_⟩
    rw [Holds, Cert.of, hκ, biasκ]
    exact within_terms hr hmax [(cx.term, ems μ od v), ((σ, C.sHi, some C.sLo), ems μ od B)]
      (.cons (fun z => by simp [Cert.term]) (.cons (fun z => by simp) .nil))
      ⟨hx.mono_N0 (le_max_left _ _), ⟨fun l hl => by cases hl; exact hsLo, fun N hN hN0 =>
        ⟨(hBm N hN ((le_max_right _ _).trans hN0)).2, fun l hl => by
          cases hl; exact (hBm N hN ((le_max_right _ _).trans hN0)).1⟩⟩⟩
      ⟨fun N _ _ => ems_nonneg μ od v N, fun N _ _ => ems_nonneg μ od B N⟩
      fun N hN hN0 => by
        rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons, List.sum_nil, add_zero]
        exact (hsum N hN ((le_max_left _ _).trans hN0)).2
  · obtain ⟨-, hxd, mx⟩ := hfx (hasm0 hasm)
    rw [hD] at hxd
    simp only [Cert.of, hlaw]
    refine ⟨lawHolds_unknown _ _ _ _ _, ?_, fun N hN => measurable_add_vec (mx N hN) (hBmeas N hN)⟩
    rw [Node.deps_one hsrc hD]
    intro N hN
    exact measurable_add_vec (measurable_deps_mono (fun l hl => by simp [hl]) (hxd N hN))
      ((hB N hN).1.mono (le_iSup₂ (f := fun l (_ : l ∈ ([p] ++ D).eraseDups) => S l N) p (by simp)) le_rfl)

end TensorEngine.AbsInt
