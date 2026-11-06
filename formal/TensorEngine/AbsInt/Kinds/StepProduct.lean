/- Local soundness at step t of `gain`, `lerp`, `shortconv` under `Pre/StepProduct.lean`: the init part from the
   kind's init theorem; the change is a sum of `T` products of two factors (init weights, update, an input's init
   value or change), bounded by `Kinds/StepProductFac.lean`, each term landing in a channel of the generated change
   rule (`Kinds/StepProductRule.lean`). -/
import TensorEngine.AbsInt.Kinds.Gain
import TensorEngine.AbsInt.Kinds.Lerp
import TensorEngine.AbsInt.Kinds.LinearMore
import TensorEngine.AbsInt.Kinds.StepProductFac

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-! ### The kinds -/

section kinds

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-- **`gain` at step t** (`Pre.gainStep`): the init part from `gain_kindSound`; the change `Δx w + x0 U + Δx U`
    (`GAIN_DELTA`'s three terms, the update broadcast) has `E dmom₂ ≤ 3 (√(E ms4 w) √(E dmom₄ Δx) + √(E
    ms4 U) √(E ms4 x0) + √(E ms4 U) √(E dmom₄ Δx))`, `ms4(w) ≤ cHi² N^(4σ)` (`fac_det`), and each
    term's scale lies in a channel of the rule: `σ + Δ`, `μ + x`, `μ + Δ` under `grown + Δ` (grown = μ).
    Upper only: `3 (n cHi √hi_Δ + √(C4 M) + n √(C4 hi_Δ))`. -/
theorem gain_step_kindSound (w : ℝ → ℕ → ℝ) (cHi cLo N0 : ℝ) :
    StepKindSound "gain" (Pre.gainStep w cHi cLo N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, p, msz, P, rfl, hpre, ⟨hprob, hp, hpn, hord, hneeds,
    hvt, hUs⟩, hP, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨_, σ', _, _, hd, -, hp', -, hexec, -, -, -, hw⟩ := id hpre
  obtain rfl : od = t.dim := (List.cons.inj hd).1.symm
  obtain rfl : σ = σ' := by
    rw [hp] at hp'
    cases hp'
    rfl
  obtain ⟨c0, f, ch, k, rfl, h0, hd0, hord0, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (gain_kindSound w cHi cLo N0 A r hr asm S n.toNode μ _ _ hkind hpre) h0
    (StepNode.missing_init hm) hfr he
  refine ⟨by simpa using hinit, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 hord0
  rw [hκΔ] at hk
  obtain ⟨M, hM, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hdx, hdz⟩ := gain_dom (A := A) (r := r) hkind hdc
  have hlo : (if n.twoSided d [c0] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hasm0 : ∀ s ∈ c0.1.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  have hasmΔ : ∀ s ∈ c0.2.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_right _ _) s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨hNx, hNΔ⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm⟩ := hUs N hN hNW
  have hNp : 0 < N := by linarith
  -- the four factors
  have FW : Fac μ (t.dim N) (fun _ => w N) (cHi ^ 2 * N ^ (4 * val A r σ)) := by
    obtain ⟨hpos, hb⟩ := hw N hN hNW
    rw [rpow_four_eq hNp, ← mul_pow]
    exact fac_det (fun i hi => (hb i hi).1) ((sq_nonneg _).trans (hb 0 hpos).1)
  have FU : Fac μ (t.dim N) (fun ω i => U.val p N ω (i % msz N)) (C4 * N ^ (4 * val A r m)) :=
    Fac.of_le (fac_update hU hd4 hN hUm) (fun i _ => hUm _) fun ω => by rw [hsz, hP N]; exact ms4_bcast_le _ _ _
  have Fx := fac_init h0 hasm0 hM hN hNx
  have FΔ := fac_change hd0 hord0 hasmΔ
      (fun i hi => ⟨hvt _ (List.mem_singleton_self _) N i hi, Fx.1 i hi⟩) hN hNΔ
  have hid : dmom 2 ⟨t.dim, fun N ω => n.exec N ω ([(j, t)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(j, t)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (t.dim N) fun i =>
        ∑ k : Fin 3, (![fun _ => w N, fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N)] k) ω i * (![fun ω i => t.vt N ω i - t.v0 N ω i, t.v0 N,
            fun ω i => t.vt N ω i - t.v0 N ω i] k) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    simp only [hexec, hexT, gainExec, Ops.gainMul, List.map_cons, List.map_nil, List.headD_cons,
      Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
      Matrix.tail_cons]
    ring
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) Finset.univ (a := ![_, _, _]) (b := ![_, _, _])
    (Fa := ![cHi ^ 2 * N ^ (4 * val A r σ), C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m)])
    (Fb := ![_, M * N ^ (4 * val A r c0.1.exp), _]) fun k _ => by
      fin_cases k
      exacts [⟨FW, FΔ⟩, ⟨FU, Fx⟩, ⟨FU, FΔ⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    3 * (chanCount c0.2 * √(cHi ^ 2 * c0.2.hi) + √(C4 * M) + chanCount c0.2 * √(C4 * c0.2.hi)), none,
    max (max c0.1.N0 c0.2.N0) N0, (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ N
  have hC4 := FU.const_nonneg hNp
  have b1 := sqrt_chan_le (h := c0.2.hi) (G := G) hN (FW.const_nonneg hNp) fun e he => (hdz e he).1.le hr hN _ _ _ _
  have b2 := sqrt_single_le (C' := M) (G := G) hN hC4 (hdx.le hr hN _ _ _ _)
  have b3 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hC4 fun e he => (hdz e he).2.le hr hN _ _ _ _
  simp only [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, chanCount, chanList]
  push_cast
  linarith [b1, b2, b3]

/-- `lerp` at step t from its init obligation, executed as `lerpExec W0` at init and with `W0 + U` (the update
    broadcast) at step t, `W0` a factor of bound `Cw N^(4σ)` beyond `N0`: the change
    `Δa + W0 Δb − W0 Δa + U b − U a + U Δb − U Δa` (`LERP_DELTA`'s seven terms, `Ops.lerpMix` =
    `a + w (b − a)`) is bounded by `7 Σ_k √(E ms4 f_k) √(E ms4 g_k)` over its factors, each term's scale in a
    channel of the rule (`Δa`; `σ + Δ`; `μ + a`, `μ + b`; `μ + Δ` under `grown + Δ`). Upper only. -/
theorem lerp_step_of {d : UpdateDecl} {n : StepNode Ω} {μ : Measure Ω} {U : Update Ω} {ja jb : ℕ}
    {ta tb : Tensor Ω} {od : ℝ → ℕ} {σ m : Exp} {p : String} {msz P : ℝ → ℕ}
        {W0 : ℝ → Ω → ℕ → ℝ} {Cw N0 : ℝ}
    (hr : ∀ a, 0 ≤ r a) (hkind : n.op.op.kind = "lerp")
    (hinit : n.toNode.LocalSound A r asm S μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od) (hod : od = ta.dim)
    (hdb : tb.dim = ta.dim) (hps : Pre.ProductStep n μ U [(ja, ta), (jb, tb)] σ m p msz N0)
    (hFW : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → Fac μ (ta.dim N) (W0 N) (Cw * N ^ (4 * val A r σ)))
    (hP : ∀ N, ta.dim N = P N * msz N) (hexec : n.exec = lerpExec W0)
    (hexT : n.execT U = lerpExec fun N ω i => W0 N ω i + U.val p N ω (i % msz N))
    (hκΔ : n.κΔ = Pre.lerpκΔ p Cw N0) :
    n.LocalSound A r asm S d μ U [(ja, ta), (jb, tb)] od := by
  obtain ⟨hprob, hp, hpn, hord, hneeds, hvt, hUs⟩ := hps
  subst hod
  rintro hU - cs c hcs hm hc
  obtain ⟨ca, cb, rfl, ha, hb⟩ : ∃ ca cb, cs = [ca, cb] ∧ StepConc A r asm S μ ta (.ok ca) ∧
      StepConc A r asm S μ tb (.ok cb) := by
    cases hcs with
    | cons h0 h1 => cases h1 with
      | cons h1 h2 => cases h2; exact ⟨_, _, rfl, h0, h1⟩
  obtain ⟨f, ch, k, he, hfr, hk, rfl⟩ := stepCertify_eq hc
  have horda := order_of_missing hm ca (by simp)
  have hordb := order_of_missing hm cb (by simp)
  refine ⟨by simpa using step_init_list hinit hcs (StepNode.missing_init hm) hfr he, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 horda hordb
  rw [hκΔ] at hk
  obtain ⟨Ma, hMa, hk⟩ := Option.bind_eq_some_iff.mp hk
  obtain ⟨Mb, hMb, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨⟨hxa, hxb⟩, hza, hzb⟩ := lerp_dom (A := A) (r := r) hkind hdc
  have hlo : (if n.twoSided d [ca, cb] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hsub : ∀ l ⊆ ([ca, cb].flatMap fun c => c.1.stated ++ c.2.stated), ∀ s ∈ l, asm s :=
    fun l hl s hs => hasm s (stated_sub hl s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨⟨hNxa, hNΔa⟩, hNxb, hNΔb⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm⟩ := hUs N hN hNW
  have hNp : 0 < N := by linarith
  have hsa : ∀ s ∈ ca.1.stated, asm s := hsub _ fun s hs => by simp [hs]
  have hsΔa : ∀ s ∈ ca.2.stated, asm s := hsub _ fun s hs => by simp [hs]
  have hsb : ∀ s ∈ cb.1.stated, asm s := hsub _ fun s hs => by simp [hs]
  have hsΔb : ∀ s ∈ cb.2.stated, asm s := hsub _ fun s hs => by simp [hs]
  have Fa := fac_init ha.1 hsa hMa hN hNxa
  have Fb := fac_init hb.1 hsb hMb hN hNxb
  rw [hdb] at Fb
  have FΔa := fac_change ha.2 horda hsΔa (fun i hi => ⟨hvt (ja, ta) (by simp) N i hi, Fa.1 i hi⟩) hN hNΔa
  have FΔb := fac_change hb.2 hordb hsΔb (fun i hi => ⟨hvt (jb, tb) (by simp) N i hi,
    Fb.1 i (hdb ▸ hi)⟩) hN hNΔb
  rw [hdb] at FΔb
  have FW := hFW N hN hNW
  have FU : Fac μ (ta.dim N) (fun ω i => U.val p N ω (i % msz N)) (C4 * N ^ (4 * val A r m)) :=
    Fac.of_le (fac_update hU hd4 hN hUm) (fun i _ => hUm _) fun ω => by rw [hsz, hP N]; exact ms4_bcast_le _ _ _
  have F1 : Fac μ (ta.dim N) (fun _ _ => 1) (1 * N ^ (4 * (0 : ℝ))) := by
    simpa using fac_det (μ := μ) (d := ta.dim N) (w := fun _ => 1) (fun _ _ => by norm_num) zero_le_one
  have hid : dmom 2 ⟨ta.dim, fun N ω => n.exec N ω ([(ja, ta), (jb, tb)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(ja, ta), (jb, tb)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (ta.dim N) fun i =>
        ∑ k : Fin 7, (![fun _ _ => 1, W0 N, W0 N, fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N), fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N)] k) ω i *
        (![fun ω i => ta.vt N ω i - ta.v0 N ω i, fun ω i => tb.vt N ω i - tb.v0 N ω i,
          fun ω i => -(ta.vt N ω i - ta.v0 N ω i), fun ω i => -ta.v0 N ω i, tb.v0 N,
          fun ω i => tb.vt N ω i - tb.v0 N ω i, fun ω i => -(ta.vt N ω i - ta.v0 N ω i)] k) ω i :=
              funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    simp only [hexec, hexT, lerpExec, Ops.lerpMix_real, List.map_cons, List.map_nil, List.getD_cons_zero,
      List.getD_cons_succ, Fin.sum_univ_seven, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.cons_val, Matrix.head_cons, Matrix.tail_cons]
    ring
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) Finset.univ (a := ![_, _, _, _, _, _, _]) (b := ![_, _, _, _, _, _, _])
    (Fa := ![1 * N ^ (4 * (0 : ℝ)), Cw * N ^ (4 * val A r σ), Cw * N ^ (4 * val A r σ), C4 * N ^ (4 * val A r m),
      C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m)])
    (Fb := ![_, _, _, Ma * N ^ (4 * val A r ca.1.exp), Mb * N ^ (4 * val A r cb.1.exp), _, _]) fun k _ => by
      fin_cases k
      exacts [⟨F1, FΔa⟩, ⟨FW, FΔb⟩, ⟨FW, FΔa.neg⟩, ⟨FU, Fa.neg⟩, ⟨FU, Fb⟩, ⟨FU, FΔb⟩,
          ⟨FU, FΔa.neg⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    7 * (chanCount ca.2 * √ca.2.hi + chanCount cb.2 * √(Cw * cb.2.hi) + chanCount ca.2 * √(Cw * ca.2.hi) +
      √(C4 * Ma) + √(C4 * Mb) + chanCount cb.2 * √(C4 * cb.2.hi) + chanCount ca.2 * √(C4 * ca.2.hi)), none,
    max (max (max ca.1.N0 ca.2.N0) (max cb.1.N0 cb.2.N0)) N0,
    (n.stated ++ [ca, cb].flatMap fun c => c.1.stated ++ c.2.stated).eraseDups⟩ N
  have hCw := FW.const_nonneg hNp
  have hC4 := FU.const_nonneg hNp
  have b1 := sqrt_chan_le (h := ca.2.hi) (G := G) hN zero_le_one fun e he => (hza e he).1.le hr hN _ _ _ _
  have b2 := sqrt_chan_le (h := cb.2.hi) (G := G) hN hCw fun e he => (hzb e he).1.le hr hN _ _ _ _
  have b3 := sqrt_chan_le (h := ca.2.hi) (G := G) hN hCw fun e he => (hza e he).2.1.le hr hN _ _ _ _
  have b4 := sqrt_single_le (C' := Ma) (G := G) hN hC4 (hxa.le hr hN _ _ _ _)
  have b5 := sqrt_single_le (C' := Mb) (G := G) hN hC4 (hxb.le hr hN _ _ _ _)
  have b6 := sqrt_chan_le (h := cb.2.hi) (G := G) hN hC4 fun e he => (hzb e he).2.le hr hN _ _ _ _
  have b7 := sqrt_chan_le (h := ca.2.hi) (G := G) hN hC4 fun e he => (hza e he).2.2.le hr hN _ _ _ _
  simp only [one_mul] at b1
  simp only [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_seven, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.cons_val, Matrix.head_cons, Matrix.tail_cons, chanCount, chanList, one_mul]
  push_cast
  linarith [b1, b2, b3, b4, b5, b6, b7]

/-- **`lerp` at step t with a drawn init weight** (`Pre.lerpStep`): `lerp_step_of` with the init part from
    `lerp_kindSound` and `W0`'s declared bound (`WeightM4`). Upper only:
    `7 (n_a √hi_Δa + n_b √(Cw hi_Δb) + n_a √(Cw hi_Δa) + √(C4 M_a) + √(C4 M_b) + n_b √(C4 hi_Δb) +
    n_a √(C4 hi_Δa))`. -/
theorem lerp_step_kindSound (C : DrawConsts) (Cw N0 : ℝ) : StepKindSound "lerp" (Pre.lerpStep C Cw N0 (Ω := Ω)) :=
    by
  rintro A r hr asm S d n μ U ins od hkind
      ⟨ja, ta, jb, tb, σ, m, p, msz, P, W0, rfl, hpre, hps, hW, hP, hexec, hexT,
    hκΔ⟩
  obtain ⟨_, _, _, _, _, _, _, hd, -⟩ := id hpre
  obtain ⟨hda, hdb⟩ : ta.dim = od ∧ tb.dim = od := by simpa using hd
  exact lerp_step_of hr hkind (lerp_kindSound C A r hr asm S n.toNode μ _ _ hkind hpre) hda.symm (hdb.trans hda.symm)
    hps (fun N hN hN0 => ⟨fun i _ => (hW N hN hN0).1 i, (hW N hN hN0).2⟩) hP hexec hexT hκΔ

/-- **`lerp` at step t with a deterministic init weight** (`Pre.lerpDetStep`): `lerp_step_of` with the init part
    from `lerpDet_kindSound` and `ms4(w) ≤ sHi² N^(4σ)` (`fac_det`). Upper only, `lerp_step_kindSound`'s constant
    with `Cw = sHi²`. -/
theorem lerpDet_step_kindSound (w : ℝ → ℕ → ℝ) (sHi N0 : ℝ) :
    StepKindSound "lerp" (Pre.lerpDetStep w sHi N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨ja, ta, jb, tb, σ, m, p, msz, P, rfl, hpre, hps, hP, hexT, hκΔ⟩
  obtain ⟨_, _, σ', _, _, hd, -, hp', -, hexec, -, -, -, hsHi, hw⟩ := id hpre
  obtain ⟨hda, hdb⟩ : ta.dim = od ∧ tb.dim = od := by simpa using hd
  obtain rfl : σ = σ' := by
    rw [hps.2.1] at hp'
    cases hp'
    rfl
  have := hps.1
  refine lerp_step_of (W0 := fun N _ => w N) hr hkind (lerpDet_kindSound w sHi N0 A r hr asm S n.toNode μ _ _ hkind
    hpre) hda.symm (hdb.trans hda.symm) hps (fun N hN hN0 => ?_) hP hexec hexT hκΔ
  have hNp : 0 < N := by linarith
  rw [rpow_four_eq hNp, ← mul_pow]
  exact fac_det (fun i hi => hw N hN hN0 i (hda ▸ hi)) (mul_nonneg hsHi (Real.rpow_nonneg hNp.le _))

/-- **`shortconv` at step t** (`Pre.shortconvStep`, `K ≤ C.CK` taps): the init part from `shortconv_kindSound`; the
    change `Σ_j (W0_j Δu_j + U_j u0_j + U_j Δu_j)` (`u_j` tap `j`'s zero-padded window of the input, `ms4` at
    most the input's) is bounded by `3K Σ_j` of the terms (Cauchy–Schwarz over the `3K` terms), then
    `Σ_j √E ms4(W0_j) ≤ K √(E ms4 W0)` (over the taps); each part's scale lies in a channel of the rule
    (`SHORTCONV_WINDOW`, the init precondition's kernel size exponent 0). Upper only:
    `3 C.CK² (n √(Cw hi_Δ) + √(C4 M) + n √(C4 hi_Δ))`. -/
theorem shortconv_step_kindSound (C : ShortconvConsts) (Cw N0 : ℝ) :
    StepKindSound "shortconv" (Pre.shortconvStep C Cw N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, p, B, T, Ch, K, ix, W0, rfl, hpre, ⟨hprob, hp, hpn,
    hord, hneeds, hvt, hUs⟩, hW, hKC, hexec, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨_, _, _, kz, _, _, _, _, _, _, _, _, _, _, hd, -, hod, -, -, -, hkz, hkz0, -⟩ := id hpre
  obtain rfl : od = t.dim := hod.trans (List.cons.inj hd).1.symm
  obtain ⟨c0, f, ch, k, rfl, h0, hd0, hord0, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (shortconv_kindSound C A r hr asm S n.toNode μ _ _ hkind hpre) h0
    (StepNode.missing_init hm) hfr he
  refine ⟨by simpa using hinit, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 hord0
  rw [hκΔ] at hk
  obtain ⟨M, hM, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hdx, hdz⟩ := shortconv_dom (A := A) (r := r) hkind hkz hkz0.ge hdc
  have hlo : (if n.twoSided d [c0] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hasm0 : ∀ s ∈ c0.1.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  have hasmΔ : ∀ s ∈ c0.2.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_right _ _) s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨hNx, hNΔ⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm⟩ := hUs N hN hNW
  obtain ⟨hWm, hWi, hWb⟩ := hW N hN hNW
  have hNp : 0 < N := by linarith
  have Fx := fac_init h0 hasm0 hM hN hNx
  have FΔ := fac_change hd0 hord0 hasmΔ
      (fun i hi => ⟨hvt _ (List.mem_singleton_self _) N i hi, Fx.1 i hi⟩) hN hNΔ
  have FU := fac_update hU hd4 hN hUm
  rw [hsz] at FU
  set win : (Ω → ℕ → ℝ) → ℕ → Ω → ℕ → ℝ := fun x l ω i => if h : i < t.dim N then
    shortconvWindow ix N (x ω) ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 l else 0
  set tap : (Ω → ℕ → ℝ) → ℕ → Ω → ℕ → ℝ := fun w l ω i => if h : i < t.dim N then
    w ω (((ix N).symm ⟨i, h⟩).2 * K N + l) else 0
  -- a window keeps its input's bound; a tap's factor is bounded by its own `ms4`, the taps' sum by `K ms4`
  have Fwin : ∀ {x : Ω → ℕ → ℝ} {F : ℝ}, Fac μ (t.dim N) x F → ∀ l, Fac μ (t.dim N) (win x l) F :=
      fun hx l =>
    Fac.of_le hx (fun i hi => by
      simp only [win, hi, dite_true, shortconvWindow]
      split_ifs
      · exact hx.1 _ (Fin.is_lt _)
      · exact aestronglyMeasurable_const) fun ω => ms4_window_le _ _ _ _
  have Ftap : ∀ (w : Ω → ℕ → ℝ) (F : ℝ), Fac μ (Ch N * K N) w F →
      (∀ l, AEStronglyMeasurable (fun ω => w ω l) μ) →
      (∀ l ∈ Finset.range (K N), Fac μ (t.dim N) (tap w l) (∫ ω, ms4 (t.dim N) (tap w l ω) ∂μ)) ∧
        ∑ l ∈ Finset.range (K N), ∫ ω, ms4 (t.dim N) (tap w l ω) ∂μ ≤ K N * F := fun w F hw hm => by
    have hsum : ∀ ω, ∑ l ∈ Finset.range (K N), ms4 (t.dim N) (tap w l ω) ≤ K N * ms4 (Ch N * K N) (w ω) :=
      fun ω => sum_ms4_taps_ix ix N _ _
    have hKI : Integrable (fun ω => K N * ms4 (Ch N * K N) (w ω)) μ := hw.2.1.const_mul _
    have htm : ∀ l, ∀ i < t.dim N, AEStronglyMeasurable (fun ω => tap w l ω i) μ := fun l i hi => by
      simpa only [tap, hi, dite_true] using hm _
    have hI : ∀ l ∈ Finset.range (K N), Integrable (fun ω => ms4 (t.dim N) (tap w l ω)) μ := fun l hl =>
      hKI.mono' (aesm_sum_div fun i hi => (htm l i hi).pow 4) (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms4_nonneg _ _)]
        exact (Finset.single_le_sum (f := fun l => ms4 (t.dim N) (tap w l ω)) (fun l _ => ms4_nonneg _ _) hl).trans
          (hsum ω))
    refine ⟨fun l hl => ⟨htm l, hI l hl, le_rfl⟩, ?_⟩
    rw [← integral_finsetSum _ hI]
    refine (integral_mono (integrable_finsetSum _ hI) hKI hsum).trans ?_
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left hw.2.2 (Nat.cast_nonneg _)
  obtain ⟨FWt, hWs⟩ := Ftap (W0 N) _ ⟨fun i _ => hWm i, hWi, hWb⟩ hWm
  obtain ⟨FUt, hUs⟩ := Ftap (U.val p N) _ FU hUm
  set Δ : Ω → ℕ → ℝ := fun ω i => t.vt N ω i - t.v0 N ω i
  have hid : dmom 2 ⟨t.dim, fun N ω => n.exec N ω ([(j, t)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(j, t)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (t.dim N) fun i =>
        ∑ k ∈ (Finset.univ : Finset (Fin 3)) ×ˢ Finset.range (K N),
          (![tap (W0 N), tap (U.val p N), tap (U.val p N)] k.1 k.2) ω i *
            (![win Δ, win (t.v0 N), win Δ] k.1 k.2) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    by_cases hi : i < t.dim N
    · simp only [hexec, hexT, shortconvWindowExec_apply, rows, List.map_cons, List.map_nil, List.headD_cons, hi,
        dite_true, Finset.sum_product, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, win, tap, Δ, ← Finset.sum_add_distrib]
      rw [Fin.sum_univ_eq_sum_range (fun l => (W0 N ω (↑((ix N).symm ⟨i, hi⟩).2 * K N + l) +
          U.val p N ω (↑((ix N).symm ⟨i, hi⟩).2 * K N + l)) * shortconvWindow ix N (t.vt N ω)
              ((ix N).symm ⟨i, hi⟩).1
            ((ix N).symm ⟨i, hi⟩).2 l),
        Fin.sum_univ_eq_sum_range (fun l => W0 N ω (↑((ix N).symm ⟨i, hi⟩).2 * K N + l) *
          shortconvWindow ix N (t.v0 N ω) ((ix N).symm ⟨i, hi⟩).1 ((ix N).symm ⟨i, hi⟩).2 l),
        ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [shortconvWindow]
      split_ifs <;> ring
    · simp only [hexec, hexT, shortconvWindowExec_apply, hi, dite_false, sub_self]
      refine (Finset.sum_eq_zero fun k _ => ?_).symm
      obtain ⟨q, l⟩ := k
      fin_cases q <;> simp [win, tap, hi]
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) ((Finset.univ : Finset (Fin 3)) ×ˢ Finset.range (K N))
    (a := fun k => ![tap (W0 N), tap (U.val p N), tap (U.val p N)] k.1 k.2)
    (b := fun k => ![win Δ, win (t.v0 N), win Δ] k.1 k.2)
    (Fa := fun k => ![fun l => ∫ ω, ms4 (t.dim N) (tap (W0 N) l ω) ∂μ,
      fun l => ∫ ω, ms4 (t.dim N) (tap (U.val p N) l ω) ∂μ, fun l =>
          ∫ ω, ms4 (t.dim N) (tap (U.val p N) l ω) ∂μ]
        k.1 k.2)
    (Fb := fun k => ![c0.2.hi * ((chanList c0.2).map fun e => N ^ (4 * val A r e)).sum,
      M * N ^ (4 * val A r c0.1.exp), c0.2.hi * ((chanList c0.2).map fun e => N ^ (4 * val A r e)).sum] k.1)
    fun k hk => by
      obtain ⟨q, l⟩ := k
      have hl := (Finset.mem_product.mp hk).2
      fin_cases q
      exacts [⟨FWt l hl, Fwin FΔ l⟩, ⟨FUt l hl, Fwin Fx l⟩, ⟨FUt l hl, Fwin FΔ l⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    3 * C.CK ^ 2 * (chanCount c0.2 * √(Cw * c0.2.hi) + √(C4 * M) + chanCount c0.2 * √(C4 * c0.2.hi)), none,
    max (max c0.1.N0 c0.2.N0) N0, (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ N
  have hC4 := FU.const_nonneg hNp
  have hCw := Fac.const_nonneg ⟨fun i _ => hWm i, hWi, hWb⟩ hNp
  have b1 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hCw fun e he => (hdz e he).1.le hr hN _ _ _ _
  have b2 := sqrt_single_le (C' := M) (G := G) hN hC4 (hdx.le hr hN _ _ _ _)
  have b3 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hC4 fun e he => (hdz e he).2.le hr hN _ _ _ _
  have sW := sum_sqrt_le (fun l => integral_nonneg fun ω => ms4_nonneg _ _) hWs
  have sU := sum_sqrt_le (fun l => integral_nonneg fun ω => ms4_nonneg _ _) hUs
  simp only [Finset.card_product, Finset.card_univ, Fintype.card_fin, Finset.card_range, Finset.sum_product,
    Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons, ← Finset.sum_mul]
  have hK : (0 : ℝ) ≤ K N := Nat.cast_nonneg _
  have hG : 0 ≤ G := chanSum_nonneg _ hNp.le
  have hKK : (K N : ℝ) * K N ≤ C.CK ^ 2 := by nlinarith [hKC N]
  have e1 := mul_le_mul_of_nonneg_right sW (Real.sqrt_nonneg (c0.2.hi * ((chanList c0.2).map fun e =>
    N ^ (4 * val A r e)).sum))
  have e2 := mul_le_mul_of_nonneg_right sU (Real.sqrt_nonneg (M * N ^ (4 * val A r c0.1.exp)))
  have e3 := mul_le_mul_of_nonneg_right sU (Real.sqrt_nonneg (c0.2.hi * ((chanList c0.2).map fun e =>
    N ^ (4 * val A r e)).sum))
  simp only [chanCount, chanList] at b1 b3 e1 e3 ⊢
  push_cast
  have hX : 0 ≤ ((List.filterMap id [c0.2.chans.1, c0.2.chans.2.1, c0.2.chans.2.2.1, c0.2.chans.2.2.2]).length *
      √(Cw * c0.2.hi) + √(C4 * M) + (List.filterMap id [c0.2.chans.1, c0.2.chans.2.1, c0.2.chans.2.2.1,
        c0.2.chans.2.2.2]).length * √(C4 * c0.2.hi)) * G := by positivity
  have f1 := mul_le_mul_of_nonneg_left b1 hK
  have f2 := mul_le_mul_of_nonneg_left b2 hK
  have f3 := mul_le_mul_of_nonneg_left b3 hK
  nlinarith [f1, f2, f3, e1, e2, e3, mul_le_mul_of_nonneg_right hKK hX]

end kinds

end TensorEngine.AbsInt
