/- Local soundness of `softmax` at init under `Pre.softmaxFixed`: every executed row (unmasked or causal) is a
   probability vector for every draw and any scores, so its squares sum to within [1/K, 1] (Cauchy–Schwarz, p ≤ 1)
   and ms(P) ∈ [1/K², 1/K]; with K ∈ [cK, CK] (keys of value 0, the rule's exponent −keys of value 0) the
   certificate is two-sided. The output's rows are carried as its law (`Law.rows`). -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Softmax
import TensorEngine.OpsReal.SinkhornFacts
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.RuleCheck.RuleRun
import TensorEngine.Proofs.SoftmaxMeasurable

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- `softmax`'s forward exponent: `−keys` (claims.SOFTMAX_UNIFORM_INIT). -/
theorem softmax_rule_val {op : OpInfo} (hk : op.kind = "softmax") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {kx x e : Exp} (hkx : op.keys = some kx)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) : val A r e = -val A r kx := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨_, s1, -, h2⟩ := eval_seq_run hrun
  obtain ⟨vals, s3, h4, h5⟩ := eval_claim_run h2
  obtain ⟨ks, s4, vs, h6, h7, rfl⟩ := evalArgs_cons h4
  obtain rfl := evalArgs_nil h7
  obtain rfl := eval_pure_run (fun s => by simp [eval, Env.attr, Gen.softmaxVisible, hkx]; rfl) h6
  simp [claimTerms, combinations, Claim.exponent, Claim.termValue, Claims.SOFTMAX_UNIFORM_INIT,
    StateT.run] at h5
  norm_num at h5
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h5)
  simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
  subst hm
  simp

omit [MeasurableSpace Ω] in
/-- A row softmax entry is measurable in its logits (any σ-algebra). -/
theorem measurable_softmaxRow {m : MeasurableSpace Ω} {n : ℕ} {x : Ω → Fin n → ℝ} (hx : Measurable[m] x)
    (j : Fin n) : Measurable[m] fun ω => Ops.softmaxRow (x ω) j := by
  have hmax := Ops.measurable_maxFin hx
  simp only [Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real]
  exact (((measurable_pi_apply j).comp hx).sub hmax).exp.div
    (Finset.measurable_sum _ fun k _ => (((measurable_pi_apply k).comp hx).sub hmax).exp)

omit [MeasurableSpace Ω] in
/-- An executed softmax row entry is measurable in its logits (any σ-algebra, either mask). -/
theorem measurable_softmaxRowOf {m : MeasurableSpace Ω} {K : ℕ} {x : Ω → Fin K → ℝ} (hx : Measurable[m] x)
    (o : Option (Fin K)) (j : Fin K) : Measurable[m] fun ω => softmaxRowOf o (x ω) j := by
  cases o with
  | none => exact measurable_softmaxRow hx j
  | some q => exact @measurable_causalSoftmaxRow Ω m K q x (fun k => (measurable_pi_apply k).comp hx) j

/-- An executed softmax row over `K ≥ 1` keys is a probability vector (either mask, any scores). -/
theorem softmaxRowOf_prob {K : ℕ} (hK : 0 < K) (o : Option (Fin K)) (s : Fin K → ℝ) :
    (∀ k, 0 ≤ softmaxRowOf o s k) ∧ ∑ k, softmaxRowOf o s k = 1 := by
  cases o with
  | none => exact Ops.softmaxRow_prob hK s
  | some q => exact ⟨causalSoftmaxRow_nonneg q s, Ops.causalSoftmaxRow_sum q s⟩

/-- A probability vector over `K` entries: its squares sum to within `[1/K, 1]`, its fourth powers to at most its
    squares'. -/
theorem prob_sq_bounds {K : ℕ} {p : Fin K → ℝ} (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) :
    1 / (K : ℝ) ≤ ∑ k, p k ^ 2 ∧ ∑ k, p k ^ 2 ≤ 1 ∧ ∑ k, p k ^ 4 ≤ ∑ k, p k ^ 2 := by
  have hle : ∀ k, p k ≤ 1 := fun k => (Finset.single_le_sum (fun j _ => h0 j) (Finset.mem_univ k)).trans h1.le
  have hK : (0 : ℝ) < K := by
    rcases Nat.eq_zero_or_pos K with h | h
    · subst h
      simp at h1
    · exact Nat.cast_pos.mpr h
  have hcs := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := p)
  rw [h1, Finset.card_univ, Fintype.card_fin] at hcs
  refine ⟨by rw [div_le_iff₀ hK]; linarith, ?_, Finset.sum_le_sum fun k _ => ?_⟩
  · calc ∑ k, p k ^ 2 ≤ ∑ k, p k := Finset.sum_le_sum fun k _ => by nlinarith [h0 k, hle k]
      _ = 1 := h1
  · nlinarith [h0 k, hle k, sq_nonneg (p k), mul_le_mul_of_nonneg_left (hle k) (h0 k)]

section exec

variable {R K d : ℝ → ℕ} {ix : ∀ N, Fin (R N) × Fin (K N) ≃ Fin (d N)}
    {q : ∀ N, Fin (R N) → Option (Fin (K N))}

omit [MeasurableSpace Ω] in
/-- The executed softmax at entry `ix (ρ, k)`: entry `k` of row `ρ`'s softmax. -/
theorem softmaxExec_ix {N : ℝ} (ω : Ω) (xs : List (ℕ → ℝ)) (ρ : Fin (R N)) (k : Fin (K N)) :
    softmaxExec R K d ix q N ω xs (ix N (ρ, k)) =
      softmaxRowOf (q N ρ) (fun k' => xs.getD 0 0 (ix N (ρ, k'))) k := by
  simp [softmaxExec]

/-- A sum over the entries, row by row. -/
theorem sum_range_rows (N : ℝ) (g : ℕ → ℝ) :
    ∑ l ∈ Finset.range (d N), g l = ∑ ρ : Fin (R N), ∑ k : Fin (K N), g (ix N (ρ, k)) := by
  rw [Finset.sum_range, ← (ix N).sum_comp (fun l : Fin (d N) => g l), Fintype.sum_prod_type]

omit [MeasurableSpace Ω] in
/-- Over `R N ≥ 1` rows of `K N ≥ 1` keys the executed softmax has `ms ∈ [1/K², 1/K]` and `ms4 ≤ ms`, every
    draw and any scores. -/
theorem softmaxExec_ms {N : ℝ} (hR : 0 < R N) (hK : 0 < K N) (ω : Ω) (xs : List (ℕ → ℝ)) :
    1 / (K N : ℝ) ^ 2 ≤ ms (d N) (softmaxExec R K d ix q N ω xs) ∧
      ms (d N) (softmaxExec R K d ix q N ω xs) ≤ 1 / K N ∧
      ms4 (d N) (softmaxExec R K d ix q N ω xs) ≤ ms (d N) (softmaxExec R K d ix q N ω xs) := by
  set P := softmaxExec R K d ix q N ω xs
  have hb : ∀ ρ : Fin (R N), 1 / (K N : ℝ) ≤ ∑ k : Fin (K N), P (ix N (ρ, k)) ^ 2 ∧
      ∑ k : Fin (K N), P (ix N (ρ, k)) ^ 2 ≤ 1 ∧
      ∑ k : Fin (K N), P (ix N (ρ, k)) ^ 4 ≤ ∑ k : Fin (K N), P (ix N (ρ, k)) ^ 2 := fun ρ => by
    simp only [P, softmaxExec_ix]
    exact prob_sq_bounds (softmaxRowOf_prob hK _ _).1 (softmaxRowOf_prob hK _ _).2
  have hd : (d N : ℝ) = R N * K N := by
    have := Fintype.card_congr (ix N)
    simp only [Fintype.card_prod, Fintype.card_fin] at this
    rw [← this]
    push_cast
    ring
  have hRp : (0 : ℝ) < R N := Nat.cast_pos.mpr hR
  have hKp : (0 : ℝ) < K N := Nat.cast_pos.mpr hK
  unfold ms ms4
  rw [sum_range_rows (ix := ix) N fun l => P l ^ 2, sum_range_rows (ix := ix) N fun l => P l ^ 4, hd]
  refine ⟨?_, ?_, div_le_div_of_nonneg_right (Finset.sum_le_sum fun ρ _ => (hb ρ).2.2) (by positivity)⟩
  · rw [le_div_iff₀ (by positivity)]
    calc 1 / (K N : ℝ) ^ 2 * (R N * K N) = ∑ _ρ : Fin (R N), 1 / (K N : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp
      _ ≤ _ := Finset.sum_le_sum fun ρ _ => (hb ρ).1
  · rw [div_le_iff₀ (by positivity)]
    calc ∑ ρ : Fin (R N), ∑ k : Fin (K N), P (ix N (ρ, k)) ^ 2 ≤ ∑ _ρ : Fin (R N), (1 : ℝ) :=
          Finset.sum_le_sum fun ρ _ => (hb ρ).2.1
      _ = 1 / K N * (R N * K N) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp

omit [MeasurableSpace Ω] in
/-- The executed softmax's rows in the layout `ixLayout`: within the entries, nonnegative, each summing to 1. -/
theorem softmaxExec_rows {N : ℝ} (hK : 0 < K N) (ω : Ω) (xs : List (ℕ → ℝ)) {ρ : ℕ} (hρ : ρ < R N) :
    (∀ k < K N, (ixLayout R K d ix).pos N ρ k < d N ∧
      0 ≤ softmaxExec R K d ix q N ω xs ((ixLayout R K d ix).pos N ρ k)) ∧
      ∑ k ∈ Finset.range (K N), softmaxExec R K d ix q N ω xs ((ixLayout R K d ix).pos N ρ k) = 1 := by
  have hpos : ∀ k (hk : k < K N), (ixLayout R K d ix).pos N ρ k = ix N (⟨ρ, hρ⟩, ⟨k, hk⟩) := fun k hk => by
    simp [ixLayout, hρ, hk]
  obtain ⟨h0, h1⟩ := softmaxRowOf_prob hK (q N ⟨ρ, hρ⟩) fun k' => xs.getD 0 0 (ix N (⟨ρ, hρ⟩, k'))
  refine ⟨fun k hk => ⟨by rw [hpos k hk]; exact Fin.is_lt _, by rw [hpos k hk, softmaxExec_ix]; exact h0 _⟩, ?_⟩
  rw [Finset.sum_range]
  simp only [fun k : Fin (K N) => hpos k k.2, softmaxExec_ix]
  exact h1

omit [MeasurableSpace Ω] in
theorem measurable_softmaxExec {m : MeasurableSpace Ω} {N : ℝ} {x : Ω → ℕ → ℝ}
    (hx : Measurable[m] fun ω (l : Fin (d N)) => x ω l) :
    Measurable[m] fun ω (l : Fin (d N)) => softmaxExec R K d ix q N ω [x ω] l := by
  refine measurable_pi_iff.mpr fun l => ?_
  simp only [softmaxExec, l.2, dite_true, Fin.eta, List.getD_cons_zero]
  exact measurable_softmaxRowOf (measurable_pi_iff.mpr fun k => (measurable_pi_apply (ix N (((ix N).symm l).1,
      k))).comp hx)
    _ _

end exec

/-- **`softmax` over keys of scale `N^0` is sound at init** (`Pre.softmaxFixed cK CK`): at the rule's exponent
    (claims.SOFTMAX_UNIFORM_INIT, `−keys`, of value 0), two-sided with hi = 1/cK and lo = 1/CK² (every draw, any
    scores, either mask); law: entry fourth moment 1/cK and the rows of the layout; sources the scores'. -/
theorem softmax_kindSound (cK CK : ℝ) : KindSound "softmax" (Pre.softmaxFixed (Ω := Ω) cK CK) := by
  intro A r hr asm S nd μ ins od hk
      ⟨_, z, R, K, ix, q, kx, hd, hv, hng, hkx, hkx0, hcK, hRK, hμ, hexec, hκ, hlaw⟩
    cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hv0 : val A r e = 0 := by rw [softmax_rule_val hk hng hkx he, hkx0, neg_zero]
  simp only [hv, hexec, List.map_cons, List.map_nil]
  have hasm0 : (∀ t ∈ (Cert.of e (nd.κ [c0]) (nd.stated ++ c0.stated).eraseDups (nd.law [c0])
      (nd.deps [c0])).stated,
      asm t) → ∀ t ∈ c0.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  have hK : ∀ N : ℝ, 1 ≤ N → 0 < K N := fun N hN => Nat.cast_pos.mp (hcK.trans_le (hRK N hN).2.1)
  have hle := fun N (hN : 1 ≤ N) ω => softmaxExec_ms (ix := ix) (q := q) (hRK N hN).1 (hK N hN) ω [z N ω]
  have hup : ∀ N : ℝ, 1 ≤ N → ∀ ω, ms (od N) (softmaxExec R K od ix q N ω [z N ω]) ≤ 1 / cK :=
      fun N hN ω =>
    (hle N hN ω).2.1.trans (one_div_le_one_div_of_le hcK (hRK N hN).2.1)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨-, -, hm⟩ := h0.2 (hasm0 hasm)
    have hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (od N) (softmaxExec R K od ix q N ω [z N ω])) μ :=
      fun N hN => (integrable_const (1 / cK)).mono'
        (measurable_ms (measurable_softmaxExec (hm N hN))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact hup N hN ω)
    refine ⟨fun N hN _ => hint N hN, ?_⟩
    simp only [Holds, Cert.of, hκ, softmaxκ, hv0, mul_zero, Real.rpow_zero]
    have hCK : 0 < CK := hcK.trans_le ((hRK 1 le_rfl).2.1.trans (hRK 1 le_rfl).2.2)
    refine ⟨fun l hl => ?_, fun N hN _ => ⟨?_, fun l hl => ?_⟩⟩
    · cases hl
      positivity
    · dsimp only
      rw [mul_one]
      calc ems μ od (fun N ω => softmaxExec R K od ix q N ω [z N ω]) N ≤ ∫ _ω, 1 / cK ∂μ :=
          integral_mono (hint N hN) (integrable_const _) (hup N hN)
        _ = 1 / cK := by simp
    · cases hl
      dsimp only
      rw [mul_one]
      have hKp : (0 : ℝ) < K N := Nat.cast_pos.mpr (hK N hN)
      calc 1 / CK ^ 2 = ∫ _ω, 1 / CK ^ 2 ∂μ := by simp
        _ ≤ _ := integral_mono (integrable_const _) (hint N hN) fun ω =>
          (one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ hKp.le (hRK N hN).2.2 2)).trans
            (hle N hN ω).1
  · obtain ⟨-, dd, hm⟩ := h0.2 (hasm0 hasm)
    refine ⟨⟨fun M hM N hN _ => ?_, fun T hT => by simp [Cert.of, hlaw] at hT, fun w hw N hN _ ω ρ hρ => ?_⟩,
      nd.facts_of_outMeas (outMeas_one fun N _ hx => measurable_softmaxExec hx) (.cons ⟨dd, hm⟩ .nil)⟩
    · simp only [Cert.of, hlaw, Option.some.injEq] at hM
      subst hM
      have h4 : ∀ ω, ms4 (od N) (softmaxExec R K od ix q N ω [z N ω]) ≤ 1 / cK := fun ω =>
        (hle N hN ω).2.2.trans (hup N hN ω)
      refine ⟨(integrable_const (1 / cK)).mono'
        (measurable_ms4 (measurable_softmaxExec (hm N hN))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms4_nonneg _ _)]; exact h4 ω), ?_⟩
      simp only [Cert.of, hv0, mul_zero, Real.rpow_zero, mul_one]
      calc ∫ ω, ms4 (od N) (softmaxExec R K od ix q N ω [z N ω]) ∂μ ≤ ∫ _ω, 1 / cK ∂μ :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => ms4_nonneg _ _) (integrable_const _)
              (Filter.Eventually.of_forall h4)
        _ = 1 / cK := by simp
    · simp only [Cert.of, hlaw, Option.some.injEq] at hw
      subst hw
      exact softmaxExec_rows (hK N hN) ω _ hρ

end TensorEngine.AbsInt
