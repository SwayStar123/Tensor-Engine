/- Local soundness of `sinkhorn` at init under `Pre.sinkhornFixed`: the executed entries lie in (0, 1]
   (`sinkhorn_exec_defect`); when `2 eps (n + eps) ≤ 1` every column sum of the executed `Ops.sinkhorn` is ≥ 1/2 (its
   last step normalises columns, and every column sum before it is ≥ eps), so each matrix's squares sum to ≥ 1/4
   (Cauchy–Schwarz per column) and ms(P) ≥ 1/(4 n²) for every draw and any logits. -/
import TensorEngine.AbsInt.Kinds.Mix
import TensorEngine.AbsInt.Pre.Sinkhorn
import TensorEngine.Proofs.StreamMix

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- `sinkhorn`'s forward exponent: `−rows` (claims.SINKHORN_EXECUTED, present terms). -/
theorem sinkhorn_rule_val {op : OpInfo} (hk : op.kind = "sinkhorn") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {s x e : Exp} (hs : op.rows = some s)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) : val A r e = -val A r s := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨_, s1, -, h2⟩ := eval_seq_run hrun
  obtain ⟨vals, s3, h4, h5⟩ := eval_claim_run h2
  obtain ⟨ks, s4, vs, h6, h7, rfl⟩ := evalArgs_cons h4
  obtain rfl := evalArgs_nil h7
  obtain rfl := eval_pure_run (fun s => by simp [eval, Env.var, need, hs]; rfl) h6
  simp [claimTerms, combinations, Claim.present, Claim.exponent, Claim.termValue, Claims.SINKHORN_EXECUTED,
    StateT.run] at h5
  norm_num at h5
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h5)
  simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
  subst hm
  simp

section sinkhorn

variable {n iters : ℕ} {eps : ℝ}

/-- Every executed Sinkhorn entry lies in (0, 1] (`sinkhorn_exec_defect`: positive, column sums at most 1). -/
theorem sinkhorn_entry_mem (heps : 0 ≤ eps) (Z : Fin n → Fin n → ℝ) (i j : Fin n) :
    0 < Ops.sinkhorn iters eps Z i j ∧ Ops.sinkhorn iters eps Z i j ≤ 1 := by
  obtain ⟨hpos, hcol, -⟩ := sinkhorn_exec_defect eps heps iters Z
  refine ⟨hpos i j, (Finset.single_le_sum (fun k _ => (hpos k j).le) (Finset.mem_univ i)).trans
    ((hcol j).trans ?_)⟩
  have : 0 ≤ eps / (n * (1 + n * eps) + eps) := div_nonneg heps (by positivity)
  linarith

/-- A column step of a positive matrix whose column sums are ≥ eps: column sums `S_j / (S_j + eps)` in `[1/2, 1]`. -/
theorem cols_colsum (heps : 0 ≤ eps) {y : Fin n → Fin n → ℝ} (hy : ∀ i j, 0 < y i j)
    (hS : ∀ j, eps ≤ ∑ k, y k j) (j : Fin n) :
    1 / 2 ≤ ∑ i, Ops.sinkhornCols eps y i j ∧ ∑ i, Ops.sinkhornCols eps y i j ≤ 1 := by
  have hs : 0 < ∑ k, y k j := Finset.sum_pos (fun k _ => hy k j) ⟨j, Finset.mem_univ j⟩
  simp only [Ops.sinkhornCols_apply]
  rw [← Finset.sum_div, le_div_iff₀ (by linarith), div_le_one (by linarith)]
  constructor <;> linarith [hS j]

/-- A row step of a positive matrix whose column sums lie in `[1/2, 1]` (so row sums ≤ n): column sums
    ≥ 1/(2 (n + eps)). -/
theorem rows_colsum (heps : 0 ≤ eps) {x : Fin n → Fin n → ℝ} (hx : ∀ i j, 0 < x i j)
    (hc : ∀ j, 1 / 2 ≤ ∑ i, x i j ∧ ∑ i, x i j ≤ 1) (j : Fin n) :
    1 / (2 * (n + eps)) ≤ ∑ i, Ops.sinkhornRows eps x i j := by
  have hn : (0 : ℝ) < n + eps := add_pos_of_pos_of_nonneg (by exact_mod_cast j.pos) heps
  have hR : ∀ i, ∑ k, x i k + eps ≤ n + eps := fun i => by
    have : ∑ k, x i k ≤ n :=
      calc ∑ k, x i k ≤ ∑ k, ∑ l, x l k := Finset.sum_le_sum fun k _ =>
            Finset.single_le_sum (fun l _ => (hx l k).le) (Finset.mem_univ i)
        _ ≤ ∑ _k : Fin n, (1 : ℝ) := Finset.sum_le_sum fun k _ => (hc k).2
        _ = n := by simp
    linarith
  calc 1 / (2 * (n + eps)) = 1 / 2 / (n + eps) := by rw [div_div]
    _ ≤ (∑ i, x i j) / (n + eps) := div_le_div_of_nonneg_right (hc j).1 hn.le
    _ ≤ ∑ i, Ops.sinkhornRows eps x i j := by
        rw [Finset.sum_div]
        refine Finset.sum_le_sum fun i _ => ?_
        rw [Ops.sinkhornRows_apply]
        exact div_le_div_of_nonneg_left (hx i j).le
          (by linarith [Finset.sum_pos (fun k _ => hx i k) ⟨j, Finset.mem_univ j⟩]) (hR i)

/-- With `2 eps (n + eps) ≤ 1`, every iterate is a column step of a positive matrix whose column sums are ≥ eps. -/
theorem rounds_cols_ge (heps : 0 ≤ eps) (hsmall : 2 * eps * (n + eps) ≤ 1) (t : ℕ) :
    ∀ y : Fin n → Fin n → ℝ, (∀ i j, 0 < y i j) → (∀ j, eps ≤ ∑ k, y k j) →
      ∃ y' : Fin n → Fin n → ℝ, (∀ i j, 0 < y' i j) ∧ (∀ j, eps ≤ ∑ k, y' k j) ∧
        Ops.sinkhornRounds eps t (Ops.sinkhornCols eps y) = Ops.sinkhornCols eps y' := by
  induction t with
  | zero => exact fun y hy hS => ⟨y, hy, hS, rfl⟩
  | succ t ih =>
    intro y hy hS
    have hx : ∀ i j, 0 < Ops.sinkhornCols eps y i j := fun i j => by
      rw [Ops.sinkhornCols_apply]
      exact div_pos (hy i j) (by linarith [Finset.sum_pos (fun k _ => hy k j) ⟨j, Finset.mem_univ j⟩])
    refine ih _ (rows_step eps heps _ hx).1 fun j => le_trans ?_ (rows_colsum heps hx (cols_colsum heps hy hS) j)
    have hn : (0 : ℝ) < n + eps := add_pos_of_pos_of_nonneg (by exact_mod_cast j.pos) heps
    rw [le_div_iff₀ (by positivity)]
    linarith

/-- With `2 eps (n + eps) ≤ 1` every column of the executed Sinkhorn sums to at least 1/2 (any logits). -/
theorem sinkhorn_colsum_half (heps : 0 ≤ eps) (hsmall : 2 * eps * (n + eps) ≤ 1) (Z : Fin n → Fin n → ℝ)
    (j : Fin n) : 1 / 2 ≤ ∑ i, Ops.sinkhorn iters eps Z i j := by
  obtain ⟨hpos, -⟩ := softmax_start eps heps Z
  have hS : ∀ j, eps ≤ ∑ k, Ops.sinkhornSoftmax eps Z k j := fun j =>
    (le_add_of_nonneg_left ((softmaxRow_prob j.pos (Z j)).1 j)).trans
      (Finset.single_le_sum (fun k _ => (hpos k j).le) (Finset.mem_univ j))
  obtain ⟨y, hy, hyS, heq⟩ := rounds_cols_ge heps hsmall (iters - 1) _ hpos hS
  simp only [Ops.sinkhorn, heq]
  exact (cols_colsum heps hy hyS j).1

/-- With `2 eps (n + eps) ≤ 1` the executed Sinkhorn's squares sum to at least 1/4 (Cauchy–Schwarz per column). -/
theorem sinkhorn_sum_sq (hn : 1 ≤ n) (heps : 0 ≤ eps) (hsmall : 2 * eps * (n + eps) ≤ 1) (Z : Fin n → Fin n → ℝ) :
    1 / 4 ≤ ∑ i, ∑ j, Ops.sinkhorn iters eps Z i j ^ 2 := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hcol : ∀ j, 1 / (4 * n) ≤ ∑ i, Ops.sinkhorn iters eps Z i j ^ 2 := fun j => by
    have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun i => Ops.sinkhorn iters eps Z i j)
    rw [Finset.card_univ, Fintype.card_fin] at h
    have h2 := sinkhorn_colsum_half (iters := iters) heps hsmall Z j
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  rw [Finset.sum_comm]
  calc 1 / 4 = ∑ _j : Fin n, 1 / (4 * (n : ℝ)) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
    _ ≤ _ := Finset.sum_le_sum fun j _ => hcol j

variable {d B : ℝ → ℕ} {ix : ∀ N, Fin (B N) × Fin n × Fin n ≃ Fin (d N)}

omit [MeasurableSpace Ω] in
/-- The executed batch at entry `ix (b, i, j)`: the Sinkhorn of matrix `b`. -/
theorem sinkhornExec_ix {N : ℝ} (ω : Ω) (x : ℕ → ℝ) (t : Fin (B N) × Fin n × Fin n) :
    sinkhornExec n iters eps d B ix N ω [x] (ix N t) =
      Ops.sinkhorn iters eps (fun i j => x (ix N (t.1, i, j))) t.2.1 t.2.2 := by
  simp [sinkhornExec]

/-- A sum over the batch's entries, matrix by matrix. -/
theorem sum_range_ix (N : ℝ) (g : ℕ → ℝ) :
    ∑ l ∈ Finset.range (d N), g l = ∑ b : Fin (B N), ∑ i : Fin n, ∑ j : Fin n, g (ix N (b, i, j)) := by
  rw [Finset.sum_range, ← (ix N).sum_comp (fun l : Fin (d N) => g l), Fintype.sum_prod_type,
    Finset.sum_congr rfl fun b _ => Fintype.sum_prod_type _]

omit [MeasurableSpace Ω] in
/-- The executed batch's entries lie in (0, 1]: its mean square and entry fourth moment are at most 1. -/
theorem sinkhornExec_ms_le (heps : 0 ≤ eps) (N : ℝ) (ω : Ω) (x : ℕ → ℝ) :
    ms (d N) (sinkhornExec n iters eps d B ix N ω [x]) ≤ 1 ∧
      ms4 (d N) (sinkhornExec n iters eps d B ix N ω [x]) ≤ 1 := by
  have hP : ∀ l ∈ Finset.range (d N), 0 ≤ sinkhornExec n iters eps d B ix N ω [x] l ∧
      sinkhornExec n iters eps d B ix N ω [x] l ≤ 1 := fun l hl => by
    have hl' := Finset.mem_range.mp hl
    obtain ⟨h0, h1⟩ := sinkhorn_entry_mem (iters := iters) heps (fun i j => x (ix N (((ix N).symm ⟨l, hl'⟩).1, i, j)))
      ((ix N).symm ⟨l, hl'⟩).2.1 ((ix N).symm ⟨l, hl'⟩).2.2
    simp only [sinkhornExec, hl', dite_true]
    exact ⟨h0.le, h1⟩
  have hc : ∀ k : ℕ, (∑ l ∈ Finset.range (d N), sinkhornExec n iters eps d B ix N ω [x] l ^ k) / d N ≤ 1 :=
    fun k => by
      rcases Nat.eq_zero_or_pos (d N) with h0 | h0
      · simp [h0]
      rw [div_le_one (Nat.cast_pos.mpr h0)]
      calc ∑ l ∈ Finset.range (d N), sinkhornExec n iters eps d B ix N ω [x] l ^ k
          ≤ ∑ _l ∈ Finset.range (d N), (1 : ℝ) := Finset.sum_le_sum fun l hl => pow_le_one₀ (hP l hl).1 (hP l hl).2
        _ = d N := by simp
  exact ⟨hc 2, hc 4⟩

omit [MeasurableSpace Ω] in
/-- With `2 eps (n + eps) ≤ 1` the executed batch has `ms(P) ≥ 1/(4 n²)`, every draw and any logits. -/
theorem sinkhornExec_ms_lower (hn : 1 ≤ n) (heps : 0 ≤ eps) (hsmall : 2 * eps * (n + eps) ≤ 1) {N : ℝ}
    (hB : 0 < B N) (ω : Ω) (x : ℕ → ℝ) : 1 / (4 * n ^ 2) ≤ ms (d N) (sinkhornExec n iters eps d B ix N ω [x]) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hd : (d N : ℝ) = B N * (n * n) := by
    have := Fintype.card_congr (ix N)
    simp only [Fintype.card_prod, Fintype.card_fin] at this
    rw [← this]
    push_cast
    ring
  have hBp : (0 : ℝ) < B N := Nat.cast_pos.mpr hB
  rw [ms, sum_range_ix (ix := ix) N, le_div_iff₀ (by rw [hd]; positivity), hd]
  calc 1 / (4 * n ^ 2) * (B N * (n * n)) = ∑ _b : Fin (B N), (1 / 4 : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
    _ ≤ _ := Finset.sum_le_sum fun b _ => by
        simpa only [sinkhornExec_ix] using sinkhorn_sum_sq (iters := iters) hn heps hsmall
          fun i j => x (ix N (b, i, j))

omit [MeasurableSpace Ω] in
theorem measurable_maxFin {m : MeasurableSpace Ω} {x : Ω → Fin n → ℝ} (hx : Measurable[m] x) :
    Measurable[m] fun ω => Ops.maxFin n (x ω) := by
  have key : ∀ (l : List (Fin n)) (f : Ω → ℝ), Measurable[m] f →
      Measurable[m] fun ω => l.foldl (fun acc j => max acc (x ω j)) (f ω) := by
    intro l
    induction l with
    | nil => exact fun f hf => hf
    | cons j l ih => exact fun f hf => ih _ (hf.max ((measurable_pi_apply j).comp hx))
  unfold Ops.maxFin
  cases List.finRange n with
  | nil => exact measurable_const
  | cons i l => exact key l _ ((measurable_pi_apply i).comp hx)

omit [MeasurableSpace Ω] in
/-- The executed Sinkhorn is measurable in its logits (any σ-algebra). -/
theorem measurable_sinkhorn {m : MeasurableSpace Ω} {F : Ω → Fin n → Fin n → ℝ} (hF : Measurable[m] F) :
    Measurable[m] fun ω => Ops.sinkhorn iters eps (F ω) := by
  have hc : ∀ {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G → ∀ i j, Measurable[m] fun ω => G ω i j :=
    fun hG i j => (measurable_pi_apply j).comp ((measurable_pi_apply i).comp hG)
  have hpi : ∀ {G : Ω → Fin n → Fin n → ℝ}, (∀ i j, Measurable[m] fun ω => G ω i j) → Measurable[m] G :=
    fun h => measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => h i j
  have hrows : ∀ {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G → Measurable[m] fun ω => Ops.sinkhornRows eps (G ω) :=
    fun hG => hpi fun i j => by
      simp only [Ops.sinkhornRows_apply]
      exact (hc hG i j).div ((Finset.measurable_sum _ fun k _ => hc hG i k).add_const _)
  have hcols : ∀ {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G → Measurable[m] fun ω => Ops.sinkhornCols eps (G ω) :=
    fun hG => hpi fun i j => by
      simp only [Ops.sinkhornCols_apply]
      exact (hc hG i j).div ((Finset.measurable_sum _ fun k _ => hc hG k j).add_const _)
  have hrounds : ∀ (t : ℕ) {G : Ω → Fin n → Fin n → ℝ}, Measurable[m] G →
      Measurable[m] fun ω => Ops.sinkhornRounds eps t (G ω) := by
    intro t
    induction t with
    | zero => exact fun hG => hG
    | succ t ih => exact fun hG => ih (hcols (hrows hG))
  have hsoft : Measurable[m] fun ω => Ops.sinkhornSoftmax eps (F ω) := hpi fun i j => by
    have hmax := measurable_maxFin (n := n) ((measurable_pi_apply i).comp hF)
    simp only [Ops.sinkhornSoftmax, Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real]
    exact (((hc hF i j).sub hmax).exp.div (Finset.measurable_sum _ fun k _ => ((hc hF i k).sub hmax).exp)).add_const _
  exact hrounds _ (hcols hsoft)

omit [MeasurableSpace Ω] in
theorem measurable_sinkhornExec {m : MeasurableSpace Ω} {N : ℝ} {x : Ω → ℕ → ℝ}
    (hx : Measurable[m] fun ω (l : Fin (d N)) => x ω l) :
    Measurable[m] fun ω (l : Fin (d N)) => sinkhornExec n iters eps d B ix N ω [x ω] l := by
  refine measurable_pi_iff.mpr fun l => ?_
  simp only [sinkhornExec, l.2, dite_true, Fin.eta, List.getD_cons_zero]
  have hF : Measurable[m] fun ω (i j : Fin n) => x ω (ix N (((ix N).symm l).1, i, j)) :=
    measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j =>
      (measurable_pi_apply (ix N (((ix N).symm l).1, i, j))).comp hx
  exact (measurable_pi_apply _).comp
    ((measurable_pi_apply _).comp (measurable_sinkhorn (iters := iters) (eps := eps) hF))

end sinkhorn

/-- **`sinkhorn` on fixed-size matrices is sound at init** (`Pre.sinkhornFixed n iters eps`): at the rule's exponent
    (claims.SINKHORN_EXECUTED, `−rows`, of value 0), hi = 1 (entries in (0, 1]), and lo = 1/(4 n²) when
    `2 eps (n + eps) ≤ 1` (every draw, any logits); law m4 = 1, sources the logits'. -/
theorem sinkhorn_kindSound (n iters : ℕ) (eps : ℝ) :
    KindSound "sinkhorn" (Pre.sinkhornFixed (Ω := Ω) n iters eps) := by
  intro A r hr asm S nd μ ins od hk ⟨z, B, ix, s, hd, hv, hng, hs, hs0, hn, heps, hB, hμ, hexec, hκ, hlaw⟩
    cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hv0 : val A r e = 0 := by rw [sinkhorn_rule_val hk hng hs he, hs0, neg_zero]
  simp only [hv, hexec, List.map_cons, List.map_nil]
  have hasm0 : (∀ t ∈ (Cert.of e (nd.κ [c0]) (nd.stated ++ c0.stated).eraseDups (nd.law [c0]) (nd.deps [c0])).stated,
      asm t) → ∀ t ∈ c0.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  have hle := fun N ω => sinkhornExec_ms_le (iters := iters) (ix := ix) heps N ω (z N ω)
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨-, -, hm⟩ := h0.2 (hasm0 hasm)
    have hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (od N) (sinkhornExec n iters eps od B ix N ω [z N ω])) μ :=
      fun N hN => (integrable_const (1 : ℝ)).mono'
        (measurable_ms (measurable_sinkhornExec (hm N hN))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact (hle N ω).1)
    refine ⟨hint, ?_⟩
    simp only [Holds, Cert.of, hκ, sinkhornκ, hv0, mul_zero, Real.rpow_zero]
    refine ⟨fun l hl => ?_, fun N hN hN0 => ⟨?_, fun l hl => ?_⟩⟩
    · split_ifs at hl
      cases hl
      positivity
    · dsimp only
      rw [mul_one]
      calc ems μ od (fun N ω => sinkhornExec n iters eps od B ix N ω [z N ω]) N ≤ ∫ _ω, (1 : ℝ) ∂μ :=
          integral_mono (hint N hN) (integrable_const _) fun ω => (hle N ω).1
        _ = 1 := by simp
    · split_ifs at hl with hsmall
      cases hl
      dsimp only
      rw [mul_one]
      calc 1 / (4 * (n : ℝ) ^ 2) = ∫ _ω, 1 / (4 * (n : ℝ) ^ 2) ∂μ := by simp
        _ ≤ _ := integral_mono (integrable_const _) (hint N hN) fun ω =>
          sinkhornExec_ms_lower hn heps hsmall (hB N hN) ω (z N ω)
  · obtain ⟨-, dd, hm⟩ := h0.2 (hasm0 hasm)
    refine ⟨⟨fun M hM N hN _ => ?_, fun T hT => by simp [Cert.of, hlaw] at hT⟩,
      nd.facts_of_outMeas (outMeas_one fun N _ hx => measurable_sinkhornExec hx) (.cons ⟨dd, hm⟩ .nil)⟩
    simp only [Cert.of, hlaw, Option.some.injEq] at hM
    subst hM
    refine ⟨(integrable_const (1 : ℝ)).mono' (measurable_ms4 (measurable_sinkhornExec (hm N hN))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms4_nonneg _ _)]; exact (hle N ω).2), ?_⟩
    simp only [Cert.of, hv0, mul_zero, Real.rpow_zero, mul_one]
    calc ∫ ω, ms4 (od N) (sinkhornExec n iters eps od B ix N ω [z N ω]) ∂μ ≤ ∫ _ω, (1 : ℝ) ∂μ :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => ms4_nonneg _ _) (integrable_const _)
            (Filter.Eventually.of_forall fun ω => (hle N ω).2)
      _ = 1 := by simp

/-! ### Non-vacuity -/

/-- One 2 × 2 matrix laid out row-major. -/
def sinkIx : Fin 1 × Fin 2 × Fin 2 ≃ Fin 4 :=
  ((Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv).trans (finCongr (by norm_num))

/-- The sinkhorn witness node: one 2 × 2 matrix at the shipped defaults (`iters = 20`, `eps = 10⁻⁶`). -/
noncomputable def sinkhornWitness : Node Unit :=
  { op := ⟨{ kind := "sinkhorn", rows := some Exp.one }, [0], none, {}⟩
    exec := sinkhornExec 2 20 (1 / 1000000) (fun _ => 4) (fun _ => 1) fun _ => sinkIx
    κ := sinkhornκ 2 (1 / 1000000)
    law := fun _ => { m4 := some 1 } }

/-- The witness logits' certificate: O(1) with hi = 1, a function of no draw. -/
def sinkLogits : Cert := ⟨Exp.one, 1, none, 1, [], {}, some []⟩

/-- **`Pre.sinkhornFixed` is satisfiable at the shipped `eps` with the lower constant firing**: zero logits within
    `sinkLogits`, and the certificate the run computes is two-sided, `(hi, lo) = (1, 1/16)`. -/
theorem sinkhorn_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Unit) :
    Pre.sinkhornFixed 2 20 (1 / 1000000) A r asm S sinkhornWitness (Measure.dirac ())
        ⟨[fun _ => 4], [fun _ _ _ => 0]⟩ (fun _ => 4) ∧
      ConcF A r asm S (Measure.dirac ()) (fun _ => 4) (fun _ _ _ => 0) sinkLogits ∧
      ∃ c, sinkhornWitness.certify [sinkLogits] = some c ∧ c.hi = 1 ∧ c.lo = some (1 / 16) := by
  refine ⟨⟨_, _, _, Exp.one, rfl, rfl, rfl, rfl, by simp, by norm_num, by norm_num, fun _ _ => one_pos,
    inferInstance, rfl, rfl, rfl⟩, ⟨fun _ => ⟨fun N _ => Integrable.of_finite, by simp [sinkLogits], fun N hN _ => ?_⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, fun _ _ => measurable_const, fun _ _ => measurable_const⟩⟩, ?_⟩
  · simp [ems, ms, sinkLogits]
  obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp
    (show (sinkhornWitness.rule.rule [Exp.one]).isSome = true by decide)
  have hc : sinkhornWitness.certify [sinkLogits] = some (Cert.of e (sinkhornWitness.κ [sinkLogits])
      (sinkhornWitness.stated ++ sinkLogits.stated).eraseDups (sinkhornWitness.law [sinkLogits])
      (sinkhornWitness.deps [sinkLogits])) := by
    rw [Node.certify]
    simp only [show sinkhornWitness.fresh [sinkLogits] = true from rfl, ↓reduceIte]
    rw [show [sinkLogits].map (·.exp) = [Exp.one] from rfl, he]
    simp
  refine ⟨_, hc, by simp [Cert.of, sinkhornWitness, sinkhornκ], ?_⟩
  simp [Cert.of, sinkhornWitness, sinkhornκ]
  norm_num

end TensorEngine.AbsInt
