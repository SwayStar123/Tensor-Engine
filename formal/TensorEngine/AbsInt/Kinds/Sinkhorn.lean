/- Local soundness of `sinkhorn` at init under `Pre.sinkhornFixed`: the executed entries lie in (0, 1]
   (`sinkhorn_exec_defect`), and every entry of a matrix whose logits have mean square q_b ≤ 2 hi_x is at least
   1/(4 e^(8H) n) (`sinkhorn_entries_uniform`, H = √(2 n² hi_x)), so ms(P_b) ≥ L (1 − q_b/(2 hi_x)) pathwise and
   E ms(P) ≥ L/2 (Markov on the logits' expected mean square, no almost-sure bound). -/
import TensorEngine.AbsInt.Kinds.Mix
import TensorEngine.AbsInt.Pre.Sinkhorn
import TensorEngine.Proofs.RuleCheck.RequiresMono
import TensorEngine.Proofs.StreamMix

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- `sinkhorn`'s forward exponent: `−rows` (claims.SINKHORN_EXECUTED, present terms), its regime requiring the
    logits' exponent ≤ 0 on every axis. -/
theorem sinkhorn_rule_val {op : OpInfo} (hk : op.kind = "sinkhorn") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {s x e : Exp} (hs : op.rows = some s)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) : val A r e = -val A r s ∧ ∀ z, get x z ≤ 0 := by
  obtain ⟨ts, eff, hrun, hreq, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨_, s1, h1, h2⟩ := eval_seq_run hrun
  have hs1 : (x.add one, one) ∈ s1.requires := by
    simp [eval, nth, need, oneTerm, requireLe, StateT.run, bind, StateT.bind, Except.bind, pure, StateT.pure,
      Except.pure, modify, modifyGet, MonadStateOf.modifyGet, StateT.modifyGet] at h1
    rw [← h1.2]
    exact List.mem_singleton_self _
  have hx := (le_true_iff _ _).mp (hreq _ ((kr_eval _ _ _ _ _ h2).subset hs1))
  refine ⟨?_, fun z => by simpa using hx z⟩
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

/-- On logits of mean square `q ≤ 2 hi` every executed Sinkhorn entry is at least `1/(4 e^(8H) n)`, `H = √(2 n² hi)`
    (`sinkhorn_entries_uniform` with `|Z_ij| ≤ √(n² q)`). -/
theorem sinkhorn_entry_lower (hn : 1 ≤ n) (hit : 1 ≤ iters) (heps : 0 ≤ eps) {hi : ℝ}
    (hsmall : 4 * Real.exp (8 * sinkhornH n hi) * eps ≤ 1) (Z : Fin n → Fin n → ℝ)
    (hq : (∑ i, ∑ j, Z i j ^ 2) / (n * n) ≤ 2 * hi) (i j : Fin n) :
    (4 * Real.exp (8 * sinkhornH n hi) * n)⁻¹ ≤ Ops.sinkhorn iters eps Z i j := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hnp : (0 : ℝ) < n * n := mul_pos hn0 hn0
  have hZ : ∀ i j, |Z i j| ≤ sinkhornH n hi := fun i j => by
    rw [sinkhornH, ← Real.sqrt_sq_eq_abs]
    refine Real.sqrt_le_sqrt ?_
    have h1 : Z i j ^ 2 ≤ ∑ i, ∑ j, Z i j ^ 2 :=
      (Finset.single_le_sum (f := fun j => Z i j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans
        (Finset.single_le_sum (f := fun i => ∑ j, Z i j ^ 2) (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
          (Finset.mem_univ i))
    rw [div_le_iff₀ hnp] at hq
    nlinarith
  simpa [one_div] using (sinkhorn_entries_uniform iters eps (sinkhornH n hi) Z hn hit hZ heps hsmall i j).1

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
/-- Pathwise, with `L = (4 e^(8H) n)^(−2)`, `H = √(2 n² hi)`: `L (2 hi − ms(Z)) ≤ 2 hi ms(P)` (each matrix whose
    logits' mean square is at most `2 hi` has every entry ≥ `√L`), and `ms(P) ≥ L` when the logits vanish. -/
theorem sinkhornExec_ms_lower (hn : 1 ≤ n) (hit : 1 ≤ iters) (heps : 0 ≤ eps) {hi : ℝ} (hhi : 0 ≤ hi)
    (hsmall : 4 * Real.exp (8 * sinkhornH n hi) * eps ≤ 1) {N : ℝ} (hB : 0 < B N) (ω : Ω) (x : ℕ → ℝ) :
    (4 * Real.exp (8 * sinkhornH n hi) * n)⁻¹ ^ 2 * (2 * hi - ms (d N) x) ≤
        2 * hi * ms (d N) (sinkhornExec n iters eps d B ix N ω [x]) ∧
      (ms (d N) x ≤ 0 → (4 * Real.exp (8 * sinkhornH n hi) * n)⁻¹ ^ 2 ≤
        ms (d N) (sinkhornExec n iters eps d B ix N ω [x])) := by
  set e := (4 * Real.exp (8 * sinkhornH n hi) * n)⁻¹
  set P := sinkhornExec n iters eps d B ix N ω [x]
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hnn : (0 : ℝ) < n * n := mul_pos hn0 hn0
  have he : 0 < e := inv_pos.mpr (by positivity)
  have hd : (d N : ℝ) = B N * (n * n) := by
    have := Fintype.card_congr (ix N)
    simp only [Fintype.card_prod, Fintype.card_fin] at this
    rw [← this]
    push_cast
    ring
  have hdp : (0 : ℝ) < d N := by rw [hd]; exact mul_pos (Nat.cast_pos.mpr hB) hnn
  set q := fun b : Fin (B N) => (∑ i : Fin n, ∑ j : Fin n, x (ix N (b, i, j)) ^ 2) / (n * n)
  have hq0 : ∀ b, 0 ≤ q b := fun b => div_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
    sq_nonneg _) hnn.le
  -- a matrix whose logits' mean square is at most `2 hi` has every entry ≥ e
  have hblk : ∀ b, q b ≤ 2 * hi → n * n * e ^ 2 ≤ ∑ i : Fin n, ∑ j : Fin n, P (ix N (b, i, j)) ^ 2 := fun b hb => by
    have hle : ∀ i j, e ^ 2 ≤ P (ix N (b, i, j)) ^ 2 := fun i j => by
      rw [show P (ix N (b, i, j)) = _ from sinkhornExec_ix ω x (b, i, j)]
      exact pow_le_pow_left₀ he.le (sinkhorn_entry_lower hn hit heps hsmall _ hb i j) 2
    calc n * n * e ^ 2 = ∑ _i : Fin n, ∑ _j : Fin n, e ^ 2 := by simp; ring
      _ ≤ _ := Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hle i j
  have hmsP : ms (d N) P = (∑ b : Fin (B N), ∑ i : Fin n, ∑ j : Fin n, P (ix N (b, i, j)) ^ 2) / d N := by
    rw [ms, sum_range_ix N (fun l => P l ^ 2)]
  have hmsx : ms (d N) x = (∑ b : Fin (B N), n * n * q b) / d N := by
    rw [ms, sum_range_ix (ix := ix) N (fun l => x l ^ 2)]
    congr 1
    exact Finset.sum_congr rfl fun b _ => by simp only [q]; field_simp
  have hP0 : ∀ b, 0 ≤ ∑ i : Fin n, ∑ j : Fin n, P (ix N (b, i, j)) ^ 2 := fun b =>
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨?_, fun hx => ?_⟩
  · have hb : ∀ b, e ^ 2 * (n * n) * (2 * hi - q b) ≤ 2 * hi * ∑ i : Fin n, ∑ j : Fin n, P (ix N (b, i, j)) ^ 2 :=
      fun b => by
        have hc : 0 ≤ e ^ 2 * (n * n) := mul_nonneg (sq_nonneg e) hnn.le
        rcases le_or_gt (q b) (2 * hi) with h | h
        · calc e ^ 2 * (n * n) * (2 * hi - q b) ≤ 2 * hi * (n * n * e ^ 2) := by nlinarith [mul_nonneg hc (hq0 b)]
            _ ≤ _ := mul_le_mul_of_nonneg_left (hblk b h) (by linarith)
        · exact (mul_nonpos_of_nonneg_of_nonpos hc (by linarith)).trans (mul_nonneg (by linarith) (hP0 b))
    rw [hmsP, hmsx, mul_div_assoc', le_div_iff₀ hdp]
    calc e ^ 2 * (2 * hi - (∑ b : Fin (B N), n * n * q b) / d N) * d N
        = ∑ b : Fin (B N), e ^ 2 * (n * n) * (2 * hi - q b) := by
          have hX : (∑ b : Fin (B N), n * n * q b) / d N * d N = ∑ b : Fin (B N), n * n * q b :=
            div_mul_cancel₀ _ hdp.ne'
          have hS : ∑ b : Fin (B N), e ^ 2 * (n * n) * (2 * hi - q b) =
              e ^ 2 * (2 * hi) * (B N * (n * n)) - e ^ 2 * ∑ b : Fin (B N), n * n * q b := by
            simp only [mul_sub, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, Finset.mul_sum]
            exact congrArg₂ _ (by ring) (Finset.sum_congr rfl fun b _ => by ring)
          rw [hS, ← hd, mul_sub, sub_mul, mul_assoc (e ^ 2) (_ / _), hX, mul_assoc]
      _ ≤ ∑ b : Fin (B N), 2 * hi * ∑ i : Fin n, ∑ j : Fin n, P (ix N (b, i, j)) ^ 2 :=
          Finset.sum_le_sum fun b _ => hb b
      _ = _ := by rw [Finset.mul_sum]
  · have hq : ∀ b, q b ≤ 0 := fun b => by
      rw [hmsx, div_nonpos_iff] at hx
      rcases hx with ⟨-, hx⟩ | ⟨hx, -⟩
      · linarith
      · have := Finset.sum_eq_zero_iff_of_nonneg (fun b _ => mul_nonneg hnn.le (hq0 b)) |>.mp
          (le_antisymm hx (Finset.sum_nonneg fun b _ => mul_nonneg hnn.le (hq0 b))) b (Finset.mem_univ b)
        nlinarith [hq0 b]
    rw [hmsP, le_div_iff₀ hdp, hd]
    calc e ^ 2 * (B N * (n * n)) = ∑ _b : Fin (B N), n * n * e ^ 2 := by simp; ring
      _ ≤ _ := Finset.sum_le_sum fun b _ => hblk b ((hq b).trans (by linarith))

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
  simp only [sinkhornExec, l.2, dite_true, Fin.eta]
  have hF : Measurable[m] fun ω (i j : Fin n) => x ω (ix N (((ix N).symm l).1, i, j)) :=
    measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j =>
      (measurable_pi_apply (ix N (((ix N).symm l).1, i, j))).comp hx
  exact (measurable_pi_apply _).comp
    ((measurable_pi_apply _).comp (measurable_sinkhorn (iters := iters) (eps := eps) hF))

end sinkhorn

/-- **`sinkhorn` on fixed-size matrices is sound at init** (`Pre.sinkhornFixed n iters eps`): at the rule's exponent
    (claims.SINKHORN_EXECUTED, `−rows`, of value 0), hi = 1 (entries in (0, 1]), and when `4 e^(8H) eps ≤ 1` with
    `H = √(2 n² hi_x)` (from the logits' upper constant, their exponent ≤ 0 by the rule's regime) lo =
    (1/2)(4 e^(8H) n)^(−2): Markov on each matrix's logits, no almost-sure bound; law m4 = 1, sources the logits'. -/
theorem sinkhorn_kindSound (n iters : ℕ) (eps : ℝ) :
    KindSound "sinkhorn" (Pre.sinkhornFixed (Ω := Ω) n iters eps) := by
  intro A r hr asm S nd μ ins od hk ⟨z, B, ix, s, hd, hv, hng, hs, hs0, hn, hit, heps, hB, hμ, hexec, hκ, hlaw⟩
    cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  obtain ⟨hval, hx0⟩ := sinkhorn_rule_val (A := A) (r := r) hk hng hs he
  have hv0 : val A r e = 0 := by rw [hval, hs0, neg_zero]
  have hξ : val A r c0.exp ≤ 0 := (val_mono A r hr fun z => by simpa using hx0 z).trans_eq (val_one A r)
  simp only [hv, hexec, List.map_cons, List.map_nil]
  have hasm0 : (∀ t ∈ (Cert.of e (nd.κ [c0]) (nd.stated ++ c0.stated).eraseDups (nd.law [c0]) (nd.deps [c0])).stated,
      asm t) → ∀ t ∈ c0.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  have hle := fun N ω => sinkhornExec_ms_le (iters := iters) (ix := ix) heps N ω (z N ω)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
    obtain ⟨-, -, hm⟩ := h0.2 (hasm0 hasm)
    have hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (od N) (sinkhornExec n iters eps od B ix N ω [z N ω])) μ :=
      fun N hN => (integrable_const (1 : ℝ)).mono'
        (measurable_ms (measurable_sinkhornExec (hm N hN))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact (hle N ω).1)
    refine ⟨hint, ?_⟩
    simp only [Holds, Cert.of, hκ, sinkhornκ, hv0, mul_zero, Real.rpow_zero]
    refine ⟨fun l hl => ?_, fun N hN hN0 => ⟨?_, fun l hl => ?_⟩⟩
    · split_ifs at hl
      cases hl
      have : 0 < 4 * Real.exp (8 * sinkhornH n c0.hi) * n := by
        have : (0 : ℝ) < n := by exact_mod_cast hn
        positivity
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
      have hhi : 0 ≤ c0.hi := hh.hi_nonneg (ems_nonneg _ _ _)
      have hEx : ems μ od z N ≤ c0.hi := (hh.2 N hN hN0).1.trans (mul_le_of_le_one_right hhi
        (Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith)))
      set L := (4 * Real.exp (8 * sinkhornH n c0.hi) * n)⁻¹ ^ 2
      have hL : 0 ≤ L := sq_nonneg _
      have hlow := fun ω => sinkhornExec_ms_lower (ix := ix) hn hit heps hhi hsmall (hB N hN) ω (z N ω)
      rcases hhi.lt_or_eq with hpos | hzero
      · have hE : L * (2 * c0.hi - ems μ od z N) ≤ 2 * c0.hi * ems μ od (fun N ω => sinkhornExec n iters eps od B
            ix N ω [z N ω]) N := by
          calc L * (2 * c0.hi - ems μ od z N) = ∫ ω, L * (2 * c0.hi - ms (od N) (z N ω)) ∂μ := by
                rw [integral_const_mul, integral_sub (integrable_const _) (hi N hN)]
                simp [ems]
            _ ≤ ∫ ω, 2 * c0.hi * ms (od N) (sinkhornExec n iters eps od B ix N ω [z N ω]) ∂μ :=
                integral_mono (((integrable_const _).sub (hi N hN)).const_mul _) ((hint N hN).const_mul _)
                  fun ω => (hlow ω).1
            _ = _ := integral_const_mul _ _
        nlinarith [mul_le_mul_of_nonneg_left hEx hL]
      · have hz0 : (fun ω => ms (od N) (z N ω)) =ᵐ[μ] 0 := (integral_eq_zero_iff_of_nonneg (fun ω => ms_nonneg _ _)
          (hi N hN)).mp (le_antisymm (hEx.trans_eq hzero.symm) (ems_nonneg _ _ _ _))
        calc 1 / 2 * L ≤ ∫ _ω, L ∂μ := by simp; linarith
          _ ≤ _ := integral_mono_ae (integrable_const _) (hint N hN) (hz0.mono fun ω hω =>
            (hlow ω).2 (le_of_eq hω))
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

/-- The sinkhorn witness node: one 2 × 2 matrix, one iteration, `eps = 0`. -/
noncomputable def sinkhornWitness : Node Unit :=
  { op := ⟨{ kind := "sinkhorn", rows := some Exp.one }, [0], none, {}⟩
    exec := sinkhornExec 2 1 0 (fun _ => 4) (fun _ => 1) fun _ => sinkIx
    κ := sinkhornκ 2 0
    law := fun _ => { m4 := some 1 } }

/-- The witness logits' certificate: O(1) with hi = 1, a function of no draw. -/
def sinkLogits : Cert := ⟨Exp.one, 1, none, 1, [], {}, some []⟩

/-- **`Pre.sinkhornFixed` is satisfiable with the lower constant firing**: zero logits within `sinkLogits`, and the
    certificate the run computes is two-sided, lo = (1/2)(4 e^(8H) 2)^(−2) with `H = √(2·2²·1)`. -/
theorem sinkhorn_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Unit) :
    Pre.sinkhornFixed 2 1 0 A r asm S sinkhornWitness (Measure.dirac ()) ⟨[fun _ => 4], [fun _ _ _ => 0]⟩
        (fun _ => 4) ∧
      ConcF A r asm S (Measure.dirac ()) (fun _ => 4) (fun _ _ _ => 0) sinkLogits ∧
      ∃ c, sinkhornWitness.certify [sinkLogits] = some c ∧
        c.lo = some (1 / 2 * (4 * Real.exp (8 * sinkhornH 2 1) * 2)⁻¹ ^ 2) := by
  refine ⟨⟨_, _, _, Exp.one, rfl, rfl, rfl, rfl, by simp, by norm_num, le_rfl, le_rfl, fun _ _ => one_pos,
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
  refine ⟨_, hc, ?_⟩
  simp [Cert.of, sinkhornWitness, sinkhornκ, sinkLogits]

end TensorEngine.AbsInt
