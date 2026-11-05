/- The concatenations at init under `Pre/Concat.lean`: the executed nested `Ops.concat2` (torch.cat) laid out by a
   bijection averages any entrywise statistic over the parts by their shares (`d ms(out) = Σ_i d_i ms(x_i)`,
   claims.CONCAT_FORWARD), so `concat`'s output is a sum of its parts' shares `d_i E ms(x_i) / d` (CONCAT_FORWARD's
   terms, `within_terms`), its entry fourth moment theirs and each entry some part's (`concat_law`), and
   `depth_push`'s a weighted mean of the stack's and the entry's, the stack's share at least `L/(L+1)`. -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Pre.Concat

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory

variable {A : Finset String} {r : String → ℝ}

/-- **The nested concatenation's sums** (`Ops.concat2`'s halves): a sum over its entries of `F` at two
    concatenations of the same sizes is the parts' sums. -/
theorem sum_catN (F : ℝ → ℝ → ℝ) : ∀ (P : List (ℕ × (ℕ → ℝ) × (ℕ → ℝ))) (ds : List ℕ) (xs ys : List (ℕ → ℝ)),
    P.map (·.1) = ds → P.map (·.2.1) = xs → P.map (·.2.2) = ys →
    ∑ t : Fin ds.sum, F (catN ds xs t) (catN ds ys t) = (P.map fun p => ∑ j ∈ Finset.range p.1, F (p.2.1 j) (p.2.2 j)).sum
  | [], _, _, _, rfl, rfl, rfl => by simp
  | p :: P, _, _, _, rfl, rfl, rfl => by
    show ∑ t : Fin (p.1 + (P.map fun q : ℕ × (ℕ → ℝ) × (ℕ → ℝ) => q.1).sum),
      F (Ops.concat2 (fun t : Fin p.1 => p.2.1 t) (catN (P.map (·.1)) (P.map (·.2.1))) t)
        (Ops.concat2 (fun t : Fin p.1 => p.2.2 t) (catN (P.map (·.1)) (P.map (·.2.2))) t) = _
    rw [Fin.sum_univ_add]
    simp only [Ops.concat2_left, Ops.concat2_right, sum_catN F P _ _ _ rfl rfl rfl, List.map_cons, List.sum_cons,
      Finset.sum_range]

variable {Ω : Type*} [MeasurableSpace Ω]

omit [MeasurableSpace Ω] in
/-- Every entry of the nested concatenation of measurable vectors is measurable (any σ-algebra). -/
theorem measurable_catN {m : MeasurableSpace Ω} : ∀ (ds : List ℕ) (vs : List (Ω → ℕ → ℝ)),
    List.Forall₂ (fun d v => Measurable[m] fun ω (j : Fin d) => v ω j) ds vs →
    ∀ t, Measurable[m] fun ω => catN ds (vs.map (· ω)) t
  | [], _, _, t => (Nat.not_lt_zero _ t.2).elim
  | d :: ds, v :: vs, .cons hv h, t => by
    have key : ∀ t : Fin (d + ds.sum), Measurable[m] fun ω =>
        Ops.concat2 (fun t : Fin d => v ω t) (catN ds (vs.map (· ω))) t := fun t => by
      refine Fin.addCases (fun i => ?_) (fun i => ?_) t
      · simp only [Ops.concat2_left]
        exact (measurable_pi_apply i).comp hv
      · simp only [Ops.concat2_right]
        exact measurable_catN ds vs h i
    exact key t

omit [MeasurableSpace Ω] in
/-- The executed concatenation of measurable inputs is measurable (any σ-algebra). -/
theorem measurable_catExec {m : MeasurableSpace Ω} {ds : List (ℝ → ℕ)} {od : ℝ → ℕ}
    {σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum} {vs : List (ℝ → Ω → ℕ → ℝ)} (N : ℝ)
    (h : List.Forall₂ (fun d v => Measurable[m] fun ω (j : Fin (d N)) => v N ω j) ds vs) :
    Measurable[m] fun ω (i : Fin (od N)) => catExec ds od σ N ω (vs.map (· N ω)) i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [catExec, i.2, dite_true]
  have := measurable_catN (m := m) (ds.map (· N)) (vs.map fun v => v N)
    (by rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]; exact h) (σ N ⟨i, i.2⟩)
  simpa [List.map_map, Function.comp_def] using this

omit [MeasurableSpace Ω] in
/-- **The executed concatenation's averages** (`sum_catN` through the bijection): its size times the average of `F`
    at two concatenations is the parts' sizes times their averages, summed. -/
theorem mul_avg_catExec {ds : List (ℝ → ℕ)} {od : ℝ → ℕ} {σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum}
    (hσ : ∀ N, Function.Bijective (σ N)) (N : ℝ) (ω : Ω) (P : List ((ℝ → ℕ) × (ℕ → ℝ) × (ℕ → ℝ)))
    (hP : P.map (·.1) = ds) (F : ℝ → ℝ → ℝ) :
    (od N : ℝ) * ((∑ i ∈ Finset.range (od N),
      F (catExec ds od σ N ω (P.map (·.2.1)) i) (catExec ds od σ N ω (P.map (·.2.2)) i)) / od N) =
      (P.map fun p => (p.1 N : ℝ) * ((∑ j ∈ Finset.range (p.1 N), F (p.2.1 j) (p.2.2 j)) / p.1 N)).sum := by
  subst hP
  simp only [mul_sum_div]
  rw [Finset.sum_range]
  simp only [catExec, Fin.is_lt, dite_true]
  refine (Equiv.sum_comp (Equiv.ofBijective _ (hσ N)) fun t =>
    F (catN _ (P.map (·.2.1)) t) (catN _ (P.map (·.2.2)) t)).trans ((sum_catN F (P.map fun p => (p.1 N, p.2.1, p.2.2))
      _ _ _ (by simp only [List.map_map, Function.comp_def]) (by simp only [List.map_map, Function.comp_def])
      (by simp only [List.map_map, Function.comp_def])).trans ?_)
  simp only [List.map_map, Function.comp_def]

omit [MeasurableSpace Ω] in
/-- The executed concatenation's average of `F` is the parts' averages weighted by their shares `d_i / d`. -/
theorem avg_catExec {ds : List (ℝ → ℕ)} {od : ℝ → ℕ} {σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum}
    (hσ : ∀ N, Function.Bijective (σ N)) (N : ℝ) (ω : Ω) (P : List ((ℝ → ℕ) × (ℕ → ℝ) × (ℕ → ℝ)))
    (hP : P.map (·.1) = ds) (F : ℝ → ℝ → ℝ) :
    (∑ i ∈ Finset.range (od N),
      F (catExec ds od σ N ω (P.map (·.2.1)) i) (catExec ds od σ N ω (P.map (·.2.2)) i)) / od N =
      (P.map fun p => (p.1 N : ℝ) / od N * ((∑ j ∈ Finset.range (p.1 N), F (p.2.1 j) (p.2.2 j)) / p.1 N)).sum := by
  rcases Nat.eq_zero_or_pos (od N) with h0 | h0
  · simp [h0]
  have hpos : (od N : ℝ) ≠ 0 := by positivity
  rw [← mul_div_cancel_left₀ (_ / _) hpos, mul_avg_catExec hσ N ω P hP F, div_eq_mul_inv, ← List.sum_map_mul_right]
  exact congrArg List.sum (List.map_congr_left fun p _ => by ring)

omit [MeasurableSpace Ω] in
/-- Every entry of the nested concatenation is some part's entry. -/
theorem catN_entry : ∀ (P : List (ℕ × (Ω → ℕ → ℝ))) (ds : List ℕ), P.map (·.1) = ds → ∀ t : Fin ds.sum,
    ∃ p ∈ P, ∃ j < p.1, ∀ ω, catN ds (P.map (·.2 ω)) t = p.2 ω j
  | [], _, rfl, t => (Nat.not_lt_zero _ t.2).elim
  | p :: P, _, rfl, t => by
    show ∃ q ∈ p :: P, ∃ j < q.1, ∀ ω, Ops.concat2 (fun t : Fin p.1 => p.2 ω t)
      (catN (P.map fun q : ℕ × (Ω → ℕ → ℝ) => q.1) (P.map fun q : ℕ × (Ω → ℕ → ℝ) => q.2 ω)) t = q.2 ω j
    refine Fin.addCases (fun i => ⟨p, by simp, i, i.2, fun ω => Ops.concat2_left _ _ i⟩) (fun i => ?_) t
    obtain ⟨q, hq, j, hj, h⟩ := catN_entry P _ rfl i
    exact ⟨q, List.mem_cons_of_mem _ hq, j, hj, fun ω => (Ops.concat2_right _ _ i).trans (h ω)⟩

omit [MeasurableSpace Ω] in
/-- Every entry of the executed concatenation is some part's entry. -/
theorem catExec_entry {ds : List (ℝ → ℕ)} {od : ℝ → ℕ} {σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum} (N : ℝ)
    (P : List ((ℝ → ℕ) × (ℝ → Ω → ℕ → ℝ))) (hP : P.map (·.1) = ds) {i : ℕ} (hi : i < od N) :
    ∃ p ∈ P, ∃ j < p.1 N, ∀ ω, catExec ds od σ N ω (P.map (·.2 N ω)) i = p.2 N ω j := by
  obtain ⟨p, hp, j, hj, h⟩ := catN_entry (P.map fun p => (p.1 N, p.2 N)) (ds.map (· N))
    (by simp only [← hP, List.map_map, Function.comp_def]) (σ N ⟨i, hi⟩)
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
  refine ⟨q, hq, j, hj, fun ω => ?_⟩
  simp only [List.map_map, Function.comp_def] at h
  simp only [catExec, hi, dite_true, h]

/-- The bijection's sizes: the output's size is the parts' sum. -/
theorem catExec_size {ds : List (ℝ → ℕ)} {od : ℝ → ℕ} {σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum}
    (hσ : ∀ N, Function.Bijective (σ N)) (N : ℝ) : od N = (ds.map (· N)).sum := by
  simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))

/-! ### `depth_push` -/

/-- The engine's `depth_push` exponent: the stack's, the pushed entry required within it componentwise. -/
theorem depthPush_rule {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}
    (hk : op.kind = "depth_push") (hng : pretrainedShape p = false) {x y m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x, y] = some m) : m = x ∧ ∀ z, get y z ≤ get x z := by
  obtain ⟨ts, eff, hrun, hreq, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Gen.forwardRules] at hrun
  have hr : StateT.run (requireLe (y.sub x) one) ({} : Effects) = .ok ((), { requires := [(y.sub x, one)] }) := rfl
  rw [hr] at hrun
  simp only [Functor.map, Except.map, Except.ok.injEq, Prod.mk.injEq] at hrun
  obtain ⟨rfl, rfl⟩ := hrun
  simp only [maxList, List.foldl_nil, Option.some.injEq] at hmax
  refine ⟨hmax.symm, fun z => ?_⟩
  have := (le_true_iff _ _).mp (hreq (y.sub x, one) (by simp)) z
  simp only [get_sub, get_one] at this
  linarith

/-- **`depth_push` is sound at init** (`Pre.depthPushAppend`): the executed concatenation's mean square is the
    size-weighted mean of the stack's and the entry's (`mul_avg_catExec`), the entry's exponent within the stack's (the
    rule's requirement) and the stack at least `L` times the entry's size: the output holds the stack's exponent (the
    engine's) with hi = max(hi_stack, hi_entry), lo = L/(L+1) lo_stack, beyond the inputs' thresholds and `N0`. No law;
    the inputs' sources. -/
theorem depthPush_kindSound (L N0 : ℝ) : KindSound "depth_push" (Pre.depthPushAppend L N0 (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨ds, de, vs, ve, σ, hdims, hvals, hσ, hex, hκ, hlaw, hng, hL, hsz⟩ cs c hcs _ hc
  obtain ⟨cs', ce, e, rfl, h1, h2, hrule, -, rfl⟩ := certify_two hdims hvals hcs hc
  obtain ⟨rfl, hle⟩ := depthPush_rule hk hng hrule
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω => catExec [ds, de] od σ N ω [vs N ω, ve N ω] := by
    funext N ω
    simp [hex, hvals]
  rw [hexec]
  have hid : ∀ N ω, (od N : ℝ) * ms (od N) (catExec [ds, de] od σ N ω [vs N ω, ve N ω]) =
      ds N * ms (ds N) (vs N ω) + de N * ms (de N) (ve N ω) := fun N ω => by
    have h := mul_avg_catExec hσ N ω [(ds, vs N ω, vs N ω), (de, ve N ω, ve N ω)] rfl fun y _ => y ^ 2
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at h
    exact h
  have hod : ∀ N, (od N : ℝ) = ds N + de N := fun N => by rw [catExec_size hσ N]; simp
  have hmeas : ∀ N {m : MeasurableSpace Ω}, Measurable[m] (fun ω (j : Fin (ds N)) => vs N ω j) →
      Measurable[m] (fun ω (j : Fin (de N)) => ve N ω j) →
      Measurable[m] fun ω (i : Fin (od N)) => catExec [ds, de] od σ N ω [vs N ω, ve N ω] i := fun N {_} hs he =>
    measurable_catExec (vs := [vs, ve]) N (.cons hs (.cons he .nil))
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨is, hcs1⟩ := h1.1 sa
    obtain ⟨ie, hce1⟩ := h2.1 sb
    obtain ⟨-, -, ms'⟩ := h1.2 sa
    obtain ⟨-, -, me⟩ := h2.2 sb
    have hle_ms : ∀ N ω, ms (od N) (catExec [ds, de] od σ N ω [vs N ω, ve N ω]) ≤
        ms (ds N) (vs N ω) + ms (de N) (ve N ω) := fun N ω => by
      have h0s := ms_nonneg (ds N) (vs N ω)
      have h0e := ms_nonneg (de N) (ve N ω)
      rcases Nat.eq_zero_or_pos (od N) with h0 | h0
      · simp only [ms, h0, CharP.cast_eq_zero, div_zero]
        positivity
      · have hpos : (0 : ℝ) < od N := by exact_mod_cast h0
        refine le_of_mul_le_mul_left ?_ hpos
        rw [hid, hod]
        nlinarith [(Nat.cast_nonneg (ds N) : (0 : ℝ) ≤ ds N), (Nat.cast_nonneg (de N) : (0 : ℝ) ≤ de N)]
    have hN0se : ∀ N, (n.κ [cs', ce]).2.2 ≤ N → (cs'.N0 ≤ N ∧ ce.N0 ≤ N) ∧ N0 ≤ N := fun N h => by
      rw [hκ] at h
      simpa only [pushκ, max_le_iff] using h
    have iz : ∀ N : ℝ, 1 ≤ N → cs'.N0 ≤ N → ce.N0 ≤ N →
        Integrable (fun ω => ms (od N) (catExec [ds, de] od σ N ω [vs N ω, ve N ω])) μ := fun N hN hNs hNe =>
      ((is N hN hNs).add (ie N hN hNe)).mono' (measurable_ms (hmeas N (ms' N hN) (me N hN))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_of_nonneg (ms_nonneg _ _)]
          exact hle_ms N ω)
    refine ⟨fun N hN hN0 => iz N hN (hN0se N hN0).1.1 (hN0se N hN0).1.2, ?_⟩
    simp only [Holds, Cert.of, hκ, pushκ]
    refine ⟨fun l hl => ?_, fun N hN hN0 => ?_⟩
    · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
      exact mul_pos (div_pos hL (by linarith)) (hcs1.1 l0 hl0)
    obtain ⟨⟨hNs, hNe⟩, hN0'⟩ : (cs'.N0 ≤ N ∧ ce.N0 ≤ N) ∧ N0 ≤ N := by simpa [max_le_iff] using hN0
    obtain ⟨hpos, hLd⟩ := hsz N hN hN0'
    have hposR : (0 : ℝ) < od N := by exact_mod_cast hpos
    have hq : (od N : ℝ) * ems μ od (fun N ω => catExec [ds, de] od σ N ω [vs N ω, ve N ω]) N =
        ds N * ems μ ds vs N + de N * ems μ de ve N := by
      simp only [ems]
      rw [← integral_const_mul, integral_congr_ae (Filter.Eventually.of_forall fun ω => hid N ω),
        integral_add ((is N hN hNs).const_mul _) ((ie N hN hNe).const_mul _), integral_const_mul, integral_const_mul]
    have hP : 0 < N ^ (2 * val A r cs'.exp) := Real.rpow_pos_of_pos (by linarith) _
    have hPe : N ^ (2 * val A r ce.exp) ≤ N ^ (2 * val A r cs'.exp) :=
      Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_mono A r hr hle])
    have hs := hcs1.2 N hN hNs
    have he := hce1.2 N hN hNe
    have hhie := hce1.hi_nonneg (ems_nonneg μ de ve)
    have hds : (0 : ℝ) ≤ ds N := Nat.cast_nonneg _
    have hde : (0 : ℝ) ≤ de N := Nat.cast_nonneg _
    refine ⟨le_of_mul_le_mul_left ?_ hposR, fun l hl => le_of_mul_le_mul_left ?_ hposR⟩
    · rw [hq, hod]
      have h1' : ems μ ds vs N ≤ max cs'.hi ce.hi * N ^ (2 * val A r cs'.exp) :=
        hs.1.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hP.le)
      have h2' : ems μ de ve N ≤ max cs'.hi ce.hi * N ^ (2 * val A r cs'.exp) :=
        he.1.trans ((mul_le_mul_of_nonneg_left hPe hhie).trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hP.le))
      nlinarith [mul_le_mul_of_nonneg_left h1' hds, mul_le_mul_of_nonneg_left h2' hde]
    · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
      have hl0' := hs.2 l0 hl0
      have hpos0 := hcs1.1 l0 hl0
      rw [hq, hod]
      have hshare : L * (ds N + de N) ≤ (L + 1) * ds N := by linarith
      have hqe := ems_nonneg μ de ve N
      have hk : L / (L + 1) * (ds N + de N) ≤ ds N := by
        rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
        linarith
      have hlP : 0 ≤ l0 * N ^ (2 * val A r cs'.exp) := (mul_pos hpos0 hP).le
      calc (ds N + de N : ℝ) * (L / (L + 1) * l0 * N ^ (2 * val A r cs'.exp))
          = L / (L + 1) * (ds N + de N) * (l0 * N ^ (2 * val A r cs'.exp)) := by ring
        _ ≤ ds N * (l0 * N ^ (2 * val A r cs'.exp)) := mul_le_mul_of_nonneg_right hk hlP
        _ ≤ ds N * ems μ ds vs N := mul_le_mul_of_nonneg_left hl0' hds
        _ ≤ ds N * ems μ ds vs N + de N * ems μ de ve N := by nlinarith
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨-, da, ma⟩ := h1.2 sa
    obtain ⟨-, db, mb⟩ := h2.2 sb
    simp only [Cert.of, hlaw]
    exact ⟨lawHolds_unknown _ _ _ _ _, n.facts_of_outMeas (ins := [(ds, vs), (de, ve)])
      (fun N _ h => hmeas N (h (ds, vs) (by simp)) (h (de, ve) (by simp))) (.cons ⟨da, ma⟩ (.cons ⟨db, mb⟩ .nil))⟩

/-! ### `concat` -/

/-- The engine's `concat` exponent (claims.CONCAT_FORWARD): the max of its parts' terms `a_i + s_i/2 − tot/2`. -/
theorem concat_terms {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "concat")
    {tot : Exp} (htot : dominantInputSize op = pure tot) (hng : pretrainedShape p = false) {xs : List Exp} {m : Exp}
    (h : (forwardNode op inputs p ctx).rule xs = some m) :
    maxList ((xs.zip op.inputSizes).map fun q => concatTerm q.1 q.2 tot) = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  have := forwardPrim_concat_run hk htot hrun
  rw [concat_run _ _ _ htot] at this
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj this).symm
  simpa [List.zip_map_left, List.filterMap_map, Function.comp_def] using hmax

/-- The real exponent of a part's term: `2 val(a + s/2 − tot/2) = 2 val a + val s − val tot`. -/
theorem val_concatTerm (a s tot : Exp) :
    2 * val A r (concatTerm a s tot) = 2 * val A r a + val A r s - val A r tot := by
  simp only [concatTerm, val_add, val_one, val_smul]
  push_cast
  ring

/-- The parts' sizes, values and certificates as one list. -/
theorem parts_zip {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} :
    ∀ (ps : List CatPart) (vs : List (ℝ → Ω → ℕ → ℝ)) (cs : List Cert), vs.length = ps.length →
    List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) ((ps.map (·.d)).zip vs) cs →
    ∃ L : List (CatPart × (ℝ → Ω → ℕ → ℝ) × Cert), L.map (·.1) = ps ∧ L.map (·.2.1) = vs ∧ L.map (·.2.2) = cs ∧
      ∀ x ∈ L, ConcF A r asm S μ x.1.d x.2.1 x.2.2
  | [], [], cs, _, h => by
    cases h
    exact ⟨[], rfl, rfl, rfl, by simp⟩
  | q :: ps, v :: vs, cs, hl, h => by
    cases h with
    | cons h0 hr =>
      rename_i c cs'
      obtain ⟨L, h1, h2, h3, h4⟩ := parts_zip ps vs cs' (by simpa using hl) hr
      exact ⟨(q, v, c) :: L, by simp [h1], by simp [h2], by simp [h3], List.forall_mem_cons.mpr ⟨h0, h4⟩⟩
  | [], _ :: _, _, hl, _ => by simp at hl
  | _ :: _, [], _, hl, _ => by simp at hl

/-- A part's share `d_i/d E ms(x_i)` lies within CONCAT_FORWARD's term's constants: `C_i hi_i / ct` and
    `c_i lo_i / Ct` at `a_i + s_i/2 − tot/2`. -/
theorem concat_term_within {d od : ℝ → ℕ} {q : ℝ → ℝ} {c : Cert} {s tot : Exp} {cc C ct Ct N0 : ℝ}
    (hcert : Within c.hi c.lo N0 (fun N => N ^ (2 * val A r c.exp)) q) (hq0 : ∀ N, 0 ≤ q N) (hcc : 0 < cc)
    (hct : 0 < ct) (hb : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 < od N ∧ ct * N ^ val A r tot ≤ od N ∧
      (od N : ℝ) ≤ Ct * N ^ val A r tot ∧ cc * N ^ val A r s ≤ d N ∧ (d N : ℝ) ≤ C * N ^ val A r s) :
    Within (C * c.hi / ct) (c.lo.map (cc / Ct * ·)) N0 (fun N => N ^ (2 * val A r (concatTerm c.exp s tot)))
      (fun N => (d N : ℝ) / od N * q N) := by
  have hCt : 0 < Ct := by
    have hN : (1 : ℝ) ≤ max 1 N0 := le_max_left _ _
    obtain ⟨hpos, -, hle, -⟩ := hb _ hN (le_max_right _ _)
    have hpos' : (0 : ℝ) < od (max 1 N0) := by exact_mod_cast hpos
    exact pos_of_mul_pos_left (hpos'.trans_le hle) (Real.rpow_nonneg (by linarith) _)
  refine ⟨fun l hl => ?_, fun N hN hN0 => ?_⟩
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    exact mul_pos (div_pos hcc hCt) (hcert.1 l0 hl0)
  obtain ⟨hpos, hlo_t, hhi_t, hlo_s, hhi_s⟩ := hb N hN hN0
  have hNp : 0 < N := by linarith
  have hpos' : (0 : ℝ) < od N := by exact_mod_cast hpos
  have hPs : 0 < N ^ val A r s := Real.rpow_pos_of_pos hNp _
  have hPt : 0 < N ^ val A r tot := Real.rpow_pos_of_pos hNp _
  have hPa : 0 < N ^ (2 * val A r c.exp) := Real.rpow_pos_of_pos hNp _
  have hsc : N ^ (2 * val A r (concatTerm c.exp s tot)) =
      N ^ (2 * val A r c.exp) * N ^ val A r s / N ^ val A r tot := by
    rw [val_concatTerm, Real.rpow_sub hNp, Real.rpow_add hNp]
  obtain ⟨hu, hl⟩ := hcert.2 N hN hN0
  have hd0 : (0 : ℝ) ≤ d N := Nat.cast_nonneg _
  have hhi : 0 ≤ c.hi := nonneg_of_mul_nonneg_left ((hq0 N).trans hu) hPa
  have hC : 0 ≤ C := nonneg_of_mul_nonneg_left (hd0.trans hhi_s) hPs
  dsimp only
  rw [hsc]
  refine ⟨?_, fun l hl' => ?_⟩
  · have hdiv : (d N : ℝ) / od N ≤ C * N ^ val A r s / (ct * N ^ val A r tot) := by
      rw [div_le_div_iff₀ hpos' (mul_pos hct hPt)]
      exact mul_le_mul hhi_s hlo_t (by positivity) (by positivity)
    calc (d N : ℝ) / od N * q N ≤ C * N ^ val A r s / (ct * N ^ val A r tot) * (c.hi * N ^ (2 * val A r c.exp)) :=
          mul_le_mul hdiv hu (hq0 N) (by positivity)
      _ = _ := by field_simp
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl'
    have hdiv : cc * N ^ val A r s / (Ct * N ^ val A r tot) ≤ (d N : ℝ) / od N := by
      rw [div_le_div_iff₀ (mul_pos hCt hPt) hpos']
      exact mul_le_mul hlo_s hhi_t hpos'.le hd0
    have hl0' := (hcert.1 l0 hl0).le
    calc cc / Ct * l0 * (N ^ (2 * val A r c.exp) * N ^ val A r s / N ^ val A r tot)
        = cc * N ^ val A r s / (Ct * N ^ val A r tot) * (l0 * N ^ (2 * val A r c.exp)) := by field_simp
      _ ≤ (d N : ℝ) / od N * q N := mul_le_mul hdiv (hl l0 hl0) (by positivity) (by positivity)

/-- A part of `m` of the `M` entries, `m ∈ [c, C] Ns` and `M ∈ [c', C'] NT`: its share within
    `[c/C', C/c'] Ns/NT`. -/
theorem share_bounds {m M c C c' C' Ns NT : ℝ} (hm : c * Ns ≤ m) (hm' : m ≤ C * Ns) (hM : c' * NT ≤ M)
    (hM' : M ≤ C' * NT) (hc : 0 ≤ c) (hc' : 0 < c') (hNs : 0 < Ns) (hNT : 0 < NT) :
    m / M ≤ C / c' * (Ns / NT) ∧ c / C' * (Ns / NT) ≤ m / M := by
  have hMp : 0 < M := lt_of_lt_of_le (mul_pos hc' hNT) hM
  have hC' : 0 < C' := pos_of_mul_pos_left (hMp.trans_le hM') hNT.le
  have h0m : 0 ≤ m := (mul_nonneg hc hNs.le).trans hm
  constructor
  · rw [div_mul_div_comm, div_le_div_iff₀ hMp (mul_pos hc' hNT)]
    nlinarith [mul_le_mul hm' hM (mul_pos hc' hNT).le (by nlinarith : (0 : ℝ) ≤ C * Ns)]
  · rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hC' hNT) hMp]
    nlinarith [mul_le_mul hm hM' hMp.le h0m]

omit [MeasurableSpace Ω] in
/-- `avg_catExec` over the parts' list: the output's average of `g` is the parts' weighted by their shares. -/
theorem avg_catExec_parts {L : List (CatPart × (ℝ → Ω → ℕ → ℝ) × Cert)} {od : ℝ → ℕ}
    {σ : ∀ N, Fin (od N) → Fin (((L.map (·.1)).map (·.d)).map (· N)).sum} (hσ : ∀ N, Function.Bijective (σ N))
    (N : ℝ) (ω : Ω) (g : ℝ → ℝ) :
    (∑ i ∈ Finset.range (od N), g (catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω)) i)) /
      od N = (L.map fun x => (x.1.d N : ℝ) / od N * ((∑ j ∈ Finset.range (x.1.d N), g (x.2.1 N ω j)) / x.1.d N)).sum := by
  have h := avg_catExec hσ N ω (L.map fun x => (x.1.d, x.2.1 N ω, x.2.1 N ω))
    (by simp only [List.map_map, Function.comp_def]) fun y _ => g y
  simp only [List.map_map, Function.comp_def] at h ⊢
  exact h

/-- `max_q f q` over a list from `b`: at least `b` and every `f q`. -/
theorem foldr_max_ge {α : Type*} (f : α → ℝ) (b : ℝ) : ∀ l : List α,
    b ≤ l.foldr (fun q T => max (f q) T) b ∧ ∀ q ∈ l, f q ≤ l.foldr (fun q T => max (f q) T) b
  | [] => by simp
  | q :: l => by
    obtain ⟨h0, h⟩ := foldr_max_ge f b l
    simp only [List.foldr_cons, List.mem_cons, forall_eq_or_imp]
    exact ⟨h0.trans (le_max_right _ _), le_max_left _ _, fun q' hq' => (h q' hq').trans (le_max_right _ _)⟩

/-- **`concat`'s law** (`concatLaw`): the output's entry fourth moment is the parts' weighted by their shares
    (`avg_catExec_parts`), part `i`'s share at most `C_i N^(s_i − tot) / ct`, so `E ms4 ≤ Σ_i C_i M_i / ct N^(4 ξ)`
    where every `4 ξ_i + s_i − tot ≤ 4 ξ` (some part's term is at most the output's exponent `ξ`); every output
    entry is some part's (`catExec_entry`), a Gaussian mixture of ratio `T_i N^(2 ξ_i) ≤ max_j T_j⁺ N^(2 ξ)` where
    every `ξ_i ≤ ξ`. -/
theorem concat_law {μ : Measure Ω} {L : List (CatPart × (ℝ → Ω → ℕ → ℝ) × Cert)}
    {tot e : Exp} {ct Ct N0 F : ℝ} {od : ℝ → ℕ}
    {σ : ∀ N, Fin (od N) → Fin (((L.map (·.1)).map (·.d)).map (· N)).sum} (hσ : ∀ N, Function.Bijective (σ N))
    (hmax : ∀ x ∈ L, val A r (concatTerm x.2.2.exp x.1.s tot) ≤ val A r e) (hct : 0 < ct) (hF : N0 ≤ F)
    (hcF : ∀ x ∈ L, x.2.2.N0 ≤ F)
    (hb : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 < od N ∧ ct * N ^ val A r tot ≤ od N ∧ (od N : ℝ) ≤ Ct * N ^ val A r tot ∧
      ∀ q ∈ L.map (·.1), q.c * N ^ val A r q.s ≤ q.d N ∧ (q.d N : ℝ) ≤ q.C * N ^ val A r q.s)
    (hc0 : ∀ q ∈ L.map (·.1), 0 < q.c)
    (hx : ∀ x ∈ L, (∀ N : ℝ, 1 ≤ N → x.2.2.N0 ≤ N → Integrable (fun ω => ms (x.1.d N) (x.2.1 N ω)) μ) ∧
      Holds A r (ems μ x.1.d x.2.1) x.2.2 ∧ LawHolds μ x.1.d x.2.1 (val A r x.2.2.exp) x.2.2.N0 x.2.2.law) :
    LawHolds μ od (fun N ω => catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω))) (val A r e) F
      (concatLaw (L.map (·.1)) tot ct A r (L.map (·.2.2))) := by
  have hz : (L.map (·.1)).zip (L.map (·.2.2)) = L.map fun x => (x.1, x.2.2) := by simp only [List.zip_map']
  have hmem : ∀ x ∈ L, (x.1, x.2.2) ∈ (L.map (·.1)).zip (L.map (·.2.2)) := fun x hx =>
    hz ▸ List.mem_map.mpr ⟨x, hx, rfl⟩
  have hsome : ∀ {P : CatPart × Cert → Prop}, (∃ q ∈ (L.map (·.1)).zip (L.map (·.2.2)), P q) → ∃ y ∈ L, P (y.1, y.2.2) :=
    fun ⟨q, hq, h⟩ => by
      rw [hz] at hq
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hq
      exact ⟨y, hy, h⟩
  have hp1 : ∀ x ∈ L, x.1 ∈ L.map (·.1) := fun x hx => List.mem_map.mpr ⟨x, hx, rfl⟩
  refine ⟨fun M hM N hN hN' => ?_, fun T hT N hN hN' => ?_, fun _ h => by simp [concatLaw] at h⟩
  · simp only [concatLaw] at hM
    split_ifs at hM with hc
    simp only [Option.some.injEq] at hM
    subst hM
    have hc' : ∀ x ∈ L, ∃ M, x.2.2.m4e = some M ∧
        4 * val A r x.2.2.exp + val A r x.1.s - val A r tot ≤ 4 * val A r e := fun x hxL => by
      obtain ⟨hs, h⟩ := hc _ (hmem x hxL)
      obtain ⟨y, hy, hle⟩ := hsome h
      exact ⟨_, (Option.isSome_iff_exists.mp hs).choose_spec, hle.trans (by linarith [hmax y hy])⟩
    obtain ⟨hpos, hlo, hhi, hq⟩ := hb N hN (hF.trans hN')
    have hNp : 0 < N := by linarith
    have hm4 : ∀ x ∈ L, ∀ M, x.2.2.m4e = some M → Integrable (fun ω => ms4 (x.1.d N) (x.2.1 N ω)) μ ∧
        ∫ ω, ms4 (x.1.d N) (x.2.1 N ω) ∂μ ≤ M * N ^ (4 * val A r x.2.2.exp) := fun x hxL M hM =>
      (m4e_sound (hx x hxL).1 (hx x hxL).2.1 (hx x hxL).2.2).1 M hM N hN ((hcF x hxL).trans hN')
    have hfun : (fun ω => ms4 (od N) (catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω)))) =
        fun ω => (L.map fun x => (x.1.d N : ℝ) / od N * ms4 (x.1.d N) (x.2.1 N ω)).sum :=
      funext fun ω => avg_catExec_parts hσ N ω fun y => y ^ 4
    obtain ⟨hI, hE⟩ := integral_list_sum L (fun x ω => (x.1.d N : ℝ) / od N * ms4 (x.1.d N) (x.2.1 N ω))
      fun x hxL => by
        obtain ⟨M, hM, -⟩ := hc' x hxL
        exact (hm4 x hxL M hM).1.const_mul _
    refine ⟨by rw [hfun]; exact hI, ?_⟩
    rw [hfun, hE, hz, List.map_map, ← List.sum_map_mul_right]
    refine List.sum_le_sum fun x hxL => ?_
    obtain ⟨M, hM, hle⟩ := hc' x hxL
    obtain ⟨hI4, hE4⟩ := hm4 x hxL M hM
    obtain ⟨hcs, hCs⟩ := hq x.1 (hp1 x hxL)
    have hPs : 0 < N ^ val A r x.1.s := Real.rpow_pos_of_pos hNp _
    have hPt : 0 < N ^ val A r tot := Real.rpow_pos_of_pos hNp _
    have hsh := (share_bounds hcs hCs hlo hhi (hc0 x.1 (hp1 x hxL)).le hct hPs hPt).1
    have hM0 : 0 ≤ M := m4_nonneg (m4e_sound (hx x hxL).1 (hx x hxL).2.1 (hx x hxL).2.2) hM
    have hC : 0 ≤ x.1.C := nonneg_of_mul_nonneg_left ((Nat.cast_nonneg _).trans hCs) hPs
    have hexp : N ^ val A r x.1.s / N ^ val A r tot * N ^ (4 * val A r x.2.2.exp) ≤ N ^ (4 * val A r e) := by
      rw [← Real.rpow_sub hNp, ← Real.rpow_add hNp]
      exact Real.rpow_le_rpow_of_exponent_le hN (by linarith)
    simp only [Function.comp_apply, hM, Option.getD_some]
    calc ∫ ω, (x.1.d N : ℝ) / od N * ms4 (x.1.d N) (x.2.1 N ω) ∂μ
        = (x.1.d N : ℝ) / od N * ∫ ω, ms4 (x.1.d N) (x.2.1 N ω) ∂μ := integral_const_mul _ _
      _ ≤ x.1.C / ct * (N ^ val A r x.1.s / N ^ val A r tot) * (M * N ^ (4 * val A r x.2.2.exp)) :=
          mul_le_mul hsh hE4 (integral_nonneg fun ω => ms4_nonneg _ _) (by positivity)
      _ = x.1.C / ct * M * (N ^ val A r x.1.s / N ^ val A r tot * N ^ (4 * val A r x.2.2.exp)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hexp (by positivity)
  · simp only [concatLaw] at hT
    split_ifs at hT with hc
    simp only [Option.some.injEq] at hT
    subst hT
    obtain ⟨hT0, hTq⟩ := foldr_max_ge (fun q : CatPart × Cert => q.2.law.gmix.getD 0) 0
      ((L.map (·.1)).zip (L.map (·.2.2)))
    have hNp : 0 < N := by linarith
    have H : ∀ i, i < od N → ∃ ρ : Measure NNReal,
        ProbabilityTheory.HasLaw (fun ω => catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω)) i) (gaussMix ρ) μ ∧
          ∫⁻ t, ENNReal.ofReal t ∂ρ ≠ ⊤ ∧
          MixRatio (((L.map (·.1)).zip (L.map (·.2.2))).foldr
            (fun (q : CatPart × Cert) (T : ℝ) => max (q.2.law.gmix.getD 0) T) 0 *
            N ^ (2 * val A r e)) ρ := fun i hi => by
      obtain ⟨p, hp, j, hj, hent⟩ := catExec_entry (σ := σ) N (L.map fun x => (x.1.d, x.2.1))
        (by simp only [List.map_map, Function.comp_def]) hi
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hp
      simp only [List.map_map, Function.comp_def] at hent
      obtain ⟨hs, h⟩ := hc _ (hmem y hy)
      obtain ⟨y', hy', hle⟩ := hsome h
      obtain ⟨Ty, hTy⟩ := Option.isSome_iff_exists.mp hs
      obtain ⟨ρ, hρ⟩ := (hx y hy).2.2.2.1 Ty hTy N hN ((hcF y hy).trans hN')
      obtain ⟨hlaw, hfin, hmix⟩ := hρ j hj
      refine ⟨ρ j, ?_, hfin, ?_⟩
      · simp only [List.map_map, Function.comp_def]
        exact (funext hent : _ = fun ω => y.2.1 N ω j) ▸ hlaw
      · have hTy' := hTq _ (hmem y hy)
        beta_reduce at hTy'
        rw [hTy, Option.getD_some] at hTy'
        have hP : N ^ (2 * val A r y.2.2.exp) ≤ N ^ (2 * val A r e) :=
          Real.rpow_le_rpow_of_exponent_le hN (by linarith [hmax y' hy'])
        unfold MixRatio at hmix ⊢
        refine hmix.trans (mul_le_mul_of_nonneg_right (ENNReal.ofReal_le_ofReal ?_) zero_le)
        exact (mul_le_mul_of_nonneg_right hTy' (Real.rpow_nonneg hNp.le _)).trans
          (mul_le_mul_of_nonneg_left hP hT0)
    choose! ρ hρ using H
    exact ⟨ρ, hρ⟩

/-- **`concat` is sound at init** (`Pre.concatParts`): the executed concatenation's mean square is the parts'
    size-weighted mean (`avg_catExec`, any law), the sum of their shares `d_i E ms(x_i) / d`, each within
    `[c_i lo_i / Ct, C_i hi_i / ct] N^(2 a_i + s_i − tot)` (CONCAT_FORWARD's term), so the output holds `termsκ` of
    `concatTerms` at the engine's exponent (their max, `within_terms`): hi = Σ_i C_i hi_i / ct, lo the dominant parts'
    `c_i lo_i / Ct` summed, beyond the inputs' thresholds and `N0`; the law `concatLaw` (`concat_law`); the inputs'
    sources. -/
theorem concat_kindSound (ps : List CatPart) (tot : Exp) (ct Ct N0 : ℝ) :
    KindSound "concat" (Pre.concatParts ps tot ct Ct N0 (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨σ, hdims, hvl, hsz, htot, hσ, hex, hκ, hlaw, hng, hct, hc0, hb⟩ cs c hcs _ hc
  have hcs' := hcs
  rw [hdims] at hcs'
  obtain ⟨L, rfl, hvs, rfl, hL⟩ := parts_zip ps ins.vals cs hvl hcs'
  unfold Node.certify at hc
  split at hc
  swap
  · simp at hc
  obtain ⟨e, hrule, rfl⟩ := Option.map_eq_some_iff.mp hc
  have hmax := concat_terms hk htot hng hrule
  rw [hsz, List.map_map, List.map_map, List.zip_map', List.map_map] at hmax
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω => catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω)) := by
    funext N ω
    rw [hex, hvs]
  rw [hexec]
  -- the output's mean square: the parts' shares
  have hms : ∀ N ω, ms (od N) (catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω))) =
      (L.map fun x => (x.1.d N : ℝ) / od N * ms (x.1.d N) (x.2.1 N ω)).sum := fun N ω =>
    avg_catExec_parts hσ N ω fun y => y ^ 2
  obtain ⟨hN0', hcN0⟩ := le_foldr_max (L.map (·.2.2)) N0
  have hst : (∀ s ∈ (n.stated ++ (L.map (·.2.2)).flatMap (·.stated)).eraseDups, asm s) →
      ∀ x ∈ L, ∀ s ∈ x.2.2.stated, asm s := fun hasm x hx s hs =>
    hasm s (stated_sub (l' := (L.map (·.2.2)).flatMap (·.stated))
      (fun s hs => List.mem_flatMap.mpr ⟨x.2.2, List.mem_map.mpr ⟨x, hx, rfl⟩, hs⟩) s hs)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · have hx : ∀ x ∈ L, (∀ N : ℝ, 1 ≤ N → x.2.2.N0 ≤ N → Integrable (fun ω => ms (x.1.d N) (x.2.1 N ω)) μ) ∧
        Holds A r (ems μ x.1.d x.2.1) x.2.2 := fun x hxL => (hL x hxL).1 (hst hasm x hxL)
    set F := (L.map (·.2.2)).foldr (fun (c : Cert) (m : ℝ) => max c.N0 m) N0
    have hems : ∀ N : ℝ, 1 ≤ N → F ≤ N →
        Integrable (fun ω => ms (od N) (catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω)))) μ ∧
        ems μ od (fun N ω => catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω))) N =
          (L.map fun x => (x.1.d N : ℝ) / od N * ems μ x.1.d x.2.1 N).sum := fun N hN hN0 => by
      have hl := integral_list_sum L (fun x ω => (x.1.d N : ℝ) / od N * ms (x.1.d N) (x.2.1 N ω))
        fun x hxL => ((hx x hxL).1 N hN ((hcN0 x.2.2 (List.mem_map.mpr ⟨x, hxL, rfl⟩)).trans hN0)).const_mul _
      simp only [ems, hms]
      refine ⟨hl.1, hl.2.trans (congrArg List.sum (List.map_congr_left fun x _ => integral_const_mul _ _))⟩
    have hF : ∀ N, (n.κ (L.map (·.2.2))).2.2 ≤ N → F ≤ N := fun N h => by
      rw [hκ] at h
      exact h
    refine ⟨fun N hN hN0 => (hems N hN (hF N hN0)).1, ?_⟩
    have hT : concatTerms (L.map (·.1)) tot ct Ct (L.map (·.2.2)) = (L.map fun x =>
        (((concatTerm x.2.2.exp x.1.s tot, x.1.C * x.2.2.hi / ct, x.2.2.lo.map (x.1.c / Ct * ·)) : Term),
          fun N => (x.1.d N : ℝ) / od N * ems μ x.1.d x.2.1 N)).map (·.1) := by
      simp only [concatTerms, List.zip_map', List.map_map]
      rfl
    rw [Holds, Cert.of, hκ, concatκ, hT]
    refine within_terms hr hmax _ (List.forall₂_map_left_iff.mpr (List.forall₂_map_right_iff.mpr
      (List.forall₂_same.mpr fun x _ z => rfl))) (List.forall_iff_forall_mem.2 fun t ht => ?_)
      (List.forall_iff_forall_mem.2 fun t ht N _ _ => ?_)
      fun N hN hN0 => by
        rw [(hems N hN hN0).2, List.map_map]
        rfl
    · obtain ⟨x, hxL, rfl⟩ := List.mem_map.mp ht
      exact concat_term_within ((hx x hxL).2.mono_N0 (hcN0 x.2.2 (List.mem_map.mpr ⟨x, hxL, rfl⟩)))
        (ems_nonneg μ x.1.d x.2.1) (hc0 x.1 (List.mem_map.mpr ⟨x, hxL, rfl⟩)) hct fun N hN hN0 =>
          let h := hb N hN (hN0'.trans hN0)
          ⟨h.1, h.2.1, h.2.2.1, h.2.2.2 x.1 (List.mem_map.mpr ⟨x, hxL, rfl⟩)⟩
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp ht
      exact mul_nonneg (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) (ems_nonneg μ x.1.d x.2.1 N)
  · have hx : ∀ x ∈ L, DepsHold S x.1.d x.2.1 x.2.2.deps ∧ VecMeas (fun _ => ‹_›) x.1.d x.2.1 := fun x hxL =>
      ((hL x hxL).2 (hst hasm x hxL)).2
    simp only [Cert.of, hlaw, hκ, concatκ, termsκ]
    refine ⟨concat_law hσ (fun x hxL => val_le_maxList A r hr hmax _ (List.mem_map.mpr ⟨x, hxL, rfl⟩)) hct hN0'
      (fun x hxL => hcN0 _ (List.mem_map.mpr ⟨x, hxL, rfl⟩)) hb hc0 fun x hxL =>
        ⟨((hL x hxL).1 (hst hasm x hxL)).1, ((hL x hxL).1 (hst hasm x hxL)).2, ((hL x hxL).2 (hst hasm x hxL)).1⟩,
      n.facts_of_outMeas (ins := L.map fun x => (x.1.d, x.2.1))
      (fun N _ h => ?_) ?_⟩
    · refine measurable_catExec (vs := L.map (·.2.1)) N ?_
      rw [List.map_map, List.forall₂_map_left_iff, List.forall₂_map_right_iff]
      exact List.forall₂_same.mpr fun x hxL => h (x.1.d, x.2.1) (List.mem_map.mpr ⟨x, hxL, rfl⟩)
    · rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
      exact List.forall₂_same.mpr fun x hxL => hx x hxL

/-! ### Non-vacuity -/

section witness

/-- The witness layout: two parts of `⌈N⌉` entries side by side. -/
theorem twoCeil (N : ℝ) : 2 * ⌈N⌉₊ = ([fun N : ℝ => ⌈N⌉₊, fun N : ℝ => ⌈N⌉₊].map (· N)).sum := by simp [two_mul]

/-- The witness node: `depth_push` of tensor 1 onto tensor 0, both of `⌈N⌉` entries (`L = 1`). -/
noncomputable def pushWitness : Node WΩ :=
  { op := ⟨{ kind := "depth_push" }, [0, 1], none, {}⟩
    exec := catExec [fun N => ⌈N⌉₊, fun N => ⌈N⌉₊] (fun N => 2 * ⌈N⌉₊) fun N => Fin.cast (twoCeil N)
    κ := pushκ 1 1
    law := fun _ => {} }

/-- **`Pre.depthPushAppend` is satisfiable with a nonzero exponent**: pushing iid N(0, N²) entries (width¹) onto a
    one-entry stack of independent such entries (`L = 1`) holds two-sided `(width¹; 1/2, 1)`. -/
theorem depthPush_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [gaussRow 0 fun N => N, gaussRow 1 fun N => N]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert (Mlp2.width 1)]
    Pre.depthPushAppend 1 1 wA (fun _ => 1) asm witnessSrc pushWitness gaussianEntries ins (fun N => 2 * ⌈N⌉₊) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, pushWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 1 ∧ c.lo = some (1 / 2) := by
  intro ins cs
  have hw : ∀ N : ℝ, 1 ≤ N → N ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width 1)) := fun N _ => width_sq N
  refine ⟨⟨wdim, wdim, _, _, _, rfl, rfl, fun N => (finCongr (twoCeil N)).bijective, rfl, rfl, rfl, rfl, one_pos,
    fun N hN _ => ⟨Nat.mul_pos two_pos (wdim_pos hN), by simp⟩⟩,
    .cons (gaussRow_conc asm 0 hw fun _ hN => wdim_pos hN) (.cons (gaussRow_conc asm 1 hw fun _ hN => wdim_pos hN)
      .nil), ?_⟩
  have hrule : pushWitness.rule.rule [Mlp2.width 1, Mlp2.width 1] = some (Mlp2.width 1) := by decide +kernel
  have hf : pushWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, pushWitness, pushκ, cs, gaussRowCert]
  norm_num

/-- The witness parts: `⌈N⌉ ∈ [1, 2] N` entries of size width¹ (the dominant) and one entry of fixed size. -/
noncomputable def catParts : List CatPart :=
  [⟨fun N => ⌈N⌉₊, Mlp2.width 1, 1, 2⟩, ⟨fun _ => 1, Exp.one, 1, 1⟩]

/-- The witness layout: the width part, then the fixed one. -/
theorem ceilOne (N : ℝ) : ⌈N⌉₊ + 1 = ((catParts.map (·.d)).map (· N)).sum := by simp [catParts]

/-- The witness node: `concat` of tensors 0 and 1 (input sizes width¹ and 1), `concatκ` with the output in
    `[1, 3] N`. -/
noncomputable def concatWitness : Node WΩ :=
  { op := ⟨{ kind := "concat", inputSizes := [Mlp2.width 1, Exp.one] }, [0, 1], none, {}⟩
    exec := catExec (catParts.map (·.d)) (fun N => ⌈N⌉₊ + 1) fun N => Fin.cast (ceilOne N)
    κ := concatκ catParts (Mlp2.width 1) 1 3 1
    law := concatLaw catParts (Mlp2.width 1) 1 wA fun _ => 1 }

/-- **`Pre.concatParts` is satisfiable with a nonzero exponent and the size correction exercised**: `⌈N⌉` iid
    N(0, N²) entries (width¹) next to one independent N(0, N³) entry (width^(3/2)) hold two-sided `(width¹; 2/3, 3)`:
    the one-entry part's share `1/(⌈N⌉ + 1)` takes its width^(3/2) to width^(3/2 + 0/2 − 1/2) = width¹, so both
    parts' terms are dominant. -/
theorem concat_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨catParts.map (·.d), [gaussRow 0 fun N => N, gaussRow 1 fun N => N ^ (3 / 2 : ℝ)]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert (Mlp2.width (3 / 2))]
    Pre.concatParts catParts (Mlp2.width 1) 1 3 1 wA (fun _ => 1) asm witnessSrc concatWitness gaussianEntries ins
        (fun N => ⌈N⌉₊ + 1) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, concatWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 3 ∧ c.lo = some (2 / 3) := by
  intro ins cs
  have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
  refine ⟨⟨fun N => Fin.cast (ceilOne N), rfl, rfl, rfl, by rfl, fun N => (finCongr (ceilOne N)).bijective,
    rfl, rfl, rfl, rfl, one_pos, by simp [catParts], fun N hN _ => ?_⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => wdim_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N hN => by simpa using width_pow_sq (3 / 2) hN) fun _ _ => one_pos) .nil),
    ?_⟩
  · have h1 := Nat.le_ceil N
    have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
    simp only [hv, val_one, Real.rpow_one, Real.rpow_zero, catParts, List.mem_cons, List.not_mem_nil, or_false,
      forall_eq_or_imp, forall_eq, Nat.cast_add, Nat.cast_one]
    refine ⟨by omega, by linarith, by linarith, ⟨by linarith, by linarith⟩, by norm_num, by norm_num⟩
  have hrule : concatWitness.rule.rule [Mlp2.width 1, Mlp2.width (3 / 2)] = some (Mlp2.width 1) := by
    decide +kernel
  have hf : concatWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width (3 / 2)] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  have h0 : concatTerm (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width 1) = Mlp2.width 1 := by decide +kernel
  have h1 : concatTerm (Mlp2.width (3 / 2)) Exp.one (Mlp2.width 1) = Mlp2.width 1 := by decide +kernel
  have hself := (le_true_iff (Mlp2.width 1) (Mlp2.width 1)).mpr fun _ => le_rfl
  simp [Cert.of, concatWitness, concatκ, concatTerms, catParts, termsκ, termsLo, termsDom, h0, h1, hself, cs,
    gaussRowCert]
  norm_num

end witness

end TensorEngine.AbsInt
