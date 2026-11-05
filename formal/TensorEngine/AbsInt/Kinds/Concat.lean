/- The concatenations at init under `Pre/Concat.lean`: the executed nested `Ops.concat2` (torch.cat) laid out by a
   bijection has `d ms(out) = Σ_i d_i ms(x_i)` (claims.CONCAT_FORWARD, `concat_forward_identity_holds`), so `concat`'s
   output is a sum of its parts' shares `d_i E ms(x_i) / d` (CONCAT_FORWARD's terms, `within_terms`) and `depth_push`'s
   a weighted mean of the stack's and the entry's, the stack's share at least `L/(L+1)`. -/
import TensorEngine.AbsInt.Kinds.AddMore
import TensorEngine.AbsInt.Pre.Concat

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory

variable {A : Finset String} {r : String → ℝ}

/-- `d ms_d(v)` is the sum of the first `d` squares. -/
theorem nat_mul_ms (d : ℕ) (v : ℕ → ℝ) : (d : ℝ) * ms d v = ∑ j ∈ Finset.range d, v j ^ 2 := by
  rw [ms_eq_meanSquare, nat_mul_meanSquare, Finset.sum_range]

/-- **The nested concatenation's sum of squares** (claims.CONCAT_FORWARD, `concat_forward_identity_holds` at each
    `Ops.concat2`): the parts' `d_i ms(x_i)` summed. -/
theorem sum_sq_catN : ∀ (ds : List ℕ) (xs : List (ℕ → ℝ)), xs.length = ds.length →
    ∑ t : Fin ds.sum, catN ds xs t ^ 2 = ((ds.zip xs).map fun p => (p.1 : ℝ) * ms p.1 p.2).sum
  | [], [], _ => by
    show ∑ t : Fin 0, catN [] [] t ^ 2 = 0
    simp
  | d :: ds, x :: xs, h => by
    have ih := sum_sq_catN ds xs (by simpa using h)
    have hc := (concat_forward_identity_holds d ds.sum (fun t : Fin d => x t) (catN ds xs)).1
    show ∑ t : Fin (d + ds.sum), Ops.concat2 (fun t : Fin d => x t) (catN ds xs) t ^ 2 = _
    rw [← nat_mul_meanSquare, Nat.cast_add, hc, nat_mul_meanSquare (catN ds xs), ih, ← ms_eq_meanSquare]
    simp
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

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
/-- **The executed concatenation's mean square** (`sum_sq_catN` through the bijection): `d ms(out)` is the parts'
    `d_i ms(x_i)` summed. -/
theorem ms_catExec {ds : List (ℝ → ℕ)} {od : ℝ → ℕ} {σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum}
    (hσ : ∀ N, Function.Bijective (σ N)) (N : ℝ) (ω : Ω) (xs : List (ℕ → ℝ)) (hl : xs.length = ds.length) :
    (od N : ℝ) * ms (od N) (catExec ds od σ N ω xs) =
      (((ds.map (· N)).zip xs).map fun p => (p.1 : ℝ) * ms p.1 p.2).sum := by
  rw [nat_mul_ms, Finset.sum_range, ← sum_sq_catN _ xs (by simpa using hl)]
  simp only [catExec, Fin.is_lt, dite_true]
  exact Equiv.sum_comp (Equiv.ofBijective _ (hσ N)) fun t => catN (ds.map (· N)) xs t ^ 2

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
    size-weighted mean of the stack's and the entry's (`ms_catExec`), the entry's exponent within the stack's (the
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
    simpa using ms_catExec hσ N ω [vs N ω, ve N ω] rfl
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
    have iz : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (od N) (catExec [ds, de] od σ N ω [vs N ω, ve N ω])) μ :=
      fun N hN => ((is N hN).add (ie N hN)).mono' (measurable_ms (hmeas N (ms' N hN) (me N hN))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact hle_ms N ω)
    refine ⟨iz, ?_⟩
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
        integral_add ((is N hN).const_mul _) ((ie N hN).const_mul _), integral_const_mul, integral_const_mul]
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

/-- The sum of a list of integrable functions: integrable, of the sum of their integrals. -/
theorem integral_list_sum {Ω α : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (l : List α) (f : α → Ω → ℝ)
    (h : ∀ a ∈ l, Integrable (f a) μ) : Integrable (fun ω => (l.map fun a => f a ω).sum) μ ∧
      ∫ ω, (l.map fun a => f a ω).sum ∂μ = (l.map fun a => ∫ ω, f a ω ∂μ).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨i, e⟩ := ih fun b hb => h b (List.mem_cons_of_mem _ hb)
    have ha := h a List.mem_cons_self
    simp only [List.map_cons, List.sum_cons]
    exact ⟨ha.add i, by rw [integral_add ha i, e]⟩

theorem le_foldr_max (cs : List Cert) (N0 : ℝ) : N0 ≤ cs.foldr (fun (c : Cert) (m : ℝ) => max c.N0 m) N0 ∧
    ∀ c ∈ cs, c.N0 ≤ cs.foldr (fun (c : Cert) (m : ℝ) => max c.N0 m) N0 := by
  induction cs with
  | nil => simp
  | cons c cs ih =>
    simp only [List.foldr_cons, List.mem_cons, forall_eq_or_imp]
    exact ⟨ih.1.trans (le_max_right _ _), le_max_left _ _, fun c' hc' => (ih.2 c' hc').trans (le_max_right _ _)⟩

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

/-- **`concat` is sound at init** (`Pre.concatParts`): the executed concatenation's mean square is the parts'
    size-weighted mean (`ms_catExec`, any law), the sum of their shares `d_i E ms(x_i) / d`, each within
    `[c_i lo_i / Ct, C_i hi_i / ct] N^(2 a_i + s_i − tot)` (CONCAT_FORWARD's term), so the output holds `termsκ` of
    `concatTerms` at the engine's exponent (their max, `within_terms`): hi = Σ_i C_i hi_i / ct, lo the dominant parts'
    `c_i lo_i / Ct` summed, beyond the inputs' thresholds and `N0`. No law; the inputs' sources. -/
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
      (L.map fun x => (x.1.d N : ℝ) / od N * ms (x.1.d N) (x.2.1 N ω)).sum := fun N ω => by
    have h := ms_catExec hσ N ω ((L.map (·.2.1)).map (· N ω)) (by simp)
    have hR : ((((L.map (·.1)).map (·.d)).map (· N)).zip ((L.map (·.2.1)).map (· N ω))).map
        (fun p => (p.1 : ℝ) * ms p.1 p.2) = L.map fun x => (x.1.d N : ℝ) * ms (x.1.d N) (x.2.1 N ω) := by
      simp only [List.map_map, List.zip_map', Function.comp_def]
    rw [hR] at h
    rcases Nat.eq_zero_or_pos (od N) with h0 | h0
    · simp [ms, h0]
    · have hpos : (od N : ℝ) ≠ 0 := by positivity
      rw [show (L.map fun x => (x.1.d N : ℝ) / od N * ms (x.1.d N) (x.2.1 N ω)) =
          L.map fun x => (x.1.d N : ℝ) * ms (x.1.d N) (x.2.1 N ω) * (od N : ℝ)⁻¹ from
          List.map_congr_left fun x _ => by ring, List.sum_map_mul_right, ← h]
      field_simp
  obtain ⟨hN0', hcN0⟩ := le_foldr_max (L.map (·.2.2)) N0
  have hst : (∀ s ∈ (n.stated ++ (L.map (·.2.2)).flatMap (·.stated)).eraseDups, asm s) →
      ∀ x ∈ L, ∀ s ∈ x.2.2.stated, asm s := fun hasm x hx s hs =>
    hasm s (stated_sub (l' := (L.map (·.2.2)).flatMap (·.stated))
      (fun s hs => List.mem_flatMap.mpr ⟨x.2.2, List.mem_map.mpr ⟨x, hx, rfl⟩, hs⟩) s hs)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · have hx : ∀ x ∈ L, (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (x.1.d N) (x.2.1 N ω)) μ) ∧
        Holds A r (ems μ x.1.d x.2.1) x.2.2 := fun x hxL => (hL x hxL).1 (hst hasm x hxL)
    have hems : ∀ N : ℝ, 1 ≤ N →
        Integrable (fun ω => ms (od N) (catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω)))) μ ∧
        ems μ od (fun N ω => catExec ((L.map (·.1)).map (·.d)) od σ N ω ((L.map (·.2.1)).map (· N ω))) N =
          (L.map fun x => (x.1.d N : ℝ) / od N * ems μ x.1.d x.2.1 N).sum := fun N hN => by
      have hl := integral_list_sum L (fun x ω => (x.1.d N : ℝ) / od N * ms (x.1.d N) (x.2.1 N ω))
        fun x hxL => ((hx x hxL).1 N hN).const_mul _
      simp only [ems, hms]
      refine ⟨hl.1, hl.2.trans (congrArg List.sum (List.map_congr_left fun x _ => integral_const_mul _ _))⟩
    refine ⟨fun N hN => (hems N hN).1, ?_⟩
    have hT : concatTerms (L.map (·.1)) tot ct Ct (L.map (·.2.2)) = (L.map fun x =>
        (((concatTerm x.2.2.exp x.1.s tot, x.1.C * x.2.2.hi / ct, x.2.2.lo.map (x.1.c / Ct * ·)) : Term),
          fun N => (x.1.d N : ℝ) / od N * ems μ x.1.d x.2.1 N)).map (·.1) := by
      simp only [concatTerms, List.zip_map', List.map_map]
      rfl
    rw [Holds, Cert.of, hκ, concatκ, hT]
    refine within_terms hr hmax _ (List.forall₂_map_left_iff.mpr (List.forall₂_map_right_iff.mpr
      (List.forall₂_same.mpr fun x _ z => rfl))) (fun t ht => ?_) (fun t ht N _ _ => ?_)
      fun N hN _ => by rw [(hems N hN).2, List.map_map]; rfl
    · obtain ⟨x, hxL, rfl⟩ := List.mem_map.mp ht
      exact concat_term_within ((hx x hxL).2.mono_N0 (hcN0 x.2.2 (List.mem_map.mpr ⟨x, hxL, rfl⟩)))
        (ems_nonneg μ x.1.d x.2.1) (hc0 x.1 (List.mem_map.mpr ⟨x, hxL, rfl⟩)) hct fun N hN hN0 =>
          let h := hb N hN (hN0'.trans hN0)
          ⟨h.1, h.2.1, h.2.2.1, h.2.2.2 x.1 (List.mem_map.mpr ⟨x, hxL, rfl⟩)⟩
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp ht
      exact mul_nonneg (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) (ems_nonneg μ x.1.d x.2.1 N)
  · have hx : ∀ x ∈ L, DepsHold S x.1.d x.2.1 x.2.2.deps ∧ VecMeas (fun _ => ‹_›) x.1.d x.2.1 := fun x hxL =>
      ((hL x hxL).2 (hst hasm x hxL)).2
    simp only [Cert.of, hlaw]
    refine ⟨lawHolds_unknown _ _ _ _ _, n.facts_of_outMeas (ins := L.map fun x => (x.1.d, x.2.1))
      (fun N _ h => ?_) ?_⟩
    · refine measurable_catExec (vs := L.map (·.2.1)) N ?_
      rw [List.map_map, List.forall₂_map_left_iff, List.forall₂_map_right_iff]
      exact List.forall₂_same.mpr fun x hxL => h (x.1.d, x.2.1) (List.mem_map.mpr ⟨x, hxL, rfl⟩)
    · rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
      exact List.forall₂_same.mpr fun x hxL => hx x hxL

/-! ### Non-vacuity -/

section witness

/-- On one point, `d N ≠ 0` entries equal to `f N` with `f N² ∈ [lo, hi] N^(2 val e)` hold `(e; lo, hi)` from 1, no
    law claimed, a function of no draw. -/
theorem const_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → d N ≠ 0) {e : Exp} {hi lo : ℝ} (hlo : 0 < lo) (f : ℝ → ℝ) (hf : ∀ N : ℝ, 1 ≤ N →
      lo * N ^ (2 * val wA (fun _ => 1) e) ≤ f N ^ 2 ∧ f N ^ 2 ≤ hi * N ^ (2 * val wA (fun _ => 1) e)) :
    ConcF wA (fun _ => 1) asm S (Measure.dirac ()) d (fun N _ _ => f N) ⟨e, hi, some lo, 1, [], {}, some []⟩ := by
  refine ⟨fun _ => ⟨fun N _ => Integrable.of_finite, fun l hl => by cases hl; exact hlo, fun N hN _ => ?_⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S _ [] fun N _ => f N, fun _ _ => measurable_const⟩⟩
  simp only [ems, integral_dirac, ms_const (hd N hN)]
  exact ⟨(hf N hN).2, fun l hl => by cases hl; exact (hf N hN).1⟩

/-- `N^k` (width^k, exact) on `d N ≠ 0` entries of one point. -/
theorem pow_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → d N ≠ 0) (k : ℚ) :
    ConcF wA (fun _ => 1) asm S (Measure.dirac ()) d (fun N _ _ => N ^ (k : ℝ))
      ⟨Mlp2.width k, 1, some 1, 1, [], {}, some []⟩ :=
  const_concF asm S hd one_pos _ fun N hN => by
    rw [val_wwidth, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith), one_mul, mul_comm]
    norm_num

/-- The witness layout: two parts of `⌈N⌉` entries side by side. -/
theorem twoCeil (N : ℝ) : 2 * ⌈N⌉₊ = ([fun N : ℝ => ⌈N⌉₊, fun N : ℝ => ⌈N⌉₊].map (· N)).sum := by simp [two_mul]

/-- The witness node: `depth_push` of tensor 1 onto tensor 0, both of `⌈N⌉` entries (`L = 1`). -/
noncomputable def pushWitness : Node Unit :=
  { op := ⟨{ kind := "depth_push" }, [0, 1], none, {}⟩
    exec := catExec [fun N => ⌈N⌉₊, fun N => ⌈N⌉₊] (fun N => 2 * ⌈N⌉₊) fun N => Fin.cast (twoCeil N)
    κ := pushκ 1 1
    law := fun _ => {} }

/-- **`Pre.depthPushAppend` is satisfiable with a nonzero exponent**: pushing `N` onto a one-entry stack of `N`
    (`L = 1`) holds two-sided `(width¹; 1/2, 1)`. -/
theorem depthPush_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N ^ ((1 : ℚ) : ℝ), fun N _ _ => N ^ ((1 : ℚ) : ℝ)]⟩
    let cs : List Cert := [⟨Mlp2.width 1, 1, some 1, 1, [], {}, some []⟩, ⟨Mlp2.width 1, 1, some 1, 1, [], {}, some []⟩]
    Pre.depthPushAppend 1 1 wA (fun _ => 1) asm S pushWitness (Measure.dirac ()) ins (fun N => 2 * ⌈N⌉₊) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c) (ins.dims.zip ins.vals) cs ∧
      ∃ c, pushWitness.certify cs = some c ∧ c.hi = 1 ∧ c.lo = some (1 / 2) := by
  intro d ins cs
  refine ⟨⟨d, d, _, _, _, rfl, rfl, fun N => (finCongr (twoCeil N)).bijective, rfl, rfl, rfl, rfl, one_pos,
    fun N hN _ => ⟨by show 0 < 2 * ⌈N⌉₊; have := Nat.ceil_pos.mpr (by linarith : (0 : ℝ) < N); omega,
      by simp [d]⟩⟩,
    .cons (pow_concF asm S (fun _ => ceil_ne_zero) 1) (.cons (pow_concF asm S (fun _ => ceil_ne_zero) 1)
      .nil), ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (pushWitness.rule.rule [Mlp2.width 1, Mlp2.width 1]).isSome = true by decide +kernel)
  have hf : pushWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  simp [Cert.of, pushWitness, pushκ, cs]
  norm_num

/-- The witness parts: `⌈N⌉ ∈ [1, 2] N` entries of size width¹ (the dominant) and one entry of fixed size. -/
noncomputable def catParts : List CatPart :=
  [⟨fun N => ⌈N⌉₊, Mlp2.width 1, 1, 2⟩, ⟨fun _ => 1, Exp.one, 1, 1⟩]

/-- The witness layout: the width part, then the fixed one. -/
theorem ceilOne (N : ℝ) : ⌈N⌉₊ + 1 = ((catParts.map (·.d)).map (· N)).sum := by simp [catParts]

/-- The witness node: `concat` of tensors 0 and 1 (input sizes width¹ and 1), `concatκ` with the output in
    `[1, 3] N`. -/
noncomputable def concatWitness : Node Unit :=
  { op := ⟨{ kind := "concat", inputSizes := [Mlp2.width 1, Exp.one] }, [0, 1], none, {}⟩
    exec := catExec (catParts.map (·.d)) (fun N => ⌈N⌉₊ + 1) fun N => Fin.cast (ceilOne N)
    κ := concatκ catParts (Mlp2.width 1) 1 3 1
    law := fun _ => {} }

/-- **`Pre.concatParts` is satisfiable with a nonzero exponent and the size correction exercised**: `N` on `⌈N⌉`
    entries next to one entry `N^(3/2)` hold two-sided `(width¹; 2/3, 3)`: the fixed part's share `1/(⌈N⌉ + 1)` takes
    its width^(3/2) to width^(3/2 + 0/2 − 1/2) = width¹, so both parts' terms are dominant. -/
theorem concat_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let ins : Inputs Unit := ⟨catParts.map (·.d), [fun N _ _ => N ^ ((1 : ℚ) : ℝ), fun N _ _ => N ^ ((3 / 2 : ℚ) : ℝ)]⟩
    let cs : List Cert :=
      [⟨Mlp2.width 1, 1, some 1, 1, [], {}, some []⟩, ⟨Mlp2.width (3 / 2), 1, some 1, 1, [], {}, some []⟩]
    Pre.concatParts catParts (Mlp2.width 1) 1 3 1 wA (fun _ => 1) asm S concatWitness (Measure.dirac ()) ins
        (fun N => ⌈N⌉₊ + 1) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c) (ins.dims.zip ins.vals) cs ∧
      ∃ c, concatWitness.certify cs = some c ∧ c.hi = 3 ∧ c.lo = some (2 / 3) := by
  intro ins cs
  have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
  refine ⟨⟨fun N => Fin.cast (ceilOne N), rfl, rfl, rfl, by rfl, fun N => (finCongr (ceilOne N)).bijective,
    rfl, rfl, rfl, rfl, one_pos, by simp [catParts], fun N hN _ => ?_⟩,
    .cons (pow_concF asm S (fun _ => ceil_ne_zero) 1) (.cons (pow_concF asm S (fun _ _ => one_ne_zero) _) .nil),
    ?_⟩
  · have h1 := Nat.le_ceil N
    have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
    simp only [hv, val_one, Real.rpow_one, Real.rpow_zero, catParts, List.mem_cons, List.not_mem_nil, or_false,
      forall_eq_or_imp, forall_eq, Nat.cast_add, Nat.cast_one]
    refine ⟨by omega, by linarith, by linarith, ⟨by linarith, by linarith⟩, by norm_num, by norm_num⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (concatWitness.rule.rule [Mlp2.width 1, Mlp2.width (3 / 2)]).isSome = true by decide +kernel)
  have hf : concatWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width (3 / 2)] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_⟩
  have h0 : concatTerm (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width 1) = Mlp2.width 1 := by decide +kernel
  have h1 : concatTerm (Mlp2.width (3 / 2)) Exp.one (Mlp2.width 1) = Mlp2.width 1 := by decide +kernel
  have hself := (le_true_iff (Mlp2.width 1) (Mlp2.width 1)).mpr fun _ => le_rfl
  simp [Cert.of, concatWitness, concatκ, concatTerms, catParts, termsκ, termsLo, termsDom, h0, h1, hself, cs]
  norm_num

end witness

end TensorEngine.AbsInt
