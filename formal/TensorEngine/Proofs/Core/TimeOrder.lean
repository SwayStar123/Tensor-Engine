/- Soundness of `Core/TimeOrder.lean`: a `Lead` bounds a quantity uniformly over every batch B ≥ 1 once the run has
   enough steps, and `sum`, `mul`, `square`, `div` preserve it. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Data.Finset.Max
import TensorEngine.Core.TimeOrder

namespace TensorEngine.Core.Time

/-- B^batch · K^steps. -/
noncomputable def Order.val (x : Order) (B K : ℝ) : ℝ := B ^ (x.batch : ℝ) * K ^ (x.steps : ℝ)

/-- `P` at every batch B ≥ 1 and every step count from some K₀ ≥ 1 on. -/
def Late (P : ℝ → ℝ → Prop) : Prop := ∃ K₀ ≥ 1, ∀ B ≥ 1, ∀ K ≥ K₀, P B K

/-- `f` is of the order and sign `l` names: between two positive multiples of its order for a strict sign, at most a
    multiple of it else. -/
def Reads (f : ℝ → ℝ → ℝ) (l : Lead) : Prop :=
  match l.sign with
  | .pos => ∃ a > 0, ∃ b, Late fun B K => a * l.order.val B K ≤ f B K ∧ f B K ≤ b * l.order.val B K
  | .neg => ∃ a > 0, ∃ b, Late fun B K => a * l.order.val B K ≤ -f B K ∧ -f B K ≤ b * l.order.val B K
  | .nonneg => ∃ b, Late fun B K => 0 ≤ f B K ∧ f B K ≤ b * l.order.val B K
  | .unknown => ∃ b, Late fun B K => |f B K| ≤ b * l.order.val B K

theorem Late.and {P Q : ℝ → ℝ → Prop} (hp : Late P) (hq : Late Q) : Late fun B K => P B K ∧ Q B K := by
  obtain ⟨p, hp, h⟩ := hp
  obtain ⟨q, _, k⟩ := hq
  exact ⟨max p q, hp.trans (le_max_left ..), fun B hB K hK =>
    ⟨h B hB K ((le_max_left ..).trans hK), k B hB K ((le_max_right ..).trans hK)⟩⟩

theorem Late.mono {P Q : ℝ → ℝ → Prop} (h : Late P) (f : ∀ B ≥ 1, ∀ K ≥ 1, P B K → Q B K) : Late Q := by
  obtain ⟨p, hp, h⟩ := h
  exact ⟨p, hp, fun B hB K hK => f B hB K (hp.trans hK) (h B hB K hK)⟩

theorem Order.val_pos (x : Order) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) : 0 < x.val B K := by
  unfold val
  positivity

theorem Order.le_val {x y : Order} (h : x.le y = true) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) :
    x.val B K ≤ y.val B K := by
  simp only [le, Bool.and_eq_true, decide_eq_true_eq] at h
  unfold val
  exact mul_le_mul (Real.rpow_le_rpow_of_exponent_le hB (by exact_mod_cast h.1))
    (Real.rpow_le_rpow_of_exponent_le hK (by exact_mod_cast h.2)) (by positivity) (by positivity)

theorem Order.below_val {x y : Order} (h : x.below y = true) {ε : ℝ} (hε : 0 < ε) :
    Late fun B K => x.val B K ≤ ε * y.val B K := by
  simp only [below, Bool.and_eq_true, decide_eq_true_eq] at h
  have hd : (x.steps : ℝ) - y.steps < 0 := sub_neg.mpr (by exact_mod_cast h.2)
  refine ⟨max 1 (ε ^ ((x.steps : ℝ) - y.steps)⁻¹), le_max_left .., fun B hB K hK => ?_⟩
  have hK' : 0 < K := zero_lt_one.trans_le ((le_max_left ..).trans hK)
  have hk := (Real.rpow_inv_le_iff_of_neg hε hK' hd).mp ((le_max_right ..).trans hK)
  rw [Real.rpow_sub hK', div_le_iff₀ (by positivity)] at hk
  dsimp only [val]
  rw [mul_left_comm ε]
  exact mul_le_mul (Real.rpow_le_rpow_of_exponent_le hB (by exact_mod_cast h.1)) hk (by positivity) (by positivity)

private def Sgn.Lower (s : Sgn) (a f : ℝ) : Prop :=
  match s with
  | .pos => a ≤ f
  | .neg => a ≤ -f
  | .nonneg => 0 ≤ f
  | .unknown => True

private theorem reads_iff {f : ℝ → ℝ → ℝ} {x : Lead} :
    Reads f x ↔ ∃ a > 0, ∃ b > 0, Late fun B K =>
      x.sign.Lower (a * x.order.val B K) (f B K) ∧ |f B K| ≤ b * x.order.val B K := by
  constructor
  · intro h
    cases hs : x.sign <;> simp only [Reads, hs, Sgn.Lower] at h ⊢
    · obtain ⟨a, ha, b, h⟩ := h
      refine ⟨a, ha, max 1 b, by positivity, h.mono fun B hB K hK ⟨lo, hi⟩ => ⟨lo, ?_⟩⟩
      have hv := x.order.val_pos hB hK
      rw [abs_of_nonneg ((mul_pos ha hv).le.trans lo)]
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) hv.le)
    · obtain ⟨a, ha, b, h⟩ := h
      refine ⟨a, ha, max 1 b, by positivity, h.mono fun B hB K hK ⟨lo, hi⟩ => ⟨lo, ?_⟩⟩
      have hv := x.order.val_pos hB hK
      rw [← abs_neg, abs_of_nonneg ((mul_pos ha hv).le.trans lo)]
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) hv.le)
    · obtain ⟨b, h⟩ := h
      refine ⟨1, one_pos, max 1 b, by positivity, h.mono fun B hB K hK ⟨lo, hi⟩ => ⟨lo, ?_⟩⟩
      rw [abs_of_nonneg lo]
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) (x.order.val_pos hB hK).le)
    · obtain ⟨b, h⟩ := h
      refine ⟨1, one_pos, max 1 b, by positivity, h.mono fun B hB K hK hi => ⟨trivial, ?_⟩⟩
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) (x.order.val_pos hB hK).le)
  · rintro ⟨a, ha, b, _, h⟩
    cases hs : x.sign <;> simp only [Reads, hs, Sgn.Lower] at h ⊢
    · exact ⟨a, ha, b, h.mono fun _ _ _ _ ⟨lo, hi⟩ => ⟨lo, (le_abs_self _).trans hi⟩⟩
    · exact ⟨a, ha, b, h.mono fun _ _ _ _ ⟨lo, hi⟩ => ⟨lo, (neg_le_abs _).trans hi⟩⟩
    · exact ⟨b, h.mono fun _ _ _ _ ⟨lo, hi⟩ => ⟨lo, (le_abs_self _).trans hi⟩⟩
    · exact ⟨b, h.mono fun _ _ _ _ h => h.2⟩

theorem Reads.positive {f : ℝ → ℝ → ℝ} {o : Order} (h : Reads f ⟨o, .pos⟩) :
    Late fun B K => 0 < f B K := by
  obtain ⟨a, ha, _, hb⟩ := h
  exact hb.mono fun B hB K hK e => (mul_pos ha (o.val_pos hB hK)).trans_le e.1

theorem Reads.upper {f : ℝ → ℝ → ℝ} {x : Lead} (h : Reads f x) :
    ∃ b > 0, Late fun B K => |f B K| ≤ b * x.order.val B K := by
  obtain ⟨_, _, b, hb, e⟩ := reads_iff.mp h
  exact ⟨b, hb, e.mono fun _ _ _ _ he => he.2⟩

theorem Reads.lower {f : ℝ → ℝ → ℝ} {x : Lead} (h : Reads f x) (he : x.sign.exact) :
    ∃ a > 0, Late fun B K => a * x.order.val B K ≤ |f B K| := by
  rcases x with ⟨o,s⟩
  cases s
  · obtain ⟨a, ha, _, hb⟩ := h
    exact ⟨a, ha, hb.mono fun _ _ _ _ e => e.1.trans (le_abs_self _)⟩
  · obtain ⟨a, ha, _, hb⟩ := h
    exact ⟨a, ha, hb.mono fun _ _ _ _ e => e.1.trans (neg_le_abs _)⟩
  all_goals contradiction

namespace Lead

/-- An excluded term lies below an exact survivor: take a witness of maximal step degree. -/
private theorem dominated {ts : List Lead} {t : Lead} (ht : t ∈ ts) (hs : t ∉ survivors ts) :
    ∃ u ∈ survivors ts, u.sign.exact = true ∧ t.order.below u.order = true := by
  let ws := ts.toFinset.filter fun u => u.sign.exact ∧ t.order.below u.order
  have hn : ws.Nonempty := by
    by_contra h
    apply hs
    refine List.mem_filter.mpr ⟨ht, ?_⟩
    simp only [Bool.not_eq_true', List.any_eq_false, Bool.and_eq_true]
    exact fun u hu he => h ⟨u, Finset.mem_filter.mpr ⟨List.mem_toFinset.mpr hu, he⟩⟩
  obtain ⟨u, hu, hmax⟩ := ws.exists_max_image (·.order.steps) hn
  obtain ⟨hu, he, hb⟩ := Finset.mem_filter.mp hu
  refine ⟨u, List.mem_filter.mpr ⟨List.mem_toFinset.mp hu, ?_⟩, he, hb⟩
  simp only [Bool.not_eq_true', List.any_eq_false, Bool.and_eq_true]
  rintro v hv ⟨hv', h⟩
  simp only [Order.below, Bool.and_eq_true, decide_eq_true_eq] at hb h
  apply h.2.not_ge
  apply hmax v
  refine Finset.mem_filter.mpr ⟨List.mem_toFinset.mpr hv, hv', ?_⟩
  simpa only [Order.below, Bool.and_eq_true, decide_eq_true_eq] using ⟨hb.1.trans h.1, hb.2.trans h.2⟩

private theorem fold_top {ts : List Lead} {t : Lead} {o : Order}
    (h : ts.foldlM (fun x u => top x u.order) t.order = .ok o) :
    (∃ u ∈ t :: ts, u.order = o) ∧ ∀ u ∈ t :: ts, u.order.le o = true := by
  induction ts generalizing t with
  | nil =>
    simp [List.foldlM, pure, Except.pure] at h
    simp [Order.le, ← h]
  | cons u ts ih =>
    rw [List.foldlM] at h
    unfold top at h
    split at h
    · rename_i htu
      obtain ⟨⟨w, hw, hw'⟩, hall⟩ := ih (t := u) h
      refine ⟨⟨w, List.mem_cons_of_mem _ hw, hw'⟩, List.forall_mem_cons.mpr ⟨?_, hall⟩⟩
      have hu := hall u List.mem_cons_self
      simp only [Order.le, Bool.and_eq_true, decide_eq_true_eq] at htu hu ⊢
      exact ⟨htu.1.trans hu.1, htu.2.trans hu.2⟩
    split at h
    · rename_i hut
      obtain ⟨⟨w, hw, hw'⟩, hall⟩ := ih (t := t) h
      obtain ⟨ht, hts⟩ := List.forall_mem_cons.mp hall
      refine ⟨⟨w, by grind, hw'⟩, ?_⟩
      simp only [List.forall_mem_cons]
      refine ⟨ht, ?_, hts⟩
      simp only [Order.le, Bool.and_eq_true, decide_eq_true_eq] at hut ht ⊢
      exact ⟨hut.1.trans ht.1, hut.2.trans ht.2⟩
    contradiction

private theorem sum_upper {fs : List (ℝ → ℝ → ℝ)} {ts : List Lead} (h : List.Forall₂ Reads fs ts)
    {o : Order} (ho : ∀ t ∈ ts, t.order.le o = true) :
    ∃ b > 0, Late fun B K => |(fs.map fun f => f B K).sum| ≤ b * o.val B K := by
  induction h with
  | nil =>
    refine ⟨1, one_pos, 1, le_rfl, fun B hB K hK => ?_⟩
    simpa using (o.val_pos hB hK).le
  | @cons f t fs ts hf _ ih =>
    obtain ⟨ht, hts⟩ := List.forall_mem_cons.mp ho
    obtain ⟨_, _, b, hb, h⟩ := reads_iff.mp hf
    obtain ⟨c, hc, k⟩ := ih hts
    refine ⟨b + c, add_pos hb hc, (h.and k).mono ?_⟩
    rintro B hB K hK ⟨⟨_, up⟩, rest⟩
    simp only [List.map_cons, List.sum_cons, add_mul]
    exact (abs_add_le ..).trans (add_le_add
      (up.trans (mul_le_mul_of_nonneg_left (Order.le_val ht hB hK) hb.le)) rest)

/-- In the common sign direction, charge the discarded terms to the sum of *all* exact survivor orders.
    This also covers a nonnegative sum whose largest order has no strictly positive witness. -/
private theorem sum_lower {fs : List (ℝ → ℝ → ℝ)} {ts : List Lead} (h : List.Forall₂ Reads fs ts)
    {d : ℝ} (hd : |d| = 1) (hs : ∀ t ∈ survivors ts, ∀ a f : ℝ, t.sign.Lower a f →
      (if t.sign.exact then a else 0) ≤ d * f) :
    ∃ a > 0, Late fun B K =>
      0 ≤ d * (fs.map fun f => f B K).sum ∧ ∀ t ∈ survivors ts, t.sign.exact = true →
        a * t.order.val B K ≤ d * (fs.map fun f => f B K).sum := by
  let w (B K : ℝ) (t : Lead) := if t ∈ survivors ts ∧ t.sign.exact then t.order.val B K else 0
  let M (B K : ℝ) := (ts.map (w B K)).sum
  have hw {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) (us : List Lead) : ∀ x ∈ us.map (w B K), 0 ≤ x := by
    intro x hx
    obtain ⟨t, _, rfl⟩ := List.mem_map.mp hx
    unfold w
    split
    · exact (t.order.val_pos hB hK).le
    · exact le_rfl
  have hm {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) (u : Lead) (hu : u ∈ survivors ts) (he : u.sign.exact) :
      u.order.val B K ≤ M B K := by
    apply List.single_le_sum (hw hB hK ts)
    exact List.mem_map.mpr ⟨u, (List.mem_filter.mp hu).1, by simp [w, hu, he]⟩
  have bound {gs us} (hr : List.Forall₂ Reads gs us) (sub : us ⊆ ts) :
      ∃ a > 0, ∀ ε > 0, Late fun B K =>
        a * (us.map (w B K)).sum ≤ d * (gs.map fun f => f B K).sum + ε * M B K := by
    induction hr with
    | nil =>
      refine ⟨1, one_pos, fun ε hε => ⟨1, le_rfl, fun B hB K hK => ?_⟩⟩
      simpa using mul_nonneg hε.le (show 0 ≤ M B K from List.sum_nonneg (hw hB hK ts))
    | @cons f t gs us hf _ ih =>
      obtain ⟨a, ha, b, hb, k⟩ := reads_iff.mp hf
      obtain ⟨c, hc, rest⟩ := ih (fun _ hx => sub (List.mem_cons_of_mem _ hx))
      refine ⟨min a c, lt_min ha hc, fun ε hε => ?_⟩
      have hh : Late fun B K => a * w B K t ≤ d * f B K + ε / 2 * M B K := by
        by_cases ht : t ∈ survivors ts
        · refine k.mono fun B hB K hK ⟨lo, _⟩ => ?_
          have hsign := hs t ht _ _ lo
          have hM : 0 ≤ M B K := List.sum_nonneg (hw hB hK ts)
          apply le_add_of_le_of_nonneg _ (mul_nonneg (half_pos hε).le hM)
          simpa [w, ht, mul_ite] using hsign
        · obtain ⟨u, hu, he, hl⟩ := dominated (sub List.mem_cons_self) ht
          have ha' := Order.below_val hl (div_pos (half_pos hε) hb)
          refine (k.and ha').mono fun B hB K hK ⟨⟨_, up⟩, small⟩ => ?_
          have hu' : |d * f B K| ≤ ε / 2 * M B K := by
            rw [abs_mul, hd, one_mul]
            apply up.trans
            apply (mul_le_mul_of_nonneg_left small hb.le).trans
            rw [← mul_assoc, mul_div_cancel₀ _ hb.ne']
            exact mul_le_mul_of_nonneg_left (hm hB hK u hu he) (half_pos hε).le
          simp only [w, ht, false_and, ite_false, mul_zero]
          exact neg_le_iff_add_nonneg'.mp ((neg_le_abs _).trans hu')
      refine (hh.and (rest _ (half_pos hε))).mono ?_
      rintro B hB K hK ⟨head, tail⟩
      simp only [List.map_cons, List.sum_cons, mul_add]
      have ht := mul_le_mul_of_nonneg_right (min_le_left a c)
        (hw hB hK [t] _ (List.mem_map_of_mem List.mem_cons_self))
      have hu := mul_le_mul_of_nonneg_right (min_le_right a c) (List.sum_nonneg (hw hB hK us))
      linarith only [ht, hu, head, tail]
  obtain ⟨a, ha, hk⟩ := bound h (fun _ hx => hx)
  refine ⟨a / 2, half_pos ha, (hk _ (half_pos ha)).mono fun B hB K hK hbk => ?_⟩
  have hp : a / 2 * M B K ≤ d * (fs.map fun f => f B K).sum := by
    change a * M B K ≤ _ + _ at hbk
    linarith only [hbk]
  exact ⟨(mul_nonneg (half_pos ha).le (List.sum_nonneg (hw hB hK ts))).trans hp,
    fun t ht he => (mul_le_mul_of_nonneg_left (hm hB hK t ht he) (half_pos ha).le).trans hp⟩

end Lead

/-- The sum of `fs`, each read by the term at its place, is read by `Lead.sum`. -/
theorem Lead.sum_reads {fs : List (ℝ → ℝ → ℝ)} {ts : List Lead} (h : List.Forall₂ Reads fs ts) {l : Lead}
    (hl : Lead.sum ts = .ok l) : Reads (fun B K => (fs.map fun f => f B K).sum) l := by
  obtain ⟨o, ⟨w, hw, he⟩, ho, rfl⟩ :
      ∃ o, (∃ w ∈ survivors ts, w.order = o) ∧ (∀ t ∈ survivors ts, t.order.le o = true) ∧
        l = ⟨o, sumSign o (survivors ts)⟩ := by
    unfold sum at hl
    cases hs : survivors ts with
    | nil => simp [hs] at hl
    | cons t us =>
      cases hf : us.foldlM (fun x u => top x u.order) t.order with
      | error => simp [hs, hf, bind, Except.bind] at hl
      | ok o =>
        obtain ⟨hw, ho⟩ := fold_top hf
        exact ⟨o, hw, ho, by simpa [hs, hf, bind, Except.bind, pure, Except.pure] using hl.symm⟩
  have hall (t : Lead) (ht : t ∈ ts) : t.order.le o = true := by
    by_cases hs : t ∈ survivors ts
    · exact ho t hs
    obtain ⟨u, hu, _, hl⟩ := dominated ht hs
    have hut := ho u hu
    simp only [Order.below, Order.le, Bool.and_eq_true, decide_eq_true_eq] at hl hut ⊢
    exact ⟨hl.1.trans hut.1, hl.2.le.trans hut.2⟩
  obtain ⟨b, hb, up⟩ := sum_upper h hall
  apply reads_iff.mpr
  dsimp only [sumSign]
  split
  · rename_i hn
    simp only [List.all_eq_true, beq_iff_eq] at hn
    obtain ⟨a, ha, lo⟩ := sum_lower h (d := -1) (by simp) (by
      intro t ht
      simp [hn t ht, Sgn.Lower, Sgn.exact])
    refine ⟨a, ha, b, hb, (lo.and up).mono fun B _ K _ ⟨⟨_, low⟩, hi⟩ => ⟨?_, hi⟩⟩
    simpa [he, Sgn.Lower] using low w hw (by simp [hn w hw, Sgn.exact])
  split
  · rename_i hp
    simp only [List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at hp
    obtain ⟨a, ha, lo⟩ := sum_lower h (d := 1) (by simp) (by
      intro t ht
      rcases hp t ht with hs | hs <;> simp [hs, Sgn.Lower, Sgn.exact])
    refine ⟨a, ha, b, hb, (lo.and up).mono fun B _ K _ ⟨⟨pos, low⟩, hi⟩ => ⟨?_, hi⟩⟩
    split
    · rename_i hw'
      simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at hw'
      obtain ⟨t, ht, hto, hs⟩ := hw'
      simpa [hto, Sgn.Lower] using low t ht (by simp [hs, Sgn.exact])
    · simpa [Sgn.Lower] using pos
  · exact ⟨1, one_pos, b, hb, up.mono fun _ _ _ _ hi => ⟨trivial, hi⟩⟩

theorem Lead.mul_reads {f g : ℝ → ℝ → ℝ} {x y : Lead} (hf : Reads f x) (hg : Reads g y) :
    Reads (fun B K => f B K * g B K) (x.mul y) := by
  obtain ⟨a, ha, b, hb, h⟩ := reads_iff.mp hf
  obtain ⟨c, hc, d, hd, k⟩ := reads_iff.mp hg
  refine reads_iff.mpr ⟨a * c, mul_pos ha hc, b * d, mul_pos hb hd, (h.and k).mono ?_⟩
  rintro B hB K hK ⟨⟨lf, uf⟩, lg, ug⟩
  have he : (x.order.add y.order).val B K = x.order.val B K * y.order.val B K := by
    simp only [Order.val, Order.add, Rat.cast_add, Real.rpow_add (zero_lt_one.trans_le hB),
      Real.rpow_add (zero_lt_one.trans_le hK)]
    exact mul_mul_mul_comm ..
  dsimp only [mul]
  rw [he, mul_mul_mul_comm a, mul_mul_mul_comm b, abs_mul]
  have hx := (mul_pos ha (x.order.val_pos hB hK)).le
  have hy := (mul_pos hc (y.order.val_pos hB hK)).le
  refine ⟨?_, mul_le_mul uf ug (abs_nonneg _) ((abs_nonneg _).trans uf)⟩
  cases hs : x.sign <;> cases ht : y.sign <;> simp [hs, ht, Sgn.Lower, Sgn.mul] at lf lg ⊢
  · exact mul_le_mul lf lg hy (hx.trans lf)
  · simpa using mul_le_mul lf lg hy (hx.trans lf)
  · exact mul_nonneg (hx.trans lf) lg
  · simpa using mul_le_mul lf lg hy (hx.trans lf)
  · simpa using mul_le_mul lf lg hy (hx.trans lf)
  · exact mul_nonneg lf (hy.trans lg)
  · exact mul_nonneg lf lg

theorem Lead.square_reads {f : ℝ → ℝ → ℝ} {x : Lead} (hf : Reads f x) :
    Reads (fun B K => f B K ^ 2) x.square := by
  have h := mul_reads hf hf
  obtain ⟨o, s⟩ := x
  cases s <;> simp only [square, mul, Sgn.square, Sgn.mul, Order.smul, Order.add, two_mul, sq] at h ⊢
  · exact h
  · exact h
  · exact h
  · obtain ⟨b, hb⟩ := h
    exact ⟨b, hb.mono fun _ _ _ _ hi => ⟨mul_self_nonneg _, (le_abs_self _).trans hi⟩⟩

theorem Lead.div_reads {f g : ℝ → ℝ → ℝ} {x y z : Lead} (hf : Reads f x) (hg : Reads g y) (h : x.div y = .ok z) :
    Reads (fun B K => f B K / g B K) z := by
  unfold div at h
  split at h
  case isFalse => contradiction
  rename_i hy
  cases h
  have hi : Reads (fun B K => (g B K)⁻¹) ⟨⟨-y.order.batch, -y.order.steps⟩, y.sign⟩ := by
    obtain ⟨a, ha, b, hb, k⟩ := reads_iff.mp hg
    refine reads_iff.mpr ⟨b⁻¹, inv_pos.mpr hb, a⁻¹, inv_pos.mpr ha, k.mono ?_⟩
    rintro B hB K hK ⟨lo, up⟩
    have hv : Order.val ⟨-y.order.batch, -y.order.steps⟩ B K = (y.order.val B K)⁻¹ := by
      simp only [Order.val, Rat.cast_neg, Real.rpow_neg (zero_le_one.trans hB),
        Real.rpow_neg (zero_le_one.trans hK), mul_inv]
    dsimp only
    rw [hv, ← mul_inv, ← mul_inv, abs_inv]
    have hp := mul_pos ha (y.order.val_pos hB hK)
    cases hs : y.sign <;> simp only [hs, Sgn.exact, Sgn.Lower] at hy lo ⊢
    · exact ⟨inv_anti₀ (hp.trans_le lo) ((le_abs_self _).trans up), inv_anti₀ hp (lo.trans (le_abs_self _))⟩
    · rw [← inv_neg]
      exact ⟨inv_anti₀ (hp.trans_le lo) ((neg_le_abs _).trans up), inv_anti₀ hp (lo.trans (neg_le_abs _))⟩
    · contradiction
    · contradiction
  simpa only [mul, Order.add, Order.sub, sub_eq_add_neg, div_eq_mul_inv] using mul_reads hf hi

end TensorEngine.Core.Time
