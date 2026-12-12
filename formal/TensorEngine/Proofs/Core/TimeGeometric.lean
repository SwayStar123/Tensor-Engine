/- Clock classes against the horizon and finite geometric tails on those clocks. -/
import Mathlib.Analysis.SpecificLimits.Normed
import TensorEngine.Proofs.Core.TimePoly

namespace TensorEngine.Core.Time

/-- A run of K steps: `P` at every batch B ≥ 1 and every step count from some K₀ on. -/
def LateRun (P : ℝ → ℕ → Prop) : Prop := ∃ K₀ : ℕ, ∀ B ≥ 1, ∀ K ≥ K₀, P B K

/-- `Reads` along whole step counts. -/
def ReadsRun (f : ℝ → ℕ → ℝ) (l : Lead) : Prop := ∃ F : ℝ → ℝ → ℝ, Reads F l ∧ LateRun fun B K => f B K = F B K

theorem Late.run {P : ℝ → ℝ → Prop} (h : Late P) : LateRun fun B n => P B n := by
  obtain ⟨K, _, h⟩ := h
  obtain ⟨n, hn⟩ := exists_nat_ge K
  exact ⟨n, fun B hb m hm => h B hb m (hn.trans (by exact_mod_cast hm))⟩

theorem LateRun.and {P Q : ℝ → ℕ → Prop} (hp : LateRun P) (hq : LateRun Q) :
    LateRun fun B n => P B n ∧ Q B n := by
  obtain ⟨p, hp⟩ := hp
  obtain ⟨q, hq⟩ := hq
  exact ⟨max p q, fun B hb n hn => ⟨hp B hb n (by omega),
    hq B hb n (by omega)⟩⟩

theorem LateRun.mono {P Q : ℝ → ℕ → Prop} (h : LateRun P) (e : ∀ B n, P B n → Q B n) : LateRun Q := by
  obtain ⟨m, hm⟩ := h
  exact ⟨m, fun B hb n hn => e B n (hm B hb n hn)⟩

theorem ReadsRun.replace {f g : ℝ → ℕ → ℝ} {l : Lead} (h : ReadsRun f l)
    (e : LateRun fun B n => g B n = f B n) : ReadsRun g l := by
  obtain ⟨F, hF, he⟩ := h
  exact ⟨F, hF, (e.and he).mono fun _ _ h => h.1.trans h.2⟩

private theorem lift_sum {fs : List (ℝ → ℕ → ℝ)} {ls : List Lead} (h : List.Forall₂ ReadsRun fs ls) :
    ∃ gs, List.Forall₂ Reads gs ls ∧ LateRun fun B n =>
      (fs.map fun f => f B n).sum = (gs.map fun g => g B n).sum := by
  induction h with
  | nil => exact ⟨[], .nil, 0, fun _ _ _ _ => rfl⟩
  | cons h _ ih =>
    obtain ⟨g, hg, he⟩ := h
    obtain ⟨gs, hs, hes⟩ := ih
    exact ⟨g :: gs, .cons hg hs, (he.and hes).mono fun _ _ h => by simp [h.1, h.2]⟩

theorem ReadsRun.sum {fs : List (ℝ → ℕ → ℝ)} {ls : List Lead} (h : List.Forall₂ ReadsRun fs ls) {l : Lead}
    (hl : Lead.sum ls = .ok l) : ReadsRun (fun B n => (fs.map fun f => f B n).sum) l := by
  obtain ⟨gs, hs, he⟩ := lift_sum h
  exact ⟨_, Lead.sum_reads hs hl, he⟩

@[simp] theorem zero_val (B K : ℝ) : Order.zero.val B K = 1 := by simp [Order.val, Order.zero]

variable {r s u : ℝ → ℝ → ℝ} {x y z : Order}

private theorem dominates (hr : Reads r ⟨x, .pos⟩) (hs : Reads s ⟨y, .pos⟩) (hy : y.le x)
    (hu : Late fun B K => r B K ≤ u B K ∧ u B K ≤ r B K + s B K) : Reads u ⟨x, .pos⟩ := by
  obtain ⟨a, ha, b, hr⟩ := hr
  obtain ⟨_, _, d, hs⟩ := hs
  refine ⟨a, ha, b + |d|, (hu.and (hr.and hs)).mono fun B hb K hk h => ?_⟩
  refine ⟨h.2.1.1.trans h.1.1, h.1.2.trans ?_⟩
  rw [add_mul]
  exact add_le_add h.2.1.2 (h.2.2.2.trans (mul_le_mul (le_abs_self d) (Order.le_val hy hb hk)
    (y.val_pos hb hk).le (abs_nonneg _)))

private theorem reads_top (hr : Reads r ⟨x, .pos⟩) (hs : Reads s ⟨y, .pos⟩) (ht : top x y = .ok z)
    (hu : Late fun B K => max (r B K) (s B K) ≤ u B K ∧ u B K ≤ r B K + s B K) : Reads u ⟨z, .pos⟩ := by
  unfold top at ht
  split_ifs at ht with h h'
  · cases ht
    exact dominates hs hr h (hu.mono fun _ _ _ _ e => ⟨(le_max_right ..).trans e.1, e.2.trans_eq (add_comm ..)⟩)
  · cases ht
    exact dominates hr hs h' (hu.mono fun _ _ _ _ e => ⟨(le_max_left ..).trans e.1, e.2⟩)

/-- Ratio bounded away from zero, gap of known order. -/
structure Memory (r : ℝ → ℝ → ℝ) (x : Order) : Prop where
  ratio : Reads r ⟨.zero, .pos⟩
  gap : Reads (fun B K => 1 - r B K) ⟨x, .pos⟩

theorem Memory.mul (hr : Memory r x) (hs : Memory s y) (ht : top x y = .ok z) :
    Memory (fun B K => r B K * s B K) z := by
  have he : (Lead.mk .zero .pos).mul ⟨.zero, .pos⟩ = ⟨.zero,.pos⟩ := by decide +kernel
  refine ⟨he ▸ Lead.mul_reads hr.ratio hs.ratio, reads_top hr.gap hs.gap ht ?_⟩
  refine ((hr.ratio.positive.and hs.ratio.positive).and (hr.gap.positive.and hs.gap.positive)).mono ?_
  rintro B _ K _ ⟨⟨a,b⟩,c,d⟩
  exact ⟨max_le (by nlinarith) (by nlinarith), by nlinarith⟩

open Finset

noncomputable def geometric (r : ℝ) (L n : ℕ) := ∑ i ∈ range (n-L), r ^ (L+i)

/-- For m = n-L, S = 1 + … + r^(m-1) ≥ m r^m. Thus 1 = S(1-r) + r^m ≤ S((1-r) + 1/m). -/
private theorem geometric_bounds {r : ℝ} (hr : 0 < r) (hr' : r ≤ 1) {L n : ℕ} (hn : 2*L < n) :
    r ^ L / 3 ≤ geometric r L n * max (1-r) (n : ℝ)⁻¹ ∧
    geometric r L n * max (1-r) (n : ℝ)⁻¹ ≤ 1 := by
  let m := n-L
  let S := ∑ i ∈ range m, r ^ i
  have hS : 0 ≤ S := sum_nonneg fun _ _ => by positivity
  have hl : m * r ^ m ≤ S := by
    simpa [S] using (sum_le_sum (s := range m) (f := fun _ => r ^ m) (g := fun i => r ^ i)
      fun i hi => pow_le_pow_of_le_one hr.le hr' (mem_range.mp hi).le)
  have hu : S ≤ (m : ℝ) := by
    simpa [S] using (sum_le_sum (s := range m) (f := fun i => r ^ i) (g := fun _ => (1 : ℝ))
      fun _ _ => pow_le_one₀ hr.le hr')
  have hp : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hn' : (n : ℝ) ≤ 2*m := by exact_mod_cast (show n ≤ 2*m by omega)
  have eq : S * (1-r) = 1 - r ^ m := geom_sum_mul_neg r m
  have e : geometric r L n = r ^ L * S := by simp [geometric, S, m, pow_add, Finset.mul_sum]
  rw [e, mul_assoc]
  have hle : r ^ m ≤ 2 * (S * (n : ℝ)⁻¹) := by
    rw [← mul_assoc, ← div_eq_mul_inv, le_div_iff₀ hp]
    nlinarith [mul_le_mul_of_nonneg_right hn' (pow_pos hr m).le]
  have hlow : 1 / 3 ≤ S * max (1-r) (n : ℝ)⁻¹ := by
    linarith [mul_le_mul_of_nonneg_left (le_max_left (1-r) (n : ℝ)⁻¹) hS,
      mul_le_mul_of_nonneg_left (le_max_right (1-r) (n : ℝ)⁻¹) hS]
  have high : S * max (1-r) (n : ℝ)⁻¹ ≤ 1 := by
    rw [mul_max_of_nonneg _ _ hS]
    refine max_le (by linarith [pow_pos hr m]) ?_
    rw [← div_eq_mul_inv, div_le_one hp]
    exact hu.trans (by exact_mod_cast Nat.sub_le n L)
  exact ⟨by simpa [div_eq_mul_inv] using mul_le_mul_of_nonneg_left hlow (pow_pos hr L).le,
    (mul_le_of_le_one_right (pow_pos hr L).le high).trans (pow_le_one₀ hr.le hr')⟩

private noncomputable def cutoff (r : ℝ → ℝ → ℝ) (B K : ℝ) := max (1 - r B K) K⁻¹

private theorem average_reads (hg : Reads r ⟨x, .pos⟩) (ht : top x .horizon = .ok z) :
    Reads (fun B K => max (r B K) K⁻¹) ⟨z, .pos⟩ := by
  have hh : Reads (fun _ K => K⁻¹) ⟨.horizon, .pos⟩ :=
    ⟨1, one_pos, 1, Late.of_all fun B _ K _ => by simp [Order.val, Order.horizon, Real.rpow_neg_one]⟩
  apply reads_top hg hh ht
  exact hg.positive.mono fun B _ K hk h => ⟨le_rfl, max_le (le_add_of_nonneg_right (by positivity))
    (le_add_of_nonneg_left h.le)⟩

private theorem normalized (hr : Memory r x) (L : ℕ) :
    ReadsRun (fun B n => geometric (r B n) L n * cutoff r B n) ⟨.zero, .pos⟩ := by
  obtain ⟨a, ha, _, hb⟩ := hr.ratio
  let d := min 1 (a ^ L / 3)
  let F := fun B K => max d (min 1 (geometric (r B K) L ⌊K⌋₊ * cutoff r B K))
  have hd : d ≤ 1 := min_le_left ..
  have pos : 0 < d := by
    unfold d
    positivity
  refine ⟨F, ⟨d, pos, 1, Late.of_all fun B _ K _ => ?_⟩, ?_⟩
  · simp only [zero_val, mul_one, F]
    exact ⟨le_max_left .., max_le hd (min_le_left ..)⟩
  have len : LateRun (fun _ n => 2 * L < n) := ⟨2 * L + 1, fun _ _ _ h => h⟩
  refine (len.and (hb.and hr.gap.positive).run).mono fun B n h => ?_
  have hle : a ≤ r B n := by simpa using h.2.1.1
  obtain ⟨lo, hi⟩ := geometric_bounds (ha.trans_le hle) (sub_pos.mp h.2.2).le h.1
  have low := (min_le_right (1 : ℝ) (a ^ L / 3)).trans
    ((div_le_div_of_nonneg_right (pow_le_pow_left₀ ha.le hle L) (by norm_num : (0 : ℝ) ≤ 3)).trans lo)
  simp only [F, Nat.floor_natCast, cutoff, min_eq_right hi, d, max_eq_right low]

theorem Memory.runSum {f : ℝ → ℝ → ℝ} {a l : Lead} (hr : Memory r x) (hf : Reads f a)
    (h : Filter.runSum a x = .ok l) (L : ℕ) :
    ReadsRun (fun B n => f B n * geometric (r B n) L n) l := by
  obtain ⟨z, ht, he⟩ := bind_ok.mp h
  change Except.ok _ = _ at he
  cases he
  obtain ⟨F, hF, e⟩ := normalized hr L
  have hd : (a.mul ⟨.zero, .pos⟩).div ⟨z, .pos⟩ = .ok ⟨a.order.sub z, a.sign⟩ := by
    rcases a with ⟨o,s⟩
    cases s <;> simp [Lead.div, Lead.mul, Order.add, Order.zero, Sgn.mul, Sgn.exact]
  have havg : Reads (cutoff r) ⟨z, .pos⟩ := average_reads hr.gap ht
  refine ⟨_, Lead.div_reads (Lead.mul_reads hf hF) havg hd, ?_⟩
  refine (e.and hr.gap.positive.run).mono fun B n h => ?_
  have hp : 0 < cutoff r B n := lt_max_of_lt_left h.2
  rw [← h.1, ← mul_assoc, mul_div_cancel_right₀ _ hp.ne']

theorem geometric_fixed {r : ℝ} (hr : 0 < 1 - r) {L n : ℕ} (h : L ≤ n) :
    geometric r L n = r ^ L / (1 - r) - r ^ n / (1 - r) := by
  rw [← sub_div, eq_div_iff hr.ne']
  unfold geometric
  simp_rw [pow_add]
  rw [← Finset.mul_sum, mul_assoc, geom_sum_mul_neg, mul_sub, mul_one, ← pow_add, Nat.add_sub_of_le h]

private theorem decay {ρ : ℝ} (h : 0 ≤ ρ) (hr : ρ < 1) (p : ℝ) :
    ∃ n : ℕ, ∀ m ≥ n, ρ ^ m ≤ (m : ℝ) ^ p := by
  obtain ⟨d,hd⟩ := exists_nat_ge (-p)
  have ht := tendsto_pow_const_mul_const_pow_of_lt_one d h hr
  obtain ⟨n,hn⟩ := _root_.Filter.eventually_atTop.mp (ht.eventually_lt_const zero_lt_one)
  refine ⟨n+1, fun m hm => ?_⟩
  have hp : (1 : ℝ) ≤ m := by exact_mod_cast (show 1 ≤ m by omega)
  have le := Real.rpow_le_rpow_of_exponent_le hp hd
  rw [Real.rpow_natCast, Real.rpow_neg (zero_le_one.trans hp)] at le
  have l := (mul_le_mul_of_nonneg_right le (pow_nonneg h m)).trans (hn m (by omega)).le
  rwa [inv_mul_le_iff₀ (by positivity), mul_one] at l

/-- The exponential factor is uniform even if the coefficient grows with the batch. -/
theorem Memory.exponential {f : ℝ → ℝ → ℝ} {a : Lead} (hr : Memory r .zero) (hf : Reads f a) :
    ∃ b > 0, ∃ ρ : ℝ, 0 ≤ ρ ∧ ρ < 1 ∧ Late fun B K => ∀ n : ℕ,
      |f B K * (r B K ^ n / (1 - r B K))| ≤ b * a.order.val B K * ρ ^ n := by
  obtain ⟨b,hb,hs⟩ := hf.upper
  obtain ⟨d,hd,_,hg⟩ := hr.gap
  let ρ := max 0 (1-d)
  refine ⟨b/d, div_pos hb hd, ρ, le_max_left .., max_lt one_pos (by linarith), ?_⟩
  refine ((hs.and hg).and hr.ratio.positive).mono ?_
  rintro B hB K hK ⟨⟨hf,hg⟩,hp⟩ n
  have hgap : d ≤ 1 - r B K := by simpa using hg.1
  have hpow : r B K ^ n ≤ ρ ^ n := pow_le_pow_left₀ hp.le (le_max_of_le_right (by linarith)) _
  rw [abs_mul, abs_div, abs_of_pos (pow_pos hp _), abs_of_pos (hd.trans_le hgap)]
  refine (mul_le_mul hf (div_le_div₀ ((pow_pos hp n).le.trans hpow) hpow hd hgap)
    (div_pos (pow_pos hp _) (hd.trans_le hgap)).le (mul_pos hb (a.order.val_pos hB hK)).le).trans_eq ?_
  ring

/-- Discarding from n onwards saves any step power, not any batch power. -/
theorem Memory.residual {f : ℝ → ℝ → ℝ} {a : Lead} (hr : Memory r .zero) (hf : Reads f a) (p : ℚ) :
    ReadsRun (fun B n => -f B n * (r B n ^ n / (1 - r B n))) ⟨⟨a.order.batch,p⟩,.unknown⟩ := by
  obtain ⟨b,hb,ρ,hρ,hρ',hs⟩ := hr.exponential hf
  obtain ⟨n, hn⟩ := decay hρ hρ' ((p : ℝ) - a.order.steps)
  let F := fun B K => if (⌊K⌋₊ : ℝ) = K then -f B K * (r B K ^ ⌊K⌋₊ / (1 - r B K)) else 0
  have len : Late fun _ K => (n : ℝ) ≤ K := ⟨max 1 n, le_max_left .., fun _ _ _ h => (le_max_right ..).trans h⟩
  refine ⟨F, ⟨b, (len.and hs).mono ?_⟩, 0, fun B _ m _ => by simp [F]⟩
  rintro B hB K hK ⟨hm,hf⟩
  dsimp only [F]
  split
  · rename_i e
    have hk := zero_lt_one.trans_le hK
    have hpow := hn _ (Nat.le_floor hm)
    rw [e, Real.rpow_sub hk] at hpow
    rw [neg_mul, abs_neg]
    refine (hf _).trans ((mul_le_mul_of_nonneg_left hpow (mul_pos hb (a.order.val_pos hB hK)).le).trans_eq ?_)
    unfold Order.val
    field_simp
  · rw [abs_zero]
    exact (mul_pos hb (Order.val_pos _ hB hK)).le

section Clocks

variable {kind : ClockKind}

private theorem read_spec (h : classify x = .read kind z) :
    x.le .zero ∧ top x .horizon = .ok z ∧
      kind = (if x == .zero then .fixed else if x == .horizon then .slow else if x == z then .fast else .beyond) := by
  unfold classify at h
  split at h
  · contradiction
  rename_i e
  cases ht : top x .horizon with
  | error =>
    rw [ht] at h
    split_ifs at h
  | ok o =>
    rw [ht] at h
    cases h
    exact ⟨by simpa using e, rfl, rfl⟩

private theorem horizon_val (B K : ℝ) : Order.horizon.val B K = K⁻¹ := by
  simp [Order.val, Order.horizon, Real.rpow_neg_one]

theorem clock_average (h : classify x = .read kind z) {c : ℝ} (hc : 0 < c) :
    Reads (fun B K => max (c * x.val B K) K⁻¹) ⟨z, .pos⟩ := by
  have hx : Reads (fun B K => c * x.val B K) ⟨x, .pos⟩ :=
    ⟨c, hc, c, Late.of_all fun _ _ _ _ => ⟨le_rfl, le_rfl⟩⟩
  exact average_reads hx (read_spec h).2.1

/-- Beyond includes equality of step powers with a negative batch power: equality at B = 1
    need not mean equality on the interior. -/
theorem clock_class (h : classify x = .read kind z) :
    match (generalizing := false) kind with
    | .fixed => ∀ B K, x.val B K = 1
    | .slow => ∀ B K, x.val B K = K⁻¹
    | .fast => (∀ ε > 0, Late fun B K => x.val B K ≤ ε) ∧ (∀ ε > 0, Late fun B K => K⁻¹ ≤ ε * x.val B K)
    | .beyond => (∀ B ≥ 1, ∀ K ≥ 1, x.val B K ≤ K⁻¹) ∧ ∀ B > 1, ∀ K > 1, x.val B K < K⁻¹ := by
  obtain ⟨hx,ht,rfl⟩ := read_spec h
  split_ifs with h0 hs hf
  · rw [beq_iff_eq.mp h0]
    exact zero_val
  · rw [beq_iff_eq.mp hs]
    exact horizon_val
  · have eq := beq_iff_eq.mp hf
    subst z
    have le : Order.horizon.le x := by
      unfold top at ht
      split_ifs at ht with h1 h2
      · cases ht
        simp at hs
      · exact h2
    have lt : x.below .zero ∧ Order.horizon.below x := by
      rcases x with ⟨b,s⟩
      simp [Order.le, Order.zero, Order.horizon, Order.below] at hx le h0 hs ⊢
      grind
    constructor
    · intro ε he
      simpa using Order.below_val lt.1 he
    · intro ε he
      simpa only [horizon_val] using Order.below_val lt.2 he
  · have le : x.le .horizon := by
      unfold top at ht
      split_ifs at ht with h1 h2
      · exact h1
      · cases ht
        simp at hf
    constructor
    · exact fun B hb K hk => (Order.le_val le hb hk).trans_eq (horizon_val B K)
    intro B hb K hk
    rw [← horizon_val B]
    have lt : x.batch < Order.horizon.batch ∨ x.steps < Order.horizon.steps := by
      rcases x with ⟨b,s⟩
      simp [Order.le, Order.horizon] at le hs ⊢
      grind
    simp only [Order.le, Bool.and_eq_true, decide_eq_true_eq] at le
    unfold Order.val
    rcases lt with lt | lt
    · exact mul_lt_mul_of_pos_of_nonneg'
        (Real.rpow_lt_rpow_of_exponent_lt hb (by exact_mod_cast lt))
        (Real.rpow_le_rpow_of_exponent_le hk.le (by exact_mod_cast le.2)) (by positivity) (by positivity)
    · exact mul_lt_mul_of_nonneg_of_pos'
        (Real.rpow_le_rpow_of_exponent_le hb.le (by exact_mod_cast le.1))
        (Real.rpow_lt_rpow_of_exponent_lt hk (by exact_mod_cast lt)) (by positivity) (by positivity)

private theorem crosses (h : classify x = .crossing ∨ classify x = .batch) :
    x.batch < 0 ∧ -1 < x.steps ∧ x.steps ≤ 0 ∧ (classify x = .batch ↔ x.steps = 0) := by
  simp only [classify, top, Order.le, Order.horizon, Order.zero, Bool.and_eq_true, Bool.not_eq_true',
    Bool.and_eq_false_imp] at *
  split_ifs at * <;> simp_all <;> grind

theorem clock_crossing_moves (h : classify x = .crossing) {ε : ℝ} (he : 0 < ε) :
    Late fun B K => x.val B K ≤ ε := by
  obtain ⟨hb,_,hs,eq⟩ := crosses (Or.inl h)
  rw [h] at eq
  have ht := hs.lt_of_ne (fun e => Clock.noConfusion (eq.mpr e))
  have below : x.below .zero := by simp [Order.below, Order.zero, hb.le, ht]
  simpa using Order.below_val below he

theorem clock_batch (h : classify x = .batch) :
    (∀ B K, x.val B K = x.val B 1) ∧ ∀ B > 1, x.val B 1 < 1 := by
  obtain ⟨hb,_,_,he⟩ := crosses (Or.inr h)
  simp [Order.val, he.mp h]
  exact fun _ h => Real.rpow_lt_one_of_one_lt_of_neg h (by exact_mod_cast hb)

theorem clock_crossing (h : classify x = .crossing ∨ classify x = .batch) :
    0 < x.meeting .horizon ∧ ∀ K : ℝ, 1 < K →
    let M := K ^ (x.meeting .horizon : ℝ)
    1 < M ∧ x.val M K = K⁻¹ ∧
      (∀ B ≥ 1, B < M → K⁻¹ < x.val B K) ∧ ∀ B > M, x.val B K < K⁻¹ := by
  obtain ⟨hb,hs,_⟩ := crosses h
  have hp : 0 < x.meeting .horizon := by
    simp only [Order.meeting, Order.horizon, sub_zero]
    exact div_pos_of_neg_of_neg (sub_neg.mpr hs) hb
  refine ⟨hp, fun K hk => ?_⟩
  have hk' := zero_lt_one.trans hk
  let M := K ^ (x.meeting .horizon : ℝ)
  have hm : 1 < M := Real.one_lt_rpow hk (by exact_mod_cast hp)
  have eq : x.val M K = K⁻¹ := by
    have e : (x.meeting .horizon : ℝ) * x.batch + x.steps = -1 := by
      simp [Order.meeting, Order.horizon, div_mul_cancel₀ _ (by exact_mod_cast hb.ne : (x.batch : ℝ) ≠ 0)]
    unfold Order.val M
    rw [← Real.rpow_mul hk'.le, ← Real.rpow_add hk', e, Real.rpow_neg_one]
  refine ⟨hm, eq, ?_, ?_⟩
  · intro B hB hl
    rw [← eq]
    exact mul_lt_mul_of_pos_right (Real.rpow_lt_rpow_of_neg (zero_lt_one.trans_le hB) hl
      (by exact_mod_cast hb)) (Real.rpow_pos_of_pos hk' _)
  · intro B hB
    rw [← eq]
    exact mul_lt_mul_of_pos_right (Real.rpow_lt_rpow_of_neg (zero_lt_one.trans hm) hB
      (by exact_mod_cast hb)) (Real.rpow_pos_of_pos hk' _)

private theorem large {p : ℝ} (hp : 0 < p) (L : ℝ) {a : ℝ} (ha : 0 < a) :
    ∃ B ≥ L, 1 ≤ B ∧ a < B ^ p := by
  obtain ⟨B,hB⟩ := exists_gt (max (max 1 L) (a ^ p⁻¹))
  obtain ⟨h,hh⟩ := max_lt_iff.mp hB
  obtain ⟨hb,hl⟩ := max_lt_iff.mp h
  exact ⟨B,hl.le,hb.le,(Real.rpow_inv_lt_iff_of_pos ha.le (by linarith) hp).mp hh⟩

theorem clock_growing (h : classify x = .growing) {c : ℝ} (hc : 0 < c) (K₀ : ℝ) :
    ∃ B ≥ 1, ∃ K ≥ max 1 K₀, 1 < c * x.val B K := by
  have grow : 0 < x.batch ∨ 0 < x.steps := by
    unfold classify at h
    split at h
    · rename_i e
      simp [Order.le, Order.zero] at e
      grind
    · split at h
      · split_ifs at h
      · contradiction
  rcases grow with hb | hs
  · let K := max 1 K₀
    have hk : 1 ≤ K := le_max_left ..
    obtain ⟨B,_,hB,h⟩ := large (by exact_mod_cast hb : (0 : ℝ) < x.batch) 1
      (a := 1 / c / K ^ (x.steps : ℝ)) (by positivity)
    refine ⟨B,hB,K,le_rfl,?_⟩
    rwa [div_lt_iff₀ (by positivity), div_lt_iff₀ hc, mul_comm _ c] at h
  · obtain ⟨K,hK,_,h⟩ := large (by exact_mod_cast hs : (0 : ℝ) < x.steps) (max 1 K₀)
      (a := 1 / c) (by positivity)
    exact ⟨1,le_rfl,K,hK,by simpa [Order.val,mul_comm] using (div_lt_iff₀ hc).mp h⟩

/-- A crossing prevents even a constant-factor monomial approximation to the averaging order. -/
theorem clock_no_average (h : classify x = .crossing ∨ classify x = .batch) {c : ℝ} (hc : 0 < c) (o : Order) :
    ¬Reads (fun B K => max (c * x.val B K) K⁻¹) ⟨o, .pos⟩ := by
  intro hr
  obtain ⟨a,ha,b,K₀,h₀,hr⟩ := hr
  have hp := zero_lt_one.trans_le h₀
  have hb : 0 < b := pos_of_mul_pos_left
    ((mul_pos ha (o.val_pos le_rfl h₀)).trans_le ((hr 1 le_rfl K₀ le_rfl).1.trans (hr 1 le_rfl K₀ le_rfl).2))
    (o.val_pos le_rfl h₀).le
  have hbatch : 0 ≤ (o.batch : ℝ) := by
    by_contra! hneg
    obtain ⟨B,hB,_,he⟩ := large (neg_pos.mpr hneg) 1
      (a := b * K₀ ^ (o.steps : ℝ) * K₀) (by positivity)
    have hle := (le_max_right ..).trans (hr B hB K₀ le_rfl).2
    rw [Real.rpow_neg (zero_le_one.trans hB)] at he
    unfold Order.val at hle
    field_simp at he hle
    linarith
  have hs : -1 < (x.steps : ℝ) := by exact_mod_cast (crosses h).2.1
  obtain ⟨K,hK,_,he⟩ := large (by linarith : 0 < (x.steps : ℝ) + 1) (K₀ + 1)
    (a := b * (c+1) / (a*c)) (by positivity)
  have hk : 1 < K := by linarith
  have hk₀ : K₀ ≤ K := by linarith
  let M := K ^ (x.meeting .horizon : ℝ)
  obtain ⟨hm,eq,_⟩ := (clock_crossing h).2 K hk
  have mono : o.val 1 K ≤ o.val M K := by
    simp only [Order.val, Real.one_rpow]
    exact mul_le_mul_of_nonneg_right (Real.one_le_rpow hm.le hbatch) (by positivity)
  have lo : c * K ^ (x.steps : ℝ) ≤ b * o.val 1 K := by
    simpa [Order.val] using (le_max_left ..).trans (hr 1 le_rfl K hk₀).2
  have hi : a * o.val M K ≤ (c + 1) * K⁻¹ := by
    refine (hr M hm.le K hk₀).1.trans ?_
    change max (c * x.val M K) K⁻¹ ≤ _
    rw [eq, add_mul, one_mul]
    exact max_le (le_add_of_nonneg_right (by positivity)) (le_add_of_nonneg_left (by positivity))
  have bound : c * K ^ (x.steps : ℝ) * a ≤ b * ((c + 1) * K⁻¹) := by
    refine (mul_le_mul_of_nonneg_right (lo.trans (mul_le_mul_of_nonneg_left mono hb.le)) ha.le).trans ?_
    rw [mul_assoc, mul_comm (o.val M K)]
    exact mul_le_mul_of_nonneg_left hi hb.le
  rw [Real.rpow_add (by positivity), Real.rpow_one, div_lt_iff₀ (by positivity)] at he
  field_simp at bound
  linarith

end Clocks
end TensorEngine.Core.Time
