/- Finite geometric tails, including memory comparable to or longer than the run. -/
import Mathlib.Analysis.SpecificLimits.Normed
import TensorEngine.Proofs.Core.TimeHeads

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

theorem reads_top (hr : Reads r ⟨x, .pos⟩) (hs : Reads s ⟨y, .pos⟩) (ht : top x y = .ok z)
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

private theorem cutoff_reads (hr : Memory r x) (ht : top x .horizon = .ok z) :
    Reads (cutoff r) ⟨z, .pos⟩ := by
  have hh : Reads (fun _ K => K⁻¹) ⟨.horizon, .pos⟩ :=
    ⟨1, one_pos, 1, Late.of_all fun B _ K _ => by simp [Order.val, Order.horizon, Real.rpow_neg_one]⟩
  apply reads_top hr.gap hh ht
  exact hr.gap.positive.mono fun B _ K hk h => ⟨le_rfl, max_le (le_add_of_nonneg_right (by positivity))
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
  refine ⟨_, Lead.div_reads (Lead.mul_reads hf hF) (cutoff_reads hr ht) hd, ?_⟩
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

/-- Uniform in the batch: discarding from n onwards saves any step power, not any batch power. -/
theorem Memory.residual {f : ℝ → ℝ → ℝ} {a : Lead} (hr : Memory r .zero) (hf : Reads f a) (p : ℚ) :
    ReadsRun (fun B n => -f B n * (r B n ^ n / (1 - r B n))) ⟨⟨a.order.batch,p⟩,.unknown⟩ := by
  obtain ⟨b,hb,hs⟩ := hf.upper
  obtain ⟨d,hd,_,hg⟩ := hr.gap
  let ρ := max 0 (1-d)
  obtain ⟨n, hn⟩ := decay (show 0 ≤ ρ from le_max_left ..)
    (max_lt zero_lt_one (by linarith)) ((p : ℝ) - a.order.steps)
  let F := fun B K => if (⌊K⌋₊ : ℝ) = K then -f B K * (r B K ^ ⌊K⌋₊ / (1 - r B K)) else 0
  have len : Late fun _ K => (n : ℝ) ≤ K := ⟨max 1 n, le_max_left .., fun _ _ _ h => (le_max_right ..).trans h⟩
  refine ⟨F, ⟨b/d, (((len.and hs).and hg).and hr.ratio.positive).mono ?_⟩,
    0, fun B _ m _ => by simp [F]⟩
  rintro B hB K hK ⟨⟨⟨hm,hf⟩,hg⟩,hp⟩
  have hgap : d ≤ 1 - r B K := by simpa using hg.1
  have hpow : r B K ^ ⌊K⌋₊ ≤ (⌊K⌋₊ : ℝ) ^ ((p : ℝ) - a.order.steps) :=
    (pow_le_pow_left₀ hp.le (le_max_of_le_right (by linarith)) _).trans (hn _ (Nat.le_floor hm))
  dsimp only [F]
  split
  · rename_i e
    rw [e, Real.rpow_sub (zero_lt_one.trans_le hK)] at hpow
    rw [abs_mul, abs_neg, abs_div, abs_of_pos (pow_pos hp _), abs_of_pos (hd.trans_le hgap)]
    refine (mul_le_mul hf (div_le_div₀ (by positivity) hpow hd hgap)
      (div_pos (pow_pos hp _) (hd.trans_le hgap)).le (by
      exact (mul_pos hb (a.order.val_pos hB hK)).le)).trans ?_
    unfold Order.val
    have hk : 0 < K := zero_lt_one.trans_le hK
    field_simp
    exact le_rfl
  · rw [abs_zero]
    exact (mul_pos (div_pos hb hd) (Order.val_pos _ hB hK)).le

end TensorEngine.Core.Time
