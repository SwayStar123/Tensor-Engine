import TensorEngine.Core.Lag
import TensorEngine.Proofs.Core.Dyadic
import TensorEngine.Proofs.Core.Moment

/-! The lag lift in `lag_enclosure`. A secant of A controls the deviation of each lift
from one, times the spread of the lag weights. That spread has its supremum at infinity
even if the first tap is smaller than the second. -/

namespace TensorEngine.Core.Lag

open TensorEngine.Core.Interval Ival Moment Finset Filter
noncomputable section

/-- The singular value map and its energy (including the removable singularity at zero). -/
def mapped (f : Poly) (s : ℝ) : ℕ → ℝ
  | 0 => s
  | n + 1 =>
    let y := mapped f s n
    y * evalR f (y^2)

def A (f : Poly) (u : ℝ) : ℕ → ℝ
  | 0 => 1
  | n + 1 =>
    let a := A f u n
    a * (evalR f (u * a) * evalR f (u * a))

theorem energy_eq (f : Poly) {u : ℝ} (hu : 0 < u) (n : ℕ) :
    A f u n = mapped f (Real.sqrt u) n ^ 2 / u := by
  rw [eq_div_iff hu.ne']
  induction n with
  | zero => simp [A, mapped, Real.sq_sqrt hu.le]
  | succ n ih =>
    rw [A, mapped, mul_pow, ← ih, mul_comm (A f u n) u]
    ring

private def Models (δ : ℝ) (j : Jet) (x y : ℝ) : Prop :=
  j.val.Mem x ∧ j.val.Mem y ∧ ∃ d, j.slope.Mem d ∧ x - y = δ * d

private lemma const_ok (δ : ℝ) (a : ℚ) : Models δ (.const a) a a :=
  ⟨mem_rat _, mem_rat _, 0, mem_zero, by ring⟩

private lemma Models.add {δ a b x y : ℝ} {i j : Jet} (h : Models δ i a b) (g : Models δ j x y) :
    Models δ (i.add j) (a + x) (b + y) := by
  obtain ⟨ha, hb, d, hd, he⟩ := h
  obtain ⟨hx, hy, e, hf, hg⟩ := g
  exact ⟨memAt_add ha hx, memAt_add hb hy, d + e, memAt_add hd hf, by linarith⟩

private lemma Models.mul {δ a b x y : ℝ} {i j : Jet} (h : Models δ i a b) (g : Models δ j x y) :
    Models δ (i.mul j) (a * x) (b * y) := by
  obtain ⟨ha, hb, d, hd, he⟩ := h
  obtain ⟨hx, hy, e, hf, hg⟩ := g
  refine ⟨mem_mul ha hx, mem_mul hb hy, d*x + b*e, memAt_add (mem_mul hd hx) (mem_mul hb hf), ?_⟩
  linear_combination x * he + b * hg

private lemma Models.poly {δ x y : ℝ} {i : Jet} (h : Models δ i x y) (f : Poly) :
    Models δ (horner i f) (evalR f x) (evalR f y) := by
  induction f with
  | nil => simpa [evalR, horner] using const_ok δ 0
  | cons a f ih => exact (const_ok δ a).add (h.mul ih)

private lemma Models.iter {δ x y : ℝ} {i : Jet} (h : Models δ i x y) (f : Poly) (n : ℕ) :
    Models δ (energy f i n) (A f x n) (A f y n) := by
  induction n with
  | zero => simpa [A, energy] using const_ok δ 1
  | succ n ih =>
    have t := (h.mul ih).poly f
    exact ih.mul (t.mul t)

/-- Index t is the history of t+1 lags (including the current gradient). -/
def tap (a c r : ℝ) : ℕ → ℝ
  | 0 => a
  | k + 1 => c * r^(k+1)

def mass (a c r : ℝ) (t : ℕ) := ∑ k ∈ range (t+1), tap a c r k ^ 2

def v (a c r : ℝ) (t k : ℕ) := tap a c r k ^ 2 / mass a c r t

def lift (a c r : ℝ) (f : Poly) (n : ℕ) (q : ℝ) (t : ℕ) :=
  ∑ k ∈ range (t+1), v a c r t k * A f (q * v a c r t k) n / A f q n

private def concentration (a c r : ℝ) (t : ℕ) := ∑ k ∈ range (t+1), v a c r t k ^ 2

variable {a c r : ℝ}

private lemma mass_pos (ha : a ≠ 0) (c r : ℝ) (t : ℕ) : 0 < mass a c r t :=
  sum_pos' (fun _ _ => sq_nonneg _) ⟨0, mem_range.mpr (by omega), sq_pos_of_ne_zero ha⟩

private lemma sum_v (ha : a ≠ 0) (c r : ℝ) (t : ℕ) :
    ∑ k ∈ range (t+1), v a c r t k = 1 := by
  simp only [v, ← sum_div]
  exact div_self (mass_pos ha c r t).ne'

private lemma v_unit (ha : a ≠ 0) (t k : ℕ) (hk : k ∈ range (t+1)) :
    0 ≤ v a c r t k ∧ v a c r t k ≤ 1 := by
  have hn : ∀ i, 0 ≤ v a c r t i := fun i => div_nonneg (sq_nonneg _) (mass_pos ha c r t).le
  exact ⟨hn k, (single_le_sum (f := v a c r t) (fun i _ => hn i) hk).trans_eq (sum_v ha c r t)⟩

private lemma concentration_le (ha : a ≠ 0) (c r : ℝ) (t : ℕ) : concentration a c r t ≤ 1 := by
  refine le_trans (sum_le_sum ?_) (sum_v ha c r t).le
  intro i hi
  obtain ⟨hl, hh⟩ := v_unit (c := c) (r := r) ha t i hi
  simpa [pow_two] using mul_le_mul_of_nonneg_left hh hl

private lemma geom (a c r : ℝ) (t m : ℕ) (hr : r^m ≠ 1) :
    ∑ k ∈ range (t+1), tap a c r k ^ m = a^m + c^m * r^m / (1-r^m) * (1-(r^m)^t) := by
  induction t with
  | zero => simp [tap]
  | succ t ih =>
    rw [sum_range_succ, ih, tap, mul_pow, ← pow_mul, Nat.mul_comm, pow_mul, pow_succ]
    have h := sub_ne_zero.mpr (Ne.symm hr)
    field_simp
    ring

private lemma concave {u b w d x p : ℝ} (he : p * (u+b)^2 = w+d)
    (hu : u^2 = w) (hp : 0 ≤ p) (hp1 : p ≤ 1) (hd : 0 ≤ d) (hx : 0 ≤ x) (hx1 : x ≤ 1) :
    p * (u+b*(1-x))^2 ≤ w+d*(1-x^2) := by
  have h := mul_nonneg (mul_nonneg hx (sub_nonneg.mpr hx1)) (add_nonneg hd (mul_nonneg hp (sq_nonneg b)))
  have g := mul_nonneg (mul_nonneg hx (sub_nonneg.mpr hp1)) (sq_nonneg u)
  rw [← hu] at he ⊢
  linear_combination (1-x) * he + h + g

private lemma power_bound (ha : a ≠ 0) (hr : r^2 < 1) (c : ℝ) :
    let p := (a^4 + c^4 * r^4 / (1-r^4)) / (a^2 + c^2 * r^2 / (1-r^2))^2
    Tendsto (concentration a c r) atTop (nhds p) ∧ ∀ t, p ≤ concentration a c r t := by
  have hr4 : r^4 < 1 := by nlinarith [sq_nonneg r]
  let b := c^2 * r^2 / (1-r^2)
  let d := c^4 * r^4 / (1-r^4)
  have hb : 0 ≤ b := div_nonneg (by positivity) (by linarith)
  have hd : 0 ≤ d := div_nonneg (by positivity) (by linarith)
  have hu : 0 < a^2 + b := add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero ha) hb
  let p := (a^4 + d) / (a^2 + b)^2
  have form (t : ℕ) :
      concentration a c r t = (a^4 + d * (1-(r^4)^t)) / (a^2 + b * (1-(r^2)^t))^2 := by
    simp only [concentration, v, div_pow, ← sum_div, ← pow_mul, mass]
    rw [geom a c r t 4 hr4.ne, geom a c r t 2 hr.ne]
    simp only [← pow_mul, b, d]
  have lim : Tendsto (concentration a c r) atTop (nhds p) := by
    have h₂ := tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg r) hr
    have h₄ := tendsto_pow_atTop_nhds_zero_of_lt_one (show 0 ≤ r^4 by positivity) hr4
    rw [funext form]
    simpa [p] using! ((tendsto_const_nhds (x := a^4)).add
      ((tendsto_const_nhds (x := d)).mul ((tendsto_const_nhds (x := (1:ℝ))).sub h₄))).div
      (((tendsto_const_nhds (x := a^2)).add ((tendsto_const_nhds (x := b)).mul
        ((tendsto_const_nhds (x := (1:ℝ))).sub h₂))).pow 2) (by simpa using pow_ne_zero 2 hu.ne')
  have hp := le_of_tendsto lim (Eventually.of_forall (concentration_le ha c r))
  refine ⟨lim, fun t => ?_⟩
  have hpow : (r^4)^t = ((r^2)^t)^2 := by
    rw [pow_right_comm (r^2) t 2, ← pow_mul r 2 2]
  rw [form, hpow]
  have hx := pow_le_one₀ (sq_nonneg r) hr.le (n := t)
  have hpos := add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero ha) (mul_nonneg hb (sub_nonneg.mpr hx))
  exact (le_div_iff₀ (sq_pos_of_pos hpos)).mpr (concave
    (div_mul_cancel₀ _ (pow_ne_zero 2 hu.ne')) (by ring) (by positivity) hp hd (by positivity) hx)

private def lower (i : Ival) : ℝ := i.lo / (2:ℝ)^P
private def upper (i : Ival) : ℝ := i.hi / (2:ℝ)^P

private lemma row_bounds (ha : a ≠ 0) {q : ℝ} {f : Poly} {n : ℕ}
    {d : Ival} (sec : ∀ w : ℝ, 0 ≤ w → w ≤ 1 → ∃ z, d.Mem z ∧
      w * A f (q*w) n / A f q n = w + z * (w - w^2)) (t : ℕ) :
    1 + lower d * (1 - concentration a c r t) ≤ lift a c r f n q t ∧
    lift a c r f n q t ≤ 1 + upper d * (1 - concentration a c r t) := by
  have term (k : ℕ) (hk : k ∈ range (t+1)) :
      let w := v a c r t k
      w + lower d * (w - w^2) ≤ w * A f (q*w) n / A f q n ∧
      w * A f (q*w) n / A f q n ≤ w + upper d * (w - w^2) := by
    obtain ⟨hl, hh⟩ := v_unit (c := c) (r := r) ha t k hk
    obtain ⟨z, ⟨h₁, h₂⟩, eq⟩ := sec _ hl hh
    have h : 0 ≤ v a c r t k - v a c r t k ^ 2 := by nlinarith
    dsimp only
    rw [eq]
    exact ⟨add_le_add_right (mul_le_mul_of_nonneg_right h₁ h) _, add_le_add_right (mul_le_mul_of_nonneg_right h₂ h) _⟩
  have l := sum_le_sum (fun k hk => (term k hk).1)
  have u := sum_le_sum (fun k hk => (term k hk).2)
  simpa only [sum_add_distrib, ← mul_sum, sum_sub_distrib, sum_v ha, concentration, lift] using And.intro l u

/-- Both extrema (not just outer bounds), and the stationary value whenever the limit exists. -/
def Encloses (e : Ends) (L : ℕ → ℝ) : Prop :=
  e.low.Mem (⨅ t, L t) ∧ e.high.Mem (⨆ t, L t) ∧
  (∀ t, Mem ⟨e.low.lo, e.high.hi⟩ (L t)) ∧ ∀ x, Tendsto L atTop (nhds x) → e.stationary.Mem x

private lemma envelope {L g : ℕ → ℝ} {p : ℚ} {d : Ival} (hd : lower d ≤ upper d)
    (h₀ : L 0 = 1) (hg : Tendsto g atTop (nhds (p:ℝ))) (hle : ∀ i, (p:ℝ) ≤ g i)
    (hu : ∀ i, g i ≤ 1) (h : ∀ t, 1 + lower d * (1-g t) ≤ L t ∧ L t ≤ 1 + upper d * (1-g t)) :
    Encloses (ends d p) L := by
  let s := (ends d p).stationary
  have mem (x : ℝ) (hx : d.Mem x) : s.Mem (1 + x * (1-(p:ℝ))) :=
    memAt_add mem_one (mem_mul hx (by simpa using mem_rat (1-p)))
  have sl : lower s ≤ 1 + lower d * (1-(p:ℝ)) := (mem _ ⟨le_rfl, hd⟩).1
  have su : 1 + upper d * (1-(p:ℝ)) ≤ upper s := (mem _ ⟨hd, le_rfl⟩).2
  have below (t : ℕ) : min 1 (lower s) ≤ L t := by
    refine le_trans ?_ (h t).1
    rcases le_total 0 (lower d) with hd' | hd'
    · exact (min_le_left _ _).trans (le_add_of_nonneg_right (mul_nonneg hd' (sub_nonneg.mpr (hu t))))
    · exact (min_le_right _ _).trans (sl.trans (add_le_add_right
        (mul_le_mul_of_nonpos_left (sub_le_sub_left (hle t) 1) hd') _))
  have above (t : ℕ) : L t ≤ max 1 (upper s) := by
    refine le_trans (h t).2 ?_
    rcases le_total (upper d) 0 with hd' | hd'
    · exact (add_le_of_nonpos_right (mul_nonpos_of_nonpos_of_nonneg hd' (sub_nonneg.mpr (hu t)))).trans
        (le_max_left _ _)
    · exact (add_le_add_right (mul_le_mul_of_nonneg_left (sub_le_sub_left (hle t) 1) hd') _).trans
        (su.trans (le_max_right _ _))
  have hInf := ciInf_le (f := L) ⟨_, Set.forall_mem_range.mpr below⟩
  have hSup := le_ciSup (f := L) ⟨_, Set.forall_mem_range.mpr above⟩
  have lim (x : ℝ) : Tendsto (fun t => 1 + x * (1-g t)) atTop (nhds (1 + x * (1-(p:ℝ)))) :=
    tendsto_const_nhds.add (tendsto_const_nhds.mul (tendsto_const_nhds.sub hg))
  have i : (⨅ t, L t) ≤ upper s := (ge_of_tendsto (lim (upper d))
    (Eventually.of_forall fun t => (hInf t).trans (h t).2)).trans su
  have j : lower s ≤ ⨆ t, L t := sl.trans (le_of_tendsto (lim (lower d))
    (Eventually.of_forall fun t => (h t).1.trans (hSup t)))
  have hs : ∀ x, Tendsto L atTop (nhds x) → s.Mem x := fun _ hx =>
    ⟨sl.trans (le_of_tendsto_of_tendsto' (lim _) hx fun t => (h t).1),
     (le_of_tendsto_of_tendsto' hx (lim _) fun t => (h t).2).trans su⟩
  refine ⟨?_, ?_, ?_, hs⟩
  · have b := And.intro (le_ciInf below) (le_min ((hInf 0).trans_eq h₀) i)
    simpa [lower, upper, s, ends, MemAt, one, ofInt, ofIntAt, pow2_eq, ← min_div_div_right (two_pow_pos P).le]
      using b
  · have b := And.intro (max_le (h₀.symm.trans_le (hSup 0)) j) (ciSup_le above)
    simpa [lower, upper, s, ends, MemAt, one, ofInt, ofIntAt, pow2_eq, ← max_div_div_right (two_pow_pos P).le]
      using b
  · intro t
    simpa [lower, upper, s, ends, MemAt, one, ofInt, ofIntAt, pow2_eq, ← min_div_div_right (two_pow_pos P).le,
      ← max_div_div_right (two_pow_pos P).le] using And.intro (below t) (above t)

private lemma Encloses.tighten {L : ℕ → ℝ} {e : Ends} {b : Ival}
    (h : Encloses e L) (hb : ∀ t, lower b ≤ L t) : Encloses (e.tighten b) L := by
  obtain ⟨low, high, rows, stationary⟩ := h
  simp only [Encloses, Ends.tighten, MemAt, Int.cast_max, ← max_div_div_right (two_pow_pos P).le, max_le_iff]
  exact ⟨⟨⟨low.1, le_ciInf hb⟩, low.2⟩, high,
    fun t => ⟨⟨(rows t).1, hb t⟩, (rows t).2⟩,
    fun x hx => ⟨⟨(stationary x hx).1, ge_of_tendsto hx (Eventually.of_forall hb)⟩, (stationary x hx).2⟩⟩

theorem check_sound {a c r l h : ℚ} {f : Poly} {n : ℕ} {e : Ends} (ok : check a c r f n l h = some e)
    {q : ℝ} (hl : (l:ℝ) ≤ q) (hh : q ≤ h) :
    e.low.pos = true ∧ 0 < A f q n ∧ Encloses e (lift a c r f n q) := by
  unfold check at ok
  dsimp only at ok
  split at ok
  · rename_i valid
    obtain ⟨ha, hr, h0, _, hj, positive⟩ := valid
    cases ok
    have hq : 0 ≤ q := (show (0:ℝ) ≤ l by exact_mod_cast h0).trans hl
    have ha' : (a:ℝ) ≠ 0 := by exact_mod_cast ha
    have hr' : (r:ℝ)^2 < 1 := by exact_mod_cast hr
    let u : Jet := ⟨ofRat 0 h, one⟩
    let j := energy f u n
    let d := ((ofRat l h).neg.mul j.slope).mul j.val.inv
    have model (w : ℝ) (hw : 0 ≤ w) (hw' : w ≤ 1) :
        Models (q*w - q) j (A f (q*w) n) (A f q n) := by
      apply Models.iter
      exact ⟨mem_ofRat (by simpa using mul_nonneg hq hw) ((mul_le_of_le_one_right hq hw').trans hh),
        mem_ofRat (by simpa using hq) hh, 1, mem_one, by ring⟩
    have hv := (model 1 zero_le_one le_rfl).2.1
    have hA := pos_sound hj hv
    have hok : j.val.invOk = true := by
      change j.val.pos = true at hj
      unfold pos at hj
      simp only [invOk, hj, Bool.true_or]
    have inv := Ival.mem_inv hv hok
    have sec (w : ℝ) (hw : 0 ≤ w) (hw' : w ≤ 1) :
        ∃ z, d.Mem z ∧ w * A f (q*w) n / A f q n = w + z * (w - w^2) := by
      obtain ⟨s, hs, he⟩ := (model w hw hw').2.2
      refine ⟨_, mem_mul (mem_mul (memAt_neg (mem_ofRat hl hh)) hs) inv, ?_⟩
      rw [sub_eq_iff_eq_add.mp he]
      field_simp
      ring
    obtain ⟨_, ⟨h₁, h₂⟩, _⟩ := sec 1 zero_le_one le_rfl
    have hp : (power a c r : ℝ) =
        ((a:ℝ)^4 + (c:ℝ)^4 * (r:ℝ)^4 / (1-(r:ℝ)^4)) / ((a:ℝ)^2 + (c:ℝ)^2 * (r:ℝ)^2 / (1-(r:ℝ)^2))^2 := by
      simp [power]
    obtain ⟨lim, le⟩ := power_bound ha' hr' c
    rw [← hp] at lim le
    refine ⟨positive, hA, Encloses.tighten (envelope (h₁.trans h₂) ?_ lim le (concentration_le ha' c r)
      (row_bounds ha' sec)) ?_⟩
    · simp [lift, v, mass, tap, ha', hA.ne']
    · intro t
      let b := j.val.mul j.val.inv
      have total : (∑ k ∈ range (t+1), v a c r t k * lower b) = lower b := by
        rw [← sum_mul, sum_v ha', one_mul]
      change lower b ≤ _
      rw [← total]
      apply sum_le_sum
      intro k hk
      obtain ⟨hl, hh⟩ := v_unit (c := (c:ℝ)) (r := (r:ℝ)) ha' t k hk
      rw [div_eq_mul_inv, mul_assoc]
      exact mul_le_mul_of_nonneg_left (mem_mul (model _ hl hh).1 inv).1 hl
  · simp at ok

end
end TensorEngine.Core.Lag
