/- A common chi-square margin for all builds in a monomial envelope.
   The exponents and the current ray are checked separately: a large
   reference fan alone does not give a width limit. -/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Algebra.Order.Ring.Star
import TensorEngine.Core.Spectral
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Core.Cert.Spectral

open TensorEngine.Rules Filter Topology
noncomputable section

/-- The three actual inequalities of the any-token theorem. -/
structure Window (n m : ℕ) (u ε : ℝ) : Prop where
  pos : 0 ≤ u
  low : (1 - ε) * n ≤ ((n : ℝ) - 1) - 2 * √(((n : ℝ) - 1) * u)
  high : ((n : ℝ) - 1) + 2 * √(((n : ℝ) - 1) * u) + 2 * u ≤ (1 + ε) * n
  out : (m : ℝ) + 2 * √(m * u) + 2 * u ≤ (1 + ε) * m

def errorAt (x : ℝ) := 2 * √x + 2*x

lemma window_of_ratio {n m : ℕ} {u ε : ℝ} (hn : 0 < (n : ℝ)) (hm : 0 < (m : ℝ)) (hu : 1 ≤ u)
    (hi : errorAt (u / n) ≤ ε) (ho : errorAt (u / m) ≤ ε) : Window n m u ε := by
  have aux (d : ℝ) (hd : 0 < d) (h : errorAt (u/d) ≤ ε) : 2 * √(d*u) + 2*u ≤ ε*d := by
    have root : √(d*u) = √(u/d)*d := by
      conv_rhs => rhs; rw [← Real.sqrt_sq hd.le]
      rw [← Real.sqrt_mul (by positivity : 0 ≤ u/d)]
      congr 1; field_simp
    rw [root]
    convert mul_le_mul_of_nonneg_right h hd.le using 1
    unfold errorAt; field_simp
  have hout := aux m hm ho
  have hin := aux n hn hi
  have hu' : 0 ≤ u := by linarith
  have hroot := Real.sqrt_le_sqrt (show ((n : ℝ) - 1)*u ≤ n*u by linarith)
  constructor <;> linarith

lemma margin_sound {d : ℕ} {u : ℚ} (h : margin d u = true) (hu : 1 ≤ (u : ℝ)) :
    0 < (d : ℝ) ∧ errorAt ((u : ℝ)/d) < 1 := by
  simp only [margin, Bool.and_eq_true, decide_eq_true_eq] at h
  have hd : (2 : ℝ)*u < d := by exact_mod_cast h.1
  have hh : (4 : ℝ)*d*u < (d-2*(u:ℝ))*(d-2*(u:ℝ)) := by exact_mod_cast h.2
  have hd' : 0 < (d : ℝ) := by linarith
  have hpos : 0 ≤ (u : ℝ) := by linarith
  have hx : (2 * √((u:ℝ)/d) * d)^2 = 4 * (d:ℝ) * u := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
    field_simp; ring
  refine ⟨hd', ?_⟩
  have hr : 2 * √((u:ℝ)/d) * d < d - 2 * (u : ℝ) :=
    lt_of_pow_lt_pow_left₀ 2 (by linarith) (by rw [hx, sq]; exact hh)
  unfold errorAt
  apply (mul_lt_mul_iff_left₀ hd').mp
  rw [add_mul, mul_assoc 2 ((u : ℝ) / d), div_mul_cancel₀ _ hd'.ne']
  linarith

def logQ (q : ℕ) := Real.log (3000000 * q)

theorem Tokens.enclosure {t : Tokens} (hc : 0 < t.count) :
    (t.lower : ℝ) ≤ logQ t.count ∧ logQ t.count ≤ t.upper := by
  have h : 0 < 3000000 * t.count := by omega
  have hb : (2 : ℝ)^t.bits ≤ 3000000 * t.count := by
    exact_mod_cast Nat.log2_self_le h.ne'
  have hu : (3000000 : ℝ) * t.count ≤ 2^(t.bits+1) := by
    exact_mod_cast ((Nat.log2_lt h.ne').mp (Nat.lt_succ_self _)).le
  have h1 := Real.log_le_log (by positivity) hb
  have h2 := Real.log_le_log (by positivity) hu
  rw [Real.log_pow] at h1 h2
  unfold logQ lower upper
  push_cast at *
  constructor
  · exact (mul_le_mul_of_nonneg_left (by linarith [Real.log_two_gt_d9] : (693:ℝ)/1000 ≤ Real.log 2)
      (Nat.cast_nonneg _)).trans h1
  · exact h2.trans (mul_le_mul_of_nonneg_left (by linarith [Real.log_two_lt_d9]) (by positivity))

structure Tokens.Valid (t : Tokens) (d : Family) : Prop where
  pos : 0 < t.count
  hu : 1 ≤ (t.upper : ℝ)
  nonshrink : ∀ a ∈ d.rows ++ d.cols, ∀ x, 0 ≤ a.2.get x
  aspect : ∀ x, d.fans.out.get x ≤ d.fans.inp.get x
  axes : t.axes ≠ []
  grows : ∀ x ∈ t.axes, 0 < d.fans.out.get x
  slopes : ∀ x, (t.powers.get x : ℝ) ≤ logQ t.count * d.fans.inp.get x ∧
                  (t.powers.get x : ℝ) ≤ logQ t.count * d.fans.out.get x
  inp : 0 < (d.fans.cols : ℝ) ∧ errorAt ((t.upper : ℝ)/d.fans.cols) < 1
  out : 0 < (d.fans.rows : ℝ) ∧ errorAt ((t.upper : ℝ)/d.fans.rows) < 1

theorem Tokens.valid {t : Tokens} {d : Family} (h : t.accept d = true) : t.Valid d := by
  simp only [accept, Family.nonshrinking, Family.covers, Bool.and_eq_true,
    decide_eq_true_eq, List.all_eq_true, Exp.le_true_iff, Exp.get_one, Exp.get_smul,
    Bool.not_eq_true', List.isEmpty_eq_false_iff, and_assoc] at h
  obtain ⟨hc, hu, hn, ha, hx, _, hg, ho, hi, hc', hr⟩ := h
  have hu' : 1 ≤ (t.upper : ℝ) := by exact_mod_cast hu
  refine ⟨hc, hu', hn, ha, hx, hg, ?_, margin_sound hc' hu', margin_sound hr hu'⟩
  intro x
  have hw (ds : List Extent) (hs : ds ⊆ d.rows ++ d.cols) : 0 ≤ (Spectral.powers ds).get x := by
    induction ds with
    | nil => simp [Spectral.powers]
    | cons e es ih =>
      change 0 ≤ (e.2.add (Spectral.powers es)).get x
      rw [Exp.get_add]
      exact add_nonneg (hn e (hs (by simp)) x) (ih (fun _ h => hs (List.mem_cons_of_mem _ h)))
  constructor
  · refine le_trans (b := (t.lower : ℝ) * d.fans.inp.get x) (by exact_mod_cast hi x) ?_
    exact mul_le_mul_of_nonneg_right (enclosure hc).1 (by exact_mod_cast hw d.cols (List.subset_append_right _ _))
  · refine le_trans (b := (t.lower : ℝ) * d.fans.out.get x) (by exact_mod_cast ho x) ?_
    exact mul_le_mul_of_nonneg_right (enclosure hc).1 (by exact_mod_cast hw d.rows (List.subset_append_left _ _))

/-- Positive rate on any declared axis forces positive growth of both
    fans; the aspect power cannot grow. -/
theorem Tokens.Valid.ray {t : Tokens} {d : Family} (h : t.Valid d) {r : String → ℝ}
    (hr : ∀ x, 0 ≤ r x) (hn : ∃ x ∈ t.axes, 0 < r x) :
    0 < Exp.val t.axes.toFinset r d.fans.out ∧
    Exp.val t.axes.toFinset r d.fans.out ≤ Exp.val t.axes.toFinset r d.fans.inp := by
  refine ⟨?_, Exp.val_mono _ _ hr h.aspect⟩
  obtain ⟨x, hx, hp⟩ := hn
  refine Finset.sum_pos' (fun y hy => mul_nonneg ?_ (hr y))
    ⟨x, List.mem_toFinset.mpr hx, mul_pos (by exact_mod_cast h.grows x hx) hp⟩
  exact_mod_cast (h.grows y (List.mem_toFinset.mp hy)).le

/-- The global budget reply, including the complete solve scope. -/
theorem tokenReply_sound {rows cols count seq : String} {axes : List String}
    (h : tokenReply rows cols count seq axes = true) :
    ∃ a b t, side rows = some a ∧ side cols = some b ∧ tokenFamily count seq axes = some t ∧
      t.Valid ⟨a,b⟩ := by
  unfold tokenReply at h
  split at h <;> try contradiction
  exact ⟨_, _, _, by assumption, by assumption, by assumption, Tokens.valid h⟩

private lemma error_mono {x y : ℝ} (h : x ≤ y) : errorAt x ≤ errorAt y :=
  add_le_add (by gcongr) (by gcongr)

/-- Nonincrease of log(3Q/δ) / fan. The physical build may have fewer
    tokens or larger fans than the family envelope; not the converse. -/
lemma log_ratio {q Q n N : ℕ} {a b : ℝ} (hq : 0 < q) (hQ : 0 < Q)
    (hn : 0 < (n : ℝ)) (_hb : 0 ≤ b) (hs : a ≤ logQ q * b)
    (hc : (Q : ℝ) ≤ q * Real.exp a) (hf : (n : ℝ) * Real.exp b ≤ N) :
    logQ Q / N ≤ logQ q / n := by
  have hpos : 0 < (N : ℝ) := lt_of_lt_of_le (by positivity) hf
  have hu : 0 ≤ logQ q := Real.log_nonneg (by exact_mod_cast (by omega : 1 ≤ 3000000*q))
  have hl : logQ Q ≤ logQ q + a := by
    have hl := Real.log_le_log (show (0:ℝ) < 3000000 * Q by positivity)
      (mul_le_mul_of_nonneg_left hc (by norm_num : (0:ℝ) ≤ 3000000))
    rwa [← mul_assoc, Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp] at hl
  rw [div_le_div_iff₀ hpos hn]
  calc
    _ ≤ (logQ q * Real.exp b) * n := mul_le_mul_of_nonneg_right
      (hl.trans ((add_le_add_right hs _).trans (by
        nlinarith [mul_le_mul_of_nonneg_left (Real.add_one_le_exp b) hu]))) hn.le
    _ = logQ q * (n * Real.exp b) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hf hu

def Tokens.eps (t : Tokens) (f : Fans) :=
  max (errorAt (logQ t.count/f.cols)) (errorAt (logQ t.count/f.rows))

theorem Tokens.Valid.finite {t : Tokens} {d : Family} (h : t.Valid d) (s : String → ℝ)
    (hs : ∀ x, 0 ≤ s x) {n m Q : ℕ} (hQ : 0 < Q)
    (hc : (Q : ℝ) ≤ t.count * Real.exp (Exp.val t.axes.toFinset s t.powers))
    (hi : (d.fans.cols : ℝ) * Real.exp (Exp.val t.axes.toFinset s d.fans.inp) ≤ n)
    (ho : (d.fans.rows : ℝ) * Real.exp (Exp.val t.axes.toFinset s d.fans.out) ≤ m) :
    t.eps d.fans < 1 ∧ Window n m (logQ Q) (t.eps d.fans) ∧
      3 * (Q : ℝ) * Real.exp (-logQ Q) ≤ 1 / 1000000 := by
  have slope (v : Exp) (hv : ∀ x, (t.powers.get x : ℝ) ≤ logQ t.count * v.get x) :
      Exp.val t.axes.toFinset s t.powers ≤ logQ t.count * Exp.val t.axes.toFinset s v := by
    unfold Exp.val
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun x _ => by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (hv x) (hs x)
  have he : 1 ≤ logQ Q := by
    have h4 : Real.log ((2 : ℝ)^2) ≤ logQ Q := Real.log_le_log (by norm_num) (by
      exact_mod_cast (by omega : 2^2 ≤ 3000000*Q))
    rw [Real.log_pow] at h4
    push_cast at h4
    linarith [Real.log_two_gt_d9]
  have hip : 0 < (n : ℝ) := lt_of_lt_of_le (mul_pos h.inp.1 (Real.exp_pos _)) hi
  have hop : 0 < (m : ℝ) := lt_of_lt_of_le (mul_pos h.out.1 (Real.exp_pos _)) ho
  have hw : 0 ≤ Exp.val t.axes.toFinset s d.fans.out :=
    Finset.sum_nonneg fun x hx => mul_nonneg
      (by exact_mod_cast (h.grows x (List.mem_toFinset.mp hx)).le) (hs x)
  have hb := hw.trans (Exp.val_mono _ _ hs h.aspect)
  have hi' := (error_mono (div_le_div_of_nonneg_right (enclosure h.pos).2 h.inp.1.le)).trans_lt h.inp.2
  have ho' := (error_mono (div_le_div_of_nonneg_right (enclosure h.pos).2 h.out.1.le)).trans_lt h.out.2
  refine ⟨max_lt hi' ho', window_of_ratio hip hop he ?_ ?_, ?_⟩
  · apply le_max_of_le_left
    exact error_mono (log_ratio h.pos hQ h.inp.1 hb (slope _ fun x => (h.slopes x).1) hc hi)
  · apply le_max_of_le_right
    exact error_mono (log_ratio h.pos hQ h.out.1 hw (slope _ fun x => (h.slopes x).2) hc ho)
  · have hp : (0:ℝ) < Q := by exact_mod_cast hQ
    rw [Real.exp_neg, logQ, Real.exp_log (by positivity)]
    field_simp; norm_num

/-- A growing 512 × 256 source with 8192 tokens and linearly growing
    sequence length. Adding a coordinate ray with fixed fans fails. -/
theorem token_witness :
    let w : Exp := [("width",1)]
    let t : Tokens := ⟨8192,w,["width"]⟩
    let d : Family := ⟨[(512,w)],[(256,w)]⟩
    t.Valid d ∧ ({t with axes := ["width","copies"]}).accept d = false := by
  intro w t d
  have hw (n : ℕ) : powers [(n,w)] = w := by
    simp [powers, Exp.add, Exp.combine, Exp.axes, Exp.build, Exp.one, Exp.sortAxes, Exp.get_cons, Exp.get_nil, w]
    rfl
  have hb : (3000000 * 8192 : ℕ).log2 = 34 := (Nat.log2_eq_iff (by decide : 3000000 * 8192 ≠ 0)).mpr (by decide)
  refine ⟨Tokens.valid ?_, ?_⟩
  all_goals
    simp only [Tokens.accept, Family.covers, Tokens.upper, Tokens.lower, Family.fans, d, hw, t, Tokens.bits, hb]
    simp only [Family.nonshrinking, Bool.and_eq_true, List.all_eq_true, Exp.le_true_iff, Exp.get_smul, Exp.get_one]
    norm_num [Exp.axes, Exp.get_cons, Exp.one,
      margin, base, w, Exp.get_nil]
  constructor <;> intro x <;> split_ifs <;> norm_num

end
end TensorEngine.Core.Cert.Spectral
