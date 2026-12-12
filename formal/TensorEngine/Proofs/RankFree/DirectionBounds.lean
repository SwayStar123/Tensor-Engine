import TensorEngine.Proofs.RankFree.AdmissionPivotRate
import TensorEngine.Proofs.RankFree.DirectionArithmetic
import TensorEngine.Proofs.RankFree.OscTransfer
import TensorEngine.Proofs.RankFree.PrefixRestrict

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

set_option maxHeartbeats 600000 in
lemma opposite_gram_cv (S : Set ℕ) {k a b : ℕ} (hk : k < K) (ha : P.opp a k) (hb : P.opp b k)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hga : P.pureGrowth S a) (hgb : P.pureGrowth S b) :
    Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
      (Measurable.popGram 1 (P.frozen K) (P.law k) a b) := by
  let x (j n : ℕ) (W : Draw M n) := GenX.xin P.input (P.rows k n W) j
  let f (j : ℕ) := inp 1 (P.frozen K) k j
  let y (j n : ℕ) (W : Draw M n) : Row n := fun i => f j (P.frozenRows k n W i)
  have hreg := frozen_poly P S h
  have hstats := frozen_stats P hk.le hreg
  have hf (j : ℕ) : Measurable.PolyBounded (f j) := Measurable.polyBounded_inp (fun j => (hreg j).2) j
  have hm (j : ℕ) : Measurable (f j) := Measurable.measurable_inp (fun j => (hreg j).1) k j
  have hav (j : ℕ) (hj : P.opp j k) :
      Conv Rate.FastRate (fun n W => ip (x j n W - y j n W) (x j n W - y j n W)) 0 := by
    have hp' := prefix_restrict P .fast S hj.1.le hk.le h hp
    have hc := mixed_transfer P .fast S (hj.1.le.trans hk.le) (Or.inr rfl)
      (frozen_stats P (hj.1.le.trans hk.le) hreg) hp'.1 hp'.2.2
      (fun n W l => P.emp (P.rows j n W) l) (fun l => P.star j l)
      (fun l => hp'.2.1 l l.isLt) (P.φ j) (h.gate j (hj.1.trans hk))
    have hx (n : ℕ) (W : Draw M n) (i : Fin n) :
        x j n W i = P.φ j (P.rows j n W i, fun l => P.emp (P.rows j n W) l) := by
      have hrow := GenX.xin_gvarsT_stage P.mat P.tr P.input (a := j) le_rfl hj.1.le W
      unfold x
      rw [hrow, GenX.xin, dite_eq_left le_rfl, Program.input, ite_eq_left (hj.1.trans hk)] <;> rfl
    have hy (n : ℕ) (W : Draw M n) (i : Fin n) :
        y j n W i = P.φ j (P.frozenRows j n W i, fun l => P.star j l) := by
      have hr := congrFun (GenX.gvarsT_restrictD P.mat P.tr
        (Measurable.rowX 1 (P.frozen K)) hj.1.le W) i
      simpa only [y, f, inp, dite_eq_left hj.1.le, Pi.one_apply, one_mul,
        P.frozen_gate_eq K j (hj.1.trans hk)] using
        congrArg (fun u => P.φ j (u, fun l => P.star j l)) hr
    simpa only [Mode.rate, ip_self, Stab.ms, Pi.sub_apply, hx, hy, sq_abs, avg] using hc
  let Y (n : ℕ) (W : Draw M n) := ip (x b n W) (x b n W) + ip (y a n W) (y a n W)
  let Z (n : ℕ) (W : Draw M n) :=
    ip (x a n W - y a n W) (x a n W - y a n W) +
      ip (x b n W - y b n W) (x b n W - y b n W)
  let U (n : ℕ) (W : Draw M n) := ip (x a n W) (x b n W) - ip (y a n W) (y b n W)
  have hy : Conv Rate.FastRate (fun n W => ip (y a n W) (y b n W))
      (Measurable.popGram 1 (P.frozen K) (P.law k) a b) := by
    have hh := hstats.average (fun u : Row k => f a u * f b u) ((hm a).mul (hm b)) ((hf a).mul (hf b))
    exact hh
  have hbdd : Mode.fast.bdd Y := by
    apply Mode.bdd_add .fast
    · simpa only [StableDeg.ip_self_eq_mom, show 2 * 1 = (2 : ℕ) by rfl] using
        pure_growth_moments P S hk hb.1 h hp hgb 1 Nat.one_pos
    · exact bdd_of_mode_cv .fast
        (hstats.average (fun u : Row k => f a u * f a u) ((hm a).mul (hm a)) ((hf a).mul (hf a)))
  have hz : Conv Rate.FastRate Z 0 := by
    simpa only [Mode.rate, Z, add_zero] using Mode.fast.cv_add (hav a ha) (hav b hb)
  have herr : Conv Rate.FastRate U 0 := by
    apply Mode.fast.cv_zero_of_cutoff hbdd hz
    intro B ε hε
    let δ := ε ^ 2 / (2 * (|B| + 1))
    have hδ : 0 < δ := by dsimp [δ]; positivity
    refine ⟨δ, hδ, fun n W hY hZ => ?_⟩
    let d := x a n W - y a n W
    let e := x b n W - y b n W
    have hu : U n W = ip d (x b n W) + ip (y a n W) e := by
      have h₁ : ip d (x b n W) = ip (x a n W) (x b n W) - ip (y a n W) (x b n W) :=
        ip_sub_left _ _ _
      have h₂ : ip (y a n W) e = ip (y a n W) (x b n W) - ip (y a n W) (y b n W) :=
        (ip_sub_right _ _ _).symm
      dsimp only [U]
      rw [h₁, h₂]
      ring
    have hU : |U n W| ^ 2 ≤ 2 * (Y n W * Z n W) := by
      rw [hu, sq_abs]
      have h1 := StableDeg.ip_sq_le d (x b n W)
      have h2 := StableDeg.ip_sq_le (y a n W) e
      have h0 (x y : ℝ) : (x + y) ^ 2 ≤ 2 * (x ^ 2 + y ^ 2) := by nlinarith only [sq_nonneg (x - y)]
      refine (h0 _ _).trans ?_
      change _ ≤ 2 * ((ip (x b n W) (x b n W) + ip (y a n W) (y a n W)) * (ip d d + ip e e))
      nlinarith only [h1, h2, mul_nonneg (ip_self_nonneg (x b n W)) (ip_self_nonneg e),
        mul_nonneg (ip_self_nonneg (y a n W)) (ip_self_nonneg d)]
    have hz0 : 0 ≤ Z n W := add_nonneg (ip_self_nonneg _) (ip_self_nonneg _)
    have hzl := (le_abs_self _).trans_lt hZ
    have hlim : 2 * (|B| + 1) * δ = ε ^ 2 := by dsimp [δ]; field_simp
    have hsmall : 2 * (Y n W * Z n W) < ε ^ 2 := by
      rw [← hlim, mul_assoc]
      exact mul_lt_mul_of_pos_left
        ((mul_le_mul_of_nonneg_right (hY.trans (by linarith [le_abs_self B])) hz0).trans_lt
          (mul_lt_mul_of_pos_left hzl (by positivity))) (by norm_num)
    by_contra! he
    exact (not_lt_of_ge (pow_le_pow_left₀ hε.le he 2)) (hU.trans_lt hsmall)
  have he (n : ℕ) (W : Draw M n) :
      U n W + ip (y a n W) (y b n W) = GenX.empGram P.input (P.rows k n W) a b := by
    simp only [U, sub_add_cancel, GenX.empGram_eq_ip, x]
  exact (by simpa only [Mode.rate, zero_add] using Mode.fast.cv_add herr hy :
    Conv Rate.FastRate (fun n W => U n W + ip (y a n W) (y b n W)) _).congr he

lemma flat_of_gram_and_stable {k : ℕ} (hk : k < K) {S : Set ℕ} (h : P.Mixed S)
    (hg : ∀ a b, P.opp a k → P.opp b k →
      Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
        (Measurable.popGram 1 (P.frozen K) (P.law k) a b))
    (hx : ∀ t, P.opp t k → ∀ r > 0,
      Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hs : ∀ t, P.opp t k → P.pivot t = 0 → P.pivotStable t) :
    ∀ t, P.opp t k → P.dirFlat t := by
  have hi := inverse_pivots_bdd P hk h hg hs
  intro t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    intro ht
    exact direction_step_bdd P hk ht (hi t ht) (hx t ht) (fun j hj => ih j hj)
      (fun n W r hr => StableDeg.mom_gsDir_le _ _ _ hr)

lemma flat_of_stable (S : Set ℕ) {k : ℕ} (hk : k < K) (h : P.Mixed S)
    (hp : P.prefix .fast S k)
    (hopp : ∀ t, P.opp t k → P.pureGrowth S t ∧ (P.pivot t = 0 → P.pivotStable t)) :
    ∀ t, P.opp t k → P.dirFlat t :=
  flat_of_gram_and_stable P hk h
    (fun a b ha hb => opposite_gram_cv P S hk ha hb h hp (hopp a ha).1 (hopp b hb).1)
    (fun t ht => pure_growth_moments P S hk ht.1 h hp (hopp t ht).1) (fun t ht => (hopp t ht).2)

lemma zdot_flat (hX : GenX.Meas P.input) {k t : ℕ} (hk : k < K) (ht : P.opp t k)
    (hx : Mode.fast.bdd fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))
    (hd : P.dirFlat t) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  intro r hr
  let a (n : ℕ) (W : Draw M n) := GenX.colOf (GenX.ansR P.mat P.tr P.input K W) t
  let x (n : ℕ) (W : Draw M n) := GenX.xin P.input (P.rows K n W) k
  let d (n : ℕ) (W : Draw M n) := gsDir (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t
  have ha : Mode.fast.bdd (fun n W => ip (a n W) (a n W) ^ r) :=
    mode_bdd_mono .fast (fun n W => StableDeg.ip_pow_le_mom (a n W) hr)
      (bdd_ans P .fast hX (ht.1.trans hk) hr)
  have hx' : Mode.fast.bdd (fun n W => ip (x n W) (x n W) ^ r) := by
    simpa only [ip_self, x, GenX.xin_gvarsT_stage P.mat P.tr P.input le_rfl hk.le] using
      Mode.bdd_pow .fast hx (fun _ _ => Stab.ms_nonneg _) r
  refine mode_bdd_mono .fast (fun n W => ?_)
    (Mode.bdd_mul .fast (Mode.bdd_mul .fast ha hx' (fun _ _ => pow_nonneg (ip_self_nonneg _) _))
      (hd r hr) (fun _ _ => StableDeg.mom_nonneg _ _))
  change mom (2 * r) (ip (a n W) (x n W) • d n W) ≤
    (ip (a n W) (a n W) ^ r * ip (x n W) (x n W) ^ r) * mom (2 * r) (d n W)
  rw [StableDeg.mom_smul, pow_mul, sq_abs, ← mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (sq_nonneg _) (StableDeg.ip_sq_le _ _) _)
    (StableDeg.mom_nonneg _ _)

lemma sum_of_terms {k : ℕ}
    (h : ∀ t, P.opp t k →
      ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t)) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r)
      (∑ t ∈ range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
        NoRank.zdot P.mat P.tr P.input n K W k t else 0) := by
  intro r hr
  let v (t n : ℕ) (W : Draw M n) : Row n :=
    if cls P.mat P.tr t = oppClass P.mat P.tr k then
      NoRank.zdot P.mat P.tr P.input n K W k t else 0
  have hb (t : ℕ) (ht : t ∈ range k) : Mode.fast.bdd (fun n W => mom (2 * r) (v t n W)) := by
    by_cases hc : cls P.mat P.tr t = oppClass P.mat P.tr k
    · simpa only [v, if_pos hc] using h t ⟨mem_range.mp ht, hc⟩ r hr
    · simpa only [v, if_neg hc, StableDeg.mom_zero_of_ne (by omega : 2 * r ≠ 0)] using
        Mode.bdd_const (M := M) .fast 0
  exact mode_bdd_mono .fast (fun n W => StableDeg.mom_sum_le (range k) (fun t => v t n W) hr)
    (Mode.bdd_mul .fast (Mode.bdd_const .fast (((range k).card : ℝ) ^ (2 * r)))
      (Mode.bdd_sum .fast (range k) hb) (fun _ _ => sum_nonneg fun _ _ => StableDeg.mom_nonneg _ _))

end TensorEngine.Programs.RankFree
