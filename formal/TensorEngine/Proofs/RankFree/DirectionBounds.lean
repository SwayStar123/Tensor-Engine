-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.RankFree.FrozenStats
import TensorEngine.Proofs.RankFree.PivotRates
import TensorEngine.Proofs.RankFree.Reduction
import TensorEngine.Proofs.Programs.Measurable.IdentifyChol
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.Blocks.RectZdot.ClassGauss

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma pure_growth_moments (S : Set ℕ) {k t : ℕ} (hk : k < K) (ht : t < k)
    (hm : P.Mixed S) (hp : P.prefix .fast S k) (hg : P.pureGrowth S t) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t) := by
  obtain ⟨ρ, hρ, A, hA, p, hg⟩ := hg
  let c : Row (count L P.stage t) := fun l => P.star t l
  let θ (n : ℕ) (W : Draw M n) : Row (count L P.stage t) := fun l => P.emp (P.rows t n W) l
  have hθ := P.scalarCv_prefix_of_mixed hm ht.le hk.le hp.2.1
  have hcube := Mode.fast.cv_map_tuple θ c (fun l => hθ l l.isLt) (fun a => ‖a - c‖)
    ((continuous_id.sub continuous_const).norm.continuousAt)
  have hbad : Rate.FastRate fun n => matsLaw M n {W | ρ < ‖θ n W - c‖} := by
    apply Rate.FastRate.mono _ (hcube ρ hρ)
    intro n _
    apply measure_mono
    intro W hW
    simpa only [sub_self, norm_zero, sub_zero, abs_of_nonneg (norm_nonneg _)] using hW.le
  intro r hr
  have hm' := masked_pow_avg_bdd P .fast S (moments_restrict P .fast S ht.le hp.2.2) (p * (2 * r))
  apply Mode.bdd_fast_of_le_off hbad
    (Mode.bdd_mul .fast (Mode.bdd_const .fast (A ^ (2 * r))) hm'
      (fun _ _ => div_nonneg (sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg _)))
  intro n W hW
  have hθW : ‖θ n W - c‖ ≤ ρ := not_lt.mp hW
  rw [GenX.xin_gvarsT_stage P.mat P.tr P.input le_rfl ht.le W]
  have hx (i : Fin n) : GenX.xin P.input (P.rows t n W) t i =
      P.φ t (P.rows t n W i, θ n W) := by
    simp [GenX.xin, Program.input, θ, ht.trans hk]
  unfold mom avg
  rw [← mul_div_assoc, Finset.mul_sum]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  refine Finset.sum_le_sum fun i _ => ?_
  rw [hx, pow_mul]
  simp only [← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (hg _ _ hθW) _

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
      simp only [x, GenX.xin_gvarsT_stage P.mat P.tr P.input le_rfl hj.1.le W,
        GenX.xin, dite_eq_left le_rfl, Program.input, ite_eq_left (hj.1.trans hk)]
      rfl
    have hy (n : ℕ) (W : Draw M n) (i : Fin n) :
        y j n W i = P.φ j (P.frozenRows j n W i, fun l => P.star j l) := by
      have hr := congrFun (GenX.gvarsT_restrictD P.mat P.tr
        (Measurable.rowX 1 (P.frozen K)) hj.1.le W) i
      simpa only [y, f, inp, dite_eq_left hj.1.le, one_mul,
        P.frozen_gate_eq K j (hj.1.trans hk)] using
        congrArg (fun u => P.φ j (u, fun l => P.star j l)) hr
    simpa only [ip_self, Stab.ms, Pi.sub_apply, hx, hy, sq_abs, avg] using hc
  let Y (n : ℕ) (W : Draw M n) := ip (x b n W) (x b n W) + ip (y a n W) (y a n W)
  let Z (n : ℕ) (W : Draw M n) :=
    ip (x a n W - y a n W) (x a n W - y a n W) +
      ip (x b n W - y b n W) (x b n W - y b n W)
  let U (n : ℕ) (W : Draw M n) := ip (x a n W) (x b n W) - ip (y a n W) (y b n W)
  have hy : Conv Rate.FastRate (fun n W => ip (y a n W) (y b n W)) (Measurable.popGram 1 (P.frozen K) (P.law k) a b) := by
    exact hstats.average _ ((hm a).mul (hm b)) ((hf a).mul (hf b))
  have hbdd : Mode.fast.bdd Y := by
    apply Mode.bdd_add .fast
    · simpa only [StableDeg.ip_self_eq_mom, show 2 * 1 = (2 : ℕ) by rfl] using
        pure_growth_moments P S hk hb.1 h hp hgb 1 Nat.one_pos
    · exact bdd_of_mode_cv .fast (hstats.average _ ((hm a).mul (hm a)) ((hf a).mul (hf a)))
  have hz : Conv Rate.FastRate Z 0 := by
    simpa only [Z, add_zero] using Mode.fast.cv_add (hav a ha) (hav b hb)
  have herr : Conv Rate.FastRate U 0 := by
    apply Mode.fast.cv_zero_of_cutoff hbdd hz
    intro B ε hε
    let δ := ε ^ 2 / (2 * (|B| + 1))
    have hδ : 0 < δ := by dsimp [δ]; positivity
    refine ⟨δ, hδ, fun n W hY hZ => ?_⟩
    let d := x a n W - y a n W
    let e := x b n W - y b n W
    have hu : U n W = ip d (x b n W) + ip (y a n W) e := by
      dsimp [U, d, e]
      rw [ip_sub_left, ← ip_sub_right]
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
  exact (by simpa only [zero_add] using Mode.fast.cv_add herr hy :
    Conv Rate.FastRate (fun n W => U n W + ip (y a n W) (y b n W)) _).congr he

lemma inverse_pivots_bdd {k : ℕ} (hk : k < K) {S : Set ℕ} (h : P.Mixed S)
    (hg : ∀ a b, P.opp a k → P.opp b k →
      Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
        (Measurable.popGram 1 (P.frozen K) (P.law k) a b))
    (hs : ∀ t, P.opp t k → P.pivot t = 0 → P.pivotStable t) :
    ∀ t, P.opp t k → Mode.fast.bdd fun n W =>
      (gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t)⁻¹ := by
  intro t ht
  let c := cls P.mat P.tr
  let w := oppClass P.mat P.tr k
  let Γ₀ := Measurable.popGram 1 (P.frozen K) (P.law k)
  let Γ (n : ℕ) (W : Draw M n) (a b : ℕ) :=
    if P.opp a k ∧ P.opp b k then GenX.empGram P.input (P.rows k n W) a b else Γ₀ a b
  have hΓ (a b : ℕ) : Conv Rate.FastRate (fun n W => Γ n W a b) (Γ₀ a b) := by
    by_cases h : P.opp a k ∧ P.opp b k
    · simpa only [Γ, if_pos h] using hg a b h.1 h.2
    · intro ε hε
      simp only [Γ, if_neg h, sub_self, abs_zero]
      exact Rate.FastRate.mono (fun n _ => by simp [not_le.mpr hε]) Rate.FastRate.zero
  have hpop (j : ℕ) (hj : j < k) :
      P.pivot j = cholRec c Γ₀ j j ^ 2 := by
    let φ := P.frozen K
    have hreg := frozen_poly P S h
    have hm a := (hreg a).1
    have hP := Measurable.polyClass (mat := P.mat) (tr := P.tr) (σ := 1)
      (θ := 1) hm (fun a => (hreg a).2)
    rw [Program.pivot, ← P.law_frozen_prefix (show j ≤ K from hj.le.trans hk.le),
      Measurable.qStar_eq_cholRec_sq (hP.memLp_inp hm)]
    congr 1
    refine cholRec_congr c j (fun a b ha hb => ?_) j
    dsimp [Γ₀]
    rw [← P.law_frozen_prefix hk.le]
    exact Measurable.popGram_stage hm hj.le ha hb
  have hactual (n : ℕ) (W : Draw M n) (j : ℕ) (hj : P.opp j k) :
      cholRec c (Γ n W) j j = gsNrm c (GenX.xin P.input (P.rows j n W)) j := by
    have hc := Blocks.cholRec_congr_class c w k
      (Γ := Γ n W) (Γ' := GenX.empGram P.input (P.rows k n W))
      (fun a b ha hb hca hcb => if_pos (And.intro (And.intro ha hca) (And.intro hb hcb)))
      j hj.1 hj.2 j
    rw [hc, GenX.empGram_eq_ip, ← (gs_chol c (GenX.xin P.input (P.rows k n W)) j).2]
    exact (gs_congr c _ j
      (fun a ha => GenX.xin_gvarsT_stage P.mat P.tr P.input ha hj.1.le W)).2.2.1
  have hz (j : ℕ) (hj : P.opp j k) :
      cholRec c Γ₀ j j ≠ 0 ∨ Rate.FastRate fun n => matsLaw M n {W | cholRec c (Γ n W) j j ≠ 0} := by
    by_cases h0 : cholRec c Γ₀ j j = 0
    · right
      have hp0 : P.pivot j = 0 := by rw [hpop j hj.1, h0]; norm_num
      simpa only [hactual _ _ j hj] using hs j hj hp0
    · exact Or.inl h0
  refine bdd_of_mode_cv .fast (c := (cholRec c Γ₀ t t)⁻¹) ?_
  have hcv := cholRec_cv_fast (μ := matsLaw M) c Γ Γ₀ hΓ t
    (fun j hj he => hz j ⟨hj.trans ht.1, he.trans ht.2⟩) t
  apply (inv_pivot_cv_fast hcv (hz t ht)).congr
  intro n W
  rw [hactual n W t ht]
  congr 1
  exact ((gs_congr c _ t (fun a ha =>
    GenX.xin_gvarsT_stage P.mat P.tr P.input ha (ht.1.trans hk).le W)).2.2.1).symm

/-- The residual-moment bound uses selected input moments and earlier flat directions. -/
lemma direction_rhs_bdd {k t r : ℕ} (hk : k < K) (ht : P.opp t k) (hr : 0 < r)
    (hx : Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hprev : ∀ j < t, P.opp j k → P.dirFlat j) :
    Mode.fast.bdd (fun n W =>
      let x := GenX.xin P.input (P.rows K n W)
      let c := cls P.mat P.tr
      ((t : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (x t) +
        ∑ j ∈ range t, if c j = c t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir c x j) else 0)) := by
  let x := GenX.xin P.input (P.rows K n W)
      let c := cls P.mat P.tr
      mom (2 * r) (gsDir c x t) ≤ ((gsNrm c x t)⁻¹) ^ (2 * r) *
        (((t : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (x t) +
          ∑ j ∈ range t, if c j = c t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir c x j) else 0))) :
    P.dirFlat t := by
  intro r hr
  let x (n : ℕ) (W : Draw M n) := GenX.xin P.input (P.rows K n W)
  let c := cls P.mat P.tr
  let X (n : ℕ) (W : Draw M n) := mom (2 * r) (x n W t)
  let U (j n : ℕ) (W : Draw M n) :=
    if c j = c t then ip (x n W t) (x n W t) ^ r * mom (2 * r) (gsDir c (x n W) j) else 0
  have hx' : Mode.fast.bdd X := by
    simpa only [X, x, GenX.xin_gvarsT_stage P.mat P.tr P.input ht.1.le hk.le] using hx
  have hu (j : ℕ) (hj : j ∈ range t) : Mode.fast.bdd (U j) := by
    by_cases hc : c j = c t
    · simp only [U, if_pos hc]
      have hprev' := hprev j (mem_range.mp hj) ⟨(mem_range.mp hj).trans ht.1, hc.trans ht.2⟩ r hr
      exact Mode.bdd_mul .fast
        (mode_bdd_mono .fast (fun n W => StableDeg.ip_pow_le_mom (x n W t) hr) hx') hprev'
        (fun _ _ => StableDeg.mom_nonneg _ _)
    · simpa only [U, if_neg hc] using Mode.bdd_const (M := M) .fast 0
  have hU (n : ℕ) (W : Draw M n) (j : ℕ) : 0 ≤ U j n W := by
    unfold U
    split_ifs
    · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (StableDeg.mom_nonneg _ _)
    · exact le_rfl
  exact Mode.bdd_mul .fast (Mode.bdd_const .fast (((t : ℝ) + 1) ^ (2 * r)))
    (Mode.bdd_add .fast hx' (Mode.bdd_sum .fast (range t) hu))
    (fun n W => add_nonneg (StableDeg.mom_nonneg _ _) (sum_nonneg (fun j _ => hU n W j)))

lemma direction_step_bdd {k t : ℕ} (hk : k < K) (ht : P.opp t k)
    (hInv : Mode.fast.bdd fun n W =>
      (gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t)⁻¹)
    (hx : ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hprev : ∀ j < t, P.opp j k → P.dirFlat j)
    (hdet : ∀ n W r, 0 < r →
      have hI := Mode.bdd_pow .fast hInv (fun _ _ => inv_nonneg.2 (Real.sqrt_nonneg _)) (2 * r)
  refine mode_bdd_mono .fast (fun n W => hdet n W r hr)
    (Mode.bdd_mul .fast hI (direction_rhs_bdd P hk ht hr (hx r hr) hprev) ?_)
  intro n W
  refine mul_nonneg (by positivity) (add_nonneg (StableDeg.mom_nonneg _ _) (sum_nonneg fun _ _ => ?_))
  split_ifs
  · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (StableDeg.mom_nonneg _ _)
  · exact le_rfl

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
