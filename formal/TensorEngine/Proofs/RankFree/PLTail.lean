-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PLIdentification

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma clamped_exec_agrees {ρ : ℝ} (hρ : 0 < ρ) {p : ℕ} (hφ : P.gatePL p) (hψ : P.scalarPL p)
    {n : ℕ} (_hn : 0 < n) (W : Draw M n)
    (hs : ∀ l < L, |(P.clamped ρ).emp ((P.clamped ρ).rows K n W) l - P.star K l| ≤ ρ) :
    (P.clamped ρ).rows K n W = P.rows K n W := by
  let Q := P.clamped ρ
  have hlocal (k j : ℕ) (hjk : j ≤ k) (hk : k ≤ K) (l : ℕ)
      (hl : l < count L P.stage j) : |Q.emp (Q.rows k n W) l - P.star j l| ≤ ρ := by
    obtain ⟨hL, hstage⟩ := P.lt_count_iff.1 hl
    have hlk : l < count L Q.stage k := P.lt_count_iff.2 ⟨hL, hstage.trans hjk⟩
    rw [← emp_rows_prefix Q hk W hlk, ← star_prefix_of_localPL P p hφ hψ (hjk.trans hk) le_rfl hl]
    exact hs l hL
  have hscalar (k : ℕ) (hk : k ≤ K) (hr : Q.rows k n W = P.rows k n W)
      (l : ℕ) (hl : l < count L P.stage k) : Q.emp (Q.rows k n W) l = P.emp (P.rows k n W) l := by
    induction l using Nat.strong_induction_on with
    | h l ih =>
      have hθ : (fun j : Fin l => Q.emp (Q.rows k n W) j) = fun j : Fin l => P.emp (P.rows k n W) j :=
        funext fun j => ih j j.isLt (j.isLt.trans hl)
      have hnorm : ‖(fun j : Fin l => Q.emp (Q.rows k n W) j) -
          (fun j : Fin l => P.star (P.stage l) j)‖ ≤ ρ := by
        refine (pi_norm_le_iff_of_nonneg hρ.le).2 fun j => ?_
        obtain ⟨hL, hstage⟩ := P.lt_count_iff.1 hl
        exact hlocal k (P.stage l) hstage hk j
          (P.lt_count_iff.2 ⟨j.isLt.trans hL, P.ordered j.isLt.le⟩)
      have hc := clamp_eq hρ.le hnorm
      have hlQ : l < count L Q.stage k := hl
      rw [emp_eq_of_lt Q _ hlQ, emp_eq_of_lt P _ hl]
      simp only [Q, Program.clamped]
      cases P.scalar l with
      | inr f =>
        change f (clamp _ ρ (fun j : Fin l => Q.emp (Q.rows k n W) j)) = _
        rw [hc, hθ]
      | inl f =>
        change (avg fun i => f (read (Q.rows k n W i) (P.stage l),
          clamp _ ρ (fun j : Fin l => Q.emp (Q.rows k n W) j))) = _
        rw [hc, hθ, hr]
  change Q.rows K n W = P.rows K n W
  suffices ∀ k ≤ K, Q.rows k n W = P.rows k n W by exact this K le_rfl
  intro k hk
  induction k with
  | zero => rfl
  | succ k ih =>
    have hkn : k < K := hk
    have hr := ih hkn.le
    have hnorm : ‖(fun j : Fin (count L P.stage k) => Q.emp (Q.rows k n W) j) -
        (fun j : Fin (count L P.stage k) => P.star k j)‖ ≤ ρ :=
      (pi_norm_le_iff_of_nonneg hρ.le).2 fun j => hlocal k k le_rfl hkn.le j j.isLt
    have hθ : (fun j : Fin (count L P.stage k) => Q.emp (Q.rows k n W) j) =
        fun j : Fin (count L P.stage k) => P.emp (P.rows k n W) j := funext fun j => hscalar k hkn.le hr j j.isLt
    have hx : GenX.xin Q.input (Q.rows k n W) k = GenX.xin P.input (P.rows k n W) k := by
      simp only [GenX.xin, dite_eq_left le_rfl]
      funext i
      change Q.input k (Q.rows k n W) i = P.input k (P.rows k n W) i
      simp only [Program.input, ite_eq_left hkn]
      change P.φ k (Q.rows k n W i, clamp (fun j => P.star k j) ρ (fun j => Q.emp (Q.rows k n W) j)) =
        P.φ k (P.rows k n W i, fun j => P.emp (P.rows k n W) j)
      rw [clamp_eq hρ.le hnorm, hθ, hr]
    have hmat : Q.mat = P.mat := rfl
    have htr : Q.tr = P.tr := rfl
    have hrow : GenX.gvarsT Q.mat Q.tr Q.input n k W = GenX.gvarsT P.mat P.tr P.input n k W := hr
    have hxin : GenX.xin Q.input (GenX.gvarsT Q.mat Q.tr Q.input n k W) k =
        GenX.xin P.input (GenX.gvarsT P.mat P.tr P.input n k W) k := hx
    change GenX.gvarsT Q.mat Q.tr Q.input n (k + 1) W = GenX.gvarsT P.mat P.tr P.input n (k + 1) W
    simp only [GenX.gvarsT]
    rw [hxin, hrow, hmat, htr]

private lemma Stretched.mono {b : ℝ} {f g : ℕ → ℝ≥0∞}
    (hfg : ∀ n ≥ 1, f n ≤ g n) (hg : Stretched b g) : Stretched b f := by
  obtain ⟨C, hC, c, hc, h⟩ := hg
  exact ⟨C, hC, c, hc, fun n hn => (hfg n hn).trans (h n hn)⟩

private lemma Stretched.lower {b b' : ℝ} {f : ℕ → ℝ≥0∞} (hbb : b ≤ b') (hf : Stretched b' f) :
    Stretched b f := by
  obtain ⟨C, hC, c, hc, h⟩ := hf
  refine ⟨C, hC, c, hc, fun n hn => (h n hn).trans (ENNReal.ofReal_le_ofReal ?_)⟩
  apply mul_le_mul_of_nonneg_left _ hC.le
  apply Real.exp_le_exp.mpr
  exact mul_le_mul_of_nonpos_left (Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn) hbb) (neg_nonpos.mpr hc.le)

private lemma Stretched.add {b : ℝ} {f g : ℕ → ℝ≥0∞} (hf : Stretched b f) (hg : Stretched b g) :
    Stretched b (fun n => f n + g n) := by
  obtain ⟨C, hC, c, hc, hf⟩ := hf
  obtain ⟨D, hD, d, hd, hg⟩ := hg
  refine ⟨C + D, add_pos hC hD, min c d, lt_min hc hd, fun n hn => ?_⟩
  have hx (A a : ℝ) (hA : 0 < A) (ha : min c d ≤ a) :
      A * Real.exp (-a * (n : ℝ) ^ b) ≤ A * Real.exp (-(min c d) * (n : ℝ) ^ b) :=
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr
      (mul_le_mul_of_nonneg_right (neg_le_neg ha) (by positivity))) hA.le
  refine (add_le_add ((hf n hn).trans (ENNReal.ofReal_le_ofReal (hx C c hC (min_le_left ..))))
    ((hg n hn).trans (ENNReal.ofReal_le_ofReal (hx D d hD (min_le_right ..))))).trans_eq ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_mul]

private lemma Stretched.finset_sum {ι : Type*} {b : ℝ} {f : ι → ℕ → ℝ≥0∞} (S : Finset ι)
    (h : ∀ i ∈ S, Stretched b (f i)) : Stretched b (fun n => ∑ i ∈ S, f i n) := by
  classical
  induction S using Finset.induction_on with
  | empty => exact ⟨1, zero_lt_one, 1, zero_lt_one, by simp⟩
  | insert j S hj ih =>
    simpa only [Finset.sum_insert hj] using (h j (Finset.mem_insert_self j S)).add
      (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

lemma unclamp_tails (p : ℕ) {ρ : ℝ} (hρ : 0 < ρ) (Q : Program M K L) (hQ : Q = P.clamped ρ)
    (hagree : ∀ n > 0, ∀ W : Draw M n,
      (∀ l < L, |Q.emp (Q.rows K n W) l - P.star K l| ≤ ρ) → Q.rows K n W = P.rows K n W)
    (hscalar : ∀ l : Fin L, Stretched (beta K p p) fun n =>
      matsLaw M n {W | ρ ≤ |Q.emp (Q.rows K n W) l - P.star K l|})
    (hmom : ∀ k < K, ∀ r > 0, Stretched (beta K p (2 * r - 1)) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (Q.rows K n W) k)}) :
    ∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)} := by
  classical
  intro k hk r hr
  let β := min (beta K p p) (beta K p (2 * r - 1))
  let A (n : ℕ) (l : Fin L) := {W : Draw M n | ρ ≤ |Q.emp (Q.rows K n W) l - P.star K l|}
  let B (n : ℕ) := {W : Draw M n |
    (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (Q.rows K n W) k)}
  have ha : Stretched β (fun n => ∑ l : Fin L, matsLaw M n (A n l)) :=
    Stretched.finset_sum Finset.univ (fun l _ => Stretched.lower (min_le_left ..) (hscalar l))
  have hb : Stretched β (fun n => matsLaw M n (B n)) :=
    Stretched.lower (min_le_right ..) (hmom k hk r hr)
  apply Stretched.mono _ (hb.add ha)
  intro n hn
  refine (measure_mono (t := B n ∪ ⋃ l ∈ (Finset.univ : Finset (Fin L)), A n l) ?_).trans
    ((measure_union_le _ _).trans (add_le_add_right (measure_biUnion_finset_le _ _) _))
  intro W hW
  by_cases hgood : ∀ l < L, |Q.emp (Q.rows K n W) l - P.star K l| ≤ ρ
  · apply Or.inl
    change _ < mom (2 * r) (GenX.colOf (Q.rows K n W) k)
    rw [hagree n hn W hgood]
    exact hW
  · push Not at hgood
    obtain ⟨l, hl, hbad⟩ := hgood
    exact Or.inr (Set.mem_iUnion.2 ⟨⟨l, hl⟩, Set.mem_iUnion.2 ⟨Finset.mem_univ _, hbad.le⟩⟩)

private lemma Stretched.fast {β : ℝ} {f : ℕ → ℝ≥0∞} (hβ : 0 < β) (hf : Stretched β f) :
    Rate.FastRate f := by
  obtain ⟨C, hC, c, hc, h⟩ := hf
  intro s
  obtain ⟨t, ht⟩ := exists_nat_ge ((s : ℝ) / β)
  have hst : (s : ℝ) ≤ β * (t : ℝ) := by linarith [(div_le_iff₀ hβ).mp ht]
  refine ⟨ENNReal.ofReal (C * t.factorial / c ^ t), ENNReal.ofReal_ne_top, fun n hn => ?_⟩
  have hn0 : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hnp : (n : ℝ) ^ s ≤ (n : ℝ) ^ (β * (t : ℝ)) := by
    rw [← Real.rpow_natCast]
    exact Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn) hst
  have h₀ : c ^ t * (n : ℝ) ^ s / t.factorial ≤ Real.exp (c * (n : ℝ) ^ β) := by
    refine le_trans ?_ (Real.pow_div_factorial_le_exp (c * (n : ℝ) ^ β) (by positivity) t)
    rw [mul_pow, ← Real.rpow_mul_natCast hn0.le]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hnp (by positivity)) (by positivity)
  refine (h n hn).trans ?_
  rw [← Rate.ofReal_div_pow _ (by omega)]
  apply ENNReal.ofReal_le_ofReal
  rw [neg_mul, Real.exp_neg, ← div_eq_mul_inv]
  calc
    _ ≤ C / (c ^ t * (n : ℝ) ^ s / t.factorial) := div_le_div_of_nonneg_left hC.le (by positivity) h₀
    _ = _ := by field_simp


lemma stretched_moments_fast (p : ℕ)
    (h : ∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
       matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)}) :
    P.momBdd .fast Set.univ K := by
  have hb (o : ℕ) : 0 < beta K p o := by
    unfold beta
    exact lt_min zero_lt_one (lt_min (by positivity) (by positivity))
  intro k hk _ r hr
  exact ⟨_, (h k hk r hr).fast (lt_min (hb p) (hb _))⟩

end TensorEngine.Programs.RankFree
