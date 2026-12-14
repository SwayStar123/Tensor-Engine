/- P479 H_k(C). Closing the link sends the input CLT floor to the output CLT floor exactly. -/
import TensorEngine.Proofs.DyckTracking.Feature

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

lemma Tracks.bound (H : Tracks U K R k) (hp : RegionPopulation U K R k) {a : C} {f : Row k → ℝ}
    (hr : Reads U a f) (hg : PolyBounded f) :
    ∃ B : ℝ, 0 < B ∧ ∀ᶠ x in high U K R k, emp x a f ≤ B := by
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  obtain ⟨D,hD,h⟩ := H.energy hp a p
  refine ⟨A*D+1,by positivity,h.mono fun x hx => ?_⟩
  refine le_trans ?_ ((mul_le_mul_of_nonneg_left hx hA).trans (le_add_of_nonneg_right zero_le_one))
  unfold emp
  rw [← winAvg_const_mul_window]
  refine winAvg_mono _ fun i _ => ?_
  rw [← hr.mask]
  exact (le_abs_self _).trans (hg _)

lemma proj_D (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    proj x t j j = feature U k t (rows x (Fin.castLE (le_outerWidth _ outC) j))^2 /
      (width x.i outC * empiricalD x t) := by
  unfold proj project empiricalD emp
  rw [winAvg_eq (le_outerWidth _ outC), ← mul_assoc, mul_inv_cancel₀ (width_pos _ _).ne', one_mul, sq]
  rfl

lemma proj_nonneg (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    0 ≤ proj x t j j := by
  rw [proj_D]
  exact div_nonneg (sq_nonneg _) (mul_nonneg (width_pos _ _).le (emp_square x _ _))

private lemma leverage_bound {n m q z ε l B : ℝ} (hn : 0 < n) (hl : 0 < l) (hq : l ≤ q)
    (hz : z^2 ≤ n*B) (he : 0 < ε) (hm : B/(ε*l)^2 ≤ m) (hm0 : 0 ≤ m) :
    z / (n*q) ≤ ε * √(m/n) := by
  rw [div_le_iff₀ (mul_pos hn (hl.trans_le hq))]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hq hn.le) (by positivity))
  apply le_of_sq_le_sq _ (by positivity)
  rw [mul_pow,mul_pow, sq_sqrt (by positivity), mul_pow]
  refine hz.trans ((mul_le_mul_of_nonneg_left ((div_le_iff₀ (by positivity)).mp hm) hn.le).trans_eq ?_)
  field_simp

private lemma ratio_bound {d x q y g ε L B r : ℝ} (hL : 0 < L) (hy : L ≤ y)
    (hd : |d| ≤ B * r) (he : 0 < ε) (hb : 0 ≤ B)
    (hx : |g * x - q*d| ≤ ε*L/(1+B) * r)
    (hq : |q-y| ≤ ε*L/(1+B)) : |g*x/y - d| ≤ ε*r := by
  rw [div_sub' (hL.trans_le hy).ne',abs_div,abs_of_pos (hL.trans_le hy),div_le_iff₀ (hL.trans_le hy)]
  have heq : g*x-y*d = (g*x-q*d)+(q-y)*d := by ring
  rw [heq]
  refine (abs_add_le _ _).trans (le_trans (add_le_add (d := ε*L/(1+B)*(B*r)) hx ?_) ?_)
  · rw [abs_mul]
    exact mul_le_mul hq hd (abs_nonneg _) (by positivity)
  · have hr : 0 ≤ r := nonneg_of_mul_nonneg_right ((abs_nonneg _).trans hx) (by positivity)
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hy (by positivity : 0 ≤ ε*r))
    field_simp
    exact le_of_eq (by ring)

variable (ht : Link U k t) (h : Admissible U K) (hk : k < K)
  (H : Tracks U K R k) (hp : RegionPopulation U K R k) (hp' : RegionPopulation U K R (k+1))
include ht h hk H hp hp'

lemma slope_and_leverage {ε : ℝ} (he : 0 < ε) :
    ∀ᶠ x in high U K R k,
      |slopeHat x t - slope U k t x.i.val| ≤ ε * span x.i k t ∧
      ∀ j, proj x t j j ≤ ε * floorScale x.i outC := by
  have handle (hz : ∀ᶠ x in high U K R k, empiricalD x t = 0)
      (hs : ∀ i : Region U K R, slope U k t i.val = 0) :
      ∀ᶠ x in high U K R k, |slopeHat x t - slope U k t x.i.val| ≤ ε * span x.i k t ∧
        ∀ j, proj x t j j ≤ ε * floorScale x.i outC := by
    filter_upwards [hz] with x hx
    simp only [slopeHat, hx, div_zero, hs, sub_self, abs_zero,proj_D,mul_zero]
    exact ⟨mul_nonneg he.le (span_pos _ _ _).le,fun _ => mul_nonneg he.le (floor_pos _ _).le⟩
  obtain ⟨V,d,_,hg⟩ := ht.feature_osc h hk
  have hg' : PolyBounded (feature U k t) := ⟨_,_,hg.growth⟩
  have hr := ht.read
  rcases ht with ⟨rfl,_⟩ | ht
  · exact handle (Eventually.of_forall fun x => by simp [empiricalD,emp,feature,winAvg]) (fun i => by simp [slope])
  have hg0 := opp_gram (R := R) ht h hk
  obtain ⟨l,S,hl,_,_,hpiv⟩ := hp.pivots t ht.1
  rcases hpiv with hv | hz
  case inr =>
    exact handle (H.zero hr hg.meas hg' hp (fun i => (hg0 i).trans (hz i))) fun i => by
      rw [slope,ite_eq_left ht.1]
      exact (h.regression i.val hk ht).1 (hz i).le
  obtain ⟨B,hB,hb⟩ := hp'.steins k (Nat.lt_succ_self _) t ht
  have h4 : PolyBounded fun u => (feature U k t u ^ 2)^2 := by
    simpa only [sq] using (hg'.mul hg').mul (hg'.mul hg')
  obtain ⟨D,hD,h4'⟩ := H.bound hp (a := outC)
    (fun u v h' => by rw [hr u v h']) h4
  let δ := ε * (l/2)/(1+B)
  have hδ : 0 < δ := by
    unfold δ
    positivity
  filter_upwards [H.square hr hg.meas hg' (lt_min (half_pos hl) hδ),cross_close ht h hk H hδ,h4',
    high_least.eventually (eventually_ge_atTop (D/(ε*(l/2))^2))] with x hq hcross hfour hm
  rw [hg0 x.i] at hq
  change |empiricalD x t - pivot U x.i.val t| ≤ _ at hq
  have hlow : l/2 ≤ empiricalD x t := by linarith [(abs_le.mp (le_min_iff.mp hq).1).1, hv x.i]
  constructor
  · rw [slope,ite_eq_left ht.1,slopeHat]
    refine ratio_bound (q := pivot U x.i.val t) (half_pos hl) hlow ((hb x.i).trans (mul_le_mul_of_nonneg_left
      (le_add_of_nonneg_right (floor_pos x.i outC).le) hB)) he hB ?_ ?_
    · rw [(h.regression x.i.val hk ht).2 (hl.trans_le (hv x.i)), ← mul_sub]
      exact hcross
    · rw [abs_sub_comm]
      exact (le_min_iff.mp hq).2
  · intro j
    rw [proj_D]
    refine leverage_bound (width_pos _ _) (half_pos hl) hlow ?_ he hm (Nat.cast_nonneg _)
    unfold emp at hfour
    rw [winAvg_eq (le_outerWidth _ _),inv_mul_le_iff₀ (width_pos _ _)] at hfour
    exact (single_le_sum (f := fun i : Fin (width x.i outC) =>
      (feature U k t (rows x (Fin.castLE (le_outerWidth _ _) i)) ^ 2)^2)
      (fun _ _ => sq_nonneg _) (mem_univ j)).trans hfour

omit ht hp hp' in
lemma scale_close {ε : ℝ} (he : 0 < ε) :
    ∀ᶠ x in high U K R k, |scaleHat x - scale x.i k| ≤ ε := by
  filter_upwards [H.square (gate_reads U k) (h.regular.1 k hk) (h.regular.2 k hk)
    (pow_pos he 2)] with x hx
  unfold scaleHat scale
  rw [h.pivot_eq x.i.val hk]
  unfold pop at hx
  let a := emp x inC (fun u => gate U k u ^ 2)
  let b := ∫ u, gate U k u ^ 2 ∂lawAt U x.i.val k
  have ha : 0 ≤ a := emp_square x _ _
  have hb : 0 ≤ b := integral_nonneg fun _ => sq_nonneg _
  change |a - b| ≤ ε^2 at hx
  change |√a - √b| ≤ ε
  rw [abs_le]
  constructor
  · suffices H : √b ≤ ε + √a by linarith
    rw [sqrt_le_iff]
    refine ⟨by positivity,?_⟩
    nlinarith [sq_sqrt ha,sq_sqrt hb,mul_nonneg he.le (sqrt_nonneg a),(abs_le.mp hx).1]
  · suffices H : √a ≤ ε + √b by linarith
    rw [sqrt_le_iff]
    refine ⟨by positivity,?_⟩
    nlinarith [sq_sqrt ha,sq_sqrt hb,mul_nonneg he.le (sqrt_nonneg b),(abs_le.mp hx).2]

omit hp H h hk [Fintype C] [Nonempty C] in
lemma slope_bound :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i : Region U K R,
      |slope U k t i.val| ≤ B * U.refocusSum i.val k t := by
  rcases ht with ⟨rfl,_⟩ | ht
  · exact ⟨0,le_rfl,fun _ => by simp [slope]⟩
  simp only [slope,ite_eq_left ht.1]
  exact hp'.steins k (Nat.lt_succ_self _) t ht

end TensorEngine.DyckTracking
