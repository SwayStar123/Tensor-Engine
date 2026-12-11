import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.RankFree.PrefixLaw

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
    change ρ < ‖θ n W - c‖ at hW
    change ρ ≤ |‖θ n W - c‖ - ‖c - c‖|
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
  rw [hx, pow_mul (1 + ‖mask S (P.rows t n W i)‖) p (2 * r), ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (hg _ _ hθW) _

/-- The residual-moment bound uses selected input moments and earlier flat directions. -/
lemma direction_rhs_bdd {k t r : ℕ} (hk : k < K) (ht : P.opp t k) (hr : 0 < r)
    (hx : Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hprev : ∀ j < t, P.opp j k → P.dirFlat j) :
    Mode.fast.bdd (fun n W =>
      let x := GenX.xin P.input (P.rows K n W)
      let c := cls P.mat P.tr
      ((t : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (x t) +
        ∑ j ∈ range t, if c j = c t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir c x j) else 0)) := by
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
      let x := GenX.xin P.input (P.rows K n W)
      let c := cls P.mat P.tr
      mom (2 * r) (gsDir c x t) ≤ ((gsNrm c x t)⁻¹) ^ (2 * r) *
        (((t : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (x t) +
          ∑ j ∈ range t, if c j = c t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir c x j) else 0))) :
    P.dirFlat t := by
  intro r hr
  have hI := Mode.bdd_pow .fast hInv (fun _ _ => inv_nonneg.2 (Real.sqrt_nonneg _)) (2 * r)
  refine mode_bdd_mono .fast (fun n W => hdet n W r hr)
    (Mode.bdd_mul .fast hI (direction_rhs_bdd P hk ht hr (hx r hr) hprev) ?_)
  intro n W
  refine mul_nonneg (by positivity) (add_nonneg (StableDeg.mom_nonneg _ _) (sum_nonneg fun _ _ => ?_))
  split_ifs
  · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (StableDeg.mom_nonneg _ _)
  · exact le_rfl

end TensorEngine.Programs.RankFree
