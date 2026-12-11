-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PivotDependency
import TensorEngine.Proofs.RankFree.PivotGrowth

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- The perturbation part uses the full scalar cube only through its fast complement bound. -/
lemma perturb_part_bdd {S : Set ℕ} {k t r : ℕ} (hk : k < K) (hr : 0 < r)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k)
    (_hsub : ∀ n (E : Fin n → Row k), P.checkInput hs.opposite.1 E = fun i =>
      P.φ k (Function.update (P.resRows k n E i) ⟨t, hs.opposite.1⟩ (P.checkColumn t E i),
        fun l => P.emp (P.resRows k n E) l)) :
    ResBdd fun n (E : Fin n → Row k) => mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput hs.opposite.1 E) •
        P.resDir E t) := by
  let ht : t < k := hs.opposite.1
  have hX := input_measurable P S h
  let F (n : ℕ) (A : Fin n → Row k) :=
    let G := GenX.Fprog P.mat P.tr P.input k A
    let d := gsDir (cls P.mat P.tr) (GenX.xin P.input G) t
    mom (2 * r) (ip (GenX.colOf A t) (GenX.xin P.input G k - P.substitutedOn ht G A) • d)
  have hF (n : ℕ) : Measurable (F n) := by
    have hG := GenX.measurable_Fprog P.mat P.tr P.input hX (n := n) k
    have hx j := GenX.measurable_xin_of hX hG j
    have hy := P.substitutedOn_measurable h hk ht hG measurable_id
    exact StableDeg.measurable_mom _
      ((measurable_ip (GenX.measurable_colOf_of measurable_id t) ((hx k).sub hy)).smul
        (measurable_gsDir (cls P.mat P.tr) hx t))
  obtain ⟨ρ, hρ, A, hA, p, ha⟩ := hs.coordinatePL ht
  let U (n : ℕ) (W : Draw M n) (i : Fin n) := 1 + ‖mask S (P.rows k n W i)‖
  let V (n : ℕ) (W : Draw M n) (i : Fin n) := 1 + ‖mask S (P.actualCheckRows ht W i)‖
  let Y (n : ℕ) (W : Draw M n) :=
    avg (fun i => |P.actualAnswer ht W i| ^ 4) +
      (18 * avg (fun i => U n W i ^ (2 * p)) + 2 * avg (fun i => V n W i ^ (2 * p)))
  have hY (n : ℕ) (W : Draw M n) : 0 ≤ Y n W := by
    unfold Y
    exact add_nonneg (avg_nonneg fun _ => by positivity)
      (add_nonneg (mul_nonneg (by norm_num) (avg_nonneg fun _ => by dsimp [U]; positivity))
        (mul_nonneg (by norm_num) (avg_nonneg fun _ => by dsimp [V]; positivity)))
  have hYr : Mode.fast.bdd Y := by
    have Mv := actual_answer_moment_bdd P hk.le ht (by decide : 0 < 5) hX
    have hY₀ := abs_pow_avg_bdd .fast 4 Mv
    have hY₁ := masked_pow_avg_bdd P .fast S hp.2.2 (2 * p)
    have hY₂ := checked_masked_pow_bdd P hk ht h hp hs.pure (2 * p)
    exact Mode.bdd_add .fast hY₀
      (Mode.bdd_add .fast (Mode.bdd_mul .fast (Mode.bdd_const .fast 18) hY₁
        (fun _ _ => avg_nonneg fun _ => by positivity))
        (Mode.bdd_mul .fast (Mode.bdd_const .fast 2) hY₂
          (fun _ _ => avg_nonneg fun _ => by positivity)))
  have hb : Mode.fast.bdd (fun n W => F n (GenX.ansR P.mat P.tr P.input k W)) := by
    have hM := Mode.bdd_pow .fast
      (Mode.bdd_mul .fast (Mode.bdd_const .fast A) hYr hY)
      (fun n W => mul_nonneg hA (hY n W)) (2 * r)
    apply Mode.bdd_fast_of_le_off (scalar_cube_fast P hp.2.1 hρ)
      (Mode.bdd_mul .fast hM (pivot_residual_moment_bdd P hk hr h hp hs)
        (fun _ _ => StableDeg.mom_nonneg _ _))
    intro n W hW
    let G := P.rows k n W
    let R := GenX.ansR P.mat P.tr P.input k W
    let x := GenX.xin P.input G
    let c := cls P.mat P.tr
    let d := gsDir c x t
    let b := P.actualPivot ht W
    let u := P.actualAnswer ht W
    let v := x k - P.substitutedOn ht G R
    let θ : Row (count L P.stage k) := fun l => P.emp G l
    have hθ : ‖θ - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ := not_lt.mp hW
    have hb0 : 0 ≤ b := Real.sqrt_nonneg _
    have hv (i : Fin n) : |v i| ≤ A * b * |u i| *
        (3 * U n W i ^ p + V n W i ^ p) := by
      have hd (i : Fin n) : P.actualCheckRows ht W i ⟨t, ht⟩ = G i ⟨t, ht⟩ - b * u i := by
        simp only [Program.actualCheckRows, Function.update_self, G, b, u]
      have hy (i : Fin n) : P.substitutedOn ht G R i =
          P.φ k (P.actualCheckRows ht W i, θ) := by
        simp only [Program.substitutedOn, Program.actualCheckRows, Program.actualPivot,
          Program.actualAnswer, GenX.colOf, dite_eq_left ht, G, R, θ]
      have hx (i : Fin n) : x k i = P.φ k (G i, θ) := by
        simp only [x, GenX.xin, dite_eq_left le_rfl, Program.input, ite_eq_left hk, θ]
        rfl
      have hstep := ha (G i) (P.actualCheckRows ht W i ⟨t, ht⟩) θ hθ
      have hEq : Function.update (G i) (⟨t, ht⟩ : Fin k) (P.actualCheckRows ht W i ⟨t, ht⟩) =
          P.actualCheckRows ht W i := by rw [hd]; rfl
      rw [hEq, hd] at hstep
      have hu1 : 1 ≤ U n W i := le_add_of_nonneg_right (norm_nonneg _)
      have hu2 : ‖mask S (G i)‖ ≤ U n W i := le_add_of_nonneg_left zero_le_one
      have hu3 : |G i ⟨t, ht⟩| ≤ U n W i := by
        have he := norm_le_pi_norm (mask S (G i)) ⟨t, ht⟩
        simp only [mask, if_pos hs.selected, Real.norm_eq_abs] at he
        exact he.trans hu2
      have hv' : |G i ⟨t, ht⟩ - b * u i| ≤ V n W i := by
        rw [← hd]
        have he := norm_le_pi_norm (mask S (P.actualCheckRows ht W i)) ⟨t, ht⟩
        simp only [mask, if_pos hs.selected, Real.norm_eq_abs] at he
        exact he.trans (le_add_of_nonneg_left zero_le_one)
      dsimp only [v, Pi.sub_apply]
      rw [hx, hy]
      apply hstep.trans
      rw [show G i ⟨t, ht⟩ - (G i ⟨t, ht⟩ - b * u i) = b * u i by ring, abs_mul,
        abs_of_nonneg hb0, ← mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      have h1 := one_le_pow₀ (n := p) hu1
      have h2 := pow_le_pow_left₀ (norm_nonneg _) hu2 p
      have h3 := pow_le_pow_left₀ (abs_nonneg _) hu3 p
      have h4 := pow_le_pow_left₀ (abs_nonneg _) hv' p
      linarith only [h1, h2, h3, h4]
    have hnorm : |ip u v| ≤ (A * b) * Y n W := by
      unfold ip
      rw [abs_div, abs_of_nonneg (show (0 : ℝ) ≤ n from Nat.cast_nonneg n)]
      refine (div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)).trans ?_
      change avg (fun i => |u i * v i|) ≤ _
      let z (i : Fin n) := |u i| ^ 4 + (18 * U n W i ^ (2 * p) + 2 * V n W i ^ (2 * p))
      have hz : avg z = Y n W := by simp only [z, Y, u, avg_add, avg_mul_const]
      rw [← hz, ← avg_mul_const]
      apply avg_le_avg
      intro i
      have hmul := mul_le_mul_of_nonneg_left (hv i) (abs_nonneg (u i))
      rw [abs_mul]
      refine hmul.trans ?_
      have hsum : (3 * U n W i ^ p + V n W i ^ p) ^ 2 ≤
          18 * U n W i ^ (2 * p) + 2 * V n W i ^ (2 * p) := by
        calc
          _ ≤ 2 * ((3 * U n W i ^ p) ^ 2 + (V n W i ^ p) ^ 2) :=
            quad_triangle (by dsimp [U]; positivity) (by dsimp [V]; positivity)
          _ = _ := by simp only [two_mul, pow_add]; ring
      have hlocal :
          |u i| ^ 2 * (3 * U n W i ^ p + V n W i ^ p) ≤
            |u i| ^ 4 + (18 * U n W i ^ (2 * p) + 2 * V n W i ^ (2 * p)) := by
        nlinarith only [hsum, sq_nonneg (|u i| ^ 2 - (3 * U n W i ^ p + V n W i ^ p)),
          sq_nonneg (|u i| ^ 2), sq_nonneg (3 * U n W i ^ p + V n W i ^ p)]
      calc
        _ = (A * b) * (|u i| ^ 2 * (3 * U n W i ^ p + V n W i ^ p)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hlocal (by positivity)
    have hr' (W : Draw M n) := (GenX.gvarsT_eq_Fprog P.mat P.tr P.input W k).1
    simp only [F, ← hr']
    change mom (2 * r) (ip u v • d) ≤ (A * Y n W) ^ (2 * r) * mom (2 * r) (gsRes c x t)
    rw [gsRes_eq, StableDeg.mom_smul, StableDeg.mom_smul,
      abs_of_nonneg (show 0 ≤ gsNrm c x t from hb0), ← mul_assoc, ← mul_pow]
    apply mul_le_mul_of_nonneg_right _ (StableDeg.mom_nonneg _ _)
    apply pow_le_pow_left₀ (abs_nonneg _)
    exact hnorm.trans_eq (by change A * b * Y n W = A * Y n W * b; ring)
  have hLaw := res_bdd_of_answers P hX F hF hb
  have he (n : ℕ) (E : Fin n → Row k) :
      F n (GenX.ansS P.mat P.tr P.input k E) = mom (2 * r)
        (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput ht E) • P.resDir E t) := by
    change mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k -
        P.substitutedOn ht (P.resRows k n E) (GenX.ansS P.mat P.tr P.input k E)) • P.resDir E t) = _
    rw [← substituted_gate_on_answers P ht E]
  simpa only [he] using hLaw

lemma zdot_of_resampled_parts {k t r : ℕ} (hk : k < K) (ht : t < k) (hr : 0 < r)
    (hX : GenX.Meas P.input)
    (ha : ResBdd fun n E =>
      mom (2 * r) (ip (P.resAnswer E t) (P.checkInput (n := n) ht E) • P.resDir E t))
    (hb : ResBdd fun n (E : Fin n → Row k) => mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput ht E) • P.resDir E t)) :
    Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  obtain ⟨B, hB⟩ := ha
  obtain ⟨C, hC⟩ := hb
  let F (n : ℕ) (A : Fin n → Row k) :=
    let G := GenX.Fprog P.mat P.tr P.input k A
    mom (2 * r) (ip (GenX.colOf A t) (GenX.xin P.input G k) •
      gsDir (cls P.mat P.tr) (GenX.xin P.input G) t)
  have hFM (n : ℕ) : Measurable (F n) := by
    have hG := GenX.measurable_Fprog P.mat P.tr P.input hX (n := n) k
    have hA : Measurable (fun A : Fin n → Row k => GenX.colOf A t) :=
      GenX.measurable_colOf_of measurable_id t
    have hx (j : ℕ) := GenX.measurable_xin_of hX hG j
    exact StableDeg.measurable_mom _ ((measurable_ip hA (hx k)).smul
      (measurable_gsDir (cls P.mat P.tr) hx t))
  have hR (n : ℕ) (W : Draw M n) :
      mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) =
        F n (GenX.ansR P.mat P.tr P.input k W) := by
    have hD := (gs_congr (cls P.mat P.tr)
      (x := GenX.xin P.input (P.rows K n W)) (x' := GenX.xin P.input (P.rows k n W)) t
      (fun j hj => GenX.xin_gvarsT_stage P.mat P.tr P.input (hj.trans ht.le) hk.le W)).1
    simp only [F, NoRank.zdot, ← (GenX.gvarsT_eq_Fprog P.mat P.tr P.input W k).1,
      GenX.colOf_ansR_stage P.mat P.tr P.input W ht hk.le, hD,
      GenX.xin_gvarsT_stage P.mat P.tr P.input le_rfl hk.le W]
  have hS (n : ℕ) (E : Fin n → Row k) : F n (GenX.ansS P.mat P.tr P.input k E) =
      mom (2 * r) (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k) • P.resDir E t) := rfl
  refine ⟨(2 : ℝ) ^ (2 * r) * (B + C), (hB.add hC).mono (fun n _ => ?_)⟩
  let S : Set (Fin n → Row k) := {A | (2 : ℝ) ^ (2 * r) * (B + C) < F n A}
  have hSm : MeasurableSet S := measurableSet_lt measurable_const (hFM n)
  simp only [hR]
  change matsLaw M n (GenX.ansR P.mat P.tr P.input k ⁻¹' S) ≤ _
  rw [← Measure.map_apply (GenX.measurable_ansR P.mat P.tr P.input hX k) hSm,
    answer_law_eq P.mat P.tr P.input hX, Measure.map_apply (GenX.measurable_ansS P.mat P.tr P.input hX k) hSm]
  refine (measure_mono (t := {E | B <
      mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ∪
    {E | C < mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput ht E) • P.resDir E t)}) ?_).trans
    (measure_union_le _ _)
  intro E hE
  by_contra hn
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hn
  let a := P.resAnswer E t
  let d := P.resDir E t
  let y := GenX.xin P.input (P.resRows k n E) k
  let x := P.checkInput ht E
  have he : ip a y • d = ip a x • d + ip a (y - x) • d := by
    have h' : ip a (y - x) = ip a y - ip a x := (ip_sub_right a y x).symm
    rw [← add_smul, h']
    congr 1
    ring
  change (2 : ℝ) ^ (2 * r) * (B + C) < F n (GenX.ansS P.mat P.tr P.input k E) at hE
  rw [hS] at hE
  change (2 : ℝ) ^ (2 * r) * (B + C) < mom (2 * r) (ip a y • d) at hE
  rw [he] at hE
  have hle := StableDeg.mom_sub_le (ip a x • d) (-(ip a (y - x) • d)) hr
  simp only [sub_neg_eq_add, StableDeg.mom_neg] at hle
  exact (not_lt_of_ge (hle.trans (mul_le_mul_of_nonneg_left (add_le_add hn.1 hn.2) (by positivity)))) hE

end TensorEngine.Programs.RankFree
