-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.LipConcentration
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.RankFree.ModeRate
import TensorEngine.Proofs.RankFree.OpNorm

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

private def cubePt {n L : ℕ} (c : Row L) (ρ : ℝ) (z : Fin L → Fin (n + 1)) : Row L :=
  fun j => c j - ρ + 2 * ρ * (z j : ℝ) / n

private lemma cubePt_in {n L : ℕ} (hn : 0 < n) (c : Row L) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (z : Fin L → Fin (n + 1)) : ‖cubePt c ρ z - c‖ ≤ ρ := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  refine (pi_norm_le_iff_of_nonneg hρ).2 fun j => ?_
  change |c j - ρ + 2 * ρ * (z j : ℝ) / n - c j| ≤ ρ
  have hz : (z j : ℝ) ≤ n := by exact_mod_cast (Nat.le_of_lt_succ (z j).isLt)
  have h := (div_le_iff₀ hn').2
    (mul_le_mul_of_nonneg_left hz (show 0 ≤ 2 * ρ by positivity))
  exact abs_le.2 ⟨by linarith [show 0 ≤ 2 * ρ * (z j : ℝ) / n by positivity], by linarith⟩

private lemma cubePt_near {n L : ℕ} (hn : 0 < n) {a c : Row L} {ρ : ℝ} (hρ : 0 < ρ)
    (ha : ‖a - c‖ ≤ ρ) : ∃ z : Fin L → Fin (n + 1), ‖a - cubePt c ρ z‖ ≤ 2 * ρ / n := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  let v (j : Fin L) := (a j - c j + ρ) * n / (2 * ρ)
  have hv (j : Fin L) : 0 ≤ v j ∧ v j ≤ n := by
    have hh := (pi_norm_le_iff_of_nonneg hρ.le).1 ha j
    change |a j - c j| ≤ ρ at hh
    obtain ⟨hl, hu⟩ := abs_le.mp hh
    unfold v
    have hn₀ : (0 : ℝ) ≤ n := hn'.le
    have hcap := mul_le_mul_of_nonneg_right (show a j - c j + ρ ≤ 2 * ρ by linarith) hn₀
    exact ⟨div_nonneg (mul_nonneg (by linarith) hn₀) (by positivity),
      (div_le_iff₀ (by positivity)).2 (by linarith only [hcap])⟩
  let z (j : Fin L) : Fin (n + 1) := ⟨⌊v j⌋₊, Nat.lt_succ_of_le (by
    exact_mod_cast (Nat.floor_le (hv j).1).trans (hv j).2)⟩
  refine ⟨z, (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_⟩
  have h₁ := Nat.floor_le (hv j).1
  have h₂ := Nat.lt_floor_add_one (v j)
  have he : a j - cubePt c ρ z j = (2 * ρ * (v j - (⌊v j⌋₊ : ℝ))) / n := by
    dsimp [cubePt, z, v]
    field_simp
    ring
  change |a j - cubePt c ρ z j| ≤ 2 * ρ / n
  rw [he, abs_of_nonneg (div_nonneg (mul_nonneg (by positivity) (sub_nonneg.mpr h₁)) hn'.le)]
  apply div_le_div_of_nonneg_right _ hn'.le
  have h := mul_le_mul_of_nonneg_left h₂.le (show 0 ≤ 2 * ρ by positivity)
  linarith only [h]

private lemma exponential_polynomial_bound {c D : ℝ} (hc : 0 < c) (hD : 0 ≤ D)
    {n r : ℕ} (hn : 0 < n) (hr : 0 < r) (p : ℕ) :
    D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ))) ≤
      D * Nat.factorial (p * r) / c ^ (p * r) / (n : ℝ) ^ p := by
  let x := c * (n : ℝ) ^ (1 / (r : ℝ))
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hx : 0 < x := mul_pos hc (Real.rpow_pos_of_pos hn' _)
  have hxp : x ^ (p * r) = c ^ (p * r) * (n : ℝ) ^ p := by
    dsimp [x]
    rw [mul_pow, ← Real.rpow_mul_natCast hn'.le,
      show (1 / (r : ℝ)) * ((p * r : ℕ) : ℝ) = p by
        push_cast
        have : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
        field_simp, Real.rpow_natCast]
  have h := Real.pow_div_factorial_le_exp x hx.le (p * r)
  have hf : 0 < (Nat.factorial (p * r) : ℝ) := by positivity
  have h' := mul_le_mul_of_nonneg_left ((div_le_iff₀ hf).1 h) (Real.exp_pos (-x)).le
  rw [← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul, hxp] at h'
  rw [div_div]
  refine (le_div_iff₀ (by positivity)).2 ?_
  have h'' := mul_le_mul_of_nonneg_left h' hD
  simpa only [mul_assoc, x, neg_mul] using h''

lemma uniform_cube_moments {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    (hsingle : ∀ k < K, ∀ r > 0, ∃ T > 0, ∃ D > 0, ∃ c > 0, ∀ n ≥ 1, ∀ a : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      matsLaw M n {W | W ∈ opEvent M n ∧ T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} ≤
        ENNReal.ofReal (D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ)))))
    (hδ : ∀ n > 0, ∀ k < K, ∀ a b : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ‖b - (fun l : Fin L => P.star K l)‖ ≤ ρ → ∀ W ∈ opEvent M n,
      euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k -
        GenX.colOf (P.fixedRows b (k + 1) n W) k) ≤ B * √(n : ℝ) * ‖a - b‖) :
    ∀ k < K, ∀ r > 0, ∃ T : ℝ, Rate.FastRate fun n =>
      matsLaw M n {W | ∃ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} := by
  intro k hk r hr
  obtain ⟨T, hT, D, hD, c, hc, htail⟩ := hsingle k hk r hr
  let θ : Row L := fun l => P.star K l
  let Y (n : ℕ) (a : Row L) (W : Draw M n) := GenX.colOf (P.fixedRows a (k + 1) n W) k
  let U := (2 * ρ * B) ^ (2 * r)
  let B₀ := (2 : ℝ) ^ (2 * r) * (U + T)
  refine ⟨B₀, ?_⟩
  have hop : Rate.FastRate fun n => matsLaw M n (opEvent M n)ᶜ := by
    simpa only [opEvent, Set.compl_setOf, not_forall] using (fast_op_norm_eight (M := M))
  have hgrid (n : ℕ) : Fintype.card (Fin L → Fin (n + 1)) = (n + 1) ^ L := by simp
  have hA (n : ℕ) (hn : 1 ≤ n) :
      {W : Draw M n | ∃ a : Row L, ‖a - θ‖ ≤ ρ ∧ B₀ < mom (2 * r) (Y n a W)} ⊆
      (opEvent M n)ᶜ ∪ ⋃ z : (Fin L → Fin (n + 1)),
        {W | W ∈ opEvent M n ∧ T < mom (2 * r) (Y n (cubePt θ ρ z) W)} := by
    rintro W ⟨a, ha, hbad⟩
    by_cases hw : W ∈ opEvent M n
    · right
      obtain ⟨z, hz⟩ := cubePt_near hn hρ ha
      refine Set.mem_iUnion.2 ⟨z, hw, ?_⟩
      let b := cubePt θ ρ z
      have hb := cubePt_in hn θ hρ.le z
      have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
      have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have hbound : euclid (Y n a W - Y n b W) ≤ 2 * ρ * B := by
        refine (hδ n hn k hk a b ha hb W hw).trans ?_
        refine (mul_le_mul_of_nonneg_left hz (by positivity : 0 ≤ B * √(n : ℝ))).trans ?_
        have hs : √(n : ℝ) ≤ n := Real.sqrt_le_self_iff.2 (Or.inr hn1)
        rw [← mul_div_assoc]
        apply (div_le_iff₀ hn').2
        have h := mul_le_mul_of_nonneg_left hs (show 0 ≤ 2 * ρ * B by positivity)
        linarith only [h]
      have hp : mom (2 * r) (Y n a W - Y n b W) ≤ U := by
        let x := Y n a W - Y n b W
        have hu (i : Fin n) : |x i| ^ (2 * r) ≤ U := by
          apply pow_le_pow_left₀ (abs_nonneg _)
          exact (ClipMom.abs_le_vn x i).trans (by rwa [← euclid_eq_vn])
        unfold mom
        apply (div_le_iff₀ hn').2
        exact (Finset.sum_le_sum fun i _ => hu i).trans_eq (by simp [nsmul_eq_mul, mul_comm])
      have he : Y n a W = (Y n a W - Y n b W) - (-Y n b W) := by abel
      rw [he] at hbad
      have hle := StableDeg.mom_sub_le (Y n a W - Y n b W) (-Y n b W) hr
      rw [StableDeg.mom_neg] at hle
      by_contra hnot
      exact (not_lt_of_ge (hle.trans (mul_le_mul_of_nonneg_left (add_le_add hp (not_lt.mp hnot)) (by positivity)))) hbad
    · exact Or.inl hw
  have hnet : Rate.FastRate fun n => matsLaw M n (⋃ z : (Fin L → Fin (n + 1)),
        {W | W ∈ opEvent M n ∧ T < mom (2 * r) (Y n (cubePt θ ρ z) W)}) := by
    intro p
    let A := D * Nat.factorial ((p + L) * r) / c ^ ((p + L) * r)
    refine ⟨ENNReal.ofReal ((2 : ℝ) ^ L * A), ENNReal.ofReal_ne_top, fun n hn => ?_⟩
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun z _ =>
      htail n hn _ (cubePt_in hn θ hρ.le z)).trans ?_)
    rw [sum_const, card_univ, hgrid, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
      ← ENNReal.ofReal_mul (by positivity)]
    rw [← Rate.ofReal_div_pow _ (by omega : n ≠ 0)]
    apply ENNReal.ofReal_le_ofReal
    have hcount : ((n + 1 : ℕ) : ℝ) ^ L ≤ (2 * (n : ℝ)) ^ L := by
      push_cast
      exact pow_le_pow_left₀ (by positivity) (by linarith) _
    calc
      _ ≤ (2 * (n : ℝ)) ^ L * (A / (n : ℝ) ^ (p + L)) := by
        push_cast
        exact mul_le_mul (by exact_mod_cast hcount) (exponential_polynomial_bound hc hD.le hn hr (p + L))
          (by positivity) (by positivity)
      _ = _ := by rw [mul_pow, pow_add]; field_simp <;> ring
  exact (hop.add hnet).mono (fun n hn => (measure_mono (hA n hn)).trans (measure_union_le _ _))

open GenX (restrRow) in
/-- Replaying a prefix with the actual register values gives exactly the same rows. -/
lemma fixedRows_eq_of_emp_prefix {n k : ℕ} (hk : k < K) (a : Row L) (W : Draw M n)
    (ha : ∀ l (hl : l < count L P.stage k), read a (count L P.stage k) ⟨l, hl⟩ = P.emp (P.rows k n W) l) :
    ∀ j ≤ k + 1, P.fixedRows a j n W = P.rows j n W := by
  intro j hj
  induction j with
  | zero => rfl
  | succ j ih =>
    have hjk : j ≤ k := Nat.le_of_succ_le_succ hj
    have hJ : j < K := hjk.trans_lt hk
    have heq := ih (Nat.le_of_lt hj)
    have hsub : (fun i => restrRow hjk (P.rows k n W i)) = P.rows j n W :=
      GenX.gvarsT_restrictD P.mat P.tr P.input hjk W
    have hparam (l : Fin (count L P.stage j)) :
        read a (count L P.stage j) l = P.emp (P.rows j n W) l := by
      have hl := l.isLt.trans_le (P.count_mono hjk)
      have h' := ha l hl
      rw [P.emp_prefix hjk _ l.isLt, hsub] at h'
      exact h'
    have hin : GenX.xin (P.atParams a) (P.rows j n W) j =
        GenX.xin P.input (P.rows j n W) j := by
      simp only [GenX.xin, dite_eq_left le_rfl]
      funext i
      change P.atParams a j (P.rows j n W) i = P.input j (P.rows j n W) i
      simp only [Program.atParams, Program.input, ite_eq_left hJ]
      rw [funext hparam]
    change GenX.gvarsT P.mat P.tr (P.atParams a) n (j + 1) W =
      GenX.gvarsT P.mat P.tr P.input n (j + 1) W
    change GenX.gvarsT P.mat P.tr (P.atParams a) n j W = P.rows j n W at heq
    simp only [GenX.gvarsT, heq, hin]

/-- Evaluation with the executed scalars needs consistent population centers
across stages. The caller already has mixed admissibility, which supplies
the measurability needed for that identification. -/
lemma substitute_empirical_scalars {ρ : ℝ} (hρ : 0 < ρ) {k : ℕ} (hk : k < K)
    (hs : P.scalarCv Rate.FastRate k)
    (huni : ∀ r > 0, ∃ T : ℝ, Rate.FastRate fun n =>
      matsLaw M n {W | ∃ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)})
    (hm : P.Mixed Set.univ) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k) := by
  classical
  let c : Row L := fun l => P.star K l
  let a (n : ℕ) (W : Draw M n) : Row L :=
    fun l => if l.val < count L P.stage k then P.emp (P.rows k n W) l else c l
  have ha (n : ℕ) (W : Draw M n) (l : ℕ) (hl : l < count L P.stage k) :
      read (a n W) (count L P.stage k) ⟨l, hl⟩ = P.emp (P.rows k n W) l := by
    have hL := (P.lt_count_iff.1 hl).1
    simp [read, eg, a, hl, hL]
  have hcoord (l : Fin L) : Conv Rate.FastRate (fun n W => a n W l) (c l) := by
    by_cases hl : l.val < count L P.stage k
    · simpa only [a, c, ite_eq_left hl, P.star_prefix_mixed hm hk.le le_rfl hl] using hs l hl
    · intro ε hε
      simp only [a, ite_eq_right hl, sub_self, abs_zero]
      exact Rate.FastRate.mono (fun n _ => by simp [not_le.mpr hε]) Rate.FastRate.zero
  have hcont : ContinuousAt (fun v : Row L => ‖v - c‖) c :=
    (continuous_id.sub continuous_const).norm.continuousAt
  have hcube := Mode.fast.cv_map_tuple a c hcoord _ hcont
  have hbad : Rate.FastRate fun n => matsLaw M n {W | ρ < ‖a n W - c‖} := by
    apply Rate.FastRate.mono _ (hcube ρ hρ)
    intro n _
    apply measure_mono
    intro W hw
    change ρ < ‖a n W - c‖ at hw
    have hreal := hw.le
    change ρ ≤ |‖a n W - c‖ - ‖c - c‖|
    simpa only [sub_self, norm_zero, sub_zero, abs_of_nonneg (norm_nonneg _)] using hreal
  intro r hr
  obtain ⟨T, hT⟩ := huni r hr
  refine ⟨T, (hbad.add hT).mono (fun n _ => ?_)⟩
  refine (measure_mono (t := {W | ρ < ‖a n W - c‖} ∪
      {W | ∃ v : Row L, ‖v - c‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows v (k + 1) n W) k)}) ?_).trans
    (measure_union_le _ _)
  intro W hW
  by_cases hw : ρ < ‖a n W - c‖
  · exact Or.inl hw
  · right
    refine ⟨a n W, not_lt.mp hw, ?_⟩
    rw [fixedRows_eq_of_emp_prefix P hk (a n W) W (ha n W) (k + 1) le_rfl]
    exact hW

end TensorEngine.Programs.RankFree
