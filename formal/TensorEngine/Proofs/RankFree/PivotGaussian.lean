import TensorEngine.Proofs.RankFree.PivotDependency
import TensorEngine.Proofs.RankFree.PivotTail
import TensorEngine.Proofs.RankFree.PivotGrowth
import TensorEngine.Proofs.RankFree.BadRows

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma substituted_input_ms {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k) :
    ResBdd (fun n E => Stab.ms (P.checkInput (n := n) hs.opposite.1 E)) := by
  let ht : t < k := hs.opposite.1
  have hX := input_measurable P S h
  let F (n : ℕ) (A : Fin n → Row k) :=
    Stab.ms (P.substitutedOn ht (GenX.Fprog P.mat P.tr P.input k A) A)
  have hF (n : ℕ) : Measurable (F n) := by
    have hm := P.substitutedOn_measurable h hk ht
      (GenX.measurable_Fprog P.mat P.tr P.input hX (n := n) k) measurable_id
    simpa only [F, ← ip_self, id_eq] using measurable_ip hm hm
  have hb : Mode.fast.bdd (fun n W => F n (GenX.ansR P.mat P.tr P.input k W)) := by
    obtain ⟨ρ, hρ, B, hB, p, hg⟩ := mixed_power_growth (by decide : 0 < (2 : ℕ)) (h.gate k hk).2.1
    have hY := checked_masked_pow_bdd P hk ht h hp hs.pure p
    have hZ := norm_sq_bdd_of_frozen P .fast (frozen_stats P hk.le (frozen_poly P S h)) hp.1
    apply Mode.bdd_fast_of_le_off (scalar_cube_fast P hp.2.1 hρ)
      (Mode.bdd_mul .fast (Mode.bdd_const .fast B) (Mode.bdd_add .fast hY hZ)
        (fun _ _ => add_nonneg (avg_nonneg fun _ => by positivity) (avg_nonneg fun _ => by positivity)))
    intro n W hW
    have ha : ‖(fun l : Fin (count L P.stage k) => P.emp (P.rows k n W) l) -
        (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ := not_lt.mp hW
    have he (i : Fin n) : P.substitutedOn ht (P.rows k n W) (GenX.ansR P.mat P.tr P.input k W) i =
        P.φ k (P.actualCheckRows ht W i, fun l => P.emp (P.rows k n W) l) := by
      simp only [Program.substitutedOn, Program.actualCheckRows, Program.actualPivot, Program.actualAnswer,
        GenX.colOf, dite_eq_left ht]
    simp only [F, ← (GenX.gvarsT_eq_Fprog P.mat P.tr P.input W k).1, Stab.ms, he]
    let z (i : Fin n) :=
      (1 + ‖mask S (P.actualCheckRows ht W i)‖) ^ p + (1 + ‖P.rows k n W i‖) ^ 2
    have hz : avg z = (avg fun i => (1 + ‖mask S (P.actualCheckRows ht W i)‖) ^ p) +
        avg (fun i => (1 + ‖P.rows k n W i‖) ^ 2) := by
      simp only [z, avg_add]
    rw [← hz, ← avg_mul_const]
    apply avg_le_avg
    intro i
    rw [← sq_abs]
    refine (hg _ _ ha).trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl ?_) hB)
    rw [checkRows_unselected P ht hs.selected]
    exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (mask_norm_le Sᶜ _)) _
  have hLaw := res_bdd_of_answers P hX F hF hb
  have he (n : ℕ) (E : Fin n → Row k) :
      F n (GenX.ansS P.mat P.tr P.input k E) = Stab.ms (P.checkInput ht E) := by
    change Stab.ms (P.substitutedOn ht (P.resRows k n E) (GenX.ansS P.mat P.tr P.input k E)) = _
    rw [← substituted_gate_on_answers P ht E]
  simpa only [he] using hLaw

/-- The Gaussian estimate uses only omitted-column data, with no scalar-cube conditioning. -/
lemma independent_part_tail {k t r n : ℕ} (ht : t < k) (hr : 0 < r) (hn : 0 < n)
    (hcheck : OmitsColumn t (P.checkInput (n := n) ht))
    (hpivot : OmitsColumn t (fun E : Fin n → Row k => P.resPivot E t))
    (hdir : OmitsColumn t (fun E : Fin n → Row k => P.resDir E t))
    (hproj : OmitsColumn t (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t)) :
    Limits.weightLaw n k {E |
      (Stab.ms (P.checkInput ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ≤
      ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2)) := by
  let x := P.checkInput (n := n) ht
  let F (E : Fin n → Row k) := GenX.projOut P.mat P.tr P.input
    (P.resRows k n E) (oppClass P.mat P.tr t) t
  let d (E : Fin n → Row k) := √(dotProduct (x E) (x E))
  let u (E : Fin n → Row k) := (d E)⁻¹ • F E (x E)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hd0 (E : Fin n → Row k) : 0 ≤ dotProduct (x E) (x E) :=
    Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hd (E : Fin n → Row k) : d E ^ 2 = dotProduct (x E) (x E) := Real.sq_sqrt (hd0 E)
  have hu : OmitsColumn t u := by
    refine ⟨?_, ?_⟩
    · have hm : Measurable (fun E => F E (x E)) := by
        apply measurable_pi_iff.2
        intro i
        let e : Row n := Pi.single i 1
        have he (E : Fin n → Row k) : F E (x E) i = dotProduct (x E) (F E e) := by
          rw [← projOut_dot_comm P.mat P.tr P.input]
          simp [dotProduct, e, Pi.single_apply, mul_ite, F]
        simp only [he]
        exact GenX.measurable_dot_of hcheck.1 ((measurable_pi_apply e).comp hproj.1)
      exact (GenX.measurable_dot_of hcheck.1 hcheck.1).sqrt.inv.smul hm
    · intro E E' hE
      have hx := hcheck.2 E E' hE
      have hF := hproj.2 E E' hE
      change x E = x E' at hx
      change F E = F E' at hF
      simp only [u, d, hx, hF]
  have hun (E : Fin n → Row k) : dotProduct (u E) (u E) ≤ 1 := by
    by_cases he : d E = 0
    · simp [u, he, dotProduct]
    · have hq := projOut_dot_self_le P.mat P.tr P.input (P.resRows k n E)
        (oppClass P.mat P.tr t) t (x E)
      change dotProduct (F E (x E)) (F E (x E)) ≤ _ at hq
      dsimp only [u]
      rw [smul_dotProduct, smul_eq_mul, dotProduct_comm (F E (x E)), smul_dotProduct, smul_eq_mul, ← mul_assoc, ← sq, inv_pow]
      exact (mul_le_mul_of_nonneg_left (hq.trans_eq (hd E).symm) (by positivity)).trans_eq
        (inv_mul_cancel₀ (pow_ne_zero _ he))
  let R : ℝ := (n : ℝ) ^ (((2 * r : ℕ) : ℝ)⁻¹)
  have hR0 : 0 < R := Real.rpow_pos_of_pos hn' _
  have hRp : R ^ (2 * r) = n := Real.rpow_inv_natCast_pow hn'.le (by omega)
  have hR2 : R ^ 2 = (n : ℝ) ^ (1 / (r : ℝ)) := by
    dsimp [R]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn'.le]
    congr 1
    norm_num <;> field_simp
  rw [← hR2, ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2)]
  rw [show ENNReal.ofReal 2 = 2 by norm_num]
  refine (measure_mono (t := {E | R ≤ |dotProduct (u E) (GenX.colOf E t)|}) ?_).trans
    (omitted_column_dot_tail ht u hu hun hR0.le)
  intro E hE
  change (Stab.ms (x E)) ^ r < mom (2 * r) (ip (P.resAnswer E t) (x E) • P.resDir E t) at hE
  change R ≤ |dotProduct (u E) (GenX.colOf E t)|
  by_contra! hsmall
  have hm0 : 0 ≤ (Stab.ms (x E)) ^ r := pow_nonneg (Stab.ms_nonneg _) _
  rw [resAnswer_eq_maskedColumn P ht] at hE
  by_cases hzero : P.resPivot E t = 0
  · rw [if_pos hzero, ip_zero_left, zero_smul, StableDeg.mom_zero_of_ne (by omega)] at hE
    exact (not_lt_of_ge hm0) hE
  rw [if_neg hzero] at hE
  have hdpos : 0 < d E := by
    have hdn : 0 ≤ d E := Real.sqrt_nonneg _
    by_contra! hle
    have h0 : d E = 0 := le_antisymm hle hdn
    have hz (i : Fin n) : (x E i) ^ 2 = 0 := by
      have hs : (∑ j, (x E j) ^ 2) = 0 := by
        simpa only [dotProduct, sq, h0, zero_pow (by decide : (2 : ℕ) ≠ 0)] using (hd E).symm
      exact le_antisymm ((Finset.single_le_sum (fun j _ => sq_nonneg (x E j))
        (Finset.mem_univ i)).trans_eq hs) (sq_nonneg _)
    have hx0 : x E = 0 := funext (fun i => by simpa using hz i)
    rw [hx0, ip_comm, ip_zero_left, zero_smul, StableDeg.mom_zero_of_ne (by omega)] at hE
    exact (not_lt_of_ge (pow_nonneg (Stab.ms_nonneg _) _)) hE
  have hi : ip (F E (GenX.colOf E t)) (x E) = d E * dotProduct (u E) (GenX.colOf E t) / n := by
    change dotProduct (F E (GenX.colOf E t)) (x E) / n = _
    change dotProduct (GenX.projOut P.mat P.tr P.input _ _ t (GenX.colOf E t)) (x E) / n = _
    rw [projOut_dot_comm P.mat P.tr P.input, dotProduct_comm (GenX.colOf E t)]
    simp only [u, smul_dotProduct, smul_eq_mul, ← mul_assoc, mul_inv_cancel₀ hdpos.ne', one_mul] <;> rfl
  have hms : Stab.ms (x E) = d E ^ 2 / n := by
    rw [hd]
    simp only [Stab.ms, dotProduct, sq]
  have hdir' : ip (P.resDir E t) (P.resDir E t) ≤ 1 := by
    unfold Program.resDir
    rw [ip_dir_self]
    split_ifs <;> norm_num
  have hp := (unit_direction_spike hdir' hn hr).2.1
  have hb : |dotProduct (u E) (GenX.colOf E t)| ^ (2 * r) ≤ n :=
    (pow_le_pow_left₀ (abs_nonneg _) hsmall.le _).trans_eq hRp
  apply (not_lt_of_ge ?_) hE
  change mom (2 * r) (ip (F E (GenX.colOf E t)) (x E) • P.resDir E t) ≤ _
  rw [StableDeg.mom_smul, hi, abs_div, abs_mul, abs_of_nonneg hdpos.le, abs_of_nonneg hn'.le,
    div_pow, mul_pow, hms, div_pow, ← pow_mul]
  calc
    _ ≤ ((d E) ^ (2 * r) * (n : ℝ) / (n : ℝ) ^ (2 * r)) * (n : ℝ) ^ (r - 1) :=
      mul_le_mul (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hb (by positivity)) (by positivity))
        hp (StableDeg.mom_nonneg _ _) (by positivity)
    _ = _ := by
      have he : (n : ℝ) ^ (2 * r) = (n : ℝ) ^ r * ((n : ℝ) ^ (r - 1) * n) := by
        rw [← pow_succ, Nat.sub_add_cancel hr, ← pow_add, two_mul]
      rw [he]
      field_simp <;> ring

lemma independent_part_bdd {k t : ℕ} (ht : t < k) {r : ℕ} (hr : 0 < r)
    (hms : ResBdd (fun n E => Stab.ms (P.checkInput (n := n) ht E)))
    (htail : ∀ n > 0, Limits.weightLaw n k {E |
      (Stab.ms (P.checkInput (n := n) ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ≤
      ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2))) :
    ResBdd fun n E => mom (2 * r) (ip (P.resAnswer E t) (P.checkInput (n := n) ht E) • P.resDir E t) := by
  obtain ⟨B, hB⟩ := hms
  let tail (n : ℕ) := ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2))
  have hfast : Rate.FastRate tail := by
    intro p
    refine ⟨2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞), by finiteness, ?_⟩
    intro n hn
    let R : ℝ := (n : ℝ) ^ (((2 * r : ℕ) : ℝ)⁻¹)
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have hR : 0 < R := Real.rpow_pos_of_pos hn' _
    have hRp : R ^ (2 * r) = n := Real.rpow_inv_natCast_pow hn'.le (by omega)
    have hR2 : R ^ 2 = (n : ℝ) ^ (1 / (r : ℝ)) := by
      dsimp [R]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hn'.le]
      congr 1
      norm_num <;> field_simp
    dsimp only [tail]
    rw [← hR2, ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2)]
    simpa using projection_exp_bound hr hn p hR hRp
  refine ⟨|B| ^ r, (Rate.rateClosed_fastRate.add hB hfast).mono (fun n hn => ?_)⟩
  refine le_trans ((measure_mono
    (t := {E | B < Stab.ms (P.checkInput ht E)} ∪
      {E | (Stab.ms (P.checkInput ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)}) ?_).trans
    (measure_union_le _ _)) (add_le_add le_rfl (htail n hn))
  intro E hE
  by_cases hb : B < Stab.ms (P.checkInput ht E)
  · exact Or.inl hb
  · exact Or.inr ((pow_le_pow_left₀ (Stab.ms_nonneg _)
      ((not_lt.mp hb).trans (le_abs_self B)) r).trans_lt hE)

end TensorEngine.Programs.RankFree
