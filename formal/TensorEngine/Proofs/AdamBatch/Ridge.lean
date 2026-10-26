/- Ridge separation: the forward pivots of a batch of linearly dependent inputs.

   A zero forward pivot of the batch Adam program forces, at a point u within a fixed distance R of every Z ∈ ℝ^d, the
   relation g(⟨u, x_b⟩) x_b = Σ_(i<b) β_i g(⟨u, x_i⟩) x_i with g = act' (`fwd_rel`; for batch Muon, whose first layer
   takes SGD steps, at u = Z itself: `MuonBatch.mu_fwd_rel`). `RidgeSep g xs B` says that no such
   relation holds. For g = tanh' = 1 − tanh² it holds for every batch of nonzero inputs with x_a ≠ ±x_b (a ≠ b), with no
   rank condition, so B > d is allowed (`ridgeSep_tanh`): pick e with the |⟨e, x_i⟩| nonzero and distinct, let m minimise
   |⟨e, x_i⟩| over the terms with a nonzero coefficient and go to Z = s e, s → ∞. Since e^(−2|y|) ≤ tanh'(y) ≤ 4 e^(−2|y|),
   the m-term of the relation paired with x_m decays like e^(−2 s |⟨e, x_m⟩|) and every other term strictly faster.
   Witness (`dep_witness`): x_b = (b + 1) ∈ ℝ¹ for every B, Gram matrix singular. -/
import Mathlib.Algebra.Module.Submodule.Union
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

open Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

/-- g = act' separates the ridge directions of the inputs x_0, ..., x_(B−1): for no b < B, coefficients β and radius R
    is there, for every Z ∈ ℝ^d, a point u with |u_j − Z_j| ≤ R at which g(⟨u, x_b⟩) x_b = Σ_(i<b) β_i g(⟨u, x_i⟩) x_i. -/
def RidgeSep {d : ℕ} (g : ℝ → ℝ) (xs : ℕ → Fin d → ℝ) (B : ℕ) : Prop :=
  ∀ b < B, ∀ (β : ℕ → ℝ) (R : ℝ), ¬ ∀ Z : Fin d → ℝ, ∃ u : Fin d → ℝ, (∀ j, |u j - Z j| ≤ R) ∧
    ∀ j, g (∑ k, xs b k * u k) * xs b j = ∑ i ∈ range b, β i * g (∑ k, xs i k * u k) * xs i j

/-! ### tanh' is squeezed between e^(−2|y|) and 4 e^(−2|y|) -/

lemma dtanh_eq (y : ℝ) : 1 - Real.tanh y ^ 2 = 1 / Real.cosh |y| ^ 2 := by
  have hc := (Real.cosh_pos y).ne'
  rw [Real.cosh_abs, Real.tanh_eq_sinh_div_cosh, div_pow, Real.cosh_sq y]
  have : Real.sinh y ^ 2 + 1 ≠ 0 := by positivity
  field_simp
  ring

lemma exp_neg_two_mul (a : ℝ) : Real.exp (-(2 * a)) = 1 / Real.exp a ^ 2 := by
  rw [show -(2 * a) = -a + -a by ring, Real.exp_add, Real.exp_neg]
  field_simp

lemma dtanh_lower (y : ℝ) : Real.exp (-(2 * |y|)) ≤ 1 - Real.tanh y ^ 2 := by
  rw [dtanh_eq, exp_neg_two_mul, Real.cosh_eq]
  have h1 : Real.exp (-|y|) ≤ 1 := Real.exp_le_one_iff.2 (by linarith [abs_nonneg y])
  have h2 : 1 ≤ Real.exp |y| := Real.one_le_exp (abs_nonneg y)
  have h3 : 0 < Real.exp (-|y|) := Real.exp_pos _
  exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 2)

lemma dtanh_upper (y : ℝ) : 1 - Real.tanh y ^ 2 ≤ 4 * Real.exp (-(2 * |y|)) := by
  rw [dtanh_eq, exp_neg_two_mul, Real.cosh_eq]
  have h3 : 0 < Real.exp (-|y|) := Real.exp_pos _
  have h4 : 0 < Real.exp |y| := Real.exp_pos _
  have hle : (Real.exp |y| / 2) ^ 2 ≤ ((Real.exp |y| + Real.exp (-|y|)) / 2) ^ 2 :=
    pow_le_pow_left₀ (by positivity) (by linarith) 2
  calc 1 / ((Real.exp |y| + Real.exp (-|y|)) / 2) ^ 2 ≤ 1 / (Real.exp |y| / 2) ^ 2 :=
        one_div_le_one_div_of_le (by positivity) hle
    _ = 4 * (1 / Real.exp |y| ^ 2) := by field_simp; ring

/-! ### A direction separating the inputs -/

/-- For nonzero inputs x_0, ..., x_b with x_i ≠ ±x_k (i ≠ k), some e ∈ ℝ^d has the |⟨x_i, e⟩| nonzero and distinct. -/
lemma exists_sep_dir {d b : ℕ} (xs : ℕ → Fin d → ℝ) (hx0 : ∀ i ≤ b, xs i ≠ 0)
    (hpm : ∀ i ≤ b, ∀ k ≤ b, i ≠ k → xs i ≠ xs k ∧ xs i ≠ -xs k) :
    ∃ e : Fin d → ℝ, (∀ i ≤ b, ∑ j, xs i j * e j ≠ 0) ∧
      ∀ i ≤ b, ∀ k ≤ b, i ≠ k → |∑ j, xs i j * e j| ≠ |∑ j, xs k j * e j| := by
  set v : Fin (b + 1) × Fin (b + 1) × Bool → Fin d → ℝ := fun p =>
    if (p.1 : ℕ) = p.2.1 then xs p.1 else xs p.1 + (if p.2.2 then (1 : ℝ) else -1) • xs p.2.1 with hv
  have hv0 : ∀ p, v p ≠ 0 := by
    rintro ⟨i, k, s⟩
    simp only [hv]
    by_cases hik : (i : ℕ) = k
    · rw [if_pos hik]
      exact hx0 i (by omega)
    · rw [if_neg hik]
      obtain ⟨h1, h2⟩ := hpm i (by omega) k (by omega) hik
      cases s
      · intro h
        exact h1 (by rw [← sub_eq_zero, sub_eq_add_neg]; simpa using h)
      · intro h
        exact h2 (by simpa [eq_neg_iff_add_eq_zero] using h)
  obtain ⟨f, hf⟩ := Module.exists_dual_forall_apply_ne_zero (K := ℝ) v hv0
  set e : Fin d → ℝ := fun j => f (Pi.single j 1) with he
  have hfe : ∀ w : Fin d → ℝ, f w = ∑ j, w j * e j := fun w => by
    rw [LinearMap.pi_apply_eq_sum_univ f w]
    refine sum_congr rfl fun j _ => ?_
    rw [smul_eq_mul, he]
    congr 2
    funext k
    simp [Pi.single_apply, eq_comm]
  refine ⟨e, fun i hi => ?_, fun i hi k hk hik => ?_⟩
  · have := hf (⟨i, by omega⟩, ⟨i, by omega⟩, true)
    simpa [hv, hfe] using this
  · intro habs
    rcases abs_eq_abs.1 habs with h | h
    · have := hf (⟨i, by omega⟩, ⟨k, by omega⟩, false)
      simp only [hv, if_neg hik, hfe] at this
      apply this
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul, sum_add_distrib, mul_assoc, ← mul_sum, h]
      simp
    · have := hf (⟨i, by omega⟩, ⟨k, by omega⟩, true)
      simp only [hv, if_neg hik, hfe] at this
      apply this
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul, sum_add_distrib, mul_assoc, ← mul_sum, h]
      simp

/-! ### tanh' separates every batch of nonzero inputs that are pairwise distinct up to sign -/

/-- The inputs are nonzero and x_a ≠ ±x_b for a ≠ b (a, b < B). -/
def SignDistinct {d : ℕ} (B : ℕ) (xs : ℕ → Fin d → ℝ) : Prop :=
  (∀ b < B, xs b ≠ 0) ∧ ∀ a < B, ∀ b < B, a ≠ b → xs a ≠ xs b ∧ xs a ≠ -xs b

/-- **tanh' separates nonzero inputs with x_a ≠ ±x_b (a ≠ b)**, whatever their rank (B > d allowed). -/
theorem ridgeSep_tanh {d B : ℕ} (xs : ℕ → Fin d → ℝ) (hx : SignDistinct B xs) :
    RidgeSep (fun y => 1 - Real.tanh y ^ 2) xs B := by
  obtain ⟨hx0, hpm⟩ := hx
  intro b hb β R hrel
  choose u hu hrelu using hrel
  set g : ℝ → ℝ := fun y => 1 - Real.tanh y ^ 2 with hg
  set y : ℕ → ℝ := fun i => if i = b then 1 else -β i with hy
  set h : (Fin d → ℝ) → ℕ → ℝ := fun Z i => ∑ k, xs i k * u Z k with hh
  -- the relation, paired with any w
  have hvec : ∀ Z j, ∑ i ∈ range (b + 1), y i * g (h Z i) * xs i j = 0 := by
    intro Z j
    rw [sum_range_succ]
    have hlt : ∀ i ∈ range b, y i * g (h Z i) * xs i j = -(β i * g (h Z i) * xs i j) := fun i hi => by
      rw [hy]
      simp only [if_neg (mem_range.1 hi).ne]
      ring
    have hb' : y b * g (h Z b) * xs b j = g (h Z b) * xs b j := by simp [hy]
    have hr : g (h Z b) * xs b j = ∑ i ∈ range b, β i * g (h Z i) * xs i j := hrelu Z j
    rw [sum_congr rfl hlt, sum_neg_distrib, hb', hr]
    ring
  have hpair : ∀ Z (w : Fin d → ℝ), ∑ i ∈ range (b + 1), y i * g (h Z i) * (∑ j, xs i j * w j) = 0 := by
    intro Z w
    have : ∑ i ∈ range (b + 1), y i * g (h Z i) * (∑ j, xs i j * w j)
        = ∑ j, w j * ∑ i ∈ range (b + 1), y i * g (h Z i) * xs i j := by
      simp only [mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
    rw [this]
    exact sum_eq_zero fun j _ => by rw [hvec Z j, mul_zero]
  -- a separating direction and the slowest-decaying term
  obtain ⟨e, he0, hed⟩ := exists_sep_dir (b := b) xs (fun i hi => hx0 i (by omega))
    (fun i hi k hk hik => hpm i (by omega) k (by omega) hik)
  set a : ℕ → ℝ := fun i => ∑ j, xs i j * e j with ha
  set S := (range (b + 1)).filter fun i => y i ≠ 0 with hS
  have hbS : b ∈ S := mem_filter.2 ⟨mem_range.2 (by omega), by simp [hy]⟩
  obtain ⟨m, hmS, hmin⟩ := S.exists_min_image (fun i => |a i|) ⟨b, hbS⟩
  have hmb : m ≤ b := Nat.lt_succ_iff.1 (mem_range.1 (mem_filter.1 hmS).1)
  have hym : y m ≠ 0 := (mem_filter.1 hmS).2
  have hgap : ∀ i ∈ S.erase m, 0 < |a i| - |a m| := by
    intro i hi
    obtain ⟨him, hiS⟩ := mem_erase.1 hi
    have hib : i ≤ b := Nat.lt_succ_iff.1 (mem_range.1 (mem_filter.1 hiS).1)
    exact sub_pos.2 (lt_of_le_of_ne (hmin i hiS) (fun h' => hed m hmb i hib (Ne.symm him) h'))
  -- the drift of h from s a_i along Z = s e
  set ρ : ℝ := |R| * ∑ i ∈ range (b + 1), ∑ k, |xs i k| with hρ
  have hρ0 : 0 ≤ ρ := mul_nonneg (abs_nonneg R) (sum_nonneg fun i _ => sum_nonneg fun k _ => abs_nonneg _)
  have hdrift : ∀ s : ℝ, ∀ i ≤ b, |h (s • e) i - s * a i| ≤ ρ := by
    intro s i hi
    have e1 : h (s • e) i - s * a i = ∑ k, xs i k * (u (s • e) k - (s • e) k) := by
      simp only [hh, ha, Pi.smul_apply, smul_eq_mul, mul_sub, sum_sub_distrib, mul_sum]
      congr 1
      exact sum_congr rfl fun k _ => by ring
    rw [e1]
    calc |∑ k, xs i k * (u (s • e) k - (s • e) k)| ≤ ∑ k, |xs i k| * |R| := by
          refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left ((hu _ k).trans (le_abs_self R)) (abs_nonneg _)
      _ = |R| * ∑ k, |xs i k| := by rw [mul_sum]; exact sum_congr rfl fun _ _ => mul_comm _ _
      _ ≤ ρ := mul_le_mul_of_nonneg_left
          (single_le_sum (f := fun i => ∑ k, |xs i k|) (fun i _ => sum_nonneg fun k _ => abs_nonneg _)
            (mem_range.2 (by omega))) (abs_nonneg R)
  -- the pairing with x_m, restricted to the terms with nonzero coefficient
  set N : ℕ → ℝ := fun i => ∑ j, xs i j * xs m j with hN
  have hNm : 0 < N m := by
    obtain ⟨j, hj⟩ := Function.ne_iff.1 (hx0 m (by omega))
    exact lt_of_lt_of_le (mul_self_pos.2 hj)
      (single_le_sum (f := fun j => xs m j * xs m j) (fun j _ => mul_self_nonneg _) (mem_univ j))
  have hsplit : ∀ Z, y m * g (h Z m) * N m = -∑ i ∈ S.erase m, y i * g (h Z i) * N i := by
    intro Z
    have h0 := hpair Z (xs m)
    rw [← sum_filter_of_ne (p := fun i => y i ≠ 0) (fun i _ hi => by
      intro hy0; apply hi; rw [hy0, zero_mul, zero_mul]), ← hS, ← add_sum_erase S _ hmS] at h0
    linarith
  set L : ℝ := |y m| * N m * Real.exp (-(2 * ρ)) with hL
  have hLpos : 0 < L := by positivity
  set F : ℝ → ℝ := fun s => ∑ i ∈ S.erase m, |y i| * |N i| * (4 * Real.exp (2 * ρ))
    * Real.exp (-(2 * (|a i| - |a m|) * s)) with hF
  have hbound : ∀ s, 0 ≤ s → L ≤ F s := by
    intro s hs
    have hE := Real.exp_pos (2 * (s * |a m|))
    have hlow : L ≤ Real.exp (2 * (s * |a m|)) * |y m * g (h (s • e) m) * N m| := by
      have hm' : |h (s • e) m| ≤ s * |a m| + ρ := by
        have := hdrift s m hmb
        have : |s * a m| = s * |a m| := by rw [abs_mul, abs_of_nonneg hs]
        linarith [abs_sub_abs_le_abs_sub (h (s • e) m) (s * a m)]
      have hg : Real.exp (-(2 * (s * |a m| + ρ))) ≤ g (h (s • e) m) :=
        (Real.exp_le_exp.2 (by linarith)).trans (dtanh_lower _)
      rw [abs_mul, abs_mul, abs_of_nonneg ((Real.exp_pos _).le.trans hg), abs_of_pos hNm]
      calc L = Real.exp (2 * (s * |a m|)) * (|y m| * Real.exp (-(2 * (s * |a m| + ρ))) * N m) := by
            have : Real.exp (2 * (s * |a m|)) * Real.exp (-(2 * (s * |a m| + ρ))) = Real.exp (-(2 * ρ)) := by
              rw [← Real.exp_add]
              ring_nf
            rw [hL, ← this]
            ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hg (abs_nonneg _)) hNm.le) hE.le
    refine hlow.trans ?_
    rw [hsplit, abs_neg, hF]
    refine (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) hE.le).trans ?_
    rw [mul_sum]
    refine sum_le_sum fun i hi => ?_
    have hib : i ≤ b := Nat.lt_succ_iff.1 (mem_range.1 (mem_filter.1 (mem_of_mem_erase hi)).1)
    have hi' : s * |a i| - ρ ≤ |h (s • e) i| := by
      have := hdrift s i hib
      have : |s * a i| = s * |a i| := by rw [abs_mul, abs_of_nonneg hs]
      linarith [abs_sub_abs_le_abs_sub (s * a i) (h (s • e) i), abs_sub_comm (s * a i) (h (s • e) i)]
    have hg : g (h (s • e) i) ≤ 4 * Real.exp (-(2 * (s * |a i| - ρ))) :=
      (dtanh_upper _).trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by norm_num))
    have hg0 : 0 ≤ g (h (s • e) i) := (Real.exp_pos _).le.trans (dtanh_lower _)
    rw [abs_mul, abs_mul, abs_of_nonneg hg0]
    calc Real.exp (2 * (s * |a m|)) * (|y i| * g (h (s • e) i) * |N i|)
        ≤ Real.exp (2 * (s * |a m|)) * (|y i| * (4 * Real.exp (-(2 * (s * |a i| - ρ)))) * |N i|) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hg (abs_nonneg _)) (abs_nonneg _)) hE.le
      _ = |y i| * |N i| * (4 * Real.exp (2 * ρ)) * Real.exp (-(2 * (|a i| - |a m|) * s)) := by
          have : Real.exp (2 * (s * |a m|)) * Real.exp (-(2 * (s * |a i| - ρ)))
              = Real.exp (2 * ρ) * Real.exp (-(2 * (|a i| - |a m|) * s)) := by
            rw [← Real.exp_add, ← Real.exp_add]
            ring_nf
          calc _ = |y i| * |N i| * 4 * (Real.exp (2 * (s * |a m|)) * Real.exp (-(2 * (s * |a i| - ρ)))) := by ring
            _ = _ := by rw [this]; ring
  -- F → 0: contradiction
  have hFlim : Tendsto F atTop (𝓝 0) := by
    have : (0 : ℝ) = ∑ i ∈ S.erase m, |y i| * |N i| * (4 * Real.exp (2 * ρ)) * 0 := by simp
    rw [this]
    refine tendsto_finset_sum _ fun i hi => Tendsto.const_mul _ ?_
    have h2 : Tendsto (fun s : ℝ => 2 * (|a i| - |a m|) * s) atTop atTop :=
      tendsto_id.const_mul_atTop (by linarith [hgap i hi])
    exact (Real.tendsto_exp_neg_atTop_nhds_zero.comp h2).congr fun s => rfl
  obtain ⟨s, hs1, hs2⟩ := ((hFlim.eventually (gt_mem_nhds hLpos)).and (eventually_ge_atTop 0)).exists
  exact absurd (hbound s hs2) (not_le.2 hs1)

/-! ### Witness: B > d = 1 -/

/-- The inputs x_b = (b + 1) of ℝ¹. -/
def depXs : ℕ → Fin 1 → ℝ := fun b _ => b + 1

/-- The inputs x_b = (b + 1) ∈ ℝ¹ are nonzero and distinct up to sign for every B (so B > d = 1 on the whole ray), and
    their Gram matrix is singular already at B = 2. -/
theorem dep_witness :
    (∀ B, SignDistinct B depXs) ∧ (Matrix.of fun a b : Fin 2 => ∑ j, depXs a j * depXs b j).det = 0 := by
  refine ⟨fun B => ⟨fun b _ h => ?_, fun a ha b hb hab => ⟨fun h => ?_, fun h => ?_⟩⟩, ?_⟩
  · have := congrFun h 0
    simp only [depXs, Pi.zero_apply] at this
    linarith [(Nat.cast_nonneg b : (0 : ℝ) ≤ b)]
  · have := congrFun h 0
    simp only [depXs, add_left_inj, Nat.cast_inj] at this
    exact hab this
  · have := congrFun h 0
    simp only [depXs, Pi.neg_apply] at this
    linarith [(Nat.cast_nonneg a : (0 : ℝ) ≤ a), (Nat.cast_nonneg b : (0 : ℝ) ≤ b)]
  · simp [Matrix.det_fin_two, depXs]

end TensorEngine.Programs.AdamBatch
