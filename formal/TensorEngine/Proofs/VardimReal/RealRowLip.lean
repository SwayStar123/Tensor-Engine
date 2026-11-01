/- The rows of the real-ratio recursion are ℓ¹-Lipschitz in the hats, and a function of the first n hats with that
   property is continuous and square integrable under any Gaussian. -/
import TensorEngine.Proofs.VardimReal.RealRecursion
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C)

omit [DecidableEq C] in
variable {S} in
theorem LipschitzProgram.mono {T T' : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (h : T' ≤ T) :
    LipschitzProgram S T' L :=
  ⟨P.L_nonneg, fun k hk => P.momentFree k (hk.trans_le h), fun k hk => P.lipschitz k (hk.trans_le h)⟩

private theorem sum_fin_le_of_le {i k : ℕ} (hik : i ≤ k) (g : ℕ → ℝ) (hg : ∀ n, 0 ≤ g n) :
    ∑ t : Fin i, g t ≤ ∑ t : Fin k, g t := by
  rw [Fin.sum_univ_eq_sum_range g, Fin.sum_univ_eq_sum_range g]
  exact sum_le_sum_of_subset_of_nonneg (range_subset_range.mpr hik) fun n _ _ => hg n

theorem Spec.rowInput_lipschitz {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) {i k : ℕ} (hi : i < T)
    (hik : i ≤ k) (z z' : Fin k → ℝ) :
    |S.rowInput z i - S.rowInput z' i| ≤ L * ∑ t : Fin k, |z t - z' t| := by
  let g : ℕ → ℝ := fun n => if h : n < k then |z ⟨n, h⟩ - z' ⟨n, h⟩| else 0
  have hg : ∀ n, 0 ≤ g n := fun n => by
    simp only [g]
    split_ifs <;> positivity
  refine (P.lipschitz i hi _ _).trans (mul_le_mul_of_nonneg_left ?_ P.L_nonneg)
  calc
    _ ≤ ∑ t : Fin i, g t := sum_le_sum fun t _ => by
      have ht : (t : ℕ) < k := t.isLt.trans_le hik
      simp only [g, ht, dite_true]
      split_ifs <;> simp
    _ ≤ ∑ t : Fin k, g t := sum_fin_le_of_le hik g hg
    _ = _ := by simp [g]

/-- The ℓ¹ Lipschitz constant of the first k rows when every used coefficient is at most M. -/
def rowLip (L M : ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => rowLip L M k * (1 + k * M * L) + 1

theorem rowLip_nonneg {L M : ℝ} (hL : 0 ≤ L) (hM : 0 ≤ M) (k : ℕ) : 0 ≤ rowLip L M k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    simp only [rowLip]
    positivity

theorem continuous_rowLip (L : ℝ) (k : ℕ) : Continuous fun M => rowLip L M k := by
  induction k with
  | zero => exact continuous_const
  | succ k ih =>
    simp only [rowLip]
    fun_prop

theorem Spec.row_lipschitz {T : ℕ} {L M : ℝ} (P : LipschitzProgram S T L) (hM0 : 0 ≤ M)
    {a : ℕ → ℕ → ℝ} {k : ℕ} (hk : k ≤ T) (hM : ∀ i < k, ∀ l < i, |a i l| ≤ M) (h h' : ℕ → ℝ) :
    ∑ t : Fin k, |S.row a h k t - S.row a h' k t| ≤ rowLip L M k * ∑ t : Fin k, |h t - h' t| := by
  induction k with
  | zero => simp [rowLip]
  | succ k ih =>
    have ih := ih (by omega) fun i hi => hM i (by omega)
    have hL := P.L_nonneg
    have hΛ := rowLip_nonneg hL hM0 k
    set D := ∑ t : Fin k, |S.row a h k t - S.row a h' k t|
    set Dh := ∑ t : Fin k, |h t - h' t|
    have hX : ∀ i : Fin k, |a k i * S.rowInput (S.row a h k) i - a k i * S.rowInput (S.row a h' k) i| ≤
        M * (L * D) := fun i => by
      rw [← mul_sub, abs_mul]
      exact mul_le_mul (hM k (by omega) i i.isLt)
        (S.rowInput_lipschitz P (by omega) i.isLt.le _ _) (abs_nonneg _) hM0
    have hnew : |(h k + ∑ i : Fin k, a k i * S.rowInput (S.row a h k) i) -
        (h' k + ∑ i : Fin k, a k i * S.rowInput (S.row a h' k) i)| ≤ |h k - h' k| + k * (M * (L * D)) := by
      rw [add_sub_add_comm, ← sum_sub_distrib]
      refine (abs_add_le _ _).trans ((add_le_add_iff_left _).mpr ?_)
      refine (abs_sum_le_sum_abs _ _).trans ?_
      simpa using sum_le_sum fun i (_ : i ∈ univ) => hX i
    simp only [Fin.sum_univ_castSucc, Spec.row, Fin.snoc_castSucc, Fin.snoc_last, Fin.val_castSucc,
      Fin.val_last]
    have hD0 : 0 ≤ Dh := sum_nonneg fun _ _ => abs_nonneg _
    have hkML : 0 ≤ (k : ℝ) * M * L := by positivity
    have := mul_le_mul_of_nonneg_left ih hkML
    simp only [rowLip]
    nlinarith [abs_nonneg (h k - h' k), mul_nonneg hΛ hkML]

/-- F reads only the first n coordinates and is ℓ¹-Lipschitz there with constant K. -/
def PrefixLip (n : ℕ) (K : ℝ) (F : (ℕ → ℝ) → ℝ) : Prop :=
  ∀ h h', |F h - F h'| ≤ K * ∑ s : Fin n, |h s - h' s|

theorem prefixLip_coord {i n : ℕ} (hi : i < n) : PrefixLip n 1 fun h => h i := fun h h' => by
  simpa using single_le_sum (f := fun s : Fin n => |h s - h' s|) (fun _ _ => abs_nonneg _)
    (mem_univ ⟨i, hi⟩)

theorem PrefixLip.eq_of_agree {n : ℕ} {K : ℝ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixLip n K F) {h h' : ℕ → ℝ}
    (hh : ∀ i < n, h i = h' i) : F h = F h' := by
  have h0 : ∑ s : Fin n, |h s - h' s| = 0 := sum_eq_zero fun s _ => by simp [hh s s.isLt]
  have := hF h h'
  rw [h0, mul_zero] at this
  exact sub_eq_zero.mp (abs_nonpos_iff.mp this)

theorem abs_padHats_sub_le {m : ℕ} (v w : EuclideanSpace ℝ (Fin m)) (s : ℕ) :
    |padHats v s - padHats w s| ≤ ‖v - w‖ := by
  unfold padHats
  split_ifs with hs
  · simpa using PiLp.norm_apply_le (v - w) ⟨s, hs⟩
  · simp

theorem PrefixLip.lipschitzWith {n : ℕ} {K : ℝ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixLip n K F) (hK : 0 ≤ K)
    (m : ℕ) : LipschitzWith (K * n).toNNReal fun v : EuclideanSpace ℝ (Fin m) => F (padHats v) := by
  refine LipschitzWith.of_dist_le_mul fun v w => ?_
  rw [Real.dist_eq, dist_eq_norm, Real.coe_toNNReal _ (by positivity)]
  calc
    _ ≤ K * ∑ s : Fin n, |padHats v s - padHats w s| := hF _ _
    _ ≤ K * ∑ _s : Fin n, ‖v - w‖ := by
      gcongr
      exact abs_padHats_sub_le _ _ _
    _ = _ := by
      simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring

theorem PrefixLip.continuous {n : ℕ} {K : ℝ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixLip n K F) (hK : 0 ≤ K)
    (m : ℕ) : Continuous fun v : EuclideanSpace ℝ (Fin m) => F (padHats v) :=
  (hF.lipschitzWith hK m).continuous

/-- A prefix-Lipschitz function of the padded hats is in L² of any Gaussian. -/
theorem PrefixLip.memLp_gaussian {n : ℕ} {K : ℝ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixLip n K F) (hK : 0 ≤ K) {m : ℕ}
    (μ : Measure (EuclideanSpace ℝ (Fin m))) [IsGaussian μ] :
    MemLp (fun v : EuclideanSpace ℝ (Fin m) => F (padHats v)) 2 μ := by
  have hg : LipschitzWith (K * n).toNNReal fun v : EuclideanSpace ℝ (Fin m) =>
      F (padHats v) - F (padHats (0 : EuclideanSpace ℝ (Fin m))) :=
    LipschitzWith.of_dist_le_mul fun v w => by
      rw [Real.dist_eq, sub_sub_sub_cancel_right, ← Real.dist_eq]
      exact (hF.lipschitzWith hK m).dist_le_mul v w
  convert (hg.comp_memLp (by simp) (IsGaussian.memLp_two_id (μ := μ))).add
    (memLp_const (F (padHats (0 : EuclideanSpace ℝ (Fin m))))) using 1
  funext v
  simp

/-- Every coefficient array has a bound on its first k rows. -/
theorem exists_coef_bound (a : ℕ → ℕ → ℝ) (k : ℕ) : ∃ M, 0 ≤ M ∧ ∀ i < k, ∀ l < i, |a i l| ≤ M := by
  refine ⟨∑ i ∈ range k, ∑ l ∈ range i, |a i l|, sum_nonneg fun _ _ => sum_nonneg fun _ _ => abs_nonneg _,
    fun i hi l hl => ?_⟩
  calc |a i l| ≤ ∑ l ∈ range i, |a i l| :=
        single_le_sum (f := fun l => |a i l|) (fun _ _ => abs_nonneg _) (mem_range.2 hl)
    _ ≤ _ := single_le_sum (f := fun i => ∑ l ∈ range i, |a i l|)
        (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) (mem_range.2 hi)

theorem Spec.prefixLip_rowInput {T : ℕ} {L M : ℝ} (P : LipschitzProgram S T L) (hM0 : 0 ≤ M)
    {a : ℕ → ℕ → ℝ} {k i : ℕ} (hk : k ≤ T) (hM : ∀ i < k, ∀ l < i, |a i l| ≤ M) (hik : i ≤ k)
    (hi : i < T) : PrefixLip k (L * rowLip L M k) fun h => S.rowInput (S.row a h k) i := fun h h' =>
  (S.rowInput_lipschitz P hi hik _ _).trans <| by
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (S.row_lipschitz P hM0 hk hM h h') P.L_nonneg

/-- For any coefficients, the input X_i read from the first k rows is prefix-Lipschitz in the hats. -/
theorem Spec.exists_prefixLip_rowInput {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (a : ℕ → ℕ → ℝ) {k i : ℕ}
    (hk : k ≤ T) (hik : i ≤ k) (hi : i < T) :
    ∃ K, 0 ≤ K ∧ PrefixLip k K fun h => S.rowInput (S.row a h k) i := by
  obtain ⟨M, hM0, hM⟩ := exists_coef_bound a k
  exact ⟨_, mul_nonneg P.L_nonneg (rowLip_nonneg P.L_nonneg hM0 k), S.prefixLip_rowInput P hM0 hk hM hik hi⟩

/-- For any coefficients, each entry of the first k rows is prefix-Lipschitz in the hats. -/
theorem Spec.exists_prefixLip_row {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (a : ℕ → ℕ → ℝ) {k : ℕ}
    (hk : k ≤ T) (t : Fin k) : ∃ K, 0 ≤ K ∧ PrefixLip k K fun h => S.row a h k t := by
  obtain ⟨M, hM0, hM⟩ := exists_coef_bound a k
  refine ⟨rowLip L M k, rowLip_nonneg P.L_nonneg hM0 k, fun h h' => ?_⟩
  exact (single_le_sum (f := fun t => |S.row a h k t - S.row a h' k t|) (fun _ _ => abs_nonneg _)
    (mem_univ t)).trans (S.row_lipschitz P hM0 hk hM h h')

end TensorEngine.VardimReal
