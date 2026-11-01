import TensorEngine.Proofs.VardimReal.Event
import Mathlib.MeasureTheory.Integral.MeanInequalities

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

attribute [local instance] Classical.propDecidable

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

abbrev CoordinatePerm (N : C → ℕ) := ∀ c, Equiv.Perm (Fin (N c))

/-- Coordinate relabelling of every original matrix, including both incident classes. -/
def weightEquiv (π : CoordinatePerm N) : Equiv.Perm (WIdx S N) where
  toFun x := ⟨x.1, π (S.target x.1) x.2.1, π (S.source x.1) x.2.2⟩
  invFun x := ⟨x.1, (π (S.target x.1)).symm x.2.1, (π (S.source x.1)).symm x.2.2⟩
  left_inv := by
    rintro ⟨w, i, j⟩
    simp
  right_inv := by
    rintro ⟨w, i, j⟩
    simp

def permuteWeights (π : CoordinatePerm N) (W : WIdx S N → ℝ) : WIdx S N → ℝ :=
  fun x => W (weightEquiv S π x)

omit [DecidableEq C] in
/-- Independent coordinate permutations preserve the actual Gaussian seed law. -/
theorem permuteWeights_measurePreserving (π : CoordinatePerm N) :
    MeasurePreserving (permuteWeights S π) (law S N) (law S N) := by
  classical
  have he : (MeasurableEquiv.piCongrLeft (fun _ : WIdx S N => ℝ) (weightEquiv S π).symm :
      (WIdx S N → ℝ) → (WIdx S N → ℝ)) = permuteWeights S π := by
    funext W x
    simpa only [Equiv.symm_apply_apply, permuteWeights] using
      MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ : WIdx S N => ℝ) (weightEquiv S π).symm W (weightEquiv S π x)
  simpa only [he, law] using
    measurePreserving_piCongrLeft (fun _ : WIdx S N => gaussianReal 0 1) (weightEquiv S π).symm

private def coordinateMap (π : CoordinatePerm N) (c : C) (i : ℕ) : ℕ :=
  if hi : i < N c then π c ⟨i, hi⟩ else i

/-- Natural-coordinate histories are relabelled within each vector's own class. -/
def permuteHistory (π : CoordinatePerm N) {k : ℕ} (H : Fin k → ℕ → ℝ) : Fin k → ℕ → ℝ :=
  fun j i => H j (coordinateMap π (S.outputClass j) i)

private theorem history_permute (π : CoordinatePerm N) {k : ℕ} (H : Fin k → ℕ → ℝ)
    (c : C) (i : Fin (N c)) :
    history S c (permuteHistory S π H) i = history S c H (π c i) := by
  funext j
  by_cases hc : S.outputClass j = c
  · simp only [history, hc, ite_true]
    unfold permuteHistory
    rw [hc]
    simp [coordinateMap, i.isLt]
  · simp [history, hc]

/-- Scalar moments are unchanged by relabelling, even with scalar feedback. -/
theorem moments_permute (π : CoordinatePerm N) {a : ℕ} (H : Fin a → ℕ → ℝ) (b : ℕ) :
    moments S N (permuteHistory S π H) b = moments S N H b := by
  induction b using Nat.strong_induction_on with
  | h b ih =>
    rw [moments, moments]
    split_ifs with hb
    · have hm : (fun j : Fin b => moments S N (permuteHistory S π H) j) =
          fun j : Fin b => moments S N H j := funext fun j => ih j j.isLt
      rw [hm]
      congr 1
      have he : (fun j : Fin b => permuteHistory S π H (Fin.castLE hb j)) =
          permuteHistory S π (fun j : Fin b => H (Fin.castLE hb j)) := rfl
      simp_rw [he, history_permute]
      exact Equiv.sum_comp (π (S.momentClass b))
        (fun i => S.ψ b (fun j : Fin b => moments S N H j)
          (history S (S.momentClass b) (fun j => H (Fin.castLE hb j)) i))
    · rfl

private theorem input_permute (π : CoordinatePerm N) {k : ℕ} (H : Fin k → ℕ → ℝ)
    (i : Fin (N (S.inputClass k))) :
    input S N (permuteHistory S π H) i = input S N H (π (S.inputClass k) i) := by
  unfold input
  simp_rw [moments_permute, history_permute]

omit [DecidableEq C] in
private theorem linear_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (w : Fin S.M)
    (x : Fin (N (S.source w)) → ℝ) (α : ℝ) (i : Fin (N (S.target w))) :
    Ops.linear α (matrix S (permuteWeights S π W) w) (fun j => x (π (S.source w) j)) i =
      Ops.linear α (matrix S W w) x (π (S.target w) i) := by
  rw [Ops.linear_apply, Ops.linear_apply]
  congr 1
  exact Equiv.sum_comp (π (S.source w)) (fun j => W ⟨w, π (S.target w) i, j⟩ * x j)

omit [DecidableEq C] in
private theorem linearT_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (w : Fin S.M)
    (x : Fin (N (S.target w)) → ℝ) (α : ℝ) (i : Fin (N (S.source w))) :
    Ops.linearT α (matrix S (permuteWeights S π W) w) (fun j => x (π (S.target w) j)) i =
      Ops.linearT α (matrix S W w) x (π (S.source w) i) := by
  rw [Ops.linearT_apply, Ops.linearT_apply]
  congr 1
  exact Equiv.sum_comp (π (S.target w)) (fun j => x j * W ⟨w, j, π (S.source w) i⟩)

private theorem next_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ)
    {k : ℕ} (H : Fin k → ℕ → ℝ) (i : ℕ) :
    next S N (permuteWeights S π W) (permuteHistory S π H) i =
      next S N W H (coordinateMap π (S.outputClass k) i) := by
  have hinput : ∀ q : Fin (N (S.inputClass k)),
      input S N (permuteHistory S π H) q = input S N H (π (S.inputClass k) q) := input_permute S π H
  cases ht : S.tr k
  · have hin : S.inputClass k = S.source (S.mat k) := by
      unfold Spec.inputClass
      rw [ht]
      rfl
    have hout : S.outputClass k = S.target (S.mat k) := by
      unfold Spec.outputClass
      rw [ht]
      rfl
    rw [hin] at hinput
    rw [hout]
    unfold next
    rw [ht]
    simp only [Bool.false_eq_true, ite_false]
    by_cases hi : i < N (S.target (S.mat k))
    · simp only [coordinateMap, dite_eq_left hi]
      simp only [extend, dite_eq_left hi, dite_eq_left (π _ ⟨i, hi⟩).isLt]
      convert linear_permute S π W (S.mat k) (fun q => input S N H q)
        (factor S N (S.mat k)) ⟨i, hi⟩ using 1
      congr 1
      funext q
      exact hinput q
    · simp [coordinateMap, extend, hi]
  · have hin : S.inputClass k = S.target (S.mat k) := by
      unfold Spec.inputClass
      rw [ht]
      rfl
    have hout : S.outputClass k = S.source (S.mat k) := by
      unfold Spec.outputClass
      rw [ht]
      rfl
    rw [hin] at hinput
    rw [hout]
    unfold next
    rw [ht]
    simp only [ite_true]
    by_cases hi : i < N (S.source (S.mat k))
    · simp only [coordinateMap, dite_eq_left hi]
      simp only [extend, dite_eq_left hi, dite_eq_left (π _ ⟨i, hi⟩).isLt]
      convert linearT_permute S π W (S.mat k) (fun q => input S N H q)
        (factor S N (S.mat k)) ⟨i, hi⟩ using 1
      congr 1
      funext q
      exact hinput q
    · simp [coordinateMap, extend, hi]

/-- Equivariance of the actual evaluator, with adaptive matrix reuse, transposes and moments. -/
theorem execute_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (T : ℕ) :
    execute S N (permuteWeights S π W) T = permuteHistory S π (execute S N W T) := by
  induction T with
  | zero =>
    funext j
    exact j.elim0
  | succ T ih =>
    funext j i
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [execute, Fin.snoc_last]
      rw [ih, next_permute]
      simp [permuteHistory]
    · simp only [execute, Fin.snoc_castSucc, permuteHistory]
      exact congrFun (congrFun ih j) i

omit [DecidableEq C] in
private theorem continuous_scaledInput {k : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hLip : ∀ u v : Fin k → ℝ,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|) :
    Continuous (fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) := by
  have hl : LipschitzWith ⟨L * k, by positivity⟩ (fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) := by
    apply LipschitzWith.of_dist_le_mul
    intro u v
    have hh : ∑ j, |u j - v j| ≤ (k : ℝ) * dist u v := by
      calc
        _ ≤ ∑ _j : Fin k, dist u v := Finset.sum_le_sum fun j _ => by
          simpa only [Real.dist_eq] using dist_le_pi_dist u v j
        _ = _ := by simp
    change |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ (L * (k : ℝ)) * dist u v
    calc
      _ ≤ L * ∑ j, |u j - v j| := hLip u v
      _ ≤ L * ((k : ℝ) * dist u v) := mul_le_mul_of_nonneg_left hh hL
      _ = _ := by ring
  exact hl.continuous

/-- Moment-free Lipschitz programs define measurable coordinate vectors under the seed law. -/
theorem continuous_execute (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|) :
    ∀ k ≤ T, ∀ j : Fin k, ∀ i, Continuous (fun W : WIdx S N → ℝ => execute S N W k j i) := by
  intro k
  induction k with
  | zero =>
    intro _ j
    exact j.elim0
  | succ k ih =>
    intro hk j i
    have hkT : k < T := Nat.lt_of_succ_le hk
    have hH := ih (Nat.le_of_lt hkT)
    have hI : ∀ i, Continuous (fun W : WIdx S N → ℝ => input S N (execute S N W k) i) := by
      intro i
      have hh : Continuous (fun W : WIdx S N → ℝ => history S (S.inputClass k) (execute S N W k) i) := by
        apply continuous_pi
        intro j
        unfold history
        split_ifs
        · exact hH j i
        · exact continuous_const
      have he : (fun W : WIdx S N → ℝ => input S N (execute S N W k) i) =
          fun W => S.σ k * S.φ k 0 (history S (S.inputClass k) (execute S N W k) i) := by
        funext W
        exact congrArg (fun x => S.σ k * x) (hMF k hkT _ 0 _)
      rw [he]
      exact (continuous_scaledInput S hL (hLip k hkT)).comp hh
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [execute, Fin.snoc_last]
      unfold next
      split_ifs
      all_goals unfold extend
      all_goals split_ifs
      all_goals first | exact continuous_const | skip
      all_goals simp only [Ops.linear_apply, Ops.linearT_apply]
      all_goals apply Continuous.mul _ continuous_const
      all_goals apply continuous_finsetSum
      all_goals intro q _
      all_goals first
        | exact (hI _).mul (continuous_apply _)
        | exact (continuous_apply _).mul (hI _)
    · simpa only [execute, Fin.snoc_castSucc] using hH j i

/-- The joint law of every executed coordinate history is invariant under class permutations. -/
theorem execution_exchangeable (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    (π : CoordinatePerm N) :
    ((law S N).map (fun W => execute S N W T)).map (permuteHistory S π) =
      (law S N).map (fun W => execute S N W T) := by
  have hX : Measurable (fun W : WIdx S N → ℝ => execute S N W T) :=
    measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun i =>
      (continuous_execute S N hL hMF hLip T le_rfl j i).measurable
  have hp : Measurable (permuteHistory S π (k := T)) :=
    measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun i =>
      (measurable_pi_apply _).comp (measurable_pi_apply j)
  have he : permuteHistory S π ∘ (fun W => execute S N W T) =
      (fun W => execute S N W T) ∘ permuteWeights S π := by
    funext W
    exact (execute_permute S π W T).symm
  rw [Measure.map_map hp hX, he, ← Measure.map_map hX
    (permuteWeights_measurePreserving S π).measurable, (permuteWeights_measurePreserving S π).map_eq]

private theorem norm_permute {d : ℕ} (π : Equiv.Perm (Fin d)) (v : Vec d) :
    ‖WithLp.toLp 2 (fun i => v (π i))‖ = ‖v‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).1
  simp only [EuclideanSpace.real_norm_sq_eq]
  exact Equiv.sum_comp π (fun i => v i ^ 2)

omit [DecidableEq C] in
private theorem operatorEvent_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ)
    {K : ℝ} (hW : W ∈ operatorEvent S N K) : permuteWeights S π W ∈ operatorEvent S N K := by
  intro w v
  let x : Vec (N (S.source w)) := WithLp.toLp 2 fun j => v ((π (S.source w)).symm j)
  have hx : ‖x‖ = ‖v‖ := norm_permute _ v
  have he : linearE (factor S N w) (matrix S (permuteWeights S π W) w) v =
      WithLp.toLp 2 (fun i => linearE (factor S N w) (matrix S W w) x (π (S.target w) i)) := by
    ext i
    have hh := linear_permute S π W w x (factor S N w) i
    simpa only [linearE, PiLp.toLp_apply, x, Equiv.symm_apply_apply] using hh
  rw [he, norm_permute]
  exact (hW w x).trans_eq (congrArg (fun t => K * t) hx)

omit [DecidableEq C] in
/-- The operator-norm event is invariant under all independent coordinate relabellings. -/
theorem operatorEvent_permute_iff (π : CoordinatePerm N) (W : WIdx S N → ℝ) (K : ℝ) :
    permuteWeights S π W ∈ operatorEvent S N K ↔ W ∈ operatorEvent S N K := by
  constructor
  · intro h
    have hh := operatorEvent_permute S (fun c => (π c).symm) (permuteWeights S π W) h
    have he : permuteWeights S (fun c => (π c).symm) (permuteWeights S π W) = W := by
      funext q
      rcases q with ⟨w, i, j⟩
      simp [permuteWeights, weightEquiv]
    rwa [he] at hh
  · exact operatorEvent_permute S π W

private theorem coordinate_mass_equal (c : C) (X : (WIdx S N → ℝ) → Vec (N c))
    (hX : ∀ i, Measurable (fun W => X W i))
    (hEq : ∀ π W i, X (permuteWeights S π W) i = X W (π c i))
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (i l : Fin (N c)) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal ((X W i) ^ 2) else 0 ∂law S N) =
      ∫⁻ W, if W ∈ G then ENNReal.ofReal ((X W l) ^ 2) else 0 ∂law S N := by
  let π : CoordinatePerm N := fun d => if hd : d = c then
    hd.symm ▸ Equiv.swap i l else Equiv.refl _
  have hp : π c = Equiv.swap i l := by simp [π]
  have hm : Measurable (fun W =>
      if W ∈ G then ENNReal.ofReal ((X W i) ^ 2) else 0) :=
    Measurable.ite hG (ENNReal.measurable_ofReal.comp ((hX i).pow_const 2)) measurable_const
  have hh := (permuteWeights_measurePreserving S π).lintegral_comp hm
  simpa only [hInv π, hEq, hp, Equiv.swap_apply_left] using hh.symm

private theorem selected_lintegral {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {d : ℕ} (hd : 0 < d) (f : Fin d → Ω → ℝ≥0∞) (hm : ∀ i, Measurable (f i))
    (he : ∀ i l, (∫⁻ W, f i W ∂μ) = ∫⁻ W, f l W ∂μ) (I : Finset (Fin d)) :
    (∫⁻ W, ∑ i ∈ I, f i W ∂μ) = (I.card : ℝ≥0∞) / d * ∫⁻ W, ∑ i, f i W ∂μ := by
  rw [lintegral_finsetSum I (fun i _ => hm i), lintegral_finsetSum Finset.univ (fun i _ => hm i)]
  simp_rw [he _ ⟨0, hd⟩]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [← mul_assoc, ENNReal.div_mul_cancel (by exact_mod_cast hd.ne') (by simp)]

private theorem discarded_sq_sum {a A : ℕ} (h : a ≤ A) (v : Vec A) :
    discarded h v ^ 2 = (∑ i ∈ Finset.univ.filter (fun i : Fin A => a ≤ i.val), v i ^ 2) / A := by
  rw [discarded, div_pow, Real.sq_sqrt (Nat.cast_nonneg _), EuclideanSpace.real_norm_sq_eq,
    Finset.sum_filter]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : i.val < a
  · simp [project, pad, restrict, hi, Nat.not_le_of_lt hi]
  · simp [project, pad, restrict, hi, Nat.le_of_not_gt hi]

private theorem equivariant_discarded_mass (c : C) (X : (WIdx S N → ℝ) → Vec (N c))
    (hX : ∀ i, Measurable (fun W => X W i))
    (hEq : ∀ π W i, X (permuteWeights S π W) i = X W (π c i))
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (a : ℕ) (ha : a ≤ N c) (hN : 0 < N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (discarded ha (X W) ^ 2) else 0 ∂law S N) =
      ENNReal.ofReal (1 - (a : ℝ) / N c) *
        ∫⁻ W, if W ∈ G then ENNReal.ofReal (‖X W‖ ^ 2 / N c) else 0 ∂law S N := by
  let d := N c
  let I := Finset.univ.filter (fun i : Fin d => a ≤ i.val)
  let f := fun i : Fin d => fun W : WIdx S N → ℝ =>
    if W ∈ G then ENNReal.ofReal ((X W i) ^ 2) / (d : ℝ≥0∞) else 0
  have hm : ∀ i, Measurable (f i) := by
    intro i
    apply Measurable.ite hG
    · exact (ENNReal.measurable_ofReal.comp
        ((hX i).pow_const 2)).div_const _
    · exact measurable_const
  have he : ∀ i l, (∫⁻ W, f i W ∂law S N) = ∫⁻ W, f l W ∂law S N := by
    intro i l
    have hh := coordinate_mass_equal S c X hX hEq G hG hInv i l
    have heq : ∀ i W, f i W = (d : ℝ≥0∞)⁻¹ *
        (if W ∈ G then ENNReal.ofReal ((X W i) ^ 2) else 0) := by
      intro i W
      by_cases hW : W ∈ G <;> simp [f, hW, div_eq_mul_inv, mul_comm]
    simp_rw [heq]
    rw [lintegral_const_mul' _ _ (by simp [show d ≠ 0 from hN.ne']),
      lintegral_const_mul' _ _ (by simp [show d ≠ 0 from hN.ne']), hh]
  have hpoint : ∀ W, (if W ∈ G then ENNReal.ofReal (discarded ha
      (WithLp.toLp 2 fun i => X W i) ^ 2) else 0) = ∑ i ∈ I, f i W := by
    intro W
    by_cases hW : W ∈ G
    · simp only [hW, ite_true, f]
      rw [discarded_sq_sum, ENNReal.ofReal_div_of_pos (by exact_mod_cast hN),
        ENNReal.ofReal_sum_of_nonneg (fun i _ => sq_nonneg _)]
      simp [I, d, div_eq_mul_inv, Finset.sum_mul]
    · simp [f, hW]
  have htotal : ∀ W, (if W ∈ G then ENNReal.ofReal
      (‖(WithLp.toLp 2 fun i : Fin d => X W i)‖ ^ 2 / d) else 0) = ∑ i, f i W := by
    intro W
    by_cases hW : W ∈ G
    · simp only [hW, ite_true, f]
      rw [EuclideanSpace.real_norm_sq_eq, ENNReal.ofReal_div_of_pos (by exact_mod_cast hN),
        ENNReal.ofReal_sum_of_nonneg (fun i _ => sq_nonneg _)]
      simp [div_eq_mul_inv, Finset.sum_mul]
    · simp [f, hW]
  have hcard : I.card = d - a := by
    by_cases had : a < d
    · have hI : I = Finset.Ici (⟨a, had⟩ : Fin d) := by
        ext i
        simp [I, Fin.le_iff_val_le_val]
      rw [hI, Fin.card_Ici]
    · have hz : I = ∅ := by
        apply Finset.eq_empty_iff_forall_notMem.2
        intro i hi
        have hh := (Finset.mem_filter.1 hi).2
        omega
      rw [hz, Finset.card_empty, Nat.sub_eq_zero_of_le (Nat.le_of_not_gt had)]
  have hr : (I.card : ℝ≥0∞) / d = ENNReal.ofReal (1 - (a : ℝ) / d) := by
    rw [hcard, ← ENNReal.ofReal_natCast (d - a), ← ENNReal.ofReal_natCast d,
      ← ENNReal.ofReal_div_of_pos (by exact_mod_cast hN)]
    congr 1
    rw [Nat.cast_sub ha]
    change ((d : ℝ) - a) / d = 1 - (a : ℝ) / d
    field_simp [show (d : ℝ) ≠ 0 from Nat.cast_ne_zero.mpr hN.ne']
  calc
    _ = ∫⁻ W, ∑ i ∈ I, f i W ∂law S N := lintegral_congr hpoint
    _ = (I.card : ℝ≥0∞) / d * ∫⁻ W, ∑ i, f i W ∂law S N :=
      selected_lintegral (law S N) hN f hm he I
    _ = _ := by
      rw [hr]
      congr 1
      exact (lintegral_congr htotal).symm

/-- Exchangeability identifies the expected discarded fraction exactly on every invariant class event. -/
theorem discarded_mass_expectation (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (j : Fin T) (a : ℕ) (ha : a ≤ N (S.outputClass j)) (hN : 0 < N (S.outputClass j)) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (discarded ha
        (WithLp.toLp 2 fun i => execute S N W T j i) ^ 2) else 0 ∂law S N) =
      ENNReal.ofReal (1 - (a : ℝ) / N (S.outputClass j)) *
        ∫⁻ W, if W ∈ G then ENNReal.ofReal
          (‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass j)) => execute S N W T j i)‖ ^ 2 /
            N (S.outputClass j)) else 0 ∂law S N := by
  refine equivariant_discarded_mass S (S.outputClass j)
    (fun W => WithLp.toLp 2 fun i => execute S N W T j i)
    (fun i => (continuous_execute S N hL hMF hLip T le_rfl j i).measurable) ?_ G hG hInv a ha hN
  intro π W i
  simp [execute_permute, permuteHistory, coordinateMap, i.isLt]

/-- Nonlinear executed inputs inherit the same class equivariance as outputs. -/
theorem execution_input_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (k : ℕ)
    (i : Fin (N (S.inputClass k))) :
    inputE S N (execute S N (permuteWeights S π W) k) i =
      inputE S N (execute S N W k) (π (S.inputClass k) i) := by
  rw [execute_permute]
  exact input_permute S π (execute S N W k) i

private theorem continuous_execution_input (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    {k : ℕ} (hk : k < T) (i : Fin (N (S.inputClass k))) :
    Continuous (fun W : WIdx S N → ℝ => inputE S N (execute S N W k) i) := by
  have hh : Continuous (fun W : WIdx S N → ℝ =>
      history S (S.inputClass k) (execute S N W k) i) := by
    apply continuous_pi
    intro j
    unfold history
    split_ifs
    · exact continuous_execute S N hL hMF hLip k hk.le j i
    · exact continuous_const
  have he : (fun W : WIdx S N → ℝ => inputE S N (execute S N W k) i) =
      fun W => S.σ k * S.φ k 0 (history S (S.inputClass k) (execute S N W k) i) := by
    funext W
    exact congrArg (fun x => S.σ k * x) (hMF k hk _ 0 _)
  rw [he]
  exact (continuous_scaledInput S hL (hLip k hk)).comp hh

/-- The discarded fraction identity also holds for nonlinear inputs on invariant events. -/
theorem input_discarded_mass_expectation (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    {k : ℕ} (hk : k < T) (a : ℕ) (ha : a ≤ N (S.inputClass k))
    (hN : 0 < N (S.inputClass k)) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal
        (discarded ha (inputE S N (execute S N W k)) ^ 2) else 0 ∂law S N) =
      ENNReal.ofReal (1 - (a : ℝ) / N (S.inputClass k)) *
        ∫⁻ W, if W ∈ G then ENNReal.ofReal
          (‖inputE S N (execute S N W k)‖ ^ 2 / N (S.inputClass k)) else 0 ∂law S N := by
  exact equivariant_discarded_mass S (S.inputClass k)
    (fun W => inputE S N (execute S N W k))
    (fun i => (continuous_execution_input S N hL hMF hLip hk i).measurable)
    (fun π W i => execution_input_permute S π W k i) G hG hInv a ha hN

/-- Explicit normalized input budget, including the nonlinear bias at this instruction. -/
def inputBudget (T : ℕ) (K L R : ℝ) (k : ℕ) : ℝ :=
  |S.σ k * S.φ k 0 0| + L * ∑ j : Fin k, normBudget S T K L R j

private theorem event_norm_square_bound {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {d : ℕ} (G : Set Ω) (X : Ω → Vec d) (B : ℝ)
    (hbudget : ∀ ω ∈ G, ‖X ω‖ / Real.sqrt d ≤ B) :
    (∫⁻ ω, if ω ∈ G then ENNReal.ofReal (‖X ω‖ ^ 2 / d) else 0 ∂μ) ≤ ENNReal.ofReal (B ^ 2) := by
  calc
    _ ≤ ∫⁻ _ω : Ω, ENNReal.ofReal (B ^ 2) ∂μ := by
      apply lintegral_mono
      intro ω
      dsimp only
      by_cases hω : ω ∈ G
      · rw [ite_eq_left hω]
        apply ENNReal.ofReal_le_ofReal
        have he := hbudget ω hω
        have hs := (sq_le_sq₀ (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
          ((div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans he)).2 he
        rwa [div_pow, Real.sq_sqrt (show (0 : ℝ) ≤ d from Nat.cast_nonneg _)] at hs
      · simp [hω]
    _ = _ := by simp

/-- The operator-event norm budget turns discarded mass into an explicit δ U² expectation bound. -/
theorem execution_discarded_bound {n : C → ℕ} {T : ℕ} {K L R δ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    (j : Fin T) (h : ∀ c, n c ≤ N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (discarded (h (S.outputClass j))
        (WithLp.toLp 2 fun i => execute S N W T j i) ^ 2) else 0 ∂law S N) ≤
      ENNReal.ofReal (δ * normBudget S T K L R j ^ 2) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hd : (0 : ℝ) < N (S.outputClass j) := by exact_mod_cast P₀.large_pos _
    have hδ0 : 0 ≤ δ := (sub_nonneg.2 ((div_le_one hd).2 (by exact_mod_cast h _))).trans (P₀.loss _)
    have : IsProbabilityMeasure (law S N) := by
      unfold law
      infer_instance
    have hb := event_norm_square_bound (law S N) G
      (fun W => WithLp.toLp 2 fun i => execute S N W T j i) (normBudget S T K L R j)
      (fun W hW => by
        simpa only [execute_at, nextE] using execution_norm_bound S (P W hW) j.isLt)
    rw [discarded_mass_expectation S N P₀.L_nonneg P₀.momentFree P₀.lipschitz G hG hInv j
      (n (S.outputClass j)) (h _) (P₀.large_pos _)]
    calc
      _ ≤ ENNReal.ofReal δ * ENNReal.ofReal (normBudget S T K L R j ^ 2) :=
        mul_le_mul (ENNReal.ofReal_le_ofReal (P₀.loss _)) hb bot_le bot_le
      _ = _ := (ENNReal.ofReal_mul hδ0).symm
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

/-- The same squared discarded-mass bound holds for nonlinear executed inputs. -/
theorem execution_input_discarded_bound {n : C → ℕ} {T : ℕ} {K L R δ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    {k : ℕ} (hk : k < T) (h : ∀ c, n c ≤ N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (discarded (h (S.inputClass k))
        (inputE S N (execute S N W k)) ^ 2) else 0 ∂law S N) ≤
      ENNReal.ofReal (δ * inputBudget S T K L R k ^ 2) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hd : (0 : ℝ) < N (S.inputClass k) := by exact_mod_cast P₀.large_pos _
    have hδ0 : 0 ≤ δ := (sub_nonneg.2 ((div_le_one hd).2 (by exact_mod_cast h _))).trans (P₀.loss _)
    have : IsProbabilityMeasure (law S N) := by
      unfold law
      infer_instance
    have hb := event_norm_square_bound (law S N) G
      (fun W => inputE S N (execute S N W k)) (inputBudget S T K L R k)
      (fun W hW => execution_input_norm_bound S (P W hW) hk)
    rw [input_discarded_mass_expectation S N P₀.L_nonneg P₀.momentFree P₀.lipschitz G hG hInv hk
      (n (S.inputClass k)) (h _) (P₀.large_pos _)]
    calc
      _ ≤ ENNReal.ofReal δ * ENNReal.ofReal (inputBudget S T K L R k ^ 2) :=
        mul_le_mul (ENNReal.ofReal_le_ofReal (P₀.loss _)) hb bot_le bot_le
      _ = _ := (ENNReal.ofReal_mul hδ0).symm
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

private theorem first_moment_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {X : Ω → ℝ} (hm : Measurable X) (hX : ∀ ω, 0 ≤ X ω)
    {a : ℝ} (ha : 0 ≤ a)
    (hb : (∫⁻ ω, ENNReal.ofReal (X ω ^ 2) ∂μ) ≤ ENNReal.ofReal (a ^ 2)) :
    (∫⁻ ω, ENNReal.ofReal (X ω) ∂μ) ≤ ENNReal.ofReal a := by
  have he : ∀ x : ℝ, 0 ≤ x → ENNReal.ofReal (x ^ 2) ^ (1 / 2 : ℝ) = ENNReal.ofReal x := by
    intro x hx
    rw [ENNReal.ofReal_rpow_of_nonneg (sq_nonneg _) (by norm_num),
      ← Real.sqrt_eq_rpow, Real.sqrt_sq hx]
  have hh := ENNReal.lintegral_mul_norm_pow_le
    (μ := μ) (f := fun ω => ENNReal.ofReal (X ω ^ 2)) (g := fun _ => 1)
    (ENNReal.measurable_ofReal.comp (hm.pow_const 2)).aemeasurable
    aemeasurable_const (p := (1 / 2 : ℝ)) (q := (1 / 2 : ℝ))
    (by norm_num) (by norm_num) (by norm_num)
  simp only [ENNReal.one_rpow, mul_one, he _ (hX _), lintegral_const, measure_univ] at hh
  exact hh.trans ((ENNReal.rpow_le_rpow hb (by norm_num)).trans_eq (he a ha))

private theorem event_sqrt_bound {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (G : Set Ω) (hG : MeasurableSet G) (X : Ω → ℝ)
    (hm : Measurable X) (hX : ∀ ω, 0 ≤ X ω) {δ B : ℝ} (hδ : 0 ≤ δ) (hB : 0 ≤ B)
    (hb : (∫⁻ ω, if ω ∈ G then ENNReal.ofReal (X ω ^ 2) else 0 ∂μ) ≤ ENNReal.ofReal (δ * B ^ 2)) :
    (∫⁻ ω, if ω ∈ G then ENNReal.ofReal (X ω) else 0 ∂μ) ≤ ENNReal.ofReal (Real.sqrt δ * B) := by
  let Y := fun ω => if ω ∈ G then X ω else 0
  have hY : Measurable Y := Measurable.ite hG hm measurable_const
  have hh := first_moment_le μ hY (fun ω => by
    dsimp [Y]
    split_ifs
    · exact hX ω
    · exact le_rfl) (mul_nonneg (Real.sqrt_nonneg δ) hB) (by
      simpa only [Y, ite_pow, zero_pow (by omega : 2 ≠ 0), apply_ite ENNReal.ofReal,
        ENNReal.ofReal_zero, mul_pow, Real.sq_sqrt hδ] using hb)
  simpa only [Y, apply_ite ENNReal.ofReal, ENNReal.ofReal_zero] using hh

private theorem continuous_discarded {a d : ℕ} (h : a ≤ d) : Continuous (discarded h) := by
  have hp : Continuous (project h) := by
    apply (PiLp.continuous_toLp 2 _).comp
    apply continuous_pi
    intro i
    simp only [restrict]
    split_ifs
    · fun_prop
    · exact continuous_const
  exact (continuous_id.sub hp).norm.div_const _

/-- Squared discarded-mass control implies its sharp first-moment bound on the good event. -/
theorem execution_discarded_first_moment {n : C → ℕ} {T : ℕ} {K L R δ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    (j : Fin T) (h : ∀ c, n c ≤ N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (discarded (h (S.outputClass j))
        (WithLp.toLp 2 fun i => execute S N W T j i)) else 0 ∂law S N) ≤
      ENNReal.ofReal (Real.sqrt δ * normBudget S T K L R j) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hδ : 0 ≤ δ := (sub_nonneg.2 ((div_le_one (show (0 : ℝ) < N (S.outputClass j) by
      exact_mod_cast P₀.large_pos _)).2 (by exact_mod_cast h _))).trans (P₀.loss _)
    have hB : 0 ≤ normBudget S T K L R j :=
      (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans (execution_norm_bound S P₀ j.isLt)
    have hm := ((continuous_discarded (h (S.outputClass j))).comp ((PiLp.continuous_toLp 2 _).comp
      (continuous_pi fun i => continuous_execute S N P₀.L_nonneg P₀.momentFree
        P₀.lipschitz T le_rfl j i))).measurable
    have : IsProbabilityMeasure (law S N) := by
      unfold law
      infer_instance
    exact event_sqrt_bound (law S N) G hG _ hm
      (fun _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)) hδ hB
      (execution_discarded_bound S G hG hInv P j h)
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

/-- Nonlinear inputs have the same square-root-loss first-moment bound. -/
theorem execution_input_discarded_first_moment {n : C → ℕ} {T : ℕ} {K L R δ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    {k : ℕ} (hk : k < T) (h : ∀ c, n c ≤ N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (discarded (h (S.inputClass k))
        (inputE S N (execute S N W k))) else 0 ∂law S N) ≤
      ENNReal.ofReal (Real.sqrt δ * inputBudget S T K L R k) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hδ : 0 ≤ δ := (sub_nonneg.2 ((div_le_one (show (0 : ℝ) < N (S.inputClass k) by
      exact_mod_cast P₀.large_pos _)).2 (by exact_mod_cast h _))).trans (P₀.loss _)
    have hB : 0 ≤ inputBudget S T K L R k :=
      (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans (execution_input_norm_bound S P₀ hk)
    have hm := ((continuous_discarded (h (S.inputClass k))).comp
      ((PiLp.continuous_toLp 2 _).comp (continuous_pi fun i =>
        continuous_execution_input S N P₀.L_nonneg P₀.momentFree P₀.lipschitz hk i))).measurable
    have : IsProbabilityMeasure (law S N) := by
      unfold law
      infer_instance
    exact event_sqrt_bound (law S N) G hG _ hm
      (fun _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)) hδ hB
      (execution_input_discarded_bound S G hG hInv P hk h)
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

private theorem continuous_execution_next (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    {k : ℕ} (hk : k < T) :
    Continuous (fun W : WIdx S N → ℝ => nextE S N W (execute S N W k)) := by
  have he : (fun W : WIdx S N → ℝ => nextE S N W (execute S N W k)) =
      fun W => WithLp.toLp 2 fun i : Fin (N (S.outputClass k)) => execute S N W T ⟨k, hk⟩ i := by
    funext W
    unfold nextE
    rw [execute_at]
  rw [he]
  exact (PiLp.continuous_toLp 2 _).comp
    (continuous_pi fun i => continuous_execute S N hL hMF hLip T le_rfl ⟨k, hk⟩ i)

/-- Explicit forcing coefficient, independent of the two profile dimensions and their loss. -/
def forcingBudget (T : ℕ) (K L R : ℝ) (k : ℕ) : ℝ :=
  2 * normBudget S T K L R k + Real.sqrt 2 * K * R * inputBudget S T K L R k

/-- Expected forcing on an invariant operator event is at most its explicit budget times √δ. -/
theorem execution_forcing_expectation {n : C → ℕ} {T : ℕ} {K L R δ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    {k : ℕ} (hk : k < T) (h : ∀ c, n c ≤ N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (forcing S h W K R δ k) else 0 ∂law S N) ≤
      ENNReal.ofReal (forcingBudget S T K L R k * Real.sqrt δ) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hδ : 0 ≤ δ := (sub_nonneg.2 ((div_le_one (show (0 : ℝ) < N (S.inputClass k) by
      exact_mod_cast P₀.large_pos _)).2 (by exact_mod_cast h _))).trans (P₀.loss _)
    have hδs : δ ≤ Real.sqrt δ := Real.le_sqrt_self_iff.2 (by linarith [P₀.half])
    have hU : 0 ≤ normBudget S T K L R k :=
      (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans (execution_norm_bound S P₀ hk)
    have hI : 0 ≤ inputBudget S T K L R k :=
      (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans (execution_input_norm_bound S P₀ hk)
    let a := Real.sqrt 2 * K * R
    have ha : 0 ≤ a := mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) P₀.K_nonneg) (P₀.R_nonneg hk)
    let y := fun W => discarded (h (S.outputClass k)) (nextE S N W (execute S N W k))
    let x := fun W => discarded (h (S.inputClass k)) (inputE S N (execute S N W k))
    have hy0 : ∀ W, 0 ≤ y W := fun _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
    have hx0 : ∀ W, 0 ≤ x W := fun _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
    let f := fun W => if W ∈ G then ENNReal.ofReal (y W) else 0
    let g := fun W => if W ∈ G then ENNReal.ofReal (x W) else 0
    have hm : Measurable f := by
      apply Measurable.ite hG _ measurable_const
      exact ENNReal.measurable_ofReal.comp (((continuous_discarded _).comp
        (continuous_execution_next S N P₀.L_nonneg P₀.momentFree P₀.lipschitz hk)).measurable)
    have hy := execution_discarded_first_moment S G hG hInv P ⟨k, hk⟩ h
    have hy' : (∫⁻ W, f W ∂law S N) ≤ ENNReal.ofReal (Real.sqrt δ * normBudget S T K L R k) := by
      simpa only [f, y, execute_at, nextE] using hy
    have hx := execution_input_discarded_first_moment S G hG hInv P hk h
    have : IsProbabilityMeasure (law S N) := by
      unfold law
      infer_instance
    calc
      _ ≤ ∫⁻ W, ENNReal.ofReal (δ * normBudget S T K L R k) + f W + ENNReal.ofReal a * g W
          ∂law S N := by
        apply lintegral_mono
        intro W
        by_cases hW : W ∈ G
        · simp only [hW, ite_true, f, g]
          rw [← ENNReal.ofReal_mul ha,
            ← ENNReal.ofReal_add (mul_nonneg hδ hU) (hy0 W),
            ← ENNReal.ofReal_add (add_nonneg (mul_nonneg hδ hU) (hy0 W)) (mul_nonneg ha (hx0 W))]
          apply ENNReal.ofReal_le_ofReal
          have hh := mul_le_mul_of_nonneg_left (execution_norm_bound S (P W hW) hk) hδ
          dsimp [forcing, localForcing, y, x, a]
          linarith
        · simp [hW]
      _ = ENNReal.ofReal (δ * normBudget S T K L R k) +
          (∫⁻ W, f W ∂law S N) + ENNReal.ofReal a * ∫⁻ W, g W ∂law S N := by
        rw [lintegral_add_left (f := fun W => ENNReal.ofReal (δ * normBudget S T K L R k) + f W)
          (measurable_const.add hm), lintegral_add_left measurable_const,
          lintegral_const_mul' _ _ (by simp)]
        simp
      _ ≤ ENNReal.ofReal (δ * normBudget S T K L R k) +
          ENNReal.ofReal (Real.sqrt δ * normBudget S T K L R k) +
          ENNReal.ofReal a * ENNReal.ofReal (Real.sqrt δ * inputBudget S T K L R k) :=
        add_le_add (add_le_add le_rfl hy') (mul_le_mul le_rfl hx bot_le bot_le)
      _ = ENNReal.ofReal ((δ + Real.sqrt δ) * normBudget S T K L R k +
          a * (Real.sqrt δ * inputBudget S T K L R k)) := by
        rw [← ENNReal.ofReal_mul ha, ← ENNReal.ofReal_add (mul_nonneg hδ hU) (by positivity),
          ← ENNReal.ofReal_add (by positivity) (by positivity)]
        congr 1
        ring
      _ ≤ _ := by
        apply ENNReal.ofReal_le_ofReal
        dsimp [forcingBudget, a]
        nlinarith [mul_le_mul_of_nonneg_right hδs hU]
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

private theorem continuous_forcing (N : C → ℕ) {n : C → ℕ} (h : ∀ c, n c ≤ N c)
    {T : ℕ} {K L R δ : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    {k : ℕ} (hk : k < T) : Continuous (fun W : WIdx S N → ℝ => forcing S h W K R δ k) := by
  have hy := continuous_execution_next S N hL hMF hLip hk
  have hx := (PiLp.continuous_toLp 2 _).comp
    (continuous_pi fun i => continuous_execution_input S N hL hMF hLip hk i)
  exact ((hy.norm.div_const _).const_mul δ).add
    (((continuous_discarded _).comp hy)) |>.add
      (((continuous_discarded _).comp hx).const_mul _)

/-- Explicit coefficient for the expected propagated error at instruction k. -/
def errorBudget (T : ℕ) (K L R : ℝ) (k : ℕ) : ℝ :=
  (1 + Real.sqrt 2 * K * R * L) ^ (k + 1) * ∑ j : Fin (k + 1), forcingBudget S T K L R j

/-- The deterministic recursion and expected forcing give an explicit √δ error expectation. -/
theorem execution_error_expectation {n : C → ℕ} {T : ℕ} {K L R δ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    {k : ℕ} (hk : k < T) (h : ∀ c, n c ≤ N c) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal (error S n N
        (execute S n (crop S h W) T) (execute S N W T) ⟨k, hk⟩) else 0 ∂law S N) ≤
      ENNReal.ofReal (errorBudget S T K L R k * Real.sqrt δ) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hK := P₀.K_nonneg
    have hR := P₀.R_nonneg hk
    have hL := P₀.L_nonneg
    have hδ : 0 ≤ δ := (sub_nonneg.2 ((div_le_one (show (0 : ℝ) < N (S.inputClass k) by
      exact_mod_cast P₀.large_pos _)).2 (by exact_mod_cast h _))).trans (P₀.loss _)
    let a := (1 + Real.sqrt 2 * K * R * L) ^ (k + 1)
    have ha : 0 ≤ a := by
      dsimp [a]
      positivity
    let f := fun j : Fin (k + 1) => fun W =>
      if W ∈ G then ENNReal.ofReal (forcing S h W K R δ j) else 0
    have hm : ∀ j, Measurable (f j) := fun j => Measurable.ite hG
      (ENNReal.measurable_ofReal.comp (continuous_forcing S N h P₀.L_nonneg P₀.momentFree
        P₀.lipschitz (by omega : j.val < T)).measurable) measurable_const
    have hb : ∀ j : Fin (k + 1), 0 ≤ forcingBudget S T K L R j := by
      intro j
      unfold forcingBudget inputBudget normBudget biasBudget
      positivity
    calc
      _ ≤ ∫⁻ W, ENNReal.ofReal a * ∑ j, f j W ∂law S N := by
        apply lintegral_mono
        intro W
        by_cases hW : W ∈ G
        · simp only [f, hW, ite_true]
          rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => by
            dsimp [forcing, localForcing, discarded]
            positivity), ← ENNReal.ofReal_mul ha]
          apply ENNReal.ofReal_le_ofReal
          simpa only [a, ← Fin.sum_univ_eq_sum_range] using execution_error_bound S (P W hW) hk
        · simp [hW, f]
      _ = ENNReal.ofReal a * ∑ j, ∫⁻ W, f j W ∂law S N := by
        rw [lintegral_const_mul' _ _ (by simp), lintegral_finsetSum _ (fun j _ => hm j)]
      _ ≤ ENNReal.ofReal a * ∑ j : Fin (k + 1),
          ENNReal.ofReal (forcingBudget S T K L R j * Real.sqrt δ) := by
        gcongr with j
        exact execution_forcing_expectation S G hG hInv P (by omega : j.val < T) h
      _ = _ := by
        rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => mul_nonneg (hb j) (Real.sqrt_nonneg _)),
          ← ENNReal.ofReal_mul ha]
        congr 1
        simp only [errorBudget, a, Finset.sum_mul, mul_assoc]
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

#print axioms execution_input_permute
#print axioms input_discarded_mass_expectation
#print axioms execution_input_discarded_bound
#print axioms execution_discarded_first_moment
#print axioms execution_input_discarded_first_moment
#print axioms execution_forcing_expectation
#print axioms execution_error_expectation
#print axioms execution_discarded_bound
#print axioms discarded_mass_expectation
#print axioms execution_exchangeable
#print axioms operatorEvent_permute_iff
#print axioms execute_permute
#print axioms permuteWeights_measurePreserving

end TensorEngine.VardimReal