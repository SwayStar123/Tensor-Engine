import TensorEngine.Proofs.VardimReal.Event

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

/-- Invariant class events give equal expected squared mass to every coordinate. -/
theorem coordinate_mass_equal (N : C → ℕ) {T : ℕ} {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ k < T, ∀ u v,
      |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (j : Fin T) (i l : Fin (N (S.outputClass j))) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal ((execute S N W T j i) ^ 2) else 0 ∂law S N) =
      ∫⁻ W, if W ∈ G then ENNReal.ofReal ((execute S N W T j l) ^ 2) else 0 ∂law S N := by
  let π : CoordinatePerm N := fun c => if hc : c = S.outputClass j then
    hc.symm ▸ Equiv.swap i l else Equiv.refl _
  have hp : π (S.outputClass j) = Equiv.swap i l := by simp [π]
  have he : ∀ W, execute S N (permuteWeights S π W) T j i = execute S N W T j l := by
    intro W
    rw [execute_permute]
    simp [permuteHistory, coordinateMap, i.isLt, hp]
  have hm : Measurable (fun W : WIdx S N → ℝ =>
      if W ∈ G then ENNReal.ofReal ((execute S N W T j i) ^ 2) else 0) := by
    apply Measurable.ite hG
    · exact ENNReal.measurable_ofReal.comp ((continuous_execute S N hL hMF hLip T le_rfl j i).measurable.pow_const 2)
    · exact measurable_const
  have hh := (permuteWeights_measurePreserving S π).lintegral_comp hm
  simpa only [hInv π, he] using hh.symm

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
  let d := N (S.outputClass j)
  let I := Finset.univ.filter (fun i : Fin d => a ≤ i.val)
  let f := fun i : Fin d => fun W : WIdx S N → ℝ =>
    if W ∈ G then ENNReal.ofReal ((execute S N W T j i) ^ 2) / (d : ℝ≥0∞) else 0
  have hm : ∀ i, Measurable (f i) := by
    intro i
    apply Measurable.ite hG
    · exact (ENNReal.measurable_ofReal.comp
        ((continuous_execute S N hL hMF hLip T le_rfl j i).measurable.pow_const 2)).div_const _
    · exact measurable_const
  have he : ∀ i l, (∫⁻ W, f i W ∂law S N) = ∫⁻ W, f l W ∂law S N := by
    intro i l
    have hh := coordinate_mass_equal S N hL hMF hLip G hG hInv j i l
    have heq : ∀ i W, f i W = (d : ℝ≥0∞)⁻¹ *
        (if W ∈ G then ENNReal.ofReal ((execute S N W T j i) ^ 2) else 0) := by
      intro i W
      by_cases hW : W ∈ G <;> simp [f, hW, div_eq_mul_inv, mul_comm]
    simp_rw [heq]
    rw [lintegral_const_mul' _ _ (by simp [show d ≠ 0 from hN.ne']), lintegral_const_mul' _ _ (by simp [show d ≠ 0 from hN.ne']), hh]
  have hpoint : ∀ W, (if W ∈ G then ENNReal.ofReal (discarded ha
      (WithLp.toLp 2 fun i => execute S N W T j i) ^ 2) else 0) = ∑ i ∈ I, f i W := by
    intro W
    by_cases hW : W ∈ G
    · simp only [hW, ite_true, f]
      rw [discarded_sq_sum, ENNReal.ofReal_div_of_pos (by exact_mod_cast hN),
        ENNReal.ofReal_sum_of_nonneg (fun i _ => sq_nonneg _)]
      simp [I, d, div_eq_mul_inv, Finset.sum_mul]
    · simp [f, hW]
  have htotal : ∀ W, (if W ∈ G then ENNReal.ofReal
      (‖(WithLp.toLp 2 fun i : Fin d => execute S N W T j i)‖ ^ 2 / d) else 0) = ∑ i, f i W := by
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
    have hb : (∫⁻ W, if W ∈ G then ENNReal.ofReal
        (‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass j)) => execute S N W T j i)‖ ^ 2 /
          N (S.outputClass j)) else 0 ∂law S N) ≤ ENNReal.ofReal (normBudget S T K L R j ^ 2) := by
      calc
        _ ≤ ∫⁻ _W : WIdx S N → ℝ, ENNReal.ofReal (normBudget S T K L R j ^ 2) ∂law S N := by
          apply lintegral_mono
          intro W
          dsimp only
          by_cases hW : W ∈ G
          · rw [ite_eq_left hW]
            apply ENNReal.ofReal_le_ofReal
            have hv := execution_norm_bound S (P W hW) j.isLt
            have he : (‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass j)) => execute S N W T j i)‖ /
                Real.sqrt (N (S.outputClass j))) ≤ normBudget S T K L R j := by
              simpa only [execute_at, nextE] using hv
            have hs := (sq_le_sq₀ (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
              ((div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans he)).2 he
            rwa [div_pow, Real.sq_sqrt hd.le] at hs
          · simp [hW]
        _ = _ := by simp
    rw [discarded_mass_expectation S N P₀.L_nonneg P₀.momentFree P₀.lipschitz G hG hInv j
      (n (S.outputClass j)) (h _) (P₀.large_pos _)]
    calc
      _ ≤ ENNReal.ofReal δ * ENNReal.ofReal (normBudget S T K L R j ^ 2) :=
        mul_le_mul (ENNReal.ofReal_le_ofReal (P₀.loss _)) hb bot_le bot_le
      _ = _ := (ENNReal.ofReal_mul hδ0).symm
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

#print axioms execution_discarded_bound
#print axioms discarded_mass_expectation
#print axioms execution_exchangeable
#print axioms operatorEvent_permute_iff
#print axioms execute_permute
#print axioms permuteWeights_measurePreserving

end TensorEngine.VardimReal