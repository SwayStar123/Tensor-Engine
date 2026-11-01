import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep

/-! Identification of the literal one-step training program with its closed Gaussian law. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

namespace Identification

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

private lemma pg_old {k : ℕ} (θ : GenX.ParG k) (r : Fin (k + 1) → Fin 5 → ℝ)
    (q : Fin 5) {s t : ℕ} (hs : s < k) (ht : t < k) :
    GenX.pg (GenX.growP θ r) q s t = GenX.pg θ q s t := by
  unfold GenX.pg GenX.growP
  rw [dite_eq_left (by omega), dite_eq_left (by omega), dite_eq_left hs, dite_eq_left ht]
  change (Fin.snoc (α := fun _ => Fin (k + 1) → Fin 5 → ℝ) _ r (Fin.castSucc ⟨s, hs⟩))
    (Fin.castSucc ⟨t, ht⟩) q = _
  simp only [Fin.snoc_castSucc]

private lemma pg_new {k : ℕ} (θ : GenX.ParG k) (r : Fin (k + 1) → Fin 5 → ℝ)
    (q : Fin 5) {t : ℕ} (ht : t < k + 1) :
    GenX.pg (GenX.growP θ r) q k t = r ⟨t, ht⟩ q := by
  unfold GenX.pg GenX.growP
  rw [dite_eq_left (by omega), dite_eq_left ht]
  change (Fin.snoc (α := fun _ => Fin (k + 1) → Fin 5 → ℝ) _ r (Fin.last k)) _ q = _
  rw [Fin.snoc_last]

private lemma pg_rest {k : ℕ} (θ : GenX.ParG (k + 1)) (q : Fin 5)
    {s t : ℕ} (hs : s < k) (ht : t < k) : GenX.pg (GenX.restP θ) q s t = GenX.pg θ q s t := by
  simp only [GenX.pg, GenX.restP, dite_eq_left hs, dite_eq_left ht, dite_eq_left (show s < k + 1 by omega),
    dite_eq_left (show t < k + 1 by omega)]
  rfl

lemma parameter_stage {K j k : ℕ} (hjk : j ≤ k) (q : Fin 5) {s t : ℕ} (hs : s < j) (ht : t < j) :
    GenX.pg (GenX.thetaStarG mat tr σ φ ψ K k) q s t = GenX.pg (GenX.thetaStarG mat tr σ φ ψ K j) q s t := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih =>
    rw [GenX.thetaStarG, pg_old _ _ q (by omega) (by omega), ih]

lemma parameter_row {K k t : ℕ} (q : Fin 5) (ht : t ≤ k) :
    GenX.pg (GenX.thetaStarG mat tr σ φ ψ K (k + 1)) q k t =
      GenX.newRowStar mat tr σ φ ψ K k (GenX.thetaStarG mat tr σ φ ψ K k) ⟨t, by omega⟩ q := by
  rw [GenX.thetaStarG, pg_new _ _ q (by omega)]

lemma row_first_use {k : ℕ} (hk : ∀ s < k, mat s ≠ mat k) :
    ∀ m (hm : k + 1 ≤ m) (θ : GenX.ParG m) (e : Fin m → ℝ),
      GenX.zG mat tr σ φ m θ e ⟨k, hm⟩ = GenX.pg θ 0 k k * e ⟨k, hm⟩ := by
  intro m hm
  induction m, hm using Nat.le_induction with
  | base =>
    intro θ e
    change (Fin.snoc (α := fun _ => Fin 2 → ℝ) _ _ (Fin.last k)) 0 = _
    rw [Fin.snoc_last]
    change GenX.newG mat tr θ (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e)) (eg e) = _
    have h1 : ∀ s : Fin k, cls mat tr s ≠ cls mat tr k := by
      intro s h
      have : mat s = mat k := by
        simp only [cls, Fin.mk.injEq] at h
        split_ifs at h <;> apply Fin.ext <;> omega
      exact hk s s.isLt this
    have h2 : ∀ s : Fin k, cls mat tr s ≠ oppClass mat tr k := by
      intro s h
      have : mat s = mat k := by
        have he := congrArg Fin.val h
        cases hs : tr s <;> cases ht : tr k <;>
          simp [cls, oppClass, fClass, bClass, hs, ht] at he <;> apply Fin.ext <;> omega
      exact hk s s.isLt this
    simp only [GenX.newG, GenX.aRow, h1, h2, ite_false, Finset.sum_const_zero, zero_add, add_zero, sub_zero]
    simp [eg]
  | succ m hm ih =>
    intro θ e
    change GenX.stG mat tr σ φ (m + 1) θ e (Fin.castSucc ⟨k, hm⟩) 0 = _
    simp only [GenX.stG, Fin.snoc_castSucc]
    change GenX.zG mat tr σ φ m (GenX.restP θ) (Fin.init e) ⟨k, hm⟩ = _
    rw [ih (GenX.restP θ) (Fin.init e), pg_rest θ 0 hm hm]
    rfl

lemma pivot_first {K k m : ℕ} (hm : k < m) (hk : ∀ s < k, cls mat tr s ≠ cls mat tr k) :
    GenX.pg (GenX.thetaStarG mat tr σ φ ψ K m) 0 k k =
      Real.sqrt (GenX.gramG mat tr σ φ k (GenX.thetaStarG mat tr σ φ ψ K k) k k) := by
  rw [parameter_stage mat tr σ φ ψ (show k + 1 ≤ m by omega) 0 (by omega) (by omega),
    parameter_row mat tr σ φ ψ 0 le_rfl]
  change cholRec _ _ k k = _
  rw [cholRec_diag]
  rw [Finset.sum_eq_zero (fun (s : Fin k) _ => ite_eq_right (hk s s.isLt)), sub_zero]

lemma state_stage {K j k : ℕ} (hjk : j ≤ k) (e : Fin k → ℝ) (c : Fin j) (q : Fin 2) :
    GenX.stG mat tr σ φ k (GenX.thetaStarG mat tr σ φ ψ K k) e (Fin.castLE hjk c) q =
      GenX.stG mat tr σ φ j (GenX.thetaStarG mat tr σ φ ψ K j)
        (fun i => e (Fin.castLE hjk i)) c q := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih =>
    change (Fin.snoc (α := fun _ => Fin 2 → ℝ) _ _ (Fin.castSucc (Fin.castLE hjk c))) q = _
    rw [Fin.snoc_castSucc]
    have hr : GenX.restP (GenX.thetaStarG mat tr σ φ ψ K (k + 1)) =
        GenX.thetaStarG mat tr σ φ ψ K k := by
      funext s t
      simp only [GenX.thetaStarG, GenX.restP, GenX.growP, Fin.snoc_castSucc]
    rw [hr, ih (Fin.init e)]
    rfl

lemma noise_parameters_zero (K k : ℕ) (s t : ℕ) :
    GenX.pg (GenX.thetaStarG mat tr σ φ ψ K k) 1 s t = 0 := by
  have hz : ∀ k (s t : Fin k), GenX.thetaStarG mat tr σ φ ψ K k s t 1 = 0 := by
    intro k
    induction k with
    | zero =>
      intro s
      exact s.elim0
    | succ k ih =>
      intro s t
      refine Fin.lastCases ?_ (fun s => ?_) s
      · simp only [GenX.thetaStarG, GenX.growP, Fin.snoc_last, GenX.newRowStar, Matrix.cons_val_one,
          Matrix.cons_val_zero]
      · refine Fin.lastCases ?_ (fun t => ?_) t
        · simp only [GenX.thetaStarG, GenX.growP, Fin.snoc_castSucc, Fin.snoc_last, Pi.zero_apply]
        · simpa only [GenX.thetaStarG, GenX.growP, Fin.snoc_castSucc] using ih s t
  unfold GenX.pg
  split_ifs <;> simp_all

lemma answer_star {K k m : ℕ} (S : Fin m → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ) :
    GenX.aRow mat tr (GenX.thetaStarG mat tr σ φ ψ K k) S e s = e s := by
  simp only [GenX.aRow, noise_parameters_zero mat tr σ φ ψ, zero_mul, ite_self,
    Finset.sum_const_zero, sub_zero]

lemma state_last {K k : ℕ} (e : Fin (k + 1) → ℝ) :
    GenX.stG mat tr σ φ (k + 1) (GenX.thetaStarG mat tr σ φ ψ K (k + 1)) e (Fin.last k) =
      ![GenX.newG mat tr (GenX.thetaStarG mat tr σ φ ψ K (k + 1))
          (GenX.stG mat tr σ φ k (GenX.thetaStarG mat tr σ φ ψ K k) (Fin.init e)) (eg e),
        GenX.newD mat tr σ φ (GenX.thetaStarG mat tr σ φ ψ K (k + 1))
          (GenX.stG mat tr σ φ k (GenX.thetaStarG mat tr σ φ ψ K k) (Fin.init e))] := by
  have hr : GenX.restP (GenX.thetaStarG mat tr σ φ ψ K (k + 1)) =
      GenX.thetaStarG mat tr σ φ ψ K k := by
    funext s t
    simp only [GenX.thetaStarG, GenX.restP, GenX.growP, Fin.snoc_castSucc]
  simp only [GenX.stG, Fin.snoc_last, hr]

end Identification

/-- Limit parameters for the literal one-step training program. -/
abbrev oneStepParameters (y η : ℝ) (k : ℕ) : GenX.ParG k :=
  GenX.thetaStarG (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 12 k

/-- The instruction rows driven by independent standard Gaussian coordinates. -/
abbrev oneStepRow (y η : ℝ) (k : ℕ) (e : Fin k → ℝ) : Fin k → ℝ :=
  GenX.zG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    k (oneStepParameters y η k) e

private lemma initial_input (y η : ℝ) (k : ℕ) (hk : k ≤ 2) (m u : Fin k → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 k m u = 1 := by
  interval_cases k <;> norm_num [tPhi, posOf, stepOf, bsz]

private lemma first_matrix (k : ℕ) (hk : k ≤ 3) : ∀ s < k, tMat 1 s ≠ tMat 1 k := by
  intro s hs
  interval_cases k <;> interval_cases s <;> norm_num [tMat, isW, posOf, stepOf, bsz, tK]

private lemma initial_pivot (y η : ℝ) (k : ℕ) (hk : k ≤ 2) (m : ℕ) (hm : k < m) :
    GenX.pg (oneStepParameters y η m) 0 k k = 1 := by
  rw [Identification.pivot_first (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) hm]
  · simp only [GenX.gramG, inpM, le_refl, dite_true, one_mul, initial_input y η k hk]
    simp
  · intro s hs h
    have hmat : tMat 1 s = tMat 1 k := by
      simp only [cls, Fin.mk.injEq] at h
      split_ifs at h <;> apply Fin.ext <;> omega
    exact first_matrix k (by omega) s hs hmat

/-- Instructions zero, one and two have their own unscaled Gaussian rows. -/
lemma initial_rows (y η : ℝ) {m : ℕ} (e : Fin m → ℝ) (k : Fin m) (hk : (k : ℕ) ≤ 2) :
    oneStepRow y η m e k = e k := by
  unfold oneStepRow
  rw [Identification.row_first_use (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (first_matrix k (by omega)) m k.isLt,
    initial_pivot y η k hk m k.isLt, one_mul]
private lemma coordinate_integral {k : ℕ} (i : Fin k) (f : ℝ → ℝ) (hf : Measurable f) :
    (∫ e, f (e i) ∂stdPi k) = ∫ x, f x ∂γ := by
  have hm := (measurePreserving_eval (fun _ : Fin k => γ) i).map_eq
  rw [← hm]
  exact (integral_map (measurable_pi_apply i).aemeasurable
    (hf.aestronglyMeasurable)).symm

private lemma pair_integral {k : ℕ} (i j : Fin k) (hij : i ≠ j)
    (f : ℝ × ℝ → ℝ) (hf : Measurable f) :
    (∫ e, f (e i, e j) ∂stdPi k) = ∫ w, f w ∂columnLaw := by
  have hind : iIndepFun (fun i (e : Fin k → ℝ) => e i) (stdPi k) :=
    iIndepFun_pi (X := fun _ (x : ℝ) => x) (fun _ => aemeasurable_id)
  have hm := (hind.indepFun hij).map_prod_eq_prod_map_map
    (measurable_pi_apply i).aemeasurable (measurable_pi_apply j).aemeasurable
  have hi := (measurePreserving_eval (fun _ : Fin k => γ) i).map_eq
  have hj := (measurePreserving_eval (fun _ : Fin k => γ) j).map_eq
  change (stdPi k).map (fun e => e i) = γ at hi
  change (stdPi k).map (fun e => e j) = γ at hj
  rw [hi, hj] at hm
  change _ = ∫ w, f w ∂(γ.prod γ)
  rw [← hm]
  exact (integral_map ((measurable_pi_apply i).prodMk (measurable_pi_apply j)).aemeasurable
    hf.aestronglyMeasurable).symm

private lemma forward_input (y η : ℝ) (m u : Fin 3 → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 3 m u = Real.tanh (u 0) := by
  simp [tPhi, posOf, stepOf, bsz, h1F, eg]

private lemma forward_pivot (y η : ℝ) {m : ℕ} (hm : 3 < m) :
    GenX.pg (oneStepParameters y η m) 0 3 3 = Real.sqrt q := by
  rw [Identification.pivot_first (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) hm]
  · apply congrArg Real.sqrt
    simp only [GenX.gramG, inpM, le_refl, dite_true, one_mul, forward_input]
    change (∫ e, Real.tanh (oneStepRow y η 3 e 0) *
      Real.tanh (oneStepRow y η 3 e 0) ∂stdPi 3) = q
    have he : (fun e : Fin 3 → ℝ => Real.tanh (oneStepRow y η 3 e 0) *
        Real.tanh (oneStepRow y η 3 e 0)) = fun e => Real.tanh (e 0) ^ 2 := by
      funext e
      rw [initial_rows y η e 0 (by norm_num)]
      ring
    rw [he]
    exact coordinate_integral 0 _ (continuous_tanh.measurable.pow_const 2)
  · intro s hs h
    interval_cases s <;> norm_num [cls, tMat, tTr, isW, posOf, stepOf, bsz, tK] at h

/-- Instruction three is the initial hidden preactivation with variance q. -/
lemma initial_forward_row (y η : ℝ) {m : ℕ} (hm : 3 < m) (e : Fin m → ℝ) :
    oneStepRow y η m e ⟨3, hm⟩ = H (e ⟨3, hm⟩) := by
  unfold oneStepRow
  rw [Identification.row_first_use (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (first_matrix 3 (by norm_num)) m hm,
    forward_pivot y η hm]
  rfl

private lemma initial_output_input (y η : ℝ) (m u : Fin 4 → ℝ) :
    tPsi Real.tanh d (fun f => f - y) η 1 4 m u = u 1 * Real.tanh (u 3) := by
  change vF Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 0 *
    Real.tanh (h2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 0) = _
  rw [vF, h2F]
  simp [fIdx, bsz, eg]

/-- The initial output moment is exactly zero for every target and learning rate. -/
theorem initial_output_zero (y η : ℝ) {m : ℕ} (hm : 4 < m) :
    GenX.pg (oneStepParameters y η m) 4 4 4 = 0 := by
  rw [Identification.parameter_stage (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
    (show 5 ≤ m by omega) 4 (by norm_num) (by norm_num),
    Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 4 le_rfl]
  change (∫ e, tPsi Real.tanh d (fun f => f - y) η 1 4 _ (oneStepRow y η 4 e) ∂stdPi 4) = 0
  simp only [initial_output_input]
  have he : (fun e : Fin 4 → ℝ => oneStepRow y η 4 e 1 * Real.tanh (oneStepRow y η 4 e 3)) =
      fun e => e 1 * Real.tanh (H (e 3)) := by
    funext e
    have h3 : oneStepRow y η 4 e 3 = H (e 3) := initial_forward_row y η (by norm_num) e
    rw [initial_rows y η e 1 (by norm_num), h3]
  rw [he]
  rw [pair_integral (k := 4) 1 3 (by decide) (fun w => w.1 * Real.tanh (H w.2))
    (measurable_fst.mul (continuous_tanh.measurable.comp (continuous_H.measurable.comp measurable_snd)))]
  change (∫ w : ℝ × ℝ, w.1 * Real.tanh (H w.2) ∂(γ.prod γ)) = 0
  rw [integral_prod_mul (fun x : ℝ => x) (fun z => Real.tanh (H z))]
  simp

private lemma backward_input_row (y η : ℝ) (e : Fin 6 → ℝ) :
    inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (oneStepParameters y η 6)
      6 6 (oneStepRow y η 6 e) = -y * e 1 * d (H (e 3)) := by
  simp only [inpM, le_refl, dite_true, one_mul, transpose_input]
  change (GenX.pg (oneStepParameters y η 6) 4 4 4 - y) *
    oneStepRow y η 6 e 1 * d (oneStepRow y η 6 e 3) = _
  have h3 : oneStepRow y η 6 e 3 = H (e 3) := initial_forward_row y η (by norm_num) e
  rw [initial_output_zero y η (m := 6) (by norm_num), initial_rows y η e 1 (by norm_num), h3, zero_sub]

/-- Instruction six has backward input variance y squared times beta. -/
theorem backward_variance (y η : ℝ) :
    GenX.gramG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      6 (oneStepParameters y η 6) 6 6 = y ^ 2 * beta := by
  unfold GenX.gramG
  simp only [backward_input_row]
  have he : (fun e : Fin 6 → ℝ => (-y * e 1 * d (H (e 3))) * (-y * e 1 * d (H (e 3)))) =
      fun e => y ^ 2 * ((e 1) ^ 2 * d (H (e 3)) ^ 2) := by
    funext e
    ring
  rw [he, integral_const_mul,
    pair_integral (k := 6) 1 3 (by decide) (fun w => w.1 ^ 2 * d (H w.2) ^ 2)
      ((measurable_fst.pow_const 2).mul ((continuous_d.measurable.comp
        (continuous_H.measurable.comp measurable_snd)).pow_const 2))]
  change y ^ 2 * (∫ w : ℝ × ℝ, w.1 ^ 2 * d (H w.2) ^ 2 ∂(γ.prod γ)) = _
  rw [integral_prod_mul (fun x : ℝ => x ^ 2) (fun z => d (H z) ^ 2), gaussian_sq, one_mul]
  rfl

private lemma backward_same (s : Fin 6) : cls (tMat 1) (tTr 1) s ≠ cls (tMat 1) (tTr 1) 6 := by
  fin_cases s <;> decide

/-- The transpose input has zero covariance with the first forward innovation. -/
lemma backward_correction_zero (y η : ℝ) :
    GenX.pg (oneStepParameters y η 7) 2 6 3 = 0 := by
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 2 (by norm_num)]
  have hc : cls (tMat 1) (tTr 1) 3 = oppClass (tMat 1) (tTr 1) 6 := by decide
  change (if cls (tMat 1) (tTr 1) 3 = oppClass (tMat 1) (tTr 1) 6 then _ else 0) = _
  rw [ite_eq_left hc]
  simp only [backward_same, ite_false, Finset.sum_const_zero, sub_zero]
  simp only [Identification.answer_star, backward_input_row]
  have he : (fun e : Fin 6 → ℝ => eg e 3 * (-y * e 1 * d (H (e 3)))) =
      fun e => -y * (e 1 * (e 3 * d (H (e 3)))) := by
    funext e
    change e 3 * (-y * e 1 * d (H (e 3))) = -y * (e 1 * (e 3 * d (H (e 3))))
    ring
  rw [he, integral_const_mul,
    pair_integral (k := 6) 1 3 (by decide) (fun w => w.1 * (w.2 * d (H w.2)))
      (measurable_fst.mul (measurable_snd.mul
        (continuous_d.measurable.comp (continuous_H.measurable.comp measurable_snd))))]
  change -y * (∫ w : ℝ × ℝ, w.1 * (w.2 * d (H w.2)) ∂(γ.prod γ)) = 0
  rw [integral_prod_mul (fun x : ℝ => x) (fun z => z * d (H z))]
  simp

private lemma backward_pivot (y η : ℝ) :
    GenX.pg (oneStepParameters y η 7) 0 6 6 = Real.sqrt (y ^ 2 * beta) := by
  rw [Identification.pivot_first (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) (by norm_num)]
  · rw [backward_variance]
  · intro s hs
    exact backward_same ⟨s, hs⟩

/-- Instruction six is a fresh Gaussian with the backward variance, including at y equal to zero. -/
lemma backward_row (y η : ℝ) (e : Fin 7 → ℝ) :
    oneStepRow y η 7 e 6 = Real.sqrt (y ^ 2 * beta) * e 6 := by
  change GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    7 (oneStepParameters y η 7) e (Fin.last 6) 0 = _
  rw [Identification.state_last]
  change GenX.newG (tMat 1) (tTr 1) (oneStepParameters y η 7)
    (GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      6 (oneStepParameters y η 6) (Fin.init e)) (eg e) = _
  simp only [GenX.newG, backward_same, ite_false, Finset.sum_const_zero, zero_add,
    Identification.answer_star]
  have hop : ∀ s : Fin 6, cls (tMat 1) (tTr 1) s = oppClass (tMat 1) (tTr 1) 6 ↔ s = 3 := by
    intro s
    fin_cases s <;> decide
  simp only [hop, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  norm_num only [Fin.coe_ofNat_eq_mod]
  rw [backward_correction_zero, zero_mul, add_zero]
  rw [backward_pivot]
  simp [eg]

private lemma dummy_input (y η : ℝ) (k : ℕ) (hk : k < 12)
    (h3 : k ≠ 3) (h6 : k ≠ 6) (h8 : k ≠ 8) (m u : Fin k → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 k m u = 1 := by
  interval_cases k <;> norm_num [tPhi, posOf, stepOf, bsz] at *

private lemma dummy_matrix (k : ℕ) (hk : k < 12) (h3 : k ≠ 3) (h6 : k ≠ 6) (h8 : k ≠ 8) :
    ∀ s < k, tMat 1 s ≠ tMat 1 k := by
  intro s hs
  interval_cases k <;> interval_cases s <;> norm_num [tMat, isW, posOf, stepOf, bsz, tK] at *

/-- Every placeholder instruction has its own independent standard Gaussian row. -/
lemma placeholder_rows (y η : ℝ) {m : ℕ} (e : Fin m → ℝ) (k : Fin m) (hk : (k : ℕ) < 12)
    (h3 : (k : ℕ) ≠ 3) (h6 : (k : ℕ) ≠ 6) (h8 : (k : ℕ) ≠ 8) :
    oneStepRow y η m e k = e k := by
  have hp : GenX.pg (oneStepParameters y η m) 0 k k = 1 := by
    rw [Identification.pivot_first (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) k.isLt]
    · simp only [GenX.gramG, inpM, le_refl, dite_true, one_mul, dummy_input y η k hk h3 h6 h8]
      simp
    · intro s hs h
      have hm : tMat 1 s = tMat 1 k := by
        simp only [cls, Fin.mk.injEq] at h
        split_ifs at h <;> apply Fin.ext <;> omega
      exact dummy_matrix k hk h3 h6 h8 s hs hm
  unfold oneStepRow
  rw [Identification.row_first_use (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (dummy_matrix k hk h3 h6 h8) m k.isLt, hp, one_mul]

/-- The backward row retains its closed form at every later stage. -/
lemma backward_row_stage (y η : ℝ) {m : ℕ} (hm : 6 < m) (e : Fin m → ℝ) :
    oneStepRow y η m e ⟨6, hm⟩ = Real.sqrt (y ^ 2 * beta) * e ⟨6, hm⟩ := by
  have hs := Identification.state_stage (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
    (K := 12) (show 7 ≤ m by omega) e (6 : Fin 7) 0
  change oneStepRow y η m e ⟨6, hm⟩ =
    oneStepRow y η 7 (fun i => e (Fin.castLE (show 7 ≤ m by omega) i)) 6 at hs
  rw [hs, backward_row]
  rfl

private lemma backward_inverse (y η : ℝ) :
    GenX.pg (oneStepParameters y η 7) 3 6 6 = (Real.sqrt (y ^ 2 * beta))⁻¹ := by
  have hu : usedLater (tMat 1) 12 6 := by
    refine ⟨8, ?_, ?_⟩
    · norm_num
    · decide
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 3 le_rfl]
  change (if (6 : ℕ) = 6 ∧ usedLater (tMat 1) 12 6 then _ else 0) = _
  rw [ite_eq_left ⟨rfl, hu⟩]
  have hp := backward_pivot y η
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 0 le_rfl] at hp
  exact congrArg Inv.inv hp

/-- The normalized transpose direction is totalized at a zero backward pivot. -/
lemma backward_direction (y η : ℝ) (e : Fin 7 → ℝ) :
    GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      7 (oneStepParameters y η 7) e 6 1 =
      (Real.sqrt (y ^ 2 * beta))⁻¹ * (-y * e 1 * d (H (e 3))) := by
  change GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    7 (oneStepParameters y η 7) e (Fin.last 6) 1 = _
  rw [Identification.state_last]
  change GenX.newD (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    (oneStepParameters y η 7)
    (GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      6 (oneStepParameters y η 6) (Fin.init e)) = _
  simp only [GenX.newD, backward_same, ite_false, Finset.sum_const_zero, sub_zero]
  rw [backward_inverse]
  change _ * inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    (oneStepParameters y η 7) 6 6 (oneStepRow y η 6 (Fin.init e)) = _
  have hi : inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      (oneStepParameters y η 7) 6 6 (oneStepRow y η 6 (Fin.init e)) =
      -y * e 1 * d (H (e 3)) := by
    simp only [inpM, le_refl, dite_true, one_mul, transpose_input]
    have h3 : oneStepRow y η 6 (Fin.init e) 3 = H (e 3) :=
      initial_forward_row y η (by norm_num) (Fin.init e)
    change (GenX.pg (oneStepParameters y η 7) 4 4 4 - y) *
      oneStepRow y η 6 (Fin.init e) 1 * d (oneStepRow y η 6 (Fin.init e) 3) = _
    rw [initial_output_zero y η (m := 7) (by norm_num), initial_rows y η (Fin.init e) 1 (by norm_num),
      h3, zero_sub]
    rfl
  rw [hi]

private lemma backward_scale (y : ℝ) : Real.sqrt (y ^ 2 * beta) = |y| * Real.sqrt beta := by
  rw [Real.sqrt_mul (sq_nonneg y), Real.sqrt_sq_eq_abs]

private lemma even_absolute_step (f : ℝ → ℝ) (hf : ∀ s, f (-s) = f s) (y η : ℝ) :
    f (-η * |y|) = f (η * y) := by
  rcases le_total 0 y with hy | hy
  · rw [abs_of_nonneg hy, show -η * y = -(η * y) by ring, hf]
  · rw [abs_of_nonpos hy, show -η * -y = η * y by ring]

private lemma updated_query_row (y η : ℝ) (e : Fin 8 → ℝ) :
    inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (oneStepParameters y η 8)
      8 8 (oneStepRow y η 8 e) = X (-η * |y|) (e 0, e 6) := by
  simp only [inpM, le_refl, dite_true, one_mul, updated_forward_input]
  have h6 : oneStepRow y η 8 e 6 = Real.sqrt (y ^ 2 * beta) * e 6 :=
    backward_row_stage y η (by norm_num) e
  change Real.tanh (oneStepRow y η 8 e 0 - η * oneStepRow y η 8 e 6 *
    d (oneStepRow y η 8 e 0)) = _
  rw [initial_rows y η e 0 (by norm_num), h6, backward_scale]
  congr 1
  dsimp only [u]
  ring

private lemma overlap_input (y η : ℝ) (m u : Fin 7 → ℝ) :
    tPsi Real.tanh d (fun f => f - y) η 1 7 m u =
      Real.tanh (u 0) * Real.tanh (u 0 - η * u 6 * d (u 0)) := by
  change Real.tanh (h1F Real.tanh d η 1 (eg u) (eg m) 0) *
    Real.tanh (h1F Real.tanh d η 1 (eg u) (eg m) 1) = _
  rw [h1F, h1F, h1F]
  simp [bIdx, bsz, eg]

/-- The stored first-layer overlap equals the covariance in the paper's signed-step law. -/
theorem forward_covariance (y η : ℝ) {m : ℕ} (hm : 7 < m) :
    GenX.pg (oneStepParameters y η m) 4 7 7 = C (η * y) := by
  rw [Identification.parameter_stage (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
    (show 8 ≤ m by omega) 4 (by norm_num) (by norm_num),
    Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 4 le_rfl]
  change (∫ e, tPsi Real.tanh d (fun f => f - y) η 1 7 _ (oneStepRow y η 7 e) ∂stdPi 7) = _
  simp only [overlap_input]
  have he : (fun e : Fin 7 → ℝ => Real.tanh (oneStepRow y η 7 e 0) *
      Real.tanh (oneStepRow y η 7 e 0 - η * oneStepRow y η 7 e 6 * d (oneStepRow y η 7 e 0))) =
      fun e => Real.tanh (e 0) * X (-η * |y|) (e 0, e 6) := by
    funext e
    rw [initial_rows y η e 0 (by norm_num), backward_row, backward_scale]
    congr 1
    congr 1
    dsimp only [u]
    ring
  rw [he, pair_integral (k := 7) 0 6 (by decide)
    (fun w => Real.tanh w.1 * X (-η * |y|) w)
    ((continuous_tanh.measurable.comp measurable_fst).mul (continuous_X _).measurable)]
  exact even_absolute_step C C_even y η

/-- The second forward input has the paper's variance and covariance with the original input. -/
theorem updated_forward_gram (y η : ℝ) :
    GenX.gramG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      8 (oneStepParameters y η 8) 8 8 = Q (η * y) ∧
    GenX.gramG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      8 (oneStepParameters y η 8) 8 3 = C (η * y) := by
  have h3 : ∀ e : Fin 8 → ℝ,
      inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (oneStepParameters y η 8)
        8 3 (oneStepRow y η 8 e) = Real.tanh (e 0) := by
    intro e
    simp only [inpM, show 3 ≤ 8 by norm_num, dite_true, one_mul, forward_input]
    change Real.tanh (oneStepRow y η 8 e 0) = _
    rw [initial_rows y η e 0 (by norm_num)]
  constructor
  · unfold GenX.gramG
    simp only [updated_query_row, ← sq]
    rw [pair_integral (k := 8) 0 6 (by decide) (fun w => X (-η * |y|) w ^ 2)
      ((continuous_X _).measurable.pow_const 2)]
    exact even_absolute_step Q Q_even y η
  · unfold GenX.gramG
    simp only [updated_query_row, h3]
    rw [pair_integral (k := 8) 0 6 (by decide) (fun w => X (-η * |y|) w * Real.tanh w.1)
      ((continuous_X _).measurable.mul (continuous_tanh.measurable.comp measurable_fst))]
    simp_rw [mul_comm (X (-η * |y|) _) (Real.tanh _)]
    exact even_absolute_step C C_even y η

private lemma forward_same (s : Fin 3) : cls (tMat 1) (tTr 1) s ≠ cls (tMat 1) (tTr 1) 3 := by
  fin_cases s <;> decide

private lemma forward_inverse (y η : ℝ) :
    GenX.pg (oneStepParameters y η 4) 3 3 3 = (Real.sqrt q)⁻¹ := by
  have hu : usedLater (tMat 1) 12 3 := by
    refine ⟨6, ?_, ?_⟩
    · norm_num
    · decide
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 3 le_rfl]
  change (if (3 : ℕ) = 3 ∧ usedLater (tMat 1) 12 3 then _ else 0) = _
  rw [ite_eq_left ⟨rfl, hu⟩]
  have hp := forward_pivot y η (m := 4) (by norm_num)
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 0 le_rfl] at hp
  exact congrArg Inv.inv hp

private lemma forward_direction_base (y η : ℝ) (e : Fin 4 → ℝ) :
    GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      4 (oneStepParameters y η 4) e 3 1 = (Real.sqrt q)⁻¹ * Real.tanh (e 0) := by
  change GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    4 (oneStepParameters y η 4) e (Fin.last 3) 1 = _
  rw [Identification.state_last]
  change GenX.newD (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    (oneStepParameters y η 4)
    (GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      3 (oneStepParameters y η 3) (Fin.init e)) = _
  simp only [GenX.newD, forward_same, ite_false, Finset.sum_const_zero, sub_zero]
  rw [forward_inverse]
  simp only [inpM, le_refl, dite_true, one_mul, forward_input]
  change _ * Real.tanh (oneStepRow y η 3 (Fin.init e) 0) = _
  rw [initial_rows y η (Fin.init e) 0 (by norm_num)]
  rfl

private lemma forward_direction_stage (y η : ℝ) {m : ℕ} (hm : 3 < m) (e : Fin m → ℝ) :
    GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      m (oneStepParameters y η m) e ⟨3, hm⟩ 1 = (Real.sqrt q)⁻¹ * Real.tanh (e ⟨0, by omega⟩) := by
  have hs := Identification.state_stage (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
    (K := 12) (show 4 ≤ m by omega) e (3 : Fin 4) 1
  change GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    m (oneStepParameters y η m) e ⟨3, hm⟩ 1 = _ at hs
  rw [hs, forward_direction_base]
  rfl

/-- Gaussian integration by parts computes the column innovation covariance. -/
lemma column_stein (s : ℝ) :
    (∫ w : ℝ × ℝ, w.2 * X s w ∂columnLaw) = s * Real.sqrt beta * D s := by
  have hi : Integrable (fun w : ℝ × ℝ => w.2 * X s w) columnLaw :=
    (((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).comp_snd γ).mul_bdd
      (continuous_X s).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => (Real.abs_tanh_lt_one _).le)
  rw [integral_prod _ hi, D, integral_prod _ (integrable_D s), ← integral_const_mul]
  apply integral_congr_ae
  apply Filter.Eventually.of_forall
  intro z
  have he : ∀ v : ℝ, X s (z, v) = Real.tanh (z + (s * d z * Real.sqrt beta) * v) := by
    intro v
    unfold X u
    congr 1
    ring
  simp_rw [he]
  rw [gaussian_stein_tanh]
  have hu : ∀ v : ℝ, u s (z, v) = z + (s * d z * Real.sqrt beta) * v := by
    intro v
    dsimp [u]
    ring
  simp_rw [hu]
  rw [integral_const_mul]
  ring

private lemma updated_same (s : Fin 8) :
    cls (tMat 1) (tTr 1) s = cls (tMat 1) (tTr 1) 8 ↔ s = 3 := by
  fin_cases s <;> decide

/-- Instruction eight's transpose coefficient is the negative Stein covariance of its input. -/
theorem updated_transpose_coefficient (y η : ℝ) :
    GenX.pg (oneStepParameters y η 9) 2 8 6 =
      -η * Real.sqrt (y ^ 2 * beta) * D (η * y) := by
  have hzero : (∫ e : Fin 8 → ℝ, eg e 6 *
      sg (GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
        8 (oneStepParameters y η 8) e) 1 3 ∂stdPi 8) = 0 := by
    have he : (fun e : Fin 8 → ℝ => eg e 6 *
        sg (GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
          8 (oneStepParameters y η 8) e) 1 3) =
        fun e => (Real.sqrt q)⁻¹ * (e 6 * Real.tanh (e 0)) := by
      funext e
      have hd : GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
          8 (oneStepParameters y η 8) e 3 1 = (Real.sqrt q)⁻¹ * Real.tanh (e 0) :=
        forward_direction_stage y η (by norm_num) e
      change e 6 * GenX.stG (tMat 1) (tTr 1) (fun _ => 1)
        (tPhi Real.tanh d (fun f => f - y) η 1) 8 (oneStepParameters y η 8) e 3 1 = _
      rw [hd]
      ring
    rw [he, integral_const_mul,
      pair_integral (k := 8) 6 0 (by decide) (fun w => w.1 * Real.tanh w.2)
        (measurable_fst.mul (continuous_tanh.measurable.comp measurable_snd))]
    change _ * (∫ w : ℝ × ℝ, w.1 * Real.tanh w.2 ∂(γ.prod γ)) = 0
    rw [integral_prod_mul (fun x : ℝ => x) Real.tanh]
    simp
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 2 (by norm_num)]
  let S := GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    8 (oneStepParameters y η 8)
  change (∫ e : Fin 8 → ℝ, GenX.aRow (tMat 1) (tTr 1) (oneStepParameters y η 8) (S e) (eg e) 6 *
      inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (oneStepParameters y η 8)
        8 8 (oneStepRow y η 8 e) ∂stdPi 8) -
    (∑ u : Fin 8, if cls (tMat 1) (tTr 1) u = cls (tMat 1) (tTr 1) 8 then
      cholRec (cls (tMat 1) (tTr 1))
        (GenX.gramG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
          8 (oneStepParameters y η 8)) 8 u *
        ∫ e : Fin 8 → ℝ, GenX.aRow (tMat 1) (tTr 1) (oneStepParameters y η 8) (S e) (eg e) 6 *
          sg (S e) 1 u ∂stdPi 8 else 0) = _
  simp only [updated_same, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  norm_num only [Fin.coe_ofNat_eq_mod]
  simp only [Identification.answer_star, S, hzero, mul_zero, sub_zero, updated_query_row]
  have he : (fun e : Fin 8 → ℝ => eg e 6 * X (-η * |y|) (e 0, e 6)) =
      fun e => (e 0, e 6).2 * X (-η * |y|) (e 0, e 6) := by
    funext e
    rfl
  change (∫ e : Fin 8 → ℝ, eg e 6 * X (-η * |y|) (e 0, e 6) ∂stdPi 8) = _
  rw [he, pair_integral (k := 8) 0 6 (by decide) (fun w => w.2 * X (-η * |y|) w)
    (measurable_snd.mul (continuous_X _).measurable), column_stein,
    even_absolute_step D D_even, backward_scale]
  ring
private lemma beta_positive : 0 < beta := by
  have hd : ∀ z : ℝ, 0 < d (H z) := by
    intro z
    have h := Real.abs_tanh_lt_one (H z)
    have h0 := abs_nonneg (Real.tanh (H z))
    unfold d
    nlinarith [sq_abs (Real.tanh (H z))]
  have hs : Function.support (fun z : ℝ => d (H z) ^ 2) = Set.univ := by
    ext z
    simp only [Function.mem_support, Set.mem_univ, iff_true]
    exact pow_ne_zero 2 (hd z).ne'
  change 0 < ∫ z, d (H z) ^ 2 ∂γ
  rw [integral_pos_iff_support_of_nonneg (fun z => sq_nonneg _) (integrable_d_sq continuous_H.measurable), hs]
  simp

private lemma backward_direction_eight (y η : ℝ) (e : Fin 8 → ℝ) :
    GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      8 (oneStepParameters y η 8) e 6 1 =
      (Real.sqrt (y ^ 2 * beta))⁻¹ * (-y * e 1 * d (H (e 3))) := by
  have hs := Identification.state_stage (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
    (K := 12) (show 7 ≤ 8 by norm_num) e (6 : Fin 7) 1
  change GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    8 (oneStepParameters y η 8) e 6 1 = _ at hs
  rw [hs, backward_direction]
  rfl

/-- The normalized instruction-six direction yields exactly the paper's transpose correction. -/
theorem updated_transpose_correction (y η : ℝ) (e : Fin 8 → ℝ) :
    GenX.pg (oneStepParameters y η 9) 2 8 6 *
      GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
        8 (oneStepParameters y η 8) e 6 1 = η * y * D (η * y) * e 1 * d (H (e 3)) := by
  rw [updated_transpose_coefficient, backward_direction_eight]
  by_cases hy : y = 0
  · subst y
    simp
  · have hb : Real.sqrt (y ^ 2 * beta) ≠ 0 :=
      (Real.sqrt_pos.mpr (mul_pos (sq_pos_of_ne_zero hy) beta_positive)).ne'
    field_simp

private lemma updated_original_variance (y η : ℝ) :
    GenX.gramG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
      8 (oneStepParameters y η 8) 3 3 = q := by
  unfold GenX.gramG
  have he : ∀ e : Fin 8 → ℝ,
      inpM (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (oneStepParameters y η 8)
        8 3 (oneStepRow y η 8 e) = Real.tanh (e 0) := by
    intro e
    simp only [inpM, show 3 ≤ 8 by norm_num, dite_true, one_mul, forward_input]
    change Real.tanh (oneStepRow y η 8 e 0) = _
    rw [initial_rows y η e 0 (by norm_num)]
  simp only [he, ← sq]
  exact coordinate_integral 0 _ (continuous_tanh.measurable.pow_const 2)

/-- The second forward use has the canonical two-dimensional Cholesky coefficients. -/
theorem updated_forward_cholesky (y η : ℝ) :
    GenX.pg (oneStepParameters y η 9) 0 8 3 = C (η * y) / Real.sqrt q ∧
    GenX.pg (oneStepParameters y η 9) 0 8 8 = Real.sqrt (Q (η * y) - C (η * y) ^ 2 / q) := by
  let Γ := GenX.gramG (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) 8 (oneStepParameters y η 8)
  have hΓ33 : Γ 3 3 = q := updated_original_variance y η
  have hΓ83 : Γ 8 3 = C (η * y) := (updated_forward_gram y η).2
  have hΓ88 : Γ 8 8 = Q (η * y) := (updated_forward_gram y η).1
  have hc : cls (tMat 1) (tTr 1) 3 = cls (tMat 1) (tTr 1) 8 := by decide
  have hp : cholRec (cls (tMat 1) (tTr 1)) Γ 3 3 = Real.sqrt q := by
    rw [cholRec_diag]
    simp only [forward_same, ite_false, Finset.sum_const_zero, sub_zero]
    rw [hΓ33]
  have h83 : cholRec (cls (tMat 1) (tTr 1)) Γ 8 3 = C (η * y) / Real.sqrt q := by
    rw [cholRec_lt_same _ _ (by norm_num) hc]
    have hne : ∀ s : Fin 3, cls (tMat 1) (tTr 1) s ≠ cls (tMat 1) (tTr 1) 8 := by
      intro s h
      exact forward_same s (h.trans hc.symm)
    simp only [hne, ite_false, Finset.sum_const_zero, sub_zero, hp]
    rw [hΓ83]
  constructor
  · rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 0 (by norm_num)]
    exact h83
  · rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 0 le_rfl]
    change cholRec (cls (tMat 1) (tTr 1)) Γ 8 8 = _
    rw [cholRec_diag]
    simp only [updated_same, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    norm_num only [Fin.coe_ofNat_eq_mod]
    rw [h83, hΓ88, div_pow, Real.sq_sqrt q_pos.le]

private lemma forward_revelation (y η : ℝ) {m : ℕ} (S : Fin m → Fin 2 → ℝ) (e : ℕ → ℝ) :
    GenX.gamRow (tMat 1) (tTr 1) (oneStepParameters y η 9) S e 3 = e 3 := by
  have ho : ∀ s : Fin 3, cls (tMat 1) (tTr 1) s ≠ oppClass (tMat 1) (tTr 1) 3 := by
    intro s
    fin_cases s <;> decide
  simp only [GenX.gamRow, Identification.answer_star, ho, ite_false, Finset.sum_const_zero, add_zero]
  rw [Identification.parameter_stage (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
    (show 4 ≤ 9 by norm_num) 3 (by norm_num) (by norm_num), forward_inverse,
    forward_pivot y η (m := 9) (by norm_num)]
  exact inv_mul_cancel_left₀ (Real.sqrt_pos.mpr q_pos).ne' _

/-- Instruction eight has the paper's Gaussian part and exactly its transpose correction. -/
lemma updated_forward_row (y η : ℝ) (e : Fin 9 → ℝ) :
    oneStepRow y η 9 e 8 = G (η * y) (e 3, e 8) + η * y * D (η * y) * e 1 * d (H (e 3)) := by
  change GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    9 (oneStepParameters y η 9) e (Fin.last 8) 0 = _
  rw [Identification.state_last]
  let S := GenX.stG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
    8 (oneStepParameters y η 8) (Fin.init e)
  change GenX.newG (tMat 1) (tTr 1) (oneStepParameters y η 9) S (eg e) = _
  have ho : ∀ s : Fin 8, cls (tMat 1) (tTr 1) s = oppClass (tMat 1) (tTr 1) 8 ↔ s = 6 := by
    intro s
    fin_cases s <;> decide
  simp only [GenX.newG, updated_same, ho, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    Identification.answer_star]
  norm_num only [Fin.coe_ofNat_eq_mod]
  have hc : GenX.pg (oneStepParameters y η 9) 2 8 6 * sg S 1 6 =
      η * y * D (η * y) * e 1 * d (H (e 3)) := updated_transpose_correction y η (Fin.init e)
  rw [forward_revelation, (updated_forward_cholesky y η).1, (updated_forward_cholesky y η).2, hc]
  change C (η * y) / Real.sqrt q * e 3 +
    Real.sqrt (Q (η * y) - C (η * y) ^ 2 / q) * e 8 + _ = _
  have hq : Real.sqrt q ≠ 0 := (Real.sqrt_pos.mpr q_pos).ne'
  have hdiv : C (η * y) / Real.sqrt q = C (η * y) / q * Real.sqrt q := by
    apply (div_eq_iff hq).mpr
    calc
      C (η * y) = C (η * y) / q * q := (div_mul_cancel₀ _ q_pos.ne').symm
      _ = C (η * y) / q * (Real.sqrt q ^ 2) :=
        congrArg (fun a => C (η * y) / q * a) (Real.sq_sqrt q_pos.le).symm
      _ = (C (η * y) / q * Real.sqrt q) * Real.sqrt q := by ring
  unfold G H
  rw [hdiv]
  ring
private lemma triple_integral (f : (ℝ × ℝ) × ℝ → ℝ) (hf : Measurable f) :
    (∫ e : Fin 9 → ℝ, f ((e 3, e 8), e 1) ∂stdPi 9) = ∫ w, f w ∂rowLaw := by
  let pick : Fin 3 → Fin 9 := ![3, 8, 1]
  have hinj : Function.Injective pick := by
    intro i j h
    fin_cases i <;> fin_cases j <;> norm_num [pick] at *
  have hind : iIndepFun (fun i (e : Fin 9 → ℝ) => e i) (stdPi 9) :=
    iIndepFun_pi (X := fun _ (x : ℝ) => x) (fun _ => aemeasurable_id)
  have hselect : MeasurePreserving (fun e : Fin 9 → ℝ => fun i : Fin 3 => e (pick i))
      (stdPi 9) (stdPi 3) := by
    refine ⟨measurable_pi_iff.mpr (fun i => measurable_pi_apply _), ?_⟩
    rw [(iIndepFun_iff_map_fun_eq_pi_map
      (fun i : Fin 3 => (measurable_pi_apply (pick i)).aemeasurable)).mp (hind.precomp hinj)]
    change Measure.pi (fun i : Fin 3 => (stdPi 9).map (fun e => e (pick i))) = _
    congr 1
    funext i
    exact map_coord (pick i)
  have hsplit := (Measure.measurePreserving_swap (μ := γ) (ν := stdPi 2)).comp
    (measurePreserving_piFinSuccAbove (fun _ : Fin 3 => γ) (Fin.last 2))
  have hprod := ((measurePreserving_piFinTwo (fun _ : Fin 2 => γ)).prod
    (MeasurePreserving.id γ)).comp hsplit
  have ht := hprod.comp hselect
  change MeasurePreserving (fun e : Fin 9 → ℝ => ((e 3, e 8), e 1)) (stdPi 9) rowLaw at ht
  rw [← ht.map_eq]
  exact (integral_map ht.measurable.aemeasurable hf.aestronglyMeasurable).symm

/-- The literal program's output is the closed one-step Gaussian law. -/
theorem programOutput_eq_F (y η : ℝ) : programOutput y η = F (η * y) := by
  let f : (ℝ × ℝ) × ℝ → ℝ := fun w =>
    (w.2 + η * y * Real.tanh (H w.1.1)) * Real.tanh (Hplus (η * y) w)
  have hf : Measurable f :=
    ((measurable_snd.add (measurable_const.mul
      (continuous_tanh.measurable.comp (continuous_H.measurable.comp
        (measurable_fst.comp measurable_fst))))).mul
      (continuous_tanh.measurable.comp (continuous_Hplus (η * y)).measurable))
  change (∫ e, tPsi Real.tanh d (fun f => f - y) η 1 9
    (fun c : Fin 9 => GenX.pg (oneStepParameters y η 9) 4 c c) (oneStepRow y η 9 e) ∂stdPi 9) = _
  have he : ∀ e : Fin 9 → ℝ, tPsi Real.tanh d (fun f => f - y) η 1 9
      (fun c : Fin 9 => GenX.pg (oneStepParameters y η 9) 4 c c) (oneStepRow y η 9 e) =
      f ((e 3, e 8), e 1) := by
    intro e
    rw [updated_output_moment]
    change (oneStepRow y η 9 e 1 - η * (GenX.pg (oneStepParameters y η 9) 4 4 4 - y) *
      Real.tanh (oneStepRow y η 9 e 3)) *
      Real.tanh (oneStepRow y η 9 e 8 - η * GenX.pg (oneStepParameters y η 9) 4 7 7 *
        ((GenX.pg (oneStepParameters y η 9) 4 4 4 - y) *
          oneStepRow y η 9 e 1 * d (oneStepRow y η 9 e 3))) = _
    have h3 : oneStepRow y η 9 e 3 = H (e 3) := initial_forward_row y η (by norm_num) e
    rw [initial_rows y η e 1 (by norm_num), h3, initial_output_zero y η (m := 9) (by norm_num),
      forward_covariance y η (m := 9) (by norm_num), updated_forward_row]
    dsimp only [f, Hplus, J]
    congr 1
    · ring
    · congr 1
      ring
  simp_rw [he]
  exact triple_integral f hf

/-- All twelve instruction rows of the one-step program are explicit on its Gaussian coordinates. -/
theorem one_step_limit_rows (y η : ℝ) (e : Fin 12 → ℝ) :
    oneStepRow y η 12 e = fun k =>
      if k = 3 then H (e 3)
      else if k = 6 then Real.sqrt (y ^ 2 * beta) * e 6
      else if k = 8 then G (η * y) (e 3, e 8) + η * y * D (η * y) * e 1 * d (H (e 3))
      else e k := by
  have hrow3 : oneStepRow y η 12 e 3 = H (e 3) := initial_forward_row y η (by norm_num) e
  have hrow6 : oneStepRow y η 12 e 6 = Real.sqrt (y ^ 2 * beta) * e 6 :=
    backward_row_stage y η (by norm_num) e
  have hrow8 : oneStepRow y η 12 e 8 =
      G (η * y) (e 3, e 8) + η * y * D (η * y) * e 1 * d (H (e 3)) := by
    have hs := Identification.state_stage (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
      (K := 12) (show 9 ≤ 12 by norm_num) e (8 : Fin 9) 0
    change oneStepRow y η 12 e 8 =
      oneStepRow y η 9 (fun i => e (Fin.castLE (show 9 ≤ 12 by norm_num) i)) 8 at hs
    rw [hs, updated_forward_row]
    rfl
  funext k
  by_cases h3 : k = 3
  · subst k
    simpa using hrow3
  · simp only [h3, ite_false]
    by_cases h6 : k = 6
    · subst k
      simpa using hrow6
    · simp only [h6, ite_false]
      by_cases h8 : k = 8
      · subst k
        simpa using hrow8
      · simp only [h8, ite_false]
        apply placeholder_rows y η e k k.isLt
        · intro h
          exact h3 (Fin.ext h)
        · intro h
          exact h6 (Fin.ext h)
        · intro h
          exact h8 (Fin.ext h)

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.initial_output_zero
#print axioms TensorEngine.LearningRateTransfer.Instance.backward_variance
#print axioms TensorEngine.LearningRateTransfer.Instance.forward_covariance
#print axioms TensorEngine.LearningRateTransfer.Instance.updated_forward_gram
#print axioms TensorEngine.LearningRateTransfer.Instance.updated_forward_cholesky
#print axioms TensorEngine.LearningRateTransfer.Instance.updated_transpose_coefficient
#print axioms TensorEngine.LearningRateTransfer.Instance.updated_transpose_correction
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_limit_rows
#print axioms TensorEngine.LearningRateTransfer.Instance.programOutput_eq_F
