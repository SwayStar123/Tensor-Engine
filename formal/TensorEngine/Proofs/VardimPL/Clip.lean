/- P71 Lemma 5 (p7c (5.2)-(5.3), (5.8)): the `K`-clipped program, every argument clipped (moment reads included),
   is jointly `ℓ¹`-Lipschitz with constant `L (1 + 2K)^p`; the clipping defect of a pseudo-Lipschitz map is
   `O(K^{-β})` in the argument's size; executions are continuous in the seed. -/
import TensorEngine.Proofs.VardimPL.Energy

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip abs_clip_le_abs clip_lipschitz clip_of_abs_le clip_zero abs_sub_clip_le norm_clip_le)

/-! ### Clipped pseudo-Lipschitz maps -/

section Maps

variable {m : ℕ} {f : (Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- A pseudo-Lipschitz function of the clipped argument is `ℓ¹`-Lipschitz with constant `|L| (1 + 2K)^p`. -/
theorem Limits.PseudoLipschitz.clip_l1 (hf : Limits.PseudoLipschitz f L p) {K : ℝ} (hK : 0 ≤ K)
    (u v : Fin m → ℝ) :
    |f (fun j => clip K (u j)) - f (fun j => clip K (v j))| ≤ |L| * (1 + 2 * K) ^ p * ∑ j, |u j - v j| := by
  have hn : (1 + ‖fun j => clip K (u j)‖ + ‖fun j => clip K (v j)‖) ^ p ≤ (1 + 2 * K) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith [norm_clip_le hK u, norm_clip_le hK v]) p
  have hs : ‖(fun j => clip K (u j)) - fun j => clip K (v j)‖ ≤ ∑ j, |u j - v j| :=
    (Limits.pi_norm_le_sum_abs _).trans (sum_le_sum fun j _ => clip_lipschitz K _ _)
  refine (hf.abs_const _ _).trans ?_
  gcongr

/-- p7c (5.8): the clipping defect is `O(K^{-β})` in the argument's size, and zero when `‖u‖ ≤ K`. -/
theorem Limits.PseudoLipschitz.clip_defect_le (hf : Limits.PseudoLipschitz f L p) (hL : 0 ≤ L) {K : ℝ}
    (hK : 1 ≤ K) (β : ℕ) (u : Fin m → ℝ) :
    |f u - f (fun j => clip K (u j))| ≤ L * 3 ^ p * (1 + ∑ j, |u j|) ^ (p + 1 + β) / K ^ β := by
  set s := ∑ j, |u j|
  have hs : 0 ≤ s := sum_nonneg fun j _ => abs_nonneg _
  by_cases hu : ‖u‖ ≤ K
  · have he : (fun j => clip K (u j)) = u :=
      funext fun j => clip_of_abs_le (by simpa [Real.norm_eq_abs] using (norm_le_pi_norm u j).trans hu)
    rw [he, sub_self, abs_zero]
    positivity
  · rw [not_le] at hu
    have hus : ‖u‖ ≤ s := Limits.pi_norm_le_sum_abs u
    have hcu : ‖fun j => clip K (u j)‖ ≤ ‖u‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact (abs_clip_le_abs (by linarith) (u j)).trans (by simpa using norm_le_pi_norm u j)
    have hd : ‖u - fun j => clip K (u j)‖ ≤ s :=
      (Limits.pi_norm_le_sum_abs _).trans (sum_le_sum fun j _ =>
        abs_sub_clip_le K (u j) (by linarith))
    have hn : (1 + ‖u‖ + ‖fun j => clip K (u j)‖) ^ p ≤ (3 * (1 + s)) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith) p
    have hKs : K ^ β ≤ (1 + s) ^ β := pow_le_pow_left₀ (by linarith) (by linarith) β
    calc
      _ ≤ L * (1 + ‖u‖ + ‖fun j => clip K (u j)‖) ^ p * ‖u - fun j => clip K (u j)‖ := hf _ _
      _ ≤ L * (3 * (1 + s)) ^ p * (1 + s) := by gcongr; linarith
      _ = L * 3 ^ p * (1 + s) ^ (p + 1 + β) / (1 + s) ^ β := by
        rw [pow_add _ (p + 1), mul_div_assoc, mul_div_cancel_right₀ _ (by positivity), mul_pow, pow_succ]
        ring
      _ ≤ _ := div_le_div_of_nonneg_left (by positivity) (by positivity) hKs

end Maps

section Joint

variable {a : ℕ} {F : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- A jointly pseudo-Lipschitz map of clipped (moments, row) is jointly `ℓ¹`-Lipschitz, constant `L (1 + 2K)^p`. -/
theorem jointClip_lip (hF : Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
    F (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) L p) (hL : 0 ≤ L) {K : ℝ} (hK : 0 ≤ K)
    (μ μ' u u' : Fin a → ℝ) :
    |F (fun b => clip K (μ b)) (fun j => clip K (u j)) - F (fun b => clip K (μ' b)) (fun j => clip K (u' j))| ≤
      L * (1 + 2 * K) ^ p * (∑ b, |μ b - μ' b| + ∑ j, |u j - u' j|) := by
  have h := Limits.PseudoLipschitz.clip_l1 hF hK (Fin.append μ u) (Fin.append μ' u')
  simp only [Fin.append_left, Fin.append_right, sum_abs_append_sub, abs_of_nonneg hL] at h
  exact h

/-- P71 (4.2): the joint clipping defect is `O(K^{-β})` in `1 + Σ|μ| + Σ|u|`. -/
theorem jointClip_defect_le (hF : Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
    F (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) L p) (hL : 0 ≤ L) {K : ℝ} (hK : 1 ≤ K)
    (β : ℕ) (μ u : Fin a → ℝ) :
    |F μ u - F (fun b => clip K (μ b)) (fun j => clip K (u j))| ≤
      L * 3 ^ p * (1 + (∑ b, |μ b| + ∑ j, |u j|)) ^ (p + 1 + β) / K ^ β := by
  have h := Limits.PseudoLipschitz.clip_defect_le hF hL hK β (Fin.append μ u)
  simp only [Fin.append_left, Fin.append_right, sum_abs_append] at h
  exact h

end Joint

/-! ### The clipped program (P71 (4.4)) -/

variable {C : Type} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

/-- p7c (5.3): a moment-free clipped program is `ℓ¹`-Lipschitz with constant `L (1 + 2K)^p`. -/
theorem PLProgram.clipped (P : PLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) :
    LipschitzProgram (S.clipped K) T (L * (1 + 2 * K) ^ p) where
  L_nonneg := mul_nonneg P.L_nonneg (by positivity)
  momentFree k hk μ μ' u := P.momentFree k hk _ _ _
  lipschitz k hk u v := by
    have e : ∀ w, S.φ k (fun b => clip K ((0 : Fin k → ℝ) b)) w = S.φ k 0 w := fun w => P.momentFree k hk _ 0 w
    simp only [Spec.clipped, e]
    rw [← abs_of_nonneg P.L_nonneg]
    exact Limits.PseudoLipschitz.clip_l1 (P.pl k hk) hK u v

/-- P71 (4.1): the clipped feedback program is jointly `ℓ¹`-Lipschitz with constant `L (1 + 2K)^p`. -/
theorem FeedbackPLProgram.clipped (P : FeedbackPLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) :
    FeedbackLipProgram (S.clipped K) T (L * (1 + 2 * K) ^ p) (L * (1 + 2 * K) ^ p) where
  L_nonneg := mul_nonneg P.L_nonneg (by positivity)
  Lm_nonneg := mul_nonneg P.L_nonneg (by positivity)
  input_lip k hk μ μ' u u' := (jointClip_lip (F := fun μ u => S.σ k * S.φ k μ u) (P.input_pl k hk) P.L_nonneg hK
    μ μ' u u').trans_eq (mul_add _ _ _)
  moment_lip b hb μ μ' u u' := jointClip_lip (P.moment_pl b hb) P.L_nonneg hK μ μ' u u'

/-- Clipping fixes the biases `f(0, 0)`. -/
theorem clipped_bias {K : ℝ} (hK : 0 ≤ K) (k : ℕ) :
    (S.clipped K).σ k * (S.clipped K).φ k 0 0 = S.σ k * S.φ k 0 0 ∧ (S.clipped K).ψ k 0 0 = S.ψ k 0 0 := by
  simp only [Spec.clipped, Pi.zero_apply, clip_zero hK]
  exact ⟨rfl, rfl⟩

/-- Degree-zero PL (sup-norm gap) is `ℓ¹`-Lipschitz with the same constant. -/
theorem PLProgram.toLipschitz (P : PLProgram S T L 0) : LipschitzProgram S T L :=
  ⟨P.L_nonneg, P.momentFree, fun k hk u v => by
    have := P.L_nonneg
    calc _ ≤ L * (1 + ‖u‖ + ‖v‖) ^ 0 * ‖u - v‖ := P.pl k hk u v
      _ ≤ L * ∑ j, |u j - v j| := by
        rw [pow_zero, mul_one]
        gcongr
        exact Limits.pi_norm_le_sum_abs (u - v)⟩

/-! ### Measurability -/

variable [DecidableEq C] (N : C → ℕ)

/-- Coordinates of a PL program's executed vectors are continuous in the seed. -/
theorem PLProgram.continuous_outVec (P : PLProgram S T L p) {k : ℕ} (hk : k < T)
    (i : Fin (N (S.outputClass k))) : Continuous (fun W => outVec S N W k i) :=
  (continuous_execute S N P.momentFree (fun k hk => (P.pl k hk).continuous) T le_rfl ⟨k, hk⟩ i).congr fun W =>
    (outVec_apply S W hk i).symm

section Continuity

variable (hφ : ∀ k < T, Continuous (fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2))
  (hψ : ∀ b < T, Continuous (fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2))
include hφ hψ

/-- With jointly continuous maps, the executed vectors are continuous in the seed. -/
theorem continuous_outVec_of {k : ℕ} (hk : k < T) (i : Fin (N (S.outputClass k))) :
    Continuous (fun W => outVec S N W k i) :=
  (continuous_execute_feedback S N hφ hψ T le_rfl ⟨k, hk⟩ i).congr fun W => (outVec_apply S W hk i).symm

/-- With jointly continuous maps, the scalar moments are continuous in the seed. -/
theorem continuous_outMoment_of {b : ℕ} (hb : b < T) : Continuous (fun W => outMoment S N W b) := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    have hh : ∀ i, Continuous fun W : WIdx S N → ℝ => history S (S.momentClass b) (execute S N W b) i :=
      fun i => continuous_pi fun t => by
        unfold history
        split_ifs
        · exact continuous_execute_feedback S N hφ hψ b hb.le t i
        · exact continuous_const
    refine ((continuous_finsetSum _ fun (i : Fin (N (S.momentClass b))) _ => (hψ b hb).comp
      ((continuous_pi fun a : Fin b => ih a a.isLt (a.isLt.trans hb)).prodMk (hh i))).div_const _).congr
        fun W => (outMoment_eq S N W b).symm

theorem measurable_empMoment_of {k : ℕ} (hk : k < T) (q : ℕ) : Measurable (fun W => empMoment S N W k q) :=
  ((continuous_finsetSum _ fun i _ => ((continuous_outVec_of N hφ hψ hk i).abs.pow q)).div_const _).measurable

end Continuity

/-- Empirical absolute moments are nonnegative. -/
theorem empMoment_nonneg (W : WIdx S N → ℝ) (k q : ℕ) : 0 ≤ empMoment S N W k q := by
  unfold empMoment
  positivity

#print axioms PLProgram.clipped
#print axioms FeedbackPLProgram.clipped
#print axioms jointClip_defect_le
#print axioms continuous_outMoment_of

end TensorEngine.VardimReal
