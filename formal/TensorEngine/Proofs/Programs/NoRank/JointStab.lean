/- Joint pseudo-Lipschitz stability: append the empirical scalar vector to every row.
   Its tight norm preserves weak tail integrability, so rowwise stability applies. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.InProb.Vec
import TensorEngine.Proofs.Programs.Univ.Haar.Rowwise

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open Limits (PseudoLipschitz)
open StableDeg (tailPow)

variable {M a k : ℕ}

/-- h(m; u) as a function of the stacked vector (m, u). -/
abbrev stacked (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ) (v : Fin (a + k) → ℝ) : ℝ :=
  h (fun b => v (Fin.castAdd k b)) (fun c => v (Fin.natAdd a c))

lemma append_sub (m m' : Fin a → ℝ) (u u' : Fin k → ℝ) :
    (Fin.append m u : Fin (a + k) → ℝ) - Fin.append m' u' = Fin.append (m - m') (u - u') := by
  funext i
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i <;> simp only [Pi.sub_apply, Fin.append_left, Fin.append_right]

/-- The pseudo-Lipschitz bound of a jointly pseudo-Lipschitz function, in the moments and row separately. -/
lemma jointPL_bound {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    (m m' : Fin a → ℝ) (u u' : Fin k → ℝ) :
    |h m u - h m' u'| ≤ |L| * (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p * (‖m - m'‖ + ‖u - u'‖) := by
  have h1 := Limits.PseudoLipschitz.abs_const hh (Fin.append m u) (Fin.append m' u')
  simp only [stacked, Fin.append_left, Fin.append_right] at h1
  rw [append_sub] at h1
  have n1 := norm_append_le m u
  have n2 := norm_append_le m' u'
  have n3 := norm_append_le (m - m') (u - u')
  have hp : (1 + ‖(Fin.append m u : Fin (a + k) → ℝ)‖ + ‖(Fin.append m' u' : Fin (a + k) → ℝ)‖) ^ p
      ≤ (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
  exact h1.trans (mul_le_mul (mul_le_mul_of_nonneg_left hp (abs_nonneg L)) n3 (norm_nonneg _) (by positivity))

variable {G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}

/-- Above a tight bound on the scalar norm, a large stacked row must have a large row component. -/
lemma weakTailUI_append {q : ℕ} (hG : StableDeg.WeakTailUI q G)
    {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hm : ∀ b, CvP (fun n => matsLaw M n) (fun n W => m n W b) (m0 b)) :
    StableDeg.WeakTailUI q (fun n W i => Fin.append (m n W) (G n W i)) := by
  intro η hη δ hδ
  have hδ' := ENNReal.half_pos hδ.ne'
  obtain ⟨R, hR⟩ := hG η hη _ hδ'
  have hc := GenX.cvp_comp_vec hm (c := fun v => ‖v‖ ^ q) (by fun_prop)
  obtain ⟨B, hB⟩ := Programs.Tight.of_tendsto _ hc _ hδ'
  refine ⟨max B R, ?_⟩
  filter_upwards [hB, hR] with n hn hr
  refine (measure_mono (t := {W | B < ‖m n W‖ ^ q} ∪ {W | η ≤ tailPow q R (G n W)}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hn hr).trans_eq (ENNReal.add_halves δ)))
  intro W hW
  by_cases hb : B < ‖m n W‖ ^ q
  · exact Or.inl hb
  right
  simp only [Set.mem_ofPred_eq, tailPow] at hW ⊢
  refine hW.trans (div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n))
  by_cases h : max B R < ‖Fin.append (m n W) (G n W i)‖ ^ q
  · rw [ite_eq_left h]
    have hm' : ‖m n W‖ < ‖Fin.append (m n W) (G n W i)‖ := by
      exact lt_of_not_ge fun he =>
        hb ((le_max_left _ _).trans_lt (h.trans_le (pow_le_pow_left₀ (norm_nonneg _) he q)))
    have hr : ‖Fin.append (m n W) (G n W i)‖ ≤ ‖G n W i‖ := by
      by_contra! hlt
      refine lt_irrefl _ ((pi_norm_lt_iff ((norm_nonneg _).trans_lt hm')).2 fun j => ?_)
      refine Fin.addCases (fun b => ?_) (fun c => ?_) j
      · rw [Fin.append_left]
        exact (norm_le_pi_norm _ b).trans_lt hm'
      · rw [Fin.append_right]
        exact (norm_le_pi_norm _ c).trans_lt hlt
    have hle := pow_le_pow_left₀ (norm_nonneg _) hr q
    rwa [ite_eq_left ((le_max_right _ _).trans_lt (h.trans_le hle))]
  · rw [ite_eq_right h]
    split <;> positivity

/-- **Joint stability.** For arrays with close columns and tight (2p+2)-th tails, and moments m → m0, a jointly
    pseudo-Lipschitz h(m; G'_i) − h(m0; G_i) → 0 in mean square in probability. -/
theorem msToZero_jointPL {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hd : ∀ s, Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s))
    (hm : ∀ b, CvP (fun n => matsLaw M n) (fun n Ws => m n Ws b) (m0 b))
    (hG : StableDeg.WeakTailUI (2 * p + 2) G) (hG' : StableDeg.WeakTailUI (2 * p + 2) G') :
    Stab.MsToZero (fun n Ws i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) := by
  have ht := weakTailUI_append hG (m := fun _ _ => m0) (m0 := m0) fun b => CvP.const (m0 b)
  suffices ∀ s : Fin (a + k), Stab.MsToZero (fun n W i =>
      Fin.append (m n W) (G' n W i) s - Fin.append m0 (G n W i) s) by
    simpa only [stacked, Fin.append_left, Fin.append_right] using
      Univ.Haar.msToZero_rowwise_pl hh _ _ this (weakTailUI_append hG' hm) ht
  intro s
  refine Fin.addCases (fun b => ?_) (fun j => ?_) s
  · simp only [Fin.append_left]
    refine GenX.msToZero_of_toZero (GenX.toZeroAbove_sq_of_cvp (hm b)) fun n W => ?_
    simpa only [sq_abs] using InProb.ms_le_sq_of_abs_le
      (Y := fun _ : Fin n => m n W b - m0 b) (B := |m n W b - m0 b|) fun _ => le_rfl
  · simp only [Fin.append_right]
    exact Stab.msToZero_comm.mp (hd j)

/-- The averages of the jointly pseudo-Lipschitz difference vanish in probability too. -/
theorem cvp_avg_jointPL {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hd : ∀ s, Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s))
    (hm : ∀ b, CvP (fun n => matsLaw M n) (fun n Ws => m n Ws b) (m0 b))
    (hG : StableDeg.WeakTailUI (2 * p + 2) G) (hG' : StableDeg.WeakTailUI (2 * p + 2) G') :
    CvP (fun n => matsLaw M n)
      (fun n Ws => (∑ i, h (m n Ws) (G' n Ws i)) / n - (∑ i, h m0 (G n Ws i)) / n) 0 := by
  refine Rate.CvI.zero_of_sq_le Rate.rateClosed_probRate (InProb.msToZero_iff.mp (msToZero_jointPL hh hd hm hG hG'))
    fun n W => ?_
  simp only [sub_zero, ← sub_div, ← sum_sub_distrib]
  exact InProb.avg_sq_le _

end TensorEngine.Programs.NoRank
