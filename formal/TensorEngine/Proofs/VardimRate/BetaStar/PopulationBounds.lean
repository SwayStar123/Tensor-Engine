-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.RowStructure
import TensorEngine.Proofs.VardimRate.BetaStar.RowMask
import TensorEngine.Proofs.VardimRate.BetaStar.RowGrowth
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A coarse polynomial envelope, common to all population moments and squared inputs. -/
theorem row_population_bounds (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    ∃ C₀ ≥ (0 : ℝ), ∀ θ : P.Params, θ.Bounded K → ∀ t : Fin P.T,
      |P.rowMean (P.spec.momentClass t) (fun z => P.rowMoment θ z t)| ≤ C₀ ∧
      P.rowMean (P.spec.inputClass t) (fun z => P.rowH θ z t ^ 2) ≤ C₀ := by
  obtain ⟨A,hA,hrows⟩ := P.row_growth p q hp K hK
  obtain ⟨L,hL⟩ := hp.regularity
  let e := ∑ t : Fin P.T, ((p+1)^(P.rank t/2)+(p+1)^((P.rank t+1)/2))
  have he (t : Fin P.T) : (p+1)^(P.rank t/2) ≤ e ∧ (p+1)^((P.rank t+1)/2) ≤ e := by
    have ht : (p+1)^(P.rank t/2)+(p+1)^((P.rank t+1)/2) ≤ e :=
      single_le_sum (f := fun j : Fin P.T =>
        (p+1)^(P.rank j/2)+(p+1)^((P.rank j+1)/2)) (fun _ _ => Nat.zero_le _) (mem_univ t)
    exact ⟨(Nat.le_add_right _ _).trans ht,(Nat.le_add_left _ _).trans ht⟩
  let M (t : Fin P.T) (u : Fin (t.val+t.val) → ℝ) :=
    P.spec.ψ t (fun i => u (Fin.castAdd t.val i)) (fun j => u (Fin.natAdd t.val j))
  let B := 1+∑ t : Fin P.T, |M t 0|
  have hB : 0 < B := by unfold B; positivity
  have hb (t : Fin P.T) : |M t 0| ≤ B :=
    (single_le_sum (f := fun j : Fin P.T => |M j 0|) (fun _ _ => abs_nonneg _) (mem_univ t)).trans
      (le_add_of_nonneg_left zero_le_one)
  let a := (B+|L|)*(1+K+2*A)^(p+1)
  let d := e*(p+1)+2*e
  let I := ∫ z : Fin P.T → ℝ, (1+‖z‖)^d ∂Programs.stdPi P.T
  let C₀ := (a+(2*A)^2)*I
  have hI : 0 ≤ I := integral_nonneg fun _ => by positivity
  have ha : 0 ≤ a := by unfold a; positivity
  refine ⟨C₀,by unfold C₀; positivity,?_⟩
  intro θ hθ t
  have hw (z : Fin P.T → ℝ) : 1 ≤ 1+‖z‖ := le_add_of_nonneg_right (norm_nonneg _)
  have henv (z : Fin P.T → ℝ) {a : ℕ} (ha : a ≤ e) : 1+‖z‖^a ≤ 2*(1+‖z‖)^e := by
    have hp := pow_le_pow_left₀ (norm_nonneg z) (show ‖z‖ ≤ 1+‖z‖ by linarith) a
    have hq := pow_le_pow_right₀ (hw z) ha
    have ht : 1 ≤ (1+‖z‖)^e := one_le_pow₀ (hw z)
    linarith only [hp,hq,ht]
  have hH (z : Fin P.T → ℝ) : |P.rowH θ z t| ≤ (2*A)*(1+‖z‖)^e := by
    by_cases ht : t.val ∈ P.steps
    · exact (hrows θ hθ z t ht).2.trans
        ((mul_le_mul_of_nonneg_left (henv z (he t).2) hA.le).trans_eq (by ring))
    · rw [P.rowH_padding p q hp θ z t ht,abs_zero]
      positivity
  have hM (z : Fin P.T → ℝ) : |P.rowMoment θ z t| ≤ a*(1+‖z‖)^(e*(p+1)) := by
    let v (s : Fin t.val) := if s.val ∈ (P.momentReads t).vec then
      P.rowG θ z (Fin.castLE t.isLt.le s) else 0
    let u := Fin.append (P.momPrefix θ t) v
    have heq : P.rowMoment θ z t = M t u := by
      unfold rowMoment
      simp only [M,u,Fin.append_left,Fin.append_right]
      refine hp.moment t t.isLt _ _ _ _ (fun _ _ => rfl) fun s hs => ?_
      rw [if_pos (hp.moment_vec t t.isLt s hs).2.2]
      simp only [v,if_pos hs]
    have hv : ‖v‖ ≤ (2*A)*(1+‖z‖)^e := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
      by_cases hs : s.val ∈ (P.momentReads t).vec
      · simp only [v,if_pos hs,Real.norm_eq_abs]
        have hs' := (hp.moment_vec t t.isLt s hs).1
        exact ((hrows θ hθ z _ hs').1.trans
          (mul_le_mul_of_nonneg_left (henv z (he (Fin.castLE t.isLt.le s)).1) hA.le)).trans_eq (by ring)
      · simp only [v,if_neg hs,norm_zero]
        positivity
    have hμ : ‖P.momPrefix θ t‖ ≤ K :=
      (pi_norm_le_iff_of_nonneg hK.le).2 fun s => by
        simpa only [momPrefix,dif_pos (s.isLt.trans t.isLt),Real.norm_eq_abs] using
          hθ.2 ⟨s,s.isLt.trans t.isLt⟩
    have hnu : 1+‖u‖ ≤ (1+K+2*A)*(1+‖z‖)^e := by
      have hm := (Programs.norm_append_le (P.momPrefix θ t) v).trans (add_le_add hμ hv)
      have hwe : 1 ≤ (1+‖z‖)^e := one_le_pow₀ (hw z)
      change ‖u‖ ≤ _ at hm
      nlinarith only [hm,mul_le_mul_of_nonneg_left hwe (add_nonneg zero_le_one hK.le)]
    have hpl : Limits.PseudoLipschitz (M t) L p := hL.moment_pl t t.isLt
    rw [heq]
    calc
      _ ≤ (|M t 0| +|L|)*(1+‖u‖)^(p+1) := hpl.growth u
      _ ≤ (B+|L|)*((1+K+2*A)*(1+‖z‖)^e)^(p+1) :=
        mul_le_mul (add_le_add (hb t) le_rfl) (pow_le_pow_left₀ (by positivity) hnu _)
          (by positivity) (by positivity)
      _ = _ := by unfold a; rw [mul_pow,← pow_mul,mul_assoc]
  have hm_mask (z : Fin P.T → ℝ) :
      ‖P.rowMoment θ (P.mask (P.spec.momentClass t) z) t‖ ≤ (a+(2*A)^2)*(1+‖z‖)^d := by
    simp only [Real.norm_eq_abs]
    refine (hM _).trans ?_
    refine mul_le_mul (le_add_of_nonneg_right (sq_nonneg _)) ?_ (by positivity) (by positivity)
    exact (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (P.norm_mask_le _ _)) _).trans
      (pow_le_pow_right₀ (hw z) (by dsimp [d]; omega))
  have hh_mask (z : Fin P.T → ℝ) :
      ‖P.rowH θ (P.mask (P.spec.inputClass t) z) t ^ 2‖ ≤ (a+(2*A)^2)*(1+‖z‖)^d := by
    rw [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg _),← sq_abs]
    refine (pow_le_pow_left₀ (abs_nonneg _) (hH _) 2).trans ?_
    rw [mul_pow,← pow_mul]
    refine mul_le_mul (le_add_of_nonneg_left ha) ?_ (by positivity) (by positivity)
    exact (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (P.norm_mask_le _ _)) _).trans
      (pow_le_pow_right₀ (hw z) (by dsimp [d]; omega))
  let dom := (Programs.integrable_one_add_norm_pow_stdPi P.T d).const_mul (a+(2*A)^2)
  constructor
  · have hh := norm_integral_le_of_norm_le dom (Filter.Eventually.of_forall hm_mask)
    rwa [Real.norm_eq_abs,integral_const_mul] at hh
  · have hh := norm_integral_le_of_norm_le dom (Filter.Eventually.of_forall hh_mask)
    rw [Real.norm_eq_abs,integral_const_mul] at hh
    exact (le_abs_self _).trans hh

end TensorEngine.VardimReal.BetaStar.Program
