import TensorEngine.Proofs.BorelFeedback.DeadZeroError
import TensorEngine.Proofs.BorelFeedback.FeedbackBudget
import TensorEngine.Proofs.BorelFeedback.FreshColumnMoments
import TensorEngine.Proofs.BorelFeedback.ScaleComparison
import TensorEngine.Proofs.BorelFeedback.ZeroStep

open Finset MeasureTheory
open scoped ENNReal Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {dead : Set ℕ} {c : Coefficients L}

set_option maxHeartbeats 1200000 in
/-- The new dead output is close in every empirical even moment to its frozen retained regression. -/
lemma new_dead_zero_moment_rate (h : HybridHyp P K dead c) (hk : k < K) (hz : P.pivot k = 0)
    (hs : (StagePolicy.hybrid dead c).Invariant P k) (hseed : SeedRates P (.hybrid dead c) k)
    {s : RowSupport P (.hybrid dead c) k} (hc : s.Hybrid)
    (T : ZeroPrefix P (.hybrid dead c) k) (hsub : ∀ n, T.event n ⊆ s.good n)
    (m : ℕ) (hm : 0 < m) :
    ∀ ε > 0, resRate (k := k+1) fun n => {E | ε ≤ avg (fun i =>
      |P.resampled E i (Fin.last k) -
        ∑ j ∈ P.same k, P.coef k j*GenX.colOf (P.resampled (initCol E)) j i|^(2*m))} := by
  classical
  intro ε hε
  let q := StagePolicy.hybrid dead c
  let ν := (P.pop k).law
  let Γ₀ := popGram 1 P.freeze ν
  let a₀ := coefF P.mat P.tr 1 P.freeze ν Γ₀ (crossGram 1 P.freeze ν)
  obtain ⟨r,hr,C,hC,p,hGrow⟩ := prefixBudget_controls_inputs (q := q) h hk hc
  obtain ⟨M₂,hM₂,hFresh₂⟩ := fresh_column_power_cutoff k 2
  obtain ⟨Mₚ,hMₚ,hFreshₚ⟩ := fresh_column_power_cutoff k (2*m)
  let L := 1 + ∑ j ∈ P.opposite k, |Γ₀ j j|
  let H := (P.opposite k).card*T.inverseBound*((L+M₂)/2)
  let A := (P.same k).card+(P.opposite k).card*C*(1+H)
  have hL : 0 ≤ L := by dsimp [L]; positivity
  have hH : 0 ≤ H := by dsimp [H]; positivity [T.inverseBound_nonneg]
  have hA : 0 ≤ A := by dsimp [A]; positivity
  let b := (p+1)*(2*m)
  obtain ⟨M₀,hBudget⟩ := prefixBudget_rate hs b
  let D := 2^(2*m)*(A^(2*m)*max M₀ 0+Mₚ)
  have hD : 0 ≤ D := by dsimp [D]; positivity
  let η := min 1 (ε/(D+1))
  have hη : 0 < η := lt_min one_pos (by positivity)
  have hη₁ : η ≤ 1 := min_le_left _ _
  have hSmall : η^(2*m)*D < ε := by
    have hp : η^(2*m) ≤ η := by
      simpa only [pow_one] using pow_le_pow_of_le_one hη.le hη₁ (show 1 ≤ 2*m by omega)
    refine (mul_le_mul_of_nonneg_right hp hD).trans_lt ?_
    have hη' : η ≤ ε/(D+1) := min_le_right _ _
    have ht := (le_div_iff₀ (by positivity : 0 < D+1)).1 hη'
    nlinarith
  let Δ := scaleErrorCoefficient P k
  have hΔ : 0 < Δ := zero_lt_one.trans_le (one_le_scaleErrorCoefficient P k)
  let δ := min 1 (min η (η^2/Δ))
  have hδ : 0 < δ := lt_min one_pos (lt_min hη (by positivity))
  have hδ₁ : δ ≤ 1 := min_le_left _ _
  have hδη : δ ≤ η := (min_le_right _ _).trans (min_le_left _ _)
  have hδΔ : δ*Δ ≤ η^2 :=
    (le_div_iff₀ hΔ).1 ((min_le_right _ _).trans (min_le_right _ _))
  obtain ⟨R,hR,hRrate,hReg⟩ := feedback_regression_cutoff h.standing hk hseed δ hδ
  let θ (n : ℕ) (E : Fin n → Row k) := ‖P.evalScalars (P.resampled E)-(P.pop k).θ‖
  let W (n : ℕ) (E : Fin n → Row k) := avg (fun i => (prefixBudget q P E i)^b)
  let F (n : ℕ) (E : Fin n → Row (k+1)) := ∑ i : Fin n, |E i (Fin.last k)|^(2*m)
  have hT' : resRate (fun n => (T.event n)ᶜ) := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.diff_eq,Set.univ_inter] using T.high
  have hR' : resRate (fun n => (R n)ᶜ) := by
    have heq (n : ℕ) : Set.diff Set.univ (R n) = (R n)ᶜ := by
      ext E
      change (True ∧ E ∉ R n) ↔ E ∉ R n
      simp
    simpa only [StagePolicy.event,Set.preimage_univ,heq] using hRrate
  have hθ : resRate (fun n => {E | r ≤ θ n E}) := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter,θ] using hs.2.2 r hr
  have hW : resRate (fun n => {E | M₀ ≤ W n E}) := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter,W] using hBudget
  apply Rate.FastRate.mono _ ((((((resRate_initCol hT').add (resRate_initCol hR')).add (resRate_initCol hθ)).add
    (resRate_initCol hW)).add hFresh₂).add hFreshₚ)
  intro n hn
  let D₁ : Set (Fin n → Row (k+1)) := initCol ⁻¹' (T.event n)ᶜ
  let D₂ : Set (Fin n → Row (k+1)) := initCol ⁻¹' (R n)ᶜ
  let D₃ : Set (Fin n → Row (k+1)) := initCol ⁻¹' {E | r ≤ θ n E}
  let D₄ : Set (Fin n → Row (k+1)) := initCol ⁻¹' {E | M₀ ≤ W n E}
  let D₅ : Set (Fin n → Row (k+1)) := {E | M₂ ≤ avg (fun i => |E i (Fin.last k)|^2)}
  let D₆ : Set (Fin n → Row (k+1)) := {E | Mₚ ≤ avg (fun i => |E i (Fin.last k)|^(2*m))}
  refine (measure_mono (t := ((((D₁ ∪ D₂) ∪ D₃) ∪ D₄) ∪ D₅) ∪ D₆) ?_).trans
    ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans (add_le_add
      ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
        (add_le_add (measure_union_le _ _) le_rfl)) le_rfl)) le_rfl)) le_rfl))
  intro E hE
  by_contra Hbad
  have hTE : initCol E ∈ T.event n := not_not.1 fun hh => Hbad (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl hh)))))
  have hRE : initCol E ∈ R n := not_not.1 fun hh => Hbad (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr hh)))))
  have hθE : θ n (initCol E) < r := lt_of_not_ge fun hh => Hbad (Or.inl (Or.inl (Or.inl (Or.inr hh))))
  have hWE : W n (initCol E) < M₀ := lt_of_not_ge fun hh => Hbad (Or.inl (Or.inl (Or.inr hh)))
  have hE₂ : avg (fun i => |E i (Fin.last k)|^2) ≤ M₂ :=
    (lt_of_not_ge fun hh => Hbad (Or.inl (Or.inr hh))).le
  have hEₚ : avg (fun i => |E i (Fin.last k)|^(2*m)) ≤ Mₚ := (lt_of_not_ge fun hh => Hbad (Or.inr hh)).le
  let G := P.resampled (initCol E)
  let x := GenX.xin P.X G
  let e : Row n := fun i => E i (Fin.last k)
  let a := regCoefN P.mat P.tr 1 P.freeze ν P.X 1 (initCol E)
  obtain ⟨ha,hΓ⟩ := hReg n (initCol E) hRE
  have hΓdiag (j : ℕ) (hj : j ∈ P.opposite k) : ip (x j) (x j) ≤ L := by
    have hh := (hΓ j j (Or.inr ⟨hj,hj⟩)).le.trans hδ₁
    have hs := Finset.single_le_sum (f := fun i => |Γ₀ i i|) (fun i _ => abs_nonneg _) hj
    dsimp [L]
    linarith [le_abs_self (ip (x j) (x j)-Γ₀ j j),le_abs_self (Γ₀ j j)]
  have hEnergy : ip e e ≤ M₂ := by
    simp_rw [sq_abs] at hE₂
    simpa only [avg,winAvg_self,ip,div_eq_mul_inv,pow_two,mul_comm (n:ℝ)⁻¹,e] using hE₂
  obtain ⟨hCX,hCU,hInv⟩ := T.gram n (initCol E) hTE
  have hproj := fresh_projection_coeff_le x (P.opposite k) e T.inverseBound_nonneg hL hM₂ hInv hΓdiag hEnergy
  obtain ⟨hspanX,hspanU⟩ := feedback_earlier_spans (q := q) h hk hc (hsub n hTE)
  have hΓk (j : ℕ) (hj : j ∈ insert k (P.same k)) :
      |ip (x j) (x k)-Γ₀ j k| ≤ δ := (hΓ j k (Or.inl ⟨hj,mem_insert_self _ _⟩)).le
  have hGS := gs_square_error_le_basis h.standing hk (initCol E) hspanX hCX hδ.le hδ₁ ha.le hΓk
  have hGsBound : gsNrm (cls P.mat P.tr) x k ≤ η := by
    rw [hz,sub_zero,abs_of_nonneg (sq_nonneg _)] at hGS
    have hh : δ*Δ ≤ η^2 := (le_div_iff₀ hΔ).1 ((min_le_right _ _).trans (min_le_right _ _))
    exact le_of_sq_le_sq (hGS.trans hh) hη.le
  have hnorm : ‖a-a₀‖ ≤ δ := by simpa only [dist_eq_norm] using ha.le
  have hcBound (j : ℕ) (hj : j ∈ P.same k) : |cReg x (P.same k) k j-P.coef k j| ≤ η := by
    have hh := (PiLp.norm_apply_le (a-a₀) (Sum.inl ⟨j,hj⟩)).trans (hnorm.trans hδη)
    rw [show a₀ = _ from feedback_coefF_population h.standing hk] at hh
    simpa only [a,regCoefN,regCoef,PiLp.sub_apply,PiLp.toLp_apply,Sum.elim_inl,Real.norm_eq_abs,Program.coef,Program.same,Program.resampled,G,x,ν] using hh
  have hdBound (j : ℕ) (hj : j ∈ P.opposite k) :
      |dReg x (GenX.colOf G) (P.same k) (P.opposite k) k j| ≤ η := by
    have hh := (PiLp.norm_apply_le (a-a₀) (Sum.inr ⟨j,hj⟩)).trans (hnorm.trans hδη)
    rw [show a₀ = _ from feedback_coefF_population h.standing hk,
      dStar_eq_zero_of_zero_pivot h.standing hk hz] at hh
    simpa only [a,regCoefN,regCoef,PiLp.sub_apply,PiLp.toLp_apply,Sum.elim_inr,Real.norm_eq_abs,Pi.zero_apply,
      one_mul,sub_zero,Program.same,Program.opposite,Program.resampled,G,x,ν] using hh
  have hpoint (i : Fin n) :
      |P.resampled E i (Fin.last k)-∑ j ∈ P.same k, P.coef k j*GenX.colOf G j i| ≤
        η*(A*(prefixBudget q P (initCol E) i)^(p+1)+|e i|) :=
    dead_zero_pointwise E i hη.le (one_le_prefixBudget (initCol E) i) hC hH p hspanX hspanU hCX hCU
      (fun j hj => retained_output_le_prefixBudget h.standing hk (initCol E) i j hj)
      (fun j hj => hGrow n _ (hsub n hTE) hθE.le j (mem_retained_iff.1 hj).1.le i)
      hcBound hdBound hGsBound hproj
  have hBound :
      avg (fun i => |P.resampled E i (Fin.last k)-∑ j ∈ P.same k, P.coef k j*GenX.colOf G j i|^(2*m)) ≤
        η^(2*m)*D := by
    calc
      _ ≤ avg (fun i => (η*(A*(prefixBudget q P (initCol E) i)^(p+1)+|e i|))^(2*m)) :=
        winAvg_mono _ fun i _ => pow_le_pow_left₀ (abs_nonneg _) (hpoint i) _
      _ ≤ avg (fun i => (η^(2*m)*2^(2*m))*
          (A^(2*m)*(prefixBudget q P (initCol E) i)^b+|e i|^(2*m))) := by
        apply winAvg_mono
        intro i _
        rw [mul_pow]
        have hx₀ : 0 ≤ A*(prefixBudget q P (initCol E) i)^(p+1) :=
          mul_nonneg hA (pow_nonneg (zero_le_one.trans (one_le_prefixBudget (q := q) (initCol E) i)) _)
        have hh := add_pow_le hx₀ (abs_nonneg (e i)) (2*m)
        have h₂ : (2:ℝ)^(2*m-1) ≤ 2^(2*m) := pow_le_pow_right₀ (by norm_num) (Nat.sub_le _ _)
        have hSum := add_nonneg (pow_nonneg hx₀ (2*m)) (pow_nonneg (abs_nonneg (e i)) (2*m))
        refine (mul_le_mul_of_nonneg_left (hh.trans (mul_le_mul_of_nonneg_right h₂ hSum))
          (pow_nonneg hη.le _)).trans_eq ?_
        rw [mul_pow A,← pow_mul]
        dsimp [b]
        ring
      _ = (η^(2*m)*2^(2*m))*(A^(2*m)*W n (initCol E)+avg (fun i => |e i|^(2*m))) := by
        simp only [W, avg, winAvg_self, mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
        ring
      _ ≤ _ := by
        have hPE : avg (fun i => |e i|^(2*m)) ≤ Mₚ := hEₚ
        have hW₀ : W n (initCol E) ≤ max M₀ 0 := hWE.le.trans (le_max_left M₀ 0)
        have hWA := mul_le_mul_of_nonneg_left hW₀ (pow_nonneg hA (2*m))
        have h := mul_le_mul_of_nonneg_left (add_le_add hWA hPE)
          (by positivity : 0 ≤ η^(2*m)*2^(2*m))
        exact h.trans_eq (by dsimp [D]; ring)
  exact (not_le_of_gt (hBound.trans_lt hSmall)) hE

end TensorEngine.BorelFeedback
