import TensorEngine.Proofs.VardimRate.BetaStar.Rows
import TensorEngine.Proofs.VardimRate.BetaStar.SteinMoment
import TensorEngine.Proofs.VardimRate.BetaStar.QueryOrthogonality

open MeasureTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [DecidableEq C] (P : Program C)

/-- Read symbolic inputs as functions on the formal hat coordinates, prior to inserting their covariance. -/
def formalInput (θ : P.Params) (t : Fin P.T) (u : Fin P.T → ℝ) : ℝ :=
  let S := P.spec.freeze (P.frozenMom θ)
  S.rowInput (S.row (P.frozenCoef θ) (padHats (WithLp.toLp 2 u)) t) t

/-- The formal-input row is uniformly pseudo-Lipschitz while the scalar parameters range over a compact box. -/
theorem formalInput_regular (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) (t : Fin P.T) :
    ∃ L ≥ (0 : ℝ), ∃ e : ℕ, ∀ θ : P.Params, θ.Bounded K →
      Limits.PseudoLipschitz (P.formalInput θ t) L e := by
  obtain ⟨L,hL⟩ := hp.regularity
  obtain ⟨B,hB,hbias⟩ := exists_bias_bound P.spec P.T
  let F := L*(1+2*(P.T:ℝ)*K)^p
  let B' := B+L*(1+K)^p*K
  have hF : 0 ≤ F := by
    unfold F
    have := hL.L_nonneg
    positivity
  have hB' : 0 ≤ B' := by
    unfold B'
    have := hL.L_nonneg
    positivity
  let l := compK F B' p (rowK F B' K p t)
  let e := compE p (rowE p t)
  let c := max (1:ℝ) P.T
  have hc : 1 ≤ c := le_max_left _ _
  have hln : 0 ≤ l := compK_nonneg hF hB' (rowK_nonneg hF hB' hK.le p t) p
  refine ⟨l*c^(e+1),by positivity,e,?_⟩
  intro θ hθ
  let S := P.spec.freeze (P.frozenMom θ)
  have hFm : freezeConst L p P.T (P.frozenMom θ) ≤ F := by
    unfold freezeConst F
    have hsum : ∑ b ∈ range P.T, |P.frozenMom θ b| ≤ (P.T:ℝ)*K := by
      calc
        _ ≤ ∑ _ ∈ range P.T, K := sum_le_sum fun i hi => by
          simpa only [frozenMom,dite_eq_left (mem_range.mp hi)] using hθ.2 ⟨i,mem_range.mp hi⟩
        _ = _ := by simp
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith only [hsum]) _) hL.L_nonneg
  have hS : PLProgram S P.T F p := (hL.freeze_pl (P.frozenMom θ)).mono_const hFm
  have hB₂ (i : ℕ) (hi : i < P.T) : |S.σ i*S.φ i 0 0| ≤ B' := by
    let v := Fin.append (P.momPrefix θ i) (0 : Fin i → ℝ)
    have hnorm : ‖v‖ ≤ K := by
      refine (pi_norm_le_iff_of_nonneg hK.le).2 fun j => ?_
      refine Fin.addCases (fun a => ?_) (fun a => ?_) j
      · simpa only [v,Fin.append_left,momPrefix,dite_eq_left (a.isLt.trans hi),Real.norm_eq_abs] using
          hθ.2 ⟨a,a.isLt.trans hi⟩
      · simpa only [v,Fin.append_right,Pi.zero_apply,norm_zero] using hK.le
    let F (x : Fin (i+i) → ℝ) := P.spec.σ i *
      P.spec.φ i (fun a => x (Fin.castAdd i a)) (fun b => x (Fin.natAdd i b))
    have hd : |F v-F 0| ≤ L*(1+‖v‖)^p*‖v‖ := by
      simpa only [sub_zero,norm_zero,add_zero] using hL.input_pl i hi v 0
    have heF : F v = S.σ i*S.φ i 0 0 := by
      unfold F v S
      simp only [Spec.freeze,Fin.append_left,Fin.append_right,frozenMom,momPrefix]
    have he0 : F 0 = P.spec.σ i*P.spec.φ i 0 0 := rfl
    have hn : L*(1+‖v‖)^p*‖v‖ ≤ L*(1+K)^p*K :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hL.L_nonneg)
        hnorm (norm_nonneg _) (by
          have := hL.L_nonneg
          positivity)
    have he : |S.σ i*S.φ i 0 0-P.spec.σ i*P.spec.φ i 0 0| ≤ L*(1+K)^p*K := by
      have hh : |S.σ i*S.φ i 0 0-P.spec.σ i*P.spec.φ i 0 0| ≤ L*(1+‖v‖)^p*‖v‖ := by
        simpa only [heF,he0] using hd
      exact hh.trans hn
    unfold B'
    calc
      _ ≤ |P.spec.σ i * P.spec.φ i 0 0| +
          |S.σ i * S.φ i 0 0 - P.spec.σ i * P.spec.φ i 0 0| := by
        have habs := abs_add_le (P.spec.σ i * P.spec.φ i 0 0)
          (S.σ i * S.φ i 0 0 - P.spec.σ i * P.spec.φ i 0 0)
        have hsum : P.spec.σ i * P.spec.φ i 0 0 +
            (S.σ i * S.φ i 0 0 - P.spec.σ i * P.spec.φ i 0 0) = S.σ i * S.φ i 0 0 := by ring
        rwa [hsum] at habs
      _ ≤ _ := add_le_add (hbias i hi) he
  have hcoef (i j : ℕ) (hi : i < t.val) (hj : j < i) : |P.frozenCoef θ i j| ≤ K := by
    simp only [frozenCoef,dite_eq_left (hi.trans t.isLt),dite_eq_left (hj.trans (hi.trans t.isLt))]
    split
    · exact (hθ.1 _ _).2
    · simpa using hK.le
  have hPrefix : PrefixPL t l e (fun h => S.rowInput (S.row (P.frozenCoef θ) h t) t) :=
    ((S.prefixPL_row hS hB' hB₂ hK.le t.isLt.le (fun i hi j hj => hcoef i j hi hj)).2 t le_rfl t.isLt)
  intro v w
  let v' (i : ℕ) := if hi : i < P.T then v ⟨i,hi⟩ else 0
  let w' (i : ℕ) := if hi : i < P.T then w ⟨i,hi⟩ else 0
  have h := hPrefix.1 v' w'
  change |P.formalInput θ t v - P.formalInput θ t w| ≤ _ at h
  have sumNorm (u : Fin P.T → ℝ) :
      (∑ s : Fin t.val, |(if hs : s.val < P.T then u ⟨s,hs⟩ else 0)|) ≤ c*‖u‖ := by
    calc
      _ ≤ ∑ _ : Fin t.val, ‖u‖ := sum_le_sum fun s _ => by
        simpa only [dite_eq_left (s.isLt.trans t.isLt),Real.norm_eq_abs] using
          norm_le_pi_norm u ⟨s,s.isLt.trans t.isLt⟩
      _ = (t.val:ℝ)*‖u‖ := by simp
      _ ≤ _ := by
        have hT : (t.val:ℝ) ≤ P.T := by exact_mod_cast t.isLt.le
        exact mul_le_mul_of_nonneg_right (hT.trans (le_max_right _ _)) (norm_nonneg _)
  have hd : (∑ s : Fin t.val, |v' s-w' s|) ≤ c*‖v-w‖ := by
    have he (s : Fin t.val) :
        v' s - w' s = (if h : s.val < P.T then (v-w) ⟨s,h⟩ else 0) := by
      simp only [v',w',Pi.sub_apply,dite_eq_left (s.isLt.trans t.isLt)]
    simp_rw [he]
    exact sumNorm (v-w)
  have hs : 1+∑ s : Fin t.val, |v' s| + ∑ s : Fin t.val, |w' s| ≤ c*(1+‖v‖+‖w‖) := by
    have hv := sumNorm v
    have hw := sumNorm w
    change _ ≤ c*(1+‖v‖+‖w‖)
    nlinarith only [hv,hw,hc]
  exact h.trans ((mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hs _) hln)
    hd (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)).trans_eq (by
      rw [mul_pow,pow_succ]
      ring))

/-- Bounded Stein coefficients at one query, even when the triangular hat block is singular. -/
theorem stein_step (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) (K R : ℝ) (hK : 0 < K) (hR : 1 ≤ R) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params) (ratio : ℝ), θ.Bounded K → 1/R ≤ ratio → ratio ≤ R →
      ∃ γ : Fin P.T → ℝ, (∀ r, |γ r| ≤ B) ∧
        ∀ s ∈ P.opposite t,
          ratio * (∫ z, z s * P.rowH θ z t ∂Programs.stdPi P.T) =
            ∑ r ∈ P.opposite t, (if s ≤ r then θ.a r s else 0) * γ r := by
  obtain ⟨L,_,e,hPL⟩ := P.formalInput_regular p q hp K hK t
  let n := (P.T:ℝ)
  let τ := n*K*n
  have hn : 1 ≤ n := by
    dsimp [n]
    exact_mod_cast Nat.one_le_of_lt t.isLt
  have hτ : 0 ≤ τ := by
    unfold τ n
    positivity
  obtain ⟨B,hB,hStein⟩ := bounded_matrix_stein P.T e L τ hτ
  refine ⟨R*B,mul_pos (zero_lt_one.trans_le hR) hB,?_⟩
  intro θ ratio hθ hratio hratio'
  let A : Matrix (Fin P.T) (Fin P.T) ℝ := Matrix.of fun r s =>
    if r < t ∧ s ∈ insert r (P.same r) then θ.a r s else 0
  have hA (z : EuclideanSpace ℝ (Fin P.T)) :
      ‖Matrix.toEuclideanCLM (𝕜 := ℝ) A z‖ ≤ τ*‖z‖ := by
    have hc (r : Fin P.T) :
        |(A *ᵥ z.ofLp) r| ≤ n*K*‖z‖ := by
      rw [Matrix.mulVec_apply_eq_sum]
      refine (abs_sum_le_sum_abs _ _).trans ?_
      calc
        _ ≤ ∑ _ : Fin P.T, K*‖z‖ := by
          refine sum_le_sum fun s _ => ?_
          rw [abs_mul]
          have h : |A r s| ≤ K := by
            simp only [A,Matrix.of_apply]
            split
            · exact (hθ.1 r s).1
            · simpa using hK.le
          exact mul_le_mul h (by simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le z s)
            (abs_nonneg _) hK.le
        _ = _ := by simp [n,mul_assoc]
    rw [EuclideanSpace.norm_eq]
    simp only [Matrix.ofLp_toEuclideanCLM]
    apply Real.sqrt_le_iff.mpr
    refine ⟨by positivity,?_⟩
    calc
      _ ≤ ∑ _ : Fin P.T, (n*K*‖z‖)^2 := sum_le_sum fun r _ => by
        rw [Real.norm_eq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hc r) _
      _ = n*(n*K*‖z‖)^2 := by simp [n]
      _ ≤ (τ*‖z‖)^2 := by
        have hn0 : 0 ≤ n := zero_le_one.trans hn
        have hnn : n ≤ n^2 := by nlinarith [mul_nonneg hn0 (sub_nonneg.mpr hn)]
        have hmul := mul_le_mul_of_nonneg_right hnn (sq_nonneg (n*K*‖z‖))
        calc
          _ ≤ n^2*(n*K*‖z‖)^2 := hmul
          _ = _ := by
            unfold τ
            ring
  obtain ⟨γ,hγ,hEq⟩ := hStein _ (hPL θ hθ) A hA
  have hr0 : 0 ≤ ratio := (div_nonneg zero_le_one (zero_le_one.trans hR)).trans hratio
  refine ⟨fun r => ratio*γ r,fun r => ?_,fun s hs => ?_⟩
  · rw [abs_mul,abs_of_nonneg hr0]
    exact mul_le_mul hratio' (hγ r) (abs_nonneg _) (zero_le_one.trans hR)
  · have hatsEq (z : Fin P.T → ℝ) (i : Fin P.T) (hi : i.val < t.val) :
        (A *ᵥ z) i = P.hats θ z i := by
      rw [Matrix.mulVec_apply_eq_sum,hats]
      have hlt : i < t := hi
      calc
        _ = ∑ j ∈ insert i (P.same i), A i j * z j :=
          (sum_subset (subset_univ _) (fun j _ hj => by
            simp only [A,Matrix.of_apply,hlt,true_and,ite_eq_right hj,zero_mul])).symm
        _ = _ := sum_congr rfl fun j hj =>
          by simp only [A,Matrix.of_apply,hlt,true_and,ite_eq_left hj]
    have hFun (z : Fin P.T → ℝ) : P.formalInput θ t (A *ᵥ z) = P.rowH θ z t := by
      rw [← P.rowH_eq θ z t le_rfl]
      unfold formalInput
      apply congrArg (fun v : Fin t.val → ℝ => (P.spec.freeze (P.frozenMom θ)).rowInput v t)
      apply Spec.row_congr _ (fun _ _ _ => rfl)
      intro i hi
      simp only [padHats, dite_eq_left (hi.trans t.isLt)]
      exact hatsEq z _ hi
    simp_rw [hFun] at hEq
    rw [hEq s,mul_sum]
    have hs' := (mem_filter.mp hs).2
    have hRmem {r : Fin P.T} (hr : r < t) (hm : s ∈ insert r (P.same r)) : r ∈ P.opposite t := by
      rcases mem_insert.mp hm with rfl | hm
      · exact hs
      · obtain ⟨_,hm',ht'⟩ := (mem_filter.mp hm).2
        exact mem_filter.mpr ⟨mem_univ r,hr,hm'.trans hs'.2.1,fun he => hs'.2.2 (ht'.symm.trans he)⟩
    rw [← sum_subset (subset_univ (P.opposite t)) (fun r _ hro => by
      have he : ¬(r < t ∧ s ∈ insert r (P.same r)) := fun h => hro (hRmem h.1 h.2)
      simp only [A,Matrix.of_apply,ite_eq_right he,zero_mul,mul_zero])]
    refine sum_congr rfl fun r hr => ?_
    obtain ⟨hrt,hm,ht⟩ := (mem_filter.mp hr).2
    have he : s ∈ insert r (P.same r) ↔ s ≤ r := by
      simp only [same,mem_insert,mem_filter,mem_univ,true_and]
      have hsᵣ : P.spec.sameClass r s := by
        exact ⟨hm.trans hs'.2.1.symm,Queries.bool_same_of_ne _ _ _ ht hs'.2.2⟩
      simp only [hsᵣ,and_true]
      constructor
      · rintro (hh | hh)
        · exact hh.le
        · exact hh.le
      · exact eq_or_lt_of_le
    simp only [A,Matrix.of_apply,hrt,true_and,he]
    ring

end TensorEngine.VardimReal.BetaStar.Program
