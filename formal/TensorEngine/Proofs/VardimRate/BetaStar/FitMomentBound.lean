import TensorEngine.Proofs.VardimRate.BetaStar.FitPrefix
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableControl
import TensorEngine.Proofs.VardimRate.BetaStar.PLTransferUniform
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderWeighted
import TensorEngine.Proofs.VardimRate.BetaStar.StepPower

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The larger empirical envelope controls any bounded candidate, even before fitting. -/
theorem rowG_lpAvg (p q r : ℕ) (hp : P.Valid p q) (K M : ℝ) (hK : 0 < K) :
    ∃ L > (0 : ℝ), ∀ {n : C → ℕ} {x : P.Sample n} {δ Y : ℝ},
      P.EnvelopeGood n x p q K M δ Y →
      ∀ θ : P.Params, θ.Bounded K → ∀ c, ∀ t : Fin P.T, t.val ∈ P.steps →
      r*(p+1)^(P.rank t/2) ≤ P.envelopeDegree p q →
      lpAvg r (fun i => P.rowG θ (P.gaussianRow n x c i) t) ≤ L := by
  obtain ⟨A,hA,hAenv⟩ := P.row_growth p q hp K hK
  let k := P.envelopeDegree p q
  let B := (2*A)^r * (2:ℝ)^k
  have hB : 0 < B := by
    unfold B
    positivity
  refine ⟨(B*(1+|M|))^(1/(r:ℝ)), Real.rpow_pos_of_pos (by positivity) _, ?_⟩
  intro n x δ Y hg θ hθ c t ht he
  let e := (p+1)^(P.rank t/2)
  have hE (z : Fin P.T → ℝ) : |P.rowG θ z t| ^ r ≤ B*(1+‖z‖^k) := by
    have h : |P.rowG θ z t| ≤ (2*A)*(1+‖z‖)^e :=
      (hAenv θ hθ z t ht).1.trans ((mul_le_mul_of_nonneg_left
        (P.rowWeight_enlarge e z) hA.le).trans_eq (by ring))
    refine (pow_le_pow_left₀ (abs_nonneg _) h r).trans ?_
    rw [mul_pow, ← pow_mul, Nat.mul_comm e r]
    have hpow := pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg z)) he
    exact (mul_le_mul_of_nonneg_left (hpow.trans (P.rowWeight_compare k k le_rfl z))
      (by positivity : 0 ≤ (2*A)^r)).trans_eq (mul_assoc _ _ _).symm
  have hM : P.rowAverage n x c (fun z => 1+‖z‖^k) ≤ M := by
    rcases le_total (P.gramDegree p) (P.outputDegree p q) with h|h
    · simpa only [k, envelopeDegree, max_eq_right h] using hg.output_envelope c
    · simpa only [k, envelopeDegree, max_eq_left h] using hg.gram_envelope c
  unfold lpAvg
  refine Real.rpow_le_rpow (by positivity) ?_ (by positivity)
  calc
    _ ≤ (∑ i : Fin (n c), B*(1+‖P.gaussianRow n x c i‖^k))/(n c : ℝ) :=
      div_le_div_of_nonneg_right (sum_le_sum fun i _ => hE _) (Nat.cast_nonneg _)
    _ ≤ _ := by
      rw [← mul_sum, mul_div_assoc]
      exact mul_le_mul_of_nonneg_left (hM.trans (by linarith [le_abs_self M])) hB.le

/-- A kept register can be copied from the execution without leaving the next scalar ball. -/
theorem fit_moment_radius (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M B : ℝ)
    (hB : 0 < B) (t : Fin P.T) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ γ > (0 : ℝ), γ ≤ 1 ∧ ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), δ ≤ 1 → 1 ≤ Y → Y ≤ γ*(minDim n:ℝ)^β →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.RawFit n x p K B Y t.val,
      P.keptMoment t → |outMoment P.spec n x.1 t| ≤
        2+|P.rowMean (P.spec.momentClass t) (fun z => P.rowMoment J.θ z t)| := by
  obtain ⟨L,hL⟩ := hp.regularity
  obtain ⟨A,_,hRows⟩ := P.rowG_lpAvg p q (p+1) hp (K.radius P.T) M (K.positive P.T)
  let β := exponent P.depth p (P.outDegree p q)
  let d := t.val+t.val
  let r := p+1
  let M₀ := max (K.radius P.T) A
  let C₀ := (6:ℝ)^p*L*d*(1+d*M₀^p+d)
  let η := (1+C₀)⁻¹
  let γ := min 1 ((η/B)^2)
  have hM₀ : 0 ≤ M₀ := (K.positive P.T).le.trans (le_max_left _ _)
  have hC₀ : 0 ≤ C₀ := by
    unfold C₀
    positivity [hL.L_nonneg]
  have hη : 0 < η := inv_pos.mpr (by positivity)
  have hη₁ : η ≤ 1 := inv_le_one_of_one_le₀ (by linarith only [hC₀])
  have hγ : 0 < γ := lt_min zero_lt_one (by positivity)
  have hcap : B*Real.sqrt γ ≤ η := by
    have h := Real.sqrt_le_sqrt (min_le_right (1:ℝ) ((η/B)^2))
    rw [Real.sqrt_sq (div_nonneg hη.le hB.le)] at h
    exact (mul_le_mul_of_nonneg_left h hB.le).trans_eq (by field_simp)
  have hβA : β ≤ 1/((p:ℝ)+1)^(P.depth/2) := (min_le_right _ _).trans (min_le_left _ _)
  refine ⟨γ,hγ,min_le_left _ _,?_⟩
  intro n hn x δ Y hδ hY hYb hg J hkeep
  let c := P.spec.momentClass t
  let f (w : Fin d → ℝ) := P.spec.ψ t (fun j => w (Fin.castAdd t.val j)) (fun j => w (Fin.natAdd t.val j))
  let v (i : Fin (n c)) (j : Fin t.val) := if j.val ∈ (P.momentReads t).vec then
    P.rowG J.θ (P.gaussianRow n x c i) (Fin.castLE t.isLt.le j) else 0
  let g (i : Fin (n c)) := Fin.append (P.momPrefix J.θ t) (v i)
  let e (i : Fin (n c)) := Fin.append (0 : Fin t.val → ℝ) (fun j : Fin t.val =>
    if j.val ∈ (P.momentReads t).vec then
      (P.gError n x J.θ (Fin.castLE t.isLt.le j)).ofLp ⟨c,i⟩ else 0)
  have hn₀ : (0:ℝ) < n c := by exact_mod_cast hn.pos c
  have hconst (x : ℝ) : lpAvg r (fun _ : Fin (n c) => x) = |x| := by
    unfold lpAvg
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_div_cancel_left₀ _ hn₀.ne',one_div,
      Real.pow_rpow_inv_natCast (abs_nonneg _) (by
        unfold r
        omega)]
  have hgp (j : Fin d) : lpAvg r (fun i => g i j) ≤ M₀ := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · rw [show (fun i : Fin (n c) => g i (Fin.castAdd t.val j)) =
          fun _ => P.momPrefix J.θ t j from funext (fun i => Fin.append_left _ _ _),hconst]
      simp only [momPrefix,dif_pos (j.isLt.trans t.isLt)]
      exact (J.bound.2 _).trans (le_max_left _ _)
    · simp only [g,Fin.append_right,v]
      by_cases hj : j.val ∈ (P.momentReads t).vec
      · simp only [if_pos hj]
        let s : Fin P.T := Fin.castLE t.isLt.le j
        have hs : s.val ∈ P.steps := (hp.moment_vec t t.isLt j hj).1
        have hk := P.kept_moment_degree_le p q hp t.isLt hkeep hj
        exact (hRows hg.1 J.θ J.bound c s hs hk).trans (le_max_right _ _)
      · simpa only [if_neg hj,hconst,abs_zero] using hM₀
  have hep (j : Fin d) : lpAvg r (fun i => e i j) ≤ η := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simpa only [e,Fin.append_left,Pi.zero_apply,hconst,abs_zero] using hη.le
    · simp only [e,Fin.append_right]
      by_cases hj : j.val ∈ (P.momentReads t).vec
      · simp only [if_pos hj]
        let s : Fin P.T := Fin.castLE t.isLt.le j
        let k := (p+1)^(P.rank s/2)
        have hm := P.kept_moment_degree_le p q hp t.isLt hkeep hj
        have hnorm : rowL2 (fun i : Fin (n c) => (P.gError n x J.θ s).ofLp ⟨c,i⟩) ≤ B*Y^((k:ℝ)/2) := by
          have hG := J.g_error s j.isLt
          have hG' : ‖P.gError n x J.θ s‖ ≤ B*Y^((k:ℝ)/2) := by simpa only [k,Nat.cast_pow,Nat.cast_add,Nat.cast_one] using hG
          exact (class_rowL2_le n c _).trans hG'
        by_cases hr : 2 ≤ r
        · have hr₁ : (0:ℝ) < r := by exact_mod_cast (show 0 < r by omega)
          have hβ' : β*((k:ℝ)/2) ≤ 1/(r:ℝ) := by
            have hpow : (r:ℝ)*(k:ℝ)*β ≤ 2 := by
              rw [← Nat.cast_mul]
              exact P.degree_mul_exponent_le p q hm
            apply (le_div_iff₀ hr₁).2
            nlinarith only [hpow]
          refine (lpAvg_le_euclidean _ r hr).trans ((mul_le_mul_of_nonneg_left hnorm (by positivity)).trans ?_)
          exact normalized_error_budget (minDim n) (n c) Y β γ B η k r hn.one_le
            (hn.lower c) hY hYb hγ (min_le_left _ _) hB.le (Nat.one_le_pow' _ _) hr₁ hβ' hcap
        · have hrr : r=1 := by
            unfold r at hr ⊢
            omega
          have hs := (hp.moment_vec t t.isLt j hj).1
          have hrd := P.rank_lt_depth p q hp hs
          change P.rank s < P.depth at hrd
          have hβ' : β*((k:ℝ)/2) ≤ 1/2 := by
            have he : (k:ℝ) ≤ ((p:ℝ)+1)^(P.depth/2) := by
              exact_mod_cast Nat.pow_le_pow_right (Nat.succ_pos p) (by omega :
                P.rank s/2 ≤ P.depth/2)
            have hb := mul_le_mul hβA he (by positivity) (by positivity)
            rw [one_div_mul_cancel (by positivity : ((p:ℝ)+1)^(P.depth/2) ≠ 0)] at hb
            linarith only [hb]
          rw [hrr]
          refine (lpAvg_one_le_rms (hn.pos c) _).trans ((div_le_div_of_nonneg_right hnorm (Real.sqrt_nonneg _)).trans ?_)
          have hBudget := normalized_error_budget (minDim n) (n c) Y β γ B η k 2 hn.one_le
            (hn.lower c) hY hYb hγ (min_le_left _ _) hB.le (Nat.one_le_pow' _ _) two_pos hβ' hcap
          simpa only [div_eq_mul_inv,Real.sqrt_eq_rpow,Real.rpow_neg (Nat.cast_nonneg (n c)),mul_comm] using hBudget
      · simpa only [if_neg hj,hconst,abs_zero] using hη.le
  have hf : Limits.PseudoLipschitz f L p := hL.moment_pl t t.isLt
  have hMean := pl_average_uniform (hn.pos c) hL.L_nonneg hM₀ hη.le hη₁ hf g e hgp hep
  have hact (i : Fin (n c)) : f (g i+e i) =
      P.spec.ψ t (fun j => outMoment P.spec n x.1 j)
        (history P.spec c (execute P.spec n x.1 t.val) i) := by
    unfold f g e
    simp only [Pi.add_apply,Fin.append_left,Fin.append_right,Pi.zero_apply,add_zero]
    refine hp.moment t t.isLt _ _ _ _ ?_ ?_
    · intro j hj
      simp only [momPrefix,dif_pos (j.isLt.trans t.isLt)]
      exact J.actual_mu (Fin.castLE t.isLt.le j) j.isLt
        ((P.kept_moment_closed p q hp).2.1 t t.isLt hkeep j hj)
    · intro j hj
      have hc' := (hp.moment_vec t t.isLt j hj).2.2
      simp only [v,if_pos hj,P.fitted_gError_coord n x J.θ t.isLt.le j c hc' i]
      ring
  have hpred' (i : Fin (n c)) : f (g i) = P.rowMoment J.θ (P.gaussianRow n x c i) t := by
    simp only [f,g,rowMoment,Fin.append_left,Fin.append_right]
    refine hp.moment t t.isLt _ _ _ _ (fun _ _ => rfl) ?_
    intro j hj
    simp only [v,if_pos hj,if_pos (hp.moment_vec t t.isLt j hj).2.2]
  simp_rw [hact,hpred'] at hMean
  rw [← outMoment_eq] at hMean
  have hM' : |outMoment P.spec n x.1 t-P.rowAverage n x c (fun z => P.rowMoment J.θ z t)| ≤ 1 := by
    refine hMean.trans ?_
    change C₀*η ≤ 1
    exact mul_inv_le_one_of_le₀ (le_add_of_nonneg_left zero_le_one) (by positivity)
  have hA' := (abs_add_le (outMoment P.spec n x.1 t-P.rowAverage n x c (fun z => P.rowMoment J.θ z t))
    (P.rowAverage n x c (fun z => P.rowMoment J.θ z t)-P.rowMean c (fun z => P.rowMoment J.θ z t)))
  rw [sub_add_sub_cancel] at hA'
  have hT := (abs_add_le (outMoment P.spec n x.1 t-P.rowMean c (fun z => P.rowMoment J.θ z t))
    (P.rowMean c (fun z => P.rowMoment J.θ z t)))
  rw [sub_add_cancel] at hT
  have hM'' := (hg.2.1.moment J.θ J.bound t hkeep).trans hδ
  linarith only [hT,hA',hM',hM'']

end TensorEngine.VardimReal.BetaStar.Program
