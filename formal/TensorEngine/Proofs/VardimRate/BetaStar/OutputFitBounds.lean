import TensorEngine.Proofs.VardimRate.BetaStar.RemainderReconstruction

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Uniform coefficient control for the three projection terms of the inverse-free identity. -/
theorem projection_terms_bound (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (p q : ℕ)
    (K M δ Y : ℝ) (hM : 0 ≤ M) (hK : 0 ≤ K) (hθ : θ.Bounded K)
    (hg : P.FluctuationGood n x p q K M δ Y) (t s : Fin P.T) (hs : s ∈ P.opposite t)
    (hA : ∀ j : Fin P.T, θ.a t j = if t=j then (P.queries n).diag (P.inputs n x.1) t
      else if j ∈ P.same t then (P.queries n).coeff (P.inputs n x.1) t j else 0) :
    |P.projectionTerms n x t s| ≤ (2*(P.T:ℝ)+1)*K*M*Real.sqrt Y := by
  let Q := P.queries n
  let h := P.inputs n x.1
  let u := Q.unit h
  let G := P.G n x
  have hsQ := Q.mem_prev_reverse.mp ((P.opposite_iff_prev n t s).1 hs)
  have hdiag : |Q.diag h t| ≤ K := by simpa only [hA t,if_pos rfl,if_true] using (hθ.1 t t).1
  have ha (r : ℕ) (hr : r ∈ Q.prev t false) : |Q.coeff h t r| ≤ K := by
    have hl : r < t.val := (Q.mem_prev_same.mp hr).1
    let j : Fin P.T := ⟨r,hl.trans t.isLt⟩
    have hj := (P.same_iff_prev n t j).2 hr
    have hne : t ≠ j := fun h => hl.ne' (congrArg Fin.val h)
    simpa only [hA j,if_neg hne,if_pos hj,j] using (hθ.1 t j).1
  have hrSame (r : ℕ) (hr : r ∈ Q.prev s true) : r ∈ Q.prev t false := by
    obtain ⟨hrs,hrk,hrt⟩ := Q.mem_prev_reverse.mp hr
    have hor : Q.tr r = Q.tr t := Queries.bool_same_of_ne _ _ _ hrt hsQ.2.2.symm
    exact Q.mem_prev_same.mpr ⟨hrs.trans hsQ.1,hrk.trans hsQ.2.1,hor⟩
  have h₁ :
      |∑ r ∈ Q.prev s true,Q.coeff h t r*⟪u r,G s⟫_ℝ| ≤ (P.T:ℝ)*K*M*Real.sqrt Y := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ r ∈ Q.prev s true, K*(M*Real.sqrt Y) := by
        refine sum_le_sum fun r hr => ?_
        have hj : r < P.T := (Q.mem_prev_reverse.mp hr).1.trans s.isLt
        have hJ : (⟨r,hj⟩ : Fin P.T) ∈ P.opposite s := (P.opposite_iff_prev n s _).2 hr
        rw [abs_mul]
        exact mul_le_mul (ha r (hrSame r hr)) (hg.projection_earlier t s hs ⟨r,hj⟩ hJ)
          (abs_nonneg _) hK
      _ = ((Q.prev s true).card:ℝ)*(K*(M*Real.sqrt Y)) := by rw [sum_const,nsmul_eq_mul]
      _ ≤ _ := by
        have hcard : (Q.prev s true).card ≤ P.T := by
          unfold Q Queries.prev
          exact (card_filter_le _ _).trans (by simpa using s.isLt.le)
        have hC : ((Q.prev s true).card:ℝ) ≤ P.T := by exact_mod_cast hcard
        exact (mul_le_mul_of_nonneg_right hC (by positivity)).trans_eq (by ring)
  have h₂ :
      |∑ r ∈ (Q.prev t false).filter (s.val < ·),Q.coeff h t r*⟪u s,G r⟫_ℝ| ≤
        (P.T:ℝ)*K*M*Real.sqrt Y := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ r ∈ (Q.prev t false).filter (s.val < ·), K*(M*Real.sqrt Y) := by
        refine sum_le_sum fun r hr => ?_
        obtain ⟨hr,hsr⟩ := mem_filter.mp hr
        have ht' : r < t.val := (Q.mem_prev_same.mp hr).1
        let j : Fin P.T := ⟨r,ht'.trans t.isLt⟩
        have hj : j ∈ insert t (P.same t) := mem_insert_of_mem ((P.same_iff_prev n t j).2 hr)
        rw [abs_mul]
        exact mul_le_mul (ha r hr) (hg.projection_later t s hs j hj hsr) (abs_nonneg _) hK
      _ = (((Q.prev t false).filter (s.val < ·)).card:ℝ)*(K*(M*Real.sqrt Y)) := by rw [sum_const,nsmul_eq_mul]
      _ ≤ _ := by
        have hcard : ((Q.prev t false).filter (s.val < ·)).card ≤ P.T := by
          apply (card_filter_le _ _).trans
          unfold Q Queries.prev
          exact (card_filter_le _ _).trans (by simpa using t.isLt.le)
        have hC : (((Q.prev t false).filter (s.val < ·)).card:ℝ) ≤ P.T := by exact_mod_cast hcard
        exact (mul_le_mul_of_nonneg_right hC (by positivity)).trans_eq (by ring)
  have h₃ : |Q.diag h t*⟪u s,G t⟫_ℝ| ≤ K*M*Real.sqrt Y := by
    rw [abs_mul,mul_assoc]
    exact mul_le_mul hdiag (hg.projection_later t s hs t (mem_insert_self _ _) hsQ.1)
      (abs_nonneg _) hK
  unfold projectionTerms
  refine (abs_add_le _ _).trans ((add_le_add h₁ ((abs_add_le _ _).trans (add_le_add h₂ h₃))).trans_eq ?_)
  ring

/-- The first true MatMul is exact; any earlier reverse slots are zero padding. -/
theorem fit_first_output_zero (p q : ℕ) (hp : P.Valid p q) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (x : P.Sample n) (θ : P.Params) (t : Fin P.T) (ht : P.rank t=0)
    (hA : ∀ r ≤ t, ∀ s : Fin P.T,
      θ.a r s = if r=s then (P.queries n).diag (P.inputs n x.1) r
        else if s ∈ P.same r then (P.queries n).coeff (P.inputs n x.1) r s else 0)
    (hS : P.SteinAt (VardimRate.minimumRatios n) θ t) : P.gError n x θ t = 0 := by
  have hPad (s : Fin P.T) (hs : s ∈ P.opposite t) : s.val ∉ P.steps := by
    intro he
    have hlt := P.rank_lt s t he (mem_filter.mp hs).2.1
    omega
  rw [P.output_fit_identity n hn x θ t hA hS]
  have hz₁ : (∑ s ∈ P.opposite t, θ.gamma t s • P.hError n x θ s) = 0 := by
    exact sum_eq_zero fun s hs => by rw [P.padding_hError_zero p q hp n x θ s (hPad s hs),smul_zero]
  have hz₂ (s : Fin P.T) (hs : s ∈ P.opposite t) :
      (P.queries n).unit (P.inputs n x.1) s = 0 := by
    have hh : P.inputs n x.1 s = 0 := by
      have hh (i : ℕ) : input P.spec n (execute P.spec n x.1 s.val) i = 0 :=
        hp.padding s s.isLt (hPad s hs) _ _
      unfold inputs
      simp_rw [hh]
      apply WithLp.ofLp_injective 2
      funext i
      simp [embed]
    rw [(P.queries n).unit_eq_normalize,hh]
    simp [Queries.project]
  rw [hz₁,zero_add]
  exact sum_eq_zero fun s hs => by rw [hz₂ s hs,smul_zero]

/-- Current output error is bounded by the earlier H-errors and the two kinds of scalar fluctuation. -/
theorem fit_output_l2 (p q : ℕ) (hp : P.Valid p q) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (x : P.Sample n) (θ : P.Params) (K M δ Y B A : ℝ) (hK : 0 ≤ K) (hM : 0 ≤ M) (hB : 0 ≤ B)
    (hA₀ : 0 ≤ A) (hY : 1 ≤ Y) (hθ : θ.Bounded K)
    (hg : P.FluctuationGood n x p q K M δ Y) (t : Fin P.T)
    (ha : ∀ r ≤ t, ∀ s : Fin P.T, θ.a r s =
      if r=s then (P.queries n).diag (P.inputs n x.1) r
      else if s ∈ P.same r then (P.queries n).coeff (P.inputs n x.1) r s else 0)
    (hs : P.SteinAt (VardimRate.minimumRatios n) θ t)
    (he : ∀ r ∈ P.opposite t, ‖P.hError n x θ r‖ ≤ B*Y^(((p+1:ℕ)^((P.rank r+1)/2):ℝ)/2))
    (hc : ∀ s ∈ P.opposite t,
      |⟪P.G n x s,P.hError n x θ t⟫_ℝ| /Real.sqrt (n (P.spec.source (P.spec.mat t))) ≤
        A*Y^(((p+1:ℕ)^(P.rank t/2):ℝ)/2)) :
    ‖P.gError n x θ t‖ ≤
      ((P.T:ℝ)*(K*B+M+A+(2*(P.T:ℝ)+1)*K*M))*Y^(((p+1:ℕ)^(P.rank t/2):ℝ)/2) := by
  let Q := P.queries n
  let u := Q.unit (P.inputs n x.1)
  let e := (p+1)^(P.rank t/2)
  let W := Y^((e:ℝ)/2)
  let J := (2*(P.T:ℝ)+1)*K*M
  have hY₀ : 0 ≤ Y := zero_le_one.trans hY
  have hW : 0 ≤ W := Real.rpow_nonneg hY₀ _
  have hW' : Real.sqrt Y ≤ W := by
    rw [Real.sqrt_eq_rpow]
    have he : (1:ℝ) ≤ e := by exact_mod_cast Nat.one_le_pow' (P.rank t/2) p
    exact Real.rpow_le_rpow_of_exponent_le hY (by linarith)
  have hC : ((P.opposite t).card:ℝ) ≤ P.T := by
    exact_mod_cast ((card_le_univ _).trans_eq (Fintype.card_fin P.T))
  have hprev (r : Fin P.T) (hr : r ∈ P.opposite t) : ‖P.hError n x θ r‖ ≤ B*W := by
    by_cases hstep : r.val ∈ P.steps
    · refine (he r hr).trans (mul_le_mul_of_nonneg_left ?_ hB)
      apply Real.rpow_le_rpow_of_exponent_le hY
      have hh := P.rank_lt r t hstep (mem_filter.mp hr).2.1
      have hd : (p+1)^((P.rank r+1)/2) ≤ e := Nat.pow_le_pow_right (Nat.succ_pos _) (by omega)
      exact div_le_div_of_nonneg_right (by exact_mod_cast hd) (by positivity)
    · rw [P.padding_hError_zero p q hp n x θ r hstep,norm_zero]
      positivity
  have hsmall (s : Fin P.T) (hst : s ∈ P.opposite t) :
      |P.steinSampleError n x θ t s-P.projectionTerms n x t s| ≤ (M+A+J)*W := by
    have hG := hg.stein_fluctuation θ hθ t s hst
    have hP := P.projection_terms_bound n x θ p q K M δ Y hM hK hθ hg t s hst (ha t le_rfl)
    have hInner : |⟪P.G n x s,P.hError n x θ t⟫_ℝ/Real.sqrt (n (P.spec.source (P.spec.mat t)))| ≤ A*W := by
      rw [abs_div,abs_of_nonneg (Real.sqrt_nonneg _)]
      simpa only [W,e,Nat.cast_pow] using hc s hst
    let c := P.spec.inputClass t
    let d := Real.sqrt (n (P.spec.source (P.spec.mat t)))
    let base := (n c/d) * (P.rowAverage n x c (fun z => z s * P.rowH θ z t) -
      P.rowMean c (fun z => z s * P.rowH θ z t))
    let inn := ⟪P.G n x s,P.hError n x θ t⟫_ℝ/d
    let proj := P.projectionTerms n x t s
    change |base + inn - proj| ≤ _
    have hh := (abs_sub (base+inn) proj).trans (add_le_add (abs_add_le base inn) le_rfl)
    refine hh.trans ((add_le_add (add_le_add hG hInner) hP).trans ?_)
    have t₁ := mul_le_mul_of_nonneg_left hW' hM
    have t₂ := mul_le_mul_of_nonneg_left hW' (show 0 ≤ J by
      unfold J
      positivity)
    unfold J at t₂
    unfold J
    nlinarith only [t₁,t₂]
  have hun (s : Fin P.T) : ‖u s‖ ≤ 1 := by
    by_cases h : u s = 0
    · simp [h]
    · exact (Q.norm_unit_of_ne_zero _ _ h).le
  rw [P.output_fit_identity n hn x θ t ha hs]
  refine (norm_add_le _ _).trans ((add_le_add (norm_sum_le _ _) (norm_sum_le _ _)).trans ?_)
  have hB' : ∑ r ∈ P.opposite t, ‖θ.gamma t r • P.hError n x θ r‖ ≤ (P.T:ℝ)*(K*B*W) := by
    refine (sum_le_sum (g := fun _ => K*B*W) fun r hr => ?_).trans ?_
    · rw [norm_smul,Real.norm_eq_abs, mul_assoc]
      exact mul_le_mul (hθ.1 t r).2 (hprev r hr) (norm_nonneg _) hK
    · rw [sum_const,nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right hC (by positivity)
  have hS' : (∑ s ∈ P.opposite t,
        ‖(P.steinSampleError n x θ t s-P.projectionTerms n x t s) • u s‖) ≤
      (P.T:ℝ)*((M+A+J)*W) := by
    refine (sum_le_sum (g := fun _ => (M+A+J)*W) fun s hs => ?_).trans ?_
    · rw [norm_smul,Real.norm_eq_abs]
      exact (mul_le_mul (hsmall s hs) (hun s) (norm_nonneg _) (by
        unfold J
        positivity)).trans_eq
        (by rw [mul_one])
    · rw [sum_const,nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right hC (by
        unfold J
        positivity)
  exact (add_le_add hB' hS').trans_eq (by
    unfold J W e
    push_cast
    ring)

/-- At a padded stage the chosen zero correction and zero input give no output error. -/
theorem fit_padding_output_zero (p q : ℕ) (hp : P.Valid p q) (n : C → ℕ)
    (x : P.Sample n) (θ : P.Params) (t : Fin P.T) (ht : t.val ∉ P.steps)
    (hA : ∀ j : Fin P.T, θ.a t j = if t=j then (P.queries n).diag (P.inputs n x.1) t
      else if j ∈ P.same t then (P.queries n).coeff (P.inputs n x.1) t j else 0)
    (hΓ : ∀ j, θ.gamma t j = 0) : P.gError n x θ t = 0 := by
  have hInp (i : ℕ) : input P.spec n (execute P.spec n x.1 t.val) i = 0 := hp.padding t t.isLt ht _ _
  have hZ : (P.inputs n x.1 t) = 0 := by
    unfold inputs
    simp_rw [hInp]
    apply WithLp.ofLp_injective 2
    funext i
    simp [embed]
  have hA₁ (j : Fin P.T) : θ.a t j = 0 := by
    rw [hA]
    split
    · simp [Queries.diag,Queries.project,hZ]
    · split <;> simp [Queries.coeff,hZ]
  have hOut : P.outputs n x.1 t = 0 := by
    unfold outputs
    rw [hZ]
    simp [Queries.mv]
  have hr (z : Fin P.T → ℝ) : P.rowG θ z t = 0 := by
    rw [P.rowG_eq]
    simp [hats,hA₁,hΓ]
  unfold gError
  simp_rw [hOut,hr]
  apply WithLp.ofLp_injective 2
  funext i
  simp [embed,WithLp.ofLp_sub]

end TensorEngine.VardimReal.BetaStar.Program
