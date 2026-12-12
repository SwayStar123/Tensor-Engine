import TensorEngine.Proofs.VardimRate.BetaStar.FitMomentBound
import TensorEngine.Proofs.VardimRate.BetaStar.FitRadiusBound
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderWeighted
import TensorEngine.Proofs.VardimRate.BetaStar.ReverseBasis
import TensorEngine.Proofs.VardimRate.BetaStar.OutputFitBounds

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The empty prefix fits with zero parameters. -/
theorem fit_empty (n : C → ℕ) (x : P.Sample n) (p : ℕ) (R : ℝ) (K : P.Radii R) (Y : ℝ) :
    Nonempty (P.RawFit n x p K 1 Y 0) := by
  let θ : P.Params := ⟨0, 0, 0⟩
  refine ⟨{ θ := θ
            prefix_bound := ?_
            bound := ?_
            actual_a := ?_
            actual_mu := ?_
            stein := ?_
            first_error := ?_
            g_error := ?_
            h_error := ?_
            padding_h := ?_
            padding_g := ?_ }⟩
  · intro t ht
    exact ⟨fun r _ hr => (Nat.not_lt_zero r.val (hr.trans_le ht)).elim,
      fun r hr => (Nat.not_lt_zero r.val (hr.trans_le ht)).elim⟩
  · exact ⟨fun _ _ => ⟨by simpa [θ] using (K.positive P.T).le,
                       by simpa [θ] using (K.positive P.T).le⟩,
            fun _ => by simpa [θ] using (K.positive P.T).le⟩
  · exact fun t _ ht => (Nat.not_lt_zero t.val ht).elim
  all_goals exact fun t ht => (Nat.not_lt_zero t.val ht).elim

/-- Extend the fit by one query, tracking the fresh, reversed and reused directions. -/
theorem fit_step (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) (s : ℕ) (hs : s < P.T)
    (B : ℝ) (hB : 0 < B) :
    ∃ B' > (0 : ℝ), ∃ γ > (0 : ℝ), ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 0 < δ → δ ≤ 1 → 1 ≤ Y →
        Y ≤ γ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) →
        P.Good n x p q (K.radius P.T) M δ Y →
        P.RawFit n x p K B Y s → Nonempty (P.RawFit n x p K B' Y (s+1)) := by
  classical
  let t : Fin P.T := ⟨s,hs⟩
  let β := exponent P.depth p (P.outDegree p q)
  let K₀ := K.radius P.T
  obtain ⟨γm,hγm,hγm₁,hm⟩ := P.fit_moment_radius p q hp R K M B hB t
  obtain ⟨γh,hγh,hγh₁,hh⟩ := P.fit_input_radius p q hp R hR K M B hB t
  have hErr : ∃ D > (0:ℝ), ∀ n (x : P.Sample n) (δ Y : ℝ), 1 ≤ Y →
      P.EnvelopeGood n x p q K₀ M δ Y → ∀ J : P.RawFit n x p K B Y s,
        ‖P.hError n x J.θ t‖ ≤ D*Y^(((p+1:ℕ)^((P.rank t+1)/2):ℝ)/2) := by
    by_cases ht : t.val ∈ P.steps
    · exact P.fit_input_l2 p q hp R K M B hB t ht
    · refine ⟨1,one_pos,fun n x δ Y hY _ J => ?_⟩
      rw [P.padding_hError_zero p q hp n x J.θ t ht,norm_zero]
      positivity
  have hCross : ∃ D > (0:ℝ), ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 1 ≤ Y → Y ≤ (minDim n:ℝ)^β →
      P.EnvelopeGood n x p q K₀ M δ Y → ∀ (J : P.RawFit n x p K B Y s) (r : Fin P.T),
        |⟪P.G n x r,P.hError n x J.θ t⟫_ℝ| /Real.sqrt (n (P.spec.source (P.spec.mat t))) ≤
          D*Y^(((p+1:ℕ)^(P.rank t/2):ℝ)/2) := by
    by_cases ht : t.val ∈ P.steps
    · exact P.fit_input_cross p q hp R hR K M B hB t ht
    · refine ⟨1,one_pos,fun n _ x δ Y hY _ _ J r => ?_⟩
      rw [P.padding_hError_zero p q hp n x J.θ t ht,inner_zero_right,abs_zero,zero_div]
      positivity
  obtain ⟨Dh,hDh,hErr⟩ := hErr
  obtain ⟨Dg,hDg,hCross⟩ := hCross
  let C := (P.T:ℝ)*(K₀*B+M+Dg+(2*(P.T:ℝ)+1)*K₀*M)
  let B' := 1+B+Dh+C
  have hK₀ : 0 < K₀ := K.positive P.T
  have hC : 0 ≤ C := by unfold C; positivity
  refine ⟨B',by unfold B'; positivity,min γm γh,lt_min hγm hγh,?_⟩
  intro n hn x δ Y hδ hδ₁ hY hYU hg J
  let θ := J.θ
  let a (r : Fin P.T) := (P.queries n).entry (P.inputs n x.1) t r
  let c := P.spec.inputClass t
  let w := n (P.spec.source (P.spec.mat t))
  let ratio := (n c:ℝ)/w
  let ρ := VardimRate.minimumRatios n
  let v (r : Fin P.T) := ratio*P.rowMean c (fun z => z r*P.rowH θ z t)
  let μ := if P.keptMoment t then outMoment P.spec n x.1 t else 0
  have hpow : 0 ≤ (minDim n:ℝ)^β := Real.rpow_nonneg (by positivity) _
  have hYm : Y ≤ γm*(minDim n:ℝ)^β :=
    hYU.trans (mul_le_mul_of_nonneg_right (min_le_left _ _) hpow)
  have hYh : Y ≤ γh*(minDim n:ℝ)^β :=
    hYU.trans (mul_le_mul_of_nonneg_right (min_le_right _ _) hpow)
  have hY' : Y ≤ (minDim n:ℝ)^β :=
    hYh.trans (mul_le_of_le_one_left hpow hγh₁)
  have hw₀ : (0:ℝ) < w := by exact_mod_cast hn.pos _
  have hR₀ : 0 < R := zero_lt_one.trans_le hR
  have hratio : 1/R ≤ ratio := by
    apply (le_div_iff₀ hw₀).2
    have h := (hn.upper (P.spec.source (P.spec.mat t))).trans
      (mul_le_mul_of_nonneg_left (hn.lower c) hR₀.le)
    have h' := (div_le_iff₀ hR₀).2 (by simpa only [mul_comm] using h)
    simpa only [one_div_mul_eq_div] using h'
  have hratio' : ratio ≤ R := (div_le_iff₀ hw₀).2
    ((hn.upper c).trans (mul_le_mul_of_nonneg_left (hn.lower _) hR₀.le))
  have hscale : P.spec.hatScale ρ t = ratio := by
    unfold ρ ratio Spec.hatScale VardimRate.minimumRatios
    have hν : 0 < minDim n := (lt_inf'_iff _).2 fun c _ => hn.pos c
    rw [div_div_div_cancel_right₀ (by exact_mod_cast hν.ne')]
  have hMask (r : Fin P.T) (hr : r ∈ P.opposite t) :
      P.rowMean c (fun z => z r*P.rowH θ z t) = ∫ z, z r*P.rowH θ z t ∂Programs.stdPi P.T := by
    unfold rowMean
    apply integral_congr_ae
    refine ae_of_all _ fun z => ?_
    have hc : P.spec.outputClass r = c := (P.reverse_classes hr).2
    change P.mask c z r * P.rowH θ (P.mask c z) t = z r * P.rowH θ z t
    rw [show P.mask c z r = z r from if_pos hc]
    exact congrArg (z r * ·) ((P.row_class_local θ _ _ t).2 (fun i hi => if_pos hi))
  obtain ⟨D,hD,hSol⟩ := P.stein_step p q hp t K₀ R hK₀ hR
  obtain ⟨g,_,hg'⟩ := hSol θ ratio J.bound hratio hratio'
  let ΓSet (a : Fin P.T → ℝ) := {D : ℝ | 0 ≤ D ∧ ∃ f : Fin P.T → ℝ,
    (∀ j, |f j| ≤ D) ∧ ∀ r ∈ P.opposite t,
      (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*f i) =
        (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*a i)}
  have gamma :
    ∃ γ : Fin P.T → ℝ, (∀ r ∉ P.opposite t, γ r=0) ∧
      (∀ r ∈ P.opposite t, (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*γ i) = v r) ∧
      (∀ r ∈ P.opposite t, |γ r| ≤ sInf (ΓSet γ)+1) ∧
      (t.val ∉ P.steps → ∀ r, γ r=0) := by
    by_cases ht : t.val ∈ P.steps
    · have hh : ∃ γ : Fin P.T → ℝ, ∀ r ∈ P.opposite t,
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*γ i) = v r :=
        ⟨g,fun r hr => by unfold v; rw [hMask r hr]; exact (hg' r hr).symm⟩
      obtain ⟨g,hzero,heq,hmin⟩ := P.gamma_near_minimum θ t v hh
      exact ⟨g,hzero,heq,hmin,fun h => (h ht).elim⟩
    · have hnonempty : (ΓSet (0 : Fin P.T → ℝ)).Nonempty := by
        refine ⟨0,le_rfl,0,?_,?_⟩ <;> simp
      have hInf : 0 ≤ sInf (ΓSet (0 : Fin P.T → ℝ)) := le_csInf hnonempty (fun _ hs => hs.1)
      refine ⟨0,fun _ _ => rfl,fun r hr => ?_,fun _ _ => ?_,fun _ _ => rfl⟩
      · unfold v rowMean
        simp only [P.rowH_padding p q hp θ _ t ht, mul_zero, integral_zero,
          Pi.zero_apply,sum_const_zero]
      · simpa only [Pi.zero_apply,abs_zero] using add_nonneg hInf zero_le_one
  obtain ⟨γ,hγ₀,hγEq,hγMin,hγPad⟩ := gamma
  let θ' := P.appendParams θ t a γ μ
  have hH (z : Fin P.T → ℝ) : P.rowH θ' z t = P.rowH θ z t :=
    (P.appendParams_rows θ t t z a γ μ).2 le_rfl
  have hμ (z : Fin P.T → ℝ) : P.rowMoment θ' z t = P.rowMoment θ z t := by
    rw [← P.rowMoment_trim θ' t z t le_rfl,P.trim_appendParams,P.rowMoment_trim θ t z t le_rfl]
  have ha' (r : Fin P.T) : θ'.a t r = a r := (P.appendParams_self θ t r a γ μ).1
  have hγ' (r : Fin P.T) : θ'.gamma t r = γ r := (P.appendParams_self θ t r a γ μ).2.1
  have hμ' : θ'.mu t = μ := (P.appendParams_self θ t t a γ μ).2.2
  have hprefix : P.PrefixBound θ' t (K.radius t) := by
    obtain ⟨hA,hM⟩ := J.prefix_bound t le_rfl
    exact ⟨fun r s hr => by
      rw [(P.appendParams_of_lt θ t r s hr a γ μ).1,(P.appendParams_of_lt θ t r s hr a γ μ).2.1]
      exact hA r s hr,fun r hr => by
        rw [(P.appendParams_of_lt θ t r r hr a γ μ).2.2]
        exact hM r hr⟩
  have hEqq (r : Fin P.T) (b : Fin P.T → ℝ) :
      (∑ i ∈ P.opposite t, (if r ≤ i then θ'.a i r else 0)*b i) =
        ∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*b i := by
    exact sum_congr rfl fun i hi => by rw [(P.appendParams_of_lt θ t i r
      ((mem_filter.mp hi).2.1) a γ μ).1]
  have hEqγ (r : Fin P.T) :
      (∑ i ∈ P.opposite t, (if r ≤ i then θ'.a i r else 0)*θ'.gamma t i) =
        ∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*γ i := by
    simp_rw [hγ']
    exact hEqq r γ
  have hΓSet :
      {D : ℝ | 0 ≤ D ∧ ∃ b : Fin P.T → ℝ, (∀ i, |b i| ≤ D) ∧ ∀ r ∈ P.opposite t,
        (∑ i ∈ P.opposite t, (if r ≤ i then θ'.a i r else 0)*b i) =
          (∑ i ∈ P.opposite t, (if r ≤ i then θ'.a i r else 0)*θ'.gamma t i)} = ΓSet γ := by
    ext D
    simp only [Set.mem_setOf_eq,ΓSet,hEqγ,hEqq]
  have hNext : P.PrefixBound θ' (t.val+1) (K.radius (t.val+1)) := by
    apply K.step θ' t hprefix
    · simp_rw [hμ',rowMean,hμ]
      by_cases hh : P.keptMoment t
      · simpa only [μ,if_pos hh,rowMean] using hm n hn x δ Y hδ₁ hY hYm hg J hh
      · simp only [μ,if_neg hh,abs_zero]
        exact add_nonneg (by norm_num) (abs_nonneg _)
    · intro r
      simp only [ha']
      simp_rw [rowMean,hH]
      exact hh n hn x δ Y hδ₁ hY hYh hg J r
    · refine ⟨ratio, hratio,hratio',fun r hr => ?_⟩
      rw [hEqγ,hγEq r hr]
      simp only [v,rowMean,hH,c]
    · intro r hr
      rw [hΓSet,hγ']
      exact hγMin r hr
    · intro r hr
      rw [hγ']
      exact hγ₀ r hr
  have hBd : θ'.Bounded K₀ := by
    have hK := K.mono (Nat.succ_le_of_lt t.isLt)
    have hz (r : Fin P.T) (hr : ¬r.val < t.val+1) :
        ¬r<t ∧ r≠t := by
      refine ⟨fun h => hr (Nat.lt_trans (show r.val < t.val from h) (Nat.lt_succ_self _)),?_⟩
      intro h
      subst r
      exact hr (Nat.lt_succ_self _)
    refine ⟨fun r j => ?_,fun r => ?_⟩
    · by_cases hr : r.val < t.val+1
      · exact ⟨(hNext.1 _ _ hr).1.trans hK,(hNext.1 _ _ hr).2.trans hK⟩
      · simp [θ',appendParams,(hz r hr).1,(hz r hr).2,hK₀.le]
    · by_cases hr : r.val < t.val+1
      · exact (hNext.2 _ hr).trans hK
      · simp [θ',appendParams,(hz r hr).1,(hz r hr).2,hK₀.le]
  have hAn (r : Fin P.T) (hr : r ≤ t) (j : Fin P.T) :
      θ'.a r j = if r=j then (P.queries n).diag (P.inputs n x.1) r
        else if j ∈ P.same r then (P.queries n).coeff (P.inputs n x.1) r j else 0 := by
    rcases lt_or_eq_of_le hr with hr|rfl
    · rw [(P.appendParams_of_lt θ t r j hr a γ μ).1]
      exact J.actual_a r j hr
    · rw [ha']
      simp only [a,Queries.entry,Fin.val_inj,← P.same_iff_prev n]
  have hStein : P.SteinAt ρ θ' t := by
    intro r hr
    rw [hscale,hEqγ,hγEq r hr]
    simp only [v,hMask r hr,hH]
  have hPrevG (r : Fin P.T) (hr : r < t) : P.gError n x θ' r = P.gError n x θ r := by
    unfold gError
    have he (z : Fin P.T → ℝ) : P.rowG θ' z r = P.rowG θ z r :=
      (P.appendParams_rows θ t r z a γ μ).1 hr
    simp only [he]
  have hPrevH (r : Fin P.T) (hr : r ≤ t) : P.hError n x θ' r = P.hError n x θ r := by
    unfold hError
    have he (z : Fin P.T → ℝ) : P.rowH θ' z r = P.rowH θ z r :=
      (P.appendParams_rows θ t r z a γ μ).2 hr
    simp only [he]
  have hGrowH (r : Fin P.T) (hr : r.val < s+1) (hsteps : r.val ∈ P.steps) :
      ‖P.hError n x θ' r‖ ≤ B'*Y^(((p+1:ℕ)^((P.rank r+1)/2):ℝ)/2) := by
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with hl|he
    · rw [hPrevH r hl.le]
      exact (J.h_error r hl hsteps).trans (mul_le_mul_of_nonneg_right
        (by unfold B'; linarith) (by positivity))
    · have e : r = t := Fin.ext he
      subst r
      rw [hPrevH t le_rfl]
      exact (hErr n x δ Y hY hg.1 J).trans (mul_le_mul_of_nonneg_right
        (by unfold B'; linarith) (by positivity))
  have hGrowG (r : Fin P.T) (hr : r.val < s+1) :
      ‖P.gError n x θ' r‖ ≤ B'*Y^(((p+1:ℕ)^(P.rank r/2):ℝ)/2) := by
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with hl|he
    · rw [hPrevG r hl]
      exact (J.g_error r hl).trans (mul_le_mul_of_nonneg_right (by unfold B'; linarith) (by positivity))
    · have e : r = t := Fin.ext he
      subst r
      refine (P.fit_output_l2 p q hp n hn.pos x θ' K₀ M δ Y B Dg hK₀.le hM.le hB.le hDg.le hY
        hBd hg.2.2 t hAn hStein (fun j hj => ?_) (fun j hj => ?_)).trans ?_
      · have hlt : j < t := (mem_filter.mp hj).2.1
        rw [hPrevH j hlt.le]
        by_cases hstep : j.val ∈ P.steps
        · exact J.h_error j hlt hstep
        · rw [J.padding_h j hlt hstep,norm_zero]
          positivity
      · rw [hPrevH t le_rfl]
        exact hCross n hn x δ Y hY hY' hg.1 J j
      · exact mul_le_mul_of_nonneg_right (by unfold B'; linarith) (by positivity)
  refine ⟨⟨θ', ?_, hBd, ?_, ?_, ?_, ?_, hGrowG, hGrowH, ?_, ?_⟩⟩
  · intro r hr
    rcases lt_or_eq_of_le hr with h|h
    · have hp₀ := J.prefix_bound r (Nat.le_of_lt_succ h)
      exact ⟨fun i j hi => by
        have hh : i<t := hi.trans_le (Nat.le_of_lt_succ h)
        rw [(P.appendParams_of_lt θ t i j hh a γ μ).1,(P.appendParams_of_lt θ t i j hh a γ μ).2.1]
        exact hp₀.1 i j hi,fun i hi => by
          rw [(P.appendParams_of_lt θ t i i (hi.trans_le (Nat.le_of_lt_succ h)) a γ μ).2.2]
          exact hp₀.2 i hi⟩
    · subst r
      exact hNext
  · intro r j hr
    exact hAn r (Nat.le_of_lt_succ hr) j
  · intro r hr hkeep
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with hl|he
    · rw [(P.appendParams_of_lt θ t r r hl a γ μ).2.2]
      exact J.actual_mu r hl hkeep
    · have e : r=t := Fin.ext he
      subst r
      rw [hμ']
      exact if_pos hkeep
  · intro r hr
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with hl|he
    · exact P.appendParams_stein ρ θ t r hl a γ μ (J.stein r hl)
    · rwa [show r=t from Fin.ext he]
  · intro r hr hr0
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with hl|he
    · rw [hPrevG r hl]
      exact J.first_error r hl hr0
    · have e : r=t := Fin.ext he
      subst r
      exact P.fit_first_output_zero p q hp n hn.pos x θ' t hr0 hAn hStein
  · intro r _ hPad
    exact P.padding_hError_zero p q hp n x θ' r hPad
  · intro r hr hPad
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with hl|he
    · rw [hPrevG r hl]
      exact J.padding_g r hl hPad
    · have e : r=t := Fin.ext he
      subst r
      exact P.fit_padding_output_zero p q hp n x θ' t hPad (hAn t le_rfl)
        (fun j => (hγ' j).trans (hγPad hPad j))

/-- The forward induction constructs one causal fit with unnormalized row errors. -/
theorem fit_raw (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) :
    ∃ B > (0 : ℝ), ∃ γ > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 0 < δ → δ ≤ 1 → 1 ≤ Y →
        Y ≤ γ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) →
        P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.RawFit n x p K B Y P.T) := by
  suffices h : ∀ s ≤ P.T, ∃ B > (0 : ℝ), ∃ γ > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 0 < δ → δ ≤ 1 → 1 ≤ Y →
        Y ≤ γ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) →
        P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.RawFit n x p K B Y s) from
    h P.T le_rfl
  intro s hs
  induction s with
  | zero => exact ⟨1, zero_lt_one, 1, zero_lt_one, fun n _ x _ Y _ _ _ _ _ => P.fit_empty n x p R K Y⟩
  | succ s ih =>
    obtain ⟨B, hB, γ, hγ, h⟩ := ih (Nat.le_of_succ_le hs)
    obtain ⟨B', hB', γ', hγ', h'⟩ := P.fit_step p q hp hD R hR K M hM s hs B hB
    refine ⟨B', hB', min γ γ', lt_min hγ hγ', fun n hn x δ Y hd hd1 hY hYU hg => ?_⟩
    have hnonneg : 0 ≤ (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) :=
      Real.rpow_nonneg (by positivity) _
    obtain ⟨J⟩ := h n hn x δ Y hd hd1 hY
      (hYU.trans (mul_le_mul_of_nonneg_right (min_le_left _ _) hnonneg)) hg
    exact h' n hn x δ Y hd hd1 hY
      (hYU.trans (mul_le_mul_of_nonneg_right (min_le_right _ _) hnonneg)) hg J

end TensorEngine.VardimReal.BetaStar.Program
