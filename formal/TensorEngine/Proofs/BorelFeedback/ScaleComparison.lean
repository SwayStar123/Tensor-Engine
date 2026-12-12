-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ConditionalParameterBound
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Measurable.ParamEvent

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k n : ℕ} {P : Program M L} {q : StagePolicy L}

def scaleErrorCoefficient (P : Program M L) (k : ℕ) : ℝ :=
  1 + ∑ j ∈ P.same k, (1+|popGram 1 P.freeze (P.pop k).law j k| + |P.coef k j|)

lemma one_le_scaleErrorCoefficient (P : Program M L) (k : ℕ) : 1 ≤ scaleErrorCoefficient P k :=
  le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => by positivity)

/-- The empirical residual square is close to the frozen variance from only retained seed entries. -/
lemma gs_square_error_le_basis (h : Standing P K) (hk : k < K) (E : Fin n → Row k)
    (hspan : ∀ a < k, cls P.mat P.tr a = cls P.mat P.tr k →
      ∃ b : ℕ → ℝ, GenX.xin P.X (P.resampled E) a =
        ∑ j ∈ P.same k, b j • GenX.xin P.X (P.resampled E) j)
    (hGramUnit : IsUnit (gramOn (GenX.xin P.X (P.resampled E)) (P.same k)).det)
    {δ : ℝ} (hδ : 0 ≤ δ) (hδ₁ : δ ≤ 1)
    (hReg : dist (regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E)
      (coefF P.mat P.tr 1 P.freeze (P.pop k).law (popGram 1 P.freeze (P.pop k).law)
        (crossGram 1 P.freeze (P.pop k).law)) ≤ δ)
    (hGram : ∀ j ∈ insert k (P.same k),
      |ip (GenX.xin P.X (P.resampled E) j) (GenX.xin P.X (P.resampled E) k) -
        popGram 1 P.freeze (P.pop k).law j k| ≤ δ) :
    |gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled E)) k ^ 2 - P.pivot k| ≤
      δ * scaleErrorCoefficient P k := by
  classical
  let x := GenX.xin P.X (P.resampled E)
  let Γ (a b : ℕ) := ip (x a) (x b)
  let Γ₀ := popGram 1 P.freeze (P.pop k).law
  let a := regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E
  let a₀ := coefF P.mat P.tr 1 P.freeze (P.pop k).law Γ₀ (crossGram 1 P.freeze (P.pop k).law)
  let c := solveMat Γ (P.same k) (fun j => Γ j k)
  let c₀ := P.coef k
  have hReg' : ‖a-a₀‖ ≤ δ := by simpa only [dist_eq_norm] using hReg
  have hc (j : ℕ) (hj : j ∈ P.same k) : |c j-c₀ j| ≤ δ := by
    have hc := (PiLp.norm_apply_le (a-a₀) (Sum.inl ⟨j,hj⟩)).trans hReg'
    simpa only [PiLp.sub_apply,a,a₀,regCoefN,coefF,regCoef,PiLp.toLp_apply,Sum.elim_inl,
      Real.norm_eq_abs,c,c₀,cReg,solveOn,Program.coef,cStar,Γ,Γ₀,x,Program.same,Program.resampled] using hc
  have hClass : ∀ j ∈ P.same k, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
    fun j hj => (mem_retained_iff.1 hj).imp_right And.left
  have hgs := gsNrm_sq_eq_qF (cls P.mat P.tr) x hClass hspan hGramUnit
  have hpop : P.pivot k = qF (P.same k) k Γ₀ :=
    qStar_eq_qF (memLp_population_inp h k hk)
  rw [hgs,hpop,qF,qF]
  have he {B : ℕ → ℕ → ℝ} :
      (∑ j ∈ range k, solveMat B (P.same k) (fun a => B a k) j * B j k) =
      ∑ j ∈ P.same k, solveMat B (P.same k) (fun a => B a k) j * B j k := by
    symm
    apply sum_subset (fun j hj => mem_range.2 (hClass j hj).1)
    intro j _ hj
    rw [solveMat_of_not_mem hj,zero_mul]
  rw [he,he]
  change |Γ k k - (∑ j ∈ P.same k, c j*Γ j k) -
      (Γ₀ k k - ∑ j ∈ P.same k, c₀ j*Γ₀ j k)| ≤ _
  rw [show Γ k k - (∑ j ∈ P.same k, c j*Γ j k) -
      (Γ₀ k k - ∑ j ∈ P.same k, c₀ j*Γ₀ j k) =
    (Γ k k-Γ₀ k k) - ∑ j ∈ P.same k, (c j*Γ j k-c₀ j*Γ₀ j k) by
      rw [Finset.sum_sub_distrib]; ring]
  let w (j : ℕ) := 1 + abs (Γ₀ j k) + abs (c₀ j)
  let D (j : ℕ) := c j * Γ j k - c₀ j * Γ₀ j k
  have hterm (j : ℕ) (hj : j ∈ P.same k) : abs (D j) ≤ δ * w j := by
    dsimp only [D,w]
    have ht : abs (Γ j k - Γ₀ j k) ≤ δ := hGram j (mem_insert_of_mem hj)
    have hΓ : abs (Γ j k) ≤ 1 + abs (Γ₀ j k) := by
      have hh := abs_add_le (Γ j k - Γ₀ j k) (Γ₀ j k)
      rw [sub_add_cancel] at hh
      exact hh.trans (add_le_add (ht.trans hδ₁) le_rfl)
    rw [show c j * Γ j k - c₀ j * Γ₀ j k =
      (c j - c₀ j) * Γ j k + c₀ j * (Γ j k - Γ₀ j k) by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have hA := mul_le_mul (hc j hj) hΓ (abs_nonneg _) hδ
    have hB := mul_le_mul_of_nonneg_left ht (abs_nonneg (c₀ j))
    linarith
  have hsum : abs ((P.same k).sum D) ≤ δ * ((P.same k).sum w) := by
    rw [Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs D _).trans (Finset.sum_le_sum hterm)
  have hdiag : abs (Γ k k - Γ₀ k k) ≤ δ := hGram k (mem_insert_self _ _)
  change abs (Γ k k - Γ₀ k k - (P.same k).sum D) ≤ δ * scaleErrorCoefficient P k
  refine (abs_sub _ _).trans ((add_le_add hdiag hsum).trans_eq ?_)
  change δ + δ * ((P.same k).sum w) = δ * (1 + (P.same k).sum w)
  ring

lemma gs_square_error_le (h : Standing P K) (hk : k < K) (E : Fin n → Row k)
    (hgood : GoodPrefix P.mat P.tr P.X (P.same k) (P.opposite k) E)
    {δ : ℝ} (hδ : 0 ≤ δ) (hδ₁ : δ ≤ 1)
    (hReg : dist (regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E)
      (coefF P.mat P.tr 1 P.freeze (P.pop k).law (popGram 1 P.freeze (P.pop k).law)
        (crossGram 1 P.freeze (P.pop k).law)) ≤ δ)
    (hGram : ∀ j ∈ insert k (P.same k),
      |ip (GenX.xin P.X (P.resampled E) j) (GenX.xin P.X (P.resampled E) k) -
        popGram 1 P.freeze (P.pop k).law j k| ≤ δ) :
    |gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled E)) k ^ 2 - P.pivot k| ≤
      δ * scaleErrorCoefficient P k :=
  gs_square_error_le_basis h hk E hgood.1 hgood.2.2.1 hδ hδ₁ hReg hGram

/-- Control the scale by the residual-square error and the projection leverage. -/
lemma condScale_error_le (hp : 0 < P.pivot k) (E : Fin n → Row k) (i : Fin n)
    (hgood : GoodPrefix P.mat P.tr P.X (P.same k) (P.opposite k) E)
    {δ : ℝ} (hδ : |gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled E)) k^2 - P.pivot k| ≤ δ) :
    |condScale P.mat P.tr P.X (P.opposite k) E i-Real.sqrt (P.pivot k)| ≤
      δ/Real.sqrt (P.pivot k) +
        gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled E)) k *
          projU (GenX.xin P.X (P.resampled E)) (P.opposite k) i i := by
  let a := gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled E)) k
  let b := Real.sqrt (P.pivot k)
  let ℓ := projU (GenX.xin P.X (P.resampled E)) (P.opposite k) i i
  have ha : 0 ≤ a := Real.sqrt_nonneg _
  have hb : 0 < b := Real.sqrt_pos.2 hp
  have h₀ : 0 ≤ ℓ := projU_diag_nonneg hgood.2.2.2.1 i
  have h₁ : ℓ ≤ 1 := (hgood.2.2.2.2.2 i).le
  have hq : |a-b| ≤ δ/b := by
    apply (le_div_iff₀ hb).2
    have hfactor : (a-b)*(a+b) = a^2-P.pivot k := by
      have hb' : b^2 = P.pivot k := Real.sq_sqrt hp.le
      nlinarith
    calc
      _ ≤ |a-b| * (a+b) := mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
      _ = |(a-b)*(a+b)| := by rw [abs_mul,abs_of_nonneg (add_nonneg ha hb.le)]
      _ ≤ _ := by rw [hfactor]; exact hδ
  exact (abs_mul_sqrt_sub_le ha h₀ h₁).trans (add_le_add hq le_rfl)

/-- Near the retained Gram limits the one-step standard deviations are uniformly close
    to the population scale, apart from a superpolynomially rare prefix cutoff. -/
lemma positive_scale_accuracy (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    (hT : ∀ n, T.event n ⊆ P.resampled ⁻¹' q.event P) (ε : ℝ) (hε : 0 < ε) :
    ∃ U : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (U n) ∧ U n ⊆ T.event n) ∧
      resRate (k := k) (fun n => Set.diff (T.event n) (U n)) ∧
      ∀ n E, E ∈ U n → ∀ i : Fin n,
        |condScale P.mat P.tr P.X (P.opposite k) E i-Real.sqrt (P.pivot k)| ≤ ε := by
  classical
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let b := Real.sqrt (P.pivot k)
  have hb : 0 < b := Real.sqrt_pos.2 hp
  let B := scaleErrorCoefficient P k
  have hB : 0 < B := zero_lt_one.trans_le (one_le_scaleErrorCoefficient P k)
  obtain ⟨δ₀,hδ₀,H,hTol⟩ := feedback_seed_tol hP hk hp
  let δ := min (min 1 δ₀) (min (b/B) ((ε/2)*b/B))
  have hδ : 0 < δ := lt_min (lt_min one_pos hδ₀) (lt_min (div_pos hb hB) (by positivity))
  have hδ₀' : δ ≤ δ₀ := (min_le_left _ _).trans (min_le_right _ _)
  have hδ₁ : δ ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hδB : δ*B/b ≤ 1 := by
    have hu := (le_div_iff₀ hB).1 ((min_le_right _ _).trans (min_le_left _ _) : δ ≤ b/B)
    exact (div_le_one hb).2 hu
  have hδε : δ*B/b ≤ ε/2 := by
    have hu := (le_div_iff₀ hB).1 ((min_le_right _ _).trans (min_le_right _ _) :
      δ ≤ (ε/2)*b/B)
    exact (div_le_iff₀ hb).2 hu
  obtain ⟨R,hR,hRrate,hReg⟩ := feedback_regression_cutoff hP hk hseed δ hδ
  let S := P.opposite k
  let F (x : Row k × Row L) := (∑ j ∈ S, P.inputAt j x.1 x.2 ^ 2)^2
  have hF : F ∈ SeedTest P k := Or.inr (Or.inr (Or.inr rfl))
  let M₀ := P.center F+1
  let J := 2 * |H| * Real.sqrt M₀
  let e := (ε/2)/(b+1)
  have he : 0 < e := by dsimp [e]; positivity
  have hJ : 0 ≤ J := by dsimp [J]; positivity
  obtain ⟨N₀,hN₀⟩ := exists_nat_ge ((J/e)^2)
  let N := max 1 N₀
  let Q (n : ℕ) := P.resampled ⁻¹' (q.event P : Set (Fin n → Row k))
  let V (n : ℕ) (E : Fin n → Row k) := P.stat F (P.resampled E)-P.center F
  let U (n : ℕ) := ((T.event n ∩ R n) ∩ {E | |V n E| < 1}) ∩ {E | N ≤ n}
  refine ⟨U,?_ ,?_ ,?_⟩
  · intro n
    have hFm : Measurable F := (Finset.measurable_sum _ fun j _ =>
      (measurable_inputAt_before hP hk j).pow_const 2).pow_const 2
    have hRes := measurable_resampled_before hP n k hk.le
    have hV : Measurable (V n) := (measurable_winAvg n fun i => hFm.comp
      (((measurable_pi_apply i).comp hRes).prodMk ((measurable_evalScalars hP n k).comp hRes))).sub_const _
    exact ⟨(((T.measurable n).inter (hR n).1).inter
      (measurableSet_lt hV.abs measurable_const)).inter (MeasurableSet.const _),
      fun E hE => hE.1.1.1⟩
  · have hF₄ : resRate (fun n => Q n ∩ {E | 1 ≤ |V n E|}) := hseed F hF 1 one_pos
    have hN : resRate (k := k) (fun n => {E | n < N}) := by
      apply Rate.FastRate.mono _ (Rate.FastRate.below N)
      intro n _
      by_cases hn : n < N
      · simpa [hn] using (prob_le_one : Limits.weightLaw n k {E | n < N} ≤ 1)
      · simp [hn]
    apply Rate.FastRate.mono _ ((hRrate.add hF₄).add hN)
    intro n _
    refine (measure_mono (t := (Set.diff (Q n) (R n) ∪ (Q n ∩ {E | 1 ≤ |V n E|})) ∪
      {E | n < N}) ?_).trans ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
    intro E hE
    by_contra H
    have hQ : E ∈ Q n := hT n hE.1
    have hRE : E ∈ R n := not_not.1 fun h => H (Or.inl (Or.inl ⟨hQ,h⟩))
    have hVE : |V n E| < 1 := lt_of_not_ge fun h => H (Or.inl (Or.inr ⟨hQ,h⟩))
    have hNE : N ≤ n := le_of_not_gt fun h => H (Or.inr h)
    exact hE.2 ⟨⟨⟨hE.1,hRE⟩,hVE⟩,hNE⟩
  · intro n E hE i
    obtain ⟨⟨⟨hTE,hRE⟩,hVE⟩,hNE⟩ := hE
    obtain ⟨hc,hΓ⟩ := hReg n E hRE
    let x := GenX.xin P.X (P.resampled E)
    let Γ (a b : ℕ) := ip (x a) (x b)
    have hΓ' (j : ℕ) (hj : j ∈ insert k (P.same k)) :
        |Γ j k-popGram 1 P.freeze (P.pop k).law j k| ≤ δ :=
      (hΓ j k (Or.inl ⟨hj,mem_insert_self _ _⟩)).le
    have hgood := T.basis n E hTE
    have hs := gs_square_error_le hP hk E hgood hδ.le
      hδ₁ hc.le hΓ'
    have hTol' := hTol Γ (fun a b hab => (hΓ a b hab).trans_le hδ₀')
    have hM : (n:ℝ)⁻¹ * ∑ i, (∑ j ∈ S, x j i^2)^2 ≤ M₀ := by
      have hh : P.stat F (P.resampled E) ≤ M₀ := by
        have hV := le_abs_self (V n E)
        dsimp [V,M₀] at *
        linarith
      simpa only [F,Program.stat,avg,winAvg_self,x,xin_eq_inputAt] using hh
    have hℓ : projU x S i i ≤ e := by
      let a := Real.sqrt (n:ℝ)
      have hA : 0 < a := Real.sqrt_pos.2 (by exact_mod_cast (show 0 < n by
        exact Nat.lt_of_lt_of_le Nat.zero_lt_one ((le_max_left _ _).trans hNE)))
      have ht : (J/e)^2 ≤ n := hN₀.trans (by exact_mod_cast (le_max_right _ _).trans hNE)
      have hB : J/e ≤ a := by
        simpa only [Real.sqrt_sq (div_nonneg hJ he.le)] using Real.sqrt_le_sqrt ht
      have h₁ := projU_le x S hTol'.2.2.2 hM i
      have h₂ : 2*H*Real.sqrt M₀ ≤ J := by
        dsimp [J]
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left (le_abs_self H) (by norm_num)) (Real.sqrt_nonneg _)
      exact h₁.trans ((div_le_div_of_nonneg_right h₂ hA.le).trans
        ((div_le_iff₀ hA).2 (by linarith [(div_le_iff₀ he).1 hB])))
    let a := gsNrm (cls P.mat P.tr) x k
    have ha : 0 ≤ a := Real.sqrt_nonneg _
    have hab : a ≤ b+1 := by
      have hh : |a-b| ≤ δ*B/b := by
        apply (le_div_iff₀ hb).2
        have he : (a-b)*(a+b) = a^2-P.pivot k := by
          have hb' : b^2 = P.pivot k := Real.sq_sqrt hp.le
          nlinarith
        calc
          _ ≤ |a-b| * (a+b) := mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
          _ = |(a-b)*(a+b)| := by rw [abs_mul,abs_of_nonneg (add_nonneg ha hb.le)]
          _ ≤ _ := by rw [he]; exact hs
      linarith [le_abs_self (a-b)]
    have hScale := condScale_error_le hp E i hgood hs
    refine hScale.trans ?_
    change δ*B/b + a*projU x S i i ≤ ε
    have hTerm := mul_le_mul hab hℓ (projU_diag_nonneg hgood.2.2.2.1 i) (by positivity : 0 ≤ b+1)
    have heq : (b+1)*e = ε/2 := by dsimp [e]; field_simp <;> ring
    rw [heq] at hTerm
    linarith

end TensorEngine.BorelFeedback
