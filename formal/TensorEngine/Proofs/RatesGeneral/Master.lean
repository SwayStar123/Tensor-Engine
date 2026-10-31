/- The non-asymptotic master theorem for NETSOR⊤+ (`netsor_master_rate`): the law transfer of
   `Programs.GenX.netsorGenM_master` (exact resampling, the row map with the empirical parameters) with every
   in-probability step replaced by its tail-constant version (`lln_rate_cover`, `thetaHat_cvr`). The executed program
   is compared with the clamped one (`MasterClamp.lean`) on the event that the clamped program's moments stay within
   Θ + 1; that event's complement lies in {‖θ̂ − θ*‖ > 1}, which `lln_rate_cover` adds to the tail at no cost. -/
import TensorEngine.Proofs.RatesGeneral.MasterClamp
import TensorEngine.Proofs.RatesGeneral.Gauss
import TensorEngine.Proofs.RatesGeneral.ParamMain

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls stdPi)

/-! ### The rate LLN with the failure event of the parameters -/

section Cover

variable {m : ℕ} {Ξ : Type*} [SeminormedAddCommGroup Ξ]

/-- `lln_rate`, with the event ‖θ̂ − θ₀‖ > 1 added to the tail: the proof of `lln_rate` covers that event anyway
    (applied to F modified outside the ball). -/
theorem lln_rate_cover {F : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ} {c : QC} (hF : QPL F θ₀ c)
    (θ : ∀ n, (Fin n → Fin m → ℝ) → Ξ) {R : RC} (hR : 0 ≤ R.A ∧ 0 ≤ R.B)
    (hθ : CvR (fun n => Limits.weightLaw n m) (fun n E => ‖θ n E - θ₀‖) 0 R) {n : ℕ} (hn : 1 ≤ n) {t : ℝ}
    (ht : 0 < t) :
    Limits.weightLaw n m ({E | t ≤ |(∑ i, F (θ n E) (E i)) / n - ∫ ξ, F θ₀ ξ ∂(stdPi m)|}
        ∪ {E | 1 < ‖θ n E - θ₀‖})
      ≤ ENNReal.ofReal ((rLLN m c R).A / (n * t ^ 2) + (rLLN m c R).B / n) := by
  classical
  set cc := ∫ ξ, F θ₀ ξ ∂(stdPi m) with hcc
  let F' : Ξ → (Fin m → ℝ) → ℝ := fun θ e => if ‖θ - θ₀‖ ≤ 1 then F θ e else cc + t
  have hF' : QPL F' θ₀ c := hF.congr_ball (fun θ hθ e => by simp [F', hθ])
  have hint : ∫ ξ, F' θ₀ ξ ∂(stdPi m) = cc := by simp [F', hcc]
  have h := lln_rate hF' θ hR hθ n hn t ht
  rw [hint] at h
  refine le_trans (measure_mono ?_) h
  intro E hE
  show t ≤ |(∑ i, F' (θ n E) (E i)) / n - cc|
  by_cases hb : ‖θ n E - θ₀‖ ≤ 1
  · have : ∀ i, F' (θ n E) (E i) = F (θ n E) (E i) := fun i => by simp [F', hb]
    simp only [this]
    rcases hE with hE | hE
    · exact hE
    · exact absurd hb (not_le.2 hE)
  · have hn0 : (n : ℝ) ≠ 0 := by positivity
    have : ∀ i, F' (θ n E) (E i) = cc + t := fun i => by simp [F', hb]
    simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [mul_div_cancel_left₀ _ hn0, add_sub_cancel_left]
    exact le_abs_self t

end Cover

/-! ### Law transfer -/

section Transfer

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K : ℕ} {Θ : ℝ}

lemma measurableSet_bad {n : ℕ} (hψ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => ψ a p.1 p.2) :
    MeasurableSet {G : Fin n → Fin K → ℝ | Bad Θ K ψ G} := by
  have : {G : Fin n → Fin K → ℝ | Bad Θ K ψ G} = ⋃ b : Fin K, {G | Θ + 1 < |momF ψ G b|} := by
    ext G
    simp only [Bad, Set.mem_ofPred_eq, Set.mem_iUnion]
    exact ⟨fun ⟨b, hb, h⟩ => ⟨⟨b, hb⟩, h⟩, fun ⟨b, h⟩ => ⟨b, b.isLt, h⟩⟩
  rw [this]
  exact MeasurableSet.iUnion fun b => measurableSet_lt measurable_const (measurable_momF_of hψ (b : ℕ)).abs

/-- **Law transfer.** For a program with measurable φ, ψ: the executed statistic Texec agrees with the statistic T
    of the program on the event that no earlier moment leaves the ball of radius Θ + 1, so its tail is at most the
    tail of T of the resampled program together with that event. -/
theorem exec_le {n : ℕ} (hφ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => φ a p.1 p.2)
    (hψ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => ψ a p.1 p.2)
    {T : (Fin n → Fin K → ℝ) → ℝ} (hT : Measurable T) {Texec : (Programs.Idx M n → ℝ) → ℝ} (c t : ℝ)
    (hag : ∀ Ws, ¬ Bad Θ K ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) → Texec Ws = T (gvarsT mat tr (xM σ φ ψ) n K Ws)) :
    Programs.matsLaw M n {Ws | t ≤ |Texec Ws - c|}
      ≤ Limits.weightLaw n K {E | t ≤ |T (resGen mat tr (xM σ φ ψ) K E) - c|
          ∨ Bad Θ K ψ (resGen mat tr (xM σ φ ψ) K E)} := by
  have hX := meas_xM_of σ hφ hψ
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | t ≤ |T G - c| ∨ Bad Θ K ψ G} :=
    (measurableSet_le measurable_const ((hT.sub_const _).abs)).union (measurableSet_bad hψ)
  calc Programs.matsLaw M n {Ws | t ≤ |Texec Ws - c|}
      ≤ Programs.matsLaw M n ((gvarsT mat tr (xM σ φ ψ) n K) ⁻¹' {G | t ≤ |T G - c| ∨ Bad Θ K ψ G}) := by
        refine measure_mono fun Ws hWs => ?_
        by_cases hb : Bad Θ K ψ (gvarsT mat tr (xM σ φ ψ) n K Ws)
        · exact Or.inr hb
        · exact Or.inl (by rw [← hag Ws hb]; exact hWs)
    _ = (Programs.matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | t ≤ |T G - c| ∨ Bad Θ K ψ G} :=
        (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
    _ = _ := by
        rw [resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
        rfl

/-- A moment of the resampled program leaves the ball only if θ̂ is more than 1 from θ*. -/
lemma bad_resGen {n : ℕ} (E : Fin n → Fin K → ℝ) {θs : ParG K} (hθs : ∀ b < K, |pg θs 4 b b| ≤ Θ)
    (h : Bad Θ K ψ (resGen mat tr (xM σ φ ψ) K E)) : 1 < ‖thetaHatG mat tr σ φ ψ K K E - θs‖ := by
  obtain ⟨b, hb, hlt⟩ := h
  rw [momF_resGenM mat tr σ φ ψ K E hb] at hlt
  have h1 := pg_lipM 4 b b (thetaHatG mat tr σ φ ψ K K E) θs
  have h2 := hθs b hb
  have h3 := abs_sub_abs_le_abs_sub (pg (thetaHatG mat tr σ φ ψ K K E) 4 b b) (pg θs 4 b b)
  linarith

end Transfer

/-! ### The tails -/

lemma rMom_ge (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) (cm K : ℕ) (hR : (rPar σ cφ cψ lam Θ cm K).Nn) :
    (rPar σ cφ cψ lam Θ cm K).A ≤ (rMom σ cφ cψ lam Θ cm K).A ∧
      (rPar σ cφ cψ lam Θ cm K).A + (rPar σ cφ cψ lam Θ cm K).B ≤ (rMom σ cφ cψ lam Θ cm K).B ∧
      (rMomTop σ cφ cψ lam Θ cm K).A ≤ (rMom σ cφ cψ lam Θ cm K).A ∧
      (rMomTop σ cφ cψ lam Θ cm K).B ≤ (rMom σ cφ cψ lam Θ cm K).B := by
  have h := gm_nonneg K (2 * (qMom σ cφ Θ cm cψ K).p)
  have h4 : (0 : ℝ) ≤ 4 ^ (qMom σ cφ Θ cm cψ K).p * gm K (2 * (qMom σ cφ Θ cm cψ K).p) := by positivity
  refine ⟨le_max_left _ _, ?_, le_max_right _ _, le_max_right _ _⟩
  refine le_trans ?_ (le_max_right _ _)
  show _ ≤ (rLLN K (qMom σ cφ Θ cm cψ K) (rPar σ cφ cψ lam Θ cm K)).B
  unfold rLLN
  dsimp only
  linarith [hR.1, hR.2]

section Tails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K : ℕ} {cφ cψ : ℕ → QC} {lam Θ : ℝ} {cm : ℕ} (hφ : PhiReg φ cφ Θ K) (hψ : PhiReg ψ cψ Θ K)
  (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
  (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
  (hθ : CvR (fun n => Limits.weightLaw n K)
    (fun _ E => ‖thetaHatG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K E
      - thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K‖) 0 (rPar σ cφ cψ lam Θ cm K))
  (hR : (rPar σ cφ cψ lam Θ cm K).Nn)

include hφ hψ hΘ0 hΘ hcm hθ hR

/-- (1): the executed test averages. -/
theorem master_test {f : (Fin K → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf) (h0 : |f 0| ≤ Lf)
    {n : ℕ} (hn : 1 ≤ n) {x : ℝ} (hx : 0 < x) :
    Programs.matsLaw M n {Ws | x ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
        - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}
      ≤ ENNReal.ofReal ((rTest σ cφ cψ lam Θ cm K Lf pf).A / (n * x ^ 2) + (rTest σ cφ cψ lam Θ cm K Lf pf).B / n) := by
  have hφ' := phiReg_clampF hφ
  have hθs := star_clampF mat tr σ hΘ0 hΘ (le_refl K)
  have hb : ∀ s t q, |thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K s t q| ≤ Θ := by
    rw [hθs]
    exact hΘ
  have hmφ := fun a => (continuous_clampF hφ hΘ0 a).measurable
  have hmψ := fun a => (continuous_clampF hψ hΘ0 a).measurable
  have h1 := exec_le mat tr σ hmφ hmψ (K := K) (Θ := Θ) (n := n)
    (T := fun G => (∑ i, f (G i)) / n)
    (((Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp (measurable_pi_apply i))).div_const _)
    (Texec := fun Ws => (∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n)
    (∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)) x
    (fun Ws hbad => by simp only [(exec_agree mat tr σ hΘ0 Ws hbad).1])
  refine h1.trans ?_
  have hq := qpl_test mat tr σ (clampF Θ K φ) hφ' hcm hb hf h0
  have hc : ∫ ξ, f (zG mat tr σ (clampF Θ K φ) K (thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K) ξ)
        ∂(stdPi K) = ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K) := by
    rw [hθs, zG_clampF mat tr σ hΘ0 hΘ]
  have h2 := lln_rate_cover hq (fun n E => thetaHatG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K E) hR hθ hn hx
  rw [hc] at h2
  refine le_trans (measure_mono fun E hE => ?_) h2
  rcases hE with hE | hE
  · refine Or.inl ?_
    simp only [resGenM_eq_rowmap mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K E] at hE
    exact hE
  · exact Or.inr (bad_resGen mat tr σ E (fun b hb' => pg_abs_le hΘ0 hb 4 b b) hE)

/-- (2), the last moment b = K (a function of all K G-vars and of the earlier moments). -/
theorem master_mom_top {n : ℕ} (hn : 1 ≤ n) {x : ℝ} (hx : 0 < x) :
    Programs.matsLaw M n {Ws | x ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}
      ≤ ENNReal.ofReal ((rMom σ cφ cψ lam Θ cm K).A / (n * x ^ 2) + (rMom σ cφ cψ lam Θ cm K).B / n) := by
  have hφ' := phiReg_clampF hφ
  have hψ' := phiReg_clampF hψ
  have hθs := star_clampF mat tr σ hΘ0 hΘ (le_refl K)
  have hb : ∀ s t q, |thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K s t q| ≤ Θ := by
    rw [hθs]
    exact hΘ
  have hmφ := fun a => (continuous_clampF hφ hΘ0 a).measurable
  have hmψ := fun a => (continuous_clampF hψ hΘ0 a).measurable
  have h1 := exec_le mat tr σ hmφ hmψ (K := K) (Θ := Θ) (n := n)
    (T := fun G => momF (clampF Θ K ψ) G K) (measurable_momF_of hmψ K)
    (Texec := fun Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K)
    (∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
      (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)) x
    (fun Ws hbad => (exec_agree mat tr σ hΘ0 Ws hbad).2 K le_rfl)
  refine h1.trans ?_
  have hq := qpl_mom mat tr σ (clampF Θ K φ) hΘ0 hφ' hcm le_rfl hb hψ'
  have hc : ∫ ξ, clampF Θ K ψ K (fun b : Fin K => pg (thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K) 4 b b)
        (zG mat tr σ (clampF Θ K φ) K (thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K) ξ) ∂(stdPi K)
      = ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
        (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K) := by
    rw [hθs, zG_clampF mat tr σ hΘ0 hΘ]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
    exact clampF_eq ψ le_rfl ((norm_starMom_le mat tr σ hΘ0 hΘ le_rfl K).trans (by linarith)) _
  have h2 := lln_rate_cover hq (fun n E => thetaHatG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K E) hR hθ hn hx
  rw [hc] at h2
  have hle := rMom_ge σ cφ cψ lam Θ cm K hR
  refine le_trans (measure_mono fun E hE => ?_) (h2.trans (ENNReal.ofReal_le_ofReal ?_))
  · rcases hE with hE | hE
    · refine Or.inl ?_
      simp only [momF_top_resGenM mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K E] at hE
      exact hE
    · exact Or.inr (bad_resGen mat tr σ E (fun b hb' => pg_abs_le hΘ0 hb 4 b b) hE)
  · have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have hA := rLLN_nonneg K (qMom σ cφ Θ cm cψ K) hR
    gcongr
    · exact hle.2.2.1
    · exact hle.2.2.2

omit hcm in
/-- (2), an earlier moment b < K: one entry of θ̂, so its deviation is at most ‖θ̂ − θ*‖; together with the
    event ‖θ̂ − θ*‖ > 1 this stays within the tail of `rMom` (for t > 1 through B ≥ A + B of `rPar`). -/
theorem master_mom_lt {b : ℕ} (hb : b < K) {n : ℕ} (hn : 1 ≤ n) {x : ℝ} (hx : 0 < x) :
    Programs.matsLaw M n {Ws | x ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|}
      ≤ ENNReal.ofReal ((rMom σ cφ cψ lam Θ cm K).A / (n * x ^ 2) + (rMom σ cφ cψ lam Θ cm K).B / n) := by
  have hθs := star_clampF mat tr σ hΘ0 hΘ (le_refl K)
  have hbd : ∀ s t q, |thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K s t q| ≤ Θ := by
    rw [hθs]
    exact hΘ
  have hmφ := fun a => (continuous_clampF hφ hΘ0 a).measurable
  have hmψ := fun a => (continuous_clampF hψ hΘ0 a).measurable
  have h1 := exec_le mat tr σ hmφ hmψ (K := K) (Θ := Θ) (n := n)
    (T := fun G => momF (clampF Θ K ψ) G b) (measurable_momF_of hmψ b)
    (Texec := fun Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
    (pg (thetaStarG mat tr σ φ ψ K K) 4 b b) x
    (fun Ws hbad => (exec_agree mat tr σ hΘ0 Ws hbad).2 b hb.le)
  refine h1.trans ?_
  have hle := rMom_ge σ cφ cψ lam Θ cm K hR
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set D : ∀ n, (Fin n → Fin K → ℝ) → ℝ := fun _ E => ‖thetaHatG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K E
      - thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K K‖ with hD
  have hsub : {E : Fin n → Fin K → ℝ | x ≤ |momF (clampF Θ K ψ) (resGen mat tr (xM σ (clampF Θ K φ) (clampF Θ K ψ)) K E) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b| ∨ Bad Θ K (clampF Θ K ψ)
          (resGen mat tr (xM σ (clampF Θ K φ) (clampF Θ K ψ)) K E)}
      ⊆ {E | x ≤ D n E} ∪ {E | 1 < D n E} := by
    intro E hE
    rcases hE with hE | hE
    · refine Or.inl ?_
      rw [momF_resGenM mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K E hb, ← hθs] at hE
      exact hE.trans (pg_lipM 4 b b _ _)
    · exact Or.inr (bad_resGen mat tr σ E (fun b hb' => pg_abs_le hΘ0 hbd 4 b b) hE)
  have hDn : ∀ E, |D n E - 0| = D n E := fun E => by simp [hD]
  have hA0 : 0 ≤ (rMom σ cφ cψ lam Θ cm K).A := hR.1.trans hle.1
  by_cases hx1 : x ≤ 1
  · refine le_trans (measure_mono (hsub.trans (Set.union_subset (Set.Subset.refl _)
      fun E hE => hx1.trans (le_of_lt hE)))) ?_
    refine le_trans (le_trans (measure_mono fun E hE => ?_) (hθ n hn x hx)) (ENNReal.ofReal_le_ofReal ?_)
    · show x ≤ |D n E - 0|
      rw [hDn]
      exact hE
    · have := hle.2.1
      gcongr
      · exact hle.1
      · linarith [hR.1]
  · refine le_trans (measure_mono (hsub.trans (Set.union_subset
      (fun E hE => show 1 ≤ D n E from (not_le.1 hx1).le.trans hE)
      fun E hE => show 1 ≤ D n E from le_of_lt hE))) ?_
    refine le_trans (le_trans (measure_mono fun E hE => ?_) (hθ n hn 1 one_pos)) (ENNReal.ofReal_le_ofReal ?_)
    · show 1 ≤ |D n E - 0|
      rw [hDn]
      exact hE
    · have e1 : (rPar σ cφ cψ lam Θ cm K).A / (n * 1 ^ 2) + (rPar σ cφ cψ lam Θ cm K).B / n
          = ((rPar σ cφ cψ lam Θ cm K).A + (rPar σ cφ cψ lam Θ cm K).B) / n := by
        field_simp
      have e2 : 0 ≤ (rMom σ cφ cψ lam Θ cm K).A / (n * x ^ 2) := by positivity
      have e3 := div_le_div_of_nonneg_right hle.2.1 hn'.le
      linarith

end Tails

/-! ### The master theorem -/

/-- Without a program (K = 0, where the G-vars are empty) every executed average is exact. -/
private lemma master_zero {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {n : ℕ} (hn : 1 ≤ n) :
    (∀ (f : (Fin 0 → ℝ) → ℝ) (Ws : Programs.Idx M n → ℝ),
      (∑ i, f (gvarsT mat tr (xM σ φ ψ) n 0 Ws i)) / n
        = ∫ ξ, f (zG mat tr σ φ 0 (thetaStarG mat tr σ φ ψ 0 0) ξ) ∂(stdPi 0)) ∧
    (∀ Ws : Programs.Idx M n → ℝ, momF ψ (gvarsT mat tr (xM σ φ ψ) n 0 Ws) 0
        = ∫ ξ, ψ 0 (fun c : Fin 0 => pg (thetaStarG mat tr σ φ ψ 0 0) 4 c c)
            (zG mat tr σ φ 0 (thetaStarG mat tr σ φ ψ 0 0) ξ) ∂(stdPi 0)) := by
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  constructor
  · intro f Ws
    have e : ∀ g : Fin 0 → ℝ, f g = f 0 := fun g => by rw [Subsingleton.elim g 0]
    simp only [e, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, integral_const]
    rw [mul_div_cancel_left₀ _ hn0]
    simp
  · intro Ws
    have e : ∀ m u : Fin 0 → ℝ, ψ 0 m u = ψ 0 0 0 := fun m u => by
      rw [Subsingleton.elim m 0, Subsingleton.elim u 0]
    rw [momF_eq]
    simp only [le_refl, ↓reduceDIte, e, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      integral_const]
    rw [mul_div_cancel_left₀ _ hn0]
    simp

/-- **Non-asymptotic master theorem for NETSOR⊤+** (explicit n^-1/2 tail constants `rTest`, `rMom`): the executed test
    averages (1) and every moment b ≤ K (2) are within t of their limits with probability at least
    1 − (A/(n t²) + B/n), under `PhiReg` of the input and moment nonlinearities, the quantitative nondegeneracy
    `PivotOK` of the limit pivots and a bound Θ on the limit parameters. -/
theorem netsor_master_rate {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) :
    PhiReg φ cφ Θ K → PhiReg ψ cψ Θ K → 0 < lam →
    (∀ u < K, PivotOK lam (Programs.cholRec (cls mat tr)
      (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u) (Programs.usedLater mat K u)) →
    (∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) →
    let cm := cMax (cls mat tr) K
    (∀ (f : (Fin K → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ), Limits.PseudoLipschitz f Lf pf → |f 0| ≤ Lf →
      ∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
      Programs.matsLaw M n {Ws | x ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}
        ≤ ENNReal.ofReal ((rTest σ cφ cψ lam Θ cm K Lf pf).A / (n * x ^ 2) + (rTest σ cφ cψ lam Θ cm K Lf pf).B / n)) ∧
    (∀ b ≤ K, ∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
      Programs.matsLaw M n {Ws | x ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
          - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
              (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}
        ≤ ENNReal.ofReal ((rMom σ cφ cψ lam Θ cm K).A / (n * x ^ 2) + (rMom σ cφ cψ lam Θ cm K).B / n)) := by
  intro hφ hψ hlam hpiv hΘ cm
  by_cases hΘ0 : 0 ≤ Θ
  · have hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm :=
      fun k hk => card_le_cMax mat tr hk
    have hθ := thetaHat_cvr (phiReg_clampF hφ) (phiReg_clampF hψ) hlam
      (fun u hu => by
        rw [pivot_clampF mat tr σ hΘ0 hΘ hu.le]
        exact hpiv u hu)
      (by
        rw [star_clampF mat tr σ hΘ0 hΘ (le_refl K)]
        exact hΘ) K le_rfl
    have hR := rPar_nonneg σ cφ cψ lam Θ cm K
    refine ⟨fun f Lf pf hf h0 n hn x hx => master_test hφ hψ hΘ0 hΘ hcm hθ hR hf h0 hn hx,
      fun b hb n hn x hx => ?_⟩
    rcases hb.lt_or_eq with hb | hbK
    · rw [← momStar_eq mat tr σ φ ψ (K := K) (k := K) hb]
      exact master_mom_lt hφ hψ hΘ0 hΘ hθ hR hb hn hx
    · subst hbK
      exact master_mom_top hφ hψ hΘ0 hΘ hcm hθ hR hn hx
  · have hK : K = 0 := by
      by_contra h
      have := hΘ ⟨0, Nat.pos_of_ne_zero h⟩ ⟨0, Nat.pos_of_ne_zero h⟩ 0
      exact hΘ0 ((abs_nonneg _).trans this)
    subst hK
    refine ⟨fun f Lf pf hf h0 n hn x hx => ?_, fun b hb n hn x hx => ?_⟩
    · have h := (master_zero mat tr σ φ ψ hn).1 f
      refine le_trans (measure_mono (t := ∅) fun Ws hWs => ?_) (by simp)
      have := h Ws
      simp only [Set.mem_ofPred_eq] at hWs
      rw [this, sub_self, abs_zero] at hWs
      exact absurd hWs (not_le.2 hx)
    · obtain rfl : b = 0 := Nat.le_zero.1 hb
      have h := (master_zero mat tr σ φ ψ hn).2
      refine le_trans (measure_mono (t := ∅) fun Ws hWs => ?_) (by simp)
      simp only [Set.mem_ofPred_eq] at hWs
      rw [h Ws, sub_self, abs_zero] at hWs
      exact absurd hWs (not_le.2 hx)

end TensorEngine.RatesGen
