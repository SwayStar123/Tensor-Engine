import TensorEngine.Proofs.BorelFeedback.VarDim.WindowMagnitude
import TensorEngine.Proofs.BorelFeedback.VarDim.ProjectedWindowMoments
import TensorEngine.Proofs.Programs.Measurable.ACZero

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {F : Filter (PosProfile C)}
  {D : WindowFamily C L} {q : StagePolicy L}

/-- The population opposite coefficient vanishes at a zero innovation. -/
lemma zero_pivot_stein (h : Valid P p q K) (hk : k < K) (hz : P.pivot p k = 0) :
    P.stein p k = 0 := by
  have hL := valid_population_inp_memLp h hk
  have hint := population_resStar_integrable_of_memLp hL
  have hz' := resStar_ae_zero hint hz
  unfold Program.stein dStar
  have he : (fun a => p.γ k * ∫ u, eg u a *
      resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ∂(P.pop p k).law) = 0 := by
    funext a
    have hh : (∫ u, eg u a * resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ∂(P.pop p k).law) = 0 := by
      rw [← integral_zero (μ := (P.pop p k).law) (G := ℝ)]
      exact integral_congr_ae (hz'.mono fun u hu => by simp [hu])
    simp only [hh,mul_zero,Pi.zero_apply]
  rw [he]
  funext a
  unfold solveMat
  split_ifs <;> simp [Matrix.mulVec,dotProduct]

/-- Error in the newly appended dead slot, relative to the reference same-orientation regression. -/
def deadLastError (z : D.Index) (E : Fin (Width (D.profile z)) → Row (k+1)) (i : Fin (Width (D.profile z))) : ℝ :=
  let w := familyResampled (P := P) (v := v) D z E i
  w (Fin.last k) - ∑ a ∈ featureJ P p k, P.coef p k a * eg (Fin.init w) a

/-- The last surrogate term reads the reference coefficients on the old retained row. -/
lemma newest_dead_energy {dead : Set ℕ} (hLast : Fin.last k ∈ P.deadAt p dead (k+1))
    (hK : ∀ a ∈ featureJ P p k, 0 < P.pivot p a) (c : C) (m : ℕ)
    (w : Row (k+1)) :
    (∑ j ∈ P.deadAt p dead (k+1), if P.outputClass j = c then
      |w j - picked (P.deadAt p dead (k+1))
        (P.surrogate p dead (k+1) (pick (P.pos p (k+1)) w)) j|^(2*m) else 0) =
    (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
      |Fin.init w j - picked (P.deadAt p dead k)
        (P.surrogate p dead k (pick (P.pos p k) (Fin.init w))) j|^(2*m) else 0) +
      (if P.outputClass k = c then
        |w (Fin.last k) - ∑ a ∈ featureJ P p k, P.coef p k a * eg (Fin.init w) a|^(2*m) else 0) := by
  let f (j : Fin (k+1)) := if P.outputClass j = c then
    |w j - picked (P.deadAt p dead (k+1))
      (P.surrogate p dead (k+1) (pick (P.pos p (k+1)) w)) j|^(2*m) else 0
  change (∑ j ∈ P.deadAt p dead (k+1), f j) = _
  rw [← Finset.sum_erase_add _ f hLast]
  refine congrArg₂ (· + ·) (dead_energy_earlier (P := P) (p := p) (dead := dead) c m w).symm ?_
  have he := surrogate_picked_coordinate (P := P) (p := p) dead (pick (P.pos p (k+1)) w) (Fin.last k) hLast
  dsimp only [f]
  rw [he]
  congr 1
  apply congrArg (fun r : ℝ => |w (Fin.last k)-r|^(2*m))
  apply Finset.sum_congr rfl
  intro a ha
  have hlt : a < k := (mem_retained_iff.1 ha).1
  have hpos : (⟨a,hlt.trans (Nat.lt_succ_self k)⟩ : Fin (k+1)) ∈ P.pos p (k+1) :=
    Finset.mem_filter.2 ⟨mem_univ _,hK a ha⟩
  rw [show picked (P.pos p (k+1)) (pick (P.pos p (k+1)) w) a = _ from picked_pick_of_mem _ _ _ hpos]
  simp only [eg,dite_eq_left hlt]
  rfl

/-- At a zero population pivot the empirical dead-coordinate errors have every
    averaged even-power rate. Noise is compared using a projected Gaussian cutoff
    that is uniform even when the empirical innovation scale happens to vanish. -/
lemma family_dead_last_rate (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (hClose : WindowOrderClosure D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hz : P.pivot p k = 0)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k) (hb : FamilySeedRates P v p D q k)
    (T : FamilyFrameWindow D P v p q k (1/2)) (m : ℕ) (hm : 0 < m) :
    ∀ ε > (0 : ℝ), familyResRate D (fun z =>
      familyRestrict (P := P) (v := v) (p := p) D q z (k+1) ∩ {E | ε ≤
        winAvg ((D.profile z).1 (P.outputClass k)) (fun i =>
          |deadLastError (D := D) (P := P) (p := p) (v := v) z E i|^m)}) := by
  let c := P.outputClass k
  let J := featureJ P p k
  let U := featureU P p k
  let K₀ : ℝ := 1+J.card+U.card
  have hK₀ : 0 ≤ K₀ := by dsimp [K₀]; positivity
  obtain ⟨H,hH,B,hB,hBr,hPow⟩ := feature_energy_cutoff hD h hk hs T.event T.measurable T.subset m
  obtain ⟨Hn,hHn,hNZ⟩ := family_projected_power_cutoff hD hClose (valid_jointBorel h) hk T c m
  intro ε hε
  let g (δ : ℝ) := 2^(m-1)*((δ*K₀)^m*H+δ^m*Hn)
  have hg₀ : g 0 = 0 := by simp [g,hm.ne']
  have hg : Continuous g := by fun_prop
  have hδ : ∃ δ, 0 < δ ∧ g δ < ε := by
    have hE : ∀ᶠ x : ℝ in 𝓝[Set.Ioi 0] 0, g x < ε :=
      nhdsWithin_le_nhds (hg.continuousAt (Iio_mem_nhds (hg₀.symm ▸ hε)))
    have hp : ∀ᶠ δ : ℝ in 𝓝[Set.Ioi 0] 0, 0 < δ := self_mem_nhdsWithin
    exact (hp.and hE).exists
  obtain ⟨δ,hδ,hδE⟩ := hδ
  obtain ⟨B₁,hB₁,hB₁r,hCoef⟩ := family_frame_regression_cutoff hD hLift h.facts hl hk hb T δ hδ
  let A₀ z := initCol ⁻¹' (familyRestrict (P := P) (v := v) (p := p) D q z k \ T.event z)
  let A₁ z := initCol ⁻¹' (T.event z \ B z)
  let A₂ z := initCol ⁻¹' (T.event z \ B₁ z)
  let A₃ z := initCol ⁻¹' T.event z ∩ {E | Hn ≤ winAvg ((D.profile z).1 c) (fun i =>
    |standardizedWindowNoise (D := D) (P := P) (p := p) (v := v) z E i|^m)}
  have hRare := family_resRate_union hD (family_resRate_union hD
    (family_resRate_union hD (family_resRate_init hD T.rare) (family_resRate_init hD hBr))
    (family_resRate_init hD hB₁r)) hNZ
  apply family_resRate_mono hD _ hRare
  rintro z E ⟨hER,hE⟩
  by_contra hnot
  let n := D.profile z
  let X : GenX.InMap := P.paddedWith v n (D.seed z)
  let x := familyInput (P := P) (v := v) D z (initCol E)
  let G₀ := familyResampled (P := P) (v := v) D z (initCol E)
  let t := P.scalarsWith n (D.seed z) G₀
  let y := fun i => E i (Fin.last k)
  let W := standardizedWindowNoise (D := D) (P := P) (p := p) (v := v) z E
  have hT : initCol E ∈ T.event z := by
    by_contra hh
    exact hnot (Or.inl (Or.inl (Or.inl ⟨family_restrict_init D z hER,hh⟩)))
  have hP : initCol E ∈ B z := by
    by_contra hh
    exact hnot (Or.inl (Or.inl (Or.inr ⟨hT,hh⟩)))
  have hC : initCol E ∈ B₁ z := by
    by_contra hh
    exact hnot (Or.inl (Or.inr ⟨hT,hh⟩))
  have hW : winAvg (n.1 c) (fun i => |W i|^m) ≤ Hn :=
    le_of_lt (lt_of_not_ge fun hh => hnot (Or.inr ⟨hT,hh⟩))
  obtain ⟨hAC,hScale⟩ := hCoef z (initCol E) hC
  have hAC' : ‖familyRegCoef (D := D) (P := P) (p := p) (v := v) z (initCol E) -
      regCoef P.mat P.tr p.σ (P.freeze p) (P.pop p k).law (P.coef p k) 0‖ ≤ δ := by
    simpa only [dist_eq_norm,referenceRegCoef,zero_pivot_stein h hk hz] using hAC.le
  have hScale' : gsNrm (cls P.mat P.tr) x k ≤ δ := by
    rw [hz,Real.sqrt_zero,sub_zero] at hScale
    exact (le_abs_self _).trans hScale.le
  have hJ (j : ℕ) (hj : j ∈ J) : j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
    ⟨(mem_retained_iff.1 hj).1,(mem_retained_iff.1 hj).2.1⟩
  have hU (j : ℕ) (hj : j ∈ U) : j < k ∧ cls P.mat P.tr j = oppClass P.mat P.tr k :=
    ⟨(mem_retained_iff.1 hj).1,(mem_retained_iff.1 hj).2.1⟩
  obtain ⟨hSX,hSU,hJdet,hUdet⟩ := T.frame z (initCol E) hT
  have hMeans (i : Fin (Width n)) (hi : i.val < n.1 c) :
      |deadLastError (D := D) (P := P) (p := p) (v := v) z E i| ≤
        δ*K₀*featureEnergy P p k (G₀ i,t)+δ*|W i| := by
    have hLev := (T.leverage z (initCol E) hT i).trans_lt (by norm_num : (1/2 : ℝ) < 1)
    have hRow := resGen_row_basis_event P.mat P.tr X E (G := G₀) rfl
      hJ hU hSX hSU hJdet hUdet hLev
    let w := familyResampled (P := P) (v := v) D z E i
    have hInit : Fin.init w = G₀ i := congrFun (family_resampled_init D z E) i
    have hEq : w (Fin.last k) = condMean P.mat P.tr X J U (initCol E) i +
        condScale P.mat P.tr X U (initCol E) i * W i := by
      simp only [GenX.colOf,dite_eq_left (Nat.lt_succ_self k)] at hRow
      exact hRow
    have hMean := active_condMean_sub_bound hl hk (P.coef p k) 0 z (initCol E) i hi
    have hMean' : |condMean P.mat P.tr X J U (initCol E) i -
        featureMean P p k (P.coef p k) 0 (G₀ i,t)| ≤
          δ*K₀*featureEnergy P p k (G₀ i,t) :=
      hMean.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hAC' hK₀)
        (zero_le_one.trans (featureEnergy_one_le _)))
    have hB₀ : |condScale P.mat P.tr X U (initCol E) i| ≤ δ := by
      have hn : 0 ≤ gsNrm (cls P.mat P.tr) x k := Real.sqrt_nonneg _
      have hp : 0 ≤ projU x U i i := projU_diag_nonneg hUdet i
      change |gsNrm (cls P.mat P.tr) x k * √(1-projU x U i i)| ≤ δ
      rw [abs_of_nonneg (mul_nonneg hn (Real.sqrt_nonneg _))]
      refine (mul_le_mul_of_nonneg_left (c := (1 : ℝ)) ?_ hn).trans ?_
      · simpa using Real.sqrt_le_sqrt (show 1-projU x U i i ≤ 1 by linarith)
      · simpa using hScale'
    change |w (Fin.last k)-∑ a ∈ J, P.coef p k a * eg (Fin.init w) a| ≤ _
    rw [hEq,hInit]
    have he : ∑ a ∈ J, P.coef p k a * eg (G₀ i) a = featureMean P p k (P.coef p k) 0 (G₀ i,t) := by
      simp [featureMean,J]
    rw [he,add_sub_right_comm]
    refine (abs_add_le _ _).trans (add_le_add hMean' ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right hB₀ (abs_nonneg _)
  have hPow' : winAvg (n.1 c) (fun i => featureEnergy P p k (G₀ i,t)^m) ≤ H :=
    hPow z (initCol E) hP
  have hAv : winAvg (n.1 c) (fun i => |deadLastError (D := D) (P := P) (p := p) (v := v) z E i|^m) ≤ g δ := by
    calc
      _ ≤ winAvg (n.1 c) (fun i => ((δ*K₀)*featureEnergy P p k (G₀ i,t)+δ*|W i|)^m) :=
        winAvg_mono _ fun i hi => pow_le_pow_left₀ (abs_nonneg _) (hMeans i hi) _
      _ ≤ winAvg (n.1 c) (fun i => (((δ*K₀)^m*featureEnergy P p k (G₀ i,t)^m) +
          δ^m*|W i|^m)*2^(m-1)) := by
        refine winAvg_mono _ fun i _ => ?_
        have hp := add_pow_le (show 0 ≤ δ*K₀*featureEnergy P p k (G₀ i,t) from
          mul_nonneg (mul_nonneg hδ.le hK₀) (zero_le_one.trans (featureEnergy_one_le _)))
          (mul_nonneg hδ.le (abs_nonneg (W i))) m
        simpa only [mul_pow,mul_comm ((2:ℝ)^(m-1))] using hp
      _ ≤ g δ := by
        rw [winAvg_mul_const]
        rw [winAvg_add_window,winAvg_const_mul_window,winAvg_const_mul_window]
        unfold g
        rw [mul_comm ((2:ℝ)^(m-1))]
        exact mul_le_mul_of_nonneg_right (add_le_add
          (mul_le_mul_of_nonneg_left hPow' (pow_nonneg (mul_nonneg hδ.le hK₀) _))
          (mul_le_mul_of_nonneg_left hW (pow_nonneg hδ.le _))) (by positivity)
  exact (not_lt_of_ge hE) (hAv.trans_lt hδE)

end TensorEngine.BorelFeedback.VarDim
