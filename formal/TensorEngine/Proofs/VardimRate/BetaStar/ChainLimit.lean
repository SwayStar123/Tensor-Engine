-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeChain
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessScalar
import TensorEngine.Proofs.VardimRate.BetaStar.SquareReadout
import TensorEngine.Proofs.VardimPL.PlusMaster

open MeasureTheory ProbabilityTheory Finset Filter
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The refocusing prefix is moment free and has jointly PL inputs. -/
theorem chain_regular (c : C) (D p : ℕ) :
    FeedbackPLProgram (chain c D p id false id).spec (D+1) (p+1) p := by
  refine ⟨by positivity,?_,?_⟩
  · intro k hk
    let f (u : Fin k → ℝ) :=
      let j := if k = D-1 ∧ D%2=0 then k-1 else k
      if k < D then if j = 0 then 1 else if j%2=1 then
        reluPow p 0 (readAt u (j-1)) else readAt u (j-1)
      else 0
    have hf : Limits.PseudoLipschitz f (p+1) p := by
      have hL : 0 ≤ (p:ℝ)+1 := by positivity
      let t := if k = D-1 ∧ D%2=0 then k-1 else k
      change Limits.PseudoLipschitz (fun u : Fin k → ℝ =>
        if k < D then if t = 0 then 1 else if t%2=1 then
          reluPow p 0 (readAt u (t-1)) else readAt u (t-1) else 0) ((p:ℝ)+1) p
      by_cases h : k < D
      · simp only [if_pos h]
        by_cases ht : t = 0
        · simp only [if_pos ht]
          exact constant_pl hL 1
        · simp only [if_neg ht]
          by_cases ho : t%2=1
          · simp only [if_pos ho]
            exact readAt_pl hL (by simpa using reluPow_pl p 0)
          · simp only [if_neg ho]
            apply readAt_pl (f := id) hL
            intro x y
            have hbase : 1 ≤ (1+‖x‖+‖y‖)^p := one_le_pow₀ (by linarith [norm_nonneg x,norm_nonneg y])
            have hp₁ : (1:ℝ) ≤ (p:ℝ)+1 := by exact le_add_of_nonneg_left (Nat.cast_nonneg p)
            exact le_mul_of_one_le_left (abs_nonneg _) (one_le_mul_of_one_le_of_one_le hp₁ hbase)
      · simp only [if_neg h]
        exact constant_pl hL 0
    simpa only [chain,square,one_mul,f] using pseudoLipschitz_comp_natAdd hf (by positivity)
  · intro j _
    simp only [chain,square,Bool.false_and,if_false]
    exact constant_pl (by positivity) 0

/-- The one-coordinate law of the final row of the refocusing limit. -/
def chainLimitLaw (c : C) (D p : ℕ) : Measure ℝ :=
  let S := (chain c D p id false id).spec
  let ρ : C → ℝ := fun _ => 1
  (multivariateGaussian 0 ((S.stage ρ (D+1)).hatCov (D+1))).map
    (fun h => readAt (S.realRow ρ (D+1) c h) (D-1))

theorem chain_read_continuous (c : C) (D p : ℕ) (hD : 1 ≤ D) :
    let S := (chain c D p id false id).spec
    let ρ : C → ℝ := fun _ => 1
    Continuous (fun h => readAt (S.realRow ρ (D+1) c h) (D-1)) := by
  let S := (chain c D p id false id).spec
  let ρ : C → ℝ := fun _ => 1
  let j : Fin (D+1) := ⟨D-1,by omega⟩
  have hP : PLProgram S (D+1) (freezeConst (p+1) p (D+1) (fun _ => 0)) p :=
    (chain_regular c D p).freeze_pl (fun _ => 0)
  obtain ⟨K,e,hK⟩ := S.exists_prefixPL_row hP (S.stage ρ (D+1)).coef le_rfl j
  change Continuous (fun h => readAt (S.realRow ρ (D+1) c h) (D-1))
  have he (h : EuclideanSpace ℝ (Fin (D+1))) : readAt (S.realRow ρ (D+1) c h) (D-1) =
       S.realRow ρ (D+1) c h j := dif_pos j.isLt
  simp_rw [he]
  unfold Spec.realRow
  have hc : S.outputClass j = c := by simp [S,chain,square,Spec.outputClass]
  simp only [show (⟨D-1,j.isLt⟩ : Fin (D+1)) = j from rfl,if_pos hc]
  exact hK.continuous _

/-- Polynomial moments of the normalized limiting coordinate are integrable. -/
theorem chainLimitLaw_integrable_abs_pow (c : C) (D p r : ℕ) (hD : 1 ≤ D) :
    Integrable (fun x : ℝ => |x| ^r) (chainLimitLaw c D p) := by
  let S := (chain c D p id false id).spec
  let ρ : C → ℝ := fun _ => 1
  let j : Fin (D+1) := ⟨D-1,by omega⟩
  have hP : PLProgram S (D+1) (freezeConst (p+1) p (D+1) (fun _ => 0)) p :=
    (chain_regular c D p).freeze_pl (fun _ => 0)
  obtain ⟨K,e,hK⟩ := S.exists_prefixPL_row hP (S.stage ρ (D+1)).coef le_rfl j
  let ν := multivariateGaussian 0 ((S.stage ρ (D+1)).hatCov (D+1))
  let F (z : EuclideanSpace ℝ (Fin (D+1))) := readAt (S.realRow ρ (D+1) c z) (D-1)
  have hF : Continuous F := chain_read_continuous c D p hD
  unfold chainLimitLaw
  change Integrable _ (ν.map F)
  have hm : AEStronglyMeasurable (fun x : ℝ => |x|^r) (ν.map F) :=
    (continuous_abs.pow r).aestronglyMeasurable
  rw [integrable_map_measure hm hF.measurable.aemeasurable]
  have bound (z : EuclideanSpace ℝ (Fin (D+1))) :
      |F z| ≤ K*(1+∑ i : Fin (D+1), |z.ofLp i|)^(e+1) := by
    have hc : S.outputClass j = c := by simp [S,chain,square,Spec.outputClass]
    have he : F z = S.realRow ρ (D+1) c z j := dif_pos j.isLt
    rw [he,Spec.realRow,if_pos hc]
    simpa only [padHats,dif_pos (Fin.isLt _)] using hK.2 (padHats z)
  let B := K*(max 1 (D+1:ℝ))^(e+1)
  have hB : 0 ≤ B := mul_nonneg hK.nonneg (by positivity)
  refine (((Identify.integrable_one_add_norm_pow ν ((e+1)*r)).const_mul (B^r)).mono'
    (((continuous_abs.comp hF).pow r).aestronglyMeasurable) (ae_of_all _ fun z => ?_))
  have hs : (∑ i : Fin (D+1), |z.ofLp i|) ≤ (D+1:ℝ)*‖z‖ := by
    have h' (i : Fin (D+1)) : |z.ofLp i| ≤ ‖z‖ := by
      simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le z i
    simpa [nsmul_eq_mul] using sum_le_sum (s := univ) (fun i _ => h' i)
  have hbase : 1+(∑ i : Fin (D+1), |z.ofLp i|) ≤ (max 1 (D+1:ℝ))*(1+‖z‖) := by
    rw [mul_add,mul_one]
    linarith only [hs,le_max_left (1:ℝ) (D+1),mul_le_mul_of_nonneg_right
      (le_max_right (1:ℝ) (D+1)) (norm_nonneg z)]
  have hh := (bound z).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) hbase _) hK.nonneg)
  rw [mul_pow,← mul_assoc] at hh
  simp only [Function.comp_apply,Real.norm_eq_abs,abs_of_nonneg (by positivity : 0 ≤ |F z| ^r)]
  exact (pow_le_pow_left₀ (abs_nonneg _) hh r).trans_eq (by rw [mul_pow,← pow_mul] <;> rfl)

/-- A fixed positive coordinate tail propagates to the limiting row law by the shipped L¹ master theorem. -/
theorem chainLimitLaw_right_pos (c : C) (D p : ℕ) (hD : 1 ≤ D) (T : ℝ) :
    0 < chainLimitLaw c D p {y | T < y} := by
  let P := chain c D p id false id
  let S := P.spec
  let j : Fin (D+1) := ⟨D-1,by omega⟩
  let ψ (u : Fin (D+1) → ℝ) := min (max (u j-T) 0) 1
  let N (n : ℕ) (_ : C) := n
  let ρ : C → ℝ := fun _ => 1
  let ν := multivariateGaussian 0 ((S.stage ρ (D+1)).hatCov (D+1))
  let F (h : EuclideanSpace ℝ (Fin (D+1))) := readAt (S.realRow ρ (D+1) c h) (D-1)
  let val := S.realLimit ρ c ψ
  have hψ : Limits.PseudoLipschitz ψ 1 0 := by
    intro x y
    simp only [ψ,pow_zero,mul_one,one_mul]
    refine (min_const_lip 1 _ _).trans ?_
    have hh := abs_max_sub_max_le_max (x j-T) 0 (y j-T) 0
    have hs : |x j - T - (y j - T)| = |x j - y j| := by
      congr 1
      ring
    rw [hs,sub_self,abs_zero,max_eq_left (abs_nonneg (x j-y j))] at hh
    exact hh.trans (by simpa only [Real.norm_eq_abs,Pi.sub_apply] using norm_le_pi_norm (x-y) j)
  have hn (c : C) : Tendsto (fun n => (N n c:ℝ)/n) atTop (𝓝 1) :=
    tendsto_const_nhds.congr' ((eventually_ge_atTop (1:ℕ)).mono fun n hn => by
      dsimp [N]
      rw [div_self (by exact_mod_cast (show n ≠ 0 by omega))])
  let avg (n : ℕ) (W : WIdx S (N n) → ℝ) := empiricalAverage S (N n) (execute S (N n) W (D+1)) c ψ
  have hconv := (netsor_plus_master_vardim_real_feedback_pl S (chain_regular c D p)
    ρ (fun _ => zero_lt_one) c ψ hψ N hn).2.2 1 le_rfl
  have hE : Tendsto (fun n => ∫ W, |avg n W-val| ∂law S (N n)) atTop (𝓝 0) := by
    simpa only [avg,val,pow_one,show S.freeze (S.alpha ρ) = S from rfl] using hconv.1.2
  obtain ⟨k,hk,b,hb,n₀,hspike⟩ := chain_coordinate_tail c D p hD
  let u := max 0 (T+1)
  let a := k*Real.exp (-(b*u^(2/((p:ℝ)+1)^((D-1)/2))))
  have ha : 0 < a := mul_pos hk (Real.exp_pos _)
  have hsum (n : ℕ) (hn : max n₀ 1 ≤ n) : a ≤ ∫ W, avg n W ∂law S (N n) := by
    let f (W : WIdx S (N n) → ℝ) (i : Fin n) := ψ (history S c (execute S (N n) W (D+1)) i)
    have hc : S.outputClass j = c := by simp [S,P,chain,square,Spec.outputClass]
    have hi0 : 0 < n := by omega
    let i₀ : Fin n := ⟨0,hi0⟩
    have hf' (W : WIdx S (N n) → ℝ) (i : Fin n) :
        f W i = min (max (execute S (N n) W (D+1) j i-T) 0) 1 := by
      simp only [f,ψ,history,if_pos hc]
    have hfC (i : Fin n) : Continuous fun W => f W i := by
      simp_rw [hf']
      exact (((continuous_chain_execute c D p id false id _ _ le_rfl j i).sub continuous_const).max
        continuous_const).min continuous_const
    have hfN (W : WIdx S (N n) → ℝ) (i : Fin n) : 0 ≤ f W i := by rw [hf']; positivity
    have hf1 (W : WIdx S (N n) → ℝ) (i : Fin n) : f W i ≤ 1 := by rw [hf']; exact min_le_right _ _
    have hfI (i : Fin n) : Integrable (fun W => f W i) (law S (N n)) :=
      (integrable_const (1:ℝ)).mono' (hfC i).aestronglyMeasurable
        (ae_of_all _ fun W => by rw [Real.norm_eq_abs,abs_of_nonneg (hfN W i)]; exact hf1 W i)
    have hEq (i : Fin n) : (∫ W, f W i ∂law S (N n)) = ∫ W, f W i₀ ∂law S (N n) := by
      let π (d : C) : Equiv.Perm (Fin (N n d)) := Equiv.swap i i₀
      have hpres := permuteWeights_measurePreserving S π
      have hpt (W : WIdx S (N n) → ℝ) : f (permuteWeights S π W) i = f W i₀ := by
        simp only [hf',execute_permute S,permuteHistory,hc,coordinateMap,dif_pos i.isLt]
        have hi : i.val < N n c := i.isLt
        simp [π,hi]
      have hm : AEStronglyMeasurable (fun W => f W i)
          ((law S (N n)).map (permuteWeights S π)) := by
        rw [hpres.map_eq]
        exact (hfI i).aestronglyMeasurable
      have he := integral_map hpres.aemeasurable hm
      rw [hpres.map_eq] at he
      simpa only [hpt] using he
    have hAvg : (∫ W, avg n W ∂law S (N n)) = ∫ W, f W i₀ ∂law S (N n) := by
      change (∫ W, (∑ i : Fin n, f W i)/n ∂law S (N n)) = _
      rw [integral_div,integral_finsetSum _ (fun i _ => hfI i)]
      simp only [hEq,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
      exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hi0.ne')
    rw [hAvg]
    let E : Set (WIdx S (N n) → ℝ) := {W | u ≤ spikeValue P (N n) W (D-1)}
    have hEm : MeasurableSet E := measurableSet_le measurable_const
      (continuous_chain_execute c D p id false id _ _ (by omega) (Fin.last (D-1)) 0).measurable
    have haE : ENNReal.ofReal a ≤ law S (N n) E := hspike id false id _ (fun _ => hi0)
      ((le_max_left _ _).trans hn) u (le_max_left _ _)
    have hl (W : WIdx S (N n) → ℝ) : E.indicator (fun _ => (1:ℝ)) W ≤ f W i₀ := by
      by_cases h : W ∈ E
      · rw [Set.indicator_of_mem h,hf']
        apply le_min _ le_rfl
        apply le_max_of_le_left
        have he : spikeValue P (N n) W (D-1) = execute S (N n) W (D+1) j 0 := by
          simp only [spikeValue,execute_at,Fin.val_last,j,S,P]
        have hx : max 0 (T+1) ≤ spikeValue P (N n) W (D-1) := h
        rw [he] at hx
        linarith only [(le_max_right (0:ℝ) (T+1)).trans hx]
      · rw [Set.indicator_of_notMem h]
        exact hfN _ _
    have h₁ := integral_mono ((integrable_const (1:ℝ)).indicator hEm) (hfI i₀) hl
    rw [integral_indicator hEm,setIntegral_const,smul_eq_mul,mul_one] at h₁
    exact ((ENNReal.ofReal_le_iff_le_toReal (by exact measure_ne_top _ _)).mp haE).trans h₁
  have hval : a ≤ val := by
    by_contra! h
    obtain ⟨n,hn,hn'⟩ := ((eventually_ge_atTop (max n₀ 1)).and
      (hE.eventually (Iio_mem_nhds (sub_pos.mpr h)))).exists
    have hI : Integrable (avg n) (law S (N n)) := by
      refine (integrable_const (1:ℝ)).mono' ?_ ?_
      · exact ((measurable_sum _ fun i _ => hψ.continuous.measurable.comp
          (Measurable.of_eval fun k => by
            unfold history
            split
            · exact (continuous_chain_execute c D p id false id _ _ le_rfl k i).measurable
            · exact measurable_const)).div_const _).aestronglyMeasurable
      · exact ae_of_all _ fun W => by
          have hfn (u : Fin (D+1) → ℝ) : 0 ≤ ψ u := by unfold ψ; positivity
          change |(∑ i : Fin n, ψ (history S c (execute S (N n) W (D+1)) i)) / (n:ℝ)| ≤ 1
          rw [abs_of_nonneg (div_nonneg (sum_nonneg fun _ _ => hfn _) (Nat.cast_nonneg _))]
          apply (div_le_iff₀ (by exact_mod_cast (by omega : 0<n))).2
          rw [one_mul]
          simpa only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one] using
            (sum_le_sum (s := (univ : Finset (Fin n))) fun i _ => min_le_right (max _ _) (1:ℝ))
    have hbnd := integral_mono ((hI.sub (integrable_const val))) (hI.sub (integrable_const val)).abs
      (fun _ => le_abs_self _)
    change (∫ (W : WIdx S (N n) → ℝ), avg n W - val ∂law S (N n)) ≤
      ∫ (W : WIdx S (N n) → ℝ), |avg n W - val| ∂law S (N n) at hbnd
    rw [integral_sub hI (integrable_const val),integral_const,probReal_univ,one_smul] at hbnd
    linarith only [hsum n hn,hn',hbnd]
  have hpos : 0 < ∫ y, min (max (y-T) 0) 1 ∂chainLimitLaw c D p := by
    change 0 < ∫ y, min (max (y-T) 0) 1 ∂ν.map F
    have hF : Continuous F := chain_read_continuous c D p hD
    have hf : AEStronglyMeasurable (fun y : ℝ => min (max (y-T) 0) 1) (ν.map F) :=
      (((continuous_id.sub continuous_const).max continuous_const).min continuous_const).aestronglyMeasurable
    rw [integral_map hF.measurable.aemeasurable hf]
    have he : (∫ h, min (max (F h-T) 0) 1 ∂ν) = val := by
      unfold F val Spec.realLimit ψ
      simp only [readAt,dif_pos (show D-1 < D+1 from j.isLt)] <;> rfl
    rw [he]
    exact ha.trans_le hval
  by_contra! h
  have hn : ∀ᵐ y ∂chainLimitLaw c D p, ¬T < y := measure_eq_zero_iff_ae_notMem.mp (le_antisymm h bot_le)
  have he : (fun y : ℝ => min (max (y-T) 0) 1) =ᵐ[chainLimitLaw c D p] 0 := by
    filter_upwards [hn] with y hy
    simp [max_eq_right (sub_nonpos.mpr (le_of_not_gt hy))]
  rw [integral_congr_ae he] at hpos
  change 0 < ∫ _ : ℝ, (0:ℝ) ∂chainLimitLaw c D p at hpos
  rw [integral_zero] at hpos
  exact (lt_irrefl 0) hpos

/-- Vector and terminal-scalar reads use exactly the same limiting chain coordinate. -/
theorem chain_limit_readout (c : C) (D p : ℕ) (hD : 1 ≤ D) (f test : ℝ → ℝ) (hf : Continuous f)
    (terminal : Bool) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) :
    (chain c D p f terminal test).center ρ =
      if terminal then test (∫ x, f x ∂chainLimitLaw c D p) else ∫ x, f x ∂chainLimitLaw c D p := by
  let P := chain c D p f terminal test
  let S := P.spec
  let V := (chain c D p id false id).spec
  let j : Fin D := ⟨D-1,by omega⟩
  let j' : Fin (D+1) := Fin.castLE (Nat.le_succ D) j
  have hfrozen (a : ℕ → ℝ) : S.freeze a = S := rfl
  have hS (a : ℕ) (ε : Fin a → ℝ) : S.σ a*S.φ a 0 ε = V.σ a*V.φ a 0 ε := rfl
  have hbase : ∀ k (g : (Fin k → ℝ) → ℝ), S.realLimit ρ c g = V.realLimit ρ c g := by
    intro k g
    exact V.realLimit_congr_input ρ S.φ S.ψ (fun t _ => hS t) c g
  have hcenter : V.realLimit ρ c (fun u => f (u j')) = ∫ x, f x ∂chainLimitLaw c D p := by
    have hstage := square_stage_ratios c V (fun _ => rfl) (fun _ => rfl) ρ (hρ c).ne' (D+1)
    let ν := multivariateGaussian 0 ((V.stage (fun _ => 1) (D+1)).hatCov (D+1))
    let F (h : EuclideanSpace ℝ (Fin (D+1))) := readAt (V.realRow (fun _ => 1) (D+1) c h) (D-1)
    have hF : Continuous F := chain_read_continuous c D p hD
    change (∫ h, f (V.realRow ρ (D+1) c h j') ∂multivariateGaussian 0 ((V.stage ρ (D+1)).hatCov (D+1))) =
      ∫ x, f x ∂ν.map F
    rw [integral_map hF.measurable.aemeasurable hf.aestronglyMeasurable,hstage]
    simp only [F,readAt,dif_pos (show D-1 < D+1 from j'.isLt),Spec.realRow,hstage] <;> rfl
  have hP (b : Bool) (hb : terminal = b) : (chain c D p f b test).center ρ = P.center ρ :=
    congrArg (fun a => (chain c D p f a test).center ρ) hb.symm
  cases ht : terminal
  · have he : P.center ρ = S.realLimit ρ c (fun u => f (u j')) := by
      unfold Program.center Spec.classRowLimit
      change (S.freeze (S.alpha ρ)).realLimit ρ c _ = _
      rw [hfrozen]
      congr 1
      funext u
      simp only [P,chain,square,ht,Bool.false_eq_true,if_false,readAt,dif_pos (show D-1 < D+1 from j'.isLt)]
      exact congrArg f (Fin.append_right _ u (⟨D-1,j'.isLt⟩ : Fin (D+1)))
    simp only [if_false,Bool.false_eq_true]
    rw [hP false ht]
    exact he.trans ((hbase _ _).trans hcenter)
  · have he : P.center ρ = test (S.alpha ρ D) := by
      unfold Program.center Spec.classRowLimit Spec.realLimit
      change (∫ h, P.test (Fin.append (fun b : Fin (D+1) => S.alpha ρ b) (S.realRow ρ (D+1) c h))
        ∂multivariateGaussian 0 ((S.stage ρ (D+1)).hatCov (D+1))) = _
      simp only [P,chain,square,ht,if_true,Fin.append_left,Fin.val_last,
        integral_const,probReal_univ,one_smul]
    have hα : S.alpha ρ D = S.realLimit ρ c (fun u => f (u j)) := by
      rw [Spec.alpha.eq_1,hfrozen]
      congr 1
      funext u
      simp only [S,P,chain,square,ht,Bool.true_and,decide_true,if_true,readAt,dif_pos (show D-1 < D from j.isLt)] <;> rfl
    have hPL : PLProgram V (D+1) (freezeConst (p+1) p (D+1) (fun _ => 0)) p :=
      (chain_regular c D p).freeze_pl (fun _ => 0)
    rw [hP true ht,he,hα,hbase]
    simp only [if_true]
    exact congrArg test ((square_realLimit_prefix V ρ hPL hρ c (Nat.le_succ D) f hf j).symm.trans hcenter)

end TensorEngine.VardimReal.BetaStar
