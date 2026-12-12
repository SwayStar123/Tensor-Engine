import TensorEngine.Proofs.VardimRate.BetaStar.VarianceExecute
import TensorEngine.Proofs.VardimRate.BetaStar.FreshGain
import TensorEngine.Proofs.VardimRate.BetaStar.VarianceReadoutMean
import TensorEngine.Proofs.VardimRate.BetaStar.ChainLimit
import TensorEngine.Proofs.VardimRate.BetaStar.SquareReadout
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeChain
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessNormalization

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A large incoming spike boosts the variance test, with a fixed probability prefactor. -/
theorem variance_spike_readout (c : C) (D p : ℕ) (hD : 2 ≤ D) (terminal : Bool) :
    ∀ L > (0 : ℝ), ∃ T : ℝ, 1 ≤ T ∧ ∃ ε > (0 : ℝ), ε ≤ 1 ∧ ∃ k > (0 : ℝ), ∃ N : ℕ,
      ∀ n, (∀ c, 0 < n c) → N ≤ n c →
      let P := varianceWitness c D p T terminal
      ENNReal.ofReal k * law P.spec n {W |
        L * (n c : ℝ) ^ (1 / (2 * ((p : ℝ)+1))) ≤ spikeValue P n W (2*(D/2)-2)}
        ≤ P.tail ε n := by
  intro L hL
  let j := 2*(D/2)-1
  have hj : 1 ≤ j := by unfold j; omega
  have hjD : j < D := by unfold j; omega
  let V₀ := gainMean 2 1
  let V₁ := (1+V₀)/2
  have hV₀ : 0 ≤ V₀ := gainMean_nonneg _ _
  have hVlt : V₀ < 1 := gainMean_lt_one 2 (by decide) 1
  have hV₁ : 0 ≤ V₁ := by unfold V₁; positivity
  have hV : V₀ < V₁ := by unfold V₁; linarith
  have hV' : V₁ < 1 := by unfold V₁; linarith
  obtain ⟨U,hU,hgain⟩ := ((eventually_ge_atTop (4:ℝ)).and
    ((gainMean_atTop 2).eventually (Ioi_mem_nhds hV'))).exists
  have hU₀ : 0 ≤ U := (by norm_num : (0:ℝ) ≤ 4).trans hU
  have hU₁ : 1 < U := (by norm_num : (1:ℝ) < 4).trans_le hU
  let p' := 2*p+1
  let ν := chainLimitLaw c j p
  obtain ⟨T,hT,N,hspike⟩ := exists_reluPow_spike ν p'
    (chainLimitLaw_right_pos c j p hj) (chainLimitLaw_integrable_abs_pow c j p (p'+1) hj)
    (B := U) hL (zero_lt_one.trans hU₁)
  let g := reluPow p' T
  have hg : Continuous g := ((continuous_id.sub continuous_const).max continuous_const).pow _
  have hgN (x : ℝ) : 0 ≤ g x := by unfold g reluPow; positivity
  have hgPow (x : ℝ) : g x = reluPow p T x^2 := by
    unfold g reluPow p'
    rw [← pow_mul]
    congr 1
    omega
  have hgI : Integrable g ν := by
    apply (chainLimitLaw_integrable_abs_pow c j p (p'+1) hj).mono' hg.aestronglyMeasurable
    exact ae_of_all _ fun x => by
      rw [Real.norm_eq_abs,abs_of_nonneg (hgN x)]
      exact pow_le_pow_left₀ (le_max_right _ _) (max_le
        ((sub_le_self _ (zero_le_one.trans hT)).trans (le_abs_self _)) (abs_nonneg _)) _
  let I := ∫ x, g x ∂ν
  have hI : 0 < I := reluPow_mean_pos (chainLimitLaw_right_pos c j p hj T) hgI
  have hI' : 0 < ∫ x, reluPow p T x^2 ∂ν := by simpa only [I,hgPow] using hI
  let base := chain c j p (fun x => reluPow p T x^2) false id
  have hBase : base.center (fun _ => 1) = I := by
    rw [show base = chain c j p g false id from congrArg (fun a => chain c j p a false id) (funext (fun x => (hgPow x).symm))]
    simpa only [I,ν,Bool.false_eq_true,if_false] using
      chain_limit_readout c j p hj g id hg false (fun _ => 1) (fun _ => zero_lt_one)
  let Small := if D%2=0 then 1 else V₀
  let Large := if D%2=0 then U else V₁
  have hSL : Small < Large := by unfold Small Large; split <;> assumption
  have hS₀ : 0 ≤ Small := by unfold Small; split <;> positivity
  let a₀ := gainMean 1 Small
  let a₁ := gainMean 1 Large
  let ε := (a₁-a₀)/2
  let q := a₀+ε
  have hε : 0 < ε := half_pos (sub_pos.mpr (gainMean_strictMono 1 one_pos hS₀ hSL))
  have hε₁ : ε ≤ 1 := by unfold ε a₁ a₀; linarith [gainMean_le_one 1 Large,gainMean_nonneg 1 Small]
  have hq : 0 ≤ q := add_nonneg (gainMean_nonneg _ _) hε.le
  have hpref : a₁-q = ε := by unfold q ε; ring
  let b := gainMean 2 U-V₁
  have hb : 0 < b := sub_pos.mpr hgain
  let k := if D%2=0 then ε else b*ε
  have hk : 0 < k := by unfold k; split <;> positivity
  refine ⟨T,hT,ε,hε,hε₁,k,hk,N,?_⟩
  intro n hn hN
  let P := varianceWitness c D p T terminal
  let S := P.spec
  let Z (t : ℕ) := varianceEmit c D p T terminal n t
  let H (t : ℕ) := variancePayload c D p T terminal n t
  let u := L*(n c:ℝ)^(1/(2*((p:ℝ)+1)))
  let i₀ : Fin (n c) := ⟨0, hn c⟩
  let E : Set (WIdx S n → ℝ) := {W | u ≤ Z (j-1) W i₀}
  let F (t d : ℕ) (h : ℝ) : Set (WIdx S n → ℝ) :=
    {W | h ≤ (∑ i, absClip (Z t W i)^d)/n c}
  have hE : MeasurableSet E := measurableSet_le measurable_const
    ((measurable_pi_apply i₀).comp (varianceEmit_measurable c D p hD T terminal n (j-1) (by omega)))
  have hF (t d : ℕ) (ht : t < D+1) (h : ℝ) : MeasurableSet (F t d h) :=
    measurableSet_le measurable_const ((measurable_sum _ fun i _ =>
      (absClip_continuous.measurable.comp ((measurable_pi_apply i).comp
        (varianceEmit_measurable c D p hD T terminal n t ht))).pow_const _).div_const _)
  have hE_stable (W : WIdx S n → ℝ) (A : Matrix (Fin (n c)) (Fin (n c)) ℝ) :
      replaceSquare S n c (fun _ => rfl) (fun _ => rfl) (S.mat j) W A ∈ E ↔ W ∈ E := by
    have hfresh := variance_read_fresh c D p T terminal j hjD le_rfl
    have h := replaceSquare_prefix S n c (fun _ => rfl) (fun _ => rfl) (S.mat j) W A (j-1+1)
      (fun t ht => hfresh t (by omega))
    exact Iff.of_eq (congrArg (fun W => u ≤ W (Fin.last (j-1)) i₀) h)
  have hVar (W : WIdx S n → ℝ) (hW : W ∈ E) : U ≤ (∑ i, H j W i^2)/n c := by
    change u ≤ Z (j-1) W i₀ at hW
    have he : 1/(↑p'+1:ℝ) = 1/(2*((p:ℝ)+1)) := by unfold p'; push_cast; ring_nf
    have h := hspike (n c) hN (Z (j-1) W i₀) (by simpa only [he] using hW)
    have h' : U*(n c:ℝ) ≤ H j W i₀^2 := by
      unfold H
      rw [variancePayload_first c D p hD T terminal n W]
      change _ ≤ ((Real.sqrt (base.center (fun _ => 1)))⁻¹*reluPow p T (Z (j-1) W i₀))^2
      rw [hBase,mul_pow,inv_pow,Real.sq_sqrt hI.le]
      simpa only [← hgPow,I,g] using h
    exact (le_div_iff₀ (by exact_mod_cast hn c)).2
      (h'.trans (single_le_sum (fun i _ => sq_nonneg _) (mem_univ i₀)))
  have hLower : ENNReal.ofReal k * law S n E ≤ law S n (F (D-1) 1 q) := by
    by_cases he : D%2=0
    · have hjEq : j = D-1 := by unfold j; omega
      have h := fresh_gain_lower S n c (hn c) (fun _ => rfl) (fun _ => rfl) (S.mat j)
        (Z j) (H j) (varianceEmit_measurable c D p hD T terminal n j (by omega))
        (varianceEmit_replace c D p T terminal n j hjD le_rfl) hE hE_stable 1 one_pos U q hU₀ hq hVar
      have hpf : gainMean 1 U-q = ε := by simpa only [a₁,Large,if_pos he] using hpref
      simpa only [k,if_pos he,hpf,← hjEq] using h
    · have hjEq : j+1 = D-1 := by unfold j; omega
      have hj' : j+1 < D := by omega
      have hC := fresh_gain_lower S n c (hn c) (fun _ => rfl) (fun _ => rfl) (S.mat j)
        (Z j) (H j) (varianceEmit_measurable c D p hD T terminal n j (by omega))
        (varianceEmit_replace c D p T terminal n j hjD le_rfl) hE hE_stable 2 (by decide) U V₁ hU₀ hV₁ hVar
      have hstable (W : WIdx S n → ℝ) (A : Matrix (Fin (n c)) (Fin (n c)) ℝ) :
          replaceSquare S n c (fun _ => rfl) (fun _ => rfl) (S.mat (j+1)) W A ∈ F j 2 V₁ ↔
            W ∈ F j 2 V₁ := by
        have hh := replaceSquare_prefix S n c (fun _ => rfl) (fun _ => rfl) (S.mat (j+1)) W A (j+1)
          (variance_read_fresh c D p T terminal (j+1) hj' (Nat.le_succ j))
        change (V₁ ≤ (∑ i : Fin (n c), absClip
          (execute S n (replaceSquare S n c (fun _ => rfl) (fun _ => rfl) (S.mat (j+1)) W A)
            (j+1) (Fin.last j) i)^2)/n c) ↔
          (V₁ ≤ (∑ i : Fin (n c), absClip (execute S n W (j+1) (Fin.last j) i)^2)/n c)
        rw [hh]
      have hVariance (W : WIdx S n → ℝ) (hW : W ∈ F j 2 V₁) :
          V₁ ≤ (∑ i, H (j+1) W i ^ 2)/n c := by
        unfold H
        rw [variancePayload_last c D p hD T terminal he n W]
        change V₁ ≤ (∑ i : Fin (n c), absClip (Z j W i)^2)/n c at hW
        simpa only [← abs_clipUnit,sq_abs,Z] using hW
      have hL := fresh_gain_lower S n c (hn c) (fun _ => rfl) (fun _ => rfl) (S.mat (j+1))
        (Z (j+1)) (H (j+1)) (varianceEmit_measurable c D p hD T terminal n (j+1) (by omega))
        (varianceEmit_replace c D p T terminal n (j+1) hj' (Nat.le_succ j))
        (hF j 2 (by omega) V₁) hstable 1 one_pos V₁ q hV₁ hq hVariance
      have hpf : gainMean 1 V₁-q = ε := by simpa only [a₁,Large,if_neg he] using hpref
      have h := (mul_le_mul' (le_refl (ENNReal.ofReal ε)) hC).trans
        (by simpa only [hpf] using hL)
      rw [← mul_assoc,← ENNReal.ofReal_mul hε.le,mul_comm ε] at h
      simpa only [b,k,if_neg he,hjEq,F] using h
  have hν : 0 < minDim n := (lt_inf'_iff _).2 fun s _ => hn s
  have hρ (c : C) : 0 < VardimRate.minimumRatios n c :=
    div_pos (by exact_mod_cast hn c) (by exact_mod_cast hν)
  have hCtr : P.center (VardimRate.minimumRatios n) = a₀ :=
    variance_center_formula c D p hD T terminal _ hρ hI'
  have hRead (W : WIdx S n → ℝ) :
      P.average n W = (∑ i, absClip (Z (D-1) W i))/n c := by
    have hD1 : D-1 < D := by omega
    have eq (i : Fin (n c)) : execute S n W D ⟨D-1,hD1⟩ i = Z (D-1) W i := by
      change execute S n W D ⟨D-1,hD1⟩ i = execute S n W (D-1+1) (Fin.last (D-1)) i
      simp only [execute_at,Fin.val_last,Fin.val_mk]
    have h := square_average_readout c D _ _ _ _ (D-1) hD1 absClip terminal id n (hn c) W
    change P.average n W = (if terminal then id ((∑ i : Fin (n c), absClip
      (execute S n W D ⟨D-1,hD1⟩ i))/n c) else
        ((∑ i : Fin (n c), absClip (execute S n W D ⟨D-1,hD1⟩ i))/n c)) at h
    simpa only [id_eq,ite_self,eq] using h
  change ENNReal.ofReal k*law S n {W | u ≤ spikeValue P n W (2*(D/2)-2)} ≤ P.tail ε n
  have hEeq : {W | u ≤ spikeValue P n W (2*(D/2)-2)} = E := by
    simp only [E,Z,spikeValue,varianceEmit,i₀,P,show j-1 = 2*(D/2)-2 by unfold j; omega] <;> rfl
  rw [hEeq]
  refine hLower.trans (measure_mono ?_)
  intro W hW
  change ε ≤ |P.deviation n W|
  unfold Program.deviation
  rw [hCtr,hRead]
  change q ≤ (∑ i, absClip (Z (D-1) W i)^1)/n c at hW
  simp only [pow_one,q] at hW
  exact (by linarith only [hW] : ε ≤ (∑ i, absClip (Z (D-1) W i))/n c-a₀).trans (le_abs_self _)

/-- A normalized polynomial readout converts one large coordinate into unit deviation. -/
theorem power_spike_readout (c : C) (D p out : ℕ) (hD : 1 ≤ D) (terminal : Bool) :
    ∀ L > (0 : ℝ), ∃ T : ℝ, 1 ≤ T ∧ ∃ N : ℕ, ∀ n, (∀ c, 0 < n c) → N ≤ n c →
      let P := powerWitness c D p out T terminal
      {W | L * (n c : ℝ) ^ (1 / ((out : ℝ)+1)) ≤ spikeValue P n W (D-1)}
        ⊆ {W | (1 : ℝ) ≤ |P.deviation n W|} := by
  intro L hL
  let ν := chainLimitLaw c D p
  obtain ⟨T,hT,N,hspike⟩ := exists_reluPow_spike ν out
    (chainLimitLaw_right_pos c D p hD) (chainLimitLaw_integrable_abs_pow c D p (out+1) hD)
    (B := 2) hL (by norm_num)
  let g := reluPow out T
  have hg : Continuous g := (((continuous_id.sub continuous_const).max continuous_const).pow _)
  have hgN (x : ℝ) : 0 ≤ g x := by unfold g reluPow; positivity
  have hgInt : Integrable g ν := by
    apply (chainLimitLaw_integrable_abs_pow c D p (out+1) hD).mono' hg.aestronglyMeasurable
    filter_upwards [] with x
    rw [Real.norm_eq_abs,abs_of_nonneg (hgN x)]
    exact pow_le_pow_left₀ (le_max_right _ _) (max_le
      ((sub_le_self _ (zero_le_one.trans hT)).trans (le_abs_self _)) (abs_nonneg _)) _
  let I := ∫ x, g x ∂ν
  have hI : 0 < I := reluPow_mean_pos (chainLimitLaw_right_pos c D p hD T) hgInt
  let F (x : ℝ) := I⁻¹*g x
  let base := chain c D p g false id
  have hbase : base.center (fun _ => 1) = I := by
    simpa only [base,I,ν,if_false,Bool.false_eq_true] using
      chain_limit_readout c D p hD g id hg false (fun _ => 1) (fun _ => zero_lt_one)
  refine ⟨T,hT,N,?_⟩
  intro n hn hN
  dsimp only
  intro W hW
  let P := powerWitness c D p out T terminal
  have he : P = chain c D p F terminal (fun x => min x 2) := by
    unfold P powerWitness
    change chain c D p (fun x => (base.center (fun _ => 1))⁻¹*g x) terminal _ = _
    rw [hbase]
  have hν : 0 < minDim n := (lt_inf'_iff _).2 fun s _ => hn s
  have hρ (j : C) : 0 < VardimRate.minimumRatios n j :=
    div_pos (by exact_mod_cast hn j) (by exact_mod_cast hν)
  have hctr : P.center (VardimRate.minimumRatios n) = 1 := by
    rw [he,chain_limit_readout c D p hD F _ (hg.const_mul _) terminal _ hρ]
    rw [show ∫ x, F x ∂ν = 1 by unfold F; rw [integral_const_mul]; exact inv_mul_cancel₀ hI.ne']
    cases terminal <;> norm_num
  let S := P.spec
  let j : Fin D := ⟨D-1,by omega⟩
  have hread : execute S n W D j 0 = spikeValue P n W (D-1) := by
    simp only [spikeValue,execute_at,Fin.val_last,S,j]
  have hl : (2:ℝ)*(n c:ℝ) ≤ F (execute S n W D j 0) := by
    rw [hread]
    exact hspike (n c) hN _ hW
  have hmn : (2:ℝ) ≤ (∑ i : Fin (n c), F (execute S n W D j i))/n c := by
    apply (le_div_iff₀ (by exact_mod_cast hn c)).2
    exact hl.trans (single_le_sum (f := fun i : Fin (n c) => F (execute S n W D j i))
       (fun i _ => mul_nonneg (inv_nonneg.mpr hI.le) (hgN _))
       (mem_univ (⟨0, hn c⟩ : Fin (n c))))
  have hav : P.average n W =
      if terminal then min ((∑ i : Fin (n c), F (execute S n W D j i))/n c) 2
      else (∑ i : Fin (n c), F (execute S n W D j i))/n c := by
    let f₀ (x : ℝ) := (base.center (fun _ => 1))⁻¹ * g x
    have hf₀ : f₀ = F := by unfold f₀ F; rw [hbase]
    have h := square_average_readout c D _ _ _ _ (D-1) j.isLt f₀ terminal
      (fun x => min x 2) n (hn c) W
    change P.average n W = (if terminal then min ((∑ i : Fin (n c), f₀ (execute S n W D j i))/n c) 2
      else (∑ i : Fin (n c), f₀ (execute S n W D j i))/n c) at h
    simpa only [hf₀] using h
  have hv : 2 ≤ P.average n W := by
    rw [hav]
    cases terminal <;> simp only [if_true,if_false,Bool.false_eq_true,min_eq_right hmn,hmn,le_rfl]
  change (1:ℝ) ≤ |P.deviation n W|
  unfold Program.deviation
  rw [hctr]
  exact (by linarith only [hv] : (1:ℝ) ≤ P.average n W-1).trans (le_abs_self _)

end TensorEngine.VardimReal.BetaStar
