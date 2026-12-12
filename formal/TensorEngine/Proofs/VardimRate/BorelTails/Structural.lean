import TensorEngine.Proofs.VardimRate.BorelTails.RegressionEnvelope
import TensorEngine.Proofs.VardimRate.BorelTails.StructuralStops

open Filter MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)
    (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)

/-- Structural step: exact zero propagation or positive regression, AC, and bounded coefficients/envelopes. -/
lemma borel_tail_structural_succ (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) {k : ℕ}
    (hI : BorelTailInvariant A H G R X k) (hB : StageBudget A H G R X k)
    (hp : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k) →
      ∃ S : ∀ z, Set (Fin (A.N z) → Fin k → ℝ), (∀ z, MeasurableSet (S z)) ∧
        Cheap A H (fun z => Limits.weightLaw (A.N z) k (S z)ᶜ) ∧
        ∀ z E, E ∈ S z → PositivePrefix A k z E) :
    PrefixGood A H R X (k+1) := by
  classical
  let ν := limLaw mat tr σ φ θ k
  let SX := retained mat tr σ φ ν (cls mat tr k)
  let SU := retained mat tr σ φ ν (oppClass mat tr k)
  let q := qStar mat tr σ φ ν
  obtain ⟨Ω,hm,hc,hac,B,hB₀,hrows⟩ := hI.good
  have hΩ : Typical A H k (fun z e => e ∈ Ω z) := hc
  have hpos : Typical A H k (fun z e => 0 < q → PositivePrefix A k z e) := by
    by_cases h : 0 < q
    · obtain ⟨S,_,hs,hgood⟩ := hp h
      have ht : Typical A H k (fun z e => e ∈ S z) := hs
      exact ht.mono fun z e he _ => hgood z e he
    exact Typical.of_eventually (Eventually.of_forall fun _ _ h' => (h h').elim)
  obtain ⟨S,hs,hcheap,hS⟩ := (hΩ.and hpos).measurable
  have hinit : Typical A H (k+1) (fun z E => initCol E ∈ S z) :=
    (show Typical A H k (fun z e => e ∈ S z) from hcheap).init
  have hAC (z) : RestrictedAC (Limits.weightLaw (A.N z) (k+1))
      (limLaw mat tr σ φ θ (k+1)) (initCol ⁻¹' S z) (fun i E => prefixRows A (k+1) z E i) :=
    restrictedAC_succ hφ (A.meas z) (A.rowWeighted z) (hs z)
      (fun e he => (hS z e he).1) (hac z) hB.residual
      (fun h e he => ((hS z e he).2 h).1)
  have extend (K : ℝ) (hk : 0 < K)
      (h : Typical A H (k+1) fun z E => initCol E ∈ S z →
        LastRegression A k z E K ∧
        ∀ i, |GenX.colOf (prefixRows A (k+1) z E) k i| ≤ K * R k (1 + ‖E i‖)) :
      PrefixGood A H R X (k+1) := by
    obtain ⟨T,ht,htc,htg⟩ := (hinit.and h).measurable
    obtain ⟨L,hL,hprop⟩ := propagation hB hB₀ hk
    refine ⟨T,ht,htc,fun z => (hAC z).mono (fun e he => (htg z e he).1),L,hL,?_⟩
    intro z E he
    obtain ⟨h₁,h₂⟩ := htg z E he
    obtain ⟨h₃,h₄⟩ := hrows z _ (hS z _ h₁).1
    exact hprop z E h₃ h₄ (h₂ h₁).1 (h₂ h₁).2
  obtain ⟨L,hL,hsL⟩ := hB.step
  have hq : 0 ≤ q := integral_nonneg fun _ => sq_nonneg _
  rcases hq.eq_or_lt with hz | hq
  · let c := cStar mat tr σ φ ν
    let K := ((∑ j ∈ SX, |c j|) + 1)*B*L
    have hk : 0 < K := by
      unfold K
      positivity
    refine extend K hk ((exact_zero_stop hφ hB hz.symm hm hc hac K).mono ?_)
    intro z E he hE
    refine ⟨he,fun i => ?_⟩
    let r := 1 + ‖E i‖
    have hr : 1 ≤ r := le_add_of_nonneg_right (norm_nonneg _)
    have hpos := (zero_lt_one.trans_le hr).trans_le (hsL r hr).1
    have hu := compatible_of_rows hB hB₀ (hrows z _ (hS z _ hE).1).2 i hsL
    rw [(he.1 hz.symm).2,Finset.sum_apply]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ j ∈ SX, |c j| * (B * (L * R k r)) := by
        refine Finset.sum_le_sum fun j hj => ?_
        obtain ⟨hj',hcls,_⟩ := mem_retained_iff.1 hj
        rw [Pi.smul_apply,smul_eq_mul,abs_mul]
        exact mul_le_mul_of_nonneg_left (hu.1 j hj' hcls) (abs_nonneg _)
      _ ≤ K * R k r := by
        rw [← Finset.sum_mul]
        unfold K
        linarith [mul_pos hB₀ hpos]
  obtain ⟨C,hC,hc'⟩ := positive_stop hφ hI hB
  obtain ⟨D,hD,hen⟩ := innovation_energy A hH k
  let F := ((SX.card + (SU.card:ℝ))*C*B + C*(1 + Real.sqrt (2*C*SU.card*D)*C*B))*L
  let K := max C F
  have hck : C ≤ K := le_max_left _ _
  refine extend K (hC.trans_le hck) ((hc'.init.and hen).mono ?_)
  intro z E he hE
  obtain ⟨hΩ',hg⟩ := hS z _ hE
  have hgood := hg hq
  obtain ⟨ha,hgs,hi,hw⟩ := he.1 hgood
  refine ⟨⟨fun h => (hq.ne' h).elim,fun _ => ⟨hgood.2,ha.trans hck,?_⟩⟩,fun i => ?_⟩
  · have hn : (1:ℝ) ≤ A.N z := by exact_mod_cast A.N_pos z
    have hs' : 1 ≤ Real.sqrt (A.N z) := by simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt hn
    exact (div_le_self (Real.sqrt_nonneg _) hs').trans (hgs.trans hck)
  · let r := 1 + ‖E i‖
    have hr : 1 ≤ r := le_add_of_nonneg_right (norm_nonneg _)
    have hs' := (hsL r hr).1
    have hr' := (zero_lt_one.trans_le hr).trans_le hs'
    have hlast : |E i (Fin.last k)| ≤ L*R k r := by
      refine le_trans ?_ hs'
      exact (by simpa only [Real.norm_eq_abs] using norm_le_pi_norm (E i) (Fin.last k) :
        |E i (Fin.last k)| ≤ ‖E i‖).trans (le_add_of_nonneg_left zero_le_one)
    have hb := compatible_of_rows hB hB₀ (hrows z _ hΩ').2 i hsL
    refine (positive_row_bound ν B C D _ hB₀ hC hD hr'.le i hgood.1 ha hgs hi hw he.2
      hlast hb).trans ?_
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (le_max_right C F) (nonneg_of_mul_nonneg_right hr'.le hL)

end TensorEngine.Programs.Measurable
