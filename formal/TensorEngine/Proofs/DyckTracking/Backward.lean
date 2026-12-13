/- P479 Lemma 2(3), with the conditional expectation specified by its pairing with every bounded prefix test. -/
import TensorEngine.Proofs.DyckTracking.Population

open MeasureTheory ProbabilityTheory Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}

omit [Fintype C] [Nonempty C] in
private lemma pull_prefix {V l S : ℝ} {d : ℕ} {b : Region U K R → ℕ → ℝ}
    {m : Region U K R → Row k → ℝ} {s : Region U K R → ℝ}
    (H : Transition (laws U K R k) (laws U K R (k+1)) V d l S b m s)
    [∀ i, IsProbabilityMeasure (laws U K R k i)] (i : Region U K R) (ht : t ≤ k)
    {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f)
    {ψ : Row t → ℝ} (hψ : Measurable ψ) (hb : ∃ L, ∀ u, |ψ u| ≤ L) :
    ∫ u, ψ (GenX.restrRow (Nat.le_succ_of_le ht) u) * f u ∂laws U K R (k+1) i =
      ∫ u, ψ (GenX.restrRow ht u) * kernel (m i) (s i) f u ∂laws U K R k i := by
  let G := fun u => ψ (GenX.restrRow (Nat.le_succ_of_le ht) u)
  have hG : PolyBounded G := by
    obtain ⟨L,hL⟩ := hb
    exact ⟨L,0,fun u => by simpa using hL (GenX.restrRow (Nat.le_succ_of_le ht) u)⟩
  have he (u : Row k) (y) : G (append u y) = ψ (GenX.restrRow ht u) := by
    refine congrArg ψ (funext fun j => ?_)
    exact Fin.snoc_castSucc (α := fun _ => ℝ) y u (Fin.castLE ht j)
  rw [H.integral i (f := fun u => G u * f u)
    ((hψ.comp (GenX.measurable_restrRow _)).mul hf) (hG.mul hg)]
  simp only [kernel, he, integral_const_mul]

/-- A version on the whole prefix, with oscillation at t bounded by the path budget even off support. -/
def Backward (U : Usage C M) (K : ℕ) (R : ℝ) (k t : ℕ) (ht : t < k) : Prop :=
  ∀ p : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∃ q : ℕ, ∀ (i : Region U K R) A w (f : Row k → ℝ), Osc A p w f →
    ∃ (g : Row (t+1) → ℝ) (v : ℕ → ℝ), Osc (A*B) q v g ∧ v t ≤ budget U i.val k t w ∧
      ∀ ψ : Row (t+1) → ℝ, Measurable ψ → (∃ L, ∀ u, |ψ u| ≤ L) →
        ∫ u, ψ (GenX.restrRow ht u) * f u ∂lawAt U i.val k =
          ∫ u, ψ u * g u ∂lawAt U i.val (t+1)

/-- Iterating the transition estimate costs exactly the read-path weights. -/
theorem dyck_backward (h : Admissible U K) (hR : 0 ≤ R) (hk : k ≤ K) (ht : t < k) :
    Backward U K R k t ht := by
  induction k with
  | zero => omega
  | succ k ih =>
    intro p
    rcases Nat.lt_succ_iff_lt_or_eq.mp ht with ht | he
    · obtain ⟨V,d,l,S,H⟩ := (dyck_population h hR hk).steps k (Nat.lt_succ_self _)
      obtain ⟨B,hB,q,hq⟩ := ih (Nat.le_of_succ_le hk) ht (d*(p+1))
      let C₀ := kernelCost V S p + shiftCost V S l p * V
      have hp : ∀ i, IsProbabilityMeasure (laws U K R k i) :=
        fun i => population_probability h.borel (Nat.le_of_succ_le hk)
      refine ⟨|C₀| * B,by positivity,q,fun i A w f hf => ?_⟩
      obtain ⟨g,v,hg,hv,hpair⟩ := hq i _ _ _ (kernel_osc (H.channel i) hf)
      rw [budget_step U i.val ht] at hv
      have hc : 0 ≤ C₀ := by
        have hn := (H.channel i).nonneg
        have hs := (H.channel i).scale.trans (H.channel i).high
        have hl := (H.channel i).low
        have := gauss_moment_nonneg p
        have := gauss_moment_nonneg (p+2)
        unfold C₀ kernelCost shiftCost
        positivity
      rw [abs_of_nonneg hc, ← mul_assoc]
      refine ⟨g,v,hg,hv,fun ψ hm hb => ?_⟩
      exact (pull_prefix H i ht hf.meas ⟨_,_,hf.growth⟩ hm hb).trans (hpair ψ hm hb)
    · subst t
      refine ⟨1,zero_le_one,p,fun i A w f hf => ⟨f,w,?_,budget_last _ _ _ hf.weights,fun _ _ _ => rfl⟩⟩
      rwa [mul_one]

end TensorEngine.DyckTracking
