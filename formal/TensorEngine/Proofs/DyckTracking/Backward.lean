/- P479 Lemma 2(3), with the conditional expectation specified by its pairing with every bounded prefix test. -/
import TensorEngine.Proofs.DyckTracking.Population

open MeasureTheory ProbabilityTheory Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {U : Usage C M}
  {N : ι → PosProfile C} {ρ : ι → ℝ}

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma pull_prefix {d : ℕ} {V l S : ι → ℝ} {b : ι → ℕ → ℝ} {m : ι → Row k → ℝ} {s : ι → ℝ}
    {μ : ι → Measure (Row k)} {ν : ι → Measure (Row (k+1))}
    (H : Transition μ ν d V l S b m s) [∀ i, IsProbabilityMeasure (μ i)] (i : ι) (ht : t ≤ k)
    {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f)
    {ψ : Row t → ℝ} (hψ : Measurable ψ) (hb : ∃ L, ∀ u, |ψ u| ≤ L) :
    ∫ u, ψ (GenX.restrRow (Nat.le_succ_of_le ht) u) * f u ∂ν i =
      ∫ u, ψ (GenX.restrRow ht u) * kernel (m i) (s i) f u ∂μ i := by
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

variable (U N ρ) in
/-- A version on the whole prefix, with oscillation at t bounded by the path budget even off support. -/
def Backward (k t : ℕ) (ht : t < k) : Prop :=
  ∀ p : ℕ, ∃ (B : ℝ) (c q : ℕ), 0 ≤ B ∧ ∀ (i : ι) A w (f : Row k → ℝ), Osc A p w f →
    ∃ (g : Row (t+1) → ℝ) (v : ℕ → ℝ), Osc (A*B*ρ i ^ c) q v g ∧ v t ≤ budget U (N i) k t w ∧
      ∀ ψ : Row (t+1) → ℝ, Measurable ψ → (∃ L, ∀ u, |ψ u| ≤ L) →
        ∫ u, ψ (GenX.restrRow ht u) * f u ∂lawAt U (N i) k =
          ∫ u, ψ u * g u ∂lawAt U (N i) (t+1)

/-- Iterating the transition estimate costs exactly the read-path weights. -/
theorem dyck_backward (h : Admissible U K) (hk : k ≤ K) (ht : t < k) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Backward U N ρ k t ht := by
  induction k with
  | zero => omega
  | succ k ih =>
    intro p
    have h1 i : 1 ≤ ρ i := one_le_size.trans (hρ i)
    rcases Nat.lt_succ_iff_lt_or_eq.mp ht with ht | he
    · obtain ⟨d,V,l,S,hV,hS,hl,H⟩ := (dyck_population h hk hρ).steps k (Nat.lt_succ_self _)
      obtain ⟨B,c,q,hB,hq⟩ := ih (Nat.le_of_succ_le hk) ht
        (fun i => (size_mono (Nat.le_succ k)).trans (hρ i)) (d*(p+1))
      obtain ⟨C₀,e,hC₀,hc⟩ := ctl_stepCost h1 hV hS hl p
      have hp : ∀ i, IsProbabilityMeasure (lawsAt U N k i) :=
        fun i => population_probability h.borel (Nat.le_of_succ_le hk)
      refine ⟨C₀ * B,e + c,q,by positivity,fun i A w f hf => ?_⟩
      obtain ⟨g,v,hg,hv,hpair⟩ := hq i _ _ _ (kernel_osc (H.channel i) hf)
      rw [budget_step U (N i) ht] at hv
      have hρ' := zero_le_one.trans (h1 i)
      have hsc : stepCost (V i) (S i) (l i) p ≤ C₀ * ρ i ^ e :=
        (le_abs_self _).trans (hc i)
      have hn := hf.nonneg
      refine ⟨g,v,hg.relax ?_,hv,fun ψ hm hb => ?_⟩
      · calc A * stepCost (V i) (S i) (l i) p * B * ρ i ^ c
            ≤ A * (C₀ * ρ i ^ e) * B * ρ i ^ c := by gcongr
          _ = A * (C₀ * B) * ρ i ^ (e + c) := by ring
      · exact (pull_prefix H i ht hf.meas ⟨_,_,hf.growth⟩ hm hb).trans (hpair ψ hm hb)
    · subst t
      refine ⟨1,0,p,zero_le_one,fun i A w f hf => ⟨f,w,?_,budget_last _ _ _ hf.weights,fun _ _ _ => rfl⟩⟩
      simpa using hf

end TensorEngine.DyckTracking
