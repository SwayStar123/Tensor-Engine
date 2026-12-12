import TensorEngine.Proofs.Programs.Measurable.ParamError
import TensorEngine.Proofs.VardimRate.BorelTails.Typical

open Filter MeasureTheory Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

/-- The design profile and the stopped prefix seeds, kept together for continuity arguments. -/
abbrev Samples (A : Design mat tr σ φ θ) (k : ℕ) :=
  Σ z : A.ι, Fin (A.N z) → Fin k → ℝ

/-- Limits along this filter have a cheap exceptional probability at every fixed tolerance. -/
def typicalFilter (A : Design mat tr σ φ θ) (H : TailScale) (k : ℕ) : Filter (Samples A k) where
  sets := {s | Typical A H k (fun z e => (⟨z,e⟩ : Samples A k) ∈ s)}
  univ_sets := Typical.of_eventually (Eventually.of_forall fun _ _ => trivial)
  sets_of_superset := fun hs h => Typical.mono hs fun _ _ he => h he
  inter_sets := fun hs ht => Typical.and hs ht

lemma typical_iff {p : Samples A k → Prop} :
    (∀ᶠ a in typicalFilter A H k, p a) ↔ Typical A H k (fun z e => p ⟨z,e⟩) := Iff.rfl

lemma sample_fst : Tendsto (fun p : Samples A k => p.1) (typicalFilter A H k) A.F :=
  fun _ hs => Typical.of_eventually (Eventually.mono hs fun _ h _ => h)

lemma BorelTailInvariant.track (hI : BorelTailInvariant A H G R X k)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : G k f) {o : A.O} (ha : A.Adm o f) :
    Tendsto (fun p : Samples A k =>
      winAvg (A.r p.1 o) (fun i => f (prefixRows A k p.1 p.2 i)))
      (typicalFilter A H k) (𝓝 (∫ u, f u ∂limLaw mat tr σ φ θ k)) := by
  refine Metric.tendsto_nhds.2 fun δ hδ => typical_iff.2 ((hI.test hf hg ha hδ).mono ?_)
  intro z e he
  rw [Real.dist_eq]
  exact lt_of_not_mem_devEvent he

abbrev sampleInput (p : Samples A k) := GenX.xin (A.X p.1) (prefixRows A k p.1 p.2)
abbrev sampleGram (p : Samples A k) (a b : ℕ) := ip (sampleInput p a) (sampleInput p b)
abbrev sampleCross (p : Samples A k) (t a : ℕ) :=
  A.ω p.1 (oppClass mat tr k) * ip (GenX.colOf (prefixRows A k p.1 p.2) t) (sampleInput p a)

variable (hφ : ∀ a, Measurable (φ a)) (hI : BorelTailInvariant A H G R X k)
    (hΓ : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
      G k (fun u => inp σ φ k j u * inp σ φ k l u))
    (hΞ : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
      G k (fun u => eg u t * inp σ φ k j u))

include hφ hI hΓ in
lemma BorelTailInvariant.inputs (hv : ¬Cheap A H (fun _ => 1)) (a : ℕ) :
    MemLp (inp σ φ k a) 2 (limLaw mat tr σ φ θ k) := by
  by_cases h : a ≤ k
  · refine (memLp_two_iff_integrable_sq (measurable_inp hφ k a).aestronglyMeasurable).2 ?_
    exact hI.integrable hφ ((measurable_inp hφ k a).pow_const 2) (by
      simpa only [sq] using hΓ a h a h rfl) ((A.adm_inp k a).pow 2) (fun _ => sq_nonneg _) hv
  · rw [show inp σ φ k a = 0 from funext fun _ => dite_eq_right h]
    exact MemLp.zero

include hφ hI hΓ in
lemma BorelTailInvariant.gram :
    let ν := limLaw mat tr σ φ θ k
    Tendsto (fun p : Samples A k => blockGram mat tr σ φ ν (sampleGram p))
      (typicalFilter A H k) (𝓝 (popGram σ φ ν)) := by
  intro ν
  refine tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 fun b => ?_
  by_cases he : cls mat tr a = cls mat tr b
  case neg =>
    simp only [blockGram,ite_eq_right he]
    exact tendsto_const_nhds
  simp only [blockGram,ite_eq_left he,sampleGram,sampleInput,A.ip_xin _ _ he]
  by_cases ha : a ≤ k
  case neg =>
    simp only [popGram,inp,dite_eq_right ha,zero_mul,integral_zero]
    simp [winAvg]
    exact tendsto_const_nhds
  by_cases hb : b ≤ k
  case neg =>
    simp only [popGram,inp,dite_eq_right hb,mul_zero,integral_zero]
    simp [winAvg]
    exact tendsto_const_nhds
  have hw : Tendsto (fun p : Samples A k => A.κ p.1 a) (typicalFilter A H k) (𝓝 1) :=
    (A.gram a).comp sample_fst
  have ht := hI.track (f := fun u => inp σ φ k a u * inp σ φ k b u)
    ((measurable_inp hφ k a).mul (measurable_inp hφ k b))
    (hΓ a ha b hb he) ((A.adm_inp k a).mul (A.oIn_eq he ▸ A.adm_inp k b))
  simpa only [one_mul, popGram, ν] using hw.mul ht

include hφ hI hΞ in
lemma BorelTailInvariant.cross :
    let ν := limLaw mat tr σ φ θ k
    let Ξ₀ := fun t a => θ k * crossGram σ φ ν t a
    Tendsto (fun p : Samples A k => blockCross mat tr k (sampleCross p) Ξ₀)
      (typicalFilter A H k) (𝓝 Ξ₀) := by
  intro ν Ξ₀
  refine tendsto_pi_nhds.2 fun t => tendsto_pi_nhds.2 fun a => ?_
  by_cases he : cls mat tr t = oppClass mat tr k ∧ cls mat tr a = cls mat tr k
  case neg =>
    simp only [blockCross,ite_eq_right he]
    exact tendsto_const_nhds
  simp only [blockCross,ite_eq_left he,sampleCross,sampleInput,A.ip_colOf]
  by_cases ht : t < k
  case neg =>
    simp [Ξ₀,crossGram,eg,ht,winAvg]
    exact tendsto_const_nhds
  by_cases ha : a ≤ k
  case neg =>
    simp [Ξ₀,crossGram,inp,ha,winAvg]
    exact tendsto_const_nhds
  have hw := (A.dscale k ⟨t,ht,he.1⟩).comp (sample_fst (A := A) (H := H) (k := k))
  have hs := hI.track (f := fun u => eg u t * inp σ φ k a u)
    ((measurable_eg k t).mul (measurable_inp hφ k a))
    (hΞ t ht he.1 a ha he.2)
    ((A.oOut_opp he.1 ▸ A.adm_eg k t).mul (A.oIn_eq he.2 ▸ A.adm_inp k a))
  refine (hw.mul hs).congr (fun p => ?_)
  simp only [Function.comp_apply,he.2,Design.oIn]
  ring

end TensorEngine.Programs.Measurable
