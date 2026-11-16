/- `psd_null_iff` and `balanced_signature_gradient_zero` (P80 Theorem 3.3, Corollary 3.4): a readout gradient rᵀV
   has second moment rᵀ C r, C = E V Vᵀ, so it vanishes almost surely iff C r = 0; rows sharing a feature signature
   contribute their summed residual, and a positive definite signature second moment makes those sums the whole
   criterion. -/
import TensorEngine.Generated.KappaKernel
import TensorEngine.Proofs.KappaKernel.Uniform

open MeasureTheory Finset

namespace TensorEngine
namespace KappaKernel

lemma psd_zero_iff {N : ℕ} {C : Matrix (Fin N) (Fin N) ℝ} (hC : C.PosSemidef) (r : Fin N → ℝ) :
    r ⬝ᵥ Matrix.mulVec C r = 0 ↔ Matrix.mulVec C r = 0 := by
  simpa using hC.dotProduct_mulVec_zero_iff (x := r)

variable {Ω : Type*} [MeasureSpace Ω]

/-- E (rᵀ V)² = rᵀ C r, with the integrability of (rᵀ V)². -/
lemma second_moment {N : ℕ} {V : Fin N → Ω → ℝ} (hV : ∀ i, MemLp (V i) 2) (r : Fin N → ℝ) :
    Integrable (fun ω => (∑ i, r i * V i ω) ^ 2) ∧
    ∫ ω, (∑ i, r i * V i ω) ^ 2 = r ⬝ᵥ Matrix.mulVec (Matrix.of fun i j => ∫ ω, V i ω * V j ω) r := by
  have e : ∀ ω, (∑ i, r i * V i ω) ^ 2 = ∑ i, ∑ j, (r i * r j) * (V i ω * V j ω) := by
    intro ω
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have hint : ∀ i j, Integrable (fun ω => (r i * r j) * (V i ω * V j ω)) :=
    fun i j => ((hV i).integrable_mul (hV j)).const_mul _
  simp only [e]
  refine ⟨integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j, ?_⟩
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j, dot_mulVec]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => hint i j]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, Matrix.of_apply]
  ring

lemma psd_moments {N : ℕ} {V : Fin N → Ω → ℝ} (hV : ∀ i, MemLp (V i) 2) :
    (Matrix.of fun i j => ∫ ω, V i ω * V j ω).PosSemidef ∧
    ∀ r : Fin N → ℝ, ((∀ᵐ ω, ∑ i, r i * V i ω = 0) ↔
      Matrix.mulVec (Matrix.of fun i j => ∫ ω, V i ω * V j ω) r = 0) := by
  have hpsd : (Matrix.of fun i j => ∫ ω, V i ω * V j ω).PosSemidef := by
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · refine Matrix.IsHermitian.ext fun i j => ?_
      simp only [Matrix.of_apply, star_trivial]
      exact integral_congr_ae (ae_of_all _ fun ω => mul_comm _ _)
    · rw [star_trivial, ← (second_moment hV x).2]
      exact integral_nonneg fun ω => sq_nonneg _
  refine ⟨hpsd, fun r => ?_⟩
  obtain ⟨hint, hmom⟩ := second_moment hV r
  rw [← psd_zero_iff hpsd, ← hmom, integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg _) hint]
  refine Filter.eventually_congr (ae_of_all _ fun ω => ?_)
  simp

theorem psd_null_iff : psd_null_iff_identity := by
  refine ⟨fun C r hC => psd_zero_iff hC r, ?_⟩
  intro Ω _ _ N V hV C
  exact ⟨(psd_moments hV).1, fun r => (second_moment hV r).2, (psd_moments hV).2⟩

/-- Rows grouped by signature: Σ_i c_i x_sig(i) = Σ_s (Σ_{sig i = s} c_i) x_s. -/
lemma fiber_sum {N S : ℕ} {M : Type*} [AddCommGroup M] [Module ℝ M] (sig : Fin N → Fin S) (c : Fin N → ℝ)
    (x : Fin S → M) :
    ∑ i, c i • x (sig i) = ∑ s, (∑ i ∈ Finset.univ.filter (fun i => sig i = s), c i) • x s := by
  rw [← Finset.sum_fiberwise Finset.univ sig]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_smul]
  exact Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2]

lemma balanced_count {N S K : ℕ} (sig : Fin N → Fin S) (y : Fin N → Fin K) (k : Fin K) (s : Fin S) :
    ∑ i ∈ Finset.univ.filter (fun i => sig i = s), ((K : ℝ)⁻¹ - if y i = k then 1 else 0) = 0 ↔
      ((Finset.univ.filter (fun i => sig i = s ∧ y i = k)).card : ℝ) * K
        = (Finset.univ.filter (fun i => sig i = s)).card := by
  have hK : (K : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos k).ne'
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.sum_boole, Finset.filter_filter, nsmul_eq_mul]
  constructor
  · intro h
    field_simp at h
    linarith
  · intro h
    rw [← h]
    field_simp
    ring

theorem balanced_signature_gradient_zero : balanced_signature_gradient_zero_identity := by
  refine ⟨?_, fun sig y k => forall_congr' fun s => balanced_count sig y k s, ?_⟩
  · intro N S D sig c Ψ h
    rw [fiber_sum]
    simp [h]
  · intro Ω _ _ N S K sig y k Ψ hΨ hC
    set w : Fin S → ℝ := fun s => ∑ i ∈ Finset.univ.filter (fun i => sig i = s), ((K : ℝ)⁻¹ - if y i = k then 1 else 0)
    have hg : ∀ ω, ∑ i, ((K : ℝ)⁻¹ - if y i = k then 1 else 0) * Ψ (sig i) ω = ∑ s, w s * Ψ s ω := fun ω => by
      exact fiber_sum sig (fun i => ((K : ℝ)⁻¹ - if y i = k then 1 else 0)) (fun s => Ψ s ω)
    simp only [hg, (psd_moments hΨ).2 w]
    rw [← forall_congr' fun s => balanced_count sig y k s]
    constructor
    · intro h s
      by_contra hs
      have hw : w ≠ 0 := fun h0 => hs (congrFun h0 s)
      have := hC.dotProduct_mulVec_pos hw
      simp [h] at this
    · intro h
      have : w = 0 := funext h
      simp [this]

end KappaKernel
end TensorEngine
