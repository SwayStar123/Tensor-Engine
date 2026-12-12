import TensorEngine.Proofs.BorelFeedback.VarDim.WindowStep
import TensorEngine.Proofs.BorelFeedback.VarDim.Schedules

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable {P : Program C M L} {ρ : C → ℝ} {c : C} {f : Row K × Row L → ℝ}

/-- Convention-I cross and Gram limits are homogeneous in the ratios. -/
lemma balanced_active_limits (hρ : ∀ b, 0 < ρ b) :
    ActiveLimits P .source (P.balanced ρ) (ratioFilter C (normalise ρ)) K := by
  let r := normalise ρ
  have hr (b : C) : 0 < r b := div_pos (hρ b) (inf'_pos hρ)
  have hratio (a b : C) : r a / r b = ρ a / ρ b := by
    dsimp [r, normalise]
    exact div_div_div_cancel_right₀ (inf'_pos hρ).ne' _ _
  have he : P.balanced ρ = P.balanced r := by
    unfold Program.balanced
    exact congrArg₂ Scales.mk (funext fun k => congrArg Real.sqrt (hratio _ _).symm)
      (funext fun k => congrArg Real.sqrt (hratio _ _).symm)
  rw [he]
  have hσ (k : ℕ) : 0 < (P.balanced r).σ k := Real.sqrt_pos.2 (div_pos (hr _) (hr _))
  refine ⟨fun k _ => hσ k, ?_, ?_, ?_⟩
  · intro j _ k _ hjk
    rw [balanced_eq_local P r]
    exact congrArg (localScale (layoutSpec P) r) hjk
  · intro k _
    have ht := tendsto_ratio_div hr (P.inputClass k) (P.source (P.mat k))
      (pow_ne_zero 2 (hσ k).ne')
    have hg : r (P.inputClass k) / (r (P.source (P.mat k)) * (P.balanced r).σ k ^ 2) = 1 := by
      simp only [Program.balanced, Real.sq_sqrt (div_nonneg (hr _).le (hr _).le)]
      field_simp [(hr (P.inputClass k)).ne', (hr (P.source (P.mat k))).ne']
    rw [hg] at ht
    exact ht
  · intro k _ j _ hj
    obtain ⟨hm, hh⟩ := (cls_eq_opp_iff P.mat P.tr).1 hj
    have hin : P.inputClass j = P.outputClass k := by
      cases h1 : P.tr j <;> cases h2 : P.tr k <;>
        simp_all [Program.inputClass, Program.outputClass]
    have ht := tendsto_ratio_div hr (P.inputClass k) (P.source (P.mat k))
      (mul_ne_zero (hσ k).ne' (hσ j).ne')
    have hγ : r (P.inputClass k) / (r (P.source (P.mat k)) * ((P.balanced r).σ k * (P.balanced r).σ j)) =
        (P.balanced r).γ k := by
      simp only [Program.balanced, hin, hm]
      exact div_mul_sqrt_div (hr _) (hr _) (hr _)
    rw [hγ] at ht
    refine ht.congr fun n => ?_
    simp only [crossWeight, Program.normalizer, hm]
    rw [Real.mul_self_sqrt (Nat.cast_nonneg _), mul_assoc]

/-- An observable ignoring the free singular block retains its H1 envelope as H2(b). -/
lemma h2b_ignore_free {d e l : ℕ} {μ : Measure (Row d)} {t₀ : Row l}
    {g : Row d × Row l → ℝ} (A : Row d →L[ℝ] Row e) (h : H1 μ t₀ g) :
    H2b μ A t₀ (fun x => g (x.1.1, x.2)) := by
  obtain ⟨⟨hm, r₀, h₀, B, q, hg⟩, r₁, D, he, N, hNm, hN, ho⟩ := h
  obtain ⟨C,p,hC⟩ := he.bound
  have hB : 0 ≤ B := by
    have h := hg 0 t₀ (by simpa using h₀.le)
    simp only [norm_zero, add_zero, one_pow, mul_one] at h
    exact (abs_nonneg _).trans h
  refine ⟨min r₀ r₁, B, q, N, D, ⟨
    hm.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd), ?_, hNm, hN, ?_, ?_⟩⟩
  · exact ⟨lt_min h₀ he.positive,
      ⟨C,p,fun r hr hrr => hC r hr (hrr.trans (min_le_right _ _))⟩,
      fun r hr hrr => he.integrable r hr (hrr.trans (min_le_right _ _)), he.vanishes⟩
  · intro u v t ht
    refine (hg u t (ht.trans (min_le_left _ _))).trans (mul_le_mul_of_nonneg_left ?_ hB)
    exact pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_right (norm_nonneg v)) _
  · intro r hr hrr u hu v t _ ht
    exact ho r hr (hrr.trans (min_le_right _ _)) u hu t ht

/-- With no dead coordinates, composed parameter control gives the oscillation hypothesis. -/
lemma compHyp_to_osc {p : Scales} {b : Coefficients L} {k : ℕ}
    {g : Row k × Row L → ℝ} (hg : P.compHyp p b g) : P.osc p ∅ b g := by
  have hcard : Fintype.card ↑(P.deadAt p (∅ : Set ℕ) k) = 0 := by
    have he : P.deadAt p (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt]
    simp [he]
  letI : Subsingleton (Row (Fintype.card ↑(P.deadAt p (∅ : Set ℕ) k))) := by
    rw [hcard]
    infer_instance
  refine ⟨hg.1, ?_⟩
  have hh := h2b_ignore_free (P.surrogate p ∅ k) hg.2
  have heq : (fun x : (Row (Fintype.card ↑(P.pos p k)) ×
      Row (Fintype.card ↑(P.deadAt p (∅ : Set ℕ) k))) × Row L =>
      g (P.embed p ∅ b k x.2 x.1.1 x.1.2, x.2)) =
      fun x => g (P.embed p ∅ b k x.2 x.1.1 0, x.2) := by
    funext x
    rw [show x.1.2 = 0 from Subsingleton.elim _ _]
  rw [heq]
  exact hh

/-- With no dead coordinates, the oscillation formulation is exactly H1-comp. -/
lemma comp_to_hybrid {p : Scales} (h : ExactHyp P p K c f) : HybridHyp P p K c f := by
  obtain ⟨b, he, hi, hf⟩ := h
  refine ⟨∅, b, he, ⟨fun k hk => compHyp_to_osc (hi.1 k hk), ?_⟩, compHyp_to_osc hf⟩
  intro j
  have h := hi.2 j
  cases hj : P.scalar j with
  | map Φ => trivial
  | moment ψ =>
    rw [hj] at h
    exact compHyp_to_osc h

/-- P449 6.1: local VarDim repaired hybrid feedback and the ratio-schedule modes. -/
theorem vardim_hybrid_local (hρ : ∀ b, 0 < ρ b) (h : HybridHyp P (P.balanced ρ) K c f) :
    LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M) := by
  obtain ⟨dead, b, he, hi, hf⟩ := h
  have ht : LocalTails P ρ c f (allDraws M) :=
    active_master (q := .hybrid dead b) (⟨he, hi⟩ : Valid P (P.balanced ρ) (.hybrid dead b) K)
      (balanced_active_limits hρ) c hf
  exact ⟨ht, ratio_conclusions_of_local.{u} P c f hρ (allDraws M) ht⟩

/-- P446 3.1: exact-composed feedback at one positive ratio, including arbitrary ratio schedules. -/
theorem vardim_feedback_local (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f) :
    LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M) :=
  vardim_hybrid_local hρ (comp_to_hybrid h)

/-- P449 6.3: keep the event fixed at the reference ratio and use the global-in-zero-row polynomial bound. -/
theorem vardim_rank_local (hρ : ∀ b, 0 < ρ b) (h : RestrictedHyp P (P.balanced ρ) K)
    (hf : P.zeroOsc (P.balanced ρ) (P.classTest c f)) :
    LocalTails P ρ c f (fun n => P.rankEvent (P.balanced ρ) .source n K) ∧
      RatioConclusions.{u} P .source c f ρ (fun n => P.rankEvent (P.balanced ρ) .source n K) := by
  have ht := active_master (q := .restricted) h (balanced_active_limits hρ) c hf
  exact ⟨ht, ratio_conclusions_of_local.{u} P c f hρ _ ht⟩

end TensorEngine.BorelFeedback.VarDim
