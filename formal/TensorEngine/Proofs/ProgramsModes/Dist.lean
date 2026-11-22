import Mathlib.Algebra.Algebra.Operations
import Mathlib.Algebra.Star.Subalgebra
import Mathlib.Topology.ContinuousMap.Bounded.Star
import TensorEngine.Proofs.Programs.Master

open Finset
open scoped BoundedContinuousFunction

noncomputable section

namespace TensorEngine.ProgramsModes

/-- Products of bounded pseudo-Lipschitz tests of the r rows. -/
def prodTests (r K : ℕ) : Set ((Fin r → Fin K → ℝ) →ᵇ ℝ) :=
  {G | ∃ g : Fin r → (Fin K → ℝ) → ℝ, (∀ i, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (g i) L p) ∧
    (∀ i, ∃ C, ∀ x, |g i x| ≤ C) ∧ ∀ x, G x = ∏ i, g i (x i)}

lemma one_mem_prodTests (r K : ℕ) : (1 : (Fin r → Fin K → ℝ) →ᵇ ℝ) ∈ prodTests r K :=
  ⟨fun _ _ => 1, fun _ => ⟨0, 0, fun u v => by simp⟩, fun _ => ⟨1, fun _ => by simp⟩, fun _ => by simp⟩

lemma mul_mem_prodTests {r K : ℕ} {G H : (Fin r → Fin K → ℝ) →ᵇ ℝ} (hG : G ∈ prodTests r K)
    (hH : H ∈ prodTests r K) : G * H ∈ prodTests r K := by
  obtain ⟨g, hgpl, hgb, hgG⟩ := hG
  obtain ⟨h, hhpl, hhb, hhH⟩ := hH
  choose Lg pg hLg using hgpl
  choose Lh ph hLh using hhpl
  choose Cg hCg using hgb
  choose Ch hCh using hhb
  refine ⟨fun i u => g i u * h i u, fun i => ⟨_, _, Programs.PseudoLipschitz.mul' (hLg i) (hLh i)⟩,
    fun i => ⟨Cg i * Ch i, fun x => ?_⟩, fun x => ?_⟩
  · rw [abs_mul]
    exact mul_le_mul (hCg i x) (hCh i x) (abs_nonneg _) ((abs_nonneg _).trans (hCg i x))
  · simp only [BoundedContinuousFunction.coe_mul, Pi.mul_apply, hgG, hhH, prod_mul_distrib]

lemma mem_span_prodTests {r K : ℕ} {G : (Fin r → Fin K → ℝ) →ᵇ ℝ} (hG : G ∈ StarAlgebra.adjoin ℝ (prodTests r K)) :
    G ∈ Submodule.span ℝ (prodTests r K) := by
  induction hG using StarAlgebra.adjoin_induction with
  | mem x hx => exact Submodule.subset_span hx
  | algebraMap a =>
    rw [Algebra.algebraMap_eq_smul_one]
    exact Submodule.smul_mem _ a (Submodule.subset_span (one_mem_prodTests r K))
  | add x y _ _ hx hy => exact Submodule.add_mem _ hx hy
  | mul x y _ _ hx hy =>
    have h := Submodule.mul_mem_mul hx hy
    rw [Submodule.span_mul_span] at h
    exact Submodule.span_mono (by rintro _ ⟨a, ha, b, hb, rfl⟩; exact mul_mem_prodTests ha hb) h
  | star x _ hx =>
    have : star x = x := by
      ext z
      simp
    rwa [this]

/-- The clipped coordinate x_(i,s), a product test separating any two matrices that differ there. -/
lemma exists_prodTest_ne {r K : ℕ} {x y : Fin r → Fin K → ℝ} (hxy : x ≠ y) :
    ∃ G ∈ prodTests r K, G x ≠ G y := by
  classical
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hxy
  obtain ⟨s, hs⟩ := Function.ne_iff.1 hi
  set D := |x i s| + |y i s|
  have hD : 0 ≤ D := by positivity
  set cl : ℝ → ℝ := fun t => max (min t D) (-D)
  have hcl : ∀ t, |t| ≤ D → cl t = t := fun t ht => by
    simp only [cl, min_eq_left (abs_le.1 ht).2, max_eq_left (abs_le.1 ht).1]
  have hclb : ∀ t, |cl t| ≤ D := fun t =>
    abs_le.2 ⟨le_max_right _ _, max_le (min_le_right _ _) (by linarith)⟩
  have hclL : ∀ a b, |cl a - cl b| ≤ |a - b| := fun a b =>
    (abs_max_sub_max_le_abs _ _ _).trans ((abs_min_sub_min_le_max _ _ _ _).trans (by simp))
  have hc : Continuous fun z : Fin r → Fin K → ℝ => cl (z i s) :=
    (((continuous_apply s).comp (continuous_apply i)).min continuous_const).max continuous_const
  refine ⟨BoundedContinuousFunction.ofNormedAddCommGroup _ hc D fun z => (Real.norm_eq_abs _).trans_le (hclb _),
    ⟨fun j u => if j = i then cl (u s) else 1, fun j => ⟨1, 0, fun u v => ?_⟩,
      fun j => ⟨max D 1, fun u => ?_⟩, fun z => ?_⟩, ?_⟩
  · dsimp only
    split_ifs
    · simpa [Real.norm_eq_abs] using (hclL _ _).trans (norm_le_pi_norm (u - v) s)
    · simp
  · dsimp only
    split_ifs
    · exact (hclb _).trans (le_max_left _ _)
    · simp
  · simp
  · simp only [BoundedContinuousFunction.ofNormedAddCommGroup, BoundedContinuousFunction.coe_mk]
    rw [hcl _ (le_add_of_nonneg_right (abs_nonneg _)), hcl _ (le_add_of_nonneg_left (abs_nonneg _))]
    exact hs

end TensorEngine.ProgramsModes
