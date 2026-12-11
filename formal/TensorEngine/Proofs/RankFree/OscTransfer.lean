-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.BadRows

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma oscillation_envelope_cutoff (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀) :
    ∀ ε > 0, ∃ δ > 0, ∃ D : Row k → ℝ, Measurable D ∧ Measurable.PolyBounded D ∧
      (∫ u, D u ∂P.law k) < ε ∧
      (∀ᵐ u ∂P.law k, ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ → |f (v, a) - f (u, θ₀)| ^ q ≤ D u) := by
  sorry

lemma transfer_at_tolerance (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀)
    {ε δ : ℝ} (hε : 0 < ε) (hδ : 0 < δ)
    (D : Row k → ℝ) (hD : Measurable D) (hDpoly : Measurable.PolyBounded D)
    (hmean : (∫ u, D u ∂P.law k) < ε / 2)
    (hgood : ∀ᵐ u ∂P.law k, ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ →
      |f (v, a) - f (u, θ₀)| ^ q ≤ D u)
    (hbad : Conv mode.rate (fun n W => P.badRowError q δ W (θ n W) θ₀ f) 0) :
    mode.rate fun n => matsLaw M n {W | ε ≤
      |(avg fun i => |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) - 0|} := by
  sorry

lemma mixed_transfer_of_cutoff (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀)
    (hcut : ∀ ε > 0, ∃ δ > 0, ∃ D : Row k → ℝ, Measurable D ∧ Measurable.PolyBounded D ∧
      (∫ u, D u ∂P.law k) < ε ∧
      (∀ᵐ u ∂P.law k, ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ → |f (v, a) - f (u, θ₀)| ^ q ≤ D u)) :
    Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) 0 := by
  intro ε hε
  obtain ⟨δ, hδ, D, hD, hDpoly, hmean, hgood⟩ := hcut (ε / 2) (by positivity)
  exact transfer_at_tolerance P mode S hk hq hstats hrow hmom θ θ₀ hθ f hf
    hε hδ D hD hDpoly hmean hgood
    (bad_rows_small P mode S hq hstats hrow hmom θ θ₀ hθ f hf.2.1 hδ)

lemma mixed_transfer (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀) :
    Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) 0 := by
  exact mixed_transfer_of_cutoff P mode S hk hq hstats hrow hmom θ θ₀ hθ f hf
    (oscillation_envelope_cutoff P mode S hk hq hstats hrow hmom θ θ₀ hθ f hf)

lemma transfer_readout (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K)
    (hstats : P.FrozenStats k)
    (f : Kernel k (count L P.stage k)) (hf : Admissible S 1 f (P.law k) (fun l => P.star k l))
    (hclose : Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, fun l => P.emp (P.rows k n W) l) -
        f (P.frozenRows k n W i, fun l => P.star k l)|) 0) :
    P.testCv mode.rate k f := by
  sorry

end TensorEngine.Programs.RankFree
