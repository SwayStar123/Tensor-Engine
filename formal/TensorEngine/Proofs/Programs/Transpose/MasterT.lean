/- Local pseudo-Lipschitz bounds for the transpose limit and gradient independence. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Transpose.Defs
import TensorEngine.Proofs.Programs.Transpose.LocPL

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-! ### The row map is LocPL -/

lemma LocPL.congr {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F G : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (h : ∀ θ e, F θ e = G θ e) (hF : LocPL F θ₀) : LocPL G θ₀ := by
  have : F = G := funext fun θ => funext fun e => h θ e
  rwa [← this]

lemma norm_init_le {k : ℕ} {β : Type*} [SeminormedAddCommGroup β] (x : Fin (k + 1) → β) :
    ‖(Fin.init x : Fin k → β)‖ ≤ ‖x‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => norm_le_pi_norm x _

lemma norm_init_sub_le {k : ℕ} {β : Type*} [SeminormedAddCommGroup β] (x y : Fin (k + 1) → β) :
    ‖(Fin.init x : Fin k → β) - Fin.init y‖ ≤ ‖x - y‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm (x - y) _

lemma param_lip_fst {k : ℕ} (t : Fin k) (θ θ' : Fin k → ℝ × ℝ) : |(θ t).1 - (θ' t).1| ≤ ‖θ - θ'‖ := by
  have h1 := norm_le_pi_norm (θ - θ') t
  have h2 := norm_fst_le ((θ - θ') t)
  simp only [Pi.sub_apply, Prod.fst_sub, Real.norm_eq_abs] at h1 h2
  linarith

lemma param_lip_snd {k : ℕ} (t : Fin k) (θ θ' : Fin k → ℝ × ℝ) : |(θ t).2 - (θ' t).2| ≤ ‖θ - θ'‖ := by
  have h1 := norm_le_pi_norm (θ - θ') t
  have h2 := norm_snd_le ((θ - θ') t)
  simp only [Pi.sub_apply, Prod.snd_sub, Real.norm_eq_abs] at h1 h2
  linarith

section LocPhi

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

/-- A pseudo-Lipschitz function of the row map's coordinates is LocPL (in parameter and row). -/
lemma locPL_comp_phiT {k : ℕ} (θ₀ : Fin k → ℝ × ℝ)
    (hcoord : ∀ a : Fin k, LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀)
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    LocPL (fun θ e => ψ (phiT mat σ φ k θ e)) θ₀ :=
  LocPL.comp_pl hψ hcoord

lemma locPL_partIn_phiT {k : ℕ} (θ₀ : Fin k → ℝ × ℝ)
    (hcoord : ∀ a : Fin k, LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀) :
    LocPL (fun θ e => partIn mat σ φ k (phiT mat σ φ k θ e)) θ₀ := by
  unfold partIn
  refine LocPL.finset_sum (F := fun (s : Fin k) θ e => if mat s = mat k then
    inp σ φ k s (phiT mat σ φ k θ e) else 0) _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    obtain ⟨L, p, hL⟩ := pseudoLipschitz_inp (σ := σ) hφ k s
    exact locPL_comp_phiT mat σ φ hφ θ₀ hcoord hL
  · simp only [h, ite_false]
    exact LocPL.const 0

omit hφ in
lemma locPL_partOut_phiT {k : ℕ} (θ₀ : Fin k → ℝ × ℝ)
    (hcoord : ∀ a : Fin k, LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀) :
    LocPL (fun θ e => partOut mat k (phiT mat σ φ k θ e)) θ₀ := by
  unfold partOut
  refine LocPL.finset_sum (F := fun (s : Fin k) θ e => if mat s = mat k then phiT mat σ φ k θ e s else 0)
    _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact hcoord s
  · simp only [h, ite_false]
    exact LocPL.const 0

omit hφ in
lemma locPL_init {k : ℕ} {F : (Fin k → ℝ × ℝ) → (Fin k → ℝ) → ℝ} {θ₀ : Fin (k + 1) → ℝ × ℝ}
    (hF : LocPL F (fun i => θ₀ (Fin.castSucc i))) :
    LocPL (fun (θ : Fin (k + 1) → ℝ × ℝ) (e : Fin (k + 1) → ℝ) =>
      F (fun i => θ (Fin.castSucc i)) (fun i => e (Fin.castSucc i))) θ₀ :=
  hF.comp_lip (g := fun (θ : Fin (k + 1) → ℝ × ℝ) i => θ (Fin.castSucc i))
    (r := fun (e : Fin (k + 1) → ℝ) i => e (Fin.castSucc i)) rfl
    (fun x y => norm_init_sub_le x y) (fun x y => norm_init_sub_le x y) (fun x => norm_init_le x)

/-- Every coordinate of the row map is LocPL at every parameter. -/
theorem locPL_phiT : ∀ (k : ℕ) (θ₀ : Fin k → ℝ × ℝ) (a : Fin k),
    LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀
  | 0, _, a => a.elim0
  | k + 1, θ₀, a => by
      have hrec := locPL_phiT k (fun i => θ₀ (Fin.castSucc i))
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · have h1 : LocPL (K := k + 1) (fun (θ : Fin (k + 1) → ℝ × ℝ) _ => (θ (Fin.last k)).2) θ₀ :=
          LocPL.param (param_lip_snd _)
        have h3 : LocPL (K := k + 1) (fun (θ : Fin (k + 1) → ℝ × ℝ) _ => (θ (Fin.last k)).1) θ₀ :=
          LocPL.param (param_lip_fst _)
        have h2 := locPL_init (locPL_partIn_phiT mat σ φ hφ _ hrec)
        have h4 : LocPL (Θ := Fin (k + 1) → ℝ × ℝ) (fun _ (e : Fin (k + 1) → ℝ) => e (Fin.last k)) θ₀ :=
          LocPL.of_pl (pseudoLipschitz_coord _)
        refine LocPL.congr ?_ ((h1.mul h2).add (h3.mul h4))
        intro θ e
        simp only [phiT, Fin.snoc_last]
        rfl
      · refine LocPL.congr ?_ (locPL_init (hrec a'))
        intro θ e
        simp only [phiT, Fin.snoc_castSucc]
        rfl

end LocPhi

/-- E[f(ξ_{<k}) ξ_k] = 0 under N(0, I_(k+1)). -/
lemma integral_init_mul_last {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Continuous f) :
    ∫ ξ, f (Fin.init ξ) * ξ (Fin.last k) ∂(stdPi (k + 1)) = 0 := by
  rw [← (measurePreserving_snocRow k).map_eq]
  have hc : Continuous fun ξ : Fin (k + 1) → ℝ => f (Fin.init ξ) * ξ (Fin.last k) :=
    (hf.comp (continuous_pi fun i => continuous_apply _)).mul (continuous_apply _)
  rw [integral_map (measurePreserving_snocRow k).measurable.aemeasurable hc.aestronglyMeasurable]
  simp only [Fin.init_snoc, Fin.snoc_last]
  rw [integral_prod_mul (f := f) (g := fun z : ℝ => z)]
  simp

/-- With all Ż coefficients zero, the row map is diagonal: Z_t = a_t ξ_t. -/
lemma phiT_of_b_zero : ∀ (k : ℕ) (θ : Fin k → ℝ × ℝ) (e : Fin k → ℝ), (∀ t, (θ t).2 = 0) →
    phiT mat σ φ k θ e = fun t => (θ t).1 * e t
  | 0, _, _, _ => funext fun t => t.elim0
  | k + 1, θ, e, h => by
      have ih := phiT_of_b_zero k (Fin.init θ) (Fin.init e) (fun t => h t.castSucc)
      funext t
      refine Fin.lastCases ?_ (fun t' => ?_) t
      · simp only [phiT, Fin.snoc_last, h (Fin.last k), zero_mul, zero_add]
      · simp only [phiT, Fin.snoc_castSucc, ih]
        rfl

/-- **Gradient independence (GIA) as a corollary.** If every Ż coefficient of the limit vanishes
    (b*_t = E[Z_s x̃^t(Z)] / E[x̃^s(Z)²] = 0 for every transposed use t of a matrix used forward at s), the
    limit is the gradient-independence prediction: independent Gaussians Z_t = a*_t ξ_t with
    a*_t = √(E x̃^t(Z)²), as if every use (forward or transposed) drew a fresh matrix. -/
theorem limit_gia (k : ℕ) (h : ∀ t : Fin k, (thetaStar mat tr σ φ k t).2 = 0) (ψ : (Fin k → ℝ) → ℝ) :
    ∫ ξ, ψ (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k)
      = ∫ ξ, ψ (fun t => (thetaStar mat tr σ φ k t).1 * ξ t) ∂(stdPi k) := by
  simp_rw [phiT_of_b_zero mat σ φ k _ _ h]

/-- Non-vacuity of `FwdThenBwd`: backprop through a 2-layer MLP (g0 = W0 x, g1 = W1 φ(g0), g2 = W1ᵀ (·),
    g3 = W0ᵀ (·)) followed by K instructions on fresh matrices is in the class at horizon K + 4. -/
theorem fwdThenBwd_example (K : ℕ) :
    FwdThenBwd (fun k => if k = 0 ∨ k = 3 then (0 : Fin (K + 4)) else if k = 1 ∨ k = 2 then 1
      else ⟨k % (K + 4), Nat.mod_lt _ (by omega)⟩) (fun k => decide (k = 2 ∨ k = 3)) (K + 4) := by
  intro s k hs hk hm
  by_cases hk3 : k ≤ 3
  · interval_cases k <;> interval_cases s <;> simp_all
  · have h1 : ¬ (k = 0 ∨ k = 3) := by omega
    have h2 : ¬ (k = 1 ∨ k = 2) := by omega
    simp only [h1, h2, if_false] at hm
    have hkm : k % (K + 4) = k := Nat.mod_eq_of_lt hk
    have hsm : s % (K + 4) = s := Nat.mod_eq_of_lt (hs.trans hk)
    split_ifs at hm with h3 h4 <;> simp only [Fin.ext_iff, Fin.val_zero, Fin.val_one, hkm, hsm] at hm <;> omega

end TensorEngine.Programs
