/- Test functions of a concatenated row (task 41): for ψ on ℝ^(K0+B) and a fixed prefix r ∈ ℝ^K0, s ↦ ψ (r ⧺ s) is
   smooth with its derivatives (orders 1..N) bounded by those of ψ (the sup norm and the embedding s ↦ 0 ⧺ s of
   norm ≤ 1), and r ↦ ψ (r ⧺ s) is Lipschitz when ψ is. -/
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.ContDiff.Bounds
import Mathlib.Analysis.Calculus.ContDiff.Comp
import Mathlib.Analysis.Calculus.FDeriv.Comp
import TensorEngine.Proofs.Programs.Univ.Layered.Rows

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {K0 B : ℕ}

lemma append_add (r r' : Fin K0 → ℝ) (s s' : Fin B → ℝ) :
    Fin.append (r + r') (s + s') = Fin.append r s + Fin.append r' s' := by
  funext k
  refine Fin.addCases (fun a => ?_) (fun b => ?_) k <;> simp

lemma append_smul (c : ℝ) (r : Fin K0 → ℝ) (s : Fin B → ℝ) :
    Fin.append (c • r) (c • s) = c • Fin.append r s := by
  funext k
  refine Fin.addCases (fun a => ?_) (fun b => ?_) k <;> simp

lemma norm_append_le (r : Fin K0 → ℝ) (s : Fin B → ℝ) : ‖Fin.append r s‖ ≤ max ‖r‖ ‖s‖ := by
  refine (pi_norm_le_iff_of_nonneg (le_max_of_le_left (norm_nonneg _))).2 fun k => ?_
  refine Fin.addCases (fun a => ?_) (fun b => ?_) k
  · rw [Fin.append_left]
    exact (norm_le_pi_norm r a).trans (le_max_left _ _)
  · rw [Fin.append_right]
    exact (norm_le_pi_norm s b).trans (le_max_right _ _)

lemma continuous_append : Continuous fun p : (Fin K0 → ℝ) × (Fin B → ℝ) => Fin.append p.1 p.2 := by
  refine continuous_pi fun k => ?_
  refine Fin.addCases (fun a => ?_) (fun b => ?_) k
  · simp only [Fin.append_left]
    exact (continuous_apply a).comp continuous_fst
  · simp only [Fin.append_right]
    exact (continuous_apply b).comp continuous_snd

/-- The embedding s ↦ 0 ⧺ s. -/
def embR (K0 B : ℕ) : (Fin B → ℝ) →L[ℝ] (Fin (K0 + B) → ℝ) :=
  LinearMap.toContinuousLinearMap
    { toFun := Fin.append (0 : Fin K0 → ℝ)
      map_add' := fun s s' => by simpa using append_add (0 : Fin K0 → ℝ) 0 s s'
      map_smul' := fun c s => by simpa using append_smul c (0 : Fin K0 → ℝ) s }

lemma embR_apply (s : Fin B → ℝ) : embR K0 B s = Fin.append (0 : Fin K0 → ℝ) s := rfl

lemma norm_embR_le : ‖embR K0 B‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun s => ?_
  rw [embR_apply, one_mul]
  refine (norm_append_le _ _).trans ?_
  simp

lemma append_eq_add (r : Fin K0 → ℝ) (s : Fin B → ℝ) :
    Fin.append r s = Fin.append r (0 : Fin B → ℝ) + embR K0 B s := by
  rw [embR_apply, ← append_add]
  simp

/-- The partial map s ↦ ψ (r ⧺ s) as ψ ∘ (translation) ∘ (embedding). -/
lemma comp_append_eq (ψ : (Fin (K0 + B) → ℝ) → ℝ) (r : Fin K0 → ℝ) :
    (fun s : Fin B → ℝ => ψ (Fin.append r s))
      = (fun y => ψ (Fin.append r (0 : Fin B → ℝ) + y)) ∘ (embR K0 B) := by
  funext s
  simp [append_eq_add r s]

lemma contDiff_comp_append {N : ℕ} {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ N ψ) (r : Fin K0 → ℝ) :
    ContDiff ℝ N fun s : Fin B → ℝ => ψ (Fin.append r s) := by
  rw [comp_append_eq]
  exact (hψ.comp (contDiff_const.add contDiff_id)).comp (embR K0 B).contDiff

lemma norm_iteratedFDeriv_comp_append_le {N : ℕ} {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ N ψ)
    (r : Fin K0 → ℝ) {i : ℕ} (hi : i ≤ N) (s : Fin B → ℝ) :
    ‖iteratedFDeriv ℝ i (fun s : Fin B → ℝ => ψ (Fin.append r s)) s‖
      ≤ ‖iteratedFDeriv ℝ i ψ (Fin.append r s)‖ := by
  rw [comp_append_eq]
  have hg : ContDiff ℝ N fun y => ψ (Fin.append r (0 : Fin B → ℝ) + y) := hψ.comp (contDiff_const.add contDiff_id)
  rw [(embR K0 B).iteratedFDeriv_comp_right hg s (by exact_mod_cast hi)]
  refine (ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _).trans ?_
  have h1 : ∏ _j : Fin i, ‖embR K0 B‖ ≤ 1 := by
    rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    exact pow_le_one₀ (norm_nonneg _) norm_embR_le
  have h2 : iteratedFDeriv ℝ i (fun y => ψ (Fin.append r (0 : Fin B → ℝ) + y)) (embR K0 B s)
      = iteratedFDeriv ℝ i ψ (Fin.append r s) := by
    rw [iteratedFDeriv_comp_add_left, append_eq_add r s]
  rw [h2]
  exact mul_le_of_le_one_right (norm_nonneg _) h1

lemma norm_fderiv_comp_append_le {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ 1 ψ) (r : Fin K0 → ℝ)
    (s : Fin B → ℝ) :
    ‖fderiv ℝ (fun s : Fin B → ℝ => ψ (Fin.append r s)) s‖ ≤ ‖fderiv ℝ ψ (Fin.append r s)‖ := by
  have hd : DifferentiableAt ℝ ψ (Fin.append r s) := hψ.differentiable (by norm_num) _
  have hemb : HasFDerivAt (fun s : Fin B → ℝ => Fin.append r s) (embR K0 B) s := by
    have : (fun s : Fin B → ℝ => Fin.append r s) = fun s => Fin.append r (0 : Fin B → ℝ) + embR K0 B s := by
      funext s
      exact append_eq_add r s
    rw [this]
    exact (embR K0 B).hasFDerivAt.const_add _
  have hc := hd.hasFDerivAt.comp s hemb
  have hc' : HasFDerivAt (fun s : Fin B → ℝ => ψ (Fin.append r s)) _ s := hc
  rw [hc'.fderiv]
  refine (ContinuousLinearMap.opNorm_comp_le _ _).trans ?_
  exact mul_le_of_le_one_right (norm_nonneg _) norm_embR_le

lemma norm_append_sub_le (r r' : Fin K0 → ℝ) (s : Fin B → ℝ) :
    ‖Fin.append r s - Fin.append r' s‖ ≤ ‖r - r'‖ := by
  have : Fin.append r s - Fin.append r' s = Fin.append (r - r') (0 : Fin B → ℝ) := by
    funext k
    refine Fin.addCases (fun a => ?_) (fun b => ?_) k <;> simp
  rw [this]
  refine (norm_append_le _ _).trans ?_
  simp

end TensorEngine.Programs.Univ
