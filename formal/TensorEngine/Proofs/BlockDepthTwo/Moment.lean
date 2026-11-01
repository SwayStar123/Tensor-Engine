/- A width-uniform bound for the executed block's forward/backward contraction. -/
import TensorEngine.Proofs.BlockDepthTwo.Causal
import TensorEngine.Proofs.BlockDepthTwo.Gaussian
import TensorEngine.Proofs.BlockDepthTwo.Network

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

lemma corr_normalized {M : ℕ} (hn : 0 < n) (a b : Fin M) (W : Idx M n → ℝ) (x d : Vec n) :
    corr (fun i j => W (a, i, j) / Real.sqrt n) (fun i j => W (b, i, j) / Real.sqrt n) x d
      = gCorr a b W x d := by
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  simp only [corr, dot, mv, trans, gCorr, Fintype.sum_prod_type]
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_div]
  conv_lhs => arg 2; ext j; rw [Finset.sum_div]; arg 2; ext k; rw [Finset.sum_div]
  rw [Finset.sum_comm]
  conv_lhs => arg 2; ext k; rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro k _
  have hsq := Real.sq_sqrt (Nat.cast_nonneg n)
  field_simp
  rw [hsq]
  ring

lemma gauss_corr_eq (hn : 0 < n) {l : ℕ} (hl : l < L) (W : Idx (2 * L) n → ℝ) (x d : Vec n) :
    corr (gaussA W l) (gaussB W l) x d
      = gCorr ⟨2 * l, by omega⟩ ⟨2 * l + 1, by omega⟩ W x d := by
  have hA : gaussA W l = fun i j => W (⟨2 * l, by omega⟩, i, j) / Real.sqrt n := by
    funext i j
    simp [gaussA, DepthRay.wOf, blk, show 2 * l < 2 * L by omega]
  have hB : gaussB W l = fun i j => W (⟨2 * l + 1, by omega⟩, i, j) / Real.sqrt n := by
    funext i j
    simp [gaussB, DepthRay.wOf, blk, show 2 * l + 1 < 2 * L by omega]
  rw [hA, hB]
  exact corr_normalized hn _ _ W x d

def localCorr (R c : ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) (l : ℕ) : ℝ :=
  corr (gaussA W l) (gaussB W l) (netX c (truncA R W) (truncB R W) u l)
    (downstream c L (truncA R W) (truncB R W) v l)

lemma nrm_trunc_input_le {R c c0 K : ℝ} (hR : 0 ≤ R) (hc : |c| * L ≤ c0)
    (u : Vec n) (hu : nrm u ≤ K) (W : Idx (2 * L) n → ℝ) {l : ℕ} (hl : l ≤ L) :
    nrm (netX c (truncA R W) (truncB R W) u l) ≤ Real.exp (c0 * R ^ 2) * K := by
  refine (nrm_netX_le hR _ _ u L (fun l _ => truncA_bound R W l)
    (fun l _ => truncB_bound R W l) l hl).trans ?_
  apply mul_le_mul
  · apply Real.exp_le_exp.mpr
    calc |c| * R ^ 2 * l = (|c| * l) * R ^ 2 := by ring
      _ ≤ (|c| * L) * R ^ 2 := by gcongr
      _ ≤ c0 * R ^ 2 := mul_le_mul_of_nonneg_right hc (sq_nonneg R)
  · exact hu
  · exact nrm_nonneg u
  · exact (Real.exp_pos _).le

lemma nrm_trunc_downstream_le {R c c0 K : ℝ} (hR : 0 ≤ R) (hc : |c| * L ≤ c0)
    (v : Vec n) (hv : nrm v ≤ K) (W : Idx (2 * L) n → ℝ) (l : ℕ) :
    nrm (downstream c L (truncA R W) (truncB R W) v l) ≤ Real.exp (c0 * R ^ 2) * K := by
  refine (nrm_netD_le hR _ _ v L (fun l _ => truncA_bound R W l)
    (fun l _ => truncB_bound R W l) (L - (l + 1)) (by omega)).trans ?_
  apply mul_le_mul
  · apply Real.exp_le_exp.mpr
    calc |c| * R ^ 2 * (L - (l + 1) : ℕ) = (|c| * (L - (l + 1) : ℕ)) * R ^ 2 := by ring
      _ ≤ (|c| * L) * R ^ 2 := by gcongr; exact_mod_cast Nat.sub_le L (l + 1)
      _ ≤ c0 * R ^ 2 := mul_le_mul_of_nonneg_right hc (sq_nonneg R)
  · exact hv
  · exact nrm_nonneg v
  · exact (Real.exp_pos _).le

theorem localCorr_bound {R c c0 K : ℝ} (hn : 0 < n) (hR : 0 ≤ R)
    (hc : |c| * L ≤ c0) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    {l : ℕ} (hl : l < L) :
    MemLp (fun W : Idx (2 * L) n → ℝ => localCorr R c u v W l) 2 (matsLaw (2 * L) n) ∧
      (∫ W : Idx (2 * L) n → ℝ, |localCorr R c u v W l| ∂matsLaw (2 * L) n)
        ≤ Real.sqrt (((Real.exp (c0 * R ^ 2) * K) ^ 2) *
          ((Real.exp (c0 * R ^ 2) * K) ^ 2) / n) := by
  let a : Fin (2 * L) := ⟨2 * l, by omega⟩
  let b : Fin (2 * L) := ⟨2 * l + 1, by omega⟩
  let x := fun W : Idx (2 * L) n → ℝ => netX c (truncA R W) (truncB R W) u l
  let d := fun W : Idx (2 * L) n → ℝ => downstream c L (truncA R W) (truncB R W) v l
  have hab : a ≠ b := by intro he; have := congrArg Fin.val he; simp [a, b] at this
  have hxd : ∀ i, DepthRay.Det {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b} (fun W => x W i) := by
    intro i W W' h
    apply trunc_input_det R c u l i W W'
    intro p hp
    exact h p ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have hdd : ∀ i, DepthRay.Det {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b} (fun W => d W i) := by
    intro i W W' h
    apply trunc_downstream_det R c v hl i W W'
    intro p hp
    exact h p ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have hxm : ∀ i, Measurable fun W => x W i :=
    measurable_netX c (truncA R) (truncB R) u (measurable_truncA R) (measurable_truncB R) l
  have hdm : ∀ i, Measurable fun W => d W i :=
    measurable_netD c (truncA R) (truncB R) v (measurable_truncA R) (measurable_truncB R) _
  have hK : 0 ≤ K := (nrm_nonneg u).trans hu
  have hD : 0 ≤ Real.exp (c0 * R ^ 2) * K := by positivity
  have hx : ∀ W, Stab.ms (x W) ≤ (Real.exp (c0 * R ^ 2) * K) ^ 2 := by
    intro W
    rw [← nrm_sq]
    exact sq_le_sq₀ (nrm_nonneg _) hD |>.mpr (nrm_trunc_input_le hR hc u hu W hl.le)
  have hd : ∀ W, Stab.ms (d W) ≤ (Real.exp (c0 * R ^ 2) * K) ^ 2 := by
    intro W
    rw [← nrm_sq]
    exact sq_le_sq₀ (nrm_nonneg _) hD |>.mpr (nrm_trunc_downstream_le hR hc v hv W l)
  have he : (fun W => localCorr R c u v W l) = fun W => gCorr a b W (x W) (d W) := by
    funext W
    exact gauss_corr_eq hn hl W _ _
  have he' : ∀ W, localCorr R c u v W l = gCorr a b W (x W) (d W) := fun W => congrFun he W
  simp_rw [he']
  exact ⟨(gCorr_moment hn a b hab x d hxd hdd hxm hdm hx hd).1,
    gCorr_abs_le hn a b hab x d hxd hdd hxm hdm hx hd⟩

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.localCorr_bound
