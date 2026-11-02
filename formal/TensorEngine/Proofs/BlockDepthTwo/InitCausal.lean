/- Polynomial moments and disjoint Gaussian coordinates of the initial prefix and suffix. -/
import TensorEngine.Proofs.BlockDepthTwo.Causal
import TensorEngine.Proofs.DepthRay.DriftHalf

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs
open DepthRay (wOf wOf_congr Det)
open DepthRay.DriftHalf (Mom)

variable {n L : ℕ}

lemma measurable_gaussA (l : ℕ) (i j : Fin n) :
    Measurable fun W : Idx (2 * L) n → ℝ => gaussA W l i j :=
  (DepthRay.measurable_wOf (2 * l) i j).div_const _

lemma measurable_gaussB (l : ℕ) (i j : Fin n) :
    Measurable fun W : Idx (2 * L) n → ℝ => gaussB W l i j :=
  (DepthRay.measurable_wOf (2 * l + 1) i j).div_const _

lemma mom_wOf {M : ℕ} (l : ℕ) (i j : Fin n) :
    Mom (fun W : Idx M n → ℝ => wOf W l i j) := by
  unfold wOf
  split_ifs with h
  · exact Mom.coord _
  · exact Mom.const 0

lemma mom_gaussA (l : ℕ) (i j : Fin n) :
    Mom (fun W : Idx (2 * L) n → ℝ => gaussA W l i j) := by
  simpa only [gaussA, div_eq_mul_inv, mul_comm] using
    (mom_wOf (M := 2 * L) (2 * l) i j).const_mul (Real.sqrt n)⁻¹

lemma mom_gaussB (l : ℕ) (i j : Fin n) :
    Mom (fun W : Idx (2 * L) n → ℝ => gaussB W l i j) := by
  simpa only [gaussB, div_eq_mul_inv, mul_comm] using
    (mom_wOf (M := 2 * L) (2 * l + 1) i j).const_mul (Real.sqrt n)⁻¹

lemma mom_netX {ι : Type} [Fintype ι] (c : ℝ)
    (A B : (ι → ℝ) → ℕ → Mat n) (u : Vec n)
    (hA : ∀ l i j, Mom fun w => A w l i j)
    (hB : ∀ l i j, Mom fun w => B w l i j) :
    ∀ l i, Mom fun w => netX c (A w) (B w) u l i
  | 0, i => Mom.const (u i)
  | l + 1, i => by
    change Mom fun w => netX c (A w) (B w) u l i +
      c * ∑ j, B w l i j * ∑ k, A w l j k * netX c (A w) (B w) u l k
    exact (mom_netX c A B u hA hB l i).add
      ((Mom.sum _ fun j _ => (hB l i j).mul
        (Mom.sum _ fun k _ => (hA l j k).mul
          (mom_netX c A B u hA hB l k))).const_mul c)

lemma mom_netD {ι : Type} [Fintype ι] (c : ℝ)
    (A B : (ι → ℝ) → ℕ → Mat n) (v : Vec n)
    (hA : ∀ l i j, Mom fun w => A w l i j)
    (hB : ∀ l i j, Mom fun w => B w l i j) :
    ∀ k i, Mom fun w => netD c L (A w) (B w) v k i :=
  mom_netX c (fun w k => trans (B w (L - (k + 1))))
    (fun w k => trans (A w (L - (k + 1)))) v
    (fun _ i j => hB _ j i) (fun _ i j => hA _ j i)

lemma mom_ms {ι : Type} [Fintype ι] (x : (ι → ℝ) → Vec n)
    (hx : ∀ i, Mom fun w => x w i) : Mom fun w => Stab.ms (x w) := by
  have hs : Mom fun w => ∑ i, x w i ^ 2 :=
    Mom.sum _ fun i _ => ((hx i).mul (hx i)).congr fun w => sq _
  exact (hs.const_mul (n : ℝ)⁻¹).congr fun w => by unfold Stab.ms; ring

lemma gauss_input_past_det (c : ℝ) (u : Vec n) (l : ℕ) (i : Fin n) :
    Det {p : Idx (2 * L) n | (p.1 : ℕ) < 2 * l}
      (fun W => netX c (gaussA W) (gaussB W) u l i) := by
  intro W W' h
  apply congrFun (netX_congr c _ _ _ _ u l ?_) i
  intro k hk
  have ha : wOf W (2 * k) = wOf W' (2 * k) :=
    wOf_congr _ fun p hp => h p (by change (p.1 : ℕ) < 2 * l; omega)
  have hb : wOf W (2 * k + 1) = wOf W' (2 * k + 1) :=
    wOf_congr _ fun p hp => h p (by change (p.1 : ℕ) < 2 * l; omega)
  constructor
  · change (fun i j => wOf W (2 * k) i j / Real.sqrt n) = _
    rw [ha]
    rfl
  · change (fun i j => wOf W (2 * k + 1) i j / Real.sqrt n) = _
    rw [hb]
    rfl

lemma gauss_backward_future_det (c : ℝ) (v : Vec n) {k : ℕ} (hk : k ≤ L) (i : Fin n) :
    Det {p : Idx (2 * L) n | 2 * (L - k) ≤ (p.1 : ℕ)}
      (fun W => netD c L (gaussA W) (gaussB W) v k i) := by
  intro W W' h
  apply congrFun (netD_congr c _ _ _ _ v k hk ?_) i
  intro l hl hlL
  have ha : wOf W (2 * l) = wOf W' (2 * l) :=
    wOf_congr _ fun p hp => h p (by change 2 * (L - k) ≤ (p.1 : ℕ); omega)
  have hb : wOf W (2 * l + 1) = wOf W' (2 * l + 1) :=
    wOf_congr _ fun p hp => h p (by change 2 * (L - k) ≤ (p.1 : ℕ); omega)
  constructor
  · change (fun i j => wOf W (2 * l) i j / Real.sqrt n) = _
    rw [ha]
    rfl
  · change (fun i j => wOf W (2 * l + 1) i j / Real.sqrt n) = _
    rw [hb]
    rfl

lemma gauss_input_det (c : ℝ) (u : Vec n) (l : ℕ) (i : Fin n) :
    Det {p : Idx (2 * L) n | (p.1 : ℕ) ≠ 2 * l ∧ (p.1 : ℕ) ≠ 2 * l + 1}
      (fun W => netX c (gaussA W) (gaussB W) u l i) :=
  (gauss_input_past_det c u l i).mono (by
    intro p hp
    change (p.1 : ℕ) < 2 * l at hp
    exact ⟨by omega, by omega⟩)

lemma gauss_downstream_det (c : ℝ) (v : Vec n) {l : ℕ} (hl : l < L) (i : Fin n) :
    Det {p : Idx (2 * L) n | (p.1 : ℕ) ≠ 2 * l ∧ (p.1 : ℕ) ≠ 2 * l + 1}
      (fun W => downstream c L (gaussA W) (gaussB W) v l i) :=
  (gauss_backward_future_det c v (k := L - (l + 1)) (by omega) i).mono
    (by
      intro p hp
      change 2 * (L - (L - (l + 1))) ≤ (p.1 : ℕ) at hp
      exact ⟨by omega, by omega⟩)

/-- The initial block input and its loss-free output adjoint use disjoint Gaussian coordinates. -/
theorem gauss_input_downstream_indep (c : ℝ) (u v : Vec n) {l : ℕ} (hl : l < L) :
    IndepFun (fun W : Idx (2 * L) n → ℝ => netX c (gaussA W) (gaussB W) u l)
      (fun W => downstream c L (gaussA W) (gaussB W) v l) (matsLaw (2 * L) n) := by
  apply DepthRay.indep_of_det
    (S := {p : Idx (2 * L) n | (p.1 : ℕ) < 2 * l})
    (T := {p : Idx (2 * L) n | 2 * (L - (L - (l + 1))) ≤ (p.1 : ℕ)})
  · apply Set.disjoint_left.2
    intro p hp hq
    change (p.1 : ℕ) < 2 * l at hp
    change 2 * (L - (L - (l + 1))) ≤ (p.1 : ℕ) at hq
    omega
  · exact Measurable.of_eval fun i =>
      measurable_netX c gaussA gaussB u measurable_gaussA measurable_gaussB l i
  · exact Measurable.of_eval fun i =>
      measurable_netD c gaussA gaussB v measurable_gaussA measurable_gaussB (L - (l + 1)) i
  · intro W W' h
    exact funext fun i => gauss_input_past_det c u l i W W' h
  · intro W W' h
    exact funext fun i => gauss_backward_future_det c v (k := L - (l + 1)) (by omega) i W W' h

theorem integral_gauss_ms_mul (c : ℝ) (u v : Vec n) {l : ℕ} (hl : l < L) :
    (∫ W, Stab.ms (netX c (gaussA W) (gaussB W) u l) *
      Stab.ms (downstream c L (gaussA W) (gaussB W) v l) ∂matsLaw (2 * L) n)
      = (∫ W, Stab.ms (netX c (gaussA W) (gaussB W) u l) ∂matsLaw (2 * L) n) *
        ∫ W, Stab.ms (downstream c L (gaussA W) (gaussB W) v l) ∂matsLaw (2 * L) n := by
  have hm : Measurable (Stab.ms (n := n)) := by unfold Stab.ms; fun_prop
  have hi := (gauss_input_downstream_indep c u v hl).comp hm hm
  exact hi.integral_mul_eq_mul_integral
    (hm.comp (Measurable.of_eval fun i =>
      measurable_netX c gaussA gaussB u measurable_gaussA measurable_gaussB l i)).aestronglyMeasurable
    (hm.comp (Measurable.of_eval fun i =>
      measurable_netD c gaussA gaussB v measurable_gaussA measurable_gaussB (L - (l + 1)) i)).aestronglyMeasurable

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gauss_input_downstream_indep
#print axioms TensorEngine.BlockDepthTwo.integral_gauss_ms_mul
