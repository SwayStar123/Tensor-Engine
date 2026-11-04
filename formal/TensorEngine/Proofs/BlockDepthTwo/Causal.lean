/- The two matrices of a block are absent from its initial input and output adjoint. -/
import TensorEngine.Proofs.BlockDepthTwo.Basic
import TensorEngine.Proofs.DepthRay.Trunc

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs
open DepthRay (wOf wOf_congr Det)

variable {n L : ℕ}

def gaussA (W : Idx (2 * L) n → ℝ) (l : ℕ) : Mat n :=
  fun i j => wOf W (2 * l) i j / Real.sqrt n

def gaussB (W : Idx (2 * L) n → ℝ) (l : ℕ) : Mat n :=
  fun i j => wOf W (2 * l + 1) i j / Real.sqrt n

def truncA (R : ℝ) (W : Idx (2 * L) n → ℝ) (l : ℕ) : Mat n :=
  fun i j => DepthRay.tW R ∅ W (2 * l) i j / Real.sqrt n

def truncB (R : ℝ) (W : Idx (2 * L) n → ℝ) (l : ℕ) : Mat n :=
  fun i j => DepthRay.tW R ∅ W (2 * l + 1) i j / Real.sqrt n

lemma truncA_bound (R : ℝ) (W : Idx (2 * L) n → ℝ) (l : ℕ) :
    Stab.OpNormLe (truncA R W l) R := DepthRay.tW_opNormLe R ∅ W (2 * l)

lemma truncB_bound (R : ℝ) (W : Idx (2 * L) n → ℝ) (l : ℕ) :
    Stab.OpNormLe (truncB R W l) R := DepthRay.tW_opNormLe R ∅ W (2 * l + 1)

lemma measurable_netX {Ω : Type*} [MeasurableSpace Ω] (c : ℝ)
    (A B : Ω → ℕ → Mat n) (u : Vec n)
    (hA : ∀ l i j, Measurable fun w => A w l i j)
    (hB : ∀ l i j, Measurable fun w => B w l i j) :
    ∀ l i, Measurable fun w => netX c (A w) (B w) u l i
  | 0, _ => measurable_const
  | l + 1, i => by
    change Measurable fun w => netX c (A w) (B w) u l i +
      c * ∑ j, B w l i j * ∑ k, A w l j k * netX c (A w) (B w) u l k
    exact (measurable_netX c A B u hA hB l i).add
      ((Finset.measurable_sum _ fun j _ => (hB l i j).mul
        (Finset.measurable_sum _ fun k _ => (hA l j k).mul
          (measurable_netX c A B u hA hB l k))).const_mul c)

lemma measurable_netD {Ω : Type*} [MeasurableSpace Ω] (c : ℝ)
    (A B : Ω → ℕ → Mat n) (v : Vec n)
    (hA : ∀ l i j, Measurable fun w => A w l i j)
    (hB : ∀ l i j, Measurable fun w => B w l i j) :
    ∀ k i, Measurable fun w => netD c L (A w) (B w) v k i :=
  measurable_netX c (fun w k => trans (B w (L - (k + 1))))
    (fun w k => trans (A w (L - (k + 1)))) v
    (fun _ i j => hB _ j i) (fun _ i j => hA _ j i)

lemma measurable_truncA (R : ℝ) (l : ℕ) (i j : Fin n) :
    Measurable fun W : Idx (2 * L) n → ℝ => truncA R W l i j :=
  (DepthRay.tW_meas ∅ (2 * l) i j).div_const _

lemma measurable_truncB (R : ℝ) (l : ℕ) (i j : Fin n) :
    Measurable fun W : Idx (2 * L) n → ℝ => truncB R W l i j :=
  (DepthRay.tW_meas ∅ (2 * l + 1) i j).div_const _

lemma trunc_pair_congr (R : ℝ) {W W' : Idx (2 * L) n → ℝ} (l k : ℕ)
    (hk : k ≠ l)
    (h : ∀ p : Idx (2 * L) n, (p.1 : ℕ) ≠ 2 * l → (p.1 : ℕ) ≠ 2 * l + 1 → W p = W' p) :
    truncA R W k = truncA R W' k ∧ truncB R W k = truncB R W' k := by
  have ha : wOf W (2 * k) = wOf W' (2 * k) :=
    wOf_congr _ fun p hp => h p (by omega) (by omega)
  have hb : wOf W (2 * k + 1) = wOf W' (2 * k + 1) :=
    wOf_congr _ fun p hp => h p (by omega) (by omega)
  constructor
  · change (fun i j => DepthRay.tblk R (wOf W (2 * k)) i j / Real.sqrt n) = _
    rw [ha]
    rfl
  · change (fun i j => DepthRay.tblk R (wOf W (2 * k + 1)) i j / Real.sqrt n) = _
    rw [hb]
    rfl

lemma trunc_input_det (R c : ℝ) (u : Vec n) (l : ℕ) (i : Fin n) :
    Det {p : Idx (2 * L) n | (p.1 : ℕ) ≠ 2 * l ∧ (p.1 : ℕ) ≠ 2 * l + 1}
      (fun W => netX c (truncA R W) (truncB R W) u l i) := by
  intro W W' h
  exact congrFun (netX_congr c _ _ _ _ u l fun k hk =>
    trunc_pair_congr R l k (by omega) (fun p h1 h2 => h p ⟨h1, h2⟩)) i

lemma trunc_downstream_det (R c : ℝ) (v : Vec n) {l : ℕ} (hl : l < L) (i : Fin n) :
    Det {p : Idx (2 * L) n | (p.1 : ℕ) ≠ 2 * l ∧ (p.1 : ℕ) ≠ 2 * l + 1}
      (fun W => downstream c L (truncA R W) (truncB R W) v l i) := by
  intro W W' h
  exact congrFun (netD_congr c _ _ _ _ v (L - (l + 1)) (by omega) fun k hk hkL =>
    trunc_pair_congr R l k (by omega) (fun p h1 h2 => h p ⟨h1, h2⟩)) i

end TensorEngine.BlockDepthTwo
