/- Exact Gaussian drift with old signals, separated from the recomputed learned pairing. -/
import TensorEngine.Proofs.BlockDepthTwo.GaussianMean
import TensorEngine.Proofs.BlockDepthTwo.TwoStep

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (Idx matsLaw stdG mv ip)
open Programs.Stab (ms)
open DepthRay
open DepthRay.DriftHalf (Mom)

variable {M n : ℕ}

lemma mom_descentMass (A B : (Idx M n → ℝ) → Mat n) (x d : (Idx M n → ℝ) → Vec n)
    (hA : ∀ i j, Mom fun Ws => A Ws i j) (hB : ∀ i j, Mom fun Ws => B Ws i j)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hd : ∀ i, Mom fun Ws => d Ws i) :
    Mom fun Ws => descentMass (A Ws) (B Ws) (x Ws) (d Ws) :=
  ((mom_ms x hx).mul (mom_ms _ (mom_mv _ d (fun i j => hB j i) hd))).add
    ((mom_ms _ (mom_mv A x hA hx)).mul (mom_ms d hd))

/-- Each of the two fresh local matrices contributes the same expected descent energy. -/
theorem gaussian_descentMass_mean (hn : 0 < n) (a b : Fin M)
    (x d : (Idx M n → ℝ) → Vec n)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hd : ∀ i, Mom fun Ws => d Ws i) :
    (∫ Ws, descentMass (fun i j => Ws (a, i, j) / Real.sqrt n)
      (fun i j => Ws (b, i, j) / Real.sqrt n) (x Ws) (d Ws) ∂matsLaw M n)
      = 2 * ∫ Ws, ms (x Ws) * ms (d Ws) ∂matsLaw M n := by
  have hA := fresh_ms_mul hn (gindex a false) (gindex_injective a false)
    (S := {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b}) (by intro i j; simp)
    x d hxd hdd hxm hdm hx hd
  have hB := fresh_ms_mul hn (gindex b true) (gindex_injective b true)
    (S := {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b}) (by intro i j; simp)
    d x hdd hxd hdm hxm hd hx
  have hmA : ∀ i j, Mom fun Ws : Idx M n → ℝ => Ws (a, i, j) / Real.sqrt n :=
    fun i j => ((Mom.coord (a, i, j)).const_mul (Real.sqrt n)⁻¹).congr fun _ => by ring
  have hmB : ∀ i j, Mom fun Ws : Idx M n → ℝ => Ws (b, i, j) / Real.sqrt n :=
    fun i j => ((Mom.coord (b, i, j)).const_mul (Real.sqrt n)⁻¹).congr fun _ => by ring
  simp only [gMul_eq_mv, gindex, Bool.false_eq_true, ↓reduceIte] at hA hB
  unfold descentMass trans
  rw [integral_add
    (mom_integrable ((mom_ms x hx).mul (mom_ms _ (mom_mv _ d (fun i j => hmB j i) hd))))
    (mom_integrable ((mom_ms _ (mom_mv _ x hmA hx)).mul (mom_ms d hd)))]
  rw [show (∫ Ws, ms (x Ws) * ms (mv (fun i j => Ws (b, j, i) / Real.sqrt n) (d Ws))
      ∂matsLaw M n) = ∫ Ws, ms (x Ws) * ms (d Ws) ∂matsLaw M n from by
    simpa only [trans, mul_comm] using hB, hA]
  ring

/-- The exact expected correlation after updating the local matrices, retaining the old signals. -/
theorem gaussian_updated_frozen_mean (hn : 0 < n) (a b : Fin M) (hab : a ≠ b)
    (s χ : ℝ) (x d : (Idx M n → ℝ) → Vec n)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hd : ∀ i, Mom fun Ws => d Ws i) :
    let A := fun Ws i j => Ws (a, i, j) / Real.sqrt n
    let B := fun Ws i j => Ws (b, i, j) / Real.sqrt n
    (∫ Ws, corr (updatedA s χ (A Ws) (B Ws) (x Ws) (d Ws))
      (updatedB s χ (A Ws) (B Ws) (x Ws) (d Ws)) (x Ws) (d Ws) ∂matsLaw M n)
      = -2 * s * χ * ∫ Ws, ms (x Ws) * ms (d Ws) ∂matsLaw M n := by
  dsimp only
  let A := fun Ws : Idx M n → ℝ => fun i j => Ws (a, i, j) / Real.sqrt n
  let B := fun Ws : Idx M n → ℝ => fun i j => Ws (b, i, j) / Real.sqrt n
  let f := fun Ws => 1 + s ^ 2 * χ ^ 2 * ms (x Ws) * ms (d Ws)
  have hmA : ∀ i j, Mom fun Ws => A Ws i j :=
    fun i j => ((Mom.coord (a, i, j)).const_mul (Real.sqrt n)⁻¹).congr fun _ => by dsimp [A]; ring
  have hmB : ∀ i j, Mom fun Ws => B Ws i j :=
    fun i j => ((Mom.coord (b, i, j)).const_mul (Real.sqrt n)⁻¹).congr fun _ => by dsimp [B]; ring
  have hfm : Measurable f := measurable_const.add
    ((measurable_const.mul (measurable_ms_field x hxm)).mul (measurable_ms_field d hdm))
  have hf : Mom f := (Mom.const 1).add (((mom_ms x hx).const_mul (s ^ 2 * χ ^ 2)).mul (mom_ms d hd))
  have hfd : Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} f := by
    intro w w' hw
    dsimp [f]
    have ex := det_ms x hxd w w' hw
    have ed := det_ms d hdd w w' hw
    change ms (x w) = ms (x w') at ex
    change ms (d w) = ms (d w') at ed
    rw [ex, ed]
  have hzero := gCorr_weighted_mean a b hab x d f hxd hdd hfd hxm hdm hfm
    (fun i k => mom_memLp ((hf.mul (hd i)).mul (hx k)))
  simp_rw [corr_updated_frozen]
  rw [integral_sub (mom_integrable (hf.mul (mom_corr A B x d hmA hmB hx hd)))
    ((mom_integrable (mom_descentMass A B x d hmA hmB hx hd)).const_mul (s * χ)),
    integral_const_mul]
  rw [show (∫ Ws, (1 + s ^ 2 * χ ^ 2 * ms (x Ws) * ms (d Ws)) *
      corr (A Ws) (B Ws) (x Ws) (d Ws) ∂matsLaw M n) = 0 from by
    simpa only [A, B, corr_normalized hn] using hzero]
  rw [gaussian_descentMass_mean hn a b x d hxd hdd hxm hdm hx hd]
  ring

variable {L : ℕ}

/-- The old-signal mean after one simultaneous update of every Gaussian block. -/
theorem gauss_updated_frozen_mean (hn : 0 < n) (c a χ : ℝ) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    let x := fun Ws => netX c (gaussA Ws) (gaussB Ws) u l
    let d := fun Ws => downstream c L (gaussA Ws) (gaussB Ws) v l
    (∫ Ws, corr (updatedA a χ (gaussA Ws l) (gaussB Ws l) (x Ws) (d Ws))
      (updatedB a χ (gaussA Ws l) (gaussB Ws l) (x Ws) (d Ws)) (x Ws) (d Ws)
      ∂matsLaw (2 * L) n) = -2 * a * χ * ms u * ms v * (1 + c ^ 2) ^ (L - 1) := by
  dsimp only
  let ia : Fin (2 * L) := ⟨2 * l, by omega⟩
  let ib : Fin (2 * L) := ⟨2 * l + 1, by omega⟩
  let x := fun Ws : Idx (2 * L) n → ℝ => netX c (gaussA Ws) (gaussB Ws) u l
  let d := fun Ws : Idx (2 * L) n → ℝ => downstream c L (gaussA Ws) (gaussB Ws) v l
  have hab : ia ≠ ib := by intro h; have hh := congrArg Fin.val h; simp [ia, ib] at hh
  have hxd : ∀ i, Det {p : Idx (2 * L) n | p.1 ≠ ia ∧ p.1 ≠ ib} (fun Ws => x Ws i) := by
    intro i w w' hw
    exact gauss_input_det c u l i w w' fun p hp => hw p
      ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have hdd : ∀ i, Det {p : Idx (2 * L) n | p.1 ≠ ia ∧ p.1 ≠ ib} (fun Ws => d Ws i) := by
    intro i w w' hw
    exact gauss_downstream_det c v hl i w w' fun p hp => hw p
      ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have h := gaussian_updated_frozen_mean hn ia ib hab a χ x d hxd hdd
    (measurable_netX c gaussA gaussB u measurable_gaussA measurable_gaussB l)
    (measurable_netD c gaussA gaussB v measurable_gaussA measurable_gaussB (L - (l + 1)))
    (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB l)
    (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (l + 1)))
  have hA : ∀ Ws : Idx (2 * L) n → ℝ, gaussA Ws l = fun i j => Ws (ia, i, j) / Real.sqrt n := by
    intro Ws
    ext i j
    simp only [gaussA, DepthRay.wOf_apply' (by omega : 2 * l < 2 * L), ia]
  have hB : ∀ Ws : Idx (2 * L) n → ℝ, gaussB Ws l = fun i j => Ws (ib, i, j) / Real.sqrt n := by
    intro Ws
    ext i j
    simp only [gaussB, DepthRay.wOf_apply' (by omega : 2 * l + 1 < 2 * L), ib]
  change (∫ Ws, corr (updatedA a χ (gaussA Ws l) (gaussB Ws l) (x Ws) (d Ws))
    (updatedB a χ (gaussA Ws l) (gaussB Ws l) (x Ws) (d Ws)) (x Ws) (d Ws) ∂matsLaw (2 * L) n) = _
  simp_rw [hA, hB]
  rw [h]
  change -2 * a * χ * (∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u l) *
    ms (downstream c L (gaussA Ws) (gaussB Ws) v l) ∂matsLaw (2 * L) n) = _
  rw [integral_gauss_ms_mul c u v hl, gauss_forward_ms hn c u l hl.le]
  simp only [downstream]
  rw [gauss_backward_ms hn c v (L - (l + 1)) (Nat.sub_le _ _)]
  rw [show (1 + c ^ 2) ^ l * ms u * ((1 + c ^ 2) ^ (L - (l + 1)) * ms v) =
    ms u * ms v * ((1 + c ^ 2) ^ l * (1 + c ^ 2) ^ (L - (l + 1))) by ring, ← pow_add]
  rw [show l + (L - (l + 1)) = L - 1 by omega]
  ring

/-- Polynomial parameter families produced by the first simultaneous update. -/
def updatedStackA (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) : ℕ → Mat n :=
  fun l => updatedA a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l)

def updatedStackB (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) : ℕ → Mat n :=
  fun l => updatedB a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l)

/-- Every term caused by recomputing the prefix and suffix after the first full update. -/
def learnedSignalCorrection (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) (l : ℕ) : ℝ :=
  let A₁ := updatedStackA c a χ L A B u v
  let B₁ := updatedStackB c a χ L A B u v
  let x := netX c A B u l
  let d := downstream c L A B v l
  let dx := fun i => netX c A₁ B₁ u l i - x i
  let dd := fun i => downstream c L A₁ B₁ v l i - d i
  corr (A₁ l) (B₁ l) dx d + corr (A₁ l) (B₁ l) x dd + corr (A₁ l) (B₁ l) dx dd

lemma mom_updatedA (a χ : ℝ) (A B : (Idx M n → ℝ) → Mat n)
    (x d : (Idx M n → ℝ) → Vec n)
    (hA : ∀ i j, Mom fun Ws => A Ws i j) (hB : ∀ i j, Mom fun Ws => B Ws i j)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hd : ∀ i, Mom fun Ws => d Ws i) (i j : Fin n) :
    Mom fun Ws => updatedA a χ (A Ws) (B Ws) (x Ws) (d Ws) i j := by
  apply (hA i j).add
  exact (((mom_mv (fun Ws => trans (B Ws)) d (fun i j => hB j i) hd i).mul (hx j)).const_mul
    (-a * χ / n)).congr fun Ws => by unfold deltaA rank; ring

lemma mom_updatedB (a χ : ℝ) (A B : (Idx M n → ℝ) → Mat n)
    (x d : (Idx M n → ℝ) → Vec n)
    (hA : ∀ i j, Mom fun Ws => A Ws i j) (hB : ∀ i j, Mom fun Ws => B Ws i j)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hd : ∀ i, Mom fun Ws => d Ws i) (i j : Fin n) :
    Mom fun Ws => updatedB a χ (A Ws) (B Ws) (x Ws) (d Ws) i j := by
  apply (hB i j).add
  exact (((hd i).mul (mom_mv A x hA hx j)).const_mul (-a * χ / n)).congr fun Ws => by
    unfold deltaB rank
    ring

/-- With a linear loss these polynomial families agree with the coordinate-defined SGD matrices in use. -/
lemma updatedStack_eq_sgd (c η χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    updatedStackA c (η * c) χ L A B u v l = sgdMatricesA c η L (fun z => χ * z) A B u v l ∧
    updatedStackB c (η * c) χ L A B u v l = sgdMatricesB c η L (fun z => χ * z) A B u v l := by
  have hℓ : HasDerivAt (fun z : ℝ => χ * z) χ (netOut c L A B u v) := by
    simpa using (hasDerivAt_id (netOut c L A B u v)).const_mul χ
  rw [sgdMatricesA_eq_updated c η L _ A B u v hℓ.differentiableAt hl,
    sgdMatricesB_eq_updated c η L _ A B u v hℓ.differentiableAt hl, hℓ.deriv]
  exact ⟨rfl, rfl⟩

/-- The learned pairing is the actual coordinate-defined first SGD pairing, including recomputed signals. -/
lemma learned_corr_eq_sgd (c η χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    let A₁ := updatedStackA c (η * c) χ L A B u v
    let B₁ := updatedStackB c (η * c) χ L A B u v
    let A' := sgdMatricesA c η L (fun z => χ * z) A B u v
    let B' := sgdMatricesB c η L (fun z => χ * z) A B u v
    corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l) =
      corr (A' l) (B' l) (netX c A' B' u l) (downstream c L A' B' v l) := by
  dsimp only
  have hx := netX_congr c (updatedStackA c (η * c) χ L A B u v)
    (updatedStackB c (η * c) χ L A B u v) (sgdMatricesA c η L (fun z => χ * z) A B u v)
    (sgdMatricesB c η L (fun z => χ * z) A B u v) u l
    (fun k hk => updatedStack_eq_sgd c η χ L A B u v (lt_trans hk hl))
  have hd := netD_congr c (updatedStackA c (η * c) χ L A B u v)
    (updatedStackB c (η * c) χ L A B u v) (sgdMatricesA c η L (fun z => χ * z) A B u v)
    (sgdMatricesB c η L (fun z => χ * z) A B u v) v (L - (l + 1)) (Nat.sub_le _ _)
    (fun k _ hk => updatedStack_eq_sgd c η χ L A B u v hk)
  rw [hx, downstream, hd, (updatedStack_eq_sgd c η χ L A B u v hl).1,
    (updatedStack_eq_sgd c η χ L A B u v hl).2]
  rfl

/-- Exact learned mean: the nonzero local drift plus the full changed-signal correction. -/
theorem gauss_learned_corr_mean (hn : 0 < n) (c a χ : ℝ) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    (∫ Ws, let A₁ := updatedStackA c a χ L (gaussA Ws) (gaussB Ws) u v
      let B₁ := updatedStackB c a χ L (gaussA Ws) (gaussB Ws) u v
      corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)
      ∂matsLaw (2 * L) n) = -2 * a * χ * ms u * ms v * (1 + c ^ 2) ^ (L - 1) +
        ∫ Ws, learnedSignalCorrection c a χ L (gaussA Ws) (gaussB Ws) u v l ∂matsLaw (2 * L) n := by
  let A₁ := fun Ws : Idx (2 * L) n → ℝ => updatedStackA c a χ L (gaussA Ws) (gaussB Ws) u v
  let B₁ := fun Ws : Idx (2 * L) n → ℝ => updatedStackB c a χ L (gaussA Ws) (gaussB Ws) u v
  let x := fun Ws : Idx (2 * L) n → ℝ => netX c (gaussA Ws) (gaussB Ws) u l
  let d := fun Ws : Idx (2 * L) n → ℝ => downstream c L (gaussA Ws) (gaussB Ws) v l
  let x₁ := fun Ws => netX c (A₁ Ws) (B₁ Ws) u l
  let d₁ := fun Ws => downstream c L (A₁ Ws) (B₁ Ws) v l
  have hx : ∀ i, Mom fun Ws => x Ws i := mom_netX c gaussA gaussB u mom_gaussA mom_gaussB l
  have hd : ∀ i, Mom fun Ws => d Ws i := mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (l + 1))
  have hA : ∀ k i j, Mom fun Ws => A₁ Ws k i j := fun k =>
    mom_updatedA a χ _ _ _ _ (mom_gaussA k) (mom_gaussB k)
      (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB k)
      (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (k + 1)))
  have hB : ∀ k i j, Mom fun Ws => B₁ Ws k i j := fun k =>
    mom_updatedB a χ _ _ _ _ (mom_gaussA k) (mom_gaussB k)
      (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB k)
      (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (k + 1)))
  have hx₁ : ∀ i, Mom fun Ws => x₁ Ws i := mom_netX c A₁ B₁ u hA hB l
  have hd₁ : ∀ i, Mom fun Ws => d₁ Ws i := mom_netD c A₁ B₁ v hA hB (L - (l + 1))
  have hcorr := mom_corr (fun Ws => A₁ Ws l) (fun Ws => B₁ Ws l) x d (hA l) (hB l) hx hd
  have hR : Mom (fun Ws => learnedSignalCorrection c a χ L (gaussA Ws) (gaussB Ws) u v l) :=
    ((mom_corr (fun Ws => A₁ Ws l) (fun Ws => B₁ Ws l) _ d (hA l) (hB l)
      (fun i => (hx₁ i).sub (hx i)) hd).add
      (mom_corr (fun Ws => A₁ Ws l) (fun Ws => B₁ Ws l) x _ (hA l) (hB l) hx
        (fun i => (hd₁ i).sub (hd i)))).add
      (mom_corr (fun Ws => A₁ Ws l) (fun Ws => B₁ Ws l) _ _ (hA l) (hB l)
        (fun i => (hx₁ i).sub (hx i)) (fun i => (hd₁ i).sub (hd i)))
  have he : ∀ Ws, corr (A₁ Ws l) (B₁ Ws l) (x₁ Ws) (d₁ Ws) =
      corr (A₁ Ws l) (B₁ Ws l) (x Ws) (d Ws) +
        learnedSignalCorrection c a χ L (gaussA Ws) (gaussB Ws) u v l := by
    intro Ws
    have h := corr_changed_signals (A₁ Ws l) (B₁ Ws l) (x Ws) (d Ws)
      (fun i => x₁ Ws i - x Ws i) (fun i => d₁ Ws i - d Ws i)
    simp only [add_sub_cancel] at h
    change _ = _ + (_ + _ + _)
    rw [h]
    ring
  change (∫ Ws, corr (A₁ Ws l) (B₁ Ws l) (x₁ Ws) (d₁ Ws) ∂matsLaw (2 * L) n) = _
  simp_rw [he]
  rw [integral_add (mom_integrable hcorr) (mom_integrable hR)]
  rw [show (∫ Ws, corr (A₁ Ws l) (B₁ Ws l) (x Ws) (d Ws) ∂matsLaw (2 * L) n) =
      -2 * a * χ * ms u * ms v * (1 + c ^ 2) ^ (L - 1) from gauss_updated_frozen_mean hn c a χ u v hl]

/-- The mean identity for the first coordinate-defined SGD step and its recomputed learned signals. -/
theorem gauss_sgd_corr_mean (hn : 0 < n) (c η χ : ℝ) (u v : Vec n)
    {l : ℕ} (hl : l < L) :
    (∫ Ws, let A₁ := sgdMatricesA c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v
      let B₁ := sgdMatricesB c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v
      corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)
      ∂matsLaw (2 * L) n) = -2 * (η * c) * χ * ms u * ms v * (1 + c ^ 2) ^ (L - 1) +
        ∫ Ws, learnedSignalCorrection c (η * c) χ L (gaussA Ws) (gaussB Ws) u v l ∂matsLaw (2 * L) n := by
  have he : ∀ Ws : Idx (2 * L) n → ℝ,
      (let A₁ := sgdMatricesA c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v
       let B₁ := sgdMatricesB c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v
       corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)) =
      (let A₁ := updatedStackA c (η * c) χ L (gaussA Ws) (gaussB Ws) u v
       let B₁ := updatedStackB c (η * c) χ L (gaussA Ws) (gaussB Ws) u v
       corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)) :=
    fun Ws => (learned_corr_eq_sgd c η χ L (gaussA Ws) (gaussB Ws) u v hl).symm
  simp_rw [he]
  exact gauss_learned_corr_mean hn c (η * c) χ u v hl

/-- The frozen-signal drift is of order |aχ| on the full initialization energy budget. -/
theorem gauss_frozen_mean_magnitude (hn : 0 < n) (a χ : ℝ) {c c0 : ℝ}
    (hc : c ^ 2 * L ≤ c0 ^ 2) (u v : Vec n) {l : ℕ} (hl : l < L) :
    let m := ∫ Ws, let x := netX c (gaussA Ws) (gaussB Ws) u l
      let d := downstream c L (gaussA Ws) (gaussB Ws) v l
      corr (updatedA a χ (gaussA Ws l) (gaussB Ws l) x d)
        (updatedB a χ (gaussA Ws l) (gaussB Ws l) x d) x d ∂matsLaw (2 * L) n
    2 * |a * χ| * ms u * ms v ≤ |m| ∧
      |m| ≤ 2 * |a * χ| * ms u * ms v * Real.exp (c0 ^ 2) := by
  dsimp only
  rw [gauss_updated_frozen_mean hn c a χ u v hl]
  have hu : 0 ≤ ms u := by unfold ms; positivity
  have hv : 0 ≤ ms v := by unfold ms; positivity
  have hg : 0 ≤ (1 + c ^ 2) ^ (L - 1) := by positivity
  have he : |-2 * a * χ * ms u * ms v * (1 + c ^ 2) ^ (L - 1)| =
      (2 * |a * χ| * ms u * ms v) * (1 + c ^ 2) ^ (L - 1) := by
    simp only [abs_mul, abs_of_nonneg hu, abs_of_nonneg hv, abs_of_nonneg hg]
    norm_num only [abs_neg]
    ring
  rw [he]
  have hscale : 0 ≤ 2 * |a * χ| * ms u * ms v := by positivity
  have hb := energy_growth_bounds hc (Nat.sub_le L 1)
  exact ⟨by nlinarith [mul_le_mul_of_nonneg_left hb.1 hscale],
    mul_le_mul_of_nonneg_left hb.2 hscale⟩

/-- At depth one there are no changed surrounding signals, so the same mean is the genuine SGD mean. -/
theorem gauss_sgd_corr_mean_one (hn : 0 < n) (c η χ : ℝ) (u v : Vec n) :
    (∫ Ws, let A₁ := sgdMatricesA c η 1 (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v
      let B₁ := sgdMatricesB c η 1 (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v
      corr (A₁ 0) (B₁ 0) (netX c A₁ B₁ u 0) (downstream c 1 A₁ B₁ v 0)
      ∂matsLaw (2 * 1) n) = -2 * (η * c) * χ * ms u * ms v := by
  rw [gauss_sgd_corr_mean hn c η χ u v (by omega : 0 < 1)]
  simp [learnedSignalCorrection, downstream, netX, netD, stack, corr, mv, ip]

/-- All finite moments exist for the genuine first-SGD pairing, although this alone is not a uniform bound. -/
theorem mom_gauss_sgd_corr (c η χ : ℝ) (u v : Vec n) {l : ℕ} (hl : l < L) :
    Mom (fun Ws : Idx (2 * L) n → ℝ => learnedCorr c η L (fun z => χ * z)
      (gaussA Ws) (gaussB Ws) u v l) := by
  let A₁ := fun Ws : Idx (2 * L) n → ℝ => updatedStackA c (η * c) χ L (gaussA Ws) (gaussB Ws) u v
  let B₁ := fun Ws : Idx (2 * L) n → ℝ => updatedStackB c (η * c) χ L (gaussA Ws) (gaussB Ws) u v
  have hA : ∀ k i j, Mom fun Ws => A₁ Ws k i j := fun k =>
    mom_updatedA (η * c) χ _ _ _ _ (mom_gaussA k) (mom_gaussB k)
      (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB k)
      (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (k + 1)))
  have hB : ∀ k i j, Mom fun Ws => B₁ Ws k i j := fun k =>
    mom_updatedB (η * c) χ _ _ _ _ (mom_gaussA k) (mom_gaussB k)
      (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB k)
      (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (k + 1)))
  have h := mom_corr (fun Ws => A₁ Ws l) (fun Ws => B₁ Ws l)
    (fun Ws => netX c (A₁ Ws) (B₁ Ws) u l) (fun Ws => downstream c L (A₁ Ws) (B₁ Ws) v l)
    (hA l) (hB l) (mom_netX c A₁ B₁ u hA hB l) (mom_netD c A₁ B₁ v hA hB (L - (l + 1)))
  exact h.congr fun Ws => (learned_corr_eq_sgd c η χ L (gaussA Ws) (gaussB Ws) u v hl).symm

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gaussian_descentMass_mean
#print axioms TensorEngine.BlockDepthTwo.gaussian_updated_frozen_mean

#print axioms TensorEngine.BlockDepthTwo.gauss_updated_frozen_mean

#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_mean

#print axioms TensorEngine.BlockDepthTwo.gauss_frozen_mean_magnitude
#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_mean_one

#print axioms TensorEngine.BlockDepthTwo.mom_gauss_sgd_corr
