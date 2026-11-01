/- Exact forward and backward second moments of the executed two-matrix Gaussian stack. -/
import TensorEngine.Proofs.BlockDepthTwo.InitCausal
import TensorEngine.Proofs.BlockDepthTwo.Moment

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (Idx matsLaw stdG mv)
open Programs.Stab (ms)
open DepthRay (Det block_sq block_orth)
open DepthRay.DriftHalf (Mom)

variable {M n : ℕ}

lemma mom_memLp {f : (Idx M n → ℝ) → ℝ} (hf : Mom f) : MemLp f 2 (matsLaw M n) := hf.memLp_two

lemma mom_integrable {f : (Idx M n → ℝ) → ℝ} (hf : Mom f) : Integrable f (matsLaw M n) := hf.integrable

lemma mom_mv (A : (Idx M n → ℝ) → Mat n) (x : (Idx M n → ℝ) → Vec n)
    (hA : ∀ i j, Mom fun Ws => A Ws i j) (hx : ∀ i, Mom fun Ws => x Ws i) (i : Fin n) :
    Mom fun Ws => mv (A Ws) (x Ws) i :=
  Mom.sum _ fun j _ => (hA i j).mul (hx j)

lemma mom_corr (A B : (Idx M n → ℝ) → Mat n) (x d : (Idx M n → ℝ) → Vec n)
    (hA : ∀ i j, Mom fun Ws => A Ws i j) (hB : ∀ i j, Mom fun Ws => B Ws i j)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hd : ∀ i, Mom fun Ws => d Ws i) :
    Mom fun Ws => corr (A Ws) (B Ws) (x Ws) (d Ws) := by
  have h := Mom.sum Finset.univ fun i _ => (mom_mv A x hA hx i).mul
    (mom_mv (fun Ws => trans (B Ws)) d (fun i j => hB j i) hd i)
  exact (h.const_mul (n : ℝ)⁻¹).congr fun Ws => by simp only [corr, dot]; ring

def gindex (a : Fin M) (t : Bool) (i j : Fin n) : Idx M n :=
  if t then (a, j, i) else (a, i, j)

def gMul (q : Fin n → Fin n → Idx M n) (x : (Idx M n → ℝ) → Fin n → ℝ)
    (Ws : Idx M n → ℝ) (i : Fin n) : ℝ :=
  ∑ j, Ws (q i j) * (x Ws j / Real.sqrt n)

lemma mom_gMul (q : Fin n → Fin n → Idx M n) (x : (Idx M n → ℝ) → Fin n → ℝ)
    (hx : ∀ i, Mom fun Ws => x Ws i) (i : Fin n) : Mom fun Ws => gMul q x Ws i :=
  Mom.sum _ fun j _ => (Mom.coord _).mul
    ((hx j).const_mul (Real.sqrt n)⁻¹ |>.congr fun Ws => by simp only [div_eq_mul_inv, mul_comm])

lemma measurable_gMul (q : Fin n → Fin n → Idx M n) (x : (Idx M n → ℝ) → Fin n → ℝ)
    (hx : ∀ i, Measurable fun Ws => x Ws i) (i : Fin n) : Measurable fun Ws => gMul q x Ws i :=
  Finset.measurable_sum _ fun j _ => (measurable_pi_apply _).mul ((hx j).div_const _)

lemma integral_ms (x : (Idx M n → ℝ) → Fin n → ℝ) (hx : ∀ i, Mom fun Ws => x Ws i) :
    ∫ Ws, ms (x Ws) ∂matsLaw M n = (∑ i, ∫ Ws, x Ws i ^ 2 ∂matsLaw M n) / n := by
  unfold ms
  rw [integral_div, integral_finsetSum _ fun i _ => (mom_memLp (hx i)).integrable_sq]

lemma fresh_row_sq (q : Fin n → Fin n → Idx M n)
    {S : Set (Idx M n)} (hq : ∀ i, Function.Injective (q i)) (hS : ∀ i j, q i j ∉ S)
    (x : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det S (fun Ws => x Ws i)) (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) (i : Fin n) :
    ∫ Ws, gMul q x Ws i ^ 2 ∂matsLaw M n = ∫ Ws, ms (x Ws) ∂matsLaw M n := by
  have hc : ∀ j, MemLp (fun Ws => x Ws j / Real.sqrt n) 2 (stdG (Idx M n)) := fun j => by
    simpa only [div_eq_mul_inv, mul_comm, Programs.stdG_idx] using (mom_memLp (hx j)).const_mul (Real.sqrt n)⁻¹
  have hd : ∀ j, Det S (fun Ws => x Ws j / Real.sqrt n) := fun j w w' hw =>
    congrArg (· / Real.sqrt n) (hxd j w w' hw)
  rw [show matsLaw M n = stdG (Idx M n) from rfl]
  simp only [gMul]
  rw [block_sq (hq i) (hS i) hd (fun j => (hxm j).div_const _) hc]
  rw [← integral_finsetSum _ fun j _ => (hc j).integrable_sq]
  apply integral_congr_ae
  exact ae_of_all _ fun Ws => by
    simp only [div_pow, Real.sq_sqrt (Nat.cast_nonneg n), ← Finset.sum_div, ms]

lemma fresh_row_orth (q : Fin n → Fin n → Idx M n) {S : Set (Idx M n)}
    (hS : ∀ i j, q i j ∉ S) (x y : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det S (fun Ws => x Ws i)) (hyd : ∀ i, Det S (fun Ws => y Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i) (hym : ∀ i, Measurable fun Ws => y Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hy : ∀ i, Mom fun Ws => y Ws i) (i : Fin n) :
    ∫ Ws, gMul q x Ws i * y Ws i ∂matsLaw M n = 0 := by
  have hc : ∀ j, MemLp (fun Ws => x Ws j / Real.sqrt n) 2 (stdG (Idx M n)) := fun j => by
    simpa only [div_eq_mul_inv, mul_comm, Programs.stdG_idx] using (mom_memLp (hx j)).const_mul (Real.sqrt n)⁻¹
  exact block_orth (hS i) (fun j w w' hw => congrArg (· / Real.sqrt n) (hxd j w w' hw))
    (fun j => (hxm j).div_const _) hc (hyd i) (hym i) (hy i).memLp_two

/-- A fresh Gaussian matrix contributes exactly c² ms(x), with zero cross term against the past. -/
lemma fresh_affine_ms (hn : 0 < n) (q : Fin n → Fin n → Idx M n)
    {S : Set (Idx M n)} (hq : ∀ i, Function.Injective (q i)) (hS : ∀ i j, q i j ∉ S)
    (x y : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det S (fun Ws => x Ws i)) (hyd : ∀ i, Det S (fun Ws => y Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i) (hym : ∀ i, Measurable fun Ws => y Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hy : ∀ i, Mom fun Ws => y Ws i) (c : ℝ) :
    ∫ Ws, ms (fun i => y Ws i + c * gMul q x Ws i) ∂matsLaw M n
      = (∫ Ws, ms (y Ws) ∂matsLaw M n) + c ^ 2 * ∫ Ws, ms (x Ws) ∂matsLaw M n := by
  have hz := mom_gMul q x hx
  have hr : ∀ i, (∫ Ws, (y Ws i + c * gMul q x Ws i) ^ 2 ∂matsLaw M n)
      = (∫ Ws, y Ws i ^ 2 ∂matsLaw M n) + c ^ 2 * ∫ Ws, ms (x Ws) ∂matsLaw M n := by
    intro i
    have e : ∀ Ws, (y Ws i + c * gMul q x Ws i) ^ 2 =
        y Ws i ^ 2 + 2 * c * (gMul q x Ws i * y Ws i) + c ^ 2 * gMul q x Ws i ^ 2 := fun Ws => by ring
    simp_rw [e]
    rw [integral_add (f := fun Ws => y Ws i ^ 2 + 2 * c * (gMul q x Ws i * y Ws i))
      (g := fun Ws => c ^ 2 * gMul q x Ws i ^ 2)
      ((mom_memLp (hy i)).integrable_sq.add ((mom_integrable ((hz i).mul (hy i))).const_mul (2 * c)))
      ((mom_memLp (hz i)).integrable_sq.const_mul (c ^ 2)),
      integral_add (mom_memLp (hy i)).integrable_sq ((mom_integrable ((hz i).mul (hy i))).const_mul (2 * c)),
      integral_const_mul, integral_const_mul,
      fresh_row_orth q hS x y hxd hyd hxm hym hx hy i,
      fresh_row_sq q hq hS x hxd hxm hx i]
    ring
  rw [integral_ms _ (fun i => (hy i).add ((hz i).const_mul c)), integral_ms y hy]
  simp_rw [hr]
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp

lemma fresh_mul_ms (hn : 0 < n) (q : Fin n → Fin n → Idx M n)
    {S : Set (Idx M n)} (hq : ∀ i, Function.Injective (q i)) (hS : ∀ i j, q i j ∉ S)
    (x : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det S (fun Ws => x Ws i)) (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) :
    ∫ Ws, ms (gMul q x Ws) ∂matsLaw M n = ∫ Ws, ms (x Ws) ∂matsLaw M n := by
  rw [integral_ms _ (mom_gMul q x hx)]
  simp_rw [fresh_row_sq q hq hS x hxd hxm hx]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (by exact_mod_cast hn.ne')

lemma gindex_injective (a : Fin M) (t : Bool) (i : Fin n) : Function.Injective (gindex a t i) := by
  cases t <;> intro j k h <;> simpa [gindex] using h

@[simp] lemma gindex_first (a : Fin M) (t : Bool) (i j : Fin n) : (gindex a t i j).1 = a := by
  cases t <;> rfl

/-- Either orientation of two independent Gaussian matrices has the same exact residual growth. -/
lemma gaussian_step_ms (hn : 0 < n) (a b : Fin M) (hab : a ≠ b) (ta tb : Bool)
    (x : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i) (hx : ∀ i, Mom fun Ws => x Ws i) (c : ℝ) :
    ∫ Ws, ms (fun i => x Ws i + c * gMul (gindex b tb) (gMul (gindex a ta) x) Ws i) ∂matsLaw M n
      = (1 + c ^ 2) * ∫ Ws, ms (x Ws) ∂matsLaw M n := by
  have hda : ∀ i, Det {p : Idx M n | p.1 ≠ a} (fun Ws => x Ws i) := fun i =>
    (hxd i).mono fun p hp => hp.1
  have hdb : ∀ i, Det {p : Idx M n | p.1 ≠ b} (fun Ws => x Ws i) := fun i =>
    (hxd i).mono fun p hp => hp.2
  have hdA : ∀ i, Det {p : Idx M n | p.1 ≠ b} (fun Ws => gMul (gindex a ta) x Ws i) := by
    intro i w w' hw
    apply Finset.sum_congr rfl
    intro j _
    have ew : w (gindex a ta i j) = w' (gindex a ta i j) := hw _ (by simpa using hab)
    have ex : x w j = x w' j := hdb j w w' hw
    simp only [ew, ex]
  rw [fresh_affine_ms hn (gindex b tb) (gindex_injective b tb) (by intro i j; simp)
    (gMul (gindex a ta) x) x hdA hdb (measurable_gMul _ x hxm) hxm (mom_gMul _ x hx) hx,
    fresh_mul_ms hn (gindex a ta) (gindex_injective a ta) (by intro i j; simp) x hda hxm hx]
  ring

lemma gMul_eq_mv (q : Fin n → Fin n → Idx M n) (x : (Idx M n → ℝ) → Fin n → ℝ)
    (Ws : Idx M n → ℝ) :
    gMul q x Ws = mv (fun i j => Ws (q i j) / Real.sqrt n) (x Ws) := by
  funext i
  apply Finset.sum_congr rfl
  intro j _
  ring

variable {L : ℕ}

lemma gauss_forward_step (hn : 0 < n) (c : ℝ) (u : Vec n) {l : ℕ} (hl : l < L) :
    (∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u (l + 1)) ∂matsLaw (2 * L) n)
      = (1 + c ^ 2) * ∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u l) ∂matsLaw (2 * L) n := by
  have hdet : ∀ i, Det {p : Idx (2 * L) n |
      p.1 ≠ (⟨2 * l, by omega⟩ : Fin (2 * L)) ∧ p.1 ≠ (⟨2 * l + 1, by omega⟩ : Fin (2 * L))}
      (fun Ws => netX c (gaussA Ws) (gaussB Ws) u l i) := by
    intro i w w' hw
    exact gauss_input_det c u l i w w' fun p hp => hw p ⟨by simpa [Fin.ext_iff] using hp.1,
      by simpa [Fin.ext_iff] using hp.2⟩
  have hg := gaussian_step_ms hn (⟨2 * l, by omega⟩ : Fin (2 * L)) ⟨2 * l + 1, by omega⟩
    (by intro h; have hh := congrArg Fin.val h; change 2 * l = 2 * l + 1 at hh; omega) false false
    (fun Ws => netX c (gaussA Ws) (gaussB Ws) u l) hdet
    (measurable_netX c gaussA gaussB u measurable_gaussA measurable_gaussB l)
    (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB l) c
  have hA : ∀ Ws : Idx (2 * L) n → ℝ,
      (fun i j => Ws (gindex (⟨2 * l, by omega⟩ : Fin (2 * L)) false i j) / Real.sqrt n) = gaussA Ws l := by
    intro Ws
    ext i j
    simp only [gindex, Bool.false_eq_true, ↓reduceIte, gaussA, DepthRay.wOf_apply' (by omega : 2 * l < 2 * L)]
  have hB : ∀ Ws : Idx (2 * L) n → ℝ,
      (fun i j => Ws (gindex (⟨2 * l + 1, by omega⟩ : Fin (2 * L)) false i j) / Real.sqrt n) = gaussB Ws l := by
    intro Ws
    ext i j
    simp only [gindex, Bool.false_eq_true, ↓reduceIte, gaussB, DepthRay.wOf_apply' (by omega : 2 * l + 1 < 2 * L)]
  simp_rw [gMul_eq_mv, hA, hB] at hg
  exact hg

/-- The exact Gaussian forward energy, at every finite positive width and every available depth. -/
theorem gauss_forward_ms (hn : 0 < n) (c : ℝ) (u : Vec n) :
    ∀ l, l ≤ L → (∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u l) ∂matsLaw (2 * L) n)
      = (1 + c ^ 2) ^ l * ms u
  | 0, _ => by simp [netX, stack]
  | l + 1, hl => by
    rw [gauss_forward_step hn c u (by omega), gauss_forward_ms hn c u l (by omega), pow_succ]
    ring

lemma gauss_backward_step (hn : 0 < n) (c : ℝ) (v : Vec n) {k : ℕ} (hk : k < L) :
    (∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v (k + 1)) ∂matsLaw (2 * L) n)
      = (1 + c ^ 2) * ∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v k) ∂matsLaw (2 * L) n := by
  let l := L - (k + 1)
  have hl : l < L := by dsimp [l]; omega
  have hdet : ∀ i, Det {p : Idx (2 * L) n |
      p.1 ≠ (⟨2 * l + 1, by omega⟩ : Fin (2 * L)) ∧ p.1 ≠ (⟨2 * l, by omega⟩ : Fin (2 * L))}
      (fun Ws => netD c L (gaussA Ws) (gaussB Ws) v k i) := by
    intro i
    apply (gauss_backward_future_det c v hk.le i).mono
    intro p hp
    change 2 * (L - k) ≤ (p.1 : ℕ) at hp
    constructor
    · intro he
      have hh := congrArg Fin.val he
      change (p.1 : ℕ) = 2 * l + 1 at hh
      dsimp [l] at hh
      omega
    · intro he
      have hh := congrArg Fin.val he
      change (p.1 : ℕ) = 2 * l at hh
      dsimp [l] at hh
      omega
  have hg := gaussian_step_ms hn (⟨2 * l + 1, by omega⟩ : Fin (2 * L)) ⟨2 * l, by omega⟩
    (by intro h; have hh := congrArg Fin.val h; change 2 * l + 1 = 2 * l at hh; omega) true true
    (fun Ws => netD c L (gaussA Ws) (gaussB Ws) v k) hdet
    (measurable_netD c gaussA gaussB v measurable_gaussA measurable_gaussB k)
    (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB k) c
  have hA : ∀ Ws : Idx (2 * L) n → ℝ,
      (fun i j => Ws (gindex (⟨2 * l, by omega⟩ : Fin (2 * L)) true i j) / Real.sqrt n) = trans (gaussA Ws l) := by
    intro Ws
    ext i j
    simp only [gindex, ↓reduceIte, trans, gaussA, DepthRay.wOf_apply' (by omega : 2 * l < 2 * L)]
  have hB : ∀ Ws : Idx (2 * L) n → ℝ,
      (fun i j => Ws (gindex (⟨2 * l + 1, by omega⟩ : Fin (2 * L)) true i j) / Real.sqrt n) = trans (gaussB Ws l) := by
    intro Ws
    ext i j
    simp only [gindex, ↓reduceIte, trans, gaussB, DepthRay.wOf_apply' (by omega : 2 * l + 1 < 2 * L)]
  simp_rw [gMul_eq_mv, hA, hB] at hg
  exact hg

/-- The loss-free adjoint has the same exact growth as the initial forward signal. -/
theorem gauss_backward_ms (hn : 0 < n) (c : ℝ) (v : Vec n) :
    ∀ k, k ≤ L → (∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v k) ∂matsLaw (2 * L) n)
      = (1 + c ^ 2) ^ k * ms v
  | 0, _ => by simp [netD, stack]
  | k + 1, hk => by
    rw [gauss_backward_step hn c v (by omega), gauss_backward_ms hn c v k (by omega), pow_succ]
    ring

/-- The local product coefficient has an exact, untruncated Gaussian second moment. -/
theorem gauss_corr_sq (hn : 0 < n) (c : ℝ) (u v : Vec n) {l : ℕ} (hl : l < L) :
    (∫ Ws, corr (gaussA Ws l) (gaussB Ws l) (netX c (gaussA Ws) (gaussB Ws) u l)
      (downstream c L (gaussA Ws) (gaussB Ws) v l) ^ 2 ∂matsLaw (2 * L) n)
      = ms u * ms v * (1 + c ^ 2) ^ (L - 1) / n := by
  let a : Fin (2 * L) := ⟨2 * l, by omega⟩
  let b : Fin (2 * L) := ⟨2 * l + 1, by omega⟩
  let x := fun Ws : Idx (2 * L) n → ℝ => netX c (gaussA Ws) (gaussB Ws) u l
  let d := fun Ws : Idx (2 * L) n → ℝ => downstream c L (gaussA Ws) (gaussB Ws) v l
  have hab : a ≠ b := by intro h; have hh := congrArg Fin.val h; simp [a, b] at hh
  have hxd : ∀ i, Det {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i) := by
    intro i w w' hw
    exact gauss_input_det c u l i w w' fun p hp => hw p
      ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have hdd : ∀ i, Det {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i) := by
    intro i w w' hw
    exact gauss_downstream_det c v hl i w w' fun p hp => hw p
      ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have hm := gCorr_moment_of_memLp hn a b hab x d hxd hdd
    (measurable_netX c gaussA gaussB u measurable_gaussA measurable_gaussB l)
    (measurable_netD c gaussA gaussB v measurable_gaussA measurable_gaussB (L - (l + 1)))
    (fun i j => mom_memLp ((mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (l + 1)) i).mul
      (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB l j)))
  simp_rw [gauss_corr_eq hn hl]
  rw [hm.2, integral_gauss_ms_mul c u v hl, gauss_forward_ms hn c u l hl.le,
    show (∫ Ws, ms (downstream c L (gaussA Ws) (gaussB Ws) v l) ∂matsLaw (2 * L) n)
      = (1 + c ^ 2) ^ (L - (l + 1)) * ms v from gauss_backward_ms hn c v _ (Nat.sub_le _ _)]
  have he : l + (L - (l + 1)) = L - 1 := by omega
  rw [show (1 + c ^ 2) ^ l * ms u * ((1 + c ^ 2) ^ (L - (l + 1)) * ms v)
      = ms u * ms v * ((1 + c ^ 2) ^ l * (1 + c ^ 2) ^ (L - (l + 1))) by ring,
    ← pow_add, he]

lemma energy_growth_bounds {c c0 : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2) {k : ℕ} (hk : k ≤ L) :
    1 ≤ (1 + c ^ 2) ^ k ∧ (1 + c ^ 2) ^ k ≤ Real.exp (c0 ^ 2) := by
  refine ⟨one_le_pow₀ (by nlinarith [sq_nonneg c]), ?_⟩
  calc (1 + c ^ 2) ^ k ≤ Real.exp (c ^ 2) ^ k :=
      pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (c ^ 2)]) k
    _ = Real.exp (k * c ^ 2) := by rw [← Real.exp_nat_mul]
    _ ≤ Real.exp (c0 ^ 2) := Real.exp_le_exp.mpr (by
      have hkr : (k : ℝ) ≤ L := by exact_mod_cast hk
      nlinarith [mul_le_mul_of_nonneg_left hkr (sq_nonneg c)])

/-- At every width, forward and backward energies stay within fixed nonzero multiples of their data energies. -/
theorem gauss_init_stable (hn : 0 < n) {c c0 : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2)
    (u v : Vec n) {k : ℕ} (hk : k ≤ L) :
    (ms u ≤ ∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u k) ∂matsLaw (2 * L) n) ∧
    (∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u k) ∂matsLaw (2 * L) n) ≤ Real.exp (c0 ^ 2) * ms u ∧
    (ms v ≤ ∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v k) ∂matsLaw (2 * L) n) ∧
    (∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v k) ∂matsLaw (2 * L) n) ≤ Real.exp (c0 ^ 2) * ms v := by
  rw [gauss_forward_ms hn c u k hk, gauss_backward_ms hn c v k hk]
  have hu : 0 ≤ ms u := by unfold ms; positivity
  have hv : 0 ≤ ms v := by unfold ms; positivity
  have hb := energy_growth_bounds hc hk
  exact ⟨by nlinarith [mul_le_mul_of_nonneg_right hb.1 hu], mul_le_mul_of_nonneg_right hb.2 hu,
    by nlinarith [mul_le_mul_of_nonneg_right hb.1 hv], mul_le_mul_of_nonneg_right hb.2 hv⟩

lemma depth_ray_budget (c0 α : ℝ) (hα : 1 / 2 ≤ α) (hL : 0 < L) :
    (c0 * (L : ℝ) ^ (-α)) ^ 2 * L ≤ c0 ^ 2 := by
  have hLr : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have he : ((L : ℝ) ^ (-α)) ^ 2 * L = (L : ℝ) ^ (1 - 2 * α) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity), ← Real.rpow_add_one (by positivity)]
    ring_nf
  have hb : (L : ℝ) ^ (1 - 2 * α) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hLr (by linarith)
  calc (c0 * (L : ℝ) ^ (-α)) ^ 2 * L = c0 ^ 2 * (((L : ℝ) ^ (-α)) ^ 2 * L) := by ring
    _ ≤ c0 ^ 2 * 1 := by rw [he]; exact mul_le_mul_of_nonneg_left hb (sq_nonneg c0)
    _ = c0 ^ 2 := mul_one _

/-- The engine's entire α ≥ 1/2 initialization range has depth-uniform forward and backward second moments. -/
theorem gauss_init_stable_ray (hn : 0 < n) (hL : 0 < L) (c0 α : ℝ) (hα : 1 / 2 ≤ α)
    (u v : Vec n) {k : ℕ} (hk : k ≤ L) :
    let c := c0 * (L : ℝ) ^ (-α)
    (ms u ≤ ∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u k) ∂matsLaw (2 * L) n) ∧
    (∫ Ws, ms (netX c (gaussA Ws) (gaussB Ws) u k) ∂matsLaw (2 * L) n) ≤ Real.exp (c0 ^ 2) * ms u ∧
    (ms v ≤ ∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v k) ∂matsLaw (2 * L) n) ∧
    (∫ Ws, ms (netD c L (gaussA Ws) (gaussB Ws) v k) ∂matsLaw (2 * L) n) ≤ Real.exp (c0 ^ 2) * ms v :=
  gauss_init_stable hn (depth_ray_budget c0 α hα hL) u v hk

/-- The local contraction vanishes with width even for α = 1; no truncation or assumed rate is involved. -/
theorem gauss_corr_sq_le (hn : 0 < n) {c c0 : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2)
    (u v : Vec n) {l : ℕ} (hl : l < L) :
    (∫ Ws, corr (gaussA Ws l) (gaussB Ws l) (netX c (gaussA Ws) (gaussB Ws) u l)
      (downstream c L (gaussA Ws) (gaussB Ws) v l) ^ 2 ∂matsLaw (2 * L) n)
      ≤ ms u * ms v * Real.exp (c0 ^ 2) / n := by
  rw [gauss_corr_sq hn c u v hl]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  exact mul_le_mul_of_nonneg_left (energy_growth_bounds hc (Nat.sub_le L 1)).2
    (mul_nonneg (by unfold ms; positivity) (by unfold ms; positivity))

theorem gauss_corr_memLp (c : ℝ) (u v : Vec n) (l : ℕ) :
    MemLp (fun Ws => corr (gaussA Ws l) (gaussB Ws l) (netX c (gaussA Ws) (gaussB Ws) u l)
      (downstream c L (gaussA Ws) (gaussB Ws) v l)) 2 (matsLaw (2 * L) n) :=
  mom_memLp (mom_corr (fun Ws => gaussA Ws l) (fun Ws => gaussB Ws l)
    (fun Ws => netX c (gaussA Ws) (gaussB Ws) u l)
    (fun Ws => downstream c L (gaussA Ws) (gaussB Ws) v l) (mom_gaussA l) (mom_gaussB l)
    (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB l)
    (mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (l + 1))))

theorem gauss_corr_abs_le (hn : 0 < n) {c c0 : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2)
    (u v : Vec n) {l : ℕ} (hl : l < L) :
    (∫ Ws, |corr (gaussA Ws l) (gaussB Ws l) (netX c (gaussA Ws) (gaussB Ws) u l)
      (downstream c L (gaussA Ws) (gaussB Ws) v l)| ∂matsLaw (2 * L) n)
      ≤ Real.sqrt (ms u * ms v * Real.exp (c0 ^ 2) / n) :=
  (integral_abs_le_sqrt_sq (gauss_corr_memLp c u v l)).trans
    (Real.sqrt_le_sqrt (gauss_corr_sq_le hn hc u v hl))

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gauss_forward_ms
#print axioms TensorEngine.BlockDepthTwo.gauss_backward_ms
#print axioms TensorEngine.BlockDepthTwo.gauss_corr_sq
#print axioms TensorEngine.BlockDepthTwo.gauss_init_stable_ray
#print axioms TensorEngine.BlockDepthTwo.gauss_corr_sq_le
#print axioms TensorEngine.BlockDepthTwo.gauss_corr_abs_le
