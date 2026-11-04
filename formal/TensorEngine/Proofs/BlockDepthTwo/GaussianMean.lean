/- Centering and weighted Gaussian energy identities for fresh depth-two blocks. -/
import TensorEngine.Proofs.BlockDepthTwo.Init

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (Idx matsLaw stdG mv)
open Programs.Stab (ms)
open DepthRay
open DepthRay.DriftHalf (Mom)

variable {M n : ℕ}

/-- A fresh two-matrix contraction has zero mean, also for random causal surrounding signals. -/
theorem gCorr_mean (a b : Fin M) (hab : a ≠ b)
    (x d : (Idx M n → ℝ) → Vec n)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    (hprod : ∀ i k, MemLp (fun Ws => d Ws i * x Ws k) 2 (matsLaw M n)) :
    ∫ Ws, gCorr a b Ws (x Ws) (d Ws) ∂matsLaw M n = 0 := by
  let S : Set (Idx M n) := {p | p.1 ≠ a ∧ p.1 ≠ b}
  let h : Fin n → Fin n → (Idx M n → ℝ) → ℝ :=
    fun i k Ws => d Ws i * x Ws k / (n : ℝ) ^ 2
  have hm : ∀ i k, Measurable (h i k) := fun i k => ((hdm i).mul (hxm k)).div_const _
  have hdet : ∀ i k, Det S (h i k) := fun i k w w' hw => by
    simp only [h, hdd i w w' hw, hxd k w w' hw]
  have hl : ∀ i k, MemLp (h i k) 2 (stdG (Idx M n)) := by
    intro i k
    simpa only [h, div_eq_mul_inv, Programs.stdG_idx] using (hprod i k).mul_const ((n : ℝ) ^ 2)⁻¹
  let H : Fin n × Fin n → (Idx M n → ℝ) → ℝ :=
    fun p Ws => ∑ k, Ws (a, p.2, k) * h p.1 k Ws
  have Hm : ∀ p, Measurable (H p) := fun p =>
    Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul (hm p.1 k)
  have Hl : ∀ p, MemLp (H p) 2 (stdG (Idx M n)) := fun p =>
    block_memLp (S := S) (q := fun k => (a, p.2, k)) (by intro k; simp [S])
      (hdet p.1) (hm p.1) (hl p.1)
  have Hd : ∀ p, Det {q : Idx M n | q.1 ≠ b} (H p) := by
    intro p w w' hw
    apply Finset.sum_congr rfl
    intro k _
    rw [hw (a, p.2, k) hab, hdet p.1 k w w' (fun q hq => hw q hq.2)]
  have he := block_orth (S := {q : Idx M n | q.1 ≠ b})
    (q := fun p : Fin n × Fin n => (b, p.1, p.2))
    (by intro p; simp) Hd Hm Hl (G := fun _ => 1)
    (fun _ _ _ => rfl) measurable_const (memLp_const 1)
  simpa only [mul_one, H, h, gCorr, Programs.stdG_idx] using he

lemma gCorr_smul_right (a b : Fin M) (Ws : Idx M n → ℝ) (x d : Vec n) (f : ℝ) :
    gCorr a b Ws x (fun i => f * d i) = f * gCorr a b Ws x d := by
  simp only [gCorr, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro p _
  exact Finset.sum_congr rfl fun k _ => by ring

/-- Causal reweighting preserves centering; the weight need not be independent of either signal. -/
theorem gCorr_weighted_mean (a b : Fin M) (hab : a ≠ b)
    (x d : (Idx M n → ℝ) → Vec n) (f : (Idx M n → ℝ) → ℝ)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hfd : Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} f)
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i) (hfm : Measurable f)
    (hprod : ∀ i k, MemLp (fun Ws => (f Ws * d Ws i) * x Ws k) 2 (matsLaw M n)) :
    ∫ Ws, f Ws * gCorr a b Ws (x Ws) (d Ws) ∂matsLaw M n = 0 := by
  simp_rw [← gCorr_smul_right]
  exact gCorr_mean a b hab x (fun Ws i => f Ws * d Ws i) hxd
    (fun i w w' hw => congrArg₂ (· * ·) (hfd w w' hw) (hdd i w w' hw))
    hxm (fun i => hfm.mul (hdm i)) hprod

lemma det_ms {S : Set (Idx M n)} (x : (Idx M n → ℝ) → Vec n)
    (hx : ∀ i, Det S (fun Ws => x Ws i)) : Det S (fun Ws => ms (x Ws)) := by
  intro w w' hw
  exact congrArg ms (funext fun i => hx i w w' hw)

lemma measurable_ms_field (x : (Idx M n → ℝ) → Vec n)
    (hx : ∀ i, Measurable fun Ws => x Ws i) : Measurable (fun Ws => ms (x Ws)) := by
  unfold ms
  exact (Finset.measurable_sum _ fun i _ => (hx i).pow_const 2).div_const _

lemma gMul_mul (q : Fin n → Fin n → Idx M n)
    (x : (Idx M n → ℝ) → Vec n) (f : (Idx M n → ℝ) → ℝ) (Ws : Idx M n → ℝ) :
    gMul q (fun w j => x w j * f w) Ws = fun i => gMul q x Ws i * f Ws := by
  funext i
  simp only [gMul, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- A fresh Gaussian matrix preserves energy after weighting by a causal vector's energy. -/
theorem fresh_ms_mul (hn : 0 < n) (q : Fin n → Fin n → Idx M n)
    {S : Set (Idx M n)} (hq : ∀ i, Function.Injective (q i)) (hS : ∀ i j, q i j ∉ S)
    (x y : (Idx M n → ℝ) → Vec n)
    (hxd : ∀ i, Det S (fun Ws => x Ws i)) (hyd : ∀ i, Det S (fun Ws => y Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i) (hym : ∀ i, Measurable fun Ws => y Ws i)
    (hx : ∀ i, Mom fun Ws => x Ws i) (hy : ∀ i, Mom fun Ws => y Ws i) :
    (∫ Ws, ms (gMul q x Ws) * ms (y Ws) ∂matsLaw M n)
      = ∫ Ws, ms (x Ws) * ms (y Ws) ∂matsLaw M n := by
  have hs (z : (Idx M n → ℝ) → Vec n) (hz : ∀ i, Mom fun Ws => z Ws i) :
      (∫ Ws, ms (z Ws) * ms (y Ws) ∂matsLaw M n) =
        (∑ i, ∫ Ws, ms (fun j => z Ws j * y Ws i) ∂matsLaw M n) / n := by
    have he : ∀ Ws, ms (z Ws) * ms (y Ws) =
        (∑ i, ms (fun j => z Ws j * y Ws i)) / n := by
      intro Ws
      simp only [ms, mul_pow, ← Finset.sum_mul, ← Finset.sum_div]
      rw [← Finset.mul_sum]
      ring
    simp_rw [he]
    rw [integral_div, integral_finsetSum _ fun i _ =>
      mom_integrable (mom_ms _ fun j => (hz j).mul (hy i))]
  rw [hs _ (mom_gMul q x hx), hs x hx]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  have h := fresh_mul_ms hn q hq hS (fun Ws j => x Ws j * y Ws i)
    (fun j w w' hw => congrArg₂ (· * ·) (hxd j w w' hw) (hyd i w w' hw))
    (fun j => (hxm j).mul (hym i)) (fun j => (hx j).mul (hy i))
  simpa only [gMul_mul] using h

variable {L : ℕ}

/-- The initialized executed linear stack has exactly zero local contraction mean at every width. -/
theorem gauss_corr_mean (hn : 0 < n) (c : ℝ) (u v : Vec n) {l : ℕ} (hl : l < L) :
    (∫ Ws, corr (gaussA Ws l) (gaussB Ws l) (netX c (gaussA Ws) (gaussB Ws) u l)
      (downstream c L (gaussA Ws) (gaussB Ws) v l) ∂matsLaw (2 * L) n) = 0 := by
  simp_rw [gauss_corr_eq hn hl]
  apply gCorr_mean
  · intro he
    have hh := congrArg Fin.val he
    change 2 * l = 2 * l + 1 at hh
    omega
  · intro i w w' hw
    exact gauss_input_det c u l i w w' fun p hp => hw p
      ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  · intro i w w' hw
    exact gauss_downstream_det c v hl i w w' fun p hp => hw p
      ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  · exact measurable_netX c gaussA gaussB u measurable_gaussA measurable_gaussB l
  · exact measurable_netD c gaussA gaussB v measurable_gaussA measurable_gaussB (L - (l + 1))
  · intro i k
    exact mom_memLp ((mom_netD c gaussA gaussB v mom_gaussA mom_gaussB (L - (l + 1)) i).mul
      (mom_netX c gaussA gaussB u mom_gaussA mom_gaussB l k))

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gauss_corr_mean
#print axioms TensorEngine.BlockDepthTwo.fresh_ms_mul
