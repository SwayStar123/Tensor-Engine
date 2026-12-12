import TensorEngine.Proofs.VardimRate.BorelTails.LinearTest
import TensorEngine.Proofs.VardimRate.BorelTails.Prefix
import TensorEngine.Proofs.Programs.Measurable.PolyClass

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {k : ℕ} {d : ℕ → ℝ} {a b B : ℝ} {f g : (Fin k → ℝ) → ℝ}

lemma WeightedTest.mono (hf : WeightedTest d a k f) (h : a ≤ b) : WeightedTest d b k f := by
  obtain ⟨L,hL,hf⟩ := hf
  exact ⟨L,hL,fun r hr u hu => (hf r hr u hu).trans
    (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hr h) hL.le)⟩

lemma WeightedTest.mul (hf : WeightedTest d a k f) (hg : WeightedTest d b k g) (h : a+b ≤ B) :
    WeightedTest d B k (fun u => f u * g u) := by
  obtain ⟨K,hK,hf⟩ := hf
  obtain ⟨L,hL,hg⟩ := hg
  refine WeightedTest.mono ⟨K*L,by positivity,fun r hr u hu => ?_⟩ h
  rw [abs_mul,Real.rpow_add (zero_lt_one.trans_le hr),mul_mul_mul_comm K L]
  exact mul_le_mul (hf r hr u hu) (hg r hr u hu) (abs_nonneg _) (by positivity)

lemma WeightedTest.poly (hf : WeightedTest d B k f) (hd : ∀ j, 1 ≤ d j) :
    PolyBounded f := by
  obtain ⟨L,hL,hf⟩ := hf
  obtain ⟨n,hn⟩ := exists_nat_ge B
  refine ⟨L,n,fun u => ?_⟩
  have hr := le_add_of_nonneg_right (a := (1:ℝ)) (norm_nonneg u)
  rw [← Real.rpow_natCast]
  refine le_trans (hf _ hr u ?_) (mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_exponent_le hr hn) hL.le)
  intro j
  refine le_trans ?_ (Real.rpow_le_rpow_of_exponent_le hr (hd j))
  rw [Real.rpow_one]
  simpa only [Real.norm_eq_abs] using (norm_le_pi_norm u j).trans (le_add_of_nonneg_left zero_le_one)

lemma WeightedTest.scale (hf : WeightedTest d B k f) (hd : ∀ j, 1 ≤ d j) (K : ℝ) :
    ∃ L > (0:ℝ), ∀ r ≥ (1:ℝ), ∀ u, (∀ j : Fin k, |u j| ≤ K * r^d j) →
      |f u| ≤ L * r^B := by
  obtain ⟨L,hL,hf⟩ := hf
  let c := max K 1
  have hc : 1 ≤ c := le_max_right _ _
  have hc₀ := zero_lt_one.trans_le hc
  refine ⟨L*c^B,by positivity,fun r hr u hu => ?_⟩
  rw [mul_assoc, ← Real.mul_rpow hc₀.le (zero_le_one.trans hr)]
  refine hf _ (one_le_mul_of_one_le_of_one_le hc hr) u fun j => (hu j).trans ?_
  rw [Real.mul_rpow hc₀.le (zero_le_one.trans hr)]
  exact mul_le_mul_of_nonneg_right ((le_max_left K 1).trans
    (by simpa only [Real.rpow_one] using Real.rpow_le_rpow_of_exponent_le hc (hd j)))
    (Real.rpow_nonneg (zero_le_one.trans hr) _)

lemma weighted_of_growth {q r₀ : ℝ} (hf : Growth q f) (hq : 0 ≤ q) (hr₀ : 0 ≤ r₀)
    (g : (Fin k → ℝ) → Fin k → ℝ)
    (hg : ∀ r ≥ (1:ℝ), ∀ u, (∀ j : Fin k, |u j| ≤ r ^ d j) → ‖g u‖ ≤ r^r₀) :
    WeightedTest d (q*r₀) k (fun u => f (g u)) := by
  obtain ⟨A,hA,hf⟩ := hf
  refine ⟨A*2^q,by positivity,fun r hr u hu => (hf _).trans ?_⟩
  rw [mul_assoc, mul_comm q r₀, Real.rpow_mul (zero_le_one.trans hr),
    ← Real.mul_rpow (by norm_num) (Real.rpow_nonneg (zero_le_one.trans hr) _)]
  exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity)
    (by linarith [hg r hr u hu, Real.one_le_rpow hr hr₀]) hq) hA.le

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool}
  {φ : (j : ℕ) → (Fin j → ℝ) → ℝ} {σ : ℕ → ℝ}

lemma weighted_input (σ : ℕ → ℝ) {j : ℕ} (hj : j ≤ k) (hf : WeightedTest d a j (φ j)) :
    WeightedTest d a k (inp σ φ k j) := by
  obtain ⟨L,hL,hf⟩ := hf
  refine ⟨(|σ j|+1)*L,by positivity,fun r hr u hu => ?_⟩
  rw [inp, dite_eq_left hj, abs_mul, mul_assoc]
  refine mul_le_mul (le_add_of_nonneg_right zero_le_one) ?_ (abs_nonneg _) (by positivity)
  exact hf _ hr _ fun i => hu (Fin.castLE hj i)

lemma weighted_coordinate {j : ℕ} (hj : j < k) : WeightedTest d (d j) k (fun u => eg u j) := by
  refine ⟨1,one_pos,fun _ _ _ hu => ?_⟩
  dsimp only
  rw [eg, dite_eq_left hj, one_mul]
  exact hu ⟨j,hj⟩

lemma weighted_zero {f : (Fin (k+1) → ℝ) → ℝ} (hf : WeightedTest d B (k+1) f)
    (hd : ∀ j, 1 ≤ d j) (ν : Measure (Fin k → ℝ))
    (hs : ∀ j < k, cls mat tr j = cls mat tr k → d j ≤ d k) :
    WeightedTest d B k (fun u => f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) ν u)) := by
  let S := retained mat tr σ φ ν (cls mat tr k)
  let c := cStar mat tr σ φ ν
  let K := 1 + ∑ j ∈ S, |c j|
  have hK : 1 ≤ K := le_add_of_nonneg_right (sum_nonneg fun _ _ => abs_nonneg _)
  obtain ⟨L,hL,hf⟩ := hf.scale hd K
  refine ⟨L,hL,fun r hr u hu => hf r hr _ ?_⟩
  intro i
  induction i using Fin.lastCases with
  | cast j =>
    rw [zeroRow, Fin.snoc_castSucc]
    exact (hu j).trans (le_mul_of_one_le_left (Real.rpow_nonneg (zero_le_one.trans hr) _) hK)
  | last =>
    rw [zeroRow, Fin.snoc_last, Fin.val_last]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have hle : (∑ j ∈ S, |c j|) ≤ K := le_add_of_nonneg_left zero_le_one
    refine le_trans ?_ (mul_le_mul_of_nonneg_right hle (Real.rpow_nonneg (zero_le_one.trans hr) _))
    rw [sum_mul]
    refine sum_le_sum fun j hj => ?_
    obtain ⟨hj', he, _⟩ := mem_retained_iff.1 hj
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (by
        rw [eg, dite_eq_left hj']
        exact (hu ⟨j,hj'⟩).trans (Real.rpow_le_rpow_of_exponent_le hr (hs j hj' he))) (abs_nonneg _)

end TensorEngine.Programs.Measurable
