/- NETSOR⊤+ without rank stability: with jointly pseudo-Lipschitz φ, ψ and bounded moments of every order of an
   array, the empirical moments m_b and the input mean squares ms(x̃^K) are bounded in probability (the polynomial
   growth of a pseudo-Lipschitz function against the moments of the rows). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.StableDegree.Moments.Alg

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open Limits (PseudoLipschitz)

lemma norm_append_le {a : ℕ} (m u : Fin a → ℝ) : ‖(Fin.append m u : Fin (a + a) → ℝ)‖ ≤ ‖m‖ + ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i
  · simp only [Fin.append_left]
    exact (norm_le_pi_norm m b).trans (le_add_of_nonneg_right (norm_nonneg _))
  · simp only [Fin.append_right]
    exact (norm_le_pi_norm u c).trans (le_add_of_nonneg_left (norm_nonneg _))

lemma norm_castLE_le {a c : ℕ} (h : a ≤ c) (v : Fin c → ℝ) : ‖fun d : Fin a => v (Fin.castLE h d)‖ ≤ ‖v‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun _ => norm_le_pi_norm v _

lemma one_add_pow_le {y : ℝ} (hy : 0 ≤ y) (N : ℕ) : (1 + y) ^ N ≤ 2 ^ N * (1 + y ^ N) := by
  by_cases h : y ≤ 1
  · exact (pow_le_pow_left₀ (by linarith) (by linarith) N).trans
      (le_mul_of_one_le_right (by positivity) (by linarith [pow_nonneg hy N]))
  · push Not at h
    calc (1 + y) ^ N ≤ (2 * y) ^ N := pow_le_pow_left₀ (by linarith) (by linarith) N
      _ = 2 ^ N * y ^ N := mul_pow _ _ _
      _ ≤ 2 ^ N * (1 + y ^ N) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)

variable {M : ℕ}

/-- An r-th power average of a jointly pseudo-Lipschitz function of (moments, row prefix) is bounded in probability
    when the moments are and the rows have bounded moments of every order. -/
lemma tight_avg_pl {a c : ℕ} (hac : a ≤ c) {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz
      (fun v : Fin (a + a) → ℝ => f (fun b => v (Fin.castAdd a b)) (fun d => v (Fin.natAdd a d))) L p)
    {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin c → ℝ} (hG : MomBdd G)
    {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} (hm : ∀ b, Stab.BddInProb fun n Ws => |m n Ws b|) (r : ℕ) :
    Stab.BddInProb fun n Ws => (∑ i, |f (m n Ws) (fun d => G n Ws i (Fin.castLE hac d))| ^ r) / n := by
  obtain ⟨L, p, hL⟩ := hf
  set F : (Fin (a + a) → ℝ) → ℝ := fun v => f (fun b => v (Fin.castAdd a b)) (fun d => v (Fin.natAdd a d)) with hF
  set C : ℝ := |F 0| + |L| with hC
  set N : ℕ := (p + 1) * r with hN
  have hC0 : 0 ≤ C := by positivity
  have row : ∀ (mm : Fin a → ℝ) (v : Fin c → ℝ),
      |f mm (fun d => v (Fin.castLE hac d))| ^ r ≤ C ^ r * 2 ^ N * ((1 + ‖mm‖) ^ N * (1 + ‖v‖ ^ N)) := by
    intro mm v
    set u : Fin a → ℝ := fun d => v (Fin.castLE hac d) with hu
    have h1 := hL.growth (Fin.append mm u)
    have e : F (Fin.append mm u) = f mm u := by simp only [hF, Fin.append_left, Fin.append_right]
    rw [e] at h1
    have hnorm : 1 + ‖(Fin.append mm u : Fin (a + a) → ℝ)‖ ≤ (1 + ‖mm‖) * (1 + ‖v‖) := by
      nlinarith [norm_append_le mm u, norm_castLE_le hac v, norm_nonneg mm, norm_nonneg v]
    calc |f mm u| ^ r ≤ (C * (1 + ‖(Fin.append mm u : Fin (a + a) → ℝ)‖) ^ (p + 1)) ^ r :=
          pow_le_pow_left₀ (abs_nonneg _) h1 r
      _ = C ^ r * (1 + ‖(Fin.append mm u : Fin (a + a) → ℝ)‖) ^ N := by
          rw [mul_pow, ← pow_mul]
      _ ≤ C ^ r * ((1 + ‖mm‖) * (1 + ‖v‖)) ^ N :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hnorm N) (by positivity)
      _ = C ^ r * ((1 + ‖mm‖) ^ N * (1 + ‖v‖) ^ N) := by rw [mul_pow]
      _ ≤ C ^ r * ((1 + ‖mm‖) ^ N * (2 ^ N * (1 + ‖v‖ ^ N))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (one_add_pow_le (norm_nonneg v) N)
            (by positivity)) (by positivity)
      _ = C ^ r * 2 ^ N * ((1 + ‖mm‖) ^ N * (1 + ‖v‖ ^ N)) := by ring
  have hmT : Stab.BddInProb fun n Ws => (1 + ‖m n Ws‖) ^ N := by
    refine (((tight_const (1 : ℝ)).add (Tight.sum univ fun b _ => hm b)).pow
      (fun n Ws => add_nonneg zero_le_one (sum_nonneg fun b _ => abs_nonneg _)) N).mono
      (Eventually.of_forall fun n Ws => pow_le_pow_left₀ (by positivity) ?_ N)
    have := Stab.norm_pow_le_sum (m n Ws) (m := 1) one_ne_zero
    simp only [pow_one] at this
    linarith
  have hmom : Stab.BddInProb fun n Ws => 1 + (∑ i, ‖G n Ws i‖ ^ N) / n := (tight_const 1).add (hG N)
  refine (((hmT.mul hmom fun n Ws => by positivity).const_mul (a := C ^ r * 2 ^ N) (by positivity))).mono
    (Eventually.of_forall fun n Ws => ?_)
  have hB : 0 ≤ C ^ r * 2 ^ N * (1 + ‖m n Ws‖) ^ N := by positivity
  calc (∑ i, |f (m n Ws) (fun d => G n Ws i (Fin.castLE hac d))| ^ r) / n
      ≤ (∑ i, C ^ r * 2 ^ N * (1 + ‖m n Ws‖) ^ N * (1 + ‖G n Ws i‖ ^ N)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => (row _ _).trans (le_of_eq (by ring))) (Nat.cast_nonneg n)
    _ = C ^ r * 2 ^ N * (1 + ‖m n Ws‖) ^ N * ((n : ℝ) / n + (∑ i, ‖G n Ws i‖ ^ N) / n) := by
        rw [← mul_sum, sum_add_distrib, mul_div_assoc, add_div]
        simp
    _ ≤ C ^ r * 2 ^ N * (1 + ‖m n Ws‖) ^ N * (1 + (∑ i, ‖G n Ws i‖ ^ N) / n) := by
        gcongr
        exact div_self_le_one _
    _ = C ^ r * 2 ^ N * ((1 + ‖m n Ws‖) ^ N * (1 + (∑ i, ‖G n Ws i‖ ^ N) / n)) := by ring

variable {σ : ℕ → ℝ} {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- With bounded moments of every order of a stage-K array, its empirical moments m_b (b ≤ K) are bounded in
    probability. -/
lemma tight_momF (hψ : GenX.JointPL ψ) {K : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ}
    (hG : MomBdd G) : ∀ b ≤ K, Stab.BddInProb fun n Ws => |GenX.momF ψ (G n Ws) b| := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  have hm : ∀ c : Fin b, Stab.BddInProb fun n Ws => |GenX.momF ψ (G n Ws) c| :=
    fun c => ih c c.isLt (c.isLt.le.trans hb)
  refine (tight_avg_pl hb (hψ b) hG (m := fun n Ws c => GenX.momF ψ (G n Ws) c) hm 1).mono
    (Eventually.of_forall fun n Ws => ?_)
  rw [GenX.momF_eq]
  simp only [hb, ↓reduceDIte, abs_div, Nat.abs_cast]
  gcongr
  simpa using abs_sum_le_sum_abs _ _

/-- Every empirical moment of the stage-K input x̃^K of a bounded-moment stage-K array is bounded in probability. -/
lemma tight_mom_xin (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) {K : ℕ}
    {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ} (hG : MomBdd G) (q : ℕ) :
    Stab.BddInProb fun n Ws => StableDeg.mom q (GenX.xin (GenX.xM σ φ ψ) (G n Ws) K) := by
  have h := (tight_avg_pl le_rfl (hφ K) hG (m := fun n Ws c => GenX.momF ψ (G n Ws) c)
    (fun c => tight_momF hψ hG c c.isLt.le) q).const_mul (a := |σ K| ^ q) (by positivity)
  refine h.mono (Eventually.of_forall fun n Ws => le_of_eq ?_)
  simp only [StableDeg.mom, GenX.xin_xM σ φ ψ (G n Ws) le_rfl, abs_mul, mul_pow, ← mul_sum, mul_div_assoc]

/-- The mean square of the stage-K input x̃^K of a bounded-moment stage-K array is bounded in probability. -/
lemma tight_ms_xin (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) {K : ℕ}
    {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ} (hG : MomBdd G) :
    Stab.BddInProb fun n Ws => Stab.ms (GenX.xin (GenX.xM σ φ ψ) (G n Ws) K) :=
  (tight_mom_xin (σ := σ) hφ hψ hG 2).mono (Eventually.of_forall fun n Ws => by simp [Stab.ms, StableDeg.mom])

end TensorEngine.Programs.NoRank
