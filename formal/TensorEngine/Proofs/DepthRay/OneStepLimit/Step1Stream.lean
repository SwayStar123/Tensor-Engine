import TensorEngine.Proofs.DepthRay.OneStepLimit.InitBwd
import TensorEngine.Proofs.DepthRay.OneStepLimit.Step1Noise
/-! The step-1 stream and output: Gronwall around the noise (`stream1_L2`, `out1_pw`). -/

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_sub_le)
open Rules.TrainedDeep (crossN)
open Rates (lip_nonneg)

section Step1

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ c ηu ηW ηv ω : ℝ} {L n : ℕ}

/-- The step-1 stream's increment: the decayed init branch plus the rank-one update along δ⁰_(l+1). -/
lemma step1_succ (hn : 0 < n) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (l : ℕ) (i : Fin n) :
    netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 (l + 1) i
      = netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
          (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l i
        + c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c
            (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j)) i)
        + c * (-(ηW * c) * (crossN (fun j => act (nz ε γ (netX act ε γ c W u l) j)) (fun j => act (nz ε γ (netX act ε γ c
            (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j))
          * netDk act dact dl ε γ c L W u v (L - (l + 1)) i)) := by
  set s := stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)
  set y1 : Fin n → ℝ := fun j => act (nz ε γ (netX act ε γ c s.2.1 s.1 l) j)
  set y0 : Fin n → ℝ := fun j => act (nz ε γ (netX act ε γ c W u l) j)
  set δ := netDk act dact dl ε γ c L W u v (L - (l + 1))
  have hW1 : ∀ j, s.2.1 l i j / Real.sqrt n = (1 - ω) * (W l i j / Real.sqrt n) + (-(ηW * c)) * (δ i * y0 j / n) :=
    fun j => congrFun (congrFun (stepW_eq hn W u v l) i) j
  rw [netX_succ_apply, add_assoc, ← mul_add]
  congr 2
  simp only [Ops.linear_apply, crossN]
  have e : (∑ j, s.2.1 l i j * y1 j) * (1 / Real.sqrt n)
      = ∑ j, ((1 - ω) * (1 / Real.sqrt n) * (W l i j * y1 j) + (-(ηW * c)) * δ i / n * (y0 j * y1 j)) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := hW1 j
    rw [div_eq_mul_one_div] at this
    rw [mul_assoc, mul_comm (y1 j), ← mul_assoc, this]
    ring
  rw [e, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  ring

/-- Gronwall around a noise sum S (S₀ = 0): if e_(l+1) = e_l + (S_(l+1) − S_l) + c g_l with ‖g_l‖ ≤ Λ‖e_l‖ + ρ_l, then
    ‖e_j‖ ≤ ‖S_j‖ + exp(c Λ j) (‖e₀‖ + c Σ_(l<j) (Λ ‖S_l‖ + ρ_l)). -/
lemma gronwall_noise {e S g : ℕ → Fin n → ℝ} {ρ : ℕ → ℝ} {Λ : ℝ} (hc : 0 ≤ c) (hΛ : 0 ≤ Λ) (hρ : ∀ l, 0 ≤ ρ l)
    (hS0 : S 0 = fun _ => 0) (hrec : ∀ l, e (l + 1) = fun i => e l i + (S (l + 1) i - S l i) + c * g l i)
    (hg : ∀ l, nrm (g l) ≤ Λ * nrm (e l) + ρ l) (j : ℕ) :
    nrm (e j) ≤ nrm (S j) + Real.exp (c * Λ * j) * (nrm (e 0) + c * ∑ l ∈ range j, (Λ * nrm (S l) + ρ l)) := by
  have hstep : ∀ k < j, nrm (fun i => e (k + 1) i - S (k + 1) i)
      ≤ (1 + c * Λ) * nrm (fun i => e k i - S k i) + c * (Λ * nrm (S k) + ρ k) := fun k _ => by
    have e1 : (fun i => e (k + 1) i - S (k + 1) i) = fun i => (e k i - S k i) + c * g k i := by
      rw [hrec k]
      funext i
      ring
    rw [e1]
    have h1 := nrm_add_le (fun i => e k i - S k i) (fun i => c * g k i)
    rw [nrm_smul, abs_of_nonneg hc] at h1
    have h2 : nrm (e k) ≤ nrm (fun i => e k i - S k i) + nrm (S k) := by
      have := nrm_add_le (fun i => e k i - S k i) (S k)
      simpa using this
    have h3 := mul_le_mul_of_nonneg_left ((hg k).trans (add_le_add (mul_le_mul_of_nonneg_left h2 hΛ) le_rfl)) hc
    nlinarith
  have h := gronwall_var (a := fun k => nrm (fun i => e k i - S k i)) (r := fun _ => c * Λ)
    (κ := fun k => c * (Λ * nrm (S k) + ρ k)) (fun _ => nrm_nonneg _) (fun _ => by positivity)
    (fun k => by have := hρ k; have := nrm_nonneg (S k); positivity) j hstep
  have h0 : (fun i => e 0 i - S 0 i) = e 0 := by rw [hS0]; funext i; ring
  simp only [h0, sum_const, card_range, nsmul_eq_mul, ← mul_sum] at h
  have hej : nrm (e j) ≤ nrm (S j) + nrm (fun i => e j i - S j i) := by
    have := nrm_add_le (S j) (fun i => e j i - S j i)
    simpa using this
  refine hej.trans (add_le_add le_rfl (h.trans (le_of_eq ?_)))
  ring_nf

/-- The rank-one coefficient of the trained vs the zero-branch step:
    ‖⟨y⁰, y¹⟩δ − ⟨ỹ⁰, ỹ¹⟩δ̃‖ ≤ A|γ|·AK·D̄ ‖x¹ − x̃¹‖ + AK·A|γ|·D̄ ‖x⁰ − u‖ + (A|γ|)² ‖δ − δ̃‖. -/
lemma coef_diff_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) {Db : ℝ} (x0 x1 u xt δ δt : Fin n → ℝ)
    (hδ : nrm δ ≤ Db) :
    nrm (fun i => crossN (fun j => act (nz ε γ x0 j)) (fun j => act (nz ε γ x1 j)) * δ i
        - crossN (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ xt j)) * δt i)
      ≤ A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db * nrm (fun i => x1 i - xt i)
        + (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db * nrm (fun i => x0 i - u i)
          + (A * |γ|) ^ 2 * nrm (fun i => δ i - δt i)) := by
  have hA := hb.hA
  set y : (Fin n → ℝ) → Fin n → ℝ := fun x j => act (nz ε γ x j)
  have hy : ∀ x, nrm (y x) ≤ A * |γ| := fun x => nrm_branch_le0 hε.le hb x
  have hc1 : |crossN (y x0) (y x1) - crossN (y u) (y xt)|
      ≤ A * (2 * |γ| / Real.sqrt ε) * nrm (fun i => x0 i - u i) * (A * |γ|)
        + A * |γ| * (A * (2 * |γ| / Real.sqrt ε) * nrm (fun i => x1 i - xt i)) := by
    have e : crossN (y x0) (y x1) - crossN (y u) (y xt)
        = (∑ i, (y x0 i - y u i) * y x1 i) / n + (∑ i, y u i * (y x1 i - y xt i)) / n := by
      simp only [crossN, ← add_div, ← Finset.sum_add_distrib, ← sub_div, ← Finset.sum_sub_distrib]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e]
    refine (abs_add_le _ _).trans (add_le_add ((abs_avg_le _ _).trans ?_) ((abs_avg_le _ _).trans ?_))
    · exact mul_le_mul (nrm_y_sub hε hb x0 u) (hy x1) (nrm_nonneg _)
        (mul_nonneg (by positivity) (nrm_nonneg _))
    · exact mul_le_mul (hy u) (nrm_y_sub hε hb x1 xt) (nrm_nonneg _) (by positivity)
  have hc2 : |crossN (y u) (y xt)| ≤ (A * |γ|) ^ 2 :=
    (abs_avg_le _ _).trans (by rw [sq]; exact mul_le_mul (hy u) (hy xt) (nrm_nonneg _) (by positivity))
  have e : (fun i => crossN (y x0) (y x1) * δ i - crossN (y u) (y xt) * δt i)
      = fun i => (crossN (y x0) (y x1) - crossN (y u) (y xt)) * δ i + crossN (y u) (y xt) * (δ i - δt i) :=
    funext fun i => by ring
  rw [e]
  refine (nrm_add_le _ _).trans ?_
  rw [nrm_smul, nrm_smul]
  have hDb0 : 0 ≤ Db := (nrm_nonneg _).trans hδ
  have t1 := mul_le_mul hc1 hδ (nrm_nonneg _) (add_nonneg (mul_nonneg (mul_nonneg (by positivity)
    (nrm_nonneg _)) (by positivity)) (mul_nonneg (by positivity) (mul_nonneg (by positivity) (nrm_nonneg _))))
  have t2 := mul_le_mul_of_nonneg_right hc2 (nrm_nonneg (fun i => δ i - δt i))
  nlinarith [nrm_nonneg (fun i => x0 i - u i), nrm_nonneg (fun i => x1 i - xt i)]

/-- The trained minus the zero-init-branch step-1 stream. -/
def eS (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u : Fin n → ℝ)
    (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l i
  - netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l i

/-- The init-weight noise of block l at step 1: c (1 − ω) W_l y(x¹_l)/√n. -/
def nS (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u : Fin n → ℝ)
    (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j)) i)

/-- The rank-one coefficient gap of block l at step 1 (trained minus zero branch), times −η_W c. -/
def gS (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u : Fin n → ℝ)
    (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  -(ηW * c) * (crossN (fun j => act (nz ε γ (netX act ε γ c W u l) j)) (fun j => act (nz ε γ (netX act ε γ c
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j))
    * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
    - crossN (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ (netX act ε γ c
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l) j)) * (dl (crossN v u) * v i))

lemma eS_succ (hn : 0 < n) (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (l : ℕ) :
    eS act dact dl ε γ c L ηu ηW ηv ω u W v (l + 1) = fun i => eS act dact dl ε γ c L ηu ηW ηv ω u W v l i
      + nS act dact dl ε γ c L ηu ηW ηv ω u W v l i + c * gS act dact dl ε γ c L ηu ηW ηv ω u W v l i := by
  funext i
  have h2 := step1_succ (act := act) (dact := dact) (dl := dl) (ε := ε) (γ := γ) (c := c) (L := L) (ηu := ηu)
    (ηW := ηW) (ηv := ηv) (ω := ω) hn (fun _ _ _ => 0) u v l i
  rw [netX_zero, netDk_zero] at h2
  simp only [Ops.linear_apply, mul_zero, Finset.sum_const_zero, zero_mul, add_zero] at h2
  simp only [eS, nS, gS]
  rw [step1_succ hn W u v l i, h2]
  ring

lemma eS_zero (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) :
    nrm (eS act dact dl ε γ c L ηu ηW ηv ω u W v 0)
      = |ηu| * nrm (fun i => netDk act dact dl ε γ c L W u v L i - dl (crossN v u) * v i) := by
  rw [← abs_neg ηu, ← nrm_smul]
  congr 1
  funext i
  simp only [eS, netX, stepWD_u, netDk_zero]
  ring

lemma nrm_gS_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ)
    {Db : ℝ} (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L W u v k) ≤ Db) (l : ℕ) :
    nrm (gS act dact dl ε γ c L ηu ηW ηv ω u W v l)
      ≤ |ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db) * nrm (eS act dact dl ε γ c L ηu ηW ηv ω u W v l)
        + |ηW * c| * (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db * nrm (fun i => netX act ε γ c W u l i - u i)
          + (A * |γ|) ^ 2 * nrm (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i)) := by
  have e1 : gS act dact dl ε γ c L ηu ηW ηv ω u W v l = fun i => (-(ηW * c)) * (crossN
      (fun j => act (nz ε γ (netX act ε γ c W u l) j)) (fun j => act (nz ε γ (netX act ε γ c
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j))
      * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
      - crossN (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ (netX act ε γ c
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l) j)) * (dl (crossN v u) * v i)) := rfl
  rw [e1, nrm_smul, abs_neg]
  have h := coef_diff_le (γ := γ) hε hb (netX act ε γ c W u l) (netX act ε γ c
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) u
    (netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l) _ (fun i => dl (crossN v u) * v i)
    (hDb (L - (l + 1)) (by omega))
  refine (mul_le_mul_of_nonneg_left h (abs_nonneg _)).trans (le_of_eq ?_)
  unfold eS
  ring

/-- The trained step-1 stream against the zero-init-branch one, pathwise (Gronwall around the noise
    S_j = Σ_(l<j) nS_l): the gap is the noise plus the init-to-zero-branch gaps of u¹ (through δ⁰_L), of the streams x⁰_l
    and of the signals δ⁰. -/
theorem stream1_pw (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) {c0 : ℝ}
    (hcL : c * L ≤ c0) (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) {Db : ℝ} (hDb0 : 0 ≤ Db)
    (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L W u v k) ≤ Db) {j : ℕ} (hj : j ≤ L) :
    nrm (eS act dact dl ε γ c L ηu ηW ηv ω u W v j)
      ≤ nrm (∑ l ∈ range j, nS act dact dl ε γ c L ηu ηW ηv ω u W v l)
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db))) * |ηu|
          * nrm (fun i => netDk act dact dl ε γ c L W u v L i - dl (crossN v u) * v i)
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * (c * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * ∑ l ∈ range j, nrm (∑ l' ∈ range l, nS act dact dl ε γ c L ηu ηW ηv ω u W v l')
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * (c * (|ηW * c| * (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db)))
          * ∑ l ∈ range j, nrm (fun i => netX act ε γ c W u l i - u i)
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * (c * (|ηW * c| * (A * |γ|) ^ 2))
          * ∑ l ∈ range j, nrm (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i) := by
  have hA := hb.hA
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
  have hΛ : 0 ≤ |ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db) := by positivity
  have hρ : ∀ l, 0 ≤ |ηW * c| * (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db
      * nrm (fun i => netX act ε γ c W u l i - u i) + (A * |γ|) ^ 2
      * nrm (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i)) := fun l => by
    have := nrm_nonneg (fun i => netX act ε γ c W u l i - u i)
    have := nrm_nonneg (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i)
    positivity
  have hG := gronwall_noise (e := eS act dact dl ε γ c L ηu ηW ηv ω u W v)
    (S := fun j => ∑ l ∈ range j, nS act dact dl ε γ c L ηu ηW ηv ω u W v l) hc hΛ hρ
    (by simp only [range_zero, sum_empty]; rfl) (fun l => by
      rw [eS_succ hn u v W l, sum_range_succ]
      funext i
      simp only [Pi.add_apply]
      ring) (nrm_gS_le hε hb u v W hDb) j
  rw [eS_zero] at hG
  have hE : Real.exp (c * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)) * j)
      ≤ Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db))) := Real.exp_le_exp.2 (by
    have : c * j ≤ c0 := (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hj) hc).trans hcL
    nlinarith)
  refine hG.trans (le_of_le_of_eq (add_le_add le_rfl (mul_le_mul_of_nonneg_right hE (add_nonneg
    (mul_nonneg (abs_nonneg _) (nrm_nonneg _)) (mul_nonneg hc (sum_nonneg fun l _ =>
      add_nonneg (mul_nonneg hΛ (nrm_nonneg _)) (hρ l)))))) ?_)
  simp only [sum_add_distrib, ← mul_sum]
  ring

/-- **The trained step-1 stream against the zero-init-branch stream, in L²** (truncated weights, α = 1: c = c₀/L,
    η_W = η₀L): E ms(x¹_j − x̃¹_j) ≤ C/L for every j ≤ L and every n. -/
theorem stream1_L2 (hb : Bounds act dact dl A Bd Bl) {Bd2 Bl2 : ℝ} (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (hV : 0 ≤ V) (η0 : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm v ≤ V → ∀ j ≤ L,
      ∫ Ws, nrm (eS act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v j) ^ 2 ∂matsLaw L n ≤ C / L := by
  obtain ⟨CI, hCI0, hCI⟩ := init_fwd_L2 hb hε hc0 hR (γ := γ) (dl := dl)
  obtain ⟨Cb, hCb0, hCb⟩ := init_bwd_L2 hb hd2 hl2 hε hc0 hR hV (γ := γ)
  obtain ⟨Cn, hCn0, hCn⟩ := noise_L2 (ηu := ηu) (ηv := ηv) (ω := ω) (γ := γ) hb hd2 hl2 hε hc0 hR hV η0
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V)
  have hDb0 : 0 ≤ Db := by positivity
  set H := |η0 * c0|
  set Λ := H * (A * |γ| * (A * K) * Db)
  set E2 := Real.exp (c0 * Λ)
  set M := Real.sqrt Cn + E2 * |ηu| * Real.sqrt Cb + E2 * Λ * c0 * Real.sqrt Cn
    + E2 * (H * (A * K * (A * |γ|) * Db)) * c0 * Real.sqrt CI + E2 * (H * (A * |γ|) ^ 2) * c0 * Real.sqrt Cb
  refine ⟨M ^ 2, sq_nonneg _, ?_⟩
  intro L n hL hn u v hv j hj
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  have hcj : c * j ≤ c0 := (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hj) hc).trans hcL
  have hηc : η0 * L * c = η0 * c0 := by simp only [c]; field_simp
  have hDb : ∀ (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k) ≤ Db :=
    fun Ws k hk => (nrm_tD_le u v ∅ Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V)
      gcongr)
  have hpw := fun Ws : Idx L n → ℝ => stream1_pw (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hc hcL u v
    (tW R ∅ Ws) hDb0 (hDb Ws) hj
  simp only [hηc] at hpw
  -- measurability and bounds of the five terms
  have hWm : ∀ k i j, Measurable fun Ws : Idx L n → ℝ => tW R ∅ Ws k i j := tW_meas ∅
  have hXm := netX_meas_of (ε := ε) (γ := γ) (c := c) (measurable_act hb) hWm (u := fun _ => u)
    fun _ => measurable_const
  have hDm := netDk_meas_of (ε := ε) (γ := γ) (c := c) (L := L) (measurable_act hb) (measurable_of_lip hd2)
    (measurable_of_lip hl2) hWm (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  have hnSm : ∀ l i, Measurable fun Ws : Idx L n → ℝ =>
      nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l i := fun l i => by
    simp only [nS, Ops.linear_apply]
    exact measurable_const.mul (measurable_const.mul ((Finset.measurable_sum _ fun j _ => (hWm l i j).mul
      ((measurable_act hb).comp (measurable_nz (x1_meas hb hd2 hl2 R u v ∅ l) j))).mul_const _))
  have hnSb : ∀ l (Ws : Idx L n → ℝ), nrm (nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l)
      ≤ c * |1 - ω| * (R * (A * |γ|)) := fun l Ws => by
    have e : nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l = fun i => (c * (1 - ω)) *
        Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (fun j => act (nz ε γ (x1 act dact dl ε γ c L ηu (η0 * L) ηv ω
          R u v ∅ Ws l) j)) i := funext fun i => by simp only [nS, x1]; ring
    rw [e, nrm_smul, abs_mul, abs_of_nonneg hc]
    have h1 := nrm_linear_le_R (tW_opNormLe R ∅ Ws l) (fun j => act (nz ε γ (x1 act dact dl ε γ c L ηu (η0 * L)
      ηv ω R u v ∅ Ws l) j))
    rw [abs_of_nonneg hR] at h1
    exact mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left (nrm_branch_le0 hε.le hb _) hR))
      (by positivity)
  have hSm : ∀ l, MemLp (fun Ws : Idx L n → ℝ => nrm (∑ l' ∈ range l,
      nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l')) 2 (matsLaw L n) := fun l =>
    memLp_nrm (fun i => by
      simp only [Finset.sum_apply]
      exact Finset.measurable_sum _ fun l' _ => hnSm l' i)
      (B := ∑ _l' ∈ range l, c * |1 - ω| * (R * (A * |γ|))) fun Ws =>
        ((congrArg nrm (funext fun i => Finset.sum_apply i (range l) _)).trans_le (nrm_sum_le _ l)).trans
          (sum_le_sum fun l' _ => hnSb l' Ws)
  have hδm : ∀ k, k ≤ L → MemLp (fun Ws : Idx L n → ℝ => nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
      - dl (crossN v u) * v i)) 2 (matsLaw L n) := fun k hk =>
    memLp_nrm (fun i => (hDm k i).sub measurable_const) (B := Db + nrm (fun i => dl (crossN v u) * v i)) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (hDb Ws k hk) le_rfl)
  have hxm : ∀ l, l ≤ L → MemLp (fun Ws : Idx L n → ℝ => nrm (fun i => netX act ε γ c (tW R ∅ Ws) u l i - u i)) 2
      (matsLaw L n) := fun l hl =>
    memLp_nrm (fun i => (hXm l i).sub measurable_const) (B := nrm u + c0 * A * |γ| * R + nrm u) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (nrm_netX_le_avg (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
        (fun l _ => tW_opNormLe R ∅ Ws l) hR (by rwa [abs_of_nonneg hc])
        (le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])) l hl) le_rfl)
  -- the L² bounds of the inputs
  have iS : ∀ l, l ≤ L → ∫ Ws, nrm (∑ l' ∈ range l, nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l') ^ 2
      ∂matsLaw L n ≤ (Real.sqrt Cn / Real.sqrt L) ^ 2 := fun l hl => by
    rw [sqrt_div_sq hCn0 hLr]
    simp_rw [nrm_sq]
    exact hCn L n hL hn u v hv l hl
  have iδ : ∀ k, k ≤ L → ∫ Ws, nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
      - dl (crossN v u) * v i) ^ 2 ∂matsLaw L n ≤ (Real.sqrt Cb / Real.sqrt L) ^ 2 := fun k hk => by
    rw [sqrt_div_sq hCb0 hLr]
    exact hCb L n hL hn u v hv k hk
  have ix : ∀ l, l ≤ L → ∫ Ws, nrm (fun i => netX act ε γ c (tW R ∅ Ws) u l i - u i) ^ 2 ∂matsLaw L n
      ≤ (Real.sqrt CI / Real.sqrt L) ^ 2 := fun l hl => by
    rw [sqrt_div_sq hCI0 hLr]
    exact hCI L n hL hn u l hl
  have hs : ∀ (a : ℝ), 0 ≤ a → ∀ (f : ℕ → (Idx L n → ℝ) → ℝ), (∀ l, l < j → MemLp (f l) 2 (matsLaw L n)) →
      (∀ l, l < j → ∫ Ws, f l Ws ^ 2 ∂matsLaw L n ≤ a ^ 2) →
      ∫ Ws, (∑ l ∈ range j, f l Ws) ^ 2 ∂matsLaw L n ≤ (j * a) ^ 2 := fun a ha f hf hfa => by
    have := l2_sum (range j) (f := f) (a := fun _ => a) (fun l hl => hf l (mem_range.1 hl)) (fun _ _ => ha)
      (fun l hl => hfa l (mem_range.1 hl))
    rwa [sum_const, card_range, nsmul_eq_mul] at this
  have hsq : ∀ C, 0 ≤ C → 0 ≤ Real.sqrt C / Real.sqrt L := fun C _ => by positivity
  have hBnd := l2_five (μ := matsLaw L n) (hSm j) ((hδm L le_rfl).const_mul (E2 * |ηu|))
    ((memLp_finsetSum _ fun l _ => hSm l).const_mul (E2 * (c * Λ)))
    ((memLp_finsetSum _ fun l hl => hxm l (by have := mem_range.1 hl; omega)).const_mul
      (E2 * (c * (H * (A * K * (A * |γ|) * Db)))))
    ((memLp_finsetSum _ fun l _ => hδm (L - (l + 1)) (by omega)).const_mul (E2 * (c * (H * (A * |γ|) ^ 2))))
    (iS j hj) (l2_smul (iδ L le_rfl))
    (l2_smul (hs _ (hsq Cn hCn0) _ (fun l _ => hSm l) fun l hl => iS l (by omega)))
    (l2_smul (hs _ (hsq CI hCI0) _ (fun l hl => hxm l (by omega)) fun l hl => ix l (by omega)))
    (l2_smul (hs _ (hsq Cb hCb0) _ (fun l _ => hδm (L - (l + 1)) (by omega)) fun l _ => iδ _ (by omega)))
    (hsq Cn hCn0) (by have := hsq Cb hCb0; positivity) (by have := hsq Cn hCn0; positivity)
    (by have := hsq CI hCI0; positivity) (by have := hsq Cb hCb0; positivity) (fun _ => nrm_nonneg _)
    (fun Ws => (hpw Ws).trans (le_of_eq (by simp only [Λ, H, E2, K, Db, mul_assoc])))
  refine hBnd.trans ?_
  have hΛ0 : 0 ≤ Λ := by positivity
  have hM0 : 0 ≤ M := by
    have := Real.sqrt_nonneg Cn
    have := Real.sqrt_nonneg Cb
    have := Real.sqrt_nonneg CI
    have := (Real.exp_pos (c0 * Λ)).le
    have : 0 ≤ H * (A * K * (A * |γ|) * Db) := by positivity
    have : 0 ≤ H * (A * |γ|) ^ 2 := by positivity
    simp only [M, E2]
    positivity
  rw [← sqrt_div_sq (sq_nonneg M) hLr, Real.sqrt_sq hM0]
  refine pow_le_pow_left₀ (by have := hsq Cn hCn0; have := hsq Cb hCb0; have := hsq CI hCI0; positivity) ?_ 2
  have hjc : c * j * (1 / Real.sqrt L) ≤ c0 * (1 / Real.sqrt L) :=
    mul_le_mul_of_nonneg_right hcj (by positivity)
  simp only [M, add_div]
  have hΛ := hΛ0
  have t3 : E2 * (c * Λ) * (j * (Real.sqrt Cn / Real.sqrt L)) ≤ E2 * Λ * c0 * Real.sqrt Cn / Real.sqrt L := by
    have := mul_le_mul_of_nonneg_left hjc (mul_nonneg (mul_nonneg (Real.exp_pos (c0 * Λ)).le hΛ) (Real.sqrt_nonneg Cn))
    calc _ = E2 * Λ * Real.sqrt Cn * (c * j * (1 / Real.sqrt L)) := by ring
      _ ≤ E2 * Λ * Real.sqrt Cn * (c0 * (1 / Real.sqrt L)) := this
      _ = _ := by ring
  have t4 : E2 * (c * (H * (A * K * (A * |γ|) * Db))) * (j * (Real.sqrt CI / Real.sqrt L))
      ≤ E2 * (H * (A * K * (A * |γ|) * Db)) * c0 * Real.sqrt CI / Real.sqrt L := by
    have := mul_le_mul_of_nonneg_left hjc (mul_nonneg (mul_nonneg (Real.exp_pos (c0 * Λ)).le
      (by positivity : 0 ≤ H * (A * K * (A * |γ|) * Db))) (Real.sqrt_nonneg CI))
    calc _ = E2 * (H * (A * K * (A * |γ|) * Db)) * Real.sqrt CI * (c * j * (1 / Real.sqrt L)) := by ring
      _ ≤ E2 * (H * (A * K * (A * |γ|) * Db)) * Real.sqrt CI * (c0 * (1 / Real.sqrt L)) := this
      _ = _ := by ring
  have t5 : E2 * (c * (H * (A * |γ|) ^ 2)) * (j * (Real.sqrt Cb / Real.sqrt L))
      ≤ E2 * (H * (A * |γ|) ^ 2) * c0 * Real.sqrt Cb / Real.sqrt L := by
    have := mul_le_mul_of_nonneg_left hjc (mul_nonneg (mul_nonneg (Real.exp_pos (c0 * Λ)).le
      (by positivity : 0 ≤ H * (A * |γ|) ^ 2)) (Real.sqrt_nonneg Cb))
    calc _ = E2 * (H * (A * |γ|) ^ 2) * Real.sqrt Cb * (c * j * (1 / Real.sqrt L)) := by ring
      _ ≤ E2 * (H * (A * |γ|) ^ 2) * Real.sqrt Cb * (c0 * (1 / Real.sqrt L)) := this
      _ = _ := by ring
  have t2 : E2 * |ηu| * (Real.sqrt Cb / Real.sqrt L) = E2 * |ηu| * Real.sqrt Cb / Real.sqrt L := by ring
  linarith

/-- The step-1 output, trained against zero-init-branch, pathwise:
    |f¹ − f̃¹| ≤ P₁ ‖x⁰_L − u‖ + P₂ ‖x¹_L − x̃¹_L‖ (v¹ − ṽ¹ is driven by x⁰_L − u). -/
lemma out1_pw (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) {Bl2 : ℝ}
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hc : 0 ≤ c) {c0 R U V Db : ℝ} (hcL : c * L ≤ c0) (hR : 0 ≤ R)
    (u v : Fin n → ℝ) (hu : nrm u ≤ U) (hv : nrm v ≤ V) (Ws : Idx L n → ℝ) (hDb0 : 0 ≤ Db)
    (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k) ≤ Db) :
    |netOut act ε γ c L (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)).1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)).2.2
      - netOut act ε γ c L (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.2|
      ≤ |ηv| * (Bl2 * V * (U + c0 * A * |γ| * R) + Bl)
          * (|1 - ω| * U + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))))
          * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)
        + (|1 - ω| * V + |ηv| * Bl * U) * nrm (eS act dact dl ε γ c L ηu ηW ηv ω u (tW R ∅ Ws) v L) := by
  have hA := hb.hA
  have hBl := hb.hBl
  have hBl2 := lip_nonneg hl2
  have hU : 0 ≤ U := (nrm_nonneg _).trans hu
  have hV : 0 ≤ V := (nrm_nonneg _).trans hv
  set s := stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)
  set s0 := stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)
  set x0 := netX act ε γ c (tW R ∅ Ws) u L
  have hc0 : 0 ≤ c0 := (mul_nonneg hc (Nat.cast_nonneg L)).trans hcL
  have hcL' : |c| * L ≤ c0 := by rw [abs_of_nonneg hc]; exact hcL
  have hsR : ∑ _l ∈ range L, R ≤ R * L := le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])
  have hx0 : nrm x0 ≤ U + c0 * A * |γ| * R := by
    have := nrm_netX_le_avg (γ := γ) (c := c) (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
      (fun l _ => tW_opNormLe R ∅ Ws l) hR hcL' hsR L le_rfl
    linarith
  have hx1 : nrm (netX act ε γ c s.2.1 s.1 L)
      ≤ |1 - ω| * U + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))) :=
    (nrm_x1_le hn hε hb hc hcL hR u v ∅ Ws hDb hDb0 L le_rfl).trans (by
      have := mul_le_mul_of_nonneg_left hu (abs_nonneg (1 - ω))
      linarith)
  have hv1 : s.2.2 = fun i => (1 - ω) * v i - ηv * (dl (netOut act ε γ c L (tW R ∅ Ws) u v) * x0 i) :=
    funext fun i => stepWD_v act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v) i
  have hv0 : s0.2.2 = fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i) := by
    funext i
    rw [stepWD_v]
    simp only [netX_zero]
    rw [netOut_eq, netX_zero]
    rfl
  have hf0 : |netOut act ε γ c L (tW R ∅ Ws) u v - crossN v u| ≤ V * nrm (fun i => x0 i - u i) := by
    rw [netOut_eq, crossN, ← sub_div, ← sum_sub_distrib]
    simp_rw [← mul_sub]
    exact (abs_avg_le _ _).trans (mul_le_mul_of_nonneg_right hv (nrm_nonneg _))
  have hdv : nrm (fun i => s.2.2 i - s0.2.2 i) ≤ |ηv| * (Bl2 * V * (U + c0 * A * |γ| * R) + Bl)
      * nrm (fun i => x0 i - u i) := by
    have e : (fun i => s.2.2 i - s0.2.2 i) = fun i => (-ηv) * ((dl (netOut act ε γ c L (tW R ∅ Ws) u v)
        - dl (crossN v u)) * x0 i + dl (crossN v u) * (x0 i - u i)) := by
      rw [hv1, hv0]
      funext i
      ring
    rw [e, nrm_smul, abs_neg]
    refine (mul_le_mul_of_nonneg_left (nrm_add_le _ _) (abs_nonneg _)).trans ?_
    rw [nrm_smul, nrm_smul]
    have h1 : |dl (netOut act ε γ c L (tW R ∅ Ws) u v) - dl (crossN v u)| * nrm x0
        ≤ Bl2 * V * (U + c0 * A * |γ| * R) * nrm (fun i => x0 i - u i) := by
      have := mul_le_mul ((hl2 _ _).trans (mul_le_mul_of_nonneg_left hf0 hBl2)) hx0 (nrm_nonneg _)
        (mul_nonneg hBl2 (mul_nonneg hV (nrm_nonneg _)))
      linarith
    have h2 := mul_le_mul_of_nonneg_right (hb.bddl (crossN v u)) (nrm_nonneg (fun i => x0 i - u i))
    nlinarith [abs_nonneg ηv]
  have hv0b : nrm s0.2.2 ≤ |1 - ω| * V + |ηv| * Bl * U := by
    rw [hv0]
    have e : (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i))
        = fun i => (1 - ω) * v i + (-(ηv * dl (crossN v u))) * u i := funext fun i => by ring
    rw [e]
    refine (nrm_add_le _ _).trans ?_
    rw [nrm_smul, nrm_smul, abs_neg, abs_mul]
    have := mul_le_mul (mul_le_mul_of_nonneg_left (hb.bddl (crossN v u)) (abs_nonneg ηv)) hu (nrm_nonneg _)
      (by positivity)
    have := mul_le_mul_of_nonneg_left hv (abs_nonneg (1 - ω))
    linarith
  have e : netOut act ε γ c L s.2.1 s.1 s.2.2 - netOut act ε γ c L s0.2.1 s0.1 s0.2.2
      = (∑ i, (s.2.2 i - s0.2.2 i) * netX act ε γ c s.2.1 s.1 L i) / n
        + (∑ i, s0.2.2 i * eS act dact dl ε γ c L ηu ηW ηv ω u (tW R ∅ Ws) v L i) / n := by
    rw [netOut_eq, netOut_eq, ← add_div, ← sub_div, ← sum_add_distrib, ← sum_sub_distrib]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    simp only [eS]
    ring
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ((abs_avg_le _ _).trans ?_) ((abs_avg_le _ _).trans ?_))
  · calc _ ≤ |ηv| * (Bl2 * V * (U + c0 * A * |γ| * R) + Bl) * nrm (fun i => x0 i - u i)
          * (|1 - ω| * U + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|)))) :=
          mul_le_mul hdv hx1 (nrm_nonneg _) (mul_nonneg (mul_nonneg (abs_nonneg _) (add_nonneg (mul_nonneg
            (mul_nonneg hBl2 hV) (add_nonneg hU (mul_nonneg (mul_nonneg (mul_nonneg hc0 hA) (abs_nonneg _)) hR)))
            hBl)) (nrm_nonneg _))
      _ = _ := by ring
  · exact mul_le_mul_of_nonneg_right hv0b (nrm_nonneg _)

end Step1

end TensorEngine.DepthRay
