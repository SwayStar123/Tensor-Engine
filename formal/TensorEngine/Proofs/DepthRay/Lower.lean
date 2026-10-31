/- One SGD step of the pre-norm network at α = 1 (c = c0/L, η_W = η0 L, η_u = η_v = η0): lower bounds on the blocks' own
   updates ownBlk_l = −(c0²η0/L) ⟨z⁰_l, z¹_l⟩_n δ_(l+1) (`StepIncoherent`). Two parts.
   The alignment core (`oneStep_lower_alpha_one`): if every backward signal δ_(l+1) has inner product at least
   θ nrm(δ_L)² with δ_L, and the coefficients ⟨z⁰_l, z¹_l⟩_n are at least ζ ≥ 0, each own update has size Θ(1/L) and
   the depth sum Θ(1), since all blocks push the same way. The small-c0 corollary (`align_of_small`) gives
   θ = 2 − exp(c0 R̄ B_d K) from per-block operator norms R_l (Σ R ≤ R̄ L) and the scale ρ ≤ r(x⁰_l) of the base stream.
   `oneStep_lower_alpha_one_small` combines them. netDk k is δ_(L−k): netDk 0 = δ_L = ℓ'(f) v. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.DepthRay.OpBounds
import TensorEngine.Proofs.PreNormLimit.OneStepScaled
import TensorEngine.Proofs.PreNormLimit.StepIncoherent

open Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs TensorEngine.Programs.PreNorm
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_le_mul nrm_sub_le Bounds
  ms_nonneg')

/-- The coefficient ⟨z⁰_l, z¹_l⟩_n of block l's own update (base and stepped branch inputs). -/
def ipBlk (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ) (l : ℕ) : ℝ :=
  (∑ j, act (nz ε γ (netX act ε γ c W u l) j)
      * act (nz ε γ (netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
          (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 l) j)) / n

/-! ### The norm backward's gain -/

section Vjp

/-- ms (α g + s x) expanded. -/
lemma ms_lincomb {n : ℕ} (α s : ℝ) (g x : Fin n → ℝ) :
    Stab.ms (fun i => α * g i + s * x i)
      = α ^ 2 * Stab.ms g + 2 * α * s * ((∑ i, g i * x i) / n) + s ^ 2 * Stab.ms x := by
  unfold Stab.ms
  simp only [← mul_div_assoc, ← add_div]
  congr 1
  simp only [Finset.mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- The executed norm backward at a point with r(x) ≥ ρ has gain at most |γ|/ρ: its Jacobian is γ/r times a
    contraction (`nrm_vjp_le_rho` has 2|γ|/ρ). -/
theorem nrm_vjp_le_sharp {n : ℕ} {ε : ℝ} (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (γ : ℝ) (g x : Fin n → ℝ)
    (hxρ : ρ ≤ rr ε x) : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ |γ| / ρ * nrm g := by
  have hr : 0 < rr ε x := lt_of_lt_of_le hρ hxρ
  have hms : Stab.ms x ≤ rr ε x ^ 2 := by rw [rr_sq0 hε]; linarith
  set r := rr ε x with hrdef
  set p := (∑ j, g j * x j) / n with hp
  have e : Ops.rmsnormGainVjp ε (fun _ => γ) g x = fun i => (γ / r) * g i + (-(γ * p / r ^ 3)) * x i :=
    funext (vjp_apply ε γ g x)
  have h1 : Stab.ms (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ (γ / r) ^ 2 * Stab.ms g := by
    rw [e, ms_lincomb]
    have hx0 := ms_nonneg' x
    have hq : 0 ≤ γ ^ 2 * p ^ 2 / r ^ 4 := by positivity
    have : (γ / r) ^ 2 * Stab.ms g + 2 * (γ / r) * (-(γ * p / r ^ 3)) * p + (-(γ * p / r ^ 3)) ^ 2 * Stab.ms x
        = (γ / r) ^ 2 * Stab.ms g - γ ^ 2 * p ^ 2 / r ^ 4 * (2 - Stab.ms x / r ^ 2) := by
      field_simp
      ring
    rw [this]
    have h2 : 1 ≤ 2 - Stab.ms x / r ^ 2 := by
      have : Stab.ms x / r ^ 2 ≤ 1 := (div_le_one (by positivity)).2 hms
      linarith
    nlinarith
  have h3 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ |γ| / r * nrm g := by
    unfold nrm
    calc Real.sqrt (Stab.ms (Ops.rmsnormGainVjp ε (fun _ => γ) g x)) ≤ Real.sqrt ((γ / r) ^ 2 * Stab.ms g) :=
          Real.sqrt_le_sqrt h1
      _ = |γ| / r * Real.sqrt (Stab.ms g) := by
          rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs, abs_div, abs_of_pos hr]
  exact h3.trans (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left (abs_nonneg γ) hρ hxρ) (nrm_nonneg g))

end Vjp

/-! ### The alignment core -/

section Core

variable {act dact dl : ℝ → ℝ} {ε γ : ℝ} {n L : ℕ} {W : ℕ → Fin n → Fin n → ℝ} {u v : Fin n → ℝ}

/-- At α = 1 the own update is −(c0²η0/L) ⟨z⁰_l, z¹_l⟩_n δ_(l+1). -/
lemma ownBlk_alpha_one (hL : 0 < L) (c0 η0 : ℝ) (l : ℕ) :
    ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l
      = fun i => -(c0 ^ 2 * η0 / L * ipBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l)
          * netDk act dact dl ε γ (c0 / L) L W u v (L - (l + 1)) i := by
  have hLne : (L : ℝ) ≠ 0 := by positivity
  funext i
  simp only [ownBlk, ipBlk]
  congr 1
  field_simp

/-- **The alignment core of one SGD step at α = 1.** If ⟨δ_(l+1), δ_L⟩_n ≥ θ nrm(δ_L)² and ⟨z⁰_l, z¹_l⟩_n ≥ ζ for
    every block (θ, ζ ≥ 0), each own update has size at least c0²η0 ζ θ nrm(δ_L)/L and their sum at least
    c0²η0 ζ θ nrm(δ_L): the engine's Θ(1/L) per block and Θ(1) aligned depth sum. -/
theorem oneStep_lower_alpha_one (hL : 0 < L) {c0 η0 θ ζ : ℝ} (hη0 : 0 ≤ η0) (hθ : 0 ≤ θ) (hζ0 : 0 ≤ ζ)
    (halign : ∀ l < L, θ * nrm (netDk act dact dl ε γ (c0 / L) L W u v 0) ^ 2
      ≤ (∑ i, netDk act dact dl ε γ (c0 / L) L W u v (L - (l + 1)) i
          * netDk act dact dl ε γ (c0 / L) L W u v 0 i) / n)
    (hζ : ∀ l < L, ζ ≤ ipBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l) :
    (∀ l < L, c0 ^ 2 * η0 * ζ * θ * nrm (netDk act dact dl ε γ (c0 / L) L W u v 0) / L
        ≤ nrm (ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l)) ∧
    c0 ^ 2 * η0 * ζ * θ * nrm (netDk act dact dl ε γ (c0 / L) L W u v 0)
      ≤ nrm (fun i => ∑ l ∈ range L, ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l i) := by
  set D0 := netDk act dact dl ε γ (c0 / L) L W u v 0 with hD0
  set δ := fun l => netDk act dact dl ε γ (c0 / L) L W u v (L - (l + 1)) with hδ
  set q := ipBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v with hq
  set a := c0 ^ 2 * η0 / L with ha
  set N := nrm D0 with hN
  have ha0 : 0 ≤ a := by positivity
  have hN0 : 0 ≤ N := nrm_nonneg D0
  have hq0 : ∀ l < L, 0 ≤ q l := fun l hl => hζ0.trans (hζ l hl)
  have hδN : ∀ l < L, θ * N ≤ nrm (δ l) := by
    intro l hl
    rcases hN0.eq_or_lt with h0 | hpos
    · rw [← h0, mul_zero]
      exact nrm_nonneg _
    · have h1 := (halign l hl).trans (le_abs_self _) |>.trans (abs_avg_le (δ l) D0)
      refine le_of_mul_le_mul_right ?_ hpos
      nlinarith
  have hown : ∀ l < L, nrm (ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l) = a * q l * nrm (δ l) := by
    intro l hl
    rw [ownBlk_alpha_one hL, nrm_smul, abs_neg, abs_of_nonneg (mul_nonneg ha0 (hq0 l hl))]
  have hLa : a * L = c0 ^ 2 * η0 := by
    have : (L : ℝ) ≠ 0 := by positivity
    rw [ha]
    field_simp
  refine ⟨fun l hl => ?_, ?_⟩
  · rw [hown l hl]
    have h1 : ζ * (θ * N) ≤ q l * nrm (δ l) :=
      mul_le_mul (hζ l hl) (hδN l hl) (mul_nonneg hθ hN0) (hq0 l hl)
    calc c0 ^ 2 * η0 * ζ * θ * N / L = a * (ζ * (θ * N)) := by rw [ha]; ring
      _ ≤ a * (q l * nrm (δ l)) := mul_le_mul_of_nonneg_left h1 ha0
      _ = _ := by ring
  · set S : Fin n → ℝ := fun i => ∑ l ∈ range L, ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l i with hS
    have hg : ∀ l ∈ range L, ζ * (θ * N ^ 2) ≤ q l * ((∑ i, δ l i * D0 i) / n) := fun l hl =>
      mul_le_mul (hζ l (mem_range.1 hl)) (halign l (mem_range.1 hl)) (mul_nonneg hθ (sq_nonneg _))
        (hq0 l (mem_range.1 hl))
    have hinner : (∑ i, S i * D0 i) / n = -(a * ∑ l ∈ range L, q l * ((∑ i, δ l i * D0 i) / n)) := by
      simp only [hS, ownBlk_alpha_one hL, Finset.sum_mul, Finset.sum_div, Finset.mul_sum]
      rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    have hlow : c0 ^ 2 * η0 * (ζ * (θ * N ^ 2)) ≤ |(∑ i, S i * D0 i) / n| := by
      have hnn : 0 ≤ a * ∑ l ∈ range L, q l * ((∑ i, δ l i * D0 i) / n) :=
        mul_nonneg ha0 (sum_nonneg fun l hl => mul_nonneg (hq0 l (mem_range.1 hl))
          ((mul_nonneg hθ (sq_nonneg _)).trans (halign l (mem_range.1 hl))))
      rw [hinner, abs_neg, abs_of_nonneg hnn]
      calc c0 ^ 2 * η0 * (ζ * (θ * N ^ 2)) = a * (L * (ζ * (θ * N ^ 2))) := by rw [← hLa]; ring
        _ = a * ∑ _l ∈ range L, ζ * (θ * N ^ 2) := by simp
        _ ≤ _ := mul_le_mul_of_nonneg_left (sum_le_sum hg) ha0
    have h2 := hlow.trans (abs_avg_le S D0)
    rcases hN0.eq_or_lt with h0 | hpos
    · rw [← h0]
      simpa using nrm_nonneg S
    · nlinarith

end Core

/-! ### The alignment from small c0 -/

section Small

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ c ρ : ℝ} {n L : ℕ} {W : ℕ → Fin n → Fin n → ℝ} {u v : Fin n → ℝ}
  (R : ℕ → ℝ)

/-- One backward step: nrm (δ_(L−k−1) − δ_(L−k)) ≤ |c| B_d (|γ|/ρ) R_(L−k−1) nrm δ_(L−k), with the norm's gain read at
    the base stream's scale ρ ≤ r(x_(L−k−1)) and the block's own operator-norm bound. -/
lemma nrm_netDk_step_le (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hρ : 0 < ρ) {k : ℕ}
    (hR : 0 ≤ R (L - (k + 1)))
    (hW : Stab.OpNormLe (fun i j => W (L - (k + 1)) i j / Real.sqrt n) (R (L - (k + 1))))
    (hrr : ρ ≤ rr ε (netX act ε γ c W u (L - (k + 1)))) :
    nrm (fun i => netDk act dact dl ε γ c L W u v (k + 1) i - netDk act dact dl ε γ c L W u v k i)
      ≤ |c| * Bd * (|γ| / ρ) * R (L - (k + 1)) * nrm (netDk act dact dl ε γ c L W u v k) := by
  set x := netX act ε γ c W u (L - (k + 1))
  set δ := netDk act dact dl ε γ c L W u v k
  have e : (fun i => netDk act dact dl ε γ c L W u v (k + 1) i - δ i)
      = Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x :=
    funext fun i => by
      show (δ i + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x i) - δ i = _
      ring
  have h3 : nrm (branchGrad dact ε γ c (W (L - (k + 1))) x δ)
      ≤ |c| * Bd * nrm (Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) δ) := by
    refine nrm_le_mul (mul_nonneg (abs_nonneg c) hb.hBd) _ _ fun i => ?_
    unfold branchGrad
    rw [abs_mul, abs_mul]
    have := hb.bdd (nz ε γ x i)
    gcongr
  have h4 := nrm_linearT_le_R hW δ
  rw [abs_of_nonneg hR] at h4
  have h5 := nrm_vjp_le_sharp hε hρ γ (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x hrr
  have hK : 0 ≤ |γ| / ρ := by positivity
  have hBd := hb.hBd
  rw [e]
  calc _ ≤ |γ| / ρ * (|c| * Bd * (R (L - (k + 1)) * nrm δ)) :=
        h5.trans (mul_le_mul_of_nonneg_left (h3.trans
          (mul_le_mul_of_nonneg_left h4 (mul_nonneg (abs_nonneg c) hBd))) hK)
    _ = _ := by ring

/-- The backward signals telescope against δ_L: nrm (δ_(L−k) − δ_L) ≤ (exp(|c| B_d K Σ_{j<k} R_(L−1−j)) − 1) nrm δ_L,
    K = |γ|/ρ. -/
lemma nrm_netDk_sub_le (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hρ : 0 < ρ) (hR : ∀ l, 0 ≤ R l)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l))
    (hrr : ∀ l < L, ρ ≤ rr ε (netX act ε γ c W u l)) :
    ∀ k, k ≤ L → nrm (fun i => netDk act dact dl ε γ c L W u v k i - netDk act dact dl ε γ c L W u v 0 i)
      ≤ (Real.exp (|c| * Bd * (|γ| / ρ) * ∑ j ∈ range k, R (L - (j + 1))) - 1)
        * nrm (netDk act dact dl ε γ c L W u v 0) := by
  intro k
  set D0 := netDk act dact dl ε γ c L W u v 0
  have hN0 := nrm_nonneg D0
  have hBd := hb.hBd
  have hK : 0 ≤ |γ| / ρ := by positivity
  induction k with
  | zero =>
      intro _
      show nrm (fun i => D0 i - D0 i) ≤ _
      simp [nrm, Stab.ms]
  | succ k ih =>
      intro hk
      have hlt : L - (k + 1) < L := by omega
      have h1 := ih (Nat.le_of_succ_le hk)
      have hstep := nrm_netDk_step_le (u := u) (v := v) R hε hb hρ (hR _) (hW _ hlt)
        (hrr _ hlt)
      set δ := netDk act dact dl ε γ c L W u v k
      set b := |c| * Bd * (|γ| / ρ) * R (L - (k + 1)) with hb'
      set s := |c| * Bd * (|γ| / ρ) * ∑ j ∈ range k, R (L - (j + 1)) with hs
      have hb0 : 0 ≤ b := by have := hR (L - (k + 1)); positivity
      have hE : 1 ≤ Real.exp s := Real.one_le_exp (by have := sum_nonneg fun j (_ : j ∈ range k) => hR (L - (j + 1)); positivity)
      have hδ : nrm δ ≤ Real.exp s * nrm D0 := by
        have e : δ = fun i => D0 i + (δ i - D0 i) := funext fun i => by ring
        have := nrm_add_le D0 (fun i => δ i - D0 i)
        rw [← e] at this
        nlinarith
      have e : (fun i => netDk act dact dl ε γ c L W u v (k + 1) i - D0 i)
          = fun i => (netDk act dact dl ε γ c L W u v (k + 1) i - δ i) + (δ i - D0 i) :=
        funext fun i => by ring
      have h2 := nrm_add_le (fun i => netDk act dact dl ε γ c L W u v (k + 1) i - δ i) (fun i => δ i - D0 i)
      rw [← e] at h2
      have hexp : Real.exp (|c| * Bd * (|γ| / ρ) * ∑ j ∈ range (k + 1), R (L - (j + 1))) = Real.exp s * Real.exp b := by
        rw [← Real.exp_add, sum_range_succ, mul_add]
      rw [hexp]
      have hb1 := Real.add_one_le_exp b
      calc _ ≤ b * nrm δ + (Real.exp s - 1) * nrm D0 := h2.trans (add_le_add hstep h1)
        _ ≤ b * (Real.exp s * nrm D0) + (Real.exp s - 1) * nrm D0 := by gcongr
        _ = ((1 + b) * Real.exp s - 1) * nrm D0 := by ring
        _ ≤ (Real.exp s * Real.exp b - 1) * nrm D0 :=
            mul_le_mul_of_nonneg_right (by nlinarith [Real.exp_pos s]) hN0

/-- **The alignment from small c0** (c = c0/L, Σ_{l<L} R_l ≤ R̄ L, ρ ≤ r(x⁰_l)): for every block,
    ⟨δ_(l+1), δ_L⟩_n ≥ (2 − exp(c0 R̄ B_d K)) nrm(δ_L)², K = |γ|/ρ. Informative when c0 R̄ B_d K < log 2. -/
theorem align_of_small (hL : 0 < L) (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hρ : 0 < ρ)
    (hR : ∀ l, 0 ≤ R l) (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) {Rbar c0 : ℝ}
    (hRs : ∑ l ∈ range L, R l ≤ Rbar * L) (hc0 : 0 ≤ c0)
    (hrr : ∀ l < L, ρ ≤ rr ε (netX act ε γ (c0 / L) W u l)) :
    ∀ l < L, (2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ)))
        * nrm (netDk act dact dl ε γ (c0 / L) L W u v 0) ^ 2
      ≤ (∑ i, netDk act dact dl ε γ (c0 / L) L W u v (L - (l + 1)) i
          * netDk act dact dl ε γ (c0 / L) L W u v 0 i) / n := by
  intro l hl
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hRbar : 0 ≤ Rbar := by
    refine le_of_mul_le_mul_right ?_ hLpos
    simpa using (sum_nonneg fun l (_ : l ∈ range L) => hR l).trans hRs
  have hcL : |c0 / L| * L ≤ c0 := by
    rw [abs_of_nonneg (by positivity)]
    exact (div_mul_cancel₀ c0 hLpos.ne').le
  have hk : L - (l + 1) ≤ L := by omega
  set D0 := netDk act dact dl ε γ (c0 / L) L W u v 0 with hD0
  set δ := netDk act dact dl ε γ (c0 / L) L W u v (L - (l + 1)) with hδ
  have hBd := hb.hBd
  have hK : 0 ≤ |γ| / ρ := by positivity
  have hN0 := nrm_nonneg D0
  have hdiff := nrm_netDk_sub_le (u := u) (v := v) R hε hb hρ hR hW hrr (L - (l + 1)) hk
  have hx : |c0 / L| * Bd * (|γ| / ρ) * ∑ j ∈ range (L - (l + 1)), R (L - (j + 1))
      ≤ c0 * Rbar * Bd * (|γ| / ρ) := by
    have h1 := abs_mul_sum_le R hR (Nat.le_refl L) hRbar hcL hRs
    have h2 := sum_reflect_le R hR hk
    calc |c0 / L| * Bd * (|γ| / ρ) * ∑ j ∈ range (L - (l + 1)), R (L - (j + 1))
        ≤ |c0 / L| * Bd * (|γ| / ρ) * ∑ l ∈ range L, R l := by gcongr
      _ = Bd * (|γ| / ρ) * (|c0 / L| * ∑ l ∈ range L, R l) := by ring
      _ ≤ Bd * (|γ| / ρ) * (c0 * Rbar) := by gcongr
      _ = _ := by ring
  have hE := Real.exp_le_exp.2 hx
  have hsplit : (∑ i, δ i * D0 i) / n = nrm D0 ^ 2 + (∑ i, (δ i - D0 i) * D0 i) / n := by
    rw [nrm_sq]
    unfold Stab.ms
    rw [← add_div]
    congr 1
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have hcs := (abs_avg_le (fun i => δ i - D0 i) D0).trans (mul_le_mul_of_nonneg_right hdiff hN0)
  have h3 := neg_abs_le ((∑ i, (δ i - D0 i) * D0 i) / n)
  rw [hsplit]
  nlinarith [mul_le_mul_of_nonneg_right hE (sq_nonneg (nrm D0))]

/-- **The combined lower bound** (core ∘ `align_of_small`): with c0 R̄ B_d (|γ|/ρ) < log 2, μ ≤ |ℓ'(f)| and ν ≤ nrm v,
    each own update is at least c0²η0 ζ θ μ ν/L and their sum at least c0²η0 ζ θ μ ν, θ = 2 − exp(c0 R̄ B_d K). -/
theorem oneStep_lower_alpha_one_small (hL : 0 < L) (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hρ : 0 < ρ)
    (hR : ∀ l, 0 ≤ R l) (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) {Rbar c0 η0 μ ν ζ : ℝ}
    (hRs : ∑ l ∈ range L, R l ≤ Rbar * L) (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0)
    (hrr : ∀ l < L, ρ ≤ rr ε (netX act ε γ (c0 / L) W u l))
    (hsmall : c0 * Rbar * Bd * (|γ| / ρ) < Real.log 2) (hν0 : 0 ≤ ν) (hζ0 : 0 ≤ ζ)
    (hμ : μ ≤ |dl (netOut act ε γ (c0 / L) L W u v)|) (hν : ν ≤ nrm v)
    (hζ : ∀ l < L, ζ ≤ ipBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l) :
    (∀ l < L, c0 ^ 2 * η0 * ζ * (2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ))) * μ * ν / L
        ≤ nrm (ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l)) ∧
    c0 ^ 2 * η0 * ζ * (2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ))) * μ * ν
      ≤ nrm (fun i => ∑ l ∈ range L, ownBlk act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v l i) := by
  have hθ : 0 ≤ 2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ)) := by
    have := Real.exp_lt_exp.2 hsmall
    rw [Real.exp_log (by norm_num)] at this
    linarith
  obtain ⟨h1, h2⟩ := oneStep_lower_alpha_one hL hη0 hθ hζ0
    (align_of_small R hL hε hb hρ hR hW hRs hc0 hrr) hζ
  have hN : μ * ν ≤ nrm (netDk act dact dl ε γ (c0 / L) L W u v 0) := by
    have e : netDk act dact dl ε γ (c0 / L) L W u v 0
        = fun i => dl (netOut act ε γ (c0 / L) L W u v) * v i := rfl
    rw [e, nrm_smul]
    exact mul_le_mul hμ hν hν0 (abs_nonneg _)
  have hc : 0 ≤ c0 ^ 2 * η0 * ζ * (2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ))) := by positivity
  refine ⟨fun l hl => ?_, ?_⟩
  · refine le_trans ?_ (h1 l hl)
    rw [mul_assoc _ μ ν]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hN hc) (Nat.cast_nonneg L)
  · refine le_trans ?_ h2
    rw [mul_assoc _ μ ν]
    exact mul_le_mul_of_nonneg_left hN hc

end Small

end TensorEngine.DepthRay
