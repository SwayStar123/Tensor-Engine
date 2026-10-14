/- One SGD step of the executed PRE-NORM residual network, with the norm's gain read at the stream's OWN scale instead of the
   worst case 1/sqrt(eps) of `OneStep.lean` (which is astronomically loose at the engine's eps = 1e-12).

   The norm's Jacobian at x has gain <= 2|gamma|/r(x), r(x) = sqrt(ms x + eps) >= nrm x. Only the BASE stream x^0_l (the
   network before the step) needs a lower bound: with rho > 0 and rho <= r(x^0_l) for every l < L,
     nrm (nz y - nz x^0_l) <= (2|gamma|/rho) nrm (y - x^0_l)   for EVERY y (the stepped stream needs no lower bound), and
     nrm (rmsnormGainVjp g x^0_l) <= (2|gamma|/rho) nrm g.
   K := 2|gamma|/rho is therefore uniform in eps >= 0 (eps = 0 included). The lower bound comes from the embedding: on the
   operator-norm event nrm (x_(l+1) - x_l) <= 8|c| A |gamma| (the norm bounds the branch input), so
   nrm x_l >= nrm u - 8 |c| A |gamma| l >= nrm u - 8 S A |gamma| for |c| L <= S: a stated condition of the embedding's scale
   against the branch multiplier (`oneStep_uniform_scaled`, `oneStep_alpha1_scaled`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.OneStep

open Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_le_mul nrm_sub_le
  nrm_linear_le nrm_linearT_le gronwall pow_le_exp_mul Bounds nrm_act_le nrm_act_sub_le ms_nonneg')

section Facts0

variable {n : ℕ} {ε : ℝ}

lemma nrm_le_rr0 (hε : 0 ≤ ε) (x : Fin n → ℝ) : nrm x ≤ rr ε x :=
  Real.sqrt_le_sqrt (by linarith)

lemma rr_nonneg (ε : ℝ) (x : Fin n → ℝ) : 0 ≤ rr ε x := Real.sqrt_nonneg _

lemma rr_sq0 (hε : 0 ≤ ε) (x : Fin n → ℝ) : rr ε x ^ 2 = Stab.ms x + ε :=
  Real.sq_sqrt (by linarith [ms_nonneg' x])

/-- (i) for every eps >= 0 and every x: nrm (nz x) <= |gamma| (if r(x) = 0 then x = 0 and nz x = 0). -/
theorem nrm_nz_le0 (hε : 0 ≤ ε) (γ : ℝ) (x : Fin n → ℝ) : nrm (nz ε γ x) ≤ |γ| := by
  have e : nz ε γ x = fun i => (γ / rr ε x) * x i := funext (nz_apply ε γ x)
  by_cases hp : 0 < rr ε x
  · have h := nrm_le_rr0 hε x
    rw [e, nrm_smul, abs_div, abs_of_pos hp]
    calc |γ| / rr ε x * nrm x ≤ |γ| / rr ε x * rr ε x := by gcongr
      _ = |γ| := by field_simp
  · have h0 : rr ε x = 0 := le_antisymm (not_lt.1 hp) (rr_nonneg ε x)
    rw [e, nrm_smul, h0]
    simp

/-- |r(x) - r(y)| <= nrm (x - y), for eps >= 0 and all x, y. -/
lemma abs_rr_sub_le0 (hε : 0 ≤ ε) (x y : Fin n → ℝ) : |rr ε x - rr ε y| ≤ nrm (fun i => x i - y i) := by
  have hx := rr_nonneg ε x
  have hy := rr_nonneg ε y
  rcases (add_nonneg hx hy).eq_or_lt with h0 | hpos
  · have hx0 : rr ε x = 0 := by linarith
    have hy0 : rr ε y = 0 := by linarith
    rw [hx0, hy0]
    simpa using nrm_nonneg _
  have hms : Stab.ms x - Stab.ms y = (∑ i, (x i - y i) * (x i + y i)) / n := by
    unfold Stab.ms
    rw [← sub_div, ← Finset.sum_sub_distrib]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  have h1 : |Stab.ms x - Stab.ms y| ≤ nrm (fun i => x i - y i) * (rr ε x + rr ε y) := by
    rw [hms]
    refine (abs_avg_le _ _).trans ?_
    have h2 : nrm (fun i => x i + y i) ≤ nrm x + nrm y := nrm_add_le x y
    exact mul_le_mul_of_nonneg_left (h2.trans (add_le_add (nrm_le_rr0 hε x) (nrm_le_rr0 hε y))) (nrm_nonneg _)
  have h3 : (rr ε x - rr ε y) * (rr ε x + rr ε y) = Stab.ms x - Stab.ms y := by
    have : (rr ε x - rr ε y) * (rr ε x + rr ε y) = rr ε x ^ 2 - rr ε y ^ 2 := by ring
    rw [this, rr_sq0 hε, rr_sq0 hε]
    ring
  have h4 : |rr ε x - rr ε y| * (rr ε x + rr ε y) = |Stab.ms x - Stab.ms y| := by
    rw [← h3, abs_mul, abs_of_pos hpos]
  exact le_of_mul_le_mul_right (h4 ▸ h1) hpos

/-- (ii, scaled) With a lower bound rho <= r(x) on the BASE point only, the norm is (2|gamma|/rho)-Lipschitz at x for
    the root mean square, against every y. -/
theorem nrm_nz_sub_le_rho (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (γ : ℝ) (x y : Fin n → ℝ) (hx : ρ ≤ rr ε x) :
    nrm (fun i => nz ε γ y i - nz ε γ x i) ≤ 2 * |γ| / ρ * nrm (fun i => y i - x i) := by
  have hxp : 0 < rr ε x := lt_of_lt_of_le hρ hx
  have hy := rr_nonneg ε y
  set p := nrm (fun i => y i - x i) with hp
  have hp0 : 0 ≤ p := nrm_nonneg _
  have e : (fun i => nz ε γ y i - nz ε γ x i)
      = fun i => ((γ / rr ε x) * (y i - x i) + (γ * (1 / rr ε y - 1 / rr ε x)) * y i) := by
    funext i
    rw [nz_apply, nz_apply]
    ring
  have h1 := nrm_add_le (fun i => (γ / rr ε x) * (y i - x i)) (fun i => (γ * (1 / rr ε y - 1 / rr ε x)) * y i)
  rw [nrm_smul, nrm_smul] at h1
  have hd : |1 / rr ε y - 1 / rr ε x| * nrm y ≤ p / ρ := by
    rcases hy.eq_or_lt with hy0 | hyp
    · have : nrm y ≤ 0 := by
        have := nrm_le_rr0 hε y
        linarith
      have h0 : nrm y = 0 := le_antisymm this (nrm_nonneg y)
      rw [h0, mul_zero]
      positivity
    · have e1 : 1 / rr ε y - 1 / rr ε x = (rr ε x - rr ε y) / (rr ε x * rr ε y) := by
        field_simp
      rw [e1, abs_div, abs_of_pos (mul_pos hxp hyp)]
      have hr : |rr ε x - rr ε y| ≤ p := by
        have := abs_rr_sub_le0 hε y x
        rwa [abs_sub_comm] at this
      calc |rr ε x - rr ε y| / (rr ε x * rr ε y) * nrm y ≤ p / (rr ε x * rr ε y) * rr ε y :=
            mul_le_mul (div_le_div_of_nonneg_right hr (mul_pos hxp hyp).le) (nrm_le_rr0 hε y) (nrm_nonneg _)
              (by positivity)
        _ = p / rr ε x := by field_simp
        _ ≤ p / ρ := div_le_div_of_nonneg_left hp0 hρ hx
  have hA : |γ / rr ε x| * p ≤ |γ| / ρ * p := by
    rw [abs_div, abs_of_pos hxp]
    gcongr
  have hB : |γ * (1 / rr ε y - 1 / rr ε x)| * nrm y ≤ |γ| * (p / ρ) := by
    rw [abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left hd (abs_nonneg γ)
  rw [e]
  calc _ ≤ |γ / rr ε x| * p + |γ * (1 / rr ε y - 1 / rr ε x)| * nrm y := h1
    _ ≤ |γ| / ρ * p + |γ| * (p / ρ) := add_le_add hA hB
    _ = 2 * |γ| / ρ * p := by ring

/-- (iii, scaled) The executed norm backward at a point with r(x) >= rho is (2|gamma|/rho)-bounded. -/
theorem nrm_vjp_le_rho (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (γ : ℝ) (g x : Fin n → ℝ) (hxρ : ρ ≤ rr ε x) :
    nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ 2 * |γ| / ρ * nrm g := by
  have hx : 0 < rr ε x := lt_of_lt_of_le hρ hxρ
  have hxr := nrm_le_rr0 hε x
  have hx0 := nrm_nonneg x
  have hg0 := nrm_nonneg g
  set r := rr ε x with hr
  set s : ℝ := -(γ * ((∑ j, g j * x j) / n) / r ^ 3) with hsdef
  have e : Ops.rmsnormGainVjp ε (fun _ => γ) g x = fun i => (γ / r) * g i + s * x i :=
    funext (vjp_apply ε γ g x)
  have h1 := nrm_add_le (fun i => (γ / r) * g i) (fun i => s * x i)
  rw [nrm_smul, nrm_smul] at h1
  have hA : |γ / r| * nrm g ≤ |γ| / ρ * nrm g := by
    rw [abs_div, abs_of_pos hx]
    gcongr
  have hs1 : |s| = |γ| * |(∑ j, g j * x j) / n| / r ^ 3 := by
    rw [hsdef, abs_neg, abs_div, abs_mul, abs_of_pos (pow_pos hx 3)]
  have hs2 : |s| * nrm x ≤ |γ| * nrm g / r := by
    have h3 := abs_avg_le g x
    have hr3 : 0 < r ^ 3 := pow_pos hx 3
    rw [hs1, div_mul_eq_mul_div, div_le_div_iff₀ hr3 hx]
    have h4 : |γ| * |(∑ j, g j * x j) / n| ≤ |γ| * (nrm g * nrm x) :=
      mul_le_mul_of_nonneg_left h3 (abs_nonneg γ)
    have h5 : nrm x * nrm x ≤ r * r := mul_self_le_mul_self hx0 hxr
    have h6 : 0 ≤ |γ| := abs_nonneg γ
    calc |γ| * |(∑ j, g j * x j) / n| * nrm x * r
        ≤ |γ| * (nrm g * nrm x) * nrm x * r := by gcongr
      _ = |γ| * nrm g * (nrm x * nrm x) * r := by ring
      _ ≤ |γ| * nrm g * (r * r) * r := by gcongr
      _ = |γ| * nrm g * r ^ 3 := by ring
  have hB : |s| * nrm x ≤ |γ| / ρ * nrm g := by
    refine hs2.trans ?_
    rw [div_mul_eq_mul_div, div_le_div_iff₀ hx hρ]
    calc |γ| * nrm g * ρ ≤ |γ| * nrm g * r := by gcongr
      _ = |γ| * nrm g * r := rfl
  rw [e]
  calc _ ≤ |γ / r| * nrm g + |s| * nrm x := h1
    _ ≤ |γ| / ρ * nrm g + |γ| / ρ * nrm g := add_le_add hA hB
    _ = 2 * |γ| / ρ * nrm g := by ring

end Facts0

section Abs

variable {act dact dl : ℝ → ℝ} {ε γ c ηu ηW ηv : ℝ} {L : ℕ} {n : ℕ} {A Bd Bl K : ℝ}
variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- The norm's gain at the base stream: at every block's input x^0_l (l < L) the norm is K-Lipschitz against every y and
    its backward map is K-bounded. -/
def BaseGain (act : ℝ → ℝ) (ε γ c K : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u : Fin n → ℝ) : Prop :=
  ∀ l, l < L →
    (∀ y : Fin n → ℝ, nrm (fun i => nz ε γ y i - nz ε γ (netX act ε γ c W u l) i)
        ≤ K * nrm (fun i => y i - netX act ε γ c W u l i)) ∧
    (∀ g : Fin n → ℝ, nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g (netX act ε γ c W u l)) ≤ K * nrm g)

/-- The branch input has root mean square at most A |gamma| for every eps >= 0. -/
lemma nrm_branch_le0 (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (x : Fin n → ℝ) :
    nrm (fun j => act (nz ε γ x j)) ≤ A * |γ| :=
  (nrm_act_le hb (nz ε γ x)).trans (mul_le_mul_of_nonneg_left (nrm_nz_le0 hε γ x) hb.hA)

/-- The base stream's scale along depth, from below: nrm x_l >= nrm u - 8 |c| A |gamma| l. -/
theorem nrm_netX_ge (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    ∀ l, l ≤ L → nrm u - 8 * |c| * A * |γ| * l ≤ nrm (netX act ε γ c W u l) := by
  intro l
  induction l with
  | zero => intro _; simp [netX]
  | succ l ih =>
      intro hl
      have h1 := ih (Nat.le_of_succ_le hl)
      have e : netX act ε γ c W u l = fun i => netX act ε γ c W u (l + 1) i
          - c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i := by
        funext i
        rw [netX_succ_apply act ε γ c W u l i]
        ring
      have h2 := nrm_sub_le (netX act ε γ c W u (l + 1)) (fun i => c * Ops.linear (1 / Real.sqrt n) (W l)
        (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i)
      rw [nrm_smul] at h2
      have h3 := nrm_linear_le (hW l (Nat.lt_of_succ_le hl))
        (fun j => act (nz ε γ (netX act ε γ c W u l) j))
      have h4 := nrm_branch_le0 (γ := γ) hε hb (netX act ε γ c W u l)
      have h5 : |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l)
          (fun j => act (nz ε γ (netX act ε γ c W u l) j))) ≤ |c| * (8 * (A * |γ|)) :=
        mul_le_mul_of_nonneg_left (h3.trans (by gcongr)) (abs_nonneg c)
      rw [← e] at h2
      push_cast
      nlinarith

/-- Backward: nrm delta_(L-k) <= (1 + 8 |c| B_d K)^k B_l nrm v when the norm backward is K-bounded at the base stream. -/
theorem nrm_netDk_le_abs (hK0 : 0 ≤ K) (hg : BaseGain act ε γ c K L W u) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k)
      ≤ (1 + 8 * |c| * Bd * K) ^ k * (Bl * nrm v) := by
  intro k
  have hK : 0 ≤ K := hK0
  induction k with
  | zero =>
      intro _
      have : netDk act dact dl ε γ c L W u v 0 = fun i => dl (netOut act ε γ c L W u v) * v i := rfl
      rw [this, nrm_smul]
      simpa using mul_le_mul_of_nonneg_right (hb.bddl _) (nrm_nonneg v)
  | succ k ih =>
      intro hk
      have h1 := ih (Nat.le_of_succ_le hk)
      have hlt : L - (k + 1) < L := by omega
      set x := netX act ε γ c W u (L - (k + 1)) with hx
      set δ := netDk act dact dl ε γ c L W u v k with hδ
      have e : netDk act dact dl ε γ c L W u v (k + 1) = fun i => δ i
          + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x i := rfl
      have h2 := nrm_add_le δ (Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x)
      have h3 : nrm (branchGrad dact ε γ c (W (L - (k + 1))) x δ)
          ≤ |c| * Bd * nrm (Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) δ) := by
        refine nrm_le_mul (mul_nonneg (abs_nonneg c) hb.hBd) _ _ fun i => ?_
        unfold branchGrad
        rw [abs_mul, abs_mul]
        have := hb.bdd (nz ε γ x i)
        gcongr
      have h4 := nrm_linearT_le (hW _ hlt) δ
      have h5 := (hg (L - (k + 1)) hlt).2 (branchGrad dact ε γ c (W (L - (k + 1))) x δ)
      have hBl' : 0 ≤ (1 + 8 * |c| * Bd * K) ^ k * (Bl * nrm v) := by
        have := hb.hBd
        have := hb.hBl
        have := nrm_nonneg v
        positivity
      have h6 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x)
          ≤ K * (|c| * Bd * (8 * nrm δ)) :=
        h5.trans (mul_le_mul_of_nonneg_left (h3.trans
          (mul_le_mul_of_nonneg_left h4 (mul_nonneg (abs_nonneg c) hb.hBd))) hK)
      rw [e]
      calc _ ≤ nrm δ + K * (|c| * Bd * (8 * nrm δ)) := h2.trans (add_le_add le_rfl h6)
        _ = (1 + 8 * |c| * Bd * K) * nrm δ := by ring
        _ ≤ (1 + 8 * |c| * Bd * K)
              * ((1 + 8 * |c| * Bd * K) ^ k * (Bl * nrm v)) := by
            gcongr
            have := hb.hBd
            positivity
        _ = _ := by ring


/-! ### One step -/

/-- **One SGD step moves the pre-norm stream by a bounded amount, with the norm's gain read at the base stream.**
    On weights whose blocks have ||W_l/sqrt n|| <= 8, eps >= 0, K a bound of the norm's Lipschitz constant and of its
    backward map at the base stream (`BaseGain`), D = (1 + 8|c| B_d K)^L B_l nrm v, rho = 1 + 8|c| A K,
    kappa = |c|(|eta_W||c|)(A A gamma^2) D: nrm (x_L^1 - x_L^0) <= rho^L (|eta_u| D + L kappa). -/
theorem oneStep_stream_abs (hε : 0 ≤ ε) (hK0 : 0 ≤ K) (hg : BaseGain act ε γ c K L W u)
    (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ (1 + 8 * |c| * A * K) ^ L
        * (|ηu| * ((1 + 8 * |c| * Bd * K) ^ L * (Bl * nrm v))
          + L * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2)
            * ((1 + 8 * |c| * Bd * K) ^ L * (Bl * nrm v)))) := by
  set st := netStep act dact dl ε γ c L ηu ηW ηv (u, W, v) with hst
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hK : 0 ≤ K := hK0
  set D := (1 + 8 * |c| * Bd * K) ^ L * (Bl * nrm v) with hDdef
  set κ := |c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D with hκdef
  have hb2 : 1 ≤ 1 + 8 * |c| * Bd * K := by
    have := mul_nonneg (mul_nonneg (abs_nonneg c) hBd) hK
    nlinarith
  have hD0 : 0 ≤ D := by
    have := nrm_nonneg v
    positivity
  have hκ0 : 0 ≤ κ := by positivity
  have hD : ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k) ≤ D := fun k hk =>
    (nrm_netDk_le_abs W u v hK0 hg hb hW k hk).trans
      (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hb2 hk) (mul_nonneg hBl (nrm_nonneg v)))
  set a : ℕ → ℝ := fun l => nrm (fun i => netX act ε γ c st.2.1 st.1 l i - netX act ε γ c W u l i) with ha
  have ha0 : a 0 ≤ |ηu| * D := by
    have e : (fun i => netX act ε γ c st.2.1 st.1 0 i - netX act ε γ c W u 0 i)
        = fun i => (-ηu) * netDk act dact dl ε γ c L W u v L i := by
      funext i
      show st.1 i - u i = _
      rw [hst, step_u]
      ring
    show nrm (fun i => netX act ε γ c st.2.1 st.1 0 i - netX act ε γ c W u 0 i) ≤ _
    rw [e, nrm_smul, abs_neg]
    exact mul_le_mul_of_nonneg_left (hD L le_rfl) (abs_nonneg _)
  have hrec : ∀ l, l < L → a (l + 1) ≤ (1 + 8 * |c| * A * K) * a l + κ := by
    intro l hl
    set x0 := netX act ε γ c W u l with hx0
    set x1 := netX act ε γ c st.2.1 st.1 l with hx1
    set z0 : Fin n → ℝ := fun j => act (nz ε γ x0 j) with hz0
    set z1 : Fin n → ℝ := fun j => act (nz ε γ x1 j) with hz1
    set δ := netDk act dact dl ε γ c L W u v (L - (l + 1)) with hδ
    set ip := (∑ j, act (nz ε γ x0 j) * act (nz ε γ x1 j)) / n with hip
    set Δ : Fin n → ℝ := fun i => x1 i - x0 i with hΔ
    have e : (fun i => netX act ε γ c st.2.1 st.1 (l + 1) i - netX act ε γ c W u (l + 1) i)
        = fun i => (Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
            + (-(c * (ηW * c * ip))) * δ i := by
      funext i
      rw [stream_diff W u v st hst l i]
      simp only [hΔ, hz0, hz1, hx0, hx1, hip, hδ]
      ring
    have h1 := nrm_add_le (fun i => Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
      (fun i => (-(c * (ηW * c * ip))) * δ i)
    have h2 := nrm_add_le Δ (fun i => c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
    rw [nrm_smul] at h1 h2
    have h3 := nrm_linear_le (hW l hl) (fun j => z1 j - z0 j)
    have h4 : nrm (fun j => z1 j - z0 j) ≤ A * nrm (fun i => nz ε γ x1 i - nz ε γ x0 i) :=
      nrm_act_sub_le hb (nz ε γ x1) (nz ε γ x0)
    have h5 : nrm (fun i => nz ε γ x1 i - nz ε γ x0 i) ≤ K * a l := (hg l hl).1 x1
    have hz0n : nrm z0 ≤ A * |γ| := nrm_branch_le0 hε hb x0
    have hz1n : nrm z1 ≤ A * |γ| := nrm_branch_le0 hε hb x1
    have hip1 : |ip| ≤ nrm z0 * nrm z1 := abs_avg_le z0 z1
    have hip2 : |ip| ≤ A * A * γ ^ 2 := by
      have h6 : (A * |γ|) * (A * |γ|) = A * A * γ ^ 2 := by
        have := abs_mul_abs_self γ
        calc (A * |γ|) * (A * |γ|) = A * A * (|γ| * |γ|) := by ring
          _ = A * A * γ ^ 2 := by rw [this]; ring
      rw [← h6]
      exact hip1.trans (mul_le_mul hz0n hz1n (nrm_nonneg _) (by positivity))
    have hδn : nrm δ ≤ D := hD _ (by omega)
    have hcoef : |-(c * (ηW * c * ip))| = |c| * (|ηW| * |c|) * |ip| := by
      rw [abs_neg, abs_mul, abs_mul, abs_mul]
      ring
    show nrm (fun i => netX act ε γ c st.2.1 st.1 (l + 1) i - netX act ε γ c W u (l + 1) i) ≤ _
    rw [e]
    have hlin : |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j))
        ≤ |c| * (8 * (A * (K * a l))) := by
      refine mul_le_mul_of_nonneg_left (h3.trans ?_) (abs_nonneg c)
      exact mul_le_mul_of_nonneg_left (h4.trans (mul_le_mul_of_nonneg_left h5 hA)) (by norm_num)
    have hown : |-(c * (ηW * c * ip))| * nrm δ ≤ κ := by
      rw [hcoef]
      have hc0 : 0 ≤ |c| * (|ηW| * |c|) := by positivity
      calc |c| * (|ηW| * |c|) * |ip| * nrm δ
          ≤ |c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D :=
            mul_le_mul (mul_le_mul_of_nonneg_left hip2 hc0) hδn (nrm_nonneg _)
              (mul_nonneg hc0 (by positivity))
        _ = κ := rfl
    calc nrm (fun i => (Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
            + (-(c * (ηW * c * ip))) * δ i)
        ≤ nrm (fun i => Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
            + |-(c * (ηW * c * ip))| * nrm δ := h1
      _ ≤ (nrm Δ + |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j)))
            + |-(c * (ηW * c * ip))| * nrm δ := by gcongr
      _ ≤ (a l + |c| * (8 * (A * (K * a l)))) + κ := by
            gcongr
      _ = (1 + 8 * |c| * A * K) * a l + κ := by ring
  have hρ : 1 ≤ 1 + 8 * |c| * A * K := by
    have := mul_nonneg (mul_nonneg (abs_nonneg c) hA) hK
    linarith
  have hg := gronwall hρ hκ0 a L hrec L le_rfl
  calc nrm (fun i => netX act ε γ c st.2.1 st.1 L i - netX act ε γ c W u L i) = a L := rfl
    _ ≤ (1 + 8 * |c| * A * K) ^ L * (a 0 + L * κ) := hg
    _ ≤ (1 + 8 * |c| * A * K) ^ L * (|ηu| * D + L * κ) := by
        gcongr


/-- **Uniform bound with the norm's gain read at the base stream.** If |c| L <= S and |c|(|eta_W||c|) L <= Theta then
    nrm (x_L^1 - x_L^0) <= exp(8 S A K) ((|eta_u| + Theta A A gamma^2) exp(8 S B_d K) B_l nrm v). -/
theorem oneStep_uniform_abs (hε : 0 ≤ ε) (hK0 : 0 ≤ K) (hg : BaseGain act ε γ c K L W u)
    (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    {S Θ : ℝ} (hS : |c| * L ≤ S) (hΘ : |c| * (|ηW| * |c|) * L ≤ Θ) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ Real.exp (8 * S * A * K)
        * ((|ηu| + Θ * (A * A * γ ^ 2))
          * (Real.exp (8 * S * Bd * K) * (Bl * nrm v))) := by
  have h := oneStep_stream_abs (K := K) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv) (act := act) (dact := dact) (dl := dl)
    (L := L) (γ := γ) W u v hε hK0 hg hb hW
  refine h.trans ?_
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hc0 := abs_nonneg c
  have hK : 0 ≤ K := hK0
  have hS0 : 0 ≤ S := (mul_nonneg hc0 (Nat.cast_nonneg L)).trans hS
  have hΘ0 : 0 ≤ Θ :=
    (mul_nonneg (mul_nonneg hc0 (mul_nonneg (abs_nonneg ηW) hc0)) (Nat.cast_nonneg L)).trans hΘ
  set D := (1 + 8 * |c| * Bd * K) ^ L * (Bl * nrm v) with hD
  set D' := Real.exp (8 * S * Bd * K) * (Bl * nrm v) with hD'
  have hv0 := nrm_nonneg v
  have hDD : D ≤ D' := by
    refine mul_le_mul_of_nonneg_right ((pow_le_exp_mul (by positivity) L).trans (Real.exp_le_exp.2 ?_))
      (mul_nonneg hBl hv0)
    have : (L : ℝ) * (8 * |c| * Bd * K) = 8 * (|c| * L) * Bd * K := by ring
    rw [this]
    have h1 : 8 * (|c| * L) * Bd * K ≤ 8 * S * Bd * K := by gcongr
    exact h1
  have hD0 : 0 ≤ D := by positivity
  have hρ : (1 + 8 * |c| * A * K) ^ L ≤ Real.exp (8 * S * A * K) := by
    refine (pow_le_exp_mul (by positivity) L).trans (Real.exp_le_exp.2 ?_)
    have : (L : ℝ) * (8 * |c| * A * K) = 8 * (|c| * L) * A * K := by ring
    rw [this]
    gcongr
  have hκ : (|ηu| * D + L * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D))
      ≤ (|ηu| + Θ * (A * A * γ ^ 2)) * D' := by
    have e : (L : ℝ) * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D)
        = (|c| * (|ηW| * |c|) * L) * (A * A * γ ^ 2) * D := by ring
    rw [e]
    have h1 : (|c| * (|ηW| * |c|) * L) * (A * A * γ ^ 2) * D ≤ Θ * (A * A * γ ^ 2) * D := by gcongr
    have h2 : Θ * (A * A * γ ^ 2) * D ≤ Θ * (A * A * γ ^ 2) * D' := by gcongr
    calc |ηu| * D + (|c| * (|ηW| * |c|) * L) * (A * A * γ ^ 2) * D
        ≤ |ηu| * D' + Θ * (A * A * γ ^ 2) * D' := add_le_add (by gcongr) (h1.trans h2)
      _ = (|ηu| + Θ * (A * A * γ ^ 2)) * D' := by ring
  exact mul_le_mul hρ hκ (by positivity) (Real.exp_pos _).le


/-- **Scaled uniform bound.** With rho > 0 and rho <= nrm (x^0_l) for every block input of the base stream (so the norm's
    divisor r(x^0_l) >= rho), eps >= 0 (eps = 0 allowed), |c| L <= S, |c|(|eta_W||c|) L <= Theta and K = 2|gamma|/rho:
    nrm (x_L^1 - x_L^0) <= exp(8 S A K) ((|eta_u| + Theta A A gamma^2) exp(8 S B_d K) B_l nrm v).
    No dependence on L, n, nrm u or eps. -/
theorem oneStep_uniform_scaled (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    (hbase : ∀ l, l < L → ρ ≤ nrm (netX act ε γ c W u l))
    {S Θ : ℝ} (hS : |c| * L ≤ S) (hΘ : |c| * (|ηW| * |c|) * L ≤ Θ) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ Real.exp (8 * S * A * (2 * |γ| / ρ))
        * ((|ηu| + Θ * (A * A * γ ^ 2))
          * (Real.exp (8 * S * Bd * (2 * |γ| / ρ)) * (Bl * nrm v))) := by
  have hg : BaseGain act ε γ c (2 * |γ| / ρ) L W u := fun l hl =>
    ⟨fun y => nrm_nz_sub_le_rho hε hρ γ _ y ((hbase l hl).trans (nrm_le_rr0 hε _)),
      fun g => nrm_vjp_le_rho hε hρ γ g _ ((hbase l hl).trans (nrm_le_rr0 hε _))⟩
  exact oneStep_uniform_abs (K := 2 * |γ| / ρ) W u v hε (by positivity) hg hb hW hS hΘ

/-- **The scale condition from the embedding.** If nrm u >= rho + 8 S A |gamma| (S >= |c| L), then the base stream's block
    inputs satisfy rho <= nrm (x^0_l) on the operator-norm event, and the scaled bound holds. -/
theorem oneStep_uniform_embed (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    {S Θ : ℝ} (hS : |c| * L ≤ S) (hΘ : |c| * (|ηW| * |c|) * L ≤ Θ) (hu : ρ + 8 * S * A * |γ| ≤ nrm u) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ Real.exp (8 * S * A * (2 * |γ| / ρ))
        * ((|ηu| + Θ * (A * A * γ ^ 2))
          * (Real.exp (8 * S * Bd * (2 * |γ| / ρ)) * (Bl * nrm v))) := by
  refine oneStep_uniform_scaled W u v hε hρ hb hW (fun l hl => ?_) hS hΘ
  have h1 := nrm_netX_ge (c := c) (γ := γ) W u hε hb hW l hl.le
  have hA := hb.hA
  have hlL : (l : ℝ) ≤ L := by exact_mod_cast hl.le
  have h2 : |c| * l ≤ S := (mul_le_mul_of_nonneg_left hlL (abs_nonneg c)).trans hS
  have h3 : 0 ≤ A * |γ| := mul_nonneg hA (abs_nonneg γ)
  nlinarith [mul_le_mul_of_nonneg_left h2 h3]

/-- **The alpha = 1 rule, scaled.** For c = c0 L^(-1), eta_W = eta0 L, eta_u = eta0 (any eta_v, L >= 1), eps >= 0, rho > 0 and
    nrm u >= rho + 8 c0 A |gamma|, with K = 2|gamma|/rho:
    nrm (x_L^1 - x_L^0) <= exp(8 c0 A K) ((eta0 + c0^2 eta0 A A gamma^2) exp(8 c0 B_d K) B_l nrm v). -/
theorem oneStep_alpha1_scaled (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    {c0 η0 : ℝ} (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) (hL : 1 ≤ L)
    (hc : c = c0 * (L : ℝ) ^ (-(1 : ℝ))) (hηW : ηW = η0 * L) (hηu : ηu = η0)
    (hu : ρ + 8 * c0 * A * |γ| ≤ nrm u) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ Real.exp (8 * c0 * A * (2 * |γ| / ρ))
        * ((η0 + c0 ^ 2 * η0 * (A * A * γ ^ 2))
          * (Real.exp (8 * c0 * Bd * (2 * |γ| / ρ)) * (Bl * nrm v))) := by
  subst hηu
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hcabs : |c| = c0 * (L : ℝ)⁻¹ := by
    rw [hc, Real.rpow_neg_one, abs_of_nonneg (by positivity)]
  have hcL : |c| * L = c0 := by
    rw [hcabs]
    field_simp
  have hηWabs : |ηW| = ηu * L := by
    rw [hηW, abs_of_nonneg (by positivity)]
  have hS : |c| * L ≤ c0 := hcL.le
  have hΘ : |c| * (|ηW| * |c|) * L ≤ c0 ^ 2 * ηu := by
    have : |c| * (|ηW| * |c|) * L = (|c| * L) * (|c| * L) * ηu := by
      rw [hηWabs]
      ring
    rw [this, hcL]
    exact le_of_eq (by ring)
  have h := oneStep_uniform_embed W u v hε hρ hb hW (γ := γ) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv) hS hΘ hu
  rwa [abs_of_nonneg hη0] at h

end Abs

end TensorEngine.Programs.PreNorm
