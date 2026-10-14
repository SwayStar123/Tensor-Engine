/- One SGD step of the executed PRE-NORM residual network moves the stream by an amount bounded uniformly in depth when
   the engine's depth exponents are used (alpha = 1): a deterministic finite-width estimate on the event that every block
   has operator norm ||W_l/sqrt n|| <= 8 (the analog of `ResNet.oneStep_stream` / `oneStep_uniform`).

   Notation: nrm v = sqrt(ms v), eps > 0, r(x) = sqrt(ms x + eps), so nz x = gamma x / r(x), nrm x <= r(x), and
   K = 2 |gamma| / sqrt eps. The norm makes the branch input bounded and Lipschitz independently of the stream's size:
     (i)   nrm (nz x) <= |gamma|,
     (ii)  nrm (nz x - nz y) <= K nrm (x - y),
     (iii) nrm (rmsnormGainVjp eps gamma g x) <= K nrm g.
   With z_l = act (nz x_l) the one-step recursion for Delta_l = x^1_l - x^0_l is
     Delta_(l+1) = Delta_l + c (W_l (z^1_l - z^0_l)/sqrt n) - c (eta_W c <z^0_l, z^1_l>_n) delta_(l+1),
   with nrm z <= A |gamma|, hence |<z^0, z^1>_n| <= (A |gamma|)^2 with NO dependence on the size of the stream, and
     nrm Delta_(l+1) <= (1 + 8 |c| A K) nrm Delta_l + |c| (|eta_W| |c|) (A A gamma^2) D. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.PreNormLimit.Step
import TensorEngine.Proofs.ResidualLimit.OneStep

open Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_le_mul nrm_sub_le
  nrm_linear_le nrm_linearT_le gronwall pow_le_exp_mul Bounds nrm_act_le nrm_act_sub_le ms_nonneg')

/-! ### Facts about the executed norm (independent of the network) -/

section Facts

variable {n : ℕ} {ε : ℝ}

/-- r(x) = sqrt(ms x + eps), the divisor of the norm. -/
def rr (ε : ℝ) (x : Fin n → ℝ) : ℝ := Real.sqrt (Stab.ms x + ε)

lemma rr_ge (_hε : 0 < ε) (x : Fin n → ℝ) : Real.sqrt ε ≤ rr ε x :=
  Real.sqrt_le_sqrt (by linarith [ms_nonneg' x])

lemma rr_pos (hε : 0 < ε) (x : Fin n → ℝ) : 0 < rr ε x :=
  lt_of_lt_of_le (Real.sqrt_pos.2 hε) (rr_ge hε x)

lemma rr_sq (hε : 0 < ε) (x : Fin n → ℝ) : rr ε x ^ 2 = Stab.ms x + ε :=
  Real.sq_sqrt (by linarith [ms_nonneg' x])

/-- nrm x <= r(x). -/
lemma nrm_le_rr (hε : 0 < ε) (x : Fin n → ℝ) : nrm x ≤ rr ε x :=
  Real.sqrt_le_sqrt (by linarith)

/-- The executed norm output: nz x_i = (gamma / r(x)) x_i. -/
lemma nz_apply (ε γ : ℝ) (x : Fin n → ℝ) (i : Fin n) : nz ε γ x i = (γ / rr ε x) * x i := by
  unfold nz rr
  rw [Ops.rmsnormGain_apply, Ops.meanSquare_eq]
  unfold Stab.ms
  ring

/-- (i) The norm output has root mean square at most |gamma|, whatever x is. -/
theorem nrm_nz_le (hε : 0 < ε) (γ : ℝ) (x : Fin n → ℝ) : nrm (nz ε γ x) ≤ |γ| := by
  have e : nz ε γ x = fun i => (γ / rr ε x) * x i := funext (nz_apply ε γ x)
  have hp := rr_pos hε x
  have h := nrm_le_rr hε x
  rw [e, nrm_smul, abs_div, abs_of_pos hp]
  calc |γ| / rr ε x * nrm x ≤ |γ| / rr ε x * rr ε x := by gcongr
    _ = |γ| := by field_simp

/-- The divisor r is 1-Lipschitz for the root mean square: |r(x) - r(y)| <= nrm (x - y). -/
lemma abs_rr_sub_le (hε : 0 < ε) (x y : Fin n → ℝ) : |rr ε x - rr ε y| ≤ nrm (fun i => x i - y i) := by
  have hx := rr_pos hε x
  have hy := rr_pos hε y
  have hms : Stab.ms x - Stab.ms y = (∑ i, (x i - y i) * (x i + y i)) / n := by
    unfold Stab.ms
    rw [← sub_div, ← Finset.sum_sub_distrib]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  have h1 : |Stab.ms x - Stab.ms y| ≤ nrm (fun i => x i - y i) * (rr ε x + rr ε y) := by
    rw [hms]
    refine (abs_avg_le _ _).trans ?_
    have h2 : nrm (fun i => x i + y i) ≤ nrm x + nrm y := nrm_add_le x y
    exact mul_le_mul_of_nonneg_left (h2.trans (add_le_add (nrm_le_rr hε x) (nrm_le_rr hε y))) (nrm_nonneg _)
  have h3 : (rr ε x - rr ε y) * (rr ε x + rr ε y) = Stab.ms x - Stab.ms y := by
    have : (rr ε x - rr ε y) * (rr ε x + rr ε y) = rr ε x ^ 2 - rr ε y ^ 2 := by ring
    rw [this, rr_sq hε, rr_sq hε]
    ring
  have h4 : |rr ε x - rr ε y| * (rr ε x + rr ε y) = |Stab.ms x - Stab.ms y| := by
    rw [← h3, abs_mul, abs_of_pos (add_pos hx hy)]
  exact le_of_mul_le_mul_right (h4 ▸ h1) (add_pos hx hy)

/-- (ii) The norm output is (2|gamma|/sqrt eps)-Lipschitz for the root mean square. -/
theorem nrm_nz_sub_le (hε : 0 < ε) (γ : ℝ) (x y : Fin n → ℝ) :
    nrm (fun i => nz ε γ x i - nz ε γ y i) ≤ 2 * |γ| / Real.sqrt ε * nrm (fun i => x i - y i) := by
  have hx := rr_pos hε x
  have hy := rr_pos hε y
  have hs := Real.sqrt_pos.2 hε
  set p := nrm (fun i => x i - y i) with hp
  have hp0 : 0 ≤ p := nrm_nonneg _
  have e : (fun i => nz ε γ x i - nz ε γ y i)
      = fun i => ((γ / rr ε x) * (x i - y i) + (γ * (1 / rr ε x - 1 / rr ε y)) * y i) := by
    funext i
    rw [nz_apply, nz_apply]
    ring
  have h1 := nrm_add_le (fun i => (γ / rr ε x) * (x i - y i)) (fun i => (γ * (1 / rr ε x - 1 / rr ε y)) * y i)
  rw [nrm_smul, nrm_smul] at h1
  have hd : |1 / rr ε x - 1 / rr ε y| * nrm y ≤ p / Real.sqrt ε := by
    have e1 : 1 / rr ε x - 1 / rr ε y = (rr ε y - rr ε x) / (rr ε x * rr ε y) := by
      field_simp
    rw [e1, abs_div, abs_of_pos (mul_pos hx hy)]
    have hr : |rr ε y - rr ε x| ≤ p := by
      rw [abs_sub_comm]
      exact abs_rr_sub_le hε x y
    calc |rr ε y - rr ε x| / (rr ε x * rr ε y) * nrm y ≤ p / (rr ε x * rr ε y) * rr ε y :=
          mul_le_mul (div_le_div_of_nonneg_right hr (mul_pos hx hy).le) (nrm_le_rr hε y) (nrm_nonneg _)
            (by positivity)
      _ = p / rr ε x := by field_simp
      _ ≤ p / Real.sqrt ε := by
          exact div_le_div_of_nonneg_left hp0 hs (rr_ge hε x)
  have hA : |γ / rr ε x| * p ≤ |γ| / Real.sqrt ε * p := by
    rw [abs_div, abs_of_pos hx]
    gcongr
    exact rr_ge hε x
  have hB : |γ * (1 / rr ε x - 1 / rr ε y)| * nrm y ≤ |γ| * (p / Real.sqrt ε) := by
    rw [abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left hd (abs_nonneg γ)
  rw [e]
  calc _ ≤ |γ / rr ε x| * p + |γ * (1 / rr ε x - 1 / rr ε y)| * nrm y := h1
    _ ≤ |γ| / Real.sqrt ε * p + |γ| * (p / Real.sqrt ε) := add_le_add hA hB
    _ = 2 * |γ| / Real.sqrt ε * p := by ring

/-- The executed norm backward in closed form: (gamma/r) g_i - (gamma <g, x>_n / r^3) x_i. -/
lemma vjp_apply (ε γ : ℝ) (g x : Fin n → ℝ) (i : Fin n) :
    Ops.rmsnormGainVjp ε (fun _ => γ) g x i
      = (γ / rr ε x) * g i + (-(γ * ((∑ j, g j * x j) / n) / rr ε x ^ 3)) * x i := by
  have hs : ∑ j, g j * γ * x j = γ * ∑ j, g j * x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [Ops.rmsnormGainVjp]
  rw [Ops.rmsnormVjp_apply, Ops.meanSquare_eq]
  show g i * γ / Real.sqrt ((∑ j, x j ^ 2) / n + ε)
      - x i * (∑ j, g j * γ * x j) / (n * Real.sqrt ((∑ j, x j ^ 2) / n + ε) ^ 3) = _
  rw [hs]
  unfold rr Stab.ms
  ring

/-- (iii) The executed norm backward is (2|gamma|/sqrt eps)-Lipschitz in the incoming gradient (root mean square). -/
theorem nrm_vjp_le (hε : 0 < ε) (γ : ℝ) (g x : Fin n → ℝ) :
    nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ 2 * |γ| / Real.sqrt ε * nrm g := by
  have hx := rr_pos hε x
  have hs := Real.sqrt_pos.2 hε
  have hxr := nrm_le_rr hε x
  have hx0 := nrm_nonneg x
  have hg0 := nrm_nonneg g
  set r := rr ε x with hr
  set s : ℝ := -(γ * ((∑ j, g j * x j) / n) / r ^ 3) with hsdef
  have e : Ops.rmsnormGainVjp ε (fun _ => γ) g x = fun i => (γ / r) * g i + s * x i :=
    funext (vjp_apply ε γ g x)
  have h1 := nrm_add_le (fun i => (γ / r) * g i) (fun i => s * x i)
  rw [nrm_smul, nrm_smul] at h1
  have hA : |γ / r| * nrm g ≤ |γ| / Real.sqrt ε * nrm g := by
    rw [abs_div, abs_of_pos hx]
    gcongr
    exact rr_ge hε x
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
  have hB : |s| * nrm x ≤ |γ| / Real.sqrt ε * nrm g := by
    refine hs2.trans ?_
    rw [div_mul_eq_mul_div, div_le_div_iff₀ hx hs]
    have : Real.sqrt ε ≤ r := rr_ge hε x
    calc |γ| * nrm g * Real.sqrt ε ≤ |γ| * nrm g * r := by gcongr
      _ = |γ| * nrm g * r := rfl
  rw [e]
  calc _ ≤ |γ / r| * nrm g + |s| * nrm x := h1
    _ ≤ |γ| / Real.sqrt ε * nrm g + |γ| / Real.sqrt ε * nrm g := add_le_add hA hB
    _ = 2 * |γ| / Real.sqrt ε * nrm g := by ring

end Facts

/-! ### The network on the operator-norm event -/

section Network

variable {act dact dl : ℝ → ℝ} {ε γ c ηu ηW ηv : ℝ} {L : ℕ} {n : ℕ} {A Bd Bl : ℝ}
variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- The branch input has root mean square at most A |gamma|. -/
lemma nrm_branch_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (x : Fin n → ℝ) :
    nrm (fun j => act (nz ε γ x j)) ≤ A * |γ| :=
  (nrm_act_le hb (nz ε γ x)).trans (mul_le_mul_of_nonneg_left (nrm_nz_le hε γ x) hb.hA)

/-- Forward: nrm x_l <= nrm u + 8 |c| A |gamma| l (the norm bounds the branch input, so the stream grows at most
    linearly in depth). -/
theorem nrm_netX_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    ∀ l, l ≤ L → nrm (netX act ε γ c W u l) ≤ nrm u + 8 * |c| * A * |γ| * l := by
  intro l
  induction l with
  | zero => intro _; simp [netX]
  | succ l ih =>
      intro hl
      have h1 := ih (Nat.le_of_succ_le hl)
      have e : netX act ε γ c W u (l + 1) = fun i => netX act ε γ c W u l i
          + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i :=
        funext fun i => netX_succ_apply act ε γ c W u l i
      have h2 := nrm_add_le (netX act ε γ c W u l) (fun i => c * Ops.linear (1 / Real.sqrt n) (W l)
        (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i)
      rw [nrm_smul] at h2
      have h3 := nrm_linear_le (hW l (Nat.lt_of_succ_le hl))
        (fun j => act (nz ε γ (netX act ε γ c W u l) j))
      have h4 := nrm_branch_le (γ := γ) hε hb (netX act ε γ c W u l)
      rw [e]
      push_cast
      calc _ ≤ nrm (netX act ε γ c W u l) + |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l)
              (fun j => act (nz ε γ (netX act ε γ c W u l) j))) := h2
        _ ≤ (nrm u + 8 * |c| * A * |γ| * l) + |c| * (8 * (A * |γ|)) := by
            gcongr
            exact h3.trans (by gcongr)
        _ = nrm u + 8 * |c| * A * |γ| * (l + 1) := by ring

/-- Backward: nrm delta_(L-k) <= (1 + 8 |c| B_d K)^k B_l nrm v, K = 2|gamma|/sqrt eps. -/
theorem nrm_netDk_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k)
      ≤ (1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε)) ^ k * (Bl * nrm v) := by
  intro k
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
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
      have h5 := nrm_vjp_le hε γ (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x
      have hBl' : 0 ≤ (1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε)) ^ k * (Bl * nrm v) := by
        have := hb.hBd
        have := hb.hBl
        have := nrm_nonneg v
        positivity
      have h6 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x)
          ≤ 2 * |γ| / Real.sqrt ε * (|c| * Bd * (8 * nrm δ)) :=
        h5.trans (mul_le_mul_of_nonneg_left (h3.trans
          (mul_le_mul_of_nonneg_left h4 (mul_nonneg (abs_nonneg c) hb.hBd))) hK)
      rw [e]
      calc _ ≤ nrm δ + 2 * |γ| / Real.sqrt ε * (|c| * Bd * (8 * nrm δ)) := h2.trans (add_le_add le_rfl h6)
        _ = (1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε)) * nrm δ := by ring
        _ ≤ (1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε))
              * ((1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε)) ^ k * (Bl * nrm v)) := by
            gcongr
            have := hb.hBd
            positivity
        _ = _ := by ring

end Network

/-! ### One step -/

section StepBound

variable {act dact dl : ℝ → ℝ} {ε γ c ηu ηW ηv : ℝ} {L : ℕ} {n : ℕ} {A Bd Bl : ℝ}
variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- The stream change over one block (exact), for the stepped weights `st = netStep ..`. -/
lemma stream_diff (st : (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ))
    (hst : st = netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)) (l : ℕ) (i : Fin n) :
    netX act ε γ c st.2.1 st.1 (l + 1) i - netX act ε γ c W u (l + 1) i
    = (netX act ε γ c st.2.1 st.1 l i - netX act ε γ c W u l i)
      + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j)
          - act (nz ε γ (netX act ε γ c W u l) j)) i
      - c * (ηW * c * ((∑ j, act (nz ε γ (netX act ε γ c W u l) j)
          * act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j)) / n))
        * netDk act dact dl ε γ c L W u v (L - (l + 1)) i := by
  rw [netX_succ_apply, netX_succ_apply]
  simp only [Ops.linear_apply]
  have hb := step_blk act dact dl ε γ c ηu ηW ηv L W u v l i
    (fun j => act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j))
  rw [← hst] at hb
  rw [hb]
  have : ∑ j, W l i j * (act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j)
        - act (nz ε γ (netX act ε γ c W u l) j))
      = ∑ j, W l i j * act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j)
        - ∑ j, W l i j * act (nz ε γ (netX act ε γ c W u l) j) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [this]
  ring

/-- **One SGD step moves the pre-norm stream by a bounded amount (finite width, deterministic).** On weights whose
    blocks have ||W_l/sqrt n|| <= 8, eps > 0, K = 2|gamma|/sqrt eps, D = (1 + 8|c| B_d K)^L B_l nrm v,
    rho = 1 + 8|c| A K, kappa = |c|(|eta_W||c|)(A A gamma^2) D:
    nrm (x_L^1 - x_L^0) <= rho^L (|eta_u| D + L kappa). No dependence on nrm u. -/
theorem oneStep_stream (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ (1 + 8 * |c| * A * (2 * |γ| / Real.sqrt ε)) ^ L
        * (|ηu| * ((1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε)) ^ L * (Bl * nrm v))
          + L * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2)
            * ((1 + 8 * |c| * Bd * (2 * |γ| / Real.sqrt ε)) ^ L * (Bl * nrm v)))) := by
  set st := netStep act dact dl ε γ c L ηu ηW ηv (u, W, v) with hst
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  set K := 2 * |γ| / Real.sqrt ε with hKdef
  have hK : 0 ≤ K := by positivity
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
    (nrm_netDk_le W u v hε hb hW k hk).trans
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
    have h5 : nrm (fun i => nz ε γ x1 i - nz ε γ x0 i) ≤ K * a l := nrm_nz_sub_le hε γ x1 x0
    have hz0n : nrm z0 ≤ A * |γ| := nrm_branch_le hε hb x0
    have hz1n : nrm z1 ≤ A * |γ| := nrm_branch_le hε hb x1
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

/-- **Uniform bound.** If |c| L <= S and |c|(|eta_W||c|) L <= Theta then, with K = 2|gamma|/sqrt eps,
    nrm (x_L^1 - x_L^0) <= exp(8 S A K) ((|eta_u| + Theta A A gamma^2) exp(8 S B_d K) B_l nrm v):
    independent of L, n, nrm u and of the stream's size. -/
theorem oneStep_uniform (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    {S Θ : ℝ} (hS : |c| * L ≤ S) (hΘ : |c| * (|ηW| * |c|) * L ≤ Θ) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ Real.exp (8 * S * A * (2 * |γ| / Real.sqrt ε))
        * ((|ηu| + Θ * (A * A * γ ^ 2))
          * (Real.exp (8 * S * Bd * (2 * |γ| / Real.sqrt ε)) * (Bl * nrm v))) := by
  have h := oneStep_stream (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv) (act := act) (dact := dact) (dl := dl)
    (L := L) (γ := γ) W u v hε hb hW
  refine h.trans ?_
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hc0 := abs_nonneg c
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
  set K := 2 * |γ| / Real.sqrt ε with hKdef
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

/-- **The alpha = 1 rule.** For c = c0 L^(-1), eta_W = eta0 L, eta_u = eta0 (any eta_v, L >= 1), with
    K = 2|gamma|/sqrt eps:
    nrm (x_L^1 - x_L^0) <= exp(8 c0 A K) ((eta0 + c0^2 eta0 A A gamma^2) exp(8 c0 B_d K) B_l nrm v). -/
theorem oneStep_alpha1 (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    {c0 η0 : ℝ} (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) (hL : 1 ≤ L)
    (hc : c = c0 * (L : ℝ) ^ (-(1 : ℝ))) (hηW : ηW = η0 * L) (hηu : ηu = η0) :
    nrm (fun i => netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 L i - netX act ε γ c W u L i)
      ≤ Real.exp (8 * c0 * A * (2 * |γ| / Real.sqrt ε))
        * ((η0 + c0 ^ 2 * η0 * (A * A * γ ^ 2))
          * (Real.exp (8 * c0 * Bd * (2 * |γ| / Real.sqrt ε)) * (Bl * nrm v))) := by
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
  have h := oneStep_uniform W u v hε hb hW (γ := γ) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv) hS hΘ
  rwa [abs_of_nonneg hη0] at h

end StepBound

end TensorEngine.Programs.PreNorm
