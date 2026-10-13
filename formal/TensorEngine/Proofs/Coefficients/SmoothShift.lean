/- Lemmas behind the smooth-activation readout certificates (`tensor_engine/claims/coefficient_certificates.py`:
   `_readout_coefficient`, the first-order-minus-Taylor-remainder derivation, claim `smooth_shift_lower`):
   * `taylor_second_order`: F differentiable with an S2-Lipschitz derivative: |F(s + d) - F(s) - F'(s) d| <= S2 d^2 / 2
     (the Lagrange remainder; Mathlib's monotonicity of F(s + t) - F(s) - F'(s) t -+ S2 t^2 / 2 on each side of 0);
   * `sgd_shift_lower`: for the shifted layer G = F(s - c F'(s) u) - F(s) of an SGD step on a bias (u the gradient of the
     layer's output at that unit): -u G >= c F'(s)^2 u^2 - (S2 / 2) c^2 F'(s)^2 |u|^3;
   * `adam_shift_lower`: the same for Adam's first step d = -k eta psi(g), g = k F'(s) u, psi(g) = g / (|g| + eps) (eta >= 0,
     eps >= 0): -u G >= eta (|g| - eps) - |u| S2 (k eta)^2 / 2.
   They are pointwise inequalities; their expectation over independent s and u (Gaussian) is the certificate's derivation. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Coefficients.Readout

open Set

namespace TensorEngine.Coefficients

/-- The nonnegative side of the Taylor bound. -/
lemma taylor_second_order_nonneg (F F' : ℝ → ℝ) (S2 : ℝ) (hF : ∀ x, HasDerivAt F (F' x) x)
    (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) (s d : ℝ) (hd : 0 ≤ d) :
    |F (s + d) - F s - F' s * d| ≤ S2 * d ^ 2 / 2 := by
  have hg : ∀ t, HasDerivAt (fun t => F (s + t) - F s - F' s * t) (F' (s + t) - F' s) t := by
    intro t
    have h1 : HasDerivAt (fun t => F (s + t)) (F' (s + t)) t := by
      have := (hF (s + t)).comp t ((hasDerivAt_id t).const_add s)
      exact this.congr_deriv (by simp)
    have h2 : HasDerivAt (fun t : ℝ => F' s * t) (F' s) t := by
      simpa using (hasDerivAt_id t).const_mul (F' s)
    exact ((h1.sub_const (F s)).sub h2).congr_deriv (by ring)
  have hq : ∀ t, HasDerivAt (fun t : ℝ => S2 / 2 * t ^ 2) (S2 * t) t := by
    intro t
    have := (hasDerivAt_pow 2 t).const_mul (S2 / 2)
    simpa [mul_assoc] using (by convert this using 1; ring : HasDerivAt (fun t : ℝ => S2 / 2 * t ^ 2) (S2 * t) t)
  have hbound : ∀ t, 0 ≤ t → |F' (s + t) - F' s| ≤ S2 * t := by
    intro t ht
    have := hL (s + t) s
    simpa [abs_of_nonneg ht] using this
  -- upper: phi t = g t - S2/2 t^2 is antitone on [0, inf)
  have hup : (F (s + d) - F s - F' s * d) - S2 / 2 * d ^ 2 ≤ 0 := by
    have hphi : ∀ t, HasDerivAt (fun t => (F (s + t) - F s - F' s * t) - S2 / 2 * t ^ 2)
        ((F' (s + t) - F' s) - S2 * t) t := fun t => (hg t).sub (hq t)
    have hanti : AntitoneOn (fun t => (F (s + t) - F s - F' s * t) - S2 / 2 * t ^ 2) (Ici 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun t _ => (hphi t).continuousAt.continuousWithinAt)
        (fun t _ => (hphi t).differentiableAt.differentiableWithinAt) ?_
      intro t ht
      rw [(hphi t).deriv]
      have := hbound t (le_of_lt (by simpa using ht))
      have := (abs_le.1 this).2
      linarith
    have := hanti (Set.mem_Ici.2 (le_refl (0 : ℝ))) (show d ∈ Ici 0 from hd) hd
    simpa using this
  have hlow : 0 ≤ (F (s + d) - F s - F' s * d) + S2 / 2 * d ^ 2 := by
    have hpsi : ∀ t, HasDerivAt (fun t => (F (s + t) - F s - F' s * t) + S2 / 2 * t ^ 2)
        ((F' (s + t) - F' s) + S2 * t) t := fun t => (hg t).add (hq t)
    have hmono : MonotoneOn (fun t => (F (s + t) - F s - F' s * t) + S2 / 2 * t ^ 2) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun t _ => (hpsi t).continuousAt.continuousWithinAt)
        (fun t _ => (hpsi t).differentiableAt.differentiableWithinAt) ?_
      intro t ht
      rw [(hpsi t).deriv]
      have := hbound t (le_of_lt (by simpa using ht))
      have := (abs_le.1 this).1
      linarith
    have := hmono (Set.mem_Ici.2 (le_refl (0 : ℝ))) (show d ∈ Ici 0 from hd) hd
    simpa using this
  rw [abs_le]
  constructor <;> nlinarith

/-- Taylor's bound with the second-order remainder S2 d^2 / 2, for a differentiable F whose derivative is S2-Lipschitz. -/
theorem taylor_second_order (F F' : ℝ → ℝ) (S2 : ℝ) (hF : ∀ x, HasDerivAt F (F' x) x)
    (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) (s d : ℝ) :
    |F (s + d) - F s - F' s * d| ≤ S2 * d ^ 2 / 2 := by
  rcases le_total 0 d with hd | hd
  · exact taylor_second_order_nonneg F F' S2 hF hL s d hd
  · -- reflect: G x = F (-x)
    have hG : ∀ x, HasDerivAt (fun x => F (-x)) (-F' (-x)) x := by
      intro x
      have := (hF (-x)).scomp x (hasDerivAt_neg x)
      exact this.congr_deriv (by simp)
    have hGL : ∀ x y, |(-F' (-x)) - (-F' (-y))| ≤ S2 * |x - y| := by
      intro x y
      have := hL (-x) (-y)
      calc |(-F' (-x)) - (-F' (-y))| = |F' (-x) - F' (-y)| := by rw [← abs_neg]; congr 1; ring
        _ ≤ S2 * |-x - -y| := this
        _ = S2 * |x - y| := by rw [show -x - -y = -(x - y) by ring, abs_neg]
    have key := taylor_second_order_nonneg (fun x => F (-x)) (fun x => -F' (-x)) S2 hG hGL (-s) (-d) (by linarith)
    have e1 : -(-s + -d) = s + d := by ring
    simp only [e1, neg_neg] at key
    have e2 : -F' s * -d = F' s * d := by ring
    have e3 : S2 * (-d) ^ 2 / 2 = S2 * d ^ 2 / 2 := by ring
    rw [e2, e3] at key
    exact key

variable {F F' : ℝ → ℝ} {S2 : ℝ}

/-- SGD on a bias: with the shift `d = -c F'(s) u` of the pre-activation, `-u (F(s + d) - F(s)) >= c F'(s)^2 u^2 -
(S2 / 2) c^2 F'(s)^2 |u|^3`. -/
theorem sgd_shift_lower (hF : ∀ x, HasDerivAt F (F' x) x) (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) (s u c : ℝ) :
    c * F' s ^ 2 * u ^ 2 - S2 / 2 * c ^ 2 * F' s ^ 2 * |u| ^ 3 ≤ -u * (F (s - c * F' s * u) - F s) := by
  have h := taylor_second_order F F' S2 hF hL s (-(c * F' s * u))
  have hR := (abs_le.1 h).1
  have hu : |u| ^ 3 = |u| * u ^ 2 := by rw [pow_succ, ← sq_abs u]; ring
  have hmain : -u * (F (s - c * F' s * u) - F s) =
      c * F' s ^ 2 * u ^ 2 - u * (F (s + -(c * F' s * u)) - F s - F' s * -(c * F' s * u)) := by
    rw [show s - c * F' s * u = s + -(c * F' s * u) by ring]
    ring
  rw [hmain]
  have hrem : u * (F (s + -(c * F' s * u)) - F s - F' s * -(c * F' s * u)) ≤ S2 / 2 * c ^ 2 * F' s ^ 2 * |u| ^ 3 := by
    have hb := (abs_le.1 h).2
    have habs : |u * (F (s + -(c * F' s * u)) - F s - F' s * -(c * F' s * u))| ≤
        |u| * (S2 * (-(c * F' s * u)) ^ 2 / 2) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left h (abs_nonneg u)
    have : |u| * (S2 * (-(c * F' s * u)) ^ 2 / 2) = S2 / 2 * c ^ 2 * F' s ^ 2 * |u| ^ 3 := by
      rw [hu]; ring
    exact le_trans (le_abs_self _) (habs.trans this.le)
  linarith

/-- Adam's first step on a bias: `d = -k eta psi(g)`, `g = k F'(s) u`, `psi(g) = g / (|g| + eps)`: `-u (F(s + d) - F(s)) >=
eta (|g| - eps) - |u| S2 (k eta)^2 / 2`. -/
theorem adam_shift_lower (hF : ∀ x, HasDerivAt F (F' x) x) (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) (s u k η ε : ℝ)
    (hη : 0 ≤ η) (hε : 0 ≤ ε) :
    η * (|k * F' s * u| - ε) - |u| * (S2 * (k * η) ^ 2 / 2) ≤
      -u * (F (s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) - F s) := by
  set g : ℝ := k * F' s * u with hg
  set ψ : ℝ := g / (|g| + ε) with hψ
  have hψ1 : ψ ^ 2 ≤ 1 := by
    rcases eq_or_lt_of_le (add_nonneg (abs_nonneg g) hε) with h | h
    · rw [hψ, ← h, div_zero]; norm_num
    · have : |ψ| ≤ 1 := by
        rw [hψ, abs_div, abs_of_pos h, div_le_one h]; linarith
      nlinarith [abs_nonneg ψ, sq_abs ψ]
  have h := taylor_second_order F F' S2 hF hL s (-(k * η * ψ))
  have hlow := adam_step_lower g ε hε
  have hmain : -u * (F (s - k * η * ψ) - F s) =
      η * (g * ψ) - u * (F (s + -(k * η * ψ)) - F s - F' s * -(k * η * ψ)) := by
    rw [show s - k * η * ψ = s + -(k * η * ψ) by ring, hg]
    ring
  rw [hmain]
  have hrem : u * (F (s + -(k * η * ψ)) - F s - F' s * -(k * η * ψ)) ≤ |u| * (S2 * (k * η) ^ 2 / 2) := by
    have habs : |u * (F (s + -(k * η * ψ)) - F s - F' s * -(k * η * ψ))| ≤ |u| * (S2 * (-(k * η * ψ)) ^ 2 / 2) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left h (abs_nonneg u)
    have hsq : (-(k * η * ψ)) ^ 2 = (k * η) ^ 2 * ψ ^ 2 := by ring
    have hS : 0 ≤ S2 := by
      have := hL 0 1
      have h1 : (0 : ℝ) ≤ |F' 0 - F' 1| := abs_nonneg _
      simp at this
      linarith
    have : |u| * (S2 * (-(k * η * ψ)) ^ 2 / 2) ≤ |u| * (S2 * (k * η) ^ 2 / 2) := by
      rw [hsq]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg u)
      have : (k * η) ^ 2 * ψ ^ 2 ≤ (k * η) ^ 2 := by
        nlinarith [sq_nonneg (k * η)]
      nlinarith
    exact le_trans (le_abs_self _) (habs.trans this)
  have : η * (|g| - ε) ≤ η * (g * ψ) := mul_le_mul_of_nonneg_left hlow hη
  linarith

end TensorEngine.Coefficients
