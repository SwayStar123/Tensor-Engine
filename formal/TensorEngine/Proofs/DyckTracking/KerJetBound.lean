/- Amplitude of the kernel jet, and its stability under a change of the mean jet. -/
import TensorEngine.Proofs.DyckTracking.HermiteBound
import TensorEngine.Proofs.DyckTracking.KerJet

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

/-- Amplitude constants of the kernel jet: each parameter derivative shifts the Hermite order by 0, 1 or 2. -/
def kc (q : ℕ) (l : ℝ) : ℕ → ℕ → ℝ
  | 0, n => hCost n q / l^n
  | p+1, n => kc q l p n + 2^p * kc q l p (n+1) + 4^p * kc q l p (n+2)

lemma kc_nonneg {l : ℝ} (hl : 0 < l) (q p n : ℕ) : 0 ≤ kc q l p n := by
  induction p generalizing n with
  | zero =>
    have := hCost_nonneg n q
    unfold kc
    positivity
  | succ p ih =>
    have := ih n
    have := ih (n+1)
    have := ih (n+2)
    simp only [kc]
    positivity

/-- The amplitude of the kernel jet at order `p`, up to the test's own constant. -/
def ampC (q : ℕ) (l X Y : ℝ) (p n : ℕ) : ℝ := X^q * (Y^(2*p) * kc q l p n)

lemma ampC_nonneg {l X Y : ℝ} (hl : 0 < l) (hX : 0 ≤ X) (hY : 0 ≤ Y) (q p n : ℕ) : 0 ≤ ampC q l X Y p n := by
  have := kc_nonneg hl q p n
  unfold ampC
  positivity

lemma amp_alg {Pt Pf Xq Yp V S Y k0 k1 k2 c : ℝ} (hP : Pf ≤ Pt) (hPf : 0 ≤ Pf) (hXq : 0 ≤ Xq) (hYp : 0 ≤ Yp)
    (hk0 : 0 ≤ k0) (hk1 : 0 ≤ k1) (hk2 : 0 ≤ k2) (hV : V ≤ Y) (hS : S ≤ Y) (hV0 : 0 ≤ V) (hS0 : 0 ≤ S)
    (hY : 1 ≤ Y) (hc : 0 ≤ c) :
    Pt * (Xq * (Yp * k0)) + c * (V * (Pf * (Xq * (Yp * k1)))) + c * (S * (c * (S * (Pf * (Xq * (Yp * k2))))))
      ≤ Pt * (Xq * (Yp * Y^2 * (k0 + c * k1 + c * c * k2))) := by
  have hPt : 0 ≤ Pt := hPf.trans hP
  have hZ : 0 ≤ Pt * (Xq * Yp) := by positivity
  have h1 : Pf * (Xq * (Yp * k1)) ≤ Pt * (Xq * (Yp * k1)) := by gcongr
  have h2 : Pf * (Xq * (Yp * k2)) ≤ Pt * (Xq * (Yp * k2)) := by gcongr
  have hY2 : 1 ≤ Y^2 := one_le_pow₀ hY
  have hVY : V ≤ Y^2 := hV.trans (le_self_pow₀ hY two_ne_zero)
  have hSS : S * S ≤ Y^2 := by nlinarith
  have e : Pt * (Xq * (Yp * Y^2 * (k0 + c * k1 + c * c * k2))) =
      (Pt * (Xq * Yp)) * (Y^2 * k0) + c * ((Pt * (Xq * Yp)) * (Y^2 * k1)) + c * c *
        ((Pt * (Xq * Yp)) * (Y^2 * k2)) := by
    ring
  rw [e]
  have a1 : Pt * (Xq * (Yp * k0)) ≤ (Pt * (Xq * Yp)) * (Y^2 * k0) := by
    have : (Pt * (Xq * Yp)) * k0 ≤ (Pt * (Xq * Yp)) * (Y^2 * k0) := by
      refine mul_le_mul_of_nonneg_left ?_ hZ
      nlinarith
    linarith
  have a2 : c * (V * (Pf * (Xq * (Yp * k1)))) ≤ c * ((Pt * (Xq * Yp)) * (Y^2 * k1)) := by
    refine mul_le_mul_of_nonneg_left ?_ hc
    calc V * (Pf * (Xq * (Yp * k1))) ≤ V * (Pt * (Xq * (Yp * k1))) := by gcongr
      _ = (Pt * (Xq * Yp)) * (V * k1) := by ring
      _ ≤ (Pt * (Xq * Yp)) * (Y^2 * k1) := by gcongr
  have a3 : c * (S * (c * (S * (Pf * (Xq * (Yp * k2)))))) ≤ c * c * ((Pt * (Xq * Yp)) * (Y^2 * k2)) := by
    calc c * (S * (c * (S * (Pf * (Xq * (Yp * k2)))))) = c * c * ((S * S) * (Pf * (Xq * (Yp * k2)))) := by ring
      _ ≤ c * c * ((S * S) * (Pt * (Xq * (Yp * k2)))) := by gcongr
      _ = c * c * ((Pt * (Xq * Yp)) * ((S * S) * k2)) := by ring
      _ ≤ c * c * ((Pt * (Xq * Yp)) * (Y^2 * k2)) := by gcongr
  linarith

lemma ampC_le_succ {l X Y : ℝ} (hl : 0 < l) (hX : 0 ≤ X) (hY : 1 ≤ Y) (q p n : ℕ) :
    ampC q l X Y p n ≤ ampC q l X Y (p+1) n := by
  have h1 := kc_nonneg hl q p n
  have h2 := kc_nonneg hl q p (n+1)
  have h3 := kc_nonneg hl q p (n+2)
  have h4 : kc q l p n ≤ kc q l (p+1) n := by
    simp only [kc]
    have : 0 ≤ (2:ℝ)^p * kc q l p (n+1) := by positivity
    have : 0 ≤ (4:ℝ)^p * kc q l p (n+2) := by positivity
    linarith
  unfold ampC
  exact mul_le_mul_of_nonneg_left (mul_le_mul (pow_le_pow_right₀ hY (by omega)) h4 h1 (by positivity))
    (by positivity)

/-- The kernel jet is bounded, parameter derivatives included, by the test's amplitude times `ampC`. -/
theorem kerJ_amp {φ : Mask p → ℝ} {R V S l : ℝ} {q : ℕ} {G : ℝ → Jet p} {M Sj : Jet p}
    (hG : Tst φ R q G) (hc : Chan V S l M Sj) (n : ℕ) :
    JBd (fun a => φ a * ampC q l (1 + R + V + S) (1 + V + S) p n) (kerJ n G M Sj) := by
  have hl := hc.low_pos
  have hV := hc.nonneg
  have hlS := hc.low_le
  have hR := hG.radius
  have hS0 : 0 < S := hl.trans_le hlS
  induction p generalizing n with
  | zero =>
    intro a x hx
    have ha : a = base 0 := Subsingleton.elim _ _
    have hs : l ≤ Sj a x := ha ▸ hc.low x hx
    have hm : |M a x| ≤ V := hc.meanBd a x hx
    have hsS : Sj a x ≤ S := (le_abs_self _).trans (hc.stdBd a x hx)
    have hs0 : 0 < Sj a x := hl.trans_le hs
    have h := abs_integral_mul_hn_le (G := fun y => G y a x) ((hG.meas a).comp
      (measurable_id.prodMk measurable_const)) (C := φ a) (R := R) (e := q)
      (fun y => hG.bound y a x hx) (hG.nonneg a) hR hs0 n (M a x)
    refine h.trans ?_
    have hX : 1 + R + |M a x| + Sj a x ≤ 1 + R + V + S := by linarith
    have hc0 := hCost_nonneg n q
    have h1 : (1 + R + |M a x| + Sj a x)^q ≤ (1 + R + V + S)^q := pow_le_pow_left₀ (by positivity) hX q
    have h2 : hCost n q / Sj a x ^ n ≤ hCost n q / l^n :=
      div_le_div_of_nonneg_left hc0 (pow_pos hl n) (pow_le_pow_left₀ hl.le hs n)
    have := hG.nonneg a
    calc φ a * (1 + R + |M a x| + Sj a x)^q * hCost n q / Sj a x ^ n
        = (φ a * (1 + R + |M a x| + Sj a x)^q) * (hCost n q / Sj a x ^ n) := by ring
      _ ≤ (φ a * (1 + R + V + S)^q) * (hCost n q / l^n) := by gcongr
      _ = φ a * ampC q l (1 + R + V + S) (1 + V + S) 0 n := by simp [ampC, kc]; ring
  | succ p ih =>
    intro a x hx
    obtain ⟨b, a', rfl⟩ := exists_front a
    obtain ⟨t, x', rfl⟩ := exists_front x
    obtain ⟨ht, hx'⟩ := inside_front_iff.mp hx
    have hF := hc.slice_false ht
    have hX : 0 ≤ 1 + R + V + S := by positivity
    have hY : 0 ≤ 1 + V + S := by positivity
    have hY1 : 1 ≤ 1 + V + S := by linarith
    have hA (i : ℕ) : 0 ≤ ampC q l (1 + R + V + S) (1 + V + S) p (n + i) := ampC_nonneg hl hX hY _ _ _
    have hmono (i : ℕ) : Monotone fun a => φ (front false a) * ampC q l (1 + R + V + S) (1 + V + S) p (n + i) :=
      fun _ _ h' => mul_le_mul_of_nonneg_right (mono_front hG.mono false h') (hA i)
    have hnn (i : ℕ) (a : Mask p) : 0 ≤ φ (front false a) * ampC q l (1 + R + V + S) (1 + V + S) p (n + i) :=
      mul_nonneg (hG.nonneg _) (hA i)
    cases b
    · have := congrFun (congrFun (slice_kerJ_false (n := n) (G := G) (M := M) (S := Sj) t) a') x'
      simp only [slice] at this
      rw [this]
      refine (ih (hG.slice false ht) hF n a' x' hx').trans ?_
      refine mul_le_mul_of_nonneg_left ?_ (hG.nonneg _)
      exact ampC_le_succ hl hX hY1 q p n
    · have hsl := congrFun (congrFun (slice_kerJ_true (n := n) (G := G) (M := M) (S := Sj) t) a') x'
      simp only [slice, Pi.add_apply] at hsl
      rw [hsl]
      have T1 := ih (hG.slice true ht) hF n a' x' hx'
      have I1 := ih (hG.slice false ht) hF (n+1)
      have I2 := ih (hG.slice false ht) hF (n+2)
      have T2 := mulJ_bound (φ := fun _ => V) (ψ := fun a => φ (front false a) *
        ampC q l (1 + R + V + S) (1 + V + S) p (n + 1)) (fun _ _ _ => le_rfl) (hmono 1) (fun _ => hc.nonneg)
        (hnn 1) (hc.meanBd.slice true ht) I1 a' x' hx'
      have T3 := mulJ_bound (φ := fun _ => S) (ψ := fun a => φ (front false a) *
        ampC q l (1 + R + V + S) (1 + V + S) p (n + 2)) (fun _ _ _ => le_rfl) (hmono 2) (fun _ => hS0.le)
        (hnn 2) (hc.stdBd.slice false ht) I2
      have T4 := mulJ_bound (φ := fun _ => S) (ψ := fun a => 2^p * (S * (φ (front false a) *
        ampC q l (1 + R + V + S) (1 + V + S) p (n + 2)))) (fun _ _ _ => le_rfl)
        (fun _ _ h' => mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hmono 2 h') hS0.le) (by positivity))
        (fun _ => hS0.le) (fun a => by have := hnn 2 a; positivity) (hc.stdBd.slice true ht) T3 a' x' hx'
      refine (abs_add_le _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
      refine (add_le_add (add_le_add T1 T2) T4).trans ?_
      have e : ampC q l (1 + R + V + S) (1 + V + S) (p+1) n =
          (1 + R + V + S)^q * ((1 + V + S)^(2*p) * (1 + V + S)^2 *
            (kc q l p n + 2^p * kc q l p (n+1) + (2^p * 2^p) * kc q l p (n+2))) := by
        unfold ampC
        rw [show 2*(p+1) = 2*p+2 by ring, pow_add]
        simp only [kc]
        rw [show (4:ℝ)^p = 2^p * 2^p by rw [← mul_pow]; norm_num]
      rw [e]
      have := amp_alg (Pt := φ (front true a')) (Pf := φ (front false a')) (Xq := (1 + R + V + S)^q)
        (Yp := (1 + V + S)^(2*p)) (V := V) (S := S) (Y := 1 + V + S) (k0 := kc q l p n) (k1 := kc q l p (n+1))
        (k2 := kc q l p (n+2)) (c := 2^p) (mono_front_le hG.mono a') (hG.nonneg _) (by positivity) (by positivity)
        (kc_nonneg hl _ _ _) (kc_nonneg hl _ _ _) (kc_nonneg hl _ _ _) (by linarith) (by linarith) hV hS0.le
        hY1 (by positivity)
      unfold ampC at T1 T2 T4 ⊢
      linarith

end TensorEngine.DyckTracking
