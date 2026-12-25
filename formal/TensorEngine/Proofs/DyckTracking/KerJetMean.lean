/- Stability of the kernel jet under a change of the mean jet: the mean-shift estimate with parameter derivatives. -/
import TensorEngine.Proofs.DyckTracking.HermiteShift
import TensorEngine.Proofs.DyckTracking.KerJetBound

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

/-- Constants of the mean-shift estimate: one more Hermite order than the amplitude. -/
def dk (q : ℕ) (l : ℝ) : ℕ → ℕ → ℝ
  | 0, n => hCost (n+1) q / l^(n+1)
  | p+1, n => dk q l p n + 2^p * kc q l p (n+1) + 2^p * dk q l p (n+1) + 4^p * dk q l p (n+2)

lemma dk_nonneg {l : ℝ} (hl : 0 < l) (q p n : ℕ) : 0 ≤ dk q l p n := by
  induction p generalizing n with
  | zero =>
    have := hCost_nonneg (n+1) q
    unfold dk
    positivity
  | succ p ih =>
    have := ih n
    have := ih (n+1)
    have := ih (n+2)
    have := kc_nonneg hl q p (n+1)
    simp only [dk]
    positivity

def ampD (q : ℕ) (l X Y : ℝ) (p n : ℕ) : ℝ := X^q * (Y^(2*p) * dk q l p n)

lemma ampD_nonneg {l X Y : ℝ} (hl : 0 < l) (hX : 0 ≤ X) (hY : 0 ≤ Y) (q p n : ℕ) : 0 ≤ ampD q l X Y p n := by
  have := dk_nonneg hl q p n
  unfold ampD
  positivity

lemma ampD_le_succ {l X Y : ℝ} (hl : 0 < l) (hX : 0 ≤ X) (hY : 1 ≤ Y) (q p n : ℕ) :
    ampD q l X Y p n ≤ ampD q l X Y (p+1) n := by
  have h1 := dk_nonneg hl q p n
  have h2 := dk_nonneg hl q p (n+1)
  have h3 := dk_nonneg hl q p (n+2)
  have h5 := kc_nonneg hl q p (n+1)
  have h4 : dk q l p n ≤ dk q l (p+1) n := by
    simp only [dk]
    have : 0 ≤ (2:ℝ)^p * kc q l p (n+1) := by positivity
    have : 0 ≤ (2:ℝ)^p * dk q l p (n+1) := by positivity
    have : 0 ≤ (4:ℝ)^p * dk q l p (n+2) := by positivity
    linarith
  unfold ampD
  exact mul_le_mul_of_nonneg_left (mul_le_mul (pow_le_pow_right₀ hY (by omega)) h4 h1 (by positivity))
    (by positivity)

lemma dif_alg {P Pf Q Qf Xq Yp V S Y k1 d0 d1 d2 c : ℝ} (hP : Pf ≤ P) (hPf : 0 ≤ Pf) (hQ : Qf ≤ Q) (hQf : 0 ≤ Qf)
    (hXq : 0 ≤ Xq) (hYp : 0 ≤ Yp) (hk1 : 0 ≤ k1) (hd0 : 0 ≤ d0) (hd1 : 0 ≤ d1) (hd2 : 0 ≤ d2) (hV : V ≤ Y)
    (hS : S ≤ Y) (hV0 : 0 ≤ V) (hS0 : 0 ≤ S) (hY : 1 ≤ Y) (hc : 0 ≤ c) :
    P * Qf * (Xq * (Yp * d0)) + c * (Q * (Pf * (Xq * (Yp * k1)))) + c * (V * (Pf * Qf * (Xq * (Yp * d1)))) +
      c * (S * (c * (S * (Pf * Qf * (Xq * (Yp * d2)))))) ≤
    P * Q * (Xq * (Yp * Y^2 * (d0 + c * k1 + c * d1 + c * c * d2))) := by
  have hP0 : 0 ≤ P := hPf.trans hP
  have hQ0 : 0 ≤ Q := hQf.trans hQ
  have hZ : 0 ≤ P * Q * (Xq * Yp) := by positivity
  have hY2 : 1 ≤ Y^2 := one_le_pow₀ hY
  have hVY : V ≤ Y^2 := hV.trans (le_self_pow₀ hY two_ne_zero)
  have hSS : S * S ≤ Y^2 := by nlinarith
  have e : P * Q * (Xq * (Yp * Y^2 * (d0 + c * k1 + c * d1 + c * c * d2))) =
      (P * Q * (Xq * Yp)) * (Y^2 * d0) + c * ((P * Q * (Xq * Yp)) * (Y^2 * k1)) +
        c * ((P * Q * (Xq * Yp)) * (Y^2 * d1)) + c * c * ((P * Q * (Xq * Yp)) * (Y^2 * d2)) := by ring
  rw [e]
  have PQ : Pf * Qf ≤ P * Q := mul_le_mul hP hQ hQf hP0
  have a1 : P * Qf * (Xq * (Yp * d0)) ≤ (P * Q * (Xq * Yp)) * (Y^2 * d0) := by
    calc P * Qf * (Xq * (Yp * d0)) ≤ P * Q * (Xq * (Yp * d0)) := by gcongr
      _ = (P * Q * (Xq * Yp)) * d0 := by ring
      _ ≤ (P * Q * (Xq * Yp)) * (Y^2 * d0) := by
        refine mul_le_mul_of_nonneg_left ?_ hZ
        nlinarith
  have a2 : c * (Q * (Pf * (Xq * (Yp * k1)))) ≤ c * ((P * Q * (Xq * Yp)) * (Y^2 * k1)) := by
    refine mul_le_mul_of_nonneg_left ?_ hc
    calc Q * (Pf * (Xq * (Yp * k1))) ≤ Q * (P * (Xq * (Yp * k1))) := by gcongr
      _ = (P * Q * (Xq * Yp)) * k1 := by ring
      _ ≤ (P * Q * (Xq * Yp)) * (Y^2 * k1) := by
        refine mul_le_mul_of_nonneg_left ?_ hZ
        nlinarith
  have a3 : c * (V * (Pf * Qf * (Xq * (Yp * d1)))) ≤ c * ((P * Q * (Xq * Yp)) * (Y^2 * d1)) := by
    refine mul_le_mul_of_nonneg_left ?_ hc
    calc V * (Pf * Qf * (Xq * (Yp * d1))) ≤ V * ((P * Q) * (Xq * (Yp * d1))) := by gcongr
      _ = (P * Q * (Xq * Yp)) * (V * d1) := by ring
      _ ≤ (P * Q * (Xq * Yp)) * (Y^2 * d1) := by gcongr
  have a4 : c * (S * (c * (S * (Pf * Qf * (Xq * (Yp * d2)))))) ≤ c * c * ((P * Q * (Xq * Yp)) * (Y^2 * d2)) := by
    calc c * (S * (c * (S * (Pf * Qf * (Xq * (Yp * d2)))))) =
          c * c * ((S * S) * ((Pf * Qf) * (Xq * (Yp * d2)))) := by ring
      _ ≤ c * c * ((S * S) * ((P * Q) * (Xq * (Yp * d2)))) := by gcongr
      _ = c * c * ((P * Q * (Xq * Yp)) * ((S * S) * d2)) := by ring
      _ ≤ c * c * ((P * Q * (Xq * Yp)) * (Y^2 * d2)) := by gcongr
  linarith

lemma abs_add4 (a b c d : ℝ) : |a + (b + c) + d| ≤ |a| + |b| + |c| + |d| := by
  have h1 := abs_add_le (a + (b + c)) d
  have h2 := abs_add_le a (b + c)
  have h3 := abs_add_le b c
  linarith

/-- The kernel jet moves with the mean jet by the mean's own difference, parameter derivatives included. -/
theorem kerJ_mean {φ ψ : Mask p → ℝ} {R V S l : ℝ} {q : ℕ} {G : ℝ → Jet p} {M M' Sj : Jet p}
    (hG : Tst φ R q G) (hc : Chan V S l M Sj) (hc' : Chan V S l M' Sj) (hψ : Monotone ψ)
    (hψ0 : ∀ a, 0 ≤ ψ a) (hd : JBd ψ (M - M')) (n : ℕ) :
    JBd (fun a => φ a * ψ a * ampD q l (1 + R + V + S) (1 + V + S) p n) (kerJ n G M Sj - kerJ n G M' Sj) := by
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
    have hsS : Sj a x ≤ S := (le_abs_self _).trans (hc.stdBd a x hx)
    have hs0 : 0 < Sj a x := hl.trans_le hs
    have hdm : |M' a x - M a x| ≤ ψ a := by
      rw [abs_sub_comm]
      exact hd a x hx
    have h := abs_integral_mul_hn_sub_le (G := fun y => G y a x) ((hG.meas a).comp
      (measurable_id.prodMk measurable_const)) (C := φ a) (R := R) (e := q)
      (fun y => hG.bound y a x hx) (hG.nonneg a) hR hs0 n (B := V) (hc.meanBd a x hx) (hc'.meanBd a x hx)
    change |(∫ y, G y a x * hn n (M a x) (Sj a x) y) - ∫ y, G y a x * hn n (M' a x) (Sj a x) y| ≤ _
    rw [abs_sub_comm]
    refine h.trans ?_
    have hc0 := hCost_nonneg (n+1) q
    have hX : 1 + R + V + Sj a x ≤ 1 + R + V + S := by linarith
    have h1 : (1 + R + V + Sj a x)^q ≤ (1 + R + V + S)^q := pow_le_pow_left₀ (by positivity) hX q
    have h2 : hCost (n+1) q / Sj a x ^ (n+1) ≤ hCost (n+1) q / l^(n+1) :=
      div_le_div_of_nonneg_left hc0 (pow_pos hl _) (pow_le_pow_left₀ hl.le hs _)
    have := hG.nonneg a
    have := hψ0 a
    calc |M' a x - M a x| * (φ a * (1 + R + V + Sj a x)^q * hCost (n+1) q / Sj a x ^ (n+1))
        ≤ ψ a * ((φ a * (1 + R + V + S)^q) * (hCost (n+1) q / l^(n+1))) := by
          rw [mul_div_assoc]
          gcongr
      _ = φ a * ψ a * ampD q l (1 + R + V + S) (1 + V + S) 0 n := by simp [ampD, dk]; ring
  | succ p ih =>
    intro a x hx
    obtain ⟨b, a', rfl⟩ := exists_front a
    obtain ⟨t, x', rfl⟩ := exists_front x
    obtain ⟨ht, hx'⟩ := inside_front_iff.mp hx
    have hF := hc.slice_false ht
    have hF' := hc'.slice_false ht
    have hX : 0 ≤ 1 + R + V + S := by positivity
    have hY : 0 ≤ 1 + V + S := by positivity
    have hY1 : 1 ≤ 1 + V + S := by linarith
    have hA (i : ℕ) : 0 ≤ ampC q l (1 + R + V + S) (1 + V + S) p (n + i) := ampC_nonneg hl hX hY _ _ _
    have hD (i : ℕ) : 0 ≤ ampD q l (1 + R + V + S) (1 + V + S) p (n + i) := ampD_nonneg hl hX hY _ _ _
    have hmonoA (i : ℕ) : Monotone fun a => φ (front false a) * ampC q l (1 + R + V + S) (1 + V + S) p (n + i) :=
      fun _ _ h' => mul_le_mul_of_nonneg_right (mono_front hG.mono false h') (hA i)
    have hnnA (i : ℕ) (a : Mask p) : 0 ≤ φ (front false a) * ampC q l (1 + R + V + S) (1 + V + S) p (n + i) :=
      mul_nonneg (hG.nonneg _) (hA i)
    have hmonoD (i : ℕ) : Monotone fun a => φ (front false a) * ψ (front false a) *
        ampD q l (1 + R + V + S) (1 + V + S) p (n + i) := fun a b h' =>
      mul_le_mul_of_nonneg_right (mul_le_mul (mono_front hG.mono false h') (mono_front hψ false h')
        (hψ0 _) (hG.nonneg _)) (hD i)
    have hnnD (i : ℕ) (a : Mask p) : 0 ≤ φ (front false a) * ψ (front false a) *
        ampD q l (1 + R + V + S) (1 + V + S) p (n + i) :=
      mul_nonneg (mul_nonneg (hG.nonneg _) (hψ0 _)) (hD i)
    have hdf : JBd (fun a => ψ (front false a)) (slice M false t - slice M' false t) := hd.slice false ht
    have hdt : JBd (fun a => ψ (front true a)) (slice M true t - slice M' true t) := hd.slice true ht
    cases b
    · have e : slice (kerJ n G M Sj - kerJ n G M' Sj) false t =
          kerJ n (fun y => slice (G y) false t) (slice M false t) (slice Sj false t) -
          kerJ n (fun y => slice (G y) false t) (slice M' false t) (slice Sj false t) := by
        have e1 := slice_kerJ_false (n := n) (G := G) (M := M) (S := Sj) t
        have e2 := slice_kerJ_false (n := n) (G := G) (M := M') (S := Sj) t
        rw [← e1, ← e2]
        rfl
      have := congrFun (congrFun e a') x'
      simp only [slice] at this
      rw [this]
      refine (ih (hG.slice false ht) hF hF' (mono_front hψ false) (fun _ => hψ0 _) hdf n a' x' hx').trans ?_
      exact mul_le_mul_of_nonneg_left (ampD_le_succ hl hX hY1 q p n) (mul_nonneg (hG.nonneg _) (hψ0 _))
    · have key : slice (kerJ n G M Sj - kerJ n G M' Sj) true t =
          (kerJ n (fun y => slice (G y) true t) (slice M false t) (slice Sj false t) -
            kerJ n (fun y => slice (G y) true t) (slice M' false t) (slice Sj false t)) +
          (mulJ (slice M true t - slice M' true t)
              (kerJ (n+1) (fun y => slice (G y) false t) (slice M false t) (slice Sj false t)) +
            mulJ (slice M' true t)
              (kerJ (n+1) (fun y => slice (G y) false t) (slice M false t) (slice Sj false t) -
                kerJ (n+1) (fun y => slice (G y) false t) (slice M' false t) (slice Sj false t))) +
          mulJ (slice Sj true t) (mulJ (slice Sj false t)
            (kerJ (n+2) (fun y => slice (G y) false t) (slice M false t) (slice Sj false t) -
              kerJ (n+2) (fun y => slice (G y) false t) (slice M' false t) (slice Sj false t))) := by
        have e1 := slice_kerJ_true (n := n) (G := G) (M := M) (S := Sj) t
        have e2 := slice_kerJ_true (n := n) (G := G) (M := M') (S := Sj) t
        have e3 : slice (kerJ n G M Sj - kerJ n G M' Sj) true t =
            slice (kerJ n G M Sj) true t - slice (kerJ n G M' Sj) true t := rfl
        rw [e3, e1, e2]
        simp only [mulJ_sub_left, mulJ_sub_right]
        funext a x
        simp only [Pi.add_apply, Pi.sub_apply]
        ring
      have hv := congrFun (congrFun key a') x'
      change (kerJ n G M Sj - kerJ n G M' Sj) (front true a') (front t x') = _ at hv
      rw [hv]
      simp only [Pi.add_apply]
      have T1 := ih (hG.slice true ht) hF hF' (mono_front hψ false) (fun _ => hψ0 _) hdf n a' x' hx'
      have T2 := mulJ_bound (φ := fun a => ψ (front true a)) (ψ := fun a => φ (front false a) *
        ampC q l (1 + R + V + S) (1 + V + S) p (n + 1)) (mono_front hψ true) (hmonoA 1) (fun _ => hψ0 _)
        (hnnA 1) hdt (kerJ_amp (hG.slice false ht) hF (n+1)) a' x' hx'
      have I1 := ih (hG.slice false ht) hF hF' (mono_front hψ false) (fun _ => hψ0 _) hdf (n+1)
      have I2 := ih (hG.slice false ht) hF hF' (mono_front hψ false) (fun _ => hψ0 _) hdf (n+2)
      have T3 := mulJ_bound (φ := fun _ => V) (ψ := fun a => φ (front false a) * ψ (front false a) *
        ampD q l (1 + R + V + S) (1 + V + S) p (n + 1)) (fun _ _ _ => le_rfl) (hmonoD 1) (fun _ => hV)
        (hnnD 1) (hc'.meanBd.slice true ht) I1 a' x' hx'
      have T4i := mulJ_bound (φ := fun _ => S) (ψ := fun a => φ (front false a) * ψ (front false a) *
        ampD q l (1 + R + V + S) (1 + V + S) p (n + 2)) (fun _ _ _ => le_rfl) (hmonoD 2) (fun _ => hS0.le)
        (hnnD 2) (hc.stdBd.slice false ht) I2
      have T4 := mulJ_bound (φ := fun _ => S) (ψ := fun a => 2^p * (S * (φ (front false a) * ψ (front false a) *
        ampD q l (1 + R + V + S) (1 + V + S) p (n + 2)))) (fun _ _ _ => le_rfl)
        (fun _ _ h' => mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hmonoD 2 h') hS0.le) (by positivity))
        (fun _ => hS0.le) (fun a => by have := hnnD 2 a; positivity) (hc.stdBd.slice true ht) T4i a' x' hx'
      refine (abs_add4 _ _ _ _).trans ?_
      have e : ampD q l (1 + R + V + S) (1 + V + S) (p+1) n =
          (1 + R + V + S)^q * ((1 + V + S)^(2*p) * (1 + V + S)^2 *
            (dk q l p n + 2^p * kc q l p (n+1) + 2^p * dk q l p (n+1) + (2^p * 2^p) * dk q l p (n+2))) := by
        unfold ampD
        rw [show 2*(p+1) = 2*p+2 by ring, pow_add]
        simp only [dk]
        rw [show (4:ℝ)^p = 2^p * 2^p by rw [← mul_pow]; norm_num]
      rw [e]
      have := dif_alg (P := φ (front true a')) (Pf := φ (front false a')) (Q := ψ (front true a'))
        (Qf := ψ (front false a')) (Xq := (1 + R + V + S)^q) (Yp := (1 + V + S)^(2*p)) (V := V) (S := S)
        (Y := 1 + V + S) (k1 := kc q l p (n+1)) (d0 := dk q l p n) (d1 := dk q l p (n+1))
        (d2 := dk q l p (n+2)) (c := 2^p) (mono_front_le hG.mono a') (hG.nonneg _) (mono_front_le hψ a')
        (hψ0 _) (by positivity) (by positivity) (kc_nonneg hl _ _ _) (dk_nonneg hl _ _ _) (dk_nonneg hl _ _ _)
        (dk_nonneg hl _ _ _) (by linarith) (by linarith) hV hS0.le hY1 (by positivity)
      beta_reduce at T1 T2 T3 T4
      unfold ampD at T1 T3 T4
      unfold ampC at T2
      linarith

end TensorEngine.DyckTracking
