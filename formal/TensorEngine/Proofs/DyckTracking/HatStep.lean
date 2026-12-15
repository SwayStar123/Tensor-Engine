/- P479 Lemma 2* (B), (C): integrating out the last hat against its causal Gaussian kernel maps hat oscillations to hat
   oscillations. The mask derivative of the kernel integral is Σ_{β ⊆ α} (Π_{α∖β} c) ∫ D β · hn_{|α∖β|}, because the
   kernel depends on the earlier hats only through its mean c·x. -/
import TensorEngine.Proofs.DyckTracking.HatOsc
import TensorEngine.Proofs.DyckTracking.HermiteDeriv

open MeasureTheory Real Filter Finset Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {H k p d : ℕ} {A V S l s Cc : ℝ} {w b : ℕ → ℝ} {c : Fin H → ℝ} {Ż : Row k → ℝ}
  {D : Finset (Fin (H+1)) → Row (H+1) → Row (k+1) → ℝ}

/-- A mask of the earlier hats as a mask of the hats with one more. -/
def lift (β : Finset (Fin H)) : Finset (Fin (H+1)) := β.map Fin.castSuccEmb

lemma lift_insert (i : Fin H) (β : Finset (Fin H)) : insert i.castSucc (lift β) = lift (insert i β) :=
  (Finset.map_insert _ _ _).symm

lemma castSucc_notMem_lift {i : Fin H} {β : Finset (Fin H)} (hi : i ∉ β) : i.castSucc ∉ lift β := by
  simpa [lift] using hi

/-- The test against the `n`-th mean derivative of the last hat's kernel, the row slot being `y + Ż z`. -/
def hatTerm (s : ℝ) (Ż : Row k → ℝ) (D : Finset (Fin (H+1)) → Row (H+1) → Row (k+1) → ℝ)
    (β : Finset (Fin H)) (n : ℕ) (m : ℝ) (x : Row H) (z : Row k) : ℝ :=
  ∫ y, D (lift β) (append x y) (append z (y + Ż z)) * hn n m s y

/-- Integrating the last hat, of conditional law `N(c·x, s²)`, out of `D`; the new row slot is `y + Ż z`. -/
def hatIntegral (c : Fin H → ℝ) (s : ℝ) (Ż : Row k → ℝ)
    (D : Finset (Fin (H+1)) → Row (H+1) → Row (k+1) → ℝ) (α : Finset (Fin H)) (x : Row H) (z : Row k) : ℝ :=
  ∑ β ∈ α.powerset, (∏ a ∈ α \ β, c a) * hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z

lemma dot_update (c x : Fin H → ℝ) (i : Fin H) (t : ℝ) :
    c ⬝ᵥ Function.update x i t = (c ⬝ᵥ x - c i * x i) + c i * t := by
  have h : ∀ a, c a * Function.update x i t a = c a * x a + if a = i then c i * (t - x i) else 0 := fun a => by
    by_cases ha : a = i
    · subst ha
      simp
      ring
    · simp [ha]
  simp only [dotProduct, h, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

lemma norm_update_le (x : Row H) (i : Fin H) {t : ℝ} (ht : |t - x i| < 1) :
    ‖Function.update x i t‖ ≤ ‖x‖ + 1 := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  have hx := norm_le_pi_norm x j
  by_cases hj : j = i
  · subst hj
    have := abs_sub_abs_le_abs_sub t (x j)
    rw [Function.update_self, Real.norm_eq_abs]
    rw [Real.norm_eq_abs] at hx
    linarith
  · rw [Function.update_of_ne hj]
    linarith

lemma HOsc.measurable_line (hD : HOsc A p w D) (α : Finset (Fin (H+1))) (x : Row H) (z : Row k) (a : ℝ) :
    Measurable fun y => D α (append x y) (append z (y + a)) :=
  (hD.meas α).comp (((measurable_snoc H).comp (measurable_const.prodMk measurable_id)).prodMk
    ((measurable_snoc k).comp (measurable_const.prodMk (measurable_id.add_const a))))

lemma HOsc.abs_line_le (hD : HOsc A p w D) (α : Finset (Fin (H+1))) (x : Row H) (z : Row k) (a y : ℝ) :
    |D α (append x y) (append z (y + a))| ≤ A * 2^p * (1 + (‖x‖ + ‖z‖ + |a|) + |y|)^p := by
  refine (hD.growth _ _ _).trans ?_
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hD.nonneg
  rw [← mul_pow] 
  refine pow_le_pow_left₀ (by positivity) ?_ p
  have h1 := Limits.norm_snoc_le x y
  have h2 := Limits.norm_snoc_le z (y + a)
  have h3 := abs_add_le y a
  have := norm_nonneg x
  have := norm_nonneg z
  have := abs_nonneg a
  have := abs_nonneg y
  simp only [append]
  linarith

lemma hasDerivAt_hatTerm (hD : HOsc A p w D) (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) {β : Finset (Fin H)}
    {i : Fin H} (hi : i ∉ β) (n : ℕ) (x : Row H) (z : Row k) :
    HasDerivAt (fun t => hatTerm s Ż D β n (c ⬝ᵥ Function.update x i t) (Function.update x i t) z)
      (hatTerm s Ż D (insert i β) n (c ⬝ᵥ x) x z + c i * hatTerm s Ż D β (n+1) (c ⬝ᵥ x) x z) (x i) := by
  set R : ℝ := ‖x‖ + 1 + ‖z‖ + |Ż z| with hR
  have hR0 : 0 ≤ R := by positivity
  have hline (t : ℝ) (ht : |t - x i| < 1) (α : Finset (Fin (H+1))) (y : ℝ) :
      |D α (append (Function.update x i t) y) (append z (y + Ż z))| ≤ A * 2^p * (1 + R + |y|)^p := by
    refine (hD.abs_line_le α _ z _ y).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ p)
      (by have := hD.nonneg; positivity))
    have := norm_update_le x i ht
    rw [hR]
    linarith
  have hM : (c ⬝ᵥ x - c i * x i) + c i * x i = c ⬝ᵥ x := by ring
  have hupd : ∀ t, c ⬝ᵥ Function.update x i t = (c ⬝ᵥ x - c i * x i) + c i * t := dot_update c x i
  have hdY (t y : ℝ) : HasDerivAt (fun τ => D (lift β) (append (Function.update x i τ) y) (append z (y + Ż z)))
      (D (lift (insert i β)) (append (Function.update x i t) y) (append z (y + Ż z))) t := by
    have h := hD.deriv (lift β) i.castSucc (castSucc_notMem_lift hi) (append (Function.update x i t) y)
      (append z (y + Ż z))
    have e : ∀ τ, Function.update (append (Function.update x i t) y) i.castSucc τ =
        append (Function.update x i τ) y := fun τ => by
      simp [append, Fin.snoc_update]
    have hv : (append (Function.update x i t) y) i.castSucc = t := by simp [append]
    simpa only [e, hv, lift_insert] using h
  have := hasDerivAt_integral_mul_hn (M := c ⬝ᵥ x - c i * x i) (c := c i) (t₀ := x i) (R := R) (s := s) (S := S)
    (l := l) (e := p) (C := A * 2^p)
    (Φ := fun t y => D (lift β) (append (Function.update x i t) y) (append z (y + Ż z)))
    (Φ' := fun t y => D (lift (insert i β)) (append (Function.update x i t) y) (append z (y + Ż z)))
    hl hls hsS (by have := hD.nonneg; positivity) hR0 (fun t => hD.measurable_line _ _ _ _)
    (hD.measurable_line _ _ _ _) (fun t y _ => hdY t y) (fun t y ht => hline t ht _ y)
    (fun t y ht => hline t ht _ y) n
  simp only [hupd, hatTerm]
  simpa only [Function.update_eq_self, hM] using this
