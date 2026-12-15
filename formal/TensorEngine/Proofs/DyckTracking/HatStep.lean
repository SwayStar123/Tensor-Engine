/- P479 Lemma 2* (B), (C): integrating out the last hat against its causal Gaussian kernel maps hat oscillations to hat
   oscillations. The mask derivative of the kernel integral is Σ_{β ⊆ α} (Π_{α∖β} c) ∫ D β · hn_{|α∖β|}, because the
   kernel depends on the earlier hats only through its mean c·x. -/
import TensorEngine.Proofs.DyckTracking.HatOsc
import TensorEngine.Proofs.DyckTracking.HermiteDeriv
import TensorEngine.Proofs.Gaussian.ShiftLemma

open MeasureTheory Real Filter Finset Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {H k p d : ℕ} {A V S l s Cc : ℝ} {w b : ℕ → ℝ} {c : Fin H → ℝ} {Ż : Row k → ℝ}
  {D : Finset (Fin (H+1)) → Row (H+1) → Row (k+1) → ℝ}

/-- A mask of the earlier hats as a mask of the hats with one more. -/
def liftMask (β : Finset (Fin H)) : Finset (Fin (H+1)) := β.map Fin.castSuccEmb

lemma liftMask_insert (i : Fin H) (β : Finset (Fin H)) : insert i.castSucc (liftMask β) = liftMask (insert i β) :=
  (Finset.map_insert _ _ _).symm

lemma castSucc_notMem_lift {i : Fin H} {β : Finset (Fin H)} (hi : i ∉ β) : i.castSucc ∉ liftMask β := by
  simpa [liftMask] using hi

/-- The test against the `n`-th mean derivative of the last hat's kernel, the row slot being `y + Ż z`. -/
def hatTerm (s : ℝ) (Ż : Row k → ℝ) (D : Finset (Fin (H+1)) → Row (H+1) → Row (k+1) → ℝ)
    (β : Finset (Fin H)) (n : ℕ) (m : ℝ) (x : Row H) (z : Row k) : ℝ :=
  ∫ y, D (liftMask β) (append x y) (append z (y + Ż z)) * hn n m s y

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
  simp only [dotProduct, h, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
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
  have hA := hD.nonneg
  set R : ℝ := ‖x‖ + 1 + ‖z‖ + |Ż z| with hR
  have hR0 : 0 ≤ R := by positivity
  have hline (t : ℝ) (ht : |t - x i| < 1) (α : Finset (Fin (H+1))) (y : ℝ) :
      |D α (append (Function.update x i t) y) (append z (y + Ż z))| ≤ A * 2^p * (1 + R + |y|)^p := by
    refine (hD.abs_line_le α _ z _ y).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ p)
      (by positivity))
    have := norm_update_le x i ht
    rw [hR]
    linarith
  have hM : (c ⬝ᵥ x - c i * x i) + c i * x i = c ⬝ᵥ x := by ring
  have hupd : ∀ t, c ⬝ᵥ Function.update x i t = (c ⬝ᵥ x - c i * x i) + c i * t := dot_update c x i
  have hdY (t y : ℝ) : HasDerivAt (fun τ => D (liftMask β) (append (Function.update x i τ) y) (append z (y + Ż z)))
      (D (liftMask (insert i β)) (append (Function.update x i t) y) (append z (y + Ż z))) t := by
    have h := hD.deriv (liftMask β) i.castSucc (castSucc_notMem_lift hi) (append (Function.update x i t) y)
      (append z (y + Ż z))
    have e : ∀ τ, Function.update (append (Function.update x i t) y) i.castSucc τ =
        append (Function.update x i τ) y := fun τ => by
      simp [append, Fin.snoc_update]
    have hv : (append (Function.update x i t) y) i.castSucc = t := by simp [append]
    simpa only [e, hv, liftMask_insert] using h
  have := hasDerivAt_integral_mul_hn (M := c ⬝ᵥ x - c i * x i) (c := c i) (t₀ := x i) (R := R) (s := s) (S := S)
    (l := l) (e := p) (C := A * 2^p)
    (Φ := fun t y => D (liftMask β) (append (Function.update x i t) y) (append z (y + Ż z)))
    (Φ' := fun t y => D (liftMask (insert i β)) (append (Function.update x i t) y) (append z (y + Ż z)))
    hl hls hsS (by positivity) hR0 (fun t => hD.measurable_line _ _ _ _)
    (hD.measurable_line _ _ _ _) (fun t y _ => hdY t y) (fun t y ht => hline t ht _ y)
    (fun t y ht => hline t ht _ y) n
  simp only [hupd, hatTerm]
  simpa only [Function.update_eq_self, hM] using this

theorem hasDerivAt_hatIntegral (hD : HOsc A p w D) (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S)
    {α : Finset (Fin H)} {i : Fin H} (hi : i ∉ α) (x : Row H) (z : Row k) :
    HasDerivAt (fun t => hatIntegral c s Ż D α (Function.update x i t) z)
      (hatIntegral c s Ż D (insert i α) x z) (x i) := by
  have hβ : ∀ β ∈ α.powerset, i ∉ β := fun β hb hib => hi (mem_powerset.1 hb hib)
  have hsum := HasDerivAt.fun_sum (u := α.powerset) (x := x i)
    (A := fun β t => (∏ a ∈ α \ β, c a) *
      hatTerm s Ż D β (α \ β).card (c ⬝ᵥ Function.update x i t) (Function.update x i t) z)
    (A' := fun β => (∏ a ∈ α \ β, c a) * (hatTerm s Ż D (insert i β) (α \ β).card (c ⬝ᵥ x) x z +
      c i * hatTerm s Ż D β ((α \ β).card + 1) (c ⬝ᵥ x) x z))
    fun β hb => (hasDerivAt_hatTerm hD hl hls hsS (hβ β hb) _ x z).const_mul _
  refine hsum.congr_deriv ?_
  unfold hatIntegral
  rw [sum_powerset_insert hi, add_comm]
  simp only [mul_add, sum_add_distrib]
  refine congrArg₂ _ (sum_congr rfl fun β hb => ?_) (sum_congr rfl fun β hb => ?_)
  · have hiβ := hβ β hb
    have e : insert i α \ insert i β = α \ β := by
      rw [insert_sdiff_insert, sdiff_insert_of_notMem hi]
    rw [e]
  · have hiβ := hβ β hb
    have hsub := mem_powerset.1 hb
    have e : insert i α \ β = insert i (α \ β) := insert_sdiff_of_notMem α hiβ
    have hn : i ∉ α \ β := fun h => hi (mem_sdiff.1 h).1
    rw [e, card_insert_of_notMem hn, prod_insert hn]
    ring

lemma measurable_dot (c : Fin H → ℝ) : Measurable fun x : Row H => c ⬝ᵥ x := by
  unfold dotProduct
  fun_prop

lemma measurable_hatTerm (hD : HOsc A p w D) (hŻ : Measurable Ż) (β : Finset (Fin H)) (n : ℕ) :
    Measurable fun q : Row H × Row k => hatTerm s Ż D β n (c ⬝ᵥ q.1) q.1 q.2 := by
  have hx : Measurable fun r : (Row H × Row k) × ℝ => append r.1.1 r.2 :=
    (measurable_snoc H).comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
  have hz : Measurable fun r : (Row H × Row k) × ℝ => append r.1.2 (r.2 + Ż r.1.2) :=
    (measurable_snoc k).comp ((measurable_snd.comp measurable_fst).prodMk
      (measurable_snd.add (hŻ.comp (measurable_snd.comp measurable_fst))))
  have hF : Measurable fun r : (Row H × Row k) × ℝ =>
      D (liftMask β) (append r.1.1 r.2) (append r.1.2 (r.2 + Ż r.1.2)) * hn n (c ⬝ᵥ r.1.1) s r.2 :=
    ((hD.meas (liftMask β)).comp (hx.prodMk hz)).mul
      ((measurable_hn n).comp (((measurable_dot c).comp (measurable_fst.comp measurable_fst)).prodMk
        (measurable_const.prodMk measurable_snd)))
  exact hF.stronglyMeasurable.integral_prod_right'.measurable

lemma measurable_hatIntegral (hD : HOsc A p w D) (hŻ : Measurable Ż) (α : Finset (Fin H)) :
    Measurable fun q : Row H × Row k => hatIntegral c s Ż D α q.1 q.2 :=
  Finset.measurable_sum _ fun β _ => (measurable_hatTerm hD hŻ β _).const_mul _

/-- Summing a nonnegative function of the complementary size over the sub-masks. -/
lemma sum_powerset_card_le (f : ℕ → ℝ) (hf : ∀ n, 0 ≤ f n) (α : Finset (Fin H)) :
    ∑ β ∈ α.powerset, f (α \ β).card ≤ 2^H * ∑ n ∈ range (H+1), f n := by
  have h1 : ∀ β ∈ α.powerset, f (α \ β).card ≤ ∑ n ∈ range (H+1), f n := fun β _ =>
    single_le_sum (fun n _ => hf n) (mem_range.2 (Nat.lt_succ_of_le
      ((card_le_card sdiff_subset).trans (card_le_univ α |>.trans (by simp)))))
  refine (sum_le_sum h1).trans ?_
  rw [sum_const, card_powerset, nsmul_eq_mul]
  push_cast
  exact mul_le_mul_of_nonneg_right (pow_le_pow_right₀ one_le_two (card_le_univ α |>.trans (by simp)))
    (sum_nonneg fun n _ => hf n)

lemma abs_prod_le (hc : ∑ a, |c a| ≤ Cc) (t : Finset (Fin H)) : |∏ a ∈ t, c a| ≤ Cc ^ t.card := by
  rw [abs_prod]
  refine (Finset.prod_le_prod₀ (fun a _ => abs_nonneg _) fun a _ => ?_).trans_eq (prod_const _)
  exact (single_le_sum (f := fun a => |c a|) (fun a _ => abs_nonneg _) (mem_univ a)).trans hc

lemma abs_dot_le (hc : ∑ a, |c a| ≤ Cc) (x : Row H) : |c ⬝ᵥ x| ≤ Cc * ‖x‖ := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ a, |c a * x a| ≤ ∑ a, |c a| * ‖x‖ := sum_le_sum fun a _ => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (norm_le_pi_norm x a) (abs_nonneg _)
    _ ≤ Cc * ‖x‖ := by
        rw [← sum_mul]
        exact mul_le_mul_of_nonneg_right hc (norm_nonneg _)

/-- The cost of testing a degree `p` polynomial against the `n`-th mean derivative of a kernel with scale in `[l, S]`. -/
def growCost (p : ℕ) (V Cc l S : ℝ) (n : ℕ) : ℝ := 2^p * ((1 + V + Cc + S)^p * hCost n p / l^n)

/-- The cost of the shift lemma for the row-slot oscillation at Hermite order `n`. -/
def shiftCost (p : ℕ) (V Cc l S : ℝ) (n : ℕ) : ℝ :=
  ShiftLemma.shiftConst (1 / (4 * S^2)) (p + (n+1)) * (envC n 0 l + envC (n+1) 0 l) *
    ((1 + Cc)^p * V * (1 + Cc + 3 * V)^(p + (n+1)))

/-- The amplitude cost of one hat step over masks of at most `H` hats. -/
def stepCost (H p : ℕ) (V Cc l S : ℝ) : ℝ :=
  2^H * ∑ n ∈ range (H+1), Cc^n * (growCost p V Cc l S n + shiftCost p V Cc l S n)

/-- The degree of one hat step. -/
def stepDeg (H p d : ℕ) : ℕ := p + d * (p + H + 2)

lemma shiftConst_nonneg (b : ℝ) (n : ℕ) : 0 ≤ ShiftLemma.shiftConst b n := by
  unfold ShiftLemma.shiftConst ShiftLemma.phi
  have : 0 ≤ ∫ y : ℝ, (1 + |y|) ^ n * Real.exp (-(b / 2) * y ^ 2) := integral_nonneg fun y => by positivity
  positivity

lemma growCost_nonneg (hV : 0 ≤ V) (hCc : 0 ≤ Cc) (hl : 0 < l) (hS : 0 ≤ S) (n : ℕ) :
    0 ≤ growCost p V Cc l S n := by
  have := hCost_nonneg n p
  unfold growCost
  positivity

lemma shiftCost_nonneg (hV : 0 ≤ V) (hCc : 0 ≤ Cc) (hl : 0 < l) (n : ℕ) : 0 ≤ shiftCost p V Cc l S n := by
  have := shiftConst_nonneg (1 / (4 * S^2)) (p + (n+1))
  have := envC_nonneg n (B := 0) le_rfl hl
  have := envC_nonneg (n+1) (B := 0) le_rfl hl
  unfold shiftCost
  positivity

lemma stepCost_nonneg (hV : 0 ≤ V) (hCc : 0 ≤ Cc) (hl : 0 < l) (hS : 0 ≤ S) :
    0 ≤ stepCost H p V Cc l S := by
  unfold stepCost
  refine mul_nonneg (by positivity) (sum_nonneg fun n _ => mul_nonneg (by positivity)
    (add_nonneg (growCost_nonneg hV hCc hl hS n) (shiftCost_nonneg hV hCc hl n)))

lemma size_le (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc) (hsS : s ≤ S) (hs : 0 ≤ s) (x : Row H)
    {z : Row k} {Z : ℝ} (hZ : ‖z‖ ≤ Z) :
    1 + (‖x‖ + Z + |Ż z|) + |c ⬝ᵥ x| + s ≤ (1 + V + Cc + S) * (1 + ‖x‖ + Z)^d := by
  have hZ0 : 0 ≤ Z := (norm_nonneg _).trans hZ
  have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
  set X := 1 + ‖x‖ + Z with hX
  have hX1 : 1 ≤ X := by
    rw [hX]
    linarith [norm_nonneg x]
  have hXd : X ≤ X^d := by simpa using pow_le_pow_right₀ hX1 hd
  have h1d : 1 ≤ X^d := hX1.trans hXd
  have hŻz : |Ż z| ≤ V * X^d := by
    refine (hŻ.growth z).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ d) hŻ.nonneg)
    rw [hX]
    linarith [norm_nonneg x]
  have hm := abs_dot_le hc x
  have hS : s ≤ S * X^d := hsS.trans (le_mul_of_one_le_right (hs.trans hsS) h1d)
  have hxX : ‖x‖ ≤ X := by
    rw [hX]
    linarith
  have hm' : |c ⬝ᵥ x| ≤ Cc * X^d := hm.trans (mul_le_mul_of_nonneg_left (hxX.trans hXd) hCc)
  have e : (1 + V + Cc + S) * X^d = X^d + V * X^d + Cc * X^d + S * X^d := by ring
  have e' : 1 + (‖x‖ + Z + |Ż z|) + |c ⬝ᵥ x| + s = X + |Ż z| + |c ⬝ᵥ x| + s := by
    rw [hX]
    ring
  rw [e, e']
  linarith

/-- Testing against the kernel costs the growth cost, for a test of the last hat that is polynomially bounded in the
row and the row's centre `Ż z`. -/
lemma abs_integral_hn_le (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc) (hl : 0 < l) (hls : l ≤ s)
    (hsS : s ≤ S) {x : Row H} {z : Row k} {Z C : ℝ} (hZ : ‖z‖ ≤ Z) (hC : 0 ≤ C) {G : ℝ → ℝ} (hG : Measurable G)
    (hgr : ∀ y, |G y| ≤ C * (1 + (‖x‖ + Z + |Ż z|) + |y|)^p) (n : ℕ) :
    |∫ y, G y * hn n (c ⬝ᵥ x) s y| ≤ C * ((1 + V + Cc + S)^p * hCost n p / l^n) * (1 + ‖x‖ + Z)^(d * p) := by
  have hs : 0 < s := hl.trans_le hls
  have hZ0 : 0 ≤ Z := (norm_nonneg _).trans hZ
  have h := abs_integral_mul_hn_le hG hgr hC (by positivity : 0 ≤ ‖x‖ + Z + |Ż z|) hs n (c ⬝ᵥ x)
  refine h.trans ?_
  have hsz := size_le hŻ hd hc hsS hs.le x hZ
  have hV := hŻ.nonneg
  have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
  have hS0 : 0 ≤ S := hs.le.trans hsS
  have hpow : (1 + (‖x‖ + Z + |Ż z|) + |c ⬝ᵥ x| + s)^p ≤ ((1 + V + Cc + S) * (1 + ‖x‖ + Z)^d)^p :=
    pow_le_pow_left₀ (by positivity) hsz p
  have hCost0 := hCost_nonneg n p
  have hsn : 1 / s^n ≤ 1 / l^n := one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ hl.le hls n)
  calc C * (1 + (‖x‖ + Z + |Ż z|) + |c ⬝ᵥ x| + s)^p * hCost n p / s^n
      = C * (1 + (‖x‖ + Z + |Ż z|) + |c ⬝ᵥ x| + s)^p * hCost n p * (1 / s^n) := by ring
    _ ≤ C * ((1 + V + Cc + S) * (1 + ‖x‖ + Z)^d)^p * hCost n p * (1 / l^n) := by gcongr
    _ = _ := by
        rw [mul_pow, ← pow_mul]
        ring

lemma abs_hatTerm_le (hD : HOsc A p w D) (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) (β : Finset (Fin H)) (n : ℕ) (x : Row H) (z : Row k) :
    |hatTerm s Ż D β n (c ⬝ᵥ x) x z| ≤ A * growCost p V Cc l S n * (1 + ‖x‖ + ‖z‖)^(d * p) := by
  have hA := hD.nonneg
  have h := abs_integral_hn_le (c := c) hŻ hd hc hl hls hsS (le_refl ‖z‖)
    (by positivity : 0 ≤ A * 2^p) (hD.measurable_line (liftMask β) x z (Ż z))
    (fun y => hD.abs_line_le (liftMask β) x z (Ż z) y) n
  refine (show |hatTerm s Ż D β n (c ⬝ᵥ x) x z| ≤ _ from h).trans_eq ?_
  unfold growCost
  ring

/-- The sum over sub-masks of per-order bounds is controlled by the step cost. -/
lemma sum_powerset_le_stepCost (hCc : 0 ≤ Cc) (g : ℕ → ℝ)
    (hg0 : ∀ n, 0 ≤ g n) (hg : ∀ n, g n ≤ growCost p V Cc l S n + shiftCost p V Cc l S n) (α : Finset (Fin H)) :
    ∑ β ∈ α.powerset, Cc^(α \ β).card * g (α \ β).card ≤ stepCost H p V Cc l S := by
  refine (sum_powerset_card_le (fun n => Cc^n * g n) (fun n => mul_nonneg (by positivity) (hg0 n)) α).trans ?_
  unfold stepCost
  exact mul_le_mul_of_nonneg_left (sum_le_sum fun n _ => mul_le_mul_of_nonneg_left (hg n) (by positivity))
    (by positivity)

lemma abs_hatIntegral_le (hD : HOsc A p w D) (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) (α : Finset (Fin H)) (x : Row H) (z : Row k) :
    |hatIntegral c s Ż D α x z| ≤ A * stepCost H p V Cc l S * (1 + ‖x‖ + ‖z‖)^(stepDeg H p d) := by
  have hs : 0 < s := hl.trans_le hls
  have hA := hD.nonneg
  have hV := hŻ.nonneg
  have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
  have hS0 : 0 ≤ S := hs.le.trans hsS
  have hX1 : 1 ≤ 1 + ‖x‖ + ‖z‖ := by linarith [norm_nonneg x, norm_nonneg z]
  have hN : d * p ≤ stepDeg H p d := by
    unfold stepDeg
    nlinarith [Nat.zero_le (d * (H + 2)), Nat.zero_le p]
  have hpow := pow_le_pow_right₀ hX1 hN
  have hg0 := growCost_nonneg (p := p) hV hCc hl hS0
  unfold hatIntegral
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have hterm : ∀ β ∈ α.powerset, |(∏ a ∈ α \ β, c a) * hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z| ≤
      A * (1 + ‖x‖ + ‖z‖)^(d * p) * (Cc^(α \ β).card * growCost p V Cc l S (α \ β).card) := fun β _ => by
    rw [abs_mul]
    calc |∏ a ∈ α \ β, c a| * |hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z|
        ≤ Cc^(α \ β).card * (A * growCost p V Cc l S (α \ β).card * (1 + ‖x‖ + ‖z‖)^(d * p)) :=
          mul_le_mul (abs_prod_le hc _) (abs_hatTerm_le hD hŻ hd hc hl hls hsS β _ x z) (abs_nonneg _)
            (by positivity)
      _ = _ := by ring
  refine (sum_le_sum hterm).trans ?_
  rw [← mul_sum]
  have := sum_powerset_le_stepCost (p := p) (V := V) (l := l) (S := S) hCc (growCost p V Cc l S) hg0
    (fun n => le_add_of_nonneg_right (shiftCost_nonneg hV hCc hl n)) α
  calc A * (1 + ‖x‖ + ‖z‖)^(d * p) * ∑ β ∈ α.powerset, Cc^(α \ β).card * growCost p V Cc l S (α \ β).card
      ≤ A * (1 + ‖x‖ + ‖z‖)^(d * p) * stepCost H p V Cc l S := mul_le_mul_of_nonneg_left this (by positivity)
    _ ≤ A * (1 + ‖x‖ + ‖z‖)^(stepDeg H p d) * stepCost H p V Cc l S :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow hA) (stepCost_nonneg hV hCc hl hS0)
    _ = _ := by ring
