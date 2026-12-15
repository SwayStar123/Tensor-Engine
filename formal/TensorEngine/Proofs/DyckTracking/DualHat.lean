/- P479 Lemma 2* (A), (B), (D): E[Y_t R(Ψ(Ẑ))] is the derivative at 0 of E[R(Ψ(Ẑ + h e_t))] (Cameron–Martin), which the
   hat chain turns into a single kernel step at the hat t whose row slot is shifted by h: the shift lemma bounds it by
   the oscillation of the chain at t, itself bounded by the read-path budget of the Yang links. -/
import TensorEngine.Proofs.DyckTracking.HatChain

open MeasureTheory ProbabilityTheory Finset Real Filter
open scoped Classical Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j k t : ℕ} {U : Usage C M} {n : PosProfile C}
  {N : ι → PosProfile C} {ρ : ι → ℝ} {A V Cc l S : ℝ} {p d : ℕ} {w b : ℕ → ℝ}

/-- The shift of the coordinate `t` of a hat vector of length `j`. -/
def shiftAt (j t : ℕ) (h : ℝ) : Fin j → ℝ := fun a => if a.val = t then h else 0

lemma shiftAt_single (t : Fin k) (h : ℝ) : h • Pi.single t (1 : ℝ) = shiftAt k t h := by
  funext a
  by_cases ha : a = t
  · subst ha
    simp [shiftAt]
  · simp [shiftAt, ha, Fin.val_ne_iff.2 ha]

lemma append_add_shift (ht : t < j) (x : Row j) (y h : ℝ) :
    append x y + shiftAt (j + 1) t h = append (x + shiftAt j t h) y := by
  funext a
  refine Fin.lastCases ?_ (fun a => ?_) a
  · simp [append, shiftAt, ht.ne']
  · simp [append, shiftAt]

lemma append_add_shift_last (x : Row j) (y h : ℝ) :
    append x y + shiftAt (j + 1) j h = append x (y + h) := by
  funext a
  refine Fin.lastCases ?_ (fun a => ?_) a
  · simp [append, shiftAt]
  · simp [append, shiftAt, a.isLt.ne]

omit [Fintype C] [Nonempty C] in
lemma rowOf_append (x : Row j) (y : ℝ) :
    rowOf U n (j + 1) (append x y) = append (rowOf U n j x) (y + yangShift U n j (rowOf U n j x)) := by
  rw [rowOf_succ]
  simp [append]

lemma hn_zero (m s y : ℝ) : hn 0 m s y = gaussDens m s y := by
  simp [hn, he]

lemma hatIntegral_empty (c : Fin j → ℝ) (s : ℝ) (Ż : Row j → ℝ)
    (D : Finset (Fin (j + 1)) → Row (j + 1) → Row (j + 1) → ℝ) (x : Row j) (z : Row j) :
    hatIntegral c s Ż D ∅ x z = ∫ y, gaussDens (c ⬝ᵥ x) s y * D ∅ (append x y) (append z (y + Ż z)) := by
  simp only [hatIntegral, powerset_empty, sum_singleton, sdiff_self, Finset.bot_eq_empty, prod_empty, one_mul,
    card_empty, hatTerm, liftMask, map_empty, hn_zero]
  exact integral_congr_ae (ae_of_all _ fun y => mul_comm _ _)

lemma PolyBounded.sub {f g : Row m → ℝ} (hf : PolyBounded f) (hg : PolyBounded g) : PolyBounded fun u => f u - g u := by
  simpa [sub_eq_add_neg] using hf.add ((PolyBounded.const (-1)).mul hg)

lemma PolyBounded.pow {f : Row m → ℝ} (hf : PolyBounded f) (q : ℕ) : PolyBounded fun u => f u ^ q := by
  induction q with
  | zero => simpa using PolyBounded.const (k := m) 1
  | succ q ih => simpa only [pow_succ] using ih.mul hf

section Level

variable (h : Reusable U K)
include h

lemma polyBounded_line {D : Finset (Fin k) → Row k → Row k → ℝ} (hk : k ≤ K) (hD : HOsc A p w D) (s : Row k)
    (α : Finset (Fin k)) : PolyBounded fun x : Row k => D α x (rowOf U n k (x + s)) := by
  have hx : PolyBounded fun x : Row k => ‖x‖ := ⟨1, 1, fun x => by simp [abs_norm]⟩
  have hs : PolyBounded fun x : Row k => ‖x + s‖ := ⟨1 + ‖s‖, 1, fun x => by
    rw [abs_norm, pow_one]
    nlinarith [norm_add_le x s, norm_nonneg x, norm_nonneg s]⟩
  have hn : PolyBounded fun x : Row k => ‖rowOf U n k (x + s)‖ :=
    PolyBounded.comp_norm (f := fun z : Row k => ‖rowOf U n k z‖) (r := fun x => x + s) (polyBounded_norm_rowOf h hk) hs
  have h1 : PolyBounded fun x : Row k => (1 + ‖x‖ + ‖rowOf U n k (x + s)‖) ^ p :=
    PolyBounded.pow (PolyBounded.add (PolyBounded.add (PolyBounded.const 1) hx) hn) p
  refine PolyBounded.of_abs_le (PolyBounded.mul (PolyBounded.const A) h1) fun x => ?_
  refine (hD.growth α x _).trans ?_
  rw [abs_of_nonneg (by have := hD.nonneg; positivity)]

/-- Integrating the last hat of the prefix `j + 1` out of a hat oscillation, with a shift at an earlier hat `t`: the
chain step on the shifted rows. -/
lemma integral_level (hj : j < K) (hs : 0 < pivot U n j) (ht : t < j) (h' : ℝ)
    {D : Finset (Fin (j + 1)) → Row (j + 1) → Row (j + 1) → ℝ} (hD : HOsc A p w D) :
    ∫ x, D ∅ x (rowOf U n (j + 1) (x + shiftAt (j + 1) t h')) ∂hatLaw U n (j + 1) =
      ∫ x, hatIntegral (hatCoef U n j) (√(pivot U n j)) (yangShift U n j) D ∅ x
        (rowOf U n j (x + shiftAt j t h')) ∂hatLaw U n j := by
  have hm : Measurable fun x : Row (j + 1) => D ∅ x (rowOf U n (j + 1) (x + shiftAt (j + 1) t h')) :=
    (hD.meas ∅).comp (measurable_id.prodMk ((measurable_rowOf h hj).comp (measurable_id.add_const _)))
  rw [integral_hatLaw_succ h hj hm (polyBounded_line h hj hD _ ∅)]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  set z := rowOf U n j (x + shiftAt j t h') with hz
  have e : ∀ y, D ∅ (append x y) (rowOf U n (j + 1) (append x y + shiftAt (j + 1) t h')) =
      D ∅ (append x y) (append z (y + yangShift U n j z)) := fun y => by
    rw [append_add_shift ht, rowOf_append]
  simp only [kernel, e]
  rw [hatIntegral_empty]
  exact integral_affine_gaussianReal (sqrt_pos.2 hs) _ (hD.measurable_line ∅ x z (yangShift U n j z))

end Level

/-- The cost of the shift lemma at the last hat, up to the amplitude, the row weight and the moment. -/
def shiftBound (p : ℕ) (V Cc l S : ℝ) : ℝ :=
  ShiftLemma.shiftConst (1 / (4 * S ^ 2)) (p + 1) * (envC 0 0 l + envC 1 0 l) * ((1 + Cc) ^ p * (2 + Cc + V) ^ (p + 1))

lemma shiftBound_nonneg (hV : 0 ≤ V) (hC : 0 ≤ Cc) (hl : 0 < l) (p : ℕ) : 0 ≤ shiftBound p V Cc l S :=
  mul_nonneg (mul_nonneg (shiftConst_nonneg _ _) (add_nonneg (envC_nonneg 0 le_rfl hl) (envC_nonneg 1 le_rfl hl)))
    (mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _))

section Ctl

variable {ρ V Cc l S : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i)
include h1

lemma ctl_shiftBound (hV : Ctl ρ V) (hC : Ctl ρ Cc) (hl : Ctl ρ fun i => (l i)⁻¹) (hS : Ctl ρ S)
    (hS1 : ∀ i, 1 ≤ S i) (p : ℕ) : Ctl ρ fun i => shiftBound p (V i) (Cc i) (l i) (S i) :=
  ((ctl_shiftConst h1 hS hS1 (p + 1)).mul h1 ((ctl_envC h1 hl 0).add h1 (ctl_envC h1 hl 1))).mul h1
    ((((Ctl.const ρ 1).add h1 hC).pow h1 p).mul h1 ((((Ctl.const ρ 2).add h1 hC).add h1 hV).pow h1 (p + 1)))

end Ctl

section Last

omit [Fintype C] [Nonempty C] in
lemma abs_kernel_diff_le {D : Finset (Fin (t + 1)) → Row (t + 1) → Row (t + 1) → ℝ} (hD : HOsc A p w D)
    (hŻ : Osc V d b (yangShift U n t)) (hd : 1 ≤ d) (hc : ∑ a, |hatCoef U n t a| ≤ Cc) (hl : 0 < l)
    (hls : l ≤ √(pivot U n t)) (hsS : √(pivot U n t) ≤ S) {h' : ℝ} (hh : |h'| ≤ 1) (x : Row t) :
    |∫ y, gaussDens (hatCoef U n t ⬝ᵥ x) (√(pivot U n t)) y *
        (D ∅ (append x y) (append (rowOf U n t x) (y + yangShift U n t (rowOf U n t x) + h')) -
          D ∅ (append x y) (append (rowOf U n t x) (y + yangShift U n t (rowOf U n t x))))| ≤
      |h'| * (A * w t * shiftBound p V Cc l S * (1 + ‖x‖ + ‖rowOf U n t x‖) ^ (p + d * (p + 1))) := by
  have hA := hD.nonneg
  have hwt := hD.weights t
  have hV := hŻ.nonneg
  have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg _).trans hc
  have hS0 : 0 ≤ S := (sqrt_nonneg _).trans hsS
  set z := rowOf U n t x with hz
  set m := hatCoef U n t ⬝ᵥ x with hm
  have hsh := shiftConst_nonneg (1 / (4 * S ^ 2)) (p + 1)
  have hc0 := envC_nonneg 0 (B := 0) le_rfl hl
  have hc1 := envC_nonneg 1 (B := 0) le_rfl hl
  have key := abs_integral_shift_hn_le hD hl hls hsS (∅ : Finset (Fin t)) x z (yangShift U n t z) h' m 0
  simp only [liftMask, map_empty, hn_zero, zero_add] at key
  have e : ∫ y, gaussDens m (√(pivot U n t)) y * (D ∅ (append x y) (append z (y + yangShift U n t z + h')) -
      D ∅ (append x y) (append z (y + yangShift U n t z))) = ∫ y, (D ∅ (append x y) (append z (y + yangShift U n t z + h')) -
      D ∅ (append x y) (append z (y + yangShift U n t z))) * gaussDens m (√(pivot U n t)) y :=
    integral_congr_ae (ae_of_all _ fun y => mul_comm _ _)
  rw [e]
  refine key.trans ?_
  set X := 1 + ‖x‖ + ‖z‖ with hX
  have hX1 : 1 ≤ X := by rw [hX]; linarith [norm_nonneg x, norm_nonneg z]
  have hXd : X ≤ X ^ d := by simpa using pow_le_pow_right₀ hX1 hd
  have h1d : 1 ≤ X ^ d := one_le_pow₀ hX1
  have hm1 : |m| ≤ Cc * X := (abs_dot_le hc x).trans (mul_le_mul_of_nonneg_left (by rw [hX]; linarith [norm_nonneg z]) hCc)
  have ha : |yangShift U n t z| ≤ V * X ^ d :=
    (hŻ.growth z).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by rw [hX]; linarith [norm_nonneg x]) d) hV)
  have a1 : 1 + ‖x‖ + |m| + ‖z‖ ≤ (1 + Cc) * X := by nlinarith
  have a2 : 1 + |m + yangShift U n t z| + |h'| ≤ (2 + Cc + V) * X ^ d := by
    have := abs_add_le m (yangShift U n t z)
    nlinarith [mul_le_mul_of_nonneg_left hXd hCc]
  have hp1 := pow_le_pow_left₀ (by positivity) a1 p
  have hp2 := pow_le_pow_left₀ (by positivity) a2 (p + 1)
  unfold shiftBound
  calc ShiftLemma.shiftConst (1 / (4 * S ^ 2)) (p + 1) * (envC 0 0 l + envC 1 0 l) * (A * w t * (1 + ‖x‖ + |m| + ‖z‖) ^ p) *
        |h'| * (1 + |m + yangShift U n t z| + |h'|) ^ (p + 1)
      ≤ ShiftLemma.shiftConst (1 / (4 * S ^ 2)) (p + 1) * (envC 0 0 l + envC 1 0 l) * (A * w t * ((1 + Cc) * X) ^ p) *
        |h'| * ((2 + Cc + V) * X ^ d) ^ (p + 1) := by gcongr
    _ = _ := by
        rw [mul_pow, mul_pow, ← pow_mul, show p + d * (p + 1) = p + d * (p + 1) from rfl, pow_add]
        ring

end Last

section Chain

variable (h : Reusable U K)
include h

omit h [Fintype C] [Nonempty C] in
/-- A measurable polynomially bounded function of the hats is integrable. -/
lemma integrable_polyBounded {f : Row k → ℝ} (hf : Measurable f) (hb : PolyBounded f) :
    Integrable f (hatLaw U n k) := by
  obtain ⟨A, p, hp⟩ := hb
  exact Integrable.mono' ((CameronMartin.integrable_pow_gaussLaw (hatMat U n k) p).const_mul A)
    hf.aestronglyMeasurable (Filter.Eventually.of_forall fun u => by simpa using hp u)

lemma integrable_moment (hk : k ≤ K) (e : ℕ) :
    Integrable (fun x : Row k => (1 + ‖x‖ + ‖rowOf U n k x‖) ^ e) (hatLaw U n k) := by
  have hx : PolyBounded fun x : Row k => ‖x‖ := ⟨1, 1, fun x => by simp [abs_norm]⟩
  refine integrable_polyBounded ?_ (PolyBounded.pow (PolyBounded.add (PolyBounded.add (PolyBounded.const 1) hx)
    (polyBounded_norm_rowOf h hk)) e)
  have := measurable_rowOf h (U := U) (n := n) hk
  fun_prop

/-- The hat-shifted rows of the levels `t + 1, ..., k` have the same integral, the hats integrated out one by one. -/
lemma chain_level (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j)
    {G : ∀ j, Finset (Fin j) → Row j → Row j → ℝ} (hG : ∀ j ≤ k, ∃ A p w, HOsc A p w (G j))
    (hrec : ∀ j < k, G j = hatIntegral (hatCoef U n j) (√(pivot U n j)) (yangShift U n j) (G (j + 1)))
    (ht : t < k) (h' : ℝ) :
    ∫ x, G k ∅ x (rowOf U n k (x + shiftAt k t h')) ∂hatLaw U n k =
      ∫ x, G (t + 1) ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t h')) ∂hatLaw U n (t + 1) := by
  have key : ∀ j, t + 1 ≤ j → j ≤ k →
      ∫ x, G j ∅ x (rowOf U n j (x + shiftAt j t h')) ∂hatLaw U n j =
        ∫ x, G (t + 1) ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t h')) ∂hatLaw U n (t + 1) := by
    intro j hj
    induction j, hj using Nat.le_induction with
    | base => exact fun _ => rfl
    | succ j hj ih =>
      intro hjk
      obtain ⟨A, q, w, hD⟩ := hG (j + 1) hjk
      rw [integral_level h (by omega) (hp j hjk) (by omega) h' hD,
        ← hrec j hjk, ih (by omega)]
  exact key k ht le_rfl

/-- Shifting the last hat of the level `t + 1` by `h'` moves the integral by at most `|h'|` times the shift cost. -/
lemma abs_level_diff (ht : t < K) (hs : 0 < pivot U n t) {D : Finset (Fin (t + 1)) → Row (t + 1) → Row (t + 1) → ℝ}
    (hD : HOsc A p w D) (hŻ : Osc V d b (yangShift U n t)) (hd : 1 ≤ d) (hc : ∑ a, |hatCoef U n t a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ √(pivot U n t)) (hsS : √(pivot U n t) ≤ S) {h' : ℝ} (hh : |h'| ≤ 1) :
    |∫ x, D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t h')) ∂hatLaw U n (t + 1) -
        ∫ x, D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t 0)) ∂hatLaw U n (t + 1)| ≤
      |h'| * (A * w t * shiftBound p V Cc l S *
        ∫ x, (1 + ‖x‖ + ‖rowOf U n t x‖) ^ (p + d * (p + 1)) ∂hatLaw U n t) := by
  have hm : ∀ a, Measurable fun x : Row (t + 1) => D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t a)) := fun a =>
    (hD.meas ∅).comp (measurable_id.prodMk ((measurable_rowOf h ht).comp (measurable_id.add_const _)))
  have hP : ∀ a, PolyBounded fun x : Row (t + 1) => D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t a)) := fun a =>
    polyBounded_line h ht hD _ ∅
  have hi : ∀ a, Integrable (fun x : Row (t + 1) => D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t a)))
      (hatLaw U n (t + 1)) := fun a => integrable_polyBounded (hm a) (hP a)
  rw [← integral_sub (hi h') (hi 0), integral_hatLaw_succ (f := fun x : Row (t + 1) =>
    D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t h')) - D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t 0))) h ht
    ((hm h').sub (hm 0)) (PolyBounded.sub (hP h') (hP 0))]
  rw [← Real.norm_eq_abs]
  refine (norm_integral_le_of_norm_le (g := fun x => |h'| * (A * w t * shiftBound p V Cc l S *
    (1 + ‖x‖ + ‖rowOf U n t x‖) ^ (p + d * (p + 1)))) ((integrable_moment h ht.le _).const_mul _ |>.const_mul _)
    (ae_of_all _ fun x => ?_)).trans_eq ?_
  · set z := rowOf U n t x with hz
    have e : ∀ y, D ∅ (append x y) (rowOf U n (t + 1) (append x y + shiftAt (t + 1) t h')) -
        D ∅ (append x y) (rowOf U n (t + 1) (append x y + shiftAt (t + 1) t 0)) =
        D ∅ (append x y) (append z (y + (yangShift U n t z + h'))) -
          D ∅ (append x y) (append z (y + yangShift U n t z)) := fun y => by
      rw [append_add_shift_last, append_add_shift_last, rowOf_append, rowOf_append,
        show y + h' + yangShift U n t z = y + (yangShift U n t z + h') by ring, add_zero]
    have hy : Measurable fun y => D ∅ (append x y) (append z (y + (yangShift U n t z + h'))) -
        D ∅ (append x y) (append z (y + yangShift U n t z)) :=
      (hD.measurable_line ∅ x _ _).sub (hD.measurable_line ∅ x _ _)
    have hk : kernel (fun x' => hatCoef U n t ⬝ᵥ x') (√(pivot U n t)) (fun x =>
        D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t h')) -
          D ∅ x (rowOf U n (t + 1) (x + shiftAt (t + 1) t 0))) x =
        ∫ y, gaussDens (hatCoef U n t ⬝ᵥ x) (√(pivot U n t)) y * (D ∅ (append x y) (append z (y + (yangShift U n t z + h'))) -
          D ∅ (append x y) (append z (y + yangShift U n t z))) := by
      unfold kernel
      rw [← integral_affine_gaussianReal (sqrt_pos.2 hs) _ hy]
      exact integral_congr_ae (ae_of_all _ fun y => e _)
    rw [hk, Real.norm_eq_abs]
    simpa [add_assoc] using abs_kernel_diff_le hD hŻ hd hc hl hls hsS hh x
  · rw [integral_const_mul, integral_const_mul]

end Chain

section Dual

variable (h : Reusable U K)
include h

/-- The cancellation of `Y_t R` for a test `R` of the row, for one position and one degree. -/
lemma dual_at (hk : k ≤ K) (H : HatCtl U N ρ k) (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U k (N i) ≤ ρ i) (t : Fin k)
    (q : ℕ) : ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ (i : ι) (A : ℝ) (w : ℕ → ℝ) (R : Row k → ℝ), Osc A q w R →
      |∫ x, dualAt U (N i) k t x * R (rowOf U (N i) k x) ∂hatLaw U (N i) k| ≤
        B * ρ i ^ c * A * wbudget (yangT U (N i)) k t w := by
  obtain ⟨B0, c0, r, hB0, hch⟩ := hatChain h1 (fun j hj => H.step h hk h1 hρ hj) q
  obtain ⟨d, V, Cc, l, S, hd, hV, hC, hl, hS, hP⟩ := H.step h hk h1 hρ t.isLt
  obtain ⟨B2, c2, hB2, hb2⟩ := ((ctl_shiftBound h1 hV hC hl hS (fun i => (hP i).1) (r (t + 1))).mul h1
    (H.moment t t.isLt.le (r (t + 1) + d * (r (t + 1) + 1))))
  refine ⟨B0 * B2, c0 + c2, by positivity, fun i A w R hR => ?_⟩
  obtain ⟨G, v, hGk, hGo, hv, hrec⟩ := hch i A w (Osc.toHOsc R) hR.hOsc
  obtain ⟨hS1, hl0, hls, hsS, hc, hŻ⟩ := hP i
  have hp := H.positive i
  have hGl : ∀ a, ∫ x, G k ∅ x (rowOf U (N i) k (x + shiftAt k t a)) ∂hatLaw U (N i) k =
      ∫ z, R (rowOf U (N i) k (z + a • Pi.single t 1)) ∂hatLaw U (N i) k := fun a => by
    simp [hGk, Osc.toHOsc, shiftAt_single]
  have hRr : Measurable fun z : Row k => R (rowOf U (N i) k z) := hR.meas.comp (measurable_rowOf h hk)
  have hRb : PolyBounded fun z : Row k => R (rowOf U (N i) k z) :=
    PolyBounded.of_abs_le (g := fun z => A * (1 + ‖rowOf U (N i) k z‖) ^ q)
      (PolyBounded.mul (PolyBounded.const A) (PolyBounded.pow (PolyBounded.add (PolyBounded.const 1)
        (polyBounded_norm_rowOf h hk)) q)) fun z => (hR.growth _).trans (le_abs_self _)
  obtain ⟨B, p, hB⟩ := hRb
  have hder := CameronMartin.hasDerivAt_shift_gaussLaw (cholAt_det_unit h hk hp) hRr hB t 0
  simp only [zero_smul, add_zero] at hder
  have hD1 : HOsc (A * B0 * ρ i ^ c0) (r (t + 1)) (v (t + 1)) (G (t + 1)) := hGo (t + 1) t.isLt
  have hX : 0 ≤ shiftBound (r (t + 1)) (V i) (Cc i) (l i) (S i) *
      ∫ x, (1 + ‖x‖ + ‖rowOf U (N i) t x‖) ^ (r (t + 1) + d * (r (t + 1) + 1)) ∂hatLaw U (N i) t :=
    mul_nonneg (shiftBound_nonneg hŻ.nonneg (le_trans (sum_nonneg fun _ _ => abs_nonneg _) hc) hl0 _)
      (integral_nonneg fun x => by positivity)
  set M := A * B0 * ρ i ^ c0 * v (t + 1) t * (shiftBound (r (t + 1)) (V i) (Cc i) (l i) (S i) *
    ∫ x, (1 + ‖x‖ + ‖rowOf U (N i) t x‖) ^ (r (t + 1) + d * (r (t + 1) + 1)) ∂hatLaw U (N i) t) with hM
  have hev : ∀ᶠ a in nhds (0 : ℝ), ‖(∫ z, R (rowOf U (N i) k (z + a • Pi.single t 1)) ∂hatLaw U (N i) k) -
      ∫ z, R (rowOf U (N i) k (z + (0 : ℝ) • Pi.single t 1)) ∂hatLaw U (N i) k‖ ≤ M * ‖a - 0‖ := by
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) one_pos] with a ha
    have ha1 : |a| ≤ 1 := by simpa using (mem_ball_zero_iff.1 ha).le
    have e : ∀ a, ∫ z, R (rowOf U (N i) k (z + a • Pi.single t 1)) ∂hatLaw U (N i) k =
        ∫ x, G (t + 1) ∅ x (rowOf U (N i) (t + 1) (x + shiftAt (t + 1) t a)) ∂hatLaw U (N i) (t + 1) := fun a => by
      rw [← hGl, chain_level h hk hp (fun j hj => ⟨_, _, _, hGo j hj⟩) hrec t.isLt a]
    rw [e, e, Real.norm_eq_abs, sub_zero, Real.norm_eq_abs]
    calc _ ≤ |a| * (A * B0 * ρ i ^ c0 * v (t + 1) t * shiftBound (r (t + 1)) (V i) (Cc i) (l i) (S i) *
          ∫ x, (1 + ‖x‖ + ‖rowOf U (N i) t x‖) ^ (r (t + 1) + d * (r (t + 1) + 1)) ∂hatLaw U (N i) t) :=
          abs_level_diff h (t.isLt.trans_le hk) (hp t t.isLt) hD1 hŻ hd hc hl0 hls hsS ha1
      _ = _ := by rw [hM]; ring
  have hP0 : 0 ≤ A * B0 * ρ i ^ c0 :=
    mul_nonneg (mul_nonneg hR.nonneg hB0) (pow_nonneg (zero_le_one.trans (h1 i)) _)
  have hM0 : 0 ≤ M := mul_nonneg (mul_nonneg hP0 (hD1.weights t)) hX
  have hlip := hder.le_of_lip' hM0 hev
  have hX2 : shiftBound (r (t + 1)) (V i) (Cc i) (l i) (S i) *
      ∫ x, (1 + ‖x‖ + ‖rowOf U (N i) t x‖) ^ (r (t + 1) + d * (r (t + 1) + 1)) ∂hatLaw U (N i) t ≤
        B2 * ρ i ^ c2 := (le_abs_self _).trans (hb2 i)
  have hvw : v (t + 1) t ≤ wbudget (yangT U (N i)) k t w := hv (t + 1) t.isLt t (Nat.lt_succ_self _)
  have hw0 : 0 ≤ wbudget (yangT U (N i)) k t w := (hD1.weights t).trans hvw
  rw [Real.norm_eq_abs] at hlip
  calc _ ≤ M := hlip
    _ = (A * B0 * ρ i ^ c0) * (v (t + 1) t * (shiftBound (r (t + 1)) (V i) (Cc i) (l i) (S i) *
      ∫ x, (1 + ‖x‖ + ‖rowOf U (N i) t x‖) ^ (r (t + 1) + d * (r (t + 1) + 1)) ∂hatLaw U (N i) t)) := by
        rw [hM]; ring
    _ ≤ (A * B0 * ρ i ^ c0) * (wbudget (yangT U (N i)) k t w * (B2 * ρ i ^ c2)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul hvw hX2 hX hw0) hP0
    _ = _ := by rw [pow_add]; ring

variable (U N ρ) in
/-- P479 Lemma 2*: for every degree, `Y_t R` has expectation at most a polynomial in the size times the amplitude and the
read-path budget of the row weights of `R`, uniformly in the position `t`, with the expectation over the Gaussian hats. -/
def DualCancellation (k : ℕ) : Prop :=
  ∀ q : ℕ, ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ (t : Fin k) (i : ι) (A : ℝ) (w : ℕ → ℝ) (R : Row k → ℝ), Osc A q w R →
    |∫ x, dualAt U (N i) k t x * R (rowOf U (N i) k x) ∂hatLaw U (N i) k| ≤
      B * ρ i ^ c * A * wbudget (yangT U (N i)) k t w

/-- Lemma 2*: the dual cancellation holds under the controlled hat laws. -/
theorem dual_hat (hk : k ≤ K) (H : HatCtl U N ρ k) (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    DualCancellation U N ρ k := fun q => by
  obtain ⟨B, c, hB, hb⟩ := exists_uniform h1 (k := k)
    (P := fun t i X => ∀ (ht : t < k) (A : ℝ) (w : ℕ → ℝ) (R : Row k → ℝ), Osc A q w R →
      |∫ x, dualAt U (N i) k ⟨t, ht⟩ x * R (rowOf U (N i) k x) ∂hatLaw U (N i) k| ≤
        X * A * wbudget (yangT U (N i)) k t w)
    (fun t i X X' hX hP ht A w R hR => (hP ht A w R hR).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right hX hR.nonneg) (wbudget_nonneg (fun k' _ j => transferWith_nonneg U
        (fun k r => yangW_nonneg k r) k' j) hR.weights)))
    fun t ht => (dual_at h hk H h1 hρ ⟨t, ht⟩ q).imp fun B => .imp fun c ⟨hB, hb⟩ =>
      ⟨hB, fun i _ => hb i⟩
  exact ⟨B, c, hB, fun t i A w R hR => hb t t.isLt i t.isLt A w R hR⟩

end Dual

end TensorEngine.DyckTracking
