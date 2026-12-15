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
    card_empty, hatTerm, lift, map_empty, hn_zero]
  exact integral_congr_ae (ae_of_all _ fun y => mul_comm _ _)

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

variable (U n) in
/-- The cost of the shift lemma at the last hat, up to the amplitude, the row weight and the moment. -/
def shiftBound (p : ℕ) (V Cc l S : ℝ) : ℝ :=
  ShiftLemma.shiftConst (1 / (4 * S ^ 2)) (p + 1) * (envC 0 0 l + envC 1 0 l) * ((1 + Cc) ^ p * (2 + Cc + V) ^ (p + 1))

section Last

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
  simp only [lift, map_empty, hn_zero, zero_add] at key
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

end TensorEngine.DyckTracking
