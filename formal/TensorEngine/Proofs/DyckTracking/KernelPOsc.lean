/- P484 Lemma 4.1, analytic core: one Gaussian kernel step maps parametrised oscillations to parametrised oscillations. -/
import TensorEngine.Proofs.DyckTracking.POsc

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {k p : ℕ} {A V S l : ℝ} {q d : ℕ} {w b : Mask p → ℕ → ℝ} {F : Row (k+1) → Jet p} {M : Row k → Jet p}
  {Sj : Jet p}

/-- The std jet: positive on the cube, bounded with its parameter derivatives, regular and measurable. -/
structure Std (S l : ℝ) (Sj : Jet p) : Prop where
  low_pos : 0 < l
  bd : JBd (fun _ => S) Sj
  low : ∀ x, inside x → l ≤ Sj (base p) x
  reg : JReg Sj
  meas : ∀ a, Measurable (Sj a)

lemma Std.nonneg (h : Std S l Sj) : 0 ≤ S := (abs_nonneg _).trans (h.bd (base p) 0 inside_zero)

/-- The kernel step of a test at a row: integrate the last coordinate against the mean/std Gaussian. -/
def stepRow (F : Row (k+1) → Jet p) (M : Row k → Jet p) (Sj : Jet p) (u : Row k) : Jet p :=
  kerJ 0 (fun y => F (append u y)) (M u) Sj

/-- The amplitude constant of `stepRow`. -/
def posCost (V S l : ℝ) (q p : ℕ) : ℝ := (1 + V + S)^(q + 2*p) * (kc q l p 0 + V * dk q l p 0)

lemma posCost_nonneg (hV : 0 ≤ V) (hS : 0 ≤ S) (hl : 0 < l) (q p : ℕ) : 0 ≤ posCost V S l q p := by
  have := kc_nonneg hl q p 0
  have := dk_nonneg hl q p 0
  unfold posCost
  positivity

section Rows

variable (hF : POsc A q w F) (u v : Row k)
include hF

lemma tstRow {R : ℝ} (hR : ‖u‖ ≤ R) : Tst (fun _ => A) R q fun y => F (append u y) where
  mono _ _ _ := le_rfl
  nonneg _ := hF.nonneg
  radius := (norm_nonneg u).trans hR
  meas a := (hF.meas a).comp (((measurable_snoc k).comp (measurable_const.prodMk measurable_fst)).prodMk
    measurable_snd)
  reg _ := hF.reg _
  bound y a x hx := (growth_append hF.nonneg (fun u' => hF.growth u' a x hx) u y).trans
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) q) hF.nonneg)

lemma tstDiff {j : ℕ} (hj : j < k) (huv : apart j u v) :
    Tst (fun a => A * w a j) ‖(u, v)‖ q fun y => F (append u y) - F (append v y) where
  mono _ _ h := mul_le_mul_of_nonneg_left (hF.mono j h) hF.nonneg
  nonneg a := mul_nonneg hF.nonneg (hF.weights a j)
  radius := norm_nonneg _
  meas a := ((hF.meas a).comp (((measurable_snoc k).comp (measurable_const.prodMk measurable_fst)).prodMk
    measurable_snd)).sub ((hF.meas a).comp (((measurable_snoc k).comp (measurable_const.prodMk measurable_fst)).prodMk
    measurable_snd))
  reg _ := (hF.reg _).sub (hF.reg _)
  bound y a x hx := by
    have := (hF.at a hx).pair_bound hj (u, v) y
    simpa [pairDiff, huv] using this

lemma tstCenter {R : ℝ} (hR : ‖v‖ ≤ R) :
    Tst (fun a => A * w a k) R q fun y => F (append v y) - F (append v 0) where
  mono _ _ h := mul_le_mul_of_nonneg_left (hF.mono k h) hF.nonneg
  nonneg a := mul_nonneg hF.nonneg (hF.weights a k)
  radius := (norm_nonneg v).trans hR
  meas a := ((hF.meas a).comp (((measurable_snoc k).comp (measurable_const.prodMk measurable_fst)).prodMk
    measurable_snd)).sub ((hF.meas a).comp (measurable_const.prodMk measurable_snd))
  reg _ := (hF.reg _).sub (hF.reg _)
  bound y a x hx := by
    have ha : apart k (append v y) (append v 0) := by
      intro i hi
      cases i using Fin.lastCases with
      | last => exact absurd rfl hi
      | cast i => simp [append]
    have hn : ‖(append v y, append v 0)‖ ≤ R + |y| := by
      have h1 := snoc_pair v v (y := y) (z := 0) (by simp)
      have e : ‖(v, v)‖ = ‖v‖ := by simp [Prod.norm_def]
      rw [e] at h1
      linarith
    exact (hF.osc k (by omega) _ _ ha a x hx).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith) q) (mul_nonneg hF.nonneg (hF.weights a k)))

end Rows

lemma chanRow (hM : POsc V d b M) (hs : Std S l Sj) (u : Row k) {R : ℝ} (hR : ‖u‖ ≤ R) :
    Chan (V * (1 + R)^d) S l (M u) Sj where
  low_pos := hs.low_pos
  meanBd a x hx := (hM.growth u a x hx).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (by linarith) d) hM.nonneg)
  stdBd := hs.bd
  low := hs.low
  regM := hM.reg u
  regS := hs.reg
  measM a := (hM.meas a).comp (measurable_const.prodMk measurable_id)
  measS := hs.meas

lemma ampC_row {X Y Λ Yb : ℝ} (hX : 0 ≤ X) (hY : 0 ≤ Y) (hl : 0 < l) (hXb : X ≤ Λ * Yb) (hYb : Y ≤ Λ * Yb) (n : ℕ) :
    ampC q l X Y p n ≤ Λ^(q + 2*p) * (Yb^(q + 2*p) * kc q l p n) := by
  have := kc_nonneg hl q p n
  unfold ampC
  have hΛ : 0 ≤ Λ * Yb := hX.trans hXb
  calc X^q * (Y^(2*p) * kc q l p n) ≤ (Λ * Yb)^q * ((Λ * Yb)^(2*p) * kc q l p n) :=
        mul_le_mul (pow_le_pow_left₀ hX hXb q) (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hY hYb _) this)
          (by positivity) (pow_nonneg hΛ q)
    _ = Λ^(q + 2*p) * (Yb^(q + 2*p) * kc q l p n) := by
      rw [pow_add, pow_add, mul_pow, mul_pow]
      ring

lemma ampD_row {X Y Λ Yb : ℝ} (hX : 0 ≤ X) (hY : 0 ≤ Y) (hl : 0 < l) (hXb : X ≤ Λ * Yb) (hYb : Y ≤ Λ * Yb) (n : ℕ) :
    ampD q l X Y p n ≤ Λ^(q + 2*p) * (Yb^(q + 2*p) * dk q l p n) := by
  have := dk_nonneg hl q p n
  unfold ampD
  have hΛ : 0 ≤ Λ * Yb := hX.trans hXb
  calc X^q * (Y^(2*p) * dk q l p n) ≤ (Λ * Yb)^q * ((Λ * Yb)^(2*p) * dk q l p n) :=
        mul_le_mul (pow_le_pow_left₀ hX hXb q) (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hY hYb _) this)
          (by positivity) (pow_nonneg hΛ q)
    _ = Λ^(q + 2*p) * (Yb^(q + 2*p) * dk q l p n) := by
      rw [pow_add, pow_add, mul_pow, mul_pow]
      ring

lemma row_size (hd : 1 ≤ d) {R V S : ℝ} (hR : 0 ≤ R) (hS : 0 ≤ S) :
    1 + R + V * (1 + R)^d + S ≤ (1 + R)^d * (1 + V + S) ∧ 1 + V * (1 + R)^d + S ≤ (1 + R)^d * (1 + V + S) := by
  have h1 : 1 ≤ 1 + R := by linarith
  have hl1 : 1 ≤ (1 + R)^d := one_le_pow₀ h1
  have hl2 : 1 + R ≤ (1 + R)^d := le_self_pow₀ h1 (by omega)
  have := mul_nonneg hS (sub_nonneg.2 hl1)
  constructor <;> nlinarith

lemma growth_alg {A L Ym lam c1 c2 V : ℝ} (hA : 0 ≤ A) (hL : 0 ≤ L) (hYm : 0 ≤ Ym) (hlam : 1 ≤ lam) (hc1 : 0 ≤ c1)
    (hc2 : 0 ≤ c2) (hV : 0 ≤ V) : A * (L * (Ym * c1)) ≤ A * (Ym * (c1 + V * c2)) * (L * lam) := by
  have h : 0 ≤ A * Ym * L * ((lam - 1) * c1 + lam * V * c2) :=
    mul_nonneg (by positivity) (add_nonneg (mul_nonneg (sub_nonneg.2 hlam) hc1)
      (mul_nonneg (mul_nonneg (by linarith) hV) hc2))
  nlinarith

lemma osc_alg {A L Ym lam c1 c2 V wj wk bj : ℝ} (hA : 0 ≤ A) (hL : 0 ≤ L) (hYm : 0 ≤ Ym) (hlam : 1 ≤ lam)
    (hc1 : 0 ≤ c1) (hc2 : 0 ≤ c2) (hV : 0 ≤ V) (hwj : 0 ≤ wj) (hwk : 0 ≤ wk) (hbj : 0 ≤ bj) :
    A * wj * (L * (Ym * c1)) + A * wk * (V * bj * lam) * (L * (Ym * c2)) ≤
      A * (Ym * (c1 + V * c2)) * (wj + bj * wk) * (L * lam) := by
  have hl0 : 0 ≤ lam := by linarith
  have h : 0 ≤ A * Ym * L * ((lam - 1) * c1 * wj + lam * c1 * bj * wk + lam * V * c2 * wj) :=
    mul_nonneg (by positivity) (add_nonneg (add_nonneg (mul_nonneg (mul_nonneg (sub_nonneg.2 hlam) hc1) hwj)
      (by positivity)) (by positivity))
  nlinarith

/-- One kernel step of a parametrised oscillation is a parametrised oscillation (P484 Lemma 4.1). -/
theorem kernel_posc (hF : POsc A q w F) (hM : POsc V d b M) (hs : Std S l Sj) (hd : 1 ≤ d) :
    POsc (A * posCost V S l q p) (d * (q + 2*p + 1)) (fun a j => w a j + b a j * w a k) (stepRow F M Sj) := by
  have hV := hM.nonneg
  have hS := hs.nonneg
  have hl := hs.low_pos
  have hPC := posCost_nonneg hV hS hl q p
  have hkc := kc_nonneg hl q p 0
  have hdk := dk_nonneg hl q p 0
  refine ⟨mul_nonneg hF.nonneg hPC, fun a i => add_nonneg (hF.weights a i) (mul_nonneg (hM.weights a i)
    (hF.weights a k)), fun i a a' h => add_le_add (hF.mono i h) (mul_le_mul (hM.mono i h) (hF.mono k h)
    (hF.weights a k) (hM.weights a' i)), ?_, fun u => kerJ_reg 0 (tstRow hF u le_rfl) (chanRow hM hs u le_rfl),
    fun u a x hx => ?_, fun j hj u v huv a x hx => ?_⟩
  · exact kerJ_meas 0 (Ω := Row k) (G := fun u y => F (append u y)) (M := M) (S := fun _ => Sj)
      (hF.meas.comp (φ := fun z : Row k × ℝ => append z.1 z.2) (measurable_snoc k)) hM.meas
      (fun a => (hs.meas a).comp measurable_snd)
  · have h := kerJ_amp (tstRow hF u le_rfl) (chanRow hM hs u le_rfl) 0 a x hx
    have hsz := row_size hd (norm_nonneg u) hS (V := V)
    have h2 := ampC_row (q := q) (p := p) (by positivity) (by positivity) hl hsz.1 hsz.2 0
    have h3 := growth_alg (A := A) (L := ((1 + ‖u‖)^d)^(q + 2*p)) (Ym := (1 + V + S)^(q + 2*p))
      (lam := (1 + ‖u‖)^d) hF.nonneg (by positivity) (by positivity) (one_le_pow₀ (by linarith [norm_nonneg u]))
      hkc hdk hV
    refine h.trans ((mul_le_mul_of_nonneg_left h2 hF.nonneg).trans (h3.trans (le_of_eq ?_)))
    rw [pow_mul, pow_succ]
    simp only [posCost]
  · have hRn : 0 ≤ ‖(u, v)‖ := norm_nonneg _
    have hu : ‖u‖ ≤ ‖(u, v)‖ := le_max_left _ _
    have hv : ‖v‖ ≤ ‖(u, v)‖ := le_max_right _ _
    have cu := chanRow hM hs u hu
    have cv := chanRow hM hs v hv
    have gu := tstRow hF u hu
    have gv := tstRow hF v hv
    have gd := tstDiff hF u v hj huv
    have gc := tstCenter hF v hv
    have P1 : |kerJ 0 (fun y => F (append u y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M u) Sj a x| ≤
        A * w a j * ampC q l (1 + ‖(u, v)‖ + V * (1 + ‖(u, v)‖)^d + S) (1 + V * (1 + ‖(u, v)‖)^d + S) p 0 := by
      have e : kerJ 0 (fun y => F (append u y) - F (append v y)) (M u) Sj a x =
          kerJ 0 (fun y => F (append u y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M u) Sj a x :=
        kerJ_sub gu gv cu 0 a x hx
      rw [← e]
      exact kerJ_amp gd cu 0 a x hx
    have P2 : |kerJ 0 (fun y => F (append v y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M v) Sj a x| ≤
        A * w a k * (V * b a j * (1 + ‖(u, v)‖)^d) *
          ampD q l (1 + ‖(u, v)‖ + V * (1 + ‖(u, v)‖)^d + S) (1 + V * (1 + ‖(u, v)‖)^d + S) p 0 := by
      have e : (kerJ 0 (fun y => F (append v y)) (M u) Sj - kerJ 0 (fun y => F (append v y)) (M v) Sj) a x =
          (kerJ 0 (fun y => F (append v y) - F (append v 0)) (M u) Sj -
            kerJ 0 (fun y => F (append v y) - F (append v 0)) (M v) Sj) a x :=
        kerJ_center gv cu cv 0 a x hx
      have hdiff : JBd (fun a => V * b a j * (1 + ‖(u, v)‖)^d) (M u - M v) :=
        fun a x hx => hM.osc j hj u v huv a x hx
      have := kerJ_mean gc cu cv (ψ := fun a => V * b a j * (1 + ‖(u, v)‖)^d)
        (fun a a' h => mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hM.mono j h) hV) (by positivity))
        (fun a => by have := hM.weights a j; positivity) hdiff 0 a x hx
      rw [← e] at this
      exact this
    show |kerJ 0 (fun y => F (append u y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M v) Sj a x| ≤ _
    have hsz := row_size hd hRn hS (V := V)
    have hC := ampC_row (q := q) (p := p) (by positivity) (by positivity) hl hsz.1 hsz.2 0
    have hD := ampD_row (q := q) (p := p) (by positivity) (by positivity) hl hsz.1 hsz.2 0
    have hlam : 1 ≤ (1 + ‖(u, v)‖)^d := one_le_pow₀ (by linarith)
    have hwj := hF.weights a j
    have hwk := hF.weights a k
    have hbj := hM.weights a j
    have h3 := osc_alg (A := A) (L := ((1 + ‖(u, v)‖)^d)^(q + 2*p)) (Ym := (1 + V + S)^(q + 2*p))
      (lam := (1 + ‖(u, v)‖)^d) (c1 := kc q l p 0) (c2 := dk q l p 0) (V := V) (wj := w a j) (wk := w a k)
      (bj := b a j) hF.nonneg (by positivity) (by positivity) hlam hkc hdk hV hwj hwk hbj
    have h4 : kerJ 0 (fun y => F (append u y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M v) Sj a x =
        (kerJ 0 (fun y => F (append u y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M u) Sj a x) +
        (kerJ 0 (fun y => F (append v y)) (M u) Sj a x - kerJ 0 (fun y => F (append v y)) (M v) Sj a x) := by
      ring
    rw [h4]
    refine (abs_add_le _ _).trans ((add_le_add P1 P2).trans ?_)
    have hA := hF.nonneg
    have e : (1 + ‖(u, v)‖)^(d * (q + 2*p + 1)) = ((1 + ‖(u, v)‖)^d)^(q + 2*p) * (1 + ‖(u, v)‖)^d := by
      rw [pow_mul, pow_succ]
    rw [e]
    refine le_trans ?_ (h3.trans (le_of_eq ?_))
    · gcongr
    · simp only [posCost]

/-- Without parameters the step is the shipped `kernel`; `kernel_posc` then gives `kernel_osc` with the same shape. -/
theorem kernel_osc_posc {w b : ℕ → ℝ} {f : Row (k+1) → ℝ} {m : Row k → ℝ} {s : ℝ} (hf : Osc A q w f)
    (hm : Osc V d b m) (hd : 1 ≤ d) (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) :
    Osc (A * posCost V S l q 0) (d * (q + 1)) (fun j => w j + b j * w k) (kernel m s f) := by
  have hF : POsc A q (fun _ => w) (fun u (_ : Mask 0) (_ : Param 0) => f u) := hf.toPOsc fun _ => rfl
  have hM : POsc V d (fun _ => b) (fun u (_ : Mask 0) (_ : Param 0) => m u) := hm.toPOsc fun _ => rfl
  have hS : Std S l (fun (_ : Mask 0) (_ : Param 0) => s) :=
    ⟨hl, fun _ _ _ => by simpa [abs_of_nonneg (hl.le.trans hls)] using hsS, fun _ _ => hls, trivial,
      fun _ => measurable_const⟩
  have h := (kernel_posc hF hM hS hd).toOsc rfl
  have e : (fun u => stepRow (fun u (_ : Mask 0) (_ : Param 0) => f u) (fun u (_ : Mask 0) (_ : Param 0) => m u)
      (fun (_ : Mask 0) (_ : Param 0) => s) u (base 0) 0) = kernel m s f := by
    funext u
    have hs0 : 0 < s := hl.trans_le hls
    change ∫ y, f (append u y) * hn 0 (m u) s y = ∫ z, f (append u (m u + s * z)) ∂gaussianReal 0 1
    have hG : Measurable fun y => f (append u y) :=
      hf.meas.comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
    rw [integral_mul_hn (G := fun y => f (append u y)) hG hs0 0 (m u)]
    simp [he]
  rw [e] at h
  simpa using h

end TensorEngine.DyckTracking
