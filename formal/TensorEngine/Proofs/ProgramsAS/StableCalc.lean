/- Closure calculus of `StableLipAt`: constants, Lipschitz functions of the row or of the moments (`MomLipAt`), sums,
   Lipschitz compositions, products (a q = 0 factor times a q = 0 factor bounded near m0 stays q = 0; in general q₁
   and q₂ give q₁ + q₂ + 1). -/
import TensorEngine.Proofs.Programs.General.RowBasic
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.ProgramsAS.StableLip

noncomputable section

namespace TensorEngine.ProgramsAS

open TensorEngine.Programs (eg eg_lip)
open TensorEngine.Programs.GenX (Lip)

variable {q : ℕ} {a k : ℕ} {h h₁ h₂ : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {m0 : Fin a → ℝ}

/-- Constants, degree and polynomial weight may be enlarged and the radius shrunk. -/
theorem StableLipBnd.mono {q q' : ℕ} {r r' L L' : ℝ} {p p' : ℕ} (hb : StableLipBnd q h m0 r L p)
    (hr : r' ≤ r) (hq : q ≤ q') (hL : |L| ≤ L') (hp : p ≤ p') : StableLipBnd q' h m0 r' L' p' := by
  intro m u u' hm
  have h1 := hb m u u' (hm.trans hr)
  have hX : 1 ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u, norm_nonneg u']
  have hw : (1 + ‖u'‖) ^ p ≤ (1 + ‖u'‖) ^ p' := pow_le_pow_right₀ (by linarith [norm_nonneg u']) hp
  have hT : 0 ≤ min 1 (‖m - m0‖ + ‖u - u'‖) := le_min zero_le_one (by positivity)
  have hE : 0 ≤ ‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 (‖m - m0‖ + ‖u - u'‖) :=
    add_nonneg (norm_nonneg _) (mul_nonneg (by positivity) hT)
  have hQ : (1 + ‖u‖ + ‖u'‖) ^ q ≤ (1 + ‖u‖ + ‖u'‖) ^ q' := pow_le_pow_right₀ hX hq
  have hQ0 : 0 ≤ (1 + ‖u‖ + ‖u'‖) ^ q := by positivity
  calc |h m u - h m0 u'| ≤ L * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 (‖m - m0‖ + ‖u - u'‖)) :=
        h1
    _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 (‖m - m0‖ + ‖u - u'‖)) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) hQ0) hE
    _ ≤ L' * (1 + ‖u‖ + ‖u'‖) ^ q' * (‖u - u'‖ + (1 + ‖u'‖) ^ p' * min 1 (‖m - m0‖ + ‖u - u'‖)) :=
        mul_le_mul (mul_le_mul hL hQ hQ0 ((abs_nonneg L).trans hL))
          (add_le_add_right (mul_le_mul_of_nonneg_right hw hT) _) hE
          (mul_nonneg ((abs_nonneg L).trans hL) (hQ0.trans hQ))

theorem stableLipAt_const (c : ℝ) : StableLipAt q (fun (_ : Fin a → ℝ) (_ : Fin k → ℝ) => c) m0 :=
  ⟨1, 0, 0, one_pos, fun m u u' _ => by simp⟩

/-- A Lipschitz function of the row. -/
theorem stableLipAt_rowLip (g : (Fin k → ℝ) → ℝ) {L : ℝ} (hg : ∀ u v, |g u - g v| ≤ L * ‖u - v‖) :
    StableLipAt q (fun (_ : Fin a → ℝ) u => g u) m0 := by
  refine ⟨1, |L|, 0, one_pos, fun m u u' _ => ?_⟩
  have hT : 0 ≤ min 1 (‖m - m0‖ + ‖u - u'‖) := le_min zero_le_one (by positivity)
  have hX : 1 ≤ (1 + ‖u‖ + ‖u'‖) ^ q := one_le_pow₀ (by linarith [norm_nonneg u, norm_nonneg u'])
  have hδ := norm_nonneg (u - u')
  calc |g u - g u'| ≤ L * ‖u - u'‖ := hg u u'
    _ ≤ |L| * ‖u - u'‖ := mul_le_mul_of_nonneg_right (le_abs_self L) hδ
    _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ 0 * min 1 (‖m - m0‖ + ‖u - u'‖)) := by
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg L)
        simp only [pow_zero, one_mul]
        nlinarith

/-- A function of the moments that is Lipschitz at m0. -/
def MomLipAt (g : (Fin a → ℝ) → ℝ) (m0 : Fin a → ℝ) : Prop :=
  ∃ r L : ℝ, 0 < r ∧ ∀ m, ‖m - m0‖ ≤ r → |g m - g m0| ≤ L * ‖m - m0‖

/-- A function of the moments that is Lipschitz at m0 is a member of every degree. -/
theorem stableLipAt_momLip (g : (Fin a → ℝ) → ℝ) (hg : MomLipAt g m0) :
    StableLipAt q (fun m (_ : Fin k → ℝ) => g m) m0 := by
  obtain ⟨r, L, hr, hL⟩ := hg
  refine ⟨min r 1, |L|, 0, lt_min hr one_pos, fun m u u' hm => ?_⟩
  have hΔ : ‖m - m0‖ ≤ 1 := hm.trans (min_le_right _ _)
  have hX : 1 ≤ (1 + ‖u‖ + ‖u'‖) ^ q := one_le_pow₀ (by linarith [norm_nonneg u, norm_nonneg u'])
  have hδ := norm_nonneg (u - u')
  have hT : ‖m - m0‖ ≤ min 1 (‖m - m0‖ + ‖u - u'‖) := le_min hΔ (by linarith)
  calc |g m - g m0| ≤ L * ‖m - m0‖ := hL m (hm.trans (min_le_left _ _))
    _ ≤ |L| * ‖m - m0‖ := mul_le_mul_of_nonneg_right (le_abs_self L) (norm_nonneg _)
    _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ 0 * min 1 (‖m - m0‖ + ‖u - u'‖)) := by
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg L)
        simp only [pow_zero, one_mul]
        have hT0 : 0 ≤ min 1 (‖m - m0‖ + ‖u - u'‖) := le_min zero_le_one (by positivity)
        exact (by linarith : ‖m - m0‖ ≤ ‖u - u'‖ + min 1 (‖m - m0‖ + ‖u - u'‖)).trans
          (le_mul_of_one_le_left (by positivity) hX)

/-- A function of the moments that is Lipschitz at m0 is bounded near m0 (the hypothesis of `stableLipAt_mul_bdd`). -/
theorem momLip_bdd (g : (Fin a → ℝ) → ℝ) (hg : MomLipAt g m0) :
    ∃ r B : ℝ, 0 < r ∧ ∀ (m : Fin a → ℝ) (_ : Fin k → ℝ), ‖m - m0‖ ≤ r → |g m| ≤ B := by
  obtain ⟨r, L, hr, hL⟩ := hg
  refine ⟨r, |g m0| + |L| * r, hr, fun m _ hm => ?_⟩
  have h1 := hL m hm
  have h2 := abs_sub_abs_le_abs_sub (g m) (g m0)
  nlinarith [mul_le_mul_of_nonneg_left hm (abs_nonneg L),
    mul_le_mul_of_nonneg_right (le_abs_self L) (norm_nonneg (m - m0))]

theorem stableLipAt_const_mul (c : ℝ) (hh : StableLipAt q h m0) : StableLipAt q (fun m u => c * h m u) m0 := by
  obtain ⟨r, L, p, hr, hb⟩ := hh
  refine ⟨r, |c| * |L|, p, hr, fun m u u' hm => ?_⟩
  have h1 := (hb.mono le_rfl le_rfl (le_refl |L|) le_rfl) m u u' hm
  calc |c * h m u - c * h m0 u'| = |c| * |h m u - h m0 u'| := by rw [← mul_sub, abs_mul]
    _ ≤ |c| * (|L| * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 (‖m - m0‖ + ‖u - u'‖))) :=
        mul_le_mul_of_nonneg_left h1 (abs_nonneg c)
    _ = _ := by ring

theorem stableLipAt_add (h1 : StableLipAt q h₁ m0) (h2 : StableLipAt q h₂ m0) :
    StableLipAt q (fun m u => h₁ m u + h₂ m u) m0 := by
  obtain ⟨r₁, L₁, p₁, hr₁, b₁⟩ := h1
  obtain ⟨r₂, L₂, p₂, hr₂, b₂⟩ := h2
  refine ⟨min r₁ r₂, |L₁| + |L₂|, max p₁ p₂, lt_min hr₁ hr₂, fun m u u' hm => ?_⟩
  have c₁ := (b₁.mono (min_le_left _ _) le_rfl (le_refl |L₁|) (le_max_left p₁ p₂)) m u u' hm
  have c₂ := (b₂.mono (min_le_right _ _) le_rfl (le_refl |L₂|) (le_max_right p₁ p₂)) m u u' hm
  calc |h₁ m u + h₂ m u - (h₁ m0 u' + h₂ m0 u')|
      = |(h₁ m u - h₁ m0 u') + (h₂ m u - h₂ m0 u')| := by ring_nf
    _ ≤ |h₁ m u - h₁ m0 u'| + |h₂ m u - h₂ m0 u'| := abs_add_le _ _
    _ ≤ _ := by linarith

theorem stableLipAt_sub (h1 : StableLipAt q h₁ m0) (h2 : StableLipAt q h₂ m0) :
    StableLipAt q (fun m u => h₁ m u - h₂ m u) m0 := by
  have e : (fun m u => h₁ m u - h₂ m u) = fun m u => h₁ m u + (-1) * h₂ m u := by
    funext m u
    ring
  rw [e]
  exact stableLipAt_add h1 (stableLipAt_const_mul (-1) h2)

/-- A Lipschitz function of a member. -/
theorem stableLipAt_comp (g : ℝ → ℝ) {Lg : ℝ} (hg : ∀ x y, |g x - g y| ≤ Lg * |x - y|)
    (hh : StableLipAt q h m0) : StableLipAt q (fun m u => g (h m u)) m0 := by
  obtain ⟨r, L, p, hr, hb⟩ := hh
  refine ⟨r, |Lg| * |L|, p, hr, fun m u u' hm => ?_⟩
  have h1 := (hb.mono le_rfl le_rfl (le_refl |L|) le_rfl) m u u' hm
  calc |g (h m u) - g (h m0 u')| ≤ Lg * |h m u - h m0 u'| := hg _ _
    _ ≤ |Lg| * |h m u - h m0 u'| := mul_le_mul_of_nonneg_right (le_abs_self Lg) (abs_nonneg _)
    _ ≤ |Lg| * (|L| * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 (‖m - m0‖ + ‖u - u'‖))) :=
        mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
    _ = _ := by ring

private lemma abs_mul_le_mul' {x y A B : ℝ} (hx : |x| ≤ A) (hy : |y| ≤ B) : |x * y| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul hx hy (abs_nonneg _) ((abs_nonneg _).trans hx)

/-- Products: the weights of the two factors stack, so degrees q₁ and q₂ give q₁ + q₂ + 1. -/
theorem stableLipAt_mul {q₁ q₂ : ℕ} (h1 : StableLipAt q₁ h₁ m0) (h2 : StableLipAt q₂ h₂ m0) :
    StableLipAt (q₁ + q₂ + 1) (fun m u => h₁ m u * h₂ m u) m0 := by
  obtain ⟨rg, G₁, hrg, hg₁⟩ := h1.growth
  obtain ⟨rg₂, G₂, hrg₂, hg₂⟩ := h2.growth
  obtain ⟨r₁, L₁, p₁, hr₁, b₁⟩ := h1
  obtain ⟨r₂, L₂, p₂, hr₂, b₂⟩ := h2
  refine ⟨min (min r₁ r₂) rg, |G₁| * |L₂| + |G₂| * |L₁|, max p₁ p₂, lt_min (lt_min hr₁ hr₂) hrg,
    fun m u u' hm => ?_⟩
  have hr : min (min r₁ r₂) rg ≤ min r₁ r₂ := min_le_left _ _
  have c₁ := (b₁.mono (hr.trans (min_le_left _ _)) le_rfl (le_refl |L₁|) (le_max_left p₁ p₂)) m u u' hm
  have c₂ := (b₂.mono (hr.trans (min_le_right _ _)) le_rfl (le_refl |L₂|) (le_max_right p₁ p₂)) m u u' hm
  have hX : 1 + ‖u‖ ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u']
  have hX' : 1 + ‖u'‖ ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u]
  have g₁ : |h₁ m u| ≤ |G₁| * (1 + ‖u‖ + ‖u'‖) ^ (q₁ + 1) :=
    (hg₁ m u (hm.trans (min_le_right _ _))).trans
      (mul_le_mul (le_abs_self G₁) (pow_le_pow_left₀ (by positivity) hX _) (by positivity) (abs_nonneg _))
  have g₂ : |h₂ m0 u'| ≤ |G₂| * (1 + ‖u‖ + ‖u'‖) ^ (q₂ + 1) :=
    (hg₂ m0 u' (by simpa using hrg₂.le)).trans (mul_le_mul (le_abs_self G₂)
      (pow_le_pow_left₀ (by positivity) hX' _) (by positivity) (abs_nonneg _))
  calc |h₁ m u * h₂ m u - h₁ m0 u' * h₂ m0 u'|
      = |h₁ m u * (h₂ m u - h₂ m0 u') + h₂ m0 u' * (h₁ m u - h₁ m0 u')| := congrArg abs (by ring)
    _ ≤ |h₁ m u * (h₂ m u - h₂ m0 u')| + |h₂ m0 u' * (h₁ m u - h₁ m0 u')| := abs_add_le _ _
    _ ≤ |G₁| * (1 + ‖u‖ + ‖u'‖) ^ (q₁ + 1) * (|L₂| * (1 + ‖u‖ + ‖u'‖) ^ q₂ *
            (‖u - u'‖ + (1 + ‖u'‖) ^ max p₁ p₂ * min 1 (‖m - m0‖ + ‖u - u'‖)))
        + |G₂| * (1 + ‖u‖ + ‖u'‖) ^ (q₂ + 1) * (|L₁| * (1 + ‖u‖ + ‖u'‖) ^ q₁ *
            (‖u - u'‖ + (1 + ‖u'‖) ^ max p₁ p₂ * min 1 (‖m - m0‖ + ‖u - u'‖))) :=
        add_le_add (abs_mul_le_mul' g₁ c₂) (abs_mul_le_mul' g₂ c₁)
    _ = _ := by ring

/-- A difference D ≤ 2B and D ≤ L (δ + w T) is at most (2B + L) T + L w T when min(1, δ) ≤ T. -/
private lemma bdd_diff_le {D δ T L w B : ℝ} (hT : 0 ≤ T) (hL : 0 ≤ L) (hw : 0 ≤ w) (hB : 0 ≤ B)
    (hmin : min 1 δ ≤ T) (h1 : D ≤ 2 * B) (h2 : D ≤ L * (δ + w * T)) :
    D ≤ (2 * B + L) * T + L * w * T := by
  rcases le_total δ 1 with hd | hd
  · have h3 : δ ≤ T := by rwa [min_eq_right hd] at hmin
    nlinarith [mul_le_mul_of_nonneg_left h3 hL, mul_nonneg hB hT]
  · have h3 : 1 ≤ T := by rwa [min_eq_left hd] at hmin
    nlinarith [mul_le_mul_of_nonneg_left h3 hB, mul_nonneg hL hT, mul_nonneg (mul_nonneg hL hw) hT]

/-- A degree-0 member times a degree-0 member bounded near m0 is a degree-0 member: the cap on the bounded factor's
    difference absorbs the growth of the other factor into the weight. -/
theorem stableLipAt_mul_bdd (h1 : StableLipAt 0 h₁ m0) (h2 : StableLipAt 0 h₂ m0)
    (hb : ∃ r B : ℝ, 0 < r ∧ ∀ m u, ‖m - m0‖ ≤ r → |h₂ m u| ≤ B) :
    StableLipAt 0 (fun m u => h₁ m u * h₂ m u) m0 := by
  obtain ⟨rg, G, hrg, hg⟩ := h1.growth
  obtain ⟨rb, B, hrb, hB⟩ := hb
  obtain ⟨r₁, L₁, p₁, hr₁, b₁⟩ := h1
  obtain ⟨r₂, L₂, p₂, hr₂, b₂⟩ := h2
  have hr0 : 0 < min (min r₁ r₂) (min rg rb) := lt_min (lt_min hr₁ hr₂) (lt_min hrg hrb)
  refine ⟨_, |B| * |L₁| + |G| * (2 * |B| + 2 * |L₂|), max p₁ (p₂ + 1), hr0, fun m u u' hm => ?_⟩
  have hr : min (min r₁ r₂) (min rg rb) ≤ min r₁ r₂ := min_le_left _ _
  have c₁ := (b₁.mono (hr.trans (min_le_left _ _)) le_rfl (le_refl |L₁|) (le_max_left p₁ (p₂ + 1)))
    m u u' hm
  have c₂ := (b₂.mono (hr.trans (min_le_right _ _)) le_rfl (le_refl |L₂|) le_rfl) m u u' hm
  simp only [pow_zero, mul_one] at c₁ c₂
  have hmb : ‖m - m0‖ ≤ rb := hm.trans ((min_le_right _ _).trans (min_le_right _ _))
  have hB1 : |h₂ m u| ≤ |B| := (hB m u hmb).trans (le_abs_self B)
  have hB0 : |h₂ m0 u'| ≤ |B| := (hB m0 u' (by simpa using hrb.le)).trans (le_abs_self B)
  have hD2 : |h₂ m u - h₂ m0 u'| ≤ 2 * |B| := (abs_sub _ _).trans (by linarith)
  have hg0 : |h₁ m0 u'| ≤ |G| * (1 + ‖u'‖) := by
    have := hg m0 u' (by simpa using hrg.le)
    simp only [zero_add, pow_one] at this
    exact this.trans (mul_le_mul_of_nonneg_right (le_abs_self G) (by positivity))
  have hΔ := norm_nonneg (m - m0)
  have hδ := norm_nonneg (u - u')
  have hT0 : 0 ≤ min 1 (‖m - m0‖ + ‖u - u'‖) := le_min zero_le_one (by positivity)
  have hmin : min 1 ‖u - u'‖ ≤ min 1 (‖m - m0‖ + ‖u - u'‖) := min_le_min_left 1 (by linarith)
  have hs : 1 ≤ 1 + ‖u'‖ := by linarith [norm_nonneg u']
  have hsw : 1 + ‖u'‖ ≤ (1 + ‖u'‖) ^ max p₁ (p₂ + 1) := by
    simpa using pow_le_pow_right₀ hs (le_trans (Nat.le_add_left 1 p₂) (le_max_right p₁ (p₂ + 1)))
  have hsw2 : (1 + ‖u'‖) * (1 + ‖u'‖) ^ p₂ ≤ (1 + ‖u'‖) ^ max p₁ (p₂ + 1) := by
    rw [← pow_succ']
    exact pow_le_pow_right₀ hs (le_max_right _ _)
  have hD := bdd_diff_le hT0 (abs_nonneg L₂) (by positivity) (abs_nonneg B) hmin hD2 c₂
  set T := min 1 (‖m - m0‖ + ‖u - u'‖) with hT
  set w := (1 + ‖u'‖) ^ max p₁ (p₂ + 1) with hw
  set s := 1 + ‖u'‖ with hsdef
  have key : s * ((2 * |B| + |L₂|) * T + |L₂| * (s ^ p₂) * T) ≤ (2 * |B| + 2 * |L₂|) * (w * T) := by
    have a1 : (2 * |B| + |L₂|) * (s * T) ≤ (2 * |B| + |L₂|) * (w * T) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hsw hT0) (by positivity)
    have a2 : |L₂| * (s * s ^ p₂ * T) ≤ |L₂| * (w * T) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hsw2 hT0) (abs_nonneg _)
    nlinarith
  have hwT : w * T ≤ ‖u - u'‖ + w * T := by linarith
  calc |h₁ m u * h₂ m u - h₁ m0 u' * h₂ m0 u'|
      = |h₂ m u * (h₁ m u - h₁ m0 u') + h₁ m0 u' * (h₂ m u - h₂ m0 u')| := congrArg abs (by ring)
    _ ≤ |h₂ m u * (h₁ m u - h₁ m0 u')| + |h₁ m0 u' * (h₂ m u - h₂ m0 u')| := abs_add_le _ _
    _ ≤ |B| * (|L₁| * (‖u - u'‖ + w * T)) + |G| * s * ((2 * |B| + |L₂|) * T + |L₂| * s ^ p₂ * T) :=
        add_le_add (abs_mul_le_mul' hB1 c₁) (abs_mul_le_mul' hg0 hD)
    _ ≤ |B| * (|L₁| * (‖u - u'‖ + w * T)) + |G| * ((2 * |B| + 2 * |L₂|) * (w * T)) := by
        rw [mul_assoc]
        gcongr
    _ ≤ _ := by
        have := mul_le_mul_of_nonneg_left hwT (by positivity : 0 ≤ |G| * (2 * |B| + 2 * |L₂|))
        nlinarith

/-! ### Coordinates, congruence, sums, compositions -/

theorem momLipAt_eg (j : ℕ) : MomLipAt (fun m : Fin a → ℝ => eg m j) m0 :=
  ⟨1, 1, one_pos, fun m _ => eg_lip j m m0⟩

theorem momLipAt_lip_eg {g : ℝ → ℝ} (hg : Lip g) (j : ℕ) : MomLipAt (fun m : Fin a → ℝ => g (eg m j)) m0 := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine ⟨1, L, one_pos, fun m _ => ?_⟩
  calc |g (eg m j) - g (eg m0 j)| ≤ L * |eg m j - eg m0 j| := hL _ _
    _ ≤ L * (1 * ‖m - m0‖) := mul_le_mul_of_nonneg_left (eg_lip j m m0) hL0
    _ = L * ‖m - m0‖ := by ring

theorem momLipAt_const_mul {g : (Fin a → ℝ) → ℝ} (c : ℝ) (hg : MomLipAt g m0) :
    MomLipAt (fun m => c * g m) m0 := by
  obtain ⟨r, L, hr, hL⟩ := hg
  refine ⟨r, |c| * |L|, hr, fun m hm => ?_⟩
  have h1 := hL m hm
  calc |c * g m - c * g m0| = |c| * |g m - g m0| := by rw [← mul_sub, abs_mul]
    _ ≤ |c| * (|L| * ‖m - m0‖) :=
        mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_right (le_abs_self L) (norm_nonneg _)))
          (abs_nonneg c)
    _ = _ := by ring

theorem momLipAt_mul {g₁ g₂ : (Fin a → ℝ) → ℝ} (h1 : MomLipAt g₁ m0) (h2 : MomLipAt g₂ m0) :
    MomLipAt (fun m => g₁ m * g₂ m) m0 := by
  obtain ⟨rb, B, hrb, hB⟩ := momLip_bdd (k := 0) g₁ h1
  obtain ⟨r₁, L₁, hr₁, hL₁⟩ := h1
  obtain ⟨r₂, L₂, hr₂, hL₂⟩ := h2
  refine ⟨min (min r₁ r₂) rb, |B| * |L₂| + |g₂ m0| * |L₁|, lt_min (lt_min hr₁ hr₂) hrb, fun m hm => ?_⟩
  have hm1 : ‖m - m0‖ ≤ r₁ := hm.trans ((min_le_left _ _).trans (min_le_left _ _))
  have hm2 : ‖m - m0‖ ≤ r₂ := hm.trans ((min_le_left _ _).trans (min_le_right _ _))
  have hmb : ‖m - m0‖ ≤ rb := hm.trans (min_le_right _ _)
  have b1 : |g₁ m| ≤ |B| := (hB m default hmb).trans (le_abs_self B)
  have c1 : |g₁ m - g₁ m0| ≤ |L₁| * ‖m - m0‖ :=
    (hL₁ m hm1).trans (mul_le_mul_of_nonneg_right (le_abs_self L₁) (norm_nonneg _))
  have c2 : |g₂ m - g₂ m0| ≤ |L₂| * ‖m - m0‖ :=
    (hL₂ m hm2).trans (mul_le_mul_of_nonneg_right (le_abs_self L₂) (norm_nonneg _))
  calc |g₁ m * g₂ m - g₁ m0 * g₂ m0| = |g₁ m * (g₂ m - g₂ m0) + g₂ m0 * (g₁ m - g₁ m0)| :=
        congrArg abs (by ring)
    _ ≤ |g₁ m * (g₂ m - g₂ m0)| + |g₂ m0 * (g₁ m - g₁ m0)| := abs_add_le _ _
    _ ≤ |B| * (|L₂| * ‖m - m0‖) + |g₂ m0| * (|L₁| * ‖m - m0‖) := by
        rw [abs_mul, abs_mul]
        exact add_le_add (mul_le_mul b1 c2 (abs_nonneg _) (abs_nonneg _))
          (mul_le_mul_of_nonneg_left c1 (abs_nonneg _))
    _ = _ := by ring

theorem stableLipAt_congr {h' : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (hh : StableLipAt q h m0)
    (he : ∀ m u, h m u = h' m u) : StableLipAt q h' m0 := by
  have : h = h' := funext fun m => funext fun u => he m u
  exact this ▸ hh

theorem stableLipAt_comp_lip {g : ℝ → ℝ} (hg : Lip g) (hh : StableLipAt q h m0) :
    StableLipAt q (fun m u => g (h m u)) m0 := by
  obtain ⟨L, -, hL⟩ := hg
  exact stableLipAt_comp g hL hh

theorem stableLipAt_finset_sum {ι : Type*} (S : Finset ι) {f : ι → (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (hf : ∀ i ∈ S, StableLipAt q (f i) m0) : StableLipAt q (fun m u => ∑ i ∈ S, f i m u) m0 := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using stableLipAt_const 0
  | insert i S hi ih =>
      simp only [Finset.sum_insert hi]
      exact stableLipAt_add (hf i (Finset.mem_insert_self _ _))
        (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))

/-- The product of two degree-0 members has degree 1. -/
theorem stableLipAt_mul₀ (h1 : StableLipAt 0 h₁ m0) (h2 : StableLipAt 0 h₂ m0) :
    StableLipAt 1 (fun m u => h₁ m u * h₂ m u) m0 :=
  stableLipAt_mul (q₁ := 0) (q₂ := 0) h1 h2

/-- A coordinate of the row, indexed by ℕ (0 out of range). -/
theorem stableLipAt_egn (j : ℕ) : StableLipAt q (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => eg u j) m0 :=
  stableLipAt_rowLip (L := 1) _ (eg_lip j)

/-- A coefficient Lipschitz at m0 times a degree-0 member. -/
theorem stableLipAt_coef_mul {c : (Fin a → ℝ) → ℝ} (hc : MomLipAt c m0) (hh : StableLipAt 0 h m0) :
    StableLipAt 0 (fun m u => c m * h m u) m0 :=
  stableLipAt_congr (stableLipAt_mul_bdd hh (stableLipAt_momLip c hc) (momLip_bdd c hc)) fun _ _ => mul_comm _ _

/-- A bounded Lipschitz function of a member times a member. -/
theorem stableLipAt_comp_bdd_mul {g : ℝ → ℝ} (hg : Lip g) {B : ℝ} (hB : ∀ x, |g x| ≤ B)
    (s₁ : StableLipAt 0 h₁ m0) (s₂ : StableLipAt 0 h₂ m0) :
    StableLipAt 0 (fun m u => g (h₁ m u) * h₂ m u) m0 :=
  stableLipAt_congr (stableLipAt_mul_bdd s₂ (stableLipAt_comp_lip hg s₁) ⟨1, B, one_pos, fun _ _ _ => hB _⟩)
    fun _ _ => mul_comm _ _

end TensorEngine.ProgramsAS
