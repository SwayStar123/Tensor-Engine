/- Linearity of the kernel jet in the test, and independence of the mean for constant tests. -/
import TensorEngine.Proofs.DyckTracking.HermiteShift
import TensorEngine.Proofs.DyckTracking.KerJet

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

local notation "γ" => ProbabilityTheory.gaussianReal 0 1

variable {p : ℕ}

/-- Equality on the cube, for every mask. -/
def JEq (f g : Jet p) : Prop := ∀ a x, inside x → f a x = g a x

lemma JEq.refl (f : Jet p) : JEq f f := fun _ _ _ => rfl

lemma JEq.symm {f g : Jet p} (h : JEq f g) : JEq g f := fun a x hx => (h a x hx).symm

lemma JEq.trans {f g h : Jet p} (h₁ : JEq f g) (h₂ : JEq g h) : JEq f h := fun a x hx => (h₁ a x hx).trans (h₂ a x hx)

lemma JEq.add {f f' g g' : Jet p} (hf : JEq f f') (hg : JEq g g') : JEq (f + g) (f' + g') :=
  fun a x hx => by simp [hf a x hx, hg a x hx]

lemma JEq.sub {f f' g g' : Jet p} (hf : JEq f f') (hg : JEq g g') : JEq (f - g) (f' - g') :=
  fun a x hx => by simp [hf a x hx, hg a x hx]

lemma JEq.toSlice {f g : Jet (p+1)} (h : JEq f g) (b : Bool) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    JEq (slice f b t) (slice g b t) := fun _ _ hx => h _ _ (inside_front ht hx)

lemma JEq.of_slice {f g : Jet (p+1)} (h : ∀ b, ∀ t ∈ Icc (0 : ℝ) 1, JEq (slice f b t) (slice g b t)) : JEq f g := by
  intro a x hx
  obtain ⟨b, a', rfl⟩ := exists_front a
  obtain ⟨t, x', rfl⟩ := exists_front x
  obtain ⟨ht, hx'⟩ := inside_front_iff.mp hx
  exact h b t ht a' x' hx'

lemma JEq.mulJ {f f' g g' : Jet p} (hf : JEq f f') (hg : JEq g g') : JEq (mulJ f g) (mulJ f' g') := by
  induction p with
  | zero =>
    intro a x hx
    change f a x * g a x = f' a x * g' a x
    rw [hf a x hx, hg a x hx]
  | succ p ih =>
    refine JEq.of_slice fun b t ht => ?_
    cases b
    · rw [slice_mulJ_false, slice_mulJ_false]
      exact ih (JEq.toSlice hf false ht) (JEq.toSlice hg false ht)
    · rw [slice_mulJ_true, slice_mulJ_true]
      exact (ih (JEq.toSlice hf true ht) (JEq.toSlice hg false ht)).add (ih (JEq.toSlice hf false ht) (JEq.toSlice hg true ht))

/-- The kernel jet is additive in the test. -/
theorem kerJ_sub {φ₁ φ₂ : Mask p → ℝ} {R₁ R₂ V S l : ℝ} {q₁ q₂ : ℕ} {G₁ G₂ : ℝ → Jet p} {M Sj : Jet p}
    (h₁ : Tst φ₁ R₁ q₁ G₁) (h₂ : Tst φ₂ R₂ q₂ G₂) (hc : Chan V S l M Sj) (n : ℕ) :
    JEq (kerJ n (fun y => G₁ y - G₂ y) M Sj) (kerJ n G₁ M Sj - kerJ n G₂ M Sj) := by
  induction p generalizing n with
  | zero =>
    intro a x hx
    have ha : a = base 0 := Subsingleton.elim _ _
    have hs0 : 0 < Sj a x := hc.low_pos.trans_le (ha ▸ hc.low x hx)
    have i₁ := integrable_mul_hn ((h₁.meas a).comp (measurable_id.prodMk measurable_const)) (C := φ₁ a)
      (R := R₁) (e := q₁) (fun y => h₁.bound y a x hx) (h₁.nonneg a) h₁.radius hs0 n (M a x)
    have i₂ := integrable_mul_hn ((h₂.meas a).comp (measurable_id.prodMk measurable_const)) (C := φ₂ a)
      (R := R₂) (e := q₂) (fun y => h₂.bound y a x hx) (h₂.nonneg a) h₂.radius hs0 n (M a x)
    change ∫ y, (G₁ y a x - G₂ y a x) * hn n (M a x) (Sj a x) y =
      (∫ y, G₁ y a x * hn n (M a x) (Sj a x) y) - ∫ y, G₂ y a x * hn n (M a x) (Sj a x) y
    simp only [sub_mul]
    exact integral_sub i₁ i₂
  | succ p ih =>
    refine JEq.of_slice fun b t ht => ?_
    have hF := hc.slice_false ht
    have e (c : Bool) : slice (kerJ n G₁ M Sj - kerJ n G₂ M Sj) c t =
        slice (kerJ n G₁ M Sj) c t - slice (kerJ n G₂ M Sj) c t := rfl
    rw [e]
    cases b
    · rw [slice_kerJ_false, slice_kerJ_false, slice_kerJ_false]
      exact ih (h₁.slice false ht) (h₂.slice false ht) hF n
    · rw [slice_kerJ_true, slice_kerJ_true, slice_kerJ_true]
      have iA := ih (h₁.slice true ht) (h₂.slice true ht) hF n
      have iB := (JEq.refl (slice M true t)).mulJ (ih (h₁.slice false ht) (h₂.slice false ht) hF (n+1))
      have iC := (JEq.refl (slice Sj true t)).mulJ ((JEq.refl (slice Sj false t)).mulJ
        (ih (h₁.slice false ht) (h₂.slice false ht) hF (n+2)))
      refine ((iA.add iB).add iC).trans ?_
      rw [mulJ_sub_right, mulJ_sub_right, mulJ_sub_right]
      intro a x hx
      simp only [Pi.add_apply, Pi.sub_apply]
      ring

/-- The constant jet of a constant test, at Hermite order zero, and zero beyond. -/
def kconst (n : ℕ) (c : Jet p) : Jet p := if n = 0 then c else 0

lemma slice_kconst (n : ℕ) (c : Jet (p+1)) (b : Bool) (t : ℝ) : slice (kconst n c) b t = kconst n (slice c b t) := by
  unfold kconst
  split_ifs <;> rfl

/-- A constant test sees the mean and the std only through the Hermite order. -/
theorem kerJ_const {V S l : ℝ} {M Sj : Jet p} (hc : Chan V S l M Sj) (c : Jet p) (n : ℕ) :
    JEq (kerJ n (fun _ => c) M Sj) (kconst n c) := by
  induction p generalizing n with
  | zero =>
    intro a x hx
    have ha : a = base 0 := Subsingleton.elim _ _
    have hs0 : 0 < Sj a x := hc.low_pos.trans_le (ha ▸ hc.low x hx)
    change ∫ y, c a x * hn n (M a x) (Sj a x) y = (kconst n c) a x
    rw [integral_const_mul]
    rcases n with _ | n
    · have := integral_mul_hn (G := fun _ => (1 : ℝ)) measurable_const hs0 0 (M a x)
      simp only [one_mul] at this
      simp [kconst, this, he]
    · simp [kconst, integral_hn_succ hs0]
  | succ p ih =>
    refine JEq.of_slice fun b t ht => ?_
    have hF := hc.slice_false ht
    rw [slice_kconst]
    cases b
    · rw [slice_kerJ_false]
      exact ih hF _ n
    · rw [slice_kerJ_true]
      have h1 := ih hF (slice c true t) n
      have h2 := (JEq.refl (slice M true t)).mulJ (ih hF (slice c false t) (n+1))
      have h3 := (JEq.refl (slice Sj true t)).mulJ ((JEq.refl (slice Sj false t)).mulJ
        (ih hF (slice c false t) (n+2)))
      refine ((h1.add h2).add h3).trans ?_
      have z1 : kconst (n+1) (slice c false t) = 0 := by simp [kconst]
      have z2 : kconst (n+2) (slice c false t) = 0 := by simp [kconst]
      simp only [z1, z2, mulJ_zero_right]
      intro a x hx
      simp

lemma Tst.at_zero {φ : Mask p → ℝ} {R : ℝ} {q : ℕ} {G : ℝ → Jet p} (h : Tst φ R q G) :
    Tst φ R q (fun _ => G 0) where
  mono := h.mono
  nonneg := h.nonneg
  radius := h.radius
  meas a := (h.meas a).comp (measurable_const.prodMk measurable_snd)
  reg _ := h.reg 0
  bound _ a x hx := (h.bound 0 a x hx).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by have := h.radius; positivity) (by simp [abs_nonneg]) q) (h.nonneg a))

/-- Subtracting the value at the origin does not change how the kernel jet depends on the mean. -/
theorem kerJ_center {φ : Mask p → ℝ} {R V S l : ℝ} {q : ℕ} {G : ℝ → Jet p} {M M' Sj : Jet p}
    (hG : Tst φ R q G) (hc : Chan V S l M Sj) (hc' : Chan V S l M' Sj) (n : ℕ) :
    JEq (kerJ n G M Sj - kerJ n G M' Sj)
      (kerJ n (fun y => G y - G 0) M Sj - kerJ n (fun y => G y - G 0) M' Sj) := by
  have e := kerJ_sub hG hG.at_zero hc n
  have e' := kerJ_sub hG hG.at_zero hc' n
  have k := (kerJ_const hc (G 0) n).trans (kerJ_const hc' (G 0) n).symm
  intro a x hx
  have := e a x hx
  have := e' a x hx
  have := k a x hx
  simp only [Pi.sub_apply] at *
  linarith

end TensorEngine.DyckTracking
