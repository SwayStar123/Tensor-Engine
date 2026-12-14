/- The jet of a Gaussian kernel step: parameter derivatives of an integral against a mean/std-parametrised density. -/
import TensorEngine.Proofs.DyckTracking.JetCalc
import TensorEngine.Proofs.DyckTracking.HermiteShift

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

/-- The jet of `∫ G(y) hn n (M x) (S x) y dy`: the mean contributes `M' hn (n+1)`, the std `S' S hn (n+2)`. -/
def kerJ {p : ℕ} (n : ℕ) (G : ℝ → Jet p) (M S : Jet p) : Jet p :=
  match p, n, G, M, S with
  | 0, n, G, M, S => fun a x => ∫ y, G y a x * hn n (M a x) (S a x) y
  | _+1, n, G, M, S => glue fun b t => match b with
    | false => kerJ n (fun y => slice (G y) false t) (slice M false t) (slice S false t)
    | true => kerJ n (fun y => slice (G y) true t) (slice M false t) (slice S false t) +
        mulJ (slice M true t) (kerJ (n+1) (fun y => slice (G y) false t) (slice M false t) (slice S false t)) +
        mulJ (slice S true t) (mulJ (slice S false t)
          (kerJ (n+2) (fun y => slice (G y) false t) (slice M false t) (slice S false t)))

section Slices

variable {n : ℕ} {G : ℝ → Jet (p+1)} {M S : Jet (p+1)}

lemma slice_kerJ_false (t : ℝ) : slice (kerJ n G M S) false t =
    kerJ n (fun y => slice (G y) false t) (slice M false t) (slice S false t) := by
  simp only [kerJ, slice_glue]

lemma slice_kerJ_true (t : ℝ) : slice (kerJ n G M S) true t =
    kerJ n (fun y => slice (G y) true t) (slice M false t) (slice S false t) +
      mulJ (slice M true t) (kerJ (n+1) (fun y => slice (G y) false t) (slice M false t) (slice S false t)) +
      mulJ (slice S true t) (mulJ (slice S false t)
        (kerJ (n+2) (fun y => slice (G y) false t) (slice M false t) (slice S false t))) := by
  simp only [kerJ, slice_glue]

end Slices

lemma kerJ_base (n : ℕ) (G : ℝ → Jet p) (M S : Jet p) (x : Param p) :
    kerJ n G M S (base p) x = ∫ y, G y (base p) x * hn n (M (base p) x) (S (base p) x) y := by
  induction p generalizing n with
  | zero => rfl
  | succ p ih =>
    obtain ⟨t, x', rfl⟩ := exists_front x
    have := congrFun (congrFun (slice_kerJ_false (n := n) (G := G) (M := M) (S := S) t) (base p)) x'
    rw [← front_base]
    simp only [slice] at this
    rw [this, ih]
    simp [slice, front_base]

/-- Value and derivative sections at the base mask. -/
lemma kerJ_val_false (n : ℕ) (G : ℝ → Jet (p+1)) (M S : Jet (p+1)) (t : ℝ) (x : Param p) :
    slice (kerJ n G M S) false t (base p) x = ∫ y, G y (front false (base p)) (front t x) *
      hn n (M (front false (base p)) (front t x)) (S (front false (base p)) (front t x)) y := by
  rw [slice_kerJ_false, kerJ_base]
  rfl

lemma kerJ_val_true (n : ℕ) (G : ℝ → Jet (p+1)) (M S : Jet (p+1)) (t : ℝ) (x : Param p) :
    slice (kerJ n G M S) true t (base p) x =
      (∫ y, G y (front true (base p)) (front t x) *
        hn n (M (front false (base p)) (front t x)) (S (front false (base p)) (front t x)) y) +
      M (front true (base p)) (front t x) * (∫ y, G y (front false (base p)) (front t x) *
        hn (n+1) (M (front false (base p)) (front t x)) (S (front false (base p)) (front t x)) y) +
      S (front true (base p)) (front t x) * (S (front false (base p)) (front t x) *
        (∫ y, G y (front false (base p)) (front t x) *
          hn (n+2) (M (front false (base p)) (front t x)) (S (front false (base p)) (front t x)) y)) := by
  rw [slice_kerJ_true]
  simp only [Pi.add_apply, mulJ_base, kerJ_base]
  rfl

/-- Test families: measurable, regular in the parameters, polynomially bounded in the integration variable. -/
structure Tst (φ : Mask p → ℝ) (R : ℝ) (q : ℕ) (G : ℝ → Jet p) : Prop where
  mono : Monotone φ
  nonneg : ∀ a, 0 ≤ φ a
  radius : 0 ≤ R
  meas : ∀ a, Measurable fun z : ℝ × Param p => G z.1 a z.2
  reg : ∀ y, JReg (G y)
  bound : ∀ y a x, inside x → |G y a x| ≤ φ a * (1 + R + |y|)^q

lemma mono_front {φ : Mask (p+1) → ℝ} (h : Monotone φ) (b : Bool) : Monotone fun a => φ (front b a) :=
  fun _ _ h' => h (front_le_front le_rfl h')

lemma mono_front_le {φ : Mask (p+1) → ℝ} (h : Monotone φ) (a : Mask p) : φ (front false a) ≤ φ (front true a) :=
  h (front_le_front (by decide) le_rfl)

lemma Tst.slice {φ : Mask (p+1) → ℝ} {R : ℝ} {q : ℕ} {G : ℝ → Jet (p+1)} (h : Tst φ R q G) (b : Bool) {t : ℝ}
    (ht : t ∈ Icc (0 : ℝ) 1) : Tst (fun a => φ (front b a)) R q (fun y => slice (G y) b t) where
  mono := mono_front h.mono b
  nonneg _ := h.nonneg _
  radius := h.radius
  meas a := (h.meas (front b a)).comp (measurable_fst.prodMk (measurable_front measurable_const measurable_snd))
  reg y := (h.reg y).2 b t ht
  bound y _ _ hx := h.bound y _ _ (inside_front ht hx)

lemma Tst.const {φ : Mask p → ℝ} {R : ℝ} {q : ℕ} {G : ℝ → Jet p} (h : Tst φ R q G) {C : ℝ}
    (hC : ∀ a, φ a ≤ C) : Tst (fun _ => C) R q G where
  mono _ _ _ := le_rfl
  nonneg a := (h.nonneg a).trans (hC a)
  radius := h.radius
  meas := h.meas
  reg := h.reg
  bound y a x hx := (h.bound y a x hx).trans
    (mul_le_mul_of_nonneg_right (hC a) (by have := h.radius; positivity))

/-- A mean jet and a positive std jet, bounded with all their parameter derivatives. -/
structure Chan (V S l : ℝ) (M Sj : Jet p) : Prop where
  low_pos : 0 < l
  meanBd : JBd (fun _ => V) M
  stdBd : JBd (fun _ => S) Sj
  low : ∀ x, inside x → l ≤ Sj (base p) x
  regM : JReg M
  regS : JReg Sj
  measM : ∀ a, Measurable (M a)
  measS : ∀ a, Measurable (Sj a)

lemma Chan.nonneg {V S l : ℝ} {M Sj : Jet p} (h : Chan V S l M Sj) : 0 ≤ V :=
  (abs_nonneg _).trans (h.meanBd (base _) 0 inside_zero)

lemma Chan.low_le {V S l : ℝ} {M Sj : Jet p} (h : Chan V S l M Sj) : l ≤ S :=
  (h.low 0 inside_zero).trans ((le_abs_self _).trans (h.stdBd _ _ inside_zero))

lemma Chan.slice_false {V S l : ℝ} {M Sj : Jet (p+1)} (h : Chan V S l M Sj) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    Chan V S l (slice M false t) (slice Sj false t) where
  low_pos := h.low_pos
  meanBd := h.meanBd.slice false ht
  stdBd := h.stdBd.slice false ht
  low x hx := by simpa [slice, front_base] using h.low _ (inside_front ht hx)
  regM := h.regM.2 false t ht
  regS := h.regS.2 false t ht
  measM _ := (h.measM _).comp (measurable_front measurable_const measurable_id)
  measS _ := (h.measS _).comp (measurable_front measurable_const measurable_id)

end TensorEngine.DyckTracking
