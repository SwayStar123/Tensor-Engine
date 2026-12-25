/- Jets as a calculus: gluing from sections, the Leibniz product, and what it preserves. -/
import TensorEngine.Proofs.DyckTracking.AcCalc

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

/-- The jet whose sections at the first axis are given. -/
def glue (S : Bool → ℝ → Jet p) : Jet (p+1) := fun a x => S (a 0) (x 0) (Fin.tail a) (Fin.tail x)

lemma slice_glue (S : Bool → ℝ → Jet p) (b t) : slice (glue S) b t = S b t := by
  funext a x
  simp [slice, glue, front]

lemma glue_slice (J : Jet (p+1)) : glue (fun b t => slice J b t) = J := by
  funext a x
  simp [glue, slice, front]

lemma exists_front {α : Type} (a : Fin (p+1) → α) : ∃ b a', a = front b a' :=
  ⟨a 0, Fin.tail a, (Fin.cons_self_tail a).symm⟩

lemma inside_front_iff {t : ℝ} {x : Param p} : inside (front t x) ↔ t ∈ Icc (0 : ℝ) 1 ∧ inside x := by
  refine ⟨fun h => ⟨h 0, fun j => ?_⟩, fun h => inside_front h.1 h.2⟩
  simpa [front] using h j.succ

lemma front_inj {α : Type} {a b : α} {x y : Fin p → α} (h : front a x = front b y) : a = b ∧ x = y := by
  have h0 := congrFun h 0
  have h1 := congrArg Fin.tail h
  simpa [front] using ⟨h0, h1⟩

lemma front_le_front {b b' : Bool} {a a' : Mask p} (hb : b ≤ b') (ha : a ≤ a') : front b a ≤ front b' a' := by
  intro i
  cases i using Fin.cases
  · simpa [front] using hb
  · simpa [front] using ha _

/-- Bounded on the cube by a mask-dependent constant. -/
def JBd (φ : Mask p → ℝ) (J : Jet p) : Prop := ∀ a x, inside x → |J a x| ≤ φ a

lemma JBd.slice {φ : Mask (p+1) → ℝ} {J : Jet (p+1)} (h : JBd φ J) (b : Bool) {t : ℝ}
    (ht : t ∈ Icc (0 : ℝ) 1) : JBd (fun a => φ (front b a)) (slice J b t) :=
  fun _ _ hx => h _ _ (inside_front ht hx)

lemma jet_ext {J K : Jet (p+1)} (h : ∀ b t, slice J b t = slice K b t) : J = K := by
  rw [← glue_slice J, ← glue_slice K]
  congr 1
  funext b t
  exact h b t

/-- Joint Borel measurability of a family of jets in the family and the parameter. -/
def JM {Ω : Type} [MeasurableSpace Ω] (J : Ω → Jet p) : Prop :=
  ∀ a, Measurable fun z : Ω × Param p => J z.1 a z.2

section Product

/-- The Leibniz product: each parameter axis differentiates at most one factor. -/
def mulJ {p : ℕ} (f g : Jet p) : Jet p :=
  match p, f, g with
  | 0, f, g => fun a x => f a x * g a x
  | _+1, f, g => glue fun b t => match b with
    | false => mulJ (slice f false t) (slice g false t)
    | true => mulJ (slice f true t) (slice g false t) + mulJ (slice f false t) (slice g true t)

lemma slice_mulJ_false (f g : Jet (p+1)) (t : ℝ) :
    slice (mulJ f g) false t = mulJ (slice f false t) (slice g false t) := by
  simp only [mulJ, slice_glue]

lemma slice_mulJ_true (f g : Jet (p+1)) (t : ℝ) :
    slice (mulJ f g) true t = mulJ (slice f true t) (slice g false t) + mulJ (slice f false t) (slice g true t) := by
  simp only [mulJ, slice_glue]

lemma mulJ_base (f g : Jet p) (x : Param p) : mulJ f g (base p) x = f (base p) x * g (base p) x := by
  induction p with
  | zero => rfl
  | succ p ih =>
    obtain ⟨t, x', rfl⟩ := exists_front x
    have := congrFun (congrFun (slice_mulJ_false f g t) (base p)) x'
    simp only [slice] at this
    rw [← front_base, this, ih]
    simp [slice, front_base]

lemma mulJ_bound {φ ψ : Mask p → ℝ} {f g : Jet p} (hφ : Monotone φ) (hψ : Monotone ψ) (hφ0 : ∀ a, 0 ≤ φ a)
    (hψ0 : ∀ a, 0 ≤ ψ a) (hf : JBd φ f) (hg : JBd ψ g) : JBd (fun a => 2 ^ p * (φ a * ψ a)) (mulJ f g) := by
  induction p with
  | zero =>
    intro a x hx
    simpa [mulJ, abs_mul] using mul_le_mul (hf a x hx) (hg a x hx) (abs_nonneg _) (hφ0 a)
  | succ p ih =>
    intro a x hx
    obtain ⟨b, a', rfl⟩ := exists_front a
    obtain ⟨t, x', rfl⟩ := exists_front x
    obtain ⟨ht, hx'⟩ := inside_front_iff.mp hx
    have hm (c : Bool) {χ : Mask (p+1) → ℝ} (h : Monotone χ) : Monotone fun a => χ (front c a) :=
      fun _ _ h' => h (front_le_front le_rfl h')
    have h0 (c : Bool) {χ : Mask (p+1) → ℝ} (h : ∀ a, 0 ≤ χ a) (a) : 0 ≤ χ (front c a) := h _
    have hle (χ : Mask (p+1) → ℝ) (h : Monotone χ) (a) : χ (front false a) ≤ χ (front true a) :=
      h (front_le_front (by decide) le_rfl)
    have I (c d : Bool) := ih (hm c hφ) (hm d hψ) (h0 c hφ0) (h0 d hψ0) (hf.slice c ht) (hg.slice d ht) a' x' hx'
    have p2 : (0 : ℝ) ≤ 2 ^ p := by positivity
    cases b
    · have := congrFun (congrFun (slice_mulJ_false f g t) a') x'
      simp only [slice] at this
      rw [this]
      refine (I false false).trans ?_
      rw [pow_succ]
      nlinarith [mul_nonneg (hφ0 (front false a')) (hψ0 (front false a')), p2]
    · have := congrFun (congrFun (slice_mulJ_true f g t) a') x'
      simp only [slice, Pi.add_apply] at this
      rw [this]
      refine (abs_add_le _ _).trans ((add_le_add (I true false) (I false true)).trans ?_)
      have h1 : φ (front true a') * ψ (front false a') ≤ φ (front true a') * ψ (front true a') :=
        mul_le_mul_of_nonneg_left (hle ψ hψ a') (hφ0 _)
      have h2 : φ (front false a') * ψ (front true a') ≤ φ (front true a') * ψ (front true a') :=
        mul_le_mul_of_nonneg_right (hle φ hφ a') (hψ0 _)
      rw [pow_succ]
      nlinarith

lemma mulJ_sub_left (f g h : Jet p) : mulJ (f - g) h = mulJ f h - mulJ g h := by
  induction p with
  | zero =>
    funext a x
    simp [mulJ, sub_mul]
  | succ p ih =>
    refine jet_ext fun b t => ?_
    cases b
    · simp only [slice_mulJ_false]
      exact ih _ _ _
    · simp only [slice_mulJ_true]
      have e (c) : slice (f - g) c t = slice f c t - slice g c t := rfl
      have e' (c) : slice (mulJ f h - mulJ g h) c t = slice (mulJ f h) c t - slice (mulJ g h) c t := rfl
      rw [e', slice_mulJ_true, slice_mulJ_true, e, e, ih, ih]
      abel

lemma mulJ_sub_right (f g h : Jet p) : mulJ f (g - h) = mulJ f g - mulJ f h := by
  induction p with
  | zero =>
    funext a x
    simp [mulJ, mul_sub]
  | succ p ih =>
    refine jet_ext fun b t => ?_
    cases b
    · simp only [slice_mulJ_false]
      exact ih _ _ _
    · simp only [slice_mulJ_true]
      have e (c) : slice (g - h) c t = slice g c t - slice h c t := rfl
      have e' (c) : slice (mulJ f g - mulJ f h) c t = slice (mulJ f g) c t - slice (mulJ f h) c t := rfl
      rw [e', slice_mulJ_true, slice_mulJ_true, e, e, ih, ih]
      abel

lemma mulJ_zero_left (f : Jet p) : mulJ 0 f = 0 := by
  have := mulJ_sub_left 0 0 f
  simpa using this

lemma mulJ_zero_right (f : Jet p) : mulJ f 0 = 0 := by
  have := mulJ_sub_right f 0 0
  simpa using this

/-- Absolute continuity of every section of a jet along its first axis, at every anchor. -/
def JReg : {p : ℕ} → Jet p → Prop
  | 0, _ => True
  | _+1, J => (∀ x, inside x → acPair (fun t => slice J false t (base _) x) (fun t => slice J true t (base _) x)) ∧
    ∀ b, ∀ t ∈ Icc (0 : ℝ) 1, JReg (slice J b t)

lemma JReg.along {J : Jet p} (h : JReg J) : Along acPair J := by
  induction p with
  | zero => trivial
  | succ p ih => exact ⟨h.1, ih (h.2 false 0 ⟨le_rfl, zero_le_one⟩), fun t ht => ih (h.2 true t ht)⟩

lemma JReg.add {f g : Jet p} (hf : JReg f) (hg : JReg g) : JReg (f + g) := by
  induction p with
  | zero => trivial
  | succ p ih =>
    exact ⟨fun x hx => (hf.1 x hx).add (hg.1 x hx), fun b t ht => ih (hf.2 b t ht) (hg.2 b t ht)⟩

lemma JReg.zero : JReg (fun _ _ => 0 : Jet p) := by
  induction p with
  | zero => trivial
  | succ p ih => exact ⟨fun _ _ => acPair.const 0, fun _ _ _ => ih⟩

lemma JReg.mulJ {f g : Jet p} (hf : JReg f) (hg : JReg g) : JReg (mulJ f g) := by
  induction p with
  | zero => trivial
  | succ p ih =>
    refine ⟨fun x hx => ?_, fun b t ht => ?_⟩
    · have := (hf.1 x hx).mul (hg.1 x hx)
      simpa [slice_mulJ_false, slice_mulJ_true, mulJ_base, Pi.add_apply] using this
    · cases b
      · rw [slice_mulJ_false]
        exact ih (hf.2 _ t ht) (hg.2 _ t ht)
      · rw [slice_mulJ_true]
        exact (ih (hf.2 true t ht) (hg.2 false t ht)).add (ih (hf.2 false t ht) (hg.2 true t ht))

lemma JM.comp {Ω Ω' : Type} [MeasurableSpace Ω] [MeasurableSpace Ω'] {J : Ω → Jet p} (h : JM J) {φ : Ω' → Ω}
    (hφ : Measurable φ) : JM fun w => J (φ w) :=
  fun a => (h a).comp (hφ.comp measurable_fst |>.prodMk measurable_snd)

lemma JM.toSlice {Ω : Type} [MeasurableSpace Ω] {J : Ω → Jet (p+1)} (h : JM J) (b : Bool) :
    JM fun w : Ω × ℝ => slice (J w.1) b w.2 :=
  fun a => (h (front b a)).comp (measurable_fst.comp measurable_fst |>.prodMk
    (measurable_front (measurable_snd.comp measurable_fst) measurable_snd))

lemma JM.of_slice {Ω : Type} [MeasurableSpace Ω] {J : Ω → Jet (p+1)}
    (h : ∀ b, JM fun w : Ω × ℝ => slice (J w.1) b w.2) : JM J := by
  intro a
  obtain ⟨b, a', rfl⟩ := exists_front a
  have := (h b a').comp (((measurable_fst).prodMk ((measurable_pi_apply 0).comp measurable_snd)).prodMk
    (measurable_pi_iff.mpr fun j => (measurable_pi_apply j.succ).comp measurable_snd) :
      Measurable fun z : Ω × Param (p+1) => ((z.1, z.2 0), Fin.tail z.2))
  convert this using 1
  funext z
  simp only [Function.comp, slice]
  rw [show front (z.2 0) (Fin.tail z.2) = z.2 from Fin.cons_self_tail _]

lemma JM.add {Ω : Type} [MeasurableSpace Ω] {f g : Ω → Jet p} (hf : JM f) (hg : JM g) :
    JM fun w => f w + g w :=
  fun a => (hf a).add (hg a)

lemma JM.sub {Ω : Type} [MeasurableSpace Ω] {f g : Ω → Jet p} (hf : JM f) (hg : JM g) :
    JM fun w => f w - g w :=
  fun a => (hf a).sub (hg a)

lemma JM.mulJ {Ω : Type} [MeasurableSpace Ω] {f g : Ω → Jet p} (hf : JM f) (hg : JM g) :
    JM fun w => mulJ (f w) (g w) := by
  induction p generalizing Ω with
  | zero => exact fun a => (hf a).mul (hg a)
  | succ p ih =>
    refine JM.of_slice fun b => ?_
    cases b
    · simp only [slice_mulJ_false]
      exact ih (JM.toSlice hf false) (JM.toSlice hg false)
    · simp only [slice_mulJ_true]
      exact (ih (JM.toSlice hf true) (JM.toSlice hg false)).add (ih (JM.toSlice hf false) (JM.toSlice hg true))

lemma JReg.sub {f g : Jet p} (hf : JReg f) (hg : JReg g) : JReg (f - g) := by
  induction p with
  | zero => trivial
  | succ p ih =>
    exact ⟨fun x hx => (hf.1 x hx).sub (hg.1 x hx), fun b t ht => ih (hf.2 b t ht) (hg.2 b t ht)⟩

end Product

end TensorEngine.DyckTracking
