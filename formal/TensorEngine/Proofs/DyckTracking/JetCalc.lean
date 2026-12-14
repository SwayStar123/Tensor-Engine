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

/-- Bounded on the cube, for every mask. -/
def JBd (B : ℝ) (J : Jet p) : Prop := ∀ a x, inside x → |J a x| ≤ B

lemma JBd.slice {B : ℝ} {J : Jet (p+1)} (h : JBd B J) (b : Bool) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    JBd B (slice J b t) := fun _ _ hx => h _ _ (inside_front ht hx)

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

lemma mulJ_bound {B C : ℝ} {f g : Jet p} (hf : JBd B f) (hg : JBd C g) (hB : 0 ≤ B) (hC : 0 ≤ C) :
    JBd (2 ^ p * (B * C)) (mulJ f g) := by
  induction p with
  | zero =>
    intro a x hx
    simpa [mulJ, abs_mul] using mul_le_mul (hf a x hx) (hg a x hx) (abs_nonneg _) hB
  | succ p ih =>
    intro a x hx
    obtain ⟨b, a', rfl⟩ := exists_front a
    obtain ⟨t, x', rfl⟩ := exists_front x
    obtain ⟨ht, hx'⟩ := inside_front_iff.mp hx
    have h00 := ih (hf.slice false ht) (hg.slice false ht) a' x' hx'
    have h10 := ih (hf.slice true ht) (hg.slice false ht) a' x' hx'
    have h01 := ih (hf.slice false ht) (hg.slice true ht) a' x' hx'
    cases b
    · have := congrFun (congrFun (slice_mulJ_false f g t) a') x'
      simp only [slice] at this
      rw [this]
      refine h00.trans ?_
      rw [pow_succ]
      nlinarith [mul_nonneg hB hC, pow_nonneg (zero_le_two : (0 : ℝ) ≤ 2) p]
    · have := congrFun (congrFun (slice_mulJ_true f g t) a') x'
      simp only [slice, Pi.add_apply] at this
      rw [this]
      refine (abs_add_le _ _).trans ((add_le_add h10 h01).trans ?_)
      rw [pow_succ]
      nlinarith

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

end Product

end TensorEngine.DyckTracking
