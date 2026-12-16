import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import TensorEngine.Core.Nest
import TensorEngine.Proofs.Core.Envelope
import TensorEngine.Proofs.Core.ProgramMeasurable

open MeasureTheory ProbabilityTheory Set

noncomputable section
namespace TensorEngine.Core.Interval

namespace Nest

variable {α β γ : Type}

def push : List α → (ℕ → α) → ℕ → α
  | [], θ => θ
  | a :: l, θ => fun i => Nat.casesOn i a (push l θ)

lemma push_rel {R : α → β → Prop} {l : List α} {L : List β} (hl : List.Forall₂ R l L)
    {θ : ℕ → α} {B : List β} {d : β} (h : ∀ i, R (θ i) (nth d B i)) :
    ∀ i, R (push l θ i) (nth d (L ++ B) i) := by
  induction hl with
  | nil => exact h
  | cons ha _ ih =>
    rintro (_|i)
    · exact ha
    · exact ih i

lemma map_ok {f : α → Option β} {g : α → γ} {R : γ → β → Prop} {l : List α} {L : List β}
    (h : l.mapM f = some L) (hf : ∀ a b, f a = some b → R (g a) b) : List.Forall₂ R (l.map g) L := by
  induction l generalizing L with
  | nil =>
    obtain rfl : [] = L := by simpa using h
    exact .nil
  | cons a l ih =>
    simp only [List.mapM_cons] at h
    cases ha : f a with
    | none => simp [ha] at h
    | some b =>
      cases hl : l.mapM f with
      | none => simp [ha, hl] at h
      | some bs =>
        obtain rfl : b :: bs = L := by simpa [ha, hl] using h
        exact .cons (hf _ _ ha) (ih hl)

def Inner.fn (g : Inner) (θ : ℕ → ℝ) (v : ℝ) := denote g.p g.k (push [v] θ)

def Inner.mean (g : Inner) (θ : ℕ → ℝ) (v : ℝ) := ∫ z, g.fn θ v z ∂(gaussianReal 0 1)

/-- The outer integrand at v: the inner means at `ratio * v`. -/
def integrand (q : Request) (θ : ℕ → ℝ) (v : ℝ) :=
  denote q.outer q.k (push (q.ins.map fun g => g.mean θ (g.ratio * v)) θ) v

lemma measurable_integrand (q : Request) (θ : ℕ → ℝ) : Measurable (integrand q θ) := by
  apply varying measurable_id'
  induction q.ins with
  | nil => exact fun _ => measurable_const
  | cons g l ih =>
    rintro (_|i)
    · have h : Measurable fun x : ℝ × ℝ => g.fn θ x.1 x.2 := by
        apply varying measurable_snd
        rintro (_|i)
        · exact measurable_fst
        · exact measurable_const
      exact (h.stronglyMeasurable.integral_prod_right' |>.measurable).comp (measurable_const_mul (g.ratio : ℝ))
    · exact ih i

variable {bs : List (ℚ × ℚ)} {θ : ℕ → ℝ} {q : Request} {g : Inner} {r : Bool} {v z : ℝ}

def Ranges (bs : List (ℚ × ℚ)) (θ : ℕ → ℝ) :=
  ∀ i (hi : i < bs.length), (bs[i].1 : ℝ) ≤ θ i ∧ θ i ≤ bs[i].2

lemma boxes_rel (hθ : Ranges bs θ) (v z : ℝ) : ∀ i, Rel v z (θ i) (nth {} (boxes bs) i) := by
  induction bs generalizing θ with
  | nil => exact fun i => unknown _ _ _
  | cons b bs ih =>
    rintro (_|i)
    · have h := hθ 0 (by simp)
      constructor <;> simp_all [boxes, nth, Plane.atR]
    · exact ih (θ := fun j => θ (j+1)) (fun j hj => hθ (j+1) (by simpa)) i

lemma check_rel (hθ : Ranges bs θ) {k t : ℚ} {b : Bound} (h : g.check bs k t r = some b) (v z : ℝ) :
    Rel v z (g.fn θ (k * v) z) b := by
  apply bound_sound (B := nth {} (.affine { c := 0, v := k } :: boxes bs)) _ (affine _ (by simp [Plane.atR])) h
  rintro (_|i)
  · exact affine _ (by simp [Plane.atR, push])
  · exact boxes_rel hθ _ _ i

lemma uniform_bound (hθ : Ranges bs θ) {n : ℚ} (h : g.uniform bs = some n) (v z : ℝ) :
    |g.fn θ v z| ≤ Real.exp n := by
  obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
  by_cases e : a.z = 0 ∧ a.v = 0
  · obtain rfl : a.c = n := by simpa [guard, e] using h
    simpa [Plane.atR, e.1, e.2] using (check_rel hθ hb v z).cap _ ha
  · simp [guard, e] at h

lemma gaussianTail_sound {G : ℕ} {n t : ℤ} {c : ℚ} (h : gaussianTail G c n = some t) :
    0 ≤ (n : ℝ) / 2 ^ G ∧ Real.exp c * Real.exp (0 * (n / 2 ^ G) - ((n : ℝ) / 2 ^ G)^2 / 2) ≤ (t : ℝ) / 2 ^ P := by
  unfold gaussianTail at h
  split at h
  · rename_i hn
    dsimp only at h
    split at h <;> try contradiction
    obtain rfl := Option.some.inj h
    refine ⟨by positivity, ?_⟩
    rw [← Real.exp_add]
    have hm := (Ival.mem_exp (Ival.mem_rat (c - ((n : ℚ) / 2 ^ G)^2 / 2))).2
    rw [Rat.cast_sub, Rat.cast_div, Rat.cast_pow, Rat.cast_div, Rat.cast_pow, Rat.cast_intCast,
      Rat.cast_ofNat] at hm
    simpa [sub_eq_add_neg] using hm
  · contradiction

lemma avg_rel (hθ : Ranges bs θ) {b : Bound} (h : g.tail bs r = some b) (v : ℝ) :
    Rel v 0 (g.mean θ (g.ratio * v)) b := by
  obtain ⟨a, ha, rfl⟩ := Option.map_eq_some_iff.mp h
  constructor <;> simp [Bound.avg]
  · intro l hl
    let B := fun z : ℝ => Real.exp (l.atR v z)
    have hB : B = fun z : ℝ => Real.exp (l.c + l.v * v) * Real.exp (l.z * z) :=
      funext fun _ => Real.exp_add _ _
    have hi : Integrable B (gaussianReal 0 1) := by
      rw [hB]
      exact (integrable_exp_mul_gaussianReal _).const_mul _
    have hle : ∀ z, |g.fn θ (g.ratio * v) z| ≤ B z := fun z => (check_rel hθ ha v z).cap _ hl
    have hf := hi.mono' (varying (B := fun _ => push [g.ratio * v] θ) measurable_id' (fun _ => measurable_const) g.p g.k).aestronglyMeasurable
      (ae_of_all _ fun z => by simpa [Inner.fn] using hle z)
    refine abs_integral_le_integral_abs.trans ((integral_mono hf.abs hi hle).trans_eq ?_)
    have mg := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) (l.z : ℝ)
    simp only [mgf, id, zero_mul, NNReal.coe_one, one_mul, zero_add] at mg
    rw [hB, integral_const_mul, mg, ← Real.exp_add]
    simp [Plane.avg, Plane.atR]
    ring_nf
  · intro hu
    have hle : ∀ z, 0 ≤ g.fn θ (g.ratio * v) z ∧ g.fn θ (g.ratio * v) z ≤ 1 := fun z => (check_rel hθ ha v z).unit hu
    refine ⟨integral_nonneg (fun z => (hle z).1), ?_⟩
    have hi : Integrable (g.fn θ (g.ratio * v)) (gaussianReal 0 1) :=
      (integrable_const (1 : ℝ)).mono' (varying (B := fun _ => push [g.ratio * v] θ) measurable_id' (fun _ => measurable_const) g.p g.k).aestronglyMeasurable
        (ae_of_all _ fun z => by simpa [abs_of_nonneg (hle z).1] using (hle z).2)
    simpa [Inner.mean] using integral_mono hi (integrable_const (1 : ℝ)) (fun z => (hle z).2)

def side (r : Bool) (x : ℝ) : Set ℝ := if r then Ioi x else Iic x

lemma tail_sound (hθ : Ranges q.box θ) {x : ℚ} {T : Ival} (h : tail q r x = some T) :
    IntegrableOn (integrand q θ) (side r x) ∧ T.Mem (∫ v in side r x, integrand q θ v) := by
  obtain ⟨gs, hg, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
  let d := if r then -a.v else a.v
  obtain ⟨_, hg', h⟩ := Option.bind_eq_some_iff.mp h
  have hd : 0 < d := by
    by_contra hn
    simp only [guard, show ¬0 < (if r then -a.v else a.v) from hn, ite_false] at hg'
    contradiction
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  have he : ∀ v, |integrand q θ v| ≤ Real.exp (a.c + a.v * v) := by
    intro v
    have hgs := map_ok (g := fun g : Inner => g.mean θ (g.ratio * v)) (R := Rel v 0) hg (fun _ _ h => avg_rel hθ h v)
    have hrel := bound_sound (push_rel hgs (boxes_rel hθ v 0)) (x := v) (a := vBound)
      (affine _ (by simp [Plane.atR])) hb
    simpa [Plane.atR, integrand] using hrel.cap a ha
  have hB : IntegrableOn (fun v => Real.exp (a.c + a.v * v)) (side r x) ∧
      (∫ v in side r x, Real.exp (a.c + a.v * v)) = Real.exp (a.c + a.v * x) * (d : ℝ)⁻¹ := by
    simp_rw [Real.exp_add]
    rw [integral_const_mul]
    cases r
    · have hp : (0 : ℝ) < a.v := by exact_mod_cast (show 0 < a.v from hd)
      exact ⟨(integrableOn_exp_mul_Iic hp _).const_mul _, by
        simp [side, d, integral_exp_mul_Iic hp, div_eq_mul_inv, mul_assoc]⟩
    · have hp : (a.v : ℝ) < 0 := by exact_mod_cast neg_pos.mp (show 0 < -a.v from hd)
      exact ⟨(integrableOn_exp_mul_Ioi hp _).const_mul _, by
        simp [side, d, integral_exp_mul_Ioi hp, div_eq_mul_inv, mul_assoc]⟩
  have hf := hB.1.mono' (measurable_integrand q θ).aestronglyMeasurable
    (ae_of_all _ fun v => by simpa using he v)
  have hT := Ival.mem_mul (Ival.mem_exp (Ival.mem_rat (a.c + a.v * x))) (Ival.mem_rat d⁻¹)
  have hh := abs_integral_le_integral_abs.trans ((integral_mono hf.abs hB.1 he).trans_eq hB.2)
  push_cast at hT
  have hh' := abs_le.mp (hh.trans hT.2)
  exact ⟨hf, by simpa only [Int.cast_neg, neg_div] using hh'.1, hh'.2⟩

end Nest
end TensorEngine.Core.Interval
