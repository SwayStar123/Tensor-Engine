import TensorEngine.Proofs.VardimRate.BorelTails.JointEvent

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {B : ℝ} {d : ℕ → ℝ}

/-- The two width multipliers in the Gram and opposite-class seeds. -/
abbrev Multipliers := (ℕ → ℝ) × (ℕ → ℝ)

def Design.factors (A : Design mat tr σ φ θ) (z : A.ι) : Multipliers :=
  (A.κ z,fun k => A.ω z (cls mat tr k) * A.ω z (oppClass mat tr k) * A.r z (A.oIn k) / A.N z)

/-- A predictor on ratio rays. Its identification uses the large-width law along each ray. -/
abbrev Predictor (k : ℕ) := Multipliers → ((Fin k → ℝ) → ℝ) → ℝ

def RowBound (d : ℕ → ℝ) (B L : ℝ) {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∀ r ≥ 1, ∀ u, (∀ j : Fin k, |u j| ≤ r ^ d j) → |f u| ≤ L * r ^ B

def movingEvent (A : Design mat tr σ φ θ) (k : ℕ) (Z : Predictor k)
    (z : A.ι) (o : A.O) (f : (Fin k → ℝ) → ℝ) (t : ℝ) : Set (Fin (A.N z) → Fin k → ℝ) :=
  {e | t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A k z e i)) - Z (A.factors z) f|}

/-- Uniform over individual tests in a fixed weighted ball, not a simultaneous empirical process. -/
def JointTests (A : Design mat tr σ φ θ) (β : ℝ) (d : ℕ → ℝ) (B : ℝ)
    (k : ℕ) (Z : Predictor k) : Prop :=
  ∀ L > (0:ℝ), ∃ bad, JointRate A β bad ∧ ∀ᶠ z in A.F, ∀ t : ℝ, 0 < t → t ≤ 1 →
    ∀ o f, Measurable f → A.Adm o f → RowBound d B L f →
      Limits.weightLaw (A.N z) k (movingEvent A k Z z o f t) ≤ bad z t

variable {Z : Predictor k}

lemma JointTests.track (h : JointTests A β d B k Z) (hβ : 0 ≤ β)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : WeightedTest d B k f)
    {o : A.O} (ha : A.Adm o f) {δ : ℝ} (hδ : 0 < δ) :
    JointEvent A β k fun z t e =>
      |winAvg (A.r z o) (fun i => f (prefixRows A k z e i)) - Z (A.factors z) f| < δ*t := by
  obtain ⟨L,hL,hb⟩ := hg
  obtain ⟨b,hb',he⟩ := h L hL
  let s := min δ 1
  have hs : 0 < s := lt_min hδ one_pos
  have hs₁ : s ≤ 1 := min_le_right _ _
  refine (hb'.scale hβ hs hs₁).mono ?_
  filter_upwards [he] with z hz t ht hu
  refine le_trans (measure_mono ?_) (hz _ (mul_pos hs ht)
    ((mul_le_of_le_one_left ht.le hs₁).trans hu) o f hf ha hb)
  intro e hne
  exact (mul_le_mul_of_nonneg_right (min_le_left δ 1) ht.le).trans (not_lt.1 hne)

lemma empty_average (A : Design mat tr σ φ θ) (z : A.ι) (o : A.O)
    (f : (Fin 0 → ℝ) → ℝ) (e : Fin (A.N z) → Fin 0 → ℝ) :
    winAvg (A.r z o) (fun i => f (prefixRows A 0 z e i)) = f Fin.elim0 := by
  have he (i) : prefixRows A 0 z e i = Fin.elim0 := Subsingleton.elim _ _
  simp only [he,winAvg_const (A.r_pos z o) (A.r_le z o)]

lemma joint_zero (A : Design mat tr σ φ θ) (β : ℝ) (d : ℕ → ℝ) (B : ℝ) :
    JointTests A β d B 0 (fun _ f => f Fin.elim0) := by
  refine fun _ _ => ⟨_,JointRate.zero,Eventually.of_forall fun z t ht _ o f _ _ _ => ?_⟩
  simp [movingEvent,empty_average,ht.not_ge]

end TensorEngine.Programs.Measurable
