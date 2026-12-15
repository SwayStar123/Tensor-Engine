/- Measurable functions with polynomial growth (`PB`) under the standard Gaussian: closed under pseudo-Lipschitz maps,
   unit steps and piecewise expressions (`PB.eval`); a vector of them is square integrable (`integrable_sq_of_pb`),
   so a regular outer average of such rows has a Lipschitz limit (`outerLim_pl_of_pb`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.Programs.GaussianGrowth
import TensorEngine.Proofs.Programs.NonSmooth.Reg
import TensorEngine.Proofs.Programs.Outer.Regular

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-- Measurable, with |f ξ| ≤ C (1 + ‖ξ‖)^p. -/
def PB {m : ℕ} (f : (Fin m → ℝ) → ℝ) : Prop :=
  Measurable f ∧ ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ ξ, |f ξ| ≤ C * (1 + ‖ξ‖) ^ p

section PBcalc

variable {m : ℕ}

lemma PB.const (c : ℝ) : PB (m := m) fun _ => c :=
  ⟨measurable_const, |c|, 0, abs_nonneg c, fun ξ => by simp⟩

lemma PB.coord (j : Fin m) : PB (m := m) fun ξ => ξ j :=
  ⟨measurable_pi_apply j, 1, 1, zero_le_one, fun ξ => by
    rw [one_mul, pow_one]
    have := norm_le_pi_norm ξ j
    rw [Real.norm_eq_abs] at this
    linarith [norm_nonneg ξ]⟩

lemma PB.comp_pl {r : ℕ} {g : (Fin r → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hg : PseudoLipschitz g L p)
    {f : Fin r → (Fin m → ℝ) → ℝ} (hf : ∀ i, PB (f i)) : PB fun ξ => g fun i => f i ξ := by
  choose hm C q hC hb using hf
  set Ca := ∑ i, C i
  set Q := ∑ i, q i
  have hCa : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  refine ⟨hg.continuous.measurable.comp (measurable_pi_iff.2 hm), (|g 0| + |L|) * (1 + Ca) ^ (p + 1),
    Q * (p + 1), by positivity, fun ξ => ?_⟩
  have hv : ‖fun i => f i ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  have h1 : 1 + ‖fun i => f i ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (one_le_one_add_norm ξ)
    nlinarith
  calc |g fun i => f i ξ| ≤ (|g 0| + |L|) * (1 + ‖fun i => f i ξ‖) ^ (p + 1) := hg.growth _
    _ ≤ (|g 0| + |L|) * ((1 + Ca) * (1 + ‖ξ‖) ^ Q) ^ (p + 1) := by gcongr
    _ = (|g 0| + |L|) * (1 + Ca) ^ (p + 1) * (1 + ‖ξ‖) ^ (Q * (p + 1)) := by
      rw [mul_pow, ← pow_mul]
      ring

lemma PB.add {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) : PB fun ξ => f ξ + g ξ := by
  have h := PB.comp_pl pl_add2 (f := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PB.mul {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) : PB fun ξ => f ξ * g ξ := by
  obtain ⟨L, p, hp⟩ := pl_mul2
  have h := PB.comp_pl hp (f := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PB.sub {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) : PB fun ξ => f ξ - g ξ := by
  have h := hf.add ((PB.const (-1)).mul hg)
  refine (funext fun ξ => ?_ : (fun ξ => f ξ + -1 * g ξ) = fun ξ => f ξ - g ξ) ▸ h
  ring

lemma PB.finset_sum {ι : Type*} (S : Finset ι) {f : ι → (Fin m → ℝ) → ℝ} (hf : ∀ i ∈ S, PB (f i)) :
    PB fun ξ => ∑ i ∈ S, f i ξ := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using PB.const (m := m) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hf j (Finset.mem_insert_self j S)).add (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

lemma PB.ite_const (P : Prop) [Decidable P] {f : (Fin m → ℝ) → ℝ} (hf : PB f) :
    PB fun ξ => if P then f ξ else 0 := by
  by_cases h : P
  · simpa [h] using hf
  · simpa [h] using PB.const (m := m) 0

lemma PB.heav {f : (Fin m → ℝ) → ℝ} (hf : Measurable f) : PB fun ξ => heav (f ξ) :=
  ⟨measurable_heav.comp hf, 1, 0, zero_le_one, fun ξ => by simpa using abs_heav_le (f ξ)⟩

lemma PB.comp_lip {m' : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : PB f) {r : (Fin m' → ℝ) → (Fin m → ℝ)}
    (hr : Measurable r) (hr0 : ∀ a, ‖r a‖ ≤ ‖a‖) : PB fun e => f (r e) := by
  obtain ⟨hm, C, p, hC, hb⟩ := hf
  refine ⟨hm.comp hr, C, p, hC, fun e => (hb (r e)).trans ?_⟩
  gcongr
  exact hr0 e

lemma PB.eval {d : ℕ} {u : Fin d → (Fin m → ℝ) → ℝ} (hu : ∀ i, PB (u i)) :
    ∀ (ex : PExpr d), ex.WF → PB fun ξ => ex.eval fun i => u i ξ
  | .var j, _ => hu j
  | .comp g args, h => by
      obtain ⟨⟨L, p, hg⟩, ha⟩ := h
      exact PB.comp_pl hg (f := fun i ξ => (args i).eval fun i' => u i' ξ) fun i => PB.eval hu (args i) (ha i)
  | .step κ, h => PB.heav (PB.eval hu κ h).1

lemma PB.integrable_mul {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) :
    Integrable (fun ξ => f ξ * g ξ) (stdPi m) := by
  obtain ⟨hm, C, p, hC, hb⟩ := hf.mul hg
  exact integrable_stdPi_of_growth hm.aestronglyMeasurable hb

lemma PB.of_pl {f : (Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) : PB f :=
  PB.comp_pl hf (f := fun i ξ => ξ i) PB.coord

/-- A vector of PB coordinates is measurable with a finite second moment under the standard Gaussian. -/
lemma integrable_sq_of_pb {k : ℕ} {Φ : (Fin m → ℝ) → Fin k → ℝ} (h : ∀ i, PB fun ξ => Φ ξ i) :
    Measurable Φ ∧ Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) (stdPi m) := by
  have hm : Measurable Φ := measurable_pi_iff.2 fun i => (h i).1
  choose _ C q hC hb using h
  refine ⟨hm, ?_⟩
  set Ca := ∑ i, C i with hCa
  set Q := ∑ i, q i with hQ
  have hCa0 : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  have hnorm : ∀ ξ, ‖Φ ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q := fun ξ =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  refine integrable_stdPi_of_growth (C := (1 + Ca) ^ 2) (r := 2 * Q)
    ((measurable_const.add hm.norm).pow_const 2).aestronglyMeasurable fun ξ => ?_
  have h1 : 1 ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (by linarith [norm_nonneg ξ])
  have h2 : 1 + ‖Φ ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have := hnorm ξ
    nlinarith
  rw [abs_of_nonneg (by positivity), pow_mul', ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) h2 2

/-- **The limit of a regular outer average over PB rows is Lipschitz in the outer history**, which enters through a
    coordinatewise Lipschitz embedding. -/
lemma outerLim_pl_of_pb {k n : ℕ} {Φ : (Fin m → ℝ) → Fin k → ℝ} (hΦ : ∀ i, PB fun ξ => Φ ξ i)
    {Q : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {B L Le : ℝ} (hQ : Outer.Regular Q B L)
    {emb : (Fin n → ℝ) → Fin k → ℝ} (hemb : ∀ i, PseudoLipschitz (fun a => emb a i) Le 0) :
    ∃ L', PseudoLipschitz (fun a => Outer.outerLim (stdPi m) Φ Q (emb a)) L' 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb hΦ
  exact ⟨_, Outer.pl_comp_lip (Outer.outerLim_pl (stdPi m) Φ hmeas.aemeasurable hmom hQ) hemb⟩

end PBcalc

lemma PB.comp_pb {r m : ℕ} {g : (Fin r → ℝ) → ℝ} (hg : PB g) {f : Fin r → (Fin m → ℝ) → ℝ}
    (hf : ∀ i, PB (f i)) : PB fun ξ => g fun i => f i ξ := by
  obtain ⟨hgm, Cg, p, hCg, hgb⟩ := hg
  choose hm C q hC hb using hf
  set Ca := ∑ i, C i
  set Q := ∑ i, q i
  have hCa : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  refine ⟨hgm.comp (measurable_pi_iff.2 hm), Cg * (1 + Ca) ^ p, Q * p, by positivity, fun ξ => ?_⟩
  have hv : ‖fun i => f i ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  have h1 : 1 + ‖fun i => f i ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (one_le_one_add_norm ξ)
    nlinarith
  calc |g fun i => f i ξ| ≤ Cg * (1 + ‖fun i => f i ξ‖) ^ p := hgb _
    _ ≤ Cg * ((1 + Ca) * (1 + ‖ξ‖) ^ Q) ^ p := by gcongr
    _ = Cg * (1 + Ca) ^ p * (1 + ‖ξ‖) ^ (Q * p) := by
      rw [mul_pow, ← pow_mul]
      ring

lemma PB.comp_fn {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : PB f) {F : ℝ → ℝ} (hF : Continuous F)
    (hb : ∀ y, |F y| ≤ 1 + |y|) : PB fun ξ => F (f ξ) := by
  obtain ⟨hm, C, q, hC, hbd⟩ := hf
  refine ⟨hF.measurable.comp hm, 1 + C, q, by positivity, fun ξ => ?_⟩
  have h1 : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ q := one_le_pow₀ (one_le_one_add_norm ξ)
  calc |F (f ξ)| ≤ 1 + |f ξ| := hb _
    _ ≤ 1 + C * (1 + ‖ξ‖) ^ q := by linarith [hbd ξ]
    _ ≤ (1 + C) * (1 + ‖ξ‖) ^ q := by nlinarith

end TensorEngine.Programs.GenX.NonSmooth
