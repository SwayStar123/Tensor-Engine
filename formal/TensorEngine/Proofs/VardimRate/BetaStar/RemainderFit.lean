-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.RowStein
import TensorEngine.Proofs.VardimRate.BetaStar.ApproxEquations
import TensorEngine.Proofs.VardimRate.BetaStar.PopulationBounds
import TensorEngine.Proofs.VardimRate.BetaStar.MomentError

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Prefix ball control, with earlier but not current coefficients restricted. -/
def PrefixBound (θ : P.Params) (t : ℕ) (K : ℝ) : Prop :=
  (∀ r s : Fin P.T, r.val < t → |θ.a r s| ≤ K ∧ |θ.gamma r s| ≤ K) ∧
  ∀ j : Fin P.T, j.val < t → |θ.mu j| ≤ K

/-- Radii chosen before the good-event constants or accuracy parameters. -/
structure Radii (R : ℝ) where
  radius : ℕ → ℝ
  positive : ∀ j, 0 < radius j
  mono : Monotone radius
  step : ∀ (θ : P.Params) (t : Fin P.T), P.PrefixBound θ t (radius t) →
    |θ.mu t| ≤ 2 + |P.rowMean (P.spec.momentClass t) (fun z => P.rowMoment θ z t)| →
    (∀ s, |θ.a t s| ≤ Real.sqrt
      (R * (2 + P.rowMean (P.spec.inputClass t) (fun z => P.rowH θ z t ^ 2)))) →
    (∃ ratio : ℝ, 1/R ≤ ratio ∧ ratio ≤ R ∧ ∀ s ∈ P.opposite t,
      (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0) * θ.gamma t i) =
        ratio * P.rowMean (P.spec.inputClass t) (fun z => z s * P.rowH θ z t)) →
    (∀ s ∈ P.opposite t, |θ.gamma t s| ≤
      sInf {B : ℝ | 0 ≤ B ∧ ∃ γ : Fin P.T → ℝ,
        (∀ r, |γ r| ≤ B) ∧ ∀ r ∈ P.opposite t,
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0) * γ i) =
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0) * θ.gamma t i)} + 1) →
    (∀ s ∉ P.opposite t, θ.gamma t s = 0) →
    P.PrefixBound θ (t.val+1) (radius (t.val+1))

/-- Deterministic construction of the balls, using the bounded solution of Stein at each prefix. -/
theorem remainder_radii (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (hR : 1 ≤ R) :
    Nonempty (P.Radii R) := by
  have Kpos (K : ℝ) : 0 < max 1 K := zero_lt_one.trans_le (le_max_left _ _)
  choose C₀ hC₀ hC using fun K : ℝ => P.row_population_bounds p q hp (max 1 K) (Kpos K)
  choose B hB hS using fun (K : ℝ) (t : Fin P.T) => P.stein_step p q hp t (max 1 K) R (Kpos K) hR
  let budget (K : ℝ) := 3+C₀ K+Real.sqrt (R*(2+C₀ K))+∑ t : Fin P.T, B K t
  have hbud (K : ℝ) : 0 ≤ budget K := by
    unfold budget
    positivity [hC₀ K, sum_nonneg (s := (univ : Finset (Fin P.T))) (fun t _ => (hB K t).le)]
  let rad : ℕ → ℝ := Nat.rec (motive := fun _ => ℝ) 1 (fun _ r => r+budget r)
  have hstep (j : ℕ) : rad j ≤ rad (j+1) := le_add_of_nonneg_right (hbud (rad j))
  have hmono : Monotone rad := monotone_nat_of_le_succ hstep
  have hpos (j : ℕ) : 0 < rad j := zero_lt_one.trans_le (hmono (Nat.zero_le j))
  refine ⟨⟨rad,hpos,hmono,?_⟩⟩
  intro θ t hθ hμ ha hnormal hmin hzero
  let K := rad t.val
  let θ' := θ.trim t.val
  have htrim : θ'.Bounded (max 1 K) := by
    constructor
    · intro j r
      by_cases h : j.val < t.val
      · have h' := hθ.1 j r h
        exact ⟨(by simpa only [θ',Params.trim,if_pos h] using h'.1.trans (le_max_right 1 K)),
          (by simpa only [θ',Params.trim,if_pos h] using h'.2.trans (le_max_right 1 K))⟩
      · simp only [θ',Params.trim,if_neg h,abs_zero]
        all_goals first | exact (Kpos K).le | exact ⟨(Kpos K).le,(Kpos K).le⟩
    · intro j
      by_cases h : j.val < t.val
      · simpa only [θ',Params.trim,if_pos h] using (hθ.2 j h).trans (le_max_right 1 K)
      · simp only [θ',Params.trim,if_neg h,abs_zero]
        all_goals first | exact (Kpos K).le | exact ⟨(Kpos K).le,(Kpos K).le⟩
  have hm (z : Fin P.T → ℝ) : P.rowMoment θ' z t = P.rowMoment θ z t :=
    P.rowMoment_trim θ t.val z t le_rfl
  have hh (z : Fin P.T → ℝ) : P.rowH θ' z t = P.rowH θ z t :=
    (P.row_trim θ t.val z t).2 le_rfl
  obtain ⟨hpopM,hpopH⟩ := hC K θ' htrim t
  simp_rw [hm] at hpopM
  simp_rw [hh] at hpopH
  obtain ⟨ratio,hratio,hratio',hnorm⟩ := hnormal
  obtain ⟨γ,hγ,hEq⟩ := hS K t θ' ratio htrim hratio hratio'
  have hsum (s : Fin P.T) (hs : s ∈ P.opposite t) :
      (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0)*γ i) =
        ∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0)*θ.gamma t i := by
    have hmask : P.spec.outputClass s = P.spec.inputClass t := by
      obtain ⟨_,hm,ht⟩ := (mem_filter.mp hs).2
      unfold Spec.outputClass Spec.inputClass
      rw [hm]
      cases h₁ : P.spec.tr s <;> cases h₂ : P.spec.tr t <;> simp_all
    have he (z : Fin P.T → ℝ) :
        P.mask (P.spec.inputClass t) z s * P.rowH θ (P.mask (P.spec.inputClass t) z) t =
          z s * P.rowH θ z t := by
      rw [show P.mask (P.spec.inputClass t) z s = z s from if_pos hmask]
      exact congrArg (z s * ·) ((P.row_class_local θ _ _ t).2 (fun i hi => if_pos hi))
    have hq := hEq s hs
    simp_rw [hh] at hq
    have hcoeff : (∑ i ∈ P.opposite t, (if s ≤ i then θ'.a i s else 0)*γ i) =
        (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0)*γ i) := by
      refine sum_congr rfl fun i hi => ?_
      have hit : i.val < t.val := (mem_filter.mp hi).2.1
      simp only [θ',Params.trim,if_pos hit]
    rw [hcoeff] at hq
    have hn := hnorm s hs
    simp_rw [rowMean,he] at hn
    exact hq.symm.trans hn.symm
  have hInf (s : Fin P.T) (hs : s ∈ P.opposite t) : |θ.gamma t s| ≤ B K t+1 := by
    let S := {b : ℝ | 0 ≤ b ∧ ∃ g : Fin P.T → ℝ, (∀ r, |g r| ≤ b) ∧
      ∀ r ∈ P.opposite t,
        (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*g i) =
          ∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*θ.gamma t i}
    have hLb : BddBelow S := ⟨0,fun _ hb => hb.1⟩
    have hSb : B K t ∈ S := ⟨(hB K t).le,γ,hγ,hsum⟩
    exact (hmin s hs).trans (add_le_add (csInf_le hLb hSb) le_rfl)
  have hBs : B K t ≤ ∑ j : Fin P.T, B K j :=
    single_le_sum (fun j _ => (hB K j).le) (mem_univ t)
  have hpop : |θ.mu t| ≤ 2+C₀ K := hμ.trans (add_le_add le_rfl hpopM)
  have hA (s : Fin P.T) : |θ.a t s| ≤ Real.sqrt (R*(2+C₀ K)) :=
    (ha s).trans (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (add_le_add le_rfl hpopH)
      (zero_le_one.trans hR)))
  have hΓ (s : Fin P.T) : |θ.gamma t s| ≤ B K t + 1 := by
    by_cases hs : s ∈ P.opposite t
    · exact hInf s hs
    · rw [hzero s hs,abs_zero]
      positivity [hB K t]
  have hR' : rad (t.val+1) = K+budget K := rfl
  have hμ' : |θ.mu t| ≤ rad (t.val+1) := by
    rw [hR']
    unfold budget
    linarith only [hpop,(hpos t.val).le,Real.sqrt_nonneg (R*(2+C₀ K)),hBs,(hB K t).le]
  have hAΓ (s : Fin P.T) : |θ.a t s| ≤ rad (t.val+1) ∧ |θ.gamma t s| ≤ rad (t.val+1) := by
    rw [hR']
    unfold budget
    exact ⟨by linarith only [hA s,(hpos t.val).le,hC₀ K,hBs,(hB K t).le],
      by linarith only [hΓ s,(hpos t.val).le,hC₀ K,hBs,Real.sqrt_nonneg (R*(2+C₀ K))]⟩
  refine ⟨fun r s hr => ?_,fun r hr => ?_⟩
  · rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with h | h
    · exact ⟨(hθ.1 r s h).1.trans (hstep t.val),(hθ.1 r s h).2.trans (hstep t.val)⟩
    · rw [show r = t from Fin.ext h]
      exact hAΓ s
  · rcases lt_or_eq_of_le (Nat.le_of_lt_succ hr) with h | h
    · exact (hθ.2 r h).trans (hstep t.val)
    · rwa [show r = t from Fin.ext h]

/-- The row error in the unnormalized Euclidean norm. -/
def gError (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T) : Vec (Coord n) :=
  P.outputs n x.1 t - embed n (P.spec.outputClass t)
    (fun i => P.rowG θ (P.gaussianRow n x (P.spec.outputClass t) i) t)

/-- The input error in the unnormalized Euclidean norm. -/
def hError (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T) : Vec (Coord n) :=
  P.inputs n x.1 t - embed n (P.spec.inputClass t)
    (fun i => P.rowH θ (P.gaussianRow n x (P.spec.inputClass t) i) t)

/-- The deterministic conclusions of Lemma 5 (first error zero; output and Gram anchoring). -/
structure RawFit (n : C → ℕ) (x : P.Sample n) (p : ℕ) (K : P.Radii R) (B Y : ℝ) (cutoff : ℕ) where
  θ : P.Params
  prefix_bound : ∀ t ≤ cutoff, P.PrefixBound θ t (K.radius t)
  bound : θ.Bounded (K.radius P.T)
  actual_a : ∀ (t s : Fin P.T), t.val < cutoff → θ.a t s =
    if t = s then (P.queries n).diag (P.inputs n x.1) t
    else if s ∈ P.same t then (P.queries n).coeff (P.inputs n x.1) t s else 0
  actual_mu : ∀ t : Fin P.T, t.val < cutoff → P.keptMoment t → θ.mu t = outMoment P.spec n x.1 t
  stein : ∀ t : Fin P.T, t.val < cutoff → P.SteinAt (VardimRate.minimumRatios n) θ t
  first_error : ∀ t : Fin P.T, t.val < cutoff → P.rank t = 0 → P.gError n x θ t = 0
  g_error : ∀ t : Fin P.T, t.val < cutoff → ‖P.gError n x θ t‖ ≤ B * Y ^ (((p+1 : ℕ) ^ (P.rank t / 2) : ℝ) / 2)
  h_error : ∀ t : Fin P.T, t.val < cutoff → t.val ∈ P.steps →
    ‖P.hError n x θ t‖ ≤ B * Y ^ (((p+1 : ℕ) ^ ((P.rank t + 1) / 2) : ℝ) / 2)
  padding_h : ∀ t : Fin P.T, t.val < cutoff → t.val ∉ P.steps → P.hError n x θ t = 0
  padding_g : ∀ t : Fin P.T, t.val < cutoff → t.val ∉ P.steps → P.gError n x θ t = 0

end TensorEngine.VardimReal.BetaStar.Program
