/- Parameter LLN and the Cholesky recursion for smooth convergence modes. -/
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Rate.MomentLLN

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Programs (LocPL stdPi cholRec cholRec_lt_same cholRec_lt_ne cholRec_diag cholRec_gt)

/-- **LLN with a parameter converging with rate I.** If the parameter leaves every δ-ball around θ₀ only on events
    in I and F is LocPL at θ₀, then (1/n) Σ_i F(θ n E, E i) → E F(θ₀, ξ) with bad events in I. -/
theorem lln_param_I {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ}
    {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocPL F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  lln_param_reg_I hI (Programs.GenX.NonSmooth.LocReg.of_locPL hF) θ hθ

/-- Scalar convergence stable under smooth binary maps and exact vanishing off a small event. -/
structure CvMode {ι : Type*} (Ω : ι → Type*) where
  Cv : (∀ n, Ω n → ℝ) → ℝ → Prop
  Small : (∀ n, Set (Ω n)) → Prop
  const : ∀ c, Cv (fun _ _ => c) c
  zero : ∀ {X}, Small (fun n => {ω | X n ω ≠ 0}) → Cv X 0
  comp₂ : ∀ {X Y a b}, Cv X a → Cv Y b → ∀ f : ℝ → ℝ → ℝ,
    DifferentiableAt ℝ (fun z : ℝ × ℝ => f z.1 z.2) (a, b) →
      Cv (fun n ω => f (X n ω) (Y n ω)) (f a b)

namespace CvMode

variable {ι : Type*} {Ω : ι → Type*} (m : CvMode Ω) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ}

lemma sub (hX : m.Cv X a) (hY : m.Cv Y b) :
    m.Cv (fun n ω => X n ω - Y n ω) (a - b) :=
  m.comp₂ hX hY (· - ·) (differentiableAt_fst.sub differentiableAt_snd)

lemma mul (hX : m.Cv X a) (hY : m.Cv Y b) :
    m.Cv (fun n ω => X n ω * Y n ω) (a * b) :=
  m.comp₂ hX hY (· * ·) (differentiableAt_fst.mul differentiableAt_snd)

lemma sum {k : ℕ} {Z : Fin k → ∀ n, Ω n → ℝ} {z : Fin k → ℝ}
    (h : ∀ i, m.Cv (Z i) (z i)) :
    m.Cv (fun n ω => ∑ i, Z i n ω) (∑ i, z i) := by
  induction (Finset.univ : Finset (Fin k)) using Finset.induction_on with
  | empty => simpa only [Finset.sum_empty] using m.const 0
  | insert j s hj ih =>
    simp only [Finset.sum_insert hj]
    exact m.comp₂ (h j) ih (· + ·) (differentiableAt_fst.add differentiableAt_snd)

/-- A zero limiting pivot is exact outside a small event. -/
abbrev Pivot (X : ∀ n, Ω n → ℝ) (a : ℝ) := a ≠ 0 ∨ m.Small (fun n => {ω | X n ω ≠ 0})

lemma inv (h : m.Cv X a) (hp : m.Pivot X a) : m.Cv (fun n ω => (X n ω)⁻¹) a⁻¹ := by
  by_cases ha : a = 0
  · rw [ha, inv_zero]
    apply m.zero
    simpa only [ne_eq, inv_eq_zero] using hp.resolve_left (not_not.mpr ha)
  exact m.comp₂ h h (fun x _ => x⁻¹) (differentiableAt_fst.inv ha)

/-- At the final pivot no reciprocal is needed. Continuity suffices even at zero. -/
def SqrtClosed : Prop :=
  ∀ {X a}, m.Cv X a → m.Cv (fun n ω => Real.sqrt (X n ω)) (Real.sqrt a)

lemma sqrt (h : m.Cv X a)
    (hp : m.SqrtClosed ∨ m.Pivot (fun n ω => Real.sqrt (X n ω)) (Real.sqrt a)) :
    m.Cv (fun n ω => Real.sqrt (X n ω)) (Real.sqrt a) := by
  rcases hp with hs | hp
  · exact hs h
  by_cases ha : a = 0
  · subst a
    rw [Real.sqrt_zero] at hp ⊢
    exact m.zero (hp.resolve_left (not_not.mpr rfl))
  exact m.comp₂ h h (fun x _ => Real.sqrt x) (differentiableAt_fst.sqrt ha)

/-- A Cholesky row uses only earlier pivots of its own class and its final square root. -/
theorem chol {M : ℕ} (mat : ℕ → Fin M) (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ)
    (hΓ : ∀ a b, m.Cv (fun n ω => Γ n ω a b) (Γs a b)) (k : ℕ)
    (hpiv : ∀ u < k, mat u = mat k →
      m.Pivot (fun n ω => cholRec mat (Γ n ω) u u) (cholRec mat Γs u u))
    (hlast : m.SqrtClosed ∨ m.Pivot (fun n ω => cholRec mat (Γ n ω) k k) (cholRec mat Γs k k)) :
    ∀ t, m.Cv (fun n ω => cholRec mat (Γ n ω) k t) (cholRec mat Γs k t) := by
  let R (f : (ℕ → ℕ → ℝ) → ℝ) := m.Cv (fun n ω => f (Γ n ω)) (f Γs)
  let L (a b : ℕ) (g : ℕ → ℕ → ℝ) := cholRec mat g a b
  let D (a b : ℕ) (g : ℕ → ℕ → ℝ) :=
    g a b - ∑ t : Fin b, if mat t = mat a then L b t g * L a t g else 0
  have residual (a b : ℕ) (hb : ∀ t < b, R (L b t)) (ha : ∀ t < b, R (L a t)) : R (D a b) := by
    let T (t : Fin b) (g : ℕ → ℕ → ℝ) := if mat t = mat a then L b t g * L a t g else 0
    have hT (t : Fin b) : R (T t) := by
      by_cases ht : mat t = mat a
      · simp only [R, T, ite_eq_left ht]
        exact m.mul (hb t t.isLt) (ha t t.isLt)
      · simp only [R, T, ite_eq_right ht]
        exact m.const 0
    exact m.sub (hΓ a b) (m.sum (Z := fun t n ω => T t (Γ n ω)) (z := fun t => T t Γs) hT)
  have rows : ∀ a ≤ k, mat a = mat k → ∀ b, R (L a b) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro ha hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    rcases lt_trichotomy b a with hba | rfl | hab
    · by_cases hm : mat b = mat a
      · have hb := hba.trans_le ha
        have hmb := hm.trans hma
        have prev := iha b hba hb.le hmb
        simp only [R, L, cholRec_lt_same mat _ hba hm, div_eq_mul_inv]
        exact m.mul (residual a b (fun t _ => prev t) ihb) (m.inv (prev b) (hpiv b hb hmb))
      · simp only [R, L, cholRec_lt_ne mat _ hba hm]
        exact m.const 0
    · have hp : m.SqrtClosed ∨ m.Pivot (fun n ω => L b b (Γ n ω)) (L b b Γs) := by
        rcases ha.eq_or_lt with rfl | h
        · exact hlast
        · exact Or.inr (hpiv b h hma)
      simp only [R, L, cholRec_diag mat _ b, pow_two] at hp ⊢
      exact m.sqrt (residual b b ihb ihb) hp
    · simp only [R, L, cholRec_gt mat _ hab]
      exact m.const 0
  exact rows k le_rfl rfl

end CvMode

section Laws

variable {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} {Ω : ι → Type*}
  [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- Entrywise tail bounds imply a norm tail bound at the same, possibly moving, threshold. -/
lemma RateClosed.norm_parGM (hI : RateClosed I) {k : ℕ} {θ : ∀ n, Ω n → Programs.GenX.ParG k} {θ₀ : Programs.GenX.ParG k}
    {d : ι → ℝ} (hd : ∀ n, 0 < d n)
    (h : ∀ s t q, I fun n => μ n {ω | d n ≤ |θ n ω s t q - θ₀ s t q|}) :
    I fun n => μ n {ω | d n ≤ ‖θ n ω - θ₀‖} := by
  let A (p : Fin k × Fin k × Fin 5) (n : ι) :=
    {ω | d n ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|}
  refine hI.subset (fun n ω hω => ?_) (hI.biUnion (μ := μ) (A := A) univ fun p _ => h p.1 p.2.1 p.2.2)
  by_contra hc
  apply not_lt_of_ge (show d n ≤ ‖θ n ω - θ₀‖ from hω)
  refine (pi_norm_lt_iff (hd n)).2 fun s => (pi_norm_lt_iff (hd n)).2 fun t =>
    (pi_norm_lt_iff (hd n)).2 fun q => ?_
  rw [Real.norm_eq_abs]
  exact lt_of_not_ge fun h => hc (Set.mem_iUnion.mpr ⟨(s, t, q), Set.mem_iUnion.mpr ⟨mem_univ _, h⟩⟩)

/-- Entrywise convergence controls the parameter norm. -/
lemma cvI_norm_parGM (hI : RateClosed I) {k : ℕ} {θ : ∀ n, Ω n → Programs.GenX.ParG k} {θ₀ : Programs.GenX.ParG k}
    (h : ∀ s t q, CvI I μ (fun n ω => θ n ω s t q) (θ₀ s t q)) :
    ∀ δ > 0, I fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖} :=
  fun δ hδ => hI.norm_parGM (μ := μ) (θ := θ) (θ₀ := θ₀) (d := fun _ => δ) (fun _ => hδ)
    fun s t q => h s t q δ hδ

def cvIMode (hI : RateClosed I) (μ : ∀ n, Measure (Ω n)) : CvMode Ω where
  Cv := CvI I μ
  Small A := I fun n => μ n (A n)
  const := CvI.const hI
  zero {X} hx := by
    intro ε hε
    refine hI.subset (μ := μ) (fun n ω hω => ?_) hx
    intro he
    change ε ≤ |X n ω - 0| at hω
    rw [he, sub_self, abs_zero] at hω
    exact hε.not_ge hω
  comp₂ hX hY f hf := CvI.comp₂ hI hX hY f hf.continuousAt

variable {M : ℕ} (mat : ℕ → Fin M)

/-- Earlier zero pivots must vanish empirically outside small events. -/
theorem cholRec_cvI_deg (hI : RateClosed I)
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvI I μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0 ∨
      I fun n => μ n {ω | cholRec mat (Γ n ω) u u ≠ 0}) :
    ∀ s, CvI I μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  (cvIMode hI μ).chol mat Γ Γs hΓ k hpiv (.inl (fun h => CvI.sqrt hI h))

theorem inv_pivot_cvI_deg (hI : RateClosed I) {P : ∀ n, Ω n → ℝ} {p : ℝ} (hP : CvI I μ P p)
    (h : p ≠ 0 ∨ I fun n => μ n {ω | P n ω ≠ 0}) :
    CvI I μ (fun n ω => (P n ω)⁻¹) p⁻¹ :=
  (cvIMode hI μ).inv hP h

end Laws

end TensorEngine.Rate

namespace TensorEngine.Programs

/-- **LLN with a random parameter.** If θ n E → θ₀ in probability (in norm) and F is LocPL at θ₀, then
    (1/n) Σ_i F(θ n E, E i) → E F(θ₀, ξ), ξ ~ N(0, I_K), the rows E i being iid N(0, I_K). -/
theorem lln_param {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocPL F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  Rate.lln_param_I Rate.rateIdeal_probRate hF θ hθ

variable {M : ℕ} (mat : ℕ → Fin M)

/-- **Continuity of `cholRec` in probability, zero pivots allowed.** If every Gram entry converges in probability,
    and every pivot of the same matrix before instruction k is either nonzero in the limit or zero with probability
    → 1 at finite n, then row k of the Cholesky coefficients converges in probability to the row of the limit. -/
theorem cholRec_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0 ∨
      Tendsto (fun n => μ n {ω | cholRec mat (Γ n ω) u u ≠ 0}) atTop (𝓝 0)) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  Rate.cholRec_cvI_deg mat Rate.rateClosed_probRate Γ Γs hΓ k hpiv

/-- Continuity of `cholRec` in probability: if every Gram entry converges in probability, and every pivot
    of the same matrix before instruction k is nonzero in the limit, then row k of the Cholesky coefficients
    converges in probability to the row of the limit. -/
theorem cholRec_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  cholRec_cvp_deg mat Γ Γs hΓ k fun u hu hm => Or.inl (hpiv u hu hm)

/-- The inverse pivot (the λ of a use whose matrix is used again) converges in probability when the pivot is
    nonzero in the limit or zero with probability → 1 (then both sides are 0⁻¹ = 0). -/
theorem inv_pivot_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {P : ∀ n, Ω n → ℝ} {p : ℝ} (hP : CvP μ P p)
    (h : p ≠ 0 ∨ Tendsto (fun n => μ n {ω | P n ω ≠ 0}) atTop (𝓝 0)) :
    CvP μ (fun n ω => (P n ω)⁻¹) p⁻¹ :=
  Rate.inv_pivot_cvI_deg Rate.rateClosed_probRate hP h

end TensorEngine.Programs
