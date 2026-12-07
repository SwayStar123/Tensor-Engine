/- Continuity of the feedback limit in the ratios, with no rank hypothesis: the frozen limit is jointly continuous in
   (α, ρ) (`Spec.realLimit_pl_stability` with the frozen nonlinearities), so the limit scalars `Spec.alpha` and the
   class-row limit `Spec.classRowLimit` are continuous at every positive ρ, and invariant under scaling ρ. The
   correction coefficients themselves can jump where a reverse Gram matrix changes rank; the law does not. -/
import TensorEngine.Proofs.ProgramsModes.Models
import TensorEngine.Proofs.VardimPL.LawStability
import TensorEngine.Proofs.VardimPL.Transfer

open Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- E f(α, Z_ρ) for the class-c row of the program frozen at its limit scalars α = `S.alpha ρ`. -/
def Spec.classRowLimit (T : ℕ) (ρ : C → ℝ) (c : C) (f : (Fin (T + T) → ℝ) → ℝ) : ℝ :=
  (S.freeze (S.alpha ρ)).realLimit ρ c fun u : Fin T → ℝ => f (Fin.append (fun b : Fin T => S.alpha ρ b) u)

/-- The class-row limit is the expectation of the class-row model at ρ, whatever the schedule. -/
theorem classRowModel_expectation (T : ℕ) (c : C) (ρ : C → ℝ) (n : ℕ → C → ℕ)
    (f : (Fin (T + T) → ℝ) → ℝ) :
    (ProgramsModes.classRowModel S T c ρ n).expectation f = S.classRowLimit T ρ c f := rfl

variable {S} {T : ℕ} {L : ℝ} {p : ℕ}

omit [DecidableEq C] in
/-- A larger constant keeps the assumptions. -/
theorem PLProgram.mono_const {L' : ℝ} (P : PLProgram S T L p) (h : L ≤ L') : PLProgram S T L' p :=
  ⟨P.L_nonneg.trans h, P.momentFree, fun k hk => (P.pl k hk).mono (by rwa [abs_of_nonneg P.L_nonneg]) le_rfl⟩

/-- The frozen limit is jointly continuous in the frozen scalars `α_t`, `t < T`, and the positive ratios; the test
    `g(α, ·)` may read the scalars too. No rank hypothesis. -/
theorem FeedbackPLProgram.freeze_realLimit_tendsto (P : FeedbackPLProgram S T L p)
    {g : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} {Lg : ℝ} {pg : ℕ}
    (hg : Limits.PseudoLipschitz (fun v : Fin (T + T) → ℝ =>
      g (fun b => v (Fin.castAdd T b)) (fun j => v (Fin.natAdd T j))) Lg pg)
    {αs : ℕ → ℕ → ℝ} {α : ℕ → ℝ} (hα : ∀ t < T, Tendsto (fun j => αs j t) atTop (𝓝 (α t)))
    {ρs : ℕ → C → ℝ} {ρ : C → ℝ} (hρs : ∀ j c, 0 < ρs j c) (hρ : ∀ c, 0 < ρ c)
    (hlim : Tendsto ρs atTop (𝓝 ρ)) (c : C) :
    Tendsto (fun j => (S.freeze (αs j)).realLimit (ρs j) c (g fun b : Fin T => αs j b)) atTop
      (𝓝 ((S.freeze α).realLimit ρ c (g fun b : Fin T => α b))) := by
  -- A common bound A on the frozen scalars gives common pseudo-Lipschitz constants.
  choose a ha0 ha ha₀ using fun t : Fin T => exists_abs_le_of_tendsto (hα t t.isLt)
  let A := ∑ t, a t
  have hsum (β : ℕ → ℝ) (hβ : ∀ t : Fin T, |β t| ≤ a t) : ∑ b ∈ range T, |β b| ≤ A := by
    rw [← Fin.sum_univ_eq_sum_range (fun b => |β b|) T]
    exact sum_le_sum fun t _ => hβ t
  have hfreeze (β : ℕ → ℝ) (hβ : ∀ t : Fin T, |β t| ≤ a t) :
      PLProgram (S.freeze β) T (L * (1 + 2 * A) ^ p) p :=
    (P.freeze_pl β).mono_const (by
      unfold freezeConst
      have := P.L_nonneg
      gcongr
      exact hsum β hβ)
  have hgabs : Limits.PseudoLipschitz (fun v : Fin (T + T) → ℝ =>
      g (fun b => v (Fin.castAdd T b)) (fun j => v (Fin.natAdd T j))) |Lg| pg := hg.abs_const
  have htest (β : ℕ → ℝ) (hβ : ∀ t : Fin T, |β t| ≤ a t) :
      Limits.PseudoLipschitz (g fun b : Fin T => β b) (|Lg| * (1 + 2 * A) ^ pg) pg := by
    refine (pseudoLipschitz_freeze hgabs (abs_nonneg Lg) fun b : Fin T => β b).mono ?_ le_rfl
    rw [abs_of_nonneg (by positivity)]
    gcongr
    exact (Fin.sum_univ_eq_sum_range (fun b => |β b|) T).trans_le (hsum β hβ)
  -- The scalar tuples read by instruction k < T, and by the test, converge.
  have htup (k : ℕ) (hk : k ≤ T) : Tendsto (fun j => fun t : Fin k => αs j t) atTop (𝓝 fun t : Fin k => α t) :=
    tendsto_pi_nhds.2 fun t => hα t (t.isLt.trans_le hk)
  have hgc : Continuous fun x : (Fin T → ℝ) × (Fin T → ℝ) => g x.1 x.2 :=
    (hg.continuous.comp (Fin.continuous_append _ _)).congr fun x => by
      simp only [Function.comp, Fin.append_left, Fin.append_right]
  exact Spec.realLimit_pl_stability (S.freeze α) (fun j => (S.freeze (αs j)).φ) (hfreeze α fun t => ha₀ t)
    (fun j => hfreeze (αs j) fun t => ha t j)
    (fun k hk u => ((P.continuous_input hk).tendsto _).comp ((htup k hk.le).prodMk_nhds tendsto_const_nhds))
    (fun j => g fun b : Fin T => αs j b) (g fun b : Fin T => α b) (fun j => htest (αs j) fun t => ha t j)
    (fun x => (hgc.tendsto _).comp ((htup T le_rfl).prodMk_nhds tendsto_const_nhds)) hρs hρ hlim c

/-- The limit scalars converge along every positive sequence of ratios, by strong induction over the moments. -/
theorem FeedbackPLProgram.alpha_tendsto (P : FeedbackPLProgram S T L p) {ρs : ℕ → C → ℝ} {ρ : C → ℝ}
    (hρs : ∀ j c, 0 < ρs j c) (hρ : ∀ c, 0 < ρ c) (hlim : Tendsto ρs atTop (𝓝 ρ)) :
    ∀ b < T, Tendsto (fun j => S.alpha (ρs j) b) atTop (𝓝 (S.alpha ρ b)) := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb
    let β (r : C → ℝ) (t : ℕ) := if t < b then S.alpha r t else 0
    have heq (r : C → ℝ) : S.alpha r b = (S.freeze (β r)).realLimit r (S.momentClass b)
        (S.ψ b fun t : Fin b => β r t) := by
      rw [Spec.alpha.eq_1]
      congr 2
      funext t
      exact (ite_eq_left t.isLt).symm
    simp only [heq]
    refine (P.mono hb.le).freeze_realLimit_tendsto (P.moment_pl b hb) (fun t ht => ?_) hρs hρ hlim _
    simpa only [β, ite_eq_left ht] using ih t ht (ht.trans hb)

/-- `ρ ↦ α_b(ρ)` is continuous at every positive ρ₀, even where a regression rank of the recursion changes. -/
theorem FeedbackPLProgram.alpha_continuousAt [Fintype C] (P : FeedbackPLProgram S T L p) {ρ₀ : C → ℝ}
    (hρ₀ : ∀ c, 0 < ρ₀ c) {b : ℕ} (hb : b < T) : ContinuousAt (fun ρ => S.alpha ρ b) ρ₀ :=
  continuousAt_of_pos_seq hρ₀ fun _ hρs hu => P.alpha_tendsto hρs hρ₀ hu b hb

/-- `ρ ↦ E f(α(ρ), Z_ρ)` is continuous at every positive ρ₀ for a jointly pseudo-Lipschitz test, rank-free. -/
theorem FeedbackPLProgram.classRowLimit_continuousAt [Fintype C] (P : FeedbackPLProgram S T L p)
    {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf) (c : C)
    {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) : ContinuousAt (fun ρ => S.classRowLimit T ρ c f) ρ₀ :=
  continuousAt_of_pos_seq hρ₀ fun _ hρs hu => P.freeze_realLimit_tendsto (g := fun μ u => f (Fin.append μ u))
    (by simpa only [Fin.append_castAdd_natAdd] using hf) (fun t ht => P.alpha_tendsto hρs hρ₀ hu t ht)
    hρs hρ₀ hu c

variable (S)

/-- Only the ratios of ρ enter the limit scalars. -/
theorem Spec.alpha_smul {κ : ℝ} (hκ : κ ≠ 0) (ρ : C → ℝ) (b : ℕ) :
    S.alpha (fun c => κ * ρ c) b = S.alpha ρ b := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    rw [Spec.alpha.eq_1, Spec.alpha.eq_1 S ρ b, Spec.realLimit_smul _ ρ hκ]
    have hβ : (fun t => if t < b then S.alpha (fun c => κ * ρ c) t else 0) =
        fun t => if t < b then S.alpha ρ t else 0 := funext fun t => by
      split_ifs with ht
      · exact ih t ht
      · rfl
    have hμ : (fun t : Fin b => S.alpha (fun c => κ * ρ c) t) = fun t : Fin b => S.alpha ρ t :=
      funext fun t => ih t t.isLt
    rw [hβ, hμ]

/-- Only the ratios of ρ enter the class-row limit. -/
theorem Spec.classRowLimit_smul {κ : ℝ} (hκ : κ ≠ 0) (ρ : C → ℝ) (c : C)
    (f : (Fin (T + T) → ℝ) → ℝ) :
    S.classRowLimit T (fun c => κ * ρ c) c f = S.classRowLimit T ρ c f := by
  unfold Spec.classRowLimit
  rw [funext (S.alpha_smul hκ ρ), Spec.realLimit_smul _ ρ hκ]

#print axioms FeedbackPLProgram.freeze_realLimit_tendsto
#print axioms FeedbackPLProgram.alpha_continuousAt
#print axioms FeedbackPLProgram.classRowLimit_continuousAt
#print axioms Spec.alpha_smul
#print axioms Spec.classRowLimit_smul
#print axioms classRowModel_expectation

end TensorEngine.VardimReal
