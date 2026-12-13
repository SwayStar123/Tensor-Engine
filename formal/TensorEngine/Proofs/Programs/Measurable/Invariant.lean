/- Active-window deviations and restricted absolute continuity on resampled prefixes. -/
import TensorEngine.Proofs.Programs.Measurable.ACZero
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.Programs.Measurable.SmoothStar
import TensorEngine.Proofs.Programs.Rate.Defs

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {θ : ℕ → ℝ} (D : Design mat tr σ φ θ)

/-- The deviation event {|winAvg_(r_z(o)) f(g_i) − E_μ_k f| ≥ ε} of the resampled program's rows at z. -/
def devEvent (k : ℕ) (z : D.ι) (o : D.O) (f : (Fin k → ℝ) → ℝ) (ε : ℝ) : Set (Fin (D.N z) → Fin k → ℝ) :=
  {E | ε ≤ |winAvg (D.r z o) (fun i => f (GenX.resGen mat tr (D.X z) k E i)) - ∫ u, f u ∂(limLaw mat tr σ φ θ k)|}

/-- Fixed-test calibration of every prefix on the original resampling space. -/
def Design.polyRates : Prop :=
  ∀ k (f : (Fin k → ℝ) → ℝ), Measurable f → PolyBounded f → ∀ o : D.O, D.Adm o f → ∀ ε : ℝ, 0 < ε →
    Rate.FilterRate D.F D.m fun z => Limits.weightLaw (D.N z) k (devEvent D k z o f ε)

variable {D}

lemma measurableSet_devEvent {k : ℕ} (z : D.ι) (o : D.O) {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (ε : ℝ) :
    MeasurableSet (devEvent D k z o f ε) :=
  measurableSet_le measurable_const (continuous_abs.measurable.comp ((measurable_winAvg _ fun i =>
    hf.comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ (D.meas z) k))).sub_const _))

lemma lt_of_not_mem_devEvent {k : ℕ} {z : D.ι} {o : D.O} {f : (Fin k → ℝ) → ℝ} {ε : ℝ}
    {E : Fin (D.N z) → Fin k → ℝ} (h : E ∉ devEvent D k z o f ε) :
    |winAvg (D.r z o) (fun i => f (GenX.resGen mat tr (D.X z) k E i)) - ∫ u, f u ∂(limLaw mat tr σ φ θ k)| < ε :=
  not_le.1 h

lemma weightLaw_initCol_compl {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S)ᶜ = Limits.weightLaw n k Sᶜ := by
  rw [← Set.preimage_compl, ← Measure.map_apply (measurable_initCol n k) hS.compl, weightLaw_map_initCol]

lemma weightLaw_initCol_preimage {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S) = Limits.weightLaw n k S := by
  rw [← Measure.map_apply (measurable_initCol n k) hS, weightLaw_map_initCol]

variable (D) in
/-- Eventually along F, every κ_a with a < K is within η of 1. -/
lemma Design.eventually_κ (K : ℕ) {η : ℝ} (hη : 0 < η) : ∀ᶠ z in D.F, ∀ a ∈ range K, |D.κ z a - 1| < η :=
  (Filter.eventually_all_finset _).2 fun a _ =>
    ((D.gram a).eventually (Metric.ball_mem_nhds 1 hη)).mono fun z hz => by
      simpa [Design.κ, Design.oIn, Real.dist_eq] using hz

/-- The rows of the opposite-class inputs: weight ω_U on the window of the output of k, 0 below. -/
lemma xin_opp (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {t : ℕ} (ht : cls mat tr t = oppClass mat tr k)
    (i : Fin (D.N z)) : GenX.xin (D.X z) G t i =
      (if (i : ℕ) < D.r z (D.oOut k) then D.ω z (oppClass mat tr k) else 0) * inp σ φ k t (G i) := by
  rw [D.weighted, ← D.oIn_opp ht, Design.oIn, ht]

variable (D) in
/-- The regressors (Y, U) of instruction k read only the window of k's output. -/
lemma regVec_congr {k : ℕ} (ν : Measure (Fin k → ℝ)) {u v : Fin k → ℝ}
    (h : ∀ j : Fin k, D.oOut j = D.oOut k → u j = v j) : regVec mat tr σ φ ν u = regVec mat tr σ φ ν v := by
  unfold regVec
  congr 1
  funext i
  cases i with
  | inl j =>
    exact D.adm_eg k j u v fun l hl => h l (hl.trans (D.oOut_eq (mem_retained_iff.1 j.2).2.1))
  | inr t =>
    exact D.adm_inp k t u v fun l hl => h l (hl.trans (D.oIn_opp (mem_retained_iff.1 t.2).2.1))

/-- A test at k + 1 reading the window of k's output reads the prefix through that window. -/
lemma Design.Adm.snoc_congr {k : ℕ} {f : (Fin (k + 1) → ℝ) → ℝ} (hf : D.Adm (D.oOut k) f) {u v : Fin k → ℝ}
    (h : ∀ j : Fin k, D.oOut j = D.oOut k → u j = v j) (y : ℝ) :
    f (Fin.snoc (α := fun _ => ℝ) u y) = f (Fin.snoc (α := fun _ => ℝ) v y) :=
  hf _ _ fun j hj => by
    cases j using Fin.lastCases with
    | last => simp
    | cast l =>
      simp only [Fin.snoc_castSucc]
      exact h l (by simpa using hj)

lemma RestrictedAC.mono {Ω α ι : Type*} [MeasurableSpace Ω] [MeasurableSpace α] {P : Measure Ω} {ν : Measure α}
    {A A' : Set Ω} {u : ι → Ω → α} (hac : RestrictedAC P ν A u) (h : A' ⊆ A) : RestrictedAC P ν A' u :=
  fun B hB hν i => measure_mono_null (Set.inter_subset_inter_left _ h) (hac B hB hν i)

/-- **(5.2) at k + 1**: rows restrictedly absolutely continuous w.r.t. μ_k on Ω, R² integrable, and a measurable
    S ⊆ Ω of prefixes that are good (basis event with the population retained bases, s_n ≠ 0, leverages < 1)
    whenever q_* > 0: the rows at k + 1 are restrictedly absolutely continuous w.r.t. μ_(k+1) on S. -/
theorem restrictedAC_succ (hφ : ∀ a, Measurable (φ a)) {n k : ℕ} {X : GenX.InMap} {w : ℕ → ℕ → ℝ}
    (hX : GenX.Meas X) (hW : RowWeighted mat tr σ φ X n w) {Ω S : Set (Fin n → Fin k → ℝ)}
    (hS : MeasurableSet S) (hSΩ : S ⊆ Ω)
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ θ k) Ω
      fun i E => GenX.resGen mat tr X k E i)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2) (limLaw mat tr σ φ θ k))
    (hgood : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k) → ∀ f ∈ S, GoodPrefix mat tr X
      (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
      (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) f) :
    RestrictedAC (Limits.weightLaw n (k + 1)) (limLaw mat tr σ φ θ (k + 1)) (initCol ⁻¹' S)
      fun i E => GenX.resGen mat tr X (k + 1) E i := by
  have hq0 : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ θ k) := integral_nonneg fun _ => sq_nonneg _
  rcases hq0.eq_or_lt with hq | hq
  · exact (resGen_restricted_ac_zero hφ hW hac hint hq.symm).mono (Set.preimage_mono hSΩ)
  · exact resGen_restricted_ac_limLaw hX
      hφ hS (fun j hj => (mem_retained_iff.1 hj).imp_right And.left)
      (fun t ht => (mem_retained_iff.1 ht).imp_right And.left) (hgood hq) (hac.mono hSΩ) hq

end TensorEngine.Programs.Measurable
