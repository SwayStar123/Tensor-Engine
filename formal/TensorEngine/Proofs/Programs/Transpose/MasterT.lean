/- Part (II) with transposes and the master theorem for the class `FwdThenBwd` (one forward pass, then one
   backward pass): the resampled coordinates are G i = phiT k θ̂ (E i) (`resT_eq_phi`) with random scalar
   parameters θ̂ (â_t, b̂_t) that are continuous functions of empirical averages, so by induction θ̂ → θ* in
   probability (`thetaHat_cvp`; `NonDegenerateT` for the division in b̂) and the LLN with a random parameter
   gives the limit E ψ(phiT k θ* ξ) (`netsorT_master`). When every Ż coefficient b*_t vanishes the limit is the
   gradient-independence (GIA) prediction (`limit_gia`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Transpose.LocPL
import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The last column of an array. -/
def lastCol {n k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) : Fin n → ℝ := fun i => E i (Fin.last k)

/-- The parameters of the resampled program: θ̂_t = (â_t, b̂_t). -/
def thetaHat (n : ℕ) : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin k → ℝ × ℝ
  | 0 => fun _ a => Fin.elim0 a
  | k + 1 => fun E => Fin.snoc (α := fun _ => ℝ × ℝ) (thetaHat n k (initCol E))
      (aHat σ φ (resT mat tr σ φ n k (initCol E)),
        bHat mat tr σ φ (resT mat tr σ φ n k (initCol E)) (lastCol E))

/-- The resampled coordinates are the row map applied to the rows with the empirical parameters. -/
theorem resT_eq_phi {n : ℕ} : ∀ (k : ℕ) (E : Fin n → Fin k → ℝ) (i : Fin n),
    resT mat tr σ φ n k E i = phiT mat σ φ k (thetaHat mat tr σ φ n k E) (E i)
  | 0, _, _ => funext fun a => a.elim0
  | k + 1, E, i => by
      rw [resT_succ_eq]
      simp only [phiT, thetaHat, Fin.init_snoc, Fin.snoc_last]
      rw [resT_eq_phi k (initCol E) i]
      rfl

/-! ### The row map is LocPL -/

lemma LocPL.congr {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F G : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (h : ∀ θ e, F θ e = G θ e) (hF : LocPL F θ₀) : LocPL G θ₀ := by
  have : F = G := funext fun θ => funext fun e => h θ e
  rwa [← this]

lemma norm_init_le {k : ℕ} {β : Type*} [SeminormedAddCommGroup β] (x : Fin (k + 1) → β) :
    ‖(Fin.init x : Fin k → β)‖ ≤ ‖x‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => norm_le_pi_norm x _

lemma norm_init_sub_le {k : ℕ} {β : Type*} [SeminormedAddCommGroup β] (x y : Fin (k + 1) → β) :
    ‖(Fin.init x : Fin k → β) - Fin.init y‖ ≤ ‖x - y‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm (x - y) _

lemma param_lip_fst {k : ℕ} (t : Fin k) (θ θ' : Fin k → ℝ × ℝ) : |(θ t).1 - (θ' t).1| ≤ ‖θ - θ'‖ := by
  have h1 := norm_le_pi_norm (θ - θ') t
  have h2 := norm_fst_le ((θ - θ') t)
  simp only [Pi.sub_apply, Prod.fst_sub, Real.norm_eq_abs] at h1 h2
  linarith

lemma param_lip_snd {k : ℕ} (t : Fin k) (θ θ' : Fin k → ℝ × ℝ) : |(θ t).2 - (θ' t).2| ≤ ‖θ - θ'‖ := by
  have h1 := norm_le_pi_norm (θ - θ') t
  have h2 := norm_snd_le ((θ - θ') t)
  simp only [Pi.sub_apply, Prod.snd_sub, Real.norm_eq_abs] at h1 h2
  linarith

section LocPhi

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

/-- A pseudo-Lipschitz function of the row map's coordinates is LocPL (in parameter and row). -/
lemma locPL_comp_phiT {k : ℕ} (θ₀ : Fin k → ℝ × ℝ)
    (hcoord : ∀ a : Fin k, LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀)
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    LocPL (fun θ e => ψ (phiT mat σ φ k θ e)) θ₀ :=
  LocPL.comp_pl hψ hcoord

lemma locPL_partIn_phiT {k : ℕ} (θ₀ : Fin k → ℝ × ℝ)
    (hcoord : ∀ a : Fin k, LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀) :
    LocPL (fun θ e => partIn mat σ φ k (phiT mat σ φ k θ e)) θ₀ := by
  unfold partIn
  refine LocPL.finset_sum (F := fun (s : Fin k) θ e => if mat s = mat k then
    inp σ φ k s (phiT mat σ φ k θ e) else 0) _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    obtain ⟨L, p, hL⟩ := pseudoLipschitz_inp (σ := σ) hφ k s
    exact locPL_comp_phiT mat σ φ hφ θ₀ hcoord hL
  · simp only [h, ite_false]
    exact LocPL.const 0

omit hφ in
lemma locPL_partOut_phiT {k : ℕ} (θ₀ : Fin k → ℝ × ℝ)
    (hcoord : ∀ a : Fin k, LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀) :
    LocPL (fun θ e => partOut mat k (phiT mat σ φ k θ e)) θ₀ := by
  unfold partOut
  refine LocPL.finset_sum (F := fun (s : Fin k) θ e => if mat s = mat k then phiT mat σ φ k θ e s else 0)
    _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact hcoord s
  · simp only [h, ite_false]
    exact LocPL.const 0

omit hφ in
lemma locPL_init {k : ℕ} {F : (Fin k → ℝ × ℝ) → (Fin k → ℝ) → ℝ} {θ₀ : Fin (k + 1) → ℝ × ℝ}
    (hF : LocPL F (fun i => θ₀ (Fin.castSucc i))) :
    LocPL (fun (θ : Fin (k + 1) → ℝ × ℝ) (e : Fin (k + 1) → ℝ) =>
      F (fun i => θ (Fin.castSucc i)) (fun i => e (Fin.castSucc i))) θ₀ :=
  hF.comp_lip (g := fun (θ : Fin (k + 1) → ℝ × ℝ) i => θ (Fin.castSucc i))
    (r := fun (e : Fin (k + 1) → ℝ) i => e (Fin.castSucc i)) rfl
    (fun x y => norm_init_sub_le x y) (fun x y => norm_init_sub_le x y) (fun x => norm_init_le x)

/-- Every coordinate of the row map is LocPL at every parameter. -/
theorem locPL_phiT : ∀ (k : ℕ) (θ₀ : Fin k → ℝ × ℝ) (a : Fin k),
    LocPL (fun θ e => phiT mat σ φ k θ e a) θ₀
  | 0, _, a => a.elim0
  | k + 1, θ₀, a => by
      have hrec := locPL_phiT k (fun i => θ₀ (Fin.castSucc i))
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · have h1 : LocPL (K := k + 1) (fun (θ : Fin (k + 1) → ℝ × ℝ) _ => (θ (Fin.last k)).2) θ₀ :=
          LocPL.param (param_lip_snd _)
        have h3 : LocPL (K := k + 1) (fun (θ : Fin (k + 1) → ℝ × ℝ) _ => (θ (Fin.last k)).1) θ₀ :=
          LocPL.param (param_lip_fst _)
        have h2 := locPL_init (locPL_partIn_phiT mat σ φ hφ _ hrec)
        have h4 : LocPL (Θ := Fin (k + 1) → ℝ × ℝ) (fun _ (e : Fin (k + 1) → ℝ) => e (Fin.last k)) θ₀ :=
          LocPL.of_pl (pseudoLipschitz_coord _)
        refine LocPL.congr ?_ ((h1.mul h2).add (h3.mul h4))
        intro θ e
        simp only [phiT, Fin.snoc_last]
        rfl
      · refine LocPL.congr ?_ (locPL_init (hrec a'))
        intro θ e
        simp only [phiT, Fin.snoc_castSucc]
        rfl

end LocPhi

/-! ### Convergence of the parameters -/

lemma cvp_norm_of_coord {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {k : ℕ}
    {θ : ∀ n, Ω n → Fin k → ℝ × ℝ} {θ₀ : Fin k → ℝ × ℝ}
    (h1 : ∀ t, CvP μ (fun n ω => (θ n ω t).1) (θ₀ t).1) (h2 : ∀ t, CvP μ (fun n ω => (θ n ω t).2) (θ₀ t).2) :
    ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖}) atTop (𝓝 0) := by
  intro δ hδ
  have hsub : ∀ n, {ω | δ ≤ ‖θ n ω - θ₀‖}
      ⊆ ⋃ t, ({ω | δ ≤ |(θ n ω t).1 - (θ₀ t).1|} ∪ {ω | δ ≤ |(θ n ω t).2 - (θ₀ t).2|}) := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_union, Set.mem_setOf_eq, not_exists, not_or, not_le] at hc
    have : ‖θ n ω - θ₀‖ < δ := by
      refine (pi_norm_lt_iff hδ).2 fun t => ?_
      rw [Prod.norm_def]
      simp only [Pi.sub_apply, Prod.fst_sub, Prod.snd_sub, Real.norm_eq_abs]
      exact max_lt (hc t).1 (hc t).2
    exact absurd hω (not_le.mpr this)
  have hsum : Tendsto (fun n => ∑ t, (μ n {ω | δ ≤ |(θ n ω t).1 - (θ₀ t).1|}
      + μ n {ω | δ ≤ |(θ n ω t).2 - (θ₀ t).2|})) atTop (𝓝 0) := by
    have := tendsto_finset_sum (Finset.univ : Finset (Fin k)) fun t _ => (h1 t δ hδ).add (h2 t δ hδ)
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun n => zero_le) (fun n => ?_)
  refine (measure_mono (hsub n)).trans ((measure_iUnion_fintype_le _ _).trans
    (sum_le_sum fun t _ => measure_union_le _ _))

/-- E[f(ξ_{<k}) ξ_k] = 0 under N(0, I_(k+1)). -/
lemma integral_init_mul_last {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Continuous f) :
    ∫ ξ, f (Fin.init ξ) * ξ (Fin.last k) ∂(stdPi (k + 1)) = 0 := by
  rw [← (measurePreserving_snocRow k).map_eq]
  have hc : Continuous fun ξ : Fin (k + 1) → ℝ => f (Fin.init ξ) * ξ (Fin.last k) :=
    (hf.comp (continuous_pi fun i => continuous_apply _)).mul (continuous_apply _)
  rw [integral_map (measurePreserving_snocRow k).measurable.aemeasurable hc.aestronglyMeasurable]
  simp only [Fin.init_snoc, Fin.snoc_last]
  rw [integral_prod_mul (f := f) (g := fun z : ℝ => z)]
  simp

section Cvp

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

set_option maxHeartbeats 1000000 in
/-- **Convergence of the parameters.** Under `NonDegenerateT … K`, every parameter of the resampled program up
    to stage K converges in probability to the limit parameter. -/
theorem thetaHat_cvp {K : ℕ} (hND : NonDegenerateT mat tr σ φ K) :
    ∀ k, k ≤ K → ∀ t : Fin k,
      CvP (fun n => Limits.weightLaw n k) (fun n E => (thetaHat mat tr σ φ n k E t).1) (thetaStar mat tr σ φ k t).1 ∧
      CvP (fun n => Limits.weightLaw n k) (fun n E => (thetaHat mat tr σ φ n k E t).2) (thetaStar mat tr σ φ k t).2
  | 0, _, t => t.elim0
  | k + 1, hk, t => by
      have ih := thetaHat_cvp hND k (Nat.le_of_succ_le hk)
      have hcont : ∀ m, Continuous (φ m) := fun m => by
        obtain ⟨L', p', h'⟩ := hφ m
        exact h'.continuous
      -- transport from stage k to stage k + 1 along `initCol`
      have tr' : ∀ {X : ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ},
          CvP (fun n => Limits.weightLaw n k) X c →
          CvP (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) c := fun h =>
        CvP.transport (μ' := fun n => Limits.weightLaw n (k + 1)) (f := fun n => initCol)
          (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) h
      have hθk := cvp_norm_of_coord (fun t => (ih t).1) (fun t => (ih t).2)
      have hθk1 := cvp_norm_of_coord (θ := fun n E => thetaHat mat tr σ φ n k (initCol E))
        (fun t => tr' (X := fun n E' => (thetaHat mat tr σ φ n k E' t).1) (ih t).1)
        (fun t => tr' (X := fun n E' => (thetaHat mat tr σ φ n k E' t).2) (ih t).2)
      set θs := thetaStar mat tr σ φ k
      have hcoord := locPL_phiT mat σ φ hφ k θs
      -- the averages at stage k
      have avg_k : ∀ {F : (Fin k → ℝ) → ℝ}, LocPL (fun θ e => F (phiT mat σ φ k θ e)) θs →
          CvP (fun n => Limits.weightLaw n (k + 1))
            (fun n E => (∑ i, F (resT mat tr σ φ n k (initCol E) i)) / n)
            (∫ ξ, F (phiT mat σ φ k θs ξ) ∂(stdPi k)) := by
        intro F hF
        have h := lln_param hF (fun n E => thetaHat mat tr σ φ n k E) hθk
        have h2 : CvP (fun n => Limits.weightLaw n k) (fun n E' => (∑ i, F (resT mat tr σ φ n k E' i)) / n)
            (∫ ξ, F (phiT mat σ φ k θs ξ) ∂(stdPi k)) := by
          refine CvP.congr (fun n E' => ?_) h
          simp only [resT_eq_phi]
        exact tr' (X := fun n E' => (∑ i, F (resT mat tr σ φ n k E' i)) / n) h2
      obtain ⟨Lx, px, hx⟩ := pseudoLipschitz_inp (σ := σ) hφ k k
      have hin := locPL_partIn_phiT mat σ φ hφ θs hcoord
      have hout := locPL_partOut_phiT mat σ φ θs hcoord
      have hxx := locPL_comp_phiT mat σ φ hφ θs hcoord hx
      have ha : CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => aHat σ φ (resT mat tr σ φ n k (initCol E)))
          (Real.sqrt (∫ ξ, inp σ φ k k (phiT mat σ φ k θs ξ) ^ 2 ∂(stdPi k))) :=
        CvP.congr (fun n E => rfl) (avg_k (F := fun u => inp σ φ k k u ^ 2) (locPL_comp_phiT mat σ φ hφ θs hcoord hx.sq)).sqrt
      refine Fin.lastCases ?_ (fun t' => ?_) t
      · simp only [thetaHat, thetaStar, Fin.snoc_last]
        refine ⟨ha, ?_⟩
        cases htk : tr k
        · simp only [bHat, htk, Bool.false_eq_true, if_false]
          exact CvP.const 0
        · simp only [bHat, htk, if_true]
          by_cases hp : ∃ s < k, mat s = mat k
          · have hN1 := avg_k (F := fun u => partOut mat k u * inp σ φ k k u) (hout.mul hxx)
            have hD := avg_k (F := fun u => partIn mat σ φ k u ^ 2)
              (LocPL.congr (fun θ e => (sq _).symm) (hin.mul hin))
            have hDne := hND k (Nat.lt_of_succ_le hk) htk hp
            have hF2 : LocPL (fun (θ : Fin k → ℝ × ℝ) (e : Fin (k + 1) → ℝ) =>
                partIn mat σ φ k (phiT mat σ φ k θ (Fin.init e)) * e (Fin.last k)) θs :=
              (hin.comp_lip (g := id) (r := Fin.init) rfl (fun a b => le_rfl) (fun a b => norm_init_sub_le a b)
                (fun a => norm_init_le a)).mul (LocPL.of_pl (pseudoLipschitz_coord _))
            have hcf : Continuous fun u => partIn mat σ φ k (phiT mat σ φ k θs u) := by
              obtain ⟨L0, p0, h0⟩ := hin
              have hpl : PseudoLipschitz (fun u => partIn mat σ φ k (phiT mat σ φ k θs u)) L0 p0 := by
                intro e e'
                have := h0 θs θs e e' (by simp) (by simp)
                simpa using this
              exact hpl.continuous
            have hN2 := lln_param hF2 (fun n E => thetaHat mat tr σ φ n k (initCol E)) hθk1
            rw [integral_init_mul_last hcf] at hN2
            have hb := (hN1.sub (ha.mul hN2)).div hD hDne
            rw [mul_zero, sub_zero] at hb
            refine CvP.congr (fun n E => ?_) hb
            simp only [resT_eq_phi, lastCol, initCol]
          · push_neg at hp
            have h0 : ∀ u : Fin k → ℝ, partIn mat σ φ k u = 0 := fun u => sum_no_partner mat hp _
            have h0' : ∀ u : Fin k → ℝ, partOut mat k u = 0 := fun u => sum_no_partner mat hp _
            simp only [h0, h0', zero_mul, sum_const_zero, zero_div, mul_zero, sub_zero, div_zero,
              integral_zero]
            exact CvP.const 0
      · simp only [thetaHat, thetaStar, Fin.snoc_castSucc]
        exact ⟨tr' (X := fun n E' => (thetaHat mat tr σ φ n k E' t').1) (ih t').1,
          tr' (X := fun n E' => (thetaHat mat tr σ φ n k E' t').2) (ih t').2⟩

end Cvp

/-! ### The master theorem with transposes -/

/-- **Master theorem for NETSOR⊤ programs with one forward and one backward use per matrix** (class
    `FwdThenBwd`): M square n × n matrices with iid N(0, 1) entries; instruction k computes
    `Ops.linear (σ k/√n) W x^k` or `Ops.linearT (σ k/√n) W x^k` (= (σ k/√n) Wᵀ x^k) with x^k_j = φ k (g^0_j, ...,
    g^(k-1)_j); every φ k pseudo-Lipschitz; `NonDegenerateT … k`. Then for every pseudo-Lipschitz ψ,
    (1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) → E ψ(phiT k θ* ξ), ξ ~ N(0, I_k), in probability, where the limit is
    Z_t = b*_t x̃^s(Z) + a*_t ξ_t (b*_t x̃^s(Z) is Yang's Ż term of a transposed use whose matrix was used forward
    at s; b*_t = 0 otherwise). -/
theorem netsorT_master (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k : ℕ)
    (hFB : FwdThenBwd mat tr k) (hND : NonDegenerateT mat tr σ φ k) :
    ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n k Ws i)) / n
          - ∫ ξ, ψ (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have hmeas : ∀ m, Measurable (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous.measurable
  have hθ := thetaHat_cvp mat tr σ φ hφ hND k le_rfl
  have hnorm := cvp_norm_of_coord (fun t => (hθ t).1) (fun t => (hθ t).2)
  have hlln := lln_param (locPL_comp_phiT mat σ φ hφ _ (locPL_phiT mat σ φ hφ k _) hψ)
    (fun n E => thetaHat mat tr σ φ n k E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, ψ (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k)
  have hS : MeasurableSet {G : Fin n → Fin k → ℝ | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => ψ (G i))
      _ fun i _ => hψ.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n k Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsT mat tr σ φ n k) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsT hmeas k) hS).symm
  beta_reduce
  rw [h1, resampleT_law (σ := σ) hmeas k hFB,
    Measure.map_apply (measurable_resT (mat := mat) (tr := tr) (σ := σ) hmeas k) hS]
  simp only [Set.preimage_setOf_eq, resT_eq_phi]

/-- With all Ż coefficients zero, the row map is diagonal: Z_t = a_t ξ_t. -/
lemma phiT_of_b_zero : ∀ (k : ℕ) (θ : Fin k → ℝ × ℝ) (e : Fin k → ℝ), (∀ t, (θ t).2 = 0) →
    phiT mat σ φ k θ e = fun t => (θ t).1 * e t
  | 0, _, _, _ => funext fun t => t.elim0
  | k + 1, θ, e, h => by
      have ih := phiT_of_b_zero k (Fin.init θ) (Fin.init e) (fun t => h t.castSucc)
      funext t
      refine Fin.lastCases ?_ (fun t' => ?_) t
      · simp only [phiT, Fin.snoc_last, h (Fin.last k), zero_mul, zero_add]
      · simp only [phiT, Fin.snoc_castSucc, ih]
        rfl

/-- **Gradient independence (GIA) as a corollary.** If every Ż coefficient of the limit vanishes
    (b*_t = E[Z_s x̃^t(Z)] / E[x̃^s(Z)²] = 0 for every transposed use t of a matrix used forward at s), the
    limit is the gradient-independence prediction: independent Gaussians Z_t = a*_t ξ_t with
    a*_t = √(E x̃^t(Z)²), as if every use (forward or transposed) drew a fresh matrix. -/
theorem limit_gia (k : ℕ) (h : ∀ t : Fin k, (thetaStar mat tr σ φ k t).2 = 0) (ψ : (Fin k → ℝ) → ℝ) :
    ∫ ξ, ψ (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k)
      = ∫ ξ, ψ (fun t => (thetaStar mat tr σ φ k t).1 * ξ t) ∂(stdPi k) := by
  simp_rw [phiT_of_b_zero mat σ φ k _ _ h]

/-- Non-vacuity of `FwdThenBwd`: backprop through a 2-layer MLP (g0 = W0 x, g1 = W1 φ(g0), g2 = W1ᵀ (·),
    g3 = W0ᵀ (·)) followed by K instructions on fresh matrices is in the class at horizon K + 4. -/
theorem fwdThenBwd_example (K : ℕ) :
    FwdThenBwd (fun k => if k = 0 ∨ k = 3 then (0 : Fin (K + 4)) else if k = 1 ∨ k = 2 then 1
      else ⟨k % (K + 4), Nat.mod_lt _ (by omega)⟩) (fun k => decide (k = 2 ∨ k = 3)) (K + 4) := by
  intro s k hs hk hm
  by_cases hk3 : k ≤ 3
  · interval_cases k <;> interval_cases s <;> simp_all
  · have h1 : ¬ (k = 0 ∨ k = 3) := by omega
    have h2 : ¬ (k = 1 ∨ k = 2) := by omega
    simp only [h1, h2, if_false] at hm
    have hkm : k % (K + 4) = k := Nat.mod_eq_of_lt hk
    have hsm : s % (K + 4) = s := Nat.mod_eq_of_lt (hs.trans hk)
    split_ifs at hm with h3 h4 <;> simp only [Fin.ext_iff, Fin.val_zero, Fin.val_one, hkm, hsm] at hm <;> omega

end TensorEngine.Programs
