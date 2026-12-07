/- P76 Theorems A and B (gap G5a) at every polynomial rate n⁻ˢ (P76 states s = 2): the master theorem for Borel
   polynomially bounded nonlinearities and tests with any reuse of each matrix in either orientation (NETSOR⊤,
   `netsor_measurable_master_rate`), and for Borel controlled nonlinearities and tests with one orientation per matrix
   (NETSOR, `netsor_controlled_master_rate`).

   The executed program is the row-wise GenX program (`gvarsT_eq_rowX`), whose law at every width is that of the
   resampled program on the iid array (`GenX.resampleGen_law`); the invariant at every prefix length for the test
   class on the square design (`prefixInvariant_all` with `polyClass` or `ctrlClass`, `squareDesign`) gives the rate
   there (`rate_of_prefixInvariant`). -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.Measurable.CtrlClass
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.Programs.Measurable.RateSucc
import TensorEngine.Proofs.Programs.Rate.Fast

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The executed program is the row-wise GenX program. -/
lemma gvarsT_eq_rowX (n k : ℕ) : gvarsT mat tr σ φ n k = GenX.gvarsT mat tr (rowX σ φ) n k :=
  gvarsT_eq_genX mat tr σ φ n k

variable {mat tr σ φ}

/-- **The rate from the invariant**: the invariant at K for a class T gives the rate n⁻ˢ for every s and every Borel
    test in T of the executed program's G-vars. -/
theorem rate_of_prefixInvariant (hφm : ∀ a, Measurable (φ a)) {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {K : ℕ}
    (hI : PrefixInvariant (squareDesign (mat := mat) (tr := tr) (σ := σ) hφm) T K) {ψ : (Fin K → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : T K ψ) {ε : ℝ} (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|} := fun s => by
  obtain ⟨C, hC, h⟩ := hI.rate ψ hψm hψ () (fun u v h => congrArg ψ (funext fun j => h j rfl)) ε hε s
  refine ⟨C, hC, fun n hn => le_of_eq_of_le ?_ (Filter.eventually_top.1 h ⟨n, hn⟩)⟩
  show matsLaw M n _ = Limits.weightLaw n K (devEvent (squareDesign hφm) K ⟨n, hn⟩ () ψ ε)
  set B : Set (Fin n → Fin K → ℝ) := {G | ε ≤ |(n : ℝ)⁻¹ * ∑ i, ψ (G i) - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|}
  have hB : MeasurableSet B := measurableSet_le measurable_const (continuous_abs.measurable.comp
    ((measurable_const.mul (Finset.measurable_sum _ fun i _ => hψm.comp (measurable_pi_apply i))).sub_const _))
  have e : {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|}
      = gvarsT mat tr σ φ n K ⁻¹' B := by
    ext Ws
    simp only [B, Set.mem_preimage, Set.mem_ofPred_eq, div_eq_inv_mul]
  rw [e, ← Measure.map_apply (measurable_gvarsT hφm K) hB, gvarsT_eq_rowX,
    GenX.resampleGen_law mat tr (rowX σ φ) (meas_rowX hφm) K,
    Measure.map_apply (GenX.measurable_resGen mat tr _ (meas_rowX hφm) K) hB]
  simp only [devEvent, B, squareDesign, winAvg_self, Set.preimage_ofPred_eq]

/-- **P76 Theorem A**: for Borel polynomially bounded nonlinearities, any transposes and a Borel polynomially bounded
    test ψ, P(|(1/n)Σ_i ψ(g_i) − E_μ_K ψ| ≥ ε) = O(n⁻ˢ) for every s. -/
theorem netsor_measurable_master_rate (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) {K : ℕ}
    {ψ : (Fin K → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|} :=
  rate_of_prefixInvariant hφm (prefixInvariant_all _ hφm (polyClass hφm hφ) K) hψm hψ hε

/-- **P76 Theorem B**: for Borel controlled nonlinearities, each matrix used in one orientation, and a Borel controlled
    test ψ of the G-vars, P(|(1/n)Σ_i ψ(g_i) − E_μ_K ψ| ≥ ε) = O(n⁻ˢ) for every s. -/
theorem netsor_controlled_master_rate (h1 : OneOrientation mat tr) (hφm : ∀ a, Measurable (φ a))
    (hφ : ∀ a, Controlled (φ a)) {K : ℕ} {ψ : (Fin K → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : Controlled ψ) {ε : ℝ}
    (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|} :=
  rate_of_prefixInvariant hφm (prefixInvariant_all _ hφm (ctrlClass h1 hφm hφ) K) hψm hψ hε

end TensorEngine.Programs.Measurable
