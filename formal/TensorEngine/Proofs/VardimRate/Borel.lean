/- TP1's VarDim master theorem for forward programs with Borel nonlinearities, at rate (min n)⁻ˢ for every s (gaps G5a, G9;
   target (a) of the non-PL VarDim problem).

   For a forward moment-free program whose gates σ_k φ_k are Borel and polynomially bounded (class 𝒫) or controlled
   (class 𝒞, |f(u)| ≤ A e^{B‖u‖^β}, β < 2), and a Borel test ψ of the same class, P(|(1/n_c) Σ_i ψ(Z_i) − ℓ| ≥ ε)
   ≤ K (min n)⁻ˢ on every positive profile n, with ℓ = E ψ(Z_c), Z ~ N(0, Σ) the ratio-free Gaussian limit of TP1
   [L:3771] (`forward_rate_of_class`, instantiated by `vardim_borel_forward_rate` and
   `vardim_controlled_forward_rate`); order s uses moments of order 4s + 4. Proof: the design of
   `borel_class_rate` with P76 Theorems A/B's test classes (masked gates and tests stay in the class), centred by
   `integral_limLaw_one_eq_realLimit`. Almost sure convergence follows on every coupling of a schedule with
   Σ_m (min n_m)⁻ˢ < ∞ for some s (`ae_tendsto_of_profileBound`); it is not claimed otherwise. -/
import TensorEngine.Proofs.Programs.Measurable.CtrlClass
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BorelLimit
import TensorEngine.Proofs.VardimRate.RateSummability

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable

variable {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ}

/-- The prefix read by `Spec.rowInput` is a coordinate selection, so it does not increase the sup norm. -/
lemma norm_rowInput_arg_le {k : ℕ} (u : Fin k → ℝ) : ‖fun t : Fin k =>
    if h : (t : ℕ) < k then (if S.outputClass t = S.inputClass k then u ⟨t, h⟩ else 0) else 0‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun t => by
    split_ifs
    · exact norm_le_pi_norm u _
    all_goals simp

lemma norm_classTest_arg_le {k : ℕ} (c : C) (u : Fin k → ℝ) :
    ‖fun t : Fin k => if S.outputClass t = c then u t else 0‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun t => by
    split_ifs
    · exact norm_le_pi_norm u _
    · simp

/-- Gates of the forward program stay in a class closed under constants and coordinate selections. -/
lemma rowGate_mem {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (h0 : ∀ k, Tc k fun _ => 0)
    (hc : ∀ {k m : ℕ} {f : (Fin m → ℝ) → ℝ}, Tc m f → ∀ r : (Fin k → ℝ) → Fin m → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) →
      Tc k fun u => f (r u))
    (hφ : ∀ k < T, Tc k fun u => S.σ k * S.φ k 0 u) (k : ℕ) : Tc k (rowGate S T k) := by
  by_cases hk : k < T
  · rw [show rowGate S T k = fun u => S.rowInput u k from funext fun u => by simp [rowGate, hk]]
    exact hc (hφ k hk) _ (norm_rowInput_arg_le S)
  · rw [show rowGate S T k = fun _ => 0 from funext fun u => by simp [rowGate, hk]]
    exact h0 k

variable [Fintype C] [Nonempty C]

/-- **TP1's VarDim master theorem for a test class** closed under constants and coordinate selections, made a
    P76 test class by containing the gates: the class-c average of a Borel test in the class is within ε of TP1's
    ratio-free limit except with probability ≤ K (min n)⁻ˢ, every s, on every positive profile. -/
theorem forward_rate_of_class (P : MeasProgram S T) (hf : S.Forward T) {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : (∀ k, Tc k (rowGate S T k)) → TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc)
    (h0 : ∀ k, Tc k fun _ => 0)
    (hc : ∀ {k m : ℕ} {f : (Fin m → ℝ) → ℝ}, Tc m f → ∀ r : (Fin k → ℝ) → Fin m → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) →
      Tc k fun u => f (r u))
    (hφ : ∀ k < T, Tc k fun u => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Tc T ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} := by
  have hT := hT (rowGate_mem S h0 hc hφ)
  rw [← integral_limLaw_one_eq_realLimit S (fun k hk => (hf k hk).symm) P hT c hψm]
  exact borel_class_rate S P hf hT c hψm (hc hψ _ (norm_classTest_arg_le S c)) hε s

/-- **TP1's VarDim master theorem, Borel class 𝒫**: `forward_rate_of_class` for polynomially bounded gates and
    test. -/
theorem vardim_borel_forward_rate (P : MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} :=
  forward_rate_of_class S P hf (polyClass (measurable_rowGate S P)) (fun _ => PolyBounded.const 0)
    (fun hf r hr => hf.comp r hr) hφ c hψm hψ hε s

/-- **TP1's VarDim master theorem, Borel class 𝒞**: `forward_rate_of_class` for controlled gates and test
    (|f(u)| ≤ A e^{B‖u‖^β}, β < 2). -/
theorem vardim_controlled_forward_rate (P : MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : Controlled ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} :=
  forward_rate_of_class S P hf (ctrlClass (fun _ _ _ => rfl) (measurable_rowGate S P))
    (fun _ => controlled_const 0) (fun hf r hr => hf.comp r hr) hφ c hψm hψ hε s

omit [DecidableEq C] in
/-- A profile rate of order s gives almost sure convergence on every coupling of a schedule with
    Σ_m (min n_m)⁻ˢ < ∞. -/
theorem ae_tendsto_of_profileBound {X : ∀ n : C → ℕ, (WIdx S n → ℝ) → ℝ} {a : ℝ} {s : ℕ}
    (hX : ∀ ε > 0, ProfileBound s fun n => law S n {W | ε ≤ |X n W - a|}) (n : ℕ → C → ℕ)
    (hn : ∀ m c, 0 < n m c) (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, μ.map (W m) = law S (n m)) : ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) (W m ω)) atTop (𝓝 a) :=
  ProgramsAS.ae_tendsto_of_summable (X := fun m => X (n m))
    (fun ε hε => (hX ε hε).tsum_ne_top (bad := fun n => law S n {W | ε ≤ |X n W - a|}) n hn hs) μ W hW hlaw

end TensorEngine.VardimReal.Forward
