/- TP1's VarDim master theorem for forward programs with Borel nonlinearities, at rate (min n)⁻ˢ for every s (gaps G5a, G9;
   target (a) of the non-PL VarDim problem).

   For a forward moment-free program whose gates σ_k φ_k are Borel and polynomially bounded (class 𝒫) or controlled
   (class 𝒞, |f(u)| ≤ A e^{B‖u‖^β}, β < 2), and a Borel test ψ of the same class, P(|(1/n_c) Σ_i ψ(Z_i) − ℓ| ≥ ε)
   ≤ K (min n)⁻ˢ on every positive profile n, with ℓ = E ψ(Z_c), Z ~ N(0, Σ) the ratio-free Gaussian limit of TP1
   [L:3771] (`forward_rate_of_class`, instantiated by `vardim_borel_forward_rate` and
   `vardim_controlled_forward_rate`); order s uses moments of order 4s + 4. The active window rate is centred by
   `integral_limLaw_one_eq_realLimit`. Almost sure convergence follows on every coupling of a schedule with
   Σ_m (min n_m)⁻ˢ < ∞ for some s (`ae_tendsto_of_profileBound`); it is not claimed otherwise. -/
import TensorEngine.Proofs.Programs.Measurable.CtrlClass
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.VardimRate.BorelWindow
import TensorEngine.Proofs.VardimRate.Summability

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

/-- The two row-growth classes supported by the active-window induction. -/
def ForwardGrowth (Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) : Prop :=
  (∀ k f, Tc k f → PolyBounded f) ∨ (∀ k f, Tc k f → Controlled f)

/-- **TP1's VarDim master theorem for a test class** closed under constants and coordinate selections, made a
    P76 test class by containing the gates: the class-c average of a Borel test in the class is within ε of TP1's
    ratio-free limit except with probability ≤ K (min n)⁻ˢ, every s, on every positive profile. -/
theorem forward_rate_of_class (P : MeasProgram S T) (hf : S.Forward T) {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hclass : ForwardGrowth Tc)
    (hT : (∀ k, Tc k (rowGate S T k)) → TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc)
    (h0 : ∀ k, Tc k fun _ => 0)
    (hc : ∀ {k m : ℕ} {f : (Fin m → ℝ) → ℝ}, Tc m f → ∀ r : (Fin k → ℝ) → Fin m → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) →
      Tc k fun u => f (r u))
    (hφ : ∀ k < T, Tc k fun u => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Tc T ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} := by
  have hG := rowGate_mem S h0 hc hφ
  have ht := hc hψ _ (norm_classTest_arg_le S c)
  rw [← integral_limLaw_one_eq_realLimit S (fun k hk => (hf k hk).symm) P (hT hG) c hψm]
  obtain ⟨K, hK, h⟩ := vardimDesign_rate (tr := fun _ => false) (fun k hk => (hf k hk).symm) P
    (σc := 1) (fun _ => one_pos) (allPositiveLimits S) c hψm
    (Or.imp (fun h => ⟨fun a => h _ _ (hG a),h _ _ ht⟩)
      (fun h => ⟨rfl,rfl,rfl,fun a => h _ _ (hG a),h _ _ ht⟩) hclass) hε s
  refine ⟨K.toNNReal, fun n hn => ?_⟩
  rw [ENNReal.coe_toNNReal hK, ← ENNReal.inv_pow, ← div_eq_mul_inv]
  exact eventually_top.1 h ⟨n, hn⟩

/-- **TP1's VarDim master theorem, Borel class 𝒫**: `forward_rate_of_class` for polynomially bounded gates and
    test. -/
theorem vardim_borel_forward_rate (P : MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} :=
  forward_rate_of_class S P hf (Or.inl fun _ _ h => h) (polyClass (measurable_rowGate S P)) (fun _ => PolyBounded.const 0)
    (fun hf r hr => hf.comp r hr) hφ c hψm hψ hε s

/-- **TP1's VarDim master theorem, Borel class 𝒞**: `forward_rate_of_class` for controlled gates and test
    (|f(u)| ≤ A e^{B‖u‖^β}, β < 2). -/
theorem vardim_controlled_forward_rate (P : MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : Controlled ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} :=
  forward_rate_of_class S P hf (Or.inr fun _ _ h => h) (ctrlClass (fun _ _ _ => rfl) (measurable_rowGate S P))
    (fun _ => controlled_const 0) (fun hf r hr => hf.comp r hr) hφ c hψm hψ hε s

/-- **Borel class 𝒞 on a polynomial-ratio sub-lattice**: with one draw per profile with max n ≤ (min n)^D, under every
    coupling with exact marginals, a.s. the class average is within ε of TP1's ratio-free limit once min n is large. -/
theorem vardim_controlled_as_poly_profiles (P : MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : Controlled ψ) (D : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n : {n : C → ℕ // 0 < minDim n ∧ ∀ b, n b ≤ minDim n ^ D}, Ω → WIdx S n.val → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = law S n.val) :
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // 0 < minDim n ∧ ∀ b, n b ≤ minDim n ^ D},
      N ≤ minDim n.val →
        |empiricalAverage S n.val (execute S n.val (W n ω) T) c ψ - S.realLimit (fun _ => 1) c ψ| < ε := by
  let error (n : C → ℕ) (w : WIdx S n → ℝ) :=
    |empiricalAverage S n (execute S n w T) c ψ - S.realLimit (fun _ => 1) c ψ|
  -- Every class is below 2 (min n)^(D+1), so the profile count is polynomial in the minimum width.
  have hsum := profile_sum_of_pow_bound (fun n : C → ℕ => 0 < minDim n ∧ ∀ b, n b ≤ minDim n ^ D) one_lt_two
    (Nat.le_add_left 1 D) (fun n hn => ⟨hn.1, fun b => (hn.2 b).trans_lt (by
      calc
        minDim n ^ D ≤ minDim n ^ (D + 1) := Nat.pow_le_pow_right hn.1 (Nat.le_succ D)
        _ < 2 * minDim n ^ (D + 1) := by
          have := Nat.pow_pos (n := D + 1) hn.1
          omega)⟩) le_rfl
  refine ae_uniform_of_profile_tails hsum μ (fun n ω => error n.val (W n ω)) fun ε hε => ?_
  obtain ⟨K, hK⟩ := vardim_controlled_forward_rate S P hf hφ c hψm hψ hε ((D + 1) * (Fintype.card C - 1) + 2)
  refine ⟨K, ENNReal.coe_ne_top, fun n => ?_⟩
  exact ((Measure.le_map_apply (hW n).aemeasurable {w | ε ≤ error n.val w}).trans_eq (by rw [hlaw n])).trans
    (hK n.val fun b => n.property.1.trans_le (Finset.inf'_le n.val (Finset.mem_univ b)))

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
