/- TP3's modes [X:11-32], [X:89-96], [X:103-116] for Borel tests of square NETSOR⊤ (any transposes) with Borel
   polynomially bounded nonlinearities, with the limit row law μ_K of P76 (2.4).

   The Borel master theorem (`netsor_measurable_master_rate`) gives the n⁻² rate for every Borel polynomially bounded
   test. A test dominated by B(1 + ‖u‖)^p has averages bounded in every mean once (1/n)Σ_i(1 + ‖row_i‖)^p is
   (`PolyRowMoments`), so the row-model theorems give every mode (`measurable_modes_of_moments`). Bounded tests need no
   moments (`netsor_measurable_modes`). -/
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.ProgramsModes.Exchange
import TensorEngine.Proofs.ProgramsModes.Models
import TensorEngine.Proofs.ProgramsModes.RowLimits

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

namespace RowModel

universe u

variable {A : ℕ → Type} [∀ m, MeasurableSpace (A m)] {Ξ : Type} [MeasurableSpace Ξ]
  {width : ℕ → ℕ} {d : ℕ} (D : RowModel A Ξ width d) {T : Set ((Fin d → ℝ) → ℝ)}

/-- (1 + ‖row‖)^p is integrable at every width, and its average is eventually bounded in every mean. -/
def PolyRowMoments (p : ℕ) : Prop :=
  (∀ m i, Integrable (fun a => (1 + ‖D.row m a i‖) ^ p) (D.law m)) ∧
    ∀ q : ℕ, ∃ H : ℝ, ∀ᶠ m in atTop,
      Integrable (fun a => D.average (fun u => (1 + ‖u‖) ^ p) m a ^ q) (D.law m) ∧
        ∫ a, D.average (fun u => (1 + ‖u‖) ^ p) m a ^ q ∂D.law m ≤ H

lemma abs_average_le {f g : (Fin d → ℝ) → ℝ} (h : ∀ x, |f x| ≤ g x) (m : ℕ) (a : A m) :
    |D.average f m a| ≤ D.average g m a := by
  unfold average
  rw [abs_div, Nat.abs_cast]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h _))
    (Nat.cast_nonneg _)

/-- A Borel test dominated by B(1 + ‖u‖)^p has eventually bounded centred moments of every order. -/
theorem centred_moments_le (hrow : ∀ m, Measurable (D.row m)) {f : (Fin d → ℝ) → ℝ} (hfm : Measurable f)
    {p : ℕ} {B : ℝ} (hp : D.PolyRowMoments p) (hf : ∀ x, |f x| ≤ B * (1 + ‖x‖) ^ p) (c : ℝ) (q : ℕ) :
    ∃ H : ℝ, ∀ᶠ m in atTop, Integrable (fun a => |D.average f m a - c| ^ q) (D.law m) ∧
      ∫ a, |D.average f m a - c| ^ q ∂D.law m ≤ H := by
  have : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  have hB : 0 ≤ B := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hf 0)) (by positivity)
  obtain ⟨H, hH⟩ := hp.2 q
  let Y (m : ℕ) (a : A m) := D.average (fun u => (1 + ‖u‖) ^ p) m a
  -- The centred error is dominated by an affine function of the average envelope.
  have hdom (m : ℕ) (a : A m) : |D.average f m a - c| ^ q ≤ 2 ^ (q - 1) * (|c| ^ q + B ^ q * Y m a ^ q) := by
    have hY : 0 ≤ Y m a := div_nonneg (sum_nonneg fun i _ => by positivity) (Nat.cast_nonneg _)
    have hfY : |D.average f m a| ≤ B * Y m a := by
      refine (D.abs_average_le hf m a).trans_eq ?_
      simp only [Y, average, ← mul_sum, mul_div_assoc]
    calc
      |D.average f m a - c| ^ q ≤ (|c| + B * Y m a) ^ q :=
        pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (by linarith)) q
      _ ≤ 2 ^ (q - 1) * (|c| ^ q + (B * Y m a) ^ q) := add_pow_le (abs_nonneg _) (by positivity) q
      _ = _ := by rw [mul_pow]
  refine ⟨2 ^ (q - 1) * (|c| ^ q + B ^ q * H), hH.mono fun m ⟨hi, hle⟩ => ?_⟩
  have hint : Integrable (fun a => 2 ^ (q - 1) * (|c| ^ q + B ^ q * Y m a ^ q)) (D.law m) :=
    ((integrable_const _).add (hi.const_mul _)).const_mul _
  have hm : Measurable fun a => |D.average f m a - c| ^ q :=
    ((D.measurable_average hfm m (hrow m)).sub measurable_const).abs.pow_const q
  refine ⟨hint.mono' hm.aestronglyMeasurable (ae_of_all _ fun a => ?_), ?_⟩
  · rw [Real.norm_of_nonneg (by positivity)]
    exact hdom m a
  calc
    ∫ a, |D.average f m a - c| ^ q ∂D.law m ≤ ∫ a, 2 ^ (q - 1) * (|c| ^ q + B ^ q * Y m a ^ q) ∂D.law m :=
      integral_mono_of_nonneg (ae_of_all _ fun a => by positivity) hint (ae_of_all _ (hdom m))
    _ = 2 ^ (q - 1) * (|c| ^ q + B ^ q * ∫ a, Y m a ^ q ∂D.law m) := by
      rw [integral_const_mul, integral_add (integrable_const _) (hi.const_mul _), integral_const_mul,
        integral_const, probReal_univ, one_smul]
    _ ≤ _ := by gcongr

/-- Borel tests dominated by B(1 + ‖u‖)^p with `PolyRowMoments p` have every mode once their averages have the rate. -/
theorem modes_of_polyRowMoments (hT : TestClass T) (hw : Tendsto width atTop atTop)
    (hrow : ∀ m, Measurable (D.row m)) (hlim : Measurable D.limitRow)
    (hex : ∀ m, Blocks.Exchangeable ((D.law m).map (D.row m)))
    (hlimp : ∀ p : ℕ, Integrable (fun ξ => (1 + ‖D.limitRow ξ‖) ^ p) D.noise)
    (henv : ∀ f ∈ T, ∃ p B, D.PolyRowMoments p ∧ ∀ x, |f x| ≤ B * (1 + ‖x‖) ^ p)
    (hc : D.CompleteAverages T) : Modes.{u} D T := by
  refine D.modes_of_estimates hT hw ⟨hrow, hlim, fun f hf => ?_, hex⟩ (fun f hf m i => ?_)
    (D.powerMeans_of_moments hT hrow hc fun f hf q => ?_) hc
  · obtain ⟨p, B, -, hb⟩ := henv f hf
    exact ((hlimp p).const_mul B).mono' ((hT.measurable f hf).comp hlim).aestronglyMeasurable
      (ae_of_all _ fun ξ => (Real.norm_eq_abs _).trans_le (hb _))
  · obtain ⟨p, B, hp, hb⟩ := henv f hf
    exact ((hp.1 m i).const_mul B).mono'
      ((hT.measurable f hf).comp ((measurable_pi_apply i).comp (hrow m))).aestronglyMeasurable
      (ae_of_all _ fun a => (Real.norm_eq_abs _).trans_le (hb _))
  · obtain ⟨p, B, hp, hb⟩ := henv f hf
    exact D.centred_moments_le hrow (hT.measurable f hf) hp hb _ q

end RowModel

open Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k)) (K : ℕ)

include hφ in
/-- TP3's modes for a Borel test class dominated by polynomials whose envelopes have bounded average moments. -/
theorem measurable_modes_of_moments.{u} {T : Set ((Fin K → ℝ) → ℝ)} (hT : TestClass T)
    (henv : ∀ f ∈ T, ∃ p B, (measurableRowModel mat tr σ hφm K).PolyRowMoments p ∧
      ∀ x, |f x| ≤ B * (1 + ‖x‖) ^ p) :
    RowModel.Modes.{u} (measurableRowModel mat tr σ hφm K) T := by
  refine RowModel.modes_of_polyRowMoments _ hT tendsto_id
    (fun n => measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K) measurable_id
    (fun n => gvarsT_exchangeable mat tr σ φ hφm n K) (Programs.Measurable.polyMoments_limLaw hφm hφ K) henv
    fun f hf ε hε => ?_
  obtain ⟨p, B, -, hb⟩ := henv f hf
  exact Programs.Measurable.netsor_measurable_master_rate hφm hφ (hT.measurable f hf) ⟨B, p, hb⟩ hε

include hφ in
/-- **TP3 [X:11-32], [X:89-96], [X:103-116] for every bounded Borel test**, with Borel polynomially bounded
    nonlinearities and the limit law μ_K: the full row modes, so single-row laws converge setwise. -/
theorem netsor_measurable_modes.{u} :
    RowModel.Modes.{u} (measurableRowModel mat tr σ hφm K) {f | Measurable f ∧ ∃ C, ∀ x, |f x| ≤ C} := by
  refine measurable_modes_of_moments mat tr σ hφm hφ K ⟨fun f hf => hf.1, fun f ⟨_, _, hf⟩ hb =>
    ⟨hf.continuous.measurable, hb⟩⟩ ?_
  rintro f ⟨-, C, hC⟩
  set D := measurableRowModel mat tr σ hφm K
  have : ∀ n, IsProbabilityMeasure (D.law n) := D.law_prob
  -- The degree-zero envelope is the constant one, whose average is one or zero.
  have hY (n : ℕ) (Ws : Idx M n → ℝ) : D.average (fun u => (1 + ‖u‖) ^ 0) n Ws = (n : ℝ) / n := by
    simp [RowModel.average, D, measurableRowModel]
  refine ⟨0, C, ⟨fun n i => by simp, fun q => ⟨1, Eventually.of_forall fun n => ?_⟩⟩,
    fun x => by simpa using hC x⟩
  simp only [hY]
  refine ⟨integrable_const _, ?_⟩
  rw [integral_const, probReal_univ, one_smul]
  exact pow_le_one₀ (by positivity) (div_self_le_one _)

end TensorEngine.ProgramsModes
