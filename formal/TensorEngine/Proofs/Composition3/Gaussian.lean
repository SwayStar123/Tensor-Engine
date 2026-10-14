/- Round 3, composition: non-vacuity. Gaussian init on concrete infinite product spaces satisfies every hypothesis of
   the deep MLP theorem (`deep_mlp_init`) and of the MLP-branch residual stream (`mlp_stream_init`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FunProp
import TensorEngine.Proofs.Composition.Gaussian
import TensorEngine.Proofs.Composition3.DeepMlp
import TensorEngine.Proofs.Composition3.MlpStream

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

theorem pair_right_injective' {α β : Type*} (a : α) : Function.Injective (fun b : β => (a, b)) :=
  fun _ _ h => by simpa using h

/-- If Φ has law ν1 ⊗ ν2, functions of its two components are independent. -/
theorem indepFun_of_map_eq_prod {Ω' A B X Y : Type*} [MeasurableSpace Ω'] [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace X] [MeasurableSpace Y] {μ : Measure Ω'} [IsProbabilityMeasure μ] (Φ : Ω' → A × B)
    (hΦ : Measurable Φ) (ν1 : Measure A) (ν2 : Measure B) [IsProbabilityMeasure ν1] [IsProbabilityMeasure ν2]
    (h : μ.map Φ = ν1.prod ν2) (f : A → X) (g : B → Y) (hf : Measurable f) (hg : Measurable g) :
    IndepFun (fun ω => f (Φ ω).1) (fun ω => g (Φ ω).2) μ := by
  have hf1 : Measurable (fun ω => f (Φ ω).1) := hf.comp (measurable_fst.comp hΦ)
  have hg2 : Measurable (fun ω => g (Φ ω).2) := hg.comp (measurable_snd.comp hΦ)
  rw [indepFun_iff_map_prod_eq_prod_map_map hf1.aemeasurable hg2.aemeasurable]
  have e1 : μ.map (fun ω => f (Φ ω).1) = ν1.map f := by
    rw [show (fun ω => f (Φ ω).1) = (f ∘ Prod.fst) ∘ Φ from rfl, ← Measure.map_map (hf.comp measurable_fst) hΦ, h,
      ← Measure.map_map hf measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
  have e2 : μ.map (fun ω => g (Φ ω).2) = ν2.map g := by
    rw [show (fun ω => g (Φ ω).2) = (g ∘ Prod.snd) ∘ Φ from rfl, ← Measure.map_map (hg.comp measurable_snd) hΦ, h,
      ← Measure.map_map hg measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]
  rw [e1, e2, Measure.map_prod_map ν1 ν2 hf hg,
    show (fun ω => (f (Φ ω).1, g (Φ ω).2)) = Prod.map f g ∘ Φ from rfl, ← Measure.map_map (hf.prodMap hg) hΦ, h]

/-! ### Deep MLP -/

/-- Gaussian init of the deep MLP: W_l has iid N(0, v l) entries (indexed by (i, j)), independent over l. -/
noncomputable def deepGaussianInit (n : ℕ → ℕ) (v : ℕ → NNReal) :
    Measure ((l : ℕ) → (Fin (n (l + 1)) × Fin (n l) → ℝ)) :=
  Measure.infinitePi fun l => Measure.pi fun _ : Fin (n (l + 1)) × Fin (n l) => gaussianReal 0 (v l)

instance (n : ℕ → ℕ) (v : ℕ → NNReal) : IsProbabilityMeasure (deepGaussianInit n v) := by
  unfold deepGaussianInit; infer_instance

/-- The deep MLP's pre-activations on the space of `deepGaussianInit`, (W_l)_ij = ω l (i, j). -/
noncomputable def deepGaussianMlp (n : ℕ → ℕ) (k : ℕ → ℝ) (act : ℝ → ℝ) (x : Fin (n 0) → ℝ) :
    (l : ℕ) → ((l : ℕ) → (Fin (n (l + 1)) × Fin (n l) → ℝ)) → Fin (n (l + 1)) → ℝ
  | 0 => fun ω => Ops.linear (k 0) (fun i j => ω 0 (i, j)) x
  | l + 1 => fun ω => Ops.linear (k (l + 1)) (fun i j => ω (l + 1) (i, j))
      (fun j => act (deepGaussianMlp n k act x l ω j))

end Comp3

open Comp3

/-- Non-vacuity of the deep MLP theorem: under `deepGaussianInit` every hypothesis holds (s l² = v l); for act in the
    flip class (act(z)² + act(-z)² = c z², e.g. relu with c = 1) the pre-activations are square-integrable, layer
    l + 1's weights are independent of layer l's pre-activations, and the closed form holds. -/
theorem deep_mlp_init_gaussian (n : ℕ → ℕ) (v : ℕ → NNReal) (k : ℕ → ℝ) (act : ℝ → ℝ) (c : ℝ)
    (x : Fin (n 0) → ℝ) (hact : Measurable act) (hflip : ∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) :
    (∀ l i, MemLp (fun ω => deepGaussianMlp n k act x l ω i) 2 (deepGaussianInit n v)) ∧
    (∀ l, IndepFun (fun ω (i : Fin (n (l + 2))) (j : Fin (n (l + 1))) => ω (l + 1) (i, j))
      (deepGaussianMlp n k act x l) (deepGaussianInit n v)) ∧
    (∀ l i, ∫ ω, (deepGaussianMlp n k act x l ω i) ^ 2 ∂(deepGaussianInit n v)
      = k 0 ^ 2 * ((v 0 : ℝ) * ∑ j, x j ^ 2)
        * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * ((v (t + 1) : ℝ) * ((n (t + 1) : ℝ) * (c / 2))))) := by
  set T := (l : ℕ) → (Fin (n (l + 1)) × Fin (n l) → ℝ)
  let ms : MeasureSpace T := ⟨deepGaussianInit n v⟩
  have hprob : @IsProbabilityMeasure T _ (@volume T ms) :=
    (inferInstance : IsProbabilityMeasure (deepGaussianInit n v))
  set W : (l : ℕ) → T → Fin (n (l + 1)) → Fin (n l) → ℝ := fun l ω i j => ω l (i, j) with hWdef
  have hWm : ∀ l, Measurable (W l) := fun l => by simp only [hWdef]; fun_prop
  have hX : ∀ l : ℕ, Measurable (fun (a : Fin (n (l + 1)) × Fin (n l) → ℝ) (i : Fin (n (l + 1)))
      (j : Fin (n l)) => a (i, j)) := fun _ => by fun_prop
  have hind : iIndepFun W (deepGaussianInit n v) := iIndepFun_infinitePi hX
  have hcoord : ∀ l, iIndepFun (fun q (ω : T) => ω l q) (deepGaussianInit n v) ∧
      ∀ q, HasLaw (fun (ω : T) => ω l q) (gaussianReal 0 (v l)) (deepGaussianInit n v) := fun l =>
    coords_of_map_eq_pi (μ := deepGaussianInit n v) (fun ω : T => ω l) (measurable_pi_apply l) _
      (Measure.infinitePi_map_eval _ l)
  have hrow : ∀ l i, iIndepFun (fun j (ω : T) => W l ω i j) (deepGaussianInit n v) :=
    fun l i => (hcoord l).1.precomp (pair_right_injective' i)
  have G := fun l i => @gaussian_row_hypotheses T ms hprob (n l) (v l) 0 (fun j ω => W l ω i j) (fun _ => 0)
    (fun j => (hcoord l).2 (i, j)) (hrow l i)
  have key := @deep_mlp_init T ms hprob n k (fun l => Real.sqrt (v l)) act x W (deepGaussianMlp n k act x) c c hact
    (sq_le_of_flip act c hflip) hWm hind (fun l i j => (G l i).1 j) hrow (fun l i j => (G l i).2.1 j)
    (fun l i j => by rw [Real.sq_sqrt (v l).coe_nonneg]; exact (G l i).2.2.1 j) (fun _ => rfl) (fun _ _ => rfl)
  obtain ⟨h1, h2, _, _, h5⟩ := key
  obtain ⟨_, h7⟩ := h5 hflip (fun l i j => (G l i).2.2.2.1 j)
  refine ⟨h1, h2, fun l i => ?_⟩
  have := h7 l i
  simp only [Real.sq_sqrt (NNReal.coe_nonneg _)] at this
  exact this

/-! ### Pre-norm stream with an MLP branch -/

namespace Comp3

/-- Gaussian init of the MLP-branch stream: U_l has iid N(0, v1) entries, V_l iid N(0, v2) entries, U_l and V_l
    independent, the blocks independent over l. -/
noncomputable def mlpStreamGaussianInit (n m : ℕ) (v1 v2 : NNReal) :
    Measure (ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)) :=
  Measure.infinitePi fun _ => (Measure.pi fun _ => gaussianReal 0 v1).prod (Measure.pi fun _ => gaussianReal 0 v2)

instance (n m : ℕ) (v1 v2 : NNReal) : IsProbabilityMeasure (mlpStreamGaussianInit n m v1 v2) := by
  unfold mlpStreamGaussianInit; infer_instance

/-- The stream on the space of `mlpStreamGaussianInit`: (U_l)_jp = (ω l).1 (j, p), (V_l)_ij = (ω l).2 (i, j). -/
noncomputable def gaussianMlpStream (n m : ℕ) (a k1 k2 eps γ : ℝ) (act : ℝ → ℝ) (x0 : Fin n → ℝ) :
    ℕ → (ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)) → Fin n → ℝ
  | 0 => fun _ => x0
  | l + 1 => fun ω i => Ops.residualAdd (gaussianMlpStream n m a k1 k2 eps γ act x0 l ω i)
      (Ops.linear k2 (fun i' j => (ω l).2 (i', j)) (fun j => act (Ops.linear k1 (fun j' p => (ω l).1 (j', p))
        (Ops.rmsnormGain eps (fun _ => γ) (gaussianMlpStream n m a k1 k2 eps γ act x0 l ω)) j)) i) a

end Comp3

/-- Non-vacuity of the MLP-branch stream theorem: under `mlpStreamGaussianInit` every hypothesis holds (s1² = v1,
    s2² = v2), so the stream is square-integrable, the blocks' weights are independent of the stream entering them,
    and the depth bound holds (uniformly in depth for a = c L^-α, α ≥ 1/2) for any measurable act with
    act(z)² ≤ C z². -/
theorem residual_mlp_stream_gaussian (n m : ℕ) (v1 v2 : NNReal) (a k1 k2 eps γ C : ℝ) (act : ℝ → ℝ)
    (x0 : Fin n → ℝ) (heps : 0 ≤ eps) (hact : Measurable act) (hC : ∀ z, act z ^ 2 ≤ C * z ^ 2) :
    (∀ l i, MemLp (fun ω => gaussianMlpStream n m a k1 k2 eps γ act x0 l ω i) 2 (mlpStreamGaussianInit n m v1 v2)) ∧
    (∀ l, IndepFun (fun ω => ((fun j p => (ω l).1 (j, p) : Fin m → Fin n → ℝ),
        (fun i j => (ω l).2 (i, j) : Fin n → Fin m → ℝ)))
      (gaussianMlpStream n m a k1 k2 eps γ act x0 l) (mlpStreamGaussianInit n m v1 v2)) ∧
    (∀ L : ℕ, ∫ ω, Ops.meanSquare n (gaussianMlpStream n m a k1 k2 eps γ act x0 L ω) ∂(mlpStreamGaussianInit n m v1 v2)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * ((v2 : ℝ) * ((m : ℝ) * (C * (k1 ^ 2 * ((v1 : ℝ) *
          ((n : ℝ) * γ ^ 2))))))))) := by
  set T := ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)
  set μ := mlpStreamGaussianInit n m v1 v2 with hμ
  let ms : MeasureSpace T := ⟨μ⟩
  have hprob : @IsProbabilityMeasure T _ (@volume T ms) := (inferInstance : IsProbabilityMeasure μ)
  set U : ℕ → T → Fin m → Fin n → ℝ := fun l ω j p => (ω l).1 (j, p) with hUdef
  set V : ℕ → T → Fin n → Fin m → ℝ := fun l ω i j => (ω l).2 (i, j) with hVdef
  have hUm : ∀ l, Measurable (U l) := fun l => by simp only [hUdef]; fun_prop
  have hVm : ∀ l, Measurable (V l) := fun l => by simp only [hVdef]; fun_prop
  have hX : ∀ _l : ℕ, Measurable (fun (q : (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)) =>
      ((fun j p => q.1 (j, p) : Fin m → Fin n → ℝ), (fun i j => q.2 (i, j) : Fin n → Fin m → ℝ))) :=
    fun _ => by fun_prop
  have hind : iIndepFun (fun l ω => (U l ω, V l ω)) μ := iIndepFun_infinitePi hX
  have hev : ∀ l, μ.map (fun ω : T => ω l)
      = (Measure.pi fun _ => gaussianReal 0 v1).prod (Measure.pi fun _ => gaussianReal 0 v2) := fun l =>
    Measure.infinitePi_map_eval _ l
  have hUV : ∀ l, IndepFun (U l) (V l) μ := fun l =>
    indepFun_of_map_eq_prod (fun ω : T => ω l) (measurable_pi_apply l) _ _ (hev l)
      (fun (a : Fin m × Fin n → ℝ) (j : Fin m) (p : Fin n) => a (j, p))
      (fun (b : Fin n × Fin m → ℝ) (i : Fin n) (j : Fin m) => b (i, j)) (by fun_prop) (by fun_prop)
  have hmap1 : ∀ l, μ.map (fun ω : T => (ω l).1) = Measure.pi fun _ => gaussianReal 0 v1 := fun l => by
    rw [show (fun ω : T => (ω l).1) = Prod.fst ∘ (fun ω : T => ω l) from rfl,
      ← Measure.map_map measurable_fst (measurable_pi_apply l), hev l, Measure.map_fst_prod, measure_univ, one_smul]
  have hmap2 : ∀ l, μ.map (fun ω : T => (ω l).2) = Measure.pi fun _ => gaussianReal 0 v2 := fun l => by
    rw [show (fun ω : T => (ω l).2) = Prod.snd ∘ (fun ω : T => ω l) from rfl,
      ← Measure.map_map measurable_snd (measurable_pi_apply l), hev l, Measure.map_snd_prod, measure_univ, one_smul]
  have hc1 := fun l => coords_of_map_eq_pi (μ := μ) (fun ω : T => (ω l).1)
    (measurable_fst.comp (measurable_pi_apply l)) _ (hmap1 l)
  have hc2 := fun l => coords_of_map_eq_pi (μ := μ) (fun ω : T => (ω l).2)
    (measurable_snd.comp (measurable_pi_apply l)) _ (hmap2 l)
  have hUrow : ∀ l j, iIndepFun (fun p (ω : T) => U l ω j p) μ :=
    fun l j => (hc1 l).1.precomp (pair_right_injective' j)
  have hVrow : ∀ l i, iIndepFun (fun j (ω : T) => V l ω i j) μ :=
    fun l i => (hc2 l).1.precomp (pair_right_injective' i)
  have G1 := fun l j => @gaussian_row_hypotheses T ms hprob n v1 0 (fun p ω => U l ω j p) (fun _ => 0)
    (fun p => (hc1 l).2 (j, p)) (hUrow l j)
  have G2 := fun l i => @gaussian_row_hypotheses T ms hprob m v2 0 (fun j ω => V l ω i j) (fun _ => 0)
    (fun j => (hc2 l).2 (i, j)) (hVrow l i)
  have key := @mlp_stream_init T ms hprob n m a k1 k2 (Real.sqrt v1) (Real.sqrt v2) eps γ C act x0 U V
    (gaussianMlpStream n m a k1 k2 eps γ act x0) heps hact hC hUm hVm hind hUV
    (fun l j p => (G1 l j).1 p) hUrow (fun l j p => (G1 l j).2.1 p)
    (fun l j p => by rw [Real.sq_sqrt v1.coe_nonneg]; exact (G1 l j).2.2.1 p)
    (fun l i j => (G2 l i).1 j) hVrow (fun l i j => (G2 l i).2.1 j)
    (fun l i j => by rw [Real.sq_sqrt v2.coe_nonneg]; exact (G2 l i).2.2.1 j) (fun _ => rfl) (fun _ _ _ => rfl)
  obtain ⟨h1, h2, _, _, _, _, h7, _⟩ := key
  refine ⟨h1, h2, fun L => ?_⟩
  have := h7 L
  rw [Real.sq_sqrt v1.coe_nonneg, Real.sq_sqrt v2.coe_nonneg] at this
  exact this

end TensorEngine
