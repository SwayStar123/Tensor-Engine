/- Proofs of the generated claim statements of area Composition (`TensorEngine/Generated/Composition.lean`, generated
   from `tensor_engine/claims/composition.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Composition.lean` checks they use no
   `sorry`.

   The general lemmas (second moments of sums of products of independent vectors, symmetric laws, the
   filtration argument) are in `Proofs/Composition/Lemmas.lean`; `Proofs/Composition/Gaussian.lean` proves that
   iid Gaussian rows satisfy the MLP claims' row hypotheses (`gaussian_row_hypotheses`, an extra theorem).

   Round 3 (deep MLP, MLP- and attention-branch residual streams): `Proofs/Composition3/` (per-layer lemmas with a
   random input independent of the weights in `Layer.lean`; the theorems in `DeepMlp.lean`, `MlpStream.lean`,
   `AttnStream*.lean`; the claims in `Claims.lean`; Gaussian non-vacuity in `Gaussian*.lean`, incl. the a.s.-nonzero
   stream for (vi) / (vii) in `GaussianExact.lean`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Composition3.GaussianAttn
import TensorEngine.Proofs.Composition3.GaussianExact
import TensorEngine.Proofs.Elementwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Two-layer MLP at init: forward -/

theorem mlp_init_forward_scaling_holds : mlp_init_forward_scaling := by
  intro N f fm σ1 σ2 ξ κ1 κ2 hN
  rw [show ∀ c : ℝ, (N ^ κ2) ^ 2 * ((N ^ σ2) ^ 2 * (N ^ fm * ((N ^ κ1) ^ 2 * ((N ^ σ1) ^ 2 * (N ^ f * (N ^ ξ) ^ 2))
      * c))) = ((N ^ κ2) ^ 2 * (N ^ σ2) ^ 2 * N ^ fm * (N ^ κ1) ^ 2 * (N ^ σ1) ^ 2 * N ^ f * (N ^ ξ) ^ 2) * c
      from fun c => by ring]
  congr 1
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem mlp_init_forward_identity_holds : mlp_init_forward_identity := by
  intro Ω _ _ n m p k1 k2 s1 s2 W1 W2 x i hW1 hind1 hmean1 hvar1 hsym1 hW2 hind2 hmean2 hvar2 hindep
  -- (i) row i of W2 is independent of the hidden activations: both are functions of the independent W2, W1
  have hψ : Measurable (fun (M : Fin m → Fin n → ℝ) (j : Fin m) => Ops.relu (Ops.linear k1 M x j)) := by
    simp only [Ops.relu_real, linear_apply]; fun_prop
  have hφ : Measurable (fun (M : Fin p → Fin m → ℝ) => M i) := measurable_pi_apply i
  have hrow : IndepFun (fun ω j => W2 i j ω)
      (fun ω j => Ops.relu (Ops.linear k1 (fun j' l => W1 j' l ω) x j)) :=
    hindep.comp hφ hψ
  -- (ii) the hidden second moment (symmetry of each row of W1)
  have hhid : ∀ j, ∫ ω, (Ops.relu ((∑ l, W1 j l ω * x l) * k1)) ^ 2
      = k1 ^ 2 * (s1 ^ 2 * ∑ l, x l ^ 2) * (1 / 2) := by
    intro j
    rw [relu_second_moment_of_symmetric k1 s1 (W1 j) x (hW1 j) (hind1 j) (hmean1 j) (hvar1 j) (hsym1 j)]
    ring
  refine ⟨hrow, fun j => by simpa only [linear_apply] using hhid j, ?_⟩
  -- (iii) layer 2: the per-op lemma with a random input independent of the row
  have ha : ∀ j, MemLp (fun ω => Ops.relu (Ops.linear k1 (fun j' l => W1 j' l ω) x j)) 2 := by
    intro j
    simp only [linear_apply]
    have hh : MemLp (fun ω => (∑ l, W1 j l ω * x l) * k1) 2 :=
      (memLp_finsetSum _ fun l _ => (hW1 j l).mul_const (x l)).mul_const k1
    refine hh.of_le ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · exact ((show Measurable (fun z : ℝ => Ops.relu z) by simp only [Ops.relu_real]; fun_prop).comp_aemeasurable
        hh.aemeasurable).aestronglyMeasurable
    · simp only [Real.norm_eq_abs]; exact abs_relu_le _
  have key := second_moment_indep_uncorrelated
    (fun j ω => Ops.relu (Ops.linear k1 (fun j' l => W1 j' l ω) x j)) (W2 i) ha (hW2 i) hrow.symm
    (uncorrelated_of_iIndep (W2 i) (hW2 i) (hind2 i) (hmean2 i))
  simp only [linear_apply] at key ⊢
  calc ∫ ω, ((∑ j, W2 i j ω * Ops.relu ((∑ l, W1 j l ω * x l) * k1)) * k2) ^ 2
      = ∫ ω, k2 ^ 2 * (∑ j, Ops.relu ((∑ l, W1 j l ω * x l) * k1) * W2 i j ω) ^ 2 := by
        congr 1; ext ω
        rw [Finset.sum_congr rfl fun j _ => mul_comm (W2 i j ω) _]
        ring
    _ = k2 ^ 2 * ∑ j, (k1 ^ 2 * (s1 ^ 2 * ∑ l, x l ^ 2) * (1 / 2)) * s2 ^ 2 := by
        rw [integral_const_mul, key]
        exact congrArg _ (Finset.sum_congr rfl fun j _ => by rw [hhid j, hvar2 i j])
    _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

/-! ### Two-layer MLP at init: backward -/

theorem mlp_init_backward_scaling_holds : mlp_init_backward_scaling := by
  intro N fm fo σ1 σ2 γ κ1 κ2 hN
  rw [show ∀ c : ℝ, (N ^ κ1) ^ 2 * ((N ^ σ1) ^ 2 * (N ^ fm * c)) * ((N ^ κ2) ^ 2 * ((N ^ σ2) ^ 2 * (N ^ fo * (N ^ γ) ^ 2)))
      = ((N ^ κ1) ^ 2 * (N ^ σ1) ^ 2 * N ^ fm * (N ^ κ2) ^ 2 * (N ^ σ2) ^ 2 * N ^ fo * (N ^ γ) ^ 2) * c
      from fun c => by ring]
  congr 1
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem mlp_init_backward_identity_holds : mlp_init_backward_identity := by
  intro Ω _ _ n m p k1 k2 s1 s2 W1 W2 x dy l hW1 hind1 hvar1 hsym1 hnz hW2 hind2 hmean2 hvar2 hindep
  simp only [linear_apply] at hnz
  -- the masked layer-1 entries (functions of W1) and the layer-2 backward (a function of W2)
  set A : Fin m → Ω → ℝ := fun j ω => if 0 < (∑ l', W1 j l' ω * x l') * k1 then W1 j l ω else 0 with hAdef
  set B : Fin m → Ω → ℝ := fun j ω => ∑ i, W2 i j ω * (dy i * k2) with hBdef
  have hφ : Measurable (fun (M : Fin m → Fin n → ℝ) (j : Fin m) =>
      if 0 < (∑ l', M j l' * x l') * k1 then M j l else 0) := by
    exact Measurable.of_eval fun j => Measurable.ite (measurableSet_lt measurable_const (by fun_prop)) (by fun_prop)
      measurable_const
  have hψ : Measurable (fun (M : Fin p → Fin m → ℝ) (j : Fin m) => ∑ i, M i j * (dy i * k2)) := by fun_prop
  -- PROVED independence: the masked W1 entries are independent of the layer-2 backward signal
  have hAB : IndepFun (fun ω j => A j ω) (fun ω j => B j ω) := hindep.symm.comp hφ hψ
  have hW1m : AEMeasurable (fun ω (j : Fin m) (l' : Fin n) => W1 j l' ω) :=
    AEMeasurable.of_eval fun j => AEMeasurable.of_eval fun l' => (hW1 j l').aemeasurable
  have hA : ∀ j, MemLp (A j) 2 := by
    intro j
    refine (hW1 j l).of_le ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · have hj : Measurable (fun (M : Fin m → Fin n → ℝ) => if 0 < (∑ l', M j l' * x l') * k1 then M j l else 0) :=
        Measurable.ite (measurableSet_lt measurable_const (by fun_prop)) (by fun_prop) measurable_const
      exact (hj.comp_aemeasurable hW1m).aestronglyMeasurable
    · simp only [hAdef]; split_ifs <;> simp
  have hB : ∀ j, MemLp (B j) 2 := fun j => memLp_finsetSum _ fun i _ => (hW2 i j).mul_const _
  -- cross moments of W2's entries (all independent)
  have hcross := cross_of_iIndep (fun q : Fin p × Fin m => W2 q.1 q.2) s2 (fun q => hW2 q.1 q.2) hind2
    (fun q => hmean2 q.1 q.2) (fun q => hvar2 q.1 q.2)
  have hunc : ∀ j j', j ≠ j' → ∫ ω, B j ω * B j' ω = 0 := by
    intro j j' hjj
    simp only [hBdef]
    rw [integral_sum_mul_sum (fun i => W2 i j) (fun i => W2 i j') _ _ (fun i => hW2 i j) (fun i => hW2 i j')]
    refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun i' _ => ?_
    have := hcross (i, j) (i', j')
    simp only at this
    rw [this]; simp [hjj]
  have hB2 : ∀ j, ∫ ω, B j ω ^ 2 = k2 ^ 2 * (s2 ^ 2 * ∑ i, dy i ^ 2) := by
    intro j
    simp only [hBdef]
    rw [second_moment_of_cross (fun i => W2 i j) (fun i => dy i * k2) s2 (fun i => hW2 i j) (fun i i' => by
      have := hcross (i, j) (i', j)
      simp only [Prod.mk.injEq, and_true] at this
      exact this)]
    simp only [mul_pow, ← Finset.sum_mul]
    ring
  have hA2 : ∀ j, ∫ ω, A j ω ^ 2 = s1 ^ 2 / 2 := fun j =>
    masked_second_moment_of_symmetric k1 s1 (W1 j) x l (hW1 j) (hind1 j) (hvar1 j) (hsym1 j) (hnz j)
  have key := second_moment_indep_uncorrelated A B hA hB hAB hunc
  simp only [linear_apply, linearT_apply, Ops.reluVjp_real]
  calc ∫ ω, ((∑ j, (if 0 < (∑ l', W1 j l' ω * x l') * k1 then (∑ i, dy i * W2 i j ω) * k2 else 0)
          * W1 j l ω) * k1) ^ 2
      = ∫ ω, k1 ^ 2 * (∑ j, A j ω * B j ω) ^ 2 := by
        congr 1; ext ω
        have : ∀ j, (if 0 < (∑ l', W1 j l' ω * x l') * k1 then (∑ i, dy i * W2 i j ω) * k2 else 0) * W1 j l ω
            = A j ω * B j ω := by
          intro j
          simp only [hAdef, hBdef]
          rw [show (∑ i, W2 i j ω * (dy i * k2)) = (∑ i, dy i * W2 i j ω) * k2 by
            rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring]
          split_ifs <;> ring
        rw [Finset.sum_congr rfl fun j _ => this j]
        ring
    _ = k1 ^ 2 * ∑ j, (s1 ^ 2 / 2) * (k2 ^ 2 * (s2 ^ 2 * ∑ i, dy i ^ 2)) := by
        rw [integral_const_mul, key]
        exact congrArg _ (Finset.sum_congr rfl fun j _ => by rw [hA2 j, hB2 j])
    _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

/-! ### Residual stack over depth -/

theorem residual_depth_bound_scaling_holds : residual_depth_bound_scaling := by
  intro N D φ β ς hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

/-- The depth-scaled stack's second moment, L ≥ 1 uncorrelated mean-zero branches (`residual_forward_identity_holds`):
    x0² + L^(1-2α) c² m, m the branches' mean second moment. -/
theorem residual_depth_stack_eq {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (c α x0 : ℝ) (b : Fin L → Ω → ℝ) (hL2 : ∀ l, MemLp (b l) 2)
    (horth : ∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0) (hmean : ∀ l, ∫ ω, b l ω = 0) (hL : 1 ≤ L) :
    ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2
      = x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * ((∑ l, ∫ ω, (b l ω) ^ 2) / L)) := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  rw [residual_forward_identity_holds L (c * (L : ℝ) ^ (-α)) x0 b hL2 horth hmean, mul_pow, rpow_sq_eq hLpos,
    show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos, Real.rpow_one]
  field_simp

theorem residual_depth_bound_identity_holds : residual_depth_bound_identity := by
  have hmid : ∀ (L : ℕ) (t : ℝ) (m : Fin L → ℝ), 1 ≤ L → (∀ l, t ≤ m l) → t ≤ (∑ l, m l) / L := by
    intro L t m hL h
    rw [le_div_iff₀ (Nat.cast_pos.mpr (by omega))]
    simpa [mul_comm] using Finset.card_nsmul_le_sum Finset.univ m t fun l _ => h l
  refine ⟨?_, ?_, ?_⟩
  · intro Ω _ _ L c α x0 slo shi b hL2 horth hmean hband hL
    have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
    have hlo := hmid L _ _ hL fun l => (hband l).1
    have hhi : (∑ l, ∫ ω, (b l ω) ^ 2) / L ≤ shi ^ 2 := by
      rw [div_le_iff₀ hLpos]
      simpa [mul_comm] using Finset.sum_le_card_nsmul Finset.univ _ (shi ^ 2) fun l _ => (hband l).2
    have hp : 0 ≤ (L : ℝ) ^ (1 - 2 * α) := Real.rpow_nonneg hLpos.le _
    have hc : 0 ≤ c ^ 2 := sq_nonneg c
    rw [residual_depth_stack_eq L c α x0 b hL2 horth hmean hL]
    have hup : x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * ((∑ l, ∫ ω, (b l ω) ^ 2) / L))
        ≤ x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * shi ^ 2) := by gcongr
    refine ⟨by gcongr, hup, fun hα => hup.trans ?_⟩
    have h1 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
    have h2 : 0 ≤ c ^ 2 * shi ^ 2 := by positivity
    nlinarith
  · -- α < 1/2: the stack's second moment exceeds every bound from some depth on
    intro c α x0 slo M hα hcs
    have hcs2 : 0 < c ^ 2 * slo ^ 2 := by
      rw [← mul_pow]; exact lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hcs))
    have ht := (tendsto_rpow_atTop (show (0 : ℝ) < 1 - 2 * α by linarith)).comp tendsto_natCast_atTop_atTop
    obtain ⟨L0, hL0⟩ := Filter.eventually_atTop.mp (ht.eventually_gt_atTop ((M - x0 ^ 2) / (c ^ 2 * slo ^ 2)))
    refine ⟨max L0 1, ?_⟩
    intro Ω _ _ L b hL2 horth hmean hlow hL
    have hL1 := le_of_max_le_right hL
    have hlo := hmid L _ _ hL1 hlow
    have hp : 0 ≤ (L : ℝ) ^ (1 - 2 * α) := Real.rpow_nonneg (Nat.cast_nonneg L) _
    have hmono : (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * slo ^ 2)
        ≤ (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * ((∑ l, ∫ ω, (b l ω) ^ 2) / L)) := by gcongr
    rw [residual_depth_stack_eq L c α x0 b hL2 horth hmean hL1]
    have h := hL0 L (le_of_max_le_left hL)
    simp only [Function.comp] at h
    rw [div_lt_iff₀ hcs2] at h
    linarith
  · -- a band of fixed ratio K: two-sided within the factor K
    intro K s _ hK1 Ω _ _ L c α x0 b hL2 horth hmean hband hL
    have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
    have hlo := hmid L _ _ hL fun l => (hband l).1
    have hhi : (∑ l, ∫ ω, (b l ω) ^ 2) / L ≤ K * s ^ 2 := by
      rw [div_le_iff₀ hLpos]
      simpa [mul_comm] using Finset.sum_le_card_nsmul Finset.univ _ (K * s ^ 2) fun l _ => (hband l).2
    have hp : 0 ≤ (L : ℝ) ^ (1 - 2 * α) := Real.rpow_nonneg hLpos.le _
    have hc : 0 ≤ c ^ 2 := sq_nonneg c
    rw [residual_depth_stack_eq L c α x0 b hL2 horth hmean hL]
    have hup : x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * ((∑ l, ∫ ω, (b l ω) ^ 2) / L))
        ≤ x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * (K * s ^ 2)) := by gcongr
    refine ⟨by gcongr, hup.trans ?_⟩
    nlinarith [mul_nonneg (sub_nonneg.2 hK1) (sq_nonneg x0)]

theorem residual_stream_filtration_scaling_holds : residual_stream_filtration_scaling := by
  intro N ς φ D κ σ f g hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1
  · congr 1; ring
  · congr 1; ring

theorem residual_stream_filtration_identity_holds : residual_stream_filtration_identity := by
  intro Ω _ _ n a k s eps γ x0 W x heps hWm hind hL2 hrowi hmean hvar hx0 hrec
  -- the block: x ↦ x + a · linear k M (norm x)
  set G : (Fin n → ℝ) → Fin n → ℝ := fun v => Ops.rmsnormGain eps (fun _ => γ) v with hGdef
  have hGm : Measurable G := measurable_rmsnormGain n eps γ
  have hGj : ∀ j, Measurable (fun v => G v j) := fun j => (measurable_pi_apply j).comp hGm
  set C : ℝ := Real.sqrt (n * γ ^ 2) with hCdef
  have hC : 0 ≤ C := Real.sqrt_nonneg _
  have hGb : ∀ v j, |G v j| ≤ C := fun v j => Real.abs_le_sqrt (rmsnormGain_sq_le n eps γ heps v j)
  set F : (Fin n → ℝ) × (Fin n → Fin n → ℝ) → Fin n → ℝ :=
    fun q i => Ops.residualAdd (q.1 i) (Ops.linear k q.2 (G q.1) i) a with hFdef
  have hFm : Measurable F := by
    have hF : F = fun q i => q.1 i + a * ((∑ j, q.2 i j * G q.1 j) * k) := by
      funext q i; simp [hFdef, Ops.residualAdd, linear_apply]
    rw [hF]
    have hG1 : ∀ j, Measurable (fun q : (Fin n → ℝ) × (Fin n → Fin n → ℝ) => G q.1 j) :=
      fun j => (hGj j).comp measurable_fst
    refine Measurable.of_eval fun i => ?_
    refine ((measurable_pi_apply i).comp measurable_fst).add (Measurable.const_mul ?_ a)
    refine Measurable.mul_const ?_ k
    refine Finset.measurable_sum _ fun j _ => ?_
    have hW1 : Measurable (fun q : (Fin n → ℝ) × (Fin n → Fin n → ℝ) => q.2 i j) :=
      (measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)
    exact hW1.mul (hG1 j)
  have hrec' : ∀ l ω, x (l + 1) ω = F (x l ω, W l ω) := fun l ω => funext fun i => by rw [hrec l ω i]
  -- (i) the filtration argument: x_l depends on W_0 .. W_{l-1} only, so W_l is independent of it
  have hpast := measurable_past W x F hFm x0 hx0 hrec'
  have hindep : ∀ l, IndepFun (W l) (x l) := fun l => indepFun_of_past W hWm hind (x l) l (hpast l)
  have hxm : ∀ l, Measurable (x l) := fun l => (hpast l).mono (iSup₂_le fun j _ => (hWm j).comap_le) le_rfl
  -- square-integrability
  have hGx : ∀ l j, Measurable (fun ω => G (x l ω) j) := fun l j => (hGj j).comp (hxm l)
  have hGL2 : ∀ l j, MemLp (fun ω => G (x l ω) j) 2 := fun l j =>
    (memLp_const C).of_le (hGx l j).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      simp only [Real.norm_eq_abs, abs_of_nonneg hC]
      exact hGb _ _)
  have hWG : ∀ l i j, MemLp (fun ω => W l ω i j * G (x l ω) j) 2 := by
    intro l i j
    refine ((hL2 l i j).mul_const C).of_le (((hL2 l i j).aestronglyMeasurable).mul
      (hGx l j).aestronglyMeasurable) (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.norm_eq_abs, abs_mul, abs_of_nonneg hC]
    exact mul_le_mul_of_nonneg_left (hGb _ _) (abs_nonneg _)
  have hf : ∀ l i, MemLp (fun ω => (∑ j, W l ω i j * G (x l ω) j) * k) 2 :=
    fun l i => (memLp_finsetSum _ fun j _ => hWG l i j).mul_const k
  have hstep : ∀ l ω i, x (l + 1) ω i = x l ω i + a * ((∑ j, W l ω i j * G (x l ω) j) * k) := by
    intro l ω i
    rw [hrec l ω i]
    simp [Ops.residualAdd, linear_apply, hGdef]
  have hx2 : ∀ l i, MemLp (fun ω => x l ω i) 2 := by
    intro l
    induction l with
    | zero => intro i; simp_rw [hx0]; exact memLp_const _
    | succ l ih =>
      intro i
      simp_rw [hstep l]
      exact (ih i).add ((hf l i).const_mul a)
  have hGxL : ∀ l j i, MemLp (fun ω => G (x l ω) j * x l ω i) 2 := by
    intro l j i
    refine ((hx2 l i).const_mul C).of_le ((hGx l j).aestronglyMeasurable.mul (hx2 l i).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.norm_eq_abs, abs_mul, abs_of_nonneg hC]
    exact mul_le_mul_of_nonneg_right (hGb _ _) (abs_nonneg _)
  -- E[W_ij (G_j x_i)] = 0: W_l is independent of the stream and mean zero
  have hzero : ∀ l i j, ∫ ω, W l ω i j * (G (x l ω) j * x l ω i) = 0 := by
    intro l i j
    have hφ : Measurable (fun M : Fin n → Fin n → ℝ => M i j) :=
      (measurable_pi_apply j).comp (measurable_pi_apply i)
    have hψ : Measurable (fun v : Fin n → ℝ => G v j * v i) := (hGj j).mul (measurable_pi_apply i)
    have hI : IndepFun (fun ω => W l ω i j) (fun ω => G (x l ω) j * x l ω i) := (hindep l).comp hφ hψ
    rw [hI.integral_fun_mul_eq_mul_integral (hL2 l i j).aestronglyMeasurable
      (hGxL l j i).aestronglyMeasurable, hmean l i j, zero_mul]
  -- (ii) the branch is uncorrelated with the stream
  have hcorr : ∀ l i, ∫ ω, x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k) = 0 := by
    intro l i
    have hint : ∀ j, Integrable (fun ω => W l ω i j * (G (x l ω) j * x l ω i)) :=
      fun j => (hL2 l i j).integrable_mul (hGxL l j i)
    calc ∫ ω, x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k)
        = ∫ ω, ∑ j, k * (W l ω i j * (G (x l ω) j * x l ω i)) := by
          congr 1; ext ω
          rw [Finset.sum_mul, Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by ring
      _ = 0 := by
          rw [integral_finsetSum _ fun j _ => (hint j).const_mul k]
          exact Finset.sum_eq_zero fun j _ => by rw [integral_const_mul, hzero l i j, mul_zero]
  -- E[f_i²] = k² s² Σ_j E[G_j²]: the per-op lemma with the random input G(x_l), independent of W_l's row
  have hf2 : ∀ l i, ∫ ω, ((∑ j, W l ω i j * G (x l ω) j) * k) ^ 2
      = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, G (x l ω) j ^ 2) := by
    intro l i
    have hψ : Measurable (fun M : Fin n → Fin n → ℝ => M i) := measurable_pi_apply i
    have hI : IndepFun (fun ω j => G (x l ω) j) (fun ω j => W l ω i j) := (hindep l).symm.comp hGm hψ
    have key := second_moment_indep_uncorrelated (fun j ω => G (x l ω) j) (fun j ω => W l ω i j) (hGL2 l)
      (hL2 l i) hI (uncorrelated_of_iIndep _ (hL2 l i) (hrowi l i) (hmean l i))
    calc ∫ ω, ((∑ j, W l ω i j * G (x l ω) j) * k) ^ 2
        = ∫ ω, k ^ 2 * (∑ j, G (x l ω) j * W l ω i j) ^ 2 := by
          congr 1; ext ω
          rw [Finset.sum_congr rfl fun j _ => mul_comm (W l ω i j) _]
          ring
      _ = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, G (x l ω) j ^ 2) := by
          rw [integral_const_mul, key]
          simp only [hvar l i]
          rw [← Finset.sum_mul]
          ring
  -- (iii) the one-step identity for the mean square
  have hms : ∀ l, ∫ ω, Ops.meanSquare n (x (l + 1) ω)
      = (∫ ω, Ops.meanSquare n (x l ω))
        + a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * ∫ ω, Ops.meanSquare n (G (x l ω))))) := by
    intro l
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_div, integral_div,
      integral_finsetSum _ fun i _ => (hx2 (l + 1) i).integrable_sq,
      integral_finsetSum _ fun i _ => (hx2 l i).integrable_sq,
      integral_finsetSum _ fun j _ => (hGL2 l j).integrable_sq]
    have hi : ∀ i, ∫ ω, x (l + 1) ω i ^ 2
        = (∫ ω, x l ω i ^ 2) + a ^ 2 * (k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, G (x l ω) j ^ 2)) := by
      intro i
      simp_rw [hstep l]
      have h1 : Integrable (fun ω => x l ω i ^ 2) := (hx2 l i).integrable_sq
      have h2 : Integrable (fun ω => (2 * a) * (x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k))) :=
        ((hx2 l i).integrable_mul (hf l i)).const_mul _
      have h3 : Integrable (fun ω => a ^ 2 * ((∑ j, W l ω i j * G (x l ω) j) * k) ^ 2) :=
        (hf l i).integrable_sq.const_mul _
      have h12 : Integrable (fun ω => x l ω i ^ 2 + (2 * a) * (x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k))) :=
        h1.add h2
      calc ∫ ω, (x l ω i + a * ((∑ j, W l ω i j * G (x l ω) j) * k)) ^ 2
          = ∫ ω, (x l ω i ^ 2 + (2 * a) * (x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k)))
              + a ^ 2 * ((∑ j, W l ω i j * G (x l ω) j) * k) ^ 2 := by
            congr 1; ext ω; ring
        _ = _ := by
            rw [integral_add h12 h3, integral_add h1 h2, integral_const_mul, integral_const_mul,
              hcorr l i, hf2 l i]
            ring
    simp only [hi]
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn; simp
    · have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      field_simp
  -- (iv) the bound, by induction over depth: E[ms(norm x)] ≤ γ²
  have hbound : ∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2)))) := by
    intro L
    induction L with
    | zero => simp [hx0]
    | succ L ih =>
      rw [hms L]
      have hG : ∫ ω, Ops.meanSquare n (G (x L ω)) ≤ γ ^ 2 := by
        calc ∫ ω, Ops.meanSquare n (G (x L ω)) ≤ ∫ _ω : Ω, γ ^ 2 :=
              integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => Ops.meanSquare_nonneg _ _)
                (integrable_const _) (Filter.Eventually.of_forall fun ω =>
                  meanSquare_rmsnormGain_le n eps γ heps (x L ω))
          _ = γ ^ 2 := by simp
      have hc : 0 ≤ a ^ 2 * (k ^ 2 * (s ^ 2 * (n : ℝ))) := by positivity
      have := mul_le_mul_of_nonneg_left hG hc
      push_cast
      nlinarith
  refine ⟨hx2, hindep, fun l => ?_, fun l => ?_, hbound, ?_, ?_⟩
  · have h0 : ∫ ω, ∑ i, x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k) = 0 := by
      have hint : ∀ i, Integrable (fun ω => x l ω i * ((∑ j, W l ω i j * G (x l ω) j) * k)) :=
        fun i => (hx2 l i).integrable_mul (hf l i)
      rw [integral_finsetSum _ fun i _ => hint i]
      exact Finset.sum_eq_zero fun i _ => hcorr l i
    simpa [linear_apply, hGdef] using h0
  · exact hms l
  · -- (v) CompleteP's a = c L^-α with α ≥ 1/2: L a² = c² L^(1-2α) ≤ c²
    intro L c α hL hα ha
    have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
    have hpow : (L : ℝ) * a ^ 2 = (L : ℝ) ^ (1 - 2 * α) * c ^ 2 := by
      rw [ha, mul_pow, rpow_sq_eq hLpos, show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos,
        Real.rpow_one]
      ring
    have h1 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
    have hc : 0 ≤ c ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2))) := by positivity
    calc ∫ ω, Ops.meanSquare n (x L ω)
        ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2)))) := hbound L
      _ = Ops.meanSquare n x0 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2)))) := by
          rw [← mul_assoc, hpow]; ring
      _ ≤ _ := by nlinarith
  · -- (vi) eps = 0 and a.s. nonzero streams: the norm's output has mean square exactly γ², so (iv) is an equality
    intro heps0 hnz L
    have hG : ∀ l, ∫ ω, Ops.meanSquare n (G (x l ω)) = γ ^ 2 := by
      intro l
      rw [integral_congr_ae ((hnz l).mono fun ω hω => (show Ops.meanSquare n (G (x l ω)) = γ ^ 2 by
        simp only [hGdef]; rw [heps0]; exact meanSquare_rmsnormGain_of_ne_zero n γ (x l ω) hω))]
      simp
    induction L with
    | zero => simp [hx0]
    | succ L ih =>
      rw [hms L, ih, hG L]
      push_cast
      ring

/-! ### Non-vacuity: the claims' hypotheses all hold at once for Gaussian init on a concrete space -/

/-- Gaussian init of the two-layer net: iid N(0, v1) entries of W1 (indexed by (j, l)) and iid N(0, v2) entries of
    W2 (indexed by (i, j)), on the product of the two coordinate spaces. -/
noncomputable def mlpGaussianInit (n m p : ℕ) (v1 v2 : NNReal) :
    Measure ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) :=
  (Measure.pi fun _ => gaussianReal 0 v1).prod (Measure.pi fun _ => gaussianReal 0 v2)

instance (n m p : ℕ) (v1 v2 : NNReal) : IsProbabilityMeasure (mlpGaussianInit n m p v1 v2) := by
  unfold mlpGaussianInit; infer_instance

/-- Under `mlpGaussianInit` the entries of each matrix are independent Gaussians and the two matrices are
    independent. -/
theorem mlpGaussianInit_facts (n m p : ℕ) (v1 v2 : NNReal) :
    (iIndepFun (fun q (ω : (Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) => ω.1 q) (mlpGaussianInit n m p v1 v2) ∧
      ∀ q, HasLaw (fun (ω : (Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) => ω.1 q) (gaussianReal 0 v1)
        (mlpGaussianInit n m p v1 v2)) ∧
    (iIndepFun (fun q (ω : (Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) => ω.2 q) (mlpGaussianInit n m p v1 v2) ∧
      ∀ q, HasLaw (fun (ω : (Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) => ω.2 q) (gaussianReal 0 v2)
        (mlpGaussianInit n m p v1 v2)) ∧
    IndepFun (fun (ω : (Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) (i : Fin p) (j : Fin m) => ω.2 (i, j))
      (fun ω (j : Fin m) (l : Fin n) => ω.1 (j, l)) (mlpGaussianInit n m p v1 v2) := by
  refine ⟨coords_of_map_eq_pi (fun ω : ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) => ω.1) measurable_fst _ ?_, coords_of_map_eq_pi (fun ω : ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) => ω.2) measurable_snd _ ?_,
    ?_⟩
  · rw [mlpGaussianInit, Measure.map_fst_prod, measure_univ, one_smul]
  · rw [mlpGaussianInit, Measure.map_snd_prod, measure_univ, one_smul]
  · have hX : Measurable (fun (a : Fin m × Fin n → ℝ) (j : Fin m) (l : Fin n) => a (j, l)) := by fun_prop
    have hY : Measurable (fun (b : Fin p × Fin m → ℝ) (i : Fin p) (j : Fin m) => b (i, j)) := by fun_prop
    exact (indepFun_prod (μ := Measure.pi fun _ => gaussianReal 0 v1) (ν := Measure.pi fun _ => gaussianReal 0 v2)
      hX hY).symm

private theorem pair_right_injective {α β : Type*} (a : α) : Function.Injective (fun b : β => (a, b)) :=
  fun _ _ h => by simpa using h

/-- Non-vacuity of `mlp_init_forward`: on `mlpGaussianInit` (iid N(0, v1) / N(0, v2) entries) all its hypotheses
    hold (with s1² = v1, s2² = v2), so E[y_i²] = k2² v2 m k1² v1 |x|² / 2. -/
theorem mlp_init_forward_gaussian (n m p : ℕ) (v1 v2 : NNReal) (k1 k2 : ℝ) (x : Fin n → ℝ) (i : Fin p) :
    ∫ ω, (Ops.linear k2 (fun i' j => ω.2 (i', j))
        (fun j => Ops.relu (Ops.linear k1 (fun j' l => ω.1 (j', l)) x j)) i) ^ 2 ∂(mlpGaussianInit n m p v1 v2)
      = k2 ^ 2 * ((v2 : ℝ) * ((m : ℝ) * (k1 ^ 2 * ((v1 : ℝ) * ∑ l, x l ^ 2) * (1 / 2)))) := by
  obtain ⟨⟨hi1, hl1⟩, ⟨hi2, hl2⟩, hI⟩ := mlpGaussianInit_facts n m p v1 v2
  let ms : MeasureSpace ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) := ⟨mlpGaussianInit n m p v1 v2⟩
  have hprob : @IsProbabilityMeasure ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) _ (@volume ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms) :=
    (inferInstance : IsProbabilityMeasure (mlpGaussianInit n m p v1 v2))
  have hrow1 : ∀ j, iIndepFun (fun l (ω : ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ))) => ω.1 (j, l)) (mlpGaussianInit n m p v1 v2) :=
    fun j => hi1.precomp (pair_right_injective j)
  have hrow2 : ∀ i', iIndepFun (fun j (ω : ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ))) => ω.2 (i', j)) (mlpGaussianInit n m p v1 v2) :=
    fun i' => hi2.precomp (pair_right_injective i')
  have G1 := fun j => @gaussian_row_hypotheses ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms hprob n v1 k1 (fun l ω => ω.1 (j, l)) x
    (fun l => hl1 (j, l)) (hrow1 j)
  have G2 := fun i' => @gaussian_row_hypotheses ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms hprob m v2 0 (fun j ω => ω.2 (i', j)) (fun _ => 0)
    (fun j => hl2 (i', j)) (hrow2 i')
  have hthm : mlp_init_forward_identity := mlp_init_forward_identity_holds
  unfold mlp_init_forward_identity at hthm
  have key := @hthm ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms hprob n m p k1 k2 (Real.sqrt v1) (Real.sqrt v2) (fun j l ω => ω.1 (j, l))
    (fun i' j ω => ω.2 (i', j)) x i (fun j l => (G1 j).1 l) hrow1 (fun j l => (G1 j).2.1 l)
    (fun j l => by rw [Real.sq_sqrt v1.coe_nonneg]; exact (G1 j).2.2.1 l) (fun j l => (G1 j).2.2.2.1 l)
    (fun i' j => (G2 i').1 j) hrow2 (fun i' j => (G2 i').2.1 j)
    (fun i' j => by rw [Real.sq_sqrt v2.coe_nonneg]; exact (G2 i').2.2.1 j) hI
  rw [Real.sq_sqrt v1.coe_nonneg, Real.sq_sqrt v2.coe_nonneg] at key
  exact key.2.2

/-- Non-vacuity of `mlp_init_backward`: on `mlpGaussianInit` all its hypotheses hold (for v1 ≠ 0, k1 ≠ 0, x ≠ 0
    every pre-activation `Ops.linear k1 W1 x j` is a.s. nonzero), so E[dx_l²] = k1² v1 m / 2 · k2² v2 |dy|². -/
theorem mlp_init_backward_gaussian (n m p : ℕ) (v1 v2 : NNReal) (k1 k2 : ℝ) (x : Fin n → ℝ) (dy : Fin p → ℝ)
    (l : Fin n) (hv1 : v1 ≠ 0) (hk1 : k1 ≠ 0) (hx : x ≠ 0) :
    (∀ j, ∀ᵐ ω ∂(mlpGaussianInit n m p v1 v2), Ops.linear k1 (fun j' l' => ω.1 (j', l')) x j ≠ 0) ∧
    ∫ ω, (Ops.linearT k1 (fun j l' => ω.1 (j, l'))
        (fun j => Ops.reluVjp (Ops.linearT k2 (fun i j' => ω.2 (i, j')) dy j)
          (Ops.linear k1 (fun j' l' => ω.1 (j', l')) x j)) l) ^ 2 ∂(mlpGaussianInit n m p v1 v2)
      = k1 ^ 2 * ((v1 : ℝ) * ((m : ℝ) * (1 / 2))) * (k2 ^ 2 * ((v2 : ℝ) * ∑ i, dy i ^ 2)) := by
  obtain ⟨⟨hi1, hl1⟩, ⟨hi2, hl2⟩, hI⟩ := mlpGaussianInit_facts n m p v1 v2
  let ms : MeasureSpace ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) := ⟨mlpGaussianInit n m p v1 v2⟩
  have hprob : @IsProbabilityMeasure ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) _ (@volume ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms) :=
    (inferInstance : IsProbabilityMeasure (mlpGaussianInit n m p v1 v2))
  have hrow1 : ∀ j, iIndepFun (fun l (ω : ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ))) => ω.1 (j, l)) (mlpGaussianInit n m p v1 v2) :=
    fun j => hi1.precomp (pair_right_injective j)
  have hrow2 : ∀ i', iIndepFun (fun j (ω : ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ))) => ω.2 (i', j)) (mlpGaussianInit n m p v1 v2) :=
    fun i' => hi2.precomp (pair_right_injective i')
  have G1 := fun j => @gaussian_row_hypotheses ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms hprob n v1 k1 (fun l ω => ω.1 (j, l)) x
    (fun l => hl1 (j, l)) (hrow1 j)
  have G2 := fun i' => @gaussian_row_hypotheses ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms hprob m v2 0 (fun j ω => ω.2 (i', j)) (fun _ => 0)
    (fun j => hl2 (i', j)) (hrow2 i')
  have hnz : ∀ j, ∀ᵐ ω ∂(mlpGaussianInit n m p v1 v2), Ops.linear k1 (fun j' l' => ω.1 (j', l')) x j ≠ 0 := by
    intro j
    have := (G1 j).2.2.2.2 hv1 hk1 hx
    simp only [linear_apply]
    exact this
  refine ⟨hnz, ?_⟩
  have hthm : mlp_init_backward_identity := mlp_init_backward_identity_holds
  unfold mlp_init_backward_identity at hthm
  have key := @hthm ((Fin m × Fin n → ℝ) × (Fin p × Fin m → ℝ)) ms hprob n m p k1 k2 (Real.sqrt v1) (Real.sqrt v2) (fun j l ω => ω.1 (j, l))
    (fun i' j ω => ω.2 (i', j)) x dy l (fun j l => (G1 j).1 l) hrow1
    (fun j l => by rw [Real.sq_sqrt v1.coe_nonneg]; exact (G1 j).2.2.1 l) (fun j l => (G1 j).2.2.2.1 l) hnz
    (fun i' j => (G2 i').1 j) hi2 (fun i' j => (G2 i').2.1 j)
    (fun i' j => by rw [Real.sq_sqrt v2.coe_nonneg]; exact (G2 i').2.2.1 j) hI
  rw [Real.sq_sqrt v1.coe_nonneg, Real.sq_sqrt v2.coe_nonneg] at key
  exact key

/-- Gaussian init of the residual stream's weights: W_l has iid N(0, v) entries (indexed by (i, j)) and the W_l are
    independent over l (an infinite product measure over ℕ). -/
noncomputable def streamGaussianInit (n : ℕ) (v : NNReal) : Measure (ℕ → (Fin n × Fin n → ℝ)) :=
  Measure.infinitePi fun _ => Measure.pi fun _ => gaussianReal 0 v

instance (n : ℕ) (v : NNReal) : IsProbabilityMeasure (streamGaussianInit n v) := by
  unfold streamGaussianInit; infer_instance

/-- The pre-norm residual stream of `residual_stream_filtration` on the space of `streamGaussianInit`:
    x_0 = x0, x_{l+1} = x_l + a · linear k W_l (rmsnormGain eps γ x_l) with (W_l)_ij = ω l (i, j). -/
noncomputable def gaussianStream (n : ℕ) (a k eps γ : ℝ) (x0 : Fin n → ℝ) :
    ℕ → (ℕ → (Fin n × Fin n → ℝ)) → Fin n → ℝ
  | 0 => fun _ => x0
  | l + 1 => fun ω i => Ops.residualAdd (gaussianStream n a k eps γ x0 l ω i)
      (Ops.linear k (fun i' j => ω l (i', j)) (Ops.rmsnormGain eps (fun _ => γ) (gaussianStream n a k eps γ x0 l ω)) i) a

/-- Non-vacuity of `residual_stream_filtration`: on `streamGaussianInit` (independent Gaussian weight matrices) all
    its hypotheses hold with s² = v, so the stream is square-integrable, W_l is independent of x_l, and the depth
    bound holds (uniformly in depth for a = c L^-α, α ≥ 1/2). -/
theorem residual_stream_filtration_gaussian (n : ℕ) (v : NNReal) (a k eps γ : ℝ) (x0 : Fin n → ℝ)
    (heps : 0 ≤ eps) :
    (∀ l i, MemLp (fun ω => gaussianStream n a k eps γ x0 l ω i) 2 (streamGaussianInit n v)) ∧
    (∀ l, IndepFun (fun (ω : ℕ → (Fin n × Fin n → ℝ)) (i j : Fin n) => ω l (i, j))
      (gaussianStream n a k eps γ x0 l) (streamGaussianInit n v)) ∧
    (∀ L : ℕ, ∫ ω, Ops.meanSquare n (gaussianStream n a k eps γ x0 L ω) ∂(streamGaussianInit n v)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k ^ 2 * ((v : ℝ) * ((n : ℝ) * γ ^ 2))))) ∧
    (∀ (L : ℕ) (c α : ℝ), 1 ≤ L → 1 / 2 ≤ α → a = c * (L : ℝ) ^ (-α) →
      ∫ ω, Ops.meanSquare n (gaussianStream n a k eps γ x0 L ω) ∂(streamGaussianInit n v)
        ≤ Ops.meanSquare n x0 + c ^ 2 * (k ^ 2 * ((v : ℝ) * ((n : ℝ) * γ ^ 2)))) := by
  let ms : MeasureSpace (ℕ → (Fin n × Fin n → ℝ)) := ⟨streamGaussianInit n v⟩
  have hprob : @IsProbabilityMeasure (ℕ → (Fin n × Fin n → ℝ)) _ (@volume (ℕ → (Fin n × Fin n → ℝ)) ms) :=
    (inferInstance : IsProbabilityMeasure (streamGaussianInit n v))
  set W : ℕ → (ℕ → (Fin n × Fin n → ℝ)) → Fin n → Fin n → ℝ := fun l ω i j => ω l (i, j) with hWdef
  have hWm : ∀ l, Measurable (W l) := fun l => by simp only [hWdef]; fun_prop
  have hX : ∀ l : ℕ, Measurable (fun (a : Fin n × Fin n → ℝ) (i j : Fin n) => a (i, j)) := fun _ => by fun_prop
  have hind : iIndepFun W (streamGaussianInit n v) := iIndepFun_infinitePi hX
  have hcoord : ∀ l, iIndepFun (fun q (ω : (ℕ → (Fin n × Fin n → ℝ))) => ω l q) (streamGaussianInit n v) ∧
      ∀ q, HasLaw (fun (ω : (ℕ → (Fin n × Fin n → ℝ))) => ω l q) (gaussianReal 0 v) (streamGaussianInit n v) := fun l =>
    coords_of_map_eq_pi (μ := streamGaussianInit n v) (fun ω : (ℕ → (Fin n × Fin n → ℝ)) => ω l) (measurable_pi_apply l) _
      (Measure.infinitePi_map_eval _ l)
  have hrow : ∀ l i, iIndepFun (fun j (ω : (ℕ → (Fin n × Fin n → ℝ))) => W l ω i j) (streamGaussianInit n v) :=
    fun l i => (hcoord l).1.precomp (pair_right_injective i)
  have G := fun l i => @gaussian_row_hypotheses (ℕ → (Fin n × Fin n → ℝ)) ms hprob n v 0 (fun j ω => W l ω i j) (fun _ => 0)
    (fun j => (hcoord l).2 (i, j)) (hrow l i)
  have hthm : residual_stream_filtration_identity := residual_stream_filtration_identity_holds
  unfold residual_stream_filtration_identity at hthm
  have key := @hthm (ℕ → (Fin n × Fin n → ℝ)) ms hprob n a k (Real.sqrt v) eps γ x0 W (gaussianStream n a k eps γ x0) heps hWm hind
    (fun l i j => (G l i).1 j) hrow (fun l i j => (G l i).2.1 j)
    (fun l i j => by rw [Real.sq_sqrt v.coe_nonneg]; exact (G l i).2.2.1 j) (fun _ => rfl) (fun _ _ _ => rfl)
  rw [Real.sq_sqrt v.coe_nonneg] at key
  exact ⟨key.1, key.2.1, key.2.2.2.2.1, key.2.2.2.2.2.1⟩

/-! ### Round 3: deep MLP and residual streams with MLP / attention branches (`Proofs/Composition3/`) -/

theorem deep_mlp_init_identity_holds : deep_mlp_init_identity := Comp3.deep_mlp_init_holds

theorem residual_mlp_stream_identity_holds : residual_mlp_stream_identity := Comp3.residual_mlp_stream_holds

theorem residual_attention_stream_identity_holds : residual_attention_stream_identity :=
  Comp3.residual_attention_stream_holds

end TensorEngine
