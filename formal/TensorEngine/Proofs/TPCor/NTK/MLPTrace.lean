import Mathlib.Analysis.Calculus.FDeriv.Pow
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.CLT.GramSingle
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.Proofs.Programs.Training.Step
import TensorEngine.Proofs.TPCor.NTK.Initialization
import TensorEngine.Proofs.TPCor.NTK.MLPModel

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs
open Programs.NoRank.Initial (Draw)

variable {d b : ℕ} (L : ℕ) (x : Fin b → Fin d → ℝ)

abbrev seeds (L d : ℕ) := d + L + 2

/-- The seed and physical matrix slots give exactly the trained parameters, also at L = 0. -/
def unpack {n : ℕ} (q : Draw L (seeds L d) n) : Param L d n → ℝ
  | .inl (i,j) => q.1 i ⟨j, by
      unfold seeds
      omega⟩
  | .inr (.inl (m,i,j)) => q.2 (m,i,j)
  | .inr (.inr (.inl (s,i))) => q.1 i ⟨d + s, by
      unfold seeds
      omega⟩
  | .inr (.inr (.inr i)) => q.1 i (Fin.last (d + L + 1))

def preRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  eg u (d + j) + if j = 0 then Training.hinit (x a) (fun i => eg u i)
    else eg u (seeds L d + (j - 1) * b + a)

def upstreamRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  if j = L then eg u (d + L + 1) else eg u (seeds L d + L * b + (L - 1 - j) * b + a)

def activationRead (φ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  φ (preRead L x j a u)

def adjointRead (Dφ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  Dφ (preRead L x j a u) * upstreamRead L j a u

def layerIndex (b t : ℕ) := if t < L * b then t / b else L - 1 - (t - L * b) / b

def gate (φ Dφ : ℝ → ℝ) (t : ℕ) (u : Fin (seeds L d + t) → ℝ) : ℝ :=
  if ha : t % b < b then
    let a : Fin b := ⟨t % b, ha⟩
    let j := layerIndex L b t
    if t < L * b then activationRead L x φ j a u
    else if t < 2 * (L * b) then adjointRead L x Dφ (j + 1) a u
    else 0
  else 0

variable {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ)

include h in
theorem gate_regular (t : ℕ) :
    let regular := fun f : (Fin (seeds L d + t) → ℝ) → ℝ => Measurable f ∧ Programs.Measurable.PolyBounded f
    regular (gate L x φ Dφ t) ∧ ∀ j ≤ L, ∀ a : Fin b,
      regular (activationRead L x φ j a) ∧ regular (adjointRead L x Dφ j a) := by
  sorry

def trace : RowProgram L (seeds L d) where
  mat t := ⟨layerIndex L b t % (L + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
  tr t := decide (L * b ≤ t ∧ t < 2 * (L * b))
  σ := fun _ => 1
  φ := gate L x φ Dφ
  borel := fun t => (gate_regular L x h t).1.1
  μ := 0
  S := 1
  psd := Matrix.PosSemidef.one

local notation "P" => trace L x h
local notation "k₀" => 2 * (L * b)

theorem unpack_law (n : ℕ) : MeasurePreserving (unpack (d := d) L (n := n))
    (IV.ivLaw L n (0 : Fin (seeds L d) → ℝ) 1) (stdG (Param L d n)) := by
  sorry

theorem trace_backprop :
    (P).BackpropLike (fun i => decide (i.val = d + L + 1)) k₀ := by
  sorry

theorem trace_execution {n : ℕ} (q : Draw L (seeds L d) n) (s : ℕ) (hs : s ≤ L)
    (a : Fin b) (i : Fin n) :
    let u := (P).row k₀ q i
    preRead L x s a u = pre φ (unpack L q) (x a) s i ∧
    adjointRead L x Dφ s a u = delta φ Dφ (unpack L q) (x a) (L - s) i := by
  sorry

/-- The forward preactivations use the preceding activation Gram and the shared bias [M:220-227]. -/
theorem forward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) =
      cov φ x (s + 1) i j := by
  sorry

/-- Independent forward and reverse Gaussian classes factor each derivative pairing [M:247-258,F:179-189]. -/
theorem backward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u =>
      adjointRead L x Dφ s i u * adjointRead L x Dφ s j u) = backwardCov φ Dφ x L (L - s) i j := by
  sorry

/-- At zero input, only the matching hidden bias changes the corresponding feature. -/
private lemma quadratic_bias_gradient {n : ℕ} (w : Param 0 1 n → ℝ) (i : Fin n) :
    gradient (output (fun z => z ^ 2)) w (0 : Fin 1 → ℝ) (.inr (.inr (.inl (0, i)))) =
      (2 * w (.inr (.inr (.inl (0, i)))) * reader w i) / Real.sqrt n := by
  let R (j : Fin n) : (Param 0 1 n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (.inr (.inr (.inr j)))
  let B (j : Fin n) : (Param 0 1 n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (.inr (.inr (.inl (0, j))))
  have hout : (fun u : Param 0 1 n → ℝ => output (fun z => z ^ 2) u (0 : Fin 1 → ℝ)) =
      fun u => (Real.sqrt n)⁻¹ * ∑ j, R j u * (B j u) ^ 2 := by
    funext u
    simp [output, pre, Training.hid_apply, bias, reader, CLT.readout, R, B, div_eq_mul_inv, mul_comm]
  have hR (j : Fin n) : HasFDerivAt (R j) (R j) w := (R j).hasFDerivAt
  have hB (j : Fin n) : HasFDerivAt (B j) (B j) w := (B j).hasFDerivAt
  have hsum := HasFDerivAt.fun_sum (u := Finset.univ) (fun j _ => (hR j).fun_mul ((hB j).pow 2))
  have hD := hsum.const_mul ((Real.sqrt n)⁻¹)
  rw [gradient, hout, hD.fderiv]
  have hread (j : Fin n) :
      (Pi.single (.inr (.inr (.inl (0, i))) : Param 0 1 n) (1 : ℝ)) (.inr (.inr (.inr j))) = 0 := by
    simp [Pi.single_apply]
  simp only [smul_apply, sum_apply,
    ContinuousLinearMap.add_apply, smul_eq_mul, R, B, ContinuousLinearMap.proj_apply, hread, mul_zero, add_zero]
  rw [Finset.sum_eq_single i]
  · simp [Pi.single_apply, reader, div_eq_mul_inv, two_nsmul] <;> ring
  · intro j _ hji
    simp [Pi.single_apply, hji, Ne.symm hji]
  · simp

/-- The bias and readout slots give iid row pairs for the fourth-moment bound. -/
private lemma quadratic_bias_rate :
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 0 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (0 : Fin 1 → ℝ)
        (.inr (.inr (.inl (0, i)))) ^ 2) 4 := by
  let slot (n : ℕ) (p : Fin n × Fin 2) : Param 0 1 n :=
    if p.2 = 0 then .inr (.inr (.inr p.1)) else .inr (.inr (.inl (0, p.1)))
  have hinj (n : ℕ) : Function.Injective (slot n) := by
    rintro ⟨i, j⟩ ⟨i', j'⟩ h
    fin_cases j <;> fin_cases j' <;> simpa [slot] using h
  let rows (n : ℕ) (w : Param 0 1 n → ℝ) (i : Fin n) (j : Fin 2) := w (slot n (i, j))
  have hm (n : ℕ) : Measurable (rows n) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (slot n (i, j))
  have hlaw (n : ℕ) : (stdG (Param 0 1 n)).map (rows n) = Limits.weightLaw n 2 := by
    let select (w : Param 0 1 n → ℝ) (p : Fin n × Fin 2) := w (slot n p)
    let nest (z : Fin n × Fin 2 → ℝ) (i : Fin n) (j : Fin 2) := z (i, j)
    have hs : Measurable select := measurable_pi_iff.2 fun p => measurable_pi_apply (slot n p)
    have ht : Measurable nest := measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (i, j)
    change (stdG (Param 0 1 n)).map (nest ∘ select) = _
    rw [← Measure.map_map ht hs, show (stdG (Param 0 1 n)).map select = _ from stdG_map_comp (hinj n)]
    exact Blocks.stdG_nested n 2
  let F (u : Fin 2 → ℝ) := 4 * (u 0 ^ 2 * u 1 ^ 2)
  have hF : Measurable F := by
    dsimp [F]
    fun_prop
  have hind : iIndepFun (fun j (u : Fin 2 → ℝ) => u j) (stdPi 2) :=
    iIndepFun_pi (X := fun _ (z : ℝ) => z) (fun _ => aemeasurable_id)
  have hp (k : ℕ) : IndepFun (fun u : Fin 2 → ℝ => u 0 ^ k) (fun u => u 1 ^ k) (stdPi 2) :=
    (hind.indepFun (by decide : (0 : Fin 2) ≠ 1)).comp (measurable_id.pow_const k) (measurable_id.pow_const k)
  have h8 (j : Fin 2) : Integrable (fun u : Fin 2 → ℝ => u j ^ 8) (stdPi 2) := by
    have hj := (memLp_id_gaussianReal (μ := 0) (v := 1) 8).comp_measurePreserving
      (measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) j)
    simpa only [Real.norm_eq_abs, Even.pow_abs (by decide : Even 8)] using
      hj.integrable_norm_pow (by norm_num : (8 : ℕ) ≠ 0)
  have hF4 : MemLp F 4 (stdPi 2) := by
    refine (memLp_norm_rpow_iff (q := 4) hF.aestronglyMeasurable (by simp) (by simp)).1 ?_
    rw [ENNReal.div_self (by simp) (by simp), memLp_one_iff_integrable]
    refine (((hp 8).integrable_mul (h8 0) (h8 1)).const_mul (4 ^ 4)).congr
      (Filter.Eventually.of_forall fun u => ?_)
    simp only [ENNReal.toReal_ofNat, Real.norm_eq_abs]
    have hu : 0 ≤ F u := by
      dsimp [F]
      positivity
    rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, abs_of_nonneg hu]
    dsimp [F]
    ring
  have hmean : (∫ u, F u ∂(stdPi 2)) = 4 := by
    have hsq (j : Fin 2) : (∫ u : Fin 2 → ℝ, u j ^ 2 ∂(stdPi 2)) = 1 := by
      rw [integral_stdPi_coord j (by fun_prop : Measurable fun z : ℝ => z ^ 2)]
      exact Limits.gaussAvg_sq 1
    have hmom := (hp 2).integral_mul_eq_mul_integral
      ((measurable_pi_apply (0 : Fin 2)).pow_const 2).aestronglyMeasurable
      ((measurable_pi_apply (1 : Fin 2)).pow_const 2).aestronglyMeasurable
    dsimp only [F]
    rw [integral_const_mul, show (∫ u : Fin 2 → ℝ, u 0 ^ 2 * u 1 ^ 2 ∂(stdPi 2)) = _ from hmom]
    simp only [hsq, mul_one]
  have hLLN : Rate.CvI Rate.InvSqRate (fun n => Limits.weightLaw n 2)
      (fun n (u : Fin n → Fin 2 → ℝ) => (∑ i, F (u i)) / n) 4 := by
    intro ε hε
    obtain ⟨C, -, hC⟩ := Rate.lln_pi_fourth_le (stdPi 2) hF4 hε
    exact Rate.rateIdeal_invSqRate.ofReal_inv_sq (fun _ => prob_le_one) (by simpa only [hmean] using hC)
  refine Rate.CvI.congr ?_ (Rate.CvI.transport Rate.rateIdeal_invSqRate hm hlaw hLLN)
  intro n w
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [quadratic_bias_gradient, div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  simp only [F, rows, slot, if_pos rfl, if_neg (by decide : (1 : Fin 2) ≠ 0), reader]
  congr 1 <;> ring

/- TP2 eq:MLPGradKernelRec [M:254-257], verbatim from maintext.tex:
(\zeta,\bar{\zeta})&\sim\Gaus\left(0,\left(\begin{array}{cc}
    C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})\\
    C^{l}(\bar{\xi},\xi) & C^{l}(\bar{\xi},\bar{\xi})
    \end{array}\right)+1\right)
   The derivative arguments at [M:242] are h^l and h̄^l.
   One hidden layer, one scalar input ξ = 0, unit Gaussian weights and bias, φ(z) = z² and Dφ(z) = 2z
   satisfy [M:165-172,651-660]. The independent readout enters only the backward signal, linearly.
   Then h¹ has variance 1, C¹ = 3 and D² = 1. -/
/-- TP2 [M:249-257] evaluates the derivative on the preactivation, with covariance C^{l-1}+1. -/
theorem quadratic_gate_covariance_index :
    let x : Fin 1 → Fin 1 → ℝ := 0
    let C₁ := cov (fun z => z ^ 2) x 1
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 0 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (0,i)))) ^ 2) 4 ∧
      backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 0 0 0 0 = 4 ∧
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₁ a a' + 1) = 16 := by
  dsimp only
  refine ⟨quadratic_bias_rate, ?_⟩
  have hzero : cov (fun z => z ^ 2) (0 : Fin 1 → Fin 1 → ℝ) 0 = 0 := by
    funext i j
    simp [cov, CLT.gram]
  have hmean (f : ℝ → ℝ) (hf : Measurable f) (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => f (u 0)) (fun _ _ => (v : ℝ)) = Limits.gaussAvg f v := by
    let S : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => (v : ℝ)
    have hV : S.PosSemidef := CLT.posSemidef_fin_one.2 (show (0 : ℝ) ≤ v by positivity)
    simpa only [S, Real.toNNReal_coe] using CLT.integral_eval_multivariateGaussian hV hf
  have hderiv (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun _ _ => (v : ℝ)) = 4 * (v : ℝ) := by
    rw [hmean (fun z => (2 * z) ^ 2) (by fun_prop) v, Limits.gaussAvg]
    simp_rw [show ∀ z : ℝ, (2 * z) ^ 2 = 4 * z ^ 2 from fun z => by ring]
    rw [integral_const_mul]
    exact congrArg (fun t : ℝ => 4 * t) (Limits.gaussAvg_sq v)
  have hone : cov (fun z => z ^ 2) (0 : Fin 1 → Fin 1 → ℝ) 1 = fun _ _ => 3 := by
    funext i j
    rw [Subsingleton.elim i (0 : Fin 1), Subsingleton.elim j (0 : Fin 1)]
    change CLT.gaussMean (fun u : Fin 1 → ℝ => u 0 ^ 2 * u 0 ^ 2)
      (fun a a' => cov (fun z => z ^ 2) (0 : Fin 1 → Fin 1 → ℝ) 0 a a' + 1) = 3
    simp only [hzero, Matrix.zero_apply, zero_add]
    simp_rw [show ∀ z : ℝ, z ^ 2 * z ^ 2 = z ^ 4 from fun z => by ring]
    calc
      _ = Limits.gaussAvg (fun z => z ^ 4) 1 := by
        simpa using hmean (fun z => z ^ 4) (by fun_prop) 1
      _ = 3 := by norm_num [Limits.gaussAvg, Limits.integral_pow_four_gaussianReal]
  constructor
  · simp only [backwardCov, Fin.prod_univ_one, Nat.zero_sub, hzero, Matrix.zero_apply, zero_add, ← sq]
    simpa using hderiv 1
  · rw [hone]
    have hv := hderiv 4
    norm_num at hv ⊢ <;> exact hv

end TensorEngine.TPCor.NTK.MLP
