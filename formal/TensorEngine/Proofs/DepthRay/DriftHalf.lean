/- The prefix bound of the α = ½ prop channel on a linear Gaussian stack (`DriftHalfBridge` ties it to the executed network):
   the linear residual stack
   x_{l+1} = (I + c B_l) x_l, B_l iid N(0, 1/n), Gaussian readout (loss gradient -v/n at the output), one SGD step
   to first order in its rates (blocks η, embedding ηE). At c = c0/√L the prop increments Q_l = c B_l δx_l satisfy
   E‖Σ_{l<j} Q_l‖² ≤ e^{3c0²} c0² (5 + 3c0²)/L · Σ_{l<j} E‖δx_l‖² for every width and depth (`prefix_tangent`): the
   prefix bound of `assumptions.DEPTH_COHERENCE` (`Rules.TrainedDeep.PrefixSlack`) in L². Proof device:
   Σ_{l<j} Q_l = P_j g_j and δx_l = M_l g_l with P_j, M_l reading only the blocks before the isotropic backward signal
   (`integral_Ag`), and the sign flip of block m makes the B_m-odd part of P_{m+1} orthogonal to its even part. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.TrainedRules.WitnessSpace
import TensorEngine.Proofs.Limits.Gaussian

open Finset Matrix MeasureTheory ProbabilityTheory

set_option linter.unusedSectionVars false

namespace TensorEngine.DepthRay.DriftHalf

variable {n : ℕ}

/-! ### The executed network on given weights -/

section Net

variable (L : ℕ) (c η ηE : ℝ) (e : Fin n → ℝ)

/-- The backward signal at stream j: g_L = -v/n, g_l = (I + c B_l)ᵀ g_{l+1}. -/
noncomputable def gb (B : ℕ → Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) (j : ℕ) : Fin n → ℝ :=
  if j < L then gb B v (j + 1) + c • ((B j)ᵀ *ᵥ gb B v (j + 1)) else -(n : ℝ)⁻¹ • v
termination_by L - j

/-- The init stream: x_0 = e, x_{l+1} = x_l + c B_l x_l. -/
noncomputable def xs (B : ℕ → Matrix (Fin n) (Fin n) ℝ) : ℕ → Fin n → ℝ
  | 0 => e
  | l + 1 => xs B l + c • (B l *ᵥ xs B l)

/-- The stream change of one SGD step to first order in its rates (the gradient of B_l is c g_{l+1} x_lᵀ, the
    embedding's is g_0): δx_0 = -ηE g_0, δx_{l+1} = (I + c B_l) δx_l - η c² |x_l|² g_{l+1}. -/
noncomputable def dxs (B : ℕ → Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) : ℕ → Fin n → ℝ
  | 0 => -ηE • gb L c B v 0
  | l + 1 => dxs B v l + c • (B l *ᵥ dxs B v l) - (η * c ^ 2 * (xs c e B l ⬝ᵥ xs c e B l)) • gb L c B v (l + 1)

/-- The matrix with δx_l = M_l g_l (`dxs_eq`); it reads only the blocks before l. -/
noncomputable def Ms (B : ℕ → Matrix (Fin n) (Fin n) ℝ) : ℕ → Matrix (Fin n) (Fin n) ℝ
  | 0 => -ηE • 1
  | l + 1 => (1 + c • B l) * Ms B l * (1 + c • B l)ᵀ - (η * c ^ 2 * (xs c e B l ⬝ᵥ xs c e B l)) • 1

lemma gb_lt (B : ℕ → Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) {j : ℕ} (hj : j < L) :
    gb L c B v j = (1 + c • B j)ᵀ *ᵥ gb L c B v (j + 1) := by
  rw [gb]
  simp only [hj, ↓reduceIte, transpose_add, transpose_one, add_mulVec, one_mulVec, transpose_smul, smul_mulVec]

lemma gb_ge (B : ℕ → Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) {j : ℕ} (hj : L ≤ j) :
    gb L c B v j = -(n : ℝ)⁻¹ • v := by
  rw [gb]
  simp only [not_lt.2 hj, ↓reduceIte]

/-- δx_l = M_l g_l: the stream change is linear in the backward signal at its own stream. -/
lemma dxs_eq (B : ℕ → Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) :
    ∀ l ≤ L, dxs L c η ηE e B v l = Ms c η ηE e B l *ᵥ gb L c B v l
  | 0, _ => by simp only [dxs, Ms, smul_mulVec, one_mulVec]
  | l + 1, hl => by
    have ih := dxs_eq B v l (by omega)
    rw [dxs, Ms, ih, gb_lt L c B v (show l < L by omega), sub_mulVec, ← mulVec_mulVec, ← mulVec_mulVec,
      smul_mulVec, one_mulVec, add_mulVec, one_mulVec, smul_mulVec]

/-- g_j reads the blocks m ∈ [j, L) and the readout only. -/
lemma gb_congr {B B' : ℕ → Matrix (Fin n) (Fin n) ℝ} (v : Fin n → ℝ) :
    ∀ k j, L - j = k → (∀ m, j ≤ m → m < L → B m = B' m) → gb L c B v j = gb L c B' v j
  | 0, j, hk, _ => by rw [gb_ge L c B v (by omega), gb_ge L c B' v (by omega)]
  | k + 1, j, hk, hB => by
    rw [gb_lt L c B v (by omega), gb_lt L c B' v (by omega), hB j le_rfl (by omega),
      gb_congr v k (j + 1) (by omega) fun m hm hmL => hB m (by omega) hmL]

lemma xs_congr {B B' : ℕ → Matrix (Fin n) (Fin n) ℝ} : ∀ l, (∀ m < l, B m = B' m) → xs c e B l = xs c e B' l
  | 0, _ => rfl
  | l + 1, hB => by
    rw [xs, xs, hB l (by omega), xs_congr l fun m hm => hB m (by omega)]

lemma Ms_congr {B B' : ℕ → Matrix (Fin n) (Fin n) ℝ} :
    ∀ l, (∀ m < l, B m = B' m) → Ms c η ηE e B l = Ms c η ηE e B' l
  | 0, _ => rfl
  | l + 1, hB => by
    rw [Ms, Ms, hB l (by omega), Ms_congr l fun m hm => hB m (by omega),
      xs_congr c e l fun m hm => hB m (by omega)]

/-- Conjugating every block by an orthogonal S and rotating the readout by S rotates every backward signal. -/
lemma gb_conj (S : Matrix (Fin n) (Fin n) ℝ) (hS : Sᵀ * S = 1) (B : ℕ → Matrix (Fin n) (Fin n) ℝ)
    (v : Fin n → ℝ) : ∀ k j, L - j = k → gb L c (fun m => S * B m * Sᵀ) (S *ᵥ v) j = S *ᵥ gb L c B v j
  | 0, j, hk => by rw [gb_ge L c _ _ (j := j) (by omega), gb_ge L c _ _ (j := j) (by omega), mulVec_smul]
  | k + 1, j, hk => by
    rw [gb_lt L c _ _ (j := j) (by omega), gb_lt L c B v (j := j) (by omega), gb_conj S hS B v k (j + 1) (by omega),
      mulVec_mulVec, mulVec_mulVec]
    congr 1
    simp only [transpose_add, transpose_one, transpose_smul, transpose_mul, transpose_transpose, add_mul,
      mul_add, one_mul, mul_one, smul_mul_assoc, mul_smul_comm, Matrix.mul_assoc, hS]

/-- The prefix matrix with Σ_{l<j} Q_l = P_j g_j (`sum_Q_eq`): P_0 = 0, P_{m+1} = (P_m + c B_m M_m)(I + c B_m)ᵀ. -/
noncomputable def Ps (B : ℕ → Matrix (Fin n) (Fin n) ℝ) : ℕ → Matrix (Fin n) (Fin n) ℝ
  | 0 => 0
  | m + 1 => (Ps B m + c • (B m * Ms c η ηE e B m)) * (1 + c • B m)ᵀ

lemma sum_Q_eq (B : ℕ → Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) :
    ∀ j ≤ L, ∑ l ∈ range j, c • (B l *ᵥ dxs L c η ηE e B v l) = Ps c η ηE e B j *ᵥ gb L c B v j
  | 0, _ => by simp [Ps]
  | j + 1, hj => by
    rw [sum_range_succ, sum_Q_eq B v j (by omega), dxs_eq L c η ηE e B v j (by omega),
      gb_lt L c B v (show j < L by omega), Ps, ← mulVec_mulVec, add_mulVec, smul_mulVec]
    simp only [mulVec_mulVec, Matrix.mul_assoc]

lemma Ps_congr {B B' : ℕ → Matrix (Fin n) (Fin n) ℝ} :
    ∀ l, (∀ m < l, B m = B' m) → Ps c η ηE e B l = Ps c η ηE e B' l
  | 0, _ => rfl
  | l + 1, hB => by
    rw [Ps, Ps, hB l (by omega), Ps_congr l fun m hm => hB m (by omega),
      Ms_congr c η ηE e l fun m hm => hB m (by omega)]

end Net

/-! ### Gaussian toolkit on the iid N(0, 1) family indexed by a finite type -/

section Toolkit

open TensorEngine.Rules.Trained.Witness

variable {ι : Type} [Fintype ι]

/-- Every finite moment exists under the Gaussian product law. -/
def Mom (f : (ι → ℝ) → ℝ) : Prop := ∀ p : ℕ, MemLp f p (gaussPi ι)

lemma Mom.const (a : ℝ) : Mom (fun _ : ι → ℝ => a) := fun _ => memLp_const a

lemma Mom.coord (k : ι) : Mom (fun ω : ι → ℝ => ω k) := fun p =>
  (memLp_id_gaussianReal' (μ := 0) (v := 1) p (ENNReal.natCast_ne_top p)).comp_measurePreserving
    (measurePreserving_eval (fun _ : ι => gaussianReal 0 1) k)

lemma Mom.congr {f g : (ι → ℝ) → ℝ} (hg : Mom g) (h : ∀ ω, f ω = g ω) : Mom f := by
  rwa [show f = g from funext h]

lemma Mom.add {f g : (ι → ℝ) → ℝ} (hf : Mom f) (hg : Mom g) : Mom (fun ω => f ω + g ω) := fun p =>
  (hf p).add (hg p)

lemma Mom.sub {f g : (ι → ℝ) → ℝ} (hf : Mom f) (hg : Mom g) : Mom (fun ω => f ω - g ω) := fun p =>
  (hf p).sub (hg p)

lemma Mom.const_mul {f : (ι → ℝ) → ℝ} (hf : Mom f) (a : ℝ) : Mom (fun ω => a * f ω) := fun p =>
  (hf p).const_mul a

lemma Mom.sum {κ : Type*} (S : Finset κ) {f : κ → (ι → ℝ) → ℝ} (hf : ∀ k ∈ S, Mom (f k)) :
    Mom (fun ω => ∑ k ∈ S, f k ω) := fun p => memLp_finsetSum S fun k hk => hf k hk p

lemma Mom.mul {f g : (ι → ℝ) → ℝ} (hf : Mom f) (hg : Mom g) : Mom (fun ω => f ω * g ω) := fun p => by
  have : ENNReal.HolderTriple ((2 * p : ℕ) : ENNReal) ((2 * p : ℕ) : ENNReal) (p : ENNReal) := ⟨by
    rcases Nat.eq_zero_or_pos p with rfl | hp
    · simp
    · rw [Nat.cast_mul, Nat.cast_two, ENNReal.mul_inv (by simp) (by simp), ← two_mul, ← mul_assoc,
        ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]⟩
  exact (hf (2 * p)).fun_mul (hg (2 * p))

lemma Mom.memLp_two {f : (ι → ℝ) → ℝ} (hf : Mom f) : MemLp f 2 (gaussPi ι) := by
  have := hf 2
  rwa [Nat.cast_ofNat] at this

lemma Mom.integrable {f : (ι → ℝ) → ℝ} (hf : Mom f) : Integrable f (gaussPi ι) :=
  hf.memLp_two.integrable one_le_two

/-- Every coordinate of a random vector has every moment. -/
def MomV {m : Type*} (u : (ι → ℝ) → m → ℝ) : Prop := ∀ a, Mom fun ω => u ω a

/-- Every entry of a random matrix has every moment. -/
def MomM {m : Type*} (A : (ι → ℝ) → Matrix m m ℝ) : Prop := ∀ a b, Mom fun ω => A ω a b

variable {m : Type*} [Fintype m] [DecidableEq m]

lemma MomM.mulVec {A : (ι → ℝ) → Matrix m m ℝ} {u : (ι → ℝ) → m → ℝ} (hA : MomM A) (hu : MomV u) :
    MomV fun ω => A ω *ᵥ u ω := fun a => Mom.sum _ fun b _ => (hA a b).mul (hu b)

lemma MomM.mul {A B : (ι → ℝ) → Matrix m m ℝ} (hA : MomM A) (hB : MomM B) : MomM fun ω => A ω * B ω :=
  fun a b => by simpa [mul_apply] using Mom.sum _ fun k _ => (hA a k).mul (hB k b)

lemma MomM.transpose {A : (ι → ℝ) → Matrix m m ℝ} (hA : MomM A) : MomM fun ω => (A ω)ᵀ := fun a b => hA b a

lemma MomM.add {A B : (ι → ℝ) → Matrix m m ℝ} (hA : MomM A) (hB : MomM B) : MomM fun ω => A ω + B ω :=
  fun a b => (hA a b).add (hB a b)

lemma MomM.sub {A B : (ι → ℝ) → Matrix m m ℝ} (hA : MomM A) (hB : MomM B) : MomM fun ω => A ω - B ω :=
  fun a b => (hA a b).sub (hB a b)

lemma MomM.smul {A : (ι → ℝ) → Matrix m m ℝ} (hA : MomM A) (r : ℝ) : MomM fun ω => r • A ω :=
  fun a b => (hA a b).const_mul r

lemma MomM.const (A : Matrix m m ℝ) : MomM fun _ : ι → ℝ => A := fun _ _ => Mom.const _

lemma MomM.fun_smul_one {f : (ι → ℝ) → ℝ} (hf : Mom f) : MomM fun ω => f ω • (1 : Matrix m m ℝ) :=
  fun a b => by simpa [mul_comm] using hf.mul (Mom.const ((1 : Matrix m m ℝ) a b))

lemma MomV.add {u w : (ι → ℝ) → m → ℝ} (hu : MomV u) (hw : MomV w) : MomV fun ω => u ω + w ω :=
  fun a => (hu a).add (hw a)

lemma MomV.sub {u w : (ι → ℝ) → m → ℝ} (hu : MomV u) (hw : MomV w) : MomV fun ω => u ω - w ω :=
  fun a => (hu a).sub (hw a)

lemma MomV.smul {u : (ι → ℝ) → m → ℝ} (hu : MomV u) (r : ℝ) : MomV fun ω => r • u ω :=
  fun a => (hu a).const_mul r

lemma MomV.fun_smul {f : (ι → ℝ) → ℝ} {u : (ι → ℝ) → m → ℝ} (hf : Mom f) (hu : MomV u) :
    MomV fun ω => f ω • u ω := fun a => hf.mul (hu a)

lemma MomV.dot {u w : (ι → ℝ) → m → ℝ} (hu : MomV u) (hw : MomV w) : Mom fun ω => u ω ⬝ᵥ w ω :=
  Mom.sum _ fun a _ => (hu a).mul (hw a)

end Toolkit

section Toolkit2

open TensorEngine.Rules.Trained.Witness

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- Functions of disjoint coordinate sets: the mean of the product is the product of the means. -/
lemma integral_mul_disjoint (S T : Finset ι) (hST : Disjoint S T) {φ ψ : (ι → ℝ) → ℝ} (hφm : Measurable φ)
    (hψm : Measurable ψ) (hφ : ∀ a a' : ι → ℝ, (∀ s ∈ S, a s = a' s) → φ a = φ a')
    (hψ : ∀ a a' : ι → ℝ, (∀ s ∈ T, a s = a' s) → ψ a = ψ a') :
    ∫ ω, φ ω * ψ ω ∂(gaussPi ι) = (∫ ω, φ ω ∂(gaussPi ι)) * ∫ ω, ψ ω ∂(gaussPi ι) :=
  (indep_of_depends_on S T hST φ ψ hφm hψm hφ hψ).integral_mul_eq_mul_integral hφm.aestronglyMeasurable
    hψm.aestronglyMeasurable

/-- E[ω_a² ω_j ω_k] = δ_jk (1 + 2 δ_aj) for iid standard Gaussian coordinates. -/
lemma integral_sq_mul_mul (a j k : ι) :
    ∫ ω, ω a ^ 2 * ω j * ω k ∂(gaussPi ι) = if j = k then (if a = j then 3 else 1) else 0 := by
  have hc : ∀ i, Measurable fun ω : ι → ℝ => ω i := fun i => measurable_pi_apply i
  have single : ∀ i (T : Finset ι) (ψ : (ι → ℝ) → ℝ), i ∉ T → Measurable ψ →
      (∀ a a' : ι → ℝ, (∀ s ∈ T, a s = a' s) → ψ a = ψ a') → ∫ ω, ω i * ψ ω ∂(gaussPi ι) = 0 :=
    fun i T ψ hi hψm hψ => by
      rw [integral_mul_disjoint {i} T (by simpa using hi) (hc i) hψm (fun a a' h => h i (by simp)) hψ,
        integral_coord, zero_mul]
  by_cases hjk : j = k
  · subst hjk
    by_cases haj : a = j
    · subst haj
      simp only [ite_true]
      have h : ∫ ω : ι → ℝ, ω a ^ 4 ∂(gaussPi ι) = ∫ x : ℝ, x ^ 4 ∂(gaussianReal 0 1) :=
        (hasLaw_coord (ι := ι) a).integral_comp (f := fun x : ℝ => x ^ 4) (by fun_prop)
      rw [show (fun ω : ι → ℝ => ω a ^ 2 * ω a * ω a) = fun ω => ω a ^ 4 from funext fun ω => by ring, h,
        Limits.integral_pow_four_gaussianReal]
      norm_num
    · simp only [ite_true, haj, ite_false]
      rw [show (fun ω : ι → ℝ => ω a ^ 2 * ω j * ω j) = fun ω => ω a ^ 2 * ω j ^ 2 from funext fun ω => by ring,
        integral_mul_disjoint {a} {j} (by simpa using haj) ((hc a).pow_const 2) ((hc j).pow_const 2)
          (fun x x' h => by rw [h a (by simp)]) (fun x x' h => by rw [h j (by simp)]),
        integral_coord_sq, integral_coord_sq, one_mul]
  · simp only [hjk, ite_false]
    by_cases haj : j = a
    · subst haj
      rw [show (fun ω : ι → ℝ => ω j ^ 2 * ω j * ω k) = fun ω => ω k * ω j ^ 3 from funext fun ω => by ring]
      exact single k {j} _ (by simpa using Ne.symm hjk) ((hc j).pow_const 3) fun x x' h => by rw [h j (by simp)]
    · rw [show (fun ω : ι → ℝ => ω a ^ 2 * ω j * ω k) = fun ω => ω j * (ω a ^ 2 * ω k) from funext fun ω => by ring]
      exact single j {a, k} _ (by simp [haj, hjk]) (((hc a).pow_const 2).mul (hc k))
        fun x x' h => by rw [h a (by simp), h k (by simp)]

/-- A signed permutation of the coordinates preserves the Gaussian product law. -/
theorem signed_perm_preserving (π : ι ≃ ι) (σ : ι → ℝ) (hσ : ∀ i, σ i * σ i = 1) :
    MeasurePreserving (fun ω i => σ i * ω (π i)) (gaussPi ι) (gaussPi ι) := by
  set K : Matrix ι ι ℝ := fun i a => if a = π i then σ i else 0 with hKdef
  have hK : (fun (ω : ι → ℝ) i => σ i * ω (π i)) = mulVecLin K := funext fun ω => funext fun i => by
    rw [mulVecLin_apply]
    simp [hKdef, mulVec, dotProduct]
  have hcol : ∀ a i, Programs.coefOf (mulVecLin K) i a = K i a := fun a i => by
    rw [Programs.coefOf, mulVecLin_apply, mulVec_single_one]
    rfl
  have hmeas : Measurable fun (ω : ι → ℝ) i => σ i * ω (π i) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply (π i)).const_mul _
  refine ⟨hmeas, ?_⟩
  rw [hK]
  refine Programs.map_linear_orthonormal (mulVecLin K) fun i j => ?_
  simp only [hcol]
  simp only [hKdef]
  by_cases hij : i = j
  · subst hij
    simp [hσ]
  · simp only [hij, ite_false]
    refine Finset.sum_eq_zero fun a _ => ?_
    by_cases h1 : a = π i
    · simp [h1, hij]
    · simp [h1]

/-- Integrals are invariant under a measure-preserving map of the Gaussian family. -/
lemma integral_comp_preserving {R : (ι → ℝ) → ι → ℝ} (hR : MeasurePreserving R (gaussPi ι) (gaussPi ι))
    {f : (ι → ℝ) → ℝ} (hf : AEStronglyMeasurable f (gaussPi ι)) :
    ∫ ω, f (R ω) ∂(gaussPi ι) = ∫ ω, f ω ∂(gaussPi ι) := by
  rw [← integral_map hR.measurable.aemeasurable (by rw [hR.map_eq]; exact hf), hR.map_eq]

variable {n : ℕ}

/-- E[(Σ_j z_j w_j)²] = E[w·w] for iid standard z_j = ω (s j) and w a function of the coordinates in a disjoint T. -/
lemma integral_dot_sq (s : Fin n → ι) (hs : Function.Injective s) (T : Finset ι) (hsT : ∀ j, s j ∉ T)
    {w : (ι → ℝ) → Fin n → ℝ} (hw : MomV w) (hwm : Measurable w)
    (hdep : ∀ a a' : ι → ℝ, (∀ t ∈ T, a t = a' t) → w a = w a') :
    ∫ ω, (∑ j, ω (s j) * w ω j) ^ 2 ∂(gaussPi ι) = ∫ ω, w ω ⬝ᵥ w ω ∂(gaussPi ι) := by
  have hz : ∀ j, Mom fun ω : ι → ℝ => ω (s j) := fun j => Mom.coord _
  have e : ∀ ω : ι → ℝ, (∑ j, ω (s j) * w ω j) ^ 2 = ∑ j, ∑ k, (ω (s j) * ω (s k)) * (w ω j * w ω k) := by
    intro ω
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
  simp_rw [e]
  rw [integral_finsetSum _ fun j _ => (Mom.sum _ fun k _ => ((hz j).mul (hz k)).mul ((hw j).mul (hw k))).integrable]
  simp only [dotProduct]
  rw [integral_finsetSum _ fun j _ => ((hw j).mul (hw j)).integrable]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_finsetSum _ fun k _ => (((hz j).mul (hz k)).mul ((hw j).mul (hw k))).integrable,
    Finset.sum_eq_single j]
  · rw [integral_mul_disjoint {s j} T (by simpa using hsT j) (φ := fun ω => ω (s j) * ω (s j))
      (ψ := fun ω => w ω j * w ω j) (by fun_prop) (by fun_prop)
      (fun a a' h => by simp only [h (s j) (by simp)]) (fun a a' h => by simp only [hdep a a' h])]
    rw [show (fun ω : ι → ℝ => ω (s j) * ω (s j)) = fun ω => ω (s j) ^ 2 from funext fun ω => (sq _).symm,
      integral_coord_sq, one_mul]
  · intro k _ hkj
    rw [integral_mul_disjoint {s j, s k} T (by simp [Finset.disjoint_left, hsT]) (φ := fun ω => ω (s j) * ω (s k))
      (ψ := fun ω => w ω j * w ω k) (by fun_prop) (by fun_prop)
      (fun a a' h => by simp only [h (s j) (by simp), h (s k) (by simp)]) (fun a a' h => by simp only [hdep a a' h]),
      integral_coord_mul (hs.ne (Ne.symm hkj)), zero_mul]
  · simp

/-- E[|z|² |A z|²] = (n + 2) E[Σ A_ij²] for iid standard z_j = ω (s j) and A a function of the coordinates in a
    disjoint T (the fourth Gaussian moment). -/
lemma integral_sq_norm_mul (s : Fin n → ι) (hs : Function.Injective s) (T : Finset ι) (hsT : ∀ j, s j ∉ T)
    {A : (ι → ℝ) → Fin n → Fin n → ℝ} (hA : ∀ i j, Mom fun ω => A ω i j) (hAm : ∀ i j, Measurable fun ω => A ω i j)
    (hdep : ∀ a a' : ι → ℝ, (∀ t ∈ T, a t = a' t) → A a = A a') :
    ∫ ω, (∑ p, ω (s p) ^ 2) * (∑ i, (∑ j, A ω i j * ω (s j)) ^ 2) ∂(gaussPi ι)
      = (n + 2) * ∫ ω, ∑ i, ∑ j, A ω i j ^ 2 ∂(gaussPi ι) := by
  have hz : ∀ j, Mom fun ω : ι → ℝ => ω (s j) := fun j => Mom.coord _
  have e : ∀ ω : ι → ℝ, (∑ p, ω (s p) ^ 2) * (∑ i, (∑ j, A ω i j * ω (s j)) ^ 2)
      = ∑ p, ∑ i, ∑ j, ∑ k, (ω (s p) ^ 2 * ω (s j) * ω (s k)) * (A ω i j * A ω i k) := fun ω => by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show (∑ j, A ω i j * ω (s j)) ^ 2 = (∑ j, A ω i j * ω (s j)) * ∑ k, A ω i k * ω (s k) from sq _,
      Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hz2 : ∀ p j k, Mom fun ω : ι → ℝ => ω (s p) ^ 2 * ω (s j) * ω (s k) := fun p j k =>
    ((((hz p).mul (hz p)).congr fun ω => sq _).mul (hz j)).mul (hz k)
  have hterm : ∀ p i j k, Mom fun ω : ι → ℝ => (ω (s p) ^ 2 * ω (s j) * ω (s k)) * (A ω i j * A ω i k) :=
    fun p i j k => (hz2 p j k).mul ((hA i j).mul (hA i k))
  have hmz : ∀ p j k, Measurable fun ω : ι → ℝ => ω (s p) ^ 2 * ω (s j) * ω (s k) := fun p j k => by
    fun_prop
  have hfac : ∀ p i j k, ∫ ω, (ω (s p) ^ 2 * ω (s j) * ω (s k)) * (A ω i j * A ω i k) ∂(gaussPi ι)
      = (if j = k then (if p = j then 3 else 1) else 0) * ∫ ω, A ω i j * A ω i k ∂(gaussPi ι) := fun p i j k => by
    rw [integral_mul_disjoint {s p, s j, s k} T (by simp [Finset.disjoint_left, hsT])
      (φ := fun ω => ω (s p) ^ 2 * ω (s j) * ω (s k)) (ψ := fun ω => A ω i j * A ω i k) (hmz p j k)
      ((hAm i j).mul (hAm i k)) (fun a a' h => by simp only [h (s p) (by simp), h (s j) (by simp), h (s k) (by simp)])
      (fun a a' h => by simp only [hdep a a' h]), integral_sq_mul_mul]
    simp only [hs.eq_iff]
  have hL : ∫ ω, ∑ p, ∑ i, ∑ j, ∑ k, (ω (s p) ^ 2 * ω (s j) * ω (s k)) * (A ω i j * A ω i k) ∂(gaussPi ι)
      = ∑ p, ∑ i, ∑ j, ∑ k, ∫ ω, (ω (s p) ^ 2 * ω (s j) * ω (s k)) * (A ω i j * A ω i k) ∂(gaussPi ι) := by
    rw [integral_finsetSum _ fun p _ => (Mom.sum _ fun i _ => Mom.sum _ fun j _ => Mom.sum _ fun k _ =>
      hterm p i j k).integrable]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun j _ => Mom.sum _ fun k _ => hterm p i j k).integrable]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun j _ => (Mom.sum _ fun k _ => hterm p i j k).integrable]
    exact Finset.sum_congr rfl fun j _ => integral_finsetSum _ fun k _ => (hterm p i j k).integrable
  simp_rw [e]
  rw [hL]
  simp only [hfac, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun j _ => ((hA i j).mul (hA i j)).congr fun ω => sq _).integrable,
    Finset.mul_sum, Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => (((hA i j).mul (hA i j)).congr fun ω => sq _).integrable, Finset.mul_sum,
    Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [← ite_mul]
  rw [← Finset.sum_mul]
  have h3 : ∑ p : Fin n, (if p = j then (3 : ℝ) else 1) = n + 2 := by
    rw [show (fun p : Fin n => if p = j then (3 : ℝ) else 1) = fun p => 1 + if p = j then 2 else 0 from
      funext fun p => by split_ifs <;> norm_num, Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp
  rw [h3]
  simp_rw [sq]

end Toolkit2

/-! ### The network at a Gaussian initialisation -/

section Gauss

open TensorEngine.Rules.Trained.Witness

variable (L : ℕ) (c η ηE : ℝ) (e : Fin n → ℝ)

/-- The coordinates: entry (i, j) of block l, and coordinate i of the readout. -/
abbrev Idx (n L : ℕ) : Type := (Fin L × Fin n × Fin n) ⊕ Fin n

/-- The block a coordinate belongs to (the readout counts as block L). -/
def bidx : Idx n L → ℕ
  | .inl p => p.1.val
  | .inr _ => L

/-- The row of a block coordinate. -/
def row : Idx n L → Fin n
  | .inl p => p.2.1
  | .inr i => i

/-- Block m: B_m = Z_m / √n with Z_m iid N(0, 1) (zero for m ≥ L). -/
noncomputable def Wt (ω : Idx n L → ℝ) (m : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => if h : m < L then ω (.inl (⟨m, h⟩, i, j)) / Real.sqrt n else 0

/-- The readout v (iid N(0, 1)). -/
def rd (ω : Idx n L → ℝ) : Fin n → ℝ := fun i => ω (.inr i)

/-- The backward signals of the network at ω. -/
noncomputable def G (ω : Idx n L → ℝ) (j : ℕ) : Fin n → ℝ := gb L c (Wt L ω) (rd L ω) j

/-- The stream changes δx_l of the network at ω. -/
noncomputable def DX (ω : Idx n L → ℝ) (l : ℕ) : Fin n → ℝ := dxs L c η ηE e (Wt L ω) (rd L ω) l

/-- M_l of the network at ω. -/
noncomputable def Mm (ω : Idx n L → ℝ) (l : ℕ) : Matrix (Fin n) (Fin n) ℝ := Ms c η ηE e (Wt L ω) l

/-- The prop increment Q_l = c B_l δx_l: the initial block applied to the moved stream minus the init stream. -/
noncomputable def Qv (ω : Idx n L → ℝ) (l : ℕ) : Fin n → ℝ := c • (Wt L ω l *ᵥ DX L c η ηE e ω l)

lemma Wt_congr {ω ω' : Idx n L → ℝ} {m : ℕ} (h : ∀ i, bidx L i = m → ω i = ω' i) : Wt L ω m = Wt L ω' m := by
  funext i j
  unfold Wt
  split_ifs with hm
  · rw [h (.inl (⟨m, hm⟩, i, j)) rfl]
  · rfl

lemma rd_congr {ω ω' : Idx n L → ℝ} (h : ∀ i, bidx L i = L → ω i = ω' i) : rd L ω = rd L ω' :=
  funext fun i => h (.inr i) rfl

/-- g_j reads the coordinates of the blocks from j on and of the readout. -/
lemma G_congr {ω ω' : Idx n L → ℝ} {j : ℕ} (hj : j ≤ L) (h : ∀ i, j ≤ bidx L i → ω i = ω' i) :
    G L c ω j = G L c ω' j := by
  unfold G
  rw [rd_congr L fun i hi => h i (by omega)]
  exact gb_congr L c _ (L - j) j rfl fun m hm _ => Wt_congr L fun i hi => h i (by omega)

lemma G_succ (ω : Idx n L → ℝ) {j : ℕ} (hj : j < L) :
    G L c ω j = G L c ω (j + 1) + c • ((Wt L ω j)ᵀ *ᵥ G L c ω (j + 1)) := by
  unfold G
  rw [gb.eq_1 L c (Wt L ω) (rd L ω) j]
  simp only [hj, ↓reduceIte]

/-- M_l reads the coordinates of the blocks before l. -/
lemma Mm_congr {ω ω' : Idx n L → ℝ} {l : ℕ} (h : ∀ i, bidx L i < l → ω i = ω' i) :
    Mm L c η ηE e ω l = Mm L c η ηE e ω' l :=
  Ms_congr c η ηE e l fun m hm => Wt_congr L fun i hi => h i (by omega)

lemma continuous_Wt (m : ℕ) : Continuous fun ω : Idx n L → ℝ => Wt L ω m := by
  refine continuous_matrix fun i j => ?_
  unfold Wt
  split_ifs
  · exact (continuous_apply _).div_const _
  · exact continuous_const

lemma continuous_rd : Continuous fun ω : Idx n L → ℝ => rd L ω := continuous_pi fun _ => continuous_apply _

lemma continuous_G : ∀ k j, L - j = k → Continuous fun ω : Idx n L → ℝ => G L c ω j
  | 0, j, hk => by
    simp only [G, gb_ge L c _ _ (show L ≤ j by omega)]
    exact (continuous_rd (n := n) L).const_smul (-(n : ℝ)⁻¹)
  | k + 1, j, hk => by
    simp only [G, gb_lt L c _ _ (show j < L by omega)]
    exact (((continuous_Wt (n := n) L j).const_smul c).matrix_transpose.const_add 1 |>.congr fun ω => by
      simp [transpose_add, transpose_smul]).matrix_mulVec (continuous_G k (j + 1) (by omega))

lemma continuous_xs : ∀ l, Continuous fun ω : Idx n L → ℝ => xs c e (Wt L ω) l
  | 0 => continuous_const
  | l + 1 => (continuous_xs l).add (((continuous_Wt (n := n) L l).matrix_mulVec (continuous_xs l)).const_smul c)

lemma continuous_Mm : ∀ l, Continuous fun ω : Idx n L → ℝ => Mm L c η ηE e ω l
  | 0 => continuous_const
  | l + 1 => by
    have hA : Continuous fun ω : Idx n L → ℝ => 1 + c • Wt L ω l :=
      ((continuous_Wt (n := n) L l).const_smul c).const_add 1
    simp only [Mm, Ms]
    exact ((hA.matrix_mul (continuous_Mm l)).matrix_mul hA.matrix_transpose).sub
      ((((continuous_xs L c e l).dotProduct (continuous_xs L c e l)).const_mul _).smul continuous_const)

lemma continuous_DX : ∀ l, Continuous fun ω : Idx n L → ℝ => DX L c η ηE e ω l
  | 0 => by
    simp only [DX, dxs]
    exact (continuous_G L c _ 0 rfl).const_smul (-ηE)
  | l + 1 => by
    simp only [DX, dxs]
    exact ((continuous_DX l).add (((continuous_Wt (n := n) L l).matrix_mulVec (continuous_DX l)).const_smul c)).sub
      ((((continuous_xs L c e l).dotProduct (continuous_xs L c e l)).const_mul _).smul
        (continuous_G L c _ (l + 1) rfl))

lemma momM_Wt (m : ℕ) : MomM fun ω : Idx n L → ℝ => Wt L ω m := fun a b => by
  unfold Wt
  split_ifs
  · simpa [div_eq_mul_inv, mul_comm] using (Mom.coord (ι := Idx n L) (.inl (⟨m, ‹_›⟩, a, b))).const_mul (Real.sqrt n)⁻¹
  · exact Mom.const 0

lemma momV_G : ∀ k j, L - j = k → MomV fun ω : Idx n L → ℝ => G L c ω j
  | 0, j, hk => by
    simp only [G, gb_ge L c _ _ (show L ≤ j by omega)]
    exact MomV.smul (fun _ => Mom.coord (ι := Idx n L) _) (-(n : ℝ)⁻¹)
  | k + 1, j, hk => by
    simp only [G, gb_lt L c _ _ (show j < L by omega)]
    exact (((MomM.const 1).add ((momM_Wt L j).smul c)).transpose).mulVec (momV_G k (j + 1) (by omega))

lemma momV_xs : ∀ l, MomV fun ω : Idx n L → ℝ => xs c e (Wt L ω) l
  | 0 => fun _ => Mom.const _
  | l + 1 => (momV_xs l).add (((momM_Wt L l).mulVec (momV_xs l)).smul c)

lemma momM_Mm : ∀ l, MomM fun ω : Idx n L → ℝ => Mm L c η ηE e ω l
  | 0 => MomM.const _
  | l + 1 => by
    have hA : MomM fun ω : Idx n L → ℝ => 1 + c • Wt L ω l := (MomM.const 1).add ((momM_Wt L l).smul c)
    exact ((hA.mul (momM_Mm l)).mul hA.transpose).sub
      (MomM.fun_smul_one (((momV_xs L c e l).dot (momV_xs L c e l)).const_mul _))

lemma momV_DX : ∀ l, MomV fun ω : Idx n L → ℝ => DX L c η ηE e ω l
  | 0 => (momV_G L c _ 0 rfl).smul _
  | l + 1 => by
    simp only [DX, dxs]
    exact ((momV_DX l).add (((momM_Wt L l).mulVec (momV_DX l)).smul c)).sub
      (MomV.fun_smul (((momV_xs L c e l).dot (momV_xs L c e l)).const_mul _) (momV_G L c _ (l + 1) rfl))

/-! ### Isotropy of the backward signal (signed permutations of every block and the readout) -/

/-- The signed permutation matrix S_{ik} = d_i [k = τ i]. -/
def spm (τ : Equiv.Perm (Fin n)) (d : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ := fun i k => if k = τ i then d i else 0

lemma spm_orth (τ : Equiv.Perm (Fin n)) {d : Fin n → ℝ} (hd : ∀ a, d a * d a = 1) : (spm τ d)ᵀ * spm τ d = 1 := by
  ext k l
  simp only [mul_apply, transpose_apply, spm, one_apply, mul_ite, ite_mul, zero_mul, mul_zero]
  rw [Finset.sum_eq_single (τ.symm k)]
  · by_cases hkl : k = l
    · subst hkl
      simp [hd]
    · simp [hkl, Ne.symm hkl]
  · intro i _ hi
    have : k ≠ τ i := fun h => hi (by rw [h, Equiv.symm_apply_apply])
    simp [this]
  · simp

/-- The coordinate map ω ↦ (S Z_m Sᵀ, S v) of a signed permutation. -/
def symIdx (τ : Equiv.Perm (Fin n)) : Idx n L ≃ Idx n L :=
  Equiv.sumCongr (Equiv.prodCongr (Equiv.refl _) (Equiv.prodCongr τ τ)) τ

/-- The signs of the coordinate map. -/
def symSign (d : Fin n → ℝ) : Idx n L → ℝ
  | .inl p => d p.2.1 * d p.2.2
  | .inr i => d i

lemma Wt_sym (τ : Equiv.Perm (Fin n)) (d : Fin n → ℝ) (ω : Idx n L → ℝ) (m : ℕ) :
    Wt L (fun i => symSign L d i * ω (symIdx L τ i)) m = spm τ d * Wt L ω m * (spm τ d)ᵀ := by
  funext i j
  simp only [mul_apply, transpose_apply, spm, ite_mul, zero_mul, mul_ite, mul_zero, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true]
  unfold Wt
  split_ifs
  · simp only [symSign, symIdx, Equiv.sumCongr_apply, Sum.map_inl, Equiv.prodCongr_apply, Equiv.coe_refl,
      Prod.map_apply, id_eq]
    ring
  · simp

lemma rd_sym (τ : Equiv.Perm (Fin n)) (d : Fin n → ℝ) (ω : Idx n L → ℝ) :
    rd L (fun i => symSign L d i * ω (symIdx L τ i)) = spm τ d *ᵥ rd L ω := by
  funext i
  simp [rd, symSign, symIdx, mulVec, dotProduct, spm]

/-- E[g_a g_b] is invariant under the signed permutations g ↦ (d_a g_{τ a}). -/
lemma integral_G_sym (τ : Equiv.Perm (Fin n)) {d : Fin n → ℝ} (hd : ∀ a, d a * d a = 1) (j : ℕ) (a b : Fin n) :
    ∫ ω, G L c ω j a * G L c ω j b ∂(gaussPi (Idx n L))
      = ∫ ω, (d a * G L c ω j (τ a)) * (d b * G L c ω j (τ b)) ∂(gaussPi (Idx n L)) := by
  have hσ : ∀ i, symSign L d i * symSign L d i = 1 := fun i => by
    cases i with
    | inl p => calc _ = (d p.2.1 * d p.2.1) * (d p.2.2 * d p.2.2) := by simp only [symSign]; ring
        _ = 1 := by rw [hd, hd, one_mul]
    | inr i => exact hd i
  have hT := signed_perm_preserving (symIdx L τ) (symSign L d) hσ
  have hG : ∀ ω : Idx n L → ℝ, G L c (fun i => symSign L d i * ω (symIdx L τ i)) j = spm τ d *ᵥ G L c ω j :=
    fun ω => by
      unfold G
      rw [show Wt L (fun i => symSign L d i * ω (symIdx L τ i)) = fun m => spm τ d * Wt L ω m * (spm τ d)ᵀ from
        funext (Wt_sym L τ d ω), rd_sym]
      exact gb_conj L c _ (spm_orth τ hd) _ _ _ j rfl
  have hc := continuous_G (n := n) L c (L - j) j rfl
  rw [← integral_comp_preserving hT (f := fun ω => G L c ω j a * G L c ω j b)
    (((continuous_apply a).comp hc).mul ((continuous_apply b).comp hc)).aestronglyMeasurable]
  simp only [hG]
  simp [mulVec, dotProduct, spm]

lemma iso_off (j : ℕ) {a b : Fin n} (hab : a ≠ b) :
    ∫ ω, G L c ω j a * G L c ω j b ∂(gaussPi (Idx n L)) = 0 := by
  have h := integral_G_sym L c 1 (d := fun k => if k = a then -1 else 1) (fun k => by split_ifs <;> norm_num) j a b
  simp only [Equiv.Perm.coe_one, id_eq, ite_true, hab.symm, ite_false, one_mul, neg_mul, integral_neg] at h
  linarith

lemma iso_diag (j : ℕ) (a b : Fin n) :
    ∫ ω, G L c ω j a * G L c ω j a ∂(gaussPi (Idx n L)) = ∫ ω, G L c ω j b * G L c ω j b ∂(gaussPi (Idx n L)) := by
  have h := integral_G_sym L c (Equiv.swap a b) (d := fun _ => 1) (fun _ => by norm_num) j a a
  simpa using h


/-! ### The prefix matrix and the sign flip of one block -/

/-- P_j of the network at ω. -/
noncomputable def Pm (ω : Idx n L → ℝ) (j : ℕ) : Matrix (Fin n) (Fin n) ℝ := Ps c η ηE e (Wt L ω) j

/-- The prop prefix sum is the prefix matrix applied to the backward signal at its own stream. -/
lemma sum_Qv_eq (ω : Idx n L → ℝ) {j : ℕ} (hj : j ≤ L) :
    ∑ l ∈ range j, Qv L c η ηE e ω l = Pm L c η ηE e ω j *ᵥ G L c ω j :=
  sum_Q_eq L c η ηE e (Wt L ω) (rd L ω) j hj

lemma Pm_congr {ω ω' : Idx n L → ℝ} {l : ℕ} (h : ∀ i, bidx L i < l → ω i = ω' i) :
    Pm L c η ηE e ω l = Pm L c η ηE e ω' l :=
  Ps_congr c η ηE e l fun m hm => Wt_congr L fun i hi => h i (by omega)

lemma continuous_Pm : ∀ l, Continuous fun ω : Idx n L → ℝ => Pm L c η ηE e ω l
  | 0 => continuous_const
  | l + 1 => by
    have hA : Continuous fun ω : Idx n L → ℝ => 1 + c • Wt L ω l :=
      ((continuous_Wt (n := n) L l).const_smul c).const_add 1
    exact ((continuous_Pm l).add (((continuous_Wt (n := n) L l).matrix_mul
      (continuous_Mm L c η ηE e l)).const_smul c)).matrix_mul hA.matrix_transpose

lemma momM_Pm : ∀ l, MomM fun ω : Idx n L → ℝ => Pm L c η ηE e ω l
  | 0 => MomM.const _
  | l + 1 => by
    have hA : MomM fun ω : Idx n L → ℝ => 1 + c • Wt L ω l := (MomM.const 1).add ((momM_Wt L l).smul c)
    exact ((momM_Pm l).add (((momM_Wt L l).mul (momM_Mm L c η ηE e l)).smul c)).mul hA.transpose

/-- The sign flip B_m ↦ -B_m of block m. -/
def flip (m : ℕ) (ω : Idx n L → ℝ) : Idx n L → ℝ := fun i => (if bidx L i = m then -1 else 1) * ω i

lemma flip_preserving (m : ℕ) : MeasurePreserving (flip L m) (gaussPi (Idx n L)) (gaussPi (Idx n L)) :=
  signed_perm_preserving (Equiv.refl _) _ fun i => by split_ifs <;> norm_num

lemma flip_of_ne {m : ℕ} (ω : Idx n L → ℝ) {i : Idx n L} (h : bidx L i ≠ m) : flip L m ω i = ω i := by
  simp [flip, h]

lemma Wt_flip (m : ℕ) (ω : Idx n L → ℝ) : Wt L (flip L m ω) m = -Wt L ω m := by
  funext a b
  rw [Matrix.neg_apply]
  unfold Wt
  split_ifs
  · simp [flip, bidx, neg_div]
  · simp

lemma G_flip {m j : ℕ} (ω : Idx n L → ℝ) (hmj : m < j) (hj : j ≤ L) : G L c (flip L m ω) j = G L c ω j :=
  G_congr L c hj fun i hi => flip_of_ne L ω (by omega)

lemma Mm_flip {m j : ℕ} (ω : Idx n L → ℝ) (hjm : j ≤ m) : Mm L c η ηE e (flip L m ω) j = Mm L c η ηE e ω j :=
  Mm_congr L c η ηE e fun i hi => flip_of_ne L ω (by omega)

lemma Pm_flip {m j : ℕ} (ω : Idx n L → ℝ) (hjm : j ≤ m) : Pm L c η ηE e (flip L m ω) j = Pm L c η ηE e ω j :=
  Pm_congr L c η ηE e fun i hi => flip_of_ne L ω (by omega)

/-- Under the sign flip of block m: if f = p + o and f ∘ flip = p - o, then E f² = E p² + E o². -/
lemma integral_sq_flip (m : ℕ) {f p o : (Idx n L → ℝ) → ℝ} (hp : Mom p) (ho : Mom o)
    (hf : ∀ ω, f ω = p ω + o ω) (hff : ∀ ω, f (flip L m ω) = p ω - o ω) :
    ∫ ω, f ω ^ 2 ∂(gaussPi (Idx n L)) = ∫ ω, p ω ^ 2 ∂(gaussPi (Idx n L)) + ∫ ω, o ω ^ 2 ∂(gaussPi (Idx n L)) := by
  have hsq : ∀ {q : (Idx n L → ℝ) → ℝ}, Mom q → Mom fun ω => q ω ^ 2 := fun hq => (hq.mul hq).congr fun ω => sq _
  have hfm : Mom f := (hp.add ho).congr hf
  have h1 := integral_comp_preserving (flip_preserving L m) (hsq hfm).integrable.1
  simp only [hff, hf] at h1
  simp only [hf]
  have h2 : ∫ ω, (p ω + o ω) ^ 2 ∂(gaussPi (Idx n L)) + ∫ ω, (p ω - o ω) ^ 2 ∂(gaussPi (Idx n L))
      = 2 * ∫ ω, p ω ^ 2 ∂(gaussPi (Idx n L)) + 2 * ∫ ω, o ω ^ 2 ∂(gaussPi (Idx n L)) := by
    rw [← integral_add (hsq (hp.add ho)).integrable (hsq (hp.sub ho)).integrable, ← integral_const_mul,
      ← integral_const_mul, ← integral_add ((hsq hp).const_mul 2).integrable ((hsq ho).const_mul 2).integrable]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
  linarith

/-- The squared Frobenius norm. -/
def frob (A : Matrix (Fin n) (Fin n) ℝ) : ℝ := ∑ i, ∑ k, A i k ^ 2

lemma frob_nonneg (A : Matrix (Fin n) (Fin n) ℝ) : 0 ≤ frob A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma frob_transpose (A : Matrix (Fin n) (Fin n) ℝ) : frob Aᵀ = frob A := by
  simp only [frob, transpose_apply]
  exact Finset.sum_comm

lemma frob_smul (r : ℝ) (A : Matrix (Fin n) (Fin n) ℝ) : frob (r • A) = r ^ 2 * frob A := by
  simp only [frob, Matrix.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]

lemma frob_add_le (A B : Matrix (Fin n) (Fin n) ℝ) : frob (A + B) ≤ 2 * frob A + 2 * frob B := by
  simp only [frob, Matrix.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => by nlinarith [sq_nonneg (A i k - B i k)]

lemma frob_add_smul_le (r : ℝ) (A B : Matrix (Fin n) (Fin n) ℝ) :
    frob (A + r ^ 2 • B) ≤ (1 + r ^ 2) * frob A + (r ^ 2 + r ^ 4) * frob B := by
  simp only [frob, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => by
    nlinarith [mul_nonneg (sq_nonneg r) (sq_nonneg (A i k - B i k))]

lemma momF {A : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hA : MomM A) : Mom fun ω => frob (A ω) :=
  Mom.sum _ fun i _ => Mom.sum _ fun k _ => ((hA i k).mul (hA i k)).congr fun _ => sq _

/-- E‖F‖² = E‖P‖² + E‖O‖² when F = P + O and F ∘ flip = P - O (the odd part is orthogonal to the even part). -/
lemma integral_frob_flip (m : ℕ) {F P O : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hP : MomM P) (hO : MomM O)
    (hF : ∀ ω, F ω = P ω + O ω) (hFf : ∀ ω, F (flip L m ω) = P ω - O ω) :
    ∫ ω, frob (F ω) ∂(gaussPi (Idx n L))
      = ∫ ω, frob (P ω) ∂(gaussPi (Idx n L)) + ∫ ω, frob (O ω) ∂(gaussPi (Idx n L)) := by
  have hsq : ∀ {A : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ}, MomM A → ∀ i k, Mom fun ω => A ω i k ^ 2 :=
    fun hA i k => ((hA i k).mul (hA i k)).congr fun ω => sq _
  have hFm : MomM F := fun i k => ((hP i k).add (hO i k)).congr fun ω => by rw [hF]; rfl
  have hint : ∀ {A : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ}, MomM A →
      ∫ ω, frob (A ω) ∂(gaussPi (Idx n L)) = ∑ i, ∑ k, ∫ ω, A ω i k ^ 2 ∂(gaussPi (Idx n L)) := fun hA => by
    simp only [frob]
    rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun k _ => hsq hA i k).integrable]
    exact Finset.sum_congr rfl fun i _ => integral_finsetSum _ fun k _ => (hsq hA i k).integrable
  rw [hint hFm, hint hP, hint hO, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => integral_sq_flip L m (hP i k) (hO i k) (fun ω => ?_) fun ω => ?_
  · rw [hF]
    rfl
  · rw [hFf]
    rfl

lemma Pm_succ (ω : Idx n L → ℝ) (m : ℕ) : Pm L c η ηE e ω (m + 1)
    = (Pm L c η ηE e ω m + c • (Wt L ω m * Mm L c η ηE e ω m)) * (1 + c • Wt L ω m)ᵀ := rfl

lemma step_expand (c : ℝ) (A B M : Matrix (Fin n) (Fin n) ℝ) :
    (A + c • (B * M)) * (1 + c • B)ᵀ = (A + c ^ 2 • (B * M * Bᵀ)) + c • (A * Bᵀ + B * M) := by
  simp only [transpose_add, transpose_one, transpose_smul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_one,
    Matrix.mul_smul, Matrix.smul_mul, smul_smul, smul_add, Matrix.mul_assoc]
  rw [sq]
  abel

variable [NeZero n]

lemma Wt_mulVec (l : Fin L) (ω : Idx n L → ℝ) (u : Fin n → ℝ) (r : Fin n) :
    (Wt L ω l *ᵥ u) r = (Real.sqrt n)⁻¹ * ∑ j, ω (.inl (l, r, j)) * u j := by
  simp only [mulVec, dotProduct, Wt, l.2, dite_true, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma inv_sqrt_sq : ((Real.sqrt n)⁻¹) ^ 2 = (n : ℝ)⁻¹ := by
  rw [inv_pow, Real.sq_sqrt (Nat.cast_nonneg n)]

/-- The coordinates outside block l. -/
def Tout (l : Fin L) : Finset (Idx n L) := univ.filter fun i => bidx L i ≠ l

lemma mem_Tout {l : Fin L} {i : Idx n L} : i ∈ Tout L l ↔ bidx L i ≠ l := by simp [Tout]

lemma Mm_dep (l : Fin L) (ω ω' : Idx n L → ℝ) (h : ∀ t ∈ Tout L l, ω t = ω' t) :
    Mm L c η ηE e ω l = Mm L c η ηE e ω' l :=
  Mm_congr L c η ηE e fun i hi => h i ((mem_Tout L).2 (by omega))

/-! ### The Gaussian moments of one block -/

/-- The coordinates outside the rows r' ≠ r of block l. -/
def Trow (l : Fin L) (r : Fin n) : Finset (Idx n L) := univ.filter fun i => bidx L i ≠ l ∨ row L i = r

lemma mem_Trow {l : Fin L} {r : Fin n} {i : Idx n L} : i ∈ Trow L l r ↔ bidx L i ≠ l ∨ row L i = r := by
  simp [Trow]

/-- Row r of B_m u: E((B_m u)_r)² = E|u|²/n when u does not read row r of block m. -/
lemma integral_row_sq (m : Fin L) (r : Fin n) (T : Finset (Idx n L)) (hT : ∀ j, (Sum.inl (m, r, j) : Idx n L) ∉ T)
    {u : (Idx n L → ℝ) → Fin n → ℝ} (hu : MomV u) (hum : Measurable u)
    (hud : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ T, ω t = ω' t) → u ω = u ω') :
    ∫ ω, ((Wt L ω m *ᵥ u ω) r) ^ 2 ∂(gaussPi (Idx n L)) = (n : ℝ)⁻¹ * ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L)) := by
  simp_rw [Wt_mulVec, mul_pow, inv_sqrt_sq]
  rw [integral_const_mul, integral_dot_sq (fun j => .inl (m, r, j)) (fun j j' h => by simpa using h) T hT hu hum hud]

lemma momV_row {A : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hA : MomM A) (i : Fin n) : MomV fun ω => A ω i :=
  fun j => hA i j

/-- E‖A B_mᵀ‖² = E‖A‖² when A does not read block m. -/
lemma integral_frob_mul_Wt (m : Fin L) {A : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hAc : Continuous A)
    (hA : MomM A) (hAd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L m, ω t = ω' t) → A ω = A ω') :
    ∫ ω, frob (A ω * (Wt L ω m)ᵀ) ∂(gaussPi (Idx n L)) = ∫ ω, frob (A ω) ∂(gaussPi (Idx n L)) := by
  have e : ∀ ω, frob (A ω * (Wt L ω m)ᵀ) = ∑ i, ∑ k, ((Wt L ω m *ᵥ A ω i) k) ^ 2 := fun ω => by
    simp only [frob, mul_apply, transpose_apply, mulVec, dotProduct, mul_comm]
  have hrow : ∀ i k, ∫ ω, ((Wt L ω m *ᵥ A ω i) k) ^ 2 ∂(gaussPi (Idx n L))
      = (n : ℝ)⁻¹ * ∫ ω, A ω i ⬝ᵥ A ω i ∂(gaussPi (Idx n L)) := fun i k =>
    integral_row_sq L m k (Tout L m) (fun j => by rw [mem_Tout]; simp [bidx]) (momV_row L hA i)
      (continuous_pi fun j => hAc.matrix_elem i j).measurable fun ω ω' h => by rw [hAd ω ω' h]
  have hmom : ∀ i k, Mom fun ω => ((Wt L ω m *ᵥ A ω i) k) ^ 2 := fun i k =>
    ((((momM_Wt L m).mulVec (momV_row L hA i)) k).mul (((momM_Wt L m).mulVec (momV_row L hA i)) k)).congr
      fun _ => sq _
  simp_rw [e]
  simp only [frob]
  rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun k _ => hmom i k).integrable,
    integral_finsetSum _ fun i _ => (Mom.sum _ fun k _ => ((hA i k).mul (hA i k)).congr fun _ => sq _).integrable]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (NeZero.ne n)
  rw [integral_finsetSum _ fun k _ => (hmom i k).integrable, Finset.sum_congr rfl fun k _ => hrow i k,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ hn, one_mul]
  simp only [dotProduct, sq]

/-- E‖B_m M‖² = E‖M‖² when M does not read block m. -/
lemma integral_frob_Wt_mul (m : Fin L) {M : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hMc : Continuous M)
    (hM : MomM M) (hMd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L m, ω t = ω' t) → M ω = M ω') :
    ∫ ω, frob (Wt L ω m * M ω) ∂(gaussPi (Idx n L)) = ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := by
  have h := integral_frob_mul_Wt L m hMc.matrix_transpose hM.transpose fun ω ω' h => by rw [hMd ω ω' h]
  simp only [← transpose_mul, frob_transpose] at h
  exact h

/-- E‖B_m M B_mᵀ‖² ≤ 3 E‖M‖² when M does not read block m: distinct rows of B_m are independent, the diagonal is
    the fourth Gaussian moment (`integral_sq_norm_mul`). -/
lemma integral_frob_Wt_mul_mul (m : Fin L) {M : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hMc : Continuous M)
    (hM : MomM M) (hMd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L m, ω t = ω' t) → M ω = M ω') :
    ∫ ω, frob (Wt L ω m * M ω * (Wt L ω m)ᵀ) ∂(gaussPi (Idx n L)) ≤ 3 * ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (NeZero.ne n)
  have hn0 : (0 : ℝ) < n := lt_of_le_of_ne (Nat.cast_nonneg n) (Ne.symm hn)
  set u := fun (k : Fin n) (ω : Idx n L → ℝ) => M ω *ᵥ fun b => Wt L ω m k b with hu
  set z := fun (k : Fin n) (ω : Idx n L → ℝ) (p : Fin n) => ω (.inl (m, k, p)) with hz
  have hWk : ∀ k ω, (fun b => Wt L ω m k b) = (Real.sqrt n)⁻¹ • z k ω := fun k ω => by
    funext b
    simp [Wt, z, div_eq_inv_mul]
  have e : ∀ ω, frob (Wt L ω m * M ω * (Wt L ω m)ᵀ) = ∑ k, ∑ i, ((Wt L ω m *ᵥ u k ω) i) ^ 2 := fun ω => by
    rw [frob, Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => ?_
    simp only [u, mulVec_mulVec]
    simp [mul_apply, mulVec, dotProduct]
  have huc : ∀ k, Continuous (u k) := fun k =>
    hMc.matrix_mulVec (continuous_pi fun b => (continuous_Wt (n := n) L m).matrix_elem k b)
  have hum : ∀ k, MomV (u k) := fun k => hM.mulVec fun b => momM_Wt L m k b
  have hud : ∀ k ω ω', (∀ t ∈ Trow L m k, ω t = ω' t) → u k ω = u k ω' := fun k ω ω' h => by
    have hout : ∀ t ∈ Tout L m, ω t = ω' t := fun t ht => h t ((mem_Trow L).2 (Or.inl ((mem_Tout L).1 ht)))
    have hzk : z k ω = z k ω' := funext fun p => h _ ((mem_Trow L).2 (Or.inr rfl))
    simp only [u, hMd ω ω' hout, hWk, hzk]
  have hsq : ∀ k i, Mom fun ω => ((Wt L ω m *ᵥ u k ω) i) ^ 2 := fun k i =>
    ((((momM_Wt L m).mulVec (hum k)) i).mul (((momM_Wt L m).mulVec (hum k)) i)).congr fun _ => sq _
  have hoff : ∀ k i, i ≠ k → ∫ ω, ((Wt L ω m *ᵥ u k ω) i) ^ 2 ∂(gaussPi (Idx n L))
      = (n : ℝ)⁻¹ * ∫ ω, u k ω ⬝ᵥ u k ω ∂(gaussPi (Idx n L)) := fun k i hik =>
    integral_row_sq L m i (Trow L m k) (fun j => by rw [mem_Trow]; simp [bidx, row, hik]) (hum k)
      (huc k).measurable (hud k)
  have hdiag : ∀ k, ∫ ω, ((Wt L ω m *ᵥ u k ω) k) ^ 2 ∂(gaussPi (Idx n L))
      ≤ (n + 2) / n ^ 2 * ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := fun k => by
    have hs : Function.Injective fun p : Fin n => (Sum.inl (m, k, p) : Idx n L) := fun p p' h => by simpa using h
    have hsT : ∀ p, (Sum.inl (m, k, p) : Idx n L) ∉ Tout L m := fun p => by rw [mem_Tout]; simp [bidx]
    have hzm : ∀ p, Mom fun ω : Idx n L → ℝ => z k ω p := fun p => Mom.coord _
    have hMz : MomV fun ω : Idx n L → ℝ => fun i => ∑ j, M ω i j * z k ω j := fun i =>
      Mom.sum _ fun j _ => (hM i j).mul (hzm j)
    have hpt : ∀ ω, ((Wt L ω m *ᵥ u k ω) k) ^ 2
        ≤ (n : ℝ)⁻¹ ^ 2 * ((∑ p, z k ω p ^ 2) * ∑ i, (∑ j, M ω i j * z k ω j) ^ 2) := fun ω => by
      have h1 : (Wt L ω m *ᵥ u k ω) k = (n : ℝ)⁻¹ * ∑ i, z k ω i * ∑ j, M ω i j * z k ω j := by
        rw [Wt_mulVec]
        simp only [u, hWk, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct, Finset.mul_sum]
        rw [← inv_sqrt_sq (n := n)]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by simp only [z]; ring
      rw [h1, mul_pow]
      exact mul_le_mul_of_nonneg_left (Finset.sum_mul_sq_le_sq_mul_sq _ _ _) (sq_nonneg _)
    have hY : Mom fun ω => (∑ p, z k ω p ^ 2) * ∑ i, (∑ j, M ω i j * z k ω j) ^ 2 :=
      (Mom.sum _ fun p _ => ((hzm p).mul (hzm p)).congr fun _ => sq _).mul
        (Mom.sum _ fun i _ => ((hMz i).mul (hMz i)).congr fun _ => sq _)
    refine (integral_mono (hsq k k).integrable (hY.const_mul _).integrable hpt).trans (le_of_eq ?_)
    rw [integral_const_mul, integral_sq_norm_mul (fun p => .inl (m, k, p)) hs (Tout L m) hsT hM
      (fun i j => (hMc.matrix_elem i j).measurable) hMd]
    simp only [frob]
    field_simp
  have hcol : ∑ k, ∫ ω, u k ω ⬝ᵥ u k ω ∂(gaussPi (Idx n L)) = ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := by
    rw [← integral_finsetSum _ fun k _ => ((hum k).dot (hum k)).integrable,
      ← integral_frob_mul_Wt L m hMc hM hMd]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [frob, u, dotProduct, mulVec, mul_apply, transpose_apply, sq]
    exact Finset.sum_comm
  have hF0 : 0 ≤ ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := integral_nonneg fun ω => frob_nonneg _
  have hk : ∀ k, ∑ i, ∫ ω, ((Wt L ω m *ᵥ u k ω) i) ^ 2 ∂(gaussPi (Idx n L))
      ≤ (n + 2) / n ^ 2 * ∫ ω, frob (M ω) ∂(gaussPi (Idx n L))
        + (n - 1) / n * ∫ ω, u k ω ⬝ᵥ u k ω ∂(gaussPi (Idx n L)) := fun k => by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k),
      Finset.sum_congr rfl fun i hi => hoff k i (Finset.ne_of_mem_erase hi), Finset.sum_const,
      Finset.card_erase_of_mem (Finset.mem_univ k), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Nat.cast_pred (Nat.pos_of_ne_zero (NeZero.ne n))]
    have := hdiag k
    have e2 : ((n : ℝ) - 1) * ((n : ℝ)⁻¹ * ∫ ω, u k ω ⬝ᵥ u k ω ∂(gaussPi (Idx n L)))
        = (n - 1) / n * ∫ ω, u k ω ⬝ᵥ u k ω ∂(gaussPi (Idx n L)) := by ring
    linarith
  simp_rw [e]
  rw [integral_finsetSum _ fun k _ => (Mom.sum _ fun i _ => hsq k i).integrable]
  simp_rw [fun k => integral_finsetSum (μ := gaussPi (Idx n L)) _ fun i (_ : i ∈ univ) => (hsq k i).integrable]
  refine (Finset.sum_le_sum fun k _ => hk k).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum,
    hcol]
  have e3 : (n : ℝ) * ((n + 2) / n ^ 2 * ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)))
      + (n - 1) / n * ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) = (2 + 1 / n) * ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := by
    field_simp
    ring
  rw [e3]
  have h1n : 1 / (n : ℝ) ≤ 1 := by
    rw [div_le_one hn0]
    exact_mod_cast Nat.one_le_iff_ne_zero.2 (NeZero.ne n)
  nlinarith

/-! ### The prefix recursion and the prefix bound -/

/-- **One step of the prefix matrix**: E‖P_{m+1}‖² ≤ (1 + 3c²) E‖P_m‖² + c² (5 + 3c²) E‖M_m‖². The part odd in B_m,
    c (P_m B_mᵀ + B_m M_m), is orthogonal to the even part P_m + c² B_m M_m B_mᵀ (`integral_frob_flip`). -/
theorem integral_frob_Pm_succ (m : Fin L) :
    ∫ ω, frob (Pm L c η ηE e ω (m + 1)) ∂(gaussPi (Idx n L))
      ≤ (1 + 3 * c ^ 2) * ∫ ω, frob (Pm L c η ηE e ω m) ∂(gaussPi (Idx n L))
        + c ^ 2 * (5 + 3 * c ^ 2) * ∫ ω, frob (Mm L c η ηE e ω m) ∂(gaussPi (Idx n L)) := by
  set A := fun ω => Pm L c η ηE e ω m
  set M := fun ω => Mm L c η ηE e ω m
  set B := fun ω : Idx n L → ℝ => Wt L ω m
  have hAc : Continuous A := continuous_Pm L c η ηE e m
  have hMc : Continuous M := continuous_Mm L c η ηE e m
  have hA : MomM A := momM_Pm L c η ηE e m
  have hM : MomM M := momM_Mm L c η ηE e m
  have hB : MomM B := momM_Wt L m
  have hAd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L m, ω t = ω' t) → A ω = A ω' := fun ω ω' h =>
    Pm_congr L c η ηE e fun i hi => h i ((mem_Tout L).2 (by omega))
  have hMd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L m, ω t = ω' t) → M ω = M ω' := Mm_dep L c η ηE e m
  have hP : MomM fun ω => A ω + c ^ 2 • (B ω * M ω * (B ω)ᵀ) := hA.add (((hB.mul hM).mul hB.transpose).smul _)
  have hO : MomM fun ω => c • (A ω * (B ω)ᵀ + B ω * M ω) := ((hA.mul hB.transpose).add (hB.mul hM)).smul _
  have hsplit := integral_frob_flip L m (F := fun ω => Pm L c η ηE e ω (m + 1)) hP hO
    (fun ω => by rw [Pm_succ, step_expand]) fun ω => by
      rw [Pm_succ, Pm_flip L c η ηE e ω le_rfl, Mm_flip L c η ηE e ω le_rfl, Wt_flip, step_expand]
      simp only [transpose_neg, Matrix.mul_neg, Matrix.neg_mul, neg_neg, smul_add, smul_neg, A, B, M]
      abel
  have hBMB := integral_frob_Wt_mul_mul L m hMc hM hMd
  have hAB := integral_frob_mul_Wt L m hAc hA hAd
  have hBM := integral_frob_Wt_mul L m hMc hM hMd
  have hPle : ∫ ω, frob (A ω + c ^ 2 • (B ω * M ω * (B ω)ᵀ)) ∂(gaussPi (Idx n L))
      ≤ (1 + c ^ 2) * ∫ ω, frob (A ω) ∂(gaussPi (Idx n L))
        + (c ^ 2 + c ^ 4) * ∫ ω, frob (B ω * M ω * (B ω)ᵀ) ∂(gaussPi (Idx n L)) := by
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_add ((momF L hA).const_mul _).integrable ((momF L ((hB.mul hM).mul hB.transpose)).const_mul _).integrable]
    exact integral_mono (momF L hP).integrable (((momF L hA).const_mul _).add
      ((momF L ((hB.mul hM).mul hB.transpose)).const_mul _)).integrable fun ω => frob_add_smul_le c _ _
  have hOle : ∫ ω, frob (c • (A ω * (B ω)ᵀ + B ω * M ω)) ∂(gaussPi (Idx n L))
      ≤ 2 * c ^ 2 * ∫ ω, frob (A ω * (B ω)ᵀ) ∂(gaussPi (Idx n L))
        + 2 * c ^ 2 * ∫ ω, frob (B ω * M ω) ∂(gaussPi (Idx n L)) := by
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_add ((momF L (hA.mul hB.transpose)).const_mul _).integrable ((momF L (hB.mul hM)).const_mul _).integrable]
    refine integral_mono (momF L hO).integrable (((momF L (hA.mul hB.transpose)).const_mul _).add
      ((momF L (hB.mul hM)).const_mul _)).integrable fun ω => ?_
    have := frob_add_le (A ω * (B ω)ᵀ) (B ω * M ω)
    simp only [frob_smul]
    nlinarith [sq_nonneg c]
  have hc2 := sq_nonneg c
  have hc4 : 0 ≤ c ^ 2 + c ^ 4 := by positivity
  have hM0 : 0 ≤ ∫ ω, frob (M ω) ∂(gaussPi (Idx n L)) := integral_nonneg fun ω => frob_nonneg _
  rw [hsplit]
  rw [hAB, hBM] at hOle
  nlinarith [mul_le_mul_of_nonneg_left hBMB hc4]

/-- **Isotropy**: E|A g_j|² = (E|g_j|² / n) E‖A‖² when A reads only the blocks before j (A and g_j read disjoint
    blocks, and E g_j g_jᵀ ∝ I by the signed-permutation symmetry `integral_G_sym`). -/
lemma integral_Ag {j : ℕ} (hj : j ≤ L) {A : (Idx n L → ℝ) → Matrix (Fin n) (Fin n) ℝ} (hAc : Continuous A)
    (hA : MomM A) (hAd : ∀ ω ω' : Idx n L → ℝ, (∀ i, bidx L i < j → ω i = ω' i) → A ω = A ω') :
    ∫ ω, (A ω *ᵥ G L c ω j) ⬝ᵥ (A ω *ᵥ G L c ω j) ∂(gaussPi (Idx n L))
      = (n : ℝ)⁻¹ * (∫ ω, G L c ω j ⬝ᵥ G L c ω j ∂(gaussPi (Idx n L))) * ∫ ω, frob (A ω) ∂(gaussPi (Idx n L)) := by
  set S : Finset (Idx n L) := univ.filter fun i => bidx L i < j
  set T : Finset (Idx n L) := univ.filter fun i => j ≤ bidx L i
  have hST : Disjoint S T := by
    simp only [S, T, Finset.disjoint_filter]
    intro i _ h1 h2
    omega
  have hgc := continuous_G (n := n) L c (L - j) j rfl
  have hAm : ∀ i a, Measurable fun ω => A ω i a := fun i a => (hAc.matrix_elem i a).measurable
  have hgm : ∀ a, Measurable fun ω : Idx n L → ℝ => G L c ω j a := fun a => ((continuous_apply a).comp hgc).measurable
  have hg := momV_G (n := n) L c _ j rfl
  set s0 := ∫ ω, G L c ω j 0 * G L c ω j 0 ∂(gaussPi (Idx n L))
  have hiso : ∀ a b, ∫ ω, G L c ω j a * G L c ω j b ∂(gaussPi (Idx n L)) = if a = b then s0 else 0 := fun a b => by
    split_ifs with hab
    · subst hab
      exact iso_diag L c _ a 0
    · exact iso_off L c _ hab
  have hfac : ∀ i a b, ∫ ω, (A ω i a * A ω i b) * (G L c ω j a * G L c ω j b) ∂(gaussPi (Idx n L))
      = (∫ ω, A ω i a * A ω i b ∂(gaussPi (Idx n L))) * if a = b then s0 else 0 := fun i a b => by
    rw [← hiso]
    exact integral_mul_disjoint S T hST ((hAm i a).mul (hAm i b)) ((hgm a).mul (hgm b))
      (fun ω ω' h => by rw [hAd ω ω' fun t ht => h t (by simp [S, ht])])
      (fun ω ω' h => by rw [G_congr L c hj fun t ht => h t (by simp [T, ht])])
  have hterm : ∀ i a b, Mom fun ω : Idx n L → ℝ => (A ω i a * A ω i b) * (G L c ω j a * G L c ω j b) :=
    fun i a b => ((hA i a).mul (hA i b)).mul ((hg a).mul (hg b))
  have eL : ∀ ω, (A ω *ᵥ G L c ω j) ⬝ᵥ (A ω *ᵥ G L c ω j)
      = ∑ i, ∑ a, ∑ b, (A ω i a * A ω i b) * (G L c ω j a * G L c ω j b) := fun ω => by
    simp only [dotProduct, mulVec]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  have hgg : ∫ ω, G L c ω j ⬝ᵥ G L c ω j ∂(gaussPi (Idx n L)) = n * s0 := by
    simp only [dotProduct]
    rw [integral_finsetSum _ fun a _ => ((hg a).mul (hg a)).integrable]
    simp [hiso]
  have hsq : ∀ i a, Mom fun ω => A ω i a ^ 2 := fun i a => ((hA i a).mul (hA i a)).congr fun _ => sq _
  simp_rw [eL]
  rw [hgg, inv_mul_cancel_left₀ (Nat.cast_ne_zero.2 (NeZero.ne n)),
    integral_finsetSum _ fun i _ => (Mom.sum _ fun a _ => Mom.sum _ fun b _ => hterm i a b).integrable]
  simp only [frob]
  rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun a _ => hsq i a).integrable, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun a _ => (Mom.sum _ fun b _ => hterm i a b).integrable,
    integral_finsetSum _ fun a _ => (hsq i a).integrable, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => (hterm i a b).integrable, Finset.sum_congr rfl fun b _ => hfac i a b]
  simp [sq, mul_comm]

/-- E|g_j|² does not grow with j: the part of g_m odd in B_m, c B_mᵀ g_{m+1}, is orthogonal to g_{m+1}. -/
lemma integral_G_sq_succ (m : Fin L) :
    ∫ ω, G L c ω (m + 1) ⬝ᵥ G L c ω (m + 1) ∂(gaussPi (Idx n L))
      ≤ ∫ ω, G L c ω m ⬝ᵥ G L c ω m ∂(gaussPi (Idx n L)) := by
  have hg := momV_G (n := n) L c _ (m + 1) rfl
  have hw : MomV fun ω => c • ((Wt L ω m)ᵀ *ᵥ G L c ω (m + 1)) := ((momM_Wt L m).transpose.mulVec hg).smul c
  have hgm := momV_G (n := n) L c _ m rfl
  have h : ∀ a, ∫ ω, G L c ω m a ^ 2 ∂(gaussPi (Idx n L)) = ∫ ω, G L c ω (m + 1) a ^ 2 ∂(gaussPi (Idx n L))
      + ∫ ω, (c • ((Wt L ω m)ᵀ *ᵥ G L c ω (m + 1))) a ^ 2 ∂(gaussPi (Idx n L)) := fun a =>
    integral_sq_flip L m (hg a) (hw a) (fun ω => by rw [G_succ L c ω m.2]; rfl) fun ω => by
      rw [G_succ L c _ m.2, Wt_flip, G_flip L c ω (by omega) m.2]
      simp [transpose_neg, Matrix.neg_mulVec, sub_eq_add_neg]
  simp only [dotProduct]
  rw [integral_finsetSum _ fun a _ => ((hg a).mul (hg a)).integrable,
    integral_finsetSum _ fun a _ => ((hgm a).mul (hgm a)).integrable]
  refine Finset.sum_le_sum fun a _ => ?_
  have h0 : 0 ≤ ∫ ω, (c • ((Wt L ω m)ᵀ *ᵥ G L c ω (m + 1))) a ^ 2 ∂(gaussPi (Idx n L)) :=
    integral_nonneg fun ω => sq_nonneg _
  simp only [← sq, h a]
  linarith

lemma integral_G_sq_anti {m j : ℕ} (hmj : m ≤ j) (hj : j ≤ L) :
    ∫ ω, G L c ω j ⬝ᵥ G L c ω j ∂(gaussPi (Idx n L)) ≤ ∫ ω, G L c ω m ⬝ᵥ G L c ω m ∂(gaussPi (Idx n L)) := by
  induction j, hmj using Nat.le_induction with
  | base => exact le_rfl
  | succ k _ ih => exact (integral_G_sq_succ L c ⟨k, by omega⟩).trans (ih (by omega))

/-- **The prefix bound at any coupling c**: E|Σ_{l<j} Q_l|² ≤ (1 + 3c²)^j c² (5 + 3c²) Σ_{l<j} E|δx_l|², for every
    width n. Σ_{l<j} Q_l = P_j g_j and δx_l = M_l g_l with P_j, M_l reading the blocks before the backward signal, so
    isotropy turns both sides into E|g|²/n times E‖·‖² (`integral_Ag`); `integral_frob_Pm_succ` is the Gronwall step
    and E|g_j|² ≤ E|g_l|² (`integral_G_sq_anti`) compares the weights. -/
theorem prefix_iso (j : ℕ) (hj : j ≤ L) :
    ∫ ω, (∑ l ∈ range j, Qv L c η ηE e ω l) ⬝ᵥ (∑ l ∈ range j, Qv L c η ηE e ω l) ∂(gaussPi (Idx n L))
      ≤ (1 + 3 * c ^ 2) ^ j * (c ^ 2 * (5 + 3 * c ^ 2)) *
          ∑ l ∈ range j, ∫ ω, DX L c η ηE e ω l ⬝ᵥ DX L c η ηE e ω l ∂(gaussPi (Idx n L)) := by
  set s := fun k => (n : ℝ)⁻¹ * ∫ ω, G L c ω k ⬝ᵥ G L c ω k ∂(gaussPi (Idx n L)) with hs
  set a := fun k => ∫ ω, frob (Pm L c η ηE e ω k) ∂(gaussPi (Idx n L)) with ha
  set μ := fun k => ∫ ω, frob (Mm L c η ηE e ω k) ∂(gaussPi (Idx n L)) with hμ
  set κ := c ^ 2 * (5 + 3 * c ^ 2)
  set r := 1 + 3 * c ^ 2
  have hs0 : ∀ k, 0 ≤ s k := fun k => mul_nonneg (inv_nonneg.2 (Nat.cast_nonneg n))
    (integral_nonneg fun ω => Finset.sum_nonneg fun i _ => mul_self_nonneg _)
  have hμ0 : ∀ k, 0 ≤ μ k := fun k => integral_nonneg fun ω => frob_nonneg _
  have hκ : 0 ≤ κ := by positivity
  have hr : 1 ≤ r := by nlinarith [sq_nonneg c]
  have hQ : ∫ ω, (∑ l ∈ range j, Qv L c η ηE e ω l) ⬝ᵥ (∑ l ∈ range j, Qv L c η ηE e ω l) ∂(gaussPi (Idx n L))
      = s j * a j := by
    simp_rw [sum_Qv_eq L c η ηE e _ hj]
    exact integral_Ag L c hj (continuous_Pm L c η ηE e j) (momM_Pm L c η ηE e j) fun ω ω' h =>
      Pm_congr L c η ηE e h
  have hD : ∀ l ≤ L, ∫ ω, DX L c η ηE e ω l ⬝ᵥ DX L c η ηE e ω l ∂(gaussPi (Idx n L)) = s l * μ l := fun l hl => by
    simp_rw [DX, dxs_eq L c η ηE e _ _ l hl]
    exact integral_Ag L c hl (continuous_Mm L c η ηE e l) (momM_Mm L c η ηE e l) fun ω ω' h =>
      Mm_congr L c η ηE e h
  have hgr : ∀ k ≤ L, a k ≤ r ^ k * κ * ∑ l ∈ range k, μ l := by
    intro k
    induction k with
    | zero => intro _; simp [a, Pm, Ps, frob]
    | succ k ih =>
      intro hk
      have step := integral_frob_Pm_succ L c η ηE e ⟨k, by omega⟩
      have ih' := mul_le_mul_of_nonneg_left (ih (by omega)) (by linarith : (0 : ℝ) ≤ r)
      have hS : 0 ≤ ∑ l ∈ range k, μ l := Finset.sum_nonneg fun l _ => hμ0 l
      have hrk : 1 ≤ r ^ (k + 1) := one_le_pow₀ hr
      rw [sum_range_succ, pow_succ]
      have : κ * μ k ≤ r ^ k * r * κ * μ k := by
        rw [← pow_succ]
        nlinarith [mul_nonneg hκ (hμ0 k)]
      simp only [a, μ] at step ih' this ⊢
      nlinarith
  rw [hQ]
  calc s j * a j ≤ s j * (r ^ j * κ * ∑ l ∈ range j, μ l) := mul_le_mul_of_nonneg_left (hgr j hj) (hs0 j)
    _ = r ^ j * κ * ∑ l ∈ range j, s j * μ l := by rw [← Finset.mul_sum]; ring
    _ ≤ r ^ j * κ * ∑ l ∈ range j, s l * μ l := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l hl => ?_) (by positivity)
        have hlj : l ≤ j := (Finset.mem_range.1 hl).le
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (integral_G_sq_anti L c hlj hj)
          (inv_nonneg.2 (Nat.cast_nonneg n))) (hμ0 l)
    _ = _ := by
        congr 1
        exact Finset.sum_congr rfl fun l hl => (hD l (by have := Finset.mem_range.1 hl; omega)).symm

/-- **The prefix bound of the prop channel** (`assumptions.DEPTH_COHERENCE` in L², the conclusion of `prefix_l2`;
    `DriftHalfBridge.prefix_tangent_executed` is the executed-network form). Linear residual stack at its Gaussian initialisation, first-order change of one SGD step
    (any rates η, ηE), c = c0 / √L, every j ≤ L and every width n:
    E|Σ_{l<j} Q_l|² ≤ e^{3c0²} c0² (5 + 3c0²) / L · Σ_{l<j} E|δx_l|². -/
theorem prefix_tangent (hL : 0 < L) (c0 : ℝ) (j : ℕ) (hj : j ≤ L) :
    ∫ ω, (∑ l ∈ range j, Qv L (c0 / Real.sqrt L) η ηE e ω l) ⬝ᵥ (∑ l ∈ range j, Qv L (c0 / Real.sqrt L) η ηE e ω l)
        ∂(gaussPi (Idx n L))
      ≤ Real.exp (3 * c0 ^ 2) * c0 ^ 2 * (5 + 3 * c0 ^ 2) / L *
          ∑ l ∈ range j, ∫ ω, DX L (c0 / Real.sqrt L) η ηE e ω l ⬝ᵥ DX L (c0 / Real.sqrt L) η ηE e ω l
            ∂(gaussPi (Idx n L)) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have hc2 : (c0 / Real.sqrt L) ^ 2 = c0 ^ 2 / L := by rw [div_pow, Real.sq_sqrt hLR.le]
  have hD : 0 ≤ ∑ l ∈ range j, ∫ ω, DX L (c0 / Real.sqrt L) η ηE e ω l ⬝ᵥ DX L (c0 / Real.sqrt L) η ηE e ω l
      ∂(gaussPi (Idx n L)) := Finset.sum_nonneg fun l _ => integral_nonneg fun ω => Finset.sum_nonneg fun i _ =>
    mul_self_nonneg _
  refine (prefix_iso L _ η ηE e j hj).trans (mul_le_mul_of_nonneg_right ?_ hD)
  rw [hc2]
  have hx : 0 ≤ c0 ^ 2 / L := by positivity
  have hpow : (1 + 3 * (c0 ^ 2 / L)) ^ j ≤ Real.exp (3 * c0 ^ 2) :=
    calc (1 + 3 * (c0 ^ 2 / L)) ^ j ≤ Real.exp (3 * (c0 ^ 2 / L)) ^ j :=
          pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (3 * (c0 ^ 2 / L))]) j
      _ = Real.exp (j * (3 * (c0 ^ 2 / L))) := by rw [← Real.exp_nat_mul]
      _ ≤ Real.exp (3 * c0 ^ 2) := Real.exp_le_exp.2 (by
          rw [show (j : ℝ) * (3 * (c0 ^ 2 / L)) = 3 * c0 ^ 2 * (j / L) by ring]
          exact mul_le_of_le_one_right (by positivity) ((div_le_one hLR).2 (by exact_mod_cast hj)))
  have hk : c0 ^ 2 / L * (5 + 3 * (c0 ^ 2 / L)) ≤ c0 ^ 2 * (5 + 3 * c0 ^ 2) / L := by
    rw [mul_div_right_comm]
    refine mul_le_mul_of_nonneg_left ?_ hx
    have : c0 ^ 2 / L ≤ c0 ^ 2 := div_le_self (sq_nonneg c0) hL1
    linarith
  calc (1 + 3 * (c0 ^ 2 / L)) ^ j * (c0 ^ 2 / L * (5 + 3 * (c0 ^ 2 / L)))
      ≤ Real.exp (3 * c0 ^ 2) * (c0 ^ 2 * (5 + 3 * c0 ^ 2) / L) :=
        mul_le_mul hpow hk (by positivity) (Real.exp_pos _).le
    _ = _ := by ring

end Gauss

end TensorEngine.DepthRay.DriftHalf
