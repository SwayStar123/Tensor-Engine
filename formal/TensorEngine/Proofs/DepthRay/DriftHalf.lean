/- The drift budget of the α = ½ prop channel on an executed Gaussian network: the linear residual stack
   x_{l+1} = (I + c B_l) x_l, B_l iid N(0, 1/n), Gaussian readout (loss gradient -v/n at the output), one SGD step
   to first order in its rates (blocks η, embedding ηE). Each prop increment Q_l = c B_l δx_l splits into the part
   orthogonal to the backward signal g_{l+1} (pairwise orthogonal across blocks) and the backward-probe drift
   along g_{l+1}; the drift budget Σ E‖b_l‖² ≤ (B/L²) Σ E‖δx_l‖² holds with B = 2c0²(L/n + (1 + 2/n)c0²), and
   `prefix_l2` gives the prefix bound of `assumptions.DEPTH_COHERENCE` (`Rules.TrainedDeep.PrefixSlack`) in L², uniform
   in the depth on L ≤ ρ n. Proof device: the Householder change of variables Z_l ↦ H(g_{l+1}) Z_l (`Rl_preserving`)
   puts the backward probe on row 0 of Z_l, so the fresh part reads the other rows only. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Integral.Marginal
import TensorEngine.Proofs.DepthRay.Prefix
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

/-- Below block l, g_j reads block l only through its backward probe B_lᵀ g_{l+1}. -/
lemma gb_probe {B B' : ℕ → Matrix (Fin n) (Fin n) ℝ} (v : Fin n → ℝ) {l : ℕ} (hl : l < L)
    (hB : ∀ m, m ≠ l → B m = B' m)
    (hp : (B l)ᵀ *ᵥ gb L c B v (l + 1) = (B' l)ᵀ *ᵥ gb L c B' v (l + 1)) :
    ∀ k j, l - j = k → j ≤ l → gb L c B v j = gb L c B' v j
  | 0, j, hk, hj => by
    obtain rfl : j = l := by omega
    have h1 := gb_congr L c v _ (j + 1) rfl fun m hm _ => hB m (by omega)
    rw [gb.eq_1 L c B v j, gb.eq_1 L c B' v j]
    simp only [hl, ↓reduceIte, hp, ← h1]
  | k + 1, j, hk, hj => by
    rw [gb_lt L c B v (by omega), gb_lt L c B' v (by omega), hB j (by omega),
      gb_probe v hl hB hp k (j + 1) (by omega) (by omega)]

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

end Net

/-! ### The Householder reflection onto the first coordinate axis -/

section Householder

variable [NeZero n]

/-- The first coordinate vector. -/
noncomputable def e0 : Fin n → ℝ := Pi.single 0 1

/-- The Euclidean norm √(g·g). -/
noncomputable def nrm (g : Fin n → ℝ) : ℝ := Real.sqrt (g ⬝ᵥ g)

/-- The direction of g (e0 at g = 0): the backward-probe direction of the drift. -/
noncomputable def dir (g : Fin n → ℝ) : Fin n → ℝ := if g = 0 then e0 else (nrm g)⁻¹ • g

/-- The Householder reflection with H g = |g| e0 (the identity when g is already on the ray of e0). -/
noncomputable def hh (g : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  if g - nrm g • e0 = 0 then 1 else 1 - (2 / ((g - nrm g • e0) ⬝ᵥ (g - nrm g • e0))) •
    vecMulVec (g - nrm g • e0) (g - nrm g • e0)

lemma e0_dot_self : (e0 : Fin n → ℝ) ⬝ᵥ e0 = 1 := by simp [e0]

lemma e0_dot (g : Fin n → ℝ) : e0 ⬝ᵥ g = g 0 := by simp [e0]

lemma dot_e0 (g : Fin n → ℝ) : g ⬝ᵥ e0 = g 0 := by rw [dotProduct_comm, e0_dot]

lemma e0_zero : (e0 : Fin n → ℝ) 0 = 1 := by simp [e0]

omit [NeZero n] in
lemma nrm_sq (g : Fin n → ℝ) : nrm g ^ 2 = g ⬝ᵥ g :=
  Real.sq_sqrt (Finset.sum_nonneg fun i _ => mul_self_nonneg (g i))

lemma hh_transpose (g : Fin n → ℝ) : (hh g)ᵀ = hh g := by
  unfold hh
  split_ifs
  · exact transpose_one
  · rw [transpose_sub, transpose_one, transpose_smul, transpose_vecMulVec]

lemma hh_mul_self (g : Fin n → ℝ) : hh g * hh g = 1 := by
  unfold hh
  split_ifs with hu
  · exact Matrix.one_mul 1
  · set u := g - nrm g • e0
    have hs : u ⬝ᵥ u ≠ 0 := by
      intro h
      exact hu (dotProduct_self_eq_zero.1 h)
    have hk : 2 / (u ⬝ᵥ u) * (2 / (u ⬝ᵥ u)) * (u ⬝ᵥ u) = 2 / (u ⬝ᵥ u) + 2 / (u ⬝ᵥ u) := by
      field_simp
      ring
    rw [sub_mul, mul_sub, mul_sub, Matrix.one_mul, Matrix.mul_one, Matrix.one_mul, smul_mul_smul,
      vecMulVec_mul_vecMulVec, vecMulVec_smul, smul_smul, hk, add_smul]
    abel

lemma hh_mulVec_self (g : Fin n → ℝ) : hh g *ᵥ g = nrm g • e0 := by
  unfold hh
  split_ifs with hu
  · rw [one_mulVec]
    exact sub_eq_zero.1 hu
  · set u := g - nrm g • e0 with hu_def
    have hs : u ⬝ᵥ u ≠ 0 := fun h => hu (dotProduct_self_eq_zero.1 h)
    have hug : u ⬝ᵥ u = 2 * (u ⬝ᵥ g) := by
      have h2 := nrm_sq g
      simp only [hu_def, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, e0_dot,
        dot_e0, e0_zero] at h2 ⊢
      nlinarith [h2]
    have hg : u ⬝ᵥ g ≠ 0 := fun h => hs (by rw [hug, h, mul_zero])
    rw [sub_mulVec, one_mulVec, smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, smul_smul,
      show 2 / (u ⬝ᵥ u) * (u ⬝ᵥ g) = 1 by rw [hug]; field_simp, one_smul, hu_def, sub_sub_cancel]

/-- H e0 is the backward-probe direction. -/
lemma hh_e0 (g : Fin n → ℝ) : hh g *ᵥ e0 = dir g := by
  by_cases hg : g = 0
  · subst hg
    simp [hh, dir, nrm]
  · have hn : nrm g ≠ 0 := by
      intro h
      have := nrm_sq g
      rw [h] at this
      exact hg (dotProduct_self_eq_zero.1 (by linarith))
    have h1 : hh g *ᵥ (hh g *ᵥ g) = g := by rw [mulVec_mulVec, hh_mul_self, one_mulVec]
    rw [hh_mulVec_self, mulVec_smul] at h1
    calc hh g *ᵥ e0 = (nrm g)⁻¹ • (nrm g • hh g *ᵥ e0) := by rw [smul_smul, inv_mul_cancel₀ hn, one_smul]
      _ = dir g := by rw [h1, dir]; simp [hg]

omit [NeZero n] in
lemma dot_orth {H : Matrix (Fin n) (Fin n) ℝ} (hH : Hᵀ * H = 1) (x y : Fin n → ℝ) :
    (H *ᵥ x) ⬝ᵥ (H *ᵥ y) = x ⬝ᵥ y := by
  rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hH, one_mulVec, dotProduct_comm]

lemma hh_orth (g : Fin n → ℝ) : (hh g)ᵀ * hh g = 1 := by rw [hh_transpose, hh_mul_self]

lemma dir_dot_self (g : Fin n → ℝ) : dir g ⬝ᵥ dir g = 1 := by
  rw [← hh_e0, dot_orth (hh_orth g), e0_dot_self]

omit [NeZero n] in
lemma continuous_nrm : Continuous (nrm : (Fin n → ℝ) → ℝ) :=
  (continuous_id.dotProduct continuous_id).sqrt

lemma measurable_hh (a b : Fin n) : Measurable fun g : Fin n → ℝ => hh g a b := by
  have hu : Continuous fun g : Fin n → ℝ => g - nrm g • e0 := continuous_id.sub (continuous_nrm.smul continuous_const)
  have hset : MeasurableSet {g : Fin n → ℝ | g - nrm g • e0 = 0} :=
    measurableSet_eq_fun hu.measurable measurable_const
  simp only [hh, apply_ite (fun M : Matrix (Fin n) (Fin n) ℝ => M a b)]
  refine Measurable.ite hset measurable_const ?_
  simp only [Matrix.sub_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  refine measurable_const.sub ((measurable_const.div ?_).mul ?_)
  · exact (hu.dotProduct hu).measurable
  · exact ((continuous_apply a).comp hu |>.mul ((continuous_apply b).comp hu)).measurable

lemma hh_entry_le (g : Fin n → ℝ) (a b : Fin n) : |hh g a b| ≤ 1 := by
  have hs : ∀ k, hh g k a = hh g a k := fun k => by rw [← transpose_apply (hh g) a k, hh_transpose]
  have h : ∑ k, hh g a k * hh g a k = 1 := by
    simpa [mul_apply, one_apply, hs] using congrArg (fun M : Matrix (Fin n) (Fin n) ℝ => M a a) (hh_mul_self g)
  have hle : hh g a b * hh g a b ≤ ∑ k, hh g a k * hh g a k :=
    Finset.single_le_sum (f := fun k => hh g a k * hh g a k) (fun k _ => mul_self_nonneg _) (Finset.mem_univ b)
  rw [h] at hle
  exact abs_le_one_iff_mul_self_le_one.2 hle

lemma measurable_dir : Measurable (dir : (Fin n → ℝ) → Fin n → ℝ) := by
  unfold dir
  exact Measurable.ite (measurableSet_singleton 0) measurable_const
    ((continuous_nrm.measurable.inv).smul measurable_id)

lemma dir_entry_le (g : Fin n → ℝ) (a : Fin n) : |dir g a| ≤ 1 := by
  have hle : dir g a * dir g a ≤ dir g ⬝ᵥ dir g :=
    Finset.single_le_sum (f := fun k => dir g k * dir g k) (fun k _ => mul_self_nonneg _) (Finset.mem_univ a)
  rw [dir_dot_self] at hle
  exact abs_le_one_iff_mul_self_le_one.2 hle

end Householder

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

lemma Mom.of_abs_le {f g : (ι → ℝ) → ℝ} (hg : Mom g) (hf : AEStronglyMeasurable f (gaussPi ι))
    (h : ∀ ω, |f ω| ≤ g ω) : Mom f := fun p =>
  (hg p).of_le hf (Filter.Eventually.of_forall fun ω => by
    rw [Real.norm_eq_abs, Real.norm_eq_abs]
    exact (h ω).trans (le_abs_self _))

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

lemma Mom.mul_bdd {f g : (ι → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} (hC : ∀ ω, |f ω| ≤ C) (hg : Mom g) :
    Mom (fun ω => f ω * g ω) := fun p =>
  ((hg p).const_mul C).of_le (hf.aestronglyMeasurable.mul (hg p).aestronglyMeasurable)
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_mul]
      exact mul_le_mul_of_nonneg_right ((hC ω).trans (le_abs_self C)) (abs_nonneg _))

lemma Mom.memLp_two {f : (ι → ℝ) → ℝ} (hf : Mom f) : MemLp f 2 (gaussPi ι) := by
  have := hf 2
  rwa [Nat.cast_ofNat] at this

lemma Mom.integrable {f : (ι → ℝ) → ℝ} (hf : Mom f) : Integrable f (gaussPi ι) :=
  hf.memLp_two.integrable one_le_two

lemma Mom.comp {f : (ι → ℝ) → ℝ} (hf : Mom f) {R : (ι → ℝ) → ι → ℝ}
    (hR : MeasurePreserving R (gaussPi ι) (gaussPi ι)) : Mom (fun ω => f (R ω)) := fun p =>
  (hf p).comp_measurePreserving hR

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

lemma MomV.comp {u : (ι → ℝ) → m → ℝ} (hu : MomV u) {R : (ι → ℝ) → ι → ℝ}
    (hR : MeasurePreserving R (gaussPi ι) (gaussPi ι)) : MomV fun ω => u (R ω) := fun a => (hu a).comp hR

/-- A bounded measurable matrix (entries in [-1, 1]) times a moment vector. -/
lemma MomV.bdd_mulVec {A : (ι → ℝ) → Matrix m m ℝ} (hAm : ∀ a b, Measurable fun ω => A ω a b)
    (hA1 : ∀ ω a b, |A ω a b| ≤ 1) {u : (ι → ℝ) → m → ℝ} (hu : MomV u) : MomV fun ω => A ω *ᵥ u ω :=
  fun a => Mom.sum _ fun b _ => Mom.mul_bdd (hAm a b) (hA1 · a b) (hu b)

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

/-- A rotation of the coordinates in s that depends only on the coordinates outside s preserves the Gaussian
    product law (Fubini over s: for fixed outer coordinates it is an orthogonal map of an iid Gaussian family). -/
theorem skew_preserving (s : Finset ι) (K : (ι → ℝ) → Matrix s s ℝ) (hKm : ∀ i k, Measurable fun ω => K ω i k)
    (hKdep : ∀ ω ω' : ι → ℝ, (∀ i, i ∉ s → ω i = ω' i) → K ω = K ω') (hKorth : ∀ ω, K ω * (K ω)ᵀ = 1) :
    MeasurePreserving (fun ω i => if h : i ∈ s then (K ω *ᵥ fun k : s => ω k) ⟨i, h⟩ else ω i)
      (gaussPi ι) (gaussPi ι) := by
  set R := fun (ω : ι → ℝ) i => if h : i ∈ s then (K ω *ᵥ fun k : s => ω k) ⟨i, h⟩ else ω i with hRdef
  have hmeas : Measurable R := by
    refine measurable_pi_iff.2 fun i => ?_
    by_cases h : i ∈ s
    · simp only [hRdef, h, dite_true, mulVec, dotProduct]
      exact Finset.measurable_sum _ fun k _ => (hKm _ _).mul (measurable_pi_apply _)
    · simpa [hRdef, h] using measurable_pi_apply i
  refine ⟨hmeas, ?_⟩
  ext A hA
  rw [Measure.map_apply hmeas hA, ← lintegral_indicator_one (hmeas hA), ← lintegral_indicator_one hA]
  refine lintegral_eq_of_lmarginal_eq s (measurable_one.indicator (hmeas hA)) (measurable_one.indicator hA) ?_
  · funext x
    simp only [lmarginal]
    have hupd : ∀ y : s → ℝ, R (Function.updateFinset x s y) = Function.updateFinset x s (K x *ᵥ y) := by
      intro y
      have hK : K (Function.updateFinset x s y) = K x := hKdep _ _ fun i hi => by
        simp [Function.updateFinset_def, hi]
      funext i
      by_cases h : i ∈ s
      · simp only [hRdef, h, dite_true]
        rw [hK]
        simp [Function.updateFinset_def, h]
      · simp [hRdef, h, Function.updateFinset_def]
    have hL : (Measure.pi fun _ : s => gaussianReal 0 1).map (mulVecLin (K x)) =
        Measure.pi fun _ : s => gaussianReal 0 1 := by
      refine Programs.map_linear_orthonormal (mulVecLin (K x)) fun i j => ?_
      simp only [Programs.coefOf, mulVecLin_apply, mulVec_single_one, col_apply]
      have := congrFun (congrFun (hKorth x) i) j
      simpa [mul_apply, one_apply] using this
    have hmU : Measurable (Function.updateFinset x s) := by
      refine measurable_pi_iff.2 fun i => ?_
      by_cases h : i ∈ s
      · simpa [Function.updateFinset_def, h] using measurable_pi_apply (⟨i, h⟩ : s)
      · simp [Function.updateFinset_def, h]
    have hmL : Measurable (mulVecLin (K x)) := (LinearMap.continuous_of_finiteDimensional _).measurable
    calc ∫⁻ y, (R ⁻¹' A).indicator 1 (Function.updateFinset x s y) ∂(Measure.pi fun _ : s => gaussianReal 0 1)
        = ∫⁻ y, A.indicator 1 (Function.updateFinset x s (mulVecLin (K x) y))
            ∂(Measure.pi fun _ : s => gaussianReal 0 1) := by
          refine lintegral_congr fun y => ?_
          rw [mulVecLin_apply, ← hupd]
          rfl
      _ = ∫⁻ y, A.indicator 1 (Function.updateFinset x s y)
            ∂((Measure.pi fun _ : s => gaussianReal 0 1).map (mulVecLin (K x))) :=
          (lintegral_map ((measurable_one.indicator hA).comp hmU) hmL).symm
      _ = _ := by rw [hL]

/-- Integrals are invariant under a measure-preserving map of the Gaussian family. -/
lemma integral_comp_preserving {R : (ι → ℝ) → ι → ℝ} (hR : MeasurePreserving R (gaussPi ι) (gaussPi ι))
    {f : (ι → ℝ) → ℝ} (hf : AEStronglyMeasurable f (gaussPi ι)) :
    ∫ ω, f (R ω) ∂(gaussPi ι) = ∫ ω, f ω ∂(gaussPi ι) := by
  rw [← integral_map hR.measurable.aemeasurable (by rw [hR.map_eq]; exact hf), hR.map_eq]

/-- A coordinate outside T is orthogonal to every moment function of the coordinates in T. -/
lemma integral_coord_mul_dep (T : Finset ι) {k : ι} (hk : k ∉ T) {ψ : (ι → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : ∀ a a' : ι → ℝ, (∀ s ∈ T, a s = a' s) → ψ a = ψ a') : ∫ ω, ω k * ψ ω ∂(gaussPi ι) = 0 := by
  rw [integral_mul_disjoint {k} T (by simpa using hk) (measurable_pi_apply k) hψm
    (fun a a' h => h k (by simp)) hψ, integral_coord, zero_mul]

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

/-- M_l reads the coordinates of the blocks before l. -/
lemma G_succ (ω : Idx n L → ℝ) {j : ℕ} (hj : j < L) :
    G L c ω j = G L c ω (j + 1) + c • ((Wt L ω j)ᵀ *ᵥ G L c ω (j + 1)) := by
  unfold G
  rw [gb.eq_1 L c (Wt L ω) (rd L ω) j]
  simp only [hj, ↓reduceIte]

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

lemma continuous_Qv (l : ℕ) : Continuous fun ω : Idx n L → ℝ => Qv L c η ηE e ω l :=
  ((continuous_Wt (n := n) L l).matrix_mulVec (continuous_DX L c η ηE e l)).const_smul c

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

lemma momV_Qv (l : ℕ) : MomV fun ω : Idx n L → ℝ => Qv L c η ηE e ω l :=
  ((momM_Wt L l).mulVec (momV_DX L c η ηE e l)).smul c

/-! ### The Householder change of variables of one block -/

/-- The column of a block coordinate. -/
def colI : Idx n L → Fin n
  | .inl p => p.2.2
  | .inr i => i

/-- The coordinates of block l. -/
def blk (l : Fin L) : Finset (Idx n L) :=
  univ.map ⟨fun p : Fin n × Fin n => .inl (l, p), fun p q h => by simpa using h⟩

lemma mem_blk {l : Fin L} {i : Idx n L} : i ∈ blk L l ↔ ∃ p : Fin n × Fin n, i = .inl (l, p) := by
  simp only [blk, Finset.mem_map, Finset.mem_univ, true_and]
  exact ⟨fun ⟨p, hp⟩ => ⟨p, hp.symm⟩, fun ⟨p, hp⟩ => ⟨p, hp.symm⟩⟩

lemma sum_blk {l : Fin L} (f : Idx n L → ℝ) : ∑ k : blk L l, f k.1 = ∑ p : Fin n × Fin n, f (.inl (l, p)) := by
  rw [Finset.sum_coe_sort (blk L l) f, blk, Finset.sum_map]
  rfl

/-- Left multiplication of block l by H, written on its coordinates. -/
def kern (H : Matrix (Fin n) (Fin n) ℝ) (i k : Idx n L) : ℝ := if colI L i = colI L k then H (row L i) (row L k) else 0

lemma kern_orth {H : Matrix (Fin n) (Fin n) ℝ} (hH : H * Hᵀ = 1) (l : Fin L) (i j : blk L l) :
    ∑ k : blk L l, kern L H i.1 k.1 * kern L H j.1 k.1 = if i = j then 1 else 0 := by
  obtain ⟨⟨a, b⟩, ha⟩ := (mem_blk L).1 i.2
  obtain ⟨⟨a', b'⟩, ha'⟩ := (mem_blk L).1 j.2
  rw [sum_blk L (fun k => kern L H i k * kern L H j k)]
  simp only [kern, ha, ha', colI, row, Fintype.sum_prod_type]
  rw [Finset.sum_comm]
  simp only [mul_ite, ite_mul, zero_mul, mul_zero]
  have hij : (i = j) ↔ (a = a' ∧ b = b') := by
    rw [← Subtype.coe_inj, ha, ha']
    simp
  by_cases hb : b = b'
  · subst hb
    rw [Finset.sum_eq_single b (fun x _ hx => by simp [Ne.symm hx]) (by simp)]
    simp only [ite_true]
    have : ∑ x, H a x * H a' x = if a = a' then 1 else 0 := by
      simpa [mul_apply, one_apply] using congrArg (fun M : Matrix (Fin n) (Fin n) ℝ => M a a') hH
    rw [this]
    by_cases haa : a = a'
    · simp [haa, hij]
    · simp [haa, hij]
  · rw [ite_eq_right_of_eq_false _ _ (eq_false fun h => hb ((hij.1 h).2))]
    refine Finset.sum_eq_zero fun x _ => ?_
    by_cases h1 : b = x
    · subst h1
      exact Finset.sum_eq_zero fun y _ => by simp [Ne.symm hb]
    · simp [h1]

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

variable [NeZero n]

/-- Isotropy: E|M_l g_{l+1}|² = E[|g_{l+1}|² ‖M_l‖_F²] / n (M_l and g_{l+1} read disjoint blocks; E g gᵀ ∝ I). -/
lemma integral_Mg (l : ℕ) (hl : l < L) :
    ∫ ω, (Mm L c η ηE e ω l *ᵥ G L c ω (l + 1)) ⬝ᵥ (Mm L c η ηE e ω l *ᵥ G L c ω (l + 1)) ∂(gaussPi (Idx n L))
      = (n : ℝ)⁻¹ * ∫ ω, (G L c ω (l + 1) ⬝ᵥ G L c ω (l + 1)) * ∑ i, ∑ a, Mm L c η ηE e ω l i a ^ 2
          ∂(gaussPi (Idx n L)) := by
  set S : Finset (Idx n L) := univ.filter fun i => bidx L i < l
  set T : Finset (Idx n L) := univ.filter fun i => l + 1 ≤ bidx L i
  have hST : Disjoint S T := by
    simp only [S, T, Finset.disjoint_filter]
    intro i _ h1 h2
    omega
  have hMd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ S, ω t = ω' t) → Mm L c η ηE e ω l = Mm L c η ηE e ω' l :=
    fun ω ω' h => Mm_congr L c η ηE e fun i hi => h i (by simp [S, hi])
  have hgd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ T, ω t = ω' t) → G L c ω (l + 1) = G L c ω' (l + 1) :=
    fun ω ω' h => G_congr L c hl fun i hi => h i (by simp only [T, Finset.mem_filter, Finset.mem_univ, true_and]; omega)
  have hMc := continuous_Mm (n := n) L c η ηE e l
  have hgc := continuous_G (n := n) L c _ (l + 1) rfl
  have hMm : ∀ i a, Measurable fun ω : Idx n L → ℝ => Mm L c η ηE e ω l i a := fun i a =>
    (continuous_apply_apply i a |>.comp hMc).measurable
  have hgm : ∀ a, Measurable fun ω : Idx n L → ℝ => G L c ω (l + 1) a := fun a =>
    ((continuous_apply a).comp hgc).measurable
  have hM := momM_Mm (n := n) L c η ηE e l
  have hg := momV_G (n := n) L c _ (l + 1) rfl
  have hfac : ∀ i a a' b b', ∫ ω, (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i a') *
      (G L c ω (l + 1) b * G L c ω (l + 1) b') ∂(gaussPi (Idx n L))
        = (∫ ω, Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i a' ∂(gaussPi (Idx n L))) *
          ∫ ω, G L c ω (l + 1) b * G L c ω (l + 1) b' ∂(gaussPi (Idx n L)) := fun i a a' b b' =>
    integral_mul_disjoint S T hST ((hMm i a).mul (hMm i a')) ((hgm b).mul (hgm b'))
      (fun ω ω' h => by simp only [hMd ω ω' h]) (fun ω ω' h => by simp only [hgd ω ω' h])
  set s0 := ∫ ω, G L c ω (l + 1) 0 * G L c ω (l + 1) 0 ∂(gaussPi (Idx n L))
  have hiso : ∀ a b, ∫ ω, G L c ω (l + 1) a * G L c ω (l + 1) b ∂(gaussPi (Idx n L)) = if a = b then s0 else 0 :=
    fun a b => by
      split_ifs with hab
      · subst hab
        exact iso_diag L c _ a 0
      · exact iso_off L c _ hab
  have eL : ∀ ω : Idx n L → ℝ, (Mm L c η ηE e ω l *ᵥ G L c ω (l + 1)) ⬝ᵥ (Mm L c η ηE e ω l *ᵥ G L c ω (l + 1))
      = ∑ i, ∑ a, ∑ b, (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i b) *
          (G L c ω (l + 1) a * G L c ω (l + 1) b) := fun ω => by
    simp only [dotProduct, mulVec]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  have eR : ∀ ω : Idx n L → ℝ, (G L c ω (l + 1) ⬝ᵥ G L c ω (l + 1)) * ∑ i, ∑ a, Mm L c η ηE e ω l i a ^ 2
      = ∑ b, ∑ i, ∑ a, (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i a) *
          (G L c ω (l + 1) b * G L c ω (l + 1) b) := fun ω => by
    simp only [dotProduct, Finset.sum_mul]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
  have hterm : ∀ i a b b', Mom fun ω : Idx n L → ℝ => (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i b) *
      (G L c ω (l + 1) b' * G L c ω (l + 1) b') := fun i a b b' => ((hM i a).mul (hM i b)).mul ((hg b').mul (hg b'))
  have hterm2 : ∀ i a b, Mom fun ω : Idx n L → ℝ => (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i b) *
      (G L c ω (l + 1) a * G L c ω (l + 1) b) := fun i a b => ((hM i a).mul (hM i b)).mul ((hg a).mul (hg b))
  simp_rw [eL, eR]
  rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun a _ => Mom.sum _ fun b _ => hterm2 i a b).integrable,
    integral_finsetSum _ fun b _ => (Mom.sum _ fun i _ => Mom.sum _ fun a _ => hterm i a a b).integrable]
  have hL : ∀ i, ∫ ω, ∑ a, ∑ b, (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i b) *
      (G L c ω (l + 1) a * G L c ω (l + 1) b) ∂(gaussPi (Idx n L))
        = ∑ a, s0 * ∫ ω, Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i a ∂(gaussPi (Idx n L)) := fun i => by
    rw [integral_finsetSum _ fun a _ => (Mom.sum _ fun b _ => hterm2 i a b).integrable]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finsetSum _ fun b _ => (hterm2 i a b).integrable,
      Finset.sum_eq_single a (fun b _ hb => by rw [hfac, hiso, ite_eq_right_of_eq_false _ _ (eq_false (Ne.symm hb)),
        mul_zero]) (by simp), hfac, hiso, ite_eq_left_of_eq_true _ _ (eq_self a), mul_comm]
  have hR : ∀ b, ∫ ω, ∑ i, ∑ a, (Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i a) *
      (G L c ω (l + 1) b * G L c ω (l + 1) b) ∂(gaussPi (Idx n L))
        = ∑ i, ∑ a, s0 * ∫ ω, Mm L c η ηE e ω l i a * Mm L c η ηE e ω l i a ∂(gaussPi (Idx n L)) := fun b => by
    rw [integral_finsetSum _ fun i _ => (Mom.sum _ fun a _ => hterm i a a b).integrable]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun a _ => (hterm i a a b).integrable]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hfac, hiso, ite_eq_left_of_eq_true _ _ (eq_self b), mul_comm]
  simp only [hL, hR, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (NeZero.ne n)
  field_simp


/-- The Householder kernel of block l: H(g_{l+1}) on the rows, g_{l+1} read from the later blocks. -/
noncomputable def Kl (l : Fin L) (ω : Idx n L → ℝ) : Matrix (blk (n := n) L l) (blk (n := n) L l) ℝ :=
  fun i k => kern L (hh (G L c ω (l + 1))) i.1 k.1

/-- The change of variables Z_l ↦ H(g_{l+1}) Z_l of block l. -/
noncomputable def Rl (l : Fin L) (ω : Idx n L → ℝ) : Idx n L → ℝ :=
  fun i => if h : i ∈ blk (n := n) L l then (Kl L c l ω *ᵥ fun k : blk (n := n) L l => ω k) ⟨i, h⟩ else ω i

lemma bidx_of_mem {l : Fin L} {i : Idx n L} (h : i ∈ blk L l) : bidx L i = l := by
  obtain ⟨p, rfl⟩ := (mem_blk L).1 h
  rfl

lemma Rl_of_not_mem (l : Fin L) (ω : Idx n L → ℝ) {i : Idx n L} (h : i ∉ blk L l) : Rl L c l ω i = ω i := by
  simp [Rl, h]

lemma Kl_dep (l : Fin L) (ω ω' : Idx n L → ℝ) (h : ∀ i, i ∉ blk L l → ω i = ω' i) : Kl L c l ω = Kl L c l ω' := by
  have : G L c ω (l + 1) = G L c ω' (l + 1) := G_congr L c l.2 fun i hi => h i fun hm => by
    rw [bidx_of_mem L hm] at hi
    omega
  unfold Kl
  rw [this]

theorem Rl_preserving (l : Fin L) :
    MeasurePreserving (Rl L c l) (gaussPi (Idx n L)) (gaussPi (Idx n L)) := by
  refine skew_preserving (blk L l) (Kl L c l) (fun i k => ?_) (Kl_dep L c l) fun ω => ?_
  · simp only [Kl, kern]
    split_ifs
    · exact (measurable_hh _ _).comp (continuous_G L c _ _ rfl).measurable
    · exact measurable_const
  · ext i j
    simp only [mul_apply, transpose_apply, one_apply, Kl]
    exact kern_orth L (by rw [hh_transpose, hh_mul_self]) l i j

lemma Wt_Rl (l : Fin L) (ω : Idx n L → ℝ) (m : ℕ) :
    Wt L (Rl L c l ω) m = if m = l then hh (G L c ω (l + 1)) * Wt L ω m else Wt L ω m := by
  funext a b
  by_cases hml : m = l
  · subst hml
    have hmem : (Sum.inl (l, a, b) : Idx n L) ∈ blk L l := (mem_blk L).2 ⟨(a, b), rfl⟩
    simp only [Wt, l.2, dite_true, ite_true, Rl, hmem, mulVec, dotProduct, Kl, mul_apply]
    rw [sum_blk L (fun k => kern L (hh (G L c ω (l + 1))) (.inl (l, a, b)) k * ω k), Fintype.sum_prod_type,
      Finset.sum_div]
    refine Finset.sum_congr rfl fun a' _ => ?_
    rw [Finset.sum_eq_single b (fun b' _ hb' => by simp [kern, colI, Ne.symm hb']) (by simp)]
    simp [kern, colI, row, mul_div_assoc]
  · simp only [hml, ite_false]
    unfold Wt
    split_ifs with hm
    · rw [Rl_of_not_mem L c l ω fun h => hml (by simpa [bidx] using bidx_of_mem L h)]
    · rfl

lemma Wt_Rl_self (l : Fin L) (ω : Idx n L → ℝ) :
    Wt L (Rl L c l ω) l = hh (G L c ω (l + 1)) * Wt L ω l := by
  simp [Wt_Rl]

lemma Wt_Rl_ne (l : Fin L) (ω : Idx n L → ℝ) {m : ℕ} (hm : m ≠ l) : Wt L (Rl L c l ω) m = Wt L ω m := by
  simp [Wt_Rl, hm]

lemma rd_Rl (l : Fin L) (ω : Idx n L → ℝ) : rd L (Rl L c l ω) = rd L ω :=
  funext fun i => Rl_of_not_mem L c l ω fun h => by
    have := bidx_of_mem L h
    simp only [bidx] at this
    omega

lemma G_Rl_ge (l : Fin L) (ω : Idx n L → ℝ) {j : ℕ} (hj : l + 1 ≤ j) (hjL : j ≤ L) :
    G L c (Rl L c l ω) j = G L c ω j :=
  G_congr L c hjL fun i hi => Rl_of_not_mem L c l ω fun h => by
    rw [bidx_of_mem L h] at hi
    omega

lemma Mm_Rl_le (l : Fin L) (ω : Idx n L → ℝ) {j : ℕ} (hj : j ≤ l) :
    Mm L c η ηE e (Rl L c l ω) j = Mm L c η ηE e ω j :=
  Mm_congr L c η ηE e fun i hi => Rl_of_not_mem L c l ω fun h => by
    rw [bidx_of_mem L h] at hi
    omega

/-- Row 0 of block l. -/
def z0 (l : Fin L) (ω : Idx n L → ℝ) : Fin n → ℝ := fun j => ω (.inl (l, 0, j))

/-- After the change of variables the backward probe of block l is |g_{l+1}| times row 0 of Z_l, over √n. -/
lemma probe_Rl (l : Fin L) (ω : Idx n L → ℝ) :
    (Wt L (Rl L c l ω) l)ᵀ *ᵥ G L c (Rl L c l ω) (l + 1)
      = (nrm (G L c ω (l + 1)) / Real.sqrt n) • z0 L l ω := by
  rw [Wt_Rl_self, G_Rl_ge L c l ω le_rfl l.2, transpose_mul, ← mulVec_mulVec, hh_transpose,
    hh_mulVec_self, mulVec_smul]
  funext j
  simp [e0, Wt, z0, div_eq_mul_inv]
  ring

/-- The stream change at block l after the change of variables: M_l (g + (c |g| / √n) z0). -/
lemma DX_Rl (l : Fin L) (ω : Idx n L → ℝ) :
    DX L c η ηE e (Rl L c l ω) l = Mm L c η ηE e ω l *ᵥ
      (G L c ω (l + 1) + (c * nrm (G L c ω (l + 1)) / Real.sqrt n) • z0 L l ω) := by
  rw [DX, dxs_eq L c η ηE e _ _ l l.2.le, ← Mm, Mm_Rl_le L c η ηE e l ω le_rfl, ← G, G_succ L c _ l.2,
    probe_Rl, G_Rl_ge L c l ω le_rfl l.2, smul_smul, mul_div_assoc]

/-- The backward-probe drift: the component of Q_l along g_{l+1}. -/
noncomputable def Bv (ω : Idx n L → ℝ) (l : ℕ) : Fin n → ℝ :=
  (dir (G L c ω (l + 1)) ⬝ᵥ Qv L c η ηE e ω l) • dir (G L c ω (l + 1))

/-- The fresh part of Q_l, orthogonal to g_{l+1}. -/
noncomputable def Xv (ω : Idx n L → ℝ) (l : ℕ) : Fin n → ℝ := Qv L c η ηE e ω l - Bv L c η ηE e ω l

/-! ### The fresh part and the drift after the change of variables of block l -/

lemma Qv_Rl (l : Fin L) (ω : Idx n L → ℝ) :
    Qv L c η ηE e (Rl L c l ω) l
      = c • (hh (G L c ω (l + 1)) *ᵥ (Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l)) := by
  rw [Qv, Wt_Rl_self, mulVec_mulVec]

lemma dir_Rl (l : Fin L) (ω : Idx n L → ℝ) :
    dir (G L c (Rl L c l ω) (l + 1)) = hh (G L c ω (l + 1)) *ᵥ e0 := by
  rw [G_Rl_ge L c l ω le_rfl l.2, hh_e0]

/-- |b_l|² after the change of variables: c² ((Z_l δ)_0)² / n, the drift reads row 0 of Z_l only. -/
lemma Bv_Rl_sq (l : Fin L) (ω : Idx n L → ℝ) :
    Bv L c η ηE e (Rl L c l ω) l ⬝ᵥ Bv L c η ηE e (Rl L c l ω) l
      = c ^ 2 * ((Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l) 0) ^ 2 := by
  have hd : dir (G L c (Rl L c l ω) (l + 1)) ⬝ᵥ Qv L c η ηE e (Rl L c l ω) l
      = c * (Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l) 0 := by
    rw [dir_Rl, Qv_Rl, dotProduct_smul, dot_orth (hh_orth _), e0_dot, smul_eq_mul]
  rw [Bv, smul_dotProduct, dotProduct_smul, dir_dot_self, hd]
  simp only [smul_eq_mul]
  ring

/-- ξ_l after the change of variables: c H (y - y_0 e0) with y = Z_l δ / √n. -/
lemma Xv_Rl (l : Fin L) (ω : Idx n L → ℝ) :
    Xv L c η ηE e (Rl L c l ω) l = c • (hh (G L c ω (l + 1)) *ᵥ
      (Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l - (Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l) 0 • e0)) := by
  have hd : dir (G L c (Rl L c l ω) (l + 1)) ⬝ᵥ Qv L c η ηE e (Rl L c l ω) l
      = c * (Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l) 0 := by
    rw [dir_Rl, Qv_Rl, dotProduct_smul, dot_orth (hh_orth _), e0_dot, smul_eq_mul]
  rw [Xv, Bv, hd, Qv_Rl, dir_Rl, mulVec_sub, mulVec_smul, smul_sub, smul_smul]

/-- |ξ_l|² after the change of variables: c² Σ_{r ≠ 0} ((Z_l δ)_r)² / n, the fresh part reads rows r ≠ 0. -/
lemma Xv_Rl_sq (l : Fin L) (ω : Idx n L → ℝ) :
    Xv L c η ηE e (Rl L c l ω) l ⬝ᵥ Xv L c η ηE e (Rl L c l ω) l
      = c ^ 2 * ∑ r, if r = 0 then 0 else ((Wt L ω l *ᵥ DX L c η ηE e (Rl L c l ω) l) r) ^ 2 := by
  rw [Xv_Rl, smul_dotProduct, dotProduct_smul, dot_orth (hh_orth _)]
  simp only [smul_eq_mul, dotProduct, Pi.sub_apply, Pi.smul_apply, e0, Pi.single_apply, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  split_ifs with hr
  · subst hr
    ring
  · ring

lemma Wt_mulVec (l : Fin L) (ω : Idx n L → ℝ) (u : Fin n → ℝ) (r : Fin n) :
    (Wt L ω l *ᵥ u) r = (Real.sqrt n)⁻¹ * ∑ j, ω (.inl (l, r, j)) * u j := by
  simp only [mulVec, dotProduct, Wt, l.2, dite_true, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma inv_sqrt_sq : ((Real.sqrt n)⁻¹) ^ 2 = (n : ℝ)⁻¹ := by
  rw [inv_pow, Real.sq_sqrt (Nat.cast_nonneg n)]

/-- The coordinates outside the rows r ≠ 0 of block l. -/
def T0 (l : Fin L) : Finset (Idx n L) := univ.filter fun i => bidx L i ≠ l ∨ row L i = 0

/-- The coordinates outside block l. -/
def Tout (l : Fin L) : Finset (Idx n L) := univ.filter fun i => bidx L i ≠ l

lemma mem_T0 {l : Fin L} {i : Idx n L} : i ∈ T0 L l ↔ bidx L i ≠ l ∨ row L i = 0 := by simp [T0]

lemma mem_Tout {l : Fin L} {i : Idx n L} : i ∈ Tout L l ↔ bidx L i ≠ l := by simp [Tout]

lemma Mm_dep (l : Fin L) (ω ω' : Idx n L → ℝ) (h : ∀ t ∈ Tout L l, ω t = ω' t) :
    Mm L c η ηE e ω l = Mm L c η ηE e ω' l :=
  Mm_congr L c η ηE e fun i hi => h i ((mem_Tout L).2 (by omega))

lemma G_dep (l : Fin L) (ω ω' : Idx n L → ℝ) (h : ∀ t ∈ Tout L l, ω t = ω' t) :
    G L c ω (l + 1) = G L c ω' (l + 1) :=
  G_congr L c l.2 fun i hi => h i ((mem_Tout L).2 (by omega))

/-- The stream change at block l after the change of variables reads only the coordinates outside the rows
    r ≠ 0 of block l. -/
lemma DX_Rl_dep (l : Fin L) (ω ω' : Idx n L → ℝ) (h : ∀ t ∈ T0 L l, ω t = ω' t) :
    DX L c η ηE e (Rl L c l ω) l = DX L c η ηE e (Rl L c l ω') l := by
  have hout : ∀ t ∈ Tout L l, ω t = ω' t := fun t ht => h t ((mem_T0 L).2 (Or.inl ((mem_Tout L).1 ht)))
  have hz : z0 L l ω = z0 L l ω' := funext fun j => h _ ((mem_T0 L).2 (Or.inr rfl))
  rw [DX_Rl, DX_Rl, Mm_dep L c η ηE e l ω ω' hout, G_dep L c l ω ω' hout, hz]

lemma measurable_DX_Rl (l : Fin L) : Measurable fun ω : Idx n L → ℝ => DX L c η ηE e (Rl L c l ω) l :=
  (continuous_DX L c η ηE e l).measurable.comp (Rl_preserving L c l).measurable

lemma momV_DX_Rl (l : Fin L) : MomV fun ω : Idx n L → ℝ => DX L c η ηE e (Rl L c l ω) l :=
  (momV_DX L c η ηE e l).comp (Rl_preserving L c l)

lemma momV_Xv (l : ℕ) : MomV fun ω : Idx n L → ℝ => Xv L c η ηE e ω l := by
  have hd : ∀ a, Measurable fun ω : Idx n L → ℝ => dir (G L c ω (l + 1)) a := fun a =>
    (measurable_pi_apply a).comp (measurable_dir.comp (continuous_G L c _ _ rfl).measurable)
  have hB : MomV fun ω : Idx n L → ℝ => Bv L c η ηE e ω l := by
    intro a
    simp only [Bv, Pi.smul_apply, smul_eq_mul, dotProduct, Finset.sum_mul]
    exact Mom.sum _ fun k _ => (Mom.mul_bdd (f := fun ω => dir (G L c ω (l + 1)) k * dir (G L c ω (l + 1)) a)
      (C := 1)
      ((hd k).mul (hd a))
      (fun ω => by
        rw [abs_mul]
        nlinarith [dir_entry_le (G L c ω (l + 1)) k, dir_entry_le (G L c ω (l + 1)) a,
          abs_nonneg (dir (G L c ω (l + 1)) k), abs_nonneg (dir (G L c ω (l + 1)) a)])
      (momV_Qv L c η ηE e l k)).congr fun ω => by ring
  exact (momV_Qv L c η ηE e l).sub hB

lemma momV_Bv (l : ℕ) : MomV fun ω : Idx n L → ℝ => Bv L c η ηE e ω l := by
  have h := (momV_Qv L c η ηE e l).sub (momV_Xv L c η ηE e l)
  exact fun a => (h a).congr fun ω => by simp [Xv]

/-- **The fresh part's energy**: E|ξ_l|² ≤ c² E|δx_l|² (it is (n-1)/n · c² E|δx_l|²). -/
theorem integral_Xv_sq (l : Fin L) :
    ∫ ω, Xv L c η ηE e ω l ⬝ᵥ Xv L c η ηE e ω l ∂(gaussPi (Idx n L))
      ≤ c ^ 2 * ∫ ω, DX L c η ηE e ω l ⬝ᵥ DX L c η ηE e ω l ∂(gaussPi (Idx n L)) := by
  have hR := Rl_preserving (n := n) L c l
  set δ := fun ω : Idx n L → ℝ => DX L c η ηE e (Rl L c l ω) l with hδ
  have hrow : ∀ r : Fin n, r ≠ 0 → ∫ ω, ((Wt L ω l *ᵥ δ ω) r) ^ 2 ∂(gaussPi (Idx n L))
      = (n : ℝ)⁻¹ * ∫ ω, δ ω ⬝ᵥ δ ω ∂(gaussPi (Idx n L)) := fun r hr => by
    simp_rw [Wt_mulVec, mul_pow, inv_sqrt_sq]
    rw [integral_const_mul, integral_dot_sq (fun j => .inl (l, r, j)) (fun j j' h => by simpa using h) (T0 L l)
      (fun j => by rw [mem_T0]; simp [bidx, row, hr]) (momV_DX_Rl L c η ηE e l) (measurable_DX_Rl L c η ηE e l)
      (DX_Rl_dep L c η ηE e l)]
  have hmom : ∀ r, Mom fun ω : Idx n L → ℝ => ((Wt L ω l *ᵥ δ ω) r) ^ 2 := fun r =>
    ((((momM_Wt L l).mulVec (momV_DX_Rl L c η ηE e l)) r).mul
      (((momM_Wt L l).mulVec (momV_DX_Rl L c η ηE e l)) r)).congr fun ω => sq _
  rw [← integral_comp_preserving hR ((momV_Xv L c η ηE e l).dot (momV_Xv L c η ηE e l)).integrable.1]
  simp_rw [Xv_Rl_sq]
  rw [integral_const_mul, integral_finsetSum _ fun r _ => by
    split_ifs
    · exact integrable_const 0
    · exact (hmom r).integrable]
  have hδint : ∫ ω, δ ω ⬝ᵥ δ ω ∂(gaussPi (Idx n L)) = ∫ ω, DX L c η ηE e ω l ⬝ᵥ DX L c η ηE e ω l
      ∂(gaussPi (Idx n L)) :=
    integral_comp_preserving hR ((momV_DX L c η ηE e l).dot (momV_DX L c η ηE e l)).integrable.1
  have hsum : ∑ r : Fin n, ∫ ω, (if r = 0 then 0 else ((Wt L ω l *ᵥ δ ω) r) ^ 2) ∂(gaussPi (Idx n L))
      ≤ ∫ ω, δ ω ⬝ᵥ δ ω ∂(gaussPi (Idx n L)) := by
    have hnn : 0 ≤ ∫ ω, δ ω ⬝ᵥ δ ω ∂(gaussPi (Idx n L)) :=
      integral_nonneg fun ω => Finset.sum_nonneg fun i _ => mul_self_nonneg _
    calc _ ≤ ∑ _r : Fin n, (n : ℝ)⁻¹ * ∫ ω, δ ω ⬝ᵥ δ ω ∂(gaussPi (Idx n L)) := by
          refine Finset.sum_le_sum fun r _ => ?_
          by_cases hr : r = 0
          · simp only [hr, ite_true, integral_zero]
            positivity
          · simp only [hr, ite_false]
            exact (hrow r hr).le
      _ = _ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc,
            mul_inv_cancel₀ (Nat.cast_ne_zero.2 (NeZero.ne n)), one_mul]
  rw [← hδint]
  exact mul_le_mul_of_nonneg_left hsum (sq_nonneg c)

omit [NeZero n] in
lemma sq_dot_le (z u : Fin n → ℝ) (A : Fin n → Fin n → ℝ) :
    (∑ j, z j * (u j + ∑ k, A j k * z k)) ^ 2
      ≤ 2 * (∑ j, z j * u j) ^ 2 + 2 * ((∑ p, z p ^ 2) * ∑ i, (∑ k, A i k * z k) ^ 2) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ z fun i => ∑ k, A i k * z k
  have e : ∑ j, z j * (u j + ∑ k, A j k * z k) = (∑ j, z j * u j) + ∑ j, z j * ∑ k, A j k * z k := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [e]
  nlinarith [sq_nonneg ((∑ j, z j * u j) - ∑ j, z j * ∑ k, A j k * z k)]

/-- **The drift budget of one block**: E|b_l|² ≤ 2 c² (1/n + (1 + 2/n) c²) E|δx_l|². The drift is c (Z_l δ)_0 / √n
    along g_{l+1}; δ = M_l (g + (c|g|/√n) z0) is linear in row 0 plus an O(c) quadratic part, and E g gᵀ ∝ I
    (`integral_Mg`) compares the quadratic part's fourth moment with E|M_l g|² ≤ E|δx_l|². -/
theorem integral_Bv_sq (l : Fin L) :
    ∫ ω, Bv L c η ηE e ω l ⬝ᵥ Bv L c η ηE e ω l ∂(gaussPi (Idx n L))
      ≤ 2 * c ^ 2 * ((n : ℝ)⁻¹ + (1 + 2 / n) * c ^ 2) *
          ∫ ω, DX L c η ηE e ω l ⬝ᵥ DX L c η ηE e ω l ∂(gaussPi (Idx n L)) := by
  have hR := Rl_preserving (n := n) L c l
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (NeZero.ne n)
  have hn0 : (0 : ℝ) < n := lt_of_le_of_ne (Nat.cast_nonneg n) (Ne.symm hn)
  set M := fun ω : Idx n L → ℝ => Mm L c η ηE e ω l
  set g := fun ω : Idx n L → ℝ => G L c ω (l + 1)
  set a := fun ω : Idx n L → ℝ => c * nrm (g ω) / Real.sqrt n
  set A := fun (ω : Idx n L → ℝ) (i k : Fin n) => a ω * M ω i k
  set u := fun ω : Idx n L → ℝ => M ω *ᵥ g ω
  set z := fun ω : Idx n L → ℝ => z0 L l ω
  have hδ : ∀ ω, DX L c η ηE e (Rl L c l ω) l = fun j => u ω j + ∑ k, A ω j k * z ω k := fun ω => by
    rw [DX_Rl, mulVec_add, mulVec_smul]
    funext j
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct, Finset.mul_sum, u, A, z, M, g, a]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by ring
  -- measurability, moments and dependence of the pieces
  have hMc := continuous_Mm (n := n) L c η ηE e l
  have hgc := continuous_G (n := n) L c _ (l + 1) rfl
  have hac : Continuous a := (continuous_const.mul (continuous_nrm.comp hgc)).div_const _
  have hAm : ∀ i k, Measurable fun ω => A ω i k := fun i k =>
    (hac.mul ((continuous_apply_apply i k).comp hMc)).measurable
  have hum : Measurable u := (hMc.matrix_mulVec hgc).measurable
  have hM := momM_Mm (n := n) L c η ηE e l
  have hg := momV_G (n := n) L c _ (l + 1) rfl
  have hu : MomV u := hM.mulVec hg
  have ha2 : ∀ ω, a ω ^ 2 = c ^ 2 / n * (g ω ⬝ᵥ g ω) := fun ω => by
    simp only [a, div_pow, mul_pow, nrm_sq, Real.sq_sqrt (Nat.cast_nonneg n)]
    ring
  have ha : Mom a := Mom.of_abs_le (g := fun ω => 1 + c ^ 2 / n * (g ω ⬝ᵥ g ω))
    ((Mom.const 1).add ((hg.dot hg).const_mul _)) hac.measurable.aestronglyMeasurable fun ω => by
      rw [← ha2]
      nlinarith [abs_nonneg (a ω), sq_abs (a ω), sq_nonneg (|a ω| - 1)]
  have hA : ∀ i k, Mom fun ω => A ω i k := fun i k => ha.mul (hM i k)
  have hAd : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L l, ω t = ω' t) → A ω = A ω' := fun ω ω' h => by
    simp only [A, a, M, g, Mm_dep L c η ηE e l ω ω' h, G_dep L c l ω ω' h]
  have hud : ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ Tout L l, ω t = ω' t) → u ω = u ω' := fun ω ω' h => by
    simp only [u, M, g, Mm_dep L c η ηE e l ω ω' h, G_dep L c l ω ω' h]
  have hs : Function.Injective fun j : Fin n => (Sum.inl (l, 0, j) : Idx n L) := fun j j' h => by simpa using h
  have hsT : ∀ j, (Sum.inl (l, 0, j) : Idx n L) ∉ Tout L l := fun j => by rw [mem_Tout]; simp [bidx]
  have hz : ∀ j, Mom fun ω : Idx n L → ℝ => z ω j := fun j => Mom.coord _
  have hAz : MomV fun ω : Idx n L → ℝ => fun i => ∑ k, A ω i k * z ω k := fun i =>
    Mom.sum _ fun k _ => (hA i k).mul (hz k)
  have hX : Mom fun ω => (∑ j, z ω j * u ω j) ^ 2 :=
    ((Mom.sum _ fun j _ => (hz j).mul (hu j)).mul (Mom.sum _ fun j _ => (hz j).mul (hu j))).congr fun ω => sq _
  have hY : Mom fun ω => (∑ p, z ω p ^ 2) * ∑ i, (∑ k, A ω i k * z ω k) ^ 2 :=
    (Mom.sum _ fun p _ => ((hz p).mul (hz p)).congr fun ω => sq _).mul
      (Mom.sum _ fun i _ => ((hAz i).mul (hAz i)).congr fun ω => sq _)
  have hS : Mom fun ω => (∑ j, z ω j * (u ω j + ∑ k, A ω j k * z ω k)) ^ 2 := by
    have h := Mom.sum (Finset.univ : Finset (Fin n)) fun j _ => (hz j).mul ((hu j).add (hAz j))
    exact (h.mul h).congr fun ω => sq _
  -- E|b_l|² = (c²/n) E(z0 · δ)²
  have h1 : ∫ ω, Bv L c η ηE e ω l ⬝ᵥ Bv L c η ηE e ω l ∂(gaussPi (Idx n L))
      = c ^ 2 * (n : ℝ)⁻¹ * ∫ ω, (∑ j, z ω j * (u ω j + ∑ k, A ω j k * z ω k)) ^ 2 ∂(gaussPi (Idx n L)) := by
    rw [← integral_comp_preserving hR ((momV_Bv L c η ηE e l).dot (momV_Bv L c η ηE e l)).integrable.1,
      mul_assoc, ← integral_const_mul, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Bv_Rl_sq, Wt_mulVec, hδ, mul_pow, inv_sqrt_sq]
    rfl
  -- pointwise split
  have h2 : ∫ ω, (∑ j, z ω j * (u ω j + ∑ k, A ω j k * z ω k)) ^ 2 ∂(gaussPi (Idx n L))
      ≤ 2 * ∫ ω, (∑ j, z ω j * u ω j) ^ 2 ∂(gaussPi (Idx n L))
        + 2 * ∫ ω, (∑ p, z ω p ^ 2) * ∑ i, (∑ k, A ω i k * z ω k) ^ 2 ∂(gaussPi (Idx n L)) := by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add (hX.const_mul 2).integrable
      (hY.const_mul 2).integrable]
    exact integral_mono hS.integrable ((hX.const_mul 2).add (hY.const_mul 2)).integrable fun ω =>
      sq_dot_le (z ω) (u ω) (A ω)
  have h3 : ∫ ω, (∑ j, z ω j * u ω j) ^ 2 ∂(gaussPi (Idx n L)) = ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L)) :=
    integral_dot_sq _ hs (Tout L l) hsT hu hum hud
  have h4 : ∫ ω, (∑ p, z ω p ^ 2) * ∑ i, (∑ k, A ω i k * z ω k) ^ 2 ∂(gaussPi (Idx n L))
      = (n + 2) * ∫ ω, ∑ i, ∑ k, A ω i k ^ 2 ∂(gaussPi (Idx n L)) :=
    integral_sq_norm_mul _ hs (Tout L l) hsT hA hAm hAd
  have h5 : ∫ ω, ∑ i, ∑ k, A ω i k ^ 2 ∂(gaussPi (Idx n L)) = c ^ 2 * ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L)) := by
    have eA : ∀ ω, ∑ i, ∑ k, A ω i k ^ 2 = c ^ 2 / n * ((g ω ⬝ᵥ g ω) * ∑ i, ∑ k, M ω i k ^ 2) := fun ω => by
      simp only [A, mul_pow, ← Finset.mul_sum, ha2]
      ring
    have hMg : ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L))
        = (n : ℝ)⁻¹ * ∫ ω, (g ω ⬝ᵥ g ω) * ∑ i, ∑ k, M ω i k ^ 2 ∂(gaussPi (Idx n L)) :=
      integral_Mg L c η ηE e l l.2
    simp_rw [eA]
    rw [integral_const_mul, hMg]
    field_simp
  -- E|u|² ≤ E|δx_l|²
  have h6 : ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L))
      ≤ ∫ ω, DX L c η ηE e ω l ⬝ᵥ DX L c η ηE e ω l ∂(gaussPi (Idx n L)) := by
    rw [← integral_comp_preserving hR ((momV_DX L c η ηE e l).dot (momV_DX L c η ηE e l)).integrable.1]
    simp_rw [hδ]
    have hcross : ∫ ω, ∑ i, u ω i * ∑ k, A ω i k * z ω k ∂(gaussPi (Idx n L)) = 0 := by
      have eC : ∀ ω, ∑ i, u ω i * ∑ k, A ω i k * z ω k = ∑ k, z ω k * ∑ i, u ω i * A ω i k := fun ω => by
        simp only [Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => by ring
      simp_rw [eC]
      rw [integral_finsetSum _ fun k _ => ((hz k).mul (Mom.sum _ fun i _ => (hu i).mul (hA i k))).integrable]
      refine Finset.sum_eq_zero fun k _ => integral_coord_mul_dep (Tout L l) (hsT k)
        (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp hum).mul (hAm i k)) fun ω ω' h => ?_
      simp only [hud ω ω' h, hAd ω ω' h]
    have hcm : Mom fun ω => ∑ i, u ω i * ∑ k, A ω i k * z ω k := Mom.sum _ fun i _ => (hu i).mul (hAz i)
    have hle : ∀ ω, u ω ⬝ᵥ u ω + 2 * ∑ i, u ω i * ∑ k, A ω i k * z ω k
        ≤ (fun j => u ω j + ∑ k, A ω j k * z ω k) ⬝ᵥ (fun j => u ω j + ∑ k, A ω j k * z ω k) := fun ω => by
      rw [dotProduct, dotProduct, Finset.mul_sum (a := (2 : ℝ)), ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (∑ k, A ω i k * z ω k)]
    calc ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L))
        = ∫ ω, u ω ⬝ᵥ u ω + 2 * ∑ i, u ω i * ∑ k, A ω i k * z ω k ∂(gaussPi (Idx n L)) := by
          rw [integral_add (hu.dot hu).integrable (hcm.const_mul 2).integrable, integral_const_mul, hcross,
            mul_zero, add_zero]
      _ ≤ _ := integral_mono ((hu.dot hu).add (hcm.const_mul 2)).integrable
          ((hu.add hAz).dot (hu.add hAz)).integrable hle
  have hX0 : 0 ≤ ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L)) :=
    integral_nonneg fun ω => Finset.sum_nonneg fun i _ => mul_self_nonneg _
  rw [h1]
  calc c ^ 2 * (n : ℝ)⁻¹ * ∫ ω, (∑ j, z ω j * (u ω j + ∑ k, A ω j k * z ω k)) ^ 2 ∂(gaussPi (Idx n L))
      ≤ c ^ 2 * (n : ℝ)⁻¹ * (2 * ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L))
          + 2 * ((n + 2) * (c ^ 2 * ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L))))) := by
        rw [← h5, ← h4, ← h3]
        exact mul_le_mul_of_nonneg_left h2 (by positivity)
    _ = 2 * c ^ 2 * ((n : ℝ)⁻¹ + (1 + 2 / n) * c ^ 2) * ∫ ω, u ω ⬝ᵥ u ω ∂(gaussPi (Idx n L)) := by
        field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h6 (by positivity)

lemma measurable_Xv (l : ℕ) : Measurable fun ω : Idx n L → ℝ => Xv L c η ηE e ω l := by
  have hd : ∀ a, Measurable fun ω : Idx n L → ℝ => dir (G L c ω (l + 1)) a := fun a =>
    (measurable_pi_apply a).comp (measurable_dir.comp (continuous_G L c _ _ rfl).measurable)
  have hQ : ∀ a, Measurable fun ω : Idx n L → ℝ => Qv L c η ηE e ω l a := fun a =>
    ((continuous_apply a).comp (continuous_Qv L c η ηE e l)).measurable
  refine measurable_pi_iff.2 fun a => ?_
  simp only [Xv, Bv, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, dotProduct]
  exact (hQ a).sub ((Finset.measurable_sum _ fun k _ => (hd k).mul (hQ k)).mul (hd a))

lemma Xv_of_ge (ω : Idx n L → ℝ) {l : ℕ} (hl : L ≤ l) : Xv L c η ηE e ω l = 0 := by
  have hW : Wt L ω l = 0 := funext fun i => funext fun j => by simp [Wt, not_lt.2 hl]
  simp [Xv, Bv, Qv, hW]

/-- After the change of variables of block m, every g_j with j ≤ m reads only the coordinates outside the rows
    r ≠ 0 of block m. -/
lemma G_Rl_dep (m : Fin L) (ω ω' : Idx n L → ℝ) (h : ∀ t ∈ T0 L m, ω t = ω' t) {j : ℕ} (hj : j ≤ m) :
    G L c (Rl L c m ω) j = G L c (Rl L c m ω') j := by
  have hout : ∀ t ∈ Tout L m, ω t = ω' t := fun t ht => h t ((mem_T0 L).2 (Or.inl ((mem_Tout L).1 ht)))
  have hrd : rd L (Rl L c m ω) = rd L (Rl L c m ω') := by
    rw [rd_Rl, rd_Rl]
    exact rd_congr L fun i hi => hout i ((mem_Tout L).2 (by rw [hi]; omega))
  have hB : ∀ k, k ≠ (m : ℕ) → Wt L (Rl L c m ω) k = Wt L (Rl L c m ω') k := fun k hk => by
    rw [Wt_Rl_ne L c m ω hk, Wt_Rl_ne L c m ω' hk]
    exact Wt_congr L fun i hi => hout i ((mem_Tout L).2 (by rw [hi]; exact hk))
  have hz : z0 L m ω = z0 L m ω' := funext fun j => h _ ((mem_T0 L).2 (Or.inr rfl))
  unfold G
  rw [hrd]
  refine gb_probe L c _ m.2 hB ?_ (m - j) j rfl hj
  have h1 := probe_Rl L c m ω
  have h2 := probe_Rl L c m ω'
  unfold G at h1 h2
  rw [hrd] at h1
  rw [h1, h2, hz, ← G, ← G, G_dep L c m ω ω' hout]

lemma Xv_Rl_dep (m : Fin L) {l : ℕ} (hlm : l < m) (ω ω' : Idx n L → ℝ) (h : ∀ t ∈ T0 L m, ω t = ω' t) :
    Xv L c η ηE e (Rl L c m ω) l = Xv L c η ηE e (Rl L c m ω') l := by
  have hout : ∀ t ∈ Tout L m, ω t = ω' t := fun t ht => h t ((mem_T0 L).2 (Or.inl ((mem_Tout L).1 ht)))
  have hlm' : l ≠ (m : ℕ) := by omega
  have hW : Wt L (Rl L c m ω) l = Wt L (Rl L c m ω') l := by
    rw [Wt_Rl_ne L c m ω hlm', Wt_Rl_ne L c m ω' hlm']
    exact Wt_congr L fun i hi => hout i ((mem_Tout L).2 (by rw [hi]; exact hlm'))
  have hM : Mm L c η ηE e (Rl L c m ω) l = Mm L c η ηE e (Rl L c m ω') l := by
    rw [Mm_Rl_le L c η ηE e m ω hlm.le, Mm_Rl_le L c η ηE e m ω' hlm.le]
    exact Mm_congr L c η ηE e fun i hi => hout i ((mem_Tout L).2 (by omega))
  have hDX : DX L c η ηE e (Rl L c m ω) l = DX L c η ηE e (Rl L c m ω') l := by
    have hlL : l ≤ L := by omega
    rw [DX, DX, dxs_eq L c η ηE e _ _ l hlL, dxs_eq L c η ηE e _ _ l hlL, ← Mm, ← Mm, ← G, ← G, hM,
      G_Rl_dep L c m ω ω' h hlm.le]
  have hG : G L c (Rl L c m ω) (l + 1) = G L c (Rl L c m ω') (l + 1) := G_Rl_dep L c m ω ω' h hlm
  simp only [Xv, Bv, Qv, hW, hDX, hG]

/-- **Pairwise orthogonality of the fresh parts**: E⟨ξ_l, ξ_m⟩ = 0 for l < m. After the change of variables of
    block m, ξ_m is linear in the rows r ≠ 0 of Z_m, which nothing else (ξ_l included) reads. -/
theorem integral_Xv_orth {l m : ℕ} (hlm : l < m) :
    ∫ ω, Xv L c η ηE e ω l ⬝ᵥ Xv L c η ηE e ω m ∂(gaussPi (Idx n L)) = 0 := by
  by_cases hmL : L ≤ m
  · simp [Xv_of_ge L c η ηE e _ hmL]
  obtain ⟨mf, rfl⟩ : ∃ mf : Fin L, (mf : ℕ) = m := ⟨⟨m, by omega⟩, rfl⟩
  have hR := Rl_preserving (n := n) L c mf
  set F := fun ω : Idx n L → ℝ => Xv L c η ηE e (Rl L c mf ω) l
  set δ := fun ω : Idx n L → ℝ => DX L c η ηE e (Rl L c mf ω) mf
  set H := fun ω : Idx n L → ℝ => hh (G L c ω (mf + 1))
  have hHm : ∀ a b, Measurable fun ω : Idx n L → ℝ => H ω a b := fun a b =>
    (measurable_hh a b).comp (continuous_G L c _ _ rfl).measurable
  have hFm : Measurable F := (measurable_Xv L c η ηE e l).comp hR.measurable
  have hδm : Measurable δ := measurable_DX_Rl L c η ηE e mf
  have hF : MomV F := (momV_Xv L c η ηE e l).comp hR
  have hδ : MomV δ := momV_DX_Rl L c η ηE e mf
  have hHF : MomV fun ω => H ω *ᵥ F ω := MomV.bdd_mulVec hHm (fun ω a b => hh_entry_le _ a b) hF
  have hdepψ : ∀ r j, ∀ ω ω' : Idx n L → ℝ, (∀ t ∈ T0 L mf, ω t = ω' t) →
      (H ω *ᵥ F ω) r * δ ω j = (H ω' *ᵥ F ω') r * δ ω' j := fun r j ω ω' h => by
    have hH : H ω = H ω' := by
      simp only [H]
      rw [G_dep L c mf ω ω' fun t ht => h t ((mem_T0 L).2 (Or.inl ((mem_Tout L).1 ht)))]
    simp only [hH, F, δ, Xv_Rl_dep L c η ηE e mf hlm ω ω' h, DX_Rl_dep L c η ηE e mf ω ω' h]
  have e1 : ∀ ω, Xv L c η ηE e (Rl L c mf ω) l ⬝ᵥ Xv L c η ηE e (Rl L c mf ω) mf
      = c * (Real.sqrt n)⁻¹ * ∑ r, ∑ j, (if r = 0 then 0 else 1) *
          (ω (.inl (mf, r, j)) * ((H ω *ᵥ F ω) r * δ ω j)) := fun ω => by
    rw [Xv_Rl, dotProduct_smul, smul_eq_mul, dotProduct_mulVec, ← mulVec_transpose, hh_transpose, mul_assoc,
      Finset.mul_sum]
    congr 1
    simp only [dotProduct]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Pi.sub_apply, Pi.smul_apply, Wt_mulVec, smul_eq_mul, Finset.mul_sum]
    by_cases hr : r = 0
    · subst hr
      simp only [e0, Pi.single_apply, ite_true, mul_one, zero_mul, Finset.sum_const_zero]
      rw [Wt_mulVec, Finset.mul_sum, sub_self, mul_zero, mul_zero]
    · simp only [e0, Pi.single_apply, hr, ite_false, mul_zero, sub_zero, one_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [H, F, δ]
      ring
  rw [← integral_comp_preserving hR ((momV_Xv L c η ηE e l).dot (momV_Xv L c η ηE e mf)).integrable.1]
  simp_rw [e1]
  rw [integral_const_mul]
  have hterm : ∀ r j, Mom fun ω : Idx n L → ℝ => (if r = 0 then 0 else 1) *
      (ω (.inl (mf, r, j)) * ((H ω *ᵥ F ω) r * δ ω j)) := fun r j =>
    ((Mom.coord _).mul ((hHF r).mul (hδ j))).const_mul _
  rw [integral_finsetSum _ fun r _ => (Mom.sum _ fun j _ => hterm r j).integrable]
  refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun r _ => ?_)
  rw [integral_finsetSum _ fun j _ => (hterm r j).integrable]
  refine Finset.sum_eq_zero fun j _ => ?_
  rw [integral_const_mul]
  by_cases hr : r = 0
  · simp [hr]
  · have hψm : Measurable fun ω => (H ω *ᵥ F ω) r * δ ω j := by
      have h1 : Measurable fun ω => (H ω *ᵥ F ω) r := by
        simp only [mulVec, dotProduct]
        exact Finset.measurable_sum _ fun k _ => (hHm r k).mul ((measurable_pi_apply k).comp hFm)
      exact h1.mul ((measurable_pi_apply j).comp hδm)
    rw [integral_coord_mul_dep (T0 L mf) (by rw [mem_T0]; simp [bidx, row, hr]) hψm (hdepψ r j), mul_zero]

/-- **The drift budget** at α = ½ (c = c0 / √L): Σ_{l<j} E|b_l|² ≤ (B / L²) Σ_{l<j} E|δx_l|² with
    B = 2 c0² (L/n + (1 + 2/n) c0²), for every j ≤ L: uniform in the depth on L ≤ ρ n (and in the width-first limit). -/
theorem drift_budget (hL : 0 < L) (c0 : ℝ) (j : ℕ) (hj : j ≤ L) :
    ∑ l ∈ range j, ∫ ω, Bv L (c0 / Real.sqrt L) η ηE e ω l ⬝ᵥ Bv L (c0 / Real.sqrt L) η ηE e ω l
        ∂(gaussPi (Idx n L))
      ≤ 2 * c0 ^ 2 * (L / n + (1 + 2 / n) * c0 ^ 2) / L ^ 2 *
          ∑ l ∈ range j, ∫ ω, DX L (c0 / Real.sqrt L) η ηE e ω l ⬝ᵥ DX L (c0 / Real.sqrt L) η ηE e ω l
            ∂(gaussPi (Idx n L)) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hc2 : (c0 / Real.sqrt L) ^ 2 = c0 ^ 2 / L := by rw [div_pow, Real.sq_sqrt hLR.le]
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun l hl => ?_
  have h := integral_Bv_sq L (c0 / Real.sqrt L) η ηE e ⟨l, by simp at hl; omega⟩
  refine h.trans (le_of_eq ?_)
  rw [hc2]
  field_simp

/-- **The prefix bound of the prop channel** (`assumptions.DEPTH_COHERENCE` in L²: the hypotheses of `prefix_l2` on
    the executed network). Linear residual stack at its Gaussian initialisation, first-order change of one SGD step
    (any rates η, ηE), c = c0 / √L, every j ≤ L:
    E|Σ_{l<j} Q_l|² ≤ (|c0| + √B)² / L · Σ_{l<j} E|δx_l|², B = 2 c0² (L/n + (1 + 2/n) c0²). -/
theorem prefix_tangent (hL : 0 < L) (c0 : ℝ) (j : ℕ) (hj : j ≤ L) :
    ∫ ω, (∑ l ∈ range j, Qv L (c0 / Real.sqrt L) η ηE e ω l) ⬝ᵥ (∑ l ∈ range j, Qv L (c0 / Real.sqrt L) η ηE e ω l)
        ∂(gaussPi (Idx n L))
      ≤ (|c0| + Real.sqrt (2 * c0 ^ 2 * (L / n + (1 + 2 / n) * c0 ^ 2))) ^ 2 / L *
          ∑ l ∈ range j, ∫ ω, DX L (c0 / Real.sqrt L) η ηE e ω l ⬝ᵥ DX L (c0 / Real.sqrt L) η ηE e ω l
            ∂(gaussPi (Idx n L)) := by
  set c := c0 / Real.sqrt L
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hc2 : c ^ 2 = c0 ^ 2 / L := by rw [div_pow, Real.sq_sqrt hLR.le]
  let _ : MeasureSpace (Idx n L → ℝ) := ⟨gaussPi (Idx n L)⟩
  have : IsProbabilityMeasure (volume : Measure (Idx n L → ℝ)) :=
    inferInstanceAs (IsProbabilityMeasure (gaussPi (Idx n L)))
  have hnorm : ∀ u : Fin n → ℝ, ‖(WithLp.toLp 2 u : EuclideanSpace ℝ (Fin n))‖ ^ 2 = u ⬝ᵥ u := fun u => by
    rw [EuclideanSpace.real_norm_sq_eq]
    simp [dotProduct, sq]
  have hinner : ∀ u v : Fin n → ℝ,
      inner ℝ (WithLp.toLp 2 u : EuclideanSpace ℝ (Fin n)) (WithLp.toLp 2 v) = u ⬝ᵥ v := fun u v => by
    simp [PiLp.inner_apply, dotProduct, mul_comm]
  have hmem : ∀ {u : (Idx n L → ℝ) → Fin n → ℝ}, Measurable u → MomV u →
      MemLp (fun ω => (WithLp.toLp 2 (u ω) : EuclideanSpace ℝ (Fin n))) 2 volume := fun hum hu => by
    refine (memLp_two_iff_integrable_sq_norm
      ((PiLp.continuous_toLp 2 _).measurable.comp hum).aestronglyMeasurable).2 ?_
    simp only [hnorm]
    exact (hu.dot hu).integrable
  set ξ := fun l ω => (WithLp.toLp 2 (Xv L c η ηE e ω l) : EuclideanSpace ℝ (Fin n))
  set b := fun l ω => (WithLp.toLp 2 (Bv L c η ηE e ω l) : EuclideanSpace ℝ (Fin n))
  set d := fun l ω => ‖(WithLp.toLp 2 (DX L c η ηE e ω l) : EuclideanSpace ℝ (Fin n))‖
  have hBm : ∀ l, Measurable fun ω : Idx n L → ℝ => Bv L c η ηE e ω l := fun l => by
    have h := ((continuous_Qv L c η ηE e l).measurable).sub (measurable_Xv L c η ηE e l)
    rwa [show (fun ω => Qv L c η ηE e ω l) - (fun ω => Xv L c η ηE e ω l) = fun ω => Bv L c η ηE e ω l from
      funext fun ω => by simp [Xv]] at h
  have key := prefix_l2 (Ω := Idx n L → ℝ) hL ξ b d (V := c0 ^ 2)
    (B := 2 * c0 ^ 2 * (L / n + (1 + 2 / n) * c0 ^ 2)) (sq_nonneg c0) (by positivity)
    (fun l => hmem (measurable_Xv L c η ηE e l) (momV_Xv L c η ηE e l))
    (fun l => hmem (hBm l) (momV_Bv L c η ηE e l))
    (fun l m hlm => by
      simp only [ξ, hinner]
      rcases lt_or_gt_of_ne hlm with h | h
      · exact integral_Xv_orth L c η ηE e h
      · simp_rw [dotProduct_comm (Xv L c η ηE e _ l)]
        exact integral_Xv_orth L c η ηE e h)
    (fun l hl => by
      simp only [ξ, d, hnorm]
      have h := integral_Xv_sq L c η ηE e ⟨l, hl⟩
      rwa [hc2] at h)
    (fun j hj => by
      simp only [b, d, hnorm]
      exact drift_budget L η ηE e hL c0 j hj)
    j hj
  have hQ : ∀ ω, ∑ l ∈ range j, (ξ l ω + b l ω) = WithLp.toLp 2 (∑ l ∈ range j, Qv L c η ηE e ω l) := fun ω => by
    simp only [ξ, b, ← WithLp.toLp_add, Xv, sub_add_cancel]
    rw [← WithLp.toLp_sum]
  simp only [hQ, hnorm, d, Real.sqrt_sq_eq_abs] at key
  exact key

end Gauss

end TensorEngine.DepthRay.DriftHalf
