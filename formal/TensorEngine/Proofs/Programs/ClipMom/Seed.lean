/- Clipping moments of NETSOR⊤ programs with an abstract input map (`GenX.gvarsT`), the seed: the matrices are read
   from the one-class VarDim seed (`ProgramsModes.toIdx`), so the operator event, its tails and the Poincaré bounds
   of `VardimReal` apply. The executed op is linear in its input (`act_sub`), bounded by `opMax` in both
   orientations (`vn_act_le`) and by the Frobenius norm of the seed (`vn_act_sub_le`); the program is row-equivariant
   when its input map is (`gvarsT_perm`). -/
import TensorEngine.Proofs.Programs.General.X.Base
import TensorEngine.Proofs.ProgramsModes.Bridge
import TensorEngine.Proofs.VardimReal.UniformNet

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- The seed spec: M square matrices of one class. -/
abbrev S0 : Spec Unit := ProgramsModes.uSpec mat tr 0 fun _ _ => 0

/-- Seeds at width n. -/
abbrev Seed (n : ℕ) : Type := WIdx (S0 mat tr) (ProgramsModes.wd n) → ℝ

/-- The seed law. -/
abbrev sLaw (n : ℕ) : Measure (Seed mat tr n) := law (S0 mat tr) (ProgramsModes.wd n)

/-- The matrices of a seed. -/
abbrev mats {n : ℕ} (W : Seed mat tr n) : Idx M n → ℝ := ProgramsModes.toIdx mat tr 0 (fun _ _ => 0) n W

/-- The largest operator norm of the seed's normalised matrices. -/
abbrev opMax {n : ℕ} (W : Seed mat tr n) : ℝ := opNormMax (S0 mat tr) (ProgramsModes.wd n) W

/-- Euclidean norm of a vector. -/
def vn {n : ℕ} (x : Fin n → ℝ) : ℝ := ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin n))‖

/-- The executed op of instruction k on an input. -/
def act {n : ℕ} (Ws : Idx M n → ℝ) (k : ℕ) (x : Fin n → ℝ) : Fin n → ℝ :=
  if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) x else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) x

section Vn

variable {n : ℕ}

lemma vn_nonneg (x : Fin n → ℝ) : 0 ≤ vn x := norm_nonneg _

lemma vn_sq (x : Fin n → ℝ) : vn x ^ 2 = ∑ i, x i ^ 2 := by
  simp [vn, EuclideanSpace.real_norm_sq_eq]

lemma vn_add_le (x y : Fin n → ℝ) : vn (x + y) ≤ vn x + vn y := by
  unfold vn
  rw [WithLp.toLp_add]
  exact norm_add_le _ _

lemma vn_sub_le (x y z : Fin n → ℝ) : vn (x - z) ≤ vn (x - y) + vn (y - z) := by
  simpa using vn_add_le (x - y) (y - z)

lemma vn_neg (x : Fin n → ℝ) : vn (-x) = vn x := by
  unfold vn
  rw [WithLp.toLp_neg, norm_neg]

lemma vn_smul (c : ℝ) (x : Fin n → ℝ) : vn (c • x) = |c| * vn x := by
  unfold vn
  rw [WithLp.toLp_smul, norm_smul, Real.norm_eq_abs]

lemma abs_le_vn (x : Fin n → ℝ) (i : Fin n) : |x i| ≤ vn x :=
  PiLp.norm_apply_le (WithLp.toLp 2 x) i

lemma vn_le_of_abs_le {x : Fin n → ℝ} {β : ℝ} (hβ : 0 ≤ β) (h : ∀ i, |x i| ≤ β) : vn x ≤ β * Real.sqrt n := by
  rw [← Real.sqrt_sq (vn_nonneg x), vn_sq, ← Real.sqrt_sq hβ, ← Real.sqrt_mul (sq_nonneg β)]
  refine Real.sqrt_le_sqrt ?_
  calc ∑ i, x i ^ 2 ≤ ∑ _i : Fin n, β ^ 2 := sum_le_sum fun i _ => by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
    _ = β ^ 2 * n := by simp [mul_comm]

/-- Cauchy–Schwarz: Σ |x_i| ≤ √n ‖x‖. -/
lemma sum_abs_le_vn (x : Fin n → ℝ) : ∑ i, |x i| ≤ Real.sqrt n * vn x := by
  have h := sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin n => (1 : ℝ)) fun i => |x i|
  simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, sq_abs] at h
  rw [← Real.sqrt_sq (sum_nonneg fun i _ => abs_nonneg (x i)), ← Real.sqrt_sq (vn_nonneg x), vn_sq,
    ← Real.sqrt_mul (Nat.cast_nonneg n)]
  exact Real.sqrt_le_sqrt h

lemma vn_le_of_abs_le_vn {x y : Fin n → ℝ} (h : ∀ i, |x i| ≤ y i) : vn x ≤ vn y := by
  have hy : ∀ i, 0 ≤ y i := fun i => (abs_nonneg _).trans (h i)
  rw [← Real.sqrt_sq (vn_nonneg x), ← Real.sqrt_sq (vn_nonneg y), vn_sq, vn_sq]
  exact Real.sqrt_le_sqrt (sum_le_sum fun i _ => by
    rw [← sq_abs (x i)]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2)

lemma vn_abs (x : Fin n → ℝ) : vn (fun i => |x i|) = vn x := by
  rw [← Real.sqrt_sq (vn_nonneg (fun i => |x i|)), ← Real.sqrt_sq (vn_nonneg x), vn_sq, vn_sq]
  simp only [sq_abs]

lemma vn_sum_le {ι : Type*} (s : Finset ι) (f : ι → Fin n → ℝ) : vn (∑ c ∈ s, f c) ≤ ∑ c ∈ s, vn (f c) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [vn]
  | insert c s hc ih =>
      rw [sum_insert hc, sum_insert hc]
      exact (vn_add_le _ _).trans (add_le_add le_rfl ih)

lemma vn_zero : vn (0 : Fin n → ℝ) = 0 := by
  unfold vn
  rw [WithLp.toLp_zero, norm_zero]

lemma vn_fin_zero (x : Fin 0 → ℝ) : vn x = 0 := by
  rw [← Real.sqrt_sq (vn_nonneg x), vn_sq, Fin.sum_univ_zero, Real.sqrt_zero]

lemma vn_const (c : ℝ) : vn (fun _ : Fin n => c) = |c| * Real.sqrt n := by
  rw [← Real.sqrt_sq (vn_nonneg _), vn_sq, ← Real.sqrt_sq (abs_nonneg c), ← Real.sqrt_mul (sq_nonneg _)]
  simp [mul_comm]

end Vn

variable {mat tr}

lemma act_sub {n : ℕ} (Ws : Idx M n → ℝ) (k : ℕ) (x y : Fin n → ℝ) :
    act mat tr Ws k x - act mat tr Ws k y = act mat tr Ws k (x - y) := by
  funext i
  unfold act
  split_ifs <;> simp only [Ops.linear_apply, Ops.linearT_apply, Pi.sub_apply] <;>
    rw [← sub_mul, ← sum_sub_distrib] <;> exact congrArg (· * _) (sum_congr rfl fun j _ => by ring)

lemma act_mats_sub {n : ℕ} (W W' : Seed mat tr n) (k : ℕ) (x : Fin n → ℝ) :
    act mat tr (mats mat tr W) k x - act mat tr (mats mat tr W') k x = act mat tr (mats mat tr (W - W')) k x := by
  funext i
  unfold act
  split_ifs <;> simp only [Ops.linear_apply, Ops.linearT_apply, Pi.sub_apply, blk, ProgramsModes.toIdx] <;>
    rw [← sub_mul, ← sum_sub_distrib] <;> exact congrArg (· * _) (sum_congr rfl fun j _ => by ring)

/-- The normalised forward op of a seed matrix is bounded by `opMax`. -/
lemma linearE_le_opMax {n : ℕ} (W : Seed mat tr n) (w : Fin M) (v : Vec n) :
    ‖linearE (1 / Real.sqrt n) (blk (mats mat tr W) w) v‖ ≤ opMax mat tr W * ‖v‖ := by
  have hm : matrixNorm (S0 mat tr) (ProgramsModes.wd n) W w ≤ opMax mat tr W :=
    (opNormMax_le_iff _ _ (opNormMax_nonneg _ _ W)).1 le_rfl w
  rw [linearE_eq_smul, norm_smul, Real.norm_of_nonneg (by positivity)]
  calc 1 / Real.sqrt n * ‖Comp3.rectCLM (blk (mats mat tr W) w) v‖
      ≤ 1 / Real.sqrt n * (‖Comp3.rectCLM (blk (mats mat tr W) w)‖ * ‖v‖) := by
        gcongr
        exact ContinuousLinearMap.le_opNorm _ _
    _ = matrixNorm (S0 mat tr) (ProgramsModes.wd n) W w * ‖v‖ := by
        show _ = factor (S0 mat tr) (ProgramsModes.wd n) w * ‖Comp3.rectCLM (matrix (S0 mat tr) W w)‖ * ‖v‖
        rw [mul_assoc]
        rfl
    _ ≤ _ := by gcongr

/-- **Operator bound**: the executed op of a seed, in either orientation, is bounded by `opMax`. -/
lemma vn_act_le {n : ℕ} (W : Seed mat tr n) (k : ℕ) (x : Fin n → ℝ) :
    vn (act mat tr (mats mat tr W) k x) ≤ opMax mat tr W * vn x := by
  unfold act vn
  split_ifs
  · exact transpose_operator_bound _ _ (opNormMax_nonneg _ _ W) (linearE_le_opMax W (mat k)) (WithLp.toLp 2 x)
  · exact linearE_le_opMax W (mat k) (WithLp.toLp 2 x)

/-- Σ_(i,j) A_ij² over one block is at most the squared Frobenius norm of the seed. -/
lemma sum_blk_sq_le {n : ℕ} (W : Seed mat tr n) (w : Fin M) :
    ∑ i, ∑ j, blk (mats mat tr W) w i j ^ 2 ≤ ∑ x, W x ^ 2 := by
  rw [Fintype.sum_sigma]
  refine (le_of_eq ?_).trans (single_le_sum (f := fun w' => ∑ p : Fin n × Fin n, W ⟨w', p⟩ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ w))
  rw [← Finset.sum_product']
  rfl

/-- **Frobenius bound**: the executed op of a seed is bounded by its Frobenius norm over √n. -/
lemma vn_act_fro {n : ℕ} (W : Seed mat tr n) (k : ℕ) (x : Fin n → ℝ) :
    vn (act mat tr (mats mat tr W) k x) ≤ 1 / Real.sqrt n * Real.sqrt (∑ y, W y ^ 2) * vn x := by
  set A := blk (mats mat tr W) (mat k)
  have hrow : ∀ (i : Fin n) (a : Fin n → ℝ), (∑ j, a j * x j) ^ 2 ≤ (∑ j, a j ^ 2) * vn x ^ 2 := fun i a => by
    rw [vn_sq]
    exact sum_mul_sq_le_sq_mul_sq _ _ _
  have hS : ∑ i, ∑ j, A i j ^ 2 ≤ ∑ y, W y ^ 2 := sum_blk_sq_le W (mat k)
  have hsq : vn (act mat tr (mats mat tr W) k x) ^ 2 ≤ (1 / Real.sqrt n) ^ 2 * (∑ y, W y ^ 2) * vn x ^ 2 := by
    rw [vn_sq]
    unfold act
    split_ifs
    · calc ∑ i, Ops.linearT (1 / Real.sqrt n) A x i ^ 2
          = (1 / Real.sqrt n) ^ 2 * ∑ i, (∑ j, A j i * x j) ^ 2 := by
            simp only [Ops.linearT_apply, mul_pow, ← sum_mul]
            rw [mul_comm]
            congr 1
            refine sum_congr rfl fun i _ => ?_
            congr 1
            exact sum_congr rfl fun j _ => mul_comm _ _
        _ ≤ (1 / Real.sqrt n) ^ 2 * ∑ i, (∑ j, A j i ^ 2) * vn x ^ 2 := by
            gcongr with i
            exact hrow i _
        _ ≤ _ := by
            rw [← sum_mul, sum_comm, mul_assoc]
            gcongr
    · calc ∑ i, Ops.linear (1 / Real.sqrt n) A x i ^ 2
          = (1 / Real.sqrt n) ^ 2 * ∑ i, (∑ j, A i j * x j) ^ 2 := by
            simp only [Ops.linear_apply, mul_pow, ← sum_mul]
            rw [mul_comm]
        _ ≤ (1 / Real.sqrt n) ^ 2 * ∑ i, (∑ j, A i j ^ 2) * vn x ^ 2 := by
            gcongr with i
            exact hrow i _
        _ ≤ _ := by
            rw [← sum_mul, mul_assoc]
            gcongr
  have h0 : 0 ≤ 1 / Real.sqrt n * Real.sqrt (∑ y, W y ^ 2) * vn x := by
    have := vn_nonneg x
    positivity
  refine (pow_le_pow_iff_left₀ (vn_nonneg _) h0 two_ne_zero).1 ?_
  rw [mul_pow, mul_pow, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
  exact hsq

/-- Changing the seed moves the executed op by at most the Frobenius norm of the change over √n. -/
lemma vn_act_sub_le {n : ℕ} (W W' : Seed mat tr n) (k : ℕ) (x : Fin n → ℝ) :
    vn (act mat tr (mats mat tr W) k x - act mat tr (mats mat tr W') k x)
      ≤ 1 / Real.sqrt n * Real.sqrt (∑ y, (W y - W' y) ^ 2) * vn x := by
  rw [act_mats_sub]
  exact vn_act_fro (W - W') k x

/-! ### The executed program -/

lemma xin_self (X : GenX.InMap) {n k : ℕ} (G : Fin n → Fin k → ℝ) : GenX.xin X G k = X k G := by
  unfold GenX.xin
  rw [dite_eq_left le_rfl]
  rfl

/-- G-var k is the executed op on input k. -/
lemma gvarsT_last (X : GenX.InMap) {n k : ℕ} (Ws : Idx M n → ℝ) :
    (fun i => GenX.gvarsT mat tr X n (k + 1) Ws i (Fin.last k))
      = act mat tr Ws k (X k (GenX.gvarsT mat tr X n k Ws)) := by
  funext i
  simp only [GenX.gvarsT, Fin.snoc_last, xin_self, act]

lemma measurable_gvarsT {X : GenX.InMap} (hX : GenX.Meas X) {n : ℕ} :
    ∀ k, Measurable (GenX.gvarsT mat tr X n k (M := M))
  | 0 => measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun t => t.elim0
  | k + 1 => by
    have ih := measurable_gvarsT hX (n := n) k
    have hx : Measurable fun Ws : Idx M n → ℝ => X k (GenX.gvarsT mat tr X n k Ws) := (hX n k).comp ih
    have hxj : ∀ j, Measurable fun Ws : Idx M n → ℝ => X k (GenX.gvarsT mat tr X n k Ws) j :=
      fun j => (measurable_pi_apply j).comp hx
    have hl : ∀ i, Measurable fun Ws : Idx M n → ℝ => act mat tr Ws k (X k (GenX.gvarsT mat tr X n k Ws)) i := by
      intro i
      unfold act
      split_ifs
      · simp only [Ops.linearT_apply, blk]
        refine Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _
        exact (hxj j).mul (measurable_pi_apply _)
      · simp only [Ops.linear_apply, blk]
        refine Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _
        exact (measurable_pi_apply _).mul (hxj j)
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun t => ?_
    refine Fin.lastCases ?_ (fun s => ?_) t
    · have e : (fun Ws => GenX.gvarsT mat tr X n (k + 1) Ws i (Fin.last k)) =
          fun Ws => act mat tr Ws k (X k (GenX.gvarsT mat tr X n k Ws)) i :=
        funext fun Ws => congrFun (gvarsT_last X Ws) i
      rw [e]
      exact hl i
    · simp only [GenX.gvarsT, Fin.snoc_castSucc]
      exact (measurable_pi_apply s).comp ((measurable_pi_apply i).comp ih)

/-- An input map is row-equivariant. -/
def Equivariant (X : GenX.InMap) : Prop :=
  ∀ (n a : ℕ) (π : Equiv.Perm (Fin n)) (G : Fin n → Fin a → ℝ), X a (fun i => G (π i)) = fun i => X a G (π i)

/-- The matrices with rows and columns relabelled by π. -/
def permW {n : ℕ} (π : Equiv.Perm (Fin n)) (Ws : Idx M n → ℝ) : Idx M n → ℝ := fun x => Ws (x.1, π x.2.1, π x.2.2)

lemma mats_permute {n : ℕ} (π : Equiv.Perm (Fin n)) (W : Seed mat tr n) :
    mats mat tr (permuteWeights (S0 mat tr) (fun _ => π) W) = permW π (mats mat tr W) := rfl

lemma act_perm {n : ℕ} (π : Equiv.Perm (Fin n)) (Ws : Idx M n → ℝ) (k : ℕ) (x : Fin n → ℝ) :
    act mat tr (permW π Ws) k (fun i => x (π i)) = fun i => act mat tr Ws k x (π i) := by
  funext i
  unfold act
  split_ifs
  · simp only [Ops.linearT_apply, blk, permW]
    congr 1
    exact Equiv.sum_comp π fun j => x j * Ws (mat k, j, π i)
  · simp only [Ops.linear_apply, blk, permW]
    congr 1
    exact Equiv.sum_comp π fun j => Ws (mat k, π i, j) * x j

/-- **Row equivariance**: relabelling the matrices relabels the rows. -/
lemma gvarsT_perm {X : GenX.InMap} (hX : Equivariant X) {n : ℕ} (π : Equiv.Perm (Fin n)) (Ws : Idx M n → ℝ) :
    ∀ k, GenX.gvarsT mat tr X n k (permW π Ws) = fun i => GenX.gvarsT mat tr X n k Ws (π i)
  | 0 => funext fun _ => funext fun t => t.elim0
  | k + 1 => by
    have ih := gvarsT_perm hX π Ws k
    have hl : (fun i => GenX.gvarsT mat tr X n (k + 1) (permW π Ws) i (Fin.last k)) =
        fun i => GenX.gvarsT mat tr X n (k + 1) Ws (π i) (Fin.last k) := by
      have e : X k (fun i => GenX.gvarsT mat tr X n k Ws (π i)) = fun i => X k (GenX.gvarsT mat tr X n k Ws) (π i) :=
        hX n k π _
      rw [gvarsT_last, ih, e, act_perm]
      funext i
      exact (congrFun (gvarsT_last X Ws) (π i)).symm
    funext i t
    refine Fin.lastCases ?_ (fun s => ?_) t
    · exact congrFun hl i
    · simp only [GenX.gvarsT, Fin.snoc_castSucc, ih]

end TensorEngine.Programs.ClipMom
