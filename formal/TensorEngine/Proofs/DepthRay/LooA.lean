/- Backward leave-one-out in L² for the α = 1 single-matrix pre-norm stack (`Programs.PreNorm.netDk`) at Gaussian init.

   Blocks are truncated to ‖W_k/√n‖ ≤ R (`tblk`) and the blocks in S removed (`tW R S`). Removing one more block m
   moves every backward signal δ_k by O(c) in L², uniformly in n (`netDk_loo_L2`, c = c₀/L): a second-moment
   recursion backwards in depth. The pathwise step (`loo_step`) has one term without an n-uniform pathwise bound,
   (act'(nz x_j) − act'(nz x'_j)) ⊙ W_jᵀδ'/√n. Splitting δ' = δ'' + (δ' − δ''), δ'' the signal with block j also
   removed, the first part is O(c) in L² by `hadamard_transpose` (δ'' and the stream before j do not read block j)
   and the second is the leave-one-out difference of block j before its own jump. -/
import TensorEngine.Proofs.DepthRay.Limit
import TensorEngine.Proofs.DepthRay.Suffix

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg')
open Rules.TrainedDeep (crossN)

section Vjp

/-! ### The executed norm backward: linear in the gradient, Lipschitz in the stream point -/

variable {n : ℕ} {ε γ : ℝ}

lemma vjp_add (x g h : Fin n → ℝ) :
    Ops.rmsnormGainVjp ε (fun _ => γ) (fun j => g j + h j) x
      = fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g x i + Ops.rmsnormGainVjp ε (fun _ => γ) h x i := by
  funext i
  simp only [vjp_apply, add_mul, Finset.sum_add_distrib]
  ring

lemma vjp_zero (x : Fin n → ℝ) : Ops.rmsnormGainVjp ε (fun _ => γ) (fun _ => 0) x = fun _ => 0 := by
  funext i
  simp [vjp_apply]

lemma vjp_neg (x g : Fin n → ℝ) :
    Ops.rmsnormGainVjp ε (fun _ => γ) (fun j => -g j) x = fun i => -Ops.rmsnormGainVjp ε (fun _ => γ) g x i := by
  funext i
  simp only [vjp_apply, neg_mul, Finset.sum_neg_distrib]
  ring

/-- The norm backward in normalised form: (γ/r)(g − ⟨g, x̂⟩_n x̂) with x̂ = `nz ε 1 x`. -/
lemma vjp_hat (hε : 0 < ε) (g x : Fin n → ℝ) (i : Fin n) :
    Ops.rmsnormGainVjp ε (fun _ => γ) g x i = γ / rr ε x * (g i - crossN g (nz ε 1 x) * nz ε 1 x i) := by
  have hr := (rr_pos hε x).ne'
  have e : ∑ j, g j * nz ε 1 x j = 1 / rr ε x * ∑ j, g j * x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [nz_apply]; ring
  rw [vjp_apply, crossN, e, nz_apply]
  field_simp
  ring

/-- The executed norm backward is (6|γ|/ε)-Lipschitz in the stream point, per unit gradient (ε > 0, every n). -/
theorem nrm_vjp_sub_le (hε : 0 < ε) (g x y : Fin n → ℝ) :
    nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g x i - Ops.rmsnormGainVjp ε (fun _ => γ) g y i)
      ≤ 6 * |γ| / ε * nrm g * nrm (fun i => x i - y i) := by
  have hx := rr_pos hε x
  have hy := rr_pos hε y
  have he := Real.sqrt_pos.2 hε
  have hee : Real.sqrt ε * Real.sqrt ε = ε := Real.mul_self_sqrt hε.le
  set a := nz ε 1 x
  set b := nz ε 1 y
  set s := 1 / rr ε x
  set t := 1 / rr ε y
  set p := crossN g a
  set q := crossN g b
  set d := nrm (fun i => x i - y i)
  set G := nrm g
  have hd : 0 ≤ d := nrm_nonneg _
  have hG : 0 ≤ G := nrm_nonneg _
  have ha : nrm a ≤ 1 := by simpa using nrm_nz_le hε 1 x
  have hb : nrm b ≤ 1 := by simpa using nrm_nz_le hε 1 y
  have hab : nrm (fun i => a i - b i) ≤ 2 / Real.sqrt ε * d := by simpa using nrm_nz_sub_le hε 1 x y
  have hp : |p| ≤ G := (abs_avg_le g a).trans (by nlinarith [nrm_nonneg a])
  have hq : |q| ≤ G := (abs_avg_le g b).trans (by nlinarith [nrm_nonneg b])
  have hpq : |p - q| ≤ G * (2 / Real.sqrt ε * d) := by
    have e : p - q = (∑ i, g i * (a i - b i)) / n := by
      simp only [p, q, crossN, mul_sub, Finset.sum_sub_distrib, sub_div]
    rw [e]
    exact (abs_avg_le g _).trans (mul_le_mul_of_nonneg_left hab hG)
  have hst : |s - t| ≤ d / ε := by
    have e : s - t = (rr ε y - rr ε x) / (rr ε x * rr ε y) := by
      simp only [s, t]
      field_simp
    rw [e, abs_div, abs_of_pos (mul_pos hx hy), abs_sub_comm]
    have h1 : ε ≤ rr ε x * rr ε y :=
      hee.symm.le.trans (mul_le_mul (rr_ge hε x) (rr_ge hε y) he.le hx.le)
    exact div_le_div₀ hd (abs_rr_sub_le hε x y) hε h1
  have ht : |t| ≤ 1 / Real.sqrt ε := by
    rw [abs_of_pos (by positivity)]
    exact div_le_div_of_nonneg_left zero_le_one he (rr_ge hε y)
  have e : (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g x i - Ops.rmsnormGainVjp ε (fun _ => γ) g y i)
      = fun i => ((γ * (s - t)) * g i + (-(γ * (s - t) * p)) * a i) + ((-(γ * t * (p - q))) * a i
          + (-(γ * t * q)) * (a i - b i)) := by
    funext i
    rw [vjp_hat hε, vjp_hat hε]
    simp only [s, t, p, q, a, b]
    ring
  rw [e]
  refine (nrm_add_le _ _).trans ?_
  refine (add_le_add ((nrm_add_le _ _).trans_eq (by rw [nrm_smul, nrm_smul]))
    ((nrm_add_le _ _).trans_eq (by rw [nrm_smul, nrm_smul]))).trans ?_
  simp only [abs_mul, abs_neg]
  have hγ := abs_nonneg γ
  have ha0 := nrm_nonneg a
  have hab0 := nrm_nonneg (fun i => a i - b i)
  have h1 : |γ| * |s - t| * G ≤ |γ| * (d / ε) * G := by gcongr
  have h2 : |γ| * |s - t| * |p| * nrm a ≤ |γ| * (d / ε) * G * 1 := by gcongr
  have h3 : |γ| * |t| * |p - q| * nrm a ≤ |γ| * (1 / Real.sqrt ε) * (G * (2 / Real.sqrt ε * d)) * 1 := by gcongr
  have h4 : |γ| * |t| * |q| * nrm (fun i => a i - b i) ≤ |γ| * (1 / Real.sqrt ε) * G * (2 / Real.sqrt ε * d) := by
    gcongr
  have e2 : |γ| * (1 / Real.sqrt ε) * (G * (2 / Real.sqrt ε * d)) = 2 * |γ| * G * d / ε := by
    rw [← congrArg (2 * |γ| * G * d / ·) hee]
    ring
  have e3 : |γ| * (1 / Real.sqrt ε) * G * (2 / Real.sqrt ε * d) = 2 * |γ| * G * d / ε := by
    rw [← congrArg (2 * |γ| * G * d / ·) hee]
    ring
  calc _ ≤ |γ| * (d / ε) * G + |γ| * (d / ε) * G * 1 + (|γ| * (1 / Real.sqrt ε) * (G * (2 / Real.sqrt ε * d)) * 1
        + |γ| * (1 / Real.sqrt ε) * G * (2 / Real.sqrt ε * d)) := add_le_add (add_le_add h1 h2) (add_le_add h3 h4)
    _ = 6 * |γ| / ε * G * d := by
        rw [mul_one, mul_one, e2, e3]
        field_simp
        ring

end Vjp

section Step

/-! ### One backward step of the leave-one-out difference, pathwise -/

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {n : ℕ} {A Bd Bl R : ℝ}

lemma branchGrad_neg (W : Fin n → Fin n → ℝ) (x δ : Fin n → ℝ) :
    branchGrad dact ε γ c (fun a b => -W a b) x δ = fun j => -branchGrad dact ε γ c W x δ j := by
  funext j
  simp [branchGrad, Ops.linearT_apply, Finset.sum_neg_distrib]

lemma nrm_branchGrad_le (hc : 0 ≤ c) (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R) {W : Fin n → Fin n → ℝ}
    (hW : Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R) (x δ : Fin n → ℝ) :
    nrm (branchGrad dact ε γ c W x δ) ≤ c * Bd * R * nrm δ := by
  have h4 := nrm_linearT_le_R hW δ
  rw [abs_of_nonneg hR] at h4
  have hcB := mul_nonneg hc hb.hBd
  calc _ ≤ c * Bd * nrm (Ops.linearT (1 / Real.sqrt n) W δ) := by
        refine nrm_le_mul hcB _ _ fun i => ?_
        unfold branchGrad
        rw [abs_mul, abs_mul, abs_of_nonneg hc]
        have := hb.bdd (nz ε γ x i)
        gcongr
    _ ≤ c * Bd * (R * nrm δ) := by gcongr
    _ = _ := by ring

/-- The Hadamard term, crudely (pathwise, used only for integrability): ‖Δ ⊙ Wᵀδ/√n‖ ≤ 2 B_d R ‖δ‖. -/
lemma nrm_hadamard_le (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R) {W : Fin n → Fin n → ℝ}
    (hW : Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R) (x x' δ : Fin n → ℝ) :
    nrm (fun j => (dact (nz ε γ x j) - dact (nz ε γ x' j)) * Ops.linearT (1 / Real.sqrt n) W δ j)
      ≤ 2 * Bd * (R * nrm δ) := by
  have hl := nrm_linearT_le_R hW δ
  rw [abs_of_nonneg hR] at hl
  have hB : 0 ≤ 2 * Bd := by linarith [hb.hBd]
  refine (nrm_le_mul hB _ _ fun j => ?_).trans (mul_le_mul_of_nonneg_left hl hB)
  rw [abs_mul]
  refine mul_le_mul_of_nonneg_right ((abs_sub _ _).trans ?_) (abs_nonneg _)
  linarith [hb.bdd (nz ε γ x j), hb.bdd (nz ε γ x' j)]

/-- The increments of one backward step through a block W kept in both networks: stream points x, x', incoming
    signals δ, δ', and any third signal δ''. Every term is c·(a difference) except the Hadamard term
    c K ‖Δ ⊙ Wᵀδ''/√n‖. -/
theorem loo_incr (hε : 0 < ε) (hc : 0 ≤ c) (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R)
    {W : Fin n → Fin n → ℝ} (hW : Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (x x' δ δ' δ'' : Fin n → ℝ) :
    nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i
        - Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x' δ') x' i)
      ≤ c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * nrm (fun i => δ i - δ' i)
        + c * (2 * Bd * (2 * |γ| / Real.sqrt ε) * R) * nrm (fun i => δ' i - δ'' i)
        + c * (6 * |γ| / ε * (Bd * R * nrm δ') * nrm (fun i => x i - x' i))
        + c * (2 * |γ| / Real.sqrt ε) * nrm (fun j => (dact (nz ε γ x j) - dact (nz ε γ x' j))
            * Ops.linearT (1 / Real.sqrt n) W δ'' j) := by
  set K := 2 * |γ| / Real.sqrt ε with hK
  have hK0 : 0 ≤ K := by positivity
  set Δ : Fin n → ℝ := fun j => dact (nz ε γ x j) - dact (nz ε γ x' j)
  set g' := branchGrad dact ε γ c W x' δ'
  set g1 := branchGrad dact ε γ c W x (fun i => δ i - δ' i)
  set g3 : Fin n → ℝ := fun j => c * (Δ j * Ops.linearT (1 / Real.sqrt n) W δ'' j)
  set g4 : Fin n → ℝ := fun j => c * (Δ j * Ops.linearT (1 / Real.sqrt n) W (fun i => δ' i - δ'' i) j)
  have hsplit : branchGrad dact ε γ c W x δ = fun j => g1 j + (g3 j + (g4 j + g' j)) := by
    funext j
    simp only [g1, g3, g4, g', Δ, branchGrad, Ops.linearT_apply, sub_mul, Finset.sum_sub_distrib]
    ring
  have e : (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i
        - Ops.rmsnormGainVjp ε (fun _ => γ) g' x' i)
      = fun i => ((Ops.rmsnormGainVjp ε (fun _ => γ) g1 x i + Ops.rmsnormGainVjp ε (fun _ => γ) g3 x i)
          + Ops.rmsnormGainVjp ε (fun _ => γ) g4 x i)
          + (Ops.rmsnormGainVjp ε (fun _ => γ) g' x i - Ops.rmsnormGainVjp ε (fun _ => γ) g' x' i) := by
    funext i
    rw [hsplit]
    simp only [vjp_add]
    ring
  have h1 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g1 x) ≤ K * (c * Bd * R * nrm (fun i => δ i - δ' i)) :=
    (nrm_vjp_le hε γ g1 x).trans (mul_le_mul_of_nonneg_left (nrm_branchGrad_le hc hb hR hW x _) hK0)
  have h3 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g3 x)
      ≤ K * (c * nrm (fun j => Δ j * Ops.linearT (1 / Real.sqrt n) W δ'' j)) := by
    refine (nrm_vjp_le hε γ g3 x).trans (le_of_eq ?_)
    rw [nrm_smul, abs_of_nonneg hc]
  have h4 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g4 x) ≤ K * (c * (2 * Bd * (R * nrm (fun i => δ' i - δ'' i)))) := by
    refine (nrm_vjp_le hε γ g4 x).trans (mul_le_mul_of_nonneg_left ?_ hK0)
    simp only [g4]
    rw [nrm_smul, abs_of_nonneg hc]
    exact mul_le_mul_of_nonneg_left (nrm_hadamard_le hb hR hW x x' _) hc
  have h5 : nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g' x i - Ops.rmsnormGainVjp ε (fun _ => γ) g' x' i)
      ≤ 6 * |γ| / ε * (c * Bd * R * nrm δ') * nrm (fun i => x i - x' i) :=
    (nrm_vjp_sub_le hε g' x x').trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
      (nrm_branchGrad_le hc hb hR hW x' δ') (by positivity)) (nrm_nonneg _))
  rw [e]
  calc _ ≤ nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g1 x)
        + nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g3 x) + nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g4 x)
        + nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g' x i - Ops.rmsnormGainVjp ε (fun _ => γ) g' x' i) := by
        refine (nrm_add_le _ _).trans (add_le_add ?_ le_rfl)
        refine (nrm_add_le _ _).trans (add_le_add ?_ le_rfl)
        exact nrm_add_le _ _
    _ ≤ K * (c * Bd * R * nrm (fun i => δ i - δ' i))
        + K * (c * nrm (fun j => Δ j * Ops.linearT (1 / Real.sqrt n) W δ'' j))
        + K * (c * (2 * Bd * (R * nrm (fun i => δ' i - δ'' i))))
        + 6 * |γ| / ε * (c * Bd * R * nrm δ') * nrm (fun i => x i - x' i) := by gcongr
    _ = _ := by ring

/-- One backward step through a block W kept in both networks (`loo_incr` plus the carried difference). -/
theorem loo_step (hε : 0 < ε) (hc : 0 ≤ c) (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R)
    {W : Fin n → Fin n → ℝ} (hW : Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (x x' δ δ' δ'' : Fin n → ℝ) :
    nrm (fun i => (δ i + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i)
        - (δ' i + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x' δ') x' i))
      ≤ (1 + c * (Bd * (2 * |γ| / Real.sqrt ε) * R)) * nrm (fun i => δ i - δ' i)
        + c * (2 * Bd * (2 * |γ| / Real.sqrt ε) * R) * nrm (fun i => δ' i - δ'' i)
        + c * (6 * |γ| / ε * (Bd * R * nrm δ') * nrm (fun i => x i - x' i))
        + c * (2 * |γ| / Real.sqrt ε) * nrm (fun j => (dact (nz ε γ x j) - dact (nz ε γ x' j))
            * Ops.linearT (1 / Real.sqrt n) W δ'' j) := by
  have e : (fun i => (δ i + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i)
        - (δ' i + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x' δ') x' i))
      = fun i => (δ i - δ' i) + (Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i
        - Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x' δ') x' i) := funext fun i => by ring
  rw [e]
  have := loo_incr (γ := γ) hε hc hb hR hW x x' δ δ' δ''
  linarith [nrm_add_le (fun i => δ i - δ' i) (fun i => Ops.rmsnormGainVjp ε (fun _ => γ)
    (branchGrad dact ε γ c W x δ) x i - Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x' δ') x' i)]

end Step

section L2

/-! ### Minkowski in L² for nonnegative scalars -/

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

lemma l2_add {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hfa : ∫ ω, f ω ^ 2 ∂μ ≤ a ^ 2) (hgb : ∫ ω, g ω ^ 2 ∂μ ≤ b ^ 2) :
    ∫ ω, (f ω + g ω) ^ 2 ∂μ ≤ (a + b) ^ 2 := by
  have hcs := integral_crossN_le (n := 1) (X := fun ω _ => f ω) (Y := fun ω _ => g ω) (fun _ => hf) (fun _ => hg)
    ha hb (by simpa [Programs.Stab.ms] using hfa) (by simpa [Programs.Stab.ms] using hgb)
  simp only [crossN, Finset.univ_unique, Finset.sum_singleton, Nat.cast_one, div_one] at hcs
  have e : ∀ ω, (f ω + g ω) ^ 2 = f ω ^ 2 + 2 * (f ω * g ω) + g ω ^ 2 := fun ω => by ring
  simp_rw [e]
  have i1 : Integrable (fun ω => f ω ^ 2 + 2 * (f ω * g ω)) μ :=
    hf.integrable_sq.add ((hf.integrable_mul hg).const_mul 2)
  have i2 : Integrable (fun ω => 2 * (f ω * g ω)) μ := (hf.integrable_mul hg).const_mul 2
  rw [integral_add i1 hg.integrable_sq, integral_add hf.integrable_sq i2, integral_const_mul]
  nlinarith

lemma l2_mono {f h : Ω → ℝ} (hf : MemLp f 2 μ) (h0 : ∀ ω, 0 ≤ h ω) (hle : ∀ ω, h ω ≤ f ω) :
    ∫ ω, h ω ^ 2 ∂μ ≤ ∫ ω, f ω ^ 2 ∂μ :=
  integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) hf.integrable_sq
    (ae_of_all _ fun ω => pow_le_pow_left₀ (h0 ω) (hle ω) 2)

lemma l2_smul {f : Ω → ℝ} {a B : ℝ} (hf : ∫ ω, f ω ^ 2 ∂μ ≤ B ^ 2) :
    ∫ ω, (a * f ω) ^ 2 ∂μ ≤ (a * B) ^ 2 := by
  simp_rw [mul_pow]
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left hf (sq_nonneg a)

lemma l2_const [IsProbabilityMeasure μ] (C : ℝ) : ∫ _ : Ω, C ^ 2 ∂μ ≤ C ^ 2 := by
  simp

/-- Minkowski in L² over a finite sum. -/
lemma l2_sum {ι : Type*} (s : Finset ι) {f : ι → Ω → ℝ} {a : ι → ℝ} (hf : ∀ i ∈ s, MemLp (f i) 2 μ)
    (ha : ∀ i ∈ s, 0 ≤ a i) (hfa : ∀ i ∈ s, ∫ ω, f i ω ^ 2 ∂μ ≤ a i ^ 2) :
    ∫ ω, (∑ i ∈ s, f i ω) ^ 2 ∂μ ≤ (∑ i ∈ s, a i) ^ 2 := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    have hs : ∀ j ∈ s, j ∈ insert i s := fun j hj => Finset.mem_insert_of_mem hj
    exact l2_add (hf i (Finset.mem_insert_self i s)) (memLp_finsetSum s fun j hj => hf j (hs j hj))
      (ha i (Finset.mem_insert_self i s)) (Finset.sum_nonneg fun j hj => ha j (hs j hj))
      (hfa i (Finset.mem_insert_self i s)) (ih (fun j hj => hf j (hs j hj)) (fun j hj => ha j (hs j hj))
        fun j hj => hfa j (hs j hj))

lemma integral_le_of_le [IsProbabilityMeasure μ] {f : Ω → ℝ} {C : ℝ} (h0 : ∀ ω, 0 ≤ f ω) (h : ∀ ω, f ω ≤ C) :
    ∫ ω, f ω ∂μ ≤ C :=
  (integral_mono_of_nonneg (ae_of_all _ h0) (integrable_const C) (ae_of_all _ h)).trans (by simp)

lemma measurable_nrm {n : ℕ} {x : Ω → Fin n → ℝ} (hx : ∀ i, Measurable fun ω => x ω i) :
    Measurable fun ω => nrm (x ω) := by
  unfold nrm Programs.Stab.ms
  exact ((Finset.measurable_sum _ fun i _ => (hx i).pow_const 2).div_const _).sqrt

lemma memLp_nrm [IsFiniteMeasure μ] {n : ℕ} {x : Ω → Fin n → ℝ} (hx : ∀ i, Measurable fun ω => x ω i) {B : ℝ}
    (hB : ∀ ω, nrm (x ω) ≤ B) : MemLp (fun ω => nrm (x ω)) 2 μ :=
  MemLp.of_bound (measurable_nrm hx).aestronglyMeasurable B (ae_of_all _ fun ω => by
    rw [Real.norm_eq_abs, abs_of_nonneg (nrm_nonneg _)]
    exact hB ω)

/-- Bounded measurable coordinates are in L² (`L2v`), at every width. -/
lemma L2v_of_nrm [IsFiniteMeasure μ] {n : ℕ} (hn : 0 < n) {x : Ω → Fin n → ℝ} (hx : ∀ i, Measurable fun ω => x ω i)
    {B : ℝ} (hB : ∀ ω, nrm (x ω) ≤ B) : L2v μ x := fun i =>
  MemLp.of_bound (hx i).aestronglyMeasurable (Real.sqrt (n * B ^ 2)) (ae_of_all _ fun ω => by
    rw [Real.norm_eq_abs]
    refine abs_le_of_ms hn ?_ i
    rw [← nrm_sq]
    exact pow_le_pow_left₀ (nrm_nonneg _) (hB ω) 2)

end L2

section Trunc

/-! ### Truncated blocks -/

variable {L n : ℕ} (R : ℝ)

/-- Block W kept where ‖W/√n‖ ≤ R, else 0. -/
def tblk (W : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ := by
  classical exact if Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R then W else fun _ _ => 0

/-- The truncated blocks of the family, those in S removed. -/
def tW (S : Finset ℕ) (Ws : Idx L n → ℝ) (k : ℕ) : Fin n → Fin n → ℝ :=
  if k ∈ S then fun _ _ => 0 else tblk R (wOf Ws k)

variable {R} {S : Finset ℕ}

lemma opNormLe_zero' (hR : 0 ≤ R) : Programs.Stab.OpNormLe (fun _ _ : Fin n => (0 : ℝ) / Real.sqrt n) R :=
  opNormLe_mono (by simpa using opNormLe_zero) le_rfl hR

lemma tW_opNormLe (hR : 0 ≤ R) (S : Finset ℕ) (Ws : Idx L n → ℝ) (k : ℕ) :
    Programs.Stab.OpNormLe (fun i j => tW R S Ws k i j / Real.sqrt n) R := by
  unfold tW tblk
  split_ifs with h1 h2
  · exact opNormLe_zero' hR
  · exact h2
  · exact opNormLe_zero' hR

lemma tW_mem {k : ℕ} (h : k ∈ S) (Ws : Idx L n → ℝ) : tW R S Ws k = fun _ _ => 0 := by simp [tW, h]

lemma tW_insert_ne {k m : ℕ} (h : k ≠ m) (Ws : Idx L n → ℝ) : tW R (insert m S) Ws k = tW R S Ws k := by
  simp [tW, Finset.mem_insert, h]

/-- The truncated block is the block or 0, entrywise. -/
lemma tW_sq_le {k : ℕ} (h : k ∉ S) (Ws : Idx L n → ℝ) {v : Fin n → ℝ} (j : Fin n) :
    Ops.linearT (1 / Real.sqrt n) (tW R S Ws k) v j ^ 2 ≤ Ops.linearT (1 / Real.sqrt n) (wOf Ws k) v j ^ 2 := by
  unfold tW tblk
  split_ifs
  · simp
  · simp only [Ops.linearT_apply, mul_zero, Finset.sum_const_zero, zero_mul]
    rw [zero_pow two_ne_zero]
    positivity

open Classical in
lemma tblk_apply (W : Fin n → Fin n → ℝ) (i j : Fin n) :
    tblk R W i j = if Programs.Stab.OpNormLe (fun a b => W a b / Real.sqrt n) R then W i j else 0 := by
  unfold tblk
  split_ifs <;> rfl

lemma isClosed_opNormLe : IsClosed {W : Fin n → Fin n → ℝ | Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R} := by
  simp only [Programs.Stab.OpNormLe, Set.ofPred_forall]
  exact isClosed_iInter fun v => isClosed_le (by fun_prop) continuous_const

lemma tW_meas (S : Finset ℕ) (k : ℕ) (i j : Fin n) : Measurable fun Ws : Idx L n → ℝ => tW R S Ws k i j := by
  unfold tW
  by_cases hk : k ∈ S
  · simp only [hk, ↓reduceIte]
    exact measurable_const
  · simp only [hk, ↓reduceIte, tblk_apply]
    have hw : Measurable fun Ws : Idx L n → ℝ => wOf Ws k :=
      measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun b => measurable_wOf k a b
    exact Measurable.ite (hw isClosed_opNormLe.measurableSet) (measurable_wOf k i j) measurable_const

/-- Blocks other than b do not see block b. -/
lemma tW_congr {Ws Ws' : Idx L n → ℝ} {b : ℕ} (h : ∀ p : Idx L n, (p.1 : ℕ) ≠ b → Ws p = Ws' p) {k : ℕ}
    (hk : k ≠ b) : tW R S Ws k = tW R S Ws' k := by
  unfold tW
  rw [wOf_congr k fun p hp => h p (by rw [hp]; exact hk)]

/-- With block b removed, nothing sees block b. -/
lemma tW_congr_mem {Ws Ws' : Idx L n → ℝ} {b : ℕ} (hb : b ∈ S) (h : ∀ p : Idx L n, (p.1 : ℕ) ≠ b → Ws p = Ws' p) :
    tW R S Ws = tW R S Ws' := funext fun k => by
  by_cases hk : k = b
  · rw [hk, tW_mem hb, tW_mem hb]
  · exact tW_congr h hk

/-! Block sign flips: σ_l negates block l, preserves the Gaussian law, negates the truncated block l and fixes every
truncated family with block l removed. -/

/-- Negate block l of the family. -/
def flipBlk (l : ℕ) (Ws : Idx L n → ℝ) : Idx L n → ℝ := fun p => if (p.1 : ℕ) = l then -Ws p else Ws p

lemma flipBlk_mp (l : ℕ) : MeasurePreserving (flipBlk (L := L) (n := n) l) (matsLaw L n) (matsLaw L n) := by
  refine measurePreserving_pi (ι := Idx L n) (f := fun (p : Idx L n) (x : ℝ) => if (p.1 : ℕ) = l then -x else x)
    (fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1) fun p => ?_
  by_cases h : (p.1 : ℕ) = l
  · simp only [h, ↓reduceIte]
    exact ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
  · simp only [h, ↓reduceIte]
    exact MeasurePreserving.id _

lemma flipBlk_off {l : ℕ} (Ws : Idx L n → ℝ) {p : Idx L n} (h : (p.1 : ℕ) ≠ l) : flipBlk l Ws p = Ws p := by
  simp [flipBlk, h]

lemma opNormLe_neg {n : ℕ} {M : Fin n → Fin n → ℝ} {C : ℝ} (h : Programs.Stab.OpNormLe M C) :
    Programs.Stab.OpNormLe (fun i j => -M i j) C := fun y => by
  simpa [neg_mul, Finset.sum_neg_distrib, neg_sq] using h y

lemma tblk_neg (W : Fin n → Fin n → ℝ) : tblk R (fun i j => -W i j) = fun i j => -tblk R W i j := by
  have h : Programs.Stab.OpNormLe (fun i j => -W i j / Real.sqrt n) R
      ↔ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R := by
    simp_rw [neg_div]
    exact ⟨fun h => by simpa using opNormLe_neg h, opNormLe_neg⟩
  funext i j
  rw [tblk_apply, tblk_apply, h]
  split_ifs <;> simp

lemma tblk_flip_self (l : ℕ) (Ws : Idx L n → ℝ) :
    tblk R (wOf (flipBlk l Ws) l) = fun i j => -tblk R (wOf Ws l) i j := by
  have e : wOf (flipBlk l Ws) l = fun i j => -wOf Ws l i j := by
    unfold wOf
    split_ifs
    · funext i j
      simp [flipBlk, Programs.blk]
    · funext i j
      simp
  rw [e, tblk_neg]

lemma tW_flip_self {l : ℕ} (h : l ∉ S) (Ws : Idx L n → ℝ) :
    tW R S (flipBlk l Ws) l = fun i j => -tW R S Ws l i j := by
  simp only [tW, h, ↓reduceIte, tblk_flip_self]

/-- Blocks past the depth are 0. -/
lemma tW_ge {k : ℕ} (hk : L ≤ k) (Ws : Idx L n → ℝ) : tW R S Ws k = fun _ _ => 0 := by
  funext i j
  have e : wOf Ws k = fun _ _ => 0 := by simp [wOf, Nat.not_lt.2 hk]
  unfold tW
  split_ifs
  · rfl
  · rw [tblk_apply, e]
    simp

/-- On the operator-norm event the truncated family is the family. -/
lemma tW_empty_eq {Ws : Idx L n → ℝ} (h : ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R) :
    tW R ∅ Ws = wOf Ws := by
  funext k i j
  simp [tW, tblk_apply, h k]

lemma tW_flip_ne {l k : ℕ} (h : k ≠ l) (Ws : Idx L n → ℝ) : tW R S (flipBlk l Ws) k = tW R S Ws k :=
  tW_congr (fun _ hp => flipBlk_off Ws hp) h

lemma tW_flip_mem {l : ℕ} (h : l ∈ S) (Ws : Idx L n → ℝ) : tW R S (flipBlk l Ws) = tW R S Ws :=
  tW_congr_mem h fun _ hp => flipBlk_off Ws hp

end Trunc

section NetMeas

/-! ### The network: what it reads, measurability -/

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ}

/-- x_m reads only the blocks before m. -/
lemma netX_congr {W W' : ℕ → Fin n → Fin n → ℝ} (u : Fin n → ℝ) :
    ∀ m, (∀ k < m, W k = W' k) → netX act ε γ c W u m = netX act ε γ c W' u m
  | 0, _ => rfl
  | m + 1, h => by
    show blockMap act ε γ c (W m) (netX act ε γ c W u m) = blockMap act ε γ c (W' m) (netX act ε γ c W' u m)
    rw [h m (Nat.lt_succ_self m), netX_congr u m fun k hk => h k (Nat.lt_succ_of_lt hk)]

variable {α : Type*} [MeasurableSpace α] {W : α → ℕ → Fin n → Fin n → ℝ}

lemma netX_meas_of (hact : Measurable act) (hW : ∀ k i j, Measurable fun a => W a k i j) {u : α → Fin n → ℝ}
    (hu : ∀ i, Measurable fun a => u a i) : ∀ m i, Measurable fun a => netX act ε γ c (W a) (u a) m i := by
  intro m
  induction m with
  | zero => exact hu
  | succ m ih =>
    intro i
    simp only [netX_succ_apply, Ops.linear_apply]
    refine (ih i).add (measurable_const.mul ((Finset.measurable_sum _ fun j _ => ?_).mul_const _))
    exact (hW m i j).mul (hact.comp (measurable_nz ih j))

/-- One backward increment, the norm backward at x of the branch gradient of a block, is measurable in its inputs. -/
lemma vjp_branch_meas (hdact : Measurable dact) {M : α → Fin n → Fin n → ℝ} {x δ : α → Fin n → ℝ}
    (hM : ∀ i j, Measurable fun a => M a i j) (hx : ∀ i, Measurable fun a => x a i)
    (hδ : ∀ i, Measurable fun a => δ a i) (i : Fin n) :
    Measurable fun a => Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (M a) (x a) (δ a)) (x a) i := by
  have hg : ∀ j, Measurable fun a => branchGrad dact ε γ c (M a) (x a) (δ a) j := fun j => by
    simp only [branchGrad, Ops.linearT_apply]
    exact (measurable_const.mul (hdact.comp (measurable_nz hx j))).mul
      ((Finset.measurable_sum _ fun i _ => (hδ i).mul (hM i j)).mul_const _)
  simp only [vjp_apply]
  exact ((measurable_const.div (measurable_rr hx)).mul (hg i)).add
    (((measurable_const.mul ((Finset.measurable_sum _ fun j _ => (hg j).mul (hx j)).div_const _)).div
      ((measurable_rr hx).pow_const 3)).neg.mul (hx i))

lemma netDk_meas_of (hact : Measurable act) (hdact : Measurable dact) (hdl : Measurable dl)
    (hW : ∀ k i j, Measurable fun a => W a k i j) {u v : α → Fin n → ℝ} (hu : ∀ i, Measurable fun a => u a i)
    (hv : ∀ i, Measurable fun a => v a i) :
    ∀ k i, Measurable fun a => netDk act dact dl ε γ c L (W a) (u a) (v a) k i := by
  have hx := netX_meas_of (ε := ε) (γ := γ) (c := c) hact hW hu
  intro k
  induction k with
  | zero =>
    intro i
    show Measurable fun a => dl (netOut act ε γ c L (W a) (u a) (v a)) * v a i
    simp only [netOut_eq]
    exact (hdl.comp ((Finset.measurable_sum _ fun j _ => (hv j).mul (hx L j)).div_const _)).mul (hv i)
  | succ k ih =>
    intro i
    exact (ih i).add (vjp_branch_meas hdact (hW (L - (k + 1))) (hx (L - (k + 1))) ih i)

end NetMeas

section Pathwise

/-! ### The leave-one-out difference on the truncated weights, pathwise -/

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ} {A Bd Bl R : ℝ}

/-- δ_k with the blocks in S removed minus δ_k with the blocks in S ∪ {m} removed. -/
def looD (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (R : ℝ) {n : ℕ} (u v : Fin n → ℝ) (S : Finset ℕ) (m k : ℕ)
    (Ws : Idx L n → ℝ) : Fin n → ℝ :=
  fun i => netDk act dact dl ε γ c L (tW R S Ws) u v k i - netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k i

lemma netDk_succ_apply (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (k : ℕ) (i : Fin n) :
    netDk act dact dl ε γ c L W u v (k + 1) i = netDk act dact dl ε γ c L W u v k i
      + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1))) (netX act ε γ c W u (L - (k + 1)))
        (netDk act dact dl ε γ c L W u v k)) (netX act ε γ c W u (L - (k + 1))) i := rfl

lemma branchGrad_zero (x δ : Fin n → ℝ) : branchGrad dact ε γ c (fun _ _ => 0) x δ = fun _ => 0 := by
  funext j
  simp [branchGrad]

variable (u v : Fin n → ℝ) {S : Finset ℕ} {m k : ℕ} (Ws : Idx L n → ℝ)

/-- A block removed in both networks: the difference is carried over unchanged. -/
lemma looD_succ_mem (hb : L - (k + 1) ∈ S) :
    looD act dact dl ε γ c L R u v S m (k + 1) Ws = looD act dact dl ε γ c L R u v S m k Ws := by
  funext i
  simp only [looD, netDk_succ_apply, tW_mem hb, tW_mem (mem_insert_of_mem hb), branchGrad_zero, vjp_zero, add_zero]

/-- The jump at block m (kept in the first network only): one O(c) term. -/
lemma nrm_looD_succ_self (hε : 0 < ε) (hc : 0 ≤ c) (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R)
    (hk : L - (k + 1) = m) {Db : ℝ} (hDb : nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db) :
    nrm (looD act dact dl ε γ c L R u v S m (k + 1) Ws)
      ≤ nrm (looD act dact dl ε γ c L R u v S m k Ws) + c * (Bd * (2 * |γ| / Real.sqrt ε) * R * Db) := by
  have e : looD act dact dl ε γ c L R u v S m (k + 1) Ws = fun i => looD act dact dl ε γ c L R u v S m k Ws i
      + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (tW R S Ws (L - (k + 1)))
        (netX act ε γ c (tW R S Ws) u (L - (k + 1))) (netDk act dact dl ε γ c L (tW R S Ws) u v k))
        (netX act ε γ c (tW R S Ws) u (L - (k + 1))) i := by
    funext i
    simp only [looD, netDk_succ_apply]
    rw [hk, tW_mem (mem_insert_self m S), branchGrad_zero, vjp_zero]
    ring
  rw [e]
  refine (nrm_add_le _ _).trans (add_le_add le_rfl ((nrm_vjp_le hε γ _ _).trans ?_))
  have h := nrm_branchGrad_le (ε := ε) (γ := γ) hc hb hR (tW_opNormLe hR S Ws (L - (k + 1)))
    (netX act ε γ c (tW R S Ws) u (L - (k + 1))) (netDk act dact dl ε γ c L (tW R S Ws) u v k)
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
  calc _ ≤ 2 * |γ| / Real.sqrt ε * (c * Bd * R * Db) := by
        refine mul_le_mul_of_nonneg_left (h.trans ?_) hK
        exact mul_le_mul_of_nonneg_left hDb (mul_nonneg (mul_nonneg hc hb.hBd) hR)
    _ = _ := by ring

/-- A block kept in both networks (`loo_step` on the truncated weights): the Hadamard term reads δ'' = δ_k with block
    b = L − (k + 1) removed as well, and δ' − δ'' is the leave-one-out difference of block b. -/
lemma nrm_looD_succ (hε : 0 < ε) (hc : 0 ≤ c) (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R)
    (hbm : L - (k + 1) ≠ m) {Db Kx : ℝ}
    (hDb : nrm (netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k) ≤ Db)
    (hX : nrm (fun i => netX act ε γ c (tW R S Ws) u (L - (k + 1)) i
      - netX act ε γ c (tW R (insert m S) Ws) u (L - (k + 1)) i) ≤ c * Kx) :
    nrm (looD act dact dl ε γ c L R u v S m (k + 1) Ws)
      ≤ (1 + c * (Bd * (2 * |γ| / Real.sqrt ε) * R)) * nrm (looD act dact dl ε γ c L R u v S m k Ws)
        + c * (2 * Bd * (2 * |γ| / Real.sqrt ε) * R)
          * nrm (looD act dact dl ε γ c L R u v (insert m S) (L - (k + 1)) k Ws)
        + c * (c * (6 * |γ| / ε * (Bd * R * Db) * Kx))
        + c * (2 * |γ| / Real.sqrt ε) * nrm (fun j =>
            (dact (nz ε γ (netX act ε γ c (tW R S Ws) u (L - (k + 1))) j)
              - dact (nz ε γ (netX act ε γ c (tW R (insert m S) Ws) u (L - (k + 1))) j))
            * Ops.linearT (1 / Real.sqrt n) (tW R S Ws (L - (k + 1)))
              (netDk act dact dl ε γ c L (tW R (insert (L - (k + 1)) (insert m S)) Ws) u v k) j) := by
  have e : looD act dact dl ε γ c L R u v S m (k + 1) Ws = fun i =>
      (netDk act dact dl ε γ c L (tW R S Ws) u v k i + Ops.rmsnormGainVjp ε (fun _ => γ)
        (branchGrad dact ε γ c (tW R S Ws (L - (k + 1))) (netX act ε γ c (tW R S Ws) u (L - (k + 1)))
          (netDk act dact dl ε γ c L (tW R S Ws) u v k)) (netX act ε γ c (tW R S Ws) u (L - (k + 1))) i)
      - (netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k i + Ops.rmsnormGainVjp ε (fun _ => γ)
        (branchGrad dact ε γ c (tW R S Ws (L - (k + 1))) (netX act ε γ c (tW R (insert m S) Ws) u (L - (k + 1)))
          (netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k))
          (netX act ε γ c (tW R (insert m S) Ws) u (L - (k + 1))) i) := by
    funext i
    simp only [looD, netDk_succ_apply]
    rw [tW_insert_ne hbm]
  rw [e]
  refine (loo_step hε hc hb hR (tW_opNormLe hR S Ws (L - (k + 1))) _ _ _ _
    (netDk act dact dl ε γ c L (tW R (insert (L - (k + 1)) (insert m S)) Ws) u v k)).trans ?_
  have hJ : 0 ≤ 6 * |γ| / ε * (Bd * R) := by have := hb.hBd; positivity
  have h3 : 6 * |γ| / ε * (Bd * R * nrm (netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k))
      * nrm (fun i => netX act ε γ c (tW R S Ws) u (L - (k + 1)) i
        - netX act ε γ c (tW R (insert m S) Ws) u (L - (k + 1)) i) ≤ c * (6 * |γ| / ε * (Bd * R * Db) * Kx) := by
    have := mul_le_mul (mul_le_mul_of_nonneg_left hDb hJ) hX (nrm_nonneg _)
      (mul_nonneg hJ ((nrm_nonneg _).trans hDb))
    calc _ = 6 * |γ| / ε * (Bd * R) * nrm (netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k)
          * nrm (fun i => netX act ε γ c (tW R S Ws) u (L - (k + 1)) i
            - netX act ε γ c (tW R (insert m S) Ws) u (L - (k + 1)) i) := by ring
      _ ≤ _ := this
      _ = _ := by ring
  exact add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left h3 hc)) le_rfl

end Pathwise

section Hadamard

/-! ### The Hadamard term in L² -/

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ} {A Bd Bl Bd2 R : ℝ}

/-- The Hadamard term of `nrm_looD_succ` is O(c) in L², every n: (act'(nz x_b) − act'(nz x'_b)) depends on the blocks
    before b, δ'' (block b removed) on the blocks other than b, so `hadamard_transpose` gives E[ms Δ · ms δ'']. -/
theorem hadamard_loo (hε : 0 < ε) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|) (hBd2 : 0 ≤ Bd2)
    (hm : Measurable act) (hdm : Measurable dact) (hlm : Measurable dl) (hn : 0 < n)
    (u v : Fin n → ℝ) {S : Finset ℕ} {m b k : ℕ} (hbL : b < L) (hbS : b ∉ S) {Db Kx : ℝ}
    (hDb : ∀ Ws : Idx L n → ℝ, nrm (netDk act dact dl ε γ c L (tW R (insert b (insert m S)) Ws) u v k) ≤ Db)
    (hX : ∀ Ws : Idx L n → ℝ, nrm (fun i => netX act ε γ c (tW R S Ws) u b i - netX act ε γ c (tW R (insert m S) Ws) u b i)
      ≤ c * Kx) :
    ∫ Ws, nrm (fun j => (dact (nz ε γ (netX act ε γ c (tW R S Ws) u b) j)
        - dact (nz ε γ (netX act ε γ c (tW R (insert m S) Ws) u b) j))
        * Ops.linearT (1 / Real.sqrt n) (tW R S Ws b)
          (netDk act dact dl ε γ c L (tW R (insert b (insert m S)) Ws) u v k) j) ^ 2 ∂matsLaw L n
      ≤ (c * (Bd2 * (2 * |γ| / Real.sqrt ε) * Kx) * Db) ^ 2 := by
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set Δ : (Idx L n → ℝ) → Fin n → ℝ := fun Ws j => dact (nz ε γ (netX act ε γ c (tW R S Ws) u b) j)
    - dact (nz ε γ (netX act ε γ c (tW R (insert m S) Ws) u b) j)
  set w : (Idx L n → ℝ) → Fin n → ℝ := fun Ws => netDk act dact dl ε γ c L (tW R (insert b (insert m S)) Ws) u v k
  have hΔm : ∀ j, Measurable fun Ws => Δ Ws j := fun j =>
    (hdm.comp (measurable_nz (netX_meas_of hm (fun k i j => tW_meas S k i j) (u := fun _ => u)
      (fun _ => measurable_const) b) j)).sub (hdm.comp (measurable_nz (netX_meas_of hm
        (fun k i j => tW_meas (insert m S) k i j) (u := fun _ => u) (fun _ => measurable_const) b) j))
  have hwm : ∀ j, Measurable fun Ws => w Ws j :=
    netDk_meas_of hm hdm hlm (fun k i j => tW_meas (insert b (insert m S)) k i j) (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const) k
  have hΔd : ∀ j, Det {p : Idx L n | (p.1 : ℕ) ≠ b} fun Ws => Δ Ws j := fun j Ws Ws' h => by
    have h' : ∀ p : Idx L n, (p.1 : ℕ) ≠ b → Ws p = Ws' p := h
    simp only [Δ, netX_congr u b fun k hk => tW_congr (S := S) h' (Nat.ne_of_lt hk),
      netX_congr u b fun k hk => tW_congr (S := insert m S) h' (Nat.ne_of_lt hk)]
  have hwd : ∀ j, Det {p : Idx L n | (p.1 : ℕ) ≠ b} fun Ws => w Ws j := fun j Ws Ws' h => by
    simp only [w, tW_congr_mem (mem_insert_self b (insert m S)) h]
  have hΔb : ∀ Ws, Programs.Stab.ms (Δ Ws) ≤ (c * (Bd2 * K * Kx)) ^ 2 := fun Ws => by
    rw [← nrm_sq]
    refine pow_le_pow_left₀ (nrm_nonneg _) ?_ 2
    calc nrm (Δ Ws) ≤ Bd2 * nrm (fun j => nz ε γ (netX act ε γ c (tW R S Ws) u b) j
          - nz ε γ (netX act ε γ c (tW R (insert m S) Ws) u b) j) := nrm_le_mul hBd2 _ _ fun j => hd2 _ _
      _ ≤ Bd2 * (K * (c * Kx)) := mul_le_mul_of_nonneg_left ((nrm_nz_sub_le hε γ _ _).trans
          (mul_le_mul_of_nonneg_left (hX Ws) hK)) hBd2
      _ = c * (Bd2 * K * Kx) := by ring
  have hwb : ∀ Ws, Programs.Stab.ms (w Ws) ≤ Db ^ 2 := fun Ws => by
    rw [← nrm_sq]
    exact pow_le_pow_left₀ (nrm_nonneg _) (hDb Ws) 2
  have hrow := hadamard_row hn hbL hΔd hwd hΔm hwm hΔb hwb
  have hint : Integrable (fun Ws => Programs.Stab.ms
      (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws b) (w Ws) j)) (matsLaw L n) :=
    (integrable_finsetSum _ fun j _ => (hrow j).1.integrable_sq).div_const _
  simp_rw [nrm_sq]
  calc _ ≤ ∫ Ws, Programs.Stab.ms (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws b) (w Ws) j)
        ∂matsLaw L n := by
        refine integral_mono_of_nonneg (ae_of_all _ fun _ => ms_nonneg' _) hint (ae_of_all _ fun Ws => ?_)
        unfold Programs.Stab.ms
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => ?_) (Nat.cast_nonneg _)
        rw [mul_pow, mul_pow]
        exact mul_le_mul_of_nonneg_left (tW_sq_le hbS Ws j) (sq_nonneg _)
    _ = ∫ Ws, Programs.Stab.ms (Δ Ws) * Programs.Stab.ms (w Ws) ∂matsLaw L n :=
        hadamard_transpose hn hbL hΔd hwd hΔm hwm hΔb hwb
    _ ≤ ∫ _ : Idx L n → ℝ, (c * (Bd2 * K * Kx)) ^ 2 * Db ^ 2 ∂matsLaw L n :=
        integral_mono_of_nonneg (ae_of_all _ fun _ => mul_nonneg (ms_nonneg' _) (ms_nonneg' _))
          (integrable_const _) (ae_of_all _ fun Ws => mul_le_mul (hΔb Ws) (hwb Ws) (ms_nonneg' _) (sq_nonneg _))
    _ = _ := by
        simp only [integral_const, probReal_univ, one_smul]
        ring

end Hadamard

section Core

/-! ### The second-moment recursion backwards in depth -/

/-- The bound of the recursion after k backward steps: ρ^k (a + k b). -/
def bnd (ρ a b : ℝ) (k : ℕ) : ℝ := ρ ^ k * (a + k * b)

section Bnd

variable {ρ a b : ℝ}

lemma bnd_nonneg (hρ : 1 ≤ ρ) (ha : 0 ≤ a) (hb : 0 ≤ b) (k : ℕ) : 0 ≤ bnd ρ a b k := by
  have : 0 ≤ ρ := by linarith
  unfold bnd
  positivity

/-- One step of the recursion, with a jump d (d = 0 off the removed block). -/
lemma bnd_step (hρ : 1 ≤ ρ) (hb : 0 ≤ b) {d : ℝ} (hd : 0 ≤ d) (k : ℕ) :
    ρ * bnd ρ a b k + b + d ≤ bnd ρ (a + d) b (k + 1) := by
  have h1 : 1 ≤ ρ ^ (k + 1) := one_le_pow₀ hρ
  unfold bnd
  push_cast
  rw [pow_succ] at h1 ⊢
  nlinarith [mul_le_mul_of_nonneg_right h1 (add_nonneg hb hd)]

lemma bnd_le_succ (hρ : 1 ≤ ρ) (ha : 0 ≤ a) (hb : 0 ≤ b) (k : ℕ) : bnd ρ a b k ≤ bnd ρ a b (k + 1) := by
  have h := bnd_step (a := a) hρ hb le_rfl k
  rw [add_zero, add_zero] at h
  nlinarith [bnd_nonneg hρ ha hb k]

lemma bnd_mono {a' : ℝ} (hρ : 1 ≤ ρ) (haa : a ≤ a') (k : ℕ) : bnd ρ a b k ≤ bnd ρ a' b k := by
  unfold bnd
  have : 0 ≤ ρ ^ k := pow_nonneg (by linarith) k
  gcongr

lemma bnd_le_exp (hρ : 1 ≤ ρ) (ha : 0 ≤ a) (hb : 0 ≤ b) {k L : ℕ} (hk : k ≤ L) :
    bnd ρ a b k ≤ Real.exp (L * (ρ - 1)) * (a + L * b) := by
  unfold bnd
  have h1 : ρ ^ k ≤ ρ ^ L := pow_le_pow_right₀ hρ hk
  have h2 : ρ ^ L ≤ Real.exp (L * (ρ - 1)) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (ρ - 1)]) L
  have h3 : a + k * b ≤ a + L * b := by gcongr
  calc ρ ^ k * (a + k * b) ≤ ρ ^ L * (a + L * b) := by
        have : 0 ≤ a + k * b := by positivity
        gcongr
    _ ≤ _ := by gcongr

end Bnd

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ} {A Bd Bl Bd2 R : ℝ}

/-- **The recursion.** Given pathwise bounds on the truncated networks (signals ≤ D̄, forward leave-one-out ≤ c Kx,
    output leave-one-out ≤ c C₀), the backward leave-one-out difference after k steps has L² norm at most
    ρ^k (c C₀ + c C₄ + k c² C₃), and ρ^k (c C₀ + k c² C₃) before block m is reached (k < L − m). Per step:
    ρ = 1 + 3c B_d K R; c² C₃ from the stream-point sensitivity (`nrm_vjp_sub_le`) and the Hadamard term
    (`hadamard_loo`); c C₄ once, at block m. -/
theorem loo_core (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hBd2 : 0 ≤ Bd2) (hm : Measurable act) (hdm : Measurable dact) (hlm : Measurable dl) (hn : 0 < n) (hc : 0 ≤ c)
    (hR : 0 ≤ R) (u v : Fin n → ℝ) {Db Kx C0 : ℝ} (hDb0 : 0 ≤ Db) (hKx0 : 0 ≤ Kx) (hC00 : 0 ≤ C0)
    (hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db)
    (hX : ∀ (S : Finset ℕ) (m : ℕ) (Ws : Idx L n → ℝ), ∀ l ≤ L,
      nrm (fun i => netX act ε γ c (tW R S Ws) u l i - netX act ε γ c (tW R (insert m S) Ws) u l i) ≤ c * Kx)
    (h0 : ∀ (S : Finset ℕ) (m : ℕ) (Ws : Idx L n → ℝ), nrm (looD act dact dl ε γ c L R u v S m 0 Ws) ≤ c * C0) :
    ∀ k ≤ L, ∀ (S : Finset ℕ) (m : ℕ), m ∉ S →
      ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m k Ws) ^ 2 ∂matsLaw L n
          ≤ bnd (1 + c * (3 * (Bd * (2 * |γ| / Real.sqrt ε) * R)))
            (c * C0 + c * (Bd * (2 * |γ| / Real.sqrt ε) * R * Db))
            (c ^ 2 * (6 * |γ| / ε * (Bd * R * Db) * Kx
              + 2 * |γ| / Real.sqrt ε * (Bd2 * (2 * |γ| / Real.sqrt ε) * Kx * Db))) k ^ 2 ∧
        (m < L - k → ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m k Ws) ^ 2 ∂matsLaw L n
          ≤ bnd (1 + c * (3 * (Bd * (2 * |γ| / Real.sqrt ε) * R))) (c * C0)
            (c ^ 2 * (6 * |γ| / ε * (Bd * R * Db) * Kx
              + 2 * |γ| / Real.sqrt ε * (Bd2 * (2 * |γ| / Real.sqrt ε) * Kx * Db))) k ^ 2) := by
  set K := 2 * |γ| / Real.sqrt ε
  set ρ := 1 + c * (3 * (Bd * K * R))
  set C3 := 6 * |γ| / ε * (Bd * R * Db) * Kx + K * (Bd2 * K * Kx * Db)
  set C4 := Bd * K * R * Db
  have hBd := hb.hBd
  have hK : 0 ≤ K := by positivity
  have hρ : 1 ≤ ρ := by have : 0 ≤ c * (3 * (Bd * K * R)) := by positivity
                        linarith
  have hC3 : 0 ≤ C3 := by positivity
  have hC4 : 0 ≤ C4 := by positivity
  have ha0 : 0 ≤ c * C0 := mul_nonneg hc hC00
  have hb0 : 0 ≤ c ^ 2 * C3 := by positivity
  have hd0 : 0 ≤ c * C4 := mul_nonneg hc hC4
  have hDm : ∀ (S : Finset ℕ) k i, Measurable fun Ws : Idx L n → ℝ =>
      netDk act dact dl ε γ c L (tW R S Ws) u v k i :=
    fun S => netDk_meas_of hm hdm hlm (fun k i j => tW_meas S k i j) (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  have hem : ∀ (S : Finset ℕ) m k, k ≤ L →
      MemLp (fun Ws => nrm (looD act dact dl ε γ c L R u v S m k Ws)) 2 (matsLaw L n) := fun S m k hk =>
    memLp_nrm (fun i => (hDm S k i).sub (hDm (insert m S) k i)) (B := Db + Db) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (hDb S Ws k hk) (hDb _ Ws k hk))
  intro k
  induction k with
  | zero =>
    intro _ S m _
    have h : ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m 0 Ws) ^ 2 ∂matsLaw L n ≤ (c * C0) ^ 2 :=
      (l2_mono (f := fun _ => c * C0) (memLp_const _) (fun _ => nrm_nonneg _) (h0 S m)).trans (l2_const _)
    have e : ∀ a', bnd ρ a' (c ^ 2 * C3) 0 = a' := fun a' => by simp [bnd]
    refine ⟨h.trans ?_, fun _ => h.trans (by rw [e])⟩
    rw [e]
    exact pow_le_pow_left₀ ha0 (by linarith) 2
  | succ k ih =>
    intro hk S m hmS
    have hkL : k ≤ L := by omega
    set b := L - (k + 1) with hbdef
    have hbL : b < L := by omega
    have hbk : b < L - k := by omega
    by_cases hbS : b ∈ S
    · have e : ∀ Ws, looD act dact dl ε γ c L R u v S m (k + 1) Ws = looD act dact dl ε γ c L R u v S m k Ws :=
        fun Ws => looD_succ_mem u v Ws hbS
      simp only [e]
      obtain ⟨h1, h2⟩ := ih hkL S m hmS
      exact ⟨h1.trans (pow_le_pow_left₀ (bnd_nonneg hρ (add_nonneg ha0 hd0) hb0 k)
        (bnd_le_succ hρ (add_nonneg ha0 hd0) hb0 k) 2), fun hpre => (h2 (by omega)).trans
        (pow_le_pow_left₀ (bnd_nonneg hρ ha0 hb0 k) (bnd_le_succ hρ ha0 hb0 k) 2)⟩
    by_cases hbm : b = m
    · have h2 := (ih hkL S m hmS).2 (hbm ▸ hbk)
      have hpw : ∀ Ws, nrm (looD act dact dl ε γ c L R u v S m (k + 1) Ws)
          ≤ nrm (looD act dact dl ε γ c L R u v S m k Ws) + c * C4 := fun Ws =>
        nrm_looD_succ_self u v Ws hε hc hb hR hbm (hDb S Ws k hkL)
      have hL2 := (l2_mono ((hem S m k hkL).add (memLp_const (c * C4))) (fun _ => nrm_nonneg _) hpw).trans
        (l2_add (hem S m k hkL) (memLp_const _) (bnd_nonneg hρ ha0 hb0 k) hd0 h2 (l2_const _))
      refine ⟨hL2.trans (pow_le_pow_left₀ (add_nonneg (bnd_nonneg hρ ha0 hb0 k) hd0) ?_ 2), fun h => by omega⟩
      have := bnd_step (a := c * C0) hρ hb0 hd0 k
      nlinarith [bnd_nonneg hρ ha0 hb0 k]
    -- block b is kept in both networks
    have hbS' : b ∉ insert m S := by simp [Finset.mem_insert, hbm, hbS]
    have hr := (ih hkL (insert m S) b hbS').2 hbk
    have hH := hadamard_loo (γ := γ) (c := c) (R := R) hε hd2 hBd2 hm hdm hlm hn u v (m := m) (k := k) hbL hbS
      (fun Ws => hDb _ Ws k hkL) (fun Ws => hX S m Ws b hbL.le)
    set H : (Idx L n → ℝ) → Fin n → ℝ := fun Ws j => (dact (nz ε γ (netX act ε γ c (tW R S Ws) u b) j)
        - dact (nz ε γ (netX act ε γ c (tW R (insert m S) Ws) u b) j))
        * Ops.linearT (1 / Real.sqrt n) (tW R S Ws b)
          (netDk act dact dl ε γ c L (tW R (insert b (insert m S)) Ws) u v k) j with hHdef
    have hHm : MemLp (fun Ws => nrm (H Ws)) 2 (matsLaw L n) := by
      refine memLp_nrm (fun j => ?_) (B := 2 * Bd * (R * Db)) fun Ws =>
        (nrm_hadamard_le hb hR (tW_opNormLe hR S Ws b) _ _ _).trans
          (by gcongr; exact hDb _ Ws k hkL)
      have hx := fun T => netX_meas_of (ε := ε) (γ := γ) (c := c) hm
        (fun k i j => tW_meas (L := L) (R := R) T k i j) (u := fun _ => u) (fun _ => measurable_const) b
      simp only [hHdef, Ops.linearT_apply]
      exact ((hdm.comp (measurable_nz (hx S) j)).sub (hdm.comp (measurable_nz (hx (insert m S)) j))).mul
        ((Finset.measurable_sum _ fun i _ => (hDm _ k i).mul (tW_meas S b i j)).mul_const _)
    have hpw : ∀ Ws, nrm (looD act dact dl ε γ c L R u v S m (k + 1) Ws)
        ≤ (1 + c * (Bd * K * R)) * nrm (looD act dact dl ε γ c L R u v S m k Ws)
          + c * (2 * Bd * K * R) * nrm (looD act dact dl ε γ c L R u v (insert m S) b k Ws)
          + c * (c * (6 * |γ| / ε * (Bd * R * Db) * Kx)) + c * K * nrm (H Ws) := fun Ws =>
      nrm_looD_succ u v Ws hε hc hb hR hbm (hDb _ Ws k hkL) (hX S m Ws b hbL.le)
    have key : ∀ B : ℝ, 0 ≤ B → bnd ρ (c * C0) (c ^ 2 * C3) k ≤ B →
        ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m k Ws) ^ 2 ∂matsLaw L n ≤ B ^ 2 →
        ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m (k + 1) Ws) ^ 2 ∂matsLaw L n
          ≤ (ρ * B + c ^ 2 * C3) ^ 2 := by
      intro B hB0 hPB hB
      set P := bnd ρ (c * C0) (c ^ 2 * C3) k
      have hP0 : 0 ≤ P := bnd_nonneg hρ ha0 hb0 k
      have m1 := (hem S m k hkL).const_mul (1 + c * (Bd * K * R))
      have m2 := (hem (insert m S) b k hkL).const_mul (c * (2 * Bd * K * R))
      have m3 := memLp_const (μ := matsLaw L n) (p := 2) (c * (c * (6 * |γ| / ε * (Bd * R * Db) * Kx)))
      have m4 := hHm.const_mul (c * K)
      have s1 := l2_add m1 m2 (by positivity) (by positivity) (l2_smul hB) (l2_smul hr)
      have s2 := l2_add (m1.add m2) m3 (by positivity) (by positivity) s1 (l2_const _)
      have s3 := l2_add ((m1.add m2).add m3) m4 (by positivity) (by positivity) s2 (l2_smul hH)
      refine (l2_mono (((m1.add m2).add m3).add m4) (fun _ => nrm_nonneg _) hpw).trans (s3.trans ?_)
      refine pow_le_pow_left₀ (by positivity) ?_ 2
      have h1 : c * (2 * Bd * K * R) * P ≤ c * (2 * Bd * K * R) * B :=
        mul_le_mul_of_nonneg_left hPB (by positivity)
      have e : ρ * B + c ^ 2 * C3 = (1 + c * (Bd * K * R)) * B + c * (2 * Bd * K * R) * B
          + c * (c * (6 * |γ| / ε * (Bd * R * Db) * Kx)) + c * K * (c * (Bd2 * K * Kx) * Db) := by
        simp only [ρ, C3]
        ring
      rw [e]
      linarith
    obtain ⟨h1, h2⟩ := ih hkL S m hmS
    have hPQ := bnd_mono (a := c * C0) (b := c ^ 2 * C3) hρ (le_add_of_nonneg_right hd0) k
    refine ⟨(key _ (bnd_nonneg hρ (add_nonneg ha0 hd0) hb0 k) hPQ h1).trans (pow_le_pow_left₀ (by
      have := bnd_nonneg hρ (add_nonneg ha0 hd0) hb0 k
      positivity) ?_ 2), fun hpre => (key _ (bnd_nonneg hρ ha0 hb0 k) le_rfl (h2 (by omega))).trans
        (pow_le_pow_left₀ (by have := bnd_nonneg hρ ha0 hb0 k; positivity) ?_ 2)⟩
    · simpa using bnd_step (a := c * C0 + c * C4) hρ hb0 le_rfl k
    · simpa using bnd_step (a := c * C0) hρ hb0 le_rfl k

end Core

section Main

/-! ### The pathwise inputs on the truncated weights, and the theorem -/

lemma lip_nonneg {f : ℝ → ℝ} {B : ℝ} (h : ∀ x y, |f x - f y| ≤ B * |x - y|) : 0 ≤ B := by
  have := h 1 0
  norm_num at this
  linarith [abs_nonneg (f 1 - f 0)]

lemma measurable_of_lip {f : ℝ → ℝ} {B : ℝ} (h : ∀ x y, |f x - f y| ≤ B * |x - y|) : Measurable f := by
  have : LipschitzWith B.toNNReal f := LipschitzWith.of_dist_le_mul fun x y => by
    simpa [Real.dist_eq, Real.coe_toNNReal _ (lip_nonneg h)] using h x y
  exact this.continuous.measurable

variable {act dact dl : ℝ → ℝ} {ε γ c c0 : ℝ} {L n : ℕ} {A Bd Bl Bl2 R : ℝ} (u v : Fin n → ℝ)
  (S : Finset ℕ) (m : ℕ) (Ws : Idx L n → ℝ)

lemma nrm_tD_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) (hcL : c * L ≤ c0) (hR : 0 ≤ R) :
    ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k)
      ≤ Real.exp (c0 * Bd * (2 * |γ| / Real.sqrt ε) * R) * (Bl * nrm v) :=
  nrm_netDk_le_avg (tW R S Ws) u v (fun _ => R) (by positivity) (fun _ _ g => nrm_vjp_le hε γ g _) hb (fun _ => hR)
    (fun l _ => tW_opNormLe hR S Ws l) hR (by rwa [abs_of_nonneg hc]) (by simp [mul_comm])

lemma nrm_tX_diff_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) (hcL : c * L ≤ c0) (hR : 0 ≤ R) :
    ∀ l ≤ L, nrm (fun i => netX act ε γ c (tW R S Ws) u l i - netX act ε γ c (tW R (insert m S) Ws) u l i)
      ≤ c * (Real.exp (c0 * R * A * (2 * |γ| / Real.sqrt ε)) * (R * (A * |γ|))) := by
  intro l hl
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
  have hA := hb.hA
  have h := nrm_netX_diff_le (c := c) (tW R S Ws) u (tW R (insert m S) Ws) u hε.le hK hb (fun _ => R)
    (fun k => if k = m then R else 0) (fun _ => hR) (fun k => by split_ifs <;> simp [hR])
    (fun k _ => tW_opNormLe hR S Ws k) (fun k _ => by
      by_cases hk : k = m
      · simp only [hk, ↓reduceIte, tW_mem (mem_insert_self m S), zero_sub, neg_div]
        exact opNormLe_neg (tW_opNormLe hR S Ws m)
      · simp only [hk, ↓reduceIte, tW_insert_ne hk, sub_self, zero_div]
        exact opNormLe_zero) l hl fun _ _ => nrm_nz_sub_le hε γ _ _
  have hu : nrm (fun i => u i - u i) = 0 := by simp [nrm, Programs.Stab.ms]
  have hcl : c * l ≤ c0 := (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hl) hc).trans hcL
  have hs1 : |c| * ∑ _k ∈ range l, R ≤ c0 * R := by
    rw [abs_of_nonneg hc, sum_const, card_range, nsmul_eq_mul, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right hcl hR
  have hs2 : |c| * ∑ k ∈ range l, (if k = m then R else 0) ≤ c * R := by
    rw [abs_of_nonneg hc, sum_ite_eq']
    split_ifs
    · exact le_rfl
    · rw [mul_zero]
      exact mul_nonneg hc hR
  rw [nrm_sub_comm]
  refine h.trans ?_
  rw [hu, zero_add]
  calc _ ≤ Real.exp (c0 * R * A * (2 * |γ| / Real.sqrt ε)) * ((c * R) * (A * |γ|)) := by gcongr
    _ = _ := by ring

lemma nrm_looD_zero (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) {Kx : ℝ}
    (hX : nrm (fun i => netX act ε γ c (tW R S Ws) u L i - netX act ε γ c (tW R (insert m S) Ws) u L i) ≤ c * Kx) :
    nrm (looD act dact dl ε γ c L R u v S m 0 Ws) ≤ c * (Bl2 * nrm v * (nrm v * Kx)) := by
  have e : looD act dact dl ε γ c L R u v S m 0 Ws = fun i => (dl (netOut act ε γ c L (tW R S Ws) u v)
      - dl (netOut act ε γ c L (tW R (insert m S) Ws) u v)) * v i := by
    funext i
    show dl _ * v i - dl _ * v i = _
    ring
  have hf : |netOut act ε γ c L (tW R S Ws) u v - netOut act ε γ c L (tW R (insert m S) Ws) u v|
      ≤ nrm v * (c * Kx) := by
    rw [netOut_eq, netOut_eq, ← sub_div, ← sum_sub_distrib]
    simp_rw [← mul_sub]
    exact (abs_avg_le _ _).trans (mul_le_mul_of_nonneg_left hX (nrm_nonneg v))
  rw [e, nrm_smul]
  calc _ ≤ Bl2 * (nrm v * (c * Kx)) * nrm v :=
        mul_le_mul_of_nonneg_right ((hl2 _ _).trans (mul_le_mul_of_nonneg_left hf (lip_nonneg hl2))) (nrm_nonneg v)
    _ = _ := by ring

/-- **Backward leave-one-out in L²** (α = 1, c = c₀/L, Gaussian init, blocks truncated to ‖W_k/√n‖ ≤ R): removing
    one more block m from the truncated single-matrix pre-norm stack moves every backward signal δ_(L−k) by at most
    C/L in root mean square, in L², for every width n and depth L. This is lemma (C) of the α = 1 one-step limit:
    the backward pass has O(c) sensitivity to one block in L² (not pathwise, uniformly in n). -/
theorem netDk_loo_L2 {act dact dl : ℝ → ℝ} {A Bd Bd2 Bl Bl2 : ℝ} (hb : Bounds act dact dl A Bd Bl)
    (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) {ε : ℝ} (γ : ℝ)
    (hε : 0 < ε) {c0 R V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm v ≤ V →
      ∀ (S : Finset ℕ) (m : ℕ), m ∉ S → ∀ k ≤ L,
        ∫ Ws, Programs.Stab.ms (fun i => netDk act dact dl ε γ (c0 / L) L (tW R S Ws) u v k i
            - netDk act dact dl ε γ (c0 / L) L (tW R (insert m S) Ws) u v k i) ∂matsLaw L n ≤ (C / L) ^ 2 := by
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hA := hb.hA
  have hBd2 := lip_nonneg hd2
  have hBl2 := lip_nonneg hl2
  set V' := max V 0
  have hV' : 0 ≤ V' := le_max_right _ _
  set K := 2 * |γ| / Real.sqrt ε
  set Kx := Real.exp (c0 * R * A * K) * (R * (A * |γ|))
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V')
  set C0 := Bl2 * V' * (V' * Kx)
  set C3 := 6 * |γ| / ε * (Bd * R * Db) * Kx + K * (Bd2 * K * Kx * Db)
  set C4 := Bd * K * R * Db
  set κ := 3 * (Bd * K * R)
  have hK : 0 ≤ K := by positivity
  have hKx : 0 ≤ Kx := by positivity
  have hDb0 : 0 ≤ Db := by positivity
  have hC0 : 0 ≤ C0 := by positivity
  have hC3 : 0 ≤ C3 := by positivity
  have hC4 : 0 ≤ C4 := by positivity
  refine ⟨c0 * (Real.exp (c0 * κ) * (C0 + C4 + c0 * C3)), by positivity, ?_⟩
  intro L n hL hn u v hv S m hmS k hk
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L = c0 := div_mul_cancel₀ c0 hLr.ne'
  have hv' : nrm v ≤ V' := hv.trans (le_max_left _ _)
  have hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L,
      nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db := fun S Ws k hk =>
    (nrm_tD_le u v S Ws hε hb hc hcL.le hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V')
      gcongr)
  have hX := fun S m Ws => nrm_tX_diff_le (γ := γ) u S m Ws hε hb hc hcL.le hR
  have h0 : ∀ (S : Finset ℕ) (m : ℕ) (Ws : Idx L n → ℝ),
      nrm (looD act dact dl ε γ c L R u v S m 0 Ws) ≤ c * C0 := fun S m Ws =>
    (nrm_looD_zero u v S m Ws hl2 (hX S m Ws L le_rfl)).trans (by
      have := nrm_nonneg v
      show _ ≤ c * (Bl2 * V' * (V' * Kx))
      gcongr)
  have hcore := (loo_core hε hb hd2 hBd2 (measurable_act hb) (measurable_of_lip hd2) (measurable_of_lip hl2) hn hc hR
    u v hDb0 hKx hC0 hDb hX h0 k hk S m hmS).1
  have hρ : 1 ≤ 1 + c * κ := le_add_of_nonneg_right (by positivity)
  calc _ = ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m k Ws) ^ 2 ∂matsLaw L n :=
        integral_congr_ae (ae_of_all _ fun Ws => (nrm_sq _).symm)
    _ ≤ _ := hcore
    _ ≤ (Real.exp (L * (1 + c * κ - 1)) * (c * C0 + c * C4 + L * (c ^ 2 * C3))) ^ 2 :=
        pow_le_pow_left₀ (bnd_nonneg hρ (by positivity) (by positivity) k)
          (bnd_le_exp hρ (by positivity) (by positivity) hk) 2
    _ = _ := by
        congr 1
        rw [add_sub_cancel_left, ← mul_assoc, mul_comm (L : ℝ) c, hcL]
        field_simp
        linear_combination (C0 + C4 + C3 * (c * L + c0)) * hcL

end Main

end TensorEngine.DepthRay
