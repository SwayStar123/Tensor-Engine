import TensorEngine.Proofs.DepthRay.OpBounds
import TensorEngine.Proofs.DepthRay.SuffixBound

/-! The init suffix bound's tie to the executed network: `netDk_init_bound` verifies that the executed backward
signal `PreNorm.netDk` of the single-matrix pre-norm network at α = ½ is the product of `init_suffix_bound`
(`SuffixBound.lean`, transposed): O(1) uniformly in L with high probability. -/

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs

section Bridge

open scoped Matrix
open TensorEngine.Programs.PreNorm
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_smul Bounds ms_nonneg')

/-- The Jacobian of the executed norm backward at x: (γ/r) δ_ij - γ x_i x_j / (n r³). -/
def vmat {n : ℕ} (ε γ : ℝ) (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => γ / rr ε x * (if i = j then 1 else 0) - γ / (n * rr ε x ^ 3) * (x i * x j)

/-- The activation derivative at the branch input, as a diagonal matrix. -/
def dmat {n : ℕ} (dact : ℝ → ℝ) (ε γ : ℝ) (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal fun i => dact (nz ε γ x i)

lemma vmat_mulVec {n : ℕ} (ε γ : ℝ) (x g : Fin n → ℝ) :
    Matrix.mulVec (vmat ε γ x) g = Ops.rmsnormGainVjp ε (fun _ => γ) g x := by
  funext i
  rw [vjp_apply]
  have h1 : ∑ j, (γ / rr ε x * (if i = j then 1 else 0)) * g j = γ / rr ε x * g i := by
    simp
  have h2 : ∑ j, (γ / (n * rr ε x ^ 3) * (x i * x j)) * g j
      = γ / (n * rr ε x ^ 3) * x i * ∑ j, g j * x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [Matrix.mulVec, dotProduct, vmat, Matrix.of_apply, sub_mul, Finset.sum_sub_distrib]
  rw [h1, h2]
  ring

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ}

/-- The executed backward step is a matrix: δ_l = (1 + c V_l D_l W_lᵀ/√n) δ_(l+1). -/
lemma netDk_succ_eq (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (k : ℕ) :
    netDk act dact dl ε γ c L W u v (k + 1)
      = Matrix.mulVec (1 + c • (vmat ε γ (netX act ε γ c W u (L - (k + 1)))
          * dmat dact ε γ (netX act ε γ c W u (L - (k + 1))) * (wmat (W (L - (k + 1))))ᵀ))
          (netDk act dact dl ε γ c L W u v k) := by
  set x := netX act ε γ c W u (L - (k + 1)) with hx
  set δ := netDk act dact dl ε γ c L W u v k with hδ
  have hg : branchGrad dact ε γ c (W (L - (k + 1))) x δ
      = c • Matrix.mulVec (dmat dact ε γ x) (Matrix.mulVec (wmat (W (L - (k + 1))))ᵀ δ) := by
    funext j
    simp only [branchGrad, dmat, wmat, Matrix.mulVec, dotProduct,
      Matrix.transpose_apply, Matrix.of_apply, Pi.smul_apply, smul_eq_mul, Ops.linearT_apply]
    rw [Finset.sum_mul]
    simp only [Matrix.diagonal_apply, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    rw [mul_assoc]
    congr 2
    exact Finset.sum_congr rfl fun i _ => by ring
  funext i
  have e : netDk act dact dl ε γ c L W u v (k + 1) i = δ i + Ops.rmsnormGainVjp ε (fun _ => γ)
      (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x i := rfl
  have e2 : Matrix.mulVec (1 + c • (vmat ε γ x * dmat dact ε γ x * (wmat (W (L - (k + 1))))ᵀ)) δ
      = δ + c • Matrix.mulVec (vmat ε γ x) (Matrix.mulVec (dmat dact ε γ x)
          (Matrix.mulVec (wmat (W (L - (k + 1))))ᵀ δ)) := by
    rw [Matrix.add_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec,
      ← Matrix.mulVec_mulVec]
  rw [e, hg, ← vmat_mulVec, Matrix.mulVec_smul, e2]
  rfl

lemma vmat_transpose (ε γ : ℝ) (x : Fin n → ℝ) : (vmat ε γ x)ᵀ = vmat ε γ x := by
  ext i j
  simp only [vmat, Matrix.transpose_apply, Matrix.of_apply]
  simp only [eq_comm (a := j), mul_comm (x j)]

lemma dmat_transpose (dact : ℝ → ℝ) (ε γ : ℝ) (x : Fin n → ℝ) : (dmat dact ε γ x)ᵀ = dmat dact ε γ x :=
  Matrix.diagonal_transpose _

/-- The transposed recursion matrix A_l = 1 + c (W_l/√n) D_l V_l (so δ_l = A_lᵀ δ_(l+1)). -/
def amat (dact : ℝ → ℝ) (ε γ c : ℝ) (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  1 + c • (wmat W * (dmat dact ε γ x * vmat ε γ x))

lemma amat_transpose (dact : ℝ → ℝ) (ε γ c : ℝ) (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    (amat dact ε γ c W x)ᵀ = 1 + c • (vmat ε γ x * dmat dact ε γ x * (wmat W)ᵀ) := by
  simp only [amat, Matrix.transpose_add, Matrix.transpose_one, Matrix.transpose_smul, Matrix.transpose_mul,
    vmat_transpose, dmat_transpose, Matrix.mul_assoc]

section Explicit

variable (act dact dl ε γ c L) (u v : Fin n → ℝ)

/-- The recursion operators along the executed stream. -/
def atrue (Ws : Idx L n → ℝ) (m : ℕ) : E n →L[ℝ] E n :=
  Matrix.toEuclideanCLM (𝕜 := ℝ)
    (amat dact ε γ c (wOf Ws m) (netX act ε γ c (wOf Ws) u m))

/-- The backward signal δ_(L-k) as a vector of ℓ²(Fin n). -/
def dk (Ws : Idx L n → ℝ) (k : ℕ) : E n :=
  WithLp.toLp 2 (netDk act dact dl ε γ c L (wOf Ws) u v k)

lemma dk_succ (Ws : Idx L n → ℝ) (k : ℕ) :
    dk act dact dl ε γ c L u v Ws (k + 1)
      = ContinuousLinearMap.adjoint (atrue act dact ε γ c L u Ws (L - (k + 1)))
          (dk act dact dl ε γ c L u v Ws k) := by
  rw [atrue, adjoint_toEuclideanCLM, amat_transpose]
  simp only [dk]
  rw [Matrix.toEuclideanCLM_toLp, netDk_succ_eq]

/-- The backward signal is the adjoint suffix product applied to δ_L. -/
lemma dk_eq (Ws : Idx L n → ℝ) :
    ∀ k, k ≤ L → dk act dact dl ε γ c L u v Ws k
      = ContinuousLinearMap.adjoint (HDepth.phi (atrue act dact ε γ c L u Ws) L (L - k))
          (dk act dact dl ε γ c L u v Ws 0) := by
  intro k
  induction k with
  | zero =>
    intro _
    rw [Nat.sub_zero, HDepth.phi_self, ← ContinuousLinearMap.star_eq_adjoint, star_one]
    rfl
  | succ k ih =>
    intro hk
    have hl : L - (k + 1) < L := by omega
    rw [dk_succ, ih (by omega), phi_split _ (show L - (k + 1) < L by omega),
      show L - (k + 1) + 1 = L - k by omega, ContinuousLinearMap.mul_def, ContinuousLinearMap.adjoint_comp]
    rfl

end Explicit

variable (u v : Fin n → ℝ)

/-- The executed stream x_m reads only the blocks before m. -/
lemma netX_det (m : ℕ) : ReadsBefore m fun Ws : Idx L n → ℝ => netX act ε γ c (wOf Ws) u m := by
  induction m with
  | zero => exact fun _ _ _ => rfl
  | succ m ih =>
    intro Ws Ws' h
    show blockMap act ε γ c (wOf Ws m) (netX act ε γ c (wOf Ws) u m)
      = blockMap act ε γ c (wOf Ws' m) (netX act ε γ c (wOf Ws') u m)
    rw [wOf_congr m fun p hp => h p (by omega)]
    congr 1
    exact ih Ws Ws' fun p hp => h p (by omega)

lemma measurable_rr {α : Type*} [MeasurableSpace α] {x : α → Fin n → ℝ}
    (hx : ∀ i, Measurable fun a => x a i) : Measurable fun a => rr ε (x a) := by
  unfold rr Stab.ms
  exact (((Finset.measurable_sum _ fun i _ => (hx i).pow_const 2).div_const _).add_const ε).sqrt

lemma measurable_nz {α : Type*} [MeasurableSpace α] {x : α → Fin n → ℝ}
    (hx : ∀ i, Measurable fun a => x a i) (j : Fin n) : Measurable fun a => nz ε γ (x a) j := by
  simp only [nz_apply]
  exact (measurable_const.div (measurable_rr hx)).mul (hx j)

/-- The executed stream is measurable in the weights (act is Lipschitz, hence continuous). -/
lemma netX_meas (hact : Measurable act) (m : ℕ) (i : Fin n) :
    Measurable fun Ws : Idx L n → ℝ => netX act ε γ c (wOf Ws) u m i := by
  induction m generalizing i with
  | zero => exact measurable_const
  | succ m ih =>
    have e : ∀ Ws : Idx L n → ℝ, netX act ε γ c (wOf Ws) u (m + 1) i
        = netX act ε γ c (wOf Ws) u m i + c * ((∑ j, wOf Ws m i j
            * act (nz ε γ (netX act ε γ c (wOf Ws) u m) j)) * (1 / Real.sqrt n)) := fun Ws => by
      simp [netX, blockMap, Ops.residualAdd]
    simp_rw [e]
    refine (ih i).add (measurable_const.mul ((Finset.measurable_sum _ fun j _ => ?_).mul_const _))
    exact (measurable_wOf m i j).mul (hact.comp (measurable_nz ih j))

variable (ρ : ℝ)

/-- Q_m: the norm backward composed with the activation derivative at the stream x_m,
cut off where the stream's scale r(x_m) is below ρ. -/
def qop (act dact : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (u : Fin n → ℝ) (Ws : Idx L n → ℝ) (m : ℕ) : E n →L[ℝ] E n :=
  Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of fun i j =>
    if ρ ≤ rr ε (netX act ε γ c (wOf Ws) u m) then
      (dmat dact ε γ (netX act ε γ c (wOf Ws) u m) * vmat ε γ (netX act ε γ c (wOf Ws) u m)) i j
    else 0)

lemma qop_causal : CausalOp (fun k Ws => qop ρ act dact ε γ c L u (n := n) Ws k) := by
  intro k Ws Ws' h
  simp only [qop, netX_det u k Ws Ws' h]

lemma qop_good {Ws : Idx L n → ℝ} {m : ℕ} (h : ρ ≤ rr ε (netX act ε γ c (wOf Ws) u m)) :
    qop ρ act dact ε γ c L u Ws m = Matrix.toEuclideanCLM (𝕜 := ℝ)
      (dmat dact ε γ (netX act ε γ c (wOf Ws) u m) * vmat ε γ (netX act ε γ c (wOf Ws) u m)) := by
  have e : (Matrix.of fun i j => if ρ ≤ rr ε (netX act ε γ c (wOf Ws) u m) then
      (dmat dact ε γ (netX act ε γ c (wOf Ws) u m) * vmat ε γ (netX act ε γ c (wOf Ws) u m)) i j else 0)
      = dmat dact ε γ (netX act ε γ c (wOf Ws) u m) * vmat ε γ (netX act ε γ c (wOf Ws) u m) := by
    ext i j
    simp only [Matrix.of_apply, h, ite_true]
  rw [qop, e]

lemma qop_meas (hact : Measurable act) (hdm : Measurable dact) (m : ℕ) :
    Measurable (qop ρ act dact ε γ c L u (n := n) · m) := by
  have hx := netX_meas (L := L) (c := c) (ε := ε) (γ := γ) u hact m
  refine continuous_toEuclideanCLM_of.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
  simp only [Matrix.of_apply, dmat, vmat, Matrix.diagonal_mul]
  refine Measurable.ite (measurableSet_le measurable_const (measurable_rr hx)) ?_ measurable_const
  refine (hdm.comp (measurable_nz hx i)).mul ?_
  exact ((measurable_const.div (measurable_rr hx)).mul measurable_const).sub
    ((measurable_const.div ((measurable_const.mul ((measurable_rr hx).pow_const 3)))).mul ((hx i).mul (hx j)))

/-- On the ρ-event the truncated Q_m is the executed (norm backward ∘ activation derivative) operator
and has operator norm at most B_d |γ|/ρ. -/
lemma qop_bound {A Bd Bl : ℝ} (hb : Bounds act dact dl A Bd Bl) (hε : 0 ≤ ε) (hn : 0 < n) (hρ : 0 < ρ)
    (Ws : Idx L n → ℝ) (m : ℕ) : ‖qop ρ act dact ε γ c L u Ws m‖ ≤ Bd * (|γ| / ρ) := by
  have hq0 : 0 ≤ Bd * (|γ| / ρ) := mul_nonneg hb.hBd (by positivity)
  by_cases h : ρ ≤ rr ε (netX act ε γ c (wOf Ws) u m)
  · rw [qop_good u ρ h]
    refine ContinuousLinearMap.opNorm_le_bound _ hq0 fun z => ?_
    set x := netX act ε γ c (wOf Ws) u m with hx
    have e : ∀ w : Fin n → ℝ, Matrix.toEuclideanCLM (𝕜 := ℝ) (dmat dact ε γ x * vmat ε γ x) (WithLp.toLp 2 w)
        = WithLp.toLp 2 (fun i => dact (nz ε γ x i) * Ops.rmsnormGainVjp ε (fun _ => γ) w x i) := by
      intro w
      rw [Matrix.toEuclideanCLM_toLp, ← Matrix.mulVec_mulVec, vmat_mulVec, dmat]
      exact congrArg _ (funext fun i => Matrix.mulVec_diagonal _ _ i)
    obtain ⟨w, rfl⟩ : ∃ w : Fin n → ℝ, z = WithLp.toLp 2 w := ⟨WithLp.ofLp z, rfl⟩
    rw [e, norm_toLp_eq hn, norm_toLp_eq hn]
    have h1 := nrm_vjp_le_sharp hε hρ γ w x h
    have h2 : nrm (fun i => dact (nz ε γ x i) * Ops.rmsnormGainVjp ε (fun _ => γ) w x i)
        ≤ Bd * nrm (Ops.rmsnormGainVjp ε (fun _ => γ) w x) :=
      ResNet.nrm_le_mul hb.hBd _ _ fun i => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_right (hb.bdd _) (abs_nonneg _)
    calc Real.sqrt n * nrm (fun i => dact (nz ε γ x i) * Ops.rmsnormGainVjp ε (fun _ => γ) w x i)
        ≤ Real.sqrt n * (Bd * (|γ| / ρ * nrm w)) :=
          mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_left h1 hb.hBd)) (Real.sqrt_nonneg _)
      _ = Bd * (|γ| / ρ) * (Real.sqrt n * nrm w) := by ring
  · have e : (Matrix.of fun i j => if ρ ≤ rr ε (netX act ε γ c (wOf Ws) u m) then
        (dmat dact ε γ (netX act ε γ c (wOf Ws) u m) * vmat ε γ (netX act ε γ c (wOf Ws) u m)) i j else 0)
        = 0 := by
      ext i j
      simp only [Matrix.of_apply, h, ite_false, Matrix.zero_apply]
    rw [qop, e, map_zero, norm_zero]
    exact hq0

/-- On the ρ-event the cut-off recursion operator is the executed one. -/
lemma amat_eq {Ws : Idx L n → ℝ} {m : ℕ} (hm : m < L)
    (h : ρ ≤ rr ε (netX act ε γ c (wOf Ws) u m)) :
    Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws m = atrue act dact ε γ c L u Ws m := by
  have hz : zop Ws m = Matrix.toEuclideanCLM (𝕜 := ℝ) (wmat (wOf Ws m)) := by
    rw [zop_of_lt Ws hm, mop]
    simp [wOf, hm]
  simp only [Amat, atrue, amat, hz, qop_good u ρ h, map_add, map_one, map_smul, map_mul]
  rfl

lemma measurable_act {A Bd Bl : ℝ} (hb : Bounds act dact dl A Bd Bl) : Measurable act := by
  have : LipschitzWith A.toNNReal act := LipschitzWith.of_dist_le_mul fun x y => by
    simpa [Real.dist_eq, Real.coe_toNNReal _ hb.hA] using hb.lipA x y
  exact this.continuous.measurable

/-- The executed backward signal of the single-matrix pre-norm network is O(1) uniformly in L with high
probability at the engine's α = ½ branch scale c = c₀/√L: with q = B_d |γ|/ρ, every δ_(L-k) has
root mean square at most 2 exp(c₀²q² + s/2) B_ℓ ‖v‖, except on the ρ-event (some stream x_l has r(x_l) < ρ)
and with probability (L+1)² 5^n exp(-n min(s²/16, Ls/8)/(c₀²q²)). -/
theorem netDk_init_bound {A Bd Bl : ℝ} (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hdm : Measurable dact)
    (hn : 0 < n) (hL : 0 < L) {c0 ρ s : ℝ} (hc0 : 0 < c0) (hρ : 0 < ρ) (hs : 0 ≤ s) :
    matsLaw L n {Ws | ∃ k ≤ L,
        2 * Real.exp (c0 ^ 2 * (Bd * (|γ| / ρ)) ^ 2 + s / 2) * Bl * nrm v
          < nrm (netDk act dact dl ε γ (c0 / Real.sqrt L) L (wOf Ws) u v k)}
      ≤ ENNReal.ofReal ((L + 1) ^ 2 * 5 ^ n * Real.exp (-(n * min (s ^ 2 / 16) (L * s / 8))
            / (c0 ^ 2 * (Bd * (|γ| / ρ)) ^ 2)))
        + matsLaw L n {Ws | ∃ l < L, rr ε (netX act ε γ (c0 / Real.sqrt L) (wOf Ws) u l) < ρ} := by
  set q : ℝ := Bd * (|γ| / ρ) with hq
  have hq0 : 0 ≤ q := mul_nonneg hb.hBd (by positivity)
  rcases hq0.eq_or_lt with hq00 | hqpos
  · refine prob_le_one.trans (le_add_of_le_of_nonneg ?_ zero_le)
    rw [← hq00, ← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : (1 : ℝ) ≤ (L + 1) ^ 2 * 5 ^ n :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by have := hL; norm_cast; omega)) (one_le_pow₀ (by norm_num))
    simpa using h1
  set c : ℝ := c0 / Real.sqrt L with hc
  have hS := init_suffix_bound hn hL hc0 hqpos hs
    (fun k Ws => qop ρ act dact ε γ c L u Ws k)
    (fun k => qop_meas u ρ (measurable_act hb) hdm k) (qop_causal u ρ)
    (fun k Ws => qop_bound u ρ hb hε hn hρ Ws k)
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add_left hS _))
  intro Ws hWs
  obtain ⟨k, hkL, hk⟩ := hWs
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_exists, not_and, not_lt] at hcon
  obtain ⟨hcS, hcT⟩ := hcon
  have hgood : ∀ l < L, ρ ≤ rr ε (netX act ε γ c (wOf Ws) u l) := fun l hl => hcT l hl
  have hphi : HDepth.phi (atrue act dact ε γ c L u Ws) L (L - k)
      = HDepth.phi (Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws) L (L - k) :=
    phi_congr _ L fun i hi => (amat_eq u ρ hi (hgood i hi)).symm
  have hnorm : ‖HDepth.phi (Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws) L (L - k)‖
      ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) := hcS (L - k) L (by omega) le_rfl
  have h0 : nrm (netDk act dact dl ε γ c L (wOf Ws) u v 0) ≤ Bl * nrm v := by
    have : netDk act dact dl ε γ c L (wOf Ws) u v 0
        = fun i => dl (netOut act ε γ c L (wOf Ws) u v) * v i := rfl
    rw [this, nrm_smul]
    exact mul_le_mul_of_nonneg_right (hb.bddl _) (nrm_nonneg v)
  have h1 : ‖dk act dact dl ε γ c L u v Ws k‖
      ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * ‖dk act dact dl ε γ c L u v Ws 0‖ := by
    rw [dk_eq act dact dl ε γ c L u v Ws k hkL, hphi]
    have hop := ContinuousLinearMap.le_opNorm (ContinuousLinearMap.adjoint
      (HDepth.phi (Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws) L (L - k)))
      (dk act dact dl ε γ c L u v Ws 0)
    rw [norm_adjoint_eq] at hop
    exact hop.trans (mul_le_mul_of_nonneg_right hnorm (norm_nonneg _))
  simp only [dk, norm_toLp_eq hn] at h1
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  have h2 : nrm (netDk act dact dl ε γ c L (wOf Ws) u v k)
      ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Bl * nrm v) := by
    have h3 : Real.sqrt n * nrm (netDk act dact dl ε γ c L (wOf Ws) u v k)
        ≤ Real.sqrt n * (2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Bl * nrm v)) := by
      calc _ ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Real.sqrt n * nrm (netDk act dact dl ε γ c L (wOf Ws) u v 0)) := h1
        _ ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Real.sqrt n * (Bl * nrm v)) := by
            gcongr
        _ = _ := by ring
    exact le_of_mul_le_mul_left h3 hsn
  linarith

end Bridge

end TensorEngine.DepthRay
