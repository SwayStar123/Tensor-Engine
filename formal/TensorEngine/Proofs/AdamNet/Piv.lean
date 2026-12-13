/- Pivots of an AdamNet's limit program at their own stage, and the collapse of a use whose input repeats an earlier one.

   GenX (any NETSOR⊤+ program): the limit G-var row Z_k = Σ_j L_kj ξ_j + Σ_(t, opposite class) E[ξ_t x̃^k] dir_t
   (`zG_row`; no coordinate at or after k correlates with x̃^k, `cxU_ge`). If the input of j is γ times the input of
   i, the Cholesky rows satisfy L_j = γ L_i (the Gram matrix of L² functions, `cholRec_gram_sum`), so Z_j = γ Z_i
   (`zG_prop`).
   AdamNet (`Net.piv`): the pivot of slot u at stage u; the limit input of a slot at a later stage is the net's input
   on that stage's row (`inpM_stage`); a use of a frozen row expression repeats at every step (`pRow_repeat`). -/
import TensorEngine.Proofs.AdamNet.Consistent
import TensorEngine.Proofs.AdamNet.Parity
import TensorEngine.Proofs.AdamNet.SupportGram
import TensorEngine.Proofs.Programs.Degenerate.Kernel

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **No coordinate at or after k correlates with the input of k.** -/
lemma cxU_ge (hφ : JointPL φ) {K u k t : ℕ} (hk : k < u) (hkt : k ≤ t) (ht : t < u) :
    cxU mat tr σ φ ψ K u k t = 0 := by
  unfold cxU
  simp only [eg, ht, ↓reduceDIte]
  obtain ⟨L, p, hpl⟩ := (locPL_inp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K u) k).pl_at
  refine integral_coord_mul_eq_zero (⟨t, ht⟩ : Fin u) hpl fun ξ x => ?_
  unfold inpM
  split_ifs with h
  · congr 3
    funext c
    exact stG_update_lt mat tr σ φ _ ξ ⟨t, ht⟩ x (Fin.castLE h c) (show ((Fin.castLE h c : Fin u) : ℕ) < t from lt_of_lt_of_le c.isLt hkt) 0
  · rfl

/-- **The limit G-var row**: Z_k = Σ_j L_kj ξ_j + Σ_(t, opposite class) E[ξ_t x̃^k] dir_t. -/
lemma zG_row (hφ : JointPL φ) {K u k : ℕ} (hu : u ≤ K) (hk : k < u) (ξ : Fin u → ℝ) :
    zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨k, hk⟩
      = ∑ j : Fin u, cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) k j * ξ j
        + ∑ t : Fin u, if cls mat tr t = oppClass mat tr k then
            cxU mat tr σ φ ψ K u k t * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 t else 0 := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  have hpg : ∀ s ≤ k, pg θ 0 k s = cholRec (cls mat tr) (gramG mat tr σ φ u θ) k s := fun s hs =>
    pg_star_chol mat tr σ ψ hφ hk hs
  rw [zG_decomp mat tr σ φ ψ hφ hu hk ξ]
  congr 1
  · rw [sum_fin_lt hk.le (fun s => if cls mat tr s = cls mat tr k then pg θ 0 k s * eg ξ s else 0), hpg k le_rfl]
    have hdiag : cholRec (cls mat tr) (gramG mat tr σ φ u θ) k k * eg ξ k
        = ∑ j : Fin u, if (j : ℕ) = k then cholRec (cls mat tr) (gramG mat tr σ φ u θ) k j * ξ j else 0 := by
      rw [sum_eq_single ⟨k, hk⟩ (fun j _ hj => ite_eq_right fun h => hj (Fin.ext h)) (by simp)]
      simp [eg, hk]
    rw [hdiag, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    rcases lt_trichotomy (j : ℕ) k with h | h | h
    · simp only [h, ↓reduceIte, h.ne, add_zero, eg, j.isLt, ↓reduceDIte, Fin.eta]
      split_ifs with hcl
      · rw [hpg j h.le]
      · rw [show cholRec (cls mat tr) (gramG mat tr σ φ u θ) k j = 0 from cholRec_lt_ne _ _ h hcl, zero_mul]
    · simp only [h, lt_irrefl, ↓reduceIte, zero_add]
    · simp only [not_lt.2 h.le, h.ne', ↓reduceIte, add_zero,
        show cholRec (cls mat tr) (gramG mat tr σ φ u θ) k j = 0 from cholRec_gt _ _ h, zero_mul]
  · rw [sum_fin_lt hk.le (fun t => if cls mat tr t = oppClass mat tr k then
      cxU mat tr σ φ ψ K u k t * sg (stG mat tr σ φ u θ ξ) 1 t else 0)]
    refine sum_congr rfl fun j _ => ?_
    by_cases hj : (j : ℕ) < k
    · simp only [hj, ↓reduceIte]
    · simp only [hj, ↓reduceIte, cxU_ge mat tr σ ψ hφ hk (not_lt.1 hj) j.isLt, zero_mul, ite_self]

/-- **A use whose input is γ times the input of another use of its class has γ times its G-var.** -/
theorem zG_prop (hφ : JointPL φ) {K u i j : ℕ} (hu : u ≤ K) (hi : i < u) (hj : j < u)
    (hcl : cls mat tr i = cls mat tr j) (γ : ℝ)
    (hinp : ∀ ξ : Fin u → ℝ, inpM σ φ (thetaStarG mat tr σ φ ψ K u) u j (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
      = γ * inpM σ φ (thetaStarG mat tr σ φ ψ K u) u i (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ))
    (ξ : Fin u → ℝ) :
    zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨j, hj⟩
      = γ * zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨i, hi⟩ := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  set Γ := gramG mat tr σ φ u θ with hΓ
  have hXpl : ∀ a, Plx fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ) := fun a => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun a => ⟨fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ), hXpl a⟩
  have hgram : gramB (l2Form u) X = Γ := rfl
  have hsymm : ∀ f g, l2Form u f g = l2Form u g f := l2Form_symm u
  have hpos : ∀ f, 0 ≤ l2Form u f f := l2Form_self_nonneg u
  have hG : ∀ b, Γ j b = γ * Γ i b := fun b => by
    simp only [hΓ, gramG, hinp, mul_assoc]
    exact integral_const_mul _ _
  have hs := fun a b (ha : a < u) (hb : b < u) => cholRec_gram_sum (cls mat tr) (l2Form u) X hsymm hpos ha hb
  rw [hgram] at hs
  have hjj := hs j i hj hi
  have hjj' := hs j j hj hj
  have hii := hs i i hi hi
  rw [if_pos hcl.symm] at hjj
  rw [if_pos rfl] at hjj' hii
  have hsy : Γ i j = Γ j i := hsymm (X i) (X j)
  have hsq : ∑ t : Fin u, (cholRec (cls mat tr) Γ j t - γ * cholRec (cls mat tr) Γ i t) ^ 2 = 0 := by
    have : ∑ t : Fin u, (cholRec (cls mat tr) Γ j t - γ * cholRec (cls mat tr) Γ i t) ^ 2
        = ∑ t : Fin u, cholRec (cls mat tr) Γ j t * cholRec (cls mat tr) Γ j t
          - 2 * γ * ∑ t : Fin u, cholRec (cls mat tr) Γ j t * cholRec (cls mat tr) Γ i t
          + γ ^ 2 * ∑ t : Fin u, cholRec (cls mat tr) Γ i t * cholRec (cls mat tr) Γ i t := by
      simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      exact sum_congr rfl fun t _ => by ring
    rw [this, hjj, hjj', hii, hG j, hsy, hG i]
    ring
  have hL : ∀ t : Fin u, cholRec (cls mat tr) Γ j t = γ * cholRec (cls mat tr) Γ i t := fun t => by
    have := (sum_eq_zero_iff_of_nonneg fun t _ => sq_nonneg _).1 hsq t (mem_univ _)
    linarith [pow_eq_zero_iff (two_ne_zero) |>.1 this]
  rw [zG_row mat tr σ ψ hφ hu hj, zG_row mat tr σ ψ hφ hu hi, mul_add, mul_sum, mul_sum]
  congr 1
  · refine sum_congr rfl fun t _ => ?_
    rw [hL t]
    ring
  · refine sum_congr rfl fun t _ => ?_
    rw [oppClass_congr mat tr hcl.symm]
    split_ifs with hc
    · have : cxU mat tr σ φ ψ K u j t = γ * cxU mat tr σ φ ψ K u i t := by
        unfold cxU
        rw [← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
        exact (congrArg (fun y => eg ξ t * y) (hinp ξ)).trans (by ring)
      rw [this]
      ring
    · simp

lemma eg_castLE {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, hi, lt_of_lt_of_le hi h, ↓reduceDIte]
  rfl

/-- **The Cholesky identity**: Σ_j L_aj L_bj = Γ_ab within a class when the pivot of the earlier use is nonzero. -/
lemma cholRec_inner_gram {K u a b : ℕ} (ha : a < u) (hb : b < u) (hcl : cls mat tr a = cls mat tr b)
    (hp : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) (min a b) (min a b) ≠ 0) :
    ∑ j : Fin u, cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) a j
      * cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) b j
      = gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b := by
  set Γ := gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) with hΓ
  have hsym : Γ b a = Γ a b := by
    simp only [hΓ, gramG]
    simp_rw [mul_comm]
  rcases lt_trichotomy a b with h | rfl | h
  · rw [min_eq_left h.le] at hp
    rw [← hsym, ← cholRec_inner_offdiag (cls mat tr) Γ h hb hcl hp]
    exact sum_congr rfl fun _ _ => mul_comm _ _
  · refine cholRec_inner_diag (cls mat tr) Γ ha ?_
    by_contra hr
    refine (min_self a ▸ hp) ?_
    rw [cholRec_diag, Real.sqrt_eq_zero'.2 (not_le.1 hr).le]
  · rw [min_eq_right h.le] at hp
    exact cholRec_inner_offdiag (cls mat tr) Γ h ha hcl.symm hp

/-- A nonnegative pseudo-Lipschitz function nonzero at one point has a positive Gaussian mean. -/
lemma integral_plx_pos {N : ℕ} {F : (Fin N → ℝ) → ℝ} (hF : Plx F) (hnn : ∀ ξ, 0 ≤ F ξ) {ξ₀ : Fin N → ℝ}
    (hne : F ξ₀ ≠ 0) : 0 < ∫ ξ, F ξ ∂(stdPi N) := by
  have := isOpenPosMeasure_stdPi N
  obtain ⟨_, _, hpl⟩ := hF.pl
  exact integral_pos_of_integrable_nonneg_nonzero hpl.continuous (by simpa using integrable_mul_plx hF (plx_const 1))
    hnn hne

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamNet

open GenX

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec) (T : ℕ)

namespace Net

/-- The limit parameters of the ideal program of the constructed outer functions at stage u. -/
abbrev pTh (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) (net.idealPsi (net.Ostar T))
    (net.K T) u

/-- The limit G-var row at stage u, by index. -/
abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) u (net.pTh T u) ξ)

/-- The stored limit moments at stage u, by index. -/
abbrev pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => GenX.pg (net.pTh T u) 4 b b

/-- **The limit pivot of slot u at its own stage**: the Cholesky pivot of its limit input within its class (matrix and
    orientation) among the inputs of the earlier slots, nonzero iff the input is not in their L² span. -/
def piv (u : ℕ) : Prop :=
  cholRec (cls (net.pMat T) net.pTr)
    (GenX.gramG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) u (net.pTh T u)) u u ≠ 0

/-- The limit input of slot s at stage u on the stage's Gaussian row. -/
abbrev pInp (u s : ℕ) (ξ : Fin u → ℝ) : ℝ :=
  GenX.inpM (fun _ => 1) (net.idealPhi (net.Ostar T)) (net.pTh T u) u s
    (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) u (net.pTh T u) ξ)

/-- The Cholesky factor of the limit Gram matrix of the inputs at the top stage. -/
abbrev pL (a j : ℕ) : ℝ :=
  cholRec (cls (net.pMat T) net.pTr) (GenX.gramG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T))
    (net.K T) (net.pTh T (net.K T))) a j

/-- The covariance of the Gaussian coordinate t with the limit input of slot k at the top stage. -/
abbrev pCov (k t : ℕ) : ℝ :=
  GenX.cxU (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) (net.idealPsi (net.Ostar T)) (net.K T)
    (net.K T) k t

/-- The Gram-Schmidt direction of slot t of the limit row at the top stage. -/
abbrev pDir (ξ : Fin (net.K T) → ℝ) (t : ℕ) : ℝ :=
  sg (GenX.stG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) (net.K T) (net.pTh T (net.K T)) ξ) 1 t

variable {net T}

/-- The limit rows of the whole program are those of its top stage. -/
lemma uStar_eq_pRow (ξ : Fin (net.K T) → ℝ) : net.uStar T (net.Ostar T) ξ = net.pRow T (net.K T) ξ := rfl

/-- The stored limit moments of the whole program are those of its top stage. -/
lemma mStar_eq_pMom : net.mStar T (net.Ostar T) = net.pMom T (net.K T) := funext fun b => by
  by_cases hb : b < net.K T
  · simp only [mStar, pMom, thStar, eg, hb, ↓reduceDIte]
  · simp [mStar, pMom, eg, hb, GenX.pg]

lemma zStar_eq (ξ : Fin (net.K T) → ℝ) :
    net.zStar T (net.Ostar T) ξ = net.idealZ (net.Ostar T) (net.pRow T (net.K T) ξ) (net.pMom T (net.K T)) := by
  rw [zStar, mStar_eq_pMom]
  rfl

/-- **The limit G-var row**: Z_k = Σ_j L_kj ξ_j + Σ_(t, opposite class) E[ξ_t x̃^k] dir_t. -/
lemma pRow_chol (hφ : JointPL (net.idealPhi (net.Ostar T))) {k : ℕ} (hk : k < net.K T) (ξ : Fin (net.K T) → ℝ) :
    net.pRow T (net.K T) ξ k = ∑ j : Fin (net.K T), net.pL T k j * ξ j +
      ∑ t : Fin (net.K T), if cls (net.pMat T) net.pTr t = oppClass (net.pMat T) net.pTr k then
        net.pCov T k t * net.pDir T ξ t else 0 := by
  simp only [pRow, eg, hk, ↓reduceDIte]
  exact zG_row (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi (net.Ostar T)) hφ le_rfl hk ξ

/-- The Cholesky pivot at the top stage is the stored slope. -/
lemma pL_diag (hφ : JointPL (net.idealPhi (net.Ostar T))) {a : ℕ} (ha : a < net.K T) :
    net.pL T a a = GenX.pg (net.thStar T (net.Ostar T)) 0 a a :=
  (GenX.pg_star_chol _ _ _ _ hφ ha le_rfl).symm

/-- The stored inverse slope of a slot: 1/L when a later slot uses its matrix, else 0. -/
lemma pg_lam (hφ : JointPL (net.idealPhi (net.Ostar T))) {s : ℕ} (hs : s < net.K T) :
    GenX.pg (net.thStar T (net.Ostar T)) 3 s s =
      if usedLater (net.pMat T) (net.K T) s then (net.pL T s s)⁻¹ else 0 := by
  rw [pL_diag hφ hs]
  exact GenX.pg_star_lam _ _ _ _ _ hφ hs

/-- **The Cholesky identity at the top stage**: Σ_j L_aj L_bj = Γ_ab within a class, the earlier pivot nonzero. -/
lemma pL_inner {a b : ℕ} (ha : a < net.K T) (hb : b < net.K T)
    (hcl : cls (net.pMat T) net.pTr a = cls (net.pMat T) net.pTr b) (hp : net.pL T (min a b) (min a b) ≠ 0) :
    ∑ j : Fin (net.K T), net.pL T a j * net.pL T b j =
      GenX.gramG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) (net.K T) (net.pTh T (net.K T)) a b :=
  GenX.cholRec_inner_gram _ _ _ _ ha hb hcl hp

/-- The Gaussian coordinates at or after k do not enter the covariance term of a row with no opposite-class use
    below k. -/
lemma pRow_chol_none (hφ : JointPL (net.idealPhi (net.Ostar T))) {k : ℕ} (hk : k < net.K T)
    (hno : ∀ t < k, cls (net.pMat T) net.pTr t ≠ oppClass (net.pMat T) net.pTr k) (ξ : Fin (net.K T) → ℝ) :
    net.pRow T (net.K T) ξ k = ∑ j : Fin (net.K T), net.pL T k j * ξ j := by
  rw [pRow_chol hφ hk, add_eq_left]
  refine sum_eq_zero fun t _ => ?_
  split_ifs with h
  · by_cases htk : (t : ℕ) < k
    · exact absurd h (hno t htk)
    · rw [pCov, GenX.cxU_ge _ _ _ _ hφ hk (not_lt.1 htk) t.isLt, zero_mul]
  · rfl

/-- **A row with exactly one opposite-class use s below it**: its Onsager term is the covariance with s times
    dir_s. -/
lemma pRow_chol_one (hφ : JointPL (net.idealPhi (net.Ostar T))) {k s : ℕ} (hk : k < net.K T) (hsk : s < k)
    (hs : cls (net.pMat T) net.pTr s = oppClass (net.pMat T) net.pTr k)
    (hone : ∀ t < k, cls (net.pMat T) net.pTr t = oppClass (net.pMat T) net.pTr k → t = s)
    (ξ : Fin (net.K T) → ℝ) :
    net.pRow T (net.K T) ξ k = ∑ j : Fin (net.K T), net.pL T k j * ξ j + net.pCov T k s * net.pDir T ξ s := by
  rw [pRow_chol hφ hk]
  congr 1
  rw [sum_eq_single (⟨s, hsk.trans hk⟩ : Fin (net.K T)) (fun t _ ht => ?_) (by simp)]
  · simp only [hs, ↓reduceIte]
  · split_ifs with h
    · by_cases htk : (t : ℕ) < k
      · exact absurd (Fin.ext (hone t htk h)) ht
      · rw [pCov, GenX.cxU_ge _ _ _ _ hφ hk (not_lt.1 htk) t.isLt, zero_mul]
    · rfl

/-- A slot of matrix k is a use of k, forward or transposed according to its orientation. -/
lemma use_of_mat {s : ℕ} {k : Mat} (hm : net.pMat T s = net.matIdx T k) :
    ∃ a t e, s = net.slot a t ∧
      (net.ins a = .fwd k e ∧ net.pTr s = false ∨ net.ins a = .bwd k e ∧ net.pTr s = true) := by
  by_cases hu : net.useAt s
  · obtain ⟨a, t, k', e, hs, hk', hi⟩ := pMat_use (T := T) hu
    obtain rfl := matIdx_inj (hk'.symm.trans hm)
    exact ⟨a, t, e, hs.symm, hi⟩
  · exact absurd (hm.symm.trans (pMat_not_use hu)) (matIdx_ne_freshIdx _ _)

/-- The limit input of a slot at a later stage is the net's input on the stage's row. -/
lemma inpM_stage (hwf : net.WF) {u s : ℕ} (hs : s ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (net.idealPhi (net.Ostar T)) (net.pTh T u) u s
        (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) u (net.pTh T u) ξ)
      = net.phiR (net.pRow T u ξ) (net.idealZ (net.Ostar T) (net.pRow T u ξ) (net.pMom T u)) s := by
  unfold GenX.inpM
  rw [dif_pos hs, one_mul]
  refine phiR_congr hwf (fun i hi => eg_castLE hs _ hi) fun i hi => idealZ_congr i (fun i' hi' => ?_) fun i' hi' => ?_
  · exact eg_castLE hs _ (hi'.trans hi)
  · have hi'' : i' < s := lt_of_le_of_lt hi' hi
    simp only [eg, hi'', hi''.trans_le hs, ↓reduceDIte]

/-- The pivot of an earlier slot at a later stage is its pivot at its own stage. -/
lemma stage_piv (hφ : JointPL (net.idealPhi (net.Ostar T))) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (net.pMat T) net.pTr)
        (GenX.gramG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) u (net.pTh T u)) s s
      = cholRec (cls (net.pMat T) net.pTr)
        (GenX.gramG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi (net.Ostar T)) s (net.pTh T s)) s s :=
  cholRec_congr _ s (fun _ _ ha hb => gramGM_stage _ _ _ hφ hsu.le ha hb) s

/-- **A slot whose limit input, at its own or a later stage u, is a fixed combination of the inputs of earlier slots of
    its class has a zero pivot at its own stage.** -/
lemma not_piv_of_comb (hφ : JointPL (net.idealPhi (net.Ostar T))) {s u m : ℕ} (hsu : s ≤ u) (F : Fin m → ℕ)
    (hF : ∀ i, F i < s) (hcl : ∀ i, cls (net.pMat T) net.pTr (F i) = cls (net.pMat T) net.pTr s) (γ : Fin m → ℝ)
    (h : ∀ ξ : Fin u → ℝ, net.pInp T u s ξ = ∑ i, γ i * net.pInp T u (F i) ξ) : ¬ net.piv T s := by
  have h0 := GenX.pivot_zero_of_comb (net.pMat T) net.pTr (fun _ => 1) hφ (net.pTh T u) F hF hcl γ h
  rcases hsu.eq_or_lt with rfl | hlt
  · exact fun hp => hp h0
  · exact fun hp => hp ((stage_piv hφ hlt).symm.trans h0)

/-- **A use of a frozen row expression repeats at every step**: the use of a at step t of an expression that is the
    same at steps t and 0 has the limit G-var of its step-0 use (zero pivot, same input). -/
lemma pRow_repeat (hwf : net.WF) (hφ : JointPL (net.idealPhi (net.Ostar T))) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : net.ins a = .fwd k e) {t u : ℕ} (hfr : ∀ u z, net.reR u z t e = net.reR u z 0 e)
    (hu : net.slot a t < u) (huK : u ≤ net.K T) (ξ : Fin u → ℝ) :
    net.pRow T u ξ (net.slot a t) = net.pRow T u ξ (net.slot a 0) := by
  rcases Nat.eq_zero_or_pos t with rfl | ht
  · rfl
  have hi : net.slot a 0 < u := lt_of_le_of_lt (by unfold slot; omega) hu
  have hcl : cls (net.pMat T) net.pTr (net.slot a 0) = cls (net.pMat T) net.pTr (net.slot a t) :=
    (cls_eq_iff _ _).2 ⟨by rw [pMat_fwd T ha, pMat_fwd T ha], by rw [pTr_fwd ha, pTr_fwd ha]⟩
  have hz := zG_prop (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi (net.Ostar T)) hφ huK hi hu hcl 1 (fun ξ => by
    rw [inpM_stage hwf hu.le, inpM_stage hwf hi.le, one_mul]
    simp only [phiR, lab_slot, ha]
    exact hfr _ _) ξ
  simp only [eg, hu, hi, ↓reduceDIte]
  rw [hz, one_mul]

/-- The row of a forward use is its G-var minus lr times its event. -/
lemma reR_row_fwd (u z : ℕ → ℝ) (t : ℕ) {b : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins b = .fwd k e) :
    net.reR u z t (.row b) = u (net.slot b t) - net.mlr k * z (net.slot b t) := by
  show net.rowVal _ _ _ b = _
  rw [rowVal_of_fwd h]
  simp only [fbR, h]

/-- The row of a transposed use is its G-var minus lr times its event. -/
lemma reR_row_bwd (u z : ℕ → ℝ) (t : ℕ) {b : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins b = .bwd k e) :
    net.reR u z t (.row b) = u (net.slot b t) - net.mlr k * z (net.slot b t) := by
  show net.rowVal _ _ _ b = _
  rw [rowVal_of_bwd h]
  simp only [fbR, h]

/-- The ideal event of a forward use is the outer function of its own factors. -/
lemma idealZ_fwd (Of : net.OuterFns) (u m : ℕ → ℝ) (t : ℕ) {b : Tag} {k : Mat} {e : RE Tag Vec}
    (h : net.ins b = .fwd k e) :
    net.idealZ Of u m (net.slot b t) = Of b k t (net.ownRow k false e t u (net.idealZ Of u m)) := by
  rw [idealZ_eq]
  simp only [evIdeal, lab_slot, h]

/-- The ideal event of a transposed use is the outer function of its own factors. -/
lemma idealZ_bwd (Of : net.OuterFns) (u m : ℕ → ℝ) (t : ℕ) {b : Tag} {k : Mat} {e : RE Tag Vec}
    (h : net.ins b = .bwd k e) :
    net.idealZ Of u m (net.slot b t) = Of b k t (net.ownRow k true e t u (net.idealZ Of u m)) := by
  rw [idealZ_eq]
  simp only [evIdeal, lab_slot, h]

/-- The ideal event of a use at step 0 under the limit outer functions is zero (an empty gradient history). -/
lemma idealZ_use_zero (hwf : net.WF) (u m : ℕ → ℝ) {b : Tag} {k : Mat} {e : RE Tag Vec}
    (h : net.ins b = .fwd k e ∨ net.ins b = .bwd k e) : net.idealZ (net.Ostar T) u m (net.slot b 0) = 0 := by
  have hx : ∀ x : Fin (0 * net.oP k) → ℝ, x = 0 := fun x => funext fun i => absurd i.2 (by simp)
  rcases h with h | h
  · rw [idealZ_fwd _ u m 0 h]
    exact (congrArg (net.Ostar T _ k 0) (hx _)).trans (Ostar_zero hwf (Or.inl ⟨h, rfl⟩) 0)
  · rw [idealZ_bwd _ u m 0 h]
    exact (congrArg (net.Ostar T _ k 0) (hx _)).trans (Ostar_zero hwf (Or.inr ⟨h, rfl⟩) 0)

/-- The moment of a moment instruction at the ideal events is the stored moment. -/
lemma momR_ideal (Of : net.OuterFns) (u m : ℕ → ℝ) (t : ℕ) {b : Tag} {e e' : RE Tag Vec}
    (h : net.ins b = .mom e e') : net.momR (net.idealZ Of u m) t b = m (net.slot b t) := by
  simp only [momR, h]
  exact idealZ_mom h t u m

/-- A row does not read the Gaussian coordinates after its own index. -/
lemma pRow_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    net.pRow T u (Function.update ξ j x) i = net.pRow T u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [pRow, eg, hiu, ↓reduceDIte]
  exact GenX.stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

end Net

end TensorEngine.Programs.AdamNet
